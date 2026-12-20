import { projectionLayout, checkPlan, checkShape, minimum, guard, smallBatch } from "./limits.js";
const fail = (code) => Object.assign(Error(code), { code });
const bindings = `@group(0) @binding(0) var<storage,read> x: array<f32>;
@group(0) @binding(1) var<storage,read> w: array<f32>;
@group(0) @binding(2) var<storage,read> bias: array<f32>;
@group(0) @binding(3) var<storage,read_write> y: array<f32>;
@group(0) @binding(4) var<uniform> shape: vec4u;
@group(0) @binding(5) var<storage,read> residual: array<f32>;

`;
// Match the two erf regions in nuvec-cpu/src/lib.rs. In the outer
// region exp(r) is small enough to subtract from one directly.
const geluCode = `
fn gelu(x:f32)->f32{
  let a=x*0.7071067811865476;
  let t=abs(a);
  if(t>6.0){return max(0.0,x);}
  let s=a*a;
  var e:f32;
  if(t>0.9277344){
    var r=fma(-1.7285347e-5,t,3.8319713e-4);
    let u=fma(-3.8839644e-3,t,2.4254622e-2);
    r=fma(r,s,u);
    r=fma(r,t,-1.0677788e-1);
    r=fma(r,t,-6.348467e-1);
    r=fma(r,t,-1.2871751e-1);
    e=sign(a)*(1.0-exp(fma(r,t,-t)));
  }else{
    var r=fma(-5.967617e-4,s,4.9911942e-3);
    r=fma(r,s,-2.6768135e-2);
    r=fma(r,s,1.1281993e-1);
    r=fma(r,s,-3.7612534e-1);
    r=fma(r,s,1.2837917e-1);
    e=fma(r,a,a);
  }
  return (0.5*x)*(1.0+e);
}
`;
// Four output columns per group. Each set of 16 lanes reduces one row of W.
const smallCode = `
@group(0) @binding(0) var<storage,read> x: array<vec4f>;
@group(0) @binding(1) var<storage,read> w: array<vec4f>;
@group(0) @binding(2) var<storage,read> bias: array<f32>;
@group(0) @binding(3) var<storage,read_write> y: array<f32>;
@group(0) @binding(4) var<uniform> shape: vec4u;
var<workgroup> partial: array<f32,64>;

@compute @workgroup_size(8,8)
fn main(@builtin(workgroup_id) g:vec3u, @builtin(local_invocation_index) lane:u32) {
  let col=g.x*4u+lane/16u;
  let part=lane%16u;
  let width=shape.y/4u;
  var sum=0.0;
  for(var i=part;i<width;i+=16u){
    sum+=dot(x[g.y*width+i],w[col*width+i]);
  }
  partial[lane]=sum;
  for(var step=8u;step>0u;step/=2u){
    workgroupBarrier();
    if(part<step){partial[lane]+=partial[lane+step];}
  }
  if(part==0u){
    let v=partial[lane]+bias[col];
    y[g.y*shape.z+col]=select(v,max(v,0.0),(shape.w & 2u)!=0u);
  }
}
`;

// Adjacent lanes read consecutive words from the same pair of groups. Codes are low nibble first.
// Decode uses one row. During prefill four prompt rows share each
// unpacked weight. Clamp tail loads to the final valid row and mask stores.
function affineCode(gelu, tiled = false, gated = false) {
  const width = tiled ? 4 : 1;
  // Split the tiled accumulators equally between gate and up. Rust
  // guarantees output widths divisible by 16 for both variants.
  const columns = tiled ? (gated ? [0, 1] : [0, 1, 2, 3]) : [0];
  const matrices = gated ? ["w", "up"] : ["w"];
  const emit = fn => matrices.flatMap(m => columns.map(c => fn(m + c, c, m))).join("\n");
  function activation(c, i) {
    const row = tiled ? `[${i}]` : "";
    const sum = m => `partial${m}${c}[lane]${row}`;
    if (gated) return `let v=${sum("w")}; let result=v/(1.0+exp(-v))*${sum("up")};`;
    return `let v=${sum("w")}+bias[col];
        let result=${gelu ? "gelu(v)" : "select(v,max(v,0.0),(shape.w & 2u)!=0u)"};`;
  }
  const type = tiled ? "vec4f" : "f32";
  const lanes = Array.from({ length: width }, (_, i) => i);
  return (gelu ? geluCode : "") + `
@group(0) @binding(0) var<storage,read> x: array<vec4f>;
@group(0) @binding(1) var<storage,read> w: array<u32>;
@group(0) @binding(2) var<storage,read> ${gated ? "up: array<u32>" : "bias: array<f32>"};
@group(0) @binding(3) var<storage,read_write> y: array<f32>;
@group(0) @binding(4) var<uniform> shape: vec4u;
${emit(c => `var<workgroup> partial${c}: array<${type},64>;`)}

@compute @workgroup_size(8,8)
fn main(@builtin(workgroup_id) g:vec3u, @builtin(local_invocation_index) lane:u32) {
  let base=g.x*${columns.length*4}u+lane/16u;
  let part=lane%16u;
  let groups=shape.y/64u;
  let total=groups*shape.z;
  ${emit(c => `var sum${c}=${type}(0.0);`)}
  let row=g.y*${width}u;
  if(base<shape.z){
    for(var i=part;i<groups*8u;i+=16u){
      ${emit((c, col, matrix) => `{
        let col=base+${col*4}u;
        let index=col*groups+i/8u;
        let scale=bitcast<f32>(${matrix}[total*8u+index]);
        let offset=vec4f(bitcast<f32>(${matrix}[total*9u+index]));
        let word=${matrix}[col*groups*8u+i];
        let shifts=vec4u(0,4,8,12);
        let lo=vec4f((vec4u(word)>>shifts)&vec4u(15))*scale+offset;
        let hi=vec4f((vec4u(word>>16u)>>shifts)&vec4u(15))*scale+offset;
        ${lanes.map(i => `{
          let j=${tiled ? `min(row+${i}u,shape.x-1u)` : "row"}*groups*16u+2u*i;
          sum${c}${tiled ? `[${i}]` : ""}+=dot(lo,x[j])+dot(hi,x[j+1u]);
        }`).join("\n") }
      }`)}
    }
  }
  ${emit(c => `partial${c}[lane]=sum${c};`)}
  for(var step=8u;step>0u;step/=2u){
    workgroupBarrier();
    ${emit(c => `if(part<step){partial${c}[lane]+=partial${c}[lane+step];}`)}
  }
  ${columns.map(c => `{
    let col=base+${c*4}u;
    if(part==0u && col<shape.z){
      ${lanes.map(i => `${tiled ? `if(row+${i}u<shape.x)` : ""}{
        ${activation(c, i)}
        y[(row+${i}u)*shape.z+col]=result;
      }`).join("\n") }
    }
  }`).join("\n")}
}
`;
}

const denseCode = (gelu) =>
  bindings +
  (gelu ? geluCode : "") +
  `var<workgroup> a: array<f32,256>;
var<workgroup> b: array<f32,256>;

@compute @workgroup_size(8,8)
fn main(@builtin(workgroup_id) g:vec3u, @builtin(local_invocation_id) t:vec3u,
        @builtin(local_invocation_index) lane:u32) {
  let m=shape.x; let k=shape.y; let n=shape.z;
  let row=g.y*32u; let col=g.x*32u;
  var acc:array<vec4f,4>;
  for(var p=0u;p<k;p+=8u){
    for(var i=lane;i<256u;i+=64u){
      let r=row+i/8u; let c=col+i%32u;
      a[i]=0; b[i]=0;
      if(r<m && p+i%8u<k){a[i]=x[r*k+p+i%8u];}
      if(c<n && p+i/32u<k){let inner=p+i/32u;
        b[i]=w[select(inner*n+c,c*k+inner,(shape.w & 1u)!=0u)];}
    }
    workgroupBarrier();
    for(var j=0u;j<8u;j++){
      let i=j*32u+t.x*4u;
      let v=vec4f(b[i],b[i+1u],b[i+2u],b[i+3u]);
      for(var l=0u;l<4u;l++){
        acc[l]+=a[(t.y+l*8u)*8u+j]*v;
      }
    }
    workgroupBarrier();
  }
  for(var l=0u;l<4u;l++){
    let r=row+t.y+l*8u;
    for(var j=0u;j<4u;j++){
      let c=col+t.x*4u+j;
      if(r<m && c<n){var v=acc[l][j]+bias[c];
        ${gelu ? "if((shape.w & 2048u)!=0u){v=gelu(v);}" : ""}
        if((shape.w & 504u)!=0u){
          if((shape.w & 4u)!=0u){v=max(v,0.0);}
          v+=residual[r*n+c];
        }
        ${gelu ? "if((shape.w & 1024u)!=0u){v=gelu(v);}" : ""}
        y[r*n+c]=select(v,max(v,0.0),(shape.w & 2u)!=0u);}
    }
  }
}
`;
const reduceCode = `
var<workgroup> sums: array<f32, 64>;
fn reduce(value: f32, lane: u32) -> f32 {
  sums[lane]=value;
  workgroupBarrier();
  for(var stride=32u;stride>0u;stride>>=1u){
    if(lane<stride){sums[lane]+=sums[lane+stride];}
    workgroupBarrier();
  }
  let total=sums[0];
  workgroupBarrier();
  return total;
}
`;
// One workgroup per row. Center before squaring to avoid cancellation.
const normCode = bindings + reduceCode + `
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) g:vec3u, @builtin(local_invocation_index) lane:u32){
  let n=shape.z;
  let start=g.x*n;
  let center=(shape.w & 1u)!=0u;
  // Shift by the first value so a constant row has an exact zero mean offset.
  let origin=select(0.0,x[start],center);
  var mean=0.0;
  if(center){
    var sum=0.0;
    for(var j=lane;j<n;j+=64u){sum+=x[start+j]-origin;}
    mean=reduce(sum,lane)/f32(n);
  }
  var squares=0.0;
  for(var j=lane;j<n;j+=64u){
    let d=(x[start+j]-origin)-mean;
    squares+=d*d;
  }
  let inv=inverseSqrt(reduce(squares,lane)/f32(n)+bitcast<f32>(shape.y));
  for(var j=lane;j<n;j+=64u){
    let i=start+j;
    var v=((x[i]-origin)-mean)*inv;
    if((shape.w & 512u)!=0u){v*=w[j];}
    v+=bias[j];
    if((shape.w & 504u)!=0u){
      if((shape.w & 4u)!=0u){v=max(v,0.0);}
      v+=residual[i];
    }
    y[i]=select(v,max(v,0.0),(shape.w & 2u)!=0u);
  }
}
`;
// A workgroup owns one query row. Only the final values reach global storage.
const attentionCode = (vector = false) => `@group(0) @binding(0) var<storage,read> query: array<${vector ? "vec4f" : "f32"}>;
@group(0) @binding(1) var<storage,read> key: array<${vector ? "vec4f" : "f32"}>;
@group(0) @binding(2) var<storage,read> value: array<f32>;
@group(0) @binding(3) var<storage,read_write> output: array<f32>;
@group(0) @binding(4) var<uniform> params: array<vec4u,3>;
@group(0) @binding(5) var<storage,read> residual: array<f32>;

var<workgroup> scores: array<f32,2048>;
var<workgroup> partial: array<f32,64>;
fn reduce(v:f32,lane:u32,maximum:bool)->f32{
  partial[lane]=v;
  workgroupBarrier();
  for(var s=32u;s>0u;s>>=1u){
    if(lane<s){
      let a=partial[lane];let b=partial[lane+s];
      partial[lane]=select(a+b,max(a,b),maximum);
    }
    workgroupBarrier();
  }
  let total=partial[0];
  workgroupBarrier();
  return total;
}
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) g:vec3u,@builtin(local_invocation_index) lane:u32){
  let rows=params[0].x;let d=params[0].y;let dv=params[0].z;let flags=params[0].w;
  let batches=params[1].x;let heads=params[1].y;let kv=params[1].z;let keys=params[1].w;
  let scale=bitcast<f32>(params[2].x);let mode=params[2].y;
  let length=rows/batches/heads;
  let pos=g.x%length;let head=(g.x/length)%heads;let batch=g.x/length/heads;
  let token=(batch*length+pos)*heads+head;
  // Packed projection stores [batch, token, Q/K/V, head, channel].
  let packed=(mode&16u)!=0u;
  let stride=select(heads,3u*heads,packed);
  let kvStride=select(kv,3u*heads,packed);
  let kvHead=head/(heads/kv);
  let q=select(g.x,(batch*length+pos)*stride+head,(mode&20u)!=0u)*d;
  let out=select(g.x,token,(mode&8u)!=0u)*dv;
  let base=(batch*kv+head/(heads/kv))*keys;
  let limit=select(keys,max(keys+pos+1u,length)-length,(mode&1u)!=0u);
  var largest=-3.402823466e38f;
  for(var j=lane;j<limit;j+=64u){
    let row=select(base+j,(batch*keys+j)*kvStride+kvHead+select(0u,1u*heads,packed),(mode&20u)!=0u);
    var dot=0.0;
    ${vector ? `for(var i=0u;i<d/4u;i++){
      let a=query[q/4u+i];
      let b=key[row*(d/4u)+i];
      dot+=a.x*b.x;
      dot+=a.y*b.y;
      dot+=a.z*b.z;
      dot+=a.w*b.w;
    }` : "for(var i=0u;i<d;i++){dot+=query[q+i]*key[row*d+i];}"}
    scores[j]=dot*scale;
    largest=max(largest,scores[j]);
  }
  let peak=reduce(largest,lane,true);
  var sum=0.0;
  for(var j=lane;j<limit;j+=64u){
    scores[j]=exp(scores[j]-peak);
    sum+=scores[j];
  }
  let total=reduce(sum,lane,false);
  for(var i=lane;i<dv;i+=64u){
    var acc=0.0;
    for(var j=0u;j<limit;j++){
      let row=select(base+j,(batch*keys+j)*kvStride+kvHead+select(0u,2u*heads,packed),(mode&20u)!=0u);
      acc+=scores[j]*value[row*dv+i];
    }
    var v=acc/select(1.0,total,limit>0u);
    if((flags>>3u)!=0u){
      if((flags&4u)!=0u){v=max(v,0.0);}
      v+=residual[out+i];
    }
    output[out+i]=select(v,max(v,0.0),(flags&2u)!=0u);
  }
}
`;
function input(a, len) {
  if (!(
    a instanceof Float32Array &&
    a.buffer instanceof ArrayBuffer &&
    a.length === len
  ))
    throw fail("input");
}

async function openGPU(backend, gpu = navigator.gpu, notifyLoss = true) {
  if (backend !== "webgpu") throw fail("backend");
  if (!isSecureContext || !gpu) throw fail("unavailable");
  let adapter, device;
  try {
    adapter = await gpu.requestAdapter();
  } catch {
    throw fail("adapter");
  }
  if (!adapter) throw fail("adapter");
  if (adapter.info?.isFallbackAdapter !== false) throw fail("adapter");
  checkShape([1, 1, 1], adapter.limits);
  try {
    device = await adapter.requestDevice();
  } catch {
    throw fail("device");
  }
  const limits = Object.fromEntries(
    [
      ...Object.keys(minimum),
      "maxBufferSize",
      "maxStorageBufferBindingSize",
      "maxComputeWorkgroupsPerDimension",
    ].map((k) => [k, device.limits[k]]),
  );
  Object.freeze(limits);
  const info = { limits };
  let pipeline,
    reason,
    current;
  const buffers = [];
  function clear(keep) {
    current = null;
    info.liveBytes = 0;
    for (const buffer of buffers) if (!keep?.has(buffer)) buffer.destroy();
    buffers.length = 0;
  }
  function retire(code) {
    if (reason) return;
    reason = code;
    clear();
    device.destroy();
  }
  device.lost.then(() => {
    retire("lost");
    // Retiring after a request error also resolves device.lost. Its
    // request-specific reply already carries the original failure.
    if (notifyLoss && (reason === "lost" || reason === "gpu_error"))
      postMessage({ error: reason });
  });
  device.onuncapturederror = () => retire("gpu_error");
  function ready() {
    if (reason) throw fail(reason);
  }
  try {
    checkShape([1, 1, 1], limits);
    pipeline = await device.createComputePipelineAsync({
      layout: "auto",
      compute: {
        entryPoint: "main",
        module: device.createShaderModule({ code: denseCode(false) }),
      },
    });

    ready();
  } catch (e) {
    retire(e.code === "limits" ? "limits" : "pipeline");
    throw fail(reason);
  }
  const U = GPUBufferUsage;
  async function compile(source) {
    try {
      const result = await device.createComputePipelineAsync({
        layout: "auto",
        compute: {
          entryPoint: "main",
          module: device.createShaderModule({ code: source }),
        },
      });
      ready();
      return result;
    } catch {
      throw fail("pipeline");
    }
  }
  let normPipeline, attentionPipeline, geluPipeline, smallPipeline, affinePipeline, affineGeluPipeline;
  async function upload(layers) {
    ready();
    const { counts, bytes, output } = checkPlan(layers, limits);
    const keep = new Set();
    const slots = layers.map((layer, i) => {
      const { weights, bias, eps, attention, packed } = layer;
      const layout = projectionLayout(layer);
      const old = current?.slots[i];
      function retain(value, buffer, length) {
        if (value !== null) {
          input(value, length);
          return;
        }
        if (!layout || layout !== old?.layout || buffer?.size !== length * 4)
          throw fail("stale");
        keep.add(buffer);
        return buffer;
      }
      const matrix = (!attention && eps === undefined) || weights !== undefined
        ? retain(weights, old?.matrix, counts[i][1]) : undefined;
      const offset = bias !== undefined ? retain(bias, old?.offset, counts[i][2]) : undefined;
      if (packed && ((weights && !weights.subarray((weights.length / 10) * 8).every(Number.isFinite)) ||
          (bias && !bias.every(Number.isFinite)))) throw fail("input");
      return { layout, matrix, offset };
    });
    if (layers[0].packed) {
      if (!affinePipeline && layers.some(({ flags }) => flags !== 1024))
        affinePipeline = await compile(affineCode(false));
      if (!affineGeluPipeline && layers.some(({ flags }) => flags === 1024))
        affineGeluPipeline = await compile(affineCode(true));
    }
    const narrow = layers.map((layer) => smallBatch(layer, limits));
    if (!smallPipeline && narrow.some(Boolean))
      smallPipeline = await compile(smallCode);
    if (!layers[0].packed && !geluPipeline && layers.some((layer) => layer.flags & 3072))
      geluPipeline = await compile(denseCode(true));
    if (!attentionPipeline && layers.some((layer) => layer.attention)) {
      attentionPipeline = await compile(attentionCode());
    }
    if (!normPipeline && layers.some((layer) => layer.eps !== undefined)) {
      normPipeline = await compile(normCode);
    }
    clear(keep);
    buffers.push(...keep);
    try {
      function allocate(size, usage) {
        const buffer = device.createBuffer({ size, usage });
        buffers.push(buffer);
        return buffer;
      }
      const first = allocate(counts[0][0] * 4, U.STORAGE | U.COPY_DST);
      const inputs = [];
      let previous = first;
      const stages = layers.map(
        ({ shape, weights, bias, flags, eps, attention }, i) => {
          const norm = eps !== undefined;
          const reduction = layers[i].packed
            ? (flags === 1024 ? affineGeluPipeline : affinePipeline)
            : narrow[i] ? smallPipeline : null;
          const kernel = reduction ?? (attention ? attentionPipeline :
            norm ? normPipeline : flags & 3072 ? geluPipeline : pipeline);
          const [, w, b, y] = counts[i];
          const last = i === layers.length - 1;
          const slot = slots[i];
          const matrix = slot.matrix ?? (w ? allocate(w * 4, U.STORAGE | U.COPY_DST) : previous);
          const offset = slot.offset ?? (b ? allocate(b * 4, U.STORAGE | U.COPY_DST) : previous);
          if (slot.layout) {
            slot.matrix = matrix;
            if (bias !== undefined) slot.offset = offset;
          }
          const result = allocate(
            y * 4,
            U.STORAGE | U.COPY_DST | (last ? U.COPY_SRC : 0),
          );
          const params = allocate(attention ? 48 : 16, U.UNIFORM | U.COPY_DST);
          if (weights) device.queue.writeBuffer(matrix, 0, weights);
          // WebGPU zero-initializes an omitted bias.
          if (bias) device.queue.writeBuffer(offset, 0, bias);
          const words = new Uint32Array(
            attention
              ? [...shape, flags, ...attention, 0, 0]
              : [...shape, flags],
          );
          if (norm) {
            new Float32Array(words.buffer)[1] = eps;
            if (weights) words[3] |= 512;
          }
          device.queue.writeBuffer(params, 0, words);
          if (last)
            device.queue.writeBuffer(
              result,
              output * 4,
              new Uint32Array(guard).fill(0xdeadbeef),
            );
          inputs.push(previous);
          // A stage without a skip still needs a valid read-only binding.
          const skip = (flags & 504) >>> 3;
          const residual = skip ? inputs[skip - 1] : previous;
          const resources = [previous, matrix, offset, result, params];
          if (!reduction) resources.push(residual);
          const group = device.createBindGroup({
            layout: kernel.getBindGroupLayout(0),
            entries: resources.map((buffer, binding) => ({
              binding,
              resource: { buffer },
            })),
          });
          previous = result;
          if (reduction)
            return { group, kernel, cols: Math.ceil(shape[2] / 4), rows: shape[0] };
          return {
            group,
            kernel,
            cols: norm || attention ? shape[0] : Math.ceil(shape[2] / 32),
            rows: norm || attention ? 1 : Math.ceil(shape[0] / 32),
          };
        },
      );
      const read = allocate(previous.size, U.COPY_DST | U.MAP_READ);
      info.liveBytes = buffers.reduce((sum, b) => sum + b.size, 0);
      if (info.liveBytes !== bytes) throw fail("limits");
      current = { slots, first, stages, output, read, result: previous };
    } catch {
      retire("allocation");
      throw fail(reason);
    }
  }
  async function run(x) {
    ready();
    if (!current) throw fail("stale");
    const { first, stages, output, read, result: final } = current;
    input(x, first.size / 4);
    try {
      device.pushErrorScope("validation");
      device.queue.writeBuffer(first, 0, x);
      const encoder = device.createCommandEncoder();
      const pass = encoder.beginComputePass();
      let active;
      for (const { group, kernel, cols, rows } of stages) {
        if (active !== kernel) {
          pass.setPipeline(kernel);
          active = kernel;
        }
        pass.setBindGroup(0, group);
        pass.dispatchWorkgroups(cols, rows);
      }
      pass.end();
      encoder.copyBufferToBuffer(final, 0, read, 0, read.size);
      device.queue.submit([encoder.finish()]);
      const [error] = await Promise.all([
        device.popErrorScope(),
        read.mapAsync(GPUMapMode.READ),
      ]);
      if (reason) throw fail(reason);
      if (error) throw fail("validation");
      const data = read.getMappedRange();
      if (!new Uint32Array(data, output * 4).every((v) => v === 0xdeadbeef))
        throw fail("tail");
      const result = new Float32Array(data, 0, output).slice();
      read.unmap();
      return result;
    } catch (e) {
      // Only destruction can unmap our private staging buffer during a read.
      if (e.name === "AbortError") retire("lost");
      retire(typeof e.code === "string" ? e.code : "mapping");
      throw fail(reason);
    }
  }
  try {
    await upload([
      {
        shape: [1, 1, 1],
        weights: Float32Array.of(2),
        bias: Float32Array.of(1),
        flags: 0,
      },
    ]);
    const result = await run(Float32Array.of(2));
    if (result[0] !== 5) throw fail("probe");
    // The startup probe must never become a caller's reusable plan.
    clear();
  } catch (error) {
    retire("probe");
    throw error;
  }
  return {
    info,
    upload,
    run,
    device, compile, ready,
    dispose: () => retire("disposed"),
  };
}

let session;
let busy = false;
self.onmessage = async ({ data: { id, op, layers, x } }) => {
  if (busy) return postMessage({ id, error: "busy" });
  busy = true;
  try {
    if (op === "open" && !session) {
      session = await openGPU("webgpu");
      postMessage({ id, version: 9, limits: session.info.limits });
    } else if (op === "run") {
      if (layers !== undefined) await session.upload(layers);
      const values = await session.run(x);
      postMessage({ id, values }, [values.buffer]);
    } else throw fail("invalid_reply");
  } catch (e) {
    postMessage({
      id,
      error: typeof e.code === "string" ? e.code : "gpu_error",
    });
    session?.dispose();
  } finally {
    busy = false;
  }
};

// The internal decoder shares the packed projection, RMS and attention
// pipelines above. Only rotation and the two elementwise joins are new.
// Each lane owns one rotary pair. Keep the RMS reduction order and
// write keys directly into the current request's cache.
const headCode = reduceCode + `
@group(0) @binding(0) var<storage,read> x: array<f32>;
@group(0) @binding(1) var<storage,read> scale: array<f32>;
@group(0) @binding(2) var<storage,read_write> y: array<f32>;
@group(0) @binding(3) var<uniform> shape: vec4u;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) g:vec3u, @builtin(local_invocation_index) lane:u32){
  let i=g.x*128u+lane;
  let a=x[i];
  let b=x[i+64u];
  let inv=inverseSqrt(reduce(a*a+b*b,lane)/128.0+1e-6);
  let u=a*inv*scale[lane];
  let v=b*inv*scale[lane+64u];
  let angle=f32(shape.y+i/shape.z)*pow(1e6,-f32(lane)/64.0);
  let c=cos(angle);
  let s=sin(angle);
  y[shape.w+i]=u*c-v*s;
  y[shape.w+i+64u]=v*c+u*s;
}
`;

const joinCode = `
@group(0) @binding(0) var<storage,read> x: array<f32>;
@group(0) @binding(1) var<storage,read> other: array<f32>;
@group(0) @binding(2) var<storage,read_write> y: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g:vec3u){
  let i=g.x;
  y[i]=x[i]+other[i];
}
`;

const floatBits = (v) => new Uint32Array(Float32Array.of(v).buffer)[0];

// Internal module entry only. The Wasm module is the packaged planner,
// never supplied by a message. The fixed graph bounds all buffer products.
export async function decoder(wasm, weights, layout, model) {
  if (!Array.isArray(layout) || layout.length !== 3 ||
      !layout.every(v => Number.isSafeInteger(v) && v > 0 && v <= 2048))
    throw fail("shape");
  const ptr = wasm.decoder_block(...layout, 0, 1);
  if (!ptr) throw fail("shape");
  const [heads, kv, hidden, ff, tile, context] = new Uint32Array(wasm.memory.buffer, ptr, 6);
  const width = layout[2];
  const rowBytes = hidden * 4, cacheBytes = kv * width * 4;
  const full = typeof weights === "function";
  if (full && !model) throw fail("shape");
  const { depth, vocab } = model ?? { depth: 1, vocab: 0 };
  const steps = [];
  let size = 0;
  for (let p = ptr + 24; ; p += 24) {
    const [op, a, b, out, k, n] = new Uint32Array(wasm.memory.buffer, p, 6);
    if (!op) break;
    const count = op === 1 || op === 6 ? k / 64 * n * 10 : op === 2 ? n : op === 3 ? k : 0;
    steps.push({ op, a, b, out, k, n, offset: size, count });
    size += op === 6 ? count * 2 : count;
  }
  if (!full && (!(weights instanceof Uint32Array) || !(weights.buffer instanceof ArrayBuffer) ||
      weights.length !== size)) throw fail("weights");
  const session = await openGPU("webgpu", navigator.gpu, false);
  const { device, compile, info: { limits } } = session;
  const U = GPUBufferUsage, queue = device.queue;
  const slots = [], params = [], layers = [], modelGroups = [];
  let allocated = 0;
  let active, position, capacity, busy = false, disposed = false;
  function buffer(words, usage = U.STORAGE | U.COPY_DST) {
    const result = device.createBuffer({ size: words * 4, usage });
    allocated += result.size;
    return result;
  }
  function cancel(handle) {
    if (!active || active !== handle) return;
    active = undefined;
    for (const layer of layers) {
      layer.slots[1].destroy();
      layer.slots[2].destroy();
    }
    layers.length = 0;
  }
  function dispose() {
    disposed = true;
    cancel(active);
    modelGroups.length = 0;
    session.dispose();
  }
  device.lost.then(dispose);
  try {
    if (limits.maxComputeWorkgroupSizeX < 64 || limits.maxComputeWorkgroupStorageSize < 8448 ||
        limits.maxUniformBufferBindingSize < 48 || limits.maxComputeWorkgroupsPerDimension < Math.max(tile * ff / 64, full ? vocab / 4 : 0) ||
        steps.some(({ count, n }) => Math.max(count, tile * n) * 4 >
          Math.min(limits.maxStorageBufferBindingSize, limits.maxBufferSize))) throw fail("limits");
    const [linear, norm, head, join, attention, tiled, gate, tiledGate] = await Promise.all([
      compile(affineCode(false)), compile(normCode), compile(headCode), compile(joinCode), compile(attentionCode(true)),
      full && compile(affineCode(false, true)),
      compile(affineCode(false, false, true)), full && compile(affineCode(false, true, true)),
    ]);
    const zeros = buffer(full ? vocab : ff);
    const read = buffer(full ? 1 : hidden, U.MAP_READ | U.COPY_DST);
    slots[0] = buffer(tile * hidden, U.STORAGE | U.COPY_DST | U.COPY_SRC);
    for (const step of steps) {
      const { op, a, b, out, n, count, offset } = step;
      if (count && !full) {
        for (let i = 0; i < (op === 6 ? 2 : 1); i++) {
          params[b + i] = buffer(count);
          queue.writeBuffer(params[b + i], 0, weights, offset + i * count, count);
        }
      }
      step.kernel = [null, linear, norm, head, attention, join, gate][op];
      if (op !== 5) step.uniform = buffer(op === 4 ? 12 : 4, U.UNIFORM | U.COPY_DST);
      if (out !== 1) slots[out] = buffer(op === 2 ? slots[a].size / 4 : tile * n,
        U.STORAGE | U.COPY_SRC);
    }
    const language = full && await weights({ device, compile, buffer, limits, params, slots,
      linear, norm, zeros, read, vocab, hidden, tile });
    session.ready();
    const residentBytes = allocated;
    function start(positions = tile) {
      if (disposed) throw fail("disposed");
      if (busy || active) throw fail("busy");
      if (!Number.isInteger(positions) || positions < 1 || positions > (full ? context : tile))
        throw fail("shape");
      capacity = positions;
      for (let i = 0; i < depth; i++) {
        const io = slots.slice();
        // The two hidden buffers alternate in the same order on every request.
        if (i % 2) [io[0], io[18]] = [io[18], io[0]];
        io[1] = device.createBuffer({ size: capacity * cacheBytes, usage: U.STORAGE });
        io[2] = device.createBuffer({ size: capacity * cacheBytes, usage: U.STORAGE | U.COPY_DST });
        modelGroups[i] ??= [];
        layers.push({ slots: io, groups: modelGroups[i], kvGroups: [], params: params.slice(i * 11, i * 11 + 11) });
      }
      position = 0;
      active = Symbol();
      return active;
    }
    async function append(handle, x, prefill = false) {
      if (!active || active !== handle) throw fail("stale");
      if (busy) throw fail("busy");
      const at = position;
      const rows = full ? x?.length : x?.length / hidden;
      if (full) {
        if (!(x instanceof Uint32Array) || rows > tile || !x.every(id => id < vocab)) throw fail("input");
      } else input(x, rows * hidden);
      if ((prefill && !full) || !Number.isInteger(rows) || rows < 1 || rows > tile || at + rows > capacity || !wasm.decoder_block(...layout, at, rows)) throw fail("shape");
      busy = true;
      try {
        const encoder = device.createCommandEncoder();
        let pass = encoder.beginComputePass();
        if (full) language.embed(pass, x);
        else queue.writeBuffer(slots[0], 0, x);
        for (const layer of layers) {
          const { slots, params } = layer;
          for (const step of steps) {
            const { op, a, b, out, k, n, uniform } = step;
            const gated = op === 6;
            const multi = (op === 1 || gated) && tiled && rows >= 32;
            const kernel = multi ? (gated ? tiledGate : tiled) : step.kernel;
            const binding = multi ? out + slots.length : out;
            const src = slots[a], dst = slots[out];
            let args, shape, cols, groups = 1;
            if (op === 1 || gated) {
              args = [src, params[b], gated ? params[b+1] : zeros, dst, uniform];
              shape = [rows, k, n, 0];
              cols = n / (multi ? (gated ? 8 : 16) : 4);
              groups = multi ? Math.ceil(rows / 4) : rows;
            } else if (op === 2) {
              args = [src, params[b], zeros, dst, uniform, zeros];
              cols = rows * src.size / (tile * k * 4);
              shape = [cols, floatBits(1e-6), n, 512];
            } else if (op === 4) {
              pass.end();
              encoder.copyBufferToBuffer(slots[b], 0, slots[2], at * cacheBytes, rows * cacheBytes);
              pass = encoder.beginComputePass();
              args = [src, slots[1], slots[2], dst, uniform, zeros];
              cols = rows * heads;
              shape = [cols, width, width, 0, 1, heads, kv, at + rows, floatBits(1 / Math.sqrt(width)), 13, 0, 0];
            } else if (op === 3) {
              args = [src, params[b], dst, uniform];
              cols = rows * n / k;
              shape = [op, at, n, out === 1 ? at * n : 0];
            } else {
              args = [src, slots[b], dst];
              cols = rows * n / 64;
            }
            if (uniform && layer === layers[0]) queue.writeBuffer(uniform, 0, Uint32Array.from(shape));
            pass.setPipeline(kernel);
            // Key rotation writes slot 1 and attention reads both KV buffers.
            // Neither binding may survive cancellation or a capacity change.
            const table = out === 1 || op === 4 ? layer.kvGroups : layer.groups;
            table[binding] ??= device.createBindGroup({
              layout: kernel.getBindGroupLayout(0),
              entries: args.map((buffer, binding) => ({ binding, resource: { buffer } })),
            });
            pass.setBindGroup(0, table[binding]);
            pass.dispatchWorkgroups(cols, groups);
          }
        }
        if (prefill) {
          // Ordered writes and dispatches let the next chunk reuse scratch.
          // Only the final prompt row needs logits or a host synchronization.
          pass.end();
          queue.submit([encoder.finish()]);
          position += rows;
          return;
        }
        if (full) language.select(encoder, pass, rows, layers.at(-1).slots.at(-1));
        else {
          pass.end();
          encoder.copyBufferToBuffer(slots.at(-1), (rows - 1) * rowBytes, read, 0, rowBytes);
        }
        queue.submit([encoder.finish()]);
        await read.mapAsync(GPUMapMode.READ);
        try {
          session.ready();
          if (disposed || handle !== active) throw fail("stale");
          position += rows;
          if (full) return new Uint32Array(read.getMappedRange())[0];
          return new Float32Array(read.getMappedRange()).slice();
        } finally { read.unmap(); }
      } catch (error) {
        cancel(handle);
        throw error;
      } finally { busy = false; }
    }
    return { start, append, cancel, dispose, residentBytes };
  } catch (error) {
    dispose();
    throw error;
  }
}
