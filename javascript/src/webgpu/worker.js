import { PlanPool, projectionLayout, checkCache, checkPlan, checkShape, minimum, guard, smallBatch } from "./limits.js";
const fail = (code) => Object.assign(Error(code), { code });
const bindings = `@group(0) @binding(0) var<storage,read> x: array<f32>;
@group(0) @binding(1) var<storage,read> w: array<f32>;
@group(0) @binding(2) var<storage,read> bias: array<f32>;
@group(0) @binding(3) var<storage,read_write> y: array<f32>;
@group(0) @binding(4) var<uniform> shape: vec4u;
@group(0) @binding(5) var<storage,read> residual: array<f32>;

`;
// Match the CPU erf regions.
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
@group(0) @binding(5) var<storage,read> residual: array<f32>;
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
    let i=g.y*shape.z+col;
    var v=partial[lane]+bias[col];
    if((shape.w&504u)!=0u){v+=residual[i];}
    y[i]=select(v,max(v,0.0),(shape.w & 2u)!=0u);
  }
}
`;

// Low nibble first. Four prefill rows share unpacked weights. Mask tail stores.
function affineCode(gelu, tiled = false, gated = false) {
  const width = tiled ? 4 : 1;
  // Rust guarantees 16-wide tiles for both halves.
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

const denseCode = (gelu, gated = false, rows = 4) =>
  bindings +
  (gelu ? geluCode : "") +
  `var<workgroup> a: array<f32,${64*rows}>;
var<workgroup> b: array<f32,256>;

@compute @workgroup_size(8,8)
fn main(@builtin(workgroup_id) g:vec3u, @builtin(local_invocation_id) t:vec3u,
        @builtin(local_invocation_index) lane:u32) {
  let m=shape.x; let k=shape.y; let n=shape.z;
  let row=g.y*32u; let col=g.x*32u;
  var acc:array<vec4f,${rows}>;
  for(var p=0u;p<k;p+=8u){
    for(var i=lane;i<256u;i+=64u){
      let r=row+i/8u; let c=col+i%32u;
      b[i]=0;
      if(i<${64*rows}u){
        a[i]=0;
        if(r<m && p+i%8u<k){a[i]=x[r*k+p+i%8u];}
      }
      if(c<n && p+i/32u<k){let inner=p+i/32u;
        ${gated
          ? "b[i]=w[inner*n+c/2u+(c%2u)*(n/2u)];"
          : "b[i]=w[select(inner*n+c,c*k+inner,(shape.w & 1u)!=0u)];"} }
    }
    workgroupBarrier();
    for(var j=0u;j<8u;j++){
      let i=j*32u+t.x*4u;
      let v=vec4f(b[i],b[i+1u],b[i+2u],b[i+3u]);
      for(var l=0u;l<${rows}u;l++){
        acc[l]+=a[(t.y+l*8u)*8u+j]*v;
      }
    }
    workgroupBarrier();
  }
  for(var l=0u;l<${rows}u;l++){
    let r=row+t.y+l*8u;
    ${gated ? `// Each adjacent accumulator pair holds one gate and up result.
    let width=n/2u;
    for(var j=0u;j<2u;j++){
      let c=col/2u+t.x*2u+j;
      if(r<m && c<width){
        let gate=acc[l][2u*j]+bias[c];
        let up=acc[l][2u*j+1u]+bias[width+c];
        let e=exp(-abs(gate));
        y[r*width+c]=gate*(select(e,1.0,gate>=0.0)/(1.0+e))*up;
      }
    }` : `for(var j=0u;j<4u;j++){
      let c=col+t.x*4u+j;
      if(r<m && c<n){var v=acc[l][j]+bias[c];
        ${gelu ? "if((shape.w & 2048u)!=0u){v=gelu(v);}" : ""}
        if((shape.w & 504u)!=0u){
          if((shape.w & 4u)!=0u){v=max(v,0.0);}
          v+=residual[r*n+c];
        }
        ${gelu ? "if((shape.w & 1024u)!=0u){v=gelu(v);}" : ""}
        y[r*n+c]=select(v,max(v,0.0),(shape.w & 2u)!=0u);}
    }`}
  }
}
`;
const reduceCode = `
var<workgroup> partial: array<f32,64>;
fn reduce(v:f32,lane:u32,maximum:bool)->f32{
  partial[lane]=v;
  workgroupBarrier();
  for(var s=32u;s>0u;s>>=1u){
    if(lane<s){
      let a=partial[lane];let b=partial[lane+s];
      if(maximum){partial[lane]=max(a,b);}else{partial[lane]=a+b;}
    }
    workgroupBarrier();
  }
  let total=partial[0];
  workgroupBarrier();
  return total;
}
`;
const softmaxCode = bindings + reduceCode + `
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) g:vec3u, @builtin(local_invocation_index) lane:u32){
  let n=shape.z;
  let start=g.x*n;
  var peak=x[start];
  for(var j=lane;j<n;j+=64u){peak=max(peak,x[start+j]);}
  let top=reduce(peak,lane,true);
  var values:array<f32,16>;
  var sum=0.0;
  for(var j=lane;j<n;j+=64u){
    // Differences below -104 round to zero. Avoid overflowing the subtraction.
    let logit=x[start+j];
    var v=0.0;
    if(logit>=top-104.0){v=exp(logit-top);}
    values[j/64u]=v;
    sum+=v;
  }
  let total=reduce(sum,lane,false);
  for(var j=lane;j<n;j+=64u){y[start+j]=values[j/64u]/total;}
}
`;
// Center before squaring to avoid cancellation.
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
    mean=reduce(sum,lane,false)/f32(n);
  }
  var squares=0.0;
  for(var j=lane;j<n;j+=64u){
    let d=(x[start+j]-origin)-mean;
    squares+=d*d;
  }
  let inv=inverseSqrt(reduce(squares,lane,false)/f32(n)+bitcast<f32>(shape.y));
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
// Each query head rotates its pairs. The first KV heads also rotate a key.
const rotaryCode = (cached) => `@group(0) @binding(0) var<storage,read_write> x: array<f32>;
@group(0) @binding(1) var<uniform> params: array<vec4u,3>;
${cached ? `@group(0) @binding(2) var<storage,read_write> keys:array<f32>;
@group(0) @binding(3) var<storage,read_write> vals:array<f32>;` : ""}
fn rotate(a:u32,b:u32,c:f32,s:f32) {
  let u=x[a]; let v=x[b];
  x[a]=u*c-v*s;
  x[b]=u*s+v*c;
}
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) g:vec3u,@builtin(local_invocation_index) lane:u32) {
  let d=params[0].y;
  let heads=params[1].y; let kv=params[1].z; let length=params[0].x/heads/params[1].x;
  let pos=params[2].z; let adjacent=(pos>>31u)!=0u;
  let token=g.x/heads; let head=g.x%heads;
  let start=(token*(heads+2u*kv)+head)*d;
  let offset=${cached ? "params[1].w-length" : "(pos&0x7fffffffu)"};
  let t=f32(offset+token%length);
  if(params[2].w!=0u){
    let exponent=-log2(bitcast<f32>(params[2].w))/f32(d/2u);
    for(var i=lane;i<d/2u;i+=64u){
      let angle=t*exp2(f32(i)*exponent);
      let c=cos(angle); let s=sin(angle);
      let a=start+select(i,2u*i,adjacent);
      let b=a+select(d/2u,1u,adjacent);
      rotate(a,b,c,s);
      if(head<kv){rotate(a+heads*d,b+heads*d,c,s);}
    }
  }
  ${cached ? `storageBarrier();
  if(head<kv){
    let dst=((token/length*kv+head)*(pos&0x7fffffffu)+offset+token%length)*d;
    for(var i=lane;i<d;i+=64u){
      keys[dst+i]=x[start+heads*d+i];
      vals[dst+i]=x[start+(heads+kv)*d+i];
    }
  }` : ""}
}`;

const attentionCode = (vector = false) => `@group(0) @binding(0) var<storage,read> query: array<${vector ? "vec4f" : "f32"}>;
@group(0) @binding(1) var<storage,read> key: array<${vector ? "vec4f" : "f32"}>;
@group(0) @binding(2) var<storage,read> value: array<f32>;
@group(0) @binding(3) var<storage,read_write> output: array<f32>;
@group(0) @binding(4) var<uniform> params: array<vec4u,3>;
@group(0) @binding(5) var<storage,read> residual: array<f32>;

var<workgroup> scores: array<f32,2048>;
${reduceCode}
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
  let stride=select(heads,heads+2u*kv,packed);
  let kvStride=select(kv,heads+2u*kv,packed);
  let kvHead=head/(heads/kv);
  let q=select(g.x,(batch*length+pos)*stride+head,(mode&20u)!=0u)*d;
  let out=select(g.x,token,(mode&8u)!=0u)*dv;
  let pitch=select(keys,params[2].z&0x7fffffffu,(mode&32u)!=0u);
  let interleaved=(mode&20u)!=0u && (mode&32u)==0u;
  let base=(batch*kv+kvHead)*pitch;
  let limit=select(keys,max(keys+pos+1u,length)-length,(mode&1u)!=0u);
  var largest=-3.402823466e38f;
  for(var j=lane;j<limit;j+=64u){
    let row=select(base+j,(batch*keys+j)*kvStride+kvHead+select(0u,heads,packed),interleaved);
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
      let row=select(base+j,(batch*keys+j)*kvStride+kvHead+select(0u,heads+kv,packed),interleaved);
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
    // A cold Chromium GPU process can report no adapter on its first request.
    if (adapter === null) {
      await new Promise(resolve => setTimeout(resolve, 250));
      adapter = await gpu.requestAdapter();
    }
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
  let reason;
  const dense = [];
  const plans = new PlanPool();
  function retire(code) {
    if (reason) return;
    reason = code;
    plans.clear();
    device.destroy();
  }
  device.lost.then(() => {
    retire("lost");
    if (notifyLoss && (reason === "lost" || reason === "gpu_error"))
      postMessage({ error: reason });
  });
  device.onuncapturederror = () => retire("gpu_error");
  function ready() {
    if (reason) throw fail(reason);
  }
  try {
    checkShape([1, 1, 1], limits);
    dense[4] = await compile(denseCode(false));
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
  let cachePipeline, rotaryPipeline, softmaxPipeline, normPipeline, attentionPipeline, smallPipeline, affinePipeline, affineGeluPipeline;
  async function upload(layers, cache, slot = 0) {
    ready();
    const { counts, bytes, output, work } = checkPlan(layers, limits);
    let cached, cursor, headElements;
    if (cache) {
      const [b,h,kv,n,d] = cache.dims;
      const norm = +(layers[0].eps !== undefined);
      const qkv = layers[norm], heads = layers[norm + 1], out = layers[norm + 2];
      const a = heads?.attention;
      if (out && ((out.flags !== 1 && out.flags !== 9) || out.attention || out.eps !== undefined ||
          out.shape[0] !== b*n || out.shape[1] !== h*d)) throw fail("shape");
      const [rms, gate, down] = layers.slice(norm + 3);
      if (rms && (out.flags !== 9 || rms.flags || rms.eps === undefined ||
          gate?.flags !== 8192 || down?.flags !== 1 + 8 * (norm + 4) ||
          down.eps !== undefined || down.attention || down.shape[2] !== out.shape[2] ||
          [rms, gate, down].some(l => l.shape[0] !== b*n))) throw fail("shape");
      if (layers.length !== norm + (rms ? 6 : out ? 3 : 2) || a?.[5] !== (out ? 25 : 17) ||
          layers[0].flags || heads.flags || qkv.flags || qkv.eps !== undefined || qkv.attention ||
          (norm && layers[0].shape[0] !== b*n) || qkv.shape[0] !== b*n ||
          a[0] !== b || a[1] !== h || a[2] !== kv || a[3] !== n ||
          heads.shape[1] !== d || (a[6] & 0x7fffffff)) throw fail("shape");
      headElements = b*h*n*d;
      cached = reserve(cache);
      cachePipeline ??= await compile(rotaryCode(true));
    }
    const keep = new Set();
    const slots = layers.map((layer, i) => {
      const { weights, bias, eps, attention, packed } = layer;
      const layout = projectionLayout(layer);
      const old = plans.source(slot)?.slots[i];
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
      const matrix = (!attention && eps === undefined && layer.flags !== 4096) || weights !== undefined
        ? retain(weights, old?.matrix, counts[i][1]) : undefined;
      const offset = bias !== undefined ? retain(bias, old?.offset, counts[i][2]) : undefined;
      if (packed && ((weights && !weights.subarray((weights.length / 10) * 8).every(Number.isFinite)) ||
          (bias && !bias.every(Number.isFinite)))) throw fail("input");
      return { layout, matrix, offset };
    });
    const kernels = [];
    for (const [i, layer] of layers.entries()) {
      const { shape, flags, eps, packed, attention } = layer;
      if (attention) {
        if (!cached && attention.length === 8) rotaryPipeline ??= await compile(rotaryCode(false));
        kernels[i] = attentionPipeline ??= await compile(attentionCode());
      } else if (eps !== undefined) kernels[i] = normPipeline ??= await compile(normCode);
      else if (flags === 4096) kernels[i] = softmaxPipeline ??= await compile(softmaxCode);
      else if (packed) kernels[i] = flags === 1024
        ? affineGeluPipeline ??= await compile(affineCode(true))
        : affinePipeline ??= await compile(affineCode(false));
      else if (smallBatch(layer, limits)) kernels[i] = smallPipeline ??= await compile(smallCode);
      else {
        const gated = flags === 8192, gelu = !!(flags & 3072);
        // Each strip covers eight rows of the 32-row dispatch tile.
        const strips = adapter.info.vendor === "apple" && shape[0] <= 8 ? 1 : 4;
        const key = strips + (gated ? 2 : gelu ? 1 : 0);
        kernels[i] = dense[key] ??= await compile(denseCode(gelu, gated, strips));
      }
    }
    const buffers = [...keep];
    const plan = {
      dispose(retain) {
        for (const b of buffers) if (!retain?.has(b)) b.destroy();
      },
    };
    plans.put(slot, bytes, plan, keep.size && keep);
    try {
      function allocate(size, usage) {
        const buffer = device.createBuffer({ size, usage });
        buffers.push(buffer);
        return buffer;
      }
      const first = allocate(counts[0][0] * 4, U.STORAGE | U.COPY_DST);
      const inputs = [];
      let previous = first;
      const stages = layers.flatMap(
        ({ shape, weights, bias, flags, eps, attention }, i) => {
          const softmax = flags === 4096;
          const norm = eps !== undefined;
          const kernel = kernels[i];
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
              ? [...shape, flags, ...attention, ...(attention.length === 6 ? [0, 0] : [])]
              : [...shape, flags],
          );
          if (norm) {
            new Float32Array(words.buffer)[1] = eps;
            if (weights) words[3] |= 512;
          }
          if (cached && attention) {
            words[9] |= 32;
            words[10] |= cache.capacity;
            cursor = params;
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
          const resources = softmax ? [previous, result, params] : [previous, matrix, offset, result, params];
          if (cached && attention) {
            resources[1] = cached.key;
            resources[2] = cached.value;
          }
          if (!layers[i].packed && !softmax && flags !== 8192) resources.push(residual);
          const group = device.createBindGroup({
            layout: kernel.getBindGroupLayout(0),
            entries: resources.map((buffer, i) => ({
              binding: softmax ? [0, 3, 4][i] : i,
              resource: { buffer },
            })),
          });
          const source = previous;
          previous = result;
          if (attention && (cached || attention.length === 8)) {
            const rotate = cached ? cachePipeline : rotaryPipeline;
            const rotation = device.createBindGroup({
              layout: rotate.getBindGroupLayout(0),
              entries: (cached ? [source, params, cached.key, cached.value] : [source, params]).map((buffer, binding) => ({ binding, resource: { buffer } })),
            });
            return [
              { group: rotation, kernel: rotate, cols: shape[0], rows: 1 },
              { group, kernel, cols: shape[0], rows: 1 },
            ];
          }
          if (layers[i].packed || kernel === smallPipeline)
            return { group, kernel, cols: Math.ceil(shape[2] / 4), rows: shape[0] };
          return {
            group,
            kernel,
            cols: softmax || norm || attention ? shape[0] : Math.ceil(shape[2] / 32),
            rows: softmax || norm || attention ? 1 : Math.ceil(shape[0] / 32),
          };
        },
      );
      const read = allocate(previous.size, U.COPY_DST | U.MAP_READ);
      if (buffers.reduce((sum, b) => sum + b.size, 0) !== bytes) throw fail("limits");
      Object.assign(plan, { slots, first, stages, output, read, result: previous, cached, cursor, cache, work, headElements });
    } catch {
      retire("allocation");
      throw fail(reason);
    }
  }
  const caches = new Map();
  let reservedElements = 0, scratch;
  const storage = U.STORAGE | U.COPY_DST;
  const buffer = (size, usage = storage) => device.createBuffer({ size, usage });
  function reserve(cache) {
    const { reserved } = checkCache(cache, limits);
    const { slot, capacity, start, dims: [b,h,kv,,d] } = cache;
    let layer = caches.get(slot);
    const layout = [capacity, b, h, kv, d].join();
    if (layer ? layer.layout !== layout || start > layer.length : start !== 0)
      throw fail("stale");
    if (!layer && reservedElements + 2 * reserved > 2 ** 24) throw fail("limits");
    if (!layer) {
      layer = { layout, key: buffer(reserved * 4), value: buffer(reserved * 4) };
      caches.set(slot, layer);
      reservedElements += 2 * reserved;
    }
    return layer;
  }
  async function attend(cache, [q, k, v]) {
    ready();
    const { rows, scale, output } = checkCache(cache, limits);
    const { capacity, start, dims } = cache;
    const [b, h, kv, n, d] = dims;
    input(q, output);
    input(k, b * kv * n * d);
    input(v, k.length);
    const layer = reserve(cache);
    attentionPipeline ??= await compile(attentionCode());
    if (scratch?.output !== output) {
      if (scratch) {
        for (const buf of [scratch.first, scratch.result, scratch.read, scratch.params])
          buf.destroy();
      }
      const bytes = (output + guard) * 4;
      const result = buffer(bytes, storage | U.COPY_SRC);
      device.queue.writeBuffer(result, output * 4, new Uint32Array(guard).fill(0xdeadbeef));
      scratch = {
        output, result, first: buffer(output * 4),
        read: buffer(bytes, U.COPY_DST | U.MAP_READ),
        params: buffer(48, U.UNIFORM | U.COPY_DST),
      };
    }
    const { first, params, result } = scratch;
    if (layer.first !== first) {
      layer.first = first;
      layer.group = device.createBindGroup({
        layout: attentionPipeline.getBindGroupLayout(0),
        entries: [first, layer.key, layer.value, result, params, first].map(
          (buffer, binding) => ({ binding, resource: { buffer } }),
        ),
      });
    }
    for (let i = 0; i < b * kv; i++) {
      const offset = (i * capacity + start) * d * 4;
      device.queue.writeBuffer(layer.key, offset, k, i * n * d, n * d);
      device.queue.writeBuffer(layer.value, offset, v, i * n * d, n * d);
    }
    device.queue.writeBuffer(params, 0, Uint32Array.of(
      rows, d, d, 0, b, h, kv, start + n, scale, 33, capacity, 0,
    ));
    const stages = [{ group: layer.group, kernel: attentionPipeline, cols: rows, rows: 1 }];
    const values = await run(q, { ...scratch, stages });
    layer.length = start + n;
    return values;
  }
  async function project(x, cache, slot) {
    if (!cache) return run(x, plans.get(slot));
    const current = plans.get(cache.slot);
    const layer = reserve(cache);
    if (current?.cached !== layer || current.cache.dims[3] !== cache.dims[3])
      throw fail("stale");
    const end = cache.start + cache.dims[3];
    if (current.work + 2 * current.headElements * cache.start > 2 ** 30) throw fail("limits");
    device.queue.writeBuffer(current.cursor, 28, Uint32Array.of(end));
    const values = await run(x, current);
    layer.length = end;
    return values;
  }
  async function run(x, plan) {
    ready();
    if (!plan) throw fail("stale");
    const { first, stages, output, read, result: final } = plan;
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
    const result = await run(Float32Array.of(2), plans.get(0));
    if (result[0] !== 5) throw fail("probe");
    plans.clear();
  } catch (error) {
    retire("probe");
    throw error;
  }
  return {
    info,
    upload,
    attend,
    run: project,
    device, compile, ready,
    dispose: () => retire("disposed"),
  };
}

let session;
let busy = false;
self.onmessage = async ({ data: { id, op, layers, x, cache, slot } }) => {
  if (busy) return postMessage({ id, error: "busy" });
  busy = true;
  try {
    if (op === "open" && !session) {
      session = await openGPU("webgpu");
      postMessage({ id, version: 19, limits: session.info.limits });
    } else if (op === "attend") {
      const values = await session.attend(cache, x);
      postMessage({ id, values }, [values.buffer]);
    } else if (op === "run") {
      if (!Number.isSafeInteger(slot) || (cache ? slot !== cache.slot || slot <= 0 : slot > 0))
        throw fail("shape");
      if (layers !== undefined) await session.upload(layers, cache, slot);
      const values = await session.run(x, cache, slot);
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

export { affineCode, attentionCode, fail, input, normCode, openGPU, reduceCode };
