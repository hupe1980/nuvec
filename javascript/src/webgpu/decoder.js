import { affineCode, fail, input, normCode, openGPU, reduceCode } from "./worker.js";

// Each lane owns one rotary pair. Keep the RMS reduction order and
// write keys directly into the current request's cache.
const headCode = half => (half ? "enable f16;" : "") + reduceCode + `
@group(0) @binding(0) var<storage,read> x: array<f32>;
@group(0) @binding(1) var<storage,read> scale: array<f32>;
@group(0) @binding(2) var<storage,read_write> y: array<${half ? "f16" : "f32"}>;
@group(0) @binding(3) var<uniform> shape: vec4u;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) g:vec3u, @builtin(local_invocation_index) lane:u32){
  let i=g.x*128u+lane;
  let a=x[i];
  let b=x[i+64u];
  let inv=inverseSqrt(reduce(a*a+b*b,lane,false)/128.0+1e-6);
  let u=a*inv*scale[lane];
  let v=b*inv*scale[lane+64u];
  let angle=f32(shape.y+i/shape.z)*pow(1e6,-f32(lane)/64.0);
  let c=cos(angle);
  let s=sin(angle);
  y[shape.w+i]=${half ? "f16" : ""}(u*c-v*s);
  y[shape.w+i+64u]=${half ? "f16" : ""}(v*c+u*s);
}
`;

// One group per query and head over the interleaved [token, head] cache. Each lane keeps a
// running softmax over every 64th key, so the context needs no score table. Two rounds of
// eight-way sums then join the lanes, eight vectors at a time. Past PART_KEYS a single query
// splits its keys over several groups, whose sums `gatherCode` joins.
const PART_KEYS = 128, PARTS = 4;
const cached = half => `
@group(0) @binding(1) var<storage,read> key: array<${half ? "vec4h" : "vec4f"}>;
@group(0) @binding(2) var<storage,read> value: array<${half ? "vec4h" : "vec4f"}>;`;
const attentionCode = (split, half) => (half ? "enable f16;" : "") + reduceCode + cached(half) + `
@group(0) @binding(0) var<storage,read> query: array<vec4f>;
@group(0) @binding(3) var<storage,read_write> output: array<vec4f>;
@group(0) @binding(4) var<uniform> params: array<vec4u,2>;

var<workgroup> parts: array<vec4f,512>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) g:vec3u, @builtin(local_invocation_index) lane:u32){
  let rows=params[0].x;let d=params[0].y/4u;let heads=params[0].z;let kv=params[0].w;
  let scale=bitcast<f32>(params[1].y);
  let count=${split ? "params[1].z" : "1u"};let part=${split ? "g.y" : "0u"};
  let pos=g.x%rows;let head=g.x/rows;
  let limit=params[1].x+pos+1u-rows;
  let base=(pos*heads+head)*d;let shared_head=head/(heads/kv);
  var q:array<vec4f,32>;
  var acc:array<vec4f,32>;
  for(var i=0u;i<d;i++){q[i]=query[base+i]*scale;}
  var peak=-3.402823466e38f;
  var sum=0.0;
  let span=(limit+count*64u-1u)/(count*64u)*64u;
  for(var j=part*span+lane;j<min(limit,(part+1u)*span);j+=64u){
    let row=(j*kv+shared_head)*d;
    var products=vec4f();
    for(var i=0u;i<d;i++){products+=q[i]*vec4f(key[row+i]);}
    let score=products.x+products.y+products.z+products.w;
    if(score>peak){
      let keep=exp(peak-score);
      for(var i=0u;i<d;i++){acc[i]*=keep;}
      sum*=keep;
      peak=score;
    }
    let weight=exp(score-peak);
    for(var i=0u;i<d;i++){acc[i]+=weight*vec4f(value[row+i]);}
    sum+=weight;
  }
  let top=reduce(peak,lane,true);
  let keep=exp(peak-top);
  let total=reduce(sum*keep,lane,false);
  let row=lane/8u*8u;
  for(var first=0u;first<d;first+=8u){
    for(var i=0u;i<8u;i++){parts[lane*8u+i]=acc[first+i]*keep;}
    workgroupBarrier();
    var v=vec4f();
    for(var i=0u;i<8u;i++){v+=parts[(row+i)*8u+lane%8u];}
    workgroupBarrier();
    parts[lane]=v;
    workgroupBarrier();
    if(lane<8u){
      for(var i=8u;i<64u;i+=8u){v+=parts[lane+i];}
      output[${split ? "(head*count+part)*(d+1u)" : "base"}+first+lane]=v${split ? "" : "/total"};
    }
    workgroupBarrier();
  }
  ${split ? "if(lane==0u){output[(head*count+part)*(d+1u)+d]=vec4f(top,total,0,0);}" : ""}
}
`;

const gatherCode = `
@group(0) @binding(0) var<storage,read> part: array<vec4f>;
@group(0) @binding(1) var<storage,read_write> output: array<vec4f>;
@group(0) @binding(2) var<uniform> params: array<vec4u,2>;

@compute @workgroup_size(32)
fn main(@builtin(workgroup_id) g:vec3u, @builtin(local_invocation_index) i:u32){
  let d=params[0].y/4u;let count=params[1].z;
  let base=g.x*count*(d+1u);
  var top=part[base+d].x;
  for(var p=1u;p<count;p++){top=max(top,part[base+p*(d+1u)+d].x);}
  var v=vec4f();
  var total=0.0;
  for(var p=0u;p<count;p++){
    let at=base+p*(d+1u);
    let keep=exp(part[at+d].x-top);
    v+=part[at+i]*keep;
    total+=part[at+d].y*keep;
  }
  if(i<d){output[g.x*d+i]=v/total;}
}
`;

// One group per eight queries of a head: they share each read of a key and a value. Every lane
// scores one of 64 keys for all eight, then sums 32 of the values for one vector of features.
// The running maxima make the context unbounded here too.
const eight = (line, join = "\n    ") => Array.from({ length: 8 }, (_, r) =>
  line(r, `[${r >> 2}].${"xyzw"[r & 3]}`)).join(join);
const pair = "array<vec4f,2>";
const batchCode = half => (half ? "enable f16;" : "") + cached(half) + `
@group(0) @binding(0) var<storage,read> query: array<vec4f>;
@group(0) @binding(3) var<storage,read_write> output: array<f32>;
@group(0) @binding(4) var<uniform> params: array<vec4u,2>;

var<workgroup> rowsOf: array<${pair},64>;
var<workgroup> joined: array<${pair},8>;
var<workgroup> halves: array<vec4f,256>;
const low=-3.402823466e38f;

// Eight lanes join eight rows each, then every lane joins the eight results.
fn reduce(v:${pair},lane:u32,maximum:bool)->${pair}{
  rowsOf[lane]=v;
  workgroupBarrier();
  if(lane<8u){
    var a=rowsOf[lane*8u];
    for(var i=1u;i<8u;i++){
      let b=rowsOf[lane*8u+i];
      if(maximum){a[0]=max(a[0],b[0]);a[1]=max(a[1],b[1]);}else{a[0]+=b[0];a[1]+=b[1];}
    }
    joined[lane]=a;
  }
  workgroupBarrier();
  var a=joined[0];
  for(var i=1u;i<8u;i++){
    let b=joined[i];
    if(maximum){a[0]=max(a[0],b[0]);a[1]=max(a[1],b[1]);}else{a[0]+=b[0];a[1]+=b[1];}
  }
  workgroupBarrier();
  return a;
}

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) g:vec3u, @builtin(local_invocation_index) lane:u32){
  let rows=params[0].x;let d=params[0].y/4u;let heads=params[0].z;let kv=params[0].w;
  let scale=bitcast<f32>(params[1].y);
  let tiles=(rows+7u)/8u;
  let first=g.x%tiles*8u;let head=g.x/tiles;let shared_head=head/(heads/kv);
  let past=params[1].x-rows;
  let limit=past+min(first+8u,rows);
  let seen=array<vec4u,2>(past+first+vec4u(1u,2u,3u,4u),past+first+vec4u(5u,6u,7u,8u));
  ${eight(r => `let q${r}=(min(first+${r}u,rows-1u)*heads+head)*d;`)}
  let feature=lane%32u;let half=lane/32u*32u;
  var peak=${pair}(vec4f(low),vec4f(low));
  var sum:${pair};
  ${eight(r => `var acc${r}=vec4f();`)}
  for(var chunk=0u;chunk<limit;chunk+=64u){
    let j=chunk+lane;
    var s=${pair}(vec4f(low),vec4f(low));
    if(j<limit){
      let row=(j*kv+shared_head)*d;
      ${eight(r => `var t${r}=vec4f();`)}
      for(var i=0u;i<d;i++){
        let k=vec4f(key[row+i]);
        ${eight(r => `t${r}+=query[q${r}+i]*k;`)}
      }
      let one=vec4f(scale);
      s[0]=select(vec4f(dot(t0,one),dot(t1,one),dot(t2,one),dot(t3,one)),vec4f(low),vec4u(j)>=seen[0]);
      s[1]=select(vec4f(dot(t4,one),dot(t5,one),dot(t6,one),dot(t7,one)),vec4f(low),vec4u(j)>=seen[1]);
    }
    let found=reduce(s,lane,true);
    let top=${pair}(max(peak[0],found[0]),max(peak[1],found[1]));
    let keep=${pair}(exp(peak[0]-top[0]),exp(peak[1]-top[1]));
    let w=${pair}(exp(s[0]-top[0]),exp(s[1]-top[1]));
    sum=${pair}(sum[0]*keep[0]+w[0],sum[1]*keep[1]+w[1]);
    peak=top;
    rowsOf[lane]=w;
    workgroupBarrier();
    ${eight((r, at) => `acc${r}*=keep${at};`)}
    for(var i=half;i<half+32u && chunk+i<limit;i++){
      let v=vec4f(value[((chunk+i)*kv+shared_head)*d+feature]);
      let w=rowsOf[i];
      ${eight((r, at) => `acc${r}+=w${at}*v;`)}
    }
    workgroupBarrier();
  }
  let total=reduce(sum,lane,false);
  if(lane>=32u){
    ${eight(r => `halves[feature*8u+${r}u]=acc${r};`)}
  }
  workgroupBarrier();
  if(lane<32u){
    let acc=array<vec4f,8>(${eight((r, at) => `(acc${r}+halves[feature*8u+${r}u])/total${at}`, ",")});
    for(var r=0u;r<8u && first+r<rows;r++){
      let to=(((first+r)*heads+head)*d+feature)*4u;
      for(var c=0u;c<4u;c++){output[to+c]=acc[r][c];}
    }
  }
}
`;

// One group covers 32 rows by 32 columns, or 16 columns of both gated matrices. It decodes 64
// weights of each column into shared memory once, in f16 where the device has it; sums stay f32.
function tileCode(gated, half) {
  const four = fn => [0, 1, 2, 3].map(fn).join("");
  const real = half ? "vec4h" : "vec4f";
  const read = m => `codes=vec4u(${four(i => `${m}[at[${i}]*8u+word],`)});
      scale=bitcast<vec4f>(vec4u(${four(i => `${m}[total*8u+at[${i}]],`)}));
      offset=bitcast<vec4f>(vec4u(${four(i => `${m}[total*9u+at[${i}]],`)}));`;
  return `${half ? "enable f16;" : ""}
@group(0) @binding(0) var<storage,read> x: array<vec4f>;
@group(0) @binding(1) var<storage,read> w: array<u32>;
@group(0) @binding(2) var<storage,read> ${gated ? "up: array<u32>" : "bias: array<f32>"};
@group(0) @binding(3) var<storage,read_write> y: array<f32>;
@group(0) @binding(4) var<uniform> shape: vec4u;
var<workgroup> tile: array<${real},512>;
${gated ? "var<workgroup> other: array<vec4f,128>;" : ""}

@compute @workgroup_size(8,8)
fn main(@builtin(workgroup_id) g:vec3u, @builtin(local_invocation_id) t:vec3u){
  let groups=shape.y/64u;let total=groups*shape.z;
  let row=g.y*32u+t.y*4u;let word=t.y;
  let col=g.x*${gated ? 16 : 32}u+${gated ? "t.x%4u" : "t.x"}*4u;
  ${four(r => `let row${r}=min(row+${r}u,shape.x-1u)*groups*16u;var sum${r}=vec4f();`)}
  for(var k=0u;k<groups;k++){
    let at=vec4u(col,col+1u,col+2u,col+3u)*groups+k;
    var codes:vec4u;var scale:vec4f;var offset:vec4f;
    ${gated ? `if(t.x<4u){${read("w")}}else{${read("up")}}` : read("w")}
    for(var i=0u;i<8u;i++){
      tile[(word*8u+i)*8u+t.x]=${real}(vec4f((codes>>vec4u(i*4u))&vec4u(15))*scale+offset);
    }
    workgroupBarrier();
    for(var i=0u;i<16u;i++){
      ${four(j => `let w${j}=vec4f(tile[(i*4u+${j}u)*8u+t.x]);`)}
      ${four(r => `let x${r}=x[row${r}+k*16u+i];
      ${four(j => `sum${r}=fma(vec4f(x${r}[${j}]),w${j},sum${r});`)}`)}
    }
    workgroupBarrier();
  }
  ${gated ? `let slot=(t.y*4u+t.x%4u)*4u;
  if(t.x>=4u){${four(r => `other[slot+${r}u]=sum${r};`)}}
  workgroupBarrier();
  if(t.x>=4u){return;}` : ""}
  ${four(r => `if(row+${r}u<shape.x){
    let to=(row+${r}u)*shape.z+col;
    let v=${gated ? `sum${r}/(1.0+exp(-sum${r}))*other[slot+${r}u]`
      : `sum${r}+vec4f(${four(i => `bias[col+${i}u],`)})`};
    ${four(i => `y[to+${i}u]=v[${i}];`)}
  }
  `)}
}
`;
}

// New values join the cache.
const storeCode = half => `${half ? "enable f16;" : ""}
@group(0) @binding(0) var<storage,read> x: array<vec4f>;
@group(0) @binding(1) var<storage,read_write> y: array<${half ? "vec4h" : "vec4f"}>;
@group(0) @binding(2) var<uniform> params: array<vec4u,2>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g:vec3u){
  y[params[1].w+g.x]=${half ? "vec4h" : "vec4f"}(x[g.x]);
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

// Up to this many rows the row kernels finish first.
const TILE_ROWS = 14;
const floatBits = (v) => new Uint32Array(Float32Array.of(v).buffer)[0];

// Internal module entry only. The Wasm module is the packaged language runtime,
// never supplied by a message. The fixed graph bounds all buffer products.
export async function decoder(wasm, weights, layout, model) {
  if (!Array.isArray(layout) || layout.length !== 3 ||
      !layout.every(v => Number.isSafeInteger(v) && v > 0 && v <= 2048))
    throw fail("shape");
  const ptr = wasm.decoder_block(...layout, 0, 1);
  if (!ptr) throw fail("shape");
  const [heads, kv, hidden, ff, tile, context] = new Uint32Array(wasm.memory.buffer, ptr, 6);
  const width = layout[2];
  const rowBytes = hidden * 4;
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
  const session = await openGPU("webgpu", navigator.gpu, false, ["shader-f16"]);
  const { device, compile, info: { limits } } = session;
  const U = GPUBufferUsage, queue = device.queue;
  const slots = [], params = [], layers = [], modelGroups = [];
  let allocated = 0, cacheBytes;
  let active, position, capacity, busy = 0, submitted = 0, disposed = false;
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
    if (limits.maxComputeWorkgroupSizeX < 64 || limits.maxComputeWorkgroupStorageSize < 10240 ||
        limits.maxUniformBufferBindingSize < 32 || limits.maxComputeWorkgroupsPerDimension < Math.max(tile * ff / 64, full ? vocab / 4 : 0) ||
        steps.some(({ count, n }) => Math.max(count, tile * n) * 4 >
          Math.min(limits.maxStorageBufferBindingSize, limits.maxBufferSize))) throw fail("limits");
    const half = device.features.has("shader-f16");
    cacheBytes = kv * width * (half ? 2 : 4);
    const [linear, norm, head, keyHead, store, join, attention, split, gather, batch, tiled, gate, tiledGate] = await Promise.all([
      compile(affineCode(false)), compile(normCode), compile(headCode(false)), half ? compile(headCode(true)) : undefined, compile(storeCode(half)),
      compile(joinCode), compile(attentionCode(false, half)), full && compile(attentionCode(true, half)), full && compile(gatherCode),
      compile(batchCode(half)),
      full && compile(tileCode(false, half)),
      compile(affineCode(false, true)), full && compile(tileCode(true, half)),
    ]);
    const partial = full && buffer(PARTS * heads * (width + 4), U.STORAGE);
    const zeros = buffer(full ? vocab : ff);
    // Two model steps can be in flight, each with its own readback.
    const reads = Array.from({ length: full ? 2 : 1 }, () => buffer(full ? 1 : hidden, U.MAP_READ | U.COPY_DST));
    slots[0] = buffer(tile * hidden, U.STORAGE | U.COPY_DST | U.COPY_SRC);
    for (const step of steps) {
      const { op, a, b, out, n, count, offset } = step;
      if (count && !full) {
        for (let i = 0; i < (op === 6 ? 2 : 1); i++) {
          params[b + i] = buffer(count);
          queue.writeBuffer(params[b + i], 0, weights, offset + i * count, count);
        }
      }
      step.kernel = out === 1 ? keyHead ?? head : [null, linear, norm, head, attention, join, gate][op];
      if (op !== 5) step.uniform = buffer(op === 4 ? 8 : 4, U.UNIFORM | U.COPY_DST);
      if (out !== 1) slots[out] = buffer(op === 2 ? slots[a].size / 4 : tile * n,
        U.STORAGE | U.COPY_SRC);
    }
    const language = full && await weights({ device, compile, buffer, limits, params, slots,
      linear, norm, zeros, vocab, hidden, tile });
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
        io[2] = device.createBuffer({ size: capacity * cacheBytes, usage: U.STORAGE });
        modelGroups[i] ??= [];
        layers.push({ slots: io, groups: modelGroups[i], kvGroups: [], params: params.slice(i * 11, i * 11 + 11) });
      }
      position = 0;
      active = Symbol();
      return active;
    }
    function run(pass, kernel, table, binding, args, x, y = 1) {
      table[binding] ??= device.createBindGroup({
        layout: kernel.getBindGroupLayout(0),
        entries: args.map((buffer, binding) => ({ binding, resource: { buffer } })),
      });
      pass.setPipeline(kernel);
      pass.setBindGroup(0, table[binding]);
      pass.dispatchWorkgroups(x, y);
    }
    // Without `x` the step reads the token the previous one selected, on the GPU: it can be
    // submitted before that token reaches the host.
    async function append(handle, x, prefill = false) {
      if (!active || active !== handle) throw fail("stale");
      const chained = full && x === undefined && !prefill;
      if (busy > +chained) throw fail("busy");
      const at = position;
      const rows = chained ? 1 : full ? x?.length : x?.length / hidden;
      if (chained) {
        if (!at) throw fail("input");
      } else if (full) {
        if (!(x instanceof Uint32Array) || rows > tile || !x.every(id => id < vocab)) throw fail("input");
      } else input(x, rows * hidden);
      if ((prefill && !full) || !Number.isInteger(rows) || rows < 1 || rows > tile || at + rows > capacity || !wasm.decoder_block(...layout, at, rows)) throw fail("shape");
      busy++;
      try {
        const encoder = device.createCommandEncoder();
        if (full) language.feed(encoder, x);
        const pass = encoder.beginComputePass();
        if (full) language.embed(pass, rows);
        else queue.writeBuffer(slots[0], 0, x);
        for (const layer of layers) {
          const { slots, params } = layer;
          for (const step of steps) {
            const { op, a, b, out, k, n, uniform } = step;
            const gated = op === 6;
            const multi = op === 4 ? rows > 4 : (op === 1 || gated) && tiled && rows > TILE_ROWS;
            const kernel = multi ? (op === 4 ? batch : gated ? tiledGate : tiled) : step.kernel;
            const binding = multi ? out + slots.length : out;
            const src = slots[a], dst = slots[out];
            let args, shape, cols, groups = 1, parts = 1;
            if (op === 1 || gated) {
              args = [src, params[b], gated ? params[b+1] : zeros, dst, uniform];
              shape = [rows, k, n, 0];
              cols = n / (multi ? (gated ? 16 : 32) : 4);
              groups = multi ? Math.ceil(rows / 32) : rows;
            } else if (op === 2) {
              args = [src, params[b], zeros, dst, uniform, zeros];
              cols = rows * src.size / (tile * k * 4);
              shape = [cols, floatBits(1e-6), n, 512];
            } else if (op === 4) {
              if (full && rows === 1) parts = Math.min(PARTS, Math.ceil((at + 1) / PART_KEYS));
              args = [src, slots[1], slots[2], parts > 1 ? partial : dst, uniform];
              cols = heads * (multi ? Math.ceil(rows / 8) : rows);
              groups = parts;
              shape = [rows, width, heads, kv, at + rows, floatBits(1 / Math.sqrt(width)), parts, at * kv * width / 4];
            } else if (op === 3) {
              args = [src, params[b], dst, uniform];
              cols = rows * n / k;
              shape = [op, at, n, out === 1 ? at * n : 0];
            } else {
              args = [src, slots[b], dst];
              cols = rows * n / 64;
            }
            if (uniform && layer === layers[0]) queue.writeBuffer(uniform, 0, Uint32Array.from(shape));
            if (op === 4) {
              run(pass, store, layer.kvGroups, 0, [slots[b], slots[2], uniform], rows * kv * width / 256);
              // Later chunks need only K and V from the last layer.
              if (prefill && layer === layers.at(-1)) break;
            }
            // Bindings of the KV buffers may not survive cancellation or a capacity change.
            const table = out === 1 || op === 4 ? layer.kvGroups : layer.groups;
            run(pass, parts > 1 ? split : kernel, table, parts > 1 ? out + 2 * slots.length : binding, args, cols, groups);
            if (parts > 1) run(pass, gather, layer.groups, out + slots.length, [partial, dst, uniform], heads);
          }
        }
        if (prefill) {
          pass.end();
          queue.submit([encoder.finish()]);
          position += rows;
          return;
        }
        const read = reads[submitted++ % reads.length];
        if (full) language.select(encoder, pass, rows, layers.at(-1).slots.at(-1), read);
        else {
          pass.end();
          encoder.copyBufferToBuffer(slots.at(-1), (rows - 1) * rowBytes, read, 0, rowBytes);
        }
        queue.submit([encoder.finish()]);
        position += rows;
        await read.mapAsync(GPUMapMode.READ);
        try {
          session.ready();
          if (disposed || handle !== active) throw fail("stale");
          if (full) return new Uint32Array(read.getMappedRange())[0];
          return new Float32Array(read.getMappedRange()).slice();
        } finally { read.unmap(); }
      } catch (error) {
        cancel(handle);
        throw error;
      } finally { busy--; }
    }
    return { start, append, cancel, dispose, residentBytes };
  } catch (error) {
    dispose();
    throw error;
  }
}
