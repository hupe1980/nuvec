import { affineCode, attentionCode, fail, input, normCode, openGPU, reduceCode } from "./worker.js";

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
  let inv=inverseSqrt(reduce(a*a+b*b,lane,false)/128.0+1e-6);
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
              // Later chunks need only K and V from the last layer.
              if (prefill && layer === layers.at(-1)) break;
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
          // The last pass ended at the value-cache copy.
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
