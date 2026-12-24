import { read } from "./wasm/assets.js";
import { decoder } from "./webgpu/decoder.js";

const fail = code => Object.assign(Error(code), { code });
const digest = data => crypto.subtle.digest("SHA-256", data);
async function verify(bytes, hex) {
  const hash = new Uint8Array(await digest(bytes));
  if (!hash.every((v, i) => v === parseInt(hex.slice(i*2, i*2+2), 16))) throw fail("checkpoint");
}

let rust, model, eos;
function put(bytes) {
  const address = rust.reserve_data(bytes.byteLength);
  if (!address) throw fail("context");
  new Uint8Array(rust.memory.buffer, address, bytes.byteLength).set(bytes);
}
function get(address) {
  if (!address) throw fail("context");
  const memory = rust.memory.buffer;
  const length = new DataView(memory).getInt32(address, true);
  if (length < 0) throw Object.assign(fail("context"), { overflow: -length });
  return memory.slice(address + 4, address + 4 + length);
}

// Rust has checked every tensor and returned file-ordered upload ranges.
// Authenticate the concatenated SHA-256 digests of 16 MiB chunks before
// allowing the first inference. The tokenizer and header are pinned separately.
export async function upload(file, ranges, expected, { device, buffer, params, limits }) {
  const chunk = 16 << 20;
  const hashes = new Uint8Array(32 * Math.ceil(file.size / chunk));
  const max = Math.min(limits.maxBufferSize, limits.maxStorageBufferBindingSize);
  if (ranges.some((v, i) => i % 6 === 1 && v * 4 > max)) throw fail("limits");
  const readChunk = base => file.slice(base, base + chunk).arrayBuffer();
  let bytes = await readChunk(0);
  let i = 0;
  for (let base = 0; base < file.size; base += chunk) {
    const end = base + bytes.byteLength;
    // Join all three jobs before the next write, including the final queue drain.
    const [hash, next] = await Promise.all([
      digest(bytes),
      end < file.size ? readChunk(end) : undefined,
      write(bytes, base, end),
    ]);
    hashes.set(new Uint8Array(hash), base / chunk * 32);
    bytes = next;
  }
  await verify(hashes, expected);

  async function write(bytes, base, end) {
    while (i < ranges.length && ranges[i+2] < end) {
      const [id, words, offset, length, dest, unit] = ranges.subarray(i, i+6);
      const start = Math.max(offset, base);
      const count = (Math.min(offset + length, end) - start) / unit;
      const target = params[id] ??= buffer(words);
      let values;
      if (unit === 4) values = new Uint32Array(bytes, start - base, count);
      else {
        const bf = new Uint16Array(bytes, start - base, count);
        values = new Uint32Array(count);
        for (let j = 0; j < count; j++) values[j] = bf[j] << 16;
      }
      device.queue.writeBuffer(target, (dest + (start-offset)/unit)*4, values);
      if (offset + length > end) break;
      i += 6;
    }
    await device.queue.onSubmittedWorkDone();
  }
}

const gather = (width, vocab) => `
@group(0) @binding(0) var<storage,read> ids: array<u32>;
@group(0) @binding(1) var<storage,read> w: array<u32>;
@group(0) @binding(2) var<storage,read_write> x: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g:vec3u) {
  let pos=ids[g.y]*${width}u+g.x;
  let code=(w[pos/8u]>>((pos%8u)*4u))&15u;
  let groups=${vocab * width / 64}u;
  x[g.y*${width}u+g.x]=f32(code)*bitcast<f32>(w[groups*8u+pos/64u])
                           +bitcast<f32>(w[groups*9u+pos/64u]);
}`;

// Ties go to the lower index, including across lanes.
const greedy = vocab => `
@group(0) @binding(0) var<storage,read> logits: array<f32>;
@group(0) @binding(1) var<storage,read_write> token: array<u32>;
var<workgroup> best: array<u32,64>;
fn winner(a:u32,b:u32)->u32 {
  return select(a,b,logits[b]>logits[a] || (logits[b]==logits[a] && b<a));
}
@compute @workgroup_size(64)
fn main(@builtin(local_invocation_index) lane:u32) {
  var id=lane;
  for(var i=lane+64u;i<${vocab}u;i+=64u){id=winner(id,i);}
  best[lane]=id;
  for(var n=32u;n>0u;n/=2u){
    workgroupBarrier();
    if(lane<n){best[lane]=winner(best[lane],best[lane+n]);}
  }
  if(lane==0u){token[0]=best[0];}
}`;

async function output({ device, compile, buffer, params, slots, linear, norm, zeros, hidden: width, vocab, tile }) {
  const [lookup, argmax] = await Promise.all([compile(gather(width, vocab)), compile(greedy(vocab))]);
  const ids = buffer(tile), last = buffer(width), hidden = buffer(width);
  const logits = buffer(vocab), token = buffer(1, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);
  function uniform(...fields) {
    const u = buffer(4, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
    device.queue.writeBuffer(u, 0, Uint32Array.from(fields));
    return u;
  }
  function bind(kernel, ...args) {
    const group = device.createBindGroup({
      layout: kernel.getBindGroupLayout(0),
      entries: args.map((buffer, binding) => ({ binding, resource: { buffer } })),
    });
    return (pass, x, y = 1) => {
      pass.setPipeline(kernel);
      pass.setBindGroup(0, group);
      pass.dispatchWorkgroups(x, y);
    };
  }
  const [scale, tied] = params.slice(-2);
  const embed = bind(lookup, ids, tied, slots[0]);
  const eps = new Uint32Array(Float32Array.of(1e-6).buffer)[0];
  const normalize = bind(norm, last, scale, zeros, hidden, uniform(1, eps, width, 512), zeros);
  const project = bind(linear, hidden, tied, zeros, logits, uniform(1, width, vocab, 0));
  const select = bind(argmax, logits, token);
  return {
    // The host's token ids, or the one the previous step selected.
    feed(encoder, input) {
      if (input) device.queue.writeBuffer(ids, 0, input);
      else encoder.copyBufferToBuffer(token, 0, ids, 0, 4);
    },
    embed(pass, rows) { embed(pass, width/64, rows); },
    select(encoder, pass, rows, outputSlot, read) {
      pass.end();
      encoder.copyBufferToBuffer(outputSlot, (rows-1)*width*4, last, 0, width*4);
      const head = encoder.beginComputePass();
      normalize(head, 1);
      project(head, vocab/4);
      select(head, 1);
      head.end();
      encoder.copyBufferToBuffer(token, 0, read, 0, 4);
    },
  };
}

async function open({ weights, tokenizer, checkpoint }) {
  if (!(weights instanceof Blob) || weights.size < 8 || weights.size > (384 << 20) ||
      !(tokenizer instanceof Blob) || !tokenizer.size || tokenizer.size > (16 << 20))
    throw fail("checkpoint");
  const prefix = await weights.slice(0, 8).arrayBuffer();
  const length = Number(new DataView(prefix).getBigUint64(0, true)) + 8;
  if (length % 4 || length > (1 << 20) || length >= weights.size) throw fail("checkpoint");
  const bytes = await read(new URL("./wasm/language.wasm", import.meta.url),
    LANGUAGE_ID, AbortSignal.timeout(30000), true);
  rust = (await WebAssembly.instantiate(bytes)).instance.exports;
  const header = new Uint8Array(await weights.slice(0, length).arrayBuffer());
  await verify(header, checkpoint.headerSHA256);
  put(header);
  const address = rust.decoder_layout(weights.size);
  if (!address) throw fail("checkpoint");
  const layout = new Uint32Array(get(address));
  const [depth, vocab, heads, keys, width] = layout;
  eos = checkpoint.eos;
  if (!Number.isInteger(eos) || eos < 0 || eos >= vocab) throw fail("checkpoint");
  const json = new Uint8Array(await tokenizer.arrayBuffer());
  await verify(json, checkpoint.tokenizerSHA256);
  put(json);
  if (!rust.load_tokenizer()) throw fail("checkpoint");
  model = await decoder(rust, async gpu => {
    await upload(weights, layout.subarray(6), checkpoint.chunksSHA256, gpu);
    return output(gpu);
  }, [heads, keys, width], { depth, vocab });
  return model.residentBytes;
}

// The decoder takes up to this many tokens per step.
const CHUNK = 256;

// A submitted prefill resolves immediately. Yield a task so queued stop
// messages can run without waiting for GPU completion or reading logits.
export async function prefill(model, handle, input, shouldStop) {
  while (input.length > CHUNK) {
    await model.append(handle, input.subarray(0, CHUNK), true);
    if (shouldStop) {
      // scheduler.yield() can prioritize its continuation over a queued Stop.
      if (globalThis.scheduler?.postTask)
        await globalThis.scheduler.postTask(() => {}, { priority: "background" });
      else await new Promise(resolve => setTimeout(resolve, 0));
      if (shouldStop()) return null;
    }
    input = input.subarray(CHUNK);
  }
  return input;
}

async function generate({ prompt, maxTokens, stream, cancellable }) {
  if (!(prompt instanceof Uint8Array) || !prompt.length || !Number.isInteger(maxTokens) || maxTokens < 1) throw fail("context");
  put(prompt);
  let input = new Uint32Array(get(rust.tokenize(maxTokens)));
  const promptTokens = input.length;
  const positions = promptTokens + maxTokens - 1;
  const tokens = [];
  let text = "";
  const utf8 = new TextDecoder("utf-8", { ignoreBOM: true });
  function emit(id) {
    const chunk = utf8.decode(get(rust.decode_token(id)));
    text += chunk;
    if (stream && chunk) postMessage({ id: active, chunk });
  }
  const handle = model.start(positions);
  let next;
  try {
    if (input.length > 65) {
      input = await prefill(model, handle, input, cancellable ? () => stopping : undefined);
      if (!input) return;
    }
    next = model.append(handle, input);
    for (let i = 0; i < maxTokens; i++) {
      // Submit the following step before waiting, so the GPU never idles for the host.
      const current = next;
      next = i + 1 < maxTokens ? model.append(handle) : undefined;
      next?.catch(() => {});
      const id = await current;
      if (stopping) return;
      if (id === eos) break;
      tokens.push(id);
      emit(id);
    }
    emit(0xffffffff);
    return { text, tokens, promptTokens, finishReason: tokens.length === maxTokens ? "length" : "eos" };
  } finally {
    // Its readback buffer must be free before the next request.
    await next?.catch(() => {});
    model.cancel(handle);
  }
}

// Only acknowledge a stop after generate's finally block has dropped the KV cache.
let active = 0, completed = 0, stopping = false;
self.onmessage = async ({ data }) => {
  const { id } = data;
  if (data.stop) {
    if (active === id) stopping = true;
    else if (completed === id) postMessage({ id, stopped: true });
    return;
  }
  if (active || id !== completed + 1) return postMessage({ id, error: "runtime" });
  active = id;
  try {
    const result = await (model ? generate(data) : open(data));
    postMessage(stopping ? { id, stopped: true } : { id, result });
  } catch (e) {
    if (e.code === "context" && Number.isInteger(e.overflow)) postMessage({ id, overflow: e.overflow });
    else postMessage({ id, error: typeof e.code === "string" ? e.code : "runtime" });
  } finally {
    completed = id;
    active = 0;
    stopping = false;
  }
};
