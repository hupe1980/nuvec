// Serve next to the unpacked npm package and the native example's block.bin.
export async function trial() {
  const started = performance.now();
  const worker = new Worker(import.meta.url, { type: "module" });
  try {
    return await new Promise((resolve, reject) => {
      worker.onerror = e => reject(Error(e.message));
      worker.onmessage = ({ data }) => {
        if (data.error) reject(Error(data.error));
        else if (data.ready) worker.postMessage(performance.now() - started);
        else resolve(data);
      };
    });
  } finally { worker.terminate(); }
}

function check(value, message) {
  if (!value) throw Error(message);
}

async function rejects(fn, code) {
  try { await fn(); } catch (e) {
    check(e.code === code, String(e));
    return;
  }
  throw Error("expected " + code);
}

async function run(startup) {
  const { decoder } = await import("./package/webgpu/decoder.js");
  const wasm = (await WebAssembly.instantiateStreaming(fetch("./package/wasm/language.wasm"))).instance.exports;
  const file = await (await fetch("./block.bin")).arrayBuffer();
  const offset = file.byteLength - 2 * 65 * 4096;
  const weights = new Uint32Array(file, 0, offset / 4);
  const x = new Float32Array(file, offset, 65 * 1024);
  const reference = new Float32Array(file, offset + x.byteLength);
  let submits = 0, maps = 0, bytes = 0, uploads = 0, worst = 0;
  let device, bindings = 0, dispatches = 0;
  const { dispatchWorkgroups } = GPUComputePassEncoder.prototype;
  GPUComputePassEncoder.prototype.dispatchWorkgroups = function (...args) {
    dispatches++;
    return dispatchWorkgroups.apply(this, args);
  };
  const { createBindGroup } = GPUDevice.prototype;
  GPUDevice.prototype.createBindGroup = function (...args) {
    bindings++;
    return createBindGroup.apply(this, args);
  };
  const { requestDevice } = GPUAdapter.prototype;
  GPUAdapter.prototype.requestDevice = async function (...args) {
    return device = await requestDevice.apply(this, args);
  };
  const { submit, writeBuffer } = GPUQueue.prototype;
  const { mapAsync } = GPUBuffer.prototype;
  GPUQueue.prototype.submit = function (...args) { submits++; return submit.apply(this, args); };
  GPUQueue.prototype.writeBuffer = function (...args) {
    uploads += (args[4] ?? args[2].length) * 4;
    return writeBuffer.apply(this, args);
  };
  GPUBuffer.prototype.mapAsync = function (...args) {
    maps++;
    bytes += this.size;
    return mapAsync.apply(this, args);
  };
  const make = (layout = [16,8,128], params = weights) => decoder(wasm, params, layout);
  await rejects(() => make([16,7,128]), "shape");
  await rejects(() => make([16,8,2 ** 32 + 128]), "shape");
  await rejects(() => make(undefined, weights.subarray(1)), "weights");
  check(!submits && !uploads, "invalid plan dispatched");
  // Four query heads, two KV heads, 256 hidden and 768 intermediate.
  // Zero projections leave only the two residual connections.
  const small = [4,2,128];
  const count = 2*256 + 2*128 + (256*(512+256+256) + 512*256 + 3*256*768)/64*10;
  await rejects(() => make(small, weights), "weights");
  await rejects(() => make(small, async () => {}), "shape");
  check(!device, "invalid block opened an adapter");
  const tiny = await make(small, new Uint32Array(count));
  try {
    const handle = tiny.start(3);
    const input = Float32Array.from({ length: 768 }, (_, i) => i/512);
    for (const [at, end] of [[0, 512], [512, 768]]) {
      const row = await tiny.append(handle, input.subarray(at, end));
      check(row.length === 256 && row.every((v,i) => v === input[end-256+i]), "small residual");
    }
  } finally { tiny.dispose(); }
  submits = maps = bytes = uploads = 0;
  const begin = performance.now();
  const block = await make();
  const cold = performance.now() - begin;
  const prepared = uploads;
  const prefill = [], decode = [], fresh = [];
  async function compare(handle, at, end, samples, model = block) {
    const before = [maps, bytes, submits, uploads, dispatches];
    const t = performance.now();
    const row = await model.append(handle, x.subarray(at * 1024, end * 1024));
    samples.push(performance.now() - t);
    check(maps === before[0]+1 && bytes === before[1]+4096 && submits === before[2]+1, "transfer");
    check(dispatches - before[4] === 13, "expected fused head and MLP dispatches");
    check(uploads - before[3] === (end-at)*4096 + 11*16 + 32, "unexpected upload");
    check(row.length === 1024, "length");
    for (let j = 0; j < row.length; j++) {
      const delta = Math.abs(row[j] - reference[(end-1)*1024+j]);
      check(delta <= 0.001, "row " + end + " channel " + j + " delta " + delta);
      worst = Math.max(worst, delta);
    }
  }
  const first = block.start(65);
  await rejects(() => block.append(first, x.subarray(1)), "shape");
  check(submits === 1, "invalid input dispatched");
  for (let i=0; i<65; i++) await compare(first, i, i+1, decode);
  const full = submits;
  await rejects(() => block.append(first, x.subarray(0,1024)), "shape");
  check(full === submits, "overflow dispatched");
  block.cancel(first);
  for (const n of [1,32,33,65,32,32,32,32]) {
    const before = bindings;
    const id = block.start(65);
    await compare(id, 0, n, prefill);
    if (n < 65) await compare(id, n, n+1, decode);
    check(bindings - before === 2, "only key rotation and attention need new bindings");
    block.cancel(id);
  }
  for (let i=0; i<100; i++) {
    const old = block.start(65);
    const pending = block.append(old, x.subarray(1024,2048));
    block.cancel(old);
    await rejects(() => pending, "stale");
    const id = block.start(65);
    block.cancel(old);
    await rejects(() => block.append(old, x), "stale");
    await compare(id, 0, 1, []);
    block.cancel(id);
  }
  const last = block.start(65);
  device.destroy();
  await device.lost;
  await rejects(() => block.append(last, x), "stale");
  await rejects(() => block.start(65), "disposed");
  block.dispose();
  for (let i=0; i<5; i++) {
    const t = performance.now();
    const model = await make();
    try { await compare(model.start(), 0, 32, [], model); }
    finally { model.dispose(); }
    fresh.push(performance.now()-t);
  }
  return { startup, cold, prepared, resident: block.residentBytes, prefill, decode, fresh, worst, maps, submits, bytes };
}

if (typeof document === "undefined") {
  self.onmessage = ({ data }) => run(data).then(
    result => postMessage(result),
    e => postMessage({ error: String(e) + " " + e.stack }),
  );
  postMessage({ ready: true });
}
