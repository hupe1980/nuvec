import assert from "node:assert/strict";
// Import must work during server rendering without browser APIs or network access.
for (const name of ["fetch", "Worker", "navigator"]) {
  Object.defineProperty(globalThis, name, {
    get() {
      throw new Error("Unexpected access to " + name);
    },
  });
}
const lazy = await import("nuvec/lazy");
const nv = await import("nuvec");
assert.equal(nv.array, lazy.array);
assert.equal(nv.nn, lazy.nn);
await Promise.all([lazy.ready(), nv.ready()]);

// Load the browser entry directly. GPU planning and checkpoint I/O must work
// before CPU initialization, even with no browser globals or network.
const browser = await import(
  new URL("./lazy.js", import.meta.resolve("nuvec"))
);
const lazyInput = browser.array([
  [1, 2],
  [3, 4],
]);
// A resident read must work without fetch, a worker, or CPU initialization.
const ownedRead = await lazyInput.eval();
ownedRead.fill(0);
assert.deepEqual(await lazyInput.eval({ device: "cpu" }), Float32Array.of(1, 2, 3, 4));
await assert.rejects(lazyInput.eval({ signal: AbortSignal.abort() }), { name: "AbortError" });
await assert.rejects(lazyInput.eval({ device: "gpu" }), /matmul/);
await assert.rejects(lazyInput.eval({ device: "unknown" }), /Choose/);
const prediction = lazyInput.matmul([[2], [1]]).add([1]);
const lazyFile = browser.saveSafetensors(new Map([["x", lazyInput]]));
assert.deepEqual(browser.loadSafetensors(lazyFile).get("x").toList(), [
  [1, 2],
  [3, 4],
]);
function fragmented(bytes) {
  let i = 0;
  return new Response(new ReadableStream({
    pull(controller) {
      if (i === bytes.length) controller.close();
      else controller.enqueue(bytes.subarray(i, ++i));
    },
  }), { headers: { "Content-Length": "1" } });
}
const scalarFile = browser.saveSafetensors(new Map([["y", browser.array(7)]]));
const [dense, scalar] = await Promise.all(
  [lazyFile, scalarFile].map((bytes) => browser.loadSafetensors(fragmented(bytes))),
);
assert.deepEqual(dense.get("x").toList(), [[1, 2], [3, 4]]);
assert.equal(scalar.get("y").item(), 7);
// Reuse the planner after the header has been parsed and before the payload arrives.
const boundary = lazyFile.length - 16;
const paused = new Response(new ReadableStream({
  start(c) { c.enqueue(lazyFile.subarray(0, boundary)); },
  pull(c) {
    browser.loadSafetensors(scalarFile);
    c.enqueue(lazyFile.subarray(boundary));
    c.close();
  },
}, { highWaterMark: 0 }));
assert.deepEqual((await browser.loadSafetensors(paused)).get("x").toList(), [[1, 2], [3, 4]]);
for (const status of [206, 404]) {
  const response = new Response(lazyFile, { status });
  await assert.rejects(browser.loadSafetensors(response), new RegExp(String(status)));
  assert.equal(response.body.locked, false);
}
for (const bytes of [lazyFile.slice(0, 7), lazyFile.slice(0, -1), new Uint8Array([...lazyFile, 0])])
  await assert.rejects(browser.loadSafetensors(new Response(bytes)), RangeError);
const huge = new TextEncoder().encode('{"x":{"dtype":"F32","shape":[16777216],"data_offsets":[0,67108864]}}');
const prefix = new Uint8Array(8 + huge.length);
new DataView(prefix.buffer).setBigUint64(0, BigInt(huge.length), true);
prefix.set(huge, 8);
const malformed = lazyFile.slice(0, boundary);
malformed[8] = 0;
for (const invalid of [prefix, malformed, new Uint8Array(8).fill(255), "wrong chunk"]) {
  let cancelled = false;
  const response = new Response(new ReadableStream({
    start(c) { c.enqueue(invalid); },
    pull() { throw Error("unexpected payload read"); },
    cancel() { cancelled = true; },
  }, { highWaterMark: 0 }));
  await assert.rejects(browser.loadSafetensors(response), /Safetensors/);
  assert.equal(cancelled, true);
  assert.equal(response.body.locked, false);
}
const owned = new Response(lazyFile);
const owner = owned.body.getReader();
await assert.rejects(browser.loadSafetensors(owned), TypeError);
assert.equal(owned.body.locked, true);
owner.releaseLock();
await browser.loadSafetensors(owned);
await assert.rejects(browser.loadSafetensors(owned), TypeError);
const interrupted = new Response(new ReadableStream({
  pull(c) { c.error(Error("transfer interrupted")); },
}));
await assert.rejects(browser.loadSafetensors(interrupted), /transfer interrupted/);
assert.equal(interrupted.body.locked, false);
assert.throws(() => prediction.evalSync(), /nv.ready/);
await assert.rejects(prediction.eval({ device: "gpu" }), {
  code: "unavailable",
});
assert.throws(() => prediction.evalSync(), /nv.ready/);
for (const logits of [lazyInput, prediction]) {
  await assert.rejects(logits.softmax().eval({ device: "gpu" }), { code: "unavailable" });
}
for (const logits of [browser.array([1]), browser.array(new Float32Array(1025), [1, 1025])]) {
  await assert.rejects(logits.softmax().eval({ device: "gpu" }), { code: "unsupported_graph" });
}
await assert.rejects(browser.ready(), { code: "asset_origin" });
assert.deepEqual(Object.keys(nv), [
  "array",
  "doctor",
  "grad",
  "loadSafetensors",
  "nn",
  "ready",
  "rope",
  "saveSafetensors",
  "scaledDotProductAttention",
  "swiglu",
  "valueAndGrad",
  "withDevice",
]);
function projection({ x, weights, bias, shape: [m, k, n] }) {
  return nv
    .array(x, [m, k])
    .matmul(nv.array(weights, [k, n]))
    .add(bias)
    .evalSync();
}

const input = {
  x: new Float32Array([0, 1, 2, 3, 4]).subarray(1),
  weights: new Float32Array([2, 1]),
  bias: new Float32Array([1]),
  shape: [2, 2, 1],
};

assert.deepEqual(projection(input), new Float32Array([5, 11]));
assert.deepEqual(
  projection({
    ...input,
    weights: new Float32Array([2, -1, 1, 2]),
    bias: new Float32Array([1, 2]),
    shape: [2, 2, 2],
  }),
  new Float32Array([5, 5, 11, 7]),
);
for (const shape of [
  [0, 2, 1],
  [1, 1, 1],
  [1, 1, 2 ** 30],
  [2, 2.1, 1],
]) {
  assert.throws(() => projection({ ...input, shape }), RangeError);
}
assert.throws(() => projection({ ...input, x: {} }), TypeError);

const backing = new Float32Array([42, 3, 5, 7, 11, 99]);
const weights = backing.subarray(1, 5);
const result = projection({
  ...input,
  weights,
  bias: new Float32Array([0, 0]),
  shape: [2, 2, 2],
});
assert.deepEqual(result, new Float32Array([17, 27, 37, 59]));
result.fill(0);
assert.deepEqual(backing, new Float32Array([42, 3, 5, 7, 11, 99]));

const { runInNewContext } = await import("node:vm");
const foreign = runInNewContext("new Float32Array([1, 2, 3, 4])");
assert.deepEqual(
  projection({ ...input, x: foreign }),
  new Float32Array([5, 11]),
);
const fake = Object.create(Float32Array.prototype, {
  length: { value: 4 },
  [Symbol.toStringTag]: { value: "Float32Array" },
});
assert.throws(() => projection({ ...input, x: fake }), TypeError);
const short = Object.defineProperty(new Float32Array(2), "length", {
  value: 4,
});
assert.throws(() => projection({ ...input, x: short }), RangeError);
const detached = new Float32Array(4);
structuredClone(detached.buffer, { transfer: [detached.buffer] });
assert.throws(() => projection({ ...input, x: detached }), RangeError);
assert.throws(
  () =>
    nv
      .array(new Float32Array(97 * 257), [97, 257])
      .matmul(nv.array(new Float32Array(257 * 673), [257, 673]))
      .evalSync(),
  /smaller/,
);
assert.throws(
  () =>
    nv
      .array(new Float32Array(4097), [4097, 1])
      .matmul(nv.array(new Float32Array(4097), [1, 4097])),
  /64 MiB/,
);
assert.equal(
  projection({
    x: new Float32Array(256 * 256),
    weights: new Float32Array(256 * 256),
    bias: new Float32Array(256),
    shape: [256, 256, 256],
  }).length,
  256 * 256,
);

// Include a scalar tail. Intermediate float32 rounding would lose the unit.
assert.deepEqual(
  projection({
    x: new Float32Array([1, -(2 ** 24)]),
    weights: new Float32Array(10).fill(1),
    bias: new Float32Array(5).fill(2 ** 24),
    shape: [1, 2, 5],
  }),
  new Float32Array(5).fill(1),
);

const { createSession: openGPU } = await import(
  new URL("./webgpu/index.js", import.meta.resolve("nuvec"))
);
await assert.rejects(openGPU({ backend: "gpu" }), { code: "backend" });
await assert.rejects(openGPU({ backend: "webgpu" }), { code: "unavailable" });
const { createSession } = await import(
  new URL("./wasm/index.js", import.meta.resolve("nuvec"))
);
await assert.rejects(createSession({ backend: "gpu" }), { code: "backend" });
await assert.rejects(
  createSession({ backend: "wasm", signal: AbortSignal.abort() }),
  { code: "cancelled" },
);

// Exercise the exact Wasm payload installed from the tarball without a browser.
const { readFile } = await import("node:fs/promises");
const { createHash } = await import("node:crypto");
const entry = new URL("./wasm/index.js", import.meta.resolve("nuvec"));
const source = await readFile(entry, "utf8");
async function asset(name) {
  const bytes = await readFile(new URL(name, entry));
  const digest = createHash("sha256").update(bytes).digest("hex");
  assert.ok(source.includes(JSON.stringify([bytes.length, digest])), name);
  return bytes;
}
await asset("worker.js");
await asset("cpu.wasm");
const v = nv.array([1, 2, 3]);
const [loss, dx] = nv.valueAndGrad((x) => x.multiply(x).sum())(v);
assert.equal(loss.item(), 14);
assert.deepEqual(dx.toList(), [2, 4, 6]);
assert.equal("tolist" in dx, false);
assert.deepEqual(
  nv
    .grad((x) => x.multiply(x).add(x).sum())(v)
    .toList(),
  [3, 5, 7],
);
assert.deepEqual(
  nv
    .grad(() => nv.array(1))(v)
    .toList(),
  [0, 0, 0],
);
const matrix = nv.array(foreign, [2, 2]);
const w = nv.array([[2], [1]]);
const y = matrix.matmul(w).add([1]);
foreign.fill(0);
assert.deepEqual(y.shape, [2, 1]);
assert.equal(y.dtype, "float32");
assert.deepEqual(y.toList(), [[5], [11]]);
matrix.evalSync().fill(42);
assert.deepEqual(matrix.toList(), [
  [1, 2],
  [3, 4],
]);
assert.deepEqual(
  nv
    .grad((x) => x.matmul(w).sum())(matrix)
    .toList(),
  [
    [2, 1],
    [2, 1],
  ],
);
assert.deepEqual(
  nv
    .grad((x) => matrix.matmul(x).sum())(w)
    .toList(),
  [[4], [6]],
);
assert.deepEqual(
  nv
    .grad((x) => matrix.multiply(x).sum())(nv.array([0, 1]))
    .toList(),
  [4, 6],
);
assert.equal(
  nv
    .grad((x) => x.add(matrix).sum())(nv.array(1))
    .item(),
  4,
);
assert.throws(() => nv.array([[1], [1, 2]]), /rows/);
assert.throws(() => nv.array([1, "1"]), TypeError);
assert.throws(() => nv.array([1], [1, 2]), RangeError);
assert.throws(() => matrix.matmul(v), /matmul/);
assert.throws(() => matrix.add(v), /matching/);
assert.throws(() => v.item(), /one element/);
assert.throws(() => nv.grad((x) => x)(v), {
  code: "non_scalar_loss", message: /scalar/,
});
assert.throws(() => nv.array([[1, 2]]).add([3, 4, 5]), { code: "shape" });
for (const device of ["wasm", "webgpu", "cuda", "metal", "unknown"]) {
  await assert.rejects(y.eval({ device }), /Choose/);
  await assert.rejects(
    nv.withDevice(device, () => {}),
    /Choose/,
  );
}
await assert.rejects(v.sum().eval({ device: "gpu" }), /matmul/);
await assert.rejects(y.eval({ device: "cpu", signal: AbortSignal.abort() }), {
  name: "AbortError",
});
await assert.rejects(y.eval({ device: "gpu" }), /cpu device/);
assert.deepEqual(await y.eval(), Float32Array.of(5, 11));
// A consumer sharing the signal cannot hide a real abort from an active worker.
for (const scoped of [false, true]) {
  const controller = new AbortController();
  const { signal } = controller;
  signal.addEventListener("abort", event => event.stopImmediatePropagation());
  await nv.withDevice("cpu", async device => {
    const pending = y.eval({ device, signal: scoped ? undefined : signal });
    controller.abort();
    await assert.rejects(pending, { code: "cancelled" });
  }, { signal: scoped ? signal : undefined });
}
let stale;
await nv.withDevice("cpu", async (device) => {
  stale = device;
  assert.equal(device.backend, "wasm");
  assert.equal(device.name, "cpu");
  assert.deepEqual(
    await matrix.multiply(matrix).add([2, 3]).sum().eval({ device }),
    Float32Array.of(40),
  );
  await assert.rejects(y.eval(), { code: "busy" });
});
await assert.rejects(y.eval({ device: stale }), /live/);
await assert.rejects(y.eval({ device: { name: "cpu" } }), /live/);
assert.deepEqual(await y.eval(), y.evalSync());

// Exercise the README shipped to registry users from the installed package.
const readme = await readFile(
  new URL("./README.md", import.meta.resolve("nuvec")),
  "utf8",
);
assert.match(readme, /^npm install nuvec$/m);
assert.doesNotMatch(readme, /rustup|pack\.sh|\.tgz/);
const { execFileSync } = await import("node:child_process");
function example(heading) {
  const section = readme.split("\n## ").find(s => s.startsWith(heading + "\n"));
  const code = section?.match(/```js\n([\s\S]*?)\n```/);
  assert.ok(code, heading);
  return code[1];
}
// Without the native add-on, the Node entry points say what to install.
for (const { load } of [await import("nuvec/lm"), await import("nuvec/speech")]) {
  await assert.rejects(load("model"), { code: "not_built" });
}
execFileSync(process.execPath, ["--conditions=browser", "--input-type=module", "-e", `
  import assert from "node:assert/strict";
  import { loadDecoder } from "nuvec/lm";
  await assert.rejects(loadDecoder({ weights: new Blob(), tokenizer: new Blob() }),
    { code: "checkpoint" });
`]);
const runExample = (code) =>
  execFileSync(process.execPath, ["--input-type=module", "-e", code], {
    encoding: "utf8",
    timeout: 30000,
  });
runExample(`
  import * as nv from "nuvec/lazy";
  Uint8Array.fromHex=undefined;
  const file=nv.saveSafetensors(new Map([["x",nv.array([14])]]));
  if(nv.loadSafetensors(file).get("x").item()!==14)throw Error("planner decode");
  const x=nv.array([[2,3]]).matmul([[1],[4]]);
  if((await x.eval())[0]!==14||x.item()!==14)throw Error("lazy CPU");
`);
assert.equal(runExample(example("Differentiate a function")).trim(), "14 [ 2, 4, 6 ]");
assert.equal(
  runExample(`
    import * as nv from "nuvec";
    const y = nv.array([[1, 2], [3, 4]]).matmul([[2], [1]]).add([1]);
    console.log(String(await y.eval()));
  `).trim(),
  "5,11",
);

assert.equal(
  runExample(example("Run a neural network") + "\nconsole.log(String(predictions));").trim(),
  "0,1,1,0",
);
const model = new nv.nn.Sequential(
  new nv.nn.Linear(
    [
      [1, -1],
      [-1, 1],
    ],
    [0, 0],
  ),
  new nv.nn.ReLU(),
  new nv.nn.Linear([[1, 1]], [0]),
);
const xorInputs = nv.array([
  [0, 0],
  [0, 1],
  [1, 0],
  [1, 1],
]);
const predictions = model.forward(xorInputs);
assert.deepEqual(predictions.toList(), [[0], [1], [1], [0]]);
assert.deepEqual(await predictions.eval(), Float32Array.of(0, 1, 1, 0));
const scores = nv.array([
  [1000, 1000],
  [-1000, -1000],
]);
assert.deepEqual(new nv.nn.Softmax().forward(scores).toList(), [
  [0.5, 0.5],
  [0.5, 0.5],
]);
const softmaxGrad = nv.grad((x) => x.softmax().multiply([1, 0]).sum());
assert.deepEqual(softmaxGrad(scores).toList(), [
  [0.25, -0.25],
  [0.25, -0.25],
]);
const geluGrad = nv
  .grad((x) => x.gelu().sum())(nv.array([-1, 0, 1]))
  .toList();
for (const [i, expected] of [-0.08331547, 0.5, 1.08331547].entries()) {
  assert.ok(Math.abs(geluGrad[i] - expected) < 1e-6);
}
assert.ok(Math.abs(nv.array(1).gelu().item() - 0.8413447) < 1e-6);
assert.deepEqual(
  nv
    .grad((x) => x.relu().sum())(nv.array([-1, 1]))
    .toList(),
  [0, 1],
);
assert.deepEqual(
  nv
    .grad((x) => model.forward(x).sum())(nv.array([[1, 0]]))
    .toList(),
  [[1, -1]],
);
assert.throws(() => new nv.nn.Linear([[1, 2]], [1, 2]), /bias/);
assert.throws(() => model.forward(nv.array([[1]])), /inputs/);
function checkpoint(header, data = [2, 1, 2]) {
  const json = new TextEncoder().encode(header);
  const bytes = new Uint8Array(9 + json.length + data.length * 4).subarray(1);
  const view = new DataView(bytes.buffer, 1);
  view.setBigUint64(0, BigInt(json.length), true);
  bytes.set(json, 8);
  data.forEach((v, i) => view.setFloat32(8 + json.length + 4 * i, v, true));
  return bytes;
}
const weightHeader =
  '"weight":{"dtype":"F32","shape":[1,2],"data_offsets":[0,8]}';
const biasHeader = '"bias":{"dtype":"F32","shape":[1],"data_offsets":[8,12]}';
const header = "{" + biasHeader + "," + weightHeader + "}";
// Skip leading, internal and trailing Rust alignment ranges, even across chunks.
const padded = checkpoint(JSON.stringify({
  b: { dtype: "F32", shape: [], data_offsets: [12, 16] },
  __nuvec_pad_0: { dtype: "U8", shape: [4], data_offsets: [0, 4] },
  a: { dtype: "F32", shape: [], data_offsets: [4, 8] },
  __nuvec_pad_1: { dtype: "U8", shape: [4], data_offsets: [8, 12] },
  __nuvec_pad_2: { dtype: "U8", shape: [4], data_offsets: [16, 20] },
}), [0, 17, 0, -23, 0]);
for (const response of [fragmented(padded), new Response(padded)]) {
  const values = await nv.loadSafetensors(response);
  assert.deepEqual([...values].map(([key, t]) => [key, t.item()]), [["a", 17], ["b", -23]]);
}
await assert.rejects(nv.loadSafetensors(fragmented(padded.slice(0, -1))), /Truncated/);
assert.equal((await nv.loadSafetensors(fragmented(checkpoint("{}", [])))).size, 0);
const sourceBytes = checkpoint(header);
const tensors = nv.loadSafetensors(sourceBytes);
sourceBytes.fill(0);
const restored = nv.nn.Linear.fromWeights(tensors);
assert.equal(restored.weight, tensors.get("weight"));
assert.equal(restored.bias, tensors.get("bias"));
const layers = new Map([
  ...tensors,
  ["encoder.fc.weight", nv.array([[2, 3]])],
]);
const named = nv.nn.Linear.fromWeights(layers, "encoder.fc");
assert.equal(named.weight, layers.get("encoder.fc.weight"));
assert.equal(named.bias, undefined);
layers.clear();
assert.deepEqual(named.forward(nv.array([[1, 2]])).toList(), [[8]]);
assert.throws(() => nv.nn.Linear.fromWeights(tensors, "head"), /head\.weight/);
for (const prefix of [".head", "head.", "net..0"])
  assert.throws(() => nv.nn.Linear.fromWeights(tensors, prefix), /prefix/);
assert.throws(() => nv.nn.Linear.fromWeights(new Map([["weight", [[1]]]])), TypeError);
for (const bias of [undefined, null, [1]]) {
  const invalid = new Map(tensors).set("bias", bias);
  assert.throws(() => nv.nn.Linear.fromWeights(invalid), /bias/);
}
assert.throws(() => nv.nn.Linear.fromWeights(new Map(tensors).set("bias", nv.array([1, 2]))), /one bias/);
if (
  String(
    await restored
      .forward(
        nv.array([
          [1, 2],
          [3, 4],
        ]),
      )
      .eval(),
  ) !== "6,12"
)
  throw Error("checkpoint");
for (const invalid of [
  header.replace("[0,8]", "[4294967296,4294967304]"),
  header.replace("[0,8]", "[1,9]"),
  header.replace("[1,2]", "[4294967297,2]"),
  header.replace("[1,2]", "[1,1,1,1,1,1,1,1,2]"),
  header.replace("F32", "I32"),
  header.replace("bias", "weight"),
  header.replace("8,12", "4,8"),
  header.replace('{"dtype"', '{"dtype":"F32","dtype"'),
  " " + header,
])
  assert.throws(() => nv.loadSafetensors(checkpoint(invalid)), RangeError);
assert.throws(
  () => nv.loadSafetensors(checkpoint(header).subarray(0, -1)),
  RangeError,
);
assert.throws(
  () => nv.loadSafetensors(checkpoint(header, [2, 1, 2, 3])),
  RangeError,
);
assert.throws(
  () => nv.loadSafetensors(new Uint8Array(10).fill(255)),
  RangeError,
);
assert.throws(
  () => nv.loadSafetensors(new Uint8Array(new SharedArrayBuffer(12))),
  TypeError,
);
assert.throws(() => nv.loadSafetensors(new Float32Array(20)), TypeError);
assert.throws(
  () =>
    nv.loadSafetensors(
      checkpoint(
        "{" +
          Array.from(
            { length: 4097 },
            (_, i) =>
              '"' +
              i +
              '":{"dtype":"F32","shape":[],"data_offsets":[' +
              i * 4 +
              "," +
              (i + 1) * 4 +
              "]}",
          ).join(",") +
          "}",
        Array(4097).fill(1),
      ),
    ),
  /4096/,
);
const special = nv.loadSafetensors(
  checkpoint(
    header
      .replace("bias", "__proto__")
      .replace("[1]", "[]")
      .replace("weight", "π"),
  ),
);
assert.equal(special.get("__proto__").item(), 2);
assert.deepEqual(special.get("π").toList(), [[2, 1]]);
assert.equal(nv.loadSafetensors(checkpoint(header)).size, 2);

const trainX = nv.array([[1], [2]]);
const target = nv.array([[2], [4]]);
const fitLoss = (weight) =>
  nv.nn.mseLoss(new nv.nn.Linear(weight).forward(trainX), target);
const initial = nv.array([[0]]);
const [cost, slope] = nv.valueAndGrad(fitLoss)(initial);
assert.equal(cost.item(), 10);
assert.deepEqual(slope.toList(), [[-10]]);
const updated = initial.subtract(slope.multiply(0.2));
assert.equal((await fitLoss(updated).eval())[0], 0);
const sample = nv.array([
  [1, 2],
  [3, 4],
]);
assert.equal(
  nv.nn
    .mseLoss(
      sample,
      nv.array([
        [0, 0],
        [0, 0],
      ]),
    )
    .item(),
  7.5,
);
const normalize = (v) => v.subtract([1, 2]).divide(2).mean();
assert.equal(normalize(sample).item(), 0.5);
assert.deepEqual(nv.grad(normalize)(sample).toList(), [
  [0.125, 0.125],
  [0.125, 0.125],
]);
assert.equal(nv.array(7).mean().item(), 7);
assert.throws(() => sample.divide([1, 2, 3]), /equal shapes/);
assert.throws(() => nv.nn.mseLoss(trainX, nv.array([2, 4])), /equal shapes/);
assert.throws(() => nv.nn.mseLoss(trainX, [2, 4]), /two tensors/);

// Parameter positions remain independent even if values alias or share a graph.
{
  const x = nv.array([[0], [2]]);
  const y = nv.array([[1], [3]]);
  const w = nv.array([[0]]);
  const b = nv.array([0]);
  let calls = 0;
  const objective = (weight, bias) => {
    calls++;
    return nv.nn.mseLoss(new nv.nn.Linear(weight, bias).forward(x), y);
  };
  const indices = [1, 0];
  const step = nv.valueAndGrad(objective, indices);
  indices.reverse();
  const [value, [db, dw]] = step(w, b);
  assert.equal(calls, 1);
  assert.equal(value.item(), 5);
  assert.deepEqual(dw.toList(), [[-6]]);
  assert.deepEqual(db.toList(), [-4]);
  const next = step(
    w.subtract(dw.multiply(0.125)),
    b.subtract(db.multiply(0.125)),
  );
  assert.equal(next[0].item(), 0.625);
  assert.deepEqual(nv.grad(objective, 1)(w, b).toList(), [-4]);
  assert.deepEqual(nv.grad(objective)(w, b).toList(), [[-6]]);
  const z = nv.array(3);
  const partials = nv.grad((a, b) => a.multiply(2).add(b), [0, 1]);
  assert.deepEqual(
    partials(z, z).map((t) => t.item()),
    [2, 1],
  );
  assert.deepEqual(
    partials(z, z.multiply(2)).map((t) => t.item()),
    [2, 1],
  );
  assert.equal(
    nv
      .grad((a) => a.add(z))(z)
      .item(),
    1,
  );
  assert.deepEqual(
    nv
      .grad(
        (a) => a,
        [0],
      )(z)
      .map((t) => t.item()),
    [1],
  );
  assert.deepEqual(
    nv
      .grad(() => z, [0, 1])(z, v)
      .map((t) => t.toList()),
    [0, [0, 0, 0]],
  );
  for (const bad of [[], [0, 0], -1, 1.5, NaN, "0", [2], Array(65537)]) {
    assert.throws(() => nv.grad(objective, bad)(w, b), RangeError);
  }
  assert.equal(calls, 4);
  assert.throws(() => step(w, null), TypeError);
  assert.deepEqual(dw.toList(), [[-6]]);
}

{
  const x = nv.array([[0], [2]]);
  const target = nv.array([[1], [3]]);
  const loss = (w, b) =>
    nv.nn.mseLoss(new nv.nn.Linear(w, b).forward(x), target);
  const step = nv.valueAndGrad(loss, [0, 1]);
  let w = nv.array([[0]]);
  let b = nv.array([0]);
  for (let i = 0; i < 100; i++) {
    const [, [dw, db]] = step(w, b);
    w = w.subtract(dw.multiply(0.125)).materialize();
    b = b.subtract(db.multiply(0.125)).materialize();
  }
  assert.ok(loss(w, b).item() < 1e-8);
  assert.equal(w.materialize(), w);
  const source = x.add(1);
  const saved = source.materialize();
  saved.evalSync().fill(42);
  assert.deepEqual(saved.toList(), [[1], [3]]);
  assert.deepEqual(source.toList(), saved.toList());
  assert.throws(() => nv.grad((t) => t.sum().materialize())(x), /outside/);
  const large = nv.array(new Float32Array(257 * 257), [257, 257]);
  assert.throws(() => large.matmul(large).materialize(), /smaller/);
  assert.equal(saved.sum().materialize().item(), 4);
}

{
  const state = new Map([
    ["weight", nv.array([[1]]).multiply(0.75)],
    ["bias", nv.array([0.5])],
    ["__proto__", nv.array(-0)],
    ["θ.1", nv.array(2)],
    ["1", nv.array(3)],
  ]);
  const bytes = nv.saveSafetensors(state);
  const loaded = nv.loadSafetensors(bytes);
  bytes.fill(0);
  const layer = new nv.nn.Linear(loaded.get("weight"), loaded.get("bias"));
  assert.deepEqual(layer.forward(nv.array([[0], [2]])).toList(), [[0.5], [2]]);
  assert.ok(Object.is(loaded.get("__proto__").item(), -0));
  assert.equal(loaded.get("θ.1").item(), 2);
  assert.equal(loaded.get("1").item(), 3);
  assert.throws(() => nv.saveSafetensors({}), TypeError);
  const save = (k, v) => nv.saveSafetensors(new Map([[k, v]]));
  assert.throws(() => save("w", 3), TypeError);
  assert.throws(() => save(0, nv.array(1)), TypeError);
  for (const key of ["__metadata__", "__nuvec_pad_0", "é".repeat(1 << 19)])
    assert.throws(() => save(key, nv.array(1)), RangeError);
  const vector = nv.array(new Float32Array(4096));
  const many = new Map(
    Array.from({ length: 4096 }, (_, i) => [String(i), vector]),
  );
  assert.throws(() => nv.saveSafetensors(many), /64 MiB/);
  many.set("last", vector);
  assert.throws(() => nv.saveSafetensors(many), /4096/);
}

{
  const x = nv.array([
    [
      [1, 2],
      [3, 4],
    ],
    [
      [5, 6],
      [7, 8],
    ],
  ]);
  const w = nv.array([[2, 1]]),
    b = nv.array([1]);
  const layer = new nv.nn.Linear(w, b);
  const y = layer.forward(x);
  assert.deepEqual(y.shape, [2, 2, 1]);
  assert.deepEqual(y.toList(), [
    [[5], [11]],
    [[17], [23]],
  ]);
  assert.deepEqual(await y.eval(), Float32Array.of(5, 11, 17, 23));
  assert.deepEqual(
    x
      .matmul([[2], [1]])
      .add(b)
      .toList(),
    y.toList(),
  );
  assert.deepEqual(layer.forward(nv.array([1, 2])).toList(), [5]);
  assert.deepEqual(
    nv
      .array([1, 2])
      .matmul([[2], [1]])
      .toList(),
    [4],
  );
  const loss = (x, w, b) => new nv.nn.Linear(w, b).forward(x).sum();
  const [dx, dw, db] = nv.grad(loss, [0, 1, 2])(x, w, b);
  assert.deepEqual(dx.toList(), [
    [
      [2, 1],
      [2, 1],
    ],
    [
      [2, 1],
      [2, 1],
    ],
  ]);
  assert.deepEqual(dw.toList(), [[16, 20]]);
  assert.deepEqual(db.toList(), [4]);
  assert.equal(nv.nn.mseLoss(y, y.materialize()).item(), 0);
  assert.deepEqual(
    x.subtract(x).softmax().toList(),
    Array(2).fill([
      [0.5, 0.5],
      [0.5, 0.5],
    ]),
  );
  const flat = nv.array(x.evalSync(), [4, 2]);
  assert.throws(() => x.add(flat), /equal shapes/);
  assert.throws(
    () =>
      x.add([
        [1, 2],
        [3, 4],
      ]),
    /equal shapes/,
  );
  assert.throws(() => nv.nn.mseLoss(x, flat), /equal shapes/);
  assert.throws(() => x.matmul(x), /matmul/);
  assert.throws(() => layer.forward(nv.array(1)), /inputs/);
  assert.throws(() => nv.array([[[1]], [[2, 3]]]), /rows/);
  const cycle = [];
  cycle.push(cycle);
  assert.throws(() => nv.array(cycle), /eight/);
  assert.throws(() => nv.array([1], Array(9).fill(1)), /eight/);
  const shape = [1, 1, 1, 1, 1, 2, 2, 2];
  const high = nv.array(x.evalSync(), shape);
  const data = nv.saveSafetensors(
    new Map([
      ["seq", x],
      ["high", high],
    ]),
  );
  const loaded = nv.loadSafetensors(data);
  assert.deepEqual(loaded.get("seq").toList(), x.toList());
  assert.deepEqual(loaded.get("high").shape, shape);
  assert.deepEqual(layer.forward(loaded.get("high")).evalSync(), y.evalSync());
  const big = nv.array(new Float32Array(2 * 128 * 256), [2, 128, 256]);
  const wide = nv.array(new Float32Array(256 * 257), [256, 257]);
  assert.throws(() => big.matmul(wide).evalSync(), /smaller/);
  assert.throws(
    () => nv.array(new Float32Array(1 << 20), [1024, 1024, 1]).toList(),
    /flat buffer/,
  );
}

{
  let reads = 0;
  const shape = new Proxy([2, 1, 2], {
    get(target, key) {
      if (key === "length") reads++;
      return target[key];
    },
  });
  const a = nv.array([1, 2, 3, 4], shape);
  assert.equal(reads, 1);
  assert.deepEqual(a.toList(), [[[1, 2]], [[3, 4]]]);
  assert.deepEqual(nv.array([3], []).toList(), 3);
}

{
  const x = nv.array([
    [
      [1, 2, -1],
      [0.5, -1, 3],
    ],
  ]);
  const w = nv.array([2, -1, 0.5]);
  const b = nv.array([0.25, 1, -2]);
  const eps = 0.125;
  for (const center of [false, true]) {
    const layer = (scale, shift) =>
      center
        ? new nv.nn.LayerNorm(scale, shift, eps)
        : new nv.nn.RMSNorm(scale, eps);
    const args = center ? [x, w, b] : [x, w];
    function reference([values, scale, shift]) {
      const out = [];
      for (let i = 0; i < values.length; i += 3) {
        const row = values.slice(i, i + 3);
        const mean = center ? row.reduce((a, b) => a + b, 0) / 3 : 0;
        const inv =
          1 / Math.sqrt(row.reduce((a, v) => a + (v - mean) ** 2, 0) / 3 + eps);
        row.forEach((v, j) =>
          out.push(v + (v - mean) * inv * scale[j] + (shift?.[j] ?? 0)),
        );
      }
      return out;
    }
    const block = (a, weight, bias) => a.add(layer(weight, bias).forward(a));
    await checkDerivatives(block, args, reference, x.shape);
  }
  for (const Norm of [nv.nn.RMSNorm, nv.nn.LayerNorm]) {
    assert.deepEqual(new Norm().forward(nv.array([0, 0])).toList(), [0, 0]);
    assert.throws(() => new Norm([[1]]), /vector/);
    assert.throws(() => new Norm([1]).forward(x), /axis/);
    assert.throws(() => new Norm().forward(nv.array(1)), /axis/);
  }
  for (const bad of [0, -1, NaN, Infinity, 1e-100, 1e100, "1"]) {
    assert.throws(() => new nv.nn.LayerNorm(w, b, bad), /eps/);
    assert.throws(() => new nv.nn.RMSNorm(w, bad), /eps/);
  }
  assert.throws(() => new nv.nn.LayerNorm(w, [0]), /width/);
  assert.deepEqual(
    new nv.nn.LayerNorm(undefined, b).forward(nv.array([9, 9, 9])).toList(),
    b.toList(),
  );
  const tokens = nv.array([
    [1, 3],
    [2, -1],
  ]);
  for (const layer of [new nv.nn.LayerNorm(), new nv.nn.RMSNorm([1, 1])]) {
    await assert.rejects(
      tokens.add(layer.forward(tokens)).eval({ device: "gpu" }),
      /cpu device/,
    );
  }
  await assert.rejects(
    new nv.nn.RMSNorm(undefined, 1e-40).forward(tokens).eval({ device: "gpu" }),
    /epsilon/,
  );
  const ln = new nv.nn.LayerNorm([1, 1], [0, 0]);
  assert.deepEqual(ln.forward(nv.array([1, 1])).toList(), [0, 0]);
}

{
  const q = nv.array([0, 0, 0, 0], [1, 2, 2, 1]);
  const k = nv.array([0, 0, 0], [1, 1, 3, 1]);
  const v = nv.array([2, 4, 12], [1, 1, 3, 1]);
  const attend = nv.scaledDotProductAttention;
  const causal = (value) => attend(q, k, value, { causal: true });
  assert.deepEqual(causal(v).shape, q.shape);
  const closeAttention = (actual, expected) =>
    assert.ok(
      actual.length === expected.length &&
        actual.every((x, i) => Math.abs(x - expected[i]) < 2e-5),
      String(actual),
    );
  closeAttention(await causal(v).eval(), [3, 6, 3, 6]);
  closeAttention(attend(q, k, v).evalSync(), [6, 6, 6, 6]);
  closeAttention(
    nv
      .grad((value) => causal(value).sum())(v)
      .evalSync(),
    [5 / 3, 5 / 3, 2 / 3],
  );
  for (const options of [
    { scale: NaN },
    { scale: 1e90 },
    { causal: 1 },
    { mask: v },
  ])
    assert.throws(() => attend(q, k, v, options), TypeError);
  assert.throws(() => attend(k, q, q), RangeError);
  assert.throws(() => attend(k, k, q), RangeError);
  assert.throws(() => attend(q, k, []), TypeError);
  await assert.rejects(
    causal(v).eval({ device: "gpu" }),
    /cpu device/,
  );
  await assert.rejects(attend(q, k.relu(), v).eval({ device: "gpu" }), /CPU/);
  const short = nv.array([1], [1, 1, 1, 1]);
  closeAttention(
    attend(q, short, short, { causal: true }).evalSync(),
    [0, 1, 0, 1],
  );
  const large = nv.array(new Float32Array(4096), [1, 1, 4096, 1]);
  assert.throws(() => attend(large, large, large).evalSync(), /64 MiB/);
  const wide = nv.array(new Float32Array(512 * 64), [1, 1, 512, 64]);
  assert.throws(() => attend(wide, wide, wide).evalSync(), /Matrix work/);
}

async function checkDerivatives(block, args, reference, shape) {
  const state = args.map((t) => Array.from(t.evalSync()));
  const y = block(...args);
  assert.deepEqual(y.shape, shape);
  const expected = reference(state);
  for (const values of [y.evalSync(), await y.eval()])
    values.forEach((v, i) => assert.ok(Math.abs(v - expected[i]) < 2e-5));
  const gradients = nv.grad(
    (...a) => block(...a).sum(),
    args.map((_, i) => i),
  )(...args);
  const sum = () => reference(state).reduce((a, b) => a + b, 0);
  gradients.forEach((g, i) =>
    g.evalSync().forEach((actual, j) => {
      const v = state[i][j];
      const h = 1e-4;
      state[i][j] = v + h;
      const plus = sum();
      state[i][j] = v - h;
      const minus = sum();
      state[i][j] = v;
      assert.ok(Math.abs(actual - (plus - minus) / (2 * h)) < 2e-3);
    }),
  );
}

// Two batches, two query heads sharing one KV head and unequal feature widths.
for (const options of [{}, { causal: true, scale: 0.5 }]) {
  const args = [
    [2, 2, 2, 2],
    [2, 1, 3, 2],
    [2, 1, 3, 3],
  ].map((shape, index) =>
    nv.array(
      Float32Array.from({ length: shape.reduce((x, y) => x * y) }, (_, i) =>
        Math.sin(i + index),
      ),
      shape,
    ),
  );
  function reference([q, k, v]) {
    const out = [];
    for (let b = 0; b < 2; b++)
      for (let row = 0; row < 4; row++) {
        const qi = (4 * b + row) * 2;
        const weights = Array.from(
          { length: options.causal ? 2 + (row % 2) : 3 },
          (_, j) => {
            const ki = (3 * b + j) * 2;
            return Math.exp(
              (q[qi] * k[ki] + q[qi + 1] * k[ki + 1]) *
                (options.scale ?? Math.SQRT1_2),
            );
          },
        );
        const total = weights.reduce((x, y) => x + y);
        for (let col = 0; col < 3; col++)
          out.push(
            weights.reduce(
              (acc, w, j) => acc + w * v[(3 * b + j) * 3 + col],
              0,
            ) / total,
          );
      }
    return out;
  }
  await checkDerivatives(
    (q, k, v) => nv.scaledDotProductAttention(q, k, v, options),
    args,
    reference,
    [2, 2, 2, 3],
  );
}

{
  const x = nv.array([1, 2, 3, 1, 1, 0], [1, 3, 2]);
  const w = nv.array([
    [1, 1],
    [1, -1],
  ]);
  const block = (input, weight) => {
    const h = input
      .matmul(weight)
      .reshape([1, -1, 2, 1])
      .transpose([0, 2, 1, 3]);
    return input.add(
      nv
        .scaledDotProductAttention(h, h, h, { causal: true })
        .transpose([0, 2, 1, 3])
        .reshape(input.shape),
    );
  };
  function reference([values, weight]) {
    const out = [];
    for (let i = 0; i < 3; i++)
      for (let head = 0; head < 2; head++) {
        const project = (j) =>
          values[2 * j] * weight[head] + values[2 * j + 1] * weight[2 + head];
        let sum = 0,
          total = 0;
        for (let j = 0; j <= i; j++) {
          const score = Math.exp(project(i) * project(j));
          sum += score * project(j);
          total += score;
        }
        out.push(values[2 * i + head] + sum / total);
      }
    return out;
  }
  await checkDerivatives(block, [x, w], reference, x.shape);
  const dims = [2, -1],
    axes = [-1, 0];
  const z = x.reshape(dims).transpose(axes);
  dims[0] = 1;
  axes[0] = 0;
  assert.deepEqual(z.toList(), [
    [1, 1],
    [2, 1],
    [3, 0],
  ]);
  assert.deepEqual(z.transpose().reshape([-1]).toList(), [1, 2, 3, 1, 1, 0]);
  assert.equal(nv.array([4]).reshape([]).transpose().item(), 4);
  assert.deepEqual(nv.array(4).reshape([1]).toList(), [4]);
  const eight = x.reshape([1, 1, 1, 1, 1, 1, 3, 2]);
  assert.deepEqual(
    eight.transpose([6, 0, 1, 2, 3, 4, 5, 7]).reshape([3, 2]).toList(),
    x.toList()[0],
  );
  for (const shape of [
    [0],
    [-1, -1],
    [4, -1],
    [2],
    [NaN],
    [1.5, 4],
    Array(9).fill(1),
    [],
  ])
    assert.throws(() => x.reshape(shape), RangeError);
  for (const order of [
    [0, 0, 1],
    [-1, 0, 2],
    [0, 2],
    [0, 1, 3],
    [-4, 1, 2],
    [0, 1, 1.5],
  ])
    assert.throws(() => x.transpose(order), RangeError);
  await assert.rejects(z.eval({ device: "gpu" }), /CPU/);
}

// A valid layout reaches device selection after Wasm planning, even on CPU-only Node.
{
  const x = nv.array([
    [1, 2],
    [3, 4],
  ]);
  const w = nv.array([
    [1, 0],
    [0, 1],
    [1, 1],
  ]);
  const features = x.matmul(w.transpose());
  const totals = features.reshape([3, 2]).matmul([[1], [1]]);
  assert.deepEqual(totals.evalSync(), Float32Array.of(3, 6, 11));
  await assert.rejects(totals.eval({ device: "gpu" }), /cpu device/);
  await assert.rejects(features.transpose().eval({ device: "gpu" }), /CPU/);
  await assert.rejects(
    features.reshape([3, 2]).add([1, 2]).eval({ device: "gpu" }),
    /CPU/,
  );
}

{
  const x = nv.array([[1, 2]]);
  const up = new nv.nn.Linear([
    [1, 0],
    [0, 1],
    [1, 1],
  ]);
  const down = new nv.nn.Linear([
    [1, 0, 1],
    [0, 1, 1],
  ]);
  const branch = down.forward(up.forward(x).relu());
  const y = x.add(branch);
  assert.deepEqual(y.evalSync(), Float32Array.of(5, 7));
  for (const graph of [y, branch.add(x)])
    await assert.rejects(graph.eval({ device: "gpu" }), /cpu device/);
  const copy = nv.array([[1, 2]]);
  await assert.rejects(branch.add(copy).eval({ device: "gpu" }), /CPU/);
  await assert.rejects(y.add(x).eval({ device: "gpu" }), /CPU/);
}

{
  const x = nv.array([1, 2, 3, 1, 1, 0], [1, 3, 2]);
  const heads = (w) =>
    x.matmul(w).reshape([1, 3, 2, 1]).transpose([0, 2, 1, 3]);
  const q = heads([
      [1, 1],
      [1, -1],
    ]),
    k = heads([
      [0, 1],
      [1, 0],
    ]),
    v = heads([
      [1, 0],
      [0, 1],
    ]);
  const out = x.add(
    nv
      .scaledDotProductAttention(q, k, v, { causal: true })
      .transpose([0, 2, 1, 3])
      .reshape(x.shape),
  );
  assert.deepEqual((await out.eval()).slice(0, 2), Float32Array.of(2, 4));
  await assert.rejects(out.eval({ device: "gpu" }), /cpu device/);
}
{
  const x = nv.array([[1, -1]]);
  const y = new nv.nn.Sequential(
    new nv.nn.Linear([
      [1, 0],
      [0, 1],
    ]),
    new nv.nn.GELU(),
  ).forward(x);
  await assert.rejects(y.eval({ device: "gpu" }), /cpu device/);
  for (const graph of [
    x.gelu(),
    y.gelu(),
    y.relu(),
    new nv.nn.LayerNorm().forward(x).gelu(),
  ])
    await assert.rejects(graph.eval({ device: "gpu" }), /CPU/);
}

// A raw all-ones word has a NaN float representation. Preserve its bits.
{
  const format = { bits: 4, groupSize: 64 };
  const fields = {
    weight: { dtype: "U32", shape: [1, 8], data_offsets: [0, 32] },
    scales: { dtype: "F32", shape: [1, 1], data_offsets: [32, 36] },
    biases: { dtype: "F32", shape: [1, 1], data_offsets: [36, 40] },
    bias: { dtype: "F32", shape: [1], data_offsets: [40, 44] },
  };
  function fixture(overrides = {}, scale = -0.5) {
    const data = [...Array(8).fill(0), scale, 1, 3];
    const bytes = checkpoint(JSON.stringify({ ...fields, ...overrides }), data);
    const start = bytes.length - 44;
    bytes.fill(255, start, start + 32);
    return bytes;
  }
  const input = nv.array(new Float32Array(128).fill(1), [2, 64]);
  const source = fixture({ __metadata__: { format: "mlx" } });
  const layer = new nv.nn.QuantizedLinear(source, format);
  assert.throws(() => new nv.nn.QuantizedLinear(
    fixture({ scales: { ...fields.scales, shape: [1] } }), format,
  ), { code: "invalid_tensor", message: /scales/ });
  function named(names, mutate = () => {}) {
    const header = {};
    for (const [i, name] of names.entries()) {
      for (const [key, field] of Object.entries(fields)) {
        header[name + "." + key] = {
          ...field, data_offsets: field.data_offsets.map(n => n + 44 * i),
        };
      }
    }
    mutate(header);
    const data = checkpoint(JSON.stringify(header), Array(11 * names.length).fill(0));
    const offset = data.length - 44 * names.length;
    for (const [i] of names.entries()) data.set(source.slice(-44), offset + 44 * i);
    return data;
  }
  const many = bytes => nv.nn.QuantizedLinear.loadMany(bytes, format);
  assert.throws(() => many(named(["a.1", "a.10"], h => {
    h["a.10.biases"].dtype = "U32";
  })), /a\.10\.biases/);
  const two = named(["a.10", "a.1"]);
  const exact = ["a", "\uFEFFa", "__proto__", "constructor"];
  const exactLayers = many(named(exact));
  for (const key of exact) assert.ok(exactLayers.has(key));
  assert.throws(() => many(named(exact, h => {
    h["\uFEFFa.biases"].dtype = "U32";
  })), /\uFEFFa\.biases/);
  for (const [end, field] of [[12, "scales"], [8, "biases"], [4, "bias"]]) {
    const broken = two.slice();
    broken.fill(255, broken.length - end, broken.length - end + 4);
    const diagnostic = new RegExp(`"a\\.1": Expected finite ${field}\\b`);
    assert.throws(() => many(broken), diagnostic);
    const response = fragmented(broken);
    await assert.rejects(many(response), diagnostic);
    assert.equal(response.body.locked, false);
    assert.equal((await many(fragmented(two))).size, 2);
  }
  const bad = two.slice();
  bad.fill(255, bad.length - 4);
  const invalid = fragmented(two);
  await assert.rejects(nv.nn.QuantizedLinear.loadMany(invalid, { bits: 8 }), RangeError);
  assert.equal(invalid.bodyUsed, false);
  for (const bytes of [
    named(["a", "b"], h => { h.__metadata__ = { bits: "8" }; }),
    named(["a", "b"], h => { h["b.bias"].data_offsets = [0, 4]; }),
    named(["a", "b"], h => { h.bias = h["b.bias"]; delete h["b.bias"]; }),
    source, bad, two.slice(0, -1), Uint8Array.of(...two, 0), named(["a..b"]),
    named(["a", "b"], h => { delete h["b.biases"]; }),
    named(["a", "b"], h => { h["b.scales"].shape = [1]; }),
    named(Array.from({ length: 33 }, (_, i) => String(i))),
  ]) {
    assert.throws(() => many(bytes), RangeError);
    const response = fragmented(bytes);
    await assert.rejects(many(response), RangeError);
    assert.equal(response.body.locked, false);
  }
  assert.equal(many(named(Array.from({ length: 32 }, (_, i) => String(i)))).size, 32);
  for (const layers of [many(two), await many(invalid)]) {
    assert.equal(layers.size, 2);
    assert.equal(layers.get("a"), undefined);
    for (const key of ["a.1", "a.10"])
      assert.deepEqual(layers.get(key).forward(input).toList(), layer.forward(input).toList());
  }
  const retry = fragmented(source);
  await assert.rejects(nv.nn.QuantizedLinear.fromResponse(retry, { ...format, bits: 8 }), RangeError);
  assert.equal(retry.bodyUsed, false);
  const streamed = await nv.nn.QuantizedLinear.fromResponse(retry, format);
  await assert.rejects(nv.nn.QuantizedLinear.fromResponse(fragmented(fixture({}, NaN)), format), /finite/);
  const invalidBias = fixture();
  new DataView(invalidBias.buffer, invalidBias.byteOffset).setFloat32(invalidBias.length - 4, Infinity, true);
  await assert.rejects(nv.nn.QuantizedLinear.fromResponse(fragmented(invalidBias), format), /finite bias/);
  const reordered = checkpoint(JSON.stringify({
    weight: { ...fields.weight, data_offsets: [12, 44] },
    scales: { ...fields.scales, data_offsets: [8, 12] },
    biases: { ...fields.biases, data_offsets: [4, 8] },
    bias: { ...fields.bias, data_offsets: [0, 4] },
  }), [3, 1, -0.5, ...Array(8).fill(0)]);
  reordered.fill(255, reordered.length - 32);
  const reversed = await nv.nn.QuantizedLinear.fromResponse(fragmented(reordered), format);
  assert.deepEqual(reversed.forward(input).toList(), [[-413], [-413]]);
  assert.deepEqual(streamed.forward(input).toList(), [[-413], [-413]]);
  await assert.rejects(nv.nn.QuantizedLinear.fromResponse(new Response(lazyFile), format), RangeError);
  assert.throws(() => nv.loadSafetensors(source), RangeError);
  source.fill(0);
  const output = layer.forward(input);
  assert.deepEqual(output.toList(), [[-413], [-413]]);
  assert.deepEqual(Array.from(await output.eval()), [-413, -413]);
  assert.deepEqual(output.relu().toList(), [[0], [0]]);
  assert.ok(output.gelu().evalSync().every((v) => v === 0));
  assert.throws(() => output.relu().gelu().evalSync(), /separately/);
  // Packed weights sum to -416. Bias 3 changes the two logits to +1 and -1.
  const signed = new Float32Array(128).fill(2 / 416);
  signed.fill(4 / 416, 64);
  const activated = layer.forward(nv.array(signed, [2, 64])).gelu();
  for (const values of [activated.evalSync(), await activated.eval()]) {
    assert.ok(Math.abs(values[0] - 0.841344746) < 1e-4);
    assert.ok(Math.abs(values[1] + 0.158655254) < 1e-4);
  }
  const hidden = new nv.nn.QuantizedLinear(checkpoint(JSON.stringify({
    weight: { dtype: "U32", shape: [64, 8], data_offsets: [0, 2048] },
    scales: { dtype: "F32", shape: [64, 1], data_offsets: [2048, 2304] },
    biases: { dtype: "F32", shape: [64, 1], data_offsets: [2304, 2560] },
  }), [...Array(576).fill(0), ...Array(32).fill(-1/64), ...Array(32).fill(1/64)]), format);
  const model = new nv.nn.Sequential(hidden, new nv.nn.ReLU(), layer);
  await assert.rejects(model.forward(input).eval({ signal: AbortSignal.abort() }), {
    name: "AbortError",
  });
  assert.deepEqual(model.forward(input).toList(), [[-205], [-205]]);
  assert.deepEqual(Array.from(await model.forward(input).eval()), [-205, -205]);
  assert.deepEqual(layer.forward(hidden.forward(input)).toList(), [[3], [3]]);
  const mlp = new nv.nn.Sequential(hidden, new nv.nn.GELU(), layer);
  // The hidden layer emits 32 copies of -1 and 32 of +1 per row.
  const expected = 3 - 208 * (0.841344746 - 0.158655254);
  for (const v of await mlp.forward(input).eval())
    assert.ok(Math.abs(v - expected) < 1e-3);
  const batch = nv.array(new Float32Array(128).fill(1, 0, 64), [2, 64]);
  const probabilities = hidden.forward(batch).softmax();
  for (const values of [probabilities.evalSync(), await probabilities.eval()]) {
    const low = 1 / (32 * (1 + Math.exp(2)));
    for (let i = 0; i < 128; i++) {
      const expected = i >= 64 ? 1 / 64 : i < 32 ? low : 1 / 32 - low;
      assert.ok(Math.abs(values[i] - expected) < 1e-6);
    }
  }
  const extreme = hidden.forward(nv.array(new Float32Array(64).fill(1000))).softmax();
  assert.deepEqual(extreme.toList(), [...Array(32).fill(0), ...Array(32).fill(1 / 32)]);
  assert.throws(() => probabilities.softmax().evalSync(), /separately/);
  const classifier = new nv.nn.Sequential(model, new nv.nn.Softmax());
  assert.deepEqual(classifier.forward(batch).toList(), [[1], [1]]);
  assert.deepEqual(Array.from(await mlp.forward(batch).softmax().eval()), [1, 1]);
  const deep = new nv.nn.Sequential(...Array(33).fill(hidden));
  assert.throws(() => deep.forward(input).evalSync(), /limit/);
  assert.throws(() => deep.forward(input).softmax().evalSync(), /limit/);
  assert.throws(() => layer.forward(input.relu()), /materialized/);
  assert.throws(() => layer.forward(nv.array([1])), /64 features/);
  for (const config of [{}, { ...format, bits: 8 }, { ...format, groupSize: 32 }])
    assert.throws(() => new nv.nn.QuantizedLinear(fixture(), config), RangeError);
  for (const invalid of [
    fixture({ weight: { ...fields.weight, dtype: "F32" } }),
    fixture({ scales: { ...fields.scales, data_offsets: [36, 40] } }),
    fixture({ biases: { ...fields.biases, shape: [1] } }),
    fixture({ __metadata__: { format: "other" } }),
    fixture({ __metadata__: { format: "mlx", bits: "8" } }),
    fixture({}, Infinity), fixture({}, NaN), fixture().subarray(0, -4)
  ]) assert.throws(() => new nv.nn.QuantizedLinear(invalid, format), RangeError);
}

{
  const g = nv.array([-2, 0, 3]), u = nv.array([2, -3, 4]);
  const y = nv.swiglu(g, u);
  const dg = nv.grad(x => nv.swiglu(x, u).sum())(g).evalSync();
  const du = nv.grad(x => nv.swiglu(g, x).sum())(u).evalSync();
  const asyncValues = await y.eval();
  for (const [i, v] of y.evalSync().entries()) {
    const a = g.evalSync()[i], b = u.evalSync()[i], s = 1 / (1 + Math.exp(-a));
    assert.ok(Math.abs(v - a * s * b) < 2e-6);
    assert.equal(asyncValues[i], v);
    assert.ok(Math.abs(dg[i] - b * s * (1 + a * (1 - s))) < 2e-6);
    assert.ok(Math.abs(du[i] - a * s) < 2e-6);
  }
  assert.throws(() => nv.swiglu(g, u.reshape([1, 3])), RangeError);
  assert.throws(() => nv.swiglu(g, 1), TypeError);
}

for (const traditional of [false, true]) {
  const x = nv.array([[[1, 2, 3, 4], [5, 6, 7, 8]]]);
  const opts = { offset: 7, traditional, base: 16 };
  const full = nv.rope(x, opts).evalSync();
  for (let t = 0; t < 2; t++) {
    const row = x.evalSync().slice(t * 4, t * 4 + 4);
    const step = nv.rope(nv.array(row, [1, 1, 4]), { ...opts, offset: 7 + t });
    assert.deepEqual(step.evalSync(), full.slice(t * 4, t * 4 + 4));
    for (let i = 0; i < 2; i++) {
      const [a, b] = traditional ? [2 * i, 2 * i + 1] : [i, i + 2];
      const angle = (7 + t) / 4 ** i;
      const c = Math.cos(angle), s = Math.sin(angle);
      assert.ok(Math.abs(full[4*t+a] - (row[a]*c-row[b]*s)) < 2e-6);
      assert.ok(Math.abs(full[4*t+b] - (row[a]*s+row[b]*c)) < 2e-6);
    }
  }
  const grad = nv.grad(z => { const y = nv.rope(z, opts); return y.multiply(y).sum(); })(x);
  grad.evalSync().forEach((v, i) => assert.ok(Math.abs(v - 2 * (i + 1)) < 4e-6));
  for (const bad of [{ base: NaN }, { base: 1e40 }, { offset: -1 }, { offset: 2**24-1 }, { traditional: 1 }])
    assert.throws(() => nv.rope(x, bad), RangeError);
}
{
  // In Node, the CPU runs Wasm; the GPU needs the optional add-on.
  const { runtime, devices } = await nv.doctor();
  assert.match(runtime, /^node /);
  assert.deepEqual(devices.map(d => [d.backend, d.status]), [["cpu", "ready"], ["gpu", "not_built"]]);
  assert.match(devices[1].action, /cpu device/);
}
