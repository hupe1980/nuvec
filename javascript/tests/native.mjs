import assert from "node:assert/strict";
import { checkGpu } from "./gpu.mjs";
import * as nv from "nuvec";

const device = "gpu";
const y = nv
  .array([
    [1, 2],
    [3, 4],
  ])
  .matmul([[2], [1]])
  .add([1]);
// A native GPU request must never initialize the Wasm CPU runtime.
const wasm = globalThis.WebAssembly;
try {
  globalThis.WebAssembly = undefined;
  assert.deepEqual(await y.eval({ device }), Float32Array.of(5, 11));
  assert.deepEqual(await y.softmax().eval({ device }), Float32Array.of(1, 1));
} finally {
  globalThis.WebAssembly = wasm;
}
await nv.withDevice("gpu", async (scope) => {
  assert.equal(scope.backend, process.argv[2]);
  assert.deepEqual(await y.eval({ device: scope }), Float32Array.of(5, 11));
});
await assert.rejects(y.eval({ device, signal: AbortSignal.abort() }), {
  name: "AbortError",
});
for (const [m, k, n] of [
  [1, 1, 1],
  [2, 3, 7],
  [33, 65, 17],
  [128, 128, 128],
]) {
  const values = (a, b) =>
    nv.array(
      Float32Array.from({ length: a * b }, (_, i) => ((i % 13) - 6) / 8),
      [a, b],
    );
  const expr = values(m, k).matmul(values(k, n)).add(values(1, n).evalSync());
  assert.deepEqual(await expr.eval({ device }), expr.evalSync());
}

const x = nv.array([
  [1, -2],
  [2, -3],
]);
const w = nv.array([
  [2, 1],
  [0, 2],
]);
const layer = new nv.nn.Linear(w);
const expr = x.matmul(w).relu().matmul(w);
const model = new nv.nn.Sequential(
  layer,
  new nv.nn.ReLU(),
  new nv.nn.Linear([[2, 1]], [3]),
);
let retired;
await nv.withDevice("gpu", async (scope) => {
  retired = scope;
  const run = (t) => t.eval({ device: scope });
  for (const [graph, expected] of [
    [expr, [4, 2, 8, 4]],
    [x.matmul(w).matmul(w), [4, -4, 8, -4]],
    [layer.forward(x), [0, -4, 1, -6]],
    [model.forward(x), [3, 5]],
    [
      model.forward(
        nv.array([
          [1, 1],
          [0, 0],
        ]),
      ),
      [11, 3],
    ],
    [model.forward(nv.array([[1, 1]])), [11]],
    [new nv.nn.Linear([[1, 2]], [3]).forward(x), [0, -1]],
    [new nv.nn.Linear([[1, 2]], [7]).forward(x), [4, 3]],
  ])
    assert.deepEqual(await run(graph), Float32Array.from(expected));
  const pending = run(expr);
  await assert.rejects(run(expr), { code: "busy" });
  await pending;
  for (const bad of [expr.gelu().gelu(), expr.softmax().relu(), expr.sum(),
    nv.array([1]).softmax(), nv.array(new Float32Array(1025), [1, 1025]).softmax()])
    await assert.rejects(run(bad), { code: "unsupported_graph" });
  let many = nv.array([[1]]);
  for (let i = 0; i < 32; i++) many = many.matmul([[1]]);
  assert.deepEqual(await run(many), Float32Array.of(1));
  await assert.rejects(run(many.matmul([[1]])), /matmul/);
  const c = new AbortController();
  const aborted = expr.eval({ device: scope, signal: c.signal });
  c.abort();
  await assert.rejects(aborted, { name: "AbortError" });
  await assert.rejects(run(expr), /new GPU scope/);
});
await assert.rejects(expr.eval({ device: retired }), /live device/);
assert.deepEqual(await expr.eval({ device }), Float32Array.of(4, 2, 8, 4));

// Exercise the installed native boundary independently of JS graph checks.
const { createRequire } = await import("node:module");
const addon = createRequire(import.meta.url)(
  `nuvec-${process.platform}-${process.arch}`,
);
// The same four-word instruction stream crosses Wasm and native boundaries.
const words = Uint32Array.of(99, 0, 0, 2, 3, 0, 6, 3, 4, 4, 0, 1, 0, 99);
const lowered = addon.lowerDense(words.subarray(1, -1));
assert.ok(lowered instanceof Uint32Array);
assert.equal(lowered.length, 26);
assert.equal(lowered[0], 1);
assert.deepEqual([...lowered.subarray(13, 19)], [6, 0, 0, 2, 3, 4]);
for (const length of [0, 11, 13, 4 * 65537])
  assert.equal(addon.lowerDense(new Uint32Array(length)), null);
assert.equal(addon.lowerDense(words.subarray(1)), null);
const { Dense, BACKEND: backend } = addon;
assert.equal(backend, process.argv[2]);
let attempts = 0;
try {
  addon.Dense = class {
    run() {
      attempts++;
      throw new Error("Device unavailable");
    }
    dispose() {}
  };
  await assert.rejects(y.eval({ device }), /Device unavailable/);
  assert.deepEqual(await y.eval({ device: "cpu" }), Float32Array.of(5, 11));
  assert.equal(attempts, 1);
} finally {
  addon.Dense = Dense;
}
// A host label cannot establish which route the addon was built to use.
const platform = Object.getOwnPropertyDescriptor(process, "platform");
try {
  Object.defineProperty(process, "platform", {
    value: backend === "metal" ? "linux" : "darwin",
  });
  await nv.withDevice("gpu", (scope) => assert.equal(scope.backend, backend));
} finally {
  Object.defineProperty(process, "platform", platform);
}
const stage = {
  shape: [1, 1, 1],
  flags: 0,
  weights: Float32Array.of(2),
  bias: Float32Array.of(1),
};
for (const change of [
  { shape: [1, 1.5, 1] },
  { shape: [NaN, 1, 1] },
  { shape: [1, 1, 2] },
  { flags: 4 },
  { flags: 1.5 },
  { weights: new Float32Array(0) },
  { bias: new Float32Array(2) },
  { shape: [16777216, 1, 1] },
])
  assert.throws(() => new Dense([{ ...stage, ...change }]));
const softmax = { shape: [1, 1, 1], flags: 4096 };
for (const change of [
  { shape: [1, 1, 2] }, { shape: [1, 1025, 1025] }, { shape: [8388609, 1, 1] },
  { weights: Float32Array.of(1) }, { bias: Float32Array.of(1) },
  { eps: 1e-5 }, { attention: [1, 1, 1, 1, 0, 0] }, { flags: 4097 },
]) assert.throws(() => new Dense([{ ...softmax, ...change }]));
assert.throws(() => new Dense([softmax, stage]));
assert.throws(() => new Dense([stage, { ...softmax, shape: [2, 1, 1] }]));
assert.throws(() => new Dense([]));
assert.throws(() => new Dense(Array(33).fill(stage)));
assert.throws(() => new Dense([stage, { ...stage, shape: [2, 1, 1] }]));
const large = {
  shape: [1024, 1024, 1024],
  flags: 0,
  weights: new Float32Array(1024 ** 2),
};
assert.throws(() => new Dense([large, large]));
assert.throws(() => new Dense([large, { ...softmax, shape: large.shape }]));
const raw = new Dense([stage]);
stage.weights[0] = 0;
assert.throws(() => raw.run(Float32Array.of(0, 0)));
const data = Float32Array.of(3);
const submitted = raw.run(data);
data[0] = 0;
assert.deepEqual(await submitted, Float32Array.of(7));
raw.dispose();
assert.throws(() => raw.run(data));

{
  const layer = new nv.nn.Linear([[2, 1]], [1]);
  const batch = nv.array([
    [
      [1, 2],
      [3, 4],
    ],
    [
      [5, 6],
      [7, 8],
    ],
  ]);
  assert.deepEqual(
    await layer.forward(batch).eval({ device }),
    Float32Array.of(5, 11, 17, 23),
  );
  assert.deepEqual(
    await layer.forward(nv.array([1, 2])).eval({ device }),
    Float32Array.of(5),
  );
}

const supportsLayerNorm = process.argv[2] === "metal";
if (!supportsLayerNorm)
  await assert.rejects(
    new nv.nn.LayerNorm().forward(y).eval({ device }),
    /CPU/,
  );
for (const eps of [0, -1, 1e-40, NaN, Infinity])
  assert.throws(() => new Dense([{ ...stage, flags: 1, eps }]));
assert.throws(() => new Dense([{ ...stage, flags: 0, eps: 1e-5 }]));
assert.throws(
  () => new Dense([{ ...stage, shape: [1, 2, 2], eps: 1e-5, flags: 1 }]),
);
for (const attention of [
  [],
  [1, 1, 1, 1, 0, 2],
  [1, 1, 1, 1, 0, 16],
  [1, 1, 1, 1, 0x7f800000, 0],
  [1, 1, 2, 1, 0, 0],
  [1, 1, 1, 2, 0, 0],
  [1, 1, 1, 1, 0, 0.5],
]) {
  assert.throws(() => new Dense([{ ...stage, attention }]));
}
// Four queries share two KV heads. A token stores (4 + 2 + 2) * 64 values.
for (const width of [511, 513, 768]) {
  const projection = { shape: [10, 1, width], weights: new Float32Array(width), flags: 0 };
  const grouped = { shape: [40, 64, 64], flags: 0, attention: [2, 4, 2, 5, 0, 25] };
  assert.throws(() => new Dense([projection, grouped]));
}
// A cached plan may change token count, but never mix batches or relax Dense.run.
{
  const cache = new addon.Cache(4096);
  const weights = new Float32Array(192);
  weights[128] = 1; // Zero queries and keys give uniform causal attention.
  const model = new Dense([
    { shape: [2, 1, 192], weights, flags: 0 },
    { shape: [2, 64, 64], flags: 0, attention: [2, 1, 1, 1, 0x3e000000, 17] },
  ]);
  const project = (start, ...values) => cache.project(start, model, Float32Array.from(values));
  const means = async task => Array.from((await task).filter((_, i) => i % 64 === 0));
  assert.deepEqual(await means(project(0, 2, 6, 8, 12)), [2, 4, 8, 10]);
  assert.throws(() => model.run(new Float32Array(4)));
  await assert.rejects(async () => project(0, 1, 2, 3));
  await assert.rejects(async () => project(0));
  // These would overwrite the prefix if truncation came before validation.
  for (const n of [2049, 2900, 4097])
    await assert.rejects(async () => cache.project(0, model, new Float32Array(2 * n)));
  assert.deepEqual(await means(project(2, 4, 10)), [4, 10]);
  assert.deepEqual(await means(project(0, 1, 3, 5, 6, 8, 10)), [1, 2, 3, 6, 7, 8]);
  model.dispose();
}

// Even a size-compatible dense tail must use token-major cached attention.
{
  const cache = new addon.Cache(8);
  const input = { shape: [1, 1, 256], weights: new Float32Array(256), flags: 0 };
  const heads = { shape: [2, 64, 64], flags: 0, attention: [1, 2, 1, 1, 0x3e000000, 17] };
  const output = { shape: [1, 128, 7], weights: new Float32Array(128 * 7), flags: 1 };
  const model = new Dense([input, heads, output]);
  await assert.rejects(cache.project(0, model, Float32Array.of(1)), /connected dense layers/);
  model.dispose();
  // Slot two has the same element count, but is the packed QKV input to attention.
  heads.attention[5] = 25;
  const wrong = new Dense([input, heads, {
    shape: [1, 128, 128], weights: new Float32Array(128 * 128), flags: 17,
  }]);
  await assert.rejects(cache.project(0, wrong, Float32Array.of(1)), /connected dense layers/);
  wrong.dispose();
  const badSkip = new Dense([input, heads,
    { shape: [1,128,1], weights: new Float32Array(128), flags: 9 },
    { shape: [1,1,1], eps: 1e-5, flags: 0 },
    { shape: [1,1,2], weights: new Float32Array(2), flags: 8192 },
    { shape: [1,1,1], weights: new Float32Array(1), flags: 9 },
  ]);
  await assert.rejects(cache.project(0, badSkip, Float32Array.of(1)), /connected dense layers/);
  badSkip.dispose();

  // Equal element counts cannot justify normalizing across token boundaries.
  const merged = new Dense([
    { shape: [1, 2, 2], eps: 1e-5, flags: 0 },
    { ...input, shape: [2, 1, 256] },
    { ...heads, shape: [4, 64, 64], attention: [1, 2, 1, 2, 0x3e000000, 17] },
  ]);
  await assert.rejects(cache.project(0, merged, Float32Array.of(1, 2)), /connected dense layers/);
  merged.dispose();
}
const token = nv.array([1], [1, 1, 1, 1]);
if (process.argv[2] === "cuda")
  await assert.rejects(
    nv.scaledDotProductAttention(token, token, token).eval({ device }),
    /CPU/,
  );
await assert.rejects(y.transpose().eval({ device }), /CPU/);

{
  const x = nv.array([1, 2, 3, 4, 5, 6]).reshape([2, 3]);
  const w = nv.array([
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1],
    [1, 1, 1],
  ]);
  const next = new nv.nn.Linear(
    nv
      .array([
        [1, 2, 3],
        [2, 1, -1],
      ])
      .transpose(),
    [1, 0, -1],
  );
  const first = x.matmul(w.transpose()).relu();
  const out = next.forward(first.reshape([4, 2])).reshape([2, 2, 3]);
  assert.deepEqual(out.shape, [2, 2, 3]);
  const reference = out.evalSync();
  await nv.withDevice("gpu", async (scope) => {
    for (let i = 0; i < 2; i++)
      assert.deepEqual(await out.eval({ device: scope }), reference);
    await assert.rejects(
      first.reshape([4, 2]).add([1, 2]).eval({ device: scope }),
      /CPU/,
    );
    await assert.rejects(first.transpose().eval({ device: scope }), /CPU/);
    assert.deepEqual(await out.eval({ device: scope }), reference);
  });
}

for (const flags of [16, 264, 2 ** 32 + 8])
  assert.throws(() => new Dense([{ ...stage, flags }]));
assert.throws(
  () =>
    new Dense([
      { ...stage, flags: 8, shape: [1, 2, 1], weights: new Float32Array(2) },
    ]),
);
{
  const x = nv.array([
    [-3, 1],
    [2, -4],
  ]);
  const project = new nv.nn.Linear(
    [
      [1, -1],
      [1, 2],
    ],
    [-1, 2],
  );
  const h = project.forward(x);
  const t = project.forward(h);
  const down = new nv.nn.Linear(
    [
      [1, 2, -1],
      [-1, 1, 1],
    ],
    [1, -1],
  );
  const up = new nv.nn.Linear([
    [1, 2],
    [-1, 1],
    [2, -1],
  ]);
  const branch = down.forward(up.forward(x).relu());
  await nv.withDevice("gpu", async (device) => {
    for (const y of [
      x.add(h),
      h.add(x),
      h.relu().add(x),
      x.add(h).relu(),
      h.relu().add(x).relu(),
      t.add(h),
      t.add(x),
      t.add(h),
      branch.add(x),
      x.add(branch),
    ]) {
      const expected = y.evalSync();
      const actual = await y.eval({ device });
      assert.equal(actual.length, expected.length);
      assert.ok(actual.every((v, i) => v === expected[i]));
    }
    await assert.rejects(h.add(x).add(x).eval({ device }), /CPU/);
    await assert.rejects(h.add(t.relu().add(x)).eval({ device }), /CPU/);
    assert.deepEqual(await x.add(h).eval({ device }), x.add(h).evalSync());
  });
}

// The last possible source index uses more than eight bits in the plan.
{
  const w = nv.array([[1]]);
  let x = nv.array([[-2]]);
  for (let i = 0; i < 31; i++) x = x.matmul(w);
  const y = x.add(x.matmul(w.transpose()).relu()).relu();
  assert.deepEqual(await y.eval({ device }), Float32Array.of(0));
  await assert.rejects(y.softmax().eval({ device }), { code: "unsupported_graph" });
  assert.deepEqual(
    await x.add(x.matmul(w)).eval({ device }),
    Float32Array.of(-4),
  );
}

assert.throws(() => new Dense([{ shape: [1, 1, 3], flags: 8192, weights: new Float32Array(3) }]));
for (const flags of [8193, 512, 1026, 2048, 2060, 4096])
  assert.throws(() => new Dense([{ ...stage, flags }]));

const expired = await checkGpu(nv, process.argv[2]);
await assert.rejects(expired.attend(y, y, y), /scope/);

console.log(process.argv[2], "passed");
