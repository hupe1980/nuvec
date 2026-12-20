import assert from "node:assert/strict";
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
  for (const bad of [expr.gelu().gelu(), expr.softmax(), expr.sum()])
    await assert.rejects(run(bad), /matmul/);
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
  "./node_modules/nuvec/nuvec.node",
);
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
assert.throws(() => new Dense([]));
assert.throws(() => new Dense(Array(33).fill(stage)));
assert.throws(() => new Dense([stage, { ...stage, shape: [2, 1, 1] }]));
const large = {
  shape: [1024, 1024, 1024],
  flags: 0,
  weights: new Float32Array(1024 ** 2),
};
assert.throws(() => new Dense([large, large]));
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

async function checkNorms(nv, metalOrBrowser) {
  let maxError = 0;
  await nv.withDevice("gpu", async (device) => {
    for (const n of [1, 3, 63, 64, 65, 257, 1025]) {
      const values = Float32Array.from({ length: 4 * n }, (_, i) =>
        i < n ? 3 : Math.sin(i) * 2,
      );
      const x = nv.array(values, [2, 2, n]);
      const scale = Float32Array.from(
        { length: n },
        (_, i) => 0.5 + (i % 7) / 8,
      );
      const bias = Float32Array.from({ length: n }, (_, i) => (i % 3) - 1);
      const w = nv.array(scale),
        b = nv.array(bias);
      for (const center of metalOrBrowser ? [true, false] : [false]) {
        for (const eps of [1e-5, 0.125]) {
          const layer = center
            ? new nv.nn.LayerNorm(w, b, eps)
            : new nv.nn.RMSNorm(w, eps);
          const y = await layer.forward(x).eval({ device });
          if (y.length !== values.length) throw Error("wrong length");
          for (let r = 0; r < 4; r++) {
            const row = values.slice(n * r, n * (r + 1));
            const mean = center ? row.reduce((a, v) => a + v, 0) / n : 0;
            const inv =
              1 /
              Math.sqrt(row.reduce((a, v) => a + (v - mean) ** 2, 0) / n + eps);
            row.forEach((v, j) => {
              const expected =
                (v - mean) * inv * scale[j] + (center ? bias[j] : 0);
              const error = Math.abs(y[r * n + j] - expected);
              if (!(error < 2e-5))
                throw Error(
                  "normalization " +
                    [center, n, r, j, eps, y[r * n + j], expected],
                );
              maxError = Math.max(maxError, error);
            });
          }
        }
      }
    }
    const x = nv.array([
      [1, 3],
      [2, -1],
    ]);
    const norm = new nv.nn.RMSNorm();
    const y = norm.forward(x);
    const controls = [
      y,
      x.add(y),
      norm.forward(
        x.matmul([
          [1, 2],
          [3, 4],
        ]),
      ),
      y.matmul([[2], [-1]]),
    ];
    if (metalOrBrowser)
      controls.push(
        new nv.nn.LayerNorm(undefined, [1, 2]).forward(x),
        new nv.nn.LayerNorm().forward(y).relu(),
      );
    for (const expr of controls) {
      const reference = expr.evalSync();
      const actual = await expr.eval({ device });
      if (!actual.every((v, i) => Math.abs(v - reference[i]) < 2e-5))
        throw Error("norm chain " + actual + " vs " + reference);
    }
  });
  return maxError;
}
const supportsLayerNorm = process.argv[2] === "metal";
await checkNorms(nv, supportsLayerNorm);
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
const token = nv.array([1], [1, 1, 1, 1]);
if (process.argv[2] === "metal") await checkAttention(nv);
else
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
  assert.deepEqual(
    await x.add(x.matmul(w)).eval({ device }),
    Float32Array.of(-4),
  );
}

async function checkAttention(nv) {
  let error = 0;
  const tensor = (shape, seed = 0) =>
    nv.array(
      Float32Array.from({ length: shape.reduce((x, y) => x * y) }, (_, i) =>
        Math.sin(i + seed),
      ),
      shape,
    );
  await nv.withDevice("gpu", async (device) => {
    const check = async (y) => {
      const reference = y.evalSync(),
        actual = await y.eval({ device });
      if (actual.length !== reference.length) throw Error("attention length");
      actual.forEach((v, i) => {
        error = Math.max(error, Math.abs(v - reference[i]));
      });
      if (!(error < 2e-5)) throw Error("attention error " + error);
    };
    const q = tensor([2, 4, 3, 5]);
    for (const length of [2, 3, 65, 257]) {
      const k = tensor([2, 2, length, 5], 1),
        v = tensor([2, 2, length, 7], 2);
      for (const options of [
        { causal: true },
        { scale: 0 },
        { scale: -0.4, causal: true },
        {},
      ])
        await check(nv.scaledDotProductAttention(q, k, v, options));
    }
    await check(nv.scaledDotProductAttention(q, q, q));
    const x = tensor([2, 3, 8]),
      h = x
        .matmul(tensor([8, 8]))
        .reshape([2, 3, 4, 2])
        .transpose([0, 2, 1, 3]);
    await check(
      x.add(
        nv
          .scaledDotProductAttention(h, h, h, { causal: true })
          .transpose([0, 2, 1, 3])
          .reshape(x.shape),
      ),
    );
    const tokens = tensor([2, 3, 4, 2]);
    const heads = tokens.transpose([0, 2, 1, 3]);
    const output = nv.scaledDotProductAttention(heads, heads, heads);
    await check(tokens.add(output.transpose([0, 2, 1, 3])));
    let refused = false;
    try {
      await heads.add(output).eval({ device });
    } catch (e) {
      refused = /CPU/.test(e.message);
    }
    if (!refused)
      throw Error("logical head residual must not read token order");
  });
  return error;
}
async function checkProjections(nv) {
  const tensor = (shape, seed = 0) =>
    nv.array(
      Float32Array.from(
        { length: shape.reduce((x, y) => x * y) },
        (_, i) => Math.sin(i + seed) * 0.25,
      ),
      shape,
    );
  const x = tensor([2, 5, 6]),
    q = tensor([6, 8]),
    k = tensor([8, 6], 1),
    v = tensor([6, 8], 2),
    bias = tensor([8], 3),
    out = tensor([8, 6]);
  let error = 0;
  await nv.withDevice("gpu", async (device) => {
    const heads = (t) => t.reshape([2, 5, 2, 4]).transpose([0, 2, 1, 3]);
    const block = (input, weight, shift, source = input) => {
      const a = heads(input.matmul(q)),
        b = heads(new nv.nn.Linear(k).forward(source)),
        c = heads(new nv.nn.Linear(weight.transpose(), shift).forward(input));
      return input.add(
        nv
          .scaledDotProductAttention(a, b, c, { causal: true })
          .transpose([0, 2, 1, 3])
          .reshape([2, 5, 8])
          .matmul(out),
      );
    };
    const check = async (y) => {
      const reference = y.evalSync(),
        actual = await y.eval({ device });
      if (actual.length !== reference.length) throw Error("projection length");
      actual.forEach((v, i) => {
        error = Math.max(error, Math.abs(v - reference[i]));
      });
      if (!(error < 2e-5)) throw Error("projection mismatch " + error);
    };
    await check(block(x, v, bias));
    await check(block(tensor(x.shape, 1), v, bias));
    await check(block(x, q, bias));
    await check(block(x, q, undefined));
    await check(block(x, v, tensor([8], 4)));
    let rejected = false;
    try {
      await block(x, v, bias, tensor(x.shape, 2)).eval({ device });
    } catch (e) {
      rejected = /CPU/.test(e.message);
    }
    if (!rejected) throw Error("mixed projection sources");
    await check(block(x, v, bias));
  });
  return error;
}
if (process.argv[2] === "metal") await checkProjections(nv);
async function checkGelu(nv, center) {
  let error = 0;
  const tensor = (shape, seed = 0) =>
    nv.array(
      Float32Array.from(
        { length: shape.reduce((x, y) => x * y) },
        (_, i) => Math.sin(i + seed) * 0.125,
      ),
      shape,
    );
  await nv.withDevice("gpu", async (device) => {
    const check = async (y) => {
      const reference = y.evalSync(),
        actual = await y.eval({ device });
      if (actual.length !== reference.length) throw Error("GELU length");
      actual.forEach((v, i) => {
        error = Math.max(error, Math.abs(v - reference[i]));
      });
      if (!(error < 2e-5)) throw Error("GELU mismatch " + error);
    };
    const inputs = Array.from({ length: 1025 }, (_, i) => (i - 512) / 64);
    const cut = Math.SQRT2 * 0.9277344;
    inputs.push(-100, 100, cut - 1e-6, cut + 1e-6, -cut - 1e-6, -cut + 1e-6);
    const x = nv.array(inputs, [inputs.length, 1]),
      w = nv.array([[1]]);
    const y = x.matmul(w);
    for (const graph of [
      y.gelu(),
      y.relu(),
      y,
      y.gelu().add(x),
      x.add(y).gelu(),
      x.add(y.gelu()).gelu(),
      y.relu().add(x).gelu(),
      y.gelu().add(x).relu(),
    ])
      await check(graph);
    // Use the same two 64-channel heads on Metal and CUDA.
    const tokens = tensor([2, 5, 128]);
    const norm = center ? new nv.nn.LayerNorm() : new nv.nn.RMSNorm();
    const z = norm.forward(tokens);
    const heads = (seed) =>
      z
        .matmul(tensor([128, 128], seed))
        .reshape([2, 5, 2, 64])
        .transpose([0, 2, 1, 3]);
    const a = nv.scaledDotProductAttention(heads(1), heads(2), heads(3), {
      causal: true,
    });
    const h = tokens.add(
      a
        .transpose([0, 2, 1, 3])
        .reshape(tokens.shape)
        .matmul(tensor([128, 128], 4)),
    );
    const ff = new nv.nn.Sequential(
      new nv.nn.Linear(tensor([32, 128], 5), tensor([32])),
      new nv.nn.GELU(),
      new nv.nn.Linear(tensor([128, 32], 6), tensor([128])),
    );
    const output = h.add(ff.forward(norm.forward(h)));
    await check(output);
    await check(output);
  });
  return error;
}
await checkGelu(nv, false);
if (supportsLayerNorm) await checkGelu(nv, true);
for (const flags of [512, 1026, 2048, 2060, 4096])
  assert.throws(() => new Dense([{ ...stage, flags }]));
console.log(process.argv[2], "passed");
