import test from "node:test";
import assert from "node:assert/strict";
import { checkPlan, checkShape, smallBatch } from "../src/webgpu/limits.js";
import { createSession } from "../src/webgpu/index.js";

test("worker module initializes before a GPU is requested", async (t) => {
  globalThis.self = {};
  t.after(() => { delete globalThis.self; });
  await import("../src/webgpu/worker.js");
  assert.equal(typeof self.onmessage, "function");
});

test("worker rejects concurrent commands throughout startup", async (t) => {
  const replies = [];
  const original = Object.getOwnPropertyDescriptor(globalThis, "navigator");
  t.after(() => {
    if (original) Object.defineProperty(globalThis, "navigator", original);
    else delete globalThis.navigator;
    delete globalThis.isSecureContext;
    delete globalThis.postMessage;
    delete globalThis.self;
  });
  globalThis.self = {};
  globalThis.isSecureContext = true;
  globalThis.postMessage = (reply) => replies.push(reply);
  let finish;
  const adapter = new Promise((resolve) => { finish = resolve; });
  Object.defineProperty(globalThis, "navigator", {
    configurable: true, value: { gpu: { requestAdapter: () => adapter } },
  });
  await import("../src/webgpu/worker.js?startup");
  const opening = self.onmessage({ data: { id: 0, op: "open" } });
  await self.onmessage({ data: { id: 1, op: "run" } });
  assert.deepEqual(replies, [{ id: 1, error: "busy" }]);
  finish(null);
  await opening;
  assert.deepEqual(replies[1], { id: 0, error: "adapter" });
});

const limits = new Proxy({}, { get: () => 2 ** 30 });
test("reject excess work and binding sizes before dispatch", () => {
  assert.throws(() => checkShape([4096, 1024, 1024], limits), {
    code: "shape",
  });
  assert.throws(() => checkShape([1, 1, 1], {}), { code: "limits" });
  assert.deepEqual(checkShape([33, 65, 17], limits), [2145, 1105, 17, 593]);
});
test("server import is inert and backend selection is explicit", async () => {
  await assert.rejects(createSession({ backend: "auto" }), { code: "backend" });
  await assert.rejects(createSession({ backend: "webgpu" }), {
    code: "unavailable",
  });
});
test("loss, cancellation and retired replies cannot cross generations", async (t) => {
  let worker;
  globalThis.isSecureContext = true;
  globalThis.Worker = class {
    constructor() {
      worker = this;
    }
    postMessage({ id, op }) {
      if (op === "open")
        queueMicrotask(() =>
          this.onmessage({ data: { id, version: 9, limits } }),
        );
    }
    terminate() {
      this.closed = true;
    }
  };
  t.after(() => {
    delete globalThis.Worker;
    delete globalThis.isSecureContext;
  });
  const input = {
    flags: 0,
    shape: [1, 1, 1],
    weights: new Float32Array([1]),
    bias: new Float32Array([0]),
  };
  for (let i = 0; i < 100; i++) {
    const s = await createSession({ backend: "webgpu" });
    const old = worker;
    const request = i % 4 < 2
      ? { x: input.weights, layers: [input] }
      : { x: new Float32Array(64), layers: [
          { shape: [1, 64, 64], flags: 2, packed: true, weights: new Float32Array(640) },
          { shape: [1, 64, 1], flags: 0, packed: true, weights: new Float32Array(10) },
        ] };
    const c = new AbortController();
    const p = s.run(request, c.signal);
    await assert.rejects(s.run(request), { code: "busy" });
    if (i % 2) c.abort();
    else old.onmessage({ data: { error: "lost" } });
    await assert.rejects(p, { code: i % 2 ? "cancelled" : "lost" });
    assert(old.closed);
    s.dispose();
    s.dispose();
    const fresh = await createSession({ backend: "webgpu" });
    await assert.rejects(s.run(request), {
      code: i % 2 ? "cancelled" : "lost",
    });
    const result = fresh.run(request);
    old.onmessage({ data: { id: 1, values: new Float32Array([10]) } });
    worker.onmessage({ data: { id: 1, values: new Float32Array([1]) } });
    assert.deepEqual(await result, new Float32Array([1]));
    fresh.dispose();
  }
});
test("count padded tile work and staging bytes", () => {
  assert.throws(() => checkShape([1, 2000000, 1], limits), { code: "shape" });
  assert.throws(() => checkShape([3000, 1, 3000], limits), { code: "limits" });
});
test("count every required adapter limit", () => {
  for (const key of [
    "maxBindingsPerBindGroup",
    "maxBufferSize",
    "maxStorageBufferBindingSize",
    "maxComputeWorkgroupsPerDimension",
    "maxUniformBufferBindingSize",
    "maxComputeInvocationsPerWorkgroup",
    "maxComputeWorkgroupStorageSize",
  ]) {
    const low = new Proxy(
      {},
      { get: (_, name) => (name === key ? 0 : 2 ** 30) },
    );
    assert.throws(() => checkShape([33, 65, 17], low), { code: "limits" });
  }
});

test("copy inputs, reuse only matching parameters and reject malformed replies", async (t) => {
  let worker;
  globalThis.isSecureContext = true;
  globalThis.Worker = class {
    constructor() {
      worker = this;
    }
    postMessage(request, transfer) {
      this.last = structuredClone(request, { transfer });
      const { id, op } = request;
      if (op === "open") this.onmessage({ data: { id, version: 9, limits } });
    }
    terminate() {
      this.closed = true;
    }
  };
  t.after(() => {
    delete globalThis.Worker;
    delete globalThis.isSecureContext;
  });
  const s = await createSession({ backend: "webgpu" });
  const data = {
    shape: [1, 1, 1],
    x: Float32Array.of(3),
    weights: Float32Array.of(2),
    bias: Float32Array.of(1),
  };
  const layer = { ...data, flags: 0 };
  const request = { x: data.x, layers: [layer] };
  await assert.rejects(s.run({ ...request, x: new Float32Array(2) }), {
    code: "input",
  });
  await assert.rejects(s.run(request, AbortSignal.abort()), {
    code: "cancelled",
  });
  const first = s.run(request);
  await assert.rejects(s.run(request), { code: "busy" });
  data.x[0] = 6;
  assert.equal(worker.last.x[0], 3);
  assert.equal(worker.last.layers[0].weights[0], 2);
  assert.equal(data.weights[0], 2);
  assert.equal(data.bias[0], 1);
  function reply() {
    worker.onmessage({
      data: { id: worker.last.id, values: Float32Array.of(7) },
    });
  }
  reply();
  assert.equal((await first)[0], 7);
  const repeat = s.run(request);
  assert.equal(worker.last.layers, undefined);
  reply();
  await repeat;
  for (const changed of [
    { flags: 2 },
    { flags: 8 },
    { flags: 1, eps: 1e-5 },
    { weights: Float32Array.of(9) },
    { bias: Float32Array.of(0) },
  ]) {
    const next = s.run({ x: data.x, layers: [{ ...layer, ...changed }] });
    const sent = worker.last.layers[0];
    if (changed.flags === 2 || changed.bias) assert.equal(sent.weights, null);
    if (changed.flags === 2 || changed.weights) assert.equal(sent.bias, null);
    if (changed.flags === 8 || changed.eps) assert.ok(sent.weights && sent.bias);
    reply();
    await next;
    const reset = s.run(request);
    assert.ok(worker.last.layers);
    reply();
    await reset;
  }
  const malformed = s.run(request);
  worker.onmessage({
    data: { id: worker.last.id, values: new Float32Array(2) },
  });
  await assert.rejects(malformed, { code: "invalid_reply" });
  assert(worker.closed);
});
test("opening owns the slot and failure releases it", async (t) => {
  let worker,
    starts = 0;
  globalThis.isSecureContext = true;
  globalThis.Worker = class {
    constructor() {
      worker = this;
      starts++;
    }
    postMessage() {}
    terminate() {
      this.closed = true;
    }
  };
  t.after(() => {
    delete globalThis.Worker;
    delete globalThis.isSecureContext;
  });
  const open = () => createSession({ backend: "webgpu" });
  const opening = open();
  await assert.rejects(open(), { code: "busy" });
  assert.equal(starts, 1);
  worker.onmessage({ data: { id: 0, version: 8, limits } });
  await assert.rejects(opening, { code: "invalid_reply" });
  assert(worker.closed);
  const retry = open();
  worker.onmessage({ data: { id: 0, version: 9, limits } });
  const s = await retry;
  await assert.rejects(open(), { code: "busy" });
  s.dispose();
  const controller = new AbortController();
  const cancelled = createSession({
    backend: "webgpu",
    signal: controller.signal,
  });
  controller.abort();
  await assert.rejects(cancelled, { code: "cancelled" });
  assert(worker.closed);
});
test("validate connectivity, aggregate padded work and live storage", () => {
  const stage = (m, k, n) => ({ shape: [m, k, n], flags: 0 });
  assert.throws(() => checkPlan([], limits));
  assert.throws(() => checkPlan(Array(33).fill(stage(1, 1, 1)), limits));
  assert.throws(() => checkPlan([stage(1, 2, 3), stage(1, 2, 3)], limits));
  assert.throws(() => checkPlan([stage(2, 2, 2), stage(1, 2, 3)], limits));
  assert.throws(
    () => checkPlan([stage(1024, 1024, 1024), stage(1024, 1024, 1)], limits),
    { code: "limits" },
  );
  assert.throws(
    () => checkPlan([stage(1, 10000, 900), stage(1, 900, 10000)], limits),
    { code: "limits" },
  );
  const { bytes, output } = checkPlan([stage(2, 3, 4), stage(2, 4, 5)], limits);
  assert.equal(output, 10);
  assert.equal(
    bytes,
    4 * (6 + 12 + 4 + 8 + 32 + 20 + 5 + 10 + 32 + 10 + 32) + 32,
  );
});

test("regroup rows using only the preceding logical output", () => {
  const stage = (m, k, n) => ({ shape: [m, k, n], flags: 1 });
  const first = stage(2, 3, 4);
  const { bytes, output } = checkPlan([first, stage(4, 2, 3)], limits);
  assert.equal(output, 12);
  assert.equal(
    bytes,
    4 * (6 + 12 + 4 + 8 + 32 + 6 + 3 + 12 + 32 + 12 + 32) + 32,
  );
  // Guard storage is not available to the next layer.
  assert.throws(() => checkPlan([first, stage(4, 10, 3)], limits), {
    code: "shape",
  });
});

test("residual references must be available and have the output size", () => {
  const stage = (shape, flags = 0) => ({ shape, flags });
  const first = stage([2, 3, 4]);
  const plain = checkPlan([first, stage([2, 4, 3])], limits);
  assert.deepEqual(checkPlan([first, stage([2, 4, 3], 14)], limits), plain);
  for (const flags of [4, 8, 16, 264, 2 ** 32 + 8, Infinity])
    assert.throws(() => checkPlan([stage([2, 3, 4], flags)], limits), {
      code: "shape",
    });
  assert.throws(() => checkPlan([first, stage([2, 4, 3], 16)], limits), {
    code: "shape",
  });
  assert.throws(
    () =>
      checkShape(
        [2, 2, 2],
        new Proxy(
          { maxStorageBuffersPerShaderStage: 4 },
          { get: (obj, key) => obj[key] ?? 2 ** 30 },
        ),
      ),
    { code: "limits" },
  );
});

test("normalization budgets row vectors and one workgroup per row", () => {
  const stage = { shape: [2, 4096, 4096], flags: 1, eps: 1e-5 };
  const plan = checkPlan([stage], limits);
  assert.equal(plan.output, 8192);
  assert.deepEqual(plan.counts[0], [8192, 4096, 4096, 8224]);
  for (const eps of [0, -1, 1e-40, 1e80, Infinity, NaN, "1e-5"])
    assert.throws(() => checkPlan([{ ...stage, eps }], limits), {
      code: "shape",
    });
  assert.throws(() => checkPlan([{ ...stage, shape: [1, 3, 4] }], limits), {
    code: "shape",
  });
  assert.throws(
    () =>
      checkPlan([{ ...stage, flags: 0, bias: new Float32Array(4096) }], limits),
    { code: "shape" },
  );
  const narrow = new Proxy(
    { maxComputeWorkgroupsPerDimension: 1 },
    { get: (obj, key) => obj[key] ?? 2 ** 30 },
  );
  assert.throws(() => checkPlan([stage], narrow), { code: "limits" });
});

test("attention bounds grouped heads, scratch storage and shared inputs", () => {
  const layer = {
    shape: [6, 5, 7],
    flags: 0,
    weights: new Float32Array(10),
    bias: new Float32Array(14),
    attention: [1, 2, 1, 2, 0, 1],
  };
  checkPlan([layer], limits);
  for (const attention of [
    [1, 2, 3, 2, 0, 1],
    [1, 2, 1, 2049, 0, 1],
    [1, 2, 1, 2, 0x7fc00000, 1],
    [1, 2, 1, 2, 0, 4],
    [1, 2, 1, 2, 0, ,],
  ]) {
    assert.throws(() => checkPlan([{ ...layer, attention }], limits), {
      code: "shape",
    });
  }
  for (const change of [
    { weights: undefined },
    { bias: undefined },
    { flags: 1 },
  ])
    assert.throws(() => checkPlan([{ ...layer, ...change }], limits), {
      code: "shape",
    });
  const tied = { shape: [6, 5, 5], flags: 0, attention: [1, 2, 2, 3, 0, 15] };
  checkPlan([tied], limits);
  assert.throws(
    () => checkPlan([{ ...tied, weights: layer.weights }], limits),
    { code: "shape" },
  );
  assert.throws(
    () =>
      checkPlan(
        [tied],
        new Proxy(
          {},
          {
            get: (_, key) =>
              key === "maxComputeWorkgroupStorageSize" ? 8447 : 2 ** 30,
          },
        ),
      ),
    { code: "limits" },
  );
});

test("packed attention consumes three projections and no external KV", () => {
  const product = { shape: [3, 4, 18], flags: 0 };
  const row = { shape: [6, 3, 3], flags: 0, attention: [1, 2, 2, 3, 0, 25] };
  const plan = checkPlan([product, row], limits);
  assert.deepEqual(plan.counts[1].slice(0, 3), [54, 0, 0]);
  for (const layers of [
    [row],
    [{ ...product, shape: [3, 4, 6] }, row],
    [product, { ...row, weights: Float32Array.of(1) }],
    [product, { ...row, attention: [1, 2, 2, 3, 0, 20] }],
  ]) {
    assert.throws(() => checkPlan(layers, limits), { code: "shape" });
  }
});

test("GELU cannot alias a skip or a second activation", () => {
  const stage = { shape: [1, 1, 1], flags: 1024 };
  checkPlan([stage], limits);
  checkPlan([{ ...stage, flags: 3080 }], limits);
  for (const flags of [512, 1026, 2048, 2060, 4096])
    assert.throws(() => checkPlan([{ ...stage, flags }], limits), {
      code: "shape",
    });
  for (const extra of [{ eps: 1e-5 }, { attention: [1, 1, 1, 1, 0, 2] }])
    assert.throws(() => checkPlan([{ ...stage, ...extra }], limits), {
      code: "shape",
    });
});

test("narrow transposed products require aligned vectors and a legal grid", () => {
  const shape = [1, 1024, 3072];
  const layer = { shape, flags: 1 };
  const grid = { maxComputeWorkgroupsPerDimension: 768 };
  assert.ok(smallBatch(layer, grid));
  assert.ok(smallBatch({ shape: [4, 512, 256], flags: 3 }, grid));
  assert.ok(!smallBatch(layer, { maxComputeWorkgroupsPerDimension: 767 }));
  for (const change of [
    { shape: [5, 1024, 3072] },
    { shape: [1, 1020, 3072] },
    { shape: [1, 1024, 3071] },
    { shape: [1, 256, 3072] },
    { shape: [1, 1024, 128] },
    { flags: 0 },
    { flags: 9 },
    { flags: 1025 },
    { eps: 1e-5 },
    { attention: [1, 1, 1, 1, 0, 0] },
  ]) assert.ok(!smallBatch({ ...layer, ...change }, grid));
});

test("packed planning counts metadata, output guard and both readback copies", () => {
  const packed = { shape: [3, 1024, 3072], flags: 0, packed: true };
  const plan = checkPlan([packed], limits);
  assert.deepEqual(checkPlan([{ ...packed, flags: 1024 }], limits), plan);
  for (const flags of [1026, 1025, 2048])
    assert.throws(() => checkPlan([{ ...packed, flags }], limits));
  assert.deepEqual(plan.counts, [[3072, 491520, 3072, 9248]]);
  assert.equal(plan.bytes, 16 + 4 * (3072 + 491520 + 3072 + 9248 * 2));
  for (const change of [{ flags: 1 }, { eps: 1 }, { shape: [1, 63, 3] },
      { shape: [1, 1024, 104858] }, { packed: "true" }])
    assert.throws(() => checkPlan([{ ...packed, ...change }], limits));
  // Each layer fits individually. Three exceed the aggregate tile limit.
  const large = { ...packed, shape: [1, 4096, 4096] };
  assert.ok(checkPlan([large, large], limits));
  assert.throws(() => checkPlan([large, large, large], limits), { code: "limits" });
  const last = { ...packed, shape: [3, 3072, 1] };
  const chain = checkPlan([{ ...packed, flags: 2 }, last], limits);
  assert.equal(chain.output, 3);
  assert.equal(chain.bytes, plan.bytes - 4 * 9248 + 16 + 4 * (480 + 1 + 35 * 2));
  assert.throws(() => checkPlan([packed, { ...last, packed: undefined }], limits));
  assert.throws(() => checkPlan([packed, { ...last, shape: [1, 9216, 1] }], limits));
  assert.throws(() => checkPlan([packed, packed], limits));
  assert.throws(() => checkPlan([packed], new Proxy({}, {
    get: (_, key) => key === "maxComputeWorkgroupsPerDimension" ? 767 : 2 ** 30,
  })), {code:"limits"});
});

test("only unchanged components at the same projection slot can be retained", async (t) => {
  const messages = [];
  globalThis.isSecureContext = true;
  globalThis.Worker = class {
    postMessage({ id, op, layers, x }, transfer) {
      const data = op === "open" ? { id, version: 9, limits } : { id, values: new Float32Array(x.length) };
      messages.push(structuredClone({ layers, x }, { transfer }));
      this.onmessage({ data });
    }
    terminate() {}
  };
  t.after(() => {
    delete globalThis.Worker;
    delete globalThis.isSecureContext;
  });
  const session = await createSession({ backend: "webgpu" });
  t.after(() => session.dispose());
  for (const packed of [undefined, true]) {
    const a = new Float32Array(packed ? 640 : 4096);
    const b = a.slice();
    const bias = new Float32Array(64);
    async function run(rows, first, second, offset, flags = 0) {
      const shape = [rows, 64, 64];
      const layers = [
        { shape, flags, packed, weights: first, bias: offset },
        { shape, flags: 0, packed, weights: second },
      ];
      await session.run({ layers, x: new Float32Array(rows * 64) });
      return messages.at(-1).layers;
    }
    await run(1, a, b, bias);
    for (let i = 0; i < 100; ++i) {
      const next = await run(i % 2 ? 1 : 8, a, b, bias, i % 2 ? 0 : 1024);
      assert.equal(next[0].bias, null);
      assert.deepEqual(next.map(layer => layer.weights), [null, null]);
    }
    const changed = await run(1, a, b, bias.slice());
    assert.equal(changed[0].weights, null);
    assert.ok(changed[0].bias instanceof Float32Array);
    const swapped = await run(1, b, a, undefined);
    assert.equal(swapped[0].bias, undefined);
    assert.ok(swapped.every(layer => layer.weights instanceof Float32Array));
  }
});

test("decoder rejects malformed layouts and parameters before opening an adapter", async () => {
  globalThis.self = {};
  try {
    const { decoder } = await import("../src/webgpu/worker.js");
    const planner = { decoder_block: () => 0 };
    for (const layout of [[16, 7, 128], [16, 8, 2 ** 32 + 128], [], null]) {
      await assert.rejects(decoder(planner, null, layout), { code: "shape" });
    }
    const empty = { decoder_block: () => 4, memory: { buffer: new ArrayBuffer(52) } };
    await assert.rejects(decoder(empty, new Uint32Array(2), [16,8,128]), { code: "weights" });
  } finally { delete globalThis.self; }
});

test("worker refusals expose only known codes for the current request", async (t) => {
  let reply;
  t.after(() => {
    delete globalThis.Worker;
    delete globalThis.isSecureContext;
  });
  globalThis.isSecureContext = true;
  globalThis.Worker = class {
    postMessage() {
      queueMicrotask(() => this.onmessage({ data: reply }));
    }
    terminate() {}
  };
  for (const [id, error, code] of [
    [0, "/private/input [12345]", "invalid_reply"],
    [0, "constructor", "invalid_reply"],
    [99, "adapter", "invalid_reply"],
    [undefined, "gpu_error", "gpu_error"],
    [undefined, "allocation", "invalid_reply"],
    [0, "adapter", "adapter"],
    [0, "allocation", "allocation"],
  ]) {
    reply = { id, error };
    await assert.rejects(createSession({ backend: "webgpu" }), (err) => {
      assert.equal(err.code, code);
      assert.doesNotMatch(err.message, /private|12345|constructor/);
      if (code !== "invalid_reply") assert.match(err.message, /cpu/);
      return true;
    });
  }
});
