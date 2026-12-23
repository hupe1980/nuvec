import test from "node:test";
import assert from "node:assert/strict";
import { PlanPool, checkCache, checkPlan, checkShape, smallBatch } from "../src/webgpu/limits.js";
import { createAPI, packProjection, sameLayers } from "../src/core.js";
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
  let finish, requests = 0;
  const adapter = new Promise((resolve) => { finish = resolve; });
  Object.defineProperty(globalThis, "navigator", {
    configurable: true, value: { gpu: { requestAdapter: () => { requests++; return adapter; } } },
  });
  await import("../src/webgpu/worker.js?startup");
  const opening = self.onmessage({ data: { id: 0, op: "open" } });
  await self.onmessage({ data: { id: 1, op: "run" } });
  assert.deepEqual(replies, [{ id: 1, error: "busy" }]);
  finish(null);
  await opening;
  assert.deepEqual(replies[1], { id: 0, error: "adapter" });
  assert.equal(requests, 2);

  const gpu = navigator.gpu;
  for (const first of [null, { info: { isFallbackAdapter: true } }, new Error("failed")]) {
    requests = 0;
    gpu.requestAdapter = async () => {
      if (++requests === 1) {
        if (first instanceof Error) throw first;
        return first;
      }
      return { info: { isFallbackAdapter: false }, limits, requestDevice: async () => { throw Error(); } };
    };
    await self.onmessage({ data: { id: 0, op: "open" } });
    assert.equal(requests, first === null ? 2 : 1);
    assert.deepEqual(replies.at(-1), { id: 0, error: first === null ? "device" : "adapter" });
  }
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
          this.onmessage({ data: { id, version: 19, limits } }),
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
    if (i % 8 >= 4) request.layers.push({ shape: [1, 1, 1], flags: 4096 });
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
      if (op === "open") this.onmessage({ data: { id, version: 19, limits } });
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
  worker.onmessage({ data: { id: 0, version: 18, limits } });
  await assert.rejects(opening, { code: "invalid_reply" });
  assert(worker.closed);
  const retry = open();
  worker.onmessage({ data: { id: 0, version: 19, limits } });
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
  for (const flags of [512, 1026, 2048, 2060, 4097])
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
  for (const flags of [9, 17, 33, 41]) assert.ok(smallBatch({ ...layer, flags }, grid));
  assert.ok(smallBatch({ shape: [4, 512, 256], flags: 3 }, grid));
  assert.ok(!smallBatch(layer, { maxComputeWorkgroupsPerDimension: 767 }));
  for (const change of [
    { shape: [5, 1024, 3072] },
    { shape: [1, 1020, 3072] },
    { shape: [1, 1024, 3071] },
    { shape: [1, 256, 3072] },
    { shape: [1, 1024, 128] },
    { flags: 0 },
    { flags: 13 },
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
    postMessage({ id, op, layers, x, cache, slot }, transfer) {
      const data = op === "open" ? { id, version: 19, limits } : { id, values: new Float32Array(x.length) };
      messages.push(structuredClone({ layers, x, cache, slot }, { transfer }));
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
  const w = new Float32Array(64 * 64);
  async function gated(gate, up = w) {
    await session.run({ x: new Float32Array(64), layers: [
      { shape: [1, 64, 128], flags: 8192, projections: [gate, undefined, up, undefined, 0] },
    ] });
    return messages.at(-1);
  }
  const first = await gated(w);
  const second = await gated(w.slice());
  assert.ok(first.slot < 0 && second.slot < 0 && first.slot !== second.slot);
  assert.equal((await gated(w)).layers, undefined);
  assert.ok((await gated(w, w.slice())).layers);
  assert.ok((await gated(w)).layers);
  for (let i = 0; i < 32; i++) await gated(w.slice());
  assert.ok((await gated(w)).layers);
  for (let i = 0; i < 40; ++i) {
    await gated(w.slice());
    assert.equal((await gated(w)).layers, undefined);
  }
  const plan = {
    x: new Float32Array(64),
    layers: [
      { shape: [1, 64, 192], flags: 0, projections: [w, undefined, w, undefined, w, undefined, 0] },
      { shape: [1, 64, 64], flags: 0, attention: [1, 1, 1, 1, 0x3e000000, 17] },
    ],
  };
  const append = (slot, start, inputs = plan) =>
    session.attend({ slot, start, capacity: 8, dims: [1, 1, 1, 1, 64] }, inputs);
  await append(1, 0);
  assert.equal(messages.at(-1).layers[0].weights.length, 64 * 192);
  assert.equal((await gated(w)).layers, undefined);
  await append(1, 1);
  assert.equal(messages.at(-1).layers, undefined);
  assert.equal(messages.at(-1).cache.start, 1);
  const other = structuredClone(plan);
  await append(3, 0, other);
  assert.equal(messages.at(-1).layers[0].weights.length, 64 * 192);
  await append(1, 2);
  assert.equal(messages.at(-1).layers, undefined);
  await append(3, 1, other);
  assert.equal(messages.at(-1).layers, undefined);
  await append(2, 0, other);
  assert.equal(messages.at(-1).layers[0].weights, null);
  await session.run(plan);
  assert.ok(messages.at(-1).layers);
  assert.equal(messages.at(-1).cache, undefined);
});

test("decoder rejects malformed layouts and parameters before opening an adapter", async () => {
  globalThis.self = {};
  try {
    const { decoder } = await import("../src/webgpu/decoder.js");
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
    [0, "tail", "tail"],
    [1, "tail", "invalid_reply"],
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

test("model upload reads one chunk ahead and waits for every queue barrier", async t => {
  globalThis.self = {};
  t.after(() => { delete globalThis.self; });
  const { upload } = await import("../src/lm-worker.js");
  const chunk = 16 << 20;
  const reads = [], writes = [], barriers = [];
  const file = {
    size: chunk * 2 + 4,
    slice(start, end) {
      reads.push(start);
      return { arrayBuffer: async () => new ArrayBuffer(Math.min(end, this.size) - start) };
    },
  };
  const gpu = {
    limits: { maxBufferSize: 1 << 26, maxStorageBufferBindingSize: 1 << 26 },
    params: [], buffer: words => words,
    device: { queue: {
      writeBuffer(target, offset, data) { writes.push([target, offset, data.length]); },
      onSubmittedWorkDone() {
        const barrier = Promise.withResolvers();
        barriers.push(barrier);
        return barrier.promise;
      },
    } },
  };
  const ranges = Uint32Array.of(0, file.size / 4, 0, file.size, 0, 4);
  const pending = upload(file, ranges, "0".repeat(64), gpu);
  await Promise.resolve();
  assert.deepEqual(reads, [0, chunk]);
  assert.deepEqual(writes, [[file.size / 4, 0, chunk / 4]]);
  const error = Error("queue lost");
  barriers[0].reject(error);
  await assert.rejects(pending, error);
  assert.equal(writes.length, 1);

  let drains = 0;
  gpu.device.queue.onSubmittedWorkDone = async () => { drains++; };
  writes.length = 0;
  await assert.rejects(upload(file, ranges, "0".repeat(64), gpu), { code: "checkpoint" });
  assert.equal(drains, 3);
  assert.deepEqual(writes.map(([, offset, n]) => [offset, n]), [
    [0, chunk / 4], [chunk, chunk / 4], [2 * chunk, 1],
  ]);
});

test("prefill stops at each chunk boundary and preserves the balanced tail", async t => {
  globalThis.self = {};
  const original = Object.getOwnPropertyDescriptor(globalThis, "scheduler");
  t.after(() => {
    delete globalThis.self;
    if (original) Object.defineProperty(globalThis, "scheduler", original);
    else delete globalThis.scheduler;
  });
  const { prefill } = await import("../src/lm-worker.js");
  let turns = 0;
  Object.defineProperty(globalThis, "scheduler", { configurable: true, value: {
    async postTask(resume, options) {
      assert.equal(options.priority, "background");
      turns++;
      resume();
    },
  } });
  const rows = [], tokens = new Uint32Array(210);
  const model = { async append(handle, ids, intermediate) {
    assert.equal(handle, 42);
    assert.equal(intermediate, true);
    rows.push(ids.length);
  } };
  for (const stop of [1, 2, 3]) {
    turns = rows.length = 0;
    assert.equal(await prefill(model, 42, tokens, () => turns === stop), null);
    assert.deepEqual(rows, [64, 64, 50].slice(0, stop));
  }
  turns = rows.length = 0;
  const tail = await prefill(model, 42, tokens);
  assert.deepEqual(rows, [64, 64, 50]);
  assert.equal(tail.length, 32);
  assert.equal(turns, 0);
  for (let n = 1; n <= 512; n++) {
    const ids = Uint32Array.from({ length: n }, (_, i) => i);
    let at = 0, calls = 0;
    const rest = await prefill({ async append(_, part) {
      assert.ok(part.length > 0 && part.length <= 65);
      assert.deepEqual(part, ids.slice(at, at + part.length));
      at += part.length;
      calls++;
    } }, 42, ids);
    assert.deepEqual(rest, ids.slice(at));
    assert.ok(rest.length >= 1 && rest.length <= 65);
    assert.equal(calls + 1, Math.ceil(n / 65));
  }
  delete globalThis.scheduler;
  let stopped = false;
  setTimeout(() => { stopped = true; }, 0);
  assert.equal(await prefill(model, 42, tokens, () => stopped), null);
});

test("decoder stop isolates requests and retires an unresponsive worker", async t => {
  const { loadDecoder } = await import("../src/lm.js");
  let worker, terminated = 0;
  const original = Object.getOwnPropertyDescriptor(globalThis, "navigator");
  t.after(() => {
    if (original) Object.defineProperty(globalThis, "navigator", original);
    else delete globalThis.navigator;
    delete globalThis.Worker;
    delete globalThis.isSecureContext;
  });
  t.mock.timers.enable({ apis: ["setTimeout"] });
  globalThis.isSecureContext = true;
  Object.defineProperty(globalThis, "navigator", { value: { gpu: {} }, configurable: true });
  globalThis.Worker = class {
    constructor() { worker = this; }
    postMessage(data) { this.last = data; }
    reply(data) { this.onmessage({ data: { id: this.last.id, ...data } }); }
    terminate() { terminated++; }
  };
  const hash = "0".repeat(64), weights = new Blob(["test"]);
  const files = { weights, tokenizer: weights,
    checkpoint: { eos: 1, headerSHA256: hash, tokenizerSHA256: hash, chunksSHA256: hash } };
  const open = () => {
    const loading = loadDecoder(files);
    worker.reply({ result: 1 });
    return loading;
  };
  const load = new AbortController();
  const block = event => event.stopImmediatePropagation();
  load.signal.addEventListener("abort", block);
  const loading = loadDecoder({ ...files, signal: load.signal });
  load.abort();
  t.mock.timers.tick(120000);
  await assert.rejects(loading, { code: "cancelled" });
  assert.equal(terminated, 1);

  const model = await open();
  const before = worker.last;
  await assert.rejects(model.generate("🙂".repeat(1025)), { code: "context" });
  assert.equal(worker.last, before);
  const over = model.generate("1".repeat(482), { maxTokens: 32 });
  worker.reply({ overflow: 482 });
  await assert.rejects(over, { code: "context", promptTokens: 482, maxPromptTokens: 481, maxTokens: 32 });
  const limit = model.generate("🙂".repeat(1024));
  assert.equal(worker.last.prompt.byteLength, 4096);
  assert.equal(worker.last.cancellable, false);
  worker.reply({ result: { text: "", tokens: [], promptTokens: 1, finishReason: "eos" } });
  assert.equal((await limit).finishReason, "eos");
  const bounded = model.generate("a", { maxTokens: 1 });
  worker.reply({ result: { text: "ok", tokens: [2], promptTokens: 1, finishReason: "length" } });
  assert.equal((await bounded).finishReason, "length");
  await assert.rejects(model.generate("a", { signal: AbortSignal.abort() }), { code: "cancelled" });
  const ac = new AbortController();
  let text = "";
  ac.signal.addEventListener("abort", block);
  const first = model.generate("a", { signal: ac.signal, onText: chunk => { text += chunk; } });
  const id = worker.last.id;
  assert.equal(worker.last.cancellable, true);
  worker.reply({ chunk: "a" });
  ac.abort();
  ac.abort();
  assert.deepEqual(worker.last, { id, stop: true });
  worker.reply({ chunk: "late" });
  const result = { text: "ok", tokens: [2], promptTokens: 1, finishReason: "eos" };
  worker.reply({ result });
  await assert.rejects(model.generate("b"), { code: "busy" });
  worker.reply({ stopped: true });
  await assert.rejects(first, { code: "cancelled" });
  const next = model.generate("b", { onText: chunk => { text += chunk; } });
  worker.reply({ id, chunk: "stale" });
  worker.reply({ id, stopped: true });
  worker.reply({ result });
  assert.deepEqual(await next, result);
  assert.equal(text, "a");
  assert.equal(terminated, 1);

  const stalled = new AbortController();
  const pending = model.generate("c", { signal: stalled.signal });
  stalled.abort();
  t.mock.timers.tick(5000);
  await assert.rejects(pending, { code: "timeout" });
  await assert.rejects(model.generate("d"), { code: "disposed" });
  model.dispose();
  assert.equal(terminated, 2);
  const last = await open();
  const late = new AbortController();
  const request = last.generate("deadline", { signal: late.signal });
  t.mock.timers.tick(119999);
  late.abort();
  t.mock.timers.tick(1);
  await assert.rejects(request, { code: "timeout" });
  assert.equal(terminated, 3);

  const throwing = await open();
  const reason = new Error("render failed");
  const streamed = throwing.generate("callback", { onText() { throw reason; } });
  worker.reply({ chunk: "x" });
  await assert.rejects(streamed, error => error === reason);
  await assert.rejects(throwing.generate("again"), { code: "disposed" });

  const completed = await open();
  const done = new AbortController();
  const successful = completed.generate("finished", { signal: done.signal });
  done.signal.dispatchEvent(new Event("abort"));
  assert.equal(new TextDecoder().decode(worker.last.prompt), "finished");
  worker.reply({ result });
  done.abort();
  assert.deepEqual(await successful, result);
  const retry = completed.generate("retry");
  completed.dispose();
  await assert.rejects(retry, { code: "disposed" });

  for (const fail of [() => worker.onerror(), () => worker.reply({ id: 999, result }),
    () => worker.reply({ stopped: true, result }),
    ...[0, 1.5, 13, undefined].map(promptTokens => () => worker.reply({ result: { ...result, promptTokens } })),
    ...[[], Array(1), [-1], [1], Array(16).fill(2), Array(17).fill(2)].map(tokens => () => worker.reply({ result: { ...result, tokens } })),
    ...["length", "stop", undefined].map(finishReason => () => worker.reply({ result: { ...result, finishReason } })),
    () => worker.reply({ error: "private details" })]) {
    const fresh = await open();
    const broken = fresh.generate("test");
    fail();
    await assert.rejects(broken, { code: "runtime" });
    await assert.rejects(fresh.generate("again"), { code: "disposed" });
  }
  const inconsistent = await open();
  const tooLong = inconsistent.generate("1".repeat(482), { maxTokens: 32 });
  worker.reply({ result: { ...result, promptTokens: 482 } });
  await assert.rejects(tooLong, { code: "runtime" });
  await assert.rejects(inconsistent.generate("again"), { code: "disposed" });

  for (const overflow of [481, 481.5, 3 * 482 + 1, "482", Infinity, null]) {
    const bad = await open();
    const refused = bad.generate("1".repeat(482), { maxTokens: 32 });
    worker.reply({ overflow });
    await assert.rejects(refused, { code: "runtime" });
    await assert.rejects(bad.generate("retry"), { code: "disposed" });
  }
});

test("the browser example accepts exactly one matching file pair in either order", async () => {
  const { checkpoints, selectCheckpoint } = await import("../examples/qwen3/checkpoint.js");
  const tokenizer = { name: "tokenizer.json", size: 1 };
  for (const checkpoint of checkpoints) {
    const weights = { name: "model.safetensors", size: checkpoint.bytes };
    for (const files of [[weights, tokenizer], [tokenizer, weights]]) {
      assert.deepEqual(selectCheckpoint(files), { weights, tokenizer, checkpoint });
    }
    for (const files of [[], [weights], [tokenizer], [weights, weights], [weights, tokenizer, tokenizer],
      [weights, { ...tokenizer, size: 0 }], [{ ...weights, size: 1 }, tokenizer]]) {
      assert.throws(() => selectCheckpoint(files), /model\.safetensors/);
    }
  }
});

test("terminal softmax uses no weights and observes row dispatch limits", () => {
  const end = { shape: [4, 10, 10], flags: 4096 };
  for (const packed of [undefined, true]) {
    const layer = { shape: [4, 64, 10], flags: 0, packed };
    assert.deepEqual(checkPlan([layer, end], limits).counts[1], [40, 0, 0, 72]);
  }
  assert.deepEqual(checkPlan([end], limits).counts[0], [40, 0, 0, 72]);
  for (const bad of [{ shape: [0, 10, 10] }, { shape: [4, 10, 11] },
    { shape: [1, 1025, 1025] }, { packed: true }, { eps: 1 }, { weights: null },
    { bias: null }, { flags: 4098 }])
    assert.throws(() => checkPlan([{ ...end, ...bad }], limits));
  assert.throws(() => checkPlan([end, end], limits));
  assert.throws(() => checkPlan([end], new Proxy(limits, {
    get: (target, key) => key === "maxComputeWorkgroupsPerDimension" ? 3 : target[key],
  })));
});

test("packed projection interleaves unequal widths per input channel", () => {
  const values = (...v) => Float32Array.of(...v);
  const { weights, bias } = packProjection({
    shape: [1, 2, 8],
    projections: [
      values(1, 2, 3, 4, 9, 10, 11, 12), undefined,
      values(5, 13, 6, 14), values(2, 3),
      values(7, 8, 15, 16), undefined,
      2, // Only the key projection stores output channels first.
    ],
  });
  assert.deepEqual(weights, Float32Array.from({ length: 16 }, (_, i) => i + 1));
  assert.deepEqual(bias, values(0, 0, 0, 0, 2, 3, 0, 0));
});

test("projection packing preserves mixed layouts, tile tails and bias gaps", () => {
  const k = 37;
  for (const widths of [[63, 63], [64, 64], [129, 65, 65], [257, 32, 32]]) {
    const n = widths.reduce((a, b) => a + b);
    for (let mask = 0; mask < 1 << widths.length; mask++) {
      const expected = new Float32Array(k * n), offsets = new Float32Array(n);
      const projections = [];
      let start = 0;
      for (const [j, width] of widths.entries()) {
        const matrix = new Float32Array(k * width + 2).subarray(1, -1);
        for (let row = 0; row < k; row++)
          for (let c = 0; c < width; c++) {
            const index = row * n + start + c;
            matrix[mask & (1 << j) ? c * k + row : row * width + c] =
              expected[index] = index ? index : -0;
          }
        const bias = j === 1 ? undefined : new Float32Array(width).fill(j + 1);
        if (bias) offsets.set(bias, start);
        projections.push(matrix, bias);
        start += width;
      }
      projections.push(mask);
      const before = structuredClone(projections);
      const packed = packProjection({ shape: [1, k, n], projections });
      assert.deepEqual(packed.weights, expected);
      assert.deepEqual(packed.bias, offsets);
      assert.deepEqual(projections, before);
    }
  }
});

test("projected GQA counts compact key and value rows", () => {
  const projection = { shape: [10, 16, 512], flags: 0 };
  const grouped = { shape: [40, 64, 64], flags: 0, attention: [2, 4, 2, 5, 0, 25] };
  assert.equal(checkPlan([projection, grouped], limits).counts[1][0], 5120);
  for (const width of [511, 513, 768])
    assert.throws(() => checkPlan([{ ...projection, shape: [10, 16, width] }, grouped], limits), { code: "shape" });
  for (const mode of [2, 6, 18, 20])
    assert.throws(() => checkPlan([projection, { ...grouped, attention: [2, 4, 2, 5, 0, mode] }], limits), { code: "shape" });
});

test("SwiGLU checks both product halves and exposes only the gated width", () => {
  const stage = { shape: [3, 5, 70], flags: 8192 };
  const plan = checkPlan([stage], limits);
  assert.equal(plan.output, 105);
  assert.equal(plan.counts[0][1], 350);
  checkPlan([stage, { shape: [3, 35, 2], flags: 0 }], limits);
  for (const change of [
    { shape: [3, 5, 69] }, { flags: 8193 }, { eps: 1e-5 }, { packed: true },
    { attention: [1, 1, 1, 3, 0, 2] },
  ]) assert.throws(() => checkPlan([{ ...stage, ...change }], limits), { code: "shape" });
  assert.throws(() => checkPlan([stage, { shape: [3, 70, 2], flags: 0 }], limits), { code: "shape" });
});

test("rotary metadata requires packed QKV, exact positions and a finite base", () => {
  const product = { shape: [10, 16, 512], flags: 0 };
  const layer = (mode, ...rotation) => ({
    shape: [40, 64, 64], flags: 0, attention: [2, 4, 2, 5, 0, mode, ...rotation],
  });
  const base = 0x461c4000;
  checkPlan([product, layer(16, 0x80000007, base)], limits);
  for (const invalid of [layer(16, 0), layer(16, 0, 0x7f800000), layer(16, 0, 0),
    layer(16, 2**24-4, base), layer(0, 0, base)])
    assert.throws(() => checkPlan([product, invalid], limits), { code: "shape" });
});

test("attention cache invalidates when rotation changes or is removed", () => {
  const block = (...params) => [{
    shape: [40, 64, 64], flags: 0, attention: [2, 4, 2, 5, 0, 16, ...params],
  }];
  const base = 0x461c4000;
  const previous = block(7, base);
  assert.ok(sameLayers(previous, block(7, base)));
  for (const next of [block(), block(8, base), block(7, base + 1), block(0x80000007, base)])
    assert.equal(sameLayers(previous, next), false);
});

test("only native cache matching permits token rows to change", () => {
  const w = new Float32Array(64);
  const plan = n => [
    { shape: [n, 1, 192], flags: 0, projections: [w, undefined, w, undefined, w, undefined, 0] },
    { shape: [n, 64, 64], flags: 0, attention: [1, 1, 1, n, 0, 17, 0, 0x461c4000] },
  ];
  const prompt = plan(16);
  assert.equal(sameLayers(prompt, plan(1)), false);
  assert.ok(sameLayers(prompt, plan(1), true));
  for (const change of [
    p => p[0].projections[2] = w.slice(),
    p => p[0].projections[6] = 1,
    p => p[0].shape[1]++,
    p => p[0].shape[2]++,
    p => p[0].flags++,
    p => p[0].eps = 1e-5,
    ...[0, 1, 2, 4, 5, 6, 7].map(j => p => p[1].attention[j]++),
  ]) {
    const next = plan(1);
    change(next);
    assert.equal(sameLayers(prompt, next, true), false);
  }
});

test("cache bounds cover the reserved pitch and last live token", () => {
  const request = { slot: 1, start: 2047, capacity: 2048, dims: [2, 4, 2, 1, 64] };
  const { output, reserved } = checkCache(request, limits);
  assert.equal(output, 2 * 4 * 64);
  assert.equal(reserved, 2 * 2 * 2048 * 64);
  for (const change of [
    { start: -1 }, { start: 2048 }, { capacity: 2049 },
    { slot: 0 }, { dims: [2, 3, 2, 1, 64] }, { dims: [2, 4, 2, 1, 8192] },
  ]) assert.throws(() => checkCache({ ...request, ...change }, limits));
});

test("hot plans survive both limits without changing the upload donor", () => {
  for (const [slots, bytes] of [[32, 4], [2, 2 ** 25]]) {
    const pool = new PlanPool();
    for (let i = 0; i < slots; i++) pool.put(i, bytes, i);
    pool.use(0);
    assert.equal(pool.source(slots), slots - 1);
    assert.equal(pool.get(1), 1); // inspecting a candidate must not refresh it
    pool.put(slots, bytes, slots);
    assert.equal(pool.get(1), undefined);
    assert.equal(pool.get(0), 0);
    pool.clear();
    assert.equal(pool.use(0), undefined);
  }
});

test("plan eviction bounds bytes and slots and transfers ownership once", () => {
  const pool = new PlanPool();
  const dropped = [];
  const put = (id, bytes, keep) => pool.put(id, bytes, {
    dispose: retained => dropped.push([id, retained]),
  }, keep);
  put(0, 2 ** 25);
  put(1, 2 ** 25);
  assert.ok(pool.get(0));
  put(2, 1);
  assert.equal(pool.get(0), undefined);
  const retained = new Set([{}]);
  put(1, 2 ** 26, retained);
  assert.deepEqual(dropped, [[0, undefined], [1, retained], [2, undefined]]);
  assert.throws(() => put(2, 2 ** 26 + 1), { code: "limits" });
  assert.equal(pool.source(1), pool.get(1));
  pool.clear();
  for (let i = 0; i < 33; i++) put(i, 1);
  assert.equal(pool.get(0), undefined);
  assert.ok(pool.get(1));
  pool.clear();
  pool.clear();
  assert.equal(pool.source(1), undefined);
  assert.equal(dropped.length, 37);
});

test("cache preflight preserves the prefix and submits only valid requests", async () => {
  const starts = [];
  const nv = createAPI(async () => ({
    backend: "webgpu",
    attend({ start }, [q]) {
      starts.push(start);
      return q;
    },
  }));
  const heads = (n, h = 8) => nv.array(new Float32Array(h * n * 64), [1, h, n, 64]);
  const x = heads(1), two = heads(2), three = heads(3);
  const closed = await nv.withDevice("gpu", async device => {
    const cache = new nv.nn.AttentionCache(4, device);
    const pending = cache.attend(three, three, three);
    await assert.rejects(cache.attend(x, x, x), /Await/);
    await pending;
    await assert.rejects(cache.attend(two, two, two), /capacity.*2 requested.*1 available/);
    await assert.rejects(cache.attend(x, heads(1, 2), heads(1, 2)), /layout.*new cache/i);
    await assert.rejects(cache.attend(two, two, two, { signal: AbortSignal.abort() }), { name: "AbortError" });
    assert.equal(cache.length, 3);
    await cache.attend(x, x, x);
    for (let i = 0; i < 7; i++)
      await new nv.nn.AttentionCache(2048, device).attend(x, x, x);
    const extra = new nv.nn.AttentionCache(2048, device);
    await assert.rejects(extra.attend(x, x, x), /8388608 requested.*8372224 available/);
    const wide = heads(1, 128);
    await assert.rejects(extra.attend(wide, wide, wide), /Reduce batch size/);
    const long = heads(2049, 1);
    await assert.rejects(extra.attend(long, long, long), /2048 tokens.*Shorten/);
    assert.equal(extra.length, 0);
    assert.deepEqual(starts, [0, 3, ...Array(7).fill(0)]);
    return cache;
  });
  await assert.rejects(closed.attend(x, x, x), /scope ended/);
});
