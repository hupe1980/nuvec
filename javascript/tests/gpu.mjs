// Run against the installed Node package or a browser module on localhost.
// From nine rows, CUDA attention rounds its factors to TF32 (10 mantissa bits).
let tolerance = 2e-5;
export async function checkGpu(nv, backend = "webgpu") {
  const full = backend !== "cuda";
  if (!full) tolerance = 4e-3;
  await checkProbabilities(nv);
  await checkNorms(nv, full);
  if (full) {
    await checkAttention(nv);
    await checkProjections(nv);
    await checkGelu(nv, true);
  }
  await checkGroupedProjections(nv);
  await checkGelu(nv, false);
  await checkProjectedCache(nv);
  await checkLayerReuse(nv);
  await checkCacheReuse(nv);
  return checkAttentionCache(nv);
}

async function checkProbabilities(nv) {
  await nv.withDevice("gpu", async device => {
    for (const width of [1, 10, 33, 1024]) {
      const values = Float32Array.from({ length: 3 * width }, (_, i) =>
        i < width ? 10000 : i < 2 * width ? -10000 + i % 7 : i % 2 ? 10000 : -10000);
      const scores = nv.array(values, [3, width]);
      const y = new nv.nn.Softmax().forward(scores);
      const expected = y.evalSync();
      const actual = await y.eval({ device });
      if (actual.length !== expected.length) throw Error("wrong probability count");
      for (let i = 0; i < actual.length; i += width) {
        let sum = 0;
        for (let j = i; j < i + width; j++) {
          const p = actual[j];
          if (!(p >= 0 && p <= 1 && Math.abs(p - expected[j]) < 2e-5))
            throw Error("invalid probability at " + j);
          sum += p;
        }
        if (Math.abs(sum - 1) > 2e-5) throw Error("probabilities must sum to one");
      }
    }
    const y = new nv.nn.Linear([[2, 1], [1, -2]], [1, -1])
      .forward(nv.array([[1, 2], [-3, 4]])).softmax();
    const expected = y.evalSync();
    const actual = await y.eval({ device });
    if (actual.length !== 4 || !actual.every((p, i) => Math.abs(p - expected[i]) < 2e-5))
      throw Error("dense softmax mismatch");
  });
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
      if (!(error < tolerance)) throw Error("attention error " + error);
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
      if (!(error < tolerance)) throw Error("projection mismatch " + error);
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

async function checkGroupedProjections(nv) {
  const tensor = (shape, seed) => nv.array(Float32Array.from(
    { length: shape.reduce((a, b) => a * b) },
    (_, i) => Math.sin(i * 0.37 + seed) * 0.08,
  ), shape);
  const x = tensor([2, 5, 16], 1);
  const q = tensor([16, 256], 2);
  const out = tensor([256, 16], 3);
  const up = tensor([16, 35], 7), down = tensor([35, 16], 8);
  const gate = new nv.nn.Linear(tensor([35, 16], 9), tensor([35], 10));
  const norm = new nv.nn.RMSNorm();
  const heads = (t, count) => t.reshape([2, 5, count, 64]).transpose([0, 2, 1, 3]);
  let error = 0;
  await nv.withDevice("gpu", async (device) => {
    const check = async (z) => {
      const expected = z.evalSync();
      const actual = await z.eval({ device });
      if (actual.length !== expected.length) throw Error("grouped output shape");
      actual.forEach((v, j) => { error = Math.max(error, Math.abs(v - expected[j])); });
      if (!(error < tolerance)) throw Error("grouped projection mismatch " + error);
    };
    for (const weight of [up, tensor([16, 35], 12), up])
      await check(nv.swiglu(gate.forward(x), x.matmul(weight)));
    const gateB = new nv.nn.Linear(tensor([35, 16], 13));
    for (const layer of [gate, gateB, gate, gateB])
      await check(nv.swiglu(layer.forward(x), x.matmul(up)));
    const mixed = nv.swiglu(gate.forward(x), tensor(x.shape, 2).matmul(up));
    try {
      await mixed.eval({ device });
      throw Error("accepted mixed gate sources");
    } catch (e) {
      if (e.code !== "unsupported_graph") throw e;
    }
    for (const count of [2, 1]) {
      const key = new nv.nn.Linear(tensor([64 * count, 16], 4), tensor([64 * count], 5));
      const value = tensor([16, 64 * count], 6);
      for (const causal of [false, true]) {
        const input = norm.forward(x);
        const query = heads(input.matmul(q), 4);
        const keys = heads(key.forward(input), count);
        const values = heads(input.matmul(value), count);
        for (const traditional of [false, true]) {
          const opts = { offset: 17, traditional, base: 256 };
          await check(nv.scaledDotProductAttention(
            nv.rope(query, opts), nv.rope(keys, opts), values, { causal },
          ));
        }
        const y = nv.scaledDotProductAttention(query, keys, values, { causal });
        // Dropping rotation must invalidate a cached rotated dispatch.
        await check(y);
        const mismatch = nv.scaledDotProductAttention(
          nv.rope(query), nv.rope(keys, { offset: 1 }), values, { causal },
        );
        try {
          await mismatch.eval({ device });
          throw Error("accepted mismatched rotary offsets");
        } catch (e) {
          if (e.code !== "unsupported_graph") throw e;
        }
        const h = x.add(y.transpose([0, 2, 1, 3]).reshape([2, 5, 256]).matmul(out));
        if (!causal) {
          await check(h);
          continue;
        }
        const hidden = norm.forward(h);
        const projected = hidden.matmul(up);
        await check(h.add(projected.gelu().matmul(down)));
        const z = h.add(nv.swiglu(gate.forward(hidden), projected).matmul(down));
        await check(z);
        await check(z);
      }
    }
  });
  return error;
}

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
      if (!(error < tolerance)) throw Error("GELU mismatch " + error);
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

async function checkCacheReuse(nv) {
  const [zero, one] = [0, 1].map(v => nv.array(new Float32Array(512).fill(v), [1, 8, 1, 64]));
  async function check(cache, value, expected) {
    const y = await cache.attend(one, one, value);
    if (!y.evalSync().every(v => v === expected)) throw Error("stale cache history");
  }
  await nv.withDevice("gpu", async device => {
    const cache = new nv.nn.AttentionCache(2048, device);
    for (let i = 0; i < 100; i++) {
      cache.clear();
      await check(cache, i % 2 ? one : zero, i % 2);
    }
    for (let i = 1; i < 8; i++) {
      const other = new nv.nn.AttentionCache(2048, device);
      await check(other, zero, 0);
      other.clear();
    }
    const extra = new nv.nn.AttentionCache(2048, device);
    try {
      await extra.attend(one, one, one);
      throw Error("missing scope limit");
    } catch (e) {
      if (!(e instanceof RangeError) || !/8388608 requested.*0 available/.test(e.message)) throw e;
    }
    await check(cache, zero, 0.5);
  });
  await nv.withDevice("gpu", device =>
    check(new nv.nn.AttentionCache(2048, device), one, 1));
}

async function checkAttentionCache(nv) {
  let cache;
  await nv.withDevice("gpu", async (device) => {
    cache = new nv.nn.AttentionCache(36, device);
    const other = new nv.nn.AttentionCache(36, device);
    let rewrite = Infinity;
    const chunk = (heads, start, count, phase) => {
      const data = Float32Array.from({ length: 2 * heads * count * 64 }, (_, i) =>
        Math.sin((start + Math.floor(i / 64) % count >= rewrite ? 4 : 0) + phase + Math.floor(i / (count * 64)) + (i % (count * 64) + start * 64) * 0.013));
      return nv.array(data, [2, heads, count, 64]);
    };
    async function append(target, n, phase = 0) {
      const start = target.length;
      const q = chunk(4, start, n, 1 + phase);
      const pending = target.attend(q, chunk(2, start, n, 2), chunk(2, start, n, 3));
      const end = start + n;
      const expected = nv.scaledDotProductAttention(
        q, chunk(2, 0, end, 2), chunk(2, 0, end, 3), { causal: true },
      ).evalSync();
      const actual = (await pending).evalSync();
      if (target.length !== end || actual.length !== expected.length ||
          !actual.every((v, i) => Math.abs(v - expected[i]) < tolerance))
        throw Error("cached attention differs from the full prefix");
    }
    await append(cache, 30);
    await append(other, 2, 1);
    await append(cache, 1);
    await append(cache, 1);
    await append(cache, 4);
    const rejected = async (promise) => {
      try { await promise; } catch { return; }
      throw Error("expected cache update rejection");
    };
    const x = chunk(2, 0, 1, 0);
    await rejected(cache.attend(chunk(4, 0, 1, 0), x, x));
    if (cache.length !== 36) throw Error("rejection changed length");
    cache.truncate(31);
    rewrite = 31;
    await append(cache, 2);
    cache.clear();
    await append(cache, 1);
    const q = chunk(4, 1, 1, 0);
    await rejected(cache.attend(q, x, x, { signal: AbortSignal.abort() }));
    const first = cache.attend(q, x, x);
    await rejected(cache.attend(q, x, x));
    await first;
    if (cache.length !== 2) throw Error("concurrent update committed");
    const controller = new AbortController();
    const cancelled = cache.attend(q, x, x, { signal: controller.signal });
    controller.abort();
    await rejected(cancelled);
    if (cache.length !== 2) throw Error("cancelled update committed");
  });
  return cache;
}

async function checkProjectedCache(nv) {
  const weights = [4, 2, 2].map((h, j) => nv.array(
    Float32Array.from({ length: 8 * h * 64 }, (_, i) => Math.sin(i + j) / 8),
    [8, h * 64],
  ));
  function project(start, n, traditional, offset = start) {
    const x = nv.array(Float32Array.from({ length: 16 * n }, (_, i) =>
      Math.cos(i % (n * 8) + start * 8 + Math.floor(i / (n * 8)))),
      [2, n, 8]);
    return weights.map((w, j) => {
      const t = x.matmul(w).reshape([2, n, j ? 2 : 4, 64]).transpose([0, 2, 1, 3]);
      return j === 2 || traditional === undefined ? t : nv.rope(t, { traditional, offset });
    });
  }
  await nv.withDevice("gpu", async device => {
    const caches = [undefined, false, true].map(() => new nv.nn.AttentionCache(40, device));
    for (const [i, traditional] of [undefined, false, true].entries()) {
      const cache = caches[i];
      for (const n of [3, 1, 1, 2]) {
        const start = cache.length;
        const [q, k, v] = project(start, n, traditional);
        const [, keys, values] = project(0, start + n, traditional);
        const expected = nv.scaledDotProductAttention(q, keys, values, { causal: true }).evalSync();
        const actual = (await cache.attend(q, k, v)).evalSync();
        if (cache.length !== start + n || actual.length !== expected.length ||
            !actual.every((x, j) => Math.abs(x - expected[j]) < tolerance))
          throw Error("cached projections disagree at " + start);
      }
      cache.truncate(3);
      let refused = false;
      try { await cache.attend(...project(3, 1, false, 4)); }
      catch (e) { refused = /offset/.test(e.message); }
      if (!refused || cache.length !== 3) throw Error("stale rotary offset accepted");
      const [q, k, v] = project(3, 1, traditional);
      const [, keys, values] = project(0, 4, traditional);
      const expected = nv.scaledDotProductAttention(q, keys, values, { causal: true }).evalSync();
      const replay = (await cache.attend(q, k, v)).evalSync();
      if (!replay.every((x, j) => Math.abs(x - expected[j]) < tolerance))
        throw Error("rollback changed the rotary position");
    }
    const projected = new nv.nn.AttentionCache(16, device);
    const linear = (phase, bias) => new nv.nn.Linear(nv.array(
      Float32Array.from({ length: 7 * 256 }, (_, j) => Math.cos(j + phase) / 64), [7, 256],
    ), bias);
    const first = linear(0, [1, 2, 3, 4, 5, 6, 7]);
    const second = linear(1);
    for (const [n, output] of [[3, first], [1, first], [1, first], [1, second]]) {
      const start = projected.length;
      const [q, k, v] = project(start, n, false);
      const [, keys, values] = project(0, start + n, false);
      const full = nv.scaledDotProductAttention(q, keys, values, { causal: true });
      const expected = output.forward(full.transpose([0, 2, 1, 3]).reshape([2, n, 256])).evalSync();
      if (start === 3) {
        await projected.attend(q, k, v, { output: new nv.nn.Linear([[1]]) }).then(
          () => { throw Error("accepted incorrect output width"); },
          e => { if (!(e instanceof RangeError)) throw e; },
        );
        if (projected.length !== start) throw Error("invalid projection advanced the cache");
      }
      const result = await projected.attend(q, k, v, { output });
      const actual = result.evalSync();
      if (result.shape.join() !== [2, n, 7].join() || projected.length !== start + n ||
          actual.length !== expected.length || !actual.every((v, j) => Math.abs(v - expected[j]) < tolerance))
        throw Error("cached output projection mismatch at " + start);
    }
    const skip = new nv.nn.AttentionCache(16, device);
    const out = new nv.nn.Linear(nv.array(
      Float32Array.from({ length: 8 * 256 }, (_, j) => Math.cos(j) / 64), [8, 256],
    ), new Float32Array(8).fill(0.25));
    for (const n of [3, 1, 1]) {
      const start = skip.length;
      const x = nv.array(new Float32Array(2 * n * 8).fill(start + 1), [2, n, 8]);
      const heads = weights.map((w, j) =>
        x.matmul(w).reshape([2, n, j ? 2 : 4, 64]).transpose([0, 2, 1, 3]));
      for (const options of [{ residual: x }, { output: out, residual: nv.array([1]) },
          { output: out, residual: nv.array(x.evalSync(), x.shape) }]) {
        await skip.attend(...heads, options).then(
          () => { throw Error("invalid residual accepted"); },
          e => { if (!(e instanceof TypeError || e instanceof RangeError)) throw e; },
        );
        if (skip.length !== start) throw Error("invalid residual advanced length");
      }
      const separate = (await skip.attend(...heads, { output: out })).add(x).evalSync();
      skip.truncate(start);
      const fused = await skip.attend(...heads, { output: out, residual: x });
      if (skip.length !== start + n || fused.shape.join() !== x.shape.join() ||
          !fused.evalSync().every((v, j) => Math.abs(v - separate[j]) < tolerance))
        throw Error("cached residual mismatch");
    }
    // The skip bypasses RMSNorm even when the normalized tensor has the same shape.
    const normalized = new nv.nn.AttentionCache(16, device);
    const scale = nv.array([1, 0.5, 0.25, 1, 1.5, 1, 2, 0.75]);
    const norm = new nv.nn.RMSNorm(scale, 1e-4);
    const tokens = (start, n) => nv.array(Float32Array.from({ length: 16 * n }, (_, i) =>
      2 * Math.cos(start * 8 + i % (n * 8) + Math.floor(i / (n * 8)))), [2, n, 8]);
    const projectNorm = (input, start) => weights.map((w, j) => {
      const t = input.matmul(w).reshape([2, input.shape[1], j ? 2 : 4, 64]).transpose([0, 2, 1, 3]);
      return j === 2 ? t : nv.rope(t, { offset: start });
    });
    const block = new nv.nn.AttentionCache(16, device);
    const ffLayer = (m, k, phase) => new nv.nn.Linear(
      nv.array(Float32Array.from({ length: m*k }, (_, i) => Math.sin(i+phase)/5), [m,k]),
      Float32Array.from({ length: m }, (_, i) => Math.cos(i+phase)/10),
    );
    const feedForward = { norm, gate: ffLayer(17,8,1), up: ffLayer(17,8,2), down: ffLayer(8,17,3) };
    const references = [];
    for (const n of [3, 1, 1, 2, 5, 4]) {
      const start = normalized.length;
      const x = tokens(start, n), z = norm.forward(x);
      const qkv = projectNorm(z, start);
      if (start === 3) {
        const merged = new nv.nn.RMSNorm().forward(x.reshape([1, 16])).reshape(x.shape);
        await normalized.attend(...projectNorm(merged, start)).then(
          () => { throw Error("accepted cross-token normalization"); },
          e => { if (!(e instanceof TypeError)) throw e; },
        );
        await normalized.attend(...qkv, { output: out, residual: z }).then(
          () => { throw Error("accepted normalized skip"); },
          e => { if (!(e instanceof TypeError)) throw e; },
        );
        if (normalized.length !== start) throw Error("invalid skip advanced cache");
      }
      const [, k, v] = projectNorm(norm.forward(tokens(0, start + n)), 0);
      const fresh = nv.scaledDotProductAttention(qkv[0], k, v, { causal: true });
      const expected = out.forward(fresh.transpose([0, 2, 1, 3]).reshape([2, n, 256])).add(x).evalSync();
      if (start === 3) {
        for (const bad of [null, {}, { ...feedForward, down: ffLayer(1,17,3) }]) {
          await block.attend(...qkv, { output: out, residual: x, feedForward: bad }).then(
            () => { throw Error("invalid block accepted"); },
            e => { if (!(e instanceof TypeError || e instanceof RangeError)) throw e; },
          );
          if (block.length !== start) throw Error("invalid block advanced cache");
        }
      }
      const h = nv.array(expected, x.shape), u = norm.forward(h);
      const ref = feedForward.down.forward(nv.swiglu(
        feedForward.gate.forward(u), feedForward.up.forward(u),
      )).add(h).evalSync();
      references.push([n, ref]);
      const y = await block.attend(...qkv, { output: out, residual: x, feedForward });
      const snapshot = await y.eval();
      if (!snapshot.every((v, i) => Math.abs(v - ref[i]) < tolerance))
        throw Error("cached readback mismatch");
      snapshot.fill(NaN);
      if (block.length !== start+n || y.shape.join() !== x.shape.join() ||
          !y.evalSync().every((v,i) => Math.abs(v-ref[i]) < tolerance))
        throw Error("cached feed-forward mismatch");
      const actual = await normalized.attend(...qkv, { output: out, residual: x });
      if (actual.shape.join() !== x.shape.join() || normalized.length !== start + n ||
          !actual.evalSync().every((v, i) => Math.abs(v - expected[i]) < tolerance))
        throw Error("pre-normalized residual mismatch at " + start);
    }
    normalized.clear();
    // No intervening upload from another cache can hide an invalid retained matrix.
    block.clear();
    for (const [n, ref] of references) {
      const start = block.length;
      const x = tokens(start, n);
      const result = await block.attend(...projectNorm(norm.forward(x), start),
        { output: out, residual: x, feedForward });
      if (!result.evalSync().every((v, i) => Math.abs(v - ref[i]) < tolerance) || block.length !== start + n)
        throw Error("cached block transition failed");
    }
    const headsOnly = projectNorm(new nv.nn.RMSNorm().forward(tokens(0, 2)), 0);
    const direct = await normalized.attend(...headsOnly);
    const reference = nv.scaledDotProductAttention(...headsOnly, { causal: true }).evalSync();
    if (!direct.evalSync().every((v, i) => Math.abs(v - reference[i]) < tolerance))
      throw Error("unweighted RMSNorm changed cached heads");
    // QKV and live attention alone cost exactly 2^30. RMSNorm must count too.
    const limit = new nv.nn.AttentionCache(592, device);
    const prefix = h => nv.array(new Float32Array(h * 80 * 64), [1, h, 80, 64]);
    await limit.attend(prefix(16), prefix(1), prefix(1));
    const chunk = new nv.nn.RMSNorm().forward(
      nv.array(new Float32Array(512 * 768), [1, 512, 768]),
    );
    const wide = h => chunk.matmul(nv.array(new Float32Array(768 * h * 64), [768, h * 64]))
      .reshape([1, 512, h, 64]).transpose([0, 2, 1, 3]);
    await limit.attend(wide(16), wide(1), wide(1)).then(
      () => { throw Error("ignored normalization work"); },
      e => { if (!/work limit/.test(e.message)) throw e; },
    );
    if (limit.length !== 80) throw Error("over-budget normalization committed");
    // The full block fits alone. Its 128 cached keys push it over 2^30.
    const bounded = new nv.nn.AttentionCache(640, device);
    const keys = nv.array(new Float32Array(128 * 64), [1, 1, 128, 64]);
    await bounded.attend(keys, keys, keys);
    const row = nv.array(new Float32Array(512 * 512), [1, 512, 512]);
    const zeros = (m, k) => new nv.nn.Linear(nv.array(new Float32Array(m*k), [m,k]));
    const one = () => zeros(64,512).forward(row).reshape([1,512,1,64]).transpose([0,2,1,3]);
    await bounded.attend(one(), one(), one(), {
      output: zeros(512,64), residual: row,
      feedForward: { norm: new nv.nn.RMSNorm(), gate: zeros(1230,512),
        up: zeros(1230,512), down: zeros(512,1230) },
    }).then(
      () => { throw Error("ignored feed-forward work"); },
      e => { if (!/work limit/.test(e.message)) throw e; },
    );
    if (bounded.length !== 128) throw Error("over-budget block committed");
    // Four rows exercise WebGPU's small-batch reduction. Zero projections
    // isolate the residual index and bias for each row and output channel.
    const short = new nv.nn.AttentionCache(4, device);
    const hidden = nv.array(Float32Array.from({ length: 4 * 256 }, (_, i) => i), [1, 4, 256]);
    const split = h => hidden.matmul(nv.array(new Float32Array(256 * h * 64), [256, h * 64]))
      .reshape([1, 4, h, 64]).transpose([0, 2, 1, 3]);
    const layer = new nv.nn.Linear(nv.array(new Float32Array(256 * 512), [256, 512]),
      new Float32Array(256).fill(0.5));
    const result = await short.attend(split(8), split(2), split(2), { output: layer, residual: hidden });
    if (!result.evalSync().every((v, i) => v === i + 0.5)) throw Error("residual row mismatch");
    // 256 new queries per head fit alone, but exceed the budget with 128 old keys.
    const large = new nv.nn.AttentionCache(384, device);
    const zero = h => nv.array(new Float32Array(h * 128 * 64), [1, h, 128, 64]);
    await large.attend(zero(96), zero(1), zero(1));
    const x = nv.array(new Float32Array(256), [1, 256, 1]);
    const heads = h => x.matmul(nv.array(new Float32Array(h * 64), [1, h * 64]))
      .reshape([1, 256, h, 64]).transpose([0, 2, 1, 3]);
    await large.attend(heads(96), heads(1), heads(1)).then(
      () => { throw Error("ignored retained work"); },
      e => { if (!/work limit/.test(e.message)) throw e; },
    );
    if (large.length !== 128) throw Error("over-budget append committed");
    // With 64 heads the prefix fits, but a 256-wide output pushes work over 2^30.
    const capped = new nv.nn.AttentionCache(384, device);
    await capped.attend(zero(64), zero(1), zero(1));
    const output = new nv.nn.Linear(nv.array(new Float32Array(4096 * 256), [256, 4096]));
    await capped.attend(heads(64), heads(1), heads(1), { output }).then(
      () => { throw Error("ignored output work"); },
      e => { if (!/work limit/.test(e.message)) throw e; },
    );
    if (capped.length !== 128) throw Error("over-budget output committed");
    // With no initial norm, the down projection skips to slot four (flags 33).
    short.clear();
    const complete = await short.attend(split(8), split(2), split(2), {
      output: layer, residual: hidden,
      feedForward: { norm: new nv.nn.RMSNorm(), gate: zeros(512,256),
        up: zeros(512,256), down: zeros(256,512) },
    });
    if (!complete.evalSync().every((v, i) => v === i + 0.5)) throw Error("wrong block skip");
    const controller = new AbortController();
    const update = caches[1].attend(...project(4, 1, false), { output: first, signal: controller.signal });
    controller.abort();
    await update.then(() => { throw Error("cancelled update succeeded"); }, () => {});
    if (caches[1].length !== 4) throw Error("cancelled projection advanced the cache");
  });
}

async function checkLayerReuse(nv) {
  const shape = [1, 1, 1, 64];
  const weights = [0.25, -0.5, 0.75].map(x => nv.array(new Float32Array(64).fill(x), [1, 64]));
  const zero = nv.array(new Float32Array(64), [1, 64]);
  const x = nv.array([2], [1, 1]);
  const split = w => x.matmul(w).reshape(shape).transpose([0, 2, 1, 3]);
  await nv.withDevice("gpu", async device => {
    const caches = Array.from({ length: 34 }, () => new nv.nn.AttentionCache(8, device));
    const histories = caches.map(() => []);
    async function append(i, w) {
      const cache = caches[i];
      const y = await cache.attend(split(zero), split(zero), split(w));
      const history = histories[i];
      history.push(2 * w.evalSync()[0]);
      const mean = history.reduce((a, b) => a + b) / history.length;
      if (cache.length !== history.length || !y.evalSync().every(v => Math.abs(v - mean) < tolerance))
        throw Error("wrong projection or history for layer " + i);
    }
    for (let step = 0; step < 3; step++) {
      await append(0, weights[0]);
      await append(1, weights[1]);
    }
    await append(0, weights[2]);
    for (let i = 2; i < caches.length; i++) {
      if (i === 32) await append(0, weights[2]);
      await append(i, weights[i % 3]);
    }
    await append(0, weights[2]);
    await append(1, weights[0]);
    await append(0, weights[1]);
  });
}
