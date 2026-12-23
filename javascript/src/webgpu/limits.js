const fail = (code) => Object.assign(Error(code), { code });
export const minimum = {
  maxStorageBuffersPerShaderStage: 5,
  maxUniformBuffersPerShaderStage: 1,
  maxUniformBufferBindingSize: 16,
  maxBindingsPerBindGroup: 6,
  maxBindGroups: 1,
  maxComputeWorkgroupSizeX: 8,
  maxComputeWorkgroupSizeY: 8,
  maxComputeWorkgroupSizeZ: 1,
  maxComputeInvocationsPerWorkgroup: 64,
  maxComputeWorkgroupStorageSize: 2048,
};
export const guard = 32;
export function checkShape(shape, limits, norm = false, attention, affine = false, softmax = false) {
  if (!Array.isArray(shape) || shape.length !== 3) throw fail("shape");
  const [m, k, n] = shape;
  let input = m * k;
  let weights = norm ? n : k * n,
    bias = n;
  if (softmax) {
    if (!norm || n > 1024 || k !== n) throw fail("shape");
    weights = bias = 0;
  }
  if (affine) {
    if (k % 64 || norm || attention !== undefined) throw fail("shape");
    weights = (k / 64) * n * 10;
  }
  if (attention !== undefined) {
    if (
      norm ||
      !Array.isArray(attention) ||
      (attention.length !== 6 && attention.length !== 8) ||
      ![...attention].every(
        (v) => Number.isInteger(v) && v >= 0 && v <= 0xffffffff,
      )
    )
      throw fail("shape");
    const [batch, h, kv, keys, bits, mode] = attention;
    const packed = mode & 16;
    const shared = mode & 18;
    if (attention.length === 8) {
      const base = new Float32Array(Uint32Array.of(attention[7]).buffer)[0];
      if (!packed || k % 2 || !Number.isFinite(base) || base < 1 ||
          (attention[6] & 0x7fffffff) + keys > 2 ** 24) throw fail("shape");
    }
    if (
      !batch ||
      !h ||
      !kv ||
      !keys ||
      keys > 2048 ||
      mode > 31 ||
      (packed && mode & 6) ||
      h % kv ||
      m % (batch * h) ||
      !Number.isFinite(new Float32Array(Uint32Array.of(bits).buffer)[0]) ||
      (shared ? (!packed && h !== kv) || m !== batch * h * keys || k !== n : mode & 4)
    )
      throw fail("shape");
    if (packed) input += 2 * batch * kv * keys * k;
    const rows = shared ? 0 : batch * kv * keys;
    weights = rows * k;
    bias = rows * n;
  }
  if (
    ![m, k, n].every((x) => Number.isSafeInteger(x) && x > 0) ||
    (attention
      ? m * attention[3] > 2 ** 24
      : norm
        ? k !== n
        : Math.ceil(m / 32) * Math.ceil(n / 32) * Math.ceil(k / 8) > 2 ** 17) ||
    input + weights + bias + m * n > 2 ** 24
  )
    throw fail("shape");
  const lengths = [input, weights, bias, m * n + guard];
  // Include guard rows, uniform storage and the second output copy for readback.
  if (
    4 * (lengths.reduce((a, b) => a + b, 0) + lengths[3]) + 16 >
    64 * 1024 ** 2
  )
    throw fail("limits");
  const required = {
    ...minimum,
    maxComputeWorkgroupSizeX: norm || attention ? 64 : minimum.maxComputeWorkgroupSizeX,
    maxUniformBufferBindingSize: attention ? 48 : 16,
    maxComputeWorkgroupStorageSize: attention ? 8448 : 2048,
    maxBufferSize: 4 * Math.max(...lengths),
    maxStorageBufferBindingSize: 4 * Math.max(...lengths),
    maxComputeWorkgroupsPerDimension:
      affine ? Math.max(m, Math.ceil(n / 4)) :
      norm || attention ? m : Math.ceil(Math.max(m, n) / 32),
  };
  for (const [key, value] of Object.entries(required))
    if (!(limits[key] >= value)) throw fail("limits");
  return lengths;
}

// Validate before allocating.
export function checkPlan(layers, limits) {
  if (!Array.isArray(layers) || !layers.length || layers.length > 32)
    throw fail("shape");
  let rows,
    width,
    bytes = 0,
    tiles = 0,
    scores = 0,
    work = 0;
  const counts = layers.map(
    ({ shape, flags, eps, bias, attention, weights, packed, projections }, i) => {
      const gated = flags === 8192;
      if (gated && (shape?.[2] % 2 !== 0 || eps !== undefined || attention !== undefined || packed !== undefined))
        throw fail("shape");
      const softmax = flags === 4096;
      if (softmax && (i !== layers.length - 1 || eps !== undefined || packed !== undefined ||
          weights !== undefined || bias !== undefined || attention !== undefined || projections !== undefined))
        throw fail("shape");
      const norm = eps !== undefined;
      if (
        norm &&
        (typeof eps !== "number" ||
          !(eps >= 2 ** -126) ||
          !Number.isFinite(Math.fround(eps)) ||
          (!(flags & 1) && bias !== undefined))
      )
        throw fail("shape");
      if ((!softmax && packed !== layers[0].packed) ||
          (packed !== undefined && (packed !== true || (flags !== 0 && flags !== 2 && flags !== 1024) ||
            projections || (i && (shape?.[0] !== rows || shape?.[1] !== width)))))
        throw fail("shape");
      const lengths = checkShape(shape, limits, norm || softmax, attention, packed, softmax);
      const [m, k, n] = shape;
      if (
        (i && lengths[0] !== rows * width) ||
        (!i && attention?.[5] & 16) ||
        !Number.isInteger(flags) ||
        flags < 0 ||
        (!gated && flags > 4096) ||
        flags & 512
      )
        throw fail("shape");
      const skip = (flags & 504) >>> 3;
      const gelu = flags & 3072;
      if (gelu && (norm || attention || (flags << 9) & gelu))
        throw fail("shape");
      if (skip > i + 1 || (!skip && flags & 2052)) throw fail("shape");
      if (skip) {
        const [r, c] = layers[skip - 1].shape;
        if (r * c !== m * n) throw fail("shape");
      }
      rows = m;
      width = gated ? n / 2 : n;
      if (gated) lengths[3] = m * width + guard;
      if (attention) {
        if (
          flags & 1 ||
          (attention[5] & 18
            ? weights !== undefined || bias !== undefined
            : weights === undefined || bias === undefined)
        )
          throw fail("shape");
        scores += m * attention[3];
        work += m * attention[3] * (k + n);
        bytes += 32;
      } else if (!softmax) work += norm ? m * n : m * k * n;
      if (scores > 2 ** 24 || work > 2 ** 30) throw fail("limits");
      tiles += attention
        ? 0
        : norm || softmax
          ? m * Math.ceil(n / 64)
          : Math.ceil(m / 32) * Math.ceil(n / 32) * Math.ceil(k / 8);
      // Stage only the final result.
      bytes +=
        16 + 4 * ((i ? 0 : lengths[0]) + lengths[1] + lengths[2] + lengths[3]);
      if (i === layers.length - 1) bytes += 4 * lengths[3];
      if (tiles > 2 ** 17 || bytes > 64 * 1024 ** 2) throw fail("limits");
      return lengths;
    },
  );
  return { counts, bytes, output: rows * width, work };
}

// Called only after checkPlan. A 16-lane reduction consumes 64 features per step.
export function smallBatch({ shape: [m, k, n], flags, eps, attention }, limits) {
  return (
    eps === undefined &&
    attention === undefined &&
    ((flags & ~504) === 1 || flags === 3) &&
    m <= 4 &&
    k >= 512 &&
    k % 64 === 0 &&
    n >= 256 &&
    n % 4 === 0 &&
    n / 4 <= limits.maxComputeWorkgroupsPerDimension
  );
}

// Rows and activation change dispatch, not the physical matrix layout.
export function projectionLayout({ shape, flags, eps, attention, projections, packed }) {
  if (flags === 4096 || eps !== undefined || attention || projections) return;
  return [shape[1], shape[2], !!packed, flags & ~(2 | 1024)].join("/");
}

// Capacity sets the pitch, even for short prefixes.
export function checkCache({ slot, dims, start, capacity }, limits) {
  if (!Array.isArray(dims) || dims.length !== 5 ||
      ![slot, capacity, ...dims].every(x => Number.isSafeInteger(x) && x > 0) ||
      !Number.isSafeInteger(start) || start < 0 || start + dims[3] > capacity)
    throw fail("shape");
  const [b, h, kv, n, d] = dims;
  const rows = b * h * n;
  const scale = new Uint32Array(Float32Array.of(1 / Math.sqrt(d)).buffer)[0];
  const [output, reserved] = checkShape(
    [rows, d, d], limits, false, [b, h, kv, capacity, scale, 1],
  );
  return { rows, scale, output, reserved };
}

// Refresh execution hits on both sides. An upload donor stays tied to the last upload.
export class PlanPool {
  #entries = new Map();
  #gates = new WeakMap();
  #next = 0;
  // Gate keys select candidates. Reuse requires full plan equality.
  layerSlot(layers) {
    const gate = layers.find(layer => layer.flags === 8192)?.projections?.[0];
    if (!gate) return 0;
    if (!this.#gates.has(gate)) this.#gates.set(gate, --this.#next);
    return this.#gates.get(gate);
  }
  #bytes = 0;
  #last;
  #recent;
  use(slot) {
    const entry = this.#entries.get(slot);
    if (entry && slot !== this.#recent) {
      this.#entries.delete(slot);
      this.#entries.set(slot, entry);
      this.#recent = slot;
    }
    return entry?.plan;
  }
  get(slot) { return this.#entries.get(slot)?.plan; }
  source(slot) { return this.get(slot) ?? this.get(this.#last); }
  #drop(slot, keep) {
    const entry = this.#entries.get(slot);
    if (!entry) return;
    this.#entries.delete(slot);
    this.#bytes -= entry.bytes;
    entry.plan.dispose?.(keep);
  }
  clear() {
    for (const slot of this.#entries.keys()) this.#drop(slot);
  }
  put(slot, bytes, plan, keep) {
    if (!Number.isSafeInteger(bytes) || bytes < 0 || bytes > 2 ** 26) throw fail("limits");
    if (keep) this.#drop(this.#entries.has(slot) ? slot : this.#last, keep);
    this.#drop(slot);
    while (this.#entries.size >= 32 || this.#bytes + bytes > 2 ** 26)
      this.#drop(this.#entries.keys().next().value);
    this.#bytes += bytes;
    this.#recent = this.#last = slot;
    this.#entries.set(slot, { plan, bytes });
  }
}
