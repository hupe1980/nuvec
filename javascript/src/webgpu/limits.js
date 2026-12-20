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
// threatspec: verifies 272-webgpu-session/SR-001
export function checkShape(shape, limits, norm = false, attention, affine = false) {
  if (!Array.isArray(shape) || shape.length !== 3) throw fail("shape");
  const [m, k, n] = shape;
  let input = m * k;
  let weights = norm ? n : k * n,
    bias = n;
  if (affine) {
    if (k % 64 || norm || attention !== undefined) throw fail("shape");
    weights = (k / 64) * n * 10;
  }
  if (attention !== undefined) {
    if (
      norm ||
      !Array.isArray(attention) ||
      attention.length !== 6 ||
      ![...attention].every(
        (v) => Number.isInteger(v) && v >= 0 && v <= 0xffffffff,
      )
    )
      throw fail("shape");
    const [batch, h, kv, keys, bits, mode] = attention;
    const packed = mode & 16;
    if (packed) input *= 3;
    const shared = mode & 18;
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
      (shared ? h !== kv || m !== batch * h * keys || k !== n : mode & 4)
    )
      throw fail("shape");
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

// Validate the whole chain before snapshotting weights or allocating GPU buffers.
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
    ({ shape, flags, eps, bias, attention, weights, packed, qkv }, i) => {
      const norm = eps !== undefined;
      if (
        norm &&
        (typeof eps !== "number" ||
          !(eps >= 2 ** -126) ||
          !Number.isFinite(Math.fround(eps)) ||
          (!(flags & 1) && bias !== undefined))
      )
        throw fail("shape");
      if (packed !== layers[0].packed ||
          (packed !== undefined && (packed !== true || (flags !== 0 && flags !== 2 && flags !== 1024) ||
            qkv || (i && (shape?.[0] !== rows || shape?.[1] !== width)))))
        throw fail("shape");
      const lengths = checkShape(shape, limits, norm, attention, packed);
      const [m, k, n] = shape;
      if (
        (i && lengths[0] !== rows * width) ||
        (!i && attention?.[5] & 16) ||
        !Number.isInteger(flags) ||
        flags < 0 ||
        flags > 4095 ||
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
      width = n;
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
      } else if (!norm) work += m * k * n;
      if (scores > 2 ** 24 || work > 2 ** 30) throw fail("limits");
      tiles += attention
        ? 0
        : norm
          ? m * Math.ceil(n / 64)
          : Math.ceil(m / 32) * Math.ceil(n / 32) * Math.ceil(k / 8);
      // Each intermediate is also the next input. Stage only the final result.
      bytes +=
        16 + 4 * ((i ? 0 : lengths[0]) + lengths[1] + lengths[2] + lengths[3]);
      if (i === layers.length - 1) bytes += 4 * lengths[3];
      if (tiles > 2 ** 17 || bytes > 64 * 1024 ** 2) throw fail("limits");
      return lengths;
    },
  );
  return { counts, bytes, output: rows * width };
}

// Called only after checkPlan. A 16-lane reduction consumes 64 features per step.
export function smallBatch({ shape: [m, k, n], flags, eps, attention }, limits) {
  return (
    eps === undefined &&
    attention === undefined &&
    (flags === 1 || flags === 3) &&
    m <= 4 &&
    k >= 512 &&
    k % 64 === 0 &&
    n >= 256 &&
    n % 4 === 0 &&
    n / 4 <= limits.maxComputeWorkgroupsPerDimension
  );
}

// Rows and activation change dispatch, not the physical matrix layout.
export function projectionLayout({ shape, flags, eps, attention, qkv, packed }) {
  if (eps !== undefined || attention || qkv || (flags & 508)) return;
  return [shape[1], shape[2], !!packed, flags & 1].join("/");
}
