/** Compute XW + bias for small row-major inputs. */
export function project({ x, weights, bias, shape }) {
  if (!Array.isArray(shape) || shape.length !== 3) {
    throw new TypeError("Expected shape [rows, inputs, outputs]");
  }
  const [m, k, n] = shape;
  if (![m, k, n].every(d => Number.isSafeInteger(d) && d > 0)) {
    throw new RangeError("Dimensions must be positive safe integers");
  }
  if (m * k + k * n + n + m * n > 2 ** 24) {
    throw new RangeError("Input and output exceed 64 MiB combined");
  }
  for (const [name, data, size] of [
    ["x", x, m * k], ["weights", weights, k * n], ["bias", bias, n]
  ]) {
    if (!(data instanceof Float32Array)) throw new TypeError(name + " must be a Float32Array");
    if (data.length !== size) throw new RangeError(name + " must have " + size + " elements");
  }
  const out = new Float32Array(m * n);
  for (let i = 0; i < m; i++) {
    for (let j = 0; j < n; j++) {
      let sum = bias[j];
      for (let p = 0; p < k; p++) sum += x[i * k + p] * weights[p * n + j];
      out[i * n + j] = sum;
    }
  }
  return out;
}
