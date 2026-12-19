// Transport only. Rust builds the lazy graph and differentiates it.
export function execute(
  runtime,
  { affine, steps, inputs, total, length, output, gradient, sizes },
) {
  const base = runtime.reserve(total);
  if (!base) throw new RangeError("Unable to allocate Wasm inputs");
  const values = new Float32Array(runtime.memory.buffer, base, total);
  for (const [offset, data] of inputs) values.set(data, offset);
  for (const args of steps ?? [])
    if (
      !(args[0] === 16
        ? runtime.push_attention(...args.slice(1))
        : args[0] === 17
          ? runtime.push_layout(...args.slice(1))
          : runtime.push(...args))
    )
      throw new Error("Invalid Nuvec operation");
  const count = sizes ? sizes.reduce((n, size) => n + size, length) : length;
  const ptr = affine ? runtime.affine() : runtime.run(gradient ?? 0, count, output);
  if (!ptr) throw new Error("Nuvec could not evaluate the requested graph");
  const out = new Float32Array(runtime.memory.buffer, ptr, count);
  const result = [out.slice(0, length)];
  if (sizes) {
    let offset = length;
    for (const size of sizes) {
      result.push(out.slice(offset, offset + size));
      offset += size;
    }
  }
  return result;
}
