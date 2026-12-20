let planner;
function wasmBytes(encoded) {
  if (Uint8Array.fromHex) return Uint8Array.fromHex(encoded);
  const bytes = new Uint8Array(encoded.length / 2);
  const digit = (c) => (c <= 57 ? c - 48 : c - 87);
  for (let i = 0; i < bytes.length; i++)
    bytes[i] =
      (digit(encoded.charCodeAt(2 * i)) << 4) |
      digit(encoded.charCodeAt(2 * i + 1));
  return bytes;
}

export function planning() {
  return (planner ??= new WebAssembly.Instance(
    new WebAssembly.Module(wasmBytes("NUVEC_PLANNER_BYTES")),
  ).exports);
}
