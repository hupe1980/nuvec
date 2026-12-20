export const count = 1797;

export async function read(path, size, integrity) {
  try {
    if (!integrity) throw Error();
    const file = await fetch(new URL(path, import.meta.url), {
      integrity, redirect: "error", signal: AbortSignal.timeout(10000)
    });
    if (!file.ok) throw Error();
    const bytes = new Uint8Array(await file.arrayBuffer());
    if (bytes.length !== size) throw Error();
    return bytes;
  } catch {
    throw Error("assets");
  }
}

export async function loadTest(nv, integrity) {
  const data = await read("test.bin", count * 65, integrity);
  const rows = Array.from({ length: count }, (_, i) => {
    const start = i * 65;
    const pixels = Array.from(data.subarray(start, start + 64), v => v / 16);
    const label = data[start + 64];
    if (label > 9 || pixels.some(v => v > 1)) throw Error("assets");
    return { pixels, label };
  });
  return { rows, input: nv.array(rows.map(row => row.pixels)) };
}

export function paint(canvas, pixels) {
  const ctx = canvas.getContext("2d");
  pixels.forEach((v, i) => {
    ctx.fillStyle = `hsl(228 22% ${8 + 92 * v}%)`;
    ctx.fillRect(i % 8, Math.floor(i / 8), 1, 1);
  });
}

export function classes(scores, length) {
  if (scores.length !== length * 10 || !scores.every(Number.isFinite)) throw Error("assets");
  return Array.from({ length }, (_, i) => {
    const row = scores.subarray(i * 10, i * 10 + 10);
    return row.indexOf(Math.max(...row));
  });
}
