import { drawingPad } from "./ink.js";

const section = document.querySelector("#adapter");
const get = id => section.querySelector("#" + id);
const form = get("digits");
const { device, run } = form.elements;
const group = get("group");
const count = 1797;
const guess = get("guess");
let layers, benchmark, groups, position, revision = 0;

async function read(path, size, integrity) {
  try {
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

async function loadLayer(nv, name) {
  const bytes = await read(`${name}.safetensors`, 2768, form.dataset[name]);
  const weights = nv.loadSafetensors(bytes);
  return new nv.nn.Linear(weights.get("weight"), weights.get("bias"));
}

async function loadTest(nv) {
  const data = await read("test.bin", count * 65, form.dataset.test);
  const rows = Array.from({ length: count }, (_, i) => {
    const start = i * 65;
    const pixels = Array.from(data.subarray(start, start + 64), v => v / 16);
    const label = data[start + 64];
    if (label > 9 || pixels.some(v => v > 1)) throw Error("assets");
    return { pixels, label };
  });
  return { rows, input: nv.array(rows.map(row => row.pixels)) };
}

async function predict(layer, scope, input, length) {
  const scores = await layer.forward(input).eval({ device: scope });
  if (scores.length !== length * 10 || !scores.every(Number.isFinite)) throw Error("assets");
  return Array.from({ length }, (_, i) => {
    const row = scores.subarray(i * 10, i * 10 + 10);
    return row.indexOf(Math.max(...row));
  });
}

function show(index) {
  const examples = groups[group.selectedIndex];
  position = index % examples.length;
  const { pixels, label, before, after, id } = examples[position];
  render(pixels, before, after, `Actual ${label}`, `${position + 1} of ${examples.length} · Test image #${id}`);
}

function render(pixels, before, after, label, caption) {
  const ctx = get("sample").getContext("2d");
  pixels.forEach((v, i) => {
    ctx.fillStyle = `hsl(228 22% ${8 + 92 * v}%)`;
    ctx.fillRect(i % 8, Math.floor(i / 8), 1, 1);
  });
  get("label").textContent = label;
  get("before").textContent = before;
  get("after").textContent = after;
  get("position").textContent = caption;
}

function compare(before, after) {
  const names = ["Fixed mistakes", "New mistakes", "Both missed", "Both correct"];
  groups = names.map(() => []);
  benchmark.rows.forEach(({ pixels, label }, i) => {
    const a = before[i], b = after[i];
    const bucket = a === label ? (b === label ? 3 : 1) : (b === label ? 0 : 2);
    groups[bucket].push({ id: i + 1, pixels, label, before: a, after: b });
  });
  group.replaceChildren(...names.map((name, i) => {
    const option = new Option(`${name} (${groups[i].length})`, name);
    option.disabled = !groups[i].length;
    return option;
  }));
  group.selectedIndex = groups.findIndex(rows => rows.length);
  show(0);
  get("gallery").hidden = false;
  const accuracy = i => ((groups[3].length + groups[i].length) * 100 / count).toFixed(1);
  get("status").textContent = `${device.selectedOptions[0].text} · Before ${accuracy(1)}% correct · After LoRA ${accuracy(0)}%`;
}

group.onchange = () => show(0);
get("next").onclick = () => show(position + 1);
function reset(message) {
  revision++;
  get("comparison").hidden = true;
  get("reference").hidden = false;
  get("gallery").hidden = true;
  get("sample").getContext("2d").clearRect(0, 0, 8, 8);
  get("status").textContent = message;
}

const pixels = drawingPad(get("pad"), get("clear"), () => {
  const message = "Draw one digit and choose Read my digit.";
  if (get("status").textContent !== message) reset(message);
});
device.onchange = () => reset("Run again on the selected device.");
guess.onclick = () => {
  const input = pixels();
  if (input) evaluate(input);
  else reset("Draw a larger digit first.");
};
form.onsubmit = event => {
  event.preventDefault();
  evaluate();
};

async function evaluate(sketch) {
  reset(sketch ? "Reading your digit…" : "Testing both models…");
  const current = revision;
  device.disabled = run.disabled = guess.disabled = true;
  try {
    const nv = await import("./runtime/lazy.js");
    layers ??= await Promise.all(["base", "adapted"].map(name => loadLayer(nv, name)));
    if (!sketch) benchmark ??= await loadTest(nv);
    const input = sketch ? nv.array([sketch]) : benchmark.input;
    const infer = (layer, scope) => predict(layer, scope, input, sketch ? 1 : count);
    await nv.withDevice(device.value, async scope => {
      const before = await infer(layers[0], scope);
      const after = await infer(layers[1], scope);
      if (current !== revision) return;
      if (sketch) {
        render(sketch, before[0], after[0], "Model input", "Your drawing · Excluded from test accuracy");
        get("status").textContent = `${device.selectedOptions[0].text} · Before ${before[0]} · After LoRA ${after[0]}`;
      } else compare(before, after);
      get("reference").hidden = true;
      get("comparison").hidden = false;
    }, { signal: AbortSignal.timeout(10000) });
  } catch (error) {
    if (current !== revision) return;
    if (error?.message === "assets") {
      reset("Could not verify the test files. Reload and retry.");
    } else if (device.value !== "gpu") {
      reset("Could not run locally. Reload and retry.");
    } else {
      const reason = error?.code === "unavailable" ? "WebGPU is unavailable in this browser."
        : error?.code === "adapter" ? "No compatible WebGPU adapter is available."
        : "WebGPU failed.";
      reset(reason + " Select Wasm CPU and retry.");
    }
  } finally {
    device.disabled = run.disabled = guess.disabled = false;
  }
}
run.disabled = guess.disabled = false;
