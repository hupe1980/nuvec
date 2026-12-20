import { classes, count, loadTest, paint, read } from "./digits.js";
import { drawingPad } from "./ink.js";

const section = document.querySelector("#adapter");
const get = id => section.querySelector("#" + id);
const form = get("digits");
const { device, run } = form.elements;
const group = get("group");
const guess = get("guess");
let layers, benchmark, groups, position, revision = 0;

async function loadLayer(nv, name) {
  const bytes = await read(`${name}.safetensors`, 2768, form.dataset[name]);
  const weights = nv.loadSafetensors(bytes);
  return new nv.nn.Linear(weights.get("weight"), weights.get("bias"));
}

async function predict(layer, scope, input, length) {
  const scores = await layer.forward(input).eval({ device: scope });
  return classes(scores, length);
}

function show(index) {
  const examples = groups[group.selectedIndex];
  position = index % examples.length;
  const { pixels, label, before, after, id } = examples[position];
  render(pixels, before, after, `Actual ${label}`, `${position + 1} of ${examples.length} · Test image #${id}`);
}

function render(pixels, before, after, label, caption) {
  paint(get("sample"), pixels);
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
    if (!sketch) benchmark ??= await loadTest(nv, form.dataset.test);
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
