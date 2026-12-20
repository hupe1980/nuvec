import { classes, count, loadTest, paint, read } from "./digits.js";

const panel = document.querySelector("#packed");
const status = panel.querySelector("[role=status]");
const buttons = panel.querySelectorAll(".cta button");
const mistakes = panel.querySelector("#mistakes");
const sample = panel.querySelector("#sample");
let data;
sample.onchange = () => {
  mistakes.hidden = true;
  status.textContent = "Select a device to run the new selection.";
};

async function load(nv) {
  if (nv.nn.QuantizedLinear.loadMany) {
    const [bytes, test] = await Promise.all([
      read("classifier.safetensors", 3864, panel.dataset.model),
      loadTest(nv, panel.dataset.test),
    ]);
    const layers = nv.nn.QuantizedLinear.loadMany(bytes, { bits: 4, groupSize: 64 });
    if (layers.size !== 2 || !layers.has("hidden") || !layers.has("digits")) throw Error("layers");
    const model = new nv.nn.Sequential(layers.get("hidden"), new nv.nn.ReLU(), layers.get("digits"));
    return { model, test };
  }
  async function layer(name, size) {
    const bytes = await read(name + ".safetensors", size, panel.dataset[name]);
    return new nv.nn.QuantizedLinear(bytes, { bits: 4, groupSize: 64 });
  }
  const [hidden, digits, test] = await Promise.all([
    layer("hidden", 3112), layer("digits", 736), loadTest(nv, panel.dataset.test),
  ]);
  return { model: new nv.nn.Sequential(hidden, new nv.nn.ReLU(), digits), test };
}

export async function scores(device, index = null) {
  const nv = await import("./runtime/lazy.js");
  data ??= await load(nv);
  const x = index === null ? data.test.input : nv.array([data.test.rows[index].pixels]);
  return data.model.forward(x).eval({ device, signal: AbortSignal.timeout(15000) });
}

async function run(device) {
  const backend = device === "gpu" ? "WebGPU" : "Wasm CPU";
  if (sample.disabled) return;
  const index = sample.value === "all" ? null : Number(sample.value);
  sample.disabled = true;
  for (const button of buttons) button.disabled = true;
  mistakes.hidden = true;
  const next = mistakes.querySelector("button");
  next.hidden = index !== null;
  next.onclick = null;
  status.textContent = "Testing on " + backend + "…";
  try {
    const predicted = classes(await scores(device, index), index === null ? count : 1);
    function display(i, guess) {
      const { pixels, label } = data.test.rows[i];
      paint(mistakes.querySelector("canvas"), pixels);
      mistakes.querySelector("span").textContent =
        `Image #${i + 1} · Actual ${label} · Predicted ${guess}`;
      mistakes.hidden = false;
    }
    if (index !== null) {
      display(index, predicted[0]);
      status.textContent = backend + (predicted[0] === data.test.rows[index].label ? " · Correct" : " · Incorrect");
      return;
    }
    const missed = data.test.rows.flatMap(({label}, i) => predicted[i] === label ? [] : [i]);
    const correct = count - missed.length;
    status.textContent = `${backend} · ${correct} of ${count} correct (${(100 * correct / count).toFixed(1)}%). ${missed.length} mistakes.`;
    if (!missed.length) return;
    let position = 0;
    function show() {
      const i = missed[position];
      display(i, predicted[i]);
      position = (position + 1) % missed.length;
    }
    next.onclick = show;
    show();
  } catch (error) {
    status.textContent = error?.message === "layers"
      ? "Expected hidden and digits layers. Check the exported model and retry."
      : error?.message === "assets"
      ? "Could not verify the model or test files. Retry the download."
      : device === "gpu" ? "WebGPU failed. Try Wasm CPU."
      : "Could not run on Wasm CPU. Reload and retry.";
  } finally {
    sample.disabled = false;
    for (const button of buttons) button.disabled = false;
  }
}

for (const button of buttons) {
  button.onclick = () => run(button.value);
  button.disabled = false;
}
