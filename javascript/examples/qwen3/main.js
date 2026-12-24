import { checkpoints } from "./checkpoint.js";
import { deleteModel, listModels, loadDecoder } from "nuvec/lm";

const [picker, prompt, generate, stop, remove, status] =
  ["model", "prompt", "generate", "stop", "remove", "status"].map(id => document.getElementById(id));
const answer = document.querySelector("output");
const megabytes = bytes => Math.round(bytes / 1e6);
let model;

for (const { id, name } of checkpoints) picker.add(new Option(name, id));
const selected = () => checkpoints.find(checkpoint => checkpoint.id === picker.value);

function release() {
  model?.dispose();
  model = undefined;
}

// Whether the next completion starts with a download.
async function describe() {
  const { name, bytes, chunksSHA256 } = selected();
  const kept = (await listModels()).some(entry => entry.chunksSHA256 === chunksSHA256 && entry.bytes >= bytes);
  remove.disabled = !kept;
  status.textContent = kept ? `${name} is stored in this browser.`
    : `Complete downloads ${name} once (${megabytes(bytes)} MB).`;
}

// Leave adapter selection to the worker. A capability check cannot guarantee a device.
if (globalThis.isSecureContext && navigator.gpu) {
  await describe().catch(error => { status.textContent = error.message; });
} else {
  picker.disabled = generate.disabled = true;
  status.textContent = globalThis.isSecureContext
    ? "WebGPU is unavailable. Use a browser with hardware WebGPU enabled."
    : "WebGPU requires a secure page. Use HTTPS or localhost.";
}

picker.onchange = () => {
  release();
  answer.textContent = "";
  return describe();
};

remove.onclick = async () => {
  release();
  await deleteModel(selected().chunksSHA256);
  await describe();
  generate.focus();
};

document.querySelector("form").onsubmit = async event => {
  event.preventDefault();
  if (generate.disabled) return;
  const checkpoint = selected(), { name, weights, tokenizer } = checkpoint;
  const controller = new AbortController();
  const { signal } = controller;
  picker.disabled = generate.disabled = prompt.disabled = remove.disabled = true;
  stop.disabled = false;
  stop.focus();
  stop.onclick = () => {
    stop.disabled = true;
    status.textContent = "Stopping…";
    controller.abort();
  };
  answer.textContent = "";
  try {
    if (!model) {
      status.textContent = `Loading ${name}…`;
      model = await loadDecoder({
        checkpoint, weights, tokenizer, signal,
        onProgress({ loaded, total }) {
          status.textContent = loaded === total ? `Verifying ${name}…`
            : `Downloading ${name}: ${megabytes(loaded)} of ${megabytes(total ?? checkpoint.bytes)} MB`;
        },
      });
    }
    status.textContent = `${name} · Processing prompt…`;
    const start = performance.now();
    let first;
    const result = await model.generate(prompt.value, {
      signal,
      maxTokens: 256,
      onText(chunk) {
        if (first === undefined) {
          first = Math.round(performance.now() - start);
          status.textContent = `${name} · Generating…`;
        }
        answer.append(chunk);
      },
    });
    const elapsed = Math.round(performance.now() - start);
    const count = result.tokens.length;
    const timing = first === undefined ? "No text" : `First text in ${first} ms`;
    const reason = result.finishReason === "length" ? "Output limit reached" : "End of sequence";
    status.textContent = `Finished · ${name} · ${reason} · ${result.promptTokens} input tokens · ${count} output tokens · ${timing} · ${elapsed} ms total`;
  } catch (error) {
    if (!["context", "cancelled"].includes(error.code)) release();
    status.textContent = error.code === "cancelled" ? "Stopped" : error.message;
  } finally {
    picker.disabled = generate.disabled = prompt.disabled = false;
    stop.disabled = true;
    stop.onclick = null;
    remove.disabled = !model;
    if (document.activeElement === document.body || document.activeElement === stop) prompt.focus();
  }
};
