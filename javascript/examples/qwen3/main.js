import { selectCheckpoint } from "./checkpoint.js";
import { loadDecoder } from "nuvec/lm";

const files = document.querySelector("#files");
const prompt = document.querySelector("#prompt");
const generate = document.querySelector("#generate");
const stop = document.querySelector("#stop");
const unload = document.querySelector("#unload");
const status = document.querySelector("#status");
const answer = document.querySelector("output");
const counter = document.querySelector("#bytes");
let model, selected;

// Leave adapter selection to the worker. A capability check cannot guarantee a device.
if (!globalThis.isSecureContext || !navigator.gpu) {
  files.disabled = generate.disabled = true;
  document.querySelector("#file-help").hidden = true;
  files.closest("form").before(status);
  status.textContent = globalThis.isSecureContext
    ? "WebGPU is unavailable. Use a browser with hardware WebGPU enabled."
    : "WebGPU requires a secure page. Use HTTPS or localhost.";
}

function release() {
  model?.dispose();
  model = undefined;
  unload.disabled = true;
}

unload.onclick = () => {
  release();
  status.textContent = "Model unloaded. Complete will load the selected files again.";
  generate.focus();
};

files.onchange = () => {
  release();
  answer.textContent = status.textContent = "";
  selected = undefined;
  files.setCustomValidity("");
  if (!files.files.length) {
    status.textContent = "Choose both files to start.";
    return;
  }
  try {
    selected = selectCheckpoint(files.files);
    status.textContent = `${selected.checkpoint.name} selected`;
  } catch (error) {
    files.setCustomValidity(error.message);
    status.textContent = error.message;
  }
};

const encoder = new TextEncoder();
function measurePrompt() {
  const bytes = encoder.encode(prompt.value).length;
  const over = bytes > 4096;
  counter.textContent = `${bytes} / 4096 UTF-8 bytes${over ? " · shorten prompt" : ""}`;
  counter.classList.toggle("over", over);
  prompt.setAttribute("aria-invalid", String(over));
  prompt.setCustomValidity(over ? `Prompt uses ${bytes} UTF-8 bytes. Shorten it to 4096 bytes or fewer.` : "");
}
prompt.oninput = measurePrompt;
measurePrompt();

document.querySelector("form").onsubmit = async event => {
  event.preventDefault();
  if (generate.disabled || !selected) return;
  const name = selected.checkpoint.name;
  const controller = new AbortController();
  const { signal } = controller;
  files.disabled = generate.disabled = prompt.disabled = unload.disabled = true;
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
      status.textContent = "Loading local files…";
      model = await loadDecoder({ ...selected, signal });
    }
    status.textContent = `${name} · Processing prompt…`;
    const start = performance.now();
    let first;
    const result = await model.generate(prompt.value, {
      signal,
      maxTokens: 32,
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
    if (error.code === "cancelled") status.textContent = "Stopped";
    else if (error.code === "context" && error.promptTokens !== undefined) {
      const excess = error.promptTokens - error.maxPromptTokens;
      status.textContent = `Remove at least ${excess} token${excess === 1 ? "" : "s"} and retry. Prompt length: ${error.promptTokens} tokens. Limit: ${error.maxPromptTokens}.`;
    }
    else status.textContent = error.message;
  } finally {
    files.disabled = generate.disabled = prompt.disabled = false;
    stop.disabled = true;
    stop.onclick = null;
    unload.disabled = !model;
    if (document.activeElement === document.body || document.activeElement === stop) prompt.focus();
  }
};
