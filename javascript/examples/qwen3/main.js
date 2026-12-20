import { identify } from "./checkpoint.js";
import { loadDecoder } from "nuvec/lm";

const files = document.querySelector("#files");
const prompt = document.querySelector("#prompt");
const generate = document.querySelector("#generate");
const stop = document.querySelector("#stop");
const status = document.querySelector("#status");
const answer = document.querySelector("output");
let model;

function release() {
  model?.dispose();
  model = undefined;
}

files.onchange = () => {
  release();
  answer.textContent = status.textContent = "";
};

document.querySelector("form").onsubmit = async event => {
  event.preventDefault();
  if (generate.disabled) return;
  const controller = new AbortController();
  const { signal } = controller;
  files.disabled = generate.disabled = prompt.disabled = true;
  stop.disabled = false;
  stop.onclick = () => controller.abort();
  answer.textContent = "";
  try {
    status.textContent = "Loading local files…";
    const selected = Array.from(files.files);
    const weights = selected.find(f => f.name === "model.safetensors");
    const checkpoint = identify(weights);
    model ??= await loadDecoder({
      checkpoint,
      weights,
      tokenizer: selected.find(f => f.name === "tokenizer.json"),
      signal,
    });
    status.textContent = `${checkpoint.name} · Generating…`;
    const result = await model.generate(prompt.value, {
      signal,
      maxTokens: 32,
      onText(chunk) { answer.append(chunk); },
    });
    status.textContent = `Finished · ${checkpoint.name} · ${result.tokens.length} tokens`;
  } catch (error) {
    if (error.code !== "context") release();
    status.textContent = signal.aborted ? "Stopped" : error.message;
  } finally {
    files.disabled = generate.disabled = prompt.disabled = false;
    stop.disabled = true;
    stop.onclick = null;
  }
};
