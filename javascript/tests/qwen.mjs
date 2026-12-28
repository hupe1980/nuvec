import { checkpoints } from "./checkpoint.js";
import { deleteModel, listModels, loadDecoder } from "./package/lm.js";

async function rejects(fn, code) {
  try { await fn(); } catch (e) {
    if (e.code === code) return e;
    throw e;
  }
  throw Error("expected " + code);
}

// Load the package's worker with `patch` run first in its scope.
async function patched(patch, run) {
  const Original = globalThis.Worker;
  globalThis.Worker = class extends Original {
    constructor(url, options) {
      const source = `import ${JSON.stringify(String(url))};\n${patch}`;
      super(URL.createObjectURL(new Blob([source], { type: "text/javascript" })), options);
    }
  };
  try { return await run(); } finally { globalThis.Worker = Original; }
}

// Without shader-f16 the same kernels store float32 and give the same tokens.
const withoutHalf = `
  const { get } = Object.getOwnPropertyDescriptor(GPUAdapter.prototype, "features");
  Object.defineProperty(GPUAdapter.prototype, "features", { get() {
    return new Set([...get.call(this)].filter(name => name !== "shader-f16"));
  } });`;
// The second request finds no memory for its cache.
const withoutMemory = `
  const { pushErrorScope, popErrorScope } = GPUDevice.prototype;
  let requests = 0;
  GPUDevice.prototype.pushErrorScope = function (filter) {
    requests += filter === "out-of-memory";
    pushErrorScope.call(this, filter);
  };
  GPUDevice.prototype.popErrorScope = async function () {
    const error = await popErrorScope.call(this);
    return requests === 2 ? new GPUOutOfMemoryError("test") : error;
  };`;

export async function trial() {
  const blob = async path => (await fetch(path)).blob();
  const weights = await blob("model.safetensors");
  const tokenizer = await blob("tokenizer.json");
  const checkpoint = checkpoints.find(known => known.bytes === weights.size);
  const expected = (await (await fetch("qwen.json")).json())[checkpoint.id];
  const files = { weights, tokenizer, checkpoint };
  const wrong = checkpoints.find(other => other !== checkpoint);
  await rejects(() => loadDecoder({ ...files, checkpoint: wrong }), "checkpoint");
  await rejects(() => loadDecoder({ checkpoint, weights: weights.slice(1), tokenizer }), "checkpoint");
  for (const length of [13n, 1n << 60n]) {
    const bad = new Blob([BigUint64Array.of(length), new Uint8Array(64)]);
    await rejects(() => loadDecoder({ ...files, weights: bad }), "checkpoint");
  }
  const corrupt = async file => {
    const byte = new Uint8Array(await file.slice(-1).arrayBuffer());
    byte[0] ^= 1;
    return new Blob([file.slice(0, -1), byte]);
  };
  const altered = await corrupt(tokenizer);
  await rejects(() => loadDecoder({ checkpoint, weights, tokenizer: altered }), "checkpoint");
  for (const eos of [-1, 0.5, 151936, 2 ** 32]) {
    await rejects(() => loadDecoder({ ...files, checkpoint: { ...checkpoint, eos } }), "checkpoint");
  }
  const controller = new AbortController();
  const opening = loadDecoder({ ...files, signal: controller.signal });
  controller.abort();
  await rejects(() => opening, "cancelled");
  // Make the known first prediction the stop token for this run.
  const early = await loadDecoder({ ...files, checkpoint: { ...checkpoint, eos: 12095 } });
  try {
    const done = await early.generate("The capital of France is", {
      maxTokens: 1, onText() { throw Error("EOS leaked into stream"); },
    });
    if (done.finishReason !== "eos" || done.promptTokens !== 5 || done.text || done.tokens.length)
      throw Error("immediate EOS");
  } finally { early.dispose(); }
  const starved = await patched(withoutMemory, () => loadDecoder(files));
  try {
    const answer = () => starved.generate("Hello", { maxTokens: 1 });
    await answer();
    await rejects(answer, "memory");
    if ((await answer()).tokens[0] !== expected.Hello[0]) throw Error("memory");
  } finally { starved.dispose(); }
  const wide = await patched(withoutHalf, () => loadDecoder(files));
  const full = [];
  try { await references(wide, expected, full); } finally { wide.dispose(); }
  const begin = performance.now();
  const model = await loadDecoder(files);
  const load = performance.now() - begin;
  const samples = [];
  try {
    for (const [count, maxTokens] of [[4066, 32], [4097, 1], [2, 4096]]) {
      const error = await rejects(() => model.generate("1".repeat(count), { maxTokens }), "context");
      if (error.promptTokens !== count || error.maxPromptTokens !== count - 1 ||
          error.maxTokens !== maxTokens) throw Error("wrong prompt budget");
    }
    const expanded = await rejects(() => model.generate("\u0344".repeat(3200)), "context");
    if (expanded.promptTokens <= 6400 || expanded.maxPromptTokens !== 4081)
      throw Error("NFC expansion lost the prompt budget");
    const bytes = await rejects(() => model.generate("a".repeat(32769)), "context");
    if ("promptTokens" in bytes) throw Error("byte limit cannot predict token count");
    await rejects(() => model.generate("a", { maxTokens: 0 }), "context");
    await rejects(() => model.generate("🙂".repeat(8193)), "context");
    await rejects(() => model.generate("The capital of France is", { maxTokens: 4093 }), "context");
    await rejects(() => model.generate("a", { maxTokens: 4097 }), "context");
    for (const [prompt, ids] of Object.entries(expected)) {
      if (/^\d+$/.test(prompt)) continue;
      const t = performance.now();
      const pending = model.generate(prompt);
      await rejects(() => model.generate("x"), "busy");
      const { text, tokens } = await pending;
      samples.push(performance.now()-t);
      if (String(tokens) !== String(ids) || !text.length) throw Error("token mismatch");
    }
    const check = await model.generate("The capital of France is", { maxTokens: 1 });
    if (check.finishReason !== "length" || check.promptTokens !== 5 ||
        check.text !== " Paris" || String(check.tokens) !== "12095") throw Error("decode");
    const lengths = [];
    await references(model, expected, lengths);
    await rejects(() => model.generate("1".repeat(4096), { maxTokens: 2 }), "context");
    // Reuse the model after the largest cache and a rejected request.
    const repeat = await model.generate("Hello");
    if (String(repeat.tokens) !== String(expected.Hello)) throw Error("history leaked");
    const composed = await model.generate("café", { maxTokens: 3 });
    const decomposed = await model.generate("cafe\u0301", { maxTokens: 3 });
    if (String(composed.tokens) !== String(decomposed.tokens)) throw Error("NFC");
    for (let cycle = 0; cycle < 20; cycle++) {
      const controller = new AbortController();
      controller.signal.addEventListener("abort", event => event.stopImmediatePropagation());
      let received = 0;
      const pending = model.generate(cycle === 0 ? "1".repeat(480) : "Hello", {
        signal: controller.signal,
        onText() { received++; controller.abort(); },
      });
      if (cycle % 2 === 0) controller.abort();
      await rejects(() => pending, "cancelled");
      const retry = await model.generate("The capital of France is", { maxTokens: 1 });
      if (received !== cycle % 2 || String(retry.tokens) !== "12095")
        throw Error("cancelled generation leaked into retry");
    }
    const rejected = await loadDecoder(files);
    try {
      const stop = new Error("stop");
      const call = rejected.generate("Hello", { onText() { throw stop; } });
      await call.then(() => { throw Error("ignored callback exception"); },
        error => { if (error !== stop) throw error; });
      await rejects(() => rejected.generate("Hello"), "disposed");
    } finally { rejected.dispose(); }
    const damaged = await corrupt(weights);
    await rejects(() => loadDecoder({ checkpoint, weights: damaged, tokenizer }), "checkpoint");
    const intact = await model.generate("Hello", { maxTokens: 1 });
    if (intact.tokens[0] !== expected.Hello[0]) throw Error("failed open affected live model");
    return { load, samples, lengths, full, resident: model.residentBytes, stored: await storage(checkpoint, weights, expected) };
  } finally { model.dispose(); }
}

// Greedy tokens of the Rust runtime at each prompt length.
async function references(model, expected, times) {
  for (const [length, ids] of Object.entries(expected)) {
    if (!/^\d+$/.test(length)) continue;
    const n = Number(length);
    const prompt = "314159265358979".repeat(300).slice(0, n - 5) + " The capital of France is";
    const t = performance.now();
    let first, streamed = "";
    const result = await model.generate(prompt, {
      maxTokens: ids.length,
      onText(chunk) {
        if (!chunk) throw Error("empty chunk");
        first ??= performance.now() - t;
        streamed += chunk;
      },
    });
    if (result.promptTokens !== n || result.finishReason !== "length" ||
        String(result.tokens) !== String(ids) || streamed !== result.text)
      throw Error("prefix mismatch at " + n + " tokens: " + result.tokens);
    times.push([n, first, performance.now() - t]);
  }
}

// Files given by URL are downloaded once, survive damage and can be deleted.
async function storage(checkpoint, original, expected) {
  const { chunksSHA256 } = checkpoint;
  const files = { checkpoint, weights: "model.safetensors", tokenizer: new URL("tokenizer.json", location.href) };
  const size = original.size + (await (await fetch("tokenizer.json")).blob()).size;
  const request = globalThis.fetch;
  let requests = 0, progress;
  globalThis.fetch = (...args) => { requests++; return request(...args); };
  const onProgress = p => { progress = p; };
  async function works(count) {
    requests = 0;
    const start = performance.now();
    const model = await loadDecoder({ ...files, onProgress });
    const elapsed = performance.now() - start;
    try {
      const { tokens } = await model.generate("Hello", { maxTokens: 1 });
      if (tokens[0] !== expected.Hello[0]) throw Error("stored model");
    } finally { model.dispose(); }
    if (requests !== count) throw Error(`${requests} requests instead of ${count}`);
    return elapsed;
  }
  const kept = async () => (await listModels()).find(m => m.chunksSHA256 === chunksSHA256)?.bytes;
  try {
    await deleteModel(chunksSHA256);
    await rejects(() => loadDecoder({ ...files, weights: "missing" }), "download");
    await rejects(() => loadDecoder({ ...files, weights: "" }), "checkpoint");
    const controller = new AbortController();
    await rejects(() => loadDecoder({ ...files, signal: controller.signal, onProgress: () => controller.abort() }), "cancelled");
    await deleteModel(chunksSHA256);
    const first = await works(2);
    if (progress.loaded !== original.size || progress.total !== original.size) throw Error("progress");
    if (await kept() !== size) throw Error("listing");
    const second = await works(0);
    const root = await (await navigator.storage.getDirectory()).getDirectoryHandle("nuvec");
    const handle = await (await root.getDirectoryHandle(chunksSHA256)).getFileHandle("model.safetensors");
    const writer = await handle.createWritable({ keepExistingData: true });
    await writer.write({ type: "write", position: original.size - 1, data: new Uint8Array(1).fill(
      new Uint8Array(await original.slice(-1).arrayBuffer())[0] ^ 1) });
    await writer.close();
    await rejects(() => loadDecoder(files), "checkpoint");
    if (await kept() !== undefined) throw Error("damaged model kept");
    await works(2);
    await deleteModel(chunksSHA256);
    await deleteModel(chunksSHA256);
    if (await kept() !== undefined) throw Error("deletion");
    return { first, second };
  } finally { globalThis.fetch = request; }
}
