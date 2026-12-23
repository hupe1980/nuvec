import { checkpoints, identify } from "./checkpoint.js";
import { loadDecoder } from "./package/lm.js";

async function rejects(fn, code) {
  try { await fn(); } catch (e) {
    if (e.code === code) return e;
    throw e;
  }
  throw Error("expected " + code);
}

export async function trial() {
  const blob = async path => (await fetch(path)).blob();
  const weights = await blob("model.safetensors");
  const tokenizer = await blob("tokenizer.json");
  const checkpoint = identify(weights);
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
  const begin = performance.now();
  const model = await loadDecoder(files);
  const load = performance.now() - begin;
  const samples = [];
  try {
    for (const [count, maxTokens] of [[482, 32], [513, 1], [2, 512]]) {
      const error = await rejects(() => model.generate("1".repeat(count), { maxTokens }), "context");
      if (error.promptTokens !== count || error.maxPromptTokens !== count - 1 ||
          error.maxTokens !== maxTokens) throw Error("wrong prompt budget");
    }
    const expanded = await rejects(() => model.generate("\u0344".repeat(400)), "context");
    if (expanded.promptTokens <= 800 || expanded.maxPromptTokens !== 497)
      throw Error("NFC expansion lost the prompt budget");
    const bytes = await rejects(() => model.generate("a".repeat(4097)), "context");
    if ("promptTokens" in bytes) throw Error("byte limit cannot predict token count");
    await rejects(() => model.generate("a", { maxTokens: 0 }), "context");
    await rejects(() => model.generate("🙂".repeat(1025)), "context");
    await rejects(() => model.generate("The capital of France is", { maxTokens: 509 }), "context");
    await rejects(() => model.generate("a", { maxTokens: 513 }), "context");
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
    for (const [length, ids] of Object.entries(expected)) {
      if (!/^\d+$/.test(length)) continue;
      const n = Number(length);
      const prompt = "314159265358979".repeat(35).slice(0, n - 5) + " The capital of France is";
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
      lengths.push([n, first, performance.now() - t]);
    }
    await rejects(() => model.generate("1".repeat(512), { maxTokens: 2 }), "context");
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
    return { load, samples, lengths, resident: model.residentBytes };
  } finally { model.dispose(); }
}
