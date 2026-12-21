import { checkpoints, identify } from "./checkpoint.js";
import { loadDecoder } from "./package/lm.js";

async function rejects(fn, code) {
  try { await fn(); } catch (e) {
    if (e.code === code) return;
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
  const begin = performance.now();
  const model = await loadDecoder(files);
  const load = performance.now() - begin;
  const samples = [];
  try {
    await rejects(() => model.generate("1".repeat(513)), "context");
    await rejects(() => model.generate("🙂".repeat(1025)), "context");
    await rejects(() => model.generate("The capital of France is", { maxTokens: 509 }), "context");
    await rejects(() => model.generate("a", { maxTokens: 513 }), "context");
    for (const [prompt, ids] of Object.entries(expected)) {
      if (/^\d+$/.test(prompt)) continue;
      const t = performance.now();
      const pending = model.generate(prompt);
      await rejects(() => model.generate("x"), "busy");
      const { text, tokens } = await pending;
      console.log(prompt, text, String(tokens));
      if (String(tokens) !== String(ids) || !text.length) throw Error("token mismatch");
      samples.push(performance.now()-t);
    }
    const check = await model.generate("The capital of France is", { maxTokens: 1 });
    if (check.text !== " Paris" || String(check.tokens) !== "12095") throw Error("decode");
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
      if (String(result.tokens) !== String(ids) || streamed !== result.text)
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
    return { load, samples, lengths, resident: model.residentBytes };
  } finally { model.dispose(); }
}
