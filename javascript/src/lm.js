const messages = {
  checkpoint: "Choose the weights and tokenizer matching the expected checkpoint.",
  context: "Use a nonempty prompt of at most 4096 UTF-8 bytes and a positive integer maxTokens. Keep promptTokens + maxTokens - 1 at or below 512.",
  busy: "Await the pending generation before starting another.",
  disposed: "Load the model again before generating.",
  cancelled: "Request cancelled. Load the model again to retry.",
  timeout: "The worker timed out. Check GPU availability and reload the model.",
  adapter: "Enable hardware WebGPU in a supported browser.",
  unavailable: "Use a secure browser context with WebGPU enabled.",
  limits: "This WebGPU adapter cannot hold the packed embedding table.",
};
const failure = code => Object.assign(Error(messages[code] ??
  "Check the installed worker and Wasm assets and reload the model."), { code });

export async function loadDecoder({ weights, tokenizer, checkpoint, signal }) {
  const { eos, headerSHA256, tokenizerSHA256, chunksSHA256 } = checkpoint ?? {};
  if (!(weights instanceof Blob) || !weights.size || !(tokenizer instanceof Blob) || !tokenizer.size ||
      !Number.isInteger(eos) || eos < 0 || ![headerSHA256, tokenizerSHA256, chunksSHA256]
        .every(hash => typeof hash === "string" && /^[a-f0-9]{64}$/.test(hash))) throw failure("checkpoint");
  if (signal !== undefined && !(signal instanceof AbortSignal)) throw TypeError("Expected an AbortSignal.");
  if (signal?.aborted) throw failure("cancelled");
  if (!globalThis.isSecureContext || !globalThis.navigator?.gpu) throw failure("unavailable");
  const worker = new Worker(new URL("./lm-worker.js", import.meta.url), { type: "module" });
  let pending, onChunk, disposed = false;
  function dispose(code = "disposed") {
    disposed = true;
    worker.terminate();
    pending?.(false, failure(code));
  }
  worker.onerror = worker.onmessageerror = () => dispose("runtime");
  worker.onmessage = ({ data }) => {
    if (disposed || !pending) return;
    if (data.chunk !== undefined) {
      try { onChunk(data.chunk); }
      catch (error) {
        pending?.(false, error);
        dispose();
      }
      return;
    }
    if (data.error && data.error !== "context") dispose(data.error);
    else if (data.error) pending(false, failure(data.error));
    else pending(true, data.result);
  };
  function call(data, signal, onText) {
    if (disposed) throw failure("disposed");
    if (pending) throw failure("busy");
    if (signal !== undefined && !(signal instanceof AbortSignal)) throw TypeError("Expected an AbortSignal.");
    if (signal?.aborted) throw failure("cancelled");
    return new Promise((resolve, reject) => {
      const abort = () => dispose("cancelled");
      const timer = setTimeout(() => dispose("timeout"), 120000);
      onChunk = onText;
      pending = (ok, value) => {
        onChunk = undefined;
        pending = undefined;
        clearTimeout(timer);
        signal?.removeEventListener("abort", abort);
        if (ok) resolve(value);
        else reject(value);
      };
      signal?.addEventListener("abort", abort, { once: true });
      try { worker.postMessage(data); } catch { dispose("runtime"); }
    });
  }
  const residentBytes = await call({ weights, tokenizer, checkpoint: { eos, headerSHA256, tokenizerSHA256, chunksSHA256 } }, signal);
  return {
    residentBytes,
    async generate(prompt, { maxTokens = 16, signal, onText } = {}) {
      if (typeof prompt !== "string" || !prompt.length || prompt.length > 4096 ||
          !Number.isInteger(maxTokens) || maxTokens < 1 || maxTokens > 512) throw failure("context");
      if (onText !== undefined && typeof onText !== "function") throw TypeError("Expected an onText callback.");
      return call({ prompt, maxTokens, stream: !!onText }, signal, onText);
    },
    dispose: () => dispose(),
  };
}
