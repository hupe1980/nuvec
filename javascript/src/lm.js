const messages = {
  checkpoint: "Choose the weights and tokenizer matching the expected checkpoint.",
  context: "Use a nonempty prompt of at most 4096 UTF-8 bytes and a positive integer maxTokens. Keep promptTokens + maxTokens - 1 at or below 512.",
  busy: "Await the pending generation before starting another.",
  disposed: "Load the model again before generating.",
  cancelled: "Request cancelled.",
  timeout: "The worker timed out. Check GPU availability and reload the model.",
  adapter: "Enable hardware WebGPU in a supported browser.",
  unavailable: "Use a secure browser context with WebGPU enabled.",
  limits: "This WebGPU adapter cannot hold the packed embedding table.",
};
const failure = code => Object.assign(Error(messages[code] ??
  "Check the installed worker and Wasm assets and reload the model."), { code });

function validCompletion(result, call, eos) {
  if (typeof result?.text !== "string") return false;
  const { tokens, promptTokens, finishReason } = result;
  if (!Number.isInteger(promptTokens) || promptTokens < 1 || promptTokens > 3 * call.promptBytes ||
      promptTokens + call.maxTokens - 1 > 512 || !Array.isArray(tokens) || tokens.length > call.maxTokens ||
      (!tokens.length && result.text) || finishReason !== (tokens.length === call.maxTokens ? "length" : "eos"))
    return false;
  for (const token of tokens)
    if (!Number.isSafeInteger(token) || token < 0 || token === eos) return false;
  return true;
}

export async function loadDecoder({ weights, tokenizer, checkpoint, signal }) {
  const { eos, headerSHA256, tokenizerSHA256, chunksSHA256 } = checkpoint ?? {};
  if (!(weights instanceof Blob) || !weights.size || !(tokenizer instanceof Blob) || !tokenizer.size ||
      !Number.isInteger(eos) || eos < 0 || ![headerSHA256, tokenizerSHA256, chunksSHA256]
        .every(hash => typeof hash === "string" && /^[a-f0-9]{64}$/.test(hash))) throw failure("checkpoint");
  if (signal !== undefined && !(signal instanceof AbortSignal)) throw TypeError("Expected an AbortSignal.");
  if (signal?.aborted) throw failure("cancelled");
  if (!globalThis.isSecureContext || !globalThis.navigator?.gpu) throw failure("unavailable");
  const worker = new Worker(new URL("./lm-worker.js", import.meta.url), { type: "module" });
  let pending, disposed = false, sequence = 0;
  function dispose(code = "disposed") {
    if (disposed) return;
    disposed = true;
    worker.terminate();
    pending?.finish(false, failure(code));
  }
  worker.onerror = worker.onmessageerror = () => dispose("runtime");
  worker.onmessage = ({ data }) => {
    const call = pending;
    if (!call || disposed) return;
    if (!Number.isSafeInteger(data?.id) || data.id < 1 || data.id > call.id)
      return dispose("runtime");
    if (data.id !== call.id) return;
    // Each reply carries exactly one payload. A mixed reply cannot acknowledge cleanup.
    if (Object.keys(data).length !== 2) return dispose("runtime");
    if (data.overflow !== undefined) {
      const promptTokens = data.overflow, maxTokens = call.maxTokens;
      const maxPromptTokens = 513 - maxTokens;
      // NFC can expand UTF-8 before byte-level BPE, for example U+0344.
      if (call.loading || !Number.isInteger(promptTokens) ||
          promptTokens <= maxPromptTokens || promptTokens > 3 * call.promptBytes) return dispose("runtime");
      if (!call.stopping) call.finish(false, Object.assign(
        Error(`Prompt uses ${promptTokens} tokens. Shorten it to ${maxPromptTokens} or fewer for maxTokens=${maxTokens}.`),
        { code: "context", promptTokens, maxPromptTokens, maxTokens }));
    } else if (data.error !== undefined) {
      if (data.error !== "context" || call.loading)
        return dispose(["checkpoint", "adapter", "limits", "unavailable"].includes(data.error) ? data.error : "runtime");
      if (!call.stopping) call.finish(false, failure("context"));
    } else if (data.stopped === true && call.stopping) {
      call.finish(false, failure("cancelled"));
    } else if (typeof data.chunk === "string" && call.onText) {
      if (call.stopping) return;
      try { call.onText(data.chunk); }
      catch (error) {
        call.finish(false, error);
        dispose();
      }
    } else if (call.loading ? Number.isSafeInteger(data.result) && data.result > 0
                            : validCompletion(data.result, call, eos)) {
      // A completion already in transit can race the stop message.
      if (!call.stopping) call.finish(true, data.result);
    } else dispose("runtime");
  };
  function call(data, signal, onText) {
    if (disposed) throw failure("disposed");
    if (pending) throw failure("busy");
    if (signal !== undefined && !(signal instanceof AbortSignal)) throw TypeError("Expected an AbortSignal.");
    if (signal?.aborted) throw failure("cancelled");
    // Observe the signal's state even when another listener stops event propagation.
    const cancellation = signal && AbortSignal.any([signal]);
    return new Promise((resolve, reject) => {
      const id = ++sequence;
      const loading = !!data.weights;
      const timeout = () => dispose("timeout");
      const timer = setTimeout(timeout, 120000);
      let stopTimer;
      const abort = () => {
        if (loading) return dispose("cancelled");
        pending.stopping = true;
        stopTimer = setTimeout(timeout, 5000);
        try { worker.postMessage({ id, stop: true }); } catch { dispose("runtime"); }
      };
      function finish(ok, value) {
        pending = undefined;
        clearTimeout(timer);
        clearTimeout(stopTimer);
        cancellation?.removeEventListener("abort", abort);
        if (ok) resolve(value);
        else reject(value);
      }
      pending = { id, loading, promptBytes: data.prompt?.byteLength, maxTokens: data.maxTokens, onText, finish, stopping: false };
      cancellation?.addEventListener("abort", abort, { once: true });
      try { worker.postMessage({ ...data, id }); } catch { dispose("runtime"); }
    });
  }
  const residentBytes = await call({ weights, tokenizer, checkpoint: { eos, headerSHA256, tokenizerSHA256, chunksSHA256 } }, signal);
  return {
    residentBytes,
    async generate(prompt, { maxTokens = 16, signal, onText } = {}) {
      if (typeof prompt !== "string" || !prompt.length || prompt.length > 4096 ||
          !Number.isInteger(maxTokens) || maxTokens < 1 || maxTokens > 512) throw failure("context");
      if (onText !== undefined && typeof onText !== "function") throw TypeError("Expected an onText callback.");
      const bytes = new TextEncoder().encode(prompt);
      if (bytes.length > 4096) throw failure("context");
      return call({ prompt: bytes, maxTokens, stream: !!onText, cancellable: !!signal }, signal, onText);
    },
    dispose: () => dispose(),
  };
}
