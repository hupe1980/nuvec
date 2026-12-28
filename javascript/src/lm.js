const CONTEXT = 4096, PROMPT_BYTES = 32768;
const messages = {
  checkpoint: "Choose the weights and tokenizer matching the expected checkpoint.",
  context: `Use a nonempty prompt of at most ${PROMPT_BYTES} UTF-8 bytes and a positive integer maxTokens. Keep promptTokens + maxTokens - 1 at or below ${CONTEXT}.`,
  busy: "Await the pending generation before starting another.",
  disposed: "Load the model again before generating.",
  cancelled: "Request cancelled.",
  timeout: "The worker timed out. Check GPU availability and reload the model.",
  adapter: "Enable hardware WebGPU in a supported browser.",
  unavailable: "Use a secure browser context with WebGPU enabled.",
  download: "Check the model URLs, their CORS headers and the connection, then load again.",
  storage: "Free browser storage, for example with deleteModel, then load again.",
  memory: "The GPU ran out of memory. Close other GPU applications, or use a shorter prompt or a smaller maxTokens.",
  limits: "This WebGPU adapter cannot hold the packed embedding table.",
};
const failure = code => Object.assign(Error(messages[code] ??
  "Check the installed worker and Wasm assets and reload the model."), { code });

function validCompletion(result, call, eos) {
  if (typeof result?.text !== "string") return false;
  const { tokens, promptTokens, finishReason } = result;
  if (!Number.isInteger(promptTokens) || promptTokens < 1 || promptTokens > 3 * call.promptBytes ||
      promptTokens + call.maxTokens - 1 > CONTEXT || !Array.isArray(tokens) || tokens.length > call.maxTokens ||
      (!tokens.length && result.text) || finishReason !== (tokens.length === call.maxTokens ? "length" : "eos"))
    return false;
  for (const token of tokens)
    if (!Number.isSafeInteger(token) || token < 0 || token === eos) return false;
  return true;
}

// Models live in the origin's private file system, one directory per digest.
// The worker verifies the digests of stored files on every load.
const root = async () => (await navigator.storage.getDirectory()).getDirectoryHandle("nuvec", { create: true });

export async function listModels() {
  const models = [];
  for await (const [chunksSHA256, directory] of (await root()).entries()) {
    let bytes = 0;
    for await (const file of directory.values()) bytes += (await file.getFile()).size;
    if (bytes) models.push({ chunksSHA256, bytes });
  }
  return models;
}

export async function deleteModel(chunksSHA256) {
  try { await (await root()).removeEntry(chunksSHA256, { recursive: true }); }
  catch (error) { if (error.name !== "NotFoundError") throw error; }
}

async function stored(source, directory, name, limit, signal, onProgress) {
  if (source instanceof Blob) return source;
  const handle = await directory.getFileHandle(name, { create: true });
  const file = await handle.getFile();
  // An interrupted download leaves the file empty: a write replaces it only on close.
  if (file.size) return file;
  let response;
  try { response = await fetch(source, { signal, cache: "no-store" }); }
  catch { throw failure("download"); }
  if (!response.ok || !response.body) throw failure("download");
  const total = Number(response.headers.get("content-length")) || undefined;
  const reader = response.body.getReader();
  const writer = await handle.createWritable();
  try {
    for (let loaded = 0; ;) {
      const { value, done } = await reader.read().catch(() => { throw failure("download"); });
      if (done) break;
      loaded += value.length;
      if (loaded > limit) throw failure("checkpoint");
      await writer.write(value);
      onProgress?.({ loaded, total });
    }
    await writer.close();
  } catch (error) {
    await Promise.allSettled([reader.cancel(), writer.abort()]);
    throw error.name === "QuotaExceededError" ? failure("storage") : error;
  }
  return handle.getFile();
}

export async function loadDecoder({ weights, tokenizer, checkpoint, signal, onProgress }) {
  const { eos, headerSHA256, tokenizerSHA256, chunksSHA256 } = checkpoint ?? {};
  const local = file => file instanceof Blob;
  const remote = file => file instanceof URL || typeof file === "string" && !!file;
  if (![weights, tokenizer].every(file => local(file) ? file.size : remote(file)) || !Number.isInteger(eos) || eos < 0 || ![headerSHA256, tokenizerSHA256, chunksSHA256]
        .every(hash => typeof hash === "string" && /^[a-f0-9]{64}$/.test(hash))) throw failure("checkpoint");
  if (signal !== undefined && !(signal instanceof AbortSignal)) throw TypeError("Expected an AbortSignal.");
  if (signal?.aborted) throw failure("cancelled");
  if (!globalThis.isSecureContext || !globalThis.navigator?.gpu) throw failure("unavailable");
  if (onProgress !== undefined && typeof onProgress !== "function") throw TypeError("Expected an onProgress callback.");
  const keep = remote(weights) || remote(tokenizer);
  if (keep) {
    let directory;
    try { directory = await (await root()).getDirectoryHandle(chunksSHA256, { create: true }); }
    catch { throw failure("storage"); }
    // One failure stops the other download.
    const failed = new AbortController();
    const either = AbortSignal.any(signal ? [signal, failed.signal] : [failed.signal]);
    const files = [
      stored(weights, directory, "model.safetensors", 384 << 20, either, onProgress),
      stored(tokenizer, directory, "tokenizer.json", 16 << 20, either),
    ];
    try { [weights, tokenizer] = await Promise.all(files); }
    catch (error) {
      failed.abort();
      await Promise.allSettled(files);
      throw signal?.aborted ? failure("cancelled") : error;
    }
    if (signal?.aborted) throw failure("cancelled");
  }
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
      const maxPromptTokens = CONTEXT + 1 - maxTokens;
      // NFC can expand UTF-8 before byte-level BPE, for example U+0344.
      if (call.loading || !Number.isInteger(promptTokens) ||
          promptTokens <= maxPromptTokens || promptTokens > 3 * call.promptBytes) return dispose("runtime");
      if (!call.stopping) call.finish(false, Object.assign(
        Error(`Prompt uses ${promptTokens} tokens. Shorten it to ${maxPromptTokens} or fewer for maxTokens=${maxTokens}.`),
        { code: "context", promptTokens, maxPromptTokens, maxTokens }));
    } else if (data.error !== undefined) {
      if (!["context", "memory"].includes(data.error) || call.loading)
        return dispose(["checkpoint", "adapter", "limits", "memory", "unavailable"].includes(data.error) ? data.error : "runtime");
      if (!call.stopping) call.finish(false, failure(data.error));
    } else if (data.stopped === true && call.stopping) {
      call.finish(false, failure("cancelled"));
    } else if (typeof data.chunk === "string" && !call.loading) {
      // Only a silent worker times out, not a long answer.
      call.alive();
      if (call.stopping) return;
      try { call.onText?.(data.chunk); }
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
      let timer = setTimeout(timeout, 120000);
      let stopTimer;
      const abort = () => {
        if (loading) return dispose("cancelled");
        pending.stopping = true;
        stopTimer = setTimeout(timeout, 5000);
        try { worker.postMessage({ id, stop: true }); } catch { dispose("runtime"); }
      };
      function alive() {
        clearTimeout(timer);
        timer = setTimeout(timeout, 120000);
      }
      function finish(ok, value) {
        pending = undefined;
        clearTimeout(timer);
        clearTimeout(stopTimer);
        cancellation?.removeEventListener("abort", abort);
        if (ok) resolve(value);
        else reject(value);
      }
      pending = { id, loading, promptBytes: data.prompt?.byteLength, maxTokens: data.maxTokens, onText, alive, finish, stopping: false };
      cancellation?.addEventListener("abort", abort, { once: true });
      try { worker.postMessage({ ...data, id }); } catch { dispose("runtime"); }
    });
  }
  let residentBytes;
  try {
    residentBytes = await call({ weights, tokenizer, checkpoint: { eos, headerSHA256, tokenizerSHA256, chunksSHA256 } }, signal);
  } catch (error) {
    // The next load downloads damaged files again.
    if (keep && error.code === "checkpoint") await deleteModel(chunksSHA256).catch(() => {});
    throw error;
  }
  return {
    residentBytes,
    async generate(prompt, { maxTokens = 16, signal, onText } = {}) {
      if (typeof prompt !== "string" || !prompt.length || prompt.length > PROMPT_BYTES ||
          !Number.isInteger(maxTokens) || maxTokens < 1 || maxTokens > CONTEXT) throw failure("context");
      if (onText !== undefined && typeof onText !== "function") throw TypeError("Expected an onText callback.");
      const bytes = new TextEncoder().encode(prompt);
      if (bytes.length > PROMPT_BYTES) throw failure("context");
      return call({ prompt: bytes, maxTokens, cancellable: !!signal }, signal, onText);
    },
    dispose: () => dispose(),
  };
}
