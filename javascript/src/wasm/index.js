const remedies = {
  browser_required: "Start the session in a browser after hydration.",
  backend: "Select backend 'wasm' explicitly.",
  simd_required: "Use a browser with WebAssembly SIMD128.",
  wasm_blocked:
    "Check script-src 'wasm-unsafe-eval' and browser WebAssembly settings.",
  cancelled: "Start a new session to retry cancelled work.",
  disposed: "Create a new session.",
  invalid_reply: "Check the worker version and create a new session.",
  asset_origin: "Serve the worker from this origin over HTTPS or loopback.",
  asset_missing:
    "Check the path and connect-src policy. Redirects are disabled.",
  asset_mime: "Serve Wasm as application/wasm and the worker as JavaScript.",
  asset_size: "Restore the complete matching asset.",
  asset_integrity:
    "Deploy the worker and Wasm from the same package as the entry.",
  worker_failed: "Check worker-src blob: and browser worker availability.",
  busy: "Finish the pending call or dispose the previous session.",
  timeout: "Check asset delivery and retry with a new session.",
};
const failure = (code) => Object.assign(new Error(remedies[code]), { code });

function local(path) {
  let url;
  try {
    url = new URL(path, location.href);
  } catch {
    throw failure("asset_origin");
  }
  if (
    !globalThis.isSecureContext ||
    !/^https?:$/.test(url.protocol) ||
    url.origin !== location.origin ||
    url.username ||
    url.password
  )
    throw failure("asset_origin");
  return url;
}

export async function readCPU() {
  if (!globalThis.WebAssembly?.validate(simd)) throw failure("simd_required");
  try {
    const url = local(new URL("./cpu.wasm", import.meta.url));
    return await read(url, CPU_ID, AbortSignal.timeout(30000), true);
  } catch (e) {
    if (Object.hasOwn(remedies, e.code)) throw e;
    throw failure(e.name === "TimeoutError" ? "timeout" : "asset_missing");
  }
}

async function read(url, [length, expected], signal, wasm = false) {
  const response = await fetch(url, {
    signal,
    mode: "same-origin",
    redirect: "error",
  });
  if (!response.ok || !response.body) throw failure("asset_missing");
  const mime = response.headers
    .get("content-type")
    ?.split(";")[0]
    .trim()
    .toLowerCase();
  if (
    wasm
      ? mime !== "application/wasm"
      : !["application/javascript", "text/javascript"].includes(mime)
  )
    throw failure("asset_mime");
  const bytes = new Uint8Array(length);
  const reader = response.body.getReader();
  let offset = 0;
  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    if (offset + value.length > length) {
      void reader.cancel().catch(() => {});
      throw failure("asset_size");
    }
    bytes.set(value, offset);
    offset += value.length;
  }
  if (offset !== length) throw failure("asset_size");
  const digest = new Uint8Array(await crypto.subtle.digest("SHA-256", bytes));
  if (
    Array.from(digest, (x) => x.toString(16).padStart(2, "0")).join("") !==
    expected
  )
    throw failure("asset_integrity");
  return bytes;
}

// Validates a tiny function using i8x16.splat and i8x16.popcnt without executing it.
const simd = new Uint8Array([
  0, 97, 115, 109, 1, 0, 0, 0, 1, 5, 1, 96, 0, 1, 123, 3, 2, 1, 0, 10, 10, 1, 8,
  0, 65, 0, 253, 15, 253, 98, 11,
]);
let active = false;
export async function createSession({ backend, module, threads, signal } = {}) {
  if (backend !== "wasm") throw failure("backend");
  if (signal?.aborted) throw failure("cancelled");
  if (!threads && (!globalThis.document || typeof Worker !== "function"))
    throw failure("browser_required");
  if (!globalThis.WebAssembly?.validate(simd)) throw failure("simd_required");
  if (active) throw failure("busy");
  const js = threads
    ? null
    : local(new URL("./worker.js?no-inline", import.meta.url));
  const controller = new AbortController();
  const cancel = () => controller.abort();
  const timer = setTimeout(() => {
    controller.abort();
    if (pending) close("timeout");
  }, 30000);
  let worker, objectURL;
  let pending,
    closed = false,
    sequence = 0;
  function close(code) {
    if (closed) return;
    closed = true;
    controller.abort();
    worker?.terminate();
    active = false;
    pending?.reject(failure(code));
    pending = null;
  }
  async function wait(id, size, signal, send) {
    const cancel = () => close("cancelled");
    const timeout = id ? setTimeout(() => close("timeout"), 30000) : undefined;
    try {
      signal?.addEventListener("abort", cancel, { once: true });
      return await new Promise((resolve, reject) => {
        pending = { id, size, resolve, reject };
        try {
          send();
        } catch {
          close("worker_failed");
        }
      });
    } finally {
      clearTimeout(timeout);
      signal?.removeEventListener("abort", cancel);
    }
  }
  active = true;
  try {
    signal?.addEventListener("abort", cancel, { once: true });
    if (threads) {
      worker = new threads.Worker(new URL("./worker.js", import.meta.url), {
        execArgv: [],
      });
      worker.on("error", () => close("worker_failed"));
      worker.on("exit", () => close("worker_failed"));
      worker.on("messageerror", () => close("invalid_reply"));
      worker.on("message", (data) => worker.onmessage({ data }));
    } else {
      const source = await read(js, WORKER_ID, controller.signal);
      controller.signal.throwIfAborted();
      try {
        objectURL = URL.createObjectURL(
          new Blob([source], { type: "text/javascript" }),
        );
        worker = new Worker(objectURL, { type: "module", name: "nuvec-wasm" });
      } catch {
        throw failure("worker_failed");
      }
      worker.onerror = worker.onmessageerror = () => close("worker_failed");
    }
    worker.onmessage = ({ data }) => {
      if (closed) return;
      if (!pending || data?.id !== pending.id || data.version !== 8)
        return close("invalid_reply");
      if (data.error)
        return close(
          data.error === "wasm_blocked" ? "wasm_blocked" : "worker_failed",
        );
      if (
        pending.id === 0
          ? data.backend !== backend
          : !(data.values instanceof Float32Array) ||
            data.values.length !== pending.size
      ) {
        return close("invalid_reply");
      }
      pending.resolve(data.values);
      pending = null;
    };
    await wait(0, 0, signal, () => worker.postMessage(module));
  } catch (error) {
    const code = signal?.aborted
      ? "cancelled"
      : error.name === "AbortError"
        ? "timeout"
        : Object.hasOwn(remedies, error.code)
          ? error.code
          : "asset_missing";
    close(code);
    throw failure(code);
  } finally {
    clearTimeout(timer);
    signal?.removeEventListener("abort", cancel);
    if (objectURL) URL.revokeObjectURL(objectURL);
  }
  return {
    requestedBackend: backend,
    backend,
    dispose: () => close("disposed"),
    async run(plan, signal) {
      if (closed) throw failure("disposed");
      if (pending) throw failure("busy");
      if (signal?.aborted) throw failure("cancelled");
      const id = ++sequence;
      return wait(id, plan.length, signal, () =>
        worker.postMessage({ id, plan }),
      );
    },
  };
}
