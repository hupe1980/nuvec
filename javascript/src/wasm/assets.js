export const remedies = {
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
export const failure = (code) => Object.assign(new Error(remedies[code]), { code });

export function local(path) {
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

export async function read(url, [length, expected], signal, wasm = false) {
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
