import { createRequire } from "node:module";
import { fileURLToPath } from "node:url";

const require = createRequire(import.meta.url);
const target = `${process.platform}-${process.arch}`;
let addon;
// npm installs the add-on for this platform as an optional dependency.
export function load() {
  try {
    return (addon ??= require(`nuvec-${target}`));
  } catch (e) {
    if (e.code !== "MODULE_NOT_FOUND") throw e;
  }
}
const built = ["darwin-arm64", "linux-x64", "linux-arm64"].includes(target);
export const missing = built
  ? `Reinstall nuvec with optional dependencies to add nuvec-${target}, or use the cpu device.`
  : `Nuvec has no GPU add-on for ${target}. Use the cpu device.`;
export function binding(message = missing) {
  const found = load();
  if (!found) throw Object.assign(new Error(message), { code: "not_built" });
  return found;
}
export const unavailable = built
  ? `Reinstall nuvec with optional dependencies to add nuvec-${target}.`
  : `Nuvec has no native add-on for ${target}.`;
/** Start a load whose progress goes to `onProgress`; an error thrown there rejects at once. */
export function loading(start, onProgress) {
  if (onProgress === undefined) return start();
  if (typeof onProgress !== "function") throw new TypeError("onProgress must be a function");
  const { promise, resolve, reject } = Promise.withResolvers();
  start((loaded, total) => {
    try {
      onProgress({ loaded, total });
    } catch (e) {
      reject(e);
    }
  }).then(resolve, reject);
  return promise;
}
export function path(source, name) {
  if (source instanceof URL) return fileURLToPath(source);
  if (typeof source === "string" && source) return source;
  throw new TypeError(`${name} must be a path or a file URL`);
}
