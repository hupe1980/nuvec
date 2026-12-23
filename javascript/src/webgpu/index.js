import { sameLayers, packProjection } from "../core.js";
import { PlanPool, checkCache, checkPlan, projectionLayout } from "./limits.js";

const remedies = {
  backend: "Request gpu in a browser with WebGPU enabled.",
  device: "Close other GPU workloads or choose cpu.",
  lost: "Open a new GPU scope or choose cpu.",
  gpu_error: "Retry in a new GPU scope or choose cpu.",
  probe: "Check browser GPU support or choose cpu.",
  pipeline: "Update the browser or GPU driver, or choose cpu.",
  allocation: "Reduce the batch size or choose cpu.",
  mapping: "Retry the read in a new GPU scope or choose cpu.",
  validation: "Check the model layout and tensor dimensions.",
  tail: "GPU output failed its bounds check. Discard the scope and retry on cpu.",
  timeout: "Reduce the workload or choose cpu.",
  disposed: "Open a new GPU scope.",
  stale: "Reload the model in a new GPU scope.",
  unavailable: "Use a secure browser context or choose cpu.",
  adapter: "Enable a hardware WebGPU adapter or choose cpu.",
  invalid_reply:
    "Serve the complete WebGPU directory from the same package version.",
  busy: "Await pending work or dispose the previous session.",
  input: "Provide unshared Float32Array inputs of the declared size.",
  limits: "Reduce the projection shape or use a different adapter.",
  shape: "Check the dimensions and split large projections.",
  cancelled: "Open a new session to retry cancelled work.",
  worker_failed:
    "Serve the complete WebGPU directory from the same origin and allow module workers.",
};
function failure(code) {
  return Object.assign(
    Error(remedies[code] ?? "Open a fresh session or select cpu."),
    { code },
  );
}
const typed = Object.getPrototypeOf(Float32Array.prototype);
const getter = (key) => Object.getOwnPropertyDescriptor(typed, key).get;
const kind = getter(Symbol.toStringTag),
  length = getter("length"),
  buffer = getter("buffer");
const bytes = Object.getOwnPropertyDescriptor(
  ArrayBuffer.prototype,
  "byteLength",
).get;
function snapshot(view, size) {
  try {
    if (kind.call(view) !== "Float32Array" || length.call(view) !== size)
      throw failure("input");
    bytes.call(buffer.call(view));
    const copy = new Float32Array(size);
    copy.set(view);
    return copy;
  } catch {
    throw failure("input");
  }
}

let active = false;

export async function createSession({ backend, signal } = {}) {
  if (backend !== "webgpu") throw failure("backend");
  if (signal?.aborted) throw failure("cancelled");
  if (!globalThis.isSecureContext || !globalThis.Worker)
    throw failure("unavailable");
  if (active) throw failure("busy");
  active = true;
  let worker;
  try {
    worker = new Worker(new URL("./worker.js", import.meta.url), {
      type: "module",
      name: "nuvec-webgpu",
    });
  } catch {
    active = false;
    throw failure("worker_failed");
  }
  let sequence = 0,
    pending,
    reason;
  const plans = new PlanPool();
  function close(code) {
    if (reason) return;
    reason = code;
    active = false;
    worker.terminate();
    plans.clear();
    pending?.reject(failure(code));
    pending = undefined;
  }
  worker.onerror = worker.onmessageerror = () => close("worker_failed");
  worker.onmessage = ({ data }) => {
    if (reason) return;
    if (typeof data?.error === "string") {
      // Only a device-wide failure can arrive without a matching request.
      const current = pending && data.id === pending.id;
      const loss = data.id === undefined &&
        (data.error === "lost" || data.error === "gpu_error");
      return close((current || loss) && Object.hasOwn(remedies, data.error)
        ? data.error : "invalid_reply");
    }
    if (!pending || pending.id !== data?.id || !pending.valid(data))
      return close("invalid_reply");
    pending.resolve(data);
  };
  function ready() {
    if (reason) throw failure(reason);
    if (pending) throw failure("busy");
  }
  async function send(message, transfer, valid, signal) {
    ready();
    if (signal?.aborted) throw failure("cancelled");
    const id = sequence++;
    const abort = () => close("cancelled");
    const timer = setTimeout(() => close("timeout"), 30000);
    try {
      signal?.addEventListener("abort", abort, { once: true });
      const result = await new Promise((resolve, reject) => {
        pending = { id, resolve, reject, valid };
        try {
          worker.postMessage({ id, ...message }, transfer);
        } catch {
          close("worker_failed");
        }
      });
      if (reason) throw failure(reason);
      return result;
    } finally {
      pending = undefined;
      clearTimeout(timer);
      signal?.removeEventListener("abort", abort);
    }
  }
  let limits;
  try {
    const reply = await send(
      { op: "open" },
      [],
      (data) => data.version === 19 && !!data.limits,
      signal,
    );
    limits = reply.limits;
    ready();
  } catch (error) {
    close("worker_failed");
    throw error;
  }
  return Object.freeze({
    backend,
    async attend(cache, inputs, signal) {
      ready();
      const { output } = checkCache(cache, limits);
      if (inputs.layers) return this.run(inputs, signal, false, cache);
      const x = inputs.map(data => data.slice());
      const { values } = await send(
        { op: "attend", cache, x }, x.map(data => data.buffer),
        data => data.values instanceof Float32Array && data.values.length === output,
        signal,
      );
      return values;
    },
    async run({ layers, x }, signal, _once, cache) {
      ready();
      if (signal?.aborted) throw failure("cancelled");
      let plan;
      try {
        plan = checkPlan(layers, limits);
      } catch (e) {
        throw failure(e.code);
      }
      const input = snapshot(x, plan.counts[0][0]);
      const transfer = [input.buffer];
      const slot = cache?.slot ?? plans.layerSlot(layers);
      const current = plans.source(slot);
      const upload = sameLayers(plans.get(slot), layers)
        ? undefined
        : layers.map((layer, i) => {
            const old = current?.[i];
            if (layer.projections) {
              const p = layer.projections;
              // A new cursor or chunk length does not change the packed matrix.
              if (p.length === old?.projections?.length &&
                  layer.shape[1] === old.shape[1] && layer.shape[2] === old.shape[2] &&
                  p.every((v, j) => v === old.projections[j]))
                return { shape: layer.shape, flags: layer.flags, weights: null,
                  bias: p[1] || p[3] || p[5] ? null : undefined };
              const packed = packProjection(layer);
              transfer.push(packed.weights.buffer);
              if (packed.bias) transfer.push(packed.bias.buffer);
              return packed;
            }
            const { shape, weights, bias, flags, eps, attention, packed } = layer;
            const [, w, b] = plan.counts[i];
            const layout = projectionLayout(layer);
            const reuse = old && layout && layout === projectionLayout(old);
            // null retains the acknowledged slot. undefined removes the component.
            function component(value, previous, size) {
              if (value === undefined) return;
              return reuse && value === previous ? null : snapshot(value, size);
            }
            const wc = component(weights, old?.weights, w);
            const bc = component(bias, old?.bias, b);
            if (wc) transfer.push(wc.buffer);
            if (bc) transfer.push(bc.buffer);
            return { shape, flags, eps, attention, packed, weights: wc, bias: bc };
          });
      const { values } = await send(
        { op: "run", slot, layers: upload, x: input, cache },
        transfer,
        (data) =>
          data.values instanceof Float32Array &&
          data.values.length === plan.output,
        signal,
      );
      if (upload) plans.put(slot, plan.bytes, layers,
        upload.some(l => l.weights === null || l.bias === null));
      else plans.use(slot);
      return values;
    },
    dispose: () => close("disposed"),
  });
}
