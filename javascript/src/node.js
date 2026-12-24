import { PlanPool } from "./webgpu/limits.js";
import { host } from "./host.js";
import { createRequire } from "node:module";
import { createAPI, lowerWasm, sameLayers, packProjection, writeSteps } from "./core.js";

const require = createRequire(import.meta.url);
const target = `${process.platform}-${process.arch}`;
let addon;
// npm installs the add-on for this platform as an optional dependency.
function load() {
  try {
    return (addon ??= require(`nuvec-${target}`));
  } catch (e) {
    if (e.code !== "MODULE_NOT_FOUND") throw e;
  }
}
const missing = ["darwin-arm64", "linux-x64", "linux-arm64"].includes(target)
  ? `Reinstall nuvec with optional dependencies to add nuvec-${target}, or use the cpu device.`
  : `Nuvec has no GPU add-on for ${target}. Use the cpu device.`;
function binding() {
  const found = load();
  if (!found) throw Object.assign(new Error(missing), { code: "not_built" });
  return found;
}
function openGPU() {
  const caches = new Map();
  const { Dense, Cache, BACKEND: backend } = binding();
  const plans = new PlanPool();
  let busy = false, closed = false;
  function dispose() {
    closed = true;
    caches.clear();
    plans.clear();
  }
  async function submit(work, signal) {
    signal?.throwIfAborted();
    if (closed) throw new Error("Open a new GPU scope");
    if (busy)
      throw Object.assign(new Error("Await the current GPU evaluation"), {
        code: "busy",
      });
    busy = true;
    try {
      const out = await work();
      signal?.throwIfAborted();
      if (closed) throw new Error("The GPU scope ended during evaluation");
      return out;
    } catch (error) {
      dispose();
      throw error;
    } finally {
      busy = false;
    }
  }
  function prepare(layers, slot = plans.layerSlot(layers)) {
    const old = plans.get(slot);
    // Only positive slots use Cache.project, which validates the live row count.
    if (sameLayers(old?.layers, layers, slot > 0)) return plans.use(slot).model;
    const packed = layers.map(packProjection);
    const bytes = packed.reduce((sum, l) =>
      sum + (l.weights?.byteLength ?? 0) + (l.bias?.byteLength ?? 0), 0);
    const model = new Dense(packed);
    plans.put(slot, bytes, { layers, model, dispose: () => model.dispose() });
    return model;
  }
  return {
    backend,
    dispose,
    attend({ slot, capacity, start, dims }, inputs, signal) {
      return submit(() => {
        if (!caches.has(slot)) caches.set(slot, new Cache(capacity));
        const cache = caches.get(slot);
        return inputs.layers
          ? cache.project(start, prepare(inputs.layers, slot), inputs.x)
          : cache.attend(start, dims, ...inputs);
      }, signal);
    },
    run({ x, layers }, signal) {
      return submit(() => prepare(layers).run(x), signal);
    },
  };
}

export const {
  ready,
  doctor,
  array,
  grad,
  valueAndGrad,
  withDevice,
  nn,
  loadSafetensors,
  saveSafetensors,
  rope,
  scaledDotProductAttention,
  swiglu,
} = createAPI(
  openGPU,
  host,
  steps => load()
    ? addon.lowerDense(writeSteps(steps, new Uint32Array(steps.length * 4)))
    : lowerWasm(steps),
  async () => {
    try {
      return load()?.gpu() ?? { status: "not_built", action: missing };
    } catch (e) {
      return { status: "driver_error", action: `The GPU add-on failed to load: ${e.message}` };
    }
  },
);
