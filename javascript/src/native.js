import { PlanPool } from "./webgpu/limits.js";
import { host } from "./host.js";
import { createRequire } from "node:module";
import { createAPI, sameLayers, packProjection } from "./core.js";

const require = createRequire(import.meta.url);
let addon;
function binding() {
  return (addon ??= require("./nuvec.node"));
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
    if (sameLayers(old?.layers, layers, slot > 0)) return old.model;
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
} = createAPI(openGPU, host, (steps) => binding().lowerDense(steps));
