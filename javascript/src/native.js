import { host } from "./host.js";
import { createRequire } from "node:module";
import { createAPI, sameLayers, packProjection } from "./core.js";

const require = createRequire(import.meta.url);
let addon;
function binding() {
  return (addon ??= require("./nuvec.node"));
}
function openGPU() {
  const { Dense } = binding();
  let model,
    current,
    busy = false,
    closed = false;
  function reset() {
    model?.dispose();
    model = current = undefined;
  }
  function dispose() {
    closed = true;
    reset();
  }
  return {
    backend: process.platform === "darwin" ? "metal" : "cuda",
    dispose,
    async run({ x, layers }, signal) {
      signal?.throwIfAborted();
      if (closed) throw new Error("Open a new GPU scope");
      if (busy)
        throw Object.assign(new Error("Await the current GPU evaluation"), {
          code: "busy",
        });
      busy = true;
      try {
        if (!sameLayers(current, layers)) {
          reset();
          model = new Dense(layers.map(packProjection));
          current = layers;
        }
        // Submitted native work owns its buffers through completion.
        const out = await model.run(x);
        signal?.throwIfAborted();
        if (closed) throw new Error("The GPU scope ended during evaluation");
        return out;
      } catch (error) {
        dispose();
        throw error;
      } finally {
        busy = false;
      }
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
  scaledDotProductAttention,
} = createAPI(openGPU, host, (steps) => binding().lowerDense(steps));
