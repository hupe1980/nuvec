import { createAPI } from "./core.js";

async function openGPU(signal) {
  const { createSession } = await import("./webgpu/index.js");
  return createSession({ backend: "webgpu", signal });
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
} = createAPI(openGPU);
