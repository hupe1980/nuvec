import { host } from "./host.js";
import { createAPI } from "./core.js";

function openGPU() {
  throw new Error(
    "Install a native Node archive for GPU execution or choose cpu.",
  );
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
} = createAPI(openGPU, host);
