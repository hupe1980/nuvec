import { host } from "./host.js";
import { createAPI } from "./core.js";

function openGPU() {
  throw new Error(
    "Install a native Node archive for GPU execution or choose cpu.",
  );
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
} = createAPI(openGPU, host, undefined, async () => ({
  status: "not_built",
  action: "Install a native Node archive for GPU execution, or use the cpu device.",
}));
