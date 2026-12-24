/** Prepare CPU execution before synchronous reads or gradients in a lazy browser import. */
export function ready(): Promise<void>;
/** A backend's state: `ready`, or why not (`not_built`, `no_device`, `unsupported`, `driver_error`) and what to do. */
export interface DeviceStatus {
  backend: "cpu" | "gpu";
  status: "ready" | "not_built" | "no_device" | "unsupported" | "driver_error";
  action: string;
  /** The native addon's backend. */
  name?: string;
}
/** The runtime and its CPU and GPU backends, as `nuvec doctor` reports them. */
export function doctor(): Promise<{ runtime: string; devices: [DeviceStatus, DeviceStatus] }>;
export type NestedInput = number | readonly NestedInput[];
export type TensorList = number | TensorList[];
export type ArrayLikeInput = NestedInput | Float32Array;
export type Device = "cpu" | "gpu";
export interface Tensor {
  readonly shape: readonly number[];
  readonly dtype: "float32";
  /** GPU dense layers can add a vector bias or reuse a matching layer input. */
  add(other: Tensor | ArrayLikeInput): Tensor;
  subtract(other: Tensor | ArrayLikeInput): Tensor;
  divide(other: Tensor | ArrayLikeInput): Tensor;
  multiply(other: Tensor | ArrayLikeInput): Tensor;
  /** Infer one dimension with -1. GPU dense chains can regroup activations. */
  reshape(shape: readonly number[]): Tensor;
  /** Reverse axes by default. GPU products accept transposed 2D weights. Attention can swap heads and tokens. */
  transpose(axes?: readonly number[]): Tensor;
  matmul(other: Tensor | ArrayLikeInput): Tensor;
  sum(): Tensor;
  mean(): Tensor;
  relu(): Tensor;
  /** Error-function GELU. GPU support covers matmul, Linear and WebGPU QuantizedLinear results. */
  gelu(): Tensor;
  /** Normalize the last axis. GPU backends accept a final matrix of 1–1024 finite scores per row. */
  softmax(): Tensor;
  /** Keep CPU values without the lazy graph. Blocks the calling thread. */
  materialize(): Tensor;
  item(): number;
  toList(): TensorList;
  /** Return an owned copy. CPU reads of materialized tensors copy locally. Lazy CPU graphs run in a worker. */
  eval(options?: {
    device?: Device | DeviceScope;
    signal?: AbortSignal;
  }): Promise<Float32Array>;
  /** Read a small CPU result synchronously. */
  evalSync(): Float32Array;
}
export function array(input: ArrayLikeInput, shape?: readonly number[]): Tensor;
/** Load a local F32 checkpoint. Tensor storage is independent of the source. */
export function loadSafetensors(bytes: Uint8Array): Map<string, Tensor>;
/** Read a complete fetch response with a 64 MiB decoded file limit. */
export function loadSafetensors(response: Response): Promise<Map<string, Tensor>>;
/** Rotate [batch, ..., tokens, width]. GPU attention requires matching rotations on projected queries and keys. */
export function rope(
  x: Tensor,
  options?: { offset?: number; traditional?: boolean; base?: number },
): Tensor;
/** SiLU(gate) times up. GPU evaluation requires two projections of the same input. */
export function swiglu(gate: Tensor, up: Tensor): Tensor;
/** Attention over [batch, heads, length, width]. Causal sequences align at the end. GPU self-attention can pack three projections of one input with equal head widths and fewer key/value heads. */
export function scaledDotProductAttention(
  query: Tensor,
  key: Tensor,
  value: Tensor,
  options?: { scale?: number; causal?: boolean },
): Tensor;

/** Evaluate named tensors on CPU and return independent Safetensors bytes. */
export function saveSafetensors(
  tensors: ReadonlyMap<string, Tensor>,
): Uint8Array;
type LossArgs<A extends Tensor[]> = A extends [] ? Tensor[] : A;
type Gradients<I extends readonly number[]> = {
  -readonly [K in keyof I]: Tensor;
};
/** Return a scalar loss and its CPU gradient. Defaults to the first argument. */
export function valueAndGrad<A extends Tensor[]>(
  loss: (...args: A) => Tensor,
  argnums?: number,
): (...args: LossArgs<A>) => [Tensor, Tensor];
/** Compute the selected gradients together, in the order requested. */
export function valueAndGrad<
  A extends Tensor[],
  const I extends readonly number[],
>(
  loss: (...args: A) => Tensor,
  argnums: I,
): (...args: LossArgs<A>) => [Tensor, Gradients<I>];
export function grad<A extends Tensor[]>(
  loss: (...args: A) => Tensor,
  argnums?: number,
): (...args: LossArgs<A>) => Tensor;
export function grad<A extends Tensor[], const I extends readonly number[]>(
  loss: (...args: A) => Tensor,
  argnums: I,
): (...args: LossArgs<A>) => Gradients<I>;

declare const token: unique symbol;
export interface DeviceScope {
  readonly name: Device;
  readonly backend: string;
  readonly [token]: true;
}
export function withDevice<T>(
  name: Device,
  fn: (device: DeviceScope) => T,
  options?: { signal?: AbortSignal },
): Promise<Awaited<T>>;

export namespace nn {
  /** Causal inference with [batch, heads, tokens, width] chunks.
   * Use materialized heads or three projections of one input. For RoPE, set offset to cache.length.
   * The GPU scope owns the buffers. WebGPU supports up to 2048 tokens. */
  class AttentionCache {
    constructor(capacity: number, device: DeviceScope);
    readonly capacity: number;
    readonly length: number;
    /** With an output layer, merge projected heads into [batch, tokens, outputs].
     * For optional RMSNorm, share one normalized input across Q/K/V.
     * The residual is the original tensor before normalization. Shapes must match.
     * feedForward applies RMSNorm and SwiGLU, then adds the post-attention sum. */
    attend(q: Tensor, k: Tensor, v: Tensor, options?: { signal?: AbortSignal } & (
      | { output: Linear; residual: Tensor; feedForward: { norm: RMSNorm; gate: Linear; up: Linear; down: Linear } }
      | { output: Linear; residual?: Tensor; feedForward?: never }
      | { output?: never; residual?: never; feedForward?: never }
    )): Promise<Tensor>;
    truncate(length: number): void;
    /** Start a new request with the same layout. The scope retains the reservation. */
    clear(): void;
  }
  /** Mean squared error over all elements. Shapes must match exactly. */
  function mseLoss(prediction: Tensor, target: Tensor): Tensor;
  interface Layer {
    forward(x: Tensor): Tensor;
  }
  type AffineFormat = { bits: 4; groupSize: 64; mode?: "affine" };
  /** Packed affine inference on CPU or browser WebGPU. */
  class QuantizedLinear implements Layer {
    constructor(bytes: Uint8Array, format: AffineFormat);
    /** Load complete layers by exact dotted prefix. The caller chooses execution order. */
    static loadMany(bytes: Uint8Array, format: AffineFormat): ReadonlyMap<string, QuantizedLinear>;
    static loadMany(response: Response, format: AffineFormat): Promise<ReadonlyMap<string, QuantizedLinear>>;
    /** Stream packed weights. Invalid format options leave the response unread. */
    static fromResponse(response: Response, format: AffineFormat): Promise<QuantizedLinear>;
    forward(x: Tensor): Tensor;
  }
  class Linear implements Layer {
    /** Read weight and optional bias, optionally under a dotted layer prefix. */
    static fromWeights(state: ReadonlyMap<string, Tensor>, prefix?: string): Linear;
    constructor(
      weight: Tensor | ArrayLikeInput,
      bias?: Tensor | ArrayLikeInput,
    );
    readonly weight: Tensor;
    readonly bias?: Tensor;
    forward(x: Tensor): Tensor;
  }
  /** Normalize the last axis by root mean square. Epsilon defaults to 1e-5. */
  class RMSNorm implements Layer {
    private readonly rmsNormBrand: void;
    constructor(weight?: Tensor | ArrayLikeInput, eps?: number);
    readonly weight?: Tensor;
    readonly eps: number;
    forward(x: Tensor): Tensor;
  }
  /** Normalize the last axis by population variance. Epsilon defaults to 1e-5. */
  class LayerNorm implements Layer {
    constructor(
      weight?: Tensor | ArrayLikeInput,
      bias?: Tensor | ArrayLikeInput,
      eps?: number,
    );
    readonly weight?: Tensor;
    readonly bias?: Tensor;
    readonly eps: number;
    forward(x: Tensor): Tensor;
  }
  class Sequential implements Layer {
    constructor(...layers: Layer[]);
    readonly layers: readonly Layer[];
    forward(x: Tensor): Tensor;
  }
  class ReLU implements Layer {
    forward(x: Tensor): Tensor;
  }
  class GELU implements Layer {
    forward(x: Tensor): Tensor;
  }
  class Softmax implements Layer {
    forward(x: Tensor): Tensor;
  }
}
