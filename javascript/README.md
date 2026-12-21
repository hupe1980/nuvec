# nuvec

Compute gradients and run neural networks in JavaScript or TypeScript. Use WebAssembly in Node.js and browsers, or WebGPU in browsers for dense and four-bit inference.

```sh
npm install nuvec
```

Use ES modules with Node.js 24+ or a modern browser. WebAssembly SIMD is included. [See how the runtimes share Rust code](https://hupe1980.github.io/nuvec/docs/architecture/).

For browser GPU inference, [load the CPU runtime on demand](#how-do-i-avoid-downloading-the-cpu-runtime-for-webgpu) with `nuvec/lazy`.

[Draw a digit and compare predictions before and after LoRA](https://hupe1980.github.io/nuvec/#adapter). Rust trains it on Metal. Python and the browser load the same fused weights.

## Stream a local completion

WebGPU requires a hardware adapter. For npm 0.25.0, use the [matching example](https://github.com/hupe1980/nuvec/tree/v0.25.0/javascript/examples/qwen3). A failed GPU request never switches to CPU automatically.

Use `nuvec/lm` to stream Qwen3-0.6B or Qwen3-0.6B-Base on WebGPU. The [browser example](https://hupe1980.github.io/nuvec/docs/javascript/#run-qwen3-in-a-browser) supplies the trusted file digests and stop token for each checkpoint.

Load the weights and tokenizer once. Each `generate` call starts a fresh history. After a context error, retry with a shorter prompt. Call `model.dispose()` when you finish to release the worker and its GPU resources.

```js
import { loadDecoder } from "nuvec/lm";

const model = await loadDecoder({ checkpoint, weights, tokenizer });
try {
  await model.generate("The capital of France is", {
    onText(chunk) { answer.append(chunk); },
  });
} finally {
  model.dispose();
}
```

Pass a fresh `AbortSignal` for each call. Cancelling `loadDecoder` discards the worker. After aborting `generate`, wait for the rejection with `code === "cancelled"` before retrying. In source builds, Stop also works between long prompt chunks and keeps the model loaded. GPU work already submitted can finish. Reload after cancellation on 0.25.0, or after a timeout, worker failure or exception in `onText`.

## Differentiate a function

```js
import * as nv from "nuvec";

const x = nv.array([1, 2, 3]);
const [value, gradient] = nv.valueAndGrad(a => a.multiply(a).sum())(x);
console.log(value.item(), gradient.toList()); // 14 [2, 4, 6]
```

Use `nv.grad(fn)(x)` for the gradient alone. `nv.array` copies scalars, rectangular nested arrays and flat float32 buffers.

The loss is the sum of squares. Its gradient is twice each input. Reading `item()` or `toList()` computes the result synchronously on CPU.

## How do I run a projection off the main thread?

A projection multiplies each row by a weight matrix and adds a bias. Build the expression first, then await the final result.

```js
import * as nv from "nuvec";

const x = nv.array([[1, 2], [3, 4]]);
const w = nv.array([[2], [1]]);
const b = nv.array([1]);
const y = x.matmul(w).add(b);

const result = await y.eval(); // CPU, Float32Array [5, 11]
```

To use a GPU, call `await y.eval({ device: "gpu" })`. The same code works in a browser and a GPU-enabled Node.js build.

| Runtime | CPU (default) | GPU |
|---|---|---|
| Browser | Wasm worker | WebGPU |
| Portable Node.js | Wasm worker | Requires a native build |
| Native Node.js on Apple Silicon | Wasm worker | Metal |
| Native Node.js on Linux x64 | Wasm worker | CUDA |

GPU graphs can combine up to 32 stages including matrix products, Linear layers, normalization and attention with residual additions. GPU projections support ReLU and GELU. Unsupported expressions and unavailable devices raise errors. Use CPU for gradients.

Reserve `evalSync()` for small CPU results. It blocks the calling thread.

## Run a neural network

This network computes XOR. The first layer compares the two inputs in both directions. ReLU keeps positive differences and the last layer sums them.

```js
import * as nv from "nuvec";

const model = new nv.nn.Sequential(
  new nv.nn.Linear([[1, -1], [-1, 1]]),
  new nv.nn.ReLU(),
  new nv.nn.Linear([[1, 1]])
);
const x = nv.array([[0, 0], [0, 1], [1, 0], [1, 1]]);
const predictions = await model.forward(x).eval(); // Float32Array [0, 1, 1, 0]
```

`Linear(weight, bias?)` expects weights shaped `[outputs, inputs]` and an optional bias vector of length `outputs`. Use `nv.nn.GELU` or `nv.nn.Softmax` for other activations. Softmax operates along the last axis. On GPU, apply GELU to a `matmul` or `Linear` result. WebGPU also supports GELU after `QuantizedLinear`. Standalone GELU requires CPU.

### How do I run the network on WebGPU?

Evaluate the complete network once per batch. The same call works in a GPU-enabled Node.js build. Intermediate arrays stay on the GPU and only the final output returns to JavaScript.

```js
const output = await model.forward(x).eval({ device: "gpu" });
```

### How do I get class probabilities in the browser?

In a development build, finish a dense or four-bit classifier with `softmax()`. Wasm CPU and browser WebGPU both return a flat array in row order. Each row sums to one within rounding error.

```js
const logits = nv.array([[2, 1], [1, 2]]);
const probabilities = await logits.softmax().eval(); // CPU in Node.js or a browser
// Approximately [0.731, 0.269, 0.269, 0.731]
```

For browser WebGPU, pass `{ device: "gpu" }` to `eval()`. Only the probabilities cross back to JavaScript. Use a nonempty matrix of finite scores with up to 1,024 columns and count softmax as the last of at most 32 GPU stages. Use CPU for wider rows. Packed layers support inference only. If you only need the winning class, compare the raw scores directly.

## How do I add a GPU residual connection?

Reuse the same tensor on both paths. This block expands two features to three, then projects back to two before adding the input.

```js
import * as nv from "nuvec";

const x = nv.array([[1, 2]]);
const up = new nv.nn.Linear([[1, 0], [0, 1], [1, 1]]);
const down = new nv.nn.Linear([[1, 0, 1], [0, 1, 1]]);
const branch = down.forward(up.forward(x).relu());
const y = x.add(branch);
console.log(await y.eval({ device: "gpu" })); // Float32Array [5, 7]
```

Either operand order works. The skip must reuse a projection input of matching shape. Recreating `x` from the same numbers creates a different tensor. Apply bias before the skip. Put `relu()` before or after the addition to choose which values it clips.

## Can I reshape between GPU layers?

Yes. Use `reshape` to regroup consecutive features between matrix products. WebGPU binds the previous output directly as the next input. A stored 2D weight can be transposed directly in `matmul` or `Linear`.

```js
import * as nv from "nuvec";

const x = nv.array([[1, 2], [3, 4]]);
const w = nv.array([[1, 0], [0, 1], [1, 1]]);
const features = x.matmul(w.transpose()); // [2, 3]
const totals = features.reshape([3, 2]).matmul([[1], [1]]);
console.log(await totals.eval({ device: "gpu" })); // Float32Array [3, 6, 11]
```

Apply bias before changing the feature width. Use CPU for standalone reshapes and general permutations. Attention also supports the head swap shown below.

## How do I process a batch of sequences?

`Linear` applies one weight matrix to the last axis. The first two axes below are the batch and sequence length. One call processes all four tokens.

```js
import * as nv from "nuvec";

const x = nv.array([
  [[1, 2], [3, 4]],
  [[5, 6], [7, 8]],
]);
const layer = new nv.nn.Linear([[2, 1]], [1]);
const y = layer.forward(x);
console.log(y.shape);  // [2, 2, 1]
console.log(y.toList()); // [[[5], [11]], [[17], [23]]]
```

For large inputs, pass a flat `Float32Array` and shape to `nv.array(buffer, [batch, length, features])`. Use `await y.eval()` or `await y.eval({ device: "gpu" })` for a flat result in row-major order. `toList()` builds nested arrays on CPU and stops above 1,048,576 lists.

Inputs can have one to eight axes. `x.matmul(w)` expects one shared matrix shaped `[inputs, outputs]`. `Linear` stores its weights as `[outputs, inputs]`. Both preserve all leading dimensions.

## How do I normalize a sequence?

Each token uses its own last-axis statistics. `LayerNorm` subtracts the mean and divides by the square root of the population variance plus `eps`. `RMSNorm` uses the mean square without centering.

```js
import * as nv from "nuvec";

const x = nv.array([[[1, 3], [3, 1]]]);
const branch = new nv.nn.Sequential(
  new nv.nn.LayerNorm(),
  new nv.nn.Linear([[1, 0], [0, 1]]),
);
const y = x.add(branch.forward(x));
console.log(y.shape); // [1, 2, 2]
const output = await y.eval({ device: "gpu" });
```

The addition keeps the original input as a residual connection. Use `new nv.nn.LayerNorm(weight, bias, eps)` or `new nv.nn.RMSNorm(weight, eps)` for saved parameters. Scale and bias are optional vectors with one value per feature. Both layers default to `eps = 1e-5`.

CPU, WebGPU and Node Metal support both layers. The Node CUDA build accepts RMSNorm only. For GPU execution, use a positive, normal float32 epsilon and pass saved vectors directly. WebGPU dispatches one workgroup per row, so split large batches if the row count exceeds the adapter limit.

## How do I avoid downloading the CPU runtime for WebGPU?

Import `nuvec/lazy` in your browser app. You can load Safetensors, build a model and run it on WebGPU without downloading the CPU evaluator or autodiff code.

```js
import * as nv from "nuvec/lazy";

const x = nv.array([[1, 2], [3, 4]]);
const y = x.matmul([[2], [1]]).add([1]);
console.log(await y.eval({ device: "gpu" })); // Float32Array [5, 11]
```

- `await y.eval()` loads the CPU runtime for pending computation. Inputs and completed results return an independent copy without starting a worker.
- Call `await nv.ready()` before taking gradients or reading computed results synchronously with `evalSync()`, `item()` or `toList()`.
- Use `nuvec` for immediate synchronous access. Importing it anywhere on the same page prepares the CPU runtime. Node.js loads the binary on demand with either import.

## How do I run causal attention?

Use `[batch, heads, length, width]` tensors. Here two query heads share one key/value head. With uniform scores, the first query averages the first two values and the last query averages all three.

```js
import * as nv from "nuvec";

const q = nv.array([0, 0, 0, 0], [1, 2, 2, 1]);
const k = nv.array([0, 0, 0], [1, 1, 3, 1]);
const v = nv.array([2, 4, 12], [1, 1, 3, 1]);
const y = nv.scaledDotProductAttention(q, k, v, { causal: true });
console.log(await y.eval()); // Float32Array [3, 6, 3, 6]
```

The query head count must be a multiple of the key/value head count. The default scale is `1 / Math.sqrt(q.shape[3])`. Causal attention aligns the sequence ends. Queries before the first key return zeros. The output uses the query shape with the value width.

For GPU inference, use stored keys and values, reuse a single tensor, or project the same input three ways as shown below. Use CPU for gradients and for projections of different inputs. The 64 MiB graph limit includes one score per query and key in each head.

WebGPU accepts up to 2,048 keys per head. Node Metal supports different query and value widths. Node CUDA requires matching widths of 64, 128 or 256 and at least as many keys as queries for causal attention.

### Can I run a single query against a longer history on WebGPU?

Yes. Pass just the current query and the full key and value history. With three equal scores, each head returns the mean of the three values.

```js
import * as nv from "nuvec";

const q = nv.array([0, 0], [1, 2, 1, 1]);
const k = nv.array([0, 0, 0], [1, 1, 3, 1]);
const v = nv.array([2, 4, 12], [1, 1, 3, 1]);
const y = nv.scaledDotProductAttention(q, k, v, { causal: true });
console.log(await y.eval({ device: "gpu" })); // Float32Array [6, 6]
```

Your app supplies the history for this operation. [Language generation](#stream-a-local-completion) manages its own cache.

## How do I split and merge attention heads?

Project the same input into queries, keys and values. This development example uses two query heads and one shared key/value head. Its one-channel heads run on WebGPU, Node Metal or CPU. Node CUDA needs 64, 128 or 256 channels per head.

```js
import * as nv from "nuvec";

const x = nv.array([1, 2, 3, 1, 1, 0], [1, 3, 2]);
const project = (weights, heads) =>
  x.matmul(weights).reshape([1, 3, heads, 1]).transpose([0, 2, 1, 3]);
const q = project([[1, 1], [1, -1]], 2);
const k = project([[0], [1]], 1);
const v = project([[1], [0]], 1);
const y = nv.scaledDotProductAttention(q, k, v, { causal: true });
const out = x.add(y.transpose([0, 2, 1, 3]).reshape(x.shape));
console.log(out.shape); // [1, 3, 2]
await out.eval({ device: "gpu" });
```

For grouped-query attention, give K and V the same number of heads and keep the width of each head equal across Q, K and V. With four query heads and two KV heads, queries 0–1 share the first KV head and queries 2–3 share the second.

Development builds combine three `matmul` or `Linear` projections of the same input into one GPU product. With 64 channels per head, the example ratio needs 512 output columns per token. Reuse weights and a `withDevice` scope to avoid repacking them.

The second transpose restores token order before the residual addition. `reshape` preserves element count and can infer one dimension marked `-1`. `transpose()` reverses all axes. A permutation must list each axis once, with `-1` referring to the last axis. Both operations are lazy and differentiable. Use `await out.eval()` to run the same graph on CPU.

## How do I cache attention keys and values?

Create one cache per layer inside a GPU scope. Pass only the new tokens as float32 tensors shaped `[batch, heads, tokens, width]`. The cache appends keys and values, applies causal attention and returns a tensor with the query shape.

```js
import * as nv from "nuvec";

await nv.withDevice("gpu", async (device) => {
  const cache = new nv.nn.AttentionCache(128, device);
  const head = (value) => nv.array(new Float32Array(64).fill(value), [1, 1, 1, 64]);
  const q = head(0), k = head(0);
  await cache.attend(q, k, head(2));
  const y = await cache.attend(q, k, head(6));
  console.log(y.evalSync()[0]); // 4, the mean of both visible values
});
```

Await each update. Use `cache.length` as the next rotary offset. Call `cache.truncate(length)` to discard a suffix or `cache.clear()` to reuse the allocation with the same layout. To cancel, pass `{ signal }` as the fourth argument. A cancelled update leaves the length unchanged. Open a new scope after cancelling in-flight work.

WebGPU supports up to 2,048 tokens. Native Node builds use Metal or CUDA. CUDA accepts widths 64, 128 and 256. Allow `8 × batch × KV heads × capacity × width` bytes per layer, up to 64 MiB total for keys and values per scope. The scope releases the buffers when its callback ends.

### Can I project and rotate tokens on the GPU?

Yes. Project the same input three ways and pass the lazy results directly to `attend`. Use `x.matmul(w)` for weights shaped `[inputs, outputs]`. For `[outputs, inputs]`, create `const layer = new nv.nn.Linear(w)` and call `layer.forward(x)`. Nuvec packs the projections together on first use. Keep the weights outside the token loop. WebGPU on Apple GPUs selects a smaller tile for dense projections with up to eight rows (batch size × token count). Pass the full prompt together, then append only new tokens.

For rotary encoding, rotate queries and keys with the same settings and set the offset to `cache.length`.

Pass an optional `output` layer to combine the heads and project them on the GPU. Its input width must equal the query head count times the head width. Only the final `[batch, tokens, outputs]` tensor returns to JavaScript. Omit `output` to get separate heads or to use already materialized heads.

For pre-normalized attention, call `norm.forward(x)` once and share the result across all three projections. Pass the original `x` as `residual` to add it before readback. Its shape must match the output exactly. For attention without RMSNorm, project `x` directly.

```js
import * as nv from "nuvec";

const weight = (heads, phase) => nv.array(
  Float32Array.from({ length: 8 * heads * 64 }, (_, i) => Math.sin(i + phase) / 8),
  [8, heads * 64],
);
const wq = weight(4, 0), wk = weight(2, 1), wv = weight(2, 2);
const norm = new nv.nn.RMSNorm();
const output = new nv.nn.Linear(weight(4, 3)); // 4 × 64 inputs, 8 outputs
const linear = (rows, cols, phase) => new nv.nn.Linear(nv.array(
  Float32Array.from({ length: rows * cols }, (_, i) => Math.cos(i + phase) / 8),
  [rows, cols],
));
const feedForward = {
  norm: new nv.nn.RMSNorm(),
  gate: linear(16, 8, 4),
  up: linear(16, 8, 5),
  down: linear(8, 16, 6),
};

await nv.withDevice("gpu", async (device) => {
  const cache = new nv.nn.AttentionCache(128, device);
  for (const n of [3, 1]) { // Three prompt tokens, then one new token.
    const x = nv.array(new Float32Array(n * 8).fill(1), [1, n, 8]);
    const z = norm.forward(x);
    const project = (w, heads) =>
      z.matmul(w).reshape([1, n, heads, 64]).transpose([0, 2, 1, 3]);
    const positions = { offset: cache.length };
    const q = nv.rope(project(wq, 4), positions);
    const k = nv.rope(project(wk, 2), positions);
    const y = await cache.attend(q, k, project(wv, 2), { output, residual: x, feedForward });
    console.log(cache.length, y.shape); // 3 [1, 3, 8], then 4 [1, 1, 8]
  }
});
```

Pass `feedForward` to complete a decoder block with one GPU readback. Nuvec adds the attention output to `x`, applies RMSNorm, SwiGLU and the down projection, then adds the attention sum again. Read the returned tensor with `await y.eval()` for a flat copy or pass it directly to the next layer. Omit `feedForward` to return the attention sum. If the combined graph exceeds the device limits, evaluate the two halves separately.

Use one cache per layer. Keep the batch size and head layout fixed as token counts change. Attention and SwiGLU share a pool of up to 32 execution plans within 64 MiB per GPU scope. Key and value buffers have a separate budget. Evicting a plan preserves token history.

## How do I apply rotary positions?

Use `nv.rope` after splitting attention heads. It rotates the last axis in pairs and advances the position along the token axis. The default pairs the two halves. Use `traditional: true` for adjacent pairs. Match the frequency base to the checkpoint.

```js
import * as nv from "nuvec";

const x = nv.array([1, 2, 3, 4], [1, 2, 2]);
const project = (phase) => {
  const w = Float32Array.from({ length: 128 }, (_, i) => Math.sin(i + phase));
  return x.matmul(nv.array(w, [2, 64]))
    .reshape([1, 2, 1, 64]).transpose([0, 2, 1, 3]);
};
const positions = { offset: 0, base: 10000 };
const q = nv.rope(project(0), positions);
const k = nv.rope(project(1), positions);
const v = project(2);
const y = nv.scaledDotProductAttention(q, k, v, { causal: true });
console.log((await y.eval({ device: "gpu" })).length); // 128
```

On GPU, use three projections of the same input and identical rotation settings for queries and keys. Leave values unchanged. The packed block reads back only the final result. For standalone rotation or gradients, use CPU. Inputs need an even width and 1–65,536 tokens. Positions must stay below 2²⁴. WebGPU attention accepts up to 2,048 keys.

## How do I add a transformer feed-forward layer?

Normalize each token, expand its features, apply GELU and project back to the original width. Add the input as a residual. This example uses small weights so you can check the output.

```js
import * as nv from "nuvec";

const x = nv.array([[[1, 3], [3, 1]]]);
const ff = new nv.nn.Sequential(
  new nv.nn.LayerNorm(),
  new nv.nn.Linear([[1, 0], [0, 1], [-1, 0], [0, -1]]),
  new nv.nn.GELU(),
  new nv.nn.Linear([[1, 0, -1, 0], [0, 1, 0, -1]])
);
const y = x.add(ff.forward(x));
console.log(await y.eval({ device: "gpu" })); // approximately [0, 4, 4, 0]
```

For a full block, use the attention output from the previous example as `x` before calling `eval`. WebGPU applies GELU as it writes the first projection. Use WebGPU or Node Metal for this LayerNorm example.

## How do I use SwiGLU?

In development builds, `nv.swiglu(gate, up)` multiplies `SiLU(gate)` by `up`. Both tensors must have the same shape. For GPU execution, project the same input twice using `matmul` or `nn.Linear`. Put any bias inside the linear layer.

```js
import * as nv from "nuvec";

const x = nv.array([[1, -2]]);
const gate = x.matmul([[1, 0], [0, 1]]);
const up = x.matmul([[2, 0], [0, 1]]);
const hidden = nv.swiglu(gate, up);
const y = x.add(hidden.matmul([[1, 0], [0, 1]]));
console.log(await y.eval({ device: "gpu" })); // approximately [2.462, -1.523]
```

Use `await y.eval()` for CPU execution. CPU gradients work for both inputs. WebGPU combines both projections and applies the gate before writing the hidden tensor.

For repeated inference, create the gate, up and down layers once outside the token loop. Run the loop inside one `nv.withDevice("gpu", ...)` callback. WebGPU and native Node can then reuse packed weights across alternating layers. Recreating tensors from the same numbers forces fresh uploads.

## Fit a dense layer

Fit `y = x + 1` by updating a weight and bias together. Pass their argument positions to `valueAndGrad` to compute both derivatives in one CPU pass.

```js
import * as nv from "nuvec";

const x = nv.array([[0], [2]]);
const target = nv.array([[1], [3]]);
const loss = (w, b) => nv.nn.mseLoss(new nv.nn.Linear(w, b).forward(x), target);

let w = nv.array([[0]]);
let b = nv.array([0]);
const step = nv.valueAndGrad(loss, [0, 1]);
for (let i = 0; i < 100; i++) {
  const [, [dw, db]] = step(w, b);
  w = w.subtract(dw.multiply(0.125)).materialize();
  b = b.subtract(db.multiply(0.125)).materialize();
}
console.log(loss(w, b).item() < 1e-8); // true
```

Call `materialize()` after each update to keep the current values and shape without retaining earlier steps. It runs synchronously on CPU. For long training loops in a browser, use a worker.

`grad` and `valueAndGrad` default to the first argument. An index such as `1` returns a single gradient. A list such as `[1, 0]` returns gradients in that order. Indices must be distinct. Unused arguments get zero gradients.

`mseLoss` averages squared differences across all elements and requires matching shapes. `mean()` and `sum()` reduce an entire tensor to a scalar. Elementwise `add`, `subtract`, `multiply` and `divide` accept equal shapes, scalars or a matching row vector.

## Save Safetensors weights

After fitting the layer, save its parameters as a `Uint8Array`. The shape of `weight` stays `[outputs, inputs]`.

```js
const bytes = nv.saveSafetensors(new Map([["weight", w], ["bias", b]]));
const saved = nv.loadSafetensors(bytes);
const restored = nv.nn.Linear.fromWeights(saved);
console.log(restored.forward(x).toList());
```

Saving evaluates lazy tensors synchronously on CPU. Both operations use the limits below and exchange named tensors only. Store the model architecture and any file metadata separately.

## Load Safetensors weights

This example loads a file containing `weight` shaped `[1, 2]` and `bias` shaped `[1]`.

```js
import * as nv from "nuvec";

const response = await fetch("/layer.safetensors");
const weights = await nv.loadSafetensors(response);
const layer = nv.nn.Linear.fromWeights(weights);
const output = await layer.forward(nv.array([[1, 2], [3, 4]])).eval();
```

For a model with multiple layers, `nv.nn.Linear.fromWeights(weights, "encoder.fc")` reads `encoder.fc.weight` and optional `encoder.fc.bias`. It reuses the tensors and reports the missing key if the weight is absent.

The loader returns a `Map` of independent tensors. It accepts nonempty F32 tensors with zero to eight axes, up to 4,096 tensors, a 1 MiB header and a 64 MiB file.

With an unread `Response`, Nuvec validates the header and streams weights into their final buffers. It skips alignment padding and checks the decoded size, even with compression. Partial responses and extra or missing bytes fail. To cancel a download, pass an `AbortSignal` to `fetch`.

For bytes already in memory, `nv.loadSafetensors(bytes)` takes a `Uint8Array` and returns the map synchronously. Only load weights from a trusted source.

## Run a four-bit linear layer

Choose one image or inspect mistakes across the test set. [Try a two-layer digit classifier](https://hupe1980.github.io/nuvec/docs/javascript/#run-a-four-bit-digit-classifier) on Wasm CPU or WebGPU and inspect its mistakes.

Export a float32 Rust layer with `QuantizedLinear::from_linear(&linear).save_weights(path)?`. JavaScript loads the packed words directly. An invalid format leaves the response unread so you can retry. The input width must match the layer and be divisible by 64.

```js
import * as nv from "nuvec";

const response = await fetch("/linear.safetensors");
const format = Object.freeze({ bits: 4, groupSize: 64 });
const layer = await nv.nn.QuantizedLinear.fromResponse(response, format);
// With a Uint8Array, use new nv.nn.QuantizedLinear(bytes, format).
const x = nv.array(new Float32Array(1024).fill(1), [1, 1024]);
const values = await layer.forward(x).eval({ device: "gpu" });
```

### Load several packed layers from one file

Save a Rust module containing up to 32 `QuantizedLinear` layers with `model.save_weights(path)?`. Each layer needs a distinct name. Use the exact dotted prefix for nested layers. The file stores parameters. Your code chooses the layer order and activation.

```js
import * as nv from "nuvec";

const layers = await nv.nn.QuantizedLinear.loadMany(
  await fetch("/model.safetensors"), { bits: 4, groupSize: 64 }
);
const up = layers.get("up");
const down = layers.get("down");
if (!up || !down) throw new Error("Expected up and down layers");

const model = new nv.nn.Sequential(up, new nv.nn.GELU(), down);
const x = nv.array(new Float32Array(64).fill(1), [1, 64]);
const scores = await model.forward(x).eval({ device: "gpu" });
```

This example expects 64 input features and matching hidden widths. With a `Uint8Array`, `loadMany` returns the map synchronously. If a field is invalid, check the layer and field in the error. A failed load returns no partial model. Fetch a fresh response before retrying a consumed stream. Each projection can apply ReLU or error-function GELU after its optional bias. WebGPU copies only the final result back to JavaScript.

Use browser WebGPU or set `device: "cpu"` for Wasm in browsers and Node.js. Start with a materialized float32 array. Packed networks support ReLU or GELU after each layer and an optional final softmax. Evaluate before applying other operations. Native Node GPUs do not accept packed layers.

For a layer with `k` inputs and `n` outputs, the file contains U32 `weight` of shape `[n, k/8]` (low nibble first), F32 `scales` and `biases` of shape `[n, k/64]`, and optional F32 `bias` of shape `[n]`. Each group uses `code * scale + offset`, where `biases` stores the offsets. The loader accepts the Rust exporter’s `format="mlx"` marker. Other optional metadata keys are `bits="4"`, `group_size="64"` and `mode="affine"`. The same 64 MiB file limit applies.

## Reuse weights on WebGPU

Create layers once and await each evaluation inside one device scope. Plain dense and four-bit layers can reuse unchanged weights when the batch size or activation changes. Keep each layer in the same position. A new scope uploads its own weights on the first call.

```js
import * as nv from "nuvec/lazy";

const layer = new nv.nn.Linear([[2, 1]], [1]);
await nv.withDevice("gpu", async device => {
  console.log(device.backend);
  for (const batch of [[[1, 2]], [[3, 4], [5, 6]]]) {
    const y = layer.forward(nv.array(batch));
    console.log(await y.eval({ device })); // [5], then [11, 17]
  }
});
```

`device.backend` identifies the selected implementation. Await `eval` to check that the work completed.
If the adapter is unavailable or the graph raises `unsupported_graph`, retry with
`await y.eval({ device: "cpu" })`. Fix mismatched shapes (`shape`), invalid weight
fields (`invalid_tensor`) and vector losses (`non_scalar_loss`) before retrying.

For wide float32 layers with one to four input rows, WebGPU can split each dot product across several threads. Selection is automatic. Different summation orders can change the last few digits. Compare with a tolerance.

WebGPU permits one active scope. It expires when the callback finishes. Use `"cpu"` to reuse a CPU worker. To cancel, pass `{ device, signal }` to `eval` and open a fresh scope before retrying. Native work already submitted finishes before the promise rejects.

Deploy the workers and `.wasm` file from the same build and origin. Use HTTPS or loopback and serve `.wasm` as `application/wasm` without redirects. Enable Brotli or gzip for both JavaScript and Wasm. Vite resolves the assets automatically.

Allow same-origin requests under `connect-src`, Wasm compilation under `script-src` and same-origin and blob workers under `worker-src`.

Synchronous CPU graphs allow up to 16,777,216 multiply-adds. Worker and native calls allow up to 2³⁰ and 64 MiB combined tensor storage. WebGPU includes readback buffers and padded work in its limits. Split large inputs along independent batch boundaries.

## Run on Metal or CUDA in Node.js

The npm package runs on CPU in Node.js. Metal and CUDA require a separate native Node build. Use `nv.withDevice("gpu", ...)` to run multiple batches with the same model. Browser GPU calls always use WebGPU.
