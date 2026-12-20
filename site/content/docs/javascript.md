+++
title = "JavaScript and TypeScript"
description = "Run Qwen3 locally in a browser with WebGPU, load four-bit Safetensors weights and differentiate arrays in JavaScript or TypeScript with nuvec."
weight = 12
[extra]
group = "Start"
+++

Use ES modules in Node.js 24+ or a browser with WebAssembly SIMD. The [npm package](https://www.npmjs.com/package/nuvec) runs CPU operations through Rust compiled to Wasm. For browser WebGPU inference, [load the CPU runtime on demand](#how-do-i-avoid-downloading-the-cpu-runtime-for-webgpu) with `nuvec/lazy`.

## Run Qwen3 in a browser

The example uses `loadDecoder` from `nuvec/lm` for greedy WebGPU generation. It supplies the stop token and file digests in [checkpoint.js](https://github.com/hupe1980/nuvec/blob/main/javascript/examples/qwen3/checkpoint.js). Download `model.safetensors` and `tokenizer.json` from either [Qwen3-0.6B-4bit](https://huggingface.co/mlx-community/Qwen3-0.6B-4bit/tree/73e3e38d981303bc594367cd910ea6eb48349da8) or [Qwen3-0.6B-Base-4bit](https://huggingface.co/mlx-community/Qwen3-0.6B-Base-4bit/tree/f493c65c2f0ff5a5fe37cc435cf8e2f1b6e72cf7). Nuvec checks both files and processes the prompt locally.

For a [complete Vite example](https://github.com/hupe1980/nuvec/tree/main/javascript/examples/qwen3), copy `index.html`, `main.js` and `checkpoint.js` into a Vite project with `nuvec` installed. It supports cancellation and reuses the loaded model. For a single completion, start with this file picker.

```html
<label>Qwen3 weights and tokenizer <input id="files" type="file" multiple></label>
<output id="answer" aria-live="polite"></output>
```

Keep the trusted descriptor with your application. Never derive the expected hashes from user-selected files. Select both files together. This example asks for a single token so you can check the result.

```js
import { loadDecoder } from "nuvec/lm";
import { identify } from "./checkpoint.js";

const picker = document.querySelector("#files");
const answer = document.querySelector("#answer");
picker.onchange = async () => {
  const files = Array.from(picker.files);
  picker.disabled = true;
  answer.textContent = "Loading Qwen3…";
  let model;
  try {
    const weights = files.find(f => f.name === "model.safetensors");
    model = await loadDecoder({
      checkpoint: identify(weights),
      weights,
      tokenizer: files.find(f => f.name === "tokenizer.json"),
    });
    const result = await model.generate("The capital of France is", { maxTokens: 1 });
    answer.textContent = result.text.trim(); // Paris
  } catch (error) {
    answer.textContent = error.message;
  } finally {
    model?.dispose();
    picker.disabled = false;
  }
};
```

Serve over HTTPS or localhost. Allow module workers and serve Wasm as `application/wasm`. Allow up to 499 MB for GPU buffers plus browser and tokenizer memory. `model.residentBytes` reports persistent buffers. Each request reserves another 224 KiB per evaluated position for its key and value cache. The two local files total about 347 MB.

### Which checkpoints work?

Use either linked snapshot. The example uses file size to select a candidate, then verifies the header, tokenizer and weight digests. To switch, select both files again. The example releases the previous model before loading another. The decoder expects tied embeddings, RMS-normalized queries and keys, 128-wide heads, rotary base 1,000,000 and affine four-bit weights in groups of 64. File extensions alone cannot establish compatibility.

### Stream a completion

For multiple prompts, load the model once and await each call. Inside the example’s `try` block, replace the single-token request and output assignment with the following.

```js
answer.textContent = "";
const result = await model.generate("The capital of France is", {
  maxTokens: 16,
  onText(chunk) { answer.append(chunk); },
});
```

`onText` receives complete characters. The result contains the same text in `result.text` and the generated IDs in `result.tokens`. Keep the callback synchronous.

Pass the whole prompt to `generate`. The worker balances the last two chunks automatically and keeps intermediate results on the GPU. Keep the model loaded to reuse weights and GPU bindings. Each call starts a new history.

Use a raw prompt of up to 4,096 UTF-8 bytes. The limit is `promptTokens + maxTokens - 1 ≤ 512`. For example, 128 requested tokens leave room for a 385-token prompt. The default is 16 new tokens.

Pass an `AbortSignal` as `signal` to cancel loading or generation. Cancelling active work or throwing inside `onText` closes the worker. Reload the model to continue. A context error leaves it open for a shorter prompt.

## How do I run a Metal-trained layer in the browser?

[Draw a digit](../../#adapter) with a mouse, touch or the keyboard and select **Read my digit**. The preview shows the 8×8 input both models receive. The sketch stays in your tab.

Select **Test 1,797 digits** to compare predictions on handwriting from 13 writers excluded from training. The test data loads only for this comparison. The accuracy figures exclude your drawings.

The baseline picks the closest average digit by squared distance. Rust fits a rank-six update on Metal using 3,823 training images. The two models use the same 64 inputs and ten output scores. `fuse()` folds the update into one float32 linear layer. Python and JavaScript read the resulting `adapted.safetensors` unchanged.

From the repository root, run `just site-serve` with npm, just and Zola installed. The site includes both weight files. To retrain on an Apple Silicon Mac with Metal available, run the [Rust example](https://github.com/hupe1980/nuvec/tree/main/site/demo) and check every input in Python with uv.

```sh
(cd site/demo && cargo run --locked)
uv run --python 3.13 site/demo/verify.py
```

In a browser app, serve `adapted.safetensors` and `test.bin` next to your module. Each record contains 64 pixel counts followed by the true digit. Only the pixels go into the model. Set `device` to `"gpu"` for WebGPU or `"cpu"` for Wasm.

```js
import * as nv from "nuvec/lazy";

const file = await fetch(new URL("./adapted.safetensors", import.meta.url));
const state = await nv.loadSafetensors(file);
const layer = nv.nn.Linear.fromWeights(state);
const test = await fetch(new URL("./test.bin", import.meta.url));
if (!test.ok) throw Error("Could not load the digits");
const row = new Uint8Array(await test.arrayBuffer(), 0, 65);
const input = nv.array([Array.from(row.subarray(0, 64), v => v / 16)]);
const scores = await layer.forward(input).eval({ device: "gpu" });
console.log(scores.indexOf(Math.max(...scores)), row[64]); // prediction and label
```

## How do I use arrays and gradients in JavaScript?

```sh
npm install nuvec
```

```js
import * as nv from "nuvec";

const x = nv.array([1, 2, 3]);
const [value, gradient] = nv.valueAndGrad(a => a.multiply(a).sum())(x);
console.log(value.item(), gradient.toList()); // 14 [2, 4, 6]
```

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

GPU graphs can combine up to 32 stages including matrix products, Linear layers, normalization and attention with residual additions. GPU projections support ReLU and GELU. Unsupported expressions and unavailable devices raise errors. Use CPU for gradients and standalone softmax.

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

- `await y.eval()` loads the CPU runtime on first use.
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

Your app supplies the history for this operation. [Qwen3 generation](#run-qwen3-in-a-browser) manages its own cache.

## How do I split and merge attention heads?

Project the same input into queries, keys and values. Split the feature dimension with `reshape`, then move heads before tokens with `transpose`.

```js
import * as nv from "nuvec";

const x = nv.array([1, 2, 3, 1, 1, 0], [1, 3, 2]);
const project = w => x.matmul(w).reshape([1, -1, 2, 1]).transpose([0, 2, 1, 3]);
const q = project([[1, 1], [1, -1]]);
const k = project([[0, 1], [1, 0]]);
const v = project([[1, 0], [0, 1]]);
const y = nv.scaledDotProductAttention(q, k, v, { causal: true });
const out = x.add(y.transpose([0, 2, 1, 3]).reshape(x.shape));
console.log(out.shape); // [1, 3, 2]
await out.eval({ device: "gpu" });
```

Nuvec combines equal-width `matmul` or `Linear` projections with matching head layouts into one GPU product. For biased projections, pass the bias to `Linear`. Reuse the weights and a `withDevice` scope across calls to avoid repacking them.

The second transpose restores token order before the residual addition. `reshape` preserves element count and can infer one dimension marked `-1`. `transpose()` reverses all axes. A permutation must list each axis once, with `-1` referring to the last axis. Both operations are lazy and differentiable. Use `await out.eval()` to run the same graph on CPU.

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

## Run a four-bit digit classifier

Choose one image to compare its label with the prediction, or test all 1,797 digits from 13 writers excluded from training. Use **Next mistake** to inspect errors. The model and test set load only after you select a device.

{% include "partials/packed.html" %}

The [Rust example](https://github.com/hupe1980/nuvec/blob/main/site/demo/examples/packed.rs) trains on 3,823 images using CPU. It exports two four-bit linear layers in Safetensors format. Each 8×8 digit becomes 64 inputs. ReLU separates the hidden layer from the ten output scores. The highest score selects the digit.

Run `just site-serve` from the repository root to try the included weights. To retrain, run `cd site/demo && cargo run --locked --example packed`, then rebuild the site to refresh file integrity checks.

Digits by E. Alpaydin and C. Kaynak, [UCI](https://doi.org/10.24432/C50P49), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Images were repacked for browser use.

## Run a four-bit linear layer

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

### Chain two packed layers

Serve `classifier.safetensors` next to your page. The file contains two named layers. Each input row holds 64 pixel values between zero and one. A blank digit is enough to check the output shape.

```js
import * as nv from "nuvec/lazy";

const response = await fetch("./classifier.safetensors");
if (!response.ok) throw new Error("Cannot load classifier");
const layers = await nv.nn.QuantizedLinear.loadMany(response, { bits: 4, groupSize: 64 });
const hidden = layers.get("hidden");
const digits = layers.get("digits");
if (!hidden || !digits) throw new Error("Expected hidden and digits layers");
const model = new nv.nn.Sequential(hidden, new nv.nn.ReLU(), digits);
const x = nv.array(new Float32Array(64), [1, 64]);
const scores = await model.forward(x).eval({ device: "cpu" });
console.log(scores.length); // 10
```

Set `device: "gpu"` in the browser to run the chain on WebGPU with one final readback. The [live example](#run-a-four-bit-digit-classifier) checks the model against its build-time hash.

Use browser WebGPU or set `device: "cpu"` for Wasm in browsers and Node.js. Start with a materialized float32 array. Packed networks are inference-only. Evaluate the result before using other operations. Native Node GPUs do not accept packed layers.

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

See [how JavaScript calls Rust](@/docs/architecture.md#how-does-javascript-use-rust) and [how to measure a completed projection](@/docs/benchmarks.md#how-do-i-compare-browser-projections).
