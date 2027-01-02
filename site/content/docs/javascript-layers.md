+++
title = "Transformer layers in JavaScript"
description = "Build transformer layers with nuvec on WebGPU, Metal, CUDA or Wasm: residuals, normalization, causal attention, key and value caches, rotary positions and SwiGLU."
weight = 13
[extra]
group = "Start"
+++

These are the building blocks of a transformer for your own models. To run a finished language model, use [`nuvec/lm`](@/docs/javascript.md#how-do-i-run-a-language-model-in-node-js). Each example runs on the CPU with `eval()` and on a GPU with `eval({ device: "gpu" })`.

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

Either operand order works. The skip must reuse the projection's input tensor; recreating `x` from the same numbers makes a different tensor. Apply bias before the skip. Place `relu()` before or after the addition to choose what it clips.

## Can I reshape between GPU layers?

Yes. `reshape` regroups consecutive features between matrix products without a copy, and a stored 2D weight can be transposed inside `matmul` or `Linear`.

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

`Linear` applies one weight matrix to the last axis, so one call processes every token of `[batch, length, features]`.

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

For large inputs, pass a flat `Float32Array` and a shape: `nv.array(buffer, [batch, length, features])`. `await y.eval()` returns a flat row-major result. `toList()` builds nested arrays on CPU and refuses more than 1,048,576 lists.

Inputs have one to eight axes. `x.matmul(w)` takes `w` as `[inputs, outputs]`; `Linear` stores `[outputs, inputs]`. Both keep the leading dimensions.

## How do I normalize a sequence?

Both layers normalize each token over its last axis. `LayerNorm` subtracts the mean and divides by the square root of the population variance plus `eps`. `RMSNorm` divides by the root mean square without centering.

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

For saved parameters, use `new nv.nn.LayerNorm(weight, bias, eps)` or `new nv.nn.RMSNorm(weight, eps)`. Weight and bias are optional per-feature vectors; `eps` defaults to `1e-5`.

Both run on the CPU, WebGPU, Metal and CUDA. On GPU, `eps` must be a positive normal float32. WebGPU dispatches one workgroup per row, so split batches with more rows than the adapter allows.

## How do I run causal attention?

Pass `[batch, heads, length, width]` tensors to `nv.scaledDotProductAttention`. Here two query heads share one key/value head; with uniform scores the first query averages the first two values and the last query all three.

```js
import * as nv from "nuvec";

const q = nv.array([0, 0, 0, 0], [1, 2, 2, 1]);
const k = nv.array([0, 0, 0], [1, 1, 3, 1]);
const v = nv.array([2, 4, 12], [1, 1, 3, 1]);
const y = nv.scaledDotProductAttention(q, k, v, { causal: true });
console.log(await y.eval()); // Float32Array [3, 6, 3, 6]
```

The query head count must be a multiple of the key/value head count. The scale defaults to `1 / Math.sqrt(q.shape[3])`. Causal masking aligns the sequence ends; queries before the first key return zeros. The output has the query shape with the value width.

On GPU, Q, K and V must be stored tensors, one shared tensor, or three projections of the same input (below). Projections of different inputs and gradients run on CPU. The 64 MiB graph limit counts one score per query and key in each head.

| Backend | Limits |
|---|---|
| WebGPU | Up to 2,048 keys per head |
| Node Metal | Query and value widths may differ |
| Node CUDA | Fastest at equal widths of 64, 128 or 256 |

### Can I run a single query against a longer history on WebGPU?

Yes. Pass the current query and the full key and value history. With three equal scores, each head returns the mean of the three values.

```js
import * as nv from "nuvec";

const q = nv.array([0, 0], [1, 2, 1, 1]);
const k = nv.array([0, 0, 0], [1, 1, 3, 1]);
const v = nv.array([2, 4, 12], [1, 1, 3, 1]);
const y = nv.scaledDotProductAttention(q, k, v, { causal: true });
console.log(await y.eval({ device: "gpu" })); // Float32Array [6, 6]
```

Your app keeps the history here, or uses an [`AttentionCache`](#how-do-i-cache-attention-keys-and-values). [Qwen3 generation](@/docs/javascript.md#run-qwen3-in-a-browser) manages its own cache.

## How do I split and merge attention heads?

Project the same input into queries, keys and values, then reshape and transpose to `[batch, heads, tokens, width]`. This example has two query heads and one shared key/value head of one channel each, which runs on WebGPU, Node Metal, Node CUDA or CPU.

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

For grouped-query attention, give K and V the same head count and keep the head width equal across Q, K and V. With four query heads and two KV heads, queries 0–1 share the first KV head and queries 2–3 the second.

Nuvec fuses three `matmul` or `Linear` projections of the same input into one GPU product. Reuse the weights and one `withDevice` scope to avoid repacking them.

The second transpose restores token order before the residual addition. `reshape` keeps the element count and infers one `-1` dimension. `transpose()` reverses all axes; a permutation lists each axis once, with `-1` for the last. Both are lazy and differentiable. `await out.eval()` runs the same graph on CPU.

## How do I cache attention keys and values?

Create one `nv.nn.AttentionCache` per layer inside a GPU scope and pass only the new tokens as float32 `[batch, heads, tokens, width]` tensors. The cache appends keys and values, applies causal attention and returns a tensor with the query shape.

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

Await each update. `cache.length` is the next rotary offset; `cache.truncate(length)` discards a suffix; `cache.clear()` starts a new request with the same buffers. To cancel, pass `{ signal }` in the fourth argument; a cancelled update leaves the length unchanged, and the next work needs a new scope. A rejected append also leaves the prefix intact.

Keys and values take `8 × batch × KV heads × capacity × width` bytes per layer, up to 64 MiB per scope; the scope releases them when its callback ends. WebGPU holds up to 2,048 tokens. Node CUDA accepts widths 64, 128 and 256.

### Can I project and rotate tokens on the GPU?

Yes. Pass three lazy projections of the same input, rotated with `nv.rope`, directly to `attend`. Use `x.matmul(w)` for `[inputs, outputs]` weights or `new nv.nn.Linear(w).forward(x)` for `[outputs, inputs]`. Nuvec packs the projections on first use, so create the weights outside the token loop. Pass the whole prompt at once, then only new tokens.

- `output` merges the heads and projects them on the GPU. Its input width is query heads × head width, and only the `[batch, tokens, outputs]` result returns to JavaScript.
- `residual` adds the original `x` before readback. For pre-normalized attention, project `norm.forward(x)` and pass `x` as the residual.
- `feedForward` completes the decoder block: Nuvec adds the attention output to `x`, applies RMSNorm, SwiGLU and the down projection, and adds the sum again, with one readback.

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

Pass the returned tensor to the next layer or read it with `await y.eval()`. If the combined graph exceeds the device limits, evaluate attention and feed-forward separately. Keep the batch size and head layout fixed across steps. Each GPU scope caches up to 32 execution plans in 64 MiB and evicts the least recently used; the key and value history is unaffected.

## How do I apply rotary positions?

Call `nv.rope` after splitting attention heads. It rotates the last axis in pairs and advances the position along the token axis. By default it pairs the two halves; `traditional: true` pairs adjacent values. Match `base` to the checkpoint.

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

On GPU, rotate queries and keys of three projections of the same input with identical settings and leave values unchanged. Standalone rotation and gradients run on CPU. Inputs need an even width and 1–65,536 tokens; positions stay below 2²⁴.

## How do I add a transformer feed-forward layer?

Normalize each token, expand its features, apply GELU, project back and add the input as a residual.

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

For a full block, feed the attention output in as `x`. WebGPU applies GELU as it writes the first projection. On GPU, this LayerNorm example needs WebGPU or Node Metal.

## How do I use SwiGLU?

`nv.swiglu(gate, up)` multiplies `SiLU(gate)` by `up`; both have the same shape. On GPU, both must be projections (`matmul` or `nn.Linear`) of the same input, with any bias inside the layer.

```js
import * as nv from "nuvec";

const x = nv.array([[1, -2]]);
const gate = x.matmul([[1, 0], [0, 1]]);
const up = x.matmul([[2, 0], [0, 1]]);
const hidden = nv.swiglu(gate, up);
const y = x.add(hidden.matmul([[1, 0], [0, 1]]));
console.log(await y.eval({ device: "gpu" })); // approximately [2.462, -1.523]
```

`await y.eval()` runs on CPU, where gradients flow to both inputs. WebGPU fuses both projections and the gate before writing the hidden tensor.

For repeated inference, create the layers once and run the token loop inside one `nv.withDevice("gpu", ...)` callback so packed weights are reused; tensors recreated from the same numbers upload again.
