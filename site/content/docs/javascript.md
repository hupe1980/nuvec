+++
title = "JavaScript and TypeScript"
description = "Use nuvec from JavaScript and TypeScript: arrays and gradients on Wasm, language and speech models in Node.js on Metal or CUDA, and Qwen3 on WebGPU."
weight = 12
[extra]
group = "Start"
install = "npm install nuvec"
+++

The [`nuvec` npm package](https://www.npmjs.com/package/nuvec) runs lazy arrays and gradients in Node.js 24+ and browsers through Rust compiled to Wasm SIMD, and runs inference graphs on WebGPU in the browser. Use ES modules. It has four entry points:

| Import | Use it for |
|---|---|
| `nuvec` | Arrays, gradients, layers and Safetensors with synchronous CPU reads |
| `nuvec/lazy` | Browser WebGPU inference that [loads the CPU runtime on demand](#how-do-i-avoid-downloading-the-cpu-runtime-for-webgpu) |
| `nuvec/lm` | [Text generation](#how-do-i-run-a-language-model-in-node-js) with any supported model in Node.js, or [four-bit Qwen3](#run-qwen3-in-a-browser) in a browser WebGPU worker |
| `nuvec/speech` | [Speech recognition](#how-do-i-transcribe-speech-in-node-js) with Parakeet or Whisper in Node.js |

[Run a classifier](#run-a-four-bit-digit-classifier) · [Chat in Node.js](#how-do-i-run-a-language-model-in-node-js) · [Stream Qwen3 in a browser](#run-qwen3-in-a-browser) · [Build a neural network](#run-a-neural-network)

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

Use `nv.grad(fn)(x)` for the gradient alone. `nv.array` copies scalars, rectangular nested arrays and flat `Float32Array` buffers. Reading `item()` or `toList()` computes the result synchronously on CPU.

## How do I run a language model in Node.js?

```js
import { load } from "nuvec/lm"; // Node.js

const model = await load("mlx-community/Qwen3-8B-4bit");
const messages = [{ role: "user", content: "Why is the sky blue?" }];
for await (const { text } of model.stream(messages, { maxTokens: 512 })) process.stdout.write(text);
```

`load` takes a directory or a Hugging Face Hub id of any [supported checkpoint](@/docs/llm.md#which-models-are-supported) and runs it on Metal, CUDA or the CPU. The GPU is the default if there is one; `{ device: "cpu" }` chooses the CPU. The first load of a Hub id downloads it into the Hugging Face cache; `onProgress: ({ loaded, total }) => …` reports the bytes and `revision` picks a branch, tag or commit.

- **Prompt:** messages go through the model's chat template, whose variables you set with `{ template: { enable_thinking: false } }`. A string is completed as it is, and a list of token IDs is taken as it is. Messages cannot spell control tokens: `<|im_end|>` in one is read as text.
- **Result:** `stream` yields each piece of text with its `tokens` and the speeds so far; the last piece has a `finishReason`. `generate` takes the same arguments and resolves to the whole answer. Answers to messages keep the model's `reasoning` apart from the text.
- **Tools:** pass JSON schemas as `tools`. Each call arrives whole as a piece's `toolCall`, and `generate` lists them in `toolCalls`, whatever format the model writes. Append the answer's `message` and a `{ role: "tool", content }` per call to continue. `valid` says that the arguments are a complete JSON object; check them against your schema.
- **Structured output:** `schema` makes the text JSON that fits a JSON schema, and `regex` or `grammar` (Lark) constrain it likewise. `toolChoice: "required"`, or a tool's name, makes the model call with arguments that fit; `strict: true` holds the calls it makes on its own to their schemas. Reasoning stays free. [Grammars, cost and limits](@/docs/llm.md#how-do-i-get-output-that-fits-a-schema)
- **Conversations:** a session keeps what the model has read, so that each turn runs only its new part. Create one with `const session = await model.session()` and pass it as `{ session }` with the whole conversation. `cachedTokens` counts what was reused, `session.save(file)` writes it, and `model.session(file)` reads it back.
- **Several requests:** `model.batch()` has the same methods and runs what comes at the same time together; prompts that start alike are read once. `await batch.close()` ends it. [Memory, limits and metrics](@/docs/serving.md)
- **Embeddings:** `await model.embed(texts)` gives one `Float32Array` of length 1 per text, with an embedding checkpoint. [Instructions and limits](@/docs/llm.md#how-do-i-search-my-own-texts)
- **Reranking and classification:** `await model.score(prompts, ["yes", "no"])` gives one `Float32Array` per prompt: how strongly the model expects each answer next. [Prompts and batches](@/docs/llm.md#how-do-i-rerank-passages)
- **Options:** `temperature`, `topP`, `topK`, `minP`, penalties, `logitBias`, `seed` and `stop` mean what they do in mlx-lm. The default is the most likely token and at most 2,048 of them. An unknown option is an error.
- **Stopping:** leave the loop or pass an `AbortSignal` as `signal`. Work runs off the main thread. `model.dispose()` releases the weights after running streams end.

On an M4 Pro, Node.js decodes Qwen3-0.6B-4bit at 410 tokens per second and Qwen3-8B-4bit at 52, as fast as Rust (409 and 52); mlx-lm 0.32.2 reaches 379 and 52. These are medians of eight runs of 256 tokens after a 64-token prompt.

## Run Qwen3 in a browser

Copy `index.html`, `main.js` and `checkpoint.js` from the [Vite example](https://github.com/hupe1980/nuvec/tree/main/javascript/examples/qwen3) into a Vite project with `nuvec` installed. Open it over HTTPS or localhost in a browser with hardware WebGPU and choose **Complete**. The first run downloads the model (347 MB); later visits load it from the browser's storage without a request.

For a single completion in your own page, copy the [checkpoint descriptors](https://github.com/hupe1980/nuvec/blob/main/javascript/examples/qwen3/checkpoint.js). Each one names the files of [Qwen3-0.6B-4bit](https://huggingface.co/mlx-community/Qwen3-0.6B-4bit/tree/73e3e38d981303bc594367cd910ea6eb48349da8) or [Qwen3-0.6B-Base-4bit](https://huggingface.co/mlx-community/Qwen3-0.6B-Base-4bit/tree/f493c65c2f0ff5a5fe37cc435cf8e2f1b6e72cf7) and their expected digests.

```js
import { loadDecoder } from "nuvec/lm";
import { checkpoints } from "./checkpoint.js";

const [checkpoint] = checkpoints;
const { weights, tokenizer } = checkpoint;
const model = await loadDecoder({
  checkpoint, weights, tokenizer,
  onProgress: ({ loaded, total }) => console.log(`${loaded} of ${total} bytes`),
});
const result = await model.generate("The capital of France is", { maxTokens: 1 });
console.log(result.text.trim()); // Paris
model.dispose();
```

Allow module workers and serve Wasm as `application/wasm`. The model keeps 393 MB of GPU buffers (`model.residentBytes`), and each request adds 112 KiB per position for its key and value cache: 59 MB at 512 positions, 470 MB at 4,096. Devices without `shader-f16` take twice that. Add browser and tokenizer memory.

### Where is the model stored?

In the origin's [private file system](https://developer.mozilla.org/en-US/docs/Web/API/File_System_API/Origin_private_file_system), under the digest of its weights. Every load verifies the files; damaged ones are deleted and downloaded again on the next load. List and delete stored models with:

```js
import { deleteModel, listModels } from "nuvec/lm";

for (const { chunksSHA256, bytes } of await listModels()) {
  console.log(chunksSHA256, bytes);
  await deleteModel(chunksSHA256);
}
```

Browsers may evict storage under pressure; call `navigator.storage.persist()` to ask for an exemption. Files from another origin need CORS headers, which Hugging Face sends. `weights` and `tokenizer` also accept `Blob` objects, such as files from an `<input type="file">`, which are not stored.

### How do I reduce startup time?

Keep the model for later prompts. The worker streams the weights in 16 MiB chunks, verifying and uploading as it reads, and returns once every chunk is verified. In the example, **First text** is the wait from `generate()` to the first `onText` callback; longer prompts lengthen it.

### How fast is it?

Qwen3-0.6B with four-bit weights in Chrome 159 on an M4 Pro, next to WebLLM 0.2.89 (`Qwen3-0.6B-q4f16_1-MLC`) and Transformers.js 4.3.2 (`onnx-community/Qwen3-0.6B-ONNX`, `q4f16`) in the same page. Milliseconds until the first token and for each one after it, medians of 5 alternating runs:

| Prompt tokens | Nuvec, first | WebLLM, first | Transformers.js, first | Nuvec, each | WebLLM, each | Transformers.js, each |
|---|---|---|---|---|---|---|
| 5 | 14.7 | 20.5 | 30.4 | 5.0 | 7.9 | 6.9 |
| 137 | 44.0 | 47.9 | 85.4 | 5.4 | 8.5 | 7.8 |
| 522 | 159 | 193 | 265 | 6.6 | 11.2 | 9.6 |
| 1,501 | 476 | 732 | 804 | 8.2 | 17.4 | 12.0 |
| 3,008 | 1,197 | 1,962 | not finished | 10.9 | 27.6 | not finished |

The decoder's tests pass in Chrome 159 and Safari 27.2, with and without `shader-f16`. Prompts run in steps of 256 tokens. Devices with `shader-f16` hold the cache and the weights being multiplied in half precision; sums stay in float32. To repeat the comparison from a source checkout, run `just bench-browser PACKAGE SNAPSHOT`.

### Which checkpoints work?

The two linked snapshots. The decoder expects tied embeddings, RMS-normalized queries and keys, 128-wide heads, rotary base 1,000,000 and affine four-bit weights in groups of 64. Take expected digests from a source you trust, never from the downloaded files.

### Stream a completion

Load the model once and await each call. Each call starts a new history.

```js
answer.textContent = "";
const result = await model.generate("The capital of France is", {
  maxTokens: 16,
  onText(chunk) { answer.append(chunk); },
});
```

`onText` receives complete characters and must be synchronous. The result holds the same text in `result.text` and the generated IDs in `result.tokens`.

### Did the answer reach its limit?

Check `result.finishReason`: `"length"` means the answer used all `maxTokens` and may be cut off; `"eos"` means the model emitted its end token, which is excluded from the text and IDs. `result.promptTokens` counts the input.

### How long can a prompt be?

Up to 32,768 UTF-8 bytes, and `promptTokens + maxTokens - 1 ≤ 4,096`. The key/value cache is allocated for the request's length. `maxTokens` defaults to 16. A token overflow rejects with `code: "context"` plus `promptTokens`, `maxPromptTokens` and `maxTokens`; shorten the prompt by at least `promptTokens - maxPromptTokens` tokens and retry with the same model. The byte check runs first. A request whose cache does not fit in GPU memory rejects with `code: "memory"`, and the model stays loaded.

### How do I stop generation and try another prompt?

Pass a fresh `AbortSignal` to each call and wait for the `cancelled` rejection before the next one. The model stays loaded; GPU work already submitted can finish. Aborting a load through its own `signal` stops the download and discards the worker.

```js
const controller = new AbortController();
stopButton.onclick = () => controller.abort();
try {
  await model.generate(prompt, { signal: controller.signal, onText: appendText });
} catch (error) {
  if (error.code !== "cancelled") throw error;
} finally {
  stopButton.onclick = null;
}
```

Reload the model after a timeout, a worker failure or an exception in `onText`.

## How do I transcribe speech in Node.js?

```js
import { load } from "nuvec/speech"; // Node.js

const model = await load("mlx-community/parakeet-tdt-0.6b-v3");
const { text, words } = await model.transcribe("meeting.wav");
console.log(text, words[0].start);
```

`load` takes a directory or a Hugging Face Hub id of a [Parakeet-TDT or Whisper checkpoint](@/docs/speech.md). `transcribe` takes the path or file URL of a WAV file, or a `Float32Array` of mono samples in −1..1 with `{ sampleRate }` (default 16,000). It runs off the main thread, on the GPU if there is one; `load(source, { device: "cpu" })` chooses the CPU and `{ language: "de" }` sets Whisper's language. `onProgress` and `revision` work as for [language models](#how-do-i-run-a-language-model-in-node-js).

The result has the `text`, its `segments`, `words` and `tokens` with `start` and `end` in seconds, and Whisper's `language`. `model.dispose()` releases the weights.

## How do I run a Metal-trained layer in the browser?

[Draw a digit](../../#adapter) and select **Read my digit**, or **Test 1,797 digits** to compare both models on handwriting from 13 writers excluded from training. The sketch stays in your tab.

The baseline picks the closest average digit. Rust fits a rank-six LoRA update on Metal using 3,823 training images, and `fuse()` folds it into one float32 linear layer with 64 inputs and ten scores. Python and JavaScript read the resulting `adapted.safetensors` unchanged.

To serve the site locally, run `just site-serve` from the repository root (needs npm, just and Zola). To retrain on an Apple Silicon Mac, run the [Rust example](https://github.com/hupe1980/nuvec/tree/main/site/demo) and check every input in Python.

```sh
(cd site/demo && cargo run --locked)
uv run --python 3.13 site/demo/verify.py
```

In your own app, serve `adapted.safetensors` and `test.bin` next to the module. Each 65-byte record holds 64 pixel counts and the true digit. Set `device` to `"gpu"` for WebGPU or `"cpu"` for Wasm.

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

For a GPU, call `await y.eval({ device: "gpu" })`. The same code runs in a browser and in Node.js.

| Runtime | CPU (default) | GPU |
|---|---|---|
| Browser | Wasm worker | WebGPU |
| Node.js on Apple Silicon | Wasm worker | Metal |
| Node.js on Linux x64 and arm64 (glibc) | Wasm worker | CUDA |
| Node.js elsewhere | Wasm worker | None |

A GPU graph combines up to 32 stages: matrix products, `Linear` layers, normalization and attention with residual additions. Projections can apply ReLU or GELU, and softmax can end the graph. Unsupported expressions and unavailable devices raise errors. Gradients run on CPU.

`evalSync()` blocks the calling thread; keep it for small CPU results.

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

Evaluate the whole network once per batch. Intermediate arrays stay on the GPU; only the final output returns to JavaScript.

```js
const output = await model.forward(x).eval({ device: "gpu" });
```

### How do I get class probabilities?

Call `softmax()` on the scores. Each row of the flat result sums to one within rounding error.

```js
const logits = nv.array([[2, 1], [1, 2]]);
const probabilities = await logits.softmax().eval(); // CPU in Node.js or a browser
// Approximately [0.731, 0.269, 0.269, 0.731]
```

On GPU (`{ device: "gpu" }`), softmax takes a nonempty matrix of finite scores with up to 1,024 columns as the last of at most 32 stages; use CPU for wider rows. For the winning class alone, skip softmax and compare the raw scores.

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

## How do I avoid downloading the CPU runtime for WebGPU?

Import `nuvec/lazy` in your browser app. It loads Safetensors, builds models and runs them on WebGPU without downloading the CPU evaluator or autodiff code.

```js
import * as nv from "nuvec/lazy";

const x = nv.array([[1, 2], [3, 4]]);
const y = x.matmul([[2], [1]]).add([1]);
console.log(await y.eval({ device: "gpu" })); // Float32Array [5, 11]
```

- `await y.eval()` on CPU loads the runtime when the graph has pending work. Inputs and computed results return a copy without starting a worker.
- Call `await nv.ready()` before gradients or synchronous CPU reads.
- Importing `nuvec` anywhere on the page prepares the CPU runtime. In Node.js both imports load it on demand.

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

Your app keeps the history here, or uses an [`AttentionCache`](#how-do-i-cache-attention-keys-and-values). [Qwen3 generation](#run-qwen3-in-a-browser) manages its own cache.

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

## Fit a dense layer

Fit `y = x + 1` by updating a weight and bias together. Passing both argument positions to `valueAndGrad` computes both derivatives in one CPU pass.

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

`materialize()` computes the current values synchronously on CPU and drops the graph of earlier steps. Run long browser training loops in a worker.

`grad` and `valueAndGrad` differentiate the first argument by default. An index such as `1` returns one gradient; a list such as `[1, 0]` returns gradients in that order. Indices must be distinct.

`mseLoss` averages squared differences over all elements of equal shapes. `mean()` and `sum()` reduce the whole tensor. `add`, `subtract`, `multiply` and `divide` accept equal shapes, scalars or a matching row vector.

## Save Safetensors weights

Save the fitted parameters as a `Uint8Array`. `weight` keeps its `[outputs, inputs]` shape.

```js
const bytes = nv.saveSafetensors(new Map([["weight", w], ["bias", b]]));
const saved = nv.loadSafetensors(bytes);
const restored = nv.nn.Linear.fromWeights(saved);
console.log(restored.forward(x).toList());
```

Saving evaluates lazy tensors synchronously on CPU. The file holds named tensors only; keep the architecture in code.

## Load Safetensors weights

`nv.loadSafetensors` returns a `Map` of tensors. This file holds `weight` `[1, 2]` and `bias` `[1]`.

```js
import * as nv from "nuvec";

const response = await fetch("/layer.safetensors");
const weights = await nv.loadSafetensors(response);
const layer = nv.nn.Linear.fromWeights(weights);
const output = await layer.forward(nv.array([[1, 2], [3, 4]])).eval();
```

`nv.nn.Linear.fromWeights(weights, "encoder.fc")` reads `encoder.fc.weight` and optional `encoder.fc.bias`, and names the missing key if the weight is absent.

- Accepts nonempty F32 tensors with zero to eight axes, up to 4,096 tensors, a 1 MiB header and a 64 MiB file.
- An unread `Response` streams into the final buffers after the header is validated. Truncated, padded-out or oversized bodies fail, compressed or not. Pass an `AbortSignal` to `fetch` to cancel.
- A `Uint8Array` loads synchronously.

Load weights only from trusted sources.

## Run a four-bit digit classifier

Pick one image or all 1,797 test digits, then a device. **Next mistake** steps through errors. The model and test set download only after you choose a device.

{% include "partials/packed.html" %}

The [Rust example](https://github.com/hupe1980/nuvec/blob/main/site/demo/examples/packed.rs) trains a 64 → 64 → 10 network with ReLU on 3,823 images on CPU and exports both layers as four-bit Safetensors. To retrain, run `cd site/demo && cargo run --locked --example packed`, then rebuild the site to refresh the integrity hashes.

Digits by E. Alpaydin and C. Kaynak, [UCI](https://doi.org/10.24432/C50P49), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Images were repacked for browser use.

## Run a four-bit linear layer

Export a float32 Rust layer with `QuantizedLinear::from_linear(&linear).save_weights(path)?`; JavaScript loads the packed words directly. The input width must match the layer and be divisible by 64. An invalid format leaves the response unread so you can retry.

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

Save a Rust module with up to 32 distinctly named `QuantizedLinear` layers using `model.save_weights(path)?`. `loadMany` returns them by exact dotted prefix; your code chooses the order and activations.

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

With a `Uint8Array`, `loadMany` returns the map synchronously. A failed load returns no partial model and names the layer and field; fetch a fresh response before retrying. [The digit classifier in Node.js](@/docs/first-prediction.md#javascript) chains two named layers with ReLU.

### Chain two packed layers

Packed networks run on browser WebGPU (one final readback) or on Wasm with `device: "cpu"` in browsers and Node.js; Node.js GPUs do not accept them. Start from a materialized float32 array. Each layer can apply ReLU or GELU after its optional bias, and softmax can end the chain. Evaluate before applying other operations.

For a layer with `k` inputs and `n` outputs, the file holds U32 `weight` `[n, k/8]` (low nibble first) and F32 `scales` and `biases` `[n, k/64]`, plus optional F32 `bias` `[n]`. Each group of 64 decodes as `code * scales + biases`. Optional metadata: `format="mlx"`, `bits="4"`, `group_size="64"`, `mode="affine"`. The 64 MiB file limit applies.

## Reuse weights on WebGPU

Create layers once and await each evaluation inside one `nv.withDevice` scope. Dense and four-bit layers then reuse their uploaded weights when the batch size or activation changes. A new scope uploads again on first use.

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

`device.backend` names the selected implementation. WebGPU allows one active scope, which expires when the callback returns; `"cpu"` scopes reuse a CPU worker. To cancel, pass `{ device, signal }` to `eval` and open a fresh scope before retrying; native work already submitted finishes first.

For wide float32 layers with one to four rows, WebGPU may split each dot product across threads, which can change the last digits. Compare results with a tolerance.

### What do the errors mean?

| Error | Fix |
|---|---|
| No hardware adapter | Check WebGPU availability; software adapters are refused |
| `unsupported_graph` | Retry on CPU with `await y.eval({ device: "cpu" })` |
| `shape`, `invalid_tensor`, `non_scalar_loss` | Fix the shapes, weight fields or loss before retrying |

### What are the size limits?

Synchronous CPU graphs allow up to 16,777,216 multiply-adds. Worker and native calls allow up to 2³⁰ and 64 MiB of combined tensor storage. WebGPU counts readback buffers and padding toward its limits. Split large inputs along batch boundaries.

### How do I deploy it?

Serve the workers and `.wasm` from the same build and origin over HTTPS or loopback, with `.wasm` as `application/wasm` and no redirects. Enable Brotli or gzip. Vite resolves the assets automatically. The Content Security Policy needs same-origin `connect-src`, Wasm compilation in `script-src`, and same-origin and blob workers in `worker-src`.

## Run on Metal or CUDA in Node.js

`npm install nuvec` adds the GPU add-on for your platform as an optional dependency: Metal on Apple Silicon (30 MB), CUDA on Linux with an NVIDIA driver 535 or later. The same `eval({ device: "gpu" })` code runs there. For CPU only, install with `npm install nuvec --omit=optional`. Use one `nv.withDevice("gpu", ...)` scope for many batches with the same model.

`await nv.doctor()` reports the runtime and the `cpu` and `gpu` backends, each with a `status` (`ready`, `not_built`, `no_device`, `unsupported`, `driver_error`) and, unless ready, an `action`.

See [how JavaScript calls Rust](@/docs/architecture.md#how-does-javascript-use-rust) and [how to measure a completed projection](@/docs/benchmarks.md#how-do-i-measure-in-a-browser).
