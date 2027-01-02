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
- **Embeddings:** `await model.embed(texts)` gives one `Float32Array` of length 1 per text, with an embedding checkpoint. [Instructions and limits](@/docs/embeddings.md#how-do-i-search-my-own-texts)
- **Reranking and classification:** `await model.score(prompts, ["yes", "no"])` gives one `Float32Array` per prompt: how strongly the model expects each answer next. [Prompts and batches](@/docs/embeddings.md#how-do-i-rerank-passages)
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

Attention, normalization, rotary positions and caches: [Transformer layers in JavaScript](@/docs/javascript-layers.md).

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
