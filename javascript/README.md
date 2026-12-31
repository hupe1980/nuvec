# nuvec

Lazy arrays, gradients and neural networks for JavaScript and TypeScript. CPU work runs on Wasm SIMD in Node.js and browsers; inference graphs run on WebGPU in the browser, including four-bit Qwen3. Language and speech models run in Node.js on Metal, CUDA and the CPU.

```sh
npm install nuvec
```

Use ES modules with Node.js 24+ or a browser with WebAssembly SIMD. Full guide: [JavaScript and TypeScript docs](https://hupe1980.github.io/nuvec/docs/javascript/).

| Import | Use it for |
|---|---|
| `nuvec` | Arrays, gradients, layers and Safetensors with synchronous CPU reads |
| `nuvec/lazy` | Browser WebGPU inference that [loads the CPU runtime on demand](#how-do-i-avoid-downloading-the-cpu-runtime-for-webgpu) |
| `nuvec/lm` | [Text generation](#how-do-i-run-a-language-model-in-nodejs) with any supported model in Node.js, or [four-bit Qwen3](#stream-a-completion-in-the-browser) in a browser WebGPU worker |
| `nuvec/speech` | [Speech recognition](#how-do-i-transcribe-speech-in-nodejs) with Parakeet or Whisper in Node.js |

[Draw a digit](https://hupe1980.github.io/nuvec/#adapter) to compare a classifier before and after LoRA fine-tuning: Rust trains it on Metal, Python and the browser load the same weights.

## Differentiate a function

```js
import * as nv from "nuvec";

const x = nv.array([1, 2, 3]);
const [value, gradient] = nv.valueAndGrad(a => a.multiply(a).sum())(x);
console.log(value.item(), gradient.toList()); // 14 [2, 4, 6]
```

Use `nv.grad(fn)(x)` for the gradient alone. `nv.array` copies scalars, rectangular nested arrays and flat `Float32Array` buffers. `item()` and `toList()` compute synchronously on CPU. [Fit a dense layer](https://hupe1980.github.io/nuvec/docs/javascript/#fit-a-dense-layer).

## How do I run a language model in Node.js?

```js
import { load } from "nuvec/lm"; // Node.js

const model = await load("mlx-community/Qwen3-8B-4bit");
const messages = [{ role: "user", content: "Why is the sky blue?" }];
for await (const { text } of model.stream(messages, { maxTokens: 512 })) process.stdout.write(text);
```

`load` takes a directory or a Hugging Face Hub id of any [supported checkpoint](https://hupe1980.github.io/nuvec/docs/llm/#which-models-are-supported) and runs it on Metal, CUDA or the CPU. The GPU is the default if there is one; `{ device: "cpu" }` chooses the CPU. The first load of a Hub id downloads it into the Hugging Face cache; `onProgress: ({ loaded, total }) => …` reports the bytes and `revision` picks a branch, tag or commit.

- **Prompt:** messages go through the model's chat template, whose variables you set with `{ template: { enable_thinking: false } }`. A string is completed as it is, and a list of token IDs is taken as it is. Messages cannot spell control tokens: `<|im_end|>` in one is read as text.
- **Result:** `stream` yields each piece of text with its `tokens` and the speeds so far; the last piece has a `finishReason`. `generate` takes the same arguments and resolves to the whole answer.
- **Tools:** pass JSON schemas as `tools`. Each call arrives whole as a piece's `toolCall`, and `generate` lists them in `toolCalls`. Append the answer's `message` and a `{ role: "tool", content }` per call to continue.
- **Structured output:** `schema` makes the text JSON that fits a JSON schema, and `regex` or `grammar` (Lark) constrain it likewise. `toolChoice: "required"`, or a tool's name, makes the model call with arguments that fit; `strict: true` holds the calls it makes on its own to their schemas. Reasoning stays free. [Grammars, cost and limits](https://hupe1980.github.io/nuvec/docs/llm/#how-do-i-get-output-that-fits-a-schema)
- **Conversations:** a session keeps what the model has read, so that each turn runs only its new part. Create one with `const session = await model.session()` and pass it as `{ session }` with the whole conversation. `cachedTokens` counts what was reused, `session.save(file)` writes it, and `model.session(file)` reads it back.
- **Several requests:** `model.batch()` has the same methods and runs what comes at the same time together; prompts that start alike are read once. `await batch.close()` ends it. [Memory, limits and metrics](https://hupe1980.github.io/nuvec/docs/serving/)
- **Embeddings:** `await model.embed(texts)` gives one `Float32Array` of length 1 per text, with an embedding checkpoint. [Instructions and limits](https://hupe1980.github.io/nuvec/docs/llm/#how-do-i-search-my-own-texts)
- **Reranking and classification:** `await model.score(prompts, ["yes", "no"])` gives one `Float32Array` per prompt: how strongly the model expects each answer next. [Prompts and batches](https://hupe1980.github.io/nuvec/docs/llm/#how-do-i-rerank-passages)
- **Options:** `temperature`, `topP`, `topK`, `minP`, penalties, `logitBias`, `seed` and `stop` mean what they do in mlx-lm. The default is the most likely token. An unknown option is an error.
- **Stopping:** leave the loop or pass an `AbortSignal` as `signal`. Work runs off the main thread. `model.dispose()` releases the weights after running streams end.

## Stream a completion in the browser

In a browser with hardware WebGPU, `nuvec/lm` runs Qwen3-0.6B or Qwen3-0.6B-Base (four-bit). The [example](https://github.com/hupe1980/nuvec/tree/main/javascript/examples/qwen3) has checkpoint descriptors with the download addresses, expected digests and stop token.

```js
import { loadDecoder } from "nuvec/lm";
import { checkpoints } from "./checkpoint.js";

const [checkpoint] = checkpoints;
const { weights, tokenizer } = checkpoint;
const model = await loadDecoder({ checkpoint, weights, tokenizer });
try {
  const result = await model.generate("The capital of France is", {
    onText(chunk) { console.log(chunk); },
  });
  console.log(result.promptTokens, result.tokens.length, result.finishReason);
} finally {
  model.dispose();
}
```

The first load downloads 347 MB into the browser's private storage; later ones make no request for it. `listModels` and `deleteModel` manage that storage. Load once and reuse the model; each call starts a new history. Prompts are limited to 32,768 UTF-8 bytes and `promptTokens + maxTokens - 1 ≤ 4,096`. Pass a fresh `AbortSignal` per call to cancel. [Browser guide](https://hupe1980.github.io/nuvec/docs/javascript/#run-qwen3-in-a-browser).

## How do I transcribe speech in Node.js?

```js
import { load } from "nuvec/speech"; // Node.js

const model = await load("mlx-community/parakeet-tdt-0.6b-v3");
const { text, words } = await model.transcribe("meeting.wav");
console.log(text, words[0].start);
```

`load` takes a directory or a Hugging Face Hub id of a [Parakeet-TDT or Whisper checkpoint](https://hupe1980.github.io/nuvec/docs/speech/). `transcribe` takes the path or file URL of a WAV file, or a `Float32Array` of mono samples in −1..1 with `{ sampleRate }` (default 16,000). It runs off the main thread, on the GPU if there is one; `load(source, { device: "cpu" })` chooses the CPU and `{ language: "de" }` sets Whisper's language. `onProgress` and `revision` work as for [language models](#how-do-i-run-a-language-model-in-nodejs).

The result has the `text`, its `segments`, `words` and `tokens` with `start` and `end` in seconds, and Whisper's `language`. `model.dispose()` releases the weights.

## How do I run a projection off the main thread?

Build the expression, then await the result. `eval()` runs on a CPU worker; `eval({ device: "gpu" })` runs on WebGPU in the browser or on Metal or CUDA in [Node.js](#run-on-metal-or-cuda-in-nodejs). Only the final output returns to JavaScript.

```js
import * as nv from "nuvec";

const x = nv.array([[1, 2], [3, 4]]);
const w = nv.array([[2], [1]]);
const b = nv.array([1]);
const y = x.matmul(w).add(b);

const result = await y.eval(); // CPU, Float32Array [5, 11]
```

`evalSync()` blocks the calling thread; keep it for small CPU results.

## Run a neural network

```js
import * as nv from "nuvec";

const model = new nv.nn.Sequential(
  new nv.nn.Linear([[1, -1], [-1, 1]]),
  new nv.nn.ReLU(),
  new nv.nn.Linear([[1, 1]])
);
const x = nv.array([[0, 0], [0, 1], [1, 0], [1, 1]]);
const predictions = await model.forward(x).eval(); // XOR: Float32Array [0, 1, 1, 0]
```

Pass `{ device: "gpu" }` to run the whole network on the GPU. `Linear(weight, bias?)` takes weights shaped `[outputs, inputs]`. A GPU graph combines up to 32 stages: matrix products, `Linear`, `LayerNorm`, `RMSNorm`, attention with `AttentionCache`, `rope`, `swiglu`, residual additions, ReLU and GELU. Gradients run on CPU. [Attention, caching and transformer blocks](https://hupe1980.github.io/nuvec/docs/javascript/#how-do-i-run-causal-attention).

### How do I get class probabilities?

```js
const logits = nv.array([[2, 1], [1, 2]]);
const probabilities = await logits.softmax().eval(); // ≈ [0.731, 0.269, 0.269, 0.731]
```

On GPU, softmax ends the graph and takes up to 1,024 columns.

## How do I avoid downloading the CPU runtime for WebGPU?

Import `nuvec/lazy` in the browser. It loads Safetensors, builds models and runs them on WebGPU without downloading the CPU evaluator or autodiff code.

```js
import * as nv from "nuvec/lazy";

const y = nv.array([[1, 2], [3, 4]]).matmul([[2], [1]]).add([1]);
console.log(await y.eval({ device: "gpu" })); // Float32Array [5, 11]
```

`await y.eval()` on CPU loads the runtime when needed. Call `await nv.ready()` before gradients or synchronous reads.

## Load Safetensors weights

```js
const weights = await nv.loadSafetensors(await fetch("/layer.safetensors"));
const layer = nv.nn.Linear.fromWeights(weights); // or fromWeights(weights, "encoder.fc")
const bytes = nv.saveSafetensors(new Map([["weight", layer.weight]]));
```

Files hold nonempty F32 tensors (up to 4,096 tensors, 1 MiB header, 64 MiB file). A `Response` streams into the final buffers; a `Uint8Array` loads synchronously. Load weights only from trusted sources.

### Load several packed layers from one file

Save a Rust module of up to 32 `QuantizedLinear` layers with `model.save_weights(path)?` and load them by name:

```js
const layers = await nv.nn.QuantizedLinear.loadMany(
  await fetch("/model.safetensors"), { bits: 4, groupSize: 64 }
);
const model = new nv.nn.Sequential(layers.get("up"), new nv.nn.GELU(), layers.get("down"));
const scores = await model.forward(nv.array(new Float32Array(64).fill(1), [1, 64])).eval({ device: "gpu" });
```

Packed layers run on browser WebGPU or Wasm CPU, with ReLU or GELU between layers and an optional final softmax. Use `nv.nn.QuantizedLinear.fromResponse(response, format)` for a single layer. [File format and digit classifier](https://hupe1980.github.io/nuvec/docs/javascript/#run-a-four-bit-linear-layer).

## Run on Metal or CUDA in Node.js

`npm install nuvec` adds the GPU add-on for your platform as an optional dependency: Metal on Apple Silicon, CUDA on Linux with an NVIDIA driver 535 or later. For CPU only, add `--omit=optional`. Use one `nv.withDevice("gpu", ...)` scope for many batches with the same model. Browser GPU calls always use WebGPU.

`await nv.doctor()` reports the runtime and the `cpu` and `gpu` backends, each with a `status` (`ready`, `not_built`, `no_device`, `unsupported`, `driver_error`) and, unless ready, an `action`.

## Deploy

Serve the workers and `.wasm` from the same build and origin over HTTPS or loopback, with `.wasm` as `application/wasm`. Vite resolves the assets automatically. [Limits, errors and CSP](https://hupe1980.github.io/nuvec/docs/javascript/#how-do-i-deploy-it).

## License

MIT OR Apache-2.0.
