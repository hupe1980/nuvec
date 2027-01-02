# nuvec

Lazy arrays, gradients and neural networks for JavaScript and TypeScript. CPU work runs on Wasm SIMD in Node.js and browsers; inference graphs run on WebGPU in the browser, including four-bit Qwen3. Language and speech models run in Node.js on Metal, CUDA and the CPU.

```sh
npm install nuvec
```

Use ES modules with Node.js 24+ or a browser with WebAssembly SIMD. Full guide: [JavaScript and TypeScript docs](https://hupe1980.github.io/nuvec/docs/javascript/).

| Import | Use it for |
|---|---|
| `nuvec` | Arrays, gradients, layers and Safetensors with synchronous CPU reads |
| `nuvec/lazy` | Browser WebGPU inference that [loads the CPU runtime on demand](https://hupe1980.github.io/nuvec/docs/javascript/#how-do-i-avoid-downloading-the-cpu-runtime-for-webgpu) |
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

`load` takes a directory or a Hugging Face Hub id of any [supported checkpoint](https://hupe1980.github.io/nuvec/docs/llm/#which-models-are-supported) and runs it on Metal, CUDA or the CPU, off the main thread. The [guide](https://hupe1980.github.io/nuvec/docs/javascript/#how-do-i-run-a-language-model-in-node-js) has the options.

- `generate` takes the same arguments as `stream` and resolves to the whole answer.
- `tools` and `schema`, `regex` or `grammar`: tool calls and [output that fits a schema](https://hupe1980.github.io/nuvec/docs/llm/#how-do-i-get-output-that-fits-a-schema).
- `model.session()`: a conversation that reads only its new part, and can be saved.
- `model.batch()`: [many requests at once](https://hupe1980.github.io/nuvec/docs/serving/).
- `model.embed(texts)` and `model.score(prompts, answers)`: [search and reranking](https://hupe1980.github.io/nuvec/docs/embeddings/).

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

Pass `{ device: "gpu" }` to run the whole network on the GPU. In a browser, import `nuvec/lazy` to run on WebGPU without downloading the CPU runtime. Gradients run on the CPU. [Attention, caches and transformer blocks](https://hupe1980.github.io/nuvec/docs/javascript-layers/)

## Load Safetensors weights

```js
const weights = await nv.loadSafetensors(await fetch("/layer.safetensors"));
const layer = nv.nn.Linear.fromWeights(weights); // or fromWeights(weights, "encoder.fc")
const bytes = nv.saveSafetensors(new Map([["weight", layer.weight]]));
```

Files hold nonempty F32 tensors (up to 4,096 tensors, 1 MiB header, 64 MiB file). A `Response` streams into the final buffers; a `Uint8Array` loads synchronously. Load weights only from trusted sources. [Packed layers and limits](https://hupe1980.github.io/nuvec/docs/javascript/#run-a-four-bit-linear-layer)

## Run on Metal or CUDA in Node.js

`npm install nuvec` adds the GPU add-on for your platform as an optional dependency: Metal on Apple Silicon, CUDA on Linux with an NVIDIA driver 535 or later. For CPU only, add `--omit=optional`. Use one `nv.withDevice("gpu", ...)` scope for many batches with the same model. Browser GPU calls always use WebGPU.

`await nv.doctor()` reports the runtime and the `cpu` and `gpu` backends, each with a `status` (`ready`, `not_built`, `no_device`, `unsupported`, `driver_error`) and, unless ready, an `action`.

## Deploy

Serve the workers and `.wasm` from the same build and origin over HTTPS or loopback, with `.wasm` as `application/wasm`. Vite resolves the assets automatically. [Limits, errors and CSP](https://hupe1980.github.io/nuvec/docs/javascript/#how-do-i-deploy-it).

## License

MIT OR Apache-2.0.
