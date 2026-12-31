<div align="center">

# ⚡ nuvec

**Lazy arrays, autodiff, language models and speech recognition for Rust, Python and JavaScript.**

[![CI](https://github.com/hupe1980/nuvec/actions/workflows/ci.yml/badge.svg)](https://github.com/hupe1980/nuvec/actions/workflows/ci.yml)
[![Docs](https://img.shields.io/badge/docs-hupe1980.github.io%2Fnuvec-blue)](https://hupe1980.github.io/nuvec)
[![License](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-green)](#-license)
![MSRV 1.97](https://img.shields.io/badge/MSRV-1.97-orange)
![Metal, CUDA, WebGPU](https://img.shields.io/badge/GPU-Metal%20%C2%B7%20CUDA%20%C2%B7%20WebGPU-black)

[Documentation](https://hupe1980.github.io/nuvec/docs/) · [Rust quick start](https://hupe1980.github.io/nuvec/docs/getting-started/) · [Python guide](https://hupe1980.github.io/nuvec/docs/python/) · [JavaScript guide](javascript/README.md) · [Hardware support](https://hupe1980.github.io/nuvec/docs/support/) · [Benchmarks and MLX comparisons](https://hupe1980.github.io/nuvec/docs/benchmarks/)

</div>

Nuvec reimplements Apple MLX in pure Rust, for Metal, CUDA, the CPU and the browser. It records array operations in a graph and runs them when you request a result. Try the same gradient in [Rust](#rust-quick-start), [Python](#python-quick-start) or [JavaScript](#javascript-and-typescript-quick-start).

[Draw a digit](https://hupe1980.github.io/nuvec/#adapter) to compare a classifier before and after fine-tuning on Metal. Python and the browser load the same Safetensors weights.

Run a language model with one command, nothing to install but [uv](https://docs.astral.sh/uv/):

```sh
uvx nuvec run mlx-community/Qwen3-0.6B-4bit "Write a haiku about Rust"
```

## Which package do I need?

| Package | Use it to |
|---|---|
| Rust: `cargo add nuvec` | Put models and arrays into an app. Everything below is available |
| Python: `pip install nuvec` | Run code written for `mlx.core`, `mlx.nn` and mlx-lm, on macOS and Linux |
| Node.js: `npm install nuvec` | Run language models and speech recognition from JavaScript |
| Browser: `npm install nuvec` | Run Qwen3-0.6B and small networks on the visitor's device |

## How Nuvec runs your code

![Rust, Python and JavaScript share Nuvec’s Rust core. Native targets use CPU, Metal or CUDA. Browsers use Wasm on CPU and WebGPU on GPU.](site/static/architecture.svg)

| Environment | Where the computation runs |
|---|---|
| Rust and Python | CPU, [Metal on Apple Silicon](https://hupe1980.github.io/nuvec/docs/gpu/#do-i-need-a-metal-feature-in-cargo) or [CUDA](https://hupe1980.github.io/nuvec/docs/gpu/#does-nuvec-support-cuda) on Linux |
| Browser | Wasm for CPU arrays and gradients. WebGPU for inference, including [four-bit classifiers](https://hupe1980.github.io/nuvec/docs/javascript/#run-a-four-bit-digit-classifier) and [Qwen3](https://hupe1980.github.io/nuvec/docs/javascript/#run-qwen3-in-a-browser) |
| Node.js | Wasm on CPU. [Metal or CUDA](javascript/README.md#run-on-metal-or-cuda-in-nodejs) for dense layers, attention and final softmax, and for [language models](javascript/README.md#how-do-i-run-a-language-model-in-nodejs) and [speech recognition](javascript/README.md#how-do-i-transcribe-speech-in-nodejs) |

## Python quick start

Install with `python -m pip install nuvec` on CPython 3.11+. The Python API is `mlx.core`'s: same names, signatures, dtypes and semantics.

```python
import nuvec as mx

x = mx.array([1.0, 2.0, 3.0])
value, gradient = mx.value_and_grad(lambda a: (a * a).sum())(x)
assert value.item() == 14
assert gradient.tolist() == [2.0, 4.0, 6.0]
```

[Check the installed wheel](https://hupe1980.github.io/nuvec/docs/python/#how-do-i-check-an-installed-wheel) with `python -m nuvec`.

[Differences from MLX](https://hupe1980.github.io/nuvec/docs/python/#is-the-api-the-same-as-mlx) · [Compile a training step](https://hupe1980.github.io/nuvec/docs/python/#compile-a-training-step) · [Run attention](https://hupe1980.github.io/nuvec/docs/python/#run-attention) · [PyPI](https://pypi.org/project/nuvec/)

[Classify three digits in Rust, Python or JavaScript](https://hupe1980.github.io/nuvec/docs/first-prediction/) with one 3,864-byte model. From the repository root, run the [full classifier](crates/nuvec/examples/digits.rs) with `cargo run -p nuvec --example digits -- cpu`.

## JavaScript and TypeScript quick start

Use the [JavaScript API](javascript/README.md) with ES modules in Node.js 24+ or a browser with WebAssembly SIMD.

```sh
npm install nuvec
```

```js
import * as nv from "nuvec";

const x = nv.array([1, 2, 3]);
const [value, gradient] = nv.valueAndGrad(a => a.multiply(a).sum())(x);
console.log(value.item(), gradient.toList()); // 14 [2, 4, 6]
```

Gradients run on CPU. For WebGPU inference, [load the CPU runtime on demand](javascript/README.md#how-do-i-avoid-downloading-the-cpu-runtime-for-webgpu) or [share Safetensors weights across languages](https://hupe1980.github.io/nuvec/docs/io/#how-do-i-share-weights-across-languages).

## Rust quick start

Use Rust 1.97 or newer.

```sh
cargo add nuvec
```

```rust
use nuvec::{grad, prelude::*};

fn main() -> Result<()> {
    let x = array![1.0, 2.0, 3.0];
    let sum_squares = |x: &Array| x.multiply(x).sum(..);
    let dx = grad(sum_squares)(&x)?;
    assert_eq!(dx.to_vec::<f32>()?, [2.0, 4.0, 6.0]);
    Ok(())
}
```

Array operations build a graph. Read a scalar with `item()`, get an owned vector with `to_vec()`, or [reuse a Rust slice](https://hupe1980.github.io/nuvec/docs/arrays/#how-do-i-reuse-an-output-buffer) with `copy_to_slice(&mut output)`. [Arrays and indexing](https://hupe1980.github.io/nuvec/docs/arrays/) · [Dtypes and promotion](https://hupe1980.github.io/nuvec/docs/arrays/#data-types) · [Convolutions](https://hupe1980.github.io/nuvec/docs/arrays/#convolutions)

## Training and regression

Fit the same dense layer in [Rust](https://hupe1980.github.io/nuvec/docs/neural-networks/#fit-a-dense-layer), [Python](https://hupe1980.github.io/nuvec/docs/python/#fit-a-dense-layer) or [JavaScript](https://hupe1980.github.io/nuvec/docs/javascript/#fit-a-dense-layer). All three compute weight and bias gradients in one reverse pass. The JavaScript example uses `materialize()` to keep only the current parameters across 100 updates.

- [Batch aligned arrays](https://hupe1980.github.io/nuvec/docs/io/#how-do-i-batch-training-arrays) with `nuvec::data::Batches`. [Stream NumPy rows](https://hupe1980.github.io/nuvec/docs/io/#how-do-i-read-numpy-files-larger-than-memory) when the dataset exceeds memory.
- [Detect objects and estimate human poses](examples/yolo/README.md) with YOLOv8n on CPU or Metal.
- [Train a digit classifier](crates/nuvec/examples/mnist.rs) with shuffled samples. [Resume Adam training](https://hupe1980.github.io/nuvec/docs/neural-networks/#how-do-i-resume-mnist-training) at the next batch.
- [Compute a spectrogram](https://hupe1980.github.io/nuvec/docs/arrays/#fourier-transforms) with `fft::stft`, or any other transform of `mx.fft`.
- [Fit a regression or forecast a time series](https://hupe1980.github.io/nuvec/docs/forecasting/). Use `linalg::lstsq` for least squares or `linalg::weighted_lstsq` for row weights.

## Models

[Transcribe speech](https://hupe1980.github.io/nuvec/docs/speech/) with Parakeet-TDT or Whisper: text, segments and word times from Rust, Python, Node.js or `nuvec transcribe meeting.wav`.

[Search your own texts](https://hupe1980.github.io/nuvec/docs/llm/#how-do-i-search-my-own-texts) with Qwen3-Embedding: `model.embed(texts)` in Rust, Python and Node.js. `model.score(prompts, answers)` [reranks](https://hupe1980.github.io/nuvec/docs/llm/#how-do-i-rerank-passages) what you found, or [classifies](https://hupe1980.github.io/nuvec/docs/llm/#how-do-i-classify-text-with-a-language-model) texts, without generating.

On CPU, [four-bit projections](https://hupe1980.github.io/nuvec/docs/quantization/) can decode a single float32 or bfloat16 row directly from packed weights. On NVIDIA, [every model family runs](https://hupe1980.github.io/nuvec/docs/llm/#run-a-model-on-cuda) on the GPU by default.

[Load a named dense layer](https://hupe1980.github.io/nuvec/docs/neural-networks/#how-do-i-load-a-named-dense-layer) from the same Safetensors file in Rust, Python and JavaScript.

One crate holds everything: arrays and transforms, [`nuvec::nn` and `nuvec::optimizers`](https://hupe1980.github.io/nuvec/docs/neural-networks/), [`nuvec::lm`](https://hupe1980.github.io/nuvec/docs/llm/) for local checkpoints, [batched requests](https://hupe1980.github.io/nuvec/docs/serving/) and LoRA training, and [`nuvec::speech`](https://hupe1980.github.io/nuvec/docs/speech/). It also installs the `nuvec` command:

```sh
cargo install nuvec
nuvec run mlx-community/Qwen3-0.6B-4bit "Write a haiku about Rust"
nuvec bench mlx-community/Qwen3-8B-4bit -p 2048 -g 128
```

`nuvec run` without a prompt starts a chat. Models download once into the Hugging Face cache, which mlx-lm shares; after that everything works offline. `nuvec inspect` checks a checkpoint without loading it, `nuvec lora` fine-tunes adapters with `mlx_lm.lora`'s flags, `nuvec transcribe` turns a WAV file into text and `nuvec doctor` reports devices. Add `--json` for scripts.

From Rust, `cargo add nuvec`:

```rust,no_run
use nuvec::lm::{LocalModel, chat::message};

fn main() -> nuvec::Result<()> {
    let model = LocalModel::from_hub("mlx-community/Qwen3-0.6B-4bit")?;
    let messages = [message("user", "Write a haiku about Rust")];
    let answer = model.chat(&messages, Default::default(), Default::default())?;
    println!("{}", answer.output.text);
    Ok(())
}
```

`LocalModel::open` loads a local directory or cached model without network access. `stream_chat` gives the answer as it is generated, with the model's [reasoning and tool calls](https://hupe1980.github.io/nuvec/docs/llm/#how-do-i-get-reasoning-and-tool-calls) apart from the text, and `generate_text` completes a text. A `Grammar` gives [output that fits a JSON schema](https://hupe1980.github.io/nuvec/docs/llm/#how-do-i-get-output-that-fits-a-schema). To hide a delimiter, pass `--stop "<END>"` to the generate example. [Stop strings and streaming latency](https://hupe1980.github.io/nuvec/docs/llm/#stop-strings-and-streaming-latency)

## Which device will run my arrays?

Run `python -m nuvec` or call `nuvec::device_report()` in Rust. [Choose a device](https://hupe1980.github.io/nuvec/docs/gpu/#which-backend-is-selected) with `nv.stream(nv.cpu)` in Python or `with_stream` in Rust. Check a graph before running it with `nuvec::schedule(&outputs).validate()?` or `nv.validate(result)`.

| Cargo feature | Default | Adds |
|---|:---:|---|
| `metal` | yes | Apple Silicon GPU |
| `accelerate` | yes | Apple's BLAS and LAPACK on the CPU |
| `lm` | yes | `nuvec::lm` and the `nuvec` command |
| `cuda` | yes | [NVIDIA GPUs](https://hupe1980.github.io/nuvec/docs/gpu/#does-nuvec-support-cuda) on Linux |
| `jaccl` | | [RDMA over Thunderbolt 5](https://hupe1980.github.io/nuvec/docs/distributed/) between Macs |

To [serve many requests](https://hupe1980.github.io/nuvec/docs/serving/) from one model, make a `Batch` (`model.batch()` in Python and Node.js). It has the model's methods, runs the requests of all threads together and reads shared prompts once.

### Reuse packed weights

Check four-bit packing with `python -m nuvec --check cpu --workload packed`. In JavaScript, [load named four-bit layers from one file](javascript/README.md#load-several-packed-layers-from-one-file), chain them with `nn.Sequential` and append [`softmax()`](javascript/README.md#how-do-i-get-class-probabilities) for class probabilities. [Measure the batch-size tradeoff](https://hupe1980.github.io/nuvec/docs/benchmarks/#which-command-measures-what) on your device.

## Building and testing

```sh
git clone https://github.com/hupe1980/nuvec
cd nuvec
just ci
```

Install `just`, `cargo-deny`, `jq` and nightly Miri; rustup selects the pinned compiler. `just msrv` [builds a separate consumer on the minimum compiler](https://hupe1980.github.io/nuvec/docs/getting-started/#how-do-i-check-compiler-compatibility). On macOS, `xcodebuild -downloadComponent MetalToolchain` lets the build precompile shaders; `NUVEC_REQUIRE_METALLIB=1` makes that mandatory and [avoids a slow first GPU request](https://hupe1980.github.io/nuvec/docs/llm/#first-gpu-request).

[Contributing](CONTRIBUTING.md) · [Testing guide](https://hupe1980.github.io/nuvec/docs/testing/) · [Benchmarks](https://hupe1980.github.io/nuvec/docs/benchmarks/) · [Script guide](scripts/README.md) · [CUDA comparisons](https://hupe1980.github.io/nuvec/docs/gpu/#how-do-i-compare-two-cuda-builds-with-mlx)

## API stability

Minor releases may break the pre-1.0 API. Semantic versioning covers the `nuvec` crate. Raising the minimum Rust version requires a minor release. [Changelog](https://github.com/hupe1980/nuvec/blob/main/CHANGELOG.md)

## 📄 License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or [MIT license](LICENSE-MIT), at your option. Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in this work, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.

Code ported from MLX and mlx-lm keeps its MIT attribution ([THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES)). nuvec is not affiliated with Apple.
