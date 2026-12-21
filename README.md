<div align="center">

# ⚡ nuvec

**Lazy arrays, autodiff and local inference for Rust, Python and JavaScript.**

[![CI](https://github.com/hupe1980/nuvec/actions/workflows/ci.yml/badge.svg)](https://github.com/hupe1980/nuvec/actions/workflows/ci.yml)
[![Docs](https://img.shields.io/badge/docs-hupe1980.github.io%2Fnuvec-blue)](https://hupe1980.github.io/nuvec)
[![License](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-green)](#-license)
![MSRV 1.97](https://img.shields.io/badge/MSRV-1.97-orange)
![Apple Silicon](https://img.shields.io/badge/platform-Apple%20Silicon%20%C2%B7%20Metal-black)

[Documentation](https://hupe1980.github.io/nuvec/docs/) · [Rust quick start](https://hupe1980.github.io/nuvec/docs/getting-started/) · [Python guide](https://hupe1980.github.io/nuvec/docs/python/) · [JavaScript guide](javascript/README.md) · [Hardware support](https://hupe1980.github.io/nuvec/docs/gpu/#which-package-should-i-install) · [Benchmarks and MLX comparisons](https://hupe1980.github.io/nuvec/docs/benchmarks/)

</div>

Nuvec is a Rust machine learning library with Python and JavaScript APIs. It records array operations in a graph and runs them when you request a result. Start with [Rust](#rust-quick-start), [Python](#python-quick-start) or [JavaScript](#javascript-and-typescript-quick-start).

[Draw a digit and compare predictions before and after LoRA](https://hupe1980.github.io/nuvec/#adapter). Train a handwriting classifier in Rust on Apple Metal, then load the same Safetensors weights in Python and the browser.

## How Nuvec runs your code

![Rust, Python and JavaScript share Nuvec’s Rust core. Native targets use CPU, Metal or CUDA. Browsers use Wasm on CPU and WebGPU on GPU.](site/static/architecture.svg)

- **Rust and Python** default to CPU on Linux. Rust builds [include Metal by default](https://hupe1980.github.io/nuvec/docs/gpu/#do-i-need-a-metal-feature-in-cargo) on macOS. Use Apple Silicon and macOS 15+. [CUDA](https://hupe1980.github.io/nuvec/docs/gpu/#does-nuvec-support-cuda) supports selected operations on Linux, including [float16 and bfloat16 matrix products](https://hupe1980.github.io/nuvec/docs/gpu/#which-precision-does-cuda-use) with cuTile.
- **JavaScript** uses Wasm for CPU arrays and gradients. Browser WebGPU runs [four-bit classifiers](https://hupe1980.github.io/nuvec/docs/javascript/#run-a-four-bit-digit-classifier) and [streams Qwen3 completions](https://hupe1980.github.io/nuvec/docs/javascript/#run-qwen3-in-a-browser). For npm 0.25.0, serve the [matching Qwen3 example](https://github.com/hupe1980/nuvec/tree/v0.25.0/javascript/examples/qwen3) on localhost or HTTPS. Native Node.js builds can run dense layers on [Metal or CUDA](javascript/README.md#run-on-metal-or-cuda-in-nodejs).

For incremental inference, [reuse attention keys and values](https://hupe1980.github.io/nuvec/docs/neural-networks/#how-do-i-cache-attention-keys-and-values) in Rust, Python or JavaScript. Reuse one cache and one set of weights per layer. WebGPU on Apple GPUs adapts dense projections to the batch and token count automatically. Pass the prompt once, then append only new tokens. In JavaScript, `await result.eval()` copies a completed cache result without starting a CPU worker. JavaScript GPU scopes can [run cached attention and SwiGLU in one readback](javascript/README.md#can-i-project-and-rotate-tokens-on-the-gpu).

For Rust on Wasm, the [standalone CPU kernels](crates/nuvec-cpu) support `wasm32-unknown-unknown` with SIMD128. Use contiguous row-major weights for single-row float32 projections.

## Python quick start

Install with `python -m pip install nuvec` on CPython 3.11+.

Run `python -m nuvec --check cpu` to verify a float32 matrix product. [Choose a device and workload](https://hupe1980.github.io/nuvec/#workloads) for packed weights or bfloat16.

To test a local language model, run `python -m nuvec --check cpu --model /path/to/checkpoint`. Use `--check metal` on Apple Silicon or `--check cuda` for [four-bit Qwen3-0.6B](https://hupe1980.github.io/nuvec/docs/gpu/#can-i-run-a-quantized-decoder-on-cuda) on NVIDIA A40 and L4. The check loads weights and attempts a short greedy request. A matrix product alone cannot verify generation.

For [bfloat16 arrays](https://hupe1980.github.io/nuvec/docs/python/#how-do-i-use-bfloat16-in-python), run `python -m pip install "nuvec[bf16]"`. The extra provides NumPy interoperability through `ml-dtypes`.

```python
import nuvec as nv

x = nv.array([1.0, 2.0, 3.0])
value, gradient = nv.value_and_grad(lambda a: (a * a).sum())(x)
assert value.item() == 14
assert gradient.tolist() == [2.0, 4.0, 6.0]
```

[Check the installed wheel](https://hupe1980.github.io/nuvec/docs/python/#how-do-i-check-an-installed-wheel) with `python -m nuvec`.

[Reuse a NumPy output buffer](https://hupe1980.github.io/nuvec/docs/python/#how-do-i-reuse-a-numpy-output-buffer) · [Compile a loss and gradients](https://hupe1980.github.io/nuvec/docs/python/#how-do-i-compile-a-loss-and-its-gradients) · [Apply rotary positions](https://hupe1980.github.io/nuvec/docs/python/#how-do-i-apply-rotary-positions) · [PyPI](https://pypi.org/project/nuvec/)

[Classify three digits in Rust, Python or JavaScript](https://hupe1980.github.io/nuvec/docs/first-prediction/) with one 3,864-byte model. From the repository root, run the [full classifier](crates/nuvec-nn/examples/digits.rs) with `cargo run -p nuvec-nn --example digits -- cpu`.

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

Gradients run on CPU. For browser inference, [load the CPU runtime on demand](javascript/README.md#how-do-i-avoid-downloading-the-cpu-runtime-for-webgpu), [stream weights directly into tensors](javascript/README.md#load-safetensors-weights), [run grouped-query attention](javascript/README.md#how-do-i-split-and-merge-attention-heads), [apply rotary positions](javascript/README.md#how-do-i-apply-rotary-positions), [gate a feed-forward layer with SwiGLU](javascript/README.md#how-do-i-use-swiglu) or [share Safetensors weights with Rust and Python](https://hupe1980.github.io/nuvec/docs/io/#how-do-i-share-weights-across-languages).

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

Array operations build a graph. Read a scalar with `item()`, get an owned vector with `to_vec()`, or [reuse a Rust slice](https://hupe1980.github.io/nuvec/docs/arrays/#how-do-i-reuse-an-output-buffer) with `copy_to_slice(&mut output)`. [Arrays and indexing](https://hupe1980.github.io/nuvec/docs/arrays/) · [Dtype conversion and promotion](https://hupe1980.github.io/nuvec/docs/arrays/#data-types)

For image models, see [convolution layouts and weight conversion](https://hupe1980.github.io/nuvec/docs/arrays/#convolutions).

## Training and regression

Fit the same dense layer in [Rust](https://hupe1980.github.io/nuvec/docs/neural-networks/#fit-a-dense-layer), [Python](https://hupe1980.github.io/nuvec/docs/python/#fit-a-dense-layer) or [JavaScript](https://hupe1980.github.io/nuvec/docs/javascript/#fit-a-dense-layer). All three compute weight and bias gradients in one reverse pass. The JavaScript example uses `materialize()` to keep only the current parameters across 100 updates.

- [Batch aligned arrays](https://hupe1980.github.io/nuvec/docs/io/#how-do-i-batch-training-arrays) with `nuvec::data::Batches`. [Stream NumPy rows](https://hupe1980.github.io/nuvec/docs/io/#how-do-i-read-numpy-files-larger-than-memory) when the dataset exceeds memory.
- [Detect objects and estimate human poses](examples/yolo/README.md) with YOLOv8n on CPU or Metal.
- [Train a digit classifier](crates/nuvec-nn/examples/mnist.rs) with shuffled samples. [Resume Adam training](https://hupe1980.github.io/nuvec/docs/neural-networks/#how-do-i-resume-mnist-training) at the next batch.
- [Fit a regression or forecast a time series](https://hupe1980.github.io/nuvec/docs/forecasting/). Use `linalg::lstsq` for least squares or `linalg::weighted_lstsq` for row weights.

## Models

[Rank local passages with Qwen3 embeddings](https://hupe1980.github.io/nuvec/docs/llm/#how-do-i-rank-local-passages) on CPU or Metal. The Rust [example](crates/nuvec-lm/examples/embed.rs) reads the original checkpoint and returns passage indices and cosine scores.

On CPU, [four-bit projections](https://hupe1980.github.io/nuvec/docs/quantization/) can decode a single float32 or bfloat16 row directly from packed weights. On NVIDIA, [run Qwen3-0.6B](https://hupe1980.github.io/nuvec/docs/llm/#run-qwen3-on-cuda) with the Rust example or the Python CUDA build.

Use [`nuvec-nn`](https://hupe1980.github.io/nuvec/docs/neural-networks/) for layers and optimizers. [`nuvec-lm`](https://hupe1980.github.io/nuvec/docs/llm/) runs local checkpoints, batches requests and trains LoRA adapters.

```sh
hf download mlx-community/Qwen3-8B-4bit
cargo run --release -p nuvec-lm --example generate -- \
  --model mlx-community/Qwen3-8B-4bit --inspect
cargo run --release -p nuvec-lm --example generate -- \
  --model mlx-community/Qwen3-8B-4bit --prompt "Write a haiku about Rust"
```

After the explicit download, inspection and generation work offline. Inspection reports missing files and the original weight layout. It reads metadata only and cannot predict peak memory. To stream from Rust with the default chat feature, add `nuvec-lm` to your dependencies.

```rust,no_run
use nuvec_lm::{LocalModel, Prompt};

fn main() -> nuvec::Result<()> {
    let model = LocalModel::open("mlx-community/Qwen3-8B-4bit")?;
    let stream = model.stream_text(Prompt::Chat("Write a haiku about Rust"), Default::default())?;
    for chunk in stream {
        print!("{}", chunk?);
    }
    Ok(())
}
```

Use `Prompt::Raw` for preformatted input or `model.generate_text` to collect the response. To hide a delimiter, pass `--stop "<END>"` to the generate example. [Stop strings and streaming latency](https://hupe1980.github.io/nuvec/docs/llm/#stop-strings-and-streaming-latency)

## Which device will run my arrays?

Run `python -m nuvec` or call `nuvec::device_report()` in Rust. [Choose a ready device](https://hupe1980.github.io/nuvec/docs/gpu/#which-backend-is-selected) with `nv.device("cpu")` in Python or `with_stream` in Rust.

On CUDA, send a single row as `[1, K]`. If several inputs are ready together, [batch them as rows](https://hupe1980.github.io/nuvec/docs/gpu/#should-i-batch-cuda-requests). Nuvec [selects the projection kernel](https://hupe1980.github.io/nuvec/docs/gpu/#which-precision-does-cuda-use) and reuses compiled functions automatically. For ReLU, write `x.maximum(0.0)` in Rust or `nv.relu(x)` in Python.

For CUDA, [compare builds with MLX and review saved timings offline](https://hupe1980.github.io/nuvec/docs/gpu/#how-do-i-compare-two-cuda-builds-with-mlx), [inspect the graph offline](https://hupe1980.github.io/nuvec/docs/gpu/#can-i-inspect-cuda-operations-on-a-cpu-machine) and [verify a projection on the GPU](https://hupe1980.github.io/nuvec/docs/gpu/#does-nuvec-support-cuda). A `candidate` graph fits the operation profile. [Qualified-only execution](https://hupe1980.github.io/nuvec/docs/gpu/#how-do-i-require-qualified-cuda-execution) checks device zero, stream zero and default float32 math on NVIDIA A40 and L4 with driver 595.112.07. Build with CUDA 13.2 on Linux x86-64.

Use `nuvec::schedule(&outputs).validate()?` or `nv.validate(result)` to check a graph before running it.

In Rust, [`async_eval` submits work](https://hupe1980.github.io/nuvec/docs/arrays/#when-does-computation-finish). Check the result with `eval()?` or a read. In Python, `nv.eval(result)` waits for every output in a gradient tuple. [Time a lazy array](https://hupe1980.github.io/nuvec/docs/benchmarks/#how-do-i-time-a-lazy-array) with a fresh result on each iteration.

For changing batch sizes, [inspect trace reuse](https://hupe1980.github.io/nuvec/docs/compile/#why-does-my-function-trace-again) and [check live memory](https://hupe1980.github.io/nuvec/docs/testing/#how-do-i-check-memory-after-repeated-requests).

For a pinned Rust checkpoint, [verify the exact bytes you load](https://hupe1980.github.io/nuvec/docs/io/#how-do-i-verify-a-checkpoint-before-loading-it) with `nuvec::io::load_safetensors_checked`.

### Reuse packed weights

Check four-bit packing with `python -m nuvec --check cpu --workload packed`. Inspect packed storage with `packed.nbytes` in Python or `packed.nbytes()?` in Rust.

In JavaScript, [load named four-bit layers from one file](javascript/README.md#load-several-packed-layers-from-one-file) and chain them with `nn.Sequential` and optional ReLU or GELU. WebGPU reads back only the final output. In a development checkout, append [`softmax()`](javascript/README.md#how-do-i-get-class-probabilities-in-the-browser) for class probabilities on Wasm CPU or browser WebGPU.

Use [`nv.Quantized.concat_rows([q, k, v])`](https://hupe1980.github.io/nuvec/docs/python/#how-do-i-combine-packed-projections) for compatible projections that share an input. [Measure the tradeoff](https://hupe1980.github.io/nuvec/docs/benchmarks/#how-does-batch-size-affect-packed-projections) on your device.

## Building and testing

```sh
git clone https://github.com/hupe1980/nuvec
cd nuvec
just ci
```

Install `just`, `cargo-deny`, `jq` and nightly Miri. Rustup selects the pinned compiler.

To test the minimum compiler, [run the consumer check](https://hupe1980.github.io/nuvec/docs/getting-started/#how-do-i-check-compiler-compatibility) with `just msrv`. It builds a separate consumer and leaves your checkout unchanged.

On macOS, run `xcodebuild -downloadComponent MetalToolchain` to compile shaders at build time. Set `NUVEC_REQUIRE_METALLIB=1` to require precompilation and [avoid a slow first GPU request](https://hupe1980.github.io/nuvec/docs/llm/#first-gpu-request).

See [Contributing](CONTRIBUTING.md) for focused checks. Use `just test-scripts` for script checks. [Test the WebGPU decoder without downloading weights](https://hupe1980.github.io/nuvec/docs/testing/#how-do-i-test-the-webgpu-decoder). [Check the shared version](https://hupe1980.github.io/nuvec/docs/testing/#how-do-i-check-package-versions) before comparing builds. With Nuvec and NumPy installed, run `python scripts/benchmarks/packed.py cpu --rows 1 2 4 8` to compare packed and dense projections. For NVIDIA, [compare CUDA execution and readback with MLX](https://hupe1980.github.io/nuvec/docs/gpu/#how-do-i-compare-two-cuda-builds-with-mlx) or [measure a compiler change](https://hupe1980.github.io/nuvec/docs/gpu/#did-changing-the-rust-compiler-affect-cuda-latency). See the [script guide](scripts/README.md) for other benchmarks and focused tests.

[Testing guide](https://hupe1980.github.io/nuvec/docs/testing/) · [Benchmark four-bit projections](https://hupe1980.github.io/nuvec/docs/benchmarks/#how-do-i-isolate-four-bit-projections) · [Compare decode speed](https://hupe1980.github.io/nuvec/docs/benchmarks/#run-a-comparison) · [Profile the first token](https://hupe1980.github.io/nuvec/docs/benchmarks/#where-does-first-token-time-go)

## API stability

Minor releases may break the pre-1.0 API. Semantic versioning covers the `nuvec` facade and `nuvec-lm`. Raising the minimum Rust version requires a minor release. [Changelog](https://github.com/hupe1980/nuvec/blob/main/CHANGELOG.md)

## 📄 License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or [MIT license](LICENSE-MIT), at your option. Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in this work, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.

Code ported from MLX and mlx-lm keeps its MIT attribution ([THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES)). nuvec is not affiliated with Apple.
