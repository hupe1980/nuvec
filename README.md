<div align="center">

# ⚡ nuvec

**Lazy arrays, autodiff and local inference for Rust and Python.**

[![CI](https://github.com/hupe1980/nuvec/actions/workflows/ci.yml/badge.svg)](https://github.com/hupe1980/nuvec/actions/workflows/ci.yml)
[![Docs](https://img.shields.io/badge/docs-hupe1980.github.io%2Fnuvec-blue)](https://hupe1980.github.io/nuvec)
[![License](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-green)](#-license)
![Rust 1.99+](https://img.shields.io/badge/rust-1.99%2B-orange)
![Apple Silicon](https://img.shields.io/badge/platform-Apple%20Silicon%20%C2%B7%20Metal-black)

[Documentation](https://hupe1980.github.io/nuvec/docs/) · [Getting started](https://hupe1980.github.io/nuvec/docs/getting-started/) · [Benchmarks](https://hupe1980.github.io/nuvec/docs/benchmarks/) · [Replay Qwen3 decode](https://hupe1980.github.io/nuvec/docs/benchmarks/#replay-qwen3-long-decode) · [Qwen3.5 hybrid decode](https://hupe1980.github.io/nuvec/docs/benchmarks/#replay-qwen-hybrid-decode)

</div>

nuvec builds computation graphs and runs them on the CPU or Apple Metal. Use `grad` for derivatives, `vmap` for batching and `compile` for fusion. Metal requires Apple Silicon and macOS 15+. Linux defaults to CPU.

[Experimental CUDA](https://hupe1980.github.io/nuvec/docs/gpu/#does-nuvec-support-cuda) supports selected float32 operations on Linux. Use the Rust `cuda` feature or [build a private Python wheel](https://hupe1980.github.io/nuvec/docs/python/#how-do-i-run-python-on-cuda).

## Python quick start

Install with `python -m pip install "nuvec>=0.20"` on CPython 3.11+.

```python
import nuvec as nv

x = nv.array([1.0, 2.0, 3.0])
value, gradient = nv.value_and_grad(lambda a: (a * a).sum())(x)
assert value.item() == 14
assert gradient.tolist() == [2.0, 4.0, 6.0]
```

[Check the installed wheel](https://hupe1980.github.io/nuvec/docs/python/#how-do-i-check-an-installed-wheel) with `python -m nuvec`.

[Python guide](https://hupe1980.github.io/nuvec/docs/python/) · [Compile a loss and gradients](https://hupe1980.github.io/nuvec/docs/python/#how-do-i-compile-a-loss-and-its-gradients) · [PyPI](https://pypi.org/project/nuvec/)

## Rust quick start

Use Rust 1.99 or newer.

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

Array operations build a graph. Reading a result with `item()` or `to_vec()` evaluates it and reports shape or dtype errors with the original call site. [Arrays and indexing](https://hupe1980.github.io/nuvec/docs/arrays/)

## Regression and forecasting

Use `linalg::lstsq` for one or more responses. The fit includes numerical rank, singular values and residual sums. For row weights, use Rust’s `linalg::weighted_lstsq` or Python’s `nv.linalg.lstsq(x, y, sample_weight=w)`.

```rust
use nuvec::{Array, Result, linalg};

fn main() -> Result<()> {
    let x = Array::from_slice(&[1.0f64, 0.0, 1.0, 1.0, 1.0, 2.0], [3, 2]);
    let y = Array::from([1.0f64, 3.0, 5.0]);
    let fit = linalg::lstsq(&x, &y, Default::default())?;
    assert!(fit.is_full_rank());
    println!("coefficients {:?}", fit.coefficients.to_vec::<f64>()?);
    println!("singular values {:?}", fit.singular_values.to_vec::<f64>()?);
    Ok(())
}
```

[Regression and forecasting](https://hupe1980.github.io/nuvec/docs/forecasting/) covers rank tolerance, the tall benchmark and Chronos-2 inference. Run the [12-block Python forecast](https://hupe1980.github.io/nuvec/docs/forecasting/#how-do-i-check-a-python-wheel) on CPU, Metal or experimental CUDA and compare all 21 quantiles with the official pipeline. [Use your own observations and weather](https://hupe1980.github.io/nuvec/docs/forecasting/#how-do-i-forecast-my-own-delivery-window) to get 96 delivery intervals in the requested quantile order.

## Models

Use `nuvec-nn` for neural-network layers, optimizers and compiled training steps. Use `nuvec-lm` to generate text from a local checkpoint, batch requests or train a LoRA adapter on quantized experts. [Model guide](https://hupe1980.github.io/nuvec/docs/llm/) · [Adapter training](https://hupe1980.github.io/nuvec/docs/neural-networks/#find-a-training-workload-that-fits) · [Check the scorer without weights](https://hupe1980.github.io/nuvec/docs/neural-networks/#how-do-i-test-the-rust-scorer-without-a-model) · [Compare three training choices](https://hupe1980.github.io/nuvec/docs/neural-networks/#did-instruction-training-improve-rust-answers)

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

Use `nuvec::device_report()` in Rust or `nuvec.device_report()` in Python. Check readiness before selecting a backend. A failed Python selection leaves the current device active. [Diagnose GPU errors](https://hupe1980.github.io/nuvec/docs/python/#why-is-my-gpu-unavailable). In Python, select a ready backend with [`nv.device(report.backend)`](https://hupe1980.github.io/nuvec/docs/python/#how-do-i-select-a-device). [Device guide](https://hupe1980.github.io/nuvec/docs/gpu/#which-backend-is-selected)

Check a pending computation without starting it with `nuvec::schedule(&outputs).validate()?` or `nv.validate(*outputs)`. Pass an entire gradient result to `nv.validate(result)` and `nv.eval(result)`. The first checks pending work. The second waits for all outputs. [Graph checks and explicit reads](https://hupe1980.github.io/nuvec/docs/python/#how-can-i-check-a-graph-without-running-it)

Resolve an explicit worker with `Device::from_backend("cuda")?` before entering `with_stream`. [Device facts and current limits](https://hupe1980.github.io/nuvec/docs/gpu/#can-i-run-a-quantized-decoder-on-cuda) explain why a successful probe alone cannot establish model support.

In Rust, `nuvec::metal::NAX_MODE` reports how the accelerator library was packaged without opening a device. Check `nuvec::metal::nax().is_active()` for runtime use.

### Reuse packed weights

Use affine quantization in Rust or Python. Check a tiny four-bit product with `python -m nuvec --check cpu --workload packed`. Use `nv.validate(packed)` to check component graphs and `nv.eval(packed)` to finish packing. Inspect logical weight bytes with `packed.nbytes` in Python or `packed.nbytes()?` in Rust. On little-endian CPUs, a contiguous float32 vector or single row (including `[1, 1, K]`) can read transposed group-64 four-bit weights directly. The [Python example](https://hupe1980.github.io/nuvec/docs/python/#how-do-i-reuse-packed-weights) compares against restored weights. See the [CUDA format limits](https://hupe1980.github.io/nuvec/docs/gpu/#can-i-run-a-quantized-decoder-on-cuda) before selecting a backend.

## Building and testing

```sh
git clone https://github.com/hupe1980/nuvec
cd nuvec
just ci
```

Install `just`, `cargo-deny`, `jq` and nightly Miri to run the local CI checks. Rustup selects the pinned compiler. Install Apple's Metal toolchain with `xcodebuild -downloadComponent MetalToolchain` for ahead-of-time kernel compilation. Without it, the first GPU operation can spend considerable time compiling embedded shaders. Use `NUVEC_REQUIRE_METALLIB=1` when building to require precompilation. [Check your build mode](https://hupe1980.github.io/nuvec/docs/llm/#first-gpu-request)

Use `just test-scripts` for script checks. The [script guide](scripts/README.md) lists benchmarks, fixture generators and focused tests.

[Testing guide](https://hupe1980.github.io/nuvec/docs/testing/) · [Benchmark guide](https://hupe1980.github.io/nuvec/docs/benchmarks/)

## API stability

Minor releases may break the pre-1.0 API. Semantic versioning covers the `nuvec` facade and `nuvec-lm`. Raising the minimum Rust version requires a minor release. [Changelog](https://github.com/hupe1980/nuvec/blob/main/CHANGELOG.md)

## 📄 License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or [MIT license](LICENSE-MIT), at your option. Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in this work, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.

Code ported from MLX and mlx-lm keeps its MIT attribution ([THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES)). nuvec is not affiliated with Apple.
