+++
title = "Getting started with Rust"
description = "Create a Rust project, evaluate a lazy array, compute a gradient and generate text on CPU or Apple Metal."
weight = 10
[extra]
group = "Start"
+++

Start with the `nuvec` crate for arrays and gradients. Add layers and language models only when you need them.

[Choose a package and check your workload](@/docs/gpu.md#which-package-should-i-install) before selecting a GPU.

## Requirements

- A Mac with Apple Silicon (M1 or later) and **macOS 15** or newer for the GPU.
- Rust **1.97** or newer ([rustup](https://rustup.rs)).
- Optional: Apple's Metal toolchain (`xcodebuild -downloadComponent MetalToolchain`). It precompiles shaders during the build. Without it, the first GPU operation compiles the embedded shaders.

Linux uses the CPU by default. Enable the [CUDA feature](@/docs/gpu.md#does-nuvec-support-cuda) for supported NVIDIA operations.

## Install

```sh
cargo new first-array
cd first-array
cargo add nuvec
cargo add nuvec-nn     # optional: layers and optimizers
cargo add nuvec-lm     # optional: the LLM runtime
```

After the gradient check, [load a four-bit classifier and predict three digits](@/docs/first-prediction.md#rust).

## Your first computation

Replace `src/main.rs` with this example and run `cargo run`.

```rust
use nuvec::prelude::*;
use nuvec::grad;

fn main() -> Result<()> {
    let x = array![1.0, 2.0, 3.0];          // float32, shape [3]
    let y = (&x * 2.0 + 1.0) * &x;
    assert_eq!(y.to_vec::<f32>()?, [3.0, 10.0, 21.0]);

    let f = |x: &Array| x.multiply(x).sum(..); // sum(x²) over all axes
    assert_eq!(grad(f)(&x)?.to_vec::<f32>()?, [2.0, 4.0, 6.0]);
    Ok(())
}
```

Array methods such as `x.multiply(x).sum(..)` build a graph. Floating scalars like `2.0` adopt the array’s dtype. Call `to_vec()?` to evaluate the graph and copy the result into a Rust vector.

Shape and dtype errors include the source location. Use `check()?` to inspect them before execution or handle them when you evaluate the result. [Error handling](@/docs/arrays.md#errors)

## Choosing a device

```rust
use nuvec::prelude::*;
use nuvec::{Device, Stream, set_default_stream};

let x = array![1.0, 2.0, 3.0];
let y = with_stream(Device::cpu(), || x.exp().sum(..)); // built for the CPU
set_default_stream(Stream::default_for(Device::cpu())); // this thread now uses the CPU
# assert!((y.item::<f32>().unwrap() - 30.192_875).abs() < 1e-4);
```

`with_stream` runs a closure on another device and restores the previous default afterwards. The default stream is per thread. Operations without a GPU kernel (for example on `float64`) run on the CPU over the same memory, so they work everywhere.

## Generate text

With a model in your local Hugging Face cache (for example `hf download mlx-community/Qwen3-8B-4bit`):

```rust,no_run
use nuvec_lm::{GenerateOptions, StreamDecoder, generate, load};

fn main() -> nuvec::Result<()> {
    let (model, tokenizer) = load("mlx-community/Qwen3-8B-4bit")?;
    let prompt = tokenizer.encode("The three laws of thermodynamics are");
    let options = GenerateOptions { max_tokens: 64, ..Default::default() };
    let mut text = StreamDecoder::default();
    for id in generate(&model, &prompt, options)? {
        print!("{}", text.push(&tokenizer, id?));
    }
    println!("{}", text.finish());
    Ok(())
}
```

Or run the bundled example, which prints mlx-lm-style statistics:

```sh
cargo run --release -p nuvec-lm --example generate -- \
    --model mlx-community/Qwen3-8B-4bit --prompt "Write a haiku about Rust"
```

## Next steps

- [Arrays](@/docs/arrays.md): dtypes, promotion, broadcasting, views and indexing.
- [Transforms](@/docs/transforms.md): `grad`, `vjp`, `jvp`, `vmap` and custom rules.
- [Neural networks](@/docs/neural-networks.md): modules, layers and optimizers.
- [LLM runtime](@/docs/llm.md): models, sampling and speculative decoding.

## How do I check compiler compatibility?

Use Rust 1.97 or newer. From a Git checkout, run `just msrv` with [just](https://just.systems/) and rustup installed. The check builds a separate application against the local crate with a fresh dependency lockfile and verifies a float32 readback.
