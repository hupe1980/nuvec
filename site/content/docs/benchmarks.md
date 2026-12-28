+++
title = "Benchmarks: how to measure nuvec against MLX"
description = "How to time lazy arrays, projections, compiled steps and language model throughput in nuvec and compare them with MLX on the same machine."
weight = 120
[extra]
group = "Project"
+++

These are results against MLX on the same machine, and the commands to repeat them. Time a fresh result that you wait for, run each library in its own process and alternate the order.

## How fast are language models on CUDA?

On an NVIDIA A40, nuvec 0.29.0 and mlx-lm 0.32.2 on MLX 0.33.0 with four-bit checkpoints, the better of two runs in turns, in milliseconds:

| Model | Prompt tokens | First token: nuvec | MLX | Each later token: nuvec | MLX |
|---|---:|---:|---:|---:|---:|
| Qwen3-0.6B | 5 | 8.3 | 15.2 | 2.2 | 4.7 |
| Qwen3-0.6B | 128 | 13.6 | 19.2 | 2.2 | 4.7 |
| Qwen3-0.6B | 512 | 18.7 | 28.4 | 2.2 | 5.6 |
| Qwen3-8B | 5 | 23.3 | 55.4 | 9.4 | 10.1 |
| Qwen3-8B | 128 | 53.3 | 68.3 | 9.5 | 10.4 |
| Qwen3-8B | 512 | 119.3 | 195.4 | 9.9 | 10.8 |

Long conversations on an NVIDIA RTX 3090 Ti, nuvec 0.31.0 against the same mlx-lm, the better of two runs of 512 tokens, in tokens per second:

| Model | Prompt tokens | Prompt: nuvec | mlx-lm | Decoding: nuvec | mlx-lm |
|---|---:|---:|---:|---:|---:|
| Qwen3-8B | 512 | 3,699 | 2,776 | 140 | 114 |
| Qwen3-8B | 8,192 | 4,102 | 3,936 | 110 | 100 |
| Qwen3-8B | 16,384 | 3,573 | 3,371 | 89 | 86 |
| Qwen3.5-4B | 512 | 5,762 | 394 | 205 | 91 |
| Qwen3.5-4B | 8,192 | 6,602 | 352 | 183 | 87 |
| Qwen3.5-4B | 16,384 | 6,167 | 348 | 165 | 81 |

To compare on your own GPU, alternate the two commands:

```sh
nuvec bench mlx-community/Qwen3-8B-4bit -p 512 -g 128 -n 5
mlx_lm.benchmark --model mlx-community/Qwen3-8B-4bit -p 512 -g 128 -n 5
```

## How fast is the first token on a Mac?

On an M4 Pro (20 GPU cores, 48 GB), nuvec 0.29.0 against mlx-lm 0.32.2 on MLX 0.33.0, best of 4 to 10 runs in fresh processes with alternating order, in milliseconds:

| Prompt tokens | gpt-oss-20b (MXFP4): nuvec | mlx-lm | Qwen3-30B-A3B (4 bits): nuvec | mlx-lm | Qwen3-8B (4 bits): nuvec | mlx-lm |
|---:|---:|---:|---:|---:|---:|---:|
| 32 | 78 | 156 | 84 | 116 | 96 | 108 |
| 128 | 177 | 197 | 182 | 209 | 283 | 307 |
| 512 | 528 | 580 | 529 | 576 | 1,027 | 1,091 |

Mixture-of-experts models gain most on short prompts, where each expert sees only a few tokens. nuvec sizes its matrix tiles by those rows.

## How fast are batched requests on a Mac?

Milliseconds per step, which gives every request one token, on the same M4 Pro against mlx-lm's `BatchGenerator`, 200-token prompts:

| Model (4 bits) | Requests | nuvec | mlx-lm |
|---|---:|---:|---:|
| Qwen3-0.6B | 8 | 4.2 | 4.8 |
| Qwen3-0.6B | 32 | 14.2 | 14.6 |
| Qwen3-8B | 8 | 25.3 | 27.4 |
| Qwen3-8B | 16 | 44.8 | 46.1 |
| Qwen3.5-9B | 8 | 31.4 | 29.9 |

[Serve many requests](@/docs/serving.md) shows the code.

## How fast are Fourier transforms on a Mac?

Milliseconds for 32 MB of input on an M4 Pro (20 GPU cores), float32 and complex64, against MLX 0.33.0. Spectrograms are of 8 signals of 480,000 samples.

| Transform | nuvec | MLX | Relative error, nuvec | MLX |
|---|---:|---:|---:|---:|
| `fft`, 400 values | 0.33 | 0.33 | 1.1e-7 | 3.4e-7 |
| `fft`, 1,024 | 0.33 | 0.33 | 1.1e-7 | 3.0e-7 |
| `rfft`, 1,024 | 0.33 | 0.33 | 1.1e-7 | 2.9e-7 |
| `rfft`, 1,009 (a prime) | 0.42 | 0.46 | 1.8e-7 | 5.1e-7 |
| `irfft`, 65,536 | 1.02 | 1.36 | 1.2e-7 | 2.7e-7 |
| `fft2`, 1,024 × 1,024 | 0.70 | 0.66 | 1.6e-7 | 4.6e-7 |
| `stft`, 400 every 160 | 0.54 | 1.16 | | |
| `stft`, 2,048 every 512 | 0.60 | 1.59 | | |

Transforms up to 4,096 values take as long as copying the array: memory bandwidth is the limit for both libraries.

```sh
python scripts/benchmarks/fft.py            # every case
python scripts/benchmarks/fft.py "stft 400"
```

## How do I time a lazy array?

Evaluate the inputs once. Build a fresh result inside each timed iteration and stop the clock after `eval()` returns. Reusing an evaluated result measures a cache hit.

```rust
use nuvec::prelude::*;
use std::time::Instant;

fn main() -> nuvec::Result<()> {
    let x = array![[1.0, 2.0], [3.0, 4.0]];
    x.eval()?;
    for _ in 0..3 {
        let start = Instant::now();
        let y = x.matmul(&x);
        y.eval()?;
        let elapsed = start.elapsed();
        assert_eq!(y.to_vec::<f32>()?, [7.0, 10.0, 15.0, 22.0]);
        println!("{elapsed:?}");
    }
    Ok(())
}
```

This includes graph construction and execution. Move the host read inside the timer to measure time until the values are usable on the CPU. For multiple outputs, wait for the whole result with `nuvec::eval(&outputs)?`.

Report the first call separately from warm runs. When profiling individual stages, compare the total against a run with only the final wait. Intermediate waits can change GPU scheduling.

## Which command measures what?

Run these from a checkout. Set `MODEL_DIR` to a local model directory.

| Question | Command |
|---|---|
| Is a model as fast as with mlx-lm? | `nuvec bench MODEL -p 2048 -g 128` against `mlx_lm.benchmark --model MODEL -p 2048 -g 128` |
| How long do loading, the first token and each later token take? | `cargo run --release -p nuvec --example bench -- --model "$MODEL_DIR" --text "Hello" --max-tokens 64 --ignore-eos` |
| Where does the first token's time go? | `cargo run --release -p nuvec --example ttft_parts -- --model "$MODEL_DIR" --ids-file ids.txt` against `scripts/benchmarks/ttft_parts.py` |
| Does compiling an Adam step help? | `just bench-compile --adam` |
| Does compiling a gradient help? | `python3 python/benchmarks/run_gradient_cost.py --help` |
| How fast are products and quantized products? | `just bench-gemm` and `just bench-quant` |
| How do four-bit weights compare with dense ones? | `python scripts/benchmarks/packed.py cpu --short-batches`, or `metal`, `cuda`, `mlx-cpu`, `mlx-metal` |
| How much memory does training need? | `just training-capacity --budget 6GiB --out target/capacity.json` |
| How long does a forecast take? | `python scripts/forecasting/chronos_patch.py cpu /path/to/model.safetensors --block` ([guide](@/docs/forecasting.md)) |

Compare output tokens before speed: two runs that generate different text do different work. The first call includes compilation, so report it on its own.

## How do I measure in a browser?

Start the timer before the call and stop when the result is in host memory. `cache.attend()` and `nv.withDevice` calls resolve then. Report the first call separately, then the median and the 95th percentile of warm calls. For cancellation, time from `abort()` to the rejection.

A trace shows where the time goes: on WebGPU, the wait in `mapAsync()` includes GPU work that is not finished. Expect one read per result. The [classifier comparison](https://github.com/hupe1980/nuvec/tree/main/site/demo#compare-completed-predictions) alternates two builds and reports the gap between the two orders. A difference smaller than that gap is noise.

## Which runs are published?

The [benchmark archive](../../benchmarks/index.json) holds matched runs with the hardware, the commit and the model revisions. [Releasing](https://github.com/hupe1980/nuvec/blob/main/RELEASING.md#reference-measurements) describes how they are made. `just qualify-mlx` checks numerical agreement with MLX separately ([testing](@/docs/testing.md)).
