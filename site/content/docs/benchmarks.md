+++
title = "Benchmarks"
description = "Measure model throughput, latency, memory and Metal kernel timings against MLX on the same Mac."
weight = 120
[extra]
group = "Project"
+++

## Run a comparison

Install `uv` and cache the Qwen3-8B-4bit and Qwen3-30B-A3B-4bit checkpoints from `mlx-community`. Run the smoke tier on an Apple Silicon Mac. The quick tier adds Qwen3.5 and gpt-oss.

```sh
just bench-parity --tier smoke
just bench-parity --tier quick --out target/quick.json
just bench-validate target/quick.json
```

The runner uses identical prompt token IDs for every engine. Warm-load comparisons run all six orders of nuvec, the previous release and MLX. Decode measures output tokens per second after prefill. Time to first token includes prefill. Warm load starts with cached files and ends at the first generated token. Each record identifies the model, builds, hardware and samples. [Benchmark archive](/nuvec/benchmarks/index.json)

## Read the results

MLX-relative throughput uses median samples. For release comparisons, the runner compares each build’s best sample and confirms a miss with another pass. The previous-release thresholds are 0.95× for smoke and 0.97× for quick. Use `--baseline TAG` to select the comparison release.

`just qualify-mlx` checks numerical agreement separately using 336 CPU and Metal fixture rows and 16 greedy prompts on two cached Qwen checkpoints. Use `--fixture-only` to run without model weights.

## Attention gradients

FP32 score reconstruction improves half-precision gradients and changes backward latency. On a 20-core M4 Pro, unrestricted FP16 attention and gradients at 2,048 tokens took 56.32 ms with the corrected arithmetic versus 47.53 ms on v0.16.0. The workload used four rows, 16 query heads, eight KV heads and a head dimension of 64. [Timing and allocation samples](/nuvec/experiments/attention-release-review-ac-m4-pro.json)

## Other workloads

| Workload | Command |
|---|---|
| Short transposed matrix products | `just bench-gemm qk14 skinny9 skinny14 skinny15` |
| Quantized matrix products | `just bench-quant gqmm` |
| Adapter training under a memory limit | `just training-capacity --budget 6GiB --out target/capacity.json` |
| Held-out loss and executable Rust completions | `just adapter-quality` and `just rust-completions` |

For decode throughput, prefill, peak memory and first-token latency on a particular model, use `just bench-parity --help` to select records and workloads. [Training guide](@/docs/neural-networks.md#find-a-training-workload-that-fits)
