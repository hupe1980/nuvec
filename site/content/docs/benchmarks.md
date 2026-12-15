+++
title = "Benchmarks"
description = "Measure model throughput, latency, memory and Metal kernel timings against MLX on the same Mac."
weight = 120
[extra]
group = "Project"
+++

For tall regression and raw quantile forecasts see [Regression and forecasting](@/docs/forecasting.md).

## Run a comparison

Install `uv` and cache the Qwen3-8B-4bit and Qwen3-30B-A3B-4bit checkpoints from `mlx-community`. Run the smoke tier on an Apple Silicon Mac. The quick tier adds Qwen3.5 and gpt-oss.

```sh
just bench-parity --tier smoke
just bench-parity --tier quick --out target/quick.json
just bench-validate target/quick.json
```

The runner uses identical prompt token IDs for every engine. Warm-load comparisons run all six orders of nuvec, the previous release and MLX. Decode measures output tokens per second after prefill. Time to first token includes prefill. Warm load starts with cached files and ends at the first generated token. Each record identifies the model, builds, hardware and samples. [Benchmark archive](/nuvec/benchmarks/index.json)

## Replay Qwen hybrid decode

The benchmark and replay recipes use CPython 3.13 for the pinned MLX stack. The offline checker uses the standard library.

Use this focused check to investigate a long-prompt slowdown on the same M4 Pro that produced the quick report. Keep both tagged builds in the benchmark cache. Keep the power source unchanged from the quick report, with low power mode and profiling off. Use AC power for attribution. Battery runs are labeled `battery diagnostic` and always skip profiling. The collector checks the power source before and after each decode. The commands require a local Qwen3.5-9B-4bit snapshot at revision `8b2b98c00a6b4d291155e4890773ca8f769aee53`. Use a fresh output path for each run.

```sh
mkdir -p .qualification
just bench-parity --tier quick --nuvec-ref v0.17.0 --baseline v0.16.0 --out .qualification/quick-017.json
just hybrid-decode collect .qualification/quick-017.json --out .qualification/hybrid.json
just hybrid-decode check .qualification/hybrid.json --quick .qualification/quick-017.json
```

Collection checks the cached executables, tokenizer probes, local model files and prompt IDs before measuring. A complete quick report with a regression can still be investigated. The offline check uses Python without importing MLX or starting workers. Supply the original trusted quick report. A failed collection preserves completed observations. Repeat with a new filename.

Each session runs all six orders of nuvec, the previous release and mlx-lm. Session two runs those orders in reverse. Offline validation rejects a copied first session and missing quick benchmark samples. Every decode worker warms up once, then generates 128 tokens per prompt at lengths 25, 961 and 3,841. The report retains the generated IDs and measures 127 intervals after the first token. Load time comes from a separate process. Decode RSS and allocator peaks are distinct byte counters. Nuvec includes mapped weights in its peak. Swap is system-wide.

The JSON gives two ratios per session. `ratio` compares median nuvec throughput with mlx-lm. `vs_previous` compares it with the previous tag. Profile only if both long-prompt sessions on AC power fall below 0.98. Mixed outcomes are inconclusive. For the 3,841-token prompt, `attribution` indicates whether to skip profiling, profile matching token paths, or replay a fixed continuation when the engines diverge. `first_difference` counts from zero. The focused run captures IDs and leaves the original quick verdict unchanged.

## Read the results

MLX-relative throughput uses median samples. For release comparisons, the runner compares each build’s best sample and confirms a miss with another pass. The previous-release thresholds are 0.95× for smoke and 0.97× for quick. Use `--baseline TAG` to select the comparison release.

`just qualify-mlx` checks numerical agreement separately using 336 CPU and Metal fixture rows and 16 greedy prompts on two cached Qwen checkpoints. Use `--fixture-only` to run without model weights. See [testing](@/docs/testing.md) for preflight, report storage and interrupted runs.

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
