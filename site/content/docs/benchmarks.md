+++
title = "Benchmarks: how to measure nuvec against MLX"
description = "How to time lazy arrays, projections, compiled steps and language model throughput in nuvec and compare them with MLX on the same machine."
weight = 120
[extra]
group = "Project"
+++

Time a fresh result that you wait for, run each engine in its own process and alternate the order. Compare nuvec with MLX on the same machine, not with earlier nuvec builds alone. The recipes below cover single arrays, CPU and GPU projections, compiled steps and whole language models. For regression and forecasting workloads, see [Regression and forecasting](@/docs/forecasting.md).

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

## How do I measure a completed prediction?

Start with a prepared input. Stop when every score is readable on the host. For the [four-bit digit classifier](@/docs/javascript.md#run-a-four-bit-digit-classifier), that means ten scores per image. Keep the model and device scope open, create a fresh computation each time and check every row against the reference.

Report model preparation and first use separately. For warm calls, compare median and p95 latency at the same batch size. Alternate which build runs first. If the result changes with execution order, repeat with identical builds before drawing a conclusion.

The [classifier comparison](https://github.com/hupe1980/nuvec/tree/main/site/demo#compare-completed-predictions) reports `order_gap`, the absolute difference between the two order medians. To test whether consecutive requests to the same worker affect the result, use `--schedule blocked` for both runs. This switches the leading worker only once. Keep the two schedules separate.

On WebGPU, trace a separate run. Expect a small startup read and one final score read. An extra read fails the transfer check even if the timing repeat cannot run.

## How do I compare browser projections?

Check identical float32 inputs against an independent float64 reference. For the [browser worker](@/docs/javascript.md#how-do-i-run-a-projection-off-the-main-thread), time the first call through the first correct result. Then use `nv.withDevice` and await each projection, including copies and messaging. For dense networks, compare one evaluation of the full graph with separate evaluations of each layer. Count readbacks, parameter uploads and changes in batch size.

| Question | Measurement |
|---|---|
| How much work fits in a second? | Time a batch of completed calls. Divide the count by elapsed seconds. |
| How long does one call take? | Report individual median and p95 with timer resolution. A zero tick means the duration was below the clock’s resolution. |
| Can the page keep drawing? | Compare frame intervals in a visible tab at idle and under load, then reverse the order. Discard runs interrupted by visibility changes. |
| How quickly can I cancel? | Time abort through rejection. Measure opening a fresh session separately. |

For cached attention, start the timer before `cache.attend()` and stop after it resolves. The result is already in host memory. Include `await result.eval()` if your application needs a separate flat copy. Timing just that copy misses the GPU work.

In a WebGPU trace, the wait for `mapAsync()` includes unfinished GPU work. Compare a copy of the same size without a compute pass before attributing the full wait to readback.

For Rust on Wasm, build the [standalone CPU kernels](https://github.com/hupe1980/nuvec/tree/main/crates/nuvec-cpu) with `cargo build --release -p nuvec-cpu --target wasm32-unknown-unknown`. Use a runtime with SIMD128. This target excludes native decompositions and the full lazy array API.

For a single float32 row, keep the input contiguous and the weights in row-major order. This lets the kernel borrow the input and write directly to the result. Benchmark transposed weights separately. Include any layout conversion that happens on every call.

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

## Does compilation make an Adam step faster?

From a checkout on Apple Silicon, run `just bench-compile --adam 16777216 float32 compiled`. Replace `compiled` with `eager` for the same inputs without compilation. To save all three sizes and both precisions, run `just bench-compile --adam > samples.txt`.

Read **completed** for the latency of one update including all three outputs. **Build** measures graph construction. **Burst** averages a sequence of updates with a final wait. First use includes compilation. Each paired ratio divides Nuvec time by MLX time. Below 1 means Nuvec took less time. Check both starting orders before drawing conclusions.

## How much time does a packed CPU projection spend inside the worker pool?

Run `just bench-packed > packed.tsv` from the checkout. The Rust benchmark alternates two calls to the same one-row kernel. Each of the 320 pairs records the Rayon worker count and three durations in nanoseconds.

| Field | Timed interval |
|---|---|
| `direct_ns` | Ordinary call from the caller |
| `scoped_ns` | Entire call through a Rayon scope |
| `worker_ns` | Kernel inside that scope |

Subtract `worker_ns` from `scoped_ns` within each pair to estimate time outside the worker body, including synchronization and clock reads. The direct call is a separate measurement. Use `RAYON_NUM_THREADS=4 just bench-packed > four.tsv` to test a specific pool size.

## How does batch size affect packed projections?

From a checkout with NumPy and Nuvec installed, compare resident four-bit and dense weights for a 4096-input, 1024-output projection. The default tests one and 16 rows. The sweep adds rows 2–8, 17 and 32. Use `--block` to include residual addition and ReLU before waiting for the result.

```sh
python scripts/benchmarks/packed.py cpu --short-batches
python scripts/benchmarks/packed.py cpu --short-batches --block
```

To isolate a batch size, use `--rows` instead of `--short-batches`. Supply distinct integers from 1 to 32. Cases run in the order given.

```sh
python scripts/benchmarks/packed.py cpu --rows 1 17
python scripts/benchmarks/packed.py cpu --rows 17 1
```

Repeat with the same build to measure run-to-run variation before comparing builds. If the variation is as large as the difference you want to measure, repeat on a quieter host.

Substitute `metal` or `cuda` on a supported installation. For an Apple Silicon comparison, use separate Python environments with the same NumPy version. Set `NUVEC_PYTHON` and `MLX_PYTHON` to their interpreter paths.

```sh
"$NUVEC_PYTHON" scripts/benchmarks/packed.py cpu --short-batches --block > nuvec-cpu.json
"$MLX_PYTHON" scripts/benchmarks/packed.py mlx-cpu --short-batches --block > mlx-cpu.json
"$NUVEC_PYTHON" scripts/benchmarks/packed.py metal --short-batches --block > nuvec.json
"$MLX_PYTHON" scripts/benchmarks/packed.py mlx-metal --short-batches --block > mlx.json
```

`mlx-cpu` selects the CPU stream even when MLX defaults to Metal. Omit `--block` on both sides to isolate the projection.

Compare matching workloads, shapes and routes in both process orders. Each JSON report identifies the runtime and hashes its native extension. The hash can distinguish same-version builds. It covers only the extension file. Review the architecture, logical CPU count and one-minute system load before and after the run. A missing load reading appears as `null`. Repeat noisy runs on a quiet machine.

Each route reports its first completed call, 40 warm samples, median and inclusive quartiles in nanoseconds. Host reads and reference checks happen outside the timer. Weight bytes exclude temporary buffers.

## When does compiling a gradient help?

Measure a complete step, including the wait for both gradients. For one-off work count the first trace. For a fit that repeats ten times compare the sum of ten calls. A fast warmed call can still lose over a short run.

The source checkout includes a paired benchmark. Set the three variables below to Python executables from separate environments containing the baseline Nuvec wheel, the candidate wheel and MLX, each with NumPy. Use the same Python version. For a quick comparison of the two modes on just the candidate, point all three variables to the candidate interpreter and keep the contrast filter.

```sh
python3 python/benchmarks/run_gradient_cost.py \
  --release "$RELEASE" --candidate "$CANDIDATE" --mlx "$MLX" \
  --contrast candidate-mode --device cpu --length 4096 gradient-run
python3 python/benchmarks/gradient_cost.py compare gradient-run/cpu-4096-candidate-mode/[1-6][AB].json
```

The runner uses a new directory and alternates process order across six pairs. In this contrast, A runs eagerly and B compiles. Each ratio divides B time by A time. Below 1 favors compilation. Read the separate totals at 1, 10, 100 and 1,000 calls. The warm statistic excludes the first 21 calls. Inputs are ready before timing, with host export and numerical checks outside the timer.

Repeat on Metal using a fresh directory. Remove the contrast filter for release, whole-result and MLX controls with the three separate environments. The comparison rejects incomplete or incompatible trial sets. Keep raw samples and repeat unexpected changes on a quiet machine.

## Chronos-2 input embedding

With nuvec, NumPy, safetensors and Python 3.11+ installed, run the residual projection on 208 masked time-series patches. Supply the [pinned checkpoint](@/docs/forecasting.md) from Amazon's Chronos-2 revision `29ec3766d36d6f73f0696f85560a422f50e8498c`.

```sh
python scripts/forecasting/chronos_patch.py cpu /path/to/model.safetensors
```

Choose `cpu`, `metal` or `cuda` and at most one option. Each mode starts with prepared patches and resident weights. The script checks every output against float64 NumPy and reports medians over 15 warm requests. Total time includes input placement, evaluation and host export. Process RSS includes reference calculations.

| Option | Work measured | Exported shape |
|---|---|---|
| Default | Embed 168 history and 40 future patches together | `(208, 768)` |
| `--split` | Embed each batch separately and restore series order | `(208, 768)` |
| `--qkv` | Insert a register after 42 history patches per series, normalize and project queries, keys and values | `(3, 4, 53, 768)` |
| `--attention` | Add rotary embeddings, unscaled time attention and its output residual | `(4, 53, 768)` |
| `--block` | Complete the first encoder block with group attention and the feed-forward residual | `(4, 53, 768)` |

### How do I check group isolation?

```sh
python scripts/forecasting/chronos_patch.py cuda /path/to/model.safetensors --block
```

At each timestamp, one target and its weather series form a pair. The block processes 106 independent pairs. After timing, the script sets the first group’s future temperature to zero and checks the result against a separate masked calculation. In the JSON `isolation` object, `paired_target_max_delta` must be positive and `other_group_max_delta` must be zero. Use the [wheel comparison](@/docs/forecasting.md#how-do-i-check-a-python-wheel) to check raw quantiles after all 12 blocks on CPU, Metal or CUDA.

### How do I compare execution costs?

The Q/K/V mode exports and stacks three arrays. Subtracting its total from the time-attention total cannot isolate attention cost. For [CUDA kernel selection](@/docs/gpu.md#which-precision-does-cuda-use), keep the embedding output projection at its original 208 × 3072 by 3072 × 768 dimensions.

Compare [`cuda_before` and `cuda_after`](@/docs/gpu.md#how-much-cuda-memory-is-my-graph-using) to see allocator use and the number of kernels launched across all 19 requests. CPU and Metal return null for both fields. In joint and split mode the script then times the three matrix products individually with resident inputs. Each product includes dispatch and completion, so their medians cannot be added to reconstruct request time.

## Where does a CUDA forecast spend time?

Use an uninstrumented process for latency and a separate process for [Nsight Systems](https://docs.nvidia.com/nsight-systems/AnalysisGuide/index.html) attribution. A launch count cannot identify the expensive operators. The following example uses Nsight Systems 2026.5.2, the Python `nvtx` package and one visible GPU. Set `wheel` to the installed private wheel archive and `weights` to the pinned model.safetensors file.

On A40 set `card=ampere`. On L4 set `card=ada`. From the checkout, run on each host with a fresh results directory.

```sh
set -eu
for i in 1 2 3; do
  c="results/$card/c$i"
  d="results/$card/d$i"
  mkdir -p "$c" "$d"
  python scripts/forecasting/chronos_forecast.py cuda "$weights" "$c" --iterations 15 --wheel "$wheel"
  nsys profile --sample=none --cpuctxsw=none --trace=cuda,nvtx \
    --cuda-trace-all-apis=true --export=sqlite --output="run$i" \
    python scripts/forecasting/chronos_forecast.py cuda "$weights" "$d" \
      --iterations 1 --wheel "$wheel" --profile-control "$c"
  python scripts/forecasting/chronos_profile.py "$d" --sqlite "run$i.sqlite"
done
```

Keep profiler databases local. Combine the two results subdirectories on the analysis machine. Attach the official CPU files once from a [schema 2 comparison](@/docs/forecasting.md#how-do-i-check-a-python-wheel). Subsequent replays only read those files.

```sh
python scripts/forecasting/chronos_profile.py results --reference .qualification/wheel-forecast
python scripts/forecasting/chronos_profile.py results
```

Host intervals include time waiting for the GPU. Device intervals count overlapping activity once. Read each breakdown separately in nanoseconds. Projection covers matrix products across the whole model. Pointwise includes RMS normalization and the operations composing rotations. The diagnostic batch includes profiler overhead. A recommendation identifies one experiment to test with profiling disabled.

## Gated projections

With the Python wheel installed, run each shape in a fresh process. Choose `cpu`, `metal` or `cuda` according to [device availability](@/docs/python.md#how-do-i-select-a-device).

```sh
python python/benchmarks/gated_projection.py cuda edge
python python/benchmarks/gated_projection.py cuda aligned
```

The benchmark reuses the input and three float32 weight matrices. Each sample includes graph construction, SwiGLU, three matrix products and NumPy readback. The JSON reports 15 samples after three warm-ups, median latency, rows per second, maximum absolute error against float64 NumPy and peak process RSS before the reference calculation. RSS excludes separate GPU memory.

### Where does request time go?

Install the measured wheel from its local file with pip. If the installer omitted the SHA-256, upgrade pip and reinstall the same file with `python -m pip install --no-deps --force-reinstall "$wheel"`. From the matching clean checkout, collect both shapes in four alternating pairs per shape. Set `WHEEL_SHA256` to the trusted build digest. Use one visible GPU on CUDA hosts.

```sh
python scripts/cuda_projection.py --gated metal --revision "$(git rev-parse HEAD)" > metal.jsonl
python scripts/cuda_projection.py --verify-gated metal.jsonl --sha256 "$WHEEL_SHA256"
```

Choose `cpu`, `metal` or `cuda`. Resident runs place inputs before timing. Fresh runs include input creation and completion. Both keep weights resident and time graph construction through evaluation, then export to NumPy. Each process records one cold request, three warmups and 15 measured requests. The split path checks each output outside the timed interval. Peak process RSS includes the float64 reference. The first request also records RSS before reference creation.

The verifier checks the recorded wheel identity, counts, order, errors and timing sums. For each phase, `phase_median_ns` gives the median of the four process medians. These values need not sum to the median total. The verifier reports a dominant phase only when its median share exceeds half in every process for that shape and mode. Phase boundaries introduce synchronization. Keep these results separate from uninterrupted latency and GPU kernel timings.

## How do I separate model loading from generation?

On Apple Silicon, set `MODEL_DIR` to a local model directory and run the Rust benchmark from a checkout.

```sh
cargo run --release --locked -p nuvec --example bench -- \
  --model "$MODEL_DIR" --text "Hello" --repeats 1 --runs 3 \
  --max-tokens 64 --ignore-eos --emit-ids
```

Each JSON line reports the same process load time (`model_ready_s`) and a per-request time to first token (`ttft_s`). Compare `ids` before comparing speed. The first token belongs to prefill. With fewer than two generated tokens, `decode` is zero. `peak_bytes` includes mapped weights and can reflect earlier requests in the process. Use separate processes to isolate memory peaks.

## Where does first-token time go?

On Apple Silicon, use a local Qwen3 checkpoint and one line of 2 to 2,049 comma-separated token IDs (32 KiB maximum). Both commands warm up on that prompt and report one JSON row per measured run. Model loading is outside the timer.

```sh
cargo run --release -p nuvec --example ttft_parts -- --model "$MODEL" --ids-file "$IDS" --runs 3
uv run scripts/benchmarks/ttft_parts.py "$MODEL" --ids-file "$IDS" --runs 3
```

Check `tokens` and the output `token` before comparing times. Add `--generate` to both commands to measure the public generation APIs. Use fresh processes and reverse the order for a second pass.

In the phase report, `chunk_ms` covers the prompt prefix, including `encode_ms`. Add only `clear_ms`, `submit_ms` and `wait_ms` to recover `first_token_ms`. Use `--no-clear` to isolate allocator reuse. This diagnostic uses one prefix chunk and a same-prompt warmup. The smoke comparison uses a different warmup.

### How do I isolate four-bit projections?

Run `just bench-quant q8b-` on Apple Silicon. No model download is needed. The test uses synthetic inputs with the dimensions of Qwen3 8B’s square, key/value, expansion and contraction matrices. A 2,048-token prompt has 2,047 prefix rows because the last input token runs separately.

Read the two timings as microseconds per product with one or eight products per submission. Each burst waits for its last group. A Nuvec/MLX time ratio below one favors Nuvec. Use the full prompt replay to check the effect on first-token latency.

## Run a comparison

Use the [benchmark archive](../../benchmarks/index.json) to find measured builds. Check the commit in `environment.nuvec.commit` against the release tag. A local build can carry the previous package version. A smoke run covers two models. A [tagged release comparison](https://github.com/hupe1980/nuvec/blob/main/RELEASING.md#reference-measurements) pairs the four-model quick run with a separate numerical replay.

Install `uv` and cache the Qwen3-8B-4bit and Qwen3-30B-A3B-4bit checkpoints from `mlx-community`. Use an Apple Silicon Mac on AC power in normal power mode. Pause builds before measuring. The quick tier adds Qwen3.5 and gpt-oss.

```sh
baseline=v0.27.0  # the last published release
just bench-parity --tier smoke --baseline "$baseline" --out target/smoke.json
just bench-validate --require-smoke "$baseline" target/smoke.json
just bench-parity --tier quick --baseline "$baseline" --out target/quick.json
just bench-validate --require-quick "$baseline" target/quick.json
```

Choose a baseline tag distinct from the revision under test. Keep it fixed across collection and validation. The two smoke passes swap which Rust build runs first. The runner samples power and compiler activity before and after each worker. If a probe interrupts the run, restore normal conditions and repeat the first command with `--resume`. Incomplete rounds run again.

The table shows median values side by side. The release ratio compares the best samples from each build. The offline check verifies the eight smoke comparisons, including every engine in a repeated section. Exit status 1 means incomplete or inconsistent evidence. Status 4 means a confirmed regression.

The runner uses identical prompt token IDs for every engine. Warm-load comparisons run all six orders of nuvec, the previous release and MLX. Decode measures output tokens per second after prefill. Time to first token includes prefill. Warm load starts with cached files and ends at the first generated token. Each record identifies the model, builds, hardware and samples.

## Replay Qwen3 long decode

For paired diagnostics, check `compilers` alongside the speed ratios. The collector samples compiler activity at worker boundaries. An affected session makes the comparison inconclusive. Use a quiet machine on AC power throughout.

A completed Qwen3-30B-A3B-4bit comparison with matching 160-repeat prompts saves the measured Rust executables and a copy of the record under `.qualification/paired-decode/`. The printed `local replay` path survives `cargo clean`. Keep that directory private. It contains executable code and no model weights.

Verify the files offline with Python 3.11 or newer. This command checks the record and both executable hashes without loading MLX or starting inference.

```sh
python3 scripts/bench_parity.py --check-replay target/bench-parity/record.json
```

For a live comparison, use a trusted record from this checkout, the original model snapshot and software versions, and a quiet Mac on AC power. Give each attempt a new output directory.

```sh
record=target/bench-parity/record.json
attempt=.qualification/long-decode-01
just bench-parity --paired-decode "$record" "$attempt"
just bench-validate --paired "$record" "$attempt/paired.json"
```

After cleaning the build directory, use the saved `local replay` path as `record`. The two sessions compare warm decode throughput with MLX. Each uses six pairs. Both median speed ratios must reach 0.98 for a stable result.

## Replay Qwen hybrid decode

The benchmark and replay recipes use CPython 3.13 for the pinned MLX stack. The offline checker uses only the standard library. Set `tag` and `baseline` to two release tags.

Use this focused check to investigate a long-prompt slowdown on the same M4 Pro that produced the quick report. Keep both tagged builds in the benchmark cache. Keep the power source unchanged from the quick report, with low power mode and profiling off. Use AC power for attribution. Battery runs are labeled `battery diagnostic` and always skip profiling. The collector checks the power source before and after each decode. The commands require a local Qwen3.5-9B-4bit snapshot at revision `8b2b98c00a6b4d291155e4890773ca8f769aee53`. Use a fresh output path for each run.

```sh
mkdir -p .qualification
just bench-parity --tier quick --nuvec-ref "$tag" --baseline "$baseline" --out .qualification/quick.json
just hybrid-decode collect .qualification/quick.json --out .qualification/hybrid.json
just hybrid-decode check .qualification/hybrid.json --quick .qualification/quick.json
```

Collection checks the cached executables, tokenizer probes, local model files and prompt IDs before measuring. A complete quick report with a regression can still be investigated. The offline check uses Python without importing MLX or starting workers. Supply the original trusted quick report. A failed collection preserves completed observations. Repeat with a new filename.

Each session runs all six orders of nuvec, the previous release and mlx-lm. Session two runs those orders in reverse. Offline validation rejects a copied first session and missing quick benchmark samples. Every decode worker warms up once, then generates 128 tokens per prompt at lengths 25, 961 and 3,841. The report retains the generated IDs and measures 127 intervals after the first token. Load time comes from a separate process. Decode RSS and allocator peaks are distinct byte counters. Nuvec includes mapped weights in its peak. Swap is system-wide.

The JSON gives two ratios per session. `ratio` compares median nuvec throughput with mlx-lm. `vs_previous` compares it with the previous tag. Profile only if both long-prompt sessions on AC power fall below 0.98. Mixed outcomes are inconclusive. For the 3,841-token prompt, `attribution` indicates whether to skip profiling, profile matching token paths, or replay a fixed continuation when the engines diverge. `first_difference` counts from zero. The focused run captures IDs and leaves the original quick verdict unchanged.

## Read the results

MLX-relative throughput uses median samples. For release comparisons, the runner compares each build’s best sample and confirms a miss with another pass. Smoke and quick flag ratios below 0.97× before rounding. Higher throughput and lower latency or memory use improve the ratio. An incomplete repeat leaves the result undecided. Use `--baseline TAG` to select the comparison release.

`just qualify-mlx` checks numerical agreement separately using 336 CPU and Metal fixture rows and 16 greedy prompts on two cached Qwen checkpoints. Use `--fixture-only` to run without model weights. See [testing](@/docs/testing.md) for preflight, report storage and interrupted runs.

## Attention gradients

Half-precision attention backward reconstructs scores in FP32. Median of six runs of attention and its gradients on a 20-core M4 Pro, four rows, 16 query heads, eight KV heads, head dimension 64, 2,048 tokens, against MLX 0.32.5:

| Mask | dtype | nuvec ms | MLX ms |
|---|---|---:|---:|
| None | float16 | 56.32 | 51.64 |
| None | bfloat16 | 53.14 | 51.63 |
| Causal | float16 | 35.24 | 35.94 |
| Causal | bfloat16 | 33.75 | 35.97 |

[Timing and allocation samples](../../experiments/attention-release-review-ac-m4-pro.json)

## Other workloads

| Workload | Command |
|---|---|
| Short transposed matrix products | `just bench-gemm qk14 skinny9 skinny14 skinny15` |
| Quantized matrix products | `just bench-quant gqmm` |
| Adapter training under a memory limit | `just training-capacity --budget 6GiB --out target/capacity.json` |
| Held-out loss and executable Rust completions | `just adapter-quality` and `just rust-completions` |

For decode throughput, prefill, peak memory and first-token latency on a particular model, use `just bench-parity --help` to select records and workloads. [Training guide](@/docs/neural-networks.md#find-a-training-workload-that-fits)
