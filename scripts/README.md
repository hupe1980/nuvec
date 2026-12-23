# Development scripts

Run these commands from the repository root. Use `just --list` to find available recipes.

| Goal | Command or location |
|---|---|
| Test scripts offline after setup | `just test-scripts` |
| Filter by subject | `just test-scripts gpu` · also `forecasting`, `inference`, `performance`, `release`, `training` |
| Filter by filename | `just test-scripts 'test_chronos*.py'` |
| Build an independent Rust consumer on the minimum compiler | `just msrv` |
| Check shared manifests and lockfiles offline | `python3 scripts/checks/version.py` |
| Check the MLX oracle pin | `just oracle-pins`: every `mlx`, `mlx-lm`, `mlx-metal` and `mlx[cuda13]` pin and every line marked `# oracle: mlx` matches [oracle.toml](oracle.toml) (MLX 0.33.0, mlx-lm 0.32.2) |
| Move the MLX oracle | `just pin-mlx 0.33.0 0.32.2` rewrites `oracle.toml` and every script, then checks |
| Fuzz a parser | `just fuzz` lists targets; `just fuzz safetensors 300` runs one on nightly with cargo-fuzz; `just fuzz-all` runs each |
| Test [release preparation and recovery](../RELEASING.md#rehearse-a-version-change) | `just test-scripts release` |
| Check [wheel staging](../RELEASING.md) | `just test-scripts test_python_release.py` |
| Preview the site | `just site-serve` installs the demo assets and starts Zola. Use `just site` for a production build. |
| Check documentation claims | `bash scripts/checks/check_docs_claims.sh` |
| Train on verified [MNIST inputs](../site/content/docs/neural-networks.md#how-do-i-stream-mnist-from-numpy) | `just mnist --epochs 3` on Apple Silicon |
| Test [MNIST restarts](../site/content/docs/neural-networks.md#how-do-i-resume-mnist-training) | Build with `cargo build -p nuvec --example mnist`, then run `MNIST_BIN=target/debug/examples/mnist just test-scripts test_mnist.py`. Add `MNIST_FULL=1` for the CPU and Metal matrix. |
| Compare decode and first token on an idle Mac connected to AC | `just bench-parity --tier smoke --baseline TAG --out RECORD` |
| Check all eight smoke comparisons offline | `just bench-validate --require-smoke TAG RECORD` |
| [Compare classifier builds](../site/demo/README.md#compare-completed-predictions) | Measure checked host scores on CPU, Metal, Wasm or WebGPU. |
| [Time a lazy array](../site/content/docs/benchmarks.md#how-do-i-time-a-lazy-array) | Build a new result per iteration and wait for completion before stopping the timer. |
| Compare CUDA attention | [Run both attention benchmarks](../site/content/docs/gpu.md#how-do-i-benchmark-cuda-attention) with TF32 disabled. Use `--attention sdpa-first` on the second MLX run. No model downloads. |
| Check MLX CUDA matrix products | Run `uv run scripts/bench_cuda.py --gemm float32` on an NVIDIA host with `NVIDIA_TF32_OVERRIDE` unset. Repeat with `MLX_ENABLE_TF32=1` in a fresh process. Use `--gemm all` for all three dtypes. |
| [Measure four-bit prefix projections](../site/content/docs/benchmarks.md#how-do-i-isolate-four-bit-projections) | `just bench-quant q8b-` on Apple Silicon |
| Compare one operation against MLX | [benchmarks/](benchmarks/) · `just bench-quant` on Apple Silicon |
| [Profile the first token](../site/content/docs/benchmarks.md#where-does-first-token-time-go) | Use the same `--ids-file` for the Rust `ttft_parts` example and [MLX profiler](benchmarks/ttft_parts.py). |
| Compare [decoder timings](../site/content/docs/benchmarks.md#how-do-i-separate-model-loading-from-generation) | Use the Rust `bench` example with `--emit-ids`. Compare identical token sequences. |
| Measure packed CPU caller and worker latency | `just bench-packed > packed.tsv` records 320 paired Rust calls. |
| Compare packed and dense products | `python scripts/benchmarks/packed.py cpu` with nuvec installed. Use `--rows 8 4 2 1` for specific batch sizes or `--short-batches` for the sweep. Add `--block` for residual addition and ReLU. Select `cpu`, `metal`, `cuda`, `mlx-cpu` or `mlx-metal` in the matching environment. |

## Where tools live

| Folder | Purpose |
|---|---|
| [benchmarks](benchmarks/) | Kernel timings, matrix products and MLX comparisons |
| [checks](checks/) | Documentation, API coverage and leaks |
| [fixtures](fixtures/) | Reference data and qualification inputs |
| [forecasting](forecasting/) | Chronos and least-squares comparisons |
| [training](training/) | Adapter, LoRA and MNIST studies |
| [tests](tests/) | Offline checks organized by subject |

The root holds release, CUDA and inference tools that share evidence and replay code. Use `just fixtures`, `just lm-fixtures`, `just nn-fixtures` or `just io-fixtures` to regenerate reference data.

For comparisons across checkouts, give each tree a separate `CARGO_TARGET_DIR`. Cargo can otherwise reuse an older shader library.

The tests use temporary directories and mock remote provisioning. The first run may download tools and dependencies through uv. Fixture recipes can replace checked-in data. Benchmark runs can fetch models and use substantial memory.

Add standalone comparisons under `benchmarks/`, fixture generators under `fixtures/` and offline checks under `tests/<subject>/test_*.py`. Run the latter through the recipe so Python can import the collectors. Shared collectors, evidence replay tools and release entry points live here at the top level. Some records verify the collector's exact bytes. Keep those files stable when reorganizing unrelated tools.

## Verify CUDA workloads

Run the [device test](../site/content/docs/gpu.md#how-do-i-verify-cuda-execution) to check a Linux GPU with synthetic inputs. The full `cuda_spike.sh` suite also runs the test under Compute Sanitizer. A CPU-only build can check graph errors and offline plans.

## Compare CUDA projections

Build the `cuda_qualify` example in two trusted checkouts and save each executable under a different name. Use the same toolkit, build options and GPU for both. [Run the comparison](../site/content/docs/gpu.md#how-do-i-compare-two-cuda-builds-with-mlx) after other work stops. The command executes the supplied binaries.

Review the capture with `python3 scripts/cuda_projection.py --review comparison.json`. This offline command checks all six orders and recomputes median and p95 ratios for inclusive time, resident execution and readback. Only inclusive and resident medians trigger regression warnings. Use the same script revision for collection and review.

For a compiler change, [compare three builds](../site/content/docs/gpu.md#did-changing-the-rust-compiler-affect-cuda-latency) with `--compare-builds GPU BEFORE AFTER CONTROL`. Compile the candidate twice, once with each compiler. Use the previous compiler for CONTROL and the release for BEFORE. The same offline review command handles both formats.

## Physical CUDA checks

Run `cargo test --locked -p nuvec --example cuda_qualify` for offline identity and CPU recovery checks. Follow the [Linux CUDA procedure](../RELEASING.md#linux-cuda) for the A40 and L4 tests.

The CUDA test runner rejects missing or ignored required cases. It runs memcheck on the suite and initcheck, synccheck and racecheck on selected projection and attention kernels.

`python scripts/cuda_remote.py session --gpu "NVIDIA L4" --require-driver 595.112.07 --max-hourly 0.80 --work-timeout 1200 -- env TESTS_ONLY=1 bash scripts/cuda_spike.sh` allocates a paid host. The optional `--require-driver` checks the exact driver **after allocation and before upload**. A mismatch or failed query stops the session without allocating a replacement. Startup can incur charges.

The helper uses `RUNPOD_API_KEY` locally and sends a filtered snapshot of Git HEAD. Check the commit before allocation. Sync rejects symlinks and verifies every exported file against local SHA-256 checksums before the session command runs. The example rejects an allocated rate above $0.80/hour before SSH and limits upload plus execution to 20 minutes after startup. Verify the termination message. If interrupted, inspect the dashboard and retry `python scripts/cuda_remote.py down` for the recorded pod.

A running pod can still lack an SSH endpoint or a completed setup. The helper reports the last startup stage without forwarding SSH diagnostics. A failed startup gives no GPU evidence.
