# Development scripts

Run commands from the repository root. Start with `just --list`. Recipes keep the same names when a script moves.

| Goal | Command or location |
|---|---|
| Run the script test suite | `just test-scripts` |
| Select tests by filename | `just test-scripts 'test_chronos*.py'` |
| Check wheel contents, dependencies and [release staging](../RELEASING.md) | `just test-scripts test_python_release.py` |
| Check CUDA wheel rejection offline | `just test-scripts test_python_cuda.py` |
| Check documentation claims | `bash scripts/check_docs_claims.sh` |
| Train on verified MNIST inputs and compare with MLX | `just mnist --epochs 3` on Apple Silicon |
| Compare ordered IDX, NumPy and one-batch prefetch | [MNIST streaming guide](../site/content/docs/neural-networks.md#how-do-i-stream-mnist-from-numpy) |
| Check all eight smoke comparisons offline | `just bench-validate --require-smoke TAG RECORD` |
| Compare one operation against MLX | [benchmarks/](benchmarks/) · `just bench-quant` on Apple Silicon |
| Compare [decoder timings](../site/content/docs/benchmarks.md#how-do-i-separate-model-loading-from-generation) | Use the Rust `bench` example with `--emit-ids`. Compare identical token sequences. |
| Measure packed CPU caller and worker latency | `just bench-packed > packed.tsv` records 320 paired Rust calls. |
| Compare packed and dense products | `python scripts/benchmarks/packed.py cpu` with nuvec installed. Use `--rows 8 4 2 1` for specific batch sizes or `--short-batches` for the sweep. Add `--block` for residual addition and ReLU. Select `cpu`, `metal`, `cuda`, `mlx-cpu` or `mlx-metal` in the matching environment. |
| Regenerate reference data | [fixtures/](fixtures/) · `just fixtures`, `just lm-fixtures`, `just nn-fixtures` or `just io-fixtures` |
| Review qualification checks | [tests/](tests/) and [fixtures/qualification/](fixtures/qualification/) |
| Inspect the quiet-machine protocol | [quiet_session.sh](quiet_session.sh) and [quiet/](quiet/) |

For comparisons across checkouts, give each tree a separate `CARGO_TARGET_DIR`. Cargo can otherwise reuse an older shader library.

The tests use temporary directories and mock remote provisioning. The first run may download tools and dependencies through uv. Fixture recipes can replace checked-in data. Benchmark runs can fetch models and use substantial memory.

Add standalone comparisons under `benchmarks/`, fixture generators under `fixtures/` and offline checks under `tests/test_*.py`. Run the latter through the recipe so Python can import the collectors. Shared collectors, evidence replay tools and release entry points live here at the top level. Some records verify the collector's exact bytes. Keep those files stable when reorganizing unrelated tools.

## Physical CUDA checks

`python scripts/cuda_remote.py session --gpu "NVIDIA L4" --max-hourly 0.80 --work-timeout 1200 -- env TESTS_ONLY=1 bash scripts/cuda_spike.sh` allocates a paid host. The helper uses `RUNPOD_API_KEY` locally and sends a filtered snapshot of Git HEAD. Confirm that the commit contains the work you intend to check. The example rejects an allocated rate above $0.80/hour before SSH and limits upload plus execution to 20 minutes after startup. Both options are optional. Startup and termination take extra time. Verify the termination message. If interrupted, inspect the dashboard and retry `python scripts/cuda_remote.py down` for the recorded pod.

A running pod can still lack an SSH endpoint or a completed setup. The helper reports the last startup stage without forwarding SSH diagnostics. A failed startup gives no GPU evidence.
