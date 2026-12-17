# Development scripts

Run commands from the repository root. Start with `just --list`. Recipes keep the same names when a script moves.

| Goal | Command or location |
|---|---|
| Run the script test suite | `just test-scripts` |
| Select tests by filename | `just test-scripts 'test_chronos*.py'` |
| Check documentation claims | `bash scripts/check_docs_claims.sh` |
| Compare one operation against MLX | [benchmarks/](benchmarks/) · `just bench-quant` on Apple Silicon |
| Compare packed and dense products | `python scripts/benchmarks/packed.py cpu` with nuvec installed. Also accepts `metal` or `cuda`. |
| Regenerate reference data | [fixtures/](fixtures/) · `just fixtures`, `just lm-fixtures`, `just nn-fixtures` or `just io-fixtures` |
| Review qualification checks | [tests/](tests/) and [fixtures/qualification/](fixtures/qualification/) |
| Inspect the quiet-machine protocol | [quiet_session.sh](quiet_session.sh) and [quiet/](quiet/) |

The tests use temporary directories and mock remote provisioning. The first run may download tools and dependencies through uv. Fixture recipes can replace checked-in data. Benchmark runs can fetch models and use substantial memory.

Add standalone comparisons under `benchmarks/`, fixture generators under `fixtures/` and offline checks under `tests/test_*.py`. Run the latter through the recipe so Python can import the collectors. Shared collectors, evidence replay tools and release entry points live here at the top level. Some records verify the collector's exact bytes. Keep those files stable when reorganizing unrelated tools.

## Physical CUDA checks

`python scripts/cuda_remote.py session --gpu "NVIDIA L4" -- env TESTS_ONLY=1 bash scripts/cuda_spike.sh` allocates a paid host. The helper uses `RUNPOD_API_KEY` locally and sends a filtered snapshot of Git HEAD. Confirm that the commit contains the work you intend to check. The startup timeout covers readiness only. Limit the remote command separately and verify the termination message. If interrupted, inspect the dashboard and retry `python scripts/cuda_remote.py down` for the recorded pod.

A running pod can still lack an SSH endpoint or a completed setup. The helper reports the last startup stage without forwarding SSH diagnostics. A failed startup gives no GPU evidence.
