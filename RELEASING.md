# Releasing

1. Commit the release changes and concise user-facing notes under `## [Unreleased]` in `CHANGELOG.md`.
2. For kernel, scheduler or model changes, run `just bench-parity --tier smoke --baseline "$previous" --out target/smoke.json` on the reference Mac. Verify the saved record with `just bench-validate --require-smoke "$previous" target/smoke.json`. Smoke and quick require at least 0.97× before rounding. A miss triggers one matched repeat of the section. Incomplete evidence exits with status 1. A confirmed regression exits with status 4. Fix it or obtain a release-owner exception and describe the cost in the changelog.
3. Run `just release X.Y.Z`. It updates workspace versions and the changelog, runs CI, verifies all packages with a publish dry run, checks the public API, and creates the release commit and local tag.
4. Push `main` and `vX.Y.Z` to `origin`. The release workflow checks the tagged commit’s CI, publishes the workspace to crates.io, and creates the GitHub release. Verify the workflow and package versions before announcing the release.

Keep a separate Cargo target directory for each checkout. If a candidate used another tree’s target directory, rebuild in a fresh directory before recording results.

## npm alpha

Set the next alpha version in `npm/package.json`. From the repository root, test the archive with `bash npm/pack.sh "$version" "$(mktemp -d)"`. After the reviewed changes land on main, run `gh workflow run release.yml --ref main -f npm_version="$version"`. This dispatch publishes only the tested JavaScript archive under `alpha`. Verify `npm view nuvec@alpha version dist.attestations`.

The npm trusted publisher must match `hupe1980/nuvec`, `release.yml` and the main-only `npm` environment. Authentication uses GitHub OIDC. Keep npm tokens out of the workflow.

## Python distributions

Run `just python` with uv installed. The unpublished Cargo package inherits the workspace version. The reusable `python.yml` workflow tests the installed standard and free-threaded wheels for Apple Silicon and both Linux architectures, plus a clean installation from the source distribution. It checks the Python licenses against the repository and requires a precompiled Metal library on the macOS wheel runners.

For a hosted rehearsal, open **Actions → Python → Run workflow** on the candidate branch. The same check runs for relevant pull requests and pushes to main. Inspect **Verify the complete Python distribution set** for all six wheels and the source archive. It checks filenames, embedded identities, tags and Python requirements. Each wheel must include its package initializer and one native extension matching the build slot. Every file except `RECORD` itself must match the size and SHA-256 in `RECORD`. Every distribution must declare NumPy as the sole base dependency and reserve ml-dtypes for the bf16 extra. The source archive’s project and build-system tables must match the checkout. Review intended dependency changes in `scripts/python_release.py` alongside `python/pyproject.toml`. Rehearsals use read-only repository permissions and cannot publish.

For stable tags, `release.yml` passes the tag to the same job. Cargo publication requires the approved bundle ID and inventory digest. After Cargo succeeds, the Python publisher downloads that bundle by ID and verifies every file again.

To rehearse locally, put each workflow artifact in a separate subdirectory of `producers/`. Install the pinned tooling first or use a populated uv cache.

```sh
uv run --offline --python 3.13 scripts/python_release.py --tag v0.21.0 --artifacts producers
```

Add `--bundle approved` to stage the verified files and inventory together. Choose a new destination outside the producer tree. A failed check leaves the destination available for retry.

Use the checkout and exact stable tag for the candidate being verified. Restore missing producers or rebuild incorrect artifacts. Never rename private builds to satisfy the gate. If Cargo already succeeded, check registry state before retrying only failed jobs.

The dedicated publisher has the GitHub environment `pypi` and OIDC permission. Configure [PyPI Trusted Publishing](https://docs.pypi.org/trusted-publishers/adding-a-publisher/) on project `nuvec` with owner `hupe1980`, repository `nuvec`, workflow `release.yml` and environment `pypi`. No PyPI API token is needed. Release candidates skip Python publication because the workspace uses the stable version number. Verify the PyPI files and attestations before announcing a stable release.

## Reference measurements

Run one physical timing campaign at a time. For a tagged comparison, set `release` and `previous` to distinct version tags and use the pinned local checkpoints.

```sh
mkdir -p .qualification
run=$(mktemp -d .qualification/run-XXXXXXXX)
just qualify-mlx --preflight --nuvec-ref "$release" --out "$run/inputs.json"
just qualify-mlx --nuvec-ref "$release" --out "$run/report.json"
just bench-parity --tier quick --nuvec-ref "$release" --baseline "$previous" --out "$run/quick.json"
just bench-validate --release-tag "$release" --require-quick "$previous" \
  --numerics "$run/report.json" "$run/quick.json"
```

Keep each run directory until its evidence is archived. Preflight checks both numerical snapshots and the host without running inference. Only the full replay qualifies. Failed or interrupted runs retain completed cases. Use a fresh directory for a retry.

Add `--publish` to the validator to archive a verified pair locally. Use `--fixture-only` with `qualify-mlx` for numerical checks without model weights. For allocator or indexing changes, run `just soak 1` and `just test-large` on a Mac with enough memory. [Benchmark guide](https://hupe1980.github.io/nuvec/docs/benchmarks/)

## Diagnose long decode on a release Mac

For a completed Qwen3-30B-A3B-4bit 160-repeat comparison, set `record` to the printed `local replay` path. The private directory under `.qualification/paired-decode/` holds the exact record and two executables. Retain the whole directory through qualification. Only run binaries from your own trusted checkout. Use a quiet Mac on AC with normal power mode and the original software versions. The output directory must be new.

```sh
python3 scripts/bench_parity.py --check-replay "$record"
just bench-parity --paired-decode "$record" "$attempt"
just bench-validate --paired "$record" "$attempt/paired.json"
```

The first command verifies the local files offline. Records without `probe_binary_sha256` cannot establish the executable identity. Collect a fresh record and retain the original verdict. The replay runs 24 fresh processes in two sessions, each with six ordered MLX and nuvec pairs. Each process warms up before timing 128 tokens. Compare the median nuvec/MLX speed ratio in each session with 0.98. Two misses give `repeated_miss`, two passes give `stable`, and split or incomplete evidence gives `inconclusive`. New v2 records sample Rust and Clang compiler presence immediately before and after each worker. Detected activity or an unavailable probe gives `inconclusive` with affected sessions and preserves the medians. A clear sample cannot rule out interference between checks. Legacy v1 results show `compilers: unobserved` and retain their original arithmetic. The validator exits successfully only for `stable`. Keep the original release verdict and all partial attempts.

## Experimental Linux CUDA

The optional paid runner exports committed sources. From a committed checkout with RunPod credentials configured, run a single test session with

```sh
python3 scripts/cuda_remote.py session --secure --ready-timeout 480 --work-timeout 1200 --max-hourly 0.80 -- env TESTS_ONLY=1 bash scripts/cuda_spike.sh
```

The runner waits up to 480 seconds after allocation for a ready host and never purchases a replacement automatically. The example allows 1,200 seconds for sync and execution together. A work timeout exits with 124 after successful cleanup. RunPod reports the hourly price after allocation. A rate above $0.80/hour triggers immediate termination before SSH. Allow for startup, storage and cleanup when estimating the total cost. Failed starts and completed sessions request termination. A successful manual `up` keeps the pod running until `python3 scripts/cuda_remote.py down`. If deletion is unconfirmed or an allocation response was lost, check the dashboard before retrying.

For the experimental Python CUDA build, use standard GIL-enabled CPython 3.11+ and run `bash python/check-cuda.sh --output target/cuda-wheels` with a new directory on a CUDA 13.2+ x86_64 Linux GPU host with libclang. The script stages only the Python crate version as `+cu13`, keeps Cargo locked and uses Zig to target glibc 2.28. A direct maturin build with `--features cuda` omits this step. Require matching versions in the filename, installed metadata and `python -m nuvec`. Keep private artifacts outside the PyPI release directory. Check the audit for `manylinux_2_28_x86_64` compatibility and record the GPU and printed SHA-256.

The rehearsal first checks CPU behavior without the optional BF16 provider. It installs the same local wheel with its `bf16` extra using binary packages only, then repeats the hidden-device check. A visible GPU must pass exact BF16 casts, widening and a two-group packed product. Keep the CPU and GPU results separate from the model tests.

Transfer the exported wheel to a host with the same checkout and Python 3.11+ with venv. Obtain the expected SHA-256 independently from the trusted build log. Both checks require the checkout’s workspace version plus `+cu13` and verify a private copy of at most 2 GiB before installation. On mismatch, check out the build revision or rebuild from the intended revision and obtain its new digest. Never rename a wheel to pass the check.

- **No NVIDIA driver** — Run `bash python/check-cuda.sh --no-driver "$wheel" "$sha256"`. For the minimum runtime, use the x86_64 PyPA manylinux 2.28 image with CPython 3.11 and verify `getconf GNU_LIBC_VERSION`. For a partial checkout, include `crates/nuvec-lm/tests/fixtures/qwen3_f32` alongside the root `Cargo.toml` and `python/` for the offline model test. Expect `driver_error`, successful CPU arithmetic and a passing Python suite with hardware skips.
- **NVIDIA driver without a toolkit** — Run `bash python/check-cuda.sh --driver-only "$wheel" "$sha256"`. Expect `no_device` with GPUs hidden, a passing `python -m nuvec --check cpu`, then a passing `python -m nuvec --check cuda` with the GPU visible before the kernel tests.

On a provisioned CUDA 13.2+ host with libclang, run `TESTS_ONLY=1 bash scripts/cuda_spike.sh` for the kernel, array and Compute Sanitizer checks. An unavailable GPU must fail the required hardware cases. For the same-host comparison, install `mlx[cuda13]==0.32.5` and NumPy in an isolated Python environment and run

```sh
cargo build --release --locked -p nuvec-core --features cuda --example cuda_projection
python scripts/cuda_projection.py > projection.jsonl
```

Each process reports the first call, five warmups, 30 synchronized samples, peak RSS and allocator high water where available. Expect 18 records across three engines, two sizes and three modes. Resident calls reuse all inputs and leave results on device. Streaming uploads a fresh input and reuses weights and bias. Inclusive uploads all three. Streaming and inclusive alternate input signs and check every returned row against an f64 reference within 0.001 absolute error outside the timer. Record physical GPU memory separately. Keep CPU, GPU and MLX timings on the same host.

To compare a CUDA change, save the previous release-mode `cuda_projection` executable outside `target`. Rebuild and run `python3 scripts/cuda_projection.py --baseline /path/to/saved/binary`. This alternates the order of the two executables for each shape in resident and inclusive modes and records their SHA-256 hashes. The paired run requires only Python’s standard library. Pass `--mode streaming` to isolate fixed-weight requests when both executables support them. Use the same input schedule in both executables for performance decisions.

If host latency varies between processes, run `python3 scripts/cuda_projection.py --diagnose cuda > phases.jsonl`. Keep all eight lines and the terminal summary. Verify one executable hash, pairs 0 through 3 in alternating order and 36 samples per process. Report spreads of 2× or more. A spread is a diagnostic hint. Use the ordinary benchmark for release comparisons.

For the default f32 kernels, run with `NUVEC_CUDA_TF32=0` and leave `NUVEC_CUDA_GEMM_TILES` unset. Setting the tile override forces cuTile. The hardware suite checks both complete and partial tiles against ordered f32 fused multiply-adds and runs Compute Sanitizer’s memory, race and synchronization checks.
