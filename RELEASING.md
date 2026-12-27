# Releasing

Rust, Python and JavaScript share the workspace version. Run `python3 scripts/checks/version.py` with Python 3.11+ to check the manifests and local packages in the workspace, JavaScript and YOLO Cargo lockfiles. This read-only check works offline. The site examples use their own published dependencies.

1. Commit the release changes and concise user-facing notes under `## [Unreleased]` in `CHANGELOG.md`.
2. For kernel, scheduler or model changes, run `just bench-parity --tier smoke --baseline "$previous" --out target/smoke.json` on the reference Mac in normal power mode on AC with other builds paused. The runner checks power and compiler activity around fresh workers. After interruption restore these conditions and use `--resume` with the same inputs. Probes can miss short bursts between samples. Verify the saved record with `just bench-validate --require-smoke "$previous" target/smoke.json`. Smoke and quick require at least 0.97× before rounding. A miss triggers one matched repeat of the section. Incomplete evidence exits with status 1. A confirmed regression exits with status 4. Fix it or obtain a release-owner exception and describe the cost in the changelog.
3. On an Apple Silicon Mac, run `just release X.Y.Z`. It updates workspace versions and the changelog, runs CI with the Metal suites required (`NUVEC_REQUIRE_GPU=1`; GitHub's runners have no GPU), verifies all packages with a publish dry run, checks the public API, and creates the release commit and local tag.
4. Push `main` and `vX.Y.Z` to `origin`. One release run checks the tagged commit's CI, the API, the Python distributions and the npm archive. It then writes `SHA256SUMS` and a CycloneDX SBOM, attests every file's provenance, publishes to crates.io, PyPI and npm through Trusted Publishing, and creates the GitHub release. If a registry fails, the release stays a draft titled "(incomplete)". Before announcing, verify the files with `sha256sum -c SHA256SUMS` and `gh attestation verify <file> --repo hupe1980/nuvec`.

Release candidate tags such as `vX.Y.Z-rc.1` use the stable workspace version and its changelog section. They run every gate and create a GitHub prerelease only. Publication requires the stable tag.

## Rehearse a version change

In a disposable copy of the source tree, run `python3 scripts/checks/version.py --set X.Y.Z` with a higher stable version. This is the preparation step of `just release`. It refreshes all four lockfiles with Cargo and moves the Unreleased notes under the new version. It creates no commit or tag. Review the diff and run `just test-scripts release`.

A preparation error or keyboard interrupt restores the original release files. A process kill or disk failure can interrupt recovery. Check the diff before retrying. Later CI or packaging failures leave the candidate intact for inspection. Run the full release from the original clean checkout after fixing the cause.

Rust 1.97.0 is the release compiler. Install stable Rust alongside it for the API comparison. Use the same stable rustdoc for both sides of the comparison. Run `just msrv` to test an independent consumer.

For a pre-1.0 minor bump, the default semver comparison can skip every rule. To review potential breaks explicitly, run `cargo +stable semver-checks --package nuvec --release-type patch` after the regular API check finishes.

Keep a separate Cargo target directory for each checkout. If a candidate used another tree’s target directory, rebuild in a fresh directory before recording results.

## npm release

The packer stages the runtime from `javascript/src/` and compiles the bindings in `javascript/rust/`. Run it from the repository root. The tests in `javascript/tests/` check the installed API and WebGPU limits.

```sh
rustup target add wasm32-unknown-unknown
mkdir -p javascript/dist
bash javascript/scripts/pack.sh "$(python3 scripts/checks/version.py)" javascript/dist
```

The packer installs the tarball in a clean consumer directory and runs the public examples. CI and the release packer also compile the strict TypeScript consumer there. With TypeScript installed, run `NUVEC_TSC=tsc bash javascript/scripts/check-pack.sh` to include that check locally.

The GPU add-ons are platform versions of the same package (`nuvec@VERSION-linux-x64`), and `nuvec` names them as optional dependencies. The release builds them on hosted runners and publishes `nuvec` last, once npm serves the add-ons. Hosted runners have no GPU: before tagging, run `bash javascript/scripts/pack-native.sh` on Apple Silicon and on a Linux host with an NVIDIA GPU. It tests the installed packages on the device.

Before tagging, record `npm view nuvec@latest version dist.integrity`. If validation fails after publication, an authorized maintainer can run `npm dist-tag add "nuvec@$previous" latest` and confirm `npm view nuvec@latest version dist.integrity`. Consumers pinned to the affected version need a new release.

Use `javascript/scripts/build-wasm.sh` through the packer. It restricts dtype dispatch to F32, Bool and I32 for npm. When adding a layer, test its forward and reverse paths in the installed archive. Check both `nuvec` and `nuvec/lazy` in the installed package. The packer limits the GPU path to 80 KB gzip and the complete browser runtime to 350 KB Brotli and 450 KB gzip. Browser tests must serve the CPU binary as `application/wasm` from the worker origin.

Install `wasm32-unknown-unknown` and fetch the locked dependencies with `cargo fetch --locked --manifest-path javascript/rust/wasm/Cargo.toml --target wasm32-unknown-unknown`. Only the staged archive is published; the source directory lacks generated asset identities and the Wasm binary. Run `bash javascript/scripts/check-pack.sh` and `just test-scripts test_npm_release.py` offline. Configure npm Trusted Publishing for `hupe1980/nuvec`, `release.yml` and the `npm` environment. After publication, verify `npm view nuvec@latest version dist.attestations`.

## Python distributions

Run `just python` with uv installed. The unpublished Cargo package inherits the workspace version. The reusable `python.yml` workflow tests the installed standard and free-threaded wheels for Apple Silicon and both Linux architectures, plus a clean installation from the source distribution. It checks the Python licenses against the repository and requires a precompiled Metal library on the macOS wheel runners.

For a hosted rehearsal, open **Actions → Python → Run workflow** on the candidate branch. The same check runs for relevant pull requests and pushes to main. Inspect **Verify the complete Python distribution set** for all six wheels and the source archive. It checks filenames, embedded identities, tags and Python requirements. Each wheel must include its package initializer and one native extension matching the build slot. Every file except `RECORD` itself must match the size and SHA-256 in `RECORD`. Every distribution must declare no base dependency and reserve ml-dtypes for the bf16 extra. The source archive’s project and build-system tables must match the checkout. Review intended dependency changes in `scripts/python_release.py` alongside `python/pyproject.toml`. Rehearsals use read-only repository permissions and cannot publish.

For stable tags, `release.yml` passes the tag to the same job. The Python publisher downloads the approved bundle by ID and verifies every file again.

To rehearse locally, put each workflow artifact in a separate subdirectory of `producers/`. Install the pinned tooling first or use a populated uv cache.

```sh
uv run --offline --python 3.13 scripts/python_release.py --tag "v$(python3 scripts/checks/version.py)" --artifacts producers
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

### Classifier diagnostics

Use the [paired classifier check](site/demo/README.md#compare-completed-predictions) for changes to packed inference, scheduling or host reads. Record the exact builds, batch and device. Keep the generation checks above. Calibrate with identical builds first. Treat order-dependent timings as inconclusive. Investigate any extra score readback or incorrect prediction. For a median time ratio above 1.03, repeat with reversed starting order before attributing a slowdown to a build.

## Diagnose long decode on a release Mac

For a completed Qwen3-30B-A3B-4bit 160-repeat comparison, set `record` to the printed `local replay` path. The private directory under `.qualification/paired-decode/` holds the exact record and two executables. Retain the whole directory through qualification. Only run binaries from your own trusted checkout. Use a quiet Mac on AC with normal power mode and the original software versions. The output directory must be new.

```sh
python3 scripts/bench_parity.py --check-replay "$record"
just bench-parity --paired-decode "$record" "$attempt"
just bench-validate --paired "$record" "$attempt/paired.json"
```

The first command verifies the local files offline. The replay runs 24 fresh processes in two sessions, each with six ordered MLX and nuvec pairs. Each process warms up before timing 128 tokens. Compare the median nuvec/MLX speed ratio in each session with 0.98. Two misses give `repeated_miss`, two passes give `stable`, and split or incomplete evidence gives `inconclusive`. Rust or Clang compiler activity sampled around a worker, or an unavailable probe, gives `inconclusive`. The validator exits successfully only for `stable`. Keep the original release verdict and all partial attempts.

## Linux CUDA

GitHub's runners have no NVIDIA GPU, so run the suites once per release on an A40 and an L4. `scripts/cuda_remote.py` rents one from RunPod with `RUNPOD_API_KEY`, copies the committed sources there and terminates it afterwards.

```sh
python3 scripts/cuda_remote.py session --gpu "NVIDIA A40" --max-hourly 0.80 --work-timeout 3600 -- env TESTS_ONLY=1 bash scripts/cuda_spike.sh
```

`scripts/cuda_spike.sh` stops at the first failing suite and repeats the kernel and array suites under Compute Sanitizer. Without `TESTS_ONLY=1` it also runs nuvec's and MLX's product benchmarks. On your own Linux host, run it directly.

Check for `pod termination confirmed` at the end. Otherwise run `python3 scripts/cuda_remote.py down` or look at the dashboard: a pod costs money until it is gone. [Session limits](scripts/README.md#rent-a-cuda-host)

Then compare a language model with MLX on the same GPU, in alternating order:

```sh
nuvec bench mlx-community/Qwen3-8B-4bit -p 512 -g 128 -n 5
mlx_lm.benchmark --model mlx-community/Qwen3-8B-4bit -p 512 -g 128 -n 5
```
