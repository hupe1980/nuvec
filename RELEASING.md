# Releasing

1. Commit the release changes and concise user-facing notes under `## [Unreleased]` in `CHANGELOG.md`.
2. For kernel, scheduler or model changes, run `just bench-parity --tier smoke --baseline "$previous"` on the reference Mac. A confirmed regression exits with status 4. Fix it or obtain a release-owner exception and describe the cost in the changelog.
3. Run `just release X.Y.Z`. It updates workspace versions and the changelog, runs CI, verifies all packages with a publish dry run, checks the public API, and creates the release commit and local tag.
4. Push `main` and `vX.Y.Z` to `origin`. The release workflow checks the tagged commit’s CI, publishes the workspace to crates.io, and creates the GitHub release. Verify the workflow and package versions before announcing the release.

## Python distributions

Run `just python` with uv installed. The unpublished Cargo package inherits the workspace version. The reusable `python.yml` workflow tests the installed standard and free-threaded wheels for Apple Silicon and both Linux architectures, plus a clean installation from the source distribution. It checks the Python licenses against the repository and requires a precompiled Metal library on the macOS wheel runners.

For stable tags, `release.yml` waits for Rust publication and downloads exactly six tested wheels and one source archive from this run. The dedicated publisher has the GitHub environment `pypi` and OIDC permission. Configure [PyPI Trusted Publishing](https://docs.pypi.org/trusted-publishers/adding-a-publisher/) on project `nuvec` with owner `hupe1980`, repository `nuvec`, workflow `release.yml` and environment `pypi`. No PyPI API token is needed. Release candidates skip Python publication because the workspace uses the stable version number. Verify the PyPI files and attestations before announcing a stable release.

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
