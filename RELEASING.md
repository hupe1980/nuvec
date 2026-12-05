# Releasing

1. Commit the release changes and concise user-facing notes under `## [Unreleased]` in `CHANGELOG.md`.
2. For kernel, scheduler or model changes, run `just bench-parity --tier smoke --baseline "$previous"` on the reference Mac. A confirmed regression exits with status 4. Fix it or obtain a release-owner exception and describe the cost in the changelog.
3. Run `just release X.Y.Z`. It updates workspace versions and the changelog, runs CI, verifies all packages with a publish dry run, checks the public API, and creates the release commit and local tag.
4. Push `main` and `vX.Y.Z` to `origin`. The release workflow checks the tagged commit’s CI, publishes the workspace to crates.io, and creates the GitHub release. Verify the workflow and package versions before announcing the release.

## Reference measurements

Run one physical timing campaign at a time. For a tagged comparison, set `release` and `previous` to distinct version tags and use the pinned local checkpoints.

```sh
just qualify-mlx --nuvec-ref "$release"
just bench-parity --tier quick --nuvec-ref "$release" --baseline "$previous" --out target/qualification/quick.json
just bench-validate --release-tag "$release" --require-quick "$previous" \
  --numerics target/qualification/report.json target/qualification/quick.json
```

Add `--publish` to the validator to archive a verified pair locally. Use `--fixture-only` with `qualify-mlx` for numerical checks without model weights. For allocator or indexing changes, run `just soak 1` and `just test-large` on a Mac with enough memory. [Benchmark guide](https://hupe1980.github.io/nuvec/docs/benchmarks/)
