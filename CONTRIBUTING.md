# Contributing to Nuvec

Use Rust 1.97 and start with a small CPU test from the repository root.

```sh
cargo test --locked -p nuvec-core --test cuda_arrays checked_selector
cargo fmt --all --check
```

The selector test also runs on hosts without CUDA. To exercise calculations, run
`cargo test --locked -p nuvec --test device_report`. This checks CPU and any ready Metal device.
For [CUDA](https://hupe1980.github.io/nuvec/docs/gpu/#does-nuvec-support-cuda), on Linux
set `NUVEC_REQUIRE_CUDA=1` to require an NVIDIA device.

Include a minimal reproducer, expected output and the tests you ran in your pull request.
For performance changes, report the hardware, input shape and time through completion.
For compiler work on Metal, [compare Adam updates](https://hupe1980.github.io/nuvec/docs/benchmarks/#does-compilation-make-an-adam-step-faster) with `just bench-compile --adam`.
Keep device-specific checks optional for contributors without that hardware.

## Native Node.js builds

Build this platform's GPU add-on and test it with Node.js 24+:

```sh
rustup target add wasm32-unknown-unknown
bash javascript/scripts/pack-native.sh
```

The script runs the installed packages against the GPU and leaves both archives in
`javascript/dist`. To try them in an app, run `npm install` with the path of `nuvec` and
`npm install nuvec-darwin-arm64@file:PATH` (or your platform) with that of the add-on.

## Parsers and fuzzing

Code that reads files (safetensors, tokenizers, configs, chat templates, prompt caches,
adapters) returns errors on malformed input; it never panics. Changes there run the fuzz
targets in `fuzz/` in CI. Run one locally with nightly Rust and `cargo install cargo-fuzz`:

```sh
cd fuzz && cargo +nightly fuzz run chat_template corpus/chat_template seeds/chat_template -- -max_total_time=60
```

## Security and releases

Report vulnerabilities privately as described in [SECURITY.md](SECURITY.md). Releases are
cut by the maintainer from a version tag; see [RELEASING.md](RELEASING.md).
