# Contributing to Nuvec

Use Rust 1.97 and start with a small CPU test from the repository root.

```sh
cargo test --locked -p nuvec-core --test cuda_arrays checked_selector
cargo fmt --all --check
```

The selector test also runs on hosts without CUDA. To exercise calculations, run
`cargo test --locked -p nuvec --test device_report`. This checks CPU and any ready Metal device.
For [CUDA](https://hupe1980.github.io/nuvec/docs/gpu/#does-nuvec-support-cuda), add
`--features cuda` and set `NUVEC_REQUIRE_CUDA=1` to require an NVIDIA device.

Include a minimal reproducer, expected output and the tests you ran in your pull request.
For performance changes, report the hardware, input shape and time through completion.
Keep device-specific checks optional for contributors without that hardware.
