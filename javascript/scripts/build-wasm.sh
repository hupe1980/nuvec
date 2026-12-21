#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd -P)
cd "$root/javascript/rust/wasm"
sysroot=$(rustc --print sysroot)
# Avoid shipping local directory names in panic locations.
printf -v CARGO_ENCODED_RUSTFLAGS '%s\037%s\037%s' \
  "--remap-path-prefix=$root=/nuvec" \
  "--remap-path-prefix=${CARGO_HOME:-$HOME/.cargo}=/cargo" \
  "--remap-path-prefix=$sysroot=/rust"
CARGO_ENCODED_RUSTFLAGS+=$'\037-Ctarget-feature=+simd128\037-Clink-arg=--compress-relocations'
# The npm API accepts F32 tensors. Keep internal masks and indices.
CARGO_ENCODED_RUSTFLAGS+=$'\037--cfg=nuvec_dense_wasm'
export CARGO_ENCODED_RUSTFLAGS
args=(--locked --release --target wasm32-unknown-unknown --target-dir target)
out=target/wasm32-unknown-unknown/release
cargo build "${args[@]}" --features language
cp "$out/nuvec_wasm.wasm" "$out/language.wasm"
cargo rustc "${args[@]}" --features planner -- -Copt-level=z
cp "$out/nuvec_wasm.wasm" "$out/planner.wasm"
cargo build "${args[@]}"
