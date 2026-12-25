# nuvec — development task runner (https://just.systems).

default:
    @just --list --unsorted

# ── Code quality ──────────────────────────────────────────────────────────────

# Run all script checks, a subject directory, or a filename pattern.
test-scripts target='test_*.py':
    #!/usr/bin/env bash
    set -eu
    suite=scripts/tests
    pattern={{quote(target)}}
    if [[ "$pattern" =~ ^[a-z]+$ && -d "$suite/$pattern" ]]; then
        suite="$suite/$pattern"
        pattern='test_*.py'
    fi
    PYTHONPATH=scripts:scripts/training:scripts/forecasting:scripts/benchmarks uv run --python 3.13 --with-requirements scripts/tests/requirements.txt python -m unittest discover -t . -s "$suite" -p "$pattern"

fmt:
    cargo fmt --all

fmt-check:
    cargo fmt --all --check

lint:
    cargo clippy --workspace --all-targets --all-features -- -D warnings

doc:
    RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps --all-features

# ── Tests ─────────────────────────────────────────────────────────────────────

# Resolve a fresh application against the local crate on the pinned minimum.
msrv:
    #!/usr/bin/env bash
    set -euo pipefail
    export RUSTUP_TOOLCHAIN=1.97.0
    rustc --version | grep -F "rustc $RUSTUP_TOOLCHAIN "
    work=$(mktemp -d)
    trap 'rm -rf -- "$work"' EXIT
    mkdir "$work/src"
    printf '%s\n' '[workspace]' '[package]' 'name = "consumer"' 'version = "0.1.0"' 'edition = "2024"' > "$work/Cargo.toml"
    echo 'fn main() { assert_eq!(nuvec::Array::from_slice(&[42_f32], [1]).to_vec::<f32>().unwrap(), [42.]); }' > "$work/src/main.rs"
    cargo add --manifest-path "$work/Cargo.toml" --path "$PWD/crates/nuvec"
    cargo run --locked --manifest-path "$work/Cargo.toml"

# On the pinned toolchain (rust-toolchain.toml), which is the MSRV. `--all-targets` skips
# doctests, so they run separately.
test:
    RUSTFLAGS="-D warnings" cargo test --workspace --all-targets --all-features
    RUSTDOCFLAGS="-D warnings" cargo test --workspace --doc --all-features
    # `--all-features` takes Accelerate's LAPACK for `linalg`: the pure-Rust path (`faer`) too.
    RUSTFLAGS="-D warnings" cargo test -p nuvec-core --test linalg --test mlx

# On the latest stable toolchain, to catch upcoming breakage early.
test-stable:
    RUSTUP_TOOLCHAIN=stable RUSTFLAGS="-D warnings" cargo test --workspace --all-targets --all-features

# Thread-stress and GPU suites run natively in `test` (the Metal FFI cannot run under Miri).
# Miri on the library unit tests (graph logic, CPU kernels, parsers; needs nightly's miri).
miri:
    # Without the flag, Miri varies the last bits of functions such as `tanh` between calls.
    RUSTFLAGS="-D warnings" MIRIFLAGS="-Zmiri-deterministic-floats" cargo +nightly miri test -p nuvec-core --lib
    RUSTFLAGS="-D warnings" MIRIFLAGS="-Zmiri-disable-isolation" cargo +nightly miri test -p nuvec-io -p nuvec-cpu --lib

# Miri on every CPU test, integration suites included (slow; run before releases).
miri-full:
    cargo +nightly miri test -p nuvec-core
    MIRIFLAGS="-Zmiri-disable-isolation" cargo +nightly miri test -p nuvec-io -p nuvec-cpu --lib

# ── Metal kernels ─────────────────────────────────────────────────────────────

# Build the kernel library (precompiled when the Metal toolchain is installed).
metallib:
    cargo build -p nuvec-kernels

# Fail unless the kernel library is precompiled and contains the expected kernels.
metallib-check:
    NUVEC_REQUIRE_METALLIB=1 cargo test -p nuvec-kernels

# GPU runtime tests with Metal API validation (skip without a Metal device).
metal-check:
    cargo test --locked -p nuvec --no-default-features --test device_report
    MTL_DEBUG_LAYER=1 cargo test -p nuvec-gpu
    NUVEC_METALLIB=off MTL_DEBUG_LAYER=1 cargo test -p nuvec-gpu --test runtime
    # Runtime-compiled kernels give the precompiled results (MLX fixtures, bit-exact fused ops).
    NUVEC_METALLIB=off cargo test -p nuvec-core --test gpu --test back_pressure --test fast --test mlx
    # Out-of-bounds GPU reads and writes do not panic: shader validation turns them into
    # errors (paged and indexing kernels, Fourier transforms, random primitives).
    MTL_SHADER_VALIDATION=1 cargo test -p nuvec-core --test fast --test fft --test primitive_fuzz
    MTL_DEBUG_LAYER=1 cargo test -p nuvec-core --test gpu --test back_pressure --test fast --test donation --test determinism
    # Determinism across processes with runtime-compiled kernels (and the hash for
    # `just determinism-xbuild`).
    NUVEC_METALLIB=off cargo test -p nuvec-core --test determinism
    # A long decode loop leaves no Objective-C object outside an autorelease pool.
    scripts/checks/leak_check.sh

# Stage only the browser runtime from the locked npm release.
site-assets:
    npm ci --prefix site/demo --ignore-scripts --no-audit --no-fund
    rm -rf site/static/adapter/runtime
    mkdir -p site/static/adapter/runtime
    cp THIRD_PARTY_NOTICES site/static/adapter/runtime/
    cd site/demo/node_modules/nuvec && cp -R LICENSE-* core.js lazy.js wasm webgpu ../../../static/adapter/runtime/

# Build the website (Zola) into site/public.
site: site-assets
    zola --root site build

# Serve the website locally with live reload.
site-serve: site-assets
    zola --root site serve

# ── MLX reference (needs uv; never part of `ci`) ──────────────────────────────

# Re-record the MLX fixtures replayed by `tests/mlx.rs` (pinned MLX, CPU device).
fixtures:
    uv run scripts/fixtures/mlx_fixtures.py

# Record nuvec-lm fixtures with mlx-lm. Use --only packed for AWQ and GPTQ.
[positional-arguments]
lm-fixtures *args:
    uv run scripts/fixtures/lm_fixtures.py "$@"

# Re-records the nuvec-nn fixtures from MLX (needs uv).
nn-fixtures:
    uv run scripts/fixtures/nn_fixtures.py

# Re-records the nuvec-nn layer fixtures (forward values and gradients) from MLX (needs uv).
nn-layer-fixtures:
    uv run scripts/fixtures/nn_layer_fixtures.py

# Re-records the safetensors and npy files written by MLX and NumPy for nuvec-io's tests.
io-fixtures:
    uv run scripts/fixtures/io_fixtures.py

# Qwen3-0.6B in Chrome: nuvec vs WebLLM. PACKAGE is a tarball of javascript/scripts/pack.sh.
bench-browser package snapshot *args:
    uv run scripts/benchmarks/browser.py '{{package}}' '{{snapshot}}' {{args}}

# Same-machine benchmark table: nuvec vs MLX (CPU device).
bench-mlx:
    uv run scripts/benchmarks/vs_mlx.py

# GPU GEMM shape matrix: nuvec vs MLX (TFLOP/s).
[positional-arguments]
bench-gemm *shapes:
    uv run scripts/benchmarks/bench_gemm.py "$@"

# Metal 4 TensorOps run on every Apple GPU of macOS 26.2, so the NAX kernels can be forced on.
# NAX kernels forced on: equal to the CPU and SIMD kernels, they are the ones that run, minos ≤ 15.
nax-check:
    NUVEC_NAX=on NUVEC_PROFILE=1 MTL_DEBUG_LAYER=1 cargo test -p nuvec-core --test nax
    NUVEC_NAX=on NUVEC_METALLIB=off cargo test -p nuvec-core --test nax
    # The NAX library leaves the deployment floor alone: binaries still load on macOS 15.
    bin=$(cargo test -q -p nuvec-core --test nax --no-run --message-format=json | jq -r 'select(.executable != null) | .executable' | tail -1); \
    minos=$(otool -l "$bin" | awk '/LC_BUILD_VERSION/ {f=1} f && /minos/ {print $2; exit}'); \
    echo "minos $minos"; [ "${minos%%.*}" -le 15 ]

# On an M5-class Mac: the NAX report (correctness and speed vs SIMD and MLX) to attach to an issue.
nax-report:
    scripts/benchmarks/nax_report.sh

# GPU quantized matrix products (4-bit decode and prefill shapes): nuvec vs MLX.
bench-quant *filter:
    uv run scripts/benchmarks/quant.py {{filter}}

# GPU fused operations (norms, RoPE, softmax, log-sum-exp, cross entropy): nuvec vs MLX.
bench-fast *filter:
    uv run scripts/benchmarks/fast.py '{{filter}}'

# GPU convolutions (implicit GEMM, Winograd, depthwise, transposed): nuvec vs MLX.
bench-conv *filter:
    uv run scripts/benchmarks/conv.py {{filter}}

# GPU Hadamard, einsum, qqmm, segmented and block-masked products: nuvec vs MLX.
bench-special *filter:
    uv run scripts/benchmarks/special.py {{filter}}

# Caller and worker times for a packed CPU projection (TSV).
bench-packed:
    cargo bench -q --locked -p nuvec-cpu --bench packed_submission


# Paged decode attention (window and sinks) against the same keys stored contiguously.
bench-paged:
    cargo bench -q -p nuvec-core --bench paged

# GPU compiled element-wise functions (GELU, SwiGLU gating, Adam step): nuvec vs MLX.
[positional-arguments]
bench-compile *args:
    uv run scripts/benchmarks/compile.py "$@"

# all_sum over the TCP ring (2 and 4 ranks over loopback): nuvec vs MLX's ring backend.
bench-distributed:
    uv run scripts/benchmarks/distributed.py

# Speculative decoding (MTP, prompt lookup) vs mlx-lm plain and draft-model decoding.
bench-spec:
    uv run scripts/benchmarks/spec.py

# Text generation (prefill and decode) with a cached model: nuvec-lm vs mlx-lm.
bench-lm model="mlx-community/Qwen3-8B-4bit" tokens="256":
    uv run scripts/benchmarks/lm.py {{model}} {{tokens}}

# Sampled speculative decoding against plain sampling: a chi-square test over 20,000 seeded
# runs per drafter (greedy-continuation drafts and the MTP head; a few minutes).
spec-chi-square:
    cargo test --release -p nuvec-lm --test lm sampled_speculation_passes_a_chi_square_test -- --ignored --nocapture

# Arrays of 2^32 elements and more on the GPU (element-wise, matrix products, softmax, the
# attention composition over 8 GiB of scores; ~14 GB of GPU memory, run alone).
test-large:
    cargo test --release -p nuvec-core --test large -- --ignored --nocapture

# Parity record: nuvec-lm vs mlx-lm and vs the previous release (exit 4 on a confirmed
# regression). `--tier smoke` ~10 min, quick (default) ~45 min, `--tier full` hours.
[positional-arguments]
bench-parity *args:
    uv run --python 3.13 scripts/bench_parity.py "$@"

# Collect a focused Qwen replay or verify it offline without loading model weights.
[positional-arguments]
hybrid-decode *args:
    #!/bin/sh
    if [ "$#" -eq 0 ]; then set -- --help; fi
    if [ "$1" = collect ]; then
        exec uv run --python 3.13 scripts/hybrid_decode.py "$@"
    fi
    exec python3 -S scripts/hybrid_decode.py "$@"

# Greedy tokens against mlx-lm's on a cached checkpoint: mlx-lm's reference
# (`scripts/greedy_reference.py`), then `examples/greedy_parity` (identical prompts, or the
# first differing step with both engines' margins).
parity-tokens model="mlx-community/Qwen3-8B-4bit" tokens="256":
    uv run --python 3.13 scripts/greedy_reference.py {{model}} --tokens {{tokens}} --out target/parity/$(basename {{model}}).json
    cargo run --release -q -p nuvec --example greedy_parity -- --model {{model}} --reference target/parity/$(basename {{model}}).json

# Validates the committed benchmark records (default: everything under site/static/benchmarks).
[positional-arguments]
bench-validate *paths:
    uv run scripts/validate_parity.py "$@"

# Compares two parity records: fails if a nuvec / mlx-lm ratio fell by more than 2%.
bench-compare base candidate:
    uv run scripts/validate_parity.py --compare {{base}} {{candidate}}

# Measure a fixed adapter workload at a byte budget, or look up a saved report.
[positional-arguments]
training-capacity *args:
    #!/bin/sh
    for arg in "$@"; do
        case "$arg" in
            --select|--select=*|-h|--help) exec python3 scripts/training/bench_lora.py --capacity "$@" ;;
        esac
    done
    exec uv run --python 3.13 scripts/training/bench_lora.py --capacity "$@"

# Inspect the published held-out adapter comparison offline, or collect a fresh one.
[positional-arguments]
adapter-quality *args:
    #!/bin/sh
    if [ "$#" -eq 0 ]; then
        set -- check site/static/experiments/moe-heldout-adapter-m4-pro.json
    fi
    if [ "$1" = collect ]; then
        for arg in "$@"; do
            case "$arg" in -h|--help) exec python3 -S scripts/training/heldout_adapter.py "$@" ;; esac
        done
        exec uv run --python 3.13 scripts/training/heldout_adapter.py "$@"
    fi
    exec python3 -S scripts/training/heldout_adapter.py "$@"

# Run public scorer controls, plan a paired study or check frozen answers.
[positional-arguments]
adapter-transfer *args:
    #!/bin/sh
    if [ "$#" -eq 0 ]; then set -- --help; fi
    exec python3 -S scripts/training/adapter_transfer.py "$@"

# Inspect the measured Rust completions, rescore them, or run the paired trial.
[positional-arguments]
rust-completions *args:
    #!/bin/sh
    if [ "$#" -eq 0 ]; then
        set -- check
    fi
    exec python3 -S scripts/training/rust_completion_quality.py "$@"

# Checkpoint loading (2 GiB safetensors, warm page cache): nuvec vs MLX.
bench-load:
    uv run scripts/benchmarks/load.py

# Attention under a score-memory cap (tiled kernel vs blocked composition) at long-prefill chunk
# shapes: nuvec vs MLX; the table behind the capped routing rule.
bench-attention-route *filter:
    uv run scripts/benchmarks/attention_route.py {{filter}}

# Few-row products (B = 1..16: dense, quantized, gathers) against 0.3.0's routing and MLX;
# prints the largest row count that keeps up (`ROW_INDEPENDENT_ROWS`).
bench-rows *filter:
    uv run scripts/benchmarks/rows.py {{filter}}

# Decode attention over 8- and 4-bit KV caches against bf16 (4K–64K keys): nuvec vs MLX.
bench-kv-attention:
    uv run scripts/benchmarks/kv_attention.py

# DFlash decoding (Qwen3-8B 4-bit, 4-bit drafter) against plain decoding: nuvec vs dflash-mlx.
bench-dflash:
    uv run scripts/benchmarks/dflash.py

# Verify attention (1–8 causal rows over 4K–32K keys): nuvec vs MLX, and each against one row.
bench-verify *filter:
    uv run scripts/benchmarks/verify.py {{filter}}

# ── Downstream and long-running checks ────────────────────────────────────────

# A server-like workload on a caller-owned thread for HOURS hours: fails if the process
# footprint grows by 64 MiB or more after warm-up (CSV in target/soak/).
soak HOURS="1":
    cargo run --release -p nuvec --example soak -- --hours {{HOURS}}

# Determinism across build modes: the precompiled and the runtime-compiled kernels give
# the same output hash.
determinism-xbuild:
    #!/usr/bin/env bash
    set -euo pipefail
    cargo test -q -p nuvec-core --test determinism -- results_are_bit_identical_across_processes
    NUVEC_METALLIB=off cargo test -q -p nuvec-core --test determinism -- results_are_bit_identical_across_processes
    a=$(cat target/determinism/precompiled.hash) b=$(cat target/determinism/runtime.hash)
    echo "precompiled $a"
    echo "runtime     $b"
    [ "$a" = "$b" ] || { echo "✗ build modes differ" >&2; exit 1; }
    echo "✓ precompiled and runtime-compiled kernels agree"

# Downloads MNIST and trains MLX's example model with nuvec and MLX (M1 exit criterion).
[positional-arguments]
mnist *args:
    uv run scripts/training/mnist_vs_mlx.py "$@"

# ── Constitution gates ────────────────────────────────────────────────────────

# Licenses, advisories, sources, and the ban on native C/C++ builds (Principle I).
deny:
    cargo deny --all-features check

# Tracked files must not cite the untracked internal planning folders.
internal-paths:
    #!/usr/bin/env bash
    set -euo pipefail
    if git grep --untracked -nI -E '(^|[^[:alnum:]_.-])(concepts|specs|\.specify)/' -- . ':!.gitignore'; then
        echo "✗ public files reference internal planning folders (above)" >&2
        exit 1
    else
        status=$?
        if (( status != 1 )); then exit "$status"; fi
    fi
    echo "✓ no internal planning paths in public files"

# The crates CI builds on Linux (no Metal) compile without warnings there.
portable-check:
    rustup target add x86_64-unknown-linux-gnu >/dev/null 2>&1 || true
    RUSTFLAGS="-D warnings" cargo check --target x86_64-unknown-linux-gnu -p nuvec-core -p nuvec-cpu -p nuvec-io -p nuvec-kernels -p nuvec-gpu -p nuvec --all-targets

# Crate dependencies follow the layering: lower layers never depend on higher ones.
layering:
    #!/usr/bin/env bash
    set -euo pipefail
    allowed='
    nuvec-core -> nuvec-cpu
    nuvec-core -> nuvec-gpu
    nuvec-core -> nuvec-macros
    nuvec-compile -> nuvec-core
    nuvec-io -> nuvec-core
    nuvec-distributed -> nuvec-core
    nuvec-gpu -> nuvec-kernels
    nuvec-nn -> nuvec-core
    nuvec-nn -> nuvec-compile
    nuvec-nn -> nuvec-io
    nuvec-lm -> nuvec-core
    nuvec-lm -> nuvec-compile
    nuvec-lm -> nuvec-io
    nuvec-lm -> nuvec-nn
    nuvec -> nuvec-core
    nuvec -> nuvec-compile
    nuvec -> nuvec-gpu
    nuvec -> nuvec-io
    nuvec -> nuvec-distributed
    nuvec -> nuvec-macros
    nuvec -> nuvec-nn
    nuvec -> nuvec-lm
    nuvec-python -> nuvec
    '
    edges=$(cargo metadata --format-version 1 --no-deps | jq -r '
        .packages[] | .name as $from | .dependencies[]
        | select(.name | startswith("nuvec")) | select(.kind == null)
        | "\($from) -> \(.name)"')
    bad=0
    while IFS= read -r edge; do
        [ -z "$edge" ] && continue
        if ! sed "s/^ *//" <<<"$allowed" | grep -qxF "$edge"; then
            echo "✗ disallowed dependency: $edge" >&2
            bad=1
        fi
    done <<<"$edges"
    [ "$bad" -eq 0 ] && echo "✓ crate layering"
    exit "$bad"

# The array API hard cut (0.4): no 0.3 names anywhere, graph-level types only through
# `graph::` in user-facing code, and no `?` applied to an array op in user-facing code.
api-hygiene:
    #!/usr/bin/env bash
    set -euo pipefail
    if rg -n --glob '!*.bin' 'legacy|Array::(scalar|full)\b|split_pair|shape_usize' crates README.md site/content; then
        echo "✗ 0.3 API names (above)" >&2
        exit 1
    fi
    if rg -n 'SliceArg' README.md site/content crates/*/src/lib.rs crates/*/examples | grep -v 'graph::' | grep -v 'pinned absent'; then
        echo "✗ SliceArg outside graph:: in user-facing code (above)" >&2
        exit 1
    fi
    # The positional tree API of 0.3: hand-written module visitors, positional
    # updates and `nn::value_and_grad` are gone.
    if rg -n 'update_trainable|Parameters<|Frozen<|nuvec_nn::value_and_grad|value_and_grad\(&' crates README.md site/content; then
        echo "✗ 0.3 tree/module API names (above)" >&2
        exit 1
    fi
    scripts/checks/check_no_op_try.sh
    echo "✓ API hygiene"

# Models derive their trees: no hand-written `visit`/`visit_mut` in nuvec-nn and
# nuvec-lm, except the one for boxed optimizers.
no-hand-visits:
    #!/usr/bin/env bash
    set -euo pipefail
    hits=$(grep -rnE "fn visit(_mut)?\(" crates/nuvec-nn crates/nuvec-lm | grep -v "^crates/nuvec-nn/src/optim.rs:" || true)
    if [ -n "$hits" ]; then
        echo "$hits"
        echo "✗ hand-written tree visits in nuvec-nn/nuvec-lm (derive Module or Tree instead)" >&2
        exit 1
    fi
    echo "✓ no hand-written visits"

# Every crate that ships ported MLX or mlx-lm code carries THIRD_PARTY_NOTICES, identical to
# the root copy and included in its package.
notices:
    #!/usr/bin/env bash
    set -euo pipefail
    for c in nuvec-core nuvec-cpu nuvec-gpu nuvec-kernels nuvec-nn nuvec-lm nuvec-compile nuvec-distributed; do
        cmp -s THIRD_PARTY_NOTICES "crates/$c/THIRD_PARTY_NOTICES" || { echo "✗ crates/$c/THIRD_PARTY_NOTICES differs from the root" >&2; exit 1; }
        cargo package -p "$c" --list --allow-dirty 2>/dev/null | grep -qx THIRD_PARTY_NOTICES || { echo "✗ $c does not package THIRD_PARTY_NOTICES" >&2; exit 1; }
    done
    echo "✓ third-party notices"

# The docs build as docs.rs runs it: no Metal toolchain call (a fake `xcrun` on PATH records
# any `metal`/`metallib` call and passes everything else, such as rustc's SDK lookup, to the
# real one), and every published crate documents the Apple target.
docs-rs:
    #!/usr/bin/env bash
    set -euo pipefail
    fake="$PWD/target/fake-xcrun"
    rm -rf "$fake" && mkdir -p "$fake"
    printf '#!/bin/sh\nfor a in "$@"; do case "$a" in metal|metallib) touch "%s/called"; exit 1;; esac; done\nexec /usr/bin/xcrun "$@"\n' "$fake" > "$fake/xcrun"
    chmod +x "$fake/xcrun"
    DOCS_RS=1 PATH="$fake:$PATH" RUSTDOCFLAGS="-D warnings" CARGO_TARGET_DIR=target/docs-rs \
        cargo doc -q --workspace --no-deps --all-features
    [ ! -e "$fake/called" ] || { echo "✗ the docs build called xcrun" >&2; exit 1; }
    scripts/checks/check_docs_rs_meta.sh
    echo "✓ docs.rs build"

# Public docs make no claim the code does not keep (rejected phrases).
docs-claims:
    scripts/checks/check_docs_claims.sh

# The support matrix names tests that exist (`--write` updates the page).
support-matrix *args:
    python3 scripts/checks/support_matrix.py {{args}}

# Build the guides' Rust snippets in a fresh project; run those not marked `no_run`.
doc-snippets:
    python3 scripts/checks/doc_snippets.py

# Stable rustdoc can read published baselines whose MSRV exceeds the current minimum.
semver:
    cargo +stable semver-checks --package nuvec

# The release's API gate: the pinned surface, then semver.
api-check:
    cargo test -p nuvec --test api_surface
    just semver

# A release: version bump, changelog section, every gate, then a commit and tag `vX.Y.Z`
# (not pushed). Benchmarks are separate (RELEASING.md).
[positional-arguments]
release version:
    #!/usr/bin/env bash
    set -euo pipefail
    v="$1"
    [ -z "$(git status --porcelain)" ] || { echo "commit or stash your changes first"; exit 1; }
    python3 scripts/checks/version.py --set "$v"
    just msrv
    just ci
    cargo publish --workspace --dry-run --locked --allow-dirty
    just api-check
    git diff --quiet || git commit -qam "release: $v"
    git tag "v$v"
    echo "tagged v$v; push with: git push origin main v$v"

# Every MLX and mlx-lm pin under scripts/ matches scripts/oracle.toml.
oracle-pins:
    python3 scripts/checks/oracle_pins.py

# Move the MLX oracle: rewrite scripts/oracle.toml and every script pin, then check.
pin-mlx mlx mlx-lm:
    python3 scripts/checks/oracle_pins.py --set {{quote(mlx)}} {{quote(mlx-lm)}}

# Fuzz one target (nightly, cargo-fuzz); lists the targets without one.
fuzz target="" secs="60":
    #!/usr/bin/env bash
    set -euo pipefail
    [ -d fuzz ] || { echo "✗ no fuzz/ crate in this checkout" >&2; exit 1; }
    cd fuzz
    if [ -z {{quote(target)}} ]; then cargo +nightly fuzz list; exit 0; fi
    mkdir -p corpus/{{target}}
    cargo +nightly fuzz run {{quote(target)}} corpus/{{target}} seeds/{{target}} -- -max_total_time={{quote(secs)}} -max_len=262144

# Fuzz every target for `secs` seconds each.
fuzz-all secs="60":
    #!/usr/bin/env bash
    set -euo pipefail
    [ -d fuzz ] || { echo "✗ no fuzz/ crate in this checkout" >&2; exit 1; }
    for target in $(cd fuzz && cargo +nightly fuzz list); do
        just fuzz "$target" {{quote(secs)}}
    done

# ── Everything ────────────────────────────────────────────────────────────────

# GPU tests fail instead of skipping without a Metal device (`NUVEC_REQUIRE_GPU=1`).
ci:
    python3 scripts/checks/version.py
    python3 scripts/checks/oracle_pins.py
    NUVEC_REQUIRE_GPU=1 just fmt-check lint test doc miri deny metallib-check metal-check nax-check internal-paths layering api-hygiene no-hand-visits notices docs-rs docs-claims doc-snippets portable-check support-matrix

# Compare the current MLX reference with nuvec on a physical Apple GPU.
[positional-arguments]
qualify-mlx *args:
    #!/bin/sh
    exec uv run --python 3.13 scripts/qualify_mlx.py "$@"

# Benchmark sparse latent attention against its dense reference.
bench-sparse-mla *args:
    uv run scripts/bench_sparse_mla.py {{args}}

# Compare exact DFlash widths using the same prompts, tokens and checkpoint revisions.
bench-exact-verify *args:
    python3 scripts/bench_exact_verify.py {{args}}

# Exercise quantized paged KV capacity, memory and throughput against dense pages.
bench-paged-quantized-kv *args:
    uv run scripts/bench_paged_quantized_kv.py {{args}}

# Build the Python wheel, check annotations and test the installed package.
python:
    scripts/python-check.sh

# Regenerate the native module's type stubs (python/nuvec/_native/*.pyi) after binding changes.
python-stubs:
    cd python && uvx --from 'maturin>=1.16,<2' maturin generate-stubs -o target-stubs
    rm -rf python/nuvec/_native && mv python/target-stubs/nuvec/_native python/nuvec/_native
    rm -rf python/target-stubs

# Compare the Python API with MLX's (names and signatures) and time calls against MLX.
python-parity:
    uv run --python 3.11 --with 'mlx==0.33.0' --with ./python python scripts/checks/python_surface.py
    uv run --python 3.11 --with 'mlx==0.33.0' --with ./python python scripts/benchmarks/python_calls.py

# RunPod CUDA qualification (paid). Sync uses the current commit.
[positional-arguments]
cuda-remote *args:
    @python3 scripts/cuda_remote.py "$@"
