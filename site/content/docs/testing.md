+++
title = "Testing nuvec against MLX"
description = "How nuvec checks its results against recorded MLX outputs, and how to run the version, memory, WebGPU and model parity checks yourself."
weight = 130
[extra]
group = "Project"
+++

Nuvec's tests compare every operation with outputs recorded from MLX across dtypes, strides and gradients, and compare greedy tokens with mlx-lm on reference models. Run `just ci` for formatting, lint, workspace tests, documentation, Miri and Metal checks. The Rust tests read checked-in reference data; regenerating it requires Python and the pinned MLX environment (`just fixtures`).

## How do I check package versions?

Run the command for your application from its project directory. For Python, activate the environment you use to run the model.

| Package | Command |
|---|---|
| Rust | `cargo tree -p nuvec --depth 0` |
| Python | `python -c "from importlib.metadata import version; print(version('nuvec'))"` |
| JavaScript | `npm ls nuvec --depth=0` |

In a Nuvec checkout, `python3 scripts/checks/version.py` checks the source manifests and Cargo lockfiles offline. An installed package can differ from the checkout.

## How do I check memory after repeated requests?

Warm up the model, wait for the results and drop request arrays, including views. Compare the same shapes at the same point in each batch. On Metal, `nuvec::memory::stats().active_with_mapped` already includes mapped files. Read `cache` separately to see what the allocator can reuse. A larger process footprint alone cannot tell you which arrays are still live.

Run each check separately from the repository root. The Metal check temporarily lowers the process-wide allocation limit and verifies recovery on Apple Silicon.

```sh
cargo test -p nuvec --test memory_metal -- --ignored --exact repeated_cpu_requests --nocapture
cargo test -p nuvec --test memory_metal -- --ignored --exact repeated_metal_requests --nocapture
```

Each run alternates four shapes with a two-entry trace cache. Expect misses to rise while the entry count stays at two. [Inspect trace reuse](@/docs/compile.md#why-does-my-function-trace-again).

## How do I test the WebGPU decoder?

The single-layer test creates its own four-bit weights and tokenizer. From the repository root, build and serve the JavaScript package in a temporary directory. Use Node.js 24+, npm, Rust and Python 3.

```sh
rustup target add wasm32-unknown-unknown
out=$(mktemp -d)
version=$(node -p "require('./javascript/package.json').version")
bash javascript/scripts/pack.sh "$version" "$out"
tar -xzf "$out/nuvec-$version.tgz" -C "$out"
cp javascript/tests/decoder-model.mjs "$out/"
python3 -m http.server 8000 --bind 127.0.0.1 --directory "$out"
```

Open `http://127.0.0.1:8000/` in a browser with hardware WebGPU. Run this in the developer console.

```js
await (await import("./decoder-model.mjs")).trial()
```

Expect token `65` and text `"b"`. The test rejects a malformed layer, checks the gate and up weights are in the right order, and repeats a short prompt after 4,096 tokens to check that histories stay separate. Stop the server with Ctrl+C.

## Recorded MLX results

Array fixtures cover dtype promotion, noncontiguous views, gradients, batching and keyed random streams. Element-wise GPU tests compare output hashes with MLX, including every float16 and bfloat16 input word for unary functions. Product tolerances account for dtype and reduction length.

Run `just qualify-mlx --fixture-only` for the CPU and Metal numerical checks. The reference CPU ledger records chunk differences by operation and dtype for the M4 Pro on macOS build 26B131. [CPU replay and first-difference diagnostics](@/docs/arrays.md#checking-cpu-activation-results)

## Reference models

Start with `just qualify-mlx --preflight`. It checks the MLX version header, 16 hash chunks per row, and all 56 distinct operations for each device and dtype. It also checks the frozen prompt lengths, cached revisions, tokenizer files and indexed shard names and reports disk space, swap use and offline Metal compiler availability. It skips compilation and inference. An `inputs-ready` result covers file presence and metadata. It cannot certify weight contents or numerical agreement.

Run `just qualify-mlx` with Qwen3-8B-4bit and Qwen3.5-9B-4bit in your Hugging Face cache to compare 256 greedy tokens on each of eight frozen prompts per checkpoint. For another cached checkpoint, use `just parity-tokens MODEL`.

Each run prints a fresh path under `.qualification/`. Use `--out PATH` to choose another unused file. Each completed Rust prompt updates the report atomically. After an interruption, inspect `phase` and `greedy[].cases`. Retry with a fresh file. The release validator requires a full passing run and checks the Rust replay source against the selected tag.

### Packed AutoAWQ and GPTQ checkpoints

```sh
NUVEC_REQUIRE_GPU=1 cargo test -p nuvec-lm --test lm packed_checkpoints::
just lm-fixtures --only packed
```

The test checks prompt logits and 12 greedy tokens with whole-prompt and chunked prefill for Qwen3 AutoAWQ, Llama GPTQ v1 and Qwen3 GPTQ v2. Logits must match bit for bit on the recording GPU architecture. Other architectures use an absolute tolerance of 1% of the largest absolute reference logit, with a minimum reference scale of one.

The second command regenerates the three seeded checkpoints and their reference outputs. Use `just lm-fixtures --help` to list the fixture groups.
