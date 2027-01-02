+++
title = "GPU support: Metal, CUDA and WebGPU"
description = "Which devices nuvec runs on, how to select one, and how to manage and profile GPU memory."
weight = 50
[extra]
group = "GPU"
+++

Nuvec runs on the CPU everywhere, on Metal on Apple Silicon, on [NVIDIA CUDA](#does-nuvec-support-cuda) on Linux, and on WebGPU in browsers. Rust and Python use the GPU by default if it is ready. Call `nuvec::device_report()` in Rust or run `python -m nuvec` to see which devices are ready.

## Which package should I install?

- **Rust** · Start with [nuvec](@/docs/getting-started.md). It includes Metal on macOS and [CUDA](#does-nuvec-support-cuda) on Linux.
- **Python** · The [standard wheel](@/docs/python.md#how-do-i-check-an-installed-wheel) includes Metal on macOS and [CUDA](@/docs/python.md#how-do-i-run-python-on-cuda) on Linux.
- **JavaScript** · [npm install nuvec](@/docs/javascript.md) includes Wasm CPU, browser WebGPU, and Metal or CUDA in Node.js. For gradients choose CPU explicitly.

## Do I need a Metal feature in Cargo?

No. The default features of `nuvec` are `metal`, `cuda`, `accelerate` and `lm`, so `cargo add nuvec` on macOS includes Metal and Apple's Accelerate for CPU matrix products and linear algebra, as MLX's CPU does. `cuda` applies on Linux only and `metal` on macOS only.

To run on CPU on a Mac, select `Device::cpu()` with `with_stream`. You can keep Metal available for other requests.

To build without Metal, disable the default features; add `accelerate` and `lm` back as needed. Without `accelerate` the CPU runs pure Rust. In a workspace checkout, try the same example both ways.

```sh
cargo run -p nuvec --example digits --no-default-features -- cpu
cargo run -p nuvec --example digits --no-default-features --features metal -- metal
```

If another dependency enables Metal, `cargo tree -e features -i nuvec-core` shows which one.

## Which backend is selected?

Call `nuvec::device_report()` to check backend availability. The entries are always CPU, Metal and CUDA in that order.

```rust
for device in nuvec::device_report() {
    println!("{}: {}", device.backend, device.status.code());
    if let Some(action) = device.action() {
        println!("{action}");
    }
}
```

`selected` follows the current thread’s stream. `compiled()` means the build includes the backend. Use `is_ready()` to check availability now. For a single backend, call `DeviceReport::cpu()`, `DeviceReport::metal()` or `DeviceReport::cuda()`.

`default_stream().device.backend()` returns the same name as the selected report. Inside `with_stream`, use this to check placement. `default_device()` reports the initial device. [Python device selection](@/docs/python.md#how-do-i-select-a-device) uses the same identifiers.

`Device::from_backend("cpu")?`, `Device::from_backend("metal")?` and `Device::from_backend("cuda")?` resolve the requested device without changing the thread's stream. Use `nuvec::with_stream(device, || ...)` to run a scoped computation. Unknown or unavailable names return an error.

## Which models can I run?

| Workload | Metal | CUDA | Browser WebGPU |
|---|---|---|---|
| Two-layer [four-bit digit classifier](@/docs/javascript.md#run-a-four-bit-digit-classifier) | [Rust](@/docs/neural-networks.md#load-packed-layers-by-name) and Python | Rust and Python on A40 and L4 | JavaScript |
| [YOLOv8n detection and pose](https://github.com/hupe1980/nuvec/tree/main/examples/yolo) | Rust example | Unsupported | Unsupported |
| [Text generation](@/docs/llm.md) | Rust and Python | [Rust and Python](@/docs/cuda.md#can-i-run-a-quantized-decoder-on-cuda) | [Streaming greedy completions, including the Base variant](@/docs/javascript.md#run-qwen3-in-a-browser) |

Check the exact checkpoint with `python -m nuvec --check cuda --model /path/to/checkpoint`. In a browser, choose WebGPU or Wasm explicitly.

## Does nuvec support CUDA?

Yes, on Linux x86-64 and arm64, with only the NVIDIA driver installed. [NVIDIA CUDA](@/docs/cuda.md) has the requirements, precision and limits.

## Can I check a graph before submitting it?

Use `let pending = nuvec::schedule(&outputs);` followed by `pending.validate()?;`, which reports errors recorded while the graph was built, such as mismatched shapes. Then call `pending.eval()?;` or `pending.async_eval()?;`. [Python example](@/docs/python.md#how-can-i-check-a-graph-without-running-it)

## How does work reach the Metal GPU?

Nuvec groups Metal operations into command buffers so the CPU can prepare new work while the GPU runs.

- **Growing command buffers.** An evaluation that starts with the GPU idle commits after 8 dispatches, so the GPU starts quickly, then doubles the batch while the GPU is busy (up to 256). A command buffer that makes new buffers commits after 50 dispatches, as MLX's 50 ops, so later work reuses its intermediates.
- **Minimal barriers.** Dispatches that don't depend on each other run concurrently within a command buffer; a memory barrier is inserted only when a dispatch reads what an earlier one wrote.
- **Ordering by fences.** Command buffers are ordered through per-buffer fences, so independent work from different evaluations can overlap on the GPU.
- **Errors.** If a command buffer fails, its outputs, later chunks of that evaluation and dependent reads report the failure. Reading a failed array again returns the same error. On a healthy device, retry with a fresh graph built from unaffected inputs.

Kernels are compiled ahead of time into `nuvec.metallib` when Apple's Metal toolchain is installed. Otherwise their sources are embedded and compiled, with the same options, when the GPU is first used: about 20 seconds once, then cached by macOS (`NUVEC_METALLIB=off` selects this mode; `NUVEC_REQUIRE_METALLIB=1` makes it a build error).

Metal shader validation can increase threadgroup memory requirements. Nuvec checks the compiled size before selecting an attention kernel..

To exercise the affected routes, run `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 NUVEC_REQUIRE_GPU=1 cargo test -p nuvec-core --test fast attention -- --test-threads=1`.

When comparing revisions, give each checkout its own Cargo target directory. The kernel build script tracks the checkout path as well as shader source changes.

## Unified memory, safely

Buffers live in shared memory: the CPU reads GPU results in place. Rust's ownership keeps CPU and GPU from racing: CPU access waits until submitted work using a buffer is done, and GPU writes need exclusive access to the buffer.

Three techniques keep memory low:

- **Reuse while the GPU runs.** A buffer dropped while submitted work still uses it goes back to the cache immediately; later GPU work may reuse it, ordered after those uses by its fences (MLX does the same).
- **In-place updates (donation).** When an update's input is owned by nothing else — no other handle, view or pending consumer — the update writes into it instead of copying. That covers inputs computed earlier in the same evaluation and inputs still being computed by earlier, in-flight work, which is what lets a decode loop submit step *n + 1* before reading token *n*. Element-wise operations and softmax do the same with an input of the output's dtype and shape, as in MLX.
- **Early release.** Intermediates of 16 MiB or more return to the allocator as soon as their last consumer is encoded, without waiting for the command buffer to be committed.

When writing an in-place Metal kernel, pass the writable range through one device pointer. Read the prior value and write its replacement through that pointer. A fence orders separate dispatches. Apple defines the argument overlap rule within a single dispatch in section 5.2. [Metal Shading Language specification](https://developer.apple.com/metal/Metal-Shading-Language-Specification.pdf)

## Memory limits

The allocator follows MLX's rules (a size-bucketed cache, least-recently-used eviction, a memory limit at 1.5× the GPU's recommended working set capped at 95% of RAM). `nuvec::memory` has MLX's memory functions, under MLX's names without `get_`:

```rust,no_run
use nuvec::memory;

memory::set_memory_limit(24 << 30); // allocations and mappings beyond fail instead of swapping
memory::set_cache_limit(4 << 30);   // trim the buffer cache
println!("{}", memory::peak_memory()); // MLX's get_peak_memory
let stats = memory::stats();        // every statistic: active, peak, cache, limits, wired and mapped bytes
memory::clear_cache();
```

The memory limit bounds `active + mapped` and refuses with an out-of-memory error (`Error::is_oom`), whereas MLX treats its limit as a guideline. `active_memory` and `peak_memory` include memory-mapped checkpoints, like MLX's figures, which count the weights MLX copies. `MemoryStats` also splits out the allocator's own buffers (`active`, `peak`). `reset_peak_memory` resets both peaks. `available_memory` says how much more the GPU can hold.

On CUDA the same functions act on its allocator, whose limits start at 95% of the GPU's memory. Without a GPU, every figure is zero and setting a limit has no effect, as in MLX's CPU build.

## Wired memory

`memory::set_wired_limit` keeps buffers resident while the GPU runs, through Metal **residency sets** attached to the command queue. As in MLX, the wired buffers are spread over sets of at most 5% of the GPU's working set each (64 MiB at least; `MLX_RESIDENCY_SET_MAX_PCT`), up to 32, so a set that loses residency under memory pressure brings back only its own buffers; `MLX_METAL_RESIDENCY_REFRESH_INTERVAL_MS` renews the sets' residency periodically. New buffers and memory-mapped checkpoints join the sets up to the limit; raising the limit wires waiting buffers, lowering it unwires them. Mapped checkpoints are not in `active` or `peak` (which count the allocator's buffers): `mapped`, `wired_mapped`, `active_with_mapped` and `peak_with_mapped` include them. It needs macOS 15 and a Metal 3 GPU (`memory::can_wire`), and the default is 0, as in MLX.

```rust,no_run
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let info = nuvec::metal::device_info().expect("a Metal GPU");
    nuvec::memory::set_wired_limit(info.recommended_working_set as usize)?;
    Ok(())
}
```

`nuvec::lm::WiredLimit` does this for the duration of a generation, as mlx-lm does.

## Neural Accelerators (M5)

M5-class GPUs have a Neural Accelerator in every GPU core, reached through Metal 4's TensorOps (`matmul2d` from Metal Performance Primitives). nuvec ships kernels for them in a second kernel library for macOS 26.2 and later; the baseline still runs on macOS 15. They cover dense GEMM (64 × 64 tiles, thin tiles of 16 or 32 rows or columns, and split K), affine 2/4/8-bit quantized products, and the sorted mixture-of-experts gather. Float32 products take them only with [`set_tf32`](@/docs/cuda.md#which-precision-does-cuda-use), since they multiply float32 at reduced precision.

Read `nuvec::metal::NAX_MODE` without initializing a device. The `NaxMode` variants describe precompiled kernels (`Precompiled`), embedded sources (`RuntimeSource`) or no library (`Absent`). `NaxMode` is non-exhaustive. Use `nuvec::metal::nax().is_active()` for the runtime decision.

- `NUVEC_NAX=auto` (default), `on` or `off`; `nuvec::metal::nax()` reports whether they run and why not.
- Under `auto` they run on M5-class GPUs (MLX's rule: generation 17 or later, 18 for the `p` class) and nowhere else.
- `NUVEC_NAX=on` forces them on any GPU with TensorOps (every Apple GPU on macOS 26.2). On earlier GPUs they run on the ordinary GPU cores at about the speed of the SIMD kernels.
- `just nax-report` checks their correctness, benchmarks them against nuvec's SIMD kernels and MLX's NAX path, and writes a report. You can [share the report](https://github.com/hupe1980/nuvec/issues/new?template=nax-report.md).

## Profiling

Set `NUVEC_PROFILE=1` to record the GPU time of every kernel:

```sh
NUVEC_PROFILE=1 cargo run --release -p nuvec --example bench -- \
    --model mlx-community/Qwen3-0.6B-4bit --text "Hello. " --repeats 160 --max-tokens 1
```

```text
GPU time, 961 prompt tokens: 823.0 ms
  498.16 ms  60.5%    382  nuvec_affine_qmm_t_bfloat16_gs64_b4_al1_batch0
  253.77 ms  30.8%     54  nuvec_steel_attention_bfloat16_…
   24.24 ms   2.9%    336  nuvec_copy_into_128_g3
```

In this mode every dispatch runs alone and is waited for, so each total is that kernel's own cost. The GPU idles between dispatches and its clocks drop, so absolute times are inflated: use the shares to find hotspots and the benchmarks to measure speed. `NUVEC_PROFILE=shapes` also splits totals by grid size; `nuvec::metal::profile::report()` returns the table to your program, and `nuvec.metal.profile_report(reset=True)` does in Python.

## Captures

`nuvec::metal::start_capture("run.gputrace")` and `stop_capture()` record the GPU work in between into a trace for Xcode, as MLX's `mx.metal.start_capture` does. Metal allows captures only with `MTL_CAPTURE_ENABLED=1` in the environment (or under Xcode); otherwise starting returns an error saying so. The file must end in `.gputrace` and not exist yet.
