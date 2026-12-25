+++
title = "GPU support: Metal, CUDA and WebGPU"
description = "Which devices nuvec runs on, how to select Metal or CUDA, what CUDA supports, and how to manage and profile GPU memory."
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

## Which operations ran on each device?

Read each pair from left to right. The first value is the result for a valid input. The second shows what happened when one input changed.

| Route | Dense | Four-bit | Causal attention | First gradient |
|---|---|---|---|---|
| Rust CPU | 64 / Shape | 64 / Scales | Ones / Ones | [2, 4, 6] / Scalar |
| Rust Metal | 64 / Shape | 64 / Scales | Ones / Ones | [2, 4, 6] / Scalar |
| npm Wasm CPU | 64 / Shape | 64 / Scales | Ones / Ones | [2, 4, 6] / Scalar |
| npm WebGPU | 64 / Shape | 64 / Scales | Ones / Ones | Use CPU / Scalar |
| Rust CUDA A40 · 595.112.13 | 64 / Shape | 64 / Scales | Ones / Ones | [2, 4, 6] / Scalar |
| Rust CUDA L4 · 595.112.07 | 64 / Shape | 64 / Scales | Ones / Ones | [2, 4, 6] / Scalar |

These checks use contiguous float32 inputs. A number or **Ones** describes every output element. For each refusal, correct the input or choose another device explicitly.

- **Dense** · Multiply all-ones matrices [2, 64] and [64, 8] with zero bias. **Shape** rejects seven bias values. Supply eight.
- **Four-bit** · Project [1, 64] through eight affine U4 rows of ones with group size 64. **Scales** rejects seven scales. Supply one per row.
- **Causal attention** · Zero queries and keys with unit values, all [1, 1, 2, 64]. The second value uses width 63.
- **First gradient** · Differentiate the sum of squares at [1, 2, 3]. **Scalar** means the loss was a vector without a seed. Sum it first. For **Use CPU**, evaluate the gradient with `await gradient.eval({ device: "cpu" })`.

[Run the Rust checks](https://github.com/hupe1980/nuvec/blob/main/crates/nuvec/tests/device_report.rs) with `cargo test -p nuvec --test device_report`. On CUDA set `NUVEC_REQUIRE_CUDA=1`. The two NVIDIA rows identify the drivers used for these inputs only. The [browser checks](@/docs/javascript.md) used Chrome 159 on Apple Silicon. Other shapes, derivatives and drivers need their own checks.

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
| [Text generation](@/docs/llm.md) | Rust and Python | [Rust and Python](#can-i-run-a-quantized-decoder-on-cuda) | [Streaming greedy completions, including the Base variant](@/docs/javascript.md#run-qwen3-in-a-browser) |

Check the exact checkpoint with `python -m nuvec --check cuda --model /path/to/checkpoint`. In a browser, choose WebGPU or Wasm explicitly.

## Does nuvec support CUDA?

Yes, on Linux x86-64 and arm64. Every build includes it and needs only the NVIDIA driver: no CUDA toolkit, headers or C++ compiler, neither to build nor to run. Nuvec opens the driver when you first use the GPU.

| Requirement | Minimum |
|---|---|
| NVIDIA driver | 535 |
| GPU | Compute capability 8.0 (Ampere) with concurrent managed access |

Every basic operation, its gradient and every [language model family](@/docs/llm.md) runs on CUDA. A ready GPU is the default device. Hide it with `CUDA_VISIBLE_DEVICES=""`, or choose the CPU for a block of code with a [stream](#which-backend-is-selected).

As beside Metal, the CPU runs what has no GPU kernel:

- float64 and complex64
- `linalg` decompositions and solvers
- Fourier transforms, except spectrograms with windows of up to 1,024 samples
- distributed collectives
- arrays of more than 8 dimensions or 2³¹ elements

Custom Metal kernels need Metal. Operations on either device take arrays of both, so a CPU result feeds the next GPU operation as it is; the GPU copies a host array once.

```rust,no_run
use nuvec::{Array, Device, Result, with_stream};

fn main() -> Result<()> {
    with_stream(Device::cuda(0)?, || -> Result<()> {
        let w = Array::from_slice(&[2_f32, 1.], [2, 1]).check()?;
        let bias = Array::from([1_f32]).check()?;

        for v in [1_f32, 4.] {
            let x = Array::from_slice(&[v, 2., 3., v], [2, 2]);
            let rows = (x.matmul(&w) + &bias).sum(1);
            assert_eq!(rows.to_vec::<f32>()?, [2. * v + 3., v + 7.]);
        }
        Ok(())
    })
}
```

### Which NVIDIA GPU is device zero?

Nuvec selects the first visible CUDA device. To use the same physical GPU across processes, copy its full `GPU-…` identifier from `nvidia-smi -L` and set `CUDA_VISIBLE_DEVICES` to that identifier before starting each process. The selected GPU becomes device zero. [NVIDIA documents how visibility changes device order](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/environment-variables.html).

### How do I verify CUDA execution?

From a Linux checkout, run the workload test. It needs no model download.

```sh
NUVEC_REQUIRE_CUDA=1 cargo test --locked -p nuvec --test device_report -- --nocapture
```

Look for `cuda:0 verified`. The test checks a dense projection, an affine four-bit product, causal attention and the gradient of a sum of squares. It also checks invalid inputs. Setting `NUVEC_REQUIRE_CUDA=1` makes a missing device fail the test.

### Why is CUDA unavailable?

Inspect `nuvec::DeviceReport::cuda().status` before selecting a stream.

| Status | What to check |
|---|---|
| `NotBuilt` | Use Linux and keep the default `cuda` feature. |
| `NoDevice` | Install the NVIDIA driver. In a container, expose the GPU. Check `CUDA_VISIBLE_DEVICES`. An empty value hides all GPUs. Restart the process after changing visibility. |
| `DriverError` | Check the NVIDIA driver and its libraries inside the runtime environment. Call `nuvec::memory::cuda_device_info()` for the error. |
| `Unsupported` | Check the driver release, the compute capability and managed memory support. |

If a CUDA evaluation fails, discard its outputs. To retry on CPU, rebuild the graph from host inputs inside `with_stream(Device::cpu(), || ...)`. Changing the stream leaves existing arrays on their original device.

### Can I run a quantized decoder on CUDA?

Yes: every [model family](@/docs/llm.md) runs, from Rust ([example](@/docs/llm.md#run-a-model-on-cuda)) and [Python](@/docs/python.md#inspect-and-run-a-local-model), and [`Batcher`](@/docs/llm.md#serving-many-requests) serves many requests at once. Weights stay packed, activations and the key/value cache keep the checkpoint's half precision, and sums accumulate in float32. The same prompt can produce different text on CPU, Metal and CUDA because their arithmetic differs.

`nuvec::memory::cuda_device_info()?` reports the name, UUID, compute capability, and total and free device bytes for ordinal zero without changing selection. It can initialize the runtime. `driver_release` is the installed NVIDIA release, or `None` if unavailable. The integer `driver_version` is the CUDA API level, for example 13020 for CUDA 13.2. `nv.device_info()` has the same facts in Python.

Fast attention kernels cover heads of 64, 128 and 256 features in float32, float16 and bfloat16: unmasked, or causal with at least as many keys as queries, a sliding window and attention sinks included. They stream the softmax, so no score matrix is stored, and read a [growing cache](@/docs/neural-networks.md#how-do-i-cache-attention-keys-and-values) in place. Mask arrays and other widths run as matrix products and a softmax, which store the scores.

### What packed weights can I project?

All of MLX's formats. Kernels read transposed weights packed: affine codes of 1 to 6 or 8 bits, MXFP4 and MXFP8, also where each row picks its matrix, as in a mixture of experts. NVFP4 and weights that are not transposed are restored to full size first, which needs memory for them.

```rust
use nuvec::{Array, Quantized, Result};

fn project() -> Result<()> {
    let weights = Quantized::affine(
        Array::from_slice(&[0x7654_3210u32; 8], [1, 8]).check()?,
        Array::from_slice(&[0.5f32], [1, 1]).check()?,
        Array::from_slice(&[-1.0f32], [1, 1]).check()?,
        64, 4,
    );
    assert_eq!(weights.nbytes()?, 40); // 32 code bytes and two float32 parameters
    let x = Array::from_slice(&[1.0f32; 64], [1, 64]).check()?;
    let y = x.quantized_matmul(&weights, true);
    nuvec::schedule(std::slice::from_ref(&y)).validate()?;
    assert_eq!(y.to_vec::<f32>()?, [48.0]);
    Ok(())
}
```

Run `project()` on CPU for a reference. Use `nuvec::with_stream(nuvec::Device::from_backend("cuda")?, project)?` for the GPU. Sums stay in float32 and are rounded once to the output dtype.

From nine rows, packed products and attention at widths 64 and 128 use the tensor cores. Up to eight rows use kernels whose bits do not depend on the number of rows. See [precision](#which-precision-does-cuda-use) and [Python packing and reuse](@/docs/python.md#reuse-packed-weights).

### Does nuvec fuse kernels on CUDA?

Yes, with and without `compile`. When an array is evaluated, chains of element-wise operations that no other handle refers to run as one kernel, from the third time the same chain comes up. `compile` fuses at the first call and also saves the tracing. Each step rounds to its dtype, so a result has the bits of the separate operations.

Repeated work also costs less to start. When the same sequence of kernels comes up again, as in every decoding step, Nuvec replays it as a CUDA graph with the new arguments, and kernels that do not need each other's results overlap. This needs no call and no fixed shapes: a new sequence runs kernel by kernel.

### How much CUDA memory is my graph using?

The [memory functions](#memory-limits) report and limit it, as on Metal. In a CUDA scope, `nuvec::memory::cuda_stats()` in Rust and `nv.cuda_stats()` in Python also count kernel launches. Both return `None` outside that scope. Reading counters leaves pending work untouched.

To check for retained allocations, warm up the graph, record `active_bytes`, then repeat the request and drop its inputs and outputs. Read the counters after all callers finish. Cached blocks can remain available for reuse even when active bytes return to baseline. Launch counts include work from other threads on the same device.

```python
import nuvec as nv

with nv.stream(nv.gpu):
    x = nv.array([2.0, 3.0])
    before = nv.cuda_stats()
    y = x + x
    nv.eval(y)
    after = nv.cuda_stats()
    assert before is not None and after is not None
    print(after.active_bytes, after.kernel_launches - before.kernel_launches)
```

| Field | What it counts |
|---|---|
| `active_bytes` | Rounded sizes of live managed allocations |
| `peak_bytes` | Highest active byte count since allocator creation or reset |
| `cached_bytes` | Free blocks retained for reuse |
| `system_allocations` | Driver allocations on cache misses |
| `kernel_launches` | Nuvec kernel launches including packing kernels, excluding driver memory transfers |

Counters are shared across threads and can change between reads. Use a fresh process for each peak comparison. CUDA managed pages can migrate, so these numbers cannot tell you how many bytes reside in physical GPU memory. [Compare patch batching](@/docs/benchmarks.md#chronos-2-input-embedding).

### How do I avoid repeated CUDA transfers?

Create weights and bias once in the CUDA scope. Use `.check()?` to catch upload failures before accepting requests. Each `Array::from_slice` finishes its upload before returning, so you can reuse the host slice immediately. Keep intermediate results on the GPU and call `to_vec` when you need the values on the host.

For contiguous CUDA f32 results, [`copy_to_slice`](@/docs/arrays.md#how-do-i-reuse-an-output-buffer) writes directly into your Rust slice. It waits for the transfer to finish. Rust’s `to_vec::<f32>()` and Python’s `.numpy()` return independent host buffers. Contiguous slices copy only the selected range. Strided views gather values in logical order. Export once and reuse the snapshot when several CPU operations need the same data.

To measure your transfer costs, build the projection example from the repository root.

```sh
cargo build --release --locked -p nuvec-core --features cuda --example cuda_projection
target/release/examples/cuda_projection large cuda streaming
```

| Mode | Uploaded per call | Result |
|---|---|---|
| `streaming` | Fresh input | Host |
| `inclusive` | Fresh input, weights and bias | Host |
| `resident` | Nothing | GPU |

Use `small cpu streaming` for a CPU smoke test. The example reports milliseconds and peak live GPU bytes. The two host modes check every response against an independent f64 calculation outside the timer.

### Why do some CUDA requests take longer?

After building the example, use the diagnostic to compare input placement, graph execution and host readback. It runs eight fresh processes and alternates the order of the two host modes.

```sh
python3 scripts/cuda_projection.py --diagnose cuda > phases.jsonl
```

The terminal shows the minimum, median and maximum of four warm process medians per mode. A twofold spread flags variation for inspection. Check the individual samples in `phases.jsonl` before attributing a slowdown. Placement includes allocation and upload. Execution includes graph construction and the wait for completion. Readback includes host access and copying. The extra timing calls make these diagnostics separate from ordinary benchmark results.

For a CPU check on macOS or Linux, use `--diagnose cpu`.

### Which precision does CUDA use?

**Float16 and bfloat16** products of any shape run on the tensor cores, sum in float32 and round once to the input dtype. An element does not depend on the other rows and columns. Both matrices need the same dtype. Contiguous matrices starting at offset zero avoid packing. Nuvec packs other supported views on the GPU.

**Float32** keeps its precision by default. Matrix products of any shape multiply full factors and fuse each sum in depth order, so an element has the same bits in every batch. Packed products and attention on the tensor cores split each float32 factor in two, which keeps at least 21 of its 24 significant bits.

**TF32** keeps 11 significant bits per factor, about three decimal digits, and is faster. One switch turns it on for float32 matrix products of nine or more rows, packed products and attention:

```python
import nuvec as nv

nv.set_tf32(True)  # returns the previous setting
```

In Rust, call `nuvec::set_tf32(true)`. The switch covers the whole process and takes effect when an array is evaluated. Row-exact evaluation ignores it. MLX uses TF32 unless `MLX_ENABLE_TF32=0`.

Up to four rows have a kernel of their own on A40 and L4. Pass the rows you have: padding to 32 skips it.

CUDA reuses compiled functions on the same device. Changing batch size can reuse a pointwise kernel when the operation, dtype and indexing mode match. Warm up each workload before measuring steady-state latency.

For `x.maximum(0.0)` in Rust or `nv.maximum(x, 0)` in Python, CUDA can skip uploading the float32 zero when the allocator returns a block that still contains it. The block follows the normal cache and memory limits. Negative zero keeps its sign when uploaded.

The [Chronos-2 input embedding](@/docs/benchmarks.md#chronos-2-input-embedding) multiplies 208 rows. It needs no padding or temporary matrix. The [first encoder block](@/docs/benchmarks.md#how-do-i-check-group-isolation) also exercises 53-token time attention and two-token group attention. For all 12 blocks, run the [wheel comparison](@/docs/forecasting.md#how-do-i-check-a-python-wheel).

### Should I batch CUDA requests?

If several inputs are ready and share weights, pass them as rows of one matrix. For example, four inputs of width 512 give `x` shape `[4, 512]`. With `w` shaped `[512, 1024]` and `bias` shaped `[1024]`, `nv.relu(x @ w + bias)` returns one row per input. Read the result once. If latency matters and only one row is ready, send it immediately.

To compare both strategies on your GPU, run this from a checkout with the Python package installed.

```sh
python python/benchmarks/cuda_requests.py
```

Each JSON line reports completed requests, median and p95 request latency in microseconds, and rows per second. Four callers share resident weights and each submits a new request after its previous result arrives. Ready batches of two to four rows use one caller. Timings include host readback and exclude input preparation, warmup and time spent waiting for a batch to fill.

### How do I measure CUDA request latency under load?

From a checkout with the Python package installed, replay 1,000 simulated arrivals at a target rate of 8,000 requests per second with a 500 µs budget.

```sh
python python/benchmarks/cuda_requests.py --rate 8000 --deadline-us 500
```

The same seeded Poisson schedule runs four times with batch caps of 1, 4, 4 and 1. One caller takes only rows already waiting. It never waits to fill a batch. By default, inputs and weights are already on the GPU.

To include input normalization and upload, use `--input-mode host`. This example sends two rows together and another 2 ms later.

```sh
printf '0\n0\n2000\n' > gaps.txt
python python/benchmarks/cuda_requests.py --intervals-us gaps.txt --input-mode host
```

Supply either a rate or a local file with one nonnegative integer gap in microseconds per line. Start with zero. The file can contain up to 4,096 gaps, 64 KiB and 10 seconds of arrivals. Only the timing comes from the file. The benchmark generates synthetic inputs and keeps weights on the GPU.

| JSON field | Meaning |
|---|---|
| `p95_us` | 95th percentile from each scheduled arrival through host readback |
| `wait_p95_us` | Time before dispatch, including backlog and host wakeup delay |
| `preparation_p95_us` | Host normalization time per batch, zero for resident inputs |
| `service_p95_us` | Remaining batch time including any input upload and synchronous readback |
| `wake_p95_us` | Delay after an idle sleep, or `null` if the caller never slept |
| `misses` | Requests that exceeded the budget, including late arrivals in a batch |

Compare misses and total p95 in both orders. Percentiles do not add. This local replay excludes networking. Repeat with your own traffic before setting a service limit.

### How do I compare CUDA float32 performance?

For request latency, include input upload and reading the output back to the host. For resident compute, place the inputs first and stop the timer after evaluation completes. Report the first call separately from the warm median and p95. Compare peak allocations within the same runtime because allocators account for memory differently.

Run each implementation in a fresh process on the same GPU. From a source checkout with Rust and uv installed, compare square matrix products with TF32 disabled.

```sh
cargo run --release --locked -p nuvec-gpu --features cuda --example cuda_bench -- gemm f32
MLX_ENABLE_TF32=0 uv run scripts/bench_cuda.py --gemm float32
```

Match matrix sizes and repeat in reverse order. Both runs keep full factors. For TF32, pass `tf32` and set `MLX_ENABLE_TF32=1`; for half precision, pass `bf16` and `bfloat16`.

To verify the checkout on hardware, run

```sh
NUVEC_REQUIRE_GPU=1 cargo test --release --locked -p nuvec-core --features cuda --test cuda_arrays -- --test-threads=1
```

### How do I benchmark CUDA attention?

From a Linux source checkout, run these commands on the same GPU. No model files are needed.

```sh
cargo run --release --locked -p nuvec-gpu --features cuda --example cuda_bench -- attention
MLX_ENABLE_TF32=0 uv run scripts/bench_cuda.py --attention
MLX_ENABLE_TF32=0 uv run scripts/bench_cuda.py --attention sdpa-first
cargo run --release --locked -p nuvec-gpu --features cuda --example cuda_bench -- attention
```

All runs use the same unmasked float32 inputs with one batch, 20 heads, 1,500 positions and 64 features per head. Each JSON row reports mean milliseconds over 20 calls after three warmups. Timing includes completion and contiguous output in batch, position, head, feature order. It excludes input creation and model execution.

MLX checks its fast attention API against separate matrix products and softmax before timing them. The second pair reverses both process order and the two MLX measurements. Compare the same route across runs to spot drift. For an independent float64 reference and partial-row checks, run

```sh
NUVEC_REQUIRE_GPU=1 cargo test --release --locked -p nuvec-gpu --features cuda --test cuda_spike attention_row_tails -- --exact
```

## Can I check a graph before submitting it?

Use `let pending = nuvec::schedule(&outputs);` followed by `pending.validate()?;`, which reports errors recorded while the graph was built, such as mismatched shapes. Then call `pending.eval()?;` or `pending.async_eval()?;`. [Python example](@/docs/python.md#how-can-i-check-a-graph-without-running-it)

## How does work reach the Metal GPU?

Nuvec groups Metal operations into command buffers so the CPU can prepare new work while the GPU runs.

- **Growing command buffers.** An evaluation that starts with the GPU idle commits after 8 dispatches, so the GPU starts quickly, then doubles the batch while the GPU is busy (up to 256). A command buffer that makes new buffers commits after 50 dispatches, as MLX's 50 ops, so later work reuses its intermediates.
- **Minimal barriers.** Dispatches that don't depend on each other run concurrently within a command buffer; a memory barrier is inserted only when a dispatch reads what an earlier one wrote.
- **Ordering by fences.** Command buffers are ordered through per-buffer fences, so independent work from different evaluations can overlap on the GPU.
- **Errors.** If a command buffer fails, its outputs, later chunks of that evaluation and dependent reads report the failure. Reading a failed array again returns the same error. On a healthy device, retry with a fresh graph built from unaffected inputs.

Kernels are compiled ahead of time into `nuvec.metallib` when Apple's Metal toolchain is installed. Otherwise their sources are embedded and compiled, with the same options, when the GPU is first used: about 20 seconds once, then cached by macOS (`NUVEC_METALLIB=off` selects this mode; `NUVEC_REQUIRE_METALLIB=1` makes it a build error).

Metal shader validation can increase threadgroup memory requirements. Nuvec checks the compiled size before selecting an attention kernel. [See the measured memory and timing differences](../../experiments/attention-forward-resources-m4-pro.json).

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

M5-class GPUs have a Neural Accelerator in every GPU core, reached through Metal 4's TensorOps (`matmul2d` from Metal Performance Primitives). nuvec ships kernels for them in a second kernel library for macOS 26.2 and later; the baseline still runs on macOS 15. They cover dense GEMM (64 × 64 tiles, thin tiles of 16 or 32 rows or columns, and split K), affine 2/4/8-bit quantized products, and the sorted mixture-of-experts gather. Float32 products take them only with [`set_tf32`](#which-precision-does-cuda-use), since they multiply float32 at reduced precision.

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
