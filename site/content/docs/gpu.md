+++
title = "GPU, memory and profiling"
description = "Check CUDA support on Linux, run mixed-precision matrix products, manage Apple Metal memory and profile GPU workloads in Nuvec."
weight = 50
[extra]
group = "GPU"
+++

## Which package should I install?

- **Rust** · Start with [nuvec](@/docs/getting-started.md). Use Metal on Apple Silicon or build with the [CUDA feature](#does-nuvec-support-cuda) on supported Linux hosts.
- **Python** · The [standard wheel](@/docs/python.md#how-do-i-check-an-installed-wheel) runs on CPU and includes Metal on macOS. An NVIDIA driver alone cannot enable CUDA. Use a [CUDA build](@/docs/python.md#how-do-i-run-python-on-cuda) or run `python -m nuvec --check cpu`.
- **JavaScript** · [npm install nuvec](@/docs/javascript.md) includes Wasm CPU and browser WebGPU. Native Node Metal and CUDA require a separate add-on. For gradients choose CPU explicitly.

## Do I need a Metal feature in Cargo?

No. On macOS, `cargo add nuvec` includes Metal automatically. The same applies to `nuvec-nn` and `nuvec-lm`. In a development checkout all three crates expose `accelerate` for CPU math routines. The `cuda` feature enables the NVIDIA backend on Linux.

To run on CPU on a Mac, select `Device::cpu()` with `with_stream`. You can keep Metal available for other requests.

To omit Metal from a **source build**, disable defaults on every Nuvec dependency. In a workspace checkout, try the same example both ways.

```sh
cargo run -p nuvec-nn --example digits --no-default-features -- cpu
cargo run -p nuvec-nn --example digits --no-default-features --features metal -- metal
```

For `nuvec-lm`, enable `chat` explicitly if you still need chat templates. If another dependency enables Metal, `cargo tree -e features -i nuvec-core` shows which one. Published 0.25.0 builds Metal on macOS even with defaults disabled.

## Which operations ran on each device?

Read each pair from left to right. The first value is the result for a valid input. The second shows what happened when one input changed. Only the **plan** row predicts eligibility without hardware. **Unknown** means the planner gave no answer.

| Route | Dense | Four-bit | Causal attention | First gradient |
|---|---|---|---|---|
| Rust CPU | 64 / Shape | 64 / Scales | Ones / Ones | [2, 4, 6] / Scalar |
| Rust Metal | 64 / Shape | 64 / Scales | Ones / Ones | [2, 4, 6] / Scalar |
| npm Wasm CPU | 64 / Shape | 64 / Scales | Ones / Ones | [2, 4, 6] / Scalar |
| npm WebGPU | 64 / Shape | 64 / Scales | Ones / Ones | Use CPU / Scalar |
| Rust CUDA plan only | Eligible / Unknown | Eligible / Unknown | Tiled / Width | Unknown / Unknown |
| Rust CUDA A40 · 595.112.13 | 64 / Shape | 64 / Scales | Ones / Width | [2, 4, 6] / Scalar |
| Rust CUDA L4 · 595.112.07 | 64 / Shape | 64 / Scales | Ones / Width | [2, 4, 6] / Scalar |

These checks use contiguous float32 inputs. A number or **Ones** describes every output element. For each refusal, correct the input or choose another device explicitly.

- **Dense** · Multiply all-ones matrices [2, 64] and [64, 8] with zero bias. **Shape** rejects seven bias values. Supply eight.
- **Four-bit** · Project [1, 64] through eight affine U4 rows of ones with group size 64. **Scales** rejects seven scales. Supply one per row.
- **Causal attention** · Zero queries and keys with unit values, all [1, 1, 2, 64]. The boundary uses width 63. **Width** means CUDA rejected it. Keep the model dimensions and select CPU for this case.
- **First gradient** · Differentiate the sum of squares at [1, 2, 3]. **Scalar** means the loss was a vector without a seed. Sum it first. For **Use CPU**, evaluate the gradient with `await gradient.eval({ device: "cpu" })`.

[Run the Rust checks](https://github.com/hupe1980/nuvec/blob/v0.25.0/crates/nuvec/tests/device_report.rs) with `cargo test -p nuvec --test device_report`. On CUDA add `--features cuda` and set `NUVEC_REQUIRE_CUDA=1`. The two NVIDIA rows identify the drivers used for these inputs only. The [browser checks](@/docs/javascript.md) used Chrome 159 on Apple Silicon. Other shapes, derivatives and drivers need their own checks.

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

`selected` follows the current thread’s stream. `compiled()` includes low-level kernels. `array_support()` means the build can dispatch arrays. Use `is_ready()` to check availability now. For a single backend, call `DeviceReport::cpu()`, `DeviceReport::metal()` or `DeviceReport::cuda()`. Only the last of these probes CUDA.

`default_stream().device.backend()` returns the same name as the selected report. Inside `with_stream`, use this to check placement. `default_device()` reports the initial device. [Python device selection](@/docs/python.md#how-do-i-select-a-device) uses the same identifiers.

`Device::from_backend("cpu")?`, `Device::from_backend("metal")?` and `Device::from_backend("cuda")?` resolve the requested device without changing the thread's stream. Use `nuvec::with_stream(device, || ...)` to run a scoped computation. Unknown or unavailable names return an error.

## Which models can I run?

| Workload | Metal | CUDA | Browser WebGPU |
|---|---|---|---|
| Two-layer [four-bit digit classifier](@/docs/javascript.md#run-a-four-bit-digit-classifier) | [Rust](@/docs/neural-networks.md#load-packed-layers-by-name) and Python | Rust and Python on A40 and L4 | JavaScript |
| [YOLOv8n detection and pose](https://github.com/hupe1980/nuvec/tree/main/examples/yolo) | Rust example | Unsupported | Unsupported |
| [Qwen3-0.6B-4bit text generation](@/docs/python.md#inspect-and-run-a-local-model) | Rust and Python | [Greedy decoding](#can-i-run-a-quantized-decoder-on-cuda) on A40 and L4 | [Streaming greedy completions, including the Base variant](@/docs/javascript.md#run-qwen3-in-a-browser) |

Check the exact checkpoint with `python -m nuvec --check cuda --model /path/to/checkpoint`. In a browser, choose WebGPU or Wasm explicitly.

## Does nuvec support CUDA?

Yes. Rust supports float32 projections on NVIDIA A40 and L4 with driver 595.112.07 on Linux x86-64. Build with CUDA 13.2. Check GPU availability with `DeviceReport::cuda()`, then run the projection below to verify kernel execution and readback. A ready device can still reject an unsupported operation or dtype.

Linux uses the CPU by default. Rust and [Python](@/docs/python.md#how-do-i-run-python-on-cuda) source builds with the `cuda` feature can run f32 projections on NVIDIA GPU 0. Private Python [`+cu13` wheels](@/docs/python.md#how-do-i-switch-between-cpu-and-cuda-wheels) target x86_64 Linux with glibc 2.28+. Standard Linux wheels use the CPU.

To build, use CUDA Toolkit 13.2+ (13.3+ for Hopper), libclang and a compatible driver. The GPU must support compute capability 8.0 or later and concurrent managed access. Once installed, default float32 projections require only the NVIDIA driver for PTX compilation. Keep the CUDA toolkit on `PATH` for float16, bfloat16, TF32 or explicit tile overrides. Enable `features = ["cuda"]` on your `nuvec` dependency.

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

For [rotary positions](@/docs/python.md#how-do-i-apply-rotary-positions), CUDA rotates full float32 heads in either split or adjacent pairs. Rust callers pass a scalar i32 offset to `nuvec::fast::rope`. Partial widths and custom frequency tensors require another backend.

For ReLU, use `x.maximum(0.0)` in Rust or [`nv.relu(x)`](@/docs/python.md#how-do-i-apply-relu) in Python. For SiLU, use `x.multiply(x.sigmoid())` in Rust or `nv.silu(x)` in Python. [SwiGLU](@/docs/python.md#how-do-i-use-swiglu) adds a second projection as a multiplicative input. CUDA runs these as separate elementwise operations. Development builds support float32 `x.divide(y)` and `x.erf()` on CUDA. Together they let `nuvec_nn::gelu(&x)` use its standard error-function formula.

CUDA can join f32 views with `nv.concatenate` and apply [RMS normalization](@/docs/python.md#how-do-i-normalize-token-embeddings) before a projection. Joining copies each nonempty input directly into its part of the output. Normalization may need a contiguous temporary for strided inputs.

For [bidirectional attention](@/docs/python.md#how-do-i-run-bidirectional-attention), use `fast::scaled_dot_product_attention` with default options or `nv.scaled_dot_product_attention`. CUDA updates softmax as keys arrive without storing a global score matrix. For unmasked float32 self-attention on an A40 with shape `[1, 20, 1500, 64]`, each warp handles four queries. Other shapes use one query per warp. Strided inputs may require contiguous copies. CUDA supports float32 forward attention without attention sinks.

### Which NVIDIA GPU is device zero?

Nuvec selects the first visible CUDA device. To use the same physical GPU across processes, copy its full `GPU-…` identifier from `nvidia-smi -L` and set `CUDA_VISIBLE_DEVICES` to that identifier before starting each process. The selected GPU becomes device zero. [NVIDIA documents how visibility changes device order](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/environment-variables.html).

### How do I get class probabilities on CUDA?

In a development checkout, use `scores.softmax(-1)` in Rust or `nv.softmax(scores, axis=-1)` in Python. Pass a contiguous float32 matrix with at least one row and 1–1,024 columns. Compute the probabilities on the same device as the scores and copy only the final result to the host. For a class index alone, compare scores directly.

Ordinary CUDA evaluation accepts this operation. The strict projection profile rejects it. For wider rows, choose CPU or Metal before building the graph.

### How do I verify CUDA execution?

From a Linux checkout with CUDA installed, run the workload test. It needs no model download.

```sh
NUVEC_REQUIRE_CUDA=1 cargo test --locked -p nuvec --features cuda --test device_report -- --nocapture
```

Look for `cuda:0 verified`. The test checks a dense projection, an affine four-bit product, causal attention and the gradient of a sum of squares. It also checks invalid inputs. Setting `NUVEC_REQUIRE_CUDA=1` makes a missing device fail the test. For a specific model, check its actual shapes and operations separately.

### Why is CUDA unavailable?

Inspect `nuvec::DeviceReport::cuda().status` before selecting a stream.

| Status | What to check |
|---|---|
| `NotBuilt` | Use Linux and enable the Rust `cuda` feature. |
| `NoDevice` | Check GPU access and `CUDA_VISIBLE_DEVICES`. An empty value hides all GPUs. Restart the process after changing visibility. |
| `DriverError` | Check the NVIDIA driver and its libraries inside the runtime environment. Call `nuvec::memory::cuda_device_info()` for the error. |
| `Unsupported` | Check the GPU's compute capability and managed memory support. |

If a CUDA evaluation fails, discard its outputs. To retry on CPU, rebuild the graph from host inputs inside `with_stream(Device::cpu(), || ...)`. Changing the stream leaves existing arrays on their original device.

### Can I run a quantized decoder on CUDA?

Yes. Rust and Python CUDA builds run greedy generation with [Qwen3-0.6B-4bit](https://huggingface.co/mlx-community/Qwen3-0.6B-4bit/tree/73e3e38d981303bc594367cd910ea6eb48349da8) on A40 and L4. Use a local snapshot with affine four-bit weights and groups of 64. The codes stay packed. Scales, group offsets and normalization weights widen to float32 for attention and the key/value cache. The same prompt can produce different text on CPU, Metal and CUDA because their arithmetic differs.

[Run the Rust example](@/docs/llm.md#run-qwen3-on-cuda) or [check the Python build](@/docs/python.md#inspect-and-run-a-local-model). This path covers single requests with a dense cache and greedy token selection. Use CPU or Metal for sampling and quantized caches.

`nuvec::memory::cuda_device_info()?` reports the name, compute capability and total device bytes for ordinal zero without changing selection. It can initialize the runtime. In development builds, `driver_release` is the installed NVIDIA release from NVML, or `None` if unavailable. The integer `driver_version` is the CUDA API level, for example 13020 for CUDA 13.2. Total bytes are a hardware limit. Check free memory and reserve space for weights, temporary buffers and growing request state separately.

CUDA supports grouped f32 attention at widths 64, 128 and 256. Query heads must be a positive multiple of key heads. A causal query sees its prefix through the corresponding key, aligned at the end of the sequence. CUDA requires at least as many keys as queries.

For [incremental attention](@/docs/neural-networks.md#how-do-i-cache-attention-keys-and-values), CUDA reads the active prefix directly when keys and values start at offset zero and have matching contiguous head storage with the same capacity. Other layouts can require a packing copy.

For a single query token with 64 features per head, CUDA splits the active keys across thread groups once the prefix reaches 32 tokens. This path handles up to 64 query heads across the batch and combines partial results in one kernel. The threshold uses the number of live tokens, so reserving a larger cache won’t trigger it early.

Rust supports float32 `slice_update` with a unit step and at most one partially selected axis. A write to `(.., .., start..end, ..)` can update a key or value cache. Retaining an earlier snapshot can require another full allocation. Drop unused views before the next write. Stepped or multi-axis subregions fail graph validation.

### What packed weights can I project?

Use a contiguous input of shape `[..., K]`, packed uint32 weights `[N, K/8]` and floating scales and biases `[N, K/64]`. K must be a positive multiple of 64. Use transposed affine weights with four-bit codes in low-to-high order. The output shape is `[..., N]`.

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

Run `project()` on CPU for a reference. Use `nuvec::with_stream(nuvec::Device::from_backend("cuda")?, project)?` with the CUDA feature enabled. Rust supports float32 and bfloat16 floating inputs. Mixed formats follow promotion rules. The kernel unpacks one word per lane, accumulates in float32 and rounds the output when required. See [Python packing and reuse](@/docs/python.md#how-do-i-reuse-packed-weights).

### How much CUDA memory is my graph using?

In a CUDA scope, use `nuvec::memory::cuda_stats()` in Rust or `nv.cuda_stats()` in Python. Both return `None` outside that scope. Reading counters leaves pending work untouched.

To check for retained allocations, warm up the graph, record `active_bytes`, then repeat the request and drop its inputs and outputs. Read the counters after all callers finish. Cached blocks can remain available for reuse even when active bytes return to baseline. Launch counts include work from other threads on the same device.

```python
import nuvec as nv

with nv.device("cuda"):
    x = nv.array([2.0, 3.0])
    before = nv.cuda_stats()
    y = (x + x).eval()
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

This path supports 2D matrix products, addition, multiplication, elementwise maximum, natural exponential, sigmoid, views and 2D row sums. Mixed devices and unsupported operations return errors. Use CPU or Metal for transforms. The [Qwen3 decoder](#can-i-run-a-quantized-decoder-on-cuda) uses additional operations outside the strict projection profile. The [fixed Chronos-2 forecast](@/docs/forecasting.md#how-do-i-check-a-python-wheel) also runs on a private CUDA wheel.

### Why do some CUDA requests take longer?

After building the example, use the diagnostic to compare input placement, graph execution and host readback. It runs eight fresh processes and alternates the order of the two host modes.

```sh
python3 scripts/cuda_projection.py --diagnose cuda > phases.jsonl
```

The terminal shows the minimum, median and maximum of four warm process medians per mode. A twofold spread flags variation for inspection. Check the individual samples in `phases.jsonl` before attributing a slowdown. Placement includes allocation and upload. Execution includes graph construction and the wait for completion. Readback includes host access and copying. The extra timing calls make these diagnostics separate from ordinary benchmark results.

For a CPU check on macOS or Linux, build the release example without `--features cuda` and use `--diagnose cpu`.

### Which precision does CUDA use?

For **float16 or bfloat16**, use two matrices with the same dtype and a nonzero inner dimension. The cuTile kernel accumulates in float32 and rounds the result to the input dtype. Leave `tileiras` on `PATH` at runtime. The first call can compile a kernel. Contiguous matrices starting at offset zero avoid packing. Nuvec packs other supported views on the GPU.

On Python, [reuse a matching NumPy destination](@/docs/python.md#how-do-i-reuse-a-numpy-output-buffer) for repeated host transfers. Use ordinary evaluation for these products. The strict profile covers float32. Convert the contiguous result to float32 before bias addition or activation. See the [Python example](@/docs/python.md#how-do-i-run-a-cuda-matrix-product).

**Float32** matrix products use full precision by default. Pass the original dimensions to `[M, K] @ [K, N]`. Nuvec chooses a kernel automatically. Vectorized kernels require K divisible by 8 and each matrix smaller than 4 GiB. For partial 64-row tiles, the size check rounds M up to the next multiple of 64.

| Compute capability | Shape | Tile |
|---|---|---|
| 8.6 and 8.9 | M from 1 through 4, N from 128 through 2048 and K from 256 through 2048, both multiples of 32 | 1 × 32 |
| 8.6 | M and N divisible by 64 | 64 × 64 |
| 8.6 | M, N and K each at least 1024, M divisible by 4, N divisible by 64, final row tile partial | 64 × 64 with guarded final rows |
| 8.6 and 8.9 | M from 32 through 256 divisible by 4 and not by 64, N at least 512 and divisible by 32, K at least 1024 | 32 × 32 with guarded final rows |
| Any supported GPU | Remaining supported shapes | 32 × 32 with general bounds checks |

For example, `[4, 512] @ [512, 1024]` uses one warp per group of 32 output columns in each row on A40 and L4. Each lane accumulates one output in increasing K order. Padding to 32 rows skips this path.

CUDA reuses compiled functions on the same device. Changing batch size can reuse a pointwise kernel when the operation, dtype and indexing mode match. Warm up each workload before measuring steady-state latency.

For `x.maximum(0.0)` in Rust or `nv.relu(x)` in Python, CUDA can skip uploading the float32 zero when the allocator returns a block that still contains it. The block follows the normal cache and memory limits. Negative zero keeps its sign when uploaded.

The [Chronos-2 input embedding](@/docs/benchmarks.md#chronos-2-input-embedding) uses the short projection kernel with 208 rows. It needs no padding or temporary matrix. The [first encoder block](@/docs/benchmarks.md#how-do-i-check-group-isolation) also exercises 53-token time attention and two-token group attention. For all 12 blocks, run the [wheel comparison](@/docs/forecasting.md#how-do-i-check-a-python-wheel).

Setting `NUVEC_CUDA_GEMM_TILES` to a tile size such as `64,64,32` forces cuTile. The optional TF32 modes use one product (`1`) or three products with split operands (`3`). They can change the result.

### Should I batch CUDA requests?

If several inputs are ready and share weights, pass them as rows of one matrix. For example, four inputs of width 512 give `x` shape `[4, 512]`. With `w` shaped `[512, 1024]` and `bias` shaped `[1024]`, `nv.relu(x @ w + bias)` returns one row per input. Read the result once. If latency matters and only one row is ready, send it immediately.

To compare both strategies on your GPU, run this from a checkout with the [CUDA wheel](@/docs/python.md#how-do-i-run-python-on-cuda) installed.

```sh
python python/benchmarks/cuda_requests.py
```

Each JSON line reports completed requests, median and p95 request latency in microseconds, and rows per second. Four callers share resident weights and each submits a new request after its previous result arrives. Ready batches of two to four rows use one caller. Timings include host readback and exclude input preparation, warmup and time spent waiting for a batch to fill.

### How do I measure CUDA request latency under load?

From a checkout with the CUDA wheel installed, replay 1,000 simulated arrivals at a target rate of 8,000 requests per second with a 500 µs budget.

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
unset NUVEC_CUDA_GEMM_TILES NVIDIA_TF32_OVERRIDE
NUVEC_CUDA_TF32=0 cargo run --release --locked -p nuvec-gpu --features cuda --example cuda_bench -- gemm f32
MLX_ENABLE_TF32=0 uv run scripts/bench_cuda.py --gemm float32
```

Match matrix sizes and repeat in reverse order. Set each flag to `1` for a separate TF32 comparison. [MLX caches its setting](https://github.com/ml-explore/mlx/blob/v0.33.0/mlx/utils.h). [NVIDIA’s global override](https://docs.nvidia.com/cuda/cublas/index.html#cublascomputetype-t) can disable TF32 in cuBLAS. These settings describe the requested policy. A GPU trace shows which instructions executed.

To verify the checkout on hardware, run

```sh
NUVEC_REQUIRE_GPU=1 cargo test --release --locked -p nuvec-core --features cuda --test cuda_arrays -- --test-threads=1
```

### How do I compare two CUDA builds with MLX?

Use a quiet Linux x86-64 A40 or L4 with driver 595.112.07 and CUDA 13.2. Check the installed driver with `nvidia-smi --query-gpu=name,driver_version --format=csv`. The CUDA version in the banner alone cannot identify the driver patch. In each trusted checkout, build the same example and save the executable. Use Python 3.11+ with NumPy and `mlx[cuda13]==0.33.0`.

```sh
cargo build --release --locked -p nuvec --features cuda --example cuda_qualify
# Save target/release/examples/cuda_qualify as ./before or ./after.
# Once both builds are ready, choose A40 or L4.
unset NUVEC_CUDA_TF32 NUVEC_CUDA_GEMM_TILES NVIDIA_TF32_OVERRIDE
python3 scripts/cuda_projection.py --compare A40 ./before ./after > comparison.json
```

All three engines run in each of six orders. Each computes a 257 × 129 by 129 × 65 projection with bias and a row sum. The JSON reports microseconds for the first call and the median and p95 of 30 calls after the first call and five more warmups. **Inclusive** covers placement through readback. **Resident** times completion with inputs on the device. Readback is part of inclusive time. Every result is checked outside the timer.

Review the saved samples on any machine with Python 3.11+. This step needs neither a GPU nor MLX.

```sh
python3 scripts/cuda_projection.py --review comparison.json
```

The table shows the candidate’s median and p95 latency in microseconds, each summarized across the six orders. The last two columns divide candidate time by the previous build and MLX, respectively. A ratio of `0.80` means 20% less time. Ratios are calculated within each order before taking the median.

Read the rows together. If inclusive time rises while resident time stays flat, check **readback** to see how long it took to return the result to the host. Inclusive time already includes this cost. The three rows come from different timing boundaries, so subtracting their medians cannot isolate upload time.

A median latency ratio above `1.03` against the previous build triggers a warning for inclusive or resident time. Readback is diagnostic. Inspect p95 separately for slow calls. Review recomputes the statistics from raw nanoseconds. It cannot authenticate the capture or verify the hardware. Peak allocation counters are engine-specific.

### Did changing the Rust compiler affect CUDA latency?

Compare three `cuda_qualify` executables on one quiet A40 or L4. Use the same toolkit, features and release settings for each build. Save the binaries outside the build directories.

| Executable | Source | Compiler |
|---|---|---|
| `before` | Previous release | Previous |
| `after` | Candidate | Proposed |
| `control` | Candidate | Previous |

```sh
unset NUVEC_CUDA_TF32 NUVEC_CUDA_GEMM_TILES NVIDIA_TF32_OVERRIDE
python3 scripts/cuda_projection.py --compare-builds A40 ./before ./after ./control > builds.json
python3 scripts/cuda_projection.py --review builds.json
```

**After / Before** measures the combined effect of changing the source and compiler. **After / Control** holds the source fixed. A ratio above one means the proposed build took longer. Only the comparison with the previous release triggers the 3% warning.

The command runs all six orders in each of six shuffled blocks, for 108 processes. This balances which build runs first and reduces sensitivity to host changes over time. It requires three distinct trusted binaries and runs without MLX. Record the source revision and compiler alongside each binary hash.

### How do I benchmark CUDA attention?

From a Linux source checkout, run these commands on the same GPU. No model files are needed.

```sh
unset NVIDIA_TF32_OVERRIDE
NUVEC_CUDA_TF32=0 cargo run --release --locked -p nuvec-gpu --features cuda --example cuda_bench -- attention
MLX_ENABLE_TF32=0 uv run scripts/bench_cuda.py --attention
MLX_ENABLE_TF32=0 uv run scripts/bench_cuda.py --attention sdpa-first
NUVEC_CUDA_TF32=0 cargo run --release --locked -p nuvec-gpu --features cuda --example cuda_bench -- attention
```

All runs use the same unmasked float32 inputs with one batch, 20 heads, 1,500 positions and 64 features per head. Each JSON row reports mean milliseconds over 20 calls after three warmups. Timing includes completion and contiguous output in batch, position, head, feature order. It excludes input creation and model execution.

MLX checks its fast attention API against separate matrix products and softmax before timing them. The second pair reverses both process order and the two MLX measurements. Compare the same route across runs to spot drift. For an independent float64 reference and partial-row checks, run

```sh
NUVEC_REQUIRE_GPU=1 cargo test --release --locked -p nuvec-gpu --features cuda --test cuda_spike attention_row_tails -- --exact
```

The memory and profiling controls below apply to Metal.

## Can I check a graph before submitting it?

Use `let pending = nuvec::schedule(&outputs);` followed by `pending.validate()?;`. The check borrows the schedule. You can then call `pending.eval()?;` or `pending.async_eval()?;`. Both paths enforce CUDA constraints even if you skip the optional check. CPU and Metal report recorded errors only. [Python example](@/docs/python.md#how-can-i-check-a-graph-without-running-it)

### Can I inspect CUDA operations on a CPU machine?

In a development build, call `cuda_profile()` before evaluating the graph. It reads metadata without probing the driver, moving data or launching kernels.

```rust
use nuvec::{Array, schedule};

let x = Array::from_slice(&[1_f32, 2., 3., 4.], [2, 2]);
let y = x.matmul(&x);
let pending = schedule(std::slice::from_ref(&y));
assert_eq!(pending.cuda_profile()?.status, "candidate");
let report = schedule(&[y.sin()]).cuda_profile()?;
assert_eq!(report.code, "unsupported_operation");
assert!(!y.is_evaluated());
# Ok::<(), nuvec::Error>(())
```

| Status | Meaning |
|---|---|
| `candidate` | Pending operations fit the default FP32 subset. Check the host before execution. |
| `experimental` | A variant such as half-precision matmul, packed projection or causal attention needs separate testing. |
| `unsupported` | Check `operation`, `code` and `remedy` for the first blocker. |

A rank-two FP32 matrix product with bias, sigmoid and a row sum is a candidate. Summing columns instead reports `unsupported_operation`. Unmasked, contiguous self-attention with matching heads and width 64 is a candidate. Causal attention is experimental.

Already computed arrays count as inputs. Existing graph errors propagate. CPU and CUDA can record different operations for the same expression, especially attention. Check the actual CUDA schedule before submitting it. Use `DeviceReport::cuda()` for runtime availability and the [projection example](#does-nuvec-support-cuda) to test execution and readback.

To check attention shapes on a CPU-only host, pass the query, key and value shapes directly to the CUDA planner. This avoids building a CPU graph. A successful plan leaves driver availability and free memory unchecked.

```rust
use nuvec::{DType, fast::{AttentionOptions, plan_cuda_attention}};

let shape = [1, 1, 2, 64];
let plan = plan_cuda_attention(&shape, &shape, &shape, DType::F32, &AttentionOptions::causal())?;
assert_eq!(plan.max_intermediate_bytes, 0);
# Ok::<(), nuvec::Error>(())
```

For causal attention, use a head width of 64, 128 or 256 and at least as many keys as queries.

## How do I require qualified CUDA execution?

Use `Scheduled::cuda_support()` to check the graph, device and driver. Call `Scheduled::eval_qualified_cuda()` to recheck at submission. A refusal leaves pending work untouched. Use `cuda_profile()` for an offline graph check.

The supported configuration uses CUDA device zero on stream zero, default float32 math and no tile overrides. Unset `NUVEC_CUDA_TF32` and `NUVEC_CUDA_GEMM_TILES` before starting the process. Ordinary `eval()` can run additional operations and configurations.

| Status | Action |
|---|---|
| `qualified` | Submit with `eval_qualified_cuda()`. |
| `outside_profile` | Check the reported operation, device, stream or math override. |
| `unavailable` | Check build features and GPU visibility. |
| `unknown` | Qualification evidence is missing. A ready device alone does not qualify a build. |

Use `code` for branching and `remedy` for display. Rebuild on another device only by explicit choice. The check never migrates arrays.

## How work reaches the GPU

Nuvec groups Metal operations into command buffers so the CPU can prepare new work while the GPU runs.

- **Growing command buffers.** An evaluation that starts with the GPU idle commits after 8 dispatches, so the GPU starts quickly, then doubles the batch while the GPU is busy (up to 256). A command buffer that makes new buffers commits after 50 dispatches, as MLX's 50 ops, so later work reuses its intermediates.
- **Minimal barriers.** Dispatches that don't depend on each other run concurrently within a command buffer; a memory barrier is inserted only when a dispatch reads what an earlier one wrote.
- **Ordering by fences.** Command buffers are ordered through per-buffer fences, so independent work from different evaluations can overlap on the GPU.
- **Errors.** If a command buffer fails, its outputs, later chunks of that evaluation and dependent reads report the failure. Reading a failed array again returns the same error. On a healthy device, retry with a fresh graph built from unaffected inputs.

Kernels are compiled ahead of time into `nuvec.metallib` when Apple's Metal toolchain is installed. Otherwise their sources are embedded and compiled, with the same options, when the GPU is first used: about 20 seconds once, then cached by macOS (`NUVEC_METALLIB=off` selects this mode; `NUVEC_REQUIRE_METALLIB=1` makes it a build error).

Metal shader validation can increase threadgroup memory requirements. Nuvec checks the compiled size before selecting an attention kernel. [See the measured memory and timing differences](/nuvec/experiments/attention-forward-resources-m4-pro.json).

To exercise the affected routes, run `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 NUVEC_REQUIRE_GPU=1 cargo test -p nuvec-core --test fast attention -- --test-threads=1`.

When comparing revisions, give each checkout its own Cargo target directory. The kernel build script tracks the checkout path as well as shader source changes. The decode confirmation isolates its temporary working build automatically.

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

The memory limit bounds `active + mapped` and refuses with an out-of-memory error (`Error::is_oom`), whereas MLX treats its limit as a guideline. `active_memory` and `peak_memory` include memory-mapped checkpoints, like MLX's figures, which count the weights MLX copies. `MemoryStats` also splits out the allocator's own buffers (`active`, `peak`). `reset_peak_memory` resets both peaks. Without a Metal device, every figure is zero and setting a limit has no effect, as in MLX's CPU build.

## Wired memory

`memory::set_wired_limit` keeps buffers resident while the GPU runs, through Metal **residency sets** attached to the command queue. As in MLX 0.32, the wired buffers are spread over sets of at most 5% of the GPU's working set each (64 MiB at least; `MLX_RESIDENCY_SET_MAX_PCT`), up to 32, so a set that loses residency under memory pressure brings back only its own buffers; `MLX_METAL_RESIDENCY_REFRESH_INTERVAL_MS` renews the sets' residency periodically. New buffers and memory-mapped checkpoints join the sets up to the limit; raising the limit wires waiting buffers, lowering it unwires them. Mapped checkpoints are not in `active` or `peak` (which count the allocator's buffers): `mapped`, `wired_mapped`, `active_with_mapped` and `peak_with_mapped` include them. It needs macOS 15 and a Metal 3 GPU (`memory::can_wire`), and the default is 0, as in MLX.

```rust,no_run
# fn main() -> Result<(), Box<dyn std::error::Error>> {
let info = nuvec::metal::device_info().expect("a Metal GPU");
nuvec::memory::set_wired_limit(info.recommended_working_set as usize)?;
# Ok(())
# }
```

`nuvec_lm::WiredLimit` does this for the duration of a generation, as mlx-lm does.

## Neural Accelerators (M5)

M5-class GPUs have a Neural Accelerator in every GPU core, reached through Metal 4's TensorOps (`matmul2d` from Metal Performance Primitives). nuvec ships kernels for them in a second kernel library for macOS 26.2 and later; the baseline still runs on macOS 15. They cover dense GEMM (64 × 64 tiles, thin tiles of 16 or 32 rows or columns, and split K), affine 2/4/8-bit quantized products, and the sorted mixture-of-experts gather.

Read `nuvec::metal::NAX_MODE` without initializing a device. The `NaxMode` variants describe precompiled kernels (`Precompiled`), embedded sources (`RuntimeSource`) or no library (`Absent`). Include a wildcard in matches for future modes. Use `nuvec::metal::nax().is_active()` for the runtime decision.

- `NUVEC_NAX=auto` (default), `on` or `off`; `nuvec::metal::nax()` reports whether they run and why not.
- Under `auto` they run on M5-class GPUs (MLX's rule: generation 17 or later, 18 for the `p` class) and nowhere else.
- `NUVEC_NAX=on` forces them on any GPU with TensorOps (every Apple GPU on macOS 26.2). On earlier GPUs they run on the ordinary GPU cores at about the speed of the SIMD kernels.
- `just nax-report` checks their correctness, benchmarks them against nuvec's SIMD kernels and MLX's NAX path, and writes a report. You can [share the report](https://github.com/hupe1980/nuvec/issues/new?template=nax-report.md).

## Profiling

Set `NUVEC_PROFILE=1` to record the GPU time of every kernel:

```sh
NUVEC_PROFILE=1 cargo run --release -p nuvec-lm --example bench -- \
    --model mlx-community/Qwen3-0.6B-4bit --text "Hello. " --repeats 160 --max-tokens 1
```

```text
GPU time, 961 prompt tokens: 823.0 ms
  498.16 ms  60.5%    382  nuvec_affine_qmm_t_bfloat16_gs64_b4_al1_batch0
  253.77 ms  30.8%     54  nuvec_steel_attention_bfloat16_…
   24.24 ms   2.9%    336  nuvec_copy_into_128_g3
```

In this mode every dispatch runs alone and is waited for, so each total is that kernel's own cost. The GPU idles between dispatches and its clocks drop, so absolute times are inflated: use the shares to find hotspots and the benchmarks to measure speed. `NUVEC_PROFILE=shapes` also splits totals by grid size; `nuvec::metal::profile::report()` returns the table to your program.

## Captures

`nuvec::metal::start_capture("run.gputrace")` and `stop_capture()` record the GPU work in between into a trace for Xcode, as MLX's `mx.metal.start_capture` does. Metal allows captures only with `MTL_CAPTURE_ENABLED=1` in the environment (or under Xcode); otherwise starting returns an error saying so. The file must end in `.gputrace` and not exist yet.
