+++
title = "Run on NVIDIA GPUs with CUDA"
description = "Run nuvec on NVIDIA GPUs: requirements, precision and TF32, packed weights, batching, memory counters and why CUDA is unavailable."
weight = 51
[extra]
group = "GPU"
+++

Nuvec runs on NVIDIA GPUs on Linux x86-64 and arm64. Every Linux build includes CUDA and needs only the NVIDIA driver: no CUDA toolkit, headers or C++ compiler, neither to build nor to run. Nuvec opens the driver when you first use the GPU.

| Requirement | Minimum |
|---|---|
| NVIDIA driver | 535 |
| GPU | Compute capability 8.0 (Ampere) with concurrent managed access |

Every basic operation, its gradient and every [language model family](@/docs/llm.md) runs on CUDA. A ready GPU is the default device. Hide it with `CUDA_VISIBLE_DEVICES=""`, or choose the CPU for a block of code with a [stream](@/docs/gpu.md#which-backend-is-selected).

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

## Which NVIDIA GPU is device zero?

Nuvec selects the first visible CUDA device. To use the same physical GPU across processes, copy its full `GPU-…` identifier from `nvidia-smi -L` and set `CUDA_VISIBLE_DEVICES` to that identifier before starting each process. The selected GPU becomes device zero. [NVIDIA documents how visibility changes device order](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/environment-variables.html).

## How do I verify CUDA execution?

From a Linux checkout, run the workload test. It needs no model download.

```sh
NUVEC_REQUIRE_CUDA=1 cargo test --locked -p nuvec --test device_report -- --nocapture
```

Look for `cuda:0 verified`. The test checks a dense projection, an affine four-bit product, causal attention and the gradient of a sum of squares. It also checks invalid inputs. Setting `NUVEC_REQUIRE_CUDA=1` makes a missing device fail the test.

## Why is CUDA unavailable?

`nuvec doctor`, `python -m nuvec` or `nuvec::DeviceReport::cuda().status.code()` names the cause.

| Status | What to check |
|---|---|
| `not_built` | Use Linux and keep the default `cuda` feature. |
| `no_device` | Install the NVIDIA driver. In a container, expose the GPU. Check `CUDA_VISIBLE_DEVICES`. An empty value hides all GPUs. Restart the process after changing visibility. |
| `driver_error` | Check the NVIDIA driver and its libraries inside the runtime environment. Call `nuvec::memory::cuda_device_info()` for the error. |
| `unsupported` | Check the driver release, the compute capability and managed memory support. |

If a CUDA evaluation fails, discard its outputs. To retry on CPU, rebuild the graph from host inputs inside `with_stream(Device::cpu(), || ...)`. Changing the stream leaves existing arrays on their original device.

## Can I run a quantized decoder on CUDA?

Yes: every model family runs, from [Rust](@/docs/llm.md) and [Python](@/docs/python.md#inspect-and-run-a-local-model), and [`Batch`](@/docs/serving.md) serves many requests at once. Weights stay packed, activations and the key/value cache keep the checkpoint's half precision, and sums accumulate in float32. The same prompt can produce different text on CPU, Metal and CUDA because their arithmetic differs.

`nuvec::memory::cuda_device_info()?` reports the name, UUID, compute capability, and total and free device bytes for ordinal zero without changing selection. It can initialize the runtime. `driver_release` is the installed NVIDIA release, or `None` if unavailable. `integrated` says whether the GPU shares the system's memory, as on DGX Spark and Jetson. The integer `driver_version` is the CUDA API level, for example 13020 for CUDA 13.2. `nv.device_info()` has the same facts in Python.

Fast attention kernels cover heads of 64, 128 and 256 features in float32, float16 and bfloat16: unmasked, or causal with at least as many keys as queries, a sliding window and attention sinks included. They stream the softmax, so no score matrix is stored, and read a [growing cache](@/docs/neural-networks.md#how-do-i-cache-attention-keys-and-values) in place. Mask arrays and other widths run as matrix products and a softmax, which store the scores.

## What packed weights can I project?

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

From nine rows, packed products and attention over heads of 64, 128 or 256 features use the tensor cores (256 in half types), and attention from two queries over long contexts. Fewer rows have kernels of their own; under `with_row_exact`, the bits of up to eight do not depend on the number of rows. See [precision](#which-precision-does-cuda-use) and [Python packing and reuse](@/docs/python.md#reuse-packed-weights).

## Does nuvec fuse kernels on CUDA?

Yes, with and without `compile`. When an array is evaluated, chains of element-wise operations that no other handle refers to run as one kernel, from the third time the same chain comes up. `compile` fuses at the first call and also saves the tracing. Each step rounds to its dtype, so a result has the bits of the separate operations.

Repeated work also costs less to start. When the same sequence of kernels comes up again, as in every decoding step, Nuvec replays it as a CUDA graph with the new arguments, and kernels that do not need each other's results overlap. This needs no call and no fixed shapes: a new sequence runs kernel by kernel.

## How much CUDA memory is my graph using?

The [memory functions](@/docs/gpu.md#memory-limits) report and limit it, as on Metal. In a CUDA scope, `nuvec::memory::cuda_stats()` in Rust and `nv.cuda_stats()` in Python also count kernel launches. Both return `None` outside that scope. Reading counters leaves pending work untouched.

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

Counters are shared across threads and can change between reads. Use a fresh process for each peak comparison. CUDA managed pages can migrate, so these numbers cannot tell you how many bytes reside in physical GPU memory. [Compare patch batching](@/docs/benchmarks.md#which-command-measures-what).

## How do I avoid repeated CUDA transfers?

Create weights and bias once in the CUDA scope. Use `.check()?` to catch upload failures before accepting requests. Each `Array::from_slice` finishes its upload before returning, so you can reuse the host slice immediately. Keep intermediate results on the GPU and call `to_vec` when you need the values on the host.

For contiguous CUDA f32 results, [`copy_to_slice`](@/docs/arrays.md#how-do-i-reuse-an-output-buffer) writes directly into your Rust slice. It waits for the transfer to finish. Rust’s `to_vec::<f32>()` and Python’s `.numpy()` return independent host buffers. Contiguous slices copy only the selected range. Strided views gather values in logical order. Export once and reuse the snapshot when several CPU operations need the same data.

## Which precision does CUDA use?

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

## Should I batch CUDA requests?

If several inputs are ready and share weights, pass them as rows of one matrix. For example, four inputs of width 512 give `x` shape `[4, 512]`. With `w` shaped `[512, 1024]` and `bias` shaped `[1024]`, `nv.relu(x @ w + bias)` returns one row per input. Read the result once. If latency matters and only one row is ready, send it immediately.
