+++
title = "Architecture"
description = "How Rust, Python and JavaScript share Nuvec’s lazy graphs, autodiff and layers, and how execution works on CPU, Metal, CUDA, Wasm and WebGPU."
weight = 140
[extra]
group = "Project"
+++

## How does Nuvec run an expression?

![Rust, Python and JavaScript share Nuvec’s Rust core. Native targets use CPU, Metal or CUDA. Browsers use Wasm on CPU and WebGPU on GPU.](../../architecture.svg)

The APIs share Rust libraries. Each binding exposes a subset of operations. Rust and Python use native execution. JavaScript uses Wasm for CPU work in both browsers and Node.js. Only native Node.js builds can access Metal or CUDA directly from JavaScript.

## How does JavaScript use Rust?

JavaScript records operations and shapes. In a browser, [`nuvec/lazy`](@/docs/javascript.md#how-do-i-avoid-downloading-the-cpu-runtime-for-webgpu) starts with a small Rust Wasm module that plans GPU operations and reads Safetensors headers.

CPU evaluation and autodiff use a separate Wasm file. The browser checks its size and SHA-256 digest before compilation. Callers share the compiled module, which runs the same Rust layers and differentiation rules as native Nuvec. Async evaluation uses a worker. Synchronous reads run on the calling thread.

The optional [language decoder](@/docs/javascript.md#run-qwen3-in-a-browser) loads the Rust tokenizer on demand. A worker checks the tokenizer and checkpoint against digests supplied by the application. It reads the weights in 16 MiB chunks.

During generation, Rust plans the layers and WebGPU executes them. Each workgroup normalizes and rotates one query or key head in a single pass. Keys go straight into the request’s cache. Only the selected four-byte token ID returns to Rust at each step.

In the feed-forward layer, one kernel reads the four-bit gate and up matrices and writes `SiLU(gate) × up` directly. This saves two temporary buffers. The checkpoint keeps its original tensor names and layout.

For a [batch of sequences](@/docs/javascript.md#how-do-i-process-a-batch-of-sequences), one shared matrix acts on every token. Nuvec treats contiguous leading axes as rows without copying or rearranging the data. A layer maps `[batch, length, inputs]` to `[batch, length, outputs]`.

Rust validates the layer sequence, checks reshape sizes and folds transposed weights into matrix products. The WebGPU worker runs the chain in one compute pass. Each layer reads the previous result on the GPU. Only the final array returns to the CPU.

A residual projection reads an earlier input and applies bias, ReLU and the skip connection in one shader. It needs five storage bindings and one uniform binding. Normalization uses one workgroup per row and compiles on first use.

For [attention](@/docs/javascript.md#how-do-i-run-causal-attention), WebGPU keeps one row of scores in workgroup memory. The shader handles head order directly, so splitting and merging heads needs no extra dispatch.

When three equal-width projections share an input and head layout, Rust combines them into one matrix product. WebGPU reads the packed rows directly. Native Node.js builds split the result into views and call Rust attention.

WebGPU compiles a dense shader with GELU on first use. It applies the activation before writing the projection output, preserving the order of residual additions. Node uses the same Rust GELU as the CPU path.

Native Node.js builds compile the same Rust planner into the add-on. Each batch runs as one asynchronous Rust task on Metal or CUDA. A device scope retains one set of prepared weights. Unsupported expressions fail explicitly.

## Device selection

Rust `nuvec::device_report()` and Python `nuvec.device_report()` return CPU, Metal and CUDA in that order. A report can initialize a compiled runtime without creating arrays or changing the current stream. Build support, runtime readiness and thread selection are separate. A failed Python selection preserves the active device. See [GPU diagnostics](@/docs/python.md#why-is-my-gpu-unavailable).

## Crates

| Crate | Responsibility |
|---|---|
| `nuvec` | Public array API and re-exports |
| `nuvec-core` | Arrays, graph nodes, primitives, dtypes, evaluation, derivative and batching rules, GPU dispatch |
| `nuvec-compile` | Tracing, graph simplification, element-wise fusion and `compile_mut` for training steps |
| `nuvec-macros` | `#[derive(Tree)]`, `#[derive(Module)]`, `#[derive(Static)]` |
| `nuvec-gpu` | Metal and CUDA devices, buffers, command submission and memory management |
| `nuvec-kernels` | Metal kernel sources, precompiled Metal library and CUDA kernels |
| `nuvec-cpu` | Portable CPU kernels with optional Apple Accelerate support |
| `nuvec-io` | Safetensors, NumPy and IDX files, including memory mapping |
| `nuvec-distributed` | MLX's TCP ring and JACCL (RDMA over Thunderbolt 5) backends for `nuvec::distributed` |
| `nuvec-nn` | Modules (every tree is one), layers, losses, optimizers |
| `nuvec-lm` | Models, tokenizer, KV cache, generation, batched serving, speculative decoding, pipeline and tensor parallelism |

Low-level code uses `unsafe` for operations such as calling BLAS, accessing mapped buffers and launching GPU kernels. Array operations expose these through safe Rust interfaces.

## The graph

An `Array` points to a graph node and one of its outputs. A node records a primitive, such as a matrix product, and the inputs it needs. Nuvec can infer the result shape and dtype before computing the values.

For example, adding a row vector to a matrix inserts a broadcast operation. The view can reuse the vector’s storage. A later kernel may need to pack a noncontiguous input.

## Worker streams

The thread’s active stream selects the backend for new operations. Resolve a [backend name](@/docs/gpu.md#which-backend-is-selected) once per worker and use `with_stream` to restore the prior selection when the scope ends.

[Explicit CUDA](@/docs/gpu.md#does-nuvec-support-cuda) checks pending operations before dispatch. A borrowed f32 slice uploads directly into managed storage on the device stream. Views share that storage. Matrix products and row sums pack noncontiguous inputs on the device when needed.

The aligned SM 8.6 f32 kernel accumulates two 4 × 4 patches per thread in registers and shares input tiles across 128 threads. The general f32 kernel assigns four rows to each warp and zero-fills missing lanes in shared memory. Neither kernel allocates a global scratch buffer.

Each CUDA compute node waits for completion before publishing its output, including during `async_eval`. The command buffer behavior below applies to Metal.

CUDA uses a dedicated [packed projection](@/docs/gpu.md#what-packed-weights-can-i-project) route. The graph checks the format and layout. The driver checks each buffer extent before launch. The kernel reads compressed words directly. General unsigned arithmetic remains outside the CUDA subset.

A CUDA slice update uses the same layout calculation during validation and execution. If a completed base owns the entire contiguous allocation exclusively, Nuvec can write its patch directly. A shared base requires separate storage. In that case the copy and patch run on the same stream and complete before publication. A failed operation publishes an error. See the [cache checks](@/docs/gpu.md#can-i-run-a-quantized-decoder-on-cuda).

## Evaluation

1. **Schedule.** Nuvec walks back from the requested outputs and orders the dependencies. Use `schedule` to prepare this work ahead of time.
2. **Execute.** A view shares storage. A computation runs on the selected backend. Independent work can overlap when the backend allows it.
3. **Publish.** On Metal, subsequent GPU operations can consume pending results. A CPU read waits for completion. CUDA finishes each compute node before publishing its output.

## Memory

Nuvec can reuse an input buffer when it has exclusive ownership and the layout permits reuse. Holding another reference can prevent that optimization.

On Metal, the allocator caches buffers by size and evicts old entries under pressure. Fences order reuse across GPU work. A residency set keeps buffers and mapped checkpoints resident up to a configured limit.

## Design choices

- **Error handling.** A failed array records the operation that caused the error. Call `check()` before execution or handle the `Result` when reading the array.
- **Ported kernels.** MLX's Metal kernels are ported with their attribution and tested against MLX. nuvec's own kernels cover what MLX does not fuse (residual norms, norm + RoPE + cache writes, few-row quantized products).
- **Apple frameworks.** Metal uses [`objc2-metal`](https://crates.io/crates/objc2-metal). The optional `accelerate` feature uses system BLAS and LAPACK for eligible CPU operations.
