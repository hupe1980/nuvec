+++
title = "Architecture"
description = "How nuvec is built: the crates, the lazy graph and its primitives, evaluation and scheduling, the Metal backend, memory management and the design choices behind them."
weight = 140
[extra]
group = "Project"
+++

## Device selection

Rust `nuvec::device_report()` and Python `nuvec.device_report()` return CPU, Metal and CUDA in that order. A report can initialize a compiled runtime without creating arrays or changing the current stream. Build support, runtime readiness and thread selection are separate. A failed Python selection preserves the active device. See [GPU diagnostics](@/docs/python.md#why-is-my-gpu-unavailable).

## Crates

| Crate | Responsibility |
|---|---|
| `nuvec` | Facade: re-exports the everyday API and the layers below |
| `nuvec-core` | Arrays, graph nodes, primitives, dtypes, evaluation, derivative and batching rules, GPU dispatch |
| `nuvec-compile` | Tracing, graph simplification, element-wise fusion; `compile_mut` for training steps |
| `nuvec-macros` | `#[derive(Tree)]`, `#[derive(Module)]`, `#[derive(Static)]` |
| `nuvec-gpu` | Metal runtime: device, pipelines, buffers, command encoding, allocator, residency sets, profiler |
| `nuvec-kernels` | Metal kernel sources and the precompiled library |
| `nuvec-cpu` | Portable CPU kernels with optional Apple Accelerate support |
| `nuvec-io` | safetensors, npy, IDX; memory-mapped files |
| `nuvec-distributed` | MLX's TCP ring and JACCL (RDMA over Thunderbolt 5) backends for `nuvec::distributed` |
| `nuvec-nn` | Modules (every tree is one), layers, losses, optimizers |
| `nuvec-lm` | Models, tokenizer, KV cache, generation, batched serving, speculative decoding, pipeline and tensor parallelism |

`unsafe` code stays in the Metal runtime (`nuvec-gpu`, including file mapping), `nuvec-core`'s kernel dispatches and GPU collectives' buffer access, one CPU matrix-product call in `nuvec-cpu`, and `nuvec-distributed`'s system calls (sockets, a scoped helper thread, RDMA through `librdma` loaded at run time); the other crates contain none.

## The graph

An `Array` points to a node holding a **primitive** (what to compute), its inputs, and one slot per output. Primitives form a closed Rust `enum`, so every rule — output shapes, derivatives, batching, fusion, GPU and CPU evaluation — is an exhaustive `match`: adding a primitive without a rule does not compile.

Promotion and broadcasting happen in the operations layer, which inserts explicit conversion and broadcast nodes, so primitives always see operands of equal shape and dtype. Views are primitives too, sharing their input's buffer.

## Worker streams

The thread’s active stream selects the backend for new operations. Resolve a [backend name](@/docs/gpu.md#which-backend-is-selected) once per worker and use `with_stream` to restore the prior selection when the scope ends.

[Explicit CUDA](@/docs/gpu.md#does-nuvec-support-cuda) checks pending operations before dispatch. A borrowed f32 slice uploads directly into managed storage on the device stream. Views share that storage. Matrix products and row sums pack noncontiguous inputs on the device when needed. The aligned SM 8.6 f32 kernel accumulates two 4 × 4 patches per thread in registers and shares input tiles across 128 threads. The general f32 kernel assigns four rows to each warp and zero-fills missing lanes in shared memory. Neither kernel allocates a global scratch buffer. Each compute node waits for completion before publishing its output, including during `async_eval`. The command buffer behavior below applies to Metal.

CUDA uses a dedicated [packed projection](@/docs/gpu.md#what-packed-weights-can-i-project) route. The graph checks the format and layout. The driver checks each buffer extent before launch. The kernel reads compressed words directly. General unsigned arithmetic remains outside the CUDA subset.

A CUDA slice update uses the same layout calculation during validation and execution. If a completed base owns the entire contiguous allocation exclusively, Nuvec can write its patch directly. A shared base requires separate storage. In that case the copy and patch run on the same stream and complete before publication. A failed operation publishes an error. See the [cache checks](@/docs/gpu.md#can-i-run-a-quantized-decoder-on-cuda).

## Evaluation

1. **Order.** The graph is walked breadth-first from the outputs (MLX's order), so independent nodes are adjacent and the GPU runs them concurrently. `schedule` does this ahead of time.
2. **Run.** Each node runs as a GPU kernel, as CPU code over the same memory, or as a view; nodes are detached after evaluation, so intermediates are freed as soon as their consumers have run.
3. **Publish.** GPU outputs are first exposed as in-flight data — later GPU work may read them at once — and are published to their slots once their command buffer completes, in commit order.

Ownership is used as a proof: when an evaluation holds the only strong reference to an input, it may write into the input's buffer. Pending work holds nodes only weakly, so this works even while the input is still being computed.

## Memory

The allocator rounds sizes into buckets, caches freed buffers, evicts least recently used ones under its limits, and lets GPU work reuse memory that earlier GPU work still uses, ordered by fences. A residency set wires buffers and mapped checkpoints up to a limit.

## Design choices

- **MLX semantics, Rust idioms.** Same promotion table, broadcasting, transforms and kernels as MLX; failed arrays and `Result` at evaluation boundaries instead of exceptions, ownership instead of reference-count heuristics, `Send + Sync` arrays.
- **Ported kernels.** MLX's Metal kernels are ported with their attribution and tested against MLX. nuvec's own kernels cover what MLX does not fuse (residual norms, norm + RoPE + cache writes, few-row quantized products).
- **Apple frameworks.** Metal uses [`objc2-metal`](https://crates.io/crates/objc2-metal). The optional `accelerate` feature uses system BLAS and LAPACK for eligible CPU operations.
