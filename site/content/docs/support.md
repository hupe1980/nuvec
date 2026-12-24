+++
title = "Support matrix: what runs on CPU, Metal, CUDA and in the browser"
description = "Which nuvec capabilities work from Rust, Python and JavaScript on CPU, Apple Metal, NVIDIA CUDA and browser WebGPU, each backed by a test."
weight = 55
[extra]
group = "GPU"
+++

Every cell is backed by at least one test in the repository. The Python wheel includes Metal on macOS and [CUDA](@/docs/python.md#how-do-i-run-python-on-cuda) on Linux.

<!-- support:begin -->
| Capability | Rust CPU | Rust Metal | Rust CUDA | Python | Browser |
|---|---|---|---|---|---|
| [Arrays and element-wise math](@/docs/arrays.md) | Yes | Yes | Yes | Yes | Selected operations |
| [Linear algebra](@/docs/arrays.md) | Yes | Runs on the CPU | Runs on the CPU | Yes | — |
| [Gradients and vmap](@/docs/transforms.md) | Yes | Yes | Yes | Yes | Gradients on the CPU |
| [Compiled functions](@/docs/compile.md) | Yes | Yes | Yes | Yes | — |
| [Custom Metal kernels](@/docs/kernels.md) | — | Yes | — | Yes | — |
| [Quantized products](@/docs/quantization.md) | Yes | Yes | Yes | Yes | Affine, 4-bit |
| [Neural-network layers and training](@/docs/neural-networks.md) | Yes | Yes | Yes | Yes | — |
| [Text generation](@/docs/llm.md) | Yes | Yes | Yes | Yes | Qwen3-0.6B-4bit |
| [Continuous batching](@/docs/llm.md) | — | Yes | Yes | — | — |
| [Sharing arrays with NumPy and DLPack](@/docs/python.md#share-arrays-with-pytorch-jax-and-other-libraries) | — | — | — | Yes | — |
<!-- support:end -->

With Metal and CUDA, the CPU runs an operation that [has no GPU kernel](@/docs/gpu.md#does-nuvec-support-cuda). WebGPU refuses it before it starts. Model families are listed under [language models](@/docs/llm.md#which-models-are-supported).
