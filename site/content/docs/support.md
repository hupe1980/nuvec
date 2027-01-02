+++
title = "Support matrix: CPU, Metal, CUDA and browser"
description = "Which nuvec capabilities work from Rust, Python and JavaScript on CPU, Apple Metal, NVIDIA CUDA and browser WebGPU, each backed by a test."
weight = 55
[extra]
group = "GPU"
+++

Every cell is backed by at least one test in the repository. The Python wheel includes Metal on macOS and [CUDA](@/docs/python.md#how-do-i-run-python-on-cuda) on Linux, and so does the [Node.js add-on](@/docs/javascript.md#run-on-metal-or-cuda-in-node-js).

<!-- support:begin -->
| Capability | Rust CPU | Rust Metal | Rust CUDA | Python | Node.js | Browser |
|---|---|---|---|---|---|---|
| [Arrays and element-wise math](@/docs/arrays.md) | Yes | Yes | Yes | Yes | Selected operations | Selected operations |
| [Linear algebra](@/docs/arrays.md) | Yes | Runs on the CPU | Runs on the CPU | Yes | — | — |
| [Gradients and vmap](@/docs/transforms.md) | Yes | Yes | Yes | Yes | Gradients on the CPU | Gradients on the CPU |
| [Compiled functions](@/docs/compile.md) | Yes | Yes | Yes | Yes | — | — |
| [Custom Metal kernels](@/docs/kernels.md) | — | Yes | — | Yes | — | — |
| [Quantized products](@/docs/quantization.md) | Yes | Yes | Yes | Yes | — | Affine, 4-bit |
| [Neural-network layers and training](@/docs/neural-networks.md) | Yes | Yes | Yes | Yes | Dense layers, attention and gradients | — |
| [Text generation](@/docs/llm.md) | Yes | Yes | Yes | Yes | Yes | Qwen3-0.6B-4bit |
| [Continuous batching](@/docs/serving.md) | — | Yes | Yes | Yes | Yes | — |
| [Text embeddings](@/docs/embeddings.md#how-do-i-search-my-own-texts) | Yes | Yes | Yes | Yes | Yes | — |
| [Reranking and classification](@/docs/embeddings.md#how-do-i-rerank-passages) | Yes | Yes | Yes | Yes | Yes | — |
| [BERT and DeBERTa cross-encoders](@/docs/embeddings.md#how-do-i-run-a-bert-or-deberta-cross-encoder) | Yes | Yes | Yes | Yes | — | — |
| [Sharing arrays with NumPy and DLPack](@/docs/python.md#share-arrays-with-pytorch-jax-and-other-libraries) | — | — | — | Yes | — | — |
| [Fourier transforms](@/docs/arrays.md#fourier-transforms) | Yes | Yes | Spectrograms; others on the CPU | Yes | — | — |
| [Speech recognition (Parakeet-TDT)](@/docs/speech.md) | Yes | Yes | Yes | Yes | Yes | — |
| [Speech recognition (Whisper)](@/docs/speech.md) | Yes | Yes | Yes | Yes | Yes | — |
<!-- support:end -->

With Metal and CUDA, the CPU runs an operation that [has no GPU kernel](@/docs/cuda.md). WebGPU refuses it before it starts. Model families are listed under [language models](@/docs/llm.md#which-models-are-supported).

## Which mlx-community models load?

<!-- models:begin -->
On 2026-12-25, nuvec loads the model types behind 89% of the 30-day downloads of the 300 most downloaded mlx-community language models.

| `model_type` | Share of downloads | Loads |
|---|---|---|
| `qwen3_5` | 35.1% | Yes |
| `qwen4_moe` | 8.4% | Yes |
| `llama` | 7.6% | Yes |
| `qwen2` | 6.5% | Yes |
| `gemma3` | 6.1% | Yes |
| `qwen3` | 4.6% | Yes |
| `qwen3_vl` | 4.2% | Yes |
| `gpt_oss` | 3.4% | Yes |
| `kimi_k25` | 3.3% | No |
| `qwen3_5_moe` | 3.0% | Yes |
| `gemma4` | 2.8% | Yes |
| `qwen2_5_vl` | 2.6% | Yes |
| `mistral3` | 1.5% | Yes |
| `inkling2_loop` | 1.3% | No |
| `deepseek_v41` | 1.1% | No |
| `mistral_large5` | 0.8% | No |
| `gemma4_unified` | 0.8% | Yes |
| `qwen3_moe` | 0.7% | Yes |
| `muse_glimmer` | 0.6% | No |
| `gemma3_text` | 0.6% | Yes |
<!-- models:end -->

A vision-language type loads its text model.
