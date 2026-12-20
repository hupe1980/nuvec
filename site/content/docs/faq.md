+++
title = "Frequently asked questions"
description = "Compare Nuvec with MLX, Candle and Burn. Find hardware requirements, browser support, training options and license terms."
weight = 150
[extra]
group = "Project"
+++

## Is nuvec a binding to MLX?

nuvec implements lazy arrays and transforms in Rust. It reaches Metal through Apple’s system frameworks and compiles its own kernels, including kernels ported from MLX.

## How does it compare with mlx-rs?

[mlx-rs](https://github.com/oxiglade/mlx-rs) wraps the MLX C API. nuvec provides its own Rust runtime and Metal kernels. The optional [Python BF16 extra](@/docs/python.md) uses ml-dtypes for NumPy interoperability.

## How does Nuvec compare with Candle and Burn?

[Candle](https://github.com/huggingface/candle) uses eager tensors. [Burn](https://github.com/tracel-ai/burn) provides a deep learning framework with interchangeable backends. nuvec builds lazy arrays and combines function transforms such as `grad`, `vmap` and `compile`.

## Why `Array` and not `Tensor`?

An `Array` represents an n-dimensional tensor. Use `grad(loss)` to turn a loss function into a gradient function. [Arrays and tensors](@/docs/arrays.md#arrays-and-tensors) maps common PyTorch operations to Nuvec.

## How fast is it?

Throughput depends on the checkpoint, prompt length and batch size. The benchmark archive includes matched MLX and nuvec runs with exact hardware and model revisions. [Measurements and reproduction](@/docs/benchmarks.md)

## Which Macs are supported?

Apple Silicon (M1 or later) with macOS 15 or newer.

## Does nuvec run on Linux?

Yes. Rust and Python use the CPU by default. [CUDA builds](@/docs/gpu.md#does-nuvec-support-cuda) support selected NVIDIA operations, including [four-bit Qwen3 inference](@/docs/llm.md). Check available devices with `python -m nuvec` or `nuvec::device_report()`.

## Can I use it from Python?

Yes. Install with `python -m pip install nuvec` on CPython 3.11+. The [Python guide](@/docs/python.md) covers NumPy, gradients and local inference.

## Can I run a neural network in the browser?

Yes. The [JavaScript guide](@/docs/javascript.md#run-a-neural-network) shows a two-layer classifier. Use Wasm for CPU evaluation and gradients. WebGPU runs dense and four-bit networks. You can also [stream Qwen3 completions](@/docs/javascript.md#run-qwen3-in-a-browser) using local weights. Browser applications access the GPU through WebGPU.

## Can I train models?

Use [`nuvec::data::Batches`](@/docs/io.md#how-do-i-batch-training-arrays) to shuffle arrays or stream NumPy files. Define layers and optimizers with `nuvec-nn` and compile training steps with `compile_mut`. For a loaded language model, the `lora` example supports LoRA, DoRA and full fine-tuning on text, chat or completion data. [Fine-tuning](@/docs/llm.md#fine-tuning)

## Is the API stable?

Before 1.0, minor releases may break the API. Semantic versioning covers `nuvec` and `nuvec-lm`. Use the `nuvec` facade for stable paths. [Changelog](https://github.com/hupe1980/nuvec/blob/main/CHANGELOG.md)

## What is the license?

MIT or Apache-2.0, at your option. Ported MLX kernels keep their MIT notices. nuvec is not affiliated with Apple.
