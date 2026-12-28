+++
title = "Frequently asked questions"
description = "Answers about nuvec: how it relates to MLX, mlx-rs, Candle and Burn, which hardware it supports, Python, browsers, training, stability and license."
weight = 150
[extra]
group = "Project"
+++

## Is nuvec a binding to MLX?

No. nuvec reimplements MLX in pure Rust: lazy arrays, transforms, layers and language models, with no binding to MLX or any C/C++ library. It calls Apple's system frameworks to run Metal kernels, many of them ported from MLX.

## How does it compare with mlx-rs?

[mlx-rs](https://github.com/oxiglade/mlx-rs) wraps the MLX C API, so it needs MLX's C++ library. nuvec is its own Rust runtime with its own Metal kernels and no C or C++ dependency.

## How does Nuvec compare with Candle and Burn?

[Candle](https://github.com/huggingface/candle) uses eager tensors. [Burn](https://github.com/tracel-ai/burn) provides a deep learning framework with interchangeable backends. nuvec builds lazy arrays and combines function transforms such as `grad`, `vmap` and `compile`.

## Why `Array` and not `Tensor`?

An `Array` represents an n-dimensional tensor. Use `grad(loss)` to turn a loss function into a gradient function. [Arrays and tensors](@/docs/arrays.md#arrays-and-tensors) maps common PyTorch operations to Nuvec.

## How fast is it?

Throughput depends on the checkpoint, prompt length and batch size. The benchmark archive includes matched MLX and nuvec runs with exact hardware and model revisions. [Measurements and reproduction](@/docs/benchmarks.md)

## Which Macs are supported?

Apple Silicon (M1 or later) with macOS 15 or newer.

## Does nuvec run on Linux?

Yes. Rust and Python use the NVIDIA GPU by default if [CUDA is ready](@/docs/gpu.md#does-nuvec-support-cuda), which takes only the driver, and the CPU otherwise. Arrays, gradients and [language models](@/docs/llm.md) run on both. Check available devices with `python -m nuvec` or `nuvec::device_report()`.

## Can I use it from Python?

Yes. Install with `python -m pip install nuvec` on CPython 3.11+. The [Python guide](@/docs/python.md) covers NumPy, gradients and local inference.

## Can I run a neural network in the browser?

Yes. The [JavaScript guide](@/docs/javascript.md#run-a-neural-network) shows a two-layer classifier. Use Wasm for CPU evaluation and gradients. Use WebGPU for supported dense and four-bit networks. You can also [stream Qwen3 completions](@/docs/javascript.md#run-qwen3-in-a-browser), with the model kept in the browser after one download. Browsers cannot call Metal or CUDA directly.

## Can it transcribe speech?

Yes. [`nuvec transcribe`](@/docs/speech.md) and the Rust, Python and Node.js APIs run Parakeet-TDT and Whisper on Metal, CUDA or the CPU and return the time of each word.

## Can one model serve several users at once?

Yes. [A batch](@/docs/serving.md) answers many requests together within a memory limit, from Rust, Python and Node.js, on Metal and CUDA. Prompts that start alike are read once, and each request can have its own tools, schema and session. nuvec has no HTTP server of its own.

## Can a model return JSON or call tools?

Yes. A schema, a regular expression or a grammar [constrains the output](@/docs/llm.md#how-do-i-get-output-that-fits-a-schema), and [tool calls and reasoning](@/docs/llm.md#how-do-i-get-reasoning-and-tool-calls) come apart from the text.

## Can I train models?

Use [`nuvec::data::Batches`](@/docs/io.md#how-do-i-batch-training-arrays) to shuffle arrays or stream NumPy files. Define layers and optimizers with `nuvec::nn` and `nuvec::optimizers` and compile training steps with `compile_mut`. For a language model, `nuvec lora` supports LoRA, DoRA and full fine-tuning on text, chat or completion data. [Fine-tuning](@/docs/llm.md#fine-tuning)

## Is the API stable?

Before 1.0, minor releases may break the API. Semantic versioning covers the `nuvec` crate; the `nuvec-*` crates beneath it make no promise. [Changelog](https://github.com/hupe1980/nuvec/blob/main/CHANGELOG.md)

## What is the license?

MIT or Apache-2.0, at your option. Ported MLX kernels keep their MIT notices. nuvec is not affiliated with Apple.
