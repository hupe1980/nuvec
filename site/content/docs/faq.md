+++
title = "Frequently asked questions"
description = "Frequently asked questions about nuvec: how it relates to MLX, mlx-rs, Candle and Burn, why arrays and not tensors, hardware support, Python, stability and licensing."
weight = 150
[extra]
group = "Project"
+++

## Is nuvec a binding to MLX?

nuvec implements lazy arrays and transforms in Rust. It reaches Metal through Apple’s system frameworks and compiles its own kernels, including kernels ported from MLX.

## How does it compare with mlx-rs?

[mlx-rs](https://github.com/oxiglade/mlx-rs) wraps MLX's C API, so it inherits MLX's behaviour and needs MLX's C++ build. nuvec reimplements the stack in Rust: no C++ toolchain, Rust errors and ownership throughout, and the freedom to change how evaluation, memory and kernels work.

## And with Candle or Burn?

[Candle](https://github.com/huggingface/candle) is an eager tensor library; [Burn](https://github.com/tracel-ai/burn) is a portable deep-learning framework whose kernels are generated for many backends. nuvec targets one platform — Apple Silicon — and MLX's model: lazy evaluation, composable `grad`/`vmap`/`compile`, and MLX's hand-tuned Metal kernels.

## Why `Array` and not `Tensor`?

nuvec follows MLX, JAX and NumPy, where gradients come from transforming functions (`grad(f)`), not from `.backward()` on a value. The type is the same thing PyTorch calls a tensor; [Arrays and tensors](@/docs/arrays.md#arrays-and-tensors) maps PyTorch habits to nuvec.

## How fast is it?

Throughput depends on the checkpoint, prompt length and batch size. The benchmark archive includes matched MLX and Nuvec runs with exact hardware and model revisions. [Measurements and reproduction](@/docs/benchmarks.md)

## Which Macs are supported?

Apple Silicon (M1 or later) with macOS 15 or newer. Wired memory needs a Metal 3 GPU (all Apple Silicon Macs on macOS 15). The core and CPU crates also build and run on Linux.

## Can I use it from Python?

Yes. Install with `python -m pip install "nuvec>=0.18"` on CPython 3.11+. The [Python guide](@/docs/python.md) covers NumPy, gradients and local inference.

## Can I train models?

Use `nuvec-nn` to define layers and optimizers and `compile_mut` to compile a training step. For a loaded language model, the `lora` example supports LoRA, DoRA and full fine-tuning on text, chat or completion data. [Fine-tuning](@/docs/llm.md#fine-tuning)

## Is the API stable?

Before 1.0, minor releases may break the API. Semantic versioning covers `nuvec` and `nuvec-lm`. Use the `nuvec` facade for stable paths. [Changelog](https://github.com/hupe1980/nuvec/blob/main/CHANGELOG.md)

## What is the license?

MIT or Apache-2.0, at your option. Ported MLX kernels keep their MIT notices. nuvec is not affiliated with Apple.
