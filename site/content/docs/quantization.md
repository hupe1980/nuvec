+++
title = "Quantization: affine, MXFP4, MXFP8 and NVFP4"
description = "Which quantized weight formats nuvec supports and how to pack arrays, run quantized matrix products and mixture-of-experts gathers, and train through them."
weight = 70
[extra]
group = "GPU"
+++

Nuvec packs weights in MLX's formats: affine (1–6 or 8 bits with a scale and bias per group) and the floating-point MXFP4, MXFP8 and NVFP4. `quantize`, `quantized_matmul`, `gather_qmm` and `dequantize` produce MLX's codes and results on CPU and Metal. For a Python inference example, [restore two packed layers](@/docs/python.md#reuse-packed-weights).

For Rust inference, [load packed layers by name](@/docs/neural-networks.md#load-packed-layers-by-name). `packed.columns()?` checks the layout and returns the logical input width without evaluating the weights.

## Affine

Weights are split into groups of `group_size` values along each row (32, 64 or 128). Each group stores a scale and a bias, and each value becomes an integer code of `bits` bits (1, 2, 3, 4, 5, 6 or 8), packed into `uint32` words:

```text
w ≈ scale · code + bias
```

With 16-bit scales and biases, four-bit groups of 64 use 4.5 bits per weight. With float32 parameters they use 5 bits.

For single-token CPU inference, use a contiguous float32 or bfloat16 row and transposed four-bit weights with groups of 64. Nuvec reads packed codes directly.

On the CPU, float16 and bfloat16 affine products keep the dequantized weights in float32, accumulate in float32 and round once, as MLX's CPU.

```rust
use nuvec::prelude::*;
use nuvec::random;
use nuvec::Quant;
let w = random::normal([256, 512], DType::F32, 0.0, 1.0, None);
let x = random::normal([4, 512], DType::F32, 0.0, 1.0, None);
let q = w.quantize(Quant::affine(64, 4)); // w: [out, in]; codes, scales and biases
let y = x.quantized_matmul(&q, true);     // x · wᵀ
let w_approx = q.dequantize(None);
assert_eq!(y.shape(), [4, 256]);
assert_eq!(w_approx.shape(), [256, 512]);
```

## Floating-point formats

The floating-point modes store each value as a small float with one shared scale per group, without biases:

| Mode | Values | Group | Scale | Bits per weight |
|---|---|---|---|---|
| `QuantMode::Mxfp4` | E2M1 (4-bit) | 32 | E8M0 (power of two) | 4.25 |
| `QuantMode::Mxfp8` | E4M3 (8-bit) | 32 | E8M0 | 8.25 |
| `QuantMode::Nvfp4` | E2M1 | 16 | E4M3 | 4.5 |

Scales are `uint8` codes. Codes and scales equal MLX's Metal quantizer's on both devices, including rounding, subnormals and NaN.

```rust
use nuvec::prelude::*;
use nuvec::random;
use nuvec::QuantMode;
let w = random::normal([256, 512], DType::F32, 0.0, 1.0, None);
let x = random::normal([4, 512], DType::F32, 0.0, 1.0, None).astype(DType::BF16);
let q = w.quantize(QuantMode::Mxfp4);  // codes and uint8 scales; q.biases is None
let y = x.quantized_matmul(&q, true);  // in x's dtype
let w_approx = q.dequantize(None);     // bfloat16
assert_eq!((y.shape(), y.dtype()), (&[4, 256][..], DType::BF16));
assert_eq!(w_approx.dtype(), DType::BF16);
```

Weights quantized elsewhere (a checkpoint's tensors) become a `Quantized` with `Quantized::affine(weight, scales, biases, group_size, bits)` (biases required, as in MLX) or `Quantized::fp(weight, scales, mode)`.

NVFP4 takes an optional float32 global scale, as MLX's `global_scale`: `ops::quantize_scaled(w, g)` makes the scales relative to `g / (448 · 6)`, and the result carries `g` (`Quantized::global_scale`, or `with_global_scale` for a checkpoint's), so `dequantize`, `quantized_matmul` and `gather_qmm` apply it. `qqmm` and `gather_qqmm` take the activations' scale (`global_scale_x`) with the weight's, both or neither, with MLX's kernels; without global scales a quantized weight's `qqmm` routes as `quantized_matmul`.

`view` reinterprets bits as another dtype (MLX's `mx.view`), and `to_fp8` / `from_fp8` convert floats to E4M3 bytes and back; checkpoints that store F8 tensors load them as `uint8`. E4M3 encodes NaN with code `0x7f` or `0xff` and saturates infinities at ±448. The E8M0 scale byte `0xff` decodes to quiet NaN, which propagates across its entire group.

## Products on the GPU

The GPU chooses kernels by shape and hardware. Few-row products can reuse a weight group across rows. Larger products use tiled matrix multiplication, with split-K when the inner dimension is long and the output small. Batch size can affect rounding. The GPU gives MLX's Metal bits: its tiled half-precision affine products round the dequantized weights to the input type before the float32 sum, so they can differ from the CPU's result by a few units in the last place.

For speculative verification and batches of independent sequences, enable `GenerateOptions::row_exact` or build the product under `nuvec::with_row_exact`. With up to eight rows, each result equals its single-row product bit for bit. Use `BENCH_ROWS=5 just bench-rows affine8` to time a five-row product on your Mac. [Eight-bit measurements](../../experiments/affine8-five-rows-m4-pro.json)

## Mixture-of-experts products

`gather_qmm` multiplies each row by the expert weights chosen for it, the core of an MoE layer, without gathering weights first:

```rust
use nuvec::prelude::*;
use nuvec::random;
use nuvec::{GatherQmm, Quant};
let q = random::normal([8, 128, 256], DType::F32, 0.0, 1.0, None).quantize(Quant::affine(64, 4));
let x = random::normal([4, 1, 256], DType::F32, 0.0, 1.0, None);
let experts = array![0u32, 0, 3, 5];
// x: [rows, 1, in]; q: [experts, out, …]; experts: [rows] (uint32), sorted
let y = x.gather_qmm(&q, None, Some(&experts), GatherQmm::default().sorted_indices(true));
assert_eq!(y.shape(), [4, 1, 128]);
```

With rows sorted by expert (`sorted_indices`), at least 16 of them (more than 64 under `with_row_exact`), and enough per expert (one to four on average, depending on the format), a grouped kernel reads each expert's weights once; otherwise each row gets its own product. NVFP4 experts can carry one float32 global scale each (`Quantized::global_scale`, shape `[experts]`), as mlx-lm's `quantize_model(..., global_scale=True)` writes them. Indices count from 0, and one past the end takes the last expert. `gather_mm` is the same for full-precision weights.

## Can I train through quantized weights?

Quantized products have derivative rules for the activations, and in affine mode for the scales and biases, so you can backpropagate through frozen quantized layers — the basis of QLoRA-style fine-tuning with `nuvec::nn`'s `QuantizedLinear` and `LoraLinear`. Asking for the derivative of packed codes, `uint8` scales or a global scale is an error.
