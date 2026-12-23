+++
title = "Fused and custom Metal kernels"
description = "Which fused kernels nuvec::fast provides (attention, normalization, RoPE, cross entropy, Gated DeltaNet, paged KV) and how to write a custom Metal kernel."
weight = 60
[extra]
group = "GPU"
+++

`nuvec::fast` holds MLX's fused operations plus nuvec's own, and `MetalKernel` runs your own Metal Shading Language body like `mx.fast.metal_kernel`.

## Fused kernels (`nuvec::fast`)

The `fast` module exposes MLX's fused operations and a few of nuvec's own. Each one is a single Metal kernel on the GPU and an equivalent composition of ordinary operations elsewhere; the composition also defines its derivatives and batching, so they work under every transform.

| Function | What it computes |
|---|---|
| `rms_norm(x, weight, eps)` | RMS normalization over the last axis |
| `add_rms_norm(x, residual, weight, eps)` | `x + residual` and its RMS normalization (a transformer block's residual connection) |
| `residual_rms_norm(h, x, norm, scale, next)` | `(h + rms_norm(x)) · scale` and, optionally, its RMS normalization (Gemma 4's sandwich norms, layer scalar and the next layer's norm) |
| `layer_norm(x, weight, bias, eps)` | Layer normalization |
| `rope(x, dims, traditional, base, scale, offset, freqs)` | Rotary position embeddings, optionally on the first `dims` features only |
| `norm_rope(x, norm, rotation, offset, cache)` | Per-head RMS normalization and RoPE, optionally written straight into a KV cache |
| `norm_rope_at(x, norm, rotation, positions, pool)` | The same with each sequence at its own position, optionally written straight into a paged KV cache's slots |
| `scaled_dot_product_attention(q, k, v, scale, &options)` | Attention with grouped-query heads; `AttentionOptions` holds the mask (causal, boolean or additive), attention sinks, a sliding window and a cap on score memory. Where the forward runs the tiled kernel, the backward is MLX's tiled backward from the forward's log-sum-exp |
| `cross_entropy(logits, targets)` | Fused log-softmax and negative log-likelihood |
| `linear_cross_entropy(h, targets, weights, head, rows)` | The cross entropy of an output head (`head(h, weights)`: dense, quantized, soft-capped) in row chunks, so the `[N, vocab]` logits never exist. Under a gradient transform each chunk also gives its rows' hidden-state gradient from the same logits; a trainable head's gradient is computed only when used. One chunk of 64 MiB of logits is alive at a time |
| `gated_delta(q, k, v, g, beta, state)` | The Gated DeltaNet recurrence (Qwen 3.5's linear attention), returning the outputs and the new state; `g` holds a decay per head, or per head and key dimension (Kimi Linear's gating) |
| `gated_delta_update(q, k, v, g, beta, &options)` | MLX's `gated_delta_update`: MLX's dtypes (float32 gates and states), and `GatedDeltaOptions` holds the initial state (default zeros), a `[B, T]` mask (false steps keep the state and output zeros) and the states returned (final, at a step, or every step as `[T, B, …]`) |
| `gated_delta_at(q, k, v, g, beta, state, state_at)` | The same, returning the float32 states after `state_at` steps and after all of them (MLX's `state_at`) |
| `gated_delta_steps(q, k, v, g, beta, state)` | The same, returning the state after every step (to roll the recurrence back) |
| `gated_delta_slots(q, k, v, g, beta, pool, slots)` | The same for a batch whose states live at slots of a pool, updated in place |
| `ssm_update(x, a_log, b, c, d, dt, state)` | Mamba-2's one-token state update (Granite 4's SSM layers), mlx-lm's kernel and bits |
| `ssm_scan(x, a_log, b, c, d, dt, state)` | Mamba-2's prompt pass (mlx-lm's `ssm_attn`, the SSD scan in chunks of 256), mlx-lm's bits |
| `causal_conv1d_slots(x, w, pool, slots, silu)` | A causal depthwise convolution (optionally `silu`) for a batch whose last inputs live at slots of a pool, updated in place |
| `quantized_attention(q, k, v, scale, sinks)` | One query row's attention over affine-quantized keys and values (mlx-lm's quantized KV cache), dequantized in registers: 3, 4 or 8 bits, head sizes 64 and 128, 1–8 query heads per key head; other shapes run mlx-lm's composition |
| `paged_attention(q, k_cache, v_cache, block_tables, lengths, scale, &options)` | Attention for a batch of sequences of different lengths over a KV cache stored in fixed-size blocks, with the same window and sinks |
| `moe_route(probs, k, normalize)` | A mixture of experts' routing: each row's top-k experts (in `argpartition`'s order) and their probabilities, optionally renormalised |
| `weighted_sum(x, w)` | The experts' outputs weighted and summed over the `k` experts |
| `paged_write(cache, new, slots)` | Writes new keys or values (of one or several sequences, read through their strides) into their blocks, in place when the cache is owned |

The Gated DeltaNet kernels pick mlx-lm's packed kernel where it applies: key head size 128, value head size a multiple of 8, float32 gates and state. `MLX_GDN_PACKED=0` keeps every shape on the generic kernel, as in mlx-lm, so the two paths can be compared in one build.

With finite inputs and no attention sinks, fully masked rows return zeros on CPU and Metal for both Boolean and additive masks. Tiled attention backward reconstructs FP16 and BF16 scores in FP32. It also retains FP16 score derivatives in FP32 through the query and key reductions. [Attention timings and memory](@/docs/benchmarks.md#attention-gradients)

Use `plan_attention` to estimate scratch memory from the input shapes. `max_score_bytes` limits each score-sized intermediate. Total scratch can be larger because query blocks, masks and softmax buffers can coexist. Blocked attention also retains outputs until concatenation.

Metal uses vector kernels for short queries, split-K for long decode contexts and tiled or composed attention for prefill. Sliding windows skip keys outside the window. With 2 to 8 causal queries, each row matches the bits of decoding that row alone.

```rust
use nuvec::DType;
use nuvec::fast::{AttentionOptions, plan_attention};

fn main() -> nuvec::Result<()> {
    let opts = AttentionOptions::causal().max_score_bytes(512 << 20);
    let plan = plan_attention(
        &[1, 16, 1024, 256],
        &[1, 2, 33_792, 256],
        &[1, 2, 33_792, 256],
        DType::BF16,
        &opts,
    )?;
    assert!(plan.max_intermediate_bytes <= 512 << 20);
    Ok(())
}
```

## Custom kernels

`MetalKernel` runs your own kernel body, written in Metal Shading Language, the way MLX's `mx.fast.metal_kernel` does. You give a name, the input and output names and the body; nuvec generates the function signature:

```rust
use nuvec::fast::{KernelConfig, MetalKernel, TemplateArg};
use nuvec::prelude::*;

fn main() -> Result<()> {
    if !nuvec::metal::is_available() {
        return Ok(());
    } // needs a Metal GPU
    let n = 1024;
    let x = nuvec::ops::ones([n], DType::F16);

    let scale = MetalKernel::new(
        "scale",
        &["inp"],
        &["out"],
        "uint i = thread_position_in_grid.x;\nout[i] = static_cast<T>(inp[i] * N);",
    );
    let config = KernelConfig {
        grid: [n as usize, 1, 1],
        threadgroup: [256, 1, 1],
        template: vec![
            ("T".into(), TemplateArg::DType(DType::F16)),
            ("N".into(), TemplateArg::Int(3)),
        ],
        ..Default::default()
    };
    let y = scale.call(&[x], &[(&[n], DType::F16)], &config).remove(0);
    assert_eq!(y.astype(DType::F32).sum(..).item::<f32>()?, 3072.0);
    Ok(())
}
```

Signature rules, as in MLX:

- an input is `const device T* name`; a 0-d input is `const constant T& name`;
- `name_shape`, `name_strides` and `name_ndim` are added when the body uses them;
- an output is `device T* name`, or `device atomic<T>* name` with atomic outputs (optionally initialized);
- thread attributes the body mentions (`thread_position_in_grid`, `thread_index_in_simdgroup`, …) become parameters;
- template arguments become `constexpr` values and type aliases; MLX's `bfloat16_t`, `float16_t` and `elem_to_loc` are defined.

Kernels compile once per generated source and run with one thread per grid position. They have no derivative or batching rule of their own: wrap them in `custom_function` to give them one. mlx-lm's own Gated DeltaNet kernel source runs unchanged through `MetalKernel`.

Kernels compile with safe math by default; `.math_mode(MathMode::Relaxed)` or `MathMode::Fast` (MLX's `compile_options={"math_mode": ...}`) trades IEEE special values for speed. `KernelConfig::verbose` prints the generated source when the kernel runs. In Python, `nuvec.fast.metal_kernel` takes MLX's arguments and runs MLX's kernel code unchanged.
