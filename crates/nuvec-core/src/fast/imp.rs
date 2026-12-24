//! The implementation of the fused operations (see [`crate::fast`]): `Result`-returning
//! bodies, kernels' records and fallback graphs.

use crate::indexing::stack;
use crate::kernels::Operand;
use crate::ops::imp::zeros;
use crate::ops::imp::{
    self as ops, add, arange, astype, broadcast_to, cos, divide, equal, exp, expand_dims, less,
    log, max, mean, multiply, reshape, scalar, sin, slice, squeeze, stop_gradient, subtract, sum,
    where_,
};
use crate::primitive::Primitive;

use super::plan::{self, GroupKind, MaskKind, Route, RouteKey, Target};
use crate::{
    Array, Category, DType, Device, DeviceKind, Error, Result, SliceArg, Stream, default_stream,
};

/// A fused operation (see [`crate::fast`]).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum FastOp {
    /// `(x, w)`: `x / sqrt(mean(x²) + eps) · w` over the last axis; `w` is 1-D or a scalar 1.
    RmsNorm {
        /// `f32::to_bits` of epsilon.
        eps: u32,
    },
    /// `(x, r, w)`: `h = x + r` and [`FastOp::RmsNorm`] of `h` (see
    /// [`add_rms_norm`](crate::fast::add_rms_norm)).
    AddRmsNorm {
        /// `f32::to_bits` of epsilon.
        eps: u32,
    },
    /// `(h, x, w[, scale][, w2])`: `s = (h + RmsNorm(x, w)) · scale` and, with `next`,
    /// [`FastOp::RmsNorm`] of `s` with `w2` (see
    /// [`residual_rms_norm`](crate::fast::residual_rms_norm)).
    ResidualRmsNorm {
        /// `f32::to_bits` of the first norm's epsilon.
        eps: u32,
        /// Whether a 0-D scale follows the weight.
        scaled: bool,
        /// `f32::to_bits` of the second norm's epsilon, when there is one.
        next: Option<u32>,
    },
    /// `(x, w, g)`: the gradients of [`FastOp::RmsNorm`] for `x` and `w`.
    RmsNormVjp {
        /// `f32::to_bits` of epsilon.
        eps: u32,
    },
    /// `(x, w, b)`: `(x - mean) / sqrt(var + eps) · w + b` over the last axis; `w` and `b`
    /// are 1-D or the scalars 1 and 0.
    LayerNorm {
        /// `f32::to_bits` of epsilon.
        eps: u32,
    },
    /// `(x, w, b, g)`: the gradients of [`FastOp::LayerNorm`] for `x`, `w` and `b`.
    LayerNormVjp {
        /// `f32::to_bits` of epsilon.
        eps: u32,
    },
    /// `(x, offset[, freqs])`: rotary position embeddings of the first `dims` features.
    Rope {
        /// Rotated features (even).
        dims: usize,
        /// Rotate interleaved pairs instead of the two halves.
        traditional: bool,
        /// `f32::to_bits` of the frequency base (unused with `freqs`).
        base: u32,
        /// `f32::to_bits` of the position scale.
        scale: u32,
        /// Rotate forwards (`false`: the inverse rotation, the gradient).
        forward: bool,
    },
    /// `([cache | pool, slots,] x, w[, positions][, freqs])`:
    /// [`norm_rope`](crate::fast::norm_rope) and [`norm_rope_at`](crate::fast::norm_rope_at):
    /// each `[b, h, l]` row of `x` RMS-normalised (with `eps`) and rotated as
    /// [`FastOp::Rope`] at position `offset + l` (`positions[b] + l` with positions);
    /// written into `cache` at the same positions, into `pool` at `slots[b, l]`, or
    /// returned as a new `[B, H, L, D]` array.
    NormRope {
        /// `f32::to_bits` of epsilon, or no normalisation.
        eps: Option<u32>,
        /// Rotated features (even).
        dims: usize,
        /// Rotate interleaved pairs instead of the two halves.
        traditional: bool,
        /// `f32::to_bits` of the frequency base (unused with `freqs`).
        base: u32,
        /// `f32::to_bits` of the position scale.
        scale: u32,
        /// The position of the first row.
        offset: usize,
        /// Whether the first input is a cache written at the rows' positions (or, with
        /// `paged`, a pool written at their slots).
        cache: bool,
        /// Whether per-row positions (`[B]`, int32) follow the weight.
        positions: bool,
        /// Whether the first inputs are a pool `[blocks, H, block_size, D]` and slots
        /// `[B, L]` (int32; out-of-range slots skipped). Implies `cache`.
        paged: bool,
    },
    /// `(a, b, segments)`: [`segmented_mm`](crate::ops::segmented_mm), `a [M, K]` and `b [K, N]`
    /// of one dtype, `segments [..., 2]` uint32.
    SegmentedMm,
    /// `(a, b[, out_mask][, lhs_mask, rhs_mask])`:
    /// [`block_masked_mm`](crate::ops::block_masked_mm), `a [..., M, K]` and `b [..., K, N]`
    /// of one dtype and batch; the masks `[..., blocks, blocks]` of that batch, boolean or of
    /// the dtype (the operand masks of one type).
    BlockMaskedMm {
        /// The masks' block size: 32 or 64.
        block_size: usize,
        /// Whether an output mask follows `b`.
        out_mask: bool,
        /// Whether the operand masks follow.
        op_mask: bool,
    },
    /// `(x[, global_scale])`: `x` through its floating-point quantization, the values it
    /// represents in `x`'s dtype (MLX's `fp_quantize_dequantize`, `qqmm`'s activations), with
    /// an optional NVFP4 global scale.
    QuantizeDequantize {
        /// The floating-point mode, group size and bits.
        quant: crate::Quant,
    },
    /// `(x)`: [`hadamard_transform`](crate::ops::hadamard_transform) over the last axis.
    Hadamard {
        /// `f32::to_bits` of the scale.
        scale: u32,
    },
    /// `(x, w)`: [`conv_general`](crate::ops::conv_general), `x` `[N, spatial…, C_in]` and `w`
    /// `[C_out, kernel…, C_in / groups]` of one dtype, one to three spatial axes.
    Conv {
        /// Positions between outputs, per spatial axis.
        stride: Vec<usize>,
        /// Zeros before the (dilated) input, per axis; negative amounts crop.
        pad_lo: Vec<isize>,
        /// Zeros after the (dilated) input, per axis; negative amounts crop.
        pad_hi: Vec<isize>,
        /// Positions between taps, per axis.
        kernel_dilation: Vec<usize>,
        /// Positions between input elements (zeros between them), per axis.
        input_dilation: Vec<usize>,
        /// Channel groups.
        groups: usize,
        /// Whether the kernel is reversed (a convolution, not a correlation).
        flip: bool,
    },
    /// `(q, k_codes, k_scales, k_biases, v_codes, v_scales, v_biases[, sinks])`:
    /// [`quantized_attention`](crate::fast::quantized_attention) of one query row per head
    /// (`q` `[B, Hq, 1, D]`) over affine-quantized keys and values (`[B, Hkv, S, ·]`).
    QuantizedAttention {
        /// `f32::to_bits` of the scale.
        scale: u32,
        /// Values per scale and bias.
        group_size: u32,
        /// Bits per value.
        bits: u32,
        /// Whether per-head sinks follow.
        sinks: bool,
    },
    /// Eight-bit affine group-64 KV pages, a per-sequence block table and live lengths.
    PagedQuantizedAttention {
        /// `f32::to_bits` of the score scale.
        scale: u32,
    },
    /// `(q, k_cache, v_cache, block_tables, lengths[, sinks])`:
    /// [`paged_attention`](crate::fast::paged_attention).
    PagedAttention {
        /// `f32::to_bits` of the score scale.
        scale: u32,
        /// A sliding window of this many keys (0: none).
        window: u32,
        /// Whether per-head attention sinks (`[Hq]`) are the last input.
        sinks: bool,
    },
    /// `(cache, new, slots)`: [`paged_write`](crate::fast::paged_write).
    PagedWrite,
    /// `(probs)`: [`moe_route`](crate::fast::moe_route): the indices (uint32) of the `k`
    /// largest probabilities along the last axis in the stable ascending order (as
    /// `argpartition`), and those probabilities, divided by their sum if `normalize`.
    MoeRoute {
        /// Experts per row.
        k: usize,
        /// Whether the scores are divided by their sum.
        normalize: bool,
    },
    /// `(x, w)`: [`weighted_sum`](crate::fast::weighted_sum): `x` (`[..., k, D]`) times `w`
    /// (`[..., k]`), summed over `k`.
    WeightedSum,
    /// `(x, w, pool, slots)`: [`causal_conv1d_slots`](crate::fast::causal_conv1d_slots): each
    /// sequence's state `pool[slots[b]]` then its new inputs, convolved depthwise (and
    /// `silu`); the outputs and the pool with each slot's last `K − 1` inputs.
    ConvSlots {
        /// Whether `silu` follows the convolution.
        silu: bool,
    },
    /// `(x)`: softmax over the last axis (MLX's `softmax`): accumulated in the input's type,
    /// or with `precise` in float32.
    Softmax {
        /// MLX's `precise`.
        precise: bool,
    },
    /// `(x)`: [`FastOp::Softmax`] (precise) of causally masked scores: row `r` of the second-to-last
    /// axis (a multiple of `rows` long) keeps columns up to `r % rows + L − rows` (`L` the
    /// last axis), the others taken as the dtype's lowest finite value (MLX's blocked
    /// attention mask) and so 0 in the result.
    CausalSoftmax {
        /// Rows per block.
        rows: u32,
    },
    /// `(x)`: `log(sum(exp(x)))` over the last axis, which becomes size 1.
    LogSumExp,
    /// `(logits, targets)`: `logsumexp(logits) - logits[target]` per row, in float32.
    CrossEntropy,
    /// `(logits, targets, loss, g)`: the gradient of [`FastOp::CrossEntropy`] for the logits.
    CrossEntropyVjp,
    /// `(q, k, v[, mask][, sinks])`: scaled dot-product attention (see
    /// [`scaled_dot_product_attention`](crate::fast::scaled_dot_product_attention)).
    Attention {
        /// `f32::to_bits` of the score scale.
        scale: u32,
        /// Causal masking (keys after the query's position, aligned at the end, are hidden).
        causal: bool,
        /// Whether an array mask (bool or additive, `[B, Hq, Lq, Lk]`) is the fourth input.
        mask: bool,
        /// Whether per-head attention sinks (`[Hq]`) are the last input.
        sinks: bool,
        /// A sliding window of this many keys (0: none; needs `causal`).
        window: u32,
        /// The vector kernels' passes over the keys (1 or 2; at most 8 queries), or 0 for
        /// the tiled kernel. Set by the attention plan.
        passes: u8,
        /// Key partitions of the first of two vector passes.
        blocks: u32,
        /// The decode-only grouped-query two-pass kernel (one query, no mask or sinks).
        gqa_kernel: bool,
        /// The one-key-per-step variant of the two-pass kernel.
        tk1: bool,
        /// The tiled kernel also writes each query row's log-sum-exp (a second output,
        /// `[B, Hq, Lq, 1]` float32) for the backward ([`FastOp::AttentionVjp`]), as MLX's
        /// `save_lse` under gradient tracing.
        lse: bool,
    },
    /// `(q, k, v, o, lse, do)`: the attention backward (MLX's `ScaledDotProductAttentionVJP`)
    /// from the forward's output `o` and row log-sum-exp `lse` (float32 `[B, Hq, Lq, 1]`),
    /// as the outputs `(dq, dk, dv)`.
    AttentionVjp {
        /// `f32::to_bits` of the score scale.
        scale: u32,
        /// Later keys are hidden (the queries are the last `Lq` positions).
        causal: bool,
    },
    /// `(q, k, v, g, beta, state)`: the gated delta rule (see
    /// [`gated_delta`](crate::fast::gated_delta)), with the outputs and the final state (or
    /// every step's, [`gated_delta_steps`](crate::fast::gated_delta_steps)).
    GatedDelta {
        /// The state after every step (`[B, T, Hv, Dv, Dk]`) instead of the final one.
        steps: bool,
    },
    /// `(q, k, v, g, beta, pool, slots)`: [`gated_delta_slots`](crate::fast::gated_delta_slots),
    /// with the outputs and the updated pool.
    GatedDeltaSlots,
    /// `(a, b, lhs_indices, rhs_indices[, offsets])`: matrix products of gathered batches
    /// (see [`gather_mm`](crate::ops::gather_mm)), as [`FastOp::GatherQmm`] in full precision.
    GatherMm,
    /// `(x, w, scales[, biases][, global_scale], lhs_indices, rhs_indices[, offsets])`:
    /// quantized matrix products of gathered batches (see
    /// [`gather_qmm`](crate::ops::gather_qmm)); biases for affine only, a global scale
    /// (float32, one per weight batch) for nvfp4 only. The indices are uint32 and broadcast
    /// to the output's batch shape. `offsets` (int32, one per batch of `w`) marks where each
    /// weight batch's rows start when the rows are sorted by it.
    GatherQmm {
        /// The mode, group size and bits.
        quant: crate::Quant,
        /// `x · wᵀ` (else `x · w`).
        transpose: bool,
        /// Whether a global scale is given.
        global_scale: bool,
    },
}

/// The mask of [`scaled_dot_product_attention`](crate::fast::scaled_dot_product_attention).
#[derive(Debug, Clone, Copy, Default)]
#[non_exhaustive]
pub enum AttentionMask<'a> {
    /// Every query attends to every key.
    #[default]
    None,
    /// Query `i` attends to keys `0..=i + Lk - Lq` (the queries are the last `Lq` positions).
    Causal,
    /// A boolean mask (true attends) or an additive mask, broadcastable to
    /// `[B, Hq, Lq, Lk]`.
    Array(&'a Array),
}

fn float(bits: u32) -> f32 {
    f32::from_bits(bits)
}

/// Whether the kernels cover `dtype` on the current stream.
pub(crate) fn on_gpu(dtype: DType, size: usize) -> bool {
    default_stream().device.kind == DeviceKind::Gpu
        && matches!(dtype, DType::F16 | DType::BF16 | DType::F32)
        && size > 0
        && size < u32::MAX as usize
}

/// [`on_gpu`] for a row softmax or log-sum-exp over the last axis (of `axis` elements),
/// whose kernel also takes 2^32 elements and more (64-bit row offsets; one threadgroup of
/// at most 1,024 threads per row).
pub(crate) fn rows_on_gpu(dtype: DType, size: usize, axis: usize) -> bool {
    let axis = axis.max(1);
    on_gpu(dtype, size)
        || (on_gpu(dtype, 1) && axis < i32::MAX as usize && size / axis * 1024 < u32::MAX as usize)
}

/// Records a fused operation if the current stream's device has a kernel for it, otherwise
/// builds its fallback graph.
pub(crate) fn record_or_fallback(op: FastOp, inputs: Vec<Array>) -> Result<Vec<Array>> {
    if op.has_kernel(&inputs) {
        Array::from_op(Primitive::Fast(op), inputs)
    } else {
        op.fallback(&inputs)
    }
}

impl FastOp {
    /// Whether the current stream's device has a kernel for this operation.
    pub(crate) fn has_kernel(&self, inputs: &[Array]) -> bool {
        #[cfg(all(feature = "cuda", target_os = "linux"))]
        if default_stream().device.kind == DeviceKind::Cuda {
            let metas: Vec<&crate::array::Output> = inputs.iter().map(Array::out).collect();
            return self.on_cuda(&metas);
        }
        let x = &inputs[0];
        match self {
            Self::Softmax { .. } | Self::LogSumExp | Self::CausalSoftmax { .. } => {
                rows_on_gpu(x.dtype(), x.size(), x.dims().last().copied().unwrap_or(1))
            }
            // Packed KV codes use the same in-place scatter as floating-point paged caches.
            Self::PagedWrite if x.dtype() == DType::U32 => {
                default_stream().device.kind == DeviceKind::Gpu
                    && (1..u32::MAX as usize).contains(&x.size())
            }
            _ => on_gpu(x.dtype(), x.size()),
        }
    }

    /// Whether a CUDA kernel takes operands of these types and shapes.
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    pub(crate) fn on_cuda(&self, inputs: &[&crate::array::Output]) -> bool {
        let x = inputs[0];
        if matches!(self, Self::PagedWrite) {
            let &[_, _, block, width] = x.shape.as_slice() else {
                return false;
            };
            return block.is_power_of_two() && (width * x.dtype.size()).is_multiple_of(16);
        }
        let float = |d: DType| matches!(d, DType::F32 | DType::BF16 | DType::F16);
        if x.size == 0 || !float(x.dtype) || x.shape.len() > nuvec_gpu::cuda::ptx::MAX_DIMS {
            return false;
        }
        let last = x.shape.last().copied().unwrap_or(1);
        match self {
            Self::RmsNorm { .. } | Self::AddRmsNorm { .. } => {
                inputs.iter().all(|a| a.dtype == x.dtype)
            }
            Self::Softmax { .. } => last <= 1024,
            Self::MoeRoute { .. } | Self::WeightedSum => true,
            // One position for all rows.
            Self::Rope {
                forward: true,
                dims,
                ..
            } => {
                inputs[1].dtype == DType::I32
                    && inputs[1].size == 1
                    && last == *dims
                    && inputs.get(2).is_none_or(|f| f.dtype == DType::F32)
            }
            // Whole heads rotated in halves, at one position.
            Self::NormRope {
                dims,
                traditional: false,
                cache,
                positions,
                paged,
                ..
            } => {
                // `[cache | pool, slots,] x, w[, positions][, freqs]`.
                let first = usize::from(*cache) + usize::from(*paged);
                let (x, w) = (inputs[first], inputs[first + 1]);
                let freqs = inputs.get(first + 2 + usize::from(*positions));
                [inputs[0], w].iter().all(|a| a.dtype == x.dtype)
                    && freqs.is_none_or(|f| f.dtype == DType::F32)
                    && (!paged || inputs[0].shape[2].is_power_of_two())
                    && x.size > 0
                    && x.shape[3] == *dims
                    && dims.is_multiple_of(64)
                    && *dims <= 256
            }
            Self::GatherQmm {
                quant,
                transpose: true,
                global_scale: false,
            } => {
                let vectors = x.shape.len() >= 2 && x.shape[x.shape.len() - 2] == 1;
                vectors && crate::quantized::cuda_format(*quant).is_some()
            }
            Self::PagedAttention { .. } => {
                matches!(last, 64 | 128 | 256)
                    && inputs[1].shape[2].is_power_of_two()
                    && inputs[3].size > 0
                    && x.size > 0
            }
            Self::Attention {
                causal,
                mask: false,
                passes: 0,
                lse: false,
                ..
            } => plan::cuda_kernel(
                x.dtype,
                [&x.shape, &inputs[1].shape, &inputs[2].shape],
                *causal,
            ),
            _ => false,
        }
    }
}

fn one(op: FastOp, inputs: Vec<Array>) -> Result<Array> {
    Ok(record_or_fallback(op, inputs)?.swap_remove(0))
}

fn floating(op: &'static str, dtype: DType) -> Result<()> {
    match dtype.category() {
        Category::Float => Ok(()),
        _ => Err(Error::unsupported_dtype(op, dtype)),
    }
}

/// A 1-D parameter of the last axis's size.
fn check_param(op: &'static str, what: &str, p: &Array, x: &Array) -> Result<()> {
    if p.ndim() != 1 || p.size() != x.dims()[x.ndim() - 1] {
        return Err(Error::InvalidArgument(format!(
            "{op}: {what} must be 1-D with {} elements, got shape {:?}",
            x.dims()[x.ndim() - 1],
            p.dims()
        )));
    }
    Ok(())
}

/// The body of [`crate::fast::rms_norm`].
pub(crate) fn rms_norm(x: &Array, weight: Option<&Array>, eps: f32) -> Result<Array> {
    if x.ndim() == 0 {
        return Err(Error::InvalidArgument(
            "rms_norm: the input needs at least one dimension".into(),
        ));
    }
    let dtype = match weight {
        Some(w) => {
            check_param("rms_norm", "weight", w, x)?;
            crate::promote_types(x.dtype(), w.dtype())
        }
        None => x.dtype(),
    };
    floating("rms_norm", dtype)?;
    let w = match weight {
        Some(w) => astype(w, dtype)?,
        None => scalar(1.0, dtype)?,
    };
    let op = FastOp::RmsNorm { eps: eps.to_bits() };
    one(op, vec![astype(x, dtype)?, w])
}

/// The body of [`crate::fast::add_rms_norm`].
pub(crate) fn add_rms_norm(
    x: &Array,
    residual: &Array,
    weight: Option<&Array>,
    eps: f32,
) -> Result<(Array, Array)> {
    let dtype = crate::promote_types(x.dtype(), residual.dtype());
    let fused = x.dims() == residual.dims()
        && x.ndim() > 0
        && dtype.category() == Category::Float
        && weight.is_none_or(|w| {
            w.slot_error().is_none()
                && w.ndim() == 1
                && w.size() == x.dims()[x.ndim() - 1]
                && crate::promote_types(dtype, w.dtype()) == dtype
        });
    if !fused {
        let h = add(x, residual)?;
        let y = rms_norm(&h, weight, eps)?;
        return Ok((h, y));
    }
    let w = match weight {
        Some(w) => astype(w, dtype)?,
        None => scalar(1.0, dtype)?,
    };
    let op = FastOp::AddRmsNorm { eps: eps.to_bits() };
    let mut out = record_or_fallback(op, vec![astype(x, dtype)?, astype(residual, dtype)?, w])?;
    let y = out.pop().expect("two outputs");
    Ok((out.pop().expect("two outputs"), y))
}

/// The body of [`crate::fast::residual_rms_norm`].
pub(crate) fn residual_rms_norm(
    h: &Array,
    x: &Array,
    (weight, eps): (&Array, f32),
    scale: Option<&Array>,
    next: Option<(&Array, f32)>,
) -> Result<(Array, Option<Array>)> {
    let dtype = h.dtype();
    let weight_fits = |w: &Array| {
        w.slot_error().is_none()
            && w.dtype() == dtype
            && w.ndim() == 1
            && Some(&w.size()) == h.dims().last()
    };
    let fused = h.ndim() > 0
        && h.dims() == x.dims()
        && x.dtype() == dtype
        && dtype.category() == Category::Float
        && weight_fits(weight)
        && scale.is_none_or(|s| s.slot_error().is_none() && s.dtype() == dtype && s.size() == 1)
        && next.is_none_or(|(w, _)| weight_fits(w));
    if !fused {
        // The composition, with MLX's promotion (which also reports invalid arguments).
        let mut s = add(h, &rms_norm(x, Some(weight), eps)?)?;
        if let Some(scale) = scale {
            s = multiply(&s, scale)?;
        }
        let n = next.map(|(w, e)| rms_norm(&s, Some(w), e)).transpose()?;
        return Ok((s, n));
    }
    let mut inputs = vec![h.clone(), x.clone(), weight.clone()];
    if let Some(scale) = scale {
        inputs.push(reshape(scale, &[])?);
    }
    if let Some((w, _)) = next {
        inputs.push(w.clone());
    }
    let op = FastOp::ResidualRmsNorm {
        eps: eps.to_bits(),
        scaled: scale.is_some(),
        next: next.map(|(_, e)| e.to_bits()),
    };
    let mut out = record_or_fallback(op, inputs)?.into_iter();
    let s = out.next().expect("the sum");
    Ok((s, out.next()))
}

/// The body of [`crate::fast::layer_norm`].
pub(crate) fn layer_norm(
    x: &Array,
    weight: Option<&Array>,
    bias: Option<&Array>,
    eps: f32,
) -> Result<Array> {
    if x.ndim() == 0 {
        return Err(Error::InvalidArgument(
            "layer_norm: the input needs at least one dimension".into(),
        ));
    }
    let mut dtype = x.dtype();
    for (p, what) in [(weight, "weight"), (bias, "bias")] {
        if let Some(p) = p {
            check_param("layer_norm", what, p, x)?;
            dtype = crate::promote_types(dtype, p.dtype());
        }
    }
    floating("layer_norm", dtype)?;
    let w = match weight {
        Some(w) => astype(w, dtype)?,
        None => scalar(1.0, dtype)?,
    };
    let b = match bias {
        Some(b) => astype(b, dtype)?,
        None => scalar(0.0, dtype)?,
    };
    let op = FastOp::LayerNorm { eps: eps.to_bits() };
    one(op, vec![astype(x, dtype)?, w, b])
}

/// The body of [`crate::fast::rope`].
pub(crate) fn rope(
    x: &Array,
    dims: usize,
    traditional: bool,
    base: Option<f32>,
    scale: f32,
    offset: &Array,
    freqs: Option<&Array>,
) -> Result<Array> {
    let invalid = |msg: String| Err(Error::InvalidArgument(format!("rope: {msg}")));
    if x.ndim() < 3 {
        return invalid(format!(
            "the input needs at least 3 dimensions, got {:?}",
            x.dims()
        ));
    }
    floating("rope", x.dtype())?;
    if offset.ndim() > 1 || (offset.size() != 1 && offset.size() != x.dims()[0]) {
        return invalid(format!(
            "offset must be a scalar or have {} elements, got shape {:?}",
            x.dims()[0],
            offset.dims()
        ));
    }
    if !matches!(
        offset.dtype().category(),
        Category::Signed | Category::Unsigned
    ) {
        return invalid(format!("offset must be an integer, got {}", offset.dtype()));
    }
    if dims == 0 || !dims.is_multiple_of(2) || dims > x.dims()[x.ndim() - 1] {
        return invalid(format!(
            "dims must be even, positive and at most {}, got {dims}",
            x.dims()[x.ndim() - 1]
        ));
    }
    let offset = match offset.dtype().size() {
        4 => offset.clone(),
        _ => astype(offset, DType::I32)?,
    };
    let mut inputs = vec![x.clone(), offset];
    let base = match (base, freqs) {
        (Some(b), None) => b,
        (None, Some(f)) => {
            if f.ndim() != 1 || f.size() != dims / 2 {
                return invalid(format!(
                    "freqs must be 1-D with {} elements, got shape {:?}",
                    dims / 2,
                    f.dims()
                ));
            }
            inputs.push(astype(f, DType::F32)?);
            1.0
        }
        _ => return invalid("exactly one of base and freqs must be given".into()),
    };
    let op = FastOp::Rope {
        dims,
        traditional,
        base: base.to_bits(),
        scale: scale.to_bits(),
        forward: true,
    };
    one(op, inputs)
}

/// The body of [`crate::fast::cross_entropy`].
pub(crate) fn cross_entropy(logits: &Array, targets: &Array) -> Result<Array> {
    if logits.ndim() == 0 || targets.dims() != &logits.dims()[..logits.ndim() - 1] {
        return Err(Error::InvalidArgument(format!(
            "cross_entropy: targets of shape {:?} do not match logits of shape {:?}",
            targets.dims(),
            logits.dims()
        )));
    }
    floating("cross_entropy", logits.dtype())?;
    if !matches!(
        targets.dtype().category(),
        Category::Signed | Category::Unsigned
    ) {
        return Err(Error::InvalidArgument(format!(
            "cross_entropy: targets must be integer class indices, got {}",
            targets.dtype()
        )));
    }
    one(
        FastOp::CrossEntropy,
        vec![logits.clone(), astype(targets, DType::I32)?],
    )
}

/// Records a `SliceUpdate` of `base`'s last axis at `start, start + step, …` (`len` values)
/// with `update`.
fn update_last(base: &Array, update: &Array, start: usize, step: isize) -> Result<Array> {
    let n = base.ndim();
    let mut starts = vec![0; n];
    starts[n - 1] = start;
    let mut steps = vec![1; n];
    steps[n - 1] = step;
    let primitive = Primitive::SliceUpdate {
        start: starts,
        step: steps,
        len: update.dims().to_vec(),
    };
    Ok(Array::from_op(primitive, vec![base.clone(), update.clone()])?.swap_remove(0))
}

/// The last axis of `x` from `start` in steps of `step`, `len` values.
fn last(x: &Array, start: usize, step: isize, len: usize) -> Result<Array> {
    let mut args = vec![SliceArg::full(); x.ndim()];
    let stop = start as isize + step * len as isize;
    args[x.ndim() - 1] = SliceArg::new(Some(start as isize), Some(stop), step);
    slice(x, &args)
}

/// `1 / sqrt(x)`.
fn rsqrt(x: &Array) -> Result<Array> {
    crate::ops::imp::rsqrt(x)
}

/// `softmax` over the last axis from ordinary operations, in float32 for half types
/// (float64 stays float64).
fn softmax_graph(x: &Array, precise: bool) -> Result<Array> {
    let xf = if !precise || matches!(x.dtype(), DType::F32 | DType::F64) {
        x.clone()
    } else {
        astype(x, DType::F32)?
    };
    let m = stop_gradient(&max(&xf, &[-1], true)?)?;
    let e = exp(&subtract(&xf, &m)?)?;
    astype(&divide(&e, sum(&e, &[-1], true)?)?, x.dtype())
}

/// `x` (`[.., R, L]`) with the columns past `r % rows + L − rows` of each row `r` set to the
/// dtype's lowest finite value ([`FastOp::CausalSoftmax`]'s mask).
fn causal_masked(x: &Array, rows: usize) -> Result<Array> {
    let d = x.dims();
    let (r, l) = (d[d.len() - 2], d[d.len() - 1]);
    let i = |n: usize| n as isize;
    // One block's `[rows, L]` mask, repeated down the `R` rows.
    let row = arange((l - rows) as f64, l as f64, 1.0, DType::I32)?;
    let col = arange(0.0, l as f64, 1.0, DType::I32)?;
    let seen = crate::ops::imp::greater_equal(&expand_dims(&row, 1)?, &expand_dims(&col, 0)?)?;
    let seen = broadcast_to(&expand_dims(&seen, 0)?, &[r / rows, rows, l])?;
    let seen = reshape(&seen, &[i(r), i(l)])?;
    where_(&seen, x, lowest_finite(x.dtype()))
}

/// The dtype's lowest finite value (as a float).
fn lowest_finite(dtype: DType) -> f64 {
    match dtype {
        DType::F16 => f64::from(crate::f16::MIN),
        DType::BF16 => f64::from(crate::bf16::MIN),
        DType::F64 => f64::MIN,
        _ => f64::from(f32::MIN),
    }
}

/// `log(sum(exp(x)))` over the last axis (kept), from ordinary operations.
fn logsumexp_graph(x: &Array) -> Result<Array> {
    let m = stop_gradient(&max(x, &[-1], true)?)?;
    let out = add(log(&sum(&exp(&subtract(x, &m)?)?, &[-1], true)?)?, &m)?;
    where_(equal(&ops::abs(&m)?, f64::INFINITY)?, &m, &out)
}

/// `[..., C]` one-hot rows of the (non-negative) class indices `y`, in `dtype`.
fn one_hot(y: &Array, classes: usize, dtype: DType) -> Result<Array> {
    let positions = arange(0.0, classes as f64, 1.0, y.dtype())?;
    equal(&expand_dims(y, -1)?, &positions)?.try_astype(dtype)
}

/// Class indices with negative values counted from the end.
fn wrap(y: &Array, classes: usize) -> Result<Array> {
    where_(less(y, 0)?, add(y, classes as f64)?, y)
}

impl FastOp {
    /// A [`FastOp::Conv`]'s parameters.
    fn conv(&self) -> Option<crate::conv::Conv> {
        match self {
            Self::Conv {
                stride,
                pad_lo,
                pad_hi,
                kernel_dilation,
                input_dilation,
                groups,
                flip,
            } => Some(crate::conv::Conv {
                stride: stride.clone(),
                pad_lo: pad_lo.clone(),
                pad_hi: pad_hi.clone(),
                kernel_dilation: kernel_dilation.clone(),
                input_dilation: input_dilation.clone(),
                groups: *groups,
                flip: *flip,
            }),
            _ => None,
        }
    }

    pub(crate) fn name(&self) -> &'static str {
        match self {
            Self::RmsNorm { .. } => "rms_norm",
            Self::AddRmsNorm { .. } => "add_rms_norm",
            Self::ResidualRmsNorm { .. } => "residual_rms_norm",
            Self::RmsNormVjp { .. } => "rms_norm_vjp",
            Self::LayerNorm { .. } => "layer_norm",
            Self::LayerNormVjp { .. } => "layer_norm_vjp",
            Self::Rope { .. } => "rope",
            Self::NormRope { .. } => "norm_rope",
            Self::Conv { .. } => "conv",
            Self::Hadamard { .. } => "hadamard_transform",
            Self::SegmentedMm => "segmented_mm",
            Self::BlockMaskedMm { .. } => "block_masked_mm",
            Self::QuantizeDequantize { .. } => "quantize_dequantize",
            Self::PagedAttention { .. } => "paged_attention",
            Self::QuantizedAttention { .. } => "quantized_attention",
            Self::PagedQuantizedAttention { .. } => "paged_quantized_attention",
            Self::PagedWrite => "paged_write",
            Self::MoeRoute { .. } => "moe_route",
            Self::WeightedSum => "weighted_sum",
            Self::ConvSlots { .. } => "causal_conv1d_slots",
            Self::Softmax { precise: false } => "softmax",
            Self::Softmax { precise: true } => "softmax_precise",
            Self::CausalSoftmax { .. } => "causal_softmax",
            Self::LogSumExp => "logsumexp",
            Self::CrossEntropy => "cross_entropy",
            Self::CrossEntropyVjp => "cross_entropy_vjp",
            Self::Attention { .. } => "scaled_dot_product_attention",
            Self::AttentionVjp { .. } => "scaled_dot_product_attention_vjp",
            Self::GatedDelta { .. } | Self::GatedDeltaSlots => "gated_delta",
            Self::GatherQmm { .. } => "gather_qmm",
            Self::GatherMm => "gather_mm",
        }
    }

    /// `(dtype, shape)` per output, after checking the input count.
    pub(crate) fn outputs(&self, inputs: &[Array]) -> Result<Vec<(DType, Vec<usize>)>> {
        let arity = match self {
            Self::Softmax { .. }
            | Self::CausalSoftmax { .. }
            | Self::LogSumExp
            | Self::Hadamard { .. }
            | Self::MoeRoute { .. } => 1,
            Self::WeightedSum => 2,
            Self::ResidualRmsNorm { scaled, next, .. } => {
                3 + usize::from(*scaled) + usize::from(next.is_some())
            }
            Self::RmsNorm { .. } | Self::CrossEntropy | Self::Conv { .. } => 2,
            Self::SegmentedMm => 3,
            Self::BlockMaskedMm {
                out_mask, op_mask, ..
            } => 2 + usize::from(*out_mask) + 2 * usize::from(*op_mask),
            Self::QuantizeDequantize { .. } => inputs.len().clamp(1, 2),
            Self::PagedAttention { sinks, .. } => 5 + usize::from(*sinks),
            Self::QuantizedAttention { sinks, .. } => 7 + usize::from(*sinks),
            Self::PagedQuantizedAttention { .. } => 9,
            Self::PagedWrite => 3,
            Self::ConvSlots { .. } => 4,
            Self::AddRmsNorm { .. } | Self::RmsNormVjp { .. } | Self::LayerNorm { .. } => 3,
            Self::LayerNormVjp { .. } | Self::CrossEntropyVjp => 4,
            Self::Rope { .. } => inputs.len().clamp(2, 3),
            Self::NormRope {
                cache,
                positions,
                paged,
                ..
            } => {
                let n = 2 + usize::from(*cache) + usize::from(*paged) + usize::from(*positions);
                inputs.len().clamp(n, n + 1)
            }
            Self::Attention { mask, sinks, .. } => 3 + usize::from(*mask) + usize::from(*sinks),
            Self::AttentionVjp { .. } => 6,
            Self::GatedDelta { .. } => 6,
            Self::GatedDeltaSlots => 7,
            Self::GatherQmm {
                quant,
                global_scale,
                ..
            } => {
                let n = crate::quantized::GatherOperands::arity(quant.mode, *global_scale);
                inputs.len().clamp(n, n + 1)
            }
            Self::GatherMm => inputs.len().clamp(4, 5),
        };
        if inputs.len() != arity || inputs[0].ndim() == 0 {
            return Err(Error::InvalidArgument(format!(
                "{}: {arity} inputs expected, got {}",
                self.name(),
                inputs.len()
            )));
        }
        self.check(inputs)?;
        let x = &inputs[0];
        let like = |a: &Array| (a.dtype(), a.dims().to_vec());
        Ok(match self {
            Self::RmsNorm { .. }
            | Self::LayerNorm { .. }
            | Self::Rope { .. }
            | Self::NormRope { .. }
            | Self::Softmax { .. }
            | Self::CausalSoftmax { .. } => {
                vec![like(x)]
            }
            Self::LogSumExp => {
                let mut shape = x.dims().to_vec();
                *shape.last_mut().expect("1-D") = 1;
                vec![(x.dtype(), shape)]
            }
            Self::AddRmsNorm { .. } => vec![like(x), like(x)],
            Self::ResidualRmsNorm { next, .. } => match next {
                Some(_) => vec![like(x), like(x)],
                None => vec![like(x)],
            },
            Self::PagedAttention { .. }
            | Self::PagedQuantizedAttention { .. }
            | Self::PagedWrite
            | Self::QuantizedAttention { .. } => {
                vec![like(x)]
            }
            Self::MoeRoute { k, .. } => {
                let mut shape = x.dims().to_vec();
                *shape.last_mut().expect("1-D") = *k;
                vec![(DType::U32, shape.clone()), (x.dtype(), shape)]
            }
            Self::WeightedSum => {
                let mut shape = x.dims().to_vec();
                shape.remove(x.ndim() - 2);
                vec![(x.dtype(), shape)]
            }
            Self::ConvSlots { .. } => vec![like(x), like(&inputs[2])],
            Self::Hadamard { .. } => vec![like(x)],
            Self::QuantizeDequantize { .. } => vec![like(x)],
            Self::BlockMaskedMm { .. } => {
                let mut shape = x.dims().to_vec();
                *shape.last_mut().expect("a matrix") =
                    inputs[1].dims().last().copied().unwrap_or(0);
                vec![(x.dtype(), shape)]
            }
            Self::SegmentedMm => {
                let s = inputs[2].dims();
                let mut shape = s[..s.len() - 1].to_vec();
                shape.extend([x.dims()[0], inputs[1].dims()[1]]);
                vec![(x.dtype(), shape)]
            }
            Self::Conv { .. } => {
                let conv = self.conv().expect("a convolution");
                let mut shape = vec![x.dims()[0]];
                shape.extend(crate::conv::out_dims(x.dims(), inputs[1].dims(), &conv));
                shape.push(inputs[1].dims()[0]);
                vec![(x.dtype(), shape)]
            }
            Self::RmsNormVjp { .. } => vec![like(x), like(&inputs[1])],
            Self::LayerNormVjp { .. } => vec![like(x), like(&inputs[1]), like(&inputs[2])],
            Self::CrossEntropy => vec![(DType::F32, inputs[1].dims().to_vec())],
            Self::CrossEntropyVjp => vec![like(x)],
            Self::AttentionVjp { .. } => vec![like(x), like(&inputs[1]), like(&inputs[2])],
            Self::Attention { lse, .. } => {
                let mut shape = x.dims().to_vec();
                shape[3] = inputs[2].dims()[3];
                let mut out = vec![(x.dtype(), shape)];
                if *lse {
                    let d = x.dims();
                    out.push((DType::F32, vec![d[0], d[1], d[2], 1]));
                }
                out
            }
            Self::GatedDeltaSlots => {
                vec![(x.dtype(), inputs[2].dims().to_vec()), like(&inputs[5])]
            }
            Self::GatedDelta { steps } => {
                let state = match steps {
                    false => inputs[5].dims().to_vec(),
                    true => {
                        let mut shape = inputs[5].dims().to_vec();
                        shape.insert(1, x.dims()[1]);
                        shape
                    }
                };
                vec![
                    (x.dtype(), inputs[2].dims().to_vec()),
                    (inputs[5].dtype(), state),
                ]
            }
            Self::GatherMm => {
                let b = inputs[1].dims();
                let mut shape = inputs[2].dims().to_vec();
                shape.extend([x.dims()[x.ndim() - 2], b[b.len() - 1]]);
                vec![(x.dtype(), shape)]
            }
            Self::GatherQmm {
                quant,
                transpose,
                global_scale,
            } => {
                let ops =
                    crate::quantized::GatherOperands::split(inputs, quant.mode, *global_scale);
                let w = inputs[1].dims();
                let n = match transpose {
                    true => w[w.len() - 2],
                    false => w[w.len() - 1] * 32 / quant.bits.max(1) as usize,
                };
                let mut shape = ops.lhs.dims().to_vec();
                shape.extend([x.dims()[x.ndim() - 2], n]);
                vec![(x.dtype(), shape)]
            }
        })
    }

    /// Validates the inputs of a recorded fast operation (the input count is checked
    /// already): what the public functions check before they record one, including the
    /// conditions under which they choose the kernel, so that a primitive built directly
    /// (`Array::from_primitive`) is either rejected or one the kernels and fallbacks take.
    fn check(&self, inputs: &[Array]) -> Result<()> {
        let name = self.name();
        let invalid = |msg: String| Err(Error::InvalidArgument(format!("{name}: {msg}")));
        let x = &inputs[0];
        let kernel_float = |a: &Array| matches!(a.dtype(), DType::F16 | DType::BF16 | DType::F32);
        let integer = |a: &Array| matches!(a.dtype(), DType::I32 | DType::U32);
        let last = |a: &Array| a.dims().last().copied().unwrap_or(0);
        // A scalar or a 1-D parameter of the last axis's size, in `x`'s dtype.
        let param = |p: &Array| {
            p.dtype() == x.dtype() && (p.ndim() == 0 || (p.ndim() == 1 && p.size() == last(x)))
        };
        let like = |a: &Array| a.dtype() == x.dtype() && a.dims() == x.dims();
        let packed_codes = *self == Self::PagedWrite && x.dtype() == DType::U32;
        if !(kernel_float(x) || packed_codes) {
            return Err(Error::unsupported_dtype(name, x.dtype()));
        }
        let rotation = |dims: usize, x: &Array, freqs: Option<&Array>| {
            let d = last(x);
            dims > 0
                && dims.is_multiple_of(2)
                && dims <= d
                && freqs.is_none_or(|f| {
                    f.dtype() == DType::F32 && f.ndim() == 1 && f.size() == dims / 2
                })
        };
        let ok = match self {
            Self::RmsNorm { .. } | Self::LayerNorm { .. } => inputs[1..].iter().all(param),
            Self::AddRmsNorm { .. } => like(&inputs[1]) && param(&inputs[2]),
            Self::ResidualRmsNorm { scaled, .. } => {
                let scale_fits = !scaled || {
                    let s = &inputs[3];
                    s.dtype() == x.dtype() && s.ndim() == 0
                };
                like(&inputs[1]) && inputs[2..].iter().all(param) && scale_fits
            }
            Self::RmsNormVjp { .. } => param(&inputs[1]) && like(&inputs[2]),
            Self::LayerNormVjp { .. } => param(&inputs[1]) && param(&inputs[2]) && like(&inputs[3]),
            Self::Softmax { .. } | Self::LogSumExp => true,
            Self::CausalSoftmax { rows } => {
                let d = x.dims();
                let (r, l) = (*rows as usize, d[d.len() - 1]);
                d.len() >= 2 && r > 0 && r <= l && d[d.len() - 2].is_multiple_of(r)
            }
            Self::Rope { dims, .. } => {
                let offset = &inputs[1];
                x.ndim() >= 3
                    && integer(offset)
                    && offset.ndim() <= 1
                    && (offset.size() == 1 || offset.size() == x.dims()[0])
                    && rotation(*dims, x, inputs.get(2))
            }
            Self::NormRope {
                eps,
                dims,
                offset,
                cache,
                positions,
                paged,
                ..
            } => {
                let at = usize::from(*cache) + usize::from(*paged);
                let (y, w) = (&inputs[at], &inputs[at + 1]);
                let s = y.dims();
                let Some(end) = offset.checked_add(s.get(2).copied().unwrap_or(0)) else {
                    return invalid(format!("position {offset} overflows"));
                };
                let fits = y.ndim() == 4
                    && y.dtype() == x.dtype()
                    && s[3] <= NORM_ROPE_MAX
                    && end <= i32::MAX as usize;
                let positions_fit = !positions || {
                    let p = &inputs[at + 2];
                    p.dtype() == DType::I32 && p.dims() == [s[0]] && *offset == 0
                };
                let cache_fits = !cache
                    || (fits
                        && x.ndim() == 4
                        && x.dims()[1] == s[1]
                        && x.dims()[3] == s[3]
                        && match paged {
                            true => {
                                let slots = &inputs[1];
                                slots.dtype() == DType::I32 && slots.dims() == [s[0], s[2]]
                            }
                            false => x.dims()[0] == s[0] && x.dims()[2] >= end,
                        });
                let paged_fits = !paged || *cache;
                let weight = || {
                    w.dtype() == x.dtype()
                        && match eps {
                            Some(_) => w.ndim() == 1 && w.size() == s[3],
                            None => w.ndim() == 0,
                        }
                };
                fits && positions_fit
                    && cache_fits
                    && paged_fits
                    && weight()
                    && rotation(*dims, y, inputs.get(at + 2 + usize::from(*positions)))
            }
            Self::Hadamard { .. } => {
                crate::hadamard::decompose(last(x)).is_ok() && x.size() <= u32::MAX as usize
            }
            Self::QuantizeDequantize { quant } => {
                let gs = quant.group_size as usize;
                let scale_ok = inputs.get(1).is_none_or(|g| {
                    quant.mode == crate::QuantMode::Nvfp4
                        && g.size() == 1
                        && g.dtype() == DType::F32
                });
                quant.mode != crate::QuantMode::Affine
                    && kernel_float(x)
                    && x.ndim() >= 1
                    && gs > 0
                    && last(x) % gs == 0
                    && scale_ok
            }
            Self::BlockMaskedMm {
                block_size,
                out_mask,
                op_mask,
            } => {
                let (b, nd) = (&inputs[1], x.ndim());
                let fits = |a: &Array| a.size() <= i32::MAX as usize;
                let shaped = nd >= 2
                    && b.ndim() == nd
                    && b.dtype() == x.dtype()
                    && x.dims()[..nd - 2] == b.dims()[..nd - 2]
                    && x.dims()[nd - 1] == b.dims()[nd - 2]
                    && fits(x)
                    && fits(b);
                if !shaped || !matches!(block_size, 32 | 64) || !(*out_mask || *op_mask) {
                    return invalid(format!(
                        "operands {:?} and {:?} with block size {block_size}",
                        x.dims(),
                        b.dims()
                    ));
                }
                let (m, k, n) = (x.dims()[nd - 2], x.dims()[nd - 1], b.dims()[nd - 1]);
                let blocks = |v: usize| v.div_ceil(*block_size);
                let mask = |a: &Array, rows: usize, cols: usize| {
                    a.ndim() == nd
                        && a.dims()[..nd - 2] == x.dims()[..nd - 2]
                        && a.dims()[nd - 2..] == [blocks(rows), blocks(cols)]
                        && (a.dtype() == DType::Bool || a.dtype() == x.dtype())
                };
                let mut at = 2;
                let out_fits = !*out_mask || mask(&inputs[2], m, n);
                at += usize::from(*out_mask);
                let op_fits = !*op_mask
                    || (mask(&inputs[at], m, k)
                        && mask(&inputs[at + 1], k, n)
                        && inputs[at].dtype() == inputs[at + 1].dtype());
                out_fits && op_fits
            }
            Self::SegmentedMm => {
                let (b, s) = (&inputs[1], &inputs[2]);
                x.ndim() == 2
                    && b.ndim() == 2
                    && b.dtype() == x.dtype()
                    && x.dims()[1] == b.dims()[0]
                    && s.dtype() == DType::U32
                    && s.dims().last() == Some(&2)
                    && x.size().max(b.size()) <= i32::MAX as usize
                    && (s.size() / 2).saturating_mul(x.dims()[0] * b.dims()[1]) <= i32::MAX as usize
            }
            Self::Conv { .. } => {
                let w = &inputs[1];
                let conv = self.conv().expect("a convolution");
                let d = conv.stride.len();
                let fits = |v: usize| i32::try_from(v).is_ok();
                (1..=3).contains(&d)
                    && w.dtype() == x.dtype()
                    && x.size() <= i32::MAX as usize
                    && w.size() <= i32::MAX as usize
                    && conv
                        .stride
                        .iter()
                        .chain(&conv.kernel_dilation)
                        .all(|&v| fits(v))
                    && conv
                        .pad_lo
                        .iter()
                        .chain(&conv.pad_hi)
                        .all(|&v| i32::try_from(v).is_ok())
                    && crate::conv::valid(x, w, &conv)
                    && crate::conv::out_dims(x.dims(), w.dims(), &conv)
                        .iter()
                        .chain([&x.dims()[0], &w.dims()[0]])
                        .try_fold(1usize, |p, &v| p.checked_mul(v))
                        .is_some_and(fits)
            }
            Self::PagedQuantizedAttention { .. } => paged_quantized_fits(inputs),
            Self::QuantizedAttention {
                group_size,
                bits,
                sinks,
                ..
            } => quantized_attention_fits(inputs, *group_size as usize, *bits as usize, *sinks),
            Self::PagedAttention { sinks, .. } => {
                let [q, k, v, tables, lengths] = &inputs[..5] else {
                    unreachable!("five inputs")
                };
                let sinks_ok = !sinks || {
                    let s = &inputs[5];
                    s.ndim() == 1 && Some(&s.size()) == q.dims().get(1) && s.dtype() == q.dtype()
                };
                let (b, hq, d) = (q.dims().first(), q.dims().get(1), q.dims().get(3));
                q.ndim() == 4
                    && k.ndim() == 4
                    && k.dims() == v.dims()
                    && k.dtype() == q.dtype()
                    && v.dtype() == q.dtype()
                    && Some(&k.dims()[3]) == d
                    && k.dims()[1] > 0
                    && hq.is_some_and(|h| h % k.dims()[1] == 0)
                    && matches!(d, Some(64 | 128 | 256 | 512))
                    && sinks_ok
                    && k.dims()[2].is_power_of_two()
                    && k.size() < u32::MAX as usize
                    && tables.ndim() == 2
                    && tables.dims().first() == b
                    && tables.dtype() == DType::I32
                    && lengths.ndim() == 1
                    && lengths.dims().first() == b
                    && lengths.dtype() == DType::I32
            }
            Self::MoeRoute { k, .. } => {
                x.dtype().category() == Category::Float && (1..=x.dims()[x.ndim() - 1]).contains(k)
            }
            Self::ConvSlots { .. } => {
                let [_, w, pool, slots] = inputs else {
                    unreachable!("four inputs")
                };
                let k = w.dims().get(1).copied().unwrap_or(0);
                x.ndim() == 3
                    && x.dtype().category() == Category::Float
                    && w.ndim() == 3
                    && w.dims()[0] == x.dims()[2]
                    && w.dims()[2] == 1
                    && k >= 1
                    && pool.ndim() == 3
                    && pool.dims()[1] == k - 1
                    && pool.dims()[2] == x.dims()[2]
                    && slots.dims() == [x.dims()[0]]
                    && slots.dtype() == DType::I32
                    && w.dtype() == x.dtype()
                    && pool.dtype() == x.dtype()
            }
            Self::WeightedSum => {
                let w = &inputs[1];
                x.ndim() >= 2
                    && x.dtype().category() == Category::Float
                    && w.dtype() == x.dtype()
                    && w.dims() == &x.dims()[..x.ndim() - 1]
            }
            Self::PagedWrite => {
                let [cache, new, slots] = inputs else {
                    unreachable!("three inputs")
                };
                let r = new.ndim();
                cache.ndim() == 4
                    && matches!(r, 3 | 4)
                    && new.dtype() == cache.dtype()
                    && new.dims()[r - 2] == cache.dims()[1]
                    && new.dims()[r - 1] == cache.dims()[3]
                    && slots.dims() == &new.dims()[..r - 2]
                    && slots.dtype() == DType::I32
            }
            Self::CrossEntropy | Self::CrossEntropyVjp => {
                let rows = &x.dims()[..x.ndim() - 1];
                let targets = &inputs[1];
                let rest = inputs[2..]
                    .iter()
                    .all(|a| a.dtype() == DType::F32 && a.dims() == rows);
                targets.dtype() == DType::I32 && targets.dims() == rows && rest
            }
            Self::AttentionVjp { .. } => {
                let (q, k, v, o, lse, dout) = (
                    &inputs[0], &inputs[1], &inputs[2], &inputs[3], &inputs[4], &inputs[5],
                );
                let four = [q, k, v]
                    .iter()
                    .all(|a| a.ndim() == 4 && a.dtype() == q.dtype());
                four && {
                    let (qd, kd, vd) = (q.dims(), k.dims(), v.dims());
                    let od = [qd[0], qd[1], qd[2], vd[3]];
                    kd[0] == qd[0]
                        && kd[1] > 0
                        && qd[1] % kd[1] == 0
                        && kd[3] == qd[3]
                        && vd[..3] == kd[..3]
                        && [o, dout]
                            .iter()
                            .all(|a| a.dims() == od && a.dtype() == q.dtype())
                        && lse.dtype() == DType::F32
                        && lse.dims() == [qd[0], qd[1], qd[2], 1]
                }
            }
            Self::Attention {
                mask,
                sinks,
                lse,
                passes,
                window,
                ..
            } => {
                // The log-sum-exp is the tiled kernel's, without masks, sinks or windows.
                if *lse && (*mask || *sinks || *passes != 0 || *window != 0) {
                    return invalid(
                        "the log-sum-exp output needs the tiled kernel without masks, sinks or windows".into(),
                    );
                }
                let (q, k, v) = (&inputs[0], &inputs[1], &inputs[2]);
                if [q, k, v]
                    .iter()
                    .any(|a| a.ndim() != 4 || a.dtype() != x.dtype())
                {
                    return invalid("q, k and v must be 4-D arrays of one dtype".into());
                }
                let (qs, ks, vs) = (q.dims(), k.dims(), v.dims());
                let shapes = ks[0] == qs[0]
                    && vs[0] == qs[0]
                    && qs[3] == ks[3]
                    && ks[1] == vs[1]
                    && ks[2] == vs[2]
                    && ks[1] > 0
                    && qs[1] % ks[1] == 0;
                let mask_ok = !mask
                    || (inputs[3].dims() == [qs[0], qs[1], qs[2], ks[2]]
                        && matches!(inputs[3].dtype(), d if d == DType::Bool || d == x.dtype()));
                let sinks_ok = !sinks || {
                    let s = inputs.last().expect("sinks");
                    s.ndim() == 1 && s.size() == qs[1] && s.dtype() == x.dtype()
                };
                shapes && mask_ok && sinks_ok && attention_config(self, inputs)
            }
            Self::GatedDelta { .. } | Self::GatedDeltaSlots => {
                let (q, k, v, g, beta) =
                    (&inputs[0], &inputs[1], &inputs[2], &inputs[3], &inputs[4]);
                if q.ndim() != 4 || v.ndim() != 4 || q.dims() != k.dims() {
                    return invalid("q and k must be [B, T, Hk, Dk] and v [B, T, Hv, Dv]".into());
                }
                let (b, t, hk, dk) = (q.dims()[0], q.dims()[1], q.dims()[2], q.dims()[3]);
                let (hv, dv) = (v.dims()[2], v.dims()[3]);
                let state = match self {
                    Self::GatedDeltaSlots => {
                        let (pool, slots) = (&inputs[5], &inputs[6]);
                        pool.ndim() == 4
                            && pool.dims()[1..] == [hv, dv, dk]
                            && slots.dims() == [b]
                            && slots.dtype() == DType::I32
                            && kernel_float(pool)
                    }
                    _ => inputs[5].dims() == [b, hv, dv, dk] && kernel_float(&inputs[5]),
                };
                k.dtype() == q.dtype()
                    && v.dtype() == q.dtype()
                    && v.dims()[..2] == [b, t]
                    && hk > 0
                    && hv % hk == 0
                    && dk.is_multiple_of(32)
                    && (g.dims() == [b, t, hv] || g.dims() == [b, t, hv, dk])
                    && beta.dims() == [b, t, hv]
                    && kernel_float(g)
                    && kernel_float(beta)
                    && state
            }
            Self::GatherMm | Self::GatherQmm { .. } => {
                let (w, lhs, rhs, offsets) = match self {
                    Self::GatherQmm {
                        quant,
                        global_scale,
                        ..
                    } => {
                        let ops = crate::quantized::GatherOperands::split(
                            inputs,
                            quant.mode,
                            *global_scale,
                        );
                        (ops.w, ops.lhs, ops.rhs, ops.offsets)
                    }
                    _ => (&inputs[1], &inputs[2], &inputs[3], inputs.get(4)),
                };
                if x.ndim() < 2 || w.ndim() < 2 {
                    return invalid("operands must be [..., M, K] and [..., K, N]".into());
                }
                let (m, k) = (x.dims()[x.ndim() - 2], last(x));
                let inner = match self {
                    Self::GatherQmm {
                        quant,
                        transpose,
                        global_scale,
                    } => {
                        let product = crate::primitive::Primitive::QuantizedMatmul {
                            quant: *quant,
                            transpose: *transpose,
                            rows: false,
                            row_exact: crate::row_exact(),
                        };
                        let columns = product.quantized_columns(w, &inputs[2..], *quant)?;
                        // Affine kernels take the scales' dtype. Floating-point modes take
                        // uint8 scales in either orientation, and a
                        // float32 global scale per weight batch for nvfp4.
                        let kernel = match quant.mode {
                            crate::QuantMode::Affine => {
                                !global_scale
                                    && inputs[2].dtype() == x.dtype()
                                    && (*transpose
                                        || (offsets.is_some() && quant.grouped_affine_nn()))
                            }
                            mode => {
                                let ops = crate::quantized::GatherOperands::split(
                                    inputs,
                                    mode,
                                    *global_scale,
                                );
                                ops.global_scale.is_none_or(|g| {
                                    mode == crate::QuantMode::Nvfp4
                                        && g.dtype() == DType::F32
                                        && g.dims() == &w.dims()[..w.ndim() - 2]
                                })
                            }
                        };
                        // `x`'s last dimension is the weights' columns (transposed) or rows.
                        let inner = if *transpose {
                            columns
                        } else {
                            w.dims()[w.ndim() - 2]
                        };
                        kernel.then_some(inner)
                    }
                    _ => (w.dtype() == x.dtype()).then_some(w.dims()[w.ndim() - 2]),
                };
                let offsets = match offsets {
                    None => true,
                    Some(o) => {
                        let experts: usize = w.dims()[..w.ndim() - 2].iter().product();
                        x.ndim() == 3
                            && m == 1
                            && rhs.dims() == [x.dims()[0]]
                            && o.dtype() == DType::I32
                            && o.dims() == [experts]
                    }
                };
                inner == Some(k)
                    && lhs.dtype() == DType::U32
                    && rhs.dtype() == DType::U32
                    && lhs.dims() == rhs.dims()
                    && offsets
            }
        };
        if ok {
            Ok(())
        } else {
            invalid(format!(
                "invalid inputs {:?}",
                inputs
                    .iter()
                    .map(|a| (a.dtype(), a.dims()))
                    .collect::<Vec<_>>()
            ))
        }
    }

    /// The same computation from ordinary operations (MLX's fallbacks).
    pub(crate) fn fallback(&self, inputs: &[Array]) -> Result<Vec<Array>> {
        let x = &inputs[0];
        let f32x = || astype(x, DType::F32);
        let out = match self {
            Self::RmsNorm { eps } => {
                let xf = f32x()?;
                let n = rsqrt(&add(mean(&multiply(&xf, &xf)?, &[-1], true)?, float(*eps))?)?;
                let y = multiply(&xf, &n)?.try_astype(x.dtype())?;
                let w = &inputs[1];
                vec![if w.ndim() == 0 { y } else { multiply(&y, w)? }]
            }
            Self::AddRmsNorm { eps } => {
                let h = add(x, &inputs[1])?;
                let op = Self::RmsNorm { eps: *eps };
                let y = record_or_fallback(op, vec![h.clone(), inputs[2].clone()])?;
                vec![h, y.into_iter().next().expect("one output")]
            }
            Self::ResidualRmsNorm { eps, scaled, next } => {
                let norm = |a: &Array, w: &Array, eps: u32| -> Result<Array> {
                    let op = Self::RmsNorm { eps };
                    let y = record_or_fallback(op, vec![a.clone(), w.clone()])?;
                    Ok(y.into_iter().next().expect("one output"))
                };
                let mut s = add(x, norm(&inputs[1], &inputs[2], *eps)?)?;
                if *scaled {
                    s = multiply(&s, &inputs[3])?;
                }
                match next {
                    Some(e) => {
                        let n = norm(&s, inputs.last().expect("the next weight"), *e)?;
                        vec![s, n]
                    }
                    None => vec![s],
                }
            }
            Self::LayerNorm { eps } => {
                let xf = f32x()?;
                let xc = subtract(&xf, mean(&xf, &[-1], true)?)?;
                let v = mean(&multiply(&xc, &xc)?, &[-1], true)?;
                let mut y = multiply(&xc, rsqrt(&add(&v, float(*eps))?)?)?.try_astype(x.dtype())?;
                if inputs[1].ndim() != 0 {
                    y = multiply(&y, &inputs[1])?;
                }
                if inputs[2].ndim() != 0 {
                    y = add(&y, &inputs[2])?;
                }
                vec![y]
            }
            Self::RmsNormVjp { eps } => {
                let (w, g) = (&inputs[1], &inputs[2]);
                let n = rsqrt(&add(mean(&multiply(x, x)?, &[-1], true)?, float(*eps))?)?;
                let n3 = multiply(&multiply(&n, &n)?, &n)?;
                let gw = multiply(g, w)?;
                let t = mean(&multiply(&gw, x)?, &[-1], true)?;
                let dx = subtract(multiply(&gw, &n)?, multiply(multiply(x, &t)?, &n3)?)?;
                let dw = match w.ndim() {
                    0 => scalar(0.0, w.dtype())?,
                    _ => sum_rows(&multiply(g, multiply(x, &n)?)?)?,
                };
                vec![dx, dw]
            }
            Self::LayerNormVjp { eps } => {
                let (w, b, g) = (&inputs[1], &inputs[2], &inputs[3]);
                let mu = mean(x, &[-1], true)?;
                let xc = subtract(x, &mu)?;
                let var = mean(&multiply(&xc, &xc)?, &[-1], true)?;
                let n = rsqrt(&add(&var, float(*eps))?)?;
                let n3 = multiply(&multiply(&n, &n)?, &n)?;
                let wg = multiply(w, g)?;
                let mwg = mean(&wg, &[-1], true)?;
                let mwgxc = mean(&multiply(&wg, &xc)?, &[-1], true)?;
                let dx = subtract(
                    multiply(subtract(&wg, &mwg)?, &n)?,
                    multiply(multiply(&xc, &mwgxc)?, &n3)?,
                )?;
                let dw = match w.ndim() {
                    0 => scalar(0.0, w.dtype())?,
                    _ => sum_rows(&multiply(g, multiply(&xc, &n)?)?)?,
                };
                let db = match b.ndim() {
                    0 => scalar(0.0, b.dtype())?,
                    _ => sum_rows(g)?,
                };
                vec![dx, dw, db]
            }
            Self::AttentionVjp { scale, causal } => attention_vjp_graph(
                &inputs[..3],
                &inputs[3],
                &inputs[4],
                &inputs[5],
                float(*scale),
                *causal,
            )?,
            Self::Attention {
                scale,
                causal,
                mask,
                sinks,
                window,
                lse,
                ..
            } => {
                let out = attention_graph(
                    inputs,
                    float(*scale),
                    *causal,
                    *mask,
                    *sinks,
                    None,
                    (*window > 0).then_some(*window as usize),
                    false,
                )?;
                match lse {
                    false => vec![out],
                    true => vec![out, attention_lse(inputs, float(*scale), *causal)?],
                }
            }
            Self::Rope {
                dims,
                traditional,
                base,
                scale,
                forward,
            } => vec![rope_graph(
                inputs,
                *dims,
                *traditional,
                float(*base),
                float(*scale),
                *forward,
            )?],
            Self::NormRope {
                eps,
                dims,
                traditional,
                base,
                scale,
                offset,
                cache,
                positions,
                paged,
            } => {
                let at = usize::from(*cache) + usize::from(*paged);
                let (x, w) = (&inputs[at], &inputs[at + 1]);
                let mut h = x.clone();
                if let Some(eps) = eps {
                    let op = Self::RmsNorm { eps: *eps };
                    h = record_or_fallback(op, vec![h, w.clone()])?.swap_remove(0);
                }
                let at_positions = match positions {
                    true => inputs[at + 2].clone(),
                    false => Array::from(*offset as i32),
                };
                let mut rope_inputs = vec![h, at_positions];
                rope_inputs.extend(inputs.get(at + 2 + usize::from(*positions)).cloned());
                let op = Self::Rope {
                    dims: *dims,
                    traditional: *traditional,
                    base: *base,
                    scale: *scale,
                    forward: true,
                };
                let r = record_or_fallback(op, rope_inputs)?.swap_remove(0);
                vec![match cache {
                    true if *paged => {
                        // `[B, H, L, D]` as rows `[B, L, H, D]` at their slots.
                        let rows = crate::ops::imp::transpose(&r, &[0, 2, 1, 3])?;
                        let all = vec![inputs[0].clone(), rows, inputs[1].clone()];
                        record_or_fallback(Self::PagedWrite, all)?.swap_remove(0)
                    }
                    true => {
                        let mut region = vec![SliceArg::full(); 4];
                        let end = (offset + r.dims()[2]) as isize;
                        region[2] = SliceArg::new(Some(*offset as isize), Some(end), 1);
                        crate::ops::imp::slice_update(&inputs[0], &r, &region)?
                    }
                    false => r,
                }]
            }
            Self::Conv { .. } => {
                let conv = self.conv().expect("a convolution");
                vec![crate::conv::compose(x, &inputs[1], &conv)?]
            }
            Self::Hadamard { scale } => vec![crate::hadamard::compose(x, f32::from_bits(*scale))?],
            // As a graph: quantize then dequantize (one rounding apart from the kernel's with a
            // global scale; the CPU runs the kernel's arithmetic, `eval_cpu`).
            Self::QuantizeDequantize { quant } => {
                let q = match inputs.get(1) {
                    Some(g) => crate::ops::quantize_scaled(x, g),
                    None => crate::ops::quantize(x, *quant),
                };
                vec![crate::IntoResult::into_result(crate::ops::dequantize(
                    &q,
                    x.dtype(),
                ))?]
            }
            Self::BlockMaskedMm {
                block_size,
                out_mask,
                ..
            } => vec![crate::products::block_masked_compose(
                inputs,
                *block_size,
                *out_mask,
            )?],
            Self::SegmentedMm => vec![crate::products::segmented_compose(
                x, &inputs[1], &inputs[2],
            )?],
            Self::QuantizedAttention {
                scale,
                group_size,
                bits,
                sinks,
            } => vec![quantized_attention_graph(
                inputs,
                float(*scale),
                (*group_size as i32, *bits as i32),
                *sinks,
            )],
            Self::PagedQuantizedAttention { scale } => {
                let dense = |idx: usize| {
                    crate::Quantized::affine(
                        inputs[idx].clone(),
                        inputs[idx + 1].clone(),
                        inputs[idx + 2].clone(),
                        64,
                        8,
                    )
                    .dequantize(x.dtype())
                };
                vec![paged_attention_graph(
                    &[
                        x.clone(),
                        dense(1),
                        dense(4),
                        inputs[7].clone(),
                        inputs[8].clone(),
                    ],
                    float(*scale),
                    0,
                )?]
            }
            Self::PagedAttention { scale, window, .. } => {
                vec![paged_attention_graph(inputs, float(*scale), *window)?]
            }
            Self::PagedWrite => vec![paged_write_graph(inputs)?],
            Self::MoeRoute { k, normalize } => {
                let e = x.dims()[x.ndim() - 1];
                let order = crate::sorting::argpartition(x, (e - k) as isize, Some(-1))?;
                let mut last = vec![SliceArg::full(); x.ndim()];
                last[x.ndim() - 1] = SliceArg::new(Some((e - k) as isize), None, 1);
                let top = slice(&order, &last)?;
                let mut scores = crate::indexing::take_along_axis(x, &top, -1)?;
                if *normalize {
                    scores = divide(&scores, sum(&scores, &[-1], true)?)?;
                }
                vec![top, scores]
            }
            Self::WeightedSum => {
                let w = expand_dims(&inputs[1], -1)?;
                vec![sum(&multiply(x, &w)?, &[-2], false)?]
            }
            Self::ConvSlots { silu } => {
                let [x, w, pool, slots] = inputs else {
                    unreachable!("four inputs")
                };
                let (l, c, k) = (x.dims()[1], x.dims()[2], w.dims()[1]);
                let states = crate::indexing::take(pool, slots, Some(0))?;
                let input = crate::indexing::concatenate(&[states, x.clone()], 1)?;
                let mut y = crate::conv::conv1d(&input, w, 1, 0, 1, c)?;
                if *silu {
                    y = multiply(&y, &ops::sigmoid(&y)?)?;
                }
                let kept = slice(
                    &input,
                    &[
                        SliceArg::full(),
                        SliceArg::new(Some(l as isize), Some((l + k - 1) as isize), 1),
                        SliceArg::full(),
                    ],
                )?;
                let at = broadcast_to(&reshape(slots, &[-1, 1, 1])?, kept.dims())?;
                vec![y, crate::indexing::put_along_axis(pool, &at, &kept, 0)?]
            }
            Self::Softmax { precise } => vec![softmax_graph(x, *precise)?],
            Self::CausalSoftmax { rows } => {
                vec![softmax_graph(&causal_masked(x, *rows as usize)?, true)?]
            }
            Self::GatedDelta { steps } => gated_delta_graph(inputs, *steps)?,
            Self::GatedDeltaSlots => {
                // The states at the slots, the rule, then the new states back at the slots.
                let (pool, slots) = (&inputs[5], &inputs[6]);
                let states = crate::indexing::take(pool, slots, Some(0))?;
                let mut args = inputs[..5].to_vec();
                args.push(states);
                let mut out = gated_delta_graph(&args, false)?;
                let new = out.pop().expect("two outputs");
                let at = broadcast_to(&reshape(slots, &[-1, 1, 1, 1])?, new.dims())?;
                let pool = crate::indexing::put_along_axis(pool, &at, &new, 0)?;
                vec![out.pop().expect("two outputs"), pool]
            }
            Self::GatherMm => vec![crate::ops::imp::matmul(
                &crate::quantized::gather_matrices(x, &inputs[2])?,
                &crate::quantized::gather_matrices(&inputs[1], &inputs[3])?,
            )?],
            Self::GatherQmm {
                quant,
                transpose,
                global_scale,
            } => vec![crate::quantized::gather_qmm_graph(
                inputs,
                *quant,
                *transpose,
                *global_scale,
            )?],
            Self::LogSumExp => vec![logsumexp_graph(x)?],
            Self::CrossEntropy => {
                let classes = x.dims()[x.ndim() - 1];
                let y = wrap(&inputs[1], classes)?;
                let hit = one_hot(&y, classes, DType::Bool)?;
                let score = sum(&where_(&hit, x, 0.0)?, &[-1], false)?;
                let lse = squeeze(&logsumexp_graph(x)?, &[-1])?;
                vec![subtract(&lse, &score)?.try_astype(DType::F32)?]
            }
            Self::CrossEntropyVjp => {
                let classes = x.dims()[x.ndim() - 1];
                let (y, loss, g) = (wrap(&inputs[1], classes)?, &inputs[2], &inputs[3]);
                let hit = one_hot(&y, classes, DType::Bool)?;
                let score = sum(&where_(&hit, x, 0.0)?, &[-1], false)?;
                let lse = add(loss, score.try_astype(DType::F32)?)?;
                let p = exp(&subtract(&f32x()?, expand_dims(&lse, -1)?)?)?;
                let gx = multiply(
                    expand_dims(g, -1)?,
                    subtract(&p, one_hot(&y, classes, DType::F32)?)?,
                )?;
                vec![gx.try_astype(x.dtype())?]
            }
        };
        Ok(out)
    }

    /// Reverse-mode rule: one cotangent per input (`None` where not wanted).
    pub(crate) fn vjp(
        &self,
        inputs: &[Array],
        outputs: &[Array],
        cotangents: &[Array],
        wanted: &[bool],
    ) -> Result<Vec<Option<Array>>> {
        self.check_quantized_derivative(wanted)?;
        let g = &cotangents[0];
        let pick = |all: Vec<Array>| -> Vec<Option<Array>> {
            all.into_iter()
                .zip(wanted)
                .map(|(a, &w)| w.then_some(a))
                .collect()
        };
        match self {
            Self::RmsNorm { eps } => {
                let op = Self::RmsNormVjp { eps: *eps };
                let grads =
                    record_or_fallback(op, vec![inputs[0].clone(), inputs[1].clone(), g.clone()])?;
                Ok(pick(grads))
            }
            Self::LayerNorm { eps } => {
                let op = Self::LayerNormVjp { eps: *eps };
                let mut all = inputs.to_vec();
                all.push(g.clone());
                Ok(pick(record_or_fallback(op, all)?))
            }
            Self::Rope { forward, .. } => {
                if wanted[1..].iter().any(|&w| w) {
                    return Err(Error::InvalidArgument(
                        "rope: no gradient with respect to the offset or frequencies".into(),
                    ));
                }
                let Self::Rope {
                    dims,
                    traditional,
                    base,
                    scale,
                    ..
                } = *self
                else {
                    unreachable!()
                };
                let inverse = Self::Rope {
                    dims,
                    traditional,
                    base,
                    scale,
                    forward: !forward,
                };
                let mut all = inputs.to_vec();
                all[0] = g.clone();
                let mut out = vec![Some(one(inverse, all)?)];
                out.extend(std::iter::repeat_n(None, inputs.len() - 1));
                Ok(out)
            }
            Self::Softmax { .. } | Self::CausalSoftmax { .. } => {
                // (Masked entries are 0 in the output, so their cotangent is 0 too.)
                let s = &outputs[0];
                let sg = multiply(s, g)?;
                let dx = subtract(&sg, multiply(s, sum(&sg, &[-1], true)?)?)?;
                Ok(vec![Some(dx)])
            }
            Self::LogSumExp => {
                let s = one(Self::Softmax { precise: true }, vec![inputs[0].clone()])?;
                Ok(vec![Some(multiply(g, &s)?)])
            }
            Self::CrossEntropy => {
                if wanted[1] {
                    return Err(Error::InvalidArgument(
                        "cross_entropy: no gradient with respect to the targets".into(),
                    ));
                }
                let all = vec![
                    inputs[0].clone(),
                    inputs[1].clone(),
                    outputs[0].clone(),
                    g.clone(),
                ];
                Ok(vec![Some(one(Self::CrossEntropyVjp, all)?), None])
            }
            Self::GatherMm if inputs.len() == 5 && outputs[0].size() != 0 => {
                let (x, w, starts) = (&inputs[0], &inputs[1], &inputs[4]);
                let mut gradients = vec![None; inputs.len()];
                if wanted[0] {
                    // The forward already put one row per route in expert order.
                    let mut operands = inputs.to_vec();
                    operands[0] = g.clone();
                    operands[1] = w.swapaxes(-1, -2);
                    gradients[0] = Some(one(Self::GatherMm, operands)?);
                }
                if wanted[1] {
                    // dW[e] = X[e].T @ G[e] over each expert's contiguous run of rows.
                    // The next expert's start is the exclusive end, including for empty runs.
                    let tail = slice(starts, &[SliceArg::new(Some(1), None, 1)])?;
                    let last = Array::from_slice(&[x.shape()[0]], [1]);
                    let ends = crate::indexing::concatenate(&[tail, last], 0)?;
                    let segments = stack(&[starts.clone(), ends], 1)?;
                    let xt = ops::transpose(&squeeze(x, &[1])?, &[1, 0])?;
                    let dw = crate::products::segmented_mm(&xt, &squeeze(g, &[1])?, &segments)?;
                    gradients[1] = Some(ops::reshape_to(&dw, w.dims().into())?);
                }
                Ok(gradients)
            }
            // The grouped forward already arranged one activation row per routed pair.
            // Reverse its product through the same packed experts and offsets. An earlier
            // take/broadcast in the model still accumulates duplicate token contributions.
            // Router indices and their derived offsets can depend on the activations.
            // As in fallback_vjp, those integer inputs receive no cotangent.
            Self::GatherQmm {
                quant,
                transpose,
                global_scale: false,
            } if quant.grouped_affine_nn()
                && inputs.len() == 7
                && wanted[0]
                && !wanted[2]
                && !wanted[3] =>
            {
                let mut operands = inputs.to_vec();
                operands[0] = g.clone();
                let adjoint = Self::GatherQmm {
                    quant: *quant,
                    transpose: !transpose,
                    global_scale: false,
                };
                let mut gradients = vec![None; inputs.len()];
                gradients[0] = Some(one(adjoint, operands)?);
                Ok(gradients)
            }
            Self::AddRmsNorm { .. }
            | Self::ResidualRmsNorm { .. }
            | Self::NormRope { .. }
            | Self::PagedAttention { .. }
            | Self::QuantizedAttention { .. }
            | Self::PagedQuantizedAttention { .. }
            | Self::PagedWrite
            | Self::MoeRoute { .. }
            | Self::WeightedSum
            | Self::ConvSlots { .. }
            | Self::Conv { .. }
            | Self::Hadamard { .. }
            | Self::SegmentedMm
            | Self::BlockMaskedMm { .. }
            | Self::QuantizeDequantize { .. }
            | Self::RmsNormVjp { .. }
            | Self::LayerNormVjp { .. }
            | Self::CrossEntropyVjp
            | Self::AttentionVjp { .. }
            | Self::GatedDelta { .. }
            | Self::GatedDeltaSlots
            | Self::GatherQmm { .. }
            | Self::GatherMm => self.fallback_vjp(inputs, cotangents, wanted),
            // With the forward's log-sum-exp: MLX's backward (its cotangent is not used:
            // the log-sum-exp is internal). Otherwise the fallback graph's. Causal queries
            // beyond the keys meet no key tile: the graph.
            Self::Attention {
                scale,
                causal,
                lse: true,
                ..
            } if outputs.len() == 2 => {
                let all = vec![
                    inputs[0].clone(),
                    inputs[1].clone(),
                    inputs[2].clone(),
                    outputs[0].clone(),
                    outputs[1].clone(),
                    g.clone(),
                ];
                let grads = match *causal && inputs[0].dims()[2] > inputs[1].dims()[2] {
                    true => attention_vjp_graph(
                        inputs,
                        &outputs[0],
                        &outputs[1],
                        g,
                        float(*scale),
                        *causal,
                    )?,
                    false => record_or_fallback(
                        Self::AttentionVjp {
                            scale: *scale,
                            causal: *causal,
                        },
                        all,
                    )?,
                };
                Ok(pick(grads))
            }
            Self::Attention { .. } => self.fallback_vjp(inputs, cotangents, wanted),
        }
    }

    /// A gathered quantized product differentiates in `x` only (and, for affine, its
    /// scales and biases, through the fallback graph): a derivative asked for the packed
    /// weights, the floating-point modes' uint8 scales or the global scale is an error, not a
    /// silent zero (MLX has none).
    fn check_quantized_derivative(&self, wanted: &[bool]) -> Result<()> {
        let Self::GatherQmm {
            quant,
            global_scale,
            ..
        } = self
        else {
            return Ok(());
        };
        let what = if wanted[1] {
            Some("the packed (quantized) weights")
        } else if quant.mode != crate::QuantMode::Affine && wanted[2] {
            Some("the uint8 scales")
        } else if *global_scale && wanted[3] {
            Some("the global scale")
        } else {
            None
        };
        match what {
            Some(what) => Err(Error::InvalidArgument(format!(
                "gather_qmm: there is no gradient with respect to {what}"
            ))),
            None => Ok(()),
        }
    }

    /// Reverse mode through the fallback graph, for the wanted floating-point inputs.
    fn fallback_vjp(
        &self,
        inputs: &[Array],
        cotangents: &[Array],
        wanted: &[bool],
    ) -> Result<Vec<Option<Array>>> {
        let active: Vec<usize> = (0..inputs.len())
            .filter(|&i| wanted[i] && inputs[i].dtype().category() == Category::Float)
            .collect();
        let primals: Vec<Array> = active.iter().map(|&i| inputs[i].clone()).collect();
        let f = |ps: &[Array]| {
            let mut all = inputs.to_vec();
            for (p, &i) in ps.iter().zip(&active) {
                all[i] = p.clone();
            }
            self.fallback(&all)
        };
        let (_, grads) = crate::vjp_flat(f, &primals, cotangents)?;
        let mut out = vec![None; inputs.len()];
        for (g, &i) in grads.into_iter().zip(&active) {
            out[i] = Some(g);
        }
        Ok(out)
    }

    /// Forward-mode rule through the fallback graph (integer inputs are constants).
    pub(crate) fn jvp(&self, inputs: &[Array], tangents: &[Option<Array>]) -> Result<Vec<Array>> {
        let wanted: Vec<bool> = tangents.iter().map(Option::is_some).collect();
        self.check_quantized_derivative(&wanted)?;
        let active: Vec<usize> = (0..inputs.len())
            .filter(|&i| tangents[i].is_some() && inputs[i].dtype().category() == Category::Float)
            .collect();
        let primals: Vec<Array> = active.iter().map(|&i| inputs[i].clone()).collect();
        let ts: Vec<Array> = active
            .iter()
            .map(|&i| tangents[i].clone().expect("active"))
            .collect();
        let f = |ps: &[Array]| {
            let mut all = inputs.to_vec();
            for (p, &i) in ps.iter().zip(&active) {
                all[i] = p.clone();
            }
            self.fallback(&all)
        };
        Ok(crate::jvp_flat(f, &primals, &ts)?.1)
    }

    /// Batching rule: row-wise operations with only the first input batched (and cross
    /// entropy) keep their kernel with the batch axis first; otherwise the fallback graph
    /// is batched.
    pub(crate) fn vmap(
        &self,
        inputs: &[Array],
        axes: &[Option<usize>],
    ) -> Result<(Vec<Array>, usize)> {
        let rest_unbatched = axes[1..].iter().all(Option::is_none);
        let front = |i: usize| -> Result<Array> {
            let a = &inputs[i];
            match axes[i] {
                Some(ax) => crate::batching::move_axis(a, ax, 0),
                None => {
                    let b = inputs
                        .iter()
                        .zip(axes)
                        .find_map(|(a, ax)| ax.map(|ax| a.dims()[ax]))
                        .expect("one batched input");
                    let mut shape = vec![b];
                    shape.extend_from_slice(a.dims());
                    broadcast_to(&expand_dims(a, 0)?, &shape)
                }
            }
        };
        let simple = match self {
            Self::RmsNorm { .. }
            | Self::LayerNorm { .. }
            | Self::Softmax { .. }
            | Self::CausalSoftmax { .. }
            | Self::LogSumExp => rest_unbatched,
            Self::Rope { .. } => rest_unbatched && inputs[1].size() == 1,
            Self::CrossEntropy => true,
            _ => false,
        };
        if simple {
            let mut all = inputs.to_vec();
            all[0] = front(0)?;
            if *self == Self::CrossEntropy {
                all[1] = front(1)?;
            }
            return Ok((record_or_fallback(self.clone(), all)?, 0));
        }
        let f = |xs: &[Array]| self.fallback(xs);
        Ok((crate::transforms::batch(&f, inputs, axes)?, 0))
    }

    /// Runs the fallback graph on the CPU over evaluated operands, for work no kernel takes.
    pub(crate) fn eval_cpu(&self, operands: &[Operand<'_>]) -> Result<Vec<crate::array::Data>> {
        if let Self::QuantizeDequantize { quant } = self {
            // The kernel's arithmetic (MLX's rounding with a global scale).
            let (group_size, bits) = quant.checked(self.name())?;
            let g = operands
                .get(1)
                .map(|&g| crate::kernels::scalar_f32(g))
                .transpose()?;
            let out = crate::kernels::fp_quantize_dequantize(operands[0], group_size, bits, g)?;
            return Ok(vec![crate::array::Data::new(out)]);
        }
        if let Self::Attention { passes: 0, .. } = self {
            // Laid out as `output_strides` declares: `[B, L, H, D]` in memory.
            return run_on_cpu(operands, |leaves| {
                let mut outs = self.fallback(leaves)?;
                outs[0] = crate::ops::transpose(&outs[0], [0, 2, 1, 3]);
                Ok(outs)
            });
        }
        run_on_cpu(operands, |leaves| self.fallback(leaves))
    }

    /// The output's strides, if not row-contiguous: the tiled attention kernel writes
    /// `[B, H, L, D]` laid out as `[B, L, H, D]` (MLX's full attention), so the heads'
    /// usual transpose back to `[B, L, H·D]` is a view.
    pub(crate) fn output_strides(&self, inputs: &[Array]) -> Option<crate::shape::Strides> {
        let Self::Attention { passes: 0, .. } = self else {
            return None;
        };
        let (q, v) = (inputs.first()?, inputs.get(2)?);
        let (&[_, h, l, _], &[.., dv]) = (q.dims(), v.dims()) else {
            return None;
        };
        let (h, l, dv) = (h as isize, l as isize, dv as isize);
        Some([l * h * dv, dv, h * dv, 1].into_iter().collect())
    }
}

/// Builds a graph with `f` over evaluated `operands` (as contiguous leaves) on the CPU
/// stream, evaluates it and returns its outputs' data (contiguous): the CPU fallback of
/// fast operations and fused nodes. The thread's default stream is restored afterwards,
/// even if `f` or the evaluation panics. The caller holds no node lock (`eval` drops it
/// while computing), so the nested evaluation cannot deadlock with the outer one.
pub(crate) fn run_on_cpu(
    operands: &[Operand<'_>],
    f: impl FnOnce(&[Array]) -> Result<Vec<Array>>,
) -> Result<Vec<crate::array::Data>> {
    let leaves = operands
        .iter()
        .map(|(meta, data)| {
            let buffer = crate::kernels::contiguous(meta, data)?;
            Array::from_buffer(buffer, meta.dtype, &meta.shape)
        })
        .collect::<Result<Vec<_>>>()?;
    let outputs = {
        let _cpu = crate::device::StreamGuard::set(Stream::default_for(Device::cpu()));
        f(&leaves)?
    };
    crate::eval(&outputs)?;
    outputs
        .iter()
        .map(|a| {
            let data = a.data().expect("evaluated");
            Ok(crate::array::Data::new(crate::kernels::contiguous(
                a.out(),
                &data,
            )?))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The tiled attention kernel's output is laid out `[B, L, H, D]` (MLX's full
    /// attention), so the heads' transpose back is row-contiguous: a view, not a copy.
    #[test]
    #[cfg_attr(miri, ignore = "Miri cannot execute half's hardware f16 conversion")]
    fn tiled_attention_is_laid_out_for_the_heads_transpose() {
        if crate::with_stream(Device::gpu(0), || {
            add(Array::from(1.0f32), 1.0).and_then(|a| a.eval())
        })
        .is_err()
        {
            return; // no Metal device
        }
        let (b, h, l, d) = (2, 4, 40, 64);
        let q = crate::ops::ones([b, h, l, d], DType::F16);
        let out = crate::fast::scaled_dot_product_attention(
            &q,
            &q,
            &q,
            0.125,
            &crate::fast::AttentionOptions::causal(),
        );
        let Some(Primitive::Fast(FastOp::Attention { passes: 0, .. })) = out.primitive_t() else {
            panic!("a {l}-row prefill takes the tiled kernel");
        };
        let (h, l, d) = (h as isize, l as isize, d as isize);
        assert_eq!(out.strides(), [l * h * d, d, h * d, 1]);
        assert!(
            crate::ops::transpose(&out, [0, 2, 1, 3])
                .out()
                .flags
                .row_contiguous
        );
    }

    /// The tiled kernel's log-sum-exp (MLX's `save_lse`) equals the fallback's, causal and
    /// not, with grouped heads and lengths off the tile sizes, in every float dtype.
    #[test]
    fn tiled_attention_saves_the_rows_log_sum_exp() {
        let gpu = Stream::default_for(Device::gpu(0));
        crate::set_default_stream(gpu);
        if (&Array::from(1.0f32) + 1.0).eval().is_err() {
            crate::set_default_stream(Stream::default_for(Device::cpu()));
            return;
        }
        for dtype in [DType::F32, DType::F16, DType::BF16] {
            for (causal, lq, lk) in [(false, 37, 70), (true, 64, 64), (true, 33, 80)] {
                let u = |s: &[i32]| {
                    crate::random::uniform(-1.0, 1.0, s, DType::F32, None).astype(dtype)
                };
                let (q, k, v) = (u(&[2, 4, lq, 64]), u(&[2, 2, lk, 64]), u(&[2, 2, lk, 64]));
                let op = FastOp::Attention {
                    scale: 0.125f32.to_bits(),
                    causal,
                    mask: false,
                    sinks: false,
                    window: 0,
                    passes: 0,
                    blocks: 1,
                    gqa_kernel: false,
                    tk1: false,
                    lse: true,
                };
                let got = Array::from_op(
                    Primitive::Fast(op.clone()),
                    vec![q.clone(), k.clone(), v.clone()],
                )
                .unwrap();
                let want = op.fallback(&[q, k, v]).unwrap();
                for (g, w, what) in [(&got[0], &want[0], "output"), (&got[1], &want[1], "lse")] {
                    let (g, w) = (
                        g.astype(DType::F32).to_vec::<f32>().unwrap(),
                        w.astype(DType::F32).to_vec::<f32>().unwrap(),
                    );
                    let tol = if dtype == DType::F32 { 1e-4 } else { 2e-2 };
                    let worst = g
                        .iter()
                        .zip(&w)
                        .map(|(a, b)| (a - b).abs() / b.abs().max(1.0))
                        .fold(0.0f32, f32::max);
                    assert!(
                        worst <= tol,
                        "{what} {dtype} causal={causal} {lq}x{lk}: {worst}"
                    );
                }
            }
        }
        crate::set_default_stream(Stream::default_for(Device::cpu()));
    }

    #[test]
    fn a_panicking_cpu_fallback_restores_the_default_stream() {
        let gpu = Stream::default_for(Device::gpu(0));
        crate::set_default_stream(gpu);
        let x = Array::from(1.0f32);
        let data = x.data().expect("host data").clone();
        let operands = [(x.out(), &data)];
        let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            run_on_cpu(&operands, |_| -> Result<Vec<Array>> {
                assert_eq!(default_stream().device, Device::cpu(), "runs on the CPU");
                panic!("fallback hook panics");
            })
        }));
        assert!(caught.is_err());
        assert_eq!(default_stream(), gpu, "the default stream is restored");
        crate::set_default_stream(Stream::default_for(Device::cpu()));
    }

    /// `FastOp::CausalSoftmax`: masked columns are exactly 0 and rows sum to 1; float64
    /// gradients equal finite differences; vmap equals the per-item op; the GPU kernels
    /// (block and looped) equal the CPU fallback on strided views in every float dtype.
    #[test]
    fn causal_softmax_kernels_fallback_gradients_and_vmap() {
        let causal = |x: &Array, rows: u32| one(FastOp::CausalSoftmax { rows }, vec![x.clone()]);
        let values = |a: &Array| a.try_astype(DType::F64).unwrap().to_vec::<f64>().unwrap();
        crate::with_stream(Device::cpu(), || {
            let (r, l, rows) = (6usize, 5usize, 3usize);
            let data: Vec<f64> = (0..2 * r * l)
                .map(|i| ((i * 37 % 23) as f64) / 7.0 - 1.5)
                .collect();
            let x = Array::from_slice(&data, [2, r, l]);
            let p = values(&causal(&x, rows as u32).unwrap());
            for (row, chunk) in p.chunks(l).enumerate() {
                let last = row % rows + l - rows;
                assert!((chunk.iter().sum::<f64>() - 1.0).abs() < 1e-12, "row {row}");
                assert!(
                    chunk[last + 1..].iter().all(|&v| v == 0.0),
                    "row {row} masked"
                );
            }
            // Finite differences of `Σ w · causal_softmax(x)`.
            let w: Vec<f64> = (0..2 * r * l)
                .map(|i| ((i * 11 % 7) as f64) / 3.0 - 1.0)
                .collect();
            let w = Array::from_slice(&w, [2, r, l]);
            let f = |xs: &[Array]| -> Result<Array> {
                sum(&multiply(&causal(&xs[0], rows as u32)?, &w)?, &[], false)
            };
            let g = values(
                &crate::transforms::grad_flat(f, &[0])(std::slice::from_ref(&x)).unwrap()[0],
            );
            let h = 1e-6;
            for k in [0, 7, 13, 29, 44, 59] {
                let shifted = |d: f64| {
                    let mut v = data.clone();
                    v[k] += d;
                    values(&f(&[Array::from_slice(&v, [2, r, l])]).unwrap())[0]
                };
                let fd = (shifted(h) - shifted(-h)) / (2.0 * h);
                assert!(
                    (g[k] - fd).abs() <= 1e-6 * fd.abs().max(1.0),
                    "d/dx[{k}]: {} vs {fd}",
                    g[k]
                );
            }
            let batched = crate::transforms::vmap_flat(
                |xs: &[Array]| -> Result<Vec<Array>> { Ok(vec![causal(&xs[0], rows as u32)?]) },
                &[Some(0)],
                &[0],
            )(std::slice::from_ref(&x))
            .unwrap();
            for b in 0..2 {
                let item = slice(
                    &x,
                    &[
                        SliceArg::new(Some(b), Some(b + 1), 1),
                        SliceArg::full(),
                        SliceArg::full(),
                    ],
                )
                .unwrap();
                let one_item = values(
                    &causal(
                        &reshape(&item, &[r as isize, l as isize]).unwrap(),
                        rows as u32,
                    )
                    .unwrap(),
                );
                let got = &values(&batched[0])[b as usize * r * l..(b as usize + 1) * r * l];
                if cfg!(miri) {
                    // Miri perturbs transcendental results in their last bits.
                    assert!(
                        got.iter()
                            .zip(&one_item)
                            .all(|(x, y)| (x - y).abs() < 1e-12)
                    );
                } else {
                    assert_eq!(got, &one_item[..]);
                }
            }
        });
        if crate::with_stream(Device::gpu(0), || {
            add(Array::from(1.0f32), 1.0).and_then(|a| a.eval())
        })
        .is_err()
        {
            return; // no Metal device
        }
        // Block (≤ 4,096 columns) and looped kernels, on a transposed (strided) view.
        for (dtype, tol) in [(DType::F32, 1e-6), (DType::F16, 2e-3), (DType::BF16, 1e-2)] {
            for (rows, l) in [(4u32, 9usize), (8, 4100)] {
                let r = 2 * rows as usize;
                let data: Vec<f32> = (0..r * l)
                    .map(|i| ((i * 37 % 101) as f32) / 17.0 - 3.0)
                    .collect();
                let x = Array::from_slice(&data, [l, r]).try_astype(dtype).unwrap();
                let x = crate::ops::imp::transpose(&x, &[1, 0]).unwrap();
                let cpu = crate::with_stream(Device::cpu(), || values(&causal(&x, rows).unwrap()));
                let gpu = crate::with_stream(Device::gpu(0), || values(&causal(&x, rows).unwrap()));
                for (k, (c, g)) in cpu.iter().zip(&gpu).enumerate() {
                    assert!(
                        (c - g).abs() <= tol,
                        "{dtype} rows {rows} L {l}: {k}: {c} vs {g}"
                    );
                    assert_eq!(*c == 0.0, *g == 0.0, "{dtype}: masked {k}");
                }
            }
        }
    }
}

/// `g` summed over every axis but the last.
fn sum_rows(g: &Array) -> Result<Array> {
    if g.ndim() <= 1 {
        // No axis to sum over (`sum` with no axes would sum over all of them).
        return Ok(g.clone());
    }
    let axes: Vec<isize> = (0..g.ndim() as isize - 1).collect();
    sum(g, &axes, false)
}

/// MLX's RoPE fallback: the rotated features replace the input's in place.
fn rope_graph(
    inputs: &[Array],
    dims: usize,
    traditional: bool,
    base: f32,
    scale: f32,
    forward: bool,
) -> Result<Array> {
    let x = &inputs[0];
    let shape: Vec<isize> = x.dims().iter().map(|&d| d as isize).collect();
    let nd = x.ndim();
    let (b, t, d) = (x.dims()[0], x.dims()[nd - 2], x.dims()[nd - 1]);
    // The middle dimensions explicitly (`-1` is ambiguous when `t` or `d` is 0).
    let middle: usize = x.dims()[1..nd - 2].iter().product();
    let x4 = reshape(x, &[b as isize, middle as isize, t as isize, d as isize])?;
    let dtype = x.dtype();
    let half = dims / 2;
    let offset = &inputs[1];
    let offset = if offset.size() > 1 {
        reshape(offset, &[-1, 1, 1])?
    } else {
        reshape(offset, &[])?
    };
    let positions = multiply(
        add(arange(0.0, t as f64, 1.0, DType::F32)?, &offset)?,
        f64::from(scale),
    )?;
    let inv_freqs = match inputs.get(2) {
        Some(f) => divide(1.0, f)?,
        None => exp(&multiply(
            arange(0.0, -(half as f64), -1.0, DType::F32)?,
            f64::from(base.ln() / half as f32),
        )?)?,
    };
    let theta = multiply(expand_dims(&positions, -1)?, &inv_freqs)?;
    let (c, s) = (
        cos(&theta)?.try_astype(dtype)?,
        sin(&theta)?.try_astype(dtype)?,
    );
    let (start2, step) = if traditional { (1, 2) } else { (half, 1) };
    let x1 = last(&x4, 0, step, half)?;
    let x2 = last(&x4, start2, step, half)?;
    let (r1, r2) = if forward {
        (
            subtract(multiply(&x1, &c)?, multiply(&x2, &s)?)?,
            add(multiply(&x1, &s)?, multiply(&x2, &c)?)?,
        )
    } else {
        (
            add(multiply(&x2, &s)?, multiply(&x1, &c)?)?,
            subtract(multiply(&x2, &c)?, multiply(&x1, &s)?)?,
        )
    };
    let full = |r: Array| broadcast_to(&r, x1.dims());
    let out = update_last(&x4, &full(r1)?, 0, step)?;
    let out = update_last(&out, &full(r2)?, start2, step)?;
    reshape(&out, &shape)
}

/// The rotation of [`norm_rope`](crate::fast::norm_rope): [`rope`](crate::fast::rope)'s parameters.
#[derive(Debug, Clone, Copy)]
pub struct Rotation<'a> {
    /// Rotated features (even, at most the head size).
    pub dims: i32,
    /// Rotate interleaved pairs instead of the two halves.
    pub traditional: bool,
    /// The frequency base (exactly one of `base` and `freqs`).
    pub base: Option<f32>,
    /// The position scale.
    pub scale: f32,
    /// Per-pair frequencies (`[dims / 2]`).
    pub freqs: Option<&'a Array>,
}

/// The largest head size [`norm_rope`]'s kernel takes.
const NORM_ROPE_MAX: usize = 1024;

/// The body of [`crate::fast::norm_rope`].
pub(crate) fn norm_rope(
    x: &Array,
    norm: Option<(&Array, f32)>,
    rotation: Rotation<'_>,
    offset: usize,
    cache: Option<&Array>,
) -> Result<Array> {
    let rdims = usize::try_from(rotation.dims).map_err(|_| {
        Error::InvalidArgument(format!(
            "norm_rope: dims must not be negative, got {}",
            rotation.dims
        ))
    })?;
    let mut inputs = Vec::with_capacity(4);
    let mut fused = x.ndim() == 4
        && x.dtype().category() == Category::Float
        && x.dims()[3] <= NORM_ROPE_MAX
        && offset + x.dims()[2] <= i32::MAX as usize;
    if let Some(c) = cache {
        let s = x.dims();
        let fits = c.ndim() == 4
            && c.dims()[..2] == s[..2]
            && c.dims()[3] == s[3]
            && c.dims()[2] >= offset + s[2];
        if !fits {
            return Err(Error::InvalidArgument(format!(
                "norm_rope: a cache of shape {:?} cannot take {:?} at position {offset}",
                c.dims(),
                s
            )));
        }
        fused &= c.dtype() == x.dtype();
        inputs.push(c.clone());
    }
    if let Some((w, _)) = norm {
        fused &= w.dtype() == x.dtype() && w.ndim() == 1 && w.size() == x.dims()[x.ndim() - 1];
    }
    let freqs_valid = rotation
        .freqs
        .is_none_or(|f| f.slot_error().is_none() && f.ndim() == 1 && f.size() == rdims / 2);
    let dims_valid =
        rdims > 0 && rdims.is_multiple_of(2) && x.ndim() > 0 && rdims <= x.dims()[x.ndim() - 1];
    if !fused || !freqs_valid || !dims_valid || rotation.base.is_some() == rotation.freqs.is_some()
    {
        // The composition (which also reports invalid arguments).
        return norm_rope_graph(x, norm, rotation, offset, cache);
    }
    inputs.push(x.clone());
    inputs.push(match norm {
        Some((w, _)) => w.clone(),
        None => scalar(1.0, x.dtype())?,
    });
    if let Some(f) = rotation.freqs {
        inputs.push(astype(f, DType::F32)?);
    }
    let op = FastOp::NormRope {
        eps: norm.map(|(_, eps)| eps.to_bits()),
        dims: rdims,
        traditional: rotation.traditional,
        base: rotation.base.unwrap_or(1.0).to_bits(),
        scale: rotation.scale.to_bits(),
        offset,
        cache: cache.is_some(),
        positions: false,
        paged: false,
    };
    one(op, inputs)
}

/// The body of [`crate::fast::norm_rope_at`].
pub(crate) fn norm_rope_at(
    x: &Array,
    norm: Option<(&Array, f32)>,
    rotation: Rotation<'_>,
    positions: &Array,
    pool: Option<(&Array, &Array)>,
) -> Result<Array> {
    let integer = |a: &Array| matches!(a.dtype().category(), Category::Signed | Category::Unsigned);
    let rdims = usize::try_from(rotation.dims).unwrap_or(0);
    let mut fused = x.ndim() == 4
        && x.dtype().category() == Category::Float
        && x.dims()[3] <= NORM_ROPE_MAX
        && integer(positions)
        && positions.dims() == [x.dims()[0]];
    if let Some((p, slots)) = pool {
        fused &= p.ndim() == 4
            && p.dtype() == x.dtype()
            && x.ndim() == 4
            && p.dims()[1] == x.dims()[1]
            && p.dims()[3] == x.dims()[3]
            && integer(slots)
            && slots.dims() == [x.dims()[0], x.dims()[2]];
    }
    if let Some((w, _)) = norm {
        fused &= w.dtype() == x.dtype() && w.ndim() == 1 && w.size() == x.dims()[x.ndim() - 1];
    }
    let freqs_valid = rotation
        .freqs
        .is_none_or(|f| f.slot_error().is_none() && f.ndim() == 1 && f.size() == rdims / 2);
    let dims_valid =
        rdims > 0 && rdims.is_multiple_of(2) && x.ndim() > 0 && rdims <= x.dims()[x.ndim() - 1];
    if !fused || !freqs_valid || !dims_valid || rotation.base.is_some() == rotation.freqs.is_some()
    {
        // The composition (which also reports invalid arguments).
        return norm_rope_at_graph(x, norm, rotation, positions, pool);
    }
    let mut inputs = Vec::with_capacity(6);
    if let Some((p, slots)) = pool {
        inputs.push(p.clone());
        inputs.push(astype(slots, DType::I32)?);
    }
    inputs.push(x.clone());
    inputs.push(match norm {
        Some((w, _)) => w.clone(),
        None => scalar(1.0, x.dtype())?,
    });
    inputs.push(astype(positions, DType::I32)?);
    if let Some(f) = rotation.freqs {
        inputs.push(astype(f, DType::F32)?);
    }
    let op = FastOp::NormRope {
        eps: norm.map(|(_, eps)| eps.to_bits()),
        dims: rdims,
        traditional: rotation.traditional,
        base: rotation.base.unwrap_or(1.0).to_bits(),
        scale: rotation.scale.to_bits(),
        offset: 0,
        cache: pool.is_some(),
        positions: true,
        paged: pool.is_some(),
    };
    one(op, inputs)
}

/// [`norm_rope_at`] composed of [`rms_norm`], [`rope`] and [`paged_write`].
fn norm_rope_at_graph(
    x: &Array,
    norm: Option<(&Array, f32)>,
    rotation: Rotation<'_>,
    positions: &Array,
    pool: Option<(&Array, &Array)>,
) -> Result<Array> {
    let rdims = usize::try_from(rotation.dims).map_err(|_| {
        Error::InvalidArgument(format!(
            "norm_rope_at: dims must not be negative, got {}",
            rotation.dims
        ))
    })?;
    let x = match norm {
        Some((w, eps)) => rms_norm(x, Some(w), eps)?,
        None => x.clone(),
    };
    let r = rope(
        &x,
        rdims,
        rotation.traditional,
        rotation.base,
        rotation.scale,
        positions,
        rotation.freqs,
    )?;
    match pool {
        Some((p, slots)) => {
            if r.ndim() != 4 {
                return Err(Error::InvalidArgument(format!(
                    "norm_rope_at: a pool takes x of [B, H, L, D], got {:?}",
                    r.dims()
                )));
            }
            paged_write(p, &crate::ops::imp::transpose(&r, &[0, 2, 1, 3])?, slots)
        }
        None => Ok(r),
    }
}

/// [`norm_rope`] composed of [`rms_norm`], [`rope`] and [`crate::slice_update`].
fn norm_rope_graph(
    x: &Array,
    norm: Option<(&Array, f32)>,
    rotation: Rotation<'_>,
    offset: usize,
    cache: Option<&Array>,
) -> Result<Array> {
    let rdims = usize::try_from(rotation.dims).map_err(|_| {
        Error::InvalidArgument(format!(
            "norm_rope: dims must not be negative, got {}",
            rotation.dims
        ))
    })?;
    let x = match norm {
        Some((w, eps)) => rms_norm(x, Some(w), eps)?,
        None => x.clone(),
    };
    let r = rope(
        &x,
        rdims,
        rotation.traditional,
        rotation.base,
        rotation.scale,
        &Array::from(offset as i32),
        rotation.freqs,
    )?;
    match cache {
        Some(c) => {
            let mut region = vec![SliceArg::full(); 4];
            region[2] = SliceArg::new(
                Some(offset as isize),
                Some((offset + r.dims()[2]) as isize),
                1,
            );
            crate::ops::imp::slice_update(c, &r, &region)
        }
        None => Ok(r),
    }
}

/// The body of [`crate::fast::paged_attention`].
pub(crate) fn paged_attention(
    q: &Array,
    k_cache: &Array,
    v_cache: &Array,
    block_tables: &Array,
    lengths: &Array,
    scale: f32,
    options: &crate::fast::AttentionOptions<'_>,
) -> Result<Array> {
    let invalid = |msg: String| Err(Error::InvalidArgument(format!("paged_attention: {msg}")));
    floating("paged_attention", q.dtype())?;
    if matches!(options.mask, AttentionMask::Array(_)) {
        return invalid(
            "an array mask is not supported (the attention is causal by lengths)".into(),
        );
    }
    let window = match options.window {
        Some(w) if w < 1 => return invalid(format!("the window must be at least 1, got {w}")),
        Some(w) => w as u32,
        None => 0,
    };
    if q.ndim() != 4 || k_cache.ndim() != 4 || k_cache.dims() != v_cache.dims() {
        return invalid(format!(
            "q must be [B, Hq, L, D] and the caches [blocks, Hkv, block_size, D], got {:?}, \
             {:?}, {:?}",
            q.dims(),
            k_cache.dims(),
            v_cache.dims()
        ));
    }
    let (b, hq, d) = (q.dims()[0], q.dims()[1], q.dims()[3]);
    let hkv = k_cache.dims()[1];
    if k_cache.dims()[3] != d || hkv == 0 || hq % hkv != 0 {
        return invalid(format!(
            "q's heads ({hq}) must be a multiple of the caches' ({hkv}), with head size {d}"
        ));
    }
    let integer = |a: &Array| matches!(a.dtype().category(), Category::Signed | Category::Unsigned);
    if block_tables.ndim() != 2 || block_tables.dims()[0] != b || !integer(block_tables) {
        return invalid(format!(
            "block_tables must be [{b}, max_blocks] integers, got {} {:?}",
            block_tables.dtype(),
            block_tables.dims()
        ));
    }
    if lengths.dims() != [b] || !integer(lengths) {
        return invalid(format!(
            "lengths must be [{b}] integers, got {} {:?}",
            lengths.dtype(),
            lengths.dims()
        ));
    }
    if k_cache.dims()[0] == 0 {
        return invalid("the caches hold no blocks".into());
    }
    if let Some(s) = options.sinks
        && (s.ndim() != 1 || s.size() != hq)
    {
        return invalid(format!("sinks must be [{hq}], got {:?}", s.dims()));
    }
    let dtype = q.dtype();
    let mut inputs = vec![
        q.clone(),
        astype(k_cache, dtype)?,
        astype(v_cache, dtype)?,
        astype(block_tables, DType::I32)?,
        astype(lengths, DType::I32)?,
    ];
    if let Some(s) = options.sinks {
        inputs.push(astype(s, dtype)?);
    }
    let op = FastOp::PagedAttention {
        scale: scale.to_bits(),
        window,
        sinks: options.sinks.is_some(),
    };
    // The kernels use 32-bit offsets into the caches.
    let small = k_cache.size() < u32::MAX as usize;
    if matches!(d, 64 | 128 | 256 | 512) && k_cache.dims()[2].is_power_of_two() && small {
        one(op, inputs)
    } else {
        Ok(op.fallback(&inputs)?.swap_remove(0))
    }
}

/// The largest expert count [`moe_route`]'s kernel takes (one thread per expert).
const MOE_ROUTE_MAX: usize = 1024;
/// The reduction length from which a sum over the second-to-last axis leaves
/// `col_reduce_small`, whose order [`weighted_sum`]'s kernel follows.
const WEIGHTED_SUM_MAX: usize = 32;

/// The body of [`crate::fast::moe_route`].
pub(crate) fn moe_route(probs: &Array, k: i32, normalize: bool) -> Result<(Array, Array)> {
    floating("moe_route", probs.dtype())?;
    let e = probs.dims().last().copied().unwrap_or(0);
    let k = usize::try_from(k).ok().filter(|k| (1..=e).contains(k));
    let Some(k) = k else {
        return Err(Error::InvalidArgument(format!(
            "moe_route: k must be in 1..={e} for probabilities of shape {:?}",
            probs.dims()
        )));
    };
    let op = FastOp::MoeRoute { k, normalize };
    let inputs = vec![probs.clone()];
    // The sum of more than 64 scores leaves `row_reduce_small`, whose order the kernel
    // follows.
    let mut out = if e <= MOE_ROUTE_MAX && (!normalize || k <= 64) {
        record_or_fallback(op, inputs)?
    } else {
        op.fallback(&inputs)?
    };
    let scores = out.pop().expect("two outputs");
    Ok((out.pop().expect("two outputs"), scores))
}

/// The longest window (`L + K − 1` positions) [`causal_conv1d_slots`]'s kernel holds per
/// thread.
const CONV_SLOTS_WINDOW: usize = 64;

/// The body of [`crate::fast::causal_conv1d_slots`].
pub(crate) fn causal_conv1d_slots(
    x: &Array,
    w: &Array,
    pool: &Array,
    slots: &Array,
    silu: bool,
) -> Result<(Array, Array)> {
    floating("causal_conv1d_slots", x.dtype())?;
    let k = w.dims().get(1).copied().unwrap_or(0);
    let fits = x.ndim() == 3
        && w.ndim() == 3
        && w.dims()[0] == x.dims()[2]
        && w.dims()[2] == 1
        && k >= 1
        && pool.ndim() == 3
        && pool.dims()[1] == k - 1
        && pool.dims()[2] == x.dims()[2]
        && slots.dims() == [x.dims()[0]]
        && matches!(
            slots.dtype().category(),
            Category::Signed | Category::Unsigned
        );
    if !fits {
        return Err(Error::InvalidArgument(format!(
            "causal_conv1d_slots: x must be [B, L, C], w [C, K, 1], pool [slots, K - 1, C] and \
             slots [B] integers, got {:?}, {:?}, {:?} and {} {:?}",
            x.dims(),
            w.dims(),
            pool.dims(),
            slots.dtype(),
            slots.dims()
        )));
    }
    let inputs = vec![
        x.clone(),
        w.clone(),
        pool.clone(),
        astype(slots, DType::I32)?,
    ];
    let op = FastOp::ConvSlots { silu };
    let same = w.dtype() == x.dtype() && pool.dtype() == x.dtype();
    let mut out = if same && x.dims()[1] + k - 1 <= CONV_SLOTS_WINDOW {
        record_or_fallback(op, inputs)?
    } else {
        op.fallback(&inputs)?
    };
    let pool = out.pop().expect("two outputs");
    Ok((out.pop().expect("two outputs"), pool))
}

/// The body of [`crate::fast::weighted_sum`].
pub(crate) fn weighted_sum(x: &Array, w: &Array) -> Result<Array> {
    let n = x.ndim();
    if n < 2 || w.dims() != &x.dims()[..n - 1] {
        return Err(Error::InvalidArgument(format!(
            "weighted_sum: x must be [..., k, D] and w [..., k], got {:?} and {:?}",
            x.dims(),
            w.dims()
        )));
    }
    let k = x.dims()[n - 2];
    let fused = x.dtype().category() == Category::Float && w.dtype() == x.dtype();
    if fused && (1..WEIGHTED_SUM_MAX).contains(&k) {
        return one(FastOp::WeightedSum, vec![x.clone(), w.clone()]);
    }
    let w = expand_dims(w, -1)?;
    sum(&multiply(x, &w)?, &[-2], false)
}

/// The body of [`crate::fast::paged_write`].
pub(crate) fn paged_write(cache: &Array, new: &Array, slots: &Array) -> Result<Array> {
    let invalid = |msg: String| Err(Error::InvalidArgument(format!("paged_write: {msg}")));
    let r = new.ndim();
    let fits = cache.ndim() == 4
        && matches!(r, 3 | 4)
        && new.dims()[r - 2] == cache.dims()[1]
        && new.dims()[r - 1] == cache.dims()[3];
    if !fits || slots.dims() != &new.dims()[..r - 2] {
        return invalid(format!(
            "cache must be [blocks, Hkv, block_size, D], new [T, Hkv, D] or [B, T, Hkv, D] \
             and slots its leading shape, got {:?}, {:?}, {:?}",
            cache.dims(),
            new.dims(),
            slots.dims()
        ));
    }
    if !matches!(
        slots.dtype().category(),
        Category::Signed | Category::Unsigned
    ) {
        return invalid(format!("slots must be integers, got {}", slots.dtype()));
    }
    let inputs = vec![
        cache.clone(),
        astype(new, cache.dtype())?,
        astype(slots, DType::I32)?,
    ];
    one(FastOp::PagedWrite, inputs)
}

/// The keys of every listed block per sequence, `[B, Hkv, max_blocks · block_size, D]`.
/// Block ids are clamped to `0..blocks`, as the kernels do.
fn paged_keys(cache: &Array, tables: &Array) -> Result<Array> {
    let (b, max_blocks) = (tables.dims()[0], tables.dims()[1]);
    let (blocks, hkv, bs, d) = (
        cache.dims()[0],
        cache.dims()[1],
        cache.dims()[2],
        cache.dims()[3],
    );
    let last = i32::try_from(blocks.saturating_sub(1)).unwrap_or(i32::MAX);
    let ids = ops::minimum(ops::maximum(reshape(tables, &[-1])?, 0i32)?, last)?;
    let gathered = crate::indexing::take(cache, &ids, Some(0))?; // [B·M, Hkv, bs, D]
    let gathered = reshape(
        &gathered,
        &[
            b as isize,
            max_blocks as isize,
            hkv as isize,
            bs as isize,
            d as isize,
        ],
    )?;
    let gathered = crate::ops::imp::transpose(&gathered, &[0, 2, 1, 3, 4])?;
    reshape(
        &gathered,
        &[
            b as isize,
            hkv as isize,
            (max_blocks * bs) as isize,
            d as isize,
        ],
    )
}

/// [`paged_attention`] from ordinary operations: every listed block gathered, then
/// attention with a mask of each sequence's positions.
fn paged_attention_graph(inputs: &[Array], scale: f32, window: u32) -> Result<Array> {
    let [q, k_cache, v_cache, tables, lengths] = &inputs[..5] else {
        unreachable!("five inputs")
    };
    let sinks = inputs.get(5);
    let (b, lq) = (q.dims()[0], q.dims()[2]);
    let (k, v) = (paged_keys(k_cache, tables)?, paged_keys(v_cache, tables)?);
    let s = k.dims()[2];
    // Lengths past the capacity see every listed position (clamped first, so that the
    // arithmetic below cannot wrap).
    let capacity = i32::try_from(s).unwrap_or(i32::MAX);
    let lengths = &ops::minimum(ops::maximum(lengths, 0i32)?, capacity)?;
    // Query `l` sees positions up to `lengths[b] − L + l`.
    let positions = reshape(
        &arange(0.0, s as f64, 1.0, DType::I32)?,
        &[1, 1, 1, s as isize],
    )?;
    let queries = reshape(
        &arange(0.0, lq as f64, 1.0, DType::I32)?,
        &[1, 1, lq as isize, 1],
    )?;
    let end = add(
        reshape(lengths, &[b as isize, 1, 1, 1])?,
        subtract(&queries, (lq - 1) as f64)?,
    )?;
    let mut mask = less(&positions, &end)?;
    if window > 0 {
        // Position `p` is in the window of the query whose last key is `end − 1` when
        // `p ≥ end − window`.
        mask = multiply(
            &mask,
            &crate::ops::imp::greater_equal(&positions, &subtract(&end, f64::from(window))?)?,
        )?;
    }
    // Positions no query of a sequence attends (before its first window, after its length)
    // may hold another sequence's keys, NaN included: their values are zeroed, so masked
    // probabilities (zero) never meet them (the kernels never read them).
    let lens = reshape(lengths, &[b as isize, 1, 1, 1])?;
    let mut live = less(&positions, &lens)?;
    if window > 0 {
        let start = subtract(&lens, (lq as u32 + window - 1) as f64)?;
        live = multiply(&live, &crate::ops::imp::greater_equal(&positions, &start)?)?;
    }
    let live = crate::ops::imp::transpose(&live, &[0, 1, 3, 2])?;
    let v = where_(&live, &v, 0.0)?;
    let options = crate::fast::AttentionOptions::default()
        .mask(&mask)
        .sinks(sinks);
    scaled_dot_product_attention(q, &k, &v, scale, &options)
}

/// [`paged_write`] from ordinary operations: the cache as one row per slot, the rows of
/// `slots` replaced. Out-of-range slots write a scratch row past the end, dropped after.
fn paged_write_graph(inputs: &[Array]) -> Result<Array> {
    let [cache, new, slots] = inputs else {
        unreachable!("three inputs")
    };
    // `[B, T, Hkv, D]` rows as `[B·T, Hkv, D]`.
    let r = new.ndim();
    let new = &reshape(
        new,
        &[-1, new.dims()[r - 2] as isize, new.dims()[r - 1] as isize],
    )?;
    let slots = &reshape(slots, &[-1])?;
    let (blocks, hkv, bs, d) = (
        cache.dims()[0],
        cache.dims()[1],
        cache.dims()[2],
        cache.dims()[3],
    );
    let rows = reshape(
        &crate::ops::imp::transpose(cache, &[0, 2, 1, 3])?,
        &[(blocks * bs) as isize, hkv as isize, d as isize],
    )?;
    let end = i32::try_from(blocks * bs)
        .map_err(|_| Error::InvalidArgument("paged_write: more than 2^31 slots".into()))?;
    let slots = where_(
        less(slots, 0i32)?,
        end,
        where_(less(slots, end)?, slots, end)?,
    )?;
    let scratch = zeros(&[1, hkv, d], rows.dtype())?;
    let rows = crate::indexing::concatenate(&[rows, scratch], 0)?;
    let at = broadcast_to(&reshape(&slots, &[-1, 1, 1])?, new.dims())?;
    let rows = crate::indexing::put_along_axis(&rows, &at, new, 0)?;
    let rows = slice(
        &rows,
        &[
            SliceArg::new(Some(0), Some(end as isize), 1),
            SliceArg::full(),
            SliceArg::full(),
        ],
    )?;
    let rows = reshape(
        &rows,
        &[blocks as isize, bs as isize, hkv as isize, d as isize],
    )?;
    crate::ops::imp::transpose(&rows, &[0, 2, 1, 3])
}

/// The routing key of an attention call from its shapes, dtype and options, validated as
/// the op validates them (the mask's and the sinks' shapes and dtypes).
pub(crate) fn attention_key(
    qs: &[usize],
    ks: &[usize],
    vs: &[usize],
    dtype: DType,
    options: &crate::fast::AttentionOptions<'_>,
    target: Target,
) -> Result<RouteKey> {
    let invalid = |msg: String| {
        Err(Error::InvalidArgument(format!(
            "scaled_dot_product_attention: {msg}"
        )))
    };
    if [qs, ks, vs].iter().any(|s| s.len() != 4) {
        return invalid(format!(
            "q, k and v must be 4-D, got {qs:?}, {ks:?} and {vs:?}"
        ));
    }
    if ks[0] != qs[0] || vs[0] != qs[0] || qs[3] != ks[3] || ks[1] != vs[1] || ks[2] != vs[2] {
        return invalid(format!("incompatible shapes {qs:?}, {ks:?} and {vs:?}"));
    }
    if ks[1] == 0 || !qs[1].is_multiple_of(ks[1]) {
        return invalid(format!(
            "the query heads ({}) must be a multiple of the key heads ({})",
            qs[1], ks[1]
        ));
    }
    floating("scaled_dot_product_attention", dtype)?;
    let (mask, bool_mask) = match options.mask {
        AttentionMask::None => (MaskKind::None, false),
        AttentionMask::Causal => (MaskKind::Causal, false),
        AttentionMask::Array(m) => {
            if m.ndim() > 4 {
                return invalid(format!(
                    "the mask must have at most 4 dimensions, got {:?}",
                    m.dims()
                ));
            }
            if m.dtype() != DType::Bool && crate::promote_types(m.dtype(), dtype) != dtype {
                return invalid(format!("a {} mask does not promote to {dtype}", m.dtype()));
            }
            let full = [qs[0], qs[1], qs[2], ks[2]];
            let fits = m
                .dims()
                .iter()
                .rev()
                .zip(full.iter().rev())
                .all(|(&a, &b)| a == b || a == 1);
            if !fits {
                return invalid(format!(
                    "the mask {:?} does not broadcast to {full:?}",
                    m.dims()
                ));
            }
            (MaskKind::Array, m.dtype() == DType::Bool)
        }
    };
    if let Some(s) = options.sinks
        && (s.ndim() != 1 || s.size() != qs[1] || crate::promote_types(s.dtype(), dtype) != dtype)
    {
        return invalid(format!(
            "sinks must be [{}] of a type promoting to {dtype}",
            qs[1]
        ));
    }
    let window = match options.window {
        Some(w) if w < 1 => return invalid(format!("the window must be at least 1, got {w}")),
        // A window of all the keys is plain causal attention (the same path).
        Some(w) if w as usize >= ks[2] && matches!(options.mask, AttentionMask::Causal) => None,
        Some(w) => Some(w as usize),
        None => None,
    };
    Ok(RouteKey {
        b: qs[0],
        hq: qs[1],
        hkv: ks[1],
        lq: qs[2],
        lk: ks[2],
        d: qs[3],
        dv: vs[3],
        dtype,
        mask,
        bool_mask,
        sinks: options.sinks.is_some(),
        window,
        cap: options.max_score_bytes,
        target,
    })
}

/// Where attention over `dtype` runs on the current stream.
fn attention_target(dtype: DType, size: usize) -> Target {
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    if default_stream().device.kind == DeviceKind::Cuda {
        return Target::Cuda;
    }
    if on_gpu(dtype, size.max(1)) {
        Target::Gpu {
            class: crate::gpu::class(),
        }
    } else {
        Target::Cpu
    }
}

/// The body of [`crate::fast::plan_attention`].
pub(crate) fn plan_attention(
    q: &[i32],
    k: &[i32],
    v: &[i32],
    dtype: DType,
    options: &crate::fast::AttentionOptions<'_>,
    target: Option<Target>,
) -> Result<crate::fast::AttentionPlan> {
    let dims = |s: &[i32]| -> Result<Vec<usize>> {
        s.iter()
            .map(|&d| {
                usize::try_from(d).map_err(|_| {
                    Error::InvalidArgument(format!(
                        "plan_attention: dimensions must not be negative, got {s:?}"
                    ))
                })
            })
            .collect()
    };
    let (qs, ks, vs) = (dims(q)?, dims(k)?, dims(v)?);
    let size = qs
        .iter()
        .try_fold(1usize, |n, &dim| n.checked_mul(dim))
        .ok_or_else(|| Error::InvalidArgument("plan_attention: query size overflow".into()))?;
    let key = attention_key(
        &qs,
        &ks,
        &vs,
        dtype,
        options,
        target.unwrap_or_else(|| attention_target(dtype, size)),
    )?;
    let plan = plan::plan(&key)?;
    let as_i32 = |n: usize| i32::try_from(n).unwrap_or(i32::MAX);
    let kernel = match &plan.route {
        Route::Vector(groups) => {
            let (mut passes, mut blocks) = (1u8, 1usize);
            for g in groups {
                if let GroupKind::Vector {
                    passes: p,
                    blocks: b,
                    ..
                } = g.kind
                {
                    passes = passes.max(p);
                    blocks = blocks.max(b);
                }
            }
            crate::fast::AttentionKernel::Vector {
                passes,
                blocks: as_i32(blocks),
                dispatches: as_i32(groups.len()),
            }
        }
        Route::Tiled => crate::fast::AttentionKernel::Tiled,
        Route::Composed { rows } if *rows < key.lq => {
            crate::fast::AttentionKernel::ComposedBlocks {
                rows: as_i32(*rows),
            }
        }
        Route::Composed { .. } => crate::fast::AttentionKernel::Composed,
        Route::Blocked { rows } => crate::fast::AttentionKernel::BlockedD512 {
            rows: as_i32(*rows),
        },
    };
    Ok(crate::fast::AttentionPlan {
        kernel,
        scratch_bytes: plan.scratch,
        max_intermediate_bytes: plan.max_intermediate,
        capped: plan.capped,
    })
}

/// The body of [`crate::fast::scaled_dot_product_attention`]: validates, plans, and runs
/// the plan.
pub(crate) fn scaled_dot_product_attention(
    q: &Array,
    k: &Array,
    v: &Array,
    scale: f32,
    options: &crate::fast::AttentionOptions<'_>,
) -> Result<Array> {
    if [q, k, v].iter().any(|a| a.ndim() != 4) {
        return Err(Error::InvalidArgument(format!(
            "scaled_dot_product_attention: q, k and v must be 4-D, got {:?}, {:?} and {:?}",
            q.dims(),
            k.dims(),
            v.dims()
        )));
    }
    let dtype = crate::promote_types(crate::promote_types(q.dtype(), k.dtype()), v.dtype());
    let key = attention_key(
        q.dims(),
        k.dims(),
        v.dims(),
        dtype,
        options,
        attention_target(dtype, q.size()),
    )?;
    // No queries: an empty result. No keys: every query's weighted sum is empty (a sink
    // takes all the weight), so zeros.
    if key.lq == 0 || key.lk == 0 {
        let (qs, vs) = (q.dims(), v.dims());
        return Ok(crate::ops::zeros([qs[0], qs[1], qs[2], vs[3]], dtype));
    }
    let plan = plan::plan(&key)?;
    let (qs, ks) = (q.dims(), k.dims());
    let (q, k, v) = (astype(q, dtype)?, astype(k, dtype)?, astype(v, dtype)?);
    let mask = match options.mask {
        AttentionMask::Array(m) => {
            let m = if m.dtype() == DType::Bool {
                m.clone()
            } else {
                astype(m, dtype)?
            };
            Some(broadcast_to(&m, &[qs[0], qs[1], qs[2], ks[2]])?)
        }
        _ => None,
    };
    let sinks = match options.sinks {
        Some(s) => Some(astype(s, dtype)?),
        None => None,
    };
    let call = Call {
        key: &key,
        scale,
        q: &q,
        k: &k,
        v: &v,
        mask: mask.as_ref(),
        sinks: sinks.as_ref(),
    };
    match &plan.route {
        Route::Tiled => call.fused(0, key.lq, key.lk, Kernel::Tiled),
        Route::Vector(groups) => {
            if let [g] = groups.as_slice()
                && g.start == 0
                && g.end == key.lq
                && g.keys == key.lk
            {
                return call.group(g);
            }
            let outs = groups
                .iter()
                .map(|g| call.group(g))
                .collect::<Result<Vec<_>>>()?;
            crate::indexing::concatenate(&outs, 2)
        }
        Route::Composed { rows } | Route::Blocked { rows } => {
            let merged = matches!(plan.route, Route::Blocked { .. });
            let rows = (*rows).max(1);
            let mut outs: Vec<Array> = Vec::with_capacity(key.lq.div_ceil(rows));
            let mut start = 0;
            while start < key.lq {
                let end = (start + rows).min(key.lq);
                // Each block's queries wait for the previous block's output, so one
                // block's scores are live at a time.
                let after = outs.last().cloned();
                outs.push(call.composed(start, end, after, merged)?);
                start = end;
            }
            if outs.len() == 1 {
                Ok(outs.pop().expect("one block"))
            } else {
                crate::indexing::concatenate(&outs, 2)
            }
        }
    }
}

/// A kernel choice for [`Call::fused`].
#[derive(Clone, Copy)]
enum Kernel {
    Tiled,
    Vector {
        passes: u8,
        blocks: usize,
        gqa_kernel: bool,
        tk1: bool,
    },
}

/// One validated attention call, ready to run parts of.
struct Call<'a> {
    key: &'a RouteKey,
    scale: f32,
    q: &'a Array,
    k: &'a Array,
    v: &'a Array,
    /// Broadcast to `[B, Hq, Lq, Lk]`.
    mask: Option<&'a Array>,
    sinks: Option<&'a Array>,
}

impl Call<'_> {
    /// Queries `rows`, keys `keys` and the mask's matching part.
    fn slices(
        &self,
        rows: (usize, usize),
        keys: (usize, usize),
    ) -> Result<(Array, Array, Array, Option<Array>)> {
        let range = |(a, b): (usize, usize)| SliceArg::new(Some(a as isize), Some(b as isize), 1);
        let whole_q = rows == (0, self.key.lq);
        let whole_k = keys == (0, self.key.lk);
        let full = SliceArg::full;
        let q = match whole_q {
            true => self.q.clone(),
            false => slice(self.q, &[full(), full(), range(rows), full()])?,
        };
        let (k, v) = match whole_k {
            true => (self.k.clone(), self.v.clone()),
            false => (
                slice(self.k, &[full(), full(), range(keys), full()])?,
                slice(self.v, &[full(), full(), range(keys), full()])?,
            ),
        };
        let mask = match self.mask {
            Some(m) if !(whole_q && whole_k) => {
                Some(slice(m, &[full(), full(), range(rows), range(keys)])?)
            }
            other => other.cloned(),
        };
        Ok((q, k, v, mask))
    }

    /// The fused kernel over query rows `start..start + rows` and the first `keys` keys
    /// (`rows`, `keys` the whole call when `start == 0` and they are `Lq`, `Lk`).
    fn fused(&self, start: usize, end: usize, keys: usize, kernel: Kernel) -> Result<Array> {
        let (q, k, v, mask) = self.slices((start, end), (0, keys))?;
        let (passes, blocks, gqa_kernel, tk1) = match kernel {
            Kernel::Tiled => (0, 1, false, false),
            Kernel::Vector {
                passes,
                blocks,
                gqa_kernel,
                tk1,
            } => (passes, blocks, gqa_kernel, tk1),
        };
        // Under gradient tracing the tiled kernel keeps each row's log-sum-exp for MLX's
        // backward, which covers neither masks, sinks nor windows.
        let lse = passes == 0
            && mask.is_none()
            && self.sinks.is_none()
            && self.key.window.is_none()
            && matches!(q.dtype(), DType::F32 | DType::F16 | DType::BF16)
            && crate::transforms::in_reverse();
        let op = FastOp::Attention {
            scale: self.scale.to_bits(),
            causal: self.key.mask == MaskKind::Causal,
            mask: mask.is_some(),
            sinks: self.sinks.is_some(),
            window: self.key.window.map_or(0, |w| w as u32),
            passes,
            blocks: blocks as u32,
            gqa_kernel,
            tk1,
            lse,
        };
        let mut inputs = vec![q, k, v];
        inputs.extend(mask);
        inputs.extend(self.sinks.cloned());
        Ok(Array::from_op(Primitive::Fast(op), inputs)?.swap_remove(0))
    }

    /// One dispatch group of the vector schedule.
    fn group(&self, g: &plan::Group) -> Result<Array> {
        match g.kind {
            GroupKind::Vector {
                passes,
                blocks,
                gqa_kernel,
                tk1,
            } => self.fused(
                g.start,
                g.end,
                g.keys,
                Kernel::Vector {
                    passes,
                    blocks,
                    gqa_kernel,
                    tk1,
                },
            ),
            GroupKind::Composed => {
                let (q, k, v, mask) = self.slices((g.start, g.end), (0, g.keys))?;
                let mut inputs = vec![q, k, v];
                let has_mask = mask.is_some();
                inputs.extend(mask);
                inputs.extend(self.sinks.cloned());
                attention_graph(
                    &inputs,
                    self.scale,
                    self.key.mask == MaskKind::Causal,
                    has_mask,
                    self.sinks.is_some(),
                    None,
                    self.key.window,
                    false,
                )
            }
        }
    }

    /// The composition over query rows `start..end`, with the keys those rows see (the
    /// causal prefix, cut to the window), evaluated after `after` when given.
    fn composed(
        &self,
        start: usize,
        end: usize,
        after: Option<Array>,
        merged: bool,
    ) -> Result<Array> {
        let key = self.key;
        let causal = key.mask == MaskKind::Causal;
        // Under a causal mask, row `i` sees keys up to `i + Lk − Lq`.
        let hi = match causal {
            true => (key.lk + end).saturating_sub(key.lq).clamp(1, key.lk),
            false => key.lk,
        };
        // The window of row `start` begins at key `start + Lk − Lq − window + 1`.
        let lo = match key.window {
            Some(w) => (start + key.lk).saturating_sub(key.lq + w - 1).min(hi - 1),
            None => 0,
        };
        let offset = (start + key.lk) as isize - key.lq as isize - lo as isize;
        let (mut q, k, v, mask) = self.slices((start, end), (lo, hi))?;
        if let Some(prev) = after {
            q = crate::primitive::depends(&q, &[prev])?;
        }
        let mut inputs = vec![q, k, v];
        let has_mask = mask.is_some();
        inputs.extend(mask);
        inputs.extend(self.sinks.cloned());
        attention_graph(
            &inputs,
            self.scale,
            causal,
            has_mask,
            self.sinks.is_some(),
            Some(offset),
            key.window,
            merged,
        )
    }
}

/// Whether a recorded attention node's kernel choice fits its inputs (the planner's
/// choices always do; this guards nodes built through `graph::from_primitive`).
fn attention_config(op: &FastOp, inputs: &[Array]) -> bool {
    let FastOp::Attention {
        causal,
        mask,
        sinks,
        window,
        passes,
        blocks,
        gqa_kernel,
        tk1,
        ..
    } = *op
    else {
        return false;
    };
    if window > 0 && (!causal || mask || gqa_kernel) {
        return false;
    }
    let (q, k, v) = (&inputs[0], &inputs[1], &inputs[2]);
    let (lq, lk, d, dv) = (q.dims()[2], k.dims()[2], q.dims()[3], v.dims()[3]);
    let gqa = q.dims()[1] / k.dims()[1];
    if lq == 0 || lk == 0 {
        return false;
    }
    match passes {
        0 => plan::tiled_head(d, dv) && (!causal || lq <= lk) && !gqa_kernel && !tk1,
        1 | 2 => {
            let vector = lq <= 8 && lq <= lk && plan::vector_head(d, dv) && (d != 512 || lq == 1);
            let two = passes == 1
                || ((1..=1024).contains(&blocks)
                    && 32 * gqa * lq <= 1024
                    && (!gqa_kernel
                        || (lq == 1
                            && !mask
                            && !sinks
                            && d == dv
                            && ((gqa == 8 && (d == 64 || d == 128))
                                || ((gqa == 12 || gqa == 16) && d == 128))))
                    && (!tk1 || (!gqa_kernel && plan::tk1_variant(q.dtype(), d, dv))));
            vector && two && (passes == 2 || (!gqa_kernel && !tk1))
        }
        _ => false,
    }
}

/// Query and key rows per tile of the attention backward (MLX's `sdpa_vjp_blocks`).
pub(crate) const VJP_BLOCK: usize = 1024;

/// Precision of dS and its two derivative products; unscaled scores always use float32.
pub(crate) fn attention_grad_dtype(dtype: DType) -> DType {
    match dtype {
        DType::F16 => DType::F32,
        other => other,
    }
}

/// MLX's attention backward (`ScaledDotProductAttentionVJP`, `sdpa_vjp_blocked`) from the
/// forward's output `o` and log-sum-exp `lse`: per query × key tile, `S = Q·Kᵀ` and
/// `dP = dO·Vᵀ`, `P = exp(scale·S − lse)` and `dS = P ⊙ (dP − δ) ·
/// scale` from float32 (`δ = rowsum(O ⊙ dO)`), then `dQ += dS·K`, `dK += dSᵀ·Q` and `dV +=
/// Pᵀ·dO` accumulated in float32, the query heads of a key head summed. Causal tiles wholly
/// above the diagonal are skipped. For float16 inputs, S, dS, and the dQ/dK products
/// stay in float32 until the final cast. Returns `(dq, dk, dv)` in the inputs' dtype.
fn attention_vjp_graph(
    inputs: &[Array],
    o: &Array,
    lse: &Array,
    dout: &Array,
    scale: f32,
    causal: bool,
) -> Result<Vec<Array>> {
    let (q, k, v) = (&inputs[0], &inputs[1], &inputs[2]);
    let dtype = q.dtype();
    let (b, hq, lq, d) = (q.dims()[0], q.dims()[1], q.dims()[2], q.dims()[3]);
    let (hkv, lk, dv) = (k.dims()[1], k.dims()[2], v.dims()[3]);
    let rep = hq / hkv;
    let i = |n: usize| n as isize;
    let f32 = |a: &Array| astype(a, DType::F32);
    let grad_dtype = attention_grad_dtype(dtype);
    let q = &astype(q, grad_dtype)?;
    let k = &astype(k, grad_dtype)?;
    let delta = sum(&multiply(&f32(o)?, &f32(dout)?)?, &[-1], true)?;
    // A key head's grouped queries as one block of rows (`[B, Hkv, rep·L, ·]`): no
    // broadcast of the keys, and dK = dSᵀ·Q sums the group in its contraction.
    let tile = |a: &Array, from: usize, to: usize, w: usize| -> Result<Array> {
        let a = match (from, to) {
            (0, end) if end == lq => a.clone(),
            _ => slice(
                a,
                &[
                    SliceArg::full(),
                    SliceArg::full(),
                    SliceArg::new(Some(from as isize), Some(to as isize), 1),
                    SliceArg::full(),
                ],
            )?,
        };
        reshape(&a, &[i(b), i(hkv), i(rep * (to - from)), i(w)])
    };
    let keys = |a: &Array, from: usize, to: usize| -> Result<Array> {
        match (from, to) {
            (0, end) if end == lk => Ok(a.clone()),
            _ => slice(
                a,
                &[
                    SliceArg::full(),
                    SliceArg::full(),
                    SliceArg::new(Some(from as isize), Some(to as isize), 1),
                    SliceArg::full(),
                ],
            ),
        }
    };
    let swap = |a: &Array| crate::ops::imp::transpose(a, &[0, 1, 3, 2]);
    let diag = lk as isize - lq as isize;
    let blocks = lk.div_ceil(VJP_BLOCK);
    let mut dq_rows: Vec<Array> = Vec::new();
    let mut dk_acc: Vec<Option<Array>> = vec![None; blocks];
    let mut dv_acc: Vec<Option<Array>> = vec![None; blocks];
    for i0 in (0..lq).step_by(VJP_BLOCK) {
        let i1 = (i0 + VJP_BLOCK).min(lq);
        let n = i1 - i0;
        let (qi, doi) = (tile(q, i0, i1, d)?, tile(dout, i0, i1, dv)?);
        let (lsei, deltai) = (tile(lse, i0, i1, 1)?, tile(&delta, i0, i1, 1)?);
        let mut dq_i: Option<Array> = None;
        for (t, j0) in (0..lk).step_by(VJP_BLOCK).enumerate() {
            let j1 = (j0 + VJP_BLOCK).min(lk);
            if causal && j0 as isize > i1 as isize - 1 + diag {
                continue;
            }
            let (kj, vj) = (keys(k, j0, j1)?, keys(v, j0, j1)?);
            let s = crate::ops::imp::matmul(&f32(&qi)?, &swap(&f32(&kj)?)?)?;
            let dp = crate::ops::imp::matmul(&doi, &swap(&vj)?)?;
            // P and dS over the tile (`[B·Hkv, rep·n, keys]`).
            let g = b * hkv;
            let flat = |a: &Array, w: usize| reshape(a, &[i(g), i(rep * n), i(w)]);
            let mut out = attention_ds_graph(
                &[
                    flat(&s, j1 - j0)?,
                    flat(&dp, j1 - j0)?,
                    flat(&lsei, 1)?,
                    flat(&deltai, 1)?,
                ],
                scale,
                causal,
                n,
                (i0 as isize + diag) as i32,
                j0 as u32,
            )?;
            let shape = [i(b), i(hkv), i(rep * n), i(j1 - j0)];
            let p = reshape(&out.pop().expect("p"), &shape)?;
            let ds = astype(&reshape(&out.pop().expect("ds"), &shape)?, grad_dtype)?;
            let dq_t = f32(&crate::ops::imp::matmul(&ds, &kj)?)?;
            dq_i = Some(match dq_i {
                Some(acc) => add(&acc, &dq_t)?,
                None => dq_t,
            });
            let dk_t = f32(&crate::ops::imp::matmul(&swap(&ds)?, &qi)?)?;
            let dv_t = f32(&crate::ops::imp::matmul(&swap(&p)?, &doi)?)?;
            for (acc, x) in [(&mut dk_acc[t], dk_t), (&mut dv_acc[t], dv_t)] {
                *acc = Some(match acc.take() {
                    Some(a) => add(&a, &x)?,
                    None => x,
                });
            }
        }
        let dq_i = match dq_i {
            Some(x) => x,
            None => crate::ops::imp::zeros(&[b, hkv, rep * n, d], DType::F32)?,
        };
        dq_rows.push(reshape(&dq_i, &[i(b), i(hq), i(n), i(d)])?);
    }
    let fill = |acc: Vec<Option<Array>>, w: usize| -> Result<Vec<Array>> {
        acc.into_iter()
            .enumerate()
            .map(|(t, a)| match a {
                Some(a) => Ok(a),
                None => {
                    let n = (lk - t * VJP_BLOCK).min(VJP_BLOCK);
                    crate::ops::imp::zeros(&[b, hkv, n, w], DType::F32)
                }
            })
            .collect()
    };
    let cat = |parts: Vec<Array>| crate::indexing::concatenate(&parts, 2);
    let (dq, dk, dvv) = (
        cat(dq_rows)?,
        cat(fill(dk_acc, d)?)?,
        cat(fill(dv_acc, dv)?)?,
    );
    Ok(vec![
        astype(&dq, dtype)?,
        astype(&dk, dtype)?,
        astype(&dvv, dtype)?,
    ])
}

/// One tile of the attention backward (MLX's `sdpa_vjp_ds`) as a graph: `ds` in
/// `s`'s dtype and `p` in `dp`'s dtype. `s` and `dp` have shape `[G, R, C]` (row `r·n + l`
/// is query `l` of group member `r`), and `lse` and `delta` are float32 `[G, R, 1]`. Under `causal`,
/// key `kpos0 + c` is hidden from query position `qpos0 + l` when it is later.
fn attention_ds_graph(
    inputs: &[Array],
    scale: f32,
    causal: bool,
    n: usize,
    qpos0: i32,
    kpos0: u32,
) -> Result<Vec<Array>> {
    let (s, dp, lse, delta) = (&inputs[0], &inputs[1], &inputs[2], &inputs[3]);
    let dtype = s.dtype();
    let (rows, cols) = (s.dims()[1], s.dims()[2]);
    let f32 = |a: &Array| astype(a, DType::F32);
    let logit = subtract(&multiply(&f32(s)?, f64::from(scale))?, lse)?;
    // A fully masked row (lse = -inf) gives 0, not NaN.
    let live = crate::ops::imp::greater(lse, f64::NEG_INFINITY)?;
    let mut p = where_(&live, &exp(&logit)?, 0.0)?;
    if causal {
        let l = (0..rows)
            .map(|r| qpos0 + (r % n) as i32)
            .collect::<Vec<_>>();
        let qpos = Array::from_slice(&l, [rows as i32, 1]);
        let kpos = expand_dims(
            &arange(
                f64::from(kpos0),
                f64::from(kpos0) + cols as f64,
                1.0,
                DType::I32,
            )?,
            0,
        )?;
        p = where_(&crate::ops::imp::greater_equal(&qpos, &kpos)?, &p, 0.0)?;
    }
    let ds = multiply(
        &multiply(&p, &subtract(&f32(dp)?, delta)?)?,
        f64::from(scale),
    )?;
    Ok(vec![astype(&ds, dtype)?, astype(&p, dp.dtype())?])
}

/// Each query row's log-sum-exp of its scaled (and, under `causal`, masked) scores,
/// `[B, Hq, Lq, 1]` float32: what the tiled kernel writes for the backward. A row that sees
/// no key gives `-inf`.
fn attention_lse(inputs: &[Array], scale: f32, causal: bool) -> Result<Array> {
    let (q, k) = (&inputs[0], &inputs[1]);
    let (b, hq, lq, d) = (q.dims()[0], q.dims()[1], q.dims()[2], q.dims()[3]);
    let (hkv, lk) = (k.dims()[1], k.dims()[2]);
    let rep = hq / hkv;
    let i = |n: usize| n as isize;
    let q = reshape(
        &multiply(&crate::ops::imp::astype(q, DType::F32)?, f64::from(scale))?,
        &[i(b), i(hkv), i(rep * lq), i(d)],
    )?;
    let k = crate::ops::imp::astype(k, DType::F32)?;
    let kt = crate::ops::imp::transpose(&k, &[0, 1, 3, 2])?;
    let mut scores = reshape(
        &crate::ops::imp::matmul(&q, &kt)?,
        &[i(b), i(hq), i(lq), i(lk)],
    )?;
    if causal {
        let offset = (lk as isize - lq as isize) as f64;
        let qi = expand_dims(&arange(offset, offset + lq as f64, 1.0, DType::I32)?, 1)?;
        let ki = expand_dims(&arange(0.0, lk as f64, 1.0, DType::I32)?, 0)?;
        let seen = crate::ops::imp::greater_equal(&qi, &ki)?;
        scores = where_(&seen, &scores, f64::NEG_INFINITY)?;
    }
    crate::ops::imp::logsumexp(&scores, &[-1], true)
}

/// MLX's attention fallback, with sinks folded into the softmax.
///
/// Under `causal`, query `i` sees keys up to `i + offset` (`offset` defaults to `Lk − Lq`,
/// the queries being the last positions), and with a `window` only the `window` keys up
/// to that one.
///
/// With `merged`, each key head's grouped queries form one product (`rep·Lq` rows), as
/// MLX's blocked head-512 path multiplies them; otherwise one per query head, as MLX's
/// fallback.
#[allow(clippy::too_many_arguments)]
fn attention_graph(
    inputs: &[Array],
    scale: f32,
    causal: bool,
    has_mask: bool,
    has_sinks: bool,
    offset: Option<isize>,
    window: Option<usize>,
    merged: bool,
) -> Result<Array> {
    let (q, k, v) = (&inputs[0], &inputs[1], &inputs[2]);
    let dtype = q.dtype();
    let (b, hq, lq) = (q.dims()[0], q.dims()[1], q.dims()[2]);
    let (hkv, lk) = (k.dims()[1], k.dims()[2]);
    let rep = hq / hkv;
    let i = |n: usize| n as isize;
    let mut q = multiply(q, f64::from(scale))?;
    // (Causal only: an array mask or sinks keep the per-head layout.)
    let merged = merged && rep > 1 && !has_mask && !has_sinks;
    let (mut k, mut v) = (k.clone(), v.clone());
    if merged {
        q = reshape(&q, &[i(b), i(hkv), i(rep * lq), i(q.dims()[3])])?;
    } else if rep > 1 {
        q = reshape(&q, &[i(b), i(hkv), i(rep), i(lq), i(q.dims()[3])])?;
        k = expand_dims(&k, 2)?;
        v = expand_dims(&v, 2)?;
    }
    let n = k.ndim();
    let mut axes: Vec<usize> = (0..n).collect();
    axes.swap(n - 2, n - 1);
    // Merged, the scores stay `[B, Hkv, rep·Lq, Lk]` (masked and normalised in place) and
    // the mask repeats per grouped head.
    let mut scores = crate::ops::imp::matmul(&q, &crate::ops::imp::transpose(&k, &axes)?)?;
    let lowest = lowest_finite(dtype);
    // A merged causal block whose last query sees the last key masks in its softmax
    // (MLX's blocked path masks the same scores in place): no separate mask pass.
    let tail = lk as isize - lq as isize;
    if merged && causal && window.is_none() && tail >= 0 && offset.is_none_or(|o| o == tail) {
        let rows = u32::try_from(lq).map_err(|_| Error::InvalidArgument("rows".into()))?;
        let probs = one(FastOp::CausalSoftmax { rows }, vec![scores])?;
        let out = crate::ops::imp::matmul(&probs, &v)?;
        return reshape(&out, &[i(b), i(hq), i(lq), i(v.dims()[n - 1])]);
    }
    let mask = if causal {
        let offset = offset.unwrap_or(lk as isize - lq as isize) as f64;
        let qi = expand_dims(&arange(offset, offset + lq as f64, 1.0, DType::I32)?, 1)?;
        let ki = expand_dims(&arange(0.0, lk as f64, 1.0, DType::I32)?, 0)?;
        let seen = crate::ops::imp::greater_equal(&qi, &ki)?;
        Some(match window {
            // Key `j` is in the window of query position `p` when `j > p − window`.
            Some(w) => multiply(
                &seen,
                &crate::ops::imp::greater(&ki, &subtract(&qi, w as f64)?)?,
            )?,
            None => seen,
        })
        .map(|m| match merged {
            true => reshape(
                &broadcast_to(&expand_dims(&m, 0)?, &[rep, lq, lk])?,
                &[i(rep * lq), i(lk)],
            ),
            false => Ok(m),
        })
        .transpose()?
    } else if has_mask {
        // The mask before its broadcast to `[B, Hq, Lq, Lk]` when that is still pending (a
        // training mask is `[Lq, Lk]`): the visibility pass and the lifted mask then cover
        // its own elements, and the scores broadcast it.
        let m = match crate::graph::primitive(&inputs[3]) {
            Some(Primitive::Broadcast(_)) => crate::graph::inputs(&inputs[3])
                .pop()
                .unwrap_or_else(|| inputs[3].clone()),
            _ => inputs[3].clone(),
        };
        let m = match m.ndim() {
            n @ 0..4 if rep > 1 => {
                let mut shape = vec![1; 4 - n];
                shape.extend(m.dims().iter().map(|&d| i(d)));
                let m = reshape(&m, &shape)?;
                let (mb, mh, ml, mk) = (m.dims()[0], m.dims()[1], m.dims()[2], m.dims()[3]);
                match mh {
                    1 => reshape(&m, &[i(mb), 1, 1, i(ml), i(mk)])?,
                    _ => reshape(&m, &[i(mb), i(hkv), i(rep), i(ml), i(mk)])?,
                }
            }
            0..4 => m,
            _ => {
                let (mb, mh, ml, mk) = (m.dims()[0], m.dims()[1], m.dims()[2], m.dims()[3]);
                if rep > 1 && mh == 1 {
                    reshape(&m, &[i(mb), 1, 1, i(ml), i(mk)])?
                } else if rep > 1 {
                    reshape(&m, &[i(mb), i(hkv), i(rep), i(ml), i(mk)])?
                } else {
                    m
                }
            }
        };
        Some(m)
    } else {
        None
    };
    let mut live_rows = None;
    // Whether dead rows are handled on the (broadcast, smaller) mask and the output rather
    // than on the scores and probabilities.
    let mut lifted = false;
    if let Some(mut m) = mask {
        // A row that sees no key (including leading queries before key zero) has no
        // probability mass and a zero output. Its logits are made finite so the softmax and
        // its backward stay well-defined: on the mask when the mask is smaller than the
        // scores (two passes over a broadcast mask instead of the scores), otherwise on the
        // scores in place.
        if !has_sinks && (has_mask || (causal && offset.unwrap_or(tail) < 0)) {
            let bool_mask = m.dtype() == DType::Bool;
            let visible = if bool_mask {
                m.clone()
            } else {
                ops::not_equal(&m, f64::NEG_INFINITY)?
            };
            let live = ops::any(&visible, &[-1], true)?;
            if m.size() < scores.size() {
                lifted = true;
                m = match bool_mask {
                    // `m || !live`, in bool.
                    true => crate::ops::imp::greater_equal(&m, &live)?,
                    false => where_(&live, &m, 0.0)?,
                };
            }
            live_rows = Some(live);
        }
        scores = if m.dtype() == DType::Bool {
            let hidden = if live_rows.is_some() {
                f64::NEG_INFINITY
            } else {
                lowest
            };
            where_(&m, &scores, hidden)?
        } else {
            add(&scores, &m)?
        };
        if let Some(live) = live_rows.as_ref().filter(|_| !lifted) {
            scores = where_(live, &scores, 0.0)?;
        }
    }
    let probs = if has_sinks {
        // softmax over [sink, scores...], without the sink's column.
        // In float32 (float64 stays float64).
        let acc = if dtype == DType::F64 {
            DType::F64
        } else {
            DType::F32
        };
        let s = astype(&scores, acc)?;
        let sink = astype(inputs.last().expect("sinks"), acc)?;
        let shape: Vec<isize> = if rep > 1 {
            vec![1, i(hkv), i(rep), 1, 1]
        } else {
            vec![1, i(hq), 1, 1]
        };
        let sink = reshape(&sink, &shape)?;
        let m = stop_gradient(&crate::ops::imp::maximum(&max(&s, &[-1], true)?, &sink)?)?;
        let e = exp(&subtract(&s, &m)?)?;
        let denom = add(sum(&e, &[-1], true)?, exp(&subtract(&sink, &m)?)?)?;
        astype(&divide(&e, &denom)?, dtype)?
    } else if rows_on_gpu(dtype, scores.size(), scores.dims()[scores.ndim() - 1]) {
        crate::ops::imp::softmax(&scores, &[-1], true)?
    } else {
        softmax_graph(&scores, true)?
    };
    let probs = match &live_rows {
        Some(live) if !lifted => where_(live, &probs, 0.0)?,
        _ => probs,
    };
    let mut out = crate::ops::imp::matmul(&probs, &v)?;
    if let Some(live) = live_rows.filter(|_| lifted) {
        out = where_(&live, &out, 0.0)?;
    }
    if rep > 1 {
        reshape(&out, &[i(b), i(hq), i(lq), i(v.dims()[n - 1])])
    } else {
        Ok(out)
    }
}

/// The body of [`crate::fast::gated_delta`].
pub(crate) fn gated_delta(
    q: &Array,
    k: &Array,
    v: &Array,
    g: &Array,
    beta: &Array,
    state: &Array,
) -> Result<(Array, Array)> {
    gated_delta_op(q, k, v, g, beta, state, false)
}

/// The body of [`crate::fast::gated_delta_steps`].
pub(crate) fn gated_delta_steps(
    q: &Array,
    k: &Array,
    v: &Array,
    g: &Array,
    beta: &Array,
    state: &Array,
) -> Result<(Array, Array)> {
    gated_delta_op(q, k, v, g, beta, state, true)
}

/// The body of [`crate::fast::gated_delta_at`]: the first `state_at` steps, then the rest
/// from their float32 state.
pub(crate) fn gated_delta_at(
    q: &Array,
    k: &Array,
    v: &Array,
    g: &Array,
    beta: &Array,
    state: &Array,
    state_at: usize,
) -> Result<(Array, Array)> {
    let t = if q.ndim() == 4 { q.dims()[1] } else { 0 };
    if state_at == 0 || state_at >= t {
        return Err(Error::InvalidArgument(format!(
            "state_at must be in (0, T) but got {state_at} with T = {t}."
        )));
    }
    let split = |x: &Array, from: usize, to: usize| -> Result<Array> {
        let mut args = vec![SliceArg::full(); x.ndim()];
        args[1] = SliceArg::new(Some(from as isize), Some(to as isize), 1);
        slice(x, &args)
    };
    let part = |from: usize, to: usize, s: &Array| -> Result<(Array, Array)> {
        let [q, k, v, g, beta] = [q, k, v, g, beta].map(|x| split(x, from, to));
        gated_delta(&q?, &k?, &v?, &g?, &beta?, s)
    };
    let (y1, s1) = part(0, state_at, &astype(state, DType::F32)?)?;
    let (y2, s2) = part(state_at, t, &s1)?;
    Ok((
        crate::indexing::concatenate(&[y1, y2], 1)?,
        stack(&[s1, s2], 0)?,
    ))
}

/// The body of [`crate::fast::gated_delta_update`].
pub(crate) fn gated_delta_update(
    (q, k, v, g, beta): (&Array, &Array, &Array, &Array, &Array),
    state: Option<&Array>,
    mask: Option<&Array>,
    states: crate::fast::DeltaStates,
) -> Result<(Array, Array)> {
    let promoted = crate::promote_types(q.dtype(), k.dtype());
    let dtype = match promoted.category() {
        Category::Float => promoted,
        _ => crate::promote_types(promoted, DType::F32),
    };
    let (q, k, v) = (astype(q, dtype)?, astype(k, dtype)?, astype(v, dtype)?);
    // Gates sit close to 1, beyond a 16-bit type's precision: float32, as MLX.
    let (mut g, mut beta) = (astype(g, DType::F32)?, astype(beta, DType::F32)?);
    let dim = |a: &Array, i: usize| a.dims().get(i).copied().unwrap_or(0);
    let (b, t) = (dim(&q, 0), dim(&q, 1));
    let state = match state {
        Some(s) => astype(s, DType::F32)?,
        None => zeros(&[b, dim(&v, 2), dim(&v, 3), dim(&q, 3)], DType::F32)?,
    };
    // A masked step keeps the state (gate 1, no write) and outputs zeros.
    let mask = match mask {
        Some(m) if m.dims() != [b, t] => {
            return Err(Error::InvalidArgument(format!(
                "gated_delta: mask must be [{b}, {t}], got {:?}",
                m.dims()
            )));
        }
        Some(m) => Some(astype(m, DType::Bool)?),
        None => None,
    };
    if let Some(m) = &mask {
        let m3 = expand_dims(m, -1)?;
        let mg = if g.ndim() == 4 {
            expand_dims(&m3, -1)?
        } else {
            m3.clone()
        };
        g = where_(mg, g, 1.0)?;
        beta = where_(m3, beta, 0.0)?;
    }
    let (y, s) = match states {
        crate::fast::DeltaStates::Final => gated_delta(&q, &k, &v, &g, &beta, &state)?,
        crate::fast::DeltaStates::At(c) => gated_delta_at(&q, &k, &v, &g, &beta, &state, c)?,
        crate::fast::DeltaStates::Every => {
            let (y, s) = gated_delta_steps(&q, &k, &v, &g, &beta, &state)?;
            (y, ops::transpose(&s, &[1, 0, 2, 3, 4])?)
        }
    };
    let y = match &mask {
        Some(m) => where_(reshape(m, &[b as isize, t as isize, 1, 1])?, y, 0.0)?,
        None => y,
    };
    Ok((y, s))
}

/// The body of [`crate::fast::gated_delta_slots`].
pub(crate) fn gated_delta_slots(
    q: &Array,
    k: &Array,
    v: &Array,
    g: &Array,
    beta: &Array,
    pool: &Array,
    slots: &Array,
) -> Result<(Array, Array)> {
    let b = q.dims().first().copied().unwrap_or(0);
    let fits = pool.ndim() == 4
        && slots.dims() == [b]
        && matches!(
            slots.dtype().category(),
            Category::Signed | Category::Unsigned
        );
    if !fits {
        return Err(Error::InvalidArgument(format!(
            "gated_delta_slots: pool must be [slots, Hv, Dv, Dk] and slots [{b}] integers, got \
             {:?} and {} {:?}",
            pool.dims(),
            slots.dtype(),
            slots.dims()
        )));
    }
    // The checks of `gated_delta`, on one slot's state.
    let one = crate::indexing::take(pool, &reshape(&astype(slots, DType::I32)?, &[-1])?, Some(0))?;
    let _validated = gated_delta_op(q, k, v, g, beta, &one, false)?;
    let inputs = vec![
        q.clone(),
        k.clone(),
        v.clone(),
        g.clone(),
        beta.clone(),
        pool.clone(),
        astype(slots, DType::I32)?,
    ];
    let kernel = on_gpu(q.dtype(), q.size())
        && q.dtype() == k.dtype()
        && q.dtype() == v.dtype()
        && q.dims()[3].is_multiple_of(32)
        && [g, beta, pool]
            .iter()
            .all(|a| matches!(a.dtype(), DType::F16 | DType::BF16 | DType::F32));
    let op = FastOp::GatedDeltaSlots;
    let mut out = if kernel {
        Array::from_op(Primitive::Fast(op), inputs)?
    } else {
        op.fallback(&inputs)?
    };
    let pool = out.pop().expect("two outputs");
    Ok((out.pop().expect("two outputs"), pool))
}

fn gated_delta_op(
    q: &Array,
    k: &Array,
    v: &Array,
    g: &Array,
    beta: &Array,
    state: &Array,
    steps: bool,
) -> Result<(Array, Array)> {
    let op = "gated_delta";
    for a in [q, k, v, g, beta, state] {
        floating(op, a.dtype())?;
    }
    let invalid = |msg: String| Err(Error::InvalidArgument(format!("{op}: {msg}")));
    if q.ndim() != 4 || q.dims() != k.dims() || v.ndim() != 4 {
        return invalid(format!(
            "q and k must be [B, T, Hk, Dk] and v [B, T, Hv, Dv], got {:?}, {:?}, {:?}",
            q.dims(),
            k.dims(),
            v.dims()
        ));
    }
    let (b, t, hk, dk) = (q.dims()[0], q.dims()[1], q.dims()[2], q.dims()[3]);
    let (hv, dv) = (v.dims()[2], v.dims()[3]);
    if v.dims()[..2] != [b, t] || hk == 0 || hv % hk != 0 {
        return invalid(format!(
            "v must be [{b}, {t}, Hv, Dv] with Hv a multiple of {hk}, got {:?}",
            v.dims()
        ));
    }
    let gates = g.dims() == [b, t, hv] || g.dims() == [b, t, hv, dk];
    if !gates || beta.dims() != [b, t, hv] {
        return invalid(format!(
            "g must be [{b}, {t}, {hv}] or [{b}, {t}, {hv}, {dk}] and beta [{b}, {t}, {hv}], \
             got {:?} and {:?}",
            g.dims(),
            beta.dims()
        ));
    }
    if state.dims() != [b, hv, dv, dk] {
        return invalid(format!(
            "state must be [{b}, {hv}, {dv}, {dk}], got {:?}",
            state.dims()
        ));
    }
    let inputs = vec![
        q.clone(),
        k.clone(),
        v.clone(),
        g.clone(),
        beta.clone(),
        state.clone(),
    ];
    let kernel = on_gpu(q.dtype(), q.size())
        && q.dtype() == k.dtype()
        && q.dtype() == v.dtype()
        && dk % 32 == 0
        && [g, beta, state]
            .iter()
            .all(|a| matches!(a.dtype(), DType::F16 | DType::BF16 | DType::F32));
    let op = FastOp::GatedDelta { steps };
    let mut out = if kernel {
        Array::from_op(Primitive::Fast(op), inputs)?
    } else {
        op.fallback(&inputs)?
    };
    let s = out.pop().expect("two outputs");
    Ok((out.pop().expect("two outputs"), s))
}

/// The gated delta rule step by step from ordinary operations (mlx-lm's
/// `gated_delta_ops`).
fn gated_delta_graph(inputs: &[Array], steps: bool) -> Result<Vec<Array>> {
    let [q, k, v, g, beta, state] = inputs else {
        unreachable!("six inputs")
    };
    let (b, t, hk, dk) = (q.dims()[0], q.dims()[1], q.dims()[2], q.dims()[3]);
    let (hv, dv) = (v.dims()[2], v.dims()[3]);
    // Each key head serves `Hv / Hk` consecutive value heads.
    let heads = |x: &Array| -> Result<Array> {
        if hv == hk {
            return Ok(x.clone());
        }
        let wide = broadcast_to(&expand_dims(x, 3)?, &[b, t, hk, hv / hk, dk])?;
        reshape(&wide, &[b as isize, t as isize, hv as isize, dk as isize])
    };
    // In float32 at least, as the kernels.
    let wide = |x: &Array| match x.dtype() {
        DType::F64 => Ok(x.clone()),
        _ => astype(x, DType::F32),
    };
    let (qh, kh) = (heads(&wide(q)?)?, heads(&wide(k)?)?);
    let (v, g, beta) = (&wide(v)?, &wide(g)?, &wide(beta)?);
    let at = |x: &Array, i: usize| -> Result<Array> {
        let mut args = vec![SliceArg::full(); x.ndim()];
        args[1] = SliceArg::new(Some(i as isize), Some(i as isize + 1), 1);
        squeeze(&slice(x, &args)?, &[1])
    };
    let mut s = wide(state)?;
    let mut ys = Vec::with_capacity(t);
    let mut states = Vec::with_capacity(if steps { t } else { 0 });
    for i in 0..t {
        let (qt, kt, vt) = (at(&qh, i)?, expand_dims(&at(&kh, i)?, 2)?, at(v, i)?);
        // A gate per head, or per head and key dimension.
        let last = if g.ndim() == 4 { dk as isize } else { 1 };
        let decay = reshape(&at(g, i)?, &[b as isize, hv as isize, 1, last])?;
        s = multiply(&s, &decay)?;
        let kv_mem = sum(&multiply(&s, &kt)?, &[-1], false)?;
        let delta = multiply(subtract(&vt, &kv_mem)?, expand_dims(&at(beta, i)?, -1)?)?;
        s = add(&s, multiply(&kt, expand_dims(&delta, -1)?)?)?;
        let y = sum(&multiply(&s, expand_dims(&qt, 2)?)?, &[-1], false)?;
        ys.push(astype(&y, q.dtype())?);
        if steps {
            states.push(astype(&s, state.dtype())?);
        }
    }
    let y = match ys.is_empty() {
        true => zeros(&[b, 0, hv, dv], q.dtype())?,
        false => stack(&ys, 1)?,
    };
    let s = match (steps, states.is_empty()) {
        (false, _) => astype(&s, state.dtype())?,
        (true, false) => stack(&states, 1)?,
        (true, true) => zeros(&[b, 0, hv, dv, dk], state.dtype())?,
    };
    Ok(vec![y, s])
}

/// Validate the rows and the 32-bit page-index arithmetic of the packed Metal kernel.
fn paged_quantized_fits(inputs: &[Array]) -> bool {
    let [q, kw, ks, kb, vw, vs, vb, tables, lengths] = inputs else {
        return false;
    };
    let ([b, hq, 1, d], [pages, hkv, bs, words], [tb, columns]) =
        (q.dims(), kw.dims(), tables.dims())
    else {
        return false;
    };
    let capacity = columns.saturating_mul(*bs);
    matches!(d, 64 | 128)
        && *pages > 0
        && *hkv > 0
        && hq.is_multiple_of(*hkv)
        && matches!(hq / hkv, 1 | 2 | 4 | 8)
        && bs.is_power_of_two()
        && *columns > 0
        && capacity <= i32::MAX as usize / 2
        && words * 4 == *d
        && kw.size() < i32::MAX as usize
        && q.size() < i32::MAX as usize / 1024
        && matches!(q.dtype(), DType::F16 | DType::BF16 | DType::F32)
        && b == tb
        && lengths.dims() == [*b]
        && tables.dtype() == DType::I32
        && lengths.dtype() == DType::I32
        && kw.dtype() == DType::U32
        && vw.dtype() == DType::U32
        && kw.dims() == vw.dims()
        && [ks, kb, vs, vb]
            .iter()
            .all(|a| a.dtype() == q.dtype() && a.dims() == [*pages, *hkv, *bs, d / 64])
}

pub(crate) fn paged_quantized_attention(inputs: Vec<Array>, scale: f32) -> Result<Array> {
    if !paged_quantized_fits(&inputs) {
        return Err(Error::InvalidArgument("paged_quantized_attention: incompatible queries, affine eight-bit page layout, block tables or lengths".into()));
    }
    one(
        FastOp::PagedQuantizedAttention {
            scale: scale.to_bits(),
        },
        inputs,
    )
}

/// Whether [`FastOp::QuantizedAttention`]'s kernel takes these inputs: one query row per
/// head, head size 64 or 128, 3, 4 or 8 bits in groups of 32, 64 or 128 (a group within a
/// head), codes `uint32` and scales, biases and sinks in the queries' floating dtype, 1, 2,
/// 4 or 8 query heads per key head.
pub(crate) fn quantized_attention_fits(
    inputs: &[Array],
    group_size: usize,
    bits: usize,
    sinks: bool,
) -> bool {
    let q = &inputs[0];
    let &[b, hq, l, d] = q.dims() else {
        return false;
    };
    let dtype = q.dtype();
    let side = |w: &Array, s: &Array, bi: &Array| {
        let [wb, hkv, n, words] = w.dims() else {
            return None;
        };
        let fits = *wb == b
            && w.dtype() == DType::U32
            && *words * 32 == d * bits
            && s.dims() == [b, *hkv, *n, d / group_size.max(1)]
            && bi.dims() == s.dims()
            && s.dtype() == dtype
            && bi.dtype() == dtype
            && w.size() < i32::MAX as usize;
        fits.then_some((*hkv, *n))
    };
    let (Some(k), Some(v)) = (
        side(&inputs[1], &inputs[2], &inputs[3]),
        side(&inputs[4], &inputs[5], &inputs[6]),
    ) else {
        return false;
    };
    let sinks_ok = !sinks || {
        let s = &inputs[7];
        s.ndim() == 1 && s.size() == hq && s.dtype() == dtype
    };
    matches!(dtype, DType::F16 | DType::BF16 | DType::F32)
        && l == 1
        && matches!(d, 64 | 128)
        && matches!(bits, 3 | 4 | 8)
        && matches!(group_size, 32 | 64 | 128)
        && d % group_size == 0
        && k == v
        && k.0 > 0
        && hq % k.0 == 0
        && matches!(hq / k.0, 1 | 2 | 4 | 8)
        && sinks_ok
}

/// [`FastOp::QuantizedAttention`] composed as mlx-lm's
/// `quantized_scaled_dot_product_attention` without a mask: the scaled queries grouped by key
/// head, `quantized_matmul` with the keys, the sinks' column, a precise softmax,
/// `quantized_matmul` with the values.
pub(crate) fn quantized_attention_graph(
    inputs: &[Array],
    scale: f32,
    (group_size, bits): (i32, i32),
    sinks: bool,
) -> Array {
    let q = &inputs[0];
    let [b, hq, l, d] = q.dims() else {
        unreachable!("checked")
    };
    let (b, hq, l, d) = (*b as i32, *hq as i32, *l as i32, *d as i32);
    let hkv = inputs[1].dims()[1] as i32;
    let rep = hq / hkv;
    let q = crate::ops::multiply(q, scale).reshape([b, hkv, rep, l, d]);
    let weights = |at: usize| {
        let e = |a: &Array| a.expand_dims(-3);
        crate::Quantized::affine(
            e(&inputs[at]),
            e(&inputs[at + 1]),
            e(&inputs[at + 2]),
            group_size,
            bits,
        )
    };
    let scores = crate::ops::quantized_matmul(&q, &weights(1), true);
    let s = scores.dims().last().copied().unwrap_or(0) as i32;
    let probs = match sinks {
        true => {
            let column = inputs[7]
                .astype(scores.dtype())
                .reshape([1, hkv, rep, 1, 1]);
            let column = crate::ops::broadcast_to(&column, [b, hkv, rep, l, 1]);
            let p =
                crate::ops::softmax_precise(&crate::ops::concatenate(&[scores, column], -1), -1);
            p.i((.., .., .., .., ..s))
        }
        false => crate::ops::softmax_precise(&scores, -1),
    };
    crate::ops::quantized_matmul(&probs, &weights(4), false).reshape([b, hq, l, d])
}

/// The body of [`crate::fast::quantized_attention`].
pub(crate) fn quantized_attention(
    q: &Array,
    k: &crate::Quantized,
    v: &crate::Quantized,
    scale: f32,
    sinks: Option<&Array>,
) -> Result<Array> {
    let (group_size, bits) = (k.quant.group_size, k.quant.bits);
    if k.quant != v.quant || k.quant.mode != crate::QuantMode::Affine {
        return Err(Error::InvalidArgument(
            "quantized_attention: keys and values need one affine quantization".into(),
        ));
    }
    let side = |t: &crate::Quantized| -> Result<[Array; 3]> {
        let biases = t.biases.clone().ok_or_else(|| {
            Error::InvalidArgument("quantized_attention: affine biases missing".into())
        })?;
        Ok([t.weight.clone(), t.scales.clone(), biases])
    };
    let mut inputs = vec![q.clone()];
    inputs.extend(side(k)?);
    inputs.extend(side(v)?);
    inputs.extend(sinks.cloned());
    let op = FastOp::QuantizedAttention {
        scale: scale.to_bits(),
        group_size: group_size as u32,
        bits: bits as u32,
        sinks: sinks.is_some(),
    };
    if !quantized_attention_fits(&inputs, group_size as usize, bits as usize, sinks.is_some()) {
        if q.ndim() != 4 || k.weight.ndim() != 4 || v.weight.ndim() != 4 {
            return Err(Error::InvalidArgument(
                "quantized_attention: queries, keys and values must be 4-D".into(),
            ));
        }
        return Ok(quantized_attention_graph(
            &inputs,
            scale,
            (group_size, bits),
            sinks.is_some(),
        ));
    }
    one(op, inputs)
}
