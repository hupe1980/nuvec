//! Loss functions, as in MLX's `nn.losses`.

use nuvec::{Array, DType, fast, ops};

/// Mean squared error over every element of two equal-shaped floating-point arrays.
/// Rejects empty inputs and implicit target broadcasting.
pub fn mse_loss(prediction: &Array, target: &Array) -> nuvec::Result<Array> {
    for a in [prediction, target] {
        if let Some(err) = a.error() {
            return Err(err.clone());
        }
        if a.dtype().category() != nuvec::Category::Float {
            return Err(nuvec::Error::InvalidArgument(
                "mse_loss expects floating-point arrays".into(),
            ));
        }
    }
    if prediction.shape() != target.shape() || prediction.size() == 0 {
        return Err(nuvec::Error::InvalidArgument(
            "mse_loss expects equal, nonempty shapes".into(),
        ));
    }
    let delta = prediction.subtract(target);
    delta.multiply(&delta).mean(..).check()
}

/// How per-example losses are combined.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Reduction {
    /// One loss per example.
    None,
    /// The mean over examples.
    Mean,
    /// The sum over examples.
    Sum,
}

/// Cross entropy of `logits` (classes on the last axis) against integer class indices
/// `targets` (the logits' shape without the last axis), as MLX's `nn.losses.cross_entropy`:
/// `logsumexp(z) − z[target]` with `z = logits − max(logits)` (the maximum without
/// gradient); on the GPU, the fused [`nuvec::fast::cross_entropy`] in the logits' dtype.
///
/// Mismatched shapes or non-integer targets give a failed array (with the error of
/// [`nuvec::fast::cross_entropy`]).
#[track_caller]
pub fn cross_entropy(logits: &Array, targets: &Array, reduction: Reduction) -> Array {
    let valid = logits.ndim() > 0
        && targets.shape() == &logits.shape()[..logits.ndim() - 1]
        && is_index_dtype(targets.dtype());
    let loss = if !valid || nuvec::default_stream().device.kind == nuvec::DeviceKind::Gpu {
        // One fused kernel (and one for the gradient), as MLX on the GPU; it also reports
        // invalid arguments as a failed array.
        fast::cross_entropy(logits, targets).astype(logits.dtype())
    } else {
        let classes = logits.shape()[logits.ndim() - 1];
        let z = logits.subtract(logits.max_keepdims(-1).stop_gradient());
        let positions = ops::arange(0, classes, 1).astype(targets.dtype());
        let hit = positions.equal(targets.expand_dims(-1));
        let score = hit.select(&z, 0.0).sum(-1);
        z.logsumexp(-1).subtract(&score)
    };
    match reduction {
        Reduction::None => loss,
        Reduction::Mean => loss.mean(..),
        Reduction::Sum => loss.sum(..),
    }
}

/// [`cross_entropy`] of an output head's logits `head(h, weights)` without the full logits:
/// [`nuvec::fast::linear_cross_entropy`] (row chunks, the hidden-state gradient from the same
/// pass), reduced as `reduction`. `h` is `[..., D]` and `targets` its shape without the last
/// axis.
#[track_caller]
pub fn linear_cross_entropy<F>(
    h: &Array,
    targets: &Array,
    weights: &[Array],
    head: F,
    reduction: Reduction,
) -> Array
where
    F: Fn(&Array, &[Array]) -> Array + Send + Sync + 'static,
{
    let loss = fast::linear_cross_entropy(h, targets, weights, head, None);
    match reduction {
        Reduction::None => loss,
        Reduction::Mean => loss.mean(..),
        Reduction::Sum => loss.sum(..),
    }
}

/// Class indices are integers (not one-hot floats).
fn is_index_dtype(d: DType) -> bool {
    !matches!(
        d,
        DType::F16 | DType::BF16 | DType::F32 | DType::F64 | DType::Complex64
    )
}
