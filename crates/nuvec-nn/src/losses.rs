//! Loss functions, as in MLX's `nn.losses`.
//!
//! Every loss returns an [`Array`]: mismatched shapes or invalid options give a failed array
//! that reports where the loss was called.

use nuvec::{Array, DType, OpErrorKind, fast, ops};

/// Mean squared error `(predictions − targets)²` of equal-shaped arrays. MLX's default
/// reduction is [`Reduction::Mean`].
#[track_caller]
pub fn mse_loss(predictions: &Array, targets: &Array, reduction: Reduction) -> Array {
    if let Some(bad) = same_shapes("mse_loss", &[predictions, targets]) {
        return bad;
    }
    reduction.apply(predictions.subtract(targets).square())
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

impl Reduction {
    /// Applies the reduction to per-example losses.
    pub fn apply(self, loss: Array) -> Array {
        match self {
            Self::None => loss,
            Self::Mean => loss.mean(..),
            Self::Sum => loss.sum(..),
        }
    }
}

/// A failed input, else a shape-mismatch failure when the arrays' shapes differ.
#[track_caller]
fn same_shapes(op: &'static str, arrays: &[&Array]) -> Option<Array> {
    if let Some(bad) = failed(arrays) {
        return Some(bad);
    }
    let first = arrays[0].shape();
    arrays[1..].iter().find(|a| a.shape() != first).map(|a| {
        Array::failure(
            op,
            OpErrorKind::ShapeMismatch {
                lhs: first.to_vec(),
                rhs: a.shape().to_vec(),
            },
        )
    })
}

/// The first failed input.
fn failed(arrays: &[&Array]) -> Option<Array> {
    arrays.iter().find(|a| a.is_failed()).map(|a| (*a).clone())
}

#[track_caller]
fn invalid(op: &'static str, message: String) -> Array {
    Array::failure(op, OpErrorKind::InvalidArgument(message))
}

/// `axis` resolved against `ndim` dimensions.
fn resolve_axis(axis: i32, ndim: usize) -> Option<usize> {
    let n = ndim as i32;
    let a = if axis < 0 { axis + n } else { axis };
    (0..n).contains(&a).then_some(a as usize)
}

/// Options of [`cross_entropy_with`] (MLX's keyword arguments).
#[derive(Debug, Clone)]
pub struct CrossEntropyOptions {
    /// Per-example weights, the loss's shape (the targets' shape for class indices).
    pub weights: Option<Array>,
    /// The class axis. -1 by default.
    pub axis: i32,
    /// Label smoothing in `[0, 1)`. 0 by default.
    pub label_smoothing: f32,
}

impl Default for CrossEntropyOptions {
    fn default() -> Self {
        Self {
            weights: None,
            axis: -1,
            label_smoothing: 0.0,
        }
    }
}

/// Cross entropy of `logits` (classes on the last axis) against `targets`, as MLX's
/// `nn.losses.cross_entropy`: integer class indices (the logits' shape without the class
/// axis) or probabilities (the logits' shape). [`cross_entropy_with`] adds weights, the
/// class axis and label smoothing.
///
/// On the GPU, class indices use the fused [`nuvec::fast::cross_entropy`] in the logits'
/// dtype; elsewhere MLX's formula, shifted by the maximum logit with exact zeros at the
/// maximum.
#[track_caller]
pub fn cross_entropy(logits: &Array, targets: &Array, reduction: Reduction) -> Array {
    cross_entropy_with(logits, targets, &CrossEntropyOptions::default(), reduction)
}

/// [`cross_entropy`] with MLX's options: class weights, the class axis and label smoothing.
#[track_caller]
pub fn cross_entropy_with(
    logits: &Array,
    targets: &Array,
    options: &CrossEntropyOptions,
    reduction: Reduction,
) -> Array {
    const OP: &str = "cross_entropy";
    let weights = options.weights.as_ref();
    if let Some(bad) = failed(&[logits, targets]).or_else(|| weights.and_then(|w| failed(&[w]))) {
        return bad;
    }
    let smoothing = options.label_smoothing;
    if !(0.0..1.0).contains(&smoothing) {
        return invalid(
            OP,
            format!("label smoothing must be in [0, 1), got {smoothing}"),
        );
    }
    let nd = logits.ndim();
    let Some(ax) = resolve_axis(options.axis, nd) else {
        return Array::failure(
            OP,
            OpErrorKind::InvalidAxis {
                axis: options.axis,
                ndim: nd,
            },
        );
    };
    let probabilities = targets.ndim() == nd;
    let mut loss_shape = logits.shape().to_vec();
    loss_shape.remove(ax);
    let expected = if probabilities {
        logits.shape()
    } else {
        &loss_shape[..]
    };
    if targets.shape() != expected {
        return Array::failure(
            OP,
            OpErrorKind::ShapeMismatch {
                lhs: logits.shape().to_vec(),
                rhs: targets.shape().to_vec(),
            },
        );
    }
    if !probabilities && !is_index_dtype(targets.dtype()) {
        return invalid(
            OP,
            format!(
                "class-index targets must be integers, got {:?}",
                targets.dtype()
            ),
        );
    }
    if let Some(w) = weights
        && w.shape() != loss_shape
    {
        return Array::failure(
            OP,
            OpErrorKind::ShapeMismatch {
                lhs: loss_shape,
                rhs: w.shape().to_vec(),
            },
        );
    }
    let fused = nuvec::default_stream().device.kind == nuvec::DeviceKind::Gpu
        && !probabilities
        && smoothing == 0.0
        && ax == nd - 1
        && logits.dtype().category() == nuvec::Category::Float;
    let mut loss = if fused {
        fast::cross_entropy(logits, targets).astype(logits.dtype())
    } else {
        let classes = logits.shape()[ax];
        let max_idx = logits.argmax_keepdims(ax as i32).stop_gradient();
        let max_logit = logits.take_along_axis(&max_idx, ax as i32);
        let mut index_shape = vec![1; nd];
        index_shape[ax] = classes;
        let indices = ops::arange(0, classes, 1).reshape(index_shape);
        let is_max = indices.equal(&max_idx);
        // Shifted logits with an exact 0 at the maximum (MLX's softmax-collapse fix).
        let z = is_max.select(0.0, logits.subtract(&max_logit));
        let (loss, score) = if probabilities {
            let score = z.multiply(targets).sum(ax as i32);
            let others = is_max.select(0.0, z.exp());
            (others.sum(ax as i32).log1p().subtract(&score), score)
        } else {
            let target_idx = targets.expand_dims(ax as i32);
            let score = z.take_along_axis(&target_idx, ax as i32).squeeze(ax as i32);
            let others = indices
                .equal(&target_idx)
                .select(f32::NEG_INFINITY, &z)
                .logsumexp(ax as i32);
            (others.subtract(&score).logaddexp(0.0), score)
        };
        if smoothing > 0.0 {
            loss.add(score.subtract(z.mean(ax as i32)).multiply(smoothing))
        } else {
            loss
        }
    };
    if let Some(w) = weights {
        loss = loss.multiply(w);
    }
    reduction.apply(loss)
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
    reduction.apply(fast::linear_cross_entropy(h, targets, weights, head, None))
}

/// Class indices are integers (not one-hot floats).
fn is_index_dtype(d: DType) -> bool {
    !matches!(
        d,
        DType::F16 | DType::BF16 | DType::F32 | DType::F64 | DType::Complex64
    )
}

/// Binary cross entropy of equal-shaped `inputs` and `targets` in {0, 1}: `inputs` are
/// logits when `with_logits` (`log(1 + e^x) − x·y`), else probabilities whose logs are
/// clipped at −100. Optional `weights` have the inputs' shape. MLX's default reduction is
/// [`Reduction::Mean`].
#[track_caller]
pub fn binary_cross_entropy(
    inputs: &Array,
    targets: &Array,
    weights: Option<&Array>,
    with_logits: bool,
    reduction: Reduction,
) -> Array {
    let arrays: Vec<&Array> = [inputs, targets].into_iter().chain(weights).collect();
    if let Some(bad) = same_shapes("binary_cross_entropy", &arrays) {
        return bad;
    }
    let mut loss = if with_logits {
        ops::logaddexp(0.0, inputs).subtract(inputs.multiply(targets))
    } else {
        let log_p = inputs.log().maximum(-100.0);
        let log_q = ops::subtract(1.0, inputs).log().maximum(-100.0);
        targets
            .multiply(&log_p)
            .add(ops::subtract(1.0, targets).multiply(&log_q))
            .negative()
    };
    if let Some(w) = weights {
        loss = loss.multiply(w);
    }
    reduction.apply(loss)
}

/// Mean absolute error `|predictions − targets|` of equal-shaped arrays. MLX's default
/// reduction is [`Reduction::Mean`].
#[track_caller]
pub fn l1_loss(predictions: &Array, targets: &Array, reduction: Reduction) -> Array {
    if let Some(bad) = same_shapes("l1_loss", &[predictions, targets]) {
        return bad;
    }
    reduction.apply(predictions.subtract(targets).abs())
}

/// Negative log likelihood `−inputs[target]` of log-probabilities `inputs` along `axis`
/// against integer class indices.
#[track_caller]
pub fn nll_loss(inputs: &Array, targets: &Array, axis: i32, reduction: Reduction) -> Array {
    if let Some(bad) = failed(&[inputs, targets]) {
        return bad;
    }
    let loss = inputs
        .take_along_axis(&targets.expand_dims(axis), axis)
        .squeeze(axis)
        .negative();
    reduction.apply(loss)
}

/// Gaussian negative log likelihood of `targets` under predicted means `inputs` and
/// variances `vars` (all one shape): `½(log v + (y − μ)² / v)` with `v = max(vars, eps)`,
/// plus `½ log 2π` when `full`. MLX's defaults: `full = false`, `eps = 1e-6`,
/// [`Reduction::Mean`].
#[track_caller]
pub fn gaussian_nll_loss(
    inputs: &Array,
    targets: &Array,
    vars: &Array,
    full: bool,
    eps: f32,
    reduction: Reduction,
) -> Array {
    if let Some(bad) = same_shapes("gaussian_nll_loss", &[inputs, targets, vars]) {
        return bad;
    }
    let vars = vars.maximum(eps);
    let mut loss = vars
        .log()
        .add(targets.subtract(inputs).square().divide(&vars))
        .multiply(0.5);
    if full {
        loss = loss.add(0.5 * (2.0 * std::f64::consts::PI).ln());
    }
    reduction.apply(loss)
}

/// Kullback-Leibler divergence `Σ e^t (t − x)` along `axis` of log-probabilities `inputs`
/// (`x`) and `targets` (`t`).
#[track_caller]
pub fn kl_div_loss(inputs: &Array, targets: &Array, axis: i32, reduction: Reduction) -> Array {
    if let Some(bad) = failed(&[inputs, targets]) {
        return bad;
    }
    let loss = targets.exp().multiply(targets.subtract(inputs)).sum(axis);
    reduction.apply(loss)
}

/// Smooth L1 loss of equal-shaped arrays: `½d² / beta` where `d = |x − y| < beta`, else
/// `d − ½beta`. MLX's defaults: `beta = 1`, [`Reduction::Mean`].
#[track_caller]
pub fn smooth_l1_loss(
    predictions: &Array,
    targets: &Array,
    beta: f32,
    reduction: Reduction,
) -> Array {
    if let Some(bad) = same_shapes("smooth_l1_loss", &[predictions, targets]) {
        return bad;
    }
    let diff = predictions.subtract(targets).abs();
    let quadratic = diff.square().multiply(0.5).divide(beta);
    let linear = diff.subtract(0.5 * beta);
    reduction.apply(diff.less(beta).select(&quadratic, &linear))
}

/// Options of [`triplet_loss`] (MLX's keyword arguments).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TripletOptions {
    /// The embedding axis. -1 by default.
    pub axis: i32,
    /// The norm degree of the distances. 2 by default.
    pub p: f32,
    /// The margin. 1 by default.
    pub margin: f32,
    /// Added to the `p`-norm sum before the `1/p` power. `1e-6` by default.
    pub eps: f32,
}

impl Default for TripletOptions {
    fn default() -> Self {
        Self {
            axis: -1,
            p: 2.0,
            margin: 1.0,
            eps: 1e-6,
        }
    }
}

/// Triplet loss `max(‖a − p‖ − ‖a − n‖ + margin, 0)` of anchors, positives and negatives,
/// the distances `(Σ|·|^p + eps)^(1/p)` along `options.axis`.
#[track_caller]
pub fn triplet_loss(
    anchors: &Array,
    positives: &Array,
    negatives: &Array,
    options: TripletOptions,
    reduction: Reduction,
) -> Array {
    if let Some(bad) = failed(&[anchors, positives, negatives]) {
        return bad;
    }
    let TripletOptions {
        axis,
        p,
        margin,
        eps,
    } = options;
    let distance = |other: &Array| {
        anchors
            .subtract(other)
            .abs()
            .power(p)
            .sum(axis)
            .add(eps)
            .power(1.0 / p)
    };
    let loss = distance(positives)
        .subtract(distance(negatives))
        .add(margin)
        .maximum(0.0);
    reduction.apply(loss)
}

/// Hinge loss `max(1 − x·y, 0)` with targets in {−1, 1}.
#[track_caller]
pub fn hinge_loss(inputs: &Array, targets: &Array, reduction: Reduction) -> Array {
    if let Some(bad) = failed(&[inputs, targets]) {
        return bad;
    }
    reduction.apply(ops::subtract(1.0, inputs.multiply(targets)).maximum(0.0))
}

/// Huber loss: `½a²` for `|a| ≤ delta`, else `delta(|a| − ½delta)`, with `a = x − y`.
/// MLX's default `delta` is 1.
#[track_caller]
pub fn huber_loss(inputs: &Array, targets: &Array, delta: f32, reduction: Reduction) -> Array {
    if let Some(bad) = failed(&[inputs, targets]) {
        return bad;
    }
    let errors = inputs.subtract(targets).abs();
    let quadratic = errors.minimum(delta);
    let linear = errors.subtract(&quadratic);
    let loss = quadratic
        .multiply(0.5)
        .multiply(&quadratic)
        .add(linear.multiply(delta));
    reduction.apply(loss)
}

/// Log-cosh loss `log(cosh(x − y))`, computed as `logaddexp(a, −a) − log 2`.
#[track_caller]
pub fn log_cosh_loss(inputs: &Array, targets: &Array, reduction: Reduction) -> Array {
    if let Some(bad) = failed(&[inputs, targets]) {
        return bad;
    }
    let errors = inputs.subtract(targets);
    let loss = errors
        .logaddexp(errors.negative())
        .subtract(std::f64::consts::LN_2);
    reduction.apply(loss)
}

/// Cosine similarity `x₁·x₂ / max(‖x₁‖‖x₂‖, eps)` along `axis` (as MLX, the similarity
/// itself, not `1 −` it). MLX's defaults: `axis = 1`, `eps = 1e-8`.
#[track_caller]
pub fn cosine_similarity_loss(
    x1: &Array,
    x2: &Array,
    axis: i32,
    eps: f32,
    reduction: Reduction,
) -> Array {
    if let Some(bad) = failed(&[x1, x2]) {
        return bad;
    }
    let norm = |x: &Array| nuvec::linalg::norm(x, ops::Norm::Default, Some(&[axis]), false);
    let loss = x1
        .multiply(x2)
        .sum(axis)
        .divide(norm(x1).multiply(norm(x2)).maximum(eps));
    reduction.apply(loss)
}

/// Margin ranking loss `max(0, −y(x₁ − x₂) + margin)` of equal-shaped scores and labels
/// in {−1, 1}.
#[track_caller]
pub fn margin_ranking_loss(
    inputs1: &Array,
    inputs2: &Array,
    targets: &Array,
    margin: f32,
    reduction: Reduction,
) -> Array {
    if let Some(bad) = same_shapes("margin_ranking_loss", &[inputs1, inputs2, targets]) {
        return bad;
    }
    let loss = targets
        .negative()
        .multiply(inputs1.subtract(inputs2))
        .add(margin)
        .maximum(0.0);
    reduction.apply(loss)
}
