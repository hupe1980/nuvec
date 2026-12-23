//! Sinusoidal positional encoding and ALiBi (MLX's `nn.SinusoidalPositionalEncoding`,
//! `nn.ALiBi`).

use nuvec::{Array, DType, OpErrorKind, ops};

use crate::Module;

/// Sinusoidal positional encoding (MLX's `nn.SinusoidalPositionalEncoding`): each value of
/// `x` becomes `[sin(x σ), cos(x σ)] · scale` over `dims / 2` frequencies σ spaced
/// geometrically from `max_freq` down to `min_freq`. No parameters.
#[derive(Debug, Clone, Module)]
pub struct SinusoidalPositionalEncoding {
    /// The frequencies, `[dims / 2]`.
    #[tree(skip)]
    sigmas: Array,
    /// The output scale (MLX's default `√(2 / dims)`).
    #[tree(skip)]
    pub scale: f32,
    /// Put the cosines first.
    #[tree(skip)]
    pub cos_first: bool,
}

impl SinusoidalPositionalEncoding {
    /// An encoding of `dims` features (positive and even) with MLX's defaults:
    /// frequencies from `1` to `1e-4`, scale `√(2 / dims)`, sines first.
    #[track_caller]
    pub fn new(dims: i32) -> Self {
        Self::with_frequencies(dims, 1e-4, 1.0)
    }

    /// An encoding of `dims` features with frequencies from `max_freq` to `min_freq`.
    #[track_caller]
    pub fn with_frequencies(dims: i32, min_freq: f64, max_freq: f64) -> Self {
        let sigmas = if dims <= 0 || dims % 2 != 0 {
            Array::failure(
                "sinusoidal_positional_encoding",
                OpErrorKind::InvalidArgument(format!("dims must be positive and even, got {dims}")),
            )
        } else {
            let half = dims / 2;
            let one_zero = if half == 1 {
                Array::from_slice(&[1.0f32], [1])
            } else {
                ops::subtract(1, ops::arange(0, half, 1).divide(half - 1))
            };
            let (lo, hi) = (min_freq.ln(), max_freq.ln());
            one_zero.multiply(hi - lo).add(lo).exp()
        };
        Self {
            sigmas,
            scale: (2.0 / f64::from(dims)).sqrt() as f32,
            cos_first: false,
        }
    }

    /// Multiplies the frequencies by 2π (MLX's `full_turns`).
    #[track_caller]
    pub fn full_turns(mut self) -> Self {
        self.sigmas = self.sigmas.multiply(2.0 * std::f64::consts::PI);
        self
    }

    /// Sets the output scale.
    pub fn scale(mut self, scale: f32) -> Self {
        self.scale = scale;
        self
    }

    /// Puts the cosines first.
    pub fn cos_first(mut self) -> Self {
        self.cos_first = true;
        self
    }

    /// The encoding of `x`: shape `x.shape + [dims]`.
    #[track_caller]
    pub fn forward(&self, x: &Array) -> Array {
        let y = x.expand_dims(-1).multiply(&self.sigmas);
        let (cos, sin) = (y.cos(), y.sin());
        let parts = if self.cos_first {
            [cos, sin]
        } else {
            [sin, cos]
        };
        let y = ops::concatenate(&parts, -1);
        if self.scale == 1.0 {
            y
        } else {
            y.multiply(self.scale)
        }
    }
}

/// Attention with linear biases (MLX's `nn.ALiBi`): adds `−slope_h · |i − j|` to the
/// scores of head `h`, query `i` and key `j`. No parameters.
#[derive(Debug, Clone, Copy, Default, Module)]
pub struct Alibi;

impl Alibi {
    /// The per-head slopes, `[num_heads, 1, 1]`: a geometric sequence from `2^(−8 / n)`
    /// for `n` a power of two, interleaved for other head counts, as MLX.
    #[track_caller]
    pub fn slopes(num_heads: i32, dtype: DType) -> Array {
        fn slopes(n: i32) -> Vec<f64> {
            let log = f64::from(n).log2();
            if log.fract() == 0.0 {
                let start = 2f64.powf(-(2f64.powf(-(log - 3.0))));
                (0..n).map(|i| start * start.powf(f64::from(i))).collect()
            } else {
                let closest = 2f64.powf(log.floor()) as i32;
                let mut s = slopes(closest);
                s.extend(
                    slopes(2 * closest)
                        .into_iter()
                        .step_by(2)
                        .take((n - closest) as usize),
                );
                s
            }
        }
        if num_heads <= 0 {
            return Array::failure(
                "alibi",
                OpErrorKind::InvalidArgument(format!("expected heads, got {num_heads}")),
            );
        }
        let s: Vec<f32> = slopes(num_heads).into_iter().map(|s| s as f32).collect();
        Array::from_slice(&s, [num_heads, 1, 1]).astype(dtype)
    }

    /// The biases `[1, num_heads, q_len − offset, k_len]` for queries `offset..q_len` and
    /// keys `0..k_len`.
    #[track_caller]
    pub fn matrix(q_len: i32, k_len: i32, num_heads: i32, offset: i32, dtype: DType) -> Array {
        let q = ops::arange(offset, q_len, 1).expand_dims(1);
        let k = ops::arange(0, k_len, 1).expand_dims(0);
        let distance = q.subtract(k).expand_dims([0, 1]).abs().negative();
        distance
            .multiply(Self::slopes(num_heads, dtype))
            .astype(dtype)
    }

    /// `scores` (`[B, heads, queries, keys]`) plus the biases for queries starting at
    /// `offset`, and plus `mask` if given.
    #[track_caller]
    pub fn forward(&self, scores: &Array, offset: i32, mask: Option<&Array>) -> Array {
        let shape = scores.shape();
        if shape.len() != 4 {
            return Array::failure(
                "alibi",
                OpErrorKind::InvalidArgument(format!(
                    "expected scores [B, heads, queries, keys], got {shape:?}"
                )),
            );
        }
        let bias = Self::matrix(
            shape[2] + offset,
            shape[3],
            shape[1],
            offset,
            scores.dtype(),
        );
        let bias = match mask {
            Some(m) => bias.add(m),
            None => bias,
        };
        scores.add(bias)
    }
}
