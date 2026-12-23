//! Channel dropout (MLX's `nn.Dropout2d`, `nn.Dropout3d`) and the mask shared with
//! [`super::Dropout`].

use nuvec::{Array, OpErrorKind, random};

use crate::Module;

/// `x` with a `bernoulli(1 − p)` mask of `mask_shape` applied and the rest scaled by
/// `1/(1 − p)`, as MLX: `(mask · x) · (1 / (1 − p))`. A `p` outside `[0, 1)` gives a failed
/// array.
#[track_caller]
pub(super) fn drop(
    op: &'static str,
    x: &Array,
    p: f32,
    training: bool,
    mask_shape: &[i32],
    key: Option<&Array>,
) -> Array {
    if !(0.0..1.0).contains(&p) {
        return Array::failure(
            op,
            OpErrorKind::InvalidArgument(format!("the probability must be in [0, 1), got {p}")),
        );
    }
    if !training || p == 0.0 {
        return x.clone();
    }
    // MLX computes `p_1 = 1 - p` and `1 / p_1` on Python floats: use `p`'s shortest
    // decimal value as an `f64` (0.1f32 is 0.1), so both round as MLX's.
    let p: f64 = p.to_string().parse().unwrap_or(f64::from(p));
    let keep = 1.0 - p;
    let mask = random::bernoulli(keep, mask_shape, key);
    mask.multiply(x).multiply(1.0 / keep)
}

macro_rules! channel_dropout {
    ($(#[$doc:meta])* $name:ident, $op:literal, $axes:literal, $min:literal) => {
        $(#[$doc])*
        ///
        /// The mode is switched with [`Module::train`]; the mask is drawn from the thread's
        /// key sequence (MLX's for a seed) or from an explicit key.
        #[derive(Debug, Clone, Module)]
        pub struct $name {
            /// The probability of zeroing a channel, `0 ≤ p < 1`.
            #[tree(skip)]
            pub p: f32,
            /// Training (`true`, the default) or evaluation mode.
            #[tree(mode)]
            pub training: bool,
        }

        impl $name {
            /// Dropout with probability `p` (`0 ≤ p < 1`; another value makes `forward`
            /// return a failed array), in training mode.
            pub fn new(p: f32) -> Self {
                Self { p, training: true }
            }

            /// `x` with whole channels dropped (training mode) or unchanged.
            #[track_caller]
            pub fn forward(&self, x: &Array) -> Array {
                self.apply(x, None)
            }

            /// [`Self::forward`] with the mask drawn from `key`.
            #[track_caller]
            pub fn forward_with_key(&self, x: &Array, key: &Array) -> Array {
                self.apply(x, Some(key))
            }

            #[track_caller]
            fn apply(&self, x: &Array, key: Option<&Array>) -> Array {
                let n = x.ndim();
                if n != $min && n != $min + 1 {
                    return Array::failure(
                        $op,
                        OpErrorKind::InvalidArgument(format!(
                            "expected {} or {} axes, got {n}",
                            $min,
                            $min + 1
                        )),
                    );
                }
                let mut shape = x.shape().to_vec();
                for s in &mut shape[n - 1 - $axes..n - 1] {
                    *s = 1;
                }
                drop($op, x, self.p, self.training, &shape, key)
            }
        }
    };
}

channel_dropout!(
    /// Drops whole channels of `[N, H, W, C]` or `[H, W, C]` (one draw per sample and
    /// channel, shared over the spatial axes) and scales the rest by `1/(1 − p)` (MLX's
    /// `nn.Dropout2d`).
    Dropout2d, "dropout2d", 2, 3
);
channel_dropout!(
    /// Drops whole channels of `[N, D, H, W, C]` or `[D, H, W, C]` and scales the rest by
    /// `1/(1 − p)` (MLX's `nn.Dropout3d`).
    Dropout3d, "dropout3d", 3, 4
);
