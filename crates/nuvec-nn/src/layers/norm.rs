//! Group, batch and instance normalisation (MLX's `nn.GroupNorm`, `nn.BatchNorm`,
//! `nn.InstanceNorm`), features last: inputs are `[N, …, C]`.

use nuvec::{Array, DType, OpErrorKind, Param, VarOptions, fast, ops};

use crate::Module;

/// `weight · x + bias` when the layer is affine.
#[track_caller]
fn affine(x: Array, weight: Option<&Param>, bias: Option<&Param>) -> Array {
    let x = match weight {
        Some(w) => w.multiply(&x),
        None => x,
    };
    match bias {
        Some(b) => x.add(b),
        None => x,
    }
}

#[track_caller]
fn invalid(op: &'static str, message: String) -> Array {
    Array::failure(op, OpErrorKind::InvalidArgument(message))
}

/// A Python float as MLX sees it: `value`'s shortest decimal as an `f64`.
fn py_float(value: f32) -> f64 {
    value.to_string().parse().unwrap_or(f64::from(value))
}

/// Group normalisation (MLX's `nn.GroupNorm`): the mean and variance are taken per sample
/// over the spatial axes and a group of features, then an optional learned per-feature
/// scale and shift is applied.
///
/// By default feature `c` belongs to group `c mod num_groups`, as MLX;
/// [`GroupNorm::pytorch_compatible`] groups consecutive features, as PyTorch.
#[derive(Debug, Clone, Module)]
pub struct GroupNorm {
    /// The scale, `[dims]` (ones), if affine.
    pub weight: Option<Param>,
    /// The shift, `[dims]` (zeros), if affine.
    pub bias: Option<Param>,
    /// Feature groups; they must divide `dims`.
    #[tree(skip)]
    pub num_groups: i32,
    /// Added to the variance (MLX's default `1e-5`).
    #[tree(skip)]
    pub eps: f32,
    /// Group consecutive features, as PyTorch.
    #[tree(skip)]
    pub pytorch_compatible: bool,
}

impl GroupNorm {
    /// `num_groups` groups over `dims` features with MLX's defaults: affine, `eps = 1e-5`.
    #[track_caller]
    pub fn new(num_groups: i32, dims: i32) -> Self {
        Self {
            weight: Some(Param::new(ops::ones([dims], DType::F32))),
            bias: Some(Param::new(ops::zeros([dims], DType::F32))),
            num_groups,
            eps: 1e-5,
            pytorch_compatible: false,
        }
    }

    /// Sets `eps`.
    pub fn eps(mut self, eps: f32) -> Self {
        self.eps = eps;
        self
    }

    /// With (`true`, the default) or without the learned scale and shift.
    pub fn affine(mut self, affine: bool) -> Self {
        if !affine {
            self.weight = None;
            self.bias = None;
        }
        self
    }

    /// Groups consecutive features and normalises with `fast::layer_norm`, as PyTorch.
    pub fn pytorch_compatible(mut self) -> Self {
        self.pytorch_compatible = true;
        self
    }

    /// The normalised `x` (`[N, …, dims]`).
    #[track_caller]
    pub fn forward(&self, x: &Array) -> Array {
        let shape = x.shape().to_vec();
        let (g, n) = (self.num_groups, shape.len());
        let dims = shape.last().copied().unwrap_or(0);
        if n < 2 || g <= 0 || dims % g != 0 {
            return invalid(
                "group_norm",
                format!("expected [N, …, C] with C divisible by {g} groups, got {shape:?}"),
            );
        }
        let batch = shape[0];
        let y = if self.pytorch_compatible {
            let size = dims / g;
            let y = x
                .reshape([batch, -1, g, size])
                .transpose([0, 2, 1, 3])
                .reshape([batch, g, -1]);
            let y = fast::layer_norm(&y, None, None, self.eps);
            y.reshape([batch, g, -1, size])
                .transpose([0, 2, 1, 3])
                .reshape(&shape)
        } else {
            let y = x.reshape([batch, -1, g]);
            let mean = y.mean_keepdims(1);
            let var = y.var_keepdims(1);
            y.subtract(mean)
                .multiply(var.add(self.eps).rsqrt())
                .reshape(&shape)
        };
        affine(y, self.weight.as_ref(), self.bias.as_ref())
    }
}

/// Instance normalisation (MLX's `nn.InstanceNorm`): each sample's features are
/// normalised over the spatial axes, with an optional learned per-feature scale and shift
/// (off by default, as MLX).
#[derive(Debug, Clone, Module)]
pub struct InstanceNorm {
    /// The scale, `[dims]` (ones), if affine.
    pub weight: Option<Param>,
    /// The shift, `[dims]` (zeros), if affine.
    pub bias: Option<Param>,
    /// The features.
    #[tree(skip)]
    pub dims: i32,
    /// Added to the variance (MLX's default `1e-5`).
    #[tree(skip)]
    pub eps: f32,
}

impl InstanceNorm {
    /// A layer over `dims` features with MLX's defaults: not affine, `eps = 1e-5`.
    pub fn new(dims: i32) -> Self {
        Self {
            weight: None,
            bias: None,
            dims,
            eps: 1e-5,
        }
    }

    /// With or without (`false`, the default) a learned scale (ones) and shift (zeros).
    #[track_caller]
    pub fn affine(mut self, affine: bool) -> Self {
        self.weight = affine.then(|| Param::new(ops::ones([self.dims], DType::F32)));
        self.bias = affine.then(|| Param::new(ops::zeros([self.dims], DType::F32)));
        self
    }

    /// Sets `eps`.
    pub fn eps(mut self, eps: f32) -> Self {
        self.eps = eps;
        self
    }

    /// The normalised `x` (`[N, …, C]`, at least 3 axes).
    #[track_caller]
    pub fn forward(&self, x: &Array) -> Array {
        let shape = x.shape().to_vec();
        let n = shape.len();
        if n < 3 {
            return invalid(
                "instance_norm",
                format!("expected at least 3 axes [N, …, C], got {shape:?}"),
            );
        }
        let (batch, features) = (shape[0], shape[n - 1]);
        let n = n as i32;
        let first: Vec<i32> = [0, n - 1].into_iter().chain(1..n - 1).collect();
        let y = x.transpose(first).reshape([batch, features, -1]);
        let y = fast::layer_norm(&y, None, None, self.eps);
        let mut grouped = vec![batch, features];
        grouped.extend(&shape[1..shape.len() - 1]);
        let last: Vec<i32> = [0].into_iter().chain(2..n).chain([1]).collect();
        let y = y.reshape(grouped).transpose(last);
        affine(y, self.weight.as_ref(), self.bias.as_ref())
    }
}

/// Batch normalisation over `[N, C]`, `[N, L, C]` or `[N, H, W, C]` (MLX's
/// `nn.BatchNorm`): in training mode each feature is normalised with the batch's mean and
/// variance over every axis but the last; in evaluation mode with the running statistics.
///
/// [`BatchNorm::forward`] also updates the running statistics in training mode:
/// `running = (1 − momentum) · running + momentum · batch` (the variance unbiased), as MLX.
/// [`BatchNorm::normalize`] leaves them unchanged, for use inside a gradient function that
/// borrows the model. The running statistics are buffers (saved and loaded, never trained).
#[derive(Debug, Clone, Module)]
pub struct BatchNorm {
    /// The scale, `[num_features]` (ones), if affine.
    pub weight: Option<Param>,
    /// The shift, `[num_features]` (zeros), if affine.
    pub bias: Option<Param>,
    /// The running mean, `[num_features]` (zeros), if tracked.
    #[tree(buffer)]
    pub running_mean: Option<Array>,
    /// The running variance, `[num_features]` (ones), if tracked.
    #[tree(buffer)]
    pub running_var: Option<Array>,
    /// Added to the variance (MLX's default `1e-5`).
    #[tree(skip)]
    pub eps: f32,
    /// The weight of a batch's statistics in the running ones (MLX's default `0.1`).
    #[tree(skip)]
    pub momentum: f32,
    /// Training (`true`, the default) or evaluation mode.
    #[tree(mode)]
    pub training: bool,
}

impl BatchNorm {
    /// A layer over `num_features` features with MLX's defaults: affine, tracking running
    /// statistics, `eps = 1e-5`, `momentum = 0.1`, in training mode.
    #[track_caller]
    pub fn new(num_features: i32) -> Self {
        Self {
            weight: Some(Param::new(ops::ones([num_features], DType::F32))),
            bias: Some(Param::new(ops::zeros([num_features], DType::F32))),
            running_mean: Some(ops::zeros([num_features], DType::F32)),
            running_var: Some(ops::ones([num_features], DType::F32)),
            eps: 1e-5,
            momentum: 0.1,
            training: true,
        }
    }

    /// Sets `eps`.
    pub fn eps(mut self, eps: f32) -> Self {
        self.eps = eps;
        self
    }

    /// Sets the momentum of the running statistics.
    pub fn momentum(mut self, momentum: f32) -> Self {
        self.momentum = momentum;
        self
    }

    /// With (`true`, the default) or without the learned scale and shift.
    pub fn affine(mut self, affine: bool) -> Self {
        if !affine {
            self.weight = None;
            self.bias = None;
        }
        self
    }

    /// Without running statistics: batch statistics are used in both modes.
    pub fn without_running_stats(mut self) -> Self {
        self.running_mean = None;
        self.running_var = None;
        self
    }

    /// The normalised `x`, updating the running statistics in training mode.
    #[track_caller]
    pub fn forward(&mut self, x: &Array) -> Array {
        let (y, stats) = self.apply(x, true);
        if let Some((mean, var)) = stats {
            self.running_mean = Some(mean);
            self.running_var = Some(var);
        }
        y
    }

    /// The normalised `x`, leaving the running statistics unchanged.
    #[track_caller]
    pub fn normalize(&self, x: &Array) -> Array {
        self.apply(x, false).0
    }

    #[track_caller]
    fn apply(&self, x: &Array, update: bool) -> (Array, Option<(Array, Array)>) {
        let shape = x.shape();
        if !(2..=4).contains(&shape.len()) {
            let e = invalid(
                "batch_norm",
                format!("expected 2, 3 or 4 axes, got {}", shape.len()),
            );
            return (e, None);
        }
        if self.training && shape[..shape.len() - 1].iter().product::<i32>() == 1 {
            let e = invalid(
                "batch_norm",
                "training needs more than one value per feature".into(),
            );
            return (e, None);
        }
        let axes: Vec<i32> = (0..shape.len() as i32 - 1).collect();
        let running = self.running_mean.as_ref().zip(self.running_var.as_ref());
        let (mean, var, stats) = match running {
            Some((m, v)) if !self.training => (m.clone(), v.clone(), None),
            _ => {
                let mean = x.mean(&axes[..]);
                let var = x.var(&axes[..]);
                let stats = running.filter(|_| update).map(|(rm, rv)| {
                    let mu = py_float(self.momentum);
                    let unbiased = x.var_with(
                        &axes[..],
                        VarOptions {
                            ddof: 1,
                            keepdims: false,
                        },
                    );
                    (
                        rm.multiply(1.0 - mu).add(mean.multiply(mu)),
                        rv.multiply(1.0 - mu).add(unbiased.multiply(mu)),
                    )
                });
                (mean, var, stats)
            }
        };
        let y = x.subtract(mean).multiply(var.add(self.eps).rsqrt());
        (affine(y, self.weight.as_ref(), self.bias.as_ref()), stats)
    }
}
