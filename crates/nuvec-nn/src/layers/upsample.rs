//! Spatial upsampling (MLX's `nn.Upsample`, `upsample_nearest`, `upsample_linear`,
//! `upsample_cubic`), channels last: inputs are `[N, spatial…, C]`.

use nuvec::{Array, DType, OpErrorKind, Static, ops};

use crate::Module;

#[track_caller]
fn invalid(message: impl Into<String>) -> Array {
    Array::failure("upsample", OpErrorKind::InvalidArgument(message.into()))
}

/// Output positions along an axis of `n` scaled by `scale` (Python's `int(scale * n)`).
fn out_size(n: i32, scale: f64) -> i32 {
    (scale * f64::from(n)) as i32
}

/// `values` shaped to broadcast along spatial axis `dim` of `ndims`.
#[track_caller]
fn along(values: &Array, dim: usize, ndims: usize) -> Array {
    let mut shape = vec![1; ndims];
    shape[dim] = -1;
    values.reshape(shape)
}

/// Float32 positions `0..m`.
#[track_caller]
fn positions(m: i32) -> Array {
    ops::arange(0, m, 1).astype(DType::F32)
}

/// The input coordinate of every output position.
#[track_caller]
fn scaled_indices(n: i32, scale: f64, align_corners: bool, dim: usize, ndims: usize) -> Array {
    let m = out_size(n, scale);
    let indices = if align_corners {
        positions(m).multiply(f64::from(n - 1) / f64::from((m - 1).max(1)))
    } else {
        let step = 1.0 / scale;
        let start = (f64::from(m - 1) * step - f64::from(n) + 1.0) / 2.0;
        positions(m).multiply(step).subtract(start)
    };
    along(&indices, dim, ndims)
}

/// Taps along one axis: (input positions, weights broadcastable to the gathered samples).
type Taps = Vec<(Array, Array)>;

#[track_caller]
fn index(indices: &Array, n: i32) -> Array {
    ops::clip(indices, 0.0, f64::from(n - 1)).astype(DType::U32)
}

#[track_caller]
fn linear_taps(n: i32, scale: f64, align_corners: bool, dim: usize, ndims: usize) -> Taps {
    let indices = ops::clip(
        &scaled_indices(n, scale, align_corners, dim, ndims),
        0.0,
        f64::from(n - 1),
    );
    let (left, right) = (indices.floor(), indices.ceil());
    let weight = indices.subtract(&left).expand_dims(-1);
    vec![
        (left.astype(DType::U32), ops::subtract(1, &weight)),
        (right.astype(DType::U32), weight),
    ]
}

#[track_caller]
fn cubic_taps(n: i32, scale: f64, align_corners: bool, dim: usize, ndims: usize) -> Taps {
    let indices = scaled_indices(n, scale, align_corners, dim, ndims);
    let l1 = indices.floor();
    let r1 = indices.add(1).floor();
    let l2 = l1.subtract(1);
    let r2 = r1.add(1);
    let weight = |grid: &Array, near: bool| {
        let a = -0.75;
        let x = indices.subtract(grid).abs();
        let w = if near {
            x.multiply(a + 2.0)
                .subtract(a + 3.0)
                .multiply(&x)
                .multiply(&x)
                .add(1)
        } else {
            x.subtract(5)
                .multiply(&x)
                .add(8)
                .multiply(&x)
                .subtract(4)
                .multiply(a)
        };
        w.expand_dims(-1)
    };
    [(&l1, true), (&r1, true), (&l2, false), (&r2, false)]
        .into_iter()
        .map(|(grid, near)| (index(grid, n), weight(grid, near)))
        .collect()
}

#[track_caller]
fn triangle(x: &Array) -> Array {
    ops::subtract(1.0, x).maximum(0.0)
}

#[track_caller]
fn cubic_aa(x: &Array) -> Array {
    let a = -0.5;
    let inner = x
        .multiply(a + 2.0)
        .subtract(a + 3.0)
        .multiply(x)
        .multiply(x)
        .add(1);
    let outer = x
        .subtract(5)
        .multiply(x)
        .add(8)
        .multiply(x)
        .subtract(4)
        .multiply(a);
    ops::where_(
        x.less_equal(1.0),
        inner,
        ops::where_(x.less_equal(2.0), outer, 0.0),
    )
}

/// Antialiased taps: the kernel stretched by `1 / scale` when downsampling, normalised.
#[track_caller]
fn antialiased_taps(
    n: i32,
    scale: f64,
    dim: usize,
    ndims: usize,
    kernel: fn(&Array) -> Array,
    radius: f64,
) -> Taps {
    let indices = scaled_indices(n, scale, false, dim, ndims);
    let inv_scale = if scale < 1.0 { 1.0 / scale } else { 1.0 };
    let taps = (radius * inv_scale).ceil() as i32 + 1;
    let base = indices.floor();
    let (mut all_idx, mut all_w) = (Vec::new(), Vec::new());
    for k in -taps + 1..taps {
        let idx = base.add(k);
        let dist = indices.subtract(&idx).abs().divide(inv_scale);
        let inside = idx.greater_equal(0).bitwise_and(idx.less(n));
        all_w.push(ops::where_(inside, kernel(&dist), 0.0));
        all_idx.push(idx);
    }
    let sum = all_w[1..].iter().fold(all_w[0].clone(), |s, w| s.add(w));
    let sum = ops::where_(sum.greater(0), &sum, 1.0);
    all_idx
        .iter()
        .zip(&all_w)
        .map(|(idx, w)| (index(idx, n), w.divide(&sum).expand_dims(-1)))
        .collect()
}

/// The interpolation kernel of a mode.
#[derive(Clone, Copy)]
enum Kernel {
    Linear,
    Cubic,
    LinearAa,
    CubicAa,
}

impl Kernel {
    #[track_caller]
    fn taps(self, n: i32, scale: f64, align_corners: bool, dim: usize, ndims: usize) -> Taps {
        match self {
            Self::Linear => linear_taps(n, scale, align_corners, dim, ndims),
            Self::Cubic => cubic_taps(n, scale, align_corners, dim, ndims),
            Self::LinearAa => antialiased_taps(n, scale, dim, ndims, triangle, 1.0),
            Self::CubicAa => antialiased_taps(n, scale, dim, ndims, cubic_aa, 2.0),
        }
    }
}

/// Checks `x`'s rank against `scale` (one factor per spatial axis).
#[track_caller]
fn check(x: &Array, scale: &[f64]) -> Option<Array> {
    let dims = x.ndim().saturating_sub(2);
    if dims == 0 {
        return Some(invalid(format!(
            "expected at least one spatial axis ([N, spatial…, C]), got {} axes",
            x.ndim()
        )));
    }
    (dims != scale.len()).then(|| {
        invalid(format!(
            "expected one scale per spatial axis ({dims}), got {}",
            scale.len()
        ))
    })
}

/// Interpolates one axis at a time (MLX's `_interpolate_separable`).
#[track_caller]
fn separable(x: &Array, scale: &[f64], kernel: Kernel, align_corners: bool) -> Array {
    let ndims = scale.len();
    let mut out = x.clone();
    for (i, &s) in scale.iter().enumerate() {
        let n = x.shape()[i + 1];
        let axis = i as i32 + 1;
        let samples: Vec<Array> = kernel
            .taps(n, s, align_corners, i, ndims)
            .into_iter()
            .map(|(idx, w)| out.take(&idx.reshape([-1]), axis).multiply(w))
            .collect();
        out = samples[1..]
            .iter()
            .fold(samples[0].clone(), |acc, s| acc.add(s));
    }
    out
}

/// Interpolates over every combination of taps at once (MLX's `_interpolate`).
#[track_caller]
fn joint(x: &Array, scale: &[f64], kernel: Kernel, align_corners: bool) -> Array {
    let ndims = scale.len();
    let taps: Vec<Taps> = scale
        .iter()
        .enumerate()
        .map(|(i, &s)| kernel.taps(x.shape()[i + 1], s, align_corners, i, ndims))
        .collect();
    let combos: usize = taps.iter().map(Vec::len).product();
    let mut out: Option<Array> = None;
    for c in 0..combos {
        // The first axis varies slowest, as `itertools.product`.
        let mut rem = c;
        let mut pick = vec![0; ndims];
        for d in (0..ndims).rev() {
            pick[d] = rem % taps[d].len();
            rem /= taps[d].len();
        }
        let mut sample = x.clone();
        let mut weight: Option<Array> = None;
        for (d, &p) in pick.iter().enumerate() {
            let (idx, w) = &taps[d][p];
            sample = sample.take(&idx.reshape([-1]), d as i32 + 1);
            weight = Some(match weight {
                Some(acc) => acc.multiply(w),
                None => w.clone(),
            });
        }
        let term = weight.map_or(sample.clone(), |w| w.multiply(&sample));
        out = Some(match out {
            Some(acc) => acc.add(term),
            None => term,
        });
    }
    out.unwrap_or_else(|| x.clone())
}

/// Nearest-neighbour upsampling of `x` (`[N, spatial…, C]`) by one factor per spatial
/// axis (MLX's `upsample_nearest`); integer factors repeat elements.
#[track_caller]
pub fn upsample_nearest(x: &Array, scale: &[f64]) -> Array {
    if let Some(e) = check(x, scale) {
        return e;
    }
    let dims = scale.len();
    let shape = x.shape().to_vec();
    if scale.iter().all(|s| s.fract() == 0.0) {
        let mut expanded = shape.clone();
        for d in 0..dims {
            expanded.insert(2 + 2 * d, 1);
        }
        let y = x.reshape(expanded.clone());
        for (d, &s) in scale.iter().enumerate() {
            expanded[2 + 2 * d] = s as i32;
        }
        let y = ops::broadcast_to(&y, expanded);
        let mut out = shape;
        for (d, &s) in scale.iter().enumerate() {
            out[d + 1] *= s as i32;
        }
        return y.reshape(out);
    }
    let mut y = x.clone();
    for (d, &s) in scale.iter().enumerate() {
        let n = shape[d + 1];
        let m = out_size(n, s);
        let ratio = f64::from(n) / f64::from(m);
        let indices = if m > n {
            positions(m).add(0.5).multiply(ratio).subtract(0.5).round(0)
        } else {
            positions(m).multiply(ratio)
        };
        y = y.take(&indices.astype(DType::U32), d as i32 + 1);
    }
    y
}

/// Linear (bilinear, trilinear, …) upsampling of `x` (`[N, spatial…, C]`) by one factor
/// per spatial axis (MLX's `upsample_linear`). `antialias` low-pass filters when
/// downsampling and excludes `align_corners`.
#[track_caller]
pub fn upsample_linear(x: &Array, scale: &[f64], align_corners: bool, antialias: bool) -> Array {
    if let Some(e) = check(x, scale) {
        return e;
    }
    match (align_corners, antialias) {
        (true, true) => invalid("antialias needs align_corners off"),
        (false, true) => separable(x, scale, Kernel::LinearAa, false),
        (false, false) => separable(x, scale, Kernel::Linear, false),
        (true, false) => joint(x, scale, Kernel::Linear, true),
    }
}

/// Cubic (bicubic, …) upsampling of `x` (`[N, spatial…, C]`) by one factor per spatial
/// axis (MLX's `upsample_cubic`). `antialias` low-pass filters when downsampling and
/// excludes `align_corners`.
#[track_caller]
pub fn upsample_cubic(x: &Array, scale: &[f64], align_corners: bool, antialias: bool) -> Array {
    if let Some(e) = check(x, scale) {
        return e;
    }
    match (align_corners, antialias) {
        (true, true) => invalid("antialias needs align_corners off"),
        (false, true) => separable(x, scale, Kernel::CubicAa, false),
        _ => joint(x, scale, Kernel::Cubic, align_corners),
    }
}

/// How [`Upsample`] interpolates.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Static)]
pub enum UpsampleMode {
    /// The nearest input element (the default).
    #[default]
    Nearest,
    /// Linear interpolation along each spatial axis.
    Linear,
    /// Cubic interpolation along each spatial axis.
    Cubic,
}

/// Upsampling of `[N, spatial…, C]` (MLX's `nn.Upsample`): each spatial axis of size `n`
/// becomes `⌊scale · n⌋` by nearest, linear or cubic interpolation. No parameters.
#[derive(Debug, Clone, Module)]
pub struct Upsample {
    /// One factor for every spatial axis, or one per axis.
    #[tree(skip)]
    pub scale_factor: Vec<f64>,
    /// The interpolation.
    #[tree(skip)]
    pub mode: UpsampleMode,
    /// Map the corner elements of input and output onto each other (linear and cubic).
    #[tree(skip)]
    pub align_corners: bool,
    /// Low-pass filter when downsampling (linear and cubic, without `align_corners`).
    #[tree(skip)]
    pub antialias: bool,
}

impl Upsample {
    /// Upsampling by `scale_factor` along every spatial axis.
    pub fn new(scale_factor: f64, mode: UpsampleMode) -> Self {
        Self::per_axis(&[scale_factor], mode)
    }

    /// Upsampling by one factor per spatial axis.
    pub fn per_axis(scale_factor: &[f64], mode: UpsampleMode) -> Self {
        Self {
            scale_factor: scale_factor.to_vec(),
            mode,
            align_corners: false,
            antialias: false,
        }
    }

    /// Maps the corner elements of input and output onto each other.
    pub fn align_corners(mut self) -> Self {
        self.align_corners = true;
        self
    }

    /// Low-pass filters when downsampling.
    pub fn antialias(mut self) -> Self {
        self.antialias = true;
        self
    }

    /// The upsampled `x` (`[N, spatial…, C]`).
    #[track_caller]
    pub fn forward(&self, x: &Array) -> Array {
        let dims = x.ndim().saturating_sub(2);
        let scale = match self.scale_factor.as_slice() {
            &[s] => vec![s; dims],
            s => s.to_vec(),
        };
        match self.mode {
            UpsampleMode::Nearest if self.antialias => {
                invalid("nearest-neighbour upsampling cannot antialias")
            }
            UpsampleMode::Nearest => upsample_nearest(x, &scale),
            UpsampleMode::Linear => upsample_linear(x, &scale, self.align_corners, self.antialias),
            UpsampleMode::Cubic => upsample_cubic(x, &scale, self.align_corners, self.antialias),
        }
    }
}
