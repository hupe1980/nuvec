//! Fourier transforms, as MLX's `mx.fft`: complex, real and Hermitian, along one or several
//! axes, and the short-time transforms of signals.
//!
//! - **Types:** complex64 and float32. Other types are converted, as in MLX.
//! - **Lengths:** any. Products of 2, 3, 5, 7, 11 and 13 are the fastest.
//! - **Devices:** Metal and the CPU. A CUDA stream runs them on the CPU, but for a
//!   [`spectrogram`] of windows up to 1,024 samples, which it computes itself.
//! - **Gradients:** `grad`, `vjp`, `jvp` and `vmap`.
//!
//! ```
//! use nuvec_core::{array, fft, fft::Norm};
//!
//! let x = array![1.0f32, 2.0, 3.0, 4.0];
//! let spectrum = fft::rfft(&x, None, -1, Norm::Backward);
//! assert_eq!(spectrum.shape(), [3]); // the other half mirrors this one
//! let back = fft::irfft(&spectrum, None, -1, Norm::Backward);
//! assert_eq!(back.to_vec::<f32>().unwrap(), [1.0, 2.0, 3.0, 4.0]);
//! ```

use std::panic::Location;

use nuvec_cpu::Transform;

use crate::array::Data;
use crate::buffer::Buffer;
use crate::kernels::Operand;
use crate::ops::{PadMode, imp};
use crate::primitive::Primitive;
use crate::{Array, Axes, DType, Error, IntoResult, Result, SliceArg, ops};

/// Which direction carries the factor `1 / n` (MLX's `norm`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Norm {
    /// The inverse transform.
    #[default]
    Backward,
    /// Both, as `1 / √n`: the transform keeps the length of a vector.
    Ortho,
    /// The forward transform.
    Forward,
}

/// A transform along one axis, as recorded in the graph.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct FftOp {
    pub(crate) transform: Transform,
    /// The length: of the output for `RealInverse`, else of the input. A shorter input counts
    /// as padded with zeros.
    pub(crate) n: usize,
    pub(crate) axis: usize,
    /// `f32::to_bits` of the factor of the result.
    pub(crate) scale: u32,
    /// Transforms every window of `n` values that starts at a multiple of this along the last
    /// axis, times the second input: `[.., t]` to `[.., frames, n_out]`.
    pub(crate) hop: Option<usize>,
    /// The result is the squared magnitude of each value of a forward transform, as float32.
    pub(crate) power: bool,
}

fn invalid(m: impl std::fmt::Display) -> Error {
    Error::InvalidArgument(format!("fft: {m}"))
}

/// The npm package has no transforms: their code would be a sixth of its size.
fn built() -> Result<()> {
    match cfg!(all(target_arch = "wasm32", nuvec_dense_wasm)) {
        true => Err(invalid("not in the browser build")),
        false => Ok(()),
    }
}

fn record(op: FftOp, inputs: Vec<Array>) -> Result<Array> {
    Ok(Array::from_op(Primitive::Fft(op), inputs)?.swap_remove(0))
}

impl FftOp {
    /// The input's shape and strides with the windows as an axis of their own before the last.
    pub(crate) fn lanes(&self, shape: &[usize], strides: &[isize]) -> (Vec<usize>, Vec<isize>) {
        let (mut shape, mut strides) = (shape.to_vec(), strides.to_vec());
        if let Some(hop) = self.hop {
            let step = strides[self.axis];
            shape.insert(self.axis, (shape[self.axis] - self.n) / hop + 1);
            shape[self.axis + 1] = self.n;
            strides.insert(self.axis, step * hop as isize);
        }
        (shape, strides)
    }

    /// The transformed axis of [`lanes`](Self::lanes).
    pub(crate) fn lane_axis(&self) -> usize {
        self.axis + usize::from(self.hop.is_some())
    }

    pub(crate) fn scale(&self) -> f32 {
        f32::from_bits(self.scale)
    }

    /// The output's dtype and shape, after checking the inputs.
    pub(crate) fn output(&self, inputs: &[Array]) -> Result<(DType, Vec<usize>)> {
        built()?;
        let (complex_in, complex_out) = self.transform.complex();
        let dtype = |complex| {
            if complex {
                DType::Complex64
            } else {
                DType::F32
            }
        };
        let (n_in, n_out) = self.transform.lengths(self.n);
        let x = &inputs[0];
        if inputs.len() != 1 + usize::from(self.hop.is_some())
            || x.dtype() != dtype(complex_in)
            || self.axis >= x.ndim()
            || self.n == 0
            || self.n > i32::MAX as usize
            || (self.power && !complex_out)
        {
            return Err(invalid("the inputs do not fit the transform"));
        }
        let given = x.dims()[self.axis];
        let fits = match self.hop {
            None => given <= n_in,
            Some(hop) => {
                let w = &inputs[1];
                hop > 0
                    && self.axis + 1 == x.ndim()
                    && self.transform != Transform::RealInverse
                    && given >= self.n
                    && w.dtype() == DType::F32
                    && w.dims() == [self.n]
            }
        };
        if !fits {
            return Err(invalid(format!(
                "an input of shape {:?} does not fit a transform of length {}",
                x.dims(),
                self.n
            )));
        }
        let (mut shape, _) = self.lanes(x.dims(), &vec![0; x.ndim()]);
        shape[self.lane_axis()] = n_out;
        Ok((dtype(complex_out && !self.power), shape))
    }

    pub(crate) fn eval_cpu(&self, operands: &[Operand<'_>]) -> Result<Vec<Data>> {
        built()?;
        let (meta, data) = operands[0];
        let (_, complex_out) = self.transform.complex();
        let (mut shape, strides) = self.lanes(&meta.shape, &meta.strides);
        let axis = self.lane_axis();
        fn view<'a>(data: &'a Data, strides: &'a [isize]) -> nuvec_cpu::View<'a, f32> {
            nuvec_cpu::View {
                data: data.buffer.typed(),
                offset: data.offset,
                strides,
            }
        }
        let window = operands.get(1).map(|&(m, d)| view(d, &m.strides));
        let input = shape.clone();
        shape[axis] = self.transform.lengths(self.n).1;
        let width = 1 + usize::from(complex_out);
        let size: usize = shape.iter().product::<usize>() * width;
        let mut out = Buffer::try_alloc(size * size_of::<f32>())?;
        nuvec_cpu::fft(
            self.transform,
            self.n,
            self.scale(),
            &input,
            axis,
            view(data, &strides),
            window,
            out.typed_mut(),
        );
        if self.power {
            let mut power = Buffer::try_alloc(size / 2 * size_of::<f32>())?;
            let pairs = out.typed::<f32>().chunks_exact(2);
            for (p, z) in power.typed_mut::<f32>().iter_mut().zip(pairs) {
                *p = z[0] * z[0] + z[1] * z[1];
            }
            out = power;
        }
        Ok(vec![Data::new(out)])
    }

    /// The windows of `x` as an array of their own, times the window.
    fn windows(&self, x: &Array, w: &Array) -> Result<Array> {
        let (n, hop) = (self.n, self.hop.expect("windows"));
        let frames = (x.dims()[self.axis] - n) / hop + 1;
        let starts = ops::arange_as(0, frames as i32, 1, DType::I32).multiply(hop as i32);
        let at = starts
            .expand_dims(-1)
            .add(ops::arange_as(0, n as i32, 1, DType::I32));
        x.take(&at, self.axis as i32).multiply(w).into_result()
    }

    /// The transform whose squared magnitudes this one gives.
    fn spectrum(&self) -> Self {
        Self {
            power: false,
            ..*self
        }
    }

    /// The transform of each window, from the array of windows.
    fn unframed(&self) -> Self {
        Self {
            axis: self.lane_axis(),
            hop: None,
            ..*self
        }
    }

    /// The adjoint: the opposite transform with the same factor, cut to the input's length.
    pub(crate) fn vjp(
        &self,
        inputs: &[Array],
        g: &Array,
        wanted: &[bool],
    ) -> Result<Vec<Option<Array>>> {
        built()?;
        if self.power {
            let plain = self.spectrum();
            let f = move |v: &[Array]| -> Result<Vec<Array>> {
                let z = record(plain, v.to_vec())?;
                Ok(vec![
                    z.real().square().add(z.imag().square()).into_result()?,
                ])
            };
            let (_, grads) = crate::vjp_flat(f, inputs, std::slice::from_ref(g))?;
            return Ok(grads
                .into_iter()
                .zip(wanted)
                .map(|(g, &w)| w.then_some(g))
                .collect());
        }
        if self.hop.is_some() {
            let op = *self;
            let primals = [inputs[0].clone(), inputs[1].clone()];
            let f = move |v: &[Array]| -> Result<Vec<Array>> {
                Ok(vec![record(
                    op.unframed(),
                    vec![op.windows(&v[0], &v[1])?],
                )?])
            };
            let (_, grads) = crate::vjp_flat(f, &primals, std::slice::from_ref(g))?;
            return Ok(grads
                .into_iter()
                .zip(wanted)
                .map(|(g, &w)| w.then_some(g))
                .collect());
        }
        let opposite = |transform| Self { transform, ..*self };
        let grad = match self.transform {
            Transform::Forward => record(opposite(Transform::Inverse), vec![g.clone()])?,
            Transform::Inverse => record(opposite(Transform::Forward), vec![g.clone()])?,
            // Only one of each mirrored pair is an output of `Real`, and stands for both as an
            // input of `RealInverse`.
            Transform::Real => {
                let g = g.multiply(self.pair_weights(0.5, g.ndim()));
                record(opposite(Transform::RealInverse), vec![g])?
            }
            Transform::RealInverse => {
                let g = record(opposite(Transform::Real), vec![g.clone()])?;
                g.multiply(self.pair_weights(2.0, g.ndim())).into_result()?
            }
        };
        let len = inputs[0].dims()[self.axis];
        Ok(vec![Some(cut(&grad, self.axis, len)?)])
    }

    /// `inner` for the values of a half spectrum that have a mirrored one, 1 for the others.
    fn pair_weights(&self, inner: f32, ndim: usize) -> Array {
        let n = self.n;
        let half = n / 2 + 1;
        let weights: Vec<f32> = (0..half)
            .map(|k| if k == 0 || 2 * k == n { 1.0 } else { inner })
            .collect();
        let mut shape = vec![1usize; ndim];
        shape[self.axis] = half;
        Array::from_slice(&weights, &shape)
    }

    /// The forward derivative: linear in the signal and in the window.
    pub(crate) fn jvp(&self, inputs: &[Array], tangents: &[Option<Array>]) -> Result<Vec<Array>> {
        built()?;
        if self.power {
            let plain = self.spectrum();
            let z = record(plain, inputs.to_vec())?;
            let dz = plain.jvp(inputs, tangents)?.swap_remove(0);
            let d = z
                .real()
                .multiply(dz.real())
                .add(z.imag().multiply(dz.imag()));
            return Ok(vec![d.multiply(2.0).into_result()?]);
        }
        let mut total: Option<Array> = None;
        for (i, t) in tangents.iter().enumerate() {
            let Some(t) = t else { continue };
            let mut all = inputs.to_vec();
            all[i] = t.clone();
            let term = record(*self, all)?;
            total = Some(match total {
                Some(sum) => sum.add(&term).into_result()?,
                None => term,
            });
        }
        Ok(vec![total.expect("one tangent at least")])
    }

    pub(crate) fn vmap(
        &self,
        inputs: &[Array],
        axes: &[Option<usize>],
    ) -> Result<(Vec<Array>, usize)> {
        built()?;
        let batched = Self {
            axis: self.axis + 1,
            ..*self
        };
        let x = match axes[0] {
            Some(axis) => crate::batching::move_axis(&inputs[0], axis, 0)?,
            None => {
                let b = inputs[1].dims()[axes[1].expect("one batched input")];
                let mut shape = vec![b];
                shape.extend_from_slice(inputs[0].dims());
                imp::broadcast_to(&imp::expand_dims(&inputs[0], 0)?, &shape)?
            }
        };
        let Some(&window_axis) = axes.get(1) else {
            return Ok((vec![record(batched, vec![x])?], 0));
        };
        let Some(axis) = window_axis else {
            return Ok((vec![record(batched, vec![x, inputs[1].clone()])?], 0));
        };
        // One window per element of the batch.
        let w = crate::batching::move_axis(&inputs[1], axis, 0)?;
        let mut shape = vec![1usize; x.ndim() + 1];
        shape[0] = w.dims()[0];
        shape[x.ndim()] = self.n;
        let shape: Vec<isize> = shape.iter().map(|&d| d as isize).collect();
        let frames = batched.windows(&x, &imp::reshape(&w, &shape)?)?;
        Ok((vec![record(batched.unframed(), vec![frames])?], 0))
    }
}

/// The first `len` values of `a` along `axis`.
fn cut(a: &Array, axis: usize, len: usize) -> Result<Array> {
    if a.dims()[axis] == len {
        return Ok(a.clone());
    }
    let mut args = vec![SliceArg::full(); a.ndim()];
    args[axis] = SliceArg::new(None, Some(len as isize), 1);
    imp::slice(a, &args)
}

/// The factor of one direction over transforms of `n` values.
fn factor(norm: Norm, inverse: bool, n: usize) -> f32 {
    let n = n as f64;
    (match (norm, inverse) {
        (Norm::Backward, false) | (Norm::Forward, true) => 1.0,
        (Norm::Backward, true) | (Norm::Forward, false) => 1.0 / n,
        (Norm::Ortho, _) => 1.0 / n.sqrt(),
    }) as f32
}

/// One transform of `a` along `axis`, cut to its length (a shorter axis counts as padded).
fn along(a: &Array, transform: Transform, n: usize, axis: usize, norm: Norm) -> Result<Array> {
    let (n_in, _) = transform.lengths(n);
    let inverse = matches!(transform, Transform::Inverse | Transform::RealInverse);
    let dtype = match transform {
        Transform::Real => DType::F32,
        _ => DType::Complex64,
    };
    let a = cut(a, axis, a.dims()[axis].min(n_in))?;
    record(
        FftOp {
            transform,
            n,
            axis,
            scale: factor(norm, inverse, n).to_bits(),
            hop: None,
            power: false,
        },
        vec![imp::astype(&a, dtype)?],
    )
}

/// The transforms along `axes`, which a real one ends (forward) or starts from (inverse).
fn transform_n(
    a: &Array,
    lengths: Option<&[i32]>,
    axes: &[usize],
    (real, inverse): (bool, bool),
    norm: Norm,
) -> Result<Array> {
    if a.ndim() == 0 {
        return Err(invalid("the array needs at least one dimension"));
    }
    let Some((&last, others)) = axes.split_last() else {
        return Ok(a.clone());
    };
    if let Some(n) = lengths
        && n.len() != axes.len()
    {
        return Err(invalid(format!(
            "{} lengths for {} axes",
            n.len(),
            axes.len()
        )));
    }
    let length = |i: usize| match lengths {
        Some(n) => usize::try_from(n[i]).unwrap_or(0),
        None if real && inverse && i == others.len() => 2 * a.dims()[axes[i]].saturating_sub(1),
        None => a.dims()[axes[i]],
    };
    if let Some(i) = (0..axes.len()).find(|&i| !(1..=i32::MAX as usize).contains(&length(i))) {
        return Err(invalid(format!(
            "the length along axis {} must be at least 1",
            axes[i]
        )));
    }
    let complex = match inverse {
        false => Transform::Forward,
        true => Transform::Inverse,
    };
    let n_last = length(others.len());
    // Before the longest work, everything that will not be used is cut away.
    let mut out = a.clone();
    if real && inverse {
        out = cut(&out, last, a.dims()[last].min(n_last / 2 + 1))?;
    }
    if !(real && inverse) {
        let first = if real { Transform::Real } else { complex };
        out = along(&out, first, n_last, last, norm)?;
    }
    for (i, &axis) in others.iter().enumerate().rev() {
        out = along(&out, complex, length(i), axis, norm)?;
    }
    if real && inverse {
        out = along(&out, Transform::RealInverse, n_last, last, norm)?;
    }
    Ok(out)
}

#[track_caller]
fn sticky(name: &'static str, a: &Array, f: impl FnOnce() -> Result<Array>) -> Array {
    Array::sticky(name, Location::caller(), &[a], f)
}

macro_rules! transforms {
    ($($(#[$one_doc:meta])* $one:ident, $(#[$n_doc:meta])* $n:ident: $kind:expr;)*) => {$(
        $(#[$one_doc])*
        #[track_caller]
        pub fn $one(a: &Array, n: Option<i32>, axis: i32, norm: Norm) -> Array {
            sticky(concat!("fft::", stringify!($one)), a, || {
                let axes = axis.axes_spec().list(a.ndim())?;
                transform_n(a, n.as_ref().map(std::slice::from_ref), &axes, $kind, norm)
            })
        }

        $(#[$n_doc])*
        #[track_caller]
        pub fn $n(a: &Array, lengths: Option<&[i32]>, axes: impl Axes, norm: Norm) -> Array {
            sticky(concat!("fft::", stringify!($n)), a, || {
                let axes = axes.axes_spec().list(a.ndim())?;
                transform_n(a, lengths, &axes, $kind, norm)
            })
        }
    )*};
}

transforms! {
    /// The discrete Fourier transform along `axis`: `Σ x[j] e^(−2πi jk / n)`. The input is cut
    /// or padded with zeros to `n` values.
    fft,
    /// [`fft`] along each of `axes` (`..`: all), over `lengths` values each.
    fftn: (false, false);
    /// The inverse of [`fft`].
    ifft,
    /// The inverse of [`fftn`].
    ifftn: (false, true);
    /// The first `n / 2 + 1` values of the [`fft`] of real values. The rest mirrors them.
    rfft,
    /// [`rfft`] along the last of `axes`, then [`fft`] along the others.
    rfftn: (true, false);
    /// The inverse of [`rfft`]: `n` real values (`2 (m − 1)` for an axis of length `m` when
    /// `None`; pass `n` to get an odd number back).
    irfft,
    /// The inverse of [`rfftn`]. `lengths` are the output's.
    irfftn: (true, true);
}

/// The [`fft`] of a signal whose spectrum is real, from the first half of the signal: `n` real
/// values (`2 (m − 1)` when `None`).
#[track_caller]
pub fn hfft(a: &Array, n: Option<i32>, axis: i32, norm: Norm) -> Array {
    irfft(&a.conj(), n, axis, swapped(norm))
}

/// The inverse of [`hfft`].
#[track_caller]
pub fn ihfft(a: &Array, n: Option<i32>, axis: i32, norm: Norm) -> Array {
    rfft(a, n, axis, swapped(norm)).conj()
}

fn swapped(norm: Norm) -> Norm {
    match norm {
        Norm::Backward => Norm::Forward,
        Norm::Ortho => Norm::Ortho,
        Norm::Forward => Norm::Backward,
    }
}

#[track_caller]
fn shifted(name: &'static str, a: &Array, axes: impl Axes, sign: i32) -> Array {
    sticky(name, a, || {
        let axes = axes.axes_spec().list(a.ndim())?;
        if axes.is_empty() {
            return Ok(a.clone());
        }
        let shifts: Vec<i32> = axes
            .iter()
            .map(|&d| sign * (a.dims()[d] / 2) as i32)
            .collect();
        let axes: Vec<i32> = axes.iter().map(|&d| d as i32).collect();
        ops::roll(a, &shifts, Some(&axes)).into_result()
    })
}

/// The zero frequency moved to the middle of `axes` (`..`: all).
#[track_caller]
pub fn fftshift(a: &Array, axes: impl Axes) -> Array {
    shifted("fft::fftshift", a, axes, 1)
}

/// The inverse of [`fftshift`].
#[track_caller]
pub fn ifftshift(a: &Array, axes: impl Axes) -> Array {
    shifted("fft::ifftshift", a, axes, -1)
}

#[track_caller]
fn frequencies(name: &'static str, n: i32, d: f64, dtype: DType, half: bool) -> Array {
    Array::sticky(name, Location::caller(), &[], || {
        if n < 1 {
            return Err(invalid(format!("{n} frequencies")));
        }
        if d == 0.0 {
            return Err(invalid("a sample spacing of 0"));
        }
        if !matches!(dtype, DType::F16 | DType::BF16 | DType::F32 | DType::F64) {
            return Err(Error::unsupported_dtype(name, dtype));
        }
        let n = i64::from(n);
        let count = if half { n / 2 + 1 } else { n };
        let positive = if half { count } else { (n + 1) / 2 };
        let step = 1.0 / (n as f64 * d);
        let values: Vec<f64> = (0..count)
            .map(|k| (if k < positive { k } else { k - n }) as f64 * step)
            .collect();
        if dtype == DType::F64 {
            return Ok(Array::from_slice(&values, [count as usize]));
        }
        let values: Vec<f32> = values.iter().map(|&v| v as f32).collect();
        imp::astype(&Array::from_slice(&values, [count as usize]), dtype)
    })
}

/// The frequencies of [`fft`]'s `n` values for samples `d` apart, in cycles per unit of `d`.
#[track_caller]
pub fn fftfreq(n: i32, d: f64, dtype: DType) -> Array {
    frequencies("fft::fftfreq", n, d, dtype, false)
}

/// The frequencies of [`rfft`]'s `n / 2 + 1` values, as [`fftfreq`].
#[track_caller]
pub fn rfftfreq(n: i32, d: f64, dtype: DType) -> Array {
    frequencies("fft::rfftfreq", n, d, dtype, true)
}

/// How [`stft`] and [`istft`] cut a signal into windows.
///
/// ```
/// use nuvec_core::{DType, fft, fft::Stft, ops};
///
/// // Whisper's spectrogram: 25 ms windows every 10 ms at 16 kHz.
/// let signal = ops::zeros([16_000], DType::F32);
/// let spectrum = fft::stft(&signal, &Stft::new(400).hop(160));
/// assert_eq!(spectrum.shape(), [201, 101]); // frequencies, frames
/// ```
#[derive(Debug, Clone)]
pub struct Stft {
    n_fft: i32,
    hop: i32,
    win_length: Option<i32>,
    window: Option<Array>,
    center: bool,
    pad_mode: PadMode,
    norm: Norm,
    onesided: Option<bool>,
}

impl Stft {
    /// Transforms of `n_fft` values every `n_fft / 4`, centered with reflected ends, no window.
    pub fn new(n_fft: i32) -> Self {
        Self {
            n_fft,
            hop: n_fft / 4,
            win_length: None,
            window: None,
            center: true,
            pad_mode: PadMode::Reflect,
            norm: Norm::Backward,
            onesided: None,
        }
    }

    /// The samples between two windows.
    pub fn hop(mut self, samples: i32) -> Self {
        self.hop = samples;
        self
    }

    /// The factors of the samples: at most `n_fft`, centered.
    pub fn window(mut self, window: &Array) -> Self {
        self.window = Some(window.clone());
        self
    }

    /// The length of the default window of ones.
    pub fn win_length(mut self, samples: i32) -> Self {
        self.win_length = Some(samples);
        self
    }

    /// Whether frame `i` is centered on sample `i · hop` (the default) or starts there.
    pub fn center(mut self, center: bool) -> Self {
        self.center = center;
        self
    }

    /// How a centered signal continues past its ends.
    pub fn pad_mode(mut self, mode: PadMode) -> Self {
        self.pad_mode = mode;
        self
    }

    /// The normalization of each transform.
    pub fn norm(mut self, norm: Norm) -> Self {
        self.norm = norm;
        self
    }

    /// Whether the spectrum is the half of a real signal's. By default as the signal is.
    pub fn onesided(mut self, onesided: bool) -> Self {
        self.onesided = Some(onesided);
        self
    }

    /// The transform's length and the hop.
    fn checked(&self) -> Result<(usize, usize)> {
        if self.n_fft < 1 || self.hop < 1 {
            return Err(invalid(format!(
                "windows of {} samples every {}",
                self.n_fft, self.hop
            )));
        }
        Ok((self.n_fft as usize, self.hop as usize))
    }

    /// The window over `n_fft` samples.
    fn factors(&self) -> Result<Array> {
        let window = match &self.window {
            Some(w) => imp::astype(w, DType::F32)?,
            None => ops::ones([self.win_length.unwrap_or(self.n_fft)], DType::F32),
        };
        if window.ndim() != 1 || window.size() > self.n_fft as usize {
            return Err(invalid(format!(
                "a window of shape {:?} for transforms of {} values",
                window.dims(),
                self.n_fft
            )));
        }
        let rest = self.n_fft - window.size() as i32;
        if rest == 0 {
            return Ok(window);
        }
        let before = rest / 2;
        ops::pad(&window, &[(before, rest - before)], PadMode::Constant, 0.0).into_result()
    }
}

/// The spectrum of each window of a signal `[.., samples]`: `[.., frequencies, frames]`.
#[track_caller]
pub fn stft(x: &Array, options: &Stft) -> Array {
    sticky("fft::stft", x, || framed(x, options, false))
}

/// The power of each window's spectrum (`|stft|²`, float32): `[.., frequencies, frames]`.
/// One pass writes it: the complex spectrum is never stored.
///
/// ```
/// use nuvec_core::{DType, fft, fft::Stft, ops};
///
/// let signal = ops::ones([16_000], DType::F32);
/// let power = fft::spectrogram(&signal, &Stft::new(400).hop(160));
/// assert_eq!((power.shape(), power.dtype()), (&[201, 101][..], DType::F32));
/// ```
#[track_caller]
pub fn spectrogram(x: &Array, options: &Stft) -> Array {
    sticky("fft::spectrogram", x, || framed(x, options, true))
}

/// The longest window whose spectrum is a matrix product on CUDA.
#[cfg(all(feature = "cuda", target_os = "linux"))]
const MOST_DENSE: usize = 1024;
/// Windows transformed at once: 16 MB of samples for windows of 512.
#[cfg(any(test, all(feature = "cuda", target_os = "linux")))]
const DENSE_FRAMES: usize = 8192;

/// The power of the real spectrum of each window of `x` (`[.., samples]`, float32) times
/// `window`: `[.., frames, n / 2 + 1]`, as a product with the cosines and sines. For short
/// windows a GPU takes less time for it than for reading the samples back.
#[cfg(any(test, all(feature = "cuda", target_os = "linux")))]
fn dense_power(x: &Array, n: usize, hop: usize, window: &Array) -> Array {
    let (n, hop) = (n as i32, hop as i32);
    let bins = n / 2 + 1;
    let turn = |quarter: f64| {
        let angle = |k: i32| 2.0 * std::f64::consts::PI * f64::from(k) / f64::from(n);
        let table: Vec<f32> = (0..n).map(|k| (angle(k) - quarter).cos() as f32).collect();
        Array::from_slice(&table, [n])
    };
    let samples = ops::arange(0, n, 1).expand_dims(1);
    let at = ops::remainder(&(&samples * ops::arange(0, bins, 1)), n);
    let quarter = std::f64::consts::FRAC_PI_2;
    let basis = [0.0, quarter].map(|q| ops::take(&turn(q), &at, 0));
    let basis = ops::concatenate(&basis, 1) * window.expand_dims(1);
    let frames = (x.shape()[x.ndim() - 1] - n) / hop + 1;
    let parts: Vec<Array> = (0..frames)
        .step_by(DENSE_FRAMES)
        .map(|first| {
            let count = (frames - first).min(DENSE_FRAMES as i32);
            let from = first * hop;
            let x = x.i((crate::Ellipsis, from..from + (count - 1) * hop + n));
            let starts = (ops::arange(0, count, 1) * hop).expand_dims(1);
            let windows = ops::take(&x, &(starts + ops::arange(0, n, 1)), -1);
            let parts = windows.matmul(&basis).square();
            parts.i((crate::Ellipsis, ..bins)) + parts.i((crate::Ellipsis, bins..))
        })
        .collect();
    match &parts[..] {
        [one] => one.clone(),
        _ => ops::concatenate(&parts, -2),
    }
}

fn framed(x: &Array, options: &Stft, power: bool) -> Result<Array> {
    {
        let (n, hop) = options.checked()?;
        if x.ndim() == 0 {
            return Err(invalid("the signal needs at least one dimension"));
        }
        let onesided = options.onesided.unwrap_or(x.dtype() != DType::Complex64);
        let (transform, dtype) = match onesided {
            true => (Transform::Real, DType::F32),
            false => (Transform::Forward, DType::Complex64),
        };
        let mut x = imp::astype(x, dtype)?;
        let axis = x.ndim() - 1;
        if options.center {
            let mut widths = vec![(0, 0); axis + 1];
            widths[axis] = ((n / 2) as i32, (n / 2) as i32);
            x = ops::pad(&x, &widths, options.pad_mode, 0.0).into_result()?;
        }
        if x.dims()[axis] < n {
            return Err(invalid(format!(
                "a signal of {} samples is shorter than one window of {n}",
                x.dims()[axis]
            )));
        }
        let scale = factor(options.norm, false, n);
        #[cfg(all(feature = "cuda", target_os = "linux"))]
        if power
            && onesided
            && n <= MOST_DENSE
            && crate::default_stream().device.kind == crate::DeviceKind::Cuda
        {
            let power = dense_power(&x, n, hop, &(options.factors()? * scale)).into_result()?;
            return ops::swapaxes(&power, -1, -2).into_result();
        }
        let op = FftOp {
            transform,
            n,
            axis,
            scale: scale.to_bits(),
            hop: Some(hop),
            power,
        };
        let spectrum = record(op, vec![x, options.factors()?])?;
        ops::swapaxes(&spectrum, -1, -2).into_result()
    }
}

/// The signal of a spectrum `[.., frequencies, frames]` made by [`stft`] with the same options,
/// cut or padded to `length` samples when given.
#[track_caller]
pub fn istft(spectrum: &Array, options: &Stft, length: Option<i32>) -> Array {
    sticky("fft::istft", spectrum, || {
        let (n, hop) = options.checked()?;
        let nd = spectrum.ndim();
        if nd < 2 {
            return Err(invalid("the spectrum needs frequencies and frames"));
        }
        let frames = spectrum.dims()[nd - 1];
        let window = options.factors()?;
        let z = ops::swapaxes(spectrum, -1, -2);
        let parts = match options.onesided.unwrap_or(true) {
            true => irfft(&z, Some(options.n_fft), -1, options.norm),
            false => ifft(&z, Some(options.n_fft), -1, options.norm).real(),
        }
        .multiply(&window);
        let total = overlap_add(&parts, hop)?;
        let weights = imp::broadcast_to(&window.square(), &[frames, n])?;
        let signal = total.divide(overlap_add(&weights, hop)?.maximum(1e-8));
        let length = match length {
            Some(l) => Some(usize::try_from(l).map_err(|_| invalid("a negative length"))?),
            None => None,
        };
        let full = n + frames.saturating_sub(1) * hop;
        let start = if options.center { n / 2 } else { 0 };
        let stop = match (length, options.center) {
            (Some(length), _) => full.min(start.saturating_add(length)),
            (None, true) => full - n / 2,
            (None, false) => full,
        };
        let mut args = vec![SliceArg::full(); signal.ndim()];
        args[signal.ndim() - 1] = SliceArg::new(Some(start as isize), Some(stop as isize), 1);
        let signal = imp::slice(&signal, &args)?;
        let have = stop.saturating_sub(start);
        match length {
            Some(length) if length > have => {
                let mut widths = vec![(0, 0); signal.ndim()];
                let missing = i32::try_from(length - have)
                    .map_err(|_| invalid(format!("a signal of {length} samples")))?;
                widths[signal.ndim() - 1] = (0, missing);
                ops::pad(&signal, &widths, PadMode::Constant, 0.0).into_result()
            }
            _ => Ok(signal),
        }
    })
}

/// The sum of windows `[.., frames, n]` laid `hop` apart: `[.., samples]`.
fn overlap_add(parts: &Array, hop: usize) -> Result<Array> {
    let nd = parts.ndim();
    let (frames, n) = (parts.dims()[nd - 2], parts.dims()[nd - 1]);
    let lead = &parts.dims()[..nd - 2];
    // Block `k` of frame `i` lands on block `i + k` of the output: one sum per `k`.
    let per = n.div_ceil(hop);
    let pad = |a: &Array, last: (usize, usize)| -> Result<Array> {
        if last == (0, 0) {
            return Ok(a.clone());
        }
        let mut widths = vec![(0, 0); a.ndim()];
        widths[a.ndim() - 1] = (last.0 as i32, last.1 as i32);
        ops::pad(a, &widths, PadMode::Constant, 0.0).into_result()
    };
    let blocks = pad(parts, (0, per * hop - n))?;
    let flat = |frames: usize, len: usize| -> Vec<isize> {
        let mut shape: Vec<isize> = lead.iter().map(|&d| d as isize).collect();
        match frames {
            0 => shape.push(len as isize),
            f => shape.extend([f as isize, len as isize]),
        }
        shape
    };
    let mut total: Option<Array> = None;
    for k in 0..per {
        let mut args = vec![SliceArg::full(); nd];
        args[nd - 1] = SliceArg::new(Some((k * hop) as isize), Some(((k + 1) * hop) as isize), 1);
        let part = imp::reshape(&imp::slice(&blocks, &args)?, &flat(0, frames * hop))?;
        let part = pad(&part, (k * hop, (per - 1 - k) * hop))?;
        total = Some(match total {
            Some(sum) => sum.add(&part).into_result()?,
            None => part,
        });
    }
    total.ok_or_else(|| invalid("no window"))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The matrix product for CUDA against the transform, across the border of two parts.
    #[test]
    #[cfg_attr(miri, ignore = "SIMD intrinsics and rayon")]
    fn dense_power_is_the_power_of_the_transform() {
        // On the CPU: other tests count the kernels of the GPU.
        crate::with_stream(crate::Device::cpu(), || {
            for (n, hop, samples) in [(400, 160, 16_000), (512, 160, 5_000), (15, 1, 8_300)] {
                let t = ops::arange(0, 2 * samples, 1).astype(DType::F32);
                let x = (&(&t * 0.37).sin() + (&t * &t * 1e-5).cos() * 0.5).reshape([2, samples]);
                let window = (ops::arange(0, n, 1).astype(DType::F32) * 0.01).cos();
                let options = Stft::new(n).hop(hop).center(false).window(&window);
                let expected = spectrogram(&x, &options).swapaxes(-1, -2);
                let got = dense_power(&x, n as usize, hop as usize, &window);
                assert_eq!(got.shape(), expected.shape());
                let largest = expected.max(..).item::<f32>().unwrap();
                let error = (&got - &expected).abs().max(..).item::<f32>().unwrap();
                assert!(error < 2e-6 * largest, "n = {n}: {error} of {largest}");
            }
        });
    }
}
