//! `mlx.core.fft`.

use nuvec::fft::{self as transforms, Norm, Stft};
use nuvec::{DType, ops};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::array::{PyArr, out};
use crate::convert::ArrayArg;
use crate::device::{StreamArg, on};
use crate::dtype::DtypeArg;
use crate::ops::{AxesArg, axes};

fn norm_of(name: &str) -> PyResult<Norm> {
    match name {
        "backward" => Ok(Norm::Backward),
        "ortho" => Ok(Norm::Ortho),
        "forward" => Ok(Norm::Forward),
        _ => Err(PyValueError::new_err(format!(
            "norm must be 'backward', 'ortho' or 'forward', not {name:?}"
        ))),
    }
}

macro_rules! along_one {
    ($($(#[$doc:meta])* $name:ident;)*) => {$(
        $(#[$doc])*
        #[pyfunction]
        #[pyo3(
            signature = (a, n = None, axis = -1, norm = "backward", stream = None),
            text_signature = "(a, n=None, axis=-1, norm='backward', stream=None)"
        )]
        pub(crate) fn $name(
            a: ArrayArg,
            n: Option<i32>,
            axis: i32,
            norm: &str,
            stream: Option<StreamArg>,
        ) -> PyResult<PyArr> {
            let norm = norm_of(norm)?;
            out(on(stream, || transforms::$name(&a.0, n, axis, norm)))
        }
    )*};
}

along_one! {
    /// The discrete Fourier transform along ``axis``, cut or padded with zeros to ``n`` values.
    fft;
    /// The inverse of :func:`fft`.
    ifft;
    /// The first ``n // 2 + 1`` values of the transform of real values. The rest mirrors them.
    rfft;
    /// The inverse of :func:`rfft`: ``n`` real values (``2 * (m - 1)`` by default).
    irfft;
    /// The transform of a signal with a real spectrum, from the first half of the signal.
    hfft;
    /// The inverse of :func:`hfft`.
    ihfft;
}

macro_rules! along_many {
    ($($(#[$doc:meta])* $name:ident, $two:ident: $two_doc:literal;)*) => {$(
        $(#[$doc])*
        #[pyfunction]
        #[pyo3(signature = (a, s = None, axes = None, norm = "backward", stream = None))]
        pub(crate) fn $name(
            a: ArrayArg,
            s: Option<Vec<i32>>,
            axes: Option<AxesArg>,
            norm: &str,
            stream: Option<StreamArg>,
        ) -> PyResult<PyArr> {
            let (a, s, norm) = (a.0, s.as_deref(), norm_of(norm)?);
            if let (Some(s), None) = (s, &axes) {
                // The last axes, one per length.
                let last: Vec<i32> = (0..s.len() as i32).map(|i| i - s.len() as i32).collect();
                return out(on(stream, || transforms::$name(&a, Some(s), last, norm)));
            }
            out(on(stream, || axes!(axes, ax => transforms::$name(&a, s, ax, norm))))
        }

        #[doc = $two_doc]
        #[pyfunction]
        #[pyo3(
            signature = (a, s = None, axes = Some(AxesArg::last_two()), norm = "backward", stream = None),
            text_signature = "(a, s=None, axes=[-2, -1], norm='backward', stream=None)"
        )]
        pub(crate) fn $two(
            a: ArrayArg,
            s: Option<Vec<i32>>,
            axes: Option<AxesArg>,
            norm: &str,
            stream: Option<StreamArg>,
        ) -> PyResult<PyArr> {
            $name(a, s, axes, norm, stream)
        }
    )*};
}

along_many! {
    /// The transform along each of ``axes`` (all by default), over ``s`` values each.
    fftn, fft2: "The transform along two axes; see :func:`fftn`.";
    /// The inverse of :func:`fftn`.
    ifftn, ifft2: "The inverse of :func:`fft2`.";
    /// :func:`rfft` along the last of ``axes``, then :func:`fft` along the others.
    rfftn, rfft2: "The transform of real values along two axes; see :func:`rfftn`.";
    /// The inverse of :func:`rfftn`; ``s`` is the shape of the output.
    irfftn, irfft2: "The inverse of :func:`rfft2`.";
}

/// The zero frequency moved to the middle of ``axes`` (all by default).
#[pyfunction]
#[pyo3(signature = (a, axes = None, stream = None))]
pub(crate) fn fftshift(
    a: ArrayArg,
    axes: Option<AxesArg>,
    stream: Option<StreamArg>,
) -> PyResult<PyArr> {
    out(on(
        stream,
        || axes!(axes, ax => transforms::fftshift(&a.0, ax)),
    ))
}

/// The inverse of :func:`fftshift`.
#[pyfunction]
#[pyo3(signature = (a, axes = None, stream = None))]
pub(crate) fn ifftshift(
    a: ArrayArg,
    axes: Option<AxesArg>,
    stream: Option<StreamArg>,
) -> PyResult<PyArr> {
    out(on(
        stream,
        || axes!(axes, ax => transforms::ifftshift(&a.0, ax)),
    ))
}

/// The frequencies of the ``n`` values of :func:`fft` for samples ``d`` apart.
#[pyfunction]
#[pyo3(signature = (n, d = 1.0, dtype = None, stream = None))]
pub(crate) fn fftfreq(
    n: i32,
    d: f64,
    dtype: Option<DtypeArg>,
    stream: Option<StreamArg>,
) -> PyResult<PyArr> {
    let dtype = dtype.map_or(DType::F32, |d| d.0);
    out(on(stream, || transforms::fftfreq(n, d, dtype)))
}

/// The frequencies of the ``n // 2 + 1`` values of :func:`rfft` for samples ``d`` apart.
#[pyfunction]
#[pyo3(signature = (n, d = 1.0, dtype = None, stream = None))]
pub(crate) fn rfftfreq(
    n: i32,
    d: f64,
    dtype: Option<DtypeArg>,
    stream: Option<StreamArg>,
) -> PyResult<PyArr> {
    let dtype = dtype.map_or(DType::F32, |d| d.0);
    out(on(stream, || transforms::rfftfreq(n, d, dtype)))
}

#[allow(clippy::too_many_arguments)]
fn options(
    n_fft: i32,
    hop_length: Option<i32>,
    win_length: Option<i32>,
    window: Option<ArrayArg>,
    center: bool,
    norm: &str,
    onesided: Option<bool>,
) -> PyResult<Stft> {
    let mut o = Stft::new(n_fft).center(center).norm(norm_of(norm)?);
    if let Some(hop) = hop_length {
        o = o.hop(hop);
    }
    if let Some(n) = win_length {
        o = o.win_length(n);
    }
    if let Some(w) = window {
        o = o.window(&w.0);
    }
    if let Some(half) = onesided {
        o = o.onesided(half);
    }
    Ok(o)
}

/// The short-time Fourier transform of ``x`` (``[..., samples]``): ``[..., frequencies, frames]``.
///
/// Each window of ``n_fft`` samples is ``hop_length`` (``n_fft // 4``) after the one before.
#[pyfunction]
#[pyo3(signature = (x, n_fft = 2048, hop_length = None, win_length = None, window = None, center = true, pad_mode = "reflect", norm = "backward", onesided = None, stream = None))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn stft(
    x: ArrayArg,
    n_fft: i32,
    hop_length: Option<i32>,
    win_length: Option<i32>,
    window: Option<ArrayArg>,
    center: bool,
    pad_mode: &str,
    norm: &str,
    onesided: Option<bool>,
    stream: Option<StreamArg>,
) -> PyResult<PyArr> {
    let mode = match pad_mode {
        "reflect" => ops::PadMode::Reflect,
        "constant" => ops::PadMode::Constant,
        "edge" => ops::PadMode::Edge,
        _ => {
            return Err(PyValueError::new_err(format!(
                "pad_mode must be 'reflect', 'constant' or 'edge', not {pad_mode:?}"
            )));
        }
    };
    let o = options(
        n_fft, hop_length, win_length, window, center, norm, onesided,
    )?
    .pad_mode(mode);
    out(on(stream, || transforms::stft(&x.0, &o)))
}

/// The power of each window's spectrum (``abs(stft(x)) ** 2``, float32), written in one pass.
///
/// Each window of ``n_fft`` samples is ``hop_length`` (``n_fft // 4``) after the one before.
#[pyfunction]
#[pyo3(signature = (x, n_fft = 2048, hop_length = None, win_length = None, window = None, center = true, pad_mode = "reflect", norm = "backward", onesided = None, stream = None))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn spectrogram(
    x: ArrayArg,
    n_fft: i32,
    hop_length: Option<i32>,
    win_length: Option<i32>,
    window: Option<ArrayArg>,
    center: bool,
    pad_mode: &str,
    norm: &str,
    onesided: Option<bool>,
    stream: Option<StreamArg>,
) -> PyResult<PyArr> {
    let mode = match pad_mode {
        "reflect" => ops::PadMode::Reflect,
        "constant" => ops::PadMode::Constant,
        "edge" => ops::PadMode::Edge,
        _ => {
            return Err(PyValueError::new_err(format!(
                "pad_mode must be 'reflect', 'constant' or 'edge', not {pad_mode:?}"
            )));
        }
    };
    let o = options(
        n_fft, hop_length, win_length, window, center, norm, onesided,
    )?
    .pad_mode(mode);
    out(on(stream, || transforms::spectrogram(&x.0, &o)))
}

/// The signal of a spectrum made by :func:`stft` with the same arguments, with ``length``
/// samples when given.
#[pyfunction]
#[pyo3(signature = (stft_matrix, n_fft = None, hop_length = None, win_length = None, window = None, center = true, norm = "backward", onesided = None, length = None, stream = None))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn istft(
    stft_matrix: ArrayArg,
    n_fft: Option<i32>,
    hop_length: Option<i32>,
    win_length: Option<i32>,
    window: Option<ArrayArg>,
    center: bool,
    norm: &str,
    onesided: Option<bool>,
    length: Option<i32>,
    stream: Option<StreamArg>,
) -> PyResult<PyArr> {
    let dims = stft_matrix.0.shape();
    let bins = match dims.len() {
        0 | 1 => 1,
        nd => dims[nd - 2],
    };
    let n_fft = n_fft.unwrap_or(match onesided.unwrap_or(true) {
        true => 2 * (bins - 1),
        false => bins,
    });
    let o = options(
        n_fft, hop_length, win_length, window, center, norm, onesided,
    )?;
    out(on(stream, || transforms::istft(&stft_matrix.0, &o, length)))
}
