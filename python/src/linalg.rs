//! `mlx.core.linalg`. The decompositions run on the CPU on any stream: a GPU stream reads
//! and writes the same unified memory (MLX raises for a GPU stream).

use nuvec::{Array, linalg, ops};
use pyo3::exceptions::{PyIndexError, PyValueError};
use pyo3::prelude::*;

use crate::array::{PyArr, out};
use crate::convert::ArrayArg;
use crate::device::{StreamArg, on};
use crate::dtype::DtypeArg;
use crate::ops::{AxesArg, norm_ord};

fn pair([a, b]: [Array; 2]) -> PyResult<(PyArr, PyArr)> {
    Ok((out(a)?, out(b)?))
}

fn triple([a, b, c]: [Array; 3]) -> PyResult<(PyArr, PyArr, PyArr)> {
    Ok((out(a)?, out(b)?, out(c)?))
}

/// The Cholesky factor of a symmetric positive definite matrix: lower, or upper with ``upper``.
#[pyfunction]
#[pyo3(signature = (a, upper = false, *, stream = None))]
pub(crate) fn cholesky(a: ArrayArg, upper: bool, stream: Option<StreamArg>) -> PyResult<PyArr> {
    out(on(stream, || linalg::cholesky(&a.0, upper)))
}

/// The inverse of a matrix from its Cholesky factor ``a``.
#[pyfunction]
#[pyo3(signature = (a, upper = false, *, stream = None))]
pub(crate) fn cholesky_inv(a: ArrayArg, upper: bool, stream: Option<StreamArg>) -> PyResult<PyArr> {
    out(on(stream, || linalg::cholesky_inv(&a.0, upper)))
}

/// The cross product of 3-vectors (or 2-vectors, with ``z = 0``) along ``axis``.
#[pyfunction]
#[pyo3(signature = (a, b, axis = -1, *, stream = None), text_signature = "(a, b, axis=-1, *, stream=None)")]
pub(crate) fn cross(
    a: ArrayArg,
    b: ArrayArg,
    axis: i32,
    stream: Option<StreamArg>,
) -> PyResult<PyArr> {
    out(on(stream, || linalg::cross(&a.0, &b.0, axis)))
}

/// The determinant over the last two axes.
#[pyfunction]
#[pyo3(signature = (a, *, stream = None))]
pub(crate) fn det(a: ArrayArg, stream: Option<StreamArg>) -> PyResult<PyArr> {
    out(on(stream, || linalg::det(&a.0)))
}

/// ``(sign, log|det|)`` over the last two axes.
#[pyfunction]
#[pyo3(signature = (a, *, stream = None))]
pub(crate) fn slogdet(a: ArrayArg, stream: Option<StreamArg>) -> PyResult<(PyArr, PyArr)> {
    pair(on(stream, || linalg::slogdet(&a.0)))
}

/// The diagonal of the last two axes.
#[pyfunction]
#[pyo3(signature = (a, /, *, offset = 0, stream = None))]
pub(crate) fn diagonal(a: ArrayArg, offset: i32, stream: Option<StreamArg>) -> PyResult<PyArr> {
    out(on(stream, || ops::diagonal(&a.0, offset, -2, -1)))
}

/// The sum of the diagonal of the last two axes.
#[pyfunction]
#[pyo3(signature = (a, /, *, offset = 0, dtype = None, stream = None))]
pub(crate) fn trace(
    a: ArrayArg,
    offset: i32,
    dtype: Option<DtypeArg>,
    stream: Option<StreamArg>,
) -> PyResult<PyArr> {
    out(on(stream, || {
        let a = match dtype {
            Some(d) if d.0 != a.0.dtype() => a.0.astype(d.0),
            _ => a.0,
        };
        ops::trace(&a, offset, -2, -1)
    }))
}

/// Eigenvalues and right eigenvectors of a general matrix, as complex64.
#[pyfunction]
#[pyo3(signature = (a, *, stream = None))]
pub(crate) fn eig(a: ArrayArg, stream: Option<StreamArg>) -> PyResult<(PyArr, PyArr)> {
    pair(on(stream, || linalg::eig(&a.0)))
}

/// Eigenvalues of a general matrix, as complex64.
#[pyfunction]
#[pyo3(signature = (a, *, stream = None))]
pub(crate) fn eigvals(a: ArrayArg, stream: Option<StreamArg>) -> PyResult<PyArr> {
    out(on(stream, || linalg::eigvals(&a.0)))
}

/// Ascending eigenvalues and eigenvectors of a symmetric matrix, read from its lower
/// (``"L"``) or upper (``"U"``) triangle.
#[pyfunction]
#[pyo3(signature = (a, UPLO = "L", *, stream = None))]
#[allow(non_snake_case)]
pub(crate) fn eigh(a: ArrayArg, UPLO: &str, stream: Option<StreamArg>) -> PyResult<(PyArr, PyArr)> {
    pair(on(stream, || linalg::eigh(&a.0, UPLO == "U")))
}

/// Ascending eigenvalues of a symmetric matrix.
#[pyfunction]
#[pyo3(signature = (a, UPLO = "L", *, stream = None))]
#[allow(non_snake_case)]
pub(crate) fn eigvalsh(a: ArrayArg, UPLO: &str, stream: Option<StreamArg>) -> PyResult<PyArr> {
    out(on(stream, || linalg::eigvalsh(&a.0, UPLO == "U")))
}

/// The inverse of a square matrix.
#[pyfunction]
#[pyo3(signature = (a, *, stream = None))]
pub(crate) fn inv(a: ArrayArg, stream: Option<StreamArg>) -> PyResult<PyArr> {
    out(on(stream, || linalg::inv(&a.0)))
}

/// The inverse of a triangular matrix: lower, or upper with ``upper``.
#[pyfunction]
#[pyo3(signature = (a, upper = false, *, stream = None))]
pub(crate) fn tri_inv(a: ArrayArg, upper: bool, stream: Option<StreamArg>) -> PyResult<PyArr> {
    out(on(stream, || linalg::tri_inv(&a.0, upper)))
}

/// The Moore-Penrose pseudo-inverse.
#[pyfunction]
#[pyo3(signature = (a, *, stream = None))]
pub(crate) fn pinv(a: ArrayArg, stream: Option<StreamArg>) -> PyResult<PyArr> {
    out(on(stream, || linalg::pinv(&a.0)))
}

/// ``(P, L, U)`` with ``A = L[P] U``: row indices, unit lower and upper triangular factors.
#[pyfunction]
#[pyo3(signature = (a, *, stream = None))]
pub(crate) fn lu(a: ArrayArg, stream: Option<StreamArg>) -> PyResult<(PyArr, PyArr, PyArr)> {
    triple(on(stream, || linalg::lu(&a.0)))
}

/// ``(LU, pivots)``: the packed factors and LAPACK's row swaps.
#[pyfunction]
#[pyo3(signature = (a, *, stream = None))]
pub(crate) fn lu_factor(a: ArrayArg, stream: Option<StreamArg>) -> PyResult<(PyArr, PyArr)> {
    pair(on(stream, || linalg::lu_factor(&a.0)))
}

/// The reduced QR factorization ``(Q, R)``.
#[pyfunction]
#[pyo3(signature = (a, *, stream = None))]
pub(crate) fn qr(a: ArrayArg, stream: Option<StreamArg>) -> PyResult<(PyArr, PyArr)> {
    pair(on(stream, || linalg::qr(&a.0)))
}

/// The full SVD ``(U, S, Vt)``, or only ``S`` without ``compute_uv``.
#[pyfunction]
#[pyo3(signature = (a, compute_uv = true, *, stream = None))]
pub(crate) fn svd<'py>(
    py: Python<'py>,
    a: ArrayArg,
    compute_uv: bool,
    stream: Option<StreamArg>,
) -> PyResult<Bound<'py, PyAny>> {
    if compute_uv {
        Ok(triple(on(stream, || linalg::svd(&a.0)))?
            .into_pyobject(py)?
            .into_any())
    } else {
        Ok(Bound::new(py, out(on(stream, || linalg::svd_values(&a.0)))?)?.into_any())
    }
}

/// The solution ``x`` of ``a @ x = b``.
#[pyfunction]
#[pyo3(signature = (a, b, *, stream = None))]
pub(crate) fn solve(a: ArrayArg, b: ArrayArg, stream: Option<StreamArg>) -> PyResult<PyArr> {
    out(on(stream, || linalg::solve(&a.0, &b.0)))
}

/// The solution of ``a @ x = b`` for a triangular ``a``: lower, or upper with ``upper``.
#[pyfunction]
#[pyo3(signature = (a, b, *, upper = false, stream = None))]
pub(crate) fn solve_triangular(
    a: ArrayArg,
    b: ArrayArg,
    upper: bool,
    stream: Option<StreamArg>,
) -> PyResult<PyArr> {
    out(on(stream, || linalg::solve_triangular(&a.0, &b.0, upper)))
}

/// A vector or matrix norm (``ord``: a number, ``inf``, ``-inf``, ``"fro"`` or ``"nuc"``).
#[pyfunction]
#[pyo3(signature = (a, /, ord = None, axis = None, keepdims = false, *, stream = None))]
pub(crate) fn norm(
    a: ArrayArg,
    ord: Option<&Bound<'_, PyAny>>,
    axis: Option<AxesArg>,
    keepdims: bool,
    stream: Option<StreamArg>,
) -> PyResult<PyArr> {
    let ord = norm_ord("linalg::norm", ord)?;
    out(on(stream, || {
        linalg::norm(&a.0, ord, axis.as_ref().map(|v| v.0.as_slice()), keepdims)
    }))
}

/// A matrix norm over the last two axes (``ord``: ``"fro"``, ``"nuc"``, ±1, ±2 or ±inf).
#[pyfunction]
#[pyo3(signature = (x, /, *, keepdims = false, ord = None, stream = None), text_signature = "(x, /, *, keepdims=False, ord='fro', stream=None)")]
pub(crate) fn matrix_norm(
    x: ArrayArg,
    keepdims: bool,
    ord: Option<&Bound<'_, PyAny>>,
    stream: Option<StreamArg>,
) -> PyResult<PyArr> {
    let ord = match ord {
        None => ops::Norm::Fro,
        Some(o) => norm_ord("linalg::norm", Some(o))?,
    };
    out(on(stream, || {
        linalg::norm(&x.0, ord, Some(&[-2, -1]), keepdims)
    }))
}

/// A vector norm over ``axis``, or over the flattened array.
#[pyfunction]
#[pyo3(signature = (x, /, *, axis = None, keepdims = false, ord = 2.0, stream = None), text_signature = "(x, /, *, axis=None, keepdims=False, ord=2, stream=None)")]
pub(crate) fn vector_norm(
    x: ArrayArg,
    axis: Option<AxesArg>,
    keepdims: bool,
    ord: f64,
    stream: Option<StreamArg>,
) -> PyResult<PyArr> {
    let ord = ops::Norm::P(ord);
    let nd = x.0.ndim() as i32;
    let axes: Vec<i32> = match axis {
        Some(a) => a.0.into_vec(),
        None => (0..nd).collect(),
    };
    if axes.len() == 1 {
        return out(on(stream, || {
            linalg::norm(&x.0, ord, Some(&axes), keepdims)
        }));
    }
    let mut picked = Vec::with_capacity(axes.len());
    for &a in &axes {
        let d = if a < 0 { a + nd } else { a };
        if !(0..nd).contains(&d) {
            return Err(PyIndexError::new_err(format!(
                "[linalg::norm] Invalid axis {a} for array with {nd} dimensions."
            )));
        }
        picked.push(d);
    }
    // Several axes: the norm of each block, flattened to one axis.
    let dims = x.0.shape();
    let rest: Vec<i32> = (0..nd).filter(|d| !picked.contains(d)).collect();
    let order: Vec<i32> = rest.iter().chain(&picked).copied().collect();
    let mut flat: Vec<i32> = rest.iter().map(|&d| dims[d as usize]).collect();
    flat.push(-1);
    let kept: Vec<i32> = (0..nd)
        .map(|d| {
            if picked.contains(&d) {
                1
            } else {
                dims[d as usize]
            }
        })
        .collect();
    out(on(stream, || {
        let n = linalg::norm(
            &ops::transpose(&x.0, order).reshape(flat),
            ord,
            Some(&[-1]),
            false,
        );
        if keepdims { n.reshape(kept) } else { n }
    }))
}

/// The outer product of two vectors.
#[pyfunction]
#[pyo3(signature = (a, b, /, *, stream = None))]
pub(crate) fn outer(a: ArrayArg, b: ArrayArg, stream: Option<StreamArg>) -> PyResult<PyArr> {
    if a.0.ndim() != 1 || b.0.ndim() != 1 {
        return Err(PyValueError::new_err("[outer] Inputs must be 1-D arrays."));
    }
    out(on(stream, || ops::outer(&a.0, &b.0)))
}
