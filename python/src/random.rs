//! `mlx.core.random`: explicit keys, or the global key sequence when `key` is `None`.

use nuvec::{Array, DType, ScalarOrArray, ops, random};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::array::{PyArr, out};
use crate::convert::{ArrayArg, Operand};
use crate::device::{StreamArg, on};
use crate::dtype::DtypeArg;

fn dt(dtype: Option<DtypeArg>, default: DType) -> DType {
    dtype.map_or(default, |d| d.0)
}

fn operand(x: ScalarOrArray, dtype: DType) -> Array {
    match x {
        ScalarOrArray::Scalar(s) => ops::full(Vec::<i32>::new(), s).astype(dtype),
        ScalarOrArray::Array(a) => a,
    }
}

fn real(s: &nuvec::Scalar) -> Option<f64> {
    match *s {
        nuvec::Scalar::Bool(b) => Some(f64::from(u8::from(b))),
        nuvec::Scalar::Int(v) => Some(v as f64),
        nuvec::Scalar::Float(v) => Some(v),
        _ => None,
    }
}

/// `shape`, checked to hold the bounds' broadcast shape (MLX draws exactly `shape`).
fn sample_shape(op: &str, shape: &[i32], others: &[&Array]) -> PyResult<Vec<i32>> {
    let b = broadcast(shape, others)?;
    if b != shape {
        let fmt = |s: &[i32]| s.iter().map(i32::to_string).collect::<Vec<_>>().join(",");
        return Err(PyValueError::new_err(format!(
            "[{op}] Cannot generate random values of shape ({}) from broadcasted shape ({}).",
            fmt(shape),
            fmt(&b)
        )));
    }
    Ok(b)
}

fn broadcast(shape: &[i32], others: &[&Array]) -> PyResult<Vec<i32>> {
    let mut acc: Vec<usize> = shape.iter().map(|&d| d.max(0) as usize).collect();
    for a in others {
        let s: Vec<usize> = a.shape().iter().map(|&d| d as usize).collect();
        acc = nuvec::graph::broadcast_shapes("random", &acc, &s).map_err(crate::error)?;
    }
    Ok(acc.into_iter().map(|d| d as i32).collect())
}

/// A PRNG key from a seed.
#[pyfunction]
#[pyo3(signature = (seed))]
pub(crate) fn key(seed: u64) -> PyResult<PyArr> {
    out(random::key(seed))
}

/// Seed the global PRNG.
#[pyfunction]
#[pyo3(signature = (seed))]
pub(crate) fn seed(seed: u64) {
    random::seed(seed);
}

/// Split a key into ``num`` keys.
#[pyfunction]
#[pyo3(signature = (key, num = 2, stream = None))]
pub(crate) fn split(key: ArrayArg, num: usize, stream: Option<StreamArg>) -> PyResult<PyArr> {
    out(on(stream, || random::split(&key.0, num)))
}

/// Uniform samples in ``[low, high)``.
#[pyfunction]
#[pyo3(signature = (low = None, high = None, shape = Vec::new(), dtype = Some(DtypeArg(DType::F32)), key = None, stream = None), text_signature = "(low=0, high=1, shape=[], dtype='float32', key=None, stream=None)")]
pub(crate) fn uniform(
    low: Option<Operand>,
    high: Option<Operand>,
    shape: Vec<i32>,
    dtype: Option<DtypeArg>,
    key: Option<ArrayArg>,
    stream: Option<StreamArg>,
) -> PyResult<PyArr> {
    let d = dt(dtype, DType::F32);
    let key = key.map(|k| k.0);
    let scalar = |x: &Option<Operand>, default: f64| match x {
        None => Some(default),
        Some(Operand(ScalarOrArray::Scalar(s))) => real(s),
        _ => None,
    };
    if let (Some(lo), Some(hi)) = (scalar(&low, 0.0), scalar(&high, 1.0)) {
        return out(on(stream, || {
            random::uniform(lo, hi, shape, d, key.as_ref())
        }));
    }
    let lo = operand(low.map_or(ScalarOrArray::from(0.0f32), |x| x.0), d);
    let hi = operand(high.map_or(ScalarOrArray::from(1.0f32), |x| x.0), d);
    let shape = sample_shape("uniform", &shape, &[&lo, &hi])?;
    out(on(stream, || {
        let u = random::uniform(0.0, 1.0, shape, d, key.as_ref());
        ops::add(&lo, ops::multiply(&u, ops::subtract(&hi, &lo))).astype(d)
    }))
}

/// Normal samples with mean ``loc`` and standard deviation ``scale``.
#[pyfunction]
#[pyo3(signature = (shape = Vec::new(), dtype = Some(DtypeArg(DType::F32)), loc = None, scale = None, key = None, stream = None), text_signature = "(shape=[], dtype='float32', loc=None, scale=None, key=None, stream=None)")]
pub(crate) fn normal(
    shape: Vec<i32>,
    dtype: Option<DtypeArg>,
    loc: Option<Operand>,
    scale: Option<Operand>,
    key: Option<ArrayArg>,
    stream: Option<StreamArg>,
) -> PyResult<PyArr> {
    let d = dt(dtype, DType::F32);
    let key = key.map(|k| k.0);
    let scalar = |x: &Option<Operand>, default: f64| match x {
        None => Some(default),
        Some(Operand(ScalarOrArray::Scalar(s))) => real(s),
        _ => None,
    };
    if let (Some(m), Some(s)) = (scalar(&loc, 0.0), scalar(&scale, 1.0)) {
        return out(on(stream, || random::normal(shape, d, m, s, key.as_ref())));
    }
    let m = operand(loc.map_or(ScalarOrArray::from(0.0f32), |x| x.0), d);
    let s = operand(scale.map_or(ScalarOrArray::from(1.0f32), |x| x.0), d);
    let shape = sample_shape("normal", &shape, &[&m, &s])?;
    out(on(stream, || {
        let z = random::normal(shape, d, 0.0, 1.0, key.as_ref());
        ops::add(&m, ops::multiply(&z, &s)).astype(d)
    }))
}

/// Normal samples truncated to ``[lower, upper]``.
#[pyfunction]
#[pyo3(signature = (lower, upper, shape = None, dtype = Some(DtypeArg(DType::F32)), key = None, stream = None), text_signature = "(lower, upper, shape=None, dtype='float32', key=None, stream=None)")]
pub(crate) fn truncated_normal(
    lower: Operand,
    upper: Operand,
    shape: Option<Vec<i32>>,
    dtype: Option<DtypeArg>,
    key: Option<ArrayArg>,
    stream: Option<StreamArg>,
) -> PyResult<PyArr> {
    let d = dt(dtype, DType::F32);
    let lo = operand(lower.0, d).astype(d);
    let hi = operand(upper.0, d).astype(d);
    let shape = match shape {
        Some(s) => s,
        None => broadcast(&[], &[&lo, &hi])?,
    };
    let key = key.map(|k| k.0);
    out(on(stream, || {
        // Inverse CDF: x = sqrt(2) erfinv(u) with u uniform in [erf(lo/√2), erf(hi/√2)).
        let r2 = std::f64::consts::SQRT_2;
        let a = ops::erf(&ops::divide(&lo, r2));
        let b = ops::erf(&ops::divide(&hi, r2));
        let eps = ops::full(Vec::<i32>::new(), f64::from(f32::EPSILON)).astype(d);
        let u = uniform(
            Some(Operand(ScalarOrArray::Array(ops::add(&a, &eps)))),
            Some(Operand(ScalarOrArray::Array(ops::subtract(&b, &eps)))),
            shape,
            Some(DtypeArg(d)),
            key.map(ArrayArg),
            None,
        )
        .map(|u| u.array());
        match u {
            Ok(u) => ops::clip(&ops::multiply(ops::erfinv(&u), r2), &lo, &hi),
            Err(_) => Array::failure(
                "truncated_normal",
                nuvec::OpErrorKind::InvalidArgument("cannot broadcast the bounds".into()),
            ),
        }
    }))
}

/// Laplace samples with location ``loc`` and scale ``scale``.
#[pyfunction]
#[pyo3(signature = (shape = Vec::new(), dtype = Some(DtypeArg(DType::F32)), loc = 0.0, scale = 1.0, key = None, stream = None), text_signature = "(shape=[], dtype='float32', loc=0.0, scale=1.0, key=None, stream=None)")]
pub(crate) fn laplace(
    shape: Vec<i32>,
    dtype: Option<DtypeArg>,
    loc: f64,
    scale: f64,
    key: Option<ArrayArg>,
    stream: Option<StreamArg>,
) -> PyResult<PyArr> {
    let d = dt(dtype, DType::F32);
    let key = key.map(|k| k.0);
    out(on(stream, || {
        let u = random::uniform(-1.0, 1.0, shape, d, key.as_ref());
        let x = ops::multiply(ops::sign(&u), ops::log1p(&ops::negative(&ops::abs(&u))));
        ops::add(ops::multiply(x, scale), loc).astype(d)
    }))
}

/// Gumbel samples.
#[pyfunction]
#[pyo3(signature = (shape = Vec::new(), dtype = Some(DtypeArg(DType::F32)), key = None, stream = None), text_signature = "(shape=[], dtype='float32', key=None, stream=None)")]
pub(crate) fn gumbel(
    shape: Vec<i32>,
    dtype: Option<DtypeArg>,
    key: Option<ArrayArg>,
    stream: Option<StreamArg>,
) -> PyResult<PyArr> {
    let d = dt(dtype, DType::F32);
    let key = key.map(|k| k.0);
    out(on(stream, || random::gumbel(shape, d, key.as_ref())))
}

/// Random integers in ``[low, high)``.
#[pyfunction]
#[pyo3(signature = (low, high, shape = Vec::new(), dtype = Some(DtypeArg(DType::I32)), key = None, stream = None), text_signature = "(low, high, shape=[], dtype='int32', key=None, stream=None)")]
pub(crate) fn randint(
    low: Operand,
    high: Operand,
    shape: Vec<i32>,
    dtype: Option<DtypeArg>,
    key: Option<ArrayArg>,
    stream: Option<StreamArg>,
) -> PyResult<PyArr> {
    let d = dt(dtype, DType::I32);
    let key = key.map(|k| k.0);
    let int = |x: &ScalarOrArray| match x {
        ScalarOrArray::Scalar(nuvec::Scalar::Int(v)) => i64::try_from(*v).ok(),
        _ => None,
    };
    if let (Some(lo), Some(hi)) = (int(&low.0), int(&high.0)) {
        return out(on(stream, || {
            random::randint(lo, hi, shape, d, key.as_ref())
        }));
    }
    let lo = operand(low.0, DType::F32).astype(DType::F32);
    let hi = operand(high.0, DType::F32).astype(DType::F32);
    let shape = sample_shape("uniform", &shape, &[&lo, &hi])?;
    out(on(stream, || {
        let u = random::uniform(0.0, 1.0, shape, DType::F32, key.as_ref());
        let x = ops::floor(&ops::add(&lo, ops::multiply(&u, ops::subtract(&hi, &lo))));
        ops::minimum(x, ops::subtract(&hi, 1.0)).astype(d)
    }))
}

/// Boolean samples that are true with probability ``p``.
#[pyfunction]
#[pyo3(signature = (p = None, shape = None, key = None, stream = None), text_signature = "(p=0.5, shape=None, key=None, stream=None)")]
pub(crate) fn bernoulli(
    p: Option<Operand>,
    shape: Option<Vec<i32>>,
    key: Option<ArrayArg>,
    stream: Option<StreamArg>,
) -> PyResult<PyArr> {
    let key = key.map(|k| k.0);
    match p.map(|p| p.0) {
        None => out(on(stream, || {
            random::bernoulli(0.5, shape.unwrap_or_default(), key.as_ref())
        })),
        Some(ScalarOrArray::Scalar(s)) => {
            let p = real(&s).ok_or_else(|| PyValueError::new_err("[bernoulli] p must be real."))?;
            out(on(stream, || {
                random::bernoulli(p, shape.unwrap_or_default(), key.as_ref())
            }))
        }
        Some(ScalarOrArray::Array(p)) => {
            let shape = match shape {
                Some(s) => s,
                None => p.shape().to_vec(),
            };
            out(on(stream, || {
                let u = random::uniform(0.0, 1.0, shape, DType::F32, key.as_ref());
                ops::less(&u, &p)
            }))
        }
    }
}

/// Samples from the categorical distribution given by ``logits``.
#[pyfunction]
#[pyo3(signature = (logits, axis = -1, shape = None, num_samples = None, key = None, stream = None), text_signature = "(logits, axis=-1, shape=None, num_samples=None, key=None, stream=None)")]
pub(crate) fn categorical(
    logits: ArrayArg,
    axis: i32,
    shape: Option<Vec<i32>>,
    num_samples: Option<i32>,
    key: Option<ArrayArg>,
    stream: Option<StreamArg>,
) -> PyResult<PyArr> {
    if shape.is_some() && num_samples.is_some() {
        return Err(PyValueError::new_err(
            "[categorical] At most one of shape or num_samples can be specified.",
        ));
    }
    let mut logits = logits.0;
    let n = logits.ndim() as i32;
    let ax = if axis < 0 { axis + n } else { axis };
    if ax < 0 || ax >= n {
        return Err(crate::array::axis_error(axis.into(), n as usize));
    }
    let key = key.map(|k| k.0);
    let mut reduced: Vec<i32> = logits.shape().to_vec();
    let classes = reduced.remove(ax as usize);
    // MLX's sampling: the argmax of Gumbel noise plus the logits, the noise drawn with the
    // classes inserted into the sample shape, so the bits match MLX's for the same key.
    let out_shape = match (shape, num_samples) {
        (Some(s), _) => s,
        (None, Some(k)) => {
            let mut l = logits.shape().to_vec();
            l.insert(ax as usize + 1, 1);
            logits = ops::reshape(&logits, l);
            reduced.push(k);
            reduced
        }
        (None, None) => reduced,
    };
    let offset = ax as usize + out_shape.len() + 1 - logits.ndim();
    let mut gumbel_shape = out_shape;
    gumbel_shape.insert(offset, classes);
    out(on(stream, || {
        let g = random::gumbel(gumbel_shape, DType::F32, key.as_ref());
        ops::argmax(&ops::add(&g, &logits), offset as i32)
    }))
}

/// A random permutation of ``arange(x)``, or of ``x`` along ``axis``.
#[pyfunction]
#[pyo3(signature = (x, axis = 0, key = None, stream = None))]
pub(crate) fn permutation(
    x: &Bound<'_, PyAny>,
    axis: i32,
    key: Option<ArrayArg>,
    stream: Option<StreamArg>,
) -> PyResult<PyArr> {
    let key = key.map(|k| k.0);
    if let Ok(n) = x.extract::<i32>() {
        return out(on(stream, || {
            let u = random::bits(vec![n], 4, key.as_ref());
            ops::argsort(&u, 0)
        }));
    }
    let a = crate::convert::to_array(x, None)?;
    let n = a.ndim() as i32;
    let ax = if axis < 0 { axis + n } else { axis };
    if ax < 0 || ax >= n {
        return Err(crate::array::axis_error(axis.into(), n as usize));
    }
    let len = a.shape()[ax as usize];
    out(on(stream, || {
        let u = random::bits(vec![len], 4, key.as_ref());
        ops::take(&a, &ops::argsort(&u, 0), ax)
    }))
}

/// Multivariate normal samples with ``mean`` and covariance ``cov``.
#[pyfunction]
#[pyo3(signature = (mean, cov, shape = Vec::new(), dtype = Some(DtypeArg(DType::F32)), key = None, stream = None), text_signature = "(mean, cov, shape=[], dtype='float32', key=None, stream=None)")]
pub(crate) fn multivariate_normal(
    mean: ArrayArg,
    cov: ArrayArg,
    shape: Vec<i32>,
    dtype: Option<DtypeArg>,
    key: Option<ArrayArg>,
    stream: Option<StreamArg>,
) -> PyResult<PyArr> {
    let d = dt(dtype, DType::F32);
    let (mean, cov) = (mean.0, cov.0);
    let n = *mean.shape().last().ok_or_else(|| {
        PyValueError::new_err("[multivariate_normal] mean must have at least one dimension.")
    })?;
    let key = key.map(|k| k.0);
    let mut zshape = shape;
    zshape.push(n);
    out(on(stream, || {
        // x = mean + z Lᵀ with the Cholesky factor of the covariance.
        let l = nuvec::with_stream(nuvec::Stream::default_for(nuvec::Device::cpu()), || {
            nuvec::linalg::cholesky(&cov.astype(DType::F32), false)
        });
        let z = random::normal(zshape, DType::F32, 0.0, 1.0, key.as_ref());
        ops::add(&mean, ops::matmul(&z, &ops::matrix_transpose(&l))).astype(d)
    }))
}
