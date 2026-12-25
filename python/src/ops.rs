//! `mlx.core` functions with MLX's names, signatures and docstrings.
//!
//! Regular families (element-wise unary and binary, reductions, scans) come from the
//! `macro_rules!` below; irregular functions are written out.

use nuvec::{Array, DType, Scalar, ScalarOrArray, ops};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
// The macro recurses by its bare name.
use pyo3::type_hint_union;
use pyo3::types::{PyDict, PyList, PyTuple};

use crate::array::{PyArr, out};
use crate::convert::{ArrayArg, Arrays, Operand, to_array};
use crate::device::{StreamArg, on};
use crate::dtype::DtypeArg;
use smallvec::{SmallVec, smallvec};

use crate::error;

/// A shape or axes, inline up to six.
pub(crate) type IntList = SmallVec<[i32; 6]>;

/// An int or a sequence of ints, without building an exception on the common paths.
pub(crate) fn ints(obj: &Bound<'_, PyAny>) -> PyResult<IntList> {
    if obj.is_instance_of::<pyo3::types::PyInt>() {
        return Ok(smallvec![obj.extract()?]);
    }
    if let Ok(t) = obj.cast::<PyTuple>() {
        return t.iter().map(|x| x.extract::<i32>()).collect();
    }
    if let Ok(l) = obj.cast::<PyList>() {
        return l.iter().map(|x| x.extract::<i32>()).collect();
    }
    if let Ok(i) = obj.extract::<i32>() {
        return Ok(smallvec![i]);
    }
    obj.extract::<Vec<i32>>().map(IntList::from_vec)
}

/// `None`, an axis, or a sequence of axes.
pub(crate) struct AxesArg(pub IntList);

impl AxesArg {
    pub(crate) fn last_two() -> Self {
        Self([-2, -1].into_iter().collect())
    }
}

impl<'a, 'py> FromPyObject<'a, 'py> for AxesArg {
    type Error = PyErr;
    const INPUT_TYPE: pyo3::inspect::PyStaticExpr = type_hint_union!(
        pyo3::type_hint_identifier!("builtins", "int"),
        pyo3::type_hint_subscript!(
            pyo3::type_hint_identifier!("collections.abc", "Sequence"),
            pyo3::type_hint_identifier!("builtins", "int")
        )
    );

    fn extract(obj: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        ints(&obj).map(Self)
    }
}

/// An int or a sequence of ints.
pub(crate) struct Ints(pub IntList);

impl<'a, 'py> FromPyObject<'a, 'py> for Ints {
    type Error = PyErr;
    const INPUT_TYPE: pyo3::inspect::PyStaticExpr = AxesArg::INPUT_TYPE;

    fn extract(obj: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        AxesArg::extract(obj).map(|a| Self(a.0))
    }
}

/// Runs `$e` with `$ax` bound to `..` (every axis) or the listed axes.
macro_rules! axes {
    ($a:expr, $ax:ident => $e:expr) => {
        match $a {
            None => {
                let $ax = ..;
                $e
            }
            Some($crate::ops::AxesArg(v)) => {
                let $ax = &v[..];
                $e
            }
        }
    };
}
pub(crate) use axes;

/// Runs `$e` with `$ax` bound to `..` (the flattened array) or one axis.
macro_rules! axis {
    ($a:expr, $ax:ident => $e:expr) => {
        match $a {
            None => {
                let $ax = ..;
                $e
            }
            Some(i) => {
                let $ax: i32 = i;
                $e
            }
        }
    };
}
pub(crate) use axis;

fn list<'py>(py: Python<'py>, xs: Vec<Array>) -> PyResult<Bound<'py, PyList>> {
    let items = xs.into_iter().map(out).collect::<PyResult<Vec<_>>>()?;
    PyList::new(py, items)
}

fn tuple<'py>(py: Python<'py>, xs: Vec<Array>) -> PyResult<Bound<'py, PyTuple>> {
    let items = xs.into_iter().map(out).collect::<PyResult<Vec<_>>>()?;
    PyTuple::new(py, items)
}

fn astype_opt(a: Array, dtype: Option<DtypeArg>) -> Array {
    match dtype {
        Some(d) if d.0 != a.dtype() => a.astype(d.0),
        _ => a,
    }
}

// ── Element-wise ────────────────────────────────────────────────────────────

macro_rules! unary {
    ($($name:ident $(= $py:literal)? => $op:path, $doc:literal;)*) => {$(
        #[doc = $doc]
        #[pyfunction]
        #[pyo3(signature = (a, /, *, stream = None) $(, name = $py)?)]
        pub(crate) fn $name(a: ArrayArg, stream: Option<StreamArg>) -> PyResult<PyArr> {
            out(on(stream, || $op(&a.0)))
        }
    )*};
}

macro_rules! unary_kw {
    ($($name:ident => $op:path, $doc:literal;)*) => {$(
        #[doc = $doc]
        #[pyfunction]
        #[pyo3(signature = (a, *, stream = None))]
        pub(crate) fn $name(a: ArrayArg, stream: Option<StreamArg>) -> PyResult<PyArr> {
            out(on(stream, || $op(&a.0)))
        }
    )*};
}

unary! {
    abs => ops::abs, "Element-wise absolute value.";
    arccos => ops::arccos, "Element-wise inverse cosine.";
    acos => ops::arccos, "Element-wise inverse cosine.";
    arccosh => ops::arccosh, "Element-wise inverse hyperbolic cosine.";
    acosh => ops::arccosh, "Element-wise inverse hyperbolic cosine.";
    arcsin => ops::arcsin, "Element-wise inverse sine.";
    asin => ops::arcsin, "Element-wise inverse sine.";
    arcsinh => ops::arcsinh, "Element-wise inverse hyperbolic sine.";
    asinh => ops::arcsinh, "Element-wise inverse hyperbolic sine.";
    arctan => ops::arctan, "Element-wise inverse tangent.";
    atan => ops::arctan, "Element-wise inverse tangent.";
    arctanh => ops::arctanh, "Element-wise inverse hyperbolic tangent.";
    atanh => ops::arctanh, "Element-wise inverse hyperbolic tangent.";
    ceil => ops::ceil, "Element-wise ceil.";
    cos => ops::cos, "Element-wise cosine.";
    cosh => ops::cosh, "Element-wise hyperbolic cosine.";
    degrees => ops::degrees, "Convert angles from radians to degrees.";
    erf => ops::erf, "Element-wise error function.";
    erfinv => ops::erfinv, "Element-wise inverse of the error function.";
    exp => ops::exp, "Element-wise exponential.";
    expm1 => ops::expm1, "Element-wise ``exp(x) - 1``, accurate for small ``x``.";
    floor => ops::floor, "Element-wise floor.";
    imag => ops::imag, "The imaginary part of a complex array.";
    log => ops::log, "Element-wise natural logarithm.";
    log10 => ops::log10, "Element-wise base-10 logarithm.";
    log1p => ops::log1p, "Element-wise ``log(1 + x)``, accurate for small ``x``.";
    log2 => ops::log2, "Element-wise base-2 logarithm.";
    logical_not => ops::logical_not, "Element-wise logical not.";
    negative => ops::negative, "Element-wise negation.";
    positive => ops::positive, "Element-wise identity.";
    radians => ops::radians, "Convert angles from degrees to radians.";
    real => ops::real, "The real part of a complex array.";
    reciprocal => ops::reciprocal, "Element-wise reciprocal.";
    rsqrt => ops::rsqrt, "Element-wise reciprocal square root.";
    sigmoid => ops::sigmoid, "Element-wise logistic sigmoid.";
    sign => ops::sign, "Element-wise sign.";
    signbit => signbit_op, "Whether the sign bit is set, element-wise.";
    sin => ops::sin, "Element-wise sine.";
    sinh => ops::sinh, "Element-wise hyperbolic sine.";
    sqrt => ops::sqrt, "Element-wise square root.";
    square => ops::square, "Element-wise square.";
    stop_gradient => ops::stop_gradient, "Stop gradients from flowing through the array.";
    tan => ops::tan, "Element-wise tangent.";
    tanh => ops::tanh, "Element-wise hyperbolic tangent.";
    trunc => ops::trunc, "Element-wise truncation toward zero.";
    matrix_transpose => ops::matrix_transpose, "Transpose the last two axes.";
}

unary_kw! {
    bitwise_invert => ops::bitwise_invert, "Element-wise bitwise inverse.";
    conj => ops::conj, "The complex conjugate.";
    conjugate => ops::conjugate, "The complex conjugate.";
    isfinite => ops::isfinite, "Whether each element is finite.";
    isinf => ops::isinf, "Whether each element is infinite.";
    isnan => ops::isnan, "Whether each element is NaN.";
    isneginf => ops::isneginf, "Whether each element is negative infinity.";
    isposinf => ops::isposinf, "Whether each element is positive infinity.";
}

fn signbit_op(a: &Array) -> Array {
    match a.dtype().category() {
        nuvec::Category::Float => {
            // Negative values, and negative zero (whose reciprocal is negative infinity).
            let neg = ops::less(a, 0.0);
            let negzero = ops::logical_and(ops::equal(a, 0.0), ops::less(ops::divide(1.0, a), 0.0));
            ops::logical_or(neg, negzero)
        }
        nuvec::Category::Signed => ops::less(a, 0),
        _ => ops::not_equal(a, a).astype(DType::Bool).astype(DType::Bool),
    }
}

/// Real scalars next to floating-point arrays become cached constants of the array's dtype.
#[inline]
fn pair(a: ScalarOrArray, b: ScalarOrArray) -> (ScalarOrArray, ScalarOrArray) {
    match (&a, &b) {
        (ScalarOrArray::Array(x), ScalarOrArray::Scalar(_)) => {
            let b = crate::convert::weak(x, b);
            (a, b)
        }
        (ScalarOrArray::Scalar(_), ScalarOrArray::Array(y)) => (crate::convert::weak(y, a), b),
        _ => (a, b),
    }
}

macro_rules! binary {
    ($($name:ident $(= $py:literal)? => $op:path, $doc:literal;)*) => {$(
        #[doc = $doc]
        #[pyfunction]
        #[pyo3(signature = (a, b, *, stream = None) $(, name = $py)?)]
        pub(crate) fn $name(a: Operand, b: Operand, stream: Option<StreamArg>) -> PyResult<PyArr> {
            let (a, b) = pair(a.0, b.0);
            out(on(stream, || $op(a, b)))
        }
    )*};
}

macro_rules! binary_pos {
    ($($name:ident $(= $py:literal)? => $op:path, $doc:literal;)*) => {$(
        #[doc = $doc]
        #[pyfunction]
        #[pyo3(signature = (a, b, /, *, stream = None) $(, name = $py)?)]
        pub(crate) fn $name(a: Operand, b: Operand, stream: Option<StreamArg>) -> PyResult<PyArr> {
            let (a, b) = pair(a.0, b.0);
            out(on(stream, || $op(a, b)))
        }
    )*};
}

binary! {
    add => ops::add, "Element-wise addition with broadcasting.";
    subtract => ops::subtract, "Element-wise subtraction with broadcasting.";
    multiply => ops::multiply, "Element-wise multiplication with broadcasting.";
    divide => ops::divide, "Element-wise division with broadcasting.";
    floor_divide => ops::floor_divide, "Element-wise integer division, rounding down.";
    remainder => ops::remainder, "Element-wise remainder of division, with the sign of the divisor.";
    equal => ops::equal, "Element-wise equality.";
    not_equal => ops::not_equal, "Element-wise inequality.";
    less => ops::less, "Element-wise ``a < b``.";
    less_equal => ops::less_equal, "Element-wise ``a <= b``.";
    greater => ops::greater, "Element-wise ``a > b``.";
    greater_equal => ops::greater_equal, "Element-wise ``a >= b``.";
    bitwise_and => ops::bitwise_and, "Element-wise bitwise and.";
    bitwise_or => ops::bitwise_or, "Element-wise bitwise or.";
    bitwise_xor => ops::bitwise_xor, "Element-wise bitwise xor.";
    left_shift => ops::left_shift, "Element-wise left shift.";
    right_shift => ops::right_shift, "Element-wise right shift.";
    bitwise_left_shift => ops::left_shift, "Element-wise left shift.";
    bitwise_right_shift => ops::right_shift, "Element-wise right shift.";
}

binary_pos! {
    arctan2 => ops::arctan2, "Element-wise inverse tangent of ``a / b``, with the quadrant.";
    atan2 => ops::arctan2, "Element-wise inverse tangent of ``a / b``, with the quadrant.";
    logaddexp => ops::logaddexp, "Element-wise ``log(exp(a) + exp(b))``, computed stably.";
    logical_and => ops::logical_and, "Element-wise logical and.";
    logical_or => ops::logical_or, "Element-wise logical or.";
    logical_xor => ops::logical_xor, "Element-wise logical xor.";
    maximum => ops::maximum, "Element-wise maximum, propagating NaNs.";
    minimum => ops::minimum, "Element-wise minimum, propagating NaNs.";
    power => ops::power, "Element-wise ``a ** b``.";
    pow => ops::power, "Element-wise ``a ** b``.";
}

/// Element-wise quotient and remainder: ``(a // b, a % b)``.
#[pyfunction]
#[pyo3(signature = (a, b, *, stream = None))]
pub(crate) fn divmod<'py>(
    py: Python<'py>,
    a: Operand,
    b: Operand,
    stream: Option<StreamArg>,
) -> PyResult<Bound<'py, PyTuple>> {
    let [q, r] = on(stream, || ops::divmod(a.0, b.0));
    tuple(py, vec![q, r])
}

/// Round to ``decimals`` decimal places, ties to even.
#[pyfunction]
#[pyo3(signature = (a, /, decimals = 0, *, stream = None))]
pub(crate) fn round(a: ArrayArg, decimals: i32, stream: Option<StreamArg>) -> PyResult<PyArr> {
    out(on(stream, || ops::round(&a.0, decimals)))
}

/// Clip values to ``[a_min, a_max]``; either bound may be ``None``.
#[pyfunction]
#[pyo3(signature = (a, /, a_min, a_max, *, stream = None))]
pub(crate) fn clip(
    a: ArrayArg,
    a_min: Option<Operand>,
    a_max: Option<Operand>,
    stream: Option<StreamArg>,
) -> PyResult<PyArr> {
    if a_min.is_none() && a_max.is_none() {
        return Err(PyValueError::new_err(
            "At most one of a_min and a_max may be None",
        ));
    }
    out(on(stream, || {
        let x = match a_min {
            Some(lo) => ops::maximum(&a.0, lo.0),
            None => a.0.clone(),
        };
        match a_max {
            Some(hi) => ops::minimum(&x, hi.0),
            None => x,
        }
    }))
}

/// Replace NaN and infinities with finite numbers.
#[pyfunction]
#[pyo3(signature = (a, nan = 0.0, posinf = None, neginf = None, *, stream = None))]
pub(crate) fn nan_to_num(
    a: ArrayArg,
    nan: f64,
    posinf: Option<f64>,
    neginf: Option<f64>,
    stream: Option<StreamArg>,
) -> PyResult<PyArr> {
    let mut opts = ops::NanToNum::new().nan(nan);
    opts.posinf = posinf;
    opts.neginf = neginf;
    out(on(stream, || ops::nan_to_num(&a.0, opts)))
}

fn close_options(rtol: f64, atol: f64, equal_nan: bool) -> ops::CloseOptions {
    ops::CloseOptions::new()
        .rtol(rtol)
        .atol(atol)
        .equal_nan(equal_nan)
}

/// Element-wise ``|a - b| <= atol + rtol * |b|``.
#[pyfunction]
#[pyo3(signature = (a, b, /, rtol = 1e-05, atol = 1e-08, *, equal_nan = false, stream = None))]
pub(crate) fn isclose(
    a: ArrayArg,
    b: ArrayArg,
    rtol: f64,
    atol: f64,
    equal_nan: bool,
    stream: Option<StreamArg>,
) -> PyResult<PyArr> {
    out(on(stream, || {
        ops::isclose(&a.0, &b.0, close_options(rtol, atol, equal_nan))
    }))
}

/// Whether every element pair is close, as a boolean scalar array.
#[pyfunction]
#[pyo3(signature = (a, b, /, rtol = 1e-05, atol = 1e-08, *, equal_nan = false, stream = None))]
pub(crate) fn allclose(
    a: ArrayArg,
    b: ArrayArg,
    rtol: f64,
    atol: f64,
    equal_nan: bool,
    stream: Option<StreamArg>,
) -> PyResult<PyArr> {
    out(on(stream, || {
        ops::allclose(&a.0, &b.0, close_options(rtol, atol, equal_nan))
    }))
}

/// Whether two arrays have the same shape and elements.
#[pyfunction]
#[pyo3(signature = (a, b, *, equal_nan = false, stream = None))]
pub(crate) fn array_equal(
    a: ArrayArg,
    b: ArrayArg,
    equal_nan: bool,
    stream: Option<StreamArg>,
) -> PyResult<PyArr> {
    out(on(stream, || ops::array_equal(&a.0, &b.0, equal_nan)))
}

/// Select from ``x`` where ``condition`` holds, else from ``y``.
#[pyfunction]
#[pyo3(name = "where", signature = (condition, x, y, /, *, stream = None))]
pub(crate) fn where_(
    condition: Operand,
    x: Operand,
    y: Operand,
    stream: Option<StreamArg>,
) -> PyResult<PyArr> {
    out(on(stream, || ops::where_(condition.0, x.0, y.0)))
}

// ── Reductions and scans ────────────────────────────────────────────────────

macro_rules! reductions {
    ($($name:ident => $op:path, $keep:path, $doc:literal;)*) => {$(
        #[doc = $doc]
        #[pyfunction]
        #[pyo3(signature = (a, /, axis = None, keepdims = false, *, stream = None))]
        pub(crate) fn $name(a: ArrayArg, axis: Option<AxesArg>, keepdims: bool, stream: Option<StreamArg>) -> PyResult<PyArr> {
            let a = a.0;
            out(on(stream, || axes!(axis, ax => if keepdims { $keep(&a, ax) } else { $op(&a, ax) })))
        }
    )*};
}

reductions! {
    sum => ops::sum, ops::sum_keepdims, "Sum over the given axes (all by default).";
    prod => ops::prod, ops::prod_keepdims, "Product over the given axes (all by default).";
    max => ops::max, ops::max_keepdims, "Maximum over the given axes (all by default).";
    min => ops::min, ops::min_keepdims, "Minimum over the given axes (all by default).";
    mean => ops::mean, ops::mean_keepdims, "Mean over the given axes (all by default).";
    all => ops::all, ops::all_keepdims, "Whether every element is true over the given axes.";
    any => ops::any, ops::any_keepdims, "Whether any element is true over the given axes.";
    logsumexp => ops::logsumexp, ops::logsumexp_keepdims, "``log(sum(exp(a)))`` over the given axes, computed stably.";
}

/// The median over the given axes (all by default).
#[pyfunction]
#[pyo3(signature = (a, /, axis = None, keepdims = false, *, stream = None))]
pub(crate) fn median(
    a: ArrayArg,
    axis: Option<AxesArg>,
    keepdims: bool,
    stream: Option<StreamArg>,
) -> PyResult<PyArr> {
    out(on(stream, || {
        ops::median(&a.0, axis.as_ref().map(|v| v.0.as_slice()), keepdims)
    }))
}

/// The minimum and maximum over the given axes.
#[pyfunction]
#[pyo3(signature = (a, /, axis = None, keepdims = false, *, stream = None))]
pub(crate) fn minmax<'py>(
    py: Python<'py>,
    a: ArrayArg,
    axis: Option<AxesArg>,
    keepdims: bool,
    stream: Option<StreamArg>,
) -> PyResult<Bound<'py, PyTuple>> {
    let a = a.0;
    let [lo, hi] = on(stream, || axes!(axis, ax => ops::minmax(&a, ax, keepdims)));
    tuple(py, vec![lo, hi])
}

/// The number of non-zero elements over the given axes.
#[pyfunction]
#[pyo3(signature = (a, /, axis = None, *, keepdims = false, stream = None))]
pub(crate) fn count_nonzero(
    a: ArrayArg,
    axis: Option<AxesArg>,
    keepdims: bool,
    stream: Option<StreamArg>,
) -> PyResult<PyArr> {
    let a = a.0;
    out(on(
        stream,
        || axes!(axis, ax => ops::count_nonzero(&a, ax, keepdims)),
    ))
}

pub(crate) fn var(
    a: &Array,
    axis: Option<AxesArg>,
    keepdims: bool,
    ddof: i32,
    correction: Option<i32>,
    stream: Option<StreamArg>,
    std: bool,
) -> PyResult<PyArr> {
    let opts = nuvec::VarOptions {
        ddof: correction.unwrap_or(ddof),
        keepdims,
    };
    out(on(
        stream,
        || axes!(axis, ax => if std { ops::std_with(a, ax, opts) } else { ops::var_with(a, ax, opts) }),
    ))
}

/// The variance over the given axes, with divisor ``N - ddof``.
#[pyfunction]
#[pyo3(name = "var", signature = (a, /, axis = None, keepdims = false, ddof = 0, *, correction = None, stream = None))]
pub(crate) fn var_(
    a: ArrayArg,
    axis: Option<AxesArg>,
    keepdims: bool,
    ddof: i32,
    correction: Option<i32>,
    stream: Option<StreamArg>,
) -> PyResult<PyArr> {
    var(&a.0, axis, keepdims, ddof, correction, stream, false)
}

/// The standard deviation over the given axes, with divisor ``N - ddof``.
#[pyfunction]
#[pyo3(name = "std", signature = (a, /, axis = None, keepdims = false, ddof = 0, *, correction = None, stream = None))]
pub(crate) fn std_(
    a: ArrayArg,
    axis: Option<AxesArg>,
    keepdims: bool,
    ddof: i32,
    correction: Option<i32>,
    stream: Option<StreamArg>,
) -> PyResult<PyArr> {
    var(&a.0, axis, keepdims, ddof, correction, stream, true)
}

macro_rules! arg_reduce {
    ($($name:ident => $op:path, $keep:path, $doc:literal;)*) => {$(
        #[doc = $doc]
        #[pyfunction]
        #[pyo3(signature = (a, /, axis = None, keepdims = false, *, stream = None))]
        pub(crate) fn $name(a: ArrayArg, axis: Option<i32>, keepdims: bool, stream: Option<StreamArg>) -> PyResult<PyArr> {
            let a = a.0;
            out(on(stream, || axis!(axis, ax => if keepdims { $keep(&a, ax) } else { $op(&a, ax) })))
        }
    )*};
}

arg_reduce! {
    argmax => ops::argmax, ops::argmax_keepdims, "Indices of the maximum values along an axis (flattened by default).";
    argmin => ops::argmin, ops::argmin_keepdims, "Indices of the minimum values along an axis (flattened by default).";
}

/// Softmax over the given axes (all by default).
#[pyfunction]
#[pyo3(signature = (a, /, axis = None, *, precise = false, stream = None))]
pub(crate) fn softmax(
    a: ArrayArg,
    axis: Option<AxesArg>,
    precise: bool,
    stream: Option<StreamArg>,
) -> PyResult<PyArr> {
    let a = a.0;
    out(on(
        stream,
        || axes!(axis, ax => if precise { ops::softmax_precise(&a, ax) } else { ops::softmax(&a, ax) }),
    ))
}

macro_rules! scans {
    ($($name:ident => $op:path, $doc:literal;)*) => {$(
        #[doc = $doc]
        #[pyfunction]
        #[pyo3(signature = (a, /, axis = None, *, reverse = false, inclusive = true, stream = None))]
        pub(crate) fn $name(a: ArrayArg, axis: Option<i32>, reverse: bool, inclusive: bool, stream: Option<StreamArg>) -> PyResult<PyArr> {
            let a = a.0;
            let opts = nuvec::ScanOptions { reverse, exclusive: !inclusive };
            out(on(stream, || axis!(axis, ax => $op(&a, ax, opts))))
        }
    )*};
}

macro_rules! typed_scans {
    ($($name:ident => $op:path, $doc:literal;)*) => {$(
        #[doc = $doc]
        #[pyfunction]
        #[pyo3(signature = (a, /, axis = None, *, reverse = false, inclusive = true, dtype = None, stream = None))]
        pub(crate) fn $name(a: ArrayArg, axis: Option<i32>, reverse: bool, inclusive: bool, dtype: Option<DtypeArg>, stream: Option<StreamArg>) -> PyResult<PyArr> {
            let a = astype_opt(a.0, dtype);
            let opts = nuvec::ScanOptions { reverse, exclusive: !inclusive };
            out(on(stream, || axis!(axis, ax => $op(&a, ax, opts))))
        }
    )*};
}

scans! {
    cummax => ops::cummax_with, "The running maximum along an axis (flattened by default).";
    cummin => ops::cummin_with, "The running minimum along an axis (flattened by default).";
    logcumsumexp => ops::logcumsumexp_with, "The running ``log(sum(exp(a)))`` along an axis.";
}

typed_scans! {
    cumsum => ops::cumsum_with, "The cumulative sum along an axis (flattened by default).";
    cumprod => ops::cumprod_with, "The cumulative product along an axis (flattened by default).";
    cumulative_sum => ops::cumsum_with, "The cumulative sum along an axis (flattened by default).";
    cumulative_prod => ops::cumprod_with, "The cumulative product along an axis (flattened by default).";
}

// ── Sorting ─────────────────────────────────────────────────────────────────

/// Sort along an axis (flattened when ``None``).
#[pyfunction]
#[pyo3(signature = (a, /, axis = -1, *, stream = None), text_signature = "(a, /, axis=-1, *, stream=None)")]
pub(crate) fn sort(a: ArrayArg, axis: Option<i32>, stream: Option<StreamArg>) -> PyResult<PyArr> {
    let a = a.0;
    out(on(stream, || axis!(axis, ax => ops::sort(&a, ax))))
}

/// The indices that sort along an axis (flattened when ``None``).
#[pyfunction]
#[pyo3(signature = (a, /, axis = -1, *, stream = None), text_signature = "(a, /, axis=-1, *, stream=None)")]
pub(crate) fn argsort(
    a: ArrayArg,
    axis: Option<i32>,
    stream: Option<StreamArg>,
) -> PyResult<PyArr> {
    let a = a.0;
    out(on(stream, || axis!(axis, ax => ops::argsort(&a, ax))))
}

/// Partition so the ``kth`` element is in sorted position.
#[pyfunction]
#[pyo3(signature = (a, /, kth, axis = -1, *, stream = None), text_signature = "(a, /, kth, axis=-1, *, stream=None)")]
pub(crate) fn partition(
    a: ArrayArg,
    kth: i32,
    axis: Option<i32>,
    stream: Option<StreamArg>,
) -> PyResult<PyArr> {
    let a = a.0;
    out(on(
        stream,
        || axis!(axis, ax => ops::partition(&a, kth, ax)),
    ))
}

/// The indices that partition so the ``kth`` element is in sorted position.
#[pyfunction]
#[pyo3(signature = (a, /, kth, axis = -1, *, stream = None), text_signature = "(a, /, kth, axis=-1, *, stream=None)")]
pub(crate) fn argpartition(
    a: ArrayArg,
    kth: i32,
    axis: Option<i32>,
    stream: Option<StreamArg>,
) -> PyResult<PyArr> {
    let a = a.0;
    out(on(
        stream,
        || axis!(axis, ax => ops::argpartition(&a, kth, ax)),
    ))
}

/// The ``k`` largest values along an axis, unordered.
#[pyfunction]
#[pyo3(signature = (a, /, k, axis = -1, *, stream = None), text_signature = "(a, /, k, axis=-1, *, stream=None)")]
pub(crate) fn topk(
    a: ArrayArg,
    k: i32,
    axis: Option<i32>,
    stream: Option<StreamArg>,
) -> PyResult<PyArr> {
    let a = a.0;
    out(on(stream, || axis!(axis, ax => ops::topk(&a, k, ax))))
}

/// Indices where ``values`` would be inserted to keep ``sorted_sequence`` sorted.
#[pyfunction]
#[pyo3(signature = (sorted_sequence, values, /, side = "left", sorter = None, *, stream = None))]
pub(crate) fn searchsorted(
    sorted_sequence: ArrayArg,
    values: ArrayArg,
    side: &str,
    sorter: Option<ArrayArg>,
    stream: Option<StreamArg>,
) -> PyResult<PyArr> {
    let right = match side {
        "left" => false,
        "right" => true,
        _ => {
            return Err(PyValueError::new_err(
                "[searchsorted] side must be 'left' or 'right'.",
            ));
        }
    };
    out(on(stream, || {
        let seq = match &sorter {
            Some(s) => ops::take(&sorted_sequence.0, &s.0, 0),
            None => sorted_sequence.0.clone(),
        };
        ops::searchsorted(&seq, &values.0, right)
    }))
}

/// The sorted unique elements in a fixed ``size``, padded with ``fill_value``.
#[pyfunction]
#[pyo3(signature = (a, /, size, return_index = false, return_inverse = false, return_counts = false, fill_value = None, *, stream = None))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn unique<'py>(
    py: Python<'py>,
    a: ArrayArg,
    size: i32,
    return_index: bool,
    return_inverse: bool,
    return_counts: bool,
    fill_value: Option<f64>,
    stream: Option<StreamArg>,
) -> PyResult<Py<PyAny>> {
    let u = on(stream, || ops::unique(&a.0, size, fill_value));
    if !(return_index || return_inverse || return_counts) {
        return Ok(Py::new(py, out(u.values)?)?.into_any());
    }
    let mut parts = vec![u.values];
    if return_index {
        parts.push(u.index);
    }
    if return_inverse {
        parts.push(u.inverse);
    }
    if return_counts {
        parts.push(u.counts);
    }
    Ok(tuple(py, parts)?.into_any().unbind())
}

// ── Creation ────────────────────────────────────────────────────────────────

/// An array from ``a``, or ``a`` itself when it is already an array of ``dtype``.
#[pyfunction]
#[pyo3(signature = (a, dtype = None, *, copy = None) -> "array")]
pub(crate) fn asarray(
    py: Python<'_>,
    a: &Bound<'_, PyAny>,
    dtype: Option<DtypeArg>,
    copy: Option<bool>,
) -> PyResult<Py<PyAny>> {
    if let Ok(x) = a.cast::<PyArr>() {
        let same = dtype.as_ref().is_none_or(|d| d.0 == x.get().lock().dtype());
        if same && copy != Some(true) {
            return Ok(x.clone().into_any().unbind());
        }
    }
    let arr = to_array(a, dtype.map(|d| d.0))?;
    let arr = if copy == Some(true) {
        ops::copy(&arr)
    } else {
        arr
    };
    Ok(Py::new(py, out(arr)?)?.into_any())
}

fn shape_arg(shape: &Bound<'_, PyAny>) -> PyResult<IntList> {
    ints(shape)
}

/// An array of zeros.
#[pyfunction]
#[pyo3(signature = (shape, dtype = Some(DtypeArg(DType::F32)), *, stream = None), text_signature = "(shape, dtype='float32', *, stream=None)")]
pub(crate) fn zeros(
    shape: &Bound<'_, PyAny>,
    dtype: Option<DtypeArg>,
    stream: Option<StreamArg>,
) -> PyResult<PyArr> {
    let shape = shape_arg(shape)?;
    let d = dtype.map_or(DType::F32, |d| d.0);
    out(on(stream, || ops::zeros(&shape[..], d)))
}

/// An array of ones.
#[pyfunction]
#[pyo3(signature = (shape, dtype = Some(DtypeArg(DType::F32)), *, stream = None), text_signature = "(shape, dtype='float32', *, stream=None)")]
pub(crate) fn ones(
    shape: &Bound<'_, PyAny>,
    dtype: Option<DtypeArg>,
    stream: Option<StreamArg>,
) -> PyResult<PyArr> {
    let shape = shape_arg(shape)?;
    let d = dtype.map_or(DType::F32, |d| d.0);
    out(on(stream, || ops::ones(&shape[..], d)))
}

/// An array of ``shape`` filled with ``vals`` (broadcast).
#[pyfunction]
#[pyo3(signature = (shape, vals, dtype = None, *, stream = None))]
pub(crate) fn full(
    shape: &Bound<'_, PyAny>,
    vals: Operand,
    dtype: Option<DtypeArg>,
    stream: Option<StreamArg>,
) -> PyResult<PyArr> {
    let shape = shape_arg(shape)?;
    out(on(stream, || {
        let vals = match (vals.0, &dtype) {
            (ScalarOrArray::Scalar(s), Some(d)) => {
                ScalarOrArray::Array(ops::full(Vec::<i32>::new(), s).astype(d.0))
            }
            (v, _) => v,
        };
        astype_opt(ops::full(&shape[..], vals), dtype)
    }))
}

/// An uninitialized array (zeros here).
#[pyfunction]
#[pyo3(signature = (shape, dtype = Some(DtypeArg(DType::F32)), *, stream = None), text_signature = "(shape, dtype='float32', *, stream=None)")]
pub(crate) fn empty(
    shape: &Bound<'_, PyAny>,
    dtype: Option<DtypeArg>,
    stream: Option<StreamArg>,
) -> PyResult<PyArr> {
    zeros(shape, dtype, stream)
}

macro_rules! like {
    ($($name:ident => $op:path, $doc:literal;)*) => {$(
        #[doc = $doc]
        #[pyfunction]
        #[pyo3(signature = (a, /, dtype = None, *, stream = None))]
        pub(crate) fn $name(a: ArrayArg, dtype: Option<DtypeArg>, stream: Option<StreamArg>) -> PyResult<PyArr> {
            out(on(stream, || astype_opt($op(&a.0), dtype)))
        }
    )*};
}

like! {
    zeros_like => ops::zeros_like, "Zeros with the shape (and dtype) of ``a``.";
    ones_like => ops::ones_like, "Ones with the shape (and dtype) of ``a``.";
    empty_like => ops::zeros_like, "An uninitialized array with the shape of ``a`` (zeros here).";
}

/// An array with the shape of ``a`` filled with ``vals``.
#[pyfunction]
#[pyo3(signature = (a, vals, dtype = None, *, stream = None))]
pub(crate) fn full_like(
    a: ArrayArg,
    vals: Operand,
    dtype: Option<DtypeArg>,
    stream: Option<StreamArg>,
) -> PyResult<PyArr> {
    out(on(stream, || {
        let like = astype_opt(a.0, dtype);
        let v = match vals.0 {
            ScalarOrArray::Scalar(s) => ops::full(Vec::<i32>::new(), s).astype(like.dtype()),
            ScalarOrArray::Array(v) => v.astype(like.dtype()),
        };
        ops::full(like.shape().to_vec(), v)
    }))
}

fn scalar_of(obj: &Bound<'_, PyAny>) -> PyResult<Scalar> {
    match crate::convert::operand(obj)? {
        ScalarOrArray::Scalar(s) => Ok(s),
        ScalarOrArray::Array(a) => {
            if a.size() != 1 {
                return Err(PyValueError::new_err("[arange] Expected a scalar."));
            }
            Ok(Scalar::Float(
                a.astype(DType::F64).item::<f64>().map_err(error)?,
            ))
        }
    }
}

/// Evenly spaced values in ``[start, stop)``; ``arange(stop)`` starts at zero.
#[pyfunction]
#[pyo3(signature = (start, stop = None, step = None, dtype = None, *, stream = None))]
pub(crate) fn arange(
    start: &Bound<'_, PyAny>,
    stop: Option<&Bound<'_, PyAny>>,
    step: Option<&Bound<'_, PyAny>>,
    dtype: Option<DtypeArg>,
    stream: Option<StreamArg>,
) -> PyResult<PyArr> {
    if stop.is_none()
        && step.is_none()
        && dtype.is_none()
        && start.is_exact_instance_of::<pyo3::types::PyInt>()
        && let Ok(n) = start.extract::<i32>()
    {
        return out(on(stream, || ops::arange(0i32, n, 1i32)));
    }
    let (start, stop) = match stop {
        Some(stop) => (scalar_of(start)?, scalar_of(stop)?),
        None => (Scalar::Int(0), scalar_of(start)?),
    };
    let step = match step {
        Some(s) => scalar_of(s)?,
        None => Scalar::Int(1),
    };
    if matches!(step, Scalar::Int(0)) || step == Scalar::Float(0.0) {
        return Err(PyValueError::new_err("[arange] Cannot use a step of 0."));
    }
    out(on(stream, || match &dtype {
        Some(d) => ops::arange_as(start, stop, step, d.0),
        None => ops::arange(start, stop, step),
    }))
}

/// ``num`` evenly spaced values from ``start`` to ``stop``.
#[pyfunction]
#[pyo3(signature = (start, stop, num = 50, endpoint = true, dtype = Some(DtypeArg(DType::F32)), stream = None), text_signature = "(start, stop, num=50, endpoint=True, dtype='float32', stream=None)")]
pub(crate) fn linspace(
    start: f64,
    stop: f64,
    num: Option<i32>,
    endpoint: bool,
    dtype: Option<DtypeArg>,
    stream: Option<StreamArg>,
) -> PyResult<PyArr> {
    let num = num.unwrap_or(50);
    if num < 0 {
        return Err(PyValueError::new_err(format!(
            "[linspace] number of samples, {num}, must be non-negative."
        )));
    }
    let d = dtype.map_or(DType::F32, |d| d.0);
    out(on(stream, || {
        if endpoint {
            ops::linspace(start, stop, num, d)
        } else {
            let all = ops::linspace(start, stop, num + 1, d);
            ops::reshape(
                &graph_slice(&all, 0, num).unwrap_or_else(|e| fail("linspace", e)),
                vec![num],
            )
        }
    }))
}

fn fail(op: &'static str, e: nuvec::Error) -> Array {
    Array::failure(op, nuvec::OpErrorKind::InvalidArgument(e.to_string()))
}

fn graph_slice(a: &Array, start: i32, stop: i32) -> nuvec::Result<Array> {
    let mut args = vec![nuvec::graph::SliceArg::new(
        Some(start as isize),
        Some(stop as isize),
        1,
    )];
    args.resize(a.ndim(), nuvec::graph::SliceArg::full());
    nuvec::graph::slice(a, &args)
}

/// The identity-like matrix with ones on the ``k``-th diagonal.
#[pyfunction]
#[pyo3(signature = (n, m = None, k = 0, dtype = Some(DtypeArg(DType::F32)), *, stream = None), text_signature = "(n, m=None, k=0, dtype='float32', *, stream=None)")]
pub(crate) fn eye(
    n: i32,
    m: Option<i32>,
    k: i32,
    dtype: Option<DtypeArg>,
    stream: Option<StreamArg>,
) -> PyResult<PyArr> {
    let d = dtype.map_or(DType::F32, |d| d.0);
    out(on(stream, || ops::eye(n, m, k, d)))
}

/// The square identity matrix.
#[pyfunction]
#[pyo3(signature = (n, dtype = Some(DtypeArg(DType::F32)), *, stream = None), text_signature = "(n, dtype='float32', *, stream=None)")]
pub(crate) fn identity(
    n: i32,
    dtype: Option<DtypeArg>,
    stream: Option<StreamArg>,
) -> PyResult<PyArr> {
    let d = dtype.map_or(DType::F32, |d| d.0);
    out(on(stream, || ops::identity(n, d)))
}

/// Ones at and below the ``k``-th diagonal, zeros elsewhere.
#[pyfunction]
#[pyo3(signature = (n, m = None, k = 0, dtype = None, *, stream = None))]
pub(crate) fn tri(
    n: i32,
    m: Option<i32>,
    k: i32,
    dtype: Option<DtypeArg>,
    stream: Option<StreamArg>,
) -> PyResult<PyArr> {
    let d = dtype.map_or(DType::F32, |d| d.0);
    out(on(stream, || ops::tri(n, m, k, d)))
}

/// The lower triangle (at and below the ``k``-th diagonal).
#[pyfunction]
#[pyo3(signature = (x, k = 0, *, stream = None))]
pub(crate) fn tril(x: ArrayArg, k: i32, stream: Option<StreamArg>) -> PyResult<PyArr> {
    out(on(stream, || ops::tril(&x.0, k)))
}

/// The upper triangle (at and above the ``k``-th diagonal).
#[pyfunction]
#[pyo3(signature = (x, k = 0, *, stream = None))]
pub(crate) fn triu(x: ArrayArg, k: i32, stream: Option<StreamArg>) -> PyResult<PyArr> {
    out(on(stream, || ops::triu(&x.0, k)))
}

macro_rules! windows {
    ($($name:ident => $op:path, $doc:literal;)*) => {$(
        #[doc = $doc]
        #[pyfunction]
        #[pyo3(signature = (M, *, stream = None))]
        #[allow(non_snake_case)]
        pub(crate) fn $name(M: i32, stream: Option<StreamArg>) -> PyResult<PyArr> {
            out(on(stream, || $op(M)))
        }
    )*};
}

windows! {
    bartlett => ops::bartlett, "The Bartlett window of ``M`` points.";
    blackman => ops::blackman, "The Blackman window of ``M`` points.";
    hamming => ops::hamming, "The Hamming window of ``M`` points.";
    hanning => ops::hanning, "The Hanning window of ``M`` points.";
}

/// Coordinate grids from 1-D arrays.
#[pyfunction]
#[pyo3(signature = (*arrays, sparse = false, indexing = "xy", stream = None))]
pub(crate) fn meshgrid<'py>(
    py: Python<'py>,
    arrays: Arrays,
    sparse: Option<bool>,
    indexing: Option<&str>,
    stream: Option<StreamArg>,
) -> PyResult<Bound<'py, PyList>> {
    let xs = on(stream, || {
        ops::meshgrid(&arrays.0, sparse.unwrap_or(false), indexing.unwrap_or("xy"))
    });
    list(py, xs)
}

// ── Shapes ──────────────────────────────────────────────────────────────────

/// ``a`` with a new shape (one entry may be ``-1``).
#[pyfunction]
#[pyo3(signature = (a, /, shape, *, stream = None))]
pub(crate) fn reshape(a: ArrayArg, shape: Ints, stream: Option<StreamArg>) -> PyResult<PyArr> {
    out(on(stream, || ops::reshape(&a.0, &shape.0[..])))
}

/// ``a`` with axes ``start_axis`` to ``end_axis`` merged.
#[pyfunction]
#[pyo3(signature = (a, /, start_axis = 0, end_axis = -1, *, stream = None), text_signature = "(a, /, start_axis=0, end_axis=-1, *, stream=None)")]
pub(crate) fn flatten(
    a: ArrayArg,
    start_axis: i32,
    end_axis: i32,
    stream: Option<StreamArg>,
) -> PyResult<PyArr> {
    out(on(stream, || ops::flatten(&a.0, start_axis, end_axis)))
}

/// ``a`` with ``axis`` split into ``shape``.
#[pyfunction]
#[pyo3(signature = (a, /, axis, shape, *, stream = None))]
pub(crate) fn unflatten(
    a: ArrayArg,
    axis: i32,
    shape: Vec<i32>,
    stream: Option<StreamArg>,
) -> PyResult<PyArr> {
    out(on(stream, || ops::unflatten(&a.0, axis, &shape)))
}

/// ``a`` without size-1 axes (the given ones, or all).
#[pyfunction]
#[pyo3(signature = (a, /, axis = None, *, stream = None))]
pub(crate) fn squeeze(
    a: ArrayArg,
    axis: Option<AxesArg>,
    stream: Option<StreamArg>,
) -> PyResult<PyArr> {
    let a = a.0;
    out(on(stream, || axes!(axis, ax => ops::squeeze(&a, ax))))
}

/// ``a`` with size-1 axes inserted at ``axis``.
#[pyfunction]
#[pyo3(signature = (a, /, axis, *, stream = None))]
pub(crate) fn expand_dims(a: ArrayArg, axis: Ints, stream: Option<StreamArg>) -> PyResult<PyArr> {
    out(on(stream, || ops::expand_dims(&a.0, &axis.0[..])))
}

/// ``a`` with its axes permuted (reversed by default).
#[pyfunction]
#[pyo3(signature = (a, /, axes = None, *, stream = None))]
pub(crate) fn transpose(
    a: ArrayArg,
    axes: Option<Vec<i32>>,
    stream: Option<StreamArg>,
) -> PyResult<PyArr> {
    out(on(stream, || match axes {
        Some(p) => ops::transpose(&a.0, p),
        None => ops::transpose(&a.0, ..),
    }))
}

/// ``a`` with its axes permuted (reversed by default).
#[pyfunction]
#[pyo3(signature = (a, /, axes = None, *, stream = None))]
pub(crate) fn permute_dims(
    a: ArrayArg,
    axes: Option<Vec<i32>>,
    stream: Option<StreamArg>,
) -> PyResult<PyArr> {
    transpose(a, axes, stream)
}

/// ``a`` with two axes exchanged.
#[pyfunction]
#[pyo3(signature = (a, /, axis1, axis2, *, stream = None))]
pub(crate) fn swapaxes(
    a: ArrayArg,
    axis1: i32,
    axis2: i32,
    stream: Option<StreamArg>,
) -> PyResult<PyArr> {
    out(on(stream, || ops::swapaxes(&a.0, axis1, axis2)))
}

/// ``a`` with axes moved from ``source`` to ``destination``.
#[pyfunction]
#[pyo3(signature = (a, /, source, destination, *, stream = None))]
pub(crate) fn moveaxis(
    a: ArrayArg,
    source: Ints,
    destination: Ints,
    stream: Option<StreamArg>,
) -> PyResult<PyArr> {
    let a = a.0;
    if source.0.len() != destination.0.len() {
        return Err(PyValueError::new_err(
            "[moveaxis] source and destination must have the same number of axes.",
        ));
    }
    if source.0.len() == 1 {
        return out(on(stream, || {
            ops::moveaxis(&a, source.0[0], destination.0[0])
        }));
    }
    let n = a.ndim() as i32;
    let norm = |v: &[i32]| -> PyResult<Vec<i32>> {
        v.iter()
            .map(|&x| {
                if x < -n || x >= n {
                    Err(crate::array::axis_error(x.into(), n as usize))
                } else {
                    Ok(x.rem_euclid(n.max(1)))
                }
            })
            .collect()
    };
    let (src, dst) = (norm(&source.0)?, norm(&destination.0)?);
    let mut order: Vec<i32> = (0..n).filter(|i| !src.contains(i)).collect();
    let mut pairs: Vec<(i32, i32)> = dst.iter().copied().zip(src.iter().copied()).collect();
    pairs.sort();
    for (d, s) in pairs {
        order.insert(d as usize, s);
    }
    out(on(stream, || ops::transpose(&a, order)))
}

/// Broadcast ``a`` to ``shape``.
#[pyfunction]
#[pyo3(signature = (a, /, shape, *, stream = None))]
pub(crate) fn broadcast_to(a: ArrayArg, shape: Ints, stream: Option<StreamArg>) -> PyResult<PyArr> {
    out(on(stream, || ops::broadcast_to(&a.0, &shape.0[..])))
}

/// Broadcast arrays against each other.
#[pyfunction]
#[pyo3(signature = (*arrays, stream = None))]
pub(crate) fn broadcast_arrays<'py>(
    py: Python<'py>,
    arrays: Arrays,
    stream: Option<StreamArg>,
) -> PyResult<Bound<'py, PyTuple>> {
    let xs = on(stream, || ops::broadcast_arrays(&arrays.0));
    tuple(py, xs)
}

/// The shape shapes broadcast to.
#[pyfunction]
#[pyo3(signature = (*shapes))]
pub(crate) fn broadcast_shapes<'py>(
    py: Python<'py>,
    shapes: Vec<Vec<usize>>,
) -> PyResult<Bound<'py, PyTuple>> {
    if shapes.is_empty() {
        return Err(PyValueError::new_err("[broadcast_shapes] No input shapes."));
    }
    let mut acc: Vec<usize> = Vec::new();
    for s in &shapes {
        acc = nuvec::graph::broadcast_shapes("broadcast_shapes", &acc, s).map_err(error)?;
    }
    PyTuple::new(py, acc)
}

fn join(arrays: Arrays, axis: Option<i32>, stack: bool) -> Array {
    match (axis, stack) {
        (Some(ax), false) => ops::concatenate(&arrays.0, ax),
        (None, false) => {
            let flat: Vec<Array> = arrays.0.iter().map(|a| ops::reshape(a, vec![-1])).collect();
            ops::concatenate(&flat, 0)
        }
        (Some(ax), true) => ops::stack(&arrays.0, ax),
        (None, true) => {
            let flat: Vec<Array> = arrays.0.iter().map(|a| ops::reshape(a, vec![-1])).collect();
            ops::stack(&flat, 0)
        }
    }
}

/// Join arrays along an existing axis (flattened when ``None``).
#[pyfunction]
#[pyo3(signature = (arrays, axis = 0, *, stream = None))]
pub(crate) fn concatenate(
    arrays: Arrays,
    axis: Option<i32>,
    stream: Option<StreamArg>,
) -> PyResult<PyArr> {
    out(on(stream, || join(arrays, axis, false)))
}

/// Join arrays along an existing axis (flattened when ``None``).
#[pyfunction]
#[pyo3(signature = (arrays, axis = 0, *, stream = None))]
pub(crate) fn concat(
    arrays: Arrays,
    axis: Option<i32>,
    stream: Option<StreamArg>,
) -> PyResult<PyArr> {
    concatenate(arrays, axis, stream)
}

/// Join arrays along a new axis.
#[pyfunction]
#[pyo3(signature = (arrays, axis = 0, *, stream = None))]
pub(crate) fn stack(
    arrays: Arrays,
    axis: Option<i32>,
    stream: Option<StreamArg>,
) -> PyResult<PyArr> {
    out(on(stream, || join(arrays, axis, true)))
}

pub(crate) fn split_impl<'py>(
    py: Python<'py>,
    a: &Array,
    indices_or_sections: &Bound<'py, PyAny>,
    axis: i32,
    stream: Option<StreamArg>,
) -> PyResult<Bound<'py, PyList>> {
    let parts = if let Ok(n) = indices_or_sections.extract::<i32>() {
        on(stream, || ops::split(a, n, axis))
    } else {
        let at: Vec<i32> = indices_or_sections.extract()?;
        on(stream, || ops::split_at(a, &at, axis))
    };
    list(py, parts)
}

/// Split into equal sections, or at the given indices.
#[pyfunction]
#[pyo3(signature = (a, /, indices_or_sections, axis = 0, *, stream = None))]
pub(crate) fn split<'py>(
    py: Python<'py>,
    a: ArrayArg,
    indices_or_sections: &Bound<'py, PyAny>,
    axis: i32,
    stream: Option<StreamArg>,
) -> PyResult<Bound<'py, PyList>> {
    split_impl(py, &a.0, indices_or_sections, axis, stream)
}

/// Split along ``axis`` into its slices.
#[pyfunction]
#[pyo3(signature = (x, /, *, axis = 0, stream = None))]
pub(crate) fn unstack<'py>(
    py: Python<'py>,
    x: ArrayArg,
    axis: i32,
    stream: Option<StreamArg>,
) -> PyResult<Bound<'py, PyTuple>> {
    let xs = on(stream, || ops::unstack(&x.0, axis));
    tuple(py, xs)
}

/// Repeat each element ``repeats`` times along an axis (flattened by default).
#[pyfunction]
#[pyo3(signature = (array, repeats, axis = None, *, stream = None))]
pub(crate) fn repeat(
    array: ArrayArg,
    repeats: i32,
    axis: Option<i32>,
    stream: Option<StreamArg>,
) -> PyResult<PyArr> {
    let a = array.0;
    out(on(
        stream,
        || axis!(axis, ax => ops::repeat(&a, repeats, ax)),
    ))
}

/// Repeat the whole array ``reps`` times per axis.
#[pyfunction]
#[pyo3(signature = (a, reps, /, *, stream = None))]
pub(crate) fn tile(a: ArrayArg, reps: Ints, stream: Option<StreamArg>) -> PyResult<PyArr> {
    out(on(stream, || ops::tile(&a.0, &reps.0)))
}

/// Pad with ``constant_values``, the edge, or a reflection.
#[pyfunction]
#[pyo3(signature = (a, pad_width, mode = "constant", constant_values = None, *, stream = None), text_signature = "(a, pad_width, mode='constant', constant_values=0, *, stream=None)")]
pub(crate) fn pad(
    a: ArrayArg,
    pad_width: &Bound<'_, PyAny>,
    mode: &str,
    constant_values: Option<Operand>,
    stream: Option<StreamArg>,
) -> PyResult<PyArr> {
    let widths: Vec<(i32, i32)> = if let Ok(n) = pad_width.extract::<i32>() {
        vec![(n, n)]
    } else if let Ok(p) = pad_width.extract::<(i32, i32)>() {
        vec![p]
    } else if let Ok(p) = pad_width.extract::<(i32,)>() {
        vec![(p.0, p.0)]
    } else {
        pad_width.extract()?
    };
    let mode = match mode {
        "constant" => ops::PadMode::Constant,
        "edge" => ops::PadMode::Edge,
        "reflect" => ops::PadMode::Reflect,
        "symmetric" => ops::PadMode::Symmetric,
        m => {
            return Err(PyValueError::new_err(format!(
                "[pad] Invalid mode {m}: use 'constant', 'edge', 'reflect' or 'symmetric'."
            )));
        }
    };
    let value = constant_values.map_or(ScalarOrArray::Scalar(Scalar::Int(0)), |v| v.0);
    out(on(stream, || ops::pad(&a.0, &widths, mode, value)))
}

/// Roll elements along the given axes (the flattened array by default).
#[pyfunction]
#[pyo3(signature = (a, /, shift, axis = None, *, stream = None))]
pub(crate) fn roll(
    a: ArrayArg,
    shift: Ints,
    axis: Option<Ints>,
    stream: Option<StreamArg>,
) -> PyResult<PyArr> {
    out(on(stream, || {
        ops::roll(&a.0, &shift.0, axis.as_ref().map(|v| v.0.as_slice()))
    }))
}

/// Reverse the order of elements along the given axes (all by default).
#[pyfunction]
#[pyo3(signature = (a, /, axis = None, *, stream = None))]
pub(crate) fn flip(a: ArrayArg, axis: Option<Ints>, stream: Option<StreamArg>) -> PyResult<PyArr> {
    out(on(stream, || {
        ops::flip(&a.0, axis.as_ref().map(|v| v.0.as_slice()))
    }))
}

macro_rules! atleast {
    ($($name:ident => $op:path, $doc:literal;)*) => {$(
        #[doc = $doc]
        #[pyfunction]
        #[pyo3(signature = (*arys, stream = None))]
        pub(crate) fn $name(py: Python<'_>, arys: Arrays, stream: Option<StreamArg>) -> PyResult<Py<PyAny>> {
            let xs: Vec<Array> = on(stream, || arys.0.iter().map($op).collect());
            if xs.len() == 1 {
                return Ok(Py::new(py, out(xs.into_iter().next().expect("one array"))?)?.into_any());
            }
            Ok(list(py, xs)?.into_any().unbind())
        }
    )*};
}

atleast! {
    atleast_1d => ops::atleast_1d, "Arrays with at least one dimension.";
    atleast_2d => ops::atleast_2d, "Arrays with at least two dimensions.";
    atleast_3d => ops::atleast_3d, "Arrays with at least three dimensions.";
}

/// A diagonal of a matrix, or a matrix with ``a`` on a diagonal.
#[pyfunction]
#[pyo3(signature = (a, /, k = 0, *, stream = None))]
pub(crate) fn diag(a: ArrayArg, k: i32, stream: Option<StreamArg>) -> PyResult<PyArr> {
    out(on(stream, || ops::diag(&a.0, k)))
}

/// The diagonal over ``axis1`` and ``axis2``.
#[pyfunction]
#[pyo3(signature = (a, offset = 0, axis1 = 0, axis2 = 1, stream = None))]
pub(crate) fn diagonal(
    a: ArrayArg,
    offset: i32,
    axis1: i32,
    axis2: i32,
    stream: Option<StreamArg>,
) -> PyResult<PyArr> {
    out(on(stream, || ops::diagonal(&a.0, offset, axis1, axis2)))
}

/// The sum along a diagonal.
#[pyfunction]
#[pyo3(signature = (a, /, offset = 0, axis1 = 0, axis2 = 1, dtype = None, *, stream = None))]
pub(crate) fn trace(
    a: ArrayArg,
    offset: i32,
    axis1: i32,
    axis2: i32,
    dtype: Option<DtypeArg>,
    stream: Option<StreamArg>,
) -> PyResult<PyArr> {
    out(on(stream, || {
        ops::trace(&astype_opt(a.0, dtype), offset, axis1, axis2)
    }))
}

/// ``a`` with differences along ``axis`` taken ``n`` times.
#[pyfunction]
#[pyo3(signature = (a, /, n = 1, axis = -1, *, prepend = None, append = None, stream = None), text_signature = "(a, /, n=1, axis=-1, *, prepend=None, append=None, stream=None)")]
pub(crate) fn diff(
    a: ArrayArg,
    n: i32,
    axis: i32,
    prepend: Option<ArrayArg>,
    append: Option<ArrayArg>,
    stream: Option<StreamArg>,
) -> PyResult<PyArr> {
    out(on(stream, || {
        let mut parts = Vec::new();
        parts.extend(prepend.map(|p| p.0));
        parts.push(a.0);
        parts.extend(append.map(|p| p.0));
        let x = if parts.len() == 1 {
            parts.pop().expect("one array")
        } else {
            ops::concatenate(&parts, axis)
        };
        ops::diff(&x, n, axis)
    }))
}

/// A strided view of ``a``'s elements.
#[pyfunction]
#[pyo3(signature = (a, /, shape = None, strides = None, offset = 0, *, stream = None))]
pub(crate) fn as_strided(
    a: ArrayArg,
    shape: Option<Vec<usize>>,
    strides: Option<Vec<i64>>,
    offset: i64,
    stream: Option<StreamArg>,
) -> PyResult<PyArr> {
    let a = a.0;
    let shape = shape.unwrap_or_else(|| a.shape().iter().map(|&d| d as usize).collect());
    let strides = strides.unwrap_or_else(|| {
        let mut s = vec![1i64; shape.len()];
        for i in (0..shape.len().saturating_sub(1)).rev() {
            s[i] = s[i + 1] * shape[i + 1] as i64;
        }
        s
    });
    out(on(stream, || ops::as_strided(&a, &shape, &strides, offset)))
}

/// ``a`` converted to ``dtype``.
#[pyfunction]
#[pyo3(signature = (a, /, dtype, *, stream = None))]
pub(crate) fn astype(a: ArrayArg, dtype: DtypeArg, stream: Option<StreamArg>) -> PyResult<PyArr> {
    out(on(stream, || ops::astype(&a.0, dtype.0)))
}

/// ``a``'s bytes reinterpreted as ``dtype``.
#[pyfunction]
#[pyo3(signature = (a, dtype, *, stream = None))]
pub(crate) fn view(a: ArrayArg, dtype: DtypeArg, stream: Option<StreamArg>) -> PyResult<PyArr> {
    out(on(stream, || ops::view(&a.0, dtype.0)))
}

/// A row-contiguous copy of ``a`` when it is not already.
#[pyfunction]
#[pyo3(signature = (a, /, allow_col_major = false, *, stream = None))]
pub(crate) fn contiguous(
    a: ArrayArg,
    allow_col_major: bool,
    stream: Option<StreamArg>,
) -> PyResult<PyArr> {
    let _ = allow_col_major;
    out(on(stream, || ops::contiguous(&a.0)))
}

// ── Indexing ────────────────────────────────────────────────────────────────

/// Elements at ``indices`` along an axis (of the flattened array by default).
#[pyfunction]
#[pyo3(signature = (a, /, indices, axis = None, *, stream = None))]
pub(crate) fn take(
    a: ArrayArg,
    indices: ArrayArg,
    axis: Option<i32>,
    stream: Option<StreamArg>,
) -> PyResult<PyArr> {
    let (a, i) = (a.0, indices.0);
    out(on(stream, || axis!(axis, ax => ops::take(&a, &i, ax))))
}

/// Elements at ``indices`` per slice along an axis.
#[pyfunction]
#[pyo3(signature = (a, /, indices, axis = -1, *, stream = None), text_signature = "(a, /, indices, axis=-1, *, stream=None)")]
pub(crate) fn take_along_axis(
    a: ArrayArg,
    indices: ArrayArg,
    axis: Option<i32>,
    stream: Option<StreamArg>,
) -> PyResult<PyArr> {
    let (a, i) = (a.0, indices.0);
    out(on(stream, || match axis {
        Some(ax) => ops::take_along_axis(&a, &i, ax),
        None => ops::take_along_axis(&ops::reshape(&a, vec![-1]), &ops::reshape(&i, vec![-1]), 0),
    }))
}

/// ``a`` with ``values`` written at ``indices`` per slice along an axis.
#[pyfunction]
#[pyo3(signature = (a, /, indices, values, axis = None, *, stream = None))]
pub(crate) fn put_along_axis(
    a: ArrayArg,
    indices: ArrayArg,
    values: Operand,
    axis: Option<i32>,
    stream: Option<StreamArg>,
) -> PyResult<PyArr> {
    let (a, i) = (a.0, indices.0);
    out(on(stream, || match axis {
        Some(ax) => ops::put_along_axis(&a, &i, values.0, ax),
        None => ops::reshape(
            &ops::put_along_axis(
                &ops::reshape(&a, vec![-1]),
                &ops::reshape(&i, vec![-1]),
                values.0,
                0,
            ),
            a.shape().to_vec(),
        ),
    }))
}

/// Positions along ``axis`` from ``start`` (an array), ``size`` long.
fn window(start: &Array, k: usize, size: i32) -> Array {
    let s = ops::take(&ops::reshape(start, vec![-1]), &Array::from(k as i32), 0);
    ops::add(ops::arange(0i32, size, 1i32), s.astype(DType::I32))
}

/// A slice with array start indices: ``slice_size`` elements from ``start_indices`` on
/// ``axes``.
#[pyfunction]
#[pyo3(signature = (a, start_indices, axes, slice_size, *, stream = None))]
pub(crate) fn slice(
    a: ArrayArg,
    start_indices: ArrayArg,
    axes: Vec<i32>,
    slice_size: Vec<i32>,
    stream: Option<StreamArg>,
) -> PyResult<PyArr> {
    if axes.len() != slice_size.len() {
        return Err(PyValueError::new_err(
            "[slice] axes and slice_size must have the same length.",
        ));
    }
    out(on(stream, || {
        let mut x = a.0;
        for (k, (&ax, &size)) in axes.iter().zip(&slice_size).enumerate() {
            x = ops::take(&x, &window(&start_indices.0, k, size), ax);
        }
        x
    }))
}

/// ``a`` with ``update`` written from ``start_indices`` (an array) on ``axes``.
#[pyfunction]
#[pyo3(signature = (a, update, start_indices, axes, *, stream = None))]
pub(crate) fn slice_update(
    a: ArrayArg,
    update: ArrayArg,
    start_indices: ArrayArg,
    axes: Vec<i32>,
    stream: Option<StreamArg>,
) -> PyResult<PyArr> {
    let base = a.0;
    let update = update.0;
    out(on(stream, || {
        // Scatter through the flat positions of the region.
        let size = base.size() as i32;
        let positions = ops::reshape(&ops::arange(0i32, size, 1i32), base.shape().to_vec());
        let mut region = positions;
        for (k, &ax) in axes.iter().enumerate() {
            let n = update
                .shape()
                .get(ax.rem_euclid(base.ndim().max(1) as i32) as usize)
                .copied()
                .unwrap_or(1);
            region = ops::take(&region, &window(&start_indices.0, k, n), ax);
        }
        let pos = ops::reshape(&region, vec![-1]);
        let upd = ops::reshape(
            &ops::contiguous(&ops::broadcast_to(
                &update.astype(base.dtype()),
                region.shape().to_vec(),
            )),
            vec![-1],
        );
        ops::reshape(
            &ops::put_along_axis(&ops::reshape(&base, vec![-1]), &pos, &upd, 0),
            base.shape().to_vec(),
        )
    }))
}

// ── Products ────────────────────────────────────────────────────────────────

/// Matrix product with broadcasting over batch axes.
#[pyfunction]
#[pyo3(signature = (a, b, /, *, stream = None))]
pub(crate) fn matmul(a: ArrayArg, b: ArrayArg, stream: Option<StreamArg>) -> PyResult<PyArr> {
    out(on(stream, || ops::matmul(&a.0, &b.0)))
}

/// ``alpha * (a @ b) + beta * c``.
#[pyfunction]
#[pyo3(signature = (c, a, b, /, alpha = 1.0, beta = 1.0, *, stream = None))]
pub(crate) fn addmm(
    c: ArrayArg,
    a: ArrayArg,
    b: ArrayArg,
    alpha: f32,
    beta: f32,
    stream: Option<StreamArg>,
) -> PyResult<PyArr> {
    out(on(stream, || ops::addmm(&c.0, &a.0, &b.0, alpha, beta)))
}

/// The inner product over the last axes.
#[pyfunction]
#[pyo3(signature = (a, b, /, *, stream = None))]
pub(crate) fn inner(a: ArrayArg, b: ArrayArg, stream: Option<StreamArg>) -> PyResult<PyArr> {
    out(on(stream, || ops::inner(&a.0, &b.0)))
}

/// The outer product of the flattened arrays.
#[pyfunction]
#[pyo3(signature = (a, b, /, *, stream = None))]
pub(crate) fn outer(a: ArrayArg, b: ArrayArg, stream: Option<StreamArg>) -> PyResult<PyArr> {
    out(on(stream, || ops::outer(&a.0, &b.0)))
}

/// The Kronecker product.
#[pyfunction]
#[pyo3(signature = (a, b, *, stream = None))]
pub(crate) fn kron(a: ArrayArg, b: ArrayArg, stream: Option<StreamArg>) -> PyResult<PyArr> {
    out(on(stream, || ops::kron(&a.0, &b.0)))
}

/// The dot product along ``axis``.
#[pyfunction]
#[pyo3(signature = (a, b, /, axis = -1, *, stream = None), text_signature = "(a, b, /, axis=-1, *, stream=None)")]
pub(crate) fn vecdot(
    a: ArrayArg,
    b: ArrayArg,
    axis: i32,
    stream: Option<StreamArg>,
) -> PyResult<PyArr> {
    out(on(stream, || ops::vecdot(&a.0, &b.0, axis)))
}

/// The sum of products over the last ``axes`` axes of ``a`` and the first of ``b``, or
/// over the listed axes.
#[pyfunction]
#[pyo3(signature = (a, b, /, axes = None, *, stream = None), text_signature = "(a, b, /, axes=2, *, stream=None)")]
pub(crate) fn tensordot(
    a: ArrayArg,
    b: ArrayArg,
    axes: Option<&Bound<'_, PyAny>>,
    stream: Option<StreamArg>,
) -> PyResult<PyArr> {
    let pair = match axes {
        None => None,
        Some(x) => match x.extract::<i32>() {
            Ok(n) => {
                return out(on(stream, || ops::tensordot_n(&a.0, &b.0, n)));
            }
            Err(_) => {
                let mut pair: Vec<Vec<i32>> = x.extract()?;
                if pair.len() != 2 {
                    return Err(PyValueError::new_err(
                        "[tensordot] axes must be a list of two lists.",
                    ));
                }
                let y = pair.pop().unwrap_or_default();
                Some((Ints(pair.pop().unwrap_or_default().into()), Ints(y.into())))
            }
        },
    };
    out(on(stream, || match pair {
        None => ops::tensordot_n(&a.0, &b.0, 2),
        Some((x, y)) => ops::tensordot(&a.0, &b.0, &x.0, &y.0),
    }))
}

/// Einstein summation.
#[pyfunction]
#[pyo3(signature = (subscripts, *operands, stream = None))]
pub(crate) fn einsum(
    subscripts: &str,
    operands: Arrays,
    stream: Option<StreamArg>,
) -> PyResult<PyArr> {
    out(on(stream, || ops::einsum(subscripts, &operands.0)))
}

/// The contraction order and a report for an ``einsum``.
#[pyfunction]
#[pyo3(signature = (subscripts, *operands))]
pub(crate) fn einsum_path(
    subscripts: &str,
    operands: Arrays,
) -> PyResult<(Vec<Vec<usize>>, String)> {
    ops::einsum_path(subscripts, &operands.0).map_err(error)
}

/// Matrix products of gathered matrices.
#[pyfunction]
#[pyo3(signature = (a, b, /, lhs_indices = None, rhs_indices = None, *, sorted_indices = false, stream = None))]
pub(crate) fn gather_mm(
    a: ArrayArg,
    b: ArrayArg,
    lhs_indices: Option<ArrayArg>,
    rhs_indices: Option<ArrayArg>,
    sorted_indices: bool,
    stream: Option<StreamArg>,
) -> PyResult<PyArr> {
    out(on(stream, || {
        ops::gather_mm(
            &a.0,
            &b.0,
            lhs_indices.as_ref().map(|x| &x.0),
            rhs_indices.as_ref().map(|x| &x.0),
            sorted_indices,
        )
    }))
}

/// Matrix products over segments of the inner axis.
#[pyfunction]
#[pyo3(signature = (a, b, /, segments, *, stream = None))]
pub(crate) fn segmented_mm(
    a: ArrayArg,
    b: ArrayArg,
    segments: ArrayArg,
    stream: Option<StreamArg>,
) -> PyResult<PyArr> {
    out(on(stream, || ops::segmented_mm(&a.0, &b.0, &segments.0)))
}

/// Matrix product with block masks.
#[pyfunction]
#[pyo3(signature = (a, b, /, block_size = 64, mask_out = None, mask_lhs = None, mask_rhs = None, *, stream = None))]
pub(crate) fn block_masked_mm(
    a: ArrayArg,
    b: ArrayArg,
    block_size: i32,
    mask_out: Option<ArrayArg>,
    mask_lhs: Option<ArrayArg>,
    mask_rhs: Option<ArrayArg>,
    stream: Option<StreamArg>,
) -> PyResult<PyArr> {
    out(on(stream, || {
        ops::block_masked_mm(
            &a.0,
            &b.0,
            block_size,
            mask_out.as_ref().map(|x| &x.0),
            mask_lhs.as_ref().map(|x| &x.0),
            mask_rhs.as_ref().map(|x| &x.0),
        )
    }))
}

/// The Walsh-Hadamard transform along the last axis.
#[pyfunction]
#[pyo3(signature = (a, scale = None, *, stream = None))]
pub(crate) fn hadamard_transform(
    a: ArrayArg,
    scale: Option<f32>,
    stream: Option<StreamArg>,
) -> PyResult<PyArr> {
    out(on(stream, || ops::hadamard_transform(&a.0, scale)))
}

// ── Quantization ────────────────────────────────────────────────────────────

fn quant(group_size: Option<i32>, bits: Option<i32>, mode: &str) -> PyResult<nuvec::Quant> {
    let mode: nuvec::QuantMode = mode
        .parse()
        .map_err(|_| PyValueError::new_err(format!("Invalid quantization mode '{mode}'.")))?;
    let mut q = nuvec::Quant::new(mode);
    if let Some(g) = group_size {
        q = q.group_size(g);
    }
    if let Some(b) = bits {
        q = q.bits(b);
    }
    Ok(q)
}

fn quantized(
    w: Array,
    scales: Array,
    biases: Option<Array>,
    q: nuvec::Quant,
    global_scale: Option<Array>,
) -> nuvec::Quantized {
    let packed = nuvec::Quantized::new(w, scales, biases, q);
    match global_scale {
        Some(g) => packed.with_global_scale(g),
        None => packed,
    }
}

/// Quantize ``w`` along its last axis: ``(w_q, scales, biases)``.
#[pyfunction]
#[pyo3(signature = (w, /, group_size = None, bits = None, mode = "affine", *, global_scale = None, stream = None))]
pub(crate) fn quantize<'py>(
    py: Python<'py>,
    w: ArrayArg,
    group_size: Option<i32>,
    bits: Option<i32>,
    mode: &str,
    global_scale: Option<ArrayArg>,
    stream: Option<StreamArg>,
) -> PyResult<Bound<'py, PyTuple>> {
    let q = quant(group_size, bits, mode)?;
    let packed = on(stream, || match global_scale {
        Some(g) => ops::quantize_scaled(&w.0, &g.0),
        None => ops::quantize(&w.0, q),
    });
    let mut parts = vec![packed.weight, packed.scales];
    parts.extend(packed.biases);
    tuple(py, parts)
}

/// Restore quantized weights.
#[pyfunction]
#[pyo3(signature = (w, /, scales, biases = None, group_size = None, bits = None, mode = "affine", global_scale = None, dtype = None, *, stream = None))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn dequantize(
    w: ArrayArg,
    scales: ArrayArg,
    biases: Option<ArrayArg>,
    group_size: Option<i32>,
    bits: Option<i32>,
    mode: &str,
    global_scale: Option<ArrayArg>,
    dtype: Option<DtypeArg>,
    stream: Option<StreamArg>,
) -> PyResult<PyArr> {
    let q = quant(group_size, bits, mode)?;
    let packed = quantized(
        w.0,
        scales.0,
        biases.map(|b| b.0),
        q,
        global_scale.map(|g| g.0),
    );
    out(on(stream, || ops::dequantize(&packed, dtype.map(|d| d.0))))
}

/// ``x @ w.T`` (or ``x @ w``) with quantized ``w``.
#[pyfunction]
#[pyo3(signature = (x, w, /, scales, biases = None, transpose = true, group_size = None, bits = None, mode = "affine", global_scale = None, *, stream = None))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn quantized_matmul(
    x: ArrayArg,
    w: ArrayArg,
    scales: ArrayArg,
    biases: Option<ArrayArg>,
    transpose: bool,
    group_size: Option<i32>,
    bits: Option<i32>,
    mode: &str,
    global_scale: Option<ArrayArg>,
    stream: Option<StreamArg>,
) -> PyResult<PyArr> {
    let q = quant(group_size, bits, mode)?;
    let packed = quantized(
        w.0,
        scales.0,
        biases.map(|b| b.0),
        q,
        global_scale.map(|g| g.0),
    );
    out(on(stream, || {
        ops::quantized_matmul(&x.0, &packed, transpose)
    }))
}

/// Quantized matrix products of gathered matrices.
#[pyfunction]
#[pyo3(signature = (x, w, /, scales, biases = None, lhs_indices = None, rhs_indices = None, transpose = true, group_size = None, bits = None, mode = "affine", global_scale = None, *, sorted_indices = false, stream = None))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gather_qmm(
    x: ArrayArg,
    w: ArrayArg,
    scales: ArrayArg,
    biases: Option<ArrayArg>,
    lhs_indices: Option<ArrayArg>,
    rhs_indices: Option<ArrayArg>,
    transpose: bool,
    group_size: Option<i32>,
    bits: Option<i32>,
    mode: &str,
    global_scale: Option<ArrayArg>,
    sorted_indices: bool,
    stream: Option<StreamArg>,
) -> PyResult<PyArr> {
    let q = quant(group_size, bits, mode)?;
    let packed = quantized(
        w.0,
        scales.0,
        biases.map(|b| b.0),
        q,
        global_scale.map(|g| g.0),
    );
    let options = nuvec::GatherQmm::default()
        .transpose(transpose)
        .sorted_indices(sorted_indices);
    out(on(stream, || {
        ops::gather_qmm(
            &x.0,
            &packed,
            lhs_indices.as_ref().map(|i| &i.0),
            rhs_indices.as_ref().map(|i| &i.0),
            options,
        )
    }))
}

fn qq_weight<'a>(
    w: &'a Array,
    scales: Option<&'a Array>,
    q: nuvec::Quant,
    global_scale_w: Option<&'a Array>,
    packed: &'a mut Option<nuvec::Quantized>,
) -> nuvec::QqmmWeight<'a> {
    match (scales, global_scale_w) {
        (Some(s), g) => {
            let mut p = nuvec::Quantized::new(w.clone(), s.clone(), None, q);
            if let Some(g) = g {
                p = p.with_global_scale(g.clone());
            }
            nuvec::QqmmWeight::Quantized(packed.insert(p))
        }
        (None, Some(g)) => nuvec::QqmmWeight::Scaled(w, g),
        (None, None) => nuvec::QqmmWeight::Dense(w, q),
    }
}

/// ``x @ w.T`` with both operands quantized (``w`` dense, or quantized with ``scales``).
#[pyfunction]
#[pyo3(signature = (x, w, scales = None, group_size = None, bits = None, mode = "nvfp4", global_scale_x = None, global_scale_w = None, *, stream = None))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn qqmm(
    x: ArrayArg,
    w: ArrayArg,
    scales: Option<ArrayArg>,
    group_size: Option<i32>,
    bits: Option<i32>,
    mode: &str,
    global_scale_x: Option<ArrayArg>,
    global_scale_w: Option<ArrayArg>,
    stream: Option<StreamArg>,
) -> PyResult<PyArr> {
    let q = quant(group_size, bits, mode)?;
    let mut packed = None;
    let weight = qq_weight(
        &w.0,
        scales.as_ref().map(|s| &s.0),
        q,
        global_scale_w.as_ref().map(|g| &g.0),
        &mut packed,
    );
    out(on(stream, || {
        ops::qqmm(&x.0, weight, global_scale_x.as_ref().map(|g| &g.0))
    }))
}

/// ``qqmm`` of gathered matrices.
#[pyfunction]
#[pyo3(signature = (x, w, /, scales = None, lhs_indices = None, rhs_indices = None, group_size = None, bits = None, mode = "nvfp4", global_scale_x = None, global_scale_w = None, *, sorted_indices = false, stream = None))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gather_qqmm(
    x: ArrayArg,
    w: ArrayArg,
    scales: Option<ArrayArg>,
    lhs_indices: Option<ArrayArg>,
    rhs_indices: Option<ArrayArg>,
    group_size: Option<i32>,
    bits: Option<i32>,
    mode: &str,
    global_scale_x: Option<ArrayArg>,
    global_scale_w: Option<ArrayArg>,
    sorted_indices: bool,
    stream: Option<StreamArg>,
) -> PyResult<PyArr> {
    let q = quant(group_size, bits, mode)?;
    let mut packed = None;
    let weight = qq_weight(
        &w.0,
        scales.as_ref().map(|s| &s.0),
        q,
        global_scale_w.as_ref().map(|g| &g.0),
        &mut packed,
    );
    out(on(stream, || {
        ops::gather_qqmm(
            &x.0,
            weight,
            lhs_indices.as_ref().map(|i| &i.0),
            rhs_indices.as_ref().map(|i| &i.0),
            sorted_indices,
            global_scale_x.as_ref().map(|g| &g.0),
        )
    }))
}

/// A norm order: `None`, a number, ``"fro"`` or ``"nuc"``.
pub(crate) fn norm_ord(op: &str, ord: Option<&Bound<'_, PyAny>>) -> PyResult<ops::Norm> {
    Ok(match ord {
        None => ops::Norm::Default,
        Some(o) => match o.extract::<String>() {
            Ok(s) if s == "fro" => ops::Norm::Fro,
            Ok(s) if s == "nuc" => ops::Norm::Nuc,
            Ok(s) => {
                return Err(PyValueError::new_err(format!(
                    "[{op}] Invalid ord value '{s}' for matrix norm."
                )));
            }
            Err(_) => ops::Norm::P(o.extract::<f64>()?),
        },
    })
}

/// A vector or matrix norm (``ord``: a number, ``inf``, ``-inf``, ``"fro"`` or ``"nuc"``).
#[pyfunction]
#[pyo3(signature = (a, /, ord = None, axis = None, keepdims = false, *, stream = None))]
pub(crate) fn matrix_norm(
    a: ArrayArg,
    ord: Option<&Bound<'_, PyAny>>,
    axis: Option<AxesArg>,
    keepdims: bool,
    stream: Option<StreamArg>,
) -> PyResult<PyArr> {
    let ord = norm_ord("linalg::norm", ord)?;
    out(on(stream, || {
        ops::matrix_norm(&a.0, ord, axis.as_ref().map(|v| v.0.as_slice()), keepdims)
    }))
}

/// Encode as 8-bit floats (e4m3) in uint8.
#[pyfunction]
#[pyo3(signature = (x, *, stream = None))]
pub(crate) fn to_fp8(x: ArrayArg, stream: Option<StreamArg>) -> PyResult<PyArr> {
    out(on(stream, || ops::to_fp8(&x.0)))
}

/// Decode 8-bit floats (e4m3) from uint8.
#[pyfunction]
#[pyo3(signature = (x, dtype = Some(DtypeArg(DType::BF16)), *, stream = None), text_signature = "(x, dtype='bfloat16', *, stream=None)")]
pub(crate) fn from_fp8(
    x: ArrayArg,
    dtype: Option<DtypeArg>,
    stream: Option<StreamArg>,
) -> PyResult<PyArr> {
    let d = dtype.map_or(DType::BF16, |d| d.0);
    out(on(stream, || ops::from_fp8(&x.0, d)))
}

// ── Convolutions ────────────────────────────────────────────────────────────

fn spatial<const N: usize>(obj: &Bound<'_, PyAny>) -> PyResult<[i32; N]> {
    if let Ok(v) = obj.extract::<i32>() {
        return Ok([v; N]);
    }
    let v: Vec<i32> = obj.extract()?;
    v.try_into()
        .map_err(|_| PyValueError::new_err(format!("Expected an int or {N} ints.")))
}

/// 1-D convolution over ``(N, L, C)`` input with ``(C_out, K, C_in)`` weights.
#[pyfunction]
#[pyo3(signature = (input, weight, /, stride = 1, padding = 0, dilation = 1, groups = 1, *, stream = None))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn conv1d(
    input: ArrayArg,
    weight: ArrayArg,
    stride: i32,
    padding: i32,
    dilation: i32,
    groups: i32,
    stream: Option<StreamArg>,
) -> PyResult<PyArr> {
    out(on(stream, || {
        ops::conv1d(&input.0, &weight.0, stride, padding, dilation, groups)
    }))
}

macro_rules! conv_nd {
    ($($name:ident => $op:path, $n:literal, $doc:literal;)*) => {$(
        #[doc = $doc]
        #[pyfunction]
        #[pyo3(signature = (input, weight, /, stride = None, padding = None, dilation = None, groups = 1, *, stream = None), text_signature = "(input, weight, /, stride=1, padding=0, dilation=1, groups=1, *, stream=None)")]
        #[allow(clippy::too_many_arguments)]
        pub(crate) fn $name(
            input: ArrayArg,
            weight: ArrayArg,
            stride: Option<&Bound<'_, PyAny>>,
            padding: Option<&Bound<'_, PyAny>>,
            dilation: Option<&Bound<'_, PyAny>>,
            groups: i32,
            stream: Option<StreamArg>,
        ) -> PyResult<PyArr> {
            let s = stride.map(spatial::<$n>).transpose()?.unwrap_or([1; $n]);
            let p = padding.map(spatial::<$n>).transpose()?.unwrap_or([0; $n]);
            let d = dilation.map(spatial::<$n>).transpose()?.unwrap_or([1; $n]);
            out(on(stream, || $op(&input.0, &weight.0, s, p, d, groups)))
        }
    )*};
}

conv_nd! {
    conv2d => ops::conv2d, 2, "2-D convolution over ``(N, H, W, C)`` input.";
    conv3d => ops::conv3d, 3, "3-D convolution over ``(N, D, H, W, C)`` input.";
}

/// 1-D transposed convolution.
#[pyfunction]
#[pyo3(signature = (input, weight, /, stride = 1, padding = 0, dilation = 1, output_padding = 0, groups = 1, *, stream = None))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn conv_transpose1d(
    input: ArrayArg,
    weight: ArrayArg,
    stride: i32,
    padding: i32,
    dilation: i32,
    output_padding: i32,
    groups: i32,
    stream: Option<StreamArg>,
) -> PyResult<PyArr> {
    out(on(stream, || {
        ops::conv_transpose1d(
            &input.0,
            &weight.0,
            stride,
            padding,
            dilation,
            output_padding,
            groups,
        )
    }))
}

macro_rules! conv_transpose_nd {
    ($($name:ident => $op:path, $n:literal, $doc:literal;)*) => {$(
        #[doc = $doc]
        #[pyfunction]
        #[pyo3(signature = (input, weight, /, stride = None, padding = None, dilation = None, output_padding = None, groups = 1, *, stream = None), text_signature = "(input, weight, /, stride=1, padding=0, dilation=1, output_padding=0, groups=1, *, stream=None)")]
        #[allow(clippy::too_many_arguments)]
        pub(crate) fn $name(
            input: ArrayArg,
            weight: ArrayArg,
            stride: Option<&Bound<'_, PyAny>>,
            padding: Option<&Bound<'_, PyAny>>,
            dilation: Option<&Bound<'_, PyAny>>,
            output_padding: Option<&Bound<'_, PyAny>>,
            groups: i32,
            stream: Option<StreamArg>,
        ) -> PyResult<PyArr> {
            let s = stride.map(spatial::<$n>).transpose()?.unwrap_or([1; $n]);
            let p = padding.map(spatial::<$n>).transpose()?.unwrap_or([0; $n]);
            let d = dilation.map(spatial::<$n>).transpose()?.unwrap_or([1; $n]);
            let o = output_padding.map(spatial::<$n>).transpose()?.unwrap_or([0; $n]);
            out(on(stream, || $op(&input.0, &weight.0, s, p, d, o, groups)))
        }
    )*};
}

conv_transpose_nd! {
    conv_transpose2d => ops::conv_transpose2d, 2, "2-D transposed convolution.";
    conv_transpose3d => ops::conv_transpose3d, 3, "3-D transposed convolution.";
}

fn ints_or_one(obj: Option<&Bound<'_, PyAny>>, default: i32) -> PyResult<Vec<i32>> {
    match obj {
        None => Ok(vec![default]),
        Some(o) => match o.extract::<i32>() {
            Ok(v) => Ok(vec![v]),
            Err(_) => o.extract(),
        },
    }
}

/// General convolution with strides, padding, dilations, groups and flipping.
#[pyfunction]
#[pyo3(signature = (input, weight, /, stride = None, padding = None, kernel_dilation = None, input_dilation = None, groups = 1, flip = false, *, stream = None), text_signature = "(input, weight, /, stride=1, padding=0, kernel_dilation=1, input_dilation=1, groups=1, flip=False, *, stream=None)")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn conv_general(
    input: ArrayArg,
    weight: ArrayArg,
    stride: Option<&Bound<'_, PyAny>>,
    padding: Option<&Bound<'_, PyAny>>,
    kernel_dilation: Option<&Bound<'_, PyAny>>,
    input_dilation: Option<&Bound<'_, PyAny>>,
    groups: i32,
    flip: bool,
    stream: Option<StreamArg>,
) -> PyResult<PyArr> {
    let mut options = ops::ConvOptions::new()
        .stride(&ints_or_one(stride, 1)?)
        .kernel_dilation(&ints_or_one(kernel_dilation, 1)?)
        .input_dilation(&ints_or_one(input_dilation, 1)?)
        .groups(groups)
        .flip(flip);
    options = match padding {
        Some(p) => match p.extract::<(Vec<i32>, Vec<i32>)>() {
            Ok((lo, hi)) => options.padding_lo_hi(&lo, &hi),
            Err(_) => options.padding(&ints_or_one(Some(p), 0)?),
        },
        None => options.padding(&[0]),
    };
    out(on(stream, || {
        ops::conv_general(&input.0, &weight.0, &options)
    }))
}

/// The discrete linear convolution of 1-D arrays.
#[pyfunction]
#[pyo3(signature = (a, v, /, mode = "full", *, stream = None))]
pub(crate) fn convolve(
    a: ArrayArg,
    v: ArrayArg,
    mode: &str,
    stream: Option<StreamArg>,
) -> PyResult<PyArr> {
    let mode = match mode {
        "full" => ops::ConvolveMode::Full,
        "valid" => ops::ConvolveMode::Valid,
        "same" => ops::ConvolveMode::Same,
        m => {
            return Err(PyValueError::new_err(format!(
                "[convolve] Invalid mode {m}."
            )));
        }
    };
    out(on(stream, || ops::convolve(&a.0, &v.0, mode)))
}

// ── Types ───────────────────────────────────────────────────────────────────

fn dtype_of(obj: &Bound<'_, PyAny>) -> PyResult<(DType, bool)> {
    if let Ok(a) = obj.cast::<PyArr>() {
        return Ok((a.get().lock().dtype(), false));
    }
    if let Ok(d) = obj.extract::<DtypeArg>() {
        return Ok((d.0, false));
    }
    match crate::convert::operand(obj)? {
        ScalarOrArray::Scalar(s) => Ok((s.default_dtype(), true)),
        ScalarOrArray::Array(a) => Ok((a.dtype(), false)),
    }
}

/// The dtype the arguments promote to.
#[pyfunction]
#[pyo3(signature = (*arrays_and_dtypes))]
pub(crate) fn result_type(
    py: Python<'_>,
    arrays_and_dtypes: &Bound<'_, PyTuple>,
) -> PyResult<Py<crate::dtype::Dtype>> {
    let mut strong = Vec::new();
    let mut weak = Vec::new();
    for x in arrays_and_dtypes.iter() {
        let (d, is_weak) = dtype_of(&x)?;
        if is_weak {
            weak.push(d)
        } else {
            strong.push(d)
        }
    }
    // Python scalars are weak: they only raise the result to a higher kind (an int array
    // with a float scalar gives float32, a float16 array stays float16).
    let rank = |d: DType| match d.category() {
        nuvec::Category::Bool => 0,
        nuvec::Category::Unsigned | nuvec::Category::Signed => 1,
        nuvec::Category::Float => 2,
        nuvec::Category::Complex => 3,
    };
    let mut d = ops::result_type(&strong);
    for w in weak {
        d = match d {
            Some(s) if rank(w) <= rank(s) => Some(s),
            Some(s) => ops::result_type(&[s, w]),
            None => Some(w),
        };
    }
    let d = d.ok_or_else(|| PyValueError::new_err("[result_type] No inputs."))?;
    Ok(crate::dtype::object(py, d))
}

/// Whether ``from_`` promotes to ``to`` without change.
#[pyfunction]
#[pyo3(signature = (from_, to))]
pub(crate) fn can_cast(from_: &Bound<'_, PyAny>, to: DtypeArg) -> PyResult<bool> {
    Ok(ops::can_cast(dtype_of(from_)?.0, to.0))
}

/// Whether ``dtype`` is of ``kind`` (a dtype, a kind name, or a tuple of them).
#[pyfunction]
#[pyo3(signature = (dtype, kind))]
pub(crate) fn isdtype(dtype: DtypeArg, kind: &Bound<'_, PyAny>) -> PyResult<bool> {
    if let Ok(t) = kind.cast::<PyTuple>() {
        for k in t.iter() {
            if isdtype(DtypeArg(dtype.0), &k)? {
                return Ok(true);
            }
        }
        return Ok(false);
    }
    if let Ok(s) = kind.extract::<String>() {
        return Ok(ops::isdtype(dtype.0, &s));
    }
    Ok(kind.extract::<DtypeArg>()?.0 == dtype.0)
}

// ── Evaluation ──────────────────────────────────────────────────────────────

/// The arrays in a tree of lists, tuples and dicts (other leaves are ignored).
pub(crate) fn leaves(obj: &Bound<'_, PyAny>, into: &mut Vec<Array>) -> PyResult<()> {
    if let Ok(a) = obj.cast::<PyArr>() {
        into.push(a.get().array());
    } else if let Ok(l) = obj.cast::<PyList>() {
        for x in l.iter() {
            leaves(&x, into)?;
        }
    } else if let Ok(t) = obj.cast::<PyTuple>() {
        for x in t.iter() {
            leaves(&x, into)?;
        }
    } else if let Ok(d) = obj.cast::<PyDict>() {
        for v in d.values().iter() {
            leaves(&v, into)?;
        }
    }
    Ok(())
}

/// Evaluate arrays and trees of arrays.
#[pyfunction]
#[pyo3(signature = (*args))]
pub(crate) fn eval(py: Python<'_>, args: &Bound<'_, PyTuple>) -> PyResult<()> {
    let mut xs = Vec::new();
    leaves(args.as_any(), &mut xs)?;
    for x in &xs {
        crate::array::check_host(x)?;
    }
    py.detach(|| nuvec::eval(&xs)).map_err(error)
}

/// Start evaluating arrays and trees of arrays, returning at once.
#[pyfunction]
#[pyo3(signature = (*args))]
pub(crate) fn async_eval(py: Python<'_>, args: &Bound<'_, PyTuple>) -> PyResult<()> {
    let mut xs = Vec::new();
    leaves(args.as_any(), &mut xs)?;
    for x in &xs {
        crate::array::check_host(x)?;
    }
    py.detach(|| nuvec::async_eval(&xs)).map_err(error)
}

/// ``inputs`` that depend on ``dependencies``: evaluating them evaluates both.
#[pyfunction]
#[pyo3(signature = (inputs, dependencies))]
pub(crate) fn depends(
    py: Python<'_>,
    inputs: &Bound<'_, PyAny>,
    dependencies: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    let mut deps = Vec::new();
    leaves(dependencies, &mut deps)?;
    if let Ok(a) = inputs.cast::<PyArr>() {
        return Ok(Py::new(py, out(ops::depends(&a.get().array(), &deps))?)?.into_any());
    }
    let mut xs = Vec::new();
    leaves(inputs, &mut xs)?;
    let ys: Vec<Array> = xs.iter().map(|x| ops::depends(x, &deps)).collect();
    Ok(list(py, ys)?.into_any().unbind())
}

// ── Files ───────────────────────────────────────────────────────────────────

fn path_of(file: &Bound<'_, PyAny>) -> PyResult<std::path::PathBuf> {
    let os = file.py().import("os")?;
    os.call_method1("fspath", (file,))?
        .extract()
        .map_err(|_| PyTypeError::new_err("Expected a path."))
}

/// Save one array as a ``.npy`` file.
#[pyfunction]
#[pyo3(signature = (file, arr))]
pub(crate) fn save(py: Python<'_>, file: &Bound<'_, PyAny>, arr: ArrayArg) -> PyResult<()> {
    let mut path = path_of(file)?;
    if path.extension().is_none_or(|e| e != "npy") {
        path.as_mut_os_string().push(".npy");
    }
    py.detach(|| nuvec::io::save_npy(&path, &arr.0))
        .map_err(error)
}

/// Save arrays and string metadata as a ``.safetensors`` file.
#[pyfunction]
#[pyo3(signature = (file, arrays, metadata = None))]
pub(crate) fn save_safetensors(
    py: Python<'_>,
    file: &Bound<'_, PyAny>,
    arrays: std::collections::BTreeMap<String, ArrayArg>,
    metadata: Option<std::collections::BTreeMap<String, String>>,
) -> PyResult<()> {
    let mut path = path_of(file)?;
    if path.extension().is_none_or(|e| e != "safetensors") {
        path.as_mut_os_string().push(".safetensors");
    }
    let entries: Vec<(&str, &Array)> = arrays.iter().map(|(k, v)| (k.as_str(), &v.0)).collect();
    let meta = metadata.unwrap_or_default();
    let meta: Vec<(&str, &str)> = meta.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();
    py.detach(|| nuvec::io::save_safetensors(&path, &entries, &meta))
        .map_err(error)
}

/// Save arrays and metadata as a ``.gguf`` file. Metadata values are strings, lists of
/// strings or arrays (scalars or one-dimensional).
#[pyfunction]
#[pyo3(signature = (file, arrays, metadata = None))]
pub(crate) fn save_gguf(
    py: Python<'_>,
    file: &Bound<'_, PyAny>,
    arrays: &Bound<'_, PyDict>,
    metadata: Option<&Bound<'_, PyDict>>,
) -> PyResult<()> {
    use nuvec::io::GgufValue;
    let mut path = path_of(file)?;
    if path.extension().is_none_or(|e| e != "gguf") {
        path.as_mut_os_string().push(".gguf");
    }
    let arrays: Vec<(String, Array)> = arrays
        .iter()
        .map(|(k, v)| Ok((k.extract()?, v.extract::<ArrayArg>()?.0)))
        .collect::<PyResult<_>>()?;
    let mut meta: Vec<(String, GgufValue)> = Vec::new();
    for (k, v) in metadata.into_iter().flat_map(|m| m.iter()) {
        let value = if let Ok(s) = v.extract::<String>() {
            GgufValue::String(s)
        } else if let Ok(l) = v.cast::<PyList>()
            && let Ok(items) = l
                .iter()
                .map(|x| x.extract::<String>())
                .collect::<PyResult<Vec<_>>>()
        {
            GgufValue::Strings(items)
        } else {
            GgufValue::Array(v.extract::<ArrayArg>().map_err(|_| {
                PyTypeError::new_err(
                    "[save_gguf] Metadata values must be strings, lists of strings or arrays.",
                )
            })?.0)
        };
        meta.push((k.extract()?, value));
    }
    let entries: Vec<(&str, &Array)> = arrays.iter().map(|(k, v)| (k.as_str(), v)).collect();
    let meta: Vec<(&str, &GgufValue)> = meta.iter().map(|(k, v)| (k.as_str(), v)).collect();
    py.detach(|| nuvec::io::save_gguf(&path, &entries, &meta))
        .map_err(error)
}

/// Load a ``.npy`` array, or a ``.safetensors`` or ``.gguf`` dictionary.
#[pyfunction]
#[pyo3(signature = (file, /, format = None, return_metadata = false, *, stream = None))]
pub(crate) fn load(
    py: Python<'_>,
    file: &Bound<'_, PyAny>,
    format: Option<&str>,
    return_metadata: bool,
    stream: Option<StreamArg>,
) -> PyResult<Py<PyAny>> {
    let path = path_of(file)?;
    let format = match format {
        Some(f) => f.to_string(),
        None => path
            .extension()
            .and_then(|e| e.to_str())
            .map(str::to_string)
            .ok_or_else(|| {
                PyValueError::new_err("[load] Could not infer the file format from the extension.")
            })?,
    };
    match format.as_str() {
        "npy" => {
            let a = on(stream, || py.detach(|| nuvec::io::load_npy(&path))).map_err(error)?;
            Ok(Py::new(py, out(a)?)?.into_any())
        }
        "safetensors" => {
            let st = on(stream, || {
                py.detach(|| nuvec::io::load_safetensors_owned(&path, None))
            })
            .map_err(error)?;
            let arrays = PyDict::new(py);
            for (k, v) in st.tensors {
                arrays.set_item(k, out(v)?)?;
            }
            if return_metadata {
                Ok((arrays, st.metadata).into_pyobject(py)?.into_any().unbind())
            } else {
                Ok(arrays.into_any().unbind())
            }
        }
        "gguf" => {
            let file = on(stream, || py.detach(|| nuvec::io::load_gguf(&path))).map_err(error)?;
            let arrays = PyDict::new(py);
            for (k, v) in file.tensors {
                arrays.set_item(k, out(v)?)?;
            }
            if !return_metadata {
                return Ok(arrays.into_any().unbind());
            }
            let meta = PyDict::new(py);
            for (k, v) in file.metadata {
                match v {
                    nuvec::io::GgufValue::Array(a) => meta.set_item(k, out(a)?)?,
                    nuvec::io::GgufValue::String(s) => meta.set_item(k, s)?,
                    nuvec::io::GgufValue::Strings(l) => meta.set_item(k, l)?,
                }
            }
            Ok((arrays, meta).into_pyobject(py)?.into_any().unbind())
        }
        f => Err(PyValueError::new_err(format!(
            "[load] Unsupported format {f}: use npy, safetensors or gguf."
        ))),
    }
}
