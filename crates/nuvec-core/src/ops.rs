//! Array operations as free functions with MLX's names: the mirrors of the [`Array`]
//! methods.
//!
//! Every operation whose first argument is an array is a method, and the method is the
//! canonical, documented form: `x.sum(-1)`, `x.matmul(&w.t())`, `m.select(&a, 0.0)`. This
//! module holds the same operations as free functions with MLX's names and the same
//! parameters (the receiver becomes the first argument), so MLX code ports line by line:
//! `sum(&x, -1)`, `matmul(&x, &w.t())`, `where_(&m, &a, 0.0)`. A few operations exist only
//! here because their first argument is not one array: [`concatenate`], [`stack`],
//! [`where_`] and the constructors ([`zeros`], [`ones`], [`full`], [`arange`]).
//!
//! Operations return [`Array`], never `Result`: invalid arguments give a *failed array*
//! carrying [`crate::Error::Op`] with the operation's name and the caller's source location,
//! and every array computed from it fails with the same error, surfacing at
//! [`Array::check`], [`Array::eval`], [`Array::item`] or [`Array::to_vec`].
//!
//! ```
//! use nuvec_core::{Array, array, ops};
//!
//! let x = array![[1.0, 2.0], [3.0, 4.0]];
//! let a = x.exp().sum(-1);
//! let b = ops::sum(&ops::exp(&x), -1);
//! assert_eq!(a.to_vec::<f32>().unwrap(), b.to_vec::<f32>().unwrap());
//! ```

// The implementation functions behind the public operations (they return `Result`).
mod compose;
pub(crate) mod imp;
mod shape;

pub use shape::{
    DTypeCategory, Norm, PadMode, Unique, as_strided, atleast_1d, atleast_2d, atleast_3d, bartlett,
    blackman, broadcast_arrays, can_cast, diag, diagonal, diff, diff_with, einsum, einsum_path,
    empty, empty_like, eye, flatten, flip, hamming, hanning, identity, inner, isdtype, issubdtype,
    kron, linspace, matrix_norm, matrix_transpose, median, meshgrid, moveaxis, outer, pad,
    result_type, roll, searchsorted, swapaxes, tensordot, tensordot_n, tile, trace, tri, tril,
    triu, unflatten, unique, unstack, vecdot,
};

pub use compose::{
    CloseOptions, NanToNum, acos, acosh, allclose, array_equal, asin, asinh, atan, atan2, atanh,
    bitwise_left_shift, bitwise_right_shift, clip, conj, count_nonzero, degrees, divmod,
    flatnonzero, imag, isclose, isfinite, isinf, isnan, isneginf, isposinf, logical_and,
    logical_not, logical_or, logical_xor, minmax, nan_to_num, positive, radians, real, reciprocal,
    signbit, square, trunc,
};

use std::panic::Location;

use smallvec::SmallVec;

use crate::axes::{self, Axes, AxesSpec, Axis, IntoShape, ScanOptions, VarOptions};
use crate::primitive::{BinaryOp, ScatterReduce};
use crate::scalar::{Scalar, ScalarOrArray, resolve};
use crate::{
    Array, Category, DType, Error, GatherQmm, Quant, QuantMode, Quantized, Result, at_least_float,
};

// ── Helpers ─────────────────────────────────────────────────────────────────

/// Axes in the `isize` form of the implementation functions.
fn isize_axes(axes: &[usize]) -> SmallVec<[isize; 4]> {
    axes.iter().map(|&a| a as isize).collect()
}

/// A weak operand as an array next to `like` (its dtype adapts).
fn operand(value: ScalarOrArray, like: DType) -> Result<Array> {
    value.into_array(Some(like))
}

/// The arrays among two operands, for failure reporting.
fn arrays_of<'a>(a: &'a ScalarOrArray, b: &'a ScalarOrArray) -> SmallVec<[&'a Array; 2]> {
    [a, b]
        .into_iter()
        .filter_map(|x| match x {
            ScalarOrArray::Array(a) => Some(a),
            ScalarOrArray::Scalar(_) => None,
        })
        .collect()
}

#[inline]
fn binary_op(
    name: &'static str,
    at: &'static Location<'static>,
    op: BinaryOp,
    a: ScalarOrArray,
    b: ScalarOrArray,
) -> Array {
    match (a, b) {
        (ScalarOrArray::Array(a), ScalarOrArray::Array(b)) => {
            Array::sticky(name, at, &[&a, &b], || imp::binary(op, &a, &b))
        }
        (a, b) => {
            let ins = arrays_of(&a, &b);
            Array::sticky(name, at, &ins, || {
                let (x, y) = resolve(a.clone(), b.clone())?;
                imp::binary(op, &x, &y)
            })
        }
    }
}

// ── Element-wise binary ─────────────────────────────────────────────────────

macro_rules! binary_ops {
    ($($name:ident => $op:ident),* $(,)?) => {$(
        #[doc = concat!("Element-wise `", stringify!($name), "`; see [`Array::", stringify!($name), "`]. Either operand may be a weak Rust number.")]
        #[track_caller]
        pub fn $name(a: impl Into<ScalarOrArray>, b: impl Into<ScalarOrArray>) -> Array {
            binary_op(stringify!($name), Location::caller(), BinaryOp::$op, a.into(), b.into())
        }
    )*};
}

binary_ops! {
    add => Add,
    subtract => Subtract,
    multiply => Multiply,
    divide => Divide,
    maximum => Maximum,
    minimum => Minimum,
    logaddexp => LogAddExp,
    floor_divide => FloorDivide,
    power => Power,
    equal => Equal,
    not_equal => NotEqual,
    less => Less,
    less_equal => LessEqual,
    greater => Greater,
    greater_equal => GreaterEqual,
    arctan2 => ArcTan2,
    remainder => Remainder,
    bitwise_and => BitwiseAnd,
    bitwise_or => BitwiseOr,
    bitwise_xor => BitwiseXor,
    left_shift => LeftShift,
    right_shift => RightShift,
}

// ── Element-wise unary ──────────────────────────────────────────────────────

macro_rules! unary_ops {
    ($($name:ident),* $(,)?) => {$(
        #[doc = concat!("Element-wise `", stringify!($name), "`; see [`Array::", stringify!($name), "`].")]
        #[track_caller]
        pub fn $name(a: &Array) -> Array {
            Array::sticky(stringify!($name), Location::caller(), &[a], || imp::$name(a))
        }
    )*};
}

unary_ops!(
    negative,
    abs,
    exp,
    log,
    sqrt,
    sin,
    cos,
    tanh,
    sigmoid,
    erfinv,
    erf,
    expm1,
    log1p,
    log2,
    log10,
    tan,
    sinh,
    cosh,
    arccos,
    arccosh,
    arcsin,
    arcsinh,
    arctan,
    arctanh,
    rsqrt,
    floor,
    ceil,
    bitwise_invert,
    sign,
    conjugate,
    stop_gradient,
    contiguous,
    copy
);

/// Element-wise rounding to `decimals` decimal places, ties to even (MLX's `round`:
/// `round(a · 10^d) · 10^−d` in `a`'s dtype for `d ≠ 0`). Integers change only with negative
/// `decimals`, which round them in float32.
///
/// ```
/// use nuvec_core::{array, ops};
///
/// assert_eq!(ops::round(&array![0.5f32, 1.5, 2.5, -0.5], 0).to_vec::<f32>().unwrap(), [0.0, 2.0, 2.0, -0.0]);
/// assert_eq!(ops::round(&array![1.2345f32], 2).to_vec::<f32>().unwrap(), [1.23]);
/// ```
#[track_caller]
pub fn round(a: &Array, decimals: i32) -> Array {
    Array::sticky("round", Location::caller(), &[a], || {
        let float = matches!(a.dtype().category(), Category::Float);
        if decimals == 0 || (decimals > 0 && !float) {
            return imp::round(a);
        }
        let x = imp::astype(a, crate::at_least_float(a.dtype()))?;
        let rounded = imp::round(&imp::multiply(&x, 10f64.powi(decimals))?)?;
        imp::astype(&imp::multiply(&rounded, 10f64.powi(-decimals))?, a.dtype())
    })
}

/// `x`, evaluated only after `deps` (MLX's `depends`): evaluating the result evaluates the
/// dependencies first, without using their values. Its gradient goes to `x`.
///
/// ```
/// use nuvec_core::{array, ops};
///
/// let x = array![1.0, 2.0];
/// let side = array![3.0];
/// assert_eq!(ops::depends(&x, &[side]).to_vec::<f32>().unwrap(), [1.0, 2.0]);
/// ```
#[track_caller]
pub fn depends(x: &Array, deps: &[Array]) -> Array {
    let mut ins: SmallVec<[&Array; 4]> = SmallVec::new();
    ins.push(x);
    ins.extend(deps.iter());
    Array::sticky("depends", Location::caller(), &ins, || {
        crate::primitive::depends(x, deps)
    })
}

/// Element-wise selection: `a` where `condition` is true, else `b` (MLX's `where`); see
/// [`Array::select`]. Any operand may be a weak Rust number.
#[track_caller]
pub fn where_(
    condition: impl Into<ScalarOrArray>,
    a: impl Into<ScalarOrArray>,
    b: impl Into<ScalarOrArray>,
) -> Array {
    let (condition, a, b) = (condition.into(), a.into(), b.into());
    let mut ins: SmallVec<[&Array; 3]> = SmallVec::new();
    for x in [&condition, &a, &b] {
        if let ScalarOrArray::Array(x) = x {
            ins.push(x);
        }
    }
    Array::sticky("where", Location::caller(), &ins, || {
        let (a, b) = resolve(a.clone(), b.clone())?;
        let condition = condition.clone().into_array(None)?;
        imp::where_(condition, a, b)
    })
}

/// The elements converted to `dtype`; see [`Array::astype`].
#[track_caller]
pub fn astype(a: &Array, dtype: DType) -> Array {
    Array::sticky("astype", Location::caller(), &[a], || imp::astype(a, dtype))
}

/// Matrix product; see [`Array::matmul`].
#[track_caller]
pub fn matmul(a: &Array, b: &Array) -> Array {
    Array::sticky("matmul", Location::caller(), &[a, b], || imp::matmul(a, b))
}

/// `alpha · (a @ b) + beta · c`; see [`Array::addmm`].
#[track_caller]
pub fn addmm(c: &Array, a: &Array, b: &Array, alpha: f32, beta: f32) -> Array {
    Array::sticky("addmm", Location::caller(), &[c, a, b], || {
        imp::addmm(c, a, b, alpha, beta)
    })
}

// ── Reductions ──────────────────────────────────────────────────────────────

#[derive(Clone, Copy)]
enum Reduce {
    Sum,
    Prod,
    Max,
    Min,
    All,
    Any,
    Mean,
    LogSumExp,
    Var(i32),
    Std(i32),
}

impl Reduce {
    fn name(self) -> &'static str {
        match self {
            Self::Sum => "sum",
            Self::Prod => "prod",
            Self::Max => "max",
            Self::Min => "min",
            Self::All => "all",
            Self::Any => "any",
            Self::Mean => "mean",
            Self::LogSumExp => "logsumexp",
            Self::Var(_) => "var",
            Self::Std(_) => "std",
        }
    }
}

/// The body of every reduction (non-generic: the public functions only convert their
/// arguments).
fn reduce_op(
    at: &'static Location<'static>,
    a: &Array,
    axes: AxesSpec,
    keepdims: bool,
    op: Reduce,
) -> Array {
    Array::sticky(op.name(), at, &[a], || reduce(a, &axes, keepdims, op))
}

fn reduce(a: &Array, axes: &AxesSpec, keepdims: bool, op: Reduce) -> Result<Array> {
    let axes = axes.sorted(a.ndim())?;
    let list = isize_axes(&axes);
    if axes.is_empty() {
        // No axis is reduced (MLX C++'s `sum(a, {})`).
        return match op {
            Reduce::Sum | Reduce::Prod | Reduce::Max | Reduce::Min => Ok(a.clone()),
            Reduce::All | Reduce::Any => imp::astype(a, DType::Bool),
            Reduce::Mean => imp::astype(a, at_least_float(a.dtype())),
            Reduce::LogSumExp => logsumexp_none(a),
            Reduce::Var(ddof) => variance(a, &axes, keepdims, ddof),
            Reduce::Std(ddof) => imp::sqrt(&variance(a, &axes, keepdims, ddof)?),
        };
    }
    match op {
        Reduce::Sum => imp::sum(a, &list, keepdims),
        Reduce::Prod => imp::prod(a, &list, keepdims),
        Reduce::Max => imp::max(a, &list, keepdims),
        Reduce::Min => imp::min(a, &list, keepdims),
        Reduce::All => imp::all(a, &list, keepdims),
        Reduce::Any => imp::any(a, &list, keepdims),
        Reduce::Mean => imp::mean(a, &list, keepdims),
        Reduce::LogSumExp => imp::logsumexp(a, &list, keepdims),
        Reduce::Var(ddof) => variance(a, &axes, keepdims, ddof),
        Reduce::Std(ddof) => imp::sqrt(&variance(a, &axes, keepdims, ddof)?),
    }
}

/// `log(exp(a))` element-wise, as MLX's `logsumexp` over no axes: `a`, with the same
/// handling of infinities.
fn logsumexp_none(a: &Array) -> Result<Array> {
    let a = imp::astype(a, at_least_float(a.dtype()))?;
    let maxval = imp::stop_gradient(&a)?;
    let out = imp::log(&imp::exp(&imp::subtract(&a, &maxval)?)?)?;
    let out = imp::add(&out, &maxval)?;
    imp::where_(
        imp::equal(&imp::abs(&maxval)?, f64::INFINITY)?,
        &maxval,
        &out,
    )
}

/// The mean over `axes` (sorted; empty = none) of a floating-point `a`.
fn mean_over(a: &Array, axes: &[usize], keepdims: bool) -> Result<Array> {
    if axes.is_empty() {
        return Ok(a.clone());
    }
    imp::mean(a, &isize_axes(axes), keepdims)
}

/// The variance over `axes`, in at least float32 (the input is converted first, so integers
/// never wrap): `mean((a − mean(a))²)`, scaled by `n / max(n − ddof, 0)` when `ddof` is not 0.
fn variance(a: &Array, axes: &[usize], keepdims: bool, ddof: i32) -> Result<Array> {
    let dtype = at_least_float(a.dtype());
    let a = imp::astype(a, dtype)?;
    // Two passes, `mean((a − mean(a))²)`: no cancellation for large means.
    let mu = if axes.is_empty() {
        a.clone()
    } else {
        imp::mean(&a, &isize_axes(axes), true)?
    };
    let d = imp::subtract(&a, &mu)?;
    // The squared distance from the mean: a real number, also for complex ones.
    let (square, dtype) = match dtype {
        DType::Complex64 => (imp::multiply(&d, &imp::conjugate(&d)?)?, DType::F32),
        _ => (imp::multiply(&d, &d)?, dtype),
    };
    let v = mean_over(&imp::astype(&square, dtype)?, axes, keepdims)?;
    if ddof == 0 {
        return Ok(v);
    }
    let n = imp::number_of_elements(&a, axes, false, dtype)?;
    let rest = imp::maximum(&imp::subtract(&n, f64::from(ddof))?, 0.0)?;
    imp::multiply(&v, &imp::divide(&n, &rest)?)
}

macro_rules! reductions {
    ($($name:ident, $keep:ident => $op:expr, $doc:literal;)*) => {$(
        #[doc = concat!($doc, " over `axes`; see [`Array::", stringify!($name), "`].")]
        #[track_caller]
        pub fn $name(a: &Array, axes: impl Axes) -> Array {
            reduce_op(Location::caller(), a, axes.axes_spec(), false, $op)
        }
        #[doc = concat!($doc, " over `axes`, keeping them as size-1 dimensions; see [`Array::", stringify!($keep), "`].")]
        #[track_caller]
        pub fn $keep(a: &Array, axes: impl Axes) -> Array {
            reduce_op(Location::caller(), a, axes.axes_spec(), true, $op)
        }
    )*};
}

reductions! {
    sum, sum_keepdims => Reduce::Sum, "The sum";
    prod, prod_keepdims => Reduce::Prod, "The product";
    max, max_keepdims => Reduce::Max, "The maximum";
    min, min_keepdims => Reduce::Min, "The minimum";
    all, all_keepdims => Reduce::All, "Whether every element is non-zero";
    any, any_keepdims => Reduce::Any, "Whether any element is non-zero";
    mean, mean_keepdims => Reduce::Mean, "The mean";
    logsumexp, logsumexp_keepdims => Reduce::LogSumExp, "`log(sum(exp(a)))`, computed stably,";
    var, var_keepdims => Reduce::Var(0), "The variance";
    std, std_keepdims => Reduce::Std(0), "The standard deviation";
}

/// The variance over `axes` with [`VarOptions`]; see [`Array::var_with`].
#[track_caller]
pub fn var_with(a: &Array, axes: impl Axes, options: VarOptions) -> Array {
    reduce_op(
        Location::caller(),
        a,
        axes.axes_spec(),
        options.keepdims,
        Reduce::Var(options.ddof),
    )
}

/// The standard deviation over `axes` with [`VarOptions`]; see [`Array::std_with`].
#[track_caller]
pub fn std_with(a: &Array, axes: impl Axes, options: VarOptions) -> Array {
    reduce_op(
        Location::caller(),
        a,
        axes.axes_spec(),
        options.keepdims,
        Reduce::Std(options.ddof),
    )
}

fn arg_reduce_op(
    at: &'static Location<'static>,
    a: &Array,
    axis: Option<i64>,
    keepdims: bool,
    max: bool,
) -> Array {
    let name = if max { "argmax" } else { "argmin" };
    Array::sticky(name, at, &[a], || {
        let axis = axes::one_axis(axis, a.ndim())?.map(|d| d as isize);
        if max {
            imp::argmax(a, axis, keepdims)
        } else {
            imp::argmin(a, axis, keepdims)
        }
    })
}

/// Indices (uint32) of the maxima along one axis (`..`: the flattened array); see
/// [`Array::argmax`].
#[track_caller]
pub fn argmax(a: &Array, axis: impl Axis) -> Array {
    arg_reduce_op(Location::caller(), a, axis.axis_spec(), false, true)
}

/// [`argmax`] keeping the reduced axis; see [`Array::argmax_keepdims`].
#[track_caller]
pub fn argmax_keepdims(a: &Array, axis: impl Axis) -> Array {
    arg_reduce_op(Location::caller(), a, axis.axis_spec(), true, true)
}

/// Indices (uint32) of the minima along one axis (`..`: the flattened array); see
/// [`Array::argmin`].
#[track_caller]
pub fn argmin(a: &Array, axis: impl Axis) -> Array {
    arg_reduce_op(Location::caller(), a, axis.axis_spec(), false, false)
}

/// [`argmin`] keeping the reduced axis; see [`Array::argmin_keepdims`].
#[track_caller]
pub fn argmin_keepdims(a: &Array, axis: impl Axis) -> Array {
    arg_reduce_op(Location::caller(), a, axis.axis_spec(), true, false)
}

fn softmax_op(at: &'static Location<'static>, a: &Array, spec: AxesSpec, precise: bool) -> Array {
    Array::sticky("softmax", at, &[a], || {
        let axes = spec.sorted(a.ndim())?;
        if axes.is_empty() {
            // Over no axes: every element is its own group (1, or NaN where `a` is not
            // finite), as MLX.
            let a = imp::astype(a, at_least_float(a.dtype()))?;
            let ex = imp::exp(&imp::subtract(&a, &imp::stop_gradient(&a)?)?)?;
            return imp::divide(&ex, &ex);
        }
        imp::softmax(a, &isize_axes(&axes), precise)
    })
}

/// `exp(a) / sum(exp(a))` over `axes`; see [`Array::softmax`].
#[track_caller]
pub fn softmax(a: &Array, axes: impl Axes) -> Array {
    softmax_op(Location::caller(), a, axes.axes_spec(), false)
}

/// [`softmax`] accumulated in float32 (MLX's `precise=True`); see
/// [`Array::softmax_precise`].
#[track_caller]
pub fn softmax_precise(a: &Array, axes: impl Axes) -> Array {
    softmax_op(Location::caller(), a, axes.axes_spec(), true)
}

// ── Scans and sorting ───────────────────────────────────────────────────────

type ScanImpl = fn(&Array, Option<isize>, bool, bool) -> Result<Array>;

fn scan_op(
    name: &'static str,
    at: &'static Location<'static>,
    a: &Array,
    axis: Option<i64>,
    options: ScanOptions,
    f: ScanImpl,
) -> Array {
    Array::sticky(name, at, &[a], || {
        let axis = axes::one_axis(axis, a.ndim())?.map(|d| d as isize);
        f(a, axis, options.reverse, !options.exclusive)
    })
}

macro_rules! scans {
    ($($name:ident, $with:ident => $imp:path, $doc:literal;)*) => {$(
        #[doc = concat!($doc, " along one axis (`..`: the flattened array); see [`Array::", stringify!($name), "`].")]
        #[track_caller]
        pub fn $name(a: &Array, axis: impl Axis) -> Array {
            scan_op(stringify!($name), Location::caller(), a, axis.axis_spec(), ScanOptions::default(), $imp)
        }
        #[doc = concat!($doc, " with [`ScanOptions`]; see [`Array::", stringify!($with), "`].")]
        #[track_caller]
        pub fn $with(a: &Array, axis: impl Axis, options: ScanOptions) -> Array {
            scan_op(stringify!($name), Location::caller(), a, axis.axis_spec(), options, $imp)
        }
    )*};
}

scans! {
    cumsum, cumsum_with => crate::sorting::cumsum, "The cumulative sum";
    cumprod, cumprod_with => crate::sorting::cumprod, "The cumulative product";
    cummax, cummax_with => crate::sorting::cummax, "The running maximum";
    cummin, cummin_with => crate::sorting::cummin, "The running minimum";
    logcumsumexp, logcumsumexp_with => crate::sorting::logcumsumexp, "The running `log(Σ exp)`";
}

#[derive(Clone, Copy)]
enum Sorting {
    Sort,
    ArgSort,
    Partition(i32),
    ArgPartition(i32),
    TopK(i32),
}

fn sorting_op(at: &'static Location<'static>, a: &Array, axis: Option<i64>, op: Sorting) -> Array {
    let name = match op {
        Sorting::Sort => "sort",
        Sorting::ArgSort => "argsort",
        Sorting::Partition(_) => "partition",
        Sorting::ArgPartition(_) => "argpartition",
        Sorting::TopK(_) => "topk",
    };
    Array::sticky(name, at, &[a], || {
        let axis = axes::one_axis(axis, a.ndim())?.map(|d| d as isize);
        match op {
            Sorting::Sort => crate::sorting::sort(a, axis),
            Sorting::ArgSort => crate::sorting::argsort(a, axis),
            Sorting::Partition(kth) => crate::sorting::partition(a, kth as isize, axis),
            Sorting::ArgPartition(kth) => crate::sorting::argpartition(a, kth as isize, axis),
            Sorting::TopK(k) => {
                let k = usize::try_from(k).map_err(|_| {
                    Error::InvalidArgument(format!("topk: k must not be negative, got {k}"))
                })?;
                crate::sorting::topk(a, k, axis)
            }
        }
    })
}

/// The array sorted along one axis; see [`Array::sort`].
#[track_caller]
pub fn sort(a: &Array, axis: impl Axis) -> Array {
    sorting_op(Location::caller(), a, axis.axis_spec(), Sorting::Sort)
}

/// The indices (uint32) that sort the array along one axis; see [`Array::argsort`].
#[track_caller]
pub fn argsort(a: &Array, axis: impl Axis) -> Array {
    sorting_op(Location::caller(), a, axis.axis_spec(), Sorting::ArgSort)
}

/// The array partitioned around position `kth` along one axis; see [`Array::partition`].
#[track_caller]
pub fn partition(a: &Array, kth: i32, axis: impl Axis) -> Array {
    sorting_op(
        Location::caller(),
        a,
        axis.axis_spec(),
        Sorting::Partition(kth),
    )
}

/// The indices (uint32) that partition the array; see [`Array::argpartition`].
#[track_caller]
pub fn argpartition(a: &Array, kth: i32, axis: impl Axis) -> Array {
    sorting_op(
        Location::caller(),
        a,
        axis.axis_spec(),
        Sorting::ArgPartition(kth),
    )
}

/// The `k` largest elements along one axis; see [`Array::topk`].
#[track_caller]
pub fn topk(a: &Array, k: i32, axis: impl Axis) -> Array {
    sorting_op(Location::caller(), a, axis.axis_spec(), Sorting::TopK(k))
}

// ── Shapes and views ────────────────────────────────────────────────────────

fn reshape_op(at: &'static Location<'static>, a: &Array, spec: &[i64]) -> Array {
    Array::sticky("reshape", at, &[a], || {
        imp::reshape_to(a, axes::reshape_dims(spec, a.size())?)
    })
}

/// The same elements in another shape (one `-1` inferred); see [`Array::reshape`].
#[track_caller]
pub fn reshape(a: &Array, shape: impl IntoShape) -> Array {
    reshape_op(Location::caller(), a, &shape.shape_spec())
}

fn transpose_op(at: &'static Location<'static>, a: &Array, spec: AxesSpec) -> Array {
    Array::sticky("transpose", at, &[a], || {
        let perm: SmallVec<[usize; 4]> = match spec {
            AxesSpec::All => (0..a.ndim()).rev().collect(),
            _ => spec.list(a.ndim())?,
        };
        if perm.len() != a.ndim() {
            return Err(Error::InvalidArgument(format!(
                "transpose: {} axes for an array of {} dimensions",
                perm.len(),
                a.ndim()
            )));
        }
        imp::transpose(a, &perm)
    })
}

/// The axes reordered (`..`: reversed); see [`Array::transpose`].
#[track_caller]
pub fn transpose(a: &Array, axes: impl Axes) -> Array {
    transpose_op(Location::caller(), a, axes.axes_spec())
}

fn broadcast_op(at: &'static Location<'static>, a: &Array, spec: &[i64]) -> Array {
    Array::sticky("broadcast_to", at, &[a], || {
        imp::broadcast_to(a, &axes::dims(spec)?)
    })
}

/// The array broadcast to `shape`; see [`Array::broadcast_to`].
#[track_caller]
pub fn broadcast_to(a: &Array, shape: impl IntoShape) -> Array {
    broadcast_op(Location::caller(), a, &shape.shape_spec())
}

fn expand_dims_op(at: &'static Location<'static>, a: &Array, spec: AxesSpec) -> Array {
    Array::sticky("expand_dims", at, &[a], || {
        let AxesSpec::List(list) = &spec else {
            return Err(Error::InvalidArgument(
                "expand_dims: the new axes must be listed".into(),
            ));
        };
        let out_ndim = a.ndim() + list.len();
        imp::expand_dims_at(a, spec.sorted(out_ndim)?.to_vec())
    })
}

/// Size-1 dimensions inserted at `axes` (positions in the result); see
/// [`Array::expand_dims`].
#[track_caller]
pub fn expand_dims(a: &Array, axes: impl Axes) -> Array {
    expand_dims_op(Location::caller(), a, axes.axes_spec())
}

fn squeeze_op(at: &'static Location<'static>, a: &Array, spec: AxesSpec) -> Array {
    Array::sticky("squeeze", at, &[a], || {
        if spec == AxesSpec::All {
            return imp::squeeze(a, &[]);
        }
        let list = spec.list(a.ndim())?;
        if list.is_empty() {
            return Ok(a.clone());
        }
        imp::squeeze(a, &isize_axes(&list))
    })
}

/// Size-1 dimensions removed (`..`: all of them); see [`Array::squeeze`].
#[track_caller]
pub fn squeeze(a: &Array, axes: impl Axes) -> Array {
    squeeze_op(Location::caller(), a, axes.axes_spec())
}

fn repeat_op(at: &'static Location<'static>, a: &Array, repeats: i32, axis: Option<i64>) -> Array {
    Array::sticky("repeat", at, &[a], || {
        let repeats = usize::try_from(repeats).map_err(|_| {
            Error::InvalidArgument(format!(
                "repeat: repeats must not be negative, got {repeats}"
            ))
        })?;
        imp::repeat(
            a,
            repeats,
            axes::one_axis(axis, a.ndim())?.map(|d| d as isize),
        )
    })
}

/// Each element repeated `repeats` times along one axis; see [`Array::repeat`].
#[track_caller]
pub fn repeat(a: &Array, repeats: i32, axis: impl Axis) -> Array {
    repeat_op(Location::caller(), a, repeats, axis.axis_spec())
}

fn split_op(
    at: &'static Location<'static>,
    a: &Array,
    parts: i32,
    axis: Option<i64>,
) -> Vec<Array> {
    let count = usize::try_from(parts).unwrap_or(0).max(1);
    Array::sticky_vec("split", at, &[a], count, || {
        let parts = usize::try_from(parts).map_err(|_| {
            Error::InvalidArgument(format!("split: parts must not be negative, got {parts}"))
        })?;
        crate::indexing::split(a, parts, axes::given_axis(axis, a.ndim())?)
    })
}

/// The array split into `parts` equal parts along `axis`; see [`Array::split`].
#[track_caller]
pub fn split(a: &Array, parts: i32, axis: impl Axis) -> Vec<Array> {
    split_op(Location::caller(), a, parts, axis.axis_spec())
}

fn split_at_op(
    at: &'static Location<'static>,
    a: &Array,
    indices: &[i32],
    axis: Option<i64>,
) -> Vec<Array> {
    Array::sticky_vec("split", at, &[a], indices.len() + 1, || {
        let axis = axes::given_axis(axis, a.ndim())?;
        let n = a.dims()[crate::view::normalize_axis(axis, a.ndim())?] as i64;
        // Negative positions count from the end, as in a slice.
        let at = |&i: &i32| match i64::from(i) {
            i if i < 0 => (i + n).max(0) as usize,
            i => i as usize,
        };
        let indices: Vec<usize> = indices.iter().map(at).collect();
        crate::indexing::split_at(a, &indices, axis)
    })
}

/// The array split before each of `indices` along `axis`; see [`Array::split_at`].
#[track_caller]
pub fn split_at(a: &Array, indices: &[i32], axis: impl Axis) -> Vec<Array> {
    split_at_op(Location::caller(), a, indices, axis.axis_spec())
}

/// The array split into `N` equal parts along `axis`; see [`Array::split_n`].
#[track_caller]
pub fn split_n<const N: usize>(a: &Array, axis: impl Axis) -> [Array; N] {
    let parts = split_op(
        Location::caller(),
        a,
        i32::try_from(N).unwrap_or(i32::MAX),
        axis.axis_spec(),
    );
    parts
        .try_into()
        .unwrap_or_else(|v: Vec<Array>| std::array::from_fn(|i| v[i % v.len()].clone()))
}

fn join_op(
    name: &'static str,
    at: &'static Location<'static>,
    arrays: &[Array],
    axis: Option<i64>,
) -> Array {
    let ins: SmallVec<[&Array; 4]> = arrays.iter().collect();
    Array::sticky(name, at, &ins, || {
        let ndim = arrays.first().map_or(0, Array::ndim);
        let axis = axes::given_axis(axis, ndim)?;
        if name == "stack" {
            crate::indexing::stack(arrays, axis)
        } else {
            crate::indexing::concatenate(arrays, axis)
        }
    })
}

/// `arrays` joined along `axis` (MLX's `concatenate`); dtypes are promoted.
///
/// ```
/// use nuvec_core::{array, ops::concatenate};
///
/// let c = concatenate(&[array![[1.0, 2.0]], array![[3.0, 4.0]]], 0);
/// assert_eq!(c.shape(), [2, 2]);
/// ```
#[doc(alias = "concat")]
#[track_caller]
pub fn concatenate(arrays: &[Array], axis: impl Axis) -> Array {
    join_op("concatenate", Location::caller(), arrays, axis.axis_spec())
}

/// `arrays` (one shape) stacked along a new axis `axis` (MLX's `stack`).
///
/// ```
/// use nuvec_core::{array, ops::stack};
///
/// assert_eq!(stack(&[array![1, 2], array![3, 4]], -1).shape(), [2, 2]);
/// ```
#[track_caller]
pub fn stack(arrays: &[Array], axis: impl Axis) -> Array {
    join_op("stack", Location::caller(), arrays, axis.axis_spec())
}

// ── Gathers and scatters ────────────────────────────────────────────────────

fn take_op(at: &'static Location<'static>, a: &Array, indices: &Array, axis: Option<i64>) -> Array {
    Array::sticky("take", at, &[a, indices], || {
        crate::indexing::take(
            a,
            indices,
            axes::one_axis(axis, a.ndim())?.map(|d| d as isize),
        )
    })
}

/// The elements at `indices` along one axis (`..`: the flattened array); see
/// [`Array::take`].
#[track_caller]
pub fn take(a: &Array, indices: &Array, axis: impl Axis) -> Array {
    take_op(Location::caller(), a, indices, axis.axis_spec())
}

fn take_along_op(
    at: &'static Location<'static>,
    a: &Array,
    indices: &Array,
    axis: Option<i64>,
) -> Array {
    Array::sticky("take_along_axis", at, &[a, indices], || {
        crate::indexing::take_along_axis(a, indices, axes::given_axis(axis, a.ndim())?)
    })
}

/// The elements at `indices` along `axis`; see [`Array::take_along_axis`].
#[track_caller]
pub fn take_along_axis(a: &Array, indices: &Array, axis: impl Axis) -> Array {
    take_along_op(Location::caller(), a, indices, axis.axis_spec())
}

fn scatter_op(
    at: &'static Location<'static>,
    a: &Array,
    indices: &Array,
    values: ScalarOrArray,
    axis: Option<i64>,
    reduce: ScatterReduce,
) -> Array {
    let name = reduce.name();
    let mut ins: SmallVec<[&Array; 3]> = SmallVec::from_slice(&[a, indices]);
    if let ScalarOrArray::Array(v) = &values {
        ins.push(v);
    }
    Array::sticky(name, at, &ins, || {
        let values = operand(values.clone(), a.dtype())?;
        let axis = axes::given_axis(axis, a.ndim())?;
        crate::indexing::scatter(a, indices, &values, axis, reduce)
    })
}

/// A copy with `values` placed at `indices` along `axis`; see [`Array::put_along_axis`].
#[track_caller]
pub fn put_along_axis(
    a: &Array,
    indices: &Array,
    values: impl Into<ScalarOrArray>,
    axis: impl Axis,
) -> Array {
    scatter_op(
        Location::caller(),
        a,
        indices,
        values.into(),
        axis.axis_spec(),
        ScatterReduce::None,
    )
}

/// A copy with `values` added at `indices` along `axis` (repeated indices accumulate); see
/// [`Array::scatter_add_along_axis`].
#[track_caller]
pub fn scatter_add_along_axis(
    a: &Array,
    indices: &Array,
    values: impl Into<ScalarOrArray>,
    axis: impl Axis,
) -> Array {
    scatter_op(
        Location::caller(),
        a,
        indices,
        values.into(),
        axis.axis_spec(),
        ScatterReduce::Sum,
    )
}

/// A copy with `values` combined by `reduce` at `indices` along `axis`: replaced, added,
/// multiplied, or the larger or smaller kept, with repeated indices accumulating (except
/// for [`ScatterReduce::None`], where one of the values wins).
///
/// ```
/// use nuvec_core::{ScatterReduce, array, ops};
///
/// let a = array![1, 1, 1];
/// let b = ops::scatter_along_axis(&a, &array![0, 0, 2], &array![2, 3, 7], 0, ScatterReduce::Prod);
/// assert_eq!(b.to_vec::<i32>().unwrap(), [6, 1, 7]);
/// ```
#[track_caller]
pub fn scatter_along_axis(
    a: &Array,
    indices: &Array,
    values: impl Into<ScalarOrArray>,
    axis: impl Axis,
    reduce: ScatterReduce,
) -> Array {
    scatter_op(
        Location::caller(),
        a,
        indices,
        values.into(),
        axis.axis_spec(),
        reduce,
    )
}

/// A copy of `a` with the region at `index` replaced by `update`; see
/// [`Array::slice_update`].
#[track_caller]
pub fn slice_update(a: &Array, update: &Array, index: impl crate::ArrayIndex) -> Array {
    a.slice_update(update, index)
}

// ── Quantization and convolution ────────────────────────────────────────────

/// `w` quantized along its last axis; see [`Array::quantize`].
#[track_caller]
pub fn quantize(w: &Array, quant: impl Into<Quant>) -> Quantized {
    quantize_impl(w, quant.into(), None, Location::caller())
}

/// `w` quantized to NVFP4 with a float32 global scale (one value): the scales are relative
/// to `global_scale / (448 · 6)`, as MLX's `quantize(..., global_scale=)`. The result carries
/// the global scale.
#[track_caller]
pub fn quantize_scaled(w: &Array, global_scale: &Array) -> Quantized {
    quantize_impl(
        w,
        Quant::new(QuantMode::Nvfp4),
        Some(global_scale),
        Location::caller(),
    )
}

fn quantize_impl(
    w: &Array,
    quant: Quant,
    global_scale: Option<&Array>,
    at: &'static Location<'static>,
) -> Quantized {
    let affine = quant.mode == QuantMode::Affine;
    let mut ins: SmallVec<[&Array; 2]> = SmallVec::from_slice(&[w]);
    ins.extend(global_scale);
    let mut out = Array::sticky_vec("quantize", at, &ins, 2 + usize::from(affine), || {
        let (q, s, b) = crate::quantized::quantize(w, quant, global_scale)?;
        let mut out = vec![q, s];
        out.extend(b);
        Ok(out)
    });
    let biases = affine.then(|| out.pop().expect("biases"));
    let scales = out.pop().expect("scales");
    Quantized {
        weight: out.pop().expect("codes"),
        scales,
        biases,
        global_scale: global_scale.cloned(),
        quant,
    }
}

/// The weights of [`quantize`] restored, in `dtype` (default: the scales' dtype for affine,
/// bfloat16 for the floating-point modes); MLX's `dequantize`. See also
/// [`Quantized::dequantize`].
#[track_caller]
pub fn dequantize(w: &Quantized, dtype: impl Into<Option<DType>>) -> Array {
    let dtype = dtype.into();
    let ins: SmallVec<[&Array; 3]> = w.arrays().collect();
    Array::sticky("dequantize", Location::caller(), &ins, || {
        crate::quantized::dequantize(
            &w.weight,
            &w.scales,
            w.biases.as_ref(),
            w.quant,
            dtype,
            w.global_scale.as_ref(),
        )
    })
}

/// `x · dequantize(w)ᵀ` (or without the transpose); see [`Array::quantized_matmul`].
#[track_caller]
pub fn quantized_matmul(x: &Array, w: &Quantized, transpose: bool) -> Array {
    let mut ins: SmallVec<[&Array; 4]> = SmallVec::from_slice(&[x]);
    ins.extend(w.arrays());
    Array::sticky("quantized_matmul", Location::caller(), &ins, || {
        crate::quantized::quantized_matmul(
            x,
            &w.weight,
            &w.scales,
            w.biases.as_ref(),
            transpose,
            w.quant,
            w.global_scale.as_ref(),
        )
    })
}

/// Quantized products of gathered matrices (mixture-of-experts layers); see
/// [`Array::gather_qmm`].
#[track_caller]
pub fn gather_qmm(
    x: &Array,
    w: &Quantized,
    lhs_indices: Option<&Array>,
    rhs_indices: Option<&Array>,
    options: GatherQmm,
) -> Array {
    let mut ins: SmallVec<[&Array; 7]> = SmallVec::from_slice(&[x]);
    ins.extend(w.arrays());
    ins.extend(lhs_indices);
    ins.extend(rhs_indices);
    Array::sticky("gather_qmm", Location::caller(), &ins, || {
        crate::quantized::gather_qmm(
            x,
            &w.weight,
            &w.scales,
            w.biases.as_ref(),
            lhs_indices,
            rhs_indices,
            w.quant,
            options,
            w.global_scale.as_ref(),
        )
    })
}

/// `x [..., K]` times `wᵀ` (`w [N, K]`) with both quantized in a floating-point mode
/// (MLX's `qqmm`): the activations are rounded to the values the mode represents, the
/// weights quantized (a dense `w` in NVFP4 by default, or `(&w, QuantMode::Mxfp8)`) or
/// taken quantized (`&Quantized`). With a dense weight both gradients are quantized
/// products too, as MLX's. NVFP4 global scales come as MLX's, both or neither:
/// `global_scale_x` for the activations, the weight's own (`QqmmWeight::Scaled`, or the
/// quantized weight's `global_scale`).
///
/// ```
/// use nuvec_core::{ops, random, DType, QqmmWeight, QuantMode};
/// let x = random::normal([4, 64], DType::F32, 0.0, 1.0, None);
/// let w = random::normal([8, 64], DType::F32, 0.0, 1.0, None);
/// assert_eq!(ops::qqmm(&x, &w, None).shape(), [4, 8]);
/// assert_eq!(ops::qqmm(&x, (&w, QuantMode::Mxfp8), None).shape(), [4, 8]);
/// let (gx, gw) = (x.abs().max(..), w.abs().max(..));
/// assert_eq!(ops::qqmm(&x, QqmmWeight::Scaled(&w, &gw), Some(&gx)).shape(), [4, 8]);
/// ```
#[track_caller]
pub fn qqmm<'a>(
    x: &Array,
    w: impl Into<crate::QqmmWeight<'a>>,
    global_scale_x: Option<&Array>,
) -> Array {
    let w = w.into();
    let mut ins: SmallVec<[&Array; 5]> = SmallVec::from_slice(&[x]);
    ins.extend(w.arrays());
    ins.extend(global_scale_x);
    Array::sticky("qqmm", Location::caller(), &ins, || {
        crate::products::qqmm(x, w, global_scale_x)
    })
}

/// [`gather_qmm`] of quantized activations with experts `w [E, N, K]` (dense or quantized,
/// a floating-point mode; MLX's `gather_qqmm`), transposed; NVFP4 global scales as [`qqmm`]'s.
#[track_caller]
pub fn gather_qqmm<'a>(
    x: &Array,
    w: impl Into<crate::QqmmWeight<'a>>,
    lhs_indices: Option<&Array>,
    rhs_indices: Option<&Array>,
    sorted_indices: bool,
    global_scale_x: Option<&Array>,
) -> Array {
    let w = w.into();
    let mut ins: SmallVec<[&Array; 7]> = SmallVec::from_slice(&[x]);
    ins.extend(w.arrays());
    ins.extend(lhs_indices);
    ins.extend(rhs_indices);
    ins.extend(global_scale_x);
    Array::sticky("gather_qqmm", Location::caller(), &ins, || {
        crate::products::gather_qqmm(
            x,
            w,
            lhs_indices,
            rhs_indices,
            sorted_indices,
            global_scale_x,
        )
    })
}

/// `a [M, K] · b [K, N]` once per segment `[start, end)` of the inner axis (`segments
/// [..., 2]`, integers), giving `[..., M, N]` (MLX's `segmented_mm`).
///
/// ```
/// use nuvec_core::{array, ops};
/// let a = array![[1.0f32, 2.0, 3.0]];
/// let b = array![[1.0f32], [1.0], [1.0]];
/// let y = ops::segmented_mm(&a, &b, &array![[0, 1], [1, 3]]);
/// assert_eq!(y.to_vec::<f32>().unwrap(), [1.0, 5.0]);
/// ```
#[track_caller]
pub fn segmented_mm(a: &Array, b: &Array, segments: &Array) -> Array {
    Array::sticky(
        "segmented_mm",
        Location::caller(),
        &[a, b, segments],
        || crate::products::segmented_mm(a, b, segments),
    )
}

/// `a · b` with block masks (MLX's `block_masked_mm`): `block_size` 32 or 64, an output
/// mask `[..., ⌈M/bs⌉, ⌈N/bs⌉]`, a left mask `[..., ⌈M/bs⌉, ⌈K/bs⌉]` and a right mask
/// `[..., ⌈K/bs⌉, ⌈N/bs⌉]`, each optional; boolean masks select blocks, float masks scale
/// them.
#[track_caller]
pub fn block_masked_mm(
    a: &Array,
    b: &Array,
    block_size: i32,
    mask_out: Option<&Array>,
    mask_lhs: Option<&Array>,
    mask_rhs: Option<&Array>,
) -> Array {
    let mut ins: SmallVec<[&Array; 5]> = SmallVec::from_slice(&[a, b]);
    ins.extend(mask_out);
    ins.extend(mask_lhs);
    ins.extend(mask_rhs);
    Array::sticky("block_masked_mm", Location::caller(), &ins, || {
        crate::products::block_masked_mm(a, b, block_size, [mask_out, mask_lhs, mask_rhs])
    })
}

/// `x`'s bits as `dtype` (MLX's `view`); see [`Array::view`].
#[track_caller]
pub fn view(x: &Array, dtype: DType) -> Array {
    Array::sticky("view", Location::caller(), &[x], || {
        let bits = |d| Array::from_op_single(crate::primitive::Primitive::View(d), [x.clone()]);
        // A bool is 0 or 1: any other byte is true.
        match dtype == DType::Bool && x.dtype() != DType::Bool {
            true => imp::not_equal(&bits(DType::U8)?, 0),
            false => bits(dtype),
        }
    })
}

/// Floats as E4M3 bytes (MLX's `to_fp8`); see [`Array::to_fp8`].
#[track_caller]
pub fn to_fp8(x: &Array) -> Array {
    Array::sticky("to_fp8", Location::caller(), &[x], || {
        Ok(Array::from_op(crate::primitive::Primitive::ToFp8, vec![x.clone()])?.swap_remove(0))
    })
}

/// E4M3 bytes as `dtype` floats (MLX's `from_fp8`); see [`Array::from_fp8`].
#[track_caller]
pub fn from_fp8(x: &Array, dtype: DType) -> Array {
    Array::sticky("from_fp8", Location::caller(), &[x], || {
        let primitive = crate::primitive::Primitive::FromFp8(dtype);
        Ok(Array::from_op(primitive, vec![x.clone()])?.swap_remove(0))
    })
}

/// Products of gathered matrices; see [`Array::gather_mm`].
#[track_caller]
pub fn gather_mm(
    a: &Array,
    b: &Array,
    lhs_indices: Option<&Array>,
    rhs_indices: Option<&Array>,
    sorted_indices: bool,
) -> Array {
    let mut ins: SmallVec<[&Array; 4]> = SmallVec::from_slice(&[a, b]);
    ins.extend(lhs_indices);
    ins.extend(rhs_indices);
    Array::sticky("gather_mm", Location::caller(), &ins, || {
        crate::quantized::gather_mm(a, b, lhs_indices, rhs_indices, sorted_indices)
    })
}

/// `a` times the Hadamard matrix of its last axis's size `n = m · 2^k` (`m` in 1, 12, 20 or
/// 28; MLX's `hadamard_transform`), times `scale` (default `1/√n`, the orthonormal
/// transform). Integers are converted to float32. The transform is its own transpose, so
/// its derivative is the transform of the cotangent.
///
/// ```
/// use nuvec_core::{array, ops};
/// let y = ops::hadamard_transform(&array![1.0f32, 0.0, 0.0, 0.0], Some(1.0));
/// assert_eq!(y.to_vec::<f32>().unwrap(), [1.0, 1.0, 1.0, 1.0]);
/// ```
#[track_caller]
pub fn hadamard_transform(a: &Array, scale: Option<f32>) -> Array {
    Array::sticky("hadamard_transform", Location::caller(), &[a], || {
        if a.size() == 0 {
            return Err(Error::InvalidArgument(
                "hadamard_transform: the array is empty".into(),
            ));
        }
        let n = a.dims().last().copied().unwrap_or(1);
        crate::hadamard::decompose(n)?;
        if scale.is_none() && crate::transforms::dynamic_shape(a) {
            // The size belongs to each call of the compiled function.
            let y = hadamard_transform(a, Some(1.0));
            let last = a.ndim().saturating_sub(1);
            let share = imp::number_of_elements(a, &[last], true, y.dtype())?;
            return imp::multiply(&y, &imp::sqrt(&share)?);
        }
        let scale = scale.unwrap_or(1.0 / (n as f32).sqrt());
        let dtype = if a.dtype().category() == crate::Category::Float {
            a.dtype()
        } else {
            DType::F32
        };
        let x = a.try_astype(dtype)?;
        if n == 1 {
            return if scale == 1.0 {
                Ok(x)
            } else {
                imp::multiply(&x, &imp::astype(&Array::from(scale), dtype)?)
            };
        }
        let op = crate::fast::imp::FastOp::Hadamard {
            scale: scale.to_bits(),
        };
        Ok(crate::fast::imp::record_or_fallback(op, vec![x])?.swap_remove(0))
    })
}

/// A 1-D convolution of `[N, L, C_in]` with `[C_out, K, C_in / groups]`; see
/// [`Array::conv1d`].
#[track_caller]
pub fn conv1d(
    input: &Array,
    weight: &Array,
    stride: i32,
    padding: i32,
    dilation: i32,
    groups: i32,
) -> Array {
    Array::sticky("conv1d", Location::caller(), &[input, weight], || {
        let p = |name: &str, v: i32| {
            usize::try_from(v).map_err(|_| {
                Error::InvalidArgument(format!("conv1d: {name} must not be negative, got {v}"))
            })
        };
        crate::conv::conv1d(
            input,
            weight,
            p("stride", stride)?,
            p("padding", padding)?,
            p("dilation", dilation)?,
            p("groups", groups)?,
        )
    })
}

/// A spatial parameter of a convolution: one number for every axis, or one per axis
/// (`2`, `[2, 1]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ConvArg<const N: usize>(pub [i32; N]);

impl<const N: usize> From<i32> for ConvArg<N> {
    fn from(v: i32) -> Self {
        Self([v; N])
    }
}

impl<const N: usize> From<[i32; N]> for ConvArg<N> {
    fn from(v: [i32; N]) -> Self {
        Self(v)
    }
}

fn non_negative(name: &str, what: &str, v: &[i32]) -> Result<Vec<usize>> {
    v.iter()
        .map(|&x| {
            usize::try_from(x).map_err(|_| {
                Error::InvalidArgument(format!("{name}: {what} must not be negative, got {x}"))
            })
        })
        .collect()
}

/// A 2-D convolution of `[N, H, W, C_in]` with `[C_out, KH, KW, C_in / groups]` (MLX's
/// `conv2d`): output `[N, H_out, W_out, C_out]`. `stride`, `padding` (symmetric) and
/// `dilation` are one number or one per axis.
///
/// ```
/// use nuvec_core::{DType, ops};
///
/// let x = ops::ones([1, 4, 4, 1], DType::F32);
/// let w = ops::ones([1, 3, 3, 1], DType::F32);
/// assert_eq!(ops::conv2d(&x, &w, 1, 1, 1, 1).shape(), [1, 4, 4, 1]);
/// ```
#[track_caller]
pub fn conv2d(
    input: &Array,
    weight: &Array,
    stride: impl Into<ConvArg<2>>,
    padding: impl Into<ConvArg<2>>,
    dilation: impl Into<ConvArg<2>>,
    groups: i32,
) -> Array {
    conv_n(
        "conv2d",
        input,
        weight,
        stride.into().0,
        padding.into().0,
        dilation.into().0,
        groups,
    )
}

/// A 3-D convolution of `[N, D, H, W, C_in]` with `[C_out, KD, KH, KW, C_in / groups]`
/// (MLX's `conv3d`).
#[track_caller]
pub fn conv3d(
    input: &Array,
    weight: &Array,
    stride: impl Into<ConvArg<3>>,
    padding: impl Into<ConvArg<3>>,
    dilation: impl Into<ConvArg<3>>,
    groups: i32,
) -> Array {
    conv_n(
        "conv3d",
        input,
        weight,
        stride.into().0,
        padding.into().0,
        dilation.into().0,
        groups,
    )
}

#[track_caller]
fn conv_n<const N: usize>(
    name: &'static str,
    input: &Array,
    weight: &Array,
    stride: [i32; N],
    padding: [i32; N],
    dilation: [i32; N],
    groups: i32,
) -> Array {
    Array::sticky(name, Location::caller(), &[input, weight], || {
        let conv = crate::conv::Conv::plain(
            &non_negative(name, "stride", &stride)?,
            &non_negative(name, "padding", &padding)?,
            &non_negative(name, "dilation", &dilation)?,
            non_negative(name, "groups", &[groups])?[0],
        );
        crate::conv::conv_general(name, input, weight, &conv)
    })
}

/// The parameters of [`conv_general`] (MLX's): per spatial axis, or one value for all.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct ConvOptions {
    /// Kernel strides (default 1).
    pub stride: Vec<i32>,
    /// Padding before each axis (default 0; negative crops).
    pub padding_lo: Vec<i32>,
    /// Padding after each axis (default 0; negative crops).
    pub padding_hi: Vec<i32>,
    /// Kernel dilation (default 1).
    pub kernel_dilation: Vec<i32>,
    /// Input dilation: `d − 1` zeros between input elements (default 1).
    pub input_dilation: Vec<i32>,
    /// Channel groups (default 1).
    pub groups: i32,
    /// Flips the kernels' spatial axes: a true convolution (default false).
    pub flip: bool,
}

impl Default for ConvOptions {
    fn default() -> Self {
        Self {
            stride: vec![1],
            padding_lo: vec![0],
            padding_hi: vec![0],
            kernel_dilation: vec![1],
            input_dilation: vec![1],
            groups: 1,
            flip: false,
        }
    }
}

impl ConvOptions {
    /// MLX's defaults.
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the strides.
    pub fn stride(mut self, v: &[i32]) -> Self {
        self.stride = v.to_vec();
        self
    }

    /// Sets symmetric padding.
    pub fn padding(mut self, v: &[i32]) -> Self {
        self.padding_lo = v.to_vec();
        self.padding_hi = v.to_vec();
        self
    }

    /// Sets the padding before and after each axis.
    pub fn padding_lo_hi(mut self, lo: &[i32], hi: &[i32]) -> Self {
        self.padding_lo = lo.to_vec();
        self.padding_hi = hi.to_vec();
        self
    }

    /// Sets the kernel dilation.
    pub fn kernel_dilation(mut self, v: &[i32]) -> Self {
        self.kernel_dilation = v.to_vec();
        self
    }

    /// Sets the input dilation.
    pub fn input_dilation(mut self, v: &[i32]) -> Self {
        self.input_dilation = v.to_vec();
        self
    }

    /// Sets the groups.
    pub fn groups(mut self, g: i32) -> Self {
        self.groups = g;
        self
    }

    /// Flips the kernels.
    pub fn flip(mut self, flip: bool) -> Self {
        self.flip = flip;
        self
    }
}

/// MLX's general convolution of `[N, spatial…, C_in]` with `[C_out, kernel…, C_in / groups]`
/// over any number of spatial axes ([`ConvOptions`]).
#[track_caller]
pub fn conv_general(input: &Array, weight: &Array, options: &ConvOptions) -> Array {
    Array::sticky("conv_general", Location::caller(), &[input, weight], || {
        let d = input.ndim().saturating_sub(2);
        let spread = |name: &str, v: &[i32]| -> Result<Vec<i32>> {
            match v.len() {
                1 => Ok(vec![v[0]; d]),
                n if n == d => Ok(v.to_vec()),
                n => Err(Error::InvalidArgument(format!(
                    "conv_general: {n} {name} values for {d} spatial axes"
                ))),
            }
        };
        let o = options;
        let conv = crate::conv::Conv {
            stride: non_negative("conv_general", "stride", &spread("stride", &o.stride)?)?,
            pad_lo: spread("padding", &o.padding_lo)?
                .iter()
                .map(|&p| p as isize)
                .collect(),
            pad_hi: spread("padding", &o.padding_hi)?
                .iter()
                .map(|&p| p as isize)
                .collect(),
            kernel_dilation: non_negative(
                "conv_general",
                "kernel dilation",
                &spread("dilation", &o.kernel_dilation)?,
            )?,
            input_dilation: non_negative(
                "conv_general",
                "input dilation",
                &spread("dilation", &o.input_dilation)?,
            )?,
            groups: non_negative("conv_general", "groups", &[o.groups])?[0],
            flip: o.flip,
        };
        crate::conv::conv_general("conv_general", input, weight, &conv)
    })
}

#[track_caller]
#[allow(clippy::too_many_arguments)]
/// Per spatial axis: `[stride, padding, dilation, output_padding]`.
fn conv_transpose_n<const N: usize>(
    name: &'static str,
    input: &Array,
    weight: &Array,
    [stride, padding, dilation, output_padding]: [[i32; N]; 4],
    groups: i32,
) -> Array {
    Array::sticky(name, Location::caller(), &[input, weight], || {
        let (s, p) = (
            non_negative(name, "stride", &stride)?,
            non_negative(name, "padding", &padding)?,
        );
        let d = non_negative(name, "dilation", &dilation)?;
        let o = non_negative(name, "output padding", &output_padding)?;
        crate::conv::conv_transpose(
            name,
            input,
            weight,
            [&s, &p, &d, &o],
            non_negative(name, "groups", &[groups])?[0],
        )
    })
}

/// A 1-D transposed convolution of `[N, L, C_in]` with `[C_out, K, C_in / groups]` (MLX's
/// `conv_transpose1d`): output length `(L − 1)·stride − 2·padding + dilation·(K − 1) +
/// output_padding + 1`.
#[track_caller]
pub fn conv_transpose1d(
    input: &Array,
    weight: &Array,
    stride: i32,
    padding: i32,
    dilation: i32,
    output_padding: i32,
    groups: i32,
) -> Array {
    conv_transpose_n(
        "conv_transpose1d",
        input,
        weight,
        [[stride], [padding], [dilation], [output_padding]],
        groups,
    )
}

/// A 2-D transposed convolution of `[N, H, W, C_in]` with `[C_out, KH, KW, C_in / groups]`
/// (MLX's `conv_transpose2d`).
#[track_caller]
pub fn conv_transpose2d(
    input: &Array,
    weight: &Array,
    stride: impl Into<ConvArg<2>>,
    padding: impl Into<ConvArg<2>>,
    dilation: impl Into<ConvArg<2>>,
    output_padding: impl Into<ConvArg<2>>,
    groups: i32,
) -> Array {
    conv_transpose_n(
        "conv_transpose2d",
        input,
        weight,
        [
            stride.into().0,
            padding.into().0,
            dilation.into().0,
            output_padding.into().0,
        ],
        groups,
    )
}

/// A 3-D transposed convolution of `[N, D, H, W, C_in]` with `[C_out, KD, KH, KW, C_in /
/// groups]` (MLX's `conv_transpose3d`).
#[track_caller]
pub fn conv_transpose3d(
    input: &Array,
    weight: &Array,
    stride: impl Into<ConvArg<3>>,
    padding: impl Into<ConvArg<3>>,
    dilation: impl Into<ConvArg<3>>,
    output_padding: impl Into<ConvArg<3>>,
    groups: i32,
) -> Array {
    conv_transpose_n(
        "conv_transpose3d",
        input,
        weight,
        [
            stride.into().0,
            padding.into().0,
            dilation.into().0,
            output_padding.into().0,
        ],
        groups,
    )
}

/// How [`convolve`] trims its output (NumPy's modes).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum ConvolveMode {
    /// Every overlap: length `M + N − 1`.
    #[default]
    Full,
    /// Centred, length `max(M, N)`.
    Same,
    /// Full overlaps only: length `max(M, N) − min(M, N) + 1`.
    Valid,
}

/// The discrete convolution of 1-D arrays (MLX's and NumPy's `convolve`): the shorter one is
/// flipped and slid over the longer one.
///
/// ```
/// use nuvec_core::{array, ops};
///
/// let c = ops::convolve(&array![1.0f32, 2.0, 3.0], &array![0.0f32, 1.0, 0.5], ops::ConvolveMode::Full);
/// assert_eq!(c.to_vec::<f32>().unwrap(), [0.0, 1.0, 2.5, 4.0, 1.5]);
/// ```
#[track_caller]
pub fn convolve(a: &Array, v: &Array, mode: ConvolveMode) -> Array {
    Array::sticky("convolve", Location::caller(), &[a, v], || {
        if a.ndim() != 1 || v.ndim() != 1 {
            return Err(Error::InvalidArgument(
                "convolve: the inputs must be 1-D".into(),
            ));
        }
        let (a, v) = if v.size() > a.size() { (v, a) } else { (a, v) };
        let (m, k) = (a.size(), v.size());
        let x = imp::reshape(a, &[1, m as isize, 1])?;
        let w = imp::reshape(v, &[1, k as isize, 1])?;
        let pad = match mode {
            ConvolveMode::Valid => 0,
            _ => k as isize - 1,
        };
        let conv = crate::conv::Conv {
            stride: vec![1],
            pad_lo: vec![pad],
            pad_hi: vec![pad],
            kernel_dilation: vec![1],
            input_dilation: vec![1],
            groups: 1,
            flip: true,
        };
        let y = crate::conv::conv_general("convolve", &x, &w, &conv)?;
        let y = imp::reshape(&y, &[-1])?;
        if mode == ConvolveMode::Same {
            let start = ((k - 1) / 2) as isize;
            return imp::slice(
                &y,
                &[crate::SliceArg::new(
                    Some(start),
                    Some(start + m as isize),
                    1,
                )],
            );
        }
        Ok(y)
    })
}

// ── Creation ────────────────────────────────────────────────────────────────

/// An array of zeros of `shape`. As MLX's, it is filled when evaluated, on the evaluating
/// stream's device (arrays under 64 KB are filled at once).
///
/// ```
/// use nuvec_core::{DType, ops::zeros};
///
/// assert_eq!(zeros([2, 3], DType::F32).shape(), [2, 3]);
/// assert_eq!(zeros((), DType::I32).ndim(), 0);
/// ```
#[track_caller]
pub fn zeros(shape: impl IntoShape, dtype: DType) -> Array {
    let spec = shape.shape_spec();
    Array::constructor("zeros", Location::caller(), dtype, &spec, |shape| {
        imp::zeros(shape, dtype)
    })
}

/// An array of ones of `shape`, filled when evaluated as [`zeros`].
#[track_caller]
pub fn ones(shape: impl IntoShape, dtype: DType) -> Array {
    let spec = shape.shape_spec();
    Array::constructor("ones", Location::caller(), dtype, &spec, |shape| {
        imp::ones(shape, dtype)
    })
}

/// An array of `shape` with every element `value`: a Rust number is weak, as in MLX (`0.5`
/// gives float32, `1` int32), and an array keeps its dtype (`Array::from(7u8)` gives uint8).
/// It is filled when evaluated, as [`zeros`].
///
/// ```
/// use nuvec_core::{Array, DType, ops::full};
///
/// assert_eq!(full([2, 2], 0.5).dtype(), DType::F32);
/// let a = full([2, 2], Array::from(7u8));
/// assert_eq!((a.dtype(), a.to_vec::<u8>().unwrap()), (DType::U8, vec![7; 4]));
/// ```
#[track_caller]
pub fn full(shape: impl IntoShape, value: impl Into<ScalarOrArray>) -> Array {
    full_op(Location::caller(), &shape.shape_spec(), value.into())
}

fn full_op(at: &'static Location<'static>, spec: &[i64], value: ScalarOrArray) -> Array {
    let dtype = match &value {
        ScalarOrArray::Array(a) => a.dtype(),
        ScalarOrArray::Scalar(s) => s.default_dtype(),
    };
    if let ScalarOrArray::Array(v) = &value
        && let Some(e) = v.slot_error()
    {
        return Array::failed(e, dtype, &axes::dims(spec).unwrap_or_default());
    }
    Array::constructor("full", at, dtype, spec, |shape| match &value {
        // A number: filled when evaluated, as `zeros` (small arrays at once, on the host).
        ScalarOrArray::Scalar(s) => imp::constant(shape, dtype, s.canon()),
        // An array: from `LAZY_FILL_BYTES`, filled into a buffer of its own when evaluated
        // (MLX's `Full`), never a broadcast view.
        ScalarOrArray::Array(v) => {
            let wide = imp::broadcast_to(v, shape)?;
            if wide.nbytes() >= imp::LAZY_FILL_BYTES {
                imp::copy(&wide)
            } else {
                imp::contiguous(&wide)
            }
        }
    })
}

/// Evenly spaced values `start, start + step, …` below `stop` (above it for a negative
/// step), as MLX: int32 when every argument is an integer (int64 when they do not fit),
/// float32 when any is a float. [`arange_as`] takes the dtype.
///
/// Each value is `start + i·step` computed in float64 and rounded once. Large ranges are
/// filled when evaluated, on the stream's device.
///
/// ```
/// use nuvec_core::{DType, ops::arange};
///
/// assert_eq!(arange(0, 5, 2).to_vec::<i32>().unwrap(), [0, 2, 4]);
/// assert_eq!(arange(0.0, 1.0, 0.25).dtype(), DType::F32);
/// ```
#[track_caller]
pub fn arange(start: impl Into<Scalar>, stop: impl Into<Scalar>, step: impl Into<Scalar>) -> Array {
    let (start, stop, step) = (start.into(), stop.into(), step.into());
    arange_in(Location::caller(), start, stop, step, None)
}

/// [`arange`] in `dtype` (MLX's `arange(start, stop, step, dtype)`): each value is rounded
/// once to `dtype`, not through float32.
///
/// ```
/// use nuvec_core::{DType, ops::arange_as};
///
/// let a = arange_as(0, 4, 1, DType::F16);
/// assert_eq!((a.dtype(), a.shape()), (DType::F16, &[4][..]));
/// ```
#[track_caller]
pub fn arange_as(
    start: impl Into<Scalar>,
    stop: impl Into<Scalar>,
    step: impl Into<Scalar>,
    dtype: DType,
) -> Array {
    let (start, stop, step) = (start.into(), stop.into(), step.into());
    arange_in(Location::caller(), start, stop, step, Some(dtype))
}

fn arange_in(
    at: &'static Location<'static>,
    start: Scalar,
    stop: Scalar,
    step: Scalar,
    dtype: Option<DType>,
) -> Array {
    let bounds = [start, stop, step];
    let dtype = if let Some(dtype) = dtype {
        dtype
    } else if bounds.iter().any(|s| matches!(s, Scalar::Float(_))) {
        DType::F32
    } else if bounds
        .iter()
        .all(|s| s.default_dtype().category() != Category::Complex)
        && bounds.iter().all(|s| match s {
            Scalar::Int(v) => i32::try_from(*v).is_ok(),
            _ => true,
        })
    {
        DType::I32
    } else {
        DType::I64
    };
    Array::sticky("arange", at, &[], || {
        let f = |s: Scalar| match s {
            Scalar::Bool(b) => Ok(f64::from(u8::from(b))),
            Scalar::Int(v) => Ok(v as f64),
            Scalar::Float(x) => Ok(x),
            Scalar::Complex(_) => Err(Error::unsupported_dtype("arange", DType::Complex64)),
        };
        imp::arange(f(start)?, f(stop)?, f(step)?, dtype)
    })
}

/// Zeros of `a`'s shape and dtype; see [`Array::zeros_like`].
#[track_caller]
pub fn zeros_like(a: &Array) -> Array {
    Array::sticky("zeros_like", Location::caller(), &[a], || {
        imp::broadcast_like(&imp::zeros(&[], a.dtype())?, a)
    })
}

/// Ones of `a`'s shape and dtype; see [`Array::ones_like`].
#[track_caller]
pub fn ones_like(a: &Array) -> Array {
    Array::sticky("ones_like", Location::caller(), &[a], || {
        imp::broadcast_like(&imp::ones(&[], a.dtype())?, a)
    })
}

/// `value` (a weak scalar takes `a`'s dtype) in `a`'s shape; see [`Array::full_like`].
#[track_caller]
pub fn full_like(a: &Array, value: impl Into<ScalarOrArray>) -> Array {
    let value = value.into();
    Array::sticky("full_like", Location::caller(), &[a], || {
        let v = imp::astype(&operand(value.clone(), a.dtype())?, a.dtype())?;
        imp::contiguous(&imp::broadcast_like(&v, a)?)
    })
}

// ── Methods ─────────────────────────────────────────────────────────────────

/// The methods of [`Array`], one `impl` block per family, each method delegating to the
/// free function of the same name (or the one given after `=`). The list is also the table
/// the surface tests check.
macro_rules! methods {
    ($(
        $(#[$gdoc:meta])*
        impl {
            $(
                $(#[$doc:meta])*
                fn $name:ident(&self $(, $p:ident: $t:ty)*) -> $ret:ty $(= $target:ident)?;
            )*
        }
    )*) => {
        $(
            $(#[$gdoc])*
            #[allow(clippy::should_implement_trait, clippy::too_many_arguments)]
            impl Array {
                $(
                    $(#[$doc])*
                    #[track_caller]
                    pub fn $name(&self $(, $p: $t)*) -> $ret {
                        methods!(@call $name [$($target)?] (self $(, $p)*))
                    }
                )*
            }
        )*

        /// The names of the operations that exist as a method and as a free function of
        /// the same parameters (for the surface tests).
        #[doc(hidden)]
        pub fn __op_names() -> &'static [&'static str] {
            &[$($(stringify!($name),)*)*]
        }
    };
    (@call $name:ident [] ($($args:tt)*)) => { $name($($args)*) };
    (@call $name:ident [$target:ident] ($($args:tt)*)) => { $target($($args)*) };
}

methods! {
    /// # Element-wise binary operations
    ///
    /// The other operand is an array or a weak Rust number (it adapts to this array's dtype);
    /// dtypes are promoted and shapes broadcast as in MLX. The operators `+ - * /`
    /// are the same operations.
    impl {
        /// Element-wise `self + other`. Integers wrap; for booleans this is logical OR.
        ///
        /// ```
        /// use nuvec_core::array;
        ///
        /// let x = array![1.0, 2.0];
        /// assert_eq!(x.add(1.0).to_vec::<f32>().unwrap(), [2.0, 3.0]);
        /// assert_eq!(x.add(&x).to_vec::<f32>().unwrap(), [2.0, 4.0]);
        /// ```
        fn add(&self, other: impl Into<ScalarOrArray>) -> Array;
        /// Element-wise `self - other`. Integers wrap; for booleans this is logical XOR.
        ///
        /// ```
        /// use nuvec_core::array;
        ///
        /// assert_eq!(array![3, 5].subtract(1).to_vec::<i32>().unwrap(), [2, 4]);
        /// ```
        fn subtract(&self, other: impl Into<ScalarOrArray>) -> Array;
        /// Element-wise `self * other`. Integers wrap; for booleans this is logical AND.
        ///
        /// ```
        /// use nuvec_core::{DType, array};
        ///
        /// let y = array![1u8, 2].multiply(3);
        /// assert_eq!((y.dtype(), y.to_vec::<u8>().unwrap()), (DType::U8, vec![3, 6]));
        /// ```
        fn multiply(&self, other: impl Into<ScalarOrArray>) -> Array;
        /// Element-wise true division; integers are promoted to floating point.
        ///
        /// ```
        /// use nuvec_core::array;
        ///
        /// assert_eq!(array![1, 3].divide(2).to_vec::<f32>().unwrap(), [0.5, 1.5]);
        /// ```
        fn divide(&self, other: impl Into<ScalarOrArray>) -> Array;
        /// Element-wise maximum; NaN propagates. Complex numbers compare by their real, then
        /// their imaginary part.
        ///
        /// ```
        /// use nuvec_core::array;
        ///
        /// assert_eq!(array![-1.0, 2.0].maximum(0.0).to_vec::<f32>().unwrap(), [0.0, 2.0]);
        /// ```
        fn maximum(&self, other: impl Into<ScalarOrArray>) -> Array;
        /// Element-wise minimum; NaN propagates. Complex numbers compare as in `maximum`.
        fn minimum(&self, other: impl Into<ScalarOrArray>) -> Array;
        /// Element-wise `log(exp(self) + exp(other))`, computed stably, in floating point.
        fn logaddexp(&self, other: impl Into<ScalarOrArray>) -> Array;
        /// Element-wise `floor(self / other)` (MLX's `floor_divide`, Python's `//`): for
        /// floats the floor of the quotient, for integers the quotient rounded toward
        /// negative infinity, in the promoted dtype. An integer division by zero gives 0 (MLX
        /// leaves it undefined). Not defined for bool or complex; no derivative.
        ///
        /// ```
        /// use nuvec_core::array;
        ///
        /// assert_eq!(array![7, -7, 7].floor_divide(array![2, 2, -2]).to_vec::<i32>().unwrap(), [3, -4, -4]);
        /// assert_eq!(array![7.5f32, -7.5].floor_divide(2.0).to_vec::<f32>().unwrap(), [3.0, -4.0]);
        /// ```
        fn floor_divide(&self, other: impl Into<ScalarOrArray>) -> Array;
        /// Element-wise `self` to the power `other` (MLX's `power`, Python's `**`), in the
        /// promoted dtype: `pow` for floats, repeated squaring for integers (wrapping; 0 for
        /// a negative exponent, which MLX leaves undefined). Not defined for bool.
        /// The derivative in `other` is taken as 0 where `self ≤ 0`.
        ///
        /// ```
        /// use nuvec_core::array;
        ///
        /// assert_eq!(array![2, 3, 2].power(array![3, 2, -1]).to_vec::<i32>().unwrap(), [8, 9, 0]);
        /// assert_eq!(array![4.0f32, 2.0].power(array![0.5f32, 3.0]).to_vec::<f32>().unwrap(), [2.0, 8.0]);
        /// ```
        fn power(&self, other: impl Into<ScalarOrArray>) -> Array;
        /// Element-wise `self == other` as a bool array.
        ///
        /// ```
        /// use nuvec_core::array;
        ///
        /// assert_eq!(array![1, 2].equal(2).to_vec::<bool>().unwrap(), [false, true]);
        /// ```
        fn equal(&self, other: impl Into<ScalarOrArray>) -> Array;
        /// Element-wise `self != other` as a bool array.
        fn not_equal(&self, other: impl Into<ScalarOrArray>) -> Array;
        /// Element-wise `self < other` as a bool array.
        fn less(&self, other: impl Into<ScalarOrArray>) -> Array;
        /// Element-wise `self <= other` as a bool array.
        fn less_equal(&self, other: impl Into<ScalarOrArray>) -> Array;
        /// Element-wise `self > other` as a bool array.
        ///
        /// ```
        /// use nuvec_core::array;
        ///
        /// assert_eq!(array![1.0, 3.0].greater(2.0).to_vec::<bool>().unwrap(), [false, true]);
        /// ```
        fn greater(&self, other: impl Into<ScalarOrArray>) -> Array;
        /// Element-wise `self >= other` as a bool array.
        fn greater_equal(&self, other: impl Into<ScalarOrArray>) -> Array;
        /// Element-wise `atan2(self, other)`: the angle of the point `(other, self)`, in at
        /// least float32.
        ///
        /// ```
        /// use nuvec_core::array;
        ///
        /// let y = array![1.0f32, -1.0].arctan2(array![-1.0f32, 0.0]);
        /// assert_eq!(y.to_vec::<f32>().unwrap(), [2.3561945, -1.5707964]);
        /// ```
        fn arctan2(&self, other: impl Into<ScalarOrArray>) -> Array;
        /// Element-wise remainder of floor division (Python's `%`): the result has the
        /// divisor's sign. An integer division by zero gives 0 (MLX leaves it undefined).
        ///
        /// ```
        /// use nuvec_core::array;
        ///
        /// assert_eq!(array![7, -7, 7].remainder(array![3, 3, -3]).to_vec::<i32>().unwrap(), [1, 2, -2]);
        /// assert_eq!(array![-7.5f32].remainder(2.0).to_vec::<f32>().unwrap(), [0.5]);
        /// ```
        fn remainder(&self, other: impl Into<ScalarOrArray>) -> Array;
        /// Element-wise `self & other` of integers or booleans.
        ///
        /// ```
        /// use nuvec_core::array;
        ///
        /// assert_eq!(array![12u8, 10].bitwise_and(6).to_vec::<u8>().unwrap(), [4, 2]);
        /// ```
        fn bitwise_and(&self, other: impl Into<ScalarOrArray>) -> Array;
        /// Element-wise `self | other` of integers or booleans.
        fn bitwise_or(&self, other: impl Into<ScalarOrArray>) -> Array;
        /// Element-wise `self ^ other` of integers or booleans.
        fn bitwise_xor(&self, other: impl Into<ScalarOrArray>) -> Array;
        /// Element-wise `self << other` of integers or booleans (the shift taken modulo the
        /// bit width).
        ///
        /// ```
        /// use nuvec_core::array;
        ///
        /// assert_eq!(array![1, 3].left_shift(array![4, 1]).to_vec::<i32>().unwrap(), [16, 6]);
        /// ```
        fn left_shift(&self, other: impl Into<ScalarOrArray>) -> Array;
        /// Element-wise `self >> other` of integers or booleans, arithmetic for signed
        /// integers (the shift taken modulo the bit width).
        fn right_shift(&self, other: impl Into<ScalarOrArray>) -> Array;
    }

    /// # Element-wise unary operations
    impl {
        /// Element-wise `-self`. Integers wrap. Not defined for booleans.
        fn negative(&self) -> Array;
        /// Element-wise absolute value; the float32 magnitude for complex numbers.
        ///
        /// ```
        /// use nuvec_core::array;
        ///
        /// assert_eq!(array![-2, 3].abs().to_vec::<i32>().unwrap(), [2, 3]);
        /// ```
        fn abs(&self) -> Array;
        /// Element-wise `e^self`, in at least float32.
        ///
        /// ```
        /// use nuvec_core::array;
        ///
        /// assert_eq!(array![0.0].exp().item::<f32>().unwrap(), 1.0);
        /// ```
        fn exp(&self) -> Array;
        /// Element-wise natural logarithm, in at least float32.
        ///
        /// ```
        /// use nuvec_core::array;
        ///
        /// assert_eq!(array![1.0].log().item::<f32>().unwrap(), 0.0);
        /// ```
        fn log(&self) -> Array;
        /// Element-wise square root, in at least float32.
        ///
        /// ```
        /// use nuvec_core::array;
        ///
        /// assert_eq!(array![4, 9].sqrt().to_vec::<f32>().unwrap(), [2.0, 3.0]);
        /// ```
        fn sqrt(&self) -> Array;
        /// Element-wise sine, in at least float32.
        fn sin(&self) -> Array;
        /// Element-wise cosine, in at least float32.
        fn cos(&self) -> Array;
        /// Element-wise hyperbolic tangent, in at least float32.
        ///
        /// ```
        /// use nuvec_core::array;
        ///
        /// assert_eq!(array![0.0].tanh().item::<f32>().unwrap(), 0.0);
        /// ```
        fn tanh(&self) -> Array;
        /// Element-wise logistic function `1 / (1 + e^-self)`, in at least float32.
        ///
        /// ```
        /// use nuvec_core::array;
        ///
        /// assert_eq!(array![0.0].sigmoid().item::<f32>().unwrap(), 0.5);
        /// ```
        fn sigmoid(&self) -> Array;
        /// Element-wise inverse error function, in at least float32.
        fn erfinv(&self) -> Array;
        /// Element-wise error function, in at least float32 (MLX's approximations: its GPU's
        /// bits; on the CPU within one unit in the last place).
        ///
        /// ```
        /// use nuvec_core::array;
        ///
        /// let y = array![0.0f32, 1.0].erf().to_vec::<f32>().unwrap();
        /// assert!(y[0] == 0.0 && (y[1] - 0.842_700_8).abs() < 1e-6);
        /// ```
        fn erf(&self) -> Array;
        /// Element-wise `e^self − 1`, accurate near 0, in at least float32 (MLX's
        /// approximation).
        fn expm1(&self) -> Array;
        /// Element-wise `ln(1 + self)`, accurate near 0, in at least float32.
        fn log1p(&self) -> Array;
        /// Element-wise base-2 logarithm, in at least float32.
        fn log2(&self) -> Array;
        /// Element-wise base-10 logarithm, in at least float32.
        fn log10(&self) -> Array;
        /// Element-wise tangent, in at least float32.
        fn tan(&self) -> Array;
        /// Element-wise hyperbolic sine, in at least float32.
        fn sinh(&self) -> Array;
        /// Element-wise hyperbolic cosine, in at least float32.
        fn cosh(&self) -> Array;
        /// Element-wise inverse cosine, in at least float32.
        fn arccos(&self) -> Array;
        /// Element-wise inverse hyperbolic cosine, in at least float32.
        fn arccosh(&self) -> Array;
        /// Element-wise inverse sine, in at least float32.
        fn arcsin(&self) -> Array;
        /// Element-wise inverse hyperbolic sine, in at least float32.
        fn arcsinh(&self) -> Array;
        /// Element-wise inverse tangent, in at least float32.
        fn arctan(&self) -> Array;
        /// Element-wise inverse hyperbolic tangent, in at least float32.
        fn arctanh(&self) -> Array;
        /// Element-wise `1 / √self`, in at least float32.
        fn rsqrt(&self) -> Array;
        /// Element-wise floor; integers and booleans are returned unchanged.
        ///
        /// ```
        /// use nuvec_core::array;
        ///
        /// assert_eq!(array![-1.5f32, 2.5].floor().to_vec::<f32>().unwrap(), [-2.0, 2.0]);
        /// ```
        fn floor(&self) -> Array;
        /// Element-wise ceiling; integers and booleans are returned unchanged.
        fn ceil(&self) -> Array;
        /// Element-wise rounding to `decimals` decimal places, ties to even; see [`round`].
        fn round(&self, decimals: i32) -> Array;
        /// Element-wise `~self` of integers or booleans.
        fn bitwise_invert(&self) -> Array;
        /// Element-wise sign: `-1`, `0` or `1` in the array's dtype (NaN gives 0).
        fn sign(&self) -> Array;
        /// Element-wise complex conjugate; real arrays are returned unchanged.
        fn conjugate(&self) -> Array;
        /// The array unchanged, but no gradient flows through it. Shares the data.
        ///
        /// ```
        /// use nuvec_core::{Array, array, grad};
        ///
        /// let g = grad(|x: &Array| x.multiply(&x.stop_gradient()).sum(..))(&array![3.0]).unwrap();
        /// assert_eq!(g.item::<f32>().unwrap(), 3.0); // d(x·c)/dx with c = x held constant
        /// ```
        fn stop_gradient(&self) -> Array;
        /// The array in row-major memory: itself if it already is, else a copy.
        fn contiguous(&self) -> Array;
        /// An independent copy in a buffer of its own (MLX's `mx.copy`), for snapshots: no
        /// `compile` simplification, constant folding or in-place update removes it or
        /// makes it share memory with `self`, so updating `self` in place afterwards leaves
        /// the copy unchanged. Derivatives pass through unchanged.
        ///
        /// ```
        /// use nuvec_core::array;
        ///
        /// let cache = array![1.0, 2.0, 3.0];
        /// let snapshot = cache.copy();
        /// let cache = cache.at(0).set(9.0); // in place where `cache` owns its buffer
        /// assert_eq!(snapshot.to_vec::<f32>().unwrap(), [1.0, 2.0, 3.0]);
        /// assert_eq!(cache.to_vec::<f32>().unwrap(), [9.0, 2.0, 3.0]);
        /// ```
        ///
        /// # Memory
        ///
        /// The copy's own bytes; no scratch.
        fn copy(&self) -> Array;
    }

    /// # Selection, conversion and matrix products
    impl {
        /// `a` where `self` (the condition, converted to bool) is true, else `b` (MLX's
        /// `where`); `a` and `b` may be weak Rust numbers.
        ///
        /// ```
        /// use nuvec_core::array;
        ///
        /// let m = array![true, false];
        /// let a = array![1.0, 2.0];
        /// assert_eq!(m.select(&a, 0.0).to_vec::<f32>().unwrap(), [1.0, 0.0]);
        /// ```
        #[doc(alias = "where")]
        fn select(&self, a: impl Into<ScalarOrArray>, b: impl Into<ScalarOrArray>) -> Array = where_;
        /// The elements converted to `dtype`. Float-to-integer conversion saturates (NaN
        /// becomes 0); conversion to bool tests for non-zero; complex-to-real keeps the real
        /// part.
        ///
        /// ```
        /// use nuvec_core::{DType, array};
        ///
        /// assert_eq!(array![1.7, -2.2].astype(DType::I32).to_vec::<i32>().unwrap(), [1, -2]);
        /// ```
        fn astype(&self, dtype: DType) -> Array;
        /// The matrix product `self @ other` (`[..., M, K] @ [..., K, N]`, batch dimensions
        /// broadcast; 1-D operands as in NumPy). The promoted type must be floating point.
        ///
        /// ```
        /// use nuvec_core::array;
        ///
        /// let a = array![[1.0, 2.0], [3.0, 4.0]];
        /// assert_eq!(a.matmul(&a.t()).to_vec::<f32>().unwrap(), [5.0, 11.0, 11.0, 25.0]);
        /// let bad = a.matmul(&array![1.0, 2.0, 3.0]);
        /// assert!(bad.is_failed());
        /// ```
        ///
        /// With at most [`ROW_INDEPENDENT_ROWS`](crate::ROW_INDEPENDENT_ROWS) rows, each
        /// row of the result has the bits of that row's product alone (multi-row
        /// matrix-vector kernels on the GPU).
        ///
        /// # Memory
        ///
        /// No scratch, except split-K GEMM on the GPU (few output tiles over a long K):
        /// `partitions × M × N × 4` bytes of float32 partial products, `partitions` being
        /// `K / 16 / tiles` rounded up to a power of two in `2..=32` (`tiles = ⌈M/32⌉·⌈N/32⌉`).
        /// Operands that are neither row- nor column-major are copied first.
        fn matmul(&self, other: &Array) -> Array;
        /// `alpha · (a @ b) + beta · self`, with `self` broadcast to the product's shape
        /// (MLX's `addmm`; one GEMM with an epilogue on the GPU).
        ///
        /// ```
        /// use nuvec_core::array;
        ///
        /// let bias = array![1.0, 1.0];
        /// let y = bias.addmm(&array![[1.0, 2.0]], &array![[1.0, 0.0], [0.0, 1.0]], 1.0, 1.0);
        /// assert_eq!(y.to_vec::<f32>().unwrap(), [2.0, 3.0]);
        /// ```
        fn addmm(&self, a: &Array, b: &Array, alpha: f32, beta: f32) -> Array;
    }

    /// # Reductions
    ///
    /// Over [`Axes`]: `-1`, `[0, 2]`, `..` (all), `1..` (trailing); an empty list reduces
    /// nothing. Each has a `*_keepdims` twin that keeps the reduced axes as size-1 dimensions.
    impl {
        /// The sum over `axes`. Integers and bools widen to 32 or 64 bits, as in MLX.
        ///
        /// ```
        /// use nuvec_core::array;
        ///
        /// let x = array![[1, 2, 3], [4, 5, 6]];
        /// assert_eq!(x.sum(-1).to_vec::<i32>().unwrap(), [6, 15]);
        /// assert_eq!(x.sum(..).item::<i32>().unwrap(), 21);
        /// ```
        fn sum(&self, axes: impl Axes) -> Array;
        /// [`Array::sum`] keeping the reduced axes as size-1 dimensions.
        ///
        /// ```
        /// use nuvec_core::array;
        ///
        /// assert_eq!(array![[1, 2, 3], [4, 5, 6]].sum_keepdims(0).shape(), [1, 3]);
        /// ```
        fn sum_keepdims(&self, axes: impl Axes) -> Array;
        /// The product over `axes`, widened as [`Array::sum`].
        ///
        /// ```
        /// use nuvec_core::array;
        ///
        /// assert_eq!(array![2, 3, 4].prod(..).item::<i32>().unwrap(), 24);
        /// ```
        fn prod(&self, axes: impl Axes) -> Array;
        /// [`Array::prod`] keeping the reduced axes.
        fn prod_keepdims(&self, axes: impl Axes) -> Array;
        /// The maximum over `axes`; NaN propagates; zero-length axes fail.
        ///
        /// ```
        /// use nuvec_core::array;
        ///
        /// assert_eq!(array![[1, 5], [7, 2]].max(1).to_vec::<i32>().unwrap(), [5, 7]);
        /// ```
        fn max(&self, axes: impl Axes) -> Array;
        /// [`Array::max`] keeping the reduced axes.
        fn max_keepdims(&self, axes: impl Axes) -> Array;
        /// The minimum over `axes`; NaN propagates; zero-length axes fail.
        fn min(&self, axes: impl Axes) -> Array;
        /// [`Array::min`] keeping the reduced axes.
        fn min_keepdims(&self, axes: impl Axes) -> Array;
        /// Whether every element over `axes` is non-zero.
        ///
        /// ```
        /// use nuvec_core::array;
        ///
        /// assert!(!array![true, false].all(..).item::<bool>().unwrap());
        /// ```
        fn all(&self, axes: impl Axes) -> Array;
        /// [`Array::all`] keeping the reduced axes.
        fn all_keepdims(&self, axes: impl Axes) -> Array;
        /// Whether any element over `axes` is non-zero.
        fn any(&self, axes: impl Axes) -> Array;
        /// [`Array::any`] keeping the reduced axes.
        fn any_keepdims(&self, axes: impl Axes) -> Array;
        /// The mean over `axes`, in at least float32. Empty reductions are NaN.
        ///
        /// ```
        /// use nuvec_core::array;
        ///
        /// assert_eq!(array![1, 2, 3, 4].mean(..).item::<f32>().unwrap(), 2.5);
        /// ```
        fn mean(&self, axes: impl Axes) -> Array;
        /// [`Array::mean`] keeping the reduced axes.
        fn mean_keepdims(&self, axes: impl Axes) -> Array;
        /// `log(sum(exp(self)))` over `axes`, computed stably (the maximum subtracted first).
        ///
        /// ```
        /// use nuvec_core::array;
        ///
        /// let l = array![0.0, 0.0].logsumexp(..).item::<f32>().unwrap();
        /// assert!((l - 2f32.ln()).abs() < 1e-6);
        /// ```
        fn logsumexp(&self, axes: impl Axes) -> Array;
        /// [`Array::logsumexp`] keeping the reduced axes.
        fn logsumexp_keepdims(&self, axes: impl Axes) -> Array;
        /// The variance over `axes` (`mean((x − mean(x))²)`), in at least float32.
        ///
        /// ```
        /// use nuvec_core::{VarOptions, array};
        ///
        /// let x = array![1.0, 2.0, 3.0, 4.0];
        /// assert_eq!(x.var(..).item::<f32>().unwrap(), 1.25);
        /// let sample = x.var_with(.., VarOptions { ddof: 1, ..Default::default() });
        /// assert!((sample.item::<f32>().unwrap() - 5.0 / 3.0).abs() < 1e-6);
        /// ```
        fn var(&self, axes: impl Axes) -> Array;
        /// [`Array::var`] keeping the reduced axes.
        fn var_keepdims(&self, axes: impl Axes) -> Array;
        /// [`Array::var`] with [`VarOptions`] (`ddof`, `keepdims`).
        fn var_with(&self, axes: impl Axes, options: VarOptions) -> Array;
        /// The standard deviation over `axes` (the square root of [`Array::var`]).
        ///
        /// ```
        /// use nuvec_core::array;
        ///
        /// assert_eq!(array![1.0, 3.0].std(..).item::<f32>().unwrap(), 1.0);
        /// ```
        fn std(&self, axes: impl Axes) -> Array;
        /// [`Array::std`] keeping the reduced axes.
        fn std_keepdims(&self, axes: impl Axes) -> Array;
        /// [`Array::std`] with [`VarOptions`] (`ddof`, `keepdims`).
        fn std_with(&self, axes: impl Axes, options: VarOptions) -> Array;
        /// The index (uint32) of the maximum along one [`Axis`] (`..`: of the flattened
        /// array). The first occurrence wins; the first NaN wins over any number.
        ///
        /// ```
        /// use nuvec_core::array;
        ///
        /// let x = array![[1, 9, 3], [7, 2, 8]];
        /// assert_eq!(x.argmax(-1).to_vec::<u32>().unwrap(), [1, 2]);
        /// assert_eq!(x.argmax(..).item::<u32>().unwrap(), 1);
        /// ```
        fn argmax(&self, axis: impl Axis) -> Array;
        /// [`Array::argmax`] keeping the reduced axis (every axis for `..`).
        fn argmax_keepdims(&self, axis: impl Axis) -> Array;
        /// The index (uint32) of the minimum along one axis (`..`: of the flattened array).
        fn argmin(&self, axis: impl Axis) -> Array;
        /// [`Array::argmin`] keeping the reduced axis (every axis for `..`).
        fn argmin_keepdims(&self, axis: impl Axis) -> Array;
        /// `exp(self) / sum(exp(self))` over `axes`, with the maximum subtracted first, as
        /// MLX's `softmax`: float16 and bfloat16 accumulate in their own type
        /// ([`Array::softmax_precise`] in float32).
        ///
        /// ```
        /// use nuvec_core::array;
        ///
        /// assert_eq!(array![1.0, 1.0].softmax(-1).to_vec::<f32>().unwrap(), [0.5, 0.5]);
        /// ```
        fn softmax(&self, axes: impl Axes) -> Array;
        /// [`Array::softmax`] accumulated in float32 and rounded once to the input dtype
        /// (MLX's `softmax(..., precise=True)`).
        fn softmax_precise(&self, axes: impl Axes) -> Array;
    }

    /// # Scans and sorting
    ///
    /// Along one [`Axis`]; `..` works on the flattened array.
    impl {
        /// The cumulative sum along one axis. Booleans sum as int32.
        ///
        /// ```
        /// use nuvec_core::{ScanOptions, array};
        ///
        /// let a = array![1, 2, 3, 4];
        /// assert_eq!(a.cumsum(0).to_vec::<i32>().unwrap(), [1, 3, 6, 10]);
        /// let opts = ScanOptions { reverse: true, exclusive: true };
        /// assert_eq!(a.cumsum_with(0, opts).to_vec::<i32>().unwrap(), [9, 7, 4, 0]);
        /// ```
        #[doc(alias = "cumulative_sum")]
        fn cumsum(&self, axis: impl Axis) -> Array;
        /// [`Array::cumsum`] with [`ScanOptions`] (`reverse`, `exclusive`).
        fn cumsum_with(&self, axis: impl Axis, options: ScanOptions) -> Array;
        /// The cumulative product along one axis.
        ///
        /// ```
        /// use nuvec_core::array;
        ///
        /// assert_eq!(array![1, 2, 3].cumprod(..).to_vec::<i32>().unwrap(), [1, 2, 6]);
        /// ```
        #[doc(alias = "cumulative_prod")]
        fn cumprod(&self, axis: impl Axis) -> Array;
        /// [`Array::cumprod`] with [`ScanOptions`].
        fn cumprod_with(&self, axis: impl Axis, options: ScanOptions) -> Array;
        /// The running maximum along one axis (NaN propagates).
        fn cummax(&self, axis: impl Axis) -> Array;
        /// [`Array::cummax`] with [`ScanOptions`].
        fn cummax_with(&self, axis: impl Axis, options: ScanOptions) -> Array;
        /// The running minimum along one axis (NaN propagates).
        fn cummin(&self, axis: impl Axis) -> Array;
        /// [`Array::cummin`] with [`ScanOptions`].
        fn cummin_with(&self, axis: impl Axis, options: ScanOptions) -> Array;
        /// The running `log(Σ exp)` along one axis, in floating point.
        fn logcumsumexp(&self, axis: impl Axis) -> Array;
        /// [`Array::logcumsumexp`] with [`ScanOptions`].
        fn logcumsumexp_with(&self, axis: impl Axis, options: ScanOptions) -> Array;
        /// The array sorted along one axis: ascending, stable, NaN last.
        ///
        /// ```
        /// use nuvec_core::array;
        ///
        /// assert_eq!(array![3, 1, 2].sort(-1).to_vec::<i32>().unwrap(), [1, 2, 3]);
        /// ```
        fn sort(&self, axis: impl Axis) -> Array;
        /// The indices (uint32) that sort the array along one axis, as [`Array::sort`].
        ///
        /// ```
        /// use nuvec_core::array;
        ///
        /// assert_eq!(array![3, 1, 2].argsort(0).to_vec::<u32>().unwrap(), [1, 2, 0]);
        /// ```
        fn argsort(&self, axis: impl Axis) -> Array;
        /// The array partitioned along one axis: the element at `kth` (negative counts from
        /// the end) is the one a sort would put there, smaller ones before, larger ones after.
        fn partition(&self, kth: i32, axis: impl Axis) -> Array;
        /// The indices (uint32) that partition the array, as [`Array::partition`].
        fn argpartition(&self, kth: i32, axis: impl Axis) -> Array;
        /// The `k` largest elements along one axis, in ascending order.
        ///
        /// ```
        /// use nuvec_core::array;
        ///
        /// assert_eq!(array![5, 1, 9, 3, 7].topk(2, 0).to_vec::<i32>().unwrap(), [7, 9]);
        /// ```
        fn topk(&self, k: i32, axis: impl Axis) -> Array;
    }

    /// # Shapes and views
    impl {
        /// The same elements in another shape ([`IntoShape`]: `[b, l, -1]`, one `-1`
        /// inferred). Shares the data when the layout permits.
        ///
        /// ```
        /// use nuvec_core::array;
        ///
        /// let x = array![[1, 2, 3], [4, 5, 6]];
        /// let [b, n] = x.shape_n::<2>().unwrap();
        /// assert_eq!(x.reshape([n, b]).shape(), [3, 2]);
        /// assert_eq!(x.reshape([-1]).shape(), [6]);
        /// ```
        fn reshape(&self, shape: impl IntoShape) -> Array;
        /// The axes reordered: output axis `i` is input axis `axes[i]` (`..` reverses them, as
        /// MLX's default). Shares the data.
        ///
        /// ```
        /// use nuvec_core::{DType, ops::zeros};
        ///
        /// let x = zeros([2, 3, 4], DType::F32);
        /// assert_eq!(x.transpose([0, 2, 1]).shape(), [2, 4, 3]);
        /// assert_eq!(x.transpose(..).shape(), [4, 3, 2]);
        /// ```
        #[doc(alias = "permute_dims")]
        fn transpose(&self, axes: impl Axes) -> Array;
        /// The array presented as the larger `shape` (NumPy broadcasting). Shares the data.
        ///
        /// ```
        /// use nuvec_core::array;
        ///
        /// assert_eq!(array![1, 2].broadcast_to([3, 2]).shape(), [3, 2]);
        /// ```
        fn broadcast_to(&self, shape: impl IntoShape) -> Array;
        /// Size-1 dimensions inserted at `axes` (positions in the result). Shares the data.
        ///
        /// ```
        /// use nuvec_core::array;
        ///
        /// assert_eq!(array![1, 2].expand_dims([0, -1]).shape(), [1, 2, 1]);
        /// ```
        fn expand_dims(&self, axes: impl Axes) -> Array;
        /// Size-1 dimensions removed: the given `axes`, or all of them for `..`. Shares the
        /// data.
        ///
        /// ```
        /// use nuvec_core::array;
        ///
        /// assert_eq!(array![[[1], [2]]].squeeze(..).shape(), [2]);
        /// ```
        fn squeeze(&self, axes: impl Axes) -> Array;
        /// Each element repeated `repeats` times along one axis (`..`: the flattened array).
        ///
        /// ```
        /// use nuvec_core::array;
        ///
        /// assert_eq!(array![1, 2].repeat(2, 0).to_vec::<i32>().unwrap(), [1, 1, 2, 2]);
        /// ```
        fn repeat(&self, repeats: i32, axis: impl Axis) -> Array;
        /// The array split into `parts` equal parts along `axis` (views); `parts` failed
        /// arrays if the axis does not divide.
        ///
        /// ```
        /// use nuvec_core::array;
        ///
        /// let parts = array![1, 2, 3, 4, 5, 6].split(3, 0);
        /// assert_eq!(parts[2].to_vec::<i32>().unwrap(), [5, 6]);
        /// ```
        fn split(&self, parts: i32, axis: impl Axis) -> Vec<Array>;
        /// The array split before each of the (non-decreasing) positions `indices` along
        /// `axis`: `indices.len() + 1` views.
        ///
        /// ```
        /// use nuvec_core::array;
        ///
        /// let parts = array![1, 2, 3, 4].split_at(&[1, 3], 0);
        /// assert_eq!(parts[1].to_vec::<i32>().unwrap(), [2, 3]);
        /// ```
        fn split_at(&self, indices: &[i32], axis: impl Axis) -> Vec<Array>;
    }

    /// # Gathers and scatters
    ///
    /// See also [`Array::i`] and [`Array::at`].
    impl {
        /// The elements at `indices` along one axis (`..`: the flattened array): the axis is
        /// replaced by `indices`' dimensions (MLX's `take`). Negative indices count from the
        /// end.
        ///
        /// ```
        /// use nuvec_core::array;
        ///
        /// let table = array![[0.0, 0.5], [1.0, 1.5], [2.0, 2.5]];
        /// let rows = table.take(&array![2, 0], 0);
        /// assert_eq!(rows.to_vec::<f32>().unwrap(), [2.0, 2.5, 0.0, 0.5]);
        /// ```
        fn take(&self, indices: &Array, axis: impl Axis) -> Array;
        /// The elements at `indices` along `axis` (MLX's `take_along_axis`).
        ///
        /// ```
        /// use nuvec_core::array;
        ///
        /// let a = array![[10.0, 20.0], [30.0, 40.0]];
        /// let i = array![[1], [0]];
        /// assert_eq!(a.take_along_axis(&i, 1).to_vec::<f32>().unwrap(), [20.0, 30.0]);
        /// ```
        fn take_along_axis(&self, indices: &Array, axis: impl Axis) -> Array;
        /// A copy with `values` placed at `indices` along `axis` (MLX's `put_along_axis`).
        ///
        /// ```
        /// use nuvec_core::array;
        ///
        /// let a = array![0, 0, 0, 0];
        /// let b = a.put_along_axis(&array![3, -4], &array![7, 9], 0);
        /// assert_eq!(b.to_vec::<i32>().unwrap(), [9, 0, 0, 7]);
        /// ```
        fn put_along_axis(&self, indices: &Array, values: impl Into<ScalarOrArray>, axis: impl Axis) -> Array;
        /// A copy with `values` added at `indices` along `axis`; repeated indices accumulate.
        ///
        /// ```
        /// use nuvec_core::array;
        ///
        /// let a = array![0, 0];
        /// assert_eq!(a.scatter_add_along_axis(&array![1, 1], 5, 0).to_vec::<i32>().unwrap(), [0, 10]);
        /// ```
        fn scatter_add_along_axis(&self, indices: &Array, values: impl Into<ScalarOrArray>, axis: impl Axis) -> Array;
        /// A copy with `values` combined by `reduce` at `indices` along `axis`; see
        /// [`scatter_along_axis`].
        ///
        /// ```
        /// use nuvec_core::{ScatterReduce, array};
        ///
        /// let a = array![0, 0];
        /// assert_eq!(a.scatter_along_axis(&array![1, 1], &array![3, 9], 0, ScatterReduce::Max).to_vec::<i32>().unwrap(), [0, 9]);
        /// ```
        fn scatter_along_axis(&self, indices: &Array, values: impl Into<ScalarOrArray>, axis: impl Axis, reduce: ScatterReduce) -> Array;
    }

    /// # Quantization and convolution
    impl {
        /// The matrix quantized along its last axis (MLX's `quantize`): affine with
        /// `Quant::affine(group_size, bits)`, or a floating-point mode (`QuantMode::Mxfp4`,
        /// `Mxfp8`, `Nvfp4`, whose codes and scales equal MLX's Metal quantizer's).
        ///
        /// ```
        /// use nuvec_core::{DType, Quant, QuantMode, ops::ones};
        ///
        /// let q = ones([2, 64], DType::F32).quantize(Quant::affine(64, 4));
        /// assert_eq!((q.weight.shape(), q.scales.shape()), (&[2, 8][..], &[2, 1][..]));
        /// assert_eq!(q.biases.unwrap().shape(), [2, 1]);
        ///
        /// // MXFP4: E2M1 codes, one uint8 E8M0 scale per 32 values, no biases.
        /// let q = ones([2, 64], DType::F32).quantize(QuantMode::Mxfp4);
        /// assert_eq!((q.weight.shape(), q.scales.shape()), (&[2, 8][..], &[2, 2][..]));
        /// assert_eq!((q.scales.dtype(), q.biases.is_none()), (DType::U8, true));
        /// let y = ones([1, 64], DType::F32).quantized_matmul(&q, true);
        /// assert_eq!(y.to_vec::<f32>().unwrap(), [64.0, 64.0]);
        /// ```
        fn quantize(&self, quant: impl Into<Quant>) -> Quantized;
        /// `self · dequantize(w)ᵀ` (`transpose`) or `self · dequantize(w)`. Up to
        /// [`ROW_INDEPENDENT_ROWS`](crate::ROW_INDEPENDENT_ROWS) rows run as
        /// matrix-vector products, each row with the bits of its own product. Affine
        /// promotes `self` and the scales to one dtype; the floating-point modes keep
        /// `self`'s dtype.
        ///
        /// # Memory
        ///
        /// On little-endian CPUs, a contiguous float32 vector or `[1, K]` input
        /// with contiguous transposed affine four-bit weights (group 64, one
        /// matrix) reads codes directly. Other CPU paths restore dense weights.
        ///
        /// On Metal, no scratch except quantized split-K (many rows, transposed weights, one batch):
        /// `split × M × N × 4` bytes, `split = min(512 / tiles, K / max(group, 32))`
        /// reduced until it divides `K` (`tiles = ⌈M/32⌉·⌈N/32⌉`).
        fn quantized_matmul(&self, w: &Quantized, transpose: bool) -> Array;
        /// Quantized products of gathered matrices (MLX's `gather_qmm`). Indices count from
        /// 0, and one past the end takes the last matrix. Up to
        /// `ROW_INDEPENDENT_ROWS` tokens of up to 8 experts run one product per row, sorted
        /// or not, each with the bits of its own product.
        ///
        /// # Memory
        ///
        /// With sorted indices over many rows: where each expert's rows start (an int32 per
        /// expert); otherwise none.
        fn gather_qmm(&self, w: &Quantized, lhs_indices: Option<&Array>, rhs_indices: Option<&Array>, options: GatherQmm) -> Array;
        /// The bits reinterpreted as `dtype` (MLX's `view`): the same shape when the element
        /// sizes agree, else the last dimension scaled by their ratio (it must divide). Shares
        /// the buffer when the array is row-contiguous (or the sizes agree); copies otherwise.
        ///
        /// ```
        /// use nuvec_core::{DType, array};
        ///
        /// let bytes = array![[1u8, 0, 0, 0, 2, 0, 0, 0]];
        /// assert_eq!(bytes.view(DType::U32).to_vec::<u32>().unwrap(), [1, 2]);
        /// ```
        fn view(&self, dtype: DType) -> Array;
        /// The floats as E4M3 bytes (uint8; MLX's `to_fp8`): rounded to nearest even,
        /// saturating overflow and infinities at ±448 and encoding NaNs as E4M3 NaNs.
        /// There is no fp8 dtype; [`Array::from_fp8`] restores floats.
        ///
        /// ```
        /// use nuvec_core::{DType, array};
        ///
        /// let codes = array![1.0, 448.0, 500.0, -3.3].to_fp8();
        /// assert_eq!(codes.to_vec::<u8>().unwrap(), [56, 126, 126, 197]);
        /// assert_eq!(codes.from_fp8(DType::F32).to_vec::<f32>().unwrap()[1], 448.0);
        /// ```
        fn to_fp8(&self) -> Array;
        /// E4M3 bytes (uint8) as `dtype` floats (MLX's `from_fp8`).
        fn from_fp8(&self, dtype: DType) -> Array;
        /// Products of gathered matrices (MLX's `gather_mm`). Indices count from 0, and one
        /// past the end takes the last matrix. One row per output batch
        /// (up to `ROW_INDEPENDENT_ROWS` tokens of up to 8 experts) runs MLX's gathered
        /// matrix-vector kernels, each row with the bits of its own product.
        ///
        /// # Memory
        ///
        /// As [`Array::gather_qmm`]: the sorted path's offsets; otherwise none
        /// (operands that are not row-major are copied first).
        fn gather_mm(&self, b: &Array, lhs_indices: Option<&Array>, rhs_indices: Option<&Array>, sorted_indices: bool) -> Array;
        /// A 1-D convolution of `self` (`[N, L, C_in]`) with `weight` (`[C_out, K, C_in /
        /// groups]`).
        ///
        /// ```
        /// use nuvec_core::array;
        ///
        /// let x = array![[[1.0], [2.0], [3.0]]]; // [1, 3, 1]
        /// let w = array![[[1.0], [1.0]]]; // [1, 2, 1]
        /// assert_eq!(x.conv1d(&w, 1, 0, 1, 1).to_vec::<f32>().unwrap(), [3.0, 5.0]);
        /// ```
        fn conv1d(&self, weight: &Array, stride: i32, padding: i32, dilation: i32, groups: i32) -> Array;
    }

    /// # Creation from an existing array
    impl {
        /// Zeros of this array's shape and dtype.
        ///
        /// ```
        /// use nuvec_core::array;
        ///
        /// assert_eq!(array![1u8, 2].zeros_like().to_vec::<u8>().unwrap(), [0, 0]);
        /// ```
        fn zeros_like(&self) -> Array;
        /// Ones of this array's shape and dtype.
        fn ones_like(&self) -> Array;
        /// `value` (a weak scalar takes this array's dtype) in this array's shape and dtype.
        ///
        /// ```
        /// use nuvec_core::array;
        ///
        /// assert_eq!(array![1.0, 2.0].full_like(7).to_vec::<f32>().unwrap(), [7.0, 7.0]);
        /// ```
        fn full_like(&self, value: impl Into<ScalarOrArray>) -> Array;
    }
}

/// # Shortcuts
impl Array {
    /// The array with all axes reversed (the matrix transpose for 2-D arrays). Shares the
    /// data.
    ///
    /// ```
    /// use nuvec_core::array;
    ///
    /// assert_eq!(array![[1, 2, 3]].t().shape(), [3, 1]);
    /// ```
    #[track_caller]
    pub fn t(&self) -> Array {
        transpose(self, ..)
    }

    /// The array split into `N` equal parts along `axis`, for destructuring:
    /// `let [q, gate] = qg.split_n::<2>(-1);`. `N` failed arrays if the axis does not divide.
    ///
    /// ```
    /// use nuvec_core::array;
    ///
    /// let qg = array![[1.0, 2.0, 3.0, 4.0]];
    /// let [q, g] = qg.split_n::<2>(-1);
    /// assert_eq!((q.shape(), g.to_vec::<f32>().unwrap()), (&[1, 2][..], vec![3.0, 4.0]));
    /// ```
    #[track_caller]
    pub fn split_n<const N: usize>(&self, axis: impl Axis) -> [Array; N] {
        split_n::<N>(self, axis)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn located_failures() {
        let a = zeros([2, 3], DType::F32);
        let b = zeros([4, 5], DType::F32);
        let line = line!() + 1;
        let c = a.matmul(&b);
        let err = c.clone().check().unwrap_err();
        assert_eq!(err.op_name(), Some("matmul"));
        let at = err.location().unwrap();
        assert!(at.file().ends_with("ops.rs") && at.line() == line, "{err}");
        // Sticky: the first error wins.
        let d = (c.exp() + 1.0).sum(-1);
        assert_eq!(d.check().unwrap_err(), err);
    }

    #[test]
    fn empty_axes_reduce_nothing() {
        let x = Array::from_slice(&[1i8, 2, 3, 4], [2, 2]);
        let s = x.sum([]);
        assert_eq!((s.shape(), s.dtype()), (&[2, 2][..], DType::I8));
        assert_eq!(x.all(Vec::<i32>::new()).dtype(), DType::Bool);
        assert_eq!(x.mean([]).dtype(), DType::F32);
        assert_eq!(x.sum(..).item::<i32>().unwrap(), 10);
        // Integers never wrap in the variance (computed in float).
        let v = Array::from([100i8, -100, 50])
            .var(..)
            .item::<f32>()
            .unwrap();
        assert!((v - 7222.222).abs() < 0.01, "{v}");
    }
}
