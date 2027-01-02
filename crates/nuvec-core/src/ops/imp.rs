//! Array operations.
//!
//! Following MLX, operations promote operand types and broadcast shapes here, by inserting
//! `AsType` and `Broadcast` nodes, so primitives always see operands of equal shape and
//! dtype. Views (`reshape`, `transpose`, `slice`, `broadcast_to`, `expand_dims`,
//! `squeeze`) share their input's data whenever the layout permits.

use std::ops::{Add, Div, Mul, Neg, Sub};
use std::panic::Location;

use crate::buffer::Buffer;
use crate::cast::{Canon, Scalar, with_type};
use crate::primitive::{ArgReduceOp, BinaryOp, Primitive, ReduceOp, UnaryOp};
use crate::scalar::{ScalarOperand, ScalarOrArray, resolve};
use crate::shape::{self, Shape};
use crate::view::{self, SliceArg};
use crate::{
    Array, Category, Complex64, DType, Error, Result, at_least_float, bf16, f16, promote_types,
};
use smallvec::SmallVec;

fn single(primitive: Primitive, inputs: impl crate::array::IntoInputs) -> Result<Array> {
    Array::from_op_single(primitive, inputs)
}

// ── Element-wise binary ─────────────────────────────────────────────────────

pub(crate) fn binary(op: BinaryOp, a: &Array, b: &Array) -> Result<Array> {
    let mut dtype = promote_types(a.dtype(), b.dtype());
    if matches!(
        op,
        BinaryOp::Divide | BinaryOp::LogAddExp | BinaryOp::ArcTan2
    ) {
        dtype = at_least_float(dtype);
    }
    if op.is_bitwise() && matches!(dtype.category(), Category::Float | Category::Complex) {
        return Err(Error::unsupported_dtype(op.name(), dtype));
    }
    if matches!(op, BinaryOp::LeftShift | BinaryOp::RightShift) && dtype == DType::Bool {
        // MLX shifts booleans as uint8.
        dtype = DType::U8;
    }
    let real = matches!(
        op,
        BinaryOp::FloorDivide | BinaryOp::Remainder | BinaryOp::ArcTan2
    );
    if real && dtype == DType::Complex64 {
        return Err(Error::unsupported_dtype(op.name(), dtype));
    }
    let shape = view::broadcast_shapes(op.name(), a.dims(), b.dims())?;
    let a = broadcast_to(&astype(a, dtype)?, &shape)?;
    let b = broadcast_to(&astype(b, dtype)?, &shape)?;
    single(Primitive::Binary(op), [a, b])
}

macro_rules! binary_fn {
    ($($(#[$doc:meta])* $name:ident => $op:ident;)*) => {$(
        $(#[$doc])*
        pub(crate) fn $name(a: impl Into<ScalarOrArray>, b: impl Into<ScalarOrArray>) -> Result<Array> {
            let (a, b) = resolve(a.into(), b.into())?;
            binary(BinaryOp::$op, &a, &b)
        }
    )*};
}

// Every binary function accepts arrays or Rust numbers for either operand; numbers are weak
// and adapt to the array operand (see [`ScalarOrArray`]).
binary_fn! {
    /// Element-wise `a + b`, with promotion and broadcasting. Integers wrap; for booleans
    /// this is logical OR.
    add => Add;
    /// Element-wise `a - b`, with promotion and broadcasting. Integers wrap; for booleans
    /// this is logical XOR.
    subtract => Subtract;
    /// Element-wise `a * b`, with promotion and broadcasting. Integers wrap; for booleans
    /// this is logical AND.
    multiply => Multiply;
    /// Element-wise true division `a / b`. Integer operands are promoted to floating point.
    divide => Divide;
    /// Element-wise maximum; NaN propagates.
    maximum => Maximum;
    /// Element-wise minimum; NaN propagates.
    minimum => Minimum;
    /// Element-wise `a == b` as a bool array.
    equal => Equal;
    /// Element-wise `a != b` as a bool array.
    not_equal => NotEqual;
    /// Element-wise `a < b` as a bool array.
    less => Less;
    /// Element-wise `a <= b` as a bool array.
    less_equal => LessEqual;
    /// Element-wise `a > b` as a bool array.
    greater => Greater;
    /// Element-wise `a >= b` as a bool array.
    greater_equal => GreaterEqual;
}

// ── Element-wise unary ──────────────────────────────────────────────────────

pub(crate) fn unary(op: UnaryOp, a: &Array) -> Result<Array> {
    let dtype = if op.is_transcendental() {
        at_least_float(a.dtype())
    } else {
        a.dtype()
    };
    if op.is_rounding() && !matches!(dtype.category(), Category::Float | Category::Complex) {
        // Integers and booleans are their own floor, ceiling and rounding (MLX).
        return Ok(a.clone());
    }
    let unsupported = match op {
        UnaryOp::Negative => dtype == DType::Bool,
        UnaryOp::BitwiseInvert if dtype.category() == Category::Float => true,
        op => dtype == DType::Complex64 && !op.takes_complex(),
    };
    if unsupported {
        return Err(Error::unsupported_dtype(op.name(), dtype));
    }
    single(Primitive::Unary(op), [astype(a, dtype)?])
}

/// Element-wise complex conjugate. Real arrays are returned unchanged.
pub(crate) fn conjugate(a: &Array) -> Result<Array> {
    if a.dtype() != DType::Complex64 {
        return Ok(a.clone());
    }
    unary(UnaryOp::Conjugate, a)
}

/// Element-wise sign: `-1`, `0` or `1` in `a`'s dtype, as MLX's `sign` (`(a > 0) - (a < 0)`,
/// so NaN gives 0). Unsigned integers and booleans give `a != 0`, complex numbers
/// `a / |a|`.
pub(crate) fn sign(a: &Array) -> Result<Array> {
    let dtype = a.dtype();
    match dtype.category() {
        Category::Complex => {
            let a = stop_gradient(a)?;
            let magnitude = abs(&a)?;
            let unit = divide(&a, &astype(&magnitude, dtype)?)?;
            where_(equal(&magnitude, 0)?, 0, &unit)
        }
        Category::Bool | Category::Unsigned => astype(&greater(a, 0)?, dtype),
        _ => subtract(
            astype(&greater(a, 0)?, dtype)?,
            astype(&less(a, 0)?, dtype)?,
        ),
    }
}

macro_rules! unary_fn {
    ($($(#[$doc:meta])* $name:ident => $op:ident;)*) => {$(
        $(#[$doc])*
        pub(crate) fn $name(a: &Array) -> Result<Array> {
            unary(UnaryOp::$op, a)
        }
    )*};
}

unary_fn! {
    /// Element-wise `-a`. Integers wrap. Not defined for booleans.
    negative => Negative;
    /// Element-wise absolute value; the float32 magnitude for complex numbers.
    abs => Abs;
    /// Element-wise `e^a`, in at least float32.
    exp => Exp;
    /// Element-wise natural logarithm, in at least float32.
    log => Log;
    /// Element-wise square root, in at least float32.
    sqrt => Sqrt;
    /// Element-wise sine, in at least float32.
    sin => Sin;
    /// Element-wise cosine, in at least float32.
    cos => Cos;
    /// Element-wise hyperbolic tangent, in at least float32.
    tanh => Tanh;
    /// Element-wise logistic function `1 / (1 + e^-a)`, in at least float32.
    sigmoid => Sigmoid;
    /// Element-wise inverse error function, in at least float32.
    erfinv => ErfInv;
    /// Element-wise error function, in at least float32.
    erf => Erf;
    /// Element-wise `e^a − 1`, in at least float32.
    expm1 => Expm1;
    /// Element-wise `ln(1 + a)`, in at least float32.
    log1p => Log1p;
    /// Element-wise base-2 logarithm, in at least float32.
    log2 => Log2;
    /// Element-wise base-10 logarithm, in at least float32.
    log10 => Log10;
    /// Element-wise tangent, in at least float32.
    tan => Tan;
    /// Element-wise hyperbolic sine, in at least float32.
    sinh => Sinh;
    /// Element-wise hyperbolic cosine, in at least float32.
    cosh => Cosh;
    /// Element-wise inverse cosine, in at least float32.
    arccos => ArcCos;
    /// Element-wise inverse hyperbolic cosine, in at least float32.
    arccosh => ArcCosh;
    /// Element-wise inverse sine, in at least float32.
    arcsin => ArcSin;
    /// Element-wise inverse hyperbolic sine, in at least float32.
    arcsinh => ArcSinh;
    /// Element-wise inverse tangent, in at least float32.
    arctan => ArcTan;
    /// Element-wise inverse hyperbolic tangent, in at least float32.
    arctanh => ArcTanh;
    /// Element-wise `1 / √a`, in at least float32.
    rsqrt => Rsqrt;
    /// Element-wise floor; integers and booleans unchanged.
    floor => Floor;
    /// Element-wise ceiling; integers and booleans unchanged.
    ceil => Ceil;
    /// Element-wise rounding to the nearest integer, ties to even; integers unchanged.
    round => Round;
    /// Element-wise `~a` of integers or booleans.
    bitwise_invert => BitwiseInvert;
}

/// Whether the row kernels (softmax, log-sum-exp) take `a` over its last axis.
fn rows_on_gpu(a: &Array) -> bool {
    let axis = a.dims().last().copied().unwrap_or(1);
    crate::fast::imp::rows_on_gpu(a.dtype(), a.size(), axis)
}

/// `log(sum(exp(a)))` over `axes` (all axes if empty), computed stably as MLX does: the
/// maximum is subtracted first (without gradient), and rows whose maximum is infinite
/// return that maximum.
pub(crate) fn logsumexp(a: &Array, axes: &[isize], keepdims: bool) -> Result<Array> {
    let a = astype(a, at_least_float(a.dtype()))?;
    if last_axis_only(&a, axes) && rows_on_gpu(&a) {
        let out = single(Primitive::Fast(crate::fast::imp::FastOp::LogSumExp), [a])?;
        return if keepdims {
            Ok(out)
        } else {
            squeeze(&out, axes)
        };
    }
    let maxval = stop_gradient(&max(&a, axes, true)?)?;
    let out = log(&sum(&exp(&subtract(&a, &maxval)?)?, axes, true)?)?;
    let out = add(&out, &maxval)?;
    let out = where_(equal(&abs(&maxval)?, f64::INFINITY)?, &maxval, &out)?;
    if keepdims {
        Ok(out)
    } else {
        squeeze(&out, axes)
    }
}

/// `exp(a) / sum(exp(a))` over `axes` (all axes if empty), with the maximum subtracted
/// first (without gradient), as MLX does: in the input's type, or with `precise` in float32
/// and rounded once.
pub(crate) fn softmax(a: &Array, axes: &[isize], precise: bool) -> Result<Array> {
    let a = astype(a, at_least_float(a.dtype()))?;
    if a.size() == 0 {
        // The sum checks the axes.
        return sum(&a, axes, true).map(|_| a);
    }
    let op = crate::fast::imp::FastOp::Softmax { precise };
    if last_axis_only(&a, axes) && op.has_kernel(std::slice::from_ref(&a)) {
        return single(Primitive::Fast(op), [a]);
    }
    let wide = match a.dtype() {
        DType::F16 | DType::BF16 if precise => astype(&a, DType::F32)?,
        _ => a.clone(),
    };
    let maxval = stop_gradient(&max(&wide, axes, true)?)?;
    let ex = exp(&subtract(&wide, &maxval)?)?;
    astype(&divide(&ex, sum(&ex, axes, true)?)?, a.dtype())
}

/// Whether `axes` (all if empty) reduce the last axis and otherwise only axes of size 1:
/// MLX's condition for its last-axis softmax and log-sum-exp kernels.
fn last_axis_only(a: &Array, axes: &[isize]) -> bool {
    let n = a.ndim() as isize;
    let all: Vec<isize> = if axes.is_empty() {
        (0..n).collect()
    } else {
        axes.to_vec()
    };
    n > 0
        && a.dtype() != DType::Complex64
        && all.iter().all(|&ax| (-n..n).contains(&ax))
        && all.iter().any(|&ax| ax.rem_euclid(n) == n - 1)
        && all
            .iter()
            .all(|&ax| ax.rem_euclid(n) == n - 1 || a.dims()[ax.rem_euclid(n) as usize] == 1)
}

/// Element-wise selection: `a` where `condition` is true, otherwise `b`.
///
/// `condition` is converted to bool (non-zero is true); `a` and `b` are promoted to a
/// common type; all three are broadcast together. Numbers are accepted for any operand
/// (weak, as in [`ScalarOrArray`]).
pub(crate) fn where_(
    condition: impl Into<ScalarOrArray>,
    a: impl Into<ScalarOrArray>,
    b: impl Into<ScalarOrArray>,
) -> Result<Array> {
    let (a, b) = resolve(a.into(), b.into())?;
    let condition = condition.into().into_array(None)?;
    let (condition, a, b) = (&condition, &a, &b);
    let dtype = promote_types(a.dtype(), b.dtype());
    let shape = view::broadcast_shapes("where", condition.dims(), a.dims())?;
    let shape = view::broadcast_shapes("where", &shape, b.dims())?;
    let condition = broadcast_to(&astype(condition, DType::Bool)?, &shape)?;
    let a = broadcast_to(&astype(a, dtype)?, &shape)?;
    let b = broadcast_to(&astype(b, dtype)?, &shape)?;
    single(Primitive::Select, [condition, a, b])
}

/// Converts the elements to `dtype`. Float-to-integer conversion saturates (NaN becomes
/// 0); conversion to bool tests for non-zero; complex-to-real keeps the real part.
pub(crate) fn astype(a: &Array, dtype: DType) -> Result<Array> {
    if a.dtype() == dtype {
        return Ok(a.clone());
    }
    single(Primitive::AsType(dtype), [a.clone()])
}

// ── Views ───────────────────────────────────────────────────────────────────

/// The same elements in another shape; one dimension may be `-1` (inferred). Shares the
/// data when the layout permits, otherwise copies.
pub(crate) fn reshape(a: &Array, shape: &[isize]) -> Result<Array> {
    if a.ndim() == 1 && shape == [-1] {
        return Ok(a.clone());
    }
    let shape = view::infer_shape(a.size(), shape)?;
    reshape_to(a, shape)
}

pub(crate) fn reshape_to(a: &Array, shape: Shape) -> Result<Array> {
    // On other lengths the same sizes can be another shape.
    if a.dims() == shape.as_slice() && !crate::transforms::dynamic_shape(a) {
        return Ok(a.clone());
    }
    single(Primitive::Reshape(shape), [a.clone()])
}

/// Reorders the axes: output axis `i` is input axis `axes[i]`. Shares the data.
pub(crate) fn transpose(a: &Array, axes: &[usize]) -> Result<Array> {
    view::check_permutation(axes, a.ndim())?;
    if axes.iter().enumerate().all(|(i, &axis)| i == axis) {
        return Ok(a.clone());
    }
    single(Primitive::Transpose(axes.into()), [a.clone()])
}

/// Selects `start:stop:step` in every dimension, with Python semantics (negative indices
/// count from the end, bounds are clamped, steps may be negative). Shares the data.
pub(crate) fn slice(a: &Array, args: &[SliceArg]) -> Result<Array> {
    let dims = view::normalize_slice(a.dims(), args)?;
    let full = dims
        .iter()
        .zip(a.dims())
        .all(|(d, &n)| d.start == 0 && d.step == 1 && d.len == n);
    // On other shapes only `..` keeps every element.
    let same = |a: &Array| {
        args.iter().all(|s| *s == SliceArg::full()) || !crate::transforms::dynamic_shape(a)
    };
    if full && same(a) {
        return Ok(a.clone());
    }
    let primitive = Primitive::Slice {
        start: dims.iter().map(|d| d.start).collect(),
        step: dims.iter().map(|d| d.step).collect(),
        len: dims.iter().map(|d| d.len).collect(),
    };
    single(primitive, [a.clone()])
}

/// `a` unchanged, but no gradient flows through it in [`crate::vjp`], [`crate::jvp`] and
/// A copy of `a` with the region selected as by [`slice()`] replaced by `update` (MLX's
/// `slice_update`, `a[...] = update`): `update` broadcasts to the region's shape and takes
/// `a`'s dtype.
pub(crate) fn slice_update(a: &Array, update: &Array, args: &[SliceArg]) -> Result<Array> {
    let dims = view::normalize_slice(a.dims(), args)?;
    let len: Vec<usize> = dims.iter().map(|d| d.len).collect();
    let update = broadcast_to(&astype(update, a.dtype())?, &len)?;
    single(
        Primitive::SliceUpdate {
            start: dims.iter().map(|d| d.start).collect(),
            step: dims.iter().map(|d| d.step).collect(),
            len,
        },
        vec![a.clone(), update],
    )
}

/// [`crate::grad`]. Shares the data.
pub(crate) fn stop_gradient(a: &Array) -> Result<Array> {
    single(Primitive::StopGradient, [a.clone()])
}

/// Presents `a` as the larger `shape` (NumPy broadcasting rules). Shares the data.
pub(crate) fn broadcast_to(a: &Array, shape: &[usize]) -> Result<Array> {
    if a.dims() == shape {
        return Ok(a.clone());
    }
    single(Primitive::Broadcast(shape.into()), [a.clone()])
}

/// Inserts a dimension of size 1 at `axis` (negative counts from the end of the result).
/// Shares the data.
pub(crate) fn expand_dims(a: &Array, axis: isize) -> Result<Array> {
    let axis = view::normalize_axis(axis, a.ndim() + 1)?;
    single(
        Primitive::ExpandDims(smallvec::smallvec![axis]),
        [a.clone()],
    )
}

/// Inserts dimensions of size 1 at the result's sorted, unique `axes`. Shares the data.
pub(crate) fn expand_dims_at(a: &Array, axes: Vec<usize>) -> Result<Array> {
    if axes.is_empty() {
        return Ok(a.clone());
    }
    single(Primitive::ExpandDims(axes.into()), [a.clone()])
}

/// Removes dimensions of size 1: the given `axes`, or all of them if `axes` is empty.
/// Shares the data.
pub(crate) fn squeeze(a: &Array, axes: &[isize]) -> Result<Array> {
    let mut remove: SmallVec<[bool; 8]> = SmallVec::from_elem(axes.is_empty(), a.ndim());
    for &axis in axes {
        let i = view::normalize_axis(axis, a.ndim())?;
        if a.dims()[i] != 1 {
            return Err(Error::InvalidArgument(format!(
                "cannot squeeze axis {axis} of size {} in shape {:?}",
                a.dims()[i],
                a.dims()
            )));
        }
        remove[i] = true;
    }
    let axes: Shape = (0..a.ndim())
        .filter(|&i| remove[i] && a.dims()[i] == 1)
        .collect();
    if axes.is_empty() {
        return Ok(a.clone());
    }
    single(Primitive::Squeeze(axes), [a.clone()])
}

// ── Reductions ──────────────────────────────────────────────────────────────

/// Sorted, unique axes; an empty list means every axis.
fn normalize_axes(a: &Array, axes: &[isize]) -> Result<Shape> {
    if axes.is_empty() {
        return Ok((0..a.ndim()).collect());
    }
    let mut out = axes
        .iter()
        .map(|&axis| view::normalize_axis(axis, a.ndim()))
        .collect::<Result<Shape>>()?;
    out.sort_unstable();
    if let Some(w) = out.windows(2).find(|w| w[0] == w[1]) {
        return Err(Error::invalid_axis("axes", w[0] as i64, a.ndim()));
    }
    Ok(out)
}

/// `out` with the (size-1) `axes` removed, unless `keepdims`.
fn finish_reduction(out: Array, axes: &[usize], keepdims: bool) -> Result<Array> {
    if keepdims || axes.is_empty() {
        return Ok(out);
    }
    let mut axes = Shape::from_slice(axes);
    axes.sort_unstable();
    axes.dedup();
    single(Primitive::Squeeze(axes), [out])
}

fn reduction(
    op: ReduceOp,
    a: &Array,
    axes: &[isize],
    keepdims: bool,
    dtype: DType,
) -> Result<Array> {
    let axes = normalize_axes(a, axes)?;
    let ordered = matches!(op, ReduceOp::Max | ReduceOp::Min);
    if ordered && axes.iter().any(|&d| a.dims()[d] == 0) {
        return Err(Error::InvalidArgument(format!(
            "{}: cannot reduce a zero-length axis (no identity)",
            op.name()
        )));
    }
    let a = astype(a, dtype)?;
    if axes.is_empty() {
        return Ok(a); // a 0-D array: nothing to reduce
    }
    let out = single(
        Primitive::Reduce {
            op,
            axes: axes.clone(),
        },
        [a],
    )?;
    finish_reduction(out, &axes, keepdims)
}

/// The type sums and products accumulate into, as in MLX: small integers widen.
pub(crate) fn widened(dtype: DType) -> DType {
    match (dtype.category(), dtype.size()) {
        (Category::Bool, _) => DType::I32,
        (Category::Signed, 1..=4) => DType::I32,
        (Category::Signed, _) => DType::I64,
        (Category::Unsigned, 1..=4) => DType::U32,
        (Category::Unsigned, _) => DType::U64,
        _ => dtype,
    }
}

/// Sum over `axes` (empty = all). Integers and bools widen to 32 or 64 bits (as in MLX);
/// half and single precision accumulate in double precision.
pub(crate) fn sum(a: &Array, axes: &[isize], keepdims: bool) -> Result<Array> {
    reduction(ReduceOp::Sum, a, axes, keepdims, widened(a.dtype()))
}

/// Product over `axes` (empty = all), with the same widening as [`sum`].
pub(crate) fn prod(a: &Array, axes: &[isize], keepdims: bool) -> Result<Array> {
    reduction(ReduceOp::Prod, a, axes, keepdims, widened(a.dtype()))
}

/// Maximum over `axes` (empty = all); NaN propagates. Zero-length axes are an error.
pub(crate) fn max(a: &Array, axes: &[isize], keepdims: bool) -> Result<Array> {
    reduction(ReduceOp::Max, a, axes, keepdims, a.dtype())
}

/// Minimum over `axes` (empty = all); NaN propagates. Zero-length axes are an error.
pub(crate) fn min(a: &Array, axes: &[isize], keepdims: bool) -> Result<Array> {
    reduction(ReduceOp::Min, a, axes, keepdims, a.dtype())
}

/// Whether every element over `axes` (empty = all) is non-zero.
pub(crate) fn all(a: &Array, axes: &[isize], keepdims: bool) -> Result<Array> {
    reduction(ReduceOp::And, a, axes, keepdims, DType::Bool)
}

/// Whether any element over `axes` (empty = all) is non-zero.
pub(crate) fn any(a: &Array, axes: &[isize], keepdims: bool) -> Result<Array> {
    reduction(ReduceOp::Or, a, axes, keepdims, DType::Bool)
}

/// Mean over `axes` (empty = all), in at least float32. Empty reductions are NaN.
pub(crate) fn mean(a: &Array, axes: &[isize], keepdims: bool) -> Result<Array> {
    let dtype = at_least_float(a.dtype());
    let scale = number_of_elements(a, &normalize_axes(a, axes)?, true, dtype)?;
    multiply(&sum(a, axes, keepdims)?, &scale)
}

/// The number of elements of `a` over `axes` (sorted), or its reciprocal, as a scalar: a
/// constant, or the recorded count while a shapeless `compile` traces `a`.
pub(crate) fn number_of_elements(
    a: &Array,
    axes: &[usize],
    inverted: bool,
    dtype: DType,
) -> Result<Array> {
    if crate::transforms::dynamic_shape(a) {
        let axes = axes.into();
        return single(
            Primitive::NumberOfElements {
                axes,
                inverted,
                dtype,
            },
            [a.clone()],
        );
    }
    crate::graph::element_count(a.dims(), axes, inverted, dtype)
}

/// `a` broadcast to `like`'s shape. While a shapeless `compile` traces, a selection: an
/// element-wise operation, whose replay follows `like`.
pub(crate) fn broadcast_like(a: &Array, like: &Array) -> Result<Array> {
    if a.dtype() == like.dtype() && crate::transforms::dynamic_shape(like) {
        return where_(&scalar(1.0, DType::Bool)?, a, like);
    }
    broadcast_to(a, like.dims())
}

fn arg_reduction(op: ArgReduceOp, a: &Array, axis: Option<isize>, keepdims: bool) -> Result<Array> {
    let Some(axis) = axis else {
        // Over the flattened array; with keepdims the result has one size-1 dimension per
        // input dimension.
        let flat = arg_reduction(op, &reshape(a, &[-1])?, Some(0), false)?;
        return if keepdims {
            reshape_to(&flat, smallvec::smallvec![1; a.ndim()])
        } else {
            Ok(flat)
        };
    };
    let axis = view::normalize_axis(axis, a.ndim())?;
    if a.dims()[axis] == 0 {
        return Err(Error::InvalidArgument(format!(
            "{}: cannot reduce a zero-length axis",
            op.name()
        )));
    }
    let out = single(Primitive::ArgReduce { op, axis }, [a.clone()])?;
    finish_reduction(out, &[axis], keepdims)
}

/// Index (uint32) of the maximum along `axis`, or over the flattened array if `None`.
/// The first occurrence wins; the first NaN wins over any number.
pub(crate) fn argmax(a: &Array, axis: Option<isize>, keepdims: bool) -> Result<Array> {
    arg_reduction(ArgReduceOp::Max, a, axis, keepdims)
}

/// Index (uint32) of the minimum along `axis`, or over the flattened array if `None`.
/// The first occurrence wins; the first NaN wins over any number.
pub(crate) fn argmin(a: &Array, axis: Option<isize>, keepdims: bool) -> Result<Array> {
    arg_reduction(ArgReduceOp::Min, a, axis, keepdims)
}

// ── Matrix multiplication ───────────────────────────────────────────────────

/// Matrix product of `[..., M, K]` and `[..., K, N]`, broadcasting batch dimensions.
///
/// A 1-D `a` is a row vector and a 1-D `b` a column vector; the inserted dimension is
/// removed from the result. The promoted type must be floating point or complex.
pub(crate) fn matmul(a: &Array, b: &Array) -> Result<Array> {
    product(a, b, None)
}

/// `alpha · (a @ b) + beta · c`, with `c` broadcast to the product's shape, as MLX's
/// `addmm`. On the GPU it is one kernel (the GEMM's epilogue), so `Linear` layers use it for
/// their bias.
pub(crate) fn addmm(c: &Array, a: &Array, b: &Array, alpha: f32, beta: f32) -> Result<Array> {
    if beta == 0.0 {
        // As in BLAS, `c` is not read: its NaNs do not reach the result.
        let dtype = promote_types(promote_types(a.dtype(), b.dtype()), c.dtype());
        let y = multiply(&product(&astype(a, dtype)?, b, None)?, f64::from(alpha))?;
        return broadcast_to(c, y.dims()).map(|_| y);
    }
    product(a, b, Some((c, alpha, beta)))
}

/// Matrix product with NumPy's rules for 1-D operands and batch broadcasting, optionally
/// fused with `alpha·(·) + beta·c`.
fn product(a: &Array, b: &Array, c: Option<(&Array, f32, f32)>) -> Result<Array> {
    let op = if c.is_some() { "addmm" } else { "matmul" };
    if a.ndim() == 0 || b.ndim() == 0 {
        return Err(Error::InvalidArgument(format!(
            "{op}: operands need at least one dimension"
        )));
    }
    let mut dtype = promote_types(a.dtype(), b.dtype());
    if let Some((c, ..)) = c {
        dtype = promote_types(dtype, c.dtype());
    }
    if !matches!(dtype.category(), Category::Float | Category::Complex) {
        return Err(Error::unsupported_dtype(op, dtype));
    }
    let a2 = if a.ndim() == 1 {
        expand_dims(a, 0)?
    } else {
        a.clone()
    };
    let b2 = if b.ndim() == 1 {
        expand_dims(b, -1)?
    } else {
        b.clone()
    };
    let (sa, sb) = (a2.dims(), b2.dims());
    if sa[sa.len() - 1] != sb[sb.len() - 2] {
        return Err(Error::shape_mismatch(op, a.dims(), b.dims()));
    }
    let (a2, b2) = (astype(&a2, dtype)?, astype(&b2, dtype)?);
    let (na, nb) = (a2.ndim(), b2.ndim());
    let batch = view::broadcast_shapes(op, &a2.dims()[..na - 2], &b2.dims()[..nb - 2])?;
    let (m, n) = (a2.dims()[na - 2], b2.dims()[nb - 1]);
    let mut expanded: Shape = batch.clone();
    expanded.extend_from_slice(&[m, n]);
    // Dimensions inserted for 1-D operands, removed from the result.
    let mut drop = Vec::new();
    if a.ndim() == 1 {
        drop.push(expanded.len() as isize - 2);
    }
    if b.ndim() == 1 {
        drop.push(expanded.len() as isize - 1);
    }
    // `c`, broadcast to the result and then to the expanded product shape.
    let c_full = match c {
        Some((c, alpha, beta)) => {
            let final_shape: Vec<usize> = expanded
                .iter()
                .enumerate()
                .filter(|(i, _)| !drop.contains(&(*i as isize)))
                .map(|(_, &d)| d)
                .collect();
            let mut cc = broadcast_to(&astype(c, dtype)?, &final_shape)?;
            for &d in &drop {
                cc = expand_dims(&cc, d)?;
            }
            Some((broadcast_to(&cc, &expanded)?, alpha, beta))
        }
        None => None,
    };
    let record = |x: Array, y: Array, z: Option<(Array, f32, f32)>| match z {
        None => single(Primitive::Matmul, [x, y]),
        Some((z, alpha, beta)) => single(
            Primitive::AddMM {
                alpha: alpha.to_bits(),
                beta: beta.to_bits(),
            },
            vec![x, y, z],
        ),
    };
    let out = if na > 2 && nb == 2 {
        // One large product instead of a batch of small ones (as in MLX).
        let k = a2.dims()[na - 1];
        let rows = a2
            .size()
            .checked_div(k)
            .unwrap_or_else(|| a2.dims()[..na - 1].iter().product());
        let flat_c = match c_full {
            Some((z, alpha, beta)) => {
                Some((reshape_to(&z, smallvec::smallvec![rows, n])?, alpha, beta))
            }
            None => None,
        };
        let flat = record(
            reshape_to(&a2, smallvec::smallvec![rows, k])?,
            b2.clone(),
            flat_c,
        )?;
        reshape_to(&flat, expanded)?
    } else {
        let full = |x: &Array, nd: usize| -> Result<Array> {
            let mut shape = batch.clone();
            shape.extend_from_slice(&x.dims()[nd - 2..]);
            broadcast_to(x, &shape)
        };
        record(full(&a2, na)?, full(&b2, nb)?, c_full)?
    };
    if drop.is_empty() {
        Ok(out)
    } else {
        squeeze(&out, &drop)
    }
}

// ── Creation ────────────────────────────────────────────────────────────────

/// An array of zeros.
pub(crate) fn zeros(shape: &[usize], dtype: DType) -> Result<Array> {
    constant(shape, dtype, Canon::Int(0))
}

/// An array of ones.
pub(crate) fn ones(shape: &[usize], dtype: DType) -> Result<Array> {
    constant(shape, dtype, Canon::Int(1))
}

/// Creations of at least this many bytes are filled when they are evaluated, on the
/// evaluating stream's device (MLX's `Full`); smaller ones are filled at once on the host,
/// which costs less than a dispatch.
pub(crate) const LAZY_FILL_BYTES: usize = 64 << 10;

/// An array of `shape` whose every element is `value` converted to `dtype`. From
/// [`LAZY_FILL_BYTES`], a copy of the converted 0-d value broadcast to `shape`: nothing is
/// allocated until it is evaluated.
pub(crate) fn constant(shape: &[usize], dtype: DType, value: Canon) -> Result<Array> {
    let bytes = shape::checked_nbytes(shape, dtype.size())?;
    if bytes < LAZY_FILL_BYTES {
        return match value {
            Canon::Int(0) => Array::from_buffer(Buffer::try_zeroed(bytes)?, dtype, shape),
            _ => filled(shape, dtype, |_| value),
        };
    }
    copy(&broadcast_to(&filled(&[], dtype, |_| value)?, shape)?)
}

/// Evenly spaced values `start, start + step, …` below `stop` (above it for negative
/// steps), converted to `dtype`. The length is `ceil((stop - start) / step)`, and integers
/// step by the difference of the first two, as in MLX.
pub(crate) fn arange(start: f64, stop: f64, step: f64, dtype: DType) -> Result<Array> {
    let invalid = |msg: &str| Err(Error::InvalidArgument(format!("arange: {msg}")));
    if dtype == DType::Bool {
        return Err(Error::unsupported_dtype("arange", dtype));
    }
    if start.is_nan() || stop.is_nan() || step.is_nan() || start.is_infinite() || stop.is_infinite()
    {
        return invalid("cannot compute the length from NaN or infinite bounds");
    }
    if step == 0.0 {
        return invalid("step must be non-zero");
    }
    let len = if step.is_infinite() {
        usize::from((step > 0.0 && start < stop) || (step < 0.0 && start > stop))
    } else {
        let real = ((stop - start) / step).ceil();
        if real > i32::MAX as f64 {
            return invalid("maximum size exceeded");
        }
        real.max(0.0) as usize
    };
    let (start, step) = match dtype.category() {
        Category::Float | Category::Complex => (start, step),
        _ => (start.trunc(), (start + step).trunc() - start.trunc()),
    };
    let bytes = shape::checked_nbytes(&[len], dtype.size())?;
    // An upload to CUDA waits for the copy, a kernel does not.
    let uploads = crate::default_stream().device.backend() == "cuda";
    if bytes < LAZY_FILL_BYTES && !(uploads && len > 1) {
        return Array::from_buffer(
            crate::kernels::arange(start, step, len, dtype)?,
            dtype,
            &[len],
        );
    }
    // From `LAZY_FILL_BYTES`, filled when evaluated, on the stream's device (MLX's `Arange`).
    let primitive = Primitive::Arange {
        start: start.to_bits(),
        step: step.to_bits(),
        len,
        dtype,
    };
    Ok(Array::from_op(primitive, Vec::new())?.remove(0))
}

/// An array whose element `i` (row-major) is `value(i)` converted to `dtype`.
pub(crate) fn filled(
    shape: &[usize],
    dtype: DType,
    value: impl Fn(usize) -> Canon,
) -> Result<Array> {
    let mut buffer = Buffer::try_alloc(shape::checked_nbytes(shape, dtype.size())?)?;
    with_type!(dtype, T => {
        for (i, x) in buffer.typed_mut::<T>().iter_mut().enumerate() {
            *x = T::from_canon(value(i));
        }
    });
    Array::from_buffer(buffer, dtype, shape)
}

/// A 0-D array holding `value` in `dtype`, rounded once, on the host: GPUs have no float64.
pub(crate) fn scalar(value: f64, dtype: DType) -> Result<Array> {
    filled(&[], dtype, |_| Canon::Float(value))
}

// ── Methods ─────────────────────────────────────────────────────────────────

impl Array {
    /// Converts the elements to `dtype`; see [`astype`].
    pub(crate) fn try_astype(&self, dtype: DType) -> Result<Array> {
        astype(self, dtype)
    }

    /// The same elements in another shape; see [`reshape`].
    pub(crate) fn try_reshape(&self, shape: &[isize]) -> Result<Array> {
        reshape(self, shape)
    }
}

// ── Operators ───────────────────────────────────────────────────────────────

// Operators cannot return a `Result`. An invalid expression yields a failed array that
// carries the error (located at the operator) instead of panicking: the same sticky model
// as every operation.

macro_rules! operator {
    ($trait:ident, $method:ident, $op:ident) => {
        impl $trait<&Array> for &Array {
            type Output = Array;
            #[track_caller]
            fn $method(self, rhs: &Array) -> Array {
                Array::sticky(stringify!($op), Location::caller(), &[self, rhs], || {
                    $op(self, rhs)
                })
            }
        }
        impl $trait<Array> for &Array {
            type Output = Array;
            #[track_caller]
            fn $method(self, rhs: Array) -> Array {
                Array::sticky(stringify!($op), Location::caller(), &[self, &rhs], || {
                    $op(self, &rhs)
                })
            }
        }
        impl $trait<&Array> for Array {
            type Output = Array;
            #[track_caller]
            fn $method(self, rhs: &Array) -> Array {
                Array::sticky(stringify!($op), Location::caller(), &[&self, rhs], || {
                    $op(&self, rhs)
                })
            }
        }
        impl $trait<Array> for Array {
            type Output = Array;
            #[track_caller]
            fn $method(self, rhs: Array) -> Array {
                Array::sticky(stringify!($op), Location::caller(), &[&self, &rhs], || {
                    $op(&self, &rhs)
                })
            }
        }
    };
}

operator!(Add, add, add);
operator!(Sub, sub, subtract);
operator!(Mul, mul, multiply);
operator!(Div, div, divide);

/// Operators with a weak Rust number on the right: `&x * 2.0`.
macro_rules! scalar_rhs_operator {
    ($trait:ident, $method:ident, $op:ident) => {
        impl<S: ScalarOperand> $trait<S> for &Array {
            type Output = Array;
            #[track_caller]
            fn $method(self, rhs: S) -> Array {
                Array::sticky(stringify!($op), Location::caller(), &[self], || {
                    $op(self, rhs.into())
                })
            }
        }
        impl<S: ScalarOperand> $trait<S> for Array {
            type Output = Array;
            #[track_caller]
            fn $method(self, rhs: S) -> Array {
                Array::sticky(stringify!($op), Location::caller(), &[&self], || {
                    $op(&self, rhs.into())
                })
            }
        }
    };
}

scalar_rhs_operator!(Add, add, add);
scalar_rhs_operator!(Sub, sub, subtract);
scalar_rhs_operator!(Mul, mul, multiply);
scalar_rhs_operator!(Div, div, divide);

/// Operators with a weak Rust number on the left: `1.0 - &x`.
///
/// These impls cannot be generic (orphan rule), so there is one per literal kind: integer
/// literals resolve to `i32` and float literals to `f64` only while no other integer or
/// float impl competes. Other number types go on the right or through the functions
/// (`subtract(x_f32, &a)`); since numbers are weak, the result is the same.
macro_rules! scalar_lhs_operator {
    ($trait:ident, $method:ident, $op:ident; $($t:ty),*) => {$(
        impl $trait<&Array> for $t {
            type Output = Array;
            #[track_caller]
            fn $method(self, rhs: &Array) -> Array {
                Array::sticky(stringify!($op), Location::caller(), &[rhs], || $op(self, rhs))
            }
        }
        impl $trait<Array> for $t {
            type Output = Array;
            #[track_caller]
            fn $method(self, rhs: Array) -> Array {
                Array::sticky(stringify!($op), Location::caller(), &[&rhs], || $op(self, &rhs))
            }
        }
    )*};
}

macro_rules! scalar_lhs_operators {
    ($($t:ty),*) => {
        scalar_lhs_operator!(Add, add, add; $($t),*);
        scalar_lhs_operator!(Sub, sub, subtract; $($t),*);
        scalar_lhs_operator!(Mul, mul, multiply; $($t),*);
        scalar_lhs_operator!(Div, div, divide; $($t),*);
    };
}

scalar_lhs_operators!(bool, i32, f64, f16, bf16, Complex64);

impl Neg for &Array {
    type Output = Array;
    #[track_caller]
    fn neg(self) -> Array {
        Array::sticky("negative", Location::caller(), &[self], || negative(self))
    }
}

impl Neg for Array {
    type Output = Array;
    #[track_caller]
    fn neg(self) -> Array {
        Array::sticky("negative", Location::caller(), &[&self], || negative(&self))
    }
}

/// `a` with each element repeated `repeats` times along `axis` (of the flattened array
/// without one), as MLX's `repeat`.
pub(crate) fn repeat(a: &Array, repeats: usize, axis: Option<isize>) -> Result<Array> {
    let (a, axis) = match axis {
        Some(axis) => (a.clone(), view::normalize_axis(axis, a.ndim())?),
        None => (reshape(a, &[-1])?, 0),
    };
    let mut wide: Vec<usize> = a.dims().to_vec();
    wide.insert(axis + 1, repeats);
    let mut out: Vec<isize> = a.dims().iter().map(|&d| d as isize).collect();
    out[axis] *= repeats as isize;
    reshape(
        &broadcast_to(&expand_dims(&a, axis as isize + 1)?, &wide)?,
        &out,
    )
}

/// The body of [`crate::ops::copy`] (the `Copy` primitive).
pub(crate) fn copy(a: &Array) -> Result<Array> {
    crate::primitive::copy(a)
}

/// The element each position of an `as_strided` view shows.
pub(crate) fn strided_positions(
    shape: &[usize],
    strides: &[isize],
    offset: isize,
) -> Result<Array> {
    let mut at = scalar(offset as f64, DType::I64)?;
    for (d, (&n, &s)) in shape.iter().zip(strides).enumerate() {
        let steps = multiply(&arange(0.0, n as f64, 1.0, DType::I64)?, s as i64)?;
        let mut along: Shape = Shape::from_elem(1, shape.len());
        along[d] = n;
        at = add(&at, &reshape_to(&steps, along)?)?;
    }
    broadcast_to(&at, shape)
}

/// `a` in row-major memory: itself if it already is, else a copy (MLX's `contiguous`).
pub(crate) fn contiguous(a: &Array) -> Result<Array> {
    match a.flags().row_contiguous {
        true => Ok(a.clone()),
        false => copy(a),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::buffer::live;

    /// Live buffers created while running `f` (after evaluating its result).
    fn allocations(f: impl FnOnce() -> Array) -> isize {
        let before = live::count();
        let out = f();
        out.eval().unwrap();
        live::count() - before
    }

    #[test]
    fn contiguous_never_returns_a_strided_view() {
        let x = arange(0.0, 12.0, 1.0, DType::I32).unwrap();
        let every = |step| slice(&x, &[crate::SliceArg::new(None, None, step)]).unwrap();
        let one = arange(1.0, 2.0, 1.0, DType::I32).unwrap();
        for view in [every(2), every(-1), broadcast_to(&one, &[5]).unwrap()] {
            let dense = contiguous(&view).unwrap();
            dense.eval().unwrap();
            assert!(dense.flags().row_contiguous);
            let values = |a: &Array| a.to_vec::<i32>().unwrap();
            assert_eq!(values(&dense), values(&view));
        }
    }

    #[test]
    fn views_share_data() {
        let base = arange(0.0, 24.0, 1.0, DType::F32)
            .unwrap()
            .try_reshape(&[2, 3, 4])
            .unwrap();
        base.eval().unwrap();
        assert_eq!(allocations(|| base.try_reshape(&[6, 4]).unwrap()), 0);
        assert_eq!(allocations(|| base.t()), 0);
        assert_eq!(
            allocations(|| slice(
                &base,
                &[(..).into(), SliceArg::new(None, None, -2), (1..3).into()]
            )
            .unwrap()),
            0
        );
        assert_eq!(
            allocations(|| broadcast_to(&base, &[5, 2, 3, 4]).unwrap()),
            0
        );
        assert_eq!(allocations(|| expand_dims(&base, 1).unwrap()), 0);
        assert_eq!(
            allocations(|| squeeze(&expand_dims(&base, -1).unwrap(), &[]).unwrap()),
            0
        );
        // A transposed layout cannot be flattened without copying.
        assert_eq!(allocations(|| base.t().try_reshape(&[-1]).unwrap()), 1);
    }

    #[test]
    fn noop_views_record_nothing() {
        let a = Array::from_slice(&[1u8, 2, 3, 4], [2, 2]);
        assert!(a.try_reshape(&[2, 2]).unwrap().primitive_t().is_none());
        assert!(transpose(&a, &[0, 1]).unwrap().primitive_t().is_none());
        assert!(
            slice(&a, &[SliceArg::full(), SliceArg::full()])
                .unwrap()
                .primitive_t()
                .is_none()
        );
        assert!(astype(&a, DType::U8).unwrap().primitive_t().is_none());
        assert!(broadcast_to(&a, &[2, 2]).unwrap().primitive_t().is_none());
    }

    #[test]
    fn view_flags() {
        let a = zeros(&[2, 3], DType::F32).unwrap();
        let t = a.t();
        assert!(t.flags().col_contiguous && !t.flags().row_contiguous);
        assert_eq!(t.strides(), &[1, 3]);
        let b = broadcast_to(&a, &[4, 2, 3]).unwrap();
        assert_eq!(b.strides(), &[0, 3, 1]);
        assert!(!b.flags().contiguous);
    }
}
