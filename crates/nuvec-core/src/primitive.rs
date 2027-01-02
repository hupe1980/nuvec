//! What a graph node computes.
//!
//! Primitives form a closed enum: equality and hashing — the basis for
//! common-subexpression elimination — are derived, and every per-primitive rule (output
//! inference here; derivative and batching rules in their modules) is an exhaustive `match`.
//!
//! Primitives require operands of equal shape and dtype. Promotion and broadcasting happen
//! in the ops layer, which inserts `AsType` and `Broadcast` nodes.

use smallvec::{SmallVec, smallvec};

use crate::custom::CustomCall;
use crate::shape::{Shape, Strides};
use crate::view::{self, DimSlice};
use crate::{Array, Category, DType, Error, Result};

/// An element-wise function of one operand.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum UnaryOp {
    /// `-x`.
    Negative,
    /// `|x|`; the magnitude for complex numbers.
    Abs,
    /// `e^x`.
    Exp,
    /// Natural logarithm.
    Log,
    /// Square root.
    Sqrt,
    /// Sine.
    Sin,
    /// Cosine.
    Cos,
    /// Hyperbolic tangent.
    Tanh,
    /// `1 / (1 + e^-x)`.
    Sigmoid,
    /// The complex conjugate (identity for real numbers).
    Conjugate,
    /// The imaginary part of complex numbers, in float32.
    Imag,
    /// The inverse error function.
    ErfInv,
    /// The error function (MLX's single-precision approximation).
    Erf,
    /// `e^x − 1`, accurate near 0.
    Expm1,
    /// `ln(1 + x)`, accurate near 0.
    Log1p,
    /// Base-2 logarithm.
    Log2,
    /// Base-10 logarithm.
    Log10,
    /// Tangent.
    Tan,
    /// Hyperbolic sine.
    Sinh,
    /// Hyperbolic cosine.
    Cosh,
    /// Inverse cosine.
    ArcCos,
    /// Inverse hyperbolic cosine.
    ArcCosh,
    /// Inverse sine.
    ArcSin,
    /// Inverse hyperbolic sine.
    ArcSinh,
    /// Inverse tangent.
    ArcTan,
    /// Inverse hyperbolic tangent.
    ArcTanh,
    /// `1 / √x`.
    Rsqrt,
    /// Rounding down (floats only; integers are their own floor).
    Floor,
    /// Rounding up (floats only).
    Ceil,
    /// Rounding to the nearest integer, ties to even (floats only).
    Round,
    /// `~x` (integers and booleans).
    BitwiseInvert,
}

impl UnaryOp {
    /// Whether the function computes in floating point (integer inputs are promoted).
    pub(crate) fn is_transcendental(self) -> bool {
        !matches!(
            self,
            Self::Negative
                | Self::Abs
                | Self::Conjugate
                | Self::Imag
                | Self::Floor
                | Self::Ceil
                | Self::Round
                | Self::BitwiseInvert
        )
    }

    /// Whether the function takes complex numbers (MLX's set).
    pub(crate) fn takes_complex(self) -> bool {
        !matches!(
            self,
            Self::Sigmoid
                | Self::ErfInv
                | Self::Erf
                | Self::Expm1
                | Self::Floor
                | Self::Ceil
                | Self::BitwiseInvert
        )
    }

    /// Whether the function is a rounding of floats (the identity for other real types).
    pub(crate) fn is_rounding(self) -> bool {
        matches!(self, Self::Floor | Self::Ceil | Self::Round)
    }

    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Negative => "negative",
            Self::Abs => "abs",
            Self::Exp => "exp",
            Self::Log => "log",
            Self::Sqrt => "sqrt",
            Self::Sin => "sin",
            Self::Cos => "cos",
            Self::Tanh => "tanh",
            Self::Sigmoid => "sigmoid",
            Self::Conjugate => "conjugate",
            Self::Imag => "imag",
            Self::ErfInv => "erfinv",
            Self::Erf => "erf",
            Self::Expm1 => "expm1",
            Self::Log1p => "log1p",
            Self::Log2 => "log2",
            Self::Log10 => "log10",
            Self::Tan => "tan",
            Self::Sinh => "sinh",
            Self::Cosh => "cosh",
            Self::ArcCos => "arccos",
            Self::ArcCosh => "arccosh",
            Self::ArcSin => "arcsin",
            Self::ArcSinh => "arcsinh",
            Self::ArcTan => "arctan",
            Self::ArcTanh => "arctanh",
            Self::Rsqrt => "rsqrt",
            Self::Floor => "floor",
            Self::Ceil => "ceil",
            Self::Round => "round",
            Self::BitwiseInvert => "bitwise_invert",
        }
    }
}

/// An element-wise function of two operands.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum BinaryOp {
    /// `a + b`.
    Add,
    /// `a - b`.
    Subtract,
    /// `a * b`.
    Multiply,
    /// `a / b` (true division).
    Divide,
    /// The larger operand; NaN propagates.
    Maximum,
    /// The smaller operand; NaN propagates.
    Minimum,
    /// `log(exp(a) + exp(b))`, computed stably (MLX's `logaddexp`); NaN propagates.
    LogAddExp,
    /// `floor(a / b)` (MLX's `floor_divide`): for floats the floor of the rounded quotient,
    /// for integers the quotient rounded toward negative infinity (0 for a zero divisor,
    /// which MLX leaves undefined).
    FloorDivide,
    /// `a` to the power `b` (MLX's `power`): `pow` for floats, repeated squaring for
    /// integers (0 for a negative exponent, which MLX leaves undefined).
    Power,
    /// `a == b`.
    Equal,
    /// `a != b`.
    NotEqual,
    /// `a < b`.
    Less,
    /// `a <= b`.
    LessEqual,
    /// `a > b`.
    Greater,
    /// `a >= b`.
    GreaterEqual,
    /// `atan2(a, b)`: the angle of the point `(b, a)` (floats).
    ArcTan2,
    /// The remainder of floor division: the result has the divisor's sign (MLX's
    /// `remainder`); 0 for an integer zero divisor, which MLX leaves undefined.
    Remainder,
    /// `a & b` (integers and booleans).
    BitwiseAnd,
    /// `a | b` (integers and booleans).
    BitwiseOr,
    /// `a ^ b` (integers and booleans).
    BitwiseXor,
    /// `a << b` (integers; booleans are shifted as uint8), the shift taken as C++ does.
    LeftShift,
    /// `a >> b` (arithmetic for signed integers), the shift taken as C++ does.
    RightShift,
}

impl BinaryOp {
    /// Whether the result is boolean.
    pub(crate) fn is_comparison(self) -> bool {
        matches!(
            self,
            Self::Equal
                | Self::NotEqual
                | Self::Less
                | Self::LessEqual
                | Self::Greater
                | Self::GreaterEqual
        )
    }

    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Add => "add",
            Self::Subtract => "subtract",
            Self::Multiply => "multiply",
            Self::Divide => "divide",
            Self::Maximum => "maximum",
            Self::Minimum => "minimum",
            Self::LogAddExp => "logaddexp",
            Self::FloorDivide => "floor_divide",
            Self::Power => "power",
            Self::Equal => "equal",
            Self::NotEqual => "not_equal",
            Self::Less => "less",
            Self::LessEqual => "less_equal",
            Self::Greater => "greater",
            Self::GreaterEqual => "greater_equal",
            Self::ArcTan2 => "arctan2",
            Self::Remainder => "remainder",
            Self::BitwiseAnd => "bitwise_and",
            Self::BitwiseOr => "bitwise_or",
            Self::BitwiseXor => "bitwise_xor",
            Self::LeftShift => "left_shift",
            Self::RightShift => "right_shift",
        }
    }

    /// Whether the operation is defined on integers and booleans only.
    pub(crate) fn is_bitwise(self) -> bool {
        matches!(
            self,
            Self::BitwiseAnd
                | Self::BitwiseOr
                | Self::BitwiseXor
                | Self::LeftShift
                | Self::RightShift
        )
    }
}

/// A reduction over a set of axes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ReduceOp {
    /// Sum (identity 0).
    Sum,
    /// Product (identity 1).
    Prod,
    /// Maximum; NaN propagates. No identity.
    Max,
    /// Minimum; NaN propagates. No identity.
    Min,
    /// Logical AND of bools (identity true).
    And,
    /// Logical OR of bools (identity false).
    Or,
}

impl ReduceOp {
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Sum => "sum",
            Self::Prod => "prod",
            Self::Max => "max",
            Self::Min => "min",
            Self::And => "all",
            Self::Or => "any",
        }
    }
}

/// The position of an extreme value along one axis.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ArgReduceOp {
    /// Index of the maximum (first occurrence; first NaN wins).
    Max,
    /// Index of the minimum (first occurrence; first NaN wins).
    Min,
}

impl ArgReduceOp {
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Max => "argmax",
            Self::Min => "argmin",
        }
    }
}

/// The combination a cumulative scan applies.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ScanOp {
    /// Running sum (`cumsum`).
    Sum,
    /// Running product (`cumprod`).
    Prod,
    /// Running maximum (`cummax`); NaN propagates.
    Max,
    /// Running minimum (`cummin`); NaN propagates.
    Min,
    /// Running `log(Σ exp)` (`logcumsumexp`).
    LogAddExp,
}

impl ScanOp {
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Sum => "cumsum",
            Self::Prod => "cumprod",
            Self::Max => "cummax",
            Self::Min => "cummin",
            Self::LogAddExp => "logcumsumexp",
        }
    }
}

/// How a scatter combines an update with the value it lands on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ScatterReduce {
    /// The update replaces the value (with repeated indices, one of the updates wins).
    None,
    /// The update is added to the value (repeated indices accumulate).
    Sum,
    /// The value is multiplied by the update (repeated indices accumulate).
    Prod,
    /// The larger of the value and the update (NaN propagates, as `maximum`).
    Max,
    /// The smaller of the value and the update (NaN propagates, as `minimum`).
    Min,
}

impl ScatterReduce {
    /// The name of the op that records this scatter.
    pub fn name(self) -> &'static str {
        match self {
            Self::None => "put_along_axis",
            Self::Sum => "scatter_add_along_axis",
            Self::Prod => "scatter_prod_along_axis",
            Self::Max => "scatter_max_along_axis",
            Self::Min => "scatter_min_along_axis",
        }
    }
}

/// An operation recorded in the graph, with its parameters.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Primitive {
    /// Element-wise function of one operand.
    Unary(UnaryOp),
    /// Element-wise function of two operands of equal shape and dtype.
    Binary(BinaryOp),
    /// `where(condition, a, b)`: a boolean condition selects from `a` or `b`.
    Select,
    /// Conversion to another element type.
    AsType(DType),
    /// The same elements in another shape. A view when the layout permits, else a copy.
    Reshape(crate::shape::Shape),
    /// The input without its size-1 dimensions at `axes` (sorted, unique). A view. Unlike
    /// `Reshape`, the output shape follows the input's (MLX's `Squeeze`, which shapeless
    /// `compile` replays on any shape).
    Squeeze(crate::shape::Shape),
    /// The input with size-1 dimensions inserted at the output's `axes` (sorted, unique). A
    /// view (MLX's `ExpandDims`).
    ExpandDims(crate::shape::Shape),
    /// Axes reordered: output axis `i` is input axis `axes[i]`. A view.
    Transpose(crate::shape::Shape),
    /// A normalised slice per dimension. A view.
    Slice {
        /// First index per dimension.
        start: Vec<usize>,
        /// Step per dimension (non-zero, may be negative).
        step: Vec<isize>,
        /// Number of selected indices per dimension (the output shape).
        len: Vec<usize>,
    },
    /// Presented as a larger shape with zero strides. A view.
    Broadcast(Shape),
    /// A row-contiguous input's elements presented with any shape and strides, which may
    /// repeat elements or run backwards (MLX's `AsStrided`). A view.
    AsStrided {
        /// The output shape.
        shape: Shape,
        /// Elements between neighbours, per dimension.
        strides: Vec<isize>,
        /// The element the view starts at.
        offset: isize,
    },
    /// The input unchanged, but no gradient flows through it. A view.
    StopGradient,
    /// The input's number of elements over `axes` (or its reciprocal), a scalar of `dtype`
    /// (MLX's `NumberOfElements`). Recorded only while a shapeless `compile` traces; a
    /// replay knows the shape and puts the value in its place.
    NumberOfElements {
        /// The counted axes, sorted.
        axes: crate::shape::Shape,
        /// One over the count.
        inverted: bool,
        /// The scalar's dtype.
        dtype: DType,
    },
    /// The input's bytes reinterpreted as `dtype` (MLX's `view`): the same shape when the
    /// element sizes agree, else the last dimension scaled by their ratio. A view of a
    /// row-contiguous input (or of equal element sizes); otherwise a copy, reinterpreted.
    View(DType),
    /// Floats as E4M3 bytes (uint8), rounding to nearest even and saturating at ±448 (MLX's
    /// `to_fp8`).
    ToFp8,
    /// E4M3 bytes (uint8) as `dtype` floats (MLX's `from_fp8`).
    FromFp8(DType),
    /// Sorted `uint32` indices `[..., M]` to int32 `[..., groups]`: where each group's rows
    /// start along the last axis (the lower bound of `g`; MLX's `gather_mm_offsets`), which
    /// the grouped gather kernels walk.
    SortedOffsets {
        /// The number of groups (weight batches).
        groups: usize,
    },
    /// The rows of a table in files at int64 indices.
    FileRows(crate::file_rows::FileRows),
    /// `(base, update)`: a copy of `base` whose region selected as by `Slice` is replaced by
    /// `update` (of shape `len`).
    SliceUpdate {
        /// First index per dimension.
        start: Vec<usize>,
        /// Step per dimension (non-zero, may be negative).
        step: Vec<isize>,
        /// Number of selected indices per dimension (the update's shape).
        len: Vec<usize>,
    },
    /// Reduction over sorted, unique `axes`; reduced dimensions become size 1.
    Reduce {
        /// The reduction.
        op: ReduceOp,
        /// Reduced axes, sorted and unique.
        axes: crate::shape::Shape,
    },
    /// Index of an extreme value along `axis` (uint32); the axis becomes size 1.
    ArgReduce {
        /// Maximum or minimum.
        op: ArgReduceOp,
        /// The reduced axis.
        axis: usize,
    },
    /// `(src, indices)`: the elements of `src` at `indices` along `axis` (MLX's
    /// `GatherAxis`, `take_along_axis`). `indices` (integers) has `src`'s shape except
    /// along `axis` and gives the output's shape. Negative indices count from the end;
    /// out-of-range indices are clamped.
    GatherAxis {
        /// The indexed axis.
        axis: usize,
    },
    /// `(dst, indices, updates)`: a copy of `dst` with `updates` placed at `indices` along
    /// `axis` (MLX's `ScatterAxis`, `put_along_axis`). `indices` (integers) and `updates`
    /// share a shape, which is `dst`'s except along `axis`. Indices as in `GatherAxis`.
    ScatterAxis {
        /// The indexed axis.
        axis: usize,
        /// How updates combine with `dst`.
        reduce: ScatterReduce,
    },
    /// The input sorted along `axis` (ascending, stable, NaN last).
    Sort {
        /// The sorted axis.
        axis: usize,
    },
    /// The indices (uint32) that sort the input along `axis`, as [`Primitive::Sort`].
    ArgSort {
        /// The sorted axis.
        axis: usize,
    },
    /// A cumulative scan along `axis`.
    Scan {
        /// The combination.
        op: ScanOp,
        /// The scanned axis.
        axis: usize,
        /// Scan from the end of the axis.
        reverse: bool,
        /// Whether each output includes its own element (else it holds the elements
        /// before it, starting from the combination's identity).
        inclusive: bool,
    },
    /// The inputs (one dtype, equal shapes except along `axis`) joined along `axis`.
    Concatenate {
        /// The joined axis.
        axis: usize,
    },
    /// Batched matrix product of `[B..., M, K]` and `[B..., K, N]` with equal batch
    /// dimensions.
    Matmul,
    /// `alpha · (a @ b) + beta · c` for inputs `(a, b, c)`: a `Matmul` whose `c` has the
    /// output's shape. The factors are stored as `f32` bits (so the enum stays `Eq + Hash`).
    AddMM {
        /// `f32::to_bits` of alpha.
        alpha: u32,
        /// `f32::to_bits` of beta.
        beta: u32,
    },
    /// Quantization of the last axis in groups (MLX's `quantize`). Outputs the packed codes
    /// (uint32, `bits` per value) and the scales: for affine, scales and biases in the
    /// input's dtype; for the floating-point modes, uint8 scale codes.
    Quantize {
        /// The mode, group size and bits.
        quant: crate::Quant,
    },
    /// `(w, scales[, biases])`: the packed values restored in `dtype` (affine: `code · scale +
    /// bias` in the scales' dtype, which `dtype` equals; the floating-point modes have no
    /// biases).
    Dequantize {
        /// The mode, group size and bits.
        quant: crate::Quant,
        /// The output dtype.
        dtype: DType,
    },
    /// `(x, w, scales[, biases])`: `x · dequantize(w)ᵀ` (`transpose`) or `x · dequantize(w)`.
    /// `w` is two-dimensional, or has `x`'s batch dimensions. Biases exist for affine only.
    QuantizedMatmul {
        /// The mode, group size and bits.
        quant: crate::Quant,
        /// Whether the dequantized matrix is used transposed (MLX's default).
        transpose: bool,
        /// Whether every row count takes the matrix-vector kernels (`qqmm`'s products).
        rows: bool,
    },
    /// A fused operation with a dedicated GPU kernel ([`crate::fast`]).
    Fast(crate::fast::imp::FastOp),
    /// A decomposition, inverse or solve (`linalg`), on the CPU.
    Linalg(crate::linalg::imp::LinalgOp),
    /// A Fourier transform along one axis ([`crate::fft`]).
    Fft(crate::fft::FftOp),
    /// Element-wise operations fused into one generated kernel ([`crate::graph::Fused`]), as
    /// `compile` builds them. The inputs share the output's shape.
    Compiled(crate::fused::Fused),
    /// Random bits from threefry2x32 keys of shape `[..., 2]` (uint32): the output has shape
    /// `keys.shape[..-1] + shape` and `width` bytes per element (MLX's layout).
    RandomBits {
        /// The shape drawn per key.
        shape: Vec<usize>,
        /// Bytes per element: 1, 2 or 4.
        width: u8,
    },
    /// `start + i·step` for `i` in `0..len`, computed in float64 and rounded once to `dtype`.
    /// No inputs: it is evaluated on the stream's device (MLX's `Arange`).
    Arange {
        /// `f64::to_bits` of the first value.
        start: u64,
        /// `f64::to_bits` of the step.
        step: u64,
        /// The number of values.
        len: usize,
        /// The output dtype.
        dtype: DType,
    },
    /// A call of a [`crate::custom_function`]: the inputs are the primals followed by the
    /// function's outputs, which this node presents unchanged (views); transforms use the
    /// function's custom rules.
    Custom(CustomCall),
    /// A custom Metal kernel ([`crate::fast::MetalKernel`]).
    MetalKernel(crate::kernel::KernelCall),
    /// A row-contiguous copy of the input into a new buffer. Never simplified away (as a
    /// same-type conversion or identity view would be).
    Copy,
    /// `(x, deps...)`: `x` unchanged (sharing its data), evaluated only after the
    /// `n_deps` other inputs. Gradients flow to `x` only. It orders work, as MLX's
    /// `depends`: a recomputation that depends on cotangents cannot be merged with the
    /// forward pass.
    Depends {
        /// The number of dependencies after `x`.
        n_deps: usize,
    },
    /// A collective over a distributed group (by id; [`crate::distributed`]).
    Collective {
        /// The operation and its parameters.
        op: crate::distributed::CollectiveOp,
        /// The group's id.
        group: usize,
    },
    /// Test-only two-output primitive: `(a + b, a * b)`.
    #[cfg(test)]
    AddMultiply,
}

/// The dtype, shape and (for views) strides of one output of a primitive.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct OutputSpec {
    pub(crate) dtype: DType,
    pub(crate) shape: Shape,
    /// `None` means row-contiguous.
    pub(crate) strides: Option<Strides>,
}

impl Primitive {
    /// `(alpha, beta)` of an `AddMM`.
    pub(crate) fn addmm_factors(&self) -> (f32, f32) {
        match self {
            Self::AddMM { alpha, beta } => (f32::from_bits(*alpha), f32::from_bits(*beta)),
            _ => (1.0, 0.0),
        }
    }

    /// The operation's name, as used in error messages.
    pub fn name(&self) -> &'static str {
        match self {
            Self::Unary(op) => op.name(),
            Self::Binary(op) => op.name(),
            Self::Select => "where",
            Self::AsType(_) => "astype",
            Self::Reshape(_) => "reshape",
            Self::Squeeze(_) => "squeeze",
            Self::ExpandDims(_) => "expand_dims",
            Self::Transpose(_) => "transpose",
            Self::Slice { .. } => "slice",
            Self::Broadcast(_) => "broadcast_to",
            Self::AsStrided { .. } => "as_strided",
            Self::StopGradient => "stop_gradient",
            Self::NumberOfElements { .. } => "number_of_elements",
            Self::View(_) => "view",
            Self::ToFp8 => "to_fp8",
            Self::SortedOffsets { .. } => "sorted_offsets",
            Self::FileRows(_) => "file_rows",
            Self::FromFp8(_) => "from_fp8",
            Self::SliceUpdate { .. } => "slice_update",
            Self::Reduce { op, .. } => op.name(),
            Self::ArgReduce { op, .. } => op.name(),
            Self::GatherAxis { .. } => "take_along_axis",
            Self::ScatterAxis { reduce, .. } => reduce.name(),
            Self::Concatenate { .. } => "concatenate",
            Self::Sort { .. } => "sort",
            Self::ArgSort { .. } => "argsort",
            Self::Scan { op, .. } => op.name(),
            Self::Matmul => "matmul",
            Self::AddMM { .. } => "addmm",
            Self::RandomBits { .. } => "random_bits",
            Self::Arange { .. } => "arange",
            Self::Fast(op) => op.name(),
            Self::Linalg(op) => op.name(),
            Self::Fft(_) => "fft",
            Self::Compiled(_) => "compiled",
            Self::Quantize { .. } => "quantize",
            Self::Dequantize { .. } => "dequantize",
            Self::QuantizedMatmul { .. } => "quantized_matmul",
            Self::Custom(_) => "custom_function",
            Self::MetalKernel(_) => "metal_kernel",
            Self::Copy => "copy",
            Self::Depends { .. } => "depends",
            Self::Collective { op, .. } => op.name(),
            #[cfg(test)]
            Self::AddMultiply => "add_multiply",
        }
    }

    /// Whether the parameters hold sizes taken from the traced shapes, so a replay on other
    /// shapes would be wrong (MLX's primitives without `output_shapes`): `compile`
    /// traces functions with these once per shape. `Broadcast` is listed; shapeless `compile` re-derives its shape from
    /// the operands it was broadcast against. `Attention` keeps kernel choices made for the
    /// traced lengths.
    pub fn fixes_shape(&self) -> bool {
        use crate::fast::imp::FastOp;
        match self {
            Self::Reshape(_)
            | Self::Slice { .. }
            | Self::SliceUpdate { .. }
            | Self::Broadcast(_)
            | Self::AsStrided { .. }
            | Self::RandomBits { .. }
            | Self::Arange { .. }
            | Self::MetalKernel(_)
            | Self::Fast(FastOp::Attention { .. } | FastOp::CausalSoftmax { .. })
            | Self::Collective {
                op: crate::distributed::CollectiveOp::Recv { .. },
                ..
            } => true,
            Self::Unary(_)
            | Self::Binary(_)
            | Self::Select
            | Self::AsType(_)
            | Self::Transpose(_)
            | Self::Squeeze(_)
            | Self::ExpandDims(_)
            | Self::StopGradient
            | Self::NumberOfElements { .. }
            | Self::View(_)
            | Self::ToFp8
            | Self::FromFp8(_)
            | Self::SortedOffsets { .. }
            | Self::FileRows(_)
            | Self::Reduce { .. }
            | Self::ArgReduce { .. }
            | Self::GatherAxis { .. }
            | Self::ScatterAxis { .. }
            | Self::Sort { .. }
            | Self::ArgSort { .. }
            | Self::Scan { .. }
            | Self::Concatenate { .. }
            | Self::Matmul
            | Self::AddMM { .. }
            | Self::Quantize { .. }
            | Self::Dequantize { .. }
            | Self::QuantizedMatmul { .. }
            | Self::Fast(_)
            | Self::Linalg(_)
            | Self::Fft(_)
            | Self::Compiled(_)
            | Self::Custom(_)
            | Self::Copy
            | Self::Collective { .. }
            | Self::Depends { .. } => false,
            #[cfg(test)]
            Self::AddMultiply => false,
        }
    }

    /// The output shape of a `Squeeze` or `ExpandDims` of an input of shape `dims`.
    pub(crate) fn unit_axes_shape(&self, dims: &[usize]) -> Result<Vec<usize>> {
        let sorted = |axes: &[usize], n: usize| {
            axes.windows(2).all(|w| w[0] < w[1]) && axes.last().is_none_or(|&a| a < n)
        };
        match self {
            Self::Squeeze(axes) => {
                if !sorted(axes, dims.len()) || axes.iter().any(|&a| dims[a] != 1) {
                    return Err(Error::InvalidArgument(format!(
                        "squeeze: cannot remove axes {axes:?} of shape {dims:?}"
                    )));
                }
                Ok(dims
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| !axes.contains(i))
                    .map(|(_, &d)| d)
                    .collect())
            }
            Self::ExpandDims(axes) => {
                let n = dims.len() + axes.len();
                if !sorted(axes, n) {
                    return Err(Error::InvalidArgument(format!(
                        "expand_dims: invalid axes {axes:?} for {n} dimensions"
                    )));
                }
                let mut rest = dims.iter();
                Ok((0..n)
                    .map(|i| {
                        if axes.contains(&i) {
                            1
                        } else {
                            *rest.next().expect("n")
                        }
                    })
                    .collect())
            }
            _ => unreachable!("not a unit-axes view"),
        }
    }

    /// Validates the inputs and infers the outputs, without computing anything.
    pub(crate) fn output_specs(&self, inputs: &[Array]) -> Result<SmallVec<[OutputSpec; 1]>> {
        let computed = |dtype: DType, shape: &[usize]| OutputSpec {
            dtype,
            shape: shape.into(),
            strides: None,
        };
        let spec = match self {
            Self::Unary(op) => {
                let [a] = self.arity::<1>(inputs)?;
                // As the ops layer promotes and rejects (the kernels rely on it).
                let supported = match op {
                    UnaryOp::Negative => a.dtype() != DType::Bool,
                    UnaryOp::Abs | UnaryOp::Conjugate => true,
                    UnaryOp::Imag => a.dtype() == DType::Complex64,
                    UnaryOp::BitwiseInvert => {
                        matches!(
                            a.dtype().category(),
                            Category::Bool | Category::Signed | Category::Unsigned
                        )
                    }
                    op => match a.dtype().category() {
                        Category::Float => true,
                        Category::Complex => op.takes_complex(),
                        _ => false,
                    },
                };
                if !supported {
                    return Err(Error::unsupported_dtype(op.name(), a.dtype()));
                }
                let dtype = match (op, a.dtype()) {
                    (UnaryOp::Abs | UnaryOp::Imag, DType::Complex64) => DType::F32,
                    (_, d) => d,
                };
                computed(dtype, a.dims())
            }
            Self::Binary(op) => {
                let [a, b] = self.arity::<2>(inputs)?;
                self.same_shape_and_dtype(a, b)?;
                let category = a.dtype().category();
                let unsupported = match op {
                    BinaryOp::ArcTan2 => category != Category::Float,
                    BinaryOp::LeftShift | BinaryOp::RightShift => {
                        !matches!(category, Category::Signed | Category::Unsigned)
                    }
                    op if op.is_bitwise() => !matches!(
                        category,
                        Category::Bool | Category::Signed | Category::Unsigned
                    ),
                    BinaryOp::FloorDivide | BinaryOp::Remainder => {
                        matches!(category, Category::Bool | Category::Complex)
                    }
                    BinaryOp::Power => category == Category::Bool,
                    BinaryOp::Divide | BinaryOp::LogAddExp => {
                        !matches!(category, Category::Float | Category::Complex)
                    }
                    _ => false,
                };
                if unsupported {
                    return Err(Error::unsupported_dtype(op.name(), a.dtype()));
                }
                computed(
                    if op.is_comparison() {
                        DType::Bool
                    } else {
                        a.dtype()
                    },
                    a.dims(),
                )
            }
            Self::Select => {
                let [c, a, b] = self.arity::<3>(inputs)?;
                self.same_shape_and_dtype(a, b)?;
                if c.dtype() != DType::Bool || c.dims() != a.dims() {
                    return Err(Error::InvalidArgument(
                        "where: condition must be a bool array of the same shape".into(),
                    ));
                }
                computed(a.dtype(), a.dims())
            }
            Self::AsType(dtype) => {
                let [a] = self.arity::<1>(inputs)?;
                computed(*dtype, a.dims())
            }
            Self::Collective { op, group } => {
                use crate::distributed::CollectiveOp;
                match op {
                    CollectiveOp::Recv { shape, dtype, .. } => {
                        self.arity::<0>(inputs)?;
                        computed(*dtype, shape)
                    }
                    CollectiveOp::Gather => {
                        let [a] = self.arity::<1>(inputs)?;
                        let n = crate::distributed::group_size(*group)?;
                        let mut shape = a.dims().to_vec();
                        match shape.first_mut() {
                            Some(d) => *d *= n,
                            None => shape.push(n),
                        }
                        computed(a.dtype(), &shape)
                    }
                    CollectiveOp::SumScatter => {
                        let [a] = self.arity::<1>(inputs)?;
                        let n = crate::distributed::group_size(*group)?;
                        let mut shape = a.dims().to_vec();
                        shape[0] /= n;
                        computed(a.dtype(), &shape)
                    }
                    CollectiveOp::Reduce(_) | CollectiveOp::Send { .. } => {
                        let [a] = self.arity::<1>(inputs)?;
                        computed(a.dtype(), a.dims())
                    }
                }
            }
            Self::NumberOfElements { axes, dtype, .. } => {
                let [a] = self.arity::<1>(inputs)?;
                if axes.iter().any(|&d| d >= a.ndim()) {
                    return Err(Error::InvalidArgument(format!(
                        "number_of_elements: axes {axes:?} for {} dimensions",
                        a.ndim()
                    )));
                }
                computed(*dtype, &[])
            }
            Self::Squeeze(_) | Self::ExpandDims(_) => {
                let [a] = self.arity::<1>(inputs)?;
                let shape = self.unit_axes_shape(a.dims())?;
                OutputSpec {
                    dtype: a.dtype(),
                    strides: view::nocopy_reshape(a.dims(), a.strides(), &shape),
                    shape: shape.as_slice().into(),
                }
            }
            Self::Reshape(shape) => {
                let [a] = self.arity::<1>(inputs)?;
                if crate::shape::checked_size(shape)? != a.size() {
                    return Err(Error::InvalidArgument(format!(
                        "reshape: cannot reshape {} elements into shape {shape:?}",
                        a.size()
                    )));
                }
                OutputSpec {
                    dtype: a.dtype(),
                    shape: shape.as_slice().into(),
                    strides: view::nocopy_reshape(a.dims(), a.strides(), shape),
                }
            }
            Self::Transpose(axes) => {
                let [a] = self.arity::<1>(inputs)?;
                let (shape, strides) = view::permute(a.dims(), a.strides(), axes)?;
                OutputSpec {
                    dtype: a.dtype(),
                    shape,
                    strides: Some(strides),
                }
            }
            Self::Slice { len, .. } => {
                let [a] = self.arity::<1>(inputs)?;
                let dims = self.dim_slices(a.ndim())?;
                if !region_fits(&dims, a.dims()) {
                    return Err(Error::InvalidArgument(format!(
                        "slice: region {dims:?} does not fit shape {:?}",
                        a.dims()
                    )));
                }
                let (strides, _) = view::slice_geometry(a.strides(), &dims);
                OutputSpec {
                    dtype: a.dtype(),
                    shape: len.as_slice().into(),
                    strides: Some(strides),
                }
            }
            Self::AsStrided {
                shape,
                strides,
                offset,
            } => {
                let [a] = self.arity::<1>(inputs)?;
                if shape.len() != strides.len() || !a.flags().row_contiguous {
                    return Err(Error::InvalidArgument(
                        "as_strided: one stride per dimension of a contiguous array".into(),
                    ));
                }
                // The elements lie between the sums of the negative and the positive steps.
                let (mut low, mut high) = (*offset as i128, *offset as i128);
                for (&n, &s) in shape.iter().zip(strides) {
                    let reach = (n as i128 - 1) * s as i128;
                    low += reach.min(0);
                    high += reach.max(0);
                }
                if !shape.contains(&0) && (low < 0 || high >= a.size() as i128) {
                    return Err(Error::InvalidArgument(format!(
                        "as_strided: the view reaches elements {low} to {high} of an array of {}",
                        a.size()
                    )));
                }
                OutputSpec {
                    dtype: a.dtype(),
                    shape: shape.clone(),
                    strides: Some(strides.as_slice().into()),
                }
            }
            Self::Broadcast(shape) => {
                let [a] = self.arity::<1>(inputs)?;
                let strides = view::broadcast_strides(a.dims(), a.strides(), shape)?;
                OutputSpec {
                    dtype: a.dtype(),
                    shape: shape.as_slice().into(),
                    strides: Some(strides),
                }
            }
            Self::Copy => {
                let [a] = self.arity::<1>(inputs)?;
                computed(a.dtype(), a.dims())
            }
            Self::Depends { n_deps } => {
                if inputs.len() != n_deps + 1 {
                    return Err(Error::InvalidArgument(format!(
                        "depends: {} dependencies expected, got {}",
                        n_deps,
                        inputs.len().saturating_sub(1)
                    )));
                }
                let a = &inputs[0];
                OutputSpec {
                    dtype: a.dtype(),
                    shape: a.dims().into(),
                    strides: Some(a.strides().into()),
                }
            }
            Self::StopGradient => {
                let [a] = self.arity::<1>(inputs)?;
                OutputSpec {
                    dtype: a.dtype(),
                    shape: a.dims().into(),
                    strides: Some(a.strides().into()),
                }
            }
            Self::SortedOffsets { groups } => {
                let [a] = self.arity::<1>(inputs)?;
                if a.dtype() != DType::U32 || a.ndim() == 0 {
                    return Err(Error::InvalidArgument(format!(
                        "sorted_offsets: indices must be uint32 with at least one axis, got {} {:?}",
                        a.dtype(),
                        a.dims()
                    )));
                }
                let mut shape = a.dims()[..a.ndim() - 1].to_vec();
                shape.push(*groups);
                computed(DType::I32, &shape)
            }
            Self::FileRows(table) => {
                let [a] = self.arity::<1>(inputs)?;
                if a.dtype() != DType::I64 {
                    return Err(Error::unsupported_dtype("file_rows", a.dtype()));
                }
                computed(table.dtype(), &table.taken(a.dims()))
            }
            Self::ToFp8 => {
                let [a] = self.arity::<1>(inputs)?;
                if a.dtype().category() != Category::Float {
                    return Err(Error::unsupported_dtype("to_fp8", a.dtype()));
                }
                computed(DType::U8, a.dims())
            }
            Self::FromFp8(dtype) => {
                let [a] = self.arity::<1>(inputs)?;
                if a.dtype() != DType::U8 {
                    return Err(Error::InvalidArgument(format!(
                        "from_fp8: E4M3 bytes must be uint8, got {}",
                        a.dtype()
                    )));
                }
                if dtype.category() != Category::Float {
                    return Err(Error::unsupported_dtype("from_fp8", *dtype));
                }
                computed(*dtype, a.dims())
            }
            Self::View(dtype) => {
                let [a] = self.arity::<1>(inputs)?;
                let (from, to) = (a.dtype().size(), dtype.size());
                if from == to {
                    OutputSpec {
                        dtype: *dtype,
                        shape: a.dims().into(),
                        strides: Some(a.strides().into()),
                    }
                } else {
                    let n = a.ndim();
                    let last = a.dims().last().copied();
                    let scaled = match last {
                        Some(d) if (d * from) % to == 0 => d * from / to,
                        _ => {
                            return Err(Error::InvalidArgument(match last {
                                None => format!(
                                    "view: a scalar of {} cannot be viewed as {dtype} (another size)",
                                    a.dtype()
                                ),
                                Some(d) => format!(
                                    "view: the last dimension ({d}) times {from} bytes does not                                      divide into {dtype} values of {to} bytes"
                                ),
                            }));
                        }
                    };
                    let mut shape: Shape = a.dims().into();
                    shape[n - 1] = scaled;
                    // A row-contiguous input stays shared (when its offset divides); others
                    // are copied first, row-contiguous as well.
                    let row = crate::shape::flags_for(a.dims(), a.strides()).row_contiguous;
                    OutputSpec {
                        dtype: *dtype,
                        strides: row.then(|| crate::shape::row_contiguous_strides(&shape)),
                        shape,
                    }
                }
            }
            Self::SliceUpdate { len, .. } => {
                let [base, update] = self.arity::<2>(inputs)?;
                let dims = self.dim_slices(base.ndim())?;
                if !region_fits(&dims, base.dims()) || update.dims() != len.as_slice() {
                    return Err(Error::InvalidArgument(format!(
                        "slice_update: region {dims:?} does not fit shape {:?} with update {:?}",
                        base.dims(),
                        update.dims()
                    )));
                }
                if base.dtype() != update.dtype() {
                    return Err(Error::dtype_mismatch(
                        "slice_update",
                        base.dtype(),
                        update.dtype(),
                    ));
                }
                computed(base.dtype(), base.dims())
            }
            Self::Reduce { op, axes } => {
                let [a] = self.arity::<1>(inputs)?;
                let shape = self.reduced_shape(a.dims(), axes)?;
                if !axes.windows(2).all(|w| w[0] < w[1]) {
                    return Err(Error::InvalidArgument(format!(
                        "{}: axes {axes:?} must be sorted and unique",
                        self.name()
                    )));
                }
                let supported = match op {
                    ReduceOp::And | ReduceOp::Or => a.dtype() == DType::Bool,
                    _ => true,
                };
                if !supported {
                    return Err(Error::unsupported_dtype(self.name(), a.dtype()));
                }
                let ordered = matches!(op, ReduceOp::Max | ReduceOp::Min);
                if ordered && axes.iter().any(|&d| a.dims()[d] == 0) {
                    return Err(Error::InvalidArgument(format!(
                        "{}: cannot reduce a zero-length axis (no identity)",
                        self.name()
                    )));
                }
                computed(a.dtype(), &shape)
            }
            Self::ArgReduce { axis, .. } => {
                let [a] = self.arity::<1>(inputs)?;
                computed(DType::U32, &self.reduced_shape(a.dims(), &[*axis])?)
            }
            Self::GatherAxis { axis } => {
                let [src, indices] = self.arity::<2>(inputs)?;
                self.indexed(src, indices, *axis)?;
                computed(src.dtype(), indices.dims())
            }
            Self::ScatterAxis { axis, reduce } => {
                let [dst, indices, updates] = self.arity::<3>(inputs)?;
                self.indexed(dst, indices, *axis)?;
                if matches!(reduce, ScatterReduce::Max | ScatterReduce::Min)
                    && dst.dtype() == DType::Complex64
                {
                    return Err(Error::InvalidArgument(format!(
                        "{}: complex64 has no order",
                        self.name()
                    )));
                }
                if updates.dims() != indices.dims() {
                    return Err(Error::shape_mismatch(
                        self.name(),
                        indices.dims(),
                        updates.dims(),
                    ));
                }
                if updates.dtype() != dst.dtype() {
                    return Err(Error::dtype_mismatch(
                        self.name(),
                        dst.dtype(),
                        updates.dtype(),
                    ));
                }
                computed(dst.dtype(), dst.dims())
            }
            Self::Sort { axis } | Self::ArgSort { axis } | Self::Scan { axis, .. } => {
                let [a] = self.arity::<1>(inputs)?;
                if *axis >= a.ndim() {
                    return Err(Error::InvalidArgument(format!(
                        "{}: axis {axis} out of range for {} dimensions",
                        self.name(),
                        a.ndim()
                    )));
                }
                let float_only = matches!(
                    self,
                    Self::Scan {
                        op: ScanOp::LogAddExp,
                        ..
                    }
                );
                let category = a.dtype().category();
                if float_only && !matches!(category, Category::Float | Category::Complex) {
                    return Err(Error::unsupported_dtype(self.name(), a.dtype()));
                }
                let dtype = match self {
                    Self::ArgSort { .. } => DType::U32,
                    _ => a.dtype(),
                };
                computed(dtype, a.dims())
            }
            Self::Concatenate { axis } => {
                let first = inputs.first().ok_or_else(|| {
                    Error::InvalidArgument("concatenate: no arrays to join".into())
                })?;
                if *axis >= first.ndim() {
                    return Err(Error::InvalidArgument(format!(
                        "concatenate: axis {axis} out of range for {} dimensions",
                        first.ndim()
                    )));
                }
                let mut shape: Shape = first.dims().into();
                for a in &inputs[1..] {
                    let fits = a.ndim() == first.ndim()
                        && a.dims()
                            .iter()
                            .zip(first.dims())
                            .enumerate()
                            .all(|(d, (x, y))| d == *axis || x == y);
                    if !fits {
                        return Err(Error::shape_mismatch("concatenate", first.dims(), a.dims()));
                    }
                    if a.dtype() != first.dtype() {
                        return Err(Error::dtype_mismatch(
                            "concatenate",
                            first.dtype(),
                            a.dtype(),
                        ));
                    }
                    shape[*axis] = shape[*axis].checked_add(a.dims()[*axis]).ok_or_else(|| {
                        Error::InvalidArgument("concatenate: the joined size overflows".into())
                    })?;
                }
                computed(first.dtype(), &shape)
            }
            Self::Matmul | Self::AddMM { .. } => {
                let (a, b) = match self {
                    Self::Matmul => {
                        let [a, b] = self.arity::<2>(inputs)?;
                        (a, b)
                    }
                    _ => {
                        let [a, b, _] = self.arity::<3>(inputs)?;
                        (a, b)
                    }
                };
                let (sa, sb) = (a.dims(), b.dims());
                let n = sa.len();
                let valid =
                    n >= 2 && sb.len() == n && sa[..n - 2] == sb[..n - 2] && sa[n - 1] == sb[n - 2];
                if !valid {
                    return Err(Error::shape_mismatch(self.name(), sa, sb));
                }
                if a.dtype() != b.dtype() {
                    return Err(Error::dtype_mismatch(self.name(), a.dtype(), b.dtype()));
                }
                if !matches!(a.dtype().category(), Category::Float | Category::Complex) {
                    return Err(Error::unsupported_dtype(self.name(), a.dtype()));
                }
                let mut shape: Shape = sa.into();
                shape[n - 1] = sb[n - 1];
                if let Self::AddMM { .. } = self {
                    let c = &inputs[2];
                    if c.dims() != shape.as_slice() || c.dtype() != a.dtype() {
                        return Err(Error::InvalidArgument(format!(
                            "addmm: c must be {} of shape {shape:?}, got {} {:?}",
                            a.dtype(),
                            c.dtype(),
                            c.dims()
                        )));
                    }
                }
                computed(a.dtype(), &shape)
            }
            Self::RandomBits { shape, width } => {
                let [keys] = self.arity::<1>(inputs)?;
                if keys.dtype() != DType::U32 || keys.dims().last() != Some(&2) {
                    return Err(Error::InvalidArgument(format!(
                        "random_bits: keys must be uint32 of shape [..., 2], got {} {:?}",
                        keys.dtype(),
                        keys.dims()
                    )));
                }
                let dtype = match width {
                    1 => DType::U8,
                    2 => DType::U16,
                    4 => DType::U32,
                    _ => {
                        return Err(Error::InvalidArgument(format!(
                            "random_bits: width must be 1, 2 or 4, got {width}"
                        )));
                    }
                };
                let out: Vec<usize> = keys.dims()[..keys.ndim() - 1]
                    .iter()
                    .chain(shape)
                    .copied()
                    .collect();
                computed(dtype, &out)
            }
            Self::Arange { len, dtype, .. } => {
                self.arity::<0>(inputs)?;
                computed(*dtype, &[*len])
            }
            Self::Fft(op) => {
                let (dtype, shape) = op.output(inputs)?;
                computed(dtype, &shape)
            }
            Self::Linalg(op) => {
                return Ok(op
                    .outputs(inputs)?
                    .into_iter()
                    .map(|(d, shape)| computed(d, &shape))
                    .collect());
            }
            Self::Fast(op) => {
                let strides = op.output_strides(inputs);
                // A declared layout is the first output's (the attention's log-sum-exp
                // is row-contiguous).
                return Ok(op
                    .outputs(inputs)?
                    .into_iter()
                    .enumerate()
                    .map(|(i, (dtype, shape))| OutputSpec {
                        dtype,
                        shape: shape.into(),
                        strides: if i == 0 { strides.clone() } else { None },
                    })
                    .collect());
            }
            Self::Compiled(fused) => {
                let dtypes: Vec<DType> = inputs.iter().map(Array::dtype).collect();
                if dtypes != fused.inputs() {
                    return Err(Error::InvalidArgument(format!(
                        "compiled: inputs {dtypes:?}, expected {:?}",
                        fused.inputs()
                    )));
                }
                let shape = inputs[0].dims();
                if let Some(other) = inputs.iter().find(|a| a.dims() != shape) {
                    return Err(Error::shape_mismatch("compiled", shape, other.dims()));
                }
                return Ok(fused
                    .dtypes()
                    .into_iter()
                    .map(|d| computed(d, shape))
                    .collect());
            }
            Self::Quantize { quant } => {
                let w = match inputs {
                    [w] => w,
                    [w, g] => {
                        self.global_scale(*quant, g)?;
                        w
                    }
                    _ => return Err(self.arity::<1>(inputs).unwrap_err()),
                };
                let (group_size, bits) = quant.checked(self.name())?;
                let n = w.ndim();
                if !matches!(w.dtype(), DType::F16 | DType::BF16 | DType::F32) {
                    return Err(Error::unsupported_dtype("quantize", w.dtype()));
                }
                if n < 2 || w.dims()[n - 1] % group_size != 0 {
                    return Err(Error::InvalidArgument(format!(
                        "quantize: needs at least 2 dimensions with the last divisible by \
                         the group size {group_size}, got shape {:?}",
                        w.dims()
                    )));
                }
                let last = w.dims()[n - 1];
                let with_last = |d: usize| {
                    let mut s: Shape = w.dims().into();
                    s[n - 1] = d;
                    s
                };
                let packed = computed(DType::U32, &with_last(last * bits / 32));
                if quant.mode != crate::QuantMode::Affine {
                    return Ok(smallvec![
                        packed,
                        computed(DType::U8, &with_last(last / group_size))
                    ]);
                }
                let groups = computed(w.dtype(), &with_last(last / group_size));
                return Ok(smallvec![packed, groups.clone(), groups]);
            }
            Self::Dequantize { quant, dtype } => {
                let affine = quant.mode == crate::QuantMode::Affine;
                // A floating-point mode's third input is an NVFP4 global scale.
                let scaled = !affine && inputs.len() == 3;
                if scaled {
                    self.global_scale(*quant, &inputs[2])?;
                }
                let w =
                    self.quantized_arity(inputs, 2 + usize::from(affine) + usize::from(scaled))?;
                let mut shape: Shape = w.dims().into();
                let n = shape.len();
                shape[n - 1] = self.quantized_columns(w, &inputs[1..], *quant)?;
                if (affine && *dtype != inputs[1].dtype())
                    || !matches!(dtype, DType::F16 | DType::BF16 | DType::F32)
                {
                    return Err(Error::unsupported_dtype("dequantize", *dtype));
                }
                computed(*dtype, &shape)
            }
            Self::QuantizedMatmul {
                quant, transpose, ..
            } => {
                let affine = quant.mode == crate::QuantMode::Affine;
                // A floating-point mode's fourth input is an NVFP4 global scale.
                let scaled = !affine && inputs.len() == 4;
                if scaled {
                    self.global_scale(*quant, &inputs[3])?;
                }
                let x =
                    self.quantized_arity(inputs, 3 + usize::from(affine) + usize::from(scaled))?;
                let (w, scales) = (&inputs[1], &inputs[2]);
                let columns = self.quantized_columns(w, &inputs[2..], *quant)?;
                let rows = w.dims()[w.ndim() - 2];
                let (inner, outer) = if *transpose {
                    (columns, rows)
                } else {
                    (rows, columns)
                };
                let (xn, wn) = (x.ndim(), w.ndim());
                let batch_ok = wn == 2 || (xn == wn && x.dims()[..xn - 2] == w.dims()[..wn - 2]);
                if xn == 0 || x.dims()[xn - 1] != inner || !batch_ok {
                    return Err(Error::shape_mismatch(
                        "quantized_matmul",
                        x.dims(),
                        w.dims(),
                    ));
                }
                if affine && x.dtype() != scales.dtype() {
                    return Err(Error::dtype_mismatch(
                        "quantized_matmul",
                        x.dtype(),
                        scales.dtype(),
                    ));
                }
                if !matches!(x.dtype(), DType::F16 | DType::BF16 | DType::F32) {
                    return Err(Error::unsupported_dtype("quantized_matmul", x.dtype()));
                }
                let mut shape: Shape = x.dims().into();
                shape[xn - 1] = outer;
                computed(x.dtype(), &shape)
            }
            Self::MetalKernel(call) => {
                return Ok(call
                    .outputs
                    .iter()
                    .map(|(dtype, shape)| computed(*dtype, shape))
                    .collect());
            }
            Self::Custom(call) => {
                let outputs = inputs.get(call.primals..).unwrap_or_default();
                if outputs.is_empty() {
                    return Err(Error::InvalidArgument(
                        "custom_function: the function must return at least one array".into(),
                    ));
                }
                return Ok(outputs
                    .iter()
                    .map(|a| OutputSpec {
                        dtype: a.dtype(),
                        shape: a.dims().into(),
                        strides: Some(a.strides().into()),
                    })
                    .collect());
            }
            #[cfg(test)]
            Self::AddMultiply => {
                let [a, b] = self.arity::<2>(inputs)?;
                self.same_shape_and_dtype(a, b)?;
                let spec = computed(a.dtype(), a.dims());
                return Ok(smallvec![spec.clone(), spec]);
            }
        };
        Ok(smallvec![spec])
    }

    /// The per-dimension slices of a `Slice` or `SliceUpdate` primitive over `ndim`
    /// dimensions.
    pub(crate) fn dim_slices(&self, ndim: usize) -> Result<Vec<DimSlice>> {
        match self {
            Self::Slice { start, step, len } | Self::SliceUpdate { start, step, len }
                if start.len() == ndim && step.len() == ndim && len.len() == ndim =>
            {
                Ok((0..ndim)
                    .map(|i| DimSlice {
                        start: start[i],
                        step: step[i],
                        len: len[i],
                    })
                    .collect())
            }
            _ => Err(Error::InvalidArgument(
                "slice: one start, step and length per dimension".into(),
            )),
        }
    }

    /// The first input of a quantized primitive with `arity` inputs (affine has one more:
    /// the biases).
    /// MLX's `validate_global_scale`: NVFP4 only, one float32 value.
    pub(crate) fn global_scale(&self, quant: crate::Quant, g: &Array) -> Result<()> {
        let name = self.name();
        if quant.mode != crate::QuantMode::Nvfp4 {
            return Err(Error::InvalidArgument(format!(
                "{name}: a global scale is only supported for nvfp4, got {}",
                quant.mode
            )));
        }
        if g.size() != 1 || g.dtype() != DType::F32 {
            return Err(Error::InvalidArgument(format!(
                "{name}: the global scale must be one float32 value, got {} {:?}",
                g.dtype(),
                g.dims()
            )));
        }
        Ok(())
    }

    fn quantized_arity<'a>(&self, inputs: &'a [Array], arity: usize) -> Result<&'a Array> {
        if inputs.len() != arity {
            return Err(Error::InvalidArgument(format!(
                "{}: {arity} inputs expected, got {}",
                self.name(),
                inputs.len()
            )));
        }
        Ok(&inputs[0])
    }

    /// The number of values per row of packed codes `w` (uint32, at least 2-D), after
    /// validating it against `[scales[, biases]]` (affine: one float dtype, equal shapes;
    /// floating-point modes: uint8 scales), one value per group, as MLX's
    /// `validate_quantized_input`.
    pub(crate) fn quantized_columns(
        &self,
        w: &Array,
        groups: &[Array],
        quant: crate::Quant,
    ) -> Result<usize> {
        quant.packed_columns(self.name(), w, &groups[0], groups.get(1))
    }

    /// Validates an indexing operation's array and indices: integer indices with the
    /// array's shape except along `axis`.
    fn indexed(&self, array: &Array, indices: &Array, axis: usize) -> Result<()> {
        if !matches!(
            indices.dtype().category(),
            crate::Category::Signed | crate::Category::Unsigned
        ) {
            return Err(Error::InvalidArgument(format!(
                "{}: indices must be integers, got {}",
                self.name(),
                indices.dtype()
            )));
        }
        let fits = indices.ndim() == array.ndim()
            && axis < array.ndim()
            && indices
                .dims()
                .iter()
                .zip(array.dims())
                .enumerate()
                .all(|(d, (i, a))| d == axis || i == a);
        if !fits {
            return Err(Error::InvalidArgument(format!(
                "{}: indices of shape {:?} do not fit an array of shape {:?} along axis {axis}",
                self.name(),
                indices.dims(),
                array.dims()
            )));
        }
        if array.dims()[axis] == 0 && indices.size() > 0 {
            return Err(Error::InvalidArgument(format!(
                "{}: cannot index an empty axis",
                self.name()
            )));
        }
        Ok(())
    }

    /// `shape` with `axes` set to 1, after validating the axes.
    fn reduced_shape(&self, shape: &[usize], axes: &[usize]) -> Result<Shape> {
        let mut out: Shape = shape.into();
        for &axis in axes {
            *out.get_mut(axis).ok_or_else(|| {
                Error::InvalidArgument(format!(
                    "{}: axis {axis} out of range for shape {shape:?}",
                    self.name()
                ))
            })? = 1;
        }
        Ok(out)
    }

    fn arity<'a, const N: usize>(&self, inputs: &'a [Array]) -> Result<&'a [Array; N]> {
        inputs.try_into().map_err(|_| {
            Error::InvalidArgument(format!(
                "{} takes {N} inputs, got {}",
                self.name(),
                inputs.len()
            ))
        })
    }

    fn same_shape_and_dtype(&self, a: &Array, b: &Array) -> Result<()> {
        if a.dims() != b.dims() {
            return Err(Error::shape_mismatch(self.name(), a.dims(), b.dims()));
        }
        if a.dtype() != b.dtype() {
            return Err(Error::dtype_mismatch(self.name(), a.dtype(), b.dtype()));
        }
        Ok(())
    }
}

/// A row-contiguous copy of `x` ([`Primitive::Copy`]).
pub(crate) fn copy(x: &Array) -> Result<Array> {
    Ok(Array::from_op(Primitive::Copy, vec![x.clone()])?.swap_remove(0))
}

/// `x`, evaluated after `deps` ([`Primitive::Depends`]).
pub(crate) fn depends(x: &Array, deps: &[Array]) -> Result<Array> {
    let mut inputs = Vec::with_capacity(deps.len() + 1);
    inputs.push(x.clone());
    inputs.extend_from_slice(deps);
    let primitive = Primitive::Depends { n_deps: deps.len() };
    Ok(Array::from_op(primitive, inputs)?.swap_remove(0))
}

/// Whether each dimension's slice selects indices within `shape` with a non-zero step (a
/// zero-length slice starts at most at the end), so that no offset computed from it
/// overflows. The step of a slice of at most one index is never applied (any value).
pub(crate) fn region_fits(dims: &[DimSlice], shape: &[usize]) -> bool {
    dims.len() == shape.len()
        && dims.iter().zip(shape).all(|(d, &n)| {
            if d.step == 0 {
                return false;
            }
            if d.len == 0 {
                return d.start <= n;
            }
            let last = isize::try_from(d.len - 1)
                .ok()
                .and_then(|steps| steps.checked_mul(d.step))
                .and_then(|span| isize::try_from(d.start).ok()?.checked_add(span));
            d.start < n && last.is_some_and(|last| (0..n as isize).contains(&last))
        })
}

#[cfg(test)]
mod tests {
    use std::collections::hash_map::DefaultHasher;
    use std::hash::{Hash, Hasher};

    use super::*;

    fn hash(p: &Primitive) -> u64 {
        let mut h = DefaultHasher::new();
        p.hash(&mut h);
        h.finish()
    }

    #[test]
    fn equal_primitives_compare_and_hash_equal() {
        let add = Primitive::Binary(BinaryOp::Add);
        assert_eq!(add, Primitive::Binary(BinaryOp::Add));
        assert_eq!(hash(&add), hash(&Primitive::Binary(BinaryOp::Add)));
        assert_ne!(add, Primitive::Binary(BinaryOp::Multiply));
        let s = |start: Vec<usize>| Primitive::Slice {
            start,
            step: vec![1],
            len: vec![2],
        };
        assert_eq!(s(vec![1]), s(vec![1]));
        assert_ne!(s(vec![1]), s(vec![2]));
    }
}
