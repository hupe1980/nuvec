//! Evaluation on CUDA. Kernels are submitted in order; published arrays contain only submitted
//! writes.

use nuvec_gpu::cuda::{
    Buffer, Combine, CudaError, Device, Packing,
    arrays::{self as launch, Axis},
    elementwise::{Arg, Binary, Element, Step, Unary},
    kernels::{self, View},
    layers,
    ptx::DType as Ty,
};
use smallvec::SmallVec;

use crate::{
    Array, BackendStatus, DType, Error, QuantMode, Result,
    array::{Data, Output},
    buffer::Buffer as Storage,
    composed,
    fast::FastOp,
    fused::{Fused, FusedRef},
    kernels::Operand,
    primitive::{ArgReduceOp, BinaryOp, Primitive, ReduceOp, ScanOp, ScatterReduce, UnaryOp},
    shape::Shape,
};

pub(crate) fn error(e: CudaError) -> Error {
    match e {
        CudaError::OutOfMemory { bytes, free } => Error::OutOfMemory { bytes, free },
        other => Error::Backend(other.to_string()),
    }
}

pub(crate) fn runtime() -> Result<&'static Device> {
    Device::shared().map_err(|e| error(e.clone()))
}

pub(crate) fn status() -> BackendStatus {
    match Device::shared() {
        Ok(_) => BackendStatus::Ready,
        Err(CudaError::Unsupported(_)) => BackendStatus::Unsupported,
        Err(CudaError::NoDevice(_)) => BackendStatus::NoDevice,
        Err(_) => BackendStatus::DriverError,
    }
}

pub(crate) fn import(data: Data, dtype: DType, shape: &[usize]) -> Result<Data> {
    let bytes = crate::shape::checked_nbytes(shape, dtype.size())?;
    let start = usize::try_from(data.offset)
        .ok()
        .and_then(|i| i.checked_mul(dtype.size()))
        .ok_or_else(|| Error::Backend("CUDA input offset overflow".into()))?;
    let src = data
        .buffer
        .bytes()
        .get(start..)
        .and_then(|s| s.get(..bytes))
        .ok_or_else(|| Error::Backend("CUDA input exceeds storage".into()))?;
    upload(src, dtype, shape)
}

/// A copy on the GPU of the elements `meta` reaches in host memory, with their strides.
pub(crate) fn place(data: &Data, meta: &Output) -> Result<Data> {
    let (mut low, mut high) = (data.offset, data.offset);
    for (&n, &stride) in meta.shape.iter().zip(meta.strides.iter()) {
        let reach = (n as isize - 1).max(0) * stride;
        low += reach.min(0);
        high += reach.max(0);
    }
    let size = meta.dtype.size();
    let count = if meta.size == 0 { 0 } else { high - low + 1 };
    let bytes = usize::try_from(low)
        .ok()
        .and_then(|low| data.buffer.bytes().get(low * size..))
        .and_then(|b| b.get(..count as usize * size))
        .ok_or_else(|| Error::Backend("CUDA input exceeds storage".into()))?;
    let shape: &[usize] = match meta.shape.is_empty() {
        true => &[],
        false => &[count as usize],
    };
    let mut placed = upload(bytes, meta.dtype, shape)?;
    placed.offset = data.offset - low;
    Ok(placed)
}

/// Whether kernels take elements of `dtype`. Arrays of the others stay in host memory.
pub(crate) fn storage_supported(dtype: DType) -> bool {
    !matches!(dtype, DType::F64 | DType::Complex64)
}

/// Whether `op` runs on the GPU over these arrays. The CPU runs the rest.
pub(crate) fn supports(op: &Primitive, inputs: &[Array], outputs: &[Output]) -> bool {
    let mut arrays = outputs.iter().chain(inputs.iter().map(Array::out));
    !matches!(
        op,
        Primitive::Linalg(_)
            | Primitive::Fft(_)
            | Primitive::FileRows(_)
            | Primitive::Collective { .. }
            | Primitive::MetalKernel(_)
    ) && arrays.all(|out| {
        storage_supported(out.dtype)
            && out.shape.len() <= nuvec_gpu::cuda::ptx::MAX_DIMS
            && out.size <= i32::MAX as usize
            && out.strides.iter().all(|&s| i32::try_from(s).is_ok())
    })
}

pub(crate) fn upload(src: &[u8], dtype: DType, shape: &[usize]) -> Result<Data> {
    let device = crate::default_stream().device;
    if device.index != 0 {
        return Err(Error::UnsupportedDevice(device));
    }
    let bytes = crate::shape::checked_nbytes(shape, dtype.size())?;
    if shape.is_empty() && dtype == DType::F32 && src == [0; 4] {
        let zero = nuvec_gpu::cuda::ArrayBuffer::zero_f32(runtime()?).map_err(error)?;
        return Ok(Data::new(Storage::from_cuda(zero)));
    }
    let mut buffer = Buffer::new(runtime()?, bytes).map_err(error)?;
    buffer.copy_from_host(src).map_err(error)?;
    Ok(Data::new(Storage::from_cuda(buffer)))
}

/// The kernels' name of an element type.
fn element(dtype: DType) -> Result<Element> {
    Ok(match dtype {
        DType::Bool => Element::Bool,
        DType::U8 => Element::U8,
        DType::U16 => Element::U16,
        DType::U32 => Element::U32,
        DType::U64 => Element::U64,
        DType::I8 => Element::I8,
        DType::I16 => Element::I16,
        DType::I32 => Element::I32,
        DType::I64 => Element::I64,
        DType::F16 => Element::F16,
        DType::BF16 => Element::BF16,
        DType::F32 => Element::F32,
        _ => return Err(Error::unsupported_dtype("CUDA", dtype)),
    })
}

fn float(dtype: DType) -> Result<Ty> {
    match dtype {
        DType::F32 => Ok(Ty::F32),
        DType::F16 => Ok(Ty::F16),
        DType::BF16 => Ok(Ty::BF16),
        _ => Err(Error::unsupported_dtype("CUDA", dtype)),
    }
}

/// The steps between the elements of a dense array.
fn natural(shape: &[usize]) -> SmallVec<[i32; 4]> {
    let mut strides: SmallVec<[i32; 4]> = SmallVec::from_elem(0, shape.len());
    let mut step = 1i64;
    for (s, &d) in strides.iter_mut().zip(shape).rev() {
        // The size of a nonempty array fits an i32 (`supports`).
        *s = step as i32;
        step *= d as i64;
    }
    strides
}

fn allocate(d: &'static Device, dtype: DType, n: usize) -> Result<Buffer> {
    Buffer::new(d, crate::shape::checked_nbytes(&[n], dtype.size())?).map_err(error)
}

/// Where elements start.
type At<'a> = (&'a Buffer, usize);

/// An array on the device.
#[derive(Clone)]
struct Strided<'a> {
    buffer: &'a Buffer,
    offset: usize,
    shape: Shape,
    strides: SmallVec<[i32; 4]>,
    dtype: DType,
}

/// Row-major elements: shared with the array they come from, or a copy.
enum Dense<'a> {
    Shared(&'a Buffer, usize),
    Packed(Buffer),
}

impl Dense<'_> {
    fn at(&self) -> (&Buffer, usize) {
        match self {
            Self::Shared(buffer, offset) => (buffer, *offset),
            Self::Packed(buffer) => (buffer, 0),
        }
    }
}

impl<'a> Strided<'a> {
    fn new((meta, data): Operand<'a>) -> Result<Self> {
        Ok(Self {
            buffer: data.buffer.cuda()?,
            offset: usize::try_from(data.offset)
                .map_err(|_| Error::Backend("negative CUDA offset".into()))?,
            shape: meta.shape.clone(),
            strides: meta
                .strides
                .iter()
                .map(|&s| {
                    i32::try_from(s).map_err(|_| Error::Backend("CUDA stride out of range".into()))
                })
                .collect::<Result<_>>()?,
            dtype: meta.dtype,
        })
    }

    /// Dense elements of `buffer`.
    fn whole(buffer: &'a Buffer, dtype: DType, shape: &[usize]) -> Self {
        Self {
            buffer,
            offset: 0,
            shape: shape.into(),
            strides: natural(shape),
            dtype,
        }
    }

    fn view(&self) -> View<'_> {
        View {
            buffer: self.buffer,
            offset: self.offset,
            strides: &self.strides,
        }
    }

    fn operand(&self) -> Result<(Element, View<'_>)> {
        Ok((element(self.dtype)?, self.view()))
    }

    fn size(&self) -> usize {
        self.shape.iter().product()
    }

    /// The axes in another order.
    fn permuted(mut self, order: &[usize]) -> Self {
        self.strides = order.iter().map(|&i| self.strides[i]).collect();
        self.shape = order.iter().map(|&i| self.shape[i]).collect();
        self
    }

    /// The nonempty `axis` from its end.
    fn reversed(mut self, axis: usize) -> Self {
        let last = (self.shape[axis] as i64 - 1) * i64::from(self.strides[axis]);
        self.offset = (self.offset as i64 + last) as usize;
        self.strides[axis] = -self.strides[axis];
        self
    }

    /// The first of a stack of matrices.
    fn matrix(mut self) -> Self {
        let batch = self.shape.len() - 2;
        self.shape.drain(..batch);
        self.strides.drain(..batch);
        self
    }

    /// Whether every matrix of a stack is the same one.
    fn repeats(&self) -> bool {
        let batch = self.shape.len() - 2;
        let mut axes = self.shape.iter().zip(&self.strides).take(batch);
        axes.all(|(&n, &s)| n == 1 || s == 0)
    }

    /// Whether the elements lie in row-major order without gaps.
    fn is_dense(&self) -> bool {
        let mut step = 1i64;
        self.shape.iter().zip(&self.strides).rev().all(|(&n, &s)| {
            let fits = n == 1 || i64::from(s) == step;
            step *= n as i64;
            fits
        })
    }

    fn dense(self, d: &'static Device) -> Result<Dense<'a>> {
        self.dense_on(d, 1)
    }

    /// The right factor for `m` rows of `x`, and whether it stays the transpose of dense
    /// matrices, as weights are.
    fn right(
        self,
        d: &'static Device,
        x: At<'_>,
        m: usize,
        tf32: bool,
    ) -> Result<(Dense<'a>, bool)> {
        let rank = self.shape.len();
        let (k, n) = (self.shape[rank - 2], self.shape[rank - 1]);
        let mut order: SmallVec<[usize; 4]> = (0..rank).collect();
        order.swap(rank - 2, rank - 1);
        let turned = self.clone().permuted(&order);
        let factors = [x, (self.buffer, self.offset)];
        let keep = !self.is_dense()
            && turned.is_dense()
            && kernels::takes_transposed(float(self.dtype)?, factors, (m, n, k), tf32);
        Ok((if keep { turned } else { self }.dense(d)?, keep))
    }

    /// Row-major elements from an address that is a multiple of `bytes`.
    fn dense_on(self, d: &'static Device, bytes: usize) -> Result<Dense<'a>> {
        if self.is_dense() && (self.offset * self.dtype.size()).is_multiple_of(bytes) {
            return Ok(Dense::Shared(self.buffer, self.offset));
        }
        let mut out = allocate(d, self.dtype, self.size())?;
        self.copy_to(d, &mut out, None)?;
        Ok(Dense::Packed(out))
    }

    /// Copies the elements to the start of `out`, or to an offset with strides.
    fn copy_to(
        &self,
        d: &'static Device,
        out: &mut Buffer,
        place: Option<(usize, &[i32])>,
    ) -> Result<()> {
        launch::copy(d, self.dtype.size(), &self.shape, out, place, self.view()).map_err(error)
    }
}

fn fill(d: &'static Device, dtype: DType, out: &mut Buffer, n: usize, value: f64) -> Result<()> {
    let ty = match dtype {
        DType::Bool => Element::U8,
        _ => element(dtype)?,
    };
    launch::arange(d, ty, out, [n, n], [value, 0.]).map_err(error)
}

fn unary(op: UnaryOp) -> Step {
    use UnaryOp as U;
    Step::Unary(match op {
        // Real numbers are their own conjugates.
        U::Conjugate => return Step::Copy,
        U::Negative => Unary::Negative,
        U::Abs => Unary::Abs,
        U::Exp => Unary::Exp,
        U::Log => Unary::Log,
        U::Sqrt => Unary::Sqrt,
        U::Sin => Unary::Sin,
        U::Cos => Unary::Cos,
        U::Tanh => Unary::Tanh,
        U::Sigmoid => Unary::Sigmoid,
        U::ErfInv => Unary::ErfInv,
        U::Erf => Unary::Erf,
        U::Expm1 => Unary::Expm1,
        U::Log1p => Unary::Log1p,
        U::Log2 => Unary::Log2,
        U::Log10 => Unary::Log10,
        U::Tan => Unary::Tan,
        U::Sinh => Unary::Sinh,
        U::Cosh => Unary::Cosh,
        U::ArcCos => Unary::ArcCos,
        U::ArcCosh => Unary::ArcCosh,
        U::ArcSin => Unary::ArcSin,
        U::ArcSinh => Unary::ArcSinh,
        U::ArcTan => Unary::ArcTan,
        U::ArcTanh => Unary::ArcTanh,
        U::Rsqrt => Unary::Rsqrt,
        U::Floor => Unary::Floor,
        U::Ceil => Unary::Ceil,
        U::Round => Unary::Round,
        U::BitwiseInvert => Unary::BitwiseInvert,
    })
}

fn binary(op: BinaryOp) -> Step {
    use BinaryOp as B;
    Step::Binary(match op {
        B::Add => Binary::Add,
        B::Subtract => Binary::Subtract,
        B::Multiply => Binary::Multiply,
        B::Divide => Binary::Divide,
        B::Maximum => Binary::Maximum,
        B::Minimum => Binary::Minimum,
        B::LogAddExp => Binary::LogAddExp,
        B::FloorDivide => Binary::FloorDivide,
        B::Power => Binary::Power,
        B::Equal => Binary::Equal,
        B::NotEqual => Binary::NotEqual,
        B::Less => Binary::Less,
        B::LessEqual => Binary::LessEqual,
        B::Greater => Binary::Greater,
        B::GreaterEqual => Binary::GreaterEqual,
        B::ArcTan2 => Binary::ArcTan2,
        B::Remainder => Binary::Remainder,
        B::BitwiseAnd => Binary::BitwiseAnd,
        B::BitwiseOr => Binary::BitwiseOr,
        B::BitwiseXor => Binary::BitwiseXor,
        B::LeftShift => Binary::LeftShift,
        B::RightShift => Binary::RightShift,
    })
}

/// The step of an element-wise primitive.
fn step(op: &Primitive) -> Result<Option<Step>> {
    Ok(Some(match op {
        Primitive::Unary(op) => unary(*op),
        Primitive::Binary(op) => binary(*op),
        Primitive::Select => Step::Select,
        Primitive::AsType(to) => Step::Cast(element(*to)?),
        _ => return Ok(None),
    }))
}

/// One kernel for each output of a fused graph.
fn fused(
    d: &'static Device,
    graph: &Fused,
    inputs: &[Operand<'_>],
    outputs: &[Output],
) -> Result<Vec<Data>> {
    let inputs = inputs
        .iter()
        .map(|&i| Strided::new(i))
        .collect::<Result<Vec<_>>>()?;
    let operands = inputs
        .iter()
        .map(Strided::operand)
        .collect::<Result<Vec<_>>>()?;
    let steps = graph
        .steps()
        .map(|(primitive, args)| {
            let args = args.iter().map(|arg| {
                Ok(match *arg {
                    FusedRef::Input(i) => Arg::Input(i),
                    FusedRef::Step(j) => Arg::Step(j),
                    FusedRef::Constant(c) => {
                        let (dtype, value) = graph.constant(c);
                        Arg::Constant(float(dtype)?, value)
                    }
                })
            });
            let step = step(primitive)?.expect("a fused graph is element-wise");
            Ok((step, args.collect::<Result<Vec<_>>>()?))
        })
        .collect::<Result<Vec<_>>>()?;
    let write = |(&last, out): (&usize, &Output)| {
        let mut result = allocate(d, out.dtype, out.size)?;
        let target = (&mut result, element(out.dtype)?, None);
        let key = ("fused", graph.id(), last);
        launch::map(
            d,
            key,
            || steps[..=last].to_vec(),
            &out.shape,
            target,
            &operands,
        )
        .map_err(error)?;
        Ok(published(result))
    };
    graph.outputs().iter().zip(outputs).map(write).collect()
}

fn published(buffer: Buffer) -> Data {
    Data::new(Storage::from_cuda(buffer))
}

/// The axes of a `rank`-dimensional array with `axes` last.
fn moved_last(rank: usize, axes: &[usize]) -> SmallVec<[usize; 4]> {
    let mut order: SmallVec<[usize; 4]> = (0..rank).filter(|i| !axes.contains(i)).collect();
    order.extend_from_slice(axes);
    order
}

/// Multiplications up to which each element of a product is a thread of its own.
const SMALL_PRODUCT: usize = 1 << 14;

/// The matrix product of stacks of matrices, dense in `out`.
fn matmul(
    d: &'static Device,
    out: &mut Buffer,
    shape: &[usize],
    [x, y]: [Strided<'_>; 2],
) -> Result<()> {
    let dtype = x.dtype;
    let ty = float(dtype)?;
    let (batch, sides) = shape.split_at(shape.len() - 2);
    let count: usize = batch.iter().product();
    let [m, n] = [sides[0], sides[1]];
    let k = x.shape[x.shape.len() - 1];
    if k == 0 {
        return fill(d, dtype, out, count * m * n, 0.);
    }
    let tf32 = crate::tf32() && !crate::row_exact();
    let gemm = |out: &mut Buffer, [x, y]: [At<'_>; 2], turned, m: usize, stack| {
        let dims = (m, n, k);
        kernels::gemm_stack(d, ty, (out, 0), [x, y], turned, dims, tf32, stack).map_err(error)
    };
    let stack = |count, steps| kernels::Stack { count, steps };
    // One right side for all: the stack is one tall matrix.
    if y.repeats() {
        let x = x.dense(d)?;
        let (y, turned) = y.matrix().right(d, x.at(), count * m, tf32)?;
        return gemm(out, [x.at(), y.at()], turned, count * m, stack(1, [0; 2]));
    }
    // A tile of a larger kernel would mostly be empty.
    if m * n * k <= SMALL_PRODUCT {
        let (x, y) = (x.dense(d)?, y.dense(d)?);
        return launch::small_products(d, ty, out, x.at(), y.at(), [count, m, n, k]).map_err(error);
    }
    let (x, step) = match x.repeats() {
        true => (x.matrix().dense(d)?, 0),
        false => (x.dense(d)?, m * k),
    };
    let (y, turned) = y.right(d, x.at(), m, tf32)?;
    gemm(
        out,
        [x.at(), y.at()],
        turned,
        m,
        stack(count, [step, k * n]),
    )
}

/// Writes the update of a `SliceUpdate` into `result`, which holds the base.
pub(crate) fn update(
    op: &Primitive,
    out: &Output,
    result: &mut Buffer,
    patch: Operand<'_>,
) -> Result<()> {
    let Primitive::SliceUpdate { start, step, .. } = op else {
        return Err(Error::Backend("expected a CUDA slice update".into()));
    };
    if patch.0.size == 0 {
        return Ok(());
    }
    let whole = natural(&out.shape);
    let offset = start
        .iter()
        .zip(&whole)
        .map(|(&i, &s)| i * s as usize)
        .sum();
    let strides = step
        .iter()
        .zip(&whole)
        .map(|(&by, &s)| {
            i32::try_from(by as i64 * i64::from(s))
                .map_err(|_| Error::Backend("CUDA stride out of range".into()))
        })
        .collect::<Result<SmallVec<[i32; 4]>>>()?;
    Strided::new(patch)?.copy_to(runtime()?, result, Some((offset, &strides)))
}

/// Joins `inputs` along `axis`.
fn concatenate(
    d: &'static Device,
    result: &mut Buffer,
    inputs: &[Operand<'_>],
    out: &Output,
    axis: usize,
) -> Result<()> {
    let strides = natural(&out.shape);
    let mut at = 0;
    for &input in inputs {
        if input.0.size != 0 {
            let place = (at * strides[axis] as usize, &strides[..]);
            Strided::new(input)?.copy_to(d, result, Some(place))?;
        }
        at += input.0.shape[axis];
    }
    Ok(())
}

/// Rows combined along `axis`, each result with those before it.
#[allow(clippy::too_many_arguments)]
fn scan(
    d: &'static Device,
    result: &mut Buffer,
    input: Operand<'_>,
    how: Combine,
    axis: usize,
    reverse: bool,
    inclusive: bool,
) -> Result<()> {
    let x = Strided::new(input)?;
    let shape = x.shape.clone();
    let order = moved_last(shape.len(), &[axis]);
    let rows = [x.size() / shape[axis], shape[axis]];
    let ty = element(x.dtype)?;
    let dtype = x.dtype;
    let turned = |x: Strided<'_>| {
        let x = match reverse {
            true => x.reversed(axis),
            false => x,
        };
        (x.offset, x.permuted(&order).strides)
    };
    let (offset, strides) = turned(x.clone());
    let source = Strided {
        offset,
        strides,
        shape: order.iter().map(|&i| shape[i]).collect(),
        ..x
    };
    let source = source.dense(d)?;
    if axis + 1 == shape.len() && !reverse {
        return launch::scan(d, how, ty, inclusive, result, source.at(), rows).map_err(error);
    }
    let mut lines = allocate(d, dtype, rows[0] * rows[1])?;
    launch::scan(d, how, ty, inclusive, &mut lines, source.at(), rows).map_err(error)?;
    let (offset, strides) = turned(Strided::whole(result, dtype, &shape));
    let lines_shape: Shape = order.iter().map(|&i| shape[i]).collect();
    Strided::whole(&lines, dtype, &lines_shape).copy_to(d, result, Some((offset, &strides)))
}

/// The elements of `x` in order along `axis`, or their indices.
fn sort(
    d: &'static Device,
    result: &mut Buffer,
    input: Operand<'_>,
    axis: usize,
    indices: bool,
) -> Result<()> {
    let x = Strided::new(input)?;
    let order = moved_last(x.shape.len(), &[axis]);
    let (len, ty) = (x.shape[axis], element(x.dtype)?);
    let rows = [x.size() / len, len];
    let lines = x.clone().permuted(&order);
    let shape = lines.shape.clone();
    let lines = lines.dense(d)?;
    if indices && axis + 1 == x.shape.len() {
        return launch::arg_sort(d, ty, result, lines.at(), rows).map_err(error);
    }
    let mut at = allocate(d, DType::U32, x.size())?;
    launch::arg_sort(d, ty, &mut at, lines.at(), rows).map_err(error)?;
    drop(lines);
    // The indices of the moved layout, addressed in the array's own order.
    let mut back: SmallVec<[usize; 4]> = SmallVec::from_elem(0, order.len());
    for (i, &axis) in order.iter().enumerate() {
        back[axis] = i;
    }
    let at = Strided::whole(&at, DType::U32, &shape).permuted(&back);
    match indices {
        true => at.copy_to(d, result, None),
        false => gather(d, result, x, at, axis),
    }
}

/// `result[…] = x[…]` with the coordinate along `axis` from `indices`.
fn gather(
    d: &'static Device,
    result: &mut Buffer,
    mut x: Strided<'_>,
    indices: Strided<'_>,
    axis: usize,
) -> Result<()> {
    let along = Axis {
        extent: x.shape[axis],
        step: std::mem::take(&mut x.strides[axis]),
    };
    let size = x.dtype.size();
    let (shape, source) = (&indices.shape, (x.view(), along));
    launch::gather(d, size, result, shape, source, indices.operand()?).map_err(error)
}

/// `updates` at `indices` along `axis` of `result`, which holds the base.
fn scatter(
    d: &'static Device,
    result: &mut Buffer,
    base: &Output,
    [indices, updates]: [Operand<'_>; 2],
    axis: usize,
    reduce: ScatterReduce,
) -> Result<()> {
    let how = match reduce {
        ScatterReduce::None => None,
        // Bools add as `or` and multiply as `and`.
        ScatterReduce::Sum if base.dtype != DType::Bool => Some(Combine::Sum),
        ScatterReduce::Prod if base.dtype != DType::Bool => Some(Combine::Prod),
        ScatterReduce::Sum | ScatterReduce::Max => Some(Combine::Max),
        ScatterReduce::Prod | ScatterReduce::Min => Some(Combine::Min),
    };
    let (indices, updates) = (Strided::new(indices)?, Strided::new(updates)?);
    let mut place = natural(&base.shape);
    let along = Axis {
        extent: base.shape[axis],
        step: std::mem::take(&mut place[axis]),
    };
    let ty = element(base.dtype)?;
    let write = |ty, out: &mut Buffer, updates: View<'_>| {
        let place = (&place[..], along);
        let at = indices.operand()?;
        launch::scatter(d, ty, how, out, place, &indices.shape, at, updates).map_err(error)
    };
    if how.is_none() || ty.size() > 1 {
        return write(ty, result, updates.view());
    }
    // Combining takes an atomic access, which has no one-byte form: through 32 bits.
    let wide = match ty {
        Element::I8 => (DType::I32, Element::I32),
        _ => (DType::U32, Element::U32),
    };
    let cast = |out: &mut Buffer, to: Element, x: &Strided<'_>| {
        let steps = || vec![(Step::Cast(to), vec![Arg::Input(0)])];
        launch::map(
            d,
            ("cast", to),
            steps,
            &x.shape,
            (out, to, None),
            &[x.operand()?],
        )
        .map_err(error)
    };
    let mut sums = allocate(d, wide.0, base.size)?;
    cast(
        &mut sums,
        wide.1,
        &Strided::whole(result, base.dtype, &base.shape),
    )?;
    let mut values = allocate(d, wide.0, updates.size())?;
    cast(&mut values, wide.1, &updates)?;
    let values = Strided::whole(&values, wide.0, &updates.shape);
    write(wide.1, &mut sums, values.view())?;
    cast(result, ty, &Strided::whole(&sums, wide.0, &base.shape))
}

/// Evaluates the graph that `build` makes of the operands, and lays its outputs out as
/// `outputs` declares.
fn compose(
    operands: &[Operand<'_>],
    outputs: &[Output],
    build: impl FnOnce(&[Array]) -> Result<Vec<Array>>,
) -> Result<Vec<Data>> {
    let device = crate::Device::cuda(0)?;
    let _stream = crate::device::StreamGuard::set(crate::Stream::default_for(device));
    let leaves = operands
        .iter()
        .map(|&(meta, data)| Array::shared_leaf(meta, data.clone()))
        .collect::<Result<Vec<_>>>()?;
    let results = build(&leaves)?;
    drop(leaves);
    crate::async_eval(&results)?;
    let d = runtime()?;
    let lay = |(a, out): (&Array, &Output)| {
        let data = a
            .data()
            .ok_or_else(|| Error::Backend("CUDA: no result".into()))?;
        let meta = a.out();
        if (meta.dtype, &meta.shape) != (out.dtype, &out.shape) {
            return Err(Error::Backend(format!(
                "CUDA: a composed operation gave {:?} {:?} for {:?} {:?}",
                meta.dtype, meta.shape, out.dtype, out.shape
            )));
        }
        if meta.strides == out.strides || meta.flags.row_contiguous && out.flags.row_contiguous {
            return Ok(data);
        }
        let mut result = allocate(d, out.dtype, out.size)?;
        if out.size != 0 {
            let strides = out.strides.iter().map(|&s| s as i32);
            let strides: SmallVec<[i32; 4]> = strides.collect();
            Strided::new((meta, &data))?.copy_to(d, &mut result, Some((0, &strides)))?;
        }
        Ok(published(result))
    };
    results.iter().zip(outputs).map(lay).collect()
}

// A prefix of [batch, heads, capacity, width] keeps the full head stride.
// Offset slices, broadcasts and other permutations use the dense fallback.
fn cache_pitch((meta, data): Operand<'_>) -> Option<usize> {
    let &[batch, heads, keys, width] = meta.shape.as_slice() else {
        return None;
    };
    let &[batch_stride, head_stride, token_stride, 1] = meta.strides.as_slice() else {
        return None;
    };
    let stride = usize::try_from(head_stride).ok()?;
    let n = heads.checked_mul(stride)?;
    let elements = batch.checked_mul(n)?;
    if data.offset != 0
        || width == 0
        || token_stride != width as isize
        || !stride.is_multiple_of(width)
        || stride / width < keys
        || usize::try_from(batch_stride).ok()? != n
        || elements > i32::MAX as usize
        || elements > data.buffer.cuda().ok()?.len() / meta.dtype.size()
    {
        return None;
    }
    Some(stride / width)
}

/// The steps between the rows of a head and between heads of one sequence, `[1, H, L, D]` with
/// contiguous rows: a transpose of heads and tokens needs no packing.
fn head_strides(meta: &Output) -> Option<[usize; 2]> {
    let n = meta.shape.len();
    if n < 3 || meta.strides[n - 1] != 1 || meta.shape[..n - 3].iter().any(|&d| d != 1) {
        return None;
    }
    let step = |axis: usize| usize::try_from(meta.strides[axis]).ok();
    Some([step(n - 2)?, step(n - 3)?])
}

/// The heads and weights of `inputs`, normalized and rotated into `result`: the output, or the
/// cache that holds the other positions.
pub(crate) fn norm_rope(
    op: &FastOp,
    out: &Output,
    result: &mut Buffer,
    inputs: &[Operand<'_>],
) -> Result<()> {
    let FastOp::NormRope {
        eps,
        base,
        scale,
        offset,
        cache,
        positions,
        ..
    } = op
    else {
        return Err(Error::Backend("expected a CUDA norm and rotation".into()));
    };
    let d = runtime()?;
    let shape = &inputs[0].0.shape;
    let [batch, heads, length, width] = [shape[0], shape[1], shape[2], shape[3]];
    let steps = &inputs[0].0.strides;
    let step = |axis: usize| usize::try_from(steps[axis]).ok();
    let strides = match (steps[3], step(2), step(1), step(0)) {
        (1, Some(row), Some(head), Some(sequence)) => Some([row, head, sequence]),
        _ => None,
    };
    let x = Strided::new(inputs[0])?;
    let (x, strides) = match strides {
        Some(strides) => (Dense::Shared(x.buffer, x.offset), strides),
        None => (x.dense(d)?, [width, length * width, heads * length * width]),
    };
    let weights = match eps {
        Some(_) => Some(Strided::new(inputs[1])?.dense(d)?),
        None => None,
    };
    let norm = weights.as_ref().zip(*eps);
    let norm = norm.map(|(w, eps)| (w.at(), f32::from_bits(eps)));
    let dense = |i: usize| match inputs.get(i) {
        Some(&x) => Strided::new(x)?.dense(d).map(Some),
        None => Ok(None),
    };
    let own = if *positions { dense(2)? } else { None };
    let freqs = dense(2 + usize::from(*positions))?;
    let target = kernels::RopeTarget {
        at: if *cache { *offset } else { 0 },
        capacity: out.shape[2],
    };
    let position = i32::try_from(*offset)
        .map_err(|_| Error::Backend("CUDA rotation position overflow".into()))?;
    kernels::norm_rope(
        d,
        float(out.dtype)?,
        (result, target),
        x.at(),
        strides,
        norm,
        [batch, heads, length, width],
        (position, f32::from_bits(*base), f32::from_bits(*scale)),
        freqs.as_ref().map(Dense::at),
        own.as_ref().map(Dense::at),
    )
    .map_err(error)
}

/// [`FastOp::AttentionStep`] of the step's operands over `caches`, keys and values by turns, of
/// these shapes: row-major, and the caller's own if the step writes them.
pub(crate) fn attention_step(
    op: &FastOp,
    steps: &[Operand<'_>],
    (mut caches, shapes): (Vec<Data>, &[&[usize]]),
    outputs: &[Output],
) -> Result<Vec<Data>> {
    let FastOp::AttentionStep {
        scale,
        writes,
        sinks,
        spans,
    } = op
    else {
        return Err(Error::Backend("expected a CUDA attention step".into()));
    };
    let (d, out) = (runtime()?, &outputs[0]);
    if *writes {
        for cache in &mut caches {
            // Nothing else may read what the kernel writes.
            if std::sync::Arc::get_mut(&mut cache.buffer).is_none() {
                return Err(Error::Backend("CUDA step lost exclusive storage".into()));
            }
        }
    }
    let ty = float(out.dtype)?;
    let (heads, width, kv_heads) = (out.shape[1], out.shape[3], shapes[0][1]);
    let dense = |i: usize| Strided::new(steps[i])?.dense_on(d, 16);
    let mut held = Vec::with_capacity(spans.len());
    for ((pair, shape), &(first, last)) in caches.chunks(2).zip(shapes.chunks(2)).zip(spans) {
        held.push(kernels::StepCache {
            cache: [(pair[0].buffer.cuda()?, 0), (pair[1].buffer.cuda()?, 0)],
            pitch: shape[0][2],
            span: [first as usize, last as usize],
        });
    }
    if *writes {
        let (k, v) = (dense(1)?, dense(2)?);
        kernels::step_write(d, ty, &held, [k.at(), v.at()], [kv_heads, width]).map_err(error)?;
    }
    let sinks = match (sinks, steps.last()) {
        (true, Some(&s)) => Some(Strided::new(s)?.dense(d)?),
        _ => None,
    };
    let q = dense(0)?;
    let mut result = allocate(d, out.dtype, out.size)?;
    kernels::step_attention(
        d,
        ty,
        &mut result,
        q.at(),
        &held,
        [heads, kv_heads, width],
        f32::from_bits(*scale),
        sinks.as_ref().map(Dense::at),
        crate::row_exact(),
    )
    .map_err(error)?;
    drop(held);
    let mut data = vec![published(result)];
    if *writes {
        data.append(&mut caches);
    }
    Ok(data)
}

/// The elements of an array in a buffer of their own, in row-major order.
pub(crate) fn copied((meta, data): Operand<'_>) -> Result<Data> {
    let d = runtime()?;
    let mut result = allocate(d, meta.dtype, meta.size)?;
    Strided::new((meta, data))?.copy_to(d, &mut result, None)?;
    Ok(published(result))
}

/// `(x, w, scales[, biases])` multiplied, `x · wᵀ`, with the `[lhs, rhs]` that each row takes.
fn packed(
    d: &'static Device,
    result: &mut Buffer,
    quant: crate::Quant,
    inputs: &[Operand<'_>],
    indices: Option<[Operand<'_>; 2]>,
    out: &Output,
    row_exact: bool,
) -> Result<()> {
    let format = crate::quantized::cuda_format(quant)
        .ok_or_else(|| Error::Backend("CUDA: no kernel for this format".into()))?;
    fn pack<'a>(d: &'static Device, x: Operand<'a>) -> Result<Dense<'a>> {
        Strided::new(x)?.dense(d)
    }
    let (x, w) = (&inputs[0].0, &inputs[1].0.shape);
    let (k, n) = (x.shape[x.shape.len() - 1], w[w.len() - 2]);
    let operands = inputs.iter().map(|&x| pack(d, x));
    let operands = operands.collect::<Result<SmallVec<[_; 4]>>>()?;
    let indices = match indices {
        Some([lhs, rhs]) => {
            // Experts of one token read its row: the index need not be copied for each.
            let mut lhs = Strided::new(lhs)?;
            let mut repeat = 1;
            while let (Some(&n), Some(&step)) = (lhs.shape.last(), lhs.strides.last())
                && (n == 1 || step == 0)
            {
                repeat *= n;
                lhs.shape.pop();
                lhs.strides.pop();
            }
            Some((lhs.dense(d)?, pack(d, rhs)?, repeat))
        }
        None => None,
    };
    let product = kernels::Packed {
        x: operands[0].at(),
        codes: operands[1].at(),
        scales: operands[2].at(),
        biases: operands.get(3).map(Dense::at),
        format,
        gather: indices.as_ref().map(|(lhs, rhs, repeat)| kernels::Gather {
            lhs: lhs.at(),
            repeat: *repeat,
            rhs: rhs.at(),
            inputs: x.size / k,
            matrices: w[..w.len() - 2].iter().product(),
        }),
    };
    let dims = [out.size / n, n, k];
    let tf32 = crate::tf32() && !row_exact && !crate::row_exact();
    kernels::packed(d, result, &product, float(out.dtype)?, dims, tf32).map_err(error)
}

/// Whether a kernel takes `op` with these operands.
fn takes(op: &FastOp, inputs: &[Operand<'_>]) -> bool {
    let metas: SmallVec<[&Output; 8]> = inputs.iter().map(|(m, _)| *m).collect();
    op.on_cuda(&metas)
}

/// [`FastOp::GatedDelta`] of `(q, k, v, g, beta, state)`.
fn gated_delta(
    d: &'static Device,
    steps: bool,
    inputs: &[Operand<'_>],
    outputs: &[Output],
) -> Result<Vec<Data>> {
    let (q, v) = (inputs[0].0, inputs[2].0);
    let of = layers::GatedDelta {
        dtype: float(q.dtype)?,
        small: [
            float(inputs[3].0.dtype)?,
            float(inputs[4].0.dtype)?,
            float(inputs[5].0.dtype)?,
        ],
        width: q.shape[3],
        wide_gate: inputs[3].0.shape.len() == 4,
        steps,
    };
    let dims = layers::DeltaDims {
        batch: q.shape[0],
        length: q.shape[1],
        heads: [q.shape[2], v.shape[2]],
        values: v.shape[3],
    };
    let [mut y, mut next] = [
        allocate(d, outputs[0].dtype, outputs[0].size)?,
        allocate(d, outputs[1].dtype, outputs[1].size)?,
    ];
    let dense = inputs.iter().map(|&x| Strided::new(x)?.dense(d));
    let dense = dense.collect::<Result<Vec<_>>>()?;
    let operands = std::array::from_fn(|i| dense[i].at());
    layers::gated_delta(d, of, [&mut y, &mut next], operands, dims).map_err(error)?;
    Ok(vec![published(y), published(next)])
}

/// The kernels of fused operations. False if none takes `op`.
fn fast(
    d: &'static Device,
    op: &FastOp,
    result: &mut Buffer,
    inputs: &[Operand<'_>],
    out: &Output,
) -> Result<bool> {
    let metas: SmallVec<[&Output; 8]> = inputs.iter().map(|(m, _)| *m).collect();
    if !op.on_cuda(&metas) {
        return Ok(false);
    }
    match op {
        FastOp::Rope {
            dims,
            base,
            scale,
            traditional,
            ..
        } => {
            let length = out.shape[out.shape.len() - 2];
            let x = Strided::new(inputs[0])?;
            let (x, strides) = match head_strides(inputs[0].0) {
                Some(strides) => (Dense::Shared(x.buffer, x.offset), strides),
                None => (x.dense(d)?, [*dims, length * dims]),
            };
            let position = Strided::new(inputs[1])?.dense(d)?;
            let freqs = match inputs.get(2) {
                Some(&f) => Some(Strided::new(f)?.dense(d)?),
                None => None,
            };
            kernels::rotate_pairs(
                d,
                float(out.dtype)?,
                result,
                x.at(),
                strides,
                (position.at(), metas[1].size),
                [out.size / dims, length, *dims],
                [f32::from_bits(*base), f32::from_bits(*scale)],
                freqs.as_ref().map(Dense::at),
                *traditional,
            )
        }
        FastOp::NormRope { cache, .. } => {
            if *cache {
                Strided::new(inputs[0])?.copy_to(d, result, None)?;
            }
            norm_rope(op, out, result, &inputs[usize::from(*cache)..])?;
            Ok(())
        }
        FastOp::Attention {
            scale,
            causal,
            window,
            sinks,
            ..
        } => {
            let pack = |i: usize| Strided::new(inputs[i])?.dense_on(d, 16);
            let whole = |i: usize| Ok(Dense::Shared(inputs[i].1.buffer.cuda()?, 0));
            let q = pack(0)?;
            let (k, v, pitch) = match (cache_pitch(inputs[1]), cache_pitch(inputs[2])) {
                (Some(p), Some(other)) if p == other => (whole(1)?, whole(2)?, p),
                _ => (pack(1)?, pack(2)?, metas[1].shape[2]),
            };
            let sinks = match sinks {
                true => Some(Strided::new(inputs[3])?.dense(d)?),
                false => None,
            };
            let &[b, hq, lq, width] = out.shape.as_slice() else {
                return Ok(false);
            };
            let [hkv, lk] = [metas[1].shape[1], metas[1].shape[2]];
            let op = kernels::Attention {
                pitch,
                causal: *causal,
                window: (*window > 0).then_some(*window as usize),
                sinks: sinks.as_ref().map(Dense::at),
                scale: f32::from_bits(*scale),
                tf32: crate::tf32() && !crate::row_exact(),
                row_exact: crate::row_exact(),
                ..kernels::Attention::new([q.at(), k.at(), v.at()], [b, hq, hkv, lq, lk, width])
            };
            kernels::attention(d, float(out.dtype)?, result, &op)
        }
        FastOp::GatherQmm { quant, .. } => {
            let weights = 3 + usize::from(quant.mode == QuantMode::Affine);
            let indices = [inputs[weights], inputs[weights + 1]];
            packed(
                d,
                result,
                *quant,
                &inputs[..weights],
                Some(indices),
                out,
                false,
            )?;
            Ok(())
        }
        FastOp::Softmax { .. } => {
            let x = Strided::new(inputs[0])?.dense(d)?;
            let width = out.shape[out.shape.len() - 1];
            kernels::softmax(
                d,
                float(out.dtype)?,
                result,
                x.at(),
                [out.size / width, width],
            )
        }
        FastOp::WeightedSum => {
            let [x, w] = [inputs[0], inputs[1]].map(|x| Strided::new(x)?.dense(d));
            let shape = &metas[0].shape;
            let (k, width) = (shape[shape.len() - 2], shape[shape.len() - 1]);
            let dims = [metas[1].size / k, 1, width, k];
            launch::small_products(d, float(out.dtype)?, result, w?.at(), x?.at(), dims)
        }
        FastOp::RmsNorm { eps } => {
            let x = Strided::new(inputs[0])?.dense_on(d, 16)?;
            let w = Strided::new(inputs[1])?.dense_on(d, 16)?;
            let len = out.shape[out.shape.len() - 1];
            kernels::rms_norm(
                d,
                float(out.dtype)?,
                result,
                x.at(),
                w.at(),
                metas[1].shape.is_empty(),
                (out.size / len, len),
                f32::from_bits(*eps),
                None,
            )
        }
        FastOp::LayerNorm { eps } => {
            let dense = |i: usize| Strided::new(inputs[i])?.dense(d);
            let (x, w, b) = (dense(0)?, dense(1)?, dense(2)?);
            let one = |i: usize| metas[i].size == 1;
            let len = out.shape[out.shape.len() - 1];
            layers::layer_norm(
                d,
                float(out.dtype)?,
                result,
                x.at(),
                [(w.at(), one(1)), (b.at(), one(2))],
                [out.size / len, len],
                f32::from_bits(*eps),
            )
        }
        _ => return Ok(false),
    }
    .map_err(error)?;
    Ok(true)
}

/// The outputs of `op`.
pub(crate) fn compute(
    op: &Primitive,
    inputs: &[Operand<'_>],
    outputs: &[Output],
) -> Result<Vec<Data>> {
    let d = runtime()?;
    let out = &outputs[0];
    if outputs.iter().all(|o| o.size == 0) {
        let empty = |o: &Output| Ok(published(allocate(d, o.dtype, 0)?));
        return outputs.iter().map(empty).collect();
    }
    match op {
        Primitive::Compiled(graph) => return fused(d, graph, inputs, outputs),
        Primitive::Quantize { quant } => {
            return compose(inputs, outputs, |xs| composed::quantize(xs, *quant));
        }
        Primitive::Dequantize { quant, dtype } if quant.mode == QuantMode::Nvfp4 => {
            return compose(inputs, outputs, |xs| {
                Ok(vec![composed::dequantize_nvfp4(xs, *quant, *dtype)?])
            });
        }
        Primitive::QuantizedMatmul {
            quant, transpose, ..
        } => {
            let matrix = inputs[1].0.shape.len() == 2;
            if !*transpose || !matrix || crate::quantized::cuda_format(*quant).is_none() {
                return compose(inputs, outputs, |xs| {
                    Ok(vec![composed::quantized_matmul(xs, *quant, *transpose)?])
                });
            }
        }
        Primitive::Fast(FastOp::MoeRoute { k, normalize })
            if matches!(out.dtype, DType::U32) && float(outputs[1].dtype).is_ok() =>
        {
            let x = Strided::new(inputs[0])?.dense(d)?;
            let n = inputs[0].0.shape.last().copied().unwrap_or(1);
            let [mut indices, mut values] = [
                allocate(d, DType::U32, out.size)?,
                allocate(d, outputs[1].dtype, out.size)?,
            ];
            let dims = [out.size / k, n, *k];
            let ty = float(outputs[1].dtype)?;
            launch::top_values(d, ty, [&mut indices, &mut values], x.at(), dims, *normalize)
                .map_err(error)?;
            return Ok(vec![published(indices), published(values)]);
        }
        Primitive::Fast(op @ FastOp::GatedDelta { steps }) if takes(op, inputs) => {
            return gated_delta(d, *steps, inputs, outputs);
        }
        Primitive::Fast(op @ FastOp::CausalConv { silu }) if takes(op, inputs) => {
            let [mut y, mut next] = [
                allocate(d, out.dtype, out.size)?,
                allocate(d, out.dtype, outputs[1].size)?,
            ];
            let dense = |i: usize| Strided::new(inputs[i])?.dense(d);
            let (x, w, state) = (dense(0)?, dense(1)?, dense(2)?);
            let taps = inputs[1].0.shape[1];
            let &[b, l, c] = out.shape.as_slice() else {
                return Err(Error::Backend("a convolution has three axes".into()));
            };
            let (ty, targets) = (float(out.dtype)?, [&mut y, &mut next]);
            let operands = [x.at(), w.at(), state.at()];
            layers::causal_conv(d, ty, *silu, targets, operands, [b, l, c, taps]).map_err(error)?;
            return Ok(vec![published(y), published(next)]);
        }
        Primitive::Fast(FastOp::AddRmsNorm { eps }) if float(out.dtype).is_ok() => {
            let dense = |i: usize| Strided::new(inputs[i])?.dense(d);
            let (x, r, w) = (dense(0)?, dense(1)?, dense(2)?);
            let [mut sums, mut result] = [
                allocate(d, out.dtype, out.size)?,
                allocate(d, out.dtype, out.size)?,
            ];
            let len = out.shape.last().copied().unwrap_or(1);
            kernels::rms_norm(
                d,
                float(out.dtype)?,
                &mut result,
                x.at(),
                w.at(),
                inputs[2].0.shape.is_empty(),
                (out.size / len, len),
                f32::from_bits(*eps),
                Some((r.at(), &mut sums)),
            )
            .map_err(error)?;
            return Ok(vec![published(sums), published(result)]);
        }
        Primitive::ToFp8 => {
            return compose(inputs, outputs, |xs| Ok(vec![composed::to_fp8(&xs[0])?]));
        }
        Primitive::FromFp8(dtype) => {
            return compose(inputs, outputs, |xs| {
                Ok(vec![composed::from_fp8(&xs[0], *dtype)?])
            });
        }
        Primitive::SortedOffsets { groups } => {
            return compose(inputs, outputs, |xs| {
                Ok(vec![composed::sorted_offsets(&xs[0], *groups)?])
            });
        }
        _ => {}
    }
    let mut result = allocate(d, out.dtype, out.size)?;
    if let Primitive::Fast(op) = op
        && !fast(d, op, &mut result, inputs, out)?
    {
        drop(result);
        return compose(inputs, outputs, |xs| op.fallback(xs));
    }
    write(d, op, &mut result, inputs, out)?;
    #[cfg(test)]
    if tests::FAIL_COMPLETION.replace(false) {
        return Err(Error::Backend("injected CUDA completion failure".into()));
    }
    Ok(vec![published(result)])
}

/// Submits the kernels that write the one nonempty output of `op`.
fn write(
    d: &'static Device,
    op: &Primitive,
    result: &mut Buffer,
    inputs: &[Operand<'_>],
    out: &Output,
) -> Result<()> {
    let input = |i: usize| Strided::new(inputs[i]);
    if let Some(step) = step(op)? {
        let inputs = (0..inputs.len()).map(input).collect::<Result<Vec<_>>>()?;
        let operands = inputs
            .iter()
            .map(Strided::operand)
            .collect::<Result<SmallVec<[_; 3]>>>()?;
        let steps = || vec![(step, (0..inputs.len()).map(Arg::Input).collect())];
        let target = (result, element(out.dtype)?, None);
        return launch::map(d, ("step", step), steps, &out.shape, target, &operands).map_err(error);
    }
    match op {
        // Written by `fast`.
        Primitive::Fast(_) => Ok(()),
        // The same elements in the same order.
        Primitive::Copy | Primitive::Reshape(_) | Primitive::View(_) => {
            input(0)?.copy_to(d, result, None)
        }
        Primitive::SliceUpdate { .. } => {
            input(0)?.copy_to(d, result, None)?;
            update(op, out, result, inputs[1])
        }
        Primitive::Concatenate { axis } => concatenate(d, result, inputs, out, *axis),
        Primitive::Reduce { op, axes } => {
            let x = input(0)?;
            if x.size() == 0 {
                let identity = matches!(op, ReduceOp::Prod | ReduceOp::And);
                return fill(
                    d,
                    out.dtype,
                    result,
                    out.size,
                    f64::from(u8::from(identity)),
                );
            }
            let how = match op {
                // Bools add as `or` and multiply as `and`.
                ReduceOp::Sum if x.dtype != DType::Bool => Combine::Sum,
                ReduceOp::Prod if x.dtype != DType::Bool => Combine::Prod,
                ReduceOp::Sum | ReduceOp::Max | ReduceOp::Or => Combine::Max,
                ReduceOp::Prod | ReduceOp::Min | ReduceOp::And => Combine::Min,
            };
            let (ty, rows) = (element(x.dtype)?, [out.size, x.size() / out.size]);
            let order = moved_last(x.shape.len(), axes);
            let x = x.permuted(&order).dense(d)?;
            launch::reduce(d, how, ty, result, x.at(), rows).map_err(error)
        }
        Primitive::ArgReduce { op, axis } => {
            let x = input(0)?;
            let (ty, rows) = (element(x.dtype)?, [out.size, x.shape[*axis]]);
            let order = moved_last(x.shape.len(), &[*axis]);
            let x = x.permuted(&order).dense(d)?;
            launch::arg_reduce(d, ty, *op == ArgReduceOp::Min, result, x.at(), rows).map_err(error)
        }
        Primitive::Scan {
            op,
            axis,
            reverse,
            inclusive,
        } => {
            let bool = inputs[0].0.dtype == DType::Bool;
            let how = match op {
                ScanOp::Sum if !bool => Combine::Sum,
                ScanOp::Prod if !bool => Combine::Prod,
                ScanOp::Sum | ScanOp::Max => Combine::Max,
                ScanOp::Prod | ScanOp::Min => Combine::Min,
                ScanOp::LogAddExp => Combine::LogAddExp,
            };
            scan(d, result, inputs[0], how, *axis, *reverse, *inclusive)
        }
        Primitive::Sort { axis } => sort(d, result, inputs[0], *axis, false),
        Primitive::ArgSort { axis } => sort(d, result, inputs[0], *axis, true),
        Primitive::GatherAxis { axis } => gather(d, result, input(0)?, input(1)?, *axis),
        Primitive::ScatterAxis { axis, reduce } => {
            input(0)?.copy_to(d, result, None)?;
            let updates = [inputs[1], inputs[2]];
            if updates[0].0.size == 0 {
                return Ok(());
            }
            scatter(d, result, out, updates, *axis, *reduce)
        }
        Primitive::Matmul => matmul(d, result, &out.shape, [input(0)?, input(1)?]),
        Primitive::AddMM { .. } => {
            let (alpha, beta) = op.addmm_factors();
            let mut product = allocate(d, out.dtype, out.size)?;
            matmul(d, &mut product, &out.shape, [input(0)?, input(1)?])?;
            let ty = float(out.dtype)?;
            let (product, c) = (Strided::whole(&product, out.dtype, &out.shape), input(2)?);
            launch::map(
                d,
                ("axpby", alpha.to_bits(), beta.to_bits(), ty),
                || nuvec_gpu::cuda::axpby(ty, alpha, beta),
                &out.shape,
                (result, ty.into(), None),
                &[product.operand()?, c.operand()?],
            )
            .map_err(error)
        }
        Primitive::QuantizedMatmul {
            row_exact, quant, ..
        } => packed(d, result, *quant, inputs, None, out, *row_exact),
        Primitive::Dequantize { quant, dtype } => {
            let packing = match quant.mode {
                QuantMode::Affine => Packing::Affine(quant.bits as u32),
                QuantMode::Mxfp4 => Packing::Mxfp4,
                QuantMode::Mxfp8 => Packing::Mxfp8,
                QuantMode::Nvfp4 => return Err(unsupported(op)),
            };
            let (codes, scales) = (input(0)?.dense(d)?, input(1)?.dense(d)?);
            let biases = match inputs.len() {
                3 => Some(input(2)?.dense(d)?),
                _ => None,
            };
            let format = (float(*dtype)?, packing, quant.group_size as usize);
            let biases = biases.as_ref().map(Dense::at);
            launch::unpack(d, format, result, codes.at(), scales.at(), biases, out.size)
                .map_err(error)
        }
        Primitive::RandomBits { shape, width } => {
            let bytes = shape.iter().product::<usize>() * usize::from(*width);
            let keys = input(0)?;
            let count = keys.size() / 2;
            launch::random_bits(d, result, keys.dense(d)?.at(), [count, bytes]).map_err(error)
        }
        Primitive::Arange {
            start, step, dtype, ..
        } => {
            let line = [f64::from_bits(*start), f64::from_bits(*step)];
            launch::arange(d, element(*dtype)?, result, [out.size, out.size], line).map_err(error)
        }
        _ => Err(unsupported(op)),
    }
}

fn unsupported(op: &Primitive) -> Error {
    Error::Backend(format!("unsupported CUDA {}", op.name()))
}

#[cfg(test)]
pub(crate) mod tests {
    use crate::{Array, Device, with_stream};
    use std::cell::Cell;

    thread_local! {
        pub(crate) static CPU_CALLS: Cell<usize> = const { Cell::new(0) };
        pub(crate) static READS: Cell<usize> = const { Cell::new(0) };
        pub(super) static FAIL_COMPLETION: Cell<bool> = const { Cell::new(false) };
    }

    /// Whether this process runs only `test`; if not, runs it in one that does. All tests share
    /// one runtime, so its counters are a test's own only there.
    fn alone(test: &str) -> bool {
        const ALONE: &str = "NUVEC_TEST_ALONE";
        if std::env::var_os(ALONE).is_some() {
            return true;
        }
        let run = std::process::Command::new(std::env::current_exe().unwrap())
            .args([&format!("cuda::tests::{test}"), "--exact", "--nocapture"])
            .env(ALONE, "1")
            .output()
            .unwrap();
        let (out, err) = (&run.stdout, &run.stderr);
        let said = String::from_utf8_lossy(&[&out[..], err].concat()).into_owned();
        assert!(run.status.success() && said.contains("1 passed"), "{said}");
        eprintln!("{said}");
        false
    }

    /// Operations only submit: the host waits once per evaluation, and only when it reads.
    #[test]
    fn evaluation_waits_once() {
        if !alone("evaluation_waits_once") {
            return;
        }
        let device = match Device::cuda(0) {
            Ok(d) => d,
            Err(_) if std::env::var("NUVEC_REQUIRE_GPU").as_deref() != Ok("1") => return,
            Err(e) => panic!("{e}"),
        };
        with_stream(device, || {
            let runtime = super::runtime().unwrap();
            let chain = || {
                let one = Array::from_slice(&[1_f32; 256], [16, 16]);
                let mut x = Array::from_slice(&[0_f32; 256], [16, 16]);
                x.eval().unwrap();
                one.eval().unwrap();
                for _ in 0..500 {
                    // Freed intermediates are reused while their old uses are still queued. The
                    // view between two sums keeps them apart.
                    x = (&x + &one).t();
                }
                x
            };
            let x = chain();
            let (waits, launches) = (runtime.waits(), runtime.kernel_launches());
            x.eval().unwrap();
            assert_eq!(runtime.kernel_launches() - launches, 500);
            assert_eq!(runtime.waits() - waits, 1);
            assert_eq!(x.to_vec::<f32>().unwrap(), [500.; 256]);
            assert_eq!(
                runtime.waits() - waits,
                1,
                "a completed result is read at once"
            );

            let y = chain();
            let waits = runtime.waits();
            crate::async_eval(&y).unwrap();
            assert_eq!(runtime.waits(), waits, "async_eval returns without waiting");
            assert_eq!(y.to_vec::<f32>().unwrap(), [500.; 256]);
            assert_eq!(runtime.waits() - waits, 1);

            // A read goes past the evaluations after the one it needs.
            let first = chain();
            crate::async_eval(&first).unwrap();
            let mut later = crate::ops::ones([4096, 4096], crate::DType::F32);
            for _ in 0..60 {
                later = later.matmul(&later) * 1e-4;
            }
            crate::async_eval(&later).unwrap();
            let start = std::time::Instant::now();
            assert_eq!(first.to_vec::<f32>().unwrap(), [500.; 256]);
            let read = start.elapsed();
            runtime.settle().unwrap();
            let all = start.elapsed();
            assert!(read * 2 < all, "a read of {read:?} waited for all: {all:?}");
        });
    }

    #[test]
    fn projection_and_failed_completion() {
        if !alone("projection_and_failed_completion") {
            return;
        }
        let device = match Device::cuda(0) {
            Ok(d) => d,
            Err(_) if std::env::var("NUVEC_REQUIRE_GPU").as_deref() != Ok("1") => return,
            Err(e) => panic!("{e}"),
        };
        with_stream(device, || {
            let runtime = super::runtime().unwrap();
            let x = Array::from_slice(&[1_f32; 6], [3, 2]);
            let w = Array::from_slice(&[2_f32; 4], [2, 2]);
            let bias = Array::from([1_f32; 2]);
            let projection = || (x.matmul(&w) + &bias).sum(1);
            let initial = runtime.memory().active;
            for _ in 0..8 {
                let launches = runtime.kernel_launches();
                FAIL_COMPLETION.set(true);
                let failed = projection();
                assert!(failed.eval().unwrap_err().to_string().contains("injected"));
                assert!(!FAIL_COMPLETION.get());
                assert!(runtime.kernel_launches() > launches);
                assert!(failed.to_vec::<f32>().is_err());
                drop(failed);
                assert_eq!(runtime.memory().active, initial);
            }
            READS.set(0);
            CPU_CALLS.set(0);
            let output = projection();
            output.eval().unwrap();
            assert_eq!(CPU_CALLS.get(), 0);
            assert_eq!(READS.get(), 0);
            assert_eq!(output.to_vec::<f32>().unwrap(), [10.; 3]);
            assert_eq!(READS.get(), 0);
            drop(output);
            assert_eq!(runtime.memory().active, initial);
            use sha2::{Digest, Sha256};
            let digest = Sha256::digest(runtime.uuid().unwrap());
            use std::fmt::Write;
            let mut hex = String::with_capacity(64);
            for byte in digest {
                write!(hex, "{byte:02x}").unwrap();
            }
            eprintln!("nuvec gpu {hex}");
            eprintln!("nuvec completion faults=8 recovery=ok");
        });
    }
}
