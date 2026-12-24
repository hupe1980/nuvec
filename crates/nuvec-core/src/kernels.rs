//! CPU dispatch: picks the storage type for a dtype and runs a `nuvec-cpu` kernel.
//!
//! Operands have any layout; results are new row-contiguous buffers. The ops layer has
//! already validated shapes, dtypes and (op, dtype) support, so the per-type rules below
//! only see supported combinations.

mod activations;

use bytemuck::Pod;
use nuvec_cpu::{Gemm, MatView, View, map1, map1_fma, map2, map3};

use crate::array::{Data, Output};
use crate::buffer::Buffer;
use crate::cast::{B8, Canon, Scalar, convert, with_type};
use crate::primitive::{ArgReduceOp, BinaryOp, ReduceOp, ScanOp, ScatterReduce, UnaryOp};
use crate::shape::{self, Shape, Strides};
use crate::view::{self, DimSlice};
use crate::{Category, Complex64, DType, Result, bf16, f16};

/// An evaluated operand: its metadata and data.
pub(crate) type Operand<'a> = (&'a Output, &'a Data);

pub(crate) fn view<'a, T: Pod>((meta, data): Operand<'a>) -> View<'a, T> {
    View {
        data: data.buffer.typed::<T>(),
        offset: data.offset,
        strides: &meta.strides,
    }
}

fn output<T: Pod>(size: usize) -> Result<Buffer> {
    Buffer::try_alloc(size * size_of::<T>())
}

/// `start + i·step` for `i` in `0..len`, computed in float64 and rounded once to `dtype`.
pub(crate) fn arange(start: f64, step: f64, len: usize, dtype: DType) -> Result<Buffer> {
    let mut buffer = Buffer::try_alloc(len * dtype.size())?;
    with_type!(dtype, T => {
        for (i, x) in buffer.typed_mut::<T>().iter_mut().enumerate() {
            // `i * step` would be NaN for i = 0 and an infinite step.
            let v = if i == 0 { start } else { start + i as f64 * step };
            *x = T::from_canon(Canon::Float(v));
        }
    });
    Ok(buffer)
}

/// The operand's elements, gathered into a row-contiguous buffer.
pub(crate) fn contiguous(meta: &Output, data: &Data) -> Result<Buffer> {
    fn copy<T: Pod>(a: Operand<'_>) -> Result<Buffer> {
        let mut out = output::<T>(a.0.size)?;
        map1(&a.0.shape, view::<T>(a), out.typed_mut::<T>(), |x| x);
        Ok(out)
    }
    match meta.dtype.size() {
        1 => copy::<u8>((meta, data)),
        2 => copy::<u16>((meta, data)),
        4 => copy::<u32>((meta, data)),
        _ => copy::<u64>((meta, data)),
    }
}

/// A row-contiguous copy of `base` with the region `slices` replaced by `update`.
pub(crate) fn slice_update(
    base: Operand<'_>,
    update: Operand<'_>,
    slices: &[DimSlice],
) -> Result<Buffer> {
    let mut out = contiguous(base.0, base.1)?;
    slice_update_into(&mut out, &base.0.shape, update, slices);
    Ok(out)
}

/// Writes `update` into the region `slices` of `out`, a row-major array of `shape` (the
/// in-place half of [`slice_update`], also run on a donated base).
pub(crate) fn slice_update_into(
    out: &mut Buffer,
    shape: &[usize],
    update: Operand<'_>,
    slices: &[DimSlice],
) {
    fn run<T: Pod>(out: &mut Buffer, base: &[usize], update: Operand<'_>, slices: &[DimSlice]) {
        let (strides, offset) = view::slice_geometry(&shape::row_contiguous_strides(base), slices);
        let shape = &update.0.shape;
        let dst = out.typed_mut::<T>();
        // The update read in place through its own strides (no temporary copy), in row-major
        // order with an odometer over both layouts.
        let src = update.1.buffer.typed::<T>();
        let src_strides = &update.0.strides;
        let mut index = vec![0usize; shape.len()];
        let (mut at, mut from) = (offset, update.1.offset);
        for _ in 0..update.0.size {
            dst[at as usize] = src[from as usize];
            for d in (0..shape.len()).rev() {
                index[d] += 1;
                at += strides[d];
                from += src_strides[d];
                if index[d] < shape[d] {
                    break;
                }
                at -= strides[d] * shape[d] as isize;
                from -= src_strides[d] * shape[d] as isize;
                index[d] = 0;
            }
        }
    }
    match update.0.dtype.size() {
        1 => run::<u8>(out, shape, update, slices),
        2 => run::<u16>(out, shape, update, slices),
        4 => run::<u32>(out, shape, update, slices),
        _ => run::<u64>(out, shape, update, slices),
    }
}

/// Calls `f(i, at)` for every element of `shape` in row-major order: `i` counts elements,
/// `at` is `offset` plus the element's position in a layout with `strides`.
fn walk(shape: &[usize], strides: &[isize], offset: isize, mut f: impl FnMut(usize, isize)) {
    let total: usize = shape.iter().product();
    let mut index = vec![0usize; shape.len()];
    let mut at = offset;
    for i in 0..total {
        f(i, at);
        for d in (0..shape.len()).rev() {
            index[d] += 1;
            at += strides[d];
            if index[d] < shape[d] {
                break;
            }
            at -= strides[d] * shape[d] as isize;
            index[d] = 0;
        }
    }
}

/// Integer indices in row-major order, negative ones counted from the end of an axis of
/// length `n` and out-of-range ones clamped (as the GPU kernels).
fn indices(ind: Operand<'_>, n: usize) -> Result<Vec<isize>> {
    let values = contiguous(ind.0, ind.1)?;
    let n = n as i128;
    with_type!(ind.0.dtype, I => Ok(values
        .typed::<I>()
        .iter()
        .map(|&i| match i.to_canon() {
            Canon::Int(v) => (if v < 0 { v + n } else { v }).clamp(0, (n - 1).max(0)) as isize,
            _ => 0,
        })
        .collect()))
}

/// `src`'s elements at `ind` along `axis` (the output has `ind`'s shape). Type-agnostic.
pub(crate) fn gather_axis(src: Operand<'_>, ind: Operand<'_>, axis: usize) -> Result<Buffer> {
    fn run<T: Pod>(
        src: Operand<'_>,
        ind: &[isize],
        shape: &[usize],
        axis: usize,
    ) -> Result<Buffer> {
        let mut out = output::<T>(ind.len())?;
        let (meta, data) = src;
        let mut strides = meta.strides.to_vec();
        let step = std::mem::replace(&mut strides[axis], 0);
        let (values, dst) = (data.buffer.typed::<T>(), out.typed_mut::<T>());
        walk(shape, &strides, data.offset, |i, at| {
            dst[i] = values[(at + ind[i] * step) as usize];
        });
        Ok(out)
    }
    let ind_values = indices(ind, src.0.shape[axis])?;
    let shape = &ind.0.shape;
    match src.0.dtype.size() {
        1 => run::<u8>(src, &ind_values, shape, axis),
        2 => run::<u16>(src, &ind_values, shape, axis),
        4 => run::<u32>(src, &ind_values, shape, axis),
        _ => run::<u64>(src, &ind_values, shape, axis),
    }
}

/// A row-contiguous copy of `dst` with `updates` placed (or combined by `reduce`) at `ind`
/// along `axis`, in row-major order of the updates.
pub(crate) fn scatter_axis(
    dst: Operand<'_>,
    ind: Operand<'_>,
    updates: Operand<'_>,
    axis: usize,
    reduce: ScatterReduce,
) -> Result<Buffer> {
    let ind_values = indices(ind, dst.0.shape[axis])?;
    let mut out = contiguous(dst.0, dst.1)?;
    let values = contiguous(updates.0, updates.1)?;
    let mut strides = shape::row_contiguous_strides(&dst.0.shape).to_vec();
    let step = std::mem::replace(&mut strides[axis], 0);
    let shape = &ind.0.shape;
    with_type!(dst.0.dtype, T => {
        let (src, dst) = (values.typed::<T>(), out.typed_mut::<T>());
        walk(shape, &strides, 0, |i, at| {
            let at = (at + ind_values[i] * step) as usize;
            dst[at] = match reduce {
                ScatterReduce::None => src[i],
                ScatterReduce::Sum => dst[at].add_(src[i]),
                ScatterReduce::Prod => dst[at].mul_(src[i]),
                ScatterReduce::Max => dst[at].max_(src[i]),
                ScatterReduce::Min => dst[at].min_(src[i]),
            };
        });
    });
    Ok(out)
}

/// `inputs` joined along `axis` into a row-contiguous buffer of `shape`.
pub(crate) fn concatenate(inputs: &[Operand<'_>], shape: &[usize], axis: usize) -> Result<Buffer> {
    fn run<T: Pod>(inputs: &[Operand<'_>], shape: &[usize], axis: usize) -> Result<Buffer> {
        let size: usize = shape.iter().product();
        let mut out = output::<T>(size)?;
        let strides = shape::row_contiguous_strides(shape);
        let dst = out.typed_mut::<T>();
        let mut offset = 0isize;
        for &(meta, data) in inputs {
            let values = contiguous(meta, data)?;
            let src = values.typed::<T>();
            walk(&meta.shape, &strides, offset, |i, at| {
                dst[at as usize] = src[i]
            });
            offset += meta.shape[axis] as isize * strides[axis];
        }
        Ok(out)
    }
    match inputs[0].0.dtype.size() {
        1 => run::<u8>(inputs, shape, axis),
        2 => run::<u16>(inputs, shape, axis),
        4 => run::<u32>(inputs, shape, axis),
        _ => run::<u64>(inputs, shape, axis),
    }
}

/// The element offsets of the start of every lane along `axis`, in row-major order of the
/// other axes, for a layout with `strides` (from `offset`).
fn lanes(shape: &[usize], strides: &[isize], axis: usize, offset: isize) -> Vec<isize> {
    let mut outer_shape = shape.to_vec();
    let mut outer_strides = strides.to_vec();
    outer_shape.remove(axis);
    outer_strides.remove(axis);
    let mut starts = Vec::with_capacity(outer_shape.iter().product());
    walk(&outer_shape, &outer_strides, offset, |_, at| {
        starts.push(at)
    });
    starts
}

/// Each lane along `axis` sorted (or, with `arg`, the uint32 indices that sort it):
/// ascending, stable, NaN last (MLX's order).
pub(crate) fn sort(a: Operand<'_>, axis: usize, arg: bool) -> Result<Buffer> {
    let (meta, data) = a;
    let n = meta.shape[axis];
    let out_strides = shape::row_contiguous_strides(&meta.shape);
    let inputs = lanes(&meta.shape, &meta.strides, axis, data.offset);
    let outputs = lanes(&meta.shape, &out_strides, axis, 0);
    let (step, out_step) = (meta.strides[axis], out_strides[axis]);
    with_type!(meta.dtype, T => {
        let values = data.buffer.typed::<T>();
        let less = |x: T, y: T| match (x.is_nan_(), y.is_nan_()) {
            (false, false) => x.lt_(y),
            (xn, yn) => !xn && yn,
        };
        let mut out = if arg { output::<u32>(meta.size)? } else { output::<T>(meta.size)? };
        let mut order: Vec<usize> = Vec::with_capacity(n);
        for (&start, &dst) in inputs.iter().zip(&outputs) {
            let lane: Vec<T> = (0..n).map(|i| values[(start + i as isize * step) as usize]).collect();
            order.clear();
            order.extend(0..n);
            order.sort_by(|&i, &j| {
                if less(lane[i], lane[j]) {
                    std::cmp::Ordering::Less
                } else if less(lane[j], lane[i]) {
                    std::cmp::Ordering::Greater
                } else {
                    std::cmp::Ordering::Equal
                }
            });
            for (k, &i) in order.iter().enumerate() {
                let at = (dst + k as isize * out_step) as usize;
                if arg {
                    out.typed_mut::<u32>()[at] = i as u32;
                } else {
                    out.typed_mut::<T>()[at] = lane[i];
                }
            }
        }
        Ok(out)
    })
}

/// `log(e^a + e^b)`, as MLX's `LogAddExp` (computed in f64, rounded once).
fn log_add_exp<T: Scalar>(a: T, b: T) -> T {
    let f = |x: T| match x.to_canon() {
        Canon::Float(f) => f,
        Canon::Int(i) => i as f64,
        Canon::Complex(z) => f64::from(z.re),
    };
    let (x, y) = (f(a), f(b));
    let r = if x.is_nan() || y.is_nan() {
        f64::NAN
    } else {
        let (hi, lo) = (x.max(y), x.min(y));
        if lo == f64::NEG_INFINITY || hi == f64::INFINITY {
            hi
        } else {
            hi + (lo - hi).exp().ln_1p()
        }
    };
    T::from_canon(Canon::Float(r))
}

/// A cumulative scan of each lane along `axis` (row-contiguous output).
pub(crate) fn scan(
    op: ScanOp,
    a: Operand<'_>,
    axis: usize,
    reverse: bool,
    inclusive: bool,
) -> Result<Buffer> {
    let (meta, data) = a;
    let n = meta.shape[axis];
    let out_strides = shape::row_contiguous_strides(&meta.shape);
    let inputs = lanes(&meta.shape, &meta.strides, axis, data.offset);
    let outputs = lanes(&meta.shape, &out_strides, axis, 0);
    let (step, out_step) = (meta.strides[axis], out_strides[axis]);
    with_type!(meta.dtype, T => {
        let values = data.buffer.typed::<T>();
        let (combine, init): (fn(T, T) -> T, T) = match op {
            ScanOp::Sum => (T::add_, T::from_canon(Canon::Int(0))),
            ScanOp::Prod => (T::mul_, T::from_canon(Canon::Int(1))),
            ScanOp::Max => (T::max_, T::from_canon(Canon::Float(f64::NEG_INFINITY))),
            ScanOp::Min => (T::min_, T::from_canon(Canon::Float(f64::INFINITY))),
            ScanOp::LogAddExp => (log_add_exp::<T>, T::from_canon(Canon::Float(f64::NEG_INFINITY))),
        };
        let mut out = output::<T>(meta.size)?;
        let dst = out.typed_mut::<T>();
        for (&start, &first) in inputs.iter().zip(&outputs) {
            let mut acc = init;
            for k in 0..n {
                let i = if reverse { n - 1 - k } else { k } as isize;
                let x = values[(start + i * step) as usize];
                let at = (first + i * out_step) as usize;
                if inclusive {
                    acc = if k == 0 { x } else { combine(acc, x) };
                    dst[at] = acc;
                } else {
                    dst[at] = acc;
                    acc = if k == 0 { x } else { combine(acc, x) };
                }
            }
        }
        Ok(out)
    })
}

/// `alpha · (a @ b) + beta · c` (`c` has the output's shape), computed in f64 and rounded
/// once.
pub(crate) fn addmm(
    a: Operand<'_>,
    b: Operand<'_>,
    c: Operand<'_>,
    alpha: f32,
    beta: f32,
) -> Result<Buffer> {
    let (meta, n) = (c.0, c.0.size);
    let strides = shape::row_contiguous_strides(&meta.shape);
    let product_meta = Output {
        dtype: meta.dtype,
        shape: meta.shape.clone(),
        ishape: Default::default(),
        flags: shape::flags_for(&meta.shape, &strides),
        strides,
        size: n,
        slot: Default::default(),
        handles: Default::default(),
        inflight: Default::default(),
    };
    let product = Data::new(matmul(a, b)?);
    let (alpha, beta) = (f64::from(alpha), f64::from(beta));
    let real = |x: Canon| match x {
        Canon::Int(i) => i as f64,
        Canon::Float(f) => f,
        Canon::Complex(z) => f64::from(z.re),
    };
    let axpby = move |x: Canon, y: Canon| match (x, y) {
        (Canon::Complex(x), Canon::Complex(y)) => Canon::Complex(Complex64::new(
            (alpha * f64::from(x.re) + beta * f64::from(y.re)) as f32,
            (alpha * f64::from(x.im) + beta * f64::from(y.im)) as f32,
        )),
        (x, y) => Canon::Float(alpha * real(x) + beta * real(y)),
    };
    with_type!(meta.dtype, T => {
        let mut result = output::<T>(n)?;
        map2(
            &meta.shape,
            view::<T>((&product_meta, &product)),
            view::<T>(c),
            result.typed_mut::<T>(),
            |x: T, y: T| T::from_canon(axpby(x.to_canon(), y.to_canon())),
        );
        Ok(result)
    })
}

/// threefry2x32 (20 rounds), as in MLX's `threefry2x32_hash`.
pub(crate) fn threefry2x32(key: (u32, u32), mut count: (u32, u32)) -> (u32, u32) {
    const ROTATIONS: [[u32; 4]; 2] = [[13, 15, 26, 6], [17, 29, 16, 24]];
    let ks = [key.0, key.1, key.0 ^ key.1 ^ 0x1BD1_1BDA];
    count.0 = count.0.wrapping_add(ks[0]);
    count.1 = count.1.wrapping_add(ks[1]);
    for i in 0..5 {
        for r in ROTATIONS[i % 2] {
            count.0 = count.0.wrapping_add(count.1);
            count.1 = count.1.rotate_left(r) ^ count.0;
        }
        count.0 = count.0.wrapping_add(ks[(i + 1) % 3]);
        count.1 = count
            .1
            .wrapping_add(ks[(i + 2) % 3])
            .wrapping_add(i as u32 + 1);
    }
    count
}

/// `bytes_per_key` random bytes per key of `keys` (uint32, shape `[..., 2]`), laid out as
/// MLX's `RandomBits::eval_cpu`: words `i` and `half + odd + i` come from counter
/// `(i, half + odd + i)`; an odd word count takes its last word from counter `(half, 0)`.
pub(crate) fn random_bits(keys: Operand<'_>, bytes_per_key: usize) -> Result<Buffer> {
    let keys = contiguous(keys.0, keys.1)?;
    let keys = keys.typed::<u32>();
    let num_keys = keys.len() / 2;
    let mut out = Buffer::try_alloc(num_keys * bytes_per_key)?;
    let words = bytes_per_key.div_ceil(4);
    let (half, odd) = (words / 2, words % 2);
    let mut block = vec![0u32; words];
    for (key, dst) in keys
        .as_chunks::<2>()
        .0
        .iter()
        .zip(out.bytes_mut().chunks_exact_mut(bytes_per_key.max(1)))
    {
        let key = (key[0], key[1]);
        for i in 0..half {
            let (a, b) = threefry2x32(key, (i as u32, (half + odd + i) as u32));
            block[i] = a;
            block[half + odd + i] = b;
        }
        if odd == 1 {
            block[half] = threefry2x32(key, (half as u32, 0)).0;
        }
        let bytes: Vec<u8> = block.iter().flat_map(|w| w.to_le_bytes()).collect();
        dst.copy_from_slice(&bytes[..bytes_per_key]);
    }
    Ok(out)
}

/// Conversion to `to`.
pub(crate) fn cast(a: Operand<'_>, to: DType) -> Result<Buffer> {
    with_type!(a.0.dtype, S => with_type!(to, D => {
        let mut out = output::<D>(a.0.size)?;
        map1(&a.0.shape, view::<S>(a), out.typed_mut::<D>(), convert::<S, D>);
        Ok(out)
    }))
}

/// `where(c, a, b)`. Type-agnostic: elements are moved by size.
pub(crate) fn select(c: Operand<'_>, a: Operand<'_>, b: Operand<'_>) -> Result<Buffer> {
    fn run<T: Pod>(c: Operand<'_>, a: Operand<'_>, b: Operand<'_>) -> Result<Buffer> {
        let mut out = output::<T>(a.0.size)?;
        map3(
            &a.0.shape,
            view::<B8>(c),
            view::<T>(a),
            view::<T>(b),
            out.typed_mut::<T>(),
            |c, x, y| {
                if c.0 != 0 { x } else { y }
            },
        );
        Ok(out)
    }
    match a.0.dtype.size() {
        1 => run::<u8>(c, a, b),
        2 => run::<u16>(c, a, b),
        4 => run::<u32>(c, a, b),
        _ => run::<u64>(c, a, b),
    }
}

/// An element-wise function of one operand.
///
/// Every arm passes a distinct function item (not a `fn` pointer), so each operation is
/// monomorphised and inlined into the kernel's loop.
pub(crate) fn unary(op: UnaryOp, a: Operand<'_>) -> Result<Buffer> {
    if op == UnaryOp::Sigmoid && matches!(a.0.dtype, DType::F16 | DType::BF16) {
        return activations::sigmoid(a);
    }
    if (op, a.0.dtype) == (UnaryOp::Abs, DType::Complex64) {
        let mut out = output::<f32>(a.0.size)?;
        map1(
            &a.0.shape,
            view::<Complex64>(a),
            out.typed_mut::<f32>(),
            |z| z.re.hypot(z.im),
        );
        return Ok(out);
    }
    if (op, a.0.dtype) == (UnaryOp::Exp, DType::F32) {
        let mut out = output::<f32>(a.0.size)?;
        map1_fma(
            &a.0.shape,
            view::<f32>(a),
            out.typed_mut::<f32>(),
            mlx_cpu_exp,
        );
        return Ok(out);
    }
    with_type!(a.0.dtype, T => {
        let mut out = output::<T>(a.0.size)?;
        let (shape, va, dst) = (&a.0.shape, view::<T>(a), out.typed_mut::<T>());
        macro_rules! go {
            ($f:expr) => { map1(shape, va, dst, $f) };
        }
        match op {
            UnaryOp::Negative => go!(T::neg_),
            UnaryOp::Abs => go!(T::abs_),
            UnaryOp::Exp => go!(|x: T| x.float_(UnaryOp::Exp)),
            UnaryOp::Log => go!(|x: T| x.float_(UnaryOp::Log)),
            UnaryOp::Sqrt => go!(|x: T| x.float_(UnaryOp::Sqrt)),
            UnaryOp::Sin => go!(|x: T| x.float_(UnaryOp::Sin)),
            UnaryOp::Cos => go!(|x: T| x.float_(UnaryOp::Cos)),
            UnaryOp::Tanh => go!(|x: T| x.float_(UnaryOp::Tanh)),
            UnaryOp::Sigmoid => go!(|x: T| x.float_(UnaryOp::Sigmoid)),
            UnaryOp::Conjugate => go!(T::conj_),
            UnaryOp::BitwiseInvert => go!(T::bitnot_),
            op => go!(|x: T| x.float_(op)),
        }
        Ok(out)
    })
}

/// An element-wise function of two operands of equal shape and dtype. Monomorphised per
/// operation, as in [`unary`].
pub(crate) fn binary(op: BinaryOp, a: Operand<'_>, b: Operand<'_>) -> Result<Buffer> {
    if op == BinaryOp::LogAddExp && matches!(a.0.dtype, DType::F16 | DType::BF16) {
        return activations::logaddexp(a, b);
    }
    with_type!(a.0.dtype, T => {
        let (va, vb, shape) = (view::<T>(a), view::<T>(b), &a.0.shape);
        if op.is_comparison() {
            let mut out = output::<B8>(a.0.size)?;
            let dst = out.typed_mut::<B8>();
            macro_rules! cmp {
                ($f:expr) => { map2(shape, va, vb, dst, |x: T, y: T| B8(u8::from($f(x, y)))) };
            }
            match op {
                BinaryOp::Equal => cmp!(|x: T, y| x.eq_(y)),
                BinaryOp::NotEqual => cmp!(|x: T, y| !x.eq_(y)),
                BinaryOp::Less => cmp!(|x: T, y| x.lt_(y)),
                BinaryOp::LessEqual => cmp!(|x: T, y| x.le_(y)),
                BinaryOp::Greater => cmp!(|x, y: T| y.lt_(x)),
                _ => cmp!(|x, y: T| y.le_(x)),
            }
            Ok(out)
        } else {
            let mut out = output::<T>(a.0.size)?;
            let dst = out.typed_mut::<T>();
            macro_rules! go {
                ($f:expr) => { map2(shape, va, vb, dst, $f) };
            }
            match op {
                BinaryOp::Add => go!(T::add_),
                BinaryOp::Subtract => go!(T::sub_),
                BinaryOp::Multiply => go!(T::mul_),
                BinaryOp::Divide => go!(T::div_),
                BinaryOp::Maximum => go!(T::max_),
                BinaryOp::LogAddExp => go!(T::logaddexp_),
                BinaryOp::FloorDivide => go!(T::floordiv_),
                BinaryOp::Power => go!(T::pow_),
                BinaryOp::Remainder => go!(T::rem_),
                BinaryOp::ArcTan2 => go!(T::atan2_),
                op if op.is_bitwise() => go!(|x: T, y: T| x.bits_(op, y)),
                _ => go!(T::min_),
            }
            Ok(out)
        }
    })
}

/// The kept and reduced `(shape, strides)` of an operand, split by `axes`.
fn split(meta: &Output, axes: &[usize]) -> (Shape, Strides, Shape, Strides) {
    let (mut ks, mut kt, mut rs, mut rt) =
        (Shape::new(), Strides::new(), Shape::new(), Strides::new());
    for (d, (&n, &s)) in meta.shape.iter().zip(&meta.strides).enumerate() {
        if axes.contains(&d) {
            rs.push(n);
            rt.push(s);
        } else {
            ks.push(n);
            kt.push(s);
        }
    }
    (ks, kt, rs, rt)
}

/// Folds every block of `a` reduced over `axes` into `out` (one element per kept position).
/// Contiguous blocks go to `block`, others element by element to `f`.
fn fold_with<T: Pod, A: Clone>(
    a: Operand<'_>,
    axes: &[usize],
    out: &mut [A],
    init: A,
    f: impl Fn(A, T, usize) -> A,
    block: impl Fn(A, &[T]) -> A,
) {
    let (ks, kt, rs, rt) = split(a.0, axes);
    nuvec_cpu::reduce(
        (&ks, &kt),
        (&rs, &rt),
        a.1.buffer.typed::<T>(),
        a.1.offset,
        out,
        init,
        f,
        block,
    );
}

/// [`fold_with`] where contiguous blocks are folded with `f` as well.
fn fold<T: Pod, A: Clone>(
    a: Operand<'_>,
    axes: &[usize],
    out: &mut [A],
    init: A,
    f: impl Fn(A, T, usize) -> A,
) {
    let block = |acc, xs: &[T]| xs.iter().enumerate().fold(acc, |acc, (i, &x)| f(acc, x, i));
    fold_with(a, axes, out, init, &f, block);
}

/// Sum of `xs` in f64 over 8 independent lanes, combined in a fixed order: vectorisable,
/// deterministic, and far more accurate than single-precision accumulation.
fn lane_sum<T: Scalar>(xs: &[T]) -> f64 {
    let mut acc = [0.0f64; 8];
    let (chunks, rest) = xs.as_chunks::<8>();
    for chunk in chunks {
        for (a, &x) in acc.iter_mut().zip(chunk) {
            *a += convert::<T, f64>(x);
        }
    }
    for (a, &x) in acc.iter_mut().zip(rest) {
        *a += convert::<T, f64>(x);
    }
    ((acc[0] + acc[4]) + (acc[1] + acc[5])) + ((acc[2] + acc[6]) + (acc[3] + acc[7]))
}

/// The extreme of non-empty `xs` under `pick` (`max_` or `min_`, NaN-propagating) over 8
/// independent lanes: vectorisable, and exact in any order.
fn lane_extreme<T: Num>(xs: &[T], pick: impl Fn(T, T) -> T) -> T {
    let mut acc = [xs[0]; 8];
    let (chunks, rest) = xs.as_chunks::<8>();
    for chunk in chunks {
        for (a, &x) in acc.iter_mut().zip(chunk) {
            *a = pick(*a, x);
        }
    }
    for (a, &x) in acc.iter_mut().zip(rest) {
        *a = pick(*a, x);
    }
    let [a, b, c, d, e, f, g, h] = acc;
    pick(pick(pick(a, e), pick(b, f)), pick(pick(c, g), pick(d, h)))
}

/// A reduction over `axes`. The output keeps the input dtype (the ops layer casts first);
/// half and single precision sums and products accumulate in f64.
pub(crate) fn reduce(op: ReduceOp, a: Operand<'_>, axes: &[usize]) -> Result<Buffer> {
    let size: usize = split(a.0, axes).0.iter().product();
    match op {
        ReduceOp::Sum | ReduceOp::Prod if a.0.dtype.category() == Category::Float => {
            with_type!(a.0.dtype, T => {
                let mut acc = vec![0.0f64; size];
                if op == ReduceOp::Sum {
                    let f = |s: f64, x: T, _| s + convert::<T, f64>(x);
                    fold_with::<T, f64>(a, axes, &mut acc, 0.0, f, |s, xs| s + lane_sum(xs));
                } else {
                    fold::<T, f64>(a, axes, &mut acc, 1.0, |s, x, _| s * convert::<T, f64>(x));
                }
                let mut out = output::<T>(size)?;
                for (o, s) in out.typed_mut::<T>().iter_mut().zip(acc) {
                    *o = convert::<f64, T>(s);
                }
                Ok(out)
            })
        }
        ReduceOp::Sum | ReduceOp::Prod => with_type!(a.0.dtype, T => {
            let mut out = output::<T>(size)?;
            let dst = out.typed_mut::<T>();
            if op == ReduceOp::Sum {
                fold::<T, T>(a, axes, dst, T::from_canon(Canon::Int(0)), |s, x, _| s.add_(x));
            } else {
                fold::<T, T>(a, axes, dst, T::from_canon(Canon::Int(1)), |s, x, _| s.mul_(x));
            }
            Ok(out)
        }),
        ReduceOp::Max | ReduceOp::Min => with_type!(a.0.dtype, T => {
            let mut best: Vec<Option<T>> = vec![None; size];
            let pick = |b: T, x: T| if op == ReduceOp::Max { b.max_(x) } else { b.min_(x) };
            let f = |b: Option<T>, x: T, _| Some(b.map_or(x, |b| pick(b, x)));
            let block = |b: Option<T>, xs: &[T]| match xs {
                [] => b,
                _ => {
                    let e = lane_extreme(xs, pick);
                    Some(b.map_or(e, |b| pick(b, e)))
                }
            };
            fold_with::<T, Option<T>>(a, axes, &mut best, None, f, block);
            let mut out = output::<T>(size)?;
            for (o, b) in out.typed_mut::<T>().iter_mut().zip(best) {
                *o = b.unwrap_or_else(|| T::from_canon(Canon::Int(0)));
            }
            Ok(out)
        }),
        ReduceOp::And | ReduceOp::Or => {
            let mut out = output::<B8>(size)?;
            let dst = out.typed_mut::<B8>();
            if op == ReduceOp::And {
                fold::<B8, B8>(a, axes, dst, B8(1), |s, x, _| B8(s.0 & x.0));
            } else {
                fold::<B8, B8>(a, axes, dst, B8(0), |s, x, _| B8(s.0 | x.0));
            }
            Ok(out)
        }
    }
}

/// Index (uint32) of the maximum or minimum along `axis`. First occurrence wins; the first
/// NaN wins over any number.
pub(crate) fn arg_reduce(op: ArgReduceOp, a: Operand<'_>, axis: usize) -> Result<Buffer> {
    fn run<T: Num>(
        a: Operand<'_>,
        axis: usize,
        size: usize,
        better: impl Fn(T, T) -> bool,
    ) -> Result<Buffer> {
        let mut best: Vec<Option<(T, usize)>> = vec![None; size];
        fold::<T, Option<(T, usize)>>(a, &[axis], &mut best, None, |b, x, i| match b {
            Some((v, _)) if v.is_nan_() => b,
            Some((v, _)) if !x.is_nan_() && !better(v, x) => b,
            _ => Some((x, i)),
        });
        let mut out = output::<u32>(size)?;
        for (o, b) in out.typed_mut::<u32>().iter_mut().zip(best) {
            *o = b.map_or(0, |(_, i)| i as u32);
        }
        Ok(out)
    }
    let size = split(a.0, &[axis]).0.iter().product();
    with_type!(a.0.dtype, T => match op {
        ArgReduceOp::Max => run::<T>(a, axis, size, |best, x| best.lt_(x)),
        ArgReduceOp::Min => run::<T>(a, axis, size, |best, x| x.lt_(best)),
    })
}

/// Batched `a · b` for `[B..., M, K]` and `[B..., K, N]` operands with equal batch dims.
pub(crate) fn matmul(a: Operand<'_>, b: Operand<'_>) -> Result<Buffer> {
    match a.0.dtype {
        DType::F32 => matmul_typed::<f32, f32>(a, b),
        DType::F64 => matmul_typed::<f64, f64>(a, b),
        DType::F16 => matmul_typed::<f16, f16>(a, b),
        DType::Complex64 => matmul_typed::<Complex64, [f32; 2]>(a, b),
        _ => {
            // bfloat16 (no GEMM kernel): multiply in float32, round once.
            let (fa, fb) = (cast(a, DType::F32)?, cast(b, DType::F32)?);
            let row = |m: &Output| Output {
                dtype: DType::F32,
                shape: m.shape.clone(),
                ishape: Default::default(),
                strides: shape::row_contiguous_strides(&m.shape),
                flags: m.flags,
                size: m.size,
                slot: Default::default(),
                handles: Default::default(),
                inflight: Default::default(),
            };
            let (ma, mb) = (row(a.0), row(b.0));
            let (da, db) = (Data::new(fa), Data::new(fb));
            let product = matmul_typed::<f32, f32>((&ma, &da), (&mb, &db))?;
            let mut out = output::<bf16>(product.typed::<f32>().len())?;
            for (o, &x) in out
                .typed_mut::<bf16>()
                .iter_mut()
                .zip(product.typed::<f32>())
            {
                *o = bf16::from_f32(x);
            }
            Ok(out)
        }
    }
}

// ── Affine quantization (MLX's CPU semantics) ──────────────────────────────

/// The code of value `i` in a little-endian stream of `bits`-bit values.
fn code(bytes: &[u8], i: usize, bits: usize) -> u32 {
    let (byte, shift) = (i * bits / 8, i * bits % 8);
    let mut v = u32::from(bytes[byte]) >> shift;
    if shift + bits > 8 {
        v |= u32::from(bytes[byte + 1]) << (8 - shift);
    }
    v & ((1 << bits) - 1)
}

fn real<T: Scalar>(x: T) -> f64 {
    match x.to_canon() {
        Canon::Float(f) => f,
        Canon::Int(i) => i as f64,
        Canon::Complex(z) => f64::from(z.re),
    }
}

/// `x` rounded once to `T`.
fn round_to<T: Scalar>(x: f64) -> T {
    T::from_canon(Canon::Float(x))
}

/// MLX's affine quantization (`backend/cpu/quantized.cpp`): per group, f32 extremes; a scale
/// that snaps the edge of larger magnitude to a code; codes rounded half to even and clamped.
/// Returns the packed codes, scales and biases.
pub(crate) fn quantize(
    w: Operand<'_>,
    group_size: usize,
    bits: usize,
) -> Result<(Buffer, Buffer, Buffer)> {
    let values = cast(w, DType::F32)?;
    let values = values.typed::<f32>();
    let groups = values.len() / group_size;
    let n_bins = ((1u32 << bits) - 1) as f32;
    let eps = 1e-7f32;
    let mut packed = output::<u32>(values.len() * bits / 32)?;
    let bytes = packed.bytes_mut();
    bytes.fill(0);
    let (mut scales, mut biases) = (Vec::with_capacity(groups), Vec::with_capacity(groups));
    for (g, group) in values.chunks_exact(group_size).enumerate() {
        let (lo, hi) = group
            .iter()
            .fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), &v| {
                (lo.min(v), hi.max(v))
            });
        let (scale, bias) = if bits == 1 {
            ((hi - lo).max(eps), lo)
        } else {
            let wide = lo.abs() > hi.abs();
            let scale = ((hi - lo) / n_bins).max(eps);
            let scale = if wide { scale } else { -scale };
            let edge = if wide { lo } else { hi };
            let q0 = (edge / scale).round_ties_even();
            if q0 == 0.0 {
                (scale, 0.0)
            } else {
                (edge / q0, edge)
            }
        };
        for (j, &v) in group.iter().enumerate() {
            let q = ((v - bias) / scale).round_ties_even().clamp(0.0, n_bins) as u32;
            let bit = (g * group_size + j) * bits;
            let (byte, shift) = (bit / 8, bit % 8);
            let wide = q << shift;
            bytes[byte] |= wide as u8;
            if shift + bits > 8 {
                bytes[byte + 1] |= (wide >> 8) as u8;
            }
        }
        scales.push(f64::from(scale));
        biases.push(f64::from(bias));
    }
    let typed = |xs: Vec<f64>| -> Result<Buffer> {
        with_type!(w.0.dtype, T => {
            let mut out = output::<T>(xs.len())?;
            for (o, x) in out.typed_mut::<T>().iter_mut().zip(xs) {
                *o = round_to::<T>(x);
            }
            Ok(out)
        })
    };
    Ok((packed, typed(scales)?, typed(biases)?))
}

/// Affine weights restored to f32 as MLX's quantized products read them: `scale · code +
/// bias` in f32, without rounding to the scales' dtype.
fn dequantize_f32(
    w: Operand<'_>,
    scales: Operand<'_>,
    biases: Operand<'_>,
    group_size: usize,
    bits: usize,
) -> Result<Buffer> {
    let codes = contiguous(w.0, w.1)?;
    let codes = codes.bytes();
    let (s, b) = (cast(scales, DType::F32)?, cast(biases, DType::F32)?);
    let (s, b) = (s.typed::<f32>(), b.typed::<f32>());
    let mut out = output::<f32>(w.0.size * 32 / bits)?;
    for (i, o) in out.typed_mut::<f32>().iter_mut().enumerate() {
        let g = i / group_size;
        *o = s[g] * code(codes, i, bits) as f32 + b[g];
    }
    Ok(out)
}

/// `code · scale + bias` per value, each operation rounded to the scales' type (as MLX's
/// graph of `multiply` and `add`), row-contiguous.
pub(crate) fn dequantize(
    w: Operand<'_>,
    scales: Operand<'_>,
    biases: Operand<'_>,
    group_size: usize,
    bits: usize,
) -> Result<Buffer> {
    let codes = contiguous(w.0, w.1)?;
    let codes = codes.bytes();
    let (s, b) = (
        contiguous(scales.0, scales.1)?,
        contiguous(biases.0, biases.1)?,
    );
    let n = w.0.size * 32 / bits;
    with_type!(scales.0.dtype, T => {
        let (s, b) = (s.typed::<T>(), b.typed::<T>());
        let mut out = output::<T>(n)?;
        for (i, o) in out.typed_mut::<T>().iter_mut().enumerate() {
            let g = i / group_size;
            let product: T = round_to(f64::from(code(codes, i, bits)) * real(s[g]));
            *o = round_to(real(product) + real(b[g]));
        }
        Ok(out)
    })
}

/// MLX's `to_fp8`: each float (through float32) as an E4M3 byte. Widening float16 makes a
/// NaN positive, as the GPU's conversion does.
pub(crate) fn to_fp8(a: Operand<'_>) -> Result<Buffer> {
    let values = cast(a, DType::F32)?;
    let half = a.0.dtype == DType::F16;
    let mut out = output::<u8>(a.0.size)?;
    for (o, &v) in out.bytes_mut().iter_mut().zip(values.typed::<f32>()) {
        *o = crate::fp8::e4m3_from_f32(if half { crate::fp8::canonical(v) } else { v });
    }
    Ok(out)
}

/// MLX's `gather_mm_offsets` per row of the last axis: for each group `g`, the first
/// index whose value is not below `g` (binary search, as the Metal kernel).
pub(crate) fn sorted_offsets(a: Operand<'_>, groups: usize) -> Result<Buffer> {
    let indices = contiguous(a.0, a.1)?;
    let indices = indices.typed::<u32>();
    let (rows, m) = a.0.shape.split_at(a.0.shape.len() - 1);
    let (rows, m) = (rows.iter().product::<usize>(), m[0]);
    let mut out = output::<i32>(rows * groups)?;
    for (r, offsets) in out
        .typed_mut::<i32>()
        .chunks_exact_mut(groups.max(1))
        .enumerate()
    {
        let row = &indices[r * m..(r + 1) * m];
        for (g, o) in offsets.iter_mut().enumerate() {
            *o = row.partition_point(|&i| (i as usize) < g) as i32;
        }
    }
    Ok(out)
}

/// MLX's `from_fp8`: each E4M3 byte as `dtype`.
pub(crate) fn from_fp8(a: Operand<'_>, dtype: DType) -> Result<Buffer> {
    let codes = contiguous(a.0, a.1)?;
    with_type!(dtype, T => {
        let mut out = output::<T>(a.0.size)?;
        for (o, &c) in out.typed_mut::<T>().iter_mut().zip(codes.bytes()) {
            *o = round_to::<T>(f64::from(crate::fp8::e4m3_to_f32(c)));
        }
        Ok(out)
    })
}

/// MLX's floating-point quantization (`fp_quantize`, Metal): per group, the scale
/// `amax / max_element` (6 for E2M1, 448 for E4M3), rounded up to a power of two (mx modes,
/// E8M0) or encoded as E4M3 (nvfp4); the values are encoded as `w · (1 / scale)` (0 for a
/// zero scale), two E2M1 codes per byte (low nibble first) or one E4M3 code per byte. The
/// operations and their order are the Metal kernel's, with float32 subnormals flushed to
/// zero as the GPU does ([`fp8::ftz`]), so the bytes are MLX's GPU bytes. With an NVFP4
/// global scale `g`, scales are relative to `g / (448 · 6)` (`scale_enc = 448 · 6 / g`).
/// Returns the packed codes and the uint8 scales.
pub(crate) fn fp_quantize(
    w: Operand<'_>,
    group_size: usize,
    bits: usize,
    g: Option<f32>,
) -> Result<(Buffer, Buffer)> {
    use crate::fp8;
    let values = cast(w, DType::F32)?;
    let values = values.typed::<f32>();
    let mx = group_size == 32;
    let max_element = if bits == 4 {
        fp8::E2M1_MAX
    } else {
        fp8::E4M3_MAX
    };
    let mut packed = output::<u32>(values.len() * bits / 32)?;
    let bytes = packed.bytes_mut();
    let mut scales = output::<u8>(values.len() / group_size)?;
    let scale_codes = scales.bytes_mut();
    let scale_enc = g.map(|g| fp8::ftz(fp8::E4M3_MAX * fp8::E2M1_MAX / g));
    for (g, group) in values.chunks_exact(group_size).enumerate() {
        let amax = group.iter().fold(0f32, |m, &v| m.max(fp8::ftz(v).abs()));
        let mut scale = fp8::ftz(amax / max_element);
        if let Some(enc) = scale_enc {
            scale = fp8::ftz(scale * enc);
        }
        let (code, decoded) = if mx && scale_enc.is_none() {
            let rounded = fp8::mx_scale_round_up(scale);
            let code = fp8::e8m0_from_f32(rounded);
            (code, fp8::e8m0_to_f32(code))
        } else {
            let code = fp8::e4m3_from_f32(scale);
            (code, fp8::e4m3_to_f32(code))
        };
        scale_codes[g] = code;
        let decoded = fp8::ftz(decoded);
        let inverse = if decoded == 0.0 {
            0.0
        } else {
            fp8::ftz(scale_enc.unwrap_or(1.0) / decoded)
        };
        for (j, &v) in group.iter().enumerate() {
            let i = g * group_size + j;
            let scaled = fp8::canonical(fp8::ftz(fp8::ftz(v) * inverse));
            if bits == 8 {
                bytes[i] = fp8::e4m3_from_f32(scaled);
            } else {
                let nibble = fp8::e2m1_from_f32(scaled);
                if i.is_multiple_of(2) {
                    bytes[i / 2] = nibble;
                } else {
                    bytes[i / 2] |= nibble << 4;
                }
            }
        }
    }
    Ok((packed, scales))
}

/// MLX's floating-point dequantization (`fp_dequantize`, Metal): each value is
/// `float(scale) · float(code)` in float32 (subnormals flushed, as the GPU), rounded once to
/// `dtype`; an NVFP4 global scale `g` multiplies the scale by `g / (448 · 6)` first.
pub(crate) fn fp_dequantize(
    w: Operand<'_>,
    scales: Operand<'_>,
    group_size: usize,
    bits: usize,
    dtype: DType,
    g: Option<f32>,
) -> Result<Buffer> {
    use crate::fp8;
    let codes = contiguous(w.0, w.1)?;
    let codes = codes.bytes();
    let s = contiguous(scales.0, scales.1)?;
    let s = s.bytes();
    let mx = group_size == 32;
    let n = w.0.size * 32 / bits;
    let inv_scale_enc = g.map(|g| fp8::ftz(g / (fp8::E4M3_MAX * fp8::E2M1_MAX)));
    with_type!(dtype, T => {
        let mut out = output::<T>(n)?;
        for (i, o) in out.typed_mut::<T>().iter_mut().enumerate() {
            let code = s[i / group_size];
            let mut scale = fp8::ftz(if mx { fp8::e8m0_to_f32(code) } else { fp8::e4m3_to_f32(code) });
            if let Some(inv) = inv_scale_enc {
                scale = fp8::ftz(scale * inv);
            }
            let value = if bits == 8 {
                fp8::e4m3_to_f32(codes[i])
            } else {
                fp8::e2m1_to_f32((codes[i / 2] >> (4 * (i % 2))) & 0xF)
            };
            *o = round_to::<T>(f64::from(fp8::canonical(fp8::ftz(scale * value))));
        }
        Ok(out)
    })
}

/// MLX's `fp_quantize_dequantize` (`qqmm`'s activations): per group the scale as
/// [`fp_quantize`] encodes it, the values `(scale / scale_enc) · float(code)` in float32
/// (one rounding to the input's dtype).
pub(crate) fn fp_quantize_dequantize(
    w: Operand<'_>,
    group_size: usize,
    bits: usize,
    g: Option<f32>,
) -> Result<Buffer> {
    use crate::fp8;
    let values = cast(w, DType::F32)?;
    let values = values.typed::<f32>();
    let mx = group_size == 32;
    let max_element = if bits == 4 {
        fp8::E2M1_MAX
    } else {
        fp8::E4M3_MAX
    };
    let scale_enc = g.map_or(1.0, |g| fp8::ftz(fp8::E4M3_MAX * fp8::E2M1_MAX / g));
    let mut real = vec![0f32; values.len()];
    for (gi, group) in values.chunks_exact(group_size).enumerate() {
        let amax = group.iter().fold(0f32, |m, &v| m.max(fp8::ftz(v).abs()));
        let mut scale = fp8::ftz(amax / max_element);
        if g.is_some() {
            scale = fp8::ftz(scale * scale_enc);
        }
        let decoded = fp8::ftz(if mx && g.is_none() {
            fp8::e8m0_to_f32(fp8::e8m0_from_f32(fp8::mx_scale_round_up(scale)))
        } else {
            fp8::e4m3_to_f32(fp8::e4m3_from_f32(scale))
        });
        let enc_b = if decoded == 0.0 {
            0.0
        } else {
            fp8::ftz(scale_enc / decoded)
        };
        let dec = fp8::ftz(decoded / scale_enc);
        for (j, &v) in group.iter().enumerate() {
            let scaled = fp8::canonical(fp8::ftz(fp8::ftz(v) * enc_b));
            let value = if bits == 8 {
                fp8::e4m3_to_f32(fp8::e4m3_from_f32(scaled))
            } else {
                fp8::e2m1_to_f32(fp8::e2m1_from_f32(scaled))
            };
            real[gi * group_size + j] = fp8::canonical(fp8::ftz(dec * value));
        }
    }
    with_type!(w.0.dtype, T => {
        let mut out = output::<T>(real.len())?;
        for (o, &v) in out.typed_mut::<T>().iter_mut().zip(&real) {
            *o = round_to::<T>(f64::from(v));
        }
        Ok(out)
    })
}

/// The one float32 value of a global-scale operand.
pub(crate) fn scalar_f32(g: Operand<'_>) -> Result<f32> {
    Ok(cast(g, DType::F32)?.typed::<f32>()[0])
}

/// Metadata for a matrix operand with explicit strides.
pub(crate) fn strided(dtype: DType, shape: &[usize], strides: &[isize]) -> Output {
    Output {
        dtype,
        shape: shape.into(),
        ishape: Default::default(),
        strides: strides.into(),
        flags: shape::flags_for(shape, strides),
        size: shape.iter().product(),
        slot: Default::default(),
        handles: Default::default(),
        inflight: Default::default(),
    }
}

// A contiguous view may start inside a larger allocation. Limit the kernel to
// exactly the logical elements, including when a slice ends at the storage boundary.
fn row_slice<T: Pod>((meta, data): Operand<'_>) -> Result<&[T]> {
    let bad = || crate::Error::InvalidArgument("quantized_matmul: view outside storage".into());
    let start = usize::try_from(data.offset).map_err(|_| bad())?;
    data.buffer
        .typed::<T>()
        .get(start..)
        .and_then(|v| v.get(..meta.size))
        .ok_or_else(bad)
}

/// The scales or biases of affine weights, from `packed` when the view needed packing.
fn factors<'a>(operand: Operand<'a>, packed: Option<&'a Buffer>) -> Result<nuvec_cpu::Factors<'a>> {
    macro_rules! values {
        ($variant:ident) => {
            nuvec_cpu::Factors::$variant(match packed {
                Some(b) => b.typed(),
                None => row_slice(operand)?,
            })
        };
    }
    Ok(match operand.0.dtype {
        DType::F32 => values!(F32),
        DType::F16 => values!(F16),
        DType::BF16 => values!(BF16),
        d => return Err(crate::Error::InvalidArgument(format!("{d} scales"))),
    })
}

/// `x · dequantize(w)ᵀ` for affine weights. Row-exact products keep each row's bits up to
/// [`nuvec_cpu::EXACT_ROWS`] rows, and those of a batch's items beyond.
fn affine_product(
    operands: &[Operand<'_>],
    group_size: usize,
    bits: usize,
    row_exact: bool,
) -> Result<Buffer> {
    let ((x, _), (w, _)) = (operands[0], operands[1]);
    let dtype = x.dtype;
    let (m, n) = (x.shape[x.shape.len() - 2], w.shape[w.shape.len() - 2]);
    let k = x.shape[x.shape.len() - 1];
    let exact = row_exact && m <= nuvec_cpu::EXACT_ROWS;
    // Shared weights take every row of the batch in one product, unless a row's bits would then
    // depend on the other items.
    let shared = w.shape.len() == 2;
    let items = x.shape[..x.shape.len() - 2].iter().product::<usize>();
    let (products, rows) = match shared && (exact || !row_exact) {
        true => (1, items * m),
        false => (items, m),
    };
    let packed = |i: usize| -> Result<Option<Buffer>> {
        let (meta, data) = operands[i];
        (!meta.flags.row_contiguous)
            .then(|| contiguous(meta, data))
            .transpose()
    };
    let (codes, scales, biases) = (packed(1)?, packed(2)?, packed(3)?);
    let codes: &[u8] = bytemuck::cast_slice(match &codes {
        Some(b) => b.typed::<u32>(),
        None => row_slice(operands[1])?,
    });
    let scales = factors(operands[2], scales.as_ref())?;
    let biases = factors(operands[3], biases.as_ref())?;
    let input = (dtype != DType::F32 || !x.flags.row_contiguous)
        .then(|| cast(operands[0], DType::F32))
        .transpose()?;
    let input: &[f32] = match &input {
        Some(b) => b.typed(),
        None => row_slice(operands[0])?,
    };
    let mut out = output::<f32>(products * rows * n)?;
    let share = |len: usize, i: usize| len / products * i..len / products * (i + 1);
    let of_weights = |len: usize, i: usize| if shared { 0..len } else { share(len, i) };
    let dst = out.typed_mut::<f32>();
    let total = dst.len();
    for i in 0..products {
        let weights = nuvec_cpu::Affine {
            codes: &codes[of_weights(codes.len(), i)],
            scales: scales.slice(of_weights(scales.len(), i)),
            biases: biases.slice(of_weights(biases.len(), i)),
            group_size,
            bits,
        };
        nuvec_cpu::affine_matmul(
            (rows, n, k),
            &input[share(input.len(), i)],
            weights,
            exact,
            &mut dst[share(total, i)],
        )
        .map_err(|e| crate::Error::InvalidArgument(e.to_string()))?;
    }
    if dtype == DType::F32 {
        return Ok(out);
    }
    let mut shape = x.shape.to_vec();
    *shape.last_mut().expect("a matrix") = n;
    let strides = shape::row_contiguous_strides(&shape);
    let meta = strided(DType::F32, &shape, &strides);
    cast((&meta, &Data::new(out)), dtype)
}

/// `x · dequantize(w)ᵀ` (`transpose`) or `x · dequantize(w)`. Every mode decodes, multiplies
/// and accumulates in f32 (as MLX's CPU and Metal kernels) and rounds once to `x`'s dtype.
/// Transposed affine weights are decoded a tile at a time; other products restore the whole
/// matrix before the GEMM.
pub(crate) fn quantized_matmul(
    operands: &[Operand<'_>],
    quant: crate::Quant,
    group_size: usize,
    bits: usize,
    transpose: bool,
    row_exact: bool,
) -> Result<Buffer> {
    let (x, w) = (operands[0], operands[1]);
    let fp = quant.mode != crate::QuantMode::Affine;
    if !fp && transpose {
        return affine_product(operands, group_size, bits, row_exact);
    }
    let dense = match fp {
        false => dequantize_f32(w, operands[2], operands[3], group_size, bits)?,
        true => {
            // A floating-point mode's fourth operand is an NVFP4 global scale.
            let g = operands.get(3).map(|&g| scalar_f32(g)).transpose()?;
            fp_dequantize(w, operands[2], group_size, bits, DType::F32, g)?
        }
    };
    let dense = Data::new(dense);
    let (xn, wn) = (x.0.shape.len(), w.0.shape.len());
    let rows = w.0.shape[wn - 2];
    let cols = w.0.shape[wn - 1] * 32 / bits;
    let (k, n, sk, sn) = if transpose {
        (cols, rows, 1, cols as isize)
    } else {
        (rows, cols, cols as isize, 1)
    };
    let mut shape: Vec<usize> = x.0.shape[..xn - 2].to_vec();
    let mut strides: Vec<isize> = if wn == 2 {
        vec![0; xn - 2]
    } else {
        shape::row_contiguous_strides(&w.0.shape[..wn - 2])
            .iter()
            .map(|s| s * (rows * cols) as isize)
            .collect()
    };
    shape.extend([k, n]);
    strides.extend([sk, sn]);
    if x.0.dtype == DType::F32 {
        return matmul(x, (&strided(DType::F32, &shape, &strides), &dense));
    }
    let row_major =
        |shape: &[usize]| strided(DType::F32, shape, &shape::row_contiguous_strides(shape));
    let x32 = Data::new(cast(x, DType::F32)?);
    let product = matmul(
        (&row_major(&x.0.shape), &x32),
        (&strided(DType::F32, &shape, &strides), &dense),
    )?;
    let mut out_shape = x.0.shape.to_vec();
    out_shape[xn - 1] = n;
    cast((&row_major(&out_shape), &Data::new(product)), x.0.dtype)
}

/// `T` is the storage type, `G` the GEMM element type with the same layout.
fn matmul_typed<T: Pod, G: Gemm + Pod>(a: Operand<'_>, b: Operand<'_>) -> Result<Buffer> {
    let (sa, sb) = (&a.0.shape, &b.0.shape);
    let nd = sa.len();
    let (m, k, n) = (sa[nd - 2], sa[nd - 1], sb[nd - 1]);
    let batch: usize = sa[..nd - 2].iter().product();
    let mut out = output::<T>(batch * m * n)?;
    let (da, db): (&[G], &[G]) = (
        bytemuck::cast_slice(a.1.buffer.typed::<T>()),
        bytemuck::cast_slice(b.1.buffer.typed::<T>()),
    );
    let dst: &mut [G] = bytemuck::cast_slice_mut(out.typed_mut::<T>());
    let mut index = vec![0usize; nd - 2];
    for chunk in dst.chunks_exact_mut((m * n).max(1)).take(batch) {
        let offset = |meta: &Output, data: &Data| {
            data.offset
                + index
                    .iter()
                    .zip(&meta.strides)
                    .map(|(&i, &s)| i as isize * s)
                    .sum::<isize>()
        };
        let va = MatView {
            data: da,
            offset: offset(a.0, a.1),
            row_stride: a.0.strides[nd - 2],
            col_stride: a.0.strides[nd - 1],
        };
        let vb = MatView {
            data: db,
            offset: offset(b.0, b.1),
            row_stride: b.0.strides[nd - 2],
            col_stride: b.0.strides[nd - 1],
        };
        nuvec_cpu::matmul(m, n, k, va, vb, &mut chunk[..m * n])
            .map_err(|e| crate::Error::InvalidArgument(e.to_string()))?;
        for d in (0..nd - 2).rev() {
            index[d] += 1;
            if index[d] < sa[d] {
                break;
            }
            index[d] = 0;
        }
    }
    Ok(out)
}

/// Per-type element semantics, matching MLX: integers wrap; bool add/subtract/multiply
/// are OR/XOR/AND; float maximum/minimum propagate NaN; f16/bf16 compute in f32.
///
/// Operations the ops layer rejects for a type (ordering of complex, negation of bool,
/// transcendental functions of integers or complex, division of integers) are unreachable.
trait Num: Scalar {
    fn add_(self, o: Self) -> Self;
    fn sub_(self, o: Self) -> Self;
    fn mul_(self, o: Self) -> Self;
    fn div_(self, o: Self) -> Self;
    fn max_(self, o: Self) -> Self;
    fn min_(self, o: Self) -> Self;
    fn eq_(self, o: Self) -> bool;
    fn lt_(self, o: Self) -> bool;
    fn le_(self, o: Self) -> bool;
    fn neg_(self) -> Self;
    fn abs_(self) -> Self;
    fn conj_(self) -> Self {
        self
    }
    fn float_(self, op: UnaryOp) -> Self;
    fn is_nan_(self) -> bool {
        false
    }
    fn logaddexp_(self, _: Self) -> Self {
        unreachable!("logaddexp of a non-float type: {REJECTED}")
    }
    fn floordiv_(self, _: Self) -> Self {
        unreachable!("floor division of bool or complex: {REJECTED}")
    }
    fn pow_(self, _: Self) -> Self {
        unreachable!("power of bool or complex: {REJECTED}")
    }
    fn rem_(self, _: Self) -> Self {
        unreachable!("remainder of bool or complex: {REJECTED}")
    }
    fn atan2_(self, _: Self) -> Self {
        unreachable!("arctan2 of a non-float type: {REJECTED}")
    }
    fn bits_(self, _: BinaryOp, _: Self) -> Self {
        unreachable!("bitwise operation of a float or complex type: {REJECTED}")
    }
    fn bitnot_(self) -> Self {
        unreachable!("bitwise_invert of a float or complex type: {REJECTED}")
    }
}

const REJECTED: &str = "rejected by the ops layer";

impl Num for B8 {
    fn add_(self, o: Self) -> Self {
        B8(self.0 | o.0)
    }
    fn sub_(self, o: Self) -> Self {
        B8(self.0 ^ o.0)
    }
    fn mul_(self, o: Self) -> Self {
        B8(self.0 & o.0)
    }
    fn div_(self, _: Self) -> Self {
        unreachable!("bool division: {REJECTED}")
    }
    fn max_(self, o: Self) -> Self {
        B8(self.0 | o.0)
    }
    fn min_(self, o: Self) -> Self {
        B8(self.0 & o.0)
    }
    fn eq_(self, o: Self) -> bool {
        self.0 == o.0
    }
    fn lt_(self, o: Self) -> bool {
        self.0 < o.0
    }
    fn le_(self, o: Self) -> bool {
        self.0 <= o.0
    }
    fn neg_(self) -> Self {
        unreachable!("bool negation: {REJECTED}")
    }
    fn abs_(self) -> Self {
        self
    }
    fn float_(self, _: UnaryOp) -> Self {
        unreachable!("bool transcendental: {REJECTED}")
    }
    fn bits_(self, op: BinaryOp, o: Self) -> Self {
        // Shifts of booleans run as uint8 (the ops layer promotes them).
        match op {
            BinaryOp::BitwiseAnd => B8(self.0 & o.0),
            BinaryOp::BitwiseOr => B8(self.0 | o.0),
            _ => B8(self.0 ^ o.0),
        }
    }
    fn bitnot_(self) -> Self {
        // MLX's `bitwise_invert` of a boolean is its negation.
        B8(self.0 ^ 1)
    }
}

macro_rules! int_num {
    ($abs:expr; $($t:ty),*) => {$(
        impl Num for $t {
            fn add_(self, o: Self) -> Self { self.wrapping_add(o) }
            fn sub_(self, o: Self) -> Self { self.wrapping_sub(o) }
            fn mul_(self, o: Self) -> Self { self.wrapping_mul(o) }
            fn div_(self, _: Self) -> Self { unreachable!("integer division: {REJECTED}") }
            fn max_(self, o: Self) -> Self { Ord::max(self, o) }
            fn min_(self, o: Self) -> Self { Ord::min(self, o) }
            fn eq_(self, o: Self) -> bool { self == o }
            fn lt_(self, o: Self) -> bool { self < o }
            fn le_(self, o: Self) -> bool { self <= o }
            fn neg_(self) -> Self { self.wrapping_neg() }
            fn abs_(self) -> Self { let f: fn($t) -> $t = $abs; f(self) }
            fn float_(self, _: UnaryOp) -> Self { unreachable!("integer transcendental: {REJECTED}") }
            fn pow_(self, o: Self) -> Self {
                // Repeated squaring (MLX's Power), wrapping; 0 for a negative exponent.
                #[allow(unused_comparisons)]
                if o < 0 {
                    return 0;
                }
                let (mut r, mut x, mut e) = (1 as Self, self, o);
                while e != 0 {
                    if e & 1 == 1 {
                        r = r.wrapping_mul(x);
                    }
                    e >>= 1;
                    x = x.wrapping_mul(x);
                }
                r
            }
            fn floordiv_(self, o: Self) -> Self {
                if o == 0 {
                    return 0;
                }
                let q = self.wrapping_div(o);
                let negative = |v: Self| (v as i128) < 0;
                if self.wrapping_rem(o) != 0 && negative(self) != negative(o) { q - 1 } else { q }
            }
            fn rem_(self, o: Self) -> Self {
                // MLX's Remainder: the remainder takes the divisor's sign.
                if o == 0 {
                    return 0;
                }
                let r = self.wrapping_rem(o);
                let negative = |v: Self| (v as i128) < 0;
                if r != 0 && negative(r) != negative(o) { r.wrapping_add(o) } else { r }
            }
            fn bits_(self, op: BinaryOp, o: Self) -> Self {
                match op {
                    BinaryOp::BitwiseAnd => self & o,
                    BinaryOp::BitwiseOr => self | o,
                    BinaryOp::BitwiseXor => self ^ o,
                    // C++'s shifts (MLX): types narrower than `int` are promoted first;
                    // the shift is taken modulo the (promoted) width.
                    BinaryOp::LeftShift if Self::BITS < 32 => ((self as i32) << (o as u32 & 31)) as Self,
                    BinaryOp::RightShift if Self::BITS < 32 => ((self as i32) >> (o as u32 & 31)) as Self,
                    BinaryOp::LeftShift => self.wrapping_shl(o as u32),
                    _ => self.wrapping_shr(o as u32),
                }
            }
            fn bitnot_(self) -> Self { !self }
        }
    )*};
}
int_num!(|x| x; u8, u16, u32, u64);
int_num!(|x| x.wrapping_abs(); i8, i16, i32, i64);

macro_rules! float_num {
    ($($t:ty),*) => {$(
        impl Num for $t {
            fn add_(self, o: Self) -> Self { self + o }
            fn sub_(self, o: Self) -> Self { self - o }
            fn mul_(self, o: Self) -> Self { self * o }
            fn div_(self, o: Self) -> Self { self / o }
            fn max_(self, o: Self) -> Self { if self.is_nan() || o.is_nan() { <$t>::NAN } else { self.max(o) } }
            fn min_(self, o: Self) -> Self { if self.is_nan() || o.is_nan() { <$t>::NAN } else { self.min(o) } }
            fn eq_(self, o: Self) -> bool { self == o }
            fn lt_(self, o: Self) -> bool { self < o }
            fn le_(self, o: Self) -> bool { self <= o }
            fn neg_(self) -> Self { -self }
            fn abs_(self) -> Self { self.abs() }
            fn is_nan_(self) -> bool { self.is_nan() }
            fn floordiv_(self, o: Self) -> Self { (self / o).floor() }
            fn pow_(self, o: Self) -> Self { self.powf(o) }
            fn rem_(self, o: Self) -> Self {
                // MLX's Remainder: `fmod`, then the divisor's sign.
                let r = self % o;
                if r != 0.0 && (r < 0.0) != (o < 0.0) { r + o } else { r }
            }
            fn atan2_(self, o: Self) -> Self { self.atan2(o) }
            fn logaddexp_(self, o: Self) -> Self {
                if self.is_nan() || o.is_nan() {
                    return <$t>::NAN;
                }
                let (max, min) = (self.max(o), self.min(o));
                if min == <$t>::NEG_INFINITY || max == <$t>::INFINITY {
                    max
                } else {
                    max + (min - max).exp().ln_1p()
                }
            }
            fn float_(self, op: UnaryOp) -> Self {
                match op {
                    UnaryOp::Exp => self.exp(),
                    UnaryOp::Log => self.ln(),
                    UnaryOp::Sqrt => self.sqrt(),
                    UnaryOp::Sin => self.sin(),
                    UnaryOp::Cos => self.cos(),
                    UnaryOp::Tanh => self.tanh(),
                    UnaryOp::Sigmoid => sigmoid(self),
                    // MLX computes erfinv and erf in float32 for every float type.
                    UnaryOp::ErfInv => erfinv(self as f32) as $t,
                    UnaryOp::Erf => nuvec_cpu::erf(self as f32) as $t,
                    UnaryOp::Expm1 => self.exp_m1(),
                    UnaryOp::Log1p => self.ln_1p(),
                    UnaryOp::Log2 => self.log2(),
                    UnaryOp::Log10 => self.log10(),
                    UnaryOp::Tan => self.tan(),
                    UnaryOp::Sinh => self.sinh(),
                    UnaryOp::Cosh => self.cosh(),
                    UnaryOp::ArcCos => self.acos(),
                    UnaryOp::ArcCosh => self.acosh(),
                    UnaryOp::ArcSin => self.asin(),
                    UnaryOp::ArcSinh => self.asinh(),
                    UnaryOp::ArcTan => self.atan(),
                    UnaryOp::ArcTanh => self.atanh(),
                    UnaryOp::Rsqrt => 1.0 / self.sqrt(),
                    UnaryOp::Floor => self.floor(),
                    UnaryOp::Ceil => self.ceil(),
                    UnaryOp::Round => self.round_ties_even(),
                    UnaryOp::Negative | UnaryOp::Abs | UnaryOp::Conjugate | UnaryOp::BitwiseInvert => {
                        unreachable!("not transcendental")
                    }
                }
            }
        }
    )*};
}
float_num!(f32, f64);

/// The inverse error function: MLX's single-precision polynomial (Giles), with the same
/// fused multiply-adds, so results agree with MLX up to the accuracy of `ln`.
pub(crate) fn erfinv(a: f32) -> f32 {
    let t = a.mul_add(0.0 - a, 1.0).ln();
    let horner = |coefficients: &[f32]| {
        coefficients[1..]
            .iter()
            .fold(coefficients[0], |p, &c| p.mul_add(t, c))
    };
    let p = if t.abs() > 6.125 {
        horner(&[
            3.036_975_7e-10,
            2.932_431e-8,
            1.221_503_3e-6,
            2.841_089_6e-5,
            3.935_529_7e-4,
            3.026_988_1e-3,
            4.831_858e-3,
            -2.646_461_4e-1,
            8.400_165e-1,
        ])
    } else {
        horner(&[
            5.438_778_3e-9,
            1.432_854_5e-7,
            1.227_748e-6,
            1.129_636_3e-7,
            -5.615_307_6e-5,
            -1.476_976_3e-4,
            2.314_686_8e-3,
            1.153_925_8e-2,
            -2.320_154_8e-1,
            8.862_269e-1,
        ])
    };
    a * p
}

/// MLX's `Sigmoid`: `y = 1 / (1 + exp(|x|))`, then `x < 0 ? y : 1 - y`.
pub(crate) fn sigmoid<T: num_like::Float>(x: T) -> T {
    let a = if x < T::ZERO { -x } else { x };
    let y = T::ONE / (T::ONE + a.exp());
    if x < T::ZERO { y } else { T::ONE - y }
}

mod num_like {
    /// The float operations `sigmoid` needs.
    pub(crate) trait Float:
        Copy
        + PartialOrd
        + std::ops::Neg<Output = Self>
        + std::ops::Add<Output = Self>
        + std::ops::Sub<Output = Self>
        + std::ops::Div<Output = Self>
    {
        const ZERO: Self;
        const ONE: Self;
        fn exp(self) -> Self;
    }
    impl Float for f32 {
        const ZERO: Self = 0.0;
        const ONE: Self = 1.0;
        fn exp(self) -> Self {
            f32::exp(self)
        }
    }
    impl Float for f64 {
        const ZERO: Self = 0.0;
        const ONE: Self = 1.0;
        fn exp(self) -> Self {
            f64::exp(self)
        }
    }
}

/// MLX CPU's Cephes-derived `simd::exp` (Apple, MIT), which MLX's CPU backend uses for
/// float32 and the half types. It reduces to 2^n times a polynomial, and saturates beyond
/// ±88 even for bfloat16 subnormal inputs. Branch-free, so loops over it vectorize.
#[inline(always)]
pub(crate) fn mlx_cpu_exp(value: f32) -> f32 {
    // Inputs beyond ±88 (and NaN) take the selects at the end; no clamp needed.
    let x = value;
    let exponent = (x * std::f32::consts::LOG2_E + 0.5).floor();
    // MLX 0.33 (mlx#4987): `x · log2(e) - n` without the product's rounding error, with
    // log2(e) split into the nearest float32 and the rest.
    let fraction = x.mul_add(std::f32::consts::LOG2_E, -exponent);
    let fraction = x.mul_add(1.925_963e-8, fraction);
    let mut poly = 1.535_336_2e-4_f32;
    for coefficient in [
        1.339_887_4e-3,
        9.618_437e-3,
        5.550_332_4e-2,
        2.402_264_8e-1,
        std::f32::consts::LN_2,
        1.0,
    ] {
        poly = poly.mul_add(fraction, coefficient);
    }
    let result = f32::from_bits(((exponent as i32).wrapping_add(127) as u32) << 23) * poly;
    let result = if value > 88.0 { f32::INFINITY } else { result };
    let result = if value < -88.0 { 0.0 } else { result };
    if value.is_nan() { value } else { result }
}

macro_rules! half_num {
    ($($t:ty),*) => {$(
        impl Num for $t {
            fn add_(self, o: Self) -> Self { <$t>::from_f32(self.to_f32() + o.to_f32()) }
            fn sub_(self, o: Self) -> Self { <$t>::from_f32(self.to_f32() - o.to_f32()) }
            fn mul_(self, o: Self) -> Self { <$t>::from_f32(self.to_f32() * o.to_f32()) }
            fn div_(self, o: Self) -> Self { <$t>::from_f32(self.to_f32() / o.to_f32()) }
            fn max_(self, o: Self) -> Self { <$t>::from_f32(self.to_f32().max_(o.to_f32())) }
            fn min_(self, o: Self) -> Self { <$t>::from_f32(self.to_f32().min_(o.to_f32())) }
            fn eq_(self, o: Self) -> bool { self.to_f32() == o.to_f32() }
            fn lt_(self, o: Self) -> bool { self.to_f32() < o.to_f32() }
            fn le_(self, o: Self) -> bool { self.to_f32() <= o.to_f32() }
            fn neg_(self) -> Self { -self }
            fn abs_(self) -> Self { <$t>::from_f32(self.to_f32().abs()) }
            fn is_nan_(self) -> bool { self.is_nan() }
            fn float_(self, op: UnaryOp) -> Self {
                if op == UnaryOp::Sigmoid {
                    let one = <$t>::ONE;
                    let x = self.to_f32();
                    let e = <$t>::from_f32(mlx_cpu_exp(x.abs()));
                    // MLX's scalar bfloat16 operands promote the float literals in
                    // sigmoid. Its vector half path rounds the add and divide to half.
                    if <$t as crate::Element>::DTYPE == DType::BF16 {
                        let y = 1.0 / (1.0 + e.to_f32());
                        return <$t>::from_f32(if x < 0.0 { y } else { 1.0 - y });
                    }
                    let y = one.div_(one.add_(e));
                    return if x < 0.0 { y } else { one.sub_(y) };
                }
                <$t>::from_f32(self.to_f32().float_(op))
            }
            fn logaddexp_(self, o: Self) -> Self {
                let max = self.max_(o);
                let min = self.min_(o);
                if min == <$t>::NEG_INFINITY || max == <$t>::INFINITY {
                    return max;
                }
                let exp = <$t>::from_f32(mlx_cpu_exp(min.sub_(max).to_f32()));
                max.add_(<$t>::from_f32(exp.to_f32().ln_1p()))
            }
            // The floor of the rounded quotient (MLX's kernel: `floor(x / y)` in the type).
            fn floordiv_(self, o: Self) -> Self { <$t>::from_f32(self.div_(o).to_f32().floor()) }
            fn pow_(self, o: Self) -> Self { <$t>::from_f32(self.to_f32().powf(o.to_f32())) }
            fn rem_(self, o: Self) -> Self { <$t>::from_f32(self.to_f32().rem_(o.to_f32())) }
            fn atan2_(self, o: Self) -> Self { <$t>::from_f32(self.to_f32().atan2(o.to_f32())) }
        }
    )*};
}
half_num!(f16, bf16);

impl Num for Complex64 {
    fn add_(self, o: Self) -> Self {
        self + o
    }
    fn sub_(self, o: Self) -> Self {
        Complex64::new(self.re - o.re, self.im - o.im)
    }
    fn mul_(self, o: Self) -> Self {
        self * o
    }
    fn div_(self, o: Self) -> Self {
        let d = o.re * o.re + o.im * o.im;
        Complex64::new(
            (self.re * o.re + self.im * o.im) / d,
            (self.im * o.re - self.re * o.im) / d,
        )
    }
    fn max_(self, _: Self) -> Self {
        unreachable!("complex maximum: {REJECTED}")
    }
    fn min_(self, _: Self) -> Self {
        unreachable!("complex minimum: {REJECTED}")
    }
    fn eq_(self, o: Self) -> bool {
        self == o
    }
    fn lt_(self, _: Self) -> bool {
        unreachable!("complex ordering: {REJECTED}")
    }
    fn le_(self, _: Self) -> bool {
        unreachable!("complex ordering: {REJECTED}")
    }
    fn neg_(self) -> Self {
        Complex64::new(-self.re, -self.im)
    }
    fn abs_(self) -> Self {
        unreachable!("complex abs produces float32 and is handled separately")
    }
    fn conj_(self) -> Self {
        Complex64::new(self.re, -self.im)
    }
    fn float_(self, _: UnaryOp) -> Self {
        unreachable!("complex transcendental: {REJECTED}")
    }
}

#[cfg(test)]
mod packed_row_tests {
    use super::*;
    use crate::{Array, Device, Quantized, buffer::live, with_stream};

    #[test]
    fn bounded_cpu_row() {
        with_stream(Device::cpu(), || {
            // Exercise the same ranks and allocation invariant on a small matrix under Miri.
            let (k, widths): (usize, &[usize]) = if cfg!(miri) {
                (64, &[5])
            } else {
                (4096, &[5, 65, 1024, 2048])
            };
            for &n in widths {
                let x = Array::from_slice(&vec![1f32; k], [1, k as i32]);
                let weights = Quantized::affine(
                    Array::from_slice(
                        &vec![0x76543210u32; n * (k / 8)],
                        [n as i32, (k / 8) as i32],
                    ),
                    Array::from_slice(&vec![0.5f32; n * (k / 64)], [n as i32, (k / 64) as i32]),
                    Array::from_slice(&vec![-1f32; n * (k / 64)], [n as i32, (k / 64) as i32]),
                    64,
                    4,
                );
                for rank in 2..=4 {
                    let mut shape = vec![1; rank];
                    shape[rank - 1] = k as i32;
                    let y = x.reshape(shape.as_slice()).quantized_matmul(&weights, true);
                    shape[rank - 1] = n as i32;
                    assert_eq!(y.shape(), shape);

                    let start = live::requested_bytes();
                    y.eval().unwrap();
                    let bytes = live::requested_bytes() - start;
                    eprintln!("columns={n} requested={bytes} output={}", n * 4);
                    assert_eq!(bytes, n * 4);
                    assert_eq!(y.to_vec::<f32>().unwrap(), vec![0.75 * k as f32; n]);
                }
            }
        });
    }

    #[test]
    fn multiple_rows_and_weight_batches() {
        with_stream(Device::cpu(), || {
            let codes = Array::from_slice(&[0x11111111u32; 8], [1, 8]);
            let weights = Quantized::affine(
                codes,
                Array::from_slice(&[1f32], [1, 1]),
                Array::from_slice(&[0f32], [1, 1]),
                64,
                4,
            );
            let x = Array::from_slice(
                &[1f32; 64].into_iter().chain([2.; 64]).collect::<Vec<_>>(),
                [2, 1, 64],
            );
            let y = x.quantized_matmul(&weights, true);
            assert_eq!(y.shape(), &[2, 1, 1]);
            assert_eq!(y.to_vec::<f32>().unwrap(), vec![64., 128.]);
            let weights = Quantized::affine(
                Array::from_slice(&[0x11111111u32; 16], [2, 1, 8]),
                Array::from_slice(&[1f32, 3.], [2, 1, 1]),
                Array::from_slice(&[0f32; 2], [2, 1, 1]),
                64,
                4,
            );
            let x = Array::from_slice(&[1f32; 64], [1, 1, 64]);
            let y = x.quantized_matmul(&weights, true);
            assert_eq!(y.shape(), &[2, 1, 1]);
            assert_eq!(y.to_vec::<f32>().unwrap(), vec![64., 192.]);
        });
    }

    #[test]
    fn checked_cpu_row_extent() {
        let x = Array::from([1f32, 2.]);
        let mut data = x.data().unwrap();
        for offset in [-1, 1, isize::MAX] {
            data.offset = offset;
            assert!(row_slice::<f32>((x.out(), &data)).is_err());
        }
    }
}

#[cfg(test)]
mod exp_tests {
    use super::mlx_cpu_exp;

    #[test]
    fn exp_saturates_and_passes_nan_without_overflow() {
        for (x, want) in [
            (89.0, f32::INFINITY),
            (1e30, f32::INFINITY),
            (f32::INFINITY, f32::INFINITY),
            (f32::MAX, f32::INFINITY),
            (-89.0, 0.0),
            (-1e30, 0.0),
            (f32::NEG_INFINITY, 0.0),
            (f32::MIN, 0.0),
            (0.0, 1.0),
        ] {
            assert_eq!(mlx_cpu_exp(x), want, "exp({x})");
        }
        assert!(mlx_cpu_exp(f32::NAN).is_nan());
        let at = mlx_cpu_exp(88.0);
        assert!((at / 88f32.exp() - 1.0).abs() < 1e-6, "exp(88) = {at}");
        // As MLX's: 2^n is built from exponent bits, so subnormal results flush to zero.
        assert_eq!(mlx_cpu_exp(-88.0), 0.0);
        let small = mlx_cpu_exp(-80.0);
        assert!(
            (small / (-80f32).exp() - 1.0).abs() < 1e-6,
            "exp(-80) = {small}"
        );
    }
}
