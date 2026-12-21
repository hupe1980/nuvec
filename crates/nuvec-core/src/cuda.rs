//! Checked Linux CUDA evaluation. Published arrays contain only completed writes.

use nuvec_gpu::cuda::{
    Buffer, CudaError, Device,
    kernels::{self, View},
    ptx::{DType as Ty, Op},
    tile,
};

use crate::{
    BackendStatus, DType, Error, Result,
    array::{Data, Output},
    buffer::Buffer as Storage,
    cuda_update::{self, Update},
    fast::FastOp,
    kernels::Operand,
    primitive::{BinaryOp, Primitive, ReduceOp, UnaryOp},
};

const F32: Ty = Ty::F32;

pub(crate) fn error(e: CudaError) -> Error {
    match e {
        CudaError::OutOfMemory(n) => Error::OutOfMemory(n),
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

pub(crate) fn upload(src: &[u8], dtype: DType, shape: &[usize]) -> Result<Data> {
    if !crate::cuda_check::storage_supported(dtype) {
        return Err(Error::unsupported_dtype("CUDA input", dtype));
    }
    let stream = crate::default_stream();
    if stream.device.index != 0 || stream.index != 0 {
        return Err(Error::UnsupportedDevice(stream.device));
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

fn strides(meta: &Output) -> Result<Vec<i32>> {
    meta.strides
        .iter()
        .map(|&s| i32::try_from(s).map_err(|_| Error::Backend("CUDA stride out of range".into())))
        .collect()
}

fn view<'a>((_, data): Operand<'a>, strides: &'a [i32]) -> Result<View<'a>> {
    Ok(View {
        buffer: data.buffer.cuda()?,
        offset: usize::try_from(data.offset)
            .map_err(|_| Error::Backend("negative CUDA offset".into()))?,
        strides,
    })
}

fn allocate(d: &'static Device, out: &Output) -> Result<Buffer> {
    Buffer::new(
        d,
        crate::shape::checked_nbytes(&out.shape, out.dtype.size())?,
    )
    .map_err(error)
}

fn elementwise(d: &'static Device, op: Op, out: &mut Buffer, inputs: &[Operand<'_>]) -> Result<()> {
    let shape = &inputs[0].0.shape;
    let layouts = inputs
        .iter()
        .map(|(m, _)| strides(m))
        .collect::<Result<Vec<_>>>()?;
    let views = inputs
        .iter()
        .zip(&layouts)
        .map(|(&input, s)| view(input, s))
        .collect::<Result<Vec<_>>>()?;
    kernels::elementwise_strided(
        d,
        op,
        projection_dtype(inputs[0].0.dtype)?,
        out,
        &views,
        shape,
    )
    .map_err(error)?;
    d.synchronize().map_err(error)?;
    #[cfg(test)]
    if tests::FAIL_COMPLETION.replace(false) {
        return Err(Error::Backend("injected CUDA completion failure".into()));
    }
    Ok(())
}

/// GEMM and row reduction take base pointers. Pack noncanonical views on device.
fn dense<'a>(
    d: &'static Device,
    input: Operand<'a>,
    scratch: &'a mut Option<Buffer>,
) -> Result<&'a Buffer> {
    if input.0.flags.row_contiguous && input.1.offset == 0 {
        return input.1.buffer.cuda();
    }
    let packed = scratch.insert(allocate(d, input.0)?);
    elementwise(d, Op::Copy, packed, &[input])?;
    Ok(packed)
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
        || elements > data.buffer.cuda().ok()?.len() / 4
    {
        return None;
    }
    Some(stride / width)
}

fn concatenate(
    d: &'static Device,
    result: &mut Buffer,
    inputs: &[Operand<'_>],
    out: &Output,
    axis: usize,
) -> Result<()> {
    // All dimensions of a nonempty output are positive and its size fits i32.
    let inner = out.shape[axis + 1..].iter().product::<usize>();
    let pitch = out.shape[axis] * inner;
    let mut offset = 0;
    for &input in inputs {
        let width = input.0.shape[axis] * inner;
        if width == 0 {
            continue;
        }
        let layout = strides(input.0)?;
        kernels::copy_rows(
            d,
            result,
            view(input, &layout)?,
            &input.0.shape,
            (offset, width, pitch),
        )
        .map_err(error)?;
        offset += width;
    }
    debug_assert_eq!(offset, pitch);
    Ok(())
}

/// A donated destination already holds the old values. Otherwise preserve
/// the base for readers and submit both copies in order with a single wait.
pub(crate) fn update(
    op: &Primitive,
    out: &Output,
    result: &mut Buffer,
    base: Option<Operand<'_>>,
    patch: Operand<'_>,
) -> Result<()> {
    let Primitive::SliceUpdate { start, step, len } = op else {
        return Err(Error::Backend("expected CUDA slice update".into()));
    };
    let d = runtime()?;
    match cuda_update::plan(&out.shape, start, step, len)
        .ok_or_else(|| Error::Backend("unsupported CUDA update layout".into()))?
    {
        Update::Replace => elementwise(d, Op::Copy, result, &[patch]),
        Update::Keep => match base {
            Some(input) => elementwise(d, Op::Copy, result, &[input]),
            None => Ok(()),
        },
        Update::Rows(offset, width, pitch) => {
            let layout = strides(patch.0)?;
            let source = view(patch, &layout)?;
            if let Some(input) = base {
                let layout = strides(input.0)?;
                kernels::elementwise_strided(
                    d,
                    Op::Copy,
                    F32,
                    result,
                    &[view(input, &layout)?],
                    &out.shape,
                )
                .map_err(error)?;
            }
            let submitted = kernels::copy_rows(d, result, source, len, (offset, width, pitch));
            // An earlier copy may be in flight if the patch submission failed.
            let completed = d.synchronize();
            submitted.map_err(error)?;
            completed.map_err(error)
        }
    }
}

fn typed_input((_, data): Operand<'_>) -> Result<(&Buffer, usize)> {
    let offset =
        usize::try_from(data.offset).map_err(|_| Error::Backend("negative CUDA offset".into()))?;
    Ok((data.buffer.cuda()?, offset))
}

fn projection_dtype(dtype: DType) -> Result<Ty> {
    match dtype {
        DType::F32 => Ok(Ty::F32),
        DType::F16 => Ok(Ty::F16),
        DType::BF16 => Ok(Ty::BF16),
        _ => Err(Error::unsupported_dtype("CUDA projection", dtype)),
    }
}

pub(crate) fn compute(op: &Primitive, inputs: &[Operand<'_>], out: &Output) -> Result<Data> {
    let d = runtime()?;
    let mut result = allocate(d, out)?;
    if out.size != 0 {
        match op {
            Primitive::GatherAxis { .. } => {
                let table = &inputs[0].0.shape;
                kernels::take_rows(
                    d,
                    &mut result,
                    typed_input(inputs[0])?,
                    typed_input(inputs[1])?,
                    [table[0], table[1], out.shape[0]],
                    inputs[1].0.dtype == DType::I32,
                )
                .map_err(error)?;
                d.synchronize().map_err(error)?;
            }
            Primitive::Dequantize { .. } => {
                kernels::unpack4(
                    d,
                    &mut result,
                    [
                        typed_input(inputs[0])?,
                        typed_input(inputs[1])?,
                        typed_input(inputs[2])?,
                    ],
                    out.size / 64,
                )
                .map_err(error)?;
                d.synchronize().map_err(error)?;
            }
            Primitive::ArgReduce { axis, .. } => {
                kernels::row_argmax(
                    d,
                    &mut result,
                    typed_input(inputs[0])?,
                    out.size,
                    inputs[0].0.shape[*axis],
                )
                .map_err(error)?;
                d.synchronize().map_err(error)?;
            }
            Primitive::Fast(FastOp::Rope {
                dims,
                base,
                scale,
                traditional,
                ..
            }) => {
                let mut scratch = None;
                let x = dense(d, inputs[0], &mut scratch)?;
                kernels::rotate_pairs(
                    d,
                    &mut result,
                    x,
                    typed_input(inputs[1])?,
                    [out.size / dims, out.shape[out.shape.len() - 2], *dims],
                    [f32::from_bits(*base), f32::from_bits(*scale)],
                    *traditional,
                )
                .map_err(error)?;
                d.synchronize().map_err(error)?;
            }
            Primitive::AsType(_) => {
                kernels::convert(
                    d,
                    &mut result,
                    typed_input(inputs[0])?,
                    [
                        projection_dtype(inputs[0].0.dtype)?,
                        projection_dtype(out.dtype)?,
                    ],
                    out.size,
                )
                .map_err(error)?;
                d.synchronize().map_err(error)?;
            }
            Primitive::QuantizedMatmul { .. } => {
                let k = *inputs[0].0.shape.last().expect("checked inner dimension");
                let n = inputs[1].0.shape[0];
                kernels::affine4(
                    d,
                    &mut result,
                    [
                        typed_input(inputs[0])?,
                        typed_input(inputs[1])?,
                        typed_input(inputs[2])?,
                        typed_input(inputs[3])?,
                    ],
                    projection_dtype(out.dtype)?,
                    [out.size / n, n, k],
                )
                .map_err(error)?;
                d.synchronize().map_err(error)?;
            }
            Primitive::SliceUpdate { .. } => {
                update(op, out, &mut result, Some(inputs[0]), inputs[1])?;
            }
            Primitive::Concatenate { axis } => {
                let submitted = concatenate(d, &mut result, inputs, out, *axis);
                // Earlier segments may be in flight if a later submission fails.
                let completed = d.synchronize().map_err(error);
                submitted?;
                completed?;
            }
            Primitive::Fast(FastOp::Attention { scale, causal, .. }) => {
                let (mut a, mut b, mut c) = (None, None, None);
                let submitted = (|| {
                    let q = dense(d, inputs[0], &mut a)?;
                    let (k, v, pitch) = match (cache_pitch(inputs[1]), cache_pitch(inputs[2])) {
                        (Some(p), Some(other)) if p == other => {
                            (inputs[1].1.buffer.cuda()?, inputs[2].1.buffer.cuda()?, p)
                        }
                        _ => (
                            dense(d, inputs[1], &mut b)?,
                            dense(d, inputs[2], &mut c)?,
                            inputs[1].0.shape[2],
                        ),
                    };
                    kernels::pitched_attention(
                        d,
                        &mut result,
                        [q, k, v],
                        [
                            out.shape[0],
                            out.shape[1],
                            inputs[1].0.shape[1],
                            out.shape[2],
                            inputs[1].0.shape[2],
                            out.shape[3],
                        ],
                        pitch,
                        *causal,
                        f32::from_bits(*scale),
                    )
                    .map_err(error)
                })();
                let completed = d.synchronize().map_err(error);
                submitted?;
                completed?;
            }
            Primitive::Fast(FastOp::Softmax { .. }) => {
                let (input, offset) = typed_input(inputs[0])?;
                kernels::softmax(d, &mut result, input, offset, out.shape[0], out.shape[1])
                    .map_err(error)?;
                d.synchronize().map_err(error)?;
            }
            Primitive::Fast(FastOp::RmsNorm { eps }) => {
                let (mut a, mut b) = (None, None);
                let x = dense(d, inputs[0], &mut a)?;
                let w = dense(d, inputs[1], &mut b)?;
                let len = out.shape[out.shape.len() - 1];
                kernels::rms_norm(
                    d,
                    &mut result,
                    x,
                    w,
                    inputs[1].0.shape.is_empty(),
                    (out.size / len, len),
                    f32::from_bits(*eps),
                )
                .map_err(error)?;
                d.synchronize().map_err(error)?;
            }
            Primitive::Matmul => {
                let (mut a, mut b) = (None, None);
                let x = dense(d, inputs[0], &mut a)?;
                let y = dense(d, inputs[1], &mut b)?;
                let dims = (out.shape[0], out.shape[1], inputs[0].0.shape[1]);
                tile::gemm(d, projection_dtype(out.dtype)?, &mut result, x, y, dims)
                    .map_err(error)?;
            }
            Primitive::Reduce {
                op: ReduceOp::Sum, ..
            } => {
                let mut scratch = None;
                let x = dense(d, inputs[0], &mut scratch)?;
                let shape = &inputs[0].0.shape;
                kernels::row_sum(d, F32, &mut result, x, shape[1], shape[0]).map_err(error)?;
                d.synchronize().map_err(error)?;
            }
            Primitive::Binary(BinaryOp::Maximum) => {
                elementwise(d, Op::Maximum, &mut result, inputs)?
            }
            Primitive::Binary(BinaryOp::Add) => elementwise(d, Op::Add, &mut result, inputs)?,
            Primitive::Binary(BinaryOp::Multiply) => elementwise(d, Op::Mul, &mut result, inputs)?,
            Primitive::Binary(BinaryOp::Divide) => elementwise(d, Op::Div, &mut result, inputs)?,
            Primitive::Unary(UnaryOp::Erf) => elementwise(d, Op::Erf, &mut result, inputs)?,
            Primitive::Unary(UnaryOp::Exp) => elementwise(d, Op::Exp, &mut result, inputs)?,
            Primitive::Unary(UnaryOp::Sigmoid) => elementwise(d, Op::Sigmoid, &mut result, inputs)?,
            Primitive::Copy | Primitive::Reshape(_) => {
                elementwise(d, Op::Copy, &mut result, inputs)?
            }
            _ => return Err(Error::Backend(format!("unsupported CUDA {}", op.name()))),
        }
    }
    Ok(Data::new(Storage::from_cuda(result)))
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

    #[test]
    fn projection_and_failed_completion() {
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
