//! Launching the generated PTX kernels on the shared device's stream.

use crate::cuda_bounds::{elements, fits};
use std::ffi::c_void;

use super::device::{Device, Program};
use super::error::{CudaError, Result};
use super::memory::Buffer;
use nuvec_kernels::cuda::ptx::{self, DType, MAX_DIMS, Op};

const BLOCK: u32 = 256;

/// An input view: a buffer, its first element's offset (elements) and, for strided
/// kernels, its element strides per dimension.
#[derive(Debug, Clone, Copy)]
pub struct View<'a> {
    /// The buffer.
    pub buffer: &'a Buffer,
    /// The first element, in elements.
    pub offset: usize,
    /// Element strides, one per dimension of the output (strided kernels only).
    pub strides: &'a [i32],
}

fn count(n: usize) -> Result<u32> {
    u32::try_from(n).map_err(|_| CudaError::InvalidArgument(format!("{n} elements exceed 2^32")))
}

/// `out[i] = op(inputs[k][i]…)` over `n` contiguous elements (inputs at their offsets).
pub fn elementwise(
    device: &'static Device,
    op: Op,
    dtype: DType,
    out: &mut Buffer,
    inputs: &[View<'_>],
    n: usize,
) -> Result<()> {
    launch(device, op, dtype, out, inputs, (n, None), None)
}

/// `out[i] = op(inputs[k][index(i)]…)` with `out` contiguous in `shape` and each input
/// addressed through its own strides (broadcast dimensions have stride 0).
pub fn elementwise_strided(
    device: &'static Device,
    op: Op,
    dtype: DType,
    out: &mut Buffer,
    inputs: &[View<'_>],
    shape: &[usize],
) -> Result<()> {
    if shape.len() > MAX_DIMS || inputs.iter().any(|v| v.strides.len() != shape.len()) {
        return Err(CudaError::InvalidArgument(format!(
            "strided element-wise kernels take up to {MAX_DIMS} dimensions, one stride each"
        )));
    }
    launch(
        device,
        op,
        dtype,
        out,
        inputs,
        (
            elements(shape)
                .ok_or_else(|| CudaError::InvalidArgument("shape product overflows".into()))?,
            Some(shape),
        ),
        None,
    )
}

/// Copy an f32 view into disjoint rows of a wider output. The destination
/// tuple is (offset, copied width, pitch), in elements.
pub fn copy_rows(
    device: &'static Device,
    out: &mut Buffer,
    input: View<'_>,
    shape: &[usize],
    destination: (usize, usize, usize),
) -> Result<()> {
    if shape.len() > MAX_DIMS || input.strides.len() != shape.len() {
        return Err(CudaError::InvalidArgument("copy_rows: invalid rank".into()));
    }
    let n = elements(shape)
        .ok_or_else(|| CudaError::InvalidArgument("copy_rows: shape overflows".into()))?;
    launch(
        device,
        Op::Copy,
        DType::F32,
        out,
        &[input],
        (n, Some(shape)),
        Some(destination),
    )
}

fn launch(
    device: &'static Device,
    op: Op,
    dtype: DType,
    out: &mut Buffer,
    inputs: &[View<'_>],
    (n, shape): (usize, Option<&[usize]>),
    destination: Option<(usize, usize, usize)>,
) -> Result<()> {
    if inputs.len() != op.arity() {
        return Err(CudaError::InvalidArgument(format!(
            "{op:?} takes {} inputs",
            op.arity()
        )));
    }
    let n32 = count(n)?;
    if n == 0 {
        return Ok(());
    }
    let width = dtype.size();
    let (offset, cols, pitch) = destination.unwrap_or((0, n, n));
    let span = crate::cuda_bounds::pitched_span(n, cols, pitch)
        .ok_or_else(|| CudaError::InvalidArgument("invalid destination row span".into()))?;
    if !fits(out.len() / width, offset, span, None)
        || inputs.iter().any(|v| {
            !fits(
                v.buffer.len() / width,
                v.offset,
                n,
                shape.map(|dims| (dims, v.strides)),
            )
        })
    {
        return Err(CudaError::InvalidArgument(format!(
            "{op:?} view exceeds its buffer or signed PTX index range"
        )));
    }
    let f = device.function(match (destination, shape) {
        (Some(_), Some(dims)) => Program::CopyRows(dims.len()),
        _ => Program::Elementwise(op, dtype, shape.map(<[usize]>::len)),
    })?;
    let size = dtype.size() as u64;
    let mut out_ptr = out.device_ptr() + offset as u64 * size;
    let mut in_ptrs: Vec<u64> = inputs
        .iter()
        .map(|v| v.buffer.device_ptr() + v.offset as u64 * size)
        .collect();
    let mut n_arg = n32;
    let mut dims = [0u32; MAX_DIMS];
    let mut strides = vec![[0i32; MAX_DIMS]; inputs.len()];
    if let Some(shape) = shape {
        for (d, &s) in shape.iter().enumerate() {
            dims[d] = count(s)?;
        }
        for (k, v) in inputs.iter().enumerate() {
            strides[k][..v.strides.len()].copy_from_slice(v.strides);
        }
    }
    let mut args: Vec<*mut c_void> = vec![(&raw mut out_ptr).cast()];
    args.extend(in_ptrs.iter_mut().map(|p| (p as *mut u64).cast::<c_void>()));
    args.push((&raw mut n_arg).cast());
    if shape.is_some() {
        args.push((&raw mut dims).cast());
        args.extend(
            strides
                .iter_mut()
                .map(|s| (s as *mut [i32; MAX_DIMS]).cast::<c_void>()),
        );
    }
    let (mut cols, mut pitch) = (count(cols)?, count(pitch)?);
    if destination.is_some() {
        args.push((&raw mut cols).cast());
        args.push((&raw mut pitch).cast());
    }
    device.launch(&f, (n32.div_ceil(BLOCK), 1), BLOCK, &mut args)
}

/// `out[r] = Σ input[r, :]` over `rows` contiguous rows of `len` elements.
pub fn row_sum(
    device: &'static Device,
    dtype: DType,
    out: &mut Buffer,
    input: &Buffer,
    len: usize,
    rows: usize,
) -> Result<()> {
    if rows == 0 {
        return Ok(());
    }
    // The PTX loop increments a u32 column index by ROW_THREADS.
    if len > (u32::MAX - ptx::ROW_THREADS + 1) as usize
        || rows > i32::MAX as usize
        || rows > out.len() / dtype.size()
        || len > input.len() / dtype.size() / rows
    {
        return Err(CudaError::InvalidArgument(format!(
            "row sum of {rows} × {len} exceeds its buffer or launch range"
        )));
    }
    let f = device.function(Program::RowSum(dtype))?;
    let (mut o, mut i, mut l, mut r) = (
        out.device_ptr(),
        input.device_ptr(),
        count(len)?,
        count(rows)?,
    );
    let mut args: Vec<*mut c_void> = vec![
        (&raw mut o).cast(),
        (&raw mut i).cast(),
        (&raw mut l).cast(),
        (&raw mut r).cast(),
    ];
    device.launch(&f, (r, 1), ptx::ROW_THREADS, &mut args)
}

/// One full warp per contiguous f32 row. Offsets count elements.
pub fn softmax(
    device: &'static Device,
    out: &mut Buffer,
    input: &Buffer,
    offset: usize,
    rows: usize,
    width: usize,
) -> Result<()> {
    if rows == 0
        || !(1..=1024).contains(&width)
        || rows
            > (i32::MAX as usize)
                .min(out.len() / 4)
                .min((input.len() / 4).saturating_sub(offset))
                / width
    {
        return Err(CudaError::InvalidArgument(
            "softmax exceeds storage or indexing limits".into(),
        ));
    }
    let items = width.div_ceil(32).next_power_of_two() as u32;
    let f = device.function(Program::Softmax(items))?;
    let (mut o, mut i, mut n) = (
        out.device_ptr(),
        input.device_ptr() + offset as u64 * 4,
        count(width)?,
    );
    let mut args = [
        (&raw mut o).cast(),
        (&raw mut i).cast(),
        (&raw mut n).cast(),
    ];
    device.launch(&f, (count(rows)?, 1), 32, &mut args)
}

/// Normalize contiguous f32 rows. A scalar weight is broadcast across each row.
pub fn rms_norm(
    device: &'static Device,
    out: &mut Buffer,
    input: &Buffer,
    weight: &Buffer,
    scalar: bool,
    (rows, len): (usize, usize),
    mut eps: f32,
) -> Result<()> {
    if rows == 0 || len == 0 {
        return Ok(());
    }
    if rows > i32::MAX as usize
        || len > i32::MAX as usize
        || len > input.len().min(out.len()) / 4 / rows
        || weight.len() / 4 < if scalar { 1 } else { len }
    {
        return Err(CudaError::InvalidArgument(
            "rms_norm exceeds storage or indexing limits".into(),
        ));
    }
    let f = device.function(Program::RmsNorm)?;
    let (mut o, mut i, mut l, mut r) = (
        out.device_ptr(),
        input.device_ptr(),
        count(len)?,
        count(rows)?,
    );
    let mut w = weight.device_ptr();
    let mut step = u32::from(!scalar);
    let mut args = [
        (&raw mut o).cast(),
        (&raw mut i).cast(),
        (&raw mut l).cast(),
        (&raw mut r).cast(),
        (&raw mut w).cast(),
        (&raw mut step).cast(),
        (&raw mut eps).cast(),
    ];
    device.launch(&f, (r, 1), ptx::ROW_THREADS, &mut args)
}

/// Unmasked f32 attention from dense `[B,H,L,64]` inputs into physical `[B,L,H,64]`.
pub fn attention(
    device: &'static Device,
    out: &mut Buffer,
    inputs: [&Buffer; 3],
    (batch, heads, queries, keys): (usize, usize, usize, usize),
    scale: f32,
) -> Result<()> {
    grouped_attention(
        device,
        out,
        inputs,
        [batch, heads, heads, queries, keys, 64],
        false,
        scale,
    )
}

/// Dense f32 GQA with dimensions [batch, query heads, KV heads, queries, keys, width].
/// The causal mask aligns the last query with the last key. Output order is BLHD.
pub fn grouped_attention(
    device: &'static Device,
    out: &mut Buffer,
    inputs: [&Buffer; 3],
    dims: [usize; 6],
    causal: bool,
    scale: f32,
) -> Result<()> {
    pitched_attention(device, out, inputs, dims, dims[4], causal, scale)
}

/// Like [`grouped_attention`], with `pitch` token slots per KV head, including unused capacity.
pub fn pitched_attention(
    device: &'static Device,
    out: &mut Buffer,
    [q, k, v]: [&Buffer; 3],
    [batch, heads, kv_heads, queries, keys, width]: [usize; 6],
    pitch: usize,
    causal: bool,
    mut scale: f32,
) -> Result<()> {
    let invalid = || CudaError::InvalidArgument("attention: invalid extent or short buffer".into());
    let code = match width {
        64 => ptx::ATTENTION64,
        128 => ptx::ATTENTION128,
        256 => ptx::ATTENTION256,
        _ => return Err(invalid()),
    };
    if kv_heads == 0 || !heads.is_multiple_of(kv_heads) || (causal && queries > keys) {
        return Err(invalid());
    }
    let mut nh = count(heads)?;
    let mut ratio = count(heads / kv_heads)?;
    let mut masked = u32::from(causal);
    let rows = |h: usize, length: usize, bytes: usize| {
        batch
            .checked_mul(h)
            .and_then(|groups| groups.checked_mul(length))
            .filter(|&n| n != 0 && n <= bytes / (width * 4) && n <= i32::MAX as usize / width)
            .ok_or_else(invalid)
    };
    let mut total = count(rows(heads, queries, q.len().min(out.len()))?)?;
    if keys == 0 || pitch < keys {
        return Err(invalid());
    }
    rows(kv_heads, pitch, k.len().min(v.len()))?;
    let mut pitch = count(pitch)?;
    let (mut nq, mut nk) = (count(queries)?, count(keys)?);
    let (mut dst, mut a, mut b, mut c) = (
        out.device_ptr(),
        q.device_ptr(),
        k.device_ptr(),
        v.device_ptr(),
    );
    // Keep prefill and wide batches on the row-parallel kernels.
    let (code, blocks, threads) = if queries == 1 && width == 64 && keys >= 32 && total <= 64 {
        (ptx::ATTENTION64_DECODE, total, 256)
    } else if [batch, heads, kv_heads, queries, keys, width] == [1, 20, 20, 1500, 1500, 64]
        && !causal
        && device.info().compute_capability == (8, 6)
        && device.info().name == "NVIDIA A40"
    {
        (ptx::ATTENTION64_GROUPED, nh * nq.div_ceil(16), 128)
    } else {
        (code, total.div_ceil(4), 128)
    };
    let f = device.function(Program::Static(code, "attention"))?;
    let mut args = [
        (&raw mut dst).cast(),
        (&raw mut a).cast(),
        (&raw mut b).cast(),
        (&raw mut c).cast(),
        (&raw mut total).cast(),
        (&raw mut nq).cast(),
        (&raw mut nk).cast(),
        (&raw mut nh).cast(),
        (&raw mut ratio).cast(),
        (&raw mut masked).cast(),
        (&raw mut scale).cast(),
        (&raw mut pitch).cast(),
    ];
    device.launch(&f, (blocks, 1), threads, &mut args)
}

fn dense_ptr((buffer, offset): (&Buffer, usize), len: usize, bytes: usize) -> Result<u64> {
    if !fits(buffer.len() / bytes, offset, len, None) {
        return Err(CudaError::InvalidArgument(
            "dense operand exceeds storage".into(),
        ));
    }
    Ok(buffer.device_ptr() + (offset * bytes) as u64)
}

/// Convert contiguous floating storage without staging through the host.
pub fn convert(
    device: &'static Device,
    out: &mut Buffer,
    input: (&Buffer, usize),
    [from, to]: [DType; 2],
    elements: usize,
) -> Result<()> {
    use DType::{BF16, F16, F32};
    use std::sync::LazyLock;
    static TO_HALF: LazyLock<ptx::Kernel> = LazyLock::new(|| ptx::convert(F32, F16));
    static FROM_HALF: LazyLock<ptx::Kernel> = LazyLock::new(|| ptx::convert(F16, F32));
    static NARROW: LazyLock<ptx::Kernel> = LazyLock::new(|| ptx::convert(F32, BF16));
    static WIDEN: LazyLock<ptx::Kernel> = LazyLock::new(|| ptx::convert(BF16, F32));
    let code = match (from, to) {
        (F32, F16) => &*TO_HALF,
        (F16, F32) => &*FROM_HALF,
        (F32, BF16) => &*NARROW,
        (BF16, F32) => &*WIDEN,
        _ => {
            return Err(CudaError::InvalidArgument(
                "expected conversion between f32 and f16 or bf16".into(),
            ));
        }
    };
    if elements == 0 {
        return Ok(());
    }
    let mut dst = dense_ptr((out, 0), elements, to.size())?;
    let mut src = dense_ptr(input, elements, from.size())?;
    let mut n = count(elements)?;
    let f = device.function(Program::Static(&code.ptx, &code.name))?;
    let mut args = [
        (&raw mut dst).cast(),
        (&raw mut src).cast(),
        (&raw mut n).cast(),
    ];
    device.launch(&f, (n.div_ceil(BLOCK), 1), BLOCK, &mut args)
}

/// Transposed group-64 affine product. Inputs are contiguous activations,
/// packed u32 codes, scales and biases. Offsets count elements of each input.
pub fn affine4(
    device: &'static Device,
    out: &mut Buffer,
    [x, w, s, b]: [(&Buffer, usize); 4],
    dtype: DType,
    dims: [usize; 3],
) -> Result<()> {
    use std::sync::LazyLock;
    static FLOAT: LazyLock<ptx::Kernel> = LazyLock::new(|| ptx::affine4(DType::F32));
    static BFLOAT: LazyLock<ptx::Kernel> = LazyLock::new(|| ptx::affine4(DType::BF16));
    let invalid =
        || CudaError::InvalidArgument("expected a bounded group-64 f32/bf16 projection".into());
    let code = match dtype {
        DType::F32 => &*FLOAT,
        DType::BF16 => &*BFLOAT,
        _ => return Err(invalid()),
    };
    let [y_len, x_len, w_len, s_len, b_len] =
        crate::cuda_bounds::affine4_counts(dims).ok_or_else(invalid)?;
    let size = dtype.size();
    let mut dst = dense_ptr((out, 0), y_len, size)?;
    let mut src = dense_ptr(x, x_len, size)?;
    let mut codes = dense_ptr(w, w_len, 4)?;
    let mut scales = dense_ptr(s, s_len, size)?;
    let mut biases = dense_ptr(b, b_len, size)?;
    let (mut outputs, mut cols, mut depth) = (count(y_len)?, count(dims[1])?, count(dims[2])?);
    let f = device.function(Program::Static(&code.ptx, &code.name))?;
    let mut args = [
        (&raw mut dst).cast(),
        (&raw mut src).cast(),
        (&raw mut codes).cast(),
        (&raw mut scales).cast(),
        (&raw mut biases).cast(),
        (&raw mut outputs).cast(),
        (&raw mut cols).cast(),
        (&raw mut depth).cast(),
    ];
    device.launch(&f, (outputs.div_ceil(4), 1), 128, &mut args)
}

fn bounded(rows: usize, width: usize) -> Result<usize> {
    rows.checked_mul(width)
        .filter(|&n| n > 0 && n <= i32::MAX as usize)
        .ok_or_else(|| CudaError::InvalidArgument("invalid CUDA row dimensions".into()))
}

/// Gather contiguous four-byte rows with one signed or unsigned index per row.
pub fn take_rows(
    device: &'static Device,
    out: &mut Buffer,
    table: (&Buffer, usize),
    ids: (&Buffer, usize),
    [rows, width, tokens]: [usize; 3],
    signed: bool,
) -> Result<()> {
    let n = bounded(tokens, width)?;
    let mut dst = dense_ptr((out, 0), n, 4)?;
    let mut src = dense_ptr(table, bounded(rows, width)?, 4)?;
    let mut idx = dense_ptr(ids, tokens, 4)?;
    let (mut n, mut w, mut r, mut sign) =
        (count(n)?, count(width)?, count(rows)?, u32::from(signed));
    let f = device.function(Program::Static(ptx::DECODE, "take_rows"))?;
    device.launch(
        &f,
        (n.div_ceil(BLOCK), 1),
        BLOCK,
        &mut [
            (&raw mut dst).cast(),
            (&raw mut src).cast(),
            (&raw mut idx).cast(),
            (&raw mut n).cast(),
            (&raw mut w).cast(),
            (&raw mut r).cast(),
            (&raw mut sign).cast(),
        ],
    )
}

/// Unpack contiguous affine groups of 64 values with f32 parameters.
pub fn unpack4(
    device: &'static Device,
    out: &mut Buffer,
    [codes, scales, biases]: [(&Buffer, usize); 3],
    groups: usize,
) -> Result<()> {
    let n = bounded(groups, 64)?;
    let mut dst = dense_ptr((out, 0), n, 4)?;
    let mut src = dense_ptr(codes, n / 8, 4)?;
    let mut s = dense_ptr(scales, groups, 4)?;
    let mut b = dense_ptr(biases, groups, 4)?;
    let mut n = count(n)?;
    let f = device.function(Program::Static(ptx::DECODE, "unpack4"))?;
    device.launch(
        &f,
        (n.div_ceil(BLOCK), 1),
        BLOCK,
        &mut [
            (&raw mut dst).cast(),
            (&raw mut src).cast(),
            (&raw mut s).cast(),
            (&raw mut b).cast(),
            (&raw mut n).cast(),
        ],
    )
}

/// Rotate consecutive head rows with one device-resident initial position.
pub fn rotate_pairs(
    device: &'static Device,
    out: &mut Buffer,
    x: &Buffer,
    offset: (&Buffer, usize),
    [rows, length, width]: [usize; 3],
    [base, mut scale]: [f32; 2],
    traditional: bool,
) -> Result<()> {
    let n = bounded(rows, width)?;
    let half = width / 2;
    if !width.is_multiple_of(2) || length == 0 || !rows.is_multiple_of(length) {
        return Err(CudaError::InvalidArgument("invalid rotation shape".into()));
    }
    let mut dst = dense_ptr((out, 0), n, 4)?;
    let mut src = dense_ptr((x, 0), n, 4)?;
    let mut pos = dense_ptr(offset, 1, 4)?;
    let mut exponent = -base.log2() / half as f32;
    let (mut pairs, mut half, mut len) = (count(n / 2)?, count(half)?, count(length)?);
    let mut interleaved = u32::from(traditional);
    let f = device.function(Program::Static(ptx::DECODE, "rotate_pairs"))?;
    device.launch(
        &f,
        (pairs.div_ceil(BLOCK), 1),
        BLOCK,
        &mut [
            (&raw mut dst).cast(),
            (&raw mut src).cast(),
            (&raw mut pos).cast(),
            (&raw mut pairs).cast(),
            (&raw mut half).cast(),
            (&raw mut len).cast(),
            (&raw mut exponent).cast(),
            (&raw mut scale).cast(),
            (&raw mut interleaved).cast(),
        ],
    )
}

/// First maximum in each contiguous f32 row, as u32.
pub fn row_argmax(
    device: &'static Device,
    out: &mut Buffer,
    x: (&Buffer, usize),
    rows: usize,
    width: usize,
) -> Result<()> {
    let mut src = dense_ptr(x, bounded(rows, width)?, 4)?;
    let mut dst = dense_ptr((out, 0), rows, 4)?;
    let mut w = count(width)?;
    let f = device.function(Program::Static(ptx::DECODE, "row_argmax"))?;
    device.launch(
        &f,
        (count(rows)?, 1),
        256,
        &mut [
            (&raw mut dst).cast(),
            (&raw mut src).cast(),
            (&raw mut w).cast(),
        ],
    )
}
