//! Launching the generated PTX kernels on the shared device's stream.

use crate::cuda_bounds::{elements, fits};
use std::ffi::c_void;

use super::device::Device;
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
    let kernel = match (destination, shape) {
        (Some(_), Some(dims)) => ptx::copy_rows(dims.len()),
        _ => ptx::elementwise(op, dtype, shape.map(<[usize]>::len)),
    };
    let f = device.function(&kernel.ptx, &kernel.name)?;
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
    device.launch(&f, n32.div_ceil(BLOCK), BLOCK, 0, &mut args)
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
    let kernel = ptx::row_sum(dtype);
    let f = device.function(&kernel.ptx, &kernel.name)?;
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
    device.launch(&f, r, ptx::ROW_THREADS, 0, &mut args)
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
    let kernel = ptx::rms_norm();
    let f = device.function(&kernel.ptx, &kernel.name)?;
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
    device.launch(&f, r, ptx::ROW_THREADS, 0, &mut args)
}

/// Unmasked f32 attention from dense `[B,H,L,64]` inputs into physical `[B,L,H,64]`.
pub fn attention(
    device: &'static Device,
    out: &mut Buffer,
    [q, k, v]: [&Buffer; 3],
    (batch, heads, queries, keys): (usize, usize, usize, usize),
    mut scale: f32,
) -> Result<()> {
    let invalid = || CudaError::InvalidArgument("attention: invalid extent or short buffer".into());
    let groups = batch.checked_mul(heads).ok_or_else(invalid)?;
    let mut nh = count(heads)?;
    let rows = |length: usize, bytes: usize| {
        groups
            .checked_mul(length)
            .filter(|&n| n != 0 && n <= bytes / 256 && n <= i32::MAX as usize / 64)
            .ok_or_else(invalid)
    };
    let mut total = count(rows(queries, q.len().min(out.len()))?)?;
    rows(keys, k.len().min(v.len()))?;
    let (mut nq, mut nk) = (count(queries)?, count(keys)?);
    let (mut dst, mut a, mut b, mut c) = (
        out.device_ptr(),
        q.device_ptr(),
        k.device_ptr(),
        v.device_ptr(),
    );
    let f = device.function(ptx::ATTENTION64, "attention64")?;
    let mut args = [
        (&raw mut dst).cast(),
        (&raw mut a).cast(),
        (&raw mut b).cast(),
        (&raw mut c).cast(),
        (&raw mut total).cast(),
        (&raw mut nq).cast(),
        (&raw mut nk).cast(),
        (&raw mut nh).cast(),
        (&raw mut scale).cast(),
    ];
    device.launch(&f, total.div_ceil(4), 128, 0, &mut args)
}
