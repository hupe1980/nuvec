//! Launching the kernels of [`nuvec_kernels::cuda::arrays`] and
//! [`nuvec_kernels::cuda::elementwise`]. Views carry their strides; operands of row kernels are
//! dense.

use std::ffi::c_void;
use std::hash::{DefaultHasher, Hash, Hasher};

use nuvec_kernels::cuda::arrays::{self, ARG_THREADS, Combine, Packing, THREADS};
use nuvec_kernels::cuda::elementwise::{self, Arg, Element, Layout, Step};
use nuvec_kernels::cuda::ptx::{DType, Kernel, MAX_DIMS};

use super::device::{Device, Program};
use super::error::{CudaError, Result};
use super::kernels::View;
use super::memory::Buffer;
use crate::cuda_bounds::{elements, fits};

const BLOCK: usize = 256;

/// A kernel argument.
pub(super) enum Param {
    Pointer(u64),
    Word(u32),
    Words([u32; MAX_DIMS]),
    Double(f64),
}

pub(super) fn invalid(what: &str) -> CudaError {
    CudaError::InvalidArgument(what.into())
}

pub(super) fn word(n: usize) -> Result<Param> {
    u32::try_from(n)
        .map(Param::Word)
        .map_err(|_| invalid("an extent exceeds 2^32"))
}

fn strides(s: &[i32]) -> Param {
    let mut words = [0; MAX_DIMS];
    for (w, &s) in words.iter_mut().zip(s) {
        *w = s as u32;
    }
    Param::Words(words)
}

fn shape(s: &[usize]) -> Param {
    let mut words = [0; MAX_DIMS];
    for (w, &n) in words.iter_mut().zip(s) {
        // The product of the extents fits an i32.
        *w = n as u32;
    }
    Param::Words(words)
}

/// The address of `n` dense elements of `size` bytes from element `offset`.
pub(super) fn dense((buffer, offset): (&Buffer, usize), n: usize, size: usize) -> Result<Param> {
    if !fits(buffer.len() / size, offset, n, None) {
        return Err(invalid("a dense operand exceeds its buffer"));
    }
    Ok(Param::Pointer(buffer.device_ptr() + (offset * size) as u64))
}

fn viewed(view: &View<'_>, n: usize, dims: &[usize], size: usize) -> Result<Param> {
    if !fits(
        view.buffer.len() / size,
        view.offset,
        n,
        Some((dims, view.strides)),
    ) {
        return Err(invalid(
            "a view exceeds its buffer or a signed 32-bit index",
        ));
    }
    Ok(Param::Pointer(
        view.buffer.device_ptr() + (view.offset * size) as u64,
    ))
}

impl Device {
    /// Launches the kernel that `key` identifies and `generate` writes.
    pub(super) fn run(
        &'static self,
        key: impl Hash,
        generate: impl FnOnce(&str) -> Kernel,
        (blocks, threads): ([usize; 2], usize),
        mut params: Vec<Param>,
    ) -> Result<()> {
        let mut h = DefaultHasher::new();
        key.hash(&mut h);
        let id = h.finish();
        let f = self.function_or(Program::Generated(id), || {
            generate(&format!("nuvec_{id:016x}"))
        })?;
        let grid = |n: usize| u32::try_from(n).map_err(|_| invalid("too many blocks"));
        let mut args: Vec<*mut c_void> = params
            .iter_mut()
            .map(|p| match p {
                Param::Pointer(v) => (v as *mut u64).cast(),
                Param::Word(v) => (v as *mut u32).cast(),
                Param::Words(v) => (v as *mut [u32; MAX_DIMS]).cast(),
                Param::Double(v) => (v as *mut f64).cast(),
            })
            .collect();
        self.launch(
            &f,
            (grid(blocks[0])?, grid(blocks[1])?, 1),
            threads as u32,
            &mut args,
        )
    }
}

/// Merges the dimensions that every layout walks as one.
fn collapse(dims: &[usize], layouts: &mut [Vec<i32>]) -> Vec<usize> {
    let mut out: Vec<usize> = Vec::with_capacity(dims.len());
    for (d, &n) in dims.iter().enumerate() {
        if n == 1 {
            continue;
        }
        let at = out.len();
        let joined = at > 0
            && layouts
                .iter()
                .all(|s| i64::from(s[at - 1]) == i64::from(s[d]) * n as i64);
        if joined {
            out[at - 1] *= n;
        } else {
            out.push(n);
        }
        let at = out.len() - 1;
        for s in &mut *layouts {
            s[at] = s[d];
        }
    }
    for s in &mut *layouts {
        s.truncate(out.len());
    }
    out
}

/// `out[…] = f(inputs[…])` over `dims`, where `steps` computes `f` and `key` identifies the
/// steps. `out` is dense, or a view of its buffer with an offset and strides.
pub fn map(
    device: &'static Device,
    key: impl Hash,
    steps: impl FnOnce() -> Vec<(Step, Vec<Arg>)>,
    dims: &[usize],
    (out, to, place): (&mut Buffer, Element, Option<(usize, &[i32])>),
    inputs: &[(Element, View<'_>)],
) -> Result<()> {
    let n = elements(dims).ok_or_else(|| invalid("the shape overflows"))?;
    if n == 0 {
        return Ok(());
    }
    if dims.len() > MAX_DIMS || inputs.iter().any(|(_, v)| v.strides.len() != dims.len()) {
        return Err(invalid(
            "a view takes up to eight dimensions, a stride each",
        ));
    }
    if n > i32::MAX as usize {
        return Err(invalid("more than 2^31 elements"));
    }
    let mut natural = vec![0; dims.len()];
    let mut step = 1i64;
    for (s, &d) in natural.iter_mut().zip(dims).rev() {
        *s = step as i32;
        step *= d as i64;
    }
    let mut layouts = vec![natural];
    layouts.extend(place.map(|(_, s)| s.to_vec()));
    layouts.extend(inputs.iter().map(|(_, v)| v.strides.to_vec()));
    let mut params = vec![match place {
        None => dense((out, 0), n, to.size())?,
        Some((offset, strides)) => {
            let view = View {
                buffer: out,
                offset,
                strides,
            };
            viewed(&view, n, dims, to.size())?
        }
    }];
    for (ty, v) in inputs {
        params.push(viewed(v, n, dims, ty.size())?);
    }
    params.push(word(n)?);
    let dims = collapse(dims, &mut layouts);
    let kind = |s: &Vec<i32>| {
        if s.iter().all(|&s| s == 0) {
            Layout::Scalar
        } else if *s == layouts[0] {
            Layout::Dense
        } else {
            Layout::Strided
        }
    };
    let first = 1 + usize::from(place.is_some());
    let target = match place {
        // One element is not repeated.
        Some(_) if kind(&layouts[1]) == Layout::Strided => Layout::Strided,
        _ => Layout::Dense,
    };
    let sources: Vec<(Element, Layout)> = inputs
        .iter()
        .zip(&layouts[first..])
        .map(|(&(ty, _), s)| (ty, kind(s)))
        .collect();
    let strided: Vec<&Vec<i32>> = (target == Layout::Strided)
        .then(|| &layouts[1])
        .into_iter()
        .chain(
            layouts[first..]
                .iter()
                .filter(|s| kind(s) == Layout::Strided),
        )
        .collect();
    let rank = if strided.is_empty() { 0 } else { dims.len() };
    if rank > 0 {
        params.push(shape(&dims));
        params.extend(strided.iter().map(|s| strides(s)));
    }
    device.run(
        ("map", key, &sources, target, rank),
        |name| elementwise::elementwise(name, &sources, &steps(), target, rank),
        ([n.div_ceil(BLOCK), 1], BLOCK),
        params,
    )
}

/// The dense copy of a view, or a copy into a view of `out`, of elements of `size` bytes.
pub fn copy(
    device: &'static Device,
    size: usize,
    dims: &[usize],
    out: &mut Buffer,
    place: Option<(usize, &[i32])>,
    input: View<'_>,
) -> Result<()> {
    let ty = Element::bits(size);
    map(
        device,
        "copy",
        || vec![(Step::Copy, vec![Arg::Input(0)])],
        dims,
        (out, ty, place),
        &[(ty, input)],
    )
}

/// Values per block from which a long row is worth another pass.
const SHARE: usize = 16 * THREADS;

/// The dense rows of `len` values combined, one result each.
pub fn reduce(
    device: &'static Device,
    how: Combine,
    ty: Element,
    out: &mut Buffer,
    x: (&Buffer, usize),
    [rows, len]: [usize; 2],
) -> Result<()> {
    let total = elements(&[rows, len]).ok_or_else(|| invalid("reduce: the shape overflows"))?;
    if total == 0 {
        return Ok(());
    }
    // Few long rows leave most of the GPU idle: their parts come first.
    let most = 4 * device.info().multiprocessors as usize;
    let parts = (len / SHARE).min(most.div_ceil(rows)).max(1);
    if parts == 1 {
        return chunks(device, how, [ty, ty], out, x, [rows, len, len]);
    }
    let wide = if ty.float().is_some() {
        Element::F32
    } else {
        ty
    };
    let chunk = len.div_ceil(parts);
    let parts = len.div_ceil(chunk);
    let mut partial = Buffer::new(device, rows * parts * wide.size())?;
    chunks(device, how, [ty, wide], &mut partial, x, [rows, len, chunk])?;
    chunks(
        device,
        how,
        [wide, ty],
        out,
        (&partial, 0),
        [rows, parts, parts],
    )
}

fn chunks(
    device: &'static Device,
    how: Combine,
    [from, to]: [Element; 2],
    out: &mut Buffer,
    x: (&Buffer, usize),
    [rows, len, chunk]: [usize; 3],
) -> Result<()> {
    let parts = len.div_ceil(chunk);
    let params = vec![
        dense((out, 0), rows * parts, to.size())?,
        dense(x, rows * len, from.size())?,
        word(len)?,
        word(chunk)?,
        word(parts)?,
    ];
    device.run(
        ("reduce", how, from, to),
        |name| arrays::reduce(name, how, from, to),
        (
            [rows * parts, 1],
            chunk.clamp(1, THREADS).next_power_of_two(),
        ),
        params,
    )
}

/// The index of the largest value of each dense row, or with `least` of the smallest.
pub fn arg_reduce(
    device: &'static Device,
    ty: Element,
    least: bool,
    out: &mut Buffer,
    x: (&Buffer, usize),
    [rows, len]: [usize; 2],
) -> Result<()> {
    let total = elements(&[rows, len]).ok_or_else(|| invalid("arg_reduce: the shape overflows"))?;
    if total == 0 {
        return Ok(());
    }
    let params = vec![
        dense((out, 0), rows, 4)?,
        dense(x, total, ty.size())?,
        word(len)?,
    ];
    let threads = len.div_ceil(4).clamp(1, ARG_THREADS).next_power_of_two();
    device.run(
        ("arg", ty, least),
        |name| arrays::arg_reduce(name, ty, least),
        ([rows, 1], threads),
        params,
    )
}

/// The axis that indices address: its size and the stride of the addressed array.
#[derive(Debug, Clone, Copy)]
pub struct Axis {
    /// Elements along the axis.
    pub extent: usize,
    /// Their distance.
    pub step: i32,
}

/// `out[…] = src[…]` with the coordinate along one axis taken from `index`. `src` has stride
/// zero along that axis.
pub fn gather(
    device: &'static Device,
    size: usize,
    out: &mut Buffer,
    dims: &[usize],
    (src, axis): (View<'_>, Axis),
    (ty, index): (Element, View<'_>),
) -> Result<()> {
    let n = elements(dims).ok_or_else(|| invalid("gather: the shape overflows"))?;
    if n == 0 {
        return Ok(());
    }
    let from = indexed(&src, axis, n, dims, size)?;
    let mut params = vec![
        dense((out, 0), n, size)?,
        from,
        viewed(&index, n, dims, ty.size())?,
        word(n)?,
        word(axis.extent)?,
        Param::Word(axis.step as u32),
    ];
    let mut layouts = [src.strides.to_vec(), index.strides.to_vec()];
    let dims = collapse(dims, &mut layouts);
    params.push(shape(&dims));
    params.extend(layouts.iter().map(|s| strides(s)));
    let rank = dims.len();
    device.run(
        ("gather", size, ty, rank),
        |name| arrays::gather(name, size, ty, rank),
        ([n.div_ceil(BLOCK), 1], BLOCK),
        params,
    )
}

/// The base of `view` if every index along `axis` stays inside its buffer.
fn indexed(view: &View<'_>, axis: Axis, n: usize, dims: &[usize], size: usize) -> Result<Param> {
    let mut dims = dims.to_vec();
    let mut strides = view.strides.to_vec();
    dims.push(axis.extent);
    strides.push(axis.step);
    let whole = View {
        strides: &strides,
        ..*view
    };
    if axis.extent == 0 {
        return Err(invalid("an index into an empty axis"));
    }
    // The counts multiply, and only positions matter to the check.
    viewed(&whole, n.min(i32::MAX as usize), &dims, size)
}

/// `src` written into the dense `out` where `index` says along one axis, or combined with what
/// is there. `place` has the strides of `out`, zero along the axis.
#[allow(clippy::too_many_arguments)]
pub fn scatter(
    device: &'static Device,
    ty: Element,
    how: Option<Combine>,
    out: &mut Buffer,
    (place, axis): (&[i32], Axis),
    dims: &[usize],
    (index_ty, index): (Element, View<'_>),
    src: View<'_>,
) -> Result<()> {
    let n = elements(dims).ok_or_else(|| invalid("scatter: the shape overflows"))?;
    if n == 0 {
        return Ok(());
    }
    if how.is_some() && ty.size() == 1 {
        return Err(invalid("scatter combines elements of two bytes or more"));
    }
    let target = View {
        buffer: out,
        offset: 0,
        strides: place,
    };
    let mut params = vec![
        indexed(&target, axis, n, dims, ty.size())?,
        viewed(&src, n, dims, ty.size())?,
        viewed(&index, n, dims, index_ty.size())?,
        word(n)?,
        word(axis.extent)?,
        Param::Word(axis.step as u32),
    ];
    let mut layouts = [place.to_vec(), index.strides.to_vec(), src.strides.to_vec()];
    let dims = collapse(dims, &mut layouts);
    params.push(shape(&dims));
    params.extend(layouts.iter().map(|s| strides(s)));
    let rank = dims.len();
    device.run(
        ("scatter", ty, how, index_ty, rank),
        |name| arrays::scatter(name, ty, how, index_ty, rank),
        ([n.div_ceil(BLOCK), 1], BLOCK),
        params,
    )
}

/// The running combination of each dense row of `len` values.
pub fn scan(
    device: &'static Device,
    how: Combine,
    ty: Element,
    inclusive: bool,
    out: &mut Buffer,
    x: (&Buffer, usize),
    [rows, len]: [usize; 2],
) -> Result<()> {
    let total = elements(&[rows, len]).ok_or_else(|| invalid("scan: the shape overflows"))?;
    if total == 0 {
        return Ok(());
    }
    let blocks = len.div_ceil(THREADS);
    // What precedes each block: the exclusive scan of the blocks' totals.
    let before = if blocks > 1 {
        let mut totals = Buffer::new(device, rows * blocks * ty.size())?;
        chunks(device, how, [ty, ty], &mut totals, x, [rows, len, THREADS])?;
        let mut before = Buffer::new(device, rows * blocks * ty.size())?;
        scan(
            device,
            how,
            ty,
            false,
            &mut before,
            (&totals, 0),
            [rows, blocks],
        )?;
        Some(before)
    } else {
        None
    };
    let params = vec![
        dense((out, 0), total, ty.size())?,
        dense(x, total, ty.size())?,
        Param::Pointer(before.as_ref().map_or(0, Buffer::device_ptr)),
        word(len)?,
    ];
    let first = before.is_none();
    device.run(
        ("scan", how, ty, first, inclusive),
        |name| arrays::scan(name, how, ty, first, inclusive),
        ([blocks, rows], THREADS),
        params,
    )
}

/// The indices (u32) that sort each dense row of `len` values: ascending, stable, NaN last.
pub fn arg_sort(
    device: &'static Device,
    ty: Element,
    out: &mut Buffer,
    x: (&Buffer, usize),
    [rows, len]: [usize; 2],
) -> Result<()> {
    let n = elements(&[rows, len]).ok_or_else(|| invalid("sort: the shape overflows"))?;
    if n == 0 {
        return Ok(());
    }
    let wide = ty.size() == 8;
    let size = if wide { 8 } else { 4 };
    let mut keys = Buffer::new(device, n * size)?;
    let params = vec![
        dense((&keys, 0), n, size)?,
        dense(x, n, ty.size())?,
        word(n)?,
    ];
    let blocks = ([n.div_ceil(BLOCK), 1], BLOCK);
    device.run(
        ("keys", ty),
        |name| arrays::sort_keys(name, ty),
        blocks,
        params,
    )?;
    let passes = len.next_power_of_two().ilog2();
    let mut spare = Buffer::new(device, n * size)?;
    let mut other = Buffer::new(device, n * 4)?;
    // Every pass writes the other pair of buffers, the last one `out`.
    let mut in_out = passes.is_multiple_of(2);
    arange(
        device,
        Element::U32,
        if in_out { &mut *out } else { &mut other },
        [n, len],
        [0., 1.],
    )?;
    for pass in 0..passes {
        let (from, to) = if in_out {
            (&*out, &other)
        } else {
            (&other, &*out)
        };
        let params = vec![
            dense((&spare, 0), n, size)?,
            dense((to, 0), n, 4)?,
            dense((&keys, 0), n, size)?,
            dense((from, 0), n, 4)?,
            word(n)?,
            word(len)?,
            word(1 << pass)?,
        ];
        device.run(
            ("merge", wide),
            |name| arrays::merge(name, wide),
            blocks,
            params,
        )?;
        std::mem::swap(&mut keys, &mut spare);
        in_out = !in_out;
    }
    Ok(())
}

/// `start + step · (i mod period)` for `n` elements, rounded once.
pub fn arange(
    device: &'static Device,
    ty: Element,
    out: &mut Buffer,
    [n, period]: [usize; 2],
    [start, step]: [f64; 2],
) -> Result<()> {
    if n == 0 {
        return Ok(());
    }
    let params = vec![
        dense((out, 0), n, ty.size())?,
        word(n)?,
        word(period.max(1))?,
        Param::Double(start),
        Param::Double(step),
    ];
    device.run(
        ("arange", ty),
        |name| arrays::arange(name, ty),
        ([n.div_ceil(BLOCK), 1], BLOCK),
        params,
    )
}

/// `bytes` random bytes for each of `count` dense keys (u32 pairs).
pub fn random_bits(
    device: &'static Device,
    out: &mut Buffer,
    keys: (&Buffer, usize),
    [count, bytes]: [usize; 2],
) -> Result<()> {
    let total = elements(&[count, bytes]).ok_or_else(|| invalid("random: the shape overflows"))?;
    if total == 0 {
        return Ok(());
    }
    let words = count * bytes.div_ceil(4);
    if words > i32::MAX as usize || total > out.len() {
        return Err(invalid("random: the output exceeds its buffer"));
    }
    let params = vec![
        Param::Pointer(out.device_ptr()),
        dense(keys, 2 * count, 4)?,
        word(words)?,
        word(bytes)?,
    ];
    device.run(
        "random",
        arrays::random_bits,
        ([words.div_ceil(BLOCK), 1], BLOCK),
        params,
    )
}

/// The `n` values of dense packed codes in groups of `group`, a power of two. Powers of two as
/// scales are bytes and take no biases.
pub fn unpack(
    device: &'static Device,
    (to, packing, group): (DType, Packing, usize),
    out: &mut Buffer,
    codes: (&Buffer, usize),
    scales: (&Buffer, usize),
    biases: Option<(&Buffer, usize)>,
    n: usize,
) -> Result<()> {
    if n == 0 {
        return Ok(());
    }
    if !group.is_power_of_two() || !n.is_multiple_of(group) {
        return Err(invalid("unpack: the groups do not divide the values"));
    }
    let (bits, size) = match packing {
        Packing::Affine(bits) => (bits, to.size()),
        Packing::Mxfp4 => (4, 1),
        Packing::Mxfp8 => (8, 1),
    };
    let bias = match (packing, biases) {
        (Packing::Affine(_), Some(b)) => dense(b, n / group, size)?,
        (Packing::Affine(_), None) => return Err(invalid("unpack: affine codes take biases")),
        _ => Param::Pointer(0),
    };
    let params = vec![
        dense((out, 0), n, to.size())?,
        dense(codes, (n * bits as usize).div_ceil(32), 4)?,
        dense(scales, n / group, size)?,
        bias,
        word(n)?,
    ];
    // Codes of four and eight bits share a word, and a thread.
    let each = match (bits, group) {
        (4 | 8, 8..) => 32 / bits as usize,
        _ => 1,
    };
    let group = group.ilog2();
    device.run(
        ("unpack", to, packing, group),
        |name| arrays::unpack(name, to, packing, group),
        ([n.div_ceil(BLOCK * each), 1], BLOCK),
        params,
    )
}

/// Batched products of dense matrices, `[batch, m, k]` by `[batch, k, n]`, one thread per
/// output.
pub fn small_products(
    device: &'static Device,
    ty: DType,
    out: &mut Buffer,
    x: (&Buffer, usize),
    y: (&Buffer, usize),
    [batch, m, n, k]: [usize; 4],
) -> Result<()> {
    let of = |dims: [usize; 3]| elements(&dims).ok_or_else(|| invalid("products: too large"));
    let total = of([batch, m, n])?;
    if total == 0 {
        return Ok(());
    }
    let params = vec![
        dense((out, 0), total, ty.size())?,
        dense(x, of([batch, m, k])?, ty.size())?,
        dense(y, of([batch, k, n])?, ty.size())?,
        word(total)?,
        word(m)?,
        word(n)?,
        word(k)?,
    ];
    device.run(
        ("products", ty),
        |name| arrays::small_products(name, ty),
        ([total.div_ceil(BLOCK), 1], BLOCK),
        params,
    )
}

/// The `k` largest values of each dense row of `n`, at most [`arrays::ROUTE_THREADS`], in
/// ascending order: their indices as u32, and the values, divided by their sum if `normalize`.
pub fn top_values(
    device: &'static Device,
    ty: DType,
    [indices, values]: [&mut Buffer; 2],
    x: (&Buffer, usize),
    [rows, n, k]: [usize; 3],
    normalize: bool,
) -> Result<()> {
    if !(1..=n).contains(&k) || n > arrays::ROUTE_THREADS {
        return Err(invalid("top values: unsupported extents"));
    }
    if rows == 0 {
        return Ok(());
    }
    let of = |n: usize| elements(&[rows, n]).ok_or_else(|| invalid("top values: too large"));
    let params = vec![
        dense((indices, 0), of(k)?, 4)?,
        dense((values, 0), of(k)?, ty.size())?,
        dense(x, of(n)?, ty.size())?,
        word(n)?,
        word(k)?,
    ];
    let threads = n.div_ceil(32).next_power_of_two() * 32;
    device.run(
        ("top", ty, threads, normalize),
        |name| arrays::top_values(name, ty, threads, normalize),
        ([rows, 1], threads),
        params,
    )
}
