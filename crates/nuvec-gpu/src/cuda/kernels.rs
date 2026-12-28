//! Launching the generated PTX kernels on the shared device's stream.

use crate::cuda_bounds::{fits, packed_counts};

use super::device::{Code, Device, Program};
use super::error::{CudaError, Result};
use super::memory::Buffer;
use nuvec_kernels::cuda::ptx::{self, DType};
use nuvec_kernels::cuda::{
    arrays::Packing,
    gemm,
    packed::{Format, Reads, shared_rows, stages},
    sgemm,
};

const BLOCK: u32 = 256;
/// Blocks of a grid along its third dimension, at most.
const MOST_LAYERS: u32 = 65_535;

/// A view of a buffer.
#[derive(Debug, Clone, Copy)]
pub struct View<'a> {
    /// The buffer.
    pub buffer: &'a Buffer,
    /// The first element, in elements.
    pub offset: usize,
    /// Element strides, one per dimension; zero repeats and a negative one walks backwards.
    pub strides: &'a [i32],
}

fn count(n: usize) -> Result<u32> {
    u32::try_from(n).map_err(|_| CudaError::InvalidArgument(format!("{n} elements exceed 2^32")))
}

/// One full warp per contiguous row. Offsets count elements.
pub fn softmax(
    device: &'static Device,
    dtype: DType,
    out: &mut Buffer,
    input: (&Buffer, usize),
    [rows, width]: [usize; 2],
) -> Result<()> {
    if !(1..=1024).contains(&width) {
        return Err(CudaError::InvalidArgument(
            "softmax takes rows of 1 to 1024 elements".into(),
        ));
    }
    let n = bounded(rows, width)?;
    let (mut o, mut i) = (
        dense_ptr((out, 0), n, dtype.size())?,
        dense_ptr(input, n, dtype.size())?,
    );
    let items = width.div_ceil(32).next_power_of_two() as u32;
    let f = device.function(Program::Softmax(dtype, items))?;
    let mut n = count(width)?;
    let mut args = [
        (&raw mut o).cast(),
        (&raw mut i).cast(),
        (&raw mut n).cast(),
    ];
    device.launch(&f, (count(rows)?, 1, 1), 32, &mut args)
}

/// Normalize contiguous rows with f32 statistics. A scalar weight is broadcast across each row.
/// With a `residual`, the rows are its sums with `input`, which its buffer receives.
#[allow(clippy::too_many_arguments)]
pub fn rms_norm(
    device: &'static Device,
    dtype: DType,
    out: &mut Buffer,
    input: (&Buffer, usize),
    weight: (&Buffer, usize),
    scalar: bool,
    (rows, len): (usize, usize),
    mut eps: f32,
    residual: Option<((&Buffer, usize), &mut Buffer)>,
) -> Result<()> {
    if rows == 0 || len == 0 {
        return Ok(());
    }
    let total = bounded(rows, len)?;
    let mut o = dense_ptr((out, 0), total, dtype.size())?;
    let mut i = dense_ptr(input, total, dtype.size())?;
    let mut w = dense_ptr(weight, if scalar { 1 } else { len }, dtype.size())?;
    let add = residual.is_some();
    let [mut r, mut sums] = match residual {
        Some((r, sums)) => [
            dense_ptr(r, total, dtype.size())?,
            dense_ptr((sums, 0), total, dtype.size())?,
        ],
        None => [0; 2],
    };
    let (program, blocks, threads) = if len <= ptx::WARP_NORM && !add {
        let program = Program::WarpNorm(dtype, len.div_ceil(32));
        (program, rows.div_ceil(4), 128)
    } else {
        (Program::RmsNorm(dtype, add), rows, ptx::ROW_THREADS)
    };
    let f = device.function(program)?;
    let (mut l, mut n) = (count(len)?, count(rows)?);
    let mut step = u32::from(!scalar);
    let mut args = [
        (&raw mut o).cast(),
        (&raw mut i).cast(),
        (&raw mut l).cast(),
        (&raw mut n).cast(),
        (&raw mut w).cast(),
        (&raw mut step).cast(),
        (&raw mut eps).cast(),
        (&raw mut r).cast(),
        (&raw mut sums).cast(),
    ];
    let used = if add { 9 } else { 7 };
    device.launch(&f, (count(blocks)?, 1, 1), threads, &mut args[..used])
}

/// Queries over keys and values: `[batch, heads, queries, width]` over
/// `[batch, KV heads, pitch, width]`, of which the first `keys` tokens count. Each KV head
/// serves `heads / KV heads` adjacent query heads.
#[derive(Debug, Clone, Copy)]
pub struct Attention<'a> {
    /// Queries, contiguous.
    pub queries: (&'a Buffer, usize),
    /// Keys and values, contiguous with `pitch` tokens per head.
    pub keys: (&'a Buffer, usize),
    /// See `keys`.
    pub values: (&'a Buffer, usize),
    /// `[batch, heads, KV heads, queries, keys, width]`.
    pub dims: [usize; 6],
    /// Token slots per KV head, including unused capacity.
    pub pitch: usize,
    /// Whether a query sees no key after its own. The last query's own key is the last one.
    pub causal: bool,
    /// Of the keys a causal query sees, how many of the last ones count.
    pub window: Option<usize>,
    /// One more score per query head, of a value of zero, in the operands' type.
    pub sinks: Option<(&'a Buffer, usize)>,
    /// What multiplies the scores.
    pub scale: f32,
    /// Whether many f32 queries round their factors to eleven bits. Otherwise they are split in
    /// two, which keeps at least 21.
    pub tf32: bool,
    /// Whether a few queries have the bits each has alone.
    pub row_exact: bool,
}

impl<'a> Attention<'a> {
    /// Full attention of dense operands.
    pub fn new([queries, keys, values]: [(&'a Buffer, usize); 3], dims: [usize; 6]) -> Self {
        Self {
            queries,
            keys,
            values,
            dims,
            pitch: dims[4],
            causal: false,
            window: None,
            sinks: None,
            scale: 1.,
            tf32: false,
            row_exact: false,
        }
    }
}

/// Softmax attention into physical `[batch, queries, heads, width]`. Many scores take the
/// tensor cores. With `row_exact`, up to eight queries have the bits each has alone.
pub fn attention(
    device: &'static Device,
    dtype: DType,
    out: &mut Buffer,
    op: &Attention<'_>,
) -> Result<()> {
    let invalid = || CudaError::InvalidArgument("attention: invalid extent or short buffer".into());
    let [batch, heads, kv_heads, queries, keys, width] = op.dims;
    let (causal, pitch) = (op.causal, op.pitch);
    if !matches!(width, 64 | 128 | 256)
        || kv_heads == 0
        || !heads.is_multiple_of(kv_heads)
        || (causal && queries > keys)
        || keys == 0
        || pitch < keys
        || op.window.is_some_and(|w| w == 0 || !causal)
    {
        return Err(invalid());
    }
    let mut nh = count(heads)?;
    let mut ratio = count(heads / kv_heads)?;
    let mut masked = u32::from(causal);
    let rows = |heads: usize, length: usize| bounded(batch, bounded(heads, length)?);
    let elements = |heads: usize, length: usize| bounded(rows(heads, length)?, width);
    let size = dtype.size();
    let asked = elements(heads, queries)?;
    let held = elements(kv_heads, pitch)?;
    let mut dst = dense_ptr((out, 0), asked, size)?;
    let [mut a, mut b, mut c] = [
        dense_ptr(op.queries, asked, size)?,
        dense_ptr(op.keys, held, size)?,
        dense_ptr(op.values, held, size)?,
    ];
    if [a, b, c].iter().any(|p| !p.is_multiple_of(16)) {
        return Err(invalid());
    }
    let mut sinks = op.sinks.map_or(Ok(0), |s| dense_ptr(s, heads, size))?;
    let seen = op.window.map_or(keys, |w| w.min(keys));
    let mut window = count(seen)?;
    let mut total = count(rows(heads, queries)?)?;
    let mut pitch = count(pitch)?;
    let (mut nq, mut nk) = (count(queries)?, count(keys)?);
    let tensor = dtype != DType::F32 || width <= ptx::PREFILL_FEATURES;
    // Scores from which two queries or more are faster there.
    let scores = if dtype == DType::F32 {
        1 << 17
    } else {
        1 << 15
    };
    let pays = !op.row_exact && queries > 1 && total as usize * seen >= scores;
    let few = !(tensor && (pays || queries >= TENSOR_ROWS));
    let processors = device.info().multiprocessors as usize;
    let (parts, warps) = if few {
        // A query of one sequence alone has a row per head.
        let sharing = match op.row_exact {
            true => heads,
            false => total as usize,
        };
        (parts(device, seen, sharing), 8)
    } else {
        let tiles = batch * queries.div_ceil(ptx::PREFILL_QUERIES);
        total = nh * count(tiles * width.div_ceil(ptx::PREFILL_FEATURES))?;
        // Up to four warps for each processor, eight if that leaves them many keys: joining
        // the parts takes time too.
        let read = keys.min(seen + ptx::PREFILL_QUERIES);
        let stretches = |each: usize, least: usize| {
            (each * processors / total as usize).min(read.div_ceil(least))
        };
        let parts = match op.row_exact {
            true => 1,
            false => stretches(4, ptx::PREFILL_PART_KEYS)
                .max(stretches(8, 4 * ptx::PREFILL_PART_KEYS))
                .max(1),
        };
        (
            parts,
            (total as usize * parts).div_ceil(processors).clamp(1, 4),
        )
    };
    let mut sums = None;
    if parts > 1 {
        let scratch = part_sums(device, rows(heads, queries)?, parts, width)?;
        dst = sums.insert(scratch).device_ptr();
    }
    let split = dtype == DType::F32 && !op.tf32;
    let (program, blocks) = match few {
        true => (Program::DecodeAttention(dtype, width, parts > 1), total),
        false => (
            Program::PrefillAttention(dtype, width, split, parts > 1),
            total.div_ceil(warps as u32),
        ),
    };
    let threads = 32 * warps as u32;
    let f = device.function(program)?;
    let mut scale = op.scale;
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
        (&raw mut window).cast(),
        (&raw mut sinks).cast(),
    ];
    device.launch(&f, (blocks, count(parts)?, 1), threads, &mut args)?;
    match &sums {
        Some(sums) => merge_parts(device, dtype, (out, 0), sums, asked, parts, width),
        None => Ok(()),
    }
}

/// Blocks that share the keys of a query which sees `seen`, so that `rows` queries fill the
/// processors.
fn parts(device: &Device, seen: usize, rows: usize) -> usize {
    let blocks = device.info().multiprocessors as usize;
    let most = blocks.div_ceil(rows.max(1));
    seen.div_ceil(ptx::PART_KEYS).clamp(1, most.max(1))
}

/// Room for what the `parts` of `rows` queries leave.
fn part_sums(device: &'static Device, rows: usize, parts: usize, width: usize) -> Result<Buffer> {
    let words = bounded(bounded(rows, parts)?, ptx::part_words(width))?;
    Buffer::new(device, 4 * words)
}

/// Joins the parts of queries into `n` elements of `out`.
fn merge_parts(
    device: &'static Device,
    dtype: DType,
    (out, first): (&mut Buffer, usize),
    sums: &Buffer,
    n: usize,
    parts: usize,
    width: usize,
) -> Result<()> {
    let f = device.function(Program::MergeAttention(dtype, width))?;
    let mut dst = dense_ptr((&*out, first), n, dtype.size())?;
    let (mut src, mut n, mut parts) = (sums.device_ptr(), count(n)?, count(parts)?);
    let mut args = [
        (&raw mut dst).cast(),
        (&raw mut src).cast(),
        (&raw mut n).cast(),
        (&raw mut parts).cast(),
    ];
    device.launch(&f, (n.div_ceil(BLOCK), 1, 1), BLOCK, &mut args)
}

/// A sequence's keys and values `[1, KV heads, pitch, width]`, and the positions its next query
/// sees.
#[derive(Debug, Clone, Copy)]
pub struct StepCache<'a> {
    /// Keys and values, contiguous.
    pub cache: [(&'a Buffer, usize); 2],
    /// Token slots per head.
    pub pitch: usize,
    /// The first position seen, and the query's own.
    pub span: [usize; 2],
}

type Entries<T> = [T; ptx::STEP_SEQUENCES];
/// The addresses of the keys and of the values, and the spans.
type StepTables = ([Entries<u64>; 2], Entries<[u32; 3]>);

/// The addresses and spans of `caches`, as the kernels take them. `elements` is a cache's size
/// for one token slot.
fn step_tables(caches: &[StepCache<'_>], elements: usize, size: usize) -> Result<StepTables> {
    let invalid = || CudaError::InvalidArgument("attention step: invalid span or cache".into());
    let mut at = [[0; ptx::STEP_SEQUENCES]; 2];
    let mut spans = [[0; 3]; ptx::STEP_SEQUENCES];
    for (i, c) in caches.iter().enumerate() {
        let [first, last] = c.span;
        if first > last || last >= c.pitch {
            return Err(invalid());
        }
        for (at, &side) in at.iter_mut().zip(&c.cache) {
            at[i] = dense_ptr(side, bounded(c.pitch, elements)?, size)?;
            if !at[i].is_multiple_of(16) {
                return Err(invalid());
            }
        }
        spans[i] = [count(c.pitch)?, count(first)?, count(last + 1)?];
    }
    Ok((at, spans))
}

/// Copies the new keys and values `[sequences, KV heads, width]` of `rows` to the last position
/// of each sequence's span. The caller holds the caches exclusively.
pub fn step_write(
    device: &'static Device,
    dtype: DType,
    caches: &[StepCache<'_>],
    rows: [(&Buffer, usize); 2],
    [heads, width]: [usize; 2],
) -> Result<()> {
    let bytes = width * dtype.size();
    if bytes == 0 || heads == 0 || !bytes.is_multiple_of(ptx::COPY_CHUNK) {
        return Err(CudaError::InvalidArgument("step_write: invalid row".into()));
    }
    let mut chunks = count(bytes / ptx::COPY_CHUNK)?;
    let row = heads * width;
    let f = device.function(Program::StepWrite)?;
    for (i, caches) in caches.chunks(ptx::STEP_SEQUENCES).enumerate() {
        let (sides, mut spans) = step_tables(caches, row, dtype.size())?;
        // The keys' caches, then the values'.
        let mut to = [0_u64; 2 * ptx::STEP_SEQUENCES];
        to[..caches.len()].copy_from_slice(&sides[0][..caches.len()]);
        to[caches.len()..2 * caches.len()].copy_from_slice(&sides[1][..caches.len()]);
        let mut from = [0_u64; 2];
        for (from, (buffer, offset)) in from.iter_mut().zip(rows) {
            let offset = offset + i * ptx::STEP_SEQUENCES * row;
            *from = dense_ptr((buffer, offset), caches.len() * row, dtype.size())?;
            if !from.is_multiple_of(16) {
                return Err(CudaError::InvalidArgument(
                    "step_write: unaligned rows".into(),
                ));
            }
        }
        let (mut sequences, mut heads) = (count(caches.len())?, count(heads)?);
        let mut n = count(2 * caches.len() * row * dtype.size() / ptx::COPY_CHUNK)?;
        device.launch(
            &f,
            (n.div_ceil(BLOCK), 1, 1),
            BLOCK,
            &mut [
                to.as_mut_ptr().cast(),
                from.as_mut_ptr().cast(),
                spans.as_mut_ptr().cast(),
                (&raw mut n).cast(),
                (&raw mut sequences).cast(),
                (&raw mut heads).cast(),
                (&raw mut chunks).cast(),
            ],
        )?;
    }
    Ok(())
}

/// One query `[sequences, heads, width]` per sequence over the keys and values of its own cache,
/// with the bits of [`attention`] for that sequence alone if `row_exact`.
#[allow(clippy::too_many_arguments)]
pub fn step_attention(
    device: &'static Device,
    dtype: DType,
    out: &mut Buffer,
    queries: (&Buffer, usize),
    caches: &[StepCache<'_>],
    [heads, kv_heads, width]: [usize; 3],
    mut scale: f32,
    sinks: Option<(&Buffer, usize)>,
    row_exact: bool,
) -> Result<()> {
    if !matches!(width, 64 | 128 | 256) || kv_heads == 0 || !heads.is_multiple_of(kv_heads) {
        return Err(CudaError::InvalidArgument(
            "step_attention: invalid heads".into(),
        ));
    }
    let row = bounded(heads, width)?;
    let mut sinks = sinks.map_or(Ok(0), |s| dense_ptr(s, heads, dtype.size()))?;
    let (mut nh, mut ratio) = (count(heads)?, count(heads / kv_heads)?);
    for (i, caches) in caches.chunks(ptx::STEP_SEQUENCES).enumerate() {
        let ([mut keys, mut values], mut spans) =
            step_tables(caches, kv_heads * width, dtype.size())?;
        let first = i * ptx::STEP_SEQUENCES * row;
        let n = bounded(caches.len(), row)?;
        let mut dst = dense_ptr((&*out, first), n, dtype.size())?;
        let mut q = dense_ptr((queries.0, queries.1 + first), n, dtype.size())?;
        if !q.is_multiple_of(16) {
            return Err(CudaError::InvalidArgument(
                "step_attention: unaligned queries".into(),
            ));
        }
        let mut rows = count(caches.len() * heads)?;
        let seen = caches.iter().map(|c| c.span[1] + 1 - c.span[0]).max();
        let sharing = if row_exact { 1 } else { caches.len() };
        let parts = parts(device, seen.unwrap_or(1), sharing * heads);
        let mut sums = None;
        if parts > 1 {
            let scratch = part_sums(device, caches.len() * heads, parts, width)?;
            dst = sums.insert(scratch).device_ptr();
        }
        let f = device.function(Program::StepAttention(dtype, width, parts > 1))?;
        device.launch(
            &f,
            (rows, count(parts)?, 1),
            256,
            &mut [
                (&raw mut dst).cast(),
                (&raw mut q).cast(),
                keys.as_mut_ptr().cast(),
                values.as_mut_ptr().cast(),
                spans.as_mut_ptr().cast(),
                (&raw mut rows).cast(),
                (&raw mut nh).cast(),
                (&raw mut ratio).cast(),
                (&raw mut scale).cast(),
                (&raw mut sinks).cast(),
            ],
        )?;
        if let Some(sums) = &sums {
            merge_parts(device, dtype, (&mut *out, first), sums, n, parts, width)?;
        }
    }
    Ok(())
}

fn dense_ptr((buffer, offset): (&Buffer, usize), len: usize, bytes: usize) -> Result<u64> {
    if !fits(buffer.len() / bytes, offset, len, None) {
        return Err(CudaError::InvalidArgument(
            "dense operand exceeds storage".into(),
        ));
    }
    Ok(buffer.device_ptr() + (offset * bytes) as u64)
}

/// Gathered rows from which the rows of a matrix share its reads.
const SHARING_ROWS: usize = 64;

/// Rows from which a product takes the tensor cores.
const TENSOR_ROWS: usize = 9;

/// Which input and which weight matrix each row takes.
#[derive(Clone, Copy)]
pub struct Gather<'a> {
    /// The input row of every `repeat` output rows, as u32.
    pub lhs: (&'a Buffer, usize),
    /// How many rows in a row take the same input.
    pub repeat: usize,
    /// The matrix of every output row, as u32.
    pub rhs: (&'a Buffer, usize),
    /// Input rows. Larger indices take the last one.
    pub inputs: usize,
    /// Weight matrices. Larger indices take the last one.
    pub matrices: usize,
}

/// The operands of a product with packed weights, `x · wᵀ`. Offsets count elements.
#[derive(Clone, Copy)]
pub struct Packed<'a> {
    /// Contiguous rows.
    pub x: (&'a Buffer, usize),
    /// Codes in u32 words.
    pub codes: (&'a Buffer, usize),
    /// Scales, of the activations' type for affine codes and bytes for the others.
    pub scales: (&'a Buffer, usize),
    /// Biases of affine codes.
    pub biases: Option<(&'a Buffer, usize)>,
    /// How the weights are packed.
    pub format: Format,
    /// A choice of rows and matrices.
    pub gather: Option<Gather<'a>>,
}

/// `x · wᵀ` with `[rows, columns, depth]` of `dims` and packed weights. Sums stay in f32. Up
/// to eight rows have the bits of their one-row products. `tf32` rounds f32 activations to
/// ten mantissa bits when many rows take the tensor cores.
pub fn packed(
    device: &'static Device,
    out: &mut Buffer,
    p: &Packed<'_>,
    dtype: DType,
    dims: [usize; 3],
    tf32: bool,
) -> Result<()> {
    let invalid = |why: &str| CudaError::InvalidArgument(format!("packed product: {why}"));
    let (format, bits) = (p.format, p.format.bits());
    let affine = matches!(format.packing, Packing::Affine(_));
    if affine != p.biases.is_some() {
        return Err(invalid("affine weights take biases and others none"));
    }
    let [m, n, k] = dims;
    let [y_len, x_len, w_len, s_len] = packed_counts(dims, bits as usize, format.group)
        .ok_or_else(|| invalid("unsupported format or extent"))?;
    let (x_len, matrices) = match p.gather {
        Some(g) => (bounded(g.inputs, k)?, g.matrices),
        None => (x_len, 1),
    };
    let all = |n: usize| {
        n.checked_mul(matrices)
            .filter(|&n| n > 0)
            .ok_or_else(|| invalid("no matrices"))
    };
    let (w_len, s_len) = (all(w_len)?, all(s_len)?);
    let size = dtype.size();
    let mut dst = dense_ptr((out, 0), y_len, size)?;
    let mut src = dense_ptr(p.x, x_len, size)?;
    let mut codes = dense_ptr(p.codes, w_len, 4)?;
    let mut scales = dense_ptr(p.scales, s_len, if affine { size } else { 1 })?;
    let mut biases = p.biases.map_or(Ok(0), |b| dense_ptr(b, s_len, size))?;
    let [mut rows, mut cols, mut depth] = [count(m)?, count(n)?, count(k)?];
    let aligned = src.is_multiple_of(16) && codes.is_multiple_of(8);
    // Many rows take the tensor cores: in narrow tiles, or half types in blocks that load each
    // operand once.
    let processors = device.info().multiprocessors;
    let many = m >= TENSOR_ROWS && p.gather.is_none() && src.is_multiple_of(16);
    let tiled = many
        && (bits == 4 || aligned)
        && matches!(format.packing, Packing::Affine(4 | 8))
        && format.group == 64;
    let tiles = ptx::tensor_tile(m, n, processors).filter(|_| tiled);
    let staged = many && dtype != DType::F32 && matches!(bits, 4 | 8) && codes.is_multiple_of(16);
    let block = gemm::Tile::packed(m, n, bits, tiles, processors).filter(|_| staged);
    let (program, grid, threads) = match (block, tiles, p.gather) {
        (Some(tile), ..) => {
            let right = gemm::Right::Packed(format);
            let program = Program::Gemm(dtype, tile, right);
            (program, tile.grid(m, n), tile.threads())
        }
        (None, Some(tile), _) => {
            let split = dtype == DType::F32 && !tf32;
            let program = Program::AffineTensor(dtype, bits, tile, split);
            (program, [ptx::tensor_blocks(m, n, tile), 1, 1], 128)
        }
        (None, None, gather) => {
            let (reads, most) = match gather {
                // Many rows are sorted by matrix, or lose nothing by waiting for each other.
                Some(_) => (Reads::Gathered, if m < SHARING_ROWS { 1 } else { 8 }),
                None => (Reads::Whole, m),
            };
            let shared = shared_rows(most, format);
            let load = [shared, stages(shared, k, format)];
            let program = Program::Packed(dtype, format, load, aligned, reads);
            (program, [(m.div_ceil(shared) * n).div_ceil(4), 1, 1], 128)
        }
    };
    let (mut lhs, mut rhs, mut inputs, mut matrices, mut repeat) = match p.gather {
        Some(g) if g.repeat == 0 => return Err(invalid("inputs repeat at least once")),
        Some(g) => (
            dense_ptr(g.lhs, m.div_ceil(g.repeat), 4)?,
            dense_ptr(g.rhs, m, 4)?,
            count(g.inputs)?,
            count(g.matrices)?,
            count(g.repeat)?,
        ),
        None => (0, 0, 0, 0, 1),
    };
    let f = device.function(program)?;
    let grid = (count(grid[0])?, count(grid[1])?, count(grid[2])?);
    let mut args = [
        (&raw mut dst).cast(),
        (&raw mut src).cast(),
        (&raw mut codes).cast(),
        (&raw mut scales).cast(),
        (&raw mut biases).cast(),
        (&raw mut rows).cast(),
        (&raw mut cols).cast(),
        (&raw mut depth).cast(),
        (&raw mut lhs).cast(),
        (&raw mut rhs).cast(),
        (&raw mut inputs).cast(),
        (&raw mut matrices).cast(),
        (&raw mut repeat).cast(),
    ];
    let used = if p.gather.is_some() { 13 } else { 8 };
    device.launch(&f, grid, count(threads)?, &mut args[..used])
}

fn bounded(rows: usize, width: usize) -> Result<usize> {
    rows.checked_mul(width)
        .filter(|&n| n > 0 && n <= i32::MAX as usize)
        .ok_or_else(|| CudaError::InvalidArgument("invalid CUDA row dimensions".into()))
}

/// Rotate head rows from initial positions on the device: `positions` of them, each for as many
/// heads in a row. `strides` are the elements from
/// a row of `x` to the next and from a head to the next; the output is contiguous. The `width /
/// 2` wavelengths of `freqs` replace the powers of `base`.
#[allow(clippy::too_many_arguments)]
pub fn rotate_pairs(
    device: &'static Device,
    dtype: DType,
    out: &mut Buffer,
    x: (&Buffer, usize),
    strides: [usize; 2],
    (offset, positions): ((&Buffer, usize), usize),
    [rows, length, width]: [usize; 3],
    [base, mut scale]: [f32; 2],
    freqs: Option<(&Buffer, usize)>,
    traditional: bool,
) -> Result<()> {
    let n = bounded(rows, width)?;
    let half = width / 2;
    let heads = rows / length.max(1);
    if !width.is_multiple_of(2)
        || rows != heads * length
        || positions == 0
        || !heads.is_multiple_of(positions)
    {
        return Err(CudaError::InvalidArgument("invalid rotation shape".into()));
    }
    let mut dst = dense_ptr((out, 0), n, dtype.size())?;
    let steps = [length - 1, heads - 1];
    let span = steps
        .iter()
        .zip(&strides)
        .try_fold(width, |sum, (&n, &s)| sum.checked_add(n.checked_mul(s)?))
        .ok_or_else(|| CudaError::InvalidArgument("rotation strides overflow".into()))?;
    let mut src = dense_ptr(x, span, dtype.size())?;
    let [mut row, mut head] = [count(strides[0])?, count(strides[1])?];
    let mut pos = dense_ptr(offset, positions, 4)?;
    let mut sharing = count(heads / positions)?;
    let mut exponent = -base.log2() / half as f32;
    let (mut pairs, mut half, mut len) = (count(n / 2)?, count(half)?, count(length)?);
    let mut interleaved = u32::from(traditional);
    let mut freqs = freqs.map_or(Ok(0), |f| dense_ptr(f, width / 2, 4))?;
    let f = device.function(Program::Decode(dtype, "rotate_pairs"))?;
    device.launch(
        &f,
        (pairs.div_ceil(BLOCK), 1, 1),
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
            (&raw mut row).cast(),
            (&raw mut head).cast(),
            (&raw mut freqs).cast(),
            (&raw mut sharing).cast(),
        ],
    )
}

/// Heads `[batch, heads, length, width]` normalized with `norm` (weights and epsilon), if any,
/// and rotated in halves from position `first` with base `base`, or `freqs`: the bits of [`rms_norm`] and
/// [`rotate_pairs`] in one launch. `strides` are the elements between the input's rows, heads
/// and batches. `positions` (`[batch]` as i32) replace `first`.
#[allow(clippy::too_many_arguments)]
pub fn norm_rope(
    device: &'static Device,
    dtype: DType,
    (out, target): (&mut Buffer, RopeTarget),
    x: (&Buffer, usize),
    strides: [usize; 3],
    norm: Option<((&Buffer, usize), f32)>,
    [batch, heads, length, width]: [usize; 4],
    (first, base, mut scale): (i32, f32, f32),
    freqs: Option<(&Buffer, usize)>,
    positions: Option<(&Buffer, usize)>,
) -> Result<()> {
    let invalid = |why: &str| CudaError::InvalidArgument(format!("norm_rope: {why}"));
    if width == 0 || !width.is_multiple_of(64) || width > ptx::WARP_NORM {
        return Err(invalid("heads take 64, 128, 192 or 256 features"));
    }
    let blocks = bounded(batch, heads)?;
    let rows = bounded(blocks, length)?;
    bounded(rows, width)?;
    let RopeTarget { at, capacity } = target;
    if at.checked_add(length).is_none_or(|end| end > capacity) {
        return Err(invalid("the rows exceed the output"));
    }
    let whole = bounded(blocks, bounded(capacity, width)?)?;
    let at = (at * width * dtype.size()) as u64;
    let mut dst = dense_ptr((out, 0), whole, dtype.size())? + at;
    let span = [length, heads, batch]
        .iter()
        .zip(&strides)
        .try_fold(width, |sum, (&n, &s)| {
            sum.checked_add((n - 1).checked_mul(s)?)
        })
        .ok_or_else(|| invalid("the strides overflow"))?;
    let mut src = dense_ptr(x, span, dtype.size())?;
    let mut weights = match norm {
        Some((w, _)) => dense_ptr(w, width, dtype.size())?,
        None => 0,
    };
    let mut epsilon = norm.map_or(0., |(_, eps)| eps);
    let [mut row, mut head, mut sequence] =
        [count(strides[0])?, count(strides[1])?, count(strides[2])?];
    let (mut n, mut l, mut h) = (count(rows)?, count(length)?, count(heads)?);
    let (mut pitch, mut first) = (count(capacity * width)?, first);
    let mut exponent = -base.log2() / (width / 2) as f32;
    let mut freqs = freqs.map_or(Ok(0), |f| dense_ptr(f, width / 2, 4))?;
    let mut positions = positions.map_or(Ok(0), |p| dense_ptr(p, batch, 4))?;
    let f = device.function(Program::NormRope(dtype, width, norm.is_some()))?;
    device.launch(
        &f,
        (n.div_ceil(4), 1, 1),
        128,
        &mut [
            (&raw mut dst).cast(),
            (&raw mut src).cast(),
            (&raw mut weights).cast(),
            (&raw mut n).cast(),
            (&raw mut l).cast(),
            (&raw mut h).cast(),
            (&raw mut row).cast(),
            (&raw mut head).cast(),
            (&raw mut sequence).cast(),
            (&raw mut pitch).cast(),
            (&raw mut first).cast(),
            (&raw mut exponent).cast(),
            (&raw mut scale).cast(),
            (&raw mut epsilon).cast(),
            (&raw mut freqs).cast(),
            (&raw mut positions).cast(),
        ],
    )
}

/// Where [`norm_rope`] writes its rows, in `[batch, heads, capacity, width]`.
#[derive(Debug, Clone, Copy)]
pub struct RopeTarget {
    /// The first row's token.
    pub at: usize,
    /// Tokens per head.
    pub capacity: usize,
}

/// Whether [`gemm`] takes the transpose of a dense `y` `[n, k]`.
#[must_use]
pub fn takes_transposed(
    dtype: DType,
    [x, y]: [(&Buffer, usize); 2],
    (m, n, k): (usize, usize, usize),
    tf32: bool,
) -> bool {
    let full = dtype == DType::F32 && !(tf32 && m >= TENSOR_ROWS);
    let aligned = |(b, at): (&Buffer, usize)| {
        (b.device_ptr() + (at * dtype.size()) as u64).is_multiple_of(16)
    };
    (full || n.is_multiple_of(2))
        && (k * dtype.size()).is_multiple_of(16)
        && aligned(x)
        && aligned(y)
}

/// `out = x · y` for row-major `x` `[m, k]`, `y` `[k, n]` and `out` `[m, n]`, all of
/// `dtype`, each from an offset in elements. Half types sum in f32 on the tensor cores.
/// If `transposed`, `y` holds the rows of its transpose: see [`takes_transposed`].
pub fn gemm(
    device: &'static Device,
    dtype: DType,
    out: (&mut Buffer, usize),
    factors: [(&Buffer, usize); 2],
    transposed: bool,
    dims: (usize, usize, usize),
    tf32: bool,
) -> Result<()> {
    let one = Stack {
        count: 1,
        steps: [0; 2],
    };
    gemm_stack(device, dtype, out, factors, transposed, dims, tf32, one)
}

/// The products of a [`gemm_stack`].
#[derive(Debug, Clone, Copy)]
pub struct Stack {
    /// How many.
    pub count: usize,
    /// Elements from each `x` to the next, and from each `y`; zero for one that all share.
    pub steps: [usize; 2],
}

/// [`gemm`] for each of a stack of factors, with the outputs one after the other: the bits of
/// each product alone.
#[allow(clippy::too_many_arguments)]
pub fn gemm_stack(
    device: &'static Device,
    dtype: DType,
    out: (&mut Buffer, usize),
    [x, y]: [(&Buffer, usize); 2],
    transposed: bool,
    (m, n, k): (usize, usize, usize),
    tf32: bool,
    stack: Stack,
) -> Result<()> {
    if transposed && !takes_transposed(dtype, [x, y], (m, n, k), tf32) {
        return Err(CudaError::InvalidArgument("gemm: transposed factor".into()));
    }
    let Stack {
        count: items,
        steps,
    } = stack;
    let all = |one: usize, step: usize| -> Result<usize> {
        let before = items.checked_sub(1).and_then(|n| n.checked_mul(step));
        let end = before.and_then(|n| n.checked_add(one));
        bounded(end.unwrap_or(0), 1)
    };
    let (rows_out, rows_x, rows_y) = (bounded(m, n)?, bounded(m, k)?, bounded(k, n)?);
    let z = dense_ptr((&*out.0, out.1), all(rows_out, rows_out)?, dtype.size())?;
    let a = dense_ptr(x, all(rows_x, steps[0])?, dtype.size())?;
    let b = dense_ptr(y, all(rows_y, steps[1])?, dtype.size())?;
    let strides = [rows_out, steps[0], steps[1]].map(|n| (n * dtype.size()) as u64);
    let aligned = [a, b, strides[1], strides[2]]
        .iter()
        .all(|n| n.is_multiple_of(16));
    let full = dtype == DType::F32 && !(tf32 && m >= TENSOR_ROWS);
    let info = device.info();
    // A stack fills the processors as one large product does.
    let processors = info.multiprocessors.div_ceil(count(items)?);
    let vector = sgemm::vector_blocks(m, n, k, info.compute_capability)
        .filter(|_| full && aligned && !transposed);
    let (program, [across, down, stripes], threads) = if let Some((across, rows)) = vector {
        let kernel = &*sgemm::VECTOR;
        let program = Program::Static(Code(&kernel.ptx), &kernel.name);
        (program, [across, rows, 1], 32)
    } else {
        let tile = match full {
            true => gemm::Tile::exact(m, n, processors),
            false => gemm::Tile::new(dtype, m, n, processors),
        };
        let chunk = 16 / dtype.size();
        let right = match transposed {
            true => gemm::Right::Transposed,
            false => gemm::Right::Dense {
                chunked: aligned && n.is_multiple_of(chunk) && k.is_multiple_of(chunk),
            },
        };
        let program = match full {
            true => Program::Sgemm(tile, right),
            false => Program::Gemm(dtype, tile, right),
        };
        let [across, down, stripes] = tile.grid(m, n);
        let grid = [count(across)?, count(down)?, count(stripes)?];
        (program, grid, count(tile.threads())?)
    };
    let function = device.function(program)?;
    let [mut rows, mut cols, mut depth] = [count(m)?, count(n)?, count(k)?];
    let [mut step_x, mut step_y] = [count(steps[0])?, count(steps[1])?];
    let mut stripes = stripes;
    let most = (MOST_LAYERS / stripes).max(1) as usize;
    for first in (0..items).step_by(most) {
        let layers = count(most.min(items - first))? * stripes;
        let [mut z, mut a, mut b] =
            [(z, strides[0]), (a, strides[1]), (b, strides[2])].map(|(p, s)| p + first as u64 * s);
        let mut args = [
            (&raw mut z).cast(),
            (&raw mut a).cast(),
            (&raw mut b).cast(),
            (&raw mut rows).cast(),
            (&raw mut cols).cast(),
            (&raw mut depth).cast(),
            (&raw mut stripes).cast(),
            (&raw mut step_x).cast(),
            (&raw mut step_y).cast(),
        ];
        let used = match vector {
            // This kernel takes columns, depth and rows, and has one stripe.
            Some(_) => {
                args[3..6].rotate_left(1);
                args[6..].rotate_left(1);
                8
            }
            None => 9,
        };
        device.launch(
            &function,
            (across, down, layers),
            threads,
            &mut args[..used],
        )?;
    }
    Ok(())
}
