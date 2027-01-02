//! The one attention router: [`plan`] decides, from shapes, dtype, options and the GPU's
//! class only, which kernel family an attention call runs, how the vector kernels split
//! their keys, how a score-byte cap is honoured, and the scratch memory the call holds.
//! The attention op, the GPU encoder and the public [`crate::fast::plan_attention`] all
//! use it; there is no other routing code.

use smallvec::SmallVec;

use crate::{DType, Error, Result};

/// Where the call runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Target {
    /// No fused kernel: the composition.
    Cpu,
    #[cfg(any(test, all(feature = "cuda", target_os = "linux")))]
    Cuda,
    /// A Metal GPU of this class letter (`'g'` when unknown).
    Gpu {
        /// MLX's class letter (`d`, `s`, `g`, …).
        class: char,
    },
}

/// The mask, as far as routing is concerned.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum MaskKind {
    None,
    Causal,
    /// A boolean or additive mask array.
    Array,
}

/// Everything routing depends on (a pure function of it and the GPU's pipelines).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct RouteKey {
    pub(crate) b: usize,
    pub(crate) hq: usize,
    pub(crate) hkv: usize,
    pub(crate) lq: usize,
    pub(crate) lk: usize,
    pub(crate) d: usize,
    pub(crate) dv: usize,
    pub(crate) dtype: DType,
    pub(crate) mask: MaskKind,
    /// A boolean mask array (else additive), when `mask` is `Array`.
    pub(crate) bool_mask: bool,
    pub(crate) sinks: bool,
    pub(crate) window: Option<usize>,
    pub(crate) cap: Option<usize>,
    pub(crate) target: Target,
}

/// How one dispatch group of vector attention runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum GroupKind {
    /// MLX's vector kernel: `passes` 1 or 2, `blocks` key partitions of the first of two
    /// passes, the decode-only GQA kernel, or the one-key-per-step (`_tk1`) variant.
    Vector {
        passes: u8,
        blocks: usize,
        gqa_kernel: bool,
        tk1: bool,
    },
    /// One row through the composition (a row no vector kernel covers).
    Composed,
}

/// Consecutive query rows run as one dispatch over the first `keys` keys.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Group {
    pub(crate) start: usize,
    pub(crate) end: usize,
    pub(crate) keys: usize,
    pub(crate) kind: GroupKind,
}

/// The routing decision.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Route {
    /// Up to 8 queries: the vector kernels, one dispatch per group (the serial rule).
    Vector(SmallVec<[Group; 2]>),
    /// MLX's tiled (steel) attention kernel.
    Tiled,
    /// The composition, in blocks of `rows` queries (`rows == lq`: one block).
    Composed { rows: usize },
    /// MLX's blocked head-512 prefill: the composition in blocks of `rows` queries, each
    /// over the keys its rows see (as `Composed`, chosen by MLX's rule).
    Blocked { rows: usize },
}

/// A plan: the route and its memory.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Plan {
    pub(crate) route: Route,
    /// Bytes held beyond inputs and output (one block's, when blocked).
    pub(crate) scratch: usize,
    /// The largest single score-sized intermediate.
    pub(crate) max_intermediate: usize,
    /// The cap changed the decision.
    pub(crate) capped: bool,
}

/// Whether MLX's vector attention takes two passes over `lk` keys on a GPU of `class`.
pub(crate) fn vector_two_pass(class: char, lk: usize, grouped: bool) -> bool {
    (matches!(class, 'd' | 's') && lk >= 1024) || (grouped && lk >= 4096)
}

/// MLX's key partitions (blocks) for the first of two passes, by GPU class, keys and
/// SIMD-groups per threadgroup (`n_simds`, query heads per key head times queries).
pub(crate) fn vector_blocks(class: char, lk: usize, n_simds: usize) -> usize {
    match class {
        's' if lk > 1024 && n_simds > 4 => match lk {
            ..=8192 => 128,
            8193..=32768 => 256,
            32769..=65536 => 512,
            _ => 1024,
        },
        's' => 64,
        'd' if n_simds <= 2 && lk > 8192 => 256,
        'd' if n_simds >= 6 && lk >= 65536 => 1024,
        'd' if n_simds >= 6 && lk >= 16384 => 512,
        'd' => 128,
        _ if n_simds >= 4 => 64,
        _ => 32,
    }
}

/// Whether the vector kernels cover these head sizes.
pub(crate) fn vector_head(d: usize, dv: usize) -> bool {
    (d == dv && matches!(d, 64 | 96 | 128 | 256 | 512))
        || (d, dv) == (192, 128)
        || (d, dv) == (96, 64)
}

/// Whether the tiled kernel covers these head sizes.
pub(crate) fn tiled_head(d: usize, dv: usize) -> bool {
    (d == dv && matches!(d, 32 | 64 | 72 | 80 | 96 | 128 | 192 | 256)) || (d, dv) == (96, 64)
}

/// Whether the two-pass kernel has a one-key-per-step (`_tk1`) variant for these types.
pub(crate) fn tk1_variant(dtype: DType, d: usize, dv: usize) -> bool {
    (d == 512 && dv == 512)
        || (dtype == DType::BF16 && d == 256 && dv == 256)
        || (dtype == DType::F32 && d == dv && (d == 192 || d == 256))
}

/// Whether one key per step is the faster first pass. Its bits are MLX's (the four-key
/// prefetch only issues loads early), but at head 512, and at head 256 in float32, the
/// prefetched keys and values spill registers: one key per step takes 0.15–0.57× the time.
fn tk1_faster(dtype: DType, d: usize) -> bool {
    d == 512 || (dtype == DType::F32 && d == 256)
}

/// Whether the four-keys-per-step first pass cannot launch `gqa` query heads per
/// threadgroup, so one key per step is the only vector kernel.
fn tk1_needed(key: &RouteKey, blocks: usize) -> bool {
    32 * (key.hq / key.hkv) > threads(key, blocks, false)
}

/// The configuration of one query row over `lk` keys run alone (MLX's one-query rule), or
/// `None` when no vector kernel covers it.
fn one_row(key: &RouteKey, class: char, lk: usize) -> Option<GroupKind> {
    let (d, dv) = (key.d, key.dv);
    let gqa = key.hq / key.hkv;
    let array_mask = key.mask == MaskKind::Array;
    let d512 = d != 512 || (gqa == 8 && !array_mask && lk >= 1024);
    if !(vector_head(d, dv) && lk >= 1 && gqa <= 32 && d512) {
        return None;
    }
    // A window bounds the keys a row reads; the partitions follow those, not the cache.
    let lk = key.window.map_or(lk, |w| lk.min(w));
    if !vector_two_pass(class, lk, key.hkv < key.hq) {
        return Some(GroupKind::Vector {
            passes: 1,
            blocks: 1,
            gqa_kernel: false,
            tk1: false,
        });
    }
    let blocks = vector_blocks(class, lk, gqa);
    let gqa_kernel = !array_mask
        && !key.sinks
        && key.window.is_none()
        && d == dv
        && lk >= 8192
        && ((gqa == 8 && (d == 64 || d == 128)) || ((gqa == 12 || gqa == 16) && d == 128));
    let tk1 = !gqa_kernel
        && tk1_variant(key.dtype, d, dv)
        && (tk1_faster(key.dtype, d) || tk1_needed(key, blocks));
    Some(GroupKind::Vector {
        passes: 2,
        blocks,
        gqa_kernel,
        tk1,
    })
}

/// Threads per threadgroup the four-keys-per-step first pass allows, with the function
/// constants of a dispatch over several rows (`causal_rows`) or one.
fn threads(key: &RouteKey, blocks: usize, causal_rows: bool) -> usize {
    let array_mask = key.mask == MaskKind::Array;
    crate::gpu::vector_threads(
        key.dtype,
        key.d,
        key.dv,
        crate::gpu::VectorFlags {
            has_mask: array_mask,
            causal: causal_rows && key.mask == MaskKind::Causal,
            bool_mask: array_mask && key.bool_mask,
            float_mask: array_mask && !key.bool_mask,
            sinks: key.sinks,
            window: key.window.is_some(),
        },
        blocks,
    )
}

/// Whether `rows` rows of configuration `kind` fit one dispatch.
fn fits(key: &RouteKey, kind: GroupKind, rows: usize) -> bool {
    match kind {
        GroupKind::Composed => rows == 1,
        GroupKind::Vector { passes: 1, .. } => true,
        GroupKind::Vector {
            gqa_kernel,
            tk1,
            blocks,
            ..
        } => {
            if rows == 1 {
                return true;
            }
            !gqa_kernel
                && !tk1
                && key.d != 512
                && 32 * (key.hq / key.hkv) * rows <= threads(key, blocks, true)
        }
    }
}

/// The vector schedule (the serial rule): each row's configuration is the one-query rule
/// at its key count (its causal prefix under a causal mask), and consecutive rows with
/// equal configurations share a dispatch. `None` when no row has a vector kernel.
fn vector_schedule(key: &RouteKey, class: char) -> Option<SmallVec<[Group; 2]>> {
    let (lq, lk) = (key.lq, key.lk);
    if lq > lk || !vector_head(key.d, key.dv) {
        return None;
    }
    let keys = |row: usize| match key.mask {
        MaskKind::Causal => lk - (lq - 1 - row),
        _ => lk,
    };
    let kinds: SmallVec<[Option<GroupKind>; 8]> =
        (0..lq).map(|row| one_row(key, class, keys(row))).collect();
    if kinds.iter().all(Option::is_none) {
        return None;
    }
    // Rows that each need the one-key-per-step variant run one dispatch apiece, several
    // times slower than the composition MLX picks when the rows do not fit one vector
    // threadgroup (`Lq · gqa > 32`): those calls keep the composition (no serial rule).
    let gqa = key.hq / key.hkv;
    let needed = |k: &Option<GroupKind>| matches!(k, Some(GroupKind::Vector { tk1: true, blocks, .. }) if tk1_needed(key, *blocks));
    if lq > 1 && lq * gqa > 32 && kinds.iter().any(needed) {
        return None;
    }
    let mut groups: SmallVec<[Group; 2]> = SmallVec::new();
    for (row, kind) in kinds.into_iter().enumerate() {
        let kind = kind.unwrap_or(GroupKind::Composed);
        if let Some(last) = groups.last_mut()
            && last.kind == kind
            && fits(key, kind, last.end - last.start + 1)
        {
            last.end = row + 1;
            last.keys = keys(row);
            continue;
        }
        groups.push(Group {
            start: row,
            end: row + 1,
            keys: keys(row),
            kind,
        });
    }
    Some(groups)
}

/// Whether the uncapped tiled kernel runs for more than 8 queries: MLX's `use_fallback`
/// (head sizes 192 and 256 compose, except causal self-attention of 2,048 queries or more
/// in half precision), and the tiled kernel wherever the scores would exceed 8 GiB, where
/// MLX's composition swaps beside a large model (Qwen3.6-35B-A3B over 262K tokens: 44 GB
/// on a 48 GB Mac). The bound is fixed, so results do not depend on the machine.
fn tiled_uncapped(key: &RouteKey) -> bool {
    let (lq, lk) = (key.lq, key.lk);
    let scores = key.b * key.hq * lq * lk * key.dtype.size();
    let huge = scores > 8 << 30;
    let self_attention =
        key.dtype != DType::F32 && key.mask == MaskKind::Causal && lq >= 2048 && lq == lk;
    match key.d {
        192 => huge,
        256 => huge || self_attention,
        _ => true,
    }
}

/// Whether a windowed call takes the tiled kernel where MLX's rule (for the equivalent
/// array mask) composes: head sizes 192 and 256 with keys beyond the queries' windows,
/// which the tiled kernel skips (a nuvec extension; the composition reads the window's
/// keys only too, so the kernel wins where it avoids the scores' memory).
fn windowed_tiled(key: &RouteKey) -> bool {
    match key.window {
        Some(w) => matches!(key.d, 192 | 256) && key.lk > w + key.lq,
        None => false,
    }
}

/// Query rows per block of MLX's blocked head-512 prefill.
const BLOCKED_ROWS: usize = 256;

/// MLX's `use_blocked_d512`: long causal self-attention at head size 512 in half
/// precision, without an array mask or sinks (a window narrows each block's keys). MLX
/// runs its split-D tiled kernel on NAX GPUs instead; nuvec blocks there too.
fn blocked_d512(key: &RouteKey) -> bool {
    matches!(key.dtype, DType::F16 | DType::BF16)
        && key.d == 512
        && key.dv == 512
        && key.lq >= 1024
        && key.lq <= key.lk
        && key.mask == MaskKind::Causal
        && !key.sinks
}

/// The blocked path's rows: 256, halved (down to 32) until a block's scores fit the cap;
/// `None` when even 32 rows do not (the capped composition decides then).
fn blocked_rows(key: &RouteKey) -> Option<usize> {
    let mut rows = BLOCKED_ROWS;
    while key
        .cap
        .is_some_and(|cap| block_intermediate(key, rows) > cap)
    {
        if rows == 32 {
            return None;
        }
        rows /= 2;
    }
    Some(rows)
}

/// Bytes per element of the largest score-sized intermediate (float32 with sinks).
fn score_size(key: &RouteKey) -> usize {
    if key.sinks || key.dtype == DType::F32 {
        4
    } else {
        key.dtype.size()
    }
}

/// Keys one block of `rows` queries reads.
fn block_keys(key: &RouteKey, rows: usize) -> usize {
    match key.window {
        Some(w) => key.lk.min(w.saturating_add(rows - 1)),
        None => key.lk,
    }
}

/// The largest score-sized intermediate of a block of `rows` queries.
fn block_intermediate(key: &RouteKey, rows: usize) -> usize {
    key.b
        .saturating_mul(key.hq)
        .saturating_mul(rows)
        .saturating_mul(block_keys(key, rows))
        .saturating_mul(score_size(key))
}

/// Peak scratch for one block of queries, including the graph-built mask.
fn composed_scratch(key: &RouteKey, rows: usize) -> usize {
    let s = key.dtype.size();
    let l = block_keys(key, rows);
    let n = key
        .b
        .saturating_mul(key.hq)
        .saturating_mul(rows)
        .saturating_mul(l);
    let scaled_q = key.b * key.hq * rows * key.d * s;
    // Float32 scores are their own float32 copy; narrower ones gain one. In blocks below
    // the GPU's early-release size (16 MiB: smaller intermediates return when their
    // command buffer is committed), the sink softmax's float32 steps can coexist: three.
    let f32_scores = n.saturating_mul(4);
    let blocked = rows < key.lq;
    let sinks = match key.sinks && key.dtype != DType::F32 {
        false => 0,
        true if blocked && f32_scores < 16 << 20 => f32_scores.saturating_mul(3),
        true => f32_scores,
    };
    let mask = match (key.mask, key.window) {
        (_, Some(_)) => 3 * rows * l + 4 * (rows + l),
        (MaskKind::Causal, None) => rows * l + 4 * (rows + l),
        (MaskKind::Array, None) if !key.sinks => {
            // An additive mask first builds one visibility bit (a byte) per score.
            // Both encodings keep one byte per query row while normalizing.
            let live_rows = key.b * key.hq * rows;
            if key.bool_mask {
                live_rows
            } else {
                n.saturating_add(live_rows)
            }
        }
        _ => 0,
    };
    let scores = n.saturating_mul(s);
    // Small score blocks can retain the scaled queries until command buffer
    // commit, even if the subsequent float32 sink copy triggers early release.
    let workspace = if blocked && scores < 16 << 20 {
        scaled_q.saturating_add(sinks)
    } else {
        scaled_q.max(sinks)
    };
    workspace.saturating_add(scores).saturating_add(mask)
}

/// The blocked composition's scratch: one block's, plus the output's bytes (the blocks'
/// results, held until they are concatenated; an upper bound).
fn blocked_scratch(key: &RouteKey, rows: usize) -> usize {
    let blocked = rows < key.lq;
    let outputs = key.b * key.hq * key.lq * key.dv * key.dtype.size();
    composed_scratch(key, rows).saturating_add(if blocked { outputs } else { 0 })
}

/// The vector schedule's scratch: one group's two-pass partial results (groups run one
/// after another), and the gathered queries and per-group outputs when the rows run in
/// several dispatches.
fn vector_scratch(key: &RouteKey, groups: &[Group]) -> usize {
    let s = key.dtype.size();
    let mut bytes = 0usize;
    for g in groups {
        let rows = g.end - g.start;
        let group = match g.kind {
            GroupKind::Vector {
                passes: 2, blocks, ..
            } => key.b * key.hq * rows * blocks * (key.dv * s + 8),
            GroupKind::Composed => {
                let one = RouteKey {
                    lq: 1,
                    lk: g.keys,
                    mask: MaskKind::None,
                    ..*key
                };
                composed_scratch(&one, 1)
            }
            GroupKind::Vector { .. } => 0,
        };
        bytes = bytes.max(group);
    }
    if groups.len() > 1 {
        bytes += key.b * key.hq * key.lq * (key.d + key.dv) * s;
    }
    bytes
}

/// The benchmarking override of the capped choice (`NUVEC_ATTENTION_CAPPED_KERNEL` set
/// to `tiled` or `blocks`, read once), which the capped routing table is measured with.
fn capped_override() -> Option<bool> {
    static CHOICE: std::sync::LazyLock<Option<bool>> = std::sync::LazyLock::new(|| {
        match std::env::var("NUVEC_ATTENTION_CAPPED_KERNEL").as_deref() {
            Ok("tiled") => Some(true),
            Ok("blocks") => Some(false),
            _ => None,
        }
    });
    *CHOICE
}

/// Under a cap, whether the tiled kernel (else the composition in query blocks of
/// `rows`) runs, for a shape both serve.
fn capped_tiled(_key: &RouteKey, rows: usize) -> bool {
    if let Some(tiled) = capped_override() {
        return tiled;
    }
    // Measured on an M4 Pro (`just bench-attention-route`; head size 256, 16 query and 2
    // key heads, 512 MiB cap, half precision): the composition in blocks of 512 rows over
    // 32K keys takes 94 ms against the tiled kernel's 104 (1,024 queries) and 185 against
    // 204 (2,048); blocks of 256 rows (float32) 124 against 131; at 128–171 rows both tie;
    // blocks of 114 rows over 131K keys take 157 ms against 148, of 57 rows over 262K keys
    // 357 against 299. Smaller blocks re-read the keys more often.
    rows < 192
}

/// The plan of `key`.
pub(crate) fn plan(key: &RouteKey) -> Result<Plan> {
    if key.cap == Some(0) {
        return Err(Error::InvalidArgument(
            "scaled_dot_product_attention: max_score_bytes must be positive".into(),
        ));
    }
    if key.window.is_some() && key.mask != MaskKind::Causal {
        return Err(Error::InvalidArgument(
            "scaled_dot_product_attention: a window needs the causal mask".into(),
        ));
    }
    if key.window == Some(0) {
        return Err(Error::InvalidArgument(
            "scaled_dot_product_attention: the window must be at least 1".into(),
        ));
    }
    let composed = |rows: usize, capped: bool| Plan {
        route: Route::Composed { rows },
        scratch: blocked_scratch(key, rows),
        max_intermediate: block_intermediate(key, rows),
        capped,
    };
    if key.lq == 0 || key.lk == 0 {
        return Ok(Plan {
            route: Route::Composed { rows: key.lq },
            scratch: 0,
            max_intermediate: 0,
            capped: false,
        });
    }
    let class = match key.target {
        Target::Gpu { class } => Some(class),
        Target::Cpu => None,
        #[cfg(any(test, all(feature = "cuda", target_os = "linux")))]
        Target::Cuda => {
            let shapes = [
                &[key.b, key.hq, key.lq, key.d],
                &[key.b, key.hkv, key.lk, key.d],
                &[key.b, key.hkv, key.lk, key.dv],
            ];
            let causal = key.mask == MaskKind::Causal;
            let covered = causal || key.mask == MaskKind::None && key.window.is_none();
            // A thread has too few registers for the tensor cores' halves of a float32 head this
            // wide, and the kernel for a few queries reads all keys for each.
            let wide = key.dtype == DType::F32 && key.d > 128 && key.lq > 8;
            if wide && key.cap.is_none() {
                return plan(&RouteKey {
                    cap: Some(WIDE_SCORES),
                    ..*key
                });
            }
            if covered && !wide && cuda_kernel(key.dtype, shapes, causal) {
                return Ok(Plan {
                    route: Route::Tiled,
                    scratch: 0,
                    max_intermediate: 0,
                    capped: false,
                });
            }
            None
        }
    };
    if let Some(class) = class
        && key.lq <= 8
        && let Some(groups) = vector_schedule(key, class)
    {
        let scratch = vector_scratch(key, &groups);
        return Ok(Plan {
            route: Route::Vector(groups),
            scratch,
            max_intermediate: 0,
            capped: false,
        });
    }
    if class.is_some()
        && blocked_d512(key)
        && let Some(rows) = blocked_rows(key)
    {
        return Ok(Plan {
            route: Route::Blocked { rows },
            scratch: blocked_scratch(key, rows),
            max_intermediate: block_intermediate(key, rows),
            capped: rows < BLOCKED_ROWS,
        });
    }
    let tiled_ok = class.is_some()
        && tiled_head(key.d, key.dv)
        && (key.mask != MaskKind::Causal || key.lq <= key.lk);
    let tiled = |capped: bool| Plan {
        route: Route::Tiled,
        scratch: 0,
        max_intermediate: 0,
        capped,
    };
    // (The benchmarking override `blocks` measures the composition under a cap even where
    // the tiled kernel would run uncapped.)
    let forced_blocks = key.cap.is_some() && capped_override() == Some(false);
    if tiled_ok && key.lq > 8 && (tiled_uncapped(key) || windowed_tiled(key)) && !forced_blocks {
        return Ok(tiled(false));
    }
    let Some(cap) = key.cap else {
        return Ok(composed(key.lq, false));
    };
    if block_intermediate(key, key.lq) <= cap {
        return Ok(composed(key.lq, false));
    }
    // The most rows per block within the cap (the intermediate grows with the rows).
    let (mut lo, mut hi) = (0usize, key.lq);
    while lo < hi {
        let mid = (lo + hi).div_ceil(2);
        if block_intermediate(key, mid) <= cap {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    let rows_max = lo;
    if rows_max == 0 {
        if tiled_ok {
            return Ok(tiled(true));
        }
        return Err(Error::InvalidArgument(format!(
            "scaled_dot_product_attention: max_score_bytes {cap} is below one query row: \
             needs at least {} bytes",
            block_intermediate(key, 1)
        )));
    }
    let blocks = key.lq.div_ceil(rows_max);
    let rows = key.lq.div_ceil(blocks);
    if tiled_ok && capped_tiled(key, rows) {
        return Ok(tiled(true));
    }
    Ok(composed(rows, true))
}

/// Most bytes of scores at once of composed float32 attention over wide heads on CUDA.
#[cfg(any(test, all(feature = "cuda", target_os = "linux")))]
const WIDE_SCORES: usize = 256 << 20;

/// Whether CUDA's attention kernels take `(q, k, v)` of these shapes, without a mask or causal.
#[cfg(any(test, all(feature = "cuda", target_os = "linux")))]
pub(crate) fn cuda_kernel<S: AsRef<[usize]> + ?Sized>(
    dtype: DType,
    [q, k, v]: [&S; 3],
    causal: bool,
) -> bool {
    let (&[b, hq, lq, d], &[_, hkv, lk, _], &[.., dv]) = (q.as_ref(), k.as_ref(), v.as_ref())
    else {
        return false;
    };
    // The kernels index with 32 bits.
    let fits = |heads: usize, len: usize| {
        b.saturating_mul(heads).saturating_mul(len) <= i32::MAX as usize / d
    };
    matches!(dtype, DType::F32 | DType::F16 | DType::BF16)
        && matches!(d, 64 | 128 | 256)
        && dv == d
        && hkv > 0
        && hq.is_multiple_of(hkv)
        && lk > 0
        && !(causal && lq > lk)
        && fits(hq, lq)
        && fits(hkv, lk)
}

#[test]
fn cuda_attention_plan() {
    let key = RouteKey {
        b: 4,
        hq: 12,
        hkv: 12,
        lq: 53,
        lk: 53,
        d: 64,
        dv: 64,
        dtype: DType::F32,
        mask: MaskKind::None,
        bool_mask: false,
        sinks: false,
        window: None,
        cap: None,
        target: Target::Cuda,
    };
    let p = plan(&key).unwrap();
    assert_eq!(p.route, Route::Tiled);
    assert_eq!((p.max_intermediate, p.scratch), (0, 0));
    for d in [64, 128, 256] {
        let grouped = RouteKey {
            d,
            dv: d,
            hkv: 3,
            lk: 127,
            dtype: DType::F16,
            mask: MaskKind::Causal,
            ..key
        };
        assert_eq!(plan(&grouped).unwrap().route, Route::Tiled);
    }
    for composed in [
        RouteKey { d: 32, ..key },
        RouteKey { dv: 32, ..key },
        RouteKey { hkv: 5, ..key },
        RouteKey {
            mask: MaskKind::Array,
            ..key
        },
        RouteKey {
            mask: MaskKind::Causal,
            lk: 52,
            ..key
        },
        RouteKey {
            lk: usize::MAX,
            ..key
        },
    ] {
        let route = plan(&composed).unwrap().route;
        assert_eq!(route, Route::Composed { rows: 53 });
    }
    let wide = RouteKey {
        d: 256,
        dv: 256,
        lq: 512,
        lk: 8192,
        mask: MaskKind::Causal,
        ..key
    };
    let p = plan(&wide).unwrap();
    assert!(matches!(p.route, Route::Composed { rows } if rows < 512));
    assert!(p.max_intermediate <= WIDE_SCORES);
    for kernel in [
        RouteKey { lq: 8, ..wide },
        RouteKey {
            dtype: DType::BF16,
            ..wide
        },
    ] {
        assert_eq!(plan(&kernel).unwrap().route, Route::Tiled);
    }
    let windowed = RouteKey {
        sinks: true,
        window: Some(16),
        mask: MaskKind::Causal,
        ..key
    };
    assert_eq!(plan(&windowed).unwrap().route, Route::Tiled);
}
