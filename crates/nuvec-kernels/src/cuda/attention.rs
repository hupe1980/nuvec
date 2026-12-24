//! Online softmax attention for prefill and single-token decoding.
//!
//! All kernels share one ABI: `[B, H, L, D]` queries, `[B, KV, pitch, D]` keys and values, and
//! `[B, L, H, D]` physical output, which tiled attention exposes as `[B, H, L, D]`. The
//! arithmetic is f32. Half storage widens on load and rounds on store.
//!
//! `sinks`, if any, holds one more score per query head, whose value is zero. Of the keys a
//! query sees, `window` keeps the last ones.

use super::ptx::{Builder, DType, Kernel};

const PARAMS: [&str; 14] = [
    ".param .u64 dst",
    ".param .u64 queries",
    ".param .u64 keys",
    ".param .u64 vals",
    ".param .u32 rows",
    ".param .u32 nq",
    ".param .u32 nk",
    ".param .u32 nh",
    ".param .u32 group_size",
    ".param .u32 causal",
    ".param .f32 factor",
    ".param .u32 pitch",
    ".param .u32 window",
    ".param .u64 sinks",
];

/// What [`paged_attention`] takes after [`PARAMS`].
const PAGES: [&str; 5] = [
    ".param .u64 tables",
    ".param .u64 lengths",
    ".param .u32 columns",
    ".param .u32 shift",
    ".param .u32 blocks",
];

fn param(b: &mut Builder, name: &str) -> String {
    let r = b.r();
    b.i(format!("ld.param.u32 {r}, [{name}]"));
    r
}

fn pointer(b: &mut Builder, name: &str) -> String {
    let r = b.rd();
    b.i(format!("ld.param.u64 {r}, [{name}]"));
    r
}

fn float(b: &mut Builder, bits: &str) -> String {
    let f = b.f();
    b.i(format!("mov.f32 {f}, {bits}"));
    f
}

/// `f = f op f'` over the lanes `distances` apart, among the lanes of `mask`.
fn reduce(b: &mut Builder, op: &str, f: &str, distances: &[u32], mask: &str) {
    for distance in distances {
        let other = b.f();
        b.i(format!(
            "shfl.sync.bfly.b32 {other}, {f}, {distance}, 31, {mask}"
        ));
        b.i(format!("{op} {f}, {f}, {other}"));
    }
}

/// The running maximum, `lowest` or the sink's score in powers of two, for query head `h`.
/// `present` is set with sinks.
fn first_peak(b: &mut Builder, dtype: DType, h: &str, lowest: &str) -> (String, String) {
    let peak = float(b, lowest);
    let (present, skip) = (b.p(), b.label());
    let sinks = pointer(b, "sinks");
    b.i(format!("setp.ne.u64 {present}, {sinks}, 0"));
    b.i(format!("@!{present} bra {skip}"));
    let at = b.address(&sinks, h, dtype.size());
    let sink = b.load(dtype, &at);
    b.i(format!("mul.rn.f32 {peak}, {sink}, 0f3FB8AA3B"));
    b.at(&skip);
    (peak, present)
}

/// One warp per query for heads of `width` 64, 128 or 256. The maximum, denominator and score
/// are the same in all lanes, so a row's bits do not depend on the other rows.
pub fn attention(dtype: DType, width: usize) -> Kernel {
    row_attention(dtype, width, false, false)
}

/// One 256-thread block per query. Each group of eight lanes takes every 32nd key. `width` is
/// 64 or 128.
pub fn decode_attention(dtype: DType, width: usize) -> Kernel {
    row_attention(dtype, width, true, false)
}

/// [`decode_attention`] (heads of 256: [`attention`]) over keys and values in blocks
/// `[blocks, KV, pitch, D]`, into `[B, H, L, D]`. Position `i` of a sequence is in block
/// `tables[b, i >> shift]`, and `lengths` holds the positions its last query sees. `nk` is what a
/// row of `columns` table entries can hold. Entries and lengths outside the cache are clamped.
/// Without keys the result is zero.
pub fn paged_attention(dtype: DType, width: usize) -> Kernel {
    row_attention(dtype, width, width <= 128, true)
}

/// The block tables' registers.
struct Pages {
    row: String,
    last_column: String,
    last_block: String,
    shift: String,
    within: String,
    kv_heads: String,
    kv_head: String,
}

impl Pages {
    fn new(b: &mut Builder, [batch, h, nh, ratio, pitch]: [&str; 5]) -> Self {
        let [columns, shift, blocks] = ["columns", "shift", "blocks"].map(|p| param(b, p));
        let tables = pointer(b, "tables");
        let (at, within, kv_heads, kv_head) = (b.rd(), b.r(), b.r(), b.r());
        b.i(format!("mul.wide.u32 {at}, {batch}, {columns}"));
        b.i(format!("shl.b64 {at}, {at}, 2"));
        b.i(format!("add.s64 {at}, {tables}, {at}"));
        b.i(format!("sub.u32 {columns}, {columns}, 1"));
        b.i(format!("sub.u32 {blocks}, {blocks}, 1"));
        b.i(format!("sub.u32 {within}, {pitch}, 1"));
        b.i(format!("div.u32 {kv_heads}, {nh}, {ratio}"));
        b.i(format!("div.u32 {kv_head}, {h}, {ratio}"));
        Self {
            row: at,
            last_column: columns,
            last_block: blocks,
            shift,
            within,
            kv_heads,
            kv_head,
        }
    }

    /// Loads the table entry of position `j` into `entry`.
    fn fetch(&self, b: &mut Builder, entry: &str, j: &str) {
        let column = b.r();
        b.i(format!("shr.u32 {column}, {j}, {}", self.shift));
        b.i(format!("min.u32 {column}, {column}, {}", self.last_column));
        let at = b.address(&self.row, &column, 4);
        b.i(format!("ld.global.s32 {entry}, [{at}]"));
    }

    /// The token slot of position `j`, whose table entry is `entry`.
    fn slot(&self, b: &mut Builder, entry: &str, j: &str) -> String {
        let (slot, within) = (b.r(), b.r());
        b.i(format!("max.s32 {slot}, {entry}, 0"));
        b.i(format!("min.s32 {slot}, {slot}, {}", self.last_block));
        b.i(format!(
            "mad.lo.u32 {slot}, {slot}, {}, {}",
            self.kv_heads, self.kv_head
        ));
        b.i(format!("shl.b32 {slot}, {slot}, {}", self.shift));
        b.i(format!("and.b32 {within}, {j}, {}", self.within));
        b.i(format!("add.u32 {slot}, {slot}, {within}"));
        slot
    }
}

fn row_attention(dtype: DType, width: usize, split: bool, paged: bool) -> Kernel {
    let kind = match (paged, split) {
        (true, _) => "paged_attention",
        (_, true) => "decode_attention",
        _ => "attention",
    };
    let name = format!("{kind}_{}_{width}", dtype.name());
    let size = dtype.size();
    // A lane holds `blocks` runs of `run` consecutive features.
    let (lanes, distances): (usize, &[u32]) = if split {
        (8, &[4, 2, 1])
    } else {
        (32, &[16, 8, 4, 2, 1])
    };
    let run = (width / lanes).min(4);
    let blocks = width / lanes / run;
    let mut b = Builder::default();
    let b = &mut b;
    let (tid, row, lane, group, t) = (b.r(), b.r(), b.r(), b.r(), b.r());
    let (stop, done) = (b.p(), b.label());
    b.i(format!("mov.u32 {tid}, %tid.x"));
    b.i(format!("mov.u32 {row}, %ctaid.x"));
    b.i(format!("mov.u32 {group}, 0"));
    if split {
        b.i(format!("shr.u32 {group}, {tid}, 3"));
    } else {
        b.i(format!("shr.u32 {t}, {tid}, 5"));
        b.i(format!("mad.lo.u32 {row}, {row}, 4, {t}"));
        let rows = param(b, "rows");
        b.i(format!("setp.ge.u32 {stop}, {row}, {rows}"));
        b.i(format!("@{stop} bra {done}"));
    }
    b.i(format!("and.b32 {lane}, {tid}, {}", lanes - 1));
    let [nq, nk, nh, ratio, causal, pitch, window] =
        ["nq", "nk", "nh", "group_size", "causal", "pitch", "window"].map(|p| param(b, p));
    let [dst, q, k, v] = ["dst", "queries", "keys", "vals"].map(|p| pointer(b, p));
    let scale = b.f();
    b.i(format!("ld.param.f32 {scale}, [factor]"));
    // Scores in powers of two.
    b.i(format!("mul.rn.f32 {scale}, {scale}, 0f3FB8AA3B"));
    let (head, position) = (b.r(), b.r());
    b.i(format!("div.u32 {head}, {row}, {nq}"));
    b.i(format!("rem.u32 {position}, {row}, {nq}"));
    b.i(format!("mul.lo.u32 {t}, {row}, {width}"));
    b.i(format!("mad.lo.u32 {t}, {lane}, {run}, {t}"));
    let at = b.address(&q, &t, size);
    let load = |b: &mut Builder, at: &str| -> Vec<String> {
        (0..blocks)
            .flat_map(|i| b.load_run(dtype, at, i * lanes * run * size, run))
            .collect()
    };
    let query = load(b, &at);
    for f in &query {
        b.i(format!("mul.rn.f32 {f}, {f}, {scale}"));
    }
    let (batch, h) = (b.r(), b.r());
    b.i(format!("div.u32 {batch}, {head}, {nh}"));
    b.i(format!("rem.u32 {h}, {head}, {nh}"));
    b.i(format!("mad.lo.u32 {t}, {batch}, {nq}, {position}"));
    b.i(format!("mad.lo.u32 {t}, {t}, {nh}, {h}"));
    if paged {
        b.i(format!("mov.u32 {t}, {row}"));
    }
    b.i(format!("mul.lo.u32 {t}, {t}, {width}"));
    if !split {
        b.i(format!("mad.lo.u32 {t}, {lane}, {run}, {t}"));
    }
    let out = b.address(&dst, &t, size);
    let pages = paged.then(|| Pages::new(b, [&batch, &h, &nh, &ratio, &pitch]));
    // Contiguous query heads share one KV head, also across batch boundaries.
    b.i(format!("div.u32 {head}, {head}, {ratio}"));
    b.i(format!("mad.lo.u32 {t}, {head}, {pitch}, {group}"));
    b.i(format!("mul.lo.u32 {t}, {t}, {width}"));
    b.i(format!("mad.lo.u32 {t}, {lane}, {run}, {t}"));
    // A causal query sees the keys up to its own, aligned at the end.
    let (start, first) = (t.clone(), b.r());
    let t = b.r();
    b.i(format!("sub.u32 {t}, {nk}, {nq}"));
    b.i(format!("add.u32 {t}, {t}, {position}"));
    b.i(format!("add.u32 {t}, {t}, 1"));
    b.i(format!("setp.ne.u32 {stop}, {causal}, 0"));
    b.i(format!("selp.u32 {nk}, {t}, {nk}, {stop}"));
    if paged {
        // The same, from the sequence's own length.
        let lengths = pointer(b, "lengths");
        let (at, own) = (b.address(&lengths, &batch, 4), b.r());
        b.i(format!("ld.global.s32 {own}, [{at}]"));
        b.i(format!("max.s32 {own}, {own}, 0"));
        let capacity = param(b, "nk");
        b.i(format!("min.s32 {own}, {own}, {capacity}"));
        b.i(format!("sub.s32 {own}, {own}, {nq}"));
        b.i(format!("add.s32 {own}, {own}, {position}"));
        b.i(format!("add.s32 {own}, {own}, 1"));
        b.i(format!("max.s32 {nk}, {own}, 0"));
    }
    b.i(format!("min.u32 {first}, {nk}, {window}"));
    b.i(format!("sub.u32 {first}, {nk}, {first}"));
    b.i(format!("mad.lo.u32 {start}, {first}, {width}, {start}"));
    let (key, value) = (b.address(&k, &start, size), b.address(&v, &start, size));
    let sums: Vec<String> = query.iter().map(|_| float(b, "0f00000000")).collect();
    let denom = float(b, "0f00000000");
    // The lowest finite score where no key may follow.
    let lowest = if paged { "0fFF7FFFFF" } else { "0fFF800000" };
    let (peak, sink) = first_peak(b, dtype, &h, lowest);
    if split {
        // The first group counts it.
        b.i(format!("setp.eq.and.u32 {sink}, {group}, 0, {sink}"));
    }
    b.i(format!("@{sink} mov.f32 {denom}, 0f3F800000"));
    let (mask, stride) = if split {
        // Groups leave the loop independently on an uneven final step.
        let mask = b.r();
        b.i(format!("and.b32 {t}, {tid}, 24"));
        b.i(format!("shl.b32 {mask}, 255, {t}"));
        (mask, 32)
    } else {
        ("0xffffffff".to_string(), 1)
    };
    let (j, again, end) = (b.r(), b.label(), b.label());
    b.i(format!("add.u32 {j}, {group}, {first}"));
    if split || paged {
        // A group may have no key.
        b.i(format!("setp.ge.u32 {stop}, {j}, {nk}"));
        b.i(format!("@{stop} bra {end}"));
    }
    let entry = b.r();
    if let Some(pages) = &pages {
        pages.fetch(b, &entry, &j);
    }
    b.at(&again);
    let (key, value) = match &pages {
        Some(pages) => {
            let slot = pages.slot(b, &entry, &j);
            b.i(format!("mul.lo.u32 {slot}, {slot}, {width}"));
            b.i(format!("mad.lo.u32 {slot}, {lane}, {run}, {slot}"));
            // The next entry arrives while this step computes.
            let next = b.r();
            b.i(format!("add.u32 {next}, {j}, {stride}"));
            pages.fetch(b, &entry, &next);
            (b.address(&k, &slot, size), b.address(&v, &slot, size))
        }
        None => (key, value),
    };
    let keys = load(b, &key);
    let values = load(b, &value);
    let score = b.f();
    b.i(format!("mul.rn.f32 {score}, {}, {}", query[0], keys[0]));
    for (q, k) in query.iter().zip(&keys).skip(1) {
        b.i(format!("fma.rn.f32 {score}, {q}, {k}, {score}"));
    }
    reduce(b, "add.rn.f32", &score, distances, &mask);
    // Rescale the previous sums to the new maximum.
    let (next, prior) = (b.f(), b.f());
    b.i(format!("max.NaN.f32 {next}, {peak}, {score}"));
    b.i(format!("sub.rn.f32 {prior}, {peak}, {next}"));
    b.i(format!("sub.rn.f32 {score}, {score}, {next}"));
    b.i(format!("ex2.approx.f32 {prior}, {prior}"));
    b.i(format!("ex2.approx.f32 {score}, {score}"));
    b.i(format!("fma.rn.f32 {denom}, {denom}, {prior}, {score}"));
    for (sum, v) in sums.iter().zip(&values) {
        b.i(format!("mul.rn.f32 {sum}, {sum}, {prior}"));
        b.i(format!("fma.rn.f32 {sum}, {v}, {score}, {sum}"));
    }
    b.i(format!("mov.f32 {peak}, {next}"));
    if !paged {
        for p in [&key, &value] {
            b.i(format!("add.s64 {p}, {p}, {}", stride * width * size));
        }
    }
    b.i(format!("add.u32 {j}, {j}, {stride}"));
    b.i(format!("setp.lt.u32 {stop}, {j}, {nk}"));
    b.i(format!("@{stop} bra {again}"));
    b.at(&end);
    let mut shared = None;
    if split {
        shared = Some(format!(
            ".shared .align 4 .b8 partial[{}];",
            32 * 4 * (width + 3)
        ));
        combine(
            b,
            dtype,
            width,
            run,
            &sums,
            [&peak, &denom],
            [&tid, &group, &lane],
            &out,
            paged,
        );
    } else {
        if paged {
            one_if_zero(b, &denom);
        }
        for f in &sums {
            b.i(format!("div.rn.f32 {f}, {f}, {denom}"));
        }
        for (i, f) in sums.iter().enumerate() {
            let at = (i / run * lanes * run + i % run) * size;
            b.store(dtype, &format!("{out}+{at}"), f);
        }
    }
    b.at(&done);
    b.i("ret");
    let extra: &[&str] = if paged { &PAGES } else { &[] };
    let params: Vec<String> = PARAMS.iter().chain(extra).map(|&p| p.into()).collect();
    Kernel {
        ptx: std::mem::take(b).finish(&name, &params, shared.as_deref()),
        name,
    }
}

/// A sum over no keys stays zero.
fn one_if_zero(b: &mut Builder, denom: &str) {
    let none = b.p();
    b.i(format!("setp.eq.f32 {none}, {denom}, 0f00000000"));
    b.i(format!("@{none} mov.f32 {denom}, 0f3F800000"));
}

/// Joins the 32 partial sums of a split query. Each partition has a row of `width` numerators,
/// its maximum, its denominator and one padding word: the odd row length keeps the transposed
/// reads in distinct banks.
#[allow(clippy::too_many_arguments)]
fn combine(
    b: &mut Builder,
    dtype: DType,
    width: usize,
    run: usize,
    sums: &[String],
    [peak, denom]: [&str; 2],
    [tid, group, lane]: [&str; 3],
    out: &str,
    may_be_empty: bool,
) {
    let slot = 4 * (width + 3);
    let (base, at, first, t) = (b.r(), b.r(), b.p(), b.r());
    b.i(format!("mov.u32 {base}, partial"));
    b.i(format!("mad.lo.u32 {at}, {group}, {slot}, {base}"));
    b.i(format!("setp.eq.u32 {first}, {lane}, 0"));
    b.i(format!(
        "@{first} st.shared.f32 [{at}+{}], {peak}",
        4 * width
    ));
    b.i(format!(
        "@{first} st.shared.f32 [{at}+{}], {denom}",
        4 * width + 4
    ));
    b.i(format!("mad.lo.u32 {at}, {lane}, {}, {at}", 4 * run));
    for (i, f) in sums.iter().enumerate() {
        let offset = 4 * (i / run * 8 * run + i % run);
        b.i(format!("st.shared.f32 [{at}+{offset}], {f}"));
    }
    b.i("bar.sync 0");
    // Each of the eight warps joins the 32 partitions for an eighth of the features.
    let (lane, warp) = (b.r(), b.r());
    b.i(format!("and.b32 {lane}, {tid}, 31"));
    b.i(format!("shr.u32 {warp}, {tid}, 5"));
    b.i(format!("mad.lo.u32 {at}, {lane}, {slot}, {base}"));
    let (peak, denom, top, weight) = (b.f(), b.f(), b.f(), b.f());
    b.i(format!("ld.shared.f32 {peak}, [{at}+{}]", 4 * width));
    b.i(format!("ld.shared.f32 {denom}, [{at}+{}]", 4 * width + 4));
    b.i(format!("mov.f32 {top}, {peak}"));
    let (all, distances) = ("0xffffffff", [16, 8, 4, 2, 1]);
    reduce(b, "max.NaN.f32", &top, &distances, all);
    b.i(format!("sub.rn.f32 {weight}, {peak}, {top}"));
    b.i(format!("ex2.approx.f32 {weight}, {weight}"));
    b.i(format!("mul.rn.f32 {denom}, {denom}, {weight}"));
    reduce(b, "add.rn.f32", &denom, &distances, all);
    if may_be_empty {
        one_if_zero(b, &denom);
    }
    let share = width / 8;
    b.i(format!("mad.lo.u32 {at}, {warp}, {}, {at}", 4 * share));
    b.i(format!("setp.eq.u32 {first}, {lane}, 0"));
    b.i(format!("mul.lo.u32 {t}, {warp}, {share}"));
    let out = b.address(out, &t, dtype.size());
    for i in 0..share {
        let f = b.f();
        b.i(format!("ld.shared.f32 {f}, [{at}+{}]", 4 * i));
        b.i(format!("mul.rn.f32 {f}, {f}, {weight}"));
        reduce(b, "add.rn.f32", &f, &distances, all);
        let skip = b.label();
        b.i(format!("@!{first} bra {skip}"));
        b.i(format!("div.rn.f32 {f}, {f}, {denom}"));
        b.store(dtype, &format!("{out}+{}", i * dtype.size()), &f);
        b.at(&skip);
    }
}

/// Bytes that a thread of [`paged_write`] copies.
pub const PAGE_CHUNK: usize = 16;

/// Copies rows `[tokens, KV, D]` of `chunks` × [`PAGE_CHUNK`] bytes into the token slots `slots`
/// of `[blocks, KV, 1 << shift, D]`. Slots outside the cache are skipped. One thread per chunk.
pub fn paged_write() -> Kernel {
    let name = String::from("nuvec_paged_write");
    let mut b = Builder::default();
    let b = &mut b;
    let done = b.label();
    let i = b.thread_index();
    let [n, heads, chunks, shift, capacity] =
        ["count", "heads", "chunks", "shift", "capacity"].map(|p| param(b, p));
    let stop = b.p();
    b.i(format!("setp.ge.u32 {stop}, {i}, {n}"));
    b.i(format!("@{stop} bra {done}"));
    let (chunk, row, head, token, slot) = (b.r(), b.r(), b.r(), b.r(), b.r());
    b.i(format!("div.u32 {row}, {i}, {chunks}"));
    b.i(format!("rem.u32 {chunk}, {i}, {chunks}"));
    b.i(format!("div.u32 {token}, {row}, {heads}"));
    b.i(format!("rem.u32 {head}, {row}, {heads}"));
    let slots = pointer(b, "slots");
    let at = b.address(&slots, &token, 4);
    b.i(format!("ld.global.u32 {slot}, [{at}]"));
    // Negative slots are large as unsigned numbers.
    b.i(format!("setp.ge.u32 {stop}, {slot}, {capacity}"));
    b.i(format!("@{stop} bra {done}"));
    let target = page_row(b, &slot, &head, &heads, &shift);
    b.i(format!("mad.lo.u32 {target}, {target}, {chunks}, {chunk}"));
    let [dst, src] = ["dst", "src"].map(|p| pointer(b, p));
    let from = b.address(&src, &i, PAGE_CHUNK);
    let to = b.address(&dst, &target, PAGE_CHUNK);
    let words: [String; 4] = std::array::from_fn(|_| b.r());
    let words = words.join(", ");
    b.i(format!("ld.global.v4.u32 {{{words}}}, [{from}]"));
    b.i(format!("st.global.v4.u32 [{to}], {{{words}}}"));
    b.at(&done);
    b.i("ret");
    let params = [
        ".param .u64 dst",
        ".param .u64 src",
        ".param .u64 slots",
        ".param .u32 count",
        ".param .u32 heads",
        ".param .u32 chunks",
        ".param .u32 shift",
        ".param .u32 capacity",
    ]
    .map(String::from);
    Kernel {
        ptx: std::mem::take(b).finish(&name, &params, None),
        name,
    }
}

/// The row of token slot `slot` of `head` in `[blocks, heads, 1 << shift]` rows.
pub(super) fn page_row(
    b: &mut Builder,
    slot: &str,
    head: &str,
    heads: &str,
    shift: &str,
) -> String {
    let (block, row) = (b.r(), b.r());
    b.i(format!("shr.u32 {block}, {slot}, {shift}"));
    b.i(format!("mad.lo.u32 {row}, {block}, {heads}, {head}"));
    b.i(format!("sub.u32 {row}, {row}, {block}"));
    b.i(format!("shl.b32 {row}, {row}, {shift}"));
    b.i(format!("add.u32 {row}, {row}, {slot}"));
    row
}

/// Queries per warp of [`prefill_attention`].
pub const PREFILL_QUERIES: usize = 16;

/// Online-softmax attention on the tensor cores for heads of 64 or 128 features, with the
/// arguments of [`attention`] except that `rows` counts warps: one per [`PREFILL_QUERIES`]
/// queries of a head. Each step reads its keys and values once for all queries of the warp.
/// Sums stay in f32.
///
/// F32 takes eight keys per step. Factors round to TF32 (10-bit mantissa), or `split` into a
/// TF32 value and a remainder: three products in place of one keep at least 21 bits. A 16 × 8 × 8 product
/// leaves a lane two adjacent columns and wants two depth indices four apart. Feeding the first
/// product's columns `2i` and `2i + 1` as depths `i` and `i + 4`, with the value rows in the
/// same order, saves the shuffle between the products.
///
/// Half types take 16 keys per step. Queries and keys enter the products as stored, and the
/// two adjacent scores of a lane become one pair of weights of that type.
pub fn prefill_attention(dtype: DType, width: usize, split: bool) -> Kernel {
    let half = dtype != DType::F32;
    assert!(!(half && split), "half factors are exact");
    let mma = match dtype {
        DType::F16 => "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32",
        DType::BF16 => "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32",
        DType::F32 => "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32",
    };
    // Groups of eight keys per step.
    let groups = if half { 2 } else { 1 };
    let suffix = if split { "_split" } else { "" };
    let name = format!("prefill_attention_{}_{width}{suffix}", dtype.name());
    let size = dtype.size();
    let mut b = Builder::default();
    let round = |b: &mut Builder, f: &str| {
        let r = b.r();
        b.i(format!("cvt.rna.tf32.f32 {r}, {f}"));
        r
    };
    let (idx, lane, t, u) = (b.r(), b.r(), b.r(), b.r());
    let (stop, loop_top, done) = (b.p(), b.label(), b.label());
    b.i(format!("mov.u32 {idx}, %ctaid.x"));
    b.i(format!("mov.u32 {lane}, %tid.x"));
    b.i(format!("shr.u32 {t}, {lane}, 5"));
    b.i(format!("mad.lo.u32 {idx}, {idx}, 4, {t}"));
    b.i(format!("and.b32 {lane}, {lane}, 31"));
    let [warps, nq, nk, nh, ratio, causal, pitch, window] = [
        "rows",
        "nq",
        "nk",
        "nh",
        "group_size",
        "causal",
        "pitch",
        "window",
    ]
    .map(|p| param(&mut b, p));
    b.i(format!("setp.ge.u32 {stop}, {idx}, {warps}"));
    b.i(format!("@{stop} bra {done}"));
    let [dst, q, k, v] = ["dst", "queries", "keys", "vals"].map(|p| pointer(&mut b, p));
    let words = |b: &mut Builder, n: usize| -> Vec<String> { (0..n).map(|_| b.r()).collect() };
    let load_words = |b: &mut Builder, regs: &[String], at: &str, offset: usize| {
        b.i(format!(
            "ld.global.v{}.b32 {{{}}}, [{at}+{offset}]",
            regs.len(),
            regs.join(", ")
        ));
    };
    // Fragment positions: `line` picks the row and column, `step` the depth.
    let (line, step, tiles, head, tile) = (b.r(), b.r(), b.r(), b.r(), b.r());
    b.i(format!("shr.u32 {line}, {lane}, 2"));
    b.i(format!("and.b32 {step}, {lane}, 3"));
    b.i(format!("add.u32 {tiles}, {nq}, {}", PREFILL_QUERIES - 1));
    b.i(format!("div.u32 {tiles}, {tiles}, {PREFILL_QUERIES}"));
    b.i(format!("div.u32 {head}, {idx}, {tiles}"));
    b.i(format!("rem.u32 {tile}, {idx}, {tiles}"));
    b.i(format!("mul.lo.u32 {tile}, {tile}, {PREFILL_QUERIES}"));
    // The keys each of the two rows sees, and the most any row of the warp sees.
    let (hidden, keys) = (b.r(), b.r());
    b.i(format!("sub.u32 {hidden}, {nk}, {nq}"));
    b.i(format!("setp.eq.u32 {stop}, {causal}, 0"));
    let seen = |b: &mut Builder, r: &str, position: &str, extra: usize| {
        b.i(format!("add.u32 {r}, {hidden}, {position}"));
        b.i(format!("add.u32 {r}, {r}, {extra}"));
        b.i(format!("min.u32 {r}, {r}, {nk}"));
        b.i(format!("selp.u32 {r}, {nk}, {r}, {stop}"));
    };
    seen(&mut b, &keys, &tile, PREFILL_QUERIES);
    let factor = b.f();
    b.i(format!("ld.param.f32 {factor}, [factor]"));
    // Scores in powers of two.
    b.i(format!("mul.rn.f32 {factor}, {factor}, 0f3FB8AA3B"));
    let last = b.r();
    b.i(format!("sub.u32 {last}, {nq}, 1"));
    // Each row's position, its first key and how many it sees.
    let rows: [[String; 3]; 2] = [0, 8].map(|half| {
        let (position, limit, first) = (b.r(), b.r(), b.r());
        b.i(format!("add.u32 {position}, {tile}, {line}"));
        b.i(format!("add.u32 {position}, {position}, {half}"));
        seen(&mut b, &limit, &position, 1);
        b.i(format!("mov.u32 {first}, {limit}"));
        b.i(format!("min.u32 {limit}, {limit}, {window}"));
        b.i(format!("sub.u32 {first}, {first}, {limit}"));
        [position, first, limit]
    });
    // Sixteen features per block: a lane holds four in a row, for two products. Rows past
    // the end repeat the last one.
    let blocks = width / 16;
    let queries: [Vec<String>; 2] = std::array::from_fn(|i| {
        b.i(format!("min.u32 {t}, {}, {last}", rows[i][0]));
        b.i(format!("mad.lo.u32 {t}, {head}, {nq}, {t}"));
        b.i(format!("mul.lo.u32 {t}, {t}, {width}"));
        b.i(format!("mad.lo.u32 {t}, {step}, 4, {t}"));
        let at = b.address(&q, &t, size);
        if half {
            let regs = words(&mut b, 2 * blocks);
            for (i, pair) in regs.chunks(2).enumerate() {
                load_words(&mut b, pair, &at, 16 * size * i);
            }
            return regs;
        }
        let values: Vec<_> = (0..blocks)
            .flat_map(|i| b.load_run(dtype, &at, 16 * size * i, 4))
            .collect();
        values
            .iter()
            .map(|f| {
                b.i(format!("mul.rn.f32 {f}, {f}, {factor}"));
                if split {
                    // Split at each use, which takes fewer registers than keeping both parts.
                    let r = b.r();
                    b.i(format!("mov.b32 {r}, {f}"));
                    r
                } else {
                    round(&mut b, f)
                }
            })
            .collect()
    });
    // Contiguous query heads share one KV head, also across batch boundaries.
    let kv = b.r();
    b.i(format!("div.u32 {kv}, {head}, {ratio}"));
    b.i(format!("mul.lo.u32 {kv}, {kv}, {pitch}"));
    let end = b.r();
    b.i(format!("sub.u32 {end}, {nk}, 1"));
    let sums: Vec<[String; 4]> = (0..width / 8)
        .map(|_| std::array::from_fn(|_| float(&mut b, "0f00000000")))
        .collect();
    let denoms = [float(&mut b, "0f00000000"), float(&mut b, "0f00000000")];
    // Hidden keys score −∞, less than the lowest maximum: they weigh zero even before a row
    // sees its first key.
    let (h, sink) = (b.r(), b.p());
    b.i(format!("rem.u32 {h}, {head}, {nh}"));
    let (peak, present) = first_peak(&mut b, dtype, &h, "0fFF7FFFFF");
    b.i(format!("setp.eq.and.u32 {sink}, {step}, 0, {present}"));
    let peaks = [0, 1].map(|i| {
        b.i(format!("@{sink} mov.f32 {}, 0f3F800000", denoms[i]));
        float(&mut b, &peak)
    });
    // Keys past the end repeat the last one and are masked.
    let row = |b: &mut Builder, base: &str, index: &str, column: &str| {
        b.i(format!("min.u32 {t}, {index}, {end}"));
        b.i(format!("add.u32 {t}, {t}, {kv}"));
        b.i(format!("mul.lo.u32 {t}, {t}, {width}"));
        b.i(format!("mad.lo.u32 {t}, {column}, 4, {t}"));
        b.address(base, &t, size)
    };
    // What a lane reads of each group of eight keys, as stored: a key row, and an even and an
    // odd value row. Four features are four words in f32 and two in bf16.
    let load_keys = |b: &mut Builder, from: &str, regs: &[Vec<String>]| {
        for (group, regs) in regs.iter().enumerate() {
            b.i(format!("add.u32 {u}, {from}, {line}"));
            b.i(format!("add.u32 {u}, {u}, {}", 8 * group));
            let at = row(b, &k, &u, &step);
            for (i, run) in regs.chunks(size).enumerate() {
                load_words(b, run, &at, 16 * size * i);
            }
        }
    };
    let load_values = |b: &mut Builder, from: &str, regs: &[[Vec<String>; 2]]| {
        for (group, rows) in regs.iter().enumerate() {
            b.i(format!("mad.lo.u32 {u}, {step}, 2, {from}"));
            b.i(format!("add.u32 {u}, {u}, {}", 8 * group));
            for (odd, regs) in rows.iter().enumerate() {
                b.i(format!("add.u32 {u}, {u}, {odd}"));
                let at = row(b, &v, &u, &line);
                for (i, run) in regs.chunks(size).enumerate() {
                    load_words(b, run, &at, 32 * size * i);
                }
            }
        }
    };
    // TF32 values of stored f32 words.
    let open = |b: &mut Builder, words: &[String]| -> Vec<String> {
        words
            .iter()
            .map(|w| {
                let f = b.f();
                b.i(format!("mov.b32 {f}, {w}"));
                round(b, &f)
            })
            .collect()
    };
    // `c += x · y`, for `y` as stored.
    let product = |b: &mut Builder, c: &str, x: [&String; 4], y: &[String]| {
        let multiply = |b: &mut Builder, x: &[String], y: &[String]| {
            let [x, y] = [x.join(", "), y.join(", ")];
            b.i(format!("{mma} {{{c}}}, {{{x}}}, {{{y}}}, {{{c}}}"));
        };
        let x = x.map(String::clone);
        if split {
            let part = |b: &mut Builder, words: &[String]| -> (Vec<String>, Vec<String>) {
                words.iter().map(|w| b.split_tf32(w)).unzip()
            };
            let ((x, x_rest), (y, y_rest)) = (part(b, &x), part(b, y));
            multiply(b, &x, &y);
            multiply(b, &x, &y_rest);
            multiply(b, &x_rest, &y);
        } else if half {
            multiply(b, &x, y);
        } else {
            let y = open(b, y);
            multiply(b, &x, &y);
        }
    };
    let j = b.r();
    // From the first key of the warp's first row.
    seen(&mut b, &j, &tile, 1);
    b.i(format!("min.u32 {t}, {j}, {window}"));
    b.i(format!("sub.u32 {j}, {j}, {t}"));
    let keys_read: Vec<Vec<String>> = (0..groups).map(|_| words(&mut b, blocks * size)).collect();
    let values_read: Vec<[Vec<String>; 2]> = (0..groups)
        .map(|_| [0, 1].map(|_| words(&mut b, blocks / 2 * size)))
        .collect();
    load_keys(&mut b, &j, &keys_read);
    load_values(&mut b, &j, &values_read);
    b.at(&loop_top);
    // Scores of the rows `line` and `line + 8` for the lane's two keys of each group.
    let scores: Vec<[String; 4]> = keys_read
        .iter()
        .map(|stored| {
            let scores: [String; 4] = std::array::from_fn(|_| float(&mut b, "0f00000000"));
            let c = scores.join(", ");
            for (i, pair) in stored.chunks(2).enumerate() {
                let [q, r] = [&queries[0][2 * i..], &queries[1][2 * i..]];
                product(&mut b, &c, [&q[0], &r[0], &q[1], &r[1]], pair);
            }
            scores
        })
        .collect();
    // The next keys arrive during the rest of the step, the next values during the scores.
    let from = b.r();
    b.i(format!("add.u32 {from}, {j}, {}", 8 * groups));
    load_keys(&mut b, &from, &keys_read);
    let hide = b.p();
    for (group, scores) in scores.iter().enumerate() {
        for odd in 0..2 {
            let column = b.r();
            b.i(format!("mad.lo.u32 {column}, {step}, 2, {j}"));
            b.i(format!("add.u32 {column}, {column}, {}", 8 * group + odd));
            for (i, [_, first, limit]) in rows.iter().enumerate() {
                let score = &scores[2 * i + odd];
                if half {
                    b.i(format!("mul.rn.f32 {score}, {score}, {factor}"));
                }
                b.i(format!("sub.u32 {t}, {column}, {first}"));
                b.i(format!("setp.ge.u32 {hide}, {t}, {limit}"));
                b.i(format!("selp.f32 {score}, 0fFF800000, {score}, {hide}"));
            }
        }
    }
    // The maximum of each row over the four lanes that share it.
    let next: [String; 2] = std::array::from_fn(|i| {
        let f = float(&mut b, "0fFF800000");
        for score in scores.iter().flat_map(|s| &s[2 * i..][..2]) {
            b.i(format!("max.NaN.f32 {f}, {f}, {score}"));
        }
        reduce(&mut b, "max.NaN.f32", &f, &[1, 2], "0xffffffff");
        b.i(format!("max.NaN.f32 {f}, {f}, {}", peaks[i]));
        f
    });
    // Rescale the sums only when a maximum of the warp grew.
    let (grew, other, keep) = (b.p(), b.p(), b.label());
    b.i(format!("setp.neu.f32 {grew}, {}, {}", next[0], peaks[0]));
    b.i(format!("setp.neu.f32 {other}, {}, {}", next[1], peaks[1]));
    b.i(format!("or.pred {grew}, {grew}, {other}"));
    b.i(format!("vote.sync.any.pred {grew}, {grew}, 0xffffffff"));
    b.i(format!("@!{grew} bra.uni {keep}"));
    for half in 0..2 {
        let prior = b.f();
        b.i(format!(
            "sub.rn.f32 {prior}, {}, {}",
            peaks[half], next[half]
        ));
        b.i(format!("ex2.approx.f32 {prior}, {prior}"));
        for f in sums.iter().flat_map(|c| &c[2 * half..][..2]) {
            b.i(format!("mul.rn.f32 {f}, {f}, {prior}"));
        }
        let f = &denoms[half];
        b.i(format!("mul.rn.f32 {f}, {f}, {prior}"));
        b.i(format!("mov.f32 {}, {}", peaks[half], next[half]));
    }
    b.at(&keep);
    for scores in &scores {
        for (i, f) in scores.iter().enumerate() {
            b.i(format!("sub.rn.f32 {f}, {f}, {}", peaks[i / 2]));
            b.i(format!("ex2.approx.f32 {f}, {f}"));
        }
    }
    // The sum of weights takes the rounded ones, so constant values come back exactly.
    let (weights, values): ([String; 4], Vec<[String; 2]>) = if half {
        let pairs: Vec<[String; 2]> = scores
            .iter()
            .map(|scores| {
                [0, 1].map(|i| {
                    let pair = b.r();
                    let [first, second] = [&scores[2 * i], &scores[2 * i + 1]];
                    let add = |b: &mut Builder, f: &str| {
                        b.i(format!("add.rn.f32 {0}, {0}, {f}", denoms[i]));
                    };
                    if dtype == DType::F16 {
                        let halves = [first, second].map(|score| {
                            let (h, f) = (b.h(), b.f());
                            b.i(format!("cvt.rn.f16.f32 {h}, {score}"));
                            b.i(format!("cvt.f32.f16 {f}, {h}"));
                            add(&mut b, &f);
                            h
                        });
                        b.i(format!("mov.b32 {pair}, {{{}}}", halves.join(", ")));
                        return pair;
                    }
                    b.i(format!("cvt.rn.bf16x2.f32 {pair}, {second}, {first}"));
                    for cut in ["shl.b32 {t}, {pair}, 16", "and.b32 {t}, {pair}, 0xffff0000"] {
                        let f = b.f();
                        b.i(cut.replace("{t}", &t).replace("{pair}", &pair));
                        b.i(format!("mov.b32 {f}, {t}"));
                        add(&mut b, &f);
                    }
                    pair
                })
            })
            .collect();
        let [low, high] = [&pairs[0], &pairs[1]];
        let weights = [&low[0], &low[1], &high[0], &high[1]].map(String::clone);
        // A column of a product takes the same feature of two adjacent values.
        let values = (0..width / 8)
            .map(|i| {
                [0, 1].map(|group| {
                    let ([even, odd], pair) = (&values_read[group], b.r());
                    let halves = ["0x5410", "0x7632"][i % 2];
                    b.i(format!(
                        "prmt.b32 {pair}, {}, {}, {halves}",
                        even[i / 2],
                        odd[i / 2]
                    ));
                    pair
                })
            })
            .collect();
        (weights, values)
    } else {
        let w: [String; 4] = std::array::from_fn(|i| {
            let w = if split {
                let w = b.r();
                b.i(format!("mov.b32 {w}, {}", scores[0][i]));
                w
            } else {
                round(&mut b, &scores[0][i])
            };
            b.i(format!("add.rn.f32 {0}, {0}, {w}", denoms[i / 2]));
            w
        });
        let weights = [&w[0], &w[2], &w[1], &w[3]].map(String::clone);
        let [even, odd] = &values_read[0];
        let values = even.iter().zip(odd);
        (
            weights,
            values.map(|(e, o)| [e, o].map(String::clone)).collect(),
        )
    };
    for (c, pair) in sums.iter().zip(&values) {
        product(&mut b, &c.join(", "), weights.each_ref(), pair);
    }
    load_values(&mut b, &from, &values_read);
    b.i(format!("mov.u32 {j}, {from}"));
    b.i(format!("setp.lt.u32 {stop}, {j}, {keys}"));
    b.i(format!("@{stop} bra {loop_top}"));
    // Physical order is [B, L, H, D].
    let batch = b.r();
    b.i(format!("div.u32 {batch}, {head}, {nh}"));
    for (half, [position, ..]) in rows.iter().enumerate() {
        reduce(&mut b, "add.rn.f32", &denoms[half], &[1, 2], "0xffffffff");
        let skip = b.label();
        b.i(format!("setp.ge.u32 {stop}, {position}, {nq}"));
        b.i(format!("@{stop} bra {skip}"));
        b.i(format!("mad.lo.u32 {t}, {batch}, {nq}, {position}"));
        b.i(format!("mad.lo.u32 {t}, {t}, {nh}, {h}"));
        b.i(format!("mul.lo.u32 {t}, {t}, {width}"));
        b.i(format!("mad.lo.u32 {t}, {step}, 8, {t}"));
        let out = b.address(&dst, &t, size);
        for (group, tiles) in sums.chunks(4).enumerate() {
            for odd in 0..2 {
                let row = [0, 1, 2, 3].map(|i| tiles[i][2 * half + odd].clone());
                for f in &row {
                    b.i(format!("div.rn.f32 {f}, {f}, {}", denoms[half]));
                }
                for (i, f) in row.iter().enumerate() {
                    let at = (32 * group + 4 * odd + i) * size;
                    b.store(dtype, &format!("{out}+{at}"), f);
                }
            }
        }
        b.at(&skip);
    }
    b.at(&done);
    b.i("ret");
    Kernel {
        ptx: b.finish(&name, &PARAMS.map(String::from), None),
        name,
    }
}

#[test]
fn prefill_attention_abi() {
    for (dtype, width, split) in [
        (DType::F32, 64, false),
        (DType::F32, 128, false),
        (DType::F32, 128, true),
        (DType::BF16, 128, false),
        (DType::F16, 128, false),
    ] {
        let code = prefill_attention(dtype, width, split).ptx;
        // Bf16 scores 16 keys with 16 features per product, f32 eight with eight. Each
        // product of the values takes eight features.
        let products = if split { 3 } else { 1 };
        assert_eq!(code.matches("mma.sync").count(), products * width / 4);
        // Two query rows, then before and in the loop a key row and two value rows per group
        // of eight keys, four features at a time.
        let groups = if dtype == DType::F32 { 1 } else { 2 };
        assert_eq!(
            code.matches("ld.global.v").count(),
            width / 8 + 2 * groups * width / 8
        );
        assert_eq!(code.matches("st.global").count(), width / 2);
    }
}

#[test]
fn rows_and_split_queries_cover_every_feature() {
    for dtype in [DType::F32, DType::BF16, DType::F16] {
        for width in [64, 128, 256] {
            let code = attention(dtype, width).ptx;
            assert_eq!(code.matches("shfl.sync.bfly").count(), 5);
            assert_eq!(code.matches("st.global").count(), width / 32);
            assert!(!code.contains("bar.sync"));
        }
        for width in [64, 128] {
            let code = decode_attention(dtype, width).ptx;
            assert!(code.contains(&format!("partial[{}]", 32 * 4 * (width + 3))));
            // One vector load of the query, keys and values per four features.
            assert_eq!(code.matches("ld.global.v").count(), 3 * width / 32);
            assert_eq!(code.matches("st.shared.f32").count(), width / 8 + 2);
            assert_eq!(code.matches("st.global").count(), width / 8);
        }
        for width in [64, 128, 256] {
            let code = paged_attention(dtype, width).ptx;
            // The length, and a table entry before and in the loop.
            assert_eq!(code.matches("ld.global.s32").count(), 3);
            assert_eq!(code.contains("bar.sync"), width <= 128);
        }
    }
}
