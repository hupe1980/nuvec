//! Kernels of whole layers: the gated delta rule, the causal convolution before it, and layer
//! normalization. All arithmetic is f32; half types widen on load and round on store. Operands
//! are dense.

use super::arrays::{THREADS, kernel, params};
use super::elementwise::{Binary, Element, Step, Unary, Value, c32};
use super::ptx::{Builder, DType, Kernel};

/// What a [`gated_delta`] kernel is written for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct GatedDelta {
    /// The type of the queries, keys, values and outputs.
    pub dtype: DType,
    /// The types of the gates, the write strengths and the states.
    pub small: [DType; 3],
    /// Features of a key: a multiple of 32, at most [`KEY_FEATURES`].
    pub width: usize,
    /// Whether each key feature has a gate of its own.
    pub wide_gate: bool,
    /// Whether it writes the state after every step.
    pub steps: bool,
}

/// Most key features of [`gated_delta`].
pub const KEY_FEATURES: usize = 256;

/// The gated delta rule: for each value row `v` of a head with the state row `s`, step by step,
///
/// ```text
/// s ← g · s     s ← s + k · β (v − s · k)     y = s · q
/// ```
///
/// One warp per row and four to a block; the state stays in registers. A step loads what the
/// next one needs before it sums, so that memory and sums overlap. The bits do not depend on
/// how the steps are split between launches with f32 states.
///
/// Queries and keys are `[B, T, Hk, Dk]`, values and outputs `[B, T, Hv, Dv]`, gates and write
/// strengths `[B, T, Hv]`, states `[B, Hv, Dv, Dk]`, or `[B, T, Hv, Dv, Dk]` with `steps`.
/// Parameters: `(y, next, q, k, v, g, beta, state, rows, length, key_heads, heads, values)`.
pub fn gated_delta(name: &str, of: GatedDelta) -> Kernel {
    let GatedDelta {
        dtype,
        small: [gate, strength, stored],
        width,
        wide_gate,
        steps,
    } = of;
    assert!(width.is_multiple_of(32) && (32..=KEY_FEATURES).contains(&width));
    // A lane holds runs of neighboring features, which load together.
    let items = width / 32;
    let mut b = Builder::default();
    let b = &mut b;
    let tid = b.r3("mov.u32", &["%tid.x"]);
    let lane = b.r3("and.b32", &[&tid, "31"]);
    let row = {
        let (block, warp) = (
            b.r3("mov.u32", &["%ctaid.x"]),
            b.r3("shr.u32", &[&tid, "5"]),
        );
        b.r3("mad.lo.u32", &[&block, "4", &warp])
    };
    let [rows, length, key_heads, heads, values] =
        ["rows", "length", "key_heads", "heads", "values"].map(|w| b.word(w));
    let done = b.label();
    b.stop(&row, &rows, &done);
    let all_heads = b.r3("div.u32", &[&row, &values]);
    let value = b.r3("rem.u32", &[&row, &values]);
    let batch = b.r3("div.u32", &[&all_heads, &heads]);
    let head = b.r3("rem.u32", &[&all_heads, &heads]);
    // Each key head serves neighboring value heads.
    let shared = b.r3("div.u32", &[&heads, &key_heads]);
    let key_head = b.r3("div.u32", &[&head, &shared]);
    let column = b.r3("mul.lo.u32", &[&lane, &items.to_string()]);
    let before = b.r3("mul.lo.u32", &[&batch, &length]);
    let width_word = width.to_string();
    // The element of a head in the first step of the sequence, and the elements of a step.
    let place = |b: &mut Builder, heads: &str, head: &str, each: &str, at: &str| {
        let first = b.r3("mad.lo.u32", &[&before, heads, head]);
        let first = b.r3("mad.lo.u32", &[&first, each, at]);
        (first, b.r3("mul.lo.u32", &[heads, each]))
    };
    struct Walk {
        at: String,
        bytes: String,
        dtype: DType,
    }
    let walk =
        |b: &mut Builder, name: &str, (first, step): (String, String), dtype: DType| -> Walk {
            let base = b.pointer(name);
            Walk {
                at: b.address(&base, &first, dtype.size()),
                bytes: b.rd3("mul.wide.u32", &[&step, &dtype.size().to_string()]),
                dtype,
            }
        };
    let of_keys = |b: &mut Builder| place(b, &key_heads, &key_head, &width_word, &column);
    let of_values = |b: &mut Builder| place(b, &heads, &head, &values, &value);
    let of_heads = |b: &mut Builder| place(b, &heads, &head, "1", "0");
    let at = of_keys(b);
    let q = walk(b, "q", at.clone(), dtype);
    let k = walk(b, "k", at, dtype);
    let at = of_values(b);
    let v = walk(b, "v", at.clone(), dtype);
    let y = walk(b, "y", at, dtype);
    let at = of_heads(b);
    let beta = walk(b, "beta", at.clone(), strength);
    let g = match wide_gate {
        true => {
            let at = place(b, &heads, &head, &width_word, &column);
            walk(b, "g", at, gate)
        }
        false => walk(b, "g", at, gate),
    };
    let state = b.pointer("state");
    let of_state = b.r3("mad.lo.u32", &[&row, &width_word, &column]);
    let state = b.address(&state, &of_state, stored.size());
    let next = match steps {
        // Of all steps before it, and of this one's rows.
        true => {
            let lines = b.r3("mul.lo.u32", &[&heads, &values]);
            let line = b.r3("mad.lo.u32", &[&head, &values, &value]);
            let line = b.r3("mad.lo.u32", &[&before, &lines, &line]);
            let first = b.r3("mad.lo.u32", &[&line, &width_word, &column]);
            let step = b.r3("mul.lo.u32", &[&lines, &width_word]);
            walk(b, "next", (first, step), stored)
        }
        false => walk(b, "next", (of_state, "0".into()), stored),
    };
    let mut held = Vec::new();
    for i in 0..items {
        let s = b.load(stored, &format!("{state}+{}", i * stored.size()));
        let f = b.f3("mov.f32", &[&s]);
        held.push(f);
    }
    // What a step reads, as stored, in registers that the next step's loads fill again.
    let gates = if wide_gate { items } else { 1 };
    let sources = [(&q, items), (&k, items), (&v, 1), (&g, gates), (&beta, 1)];
    let waiting: Vec<Vec<String>> = sources
        .iter()
        .map(|(_, n)| (0..*n).map(|_| b.r()).collect())
        .collect();
    let read = |b: &mut Builder| {
        for ((from, _), into) in sources.iter().zip(&waiting) {
            let size = from.dtype.size();
            let kind = if size == 4 { "b32" } else { "u16" };
            for (i, r) in into.iter().enumerate() {
                b.i(format!("ld.global.{kind} {r}, [{}+{}]", from.at, i * size));
            }
        }
    };
    let left = b.r3("mov.u32", &[&length]);
    let (top, last) = (b.label(), b.label());
    let nothing = b.test("eq.u32", &left, "0");
    b.i(format!("@{nothing} bra {last}"));
    read(b);
    b.at(&top);
    let mut now: Vec<Vec<String>> = Vec::new();
    for ((from, _), stored) in sources.iter().zip(&waiting) {
        let values = stored.iter().map(|r| match from.dtype {
            DType::F32 => b.f3("mov.b32", &[r]),
            half => b.half(half, r),
        });
        now.push(values.collect());
    }
    b.i(format!("sub.u32 {left}, {left}, 1"));
    let more = b.test("ne.u32", &left, "0");
    for (from, _) in &sources {
        b.i(format!("add.s64 {0}, {0}, {1}", from.at, from.bytes));
    }
    let wait = b.label();
    b.i(format!("@!{more} bra.uni {wait}"));
    read(b);
    b.at(&wait);
    let [q, k, v, g, beta] = &now[..] else {
        unreachable!("five operands")
    };
    let sum = |b: &mut Builder, factors: &[String]| {
        let total = b.f3("mov.f32", &[&c32(0.)]);
        for (s, x) in held.iter().zip(factors) {
            b.i(format!("fma.rn.f32 {total}, {s}, {x}, {total}"));
        }
        for distance in [16, 8, 4, 2, 1] {
            let other = b.f();
            b.i(format!(
                "shfl.sync.bfly.b32 {other}, {total}, {distance}, 31, 0xffffffff"
            ));
            b.i(format!("add.rn.f32 {total}, {total}, {other}"));
        }
        total
    };
    for (s, g) in held.iter().zip(g.iter().cycle()) {
        b.i(format!("mul.rn.f32 {s}, {s}, {g}"));
    }
    let known = sum(b, k);
    let delta = b.f3("sub.rn.f32", &[&v[0], &known]);
    let delta = b.f3("mul.rn.f32", &[&delta, &beta[0]]);
    for (s, k) in held.iter().zip(k) {
        b.i(format!("fma.rn.f32 {s}, {k}, {delta}, {s}"));
    }
    let total = sum(b, q);
    let others = b.test("ne.u32", &lane, "0");
    let skip = b.label();
    b.i(format!("@{others} bra {skip}"));
    b.store(dtype, &y.at, &total);
    b.at(&skip);
    b.i(format!("add.s64 {0}, {0}, {1}", y.at, y.bytes));
    let write = |b: &mut Builder| {
        for (i, s) in held.iter().enumerate() {
            b.store(stored, &format!("{}+{}", next.at, i * stored.size()), s);
        }
    };
    if steps {
        write(b);
        b.i(format!("add.s64 {0}, {0}, {1}", next.at, next.bytes));
    }
    b.i(format!("@{more} bra.uni {top}"));
    b.at(&last);
    if !steps {
        write(b);
    }
    b.at(&done);
    b.i("ret");
    let pointers = ["y", "next", "q", "k", "v", "g", "beta", "state"];
    let words = ["rows", "length", "key_heads", "heads", "values"];
    kernel(std::mem::take(b), name, &params(&pointers, &words), None)
}

/// `[B, L, C]` rows convolved with `[C, K]` weights per channel over the `K − 1` rows of `state`
/// before them, times their sigmoid if `silu`; and the last `K − 1` rows, the next state. One
/// thread per element of both. Parameters: `(y, next, x, w, state, outputs, n, length, channels,
/// taps)`, where the first `outputs` of `n` elements are `y`'s.
pub fn causal_conv(name: &str, ty: DType, silu: bool) -> Kernel {
    let mut b = Builder::default();
    let size = ty.size();
    let i = b.thread_index();
    let [outputs, n, length, channels, taps] =
        ["outputs", "n", "length", "channels", "taps"].map(|w| b.word(w));
    let done = b.label();
    b.stop(&i, &n, &done);
    let [y, next, x, w, state] = ["y", "next", "x", "w", "state"].map(|p| b.pointer(p));
    let kept = b.r3("sub.u32", &[&taps, "1"]);
    // The element at row `t` of the state followed by the input.
    let input = |b: &mut Builder, [batch, t, channel]: [&str; 3]| -> String {
        let f = b.f();
        let (new, end) = (b.label(), b.label());
        let from = |b: &mut Builder, base: &str, rows: &str, t: &str| {
            let at = b.r3("mad.lo.u32", &[batch, rows, t]);
            let at = b.r3("mad.lo.u32", &[&at, &channels, channel]);
            let at = b.address(base, &at, size);
            let v = b.load(ty, &at);
            b.i(format!("mov.f32 {f}, {v}"));
        };
        let late = b.test("ge.u32", t, &kept);
        b.i(format!("@{late} bra {new}"));
        from(b, &state, &kept, t);
        b.i(format!("bra {end}"));
        b.at(&new);
        let t = b.r3("sub.u32", &[t, &kept]);
        from(b, &x, &length, &t);
        b.at(&end);
        f
    };
    // Batch, row and channel of element `i` of an array with `rows`.
    let place = |b: &mut Builder, i: &str, rows: &str| -> [String; 3] {
        let line = b.r3("div.u32", &[i, &channels]);
        let channel = b.r3("rem.u32", &[i, &channels]);
        let batch = b.r3("div.u32", &[&line, rows]);
        [batch, b.r3("rem.u32", &[&line, rows]), channel]
    };
    let copy = b.label();
    let state_part = b.test("ge.u32", &i, &outputs);
    b.i(format!("@{state_part} bra {copy}"));
    let [batch, row, channel] = place(&mut b, &i, &length);
    let first = b.r3("mul.lo.u32", &[&channel, &taps]);
    let weight = b.address(&w, &first, size);
    let sum = b.f3("mov.f32", &[&c32(0.)]);
    let j = b.r3("mov.u32", &["0"]);
    let top = b.label();
    b.at(&top);
    let t = b.r3("add.u32", &[&row, &j]);
    let v = input(&mut b, [&batch, &t, &channel]);
    let factor = b.load(ty, &weight);
    b.i(format!("fma.rn.f32 {sum}, {v}, {factor}, {sum}"));
    b.i(format!("add.s64 {weight}, {weight}, {size}"));
    b.i(format!("add.u32 {j}, {j}, 1"));
    let more = b.test("lt.u32", &j, &taps);
    b.i(format!("@{more} bra {top}"));
    let mut v = Value {
        reg: b.round(ty, &sum),
        ty: Element::from(ty),
    };
    if silu {
        // Rounded as the operations one by one.
        let gate = b.step(Step::Unary(Unary::Sigmoid), std::slice::from_ref(&v));
        let gate = Value {
            reg: b.round(ty, &gate.reg),
            ty: gate.ty,
        };
        v = b.step(Step::Binary(Binary::Multiply), &[v, gate]);
    }
    let to = b.address(&y, &i, size);
    b.store(ty, &to, &v.reg);
    b.i(format!("bra {done}"));
    b.at(&copy);
    let i = b.r3("sub.u32", &[&i, &outputs]);
    let [batch, row, channel] = place(&mut b, &i, &kept);
    let t = b.r3("add.u32", &[&length, &row]);
    let v = input(&mut b, [&batch, &t, &channel]);
    let to = b.address(&next, &i, size);
    b.store(ty, &to, &v);
    b.at(&done);
    b.i("ret");
    let words = ["outputs", "n", "length", "channels", "taps"];
    let pointers = ["y", "next", "x", "w", "state"];
    kernel(b, name, &params(&pointers, &words), None)
}

/// Rows of `len` less their mean, over the root of their variance plus `epsilon`, times a weight
/// plus a bias: one block of [`THREADS`] per row. Parameters: `(out, x, w, bias, len, wstep,
/// bstep, epsilon)`; a step of zero repeats the one weight or bias.
pub fn layer_norm(name: &str, ty: DType) -> Kernel {
    let mut b = Builder::default();
    let size = ty.size();
    let [tid, row, threads] =
        ["%tid.x", "%ctaid.x", "%ntid.x"].map(|source| b.r3("mov.u32", &[source]));
    let [len, wstep, bstep] = ["len", "wstep", "bstep"].map(|w| b.word(w));
    let [out, x, w, bias] = ["out", "x", "w", "bias"].map(|p| b.pointer(p));
    let start = b.r3("mul.lo.u32", &[&row, &len]);
    let (out, x) = (b.address(&out, &start, size), b.address(&x, &start, size));
    let width = b.f3("cvt.rn.f32.u32", &[&len]);
    // Calls `each` with every element of the thread and its address in the row.
    let walk = |b: &mut Builder, each: &mut dyn FnMut(&mut Builder, &str, &str)| {
        let j = b.r3("mov.u32", &[&tid]);
        let (top, end) = (b.label(), b.label());
        b.at(&top);
        b.stop(&j, &len, &end);
        let at = b.address(&x, &j, size);
        let v = b.load(ty, &at);
        each(b, &j, &v);
        b.i(format!("add.u32 {j}, {j}, {threads}"));
        b.i(format!("bra {top}"));
        b.at(&end);
    };
    // The mean of the threads' sums, for all of them.
    let average = |b: &mut Builder, total: &str| {
        let total = Value {
            reg: total.into(),
            ty: Element::F32,
        };
        b.gather_block(&total, &tid, &threads, |b, x, y| {
            b.step(Step::Binary(Binary::Add), &[x.clone(), y.clone()])
        });
        let slot = b.r3("mov.u32", &["partial"]);
        let skip = b.label();
        let others = b.test("ne.u32", &tid, "0");
        b.i(format!("@{others} bra {skip}"));
        b.i(format!("st.shared.f32 [{slot}], {}", total.reg));
        b.at(&skip);
        b.i("bar.sync 0");
        let total = b.f3("ld.shared.f32", &[&format!("[{slot}]")]);
        b.i("bar.sync 0");
        b.f3("div.rn.f32", &[&total, &width])
    };
    let sum = b.f3("mov.f32", &[&c32(0.)]);
    walk(&mut b, &mut |b, _, v| {
        b.i(format!("add.rn.f32 {sum}, {sum}, {v}"));
    });
    let mean = average(&mut b, &sum);
    let sum = b.f3("mov.f32", &[&c32(0.)]);
    walk(&mut b, &mut |b, _, v| {
        let off = b.f3("sub.rn.f32", &[v, &mean]);
        b.i(format!("fma.rn.f32 {sum}, {off}, {off}, {sum}"));
    });
    let variance = average(&mut b, &sum);
    let eps = b.f();
    b.i(format!("ld.param.f32 {eps}, [epsilon]"));
    let scale = b.f3("add.rn.f32", &[&variance, &eps]);
    let scale = b.f3("sqrt.rn.f32", &[&scale]);
    let scale = b.f3("div.rn.f32", &[&c32(1.), &scale]);
    walk(&mut b, &mut |b, j, v| {
        let off = b.f3("sub.rn.f32", &[v, &mean]);
        let y = b.f3("mul.rn.f32", &[&off, &scale]);
        let [weight, shift] = [(&w, &wstep), (&bias, &bstep)].map(|(base, step)| {
            let at = b.r3("mul.lo.u32", &[j, step]);
            let at = b.address(base, &at, size);
            b.load(ty, &at)
        });
        let y = b.f3("fma.rn.f32", &[&y, &weight, &shift]);
        let to = b.address(&out, j, size);
        b.store(ty, &to, &y);
    });
    b.i("ret");
    let mut params = params(&["out", "x", "w", "bias"], &["len", "wstep", "bstep"]);
    params.push(".param .f32 epsilon".into());
    let shared = format!(".shared .align 8 .b8 partial[{}];", 4 * THREADS);
    kernel(b, name, &params, Some(&shared))
}

/// `NUVEC_PTX_DIR` takes the modules for an assembler.
#[test]
fn layers_load_before_they_sum() {
    let dir = std::env::var_os("NUVEC_PTX_DIR");
    let mut kernels = Vec::new();
    for dtype in [DType::F32, DType::BF16, DType::F16] {
        for (steps, wide_gate, small) in [
            (false, false, [DType::F32; 3]),
            (true, false, [DType::F32; 3]),
            (true, true, [dtype; 3]),
        ] {
            for width in [64, 128] {
                let of = GatedDelta {
                    dtype,
                    small,
                    width,
                    wide_gate,
                    steps,
                };
                let name = format!("gated_delta_{dtype:?}_{width}_{steps}_{wide_gate}");
                let k = gated_delta(&name, of);
                let items = width / 32;
                // Twice, before the loop and in it, and the state.
                let gates = if wide_gate { items } else { 1 };
                let loads = 2 * (2 * items + 2 + gates) + items;
                assert_eq!(k.ptx.matches("ld.global").count(), loads);
                assert_eq!(k.ptx.matches("shfl.sync").count(), 10);
                assert_eq!(k.ptx.matches("st.global").count(), 1 + items);
                kernels.push(k);
            }
        }
        for silu in [false, true] {
            kernels.push(causal_conv(&format!("conv_{dtype:?}_{silu}"), dtype, silu));
        }
        kernels.push(layer_norm(&format!("layer_norm_{dtype:?}"), dtype));
    }
    for k in kernels {
        if let Some(dir) = &dir {
            let path = std::path::Path::new(dir).join(format!("{}.ptx", k.name));
            std::fs::write(path, k.ptx).unwrap();
        }
    }
}
