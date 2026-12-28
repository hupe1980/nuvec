//! Kernels on whole arrays: reductions, gathers and scatters, scans, sorts, ranges, random
//! bits, packed values and products of small matrices. Row kernels take dense rows.

use super::elementwise::{Arg, Binary, Element, Step, Value, c32, vector};
use super::ptx::{Builder, DType, Kernel};

/// Threads of a block of [`reduce`], [`arg_reduce`] and [`scan`] at most.
pub const THREADS: usize = 256;

/// How values combine.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[allow(missing_docs)]
pub enum Combine {
    Sum,
    Prod,
    Max,
    Min,
    LogAddExp,
}

impl Combine {
    fn op(self) -> Binary {
        match self {
            Self::Sum => Binary::Add,
            Self::Prod => Binary::Multiply,
            Self::Max => Binary::Maximum,
            Self::Min => Binary::Minimum,
            Self::LogAddExp => Binary::LogAddExp,
        }
    }

    /// The register value that changes nothing.
    fn identity(self, ty: Element) -> String {
        if ty.float().is_some() {
            return c32(match self {
                Self::Sum => 0.,
                Self::Prod => 1.,
                Self::Max | Self::LogAddExp => f32::NEG_INFINITY,
                Self::Min => f32::INFINITY,
            });
        }
        let bits = 8 * ty.size() as u32;
        let (low, high) = match ty {
            Element::Bool => (0, 1),
            _ if ty.signed() => (i64::MIN >> (64 - bits), (i64::MAX >> (64 - bits)) as u64),
            _ => (0, u64::MAX >> (64 - bits)),
        };
        match self {
            Self::Sum | Self::LogAddExp => "0".into(),
            Self::Prod => "1".into(),
            Self::Max => low.to_string(),
            Self::Min => high.to_string(),
        }
    }
}

pub(super) fn kernel(b: Builder, name: &str, params: &[String], shared: Option<&str>) -> Kernel {
    Kernel {
        ptx: b.finish(name, params, shared),
        name: name.into(),
    }
}

pub(super) fn params(pointers: &[&str], words: &[&str]) -> Vec<String> {
    let pointers = pointers.iter().map(|p| format!(".param .u64 {p}"));
    let words = words.iter().map(|p| format!(".param .u32 {p}"));
    pointers.chain(words).collect()
}

/// Where a register of `ty` lives in shared memory: 16-bit floats as f32.
fn slot(ty: Element) -> (&'static str, usize) {
    let register = ty.register();
    (register, if ty.size() == 8 { 8 } else { 4 })
}

impl Builder {
    pub(super) fn constant(&mut self, ty: Element, literal: &str) -> Value {
        let reg = match ty.register() {
            "f32" => self.f3("mov.f32", &[literal]),
            "u64" | "s64" => self.rd3("mov.b64", &[literal]),
            _ => self.r3("mov.b32", &[literal]),
        };
        Value { reg, ty }
    }

    /// `to = from` for registers of one type.
    pub(super) fn assign(&mut self, to: &Value, from: &Value) {
        let class = match to.ty.register() {
            "f32" => "f32",
            "u64" | "s64" => "b64",
            _ => "b32",
        };
        self.i(format!("mov.{class} {}, {}", to.reg, from.reg));
    }

    fn combine(&mut self, how: Combine, a: &Value, b: &Value) -> Value {
        self.step(Step::Binary(how.op()), &[a.clone(), b.clone()])
    }

    /// Leaves the block past `end`.
    pub(super) fn stop(&mut self, i: &str, end: &str, done: &str) {
        let outside = self.test("ge.u32", i, end);
        self.i(format!("@{outside} bra {done}"));
    }
}

/// `out[row, part]`: the values `[row, part · chunk .. (part + 1) · chunk]` of dense `rows` of
/// `len` combined, for `parts = ⌈len / chunk⌉`. One block per part, of a power of two up to
/// [`THREADS`] threads. Sums and products of halves stay in f32 until the end, and so does
/// `out` when it is f32. Parameters: `(out, x, len, chunk, parts)`.
pub fn reduce(name: &str, how: Combine, from: Element, to: Element) -> Kernel {
    let mut b = Builder::default();
    let [lane, threads, block] =
        ["%tid.x", "%ntid.x", "%ctaid.x"].map(|source| b.r3("mov.u32", &[source]));
    let [len, chunk, parts] = ["len", "chunk", "parts"].map(|w| b.word(w));
    let row = b.r3("div.u32", &[&block, &parts]);
    let skip = b.r3("mul.lo.u32", &[&row, &parts]);
    let part = b.r3("sub.u32", &[&block, &skip]);
    let first = b.r3("mul.lo.u32", &[&part, &chunk]);
    let end = b.r3("add.u32", &[&first, &chunk]);
    let end = b.r3("min.u32", &[&end, &len]);
    let start = b.r3("mul.lo.u32", &[&row, &len]);
    let x = b.pointer("x");
    let x = b.address(&x, &start, from.size());
    // Halves accumulate in f32.
    let wide = if from.float().is_some() {
        Element::F32
    } else {
        from
    };
    let total = b.constant(wide, &how.identity(wide));
    let i = b.r3("add.u32", &[&first, &lane]);
    let (scan, tree) = (b.label(), b.label());
    b.at(&scan);
    b.stop(&i, &end, &tree);
    let addr = b.address(&x, &i, from.size());
    let mut v = b.load_element(from, &addr);
    v.ty = wide;
    let sum = b.combine(how, &total, &v);
    b.assign(&total, &sum);
    b.i(format!("add.u32 {i}, {i}, {threads}"));
    b.i(format!("bra {scan}"));
    b.at(&tree);
    b.gather_block(&total, &lane, &threads, |b, x, y| b.combine(how, x, y));
    let skip = b.test("ne.u32", &lane, "0");
    b.i(format!("@{skip} ret"));
    let y = b.pointer("out");
    let y = b.address(&y, &block, to.size());
    let value = Value {
        reg: total.reg,
        ty: to,
    };
    b.store_element(&y, &value);
    b.i("ret");
    let (_, size) = slot(wide);
    let shared = format!(".shared .align 8 .b8 partial[{}];", size * THREADS);
    kernel(
        b,
        name,
        &params(&["out", "x"], &["len", "chunk", "parts"]),
        Some(&shared),
    )
}

impl Builder {
    /// Folds the block's `total`s into lane 0's, by halves through `partial`.
    pub(super) fn gather_block(
        &mut self,
        total: &Value,
        lane: &str,
        threads: &str,
        fold: impl FnOnce(&mut Self, &Value, &Value) -> Value,
    ) {
        let (ty, size) = slot(total.ty);
        let (top, next, end) = (self.label(), self.label(), self.label());
        let base = self.r3("mov.u32", &["partial"]);
        let at = self.r3("mad.lo.u32", &[lane, &size.to_string(), &base]);
        let step = self.r3("shr.u32", &[threads, "1"]);
        self.at(&top);
        let last = self.test("eq.u32", &step, "0");
        self.i(format!("@{last} bra {end}"));
        self.i(format!("st.shared.{ty} [{at}], {}", total.reg));
        self.i("bar.sync 0");
        self.stop(lane, &step, &next);
        let other = self.r3("mad.lo.u32", &[&step, &size.to_string(), &at]);
        let value = self.constant(total.ty, if ty == "f32" { "0f00000000" } else { "0" });
        self.i(format!("ld.shared.{ty} {}, [{other}]", value.reg));
        let sum = fold(self, total, &value);
        self.assign(total, &sum);
        self.at(&next);
        self.i("bar.sync 0");
        self.i(format!("shr.u32 {step}, {step}, 1"));
        self.i(format!("bra {top}"));
        self.at(&end);
    }
}

/// `out[i] = src[…, index[i], …]`: the elements of a view at `index` along one axis.
/// Parameters: `(out, src, index, n, extent, step, shape, strides0, strides1)`; `strides0` is
/// zero along the axis, whose stride is `step` and size `extent`. Negative indices count from
/// the end, and others are clamped.
pub fn gather(name: &str, size: usize, index: Element, dims: usize) -> Kernel {
    let mut b = Builder::default();
    let i = b.thread_index();
    let n = b.word("n");
    let done = b.label();
    b.stop(&i, &n, &done);
    let at = b.locate(&i, dims, &["0".into(), "1".into()]);
    let from = b.indexed(index, &at[1], &at[0]);
    let ty = Element::bits(size);
    let src = b.pointer("src");
    let src = b.address(&src, &from, size);
    let v = b.load_element(ty, &src);
    let out = b.pointer("out");
    let out = b.address(&out, &i, size);
    b.store_element(&out, &v);
    b.at(&done);
    b.i("ret");
    let mut params = params(&["out", "src", "index"], &["n", "extent", "step"]);
    params.extend(["shape", "strides0", "strides1"].map(vector));
    kernel(b, name, &params, None)
}

impl Builder {
    /// `at` plus `step` times the index at `index[position]`.
    fn indexed(&mut self, ty: Element, position: &str, at: &str) -> String {
        let index = self.pointer("index");
        let index = self.address(&index, position, ty.size());
        let v = self.load_element(ty, &index);
        let v = self.cast(
            &v,
            if ty.signed() {
                Element::I64
            } else {
                Element::U64
            },
        );
        let extent = self.word("extent");
        let step = self.word("step");
        let wide = self.rd3("cvt.u64.u32", &[&extent]);
        let mut v = v.reg;
        if ty.signed() {
            let moved = self.rd3("add.s64", &[&v, &wide]);
            let below = self.test("lt.s64", &v, "0");
            v = self.rd3("selp.b64", &[&moved, &v, &below]);
            v = self.rd3("max.s64", &[&v, "0"]);
        }
        let last = self.rd3("sub.s64", &[&wide, "1"]);
        let v = self.rd3("min.u64", &[&v, &last]);
        let v = self.r3("cvt.u32.u64", &[&v]);
        self.r3("mad.lo.s32", &[&v, &step, at])
    }
}

/// The updates `src` written into the dense `out` at `index` along one axis, or combined with
/// what is there. Parameters: `(out, src, index, n, extent, step, shape, strides0, strides1,
/// strides2)` for the output, the indices and the updates, as in [`gather`]. Combining takes
/// elements of two bytes or more.
pub fn scatter(
    name: &str,
    ty: Element,
    how: Option<Combine>,
    index: Element,
    dims: usize,
) -> Kernel {
    let mut b = Builder::default();
    let i = b.thread_index();
    let n = b.word("n");
    let done = b.label();
    b.stop(&i, &n, &done);
    let at = b.locate(&i, dims, &["0".into(), "1".into(), "2".into()]);
    let to = b.indexed(index, &at[1], &at[0]);
    let src = b.pointer("src");
    let src = b.address(&src, &at[2], ty.size());
    let v = b.load_element(ty, &src);
    let out = b.pointer("out");
    let out = b.address(&out, &to, ty.size());
    match how {
        None => b.store_element(&out, &v),
        Some(how) => b.combine_atomically(how, &out, &v),
    }
    b.at(&done);
    b.i("ret");
    let mut params = params(&["out", "src", "index"], &["n", "extent", "step"]);
    params.extend(["shape", "strides0", "strides1", "strides2"].map(vector));
    kernel(b, name, &params, None)
}

impl Builder {
    fn combine_atomically(&mut self, how: Combine, addr: &str, v: &Value) {
        let ty = v.ty;
        let bits = 8 * ty.size();
        let (again, end) = (self.label(), self.label());
        let raw = |b: &mut Self| match bits {
            16 => b.h(),
            32 => b.r(),
            _ => b.rd(),
        };
        let old = raw(self);
        self.i(format!("ld.global.b{bits} {old}, [{addr}]"));
        self.at(&again);
        let current = self.unpack_bits(ty, &old);
        let sum = self.combine(how, &current, v);
        let new = self.raw_bits(&sum);
        let seen = raw(self);
        self.i(format!(
            "atom.global.cas.b{bits} {seen}, [{addr}], {old}, {new}"
        ));
        let (a, b) = if bits == 16 {
            (
                self.r3("cvt.u32.u16", &[&seen]),
                self.r3("cvt.u32.u16", &[&old]),
            )
        } else {
            (seen.clone(), old.clone())
        };
        let same = self.test(&format!("eq.b{}", bits.max(32)), &a, &b);
        self.i(format!("@{same} bra {end}"));
        self.i(format!("mov.b{bits} {old}, {seen}"));
        self.i(format!("bra {again}"));
        self.at(&end);
    }

    /// The value whose stored bits are in `raw`, a register of the element's size.
    fn unpack_bits(&mut self, ty: Element, raw: &str) -> Value {
        let reg = match ty {
            Element::F32 => self.f3("mov.b32", &[raw]),
            Element::F16 => self.f3("cvt.f32.f16", &[raw]),
            Element::BF16 => {
                let r = self.r3("cvt.u32.u16", &[raw]);
                let r = self.r3("shl.b32", &[&r, "16"]);
                self.f3("mov.b32", &[&r])
            }
            Element::U16 => self.r3("cvt.u32.u16", &[raw]),
            Element::I16 => self.r3("cvt.s32.s16", &[raw]),
            _ => raw.to_string(),
        };
        Value { reg, ty }
    }

    fn raw_bits(&mut self, v: &Value) -> String {
        let half = |b: &mut Self, op: &str| {
            let h = b.h();
            b.emit(h, op, &[&v.reg])
        };
        match v.ty {
            Element::F32 => self.r3("mov.b32", &[&v.reg]),
            Element::F16 => half(self, "cvt.rn.f16.f32"),
            Element::BF16 => half(self, "cvt.rn.bf16.f32"),
            Element::U16 | Element::I16 => half(self, "cvt.u16.u32"),
            _ => v.reg.clone(),
        }
    }
}

/// The running combination of dense `rows` of `len`, [`THREADS`] elements per block. `start`
/// holds what precedes each block's elements in its row, `[rows, ⌈len / THREADS⌉]`, or nothing
/// if `first`. Without `inclusive` an element is left out of its own result.
/// Parameters: `(out, x, start, len)`.
pub fn scan(name: &str, how: Combine, ty: Element, first: bool, inclusive: bool) -> Kernel {
    let mut b = Builder::default();
    let [lane, block, row] =
        ["%tid.x", "%ctaid.x", "%ctaid.y"].map(|source| b.r3("mov.u32", &[source]));
    let len = b.word("len");
    let i = b.r3("mad.lo.u32", &[&block, &THREADS.to_string(), &lane]);
    let inside = b.test("lt.u32", &i, &len);
    let start = b.r3("mul.lo.u32", &[&row, &len]);
    let at = b.r3("add.u32", &[&start, &i]);
    let total = b.constant(ty, &how.identity(ty));
    let skip = b.label();
    b.i(format!("@!{inside} bra {skip}"));
    let x = b.pointer("x");
    let x = b.address(&x, &at, ty.size());
    let v = b.load_element(ty, &x);
    b.assign(&total, &v);
    b.at(&skip);
    // Without its own element, a lane takes the value of the lane before it.
    let (store, size) = slot(ty);
    let base = b.r3("mov.u32", &["partial"]);
    let mine = b.r3("mad.lo.u32", &[&lane, &size.to_string(), &base]);
    let zero = if store == "f32" { "0f00000000" } else { "0" };
    let before = |b: &mut Builder, by: &str, otherwise: &Value, join: bool| {
        // `total` of the lane `by` below, if there is one.
        b.i(format!("st.shared.{store} [{mine}], {}", total.reg));
        b.i("bar.sync 0");
        let end = b.label();
        let none = b.test("lt.u32", &lane, by);
        let value = b.constant(ty, zero);
        b.assign(&value, otherwise);
        b.i(format!("@{none} bra {end}"));
        let back = b.r3("mul.lo.u32", &[by, &size.to_string()]);
        let other = b.r3("sub.u32", &[&mine, &back]);
        b.i(format!("ld.shared.{store} {}, [{other}]", value.reg));
        if join {
            let sum = b.combine(how, &value, &total);
            b.assign(&value, &sum);
        }
        b.at(&end);
        b.i("bar.sync 0");
        b.assign(&total, &value);
    };
    if !inclusive {
        let nothing = b.constant(ty, &how.identity(ty));
        before(&mut b, "1", &nothing, false);
    }
    for step in 0..THREADS.ilog2() {
        let by = (1u32 << step).to_string();
        let alone = total.clone();
        before(&mut b, &by, &alone, true);
    }
    if !first {
        let blocks = b.r3("add.u32", &[&len, &(THREADS - 1).to_string()]);
        let blocks = b.r3("shr.u32", &[&blocks, &THREADS.ilog2().to_string()]);
        let at = b.r3("mad.lo.u32", &[&row, &blocks, &block]);
        let prior = b.pointer("start");
        let prior = b.address(&prior, &at, ty.size());
        let prior = b.load_element(ty, &prior);
        let sum = b.combine(how, &prior, &total);
        b.assign(&total, &sum);
    }
    b.i(format!("@!{inside} ret"));
    let out = b.pointer("out");
    let out = b.address(&out, &at, ty.size());
    b.store_element(&out, &total);
    b.i("ret");
    let shared = format!(".shared .align 8 .b8 partial[{}];", size * THREADS);
    kernel(
        b,
        name,
        &params(&["out", "x", "start"], &["len"]),
        Some(&shared),
    )
}

/// Keys that order like the elements: unsigned, equal for both zeros, and largest for NaN.
/// Eight-byte integers take eight bytes and others four.
/// Parameters: `(out, x, n)`.
pub fn sort_keys(name: &str, ty: Element) -> Kernel {
    let mut b = Builder::default();
    let i = b.thread_index();
    let n = b.word("n");
    let done = b.label();
    b.stop(&i, &n, &done);
    let x = b.pointer("x");
    let x = b.address(&x, &i, ty.size());
    let v = b.load_element(ty, &x);
    let key = b.order_key(&v, false);
    let out = b.pointer("out");
    let out = b.address(&out, &i, key.ty.size());
    b.store_element(&out, &key);
    b.at(&done);
    b.i("ret");
    kernel(b, name, &params(&["out", "x"], &["n"]), None)
}

impl Builder {
    /// An unsigned key that orders like the value, or the other way around with `reverse`:
    /// equal for both zeros, and largest for NaN either way.
    fn order_key(&mut self, v: &Value, reverse: bool) -> Value {
        let ty = v.ty;
        let wide = ty.size() == 8;
        let (bits, sign) = if wide {
            ("b64", "0x8000000000000000")
        } else {
            ("b32", "0x80000000")
        };
        let mut key = if ty.float().is_some() {
            // Adding zero turns −0 into 0.
            let v = self.f3("add.rn.f32", &[&v.reg, &c32(0.)]);
            let raw = self.r3("mov.b32", &[&v]);
            let negative = self.r3("shr.s32", &[&raw, "31"]);
            let flip = self.r3("or.b32", &[&negative, sign]);
            self.r3("xor.b32", &[&raw, &flip])
        } else if ty.signed() {
            let to = if wide { self.rd() } else { self.r() };
            self.emit(to, &format!("xor.{bits}"), &[&v.reg, sign])
        } else {
            v.reg.clone()
        };
        if reverse {
            let to = if wide { self.rd() } else { self.r() };
            key = self.emit(to, &format!("not.{bits}"), &[&key]);
        }
        if ty.float().is_some() {
            let nan = self.test("nan.f32", &v.reg, &v.reg);
            key = self.r3("selp.b32", &["0xffffffff", &key, &nan]);
        }
        Value {
            reg: key,
            ty: if wide { Element::U64 } else { Element::U32 },
        }
    }
}

/// Threads per row of [`arg_reduce`] at most.
pub const ARG_THREADS: usize = 1024;

/// The index of the largest value of each dense row, or with `least` of the smallest: the first
/// of equal ones, and the first NaN if there is one. One block per row, of a power of two up to
/// [`ARG_THREADS`] threads. Each step loads four values per thread at once, so a wide row does
/// not wait on every value. Parameters: `(out, x, len)`.
pub fn arg_reduce(name: &str, ty: Element, least: bool) -> Kernel {
    let mut b = Builder::default();
    let [lane, threads, row] =
        ["%tid.x", "%ntid.x", "%ctaid.x"].map(|source| b.r3("mov.u32", &[source]));
    let len = b.word("len");
    let last = b.r3("sub.u32", &[&len, "1"]);
    let start = b.r3("mul.lo.u32", &[&row, &len]);
    let x = b.pointer("x");
    let x = b.address(&x, &start, ty.size());
    let key = if ty.size() == 8 {
        Element::U64
    } else {
        Element::U32
    };
    let (best, at) = (b.constant(key, "0"), b.r3("mov.u32", &[&len]));
    // The candidate replaces a smaller key, or an equal one further on.
    let keep = |b: &mut Builder, value: &Value, index: &str| {
        let above = b.test(&format!("gt.{}", key.register()), &value.reg, &best.reg);
        let tie = b.test(&format!("eq.{}", key.register()), &value.reg, &best.reg);
        let first = b.test("lt.u32", index, &at);
        let tie = b.p3("and.pred", &[&tie, &first]);
        let win = b.p3("or.pred", &[&above, &tie]);
        let bits = 8 * key.size();
        b.i(format!(
            "selp.b{bits} {}, {}, {}, {win}",
            best.reg, value.reg, best.reg
        ));
        b.i(format!("selp.b32 {at}, {index}, {at}, {win}"));
    };
    let i = b.r3("shl.b32", &[&lane, "2"]);
    let stride = b.r3("shl.b32", &[&threads, "2"]);
    let (scan, tree, next, end) = (b.label(), b.label(), b.label(), b.label());
    b.at(&scan);
    b.stop(&i, &len, &tree);
    let four: Vec<(Value, String)> = (0..4)
        .map(|k| {
            // Past the end the last value repeats, which changes nothing.
            let index = b.r3("add.u32", &[&i, &k.to_string()]);
            let index = b.r3("min.u32", &[&index, &last]);
            let addr = b.address(&x, &index, ty.size());
            (b.load_element(ty, &addr), index)
        })
        .collect();
    for (value, index) in &four {
        let value = b.order_key(value, least);
        keep(&mut b, &value, index);
    }
    b.i(format!("add.u32 {i}, {i}, {stride}"));
    b.i(format!("bra {scan}"));
    b.at(&tree);
    let base = b.r3("mov.u32", &["partial"]);
    let mine = b.r3("mad.lo.u32", &[&lane, "16", &base]);
    let step = b.r3("shr.u32", &[&threads, "1"]);
    let top = b.label();
    b.at(&top);
    let done = b.test("eq.u32", &step, "0");
    b.i(format!("@{done} bra {end}"));
    b.i(format!(
        "st.shared.{} [{mine}], {}",
        key.register(),
        best.reg
    ));
    b.i(format!("st.shared.u32 [{mine}+8], {at}"));
    b.i("bar.sync 0");
    b.stop(&lane, &step, &next);
    let other = b.r3("mad.lo.u32", &[&step, "16", &mine]);
    let value = b.constant(key, "0");
    b.i(format!(
        "ld.shared.{} {}, [{other}]",
        key.register(),
        value.reg
    ));
    let index = b.r3("ld.shared.u32", &[&format!("[{other}+8]")]);
    keep(&mut b, &value, &index);
    b.at(&next);
    b.i("bar.sync 0");
    b.i(format!("shr.u32 {step}, {step}, 1"));
    b.i(format!("bra {top}"));
    b.at(&end);
    let others = b.test("ne.u32", &lane, "0");
    b.i(format!("@{others} ret"));
    let out = b.pointer("out");
    let out = b.address(&out, &row, 4);
    b.i(format!("st.global.u32 [{out}], {at}"));
    b.i("ret");
    let shared = format!(".shared .align 8 .b8 partial[{}];", 16 * ARG_THREADS);
    kernel(b, name, &params(&["out", "x"], &["len"]), Some(&shared))
}

/// One pass of a stable merge sort of dense rows of `len`: neighboring runs of `run` sorted
/// (key, index) pairs become runs of twice the length. Each thread finds its output's place in
/// both runs. Parameters: `(keys_out, order_out, keys, order, n, len, run)`.
pub fn merge(name: &str, wide: bool) -> Kernel {
    let key = if wide { Element::U64 } else { Element::U32 };
    let less = if wide { "lt.u64" } else { "lt.u32" };
    let mut b = Builder::default();
    let i = b.thread_index();
    let [n, len, run] = ["n", "len", "run"].map(|w| b.word(w));
    let done = b.label();
    b.stop(&i, &n, &done);
    let [keys_out, order_out, keys, order] =
        ["keys_out", "order_out", "keys", "order"].map(|p| b.pointer(p));
    // The pair of runs: a = [base, base + na), b = [base + na, base + na + nb).
    let row = b.r3("div.u32", &[&i, &len]);
    let row = b.r3("mul.lo.u32", &[&row, &len]);
    let column = b.r3("sub.u32", &[&i, &row]);
    let pair = b.r3("shl.b32", &[&run, "1"]);
    let mask = b.r3("sub.u32", &[&pair, "1"]);
    let d = b.r3("and.b32", &[&column, &mask]);
    let base = b.r3("sub.u32", &[&column, &d]);
    let left = b.r3("sub.u32", &[&len, &base]);
    let na = b.r3("min.u32", &[&run, &left]);
    let rest = b.r3("sub.u32", &[&left, &na]);
    let nb = b.r3("min.u32", &[&run, &rest]);
    let base = b.r3("add.u32", &[&base, &row]);
    let a = b.address(&keys, &base, key.size());
    let at_b = b.r3("add.u32", &[&base, &na]);
    let other = b.address(&keys, &at_b, key.size());
    // The number of outputs before `d` that come from a: the least x with
    // a[x] > b[d − 1 − x], in [max(0, d − nb), min(d, na)].
    let under = b.r3("sub.s32", &[&d, &nb]);
    let low = b.r3("max.s32", &[&under, "0"]);
    let high = b.r3("min.u32", &[&d, &na]);
    let (top, found) = (b.label(), b.label());
    b.at(&top);
    b.stop(&low, &high, &found);
    let middle = b.r3("add.u32", &[&low, &high]);
    let middle = b.r3("shr.u32", &[&middle, "1"]);
    let mirror = b.r3("sub.u32", &[&d, &middle]);
    let mirror = b.r3("sub.u32", &[&mirror, "1"]);
    let x = b.address(&a, &middle, key.size());
    let x = b.load_element(key, &x);
    let y = b.address(&other, &mirror, key.size());
    let y = b.load_element(key, &y);
    let past = b.test(less, &y.reg, &x.reg);
    let next = b.r3("add.u32", &[&middle, "1"]);
    b.i(format!("selp.b32 {high}, {middle}, {high}, {past}"));
    b.i(format!("selp.b32 {low}, {low}, {next}, {past}"));
    b.i(format!("bra {top}"));
    b.at(&found);
    // Take a[low] unless a is used up or b[d − low] is less.
    let second = b.r3("sub.u32", &[&d, &low]);
    let (use_b, decided) = (b.p(), b.label());
    b.i(format!("setp.ge.u32 {use_b}, {low}, {na}"));
    b.i(format!("@{use_b} bra {decided}"));
    let empty = b.test("ge.u32", &second, &nb);
    b.i(format!("@{empty} bra {decided}"));
    let x = b.address(&a, &low, key.size());
    let x = b.load_element(key, &x);
    let y = b.address(&other, &second, key.size());
    let y = b.load_element(key, &y);
    b.i(format!("setp.{less} {use_b}, {}, {}", y.reg, x.reg));
    b.at(&decided);
    let from_a = b.r3("add.u32", &[&base, &low]);
    let from_b = b.r3("add.u32", &[&at_b, &second]);
    let from = b.r3("selp.b32", &[&from_b, &from_a, &use_b]);
    for (source, target, ty) in [(&keys, &keys_out, key), (&order, &order_out, Element::U32)] {
        let x = b.address(source, &from, ty.size());
        let x = b.load_element(ty, &x);
        let y = b.address(target, &i, ty.size());
        b.store_element(&y, &x);
    }
    b.at(&done);
    b.i("ret");
    let pointers = ["keys_out", "order_out", "keys", "order"];
    kernel(b, name, &params(&pointers, &["n", "len", "run"]), None)
}

/// `start + step · (i mod period)` in f64, rounded once. Parameters:
/// `(out, n, period, start, step)`.
pub fn arange(name: &str, ty: Element) -> Kernel {
    let mut b = Builder::default();
    let i = b.thread_index();
    let [n, period] = ["n", "period"].map(|w| b.word(w));
    let done = b.label();
    b.stop(&i, &n, &done);
    let at = b.r3("rem.u32", &[&i, &period]);
    let [start, step] = ["start", "step"].map(|p| b.d3("ld.param.f64", &[&format!("[{p}]")]));
    let x = b.d3("cvt.rn.f64.u32", &[&at]);
    let x = b.d3("fma.rn.f64", &[&x, &step, &start]);
    let v = match ty.float() {
        // Past f32 a half rounds once if the f32 keeps a sticky last bit.
        Some(DType::F16 | DType::BF16) => {
            let f = b.f3("cvt.rz.f32.f64", &[&x]);
            let back = b.d3("cvt.f64.f32", &[&f]);
            let inexact = b.test("neu.f64", &back, &x);
            let bits = b.r3("mov.b32", &[&f]);
            let odd = b.r3("or.b32", &[&bits, "1"]);
            let bits = b.r3("selp.b32", &[&odd, &bits, &inexact]);
            Value {
                reg: b.f3("mov.b32", &[&bits]),
                ty,
            }
        }
        Some(DType::F32) => Value {
            reg: b.f3("cvt.rn.f32.f64", &[&x]),
            ty,
        },
        None if ty == Element::U64 => Value {
            reg: b.rd3("cvt.rzi.u64.f64", &[&x]),
            ty,
        },
        None => {
            let whole = Value {
                reg: b.rd3("cvt.rzi.s64.f64", &[&x]),
                ty: Element::I64,
            };
            b.cast(&whole, ty)
        }
    };
    let out = b.pointer("out");
    let out = b.address(&out, &i, ty.size());
    b.store_element(&out, &v);
    b.at(&done);
    b.i("ret");
    let mut params = params(&["out"], &["n", "period"]);
    params.extend([".param .f64 start".into(), ".param .f64 step".into()]);
    kernel(b, name, &params, None)
}

/// Random bytes, `bytes` per key: words `i` and `half + odd + i` of a key come from the
/// threefry2x32 counter `(i, half + odd + i)`, and an odd count takes its middle word from
/// `(half, 0)`. Parameters: `(out, keys, n, bytes)` for `n` words in all, the keys dense pairs.
/// A partial last word writes its bytes.
pub fn random_bits(name: &str) -> Kernel {
    let mut b = Builder::default();
    let i = b.thread_index();
    let [n, bytes] = ["n", "bytes"].map(|w| b.word(w));
    let done = b.label();
    b.stop(&i, &n, &done);
    let words = b.r3("add.u32", &[&bytes, "3"]);
    let words = b.r3("shr.u32", &[&words, "2"]);
    let row = b.r3("div.u32", &[&i, &words]);
    let back = b.r3("mul.lo.u32", &[&row, &words]);
    let word = b.r3("sub.u32", &[&i, &back]);
    let half = b.r3("shr.u32", &[&words, "1"]);
    let odd = b.r3("and.b32", &[&words, "1"]);
    let upper = b.r3("add.u32", &[&half, &odd]);
    // The counter, and which of its two words this is.
    let second = b.test("ge.u32", &word, &upper);
    let low = b.r3("sub.u32", &[&word, &upper]);
    let c0 = b.r3("selp.b32", &[&low, &word, &second]);
    let c1 = b.r3("add.u32", &[&c0, &upper]);
    let single = b.test("eq.u32", &c0, &half);
    let c1 = b.r3("selp.b32", &["0", &c1, &single]);
    let keys = b.pointer("keys");
    let keys = b.address(&keys, &row, 8);
    let k0 = b.r3("ld.global.u32", &[&format!("[{keys}]")]);
    let k1 = b.r3("ld.global.u32", &[&format!("[{keys}+4]")]);
    let k2 = b.r3("xor.b32", &[&k0, &k1]);
    let k2 = b.r3("xor.b32", &[&k2, "0x1BD11BDA"]);
    let key = [k0, k1, k2];
    let mut x = b.r3("add.u32", &[&c0, &key[0]]);
    let mut y = b.r3("add.u32", &[&c1, &key[1]]);
    for round in 0..5 {
        for by in [[13, 15, 26, 6], [17, 29, 16, 24]][round % 2] {
            x = b.r3("add.u32", &[&x, &y]);
            let turned = b.r3("shf.l.wrap.b32", &[&y, &y, &by.to_string()]);
            y = b.r3("xor.b32", &[&turned, &x]);
        }
        x = b.r3("add.u32", &[&x, &key[(round + 1) % 3]]);
        y = b.r3("add.u32", &[&y, &key[(round + 2) % 3]]);
        y = b.r3("add.u32", &[&y, &(round + 1).to_string()]);
    }
    let v = b.r3("selp.b32", &[&y, &x, &second]);
    let at = b.r3("shl.b32", &[&word, "2"]);
    let left = b.r3("sub.u32", &[&bytes, &at]);
    let start = b.rd3("mul.wide.u32", &[&row, &bytes]);
    let at = b.rd3("cvt.u64.u32", &[&at]);
    let start = b.rd3("add.u64", &[&start, &at]);
    let out = b.pointer("out");
    let out = b.rd3("add.u64", &[&out, &start]);
    // Rows of a size that is not a multiple of four are not aligned.
    let aligned = b.r3("and.b32", &[&bytes, "3"]);
    let whole = b.test("eq.u32", &aligned, "0");
    let slow = b.label();
    b.i(format!("@!{whole} bra {slow}"));
    b.i(format!("st.global.u32 [{out}], {v}"));
    b.i("ret");
    b.at(&slow);
    for k in 0..4 {
        let some = b.test("gt.u32", &left, &k.to_string());
        let byte = b.r3("shr.u32", &[&v, &(8 * k).to_string()]);
        b.i(format!("@{some} st.global.u8 [{out}+{k}], {byte}"));
    }
    b.at(&done);
    b.i("ret");
    kernel(b, name, &params(&["out", "keys"], &["n", "bytes"]), None)
}

/// A packed format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Packing {
    /// `code · scale + bias` with codes of this many bits; scales and biases have the output's
    /// type.
    Affine(u32),
    /// E2M1 values times a power of two (MXFP4).
    Mxfp4,
    /// E4M3 values times a power of two (MXFP8).
    Mxfp8,
}

/// The values of dense packed rows, in groups of `2^group`. Parameters:
/// `(out, codes, scales, biases, n)`; the powers of two are bytes and use no biases.
pub fn unpack(name: &str, to: DType, packing: Packing, group: u32) -> Kernel {
    let bits = match packing {
        Packing::Affine(bits) => bits,
        Packing::Mxfp4 => 4,
        Packing::Mxfp8 => 8,
    };
    if matches!(bits, 4 | 8) && group >= 3 {
        return unpack_words(name, to, packing, bits, group);
    }
    let mut b = Builder::default();
    let i = b.thread_index();
    let n = b.word("n");
    let done = b.label();
    b.stop(&i, &n, &done);
    let g = b.r3("shr.u32", &[&i, &group.to_string()]);
    // A code crosses bytes unless its width divides eight: read the two that hold it.
    let codes = b.pointer("codes");
    let at = b.rd3("mul.wide.u32", &[&i, &bits.to_string()]);
    let byte = b.rd3("shr.u64", &[&at, "3"]);
    let codes = b.rd3("add.u64", &[&codes, &byte]);
    let shift = b.r3("cvt.u32.u64", &[&at]);
    let shift = b.r3("and.b32", &[&shift, "7"]);
    let mut code = b.r3("ld.global.u8", &[&format!("[{codes}]")]);
    if !8u32.is_multiple_of(bits) {
        let end = b.r3("add.u32", &[&shift, &bits.to_string()]);
        let crosses = b.test("gt.u32", &end, "8");
        let high = b.r3("mov.u32", &["0"]);
        b.i(format!("@{crosses} ld.global.u8 {high}, [{codes}+1]"));
        let high = b.r3("shl.b32", &[&high, "8"]);
        code = b.r3("or.b32", &[&code, &high]);
    }
    let code = b.r3("shr.u32", &[&code, &shift]);
    let code = b.r3("and.b32", &[&code, &((1 << bits) - 1).to_string()]);
    let scales = b.pointer("scales");
    let y = match packing {
        Packing::Affine(_) => {
            let scale = b.address(&scales, &g, to.size());
            let scale = b.load(to, &scale);
            let biases = b.pointer("biases");
            let bias = b.address(&biases, &g, to.size());
            let bias = b.load(to, &bias);
            let code = b.f3("cvt.rn.f32.u32", &[&code]);
            let product = b.f3("mul.rn.f32", &[&code, &scale]);
            let product = b.round(to, &product);
            b.f3("add.rn.f32", &[&product, &bias])
        }
        Packing::Mxfp4 | Packing::Mxfp8 => {
            let scale = b.address(&scales, &g, 1);
            let e = b.r3("ld.global.u8", &[&format!("[{scale}]")]);
            let v = b.mx_magnitude(&code, packing == Packing::Mxfp4);
            let power = b.mx_power(&e);
            b.f3("mul.rn.f32", &[&v, &power])
        }
    };
    let out = b.pointer("out");
    let out = b.address(&out, &i, to.size());
    b.store(to, &out, &y);
    b.at(&done);
    b.i("ret");
    let pointers = ["out", "codes", "scales", "biases"];
    kernel(b, name, &params(&pointers, &["n"]), None)
}

/// [`unpack`] for four and eight bits: a thread per word of codes, which share a group.
fn unpack_words(name: &str, to: DType, packing: Packing, bits: u32, group: u32) -> Kernel {
    let mut b = Builder::default();
    let i = b.thread_index();
    let n = b.word("n");
    let count = 32 / bits;
    let first = b.r3("shl.b32", &[&i, &count.ilog2().to_string()]);
    let done = b.label();
    b.stop(&first, &n, &done);
    let g = b.r3("shr.u32", &[&first, &group.to_string()]);
    let codes = b.pointer("codes");
    let word = b.address(&codes, &i, 4);
    let word = b.r3("ld.global.u32", &[&format!("[{word}]")]);
    let scales = b.pointer("scales");
    let (scale, bias) = if let Packing::Affine(_) = packing {
        let scale = b.address(&scales, &g, to.size());
        let biases = b.pointer("biases");
        let bias = b.address(&biases, &g, to.size());
        (b.load(to, &scale), Some(b.load(to, &bias)))
    } else {
        let scale = b.address(&scales, &g, 1);
        let e = b.r3("ld.global.u8", &[&format!("[{scale}]")]);
        (b.mx_power(&e), None)
    };
    let values: Vec<String> = (0..count)
        .map(|j| {
            let code = b.r3("shr.u32", &[&word, &(bits * j).to_string()]);
            let code = b.r3("and.b32", &[&code, &((1 << bits) - 1).to_string()]);
            let Some(bias) = &bias else {
                let v = b.mx_magnitude(&code, packing == Packing::Mxfp4);
                return b.f3("mul.rn.f32", &[&v, &scale]);
            };
            let code = b.f3("cvt.rn.f32.u32", &[&code]);
            let product = b.f3("mul.rn.f32", &[&code, &scale]);
            let product = b.round(to, &product);
            b.f3("add.rn.f32", &[&product, bias])
        })
        .collect();
    let out = b.pointer("out");
    let out = b.address(&out, &first, to.size());
    let words = match to {
        DType::F32 => values,
        _ => values
            .chunks(2)
            .map(|v| {
                let cvt = format!("cvt.rn.{}x2.f32", to.name());
                b.r3(&cvt, &[&v[1], &v[0]])
            })
            .collect(),
    };
    for (j, part) in words.chunks(4).enumerate() {
        b.i(format!(
            "st.global.v{}.b32 [{out}+{}], {{{}}}",
            part.len(),
            16 * j,
            part.join(", ")
        ));
    }
    b.at(&done);
    b.i("ret");
    let pointers = ["out", "codes", "scales", "biases"];
    kernel(b, name, &params(&pointers, &["n"]), None)
}

impl Builder {
    /// The E2M1 (`four`) or E4M3 value of `code`.
    pub(super) fn mx_magnitude(&mut self, code: &str, four: bool) -> String {
        // The magnitude's bits as an f32's exponent and mantissa, a denormal of its format too:
        // exact as an f32 denormal, rescaled by a power of two.
        let (magnitude, up, sign, by) = if four {
            ("7", "22", "28", 126)
        } else {
            ("127", "20", "24", 120)
        };
        let m = self.r3("and.b32", &[code, magnitude]);
        let bits = self.r3("shl.b32", &[&m, up]);
        let v = self.f3("mov.b32", &[&bits]);
        let rescale = f32::from_bits((by + 127) << 23);
        let v = self.f3("mul.rn.f32", &[&v, &c32(rescale)]);
        let s = self.r3("shl.b32", &[code, sign]);
        let s = self.r3("and.b32", &[&s, "0x80000000"]);
        let bits = self.r3("mov.b32", &[&v]);
        let bits = self.r3("or.b32", &[&bits, &s]);
        let v = self.f3("mov.b32", &[&bits]);
        if four {
            return v;
        }
        let nan = self.test("eq.u32", &m, "127");
        self.f3("selp.f32", &[&c32(f32::NAN), &v, &nan])
    }

    /// `2^(e − 127)`, whose lowest value is a denormal and highest a NaN.
    pub(super) fn mx_power(&mut self, e: &str) -> String {
        let power = self.r3("shl.b32", &[e, "23"]);
        let lowest = self.test("eq.u32", e, "0");
        let power = self.r3("selp.b32", &["0x00400000", &power, &lowest]);
        let highest = self.test("eq.u32", e, "255");
        let power = self.r3("selp.b32", &["0x7fc00000", &power, &highest]);
        self.f3("mov.b32", &[&power])
    }
}

/// Most elements of a row of [`top_values`].
pub const ROUTE_THREADS: usize = 1024;

/// For each dense row of `n` values the `k` largest in ascending order, equal ones by index and
/// NaN last: their indices, and the values, divided by their sum if `normalize`. One block of
/// `threads`, a multiple of 32, per row. A thread places its element by counting those before
/// it. Parameters: `(indices, values, x, n, k)`.
pub fn top_values(name: &str, ty: DType, threads: usize, normalize: bool) -> Kernel {
    let mut b = Builder::default();
    let (row, i) = (b.r3("mov.u32", &["%ctaid.x"]), b.r3("mov.u32", &["%tid.x"]));
    let [n, k] = ["n", "k"].map(|w| b.word(w));
    let [x, indices, values] = ["x", "indices", "values"].map(|p| b.pointer(p));
    let at = b.r3("mad.lo.u32", &[&row, &n, &i]);
    let at = b.address(&x, &at, ty.size());
    // Keys order as signed integers. Threads past the row have the largest.
    let key = b.r3("mov.u32", &["0x7FFFFFFF"]);
    let value = b.f3("mov.f32", &[&c32(0.)]);
    let outside = b.test("ge.u32", &i, &n);
    let loaded = b.label();
    b.i(format!("@{outside} bra {loaded}"));
    let x = b.load(ty, &at);
    b.i(format!("mov.f32 {value}, {x}"));
    let bits = b.r3("mov.b32", &[&x]);
    let mirrored = b.r3("sub.s32", &["0x80000000", &bits]);
    let negative = b.test("lt.s32", &bits, "0");
    b.i(format!("selp.b32 {key}, {mirrored}, {bits}, {negative}"));
    let nan = b.test("nan.f32", &x, &x);
    b.i(format!("selp.b32 {key}, 0x7FFFFFFE, {key}, {nan}"));
    b.at(&loaded);
    let base = b.r3("mov.u32", &["keys"]);
    let slot = b.r3("mad.lo.u32", &[&i, "4", &base]);
    b.i(format!("st.shared.u32 [{slot}], {key}"));
    b.i("bar.sync 0");
    let (placed, done) = (b.label(), b.label());
    b.i(format!("@{outside} bra {placed}"));
    // An element before this one comes first if it is not greater, one after it if it is less.
    let next = b.r3("add.u32", &[&key, "1"]);
    let rank = b.r3("mov.u32", &["0"]);
    let [j, ahead, from] = ["0", &i, &base].map(|v| b.r3("mov.u32", &[v]));
    let top = b.label();
    b.at(&top);
    for part in (0..8).step_by(4) {
        let keys: [String; 4] = std::array::from_fn(|_| b.r());
        b.i(format!(
            "ld.shared.v4.u32 {{{}}}, [{from}+{}]",
            keys.join(", "),
            4 * part
        ));
        for (lane, other) in keys.iter().enumerate() {
            let before = b.test("gt.s32", &ahead, &(part + lane).to_string());
            let bound = b.r3("selp.b32", &[&next, &key, &before]);
            let first = b.r3("set.lt.u32.s32", &[other, &bound]);
            b.i(format!("sub.u32 {rank}, {rank}, {first}"));
        }
    }
    b.i(format!("add.u32 {from}, {from}, 32"));
    b.i(format!("sub.u32 {ahead}, {ahead}, 8"));
    b.i(format!("add.u32 {j}, {j}, 8"));
    let more = b.test("lt.u32", &j, &n);
    b.i(format!("@{more} bra {top}"));
    let least = b.r3("sub.u32", &[&n, &k]);
    let place = b.r3("sub.u32", &[&rank, &least]);
    let low = b.test("lt.u32", &rank, &least);
    b.i(format!("@{low} bra {placed}"));
    let to = b.r3("mad.lo.u32", &[&row, &k, &place]);
    let to_index = b.address(&indices, &to, 4);
    b.i(format!("st.global.u32 [{to_index}], {i}"));
    if normalize {
        let slot = b.r3("mad.lo.u32", &[&place, "4", &base]);
        b.i(format!("st.shared.f32 [{slot}+{}], {value}", 4 * threads));
        b.at(&placed);
        b.i("bar.sync 0");
        b.stop(&i, &k, &done);
        let sum = b.f3("mov.f32", &[&c32(0.)]);
        let [j, from] = ["0", &base].map(|v| b.r3("mov.u32", &[v]));
        let (top, own) = (b.label(), b.f());
        b.at(&top);
        let v = b.f3("ld.shared.f32", &[&format!("[{from}+{}]", 4 * threads)]);
        b.i(format!("add.rn.f32 {sum}, {sum}, {v}"));
        b.i(format!("add.u32 {from}, {from}, 4"));
        b.i(format!("add.u32 {j}, {j}, 1"));
        let more = b.test("lt.u32", &j, &k);
        b.i(format!("@{more} bra {top}"));
        let slot = b.r3("mad.lo.u32", &[&i, "4", &base]);
        b.i(format!("ld.shared.f32 {own}, [{slot}+{}]", 4 * threads));
        let sum = b.round(ty, &sum);
        let share = b.f3("div.rn.f32", &[&own, &sum]);
        let to = b.r3("mad.lo.u32", &[&row, &k, &i]);
        let to = b.address(&values, &to, ty.size());
        b.store(ty, &to, &share);
    } else {
        let to = b.address(&values, &to, ty.size());
        b.store(ty, &to, &value);
        b.at(&placed);
    }
    b.at(&done);
    b.i("ret");
    let shared = format!(".shared .align 16 .b8 keys[{}];", 8 * threads);
    let params = params(&["indices", "values", "x"], &["n", "k"]);
    kernel(b, name, &params, Some(&shared))
}

/// Batched products of small dense matrices, `out[b, i, j] = Σₖ x[b, i, k] · y[b, k, j]`: one
/// thread per output. Parameters: `(out, x, y, n, rows, cols, depth)`.
pub fn small_products(name: &str, ty: DType) -> Kernel {
    let mut b = Builder::default();
    let i = b.thread_index();
    let [n, rows, cols, depth] = ["n", "rows", "cols", "depth"].map(|w| b.word(w));
    let done = b.label();
    b.stop(&i, &n, &done);
    let line = b.r3("div.u32", &[&i, &cols]);
    let back = b.r3("mul.lo.u32", &[&line, &cols]);
    let col = b.r3("sub.u32", &[&i, &back]);
    let batch = b.r3("div.u32", &[&line, &rows]);
    let at_x = b.r3("mul.lo.u32", &[&line, &depth]);
    let at_y = b.r3("mul.lo.u32", &[&batch, &depth]);
    let at_y = b.r3("mad.lo.u32", &[&at_y, &cols, &col]);
    let (x, y) = (b.pointer("x"), b.pointer("y"));
    let (x, y) = (
        b.address(&x, &at_x, ty.size()),
        b.address(&y, &at_y, ty.size()),
    );
    let pitch = b.rd3("mul.wide.u32", &[&cols, &ty.size().to_string()]);
    let sum = b.f3("mov.f32", &[&c32(0.)]);
    let k = b.r3("mov.u32", &["0"]);
    let (top, end) = (b.label(), b.label());
    b.at(&top);
    b.stop(&k, &depth, &end);
    let (u, v) = (b.load(ty, &x), b.load(ty, &y));
    b.i(format!("fma.rn.f32 {sum}, {u}, {v}, {sum}"));
    b.i(format!("add.u64 {x}, {x}, {}", ty.size()));
    b.i(format!("add.u64 {y}, {y}, {pitch}"));
    b.i(format!("add.u32 {k}, {k}, 1"));
    b.i(format!("bra {top}"));
    b.at(&end);
    let out = b.pointer("out");
    let out = b.address(&out, &i, ty.size());
    b.store(ty, &out, &sum);
    b.at(&done);
    b.i("ret");
    let words = ["n", "rows", "cols", "depth"];
    kernel(b, name, &params(&["out", "x", "y"], &words), None)
}

/// The steps of `alpha · x + beta · y` over inputs `x` and `y`.
pub fn axpby(ty: DType, alpha: f32, beta: f32) -> Vec<(Step, Vec<Arg>)> {
    let times = |k, by| {
        (
            Step::Binary(Binary::Multiply),
            vec![Arg::Input(k), Arg::Constant(ty, by)],
        )
    };
    vec![
        times(0, alpha),
        times(1, beta),
        (Step::Binary(Binary::Add), vec![Arg::Step(0), Arg::Step(1)]),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuda::elementwise::{Unary, elementwise};

    /// Every register and label is defined, and names are unique. `NUVEC_PTX_DIR` takes the
    /// modules for an assembler.
    #[test]
    fn kernels_are_complete() {
        let dir = std::env::var_os("NUVEC_PTX_DIR");
        let mut names = std::collections::HashSet::new();
        for k in samples() {
            assert!(names.insert(k.name.clone()), "{} repeats", k.name);
            for target in k.ptx.split("bra ").skip(1) {
                let label = target.split(';').next().unwrap();
                assert!(
                    k.ptx.contains(&format!("\n{label}:")),
                    "{}: {label}",
                    k.name
                );
            }
            if let Some(dir) = &dir {
                let file = std::path::Path::new(dir).join(format!("{}.ptx", k.name));
                std::fs::write(file, &k.ptx).unwrap();
            }
        }
        assert!(names.len() > 500, "{}", names.len());
    }

    /// Every kernel of this module and [`super::super::elementwise`].
    fn samples() -> Vec<Kernel> {
        use crate::cuda::elementwise::Layout::{Dense, Strided};
        use Element as E;
        let all = [
            E::Bool,
            E::U8,
            E::U16,
            E::U32,
            E::U64,
            E::I8,
            E::I16,
            E::I32,
            E::I64,
            E::F16,
            E::BF16,
            E::F32,
        ];
        let mut out = Vec::new();
        let how = [Combine::Sum, Combine::Prod, Combine::Max, Combine::Min];
        for ty in all {
            let float = ty.float();
            let n = format!("{ty:?}").to_lowercase();
            for h in how {
                out.push(reduce(&format!("reduce_{h:?}_{n}"), h, ty, ty));
                out.push(scan(&format!("scan_{h:?}_{n}"), h, ty, false, false));
                if ty.size() > 1 {
                    out.push(scatter(
                        &format!("scatter_{h:?}_{n}"),
                        ty,
                        Some(h),
                        E::I32,
                        3,
                    ));
                }
            }
            out.push(sort_keys(&format!("keys_{n}"), ty));
            out.push(arg_reduce(&format!("argmax_{n}"), ty, false));
            out.push(arg_reduce(&format!("argmin_{n}"), ty, true));
            out.push(arange(&format!("arange_{n}"), ty));
            out.push(gather(&format!("gather_{n}"), ty.size(), ty_index(ty), 3));
            for to in all {
                let name = format!("cast_{n}_{}", format!("{to:?}").to_lowercase());
                let steps = [(Step::Cast(to), vec![Arg::Input(0)])];
                out.push(elementwise(&name, &[(ty, Dense)], &steps, Strided, 4));
            }
            for op in BINARY {
                if (float.is_some() && op.integers_only()) || (float.is_none() && op.floats_only())
                {
                    continue;
                }
                out.push(elementwise(
                    &format!("binary_{op:?}_{n}"),
                    &[(ty, Strided), (ty, Dense)],
                    &[(Step::Binary(op), vec![Arg::Input(0), Arg::Input(1)])],
                    Dense,
                    3,
                ));
            }
            for op in UNARY {
                let bits = matches!(op, Unary::BitwiseInvert);
                let any = matches!(op, Unary::Abs | Unary::Negative);
                if bits && float.is_some() || !bits && !any && float.is_none() {
                    continue;
                }
                out.push(elementwise(
                    &format!("unary_{op:?}_{n}"),
                    &[(ty, Dense)],
                    &[(Step::Unary(op), vec![Arg::Input(0)])],
                    Dense,
                    0,
                ));
            }
        }
        for ty in [DType::F32, DType::F16, DType::BF16] {
            let n = format!("{ty:?}").to_lowercase();
            out.push(small_products(&format!("products_{n}"), ty));
            out.push(scan(
                &format!("scan_lae_{n}"),
                Combine::LogAddExp,
                ty.into(),
                true,
                true,
            ));
            for p in [2, 3, 4, 5, 6, 8].map(Packing::Affine) {
                out.push(unpack(
                    &format!("unpack_{p:?}_{n}").replace(['(', ')'], ""),
                    ty,
                    p,
                    6,
                ));
            }
            for p in [Packing::Mxfp4, Packing::Mxfp8] {
                out.push(unpack(&format!("unpack_{p:?}_{n}"), ty, p, 5));
            }
        }
        out.push(merge("merge_narrow", false));
        out.push(merge("merge_wide", true));
        out.push(random_bits("random_bits"));
        out
    }

    fn ty_index(ty: Element) -> Element {
        if ty.float().is_some() || ty == Element::Bool {
            Element::I32
        } else {
            ty
        }
    }

    const UNARY: [Unary; 29] = [
        Unary::Negative,
        Unary::Abs,
        Unary::Exp,
        Unary::Expm1,
        Unary::Log,
        Unary::Log2,
        Unary::Log10,
        Unary::Log1p,
        Unary::Sqrt,
        Unary::Rsqrt,
        Unary::Sigmoid,
        Unary::Erf,
        Unary::ErfInv,
        Unary::Sin,
        Unary::Cos,
        Unary::Tan,
        Unary::Sinh,
        Unary::Cosh,
        Unary::Tanh,
        Unary::ArcSin,
        Unary::ArcCos,
        Unary::ArcTan,
        Unary::ArcSinh,
        Unary::ArcCosh,
        Unary::ArcTanh,
        Unary::Floor,
        Unary::Ceil,
        Unary::Round,
        Unary::BitwiseInvert,
    ];

    const BINARY: [Binary; 22] = [
        Binary::Add,
        Binary::Subtract,
        Binary::Multiply,
        Binary::Divide,
        Binary::Maximum,
        Binary::Minimum,
        Binary::FloorDivide,
        Binary::Remainder,
        Binary::Power,
        Binary::ArcTan2,
        Binary::LogAddExp,
        Binary::Equal,
        Binary::NotEqual,
        Binary::Less,
        Binary::LessEqual,
        Binary::Greater,
        Binary::GreaterEqual,
        Binary::BitwiseAnd,
        Binary::BitwiseOr,
        Binary::BitwiseXor,
        Binary::LeftShift,
        Binary::RightShift,
    ];

    impl Binary {
        fn integers_only(self) -> bool {
            matches!(
                self,
                Self::BitwiseAnd
                    | Self::BitwiseOr
                    | Self::BitwiseXor
                    | Self::LeftShift
                    | Self::RightShift
            )
        }
        fn floats_only(self) -> bool {
            matches!(self, Self::Divide | Self::ArcTan2 | Self::LogAddExp)
        }
    }
}
