//! Element-wise kernels: a graph of unary, binary, select and conversion steps in one kernel,
//! over dense, repeated or strided operands of any element type but float64 and complex64.
//!
//! Half types compute in f32 and round after every step, so a graph has the bits of its steps
//! in separate kernels. Integers up to 32 bits live extended in 32-bit registers. Functions
//! without a fast f32 form compute in f64, which leaves one rounding to f32.

use super::ptx::{Builder, DType, Kernel, MAX_DIMS};

/// An element type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[allow(missing_docs)]
pub enum Element {
    Bool,
    U8,
    U16,
    U32,
    U64,
    I8,
    I16,
    I32,
    I64,
    F16,
    BF16,
    F32,
}

impl From<DType> for Element {
    fn from(d: DType) -> Self {
        match d {
            DType::F32 => Self::F32,
            DType::F16 => Self::F16,
            DType::BF16 => Self::BF16,
        }
    }
}

impl Element {
    /// Bytes per element.
    pub fn size(self) -> usize {
        match self {
            Self::Bool | Self::U8 | Self::I8 => 1,
            Self::U16 | Self::I16 | Self::F16 | Self::BF16 => 2,
            Self::U32 | Self::I32 | Self::F32 => 4,
            Self::U64 | Self::I64 => 8,
        }
    }

    /// The floating type, if it is one.
    pub fn float(self) -> Option<DType> {
        Some(match self {
            Self::F32 => DType::F32,
            Self::F16 => DType::F16,
            Self::BF16 => DType::BF16,
            _ => return None,
        })
    }

    pub(super) fn signed(self) -> bool {
        matches!(self, Self::I8 | Self::I16 | Self::I32 | Self::I64)
    }

    /// The integer of `size` bytes: how a kernel that only moves elements sees them.
    pub fn bits(size: usize) -> Self {
        match size {
            1 => Self::U8,
            2 => Self::U16,
            4 => Self::U32,
            _ => Self::U64,
        }
    }

    /// The PTX type of the register that holds a value.
    pub(super) fn register(self) -> &'static str {
        match self {
            Self::F32 | Self::F16 | Self::BF16 => "f32",
            Self::U64 => "u64",
            Self::I64 => "s64",
            Self::I8 | Self::I16 | Self::I32 => "s32",
            Self::Bool | Self::U8 | Self::U16 | Self::U32 => "u32",
        }
    }

    /// The PTX type of a stored integer.
    pub(super) fn stored(self) -> &'static str {
        match self {
            Self::Bool | Self::U8 => "u8",
            Self::I8 => "s8",
            Self::U16 => "u16",
            Self::I16 => "s16",
            _ => self.register(),
        }
    }
}

/// A function of one operand.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[allow(missing_docs)]
pub enum Unary {
    Negative,
    Abs,
    Exp,
    Expm1,
    Log,
    Log2,
    Log10,
    Log1p,
    Sqrt,
    Rsqrt,
    Sigmoid,
    Erf,
    ErfInv,
    Sin,
    Cos,
    Tan,
    Sinh,
    Cosh,
    Tanh,
    ArcSin,
    ArcCos,
    ArcTan,
    ArcSinh,
    ArcCosh,
    ArcTanh,
    Floor,
    Ceil,
    Round,
    BitwiseInvert,
}

/// A function of two operands of one type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[allow(missing_docs)]
pub enum Binary {
    Add,
    Subtract,
    Multiply,
    Divide,
    Maximum,
    Minimum,
    FloorDivide,
    Remainder,
    Power,
    ArcTan2,
    LogAddExp,
    Equal,
    NotEqual,
    Less,
    LessEqual,
    Greater,
    GreaterEqual,
    BitwiseAnd,
    BitwiseOr,
    BitwiseXor,
    LeftShift,
    RightShift,
}

/// One step of a kernel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Step {
    /// The operand itself.
    Copy,
    /// A function of one operand.
    Unary(Unary),
    /// A function of two operands.
    Binary(Binary),
    /// The second operand where the first, a bool, is true, else the third.
    Select,
    /// Conversion: integers wrap, floats round once, a float to an integer saturates (NaN gives
    /// zero) and a bool tests for a value other than zero.
    Cast(Element),
}

/// An operand of a step.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Arg {
    /// An input of the kernel.
    Input(usize),
    /// The result of an earlier step.
    Step(usize),
    /// A scalar of a floating type, written into the code.
    Constant(DType, f32),
}

/// How a kernel addresses an operand.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Layout {
    /// One element for all.
    Scalar,
    /// In the order of the threads.
    Dense,
    /// Through its own strides.
    Strided,
}

/// A value in a register.
#[derive(Clone)]
pub(super) struct Value {
    pub(super) reg: String,
    pub(super) ty: Element,
}

pub(super) fn c32(v: f32) -> String {
    format!("0f{:08X}", v.to_bits())
}

pub(super) fn c64(v: f64) -> String {
    format!("0d{:016X}", v.to_bits())
}

/// 2/π after 32 zero bits.
const TWO_OVER_PI: &str = ".global .align 4 .u32 two_over_pi[7] = \
    {0, 0xA2F9836E, 0x4E441529, 0xFC2757D1, 0xF534DDC0, 0xDB629599, 0x3C439041};";

/// The kernel `name` of `steps`; the last one is the output. Parameters: `out`, one pointer per
/// input, the element count, then `shape[8]` if any operand is strided, and `strides[8]` of each
/// strided operand, the output first. Strides count elements over the first `dims` dimensions;
/// pointers address the first element.
pub fn elementwise(
    name: &str,
    inputs: &[(Element, Layout)],
    steps: &[(Step, Vec<Arg>)],
    out: Layout,
    dims: usize,
) -> Kernel {
    let mut b = Builder::default();
    let mut params = vec![".param .u64 out".to_string()];
    params.extend((0..inputs.len()).map(|k| format!(".param .u64 in{k}")));
    params.push(".param .u32 n".into());
    let strided: Vec<String> = std::iter::once((out, "_out".to_string()))
        .chain(inputs.iter().enumerate().map(|(k, i)| (i.1, k.to_string())))
        .filter(|(layout, _)| *layout == Layout::Strided)
        .map(|(_, k)| k)
        .collect();
    if !strided.is_empty() {
        params.push(vector("shape"));
        params.extend(strided.iter().map(|k| vector(&format!("strides{k}"))));
    }

    let i = b.thread_index();
    let n = b.r();
    let done = b.label();
    b.i(format!("ld.param.u32 {n}, [n]"));
    let outside = b.test("ge.u32", &i, &n);
    b.i(format!("@{outside} bra {done}"));

    let offsets: Vec<(String, String)> = if strided.is_empty() {
        Vec::new()
    } else {
        let at = b.locate(&i, dims, &strided);
        strided.iter().cloned().zip(at).collect()
    };
    let index = |k: &str, layout: Layout| match layout {
        Layout::Scalar => None,
        Layout::Dense => Some(i.clone()),
        Layout::Strided => Some(
            offsets
                .iter()
                .find(|(name, _)| name == k)
                .map(|(_, o)| o.clone())
                .expect("a strided operand"),
        ),
    };
    let pointer = |b: &mut Builder, name: &str, at: Option<String>, size: usize| {
        let base = b.rd();
        b.i(format!("ld.param.u64 {base}, [{name}]"));
        match at {
            Some(at) => b.address(&base, &at, size),
            None => base,
        }
    };
    let loaded: Vec<Value> = inputs
        .iter()
        .enumerate()
        .map(|(k, &(ty, layout))| {
            let at = index(&k.to_string(), layout);
            let addr = pointer(&mut b, &format!("in{k}"), at, ty.size());
            b.load_element(ty, &addr)
        })
        .collect();
    let mut results: Vec<Value> = Vec::with_capacity(steps.len());
    for (k, (step, args)) in steps.iter().enumerate() {
        let args: Vec<Value> = args
            .iter()
            .map(|arg| match *arg {
                Arg::Input(i) => loaded[i].clone(),
                Arg::Step(j) => results[j].clone(),
                Arg::Constant(ty, v) => Value {
                    reg: b.f3("mov.f32", &[&c32(v)]),
                    ty: ty.into(),
                },
            })
            .collect();
        let mut y = b.step(*step, &args);
        // The store rounds the last one.
        if let (Some(ty), true) = (y.ty.float(), k + 1 < steps.len()) {
            y.reg = b.round(ty, &y.reg);
        }
        results.push(y);
    }
    let y = results.last().expect("a step");
    let addr = pointer(&mut b, "out", index("_out", out), y.ty.size());
    b.store_element(&addr, y);
    b.at(&done);
    b.i("ret");
    let trigonometric = steps
        .iter()
        .any(|(s, _)| matches!(s, Step::Unary(Unary::Sin | Unary::Cos | Unary::Tan)));
    Kernel {
        ptx: b.finish(name, &params, trigonometric.then_some(TWO_OVER_PI)),
        name: name.into(),
    }
}

/// A parameter of [`MAX_DIMS`] words.
pub(super) fn vector(name: &str) -> String {
    format!(".param .align 4 .b8 {name}[{}]", 4 * MAX_DIMS)
}

/// Instructions whose first operand is a fresh register of the named class.
impl Builder {
    /// The offset of row-major element `i` of `shape` in each layout: the sum of its
    /// coordinates times the parameter `strides{k}`.
    pub(super) fn locate(&mut self, i: &str, dims: usize, layouts: &[String]) -> Vec<String> {
        let offsets: Vec<String> = layouts.iter().map(|_| self.r3("mov.u32", &["0"])).collect();
        let mut rest = i.to_string();
        // From the innermost dimension outwards; the outermost needs no division.
        for axis in (0..dims).rev() {
            let at = if axis == 0 {
                rest.clone()
            } else {
                let size = self.r3("ld.param.u32", &[&format!("[shape+{}]", 4 * axis)]);
                let q = self.r3("div.u32", &[&rest, &size]);
                let back = self.r3("mul.lo.u32", &[&q, &size]);
                let at = self.r3("sub.u32", &[&rest, &back]);
                rest = q;
                at
            };
            for (k, o) in layouts.iter().zip(&offsets) {
                let from = format!("[strides{k}+{}]", 4 * axis);
                let stride = self.r3("ld.param.u32", &[&from]);
                self.i(format!("mad.lo.s32 {o}, {at}, {stride}, {o}"));
            }
        }
        offsets
    }

    /// The parameter `name`.
    pub(super) fn word(&mut self, name: &str) -> String {
        self.r3("ld.param.u32", &[&format!("[{name}]")])
    }
    pub(super) fn pointer(&mut self, name: &str) -> String {
        self.rd3("ld.param.u64", &[&format!("[{name}]")])
    }
    pub(super) fn emit(&mut self, to: String, op: &str, args: &[&str]) -> String {
        self.i(format!("{op} {to}, {}", args.join(", ")));
        to
    }
    pub(super) fn f3(&mut self, op: &str, args: &[&str]) -> String {
        let to = self.f();
        self.emit(to, op, args)
    }
    pub(super) fn d3(&mut self, op: &str, args: &[&str]) -> String {
        let to = self.d();
        self.emit(to, op, args)
    }
    pub(super) fn r3(&mut self, op: &str, args: &[&str]) -> String {
        let to = self.r();
        self.emit(to, op, args)
    }
    pub(super) fn rd3(&mut self, op: &str, args: &[&str]) -> String {
        let to = self.rd();
        self.emit(to, op, args)
    }
    /// `setp.op a, b`.
    pub(super) fn test(&mut self, op: &str, a: &str, b: &str) -> String {
        let to = self.p();
        self.emit(to, &format!("setp.{op}"), &[a, b])
    }
    pub(super) fn p3(&mut self, op: &str, args: &[&str]) -> String {
        let to = self.p();
        self.emit(to, op, args)
    }

    pub(super) fn load_element(&mut self, ty: Element, addr: &str) -> Value {
        let reg = match ty.float() {
            Some(d) => self.load(d, addr),
            None => {
                let to = if ty.size() == 8 { self.rd() } else { self.r() };
                self.emit(
                    to,
                    &format!("ld.global.{}", ty.stored()),
                    &[&format!("[{addr}]")],
                )
            }
        };
        Value { reg, ty }
    }

    pub(super) fn store_element(&mut self, addr: &str, v: &Value) {
        match v.ty.float() {
            Some(d) => self.store(d, addr, &v.reg),
            None => self.i(format!("st.global.{} [{addr}], {}", v.ty.stored(), v.reg)),
        }
    }

    /// An integer instruction on registers of `ty`, wrapped to its width.
    fn int(&mut self, ty: Element, op: &str, args: &[&str]) -> Value {
        let wide = ty.size() == 8;
        let to = if wide { self.rd() } else { self.r() };
        let reg = self.emit(to, op, args);
        self.wrap(ty, reg)
    }

    /// The low bits of a register extended to `ty`.
    fn wrap(&mut self, ty: Element, reg: String) -> Value {
        let reg = match ty {
            Element::U8 => self.r3("and.b32", &[&reg, "0xff"]),
            Element::U16 => self.r3("and.b32", &[&reg, "0xffff"]),
            Element::I8 => self.r3("bfe.s32", &[&reg, "0", "8"]),
            Element::I16 => self.r3("bfe.s32", &[&reg, "0", "16"]),
            _ => reg,
        };
        Value { reg, ty }
    }

    pub(super) fn truth(&mut self, p: &str) -> Value {
        Value {
            reg: self.r3("selp.b32", &["1", "0", p]),
            ty: Element::Bool,
        }
    }

    pub(super) fn step(&mut self, step: Step, args: &[Value]) -> Value {
        let ty = args[0].ty;
        match step {
            Step::Copy => args[0].clone(),
            Step::Cast(to) => self.cast(&args[0], to),
            Step::Select => {
                let ty = args[1].ty;
                let take = self.test("ne.u32", &args[0].reg, "0");
                let (a, b) = (&args[1].reg, &args[2].reg);
                let reg = match ty.register() {
                    "f32" => self.f3("selp.f32", &[a, b, &take]),
                    "u64" | "s64" => self.rd3("selp.b64", &[a, b, &take]),
                    _ => self.r3("selp.b32", &[a, b, &take]),
                };
                Value { reg, ty }
            }
            Step::Unary(op) if ty.float().is_some() => Value {
                reg: self.float_unary(op, &args[0].reg),
                ty,
            },
            Step::Unary(op) => self.integer_unary(op, &args[0]),
            Step::Binary(op) => {
                if let Some(test) = comparison(op, ty.float().is_some()) {
                    let p = self.test(
                        &format!("{test}.{}", ty.register()),
                        &args[0].reg,
                        &args[1].reg,
                    );
                    return self.truth(&p);
                }
                let (a, b) = (&args[0].reg, &args[1].reg);
                match ty.float() {
                    Some(d) => Value {
                        reg: self.float_binary(op, d, a, b),
                        ty,
                    },
                    None => self.integer_binary(op, ty, a, b),
                }
            }
        }
    }

    pub(super) fn cast(&mut self, x: &Value, to: Element) -> Value {
        let (from, v) = (x.ty, &x.reg);
        let value = |reg| Value { reg, ty: to };
        if from == to {
            return x.clone();
        }
        let (source, target) = (from.register(), to.register());
        if to == Element::Bool {
            // NaN is true.
            let p = match source {
                "f32" => self.test("neu.f32", v, &c32(0.)),
                _ => self.test(&format!("ne.{source}"), v, "0"),
            };
            return self.truth(&p);
        }
        match (from.float(), to.float()) {
            (Some(_), Some(_)) => value(v.clone()),
            // Bf16 rounds from f32: an inexact conversion to f32 keeps a sticky last bit.
            (None, Some(DType::BF16)) if from.size() >= 4 => {
                let f = self.f3(&format!("cvt.rz.f32.{source}"), &[v]);
                let inexact = if from.size() == 8 {
                    let back = self.rd3(&format!("cvt.rzi.{source}.f32"), &[&f]);
                    self.test("ne.b64", &back, v)
                } else {
                    let back = self.r3(&format!("cvt.rzi.{source}.f32"), &[&f]);
                    self.test("ne.b32", &back, v)
                };
                let bits = self.r3("mov.b32", &[&f]);
                let odd = self.r3("or.b32", &[&bits, "1"]);
                let bits = self.r3("selp.b32", &[&odd, &bits, &inexact]);
                value(self.f3("mov.b32", &[&bits]))
            }
            (None, Some(_)) => value(self.f3(&format!("cvt.rn.f32.{source}"), &[v])),
            (Some(_), None) if to.size() == 8 => {
                let y = self.rd3(&format!("cvt.rzi.{target}.f32"), &[v]);
                let nan = self.test("nan.f32", v, v);
                value(self.rd3("selp.b64", &["0", &y, &nan]))
            }
            (Some(_), None) => {
                // The conversion saturates to 32 bits, the clamp to fewer.
                let y = self.r3(&format!("cvt.rzi.{target}.f32"), &[v]);
                let (low, high) = match to {
                    Element::U8 => ("0", "255"),
                    Element::U16 => ("0", "65535"),
                    Element::I8 => ("-128", "127"),
                    Element::I16 => ("-32768", "32767"),
                    _ => return value(y),
                };
                let y = self.r3(&format!("min.{target}"), &[&y, high]);
                value(self.r3(&format!("max.{target}"), &[&y, low]))
            }
            (None, None) => {
                let reg = match (from.size() == 8, to.size() == 8) {
                    (true, true) => v.clone(),
                    (true, false) => self.r3("cvt.u32.u64", &[v]),
                    (false, true) => self.rd3(&format!("cvt.{target}.{source}"), &[v]),
                    (false, false) => v.clone(),
                };
                self.wrap(to, reg)
            }
        }
    }

    fn integer_unary(&mut self, op: Unary, x: &Value) -> Value {
        let ty = x.ty;
        let wide = ty.size() == 8;
        match op {
            Unary::Abs if !ty.signed() => x.clone(),
            Unary::Negative => {
                let op = if wide { "sub.s64" } else { "sub.s32" };
                self.int(ty, op, &["0", &x.reg])
            }
            Unary::Abs => {
                let op = if wide { "abs.s64" } else { "abs.s32" };
                self.int(ty, op, &[&x.reg])
            }
            Unary::BitwiseInvert if ty == Element::Bool => self.int(ty, "xor.b32", &[&x.reg, "1"]),
            Unary::BitwiseInvert => {
                let op = if wide { "not.b64" } else { "not.b32" };
                self.int(ty, op, &[&x.reg])
            }
            _ => unreachable!("{op:?} takes floating operands"),
        }
    }

    fn integer_binary(&mut self, op: Binary, ty: Element, a: &str, b: &str) -> Value {
        let r = ty.register();
        let wide = ty.size() == 8;
        let bits = if wide { "b64" } else { "b32" };
        if ty == Element::Bool {
            let op = match op {
                Binary::Add | Binary::Maximum | Binary::BitwiseOr => "or.b32",
                Binary::Subtract | Binary::BitwiseXor => "xor.b32",
                Binary::Multiply | Binary::Minimum | Binary::BitwiseAnd => "and.b32",
                // The value of the same operation on 0 and 1.
                _ => {
                    let y = self.integer_binary(op, Element::U8, a, b);
                    return self.int(ty, "and.b32", &[&y.reg, "1"]);
                }
            };
            return self.int(ty, op, &[a, b]);
        }
        match op {
            Binary::Add => self.int(ty, &format!("add.{r}"), &[a, b]),
            Binary::Subtract => self.int(ty, &format!("sub.{r}"), &[a, b]),
            Binary::Multiply => self.int(ty, &format!("mul.lo.{r}"), &[a, b]),
            Binary::Maximum => self.int(ty, &format!("max.{r}"), &[a, b]),
            Binary::Minimum => self.int(ty, &format!("min.{r}"), &[a, b]),
            Binary::BitwiseAnd => self.int(ty, &format!("and.{bits}"), &[a, b]),
            Binary::BitwiseOr => self.int(ty, &format!("or.{bits}"), &[a, b]),
            Binary::BitwiseXor => self.int(ty, &format!("xor.{bits}"), &[a, b]),
            Binary::LeftShift | Binary::RightShift => {
                let by = if wide {
                    let low = self.r3("cvt.u32.u64", &[b]);
                    self.r3("and.b32", &[&low, "63"])
                } else {
                    self.r3("and.b32", &[b, "31"])
                };
                let op = if op == Binary::LeftShift {
                    format!("shl.{bits}")
                } else {
                    format!("shr.{r}")
                };
                self.int(ty, &op, &[a, &by])
            }
            Binary::FloorDivide | Binary::Remainder => {
                let floor = op == Binary::FloorDivide;
                let zero = self.test(&format!("eq.{r}"), b, "0");
                let mut y = self.int(
                    ty,
                    &format!("{}.{r}", if floor { "div" } else { "rem" }),
                    &[a, b],
                );
                if ty.signed() {
                    // Toward negative infinity: a remainder takes the divisor's sign. MIN / -1
                    // wraps.
                    let rem = self.int(ty, &format!("rem.{r}"), &[a, b]);
                    let some = self.test(&format!("ne.{r}"), &rem.reg, "0");
                    let signs = self.int(
                        Element::bits(ty.size().max(4)),
                        &format!("xor.{bits}"),
                        &[&rem.reg, b],
                    );
                    let differ = self.test(&format!("lt.{r}"), &signs.reg, "0");
                    let fix = self.p3("and.pred", &[&some, &differ]);
                    let fixed = if floor {
                        self.int(ty, &format!("sub.{r}"), &[&y.reg, "1"])
                    } else {
                        self.int(ty, &format!("add.{r}"), &[&y.reg, b])
                    };
                    y = self.int(ty, &format!("selp.{bits}"), &[&fixed.reg, &y.reg, &fix]);
                    let minus = self.test(&format!("eq.{r}"), b, "-1");
                    let wrapped = if floor {
                        self.int(ty, &format!("sub.{r}"), &["0", a])
                    } else {
                        self.int(ty, &format!("mov.{bits}"), &["0"])
                    };
                    y = self.int(ty, &format!("selp.{bits}"), &[&wrapped.reg, &y.reg, &minus]);
                }
                self.int(ty, &format!("selp.{bits}"), &["0", &y.reg, &zero])
            }
            Binary::Power => {
                // Squaring; zero for a negative exponent.
                let (head, end) = (self.label(), self.label());
                let fresh = |b: &mut Self, v: &str| {
                    let to = if wide { b.rd() } else { b.r() };
                    b.emit(to, &format!("mov.{bits}"), &[v])
                };
                let (y, x, e) = (fresh(self, "1"), fresh(self, a), fresh(self, b));
                let negative = if ty.signed() {
                    let p = self.test(&format!("lt.{r}"), b, "0");
                    self.i(format!("selp.{bits} {e}, 0, {e}, {p}"));
                    Some(p)
                } else {
                    None
                };
                self.at(&head);
                let stop = self.test(&format!("eq.{bits}"), &e, "0");
                self.i(format!("@{stop} bra {end}"));
                let low = fresh(self, &e);
                self.i(format!("and.{bits} {low}, {low}, 1"));
                let odd = self.test(&format!("ne.{bits}"), &low, "0");
                self.i(format!("@{odd} mul.lo.{r} {y}, {y}, {x}"));
                self.i(format!("mul.lo.{r} {x}, {x}, {x}"));
                self.i(format!(
                    "shr.{} {e}, {e}, 1",
                    if wide { "u64" } else { "u32" }
                ));
                self.i(format!("bra {head}"));
                self.at(&end);
                if let Some(p) = negative {
                    self.i(format!("selp.{bits} {y}, 0, {y}, {p}"));
                }
                self.wrap(ty, y)
            }
            _ => unreachable!("{op:?} takes floating operands"),
        }
    }

    fn float_binary(&mut self, op: Binary, ty: DType, a: &str, b: &str) -> String {
        match op {
            Binary::Add => self.f3("add.rn.f32", &[a, b]),
            Binary::Subtract => self.f3("sub.rn.f32", &[a, b]),
            Binary::Multiply => self.f3("mul.rn.f32", &[a, b]),
            Binary::Divide => self.f3("div.rn.f32", &[a, b]),
            Binary::Maximum => self.f3("max.NaN.f32", &[a, b]),
            Binary::Minimum => self.f3("min.NaN.f32", &[a, b]),
            Binary::FloorDivide => {
                let q = self.f3("div.rn.f32", &[a, b]);
                let q = self.round(ty, &q);
                self.f3("cvt.rmi.f32.f32", &[&q])
            }
            Binary::ArcTan2 => {
                let (y, x) = (self.widen(a), self.widen(b));
                let t = self.atan2(&y, &x);
                self.narrow(&t)
            }
            Binary::Power => self.power(a, b),
            Binary::Remainder => self.remainder(a, b),
            Binary::LogAddExp => {
                let (high, low) = (
                    self.f3("max.NaN.f32", &[a, b]),
                    self.f3("min.NaN.f32", &[a, b]),
                );
                let gap = self.f3("sub.rn.f32", &[&low, &high]);
                let gap = self.round(ty, &gap);
                let e = self.exp(&gap);
                let e = self.round(ty, &e);
                let e = self.widen(&e);
                let l = self.log1p(&e);
                let l = self.narrow(&l);
                let sum = self.f3("add.rn.f32", &[&high, &l]);
                // Infinities have no difference.
                let one = self.test("eq.f32", &low, &c32(f32::NEG_INFINITY));
                let other = self.test("eq.f32", &high, &c32(f32::INFINITY));
                let end = self.p3("or.pred", &[&one, &other]);
                self.f3("selp.f32", &[&high, &sum, &end])
            }
            _ => unreachable!("{op:?} takes integers"),
        }
    }

    fn float_unary(&mut self, op: Unary, x: &str) -> String {
        match op {
            Unary::Negative => return self.f3("neg.f32", &[x]),
            Unary::Abs => return self.f3("abs.f32", &[x]),
            Unary::Exp => return self.exp(x),
            Unary::Expm1 => return self.expm1(x),
            Unary::Erf => return self.erf(x),
            Unary::Sigmoid => return self.sigmoid(x),
            Unary::Sqrt => return self.f3("sqrt.rn.f32", &[x]),
            Unary::Rsqrt => {
                let root = self.f3("sqrt.rn.f32", &[x]);
                return self.f3("div.rn.f32", &[&c32(1.), &root]);
            }
            Unary::Floor => return self.f3("cvt.rmi.f32.f32", &[x]),
            Unary::Ceil => return self.f3("cvt.rpi.f32.f32", &[x]),
            Unary::Round => return self.f3("cvt.rni.f32.f32", &[x]),
            Unary::Tanh => {
                // e²ᵗ − 1 over e²ᵗ + 1 for t = |x|, which is one from 10 on.
                let t = self.f3("abs.f32", &[x]);
                let t = self.f3("min.f32", &[&t, &c32(10.)]);
                let t = self.f3("add.rn.f32", &[&t, &t]);
                let e = self.expm1(&t);
                let under = self.f3("add.rn.f32", &[&e, &c32(2.)]);
                let y = self.f3("div.rn.f32", &[&e, &under]);
                let y = self.f3("copysign.f32", &[x, &y]);
                let nan = self.test("nan.f32", x, x);
                return self.f3("selp.f32", &[x, &y, &nan]);
            }
            Unary::ErfInv => return self.erfinv(x),
            _ => {}
        }
        let w = self.widen(x);
        // Odd functions keep the sign of a zero.
        let odd = |b: &mut Self, y: String| b.d3("copysign.f64", &[&w, &y]);
        let y = match op {
            Unary::Log => self.log(&w),
            Unary::Log2 | Unary::Log10 => {
                let y = self.log(&w);
                let scale = if op == Unary::Log2 {
                    std::f64::consts::LOG2_E
                } else {
                    std::f64::consts::LOG10_E
                };
                self.d3("mul.rn.f64", &[&y, &c64(scale)])
            }
            Unary::Log1p => {
                let y = self.log1p(&w);
                odd(self, y)
            }
            Unary::Sin | Unary::Cos | Unary::Tan => self.circular(op, x, &w),
            Unary::Sinh | Unary::Cosh => {
                let minus = self.d3("neg.f64", &[&w]);
                let (up, down) = (self.exp64(&w), self.exp64(&minus));
                if op == Unary::Cosh {
                    let y = self.d3("add.rn.f64", &[&up, &down]);
                    self.d3("mul.rn.f64", &[&y, &c64(0.5)])
                } else {
                    let y = self.d3("sub.rn.f64", &[&up, &down]);
                    let y = self.d3("mul.rn.f64", &[&y, &c64(0.5)]);
                    // Where the exponentials cancel: x + x³/6.
                    let z = self.d3("mul.rn.f64", &[&w, &w]);
                    let s = self.poly64(&z, &[1. / 6., 1.]);
                    let s = self.d3("mul.rn.f64", &[&s, &w]);
                    let small = self.test("lt.f64", &z, &c64(1e-8));
                    self.d3("selp.f64", &[&s, &y, &small])
                }
            }
            Unary::ArcTan => {
                let one = self.d3("mov.f64", &[&c64(1.)]);
                self.atan2(&w, &one)
            }
            Unary::ArcSin | Unary::ArcCos => {
                let low = self.d3("sub.rn.f64", &[&c64(1.), &w]);
                let high = self.d3("add.rn.f64", &[&c64(1.), &w]);
                let z = self.d3("mul.rn.f64", &[&low, &high]);
                let side = self.d3("sqrt.rn.f64", &[&z]);
                if op == Unary::ArcSin {
                    self.atan2(&w, &side)
                } else {
                    self.atan2(&side, &w)
                }
            }
            Unary::ArcSinh => {
                // ln(1 + t + t²/(1 + √(1 + t²))) for t = |x|.
                let t = self.d3("abs.f64", &[&w]);
                let z = self.d3("mul.rn.f64", &[&t, &t]);
                let r = self.d3("add.rn.f64", &[&z, &c64(1.)]);
                let r = self.d3("sqrt.rn.f64", &[&r]);
                let r = self.d3("add.rn.f64", &[&r, &c64(1.)]);
                let r = self.d3("div.rn.f64", &[&z, &r]);
                let r = self.d3("add.rn.f64", &[&r, &t]);
                let y = self.log1p(&r);
                let y = odd(self, y);
                let end = self.test("eq.f64", &t, &c64(f64::INFINITY));
                self.d3("selp.f64", &[&w, &y, &end])
            }
            Unary::ArcCosh => {
                let t = self.d3("sub.rn.f64", &[&w, &c64(1.)]);
                let z = self.d3("add.rn.f64", &[&t, &c64(2.)]);
                let z = self.d3("mul.rn.f64", &[&z, &t]);
                let r = self.d3("sqrt.rn.f64", &[&z]);
                let r = self.d3("add.rn.f64", &[&r, &t]);
                let y = self.log1p(&r);
                let below = self.test("lt.f64", &w, &c64(1.));
                self.d3("selp.f64", &[&c64(f64::NAN), &y, &below])
            }
            Unary::ArcTanh => {
                let minus = self.d3("neg.f64", &[&w]);
                let (up, down) = (self.log1p(&w), self.log1p(&minus));
                let y = self.d3("sub.rn.f64", &[&up, &down]);
                let y = self.d3("mul.rn.f64", &[&y, &c64(0.5)]);
                odd(self, y)
            }
            _ => unreachable!("{op:?} takes integers"),
        };
        self.narrow(&y)
    }

    fn sigmoid(&mut self, x: &str) -> String {
        // For negative x use t / (1 + t), otherwise 1 / (1 + t), t = exp(-|x|): negative tails
        // keep their digits.
        let z = self.f3("abs.f32", &[x]);
        let z = self.f3("neg.f32", &[&z]);
        let t = self.exp(&z);
        let under = self.f3("add.rn.f32", &[&t, &c32(1.)]);
        let negative = self.test("lt.f32", x, &c32(0.));
        let over = self.f3("selp.f32", &[&t, &c32(1.), &negative]);
        self.f3("div.rn.f32", &[&over, &under])
    }

    /// `eˣ − 1`: Juffa's reduction and polynomial, as in MLX.
    fn expm1(&mut self, a: &str) -> String {
        let j = self.f3("mul.rn.f32", &[a, &c32(std::f32::consts::LOG2_E)]);
        let j = self.f3("cvt.rni.f32.f32", &[&j]);
        // Past these the result is −1 or infinity.
        let j = self.f3("max.f32", &[&j, &c32(-60.)]);
        let j = self.f3("min.f32", &[&j, &c32(127.)]);
        let f = self.f3("fma.rn.f32", &[&j, &c32(-6.931_457_5e-1), a]);
        let f = self.f3("fma.rn.f32", &[&j, &c32(-1.428_606_8e-6), &f]);
        let s = self.f3("mul.rn.f32", &[&f, &f]);
        let r = self.poly32(
            &f,
            &[
                1.973_509_8e-4,
                1.393_090_7e-3,
                8.333_44e-3,
                4.166_680_2e-2,
                1.666_667_2e-1,
                4.999_999_7e-1,
            ],
        );
        // v = r·s + f, then 2ʲ(v + 1) − 1 with halves so that 2¹²⁸ is not formed.
        let v = self.f3("fma.rn.f32", &[&r, &s, &f]);
        let i = self.r3("cvt.rzi.s32.f32", &[&j]);
        let i = self.r3("add.s32", &[&i, "126"]);
        let i = self.r3("shl.b32", &[&i, "23"]);
        let t = self.f3("mov.b32", &[&i]);
        let y = self.f3("sub.rn.f32", &[&t, &c32(0.5)]);
        let x = self.f3("sub.rn.f32", &[&t, &y]);
        let x = self.f3("sub.rn.f32", &[&x, &c32(0.5)]);
        let r = self.f3("fma.rn.f32", &[&v, &t, &x]);
        let r = self.f3("add.rn.f32", &[&r, &y]);
        let r = self.f3("add.rn.f32", &[&r, &r]);
        let zero = self.test("eq.f32", &j, &c32(0.));
        let r = self.f3("selp.f32", &[&v, &r, &zero]);
        let above = self.test("gt.f32", a, &c32(88.722_84));
        let r = self.f3("selp.f32", &[&c32(f32::INFINITY), &r, &above]);
        let below = self.test("lt.f32", a, &c32(-40.));
        let r = self.f3("selp.f32", &[&c32(-1.), &r, &below]);
        let nought = self.test("eq.f32", a, &c32(0.));
        self.f3("selp.f32", &[a, &r, &nought])
    }

    /// Giles' single-precision polynomial in ln(1 − a²), as in MLX.
    fn erfinv(&mut self, a: &str) -> String {
        let minus = self.f3("neg.f32", &[a]);
        let t = self.f3("fma.rn.f32", &[a, &minus, &c32(1.)]);
        let t = self.widen(&t);
        let t = self.log(&t);
        let t = self.narrow(&t);
        let tail = self.poly32(
            &t,
            &[
                3.036_975_7e-10,
                2.932_431e-8,
                1.221_503_3e-6,
                2.841_089_6e-5,
                3.935_529_7e-4,
                3.026_988_1e-3,
                4.831_858e-3,
                -2.646_461_4e-1,
                8.400_165e-1,
            ],
        );
        let center = self.poly32(
            &t,
            &[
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
            ],
        );
        let size = self.f3("abs.f32", &[&t]);
        let far = self.test("gt.f32", &size, &c32(6.125));
        let p = self.f3("selp.f32", &[&tail, &center, &far]);
        self.f3("mul.rn.f32", &[a, &p])
    }

    /// The floating remainder with the divisor's sign.
    fn remainder(&mut self, a: &str, b: &str) -> String {
        // r = |a| mod |b| exactly: quotients of 28 bits have exact products with |b|, and
        // every pass takes 27 bits or more off the ratio.
        let (wa, wb) = (self.widen(a), self.widen(b));
        let r = self.d3("abs.f64", &[&wa]);
        let m = self.d3("abs.f64", &[&wb]);
        let (head, end) = (self.label(), self.label());
        let valid = self.test("lt.f64", &r, &c64(f64::INFINITY));
        let some = self.test("gt.f64", &m, &c64(0.));
        let valid = self.p3("and.pred", &[&valid, &some]);
        self.i(format!("@!{valid} bra {end}"));
        self.at(&head);
        let more = self.test("ge.f64", &r, &m);
        self.i(format!("@!{more} bra {end}"));
        let q = self.d3("div.rz.f64", &[&r, &m]);
        let q = self.rd3("mov.b64", &[&q]);
        let q = self.rd3("and.b64", &[&q, "0xFFFFFFFFFE000000"]);
        let q = self.d3("mov.b64", &[&q]);
        let whole = self.d3("cvt.rzi.f64.f64", &[&q]);
        self.i(format!("neg.f64 {whole}, {whole}"));
        self.i(format!("fma.rn.f64 {r}, {whole}, {m}, {r}"));
        self.i(format!("bra {head}"));
        self.at(&end);
        let y = self.d3("copysign.f64", &[&wa, &r]);
        let some = self.test("neu.f64", &r, &c64(0.));
        let product = self.d3("mul.rn.f64", &[&wa, &wb]);
        let differ = self.test("lt.f64", &product, &c64(0.));
        let fix = self.p3("and.pred", &[&some, &differ]);
        let y = self.narrow(&y);
        let moved = self.f3("add.rn.f32", &[&y, b]);
        let y = self.f3("selp.f32", &[&moved, &y, &fix]);
        // Without a quotient: NaN.
        let nan = self.test("nan.f32", b, b);
        let bad = self.p();
        self.i(format!("or.pred {bad}, {nan}, !{valid}"));
        self.f3("selp.f32", &[&c32(f32::NAN), &y, &bad])
    }

    fn power(&mut self, a: &str, b: &str) -> String {
        let (wa, wb) = (self.widen(a), self.widen(b));
        let base = self.d3("abs.f64", &[&wa]);
        let l = self.log(&base);
        let e = self.d3("mul.rn.f64", &[&l, &wb]);
        let y = self.exp64(&e);
        let y = self.narrow(&y);
        // A negative base takes whole exponents, and an odd one keeps the sign.
        let whole = self.f3("cvt.rzi.f32.f32", &[b]);
        let whole = self.test("eq.f32", &whole, b);
        let half = self.f3("mul.rn.f32", &[b, &c32(0.5)]);
        let even = self.f3("cvt.rzi.f32.f32", &[&half]);
        let odd = self.test("neu.f32", &even, &half);
        let odd = self.p3("and.pred", &[&odd, &whole]);
        let bits = self.r3("mov.b32", &[a]);
        let sign = self.test("lt.s32", &bits, "0");
        let flip = self.p3("and.pred", &[&odd, &sign]);
        let minus = self.f3("neg.f32", &[&y]);
        let y = self.f3("selp.f32", &[&minus, &y, &flip]);
        let below = self.test("lt.f32", a, &c32(0.));
        let finite = self.test("gt.f32", a, &c32(f32::NEG_INFINITY));
        let broken = self.p();
        self.i(format!("and.pred {broken}, {below}, !{whole}"));
        let broken = self.p3("and.pred", &[&broken, &finite]);
        let y = self.f3("selp.f32", &[&c32(f32::NAN), &y, &broken]);
        // x⁰, 1ʸ and (−1)^±∞ are one.
        let unit = self.test("eq.f32", a, &c32(1.));
        let none = self.test("eq.f32", b, &c32(0.));
        let one = self.p3("or.pred", &[&unit, &none]);
        let unit = self.test("eq.f32", a, &c32(-1.));
        let size = self.f3("abs.f32", &[b]);
        let end = self.test("eq.f32", &size, &c32(f32::INFINITY));
        let edge = self.p3("and.pred", &[&unit, &end]);
        let one = self.p3("or.pred", &[&one, &edge]);
        self.f3("selp.f32", &[&c32(1.), &y, &one])
    }

    fn widen(&mut self, x: &str) -> String {
        self.d3("cvt.f64.f32", &[x])
    }

    fn narrow(&mut self, x: &str) -> String {
        self.f3("cvt.rn.f32.f64", &[x])
    }

    /// Horner's scheme from the highest coefficient.
    fn poly32(&mut self, x: &str, coefficients: &[f32]) -> String {
        let p = self.f3("mov.f32", &[&c32(coefficients[0])]);
        for &c in &coefficients[1..] {
            self.i(format!("fma.rn.f32 {p}, {p}, {x}, {}", c32(c)));
        }
        p
    }

    fn poly64(&mut self, x: &str, coefficients: &[f64]) -> String {
        let p = self.d3("mov.f64", &[&c64(coefficients[0])]);
        for &c in &coefficients[1..] {
            self.i(format!("fma.rn.f64 {p}, {p}, {x}, {}", c64(c)));
        }
        p
    }

    /// `eˣ` for results that round to f32: arguments past ±700 give infinity or zero there.
    fn exp64(&mut self, x: &str) -> String {
        let c = self.d3("max.f64", &[x, &c64(-700.)]);
        let c = self.d3("min.f64", &[&c, &c64(700.)]);
        let n = self.d3("mul.rn.f64", &[&c, &c64(std::f64::consts::LOG2_E)]);
        let n = self.d3("cvt.rni.f64.f64", &[&n]);
        let minus = self.d3("neg.f64", &[&n]);
        let r = self.d3("fma.rn.f64", &[&minus, &c64(std::f64::consts::LN_2), &c]);
        let r = self.d3(
            "fma.rn.f64",
            &[&minus, &c64(2.319_046_813_846_299_6e-17), &r],
        );
        let mut factor = 1.0;
        let mut taylor: Vec<f64> = (0..12)
            .map(|k| {
                factor /= f64::from(k.max(1));
                factor
            })
            .collect();
        taylor.reverse();
        let p = self.poly64(&r, &taylor);
        let n = self.r3("cvt.rzi.s32.f64", &[&n]);
        let n = self.r3("add.s32", &[&n, "1023"]);
        let n = self.r3("shl.b32", &[&n, "20"]);
        let scale = self.d3("mov.b64", &[&format!("{{0, {n}}}")]);
        let y = self.d3("mul.rn.f64", &[&p, &scale]);
        let nan = self.test("nan.f64", x, x);
        self.d3("selp.f64", &[x, &y, &nan])
    }

    /// `ln x` for x that is not subnormal: m·2ᵉ with m in [√½, √2), and
    /// ln m = 2·artanh((m − 1)/(m + 1)).
    fn log(&mut self, x: &str) -> String {
        let (low, high) = (self.r(), self.r());
        self.i(format!("mov.b64 {{{low}, {high}}}, {x}"));
        let e = self.r3("sub.s32", &[&high, "0x3FE6A09E"]);
        let e = self.r3("shr.s32", &[&e, "20"]);
        let shift = self.r3("shl.b32", &[&e, "20"]);
        let high = self.r3("sub.s32", &[&high, &shift]);
        let m = self.d3("mov.b64", &[&format!("{{{low}, {high}}}")]);
        let over = self.d3("sub.rn.f64", &[&m, &c64(1.)]);
        let under = self.d3("add.rn.f64", &[&m, &c64(1.)]);
        let s = self.d3("div.rn.f64", &[&over, &under]);
        let z = self.d3("mul.rn.f64", &[&s, &s]);
        let series: Vec<f64> = (0..8).rev().map(|k| 2. / f64::from(2 * k + 1)).collect();
        let p = self.poly64(&z, &series);
        let e = self.d3("cvt.rn.f64.s32", &[&e]);
        let e = self.d3("mul.rn.f64", &[&e, &c64(std::f64::consts::LN_2)]);
        let y = self.d3("fma.rn.f64", &[&p, &s, &e]);
        // Infinity and NaN stay; zero gives −∞ and negative values NaN.
        let finite = self.test("lt.f64", x, &c64(f64::INFINITY));
        let y = self.d3("selp.f64", &[&y, x, &finite]);
        let zero = self.test("eq.f64", x, &c64(0.));
        let y = self.d3("selp.f64", &[&c64(f64::NEG_INFINITY), &y, &zero]);
        let below = self.test("lt.f64", x, &c64(0.));
        self.d3("selp.f64", &[&c64(f64::NAN), &y, &below])
    }

    /// `ln(1 + x)`, with what the sum rounds off.
    fn log1p(&mut self, x: &str) -> String {
        let u = self.d3("add.rn.f64", &[x, &c64(1.)]);
        let y = self.log(&u);
        let back = self.d3("sub.rn.f64", &[&u, &c64(1.)]);
        let lost = self.d3("sub.rn.f64", &[x, &back]);
        let lost = self.d3("div.rn.f64", &[&lost, &u]);
        let fixed = self.d3("add.rn.f64", &[&y, &lost]);
        let some = self.test("gt.f64", &u, &c64(0.));
        let finite = self.test("lt.f64", &u, &c64(f64::INFINITY));
        let plain = self.p3("and.pred", &[&some, &finite]);
        self.d3("selp.f64", &[&fixed, &y, &plain])
    }

    /// The angle of (x, y).
    fn atan2(&mut self, y: &str, x: &str) -> String {
        use std::f64::consts::{FRAC_PI_2, FRAC_PI_4, PI};
        let (ax, ay) = (self.d3("abs.f64", &[x]), self.d3("abs.f64", &[y]));
        let low = self.d3("min.f64", &[&ax, &ay]);
        let high = self.d3("max.f64", &[&ax, &ay]);
        let t = self.d3("div.rn.f64", &[&low, &high]);
        let zero = self.test("eq.f64", &high, &c64(0.));
        let t = self.d3("selp.f64", &[&c64(0.), &t, &zero]);
        let end = self.test("eq.f64", &low, &c64(f64::INFINITY));
        let t = self.d3("selp.f64", &[&c64(1.), &t, &end]);
        // atan t = π/4 + atan((t − 1)/(t + 1)) keeps the series below tan(π/8).
        let far = self.test("gt.f64", &t, &c64(0.414_213_562_373_095));
        let over = self.d3("sub.rn.f64", &[&t, &c64(1.)]);
        let under = self.d3("add.rn.f64", &[&t, &c64(1.)]);
        let over = self.d3("selp.f64", &[&over, &t, &far]);
        let under = self.d3("selp.f64", &[&under, &c64(1.), &far]);
        let s = self.d3("div.rn.f64", &[&over, &under]);
        let z = self.d3("mul.rn.f64", &[&s, &s]);
        let series: Vec<f64> = (0..15)
            .rev()
            .map(|k| if k % 2 == 0 { 1. } else { -1. } / f64::from(2 * k + 1))
            .collect();
        let p = self.poly64(&z, &series);
        let base = self.d3("selp.f64", &[&c64(FRAC_PI_4), &c64(0.), &far]);
        let r = self.d3("fma.rn.f64", &[&p, &s, &base]);
        let turned = self.d3("sub.rn.f64", &[&c64(FRAC_PI_2), &r]);
        let steep = self.test("gt.f64", &ay, &ax);
        let r = self.d3("selp.f64", &[&turned, &r, &steep]);
        let turned = self.d3("sub.rn.f64", &[&c64(PI), &r]);
        let bits = self.rd3("mov.b64", &[x]);
        let left = self.test("lt.s64", &bits, "0");
        let r = self.d3("selp.f64", &[&turned, &r, &left]);
        let r = self.d3("copysign.f64", &[y, &r]);
        let sum = self.d3("add.rn.f64", &[x, y]);
        let one = self.test("nan.f64", x, y);
        self.d3("selp.f64", &[&sum, &r, &one])
    }

    /// Sine, cosine or tangent of `x`, which `w` holds as f64.
    fn circular(&mut self, op: Unary, x: &str, w: &str) -> String {
        use std::f64::consts::{FRAC_2_PI, FRAC_PI_2};
        // x = q·π/2 + r with |r| ≤ π/4.
        let (q, r) = (self.r(), self.d());
        let (large, reduced) = (self.label(), self.label());
        let size = self.f3("abs.f32", &[x]);
        let far = self.test("gt.f32", &size, &c32(1_048_576.));
        self.i(format!("@{far} bra {large}"));
        let n = self.d3("mul.rn.f64", &[w, &c64(FRAC_2_PI)]);
        let n = self.d3("cvt.rni.f64.f64", &[&n]);
        self.i(format!("cvt.rzi.s32.f64 {q}, {n}"));
        self.i(format!("neg.f64 {n}, {n}"));
        self.i(format!("fma.rn.f64 {r}, {n}, {}, {w}", c64(FRAC_PI_2)));
        self.i(format!(
            "fma.rn.f64 {r}, {n}, {}, {r}",
            c64(6.123_233_995_736_766e-17)
        ));
        self.i(format!("bra {reduced}"));
        self.at(&large);
        // Payne and Hanek: the bits of 2/π whose product with x is below 4, times the mantissa
        // modulo 4, in units of 2⁻⁶².
        let bits = self.r3("mov.b32", &[&size]);
        let e = self.r3("shr.u32", &[&bits, "23"]);
        let at = self.r3("sub.u32", &[&e, "128"]);
        let m = self.r3("shl.b32", &[&bits, "8"]);
        let m = self.r3("or.b32", &[&m, "0x80000000"]);
        let shift = self.r3("and.b32", &[&at, "31"]);
        let word = self.r3("shr.u32", &[&at, "5"]);
        let table = self.rd3("mov.u64", &["two_over_pi"]);
        let table = self.address(&table, &word, 4);
        let words: [String; 4] =
            std::array::from_fn(|k| self.r3("ld.global.u32", &[&format!("[{table}+{}]", 4 * k)]));
        let window: [String; 3] = std::array::from_fn(|k| {
            self.r3("shf.l.clamp.b32", &[&words[k + 1], &words[k], &shift])
        });
        let p = self.rd3("mul.wide.u32", &[&window[2], &m]);
        let p = self.rd3("shr.u64", &[&p, "32"]);
        let p = self.rd3("mad.wide.u32", &[&window[1], &m, &p]);
        let top = self.r3("mul.lo.u32", &[&window[0], &m]);
        let top = self.rd3("cvt.u64.u32", &[&top]);
        let top = self.rd3("shl.b64", &[&top, "32"]);
        let p = self.rd3("add.u64", &[&p, &top]);
        let turns = self.rd3("add.u64", &[&p, "0x2000000000000000"]);
        let turns = self.rd3("shr.u64", &[&turns, "62"]);
        let whole = self.rd3("shl.b64", &[&turns, "62"]);
        let part = self.rd3("sub.s64", &[&p, &whole]);
        let turns = self.r3("cvt.u32.u64", &[&turns]);
        let part = self.d3("cvt.rn.f64.s64", &[&part]);
        let unit = FRAC_PI_2 / (1u64 << 62) as f64;
        let part = self.d3("mul.rn.f64", &[&part, &c64(unit)]);
        let negative = self.test("lt.f32", x, &c32(0.));
        let back = self.r3("sub.s32", &["0", &turns]);
        self.i(format!("selp.b32 {q}, {back}, {turns}, {negative}"));
        let back = self.d3("neg.f64", &[&part]);
        self.i(format!("selp.f64 {r}, {back}, {part}, {negative}"));
        self.at(&reduced);
        let z = self.d3("mul.rn.f64", &[&r, &r]);
        // Taylor's coefficients of r^first, r^(first + 2), …, highest first.
        let series = |first: u32| -> Vec<f64> {
            let factorial = |n: u32| (1..=n).map(f64::from).product::<f64>();
            (0..7)
                .rev()
                .map(|k| if k % 2 == 0 { 1. } else { -1. } / factorial(first + 2 * k))
                .collect()
        };
        let sine = self.poly64(&z, &series(1));
        let sine = self.d3("mul.rn.f64", &[&sine, &r]);
        let cosine = self.poly64(&z, &series(0));
        if op == Unary::Cos {
            self.i(format!("add.s32 {q}, {q}, 1"));
        }
        let low = self.r3("and.b32", &[&q, "1"]);
        let odd = self.test("ne.b32", &low, "0");
        let over = self.d3("selp.f64", &[&cosine, &sine, &odd]);
        let (value, flip) = if op == Unary::Tan {
            let under = self.d3("selp.f64", &[&sine, &cosine, &odd]);
            (self.d3("div.rn.f64", &[&over, &under]), odd)
        } else {
            let high = self.r3("and.b32", &[&q, "2"]);
            (over, self.test("ne.b32", &high, "0"))
        };
        let minus = self.d3("neg.f64", &[&value]);
        let y = self.d3("selp.f64", &[&minus, &value, &flip]);
        let finite = self.test("lt.f32", &size, &c32(f32::INFINITY));
        self.d3("selp.f64", &[&y, &c64(f64::NAN), &finite])
    }
}

/// The PTX comparison of `op`: ordered, except that NaN differs from everything.
fn comparison(op: Binary, float: bool) -> Option<&'static str> {
    Some(match op {
        Binary::Equal => "eq",
        Binary::NotEqual if float => "neu",
        Binary::NotEqual => "ne",
        Binary::Less => "lt",
        Binary::LessEqual => "le",
        Binary::Greater => "gt",
        Binary::GreaterEqual => "ge",
        _ => return None,
    })
}
