//! PTX that nuvec generates (kernels in Rust, no CUDA C): element-wise
//! kernels and row reductions, for sm_80 and newer. Half types load to f32, compute in f32
//! and round to nearest even on store, so an f16/bf16 add or multiply is the IEEE result.
//! Elementwise transcendentals use polynomial approximations. Online attention uses PTX ex2.

pub use super::attention::{
    ATTENTION64, ATTENTION64_DECODE, ATTENTION64_GROUPED, ATTENTION128, ATTENTION256,
};
use std::fmt::Write;

/// An element type of the generated kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DType {
    /// 32-bit float.
    F32,
    /// IEEE half.
    F16,
    /// bfloat16.
    BF16,
}

impl DType {
    /// Bytes per element.
    pub fn size(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 | Self::BF16 => 2,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F16 => "f16",
            Self::BF16 => "bf16",
        }
    }
}

/// An element-wise operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Op {
    /// Pack a view into a contiguous buffer.
    Copy,
    /// `a + b`.
    Add,
    /// `a · b`.
    Mul,
    /// IEEE division rounded to nearest, ties to even.
    Div,
    /// Elementwise maximum, propagating either NaN.
    Maximum,
    /// `eᵃ`.
    Exp,
    /// Gaussian error function.
    Erf,
    /// Logistic sigmoid, evaluated without positive exponential overflow.
    Sigmoid,
}

impl Op {
    /// Its operand count.
    pub fn arity(self) -> usize {
        match self {
            Self::Add | Self::Mul | Self::Div | Self::Maximum => 2,
            Self::Copy | Self::Exp | Self::Erf | Self::Sigmoid => 1,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Copy => "copy",
            Self::Add => "add",
            Self::Mul => "mul",
            Self::Div => "div",
            Self::Maximum => "maximum",
            Self::Exp => "exp",
            Self::Erf => "erf",
            Self::Sigmoid => "sigmoid",
        }
    }
}

/// The most dimensions a strided kernel indexes.
pub const MAX_DIMS: usize = 8;

/// A generated kernel: its entry name and its PTX module.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Kernel {
    /// The entry point.
    pub name: String,
    /// The module's text.
    pub ptx: String,
}

/// Emits PTX with fresh virtual registers of each class.
#[derive(Default)]
struct Builder {
    body: String,
    r: u32,
    rd: u32,
    f: u32,
    h: u32,
    p: u32,
    label: u32,
}

impl Builder {
    fn r(&mut self) -> String {
        self.r += 1;
        format!("%r{}", self.r)
    }
    fn rd(&mut self) -> String {
        self.rd += 1;
        format!("%rd{}", self.rd)
    }
    fn f(&mut self) -> String {
        self.f += 1;
        format!("%f{}", self.f)
    }
    fn h(&mut self) -> String {
        self.h += 1;
        format!("%h{}", self.h)
    }
    fn p(&mut self) -> String {
        self.p += 1;
        format!("%p{}", self.p)
    }
    fn label(&mut self) -> String {
        self.label += 1;
        format!("L{}", self.label)
    }
    fn i(&mut self, line: impl AsRef<str>) {
        let _ = writeln!(self.body, "\t{};", line.as_ref());
    }
    fn at(&mut self, label: &str) {
        let _ = writeln!(self.body, "{label}:");
    }

    /// The module around one entry with these parameters.
    fn finish(self, name: &str, params: &[String], shared: Option<&str>) -> String {
        let mut s = String::from(".version 8.0\n.target sm_80\n.address_size 64\n\n");
        if let Some(shared) = shared {
            let _ = writeln!(s, "{shared}");
        }
        let _ = writeln!(
            s,
            ".visible .entry {name}(\n\t{}\n)\n{{",
            params.join(",\n\t")
        );
        for (class, ty, n) in [
            ("p", ".pred", self.p),
            ("r", ".b32", self.r),
            ("rd", ".b64", self.rd),
            ("f", ".f32", self.f),
            ("h", ".b16", self.h),
        ] {
            if n > 0 {
                let _ = writeln!(s, "\t.reg {ty} %{class}<{}>;", n + 1);
            }
        }
        s.push_str(&self.body);
        s.push_str("}\n");
        s
    }

    /// The global thread index (`ctaid.x · ntid.x + tid.x`), as u32.
    fn thread_index(&mut self) -> String {
        let (a, b, c, i) = (self.r(), self.r(), self.r(), self.r());
        self.i(format!("mov.u32 {a}, %ctaid.x"));
        self.i(format!("mov.u32 {b}, %ntid.x"));
        self.i(format!("mov.u32 {c}, %tid.x"));
        self.i(format!("mad.lo.u32 {i}, {a}, {b}, {c}"));
        i
    }

    /// An f32 register loaded from `addr` (a 64-bit global address) of `dtype`.
    fn load(&mut self, dtype: DType, addr: &str) -> String {
        let f = self.f();
        match dtype {
            DType::F32 => self.i(format!("ld.global.f32 {f}, [{addr}]")),
            DType::F16 => {
                let h = self.h();
                self.i(format!("ld.global.b16 {h}, [{addr}]"));
                self.i(format!("cvt.f32.f16 {f}, {h}"));
            }
            DType::BF16 => {
                // bf16 → f32 is exact: the bits move to the high half.
                let (h, r) = (self.h(), self.r());
                self.i(format!("ld.global.b16 {h}, [{addr}]"));
                self.i(format!("cvt.u32.u16 {r}, {h}"));
                self.i(format!("shl.b32 {r}, {r}, 16"));
                self.i(format!("mov.b32 {f}, {r}"));
            }
        }
        f
    }

    /// Stores f32 `f` at `addr` as `dtype`, rounded to nearest even.
    fn store(&mut self, dtype: DType, addr: &str, f: &str) {
        match dtype {
            DType::F32 => self.i(format!("st.global.f32 [{addr}], {f}")),
            DType::F16 => {
                let h = self.h();
                self.i(format!("cvt.rn.f16.f32 {h}, {f}"));
                self.i(format!("st.global.b16 [{addr}], {h}"));
            }
            DType::BF16 => {
                let h = self.h();
                self.i(format!("cvt.rn.bf16.f32 {h}, {f}"));
                self.i(format!("st.global.b16 [{addr}], {h}"));
            }
        }
    }

    /// `base + offset · size` for a 32-bit signed element offset.
    fn address(&mut self, base: &str, offset: &str, size: usize) -> String {
        let (wide, addr) = (self.rd(), self.rd());
        self.i(format!("mul.wide.s32 {wide}, {offset}, {size}"));
        self.i(format!("add.s64 {addr}, {base}, {wide}"));
        addr
    }

    /// `eˣ` of f32 `x`: x = n·ln2 + r (Cody–Waite, two-part ln 2), eʳ by its degree-7
    /// Taylor polynomial (|r| ≤ ln2/2: truncation 5·10⁻⁹ relative), then · 2ⁿ in two steps
    /// so that subnormal results and overflow to infinity come out right. NaN propagates.
    fn exp(&mut self, x: &str) -> String {
        let c = |v: f32| format!("0f{:08X}", v.to_bits());
        let (xc, t, n, r, p) = (self.f(), self.f(), self.f(), self.f(), self.f());
        self.i(format!("max.f32 {xc}, {x}, {}", c(-104.0)));
        self.i(format!("min.f32 {xc}, {xc}, {}", c(89.0)));
        self.i(format!(
            "mul.f32 {t}, {xc}, {}",
            c(std::f32::consts::LOG2_E)
        ));
        self.i(format!("cvt.rni.f32.f32 {n}, {t}"));
        // −ln 2 in two parts: the high part has 9 significant bits, so n · hi is exact.
        self.i(format!(
            "fma.rn.f32 {r}, {n}, {}, {xc}",
            c(f32::from_bits(0xBF31_7200))
        ));
        self.i(format!(
            "fma.rn.f32 {r}, {n}, {}, {r}",
            c(f32::from_bits(0xB5BF_BE8E))
        ));
        self.i(format!("mov.f32 {p}, {}", c(1.0 / 5040.0)));
        for k in [720.0f32, 120.0, 24.0, 6.0, 2.0, 1.0, 1.0] {
            self.i(format!("fma.rn.f32 {p}, {p}, {r}, {}", c(1.0 / k)));
        }
        // 2ⁿ = 2^(n1) · 2^(n2), each exponent in the normal range.
        let (ni, n1, n2, b1, b2, s1, s2) = (
            self.r(),
            self.r(),
            self.r(),
            self.r(),
            self.r(),
            self.f(),
            self.f(),
        );
        self.i(format!("cvt.rzi.s32.f32 {ni}, {n}"));
        self.i(format!("shr.s32 {n1}, {ni}, 1"));
        self.i(format!("sub.s32 {n2}, {ni}, {n1}"));
        self.i(format!("add.s32 {b1}, {n1}, 127"));
        self.i(format!("shl.b32 {b1}, {b1}, 23"));
        self.i(format!("add.s32 {b2}, {n2}, 127"));
        self.i(format!("shl.b32 {b2}, {b2}, 23"));
        self.i(format!("mov.b32 {s1}, {b1}"));
        self.i(format!("mov.b32 {s2}, {b2}"));
        let (y, nan) = (self.f(), self.p());
        self.i(format!("mul.f32 {y}, {p}, {s1}"));
        self.i(format!("mul.f32 {y}, {y}, {s2}"));
        self.i(format!("setp.nan.f32 {nan}, {x}, {x}"));
        self.i(format!("selp.f32 {y}, {x}, {y}, {nan}"));
        y
    }

    // Same piecewise polynomial as kernels::erf in nuvec-core. In the outer
    // interval exp(r) is below 0.2, so 1 - exp(r) avoids cancellation.
    fn erf(&mut self, x: &str) -> String {
        let c = |v: f32| format!("0f{:08X}", v.to_bits());
        let (t, s, r) = (self.f(), self.f(), self.f());
        let (outer, tail, done) = (self.p(), self.label(), self.label());
        self.i(format!("abs.f32 {t}, {x}"));
        self.i(format!("setp.gt.f32 {outer}, {t}, {}", c(0.927_734_4)));
        self.i(format!("@{outer} bra {tail}"));
        self.i(format!("mul.rn.f32 {s}, {x}, {x}"));
        self.i(format!("mov.f32 {r}, {}", c(-5.967_617e-4)));
        for a in [
            4.991_194_2e-3,
            -2.676_813_5e-2,
            1.128_199_3e-1,
            -3.761_253_4e-1,
            1.283_791_7e-1,
        ] {
            self.i(format!("fma.rn.f32 {r}, {r}, {s}, {}", c(a)));
        }
        self.i(format!("fma.rn.f32 {r}, {r}, {x}, {x}"));
        self.i(format!("bra {done}"));
        self.at(&tail);
        // erf(4) rounds to 1 in f32. Clamp before squaring, including infinity.
        self.i(format!("min.f32 {t}, {t}, {}", c(4.0)));
        self.i(format!("mul.rn.f32 {s}, {t}, {t}"));
        let u = self.f();
        self.i(format!(
            "fma.rn.f32 {r}, {}, {t}, {}",
            c(-1.728_534_7e-5),
            c(3.831_971_3e-4)
        ));
        self.i(format!(
            "fma.rn.f32 {u}, {}, {t}, {}",
            c(-3.883_964_4e-3),
            c(2.425_462_2e-2)
        ));
        self.i(format!("fma.rn.f32 {r}, {r}, {s}, {u}"));
        for a in [-1.067_778_8e-1, -6.348_467e-1, -1.287_175_1e-1] {
            self.i(format!("fma.rn.f32 {r}, {r}, {t}, {}", c(a)));
        }
        self.i(format!("neg.f32 {u}, {t}"));
        self.i(format!("fma.rn.f32 {r}, {r}, {t}, {u}"));
        let exp = self.exp(&r);
        self.i(format!("sub.rn.f32 {r}, {}, {exp}", c(1.0)));
        self.i(format!("copysign.f32 {r}, {x}, {r}"));
        self.at(&done);
        r
    }

    fn apply(&mut self, op: Op, args: &[String]) -> String {
        match op {
            Op::Add | Op::Mul | Op::Div => {
                let y = self.f();
                let m = op.name();
                self.i(format!("{m}.rn.f32 {y}, {}, {}", args[0], args[1]));
                y
            }
            Op::Maximum => {
                let y = self.f();
                self.i(format!("max.NaN.f32 {y}, {}, {}", args[0], args[1]));
                y
            }
            Op::Copy => args[0].clone(),
            Op::Exp => self.exp(&args[0]),
            Op::Erf => self.erf(&args[0]),
            Op::Sigmoid => {
                // For negative x use t / (1 + t), otherwise 1 / (1 + t).
                // t = exp(-abs(x)) keeps representable negative tails.
                let x = &args[0];
                let (z, neg, denom, y) = (self.f(), self.p(), self.f(), self.f());
                self.i(format!("abs.f32 {z}, {x}"));
                self.i(format!("neg.f32 {z}, {z}"));
                let t = self.exp(&z);
                self.i(format!("add.rn.f32 {denom}, {t}, 0f3F800000"));
                self.i(format!("setp.lt.f32 {neg}, {x}, 0f00000000"));
                self.i(format!("selp.f32 {y}, {t}, 0f3F800000, {neg}"));
                self.i(format!("div.rn.f32 {y}, {y}, {denom}"));
                y
            }
        }
    }
}

/// The element-wise kernel of `op` on `dtype`. With `dims = None` every operand is
/// contiguous and the output is too: parameters `(out, in…, n)`. With `Some(d)` the output
/// is contiguous and each input has its own element strides over `d ≤ 8` dimensions (0
/// broadcasts, negative walks backwards; the base pointer is the view's first element):
/// parameters `(out, in…, n, shape[8], strides₀[8], …)`, all 32-bit.
pub fn elementwise(op: Op, dtype: DType, dims: Option<usize>) -> Kernel {
    generate_elementwise(op, dtype, dims, false)
}

/// Strided f32 copy into rows of a wider output. The last two parameters are
/// the number of columns to copy and the output pitch, both in elements.
pub fn copy_rows(dims: usize) -> Kernel {
    generate_elementwise(Op::Copy, DType::F32, Some(dims), true)
}

fn generate_elementwise(op: Op, dtype: DType, dims: Option<usize>, pitched: bool) -> Kernel {
    let arity = op.arity();
    let layout = dims.map_or_else(|| "c".to_string(), |d| format!("s{d}"));
    let operation = if pitched { "copy_rows" } else { op.name() };
    let name = format!("nuvec_{operation}_{}_{layout}", dtype.name());
    let mut params = vec![".param .u64 out".to_string()];
    params.extend((0..arity).map(|k| format!(".param .u64 in{k}")));
    params.push(".param .u32 n".into());
    if dims.is_some() {
        params.push(format!(".param .align 4 .b8 shape[{}]", 4 * MAX_DIMS));
        params.extend(
            (0..arity).map(|k| format!(".param .align 4 .b8 strides{k}[{}]", 4 * MAX_DIMS)),
        );
    }
    if pitched {
        params.extend([".param .u32 width".into(), ".param .u32 pitch".into()]);
    }
    let mut b = Builder::default();
    let i = b.thread_index();
    let (n, done, oob) = (b.r(), b.label(), b.p());
    b.i(format!("ld.param.u32 {n}, [n]"));
    b.i(format!("setp.ge.u32 {oob}, {i}, {n}"));
    b.i(format!("@{oob} bra {done}"));
    let out = b.rd();
    b.i(format!("ld.param.u64 {out}, [out]"));
    b.i(format!("cvta.to.global.u64 {out}, {out}"));
    let bases: Vec<String> = (0..arity)
        .map(|k| {
            let base = b.rd();
            b.i(format!("ld.param.u64 {base}, [in{k}]"));
            b.i(format!("cvta.to.global.u64 {base}, {base}"));
            base
        })
        .collect();
    let offsets: Vec<String> = match dims {
        None => vec![i.clone(); arity],
        Some(d) => {
            let offs: Vec<String> = (0..arity)
                .map(|_| {
                    let o = b.r();
                    b.i(format!("mov.u32 {o}, 0"));
                    o
                })
                .collect();
            // Peel the index from the innermost dimension outwards.
            let rest = b.r();
            b.i(format!("mov.u32 {rest}, {i}"));
            for axis in (0..d).rev() {
                let (size, q, rem) = (b.r(), b.r(), b.r());
                b.i(format!("ld.param.u32 {size}, [shape+{}]", 4 * axis));
                b.i(format!("div.u32 {q}, {rest}, {size}"));
                b.i(format!("mul.lo.u32 {rem}, {q}, {size}"));
                b.i(format!("sub.u32 {rem}, {rest}, {rem}"));
                for (k, o) in offs.iter().enumerate() {
                    let stride = b.r();
                    b.i(format!("ld.param.u32 {stride}, [strides{k}+{}]", 4 * axis));
                    b.i(format!("mad.lo.s32 {o}, {rem}, {stride}, {o}"));
                }
                b.i(format!("mov.u32 {rest}, {q}"));
            }
            offs
        }
    };
    let args: Vec<String> = bases
        .iter()
        .zip(&offsets)
        .map(|(base, off)| {
            let addr = b.address(base, off, dtype.size());
            b.load(dtype, &addr)
        })
        .collect();
    let y = b.apply(op, &args);
    if pitched {
        let (width, gap, row) = (b.r(), b.r(), b.r());
        b.i(format!("ld.param.u32 {width}, [width]"));
        b.i(format!("ld.param.u32 {gap}, [pitch]"));
        b.i(format!("sub.u32 {gap}, {gap}, {width}"));
        b.i(format!("div.u32 {row}, {i}, {width}"));
        b.i(format!("mad.lo.u32 {i}, {row}, {gap}, {i}"));
    }
    let addr = b.address(&out, &i, dtype.size());
    b.store(dtype, &addr, &y);
    b.at(&done);
    b.i("ret");
    Kernel {
        ptx: b.finish(&name, &params, None),
        name,
    }
}

/// Convert contiguous floating-point storage with one final rounding.
pub fn convert(from: DType, to: DType) -> Kernel {
    let name = format!("convert_{}_{}", from.name(), to.name());
    let mut b = Builder::default();
    let i = b.thread_index();
    let (n, stop, done) = (b.r(), b.p(), b.label());
    b.i(format!("ld.param.u32 {n}, [elements]"));
    b.i(format!("setp.ge.u32 {stop}, {i}, {n}"));
    b.i(format!("@{stop} bra {done}"));
    let (x, y) = (b.rd(), b.rd());
    b.i(format!("ld.param.u64 {x}, [src]"));
    b.i(format!("ld.param.u64 {y}, [dst]"));
    let x = b.address(&x, &i, from.size());
    let y = b.address(&y, &i, to.size());
    let v = b.load(from, &x);
    b.store(to, &y, &v);
    b.at(&done);
    b.i("ret");
    let params = [".param .u64 dst", ".param .u64 src", ".param .u32 elements"].map(String::from);
    Kernel {
        ptx: b.finish(&name, &params, None),
        name,
    }
}

/// Four warps per block. Each warp produces a single dot product.
/// One lane reads one packed word per iteration. No weight expansion buffer.
pub fn affine4(dtype: DType) -> Kernel {
    let name = format!("affine4_{}", dtype.name());
    let mut b = Builder::default();
    let (idx, lane, total, n, k, row, col) = (b.r(), b.r(), b.r(), b.r(), b.r(), b.r(), b.r());
    let (stop, loop_top, reduce, done) = (b.p(), b.label(), b.label(), b.label());
    // Form the warp index directly: the global thread index can exceed u32.
    b.i(format!("mov.u32 {idx}, %ctaid.x"));
    b.i(format!("mov.u32 {lane}, %tid.x"));
    b.i(format!("shr.u32 {row}, {lane}, 5"));
    b.i(format!("mad.lo.u32 {idx}, {idx}, 4, {row}"));
    b.i(format!("and.b32 {lane}, {lane}, 31"));
    b.i(format!("ld.param.u32 {total}, [outputs]"));
    b.i(format!("setp.ge.u32 {stop}, {idx}, {total}"));
    b.i(format!("@{stop} bra {done}"));
    b.i(format!("ld.param.u32 {n}, [cols]"));
    b.i(format!("ld.param.u32 {k}, [depth]"));
    b.i(format!("div.u32 {row}, {idx}, {n}"));
    b.i(format!("rem.u32 {col}, {idx}, {n}"));
    let [dst, x, w, s, bias] = ["dst", "src", "codes", "scales", "biases"].map(|p| {
        let reg = b.rd();
        b.i(format!("ld.param.u64 {reg}, [{p}]"));
        reg
    });
    let (words, j, wi, xi, gi, bits) = (b.r(), b.r(), b.r(), b.r(), b.r(), b.r());
    let sum = b.f();
    b.i(format!("mov.f32 {sum}, 0f00000000"));
    b.i(format!("shr.u32 {words}, {k}, 3"));
    b.i(format!("mov.u32 {j}, {lane}"));
    b.at(&loop_top);
    b.i(format!("setp.ge.u32 {stop}, {j}, {words}"));
    b.i(format!("@{stop} bra {reduce}"));
    b.i(format!("mad.lo.u32 {wi}, {col}, {words}, {j}"));
    b.i(format!("shr.u32 {gi}, {wi}, 3"));
    b.i(format!("shl.b32 {xi}, {j}, 3"));
    b.i(format!("mad.lo.u32 {xi}, {row}, {k}, {xi}"));
    let word = b.address(&w, &wi, 4);
    b.i(format!("ld.global.u32 {bits}, [{word}]"));
    let sa = b.address(&s, &gi, dtype.size());
    let ba = b.address(&bias, &gi, dtype.size());
    let scale = b.load(dtype, &sa);
    let offset = b.load(dtype, &ba);
    let xa = b.address(&x, &xi, dtype.size());
    for i in 0..8 {
        let v = b.load(dtype, &format!("{xa}+{}", i * dtype.size()));
        let (code, weight) = (b.r(), b.f());
        b.i(format!("bfe.u32 {code}, {bits}, {}, 4", 4 * i));
        b.i(format!("cvt.rn.f32.u32 {weight}, {code}"));
        b.i(format!("fma.rn.f32 {weight}, {weight}, {scale}, {offset}"));
        b.i(format!("fma.rn.f32 {sum}, {weight}, {v}, {sum}"));
    }
    b.i(format!("add.u32 {j}, {j}, 32"));
    b.i(format!("bra {loop_top}"));
    b.at(&reduce);
    for delta in [16, 8, 4, 2, 1] {
        let t = b.f();
        b.i(format!(
            "shfl.sync.bfly.b32 {t}, {sum}, {delta}, 31, 0xffffffff"
        ));
        b.i(format!("add.rn.f32 {sum}, {sum}, {t}"));
    }
    b.i(format!("setp.ne.u32 {stop}, {lane}, 0"));
    b.i(format!("@{stop} bra {done}"));
    let output = b.address(&dst, &idx, dtype.size());
    b.store(dtype, &output, &sum);
    b.at(&done);
    b.i("ret");
    let params = [
        ".param .u64 dst",
        ".param .u64 src",
        ".param .u64 codes",
        ".param .u64 scales",
        ".param .u64 biases",
        ".param .u32 outputs",
        ".param .u32 cols",
        ".param .u32 depth",
    ]
    .map(String::from);
    Kernel {
        ptx: b.finish(&name, &params, None),
        name,
    }
}

#[test]
fn packed_projection_abi() {
    for dt in [DType::F32, DType::BF16] {
        let code = affine4(dt).ptx;
        assert_eq!(code.matches("bfe.u32").count(), 8);
        assert_eq!(code.matches("shfl.sync").count(), 5);
        assert_eq!(code.matches("st.global").count(), 1);
        assert!(code.contains("ld.global.u32"));
    }
}

#[test]
fn float_conversion_abi() {
    assert!(
        convert(DType::F32, DType::F16)
            .ptx
            .contains("cvt.rn.f16.f32")
    );
    assert!(convert(DType::F16, DType::F32).ptx.contains("cvt.f32.f16"));
    assert!(
        convert(DType::F32, DType::BF16)
            .ptx
            .contains("cvt.rn.bf16.f32")
    );
}

/// Threads per block of [`row_sum`].
pub const ROW_THREADS: u32 = 256;

/// Stable softmax in registers. Each lane holds up to 32 adjacent warp tiles.
/// Inactive columns contribute negative infinity to max and zero to the sum.
pub fn softmax(items: u32) -> Kernel {
    assert!(items.is_power_of_two() && items <= 32);
    let name = format!("nuvec_softmax_{items}");
    let params = [
        ".param .u64 out".into(),
        ".param .u64 in0".into(),
        ".param .u32 len".into(),
    ];
    let mut b = Builder::default();
    let (row, lane, n, index) = (b.r(), b.r(), b.r(), b.r());
    let (src, dst) = (b.rd(), b.rd());
    b.i(format!("mov.u32 {row}, %ctaid.x"));
    b.i(format!("mov.u32 {lane}, %tid.x"));
    b.i(format!("ld.param.u32 {n}, [len]"));
    b.i(format!("ld.param.u64 {src}, [in0]"));
    b.i(format!("ld.param.u64 {dst}, [out]"));
    b.i(format!("mad.lo.u32 {index}, {row}, {n}, {lane}"));
    let input = b.address(&src, &index, 4);
    let output = b.address(&dst, &index, 4);
    let peak = b.f();
    b.i(format!("mov.f32 {peak}, 0fff800000"));
    let mut values = Vec::new();
    for j in 0..items {
        let (col, valid, v) = (b.r(), b.p(), b.f());
        b.i(format!("add.u32 {col}, {lane}, {}", j * 32));
        b.i(format!("setp.lt.u32 {valid}, {col}, {n}"));
        b.i(format!("mov.f32 {v}, 0fff800000"));
        b.i(format!("@{valid} ld.global.f32 {v}, [{input}+{}]", j * 128));
        b.i(format!("max.f32 {peak}, {peak}, {v}"));
        values.push((v, valid));
    }
    let reduce = |b: &mut Builder, op: &str, acc: &str| {
        for delta in [16, 8, 4, 2, 1] {
            let other = b.f();
            b.i(format!(
                "shfl.sync.bfly.b32 {other}, {acc}, {delta}, 31, 0xffffffff"
            ));
            b.i(format!("{op}.f32 {acc}, {acc}, {other}"));
        }
    };
    reduce(&mut b, "max", &peak);
    let sum = b.f();
    b.i(format!("mov.f32 {sum}, 0f00000000"));
    for (v, _) in &values {
        b.i(format!("sub.f32 {v}, {v}, {peak}"));
        b.i(format!("mul.f32 {v}, {v}, 0f3fb8aa3b"));
        b.i(format!("ex2.approx.f32 {v}, {v}"));
        b.i(format!("add.f32 {sum}, {sum}, {v}"));
    }
    reduce(&mut b, "add", &sum);
    b.i(format!("rcp.rn.f32 {sum}, {sum}"));
    for (j, (v, valid)) in values.iter().enumerate() {
        b.i(format!("mul.f32 {v}, {v}, {sum}"));
        b.i(format!(
            "@{valid} st.global.f32 [{output}+{}], {v}",
            j * 128
        ));
    }
    b.i("ret");
    Kernel {
        ptx: b.finish(&name, &params, None),
        name,
    }
}

/// The sum of each contiguous row: parameters `(out, in, len, rows)`, one block of
/// [`ROW_THREADS`] per row. Each thread accumulates a strided share in f32, warps reduce
/// with shuffles, and the first warp reduces the warps' sums; the result is rounded to
/// `dtype`. Rows of a few elements leave most of the block idle.
pub fn row_sum(dtype: DType) -> Kernel {
    reduce_rows(dtype, false)
}

/// One block per row. Parameters after the row-sum ABI are a weight pointer,
/// weight stride (0 for a scalar unit weight) and f32 epsilon.
pub fn rms_norm() -> Kernel {
    reduce_rows(DType::F32, true)
}

fn reduce_rows(dtype: DType, rms: bool) -> Kernel {
    let op = if rms { "rms_norm" } else { "row_sum" };
    let name = format!("nuvec_{op}_{}", dtype.name());
    let mut params = vec![
        ".param .u64 out".to_string(),
        ".param .u64 in0".into(),
        ".param .u32 len".into(),
        ".param .u32 rows".into(),
    ];
    let mut shared = format!(".shared .align 4 .f32 warp_sums[{}];", ROW_THREADS / 32);
    if rms {
        params.extend([
            ".param .u64 weights".into(),
            ".param .u32 wstep".into(),
            ".param .f32 epsilon".into(),
        ]);
        shared.push_str("\n.shared .align 4 .f32 inv_rms;");
    }
    let mut b = Builder::default();
    let (row, tid, len) = (b.r(), b.r(), b.r());
    b.i(format!("mov.u32 {row}, %ctaid.x"));
    b.i(format!("mov.u32 {tid}, %tid.x"));
    b.i(format!("ld.param.u32 {len}, [len]"));
    let (out, input) = (b.rd(), b.rd());
    b.i(format!("ld.param.u64 {out}, [out]"));
    b.i(format!("cvta.to.global.u64 {out}, {out}"));
    b.i(format!("ld.param.u64 {input}, [in0]"));
    b.i(format!("cvta.to.global.u64 {input}, {input}"));
    // The row's first element: in + row · len · size (64-bit).
    let (start, base) = (b.rd(), b.rd());
    b.i(format!("mul.wide.u32 {start}, {row}, {len}"));
    b.i(format!("mul.lo.u64 {start}, {start}, {}", dtype.size()));
    b.i(format!("add.s64 {base}, {input}, {start}"));
    let (acc, j) = (b.f(), b.r());
    b.i(format!("mov.f32 {acc}, 0f00000000"));
    b.i(format!("mov.u32 {j}, {tid}"));
    let (top, end, stop) = (b.label(), b.label(), b.p());
    b.at(&top);
    b.i(format!("setp.ge.u32 {stop}, {j}, {len}"));
    b.i(format!("@{stop} bra {end}"));
    let (wide, addr) = (b.rd(), b.rd());
    b.i(format!("mul.wide.u32 {wide}, {j}, {}", dtype.size()));
    b.i(format!("add.s64 {addr}, {base}, {wide}"));
    let v = b.load(dtype, &addr);
    if rms {
        b.i(format!("fma.rn.f32 {acc}, {v}, {v}, {acc}"));
    } else {
        b.i(format!("add.f32 {acc}, {acc}, {v}"));
    }
    b.i(format!("add.u32 {j}, {j}, {ROW_THREADS}"));
    b.i(format!("bra {top}"));
    b.at(&end);
    let warp = |b: &mut Builder, acc: &str| {
        for d in [16, 8, 4, 2, 1] {
            let o = b.f();
            b.i(format!(
                "shfl.sync.bfly.b32 {o}, {acc}, {d}, 31, 0xffffffff"
            ));
            b.i(format!("add.f32 {acc}, {acc}, {o}"));
        }
    };
    warp(&mut b, &acc);
    let (lane, wid, first, slot, sbase) = (b.r(), b.r(), b.p(), b.r(), b.r());
    b.i(format!("and.b32 {lane}, {tid}, 31"));
    b.i(format!("shr.u32 {wid}, {tid}, 5"));
    b.i(format!("setp.eq.u32 {first}, {lane}, 0"));
    b.i(format!("mov.u32 {sbase}, warp_sums"));
    b.i(format!("mad.lo.u32 {slot}, {wid}, 4, {sbase}"));
    b.i(format!("@{first} st.shared.f32 [{slot}], {acc}"));
    b.i("bar.sync 0");
    let (skip, warp0) = (b.label(), b.p());
    b.i(format!("setp.ne.u32 {warp0}, {wid}, 0"));
    b.i(format!("@{warp0} bra {skip}"));
    let (total, valid, lslot) = (b.f(), b.p(), b.r());
    b.i(format!("mov.f32 {total}, 0f00000000"));
    b.i(format!("setp.lt.u32 {valid}, {lane}, {}", ROW_THREADS / 32));
    b.i(format!("mad.lo.u32 {lslot}, {lane}, 4, {sbase}"));
    b.i(format!("@{valid} ld.shared.f32 {total}, [{lslot}]"));
    warp(&mut b, &total);
    let (not_first, oaddr, owide) = (b.p(), b.rd(), b.rd());
    b.i(format!("setp.ne.u32 {not_first}, {lane}, 0"));
    b.i(format!("@{not_first} bra {skip}"));
    if rms {
        let (scale, eps, width) = (b.f(), b.f(), b.f());
        b.i(format!("ld.param.f32 {eps}, [epsilon]"));
        b.i(format!("cvt.rn.f32.u32 {width}, {len}"));
        b.i(format!("div.rn.f32 {total}, {total}, {width}"));
        b.i(format!("add.rn.f32 {total}, {total}, {eps}"));
        b.i(format!("sqrt.rn.f32 {total}, {total}"));
        b.i(format!("div.rn.f32 {scale}, 0f3F800000, {total}"));
        b.i(format!("st.shared.f32 [inv_rms], {scale}"));
        b.at(&skip);
        b.i("bar.sync 0");
        b.i(format!("ld.shared.f32 {scale}, [inv_rms]"));
        let (weights, step, index) = (b.rd(), b.r(), b.r());
        b.i(format!("ld.param.u64 {weights}, [weights]"));
        b.i(format!("cvta.to.global.u64 {weights}, {weights}"));
        b.i(format!("ld.param.u32 {step}, [wstep]"));
        b.i(format!("add.s64 {oaddr}, {out}, {start}"));
        b.i(format!("mov.u32 {j}, {tid}"));
        let (write, done) = (b.label(), b.label());
        b.at(&write);
        b.i(format!("setp.ge.u32 {stop}, {j}, {len}"));
        b.i(format!("@{stop} bra {done}"));
        let xaddr = b.address(&base, &j, 4);
        let x = b.load(dtype, &xaddr);
        b.i(format!("mul.lo.u32 {index}, {j}, {step}"));
        let waddr = b.address(&weights, &index, 4);
        let w = b.load(dtype, &waddr);
        b.i(format!("mul.rn.f32 {x}, {x}, {scale}"));
        b.i(format!("mul.rn.f32 {x}, {x}, {w}"));
        let dst = b.address(&oaddr, &j, 4);
        b.store(dtype, &dst, &x);
        b.i(format!("add.u32 {j}, {j}, {ROW_THREADS}"));
        b.i(format!("bra {write}"));
        b.at(&done);
    } else {
        b.i(format!("mul.wide.u32 {owide}, {row}, {}", dtype.size()));
        b.i(format!("add.s64 {oaddr}, {out}, {owide}"));
        b.store(dtype, &oaddr, &total);
        b.at(&skip);
    }
    b.i("ret");
    Kernel {
        ptx: b.finish(&name, &params, Some(&shared)),
        name,
    }
}

/// Bounded token lookup, affine unpacking, rotary embedding and greedy selection.
pub const DECODE: &str = include_str!("decode.ptx");

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encoder_input_kernels() {
        let copy = copy_rows(3);
        assert!(copy.ptx.contains(".param .u32 pitch"));
        assert_ne!(copy.name, elementwise(Op::Copy, DType::F32, Some(3)).name);
        let norm = rms_norm();
        assert_eq!(norm.ptx.matches("bar.sync").count(), 2);
        assert!(norm.ptx.contains("sqrt.rn.f32"));
        assert_ne!(norm.name, row_sum(DType::F32).name);
    }

    #[test]
    fn kernels_are_well_formed() {
        for op in [
            Op::Copy,
            Op::Add,
            Op::Mul,
            Op::Div,
            Op::Maximum,
            Op::Exp,
            Op::Erf,
            Op::Sigmoid,
        ] {
            for dtype in [DType::F32, DType::F16, DType::BF16] {
                for dims in [None, Some(1), Some(4)] {
                    let k = elementwise(op, dtype, dims);
                    if op == Op::Div {
                        assert_eq!(op.arity(), 2);
                        assert!(k.ptx.contains("div.rn.f32"));
                    }
                    if op == Op::Maximum {
                        assert_eq!(op.arity(), 2);
                        assert!(k.ptx.contains("max.NaN.f32"));
                    }
                    assert!(k.ptx.contains(&format!(".visible .entry {}(", k.name)));
                    assert_eq!(k.ptx.matches('{').count(), k.ptx.matches('}').count());
                }
            }
        }
        assert!(row_sum(DType::BF16).ptx.contains("shfl.sync.bfly.b32"));
    }
}
