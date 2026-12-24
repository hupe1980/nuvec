//! PTX that nuvec writes for sm_80 and newer (kernels in Rust, no CUDA C): the builder, row
//! normalization, packed products and rotary embeddings. Half types load to f32, compute in f32
//! and round to nearest even on store.

pub use super::attention::{
    PAGE_CHUNK, PREFILL_QUERIES, attention, decode_attention, paged_attention, paged_write,
    prefill_attention,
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

    pub(super) fn name(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F16 => "f16",
            Self::BF16 => "bf16",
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
pub(super) struct Builder {
    body: String,
    r: u32,
    rd: u32,
    f: u32,
    h: u32,
    d: u32,
    p: u32,
    label: u32,
}

impl Builder {
    /// The nearest TF32 value to the f32 bits `x`, and the first eleven bits of the exact
    /// remainder: together at least 21 bits. Integer rounding saves the conversion's checks
    /// for NaN.
    pub(super) fn split_tf32(&mut self, x: &str) -> (String, String) {
        let (f, high, low) = (self.f(), self.f(), self.f());
        let (h, r) = (self.r(), self.r());
        self.i(format!("mov.b32 {f}, {x}"));
        self.i(format!("add.u32 {h}, {x}, 0x1000"));
        self.i(format!("and.b32 {h}, {h}, 0xFFFFE000"));
        self.i(format!("mov.b32 {high}, {h}"));
        self.i(format!("sub.rn.f32 {low}, {f}, {high}"));
        self.i(format!("mov.b32 {r}, {low}"));
        self.i(format!("and.b32 {r}, {r}, 0xFFFFE000"));
        (h, r)
    }

    pub(super) fn r(&mut self) -> String {
        self.r += 1;
        format!("%r{}", self.r)
    }
    pub(super) fn rd(&mut self) -> String {
        self.rd += 1;
        format!("%rd{}", self.rd)
    }
    pub(super) fn f(&mut self) -> String {
        self.f += 1;
        format!("%f{}", self.f)
    }
    pub(super) fn h(&mut self) -> String {
        self.h += 1;
        format!("%h{}", self.h)
    }
    pub(super) fn d(&mut self) -> String {
        self.d += 1;
        format!("%d{}", self.d)
    }
    pub(super) fn p(&mut self) -> String {
        self.p += 1;
        format!("%p{}", self.p)
    }
    pub(super) fn label(&mut self) -> String {
        self.label += 1;
        format!("L{}", self.label)
    }
    pub(super) fn i(&mut self, line: impl AsRef<str>) {
        let _ = writeln!(self.body, "\t{};", line.as_ref());
    }
    pub(super) fn at(&mut self, label: &str) {
        let _ = writeln!(self.body, "{label}:");
    }

    /// The module around one entry with these parameters.
    pub(super) fn finish(self, name: &str, params: &[String], shared: Option<&str>) -> String {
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
            ("d", ".f64", self.d),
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
    pub(super) fn thread_index(&mut self) -> String {
        let (a, b, c, i) = (self.r(), self.r(), self.r(), self.r());
        self.i(format!("mov.u32 {a}, %ctaid.x"));
        self.i(format!("mov.u32 {b}, %ntid.x"));
        self.i(format!("mov.u32 {c}, %tid.x"));
        self.i(format!("mad.lo.u32 {i}, {a}, {b}, {c}"));
        i
    }

    /// An f32 register loaded from `addr` (a 64-bit global address) of `dtype`.
    pub(super) fn load(&mut self, dtype: DType, addr: &str) -> String {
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

    /// Loads the value at `addr` without converting it, for [`Builder::value`]: a conversion
    /// waits for the load, and with it everything after.
    pub(super) fn fetch(&mut self, dtype: DType, addr: &str) -> String {
        if dtype == DType::F32 {
            return self.load(dtype, addr);
        }
        let r = self.r();
        self.i(format!("ld.global.u16 {r}, [{addr}]"));
        r
    }

    /// What [`Builder::fetch`] loaded, as f32.
    pub(super) fn value(&mut self, dtype: DType, fetched: &str) -> String {
        match dtype {
            DType::F32 => fetched.to_owned(),
            _ => self.half(dtype, fetched),
        }
    }

    /// The value of a half type in the low bits of `r`.
    pub(super) fn half(&mut self, dtype: DType, r: &str) -> String {
        let f = self.f();
        if dtype == DType::BF16 {
            let high = self.r();
            self.i(format!("shl.b32 {high}, {r}, 16"));
            self.i(format!("mov.b32 {f}, {high}"));
        } else {
            let h = self.h();
            self.i(format!("cvt.u16.u32 {h}, {r}"));
            self.i(format!("cvt.f32.f16 {f}, {h}"));
        }
        f
    }

    /// Two or four consecutive values at `addr + offset` as f32, in one vector load.
    pub(super) fn load_run(
        &mut self,
        dtype: DType,
        addr: &str,
        offset: usize,
        run: usize,
    ) -> Vec<String> {
        let f: Vec<String> = (0..run).map(|_| self.f()).collect();
        let list = f.join(", ");
        if dtype == DType::F32 {
            self.i(format!(
                "ld.global.v{run}.f32 {{{list}}}, [{addr}+{offset}]"
            ));
            return f;
        }
        let h: Vec<String> = (0..run).map(|_| self.h()).collect();
        self.i(format!(
            "ld.global.v{run}.u16 {{{}}}, [{addr}+{offset}]",
            h.join(", ")
        ));
        for (f, h) in f.iter().zip(h) {
            if dtype == DType::F16 {
                self.i(format!("cvt.f32.f16 {f}, {h}"));
                continue;
            }
            let r = self.r();
            self.i(format!("cvt.u32.u16 {r}, {h}"));
            self.i(format!("shl.b32 {r}, {r}, 16"));
            self.i(format!("mov.b32 {f}, {r}"));
        }
        f
    }

    /// Eight consecutive values from `addr` as f32, in vectors when `aligned` to 16 bytes.
    pub(super) fn load8(&mut self, dtype: DType, addr: &str, aligned: bool) -> [String; 8] {
        if !aligned {
            return std::array::from_fn(|i| {
                self.load(dtype, &format!("{addr}+{}", i * dtype.size()))
            });
        }
        if dtype == DType::F16 {
            let mut f = self.load_run(dtype, addr, 0, 4);
            f.extend(self.load_run(dtype, addr, 8, 4));
            return f.try_into().expect("eight values");
        }
        let f: [String; 8] = std::array::from_fn(|_| self.f());
        if dtype == DType::F32 {
            for (half, regs) in f.chunks(4).enumerate() {
                let list = regs.join(", ");
                self.i(format!(
                    "ld.global.v4.f32 {{{list}}}, [{addr}+{}]",
                    16 * half
                ));
            }
        } else {
            let words: [String; 4] = std::array::from_fn(|_| self.r());
            let list = words.join(", ");
            self.i(format!("ld.global.v4.u32 {{{list}}}, [{addr}]"));
            for (word, pair) in words.iter().zip(f.chunks(2)) {
                let low = self.r();
                self.i(format!("shl.b32 {low}, {word}, 16"));
                self.i(format!("mov.b32 {}, {low}", pair[0]));
                self.i(format!("and.b32 {word}, {word}, 0xffff0000"));
                self.i(format!("mov.b32 {}, {word}", pair[1]));
            }
        }
        f
    }

    /// Stores f32 `f` at `addr` as `dtype`, rounded to nearest even.
    pub(super) fn store(&mut self, dtype: DType, addr: &str, f: &str) {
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

    /// `f` rounded to nearest even in `dtype`, as an f32 register.
    pub(super) fn round(&mut self, dtype: DType, f: &str) -> String {
        let (h, y) = (self.h(), self.f());
        match dtype {
            DType::F32 => return f.into(),
            DType::F16 => {
                self.i(format!("cvt.rn.f16.f32 {h}, {f}"));
                self.i(format!("cvt.f32.f16 {y}, {h}"));
            }
            DType::BF16 => {
                let r = self.r();
                self.i(format!("cvt.rn.bf16.f32 {h}, {f}"));
                self.i(format!("cvt.u32.u16 {r}, {h}"));
                self.i(format!("shl.b32 {r}, {r}, 16"));
                self.i(format!("mov.b32 {y}, {r}"));
            }
        }
        y
    }

    /// `base + offset · size` for a 32-bit signed element offset.
    pub(super) fn address(&mut self, base: &str, offset: &str, size: usize) -> String {
        let (wide, addr) = (self.rd(), self.rd());
        self.i(format!("mul.wide.s32 {wide}, {offset}, {size}"));
        self.i(format!("add.s64 {addr}, {base}, {wide}"));
        addr
    }

    /// `eˣ` of f32 `x`: x = n·ln2 + r (Cody–Waite, two-part ln 2), eʳ by its degree-7
    /// Taylor polynomial (|r| ≤ ln2/2: truncation 5·10⁻⁹ relative), then · 2ⁿ in two steps
    /// so that subnormal results and overflow to infinity come out right. NaN propagates.
    pub(super) fn exp(&mut self, x: &str) -> String {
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
    pub(super) fn erf(&mut self, x: &str) -> String {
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
}

/// Rows, output columns and depth parts of [`affine_tensor`] for an `m × n` product on a GPU
/// with `processors` multiprocessors. A product of few tiles splits their depth, which keeps more
/// of the GPU busy for four times the activation loads.
#[must_use]
pub fn tensor_tile(m: usize, n: usize, processors: u32) -> Option<[usize; 3]> {
    let columns = [32, 16, 8].into_iter().find(|&c| n.is_multiple_of(c))?;
    let rows = if m <= 16 { 16 } else { 32 };
    let warps = m.div_ceil(rows) * (n / columns);
    let parts = if warps < 2 * processors as usize {
        4
    } else {
        1
    };
    Some([rows, columns, parts])
}

/// Blocks of four warps for an `m × n` product in tiles of `rows` by `columns` split in `parts`.
#[must_use]
pub const fn tensor_blocks(m: usize, n: usize, [rows, columns, parts]: [usize; 3]) -> usize {
    m.div_ceil(rows) * n.div_ceil(4 / parts * columns)
}

/// `y = x · wᵀ` for group-64 affine weights on the tensor cores, for many rows: `rows` (16 or 32)
/// by `tile` (8 to 32) outputs per warp. The four warps of a block work side by side, or on a
/// quarter of the depth each with `parts` of 4. `src` is aligned to 16 bytes, `codes` to eight,
/// and `cols` is a multiple of `tile`. Sums stay in f32.
///
/// With `u = 2^bits`, `u + code` has the bits of a constant with the code in its mantissa, so
/// the cores multiply the codes without rounding or decoding them. One more product with ones
/// gives the sum of the activations, and each group of 64 adds
/// `scale · Σx(u + code) + (bias − u · scale) · Σx`.
///
/// F16 holds `u + code` for both widths and bf16 for four bits. Bf16 activations with
/// eight-bit codes multiply as TF32, which holds both. F32 activations round to TF32's ten
/// mantissa bits; with `split`, a second product adds what that leaves.
///
/// Blocks take all rows of their columns before the next columns, so the weights of a wide
/// product are read from memory once.
///
/// Each half of a group loads while the half before it multiplies: a small product runs too few
/// warps to hide the memory latency otherwise.
pub fn affine_tensor(
    dtype: DType,
    bits: u32,
    [rows, tile, parts]: [usize; 3],
    split: bool,
) -> Kernel {
    assert!(parts == 1 || parts == 4);
    assert!(matches!(bits, 4 | 8));
    assert!(dtype == DType::F32 || !split, "half factors are exact");
    // Whether a register holds a pair of half factors, instead of one TF32 factor.
    let pairs = dtype == DType::F16 || (dtype == DType::BF16 && bits == 4);
    // The multiplied type's mantissa and exponent bias.
    let (mma, ones, mantissa, bias_of) = match (pairs, dtype) {
        (true, DType::F16) => (
            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32",
            "0x3C003C00",
            10,
            15,
        ),
        (true, _) => (
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32",
            "0x3F803F80",
            7,
            127,
        ),
        _ => (
            "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32",
            "0x3F800000",
            23,
            127,
        ),
    };
    let size = dtype.size();
    let suffix = if split { "_split" } else { "" };
    let name = format!(
        "affine{bits}_tensor_{}_{rows}_{tile}_{parts}{suffix}",
        dtype.name()
    );
    let mut b = Builder::default();
    let (idx, lane, m, n, k, row, col, tiles) =
        (b.r(), b.r(), b.r(), b.r(), b.r(), b.r(), b.r(), b.r());
    let (stop, more, group_top, done) = (b.p(), b.p(), b.label(), b.label());
    b.i(format!("mov.u32 {idx}, %ctaid.x"));
    b.i(format!("mov.u32 {lane}, %tid.x"));
    b.i(format!("ld.param.u32 {m}, [rows]"));
    b.i(format!("ld.param.u32 {n}, [cols]"));
    b.i(format!("ld.param.u32 {k}, [depth]"));
    b.i(format!("add.u32 {tiles}, {m}, {}", rows - 1));
    b.i(format!("div.u32 {tiles}, {tiles}, {rows}"));
    b.i(format!("div.u32 {col}, {idx}, {tiles}"));
    b.i(format!("rem.u32 {row}, {idx}, {tiles}"));
    b.i(format!("shr.u32 {idx}, {lane}, 5"));
    b.i(format!("and.b32 {lane}, {lane}, 31"));
    if parts == 1 {
        b.i(format!("mad.lo.u32 {col}, {col}, 4, {idx}"));
    }
    b.i(format!("mul.lo.u32 {row}, {row}, {rows}"));
    b.i(format!("mul.lo.u32 {col}, {col}, {tile}"));
    b.i(format!("setp.ge.u32 {stop}, {col}, {n}"));
    b.i(format!("@{stop} bra {done}"));
    let [dst, x, w, s, bias] = ["dst", "src", "codes", "scales", "biases"].map(|p| {
        let reg = b.rd();
        b.i(format!("ld.param.u64 {reg}, [{p}]"));
        reg
    });
    // Fragment positions: `line` picks the row and column, `step` the depth. A lane takes
    // eight consecutive depths of every 32. Their order within the products is free, as long
    // as both factors share it.
    let (line, step, last, t) = (b.r(), b.r(), b.r(), b.r());
    b.i(format!("shr.u32 {line}, {lane}, 2"));
    b.i(format!("and.b32 {step}, {lane}, 3"));
    b.i(format!("sub.u32 {last}, {m}, 1"));
    // Rows line and line + 8 of each 16-row tile. Rows past the end repeat the last one.
    let inputs: Vec<String> = (0..rows / 8)
        .map(|r| {
            b.i(format!("add.u32 {t}, {row}, {line}"));
            b.i(format!("add.u32 {t}, {t}, {}", 8 * r));
            b.i(format!("min.u32 {t}, {t}, {last}"));
            b.i(format!("mul.lo.u32 {t}, {t}, {k}"));
            b.i(format!("mad.lo.u32 {t}, {step}, 8, {t}"));
            b.address(&x, &t, size)
        })
        .collect();
    let (groups, words) = (b.r(), b.r());
    b.i(format!("shr.u32 {groups}, {k}, 6"));
    // The groups of this warp: all, or its quarter.
    let (count, first) = (b.r(), b.r());
    b.i(format!("mov.u32 {count}, {groups}"));
    b.i(format!("mov.u32 {first}, 0"));
    if parts > 1 {
        b.i(format!("add.u32 {t}, {groups}, {}", parts - 1));
        b.i(format!("div.u32 {t}, {t}, {parts}"));
        b.i(format!("mul.lo.u32 {first}, {t}, {idx}"));
        b.i(format!("sub.s32 {count}, {groups}, {first}"));
        b.i(format!("min.s32 {count}, {count}, {t}"));
        for row in &inputs {
            let skip = b.rd();
            b.i(format!("mul.wide.u32 {skip}, {first}, {}", 64 * size));
            b.i(format!("add.s64 {row}, {row}, {skip}"));
        }
    }
    // Words of a column, and of the eight codes that a lane takes at a time.
    let run = bits as usize / 4;
    b.i(format!("shr.u32 {words}, {k}, {}", 4 - run));
    // Each eight-column tile: the codes of column `line`, and the scales and biases of the
    // two columns whose sums the lane holds.
    let columns: Vec<(String, [[String; 2]; 2])> = (0..tile / 8)
        .map(|c| {
            b.i(format!("add.u32 {t}, {col}, {line}"));
            b.i(format!("add.u32 {t}, {t}, {}", 8 * c));
            b.i(format!("mul.lo.u32 {t}, {t}, {words}"));
            b.i(format!("mad.lo.u32 {t}, {step}, {run}, {t}"));
            b.i(format!("mad.lo.u32 {t}, {first}, {}, {t}", 8 * run));
            let codes = b.address(&w, &t, 4);
            let factors = [0, 1].map(|odd| {
                b.i(format!("mad.lo.u32 {t}, {step}, 2, {col}"));
                b.i(format!("add.u32 {t}, {t}, {}", 8 * c + odd));
                b.i(format!("mad.lo.u32 {t}, {t}, {groups}, {first}"));
                [b.address(&s, &t, size), b.address(&bias, &t, size)]
            });
            (codes, factors)
        })
        .collect();
    let zero = |b: &mut Builder, regs: &[String; 4]| {
        for f in regs {
            b.i(format!("mov.f32 {f}, 0f00000000"));
        }
    };
    let quads = |b: &mut Builder, n: usize| -> Vec<[String; 4]> {
        (0..n).map(|_| std::array::from_fn(|_| b.f())).collect()
    };
    let bands = rows / 16;
    let sums = quads(&mut b, bands * columns.len());
    let products = quads(&mut b, bands * columns.len());
    let totals = quads(&mut b, bands);
    for c in &sums {
        zero(&mut b, c);
    }
    let one = b.r();
    b.i(format!("mov.b32 {one}, {ones}"));
    // Registers of eight values per row as stored, and as factors.
    let (regs, terms) = (8 * size / 4, if pairs { 4 } else { 8 });
    type Words = Vec<Vec<String>>;
    let halves: [(Words, Words); 2] = std::array::from_fn(|_| {
        let mut words = |n: usize| (0..n).map(|_| b.r()).collect::<Vec<_>>();
        let rows = inputs.iter().map(|_| words(regs)).collect();
        (rows, columns.iter().map(|_| words(run)).collect())
    });
    let fetch = |b: &mut Builder, half: usize, when: &str| {
        let (left, codes) = &halves[half];
        for (row, values) in inputs.iter().zip(left) {
            for (i, v) in values.chunks(4).enumerate() {
                b.i(format!(
                    "{when}ld.global.v4.b32 {{{}}}, [{row}+{}]",
                    v.join(", "),
                    32 * size * half + 16 * i
                ));
            }
        }
        for ((at, _), words) in columns.iter().zip(codes) {
            let at = format!("[{at}+{}]", 16 * run * half);
            b.i(match &words[..] {
                [word] => format!("{when}ld.global.b32 {word}, {at}"),
                _ => format!("{when}ld.global.v2.b32 {{{}}}, {at}", words.join(", ")),
            });
        }
    };
    let (group, summed) = (b.r(), b.label());
    b.i(format!("mov.u32 {group}, 0"));
    if parts > 1 {
        b.i(format!("setp.le.s32 {stop}, {count}, 0"));
        b.i(format!("@{stop} bra {summed}"));
    }
    // A code goes into the mantissa of `u`. For pairs, codes `gap` apart lie 16 bits apart like
    // the halves of a register, so one shift places both.
    let gap = 16 / bits as usize;
    let first_of = |i: usize| {
        if pairs {
            i / gap * 2 * gap + i % gap
        } else {
            i
        }
    };
    let to = mantissa - bits;
    let (mask, base) = (b.r(), b.r());
    let both = |v: u32| if pairs { v << 16 | v } else { v };
    b.i(format!("mov.b32 {mask}, {}", both(((1 << bits) - 1) << to)));
    b.i(format!(
        "mov.b32 {base}, {}",
        both((bias_of + bits) << mantissa)
    ));
    // Expanding codes right before their products keeps few registers live.
    let expand = |b: &mut Builder, words: &[String], i: usize| {
        let (r, at) = (b.r(), bits * first_of(i) as u32);
        let (word, at) = (&words[at as usize / 32], at % 32);
        if at > to {
            b.i(format!("shr.u32 {r}, {word}, {}", at - to));
        } else {
            b.i(format!("shl.b32 {r}, {word}, {}", to - at));
        }
        b.i(format!("lop3.b32 {r}, {r}, {mask}, {base}, 0xEA"));
        r
    };
    fetch(&mut b, 0, "");
    b.at(&group_top);
    b.i(format!("add.u32 {group}, {group}, 1"));
    b.i(format!("setp.lt.u32 {more}, {group}, {count}"));
    let factors: Vec<[[String; 2]; 2]> = columns
        .iter()
        .map(|(_, at)| {
            at.each_ref()
                .map(|pair| pair.each_ref().map(|p| b.load(dtype, p)))
        })
        .collect();
    fetch(&mut b, 1, "");
    for c in products.iter().chain(&totals) {
        zero(&mut b, c);
    }
    for (at, (loaded, codes)) in halves.iter().enumerate() {
        // The activations in the order of the codes. A product wants two rows in neighboring
        // registers and a load brings one, so the copy also saves moves before each product.
        let mut rests: Vec<Vec<String>> = Vec::new();
        let mut arrange = |values: &Vec<String>| -> Vec<String> {
            let mut rest = Vec::new();
            let high = (0..terms)
                .map(|i| {
                    let v = b.r();
                    if split {
                        let (high, r) = b.split_tf32(&values[i]);
                        b.i(format!("mov.b32 {v}, {high}"));
                        rest.push(r);
                    } else if pairs {
                        let at = first_of(i);
                        let (low, high) = (&values[at / 2], &values[(at + gap) / 2]);
                        let halves = ["0x5410", "0x7632"][at % 2];
                        b.i(format!("prmt.b32 {v}, {low}, {high}, {halves}"));
                    } else if dtype == DType::BF16 {
                        // The upper half of a word is the TF32 value.
                        let word = &values[i / 2];
                        b.i(match i % 2 {
                            0 => format!("shl.b32 {v}, {word}, 16"),
                            _ => format!("and.b32 {v}, {word}, 0xFFFF0000"),
                        });
                    } else {
                        let f = b.f();
                        b.i(format!("mov.b32 {f}, {}", values[i]));
                        b.i(format!("cvt.rna.tf32.f32 {v}, {f}"));
                    }
                    v
                })
                .collect();
            rests.push(rest);
            high
        };
        let left: Vec<Vec<String>> = loaded.iter().map(&mut arrange).collect();
        let operands = if split { vec![left, rests] } else { vec![left] };
        for i in (0..terms).step_by(2) {
            let product = |b: &mut Builder, rows: &[Vec<String>], w: [&str; 2], c: &[String; 4]| {
                let a = [&rows[0][i], &rows[1][i], &rows[0][i + 1], &rows[1][i + 1]];
                let (a, w, c) = (a.map(String::as_str).join(", "), w.join(", "), c.join(", "));
                b.i(format!("{mma} {{{c}}}, {{{a}}}, {{{w}}}, {{{c}}}"));
            };
            for (column, words) in codes.iter().enumerate() {
                let w = [0, 1].map(|odd| expand(&mut b, words, i + odd));
                let sums = products.iter().skip(column).step_by(columns.len());
                for (band, sum) in sums.enumerate() {
                    for left in &operands {
                        product(&mut b, &left[2 * band..][..2], [&w[0], &w[1]], sum);
                    }
                }
            }
            for (band, total) in totals.iter().enumerate() {
                for left in &operands {
                    product(&mut b, &left[2 * band..][..2], [&one, &one], total);
                }
            }
        }
        if at == 0 {
            for p in &inputs {
                b.i(format!("add.s64 {p}, {p}, {}", 64 * size));
            }
            for (codes, _) in &columns {
                b.i(format!("add.s64 {codes}, {codes}, {}", 32 * run));
            }
            fetch(&mut b, 0, &format!("@{more} "));
        }
    }
    let minus_u = -((1 << bits) as f32);
    // c(0), c(1): row line; c(2), c(3): row line + 8; columns 2·step and 2·step + 1.
    for (i, (pairs, (_, at))) in factors.iter().zip(&columns).enumerate() {
        for (odd, ([scale, offset], pointers)) in pairs.iter().zip(at).enumerate() {
            b.i(format!(
                "fma.rn.f32 {offset}, {scale}, 0f{:08X}, {offset}",
                minus_u.to_bits()
            ));
            for (band, total) in totals.iter().enumerate() {
                let at = band * columns.len() + i;
                for c in [odd, odd + 2] {
                    let (sum, part, total) = (&sums[at][c], &products[at][c], &total[c]);
                    b.i(format!("fma.rn.f32 {sum}, {part}, {scale}, {sum}"));
                    b.i(format!("fma.rn.f32 {sum}, {total}, {offset}, {sum}"));
                }
            }
            for p in pointers {
                b.i(format!("add.s64 {p}, {p}, {size}"));
            }
        }
    }
    b.i(format!("@{more} bra {group_top}"));
    b.at(&summed);
    // Eight consecutive rows of the tile hold `width` sums of a lane.
    let width = 2 * columns.len();
    let lowers: Vec<Vec<&String>> = (0..2 * bands)
        .map(|lower| {
            let sums = sums.chunks(columns.len()).nth(lower / 2).expect("band");
            sums.iter()
                .flat_map(|c| &c[2 * (lower % 2)..][..2])
                .collect()
        })
        .collect();
    // The warps of a block hold parts of the same sums. Each adds up eight rows of the tile.
    let (slot, stride) = (b.r(), 4 * width * lowers.len());
    if parts > 1 {
        b.i(format!("mad.lo.u32 {slot}, {idx}, 32, {lane}"));
        b.i(format!("mul.lo.u32 {slot}, {slot}, {}", stride));
        b.i(format!("mov.u32 {t}, partial"));
        b.i(format!("add.u32 {slot}, {slot}, {t}"));
        for (i, c) in lowers.iter().flatten().enumerate() {
            b.i(format!("st.shared.f32 [{slot}+{}], {c}", 4 * i));
        }
        b.i("bar.sync 0");
        b.i(format!("mul.lo.u32 {slot}, {lane}, {}", stride));
        b.i(format!("add.u32 {slot}, {slot}, {t}"));
    }
    for (lower, values) in lowers.iter().enumerate() {
        let skip = b.label();
        if parts > 1 {
            b.i(format!("setp.ne.u32 {stop}, {idx}, {lower}"));
            b.i(format!("@{stop} bra {skip}"));
        }
        b.i(format!("add.u32 {t}, {row}, {line}"));
        b.i(format!("add.u32 {t}, {t}, {}", 8 * lower));
        b.i(format!("setp.ge.u32 {stop}, {t}, {m}"));
        b.i(format!("@{stop} bra {skip}"));
        b.i(format!("mad.lo.u32 {t}, {t}, {n}, {col}"));
        b.i(format!("mad.lo.u32 {t}, {step}, 2, {t}"));
        let out = b.address(&dst, &t, size);
        for (i, sum) in values.iter().enumerate() {
            if parts > 1 {
                for part in 0..parts {
                    let from = part * 32 * stride + 4 * (lower * width + i);
                    if part == 0 {
                        b.i(format!("ld.shared.f32 {sum}, [{slot}+{from}]"));
                    } else {
                        let f = b.f();
                        b.i(format!("ld.shared.f32 {f}, [{slot}+{from}]"));
                        b.i(format!("add.f32 {sum}, {sum}, {f}"));
                    }
                }
            }
            let at = format!("{out}+{}", (8 * (i / 2) + i % 2) * size);
            b.store(dtype, &at, sum);
        }
        b.at(&skip);
    }
    b.at(&done);
    b.i("ret");
    let params = [
        ".param .u64 dst",
        ".param .u64 src",
        ".param .u64 codes",
        ".param .u64 scales",
        ".param .u64 biases",
        ".param .u32 rows",
        ".param .u32 cols",
        ".param .u32 depth",
    ]
    .map(String::from);
    let shared = (parts > 1).then(|| {
        let bytes = 32 * parts * stride;
        format!(".shared .align 4 .b8 partial[{bytes}];")
    });
    Kernel {
        ptx: b.finish(&name, &params, shared.as_deref()),
        name,
    }
}

#[test]
fn tensor_projection_abi() {
    for [rows, tile] in [[32, 32], [16, 32], [32, 16], [32, 8]] {
        let types = [
            (DType::F32, 4, 8),
            (DType::F32, 8, 8),
            (DType::BF16, 4, 4),
            (DType::BF16, 8, 8),
            (DType::F16, 4, 4),
            (DType::F16, 8, 4),
        ];
        for (parts, (dtype, bits, steps)) in [1, 4].into_iter().flat_map(|p| types.map(|d| (p, d)))
        {
            let code = affine_tensor(dtype, bits, [rows, tile, parts], false).ptx;
            // Both halves of a group: one product per eight columns and one with ones.
            assert_eq!(
                code.matches("mma.sync").count(),
                steps * rows / 16 * (tile / 8 + 1)
            );
            let sums = rows * tile / 32;
            assert_eq!(code.matches("st.global").count(), sums);
            let shared = if parts == 1 { 0 } else { sums };
            assert_eq!(code.matches("st.shared").count(), shared);
            assert_eq!(code.matches("ld.shared").count(), parts * shared);
        }
    }
    // A head over the vocabulary, a hidden layer, a short prompt and odd widths.
    assert_eq!(tensor_tile(512, 151_936, 84), Some([32, 32, 1]));
    assert_eq!(tensor_tile(512, 1024, 84), Some([32, 32, 1]));
    assert_eq!(tensor_tile(16, 1024, 84), Some([16, 32, 4]));
    assert_eq!(tensor_tile(512, 1000, 84), Some([32, 8, 1]));
    assert_eq!(tensor_tile(512, 1001, 84), None);
    assert_eq!(tensor_blocks(512, 1024, [32, 32, 4]), 512);
    assert_eq!(tensor_blocks(500, 1000, [32, 8, 1]), 512);
}

/// The widest row [`warp_norm`] and [`norm_rope`] take.
pub const WARP_NORM: usize = 256;

/// A warp per row of `items · 32` elements: lane `i` holds elements `i`, `i + 32`, …, which its
/// neighbors complete to whole cache lines. Four warps form a block.
struct WarpRow {
    row: String,
    lane: String,
    end: String,
}

impl WarpRow {
    /// Leaves the blocks past `rows`.
    fn new(b: &mut Builder) -> Self {
        let (row, lane, rows, t) = (b.r(), b.r(), b.r(), b.r());
        let (stop, end) = (b.p(), b.label());
        b.i(format!("mov.u32 {row}, %ctaid.x"));
        b.i(format!("mov.u32 {lane}, %tid.x"));
        b.i(format!("shr.u32 {t}, {lane}, 5"));
        b.i(format!("mad.lo.u32 {row}, {row}, 4, {t}"));
        b.i(format!("and.b32 {lane}, {lane}, 31"));
        b.i(format!("ld.param.u32 {rows}, [rows]"));
        b.i(format!("setp.ge.u32 {stop}, {row}, {rows}"));
        b.i(format!("@{stop} bra {end}"));
        Self { row, lane, end }
    }

    /// The RMS normalization of `values` with one weight each, rounded to `dtype`. `width` is
    /// the row's length in f32.
    fn normalize(
        b: &mut Builder,
        dtype: DType,
        values: &[String],
        weights: &[String],
        width: &str,
    ) {
        let (sum, other, eps) = (b.f(), b.f(), b.f());
        b.i(format!("mov.f32 {sum}, 0f00000000"));
        for v in values {
            b.i(format!("fma.rn.f32 {sum}, {v}, {v}, {sum}"));
        }
        for d in [16, 8, 4, 2, 1] {
            b.i(format!(
                "shfl.sync.bfly.b32 {other}, {sum}, {d}, 31, 0xffffffff"
            ));
            b.i(format!("add.f32 {sum}, {sum}, {other}"));
        }
        b.i(format!("ld.param.f32 {eps}, [epsilon]"));
        b.i(format!("div.rn.f32 {sum}, {sum}, {width}"));
        b.i(format!("add.rn.f32 {sum}, {sum}, {eps}"));
        b.i(format!("sqrt.rn.f32 {sum}, {sum}"));
        b.i(format!("div.rn.f32 {sum}, 0f3F800000, {sum}"));
        for (v, w) in values.iter().zip(weights) {
            b.i(format!("mul.rn.f32 {v}, {v}, {sum}"));
            b.i(format!("mul.rn.f32 {v}, {v}, {w}"));
            let r = b.round(dtype, v);
            b.i(format!("mov.f32 {v}, {r}"));
        }
    }
}

/// [`rms_norm`] with its arguments for rows of up to `32 · items` elements, at most
/// [`WARP_NORM`]: `rows.div_ceil(4)` blocks of 128 threads.
pub fn warp_norm(dtype: DType, items: usize) -> Kernel {
    let name = format!("nuvec_warp_norm_{}_{items}", dtype.name());
    let size = dtype.size();
    let mut b = Builder::default();
    let WarpRow { row, lane, end } = WarpRow::new(&mut b);
    let (len, step, t, width) = (b.r(), b.r(), b.r(), b.f());
    b.i(format!("ld.param.u32 {len}, [len]"));
    b.i(format!("ld.param.u32 {step}, [wstep]"));
    b.i(format!("cvt.rn.f32.u32 {width}, {len}"));
    let [out, input, weights] = ["out", "in0", "weights"].map(|p| {
        let r = b.rd();
        b.i(format!("ld.param.u64 {r}, [{p}]"));
        r
    });
    let start = b.rd();
    b.i(format!("mul.wide.u32 {start}, {row}, {len}"));
    b.i(format!("mul.lo.u64 {start}, {start}, {size}"));
    b.i(format!("add.s64 {out}, {out}, {start}"));
    b.i(format!("add.s64 {input}, {input}, {start}"));
    // Lanes past the end of a row hold zeros and store nothing.
    let columns: Vec<(String, String)> = (0..items)
        .map(|i| {
            let (j, inside) = (b.r(), b.p());
            b.i(format!("add.u32 {j}, {lane}, {}", 32 * i));
            b.i(format!("setp.lt.u32 {inside}, {j}, {len}"));
            (j, inside)
        })
        .collect();
    let load = |b: &mut Builder, base: &str, scaled: bool| -> Vec<String> {
        columns
            .iter()
            .map(|(j, inside)| {
                let (f, skip) = (b.f(), b.label());
                b.i(format!("mov.f32 {f}, 0f00000000"));
                b.i(format!("@!{inside} bra {skip}"));
                let mut at = j;
                if scaled {
                    b.i(format!("mul.lo.u32 {t}, {j}, {step}"));
                    at = &t;
                }
                let from = b.address(base, at, size);
                let v = b.load(dtype, &from);
                b.i(format!("mov.f32 {f}, {v}"));
                b.at(&skip);
                f
            })
            .collect()
    };
    let values = load(&mut b, &input, false);
    let weights = load(&mut b, &weights, true);
    WarpRow::normalize(&mut b, dtype, &values, &weights, &width);
    for ((j, inside), v) in columns.iter().zip(&values) {
        let skip = b.label();
        b.i(format!("@!{inside} bra {skip}"));
        let to = b.address(&out, j, size);
        b.store(dtype, &to, v);
        b.at(&skip);
    }
    b.at(&end);
    b.i("ret");
    let params = [
        ".param .u64 out",
        ".param .u64 in0",
        ".param .u32 len",
        ".param .u32 rows",
        ".param .u64 weights",
        ".param .u32 wstep",
        ".param .f32 epsilon",
    ]
    .map(String::from);
    Kernel {
        ptx: b.finish(&name, &params, None),
        name,
    }
}

/// Heads of `width` features (a multiple of 64 up to [`WARP_NORM`]) normalized, if `norm`, and
/// rotated, with the bits of [`warp_norm`] followed by `rotate_pairs`: `rows.div_ceil(4)` blocks
/// of 128 threads. Rows are read through strides and written `width` apart, heads
/// `out_head` elements apart.
pub fn norm_rope(dtype: DType, width: usize, norm: bool) -> Kernel {
    assert!(width.is_multiple_of(64) && width <= WARP_NORM);
    let tag = if norm { "norm_" } else { "" };
    let name = format!("nuvec_{tag}rope_{}_{width}", dtype.name());
    let size = dtype.size();
    let mut b = Builder::default();
    let WarpRow { row, lane, end } = WarpRow::new(&mut b);
    let [length, heads, row_step, head_step, batch_step, out_head] = [
        "length",
        "heads",
        "row_step",
        "head_step",
        "batch_step",
        "out_head",
    ]
    .map(|p| {
        let r = b.r();
        b.i(format!("ld.param.u32 {r}, [{p}]"));
        r
    });
    let [dst, src, weights] = ["dst", "src", "weights"].map(|p| {
        let r = b.rd();
        b.i(format!("ld.param.u64 {r}, [{p}]"));
        r
    });
    let (head, token, batch, from, to) = (b.r(), b.r(), b.r(), b.r(), b.r());
    b.i(format!("div.u32 {head}, {row}, {length}"));
    b.i(format!("rem.u32 {token}, {row}, {length}"));
    b.i(format!("mul.lo.u32 {to}, {head}, {out_head}"));
    b.i(format!("mad.lo.u32 {to}, {token}, {width}, {to}"));
    b.i(format!("add.u32 {to}, {to}, {lane}"));
    b.i(format!("div.u32 {batch}, {head}, {heads}"));
    b.i(format!("rem.u32 {head}, {head}, {heads}"));
    b.i(format!("mad.lo.u32 {from}, {token}, {row_step}, {lane}"));
    b.i(format!("mad.lo.u32 {from}, {head}, {head_step}, {from}"));
    b.i(format!("mad.lo.u32 {from}, {batch}, {batch_step}, {from}"));
    // Rows for the token slots of a paged cache. A slot outside it is skipped.
    let (slots, paged, contiguous, skip) = (b.rd(), b.p(), b.label(), b.p());
    b.i(format!("ld.param.u64 {slots}, [slots]"));
    b.i(format!("setp.ne.u64 {paged}, {slots}, 0"));
    b.i(format!("@!{paged} bra.uni {contiguous}"));
    let [shift, capacity] = ["shift", "capacity"].map(|p| {
        let r = b.r();
        b.i(format!("ld.param.u32 {r}, [{p}]"));
        r
    });
    let (index, slot) = (b.r(), b.r());
    b.i(format!("mad.lo.u32 {index}, {batch}, {length}, {token}"));
    let at = b.address(&slots, &index, 4);
    b.i(format!("ld.global.u32 {slot}, [{at}]"));
    b.i(format!("setp.ge.u32 {skip}, {slot}, {capacity}"));
    b.i(format!("@{skip} bra {end}"));
    let target = super::attention::page_row(&mut b, &slot, &head, &heads, &shift);
    b.i(format!("mad.lo.u32 {to}, {target}, {width}, {lane}"));
    b.at(&contiguous);
    let source = b.address(&src, &from, size);
    let target = b.address(&dst, &to, size);
    let items = width / 32;
    let values: Vec<String> = (0..items)
        .map(|i| b.load(dtype, &format!("{source}+{}", 32 * i * size)))
        .collect();
    if norm {
        let at = b.address(&weights, &lane, size);
        let weights: Vec<String> = (0..items)
            .map(|i| b.load(dtype, &format!("{at}+{}", 32 * i * size)))
            .collect();
        let length = b.f();
        b.i(format!(
            "mov.f32 {length}, 0f{:08X}",
            (width as f32).to_bits()
        ));
        WarpRow::normalize(&mut b, dtype, &values, &weights, &length);
    }
    let (first, angle, f, scale, exponent) = (b.r(), b.f(), b.f(), b.f(), b.f());
    b.i(format!("ld.param.s32 {first}, [position]"));
    // Each sequence's own position.
    let (positions, own) = (b.rd(), b.p());
    b.i(format!("ld.param.u64 {positions}, [positions]"));
    b.i(format!("setp.ne.u64 {own}, {positions}, 0"));
    let positions = b.address(&positions, &batch, 4);
    b.i(format!("@{own} ld.global.s32 {first}, [{positions}]"));
    b.i(format!("cvt.rn.f32.s32 {angle}, {first}"));
    b.i(format!("cvt.rn.f32.u32 {f}, {token}"));
    b.i(format!("add.rn.f32 {angle}, {angle}, {f}"));
    b.i(format!("ld.param.f32 {scale}, [factor]"));
    b.i(format!("mul.rn.f32 {angle}, {angle}, {scale}"));
    b.i(format!("ld.param.f32 {exponent}, [exponent]"));
    // Custom wavelengths replace the powers of the base.
    let (freqs, custom) = (b.rd(), b.p());
    b.i(format!("ld.param.u64 {freqs}, [freqs]"));
    b.i(format!("setp.ne.u64 {custom}, {freqs}, 0"));
    let freqs = b.address(&freqs, &lane, 4);
    for i in 0..items / 2 {
        let (column, turn, s, c) = (b.r(), b.f(), b.f(), b.f());
        b.i(format!("add.u32 {column}, {lane}, {}", 32 * i));
        b.i(format!("cvt.rn.f32.u32 {turn}, {column}"));
        b.i(format!("mul.rn.f32 {turn}, {turn}, {exponent}"));
        b.i(format!("ex2.approx.f32 {turn}, {turn}"));
        b.i(format!(
            "@{custom} ld.global.f32 {turn}, [{freqs}+{}]",
            128 * i
        ));
        b.i(format!("@{custom} rcp.rn.f32 {turn}, {turn}"));
        b.i(format!("mul.rn.f32 {turn}, {angle}, {turn}"));
        b.i(format!("sin.approx.f32 {s}, {turn}"));
        b.i(format!("cos.approx.f32 {c}, {turn}"));
        let (x, y, u, v) = (&values[i], &values[i + items / 2], b.f(), b.f());
        b.i(format!("mul.rn.f32 {u}, {y}, {s}"));
        b.i(format!("neg.f32 {u}, {u}"));
        b.i(format!("fma.rn.f32 {u}, {x}, {c}, {u}"));
        b.i(format!("mul.rn.f32 {v}, {y}, {c}"));
        b.i(format!("fma.rn.f32 {v}, {x}, {s}, {v}"));
        for (part, f) in [(i, &u), (i + items / 2, &v)] {
            b.store(dtype, &format!("{target}+{}", 32 * part * size), f);
        }
    }
    b.at(&end);
    b.i("ret");
    let params = [
        ".param .u64 dst",
        ".param .u64 src",
        ".param .u64 weights",
        ".param .u32 rows",
        ".param .u32 length",
        ".param .u32 heads",
        ".param .u32 row_step",
        ".param .u32 head_step",
        ".param .u32 batch_step",
        ".param .u32 out_head",
        ".param .s32 position",
        ".param .f32 exponent",
        ".param .f32 factor",
        ".param .f32 epsilon",
        ".param .u64 freqs",
        ".param .u64 positions",
        ".param .u64 slots",
        ".param .u32 shift",
        ".param .u32 capacity",
    ]
    .map(String::from);
    Kernel {
        ptx: b.finish(&name, &params, None),
        name,
    }
}

#[test]
fn head_norms_and_rotations_abi() {
    for dtype in [DType::F32, DType::BF16] {
        assert_eq!(warp_norm(dtype, 4).ptx.matches("st.global").count(), 4);
        for (width, norm) in [(64, true), (128, true), (128, false), (256, true)] {
            let code = norm_rope(dtype, width, norm).ptx;
            assert_eq!(code.matches("sin.approx").count(), width / 64);
            assert_eq!(code.matches("st.global").count(), width / 32);
            // With the wavelengths of half the features, a position and a slot.
            let loads = width / 32 * (1 + usize::from(norm)) + width / 64 + 2;
            assert_eq!(code.matches("ld.global").count(), loads);
        }
    }
}

/// Threads per block of [`rms_norm`].
pub const ROW_THREADS: u32 = 256;
/// Elements that a thread of [`rms_norm`] has loading at a time.
const ROW_AHEAD: u32 = 8;

/// Stable softmax in registers, in f32. Each lane holds up to 32 adjacent warp tiles.
/// Inactive columns contribute negative infinity to max and zero to the sum.
pub fn softmax(dtype: DType, items: u32) -> Kernel {
    assert!(items.is_power_of_two() && items <= 32);
    let name = format!("nuvec_softmax_{}_{items}", dtype.name());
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
    let size = dtype.size();
    let input = b.address(&src, &index, size);
    let output = b.address(&dst, &index, size);
    let peak = b.f();
    b.i(format!("mov.f32 {peak}, 0fff800000"));
    let mut values = Vec::new();
    for j in 0..items {
        let (col, valid, v, skip) = (b.r(), b.p(), b.f(), b.label());
        b.i(format!("add.u32 {col}, {lane}, {}", j * 32));
        b.i(format!("setp.lt.u32 {valid}, {col}, {n}"));
        b.i(format!("mov.f32 {v}, 0fff800000"));
        b.i(format!("@!{valid} bra {skip}"));
        let x = b.load(dtype, &format!("{input}+{}", 32 * size as u32 * j));
        b.i(format!("mov.f32 {v}, {x}"));
        b.at(&skip);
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
        let skip = b.label();
        b.i(format!("@!{valid} bra {skip}"));
        b.store(dtype, &format!("{output}+{}", 32 * size * j), v);
        b.at(&skip);
    }
    b.i("ret");
    Kernel {
        ptx: b.finish(&name, &params, None),
        name,
    }
}

/// Dense rows of any length over their root mean square, times a weight: one block of
/// [`ROW_THREADS`] per row. Each thread sums a strided share in f32, warps reduce with shuffles
/// and the first warp reduces the warps' sums. Parameters: `(out, in0, len, rows, weights,
/// wstep, epsilon)`, where `wstep` is 0 for one weight. With `add` the rows are sums with those of
/// `residual`, also written to `sums`: two more parameters.
pub fn rms_norm(dtype: DType, add: bool) -> Kernel {
    let tag = if add { "add_" } else { "" };
    let name = format!("nuvec_{tag}rms_norm_{}", dtype.name());
    let params = [
        ".param .u64 out",
        ".param .u64 in0",
        ".param .u32 len",
        ".param .u32 rows",
        ".param .u64 weights",
        ".param .u32 wstep",
        ".param .f32 epsilon",
        ".param .u64 residual",
        ".param .u64 sums",
    ];
    let params = &params[..if add { 9 } else { 7 }];
    let params: Vec<String> = params.iter().map(|p| p.to_string()).collect();
    let shared = format!(
        ".shared .align 4 .f32 warp_sums[{}];\n.shared .align 4 .f32 inv_rms;",
        ROW_THREADS / 32
    );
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
    // The rows' element `j`, or its sum with the residual's, and where the sum goes.
    let added = add.then(|| {
        ["residual", "sums"].map(|p| {
            let at = b.rd();
            b.i(format!("ld.param.u64 {at}, [{p}]"));
            b.i(format!("add.s64 {at}, {at}, {start}"));
            at
        })
    });
    // The elements a thread takes next, which load together: waiting for each before asking for
    // the next would cost a trip to memory per element. Those past the end read the last one.
    let last = b.r();
    b.i(format!("sub.u32 {last}, {len}, 1"));
    let ahead = |b: &mut Builder, j: &str| -> Vec<[String; 2]> {
        let one = |i| {
            let (at, inside) = (b.r(), b.r());
            b.i(format!("add.u32 {at}, {j}, {}", i * ROW_THREADS));
            b.i(format!("min.u32 {inside}, {at}, {last}"));
            [at, inside]
        };
        (0..ROW_AHEAD).map(one).collect()
    };
    let fetch = |b: &mut Builder, j: &str| -> Vec<String> {
        let rows = [Some(&base), added.as_ref().map(|[residual, _]| residual)];
        let rows = rows.into_iter().flatten();
        rows.map(|row| {
            let at = b.address(row, j, dtype.size());
            b.fetch(dtype, &at)
        })
        .collect()
    };
    let element = |b: &mut Builder, fetched: &[String]| {
        let x = b.value(dtype, &fetched[0]);
        let Some(r) = fetched.get(1) else {
            return x;
        };
        let (r, sum) = (b.value(dtype, r), b.f());
        b.i(format!("add.rn.f32 {sum}, {x}, {r}"));
        b.round(dtype, &sum)
    };
    let (acc, j) = (b.f(), b.r());
    b.i(format!("mov.f32 {acc}, 0f00000000"));
    b.i(format!("mov.u32 {j}, {tid}"));
    let (top, end, stop) = (b.label(), b.label(), b.p());
    b.at(&top);
    b.i(format!("setp.ge.u32 {stop}, {j}, {len}"));
    b.i(format!("@{stop} bra {end}"));
    let items = ahead(&mut b, &j);
    let fetched: Vec<_> = items.iter().map(|[_, at]| fetch(&mut b, at)).collect();
    for (i, ([at, _], x)) in items.iter().zip(&fetched).enumerate() {
        if i > 0 {
            b.i(format!("setp.ge.u32 {stop}, {at}, {len}"));
            b.i(format!("@{stop} bra {end}"));
        }
        let v = element(&mut b, x);
        b.i(format!("fma.rn.f32 {acc}, {v}, {v}, {acc}"));
    }
    b.i(format!("add.u32 {j}, {j}, {}", ROW_AHEAD * ROW_THREADS));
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
    let (not_first, oaddr) = (b.p(), b.rd());
    b.i(format!("setp.ne.u32 {not_first}, {lane}, 0"));
    b.i(format!("@{not_first} bra {skip}"));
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
    let items = ahead(&mut b, &j);
    let fetched: Vec<_> = items
        .iter()
        .map(|[_, at]| {
            let x = fetch(&mut b, at);
            b.i(format!("mul.lo.u32 {index}, {at}, {step}"));
            let weight = b.address(&weights, &index, dtype.size());
            (x, b.fetch(dtype, &weight))
        })
        .collect();
    for (i, ([at, _], (x, w))) in items.iter().zip(&fetched).enumerate() {
        if i > 0 {
            b.i(format!("setp.ge.u32 {stop}, {at}, {len}"));
            b.i(format!("@{stop} bra {done}"));
        }
        let (x, w) = (element(&mut b, x), b.value(dtype, w));
        if let Some([_, sums]) = &added {
            let to = b.address(sums, at, dtype.size());
            b.store(dtype, &to, &x);
        }
        let y = b.f();
        b.i(format!("mul.rn.f32 {y}, {x}, {scale}"));
        b.i(format!("mul.rn.f32 {y}, {y}, {w}"));
        let to = b.address(&oaddr, at, dtype.size());
        b.store(dtype, &to, &y);
    }
    b.i(format!("add.u32 {j}, {j}, {}", ROW_AHEAD * ROW_THREADS));
    b.i(format!("bra {write}"));
    b.at(&done);
    b.i("ret");
    Kernel {
        ptx: b.finish(&name, &params, Some(&shared)),
        name,
    }
}

/// The rotary embedding.
/// The text names its storage type `T`: `load.T` widens to f32, `store.T` rounds and `size.T`
/// is the element's bytes.
pub fn decode(dtype: DType, entry: &str) -> Kernel {
    let source = include_str!("decode.ptx");
    let start = source.find(&format!(".visible .entry {entry}("));
    let body = &source[start.expect("an entry of decode.ptx")..];
    let body = &body[..body.find("\n}\n").expect("a closed entry") + 3];
    let mut ptx = String::from(".version 8.0\n.target sm_80\n.address_size 64\n\n");
    for line in body.lines() {
        let text = line.trim();
        let operands = |op: &str| {
            let (a, b) = text.strip_prefix(op)?.strip_suffix(';')?.split_once(", ")?;
            Some((a.to_string(), b.to_string()))
        };
        let line = if let Some((x, at)) = operands("load.T ") {
            match dtype {
                DType::F32 => format!("ld.global.f32 {x}, {at};"),
                DType::F16 => format!("ld.global.b16 half, {at};\ncvt.f32.f16 {x}, half;"),
                DType::BF16 => format!(
                    "ld.global.b16 half, {at};\ncvt.u32.u16 wide, half;\n\
                     shl.b32 wide, wide, 16;\nmov.b32 {x}, wide;"
                ),
            }
        } else if let Some((at, x)) = operands("store.T ") {
            match dtype {
                DType::F32 => format!("st.global.f32 {at}, {x};"),
                _ => format!(
                    "cvt.rn.{}.f32 half, {x};\nst.global.b16 {at}, half;",
                    dtype.name()
                ),
            }
        } else {
            line.replace("size.T", &dtype.size().to_string())
        };
        ptx.push_str(&line);
        ptx.push('\n');
        if text == "{" {
            ptx.push_str(".reg .b16 half;\n.reg .b32 wide;\n");
        }
    }
    Kernel {
        ptx,
        name: entry.into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_normalize_after_one_reduction() {
        let norm = rms_norm(DType::BF16, false);
        assert_eq!(norm.ptx.matches("bar.sync").count(), 2);
        assert!(norm.ptx.contains("shfl.sync.bfly.b32"));
        assert!(norm.ptx.contains("sqrt.rn.f32"));
    }
}
