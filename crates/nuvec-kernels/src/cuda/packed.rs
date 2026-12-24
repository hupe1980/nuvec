//! Products with packed weights whose rows do not depend on each other.

use super::arrays::Packing;
use super::ptx::{Builder, DType, Kernel};

/// How weights are packed: a scale, and for affine codes a bias, per `group` of consecutive
/// codes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Format {
    /// The codes.
    pub packing: Packing,
    /// Codes per scale: 32, 64 or 128.
    pub group: usize,
}

impl Format {
    /// Bits per code.
    #[must_use]
    pub const fn bits(self) -> u32 {
        match self.packing {
            Packing::Affine(bits) => bits,
            Packing::Mxfp4 => 4,
            Packing::Mxfp8 => 8,
        }
    }

    /// The codes a lane takes at a time: the fewest, from eight, that fill whole words.
    #[must_use]
    pub const fn step(self) -> usize {
        match self.bits() {
            4 | 8 => 8,
            2 | 6 => 16,
            _ => 32,
        }
    }
}

/// Which rows and weights a [`rows`] kernel reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Reads {
    /// Consecutive rows and one matrix.
    Whole,
    /// Every row picks its input and its matrix by index.
    Gathered,
}

/// Rows a warp of [`rows`] multiplies by each decoded weight, for `m` rows: at most as many as
/// have their values of a step in registers.
#[must_use]
pub fn shared_rows(m: usize, format: Format) -> usize {
    m.next_power_of_two().min(8).min(64 / format.step())
}

/// Steps of a lane whose operands are loading or in use at a time, for `count` rows per warp of
/// a product of depth `k`. A row alone waits for memory, and deep ones the longest. Rows that
/// share a warp keep it busy: loading ahead would only take instructions.
#[must_use]
pub fn stages(count: usize, k: usize, format: Format) -> usize {
    let most = match count {
        1 if k >= 3072 => 4,
        1 => 2,
        _ => 1,
    };
    (128 / format.step()).clamp(1, most)
}

/// The operands of one step of a lane.
struct Stage {
    words: Vec<String>,
    factors: Vec<String>,
    /// Of each row.
    values: Vec<Vec<String>>,
}

/// `y = x · wᵀ` for packed `w`. One warp takes one output column of up to `count` consecutive
/// rows and decodes every weight once for all of them, with the operands of `depth` steps loading
/// or in use ([`stages`]). Each row's sum keeps the order it has
/// alone, so its bits do not depend on `count`. With `aligned`, `src` is a multiple of 16 bytes
/// and `codes` of eight, and both load in vectors.
///
/// Parameters: `(dst, src, codes, scales, biases, rows, cols, depth)`, and for
/// [`Reads::Gathered`] `(lhs, rhs, inputs, matrices, repeat)`: the u32 indices of each row's
/// matrix and of the input that `repeat` rows in a row share, and how many of them there are. Rows of a warp that share a matrix share its
/// decoding, so sorted rows read each matrix once per `count` rows.
pub fn rows(
    dtype: DType,
    format: Format,
    [count, depth]: [usize; 2],
    aligned: bool,
    reads: Reads,
) -> Kernel {
    let (bits, step) = (format.bits(), format.step());
    assert!((1..=8).contains(&bits) && format.group.is_multiple_of(step));
    let gathered = reads == Reads::Gathered;
    // Words of one step, and steps of one group.
    let (run, per_group) = (step * bits as usize / 32, format.group / step);
    let name = format!(
        "packed_{:?}_{}_{}_{count}_{depth}{}{}",
        format.packing,
        format.group,
        dtype.name(),
        if aligned { "_aligned" } else { "" },
        if gathered { "_gathered" } else { "" }
    )
    .replace(['(', ')'], "_");
    let mut b = Builder::default();
    let (idx, lane, total, m, n, k, row, col) =
        (b.r(), b.r(), b.r(), b.r(), b.r(), b.r(), b.r(), b.r());
    let (stop, loop_top, summed, done) = (b.p(), b.label(), b.label(), b.label());
    // Form the warp index directly: the global thread index can exceed u32.
    b.i(format!("mov.u32 {idx}, %ctaid.x"));
    b.i(format!("mov.u32 {lane}, %tid.x"));
    b.i(format!("shr.u32 {row}, {lane}, 5"));
    b.i(format!("mad.lo.u32 {idx}, {idx}, 4, {row}"));
    b.i(format!("and.b32 {lane}, {lane}, 31"));
    b.i(format!("ld.param.u32 {m}, [rows]"));
    b.i(format!("ld.param.u32 {n}, [cols]"));
    b.i(format!("ld.param.u32 {k}, [depth]"));
    b.i(format!("add.u32 {total}, {m}, {}", count - 1));
    b.i(format!("div.u32 {total}, {total}, {count}"));
    b.i(format!("mul.lo.u32 {total}, {total}, {n}"));
    b.i(format!("setp.ge.u32 {stop}, {idx}, {total}"));
    b.i(format!("@{stop} bra {done}"));
    b.i(format!("div.u32 {row}, {idx}, {n}"));
    b.i(format!("rem.u32 {col}, {idx}, {n}"));
    b.i(format!("mul.lo.u32 {row}, {row}, {count}"));
    let affine = matches!(format.packing, Packing::Affine(_));
    let [dst, x, w, s, bias] = ["dst", "src", "codes", "scales", "biases"].map(|p| {
        let reg = b.rd();
        b.i(format!("ld.param.u64 {reg}, [{p}]"));
        reg
    });
    let (steps, j, xi, last) = (b.r(), b.r(), b.r(), b.r());
    b.i(format!("shr.u32 {steps}, {k}, {}", step.ilog2()));
    b.i(format!("sub.u32 {last}, {m}, 1"));
    // An index of the row in `xi`, within its bounds.
    let pick = |b: &mut Builder, list: &str, limit: &str, xi: &str| {
        let (base, r, most) = (b.rd(), b.r(), b.r());
        b.i(format!("ld.param.u64 {base}, [{list}]"));
        let p = b.address(&base, xi, 4);
        b.i(format!("ld.global.u32 {r}, [{p}]"));
        b.i(format!("ld.param.u32 {most}, [{limit}]"));
        b.i(format!("sub.u32 {most}, {most}, 1"));
        b.i(format!("min.u32 {r}, {r}, {most}"));
        r
    };
    // A tail group reads its last row again and drops the copies.
    let mut matrices = Vec::new();
    let inputs: Vec<(String, String)> = (0..count)
        .map(|r| {
            let sum = b.f();
            b.i(format!("mov.f32 {sum}, 0f00000000"));
            b.i(format!("add.u32 {xi}, {row}, {r}"));
            b.i(format!("min.u32 {xi}, {xi}, {last}"));
            let mut from = xi.clone();
            if gathered {
                matrices.push(pick(&mut b, "rhs", "matrices", &xi));
                let (repeat, at) = (b.r(), b.r());
                b.i(format!("ld.param.u32 {repeat}, [repeat]"));
                b.i(format!("div.u32 {at}, {xi}, {repeat}"));
                from = pick(&mut b, "lhs", "inputs", &at);
            }
            let at = b.r();
            b.i(format!("mul.lo.u32 {at}, {from}, {k}"));
            (b.address(&x, &at, dtype.size()), sum)
        })
        .collect();
    // Rows not summed yet, and those the current pass over a matrix sums.
    let shared = gathered && count > 1;
    let waiting: Vec<String> = matrices
        .iter()
        .take(if shared { count } else { 0 })
        .map(|_| {
            let p = b.p();
            b.i(format!("setp.eq.u32 {p}, 0, 0"));
            p
        })
        .collect();
    let taken: Vec<String> = waiting.iter().map(|_| b.p()).collect();
    let pass = b.label();
    b.at(&pass);
    let mut bases = [w, s, bias];
    if let Some(first) = matrices.first() {
        let matrix = b.r();
        b.i(format!("mov.u32 {matrix}, {first}"));
        for (other, p) in matrices.iter().zip(&waiting).rev() {
            b.i(format!("selp.b32 {matrix}, {other}, {matrix}, {p}"));
        }
        for ((other, waits), takes) in matrices.iter().zip(&waiting).zip(&taken) {
            b.i(format!(
                "setp.eq.and.u32 {takes}, {other}, {matrix}, {waits}"
            ));
        }
        // The steps before the matrix, then the bytes.
        let (size, skip) = (b.r(), b.rd());
        b.i(format!("mul.lo.u32 {size}, {n}, {steps}"));
        b.i(format!("mul.wide.u32 {skip}, {matrix}, {size}"));
        let scale = if affine { dtype.size() } else { 1 };
        bases = std::array::from_fn(|i| {
            let (offset, base) = (b.rd(), b.rd());
            match i {
                0 => b.i(format!("mul.lo.u64 {offset}, {skip}, {}", 4 * run)),
                _ => {
                    b.i(format!("shr.u64 {offset}, {skip}, {}", per_group.ilog2()));
                    b.i(format!("mul.lo.u64 {offset}, {offset}, {scale}"));
                }
            }
            b.i(format!("add.s64 {base}, {}, {offset}", bases[i]));
            base
        });
    }
    let [w, s, bias] = bases;
    // The operands of `depth` consecutive steps of a lane are in flight at a time: waiting for
    // each step's would leave the memory idle.
    let stages: Vec<Stage> = (0..depth)
        .map(|_| Stage {
            words: (0..run).map(|_| b.r()).collect(),
            factors: (0..if affine { 2 } else { 1 }).map(|_| b.f()).collect(),
            values: (0..count)
                .map(|_| (0..step).map(|_| b.f()).collect())
                .collect(),
        })
        .collect();
    let fetch = |b: &mut Builder, stage: &Stage, j: &str| {
        let (at, group) = (b.r(), b.r());
        b.i(format!("mad.lo.u32 {at}, {col}, {steps}, {j}"));
        let word = b.address(&w, &at, 4 * run);
        if aligned && run == 2 {
            let list = stage.words.join(", ");
            b.i(format!("ld.global.v2.u32 {{{list}}}, [{word}]"));
        } else {
            for (i, r) in stage.words.iter().enumerate() {
                b.i(format!("ld.global.u32 {r}, [{word}+{}]", 4 * i));
            }
        }
        b.i(format!("shr.u32 {group}, {at}, {}", per_group.ilog2()));
        let loaded = if affine {
            let sa = b.address(&s, &group, dtype.size());
            let ba = b.address(&bias, &group, dtype.size());
            vec![b.load(dtype, &sa), b.load(dtype, &ba)]
        } else {
            let (at, e) = (b.address(&s, &group, 1), b.r());
            b.i(format!("ld.global.u8 {e}, [{at}]"));
            vec![b.mx_power(&e)]
        };
        for (f, v) in stage.factors.iter().zip(loaded) {
            b.i(format!("mov.f32 {f}, {v}"));
        }
        b.i(format!("shl.b32 {at}, {j}, {}", step.ilog2()));
        for ((base, _), values) in inputs.iter().zip(&stage.values) {
            let from = b.address(base, &at, dtype.size());
            for (i, values) in values.chunks(8).enumerate() {
                let from = format!("{from}+{}", 8 * i * dtype.size());
                for (f, v) in values.iter().zip(b.load8(dtype, &from, aligned)) {
                    b.i(format!("mov.f32 {f}, {v}"));
                }
            }
        }
    };
    let consume = |b: &mut Builder, stage: &Stage| {
        let weights: Vec<String> = (0..step)
            .map(|i| {
                let code = b.r();
                let (word, shift) = (bits as usize * i / 32, bits as usize * i % 32);
                let words = &stage.words;
                if shift + bits as usize <= 32 {
                    b.i(format!("bfe.u32 {code}, {}, {shift}, {bits}", words[word]));
                } else {
                    let [low, high] = [&words[word], &words[word + 1]];
                    b.i(format!("shf.r.wrap.b32 {code}, {low}, {high}, {shift}"));
                    b.i(format!("and.b32 {code}, {code}, {}", (1 << bits) - 1));
                }
                let [scale, bias] = &stage.factors[..] else {
                    return b.mx_magnitude(&code, format.packing == Packing::Mxfp4);
                };
                // `2²³ + code` as bits, less 2²³: exact, and additions issue faster than
                // conversions.
                let weight = b.f();
                b.i(format!("or.b32 {code}, {code}, 0x4B000000"));
                b.i(format!("mov.b32 {weight}, {code}"));
                b.i(format!("sub.rn.f32 {weight}, {weight}, 0f4B000000"));
                b.i(format!("fma.rn.f32 {weight}, {weight}, {scale}, {bias}"));
                weight
            })
            .collect();
        for (r, ((_, sum), values)) in inputs.iter().zip(&stage.values).enumerate() {
            let when = taken.get(r).map(|p| format!("@{p} ")).unwrap_or_default();
            for (weights, values) in weights.chunks(8).zip(values.chunks(8)) {
                if affine {
                    for (weight, v) in weights.iter().zip(values) {
                        b.i(format!("{when}fma.rn.f32 {sum}, {weight}, {v}, {sum}"));
                    }
                    continue;
                }
                let part = b.f();
                b.i(format!("mul.rn.f32 {part}, {}, {}", weights[0], values[0]));
                for (weight, v) in weights.iter().zip(values).skip(1) {
                    b.i(format!("fma.rn.f32 {part}, {weight}, {v}, {part}"));
                }
                let scale = &stage.factors[0];
                b.i(format!("{when}fma.rn.f32 {sum}, {part}, {scale}, {sum}"));
            }
        }
    };
    b.i(format!("mov.u32 {j}, {lane}"));
    b.i(format!("setp.ge.u32 {stop}, {j}, {steps}"));
    b.i(format!("@{stop} bra {summed}"));
    // Steps past the end read the lane's first one again.
    let ahead = |b: &mut Builder, by: usize| {
        let (r, inside) = (b.r(), b.p());
        b.i(format!("add.u32 {r}, {j}, {by}"));
        b.i(format!("setp.lt.u32 {inside}, {r}, {steps}"));
        b.i(format!("selp.b32 {r}, {r}, {lane}, {inside}"));
        r
    };
    for (i, stage) in stages.iter().enumerate() {
        let from = ahead(&mut b, 32 * i);
        fetch(&mut b, stage, &from);
    }
    b.at(&loop_top);
    for (i, stage) in stages.iter().enumerate() {
        consume(&mut b, stage);
        let from = ahead(&mut b, 32 * depth);
        fetch(&mut b, stage, &from);
        b.i(format!("add.u32 {j}, {j}, 32"));
        b.i(format!("setp.lt.u32 {stop}, {j}, {steps}"));
        if i + 1 < depth {
            b.i(format!("@!{stop} bra {summed}"));
        } else {
            b.i(format!("@{stop} bra {loop_top}"));
        }
    }
    b.at(&summed);
    if let Some((first, rest)) = waiting.split_first() {
        for (waits, takes) in waiting.iter().zip(&taken) {
            b.i(format!("xor.pred {waits}, {waits}, {takes}"));
        }
        b.i(format!("mov.pred {stop}, {first}"));
        for p in rest {
            b.i(format!("or.pred {stop}, {stop}, {p}"));
        }
        b.i(format!("@{stop} bra {pass}"));
    }
    for (_, sum) in &inputs {
        for delta in [16, 8, 4, 2, 1] {
            let t = b.f();
            b.i(format!(
                "shfl.sync.bfly.b32 {t}, {sum}, {delta}, 31, 0xffffffff"
            ));
            b.i(format!("add.rn.f32 {sum}, {sum}, {t}"));
        }
    }
    b.i(format!("setp.ne.u32 {stop}, {lane}, 0"));
    b.i(format!("@{stop} bra {done}"));
    for (_, sum) in &inputs {
        b.i(format!("setp.ge.u32 {stop}, {row}, {m}"));
        b.i(format!("@{stop} bra {done}"));
        b.i(format!("mad.lo.u32 {xi}, {row}, {n}, {col}"));
        let output = b.address(&dst, &xi, dtype.size());
        b.store(dtype, &output, sum);
        b.i(format!("add.u32 {row}, {row}, 1"));
    }
    b.at(&done);
    b.i("ret");
    let mut params: Vec<String> = ["dst", "src", "codes", "scales", "biases"]
        .map(|p| format!(".param .u64 {p}"))
        .into();
    params.extend(["rows", "cols", "depth"].map(|p| format!(".param .u32 {p}")));
    if gathered {
        params.extend(["lhs", "rhs"].map(|p| format!(".param .u64 {p}")));
        params.extend(["inputs", "matrices", "repeat"].map(|p| format!(".param .u32 {p}")));
    }
    Kernel {
        ptx: b.finish(&name, &params, None),
        name,
    }
}

/// Every format of [`rows`].
#[cfg(test)]
pub(super) fn formats() -> Vec<Format> {
    let packings = [1, 2, 3, 4, 5, 6, 8].map(Packing::Affine);
    let affine = packings
        .into_iter()
        .flat_map(|packing| [32, 64, 128].map(|group| Format { packing, group }));
    let other = [Packing::Mxfp4, Packing::Mxfp8].map(|packing| Format { packing, group: 32 });
    affine.chain(other).collect()
}

#[test]
fn rows_share_their_weights() {
    let dir = std::env::var_os("NUVEC_PTX_DIR");
    for format in formats() {
        for dtype in [DType::F32, DType::BF16, DType::F16] {
            for (count, k) in [(1, 1024), (1, 4096), (2, 64), (4, 64), (8, 64)] {
                let count = shared_rows(count, format);
                let load = [count, stages(count, k, format)];
                for aligned in [false, true] {
                    for reads in [Reads::Whole, Reads::Gathered] {
                        let Kernel { name, ptx: code } = rows(dtype, format, load, aligned, reads);
                        if let Some(dir) = &dir {
                            let path = std::path::Path::new(dir).join(format!("{name}.ptx"));
                            std::fs::write(path, &code).unwrap();
                        }
                        // Weights decode once, whatever the number of rows.
                        let codes = ["bfe.u32", "shf.r.wrap"].map(|i| code.matches(i).count());
                        assert_eq!(codes[0] + codes[1], load[1] * format.step());
                        assert_eq!(code.matches("shfl.sync").count(), 5 * count);
                        assert_eq!(code.matches("st.global").count(), count);
                    }
                }
            }
        }
    }
    for (bits, most) in [(4, 8), (6, 4), (3, 2)] {
        let packing = Packing::Affine(bits);
        let shared = |m| shared_rows(m, Format { packing, group: 64 });
        assert_eq!(
            [1, 2, 3, 5, 128].map(shared),
            [1, 2, 4, 8, 8].map(|m: usize| m.min(most))
        );
    }
}
