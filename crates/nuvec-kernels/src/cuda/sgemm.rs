//! Row-major f32 products with full-precision factors.
use std::fmt::Write;
use std::sync::LazyLock;

use super::gemm::{Right, STACK, Tile};
use super::ptx::{Builder, Kernel};

/// Grid X counts groups of 32 columns, grid Y selects independent rows and grid Z the product
/// of a stack.
/// The measured limits also keep every flat matrix index below 2²².
pub fn vector_blocks(m: usize, n: usize, k: usize, cc: (u32, u32)) -> Option<(u32, u32)> {
    ((1..=4).contains(&m)
        && matches!(cc, (8, 6 | 9))
        && (128..=2048).contains(&n)
        && (256..=2048).contains(&k)
        && n.is_multiple_of(32)
        && k.is_multiple_of(32))
    .then_some(((n / 32) as u32, m as u32))
}

/// Small-batch product for the complete warps admitted by [`vector_blocks`].
pub static VECTOR: LazyLock<Kernel> = LazyLock::new(|| {
    let name = "nuvec_vector_sgemm";
    let mut ptx = format!(
        r#".version 8.0
.target sm_80
.address_size 64
.visible .entry {name}(
    .param .u64 out_ptr, .param .u64 a_ptr, .param .u64 b_ptr,
    .param .u32 cols, .param .u32 depth, .param .u32 rows,
    .param .u32 step_x, .param .u32 step_y
)
.reqntid 32, 1, 1
{{
    .reg .u32 col, k, n, idx, row, item, step;
    .reg .u64 x, y, z, offset;
    .reg .pred more;
    .reg .f32 a<32>, b<32>, c;
    ld.param.u32 n, [cols];
    ld.param.u32 k, [depth];
    ld.param.u64 x, [a_ptr];
    ld.param.u64 y, [b_ptr];
    ld.param.u64 z, [out_ptr];
    mov.u32 row, %ctaid.y;
    mov.u32 item, %ctaid.z;
    ld.param.u32 step, [step_x];
    mul.lo.u32 idx, item, step;
    mad.lo.u32 idx, row, k, idx;
    mul.wide.u32 offset, idx, 4;
    add.u64 x, x, offset;
    ld.param.u32 step, [step_y];
    mul.lo.u32 idx, item, step;
    mul.wide.u32 offset, idx, 4;
    add.u64 y, y, offset;
    ld.param.u32 step, [rows];
    mad.lo.u32 idx, item, step, row;
    mul.lo.u32 idx, idx, n;
    mul.wide.u32 offset, idx, 4;
    add.u64 z, z, offset;
    mov.u32 idx, %tid.x;
    mov.u32 col, %ctaid.x;
    mad.lo.u32 col, col, 32, idx;
    mul.wide.u32 offset, col, 4;
    add.u64 z, z, offset;
    mov.f32 c, 0f00000000;
DOT:
"#
    );
    // Issue independent loads first, then accumulate in depth order.
    for i in 0..32 {
        writeln!(
            ptx,
            "    mad.lo.u32 idx, n, {i}, col;
    mul.wide.u32 offset, idx, 4;
    add.u64 offset, y, offset;
    ld.global.f32 b{i}, [offset];"
        )
        .unwrap();
    }
    for i in (0..32).step_by(4) {
        writeln!(
            ptx,
            "    ld.global.v4.f32 {{a{i},a{},a{},a{}}}, [x+{}];",
            i + 1,
            i + 2,
            i + 3,
            i * 4
        )
        .unwrap();
    }
    for i in 0..32 {
        writeln!(ptx, "    fma.rn.f32 c, a{i}, b{i}, c;").unwrap();
    }
    ptx.push_str(
        "    add.u64 x, x, 128;
    mad.lo.u32 col, n, 32, col;
    sub.u32 k, k, 32;
    setp.ne.u32 more, k, 0;
    @more bra DOT;
    st.global.f32 [z], c;
    ret;
}
",
    );
    Kernel {
        name: name.into(),
        ptx,
    }
});

/// Depths that a lane multiplies before it moves its pointers.
const DEPTH: usize = 8;
/// Lanes of a warp down the rows and across the columns.
const LANES: [usize; 2] = [8, 4];

impl Tile {
    /// The tile for an `m × n` product of all of f32's bits on `processors` multiprocessors.
    ///
    /// A lane works through its sums one after the other, and a warp by itself starts a
    /// multiplication every other clock. So a product of few blocks gives each lane 4 × 4
    /// sums and keeps many depths in flight. The more sums a lane has, the fewer values it
    /// reads from shared memory for each product: 8 × 4 once every multiprocessor has several blocks,
    /// 16 × 8 for large products, whose speed the GPU's power limit sets.
    #[must_use]
    pub fn exact(m: usize, n: usize, processors: u32) -> Self {
        let blocks = |side: usize| m.div_ceil(side) * n.div_ceil(side);
        let processors = processors as usize;
        let (block, warp, depth, steps) = if blocks(64) <= 2 * processors {
            (64, [32, 16], 16, 5)
        } else if blocks(128) < 12 * processors {
            (64, [64, 16], 8, 4)
        } else {
            (128, [128, 32], 8, 3)
        };
        Self {
            block: [block; 2],
            warp,
            depth,
            steps,
        }
    }
}

/// `out = x · y` for row-major f32 `x` `[rows, depth]` and `y` `[depth, cols]`, each sum fused
/// in depth order: a result does not depend on the other rows and columns, nor on the tile.
///
/// A multiplication reads three registers, and the register file delivers two per clock. So
/// each lane multiplies one factor with a row of others, which keeps it in the reuse cache. A
/// block copies each step's operands into shared memory once for all its warps, ahead of the
/// products. Chunked operands are aligned to 16 bytes, and `depth` and `cols` are multiples
/// of four. For a transposed `y` `[cols, depth]` only `depth` need be. Elements outside the
/// matrices are zero.
pub fn tiled(tile: Tile, right: Right) -> Kernel {
    let ([bm, bn], [wm, wn]) = (tile.block, tile.warp);
    let (step, stages) = (tile.depth, tile.steps);
    // Rows and columns that a lane sums.
    let (sr, sc) = (wm / LANES[0], wn / LANES[1]);
    let (kind, aligned, turned) = match right {
        Right::Dense { chunked: true } => ("aligned", true, false),
        Right::Dense { chunked: false } => ("ragged", false, false),
        Right::Transposed => ("transposed", true, true),
        Right::Packed(_) => unreachable!("packed weights are half types"),
    };
    let name = format!("nuvec_sgemm_{bm}_{bn}_{sr}_{sc}_{step}_{stages}_{kind}");
    let threads = tile.threads();
    // Bytes of a staged row and of a stage of each operand. A row of transposed y holds the
    // depths of a column, like one of x. The rows of every lane further
    // down move on by one vector, so the rows that a warp reads together lie in different banks.
    let (row_x, row_y) = (step * 4, bn * 4);
    let stage_x = bm * row_x + bm / sr * 16;
    let stage = stage_x
        + match turned {
            true => bn * row_x + bn / sc * 16,
            false => step * row_y,
        };
    let mut b = Builder::default();
    let (tid, lane, warp, t, u) = (b.r(), b.r(), b.r(), b.r(), b.r());
    b.i(format!("mov.u32 {tid}, %tid.x"));
    b.i(format!("and.b32 {lane}, {tid}, 31"));
    b.i(format!("shr.u32 {warp}, {tid}, 5"));
    let [m, n, k] = ["rows", "cols", "depth"].map(|p| {
        let r = b.r();
        b.i(format!("ld.param.u32 {r}, [{p}]"));
        r
    });
    let [dst, x, y] = ["dst", "x", "y"].map(|p| {
        let r = b.rd();
        b.i(format!("ld.param.u64 {r}, [{p}]"));
        r
    });
    let (row0, col0) = (b.r(), b.r());
    b.i(format!("mov.u32 {col0}, %ctaid.x"));
    b.of_stack(&t, [&dst, &x, &y], [&m, &n], 4);
    b.i(format!("mov.u32 {u}, %nctaid.x"));
    b.i(format!("mad.lo.u32 {col0}, {t}, {u}, {col0}"));
    b.i(format!("mul.lo.u32 {col0}, {col0}, {bn}"));
    // The last stripe may be narrower.
    let (outside, done) = (b.p(), b.label());
    b.i(format!("setp.ge.u32 {outside}, {col0}, {n}"));
    b.i(format!("@{outside} bra {done}"));
    b.i(format!("mov.u32 {row0}, %ctaid.y"));
    b.i(format!("mul.lo.u32 {row0}, {row0}, {bm}"));
    let shared = b.r();
    b.i(format!("mov.u32 {shared}, staged"));

    // A thread copies `along` neighboring vectors of one of `count` rows, of which a lane sums
    // `each`, from depth `first` of a step on: the row, that depth and the place in the stage.
    let per_row = step / 4;
    let by_depth = |b: &mut Builder, [count, each]: [usize; 2], row0: &str, base: usize| {
        let along = count * per_row / threads;
        let (row, first, to) = (b.r(), b.r(), b.r());
        b.i(format!("mul.lo.u32 {t}, {tid}, {along}"));
        b.i(format!("shr.u32 {u}, {t}, {}", per_row.ilog2()));
        b.i(format!("and.b32 {first}, {t}, {}", per_row - 1));
        b.i(format!("shr.u32 {to}, {u}, {}", each.ilog2()));
        b.i(format!("add.u32 {to}, {to}, {t}"));
        b.i(format!("mad.lo.u32 {to}, {to}, 16, {base}"));
        b.i(format!("mul.lo.u32 {first}, {first}, 4"));
        b.i(format!("add.u32 {row}, {row0}, {u}"));
        (along, row, first, to)
    };
    let (along_x, row_in, first_x, to_x) = by_depth(&mut b, [bm, sr], &row0, 0);
    // Of row-major y `down` vectors, `apart` depths from each other, from depth `first_y` on.
    let across = bn / 4;
    let apart = threads / across;
    let (down, col_in, first_y, to_y) = if turned {
        by_depth(&mut b, [bn, sc], &col0, stage_x)
    } else {
        let (col_in, first_y, to_y) = (b.r(), b.r(), b.r());
        b.i(format!("shr.u32 {first_y}, {tid}, {}", across.ilog2()));
        b.i(format!("mad.lo.u32 {to_y}, {tid}, 16, {stage_x}"));
        b.i(format!("and.b32 {col_in}, {tid}, {}", across - 1));
        b.i(format!("mad.lo.u32 {col_in}, {col_in}, 4, {col0}"));
        (step / apart, col_in, first_y, to_y)
    };
    let (from_x, from_y) = (b.rd(), b.rd());
    let of_y = match turned {
        true => [&col_in, &k, &first_y],
        false => [&first_y, &n, &col_in],
    };
    for (from, base, [row, width, column]) in
        [(&from_x, &x, [&row_in, &k, &first_x]), (&from_y, &y, of_y)]
    {
        let wide = b.rd();
        b.i(format!("mul.wide.u32 {from}, {row}, {width}"));
        b.i(format!("cvt.u64.u32 {wide}, {column}"));
        b.i(format!("add.s64 {from}, {from}, {wide}"));
        b.i(format!("shl.b64 {from}, {from}, 2"));
        b.i(format!("add.s64 {from}, {from}, {base}"));
    }
    let (inside_x, inside_y, pitch) = (b.p(), b.p(), b.rd());
    b.i(format!("setp.lt.u32 {inside_x}, {row_in}, {m}"));
    b.i(format!("setp.lt.u32 {inside_y}, {col_in}, {n}"));
    b.i(format!("mul.wide.u32 {pitch}, {n}, {}", 4 * apart));
    // Copies four elements. Where `inside` or its bound fails nothing is read, and the copy
    // writes zero. Only ragged operands end within a vector.
    let copy = |b: &mut Builder, to: &str, from: &str, inside: &str, bounds: [&str; 3]| {
        let [depth, column, end] = bounds;
        let (level, bytes, parts) = if aligned { ("cg", 16, 1) } else { ("ca", 4, 4) };
        for i in 0..parts {
            let (ok, size) = (b.p(), b.r());
            b.i(format!("setp.lt.and.u32 {ok}, {depth}, {k}, {inside}"));
            if !aligned {
                b.i(format!("add.u32 {u}, {column}, {i}"));
                b.i(format!("setp.lt.and.u32 {ok}, {u}, {end}, {ok}"));
            }
            b.i(format!("selp.b32 {size}, {bytes}, 0, {ok}"));
            b.i(format!(
                "cp.async.{level}.shared.global [{to}+{}], [{from}+{}], {bytes}, {size}",
                4 * i,
                4 * i
            ));
        }
    };
    // Copies the operands from depth `at` on into the stage at `slot` and moves on.
    let stage_in = |b: &mut Builder, at: &str, slot: &str| {
        let mut by_depth = vec![(along_x, &to_x, &from_x, &first_x, &inside_x)];
        if turned {
            by_depth.push((down, &to_y, &from_y, &first_y, &inside_y));
        }
        for (along, target, source, first, inside) in by_depth {
            for i in 0..along {
                let (to, from) = (b.r(), b.rd());
                b.i(format!("add.u32 {to}, {slot}, {target}"));
                b.i(format!("add.u32 {to}, {to}, {}", 16 * i));
                b.i(format!("add.s64 {from}, {source}, {}", 16 * i));
                b.i(format!("add.u32 {t}, {at}, {first}"));
                b.i(format!("add.u32 {t}, {t}, {}", 4 * i));
                copy(b, &to, &from, inside, [&t, &t, &k]);
            }
            b.i(format!("add.s64 {source}, {source}, {row_x}"));
        }
        for i in 0..if turned { 0 } else { down } {
            let to = b.r();
            b.i(format!("add.u32 {to}, {slot}, {to_y}"));
            b.i(format!("add.u32 {to}, {to}, {}", i * apart * row_y));
            b.i(format!("add.u32 {t}, {at}, {first_y}"));
            b.i(format!("add.u32 {t}, {t}, {}", i * apart));
            copy(b, &to, &from_y, &inside_y, [&t, &col_in, &n]);
            b.i(format!("add.s64 {from_y}, {from_y}, {pitch}"));
        }
        b.i("cp.async.commit_group");
    };

    // A lane sums the rows from `row` and the columns from `col` of the block.
    let (row, col, side) = (b.r(), b.r(), bn / wn);
    b.i(format!("shr.u32 {row}, {warp}, {}", side.ilog2()));
    b.i(format!("shr.u32 {t}, {lane}, {}", LANES[1].ilog2()));
    b.i(format!("mad.lo.u32 {row}, {row}, {}, {t}", LANES[0]));
    b.i(format!("and.b32 {col}, {warp}, {}", side - 1));
    b.i(format!("and.b32 {t}, {lane}, {}", LANES[1] - 1));
    b.i(format!("mad.lo.u32 {col}, {col}, {}, {t}", LANES[1]));
    let (at_x, at_y) = (b.r(), b.r());
    b.i(format!("mul.lo.u32 {at_x}, {row}, {}", sr * row_x + 16));
    let apart_y = if turned { sc * row_x + 16 } else { sc * 4 };
    b.i(format!("mad.lo.u32 {at_y}, {col}, {apart_y}, {stage_x}"));
    let sums: Vec<Vec<String>> = (0..sr)
        .map(|_| {
            (0..sc)
                .map(|_| {
                    let f = b.f();
                    b.i(format!("mov.f32 {f}, 0f00000000"));
                    f
                })
                .collect()
        })
        .collect();

    // The first slot multiplies and the last fills. `ahead` is the depth it starts at.
    let slots: Vec<String> = (0..stages)
        .map(|i| {
            let slot = b.r();
            b.i(format!("add.u32 {slot}, {shared}, {}", stage * i));
            slot
        })
        .collect();
    let (now, load) = (&slots[0], &slots[stages - 1]);
    let (at, ahead) = (b.r(), b.r());
    b.i(format!("mov.u32 {at}, 0"));
    b.i(format!("mov.u32 {ahead}, 0"));
    for slot in &slots[..stages - 1] {
        stage_in(&mut b, &ahead, slot);
        b.i(format!("add.u32 {ahead}, {ahead}, {step}"));
    }
    let (top, more) = (b.label(), b.p());
    b.at(&top);
    b.i(format!("cp.async.wait_group {}", stages - 2));
    b.i("bar.sync 0");
    stage_in(&mut b, &ahead, load);
    b.i(format!("add.u32 {ahead}, {ahead}, {step}"));
    let (from_x, from_y) = (b.r(), b.r());
    b.i(format!("add.u32 {from_x}, {now}, {at_x}"));
    b.i(format!("add.u32 {from_y}, {now}, {at_y}"));
    let vector = |b: &mut Builder, from: &str, offset: usize| -> [String; 4] {
        let f = std::array::from_fn(|_| b.f());
        b.i(format!(
            "ld.shared.v4.f32 {{{}}}, [{from}+{offset}]",
            f.join(", ")
        ));
        f
    };
    let (part, parts, again) = (b.label(), b.r(), b.p());
    if step > DEPTH {
        b.i(format!("mov.u32 {parts}, {}", step / DEPTH));
        b.at(&part);
    }
    for quad in 0..DEPTH / 4 {
        let x: Vec<_> = (0..sr)
            .map(|i| vector(&mut b, &from_x, i * row_x + 16 * quad))
            .collect();
        if turned {
            let y: Vec<_> = (0..sc)
                .map(|j| vector(&mut b, &from_y, j * row_x + 16 * quad))
                .collect();
            for depth in 0..4 {
                for (x, sums) in x.iter().zip(&sums) {
                    for (y, c) in y.iter().zip(sums) {
                        b.i(format!("fma.rn.f32 {c}, {}, {}, {c}", x[depth], y[depth]));
                    }
                }
            }
            continue;
        }
        for depth in 0..4 {
            let y: Vec<_> = (0..sc / 4)
                .flat_map(|j| vector(&mut b, &from_y, (4 * quad + depth) * row_y + 16 * j))
                .collect();
            for (x, sums) in x.iter().zip(&sums) {
                for (y, c) in y.iter().zip(sums) {
                    b.i(format!("fma.rn.f32 {c}, {}, {y}, {c}", x[depth]));
                }
            }
        }
    }
    if step > DEPTH {
        b.i(format!("add.u32 {from_x}, {from_x}, {}", 4 * DEPTH));
        let depths = if turned { 4 } else { row_y };
        b.i(format!("add.u32 {from_y}, {from_y}, {}", DEPTH * depths));
        b.i(format!("sub.u32 {parts}, {parts}, 1"));
        b.i(format!("setp.ne.u32 {again}, {parts}, 0"));
        b.i(format!("@{again} bra {part}"));
    }
    // Rotate the stages.
    b.i(format!("mov.u32 {t}, {now}"));
    for pair in slots.windows(2) {
        b.i(format!("mov.u32 {}, {}", pair[0], pair[1]));
    }
    b.i(format!("mov.u32 {load}, {t}"));
    b.i(format!("add.u32 {at}, {at}, {step}"));
    b.i(format!("setp.lt.u32 {more}, {at}, {k}"));
    b.i(format!("@{more} bra {top}"));

    b.i(format!("mad.lo.u32 {row}, {row}, {sr}, {row0}"));
    b.i(format!("mad.lo.u32 {col}, {col}, {sc}, {col0}"));
    for (i, sums) in sums.iter().enumerate() {
        let (outside, start, wide) = (b.p(), b.rd(), b.rd());
        b.i(format!("add.u32 {t}, {row}, {i}"));
        b.i(format!("setp.ge.u32 {outside}, {t}, {m}"));
        b.i(format!("@{outside} bra {done}"));
        b.i(format!("mul.wide.u32 {start}, {t}, {n}"));
        b.i(format!("cvt.u64.u32 {wide}, {col}"));
        b.i(format!("add.s64 {start}, {start}, {wide}"));
        b.i(format!("shl.b64 {start}, {start}, 2"));
        b.i(format!("add.s64 {start}, {start}, {dst}"));
        // One store per sum: a vector store would fix the registers of four sums, and more
        // products would read three registers.
        for (j, sum) in sums.iter().enumerate() {
            let inside = b.p();
            b.i(format!("add.u32 {u}, {col}, {j}"));
            b.i(format!("setp.lt.u32 {inside}, {u}, {n}"));
            b.i(format!(
                "@{inside} st.global.f32 [{start}+{}], {sum}",
                4 * j
            ));
        }
    }
    b.at(&done);
    b.i("ret");
    let params = [
        ".param .u64 dst",
        ".param .u64 x",
        ".param .u64 y",
        ".param .u32 rows",
        ".param .u32 cols",
        ".param .u32 depth",
    ]
    .map(String::from);
    let stack = STACK.map(|p| format!(".param .u32 {p}"));
    let params = [&params[..], &stack].concat();
    let staged = format!(".shared .align 16 .b8 staged[{}];", stages * stage);
    Kernel {
        ptx: b.finish(&name, &params, Some(&staged)),
        name,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn vector_grid_requires_complete_warps_and_depth_steps() {
        for cc in [(8, 6), (8, 9)] {
            for (n, k) in [
                (128, 256),
                (256, 1024),
                (1024, 512),
                (2048, 2048),
                (160, 288),
            ] {
                for m in 1..=4 {
                    assert_eq!(vector_blocks(m, n, k, cc), Some((n as u32 / 32, m as u32)));
                }
                for m in [0, 5, usize::MAX] {
                    assert_eq!(vector_blocks(m, n, k, cc), None);
                }
                assert_eq!(vector_blocks(1, n - 1, k, cc), None);
                assert_eq!(vector_blocks(1, n, k + 1, cc), None);
            }
            for (n, k) in [
                (96, 512),
                (256, 224),
                (2080, 512),
                (256, 2080),
                (usize::MAX, 512),
            ] {
                assert_eq!(vector_blocks(1, n, k, cc), None);
            }
        }
        assert_eq!(vector_blocks(1, 1024, 512, (9, 0)), None);
        assert_eq!(VECTOR.ptx.matches("fma.rn.f32").count(), 32);
    }

    #[test]
    fn shapes_stage_every_operand_once() {
        assert_eq!(Tile::exact(768, 768, 84).warp, [32, 16]);
        assert_eq!(Tile::exact(1024, 1024, 84).warp, [64, 16]);
        assert_eq!(Tile::exact(2048, 2048, 84).warp, [64, 16]);
        assert_eq!(Tile::exact(4096, 4096, 84).warp, [128, 32]);
        for side in [512, 2048, 4096] {
            let shape = Tile::exact(side, side, 84);
            let ([rows, cols], [wm, wn]) = (shape.block, shape.warp);
            let copies = shape.steps * (rows + cols) * shape.depth / 4 / shape.threads();
            let turned = tiled(shape, Right::Transposed).ptx;
            assert_eq!(turned.matches("cp.async.c").count() - shape.steps, copies);
            assert_eq!(turned.matches("fma.rn.f32").count(), wm * wn / 32 * DEPTH);
            for aligned in [true, false] {
                let code = tiled(shape, Right::Dense { chunked: aligned }).ptx;
                let parts = if aligned { 1 } else { 4 };
                assert_eq!(
                    code.matches("cp.async.c").count() - shape.steps,
                    parts * copies
                );
                assert_eq!(code.matches("fma.rn.f32").count(), wm * wn / 32 * DEPTH);
                assert_eq!(code.matches("st.global").count(), wm * wn / 32);
            }
        }
    }
}
