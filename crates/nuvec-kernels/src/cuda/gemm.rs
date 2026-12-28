//! Matrix products on the tensor cores.

use super::arrays::Packing;
use super::packed::Format;
use super::ptx::{Builder, DType, Kernel};

/// How a product is cut. Outputs are `[rows, columns]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Tile {
    /// Outputs of a block.
    pub block: [usize; 2],
    /// Outputs of a warp.
    pub warp: [usize; 2],
    /// Depths per step.
    pub depth: usize,
    /// Steps in flight: one multiplies while the others load.
    pub steps: usize,
}

/// Blocks across a stripe, at most. The hardware starts blocks along x first, so the blocks in flight
/// form a compact rectangle: each strip of either operand serves about eight of them from
/// the cache. Row by row, every block would fetch its own strip of y.
const STRIPE: usize = 8;
/// Bytes that `cp.async` and a row of `ldmatrix` move.
const CHUNK: usize = 16;

impl Tile {
    /// The tile for an `m × n` product on `processors` multiprocessors. Large blocks read each
    /// operand less often, and small ones give more multiprocessors work. While a block has a
    /// multiprocessor to itself, twice the warps keep more products in flight. Few rows wait
    /// for memory, which low blocks ask for more at once.
    #[must_use]
    pub fn new(dtype: DType, m: usize, n: usize, processors: u32) -> Self {
        let blocks = m.div_ceil(128) * n.div_ceil(128);
        let processors = processors as usize;
        let (block, warp) = if m <= 64 {
            ([16, 64], [16, 16])
        } else if 4 * blocks < 3 * processors {
            ([64; 2], [32, 32])
        } else if blocks < processors {
            ([128; 2], [64, 32])
        } else {
            ([128; 2], [64, 64])
        };
        Self {
            block,
            warp,
            depth: 64 / dtype.size(),
            steps: 3,
        }
    }

    /// The tile for `m × n` with packed weights of `bits`, or `None` where narrower kernels are
    /// faster: the `narrow` [tiles of a warp](super::ptx::tensor_tile) or, without them,
    /// [single rows](super::packed::rows).
    ///
    /// Every block runs the same steps, so a product takes as long as the multiprocessor with
    /// the most blocks. A lone block waits for its own latencies; blocks that share a
    /// multiprocessor fill each other's.
    #[must_use]
    pub fn packed(
        m: usize,
        n: usize,
        bits: u32,
        narrow: Option<[usize; 3]>,
        processors: u32,
    ) -> Option<Self> {
        // Clocks per 64 depths, measured on 84 multiprocessors: of a lone block, and of each
        // block that shares its multiprocessor. Only their ratios matter.
        const fn tile(block: [usize; 2], columns: usize, depth: usize, steps: usize) -> Tile {
            Tile {
                block,
                warp: [block[0], columns],
                depth,
                steps,
            }
        }
        const TILES: [(Tile, [usize; 2]); 5] = [
            (tile([16, 128], 32, 64, 3), [1050, 1050]),
            (tile([32, 128], 32, 64, 3), [1250, 1250]),
            (tile([64, 64], 16, 32, 3), [1250, 940]),
            (tile([64, 128], 32, 64, 3), [1800, 1560]),
            (tile([128, 128], 32, 64, 2), [3200, 2950]),
        ];
        let clocks = |blocks: usize, [alone, shared]: [usize; 2]| {
            alone.max(blocks.div_ceil(processors as usize) * shared)
        };
        let limit = match narrow {
            Some(tile) => {
                let blocks = super::ptx::tensor_blocks(m, n, tile);
                let split = tile[2] == 4;
                let cost = if split { [425, 425] } else { [1350, 1150] };
                // Each of its warps loads its own codes, twice the bytes at eight bits.
                clocks(blocks, cost) * if bits == 8 { 3 } else { 2 } / 2
            }
            None if m > 32 => usize::MAX,
            None => return None,
        };
        TILES
            .into_iter()
            .map(|(tile, cost)| {
                let blocks = m.div_ceil(tile.block[0]) * n.div_ceil(tile.block[1]);
                // The two largest blocks take a tenth longer at eight bits.
                let wide = bits == 8 && tile.block[0] >= 64 && tile.warp[1] == 32;
                (clocks(blocks, cost) * if wide { 11 } else { 10 } / 10, tile)
            })
            .min_by_key(|&(clocks, _)| clocks)
            .filter(|&(clocks, _)| clocks < limit)
            .map(|(_, tile)| tile)
    }

    /// Threads per block.
    #[must_use]
    pub const fn threads(self) -> usize {
        32 * (self.block[0] / self.warp[0]) * (self.block[1] / self.warp[1])
    }

    /// Launch grid of an `m × n` product: blocks across a stripe, down the rows, stripes. The
    /// stripes are about equally wide, since blocks outside the matrix leave processors idle.
    #[must_use]
    pub fn grid(self, m: usize, n: usize) -> [usize; 3] {
        let across = n.div_ceil(self.block[1]);
        let stripes = across.div_ceil(STRIPE);
        [across.div_ceil(stripes), m.div_ceil(self.block[0]), stripes]
    }
}

/// The parameters that [`Builder::of_stack`] reads.
pub(super) const STACK: [&str; 3] = ["stripes", "step_x", "step_y"];

impl Builder {
    /// Moves the pointers to the output and the factors on to the block's product of a stack, and
    /// sets `stripe` to its stripe of that product. Each product has `stripes` layers of the
    /// grid. The factors are `step_x` and `step_y` elements apart, the outputs dense.
    pub(super) fn of_stack(
        &mut self,
        stripe: &str,
        [dst, x, y]: [&str; 3],
        [m, n]: [&str; 2],
        size: usize,
    ) {
        let [stripes, step_x, step_y] = STACK.map(|w| self.word(w));
        let z = self.r3("mov.u32", &["%ctaid.z"]);
        let item = self.r3("div.u32", &[&z, &stripes]);
        self.i(format!("rem.u32 {stripe}, {z}, {stripes}"));
        let step = self.r3("mul.lo.u32", &[m, n]);
        for (pointer, step) in [(dst, &step), (x, &step_x), (y, &step_y)] {
            let at = self.r3("mul.lo.u32", &[&item, step]);
            let bytes = self.rd3("mul.wide.u32", &[&at, &size.to_string()]);
            self.i(format!("add.s64 {pointer}, {pointer}, {bytes}"));
        }
    }
}

/// The right operand of a [`gemm`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Right {
    /// Row-major elements. With `chunked`, `depth` and `cols` fill whole chunks of 16 bytes and
    /// both matrices are aligned to them. Otherwise the block stages single elements.
    Dense {
        /// Whether operands move in chunks.
        chunked: bool,
    },
    /// The transpose of row-major weights `[cols, depth]`. `depth` fills whole chunks of 16 bytes,
    /// both operands are aligned to them, and `cols` is even.
    Transposed,
    /// The transpose of weights `[cols, depth]` with codes of four or eight bits, both operands
    /// aligned to chunks. The block stages the codes, and warps restore the values in the
    /// activations' half type right before their products.
    Packed(Format),
}

/// `out = x · y` for row-major f16, bf16 or f32 `x` `[rows, depth]` and `y` `[depth, cols]`,
/// summed in f32 in depth order: a result does not depend on the other rows and columns. F32
/// factors round to TF32, with ten mantissa bits.
///
/// A block copies each step's operands into shared memory once for all its warps, two steps
/// ahead of the products. `ldmatrix` then hands every lane its part of a fragment. Elements
/// outside the matrices are zero.
///
/// Of a stack of products, each has its own layers of the grid's third dimension.
///
/// Parameters: `(dst, x, y, rows, cols, depth, stripes, step_x, step_y)`, the last three as in
/// `Builder::of_stack`, and for packed weights
/// `(dst, x, codes, scales, biases, rows, cols, depth)`.
pub fn gemm(dtype: DType, tile: Tile, right: Right) -> Kernel {
    let packed = match right {
        Right::Packed(format) => Some(format),
        Right::Dense { .. } | Right::Transposed => None,
    };
    let turned = right == Right::Transposed;
    let chunked = right != Right::Dense { chunked: false };
    let full = dtype == DType::F32;
    let ty = if full { "tf32" } else { dtype.name() };
    let size = dtype.size();
    // Depths per step and elements per chunk.
    let (step, per_chunk) = (tile.depth, CHUNK / size);
    let stages = tile.steps;
    let ([bm, bn], [wm, wn]) = (tile.block, tile.warp);
    let kind = match right {
        Right::Dense { chunked: true } => "chunked".into(),
        Right::Dense { chunked: false } => "ragged".into(),
        Right::Transposed => "transposed".into(),
        Right::Packed(f) => format!("{:?}_{}", f.packing, f.group).replace(['(', ')'], "_"),
    };
    let name = format!("nuvec_gemm_{ty}_{bm}_{bn}_{wm}_{wn}_{step}_{stages}_{kind}");
    let threads = tile.threads();
    // Bytes of a staged row, of a stage of each operand, and of a whole stage.
    // Codes and transposed weights stay in rows of one column's depths.
    let row_x = step * size;
    let (rows_y, row_y) = match (packed, turned) {
        (Some(f), _) => (bn, step * f.bits() as usize / 8),
        (None, true) => (bn, row_x),
        (None, false) => (step, bn * size),
    };
    let (stage_x, stage_y) = (bm * row_x, rows_y * row_y);
    let stage = stage_x + stage_y;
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
    let codes = if packed.is_some() { "codes" } else { "y" };
    let [dst, x, y] = ["dst", "x", codes].map(|p| {
        let r = b.rd();
        b.i(format!("ld.param.u64 {r}, [{p}]"));
        r
    });
    let (row0, col0) = (b.r(), b.r());
    b.i(format!("mov.u32 {col0}, %ctaid.x"));
    match packed {
        Some(_) => b.i(format!("mov.u32 {t}, %ctaid.z")),
        None => b.of_stack(&t, [&dst, &x, &y], [&m, &n], size),
    }
    b.i(format!("mov.u32 {u}, %nctaid.x"));
    b.i(format!("mad.lo.u32 {col0}, {t}, {u}, {col0}"));
    b.i(format!("mul.lo.u32 {col0}, {col0}, {bn}"));
    // The last stripes may be narrower.
    let (outside, done) = (b.p(), b.label());
    b.i(format!("setp.ge.u32 {outside}, {col0}, {n}"));
    b.i(format!("@{outside} bra {done}"));
    b.i(format!("mov.u32 {row0}, %ctaid.y"));
    b.i(format!("mul.lo.u32 {row0}, {row0}, {bm}"));
    let shared = b.r();
    b.i(format!("mov.u32 {shared}, staged"));

    // The chunks a thread copies. A stage keeps the eight rows that a warp reads at once in
    // different banks: each row stores its chunks in another order. Of eight chunks every row
    // takes another one first, of four every second row, of two the second half.
    let turn = |b: &mut Builder, row: &str, chunks: usize| {
        let t = b.r();
        b.i(format!("shr.u32 {t}, {row}, {}", 3 - chunks.ilog2()));
        b.i(format!("and.b32 {t}, {t}, {}", chunks - 1));
        t
    };
    struct Chunk {
        /// Position in the operand and in the stage.
        source: String,
        target: String,
        /// The first depth within a step.
        depth: String,
        /// Whether the row (of x) or column (of y) is inside the matrix.
        inside: String,
        /// `@predicate` of the threads that have a chunk, if not all do.
        with: String,
    }
    let chunks = |b: &mut Builder, of_x: bool| -> Vec<Chunk> {
        let (bytes, per_row, offset) = if of_x {
            (stage_x, row_x / CHUNK, 0)
        } else {
            (stage_y, row_y / CHUNK, stage_x)
        };
        // Fewer chunks of codes than threads leave some without one. Even a copy of no bytes
        // writes zeros.
        let mut with = String::new();
        if bytes / CHUNK < threads {
            let p = b.p();
            b.i(format!("setp.lt.u32 {p}, {tid}, {}", bytes / CHUNK));
            with = format!("@{p} ");
        }
        (0..(bytes / CHUNK).div_ceil(threads))
            .map(|i| {
                let (row, chunk, target, depth) = (b.r(), b.r(), b.r(), b.r());
                let (source, inside) = (b.rd(), b.p());
                b.i(format!("add.u32 {t}, {tid}, {}", threads * i));
                b.i(format!("shr.u32 {row}, {t}, {}", per_row.ilog2()));
                b.i(format!("and.b32 {chunk}, {t}, {}", per_row - 1));
                let first = turn(b, &row, per_row.min(8));
                b.i(format!("xor.b32 {t}, {first}, {chunk}"));
                b.i(format!("mul.lo.u32 {t}, {t}, {CHUNK}"));
                b.i(format!("mad.lo.u32 {t}, {row}, {}, {t}", per_row * CHUNK));
                b.i(format!("add.u32 {target}, {t}, {offset}"));
                let wide = b.rd();
                if of_x || turned {
                    let (first, end) = if of_x { (&row0, &m) } else { (&col0, &n) };
                    b.i(format!("mul.lo.u32 {depth}, {chunk}, {per_chunk}"));
                    b.i(format!("add.u32 {t}, {first}, {row}"));
                    b.i(format!("setp.lt.u32 {inside}, {t}, {end}"));
                    b.i(format!("mul.wide.u32 {source}, {t}, {k}"));
                    b.i(format!("cvt.u64.u32 {wide}, {depth}"));
                } else if let Some(format) = packed {
                    let codes = 8 * CHUNK / format.bits() as usize;
                    b.i(format!("mov.u32 {depth}, 0"));
                    b.i(format!("add.u32 {t}, {col0}, {row}"));
                    b.i(format!("setp.lt.u32 {inside}, {t}, {n}"));
                    // Whole chunks per column: the depth is a multiple of 32.
                    b.i(format!("div.u32 {u}, {k}, {codes}"));
                    b.i(format!("mul.wide.u32 {source}, {t}, {u}"));
                    b.i(format!("cvt.u64.u32 {wide}, {chunk}"));
                } else {
                    b.i(format!("mov.u32 {depth}, {row}"));
                    b.i(format!("mad.lo.u32 {t}, {chunk}, {per_chunk}, {col0}"));
                    b.i(format!("setp.lt.u32 {inside}, {t}, {n}"));
                    b.i(format!("mul.wide.u32 {source}, {row}, {n}"));
                    b.i(format!("cvt.u64.u32 {wide}, {t}"));
                }
                b.i(format!("add.s64 {source}, {source}, {wide}"));
                let unit = if of_x || packed.is_none() {
                    size
                } else {
                    CHUNK
                };
                b.i(format!("shl.b64 {source}, {source}, {}", unit.ilog2()));
                let base = if of_x { &x } else { &y };
                b.i(format!("add.s64 {source}, {source}, {base}"));
                Chunk {
                    source,
                    target,
                    depth,
                    inside,
                    with: with.clone(),
                }
            })
            .collect()
    };
    let (chunks_x, chunks_y) = (chunks(&mut b, true), chunks(&mut b, false));
    // The columns of y that a ragged chunk may pass.
    let column = b.r();
    if !chunked {
        b.i(format!("and.b32 {column}, {tid}, {}", row_y / CHUNK - 1));
        b.i(format!(
            "mad.lo.u32 {column}, {column}, {per_chunk}, {col0}"
        ));
    }
    let step_y = b.rd();
    match packed {
        _ if packed.is_some() || turned => b.i(format!("mov.b64 {step_y}, {row_y}")),
        _ => b.i(format!("mul.wide.u32 {step_y}, {n}, {}", size * step)),
    }
    // Copies the operands from depth `at` on into the stage at `slot` and moves on.
    let stage_in = |b: &mut Builder, at: &str, slot: &str| {
        for (of_x, chunk) in chunks_x
            .iter()
            .map(|c| (true, c))
            .chain(chunks_y.iter().map(|c| (false, c)))
        {
            let Chunk {
                source,
                target,
                depth,
                inside,
                with,
            } = chunk;
            let ok = b.p();
            b.i(format!("add.u32 {t}, {at}, {depth}"));
            b.i(format!("setp.lt.and.u32 {ok}, {t}, {k}, {inside}"));
            let to = b.r();
            b.i(format!("add.u32 {to}, {slot}, {target}"));
            if chunked {
                // With no bytes to copy, the chunk becomes zero and nothing is read.
                b.i(format!("selp.b32 {u}, {CHUNK}, 0, {ok}"));
                b.i(format!(
                    "{with}cp.async.cg.shared.global [{to}], [{source}], {CHUNK}, {u}"
                ));
            } else {
                for i in 0..per_chunk {
                    let (h, read) = (if full { b.r() } else { b.h() }, b.p());
                    let bits = 8 * size;
                    b.i(format!("mov.b{bits} {h}, 0"));
                    let (position, end) = if of_x { (&t, &k) } else { (&column, &n) };
                    b.i(format!("add.u32 {u}, {position}, {i}"));
                    b.i(format!("setp.lt.and.u32 {read}, {u}, {end}, {ok}"));
                    b.i(format!(
                        "@{read} ld.global.b{bits} {h}, [{source}+{}]",
                        size * i
                    ));
                    b.i(format!("{with}st.shared.b{bits} [{to}+{}], {h}", size * i));
                }
            }
            if of_x {
                b.i(format!("add.s64 {source}, {source}, {row_x}"));
            } else {
                b.i(format!("add.s64 {source}, {source}, {step_y}"));
            }
        }
        if chunked {
            b.i("cp.async.commit_group");
        }
    };

    // A lane names one row of four 8 × 8 matrices per `ldmatrix`: `matrix` and `row8`.
    let (matrix, row8, second, right) = (b.r(), b.r(), b.r(), b.r());
    b.i(format!("shr.u32 {matrix}, {lane}, 3"));
    b.i(format!("and.b32 {row8}, {lane}, 7"));
    b.i(format!("and.b32 {second}, {matrix}, 1"));
    b.i(format!("shr.u32 {right}, {matrix}, 1"));
    let (warp_row, warp_col) = (b.r(), b.r());
    let across = bn / wn;
    b.i(format!("shr.u32 {warp_row}, {warp}, {}", across.ilog2()));
    b.i(format!("mul.lo.u32 {warp_row}, {warp_row}, {wm}"));
    b.i(format!("and.b32 {warp_col}, {warp}, {}", across - 1));
    b.i(format!("mul.lo.u32 {warp_col}, {warp_col}, {wn}"));
    // Rows 0–7 and 8–15 by depths 0–7 and 8–15 of each half step. The first of the two
    // registers that an 8 × 8 matrix picks is the row's in x and the depth's in transposed y.
    let across_depth = |b: &mut Builder, line: &str, [down, over]: [&String; 2]| -> Vec<String> {
        let first = turn(b, &row8, row_x / CHUNK);
        (0..row_x / 32)
            .map(|half| {
                let at = b.r();
                b.i(format!("add.u32 {t}, {over}, {}", 2 * half));
                b.i(format!("xor.b32 {t}, {t}, {first}"));
                b.i(format!("mul.lo.u32 {t}, {t}, {CHUNK}"));
                b.i(format!("mad.lo.u32 {u}, {down}, 8, {row8}"));
                b.i(format!("add.u32 {u}, {u}, {line}"));
                b.i(format!("mad.lo.u32 {at}, {u}, {row_x}, {t}"));
                at
            })
            .collect()
    };
    let parts_x = across_depth(&mut b, &warp_row, [&second, &right]);
    let turned_y = match turned {
        true => across_depth(&mut b, &warp_col, [&right, &second]),
        false => Vec::new(),
    };
    // Row-major y, transposed: depths 0–7 and 8–15 by two groups of eight columns. No load transposes f32,
    // so a lane reads its two depths of each eight columns by themselves.
    let parts_y: Vec<String> = (0..match (packed, full) {
        _ if turned => 0,
        (Some(_), _) => 0,
        (None, true) => wn / 4,
        (None, false) => wn / 16,
    })
        .map(|part| {
            let at = b.r();
            if full {
                let (columns, down) = (part / 2, part % 2);
                b.i(format!("and.b32 {u}, {lane}, 3"));
                b.i(format!("add.u32 {u}, {u}, {}", 4 * down));
                b.i(format!("shr.u32 {t}, {warp_col}, 2"));
                b.i(format!("shr.u32 {at}, {lane}, 4"));
                b.i(format!("add.u32 {t}, {t}, {at}"));
                b.i(format!("add.u32 {t}, {t}, {}", 2 * columns));
                b.i(format!("xor.b32 {t}, {t}, {u}"));
                b.i(format!("mul.lo.u32 {t}, {t}, {CHUNK}"));
                b.i(format!("mad.lo.u32 {t}, {u}, {row_y}, {t}"));
                b.i(format!("shr.u32 {u}, {lane}, 2"));
                b.i(format!("and.b32 {u}, {u}, 3"));
                b.i(format!("mad.lo.u32 {at}, {u}, 4, {t}"));
                b.i(format!("add.u32 {at}, {at}, {stage_x}"));
                return at;
            }
            b.i(format!("shr.u32 {t}, {warp_col}, 3"));
            b.i(format!("add.u32 {t}, {t}, {right}"));
            b.i(format!("add.u32 {t}, {t}, {}", 2 * part));
            b.i(format!("xor.b32 {t}, {t}, {row8}"));
            b.i(format!("mul.lo.u32 {t}, {t}, {CHUNK}"));
            b.i(format!("mad.lo.u32 {u}, {second}, 8, {row8}"));
            b.i(format!("mad.lo.u32 {at}, {u}, {row_y}, {t}"));
            b.i(format!("add.u32 {at}, {at}, {stage_x}"));
            at
        })
        .collect();
    let weights = packed.map(|format| {
        Weights::new(
            &mut b,
            format,
            dtype,
            [&lane, &warp_col, &col0, &n, &k],
            [wn, row_y],
        )
    });
    let sums: Vec<Vec<[String; 4]>> = (0..wm / 16)
        .map(|_| {
            (0..wn / 8)
                .map(|_| {
                    std::array::from_fn(|_| {
                        let f = b.f();
                        b.i(format!("mov.f32 {f}, 0f00000000"));
                        f
                    })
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
    if chunked {
        b.i(format!("cp.async.wait_group {}", stages - 2));
    }
    b.i("bar.sync 0");
    stage_in(&mut b, &ahead, load);
    b.i(format!("add.u32 {ahead}, {ahead}, {step}"));
    for (half, part) in parts_x.iter().enumerate() {
        // A step holds one group, or several of 32.
        if let Some(weights) = &weights
            && (16 * half).is_multiple_of(weights.format.group.min(step))
        {
            let from = b.r();
            b.i(format!("add.u32 {from}, {at}, {}", 16 * half));
            weights.next_group(&mut b, &from, &k);
        }
        let fragment = |b: &mut Builder, part: &str, offset: usize, trans: &str| -> [String; 4] {
            let regs = std::array::from_fn(|_| b.r());
            b.i(format!("add.u32 {t}, {now}, {part}"));
            b.i(format!(
                "ldmatrix.sync.aligned.m8n8.x4{trans}.shared.b16 {{{}}}, [{t}+{offset}]",
                regs.join(", ")
            ));
            regs
        };
        let x: Vec<_> = (0..wm / 16)
            .map(|i| fragment(&mut b, part, 16 * i * row_x, ""))
            .collect();
        let turned = turned_y
            .get(half)
            .into_iter()
            .flat_map(|part| (0..wn / 16).map(move |i| (part, stage_x + 16 * i * row_y)));
        let mut y: Vec<String> = Vec::new();
        for (part, offset) in turned {
            y.extend(fragment(&mut b, part, offset, ""));
        }
        let rows = parts_y
            .iter()
            .flat_map(|part| {
                if !full {
                    return fragment(&mut b, part, 16 * half * row_y, ".trans").to_vec();
                }
                let word = b.r();
                b.i(format!("add.u32 {t}, {now}, {part}"));
                b.i(format!("ld.shared.b32 {word}, [{t}+{}]", 8 * half * row_y));
                vec![word]
            })
            .collect::<Vec<_>>();
        y.extend(rows);
        let product = |b: &mut Builder, x: &[String; 4], y: &[String], c: &[String; 4]| {
            let c = c.join(", ");
            b.i(format!(
                "mma.sync.aligned.m16n8k{}.row.col.f32.{ty}.{ty}.f32 {{{c}}}, {{{}}}, {{{}}}, {{{c}}}",
                32 / size,
                x.join(", "),
                y.join(", ")
            ));
        };
        if let Some(weights) = &weights {
            // Restored column by column, which keeps few of them in registers.
            for column in 0..wn / 8 {
                b.i(format!("add.u32 {t}, {now}, {stage_x}"));
                let y = weights.restore(&mut b, &t, column, half);
                for (x, sums) in x.iter().zip(&sums) {
                    product(&mut b, x, &y, &sums[column]);
                }
            }
        }
        for (x, sums) in x.iter().zip(&sums) {
            for (y, c) in y.chunks(2).zip(sums) {
                product(&mut b, x, y, c);
            }
        }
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

    // A lane holds two adjacent columns of rows `line` and `line + 8` of every fragment.
    let (line, column) = (b.r(), b.r());
    b.i(format!("shr.u32 {line}, {lane}, 2"));
    b.i(format!("add.u32 {line}, {line}, {warp_row}"));
    b.i(format!("add.u32 {line}, {line}, {row0}"));
    b.i(format!("and.b32 {column}, {lane}, 3"));
    b.i(format!("mad.lo.u32 {column}, {column}, 2, {warp_col}"));
    b.i(format!("add.u32 {column}, {column}, {col0}"));
    for (i, sums) in sums.iter().enumerate() {
        for half in 0..2 {
            let (inside, skip, start, wide) = (b.p(), b.label(), b.rd(), b.rd());
            b.i(format!("add.u32 {t}, {line}, {}", 16 * i + 8 * half));
            b.i(format!("setp.ge.u32 {inside}, {t}, {m}"));
            b.i(format!("@{inside} bra {skip}"));
            b.i(format!("mul.wide.u32 {start}, {t}, {n}"));
            b.i(format!("cvt.u64.u32 {wide}, {column}"));
            b.i(format!("add.s64 {start}, {start}, {wide}"));
            b.i(format!("shl.b64 {start}, {start}, {}", size.ilog2()));
            b.i(format!("add.s64 {start}, {start}, {dst}"));
            for (j, c) in sums.iter().enumerate() {
                let write = b.p();
                b.i(format!("add.u32 {u}, {column}, {}", 8 * j));
                b.i(format!("setp.lt.u32 {write}, {u}, {n}"));
                let [low, high] = [&c[2 * half], &c[2 * half + 1]];
                if chunked && full {
                    b.i(format!(
                        "@{write} st.global.v2.f32 [{start}+{}], {{{low}, {high}}}",
                        32 * j
                    ));
                    continue;
                }
                if chunked && packed.is_none() {
                    let pair = b.r();
                    b.i(format!("cvt.rn.{ty}x2.f32 {pair}, {high}, {low}"));
                    b.i(format!(
                        "@{write} st.global.b32 [{start}+{}], {pair}",
                        16 * j
                    ));
                    continue;
                }
                for (odd, f) in [low, high].into_iter().enumerate() {
                    b.i(format!("add.u32 {u}, {column}, {}", 8 * j + odd));
                    b.i(format!("setp.lt.u32 {write}, {u}, {n}"));
                    let to = size * (8 * j + odd);
                    if full {
                        b.i(format!("@{write} st.global.f32 [{start}+{to}], {f}"));
                        continue;
                    }
                    let h = b.h();
                    b.i(format!("cvt.rn.{ty}.f32 {h}, {f}"));
                    b.i(format!("@{write} st.global.b16 [{start}+{to}], {h}"));
                }
            }
            b.at(&skip);
        }
    }
    b.at(&done);
    b.i("ret");
    let operands: &[&str] = match packed {
        Some(_) => &["dst", "x", "codes", "scales", "biases"],
        None => &["dst", "x", "y"],
    };
    let operands = operands.iter().map(|p| format!(".param .u64 {p}"));
    let stack = if packed.is_some() {
        &[][..]
    } else {
        &STACK[..]
    };
    let sizes = ["rows", "cols", "depth"].iter().chain(stack);
    let sizes = sizes.map(|p| format!(".param .u32 {p}"));
    let params: Vec<String> = operands.chain(sizes).collect();
    let staged = format!(".shared .align 16 .b8 staged[{}];", stages * stage);
    Kernel {
        ptx: b.finish(&name, &params, Some(&staged)),
        name,
    }
}

/// The packed weights that a lane restores: one column of every eight.
struct Weights {
    format: Format,
    dtype: DType,
    /// The position in a stage of every chunk of its column's codes, and of the first two codes
    /// it takes of every eight.
    at: Vec<String>,
    /// Bytes of a column's codes.
    row: usize,
    columns: Vec<Factors>,
    /// One, and a power of two with its sign changed, twice each: see [`Weights::pairs`].
    exact: Option<[String; 2]>,
}

/// What restores a column's group: for affine codes the scale and the bias, twice each for
/// [`Weights::pairs`], or the bias less each of [`Weights::lifts`]. The loaded bits of the next group wait in `next`
/// until its turn, since whoever converts them waits for the memory. They come from `from`.
struct Factors {
    now: Vec<String>,
    next: Vec<String>,
    from: Vec<String>,
}

impl Weights {
    fn new(
        b: &mut Builder,
        format: Format,
        dtype: DType,
        [lane, warp_col, col0, n, k]: [&String; 5],
        [width, row]: [usize; 2],
    ) -> Self {
        let bits = format.bits() as usize;
        assert!(matches!(bits, 4 | 8) && dtype != DType::F32);
        let (line, t, last, u) = (b.r(), b.r(), b.r(), b.r());
        b.i(format!("shr.u32 {line}, {lane}, 2"));
        b.i(format!("add.u32 {line}, {line}, {warp_col}"));
        b.i(format!("and.b32 {t}, {lane}, 3"));
        b.i(format!("mul.lo.u32 {t}, {t}, {}", bits / 4));
        b.i(format!("mad.lo.u32 {t}, {line}, {row}, {t}"));
        // As the block stored them: the rows that a warp reads at once start at other chunks.
        let chunks = row / CHUNK;
        b.i(format!("and.b32 {u}, {line}, 7"));
        b.i(format!("shr.u32 {u}, {u}, {}", 3 - chunks.ilog2()));
        let at = (0..chunks)
            .map(|chunk| {
                let at = b.r();
                b.i(format!("and.b32 {at}, {u}, {}", chunks - 1));
                b.i(format!("xor.b32 {at}, {at}, {chunk}"));
                b.i(format!("mad.lo.u32 {at}, {at}, {CHUNK}, {t}"));
                at
            })
            .collect();
        let affine = matches!(format.packing, Packing::Affine(_));
        let exact = Self::pairs(format, dtype).then(|| {
            let power = if bits == 4 { 16. } else { 1024. };
            [1., -power].map(|v| {
                let r = b.r();
                b.i(format!("mov.u32 {r}, {}", twice(dtype, v)));
                r
            })
        });
        let (lists, count): (&[&str], _) = match affine {
            true if exact.is_some() => (&["scales", "biases"], 2),
            true => (&["scales", "biases"], 1 + Self::lifts(format).len()),
            false => (&["scales"], 1),
        };
        let size = if affine { dtype.size() } else { 1 };
        let bases: Vec<String> = lists
            .iter()
            .map(|p| {
                let r = b.rd();
                b.i(format!("ld.param.u64 {r}, [{p}]"));
                r
            })
            .collect();
        b.i(format!("sub.u32 {last}, {n}, 1"));
        let groups = b.r();
        b.i(format!("shr.u32 {groups}, {k}, {}", format.group.ilog2()));
        let columns = (0..width / 8)
            .map(|c| {
                // Columns past the end read the last one and are not stored.
                b.i(format!("add.u32 {t}, {line}, {col0}"));
                b.i(format!("add.u32 {t}, {t}, {}", 8 * c));
                b.i(format!("min.u32 {t}, {t}, {last}"));
                b.i(format!("mul.lo.u32 {t}, {t}, {groups}"));
                let from: Vec<_> = bases.iter().map(|base| b.address(base, &t, size)).collect();
                let now = (0..count).map(|_| match exact {
                    Some(_) => b.r(),
                    None => b.f(),
                });
                let now = now.collect();
                let next = bases.iter().map(|_| b.r()).collect();
                Factors { now, next, from }
            })
            .collect();
        let weights = Self {
            format,
            dtype,
            at,
            row,
            columns,
            exact,
        };
        weights.fetch(b);
        weights
    }

    /// Whether two affine codes become two halves at once: with a power of two in front, they are
    /// numbers whose mantissa holds the code, and taking the power back is exact. The mantissa of
    /// bf16 is too short for eight bits.
    fn pairs(format: Format, dtype: DType) -> bool {
        let affine = matches!(format.packing, Packing::Affine(_));
        affine && (format.bits() == 4 || dtype == DType::F16)
    }

    /// The powers of two that the two affine codes of a load become the last bits of.
    fn lifts(format: Format) -> &'static [u32] {
        if format.bits() == 4 {
            &[256, 16]
        } else {
            &[256]
        }
    }

    /// Starts to load the next group's factors.
    fn fetch(&self, b: &mut Builder) {
        for Factors { next, from, .. } in &self.columns {
            let size = if next.len() == 2 {
                self.dtype.size()
            } else {
                1
            };
            for (next, from) in next.iter().zip(from) {
                b.i(format!("ld.global.u{} {next}, [{from}]", 8 * size));
                b.i(format!("add.s64 {from}, {from}, {size}"));
            }
        }
    }

    /// Makes the loaded factors the current ones.
    fn advance(&self, b: &mut Builder) {
        for Factors { now, next, .. } in &self.columns {
            let [scale, bias] = &next[..] else {
                let power = b.mx_power(&next[0]);
                b.i(format!("mov.f32 {}, {power}", now[0]));
                continue;
            };
            if self.exact.is_some() {
                for (now, next) in now.iter().zip(next) {
                    b.i(format!("mul.lo.u32 {now}, {next}, 65537"));
                }
                continue;
            }
            let bias = b.half(self.dtype, bias);
            let scale = b.half(self.dtype, scale);
            b.i(format!("mov.f32 {}, {scale}", now[0]));
            for (f, &lift) in now[1..].iter().zip(Self::lifts(self.format)) {
                let lift = (-(lift as f32)).to_bits();
                b.i(format!("fma.rn.f32 {f}, {scale}, 0f{lift:08X}, {bias}"));
            }
        }
    }

    /// Moves to the group that starts at depth `at`, if one does, and loads the one after it.
    fn next_group(&self, b: &mut Builder, at: &str, k: &str) {
        let (t, inside, last, same) = (b.r(), b.p(), b.p(), b.label());
        b.i(format!("and.b32 {t}, {at}, {}", self.format.group - 1));
        b.i(format!("setp.ne.u32 {inside}, {t}, 0"));
        b.i(format!("@{inside} bra {same}"));
        self.advance(b);
        b.i(format!("add.u32 {t}, {at}, {}", self.format.group));
        b.i(format!("setp.ge.u32 {last}, {t}, {k}"));
        b.i(format!("@{last} bra {same}"));
        self.fetch(b);
        b.at(&same);
    }

    /// The two registers of half factors for eight columns and `half` of a step of `stage`.
    fn restore(&self, b: &mut Builder, stage: &str, column: usize, half: usize) -> [String; 2] {
        let bits = self.format.bits() as usize;
        let factors = &self.columns[column].now;
        std::array::from_fn(|eight| {
            // Eight depths take `bits` bytes.
            let along = (2 * half + eight) * bits;
            let offset = 8 * column * self.row + along % CHUNK;
            let from = b.r();
            b.i(format!(
                "add.u32 {from}, {stage}, {}",
                self.at[along / CHUNK]
            ));
            let (both, high) = (b.r(), b.r());
            b.i(format!("ld.shared.u{} {both}, [{from}+{offset}]", 2 * bits));
            if let Some([one, power]) = &self.exact {
                let (ty, v) = (self.dtype.name(), high);
                if bits == 4 {
                    // Each code to the top of its half's mantissa.
                    let top = if self.dtype == DType::BF16 { 3 } else { 6 };
                    let (spread, mask) = ((1 << top) | (1 << (top + 12)), (15 << top) * 65537);
                    b.i(format!("mul.lo.u32 {v}, {both}, {spread}"));
                    let sixteen = twice(self.dtype, 16.);
                    b.i(format!("lop3.b32 {v}, {v}, {mask}, {sixteen}, 0xEA"));
                } else {
                    // The bytes of a half: a code below, the top of 1,024 above.
                    let above = twice(self.dtype, 1024.) >> 8;
                    b.i(format!("prmt.b32 {v}, {both}, {above}, 0x4140"));
                }
                let [scale, bias] = &factors[..] else {
                    unreachable!()
                };
                b.i(format!("fma.rn.{ty}x2 {v}, {v}, {one}, {power}"));
                b.i(format!("fma.rn.{ty}x2 {v}, {v}, {scale}, {bias}"));
                return v;
            }
            let [scale, biases @ ..] = &factors[..] else {
                unreachable!()
            };
            let values = if biases.is_empty() {
                b.i(format!("shr.u32 {high}, {both}, {bits}"));
                b.i(format!("and.b32 {both}, {both}, {}", (1 << bits) - 1));
                [both, high].map(|code| {
                    let v = b.mx_magnitude(&code, self.format.packing == Packing::Mxfp4);
                    b.i(format!("mul.rn.f32 {v}, {v}, {scale}"));
                    v
                })
            } else {
                // Codes in the mantissa of a power of two are numbers without a conversion,
                // and the bias takes the power back. Four-bit codes need one shift for both.
                b.i(format!(
                    "shl.b32 {high}, {both}, {}",
                    if bits == 4 { 15 } else { 7 }
                ));
                b.i(format!("shl.b32 {both}, {both}, 15"));
                let shifted = [&both, &high];
                let lifts = Self::lifts(self.format).iter().zip(biases).cycle();
                let lifts: Vec<_> = lifts.take(2).collect();
                [0, 1].map(|odd| {
                    let (v, (lift, bias)) = (b.f(), lifts[odd]);
                    let mask = ((1u32 << bits) - 1) << (23 - lift.ilog2());
                    let r = b.r();
                    let power = (*lift as f32).to_bits();
                    // (code & mask) | power
                    b.i(format!(
                        "lop3.b32 {r}, {}, {mask}, {power}, 0xEA",
                        shifted[odd]
                    ));
                    b.i(format!("mov.b32 {v}, {r}"));
                    b.i(format!("fma.rn.f32 {v}, {v}, {scale}, {bias}"));
                    v
                })
            };
            let pair = b.r();
            let [low, high] = values;
            b.i(format!(
                "cvt.rn.{}x2.f32 {pair}, {high}, {low}",
                self.dtype.name()
            ));
            pair
        })
    }
}

/// The bits of `v`, a small power of two, in both halves of a register.
fn twice(dtype: DType, v: f32) -> u32 {
    let bits = v.to_bits();
    let half = match dtype {
        DType::BF16 => bits >> 16,
        _ => (bits >> 16 & 0x8000) | ((bits >> 23 & 0xFF) - 112) << 10,
    };
    half * 65537
}

#[test]
fn blocks_stage_their_operands_once() {
    for dtype in [DType::F16, DType::BF16] {
        for side in [64, 128] {
            let tile = Tile {
                block: [side; 2],
                warp: [side / 2; 2],
                depth: 32,
                steps: 3,
            };
            let code = gemm(dtype, tile, Right::Dense { chunked: true }).ptx;
            // Four steps' chunks appear: two before the loop and one in it.
            let chunks = 2 * side * 64 / CHUNK;
            assert_eq!(code.matches("cp.async.cg").count(), 3 * chunks / 128);
            let products = (side / 32) * (side / 16) * 2;
            assert_eq!(code.matches("mma.sync").count(), products);
            assert_eq!(code.matches("ldmatrix").count(), 2 * (side / 32 * 2));
            let ragged = gemm(dtype, tile, Right::Dense { chunked: false });
            assert!(!ragged.ptx.contains("cp.async"));
            // Threads without a chunk of a low block store nothing.
            let low = Tile::new(dtype, 16, 64, 84);
            let low = gemm(dtype, low, Right::Dense { chunked: false }).ptx;
            let stores = low.lines().filter(|l| l.contains("st.shared"));
            let guarded = stores.clone().filter(|l| l.trim_start().starts_with('@'));
            // Two steps before the loop and one in it, eight elements of x each.
            assert_eq!(guarded.count(), 3 * 8);
            assert!(stores.count() > 3 * 8);
            let turned = gemm(dtype, tile, Right::Transposed).ptx;
            assert_eq!(turned.matches("cp.async.cg").count(), 3 * chunks / 128);
            assert_eq!(turned.matches("mma.sync").count(), products);
            assert!(!turned.contains(".trans"));
        }
    }
    // `NUVEC_PTX_DIR` takes one kernel of each kind for an assembler.
    if let Some(dir) = std::env::var_os("NUVEC_PTX_DIR") {
        let rights = [true, false].map(|chunked| Right::Dense { chunked });
        let mut kernels = vec![super::sgemm::VECTOR.clone()];
        for right in [rights[0], rights[1], Right::Transposed] {
            let (half, full) = (Tile::new(DType::BF16, 64, 64, 1), Tile::exact(64, 64, 84));
            kernels.push(gemm(DType::BF16, half, right));
            kernels.push(super::sgemm::tiled(full, right));
        }
        for k in kernels {
            let path = std::path::Path::new(&dir).join(format!("{}.ptx", k.name));
            std::fs::write(path, k.ptx).unwrap();
        }
    }
    assert_eq!(Tile::new(DType::BF16, 4096, 4096, 84).block, [128, 128]);
    assert_eq!(Tile::new(DType::BF16, 1024, 1024, 84).warp, [64, 32]);
    assert_eq!(Tile::new(DType::BF16, 768, 1024, 84).block, [64, 64]);
    assert_eq!(
        Tile::new(DType::BF16, 4096, 4097, 84).grid(4096, 4097),
        [7, 32, 5]
    );
    assert_eq!(
        Tile::new(DType::BF16, 768, 768, 84).grid(768, 768),
        [6, 12, 2]
    );
    assert_eq!(
        Tile::new(DType::BF16, 256, 300, 84).grid(256, 300),
        [5, 4, 1]
    );
}

#[test]
fn packed_blocks_decode_what_they_multiply() {
    let dir = std::env::var_os("NUVEC_PTX_DIR");
    let shapes = [
        ([16, 128], [16, 32], 64, 3),
        ([32, 128], [32, 32], 64, 3),
        ([64, 64], [64, 16], 32, 3),
        ([64, 128], [64, 32], 64, 3),
        ([128, 128], [128, 32], 64, 2),
    ];
    let formats = super::packed::formats().into_iter();
    for format in formats.filter(|f| matches!(f.bits(), 4 | 8)) {
        for dtype in [DType::F16, DType::BF16] {
            for (block, warp, depth, steps) in shapes {
                let tile = Tile {
                    block,
                    warp,
                    depth,
                    steps,
                };
                let Kernel { name, ptx } = gemm(dtype, tile, Right::Packed(format));
                let halves = depth / 16;
                let products = (warp[0] / 16) * (warp[1] / 8) * halves;
                assert_eq!(ptx.matches("mma.sync").count(), products);
                assert_eq!(ptx.matches("ld.shared.u").count(), warp[1] / 8 * 2 * halves);
                if let Some(dir) = &dir {
                    let path = std::path::Path::new(dir).join(format!("{name}.ptx"));
                    std::fs::write(path, &ptx).unwrap();
                }
            }
        }
    }
}

#[test]
fn packed_products_take_the_cheapest_tile() {
    let block = |m, n, bits| {
        let narrow = super::ptx::tensor_tile(m, n, 84);
        Tile::packed(m, n, bits, narrow, 84).map(|t| (t.block, t.warp))
    };
    // Measured on 84 multiprocessors.
    assert_eq!(block(16, 4096, 4), None);
    assert_eq!(block(64, 1024, 4), None);
    assert_eq!(block(64, 4096, 4), Some(([32, 128], [32, 32])));
    assert_eq!(block(128, 4096, 4), Some(([64, 128], [64, 32])));
    assert_eq!(block(256, 12288, 4), Some(([64, 128], [64, 32])));
    assert_eq!(block(2048, 12288, 4), Some(([128, 128], [128, 32])));
    assert_eq!(block(16, 1024, 8), None);
    assert_eq!(block(16, 4096, 8), Some(([16, 128], [16, 32])));
    // Without narrow tiles, blocks replace single rows.
    let alone = |m| Tile::packed(m, 1024, 4, None, 84);
    assert_eq!(alone(32), None);
    assert!(alone(40).is_some());
}
