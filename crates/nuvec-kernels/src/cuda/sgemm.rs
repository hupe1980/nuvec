//! Row-major f32 products. The complete kernel uses a 64 × 64 tile.
//! Small batches use one warp per row and group of 32 columns. Tiled kernels assign
//! each thread one 4 × 4 patch in a 32-row tile or two patches 32 rows apart in a full tile.
use std::fmt::Write;
use std::sync::LazyLock;

use super::ptx::Kernel;

/// Threads per block. The PTX register and shared-memory layout requires this exact count.
pub const THREADS: u32 = 128;

/// The guarded kernel stages two 256-element tiles with one load per thread per tile.
pub const GUARDED_THREADS: u32 = 256;

/// The array ABI bounds each matrix to i32::MAX elements. The PTX widens
/// flat indices before converting them to byte addresses.
pub fn guarded_blocks(m: usize, n: usize, k: usize) -> Option<u32> {
    if [m, n, k].contains(&0)
        || [(m, k), (k, n), (m, n)]
            .iter()
            .any(|&(r, c)| r > i32::MAX as usize / c)
    {
        return None;
    }
    Some((m.div_ceil(32) * n.div_ceil(32)) as u32)
}

/// Guarded matrix product for partial tiles and other supported architectures.
pub static GUARDED: LazyLock<Kernel> = LazyLock::new(|| Kernel {
    name: "nuvec_guarded_sgemm".into(),
    ptx: include_str!("guarded.ptx").into(),
});

/// Grid X counts groups of 32 columns. Grid Y selects independent rows.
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
    .param .u32 cols, .param .u32 depth, .param .u32 rows
)
.reqntid 32, 1, 1
{{
    .reg .u32 col, k, n, idx, row;
    .reg .u64 x, y, z, offset;
    .reg .pred more;
    .reg .f32 a<32>, b<32>, c;
    ld.param.u32 n, [cols];
    ld.param.u32 k, [depth];
    ld.param.u64 x, [a_ptr];
    ld.param.u64 y, [b_ptr];
    ld.param.u64 z, [out_ptr];
    mov.u32 row, %ctaid.y;
    mul.lo.u32 idx, row, k;
    mul.wide.u32 offset, idx, 4;
    add.u64 x, x, offset;
    mul.lo.u32 idx, row, n;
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
    // Issue independent loads first, then accumulate in the guarded kernel's order.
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

/// Grid size for complete tiles. Byte offsets within each matrix fit in u32.
/// Short, deep projections can also qualify for [`row_blocks`].
pub fn blocks(m: usize, n: usize, k: usize, cc: (u32, u32)) -> Option<u32> {
    if cc != (8, 6)
        || m == 0
        || n == 0
        || k == 0
        || !m.is_multiple_of(64)
        || !n.is_multiple_of(64)
        || !k.is_multiple_of(8)
        || [(m, k), (k, n), (m, n)]
            .iter()
            .any(|&(r, c)| r > u32::MAX as usize / 4 / c)
    {
        return None;
    }
    Some(((m / 64) * (n / 64)) as u32)
}

/// Tall products with a partial final tile. Each store group owns four rows.
/// Check the rounded extent too, since inactive threads compute output addresses.
pub fn tall_blocks(m: usize, n: usize, k: usize, cc: (u32, u32)) -> Option<u32> {
    if m < 1024 || n < 1024 || k < 1024 || !m.is_multiple_of(4) || m.is_multiple_of(64) {
        return None;
    }
    blocks(m.checked_next_multiple_of(64)?, n, k, cc)
}

/// Threads per block in a 32 × 32 tile.
pub const ROW_THREADS: u32 = 64;

/// Short, deep projections with complete four-row output groups. Keep the
/// complete-tile path for multiples of 64 and the general path for other tails.
pub fn row_blocks(m: usize, n: usize, k: usize, cc: (u32, u32)) -> Option<u32> {
    if !matches!(cc, (8, 6) | (8, 9))
        || !(32..=256).contains(&m)
        || m.is_multiple_of(64)
        || !m.is_multiple_of(4)
        || n < 512
        || !n.is_multiple_of(32)
        || k < 1024
        || !k.is_multiple_of(8)
        || [(m, k), (k, n), (m, n)]
            .iter()
            .any(|&(r, c)| r > u32::MAX as usize / 4 / c)
    {
        return None;
    }
    Some((m.div_ceil(32) * (n / 32)) as u32)
}

/// Complete 64 × 64 tiles.
pub static KERNEL: LazyLock<Kernel> = LazyLock::new(|| generate(64, false));

/// Vectorized 32 × 32 tiles with a row tail.
pub static ROW_KERNEL: LazyLock<Kernel> = LazyLock::new(|| generate(32, true));

/// Full-width tiles with guarded four-row stores in both halves.
pub static TALL_KERNEL: LazyLock<Kernel> = LazyLock::new(|| generate(64, true));

// A is transposed into shared storage with four words of padding per row.
// B stays in row order. Each thread stages a vector of four from each matrix.
fn generate(width: usize, tail: bool) -> Kernel {
    let (name, threads, shift, rows) = match (width, tail) {
        (32, true) => ("nuvec_row_sgemm", ROW_THREADS, 5, 4),
        (64, true) => ("nuvec_tall_sgemm", THREADS, 6, 8),
        (64, false) => ("nuvec_sgemm", THREADS, 6, 8),
        _ => unreachable!(),
    };
    let a_stride = (width + 4) * 4;
    let b_stride = width * 4;
    let a_bytes = 8 * a_stride;
    let shared = a_bytes + 8 * b_stride;
    let group_shift = shift - 2;
    let mask = width / 4 - 1;
    let half_a = 4 * a_stride;
    // Clamp only the staged source. All lanes must reach both barriers.
    let clamp = if tail {
        "ld.param.u32 m, [rows];\n    sub.u32 m, m, 1;\n    min.u32 u, u, m;"
    } else {
        ""
    };
    let mut s = format!(
        r#".version 8.0
.target sm_80
.address_size 64

.visible .entry {name}(
    .param .u64 out_ptr, .param .u64 a_ptr, .param .u64 b_ptr,
    .param .u32 cols, .param .u32 depth, .param .u32 rows
)
.reqntid {threads}, 1, 1
{{
    .shared .align 16 .b8 tiles[{shared}];
    .reg .u32 tid, bid, m, n, k, row, col, ty, tx, u, v, pitch, step, left;
    .reg .u32 sa, sb, ra, rb;
    .reg .u64 x, y, z, off;
    .reg .pred more;
    .reg .f32 va<4>, vb<4>, a<8>, b<4>, c<32>;
    ld.param.u64 x, [a_ptr];
    ld.param.u64 y, [b_ptr];
    ld.param.u64 z, [out_ptr];
    ld.param.u32 n, [cols];
    ld.param.u32 k, [depth];
    mov.u32 tid, %tid.x;
    mov.u32 bid, %ctaid.x;
    shr.u32 u, n, {shift};
    div.u32 row, bid, u;
    rem.u32 col, bid, u;
    shl.b32 row, row, {shift};
    shl.b32 col, col, {shift};
    shr.u32 ty, tid, {group_shift};
    and.b32 tx, tid, {mask};
    shl.b32 pitch, n, 2;
    shl.b32 step, pitch, 3;
    shr.u32 left, k, 3;

    // A loads one vector per thread at [row + tid/2, (tid%2)*4].
    shr.u32 u, tid, 1;
    and.b32 v, tid, 1;
    mul.lo.u32 sa, v, {half_a};
    mad.lo.u32 sa, u, 4, sa;
    add.u32 u, u, row;
    {clamp}
    shl.b32 v, v, 2;
    mad.lo.u32 u, u, k, v;
    mul.wide.u32 off, u, 4;
    add.u64 x, x, off;

    // B and C use the same group of four adjacent columns.
    mad.lo.u32 col, tx, 4, col;
    mad.lo.u32 u, ty, n, col;
    mul.wide.u32 off, u, 4;
    add.u64 y, y, off;
    mad.lo.u32 row, ty, 4, row;
    mad.lo.u32 u, row, n, col;
    mul.wide.u32 off, u, 4;
    add.u64 z, z, off;
    mov.u32 u, tiles;
    add.u32 sa, sa, u;
    mad.lo.u32 ra, ty, 16, u;
    add.u32 u, u, {a_bytes};
    mad.lo.u32 sb, tid, 16, u;
    mad.lo.u32 rb, tx, 16, u;
"#,
    );
    for i in 0..rows * 4 {
        writeln!(s, "    mov.f32 c{i}, 0f00000000;").unwrap();
    }
    write!(
        s,
        r#"
    ld.global.v4.f32 {{va0,va1,va2,va3}}, [x];
    ld.global.v4.f32 {{vb0,vb1,vb2,vb3}}, [y];
LOOP:
    st.shared.f32 [sa], va0;
    st.shared.f32 [sa+{a_stride}], va1;
    st.shared.f32 [sa+{}], va2;
    st.shared.f32 [sa+{}], va3;
    st.shared.v4.f32 [sb], {{vb0,vb1,vb2,vb3}};
    bar.sync 0;

    // Fetch the next pair while this tile is consumed. Never read past K.
    add.u64 x, x, 32;
    cvt.u64.u32 off, step;
    add.u64 y, y, off;
    sub.u32 left, left, 1;
    setp.ne.u32 more, left, 0;
    @more ld.global.v4.f32 {{va0,va1,va2,va3}}, [x];
    @more ld.global.v4.f32 {{vb0,vb1,vb2,vb3}}, [y];

"#,
        2 * a_stride,
        3 * a_stride
    )
    .unwrap();
    for p in 0..8 {
        writeln!(
            s,
            "    ld.shared.v4.f32 {{a0,a1,a2,a3}}, [ra+{}];",
            a_stride * p
        )
        .unwrap();
        if rows == 8 {
            writeln!(
                s,
                "    ld.shared.v4.f32 {{a4,a5,a6,a7}}, [ra+{}];",
                a_stride * p + 128
            )
            .unwrap();
        }
        writeln!(
            s,
            "    ld.shared.v4.f32 {{b0,b1,b2,b3}}, [rb+{}];",
            b_stride * p
        )
        .unwrap();
        for i in 0..rows {
            for j in 0..4 {
                let dst = 4 * i + j;
                writeln!(s, "    fma.rn.f32 c{dst}, a{i}, b{j}, c{dst};").unwrap();
            }
        }
    }
    s.push_str(
        r#"
    bar.sync 0;
    @more bra LOOP;
    cvt.u64.u32 off, pitch;
"#,
    );
    if tail {
        // m holds the last valid row. Every output group has four valid
        // rows or none. No thread exits until the final barrier has passed.
        s.push_str("    setp.gt.u32 more, row, m;\n    @more ret;\n");
    }
    for i in 0..rows {
        // The second patch begins at row 32, following row 3.
        if i == 4 {
            if tail {
                s.push_str(
                    "    add.u32 row, row, 32;\n    setp.gt.u32 more, row, m;\n    @more ret;\n",
                );
            }
            s.push_str("    mul.wide.u32 off, pitch, 29;\n    add.u64 z, z, off;\n    cvt.u64.u32 off, pitch;\n");
        } else if i != 0 {
            s.push_str("    add.u64 z, z, off;\n");
        }
        let c = i * 4;
        writeln!(
            s,
            "    st.global.v4.f32 [z], {{c{},c{},c{},c{}}};",
            c,
            c + 1,
            c + 2,
            c + 3
        )
        .unwrap();
    }
    s.push_str("    ret;\n}\n");
    Kernel {
        name: name.into(),
        ptx: s,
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
    fn guarded_grid_counts_partial_tiles() {
        assert_eq!(guarded_blocks(1, 1, 1), Some(1));
        assert_eq!(guarded_blocks(32, 32, 8), Some(1));
        assert_eq!(guarded_blocks(65, 33, 7), Some(6));
        assert_eq!(guarded_blocks(1, 1, i32::MAX as usize), Some(1));
        for dims in [
            (0, 1, 1),
            (1, 0, 1),
            (1, 1, 0),
            (usize::MAX, 1, 1),
            (1, usize::MAX, 1),
            (1, 1, usize::MAX),
            (65536, 65536, 1),
            (1, 65536, 65536),
            (65536, 1, 65536),
        ] {
            assert_eq!(guarded_blocks(dims.0, dims.1, dims.2), None);
        }
    }

    #[test]
    fn only_complete_addressable_tiles() {
        let cc = (8, 6);
        assert_eq!(blocks(4096, 256, 1024, cc), Some(256));
        for (m, n, k) in [
            (0, 64, 8),
            (64, 0, 8),
            (64, 64, 0),
            (63, 64, 8),
            (64, 65, 8),
            (64, 64, 9),
            (1 << 24, 64, 8),
            (64, 64, 1 << 24),
        ] {
            assert_eq!(blocks(m, n, k, cc), None);
        }
        assert_eq!(blocks(64, 64, 8, (9, 0)), None);
        assert_eq!(KERNEL.ptx.matches("fma.rn.f32").count(), 256);
    }

    #[test]
    fn tall_tiles_cover_only_four_row_groups() {
        let cc = (8, 6);
        for m in (1025..1088).chain([1500]) {
            assert_eq!(
                tall_blocks(m, 1280, 1280, cc),
                (m % 4 == 0).then_some((m.div_ceil(64) * 20) as u32)
            );
        }
        for (m, n, k) in [
            (0, 1280, 1280),
            (1024, 1280, 1280),
            (1500, 1290, 1280),
            (1500, 1280, 1281),
            (1500, 512, 1280),
            (1500, 1280, 512),
            (usize::MAX - 3, 1280, 1280),
            (1 << 22, 1280, 1280),
        ] {
            assert_eq!(tall_blocks(m, n, k, cc), None);
        }
        assert_eq!(tall_blocks(1500, 1280, 1280, (8, 9)), None);
        let ptx = &TALL_KERNEL.ptx;
        assert_eq!(ptx.matches("bar.sync").count(), 2);
        assert_eq!(ptx.matches("@more ret;").count(), 2);
        assert!(ptx.rfind("bar.sync").unwrap() < ptx.find("@more ret;").unwrap());
    }

    #[test]
    fn square_encoder_projections_keep_tail_guards() {
        for cc in [(8, 6), (8, 9)] {
            assert_eq!(row_blocks(212, 768, 768, cc), None);
            for m in [0, 31, 64, 192, 211, 213, 256, 260, usize::MAX] {
                assert_eq!(row_blocks(m, 768, 768, cc), None);
            }
            for (n, k) in [
                (0, 768),
                (768, 0),
                (768, 760),
                (736, 768),
                (3072, 768),
                (768, usize::MAX),
            ] {
                assert_eq!(row_blocks(212, n, k, cc), None);
            }
        }
        assert_eq!(row_blocks(212, 768, 768, (9, 0)), None);
    }

    #[test]
    fn row_tiles_require_aligned_bounded_projections() {
        for cc in [(8, 6), (8, 9)] {
            for m in [40, 168, 208] {
                assert_eq!(
                    row_blocks(m, 768, 3072, cc),
                    Some(m.div_ceil(32) as u32 * 24)
                );
            }
            for dims in [
                (0, 768, 3072),
                (39, 768, 3072),
                (208, 767, 3072),
                (208, 768, 3071),
                (208, 768, 48),
                (208, 32, 3072),
                (64, 768, 3072),
                (260, 768, 3072),
                (208, 1 << 20, 1 << 10),
                (usize::MAX, 768, 3072),
            ] {
                assert_eq!(row_blocks(dims.0, dims.1, dims.2, cc), None);
            }
        }
        assert_eq!(row_blocks(208, 768, 3072, (9, 0)), None);
        assert_eq!(ROW_KERNEL.ptx.matches("fma.rn.f32").count(), 128);
        assert_eq!(ROW_KERNEL.ptx.matches("bar.sync").count(), 2);
    }
}
