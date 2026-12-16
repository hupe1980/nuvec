//! One warp computes one query, with two features per lane.
//! Generate the butterfly reduction at compile time so the module is static.
macro_rules! attention {
    ($($distance:literal),+) => {
        concat!(
            r#".version 8.0
.target sm_80
.address_size 64

// One warp per query. Lane i owns features i and i+32. The maximum,
// denominator and dot product are identical across the warp.
.visible .entry attention64(
    .param .u64 dst, .param .u64 queries, .param .u64 keys, .param .u64 vals,
    .param .u32 rows, .param .u32 nq, .param .u32 nk, .param .u32 nh, .param .f32 factor
)
{
    .reg .b64 q, k, v, outptr, off;
    .reg .b32 row, lane, tid, blocksize, blockid, limit, head, qlen, klen, j, heads, batch, h, pos, dstrow;
    .reg .pred done;
    .reg .f32 q0, q1, k0, k1, v0, v1, a0, a1, score, tmp, scale;
    .reg .f32 peak, nextpeak, denom, prior, weight;

    mov.u32 blockid, %ctaid.x;
    mov.u32 blocksize, %ntid.x;
    mov.u32 tid, %tid.x;
    mad.lo.u32 row, blockid, blocksize, tid;
    shr.u32 row, row, 5;
    ld.param.u32 limit, [rows];
    setp.ge.u32 done, row, limit;
    @done ret;

    and.b32 lane, tid, 31;
    ld.param.u32 qlen, [nq];
    ld.param.u32 klen, [nk];
    ld.param.f32 scale, [factor];
    div.u32 head, row, qlen;
    ld.param.u64 q, [queries];
    ld.param.u64 k, [keys];
    ld.param.u64 v, [vals];
    ld.param.u64 outptr, [dst];
    // Tiled attention exposes [B,H,L,D] with physical order [B,L,H,D].
    ld.param.u32 heads, [nh];
    div.u32 batch, head, heads;
    rem.u32 h, head, heads;
    rem.u32 pos, row, qlen;
    mad.lo.u32 dstrow, batch, qlen, pos;
    mad.lo.u32 dstrow, dstrow, heads, h;
    mad.lo.u32 dstrow, dstrow, 64, lane;
    mul.wide.u32 off, dstrow, 4;
    add.u64 outptr, outptr, off;
    mad.lo.u32 row, row, 64, lane;
    mul.wide.u32 off, row, 4;
    add.u64 q, q, off;
    mul.lo.u32 head, head, klen;
    mad.lo.u32 head, head, 64, lane;
    mul.wide.u32 off, head, 4;
    add.u64 k, k, off;
    add.u64 v, v, off;

    ld.global.f32 q0, [q];
    ld.global.f32 q1, [q+128];
    mov.f32 peak, 0fFF800000;
    mov.f32 denom, 0f00000000;
    mov.f32 a0, 0f00000000;
    mov.f32 a1, 0f00000000;
    mov.u32 j, 0;
again:
    ld.global.f32 k0, [k];
    ld.global.f32 k1, [k+128];
    ld.global.f32 v0, [v];
    ld.global.f32 v1, [v+128];
    mul.rn.f32 score, q0, k0;
    fma.rn.f32 score, q1, k1, score;
"#,
            $(
                "    shfl.sync.bfly.b32 tmp, score, ", stringify!($distance), ", 31, 0xffffffff;\n",
                "    add.f32 score, score, tmp;\n",
            )+
            r#"    mul.rn.f32 score, score, scale;

    // Rescale the previous sum and both value accumulators to the new maximum.
    max.NaN.f32 nextpeak, peak, score;
    sub.f32 prior, peak, nextpeak;
    sub.f32 weight, score, nextpeak;
    mul.rn.f32 prior, prior, 0f3FB8AA3B;
    mul.rn.f32 weight, weight, 0f3FB8AA3B;
    ex2.approx.f32 prior, prior;
    ex2.approx.f32 weight, weight;
    fma.rn.f32 denom, denom, prior, weight;
    mul.rn.f32 a0, a0, prior;
    mul.rn.f32 a1, a1, prior;
    fma.rn.f32 a0, v0, weight, a0;
    fma.rn.f32 a1, v1, weight, a1;
    mov.f32 peak, nextpeak;
    add.u64 k, k, 256;
    add.u64 v, v, 256;
    add.u32 j, j, 1;
    setp.lt.u32 done, j, klen;
    @done bra again;
    div.rn.f32 a0, a0, denom;
    div.rn.f32 a1, a1, denom;
    st.global.f32 [outptr], a0;
    st.global.f32 [outptr+128], a1;
    ret;
}
"#
        )
    };
}

/// Online softmax attention for 64-wide heads. Launch whole warps only.
pub const ATTENTION64: &str = attention!(16, 8, 4, 2, 1);

#[test]
fn butterfly_covers_all_lanes() {
    assert_eq!(ATTENTION64.matches("shfl.sync.bfly").count(), 5);
    assert!(!ATTENTION64.contains("bar.sync"));
}
