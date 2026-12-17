//! One warp computes one query, with 2, 4 or 8 features per lane.
//! Generate the butterfly reduction at compile time so the module is static.
macro_rules! attention {
    ($d:literal, $stride:literal, [$($i:literal => $offset:literal),+], $($distance:literal),+) => {
        concat!(
            r#".version 8.0
.target sm_80
.address_size 64

// One warp per query. Lane i owns every 32nd feature from i. The maximum,
// denominator and dot product are identical across the warp.
.visible .entry attention(
    .param .u64 dst, .param .u64 queries, .param .u64 keys, .param .u64 vals,
    .param .u32 rows, .param .u32 nq, .param .u32 nk, .param .u32 nh,
    .param .u32 group_size, .param .u32 causal, .param .f32 factor
)
{
    .reg .b64 q, k, v, outptr, off;
    .reg .b32 row, lane, tid, blocksize, blockid, limit, head, qlen, klen, j, heads, batch, h, pos, dstrow;
    .reg .b32 ratio, masked, prefix;
    .reg .pred done;
    .reg .f32 q0, k0, v0, a0, score, tmp, scale;
"#,
            $("    .reg .f32 q", stringify!($i), ", a", stringify!($i), ";\n",)+
            r#"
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
    mad.lo.u32 dstrow, dstrow, "#, stringify!($d), r#", lane;
    mul.wide.u32 off, dstrow, 4;
    add.u64 outptr, outptr, off;
    mad.lo.u32 row, row, "#, stringify!($d), r#", lane;
    mul.wide.u32 off, row, 4;
    add.u64 q, q, off;
    // Contiguous query groups share one KV head, also across batch boundaries.
    ld.param.u32 ratio, [group_size];
    div.u32 head, head, ratio;
    mul.lo.u32 head, head, klen;
    mad.lo.u32 head, head, "#, stringify!($d), r#", lane;
    mul.wide.u32 off, head, 4;
    add.u64 k, k, off;
    add.u64 v, v, off;

    ld.global.f32 q0, [q];
    // Address with the full key length before shortening the causal loop.
    ld.param.u32 masked, [causal];
    sub.u32 prefix, klen, qlen;
    add.u32 prefix, prefix, pos;
    add.u32 prefix, prefix, 1;
    setp.ne.u32 done, masked, 0;
    selp.u32 klen, prefix, klen, done;
"#,
            $("    ld.global.f32 q", stringify!($i), ", [q+", stringify!($offset), "];\n",
              "    mov.f32 a", stringify!($i), ", 0f00000000;\n",)+
            r#"
    mov.f32 peak, 0fFF800000;
    mov.f32 denom, 0f00000000;
    mov.f32 a0, 0f00000000;

    mov.u32 j, 0;
again:
    ld.global.f32 k0, [k];
    mul.rn.f32 score, q0, k0;
"#,
            $("    ld.global.f32 k0, [k+", stringify!($offset), "];\n",
              "    fma.rn.f32 score, q", stringify!($i), ", k0, score;\n",)+
            $(
                "    shfl.sync.bfly.b32 tmp, score, ", stringify!($distance), ", 31, 0xffffffff;\n",
                "    add.f32 score, score, tmp;\n",
            )+
            r#"    mul.rn.f32 score, score, scale;

    // Rescale the previous sum and the value accumulators to the new maximum.
    max.NaN.f32 nextpeak, peak, score;
    sub.f32 prior, peak, nextpeak;
    sub.f32 weight, score, nextpeak;
    mul.rn.f32 prior, prior, 0f3FB8AA3B;
    mul.rn.f32 weight, weight, 0f3FB8AA3B;
    ex2.approx.f32 prior, prior;
    ex2.approx.f32 weight, weight;
    fma.rn.f32 denom, denom, prior, weight;
    mul.rn.f32 a0, a0, prior;
    ld.global.f32 v0, [v];
    fma.rn.f32 a0, v0, weight, a0;
"#,
            $("    ld.global.f32 v0, [v+", stringify!($offset), "];\n",
              "    mul.rn.f32 a", stringify!($i), ", a", stringify!($i), ", prior;\n",
              "    fma.rn.f32 a", stringify!($i), ", v0, weight, a", stringify!($i), ";\n",)+
            r#"    mov.f32 peak, nextpeak;
    add.u64 k, k, "#, stringify!($stride), r#";
    add.u64 v, v, "#, stringify!($stride), r#";
    add.u32 j, j, 1;
    setp.lt.u32 done, j, klen;
    @done bra again;
    div.rn.f32 a0, a0, denom;
    st.global.f32 [outptr], a0;
"#,
            $("    div.rn.f32 a", stringify!($i), ", a", stringify!($i), ", denom;\n",
              "    st.global.f32 [outptr+", stringify!($offset), "], a", stringify!($i), ";\n",)+
            r#"    ret;
}
"#
        )
    };
}

/// Online softmax attention for 64-wide heads. Launch whole warps only.
pub const ATTENTION64: &str = attention!(64, 256, [1=>128], 16, 8, 4, 2, 1);
/// Online softmax attention for 128-wide heads.
pub const ATTENTION128: &str = attention!(128, 512, [1=>128,2=>256,3=>384], 16, 8, 4, 2, 1);
/// Online softmax attention for 256-wide heads.
pub const ATTENTION256: &str =
    attention!(256, 1024, [1=>128,2=>256,3=>384,4=>512,5=>640,6=>768,7=>896], 16, 8, 4, 2, 1);

#[test]
fn butterfly_covers_all_lanes() {
    for (width, code) in [(64, ATTENTION64), (128, ATTENTION128), (256, ATTENTION256)] {
        assert_eq!(code.matches("shfl.sync.bfly").count(), 5);
        assert_eq!(code.matches("st.global.f32").count(), width / 32);
        assert!(!code.contains("bar.sync"));
    }
}
