//! Online softmax for prefill and single-token decoding.
//! Generate the butterfly reduction at compile time so the module is static.
macro_rules! attention {
    ($d:literal, $stride:literal, [$($i:literal => $offset:literal),+], $($distance:literal),+) => {
        attention!(@emit r#".version 8.0
.target sm_80
.address_size 64

// One warp per query. Lane i owns every 32nd feature from i. The maximum,
// denominator and dot product are identical across the warp.
"#, r#"    mov.u32 blockid, %ctaid.x;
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
"#, "", $d, $stride, [$($i => $offset),+], $($distance),+)
    };
    (@emit $prefix:literal, $schedule:literal, $mode:tt, $d:literal, $stride:literal,
        [$($i:literal => $offset:literal),+], $($distance:literal),+) => {
        concat!(
            $prefix, r#".visible .entry attention(
    .param .u64 dst, .param .u64 queries, .param .u64 keys, .param .u64 vals,
    .param .u32 rows, .param .u32 nq, .param .u32 nk, .param .u32 nh,
    .param .u32 group_size, .param .u32 causal, .param .f32 factor, .param .u32 pitch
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

"#, $schedule, r#"    ld.param.u64 q, [queries];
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
    ld.param.u32 j, [pitch];
    mul.lo.u32 head, head, j;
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

"#, attention!(@start $mode), r#"
again:
    ld.global.f32 k0, [k];
    mul.rn.f32 score, q0, k0;
"#,
            $("    ld.global.f32 k0, [k+", stringify!($offset), "];\n",
              "    fma.rn.f32 score, q", stringify!($i), ", k0, score;\n",)+
            $(
                "    shfl.sync.bfly.b32 tmp, score, ", stringify!($distance), ", 31, ", attention!(@mask $mode), ";\n",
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
    add.u32 j, j, "#, attention!(@step $mode), r#";
    setp.lt.u32 done, j, klen;
    @done bra again;
"#, attention!(@finish $mode, [$($i => $offset),+]),
            r#"    ret;
}
"#
        )
    };
    (@mask split) => { "participants" };
    (@mask $guard:literal) => { "0xffffffff" };
    (@start split) => { r#"
    // Groups can leave the loop independently on an uneven final tile.
    and.b32 j, tid, 24;
    shl.b32 participants, 255, j;
    mov.u32 j, group;
    mul.wide.u32 off, group, 256;
    add.u64 k, k, off;
    add.u64 v, v, off;"# };
    (@start $guard:literal) => { "    mov.u32 j, 0;" };
    (@step split) => { "32" };
    (@step $guard:literal) => { "1" };
    (@finish split, [$($i:literal => $offset:literal),+]) => {
        concat!(
            r#"    // One row per partition: 64 numerators, max, sum, one padding word.
    // The odd row stride keeps the transposed reads in distinct banks.
    mov.u32 addr, partial;
    mad.lo.u32 ptr, group, 268, addr;
    setp.eq.u32 done, lane, 0;
    @done st.shared.f32 [ptr+256], peak;
    @done st.shared.f32 [ptr+260], denom;
    mad.lo.u32 ptr, lane, 4, ptr;
    st.shared.f32 [ptr], a0;
"#,
            $("    st.shared.f32 [ptr+", stringify!($offset), "], a", stringify!($i), ";\n",)+
            r#"    bar.sync 0;

    // Each warp combines 32 partitions for eight output features.
    and.b32 lane, tid, 31;
    shr.u32 group, tid, 5;
    mad.lo.u32 ptr, lane, 268, addr;
    ld.shared.f32 peak, [ptr+256];
    ld.shared.f32 denom, [ptr+260];
    mov.f32 nextpeak, peak;
"#, attention!(@warp "max.NaN.f32", "nextpeak", 16, 8, 4, 2, 1),
            r#"    sub.f32 weight, peak, nextpeak;
    mul.rn.f32 weight, weight, 0f3FB8AA3B;
    ex2.approx.f32 weight, weight;
    mul.rn.f32 denom, denom, weight;
"#, attention!(@warp "add.f32", "denom", 16, 8, 4, 2, 1),
            r#"    mad.lo.u32 ptr, group, 32, ptr;
    // Only lane zero stores. Its original output pointer is at channel zero.
    setp.eq.u32 done, lane, 0;
    mul.wide.u32 off, group, 32;
    add.u64 outptr, outptr, off;
    mov.u32 j, 0;
combine:
    ld.shared.f32 score, [ptr];
    mul.rn.f32 score, score, weight;
"#, attention!(@warp "add.f32", "score", 16, 8, 4, 2, 1),
            r#"    @done div.rn.f32 score, score, denom;
    @done st.global.f32 [outptr], score;
    add.u32 ptr, ptr, 4;
    add.u64 outptr, outptr, 4;
    add.u32 j, j, 1;
    setp.lt.u32 more, j, 8;
    @more bra combine;
"#)
    };
    (@warp $op:literal, $value:literal, $($distance:literal),+) => {
        concat!($("    shfl.sync.bfly.b32 tmp, ", $value, ", ", stringify!($distance), ", 31, 0xffffffff;\n",
                  "    ", $op, " ", $value, ", ", $value, ", tmp;\n",)+)
    };
    (@finish $guard:literal, [$($i:literal => $offset:literal),+]) => {
        concat!(r#"    div.rn.f32 a0, a0, denom;
    "#, $guard, r#"st.global.f32 [outptr], a0;
"#,
            $("    div.rn.f32 a", stringify!($i), ", a", stringify!($i), ", denom;\n",
              "    ", $guard, "st.global.f32 [outptr+", stringify!($offset), "], a", stringify!($i), ";\n",)+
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

/// One 256-thread block per 64-wide query head. Each eight-lane group
/// processes every 32nd key. Requires exactly one query and at least 32 keys.
pub const ATTENTION64_DECODE: &str = attention!(@emit r#".version 8.0
.target sm_80
.address_size 64
"#, r#"    .shared .align 4 .b8 partial[8576];
    .reg .b32 group, addr, ptr, participants;
    .reg .pred more;
    mov.u32 tid, %tid.x;
    mov.u32 row, %ctaid.x;
    mov.u32 head, row;
    mov.u32 qlen, 1;
    ld.param.u32 klen, [nk];
    ld.param.f32 scale, [factor];
    shr.u32 group, tid, 3;
    and.b32 lane, tid, 7;
"#, split, 64, 8192, [1=>32,2=>64,3=>96,4=>128,5=>160,6=>192,7=>224], 4, 2, 1);

/// Four queries per warp. Launch 128 threads per 16-query tile of each head.
/// Tail groups read query zero to participate in shuffles but never store.
pub const ATTENTION64_GROUPED: &str = attention!(@emit r#".version 8.0
.target sm_86
.address_size 64

// One block per 16 queries of a head. Each eight-lane group owns a query.
"#, r#"    .reg .pred valid;
    .reg .b32 tiles, tile, group;
    mov.u32 blockid, %ctaid.x;
    mov.u32 tid, %tid.x;
    ld.param.u32 qlen, [nq];
    ld.param.u32 klen, [nk];
    ld.param.f32 scale, [factor];
    add.u32 tiles, qlen, 15;
    shr.u32 tiles, tiles, 4;
    div.u32 head, blockid, tiles;
    rem.u32 tile, blockid, tiles;
    shr.u32 group, tid, 3;
    and.b32 lane, tid, 7;
    mad.lo.u32 pos, tile, 16, group;
    setp.lt.u32 valid, pos, qlen;
    selp.u32 pos, pos, 0, valid;
    mad.lo.u32 row, head, qlen, pos;
"#, "@valid ", 64, 256, [1=>32,2=>64,3=>96,4=>128,5=>160,6=>192,7=>224], 4, 2, 1);

#[test]
fn grouped_tail_guards_every_store() {
    assert_eq!(ATTENTION64_GROUPED.matches("shfl.sync.bfly").count(), 3);
    assert_eq!(ATTENTION64_GROUPED.matches("st.global").count(), 8);
    assert_eq!(ATTENTION64_GROUPED.matches("@valid st.global").count(), 8);
}

#[test]
fn butterfly_covers_all_lanes() {
    for (width, code) in [(64, ATTENTION64), (128, ATTENTION128), (256, ATTENTION256)] {
        assert_eq!(code.matches("shfl.sync.bfly").count(), 5);
        assert_eq!(code.matches("st.global.f32").count(), width / 32);
        assert!(!code.contains("bar.sync"));
    }
}
