// SPDX-License-Identifier: MIT OR Apache-2.0
#include "steel_gemm.h"

// Exactly one aligned 64x64x16 Steel tile per group. Both storage types use
// the same 8 contiguous elements per thread, 4-byte shared tile and FP32 MMA.
template <typename T>
METAL_FUNC void load8(const device T* src, threadgroup float* dst) {
    const device vec<T, 4>* v = reinterpret_cast<const device vec<T, 4>*>(src);
    threadgroup float4* w = reinterpret_cast<threadgroup float4*>(dst);
    w[0] = float4(v[0]);
    w[1] = float4(v[1]);
}

template <typename A, typename B, int OP>
kernel void product(const device A* a [[buffer(0)]], const device B* b [[buffer(1)]],
                    device float* out [[buffer(2)]], uint3 group [[threadgroup_position_in_grid]],
                    ushort lane [[thread_index_in_simdgroup]], ushort simd [[simdgroup_index_in_threadgroup]]) {
    constexpr bool ta = OP == 2, tb = OP == 0;
    constexpr int n = tb ? 1024 : 64, k = tb ? 64 : 1024;
    constexpr int ac = ta ? 64 : 16, bc = tb ? 16 : 64;
    using Gemm = mlx::steel::GEMMKernel<float, float, 64, 64, 16, 2, 2, ta, tb, true, true>;
    threadgroup float as[Gemm::tgp_mem_size_a], bs[Gemm::tgp_mem_size_b];
    typename Gemm::mma_t mma(simd, lane);
    const uint t = simd * 32 + lane;
    // Q/K include the 2048-row backing stride. K is shared by adjacent Q heads.
    a += group.z * (OP == 0 ? 2048 * 64 : 1024 * 1024);
    b += (OP == 2 ? group.z : group.z / 2) * 2048 * 64;
    out += group.z * 1024 * n + group.y * 64 * n + group.x * 64;
    a += group.y * 64 * (ta ? 1 : k);
    b += group.x * 64 * (tb ? k : 1);
    const uint ar = t * 8 / ac, aj = t * 8 % ac;
    const uint br = t * 8 / bc, bj = t * 8 % bc;
    for (int step = 0; step < k; step += 16) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        load8(a + ar * (ta ? 1024 : k) + aj, as + ar * (ac + 4) + aj);
        load8(b + br * (tb ? k : n) + bj, bs + br * (bc + 4) + bj);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mma.mma(as, bs);
        a += ta ? 16 * 1024 : 16;
        b += tb ? 16 : 16 * n;
    }
    mma.store_result(out, n);
}

#define PRODUCT(NAME, A, B, OP) template [[host_name(#NAME)]] [[kernel]] decltype(product<A,B,OP>) product<A,B,OP>;
PRODUCT(score_wide, float, float, 0)
PRODUCT(score_compact, half, half, 0)
PRODUCT(dq_wide, float, float, 1)
PRODUCT(dq_compact, float, half, 1)
PRODUCT(dk_wide, float, float, 2)
PRODUCT(dk_compact, float, half, 2)
