// SPDX-License-Identifier: MIT
//
// Softmax over the last axis (single-row and looped kernels), ported from MLX v0.32.4
// (mlx/backend/metal/kernels/softmax.h) into `mlx::softmax`. Instantiated as MLX's: each type
// accumulating in itself, and float16 and bfloat16 also in float (`softmax_precise_*`, MLX's
// `precise`); the causal variants accumulate in float.
//
// Copyright © 2023-2026 Apple Inc. Licensed under the MIT License:
// https://github.com/ml-explore/mlx/blob/main/LICENSE

#include "fast.h"

constant bool row_in_place [[function_constant(451)]];
constant bool row_has_input = !is_function_constant_defined(row_in_place) || !row_in_place;

namespace mlx {
namespace softmax {

// MLX's bfloat16 SIMD reductions (`bf16_math.h`): through float, rounded back.
inline bfloat16_t simd_max(bfloat16_t x) {
  return static_cast<bfloat16_t>(metal::simd_max(static_cast<float>(x)));
}
inline bfloat16_t simd_sum(bfloat16_t x) {
  return static_cast<bfloat16_t>(metal::simd_sum(static_cast<float>(x)));
}
using metal::simd_max;
using metal::simd_sum;

template <typename T>
inline T softmax_exp(T x) {
  // Softmax doesn't need high precision exponential cause x is gonna be in
  // (-oo, 0] anyway and subsequently it will be divided by sum(exp(x_i)).
  return fast::exp(x);
}

// MLX's bfloat16 `fast::exp` (`bf16_math.h`): through float, rounded back.
template <>
inline bfloat16_t softmax_exp(bfloat16_t x) {
  return static_cast<bfloat16_t>(fast::exp(static_cast<float>(x)));
}

// nuvec: with CAUSAL, row `r` (of `tile_rows` per block, the last query of each block
// seeing the last column) reads columns past `r % tile_rows + axis_size - tile_rows` as T's
// lowest finite value: the masked composition's scores, without the separate mask pass.
template <typename T, typename AccT = T, int N_READS = SOFTMAX_N_READS, bool CAUSAL = false>
[[kernel]] void softmax_single_row(
    const device T* in [[buffer(0), function_constant(row_has_input)]],
    device T* out [[buffer(1)]],
    constant int& axis_size [[buffer(2)]],
    constant int& tile_rows [[buffer(3)]],
    uint gid [[threadgroup_position_in_grid]],
    uint _lid [[thread_position_in_threadgroup]],
    uint simd_lane_id [[thread_index_in_simdgroup]],
    uint simd_group_id [[simdgroup_index_in_threadgroup]]) {
  if (is_function_constant_defined(row_in_place) && row_in_place) in = out;
  int lid = _lid;

  constexpr int SIMD_SIZE = 32;

  threadgroup AccT local_max[SIMD_SIZE];
  threadgroup AccT local_normalizer[SIMD_SIZE];

  AccT ld[N_READS];

  in += gid * size_t(axis_size) + lid * N_READS;
  if (lid * N_READS + N_READS <= axis_size) {
    for (int i = 0; i < N_READS; i++) {
      ld[i] = AccT(in[i]);
    }
  } else {
    for (int i = 0; i < N_READS; i++) {
      ld[i] =
          ((lid * N_READS + i) < axis_size) ? AccT(in[i]) : Limits<AccT>::min;
    }
  }
  if (CAUSAL) {
    int last = int(gid % uint(tile_rows)) + axis_size - tile_rows;
    for (int i = 0; i < N_READS; i++) {
      int col = lid * N_READS + i;
      if (col > last && col < axis_size) {
        ld[i] = AccT(Limits<T>::finite_min);
      }
    }
  }
  if (simd_group_id == 0) {
    local_max[simd_lane_id] = Limits<AccT>::min;
    local_normalizer[simd_lane_id] = 0;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Get the max
  AccT maxval = Limits<AccT>::finite_min;
  for (int i = 0; i < N_READS; i++) {
    maxval = (maxval < ld[i]) ? ld[i] : maxval;
  }
  maxval = simd_max(maxval);
  if (simd_lane_id == 0) {
    local_max[simd_group_id] = maxval;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (simd_group_id == 0) {
    maxval = simd_max(local_max[simd_lane_id]);
    if (simd_lane_id == 0) {
      local_max[0] = maxval;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  maxval = local_max[0];

  // Compute exp(x_i - maxval) and store the partial sums in local_normalizer
  AccT normalizer = 0;
  for (int i = 0; i < N_READS; i++) {
    AccT exp_x = softmax_exp(ld[i] - maxval);
    ld[i] = exp_x;
    normalizer += exp_x;
  }
  normalizer = simd_sum(normalizer);
  if (simd_lane_id == 0) {
    local_normalizer[simd_group_id] = normalizer;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (simd_group_id == 0) {
    normalizer = simd_sum(local_normalizer[simd_lane_id]);
    if (simd_lane_id == 0) {
      local_normalizer[0] = normalizer;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  normalizer = 1 / local_normalizer[0];

  // Normalize and write to the output
  out += gid * size_t(axis_size) + lid * N_READS;
  if (lid * N_READS + N_READS <= axis_size) {
    for (int i = 0; i < N_READS; i++) {
      out[i] = T(ld[i] * normalizer);
    }
  } else {
    for (int i = 0; i < N_READS; i++) {
      if ((lid * N_READS + i) < axis_size) {
        out[i] = T(ld[i] * normalizer);
      }
    }
  }
}

template <typename T, typename AccT = T, int N_READS = SOFTMAX_N_READS, bool CAUSAL = false>
[[kernel]] void softmax_looped(
    const device T* in [[buffer(0), function_constant(row_has_input)]],
    device T* out [[buffer(1)]],
    constant int& axis_size [[buffer(2)]],
    constant int& tile_rows [[buffer(3)]],
    uint gid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint lsize [[threads_per_threadgroup]],
    uint simd_lane_id [[thread_index_in_simdgroup]],
    uint simd_group_id [[simdgroup_index_in_threadgroup]]) {
  if (is_function_constant_defined(row_in_place) && row_in_place) in = out;
  in += gid * size_t(axis_size);
  // (CAUSAL: columns past `last` read as T's lowest finite value.)
  int last = CAUSAL ? int(gid % uint(tile_rows)) + axis_size - tile_rows : axis_size;
  auto read = [&](int col) {
    return (CAUSAL && col > last) ? AccT(Limits<T>::finite_min) : AccT(in[col]);
  };

  constexpr int SIMD_SIZE = 32;

  threadgroup AccT local_max[SIMD_SIZE];
  threadgroup AccT local_normalizer[SIMD_SIZE];

  // Get the max and the normalizer in one go
  AccT prevmax;
  AccT maxval = Limits<AccT>::finite_min;
  AccT normalizer = 0;
  for (int r = 0; r < static_cast<int>(ceildiv(axis_size, N_READS * lsize));
       r++) {
    int offset = r * lsize * N_READS + lid * N_READS;
    AccT vals[N_READS];
    if (offset + N_READS <= axis_size) {
      for (int i = 0; i < N_READS; i++) {
        vals[i] = read(offset + i);
      }
    } else {
      for (int i = 0; i < N_READS; i++) {
        vals[i] =
            (offset + i < axis_size) ? read(offset + i) : Limits<AccT>::min;
      }
    }
    prevmax = maxval;
    for (int i = 0; i < N_READS; i++) {
      maxval = (maxval < vals[i]) ? vals[i] : maxval;
    }
    normalizer *= softmax_exp(prevmax - maxval);
    for (int i = 0; i < N_READS; i++) {
      normalizer += softmax_exp(vals[i] - maxval);
    }
  }
  // Now we got partial normalizer of N_READS * ceildiv(axis_size, N_READS *
  // lsize) parts. We need to combine them.
  //    1. We start by finding the max across simd groups
  //    2. We then change the partial normalizers to account for a possible
  //       change in max
  //    3. We sum all normalizers
  prevmax = maxval;
  maxval = simd_max(maxval);
  normalizer *= softmax_exp(prevmax - maxval);
  normalizer = simd_sum(normalizer);

  // Now the normalizer and max value is correct for each simdgroup. We write
  // them shared memory and combine them.
  prevmax = maxval;
  if (simd_lane_id == 0) {
    local_max[simd_group_id] = maxval;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  maxval = simd_max(local_max[simd_lane_id]);
  normalizer *= softmax_exp(prevmax - maxval);
  if (simd_lane_id == 0) {
    local_normalizer[simd_group_id] = normalizer;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  normalizer = simd_sum(local_normalizer[simd_lane_id]);
  normalizer = 1 / normalizer;

  // Finally given the normalizer and max value we can directly write the
  // softmax output
  out += gid * size_t(axis_size);
  for (int r = 0; r < static_cast<int>(ceildiv(axis_size, N_READS * lsize));
       r++) {
    int offset = r * lsize * N_READS + lid * N_READS;
    if (offset + N_READS <= axis_size) {
      for (int i = 0; i < N_READS; i++) {
        out[offset + i] = T(softmax_exp(read(offset + i) - maxval) * normalizer);
      }
    } else {
      for (int i = 0; i < N_READS; i++) {
        if (offset + i < axis_size) {
          out[offset + i] =
              T(softmax_exp(read(offset + i) - maxval) * normalizer);
        }
      }
    }
  }
}

} // namespace softmax
} // namespace mlx

template [[host_name("nuvec_softmax_block_float32")]] [[kernel]] decltype(mlx::softmax::softmax_single_row<float, float>) mlx::softmax::softmax_single_row<float, float>;
template [[host_name("nuvec_softmax_looped_float32")]] [[kernel]] decltype(mlx::softmax::softmax_looped<float, float>) mlx::softmax::softmax_looped<float, float>;
template [[host_name("nuvec_softmax_block_float16")]] [[kernel]] decltype(mlx::softmax::softmax_single_row<half, half>) mlx::softmax::softmax_single_row<half, half>;
template [[host_name("nuvec_softmax_precise_block_float16")]] [[kernel]] decltype(mlx::softmax::softmax_single_row<half, float>) mlx::softmax::softmax_single_row<half, float>;
template [[host_name("nuvec_softmax_looped_float16")]] [[kernel]] decltype(mlx::softmax::softmax_looped<half, half>) mlx::softmax::softmax_looped<half, half>;
template [[host_name("nuvec_softmax_precise_looped_float16")]] [[kernel]] decltype(mlx::softmax::softmax_looped<half, float>) mlx::softmax::softmax_looped<half, float>;
template [[host_name("nuvec_softmax_block_bfloat16")]] [[kernel]] decltype(mlx::softmax::softmax_single_row<bfloat16_t, bfloat16_t>) mlx::softmax::softmax_single_row<bfloat16_t, bfloat16_t>;
template [[host_name("nuvec_softmax_precise_block_bfloat16")]] [[kernel]] decltype(mlx::softmax::softmax_single_row<bfloat16_t, float>) mlx::softmax::softmax_single_row<bfloat16_t, float>;
template [[host_name("nuvec_softmax_looped_bfloat16")]] [[kernel]] decltype(mlx::softmax::softmax_looped<bfloat16_t, bfloat16_t>) mlx::softmax::softmax_looped<bfloat16_t, bfloat16_t>;
template [[host_name("nuvec_softmax_precise_looped_bfloat16")]] [[kernel]] decltype(mlx::softmax::softmax_looped<bfloat16_t, float>) mlx::softmax::softmax_looped<bfloat16_t, float>;
template [[host_name("nuvec_causal_softmax_block_float32")]] [[kernel]] decltype(mlx::softmax::softmax_single_row<float, float, SOFTMAX_N_READS, true>) mlx::softmax::softmax_single_row<float, float, SOFTMAX_N_READS, true>;
template [[host_name("nuvec_causal_softmax_looped_float32")]] [[kernel]] decltype(mlx::softmax::softmax_looped<float, float, SOFTMAX_N_READS, true>) mlx::softmax::softmax_looped<float, float, SOFTMAX_N_READS, true>;
template [[host_name("nuvec_causal_softmax_block_float16")]] [[kernel]] decltype(mlx::softmax::softmax_single_row<half, float, SOFTMAX_N_READS, true>) mlx::softmax::softmax_single_row<half, float, SOFTMAX_N_READS, true>;
template [[host_name("nuvec_causal_softmax_looped_float16")]] [[kernel]] decltype(mlx::softmax::softmax_looped<half, float, SOFTMAX_N_READS, true>) mlx::softmax::softmax_looped<half, float, SOFTMAX_N_READS, true>;
template [[host_name("nuvec_causal_softmax_block_bfloat16")]] [[kernel]] decltype(mlx::softmax::softmax_single_row<bfloat16_t, float, SOFTMAX_N_READS, true>) mlx::softmax::softmax_single_row<bfloat16_t, float, SOFTMAX_N_READS, true>;
template [[host_name("nuvec_causal_softmax_looped_bfloat16")]] [[kernel]] decltype(mlx::softmax::softmax_looped<bfloat16_t, float, SOFTMAX_N_READS, true>) mlx::softmax::softmax_looped<bfloat16_t, float, SOFTMAX_N_READS, true>;
