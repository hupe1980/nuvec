// SPDX-License-Identifier: MIT
//
// One decoding step of attention for several sequences, each with a key and value cache of
// its own (nuvec's own; head sizes 64, 128, 256 and 512), on MLX v0.33's vector attention
// (`sdpa_vector` and the first pass of `sdpa_vector_2pass`, sdpa.metal): the caches are
// read and written through their GPU addresses, so a step is one dispatch for all of them.
//
// Copyright © 2024-26 Apple Inc. Licensed under the MIT License:
// https://github.com/ml-explore/mlx/blob/main/LICENSE

#include "fast.h"

// Attention sinks (one logit per query head in the softmax), as `sdpa_vector`'s.
constant bool as_has_sinks [[function_constant(40)]];

// One sequence: its caches `[1, kv_heads, capacity, D]`, the positions `first..=last` its
// query attends (the host checks `last < capacity`; `last` is the step's own position) and
// its row in the queries, new keys and values, and output.
template <typename T>
struct StepLane {
  device T* keys;
  device T* values;
  int first;
  int last;
  int capacity;
  int row;
};

// `keys[h, last, :] = k[row, h, :]` and the same for the values; one thread per element.
// `k` and `v` are read through their strides (row, h, e).
template <typename T>
[[kernel]] void attention_step_write(
    const device T* k [[buffer(0)]],
    const device T* v [[buffer(1)]],
    const constant StepLane<T>* lanes [[buffer(2)]],
    const constant int64_t* k_strides [[buffer(3)]],
    const constant int64_t* v_strides [[buffer(4)]],
    const constant int& d [[buffer(5)]],
    uint3 pos [[thread_position_in_grid]]) {
  const constant StepLane<T>& lane = lanes[pos.z];
  const int h = pos.y, e = pos.x;
  const size_t at = (size_t(h) * lane.capacity + lane.last) * d + e;
  lane.keys[at] = k[lane.row * k_strides[0] + h * k_strides[1] + e * k_strides[2]];
  lane.values[at] = v[lane.row * v_strides[0] + h * v_strides[1] + e * v_strides[2]];
}

// Queries `[B, Hq, 1, D]` (row-contiguous), output likewise. `params`: Hq, Hkv. One
// threadgroup of 32 SIMD-groups per (sequence, query head).
template <typename T, int D>
[[kernel, max_total_threads_per_threadgroup(1024)]] void attention_step(
    const device T* queries [[buffer(0)]],
    device T* out [[buffer(1)]],
    const constant StepLane<T>* lanes [[buffer(2)]],
    const constant int* params [[buffer(3)]],
    const constant float& scale [[buffer(4)]],
    const device T* sinks [[buffer(5), function_constant(as_has_sinks)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  constexpr int BN = 32;
  constexpr int BD = 32;
  constexpr int per_thread = D / BD;
  const int hq = params[0], hkv = params[1];

  typedef float U;

  thread U q[per_thread];
  thread U k[per_thread];
  thread U o[per_thread];

  threadgroup U outputs[BN * BD];
  threadgroup U max_scores[BN];
  threadgroup U sum_exp_scores[BN];

  const int head = tid.x % hq;
  const constant StepLane<T>& lane = lanes[tid.x / hq];
  const size_t row = size_t(lane.row) * hq + head;
  const size_t head_offset = size_t(head / (hq / hkv)) * lane.capacity * D;
  queries += row * D + simd_lid * per_thread;
  out += row * D + simd_gid * per_thread;
  const size_t from = head_offset + size_t(lane.first + simd_gid) * D + simd_lid * per_thread;
  const device T* keys = lane.keys + from;
  const device T* values = lane.values + from;

  for (int i = 0; i < per_thread; i++) {
    q[i] = static_cast<U>(scale) * queries[i];
    o[i] = 0;
  }

  U max_score = mlx::Limits<U>::finite_min;
  U sum_exp_score = 0;
  if (as_has_sinks && simd_gid == 0) {
    max_score = static_cast<U>(sinks[head]);
    sum_exp_score = 1;
  }

  const int last = lane.last;
  for (int i = lane.first + simd_gid; i <= last; i += BN) {
    for (int j = 0; j < per_thread; j++) {
      k[j] = keys[j];
    }
    U score = 0;
    for (int j = 0; j < per_thread; j++) {
      score += q[j] * k[j];
    }
    score = simd_sum(score);

    U new_max = max(max_score, score);
    U factor = fast::exp(max_score - new_max);
    U exp_score = fast::exp(score - new_max);

    max_score = new_max;
    sum_exp_score = sum_exp_score * factor + exp_score;

    for (int j = 0; j < per_thread; j++) {
      o[j] = o[j] * factor + exp_score * values[j];
    }
    keys += BN * D;
    values += BN * D;
  }

  if (simd_lid == 0) {
    max_scores[simd_gid] = max_score;
    sum_exp_scores[simd_gid] = sum_exp_score;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  max_score = max_scores[simd_lid];
  U new_max = simd_max(max_score);
  U factor = fast::exp(max_score - new_max);
  sum_exp_score = simd_sum(sum_exp_scores[simd_lid] * factor);

  for (int i = 0; i < per_thread; i++) {
    outputs[simd_lid * BD + simd_gid] = o[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    o[i] = simd_sum(outputs[simd_gid * BD + simd_lid] * factor);
    o[i] = sum_exp_score == 0 ? o[i] : (o[i] / sum_exp_score);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (simd_lid == 0) {
    for (int i = 0; i < per_thread; i++) {
      out[i] = static_cast<T>(o[i]);
    }
  }
}

// The first of two passes (`sdpa_vector_2pass_1`) for long caches: threadgroup
// `(kv_head, sequence, block)` with one SIMD-group per query head of the group; a
// sequence's keys go round the `blocks`. Writes MLX's partials, reduced by
// `sdpa_vector_2pass_2`. `params`: Hq, Hkv, blocks.
template <typename T, int D, int TK>
[[kernel, max_total_threads_per_threadgroup(1024)]] void attention_step_2pass_1(
    const device T* queries [[buffer(0)]],
    device T* out [[buffer(1)]],
    const constant StepLane<T>* lanes [[buffer(2)]],
    const constant int* params [[buffer(3)]],
    const constant float& scale [[buffer(4)]],
    const device T* sinks [[buffer(5), function_constant(as_has_sinks)]],
    device float* sums [[buffer(6)]],
    device float* maxs [[buffer(7)]],
    uint3 tidtg [[thread_position_in_threadgroup]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  constexpr int BD = 32;
  constexpr int per_thread = D / BD;
  const int hq = params[0], hkv = params[1], blocks = params[2];

  typedef float U;

  thread U q[per_thread];
  thread U o[per_thread] = {0};

  const int kv_head = tid.x, block = tid.z;
  const int head = hq / hkv * kv_head + tidtg.y;
  const constant StepLane<T>& lane = lanes[tid.y];
  const size_t row = size_t(lane.row) * hq + head;
  const size_t stride = size_t(blocks) * D;

  queries += row * D + simd_lid * per_thread;
  out += (row * blocks + block) * D + simd_lid * per_thread;
  sums += row * blocks + block;
  maxs += row * blocks + block;

  for (int i = 0; i < per_thread; i++) {
    q[i] = static_cast<U>(scale) * queries[i];
  }

  U max_score = mlx::Limits<U>::finite_min;
  U sum_exp_score = 0;
  if (as_has_sinks && block == 0) {
    max_score = static_cast<U>(sinks[head]);
    sum_exp_score = 1;
  }

  const int last = lane.last;
  int i = lane.first + block;
  const size_t from =
      (size_t(kv_head) * lane.capacity + i) * D + simd_lid * per_thread;
  const device T* keys = lane.keys + from;
  const device T* values = lane.values + from;

  // `TK` keys and values are loaded before they are used, so that the loads overlap.
  for (; i + (TK - 1) * blocks <= last; i += blocks * TK) {
    T k_reg[TK][per_thread];
    T v_reg[TK][per_thread];
    for (int t = 0; t < TK; t++) {
      for (int j = 0; j < per_thread; j++) {
        k_reg[t][j] = keys[t * stride + j];
      }
    }
    for (int t = 0; t < TK; t++) {
      for (int j = 0; j < per_thread; j++) {
        v_reg[t][j] = values[t * stride + j];
      }
    }
    for (int t = 0; t < TK; t++) {
      U score = 0;
      for (int j = 0; j < per_thread; j++) {
        score += q[j] * static_cast<U>(k_reg[t][j]);
      }
      score = simd_sum(score);
      U new_max = max(max_score, score);
      U factor = fast::exp(max_score - new_max);
      U exp_score = fast::exp(score - new_max);
      max_score = new_max;
      sum_exp_score = sum_exp_score * factor + exp_score;
      for (int j = 0; j < per_thread; j++) {
        o[j] = o[j] * factor + exp_score * static_cast<U>(v_reg[t][j]);
      }
    }
    keys += TK * stride;
    values += TK * stride;
  }
  for (; i <= last; i += blocks) {
    U score = 0;
    for (int j = 0; j < per_thread; j++) {
      score += q[j] * keys[j];
    }
    score = simd_sum(score);
    U new_max = max(max_score, score);
    U factor = fast::exp(max_score - new_max);
    U exp_score = fast::exp(score - new_max);
    max_score = new_max;
    sum_exp_score = sum_exp_score * factor + exp_score;
    for (int j = 0; j < per_thread; j++) {
      o[j] = o[j] * factor + exp_score * values[j];
    }
    keys += stride;
    values += stride;
  }

  if (simd_lid == 0) {
    sums[0] = sum_exp_score;
    maxs[0] = max_score;
  }
  // Half partials as block means, as `sdpa_vector_2pass_2` reads them.
  if constexpr (metal::is_same_v<T, half>) {
    U inv = sum_exp_score > 0 ? 1.0f / sum_exp_score : 0.0f;
    for (int j = 0; j < per_thread; j++) {
      o[j] *= inv;
    }
  }
  for (int j = 0; j < per_thread; j++) {
    out[j] = static_cast<T>(o[j]);
  }
}

#define instantiate_step_head(tname, type, d, tk)                                      \
  template [[host_name("nuvec_attention_step_" #tname "_" #d)]] [[kernel]]             \
  decltype(attention_step<type, d>) attention_step<type, d>;                           \
  template [[host_name("nuvec_attention_step_2pass_1_" #tname "_" #d)]] [[kernel]]     \
  decltype(attention_step_2pass_1<type, d, tk>) attention_step_2pass_1<type, d, tk>;

#define instantiate_step(tname, type)                                                  \
  instantiate_step_head(tname, type, 64, 4)                                            \
  instantiate_step_head(tname, type, 128, 4)                                           \
  instantiate_step_head(tname, type, 256, 1)                                           \
  instantiate_step_head(tname, type, 512, 1)                                           \
  template [[host_name("nuvec_attention_step_write_" #tname)]] [[kernel]]              \
  decltype(attention_step_write<type>) attention_step_write<type>;

instantiate_step(float32, float)
instantiate_step(float16, half)
instantiate_step(bfloat16, bfloat16_t)
