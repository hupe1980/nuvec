//! Attention of every query over its own picks of the keys, without gathering them: a Metal
//! kernel after mlx-lm's `indexed_attention`. Where it does not run, one query gathers its picks
//! and several read all keys through a mask.

use super::*;
use nuvec::CustomFunctionFlat;
use nuvec::fast::{KernelConfig, MetalKernel, TemplateArg};
use std::sync::LazyLock;

/// Picks a simdgroup scores at a time; a query's picks are padded to a multiple of it.
const PICKS: i32 = 32;

const HEADER: &str = r#"
#include <metal_simdgroup_matrix>
#define UNROLL _Pragma("clang loop unroll(full)")

// c += a · b of 8 × 8 matrices held by a simdgroup, two values per lane.
METAL_FUNC void multiply_add(thread float2& c, float2 a, float2 b) {
  simdgroup_matrix<float, 8, 8> ma, mb, mc;
  reinterpret_cast<thread float2&>(ma.thread_elements()) = a;
  reinterpret_cast<thread float2&>(mb.thread_elements()) = b;
  reinterpret_cast<thread float2&>(mc.thread_elements()) = c;
  simdgroup_multiply_accumulate(mc, ma, mb, mc);
  c = reinterpret_cast<thread float2&>(mc.thread_elements());
}
"#;

// A threadgroup of WN simdgroups computes one query of the G ≤ 16 heads that read one
// key/value head. In blocks of 32 · WN picks, each simdgroup scores 32 of them; all agree on
// the heads' maxima and sums (a running softmax), then each adds D / WN columns of the values.
// A lane holds row `fm` and columns `fn`, `fn + 1` of every 8 × 8 matrix.
const SOURCE: &str = r#"
  constexpr int WIDTH = D / WN;
  constexpr int BLOCK = 32 * WN;
  constexpr short TILES = (G + 7) / 8;
  constexpr short COLUMNS = WIDTH / 8;
  const short lane = thread_index_in_simdgroup;
  const short g = simdgroup_index_in_threadgroup;
  const short fm = ((lane >> 2) & 4) | ((lane >> 1) & 3);
  const short fn = (((lane >> 2) & 2) | (lane & 1)) * 2;

  const int L = q_shape[2];
  const int KEYS = k_shape[2];
  const int K = picks_shape[2];
  const int groups = q_shape[1] / G;
  const int at = threadgroup_position_in_grid.y;
  const int group = at % groups;
  const int query = (at / groups) % L;
  const int batch = at / groups / L;
  const int kv_head = group * k_shape[1] / groups;
  const long qs = q_strides[3], ks = k_strides[3], vs = v_strides[3];
  const device T* keys = k + batch * k_strides[0] + kv_head * k_strides[1];
  const device T* vals = v + batch * v_strides[0] + kv_head * v_strides[1] + g * WIDTH * vs;
  const device int* pick = picks + batch * picks_strides[0] + query * picks_strides[1];
  const long ps = picks_strides[2];

  const device T* qr[TILES];
  UNROLL for (short i = 0; i < TILES; i++) {
    const short head = 8 * i + fm;
    qr[i] = q + batch * q_strides[0] + (group * G + (head < G ? head : 0)) * q_strides[1] +
        query * q_strides[2];
  }
  float2 o[TILES][COLUMNS];
  float top[TILES], sum[TILES];
  UNROLL for (short i = 0; i < TILES; i++) {
    top[i] = -FLT_MAX;
    sum[i] = 0;
    UNROLL for (short n = 0; n < COLUMNS; n++) o[i][n] = 0;
  }
  threadgroup float2 shared_p[BLOCK / 8 * TILES * 32];
  threadgroup float shared_top[WN][TILES * 32];
  threadgroup float shared_sum[WN][TILES * 32];
  // The scores are in log2 units.
  const float to_log2 = scale * M_LOG2E_F;

  for (int from = 0; from < K; from += BLOCK) {
    const int count = min(BLOCK, K - from);
    const bool busy = 32 * g < count;
    float2 s[TILES][4];
    bool used[8];
    float block_top[TILES], block_sum[TILES];
    UNROLL for (short i = 0; i < TILES; i++) {
      block_top[i] = -FLT_MAX;
      block_sum[i] = 0;
      UNROLL for (short n = 0; n < 4; n++) s[i][n] = 0;
    }
    if (busy) {
      const device T* kr[8];
      UNROLL for (short n = 0; n < 8; n++) {
        const int row = pick[(from + 32 * g + (n / 2) * 8 + fn + n % 2) * ps];
        used[n] = row >= 0 && row < KEYS;
        kr[n] = keys + (used[n] ? row : 0) * k_strides[2] + fm * ks;
      }
      _Pragma("clang loop unroll_count(2)") for (int c = 0; c < D; c += 8) {
        float2 a[TILES], b[4];
        UNROLL for (short i = 0; i < TILES; i++) {
          a[i] = float2(qr[i][(c + fn) * qs], qr[i][(c + fn + 1) * qs]);
        }
        UNROLL for (short n = 0; n < 4; n++) b[n] = float2(kr[2 * n][c * ks], kr[2 * n + 1][c * ks]);
        UNROLL for (short i = 0; i < TILES; i++) {
          UNROLL for (short n = 0; n < 4; n++) multiply_add(s[i][n], a[i], b[n]);
        }
      }
      UNROLL for (short i = 0; i < TILES; i++) {
        float m = -FLT_MAX;
        UNROLL for (short n = 0; n < 8; n++) {
          s[i][n / 2][n % 2] = used[n] ? s[i][n / 2][n % 2] * to_log2 : -FLT_MAX;
          m = max(m, s[i][n / 2][n % 2]);
        }
        // Over the four lanes of the row.
        m = max(m, simd_shuffle_xor(m, ushort(1)));
        block_top[i] = max(m, simd_shuffle_xor(m, ushort(8)));
      }
    }
    UNROLL for (short i = 0; i < TILES; i++) shared_top[g][i * 32 + lane] = block_top[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float keep[TILES];
    UNROLL for (short i = 0; i < TILES; i++) {
      float m = top[i];
      UNROLL for (short w = 0; w < WN; w++) m = max(m, shared_top[w][i * 32 + lane]);
      keep[i] = fast::exp2(top[i] - m);
      top[i] = m;
    }
    if (busy) {
      UNROLL for (short i = 0; i < TILES; i++) {
        float t = 0;
        UNROLL for (short n = 0; n < 8; n++) {
          const float p = used[n] ? fast::exp2(s[i][n / 2][n % 2] - top[i]) : 0.0f;
          s[i][n / 2][n % 2] = p;
          t += p;
        }
        t += simd_shuffle_xor(t, ushort(1));
        block_sum[i] = t + simd_shuffle_xor(t, ushort(8));
        UNROLL for (short n = 0; n < 4; n++) {
          shared_p[((g * 4 + n) * TILES + i) * 32 + lane] = s[i][n];
        }
      }
    }
    UNROLL for (short i = 0; i < TILES; i++) shared_sum[g][i * 32 + lane] = block_sum[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    UNROLL for (short i = 0; i < TILES; i++) {
      float t = 0;
      UNROLL for (short w = 0; w < WN; w++) t += shared_sum[w][i * 32 + lane];
      sum[i] = sum[i] * keep[i] + t;
      UNROLL for (short n = 0; n < COLUMNS; n++) o[i][n] *= keep[i];
    }

    for (short t = 0; t < count / 8; t++) {
      const int row = pick[(from + t * 8 + fm) * ps];
      const device T* vr = vals + (row >= 0 && row < KEYS ? row : 0) * v_strides[2] + fn * vs;
      float2 p[TILES];
      UNROLL for (short i = 0; i < TILES; i++) p[i] = shared_p[(t * TILES + i) * 32 + lane];
      UNROLL for (short n = 0; n < COLUMNS; n++) {
        const float2 b = float2(vr[8 * n * vs], vr[(8 * n + 1) * vs]);
        UNROLL for (short i = 0; i < TILES; i++) multiply_add(o[i][n], p[i], b);
      }
    }
  }

  UNROLL for (short i = 0; i < TILES; i++) {
    const short head = 8 * i + fm;
    if (head >= G) continue;
    const float inverse = sum[i] > 0 ? 1.0f / sum[i] : 0.0f;
    device T* row = out +
        (((long)batch * q_shape[1] + group * G + head) * L + query) * D + g * WIDTH + fn;
    UNROLL for (short n = 0; n < COLUMNS; n++) {
      const float2 y = o[i][n] * inverse;
      row[8 * n] = static_cast<T>(y.x);
      row[8 * n + 1] = static_cast<T>(y.y);
    }
  }
"#;

/// The heads and simdgroups of a threadgroup, if the kernel takes these sizes.
fn layout(heads: i32, kv_heads: i32, width: i32) -> Option<(i32, i32)> {
    let per_kv = (kv_heads > 0 && heads % kv_heads == 0).then(|| heads / kv_heads)?;
    let group = per_kv.min(16);
    let simdgroups = [8, 4, 2].into_iter().find(|n| width % (32 * n) == 0)?;
    (group > 0 && width > 0 && per_kv % group == 0).then_some((group, simdgroups))
}

/// The kernel on `[q, k, v, scale, picks]`.
fn kernel(xs: &[Array]) -> Result<Vec<Array>> {
    static KERNEL: LazyLock<MetalKernel> = LazyLock::new(|| {
        let inputs = ["q", "k", "v", "scale", "picks"];
        MetalKernel::new("indexed_attention", &inputs, &["out"], SOURCE)
            .header(HEADER)
            .ensure_row_contiguous(false)
    });
    let [b, h, l, d] = xs[0].shape_n::<4>()?;
    let kv_heads = xs[1].shape()[1];
    let (group, simdgroups) = layout(h, kv_heads, d).expect("checked by `indexed_attention`");
    let threads = 32 * simdgroups as usize;
    let int = |name: &str, v: i32| (name.to_owned(), TemplateArg::Int(v.into()));
    let config = KernelConfig {
        grid: [threads, (b * l * (h / group)) as usize, 1],
        threadgroup: [threads, 1, 1],
        template: vec![
            ("T".to_owned(), TemplateArg::DType(xs[0].dtype())),
            int("D", d),
            int("G", group),
            int("WN", simdgroups),
        ],
        ..KernelConfig::default()
    };
    Ok(KERNEL.call(xs, &[(&[b, h, l, d], xs[0].dtype())], &config))
}

/// The attention with the picks as a mask over all keys.
#[track_caller]
fn masked(q: &Array, k: &Array, v: &Array, picks: &Array, scale: f32) -> Array {
    let mask = mask(picks, k.shape()[2]);
    let options = fast::AttentionOptions::from(AttentionMask::Array(&mask));
    fast::scaled_dot_product_attention(q, k, v, scale, &options)
}

/// Attention of one query per sequence (`[B, H, 1, D]`) over its picks' keys and values.
#[track_caller]
fn gathered(q: &Array, k: &Array, v: &Array, picks: &Array, scale: f32) -> Array {
    let at = picks.maximum(0);
    let rows = |a: &Array| match a.shape()[0] {
        1 => ops::take(a, &at.reshape([-1]), 2),
        _ => ops::take_along_axis(a, &at.expand_dims(-1), 2),
    };
    let mask = picks.greater_equal(0).expand_dims(1);
    let options = fast::AttentionOptions::from(AttentionMask::Array(&mask));
    fast::scaled_dot_product_attention(q, &rows(k), &rows(v), scale, &options)
}

/// `picks` (`[B, L, K]`) as a mask `[B, 1, L, keys]`.
#[track_caller]
pub(super) fn mask(picks: &Array, keys: i32) -> Array {
    let [b, l, _] = picks.shape_n::<3>().unwrap_or_default();
    // What is no pick goes to a dropped column.
    let at = ops::where_(picks.less(0), keys, picks);
    ops::put_along_axis(
        &ops::zeros([b, l, keys + 1], DType::Bool),
        &at,
        Array::from(true),
        -1,
    )
    .i((.., .., ..keys))
    .expand_dims(1)
}

/// Attention of `q` (`[B, H, L, D]`) where each query reads only the rows `picks`
/// (`[B, L, K]`, distinct, -1 for none) of `k` and `v` (`[B, KV heads, N, D]`).
#[track_caller]
pub(super) fn indexed_attention(
    q: &Array,
    k: &Array,
    v: &Array,
    picks: &Array,
    scale: f32,
) -> Array {
    let (Ok([_, h, l, d]), Ok([_, kv_heads, n, _])) = (q.shape_n::<4>(), k.shape_n::<4>()) else {
        return masked(q, k, v, picks, scale);
    };
    let dtype = q.dtype();
    let runs = nuvec::default_stream().device == nuvec::Device::gpu(0)
        && nuvec::metal::is_available()
        && layout(h, kv_heads, d).is_some()
        && k.shape() == v.shape()
        && [k.dtype(), v.dtype()] == [dtype; 2]
        && matches!(dtype, DType::F16 | DType::BF16 | DType::F32)
        && l * n > 0;
    if !runs {
        return match l {
            1 => gathered(q, k, v, picks, scale),
            _ => masked(q, k, v, picks, scale),
        };
    }
    let missing = -picks.shape()[2] & (PICKS - 1);
    let picks = ops::pad(
        &picks.astype(DType::I32),
        &[(0, 0), (0, 0), (0, missing)],
        ops::PadMode::Constant,
        -1,
    );
    // The kernel's derivatives are those of the masked attention.
    let of = |xs: &[Array], scale: f32| -> Array { masked(&xs[0], &xs[1], &xs[2], &xs[4], scale) };
    let f: CustomFunctionFlat = nuvec::custom_function_flat(kernel).with_vjp(move |xs, _, cts| {
        let (rest, qkv) = (xs.to_vec(), xs[..3].to_vec());
        let f = move |p: &Vec<Array>| {
            let xs = [
                p[0].clone(),
                p[1].clone(),
                p[2].clone(),
                rest[3].clone(),
                rest[4].clone(),
            ];
            Ok(vec![of(&xs, scale)])
        };
        let (_, mut grads) = nuvec::vjp(f, &qkv, &cts.to_vec())?;
        grads.extend([ops::zeros_like(&xs[3]), ops::zeros_like(&xs[4])]);
        Ok(grads)
    });
    let xs = [q.clone(), k.clone(), v.clone(), Array::from(scale), picks];
    match f.call(&xs) {
        Ok(mut out) => out.remove(0),
        Err(_) => masked(q, k, v, &xs[4], scale),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Queries, keys, values and picks: distinct rows in random order, some of them none.
    fn case(sizes: [i32; 6], dtype: DType) -> [Array; 4] {
        let [b, h, kv, l, n, d] = sizes;
        let normal = |shape: [i32; 4]| nuvec::random::normal(shape, DType::F32, 0.0, 1.0, None);
        let rows = nuvec::random::uniform(0.0, 1.0, [b, l, n], DType::F32, None);
        let rows = ops::argsort(&rows, -1).astype(DType::I32);
        let picks = ops::where_(rows.remainder(5).equal(0), -1, &rows);
        [
            normal([b, h, l, d]).astype(dtype),
            normal([b, kv, n, d]).astype(dtype),
            normal([b, kv, n, d]).astype(dtype),
            picks.i((.., .., ..(n * 3 / 4).max(1))),
        ]
    }

    fn difference(a: &Array, b: &Array) -> f32 {
        let a = a.astype(DType::F32);
        (&a - &b.astype(DType::F32)).abs().max(..).item().unwrap()
    }

    #[test]
    fn the_kernel_equals_the_masked_attention() {
        if !nuvec::metal::is_available() {
            return;
        }
        for sizes in [
            [1, 16, 2, 5, 700, 256],
            [2, 6, 3, 3, 41, 64],
            [1, 32, 1, 2, 300, 128],
            [1, 12, 1, 1, 33, 64],
            [3, 4, 4, 7, 1, 512],
        ] {
            for (dtype, tolerance) in [(DType::F32, 2e-5), (DType::F16, 5e-3), (DType::BF16, 4e-2)]
            {
                let [q, k, v, picks] = case(sizes, dtype);
                let scale = (sizes[5] as f32).powf(-0.5);
                let got = indexed_attention(&q, &k, &v, &picks, scale);
                let wide = |a: &Array| a.astype(DType::F32);
                let want = masked(&wide(&q), &wide(&k), &wide(&v), &picks, scale);
                let none = picks.max(-1).less(0).reshape([sizes[0], 1, sizes[3], 1]);
                let want = ops::where_(&none, 0.0, &want);
                let e = difference(&got, &want);
                assert!(e <= tolerance, "{sizes:?} {dtype}: {e}");

                if sizes[3] == 1 {
                    let got = gathered(&q, &k, &v, &picks, scale);
                    let e = difference(&got, &want);
                    assert!(e <= tolerance, "{sizes:?} {dtype}: gathered {e}");
                }

                // Views with strides of their own on every axis.
                let view = |a: &Array| {
                    let twice = ops::concatenate(&[a.clone(), a.negative()], 2);
                    let other = twice.swapaxes(1, 3).multiply(1.0);
                    other.swapaxes(1, 3).i((.., .., ..a.shape()[2]))
                };
                let views = indexed_attention(&view(&q), &view(&k), &view(&v), &picks, scale);
                assert_eq!(difference(&views, &got), 0.0, "{sizes:?} {dtype}: views");
            }
        }
    }

    #[test]
    fn the_kernel_has_the_masked_attentions_gradient() {
        if !nuvec::metal::is_available() {
            return;
        }
        let [q, k, v, picks] = case([1, 16, 2, 4, 90, 64], DType::F32);
        let gradient = |f: fn(&Array, &Array, &Array, &Array, f32) -> Array| {
            let picks = picks.clone();
            nuvec::grad(move |x: &Vec<Array>| {
                Ok(f(&x[0], &x[1], &x[2], &picks, 0.125).square().sum(..))
            })(&vec![q.clone(), k.clone(), v.clone()])
            .unwrap()
        };
        for (got, want) in gradient(indexed_attention).iter().zip(&gradient(masked)) {
            let e = difference(got, want);
            assert!(e <= 1e-4 * want.abs().max(..).item::<f32>().unwrap(), "{e}");
        }
    }
}
