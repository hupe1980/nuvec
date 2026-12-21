//! Hardware differential tests for the CUDA runtime, generated PTX and cuTile.

#![cfg(all(feature = "cuda", target_os = "linux"))]

use half::{bf16, f16};
use nuvec_gpu::cuda::kernels::{self, View};
use nuvec_gpu::cuda::ptx::{DType, Op};
use nuvec_gpu::cuda::{Buffer, Device, tile};

fn device() -> Option<&'static Device> {
    match Device::shared() {
        Ok(d) => Some(d),
        Err(e) => {
            assert!(
                std::env::var("NUVEC_REQUIRE_GPU").as_deref() != Ok("1"),
                "NUVEC_REQUIRE_GPU=1 but {e}"
            );
            eprintln!("skipped: {e}");
            None
        }
    }
}

/// A deterministic generator of values in [-2, 2).
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 40) as f32 / (1u64 << 24) as f32 * 4.0 - 2.0
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next().abs() * 1e6) as usize % n
    }
}

const DTYPES: [DType; 3] = [DType::F32, DType::F16, DType::BF16];

/// `x` rounded to `dtype` (as f32).
fn round(dtype: DType, x: f32) -> f32 {
    match dtype {
        DType::F32 => x,
        DType::F16 => f16::from_f32(x).to_f32(),
        DType::BF16 => bf16::from_f32(x).to_f32(),
    }
}

fn upload(d: &'static Device, dtype: DType, v: &[f32]) -> Buffer {
    let mut b = Buffer::new(d, v.len() * dtype.size()).unwrap();
    let bytes = b.zeroed_mut().unwrap();
    for (i, &x) in v.iter().enumerate() {
        match dtype {
            DType::F32 => bytes[4 * i..4 * i + 4].copy_from_slice(&x.to_le_bytes()),
            DType::F16 => bytes[2 * i..2 * i + 2].copy_from_slice(&f16::from_f32(x).to_le_bytes()),
            DType::BF16 => {
                bytes[2 * i..2 * i + 2].copy_from_slice(&bf16::from_f32(x).to_le_bytes())
            }
        }
    }
    b
}

fn download(d: &'static Device, dtype: DType, b: &Buffer) -> Vec<f32> {
    d.synchronize().unwrap();
    // SAFETY: callers download fully written output buffers after the fence above.
    let bytes = unsafe { b.as_slice() };
    (0..b.len() / dtype.size())
        .map(|i| match dtype {
            DType::F32 => f32::from_le_bytes(bytes[4 * i..4 * i + 4].try_into().unwrap()),
            DType::F16 => f16::from_le_bytes(bytes[2 * i..2 * i + 2].try_into().unwrap()).to_f32(),
            DType::BF16 => {
                bf16::from_le_bytes(bytes[2 * i..2 * i + 2].try_into().unwrap()).to_f32()
            }
        })
        .collect()
}

fn reference(op: Op, a: f32, b: f32) -> f32 {
    match op {
        Op::Copy => a,
        Op::Add => a + b,
        Op::Mul => a * b,
        Op::Div => a / b,
        Op::Maximum => {
            if a.is_nan() || b.is_nan() {
                f32::NAN
            } else {
                a.max(b)
            }
        }
        Op::Exp => a.exp(),
        Op::Erf => libm::erf(f64::from(a)) as f32,
        Op::Sigmoid => (1.0 / (1.0 + (-f64::from(a)).exp())) as f32,
    }
}

/// Whether `got` is `want` to within `ulps` units in the last place of `dtype`.
fn close(dtype: DType, got: f32, want: f32, ulps: f32) -> bool {
    if want.is_nan() {
        return got.is_nan();
    }
    if want.is_infinite() || got == want {
        return got == want;
    }
    let eps = match dtype {
        DType::F32 => f32::EPSILON,
        DType::F16 => 2f32.powi(-10),
        DType::BF16 => 2f32.powi(-7),
    };
    (got - want).abs() <= ulps * eps * want.abs().max(f32::MIN_POSITIVE)
}

#[test]
fn elementwise_matches_the_cpu() {
    let Some(d) = device() else { return };
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    for dtype in DTYPES {
        for op in [
            Op::Add,
            Op::Mul,
            Op::Div,
            Op::Maximum,
            Op::Exp,
            Op::Erf,
            Op::Sigmoid,
        ] {
            for n in [1usize, 255, 1000, (1 << 20) + 3] {
                let a: Vec<f32> = (0..n).map(|_| round(dtype, rng.next() * 20.0)).collect();
                let b: Vec<f32> = (0..n).map(|_| round(dtype, rng.next())).collect();
                let (ba, bb) = (upload(d, dtype, &a), upload(d, dtype, &b));
                let mut out = Buffer::new(d, n * dtype.size()).unwrap();
                let views = [
                    View {
                        buffer: &ba,
                        offset: 0,
                        strides: &[],
                    },
                    View {
                        buffer: &bb,
                        offset: 0,
                        strides: &[],
                    },
                ];
                kernels::elementwise(d, op, dtype, &mut out, &views[..op.arity()], n).unwrap();
                let got = download(d, dtype, &out);
                // Add and multiply are exact (computed in f32, rounded once); exp within
                // 2 ulps of f32 (then rounded to the type).
                let ulps = match (op, dtype) {
                    (Op::Exp, DType::F32) => 2.0,
                    (Op::Erf | Op::Sigmoid, DType::F32) => 3.0,
                    // One rounding boundary of the half type apart, at most.
                    (Op::Exp | Op::Erf | Op::Sigmoid, _) => 1.0,
                    _ => 0.0,
                };
                for i in 0..n {
                    let want = round(dtype, reference(op, a[i], b[i]));
                    assert!(
                        close(dtype, got[i], want, ulps),
                        "{op:?} {dtype:?} n={n} i={i}: {} → {} vs {want}",
                        a[i],
                        got[i]
                    );
                }
            }
        }
    }
    // Exercise the erf branch boundary and saturation, and exp underflow and overflow.
    let edge = [
        0.0f32,
        -0.0,
        1.0,
        -1.0,
        0.927_734_4f32.next_down(),
        0.927_734_4,
        0.927_734_4f32.next_up(),
        -4.0,
        4.0,
        88.0,
        88.8,
        89.5,
        -87.0,
        -100.0,
        -103.9,
        -110.0,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
    ];
    let ba = upload(d, DType::F32, &edge);
    let mut out = Buffer::new(d, edge.len() * 4).unwrap();
    kernels::elementwise(
        d,
        Op::Erf,
        DType::F32,
        &mut out,
        &[View {
            buffer: &ba,
            offset: 0,
            strides: &[],
        }],
        edge.len(),
    )
    .unwrap();
    for (&x, y) in edge.iter().zip(download(d, DType::F32, &out)) {
        let want = reference(Op::Erf, x, 0.0);
        assert!(
            close(DType::F32, y, want, 3.0),
            "erf({x}) = {y}, want {want}"
        );
        if x == 0.0 {
            assert_eq!(y.to_bits(), x.to_bits());
        }
    }
    kernels::elementwise(
        d,
        Op::Exp,
        DType::F32,
        &mut out,
        &[View {
            buffer: &ba,
            offset: 0,
            strides: &[],
        }],
        edge.len(),
    )
    .unwrap();
    for (x, y) in edge.iter().zip(download(d, DType::F32, &out)) {
        let want = x.exp();
        let ok =
            close(DType::F32, y, want, 2.0) || (want.abs() < 1e-37 && (y - want).abs() < 1e-44);
        assert!(ok, "exp({x}) = {y}, want {want}");
    }
}

#[test]
fn strided_and_broadcast_operands_match_the_cpu() {
    let Some(d) = device() else { return };
    let mut rng = Rng(7);
    for dtype in DTYPES {
        for case in 0..60 {
            let ndim = 1 + case % 4;
            let shape: Vec<usize> = (0..ndim).map(|_| 1 + rng.below(9)).collect();
            let n: usize = shape.iter().product();
            // Each input: a random permutation of a contiguous layout, some axes broadcast,
            // some reversed, at a random offset into a larger buffer.
            let mut views = Vec::new();
            for _ in 0..2 {
                let mut strides = vec![0i64; ndim];
                let mut s = 1i64;
                let mut order: Vec<usize> = (0..ndim).collect();
                order.rotate_left(rng.below(ndim));
                for &ax in order.iter().rev() {
                    strides[ax] = s;
                    s *= shape[ax] as i64;
                }
                for st in strides.iter_mut() {
                    match rng.below(4) {
                        0 => *st = 0,
                        1 => *st = -*st,
                        _ => {}
                    }
                }
                let span: i64 = strides
                    .iter()
                    .zip(&shape)
                    .map(|(st, &d)| st.abs() * (d as i64 - 1))
                    .sum();
                let neg: i64 = strides
                    .iter()
                    .zip(&shape)
                    .filter(|(st, _)| **st < 0)
                    .map(|(st, &d)| -st * (d as i64 - 1))
                    .sum();
                let pad = rng.below(5) as i64;
                let len = (span + 1 + pad) as usize;
                let data: Vec<f32> = (0..len).map(|_| round(dtype, rng.next())).collect();
                views.push((data, strides, (neg + pad) as usize));
            }
            let buffers: Vec<Buffer> = views.iter().map(|(v, _, _)| upload(d, dtype, v)).collect();
            let strides32: Vec<Vec<i32>> = views
                .iter()
                .map(|(_, s, _)| s.iter().map(|&x| x as i32).collect())
                .collect();
            let kviews: Vec<View<'_>> = (0..2)
                .map(|k| View {
                    buffer: &buffers[k],
                    offset: views[k].2,
                    strides: &strides32[k],
                })
                .collect();
            let mut out = Buffer::new(d, n * dtype.size()).unwrap();
            kernels::elementwise_strided(d, Op::Mul, dtype, &mut out, &kviews, &shape).unwrap();
            let got = download(d, dtype, &out);
            for (i, &value) in got.iter().enumerate() {
                let (mut rest, mut offs) = (i, [views[0].2 as i64, views[1].2 as i64]);
                for ax in (0..ndim).rev() {
                    let r = (rest % shape[ax]) as i64;
                    rest /= shape[ax];
                    for k in 0..2 {
                        offs[k] += r * views[k].1[ax];
                    }
                }
                let want = round(
                    dtype,
                    views[0].0[offs[0] as usize] * views[1].0[offs[1] as usize],
                );
                assert_eq!(value, want, "{dtype:?} shape {shape:?} i={i}");
            }
        }
    }
}

#[test]
fn row_sums_match_the_cpu() {
    let Some(d) = device() else { return };
    let mut rng = Rng(11);
    for dtype in DTYPES {
        for (rows, len) in [
            (1, 1),
            (7, 31),
            (3, 256),
            (5, 1000),
            (2, 100_000),
            (513, 17),
        ] {
            let x: Vec<f32> = (0..rows * len).map(|_| round(dtype, rng.next())).collect();
            let bx = upload(d, dtype, &x);
            let mut out = Buffer::new(d, rows * dtype.size()).unwrap();
            kernels::row_sum(d, dtype, &mut out, &bx, len, rows).unwrap();
            let got = download(d, dtype, &out);
            for r in 0..rows {
                let row = &x[r * len..(r + 1) * len];
                let want: f64 = row.iter().map(|&v| f64::from(v)).sum();
                let scale: f64 = row.iter().map(|&v| f64::from(v.abs())).sum();
                // f32 accumulation in another order, then rounding to the type.
                let tol = scale * 1e-6
                    + want.abs()
                        * match dtype {
                            DType::F32 => 0.0,
                            DType::F16 => 1e-3,
                            DType::BF16 => 8e-3,
                        };
                assert!(
                    (f64::from(got[r]) - want).abs() <= tol + 1e-6,
                    "{dtype:?} {rows}×{len} row {r}: {} vs {want}",
                    got[r]
                );
            }
        }
    }
}

#[test]
fn tile_gemm_matches_the_cpu() {
    let Some(d) = device() else { return };
    let mut rng = Rng(13);
    for dtype in DTYPES {
        for (m, n, k) in [
            (1, 1, 1),
            (17, 33, 65),
            (64, 64, 32),
            (128, 128, 128),
            (255, 129, 77),
            (300, 1000, 513),
            (1024, 1024, 1024),
        ] {
            let a: Vec<f32> = (0..m * k).map(|_| round(dtype, rng.next())).collect();
            let b: Vec<f32> = (0..k * n).map(|_| round(dtype, rng.next())).collect();
            let (ba, bb) = (upload(d, dtype, &a), upload(d, dtype, &b));
            let mut out = Buffer::new(d, m * n * dtype.size()).unwrap();
            tile::gemm(d, dtype, &mut out, &ba, &bb, (m, n, k))
                .unwrap_or_else(|e| panic!("{dtype:?} {m}×{n}×{k}: {e}"));
            let got = download(d, dtype, &out);
            // Check a sample of entries on big shapes, all on small ones.
            let picks: Vec<(usize, usize)> = if m * n <= 40_000 {
                (0..m).flat_map(|i| (0..n).map(move |j| (i, j))).collect()
            } else {
                (0..2000).map(|_| (rng.below(m), rng.below(n))).collect()
            };
            for (i, j) in picks {
                let want: f64 = (0..k)
                    .map(|p| f64::from(a[i * k + p]) * f64::from(b[p * n + j]))
                    .sum();
                let scale: f64 = (0..k)
                    .map(|p| f64::from((a[i * k + p] * b[p * n + j]).abs()))
                    .sum();
                let tol = scale * (k as f64).sqrt() * 2e-7
                    + want.abs()
                        * match dtype {
                            DType::F32 => 1e-6,
                            DType::F16 => 1e-3,
                            DType::BF16 => 8e-3,
                        };
                assert!(
                    (f64::from(got[i * n + j]) - want).abs() <= tol + 1e-5,
                    "{dtype:?} {m}×{n}×{k} [{i},{j}]: {} vs {want}",
                    got[i * n + j]
                );
            }
        }
    }
}

#[test]
fn invalid_views_fail_before_dispatch() {
    let Some(d) = device() else { return };
    let ty = DType::F32;
    let x = upload(d, ty, &[1., 2., 3., 4.]);
    let mut out = Buffer::new(d, 16).unwrap();
    let view = View {
        buffer: &x,
        offset: 0,
        strides: &[-1],
    };
    for _ in 0..8 {
        assert!(kernels::elementwise_strided(d, Op::Exp, ty, &mut out, &[view], &[4]).is_err());
        assert!(
            kernels::elementwise(
                d,
                Op::Exp,
                ty,
                &mut out,
                &[View {
                    offset: usize::MAX,
                    ..view
                }],
                1
            )
            .is_err()
        );
        assert!(kernels::row_sum(d, ty, &mut out, &x, 3, 2).is_err());
        assert!(tile::gemm(d, ty, &mut out, &x, &x, (2, 2, 3)).is_err());
    }
    assert!(Buffer::new(d, usize::MAX).is_err());
    kernels::elementwise_strided(
        d,
        Op::Add,
        ty,
        &mut out,
        &[
            View { offset: 3, ..view },
            View {
                strides: &[0],
                ..view
            },
        ],
        &[4],
    )
    .unwrap();
    assert_eq!(download(d, ty, &out), [5., 4., 3., 2.]);
}

#[test]
fn projection_bias_and_row_sum_match_the_cpu() {
    let Some(d) = device() else { return };
    let ty = DType::F32;
    for (m, k, n) in [(257, 129, 65), (4096, 1024, 256)] {
        let data = |len: usize, salt: usize| -> Vec<f32> {
            (0..len)
                .map(|i| (((i * 37 + salt) % 257) as f32 - 128.) / 128.)
                .collect()
        };
        let (x, w, bias) = (data(m * k, 1), data(k * n, 7), data(n, 13));
        let (a, b, c) = (upload(d, ty, &x), upload(d, ty, &w), upload(d, ty, &bias));
        let mut product = Buffer::new(d, m * n * ty.size()).unwrap();
        let mut shifted = Buffer::new(d, m * n * ty.size()).unwrap();
        let mut sums = Buffer::new(d, m * ty.size()).unwrap();
        tile::gemm(d, ty, &mut product, &a, &b, (m, n, k)).unwrap();
        kernels::elementwise_strided(
            d,
            Op::Add,
            ty,
            &mut shifted,
            &[
                View {
                    buffer: &product,
                    offset: 0,
                    strides: &[n as i32, 1],
                },
                View {
                    buffer: &c,
                    offset: 0,
                    strides: &[0, 1],
                },
            ],
            &[m, n],
        )
        .unwrap();
        kernels::row_sum(d, ty, &mut sums, &shifted, n, m).unwrap();
        let got = download(d, ty, &sums);
        for (row, &actual) in got.iter().enumerate() {
            let mut reference = 0.;
            for col in 0..n {
                let mut dot = 0.;
                for inner in 0..k {
                    dot += f64::from(x[row * k + inner]) * f64::from(w[inner * n + col]);
                }
                reference += dot + f64::from(bias[col]);
            }
            assert!(
                (f64::from(actual) - reference).abs() <= 1e-3 + 2e-4 * reference.abs(),
                "row {row}: {actual} vs {reference}"
            );
        }
    }
}

#[test]
fn small_batch_products() {
    let Some(d) = device() else { return };
    if tile::F32Mode::current() != tile::F32Mode::F32 {
        return;
    }
    for (n, k) in [
        (128, 256),
        (160, 288),
        (1024, 512),
        (256, 1024),
        (2048, 2048),
        (255, 512),
        (256, 513),
    ] {
        for m in 1..=4 {
            check_product(d, m, n, k, 2);
        }
    }
    check_product(d, 5, 256, 512, 2);
}

#[test]
fn full_precision_gemm_reuses_tiles() {
    let Some(d) = device() else { return };
    if tile::F32Mode::current() != tile::F32Mode::F32 {
        return;
    }
    for (m, n, k) in [
        (1, 1, 1),
        (3, 11, 17),
        (31, 33, 7),
        (32, 32, 8),
        (33, 31, 9),
        (65, 67, 129),
        (64, 64, 8),
        (128, 192, 24),
        (192, 64, 256),
        (64, 128, 1024),
        (36, 512, 1024),
    ] {
        check_product(d, m, n, k, 3);
    }
}

#[test]
fn tall_projection_row_tails() {
    let Some(d) = device() else { return };
    if tile::F32Mode::current() != tile::F32Mode::F32 {
        return;
    }
    let ty = DType::F32;
    // The last tile contains 4, 32, 36 or 60 valid rows. Only the last two
    // cases write from the second patch. Check the guard area after the output.
    for m in [1028, 1056, 1060, 1084] {
        let (n, k) = (1024, 1024);
        let mut a = vec![0f32; m * k];
        for i in 0..m {
            a[i * k + i % k] = 1.;
        }
        let b: Vec<_> = (0..k * n).map(|i| (i + 1) as f32).collect();
        let x = upload(d, ty, &a);
        let y = upload(d, ty, &b);
        let mut out = upload(d, ty, &vec![-1.; (m + 64) * n]);
        tile::gemm(d, ty, &mut out, &x, &y, (m, n, k)).unwrap();
        let got = download(d, ty, &out);
        for (i, row) in got[..m * n].chunks_exact(n).enumerate() {
            let start = i % k * n;
            assert_eq!(row, &b[start..start + n]);
        }
        assert!(got[m * n..].iter().all(|&x| x == -1.));
    }
}

#[test]
fn patch_projection_row_tails() {
    let Some(d) = device() else { return };
    if tile::F32Mode::current() == tile::F32Mode::F32 {
        for m in [40, 168, 208] {
            check_product(d, m, 768, 3072, 1);
        }
    }
}

fn check_product(d: &'static Device, m: usize, n: usize, k: usize, repeats: usize) {
    let ty = DType::F32;
    let mut random = Rng(0x162);

    let a: Vec<_> = (0..m * k).map(|_| random.next()).collect();
    let b: Vec<_> = (0..k * n).map(|_| random.next()).collect();
    let x = upload(d, ty, &a);
    let y = upload(d, ty, &b);
    let mut short = Buffer::new(d, m * n * 4 - 1).unwrap();
    assert!(tile::gemm(d, ty, &mut short, &x, &y, (m, n, k)).is_err());
    let mut out = Buffer::new(d, m * n * 4).unwrap();
    for _ in 0..repeats {
        tile::gemm(d, ty, &mut out, &x, &y, (m, n, k)).unwrap();
        let got = download(d, ty, &out);
        for (i, &v) in got.iter().enumerate() {
            let expected = (0..k).fold(0.0_f32, |acc, p| {
                a[(i / n) * k + p].mul_add(b[p * n + i % n], acc)
            });
            assert_eq!(v.to_bits(), expected.to_bits(), "{m}x{n}x{k} at {i}");
        }
    }
}

#[test]
fn encoder_input_bounds() {
    let Some(d) = device() else { return };
    let x = upload(d, DType::F32, &[1., -1., 1., -1.]);
    let view = View {
        buffer: &x,
        offset: 1,
        strides: &[2, -1],
    };
    let mut joined = upload(d, DType::F32, &[9.; 6]);
    assert!(kernels::copy_rows(d, &mut joined, view, &[2, 2], (2, 2, 3)).is_err());
    let invalid = View { offset: 0, ..view };
    assert!(kernels::copy_rows(d, &mut joined, invalid, &[2, 2], (1, 2, 3)).is_err());
    kernels::copy_rows(d, &mut joined, view, &[2, 2], (1, 2, 3)).unwrap();
    assert_eq!(download(d, DType::F32, &joined), [9., -1., 1., 9., -1., 1.]);

    let weight = upload(d, DType::F32, &[2., 3.]);
    let mut short = Buffer::new(d, 15).unwrap();
    assert!(kernels::rms_norm(d, &mut short, &x, &weight, false, (2, 2), 0.).is_err());
    assert!(kernels::rms_norm(d, &mut joined, &short, &weight, false, (2, 2), 0.).is_err());
    assert!(kernels::rms_norm(d, &mut joined, &x, &weight, false, (1, 4), 0.).is_err());
    kernels::rms_norm(d, &mut joined, &x, &weight, false, (2, 2), 0.).unwrap();
    assert_eq!(
        download(d, DType::F32, &joined),
        [2., -3., 2., -3., -1., 1.]
    );
}

#[test]
fn attention_encoder_layout() {
    let Some(d) = device() else { return };
    let (heads, n) = (20, 1500);
    let len = heads * n * 64;
    // Equal scores give a uniform mean. Encode the head and lane in every value.
    let zeros = upload(d, DType::F32, &vec![0.; len]);
    let values: Vec<_> = (0..len)
        .map(|i| (i / (n * 64) * 64 + i % 64) as f32)
        .collect();
    let v = upload(d, DType::F32, &values);
    let mut out = upload(d, DType::F32, &vec![-1.; len + 256]);
    kernels::attention(d, &mut out, [&zeros, &zeros, &v], (1, heads, n, n), 0.125).unwrap();
    let got = download(d, DType::F32, &out);
    for row in got[..len].chunks_exact(heads * 64) {
        assert!(row.iter().enumerate().all(|(i, &x)| x == i as f32));
    }
    assert!(got[len..].iter().all(|&x| x == -1.));
}

#[test]
fn attention_row_tails() {
    let Some(d) = device() else { return };
    let mut rng = Rng(0x75b4);
    for n in [1, 3, 4, 5, 15, 16, 17, 1499, 1500, 1501] {
        let (batch, heads) = if n < 32 { (2, 3) } else { (1, 1) };
        let len = batch * heads * n * 64;
        let [mut q, mut k, v] =
            std::array::from_fn(|_| (0..len).map(|_| rng.next() * 0.5).collect::<Vec<_>>());
        if n == 17 {
            // Equal logits followed by a large new maximum in the last tile.
            q[..64].fill(1.);
            k[..16 * 64].fill(-100.);
            k[16 * 64..17 * 64].fill(100.);
        }
        let buffers = [&q, &k, &v].map(|x| upload(d, DType::F32, x));
        let mut out = upload(d, DType::F32, &vec![-9.; len + 256]);
        kernels::attention(d, &mut out, buffers.each_ref(), (batch, heads, n, n), 0.125).unwrap();
        let got = download(d, DType::F32, &out);
        assert!(got[len..].iter().all(|&x| x == -9.));
        // Independent dense f64 softmax. Input BHLD, output BLHD.
        for (row, query) in q.chunks_exact(64).enumerate() {
            let group = row / n;
            let start = group * n * 64;
            let mut scores: Vec<f64> = k[start..start + n * 64]
                .chunks_exact(64)
                .map(|key| {
                    query
                        .iter()
                        .zip(key)
                        .map(|(&a, &b)| f64::from(a) * f64::from(b))
                        .sum::<f64>()
                        * 0.125
                })
                .collect();
            let peak = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            for score in &mut scores {
                *score = (*score - peak).exp();
            }
            let denom = scores.iter().sum::<f64>();
            let dst = ((group / heads * n + row % n) * heads + group % heads) * 64;
            let mut expected = [0.; 64];
            for (value, score) in v[start..start + n * 64].chunks_exact(64).zip(scores) {
                for (sum, &x) in expected.iter_mut().zip(value) {
                    *sum += f64::from(x) * score;
                }
            }
            for (i, sum) in expected.into_iter().enumerate() {
                let want = sum / denom;
                let delta = (f64::from(got[dst + i]) - want).abs();
                assert!(
                    delta <= 1e-4 * (1. + want.abs()),
                    "n={n} row={row} lane={i} delta={delta}"
                );
            }
        }
    }
}

#[test]
fn attention_bounds() {
    let Some(d) = device() else { return };
    let q = upload(d, DType::F32, &[1.; 3 * 64]);
    let k = upload(d, DType::F32, &[1.; 2 * 64]);
    let mut values = [3.; 2 * 64];
    values[64..].fill(5.);
    let v = upload(d, DType::F32, &values);
    let mut out = Buffer::new(d, 3 * 64 * 4).unwrap();
    let mut short = Buffer::new(d, 2 * 64 * 4 - 1).unwrap();
    let shape = (1, 1, 3, 2);
    for operands in [[&short, &k, &v], [&q, &short, &v], [&q, &k, &short]] {
        assert!(kernels::attention(d, &mut out, operands, shape, 1.).is_err());
    }
    let inputs = [&q, &k, &v];
    for pitch in [0, 1, 3, usize::MAX] {
        assert!(
            kernels::pitched_attention(d, &mut out, inputs, [1, 1, 1, 1, 2, 64], pitch, true, 1.)
                .is_err()
        );
    }
    assert!(kernels::attention(d, &mut short, inputs, shape, 1.).is_err());
    for invalid in [(0, 1, 3, 2), (1, 1, 3, 0), (usize::MAX, 2, 3, 2)] {
        assert!(kernels::attention(d, &mut out, inputs, invalid, 1.).is_err());
    }
    for dims in [
        [1, 1, 1, 3, 2, 64], // more queries than keys
        [1, 1, 0, 1, 1, 64],
        [1, 3, 2, 1, 1, 64],
        [1, 1, 1, 1, 1, 32],
        [1, 1, 1, 1, 2, 128], // short KV
        [1, 1, 1, 1, 1, 256], // short output
    ] {
        assert!(kernels::grouped_attention(d, &mut out, inputs, dims, true, 1.).is_err());
    }
    kernels::attention(d, &mut out, inputs, shape, 1.).unwrap();
    assert_eq!(download(d, DType::F32, &out), [4.; 3 * 64]);

    // Each batch and head carries a different value. Adjacent output rows
    // must cycle through heads before advancing time.
    let q = upload(d, DType::F32, &[1.; 12 * 64]);
    let tags: Vec<_> = (0..4).flat_map(|i| [i as f32; 64]).collect();
    let v = upload(d, DType::F32, &tags);
    let mut out = Buffer::new(d, 12 * 64 * 4).unwrap();
    kernels::attention(d, &mut out, [&q, &v, &v], (2, 2, 3, 1), 1.).unwrap();
    for (i, row) in download(d, DType::F32, &out).chunks_exact(64).enumerate() {
        assert_eq!(row, [(i / 6 * 2 + i % 2) as f32; 64]);
    }
}

#[test]
fn cached_grouped_attention() {
    let Some(d) = device() else { return };
    for width in [64, 128, 256] {
        let q = upload(d, DType::F32, &vec![1.; 2 * 8 * 3 * width]);
        let k = upload(d, DType::F32, &vec![1.; 2 * 2 * 7 * width]);
        let tags: Vec<_> = (0..28)
            .flat_map(|i| std::iter::repeat_n(i as f32, width))
            .collect();
        let v = upload(d, DType::F32, &tags);
        let mut out = Buffer::new(d, 2 * 8 * 3 * width * 4).unwrap();
        kernels::grouped_attention(
            d,
            &mut out,
            [&q, &k, &v],
            [2, 8, 2, 3, 7, width],
            true,
            0.125,
        )
        .unwrap();
        // Physical BLHD output. The visible lengths are 5, 6 and 7.
        for (i, row) in download(d, DType::F32, &out)
            .chunks_exact(width)
            .enumerate()
        {
            let kv = i / 24 * 2 + i % 8 / 4;
            let expected = (7 * kv + 2) as f32 + 0.5 * (i / 8 % 3) as f32;
            assert!(row.iter().all(|&x| (x - expected).abs() < 1e-5));
        }
    }
}

#[test]
fn packed_bounds() {
    let Some(d) = device() else { return };
    let x = upload(d, DType::F32, &[1.; 64]);
    let w = upload(d, DType::F32, &[0.; 8]);
    let param = upload(d, DType::F32, &[1.]);
    let mut out = Buffer::new(d, 4).unwrap();
    let mut short = Buffer::new(d, 3).unwrap();
    let args = [(&x, 0), (&w, 0), (&param, 0), (&param, 0)];
    let dims = [1, 1, 64];
    for i in 0..4 {
        let mut bad = args;
        bad[i].1 = 1;
        assert!(kernels::affine4(d, &mut out, bad, DType::F32, dims).is_err());
    }
    assert!(kernels::affine4(d, &mut short, args, DType::F32, dims).is_err());
    assert!(kernels::affine4(d, &mut out, args, DType::F32, [1, 1, 63]).is_err());
    assert!(kernels::affine4(d, &mut out, args, DType::F16, dims).is_err());
    assert!(kernels::convert(d, &mut short, (&param, 0), [DType::BF16, DType::F32], 1).is_err());
}

#[test]
fn split_decode_attention() {
    let Some(d) = device() else { return };
    let mut rng = Rng(42);
    for n in [31, 32, 33, 63, 64, 65, 129, 511, 512, 575, 1025] {
        let heads = 8;
        let batch = match n {
            63 => 9,
            64 => 8,
            _ => 2,
        };
        let kv = if n % 2 == 0 { 1 } else { 2 };
        let pitch = if n == 65 { n } else { n + 7 };
        let scale = if n == 129 { 1.0 } else { 0.125 };
        let q: Vec<_> = (0..batch * heads * 64).map(|_| rng.next()).collect();
        let mut cache = || {
            (0..batch * kv * pitch * 64)
                .map(|i| {
                    if i / 64 % pitch < n {
                        rng.next()
                    } else {
                        f32::NAN
                    }
                })
                .collect::<Vec<_>>()
        };
        let k = cache();
        let v = cache();
        let [dq, dk, dv] = [&q, &k, &v].map(|x| upload(d, DType::F32, x));
        let mut out = Buffer::new(d, q.len() * 4).unwrap();
        kernels::pitched_attention(
            d,
            &mut out,
            [&dq, &dk, &dv],
            [batch, heads, kv, 1, n, 64],
            pitch,
            n % 2 == 0,
            scale,
        )
        .unwrap();
        d.synchronize().unwrap();
        let result = download(d, DType::F32, &out);
        for (row, query) in q.chunks_exact(64).enumerate() {
            let base = row / (heads / kv) * pitch * 64;
            let logits: Vec<_> = k[base..base + n * 64]
                .chunks_exact(64)
                .map(|key| {
                    query
                        .iter()
                        .zip(key)
                        .map(|(&x, &y)| f64::from(x) * f64::from(y))
                        .sum::<f64>()
                        * f64::from(scale)
                })
                .collect();
            let max = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let mut sum = 0.;
            let mut acc = [0.; 64];
            for (score, value) in logits.iter().zip(v[base..].chunks_exact(64)) {
                let w = (score - max).exp();
                sum += w;
                for (a, &x) in acc.iter_mut().zip(value) {
                    *a += w * f64::from(x);
                }
            }
            for (col, a) in acc.iter().enumerate() {
                let actual = result[row * 64 + col];
                let expected = a / sum;
                assert!(
                    (f64::from(actual) - expected).abs() < 2e-5,
                    "{n} keys row {row} col {col}: {actual} vs {expected}"
                );
            }
        }
    }
}
