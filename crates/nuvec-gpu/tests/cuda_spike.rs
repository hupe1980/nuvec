//! Hardware differential tests for the CUDA runtime, and its kernels.

#![cfg(all(feature = "cuda", target_os = "linux"))]

use half::{bf16, f16};
use nuvec_gpu::cuda::arrays::{self, Axis};
use nuvec_gpu::cuda::elementwise::Element;
use nuvec_gpu::cuda::kernels::{self, Attention, Stack, View};
use nuvec_gpu::cuda::layers;
use nuvec_gpu::cuda::ptx::DType;
use nuvec_gpu::cuda::{Buffer, Combine, Device, Format, Packing, Tile};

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

/// A buffer from its start.
fn start(b: &Buffer) -> (&Buffer, usize) {
    (b, 0)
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

#[test]
fn products_match_the_cpu() {
    let Some(d) = device() else { return };
    let mut rng = Rng(13);
    let types = DTYPES.map(|dtype| (dtype, false));
    for (dtype, tf32) in types.into_iter().chain([(DType::F32, true)]) {
        for (m, n, k) in [
            (1, 1, 1),
            (17, 33, 65),
            (1, 8, 8),
            (64, 64, 32),
            (65, 72, 40),
            (128, 128, 128),
            (255, 129, 77),
            (2000, 1800, 72),
            (2000, 1801, 71),
            (300, 1000, 513),
            (1024, 1024, 1024),
            (3, 66, 80),
            (16, 200, 72),
        ] {
            let a: Vec<f32> = (0..m * k).map(|_| round(dtype, rng.next())).collect();
            let b: Vec<f32> = (0..k * n).map(|_| round(dtype, rng.next())).collect();
            let [ba, bb] = [&a, &b].map(|v| guarded(d, dtype, v, f32::NAN));
            let turned: Vec<f32> = (0..n * k).map(|i| b[i % k * n + i / k]).collect();
            let turned = guarded(d, dtype, &turned, f32::NAN);
            for (right, transposed) in [(&bb, false), (&turned, true)] {
                let (x, y, dims) = ((&ba, 0), (right, 0), (m, n, k));
                if transposed && !kernels::takes_transposed(dtype, [x, y], dims, tf32) {
                    continue;
                }
                let mut out = guarded(d, dtype, &vec![0.; m * n], -1.);
                kernels::gemm(d, dtype, (&mut out, 0), [x, y], transposed, dims, tf32)
                    .unwrap_or_else(|e| panic!("{dtype:?} {m}×{n}×{k}: {e}"));
                let got = download(d, dtype, &out);
                assert!(got[m * n..].iter().all(|&x| x == -1.));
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
                        + scale * if tf32 && m > 8 { 1e-3 } else { 0. }
                        + want.abs()
                            * match dtype {
                                DType::F32 => 1e-6,
                                DType::F16 => 1e-3,
                                DType::BF16 => 8e-3,
                            };
                    assert!(
                        (f64::from(got[i * n + j]) - want).abs() <= tol + 1e-5,
                        "{dtype:?} {m}×{n}×{k} {transposed} [{i},{j}]: {} vs {want}",
                        got[i * n + j]
                    );
                }
            }
        }
    }
}

#[test]
fn small_batch_products() {
    let Some(d) = device() else { return };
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
        (300, 517, 131),
        (132, 1100, 68),
        (2049, 1026, 33),
    ] {
        check_product(d, m, n, k, 3);
    }
}

#[test]
fn tall_projection_row_tails() {
    let Some(d) = device() else { return };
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
        kernels::gemm(
            d,
            ty,
            (&mut out, 0),
            [(&x, 0), (&y, 0)],
            false,
            (m, n, k),
            false,
        )
        .unwrap();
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
    for m in [40, 168, 208] {
        check_product(d, m, 768, 3072, 1);
    }
}

/// `v` with `SPARE` elements of `guard` behind it.
fn guarded(d: &'static Device, dtype: DType, v: &[f32], guard: f32) -> Buffer {
    upload(d, dtype, &[v, &[guard; SPARE]].concat())
}

const SPARE: usize = 300;

fn check_product(d: &'static Device, m: usize, n: usize, k: usize, repeats: usize) {
    let ty = DType::F32;
    let mut random = Rng(0x162);

    let a: Vec<_> = (0..m * k).map(|_| random.next()).collect();
    let b: Vec<_> = (0..k * n).map(|_| random.next()).collect();
    // Reading behind an input gives NaN; writing behind the output changes a guard.
    let [x, y] = [&a, &b].map(|v| guarded(d, ty, v, f32::NAN));
    let mut short = Buffer::new(d, m * n * 4 - 1).unwrap();
    assert!(
        kernels::gemm(
            d,
            ty,
            (&mut short, 0),
            [(&x, 0), (&y, 0)],
            false,
            (m, n, k),
            false
        )
        .is_err()
    );
    let mut out = guarded(d, ty, &vec![0.; m * n], -1.);
    for _ in 0..repeats {
        kernels::gemm(
            d,
            ty,
            (&mut out, 0),
            [(&x, 0), (&y, 0)],
            false,
            (m, n, k),
            false,
        )
        .unwrap();
        let got = download(d, ty, &out);
        assert!(got[m * n..].iter().all(|&x| x == -1.));
        for (i, &v) in got[..m * n].iter().enumerate() {
            let expected = (0..k).fold(0.0_f32, |acc, p| {
                a[(i / n) * k + p].mul_add(b[p * n + i % n], acc)
            });
            assert_eq!(v.to_bits(), expected.to_bits(), "{m}x{n}x{k} at {i}");
        }
    }
}

/// Blocks nobody asks for leave a full cache, and the sizes in use stay.
#[test]
fn a_full_cache_serves_the_sizes_in_use() {
    let Some(d) = device() else { return };
    const MIB: usize = 1 << 20;
    d.clear_cache();
    let old = d.set_cache_limit(64 * MIB);
    drop([(); 40].map(|()| Buffer::new(d, 3 * MIB).unwrap()));
    let step = || drop([1, 2, 4, 8].map(|n| Buffer::new(d, n * MIB).unwrap()));
    (0..20).for_each(|_| step());
    let before = d.memory().system_allocations;
    (0..1000).for_each(|_| step());
    let after = d.memory();
    d.set_cache_limit(old);
    assert_eq!(after.system_allocations, before);
    assert!(after.cache <= 64 * MIB);
}

fn pair(out: &mut [Buffer]) -> [&mut Buffer; 2] {
    let [a, b] = out else { panic!("two outputs") };
    [a, b]
}

/// Nothing is launched if an operand or output is one element short.
#[test]
fn layers_stay_inside_their_buffers() {
    let Some(d) = device() else { return };
    let ty = DType::F32;
    // Runs with all operands whole, and with each a value short.
    let check = |sizes: &[usize], f: &dyn Fn(&mut [Buffer]) -> bool| {
        for short in (0..=sizes.len()).rev() {
            let buffer =
                |(i, &n): (usize, &usize)| upload(d, ty, &vec![0.5; n - usize::from(i == short)]);
            let mut all: Vec<Buffer> = sizes.iter().enumerate().map(buffer).collect();
            assert_eq!(f(&mut all), short == sizes.len(), "operand {short}");
        }
    };
    let of = layers::GatedDelta {
        dtype: ty,
        small: [ty; 3],
        width: 32,
        wide_gate: true,
        steps: true,
    };
    let dims = layers::DeltaDims {
        batch: 2,
        length: 3,
        heads: [1, 2],
        values: 5,
    };
    let state = 2 * 2 * 5 * 32;
    let sizes = [60, 3 * state, 192, 192, 60, 384, 12, state];
    check(&sizes, &|all| {
        let (out, inputs) = all.split_at_mut(2);
        let operands = std::array::from_fn(|i| (&inputs[i], 0));
        layers::gated_delta(d, of, pair(out), operands, dims).is_ok()
    });
    check(&[42, 18, 42, 12, 18], &|all| {
        let (out, inputs) = all.split_at_mut(2);
        let operands = std::array::from_fn(|i| (&inputs[i], 0));
        layers::causal_conv(d, ty, true, pair(out), operands, [2, 7, 3, 4]).is_ok()
    });
    check(&[15, 15, 5, 1], &|all| {
        let (out, rest) = all.split_at_mut(1);
        let scales = [((&rest[1], 0), false), ((&rest[2], 0), true)];
        layers::layer_norm(d, ty, &mut out[0], (&rest[0], 0), scales, [3, 5], 1e-5).is_ok()
    });
    let mut out = [(); 2].map(|()| upload(d, ty, &[0.; 64]));
    let x = upload(d, ty, &[0.; 64]);
    for (width, heads) in [
        (0, [1, 1]),
        (33, [1, 1]),
        (512, [1, 1]),
        (32, [2, 3]),
        (32, [0, 1]),
    ] {
        let of = layers::GatedDelta { width, ..of };
        let dims = layers::DeltaDims { heads, ..dims };
        let [y, next] = out.each_mut();
        assert!(layers::gated_delta(d, of, [y, next], [(&x, 0); 6], dims).is_err());
    }
}

/// Nothing is launched on a view, index axis or extent that leaves its buffer.
#[test]
fn operands_stay_inside_their_buffers() {
    let Some(d) = device() else { return };
    let ty = DType::F32;
    let x = upload(d, ty, &[1., -1., 1., -1.]);
    let view = View {
        buffer: &x,
        offset: 1,
        strides: &[2, -1],
    };
    let mut out = upload(d, ty, &[9.; 6]);
    let shape = [2, 2];
    let row = [3, 1];
    assert!(arrays::copy(d, 4, &shape, &mut out, Some((2, &row)), view).is_err());
    let low = View { offset: 0, ..view };
    assert!(arrays::copy(d, 4, &shape, &mut out, Some((1, &row)), low).is_err());
    let far = View {
        offset: usize::MAX,
        ..view
    };
    assert!(arrays::copy(d, 4, &shape, &mut out, None, far).is_err());
    arrays::copy(d, 4, &shape, &mut out, Some((1, &row)), view).unwrap();
    assert_eq!(download(d, ty, &out), [9., -1., 1., 9., -1., 1.]);

    let f = Element::F32;
    for (first, rows) in [(0, [2, 3]), (1, [2, 2])] {
        let x = (&x, first);
        assert!(arrays::reduce(d, Combine::Sum, f, &mut out, x, rows).is_err());
        assert!(arrays::arg_reduce(d, f, false, &mut out, x, rows).is_err());
        assert!(arrays::scan(d, Combine::Sum, f, true, &mut out, x, rows).is_err());
        assert!(arrays::arg_sort(d, f, &mut out, x, rows).is_err());
    }
    let index = |extent, step| {
        let source = View {
            offset: 0,
            strides: &[0],
            ..view
        };
        (source, Axis { extent, step })
    };
    let at = || (Element::U32, index(1, 1).0);
    assert!(arrays::gather(d, 4, &mut out, &[4], index(5, 1), at()).is_err());
    assert!(arrays::gather(d, 4, &mut out, &[4], index(3, 2), at()).is_err());
    assert!(arrays::gather(d, 4, &mut out, &[4], index(0, 1), at()).is_err());
    let place = (&[0][..], Axis { extent: 7, step: 1 });
    let updates = index(1, 1).0;
    assert!(arrays::scatter(d, f, None, &mut out, place, &[4], at(), updates).is_err());
    let packed = (ty, Packing::Affine(4), 32);
    let [codes, scales] = [(&x, 0), (&x, 0)];
    assert!(arrays::unpack(d, packed, &mut out, codes, scales, Some(scales), 32).is_err());
    assert!(arrays::small_products(d, ty, &mut out, codes, codes, [2, 2, 1, 2]).is_err());

    let mut product = |count, steps| {
        let dims = (1, 1, 2);
        let stack = Stack { count, steps };
        kernels::gemm_stack(d, ty, (&mut out, 0), [codes; 2], false, dims, false, stack)
    };
    for (count, steps) in [
        (0, [0; 2]),
        (3, [2, 0]),
        (3, [0, 2]),
        (7, [0; 2]),
        (usize::MAX, [2; 2]),
    ] {
        assert!(product(count, steps).is_err(), "{count} {steps:?}");
    }
    product(2, [2, 0]).unwrap();
    assert_eq!(download(d, ty, &out)[..2], [2., 2.]);

    let weight = upload(d, ty, &[2., 3.]);
    let mut short = Buffer::new(d, 15).unwrap();
    let norm = |out: &mut Buffer, x: &Buffer, rows| {
        kernels::rms_norm(d, ty, out, (x, 0), (&weight, 0), false, rows, 0., None)
    };
    assert!(norm(&mut short, &x, (2, 2)).is_err());
    assert!(norm(&mut out, &short, (2, 2)).is_err());
    assert!(norm(&mut out, &x, (1, 4)).is_err());
    norm(&mut out, &x, (2, 2)).unwrap();
    assert_eq!(download(d, ty, &out), [2., -3., 2., -3., -1., 1.]);
    assert!(Buffer::new(d, usize::MAX).is_err());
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
    let op = Attention::new([&zeros, &zeros, &v].map(start), [1, heads, heads, n, n, 64]);
    kernels::attention(d, DType::F32, &mut out, &op).unwrap();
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
        let dims = [batch, heads, heads, n, n, 64];
        let op = Attention {
            scale: 0.125,
            ..Attention::new(buffers.each_ref().map(start), dims)
        };
        kernels::attention(d, DType::F32, &mut out, &op).unwrap();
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
    let dims = [1, 1, 1, 3, 2, 64];
    let run = |out: &mut Buffer, op: &Attention<'_>| kernels::attention(d, DType::F32, out, op);
    for operands in [[&short, &k, &v], [&q, &short, &v], [&q, &k, &short]] {
        assert!(run(&mut out, &Attention::new(operands.map(start), dims)).is_err());
    }
    let inputs = [&q, &k, &v].map(start);
    let causal = Attention {
        causal: true,
        ..Attention::new(inputs, [1, 1, 1, 1, 2, 64])
    };
    for pitch in [0, 1, 3, usize::MAX] {
        assert!(run(&mut out, &Attention { pitch, ..causal }).is_err());
    }
    let window = Some(0);
    assert!(run(&mut out, &Attention { window, ..causal }).is_err());
    let window = Some(1);
    let open = Attention::new(inputs, dims);
    assert!(run(&mut out, &Attention { window, ..open }).is_err());
    let sinks = Some((&q, 3 * 64));
    assert!(run(&mut out, &Attention { sinks, ..open }).is_err());
    assert!(run(&mut short, &open).is_err());
    for [batch, heads, queries, keys] in [[0, 1, 3, 2], [1, 1, 3, 0], [usize::MAX, 2, 3, 2]] {
        let dims = [batch, heads, heads, queries, keys, 64];
        assert!(run(&mut out, &Attention::new(inputs, dims)).is_err());
    }
    for dims in [
        [1, 1, 1, 3, 2, 64], // more queries than keys
        [1, 1, 0, 1, 1, 64],
        [1, 3, 2, 1, 1, 64],
        [1, 1, 1, 1, 1, 32],
        [1, 1, 1, 1, 2, 128], // short KV
        [1, 1, 1, 1, 1, 256], // short output
    ] {
        let op = Attention {
            causal: true,
            ..Attention::new(inputs, dims)
        };
        assert!(run(&mut out, &op).is_err());
    }
    run(&mut out, &open).unwrap();
    assert_eq!(download(d, DType::F32, &out), [4.; 3 * 64]);

    // Each batch and head carries a different value. Adjacent output rows
    // must cycle through heads before advancing time.
    let q = upload(d, DType::F32, &[1.; 12 * 64]);
    let tags: Vec<_> = (0..4).flat_map(|i| [i as f32; 64]).collect();
    let v = upload(d, DType::F32, &tags);
    let mut out = Buffer::new(d, 12 * 64 * 4).unwrap();
    let op = Attention::new([&q, &v, &v].map(start), [2, 2, 2, 3, 1, 64]);
    run(&mut out, &op).unwrap();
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
        let op = Attention {
            causal: true,
            scale: 0.125,
            ..Attention::new([&q, &k, &v].map(start), [2, 8, 2, 3, 7, width])
        };
        kernels::attention(d, DType::F32, &mut out, &op).unwrap();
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

/// Affine weights in groups of 64.
fn affine(
    d: &'static Device,
    out: &mut Buffer,
    [x, codes, scales, biases]: [(&Buffer, usize); 4],
    (dtype, bits): (DType, u32),
    dims: [usize; 3],
    tf32: bool,
) -> nuvec_gpu::cuda::Result<()> {
    let product = kernels::Packed {
        x,
        codes,
        scales,
        biases: Some(biases),
        format: Format {
            packing: Packing::Affine(bits),
            group: 64,
        },
        gather: None,
    };
    kernels::packed(d, out, &product, dtype, dims, tf32)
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
        assert!(affine(d, &mut out, bad, (DType::F32, 4), dims, false).is_err());
    }
    assert!(affine(d, &mut short, args, (DType::F32, 4), dims, false).is_err());
    assert!(affine(d, &mut out, args, (DType::F32, 4), [1, 1, 63], false).is_err());
    assert!(affine(d, &mut out, args, (DType::F16, 9), dims, false).is_err());
}

/// Prefill attention over grouped heads, batches, causal prefixes, windows, sinks and spare
/// cache slots, against
/// an f64 softmax, row by row and on the tensor cores.
#[test]
fn prefill_attention() {
    let Some(d) = device() else { return };
    let mut rng = Rng(11);
    let shapes = [
        (1, 40),
        (3, 70),
        (8, 8),
        (9, 9),
        (16, 16),
        (17, 24),
        (33, 40),
        (40, 129),
        (130, 130),
        // Keys for several stretches: the last one short, and rows that see none of it.
        // Few queries with many scores.
        (8, 1400),
        (9, 521),
        (17, 1100),
    ];
    let types = [
        (64, DType::F32),
        (128, DType::F32),
        (128, DType::BF16),
        (128, DType::F16),
        (64, DType::F16),
        (256, DType::BF16),
        (256, DType::F16),
        (256, DType::F32),
    ];
    for ((width, dtype), (nq, nk)) in types.into_iter().flat_map(|w| shapes.map(|n| (w, n))) {
        // Half types take values on a grid they hold. F32 takes all bits.
        let mut next = || match dtype {
            DType::F32 => rng.next(),
            _ => (rng.next() * 32.).round() / 32.,
        };
        let (batch, heads, kv) = (2, 6, if nq % 2 == 0 { 2 } else { 3 });
        let (pitch, scale) = (nk + 3, 0.125);
        let q: Vec<f32> = (0..batch * heads * nq * width).map(|_| next()).collect();
        // Unused slots hold NaN: reading one shows in the result.
        let mut cache = || -> Vec<f32> {
            (0..batch * kv * pitch * width)
                .map(|i| {
                    if i / width % pitch < nk {
                        next()
                    } else {
                        f32::NAN
                    }
                })
                .collect()
        };
        let (k, v) = (cache(), cache());
        let inputs = [&q, &k, &v].map(|x| upload(d, dtype, x));
        let extra = [-1.5f32, -0.5, 0., 0.5, 1., 2.];
        let sinks = upload(d, dtype, &extra);
        for (causal, tf32, window, sunk) in [
            (false, false, None, false),
            (false, true, None, true),
            (true, true, None, false),
            (true, false, None, true),
            (true, false, Some(1), false),
            (true, false, Some(5), true),
            (true, false, Some(23), false),
            (true, false, Some(600), true),
        ] {
            let mut out = upload(d, dtype, &vec![-9.; q.len() + 64]);
            let dims = [batch, heads, kv, nq, nk, width];
            let op = Attention {
                pitch,
                causal,
                window,
                sinks: sunk.then_some((&sinks, 0)),
                scale,
                tf32,
                ..Attention::new(inputs.each_ref().map(start), dims)
            };
            kernels::attention(d, dtype, &mut out, &op).unwrap();
            let got = download(d, dtype, &out);
            assert!(got[q.len()..].iter().all(|&x| x == -9.));
            let half = dtype != DType::F32;
            let tolerance = if half {
                6e-3
            } else if nq < 9 && nk < 1000 {
                1e-5
            } else if !tf32 {
                // Tensor cores truncate: each of a score's 48 sums loses up to 2^-23 of it, all
                // in one direction. That is 2.3e-5 for a partial score of 4.
                3e-5
            } else {
                // Eleven bits per factor move a score of up to 128 products by 4e-3.
                5e-3
            };
            for (row, query) in q.chunks_exact(width).enumerate() {
                let (group, position) = (row / nq, row % nq);
                let base = group / (heads / kv) * pitch * width;
                let seen = if causal { nk - nq + position + 1 } else { nk };
                let first = window.map_or(0, |w| seen - seen.min(w));
                let logits: Vec<f64> = k[base + first * width..base + seen * width]
                    .chunks_exact(width)
                    .map(|key| {
                        let products = query.iter().zip(key);
                        let dot: f64 = products.map(|(&a, &b)| f64::from(a) * f64::from(b)).sum();
                        dot * f64::from(scale)
                    })
                    .collect();
                let sink = match sunk {
                    true => f64::from(extra[group % heads]),
                    false => f64::NEG_INFINITY,
                };
                let peak = logits.iter().copied().fold(sink, f64::max);
                let weights: Vec<f64> = logits.iter().map(|x| (x - peak).exp()).collect();
                let total: f64 = weights.iter().sum::<f64>() + (sink - peak).exp();
                let start = ((group / heads * nq + position) * heads + group % heads) * width;
                for (i, &x) in got[start..start + width].iter().enumerate() {
                    let values = weights.iter().enumerate();
                    let sum: f64 = values
                        .map(|(key, w)| w * f64::from(v[base + (first + key) * width + i]))
                        .sum();
                    let delta = (f64::from(x) - sum / total).abs();
                    assert!(
                        delta < tolerance,
                        "{dtype:?}, width {width}, {nq} x {nk}, causal {causal}, tf32 {tf32}, \
                         window {window:?}, sinks {sunk}, row {row}, feature {i}: {delta}"
                    );
                }
            }
        }
    }
}

/// Random bits, in f32 words for [`upload`].
fn random_words(rng: &mut Rng, len: usize) -> Vec<f32> {
    (0..len)
        .map(|_| f32::from_bits(rng.next().to_bits().wrapping_mul(2_654_435_761)))
        .collect()
}

/// Code `i` of packed `words`.
fn code(words: &[f32], bits: u32, i: usize) -> u32 {
    let at = i * bits as usize;
    words[at / 32].to_bits() >> (at % 32) & ((1 << bits) - 1)
}

/// Up to eight rows have the bits each has alone, at any offset, and the values of the dense
/// product.
#[test]
fn packed_rows_keep_their_bits() {
    let Some(d) = device() else { return };
    for k in [192, 4096] {
        packed_rows(d, k);
    }
}

fn packed_rows(d: &'static Device, k: usize) {
    let (mut rng, n) = (Rng(7), 5);
    let codes = random_words(&mut rng, n * k / 4);
    let scales: Vec<f32> = (0..n * k / 64)
        .map(|i| 0.125 + (i % 15) as f32 / 64.)
        .collect();
    let biases: Vec<f32> = (0..n * k / 64)
        .map(|i| (i % 15) as f32 / 32. - 0.75)
        .collect();
    let words = upload(d, DType::F32, &codes);
    for (dtype, bits) in DTYPES.into_iter().flat_map(|t| [(t, 4), (t, 8)]) {
        let [s, b] = [&scales, &biases].map(|v| upload(d, dtype, v));
        for m in [1, 2, 3, 4, 5, 8] {
            for offset in [0, 1] {
                let x: Vec<f32> = (0..offset + m * k).map(|_| rng.next()).collect();
                let input = upload(d, dtype, &x);
                let product = |first: usize, rows: usize| {
                    let mut out = Buffer::new(d, rows * n * dtype.size()).unwrap();
                    affine(
                        d,
                        &mut out,
                        [(&input, offset + first * k), (&words, 0), (&s, 0), (&b, 0)],
                        (dtype, bits),
                        [rows, n, k],
                        false,
                    )
                    .unwrap();
                    d.synchronize().unwrap();
                    download(d, dtype, &out)
                };
                let all = product(0, m);
                let x = &download(d, dtype, &input)[offset..];
                for (row, got) in all.chunks_exact(n).enumerate() {
                    assert_eq!(
                        got,
                        product(row, 1),
                        "{dtype:?}, {bits} bits, row {row} of {m}"
                    );
                    for (col, &got) in got.iter().enumerate() {
                        let want: f64 = (0..k)
                            .map(|j| {
                                let code = code(&codes, bits, col * k + j);
                                let group = (col * k + j) / 64;
                                let weight = f64::from(code) * f64::from(scales[group])
                                    + f64::from(biases[group]);
                                weight * f64::from(x[row * k + j])
                            })
                            .sum();
                        let tolerance = match dtype {
                            DType::F32 => 1e-3,
                            _ => 1. + want.abs() / 128.,
                        } * if bits == 8 { 16. } else { 1. }
                            * (k / 192) as f64;
                        assert!((f64::from(got) - want).abs() < tolerance, "{got} vs {want}");
                    }
                }
            }
        }
    }
}

/// Products of `m` rows for each of `rows` with weights `[n, k]`, against f64 sums. Guard rows
/// catch writes past the end, and offsets move the input off its alignment.
fn check_packed(
    d: &'static Device,
    rng: &mut Rng,
    (dtype, tf32, bits): (DType, bool, u32),
    (n, k): (usize, usize),
    rows: &[usize],
) {
    // Half inputs on their grid; f32 inputs use all their bits.
    let grid = |v: f32| match dtype {
        DType::F32 => v,
        _ => (v * 64.).round() / 64.,
    };
    let codes = random_words(rng, n * k * bits as usize / 32);
    let scales: Vec<f32> = (0..n * k / 64).map(|i| (1 + i % 7) as f32 / 256.).collect();
    let biases: Vec<f32> = (0..n * k / 64)
        .map(|i| (i % 5) as f32 / 32. - 0.125)
        .collect();
    let weights: Vec<f64> = (0..n * k)
        .map(|i| {
            let code = f64::from(code(&codes, bits, i));
            code * f64::from(scales[i / 64]) + f64::from(biases[i / 64])
        })
        .collect();
    let words = upload(d, DType::F32, &codes);
    let [s, b] = [&scales, &biases].map(|v| upload(d, dtype, v));
    for &m in rows {
        let offset = m % 2;
        let x: Vec<f32> = (0..offset + m * k).map(|_| grid(rng.next())).collect();
        let input = upload(d, dtype, &x);
        let mut out = upload(d, dtype, &vec![42.; (m + 64) * n]);
        let args = [(&input, offset), (&words, 0), (&s, 0), (&b, 0)];
        affine(d, &mut out, args, (dtype, bits), [m, n, k], tf32).unwrap();
        let result = download(d, dtype, &out);
        assert!(result[m * n..].iter().all(|&v| v == 42.), "{m} × {n}");
        for (i, &got) in result[..m * n].iter().enumerate() {
            let (row, col) = (i / n, i % n);
            let (mut want, mut size) = (0., 0.);
            for (&x, w) in x[offset + row * k..][..k].iter().zip(&weights[col * k..]) {
                let term = f64::from(x) * w;
                want += term;
                size += term.abs();
            }
            // TF32 rounds a factor by up to 2⁻¹¹. Half types round weights and results.
            let bound = match dtype {
                DType::F32 => size * if tf32 { 5e-4 } else { 3e-6 },
                DType::F16 => (want.abs() + size) / 1024.,
                DType::BF16 => (want.abs() + size) / 256.,
            };
            assert!(
                (f64::from(got) - want).abs() <= bound,
                "{dtype:?}, {bits} bits, {m} × {n}, row {row}, column {col}: {got} vs {want}"
            );
        }
    }
}

/// Many rows take the tensor cores with full f32 factors, or rounded ones with TF32.
#[test]
fn packed_tensor_products() {
    let Some(d) = device() else { return };
    let mut rng = Rng(11);
    for (dtype, tf32) in [
        (DType::F32, false),
        (DType::F32, true),
        (DType::BF16, false),
        (DType::F16, false),
    ] {
        for bits in [4, 8] {
            for dims in [(8, 64), (48, 192), (96, 576), (640, 320), (4000, 64)] {
                let rows = [9, 16, 17, 33, 64, 65, 130];
                check_packed(d, &mut rng, (dtype, tf32, bits), dims, &rows);
            }
        }
    }
}

/// Every shape of block, through the smallest ragged product that takes it on this GPU.
#[test]
fn packed_blocks_of_every_shape() {
    let Some(d) = device() else { return };
    let mut rng = Rng(12);
    let mut shapes: Vec<(usize, usize, Tile)> = Vec::new();
    let rows = [48, 64, 150, 170, 200, 258, 300, 390, 520, 650, 780, 1030];
    let mut products: Vec<_> = rows
        .into_iter()
        .flat_map(|m| [129, 301, 1001, 2049, 3001, 4001, 6001, 8001].map(|n| (m, n)))
        .collect();
    products.sort_by_key(|(m, n)| m * n);
    for (m, n) in products {
        let processors = d.info().multiprocessors;
        let tile = Tile::packed(m, n, 4, None, processors).unwrap();
        if shapes.iter().all(|(.., seen)| *seen != tile) {
            shapes.push((m, n, tile));
        }
    }
    assert_eq!(shapes.len(), 5, "{shapes:?}");
    for (m, n, _) in shapes {
        for (dtype, bits) in [(DType::BF16, 4), (DType::BF16, 8), (DType::F16, 4)] {
            check_packed(d, &mut rng, (dtype, false, bits), (n, 192), &[m]);
        }
    }
}

#[test]
fn split_decode_attention() {
    let Some(d) = device() else { return };
    let mut rng = Rng(42);
    let lengths = [31, 32, 33, 63, 64, 65, 129, 511, 512, 575, 1025];
    let types = [
        (64, DType::F32),
        (128, DType::F32),
        (128, DType::BF16),
        (128, DType::F16),
        (256, DType::F32),
        (256, DType::BF16),
        (256, DType::F16),
    ];
    for ((width, dtype), n) in types.into_iter().flat_map(|w| lengths.map(|n| (w, n))) {
        // Values on the bf16 grid give both types the same reference.
        let mut next = || (rng.next() * 32.).round() / 32.;
        let heads = 8;
        let batch = match n {
            63 => 9,
            64 => 8,
            _ => 2,
        };
        let kv = if n % 2 == 0 { 1 } else { 2 };
        let pitch = if n == 65 { n } else { n + 7 };
        let scale = if n == 129 { 1.0 } else { 0.125 };
        let q: Vec<_> = (0..batch * heads * width).map(|_| next()).collect();
        let mut cache = || {
            (0..batch * kv * pitch * width)
                .map(|i| {
                    if i / width % pitch < n {
                        next()
                    } else {
                        f32::NAN
                    }
                })
                .collect::<Vec<_>>()
        };
        let k = cache();
        let v = cache();
        let [dq, dk, dv] = [&q, &k, &v].map(|x| upload(d, dtype, x));
        // Every third length has a window, and every other sinks.
        let window = (n % 3 == 0).then_some(40);
        let causal = window.is_some() || n % 2 == 0;
        let extra: Vec<f32> = (0..heads).map(|h| h as f32 - 4.).collect();
        let sinks = upload(d, dtype, &extra);
        let sunk = n % 2 == 1;
        let mut out = Buffer::new(d, q.len() * dtype.size()).unwrap();
        let op = Attention {
            pitch,
            causal,
            window,
            sinks: sunk.then_some((&sinks, 0)),
            scale,
            ..Attention::new([&dq, &dk, &dv].map(start), [batch, heads, kv, 1, n, width])
        };
        kernels::attention(d, dtype, &mut out, &op).unwrap();
        d.synchronize().unwrap();
        let result = download(d, dtype, &out);
        for (row, query) in q.chunks_exact(width).enumerate() {
            let first = n - window.map_or(n, |w: usize| w.min(n));
            let base = (row / (heads / kv) * pitch + first) * width;
            let logits: Vec<_> = k[base..base + (n - first) * width]
                .chunks_exact(width)
                .map(|key| {
                    query
                        .iter()
                        .zip(key)
                        .map(|(&x, &y)| f64::from(x) * f64::from(y))
                        .sum::<f64>()
                        * f64::from(scale)
                })
                .collect();
            let sink = match sunk {
                true => f64::from(extra[row % heads]),
                false => f64::NEG_INFINITY,
            };
            let max = logits.iter().copied().fold(sink, f64::max);
            let mut sum = (sink - max).exp();
            let mut acc = vec![0.; width];
            for (score, value) in logits.iter().zip(v[base..].chunks_exact(width)) {
                let w = (score - max).exp();
                sum += w;
                for (a, &x) in acc.iter_mut().zip(value) {
                    *a += w * f64::from(x);
                }
            }
            for (col, a) in acc.iter().enumerate() {
                let actual = result[row * width + col];
                let expected = a / sum;
                let tolerance = match dtype {
                    DType::BF16 => 6e-3,
                    DType::F16 => 1e-3,
                    DType::F32 => 2e-5,
                };
                assert!(
                    (f64::from(actual) - expected).abs() < tolerance,
                    "{dtype:?}, width {width}, {n} keys, row {row} col {col}: {actual} vs {expected}"
                );
            }
        }
    }
}
