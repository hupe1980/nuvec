//! CUDA feature gates and hardware differential tests.
use nuvec_core::Device;

#[test]
fn checked_selector() {
    assert!(Device::cuda(1).is_err());
    #[cfg(not(all(feature = "cuda", target_os = "linux")))]
    assert!(Device::cuda(0).is_err());
}

#[cfg(all(feature = "cuda", target_os = "linux"))]
mod hardware {
    use nuvec_core::{Array, BackendStatus, Device, default_device, device_report, with_stream};
    use nuvec_gpu::cuda::Device as Runtime;
    static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    fn hidden_device() {
        if std::env::var("CUDA_VISIBLE_DEVICES").as_deref() == Ok("") {
            assert!(Device::cuda(0).is_err());
            assert_eq!(device_report()[2].status, BackendStatus::NoDevice);
            assert_eq!(default_device(), Device::cpu());
        }
    }

    fn run(test: impl FnOnce()) {
        let _guard = SERIAL
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let device = match Device::cuda(0) {
            Ok(device) => device,
            Err(error) if std::env::var("NUVEC_REQUIRE_GPU").as_deref() != Ok("1") => {
                eprintln!("CUDA unavailable: {error}");
                return;
            }
            Err(error) => panic!("{error}"),
        };
        assert_eq!(default_device(), Device::cpu());
        with_stream(device, || {
            let cuda = device_report()[2];
            assert!(cuda.selected && cuda.array_support());
            assert_eq!(cuda.status, BackendStatus::Ready);
            test();
        });
        assert!(device_report()[0].selected);
    }

    #[test]
    fn rejects_before_launch() {
        let cpu = Array::from([1.0_f32]);
        run(|| {
            let x = Array::from([1.0_f32, 2.]);
            let pending = &x + &x;
            let bad = pending.sin();
            let graph = nuvec_core::schedule(&[pending.clone(), bad.clone()]);
            let device = Runtime::shared().unwrap();
            let before = device.memory().active;
            let err = graph.validate().unwrap_err();
            assert!(err.to_string().contains("sin"));
            assert_eq!(graph.validate().unwrap_err(), err);
            assert_eq!(device.memory().active, before);
            assert_eq!(bad.eval().unwrap_err(), err);
            assert_eq!(graph.async_eval().unwrap_err(), err);
            assert!(!pending.is_evaluated());
            nuvec_core::schedule(&[]).validate().unwrap();
            let a = Array::from_slice(&[1_f32, 2., 3., 4.], [2, 2]);
            let result = a.matmul(&a);
            for invalid in [&x + &cpu, result.sum(0), x.i(9)] {
                let graph = nuvec_core::schedule(std::slice::from_ref(&invalid));
                assert_eq!(graph.validate().unwrap_err(), invalid.eval().unwrap_err());
            }
            let valid = nuvec_core::schedule(std::slice::from_ref(&result));
            valid.validate().unwrap();
            assert!(!result.is_evaluated());
            valid.eval().unwrap();
            assert_eq!(result.to_vec::<f32>().unwrap(), [7., 10., 15., 22.]);
            assert!(Array::from([1_i32]).eval().is_err());
            assert!(x.i(9).eval().is_err());
            assert!(x.matmul(&Array::from([1_f32; 3])).eval().is_err());
        });
    }

    #[test]
    fn packed_projection() {
        run(|| {
            use nuvec_core::{DType, Quantized, bf16, schedule};
            let device = Runtime::shared().unwrap();
            let words: Vec<_> = (0..5 * 40)
                .map(|i| 0xfedc_3210u32.rotate_left(i % 8 * 4))
                .collect();
            let w = Array::from_slice(&words, [5, 40]);
            assert_eq!(w.to_vec::<u32>().unwrap(), words);
            let s = Array::from_slice(&[0.125f32; 25], [5, 5]);
            let b = Array::from_slice(&[-0.5f32; 25], [5, 5]);
            let q = Quantized::affine(w.clone(), s.clone(), b.clone(), 64, 4);
            let data: Vec<f32> = (0..4 * 320)
                .map(|j| ((j * 13 % 17) as f32 - 8.) / 16.)
                .collect();
            let x = Array::from_slice(&data, [4, 320]).i(1..4);
            let bad_format = Quantized::affine(
                w.clone(),
                Array::from_slice(&[1f32; 25], [5, 5]),
                Array::from_slice(&[0f32; 25], [5, 5]),
                32,
                8,
            );
            let strided = Array::from_slice(&data, [320, 4]).transpose([1, 0]);
            let before = device.kernel_launches();
            for y in [
                strided.quantized_matmul(&q, true),
                Array::from_slice(&data[..160], [1, 160]).quantized_matmul(&bad_format, true),
                &w + &w,
            ] {
                assert!(schedule(&[y]).validate().is_err());
            }
            assert_eq!(before, device.kernel_launches());
            let mut expected = Vec::new();
            for row in data[320..].chunks_exact(320) {
                for col in words.chunks_exact(40) {
                    let mut sum = 0.;
                    for (j, a) in row.iter().enumerate() {
                        let code = (col[j / 8] >> (4 * (j % 8))) & 15;
                        sum += a * (code as f32 * 0.125 - 0.5);
                    }
                    expected.push(sum);
                }
            }
            let y = x.quantized_matmul(&q, true);
            schedule(std::slice::from_ref(&y)).validate().unwrap();
            assert_eq!(y.to_vec::<f32>().unwrap(), expected);
            assert_eq!(device.kernel_launches() - before, 1);
            let bf = DType::BF16;
            let reduced = Quantized::affine(w, s.astype(bf), b.astype(bf), 64, 4);
            // One-token decode exercises a partial output block in both formats.
            let token = x.i(0..1);
            assert_eq!(
                token.quantized_matmul(&q, true).to_vec::<f32>().unwrap(),
                expected[..5]
            );
            let single = token.astype(bf).quantized_matmul(&reduced, true);
            let z = x.astype(bf).quantized_matmul(&reduced, true);
            let rounded: Vec<_> = expected.iter().copied().map(bf16::from_f32).collect();
            assert_eq!(single.to_vec::<bf16>().unwrap(), rounded[..5]);
            assert_eq!(z.to_vec::<bf16>().unwrap(), rounded);
            assert_eq!(
                z.astype(DType::F32).to_vec::<f32>().unwrap(),
                rounded.iter().map(|b| b.to_f32()).collect::<Vec<_>>()
            );
            assert_eq!(
                x.quantized_matmul(&reduced, true).to_vec::<f32>().unwrap(),
                expected
            );
            let ties = [
                1. + 1. / 256_f32,
                1. + 3. / 256.,
                -1. - 1. / 256.,
                -1. - 3. / 256.,
            ];
            assert_eq!(
                Array::from(ties).astype(bf).to_vec::<bf16>().unwrap(),
                ties.map(bf16::from_f32)
            );
        });
    }

    #[test]
    fn cache_writes() {
        run(|| {
            use nuvec_core::{DType, ops};
            // The owned case should launch only the patch. A retained alias
            // requires one additional launch to copy the original.
            let runtime = Runtime::shared().unwrap();
            let patch = Array::from([5f32, 6.]);
            for retain in [false, true] {
                let x = Array::from([0f32, 1., 2., 3.]);
                let snapshot = retain.then(|| x.clone());
                let y = x.slice_update(&patch, 1..3);
                drop(x);
                let before = runtime.kernel_launches();
                y.eval().unwrap();
                assert_eq!(runtime.kernel_launches() - before, 1 + u64::from(retain));
                assert_eq!(y.to_vec::<f32>().unwrap(), [0., 5., 6., 3.]);
                if let Some(old) = snapshot {
                    assert_eq!(old.to_vec::<f32>().unwrap(), [0., 1., 2., 3.]);
                }
            }
            let base = ops::zeros([1, 4, 32, 128], DType::F32);
            let one = Array::from(1f32);
            let prefix = base.slice_update(&one, (.., .., 0..2, ..));
            let x = Array::from_slice(
                &(0..1024).map(|v| v as f32).collect::<Vec<_>>(),
                [1, 2, 4, 128],
            );
            let chunk = x.transpose([0, 2, 1, 3]);
            let appended = prefix.slice_update(&chunk, (.., .., 2..4, ..));
            let empty = appended.slice_update(&one, (.., .., 32..32, ..));
            let actual = empty.to_vec::<f32>().unwrap();
            let original = prefix.to_vec::<f32>().unwrap();
            for (i, &value) in actual.iter().enumerate() {
                let (h, t, d) = (i / 4096, i / 128 % 32, i % 128);
                let before = if t < 2 { 1. } else { 0. };
                assert_eq!(original[i], before);
                let expected = if (2..4).contains(&t) {
                    ((t - 2) * 512 + h * 128 + d) as f32
                } else {
                    before
                };
                assert_eq!(value, expected);
            }
            assert_eq!(
                base.slice_update(&one, (.., .., .., ..))
                    .to_vec::<f32>()
                    .unwrap(),
                vec![1.; 16384]
            );
            let invalid = base.slice_update(&one, (.., 1..3, 0..2, ..));
            let launches = Runtime::shared().unwrap().kernel_launches();
            assert!(nuvec_core::schedule(&[invalid]).validate().is_err());
            assert_eq!(Runtime::shared().unwrap().kernel_launches(), launches);
        });
    }

    #[test]
    fn upload_checks_extent_and_owns_bytes() {
        run(|| {
            let device = Runtime::shared().unwrap();
            let initial = device.memory().active;
            assert!(Array::from_slice(&[1_f32; 2], [3]).check().is_err());
            assert!(Array::from([1_i32]).check().is_err());
            assert_eq!(device.memory().active, initial);

            let mut raw = nuvec_gpu::cuda::Buffer::new(device, 4).unwrap();
            assert!(raw.copy_from_host(&[1; 3]).is_err());
            assert!(raw.copy_from_host(&[1; 5]).is_err());
            raw.copy_from_host(&[1; 4]).unwrap();

            for n in [0, 1, 21, 4095, 4096, 4097, 1 << 20] {
                let mut src: Vec<_> = (0..n + 2)
                    .map(|i| f32::from_bits((i as u32).wrapping_mul(2654435761)))
                    .collect();
                src[1] = -0.;
                if n > 1 {
                    src[2] = f32::from_bits(0x7fc0_1234);
                }
                let bits: Vec<_> = src[1..=n].iter().map(|x| x.to_bits()).collect();
                let a = Array::from_slice(&src[1..=n], [n]).check().unwrap();
                src.fill(42.);
                drop(src);
                let out = a.to_vec::<f32>().unwrap();
                assert!(out.iter().map(|x| x.to_bits()).eq(bits));
            }
        });
    }

    #[test]
    fn upload_from_mapped_offset() {
        use nuvec_core::{DType, MappedFile, MappedRanges};
        run(|| {
            let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml");
            let file = MappedFile::open(&path).unwrap();
            let ranges = MappedRanges::open(&path, &[(0, 16)]).unwrap();
            let expected = file.bytes()[4..16].to_vec();
            let x = file.array(4, DType::F32, &[3]).unwrap();
            let y = ranges.array(4, DType::F32, &[3]).unwrap();
            assert!(file.array(4, DType::I32, &[3]).is_err());
            drop((file, ranges));
            for a in [x, y] {
                let v = a.to_vec::<f32>().unwrap();
                assert_eq!(bytemuck::cast_slice::<_, u8>(&v), expected);
            }
        });
    }

    #[test]
    fn refused_upload_is_a_failed_array() {
        run(|| {
            let d = Runtime::shared().unwrap();
            let baseline = d.memory().active;
            let old = d.set_memory_limit(baseline);
            let attempts: Vec<_> = (0..8).map(|_| Array::from([2_f32; 4])).collect();
            d.set_memory_limit(old);
            for a in attempts {
                assert!(a.is_failed());
                assert_eq!(a.shape(), [4]);
                assert!(a.clone().check().is_err());
                assert!(a.to_vec::<f32>().is_err());
                assert!((&a + &a).is_failed());
            }
            assert_eq!(d.memory().active, baseline);
            assert_eq!(Array::from([2_f32; 4]).to_vec::<f32>().unwrap(), [2.; 4]);
        });
    }

    #[test]
    fn allocation_failure_does_not_poison_next_graph() {
        run(|| {
            let device = Runtime::shared().unwrap();
            let x = Array::from([1_f32; 4]);
            let initial = device.memory().active;
            let old = device.set_memory_limit(initial);
            assert_eq!(device.memory().cache, 0);
            for _ in 0..8 {
                assert!((&x + &x).eval().is_err());
            }
            device.set_memory_limit(old);
            assert_eq!(device.memory().active, initial);
            assert_eq!((&x + &x).to_vec::<f32>().unwrap(), [2.; 4]);
        });
    }

    #[test]
    fn readback_snapshots() {
        run(|| {
            let bits = [0x80000000, 0x7fc01234, 1, 0x7f800000];
            let a = Array::from(bits.map(f32::from_bits));
            let tail = a.i(1..);
            let mut first = tail.to_vec::<f32>().unwrap();
            first.fill(0.);
            let second = tail.to_vec::<f32>().unwrap();
            assert!(
                second
                    .iter()
                    .map(|x| x.to_bits())
                    .eq(bits[1..].iter().copied())
            );
            assert_eq!(a.i(0).item::<f32>().unwrap().to_bits(), bits[0]);
            assert!(a.i(2..2).to_vec::<f32>().unwrap().is_empty());
            assert!(tail.to_vec::<u32>().is_err());
        });
    }

    #[test]
    fn views_and_empty_rows() {
        run(|| {
            let a = Array::from_slice(&[0_f32, 0., 1., 2., 3., 4.], [3, 2]);
            let b = Array::from_slice(&[1_f32, 2., 3., 4.], [2, 2]);
            let product = a.i((1.., ..)).matmul(&b.t());
            let y = (&product + 1.0).sum(1);
            assert_eq!(y.to_vec::<f32>().unwrap(), [18., 38.]);
            let empty = Array::from_slice::<f32>(&[], [0, 2]);
            assert!(empty.matmul(&b).sum(1).to_vec::<f32>().unwrap().is_empty());
        });
    }

    #[test]
    fn reuses_weights_across_requests() {
        run(|| {
            let device = Runtime::shared().unwrap();
            let initial = device.memory().active;
            {
                let w = Array::from_slice(&[2_f32, 1.], [2, 1]).check().unwrap();
                let bias = Array::from([1_f32]).check().unwrap();
                let fixed = device.memory().active;
                assert!(fixed > initial);
                for i in 0..12 {
                    let v = i as f32;
                    let result = {
                        let x = Array::from_slice(&[v, 2., 3., v], [2, 2]);
                        (x.matmul(&w) + &bias).sum(1).to_vec::<f32>().unwrap()
                    };
                    assert_eq!(result, [2. * v + 3., v + 7.]);
                    assert_eq!(device.memory().active, fixed);
                }
            }
            assert_eq!(device.memory().active, initial);
        });
    }

    #[test]
    fn projection_oracle() {
        run(|| {
            for (m, k, n) in [(257, 129, 65), (4096, 1024, 256), (64, 96, 64)] {
                let data = |len: usize, salt: usize| {
                    if m == 64 {
                        let mut seed = 0x5eed_u32 + salt as u32;
                        return (0..len)
                            .map(|_| {
                                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                                (seed >> 8) as f32 / 8388608. - 1.
                            })
                            .collect::<Vec<_>>();
                    }
                    (0..len)
                        .map(|i| (((i * 37 + salt) % 257) as f32 - 128.) / 128.)
                        .collect::<Vec<_>>()
                };
                let (x, w, bias) = (data(m * k, 1), data(k * n, 7), data(n, 13));
                let a = Array::from_slice(&x, [m, k]);
                let b = Array::from_slice(&w, [k, n]);
                let c = Array::from_slice(&bias, [n]);
                let result = (a.matmul(&b) + &c).sum(1);
                assert!(!result.is_evaluated());
                let got = result.to_vec::<f32>().unwrap();
                assert_eq!(got.len(), m);
                if m != 4096 {
                    let padded = [vec![0.; k], x.clone()].concat();
                    let at = Array::from_slice(&padded, [m + 1, k]).i((1.., ..));
                    let wt: Vec<_> = (0..k * n).map(|i| w[i % k * n + i / k]).collect();
                    let bt = Array::from_slice(&wt, [n, k]).t();
                    assert_eq!((at.matmul(&bt) + &c).sum(1).to_vec::<f32>().unwrap(), got);
                }
                for (i, &value) in got.iter().enumerate() {
                    let mut expected = 0.;
                    for j in 0..n {
                        let mut dot = 0.;
                        for p in 0..k {
                            dot += f64::from(x[i * k + p]) * f64::from(w[p * n + j]);
                        }
                        expected += dot + f64::from(bias[j]);
                    }
                    assert!(
                        (f64::from(value) - expected).abs() <= 1e-3 + 2e-4 * expected.abs(),
                        "{i}: {value} vs {expected}"
                    );
                }
            }
        });
    }
}
