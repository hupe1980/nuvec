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
    fn division() {
        run(|| {
            let a = [1f32, -1., 0., -0., f32::MIN_POSITIVE, f32::INFINITY];
            let b = [3f32, -0., 2.];
            let x = Array::from_slice(&a, [6, 1]);
            let y = Array::from_slice(&b, [1, 3]);
            let result = x.divide(&y);
            assert_eq!(result.device(), Device::cuda(0).unwrap());
            let values = result.to_vec::<f32>().unwrap();
            assert_eq!(values.len(), 18);
            for (i, v) in values.iter().enumerate() {
                let expected = a[i / 3] / b[i % 3];
                if expected.is_nan() {
                    assert!(v.is_nan());
                } else {
                    assert_eq!(v.to_bits(), expected.to_bits());
                }
            }
        });
    }

    #[test]
    fn softmax_rows() {
        run(|| {
            super::check_probabilities();
            for x in [
                Array::from_slice(&[0f32; 1025], [1, 1025]),
                Array::from_slice(&[0f32; 6], [2, 3]).t(),
                Array::from_slice(&[] as &[f32], [0, 10]),
            ] {
                let y = x.softmax(-1);
                let graph = nuvec_core::schedule(std::slice::from_ref(&y));
                assert_eq!(graph.cuda_support().unwrap().code, "unsupported_softmax");
                assert!(graph.validate().is_err());
            }
        });
    }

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
            let launches = device.kernel_launches();
            assert_eq!(graph.cuda_profile().unwrap().code, "unsupported_operation");
            let allocations = device.memory().system_allocations;
            assert_eq!(graph.cuda_support().unwrap().code, "unsupported_operation");
            assert!(
                nuvec_core::schedule(std::slice::from_ref(&bad))
                    .eval_qualified_cuda()
                    .is_err()
            );
            assert_eq!(device.memory().system_allocations, allocations);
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
            let refuse = |array: &Array, code: &str| {
                let graph = nuvec_core::schedule(std::slice::from_ref(array));
                let before = device.memory().system_allocations;
                let count = device.kernel_launches();
                assert_eq!(graph.cuda_support().unwrap().code, code);
                assert!(graph.eval_qualified_cuda().is_err());
                assert_eq!(device.memory().system_allocations, before);
                assert_eq!(device.kernel_launches(), count);
                assert!(!array.is_evaluated());
            };
            for (invalid, code) in [
                (&x + &cpu, "mixed_device"),
                (result.sum(0), "unsupported_operation"),
            ] {
                refuse(&invalid, code);
                let graph = nuvec_core::schedule(std::slice::from_ref(&invalid));
                assert_eq!(graph.validate().unwrap_err(), invalid.eval().unwrap_err());
            }
            let invalid = x.i(9);
            assert_eq!(
                nuvec_core::schedule(std::slice::from_ref(&invalid))
                    .validate()
                    .unwrap_err(),
                invalid.eval().unwrap_err()
            );
            let _gradient = nuvec_core::grad(|input: &Array| {
                let square = input * input;
                refuse(&square, "placement");
                Ok(square)
            })(&Array::from(2_f32))
            .unwrap();
            let valid = nuvec_core::schedule(std::slice::from_ref(&result));
            assert_eq!(valid.cuda_profile().unwrap().status, "candidate");
            let allocations = device.memory().system_allocations;
            let decision = valid.cuda_support().unwrap();
            valid.validate().unwrap();
            assert!(!result.is_evaluated());
            assert_eq!(device.kernel_launches(), launches);
            assert_eq!(device.memory().system_allocations, allocations);
            let strict = nuvec_core::schedule(std::slice::from_ref(&result)).eval_qualified_cuda();
            if decision.status == "qualified" {
                strict.unwrap();
                assert!(result.is_evaluated());
                let next = a.matmul(&a);
                nuvec_core::schedule(std::slice::from_ref(&next))
                    .eval_qualified_cuda()
                    .unwrap();
                assert_eq!(next.to_vec::<f32>().unwrap(), [7., 10., 15., 22.]);
            } else {
                assert!(matches!(
                    decision.code,
                    "untested_host" | "math_override" | "platform" | "missing_identity"
                ));
                assert!(strict.is_err());
                assert_eq!(device.memory().system_allocations, allocations);
                assert_eq!(device.kernel_launches(), launches);
                valid.eval().unwrap();
            }
            assert_eq!(result.to_vec::<f32>().unwrap(), [7., 10., 15., 22.]);
            let ids = Array::from([i32::MIN, -1, 0, i32::MAX]);
            assert_eq!(ids.to_vec::<i32>().unwrap(), [i32::MIN, -1, 0, i32::MAX]);
            let before = device.kernel_launches();
            assert!((&ids + &ids).eval().is_err());
            assert_eq!(device.kernel_launches(), before);
            assert!(x.i(9).eval().is_err());
            assert!(x.matmul(&Array::from([1_f32; 3])).eval().is_err());
        });
    }

    #[test]
    fn profile_attention() {
        use nuvec_core::{
            fast::{AttentionOptions, scaled_dot_product_attention},
            schedule,
        };
        run(|| {
            let q = Array::from_slice(&[1_f32; 256], [1, 2, 2, 64]);
            let make =
                |opts: &AttentionOptions<'_>| scaled_dot_product_attention(&q, &q, &q, 0.125, opts);
            let result = make(&AttentionOptions::default());
            let causal = make(&AttentionOptions::causal());
            let mask = Array::from_slice(&[0_f32; 4], [2, 2]);
            let bad = make(&AttentionOptions::default().mask(&mask));
            let device = Runtime::shared().unwrap();
            let launches = device.kernel_launches();
            let graph = schedule(&[result.clone(), bad]);
            assert!(graph.cuda_profile().is_err());
            assert!(graph.eval().is_err());
            assert!(!result.is_evaluated());
            assert_eq!(
                schedule(&[causal]).cuda_profile().unwrap().code,
                "experimental_attention"
            );
            assert_eq!(
                schedule(std::slice::from_ref(&result))
                    .cuda_profile()
                    .unwrap()
                    .status,
                "candidate"
            );
            assert_eq!(device.kernel_launches(), launches);
            assert_eq!(result.to_vec::<f32>().unwrap(), [1.; 256]);
        });
    }

    #[test]
    fn attention_reads_cache_prefix_without_packing() {
        run(|| {
            use nuvec_core::fast::{AttentionOptions, scaled_dot_product_attention};
            let device = Runtime::shared().unwrap();
            for width in [64, 128, 256] {
                let q = Array::from_slice(&vec![0f32; 2 * 4 * 2 * width], [2, 4, 2, width]);
                let data: Vec<f32> = (0..4 * 7 * width).map(|i| (i / width) as f32).collect();
                let store = Array::from_slice(&data, [2, 2, 7, width]);
                let prefix = store.i((.., .., ..3, ..));
                q.eval().unwrap();
                prefix.eval().unwrap();
                let y = scaled_dot_product_attention(
                    &q,
                    &prefix,
                    &prefix,
                    1.,
                    &AttentionOptions::causal(),
                );
                let before = device.kernel_launches();
                y.eval().unwrap();
                assert_eq!(device.kernel_launches() - before, 1);
                for (i, row) in y.to_vec::<f32>().unwrap().chunks_exact(width).enumerate() {
                    let expected = (i / 4 * 7) as f32 + if i % 2 == 0 { 0.5 } else { 1. };
                    assert!(row.iter().all(|v| (v - expected).abs() < 1e-5));
                }
            }
        });
    }

    #[test]
    fn rotary_pairs() {
        run(|| {
            let data: Vec<_> = (0..120).map(|i| (i as f32 - 60.) / 64.).collect();
            let x = Array::from_slice(&data, [2, 2, 5, 6]);
            for traditional in [false, true] {
                for offset in [-2i32, 17, i32::MAX] {
                    let scale = if offset == i32::MAX { 1e-8 } else { 0.75 };
                    let y = nuvec_core::fast::rope(
                        &x,
                        6,
                        traditional,
                        Some(256.),
                        scale,
                        &Array::from(offset),
                        None,
                    );
                    let values = y.to_vec::<f32>().unwrap();
                    for (row, input) in data.chunks_exact(6).enumerate() {
                        for i in 0..3 {
                            let (a, b) = if traditional {
                                (2 * i, 2 * i + 1)
                            } else {
                                (i, i + 3)
                            };
                            let angle = (offset as f32 + (row % 5) as f32)
                                * scale
                                * 256f32.powf(-(i as f32) / 3.);
                            let (s, c) = angle.sin_cos();
                            assert!(
                                (values[row * 6 + a] - (input[a] * c - input[b] * s)).abs() < 1e-5
                            );
                            assert!(
                                (values[row * 6 + b] - (input[b] * c + input[a] * s)).abs() < 1e-5
                            );
                        }
                    }
                }
            }
        });
    }

    #[test]
    fn token_rows_and_decode() {
        run(|| {
            use nuvec_core::{Quantized, fast};
            let ids = Array::from([9i32, 1, -2, i32::MIN, i32::MAX]).i(1..);
            let table = Array::from_slice(&[1u32, 2, 3, 4], [2, 2]);
            assert_eq!(
                table.take(&ids, 0).to_vec::<u32>().unwrap(),
                [3, 4, 1, 2, 1, 2, 3, 4]
            );
            let ids = Array::from([u32::MAX, 0]);
            let table = Array::from_slice(&[0x76543210u32; 16], [2, 8]);
            let s = Array::from_slice(&[1f32, 2.], [2, 1]);
            let b = Array::from_slice(&[0f32, -1.], [2, 1]);
            let rows =
                Quantized::affine(table.take(&ids, 0), s.take(&ids, 0), b.take(&ids, 0), 64, 4);
            let values = rows.dequantize(None).to_vec::<f32>().unwrap();
            for (i, &v) in values.iter().enumerate() {
                let code = (i % 8) as f32;
                assert_eq!(v, if i < 64 { code * 2. - 1. } else { code });
            }
            let mut logits = vec![f32::NEG_INFINITY; 3 * 513];
            logits[257] = 3.;
            logits[512] = 3.;
            logits[513 + 511] = f32::NAN;
            logits[513 + 9] = f32::NAN;
            let logits = Array::from_slice(&logits, [3, 513]);
            assert_eq!(logits.argmax(-1).to_vec::<u32>().unwrap(), [257, 9, 0]);
            let x = Array::from_slice(&[1f32; 2 * 128], [1, 1, 2, 128]);
            let y = fast::rope(&x, 128, false, Some(1e6), 1., &Array::from(1i32), None);
            for (i, &v) in y.to_vec::<f32>().unwrap().iter().enumerate() {
                let angle = (1 + i / 128) as f32 * 1e6f32.powf(-((i % 64) as f32) / 64.);
                let sign = if i % 128 < 64 { -1. } else { 1. };
                assert!((v - (angle.cos() + sign * angle.sin())).abs() < 1e-5);
            }
            let count = Runtime::shared().unwrap().kernel_launches();
            assert!(
                fast::rope(&x, 64, true, Some(1e6), 1., &Array::from(0i32), None)
                    .eval()
                    .is_err()
            );
            assert_eq!(Runtime::shared().unwrap().kernel_launches(), count);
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
    fn half_products() {
        run(|| {
            use nuvec_core::{DType, bf16, f16, schedule};
            let device = Runtime::shared().unwrap();
            let ties = [
                -0_f32,
                1. + 1. / 2048.,
                1. + 3. / 2048.,
                1. + 1. / 256.,
                1. + 3. / 256.,
                2_f32.powi(-24),
                2_f32.powi(-133),
                f32::INFINITY,
                f32::NEG_INFINITY,
            ];
            for dtype in [DType::F16, DType::BF16] {
                let x = Array::from_slice(&[0_f32, 0., 1., 2., 3., 4.], [3, 2]).astype(dtype);
                let w = Array::from_slice(&[1_f32, 2., 3., 4.], [2, 2]).astype(dtype);
                let y = x.i((1.., ..)).matmul(&w.t());
                let before = device.kernel_launches();
                assert!(
                    schedule(std::slice::from_ref(&y))
                        .eval_qualified_cuda()
                        .is_err()
                );
                assert!(y.sin().eval().is_err());
                assert_eq!(device.kernel_launches(), before);
                assert_eq!(y.dtype(), dtype);
                assert_eq!(
                    y.astype(DType::F32).to_vec::<f32>().unwrap(),
                    [5., 11., 11., 25.]
                );
                let rounded = Array::from(ties).astype(dtype);
                let expected = if dtype == DType::F16 {
                    let values = ties.map(f16::from_f32);
                    assert_eq!(rounded.to_vec::<f16>().unwrap(), values);
                    values.map(f16::to_f32)
                } else {
                    let values = ties.map(bf16::from_f32);
                    assert_eq!(rounded.to_vec::<bf16>().unwrap(), values);
                    values.map(bf16::to_f32)
                };
                let actual = rounded.astype(DType::F32).to_vec::<f32>().unwrap();
                assert_eq!(
                    actual.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                    expected.map(f32::to_bits)
                );
                for (m, k, n) in [(1, 1, 1), (3, 5, 7), (128, 128, 128)] {
                    let a = Array::from_slice(&vec![1_f32; m * k], [m, k]).astype(dtype);
                    let b = Array::from_slice(&vec![0.5_f32; k * n], [k, n]).astype(dtype);
                    assert_eq!(
                        a.matmul(&b).astype(DType::F32).to_vec::<f32>().unwrap(),
                        vec![k as f32 * 0.5; m * n]
                    );
                }
            }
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
    fn scalar_zero_reuse() {
        run(|| {
            let device = Runtime::shared().unwrap();
            let baseline = device.memory().active;
            for bits in [0, 0, 0x80000000, 0, 0x7fc01234, 0, 1, 0] {
                let x = Array::from(f32::from_bits(bits));
                assert_eq!(x.to_vec::<f32>().unwrap()[0].to_bits(), bits);
            }
            assert_eq!(device.memory().active, baseline);
            let old = device.set_memory_limit(baseline);
            let refused = Array::from(0_f32).check().is_err();
            device.set_memory_limit(old);
            assert!(refused);
            let x = Array::from([-1.0_f32, -0.0, 2.0, f32::NAN]);
            for _ in 0..3 {
                let y = x.maximum(0.0).to_vec::<f32>().unwrap();
                assert_eq!(y[0].to_bits(), 0);
                assert_eq!(y[1].to_bits(), 0);
                assert_eq!(y[2], 2.0);
                assert!(y[3].is_nan());
            }
        });
    }

    #[test]
    fn upload_checks_extent_and_owns_bytes() {
        run(|| {
            let device = Runtime::shared().unwrap();
            let initial = device.memory().active;
            assert!(Array::from_slice(&[1_f32; 2], [3]).check().is_err());
            assert!(Array::from_slice(&[1_i16], [1]).check().is_err());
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
            let ids = file.array(4, DType::I32, &[3]).unwrap();
            assert!(file.array(4, DType::I16, &[3]).is_err());
            drop((file, ranges));
            assert_eq!(
                bytemuck::cast_slice::<_, u8>(&ids.to_vec::<i32>().unwrap()),
                expected
            );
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
            let mut dst = [0f32; 5];
            tail.copy_to_slice(&mut dst[1..4]).unwrap();
            assert_eq!(dst.map(f32::to_bits), [0, bits[1], bits[2], bits[3], 0]);
            dst.fill(0.);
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
            let pending = &a + &a;
            let device = Runtime::shared().unwrap();
            let launches = device.kernel_launches();
            assert!(pending.copy_to_slice(&mut dst).is_err());
            assert!(pending.copy_to_slice(&mut [0u32; 4]).is_err());
            assert!(!pending.is_evaluated());
            assert_eq!(launches, device.kernel_launches());
            let x = Array::from_slice(&[1f32, 2., 3., 4.], [2, 2]);
            x.t().copy_to_slice(&mut dst[..4]).unwrap();
            assert_eq!(dst, [1., 3., 2., 4., 0.]);
            x.i(0..0).copy_to_slice::<f32>(&mut []).unwrap();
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

#[test]
fn offline_cuda_profile() {
    use nuvec_core::{Array, default_stream, schedule};
    let before = default_stream();
    let x = Array::from_slice(&[1_f32, 2., 3., 4.], [2, 2]);
    let y = (x.matmul(&x) + Array::from([1_f32, 2.])).sigmoid().sum(1);
    let check = |a: &Array| schedule(std::slice::from_ref(a)).cuda_profile().unwrap();
    assert_eq!(check(&y).status, "candidate");
    let divided = x.divide(Array::from([3_f32, 2.]));
    assert_eq!(check(&divided).status, "candidate");
    assert!(!divided.is_evaluated());
    let bad = check(&y.sin());
    assert_eq!(
        (bad.status, bad.code, bad.operation),
        ("unsupported", "unsupported_operation", "sin")
    );
    assert!(!bad.remedy.is_empty());
    assert_eq!(check(&x.sum(0)).code, "unsupported_operation");
    assert_eq!(
        check(&x.broadcast_to([1, 1, 1, 1, 1, 1, 1, 2, 2])).code,
        "invalid_layout"
    );
    assert_eq!(check(&Array::from([1_i32])).code, "experimental_dtype");
    assert_eq!(
        check(&Array::from_slice(&[1_i16], [1])).code,
        "unsupported_dtype"
    );
    assert_eq!(
        check(&x.astype(nuvec_core::DType::BF16)).status,
        "experimental"
    );
    assert_eq!(schedule(&[]).cuda_profile().unwrap().code, "empty_graph");
    assert!(!y.is_evaluated());
    assert_eq!(before, default_stream());
    assert_eq!(x.sum(0).to_vec::<f32>().unwrap(), [4., 6.]);
}

#[test]
fn offline_cuda_refusal_overrides_experimental_prefix() {
    use nuvec_core::{Array, ops, schedule};

    let x = Array::from_slice(&[1_f32, 2., 3., 4.], [1, 2, 2, 1]);
    let features = ops::concatenate(&[x.clone(), x], 3);
    let pooled = features.max([1, 2]);
    let inspect = |a: &Array| schedule(std::slice::from_ref(a)).cuda_profile().unwrap();
    assert_eq!(inspect(&features).status, "experimental");
    let refusal = inspect(&pooled);
    assert_eq!(
        (refusal.status, refusal.code, refusal.operation),
        ("unsupported", "unsupported_operation", "max")
    );
    assert!(!features.is_evaluated() && !pooled.is_evaluated());
    assert_eq!(pooled.to_vec::<f32>().unwrap(), [4., 4.]);
}

#[test]
fn strict_cuda_never_submits_or_moves_cpu_work() {
    use nuvec_core::{Array, DeviceReport, default_stream, schedule, with_stream};
    with_stream(Device::cpu(), || {
        let before = default_stream();
        let x = Array::from_slice(&[1_f32, 2., 3., 4.], [2, 2]);
        let projection = x.matmul(&x);
        let inspect = |a: &Array| schedule(std::slice::from_ref(a));
        for (a, code) in [
            (projection.sin(), "unsupported_operation"),
            (projection.sum(0), "unsupported_operation"),
            (
                projection.astype(nuvec_core::DType::BF16),
                "experimental_dtype",
            ),
        ] {
            let r = inspect(&a).cuda_support().unwrap();
            assert_eq!((r.status, r.code), ("outside_profile", code));
            assert!(
                inspect(&a)
                    .eval_qualified_cuda()
                    .unwrap_err()
                    .to_string()
                    .contains(code)
            );
            assert!(!a.is_evaluated());
        }
        let _gradient = nuvec_core::grad(|input: &Array| {
            let square = input * input;
            assert_eq!(inspect(&square).cuda_support()?.code, "placement");
            assert!(inspect(&square).eval_qualified_cuda().is_err());
            assert!(!square.is_evaluated());
            Ok(square)
        })(&Array::from(2_f32))
        .unwrap();
        let host = DeviceReport::cuda();
        let r = inspect(&projection).cuda_support().unwrap();
        if host.is_ready() {
            assert_eq!(r.code, "cuda_placement");
        } else {
            assert_eq!((r.status, r.code), ("unavailable", host.status.code()));
        }
        assert!(!r.remedy.is_empty());
        assert!(inspect(&projection).eval_qualified_cuda().is_err());
        assert!(!projection.is_evaluated());
        assert_eq!(default_stream(), before);
        assert_eq!(projection.to_vec::<f32>().unwrap(), [7., 10., 15., 22.]);
    });
}

#[test]
fn offline_half_products() {
    use nuvec_core::{Array, DType, schedule};
    let x = Array::from_slice(&[1_f32; 6], [3, 2]);
    let check = |a: &Array| schedule(std::slice::from_ref(a)).cuda_profile().unwrap();
    for dtype in [DType::F16, DType::BF16] {
        let half = x.astype(dtype);
        let y = half.i((1.., ..)).matmul(&half.t());
        assert_eq!(y.dtype(), dtype);
        assert_eq!(check(&y).status, "experimental");
        assert_eq!(check(&y.astype(DType::F32)).status, "experimental");
        assert_eq!(check(&y.sin()).status, "unsupported");
        assert_eq!(check(&half.t().astype(DType::F32)).status, "unsupported");
        let batched = half.reshape([1, 3, 2]);
        let weights = half.reshape([1, 2, 3]);
        assert_eq!(check(&batched.matmul(&weights)).status, "unsupported");
        assert!(!half.is_evaluated());
    }
}

fn check_probabilities() {
    use nuvec_core::Array;
    for width in [1, 10, 31, 32, 33, 127, 128, 129, 1000, 1024] {
        for rows in [1, 4, 1797] {
            let input: Vec<_> = (0..rows * width)
                .map(|i| match i / width % 4 {
                    0 => 10000.0,
                    1 => {
                        if i % width == width - 1 {
                            10000.0
                        } else {
                            -10000.0
                        }
                    }
                    _ => ((i * 73 % 193) as f32 - 96.) * 0.125,
                })
                .collect();
            let x = Array::from_slice(&input, [rows as i32, width as i32]);
            let p = x.softmax(-1);
            assert_eq!(p.device(), x.device());
            assert_eq!(p.shape(), x.shape());
            let actual = p.to_vec::<f32>().unwrap();
            for (row, y) in input.chunks(width).zip(actual.chunks(width)) {
                let peak = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let exp = |v: &f32| (f64::from(*v) - f64::from(peak)).exp();
                let total = row.iter().map(exp).sum::<f64>();
                assert!((y.iter().copied().map(f64::from).sum::<f64>() - 1.).abs() < 1e-5);
                for (v, &prob) in row.iter().zip(y) {
                    assert!((f64::from(prob) - exp(v) / total).abs() < 2e-6);
                }
            }
        }
    }
    let neg = f32::NEG_INFINITY;
    let x = Array::from_slice(
        &[neg, 0., neg, neg, f32::NAN, 0., f32::INFINITY, 1.],
        [4, 2],
    );
    let y = x.softmax(-1).to_vec::<f32>().unwrap();
    assert_eq!(&y[..2], &[0., 1.]);
    assert!(y[2..].iter().all(|v| v.is_nan()), "{y:?}");
}

#[test]
fn softmax_controls() {
    nuvec_core::with_stream(Device::cpu(), check_probabilities);
    #[cfg(all(feature = "metal", target_os = "macos"))]
    if nuvec_core::device_report()[1].array_support() {
        nuvec_core::with_stream(Device::gpu(0), check_probabilities);
    }
}
