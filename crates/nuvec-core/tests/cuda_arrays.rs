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
    use nuvec_core::{
        Array, BackendStatus, Device, Step, default_device, device_report, with_stream,
    };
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

    /// Rows computed on the GPU are read from the file and used there again; a row outside the
    /// table is an error.
    #[test]
    fn tables_in_files() {
        use nuvec_core::{DType, FileRows, ops};
        let path = std::env::temp_dir().join(format!("nuvec-cuda-rows-{}", std::process::id()));
        let bytes: Vec<u8> = (0..4000).flat_map(|v| (v as f32).to_le_bytes()).collect();
        std::fs::write(&path, bytes).unwrap();
        let table = FileRows::open(&[(&path, 0, 1000)], &[4], DType::F32).unwrap();
        std::fs::remove_file(&path).unwrap();
        run(|| {
            for n in [1, 700] {
                let rows = (ops::arange(0, n, 1) * 7 + 3).remainder(1000);
                let got = (table.take(&rows) + 0.5).sum(-1).to_vec::<f32>().unwrap();
                let want: Vec<f32> = (0..n)
                    .map(|i| (16 * ((7 * i + 3) % 1000) + 8) as f32)
                    .collect();
                assert_eq!(got, want);
            }
            let e = (table.take(&(ops::arange(0, 2, 1) + 999)) + 1.0).eval();
            assert!(e.unwrap_err().to_string().contains("row 1000"));
        });
    }

    /// Float32 keeps its bits by default, `set_tf32` rounds the factors, and row-exact
    /// evaluation ignores it.
    #[test]
    fn tf32_is_a_switch() {
        run(|| {
            // TF32 has no value between this and one.
            let small = 1. + f32::EPSILON;
            let x = Array::from_slice(&[small; 16], [16, 1]);
            let ones = Array::from_slice(&[1f32; 16], [1, 16]);
            let product = || x.matmul(&ones).to_vec::<f32>().unwrap();
            let full = [small; 256];
            assert_eq!(product(), full);
            assert!(!nuvec_core::set_tf32(true));
            let [rounded, exact] = [product(), nuvec_core::with_row_exact(product)];
            assert!(nuvec_core::set_tf32(false));
            assert_eq!(rounded, [1.; 256]);
            assert_eq!(exact, full);
        });
    }

    #[test]
    fn softmax_rows() {
        run(|| {
            super::check_probabilities();
            for (x, share) in [
                (Array::from_slice(&[0f32; 1025], [1, 1025]), 1. / 1025.),
                (Array::from_slice(&[0f32; 6], [2, 3]).t(), 0.5),
            ] {
                for y in x.softmax(-1).to_vec::<f32>().unwrap() {
                    assert!((y - share).abs() < 1e-7);
                }
            }
            let empty = Array::from_slice(&[] as &[f32], [0, 10]).softmax(-1);
            assert!(empty.to_vec::<f32>().unwrap().is_empty());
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
        assert_eq!(default_device(), device);
        let cuda = device_report()[2];
        assert!(cuda.selected && cuda.compiled());
        assert_eq!(cuda.status, BackendStatus::Ready);
        test();
    }

    #[test]
    fn rejects_before_launch() {
        use nuvec_core::schedule;
        run(|| {
            let device = Runtime::shared().unwrap();
            let x = Array::from([1.0_f32, 2.]);
            let wrong = Array::from([1_f32; 3]);
            for index in [true, false] {
                let pending = &x + &x;
                let bad = if index {
                    pending.i(9)
                } else {
                    pending.matmul(&wrong)
                };
                let graph = schedule(&[pending.clone(), bad.clone()]);
                let before = (device.kernel_launches(), device.memory().active);
                let error = graph.validate().unwrap_err();
                assert_eq!(bad.eval().unwrap_err(), error);
                assert!(!pending.is_evaluated());
                let after = (device.kernel_launches(), device.memory().active);
                assert_eq!(after, before, "{error}");
                // The valid arrays beside it are computed.
                assert_eq!(graph.async_eval().unwrap_err(), error);
                assert!(pending.is_evaluated());
            }
            schedule(&[]).validate().unwrap();
            let a = Array::from_slice(&[1_f32, 2., 3., 4.], [2, 2]);
            let result = a.matmul(&a);
            let launches = device.kernel_launches();
            schedule(std::slice::from_ref(&result)).validate().unwrap();
            assert!(!result.is_evaluated());
            assert_eq!(device.kernel_launches(), launches);
            assert_eq!(result.to_vec::<f32>().unwrap(), [7., 10., 15., 22.]);
            let ids = Array::from([i32::MIN, -1, 0, i32::MAX]);
            assert_eq!((&ids + &ids).to_vec::<i32>().unwrap(), [0, -2, 0, -2]);
        });
    }

    #[test]
    fn host_views_hold_the_elements() {
        run(|| {
            let x = Array::from_slice(&[1_f32, 2., 3., 4., 5., 6.], [2, 3]) * 2.;
            let read = |a: &Array| -> Vec<f32> {
                let view = a.host_view().unwrap();
                let (shape, strides) = (a.shape(), view.strides());
                assert_eq!(strides.len(), shape.len());
                let at = |i: usize, j: usize| i as isize * strides[0] + j as isize * strides[1];
                (0..shape[0] as usize)
                    .flat_map(|i| (0..shape[1] as usize).map(move |j| (i, j)))
                    // SAFETY: an element of the view.
                    .map(|(i, j)| unsafe {
                        view.as_ptr().cast::<f32>().wrapping_offset(at(i, j)).read()
                    })
                    .collect()
            };
            assert_eq!(read(&x), [2., 4., 6., 8., 10., 12.]);
            assert_eq!(read(&x.t()), [2., 8., 4., 10., 6., 12.]);
            assert_eq!(read(&x.i(1..)), [8., 10., 12.]);
            assert!(read(&x.i(..0)).is_empty());
        });
    }

    #[test]
    fn attention_forms_agree_with_the_cpu() {
        use nuvec_core::fast::{AttentionOptions, scaled_dot_product_attention};
        fn values() -> Vec<(String, Vec<f32>)> {
            let mut out = Vec::new();
            for (width, rows) in [(48, 5), (64, 5), (160, 5), (256, 5), (256, 20)] {
                let wave = |step: f32| {
                    let n = 4 * rows * width;
                    let x: Vec<f32> = (0..n).map(|i| (i as f32 * step).sin()).collect();
                    Array::from_slice(&x, [1, 4, rows, width])
                };
                let (q, k, v) = (wave(0.37), wave(0.11), wave(0.7));
                let n = rows * rows;
                let bias: Vec<f32> = (0..n).map(|i| -(i % 7) as f32).collect();
                let bias = Array::from_slice(&bias, [rows, rows]);
                let keep: Vec<bool> = (0..n).map(|i| i % rows <= i / rows).collect();
                let keep = Array::from_slice(&keep, [rows, rows]);
                for (name, options) in [
                    ("full", AttentionOptions::default()),
                    ("causal", AttentionOptions::causal()),
                    ("bias", AttentionOptions::default().mask(&bias)),
                    ("keep", AttentionOptions::default().mask(&keep)),
                ] {
                    let y = scaled_dot_product_attention(&q, &k, &v, 0.125, &options);
                    out.push((format!("{name} {width} {rows}"), y.to_vec::<f32>().unwrap()));
                }
            }
            out
        }
        run(|| {
            let expected = with_stream(Device::cpu(), values);
            for ((name, got), (_, want)) in values().into_iter().zip(expected) {
                assert_eq!(got.len(), want.len(), "{name}");
                for (a, b) in got.iter().zip(&want) {
                    assert!((a - b).abs() < 2e-5, "{name}: {a} vs {b}");
                }
            }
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
            // Values past the rotated width pass through.
            let y = fast::rope(&x, 64, true, Some(1e6), 1., &Array::from(1i32), None);
            let y = y.to_vec::<f32>().unwrap();
            assert!((y[0] - (1f32.cos() - 1f32.sin())).abs() < 1e-5);
            assert_eq!(y[64..128], [1.; 64]);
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
            let before = device.kernel_launches();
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
            let strided = Array::from_slice(&data, [320, 4]).transpose([1, 0]);
            let packed = strided.multiply(Array::from([1_f32]));
            assert_eq!(
                strided.quantized_matmul(&q, true).to_vec::<f32>().unwrap(),
                packed.quantized_matmul(&q, true).to_vec::<f32>().unwrap()
            );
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

    /// Every bf16 operation of a decoder layer agrees with the CPU to a rounding step.
    #[test]
    fn half_decoder_operations() {
        use nuvec_core::fast::{self, AttentionOptions};
        use nuvec_core::{DType, Quantized, ops};
        fn values() -> Vec<(&'static str, Vec<f32>)> {
            let wave = |n: usize, shape: &[usize]| {
                let x: Vec<f32> = (0..n).map(|i| (i as f32 * 0.37).sin()).collect();
                Array::from_slice(&x, shape).astype(DType::BF16)
            };
            let x = wave(2 * 12 * 128, &[1, 2, 12, 128]);
            let weight = wave(128, &[128]);
            let words: Vec<u32> = (0..5 * 32u32)
                .map(|i| i.wrapping_mul(2_654_435_761))
                .collect();
            let table = Array::from_slice(&words, [5, 32]);
            let (scales, biases) = (wave(20, &[5, 4]), wave(20, &[5, 4]));
            let ids = Array::from_slice(&[3_u32, 0, 4], [3]);
            // An odd first row: its scales do not start on a word.
            let shifted = wave(21, &[21]).i(1..).reshape([5, 4]);
            let rows = |s: &Array| {
                let take = |a: &Array| a.take(&ids, 0);
                Quantized::affine(take(&table), take(s), take(&biases), 64, 4).dequantize(None)
            };
            let cache = ops::zeros([1, 2, 16, 128], DType::BF16);
            let keys = cache.slice_update(&x, (.., .., 1..13, ..));
            let prefix = keys.i((.., .., ..13, ..));
            let causal = AttentionOptions::causal();
            let attend = |q: &Array| {
                let y = fast::scaled_dot_product_attention(q, &prefix, &prefix, 0.125, &causal);
                y.transpose([0, 2, 1, 3])
            };
            let outputs = [
                ("rms_norm", fast::rms_norm(&x, &weight, 1e-6)),
                (
                    "rope",
                    fast::rope(&x, 128, false, Some(1e6), 1., &Array::from(3i32), None),
                ),
                ("silu", x.multiply(x.sigmoid())),
                ("add", x.add(x.i((.., .., ..1, ..)))),
                ("embedding", rows(&scales)),
                ("shifted embedding", rows(&shifted)),
                ("cache", keys.clone()),
                ("join", ops::concatenate(&[x.clone(), prefix.clone()], 2)),
                ("decode", attend(&x.i((.., .., ..1, ..)))),
                ("prefill", attend(&x)),
            ];
            let read = |a: &Array| a.astype(DType::F32).to_vec::<f32>().unwrap();
            let mut out: Vec<_> = outputs.iter().map(|(name, a)| (*name, read(a))).collect();
            let best = x.reshape([24, 128]).argmax(-1).to_vec::<u32>().unwrap();
            out.push(("argmax", best.into_iter().map(|i| i as f32).collect()));
            out
        }
        run(|| {
            let expected = with_stream(Device::cpu(), values);
            for ((name, got), (_, want)) in values().into_iter().zip(expected) {
                assert_eq!(got.len(), want.len());
                for (i, (a, b)) in got.iter().zip(&want).enumerate() {
                    let tolerance = b.abs() / 128. + 4e-3;
                    assert!((a - b).abs() <= tolerance, "{name} {i}: {a} vs {b}");
                }
            }
        });
    }

    #[test]
    fn fused_steps_keep_the_bits_of_separate_kernels() {
        use nuvec_core::DType;
        use nuvec_core::graph::{self, BinaryOp, Fused, FusedRef::*, Primitive, UnaryOp};
        run(|| {
            for dtype in [DType::F32, DType::BF16] {
                let wave = |n: usize, step: f32| {
                    let x: Vec<f32> = (0..n).map(|i| (i as f32 * step).sin() * 9.).collect();
                    Array::from_slice(&x, [n as i32]).astype(dtype)
                };
                let shape = [3, 300];
                let gate = wave(900, 0.37).reshape(shape);
                let half = Array::from([0.5_f32]).astype(dtype);
                let views = [
                    wave(900, 0.11).reshape(shape),
                    wave(901, 0.11).i(1..).reshape(shape),
                    wave(900, 0.11).reshape([300, 3]).t(),
                    half.broadcast_to(shape),
                    wave(3, 0.5).reshape([3, 1]).broadcast_to(shape),
                ];
                let bits = match dtype {
                    DType::F32 => u64::from(0.3_f32.to_bits()),
                    _ => u64::from(nuvec_core::bf16::from_f32(0.3).to_bits()),
                };
                let steps = vec![
                    (Primitive::Unary(UnaryOp::Sigmoid), vec![Input(0)]),
                    (
                        Primitive::Binary(BinaryOp::Multiply),
                        vec![Input(0), Step(0)],
                    ),
                    (
                        Primitive::Binary(BinaryOp::Multiply),
                        vec![Step(1), Input(1)],
                    ),
                    (Primitive::Binary(BinaryOp::Add), vec![Step(2), Constant(0)]),
                ];
                let fused =
                    Fused::with_constants(&[dtype; 2], &[(dtype, bits)], steps, &[3]).unwrap();
                let read = |x: &Array| {
                    let x = x.astype(DType::F32).to_vec::<f32>().unwrap();
                    x.into_iter().map(f32::to_bits).collect::<Vec<_>>()
                };
                for (i, up) in views.iter().enumerate() {
                    let inputs = vec![gate.clone(), up.clone()];
                    let y = graph::from_primitive(Primitive::Compiled(fused.clone()), inputs);
                    let add = Array::from([0.3_f32]).astype(dtype);
                    let want = gate.multiply(gate.sigmoid()).multiply(up).add(&add);
                    assert_eq!(read(&y.unwrap()[0]), read(&want), "{dtype:?} view {i}");
                }
            }
        });
    }

    #[test]
    fn rotations_read_transposed_heads() {
        use nuvec_core::{DType, fast};
        run(|| {
            for (dtype, batch) in [(DType::F32, 1), (DType::BF16, 1), (DType::F32, 2)] {
                let n = batch * 7 * 3 * 16;
                let x: Vec<f32> = (0..=n).map(|i| (i as f32 * 0.37).sin()).collect();
                let x = Array::from_slice(&x, [n + 1]).astype(dtype);
                // One element in, and heads and tokens swapped.
                let x = x.i(1..).reshape([batch, 7, 3, 16]).transpose([0, 2, 1, 3]);
                let packed = x.multiply(Array::from([1_f32]).astype(dtype));
                for traditional in [false, true] {
                    let turn = |x: &Array| {
                        let at = Array::from(5i32);
                        let y = fast::rope(x, 16, traditional, Some(1e4), 1., &at, None);
                        y.astype(DType::F32).to_vec::<f32>().unwrap()
                    };
                    let count = Runtime::shared().unwrap().kernel_launches();
                    let got = turn(&x);
                    let launches = Runtime::shared().unwrap().kernel_launches() - count;
                    assert_eq!(got, turn(&packed), "{dtype:?} {batch} {traditional}");
                    // The rotation, a conversion of bf16, and a packing copy of a batch.
                    let extra = usize::from(dtype == DType::BF16) + usize::from(batch > 1);
                    assert!(launches as usize <= 2 + extra, "{launches} launches");
                }
            }
        });
    }

    /// One launch with the bits of the separate norm, rotation and cache write.
    #[test]
    fn heads_norm_rotate_and_reach_the_cache_together() {
        use nuvec_core::{DType, fast};
        run(|| {
            let runtime = Runtime::shared().unwrap();
            let shapes = [(1, 64), (1, 128), (2, 192), (1, 256)];
            for (dtype, (batch, d)) in [DType::F32, DType::BF16]
                .into_iter()
                .flat_map(|t| shapes.map(|s| (t, s)))
            {
                let wave = |n: usize, f: f32| {
                    let x: Vec<f32> = (0..n).map(|i| (i as f32 * f).sin() * 3.).collect();
                    Array::from_slice(&x, [n]).astype(dtype)
                };
                let x = wave(batch * 7 * 3 * d + 1, 0.37);
                let heads = x.i(1..).reshape([batch as i32, 7, 3, d as i32]);
                let x = heads.transpose([0, 2, 1, 3]);
                let (w, old) = (wave(d, 0.11), wave(batch * 3 * 16 * d, 0.7));
                let rotation = || fast::Rotation {
                    dims: d as i32,
                    traditional: false,
                    base: Some(1e4),
                    scale: 1.,
                    freqs: None,
                };
                let bits = |x: &Array| {
                    let x = x.astype(DType::F32).to_vec::<f32>().unwrap();
                    x.into_iter().map(f32::to_bits).collect::<Vec<_>>()
                };
                x.eval().unwrap();
                w.eval().unwrap();
                old.eval().unwrap();
                for norm in [None, Some((&w, 1e-6))] {
                    let case = format!("{dtype:?} {batch}x{d} norm {}", norm.is_some());
                    let h = norm.map_or(x.clone(), |(w, eps)| fast::rms_norm(&x, Some(w), eps));
                    let at = Array::from(5i32);
                    let want = fast::rope(&h, d as i32, false, Some(1e4), 1., &at, None);
                    let launches = runtime.kernel_launches();
                    let got = fast::norm_rope(&x, norm, rotation(), 5, None);
                    got.eval().unwrap();
                    assert_eq!(runtime.kernel_launches() - launches, 1, "{case}");
                    assert_eq!(bits(&got), bits(&want), "{case}");
                    for shared in [false, true] {
                        let ones = Array::from([1_f32]).astype(dtype);
                        let cache = old.multiply(&ones);
                        let cache = cache.reshape([batch as i32, 3, 16, d as i32]);
                        cache.eval().unwrap();
                        let before = bits(&cache);
                        let reader = shared.then(|| cache.clone());
                        let written = cache.slice_update(&want, (.., .., 5..12, ..));
                        let written = bits(&written);
                        let cache = cache.multiply(&ones);
                        cache.eval().unwrap();
                        let alias = shared.then(|| cache.clone());
                        let launches = runtime.kernel_launches();
                        let y = fast::norm_rope(&x, norm, rotation(), 5, Some(&cache));
                        drop(cache);
                        y.eval().unwrap();
                        let count = runtime.kernel_launches() - launches;
                        assert_eq!(count, 1 + u64::from(shared), "{case} shared {shared}");
                        assert_eq!(bits(&y), written, "{case} shared {shared}");
                        for kept in reader.iter().chain(&alias) {
                            assert_eq!(bits(kept), before, "{case}");
                        }
                    }
                }
            }
        });
    }

    fn wave(shape: &[i32], f: f32, dtype: nuvec_core::DType) -> Array {
        let n: i32 = shape.iter().product();
        let x: Vec<f32> = (0..n).map(|i| (i as f32 * f).sin() * 2.).collect();
        Array::from_slice(&x, [n]).reshape(shape).astype(dtype)
    }

    fn floats(x: &Array) -> Vec<f32> {
        x.astype(nuvec_core::DType::F32).to_vec::<f32>().unwrap()
    }

    /// The largest difference, relative to the largest value.
    fn apart(got: &Array, want: &Array) -> f32 {
        assert_eq!(got.shape(), want.shape());
        let (got, want) = (floats(got), floats(want));
        let top = want.iter().fold(1e-6_f32, |m, w| m.max(w.abs()));
        let worst = got.iter().zip(&want).map(|(g, w)| (g - w).abs());
        // A NaN is as far apart as it gets.
        worst.fold(0_f32, |m, e| if e <= m { m } else { e }) / top
    }

    /// Room for the rounding of the results themselves.
    fn room(dtype: nuvec_core::DType) -> f32 {
        match dtype {
            nuvec_core::DType::BF16 => 1. / 128.,
            nuvec_core::DType::F16 => 1. / 512.,
            _ => 2e-5,
        }
    }

    /// Launches of evaluating `out`, whose inputs are evaluated.
    fn launches(out: &[Array]) -> u64 {
        let device = Runtime::shared().unwrap();
        let before = device.kernel_launches();
        nuvec_core::eval(&out.to_vec()).unwrap();
        device.kernel_launches() - before
    }

    /// One launch with the CPU's values, and the same bits for a sequence in pieces.
    #[test]
    fn gated_delta_agrees_with_the_cpu() {
        use nuvec_core::{DType::*, ops};
        run(|| {
            for (types, [b, t, hk, hv, dk, dv], wide) in [
                ([F32; 4], [1, 1, 1, 1, 32, 1], false),
                ([F32; 4], [2, 37, 4, 8, 64, 5], true),
                ([BF16, F32, BF16, F32], [1, 130, 16, 32, 128, 128], false),
                ([F16, F16, F32, F16], [3, 5, 2, 2, 256, 9], true),
                ([BF16; 4], [2, 9, 2, 6, 96, 7], false),
            ] {
                let name = format!("{types:?} {b} {t} {hk} {hv} {dk} {dv}");
                let small = 0.4 / (dk as f32).sqrt();
                let q = &wave(&[b, t, hk, dk], 0.71, F32) * small;
                let k = &wave(&[b, t, hk, dk], 0.37, F32) * small;
                let [q, k] = [q, k].map(|x| x.astype(types[0]));
                let v = wave(&[b, t, hv, dv], 0.53, types[0]);
                let gate = &wave(&[b, t, hv, if wide { dk } else { 1 }], 0.19, F32) * 0.2 + 0.5;
                let gate = if wide { gate } else { gate.squeeze(-1) }.astype(types[1]);
                let beta = (&wave(&[b, t, hv], 0.23, F32) * 0.2 + 0.5).astype(types[2]);
                let state = wave(&[b, hv, dv, dk], 0.11, types[3]);
                let inputs = [q, k, v, gate, beta, state];
                nuvec_core::eval(&inputs.to_vec()).unwrap();
                let rule = |[q, k, v, g, beta, state]: &[Array; 6]| {
                    let (y, s) = nuvec_core::fast::gated_delta(q, k, v, g, beta, state);
                    [y, s]
                };
                let got = rule(&inputs);
                assert_eq!(launches(&got), 1, "{name}");
                let want = with_stream(Device::cpu(), || {
                    let want = rule(&inputs);
                    nuvec_core::eval(&want.to_vec()).unwrap();
                    want
                });
                for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                    let far = apart(g, w);
                    assert!(far <= room(g.dtype()), "{name}, output {i}: {far}");
                }
                // Half states round between pieces.
                if t > 1 && types[3] == F32 {
                    let mut state = inputs[5].clone();
                    let mut parts = Vec::new();
                    for (from, to) in [(0, 1), (1, t / 2 + 1), (t / 2 + 1, t)] {
                        let mut piece = inputs.clone().map(|x| match x.shape()[1] == t {
                            true => x.i((.., from..to)),
                            false => x,
                        });
                        piece[5] = state;
                        let [y, next] = rule(&piece);
                        parts.push(y);
                        state = next;
                    }
                    let y = ops::concatenate(&parts, 1);
                    assert_eq!(floats(&y), floats(&got[0]), "{name}: in pieces");
                    assert_eq!(floats(&state), floats(&got[1]), "{name}: state in pieces");
                }
            }
        });
    }

    #[test]
    fn causal_convolutions_agree_with_the_cpu() {
        use nuvec_core::DType::*;
        run(|| {
            for (b, l, c, taps) in [
                (1, 1, 1, 1),
                (2, 1, 40, 4),
                (1, 2, 7, 4),
                (2, 700, 33, 4),
                (1, 3, 5, 9),
                (3, 65, 16, 1),
            ] {
                for dtype in [F32, BF16, F16] {
                    for silu in [false, true] {
                        let name = format!("{dtype:?} {b} {l} {c} {taps} {silu}");
                        let x = wave(&[b, l, c], 0.37, dtype);
                        let w = wave(&[c, taps, 1], 0.7, dtype);
                        let state = match taps {
                            1 => x.i((.., ..0, ..)),
                            _ => wave(&[b, taps - 1, c], 0.21, dtype),
                        };
                        nuvec_core::eval(&vec![x.clone(), w.clone(), state.clone()]).unwrap();
                        let conv = || {
                            let (y, s) = nuvec_core::fast::causal_conv1d(&x, &w, &state, silu);
                            [y, s]
                        };
                        let got = conv();
                        assert_eq!(launches(&got), 1, "{name}");
                        let want = with_stream(Device::cpu(), || {
                            let want = conv();
                            nuvec_core::eval(&want.to_vec()).unwrap();
                            want
                        });
                        let far = apart(&got[0], &want[0]);
                        assert!(far <= room(dtype), "{name}: {far}");
                        assert_eq!(floats(&got[1]), floats(&want[1]), "{name}: state");
                    }
                }
            }
        });
    }

    #[test]
    fn layer_norms_agree_with_the_cpu() {
        use nuvec_core::DType::*;
        run(|| {
            for (rows, d) in [(1, 1), (3, 5), (2, 256), (7, 257), (65, 1000)] {
                for dtype in [F32, BF16, F16] {
                    let x = wave(&[rows, d], 0.37, dtype);
                    let [w, bias] = [0.7, 0.11].map(|f| wave(&[d], f, dtype));
                    nuvec_core::eval(&vec![x.clone(), w.clone(), bias.clone()]).unwrap();
                    for (w, bias) in [
                        (None, None),
                        (Some(&w), None),
                        (None, Some(&bias)),
                        (Some(&w), Some(&bias)),
                    ] {
                        let name =
                            format!("{dtype:?} {rows} {d} {} {}", w.is_some(), bias.is_some());
                        let norm = || nuvec_core::fast::layer_norm(&x, w, bias, 1e-5);
                        let got = norm();
                        // The number that stands for a missing scale may be a launch too.
                        let most = 1 + u64::from(w.is_none()) + u64::from(bias.is_none());
                        assert!(launches(std::slice::from_ref(&got)) <= most, "{name}");
                        let want = with_stream(Device::cpu(), || {
                            let want = norm();
                            want.eval().unwrap();
                            want
                        });
                        let far = apart(&got, &want);
                        assert!(far <= room(dtype), "{name}: {far}");
                    }
                }
            }
        });
    }

    /// A stack is one launch, and each of its products has the bits it has alone.
    #[test]
    fn stacks_are_one_launch() {
        use nuvec_core::DType::*;
        run(|| {
            for dtype in [F32, BF16, F16] {
                for (count, m, k, n) in [
                    (300, 8, 8, 8),
                    (40, 64, 64, 64),
                    (9, 1, 512, 640),
                    (5, 130, 96, 72),
                    (3, 257, 130, 65),
                ] {
                    let x = wave(&[count, m, k], 0.37, dtype);
                    let y = wave(&[count, k, n], 0.7, dtype);
                    // Stored the other way round, as attention's products are.
                    let turned = wave(&[count, n, k], 0.7, dtype);
                    let shared = wave(&[1, m, k], 0.29, dtype);
                    let all = vec![x.clone(), y.clone(), turned.clone(), shared.clone()];
                    nuvec_core::eval(&all).unwrap();
                    let turned = turned.transpose([0, 2, 1]);
                    for (form, x, y) in [
                        ("dense", &x, &y),
                        ("transposed", &x, &turned),
                        ("shared", &shared, &y),
                    ] {
                        let name = format!("{dtype:?} {count} {m} {k} {n} {form}");
                        let got = x.matmul(y);
                        let used = launches(std::slice::from_ref(&got));
                        // Packing a factor is one more.
                        assert!(used <= 2, "{name}: {used} launches");
                        for i in [0, count / 2, count - 1] {
                            let at = |x: &Array| match x.shape()[0] {
                                1 => x.i(0),
                                _ => x.i(i),
                            };
                            let alone = at(x).matmul(&at(y));
                            let far = apart(&got.i(i), &alone);
                            let same = floats(&got.i(i)) == floats(&alone);
                            // Below the tiles' size a stack has a kernel of its own.
                            let small = m * k * n <= 1 << 14;
                            assert!(same || small && far <= room(dtype), "{name} {i}: {far}");
                        }
                    }
                }
            }
        });
    }

    /// With `row_exact`, up to eight queries have the bits each has alone.
    #[test]
    fn few_queries_do_not_depend_on_their_number() {
        use nuvec_core::{DType, fast};
        run(|| {
            nuvec_core::with_row_exact(|| {
                for (d, n, length) in [
                    (64, 9, 8),
                    (128, 40, 5),
                    (128, 300, 8),
                    (256, 50, 3),
                    (256, 700, 8),
                    // Some rows see 512 keys at most, the others more.
                    (128, 516, 8),
                    (64, 3000, 5),
                ] {
                    for dtype in [DType::F32, DType::BF16] {
                        let q = wave(&[1, 4, length, d], 0.71, dtype);
                        let [k, v] = [0.37, 0.53].map(|f| wave(&[1, 2, n, d], f, dtype));
                        let options = fast::AttentionOptions::causal();
                        let attend = |q: &Array, seen: i32| {
                            let [k, v] = [&k, &v].map(|x| x.i((.., .., 0..seen, ..)));
                            floats(&fast::scaled_dot_product_attention(
                                q, &k, &v, 0.1, &options,
                            ))
                        };
                        let all = attend(&q, n);
                        let all = Array::from_slice(&all, [1, 4, length, d]);
                        for i in [0, length / 2, length - 1] {
                            let row = |x: &Array| x.i((.., .., i..i + 1, ..));
                            let alone = attend(&row(&q), n - length + 1 + i);
                            assert!(
                                floats(&row(&all)) == alone,
                                "{dtype:?} {d} {n} {length} {i}"
                            );
                        }
                    }
                }
            })
        });
    }

    /// Recorded inside the mode, attention, a step and a rounded product are exact when they are
    /// evaluated outside.
    #[test]
    fn the_mode_stays_with_what_was_recorded_in_it() {
        use nuvec_core::{DType, fast, with_row_exact};
        run(|| {
            let mut differ = [0; 2];
            for (d, n) in [(128, 300), (256, 700), (128, 3000), (64, 3000)] {
                for dtype in [DType::F32, DType::BF16] {
                    let name = format!("{dtype:?} {d} {n}");
                    let attend = || {
                        let q = wave(&[1, 4, 8, d], 0.71, dtype);
                        let [k, v] = [0.37, 0.53].map(|f| wave(&[1, 2, n, d], f, dtype));
                        let options = fast::AttentionOptions::causal();
                        fast::scaled_dot_product_attention(&q, &k, &v, 0.1, &options)
                    };
                    let step = || {
                        let q = wave(&[16, 4, 1, d], 0.71, dtype);
                        let cache = [0.37, 0.53].map(|f| wave(&[1, 2, n, d], f, dtype));
                        let spans = vec![0..=n as usize - 1; 16];
                        let caches = vec![cache; 16];
                        fast::attention_step(&q, None, caches, &spans, 0.1, None).0
                    };
                    let forms: [&dyn Fn() -> Array; 2] = [&attend, &step];
                    for (form, differ) in forms.iter().zip(&mut differ) {
                        let exact = with_row_exact(|| floats(&form()));
                        let recorded = with_row_exact(form);
                        assert!(floats(&recorded) == exact, "{name}: recorded inside");
                        let outside = form();
                        assert!(
                            with_row_exact(|| floats(&outside)) == exact,
                            "{name}: evaluated inside"
                        );
                        *differ += usize::from(floats(&form()) != exact);
                    }
                }
            }
            assert!(
                differ[0] > 0 && differ[1] > 0,
                "no form differs: {differ:?}"
            );
            let small = 1. + f32::EPSILON;
            let x = Array::from_slice(&[small; 16], [16, 1]);
            let ones = Array::from_slice(&[1f32; 16], [1, 16]);
            nuvec_core::set_tf32(true);
            let product = with_row_exact(|| x.matmul(&ones)).to_vec::<f32>();
            nuvec_core::set_tf32(false);
            assert_eq!(product.unwrap(), [small; 256]);
        });
    }

    /// With `row_exact`, sequences with caches of their own step together with the bits each has alone: two
    /// launches for up to 32, in place unless something else holds a cache.
    #[test]
    fn attention_steps_have_the_bits_of_attention_alone() {
        use nuvec_core::{DType, fast, ops, random};
        let floats = |a: &Array| a.astype(DType::F32).to_vec::<f32>().unwrap();
        run(|| {
            nuvec_core::with_row_exact(|| {
                let device = Runtime::shared().unwrap();
                // Keys of its own: the thread's would outlive the test.
                let drawn = std::cell::Cell::new(0);
                let key = || random::key(drawn.replace(drawn.get() + 1));
                // The last position seen, the first, and the capacity.
                let some = [(0, 0, 1), (7, 0, 256), (200, 101, 256), (1023, 0, 1024)];
                let many: Vec<_> = (0..40).map(|i| (i + 3, i / 2, 64)).collect();
                for (dtype, heads, kv, d, lanes) in [
                    (DType::F32, 4, 4, 64, &some[..]),
                    (DType::F32, 8, 2, 128, &some[..]),
                    (DType::BF16, 8, 2, 128, &many[..]),
                    (DType::F16, 4, 1, 256, &some[..]),
                    (DType::F32, 4, 2, 256, &many[..]),
                ] {
                    let name = format!("{dtype:?} {heads}/{kv} of {d}, {} sequences", lanes.len());
                    let normal = |shape: [i32; 4]| {
                        let x = random::normal(shape, DType::F32, 0.0, 1.0, &key()).astype(dtype);
                        x.eval().unwrap();
                        x
                    };
                    let b = lanes.len() as i32;
                    let q = normal([b, heads, 1, d]);
                    // The projections' layout, transposed.
                    let [k, v] = [(); 2].map(|()| normal([b, 1, kv, d]).transpose([0, 2, 1, 3]));
                    let sinks = (d == 128).then(|| normal([1, 1, 1, heads]).reshape([heads]));
                    let caches: Vec<[Array; 2]> = lanes
                        .iter()
                        .map(|&(_, _, n)| [(); 2].map(|()| normal([1, kv, n, d])))
                        .collect();
                    let spans: Vec<_> = lanes
                        .iter()
                        .map(|&(at, first, _)| first as usize..=at as usize)
                        .collect();
                    let scale = (d as f32).sqrt().recip();
                    let step = |new, caches| {
                        let (out, caches) =
                            fast::attention_step(&q, new, caches, &spans, scale, sinks.as_ref());
                        nuvec_core::eval(&(out.clone(), caches.clone())).unwrap();
                        (out, caches)
                    };
                    let before: Vec<_> = caches.iter().flatten().map(floats).collect();
                    let (got, written) = step(Some([&k, &v]), caches.clone());
                    let after: Vec<_> = caches.iter().flatten().map(floats).collect();
                    assert!(before == after, "{name}: a held cache changed");
                    // Again on caches nothing else holds.
                    let own: Vec<[Array; 2]> = caches
                        .iter()
                        .map(|pair| pair.each_ref().map(|c| ops::copy(c)))
                        .collect();
                    nuvec_core::eval(&own).unwrap();
                    let at: Vec<_> = own.iter().flatten().map(Array::buffer_id).collect();
                    let (launches, parts) = (device.kernel_launches(), lanes.len().div_ceil(32));
                    let (again, own) = step(Some([&k, &v]), own);
                    // The transposed rows are dense, as each has one position. Many keys are shared
                    // out among blocks, whose sums one more launch joins.
                    let long = spans.iter().any(|s| s.end() - s.start() >= 512);
                    let used = device.kernel_launches() - launches;
                    assert_eq!(
                        used,
                        (2 + usize::from(long)) as u64 * parts as u64,
                        "{name}"
                    );
                    let now: Vec<_> = own.iter().flatten().map(Array::buffer_id).collect();
                    assert_eq!(at, now, "{name}: in place");
                    assert_eq!(floats(&again), floats(&got), "{name}: in place");
                    let (reads, _) = step(None, own);
                    assert_eq!(floats(&reads), floats(&got), "{name}: read only");
                    for (i, &(at, first, _)) in lanes.iter().enumerate() {
                        let row = i as i32..i as i32 + 1;
                        for ((old, new), rows) in caches[i].iter().zip(&written[i]).zip([&k, &v]) {
                            let want = old.slice_update(&rows.i(row.clone()), (.., .., at..at + 1));
                            assert_eq!(floats(new), floats(&want), "{name}: cache {i}");
                        }
                        let seen = written[i].each_ref().map(|a| a.i((.., .., first..at + 1)));
                        let options = fast::AttentionOptions::default().sinks(sinks.as_ref());
                        let q = q.i(row.clone());
                        let [k, v] = &seen;
                        let alone = fast::scaled_dot_product_attention(&q, k, v, scale, &options);
                        assert_eq!(floats(&got.i(row)), floats(&alone), "{name}: sequence {i}");
                    }
                }
            })
        });
    }

    /// Each sequence rotates from its own position, with the bits it has alone.
    #[test]
    fn rotations_take_a_position_per_sequence() {
        use nuvec_core::{DType, fast, random};
        let floats = |a: &Array| a.astype(DType::F32).to_vec::<f32>().unwrap();
        run(|| {
            for (dtype, d, l) in [
                (DType::F32, 16, 1),
                (DType::F32, 96, 3),
                (DType::BF16, 64, 2),
            ] {
                for (traditional, custom) in [(false, false), (true, false), (false, true)] {
                    let x = random::normal([3, 4, l, d], DType::F32, 0.0, 1.0, &random::key(8))
                        .astype(dtype);
                    let freqs = custom.then(|| (0..d / 2).map(|i| (3 * i + 1) as f32).collect());
                    let freqs: Option<Array> = freqs;
                    let base = (!custom).then_some(1e6);
                    let rope = |x: &Array, at: &Array| {
                        floats(&fast::rope(
                            x,
                            d,
                            traditional,
                            base,
                            1.0,
                            at,
                            freqs.as_ref(),
                        ))
                    };
                    let at = [3, 700, 40_000];
                    let got = rope(&x, &Array::from(at));
                    for (i, (at, got)) in at.iter().zip(got.chunks(got.len() / 3)).enumerate() {
                        let i = i as i32;
                        assert_eq!(
                            got,
                            rope(&x.i(i..i + 1), &Array::from(*at)),
                            "{dtype:?} {d}"
                        );
                    }
                }
            }
        });
    }

    /// Per-sequence positions give the bits of the separate operations.
    #[test]
    fn heads_rotate_at_their_own_positions() {
        use nuvec_core::{DType, fast, ops};
        run(|| {
            let runtime = Runtime::shared().unwrap();
            let (b, h, l) = (3, 2, 2);
            let positions = Array::from([5i32, 42, 1000]);
            for (dtype, d) in [DType::F32, DType::F16, DType::BF16]
                .into_iter()
                .flat_map(|t| [64, 128, 192, 256].map(|d| (t, d)))
            {
                let x = wave(&[b, l, h, d], 0.37, dtype).transpose([0, 2, 1, 3]);
                let w = wave(&[d], 0.11, dtype);
                let own: Array = (0..d / 2).map(|i| 1.5 + i as f32 * 0.75).collect();
                for x in [&x, &w, &own, &positions] {
                    x.eval().unwrap();
                }
                for (norm, freqs) in [(true, false), (false, false), (true, true)] {
                    let norm = norm.then_some((&w, 1e-6));
                    let freqs = freqs.then_some(&own);
                    let base = freqs.is_none().then_some(1e4);
                    let rotation = || fast::Rotation {
                        dims: d,
                        traditional: false,
                        base,
                        scale: 1.,
                        freqs,
                    };
                    let case = format!("{dtype:?} {d} {} {}", norm.is_some(), freqs.is_some());
                    // Each sequence alone, at its position.
                    let parts: Vec<Array> = [5, 42, 1000]
                        .iter()
                        .zip(0..)
                        .map(|(&at, s)| {
                            let x = x.i((s..s + 1, .., .., ..));
                            fast::norm_rope(&x, norm, rotation(), at, None)
                        })
                        .collect();
                    let want = ops::concatenate(&parts, 0);
                    let launches = runtime.kernel_launches();
                    let got = fast::norm_rope_at(&x, norm, rotation(), &positions);
                    got.eval().unwrap();
                    assert_eq!(runtime.kernel_launches() - launches, 1, "{case}");
                    assert!(floats(&got) == floats(&want), "{case}");
                }
            }
        });
    }

    #[test]
    fn argmax_takes_the_first_maximum_of_any_width() {
        run(|| {
            for width in [1_usize, 2, 3, 5, 8, 9, 1023, 4097, 151_936] {
                let value = |i: usize| ((i.wrapping_mul(2_654_435_761) >> 7) % 97) as f32;
                let mut x: Vec<f32> = (0..3 * width).map(|i| value(i % (width + 1))).collect();
                x[2 * width + width / 2] = f32::NAN;
                x[3 * width - 1] = f32::NAN;
                let find = || {
                    let x = Array::from_slice(&x, [3, width as i32]);
                    let half = x.astype(nuvec_core::DType::BF16);
                    [x, half].map(|x| x.argmax(-1).to_vec::<u32>().unwrap())
                };
                assert_eq!(find(), with_stream(Device::cpu(), find), "{width}");
            }
        });
    }

    #[test]
    fn half_products() {
        run(|| {
            use nuvec_core::{DType, bf16, f16};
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
            let block = base.slice_update(&one, (.., 1..3, 0..2, ..));
            for (i, value) in block.to_vec::<f32>().unwrap().into_iter().enumerate() {
                let inside = (1..3).contains(&(i / 4096)) && i / 128 % 32 < 2;
                assert_eq!(value, f32::from(u8::from(inside)));
            }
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
            let wide = file.array(8, DType::F64, &[1]).unwrap();
            assert_eq!(
                bytemuck::cast_slice::<_, u8>(&wide.to_vec::<f64>().unwrap()),
                &expected[4..12]
            );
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

    /// The same kernels with other values and sizes, started while earlier runs still wait: each
    /// keeps its own arguments. Reads and uploads in between see the work before them.
    #[test]
    fn repeated_kernels_keep_their_arguments() {
        let step = |i: usize| {
            let n = 64 + i % 7;
            let x = Array::from_slice(&vec![i as f32 + 1.; n * n], [n, n]);
            let mut y = x.clone();
            for _ in 0..5 {
                let rows = y.matmul(&x.t()).sum(1);
                y = &x + &(&rows / &rows.max(0)).expand_dims(0) * (i as f32);
            }
            y.sum(0)
        };
        run(|| {
            let pending: Vec<_> = (0..48).map(step).collect();
            for (i, y) in pending.iter().enumerate() {
                nuvec_core::async_eval(&[y]).unwrap();
                if i % 9 == 8 {
                    pending[i - 1].to_vec::<f32>().unwrap();
                }
            }
            for (i, y) in pending.iter().enumerate() {
                let want = with_stream(Device::cpu(), || step(i).to_vec::<f32>().unwrap());
                for (got, want) in y.to_vec::<f32>().unwrap().iter().zip(want) {
                    assert!(
                        (got - want).abs() <= want.abs() * 1e-5,
                        "{i}: {got} vs {want}"
                    );
                }
            }
        });
    }

    /// In a graph of kernels, those that need nothing of each other may overlap. Here large
    /// products race small ones that write into the same cache, join, and free memory that
    /// later kernels take. Integers show every misplaced read.
    #[test]
    fn overlapping_kernels_keep_their_order() {
        use nuvec_core::{DType, ops};
        run(|| {
            let (n, heads) = (512usize, 6usize);
            let eye = |k: f32| {
                let mut v = vec![0f32; n * n];
                (0..n).for_each(|i| v[i * n + i] = k);
                Array::from_slice(&v, [n, n])
            };
            let factors: Vec<Array> = (0..heads).map(|h| eye(h as f32)).collect();
            let mut cache = ops::zeros([heads, n], DType::F32);
            let mut expected = vec![0f32; heads * n];
            for round in 0..12 {
                let row: Vec<f32> = (0..n).map(|i| ((i * 7 + round) % 32) as f32).collect();
                let x = Array::from_slice(&row, [1, n]);
                let wide = x.broadcast_to([n, n]);
                let mut total = ops::zeros([1, n], DType::F32);
                for (h, factor) in factors.iter().enumerate() {
                    // Slow, and only its first row counts.
                    let slow = wide.matmul(factor).i(..1);
                    let quick = x.add(Array::from(h as f32));
                    let sum = slow.add(&quick);
                    let old = cache.i(h..h + 1);
                    cache = cache.slice_update(&sum.add(&old), (h..h + 1, ..));
                    total = total.add(sum.multiply(&quick));
                    for (i, e) in expected[h * n..][..n].iter_mut().enumerate() {
                        *e += row[i] * h as f32 + row[i] + h as f32;
                    }
                }
                let sums: Vec<f32> = (0..n)
                    .map(|i| {
                        let of = |h: f32| (row[i] * h + row[i] + h) * (row[i] + h);
                        (0..heads).map(|h| of(h as f32)).sum()
                    })
                    .collect();
                nuvec_core::eval(&[&cache, &total]).unwrap();
                assert_eq!(total.to_vec::<f32>().unwrap(), sums, "round {round}");
                assert_eq!(cache.to_vec::<f32>().unwrap(), expected, "round {round}");
            }
        });
    }

    /// Work without a kernel runs on the CPU between kernels, and its results return to the GPU.
    #[test]
    fn work_without_a_kernel_runs_on_the_cpu() {
        use nuvec_core::{Complex64, DType, linalg};
        run(|| {
            let x = Array::from_slice(&[1_f32, 2., 3., 5.], [2, 2]);
            let spd = x.matmul(&x.t());
            let root = linalg::cholesky(&spd, false);
            let back = (root.matmul(&root.t()) - &spd).abs().max(..);
            assert!(back.item::<f32>().unwrap() < 1e-5);
            // Doubles from singles and back, with views and in-place updates on the way.
            let wide = (&x + &x).astype(DType::F64).t() / 3.0;
            assert_eq!(wide.dtype(), DType::F64);
            let thirds = [2. / 3., 2., 4. / 3., 10. / 3.];
            assert_eq!(wide.to_vec::<f64>().unwrap(), thirds);
            let set = wide.at((0, ..)).set(Array::from([1_f64, 2.]));
            assert_eq!(
                (set.astype(DType::F32) * &x).to_vec::<f32>().unwrap()[..2],
                [1., 4.]
            );
            // The same bits under another type, in either memory.
            let pairs = (&x + 0_f32).view(DType::Complex64);
            let pairs = pairs.to_vec::<Complex64>().unwrap();
            assert_eq!(pairs, [Complex64::new(1., 2.), Complex64::new(3., 5.)]);
            let deep = (0..8).fold(&x + &x, |x, _| x.expand_dims(0));
            assert_eq!((&deep + &deep).to_vec::<f32>().unwrap(), [4., 8., 12., 20.]);
        });
    }

    /// Arrays of the CPU and of CUDA mix in either direction, whatever their layout, and a host
    /// array is copied to the GPU once.
    #[test]
    fn devices_mix() {
        run(|| {
            let on_cpu = |f: &dyn Fn() -> Array| with_stream(Device::cpu(), f);
            let host = on_cpu(&|| Array::from_slice(&[1_f32, 2., 3., 4., 5., 6.], [2, 3]));
            let x = Array::from_slice(&[10_f32, 20., 30.], [3]);
            // Host arrays and views of them in kernels.
            assert_eq!(
                (&host + &x).to_vec::<f32>().unwrap(),
                [11., 22., 33., 14., 25., 36.]
            );
            let views = [
                on_cpu(&|| host.t()),
                on_cpu(&|| host.i((.., (..).step(-1))).t()),
                on_cpu(&|| host.i((1, ..)).broadcast_to([2, 3]).t()),
            ];
            let want = [
                [1., 4., 2., 5., 3., 6.],
                [3., 6., 2., 5., 1., 4.],
                [4., 4., 5., 5., 6., 6.],
            ];
            for (view, want) in views.iter().zip(want) {
                let want = want.map(|v: f32| v * 2.);
                assert_eq!((view * 2_f32).to_vec::<f32>().unwrap(), want);
            }
            // CUDA results, finished or not, in CPU operations, and back.
            let y = &x * &x;
            let z = on_cpu(&|| y.astype(nuvec_core::DType::F64) + 1.);
            assert_eq!(z.to_vec::<f64>().unwrap(), [101., 401., 901.]);
            let back = on_cpu(&|| z.astype(nuvec_core::DType::F32)) - &y;
            assert_eq!(back.to_vec::<f32>().unwrap(), [1.; 3]);
            let spd = Array::from_slice(&[4_f32, 0., 0., 9.], [2, 2]) + 0_f32;
            let root = on_cpu(&|| nuvec_core::linalg::cholesky(&spd, false));
            assert_eq!(
                root.matmul(&spd).to_vec::<f32>().unwrap(),
                [8., 0., 0., 27.]
            );
            // An update of a host array leaves the original.
            let one = Array::from([0_f32]);
            let updated = host.clone().at((0, 0..1)).set(&one);
            assert_eq!(updated.to_vec::<f32>().unwrap(), [0., 2., 3., 4., 5., 6.]);
            assert_eq!(host.to_vec::<f32>().unwrap(), [1., 2., 3., 4., 5., 6.]);
            // The copy stays: a second use allocates its result only.
            let device = Runtime::shared().unwrap();
            let large = on_cpu(&|| Array::from_slice(&vec![1_f32; 1 << 20], [1 << 20]));
            let sum = |x: &Array| (x + 1_f32).sum(0).item::<f32>().unwrap();
            assert_eq!(sum(&large), 2_097_152.);
            let active = device.memory().active;
            assert!(active >= 4 << 20);
            assert_eq!(sum(&large), 2_097_152.);
            assert_eq!(device.memory().active, active);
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
                let error = (&x + &x).eval().unwrap_err();
                assert!(error.is_oom());
                assert!(
                    error.to_string().contains("16 bytes, 0 are free"),
                    "{error}"
                );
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
    if nuvec_core::device_report()[1].compiled() {
        nuvec_core::with_stream(Device::gpu(0), check_probabilities);
    }
}
