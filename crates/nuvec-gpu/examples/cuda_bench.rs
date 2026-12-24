//! CUDA bandwidth, reduction, GEMM and attention measurements as JSON lines.
//! `scripts/bench_cuda.py` measures MLX on the same shapes.

fn valid_args(args: &[&str]) -> bool {
    match args {
        []
        | ["attention" | "products" | "linear"]
        | ["gemm" | "sweep"]
        | ["gemm" | "sweep", "f32" | "tf32" | "f16" | "bf16"] => true,
        ["sweep", "f32" | "tf32" | "f16" | "bf16", side] => side.parse::<usize>().is_ok_and(|n| {
            n > 0
                && n.checked_mul(n)
                    .and_then(|len| len.checked_mul(4))
                    .is_some()
        }),
        _ => false,
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let args: Vec<_> = args.iter().map(String::as_str).collect();
    if !valid_args(&args) {
        eprintln!(
            "usage: cuda_bench [attention | products | linear | gemm [DTYPE] | sweep [DTYPE [SIZE]]]"
        );
        std::process::exit(2);
    }
    #[cfg(target_os = "linux")]
    imp::run(&args);
    #[cfg(not(target_os = "linux"))]
    {
        eprintln!("cuda_bench requires Linux with CUDA");
        std::process::exit(1);
    }
}

#[test]
fn validate_modes_before_allocating() {
    for args in [
        &[][..],
        &["attention"],
        &["products"],
        &["linear"],
        &["gemm", "f32"],
        &["gemm", "tf32"],
        &["sweep", "bf16", "8192"],
    ] {
        assert!(valid_args(args));
    }
    for args in [
        &["--attention"][..],
        &["attention", "99"],
        &["gemm", "f64"],
        &["sweep", "f16", "0"],
        &["sweep", "f16", "18446744073709551615"],
    ] {
        assert!(!valid_args(args));
    }
}

#[cfg(target_os = "linux")]
mod imp {
    use std::time::Instant;

    use nuvec_gpu::cuda::arrays;
    use nuvec_gpu::cuda::elementwise::{Arg, Binary, Step, Unary};
    use nuvec_gpu::cuda::kernels::{self, View};
    use nuvec_gpu::cuda::ptx::DType;
    use nuvec_gpu::cuda::{Buffer, Combine, Device, Format, Packing};

    fn time(d: &'static Device, iters: usize, mut f: impl FnMut()) -> f64 {
        for _ in 0..3 {
            f();
        }
        d.synchronize().unwrap();
        let t = Instant::now();
        for _ in 0..iters {
            f();
        }
        d.synchronize().unwrap();
        t.elapsed().as_secs_f64() / iters as f64
    }

    fn filled(d: &'static Device, bytes: usize) -> Buffer {
        let mut b = Buffer::new(d, bytes).unwrap();
        // Small values in every dtype (0x3c00 = 1.0 in f16 pairs; also a sane f32/bf16).
        for (i, x) in b.zeroed_mut().unwrap().iter_mut().enumerate() {
            *x = if i % 2 == 0 { 0x00 } else { 0x3c };
        }
        b
    }

    /// Values from -0.5 to 0.5 for a matrix product. A GPU at its power limit runs constant
    /// matrices faster than real ones.
    fn random(d: &'static Device, dtype: DType, len: usize) -> Buffer {
        let mut bytes = vec![0; len * dtype.size()];
        let mut seed = len as u64;
        for x in bytes.chunks_exact_mut(dtype.size()) {
            seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let bits = (seed >> 33) as u32;
            let value = (bits as f32 / (1u32 << 31) as f32 - 0.5).to_bits();
            match dtype {
                DType::F32 => x.copy_from_slice(&value.to_le_bytes()),
                DType::BF16 => x.copy_from_slice(&value.to_le_bytes()[2..]),
                // Below one half: a random sign, exponent and mantissa.
                DType::F16 => {
                    let half = (bits & 0x8000) | (12 + (bits >> 10) % 2) << 10 | bits & 0x3FF;
                    x.copy_from_slice(&(half as u16).to_le_bytes());
                }
            }
        }
        let mut b = Buffer::new(d, bytes.len()).unwrap();
        b.copy_from_host(&bytes).unwrap();
        b
    }

    fn name(d: DType) -> &'static str {
        match d {
            DType::F32 => "float32",
            DType::F16 => "float16",
            DType::BF16 => "bfloat16",
        }
    }

    fn attention(d: &'static Device) {
        const LEN: usize = 20 * 1500 * 64;
        let inputs = [0, 1, 2].map(|seed: usize| {
            let mut buffer = Buffer::new(d, LEN * 4).unwrap();
            for (i, dst) in buffer.zeroed_mut().unwrap().chunks_exact_mut(4).enumerate() {
                let x = (((i + 37 * seed) % 251) as f32 - 125.) / 128.;
                dst.copy_from_slice(&x.to_le_bytes());
            }
            buffer
        });
        let mut out = Buffer::new(d, LEN * 4).unwrap();
        let secs = time(d, 20, || {
            let dims = [1, 20, 20, 1500, 1500, 64];
            let op = kernels::Attention {
                scale: 0.125,
                ..kernels::Attention::new(inputs.each_ref().map(|b| (b, 0)), dims)
            };
            kernels::attention(d, DType::F32, &mut out, &op).unwrap();
        });
        println!(
            r#"{{"op":"Attention","route":"nuvec","dtype":"float32","shape":[1,20,1500,64],"output":"BLHD","ms":{:.6}}}"#,
            secs * 1e3
        );
    }

    /// Products with dense weights `[n, k]`, and restoring such weights from their codes.
    fn linear(d: &'static Device) {
        for ([n, k], layers) in [
            ([1024, 1024], 64),
            ([3072, 1024], 32),
            ([1024, 3072], 32),
            ([4096, 4096], 8),
            ([12288, 4096], 4),
            ([4096, 12288], 4),
        ] {
            let weights = random(d, DType::BF16, layers * n * k);
            let mut out = Buffer::new(d, n * k * 2).unwrap();
            for bits in [4, 8] {
                let format = (DType::BF16, Packing::Affine(bits), 64);
                let codes = n * k * bits as usize / 32;
                let mut layer = 0;
                let secs = time(d, 32, || {
                    layer = (layer + 1) % layers;
                    let factors = (&weights, layer * n * k / 64);
                    let codes = (&weights, layer * codes);
                    arrays::unpack(d, format, &mut out, codes, factors, Some(factors), n * k)
                        .unwrap();
                });
                println!(
                    r#"{{"op":"Restore{bits}","shape":[{n},{k}],"us":{:.2}}}"#,
                    secs * 1e6
                );
            }
            for m in [1, 8, 16, 32, 64, 128, 256, 512, 1024, 2048] {
                let x = random(d, DType::BF16, m * k);
                let mut out = Buffer::new(d, m * n * 2).unwrap();
                let mut layer = 0;
                let secs = time(d, if m > 128 { 16 } else { 64 }, || {
                    layer = (layer + 1) % layers;
                    let y = (&weights, layer * n * k);
                    let out = (&mut out, 0);
                    kernels::gemm(d, DType::BF16, out, [(&x, 0), y], true, (m, n, k), false)
                        .unwrap();
                });
                println!(
                    r#"{{"op":"Linear","shape":[{m},{n},{k}],"us":{:.2}}}"#,
                    secs * 1e6
                );
            }
        }
    }

    /// Products with packed weights in bfloat16: layers of a language model for one token, a few
    /// rows and prompts, and rows that each pick one of 128 experts.
    /// Each launch reads other weights, as the layers of a model do.
    fn products(d: &'static Device) {
        for (bits, [n, k], layers) in [
            (4, [1024, 1024], 64),
            (4, [3072, 1024], 64),
            (4, [1024, 3072], 64),
            (4, [4096, 4096], 32),
            (4, [12288, 4096], 16),
            (4, [4096, 12288], 16),
            (8, [1024, 1024], 64),
            (8, [3072, 1024], 64),
            (8, [4096, 4096], 16),
        ] {
            let format = Format {
                packing: Packing::Affine(bits),
                group: 64,
            };
            let [codes, factors] = [n * k * bits as usize / 32, n * k / 64];
            let weights = random(d, DType::F32, layers * codes);
            let scales = random(d, DType::BF16, layers * factors);
            // Eight rows first: they move the weights to the GPU.
            for m in [8, 1, 5, 8, 16, 32, 64, 128, 256, 512, 1024, 2048] {
                let x = random(d, DType::BF16, m * k);
                let mut out = Buffer::new(d, m * n * 2).unwrap();
                let mut layer = 0;
                let secs = time(d, if m > 128 { 32 } else { 128 }, || {
                    layer = (layer + 1) % layers;
                    let factors = (&scales, layer * factors);
                    let product = kernels::Packed {
                        x: (&x, 0),
                        codes: (&weights, layer * codes),
                        scales: factors,
                        biases: Some(factors),
                        format,
                        gather: None,
                    };
                    let dims = [m, n, k];
                    kernels::packed(d, &mut out, &product, DType::BF16, dims, false).unwrap();
                });
                println!(
                    r#"{{"op":"Affine{bits}","dtype":"bfloat16","shape":[{m},{n},{k}],"us":{:.2}}}"#,
                    secs * 1e6
                );
            }
        }
        let (experts, format) = (
            128,
            Format {
                packing: Packing::Affine(4),
                group: 64,
            },
        );
        for [n, k] in [[768, 2048], [2048, 768]] {
            let weights = filled(d, experts * n * k / 2);
            let scales = filled(d, experts * n * k / 32);
            for m in [8, 40, 1024, 4096] {
                let x = filled(d, m * k * 2);
                let mut out = Buffer::new(d, m * n * 2).unwrap();
                let [mut lhs, mut rhs] = [0, 1].map(|_| Buffer::new(d, m * 4).unwrap());
                let fill = |b: &mut Buffer, of: &dyn Fn(usize) -> usize| {
                    for (i, x) in b.zeroed_mut().unwrap().chunks_exact_mut(4).enumerate() {
                        x.copy_from_slice(&(of(i) as u32).to_le_bytes());
                    }
                };
                fill(&mut lhs, &|i| i * 37 % m);
                fill(&mut rhs, &|i| i * experts / m);
                let secs = time(d, 32, || {
                    let product = kernels::Packed {
                        x: (&x, 0),
                        codes: (&weights, 0),
                        scales: (&scales, 0),
                        biases: Some((&scales, 0)),
                        format,
                        gather: Some(kernels::Gather {
                            repeat: 1,
                            lhs: (&lhs, 0),
                            rhs: (&rhs, 0),
                            inputs: m,
                            matrices: experts,
                        }),
                    };
                    let dims = [m, n, k];
                    kernels::packed(d, &mut out, &product, DType::BF16, dims, false).unwrap();
                });
                println!(
                    r#"{{"op":"GatherAffine4","dtype":"bfloat16","shape":[{m},{n},{k}],"us":{:.2}}}"#,
                    secs * 1e6
                );
            }
        }
    }

    pub(crate) fn run(args: &[&str]) {
        let only = args.first().copied();
        let tf32 = args.get(1) == Some(&"tf32");
        let dtypes: Vec<DType> = match args.get(1).copied() {
            Some("f32" | "tf32") => vec![DType::F32],
            Some("f16") => vec![DType::F16],
            Some("bf16") => vec![DType::BF16],
            _ => vec![DType::F16, DType::BF16, DType::F32],
        };
        let sweep_size: Vec<usize> = args
            .get(2)
            .and_then(|s| s.parse().ok())
            .into_iter()
            .collect();
        let sizes: &[usize] = if only == Some("sweep") {
            if sweep_size.is_empty() {
                &[4096]
            } else {
                &sweep_size
            }
        } else {
            &[256, 512, 1024, 2048, 4096, 8192]
        };
        let d = Device::shared().expect("a CUDA device");
        let info = d.info();
        println!(
            "{{\"device\":\"{}\",\"arch\":\"{}\",\"driver\":{},\"tool\":\"nuvec\"}}",
            info.name,
            info.arch(),
            info.driver_version
        );
        match only {
            Some("attention") => return attention(d),
            Some("products") => return products(d),
            Some("linear") => return linear(d),
            _ => {}
        }
        let n = 1 << 26;
        for dtype in [DType::F32, DType::F16, DType::BF16] {
            if only.is_some() {
                break;
            }
            let (a, b) = (filled(d, n * dtype.size()), filled(d, n * dtype.size()));
            let mut out = Buffer::new(d, n * dtype.size()).unwrap();
            for step in [Step::Binary(Binary::Add), Step::Unary(Unary::Exp)] {
                let arity = if matches!(step, Step::Binary(_)) {
                    2
                } else {
                    1
                };
                let inputs = [&a, &b].map(|buffer| {
                    let strides = &[1][..];
                    let view = View {
                        buffer,
                        offset: 0,
                        strides,
                    };
                    (dtype.into(), view)
                });
                let s = time(d, 20, || {
                    let steps = || vec![(step, (0..arity).map(Arg::Input).collect())];
                    let target = (&mut out, dtype.into(), None);
                    arrays::map(d, step, steps, &[n], target, &inputs[..arity]).unwrap()
                });
                let op = if arity == 2 { "Add" } else { "Exp" };
                let bytes = (arity + 1) * n * dtype.size();
                println!(
                    "{{\"op\":\"{op}\",\"dtype\":\"{}\",\"n\":{n},\"ms\":{:.4},\"gbps\":{:.1}}}",
                    name(dtype),
                    s * 1e3,
                    bytes as f64 / s / 1e9
                );
            }
            let (rows, len) = (8192, 8192);
            let mut sums = Buffer::new(d, rows * dtype.size()).unwrap();
            let s = time(d, 20, || {
                arrays::reduce(
                    d,
                    Combine::Sum,
                    dtype.into(),
                    &mut sums,
                    (&a, 0),
                    [rows, len],
                )
                .unwrap()
            });
            println!(
                "{{\"op\":\"RowSum\",\"dtype\":\"{}\",\"shape\":[{rows},{len}],\"ms\":{:.4},\"gbps\":{:.1}}}",
                name(dtype),
                s * 1e3,
                (rows * len * dtype.size()) as f64 / s / 1e9
            );
        }
        for &dtype in &dtypes {
            for &size in sizes {
                let (a, b) = (random(d, dtype, size * size), random(d, dtype, size * size));
                let mut out = Buffer::new(d, size * size * dtype.size()).unwrap();
                let first = Instant::now();
                kernels::gemm(
                    d,
                    dtype,
                    (&mut out, 0),
                    [(&a, 0), (&b, 0)],
                    false,
                    (size, size, size),
                    tf32,
                )
                .unwrap();
                d.synchronize().unwrap();
                let first_call = first.elapsed().as_secs_f64();
                let iters = if size >= 8192 { 5 } else { 20 };
                let s = time(d, iters, || {
                    kernels::gemm(
                        d,
                        dtype,
                        (&mut out, 0),
                        [(&a, 0), (&b, 0)],
                        false,
                        (size, size, size),
                        tf32,
                    )
                    .unwrap()
                });
                println!(
                    "{{\"op\":\"Gemm\",\"tf32\":{tf32},\"dtype\":\"{}\",\"size\":{size},\"ms\":{:.4},\"tflops\":{:.2},\"first_call_s\":{:.6}}}",
                    name(dtype),
                    s * 1e3,
                    2.0 * (size as f64).powi(3) / s / 1e12,
                    first_call
                );
            }
        }
    }
}
