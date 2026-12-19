//! CUDA bandwidth, reduction, GEMM and attention measurements as JSON lines.
//! `scripts/bench_cuda.py` measures MLX on the same shapes.

fn valid_args(args: &[&str]) -> bool {
    match args {
        [] | ["attention"] | ["gemm" | "sweep"] | ["gemm" | "sweep", "f32" | "f16" | "bf16"] => {
            true
        }
        ["sweep", "f32" | "f16" | "bf16", side] => side.parse::<usize>().is_ok_and(|n| {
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
        eprintln!("usage: cuda_bench [attention | gemm [DTYPE] | sweep [DTYPE [SIZE]]]");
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
        &["gemm", "f32"],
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

    use nuvec_gpu::cuda::kernels::{self, View};
    use nuvec_gpu::cuda::ptx::{DType, Op};
    use nuvec_gpu::cuda::{Buffer, Device, tile};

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
            kernels::attention(d, &mut out, inputs.each_ref(), (1, 20, 1500, 1500), 0.125).unwrap();
        });
        println!(
            r#"{{"op":"Attention","route":"nuvec","dtype":"float32","shape":[1,20,1500,64],"output":"BLHD","ms":{:.6}}}"#,
            secs * 1e3
        );
    }

    pub(crate) fn run(args: &[&str]) {
        let only = args.first().copied();
        if only == Some("attention")
            && (std::env::var_os("NUVEC_CUDA_TF32").is_some_and(|v| v != "0")
                || std::env::var_os("NVIDIA_TF32_OVERRIDE").is_some())
        {
            eprintln!("use attention alone with TF32 disabled and NVIDIA_TF32_OVERRIDE unset");
            std::process::exit(2);
        }
        let dtypes: Vec<DType> = match args.get(1).copied() {
            Some("f32") => vec![DType::F32],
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
            &[1024, 2048, 4096, 8192]
        };
        let tf32 = match tile::F32Mode::current() {
            tile::F32Mode::F32 => "0",
            tile::F32Mode::Tf32 => "1",
            tile::F32Mode::Split => "3",
        };
        let d = Device::shared().expect("a CUDA device");
        let info = d.info();
        println!(
            "{{\"device\":\"{}\",\"arch\":\"{}\",\"driver\":{},\"tool\":\"nuvec\",\"tf32\":\"{tf32}\"}}",
            info.name,
            info.arch(),
            info.driver_version
        );
        if only == Some("attention") {
            return attention(d);
        }
        let n = 1 << 26;
        for dtype in [DType::F32, DType::F16, DType::BF16] {
            if only.is_some() {
                break;
            }
            let (a, b) = (filled(d, n * dtype.size()), filled(d, n * dtype.size()));
            let mut out = Buffer::new(d, n * dtype.size()).unwrap();
            for op in [Op::Add, Op::Exp] {
                let views = [
                    View {
                        buffer: &a,
                        offset: 0,
                        strides: &[],
                    },
                    View {
                        buffer: &b,
                        offset: 0,
                        strides: &[],
                    },
                ];
                let s = time(d, 20, || {
                    kernels::elementwise(d, op, dtype, &mut out, &views[..op.arity()], n).unwrap()
                });
                let bytes = (op.arity() + 1) * n * dtype.size();
                println!(
                    "{{\"op\":\"{op:?}\",\"dtype\":\"{}\",\"n\":{n},\"ms\":{:.4},\"gbps\":{:.1}}}",
                    name(dtype),
                    s * 1e3,
                    bytes as f64 / s / 1e9
                );
            }
            let (rows, len) = (8192, 8192);
            let mut sums = Buffer::new(d, rows * dtype.size()).unwrap();
            let s = time(d, 20, || {
                kernels::row_sum(d, dtype, &mut sums, &a, len, rows).unwrap()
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
                let (a, b) = (
                    filled(d, size * size * dtype.size()),
                    filled(d, size * size * dtype.size()),
                );
                let mut out = Buffer::new(d, size * size * dtype.size()).unwrap();
                let first = Instant::now();
                tile::gemm(d, dtype, &mut out, &a, &b, (size, size, size)).unwrap();
                d.synchronize().unwrap();
                let first_call = first.elapsed().as_secs_f64();
                let iters = if size >= 8192 { 5 } else { 20 };
                let s = time(d, iters, || {
                    tile::gemm(d, dtype, &mut out, &a, &b, (size, size, size)).unwrap()
                });
                println!(
                    "{{\"op\":\"Gemm\",\"tf32\":\"{tf32}\",\"dtype\":\"{}\",\"size\":{size},\"ms\":{:.4},\"tflops\":{:.2},\"first_call_s\":{:.6}}}",
                    name(dtype),
                    s * 1e3,
                    2.0 * (size as f64).powi(3) / s / 1e12,
                    first_call
                );
            }
        }
    }
}
