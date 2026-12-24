//! GEMM shape matrix on the GPU, compared against MLX by `scripts/benchmarks/bench_gemm.py`
//! (`just bench-gemm`). Prints `name<TAB>dtype<TAB>us_per_product` per case; the shape list
//! and method are the same in both programs: sustained throughput (products submitted
//! back to back with `async_eval` after a warm-up), which keeps the GPU at full clocks.

use std::time::Instant;

use nuvec_core::{
    Array, DType, Device, Result, Stream, async_eval, random, set_default_stream, set_tf32,
};

/// (name, batch, M, K, N, B transposed)
const SHAPES: &[(&str, usize, usize, usize, usize, bool)] = &[
    ("sq256", 1, 256, 256, 256, false),
    ("sq512", 1, 512, 512, 512, false),
    ("sq1024", 1, 1024, 1024, 1024, false),
    ("sq2048", 1, 2048, 2048, 2048, false),
    ("sq4096", 1, 4096, 4096, 4096, false),
    ("nt2048", 1, 2048, 2048, 2048, true),
    ("qk14", 4, 14, 16, 14, true),
    ("skinny9", 1, 9, 1024, 4096, true),
    ("skinny14", 1, 14, 4096, 4096, true),
    ("skinny15", 1, 15, 1024, 4096, true),
    ("skinny16", 1, 16, 4096, 4096, true),
    ("tallk", 1, 256, 8192, 256, false),
    ("wide", 1, 4096, 512, 4096, false),
    ("batch8", 8, 512, 512, 512, false),
    // Prefill projections (Qwen3-8B, 2,048 and 8,192 tokens): the NAX report's shapes.
    ("pf2048-qkv", 1, 2048, 4096, 4096, true),
    ("pf2048-up", 1, 2048, 12288, 4096, true),
    ("pf2048-down", 1, 2048, 4096, 12288, true),
    ("pf8192-qkv", 1, 8192, 4096, 4096, true),
    ("mnist", 1, 256, 784, 32, true),
    ("vec4096", 1, 1, 4096, 4096, true),
    ("vecup", 1, 1, 4096, 11008, true),
    ("vecdown", 1, 1, 11008, 4096, true),
    ("matvec", 1, 4096, 4096, 1, false),
];

fn main() -> Result<()> {
    // `cargo test --all-targets` runs bench binaries too: measure only under `cargo bench`.
    if !std::env::args().any(|a| a == "--bench") {
        return Ok(());
    }
    // MLX rounds float32 factors on Neural Accelerators by default.
    set_tf32(true);
    let raw = std::env::args().any(|a| a == "--raw");
    let selected: Vec<_> = std::env::args()
        .skip(1)
        .filter(|s| s != "--bench" && s != "--raw")
        .collect();
    for name in &selected {
        if !SHAPES.iter().any(|s| s.0 == name) {
            return Err(nuvec_core::Error::InvalidArgument(format!(
                "unknown GEMM shape {name:?}"
            )));
        }
    }
    set_default_stream(Stream::default_for(Device::gpu(0)));
    for (dtype, label) in [
        (DType::F32, "float32"),
        (DType::F16, "float16"),
        (DType::BF16, "bfloat16"),
    ] {
        if raw && dtype == DType::F32 {
            continue;
        }
        for &(name, batch, m, k, n, bt) in SHAPES {
            if !selected.is_empty() && !selected.iter().any(|s| s == name) {
                continue;
            }
            let a_shape: Vec<usize> = if batch > 1 {
                vec![batch, m, k]
            } else {
                vec![m, k]
            };
            let (rows, cols) = if bt { (n, k) } else { (k, n) };
            let b_shape = if batch > 1 {
                vec![batch, rows, cols]
            } else {
                vec![rows, cols]
            };
            random::seed(1707);
            let a = random::uniform(-1.0, 1.0, &a_shape[..], DType::F32, None).astype(dtype);
            let b = random::uniform(-1.0, 1.0, &b_shape[..], DType::F32, None).astype(dtype);
            nuvec_core::eval(&[a.clone(), b.clone()])?;
            let b = if bt { b.swapaxes(-1, -2) } else { b };
            let flops = 2 * batch * m * n * k;
            // About 0.1 s of work per measurement (at least 20 products).
            let reps = (2_000_000_000_000 / 10 / flops.max(1)).clamp(20, 2000);
            let burst = |count: usize| -> Result<f64> {
                let t = Instant::now();
                let mut last: Option<Array> = None;
                for _ in 0..count {
                    let y = a.matmul(&b);
                    async_eval(std::slice::from_ref(&y))?;
                    last = Some(y);
                }
                if let Some(y) = last {
                    y.eval()?;
                }
                Ok(t.elapsed().as_secs_f64() / count as f64)
            };
            #[cfg(target_os = "macos")]
            if nuvec_gpu::profile::enabled() {
                nuvec_gpu::profile::reset();
            }
            let warmup = burst(reps)? * 1e6;
            let times = [burst(reps)? * 1e6, burst(reps)? * 1e6, burst(reps)? * 1e6];
            if raw {
                println!(
                    "{name}\t{label}\t{warmup}\t{}\t{}\t{}",
                    times[0], times[1], times[2]
                );
            } else {
                let best = times.into_iter().fold(f64::INFINITY, f64::min);
                println!("{name}\t{label}\t{best:.2}");
            }
            #[cfg(target_os = "macos")]
            if nuvec_gpu::profile::enabled() {
                for (kernel, count, seconds) in nuvec_gpu::profile::report() {
                    eprintln!("{name}\t{label}\t{kernel}\t{count}\t{seconds}");
                }
            }
        }
    }
    Ok(())
}
