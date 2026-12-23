//! Compiled element-wise functions on the GPU, compared against MLX by
//! `scripts/benchmarks/compile.py` (`just bench-compile`). Prints
//! `name<TAB>size<TAB>dtype<TAB>us_uncompiled<TAB>us_compiled` per case: time per call in
//! sustained `async_eval` bursts after a warm-up. With `--replay`, report CPU chain
//! depth, first call, warm graph construction and completed evaluation in nanoseconds.

use std::time::Instant;

use nuvec_compile::compile_flat;
use nuvec_core::{Array, DType, Device, Result, Stream, async_eval, random, set_default_stream};

const SIZES: &[usize] = &[1 << 12, 1 << 20, 1 << 24];

/// GELU, tanh approximation: `0.5 x (1 + tanh(√(2/π) (x + 0.044715 x³)))`.
fn gelu(xs: &[Array]) -> Result<Vec<Array>> {
    let x = &xs[0];
    let cube = x.multiply(x).multiply(x);
    let inner = x.add(cube.multiply(0.044715)).multiply(0.797_884_6);
    Ok(vec![x.multiply(0.5).multiply(inner.tanh().add(1.0))])
}

/// SwiGLU gating: `silu(g) · u`.
fn swiglu(xs: &[Array]) -> Result<Vec<Array>> {
    let (g, u) = (&xs[0], &xs[1]);
    Ok(vec![g.multiply(g.sigmoid()).multiply(u)])
}

/// One Adam step over `(p, m, v, g)`: the new parameters and moments.
fn adam(xs: &[Array]) -> Result<Vec<Array>> {
    let (p, m, v, g) = (&xs[0], &xs[1], &xs[2], &xs[3]);
    let m = m.multiply(0.9).add(g.multiply(0.1));
    let v = v.multiply(0.999).add(g.multiply(g).multiply(0.001));
    let step = m.divide(v.sqrt().add(1e-8));
    Ok(vec![p.subtract(step.multiply(1e-3)), m, v])
}

/// Gemma's GeGLU: `gelu_approx(g) · u`, the cube as one power (MLX's `x**3`).
fn geglu(xs: &[Array]) -> Result<Vec<Array>> {
    let (g, u) = (&xs[0], &xs[1]);
    let inner = g.add(g.power(3.0).multiply(0.044715)).multiply(0.797_884_6);
    Ok(vec![
        g.multiply(0.5).multiply(inner.tanh().add(1.0)).multiply(u),
    ])
}

/// gpt-oss's clamped SwiGLU: `(clip(u, −7, 7) + 1) · g · sigmoid(1.702 g)`, `g = min(g, 7)`.
fn swiglu_oai(xs: &[Array]) -> Result<Vec<Array>> {
    let g = xs[0].minimum(7.0);
    let u = xs[1].maximum(-7.0).minimum(7.0);
    Ok(vec![
        u.add(1.0).multiply(g.multiply(g.multiply(1.702).sigmoid())),
    ])
}

type Case = (&'static str, usize, fn(&[Array]) -> Result<Vec<Array>>);
const CASES: &[Case] = &[
    ("gelu", 1, gelu),
    ("swiglu", 2, swiglu),
    ("geglu", 2, geglu),
    ("swiglu-oai", 2, swiglu_oai),
    ("adam", 4, adam),
];

/// Separate graph construction from completion. Keep the CPU chain unfused.
fn replay() -> Result<()> {
    set_default_stream(Stream::default_for(Device::cpu()));
    let xs = [Array::from_slice(&[0.01_f32; 32], [32])];
    for depth in [1, 32, 128] {
        let run = compile_flat(move |xs: &[Array]| {
            let mut y = xs[0].clone();
            for _ in 0..depth {
                y = y.tanh();
            }
            Ok(vec![y])
        });
        let start = Instant::now();
        let cold = run(&xs)?;
        let first = start.elapsed().as_nanos();
        let expected = cold[0].to_vec::<f32>()?;
        let measure = |complete: bool| -> Result<u128> {
            let reps = if complete { 100 } else { 2000 };
            let mut times = Vec::new();
            for _ in 0..9 {
                let t = Instant::now();
                for _ in 0..reps {
                    let y = run(&xs)?;
                    if complete {
                        nuvec_core::eval(&y)?;
                    }
                    std::hint::black_box(y);
                }
                times.push(t.elapsed().as_nanos() / reps);
            }
            times.sort_unstable();
            Ok(times[4])
        };
        let host = measure(false)?;
        let completed = measure(true)?;
        assert_eq!(expected, run(&xs)?[0].to_vec::<f32>()?);
        println!("replay\t{depth}\t{first}\t{host}\t{completed}");
    }
    Ok(())
}

/// One fixed shape per process. The driver alternates completed samples with MLX.
/// Wait for stdin outside the timer so process and pipe costs stay out of latency.
fn matched_adam(n: usize, dtype: DType, compiled: bool) -> Result<()> {
    assert!(SIZES.contains(&n));
    let input = |i: usize, j: usize| (1 + i * j % 127) as f64 / 128.;
    let array = |j, reverse| {
        let data = (0..n)
            .map(|i| input(if reverse { n - 1 - i } else { i }, j) as f32)
            .collect::<Vec<_>>();
        Array::from_slice(&data, [n]).astype(dtype)
    };
    let xs = (1..=4).map(|j| array(j, false)).collect::<Vec<_>>();
    nuvec_core::eval(&xs)?;
    let cached = compile_flat(adam);
    let run = |args: &[Array]| if compiled { cached(args) } else { adam(args) };
    let start = Instant::now();
    let first = run(&xs)?;
    nuvec_core::eval(&first)?;
    let cold = start.elapsed();
    let mut next = first.clone();
    next.push(array(4, true));
    let second = run(&next)?;
    // Both input sequences repeat every 127 elements. Check all lanes in
    // reverse output order, keeping the previous state alive across calls.
    let tol = if dtype == DType::F32 { 1e-5 } else { 5e-3 };
    let mut expected = (0..127)
        .map(|i| [input(i, 1), input(i, 2), input(i, 3)])
        .collect::<Vec<_>>();
    for (step, outputs) in [&first, &second].into_iter().enumerate() {
        for (i, [p, m, v]) in expected.iter_mut().enumerate() {
            let g = input(if step == 0 { i } else { n - 1 - i }, 4);
            *m = 0.9 * *m + 0.1 * g;
            *v = 0.999 * *v + 0.001 * g * g;
            *p -= 1e-3 * *m / (v.sqrt() + 1e-8);
        }
        assert_eq!(outputs.len(), 3);
        for (j, out) in outputs.iter().enumerate().rev() {
            assert_eq!(out.dtype(), dtype);
            let actual = out.astype(DType::F32).to_vec::<f32>()?;
            assert_eq!(actual.len(), n);
            for (i, x) in actual.into_iter().enumerate() {
                let y = expected[i % 127][j];
                assert!(
                    (x as f64 - y).abs() <= tol * (1. + y.abs()),
                    "step {step} output {j} at {i}: {x} vs {y}"
                );
            }
        }
    }
    drop((next, first, second));
    if nuvec_gpu::profile::enabled() {
        let device = nuvec_gpu::Device::shared().expect("Metal required");
        let resident = device.memory().active;
        nuvec_gpu::profile::reset();
        device.reset_peak();
        let y = run(&xs)?;
        nuvec_core::eval(&y)?;
        let stats = device.memory();
        eprintln!(
            "resident={resident} live={} peak={} kernels={:?}",
            stats.active,
            stats.peak,
            nuvec_gpu::profile::report()
        );
        return Ok(());
    }
    println!("{}", cold.as_secs_f64() * 1e6);
    for line in std::io::stdin().lines() {
        let mode = line.expect("benchmark command");
        let reps = match mode.as_str() {
            "burst" => (100_000_000 / n).clamp(20, 4000),
            "completed" | "build" => 1,
            _ => panic!("unknown sample mode"),
        };
        let start = Instant::now();
        for _ in 1..reps {
            async_eval(&run(&xs)?)?;
        }
        let y = run(&xs)?;
        let build = start.elapsed();
        nuvec_core::eval(&y)?;
        let elapsed = if mode == "build" {
            build
        } else {
            start.elapsed()
        };
        println!("{}", elapsed.as_secs_f64() * 1e6 / reps as f64);
    }
    Ok(())
}

fn main() -> Result<()> {
    // `cargo test --all-targets` runs bench binaries too: measure only under `cargo bench`.
    if !std::env::args().any(|a| a == "--bench") {
        return Ok(());
    }
    if std::env::args().any(|a| a == "--replay") {
        return replay();
    }
    set_default_stream(Stream::default_for(Device::gpu(0)));
    let mut args = std::env::args().skip_while(|a| a != "--adam").skip(1);
    if let Some(size) = args.next() {
        let dtype = match args.next().as_deref() {
            Some("float32") => DType::F32,
            Some("float16") => DType::F16,
            _ => panic!("expected float32 or float16"),
        };
        return matched_adam(
            size.parse().expect("element count"),
            dtype,
            match args.next().as_deref() {
                Some("compiled") => true,
                Some("eager") => false,
                _ => panic!("expected eager or compiled"),
            },
        );
    }
    for (dtype, label) in [(DType::F32, "float32"), (DType::F16, "float16")] {
        for &(name, arity, f) in CASES {
            let compiled = compile_flat(f);
            for &n in SIZES {
                let xs = (0..arity)
                    .map(|_| random::uniform(0.0, 1.0, [n], DType::F32, None).astype(dtype))
                    .collect::<Vec<_>>();
                nuvec_core::eval(&xs)?;
                let reps = (100_000_000 / n).clamp(20, 4000);
                let burst = |run: &dyn Fn() -> Result<Vec<Array>>| -> Result<f64> {
                    let t = Instant::now();
                    // The last call waits for completion and counts toward reps.
                    for _ in 1..reps {
                        async_eval(&run()?)?;
                    }
                    nuvec_core::eval(&run()?)?;
                    Ok(t.elapsed().as_secs_f64() / reps as f64)
                };
                let best = |run: &dyn Fn() -> Result<Vec<Array>>| -> Result<f64> {
                    burst(run)?; // warm-up: GPU clocks ramp up, kernels compile
                    let times = (0..3).map(|_| burst(run)).collect::<Result<Vec<_>>>()?;
                    Ok(times.into_iter().fold(f64::INFINITY, f64::min) * 1e6)
                };
                let plain = best(&|| f(&xs))?;
                let fused = best(&|| compiled(&xs))?;
                println!("{name}\t{n}\t{label}\t{plain:.2}\t{fused:.2}");
            }
        }
    }
    Ok(())
}
