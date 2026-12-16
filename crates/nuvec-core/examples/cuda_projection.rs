//! Measure a lazy f32 projection. Run via scripts/cuda_projection.py.

// Sum each weight row first, then take one f64 dot product per request row.
fn reference(x: &[f32], w: &[f32], bias: &[f32]) -> Vec<f64> {
    let weights: Vec<f64> = w
        .chunks_exact(bias.len())
        .map(|row| row.iter().copied().map(f64::from).sum())
        .collect();
    let offset: f64 = bias.iter().copied().map(f64::from).sum();
    x.chunks_exact(weights.len())
        .map(|row| {
            row.iter()
                .zip(&weights)
                .fold(offset, |sum, (&a, &b)| sum + f64::from(a) * b)
        })
        .collect()
}

fn matches_reference(actual: &[f32], expected: &[f64]) -> bool {
    actual.len() == expected.len()
        && actual
            .iter()
            .zip(expected)
            .all(|(&a, &b)| (f64::from(a) - b).abs() <= 0.001)
}

fn main() -> nuvec_core::Result<()> {
    use nuvec_core::{Array, Device, with_stream};
    use std::time::Instant;

    let args: Vec<_> = std::env::args().skip(1).collect();
    let phases = args.len() == 4 && args[3] == "--phases" && args[2] != "resident";
    if (args.len() != 3 && !phases)
        || !matches!(args[0].as_str(), "small" | "large")
        || !matches!(args[1].as_str(), "cpu" | "cuda")
        || !matches!(args[2].as_str(), "resident" | "streaming" | "inclusive")
    {
        eprintln!(
            "usage: cuda_projection small|large cpu|cuda resident|streaming|inclusive [--phases]"
        );
        std::process::exit(2);
    }
    let (m, k, n) = if args[0] == "large" {
        (4096, 1024, 256)
    } else {
        (257, 129, 65)
    };
    let cpu = args[1] == "cpu";
    let mode = args[2].as_str();
    let data = |len: usize, salt: usize| {
        (0..len)
            .map(|i| (((i * 37 + salt) % 257) as f32 - 128.) / 128.)
            .collect::<Vec<_>>()
    };
    let (mut x, w, bias) = (data(m * k, 1), data(k * n, 7), data(n, 13));
    let device = if cpu { Device::cpu() } else { Device::cuda(0)? };
    with_stream(device, || {
        let weights = || (Array::from_slice(&w, [k, n]), Array::from_slice(&bias, [n]));
        let fixed = (mode != "inclusive").then(weights);
        let resident = (mode == "resident").then(|| Array::from_slice(&x, [m, k]));
        let expected = resident.is_none().then(|| {
            let positive = reference(&x, &w, &bias);
            let offset = bias.iter().copied().map(f64::from).sum::<f64>();
            let negative = positive.iter().map(|v| 2. * offset - v).collect();
            [positive, negative]
        });
        let mut times = Vec::with_capacity(36);
        let mut breakdown = phases.then(|| Vec::with_capacity(36));
        for i in 0..36 {
            let start = Instant::now();
            let input;
            let a = match &resident {
                Some(a) => a,
                None => {
                    input = Array::from_slice(&x, [m, k]);
                    &input
                }
            };
            let pair;
            let (b, c) = match &fixed {
                Some(pair) => pair,
                None => {
                    pair = weights();
                    &pair
                }
            };
            let placed = phases.then(Instant::now);
            let y = (a.matmul(b) + c).sum(1);
            if let Some(expected) = &expected {
                let result = if let (Some(placed), Some(rows)) = (placed, &mut breakdown) {
                    // CUDA eval waits for completion. Separate that wait from host access.
                    y.eval()?;
                    let evaluated = Instant::now();
                    let values = y.to_vec::<f32>()?;
                    let end = Instant::now();
                    times.push((end - start).as_secs_f64() * 1000.);
                    rows.push(
                        [placed - start, evaluated - placed, end - evaluated]
                            .map(|d| d.as_secs_f64() * 1000.),
                    );
                    values
                } else {
                    let values = y.to_vec::<f32>()?;
                    times.push(start.elapsed().as_secs_f64() * 1000.);
                    values
                };
                if !matches_reference(&result, &expected[i % 2]) {
                    return Err(nuvec_core::Error::InvalidArgument(format!(
                        "projection failed f64 check on request {i}"
                    )));
                }
                for v in &mut x {
                    *v = -*v;
                }
            } else {
                y.eval()?;
                times.push(start.elapsed().as_secs_f64() * 1000.);
            }
        }
        let peak = String::from("null");
        #[cfg(all(target_os = "linux", feature = "cuda"))]
        let peak = if cpu {
            peak
        } else {
            nuvec_gpu::cuda::Device::shared()
                .expect("selected CUDA")
                .memory()
                .peak
                .to_string()
        };
        let extra = breakdown
            .map(|rows| format!(r#","phases_ms":{rows:?}"#))
            .unwrap_or_default();
        println!(r#"{{"ms":{times:?},"peak_bytes":{peak}{extra}}}"#);
        Ok(())
    })
}

#[test]
fn rejects_stale_rows() {
    let expected = reference(&[1., 2., 3., 4.], &[1., 2., 3., 4.], &[1., -2.]);
    assert!(matches_reference(&[16., 36.], &expected));
    assert!(!matches_reference(&[-18., -38.], &expected));
    assert!(!matches_reference(&[16.], &expected));
    assert!(!matches_reference(&[16., f32::NAN], &expected));
}
