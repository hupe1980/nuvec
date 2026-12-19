//! Tall f64 regression. Run scripts/forecasting/bench_lstsq.py for isolated peak resident sizes.
use std::time::Instant;

use nuvec_core::{Array, Result, linalg};

const M: usize = 34_888;
const N: usize = 285;

fn design(case: &str) -> (Array, Array) {
    // UTC quarter hours from 2025-01-01 up to 2025-12-30 10:00, exclusive.
    let mut x = vec![0.0; M * N];
    let mut y = Vec::with_capacity(M);
    for (i, row) in x.chunks_mut(N).enumerate() {
        let day = i / 96;
        let h = i / 4 % 24;
        let month =
            [31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334].partition_point(|&d| d <= day);
        let u = i as f64;
        let t = if case == "constant" {
            0.4
        } else {
            (8.0 * (0.117 * u).sin() + (0.031 * u).cos()) / 10.0
        };
        row[7 * h + (day + 2) % 7] = 1.0;
        let j = 168 + 3 * h;
        row[j..j + 3].copy_from_slice(&[t, t * t, t * t * t]);
        if month > 0 {
            let k = 240 + 4 * (month - 1);
            row[k..k + 4].copy_from_slice(&[1.0, t, t * t, t * t * t]);
        }
        row[284] = if case == "duplicate" {
            row[0]
        } else {
            u / M as f64
        };
        y.push(20.0 + (0.07 * u).sin());
    }
    (Array::from_slice(&x, [M, N]), Array::from_slice(&y, [M, 1]))
}

fn run(case: &str) -> Result<()> {
    // Independent SVD reference values. Changing the trend into a duplicate
    // removes one degree of freedom. Constant weather leaves 168 + 11 + 1.
    let (rank, rss) = match case {
        "duplicate" => (284, 17_431.266_023_92),
        "constant" => (180, 17_436.375_302_43),
        "qr" | "lstsq" => (285, 17_431.056_016_2),
        _ => panic!("expected qr, lstsq, duplicate or constant"),
    };
    let (a, b) = design(case);
    nuvec_core::eval(&[a.clone(), b.clone()])?;
    let mut times = Vec::new();
    for i in 0..=5 {
        let start = Instant::now();
        let beta = if case == "qr" {
            let [q, r] = linalg::qr(&a);
            linalg::solve_triangular(&r, &q.t().matmul(&b), true)
        } else {
            let fit = linalg::lstsq(&a, &b, Default::default())?;
            assert_eq!(fit.rank, rank);
            if i == 0 {
                let s = fit.singular_values.to_vec::<f64>()?;
                assert_eq!(s.len(), N);
                assert!(s.windows(2).all(|pair| pair[0] >= pair[1]));
                let cutoff = M as f64 * f64::EPSILON * s[0];
                assert_eq!(s.iter().filter(|&&v| v > cutoff).count(), rank);
            }
            assert!((fit.residuals.item::<f64>()? - rss).abs() < 1e-6);
            fit.coefficients
        };
        let values = beta.to_vec::<f64>()?;
        let ms = start.elapsed().as_secs_f64() * 1000.0;
        if i == 0 {
            // Validate actual coefficients outside the timed section.
            let error = a.matmul(&Array::from_slice(&values, [N, 1])).subtract(&b);
            let actual = error.multiply(&error).sum(..).item::<f64>()?;
            assert!((actual - rss).abs() < 1e-6, "{case} residual {actual}");
        } else {
            times.push(ms);
        }
    }
    times.sort_by(f64::total_cmp);
    println!(
        "{case} median_ms={:.3} min_ms={:.3} max_ms={:.3}",
        times[2], times[0], times[4]
    );
    Ok(())
}

fn main() -> Result<()> {
    if std::env::args().any(|a| a == "--bench") {
        if let Ok(case) = std::env::var("NUVEC_LSTSQ_CASE") {
            run(&case)?;
        } else {
            for case in ["qr", "lstsq", "duplicate", "constant"] {
                run(case)?;
            }
        }
    }
    Ok(())
}
