//! Affine products by row count: `cargo bench -p nuvec-cpu --features accelerate --bench
//! packed_submission`. Prints the median time in microseconds for `[M, 4096]` rows by
//! `[1024, 4096]` weights in groups of 64, row-exact and by default.
use std::hint::black_box;
use std::time::Instant;

use nuvec_cpu::{Affine, Factors, affine_matmul};

fn main() {
    if !std::env::args().any(|arg| arg == "--bench") {
        return;
    }
    let (n, k) = (1024, 4096);
    let groups = n * k / 64;
    let scales = vec![half::f16::from_f32(0.01); groups];
    let biases = vec![half::f16::from_f32(-0.07); groups];
    println!("workers {}", rayon::current_num_threads());
    println!("bits\trows\texact_us\tdefault_us");
    for bits in [4, 8, 6] {
        let codes: Vec<u8> = (0..n * k / 8 * bits)
            .map(|i| ((i as u32).wrapping_mul(2_654_435_761) >> 21) as u8)
            .collect();
        let w = Affine {
            codes: &codes,
            scales: Factors::F16(&scales),
            biases: Factors::F16(&biases),
            group_size: 64,
            bits,
        };
        for m in [1, 2, 3, 4, 8, 16, 32, 128] {
            let x: Vec<f32> = (0..m * k).map(|i| (i as f32 * 0.618).sin()).collect();
            let mut out = vec![0.0; m * n];
            let mut median = |exact| {
                let mut times: Vec<f64> = (0..33)
                    .map(|_| {
                        let start = Instant::now();
                        affine_matmul((m, n, k), &x, w, exact, black_box(&mut out)).unwrap();
                        start.elapsed().as_secs_f64() * 1e6
                    })
                    .collect();
                times.sort_by(f64::total_cmp);
                times[times.len() / 2]
            };
            println!("{bits}\t{m}\t{:.0}\t{:.0}", median(true), median(false));
        }
    }
}
