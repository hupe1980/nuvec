//! Compare a direct packed row with the same kernel timed inside a Rayon scope.
use std::time::Instant;

fn main() {
    if !std::env::args().any(|arg| arg == "--bench") {
        return;
    }
    let workers = rayon::current_num_threads();
    let input = vec![1.; 4096];
    let words = vec![0x76543210; 1024 * 512];
    let scales = vec![0.5; 1024 * 64];
    let biases = vec![-1.; 1024 * 64];
    let mut dst = vec![0.; 1024];
    let mut samples = Vec::with_capacity(320);

    for pair in 0..340 {
        let (mut direct, mut scoped, mut worker) = (0, 0, 0);
        for inside in [pair % 2 == 1, pair % 2 == 0] {
            dst.fill(f32::NAN);
            let mut run =
                || nuvec_cpu::affine_row(&input, &words, &scales, &biases, &mut dst).unwrap();
            let start = Instant::now();
            if inside {
                worker = rayon::scope(|_| {
                    assert!(rayon::current_thread_index().is_some());
                    let inner = Instant::now();
                    run();
                    inner.elapsed().as_nanos()
                });
                scoped = start.elapsed().as_nanos();
            } else {
                run();
                direct = start.elapsed().as_nanos();
            }
            // Each word decodes to -1, -0.5, ..., 2.5. Its sum is 6.
            assert!(dst.iter().all(|&y| y == 3072.));
        }
        assert!(direct > 0 && worker > 0 && worker <= scoped);
        if pair >= 20 {
            samples.push((direct, scoped, worker));
        }
    }

    println!("pair\tworkers\tdirect_ns\tscoped_ns\tworker_ns");
    for (i, (direct, scoped, worker)) in samples.iter().enumerate() {
        println!("{i}\t{workers}\t{direct}\t{scoped}\t{worker}");
    }
}
