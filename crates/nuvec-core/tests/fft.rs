//! Fourier transforms: accuracy against float64, the GPU against the CPU over lengths, axes,
//! strides and batches, gradients, `vmap` and the short-time transforms.

mod common;

use nuvec_core::fft::{self, Norm, Stft};
use nuvec_core::{Array, Complex64, DType, Device, Step, ops, with_stream};

fn cpu<R>(f: impl FnOnce() -> R) -> R {
    with_stream(Device::cpu(), f)
}

fn wave(n: usize) -> Vec<f32> {
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    (0..n)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 40) as f32 / (1u64 << 23) as f32 - 1.0
        })
        .collect()
}

fn real(shape: &[usize]) -> Array {
    Array::from_slice(&wave(shape.iter().product()), shape)
}

fn complex(shape: &[usize]) -> Array {
    let n: usize = shape.iter().product();
    let v = wave(2 * n);
    let v: Vec<Complex64> = v.chunks(2).map(|c| Complex64::new(c[0], c[1])).collect();
    Array::from_slice(&v, shape)
}

fn parts(a: &Array) -> Vec<f32> {
    match a.dtype() {
        DType::Complex64 => {
            let v = a.to_vec::<Complex64>().unwrap();
            v.iter().flat_map(|c| [c.re, c.im]).collect()
        }
        _ => a.to_vec::<f32>().unwrap(),
    }
}

/// The root mean square error of `a` relative to `b`.
fn error(a: &Array, b: &Array) -> f64 {
    assert_eq!((a.shape(), a.dtype()), (b.shape(), b.dtype()));
    let (a, b) = (parts(a), parts(b));
    let sum = |f: &dyn Fn(usize) -> f64| (0..a.len()).map(f).map(|v| v * v).sum::<f64>();
    let off = sum(&|i| f64::from(a[i]) - f64::from(b[i]));
    (off / sum(&|i| f64::from(b[i])).max(1e-30)).sqrt()
}

type Transform = fn(&Array, Option<i32>, i32, Norm) -> Array;

/// The four transforms of length `n` along `axis` of a shape with that length.
fn cases(shape: &[usize], axis: usize) -> Vec<(&'static str, Transform, Array)> {
    let n = shape[axis];
    let mut half = shape.to_vec();
    half[axis] = n / 2 + 1;
    vec![
        ("fft", fft::fft, complex(shape)),
        ("ifft", fft::ifft, complex(shape)),
        ("rfft", fft::rfft, real(shape)),
        ("irfft", fft::irfft, complex(&half)),
    ]
}

fn check(shape: &[usize], axis: usize) {
    let n = shape[axis];
    for (name, f, x) in cases(shape, axis) {
        let run = || {
            let y = f(&x, Some(n as i32), axis as i32, Norm::Backward);
            y.eval().unwrap();
            y
        };
        let (a, b) = (run(), cpu(run));
        let e = error(&a, &b);
        assert!(e < 3e-6, "{name} of {shape:?} along {axis}: {e:e}");
    }
}

#[test]
fn lengths_on_the_gpu_agree_with_the_cpu() {
    // One pass, several stages, odd lengths, primes (convolutions), two passes.
    let mut lengths: Vec<usize> = (1..=68).collect();
    lengths.extend([
        97, 100, 121, 127, 128, 143, 160, 169, 200, 243, 256, 343, 400, 480, 509, 512, 625, 1000,
        1009, 1024, 1155, 2000, 2039, 2047, 2048, 2187, 3000, 3125, 4095, 4096,
    ]);
    for n in lengths {
        check(&[3, n], 1);
    }
    for n in [
        4097, 4099, 5000, 6561, 8191, 8192, 8194, 10_007, 16_384, 20_000, 30_030, 65_536,
    ] {
        check(&[2, n], 1);
    }
}

#[test]
fn long_transforms() {
    for n in [1 << 20, 3 << 19, (1 << 20) + 7, 1 << 21, 1 << 22] {
        check(&[n], 0);
    }
}

#[test]
fn any_axis_and_batch() {
    // Batches that fill threadgroups, leave the last one partial, or need less than one.
    for shape in [
        [5usize, 12, 7],
        [1, 256, 33],
        [17, 16, 3],
        [2, 34, 300],
        [3, 8192, 5],
        // Real lanes of an odd length go two by two: also with one left, and across threads.
        [7, 45, 5],
        [3, 17, 301],
        [5, 1009, 3],
        [3, 2047, 3],
    ] {
        check(&shape, 1);
        check(&[shape[1], shape[0], shape[2]], 0);
    }
    check(&[2, 3, 64, 2, 5], 2);
    check(&[700, 64], 1);
    check(&[4097, 8], 1);
    check(&[70_000, 2], 1);
}

#[test]
fn views_need_no_copy() {
    let base = complex(&[6, 40, 9]);
    let views = [
        base.transpose([2, 0, 1]),
        base.transpose([1, 2, 0]),
        base.i(((..).step(2), (..).step(-1), (1..).step(3))),
        ops::broadcast_to(&base.i(..1), [4, 40, 9]),
    ];
    for v in &views {
        for axis in 0..v.ndim() as i32 {
            let run = || {
                let y = fft::fft(v, None, axis, Norm::Ortho);
                y.eval().unwrap();
                y
            };
            let (a, b) = (run(), cpu(run));
            assert!(error(&a, &b) < 2e-6, "{:?} along {axis}", v.shape());
        }
    }
}

#[test]
fn cut_and_padded_lengths() {
    let (x, z) = (real(&[3, 50]), complex(&[3, 50]));
    let zeros = ops::zeros([3, 31], DType::F32);
    let padded = ops::concatenate(&[x.clone(), zeros], 1);
    let same = |a: Array, b: Array| assert!(error(&a, &b) < 1e-6);
    same(
        fft::rfft(&x, Some(81), -1, Norm::Backward),
        fft::rfft(&padded, None, -1, Norm::Backward),
    );
    same(
        fft::rfft(&x, Some(80), -1, Norm::Backward),
        fft::rfft(&padded.i((.., ..80)), None, -1, Norm::Backward),
    );
    same(
        fft::fft(&z, Some(20), -1, Norm::Backward),
        fft::fft(&z.i((.., ..20)), None, -1, Norm::Backward),
    );
    for n in [30, 31, 99, 200, 201, 9000, 9001] {
        let run = || {
            let y = fft::irfft(&z, Some(n), -1, Norm::Backward);
            y.eval().unwrap();
            y
        };
        assert!(error(&run(), &cpu(run)) < 3e-6, "irfft to {n}");
    }
}

#[test]
fn several_axes_and_norms() {
    let x = real(&[4, 9, 10]);
    for norm in [Norm::Backward, Norm::Ortho, Norm::Forward] {
        let y = fft::rfftn(&x, None, .., norm);
        assert_eq!(y.shape(), [4, 9, 6]);
        let back = fft::irfftn(&y, Some(&[4, 9, 10]), .., norm);
        assert!(error(&back, &x) < 1e-6);
        let z = fft::fftn(&x, None, [2, 0], norm);
        let back = fft::ifftn(&z, None, [2, 0], norm).real();
        assert!(error(&back, &x) < 1e-6);
        let h = fft::ihfft(&x, None, -1, norm);
        assert!(error(&fft::hfft(&h, Some(10), -1, norm), &x) < 1e-6);
    }
    let y = fft::rfft(&x, None, 0, Norm::Ortho);
    let full = fft::fft(&x, None, 0, Norm::Ortho);
    assert!(error(&y, &full.i(..3)) < 1e-6);
}

#[test]
fn shifts_and_frequencies() {
    let f = fft::fftfreq(5, 0.5, DType::F32);
    assert_eq!(f.to_vec::<f32>().unwrap(), [0.0, 0.4, 0.8, -0.8, -0.4]);
    let s = fft::fftshift(&f, ..);
    assert_eq!(s.to_vec::<f32>().unwrap(), [-0.8, -0.4, 0.0, 0.4, 0.8]);
    assert_eq!(
        fft::ifftshift(&s, 0).to_vec::<f32>().unwrap(),
        f.to_vec::<f32>().unwrap()
    );
    let r = fft::rfftfreq(6, 1.0, DType::F64);
    assert_eq!(r.shape(), [4]);
    assert_eq!(r.dtype(), DType::F64);
    assert!(fft::fftfreq(0, 1.0, DType::F32).eval().is_err());
    assert!(fft::fftfreq(4, 0.0, DType::F32).eval().is_err());
    assert!(fft::rfftfreq(4, 1.0, DType::I32).eval().is_err());
}

#[test]
fn misuse_is_an_error() {
    let x = real(&[4, 6]);
    let n = Norm::Backward;
    assert!(fft::fft(&x, None, 2, n).eval().is_err());
    assert!(fft::fft(&x, Some(0), 1, n).eval().is_err());
    assert!(fft::fft(&x, Some(-3), 1, n).eval().is_err());
    assert!(fft::fftn(&x, None, [0, 0], n).eval().is_err());
    assert!(fft::fftn(&x, Some(&[4]), [0, 1], n).eval().is_err());
    assert!(
        fft::fft(&ops::zeros((), DType::F32), None, -1, n)
            .eval()
            .is_err()
    );
    // One value has an empty inverse without a length.
    assert!(fft::irfft(&real(&[1]), None, -1, n).eval().is_err());
    assert_eq!(fft::irfft(&real(&[1]), Some(1), -1, n).shape(), [1]);
    let empty = fft::fft(&ops::zeros([0, 8], DType::F32), None, -1, n);
    assert_eq!(empty.to_vec::<Complex64>().unwrap().len(), 0);
    assert!(fft::stft(&x, &Stft::new(8).center(false)).eval().is_err());
    assert!(fft::stft(&x, &Stft::new(3).hop(0)).eval().is_err());
    assert!(
        fft::stft(&x, &Stft::new(4).window(&real(&[5])))
            .eval()
            .is_err()
    );
}

/// `Re Σ conj(w) · f(x)`: a real function of a transform.
fn paired(y: &Array, w: &Array) -> Array {
    y.multiply(w.conj()).real().sum(..)
}

#[test]
fn gradients_agree_with_differences() {
    // Linear functions: a difference quotient of any step is exact up to rounding.
    for (n, m) in [(8usize, 8usize), (9, 9), (12, 7), (7, 5), (6, 6)] {
        for norm in [Norm::Backward, Norm::Ortho, Norm::Forward] {
            let x = real(&[2, m]);
            let w = complex(&[2, n / 2 + 1]);
            let f = |x: &Array| paired(&fft::rfft(x, Some(n as i32), -1, norm), &w);
            let g = nuvec_core::grad(f)(&x).unwrap().to_vec::<f32>().unwrap();
            let base = x.to_vec::<f32>().unwrap();
            for i in 0..base.len() {
                let mut e = vec![0.0f32; base.len()];
                e[i] = 1.0;
                let d = f(&Array::from_slice(&e, [2, m])).item::<f32>().unwrap();
                assert!((g[i] - d).abs() < 1e-5, "rfft {n} {m} {i}: {} {d}", g[i]);
            }
            // From real values through the complex transforms and the inverse real one.
            let w = real(&[2, n]);
            let f = |x: &Array| {
                let z = fft::fft(x, Some(n as i32 / 2 + 1), -1, norm);
                fft::irfft(&z, Some(n as i32), -1, norm)
                    .multiply(&w)
                    .sum(..)
            };
            let g = nuvec_core::grad(f)(&x).unwrap().to_vec::<f32>().unwrap();
            for i in 0..base.len() {
                let mut e = vec![0.0f32; base.len()];
                e[i] = 1.0;
                let d = f(&Array::from_slice(&e, [2, m])).item::<f32>().unwrap();
                assert!((g[i] - d).abs() < 1e-5, "irfft {n} {m} {i}: {} {d}", g[i]);
            }
        }
    }
}

#[test]
fn forward_derivatives_and_vmap() {
    let (x, t) = (real(&[5, 12]), real(&[5, 12]).multiply(0.5));
    let f = |x: &Array| fft::rfft(x, None, -1, Norm::Ortho);
    let (_, d) = nuvec_core::jvp(f, &x, &t).unwrap();
    assert!(error(&d, &f(&t)) < 1e-6);
    for (axis, n) in [(0, None), (0, Some(15)), (1, Some(4))] {
        let g = |x: &Array| fft::rfft(x, n, 0, Norm::Backward);
        let mapped = nuvec_core::vmap(g).in_axes(axis).call(&x).unwrap();
        let along = fft::rfft(&x, n, 1 - axis, Norm::Backward);
        let along = if axis == 0 {
            along
        } else {
            along.swapaxes(0, 1)
        };
        assert!(error(&mapped, &along) < 1e-6);
    }
    // An odd inverse length survives `vmap`.
    let z = complex(&[4, 6]);
    let g = |z: &Array| fft::irfft(z, Some(11), 0, Norm::Backward);
    let mapped = nuvec_core::vmap(g).call(&z).unwrap();
    assert!(error(&mapped, &fft::irfft(&z, Some(11), 1, Norm::Backward)) < 1e-6);
}

fn hann(n: usize) -> Array {
    let v: Vec<f32> = (0..n)
        .map(|i| (0.5 - 0.5 * (std::f64::consts::TAU * i as f64 / n as f64).cos()) as f32)
        .collect();
    Array::from_slice(&v, [n])
}

/// The spectrum of windows cut one by one.
fn by_hand(x: &Array, w: &Array, n: i32, hop: i32) -> Array {
    let samples = x.shape()[1];
    let frames: Vec<Array> = (0..=(samples - n) / hop)
        .map(|i| {
            let part = x.i((.., i * hop..i * hop + n));
            fft::rfft(&part.multiply(w), None, -1, Norm::Backward)
        })
        .collect();
    ops::stack(&frames, -1)
}

#[test]
fn short_time_transforms() {
    let x = real(&[2, 3000]);
    for (n, hop) in [(400, 160), (512, 128), (47, 10), (512, 700), (5, 1)] {
        let w = hann(n as usize);
        let o = Stft::new(n).hop(hop).window(&w).center(false);
        let run = || {
            let y = fft::stft(&x, &o);
            y.eval().unwrap();
            y
        };
        let hand = by_hand(&x, &w, n, hop);
        assert!(error(&run(), &hand) < 3e-6, "{n} {hop}");
        assert!(error(&cpu(run), &hand) < 3e-6, "{n} {hop}");
        let two = fft::stft(&x, &o.clone().onesided(false));
        assert_eq!(two.shape()[1], n);
    }
    let o = Stft::new(400).hop(160).window(&hann(400));
    let y = fft::stft(&x, &o);
    assert_eq!(y.shape(), [2, 201, 19]);
    let back = fft::istft(&y, &o, Some(2880));
    let same = x.i((.., ..2880));
    assert!(error(&back, &same) < 1e-5);
    assert_eq!(fft::istft(&y, &o, Some(5000)).shape(), [2, 5000]);
}

#[test]
fn short_time_gradients() {
    let (x, w) = (real(&[1, 40]), hann(9));
    let o = |w: &Array| Stft::new(9).hop(4).window(w).center(false);
    let c = complex(&[1, 5, 8]);
    let f = |v: &(Array, Array)| paired(&fft::stft(&v.0, &o(&v.1)), &c);
    let (gx, gw) = nuvec_core::grad(f)(&(x.clone(), w.clone())).unwrap();
    // Bilinear: linear in each argument.
    let unit = |n: usize, i: usize| {
        let mut e = vec![0.0f32; n];
        e[i] = 1.0;
        e
    };
    let (gx, gw) = (gx.to_vec::<f32>().unwrap(), gw.to_vec::<f32>().unwrap());
    for (i, gx) in gx.iter().enumerate() {
        let e = Array::from_slice(&unit(40, i), [1, 40]);
        let d = f(&(e, w.clone())).item::<f32>().unwrap();
        assert!((gx - d).abs() < 1e-4, "x {i}: {} {d}", gx);
    }
    for (i, gw) in gw.iter().enumerate() {
        let e = Array::from_slice(&unit(9, i), [9]);
        let d = f(&(x.clone(), e)).item::<f32>().unwrap();
        assert!((gw - d).abs() < 1e-4, "w {i}: {} {d}", gw);
    }
    let batched = nuvec_core::vmap(|x: &Array| fft::stft(x, &o(&w)))
        .call(&x)
        .unwrap();
    assert!(error(&batched, &fft::stft(&x, &o(&w))) < 1e-6);
    let windows = ops::stack(&[w.clone(), w.multiply(2.0)], 0);
    let signal = x.reshape([40]);
    let over = nuvec_core::vmap(|w: &Array| fft::stft(&signal, &o(w)))
        .call(&windows)
        .unwrap();
    let second = fft::stft(&signal, &o(&w.multiply(2.0)));
    let picked = over.i(1);
    assert!(error(&picked, &second) < 1e-6);
}

/// `spectrogram` is `|stft|²` on every route of the kernel, with its derivatives.
#[test]
fn spectrograms_are_the_power_of_the_spectrum() {
    // Paired halves, odd twins, a prime (Rader), Bluestein, two passes.
    for (n, hop, samples) in [
        (400, 160, 4_000),
        (512, 160, 4_000),
        (45, 7, 500),
        (1009, 300, 5_000),
        (1018, 300, 5_000),
        (8192, 4096, 20_000),
    ] {
        let x = real(&[3, samples]);
        let window = ops::hanning(n);
        for center in [true, false] {
            let options = Stft::new(n).hop(hop).window(&window).center(center);
            let run = || {
                let z = fft::stft(&x, &options);
                let want = (z.real().square() + z.imag().square())
                    .to_vec::<f32>()
                    .unwrap();
                let power = fft::spectrogram(&x, &options);
                assert_eq!(power.dtype(), DType::F32);
                let got = power.to_vec::<f32>().unwrap();
                let top = want.iter().cloned().fold(0.0f32, f32::max);
                for (g, w) in got.iter().zip(&want) {
                    assert!((g - w).abs() <= 1e-4 * top, "{n}: {g} and {w}");
                }
            };
            run();
            cpu(run);
        }
    }
    let x = real(&[2, 900]);
    let options = Stft::new(64).hop(16).window(&ops::hanning(64));
    let direct = |x: &Array| fft::spectrogram(x, &options).sum(..);
    let composed = |x: &Array| {
        let z = fft::stft(x, &options);
        (z.real().square() + z.imag().square()).sum(..)
    };
    let got = nuvec_core::grad(direct)(&x).unwrap();
    let want = nuvec_core::grad(composed)(&x).unwrap();
    let tangent = real(&[2, 900]).multiply(0.5);
    let (_, d) = nuvec_core::jvp(direct, &x, &tangent).unwrap();
    let slope = (&want * &tangent).sum(..).item::<f32>().unwrap();
    let d = d.item::<f32>().unwrap();
    assert!(
        (d - slope).abs() <= 1e-3 * slope.abs().max(1.0),
        "{d} and {slope}"
    );
    let (got, want) = (got.to_vec::<f32>().unwrap(), want.to_vec::<f32>().unwrap());
    for (g, w) in got.iter().zip(&want) {
        assert!((g - w).abs() <= 1e-2 + 1e-4 * w.abs(), "{g} and {w}");
    }
}
