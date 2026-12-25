//! Fourier transforms along one axis (`rustfft` and `realfft`): any length, lanes in parallel.

use std::collections::HashMap;
use std::sync::{Arc, LazyLock, Mutex, PoisonError};

use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};
use rustfft::num_complex::Complex;
use rustfft::{Fft, FftDirection, FftPlanner};

use crate::View;

/// A transform along one axis of length `n`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Transform {
    /// `Σ x[j] e^(−2πi jk / n)`, complex to complex.
    Forward,
    /// `Σ x[k] e^(+2πi jk / n)`, complex to complex, without a factor.
    Inverse,
    /// The first `n / 2 + 1` values of `Forward` of real values.
    Real,
    /// `Inverse` of the spectrum whose first `n / 2 + 1` values are given, as real values.
    RealInverse,
}

impl Transform {
    /// The input's and the output's length along the axis.
    pub fn lengths(self, n: usize) -> (usize, usize) {
        match self {
            Self::Forward | Self::Inverse => (n, n),
            Self::Real => (n, n / 2 + 1),
            Self::RealInverse => (n / 2 + 1, n),
        }
    }

    /// Whether the input and the output are complex.
    pub fn complex(self) -> (bool, bool) {
        (self != Self::Real, self != Self::RealInverse)
    }
}

type C32 = Complex<f32>;

#[derive(Clone)]
enum Plan {
    Complex(Arc<dyn Fft<f32>>),
    Real(Arc<dyn RealToComplex<f32>>),
    RealInverse(Arc<dyn ComplexToReal<f32>>),
}

/// The plans of this many lengths are kept.
const PLANS: usize = 64;

fn plan(transform: Transform, n: usize) -> Plan {
    static CACHE: LazyLock<Mutex<HashMap<(Transform, usize), Plan>>> =
        LazyLock::new(Mutex::default);
    let lock = || CACHE.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some(plan) = lock().get(&(transform, n)) {
        return plan.clone();
    }
    let plan = match transform {
        Transform::Forward => Plan::Complex(FftPlanner::new().plan_fft_forward(n)),
        Transform::Inverse => Plan::Complex(FftPlanner::new().plan_fft_inverse(n)),
        Transform::Real => Plan::Real(RealFftPlanner::new().plan_fft_forward(n)),
        Transform::RealInverse => Plan::RealInverse(RealFftPlanner::new().plan_fft_inverse(n)),
    };
    let mut cache = lock();
    if cache.len() >= PLANS {
        cache.clear();
    }
    cache.insert((transform, n), plan.clone());
    plan
}

/// Working memory of one thread.
#[derive(Default)]
struct Scratch {
    complex: Vec<C32>,
    real: Vec<f32>,
    work: Vec<C32>,
}

/// Transforms `axis` of `input` and writes `scale` times the result, row-contiguous.
///
/// `shape` is the input's; its length along `axis` may be shorter than the transform's input,
/// and the rest counts as zeros. Complex values are pairs of floats: `input.offset` and the
/// strides count elements (complex ones where the input is complex), `input.data` floats.
/// `window` holds a factor for each value along the axis.
///
/// # Panics
///
/// If `out` does not hold the output, or a view indexes outside its data.
#[allow(clippy::too_many_arguments)]
pub fn fft(
    transform: Transform,
    n: usize,
    scale: f32,
    shape: &[usize],
    axis: usize,
    input: View<'_, f32>,
    window: Option<View<'_, f32>>,
    out: &mut [f32],
) {
    let (complex_in, complex_out) = transform.complex();
    let (n_in, n_out) = transform.lengths(n);
    let given = shape[axis].min(n_in);
    let lanes: usize = shape[..axis].iter().chain(&shape[axis + 1..]).product();
    let width = 1 + usize::from(complex_out);
    assert_eq!(out.len(), lanes * n_out * width, "fft: output length");
    if lanes == 0 {
        return;
    }
    let plan = plan(transform, n);
    let stride = input.strides[axis];
    // The element where lane `i` starts, lanes counted in row-major order.
    let start = |mut i: usize| {
        let mut at = input.offset;
        for d in (0..shape.len()).rev().filter(|&d| d != axis) {
            at += (i % shape[d]) as isize * input.strides[d];
            i /= shape[d];
        }
        at
    };
    let index = |i: isize| usize::try_from(i).expect("the view stays inside its data");
    let one = |lane: usize, out: &mut [f32], s: &mut Scratch| {
        let base = start(lane);
        if complex_in {
            s.complex.clear();
            s.complex.extend((0..given).map(|j| {
                let i = index(2 * (base + j as isize * stride));
                C32::new(input.data[i], input.data[i + 1])
            }));
            s.complex.resize(n_in, C32::default());
        } else {
            s.real.clear();
            s.real
                .extend((0..given).map(|j| input.data[index(base + j as isize * stride)]));
            s.real.resize(n_in, 0.0);
        }
        if let Some(w) = window {
            let factor = |j: usize| w.data[index(w.offset + j as isize * w.strides[0])];
            if complex_in {
                for (j, v) in s.complex[..given].iter_mut().enumerate() {
                    *v *= factor(j);
                }
            } else {
                for (j, v) in s.real[..given].iter_mut().enumerate() {
                    *v *= factor(j);
                }
            }
        }
        match &plan {
            Plan::Complex(fft) => {
                s.work.resize(fft.get_inplace_scratch_len(), C32::default());
                fft.process_with_scratch(&mut s.complex, &mut s.work);
            }
            Plan::Real(fft) => {
                s.complex.resize(n_out, C32::default());
                s.work.resize(fft.get_scratch_len(), C32::default());
                fft.process_with_scratch(&mut s.real, &mut s.complex, &mut s.work)
                    .expect("the buffers have the plan's lengths");
            }
            Plan::RealInverse(fft) => {
                // The spectrum of real values is real at both ends.
                s.complex[0].im = 0.0;
                if n.is_multiple_of(2) {
                    s.complex[n_in - 1].im = 0.0;
                }
                s.real.resize(n, 0.0);
                s.work.resize(fft.get_scratch_len(), C32::default());
                fft.process_with_scratch(&mut s.complex, &mut s.real, &mut s.work)
                    .expect("the buffers have the plan's lengths");
            }
        }
        if complex_out {
            for (o, v) in out.chunks_exact_mut(2).zip(&s.complex) {
                o[0] = v.re * scale;
                o[1] = v.im * scale;
            }
        } else {
            for (o, v) in out.iter_mut().zip(&s.real) {
                *o = v * scale;
            }
        }
    };
    let inner: usize = shape[axis + 1..].iter().product();
    let row = n_out * width;
    if inner == 1 {
        each(out, row, Scratch::default, |i, out, s| one(i, out, s));
        return;
    }
    // Lanes side by side first, then transposed into the output.
    let mut side = vec![0.0f32; out.len()];
    each(&mut side, row, Scratch::default, |i, out, s| one(i, out, s));
    each(
        out,
        inner * width,
        || (),
        |r, out, ()| {
            let (block, k) = (r / n_out, r % n_out);
            for (i, o) in out.chunks_exact_mut(width).enumerate() {
                let at = (block * inner + i) * row + k * width;
                o.copy_from_slice(&side[at..at + width]);
            }
        },
    );
}

/// `f(i, chunk, state)` for every chunk of `size` values, in parallel where it pays.
fn each<S>(
    out: &mut [f32],
    size: usize,
    state: impl Fn() -> S + Sync + Send,
    f: impl Fn(usize, &mut [f32], &mut S) + Sync + Send,
) {
    #[cfg(not(target_arch = "wasm32"))]
    if out.len() >= 1 << 15 {
        use rayon::prelude::*;
        let grain = (1usize << 13).div_ceil(size);
        out.par_chunks_mut(size)
            .enumerate()
            .with_min_len(grain)
            .for_each_init(state, |s, (i, chunk)| f(i, chunk, s));
        return;
    }
    let mut s = state();
    for (i, chunk) in out.chunks_mut(size).enumerate() {
        f(i, chunk, &mut s);
    }
}

/// `Σ x[j] e^(−2πi jk / len)` of `(re, im)` pairs in place, in float64.
pub fn fft_f64(values: &mut [(f64, f64)]) {
    let mut v: Vec<Complex<f64>> = values.iter().map(|&(re, im)| Complex { re, im }).collect();
    FftPlanner::new()
        .plan_fft(v.len(), FftDirection::Forward)
        .process(&mut v);
    for (o, v) in values.iter_mut().zip(v) {
        *o = (v.re, v.im);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn direct(transform: Transform, n: usize, x: &[(f64, f64)]) -> Vec<(f64, f64)> {
        let sign = match transform {
            Transform::Forward | Transform::Real => -1.0,
            _ => 1.0,
        };
        let full: Vec<(f64, f64)> = match transform {
            Transform::RealInverse => (0..n)
                .map(|k| match k {
                    0 => (x[0].0, 0.0),
                    k if 2 * k == n => (x[k].0, 0.0),
                    k if 2 * k < n => x[k],
                    k => (x[n - k].0, -x[n - k].1),
                })
                .collect(),
            _ => x.to_vec(),
        };
        (0..transform.lengths(n).1)
            .map(|k| {
                full.iter()
                    .enumerate()
                    .fold((0.0, 0.0), |(re, im), (j, &(a, b))| {
                        let angle = sign * std::f64::consts::TAU * ((j * k) % n) as f64 / n as f64;
                        let (s, c) = angle.sin_cos();
                        (re + a * c - b * s, im + a * s + b * c)
                    })
            })
            .collect()
    }

    #[test]
    #[cfg_attr(miri, ignore = "SIMD intrinsics")]
    fn agrees_with_the_definition() {
        use Transform::{Forward, Inverse, Real, RealInverse};
        for n in [1usize, 2, 3, 4, 5, 6, 7, 8, 12, 17, 30, 47, 64, 97, 100] {
            for transform in [Forward, Inverse, Real, RealInverse] {
                let (n_in, n_out) = transform.lengths(n);
                let (complex_in, complex_out) = transform.complex();
                let (cin, cout) = (1 + usize::from(complex_in), 1 + usize::from(complex_out));
                // [2, n_in, 3], transformed along the middle.
                let data: Vec<f32> = (0..2 * n_in * 3 * cin)
                    .map(|i| ((i * 7919) % 101) as f32 / 50.0 - 1.0)
                    .collect();
                let strides = [3 * n_in as isize, 3, 1];
                let view = View {
                    data: &data,
                    offset: 0,
                    strides: &strides,
                };
                let mut out = vec![0.0f32; 2 * n_out * 3 * cout];
                fft(transform, n, 0.5, &[2, n_in, 3], 1, view, None, &mut out);
                for (a, b) in (0..2).flat_map(|a| (0..3).map(move |b| (a, b))) {
                    let lane: Vec<(f64, f64)> = (0..n_in)
                        .map(|j| {
                            let i = ((a * n_in + j) * 3 + b) * cin;
                            let im = if complex_in { data[i + 1] } else { 0.0 };
                            (f64::from(data[i]), f64::from(im))
                        })
                        .collect();
                    for (k, want) in direct(transform, n, &lane).into_iter().enumerate() {
                        let i = ((a * n_out + k) * 3 + b) * cout;
                        let tolerance = 1e-6 * (n as f64).max(4.0);
                        assert!(
                            (f64::from(out[i]) - 0.5 * want.0).abs() < tolerance,
                            "{transform:?} {n} {k}"
                        );
                        if complex_out {
                            assert!((f64::from(out[i + 1]) - 0.5 * want.1).abs() < tolerance);
                        }
                    }
                }
            }
        }
    }
}
