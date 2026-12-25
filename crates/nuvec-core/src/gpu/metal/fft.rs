//! Plans Fourier transforms as passes of the kernel `nuvec_fft`.
//!
//! - A length of small prime factors up to [`LANES`] is one pass. Real values of an even length
//!   are transformed as half as many complex ones, those of an odd length as two lanes in one.
//! - A longer one is two passes over its factors `n1 · n2`, with the twiddles between them and
//!   the transposition in the first pass's writes and the second's.
//! - Any other length is a convolution of the next convenient length (Bluestein): two transforms
//!   whose reads and writes multiply by tables, in one pass when it fits a threadgroup.
//! - A prime length `n` with a direct `n − 1` is a convolution of `n − 1` values (Rader).

use std::collections::HashMap;
use std::sync::{Mutex, PoisonError};

use nuvec_cpu::Transform;
use nuvec_gpu::Constant;

use super::*;
use crate::fft::FftOp;

/// The most complex values a threadgroup holds (32 KiB).
const LANES: usize = 4096;
/// The longest transform of two passes.
const LONGEST: usize = LANES * LANES;
/// The size of the kernel's `FftPass`.
const PARAMS: usize = 144;
/// Table bytes kept between evaluations.
const TABLE_BYTES: usize = 64 << 20;

/// The kernel's `enum Lane`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Lane {
    Complex,
    Real,
    Pairs,
    Half,
    HalfPairs,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Table {
    /// The twiddles of a pass of length `n` in the order its stages read them, then
    /// `e^(−πi k / n)` for `k` up to `n`.
    Twiddles(usize),
    /// `e^(−2πi k / n)` for `k = lo + 4096 hi`: 4,096 values of `lo`, then those of `hi`.
    Steps(usize),
    /// `e^(−πi k² / n)`.
    Chirp(usize),
    /// Its conjugate.
    ConjChirp(usize),
    /// The transform of length `.1` of the conjugate chirp of length `.0`.
    ChirpSpectrum(usize, usize),
    /// The powers of a generator of the integers modulo the prime `n`, in its order.
    Powers(usize),
    /// The transform of `e^(−2πi g^(−q) / n)` over `q`.
    PowerSpectrum(usize),
}

/// A generator `g` of the integers modulo the prime `n`: its powers `g^0 .. g^(n − 2)`.
fn powers(n: usize) -> Vec<usize> {
    (2..n)
        .map(|g| -> Vec<usize> {
            let mut v = vec![1];
            v.extend(
                std::iter::successors(Some(g), |&x| Some(x * g % n))
                    .take_while(|&x| x != 1)
                    .take(n),
            );
            v
        })
        .find(|v| v.len() == n - 1)
        .expect("a prime has a generator")
}

fn prime(n: usize) -> bool {
    n > 1 && (2..=n.isqrt()).all(|d| !n.is_multiple_of(d))
}

fn root(k: usize, n: usize) -> (f64, f64) {
    let (s, c) = (-std::f64::consts::TAU * k as f64 / n as f64).sin_cos();
    (c, s)
}

fn chirp(k: usize, n: usize) -> (f64, f64) {
    let squared = (k as u128 * k as u128 % (2 * n as u128)) as usize;
    root(squared, 2 * n)
}

impl Table {
    fn values(self) -> Vec<(f64, f64)> {
        let conj = |(re, im): (f64, f64)| (re, -im);
        match self {
            Self::Twiddles(n) => {
                let radices = radices(n).expect("a direct length");
                let mut done = radices.first().copied().unwrap_or(1);
                let mut v = Vec::with_capacity(2 * n + 1);
                for &r in radices.iter().skip(1) {
                    v.extend((0..done).flat_map(|k| (1..r).map(move |j| root(k * j, done * r))));
                    done *= r;
                }
                v.resize(n, (0.0, 0.0));
                v.extend((0..=n).map(|k| root(k, 2 * n)));
                v
            }
            Self::Steps(n) => (0..4096)
                .map(|k| root(k, n))
                .chain((0..n.div_ceil(4096)).map(|k| root(k * 4096, n)))
                .collect(),
            Self::Chirp(n) => (0..n).map(|k| chirp(k, n)).collect(),
            Self::ConjChirp(n) => (0..n).map(|k| conj(chirp(k, n))).collect(),
            Self::ChirpSpectrum(n, m) => {
                let mut v = vec![(0.0, 0.0); m];
                for k in 0..n {
                    v[k] = conj(chirp(k, n));
                    v[(m - k) % m] = v[k];
                }
                nuvec_cpu::fft_f64(&mut v);
                v
            }
            Self::Powers(n) => powers(n).into_iter().map(|k| (k as f64, 0.0)).collect(),
            Self::PowerSpectrum(n) => {
                let p = powers(n);
                let m = p.len();
                let mut v: Vec<_> = (0..m).map(|q| root(p[(m - q) % m], n)).collect();
                nuvec_cpu::fft_f64(&mut v);
                v
            }
        }
    }

    /// The table on the GPU, computed in float64 once.
    fn buffer(self) -> Result<Arc<Buffer>> {
        static CACHE: Mutex<Option<HashMap<Table, Arc<Buffer>>>> = Mutex::new(None);
        let lock = || CACHE.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(hit) = lock().as_ref().and_then(|c| c.get(&self)) {
            return Ok(Arc::clone(hit));
        }
        let values = self.values();
        let mut buffer = Buffer::try_alloc(values.len() * 8)?;
        for (o, (re, im)) in buffer.typed_mut::<[f32; 2]>().iter_mut().zip(values) {
            *o = [re as f32, im as f32];
        }
        let buffer = Arc::new(buffer);
        keep(lock().get_or_insert_default(), self, &buffer, TABLE_BYTES);
        Ok(buffer)
    }
}

/// Keeps a table within `limit` bytes: the others go when it does not fit beside them, and one
/// larger than the limit is not kept.
fn keep(cache: &mut HashMap<Table, Arc<Buffer>>, table: Table, buffer: &Arc<Buffer>, limit: usize) {
    if buffer.len() > limit {
        return;
    }
    let held: usize = cache.values().map(|b| b.len()).sum();
    if held + buffer.len() > limit {
        cache.clear();
    }
    cache.insert(table, Arc::clone(buffer));
}

/// The radices of a pass of length `n`, or `None` with another prime factor.
fn radices(mut n: usize) -> Option<Vec<usize>> {
    let mut out = Vec::new();
    for r in [13, 11, 7, 5, 3] {
        while n.is_multiple_of(r) {
            out.push(r);
            n /= r;
        }
    }
    if !n.is_power_of_two() {
        return None;
    }
    let mut twos = n.trailing_zeros();
    // 8 · 2 is better as 4 · 4.
    while twos > 4 || twos == 3 {
        out.push(8);
        twos -= 3;
    }
    match twos {
        4 => out.extend([4, 4]),
        2 => out.push(4),
        1 => out.push(2),
        _ => {}
    }
    Some(out)
}

fn direct(n: usize) -> bool {
    n <= LANES && radices(n).is_some_and(|r| r.len() <= 7)
}

/// `n1 ≤ n2` with `n1 · n2 = n`, as close as possible, both one pass.
fn split(n: usize) -> Option<(usize, usize)> {
    if n > LONGEST {
        return None;
    }
    (1..=n.isqrt())
        .rev()
        .find(|&d| n.is_multiple_of(d) && direct(d) && direct(n / d))
        .map(|d| (d, n / d))
}

fn plannable(n: usize) -> bool {
    direct(n) || split(n).is_some()
}

/// The length of the convolution for a transform of length `n`.
fn convolution(n: usize) -> Option<usize> {
    [1usize, 3, 5, 9, 15]
        .iter()
        .map(|&f| f * (2 * n - 1).div_ceil(f).next_power_of_two())
        .filter(|&m| plannable(m))
        .min()
}

/// Whether the kernel takes the transform.
pub(super) fn supported(op: &FftOp, operands: &[Operand<'_>], out: &Output) -> bool {
    let most = i32::MAX as usize;
    let window = operands
        .get(1)
        .map_or(0, |(m, _)| m.strides[0].unsigned_abs());
    window.saturating_mul(op.n) <= most
        && operands.iter().all(|(m, _)| m.size > 0 && m.size <= most)
        && out.size <= most
        && op.n <= LONGEST
        && (plannable(op.n) || convolution(op.n).is_some())
}

/// One end of a transform: where its lanes lie and what reading or writing them does.
#[derive(Clone)]
struct End {
    lane: Lane,
    /// Strides of the batch dimensions, and of the axis.
    batch: Vec<isize>,
    stride: isize,
    /// Positions past it are zeros, or are not written.
    limit: usize,
    conj: bool,
    table: Option<Table>,
    /// Writes each value's squared magnitude as one float.
    power: bool,
}

/// What the passes of one transform share.
struct Job<'a> {
    batch: &'a [usize],
    /// The length of the operation (which a mirrored half and a chirp refer to).
    length: usize,
    window: Option<(&'a nuvec_gpu::Buffer, usize, isize)>,
    scale: f32,
    /// Transform, multiply by this and transform back in one pass.
    convolve: Option<Table>,
}

/// Lanes a pass takes from within a transform: `count` of them, each index `i` of lane `c` at
/// position `c · at.0 + i · at.1` of the axis.
struct Inner {
    count: usize,
    load: [usize; 2],
    store: [usize; 2],
    step: Option<Table>,
}

impl GpuEval {
    pub(super) fn fft(
        &mut self,
        op: &FftOp,
        operands: &[Operand<'_>],
        buffer: &mut Buffer,
    ) -> Result<()> {
        let (meta, data) = operands[0];
        let (complex_in, _) = op.transform.complex();
        let axis = op.lane_axis();
        let n = op.n;
        let (n_in, n_out) = op.transform.lengths(n);
        let (shape, strides) = op.lanes(&meta.shape, &meta.strides);
        let mut out_shape = shape.clone();
        out_shape[axis] = n_out;
        let out_strides = crate::shape::row_contiguous_strides(&out_shape);
        let without = |v: &[isize]| [&v[..axis], &v[axis + 1..]].concat();
        let lanes = [&shape[..axis], &shape[axis + 1..]].concat();
        let (mut batch, [mut from, mut to]) =
            nuvec_cpu::collapse_dims(&lanes, [&without(&strides), &without(&out_strides)]);
        let mut stride = strides[axis];
        let mut offset = data.offset;
        // More dimensions or longer strides than the kernel takes: a contiguous copy has two
        // dimensions of lanes at most.
        let copy;
        let reach = |s: isize| s.unsigned_abs().saturating_mul(n) > i32::MAX as usize;
        let input = if batch.len() > 3 || reach(stride) {
            let packed = crate::shape::row_contiguous_strides(&shape);
            let dtype = meta.dtype;
            let size: usize = shape.iter().product();
            let mut b = Buffer::try_alloc_gpu(size * dtype.size())?;
            let source = crate::kernels::strided(dtype, &shape, &strides);
            self.copy((&source, data), &mut b)?;
            let sides = [&without(&packed)[..], &without(&out_strides)[..]];
            (batch, [from, to]) = nuvec_cpu::collapse_dims(&lanes, sides);
            stride = packed[axis];
            offset = 0;
            copy = b;
            copy.metal().expect("device storage")
        } else {
            data.buffer.metal().expect("checked")
        };
        let window = operands.get(1).map(|(m, d)| {
            let b = d.buffer.metal().expect("checked");
            (b, d.offset as usize * 4, m.strides[0])
        });
        let inverse = matches!(op.transform, Transform::Inverse | Transform::RealInverse);
        // The kernel's transform is the forward one: the inverse is `conj(F(conj(x)))`.
        let paired = n.is_multiple_of(2)
            && matches!(op.transform, Transform::Real | Transform::RealInverse)
            && direct(n / 2);
        let (load, store) = match (op.transform, paired) {
            (Transform::Forward | Transform::Inverse, _) => (Lane::Complex, Lane::Complex),
            (Transform::Real, false) => (Lane::Real, Lane::Complex),
            (Transform::Real, true) => (Lane::Pairs, Lane::HalfPairs),
            (Transform::RealInverse, false) => (Lane::Half, Lane::Real),
            (Transform::RealInverse, true) => (Lane::HalfPairs, Lane::Pairs),
        };
        let mut load = End {
            lane: load,
            batch: from,
            stride,
            limit: shape[axis].min(n_in),
            conj: inverse,
            table: None,
            power: false,
        };
        let mut store = End {
            lane: store,
            batch: to,
            stride: out_strides[axis],
            limit: n_out,
            conj: inverse,
            table: None,
            power: op.power,
        };
        let input = (input, offset as usize * if complex_in { 8 } else { 4 });
        let mut job = Job {
            batch: &batch,
            length: n,
            window,
            scale: op.scale(),
            convolve: None,
        };
        let len = if paired { n / 2 } else { n };
        if plannable(len) {
            return self.fft_transform(len, &job, input, buffer, &load, &store);
        }
        if direct(n - 1) && prime(n) {
            load.table = Some(Table::Powers(n));
            store.conj = !inverse;
            job.convolve = Some(Table::PowerSpectrum(n));
            job.scale = op.scale() / (n - 1) as f32;
            return self.fft_pass(n - 1, &job, input, buffer, &load, &store, None);
        }
        let m = convolution(n).expect("supported");
        load.table = Some(Table::Chirp(n));
        store.table = Some(Table::ConjChirp(n));
        store.conj = !inverse;
        let scale = op.scale() / m as f32;
        if direct(m) {
            job.convolve = Some(Table::ChirpSpectrum(n, m));
            job.scale = scale;
            return self.fft_pass(m, &job, input, buffer, &load, &store, None);
        }
        let count: usize = batch.iter().product();
        let mut spectrum = Buffer::try_alloc_gpu(count * m * 8)?;
        let mut between = End {
            lane: Lane::Complex,
            batch: contiguous_batch(&batch, m),
            stride: 1,
            limit: m,
            conj: false,
            table: Some(Table::ChirpSpectrum(n, m)),
            power: false,
        };
        job.scale = 1.0;
        self.fft_transform(m, &job, input, &mut spectrum, &load, &between)?;
        between.table = None;
        between.conj = true;
        job.scale = scale;
        job.window = None;
        let spectrum = (spectrum.metal().expect("device storage"), 0);
        self.fft_transform(m, &job, spectrum, buffer, &between, &store)
    }

    /// One transform of `n` values per lane, in one pass or two.
    fn fft_transform(
        &mut self,
        n: usize,
        job: &Job<'_>,
        input: (&nuvec_gpu::Buffer, usize),
        output: &mut Buffer,
        load: &End,
        store: &End,
    ) -> Result<()> {
        if direct(n) {
            return self.fft_pass(n, job, input, output, load, store, None);
        }
        let (n1, n2) = split(n).expect("plannable");
        let count: usize = job.batch.iter().product();
        let mut half = Buffer::try_alloc_gpu(count * n * 8)?;
        let mut between = End {
            lane: Lane::Complex,
            batch: contiguous_batch(job.batch, n),
            stride: 1,
            limit: n,
            conj: false,
            table: None,
            power: false,
        };
        // Columns of an n1 × n2 matrix, then its rows, written as columns.
        let columns = Inner {
            count: n2,
            load: [1, n2],
            store: [1, n2],
            step: Some(Table::Steps(n)),
        };
        let first = Job { scale: 1.0, ..*job };
        self.fft_pass(n1, &first, input, &mut half, load, &between, Some(columns))?;
        between.table = None;
        let rows = Inner {
            count: n1,
            load: [n2, 1],
            store: [1, n1],
            step: None,
        };
        let second = Job {
            window: None,
            ..*job
        };
        let half = (half.metal().expect("device storage"), 0);
        self.fft_pass(n2, &second, half, output, &between, store, Some(rows))
    }

    #[allow(clippy::too_many_arguments)]
    fn fft_pass(
        &mut self,
        n: usize,
        job: &Job<'_>,
        input: (&nuvec_gpu::Buffer, usize),
        output: &mut Buffer,
        load: &End,
        store: &End,
        inner: Option<Inner>,
    ) -> Result<()> {
        let radices = radices(n).expect("a direct length");
        let widest = radices.iter().copied().max().unwrap_or(1);
        let step = inner.as_ref().and_then(|i| i.step);
        // The batch dimensions, and the lanes that share a threadgroup last.
        let mut shape = [1usize; 4];
        let (mut from, mut to) = ([0isize; 4], [0isize; 4]);
        let outer = if inner.is_some() { 3 } else { 4 };
        for (i, d) in (0..job.batch.len()).rev().enumerate() {
            let at = outer - 1 - i;
            (shape[at], from[at], to[at]) = (job.batch[d], load.batch[d], store.batch[d]);
        }
        let (mut load_at, mut store_at) = ([0, 1], [0, 1]);
        if let Some(inner) = &inner {
            shape[3] = inner.count;
            (load_at, store_at) = (inner.load, inner.store);
        }
        let lanes: usize = shape.iter().product();
        // Real lanes of an odd length go through a transform in twos, unless each has to
        // be independent of its neighbour.
        let twins = inner.is_none()
            && (load.lane == Lane::Real || store.lane == Lane::Real)
            && !crate::row_exact();
        let transforms = if twins { lanes.div_ceil(2) } else { lanes };
        let dims = 4 - shape[..3].iter().position(|&d| d > 1).unwrap_or(3) as i32;
        let rader = matches!(load.table, Some(Table::Powers(_)));
        // The values a transform keeps in the threadgroup.
        let held = if rader { n + 1 } else { n };
        // Lanes side by side in memory: the lanes of the last dimension of a strided axis.
        let across = load.stride != 1 || store.stride != 1 || inner.is_some();
        let mut most = 1024;
        let (pipeline, group, threads) = loop {
            // One butterfly of the widest radix per thread. Small groups interleave on a core;
            // lanes side by side in memory are worth a full one.
            let memory = if across { LANES } else { 1024 };
            let group = (memory / held).min(most * widest / n).clamp(1, transforms);
            let threads = (n * group).div_ceil(widest).min(most);
            let name = format!("nuvec_fft_{}", (held * group).next_power_of_two().max(1024));
            let constants: Vec<(usize, Constant)> = (0..7)
                .map(|i| Constant::Int(radices.get(i).map_or(1, |&r| r as i32)))
                .chain([
                    Constant::Int(n as i32),
                    Constant::Int(group as i32),
                    Constant::Int(threads as i32),
                    Constant::Int(load.lane as i32),
                    Constant::Int(store.lane as i32),
                ])
                .chain(
                    [
                        load.conj,
                        store.conj,
                        load.table.is_some() && !rader,
                        store.table.is_some(),
                        step.is_some(),
                        job.window.is_some(),
                        job.convolve.is_some(),
                        load.stride == 1,
                        store.stride == 1,
                        rader,
                        across,
                        twins,
                    ]
                    .map(Constant::Bool),
                )
                .chain([Constant::Int(dims), Constant::Bool(store.power)])
                .enumerate()
                .collect();
            let device = self
                .device()
                .ok_or(Error::UnsupportedDevice(Device::gpu(0)))?;
            let pipeline = device
                .pipeline_with_constants(&name, &constants)
                .map_err(backend)?;
            let allowed = pipeline.max_threads_per_threadgroup();
            if threads <= allowed {
                break (pipeline, group, threads);
            }
            most = allowed;
        };
        let mut params: Vec<u8> = Vec::with_capacity(PARAMS);
        let int = |v: usize| v as i32;
        params.extend(shape.iter().flat_map(|&d| int(d).to_ne_bytes()));
        let (window, window_stride) = match job.window {
            Some((b, offset, stride)) => (Arg::Read(b, offset), stride),
            None => (Arg::Unused, 0),
        };
        let longs = from.iter().chain(&to);
        params.extend(longs.flat_map(|&v| (v as i64).to_ne_bytes()));
        let strides = [load.stride, store.stride, window_stride, 0];
        params.extend(strides.iter().flat_map(|&v| (v as i32).to_ne_bytes()));
        params.extend(
            load_at
                .iter()
                .chain(&store_at)
                .chain(&[load.limit, store.limit, job.length, transforms])
                .flat_map(|&v| int(v).to_ne_bytes()),
        );
        params.extend(job.scale.to_ne_bytes());
        params.extend(int(lanes).to_ne_bytes());
        params.resize(PARAMS, 0);
        let buffer = |t: Option<Table>| t.map(Table::buffer).transpose();
        let tables = [
            Some(Table::Twiddles(n).buffer()?),
            buffer(load.table)?,
            buffer(store.table)?,
            buffer(step.or(job.convolve))?,
        ];
        let mut args = vec![
            Arg::Read(input.0, input.1),
            Arg::write(output.metal_mut().expect("device storage")),
            Arg::bytes(&params),
        ];
        args.extend(tables.iter().map(|t| match t {
            Some(b) => Arg::read(b.metal().expect("device storage")),
            None => Arg::Unused,
        }));
        args.push(window);
        self.encode_groups(
            &pipeline,
            &args,
            [transforms.div_ceil(group), 1, 1],
            [threads, 1, 1],
        )?;
        self.counted()
    }
}

/// The strides of `batch` in a buffer of consecutive lanes of `n` values.
fn contiguous_batch(batch: &[usize], n: usize) -> Vec<isize> {
    let shape = [batch, &[n]].concat();
    let mut strides = crate::shape::row_contiguous_strides(&shape).to_vec();
    strides.pop();
    strides
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kept_tables_stay_below_the_limit() {
        let mut cache = HashMap::new();
        let mut kept = |n: usize| {
            keep(
                &mut cache,
                Table::Chirp(n),
                &Arc::new(Buffer::try_alloc(n).unwrap()),
                1000,
            );
            let bytes: usize = cache.values().map(|b| b.len()).sum();
            assert!(bytes <= 1000, "{bytes}");
            (cache.len(), cache.contains_key(&Table::Chirp(n)))
        };
        assert_eq!(kept(400), (1, true));
        assert_eq!(kept(600), (2, true));
        assert_eq!(kept(8), (1, true));
        assert_eq!(kept(1001), (1, false));
    }

    #[test]
    fn plans() {
        assert_eq!(radices(4096).unwrap(), [8, 8, 8, 8]);
        assert_eq!(radices(16).unwrap(), [4, 4]);
        assert_eq!(radices(200).unwrap(), [5, 5, 8]);
        assert_eq!(radices(1).unwrap(), [0usize; 0]);
        assert!(radices(34).is_none());
        for n in 1..=LANES {
            if let Some(r) = radices(n) {
                assert_eq!(r.iter().product::<usize>(), n);
                assert!(r.len() <= 7, "{n}: {r:?}");
                // The kernel's threads hold 32 values.
                let widest = r.iter().copied().max().unwrap_or(1);
                for group in 1..=LANES / n {
                    let threads = (n * group).div_ceil(widest);
                    let most = |&r: &usize| (n / r * group).div_ceil(threads) * r;
                    assert!(r.iter().map(most).max().unwrap_or(1) <= 32, "{n} × {group}");
                }
            }
        }
        for n in [17, 1009, 4051] {
            assert!(prime(n));
            let mut p = powers(n);
            p.sort_unstable();
            assert!(p.into_iter().eq(1..n), "{n}");
        }
        assert!(!prime(1) && !prime(1001));
        assert_eq!(split(8192), Some((64, 128)));
        assert_eq!(split(LONGEST), Some((LANES, LANES)));
        assert_eq!(split(4099), None);
        assert_eq!(convolution(47), Some(96));
        assert!(convolution(1 << 23).is_some());
        assert!(convolution(LONGEST).is_none());
    }
}
