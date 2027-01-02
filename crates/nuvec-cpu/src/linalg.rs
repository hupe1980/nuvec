//! Dense decompositions, inverses and solves of one matrix (`faer`), in MLX's conventions.
//!
//! Inputs and outputs are row-major except for the column-major scratch inputs
//! to [`lstsq`]. The caller handles batching and wraps error messages.

use faer::linalg::solvers::{DenseSolveCore, Solve};
use faer::{Mat, MatRef, Par, Side, c32};

#[cfg(all(feature = "accelerate", target_vendor = "apple"))]
use crate::lapack;

/// With `accelerate`, Accelerate's LAPACK; otherwise none (the `faer` path).
#[cfg(all(feature = "accelerate", target_vendor = "apple"))]
trait Backend: lapack::Lapack {}
#[cfg(all(feature = "accelerate", target_vendor = "apple"))]
impl<T: lapack::Lapack> Backend for T {}
#[cfg(not(all(feature = "accelerate", target_vendor = "apple")))]
trait Backend {}
#[cfg(not(all(feature = "accelerate", target_vendor = "apple")))]
impl<T> Backend for T {}

/// Whether the decompositions call Accelerate's LAPACK (feature `accelerate`).
pub const ACCELERATE: bool = cfg!(all(feature = "accelerate", target_vendor = "apple"));

/// The element types the decompositions accept.
#[allow(private_bounds)]
pub trait Real: faer::traits::RealField + Copy + Backend {
    /// The value as float32 (the complex outputs are complex64, as MLX's).
    fn to_f32(self) -> f32;
}
impl Real for f32 {
    fn to_f32(self) -> f32 {
        self
    }
}
impl Real for f64 {
    fn to_f32(self) -> f32 {
        self as f32
    }
}

fn view<T: Real>(a: &[T], m: usize, n: usize) -> MatRef<'_, T> {
    MatRef::from_row_major_slice(a, m, n)
}

fn write<T: Real>(src: MatRef<'_, T>, out: &mut [T]) {
    let n = src.ncols();
    for i in 0..src.nrows() {
        for j in 0..n {
            out[i * n + j] = src[(i, j)];
        }
    }
}

/// Large matrices use the thread pool; small ones would only pay its overhead.
fn par(n: usize) -> Par {
    if n >= 192 { Par::rayon(0) } else { Par::Seq }
}

/// Sets `faer`'s parallelism for the decompositions that read it (only speed depends on it).
fn threads(n: usize) {
    faer::set_global_parallelism(par(n));
}

/// `A = Q R` with the reduced `Q` (`m × k`) and `R` (`k × n`), `k = min(m, n)`.
pub fn qr<T: Real>(a: &[T], m: usize, n: usize, q: &mut [T], r: &mut [T]) {
    #[cfg(all(feature = "accelerate", target_vendor = "apple"))]
    return lapack::qr(a, m, n, q, r);
    #[cfg(not(all(feature = "accelerate", target_vendor = "apple")))]
    qr_faer(a, m, n, q, r)
}

#[cfg_attr(all(feature = "accelerate", target_vendor = "apple"), allow(dead_code))]
fn qr_faer<T: Real>(a: &[T], m: usize, n: usize, q: &mut [T], r: &mut [T]) {
    threads(m.max(n));
    let k = m.min(n);
    let f = view(a, m, n).qr();
    let full_q = f.compute_thin_Q();
    write(full_q.as_ref().subcols(0, k), q);
    let rr = f.thin_R();
    // `thin_R` is `k × n` (upper triangular).
    for i in 0..k {
        for j in 0..n {
            r[i * n + j] = if j >= i { rr[(i, j)] } else { T::zero_impl() };
        }
    }
}

/// The singular values (descending) and, with `uv`, the full `U` (`m × m`) and `Vᵀ`
/// (`n × n`).
pub fn svd<T: Real>(
    a: &[T],
    m: usize,
    n: usize,
    uv: Option<(&mut [T], &mut [T])>,
    s: &mut [T],
) -> Result<(), String> {
    if m.min(n) == 0 {
        if let Some((u, vt)) = uv {
            identity(u, m, 1, T::zero_impl(), T::one_impl());
            identity(vt, n, 1, T::zero_impl(), T::one_impl());
        }
        return Ok(());
    }
    #[cfg(all(feature = "accelerate", target_vendor = "apple"))]
    return lapack::svd(a, m, n, uv, s);
    #[cfg(not(all(feature = "accelerate", target_vendor = "apple")))]
    svd_faer(a, m, n, uv, s)
}

#[cfg_attr(all(feature = "accelerate", target_vendor = "apple"), allow(dead_code))]
fn svd_faer<T: Real>(
    a: &[T],
    m: usize,
    n: usize,
    uv: Option<(&mut [T], &mut [T])>,
    s: &mut [T],
) -> Result<(), String> {
    use faer::diag::DiagMut;
    use faer::dyn_stack::{MemBuffer, MemStack};
    use faer::linalg::svd::{ComputeSvdVectors, SvdParams, svd, svd_scratch};
    use faer::{MatMut, Spec};

    // In faer 0.24.4 divide-and-conquer can turn a null singular value
    // into a spurious 1e-3. Use bidiagonal QR for consistent numerical rank.
    let mut params = Spec::<SvdParams, T>::default();
    params.recursion_threshold = usize::MAX;
    let par = par(m.max(n));
    let (u, v, vectors) = match uv {
        None => (None, None, ComputeSvdVectors::No),
        Some((u, vt)) => (
            Some(MatMut::from_row_major_slice_mut(u, m, m)),
            Some(MatMut::from_column_major_slice_mut(vt, n, n)),
            ComputeSvdVectors::Full,
        ),
    };
    let scratch = svd_scratch::<T>(m, n, vectors, vectors, par, params);
    svd(
        view(a, m, n),
        DiagMut::from_slice_mut(s),
        u,
        v,
        par,
        MemStack::new(&mut MemBuffer::new(scratch)),
        params,
    )
    .map_err(|e| format!("{e:?}"))
}

/// The eigenvalues (ascending) and, with `v`, the eigenvectors (columns) of the symmetric
/// matrix whose `upper` or lower triangle is given.
pub fn eigh<T: Real>(
    a: &[T],
    n: usize,
    upper: bool,
    w: &mut [T],
    v: Option<&mut [T]>,
) -> Result<(), String> {
    #[cfg(all(feature = "accelerate", target_vendor = "apple"))]
    return lapack::eigh(a, n, upper, w, v);
    #[cfg(not(all(feature = "accelerate", target_vendor = "apple")))]
    eigh_faer(a, n, upper, w, v)
}

#[cfg_attr(all(feature = "accelerate", target_vendor = "apple"), allow(dead_code))]
fn eigh_faer<T: Real>(
    a: &[T],
    n: usize,
    upper: bool,
    w: &mut [T],
    v: Option<&mut [T]>,
) -> Result<(), String> {
    threads(n);
    // Symmetrise from the triangle read (the other is ignored, as LAPACK's).
    let a = view(a, n, n);
    let sym = Mat::from_fn(n, n, |i, j| {
        let (r, c) = if (i <= j) == upper { (i, j) } else { (j, i) };
        a[(r, c)]
    });
    let side = if upper { Side::Upper } else { Side::Lower };
    match v {
        None => {
            let e = sym
                .self_adjoint_eigenvalues(side)
                .map_err(|e| format!("{e:?}"))?;
            w.copy_from_slice(&e);
        }
        Some(v) => {
            let f = sym.self_adjoint_eigen(side).map_err(|e| format!("{e:?}"))?;
            let d = f.S().column_vector();
            for (i, x) in w.iter_mut().enumerate() {
                *x = d[i];
            }
            write(f.U(), v);
        }
    }
    Ok(())
}

/// The eigenvalues and (with `v`) the unit-norm right eigenvectors of a general matrix, as
/// interleaved complex numbers (`re, im`).
pub fn eig<T: Real>(a: &[T], n: usize, w: &mut [T], v: Option<&mut [T]>) -> Result<(), String> {
    threads(n);
    let a = view(a, n, n);
    match v {
        None => {
            let e = a.eigenvalues().map_err(|e| format!("{e:?}"))?;
            for (i, z) in e.iter().enumerate() {
                w[2 * i] = z.re;
                w[2 * i + 1] = z.im;
            }
        }
        Some(v) => {
            let f = a.eigen().map_err(|e| format!("{e:?}"))?;
            let d = f.S().column_vector();
            for i in 0..n {
                w[2 * i] = d[i].re;
                w[2 * i + 1] = d[i].im;
            }
            let u = f.U();
            for i in 0..n {
                for j in 0..n {
                    v[2 * (i * n + j)] = u[(i, j)].re;
                    v[2 * (i * n + j) + 1] = u[(i, j)].im;
                }
            }
        }
    }
    Ok(())
}

/// Complex64 matrices: interleaved `re, im` pairs, row-major.
fn complex_view(a: &[f32], m: usize, n: usize) -> Mat<c32> {
    Mat::from_fn(m, n, |i, j| {
        let k = 2 * (i * n + j);
        c32::new(a[k], a[k + 1])
    })
}

fn write_complex(src: MatRef<'_, c32>, out: &mut [f32]) {
    let n = src.ncols();
    for i in 0..src.nrows() {
        for j in 0..n {
            let z = src[(i, j)];
            out[2 * (i * n + j)] = z.re;
            out[2 * (i * n + j) + 1] = z.im;
        }
    }
}

/// The `n × n` identity (elements of `width` reals): the singular vectors of an empty matrix.
fn identity<T: Copy>(out: &mut [T], n: usize, width: usize, zero: T, one: T) {
    out.fill(zero);
    for i in 0..n {
        out[(i * n + i) * width] = one;
    }
}

/// [`svd`] of a complex64 matrix: real singular values, and with `uv` the full `U` and
/// `Vᴴ` (complex).
pub fn svd_complex(
    a: &[f32],
    m: usize,
    n: usize,
    uv: Option<(&mut [f32], &mut [f32])>,
    s: &mut [f32],
) -> Result<(), String> {
    if m.min(n) == 0 {
        if let Some((u, vt)) = uv {
            identity(u, m, 2, 0.0, 1.0);
            identity(vt, n, 2, 0.0, 1.0);
        }
        return Ok(());
    }
    threads(m.max(n));
    let a = complex_view(a, m, n);
    match uv {
        None => s.copy_from_slice(&a.singular_values().map_err(|e| format!("{e:?}"))?),
        Some((u, vt)) => {
            let f = a.svd().map_err(|e| format!("{e:?}"))?;
            let d = f.S().column_vector();
            for (i, x) in s.iter_mut().enumerate() {
                *x = d[i].re;
            }
            write_complex(f.U(), u);
            write_complex(f.V().adjoint().to_owned().as_ref(), vt);
        }
    }
    Ok(())
}

/// [`eigh`] of a Hermitian complex64 matrix read from its `upper` or lower triangle: real
/// eigenvalues and complex eigenvectors.
pub fn eigh_complex(
    a: &[f32],
    n: usize,
    upper: bool,
    w: &mut [f32],
    v: Option<&mut [f32]>,
) -> Result<(), String> {
    threads(n);
    let a = complex_view(a, n, n);
    let h = Mat::from_fn(n, n, |i, j| match i.cmp(&j) {
        std::cmp::Ordering::Equal => c32::new(a[(i, i)].re, 0.0),
        o if (o == std::cmp::Ordering::Less) == upper => a[(i, j)],
        _ => a[(j, i)].conj(),
    });
    match v {
        None => w.copy_from_slice(
            &h.self_adjoint_eigenvalues(Side::Lower)
                .map_err(|e| format!("{e:?}"))?,
        ),
        Some(v) => {
            let f = h
                .self_adjoint_eigen(Side::Lower)
                .map_err(|e| format!("{e:?}"))?;
            let d = f.S().column_vector();
            for (i, x) in w.iter_mut().enumerate() {
                *x = d[i].re;
            }
            write_complex(f.U(), v);
        }
    }
    Ok(())
}

/// [`eig`] of a complex64 matrix, with interleaved complex outputs.
pub fn eig_complex(
    a: &[f32],
    n: usize,
    w: &mut [f32],
    v: Option<&mut [f32]>,
) -> Result<(), String> {
    threads(n);
    let a = complex_view(a, n, n);
    match v {
        None => {
            let e = a.eigenvalues().map_err(|e| format!("{e:?}"))?;
            for (i, z) in e.iter().enumerate() {
                w[2 * i] = z.re;
                w[2 * i + 1] = z.im;
            }
        }
        Some(v) => {
            let f = a.eigen().map_err(|e| format!("{e:?}"))?;
            let d = f.S().column_vector();
            for i in 0..n {
                w[2 * i] = d[i].re;
                w[2 * i + 1] = d[i].im;
            }
            write_complex(f.U(), v);
        }
    }
    Ok(())
}

/// The partial-pivoting LU factorisation of an `m × n` matrix: `lu` holds `L` (unit lower,
/// below the diagonal) and `U` of `P A`, and `rows[k]` is the row of `A` at row `k` of
/// `P A`.
pub fn lu<T: Real>(a: &[T], m: usize, n: usize, lu: &mut [T], rows: &mut [usize]) {
    #[cfg(all(feature = "accelerate", target_vendor = "apple"))]
    {
        let mut pivots = vec![0usize; m.min(n)];
        lapack::lu(a, m, n, lu, &mut pivots);
        // The row order from the swaps.
        for (i, r) in rows.iter_mut().enumerate() {
            *r = i;
        }
        for (j, &p) in pivots.iter().enumerate() {
            rows.swap(j, p);
        }
    }
    #[cfg(not(all(feature = "accelerate", target_vendor = "apple")))]
    lu_faer(a, m, n, lu, rows)
}

#[cfg_attr(all(feature = "accelerate", target_vendor = "apple"), allow(dead_code))]
fn lu_faer<T: Real>(a: &[T], m: usize, n: usize, lu: &mut [T], rows: &mut [usize]) {
    threads(m.max(n));
    let f = view(a, m, n).partial_piv_lu();
    let (l, u) = (f.L(), f.U());
    for i in 0..m {
        for j in 0..n {
            lu[i * n + j] = if j < i { l[(i, j)] } else { u[(i, j)] };
        }
    }
    let (forward, _) = f.P().arrays();
    rows.copy_from_slice(forward);
}

/// The Cholesky factor (`L` with `A = L Lᵀ`, or `U` with `A = Uᵀ U`) of a symmetric
/// positive-definite matrix, reading its lower (or `upper`) triangle.
pub fn cholesky<T: Real>(a: &[T], n: usize, upper: bool, out: &mut [T]) -> Result<(), String> {
    out.copy_from_slice(a);
    cholesky_in_place(out, n, upper)
}

/// [`cholesky`] in place: `a` holds the matrix and receives the factor.
pub fn cholesky_in_place<T: Real>(a: &mut [T], n: usize, upper: bool) -> Result<(), String> {
    #[cfg(all(feature = "accelerate", target_vendor = "apple"))]
    return lapack::cholesky_in_place(a, n, upper);
    #[cfg(not(all(feature = "accelerate", target_vendor = "apple")))]
    {
        let src = a.to_vec();
        cholesky_faer(&src, n, upper, a)
    }
}

#[cfg_attr(all(feature = "accelerate", target_vendor = "apple"), allow(dead_code))]
fn cholesky_faer<T: Real>(a: &[T], n: usize, upper: bool, out: &mut [T]) -> Result<(), String> {
    threads(n);
    let a = view(a, n, n);
    // Read the lower triangle: for `upper`, the transpose of the given upper triangle.
    let lower = Mat::from_fn(n, n, |i, j| {
        if j > i {
            T::zero_impl()
        } else if upper {
            a[(j, i)]
        } else {
            a[(i, j)]
        }
    });
    let f = lower
        .llt(Side::Lower)
        .map_err(|_| "the matrix is not positive definite".to_owned())?;
    let l = f.L();
    for i in 0..n {
        for j in 0..n {
            let (r, c) = if upper { (j, i) } else { (i, j) };
            out[i * n + j] = if c <= r { l[(r, c)] } else { T::zero_impl() };
        }
    }
    Ok(())
}

/// `A⁻¹` by partial-pivoting LU; an exactly singular matrix is an error.
pub fn inv<T: Real>(a: &[T], n: usize, out: &mut [T]) -> Result<(), String> {
    out.copy_from_slice(a);
    inv_in_place(out, n)
}

/// [`inv`] in place.
pub fn inv_in_place<T: Real>(a: &mut [T], n: usize) -> Result<(), String> {
    #[cfg(all(feature = "accelerate", target_vendor = "apple"))]
    return lapack::inv_in_place(a, n);
    #[cfg(not(all(feature = "accelerate", target_vendor = "apple")))]
    {
        let src = a.to_vec();
        inv_faer(&src, n, a)
    }
}

#[cfg_attr(all(feature = "accelerate", target_vendor = "apple"), allow(dead_code))]
fn inv_faer<T: Real>(a: &[T], n: usize, out: &mut [T]) -> Result<(), String> {
    threads(n);
    let f = view(a, n, n).partial_piv_lu();
    if (0..n).any(|i| f.U()[(i, i)] == T::zero_impl()) {
        return Err("the matrix is singular".into());
    }
    write(f.inverse().as_ref(), out);
    Ok(())
}

/// The inverse of the lower (or `upper`) triangle of `a`; a zero on the diagonal is an
/// error.
pub fn tri_inv<T: Real>(a: &[T], n: usize, upper: bool, out: &mut [T]) -> Result<(), String> {
    out.copy_from_slice(a);
    tri_inv_in_place(out, n, upper)
}

/// [`tri_inv`] in place.
pub fn tri_inv_in_place<T: Real>(a: &mut [T], n: usize, upper: bool) -> Result<(), String> {
    #[cfg(all(feature = "accelerate", target_vendor = "apple"))]
    return lapack::tri_inv_in_place(a, n, upper);
    #[cfg(not(all(feature = "accelerate", target_vendor = "apple")))]
    {
        if (0..n).any(|i| a[i * n + i] == T::zero_impl()) {
            return Err("the triangular matrix is singular".into());
        }
        let src = a.to_vec();
        tri_inv_faer(&src, n, upper, a);
        Ok(())
    }
}

#[cfg_attr(all(feature = "accelerate", target_vendor = "apple"), allow(dead_code))]
fn tri_inv_faer<T: Real>(a: &[T], n: usize, upper: bool, out: &mut [T]) {
    let a = view(a, n, n);
    let mut dst = Mat::<T>::zeros(n, n);
    if upper {
        faer::linalg::triangular_inverse::invert_upper_triangular(dst.as_mut(), a, par(n));
    } else {
        faer::linalg::triangular_inverse::invert_lower_triangular(dst.as_mut(), a, par(n));
    }
    for i in 0..n {
        for j in 0..n {
            let keep = if upper { j >= i } else { j <= i };
            out[i * n + j] = if keep { dst[(i, j)] } else { T::zero_impl() };
        }
    }
}

/// `X = A⁻¹ B` for a square `A` (`n × n`) and `B` (`n × k`).
pub fn solve<T: Real>(a: &[T], n: usize, b: &[T], k: usize, out: &mut [T]) {
    // Small systems are faster in `faer` (no transposes, no framework call).
    #[cfg(all(feature = "accelerate", target_vendor = "apple"))]
    if n >= 128 {
        return lapack::solve(a, n, b, k, out);
    }
    solve_faer(a, n, b, k, out)
}

fn solve_faer<T: Real>(a: &[T], n: usize, b: &[T], k: usize, out: &mut [T]) {
    threads(n);
    let x = view(a, n, n).partial_piv_lu().solve(view(b, n, k));
    write(x.as_ref(), out);
}

/// `X = A⁻¹ B` for the lower (or `upper`) triangle of `A`.
pub fn solve_triangular<T: Real>(a: &[T], n: usize, upper: bool, b: &[T], k: usize, out: &mut [T]) {
    let a = view(a, n, n);
    let mut x = view(b, n, k).to_owned();
    if upper {
        faer::linalg::triangular_solve::solve_upper_triangular_in_place(a, x.as_mut(), par(n));
    } else {
        faer::linalg::triangular_solve::solve_lower_triangular_in_place(a, x.as_mut(), par(n));
    }
    write(x.as_ref(), out);
}

/// Result of a single compact least-squares factorization.
pub struct LeastSquares {
    /// Number of singular values above the relative cutoff.
    pub rank: usize,
    /// Row-major minimum-norm solution.
    pub coefficients: Vec<f64>,
    /// Residual sums of squares, one per response.
    pub residuals: Vec<f64>,
    /// Singular values of the design in descending order.
    pub singular_values: Vec<f64>,
}

// A sum can be representable even when every individual square rounds
// to zero. Accumulate tiny terms in units of the smallest normal f64
// across both the QR tail and discarded singular directions.
#[derive(Default)]
struct ResidualSum {
    normal: f64,
    tiny: f64,
}

impl ResidualSum {
    fn add(&mut self, value: f64) {
        if value.abs() < f64::MIN_POSITIVE.sqrt() {
            self.tiny += (value * 2.0_f64.powi(511)).powi(2);
        } else {
            self.normal += value * value;
        }
    }

    fn finish(self) -> f64 {
        self.tiny.mul_add(f64::MIN_POSITIVE, self.normal)
    }
}

/// Least squares with column-major mutable inputs A (m×n) and B (m×k).
/// Both inputs are scratch and must be finite. Supply the largest absolute
/// design entry collected during packing as `max`.
pub fn lstsq(
    a: &mut [f64],
    b: &mut [f64],
    m: usize,
    n: usize,
    k: usize,
    rcond: f64,
    max: f64,
) -> Result<LeastSquares, String> {
    if m < n
        || n == 0
        || k == 0
        || m > i32::MAX as usize
        || k > i32::MAX as usize
        || m.checked_mul(n) != Some(a.len())
        || m.checked_mul(k) != Some(b.len())
    {
        return Err("invalid least squares dimensions".into());
    }
    if max == 0.0 {
        let residuals: Vec<f64> = b
            .chunks_exact(m)
            .map(|col| {
                let mut rss = ResidualSum::default();
                for &x in col {
                    rss.add(x);
                }
                rss.finish()
            })
            .collect();
        if residuals.iter().any(|r| !r.is_finite()) {
            return Err("nonfinite least squares residual".into());
        }
        return Ok(LeastSquares {
            rank: 0,
            coefficients: vec![0.0; n * k],
            residuals,
            singular_values: vec![0.0; n],
        });
    }
    // Scale extreme designs before QR. In particular, faer's pivoted QR
    // multiplies by a reciprocal norm that can overflow on subnormals.
    let scale = if !(1e-150..=1e150).contains(&max) {
        for x in a.iter_mut() {
            *x /= max;
        }
        max
    } else {
        1.0
    };
    // Keep reflector updates in range even when responses have very
    // different units. Exact powers of two preserve the significand.
    let mut scales = vec![1.0; k];
    for (column, factor) in b.chunks_exact_mut(m).zip(&mut scales) {
        let peak = column.iter().fold(0.0_f64, |v, x| v.max(x.abs()));
        // Preserve tiny fitted components when the largest value is
        // itself a residual with a representable square.
        if peak > f64::MAX.sqrt() {
            // Leave headroom for reflector updates without underflowing
            // residuals as small as 2^-553 (up to i32::MAX rows).
            *factor = 2.0_f64.powi(448);
        } else if peak > 0.0 && peak < 1e-150 {
            *factor = 2.0_f64.powi(-512);
        } else {
            continue;
        }
        for x in column {
            *x /= *factor;
        }
    }
    #[cfg(all(feature = "accelerate", target_vendor = "apple"))]
    let permutation = {
        lapack::qr_apply(a, b, m as i32, n as i32, k as i32)?;
        0..n
    };
    #[cfg(not(all(feature = "accelerate", target_vendor = "apple")))]
    let permutation = {
        let mut perm: Vec<usize> = (0..n).collect();
        qr_apply(a, b, m, n, k, &mut perm);
        perm.into_iter()
    };

    // Copy only the triangular factor, restoring the original column order
    // if the backend pivoted. The singular values of this n×n matrix are A's.
    let mut r = vec![0.0; n * n];
    for (j, col) in permutation.enumerate() {
        for i in 0..=j {
            r[i * n + col] = a[j * m + i];
        }
    }
    if r.iter().any(|x| !x.is_finite()) {
        return Err("QR overflow".into());
    }
    let mut s = vec![0.0; n];
    let mut u = vec![0.0; n * n];
    let mut vt = vec![0.0; n * n];
    svd(&r, n, n, Some((&mut u, &mut vt)), &mut s)?;
    let cutoff = rcond * s[0];
    let rank = s.partition_point(|&value| value > cutoff);
    let mut coefficients = vec![0.0; n * k];
    let mut residuals = vec![0.0; k];
    for (j, column) in b.chunks_exact(m).enumerate() {
        // Orthogonality splits RSS into the transformed tail and the
        // discarded singular directions. Avoid subtracting two large norms.
        let (head, tail) = column.split_at(n);
        let factor = scales[j];
        // For a large design, z / σ can overflow before we restore the
        // design units. Fold the downscaling into the divisor instead.
        // Leave factors below one until after projection to avoid making
        // an already large singular value overflow.
        let (divisor_scale, output_scale) = if scale > 1.0 {
            (scale / factor.max(1.0), factor.min(1.0))
        } else {
            (1.0, factor / scale)
        };
        let mut rss = ResidualSum::default();
        for &x in tail {
            rss.add(x * factor);
        }
        for i in 0..n {
            let z: f64 = head
                .iter()
                .zip(u[i..].iter().step_by(n))
                .map(|(x, y)| x * y)
                .sum();
            if i < rank {
                let weight = z / (s[i] * divisor_scale);
                for (out, v) in coefficients[j..].iter_mut().step_by(k).zip(&vt[i * n..]) {
                    *out += weight * v;
                }
            } else {
                rss.add(z * factor);
            }
        }
        residuals[j] = rss.finish();
        for x in coefficients[j..].iter_mut().step_by(k) {
            // Dividing by a subnormal scale can overflow its reciprocal.
            *x = if output_scale.is_normal() {
                *x * output_scale
            } else {
                *x * factor / scale
            };
        }
    }
    for value in &mut s {
        *value *= scale;
    }
    if coefficients
        .iter()
        .chain(&residuals)
        .chain(&s)
        .any(|x| !x.is_finite())
    {
        return Err("nonfinite least squares solution".into());
    }
    Ok(LeastSquares {
        rank,
        coefficients,
        residuals,
        singular_values: s,
    })
}

#[cfg(not(all(feature = "accelerate", target_vendor = "apple")))]
fn qr_apply(a: &mut [f64], b: &mut [f64], m: usize, n: usize, k: usize, perm: &mut [usize]) {
    use faer::dyn_stack::{MemBuffer, MemStack};
    use faer::linalg::{householder, qr::col_pivoting::factor};
    use faer::{Conj, MatMut};

    // The pivoted factorization avoids faer's unpivoted QR rank threshold.
    let mut a = MatMut::from_column_major_slice_mut(a, m, n);
    let b = MatMut::from_column_major_slice_mut(b, m, k);
    let par = par(n);
    let block = faer::linalg::qr::no_pivoting::factor::recommended_block_size::<f64>(m, n);
    let mut h = Mat::zeros(block, n);
    let mut inv = vec![0; n];
    let qr = factor::qr_in_place_scratch::<usize, f64>(m, n, block, par, Default::default());
    let apply =
        householder::apply_block_householder_sequence_transpose_on_the_left_in_place_scratch::<f64>(
            m, block, k,
        );
    let mut scratch = MemBuffer::new(qr.or(apply));
    factor::qr_in_place(
        a.as_mut(),
        h.as_mut(),
        perm,
        &mut inv,
        par,
        MemStack::new(&mut scratch),
        Default::default(),
    );
    householder::apply_block_householder_sequence_transpose_on_the_left_in_place_with_conj(
        a.as_ref(),
        h.as_ref(),
        Conj::No,
        b,
        par,
        MemStack::new(&mut scratch),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn matmul(a: &[f64], b: &[f64], m: usize, k: usize, n: usize) -> Vec<f64> {
        let mut c = vec![0.0; m * n];
        for i in 0..m {
            for j in 0..n {
                c[i * n + j] = (0..k).map(|p| a[i * k + p] * b[p * n + j]).sum();
            }
        }
        c
    }

    fn close(a: &[f64], b: &[f64]) {
        for (x, y) in a.iter().zip(b) {
            assert!((x - y).abs() < 1e-10, "{a:?} vs {b:?}");
        }
    }

    const A: [f64; 9] = [2.0, 1.0, 1.0, 4.0, 3.0, 3.0, 8.0, 7.0, 9.0];

    #[test]
    #[cfg_attr(
        miri,
        ignore = "faer's SIMD kernels call NEON intrinsics Miri cannot run"
    )]
    fn factorisations_reconstruct() {
        let (mut q, mut r) = (vec![0.0; 9], vec![0.0; 9]);
        qr(&A, 3, 3, &mut q, &mut r);
        close(&matmul(&q, &r, 3, 3, 3), &A);
        let (mut u, mut vt, mut s) = (vec![0.0; 9], vec![0.0; 9], vec![0.0; 3]);
        svd(&A, 3, 3, Some((&mut u, &mut vt)), &mut s).unwrap();
        let us: Vec<f64> = (0..9).map(|i| u[i] * s[i % 3]).collect();
        close(&matmul(&us, &vt, 3, 3, 3), &A);
        assert!(s[0] >= s[1] && s[1] >= s[2]);
        let (mut f, mut rows) = (vec![0.0; 9], vec![0; 3]);
        lu(&A, 3, 3, &mut f, &mut rows);
        assert_eq!(rows, [2, 0, 1]);
        let mut x = vec![0.0; 9];
        inv(&A, 3, &mut x).unwrap();
        close(
            &matmul(&A, &x, 3, 3, 3),
            &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        );
        let spd = [4.0, 2.0, 0.0, 2.0, 5.0, 1.0, 0.0, 1.0, 3.0];
        let mut l = vec![0.0; 9];
        cholesky(&spd, 3, false, &mut l).unwrap();
        let lt: Vec<f64> = (0..9).map(|i| l[(i % 3) * 3 + i / 3]).collect();
        close(&matmul(&l, &lt, 3, 3, 3), &spd);
        assert!(cholesky(&A, 3, false, &mut l).is_err());
        let (mut w, mut v) = (vec![0.0; 3], vec![0.0; 9]);
        eigh(&spd, 3, false, &mut w, Some(&mut v)).unwrap();
        assert!(w[0] <= w[1] && w[1] <= w[2]);
    }
}
