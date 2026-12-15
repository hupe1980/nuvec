use crate::buffer::Buffer;
use crate::{Array, DType, Error, Result};

/// Rank selection and failure policy for [`lstsq`].
#[derive(Clone, Copy, Debug, Default)]
pub struct LeastSquaresOptions {
    /// Relative singular-value cutoff in `[0, 1]`. The default is
    /// `max(m, n) * f64::EPSILON`, as in [`super::pinv`].
    pub rcond: Option<f64>,
    /// Reject a fit with rank below the column count. By default, return the
    /// minimum-norm solution in the retained singular subspace.
    pub require_full_rank: bool,
}

/// A fit from [`lstsq`].
#[derive(Clone, Debug)]
pub struct LeastSquares {
    /// Fitted coefficients, shape `[n]` for a vector or `[n, k]` for `k` responses.
    pub coefficients: Array,
    /// Number of singular values strictly greater than `rcond * largest_singular_value`.
    pub rank: usize,
    /// All `n` singular values of the design, largest first, including discarded values.
    pub singular_values: Array,
    /// Sum of squared residuals per response, shape `[1]` or `[k]`, even at deficient rank.
    pub residuals: Array,
}

impl LeastSquares {
    /// Whether all design columns are identified at the chosen cutoff.
    /// Uses shape metadata only, without reading the arrays back.
    pub fn is_full_rank(&self) -> bool {
        self.rank == self.singular_values.size()
    }
}

/// Fit `a @ x ≈ b` by least squares. Both inputs must be finite float64 arrays.
/// The design `a` has shape `[m, n]` with `m >= n > 0`, and `b` has shape
/// `[m]` or `[m, k]` with `k > 0`. One factorization serves all responses.
///
/// This eager CPU operation evaluates the inputs and rejects tracers. It applies
/// QR reflectors directly to `b` and determines rank from the singular values of
/// the small triangular factor. See [`LeastSquaresOptions`] for the rank policy.
///
/// ```
/// use nuvec_core::{Array, linalg};
/// let a = Array::from_slice(&[1.0f64, 0.0, 1.0, 1.0, 1.0, 2.0], [3, 2]);
/// let y = Array::from([1.0f64, 3.0, 5.0]);
/// let fit = linalg::lstsq(&a, &y, linalg::LeastSquaresOptions {
///     require_full_rank: true, ..Default::default()
/// })?;
/// assert_eq!(fit.rank, 2);
/// assert!(fit.is_full_rank());
/// assert!((fit.coefficients.to_vec::<f64>()?[1] - 2.0).abs() < 1e-12);
/// assert!(fit.residuals.item::<f64>()? < 1e-24);
/// # Ok::<_, nuvec_core::Error>(())
/// ```
pub fn lstsq(a: &Array, b: &Array, options: LeastSquaresOptions) -> Result<LeastSquares> {
    solve(a, b, None, options)
}

/// Fit with one finite, nonnegative float64 weight per row, at least one positive.
/// Minimizes the sum of weight times squared error for each response. The rank
/// and singular values describe the design scaled by the square roots of the
/// weights. Zero-weight rows still count toward the default cutoff and must
/// contain finite inputs. All other policies follow [`lstsq`].
pub fn weighted_lstsq(
    a: &Array,
    b: &Array,
    weights: &Array,
    options: LeastSquaresOptions,
) -> Result<LeastSquares> {
    solve(a, b, Some(weights), options)
}

fn solve(
    a: &Array,
    b: &Array,
    weights: Option<&Array>,
    options: LeastSquaresOptions,
) -> Result<LeastSquares> {
    for input in [a, b].into_iter().chain(weights) {
        if let Some(err) = input.error() {
            return Err(err.clone());
        }
        if crate::graph::is_tracer(input) {
            return Err(invalid("cannot fit traced inputs"));
        }
        if input.dtype() != DType::F64 {
            return Err(invalid("all inputs must be float64"));
        }
    }
    let &[m, n] = a.dims() else {
        return Err(invalid("expected a matrix [m, n]"));
    };
    if m < n || n == 0 {
        return Err(invalid("expected m >= n > 0"));
    }
    let k = match *b.dims() {
        [rows] if rows == m => 1,
        [rows, cols] if rows == m && cols > 0 => cols,
        _ => return Err(invalid("expected b shaped [m] or [m, k] with k > 0")),
    };
    let rcond = options.rcond.unwrap_or(m as f64 * f64::EPSILON);
    if !(0.0..=1.0).contains(&rcond) {
        return Err(invalid("rcond must be in [0, 1]"));
    }

    let scales = if let Some(w) = weights {
        if w.dims() != [m] {
            return Err(invalid("expected weights shaped [m]"));
        }
        let mut scales = w.to_vec::<f64>()?;
        let mut positive = false;
        for x in &mut scales {
            if !x.is_finite() || *x < 0.0 {
                return Err(invalid("weights must be finite and nonnegative"));
            }
            positive |= *x > 0.0;
            *x = x.sqrt();
        }
        if !positive {
            return Err(invalid("at least one weight must be positive"));
        }
        Some(scales)
    } else {
        None
    };
    let (mut design, max) = pack(a, scales.as_deref())?;
    let (mut response, _) = pack(b, scales.as_deref())?;
    let fit = nuvec_cpu::linalg::lstsq(
        design.typed_mut::<f64>(),
        response.typed_mut::<f64>(),
        m,
        n,
        k,
        rcond,
        max,
    )
    .map_err(|e| Error::Backend(format!("linalg::lstsq: {e}")))?;
    let rank = fit.rank;
    if options.require_full_rank && rank < n {
        return Err(invalid(format!(
            "numerical rank {rank} is below {n} columns"
        )));
    }
    let shape = [n, k];
    Ok(LeastSquares {
        coefficients: crate::creation::from_data(&fit.coefficients, &shape[..b.ndim()])?,
        rank,
        singular_values: crate::creation::from_data(&fit.singular_values, &[n])?,
        residuals: crate::creation::from_data(&fit.residuals, &[k])?,
    })
}

fn invalid(message: impl std::fmt::Display) -> Error {
    Error::InvalidArgument(format!("linalg::lstsq: {message}"))
}

// Gather strided inputs straight into mutable column-major workspaces. Visit a
// strip of rows at a time so neighboring columns reuse cache lines on tall inputs.
fn pack(input: &Array, scales: Option<&[f64]>) -> Result<(Buffer, f64)> {
    input.eval()?;
    let data = input.data().ok_or(Error::Released)?;
    let src = data.buffer.typed::<f64>();
    let rows = input.dims()[0];
    let row_stride = input.strides()[0];
    let col_stride = input.strides().get(1).copied().unwrap_or(0);
    let bytes = crate::shape::checked_nbytes(input.dims(), size_of::<f64>())?;
    let mut packed = Buffer::try_alloc(bytes)?;
    let dst = packed.typed_mut::<f64>();
    // Absolute IEEE magnitudes sort as unsigned bits, with infinities
    // and every NaN above finite numbers. Track both in the gather pass.
    let mut max_bits = 0;
    for start in (0..rows).step_by(128) {
        let end = (start + 128).min(rows);
        for (j, col) in dst.chunks_exact_mut(rows).enumerate() {
            let base = data.offset + j as isize * col_stride;
            for (i, out) in (start..end).zip(&mut col[start..end]) {
                let value = src[(base + i as isize * row_stride) as usize];
                let value = match scales {
                    Some(s) => value * s[i],
                    None => value,
                };
                max_bits = max_bits.max(value.abs().to_bits());
                *out = value;
            }
        }
    }
    let max = f64::from_bits(max_bits);
    if !max.is_finite() {
        return Err(invalid("inputs must be finite"));
    }
    Ok((packed, max))
}
