//! Products with affine-quantized weights, restored to `f32` a few output columns at a time.
//!
//! No call expands the whole matrix: a task decodes a tile of weights that stays in cache and
//! multiplies every row by it. Few-row products keep the fixed reduction of [`crate::few_rows`],
//! so a row has the same bits alone and in a batch; from [`GEMM_ROWS`] rows on, products that
//! need not be row-exact take the general GEMM.

use std::ops::Range;

use half::slice::HalfFloatSliceExt;
use half::{bf16, f16};

use crate::MatmulError;
use crate::few_rows::{self, COLUMNS, Columns, GROUP};

/// Rows from which a product that need not be row-exact takes the GEMM.
const GEMM_ROWS: usize = 4;

/// Columns decoded per GEMM call.
const GEMM_COLUMNS: usize = 32;

/// Scales or biases in the type the checkpoint stores.
#[derive(Debug, Clone, Copy)]
pub enum Factors<'a> {
    /// float32
    F32(&'a [f32]),
    /// float16
    F16(&'a [f16]),
    /// bfloat16
    BF16(&'a [bf16]),
}

impl Factors<'_> {
    /// The number of values.
    #[must_use]
    pub const fn len(&self) -> usize {
        match self {
            Self::F32(v) => v.len(),
            Self::F16(v) => v.len(),
            Self::BF16(v) => v.len(),
        }
    }

    /// Whether there are none.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The values in `range`.
    ///
    /// # Panics
    ///
    /// If `range` reaches past the end.
    #[must_use]
    pub fn slice(&self, range: Range<usize>) -> Self {
        match self {
            Self::F32(v) => Self::F32(&v[range]),
            Self::F16(v) => Self::F16(&v[range]),
            Self::BF16(v) => Self::BF16(&v[range]),
        }
    }

    /// The values in `range` as `f32`, in `scratch` when they need converting.
    fn widen<'b>(&'b self, range: Range<usize>, scratch: &'b mut Vec<f32>) -> &'b [f32] {
        match self {
            Self::F32(v) => return &v[range],
            Self::F16(v) => {
                scratch.resize(range.len(), 0.0);
                v[range].convert_to_f32_slice(scratch);
            }
            Self::BF16(v) => {
                scratch.clear();
                scratch.extend(v[range].iter().map(|v| v.to_f32()));
            }
        }
        scratch
    }
}

/// Affine weights `[n, k]`: `scale · code + bias` with one scale and bias per `group_size`
/// consecutive codes of a row. Codes are packed from the low bits up, as MLX stores them.
#[derive(Debug, Clone, Copy)]
pub struct Affine<'a> {
    /// The packed codes, `k · bits / 8` bytes per row.
    pub codes: &'a [u8],
    /// `k / group_size` scales per row.
    pub scales: Factors<'a>,
    /// `k / group_size` biases per row.
    pub biases: Factors<'a>,
    /// Codes per scale, a multiple of 8.
    pub group_size: usize,
    /// Bits per code: 1 to 6, or 8.
    pub bits: usize,
}

impl Affine<'_> {
    /// Rows `first..` of the weights into `out` (`k` values per row).
    #[inline(always)]
    fn decode(&self, first: usize, k: usize, scratch: &mut [Vec<f32>; 2], out: &mut [f32]) {
        let per_row = k / self.group_size;
        let groups = first * per_row..(first + out.len() / k) * per_row;
        let [scales, biases] = scratch;
        let factors = (
            self.scales.widen(groups.clone(), scales),
            self.biases.widen(groups, biases),
        );
        match self.bits {
            1 => self.decode_bits::<1>(first, k, factors, out),
            2 => self.decode_bits::<2>(first, k, factors, out),
            3 => self.decode_bits::<3>(first, k, factors, out),
            4 => self.decode_bits::<4>(first, k, factors, out),
            5 => self.decode_bits::<5>(first, k, factors, out),
            6 => self.decode_bits::<6>(first, k, factors, out),
            _ => self.decode_bits::<8>(first, k, factors, out),
        }
    }

    #[inline(always)]
    fn decode_bits<const BITS: usize>(
        &self,
        first: usize,
        k: usize,
        (scales, biases): (&[f32], &[f32]),
        out: &mut [f32],
    ) {
        let codes = self.codes[first * (k / 8 * BITS)..].chunks_exact(self.group_size / 8 * BITS);
        let factors = scales.iter().zip(biases);
        for ((group, codes), (&scale, &bias)) in out
            .chunks_exact_mut(self.group_size)
            .zip(codes)
            .zip(factors)
        {
            // 64 codes at a time: unpacked to bytes, then converted, each loop vectorisable.
            for (out, codes) in group.chunks_mut(64).zip(codes.chunks(8 * BITS)) {
                let mut bytes = [0u8; 64];
                unpack::<BITS>(codes, &mut bytes);
                for (o, &c) in out.iter_mut().zip(&bytes) {
                    *o = scale * f32::from(c) + bias;
                }
            }
        }
    }
}

/// Eight codes from every `BITS` bytes.
#[inline(always)]
fn unpack<const BITS: usize>(codes: &[u8], out: &mut [u8; 64]) {
    match BITS {
        8 => out[..codes.len()].copy_from_slice(codes),
        4 => {
            for (o, &c) in out.as_chunks_mut::<2>().0.iter_mut().zip(codes) {
                *o = [c & 15, c >> 4];
            }
        }
        2 => {
            for (o, &c) in out.as_chunks_mut::<4>().0.iter_mut().zip(codes) {
                *o = [c & 3, (c >> 2) & 3, (c >> 4) & 3, c >> 6];
            }
        }
        _ => {
            for (o, c) in out
                .as_chunks_mut::<8>()
                .0
                .iter_mut()
                .zip(codes.as_chunks::<BITS>().0)
            {
                let mut word = [0; 8];
                word[..BITS].copy_from_slice(c);
                let word = u64::from_le_bytes(word);
                *o = std::array::from_fn(|i| (word >> (i * BITS)) as u8 & ((1 << BITS) - 1));
            }
        }
    }
}

struct Product<'a> {
    m: usize,
    k: usize,
    x: &'a [f32],
    w: Affine<'a>,
    gemm: bool,
}

impl Columns for Product<'_> {
    #[inline(always)]
    fn fill(&self, j0: usize, out: &mut [f32]) {
        let (m, k) = (self.m, self.k);
        let step = if self.gemm { GEMM_COLUMNS } else { GROUP };
        let mut tile = vec![0.0; step.min(out.len() / m) * k];
        let mut scratch = [Vec::new(), Vec::new()];
        for (c, out) in out.chunks_mut(step * m).enumerate() {
            let tile = &mut tile[..out.len() / m * k];
            self.w.decode(j0 + c * step, k, &mut scratch, tile);
            #[cfg(not(miri))]
            if self.gemm {
                crate::matmul::gemm_columns(m, k, self.x, tile, out);
                continue;
            }
            few_rows::along_k(m, k, self.x, 0, out, &|j| &tile[j * k..][..k]);
        }
    }
}

/// `out (row-major m × n) = x · wᵀ` for contiguous rows `x` (`m × k`) and weights `w`
/// (`n × k`). With `row_exact` every row has the bits of its one-row product.
///
/// # Errors
///
/// [`MatmulError`] if the sizes overflow or do not match the slices, or the format is not one
/// [`Affine`] describes; nothing is written then.
pub fn affine_matmul(
    (m, n, k): (usize, usize, usize),
    x: &[f32],
    w: Affine<'_>,
    row_exact: bool,
    out: &mut [f32],
) -> Result<(), MatmulError> {
    let size = |a: usize, b: usize| a.checked_mul(b).ok_or(MatmulError::Overflow);
    if out.len() != size(m, n)? {
        return Err(MatmulError::OutputLength);
    }
    if !matches!(w.bits, 1..=6 | 8)
        || w.group_size == 0
        || !w.group_size.is_multiple_of(8)
        || !k.is_multiple_of(w.group_size)
        || x.len() != size(m, k)?
        || w.scales.len() != size(n, k / w.group_size)?
        || w.biases.len() != w.scales.len()
        || w.codes.len() != size(n, size(k / 8, w.bits)?)?
    {
        return Err(MatmulError::OutOfBounds);
    }
    if out.is_empty() {
        return Ok(());
    }
    if k == 0 {
        out.fill(0.0);
        return Ok(());
    }
    let gemm = cfg!(not(miri)) && !row_exact && m >= GEMM_ROWS;
    let parallel = size(n, k)? >= 1 << 16;
    let product = Product { m, k, x, w, gemm };
    // Column by column (`t[j · m + i]`), as the few-row kernels write; one row needs no copy.
    if m == 1 {
        few_rows::run(out, m, parallel, &product);
        return Ok(());
    }
    let mut t = vec![0.0; m * n];
    few_rows::run(&mut t, m, parallel, &product);
    // Blocks of columns, so neither side strides through memory for long.
    for (b, block) in t.chunks(COLUMNS * m).enumerate() {
        for (i, row) in out.chunks_exact_mut(n).enumerate() {
            for (o, column) in row[b * COLUMNS..].iter_mut().zip(block.chunks_exact(m)) {
                *o = column[i];
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Case {
        codes: Vec<u8>,
        scales: Vec<f32>,
        biases: Vec<f32>,
        dense: Vec<f32>,
    }

    /// Weights with their dense values from a bit-by-bit reference decoder.
    fn case(n: usize, k: usize, group_size: usize, bits: usize) -> Case {
        let codes: Vec<u8> = (0..n * k / 8 * bits)
            .map(|i| ((i as u32).wrapping_mul(2_654_435_761) >> 21) as u8)
            .collect();
        let groups = n * k / group_size;
        let scales: Vec<f32> = (0..groups).map(|g| 0.01 + (g % 7) as f32 * 0.003).collect();
        let biases: Vec<f32> = (0..groups).map(|g| (g % 5) as f32 * 0.02 - 0.07).collect();
        let dense = (0..n * k)
            .map(|i| {
                let code = (0..bits)
                    .map(|b| i * bits + b)
                    .enumerate()
                    .map(|(b, at)| u32::from(codes[at / 8] >> (at % 8) & 1) << b)
                    .sum::<u32>();
                scales[i / group_size] * code as f32 + biases[i / group_size]
            })
            .collect();
        Case {
            codes,
            scales,
            biases,
            dense,
        }
    }

    fn rows(m: usize, k: usize) -> Vec<f32> {
        (0..m * k).map(|i| (i as f32 * 0.618).sin()).collect()
    }

    #[test]
    fn every_format_equals_the_dense_product() {
        let bits: &[usize] = if cfg!(miri) {
            &[3, 4]
        } else {
            &[1, 2, 3, 4, 5, 6, 8]
        };
        for &bits in bits {
            for group_size in [32, 64, 128] {
                let (n, k) = if cfg!(miri) { (5, 128) } else { (69, 256) };
                let c = case(n, k, group_size, bits);
                let w = Affine {
                    codes: &c.codes,
                    scales: Factors::F32(&c.scales),
                    biases: Factors::F32(&c.biases),
                    group_size,
                    bits,
                };
                let ms: &[usize] = if cfg!(miri) {
                    &[1, 2]
                } else {
                    &[1, 2, 3, 4, 8, 9, 17, 33]
                };
                for &m in ms {
                    let x = rows(m, k);
                    let mut exact = vec![f32::NAN; m * n];
                    affine_matmul((m, n, k), &x, w, true, &mut exact).unwrap();
                    let mut fast = vec![f32::NAN; m * n];
                    affine_matmul((m, n, k), &x, w, false, &mut fast).unwrap();
                    for i in 0..m {
                        let mut one = vec![f32::NAN; n];
                        let row = &x[i * k..][..k];
                        affine_matmul((1, n, k), row, w, false, &mut one).unwrap();
                        assert_eq!(one, exact[i * n..][..n], "bits {bits} m {m} row {i}");
                        for j in 0..n {
                            // The documented reduction, one scalar at a time.
                            let mut s = [0.0f32; 8];
                            for (p, (&a, &b)) in row.iter().zip(&c.dense[j * k..]).enumerate() {
                                s[p % 8] = a.mul_add(b, s[p % 8]);
                            }
                            let sum =
                                ((s[0] + s[4]) + (s[2] + s[6])) + ((s[1] + s[5]) + (s[3] + s[7]));
                            assert_eq!(one[j].to_bits(), sum.to_bits(), "bits {bits} column {j}");
                            let want: f64 = row
                                .iter()
                                .zip(&c.dense[j * k..][..k])
                                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                                .sum();
                            for got in [exact[i * n + j], fast[i * n + j]] {
                                assert!(
                                    (f64::from(got) - want).abs() < 1e-4,
                                    "bits {bits} group {group_size} m {m}: {got} vs {want}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    #[cfg_attr(miri, ignore = "half converts f16 with inline assembly")]
    fn half_precision_factors_equal_their_float32_values() {
        let (m, n, k) = (2, 6, 128);
        let c = case(n, k, 64, 4);
        let x = rows(m, k);
        let product = |scales: Factors<'_>, biases: Factors<'_>| {
            let mut out = vec![f32::NAN; m * n];
            let w = Affine {
                codes: &c.codes,
                scales,
                biases,
                group_size: 64,
                bits: 4,
            };
            affine_matmul((m, n, k), &x, w, true, &mut out).unwrap();
            out
        };
        let f16s = |v: &[f32]| v.iter().map(|&v| f16::from_f32(v)).collect::<Vec<_>>();
        let bf16s = |v: &[f32]| v.iter().map(|&v| bf16::from_f32(v)).collect::<Vec<_>>();
        let (s, b) = (f16s(&c.scales), bf16s(&c.biases));
        let wide = (
            s.iter().map(|v| v.to_f32()).collect::<Vec<_>>(),
            b.iter().map(|v| v.to_f32()).collect::<Vec<_>>(),
        );
        assert_eq!(
            product(Factors::F16(&s), Factors::BF16(&b)),
            product(Factors::F32(&wide.0), Factors::F32(&wide.1))
        );
    }

    #[test]
    fn mismatched_sizes_leave_the_output_untouched() {
        let c = case(2, 64, 64, 4);
        let full = Affine {
            codes: &c.codes[..],
            scales: Factors::F32(&c.scales),
            biases: Factors::F32(&c.biases),
            group_size: 64,
            bits: 4,
        };
        let bad = [
            Affine {
                codes: &c.codes[..63],
                ..full
            },
            Affine {
                scales: Factors::F32(&c.scales[..1]),
                ..full
            },
            Affine {
                biases: Factors::F32(&c.biases[..1]),
                ..full
            },
            Affine {
                group_size: 0,
                ..full
            },
            Affine {
                group_size: 12,
                ..full
            },
            Affine { bits: 7, ..full },
        ];
        let mut out = [42.0; 2];
        for w in bad {
            assert!(affine_matmul((1, 2, 64), &[1.0; 64], w, false, &mut out).is_err());
        }
        assert!(affine_matmul((1, 2, 64), &[1.0; 63], full, false, &mut out).is_err());
        assert!(affine_matmul((1, 3, 64), &[1.0; 64], full, false, &mut out).is_err());
        assert_eq!(out, [42.0; 2]);
    }
}
