//! Primitives without a kernel of their own on CUDA, as graphs of ordinary operations. Each has
//! the values of the CPU's kernel.

use std::borrow::Borrow;

use crate::fp8::{E2M1_MAX, E4M3_MAX};
use crate::ops::imp::{
    self as ops, abs, add, astype, broadcast_to, divide, equal, expand_dims, less, max, maximum,
    min, minimum, multiply, negative, reshape, subtract, sum, transpose, where_,
};
use crate::primitive::BinaryOp;
use crate::{Array, DType, Error, Quant, QuantMode, Result};

/// The smallest normal float32: smaller magnitudes count as zero, as on Apple GPUs.
const NORMAL: f32 = f32::MIN_POSITIVE;

fn to_isize(dims: &[usize]) -> Vec<isize> {
    dims.iter().map(|&d| d as isize).collect()
}

/// `x`'s last axis in groups of `size`: `[..., n / size, size]`.
fn grouped(x: &Array, size: usize) -> Result<Array> {
    let mut shape = to_isize(x.dims());
    let n = shape.pop().expect("at least one axis");
    shape.extend([n / size as isize, size as isize]);
    reshape(x, &shape)
}

/// The last two axes of `x` as one.
fn joined(x: &Array) -> Result<Array> {
    let mut shape = to_isize(x.dims());
    let last = shape.pop().expect("two axes");
    *shape.last_mut().expect("two axes") *= last;
    reshape(x, &shape)
}

fn view(x: &Array, dtype: DType) -> Result<Array> {
    crate::IntoResult::into_result(x.view(dtype))
}

fn word(v: u32) -> Array {
    Array::from(v)
}

fn bitwise_and(a: impl Borrow<Array>, b: impl Borrow<Array>) -> Result<Array> {
    ops::binary(BinaryOp::BitwiseAnd, a.borrow(), b.borrow())
}

fn bitwise_or(a: impl Borrow<Array>, b: impl Borrow<Array>) -> Result<Array> {
    ops::binary(BinaryOp::BitwiseOr, a.borrow(), b.borrow())
}

fn bitwise_xor(a: impl Borrow<Array>, b: impl Borrow<Array>) -> Result<Array> {
    ops::binary(BinaryOp::BitwiseXor, a.borrow(), b.borrow())
}

fn left_shift(a: impl Borrow<Array>, b: impl Borrow<Array>) -> Result<Array> {
    ops::binary(BinaryOp::LeftShift, a.borrow(), b.borrow())
}

fn right_shift(a: impl Borrow<Array>, b: impl Borrow<Array>) -> Result<Array> {
    ops::binary(BinaryOp::RightShift, a.borrow(), b.borrow())
}

/// `x` without subnormal numbers.
fn flushed(x: &Array) -> Result<Array> {
    where_(less(&abs(x)?, NORMAL)?, multiply(x, 0.0)?, x)
}

/// Floats as E4M3 bytes, see [`crate::fp8::e4m3_from_f32`].
pub(crate) fn to_fp8(x: &Array) -> Result<Array> {
    const DENORM: u32 = 141 << 23;
    let x = astype(x, DType::F32)?;
    let bits = view(&x, DType::U32)?;
    let sign = bitwise_and(&bits, word(0x8000_0000))?;
    let bits = bitwise_xor(&bits, &sign)?;
    let shifted = |b: &Array, by: u32| right_shift(b, word(by));
    let low = add(&view(&bits, DType::F32)?, f32::from_bits(DENORM))?;
    let low = subtract(&view(&low, DType::U32)?, word(DENORM))?;
    let odd = bitwise_and(&shifted(&bits, 20)?, word(1))?;
    let bias = (7u32.wrapping_sub(127) << 23).wrapping_add(0x7_FFFF);
    let high = shifted(&add(&add(&bits, word(bias))?, &odd)?, 20)?;
    let code = where_(less(&bits, word(121 << 23))?, &low, &high)?;
    let code = where_(less(&bits, word(543 << 21))?, &code, word(0x7E))?;
    let nan = less(word(f32::INFINITY.to_bits()), &bits)?;
    let code = where_(&nan, word(0x7F), &code)?;
    let code = bitwise_or(&code, shifted(&sign, 24)?)?;
    astype(&code, DType::U8)
}

/// The values `table` of the codes `codes`.
fn looked_up(codes: &Array, table: &[f32]) -> Result<Array> {
    let table = Array::from_slice(table, [table.len()]);
    crate::indexing::take(&table, &astype(codes, DType::U32)?, Some(0))
}

/// E4M3 bytes as floats.
pub(crate) fn from_fp8(x: &Array, dtype: DType) -> Result<Array> {
    let table: Vec<f32> = (0..=255).map(crate::fp8::e4m3_to_f32).collect();
    astype(&looked_up(x, &table)?, dtype)
}

/// The start of each group's rows among sorted indices.
pub(crate) fn sorted_offsets(x: &Array, groups: usize) -> Result<Array> {
    let ids = ops::arange(0.0, groups as f64, 1.0, DType::U32)?;
    let below = less(&expand_dims(x, -2)?, &expand_dims(&ids, -1)?)?;
    sum(&astype(&below, DType::I32)?, &[-1], false)
}

/// Codes (uint32, one per value) packed `bits` each, low bits first.
fn packed(codes: &Array, bits: usize) -> Result<Array> {
    // Every 32 values fill `bits` words.
    let parts = grouped(codes, 32)?;
    let filled = |w: usize| -> Result<Array> {
        let mut all: Option<Array> = None;
        for i in 0..32 {
            let at = (i * bits) as isize - (w * 32) as isize;
            if at <= -(bits as isize) || at >= 32 {
                continue;
            }
            let code = crate::indexing::take(&parts, &Array::from(i as i32), Some(-1))?;
            let by = Array::from(at.unsigned_abs() as u32);
            let part = match at < 0 {
                true => right_shift(&code, &by),
                false => left_shift(&code, &by),
            }?;
            all = Some(match all {
                Some(a) => bitwise_or(&a, &part)?,
                None => part,
            });
        }
        Ok(all.expect("every word holds codes"))
    };
    let words = (0..bits).map(filled).collect::<Result<Vec<_>>>()?;
    joined(&crate::indexing::stack(&words, -1)?)
}

/// The packed codes, the scales and (affine) the biases of `inputs`: the weights and an
/// optional global scale.
pub(crate) fn quantize(inputs: &[Array], quant: Quant) -> Result<Vec<Array>> {
    let (group, bits) = quant.checked("quantize")?;
    let w = grouped(&astype(&inputs[0], DType::F32)?, group)?;
    if quant.mode != QuantMode::Affine {
        return float_quantize(&w, inputs.get(1), quant);
    }
    let dtype = inputs[0].dtype();
    let bins = ((1u32 << bits) - 1) as f32;
    let (lo, hi) = (min(&w, &[-1], true)?, max(&w, &[-1], true)?);
    let range = subtract(&hi, &lo)?;
    let (scale, bias) = if bits == 1 {
        (maximum(&range, 1e-7f32)?, lo)
    } else {
        let wide = less(&abs(&hi)?, &abs(&lo)?)?;
        let scale = maximum(&divide(&range, bins)?, 1e-7f32)?;
        let scale = where_(&wide, &scale, negative(&scale)?)?;
        let edge = where_(&wide, &lo, &hi)?;
        let steps = ops::round(&divide(&edge, &scale)?)?;
        let none = equal(&steps, 0.0)?;
        let exact = divide(&edge, &steps)?;
        (
            where_(&none, &scale, &exact)?,
            where_(&none, 0.0f32, &edge)?,
        )
    };
    let codes = ops::round(&divide(&subtract(&w, &bias)?, &scale)?)?;
    let codes = minimum(&maximum(&codes, 0.0f32)?, bins)?;
    let codes = joined(&astype(&codes, DType::U32)?)?;
    Ok(vec![
        packed(&codes, bits)?,
        astype(&joined(&scale)?, dtype)?,
        astype(&joined(&bias)?, dtype)?,
    ])
}

/// The E8M0 code (uint32) of the least power of two at or above `x`, which has no sign and is
/// not subnormal.
fn power_of_two(x: &Array) -> Result<Array> {
    let bits = view(x, DType::U32)?;
    let exponent = right_shift(&bits, word(23))?;
    let above = ops::not_equal(bitwise_and(&bits, word(0x7F_FFFF))?, word(0))?;
    let code = minimum(add(&exponent, astype(&above, DType::U32)?)?, word(0xFE))?;
    where_(
        less(&bits, word(f32::INFINITY.to_bits()))?,
        &code,
        word(0xFF),
    )
}

/// The value of E8M0 codes.
fn e8m0(code: &Array) -> Result<Array> {
    let table: Vec<f32> = (0..=255).map(crate::fp8::e8m0_to_f32).collect();
    looked_up(code, &table)
}

/// E2M1 codes (uint32) of floats.
fn e2m1(x: &Array) -> Result<Array> {
    let a = abs(x)?;
    let mut code = word(0);
    // The least magnitude of each code; a tie goes to the even one.
    let bounds = [0.25f32, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0];
    for (i, &bound) in bounds.iter().enumerate() {
        let above = match i % 2 {
            0 => less(bound, &a)?,
            _ => ops::greater_equal(&a, bound)?,
        };
        code = add(&code, astype(&above, DType::U32)?)?;
    }
    let sign = right_shift(view(x, DType::U32)?, word(31))?;
    let sign = left_shift(&sign, word(3))?;
    let code = bitwise_or(&code, &sign)?;
    where_(&equal(x, x)?, &code, word(7))
}

fn float_quantize(w: &Array, global: Option<&Array>, quant: Quant) -> Result<Vec<Array>> {
    let four = quant.mode != QuantMode::Mxfp8;
    let w = flushed(w)?;
    let largest = max(&abs(&w)?, &[-1], true)?;
    let limit = if four { E2M1_MAX } else { E4M3_MAX };
    let mut scale = flushed(&divide(&largest, limit)?)?;
    let encoded = match global {
        Some(g) => {
            let g = reshape(&astype(g, DType::F32)?, &[])?;
            Some(flushed(&divide(E4M3_MAX * E2M1_MAX, &g)?)?)
        }
        None => None,
    };
    if let Some(e) = &encoded {
        scale = flushed(&multiply(&scale, e)?)?;
    }
    let (code, decoded) = if quant.mode != QuantMode::Nvfp4 && encoded.is_none() {
        let code = power_of_two(&scale)?;
        let value = e8m0(&code)?;
        (astype(&code, DType::U8)?, value)
    } else {
        let code = to_fp8(&scale)?;
        let value = from_fp8(&code, DType::F32)?;
        (code, value)
    };
    let decoded = flushed(&decoded)?;
    let one = Array::from(1.0f32);
    let inverse = flushed(&divide(encoded.as_ref().unwrap_or(&one), &decoded)?)?;
    let inverse = where_(equal(&decoded, 0.0)?, 0.0f32, &inverse)?;
    let scaled = flushed(&multiply(&w, &inverse)?)?;
    let scaled = where_(&equal(&scaled, &scaled)?, &scaled, f32::NAN)?;
    let packed = match four {
        true => packed(&joined(&e2m1(&scaled)?)?, 4)?,
        false => view(&joined(&to_fp8(&scaled)?)?, DType::U32)?,
    };
    Ok(vec![packed, joined(&code)?])
}

/// NVFP4 weights: `(codes, scales[, global scale])`.
pub(crate) fn dequantize_nvfp4(inputs: &[Array], quant: Quant, dtype: DType) -> Result<Array> {
    let (group, _) = quant.checked("dequantize")?;
    let bytes = astype(&view(&ops::contiguous(&inputs[0])?, DType::U8)?, DType::U32)?;
    let high = right_shift(&bytes, word(4))?;
    let low = bitwise_and(&bytes, word(15))?;
    let codes = joined(&crate::indexing::stack(&[low, high], -1)?)?;
    let table: Vec<f32> = (0..16).map(crate::fp8::e2m1_to_f32).collect();
    let values = grouped(&looked_up(&codes, &table)?, group)?;
    let mut scale = from_fp8(&inputs[1], DType::F32)?;
    if let Some(g) = inputs.get(2) {
        let g = reshape(&astype(g, DType::F32)?, &[])?;
        let by = flushed(&divide(&g, E4M3_MAX * E2M1_MAX)?)?;
        scale = flushed(&multiply(&scale, &by)?)?;
    }
    let y = flushed(&multiply(&expand_dims(&scale, -1)?, &values)?)?;
    astype(&joined(&y)?, dtype)
}

/// `(x, w, scales[, biases | global scale])` multiplied through the restored weights, in
/// float32 as the quantized kernels.
pub(crate) fn quantized_matmul(inputs: &[Array], quant: Quant, transposed: bool) -> Result<Array> {
    let [x, w, scales, rest @ ..] = inputs else {
        return Err(Error::Backend("quantized_matmul: missing operands".into()));
    };
    let wide = |a: &Array| astype(a, DType::F32);
    let affine = quant.mode == QuantMode::Affine;
    let (scales, biases, global) = match affine {
        true => (wide(scales)?, Some(wide(&rest[0])?), None),
        false => (scales.clone(), None, rest.first()),
    };
    let dtype = Some(DType::F32);
    let dense = crate::quantized::dequantize(w, &scales, biases.as_ref(), quant, dtype, global)?;
    let dense = match transposed {
        true => {
            let mut axes: Vec<usize> = (0..dense.ndim()).collect();
            let n = axes.len();
            axes.swap(n - 2, n - 1);
            transpose(&dense, &axes)?
        }
        false => dense,
    };
    let dense = match dense.ndim() < x.ndim() {
        true => {
            let mut shape = x.dims()[..x.ndim() - 2].to_vec();
            shape.extend_from_slice(&dense.dims()[dense.ndim() - 2..]);
            broadcast_to(&dense, &shape)?
        }
        false => dense,
    };
    astype(&ops::matmul(&wide(x)?, &dense)?, x.dtype())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::primitive::Primitive;

    fn bytes(a: &Array) -> Vec<u8> {
        let a = ops::contiguous(a).unwrap();
        a.view(DType::U8).to_vec::<u8>().unwrap()
    }

    /// The bits of the CPU's kernels.
    #[track_caller]
    fn same(op: Primitive, inputs: &[Array], ours: Vec<Array>) {
        let expected = Array::from_op(op, inputs.to_vec()).unwrap();
        assert_eq!(expected.len(), ours.len());
        for (i, (e, o)) in expected.iter().zip(&ours).enumerate() {
            assert_eq!((e.dims(), e.dtype()), (o.dims(), o.dtype()), "output {i}");
            assert_eq!(bytes(e), bytes(o), "output {i}");
        }
    }

    fn values(shape: [usize; 2]) -> Array {
        let v: Vec<f32> = (0..shape[0] * shape[1])
            .map(|i| match i / 128 % 5 {
                0 => ((i * 73 % 193) as f32 - 96.) * 0.031,
                1 => 0.,
                2 => (i as f32).sin() * 1e3,
                3 => -((i % 7) as f32) - 1.,
                _ => (i as f32).cos() * 1e-3,
            })
            .collect();
        Array::from_slice(&v, shape)
    }

    #[test]
    #[cfg_attr(
        miri,
        ignore = "slow, and Miri cannot execute half's hardware conversion"
    )]
    fn graphs_match_the_kernels() {
        crate::with_stream(crate::Device::cpu(), || {
            let all: Vec<u8> = (0..=255).collect();
            let codes = Array::from_slice(&all, [16, 16]);
            for dtype in [DType::F32, DType::F16, DType::BF16] {
                let op = Primitive::FromFp8(dtype);
                same(
                    op,
                    std::slice::from_ref(&codes),
                    vec![from_fp8(&codes, dtype).unwrap()],
                );
            }
            let mut odd = vec![0., -0., 448., 463.9, 464., 1e9, -1e9, f32::INFINITY];
            odd.extend([f32::NEG_INFINITY, f32::NAN, 1e-4, -1e-4, 0.0078, 1e-30]);
            odd.extend((0..4096).map(|i| (i as f32 - 2048.) * 0.0071));
            let odd = Array::from_slice(&odd, [odd.len()]);
            same(
                Primitive::ToFp8,
                std::slice::from_ref(&odd),
                vec![to_fp8(&odd).unwrap()],
            );

            let ids = Array::from_slice(&[0u32, 0, 2, 2, 2, 5, 1, 1, 1, 1, 3, 3], [2, 6]);
            let op = Primitive::SortedOffsets { groups: 7 };
            same(
                op,
                std::slice::from_ref(&ids),
                vec![sorted_offsets(&ids, 7).unwrap()],
            );

            for dtype in [DType::F32, DType::F16, DType::BF16] {
                let w = values([6, 256]).astype(dtype);
                for bits in [1, 2, 3, 4, 5, 6, 8] {
                    for group in [32, 64, 128] {
                        let quant = Quant::affine(group, bits);
                        let ours = quantize(std::slice::from_ref(&w), quant).unwrap();
                        same(
                            Primitive::Quantize { quant },
                            std::slice::from_ref(&w),
                            ours,
                        );
                    }
                }
                for mode in [QuantMode::Mxfp4, QuantMode::Mxfp8, QuantMode::Nvfp4] {
                    let quant = Quant::new(mode);
                    let ours = quantize(std::slice::from_ref(&w), quant).unwrap();
                    same(
                        Primitive::Quantize { quant },
                        std::slice::from_ref(&w),
                        ours,
                    );
                }
                let quant = Quant::new(QuantMode::Nvfp4);
                let g = Array::from(1000f32);
                let inputs = [w.clone(), g.clone()];
                let packed = quantize(&inputs, quant).unwrap();
                same(Primitive::Quantize { quant }, &inputs, packed.clone());
                for scaled in [false, true] {
                    let mut inputs = packed.clone();
                    inputs.extend(scaled.then(|| g.clone()));
                    let ours = vec![dequantize_nvfp4(&inputs, quant, dtype).unwrap()];
                    same(Primitive::Dequantize { quant, dtype }, &inputs, ours);
                }
            }
        });
    }

    #[test]
    #[cfg_attr(miri, ignore = "slow")]
    fn products_through_restored_weights() {
        crate::with_stream(crate::Device::cpu(), || {
            for transposed in [true, false] {
                let w = values([128, 128]);
                let x = values([6, 128]).reshape([2, 3, 128]);
                let quants = [
                    Quant::affine(32, 4),
                    Quant::affine(64, 8),
                    Quant::new(QuantMode::Mxfp4),
                ];
                for quant in quants {
                    let packed = quantize(std::slice::from_ref(&w), quant).unwrap();
                    let (codes, scales, biases) = (&packed[0], &packed[1], packed.get(2));
                    let want = crate::quantized::quantized_matmul(
                        &x, codes, scales, biases, transposed, quant, None,
                    )
                    .unwrap();
                    let mut inputs = vec![x.clone()];
                    inputs.extend(packed.iter().cloned());
                    let got = quantized_matmul(&inputs, quant, transposed).unwrap();
                    assert_eq!(got.dims(), want.dims());
                    let (got, want) = (got.to_vec::<f32>().unwrap(), want.to_vec::<f32>().unwrap());
                    let scale = want.iter().fold(1f32, |m, v| m.max(v.abs()));
                    for (a, b) in got.iter().zip(&want) {
                        assert!((a - b).abs() <= 1e-5 * scale, "{quant:?}: {a} vs {b}");
                    }
                }
            }
        });
    }
}
