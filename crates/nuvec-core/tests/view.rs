//! `view` (MLX's `mx.view`): bit reinterpretation against a byte-level reference over random
//! shapes, layouts and offsets, its errors, `vmap` and derivatives, on the CPU and the GPU.

mod common;

use common::Rng;
use nuvec_core::*;

/// The array's bytes in row-major order.
fn bytes(a: &Array) -> Vec<u8> {
    match a.dtype().size() {
        1 => a.astype(DType::U8).to_vec::<u8>().unwrap(),
        2 => a
            .view(DType::U16)
            .to_vec::<u16>()
            .unwrap()
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect(),
        4 => a
            .view(DType::U32)
            .to_vec::<u32>()
            .unwrap()
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect(),
        _ => a
            .view(DType::U64)
            .to_vec::<u64>()
            .unwrap()
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect(),
    }
}

/// Random bytes as an array of `dtype` with `shape` (row-contiguous).
fn random_bytes(rng: &mut Rng, shape: &[i32], dtype: DType) -> Array {
    let n = shape.iter().product::<i32>() as usize * dtype.size();
    let raw: Vec<u8> = (0..n).map(|_| rng.below(256) as u8).collect();
    let mut s = shape.to_vec();
    *s.last_mut().unwrap() *= dtype.size() as i32;
    Array::from_slice(&raw, &s[..]).view(dtype)
}

fn devices() -> Vec<Device> {
    let mut d = vec![Device::cpu()];
    if common::require_gpu().is_some() {
        d.push(Device::gpu(0));
    }
    d
}

#[test]
fn views_reinterpret_bytes_over_layouts() {
    let mut rng = Rng::new(0x71e);
    let pairs = [
        (DType::U8, DType::U32),
        (DType::U32, DType::U8),
        (DType::U8, DType::U16),
        (DType::F32, DType::U32),
        (DType::BF16, DType::U16),
        (DType::U16, DType::F16),
        (DType::U8, DType::U64),
    ];
    for device in devices() {
        with_stream(device, || {
            for (from, to) in pairs {
                for case in 0..5 {
                    let unit = (to.size() / from.size()).max(1) as i32;
                    let rows = 1 + rng.below(4) as i32;
                    let cols = unit * (1 + rng.below(6) as i32);
                    let x = match case {
                        // A transposed (column-major) matrix: copied first.
                        0 => random_bytes(&mut rng, &[cols, rows], from).t(),
                        // An offset slice: shared when the offset divides, else copied.
                        1 => random_bytes(&mut rng, &[rows + 1, cols], from).i((1.., ..)),
                        2 => random_bytes(&mut rng, &[1, cols + unit], from).i((.., unit..)),
                        3 => random_bytes(&mut rng, &[2, rows, cols], from),
                        _ => random_bytes(&mut rng, &[rows, cols], from),
                    };
                    let y = x.view(to);
                    let mut shape = x.shape().to_vec();
                    let last = shape.len() - 1;
                    shape[last] = shape[last] * from.size() as i32 / to.size() as i32;
                    assert_eq!(y.shape(), &shape[..], "{device:?} {from}→{to} case {case}");
                    assert_eq!(bytes(&y), bytes(&x), "{device:?} {from}→{to} case {case}");
                }
            }
            // Equal sizes keep the layout: a transposed float32 matrix viewed as uint32.
            let x = random_bytes(&mut rng, &[3, 5], DType::F32).t();
            let y = x.view(DType::U32);
            assert_eq!(y.shape(), [5, 3]);
            assert_eq!(bytes(&y), bytes(&x));
        });
    }
}

#[test]
fn view_errors_vmap_and_derivatives() {
    let x = Array::from_slice(&[1u8, 2, 3, 4, 5, 6], [2, 3]);
    assert!(
        x.view(DType::U32).check().is_err(),
        "last axis does not divide"
    );
    assert!(
        Array::from(1u8).view(DType::U32).check().is_err(),
        "scalar size change"
    );
    assert!(
        Array::from(1.0f32).view(DType::U32).check().is_ok(),
        "scalar, equal sizes"
    );
    // vmap over the last axis: each batch item is a column of 4 bytes (1 and 2 as uint32).
    let b = Array::from_slice(&[1u8, 2, 0, 0, 0, 0, 0, 0], [4, 2]);
    let got = vmap_flat(
        |xs: &[Array]| Ok(vec![xs[0].view(DType::U32)]),
        &[Some(1)],
        &[0],
    )(&[b])
    .unwrap();
    assert_eq!(got[0].to_vec::<u32>().unwrap(), [1, 2]);
    // No derivative through a bit reinterpretation or fp8 codes.
    let f = Array::from_slice(&[1.0f32, 2.0], [2]);
    assert!(
        grad_flat(
            |xs: &[Array]| Ok(xs[0].view(DType::U32).astype(DType::F32).sum(..)),
            &[0]
        )(std::slice::from_ref(&f))
        .is_err()
    );
    assert!(
        grad_flat(
            |xs: &[Array]| Ok(xs[0].to_fp8().astype(DType::F32).sum(..)),
            &[0]
        )(std::slice::from_ref(&f))
        .is_err()
    );
}

/// Any byte but 0 is true.
#[test]
fn bytes_viewed_as_bool_are_normalized() {
    let b = array![2u8, 1, 0, 255].view(DType::Bool);
    assert_eq!(b.to_vec::<bool>().unwrap(), [true, true, false, true]);
    let same = b.equal(Array::from(true));
    assert_eq!(same.to_vec::<bool>().unwrap(), [true, true, false, true]);
}

/// `as_strided` is a view: overlapping windows, backwards steps and repeated elements, its
/// derivatives and its batching equal the gather of the same elements.
#[test]
fn strided_views() {
    let x = Array::from_slice(&(0..12).map(|v| v as f32).collect::<Vec<_>>(), [3, 4]);
    let x = x.t().astype(DType::F32); // not contiguous: read in row-major order
    let flat = x.reshape([-1]);
    for (shape, strides, offset) in [
        (vec![5usize, 4], vec![2i64, 1], 0i64),
        (vec![3, 2], vec![-3, -1], 11),
        (vec![2, 3], vec![0, 4], 1),
        (vec![], vec![], 5),
        (vec![0, 3], vec![1, 1], 50),
    ] {
        let at: Vec<i32> = (0..shape.iter().product::<usize>())
            .map(|mut k| {
                let mut at = offset;
                for (&n, &s) in shape.iter().zip(&strides).rev() {
                    at += (k % n) as i64 * s;
                    k /= n;
                }
                at as i32
            })
            .collect();
        let dims: Vec<i32> = shape.iter().map(|&d| d as i32).collect();
        let at = Array::from_slice(&at, [at.len()]);
        let want = |x: &Array| ops::take(&x.reshape([-1]), &at, 0).reshape(dims.as_slice());
        let got = |x: &Array| ops::as_strided(x, &shape, &strides, offset);
        let equal = |a: &Array, b: &Array| {
            assert_eq!(a.shape(), b.shape());
            assert!(ops::array_equal(a, b, false).item::<bool>().unwrap());
        };
        equal(&got(&x), &want(&x));
        equal(&got(&flat), &want(&flat));
        equal(&got(&x).add(1.0), &want(&x).add(1.0));
        let g = |f: &dyn Fn(&Array) -> Array| {
            grad_flat(|xs: &[Array]| Ok(f(&xs[0]).square().sum(..)), &[0])(std::slice::from_ref(&x))
                .unwrap()
                .remove(0)
        };
        equal(&g(&got), &g(&want));
        let batch = ops::stack(&[x.clone(), x.multiply(2.0)], 2);
        let v = vmap_flat(|xs: &[Array]| Ok(vec![got(&xs[0])]), &[Some(2)], &[0])(&[batch]);
        equal(&v.unwrap()[0].i(1), &want(&x.multiply(2.0)));
    }
    let huge = (1usize << 31) - 1;
    assert_eq!(
        ops::as_strided(&flat, &[huge, 2], &[0, 1], 0).shape(),
        [i32::MAX, 2]
    );
    for (shape, strides, offset) in [
        ([3usize, 2], [5i64, 1], 1),
        ([2, 2], [-1, 0], 0),
        ([huge, huge], [i64::MAX, i64::MAX], 0),
    ] {
        assert!(
            ops::as_strided(&flat, &shape, &strides, offset)
                .eval()
                .is_err()
        );
    }
}
