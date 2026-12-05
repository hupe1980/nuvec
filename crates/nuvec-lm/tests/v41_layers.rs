//! Scalar-reference cases for the DeepSeek-V4.1-Flash layer components.
use nuvec::{Array, DType, Device, metal, with_stream};
use nuvec_lm::deepseek_v41::{EngramHistory, EngramLayout, HyperMix, engram_read};

fn values(shape: &[i32], phase: usize) -> Array {
    let n: i32 = shape.iter().product();
    let v: Vec<_> = (0..n as usize)
        .map(|i| ((i * 13 + phase) as i32 % 31 - 15) as f32 / 8.0)
        .collect();
    Array::from_slice(&v, shape)
}

fn close(x: &Array, expected: &[f64]) {
    let actual = x.astype(DType::F32).to_vec::<f32>().unwrap();
    assert_eq!(actual.len(), expected.len());
    for (a, e) in actual.iter().zip(expected) {
        assert!((f64::from(*a) - e).abs() <= 2e-5, "{a} vs {e}");
    }
}

fn layer_case() {
    let x = values(&[1, 2, 4, 2], 5);
    let mix = HyperMix::from_stream(
        &x,
        &values(&[24, 8], 8),
        &Array::from_slice(&[0.7f32, -0.2, 0.4], [3]),
        &values(&[24], 2),
    )
    .unwrap();
    close(&mix.next_pre, &PRE);
    close(&HyperMix::collapse(&x, &mix.next_pre).unwrap(), &COLLAPSED);
    close(&mix.expand(&x, &values(&[1, 2, 2], 1)).unwrap(), &EXPANDED);
    let identity = Array::from_slice(&[1f32, 0., 0., 0., 1., 0., 0., 0.], [1, 2, 4]);
    close(
        &HyperMix::collapse(&x, &identity).unwrap(),
        &[-1.25, 0.375, 0.125, 1.75],
    );
    let table = values(&[8, 1], 3);
    let w = values(&[10, 3], 11);
    let q = values(&[4, 2], 6);
    let k = values(&[4, 2], 12);
    let mask = Array::from_slice(&[true, false], [1, 2]);
    close(
        &engram_read(&x, &[1, 3, 7, 2, 2, 0], &table, &w, &q, &k, &mask).unwrap(),
        &READ,
    );
    assert!(engram_read(&x, &[1, 3, 8, 2, 2, 0], &table, &w, &q, &k, &mask).is_err());
    assert!(mix.expand(&x, &values(&[1, 1, 2], 1)).is_err());
    for dtype in [DType::F16, DType::BF16] {
        let half = x.astype(dtype);
        let y = HyperMix::collapse(&half, &identity).unwrap();
        assert_eq!(y.dtype(), dtype);
        close(&y, &[-1.25, 0.375, 0.125, 1.75]);
        let result = engram_read(&half, &[1, 3, 7, 2, 2, 0], &table, &w, &q, &k, &mask).unwrap();
        assert_eq!(result.dtype(), dtype);
        assert!(
            result
                .astype(DType::F32)
                .to_vec::<f32>()
                .unwrap()
                .iter()
                .all(|v| v.is_finite())
        );
    }
}

#[test]
fn layer_matches_scalar_reference() {
    with_stream(Device::cpu(), layer_case);
    if metal::is_available() {
        with_stream(Device::gpu(0), layer_case);
    } else {
        assert!(
            std::env::var_os("NUVEC_REQUIRE_GPU").is_none(),
            "physical Metal required"
        );
    }
}

#[test]
fn hash_chunks_resets_and_retries() {
    let layout = EngramLayout::new(
        vec![2, 0, 3, 1],
        0,
        [3, 5, 7, 11],
        [vec![5, 7], vec![11, 13], vec![17, 19]],
    )
    .unwrap();
    let tokens = [Some(1), Some(2), None, Some(3), Some(1)];
    let full = layout
        .addresses(&mut EngramHistory::default(), &tokens)
        .unwrap();
    assert_eq!(full, IDS);
    let mut history = EngramHistory::default();
    let mut partial = layout.addresses(&mut history, &tokens[..2]).unwrap();
    assert!(
        layout
            .addresses(&mut history, &[Some(0), Some(42)])
            .is_err()
    );
    partial.extend(layout.addresses(&mut history, &tokens[2..]).unwrap());
    assert_eq!(partial, full);
    assert_eq!(
        &full[18..],
        layout
            .addresses(&mut EngramHistory::default(), &tokens[3..])
            .unwrap()
    );
    assert!(EngramLayout::new(vec![0], 0, [1; 4], [vec![i32::MAX], vec![3], vec![7]]).is_err());
}

// Independent scalar reference, using the published 20-step split/Sinkhorn equation.
const PRE: [f64; 8] = [
    0.98418163f64,
    0.05771175f64,
    0.2254977f64,
    0.80572709f64,
    0.052116221f64,
    0.82803478f64,
    0.28570409f64,
    0.7204633f64,
];
const EXPANDED: [f64; 16] = [
    -2.5223743f64,
    -1.3054444f64,
    0.13739845f64,
    -0.81498191f64,
    -3.4566609f64,
    -0.41753633f64,
    -1.6809226f64,
    -0.1893136f64,
    1.1133781f64,
    -0.11620131f64,
    0.73640976f64,
    0.59160287f64,
    0.46562898f64,
    -0.076078472f64,
    -0.49544549f64,
    0.31565678f64,
];
const COLLAPSED: [f64; 4] = [-0.42408191f64, -1.0512609f64, -1.9897307f64, 1.0755366f64];
const READ: [f64; 16] = [
    -0.9465289f64,
    0.60843931f64,
    -1.3158174f64,
    0.18014049f64,
    1.5235392f64,
    -0.76073907f64,
    0.94360414f64,
    -1.3510737f64,
    0.125f64,
    1.75f64,
    -0.5f64,
    1.125f64,
    -1.125f64,
    0.5f64,
    -1.75f64,
    -0.125f64,
];
const IDS: [i32; 30] = [
    0, 8, 16, 27, 37, 71, 4, 7, 19, 30, 36, 70, 2, 10, 14, 25, 39, 54, 4, 7, 19, 30, 36, 70, 0, 10,
    12, 34, 48, 63,
];
