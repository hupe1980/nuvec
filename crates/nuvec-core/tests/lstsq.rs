//! Numerical and boundary checks shared by the pure-Rust and Accelerate paths.
use nuvec_core::linalg::{LeastSquaresOptions, lstsq, pinv};
use nuvec_core::{Array, DType, Device, grad, ops, random, with_stream};

fn close(actual: &Array, expected: &[f64]) {
    let values = actual.to_vec::<f64>().unwrap();
    assert_eq!(values.len(), expected.len());
    for (x, y) in values.iter().zip(expected) {
        assert!((x - y).abs() < 1e-10 * (1.0 + y.abs()), "{x} vs {y}");
    }
}

#[test]
fn duplicate_columns_share_the_coefficient_or_fail() {
    let a = Array::from_slice(&[1.0f64; 6], [3, 2]);
    let b = Array::from([1.0f64, 2.0, 3.0]);
    let fit = lstsq(&a, &b, Default::default()).unwrap();
    assert_eq!(fit.rank, 1);
    assert!(!fit.is_full_rank());
    assert_eq!(fit.coefficients.shape(), [2]);
    assert_eq!(fit.residuals.shape(), [1]);
    close(&fit.coefficients, &[1.0, 1.0]);
    close(&fit.residuals, &[2.0]);
    let strict = LeastSquaresOptions {
        require_full_rank: true,
        ..Default::default()
    };
    let err = lstsq(&a, &b, strict).unwrap_err();
    assert!(err.to_string().contains("rank 1"));
}

#[test]
fn constant_weather_collapses_hourly_cubics() {
    // At fixed temperature the powers add no information to hour and trend.
    let mut x = Vec::new();
    let mut y = Vec::new();
    for i in 0..24 {
        let hour = (i % 2) as f64;
        for indicator in [1.0 - hour, hour] {
            for power in [1.0, 0.5, 0.25, 0.125] {
                x.push(indicator * power);
            }
        }
        x.push(i as f64);
        y.push(1.0 + 2.0 * hour + 0.5 * i as f64);
    }
    let a = Array::from_slice(&x, [24, 9]);
    let b = Array::from_slice(&y, [24, 1]);
    let fit = lstsq(&a, &b, Default::default()).unwrap();
    assert_eq!(fit.rank, 3);
    assert_eq!(fit.coefficients.shape(), [9, 1]);
    close(&fit.residuals, &[0.0]);
    close(&a.matmul(&fit.coefficients), &y);
}

#[test]
fn multiple_strided_responses_match_direct_svd() {
    with_stream(Device::cpu(), || {
        for (m, n, k) in [(7, 7, 2), (23, 3, 5), (133, 16, 3)] {
            let sample = |shape, seed| {
                random::normal(shape, DType::F32, 0.0, 1.0, Some(&random::key(seed)))
                    .astype(DType::F64)
            };
            let a = sample([n, m + 2], 17).i((.., 2..)).t().flip(Some(&[0]));
            let b = sample([m, k + 1], 29).i((.., 1..)).flip(Some(&[1]));
            let fit = lstsq(&a, &b, Default::default()).unwrap();
            assert_eq!(fit.rank, n as usize);
            assert!(fit.is_full_rank());
            assert_eq!(fit.coefficients.shape(), [n, k]);
            assert_eq!(fit.residuals.shape(), [k]);
            let expected = pinv(&a).matmul(&b);
            close(&fit.coefficients, &expected.to_vec::<f64>().unwrap());
            let delta = a.matmul(&expected).subtract(&b);
            close(
                &fit.residuals,
                &delta.multiply(&delta).sum(0).to_vec::<f64>().unwrap(),
            );
        }
    });
}

#[test]
fn relative_cutoff_is_strict_and_rss_includes_discarded_components() {
    let b = Array::from_slice(&[2.0f64, 4.0, 1.0, -3.0, 5.0, 6.0], [3, 2]);
    let options = LeastSquaresOptions {
        rcond: Some(0.25),
        ..Default::default()
    };
    for scale in [1.0, 32.0, 2.0_f64.powi(700), 2.0_f64.powi(-700)] {
        let a = Array::from_slice(&[2.0 * scale, 0.0, 0.0, 0.5 * scale, 0.0, 0.0], [3, 2]);
        let fit = lstsq(&a, &b, options).unwrap();
        assert_eq!(fit.rank, 1);
        close(
            &fit.coefficients.multiply(Array::from(scale)),
            &[1.0, 2.0, 0.0, 0.0],
        );
        close(&fit.residuals, &[26.0, 45.0]);
        let full = lstsq(&a, &b, Default::default()).unwrap();
        assert_eq!(full.rank, 2);
        close(&full.residuals, &[25.0, 36.0]);
    }
    let zero = ops::zeros([3, 2], DType::F64);
    let fit = lstsq(&zero, &b, Default::default()).unwrap();
    assert_eq!(fit.rank, 0);
    close(&fit.coefficients, &[0.0; 4]);
    close(&fit.singular_values, &[0.0; 2]);
    close(&fit.residuals, &[30.0, 61.0]);
}

#[test]
fn tiny_design_keeps_representable_coefficients() {
    let a = Array::from_slice(&[1e-310f64, 0.0, 0.0, 1e-310, 0.0, 0.0], [3, 2]);
    let b = Array::from([1e-310f64, 2e-310, 1.0]);
    let fit = lstsq(&a, &b, Default::default()).unwrap();
    assert_eq!(fit.rank, 2);
    close(&fit.coefficients, &[1.0, 2.0]);
    close(&fit.residuals, &[1.0]);
}

// threatspec: verifies 143-regression-forecast/SR-001
#[test]
fn invalid_inputs_fail_before_factorization() {
    let a = ops::ones([3, 2], DType::F64);
    let b = ops::ones([3], DType::F64);
    for bad in [
        a.t(),
        b.clone(),
        a.astype(DType::F32),
        a.add(f64::NAN),
        ops::zeros([3, 0], DType::F64),
        ops::zeros([0, 0], DType::F64),
        Array::from_slice(&[0.0f64], [3, 2]),
    ] {
        assert!(lstsq(&bad, &b, Default::default()).is_err());
    }
    for bad in [
        b.i(..2),
        b.astype(DType::F32),
        b.add(f64::INFINITY),
        ops::zeros([3, 0], DType::F64),
        b.reshape([3, 1, 1]),
    ] {
        assert!(lstsq(&a, &bad, Default::default()).is_err());
    }
    for t in [-1.0, 1.1, f64::NAN, f64::INFINITY] {
        let options = LeastSquaresOptions {
            rcond: Some(t),
            ..Default::default()
        };
        assert!(lstsq(&a, &b, options).is_err());
    }
    let f = grad(|x: &Array| lstsq(x, &b, Default::default()).map(|fit| fit.coefficients.sum(..)));
    assert!(f(&a).is_err());
}

#[test]
fn dependent_blocks_at_the_svd_algorithm_boundary() {
    // At 128 columns faer 0.24.4's divide-and-conquer SVD reported a
    // spurious 65th singular value of 2.44e-4 on this triangular factor.
    // Each weather column is a scaled sum of two of the first 64 columns.
    let mut x = vec![[0.0; 128]; 256];
    let mut y = Vec::new();
    for (i, row) in x.iter_mut().enumerate() {
        row[i % 64] = 1.0;
        let j = 64 + 2 * (i % 32);
        row[j] = 0.4;
        row[j + 1] = 0.4 * 0.4;
        y.push((i / 64) as f64);
    }
    let a = Array::from_slice(x.as_flattened(), [256, 128]);
    let b = Array::from(y);
    let fit = lstsq(&a, &b, Default::default()).unwrap();
    assert_eq!(fit.rank, 64);
    close(&fit.residuals, &[320.0]);
    close(&a.matmul(&fit.coefficients), &[1.5; 256]);
}

#[test]
fn spectrum_is_in_design_units_even_when_all_directions_are_discarded() {
    let b = Array::from([3.0f64, -4.0, 12.0]);
    for scale in [1.0, 2.0_f64.powi(700), 2.0_f64.powi(-700)] {
        let a = Array::from_slice(&[0.0, scale, 4.0 * scale, 0.0, 0.0, 0.0], [3, 2]);
        let fit = lstsq(
            &a,
            &b,
            LeastSquaresOptions {
                rcond: Some(1.0),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(fit.rank, 0);
        assert_eq!(fit.singular_values.shape(), [2]);
        let s = fit.singular_values.to_vec::<f64>().unwrap();
        assert_eq!([s[0] / scale, s[1] / scale], [4.0, 1.0]);
        close(&fit.coefficients, &[0.0, 0.0]);
        close(&fit.residuals, &[169.0]);
    }
}

#[test]
fn independent_response_scales_keep_finite_results() {
    // The projected first response exceeds f64::MAX before dividing by σ.
    // Keep an independent residual row. A projection roundoff of even one
    // ulp at this magnitude would otherwise have an unrepresentable square.
    let a = Array::from_slice(&[1.0f64, 1.0, 1.0, -1.0, 0.0, 0.0], [3, 2]);
    let b = Array::from_slice(&[1.4e308f64, 1e-310, 1.4e308, 1e-310, 3.0, 0.0], [3, 2]);
    let fit = lstsq(&a, &b, Default::default()).unwrap();
    let x = fit.coefficients.to_vec::<f64>().unwrap();
    assert!((x[0] / 1.4e308 - 1.).abs() < 1e-14);
    assert!((x[1] / 1e-310 - 1.).abs() < 1e-12);
    close(&fit.singular_values, &[2.0_f64.sqrt(); 2]);
    close(&fit.residuals, &[9.0, 0.0]);
}

#[test]
fn deficient_fit_keeps_the_discarded_spectrum() {
    let a = Array::from_slice(&[1.0f64, 0., 0., 0.125, 0., 0.], [3, 2]);
    let fit = lstsq(
        &a,
        &Array::from([1.0f64, 2., 3.]),
        LeastSquaresOptions {
            rcond: Some(0.25),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(fit.rank, 1);
    close(&fit.singular_values, &[1., 0.125]);
    close(&fit.residuals, &[13.]);
}

#[test]
fn rejects_unrepresentable_diagnostics() {
    let a = Array::from_slice(&[f64::MAX; 2], [2, 1]);
    let b = Array::from([1.0f64, 2.0]);
    assert!(lstsq(&a, &b, Default::default()).is_err());
    let zero = ops::zeros([2, 1], DType::F64);
    assert!(lstsq(&zero, &Array::from([1.0e200f64, 1.0]), Default::default()).is_err());
}

#[test]
fn zero_cutoff_keeps_positive_values_below_machine_epsilon() {
    let a = Array::from_slice(&[1.0f64, 0., 0., 1e-18], [2, 2]);
    let b = Array::from([1.0f64, 2e-18]);
    assert_eq!(lstsq(&a, &b, Default::default()).unwrap().rank, 1);
    let fit = lstsq(
        &a,
        &b,
        LeastSquaresOptions {
            rcond: Some(0.0),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(fit.rank, 2);
    close(&fit.coefficients, &[1., 2.]);
}

#[test]
fn huge_fitted_value_does_not_erase_a_small_residual() {
    let a = Array::from_slice(&[1.0f64, 0.0], [2, 1]);
    let b = Array::from([1e308f64, 1e-150]);
    let fit = lstsq(&a, &b, Default::default()).unwrap();
    let rss = fit.residuals.item::<f64>().unwrap();
    assert!((rss / 1e-300 - 1.0).abs() < 1e-14, "{rss:e}");
}

#[test]
fn tiny_squares_round_once_across_discarded_components_and_tail() {
    // Each square is a quarter of the smallest positive f64.
    let tiny = 2.0_f64.powi(-538);
    let b = Array::from([tiny; 4]);
    let options = LeastSquaresOptions {
        rcond: Some(1.0),
        ..Default::default()
    };
    for a in [
        ops::zeros([4, 1], DType::F64),
        Array::from_slice(&[1.0f64, 0.0, 0.0, 0.0], [4, 1]),
    ] {
        let fit = lstsq(&a, &b, options).unwrap();
        assert_eq!(fit.rank, 0);
        assert_eq!(fit.residuals.item::<f64>().unwrap().to_bits(), 1);
    }
}

#[test]
fn large_residual_does_not_erase_a_subnormal_fitted_value() {
    let a = Array::from_slice(&[1e-310f64, 0.0], [2, 1]);
    let b = Array::from([1e-310f64, 1e151]);
    let fit = lstsq(&a, &b, Default::default()).unwrap();
    close(&fit.coefficients, &[1.0]);
    let rss = fit.residuals.item::<f64>().unwrap();
    assert!((rss / 1e302 - 1.).abs() < 1e-14);
}

#[test]
fn scaled_design_keeps_representable_weak_direction() {
    // Dividing the response by the internally scaled second singular value
    // overflows, even though the coefficient in the original units is finite.
    let a = Array::from_slice(&[1e160f64, 0., 0., 1., 0., 0.], [3, 2]);
    let b = Array::from_slice(&[0.0f64, 0., 0., 1e153, 1e280, 1e-200, 2., 3., 0.], [3, 3]);
    let strict = LeastSquaresOptions {
        require_full_rank: true,
        ..Default::default()
    };
    let err = lstsq(&a, &Array::from([0.0f64, 1e153, 2.]), strict).unwrap_err();
    assert!(err.to_string().contains("numerical rank 1"));
    let fit = lstsq(
        &a,
        &b,
        LeastSquaresOptions {
            rcond: Some(0.0),
            require_full_rank: true,
        },
    )
    .unwrap();
    let x = fit.coefficients.to_vec::<f64>().unwrap();
    for (actual, expected) in x[3..].iter().zip([1e153, 1e280, 1e-200]) {
        assert!(
            (actual / expected - 1.).abs() < 1e-12,
            "{actual:e} vs {expected:e}"
        );
    }
    close(&fit.singular_values, &[1e160, 1.0]);
    close(&fit.residuals, &[4.0, 9.0, 0.0]);
}

#[test]
fn weighted_rows_share_scales_and_change_rank() {
    use nuvec_core::linalg::weighted_lstsq;
    let a = Array::from_slice(&[1., 0., 1., 0., 0., 1.0f64], [3, 2]);
    let b = Array::from_slice(&[1., 2., 6., 12., 90., 80.0f64], [3, 2]);
    let w = Array::from([4., 1., 0.0f64]);
    let fit = weighted_lstsq(&a, &b, &w, Default::default()).unwrap();
    assert_eq!(fit.rank, 1);
    close(&fit.coefficients, &[2., 4., 0., 0.]);
    close(&fit.residuals, &[20., 80.]);
    close(&fit.singular_values, &[5f64.sqrt(), 0.]);
    assert!(
        weighted_lstsq(
            &a,
            &b,
            &w,
            LeastSquaresOptions {
                require_full_rank: true,
                ..Default::default()
            }
        )
        .is_err()
    );
    for bad in [
        vec![0.; 3],
        vec![1., -1., 2.],
        vec![f64::NAN; 3],
        vec![f64::INFINITY; 3],
        vec![1.; 2],
    ] {
        assert!(
            weighted_lstsq(
                &a,
                &b,
                &Array::from_slice(&bad, [bad.len()]),
                Default::default()
            )
            .is_err()
        );
    }
}
