//! Reference values for dense networks and transformer layers shared across bindings.

use nuvec::{Array, Result, array, grad, value_and_grad};
use nuvec_nn::losses::{Reduction, mse_loss};
use nuvec_nn::{Linear, relu};

#[test]
fn explicit_weights_match_binding_layout() -> Result<()> {
    let hidden = Linear::from_weights(array![[1., -1.], [-1., 1.]], None)?;
    let output = Linear::from_weights(array![[1., 1.]], None)?;
    let model = |x: &Array| output.forward(&relu(&hidden.forward(x)));
    let x = array![[0., 0.], [0., 1.], [1., 0.], [1., 1.]];
    assert_eq!(model(&x).to_vec::<f32>()?, [0., 1., 1., 0.]);
    let dx = grad(|x: &Array| model(x).sum(..))(&array![[1., 0.]])?;
    assert_eq!(dx.to_vec::<f32>()?, [1., -1.]);
    assert!(Linear::from_weights(array![1.], None).is_err());
    assert!(Linear::from_weights(array![[1., 2.]], Some(array![0., 0.])).is_err());
    Ok(())
}

#[test]
fn loss_has_one_mean_and_differentiates_weights() -> Result<()> {
    let x = array![[1.], [2.]];
    let target = array![[2.], [4.]];
    let loss = |w: &Array| {
        let y = Linear::from_weights(w.clone(), None)?.forward(&x);
        mse_loss(&y, &target, Reduction::Mean).check()
    };
    let w = array![[0.]];
    let (value, slope) = value_and_grad(loss)(&w)?;
    assert_eq!(value.item::<f32>()?, 10.);
    assert_eq!(slope.item::<f32>()?, -10.);
    assert_eq!(loss(&(&w - &slope * 0.2))?.item::<f32>()?, 0.);
    assert!(
        mse_loss(&x, &array![2., 4.], Reduction::Mean)
            .check()
            .is_err()
    );
    Ok(())
}

#[test]
fn weight_and_bias_in_one_pass() -> Result<()> {
    let x = array![[0.], [2.]];
    let target = array![[1.], [3.]];
    let loss = |args: &[Array]| {
        let layer = Linear::from_weights(args[0].clone(), Some(args[1].clone()))?;
        mse_loss(&layer.forward(&x), &target, Reduction::Mean).check()
    };
    let w = array![[0.]];
    let b = array![0.];
    let (value, g) = nuvec::value_and_grad_flat(loss, &[1, 0])(&[w.clone(), b.clone()])?;
    assert_eq!(value.item::<f32>()?, 5.);
    assert_eq!(g[0].shape(), [1]);
    assert_eq!(g[1].shape(), [1, 1]);
    assert_eq!(g[0].item::<f32>()?, -4.);
    assert_eq!(g[1].item::<f32>()?, -6.);
    assert_eq!(
        loss(&[&w - &g[1] * 0.125, &b - &g[0] * 0.125])?.item::<f32>()?,
        0.625
    );
    Ok(())
}

#[test]
fn shared_weights_preserve_leading_axes() -> Result<()> {
    let x = array![1., 2., 3., 4., 5., 6., 7., 8.].reshape([2, 2, 2]);
    let w = array![[2., 1.]];
    let b = array![1.];
    let layer = Linear::from_weights(w.clone(), Some(b.clone()))?;
    assert_eq!(layer.forward(&array![1., 2.]).to_vec::<f32>()?, [5.]);
    let y = layer.forward(&x);
    assert_eq!(y.shape(), [2, 2, 1]);
    assert_eq!(y.to_vec::<f32>()?, [5., 11., 17., 23.]);
    let objective = |a: &[Array]| {
        Ok(Linear::from_weights(a[1].clone(), Some(a[2].clone()))?
            .forward(&a[0])
            .sum(..))
    };
    let (_, g) = nuvec::value_and_grad_flat(objective, &[0, 1, 2])(&[x, w, b])?;
    assert_eq!(g[0].shape(), [2, 2, 2]);
    assert_eq!(g[0].to_vec::<f32>()?, [2., 1.].repeat(4));
    assert_eq!(g[1].to_vec::<f32>()?, [16., 20.]);
    assert_eq!(g[2].item::<f32>()?, 4.);
    Ok(())
}

#[test]
fn residual_norms_preserve_token_boundaries() -> Result<()> {
    let w = array![2., 1.];
    let b = array![0.25, -0.25];
    let x = array![1., 3., 1., 3.].reshape([1, 2, 2]);
    let block = |x: &Array| x + nuvec::fast::layer_norm(x, &w, &b, 3.);
    assert_eq!(block(&x).shape(), x.shape());
    assert_eq!(block(&x).to_vec::<f32>()?, [0.25, 3.25].repeat(2));
    let dx = grad(|x: &Array| block(x).sum(..))(&x)?;
    assert_eq!(dx.to_vec::<f32>()?, [1.1875, 0.8125].repeat(2));

    let x = array![0., 2.];
    let rms = |x: &Array| x + nuvec::fast::rms_norm(x, &w, 2.);
    assert_eq!(rms(&x).to_vec::<f32>()?, [0., 3.]);
    let dx = grad(|x: &Array| rms(x).sum(..))(&x)?;
    assert_eq!(dx.to_vec::<f32>()?, [2., 1.25]);
    Ok(())
}

#[test]
fn grouped_causal_attention_aligns_sequence_ends() -> Result<()> {
    use nuvec::fast::{AttentionOptions, scaled_dot_product_attention};
    let k = array![0., 0., 0.].reshape([1, 1, 3, 1]);
    let v = array![2., 4., 12.].reshape([1, 1, 3, 1]);
    for (length, expected, first) in [(2, vec![3., 6.], 5.), (4, vec![0., 2., 3., 6.], 11.)] {
        let q = Array::from_slice(&vec![0f32; 2 * length], [1, 2, length as i32, 1]);
        let attend =
            |v: &Array| scaled_dot_product_attention(&q, &k, v, 1., &AttentionOptions::causal());
        let y = attend(&v).to_vec::<f32>()?;
        assert_eq!(y.len(), 2 * length);
        for (x, target) in y.iter().zip(expected.repeat(2)) {
            assert!((x - target).abs() < 2e-5);
        }
        let dv = grad(|v: &Array| attend(v).sum(..))(&v)?.to_vec::<f32>()?;
        for (x, target) in dv.iter().zip([first / 3., 5. / 3., 2. / 3.]) {
            assert!((x - target).abs() < 2e-5);
        }
    }
    Ok(())
}

#[test]
fn projected_heads_merge_in_token_order() -> Result<()> {
    use nuvec::fast::{AttentionOptions, scaled_dot_product_attention};
    let x = array![1., 2., 3., 1., 1., 0.].reshape([1, 3, 2]);
    let w = array![[1., 1.], [1., -1.]];
    let block = |input: &Array| {
        let h = input
            .matmul(&w)
            .reshape([1, -1, 2, 1])
            .transpose([0, 2, 1, 3]);
        let y = scaled_dot_product_attention(&h, &h, &h, 1., &AttentionOptions::causal());
        input + &y.transpose([0, 2, 1, 3]).reshape([1, 3, -1])
    };
    let dx = grad(|input: &Array| block(input).sum(..))(&x)?;
    for (a, expected) in [
        (block(&x), [4., 1., 6.982014, 2.992582, 4.635147, 1.635147]),
        (
            dx,
            [2.972262, 1.111765, 5.030345, 1.035803, 1.922152, 0.847896],
        ),
    ] {
        assert_eq!(a.shape(), x.shape());
        for (value, target) in a.to_vec::<f32>()?.iter().zip(expected) {
            assert!((value - target).abs() < 2e-5);
        }
    }
    Ok(())
}

#[test]
fn dense_gelu_matches_normal_cdf() -> Result<()> {
    // At ±2 the tanh approximation differs from the normal CDF by about 1e-4.
    let layer = Linear::from_weights(array![[2.], [-2.]], Some(array![0.5, -0.5]))?;
    let y = nuvec_nn::gelu(&layer.forward(&array![[0.75], [-0.25]]));
    let values = y.to_vec::<f32>()?;
    let expected = [1.9544997, -0.045500264, 0., 0.];
    assert_eq!(values.len(), expected.len());
    for (v, want) in values.iter().zip(expected) {
        assert!((v - want).abs() < 2e-6);
    }
    Ok(())
}
