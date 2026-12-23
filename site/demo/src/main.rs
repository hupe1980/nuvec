use nuvec::{Array, Device, DeviceReport, Result, eval, random, value_and_grad, with_stream};
use nuvec::nn::{
    Linear, LoraLinear, Module,
    losses::{Reduction, cross_entropy},
    optim::{Adam, Optimizer},
};

fn main() -> Result<()> {
    assert!(DeviceReport::metal().is_ready(), "Training requires Metal");
    with_stream(Device::gpu(0), train)
}

fn train() -> Result<()> {
    random::seed(42);
    let mut x = Vec::new();
    let mut y = Vec::new();
    let mut sums = [[0f32; 64]; 10];
    let mut counts = [0f32; 10];
    for row in include_bytes!("../train.bin").chunks_exact(65) {
        let digit = row[64] as usize;
        counts[digit] += 1.;
        y.push(digit as i32);
        for (sum, &pixel) in sums[digit].iter_mut().zip(row) {
            let v = pixel as f32 / 16.;
            *sum += v;
            x.push(v);
        }
    }
    // Nearest class mean as a linear score, 2μ·x − ||μ||².
    let means =
        Array::from_slice(sums.as_flattened(), [10, 64]) / Array::from_slice(&counts, [10, 1]);
    let bias = -(&means * &means).sum(1);
    let base = Linear::from_weights(&means * 2., Some(bias))?;
    base.save_weights("../static/adapter/base.safetensors")?;
    let x = Array::from_slice(&x, [3823, 64]);
    let y = Array::from_slice(&y, [3823]);
    let mut model = LoraLinear::from_base(base, 6).scale(1.);
    let mut opt = Adam::new(0.03);
    let loss = |m: &LoraLinear| cross_entropy(&m.forward(&x), &y, Reduction::Mean);
    for _ in 0..150 {
        let (cost, grad) = value_and_grad(loss)(&model)?;
        assert_eq!(cost.device(), Device::gpu(0));
        opt.update(&mut model, &grad)?;
        eval(&model)?;
    }
    model
        .fuse()
        .save_weights("../static/adapter/adapted.safetensors")
}
