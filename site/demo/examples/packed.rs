//! Train on CPU and export two affine four-bit projections for the browser.
use nuvec::{Array, Result, eval, random, value_and_grad};
use nuvec::nn::{
    Linear, Module, QuantizedLinear,
    losses::{Reduction, cross_entropy},
    optim::{Adam, Optimizer},
    relu,
};

#[derive(Clone, Module)]
struct Classifier {
    hidden: Linear,
    digits: Linear,
}

#[derive(Clone, Module)]
struct PackedClassifier {
    hidden: QuantizedLinear,
    digits: QuantizedLinear,
}

fn dataset(data: &[u8]) -> (Array, Array) {
    let mut x = Vec::new();
    let mut y = Vec::new();
    for row in data.chunks_exact(65) {
        x.extend(row[..64].iter().map(|&v| f32::from(v) / 16.));
        y.push(i32::from(row[64]));
    }
    let count = y.len() as i32;
    (
        Array::from_slice(&x, [count, 64]),
        Array::from_slice(&y, [count]),
    )
}

fn main() -> Result<()> {
    random::seed(42);
    let (x, y) = dataset(include_bytes!("../train.bin"));
    let mut model = Classifier {
        hidden: Linear::new(64, 64),
        digits: Linear::new(64, 10),
    };
    let mut optimizer = Adam::new(0.02);
    let loss = |m: &Classifier| {
        let logits = m.digits.forward(&relu(&m.hidden.forward(&x)));
        cross_entropy(&logits, &y, Reduction::Mean)
    };
    for _ in 0..100 {
        let (_, grad) = value_and_grad(loss)(&model)?;
        optimizer.update(&mut model, &grad)?;
        eval(&model)?;
    }
    let hidden = QuantizedLinear::from_linear(&model.hidden);
    let digits = QuantizedLinear::from_linear(&model.digits);
    let (test, labels) = dataset(include_bytes!("../../static/adapter/test.bin"));
    let scores = digits.forward(&relu(&hidden.forward(&test)));
    let predictions = scores.argmax(1).to_vec::<u32>()?;
    let correct = predictions
        .iter()
        .zip(labels.to_vec::<i32>()?)
        .filter(|(p, y)| **p == *y as u32)
        .count();
    println!("{correct}/{} correct after quantization", predictions.len());
    hidden.save_weights("../static/adapter/hidden.safetensors")?;
    digits.save_weights("../static/adapter/digits.safetensors")?;
    PackedClassifier { hidden, digits }.save_weights("../static/adapter/classifier.safetensors")
}
