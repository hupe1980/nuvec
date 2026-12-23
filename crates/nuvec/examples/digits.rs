//! Run the bundled four-bit digit classifier on CPU, Metal or CUDA.
use std::{error::Error, fs::File, io::Read, path::Path};

use nuvec::nn::{QuantizedLinear, relu};
use nuvec::{Array, Device, Quant, io::load_safetensors, with_stream};

const RECORD: usize = 65;
const MAX_BYTES: usize = 1797 * RECORD;

fn inputs(data: &[u8]) -> Result<Array, &'static str> {
    if data.is_empty() || data.len() > MAX_BYTES || !data.len().is_multiple_of(RECORD) {
        return Err("expected 1 to 1797 complete 65-byte digit records");
    }
    let count = data.len() / RECORD;
    let mut pixels = Vec::with_capacity(count * 64);
    for row in data.chunks_exact(RECORD) {
        if row[64] > 9 || row[..64].iter().any(|&v| v > 16) {
            return Err("expected pixels in 0..=16 and labels in 0..=9");
        }
        pixels.extend(row[..64].iter().map(|&v| f32::from(v) / 16.0));
    }
    Ok(Array::from_slice(&pixels, [count as i32, 64]))
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = std::env::args().skip(1);
    let backend = args.next().unwrap_or_else(|| "cpu".into());
    let dir = args.next().unwrap_or_else(|| "site/static/adapter".into());
    if args.next().is_some() {
        return Err("usage: digits [cpu|metal|cuda] [data-directory]".into());
    }
    let device = Device::from_backend(&backend)?;
    let dir = Path::new(&dir);
    let mut data = Vec::new();
    File::open(dir.join("test.bin"))?
        .take(MAX_BYTES as u64 + 1)
        .read_to_end(&mut data)?;
    let scores = with_stream(device, || -> Result<_, Box<dyn Error>> {
        let x = inputs(&data)?;
        let state = load_safetensors(dir.join("classifier.safetensors"))?.tensors;
        let quant = Quant::affine(64, 4);
        let hidden = QuantizedLinear::from_state(&state, "hidden", quant)?;
        let digits = QuantizedLinear::from_state(&state, "digits", quant)?;
        let scores = digits.forward(&relu(&hidden.forward(&x))).check()?;
        if scores.device() != device || scores.shape() != [x.shape()[0], 10] {
            return Err("expected ten scores per digit on the requested device".into());
        }
        Ok(scores.to_vec::<f32>()?)
    })?;
    if !scores.iter().all(|v| v.is_finite()) {
        return Err("non-finite digit score".into());
    }
    let mut correct = 0;
    for (i, (row, logits)) in data
        .chunks_exact(RECORD)
        .zip(scores.chunks_exact(10))
        .enumerate()
    {
        let predicted = (0..10)
            .reduce(|a, b| if logits[b] > logits[a] { b } else { a })
            .unwrap();
        correct += usize::from(predicted == usize::from(row[64]));
        if i < 3 {
            println!("Digit {i}: predicted {predicted}, label {}", row[64]);
        }
    }
    println!("{backend}: {correct}/{} correct", data.len() / RECORD);
    Ok(())
}

#[test]
fn rejects_bad_records() {
    for data in [&[][..], &[0; RECORD - 1], &vec![0; MAX_BYTES + RECORD]] {
        assert!(inputs(data).is_err());
    }
    let mut row = [0; RECORD];
    row[64] = 10;
    assert!(inputs(&row).is_err());
    row[64] = 9;
    row[0] = 17;
    assert!(inputs(&row).is_err());
}
