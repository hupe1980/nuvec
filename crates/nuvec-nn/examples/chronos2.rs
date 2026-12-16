//! Chronos-2 on two independent groups, each a target and a known weather series.
//!
//! `chronos2 model.safetensors cpu|metal output.npy [iterations] [--controls]`
//! writes FP32 [group, target, quantile, time] to a fresh path. See scripts/chronos2.py
//! for the official pipeline comparison. Architecture follows Amazon's Chronos-2
//! (Apache-2.0, chronos-forecasting 2.3.2, chronos/chronos2/{model,layers}.py).

use std::collections::BTreeMap;
use std::fs::File;
use std::io::Read;
use std::time::Instant;

use nuvec::{Array, Device, Stream, default_device, fast, io, ops, set_default_stream};
use nuvec_nn::{Linear, Param, Rope, relu};
use sha2::{Digest, Sha256};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

// amazon/chronos-2, revision 29ec3766d36d6f73f0696f85560a422f50e8498c
const SHA256: &str = "ddcda3c7508bf2528087723e98a20707cc04b7f370ae275a9fd88078ddba4f42";
const HISTORY: usize = 672; // A week ending at 2025-12-30 10:00 UTC, exclusive.
const HORIZON: usize = 56 + 96; // Gap, then December 31.
const PATCH: usize = 16;
const PAST: usize = HISTORY / PATCH;
const FUTURE: usize = HORIZON.div_ceil(PATCH);
const TOKENS: usize = PAST + 1 + FUTURE;
const LEVELS: usize = 21;
const OUTPUT: [usize; 4] = [2, 1, LEVELS, HORIZON];

fn verify(mut reader: impl Read) -> Result<()> {
    let mut hasher = Sha256::new();
    let mut buf = [0; 65536];
    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    if format!("{:x}", hasher.finalize()) != SHA256 {
        return Err("wrong Chronos-2 checkpoint SHA-256".into());
    }
    Ok(())
}

#[derive(Clone, Copy, PartialEq)]
enum Case {
    Baseline,
    Group,
    Weather,
}

struct Batch {
    patches: Array,
    mean: Array,
    scale: Array,
}

fn fixture(case: Case) -> Batch {
    let mut patches = Vec::with_capacity(4 * (TOKENS - 1) * 3 * PATCH);
    let mut means = Vec::new();
    let mut scales = Vec::new();
    for group in 0..2 {
        for weather in [false, true] {
            let values: Vec<_> = (0..HISTORY + FUTURE * PATCH)
                .map(|j| {
                    let i = (34888 - HISTORY + j) as f64;
                    if j >= HISTORY + HORIZON {
                        f32::NAN
                    } else if weather {
                        if case == Case::Weather && group == 0 && j >= HISTORY {
                            0.
                        } else {
                            (8. * (0.117 * i).sin() + (0.031 * i).cos()) as f32
                        }
                    } else if j >= HISTORY || (130..136).contains(&j) {
                        f32::NAN
                    } else {
                        let y = (20. + (0.07 * i + group as f64).sin()) as f32;
                        if case == Case::Group && group == 1 {
                            -y
                        } else {
                            y
                        }
                    }
                })
                .collect();

            // Population moments over observed history only. Future weather reuses them.
            let observed = values[..HISTORY].iter().copied().filter(|x| x.is_finite());
            let n = observed.clone().count() as f32;
            let mean = observed.clone().sum::<f32>() / n;
            let scale = (observed.map(|x| (x - mean).powi(2)).sum::<f32>() / n).sqrt();
            if !weather {
                means.push(mean);
                scales.push(scale);
            }
            // Time, transformed observation and mask are three separate patch channels.
            for (p, chunk) in values.chunks(PATCH).enumerate() {
                patches
                    .extend((0..PATCH).map(|j| ((p * PATCH + j) as f32 - HISTORY as f32) / 8192.));
                patches.extend(chunk.iter().map(|&x| {
                    if x.is_nan() {
                        0.
                    } else {
                        ((x - mean) / scale).asinh()
                    }
                }));
                patches.extend(chunk.iter().map(|x| f32::from(!x.is_nan())));
            }
        }
    }
    Batch {
        patches: Array::from_slice(&patches, [4 * (TOKENS - 1), 3 * PATCH]),
        mean: Array::from_slice(&means, [2, 1, 1, 1]),
        scale: Array::from_slice(&scales, [2, 1, 1, 1]),
    }
}

struct Model(BTreeMap<String, Array>);

impl Model {
    fn weight(&self, name: &str) -> Result<Array> {
        self.0
            .get(name)
            .cloned()
            .ok_or_else(|| format!("missing {name}").into())
    }

    fn linear(&self, name: &str, x: &Array) -> Result<Array> {
        let layer = Linear {
            weight: Param::new(self.weight(&format!("{name}.weight"))?),
            bias: self.0.get(&format!("{name}.bias")).cloned().map(Param::new),
        };
        Ok(layer.forward(x))
    }

    fn embed(&self, name: &str, x: &Array) -> Result<Array> {
        let h = relu(&self.linear(&format!("{name}.hidden_layer"), x)?);
        Ok(self
            .linear(&format!("{name}.output_layer"), &h)?
            .add(self.linear(&format!("{name}.residual_layer"), x)?))
    }

    fn norm(&self, name: &str, x: &Array) -> Result<Array> {
        Ok(fast::rms_norm(
            x,
            &self.weight(&format!("{name}.weight"))?,
            1e-6,
        ))
    }

    fn attention(&self, name: &str, x: &Array, rope: Option<&Rope>) -> Result<Array> {
        let [batch, length, _] = x.shape_n()?;
        let h = self
            .norm(&format!("{name}.layer_norm"), x)?
            .reshape([-1, 768]);
        let heads = |projection: &str| -> Result<Array> {
            Ok(self
                .linear(&format!("{name}.self_attention.{projection}"), &h)?
                .reshape([batch, length, 12, 64])
                .swapaxes(1, 2))
        };
        let rotate = |a: Array| match rope {
            Some(r) => r.forward(&a, 0),
            None => a,
        };
        // Chronos-2 uses unscaled logits and bidirectional attention. Every historical
        // patch in this fixture has observed samples, even the partially masked patch.
        let y = fast::scaled_dot_product_attention(
            &rotate(heads("q")?),
            &rotate(heads("k")?),
            &heads("v")?,
            1.,
            &Default::default(),
        )
        .swapaxes(1, 2)
        .reshape([-1, 768]);
        Ok(x.add(
            self.linear(&format!("{name}.self_attention.o"), &y)?
                .reshape([batch, length, 768]),
        ))
    }

    fn predict(&self, batch: Batch) -> Result<Array> {
        let input = self
            .embed("input_patch_embedding", &batch.patches)?
            .reshape([4, TOKENS - 1, 768]);
        let reg = self.weight("shared.weight")?.i(1).broadcast_to([4, 1, 768]);
        let mut x = ops::concatenate(&[input.i((.., ..PAST)), reg, input.i((.., PAST..))], 1);
        let rope = Rope::new(64);
        for i in 0..12 {
            let layer = format!("encoder.block.{i}.layer");
            x = self.attention(&format!("{layer}.0"), &x, Some(&rope))?;
            // Pack each pair into its own attention batch. Groups never share keys.
            let grouped =
                x.reshape([2, 2, TOKENS, 768])
                    .swapaxes(1, 2)
                    .reshape([2 * TOKENS, 2, 768]);
            x = self
                .attention(&format!("{layer}.1"), &grouped, None)?
                .reshape([2, TOKENS, 2, 768])
                .swapaxes(1, 2)
                .reshape([4, TOKENS, 768]);
            let h = self
                .norm(&format!("{layer}.2.layer_norm"), &x)?
                .reshape([-1, 768]);
            let h = relu(&self.linear(&format!("{layer}.2.mlp.wi"), &h)?);
            x = x.add(
                self.linear(&format!("{layer}.2.mlp.wo"), &h)?
                    .reshape([4, TOKENS, 768]),
            );
        }
        // Only target rows are returned. Remove the eight padded future observations.
        let targets = x
            .reshape([2, 2, TOKENS, 768])
            .i((.., 0, PAST + 1..))
            .reshape([-1, 768]);
        let h = self.norm("encoder.final_layer_norm", &targets)?;
        let raw = self
            .embed("output_patch_embedding", &h)?
            .reshape([2, FUTURE, LEVELS, PATCH])
            .swapaxes(1, 2)
            .reshape([2, 1, LEVELS, FUTURE * PATCH])
            .i((.., .., .., ..HORIZON));
        Ok(raw.sinh().multiply(batch.scale).add(batch.mean))
    }
}

fn checked_output(y: Array) -> Result<Array> {
    if y.shape() != OUTPUT.map(|n| n as i32) || !y.to_vec::<f32>()?.iter().all(|v| v.is_finite()) {
        return Err("incomplete or nonfinite Chronos-2 predictions".into());
    }
    Ok(y)
}

fn main() -> Result<()> {
    let setup = Instant::now();
    let mut args: Vec<_> = std::env::args().skip(1).collect();
    let controls = args.last().is_some_and(|s| s == "--controls");
    if controls {
        args.pop();
    }
    if !(3..=4).contains(&args.len()) {
        return Err(
            "usage: chronos2 model.safetensors cpu|metal output.npy [iterations] [--controls]"
                .into(),
        );
    }
    let iterations = args.get(3).map_or(Ok(10), |s| s.parse::<u32>())?;
    if !(1..=1000).contains(&iterations) {
        return Err("iterations must be in 1..=1000".into());
    }
    let device = match args[1].as_str() {
        "cpu" => Device::cpu(),
        "metal" if default_device() == Device::gpu(0) => Device::gpu(0),
        "metal" => return Err("Metal unavailable".into()),
        _ => return Err("expected cpu or metal".into()),
    };
    set_default_stream(Stream::default_for(device));
    let weights = File::open(&args[0])?;
    if weights.metadata()?.len() != 477_930_472 {
        return Err("wrong Chronos-2 checkpoint length".into());
    }
    verify(weights)?;
    let model = Model(io::load_safetensors(&args[0])?.tensors);
    let run = || checked_output(model.predict(fixture(Case::Baseline))?);
    let mut output = run()?;
    let setup_ns = setup.elapsed().as_nanos();
    let start = Instant::now();
    for _ in 0..iterations {
        output = run()?;
    }
    let elapsed_ns = start.elapsed().as_nanos();
    File::create_new(&args[2])?;
    io::save_npy(&args[2], &output)?;
    // Reuse the checkpoint and Metal pipelines for both untimed controls.
    if controls {
        for (case, name) in [(Case::Group, "group"), (Case::Weather, "weather")] {
            let prediction = checked_output(model.predict(fixture(case))?)?;
            let path = std::path::Path::new(&args[2]).with_extension(format!("{name}.npy"));
            File::create_new(&path)?;
            io::save_npy(path, &prediction)?;
        }
    }
    println!("{elapsed_ns} {setup_ns} {}", env!("CARGO_PKG_VERSION"));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    // threatspec: verifies 143-regression-forecast/SR-001
    #[test]
    fn rejects_wrong_checkpoint_and_bad_predictions() {
        assert!(verify(&b"not Chronos-2"[..]).is_err());
        assert!(checked_output(Array::from_slice(&[0f32], [1])).is_err());
        let mut y = vec![0f32; OUTPUT.iter().product()];
        y[0] = f32::NAN;
        assert!(checked_output(Array::from_slice(&y, OUTPUT)).is_err());
    }

    #[test]
    fn masks_history_and_withholds_all_future_targets() -> Result<()> {
        let batch = fixture(Case::Baseline);
        let patches = batch.patches.to_vec::<f32>()?;
        assert!(patches.iter().all(|v| v.is_finite()));
        for (row, series) in patches.chunks((TOKENS - 1) * 3 * PATCH).enumerate() {
            for (p, patch) in series.chunks(3 * PATCH).enumerate() {
                for j in 0..PATCH {
                    let t = p * PATCH + j;
                    let observed = if row % 2 == 0 {
                        t < HISTORY && !(130..136).contains(&t)
                    } else {
                        t < HISTORY + HORIZON
                    };
                    assert_eq!(patch[2 * PATCH + j], f32::from(observed));
                    if !observed {
                        assert_eq!(patch[PATCH + j], 0.);
                    }
                }
            }
        }
        Ok(())
    }
}
