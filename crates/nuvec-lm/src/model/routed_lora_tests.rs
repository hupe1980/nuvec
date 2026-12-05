//! Checked against mlx-lm 0.32.2 LoRASwitchLinear with nonzero factors and biased bases.
use super::{RoutedLora, SwitchBase};
use crate::lora::LoraParams;
use nuvec::{Array, Device, Param, Quant, Result};
use nuvec_nn::Module;
use std::path::Path;

fn compare(got: &Array, expected: &Array, what: &str) -> Result<()> {
    assert_eq!(got.shape(), expected.shape(), "{what}");
    for (i, (g, e)) in got
        .to_vec::<f32>()?
        .into_iter()
        .zip(expected.to_vec::<f32>()?)
        .enumerate()
    {
        assert!(
            (g - e).abs() <= 3e-4 * (1.0 + e.abs()),
            "{what}[{i}] {g} vs {e}"
        );
    }
    Ok(())
}

fn oracle() -> Result<()> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/adapters_qwen3_moe/layer.safetensors");
    let t = nuvec::io::load_safetensors(path)?.tensors;
    for kind in ["dense", "packed"] {
        let bias = Some(Param::new(t["bias"].clone()));
        let linear = if kind == "dense" {
            SwitchBase::Dense {
                weight: Param::new(t["weight"].clone()),
                bias,
            }
        } else {
            SwitchBase::Quantized {
                weight: t["packed_weight"].clone(),
                scales: t["scales"].clone(),
                biases: Some(t["biases"].clone()),
                global_scale: None,
                quant: Quant::affine(32, 4),
                bias,
            }
        };
        let mut layer = RoutedLora::new(
            linear,
            LoraParams {
                rank: 3,
                scale: 1.5,
                dropout: 0.4,
            },
        )?;
        layer.train(false);
        for sorted in [false, true] {
            let tag = format!("{kind}_{}", if sorted { "sorted" } else { "unsorted" });
            let read = |key| &t[&format!("{tag}_{key}")];
            let primals = (read("x").clone(), t["a"].clone(), t["b"].clone());
            let (out, (dx, da, db)) = nuvec::vjp(
                |(x, a, b): &(Array, Array, Array)| {
                    layer.lora_a = Param::new(a.clone());
                    layer.lora_b = Param::new(b.clone());
                    layer.forward(x, read("routes"), sorted)
                },
                &primals,
                read("cot"),
            )?;
            for (name, value) in [("y", &out), ("dx", &dx), ("da", &da), ("db", &db)] {
                compare(value, read(name), &format!("{tag} {name}"))?;
            }
            for factor_grad in [da, db] {
                assert!(
                    factor_grad.i(3).to_vec::<f32>()?.iter().all(|&v| v == 0.0),
                    "{tag}: cold expert"
                );
            }
        }
        // In training mode the dropout touches only the update. A zero B must still
        // reproduce the biased frozen base exactly.
        let x = &t["x"];
        let routes = &t["routes"];
        layer.lora_a = Param::new(t["a"].clone());
        layer.lora_b = Param::new(t["b"].clone());
        let evaluation = layer.forward(x, routes, false).to_vec::<f32>()?;
        nuvec::random::seed(126);
        layer.train(true);
        assert_ne!(layer.forward(x, routes, false).to_vec::<f32>()?, evaluation);
        layer.lora_b = Param::new(t["b"].zeros_like());
        assert_eq!(
            layer.forward(x, routes, false).to_vec::<f32>()?,
            layer.linear.forward(x, routes, false).to_vec::<f32>()?
        );
    }
    Ok(())
}

#[test]
fn routed_expert_vjp_cpu() -> Result<()> {
    nuvec::with_stream(Device::cpu(), oracle)
}

#[test]
#[cfg(target_os = "macos")]
fn routed_expert_vjp_metal() -> Result<()> {
    nuvec::with_stream(Device::gpu(0), || {
        if Array::from(1f32).add(1.0).eval().is_err()
            && std::env::var("NUVEC_REQUIRE_GPU").as_deref() != Ok("1")
        {
            return Ok(());
        }
        oracle()
    })
}
