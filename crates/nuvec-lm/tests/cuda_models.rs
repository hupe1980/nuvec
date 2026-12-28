//! Every model family on CUDA against the CPU and mlx-lm.

#![cfg(target_os = "linux")]

use std::collections::BTreeMap;

use nuvec::{Array, DType, Device, with_stream};
use nuvec_lm::{GenerateOptions, generate, load_model};
use nuvec_nn::Module;

#[path = "common/fixture.rs"]
mod fixtures;

/// The models of `tests/fixtures`.
const MODELS: &[&str] = &[
    "qwen3_f32",
    "llama_bf16",
    "llama_gptq",
    "qwen2_q4",
    "qwen3_awq",
    "qwen3_gptq8_v2",
    "qwen3_mxfp4",
    "qwen3_moe_f32",
    "qwen3_moe_q4",
    "qwen3_moe_mxfp4",
    "gpt_oss_f32",
    "gpt_oss_bf16",
    "gpt_oss_q4",
    "gpt_oss_mxfp4",
    "gemma4_e_f32",
    "gemma2_f32",
    "gemma3_f32",
    "ministral3_f32",
    "gemma4_moe_q4",
    "granite4_dense_f32",
    "lfm2_f32",
    "qwen3_5_f32",
    "qwen3_5_bf16",
    "qwen4_moe_f32",
];

/// Widens half types to float32, where a rounding step cannot send a token to another expert.
fn widen(model: &mut nuvec_lm::Model) -> nuvec::Result<bool> {
    let half = |t: &Array| matches!(t.dtype(), DType::F16 | DType::BF16);
    let tensors = model.parameters();
    let halves = tensors.iter().any(|(_, t)| half(t));
    let wide = tensors.into_iter().map(|(name, t)| {
        let t = if half(&t) { t.astype(DType::F32) } else { t };
        (name, t)
    });
    model.load_weights(wide.collect::<BTreeMap<_, _>>())?;
    Ok(halves)
}

/// The largest difference relative to the largest of `want`.
fn error(got: &[f32], want: &[f32]) -> f32 {
    let scale = want.iter().fold(1f32, |m, x| m.max(x.abs()));
    let pairs = got.iter().zip(want);
    pairs.fold(0f32, |m, (a, b)| m.max((a - b).abs())) / scale
}

fn check(cuda: Device, name: &str) -> Result<(), String> {
    let (dir, prompt, logits, shape, greedy) = fixtures::fixture(name);
    let failed = |e: nuvec::Error| e.to_string();
    let run = |device: Device, wide: bool| {
        with_stream(device, || -> nuvec::Result<_> {
            let mut model = load_model(&dir)?;
            let halves = wide && widen(&mut model)?;
            let tokens = Array::from_slice(&prompt, [1, prompt.len()]);
            let y = model.forward(&tokens, &mut model.new_cache());
            assert_eq!(y.shape(), shape, "{name}");
            let y = y.astype(DType::F32).to_vec::<f32>()?;
            let options = GenerateOptions {
                max_tokens: greedy.len(),
                ..Default::default()
            };
            let ids: Vec<u32> =
                generate(&model, &prompt, options)?.collect::<nuvec::Result<_>>()?;
            Ok((y, ids, halves))
        })
    };
    let (want, tokens, halves) = run(Device::cpu(), true).map_err(failed)?;
    let (got, ids, _) = run(cuda, true).map_err(failed)?;
    let off = error(&got, &want);
    if off.is_nan() || off > 1e-4 {
        return Err(format!("logit error {off} from the CPU in float32"));
    }
    if ids != tokens {
        return Err(format!("tokens {ids:?}, CPU {tokens:?}"));
    }
    // In the checkpoint's types: full precision equals mlx-lm.
    let (got, ids, _) = run(cuda, false).map_err(failed)?;
    let off = error(&got, &logits);
    if !got.iter().all(|x| x.is_finite()) || !halves && off > 1e-4 {
        return Err(format!("logit error {off} from mlx-lm"));
    }
    if !halves && ids != greedy {
        return Err(format!("tokens {ids:?}, mlx-lm {greedy:?}"));
    }
    Ok(())
}

#[test]
fn families_match_mlx_lm() {
    let device = match Device::cuda(0) {
        Ok(device) => device,
        Err(e) if std::env::var("NUVEC_REQUIRE_GPU").as_deref() == Ok("1") => panic!("{e}"),
        Err(_) => return,
    };
    let failures: Vec<String> = MODELS
        .iter()
        .filter_map(|&name| check(device, name).err().map(|e| format!("{name}: {e}")))
        .collect();
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
