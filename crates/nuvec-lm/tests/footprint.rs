//! Predicted footprints against measured peak memory.
use nuvec_lm::{GenerateOptions, footprint, generate, load_model, resolve};

/// The fixtures' footprints add up and grow with the context.
#[test]
fn fixtures() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    for name in [
        "qwen3_f32",
        "qwen3_5_q4",
        "gemma4_e_bf16",
        "gemma3_text_bf16",
        "gemma2_bf16",
        "gpt_oss_q4",
        "lfm2_q4",
        "qwen4_moe_q4",
    ] {
        let path = dir.join(name);
        let path = path.to_str().unwrap();
        let short = footprint(path, 16).unwrap();
        let long = footprint(path, 4096).unwrap();
        let f = long;
        assert_eq!(
            f.total,
            f.weights + f.kv + f.recurrent + f.scratch,
            "{name}"
        );
        assert!(f.weights > 0 && f.kv > 0 && f.kv_per_token > 0, "{name}");
        assert!(long.kv > short.kv, "{name}");
        assert_eq!(long.recurrent, short.recurrent, "{name}");
        assert!(nuvec_io::json::parse(f.to_json().as_bytes()).is_ok());
    }
}

/// Each cached model in `NUVEC_FOOTPRINT_MODELS` (comma-separated Hub ids) is predicted
/// within 5% of its measured peak at `NUVEC_FOOTPRINT_CONTEXT` positions (4,096).
#[test]
#[ignore = "needs cached Hub models and a GPU"]
fn within_five_percent_of_peak() {
    let context: usize = std::env::var("NUVEC_FOOTPRINT_CONTEXT")
        .ok()
        .and_then(|c| c.parse().ok())
        .unwrap_or(4096);
    const GENERATED: usize = 16;
    let models = std::env::var("NUVEC_FOOTPRINT_MODELS")
        .unwrap_or_else(|_| "mlx-community/Qwen3-0.6B-4bit".into());
    let mut failed = Vec::new();
    for id in models.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        let predicted = footprint(id, context).unwrap();
        let model = load_model(resolve(id).unwrap()).unwrap();
        let vocab = model.config.vocab_size as u64;
        let ids: Vec<u32> = (0..(context - GENERATED) as u64)
            .map(|i| ((i.wrapping_mul(2_654_435_761) >> 7) % vocab) as u32)
            .collect();
        let options = |max_tokens| GenerateOptions {
            max_tokens,
            ignore_eos: true,
            ..Default::default()
        };
        for t in generate(&model, &ids[..16], options(4)).unwrap() {
            t.unwrap();
        }
        nuvec::memory::clear_cache();
        nuvec::memory::reset_peak_memory();
        for t in generate(&model, &ids, options(GENERATED)).unwrap() {
            t.unwrap();
        }
        let peak = nuvec::memory::peak_memory() as f64;
        let error = (predicted.total as f64 - peak) / peak * 100.0;
        let gb = |b: u64| b as f64 / 1e9;
        println!(
            "{id}: peak {:.3} GB, predicted {:.3} GB ({error:+.1}%): weights {:.3}, kv {:.3}, \
             recurrent {:.3}, scratch {:.3}",
            peak / 1e9,
            gb(predicted.total),
            gb(predicted.weights),
            gb(predicted.kv),
            gb(predicted.recurrent),
            gb(predicted.scratch),
        );
        if error.abs() > 5.0 {
            failed.push(id.to_owned());
        }
        drop(model);
        nuvec::memory::clear_cache();
    }
    assert!(failed.is_empty(), "over 5%: {failed:?}");
}
