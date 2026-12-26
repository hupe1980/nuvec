//! Qwen 4 (`qwen4_moe`) against mlx-lm's recorded logits and tokens, and its caches: split
//! prompts, rollback, batches, and the layouts checkpoints come in (tiny random fixtures).

#![cfg(target_os = "macos")]

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use nuvec::{Array, DType, Device, Stream, ops, set_default_stream};
use nuvec_lm::{Config, KvCache, KvQuant, Model, load_model};

const FIXTURES: [&str; 3] = ["qwen4_moe_f32", "qwen4_moe_bf16", "qwen4_moe_q4"];

fn gpu() -> bool {
    set_default_stream(Stream::default_for(Device::gpu(0)));
    let ok = (&Array::from(1.0f32) + 1.0).eval().is_ok();
    if !ok {
        eprintln!("skipped: no Metal device");
    }
    ok
}

fn dir(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}

fn read(path: &Path) -> BTreeMap<String, Array> {
    nuvec_io::load_safetensors(path).unwrap().tensors
}

fn values(a: &Array) -> Vec<f32> {
    a.astype(DType::F32).to_vec().unwrap()
}

fn tokens(ids: &[i32]) -> Array {
    Array::from_slice(ids, [1, ids.len() as i32])
}

/// The largest difference over the largest reference value.
fn error(a: &Array, b: &Array) -> f32 {
    let (a, b) = (values(a), values(b));
    assert_eq!(a.len(), b.len());
    let top = b.iter().fold(0f32, |m, x| m.max(x.abs()));
    let worst = a.iter().zip(&b).map(|(x, y)| (x - y).abs());
    worst.fold(0f32, |m, d| if d <= m { m } else { d }) / top
}

/// Half precision rounds differently on GPUs other than the M4 Pro of the recording, and these
/// random models enlarge it (the CPU's logits are up to 9% off). `gpu_ops.rs` checks each
/// operation there.
fn tolerance(name: &str) -> f32 {
    let recorded = nuvec::metal::device_info().is_some_and(|d| d.architecture == "applegpu_g16s");
    match (name.ends_with("f32"), recorded) {
        (true, _) => 2e-5,
        (false, true) => 3e-2,
        (false, false) => 0.2,
    }
}

#[test]
fn matches_mlx_lm() {
    if !gpu() {
        return;
    }
    for name in FIXTURES {
        let model = load_model(dir(name)).unwrap();
        let want = read(&dir(name).join("expected.safetensors"));
        for case in ["short", "long"] {
            let of = |k: &str| &want[&format!("{case}_{k}")];
            let prompt: Vec<i32> = of("prompt").to_vec().unwrap();
            let whole = model.forward_uncached(&tokens(&prompt));
            let e = error(&whole, of("logits"));
            assert!(e <= tolerance(name), "{name} {case}: prompt {e}");

            // The recorded tokens as input, so that one near tie does not end the test.
            let mut cache = model.new_cache();
            let mut step = model.forward(&tokens(&prompt), &mut cache);
            for (i, token) in of("tokens").to_vec::<i32>().unwrap().iter().enumerate() {
                let logits = step.i((0, -1));
                let e = error(&logits, &of("steps").i(i as i32));
                assert!(e <= tolerance(name), "{name} {case}: step {i} {e}");
                if name.ends_with("f32") {
                    assert_eq!(logits.argmax(-1).item::<u32>().unwrap() as i32, *token);
                }
                step = model.forward(&tokens(&[*token]), &mut cache);
            }
        }
    }
}

fn long_prompt() -> Vec<i32> {
    let want = read(&dir("qwen4_moe_f32").join("expected.safetensors"));
    want["long_prompt"].to_vec().unwrap()
}

fn last(model: &Model, ids: &[i32], cache: &mut [KvCache]) -> Array {
    let logits = model.forward(&tokens(ids), cache).i((0, -1));
    logits.eval().unwrap();
    logits
}

/// A prompt gives the same logits in pieces of any size: below, across and past the
/// index's budget, and at any place within a block.
#[test]
fn split_prompts_equal_whole_ones() {
    if !gpu() {
        return;
    }
    let model = load_model(dir("qwen4_moe_f32")).unwrap();
    let prompt = long_prompt();
    let whole = last(&model, &prompt, &mut model.new_cache());
    for piece in [1, 3, 7, 16, 17, 40] {
        let mut cache = model.new_cache();
        let steps = prompt.chunks(piece);
        let split = steps.map(|p| last(&model, p, &mut cache)).last().unwrap();
        let e = error(&split, &whole);
        assert!(e <= 2e-5, "pieces of {piece}: {e}");
    }
}

/// Rolling back rejected tokens leaves the caches as if they had never been read.
#[test]
fn rolled_back_tokens_leave_no_trace() {
    if !gpu() {
        return;
    }
    let model = load_model(dir("qwen4_moe_f32")).unwrap();
    let prompt = long_prompt();
    // Within the budget, across it, and past it.
    for at in [9usize, 14, 30, 47] {
        for kept in 1..6 {
            let mut plain = model.new_cache();
            let _ = last(&model, &prompt[..at + kept], &mut plain);
            let want = [51, 7, 64].map(|t| last(&model, &[t], &mut plain));

            let mut cache = model.new_cache();
            let _ = last(&model, &prompt[..at], &mut cache);
            cache.iter_mut().for_each(|c| c.keep_steps(true));
            let mut draft = prompt[at..at + kept].to_vec();
            draft.resize(6, 99);
            let _ = last(&model, &draft, &mut cache);
            for c in &mut cache {
                c.trim(6 - kept).unwrap();
                c.keep_steps(false);
            }
            for (want, t) in want.iter().zip([51, 7, 64]) {
                let e = error(&last(&model, &[t], &mut cache), want);
                assert!(e <= 2e-5, "{kept} of 6 tokens kept after {at}: {e}");
            }
        }
    }
}

#[test]
fn batches_equal_single_sequences() {
    if !gpu() {
        return;
    }
    let model = load_model(dir("qwen4_moe_f32")).unwrap();
    let a = long_prompt();
    let b: Vec<i32> = a.iter().rev().copied().collect();
    let mut cache = model.new_cache();
    let both = ops::concatenate(&[tokens(&a), tokens(&b)], 0);
    let first = model.forward(&both, &mut cache);
    let next = model.forward(&Array::from_slice(&[5, 80], [2, 1]), &mut cache);
    for (row, (ids, t)) in [(&a, 5), (&b, 80)].into_iter().enumerate() {
        let mut cache = model.new_cache();
        let row = row as i32;
        let e = error(&first.i((row, -1)), &last(&model, ids, &mut cache));
        assert!(e <= 2e-5, "row {row}: {e}");
        let e = error(&next.i((row, -1)), &last(&model, &[t], &mut cache));
        assert!(e <= 2e-5, "row {row}, next token: {e}");
    }
}

/// Quantized keys and values are read through the index's mask.
#[test]
fn quantized_caches_follow_the_index() {
    if !gpu() {
        return;
    }
    let model = load_model(dir("qwen4_moe_f32")).unwrap();
    let prompt = long_prompt();
    let mut plain = model.new_cache();
    let mut cache = model.new_cache();
    let _ = last(&model, &prompt, &mut plain);
    let _ = last(&model, &prompt, &mut cache);
    let quant = KvQuant {
        group_size: 32,
        ..KvQuant::default()
    };
    cache
        .iter_mut()
        .for_each(|c| c.to_quantized(quant).unwrap());
    for t in [51, 7, 64] {
        let want = last(&model, &[t], &mut plain);
        let e = error(&last(&model, &[t], &mut cache), &want);
        assert!(e <= 2e-2, "{e}");
    }
}

/// `weights` and the fixture's configuration in a directory of their own.
fn checkpoint(name: &str, weights: &BTreeMap<String, Array>) -> PathBuf {
    let out = std::env::temp_dir().join(format!("nuvec-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&out).unwrap();
    std::fs::copy(
        dir("qwen4_moe_f32").join("config.json"),
        out.join("config.json"),
    )
    .unwrap();
    let list: Vec<(&str, &Array)> = weights.iter().map(|(k, a)| (k.as_str(), a)).collect();
    nuvec_io::save_safetensors(out.join("model.safetensors"), &list, &[]).unwrap();
    out
}

/// The fixture's weights as mlx-vlm (`vlm`) or Hugging Face stores them.
fn stored(vlm: bool) -> BTreeMap<String, Array> {
    let mut out = BTreeMap::new();
    let mut tables = Vec::new();
    for (k, v) in read(&dir("qwen4_moe_f32").join("model.safetensors")) {
        let k = match (k.strip_prefix("model."), vlm) {
            (Some(rest), false) => format!("model.language_model.{rest}"),
            (None, false) => k,
            (_, true) => format!("language_model.{k}"),
        };
        let norm = k.contains("_norm.weight") || k.contains(".norm_") || k.contains("_layernorm.");
        if k.contains(".ngram_embedding.") {
            tables.push(v);
        } else if norm {
            out.insert(k, v.subtract(1.0));
        } else if k.ends_with("conv1d.weight") && !vlm {
            out.insert(k, v.transpose([0, 2, 1]));
        } else if k.contains("input_mix_weight_down") && v.shape()[0] == 36 {
            let factors = k.replace("input_mix_weight_down", "block_inject_weight");
            out.insert(factors, v.i(32..));
            out.insert(k, v.i(..32));
        } else {
            out.insert(k, v);
        }
    }
    let base = match vlm {
        true => "language_model.model.layers.1.ple.ple_embedding",
        false => "model.language_model.layers.1.ple.ple_embedding",
    };
    // 198 rows of two tables, padded to 208, in 4 shards.
    tables.push(ops::zeros([10, 32], DType::F32));
    let rows = ops::concatenate(&tables, 0);
    for (i, shard) in rows.split(4, 0).into_iter().enumerate() {
        let sep = if vlm { "shards." } else { "shard_" };
        out.insert(format!("{base}.ngram_embedding.{sep}{i}.weight"), shard);
    }
    let sizes = Array::from_slice(&[97i64, 101], [2]);
    out.insert(format!("{base}.ngram_heads_vocab_sizes"), sizes);
    let offsets = Array::from_slice(&[0i64, 97], [2]);
    out.insert(format!("{base}.ngram_heads_offsets"), offsets);
    out.insert("mtp.norm.weight".into(), ops::ones([64], DType::F32));
    out
}

#[test]
fn loads_every_layout() {
    if !gpu() {
        return;
    }
    let prompt = tokens(&long_prompt());
    let want = load_model(dir("qwen4_moe_f32"))
        .unwrap()
        .forward_uncached(&prompt);
    for vlm in [true, false] {
        let path = checkpoint(&format!("layout-{vlm}"), &stored(vlm));
        let model = load_model(&path).unwrap();
        let e = error(&model.forward_uncached(&prompt), &want);
        std::fs::remove_dir_all(&path).unwrap();
        assert!(e <= 2e-5, "mlx-vlm {vlm}: {e}");
    }
}

/// A checkpoint whose hash differs from its configuration's is refused, not read wrongly.
#[test]
fn a_foreign_hash_is_refused() {
    let mut weights = stored(true);
    let name = "language_model.model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes";
    weights.insert(name.into(), Array::from_slice(&[97i64, 103], [2]));
    let path = checkpoint("hash", &weights);
    let e = load_model(&path).unwrap_err().to_string();
    std::fs::remove_dir_all(&path).unwrap();
    assert!(
        e.contains("ngram_heads_vocab_sizes") && e.contains("103"),
        "{e}"
    );
}

#[test]
fn bad_configurations_name_their_setting() {
    let text = std::fs::read_to_string(dir("qwen4_moe_f32").join("config.json")).unwrap();
    let parse = |t: &str| Config::from_json(&nuvec_io::json::parse(t.as_bytes()).unwrap());
    parse(&text).unwrap();
    for (from, to, named) in [
        ("\"hc_count\": 4", "\"hc_count\": 0", "hc_count"),
        (
            "\"indexer_budget\": 16",
            "\"indexer_budget\": 18",
            "indexer_budget",
        ),
        (
            "\"indexer_compress_ratio\": 4",
            "\"indexer_compress_ratio\": 0",
            "indexer_compress_ratio",
        ),
        (
            "\"indexer_kv_heads\": 1",
            "\"indexer_kv_heads\": 2",
            "indexer_kv_heads",
        ),
        ("\"ngram_size\": 3", "\"ngram_size\": 1", "ngram_size"),
        (
            "\"ple_embed_dim\": 64",
            "\"ple_embed_dim\": 63",
            "ple_embed_dim",
        ),
        (
            "\"ngram_vocab_size_base\": 97",
            "\"ngram_vocab_size_base\": 99999999999",
            "ngram_vocab_size_base",
        ),
        ("\"eos_token_id\": 2,", "", "eos_token_id"),
        ("\"sigmoid\"", "\"tanh\"", "tanh"),
        ("   2\n  ]", "   4\n  ]", "ple_layer_ids"),
        ("   2\n  ]", "   0\n  ]", "ple_layer_ids"),
    ] {
        let changed = text.replacen(from, to, 1);
        assert_ne!(changed, text, "{from}");
        let e = parse(&changed).unwrap_err().to_string();
        assert!(e.contains(named), "{to}: {e}");
    }
}

/// Right and wrong drafts leave the tokens as they are.
#[test]
fn drafts_keep_the_tokens() {
    use nuvec_lm::{
        Draft, DraftPolicy, Drafter, GenerateOptions, MtpDrafter, generate, speculative_generate,
    };
    struct Fixed(Vec<u32>, usize);
    impl Drafter for Fixed {
        fn draft(&mut self, _: &Model, context: &[u32], max: usize) -> nuvec::Result<Draft> {
            let next = self.0.iter().skip(context.len() - self.1).take(max);
            Ok(Draft::from_tokens(&next.copied().collect::<Vec<u32>>()))
        }
    }
    if !gpu() {
        return;
    }
    let mut model = load_model(dir("qwen4_moe_f32")).unwrap();
    model.config.mtp_layers = 1;
    let head = dir("qwen4_moe_f32").join("mtp.safetensors");
    model.attach_mtp(head).unwrap();
    let long: Vec<u32> = long_prompt().iter().map(|&t| t as u32).collect();
    // Within the index's budget, across it, and past it.
    for prompt in [&long[..5], &long[..12], &long[..]] {
        let options = GenerateOptions {
            max_tokens: 24,
            row_exact: true,
            ..Default::default()
        };
        let want: Vec<u32> = generate(&model, prompt, options.clone())
            .unwrap()
            .collect::<nuvec::Result<_>>()
            .unwrap();
        for shift in [0, 1] {
            let tokens = want.iter().map(|t| (t + shift) % 128).collect();
            let drafter = Box::new(Fixed(tokens, prompt.len()));
            let policy = DraftPolicy::Fixed(4);
            let mut g =
                speculative_generate(&model, prompt, options.clone(), drafter, policy).unwrap();
            let ids: Vec<u32> = g.by_ref().collect::<nuvec::Result<_>>().unwrap();
            assert_eq!(ids, want, "{} tokens, shift {shift}", prompt.len());
            let stats = g.stats();
            assert_eq!(stats.accepted, if shift == 0 { stats.drafted } else { 0 });
        }
        for policy in [1, 3, 4]
            .map(DraftPolicy::Fixed)
            .into_iter()
            .chain([DraftPolicy::Auto])
        {
            let drafter = MtpDrafter::new(&model).unwrap();
            let g = speculative_generate(&model, prompt, options.clone(), drafter, policy);
            let ids: Vec<u32> = g.unwrap().collect::<nuvec::Result<_>>().unwrap();
            assert_eq!(ids, want, "{} tokens, {policy:?}", prompt.len());
        }
    }
}

/// A model with a prediction head drafts by itself with the same greedy tokens, ends as
/// plain generation does, and outlives its model's handle; requests that must repeat, and
/// models without a head, never draft.
#[test]
fn a_prediction_head_drafts_by_itself() {
    use nuvec_lm::{FinishReason, GenerateOptions, Sampler, generate};
    if !gpu() {
        return;
    }
    let mut model = load_model(dir("qwen4_moe_f32")).unwrap();
    let prompt: Vec<u32> = long_prompt().iter().map(|&t| t as u32).collect();
    let options = |max_tokens| GenerateOptions {
        max_tokens,
        ignore_eos: true,
        ..Default::default()
    };
    let headless = model.generate(&prompt, options(2)).unwrap();
    assert!(headless.draft_stats().is_none());
    drop(headless);
    model.config.mtp_layers = 1;
    let head = dir("qwen4_moe_f32").join("mtp.safetensors");
    model.attach_mtp(head).unwrap();
    for n in [0, 1, 24] {
        let want: Vec<u32> = generate(&model, &prompt, options(n))
            .unwrap()
            .collect::<nuvec::Result<_>>()
            .unwrap();
        let mut g = model
            .clone()
            .generate(&prompt, options(n))
            .unwrap()
            .into_owned();
        let ids: Vec<u32> = g.by_ref().collect::<nuvec::Result<_>>().unwrap();
        assert_eq!(ids, want);
        assert_eq!(g.finish_reason(), Some(&FinishReason::Length));
        assert_eq!(g.draft_stats().unwrap().drafted > 0, n == 24);
    }
    let sampler = Sampler {
        temperature: 0.7,
        ..Default::default()
    };
    let sampled = GenerateOptions {
        sampler,
        ..options(4)
    };
    let seeded = GenerateOptions {
        seed: Some(7),
        ..sampled.clone()
    };
    let exact = GenerateOptions {
        row_exact: true,
        ..options(4)
    };
    for (options, drafts) in [(sampled, true), (seeded, false), (exact, false)] {
        let mut g = model.generate(&prompt, options).unwrap();
        assert_eq!(g.by_ref().count(), 4);
        assert_eq!(g.draft_stats().is_some(), drafts);
    }
    let outside = model.config.vocab_size as u32;
    assert!(model.generate(&[1, outside], options(1)).is_err());
}

/// N-gram tables with fewer rows than the configuration addresses, and prediction-head weights
/// of another model, are errors that name the tensor.
#[test]
fn tables_and_heads_that_do_not_fit_are_named() {
    let refused = |name: &str, weights: &BTreeMap<String, Array>, named: &str| {
        let path = checkpoint(name, weights);
        let config = std::fs::read_to_string(path.join("config.json")).unwrap();
        let config = config.replacen(
            "\"hc_count\"",
            "\"mtp_num_hidden_layers\": 1, \"hc_count\"",
            1,
        );
        std::fs::write(path.join("config.json"), config).unwrap();
        let e = load_model(&path).unwrap_err().to_string();
        std::fs::remove_dir_all(&path).unwrap();
        assert!(e.contains(named), "{name}: {e}");
    };
    let mut weights = stored(true);
    weights.retain(|k, _| !k.contains("shards.3"));
    refused("short-table", &weights, "ngram_embedding");

    let head = read(&dir("qwen4_moe_f32").join("mtp.safetensors"));
    let name = "mtp.fc_hidden.weight";
    let mut weights = stored(false);
    weights.retain(|k, _| !k.starts_with("mtp."));
    weights.extend(head);
    let narrow = weights[name].i((.., ..8));
    weights.insert(name.into(), narrow);
    refused("narrow-head", &weights, "fc_hidden");
}

/// The multi-token-prediction head's logits after a prompt, and after one more token from its
/// own state, equal the head built from mlx-lm's layers: attached from the original layout,
/// and loaded with a checkpoint that has it.
#[test]
fn the_prediction_head_matches_mlx_lm_s_layers() {
    if !gpu() {
        return;
    }
    let path = dir("qwen4_moe_f32");
    let want = read(&path.join("mtp_expected.safetensors"));
    let mut attached = load_model(&path).unwrap();
    assert!(!attached.has_mtp());
    attached.config.mtp_layers = 1;
    attached.attach_mtp(path.join("mtp.safetensors")).unwrap();

    // The whole checkpoint in Hugging Face's layout.
    let mut weights = stored(false);
    weights.retain(|k, _| !k.starts_with("mtp."));
    weights.extend(read(&path.join("mtp.safetensors")));
    let whole = checkpoint("mtp", &weights);
    let config = std::fs::read_to_string(whole.join("config.json")).unwrap();
    let config = config.replacen(
        "\"hc_count\"",
        "\"mtp_num_hidden_layers\": 1, \"hc_count\"",
        1,
    );
    std::fs::write(whole.join("config.json"), config).unwrap();
    let loaded = load_model(&whole).unwrap();
    assert!(loaded.has_mtp());

    for model in [attached, loaded] {
        let prompt = long_prompt();
        let ids = tokens(&prompt);
        let n = prompt.len() as i32;
        let (_, hidden) = model.forward_hidden(&ids, &mut model.new_cache());
        let mut cache = model.new_mtp_cache();
        let h = model.mtp_forward(
            &ids.i((.., 1..n)),
            &hidden.i((.., 0..n - 1, ..)),
            &mut cache,
        );
        let first = model.mtp_logits(&h);
        let e = error(&first, &want["first"]);
        assert!(e <= 2e-5, "after the prompt: {e}");
        let token = first.i((.., n - 2)).argmax(-1).reshape([1, 1]);
        let h = model.mtp_forward(&token, &h.i((.., n - 2.., ..)), &mut cache);
        let e = error(&model.mtp_logits(&h), &want["second"]);
        assert!(e <= 2e-5, "after its own token: {e}");
    }
    std::fs::remove_dir_all(&whole).unwrap();
}

/// A checkpoint that quantizes a hyper-connection's factors in other bits than its mix loads,
/// with the two as layers of their own.
#[test]
fn factors_quantized_unlike_their_mix_stay_apart() {
    if !gpu() {
        return;
    }
    let prompt = tokens(&long_prompt());
    let mut results = Vec::new();
    for bits in [8, 6] {
        let mut weights = stored(true);
        let mut layers = String::new();
        for name in weights.keys().cloned().collect::<Vec<_>>() {
            let base = name.strip_suffix(".weight").unwrap_or(&name);
            let bits = match base.rsplit('.').next() {
                Some("block_inject_weight") => bits,
                Some("input_mix_weight_down") => 8,
                _ => continue,
            };
            let quant = nuvec::Quant::affine(32, bits);
            let q = weights[&name].quantize(quant);
            weights.insert(format!("{base}.weight"), q.weight);
            weights.insert(format!("{base}.scales"), q.scales);
            weights.insert(format!("{base}.biases"), q.biases.unwrap());
            layers += &format!(", \"{base}\": {{\"group_size\": 32, \"bits\": {bits}}}");
        }
        let path = checkpoint(&format!("apart-{bits}"), &weights);
        let config = std::fs::read_to_string(path.join("config.json")).unwrap();
        let quantization =
            format!("{{\"quantization\": {{\"group_size\": 32, \"bits\": 8{layers}}},");
        std::fs::write(
            path.join("config.json"),
            config.replacen('{', &quantization, 1),
        )
        .unwrap();
        let logits = load_model(&path).unwrap().forward_uncached(&prompt);
        logits.eval().unwrap();
        std::fs::remove_dir_all(&path).unwrap();
        results.push(logits);
    }
    let want = load_model(dir("qwen4_moe_f32"))
        .unwrap()
        .forward_uncached(&prompt);
    for (logits, bits) in results.iter().zip([8, 6]) {
        let e = error(logits, &want);
        assert!(e <= 0.1, "factors in {bits} bits: {e}");
    }
}
