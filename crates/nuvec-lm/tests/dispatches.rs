//! GPU dispatches of serving: one decode step of several contexts and of one. One test, so no
//! other evaluation encodes while it counts; skipped without a Metal device.

#![cfg(target_os = "macos")]

use std::path::PathBuf;

use nuvec::{Array, Device, Stream, set_default_stream};
use nuvec_lm::{Context, Hidden, Model, load_model};

/// The dispatches `f` encodes.
fn dispatches<T>(f: impl FnOnce() -> T) -> (T, u64) {
    let before = nuvec::__gpu_dispatches();
    let out = f();
    (out, nuvec::__gpu_dispatches() - before)
}

#[test]
fn a_step_of_contexts_takes_the_dispatches_of_one() {
    set_default_stream(Stream::default_for(Device::gpu(0)));
    if (&Array::from(1.0f32) + 1.0).eval().is_err() {
        eprintln!("skipped: no Metal device");
        return;
    }
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/qwen3_h64_f32");
    let tokens: Vec<u32> = (0..48).map(|t| t % 100 + 1).collect();
    let next: Vec<u32> = (0..8).map(|r| r + 3).collect();
    // Contexts attend together: more of them take no more kernels.
    let decode = |model: &Model, n: usize| {
        let mut contexts: Vec<Context> = (0..n)
            .map(|i| {
                let mut context = Context::new(model);
                context.read(model, &tokens[i..i + 5 + i], 64).unwrap();
                context
            })
            .collect();
        let tokens = Array::from_slice(&next[..n], [n as i32]);
        let mut step = || {
            let mut each: Vec<&mut Context> = contexts.iter_mut().collect();
            let step = Context::decode(model, &mut each, &tokens, Hidden::None).unwrap();
            step.logits.eval().unwrap();
        };
        // The first allocates nothing new; the second is counted.
        step();
        dispatches(step).1
    };
    for name in ["qwen3_h64_f32", "gemma3_h64_f32", "gemma4_e_h64_f32"] {
        let model = load_model(dir.with_file_name(name)).unwrap();
        let (two, eight) = (decode(&model, 2), decode(&model, 8));
        eprintln!("{name}: {eight} dispatches for 8 contexts");
        assert_eq!(two, eight, "{name}");
    }
    // Of a hybrid the states join too. Its attention layer has heads of 16, which no kernel
    // takes together: seven dispatches per context.
    let hybrid = load_model(dir.with_file_name("qwen3_5_f32")).unwrap();
    assert_eq!(decode(&hybrid, 8) - decode(&hybrid, 2), 6 * 7);
    // Gemma 4 (per-layer inputs and KV sharing; experts; head 512): one decode token, its
    // residual chains one kernel each.
    for (name, at_most) in [
        ("gemma4_e_bf16", 143),
        ("gemma4_moe_q4", 112),
        ("gemma4_d512_bf16", 64),
        ("gemma3_text_bf16", 78),
        ("gemma2_bf16", 63),
        ("ministral3_bf16", 39),
        ("llama_bf16", 37),
        ("qwen4_moe_bf16", 293),
    ] {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures")
            .join(name);
        let model = load_model(&dir).unwrap();
        let mut kv = model.new_cache();
        let prompt = Array::from_slice(&tokens[..8], [1, 8]);
        model.forward(&prompt, &mut kv).eval().unwrap();
        let token = Array::from_slice(&[7u32], [1, 1]);
        model.forward(&token, &mut kv).eval().unwrap();
        let ((), step) = dispatches(|| model.forward(&token, &mut kv).eval().unwrap());
        let layers = model.config.num_hidden_layers;
        eprintln!("{name} decode token: {step} dispatches ({layers} layers)");
        assert!(
            step <= at_most,
            "{name}: {step} dispatches, at most {at_most}"
        );
    }
}
