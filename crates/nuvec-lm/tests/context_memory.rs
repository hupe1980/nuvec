//! What a context will hold, asked before, against what it holds after; and room taken first.

use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard};

use nuvec::memory;
use nuvec_lm::{Context, Hidden, Model, load_model, verify_rows};

/// One model per kind of layer.
const MODELS: [&str; 11] = [
    "qwen3_f32",
    "gemma2_f32",
    "gemma3_f32",
    "gemma4_e_f32",
    "gemma4_kv_f32",
    "gpt_oss_f32",
    "qwen3_5_f32",
    "lfm2_f32",
    "granite4_moe_f32",
    "qwen4_moe_f32",
    "qwen3_moe_f32",
];

/// The memory limit is the process's: one test at a time.
fn alone() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

fn model(name: &str) -> Model {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    load_model(dir.join(name)).unwrap_or_else(|e| panic!("{name}: {e}"))
}

fn prompt(model: &Model, len: usize, salt: usize) -> Vec<u32> {
    let vocab = model.config.vocab_size;
    (0..len)
        .map(|i| ((i * i * 7 + i * 13 + salt * 31 + 5) % (vocab - 8) + 4) as u32)
        .collect()
}

/// A small generator of our own: the same histories on every run.
struct Dice(u64);

impl Dice {
    fn roll(&mut self, sides: usize) -> usize {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 33) as usize % sides
    }
}

fn logits(model: &Model, context: &Context, tokens: &[u32]) -> Vec<f32> {
    let mut copy = context.clone();
    let logits = copy.logits(model, tokens, 2048).unwrap();
    logits.reshape([-1]).to_vec::<f32>().unwrap()
}

#[test]
fn the_figures_cover_every_history() {
    let _alone = alone();
    for name in MODELS {
        let model = model(name);
        for seed in 0..12 {
            let mut dice = Dice(seed * 7919 + 1);
            let mut context = Context::new(&model);
            let mut kept = Vec::new();
            for turn in 0..14 {
                let what = format!("{name} seed {seed} turn {turn} at {}", context.len());
                let held = context.nbytes();
                let (most, exact) = match dice.roll(8) {
                    0 => {
                        context.checkpoint();
                        (0, true)
                    }
                    1 => {
                        // The caller's own checkpoint is not the context's to count.
                        kept.push(context.snapshot());
                        (0, true)
                    }
                    2 => {
                        let at = dice.roll(context.len() + 1);
                        context.rewind(at).unwrap();
                        (0, false)
                    }
                    3 => {
                        context.shrink().unwrap();
                        (0, false)
                    }
                    4 => {
                        let n = 1 + dice.roll(verify_rows(&model, false).min(8));
                        let most = context.verify_bytes(&model, n);
                        let tokens = prompt(&model, n, turn);
                        context.verify(&model, &tokens, Hidden::None).unwrap();
                        (most, false)
                    }
                    5 => {
                        let most = context.read_bytes(&model, 1, 1);
                        let token = nuvec::Array::from_slice(&[7u32], [1]);
                        Context::decode(&model, &mut [&mut context], &token, Hidden::None).unwrap();
                        (most, false)
                    }
                    _ => {
                        let (n, step) = (1 + dice.roll(700), 64 << dice.roll(4));
                        let most = context.read_bytes(&model, n, step);
                        let tokens = prompt(&model, n, turn);
                        context.read(&model, &tokens, step).unwrap();
                        (most, true)
                    }
                };
                let grown = context.nbytes().saturating_sub(held);
                assert!(
                    grown <= most,
                    "{what}: {grown} bytes more, at most {most} said"
                );
                if exact && model.rewinds_freely() {
                    assert_eq!(grown, most, "{what}");
                }
            }
        }
    }
}

#[test]
fn a_figure_is_zero_for_nothing_and_for_room_that_is_there() {
    let _alone = alone();
    let model = model("qwen3_f32");
    let mut context = Context::new(&model);
    assert_eq!(context.read_bytes(&model, 0, 2048), 0);
    assert_eq!(context.verify_bytes(&model, 0), 0);
    let needed = context.read_bytes(&model, 1000, 2048);
    context.reserve(&model, 1000).unwrap();
    assert_eq!(context.nbytes(), needed);
    assert_eq!(context.read_bytes(&model, 1000, 2048), 0);
    context.clear();
    assert_eq!(context.nbytes(), 0);
    context.reserve(&model, 1000).unwrap();
    context.shrink().unwrap();
    assert_eq!(context.nbytes(), 0);
    assert!(context.reserve(&model, usize::MAX).is_err());
}

#[test]
fn reserved_room_is_read_into() {
    let _alone = alone();
    for name in MODELS {
        let model = model(name);
        let tokens = prompt(&model, 900, 0);
        let next = prompt(&model, 5, 1);
        for before in [0, 130] {
            let mut plain = Context::new(&model);
            plain.read(&model, &tokens[..before], 128).unwrap();
            let mut reserved = plain.clone();
            reserved.reserve(&model, 900 - before).unwrap();
            assert_eq!(reserved.tokens(), &tokens[..before], "{name}");
            if before > 0 {
                let (a, b) = (
                    logits(&model, &plain, &next),
                    logits(&model, &reserved, &next),
                );
                assert_eq!(a, b, "{name}: reserving changed the state");
            }
            let held = reserved.nbytes();
            for chunk in tokens[before..].chunks(128) {
                plain.read(&model, chunk, 128).unwrap();
                let mut reading = reserved.begin(&model, chunk, Hidden::None).unwrap();
                while !reading.advance(1).unwrap() {}
                reserved = reading.finish().unwrap().0;
            }
            if model.rewinds_freely() {
                assert_eq!(reserved.nbytes(), held, "{name}: allocated again");
            }
            let (a, b) = (
                logits(&model, &plain, &next),
                logits(&model, &reserved, &next),
            );
            assert_eq!(a, b, "{name} from {before}");
        }
    }
}

#[test]
fn a_segment_goes_into_reserved_room() {
    let _alone = alone();
    for name in MODELS {
        let model = model(name);
        if name == "qwen4_moe_f32" {
            continue; // Its key index has no rows to detach.
        }
        let (tokens, next) = (prompt(&model, 700, 0), prompt(&model, 5, 1));
        let mut context = Context::new(&model);
        context.read(&model, &tokens[..600], 2048).unwrap();
        context.checkpoint();
        context.read(&model, &tokens[600..], 2048).unwrap();
        let whole = logits(&model, &context, &next);
        let segment = context.detach(600).unwrap();
        // Another answer in between uses the same room.
        let other = prompt(&model, 50, 3);
        context.read(&model, &other, 2048).unwrap();
        context.rewind(600).unwrap();
        context.reserve(&model, 100).unwrap();
        let held = context.nbytes();
        context.attach(&segment).unwrap();
        if model.rewinds_freely() {
            assert_eq!(context.nbytes(), held, "{name}");
        }
        assert_eq!(logits(&model, &context, &next), whole, "{name}");
    }
}

#[test]
fn an_empty_reserved_context_is_saved_and_loaded() {
    let _alone = alone();
    let model = model("qwen3_f32");
    let path =
        std::env::temp_dir().join(format!("nuvec-reserved-{}.safetensors", std::process::id()));
    let mut context = Context::new(&model);
    context.reserve(&model, 300).unwrap();
    context.save(&path, &model).unwrap();
    let mut loaded = Context::load(&path, &model).unwrap();
    std::fs::remove_file(&path).unwrap();
    assert!(loaded.is_empty());
    let tokens = prompt(&model, 40, 0);
    loaded.read(&model, &tokens, 2048).unwrap();
    context.read(&model, &tokens, 2048).unwrap();
    assert_eq!(
        logits(&model, &loaded, &[9]),
        logits(&model, &context, &[9])
    );
}

/// The allocator agrees with the figures, and a refusal changes nothing.
#[test]
fn a_reservation_that_does_not_fit_is_refused() {
    let _alone = alone();
    if memory::available_memory().is_none() {
        return;
    }
    for name in ["qwen3_f32", "gemma4_e_f32", "qwen3_5_f32", "qwen3_moe_f32"] {
        let model = model(name);
        let (tokens, next) = (prompt(&model, 300, 0), prompt(&model, 5, 1));
        let mut context = Context::new(&model);
        context.read(&model, &tokens, 2048).unwrap();
        let whole = logits(&model, &context, &next);
        memory::clear_cache();
        let (held, active) = (context.nbytes(), memory::active_memory());
        let n = 60_000;
        let all = context.read_bytes(&model, n, 2048);
        // Room for some layers, not for all.
        let before = memory::set_memory_limit(active + all / 2);
        let refused = context.reserve(&model, n);
        memory::set_memory_limit(before);
        let error = refused.expect_err("half the memory was enough");
        assert!(error.is_oom(), "{name}: {error}");
        assert_eq!(context.len(), 300, "{name}");
        assert!(context.nbytes() >= held, "{name}");
        assert_eq!(logits(&model, &context, &next), whole, "{name}");

        memory::clear_cache();
        let (held, active) = (context.nbytes(), memory::active_memory());
        context.reserve(&model, n).unwrap();
        memory::clear_cache();
        let (counted, real) = (context.nbytes() - held, memory::active_memory() - active);
        assert!(
            counted.abs_diff(real) < 1 << 20,
            "{name}: {counted} counted, {real} held"
        );
        assert_eq!(logits(&model, &context, &next), whole, "{name}");
    }
}

#[test]
fn shrinking_never_adds_memory() {
    let _alone = alone();
    let model = model("qwen3_5_f32");
    let mut context = Context::new(&model);
    context.read(&model, &prompt(&model, 9, 0), 64).unwrap();
    context.shrink().unwrap();
    context.checkpoint();
    let held = context.nbytes();
    context.shrink().unwrap();
    assert_eq!(context.nbytes(), held, "the checkpoint keeps the state");
}
