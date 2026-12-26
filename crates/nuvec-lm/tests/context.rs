//! What a model has read: going back, cutting, joining, files and sessions, against runs that
//! start over.

use std::path::PathBuf;

use nuvec::{Array, Result};
use nuvec_lm::{
    Context, Draft, DraftPolicy, Drafter, FinishReason, GenerateOptions, KvQuant, Model, Session,
    Stop, generate, generate_from, load_model, speculative_generate,
};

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

fn options(max_tokens: usize) -> GenerateOptions {
    GenerateOptions {
        max_tokens,
        ignore_eos: true,
        ..Default::default()
    }
}

fn numbers(a: &Array) -> Vec<f32> {
    a.reshape([-1]).to_vec::<f32>().unwrap()
}

/// The logits after `tokens` on top of a copy of `context`.
fn after(model: &Model, context: &Context, tokens: &[u32]) -> Vec<f32> {
    let mut copy = context.clone();
    numbers(&copy.logits(model, tokens, 2048).unwrap())
}

#[track_caller]
fn close(a: &[f32], b: &[f32], what: &str) {
    let worst = a.iter().zip(b).map(|(x, y)| (x - y).abs());
    let worst = worst.fold(0.0, f32::max);
    assert!(a.len() == b.len() && worst < 2e-3, "{what}: off by {worst}");
}

fn read(model: &Model, tokens: &[u32]) -> Context {
    let mut context = Context::new(model);
    context.read(model, tokens, 2048).unwrap();
    context
}

/// Long enough for every window to have dropped rows.
const LONG: usize = 900;

#[test]
fn going_back_is_as_never_having_read_on() {
    for name in MODELS {
        let model = model(name);
        let tokens = prompt(&model, LONG, 0);
        let other = prompt(&model, 9, 3);
        let mut context = Context::new(&model);
        for (from, to) in [(0, 300), (300, 700), (700, LONG)] {
            context.read(&model, &tokens[from..to], 128).unwrap();
            if to < LONG {
                context.checkpoint();
            }
        }
        for at in [750, 700, 420, 300, 12] {
            let reached = context.reach(at);
            let expected = match (model.rewinds_freely(), at) {
                (true, _) => at,
                (false, 12) => 0,
                (false, at) => at / 300 * 300 + if at >= 700 { 100 } else { 0 },
            };
            // A window reaches a little further back than its checkpoint.
            assert!((expected..=at).contains(&reached), "{name}: {reached}");
            assert_eq!(context.rewind(at).unwrap(), reached, "{name}");
            assert_eq!(context.tokens(), &tokens[..reached], "{name}");
            let fresh = read(&model, &tokens[..reached]);
            let (a, b) = (
                after(&model, &context, &other),
                after(&model, &fresh, &other),
            );
            close(&a, &b, &format!("{name} back at {reached} for {at}"));
        }
    }
}

#[test]
fn a_segment_fits_back_where_it_was_cut() {
    for name in MODELS {
        let model = model(name);
        let tokens = prompt(&model, LONG, 1);
        let next = prompt(&model, 5, 2);
        let mut context = read(&model, &tokens[..600]);
        context.checkpoint();
        context.read(&model, &tokens[600..], 2048).unwrap();
        let whole = after(&model, &context, &next);
        if name == "qwen4_moe_f32" {
            let error = context.detach(600).unwrap_err().to_string();
            assert!(error.contains("Qwen 4"), "{error}");
            continue;
        }
        let segment = context.detach(600).unwrap();
        assert_eq!((segment.start(), context.len()), (600, 600), "{name}");
        assert_eq!(segment.tokens(), &tokens[600..], "{name}");
        assert!(segment.nbytes() > 0, "{name}");
        context.shrink().unwrap();

        // Another branch in between, then the first again.
        let mut other = context.clone();
        other.read(&model, &next, 2048).unwrap();
        assert!(other.attach(&segment).is_err(), "{name}");
        context.attach(&segment).unwrap();
        assert_eq!(context.tokens(), tokens, "{name}");
        // The same bits: rows are copied, never computed again.
        assert_eq!(after(&model, &context, &next), whole, "{name}");
    }
}

#[test]
fn quantized_rows_are_cut_and_joined() {
    let model = model("granite4_dense_f32");
    let tokens = prompt(&model, 200, 4);
    let quant = KvQuant {
        bits: 8,
        group_size: 32,
        start: 0,
        rotate: false,
    };
    let mut o = options(1);
    o.kv_quant = Some(quant);
    let mut run = generate(&model, &tokens[..64], o.clone()).unwrap();
    while run.next().is_some() {}
    let mut context = run.into_context();
    context.checkpoint();
    let mut run = generate_from(&model, context, &tokens, o).unwrap();
    assert_eq!(run.cached_tokens(), 64);
    while run.next().is_some() {}
    let mut context = run.into_context();
    let whole = after(&model, &context, &[7]);
    let segment = context.detach(64).unwrap();
    context.attach(&segment).unwrap();
    assert_eq!(after(&model, &context, &[7]), whole);
    let mut dense = read(&model, &tokens[..64]);
    let error = dense.attach(&segment).unwrap_err().to_string();
    assert!(error.contains("do not fit"), "{error}");
    assert_eq!(dense.len(), 64);
}

/// Every turn's tokens are those of a run that starts over, and only what is new is read.
#[test]
fn a_session_answers_as_a_fresh_run() {
    for name in MODELS {
        let model = model(name);
        let session = Session::new();
        let mut transcript = prompt(&model, 330, 5);
        for turn in 0..3 {
            let mut o = options(6);
            let fresh: Vec<u32> = generate(&model, &transcript, o.clone())
                .unwrap()
                .collect::<Result<_>>()
                .unwrap();
            o.session = Some(session.clone());
            let mut run = model.generate(&transcript, o).unwrap();
            // All was read but the last answer's last token.
            let cached = [0, 330 + 5, 330 + 5 + 26][turn];
            assert_eq!(run.cached_tokens(), cached, "{name}, turn {turn}");
            let busy = generate(
                &model,
                &transcript,
                GenerateOptions {
                    session: Some(session.clone()),
                    ..options(1)
                },
            );
            assert!(busy.unwrap_err().to_string().contains("another answer"));
            let answer: Vec<u32> = run.by_ref().collect::<Result<_>>().unwrap();
            assert_eq!(run.finish_reason(), Some(&FinishReason::Length));
            assert_eq!(answer, fresh, "{name}, turn {turn}");
            drop(run);
            transcript.extend(answer);
            transcript.extend(prompt(&model, 20, 6 + turn));
        }
        // An answer that is given up leaves what was read.
        let mut o = options(50);
        o.session = Some(session.clone());
        let mut run = model.generate(&transcript, o).unwrap().into_owned();
        let some: Vec<u32> = run.by_ref().take(3).collect::<Result<_>>().unwrap();
        drop(run);
        let kept = session.context().unwrap().unwrap();
        assert_eq!(&kept.tokens()[..transcript.len()], transcript);
        assert_eq!(&kept.tokens()[transcript.len()..], some);
        close(
            &after(&model, &kept, &[5]),
            &after(&model, &read(&model, kept.tokens()), &[5]),
            name,
        );
    }
}

/// Drafts what is known to come.
struct Known(Vec<u32>);

impl Drafter for Known {
    fn draft(&mut self, _: &Model, context: &[u32], max: usize) -> Result<Draft> {
        let rest = self.0.get(context.len()..).unwrap_or_default();
        Ok(Draft::from_tokens(&rest[..max.min(rest.len())]))
    }
}

/// Drafting changes neither the answers of a session nor what it keeps, also where an answer
/// ends inside a draft or is given up.
#[test]
fn a_session_drafts() {
    for (name, row_exact) in MODELS.iter().flat_map(|n| [(*n, true), (*n, false)]) {
        let model = model(name);
        let session = Session::new();
        let mut transcript = prompt(&model, 330, 5);
        let mut before = 0;
        for turn in 0..4 {
            let mut o = options(12);
            o.row_exact = row_exact;
            let fresh: Vec<u32> = generate(&model, &transcript, o.clone())
                .unwrap()
                .collect::<Result<_>>()
                .unwrap();
            // Drafts of four: the fourth token is inside the first.
            let ends = turn > 0;
            let kept_answer = match fresh[..4].iter().position(|&t| t == fresh[3]) {
                Some(end) if ends => &fresh[..=end],
                _ => &fresh[..],
            };
            if ends {
                o.stop = Stop::tokens([fresh[3]]);
            }
            o.session = Some(session.clone());
            let known = Known([&transcript[..], &fresh].concat());
            let policy = DraftPolicy::Fixed(4);
            let mut run = speculative_generate(&model, &transcript, o, known, policy).unwrap();
            assert_eq!(run.cached_tokens(), before, "{name}, turn {turn}");
            assert!(session.context().is_err(), "{name}: the run has it");
            let answer: Vec<u32> = run.by_ref().collect::<Result<_>>().unwrap();
            let shown = kept_answer.len() - usize::from(ends);
            assert_eq!(answer, kept_answer[..shown], "{name}, turn {turn}");
            assert!(run.stats().accepted > 0 || shown < 3, "{name}, turn {turn}");
            drop(run);
            transcript.extend(kept_answer);
            let kept = session.context().unwrap().unwrap();
            // All but the last token, which a pipelined step has read too.
            before = kept.len();
            assert!(before + 1 >= transcript.len(), "{name}, turn {turn}");
            assert_eq!(kept.tokens(), &transcript[..before], "{name}, turn {turn}");
            close(
                &after(&model, &kept, &[5]),
                &after(&model, &read(&model, kept.tokens()), &[5]),
                name,
            );
            transcript.extend(prompt(&model, 20, 6 + turn));
        }
        // Given up inside a draft: what was verified stays.
        let mut o = options(50);
        o.session = Some(session.clone());
        let known = Known([&transcript[..], &[5; 50]].concat());
        let policy = DraftPolicy::Fixed(4);
        let mut run = speculative_generate(&model, &transcript, o, known, policy).unwrap();
        run.next().unwrap().unwrap();
        drop(run);
        let kept = session.context().unwrap().unwrap();
        assert_eq!(&kept.tokens()[..transcript.len()], transcript, "{name}");
    }
}

#[test]
fn files_hold_a_session_and_refuse_another_model() {
    let dir = std::env::temp_dir().join(format!("nuvec-context-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for name in MODELS {
        let model = model(name);
        let path = dir.join(format!("{name}.safetensors"));
        let tokens = prompt(&model, LONG, 7);
        let mut context = read(&model, &tokens[..800]);
        context.checkpoint();
        context.read(&model, &tokens[800..], 2048).unwrap();
        if name == "qwen4_moe_f32" {
            assert!(context.save(&path, &model).is_err());
            continue;
        }
        context.save(&path, &model).unwrap();
        let loaded = Context::load(&path, &model).unwrap();
        let len = if model.rewinds_freely() { LONG } else { 800 };
        assert_eq!(loaded.tokens(), &tokens[..len], "{name}");
        context.rewind(len).unwrap();
        let (a, b) = (after(&model, &loaded, &[9]), after(&model, &context, &[9]));
        // The files of gpt-oss hold keys on mlx-lm's scale, one rounding away.
        match name {
            "gpt_oss_f32" => close(&a, &b, name),
            _ => assert_eq!(a, b, "{name}"),
        }
    }
    let path = dir.join("qwen3_f32.safetensors");
    for other in ["qwen3_mxfp4", "qwen3_moe_f32", "gemma3_f32"] {
        let error = Context::load(&path, &self::model(other)).unwrap_err();
        assert!(error.to_string().contains("model"), "{error}");
    }
    // Tokens that are not those of the state, or not of the vocabulary, or missing.
    let model = self::model("qwen3_f32");
    let (cache, saved) = nuvec_lm::load_prompt_cache(&path, &model).unwrap();
    let last = saved["nuvec.tokens"].rsplit_once(' ').unwrap().0;
    for tokens in ["", "1 2 3", "-1", last, &format!("{last} 4000000000")] {
        let mut changed = saved.clone();
        changed.insert("nuvec.tokens".into(), tokens.into());
        nuvec_lm::save_prompt_cache(&path, &model, &cache, &changed).unwrap();
        assert!(Context::load(&path, &model).is_err(), "{:.20}", tokens);
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn what_a_context_cannot_do_is_an_error_and_changes_nothing() {
    let (dense, hybrid) = (model("qwen3_f32"), model("qwen3_5_f32"));
    let tokens = prompt(&dense, 30, 8);
    let mut context = read(&dense, &tokens);
    assert!(context.read(&dense, &[u32::MAX], 8).is_err());
    assert!(context.logits(&dense, &[], 8).is_err());
    assert!(context.detach(30).is_err());
    assert_eq!(context.len(), 30);
    let mut context = read(&hybrid, &prompt(&hybrid, 30, 8));
    assert!(context.detach(10).is_err(), "no checkpoint there");
    assert_eq!((context.reach(10), context.len()), (0, 30));
    assert_eq!(context.rewind(10).unwrap(), 0);
    assert!(context.is_empty());
    // Many checkpoints: the first and the last stay.
    let mut context = Context::new(&hybrid);
    for chunk in prompt(&hybrid, 80, 9).chunks(10) {
        context.read(&hybrid, chunk, 64).unwrap();
        context.checkpoint();
    }
    let reached = [80, 79, 19].map(|at| context.reach(at));
    assert!(reached[0] == 80 && (40..=70).contains(&reached[1]) && reached[2] == 10);
}
