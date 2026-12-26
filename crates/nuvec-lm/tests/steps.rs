//! What a scheduler does with contexts, against each context running alone: reads that yield
//! between layers, shared steps, and verified drafts.

use std::path::PathBuf;

use nuvec::{Array, with_row_exact};
use nuvec_lm::{Context, Hidden, KvQuant, Model, load_model};

/// One model per kind of layer.
const MODELS: [&str; 20] = [
    "qwen3_f32",
    "qwen3_h64_f32",
    "gemma3_h64_f32",
    "qwen3_mxfp4",
    "qwen3_moe_q4",
    "qwen3_5_moe_q4",
    "gemma2_f32",
    "gemma3_f32",
    "gemma4_e_f32",
    "gemma4_e_h64_f32",
    "gemma4_kv_f32",
    "gemma4_d512_bf16",
    "gpt_oss_f32",
    "qwen3_5_f32",
    "lfm2_f32",
    "granite4_moe_f32",
    "qwen4_moe_f32",
    "qwen3_moe_f32",
    "qwen3_5_q4",
    "gemma4_moe_q4",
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

fn numbers(a: &Array) -> Vec<f32> {
    let a = a.reshape([-1]).astype(nuvec::DType::F32);
    a.to_vec::<f32>().unwrap()
}

/// The logits after `tokens` on top of a copy of `context`.
fn after(model: &Model, context: &Context, tokens: &[u32]) -> Vec<f32> {
    let mut copy = context.clone();
    numbers(&copy.logits(model, tokens, 2048).unwrap())
}

fn read(model: &Model, tokens: &[u32]) -> Context {
    let mut context = Context::new(model);
    context.read(model, tokens, 2048).unwrap();
    context
}

fn ids(tokens: &[u32]) -> Array {
    Array::from_slice(tokens, [tokens.len() as i32])
}

#[track_caller]
fn close(a: &[f32], b: &[f32], what: &str) {
    let worst = a.iter().zip(b).map(|(x, y)| (x - y).abs());
    let worst = worst.fold(0.0, f32::max);
    // The quantized models compute in bfloat16.
    let limit = if what.ends_with("q4") || what.ends_with("fp4") || what.ends_with("bf16") {
        0.1
    } else {
        2e-3
    };
    assert!(
        a.len() == b.len() && worst < limit,
        "{what}: off by {worst}"
    );
}

#[test]
fn a_reading_ends_as_a_read_and_leaves_no_trace_when_cancelled() {
    for name in MODELS {
        let model = model(name);
        let layers = model.config.num_hidden_layers;
        // Short, and long enough for every window to have dropped rows.
        for start in [0, 5, 700] {
            let tokens = prompt(&model, start + 90, 1);
            let context = read(&model, &tokens[..start]);
            let rest = &tokens[start..];
            let whole = read(&model, &tokens[..start]);
            let mut whole = whole;
            whole.read(&model, rest, 2048).unwrap();
            let expected = after(&model, &whole, &[9]);
            for part in [1, 2, layers] {
                let mut held = context.clone();
                let mut reading = held.begin(&model, rest, Hidden::None).unwrap();
                assert!(held.is_empty());
                let mut calls = 1;
                while !reading.advance(part).unwrap() {
                    calls += 1;
                }
                assert_eq!(calls, layers.div_ceil(part), "{name}");
                let (read, _) = reading.finish().unwrap();
                assert_eq!(read.tokens(), tokens);
                assert_eq!(after(&model, &read, &[9]), expected, "{name} by {part}");
            }
            let before = after(&model, &context, &[9]);
            for ran in 0..=layers {
                // On a context of its own, whose arrays nothing else holds.
                let mut held = read(&model, &tokens[..start]);
                let mut reading = held.begin(&model, rest, Hidden::None).unwrap();
                reading.advance(ran).unwrap();
                let back = reading.cancel();
                assert_eq!(back.tokens(), &tokens[..start]);
                assert_eq!(after(&model, &back, &[9]), before, "{name} after {ran}");
            }
        }
    }
}

#[test]
fn contexts_step_together_as_alone() {
    for name in MODELS {
        let model = model(name);
        let vocab = model.config.vocab_size;
        with_row_exact(|| {
            let lengths = [3, 40, 270, 700];
            let mut together: Vec<Context> = lengths
                .iter()
                .map(|&n| read(&model, &prompt(&model, n, n)))
                .collect();
            let mut alone = together.clone();
            let mut tokens = ids(&[5, 6, 7, 8]);
            for step in 0..6 {
                // The second leaves for two steps.
                let here: Vec<usize> = (0..4)
                    .filter(|&i| i != 1 || !(2..4).contains(&step))
                    .collect();
                let mut contexts: Vec<&mut Context> = together
                    .iter_mut()
                    .enumerate()
                    .filter(|(i, _)| here.contains(i))
                    .map(|(_, c)| c)
                    .collect();
                let given: Vec<i32> = here.iter().map(|&i| i as i32).collect();
                let mine = tokens.take(&Array::from_slice(&given, [given.len() as i32]), 0);
                let got = Context::decode(&model, &mut contexts, &mine, Hidden::Last).unwrap();
                let shape = got.logits.shape().to_vec();
                assert_eq!(shape, [here.len() as i32, 1, vocab as i32]);
                let (logits, hidden) = (numbers(&got.logits), numbers(&got.hidden.unwrap()));
                let read = mine.to_vec::<u32>().unwrap();
                for (row, &i) in here.iter().enumerate() {
                    let one = Context::decode(
                        &model,
                        &mut [&mut alone[i]],
                        &ids(&read[row..=row]),
                        Hidden::Last,
                    )
                    .unwrap();
                    assert_eq!(
                        numbers(&one.logits),
                        logits[row * vocab..][..vocab],
                        "{name}"
                    );
                    let h = numbers(&one.hidden.unwrap());
                    assert_eq!(h, hidden[row * h.len()..][..h.len()], "{name}");
                    assert_eq!(alone[i].tokens(), together[i].tokens());
                }
                // The next tokens are not computed when they are given.
                let next = got.logits.argmax(-1).reshape([-1]);
                if here.len() == 4 {
                    tokens = next;
                }
            }
        });
    }
}

/// By default the contexts attend in one kernel: while their caches grow and their windows
/// slide, with one leaving and returning and one copied in between. Two quantized mixtures
/// are left to the test above: sixteen (token, expert) pairs take the kernel of prompts, whose
/// rounding moves the close choices of such small models.
#[test]
fn contexts_step_together_by_default_as_alone() {
    let mixtures = ["qwen3_moe_q4", "qwen3_5_moe_q4"];
    for name in MODELS.into_iter().filter(|name| !mixtures.contains(name)) {
        let model = model(name);
        let vocab = model.config.vocab_size;
        let lengths = [3, 40, 253, 700];
        let mut together: Vec<Context> = lengths
            .iter()
            .map(|&n| read(&model, &prompt(&model, n, n)))
            .collect();
        let mut alone = together.clone();
        for step in 0..8 {
            let copy = (step == 5).then(|| together[3].clone());
            let here = |i: usize| i != 1 || !(2..4).contains(&step);
            let given: Vec<u32> = (0..4).map(|i| (i * 7 + step * 11 + 4) as u32).collect();
            let mut contexts = Vec::new();
            let mut tokens = Vec::new();
            for (i, context) in together.iter_mut().enumerate().filter(|(i, _)| here(*i)) {
                contexts.push(context);
                tokens.push(given[i]);
            }
            let got = Context::decode(&model, &mut contexts, &ids(&tokens), Hidden::None).unwrap();
            let logits = numbers(&got.logits);
            for (row, i) in (0..4).filter(|&i| here(i)).enumerate() {
                let one = &mut [&mut alone[i]];
                let one = Context::decode(&model, one, &ids(&[given[i]]), Hidden::None).unwrap();
                close(&numbers(&one.logits), &logits[row * vocab..][..vocab], name);
            }
            // The copy keeps the state it was taken in.
            if let Some(mut copy) = copy {
                let one = &mut [&mut copy];
                let one = Context::decode(&model, one, &ids(&[given[3]]), Hidden::None).unwrap();
                close(&numbers(&one.logits), &logits[3 * vocab..][..vocab], name);
            }
        }
        let bytes = |contexts: &[Context]| contexts.iter().map(Context::nbytes).collect::<Vec<_>>();
        assert_eq!(bytes(&together), bytes(&alone), "{name}");
    }
}

#[test]
fn a_step_can_be_taken_back() {
    for name in MODELS {
        let model = model(name);
        for n in [4, 800] {
            let tokens = prompt(&model, n, 2);
            let (mut a, mut b) = (read(&model, &tokens), read(&model, &tokens[1..]));
            let before = after(&model, &a, &[9]);
            for _ in 0..2 {
                Context::decode(&model, &mut [&mut a, &mut b], &ids(&[7, 8]), Hidden::None)
                    .unwrap();
                assert_eq!(a.len(), n + 1);
                assert_eq!(a.rewind(n).unwrap(), n, "{name}");
                close(&after(&model, &a, &[9]), &before, name);
            }
        }
    }
}

#[test]
fn quantized_caches_step_together() {
    let model = model("granite4_dense_f32");
    let quant = KvQuant {
        bits: 8,
        group_size: 32,
        start: 0,
        rotate: false,
    };
    let context = |n: usize| {
        let options = nuvec_lm::GenerateOptions {
            max_tokens: 1,
            ignore_eos: true,
            kv_quant: Some(quant),
            ..Default::default()
        };
        let empty = Context::new(&model);
        let g = nuvec_lm::generate_from(&model, empty, &prompt(&model, n, n), options);
        g.unwrap().into_context()
    };
    with_row_exact(|| {
        let mut together = [context(20), context(33)];
        let mut alone = together.clone();
        let [a, b] = &mut together;
        let step = Context::decode(&model, &mut [a, b], &ids(&[5, 6]), Hidden::None).unwrap();
        let rows = numbers(&step.logits);
        let vocab = model.config.vocab_size;
        for (i, c) in alone.iter_mut().enumerate() {
            let one = Context::decode(&model, &mut [c], &ids(&[5 + i as u32]), Hidden::None);
            assert_eq!(numbers(&one.unwrap().logits), rows[i * vocab..][..vocab]);
        }
    });
}

#[test]
fn a_draft_is_verified_as_decoded_and_cut_anywhere() {
    for name in MODELS {
        let model = model(name);
        let vocab = model.config.vocab_size;
        for n in [6, 700] {
            let tokens = prompt(&model, n, 4);
            let draft = prompt(&model, 4, 5);
            let context = read(&model, &tokens);
            with_row_exact(|| {
                let mut serial = context.clone();
                let rows: Vec<Vec<f32>> = draft
                    .iter()
                    .map(|&t| {
                        let s =
                            Context::decode(&model, &mut [&mut serial], &ids(&[t]), Hidden::None);
                        numbers(&s.unwrap().logits)
                    })
                    .collect();
                for keep in 1..=draft.len() {
                    let mut verified = context.clone();
                    let step = verified.verify(&model, &draft, Hidden::Last).unwrap();
                    let logits = numbers(&step.logits);
                    for (i, row) in rows.iter().enumerate() {
                        close(row, &logits[i * vocab..][..vocab], name);
                    }
                    let hidden = step.hidden.unwrap();
                    assert_eq!(hidden.shape()[..2], [1, draft.len() as i32]);
                    let at = n + keep;
                    if verified.reach(at) != at {
                        panic!("{name}: cannot go back to {keep} of {}", draft.len());
                    }
                    verified.rewind(at).unwrap();
                    let mut fresh = context.clone();
                    for &t in &draft[..keep] {
                        Context::decode(&model, &mut [&mut fresh], &ids(&[t]), Hidden::None)
                            .unwrap();
                    }
                    close(
                        &after(&model, &verified, &[9]),
                        &after(&model, &fresh, &[9]),
                        name,
                    );
                    // What was verified is final once the context reads on.
                    verified.read(&model, &[9, 10], 2048).unwrap();
                    assert!(verified.reach(at) == at || !model.rewinds_freely());
                }
            });
        }
    }
}

#[test]
fn readings_and_steps_take_turns() {
    let model = model("qwen3_5_f32");
    let (one, two) = (prompt(&model, 200, 1), prompt(&model, 150, 2));
    let (mut a, mut b) = (Context::new(&model), Context::new(&model));
    let mut c = read(&model, &prompt(&model, 30, 3));
    let mut alone = c.clone();
    let (mut ra, mut rb) = (
        a.begin(&model, &one, Hidden::None).unwrap(),
        b.begin(&model, &two, Hidden::None).unwrap(),
    );
    let mut done = [false; 2];
    let mut token = ids(&[5]);
    while done != [true; 2] {
        let step = Context::decode(&model, &mut [&mut c], &token, Hidden::None).unwrap();
        done = [ra.advance(1).unwrap(), rb.advance(1).unwrap()];
        token = step.logits.argmax(-1).reshape([-1]);
    }
    let (a, b) = (ra.finish().unwrap().0, rb.finish().unwrap().0);
    assert_eq!(
        after(&model, &a, &[9]),
        after(&model, &read(&model, &one), &[9])
    );
    assert_eq!(
        after(&model, &b, &[9]),
        after(&model, &read(&model, &two), &[9])
    );
    let fed = c.tokens()[30..].to_vec();
    for t in fed {
        Context::decode(&model, &mut [&mut alone], &ids(&[t]), Hidden::None).unwrap();
    }
    assert_eq!(after(&model, &c, &[9]), after(&model, &alone, &[9]));
}

#[test]
fn drafters_get_the_states_of_their_layers() {
    let model = model("qwen3_f32");
    let tokens = prompt(&model, 24, 1);
    let layers = [0, model.config.num_hidden_layers - 1];
    let all = Array::from_slice(&tokens, [1, 24]);
    let (_, expected) = model.forward_layers(&all, &mut model.new_cache(), &layers);
    let wanted = Hidden::Layers(&layers);
    let mut context = Context::new(&model);
    let reading = context.begin(&model, &tokens[..20], wanted).unwrap();
    let (mut context, first) = reading.finish().unwrap();
    let mut other = read(&model, &tokens[..9]);
    let second = Context::decode(
        &model,
        &mut [&mut context, &mut other],
        &ids(&tokens[20..22]),
        wanted,
    )
    .unwrap()
    .hidden
    .unwrap();
    let third = context
        .verify(&model, &tokens[21..], wanted)
        .unwrap()
        .hidden
        .unwrap();
    let mut got = numbers(&first.unwrap());
    let width = second.shape()[2] as usize;
    got.extend(&numbers(&second)[..width]);
    got.extend(numbers(&third));
    close(&got, &numbers(&expected), "features");
}

#[test]
fn what_does_not_fit_changes_nothing() {
    let model = model("qwen3_f32");
    let other = self::model("gemma4_e_f32");
    let tokens = prompt(&model, 12, 1);
    let mut a = read(&model, &tokens);
    let mut b = Context::new(&other);
    let none = Hidden::None;
    assert!(Context::decode(&model, &mut [], &ids(&[1]), none).is_err());
    assert!(Context::decode(&model, &mut [&mut a], &ids(&[1, 2]), none).is_err());
    assert!(Context::decode(&model, &mut [&mut a, &mut b], &ids(&[1, 2]), none).is_err());
    assert!(a.begin(&model, &[], none).is_err());
    assert!(a.begin(&model, &[u32::MAX], none).is_err());
    assert!(a.begin(&model, &[1], Hidden::Layers(&[99])).is_err());
    assert!(a.verify(&model, &[], none).is_err());
    assert_eq!(a.tokens(), tokens);
    let fresh = read(&model, &tokens);
    assert_eq!(after(&model, &a, &[9]), after(&model, &fresh, &[9]));
    // A token no vocabulary holds shows up only once it is read.
    assert!(Context::decode(&model, &mut [&mut a], &ids(&[4_000_000]), none).is_err());
    assert!(a.is_empty());
}

#[test]
fn a_caller_keeps_checkpoints_of_its_own() {
    for name in MODELS {
        let model = model(name);
        let tokens = prompt(&model, 900, 6);
        let mut context = Context::new(&model);
        let mut kept = Vec::new();
        for chunk in tokens.chunks(100) {
            context.read(&model, chunk, 2048).unwrap();
            kept.push((context.snapshot(), after(&model, &context, &[9])));
        }
        assert_eq!(kept[0].0.nbytes() == 0, model.rewinds_freely(), "{name}");
        for (checkpoint, expected) in kept.iter().rev() {
            context.restore(checkpoint).unwrap();
            assert_eq!(context.len(), checkpoint.position());
            close(&after(&model, &context, &[9]), expected, name);
        }
        // Other tokens, and one that lies ahead now.
        let mut other = read(&model, &prompt(&model, 400, 7));
        assert!(other.restore(&kept[1].0).is_err());
        assert_eq!(other.len(), 400);
        assert!(context.restore(&kept[3].0).is_err());
        assert_eq!(context.len(), 100);
    }
}
