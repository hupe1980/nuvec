//! The serving batcher never loses, starves or corrupts a request: one-token
//! prompts, prompts that can never fit, requests that outgrow the memory, preemption,
//! cancellation, and contexts handed over and back. On the tiny fixture models of `tests/lm.rs`; skipped
//! without a Metal or CUDA device.

#![cfg(any(target_os = "macos", target_os = "linux"))]

use std::path::PathBuf;

use nuvec::{Array, Device, Stream, set_default_stream};
use nuvec_lm::{
    Batcher, BatcherOptions, Context, Event, FinishReason, GenerateOptions, KvQuant, Model,
    generate, generate_from, load_model,
};

fn gpu() -> bool {
    let backend = if cfg!(target_os = "macos") {
        "metal"
    } else {
        "cuda"
    };
    let device = Device::from_backend(backend).and_then(|device| {
        set_default_stream(Stream::default_for(device));
        (&Array::from(1.0f32) + 1.0).eval()
    });
    if let Err(e) = &device {
        assert_ne!(
            std::env::var("NUVEC_REQUIRE_GPU").as_deref(),
            Ok("1"),
            "{e}"
        );
        eprintln!("skipped: {e}");
    }
    device.is_ok()
}

/// A fixture's model and its prompt.
fn fixture(name: &str) -> (Model, Vec<u32>) {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name);
    let expected = nuvec_io::load_safetensors(dir.join("expected.safetensors"))
        .unwrap()
        .tensors;
    let prompt = expected.get("prompt").or(expected.get("short_prompt"));
    (
        load_model(&dir).unwrap(),
        prompt
            .expect("a prompt")
            .astype(nuvec::DType::U32)
            .to_vec::<u32>()
            .unwrap(),
    )
}

fn greedy(max_tokens: usize) -> GenerateOptions {
    GenerateOptions {
        max_tokens,
        row_exact: true,
        ..Default::default()
    }
}

/// `generate`'s tokens alone.
fn solo(model: &Model, prompt: &[u32], max_tokens: usize) -> Vec<u32> {
    generate(model, prompt, greedy(max_tokens))
        .unwrap()
        .collect::<nuvec::Result<_>>()
        .unwrap()
}

/// A batcher with room for `positions` in the caches of its requests.
fn with_memory(model: &Model, positions: usize, max_batch: usize) -> Batcher<'_> {
    let options = BatcherOptions {
        memory: Some(positions * model.kv_bytes_per_position()),
        max_batch,
        ..Default::default()
    };
    Batcher::new(model, options).unwrap()
}

/// Steps until the batcher is idle (at most `limit` steps, a watchdog): each request's
/// tokens and finish reason.
fn run(
    batcher: &mut Batcher<'_>,
    requests: usize,
    limit: usize,
) -> (Vec<Vec<u32>>, Vec<Option<FinishReason>>) {
    let mut tokens = vec![Vec::new(); requests];
    let mut finished = vec![None; requests];
    for _ in 0..limit {
        if !batcher.is_busy() {
            return (tokens, finished);
        }
        for event in batcher.step().unwrap() {
            match event {
                Event::Token { id, token } => {
                    assert!(
                        finished[id].is_none(),
                        "request {id}: a token after finishing"
                    );
                    tokens[id].push(token);
                }
                Event::Finished { id, reason } => {
                    assert!(finished[id].is_none(), "request {id} finished twice");
                    finished[id] = Some(reason);
                }
            }
        }
    }
    panic!("the batcher is still busy after {limit} steps");
}

/// A one-token prompt yields `generate`'s tokens (from an empty state); an empty prompt is rejected;
/// `max_tokens = 0` finishes with `Length` and no token.
#[test]
fn one_token_prompts_are_served() {
    if !gpu() {
        return;
    }
    for name in ["qwen3_f32", "qwen3_5_f32"] {
        let (model, prompt) = fixture(name);
        let mut batcher = Batcher::new(
            &model,
            BatcherOptions {
                max_batch: 3,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(batcher.submit(Vec::new(), greedy(4)).is_err(), "{name}");
        // What would fail the batch is refused at once.
        assert!(batcher.submit(vec![1, 1 << 30], greedy(4)).is_err());
        let mut biased = greedy(4);
        biased.penalties.logit_bias.push((1 << 30, 1.0));
        assert!(batcher.submit(vec![1], biased).is_err());
        let requests = [
            (vec![prompt[0]], 8),
            (prompt.clone(), 6),
            (vec![prompt[3]], 0),
        ];
        for (p, max) in &requests {
            batcher.submit(p.clone(), greedy(*max)).unwrap();
        }
        let (tokens, finished) = run(&mut batcher, requests.len(), 100);
        for (i, (p, max)) in requests.iter().enumerate() {
            assert_eq!(tokens[i], solo(&model, p, *max), "{name}: request {i}");
            assert_eq!(
                finished[i],
                Some(FinishReason::Length),
                "{name}: request {i}"
            );
        }
    }
}

/// Four requests of different lengths at a time yield `generate`'s tokens, in every family with
/// its own kind of layer.
#[test]
fn four_requests_yield_the_tokens_of_each_alone() {
    if !gpu() {
        return;
    }
    for name in [
        "qwen3_f32",
        "qwen3_h64_f32",
        "qwen3_moe_f32",
        "qwen3_moe_q4",
        "gpt_oss_f32",
        "gpt_oss_mxfp4",
        "gemma4_e_f32",
        "gemma4_e_h64_f32",
        "gemma4_kv_f32",
        "gemma4_moe_q4",
        "gemma4_d512_bf16",
        "gemma2_f32",
        "gemma3_f32",
        "ministral3_f32",
        "qwen3_5_f32",
        "qwen3_5_moe_f32",
        "qwen3_5_q4",
        "lfm2_f32",
        "lfm2_moe_f32",
        "granite4_dense_f32",
        "granite4_moe_f32",
        "qwen4_moe_f32",
    ] {
        let (model, prompt) = fixture(name);
        let options = BatcherOptions {
            max_batch: 4,
            ..Default::default()
        };
        let mut batcher = Batcher::new(&model, options).unwrap();
        let prompts: Vec<&[u32]> = vec![&prompt[..5], &prompt[1..4], &prompt[2..8], &prompt[..1]];
        for p in &prompts {
            batcher.submit(p.to_vec(), greedy(12)).unwrap();
        }
        let (tokens, _) = run(&mut batcher, prompts.len(), 100);
        for (p, tokens) in prompts.iter().zip(&tokens) {
            assert_eq!(tokens, &solo(&model, p, 12), "{name}: {} tokens", p.len());
        }
    }
}

/// A prompt that needs more memory than there is is refused by `submit` (the requests behind it
/// are served), and a request that outgrows the memory alone finishes with `CacheFull` after
/// the tokens of `generate`.
#[test]
fn unfittable_prompts_are_rejected_and_outgrown_requests_finish() {
    if !gpu() {
        return;
    }
    let (model, prompt) = fixture("qwen3_f32");
    let cycled = |n: usize| prompt.iter().cycle().take(n).copied().collect::<Vec<_>>();
    // 256 positions: caches grow by as many.
    let mut batcher = with_memory(&model, 256, 2);
    let refused = batcher.submit(cycled(256), greedy(1)).unwrap_err();
    assert!(refused.to_string().contains("bytes"), "{refused}");
    batcher.submit(cycled(3), greedy(4)).unwrap();
    batcher.submit(cycled(240), greedy(40)).unwrap();
    let (tokens, finished) = run(&mut batcher, 2, 200);
    assert_eq!(tokens[0], solo(&model, &cycled(3), 4));
    assert_eq!(finished[0], Some(FinishReason::Length));
    assert_eq!(finished[1], Some(FinishReason::CacheFull));
    // One more than it has read: the last is not in the cache.
    assert_eq!(tokens[1], solo(&model, &cycled(240), 17));
    assert_eq!(batcher.take(1).unwrap().len(), 256);
    assert!(!batcher.is_busy());
}

/// The running requests' state stays within the limit at every step; those that outgrow it
/// together are preempted and still get `generate`'s tokens.
#[test]
fn memory_is_kept_and_preempted_requests_go_on() {
    if !gpu() {
        return;
    }
    let (model, prompt) = fixture("qwen3_f32");
    // Three requests with 512 positions each, which all grow past them.
    let mut batcher = with_memory(&model, 3 * 512, 4);
    for i in 0..4 {
        batcher.submit(prompt[i..].to_vec(), greedy(560)).unwrap();
    }
    let (mut tokens, mut most) = (vec![Vec::new(); 4], 0);
    for _ in 0..4000 {
        for event in batcher.step().unwrap() {
            match event {
                Event::Token { id, token } => tokens[id].push(token),
                Event::Finished { reason, .. } => assert_eq!(reason, FinishReason::Length),
            }
        }
        assert!(batcher.nbytes() <= batcher.memory_limit());
        most = most.max(batcher.running());
        if !batcher.is_busy() {
            break;
        }
    }
    assert_eq!(most, 3, "as many as fit");
    assert!(batcher.preemptions() > 0);
    for (i, tokens) in tokens.iter().enumerate() {
        assert_eq!(tokens, &solo(&model, &prompt[i..], 560), "request {i}");
    }
}

/// `cancel` finishes a waiting and a running request with `Cancelled` at the next step,
/// frees their state and leaves the others alone; an unknown or finished request is
/// not cancelled.
#[test]
fn cancelled_requests_finish_and_free_their_memory() {
    if !gpu() {
        return;
    }
    let (model, prompt) = fixture("qwen3_f32");
    // Room for two requests.
    let mut batcher = with_memory(&model, 2 * 512, 2);
    let running = batcher.submit(prompt[..5].to_vec(), greedy(10)).unwrap();
    let kept = batcher.submit(prompt[2..6].to_vec(), greedy(6)).unwrap();
    let waiting = batcher.submit(prompt[1..4].to_vec(), greedy(4)).unwrap();
    let mut tokens = vec![Vec::new(); 4];
    for event in batcher.step().unwrap() {
        if let Event::Token { id, token } = event {
            tokens[id].push(token);
        }
    }
    assert_eq!(batcher.running(), 2);
    assert!(batcher.cancel(running));
    assert!(batcher.cancel(waiting));
    assert!(!batcher.cancel(running), "already cancelled");
    assert!(!batcher.cancel(99), "unknown");
    let events = batcher.step().unwrap();
    for id in [running, waiting] {
        assert!(
            events.contains(&Event::Finished {
                id,
                reason: FinishReason::Cancelled
            }),
            "{events:?}"
        );
        assert!(
            !events
                .iter()
                .any(|e| matches!(e, Event::Token { id: t, .. } if *t == id)),
            "no token for a cancelled request"
        );
    }
    for event in events {
        if let Event::Token { id, token } = event {
            tokens[id].push(token);
        }
    }
    assert!(batcher.take(waiting).is_some_and(|c| c.is_empty()));
    assert_eq!(batcher.take(running).unwrap().tokens()[..5], prompt[..5]);
    // Its memory is back: another request runs next to the remaining one.
    let big = batcher
        .submit(prompt.iter().cycle().take(20).copied().collect(), greedy(2))
        .unwrap();
    let (rest, finished) = run(&mut batcher, 4, 100);
    tokens[kept].extend(&rest[kept]);
    assert_eq!(
        tokens[kept],
        solo(&model, &prompt[2..6], 6),
        "the other request"
    );
    assert_eq!(finished[kept], Some(FinishReason::Length));
    assert_eq!(finished[big], Some(FinishReason::Length));
    assert!(!batcher.cancel(kept), "finished");
}

/// What a finished request has read serves the next one with the same start: every kind of
/// layer gives the tokens of `generate_from` with that context.
#[test]
fn a_finished_request_hands_its_context_to_the_next() {
    if !gpu() {
        return;
    }
    for name in ["qwen3_f32", "gpt_oss_f32", "qwen3_5_f32", "lfm2_f32"] {
        let (model, prompt) = fixture(name);
        let mut batcher = Batcher::new(&model, BatcherOptions::default()).unwrap();
        let first = batcher.submit(prompt.clone(), greedy(6)).unwrap();
        let other = batcher.submit(prompt[2..].to_vec(), greedy(30)).unwrap();
        while !batcher
            .step()
            .unwrap()
            .iter()
            .any(|e| matches!(e, Event::Finished { id, .. } if *id == first))
        {}
        let context = batcher.take(first).expect("finished in this step");
        assert!(batcher.take(first).is_none(), "{name}: once");
        assert!(batcher.take(other).is_none(), "{name}: still running");
        assert!(
            context.len() >= prompt.len() + 5,
            "{name}: {}",
            context.len()
        );
        let mut longer = context.tokens().to_vec();
        longer.extend(&prompt[..4]);
        let mut g = generate_from(&model, context.clone(), &longer, greedy(8)).unwrap();
        let want: Vec<u32> = g.by_ref().collect::<nuvec::Result<_>>().unwrap();
        assert_eq!(g.cached_tokens(), context.len(), "{name}");
        drop(g);
        let next = batcher.submit_from(context, longer, greedy(8)).unwrap();
        let (tokens, finished) = run(&mut batcher, 3, 100);
        assert_eq!(tokens[next], want, "{name}");
        assert_eq!(finished[other], Some(FinishReason::Length), "{name}");
    }
    // A context of another model is refused.
    let (model, prompt) = fixture("qwen3_f32");
    let (hybrid, _) = fixture("qwen3_5_f32");
    let mut foreign = Context::new(&hybrid);
    foreign.read(&hybrid, &prompt[..3], 64).unwrap();
    let mut batcher = Batcher::new(&model, BatcherOptions::default()).unwrap();
    assert!(batcher.submit_from(foreign, prompt, greedy(1)).is_err());
}

/// A context that goes on from a short shared start counts with all the room it has.
#[test]
fn a_long_context_with_a_short_shared_start_counts_whole() {
    if !gpu() {
        return;
    }
    let (model, prompt) = fixture("qwen3_f32");
    let long: Vec<u32> = prompt.iter().cycle().take(600).copied().collect();
    let mut context = Context::new(&model);
    context.read(&model, &long, 2048).unwrap();
    let other = [&prompt[..4], &[1, 2, 3]].concat();
    let mut batcher = with_memory(&model, 512, 2);
    assert!(
        batcher
            .submit_from(context.clone(), other.clone(), greedy(4))
            .is_err()
    );
    let mut batcher = with_memory(&model, 768, 2);
    batcher
        .submit_from(context, other.clone(), greedy(4))
        .unwrap();
    let (tokens, _) = run(&mut batcher, 1, 20);
    assert_eq!(tokens[0], solo(&model, &other, 4));
}

/// Requests with quantized caches, from the first step or once they are longer, run next to
/// others, each with the tokens it gets alone.
#[test]
fn each_request_quantizes_its_own_cache() {
    if !gpu() {
        return;
    }
    for name in ["qwen3_5_f32", "qwen3_h64_f32"] {
        let (model, prompt) = fixture(name);
        let quantized = |bits, start| GenerateOptions {
            kv_quant: Some(KvQuant {
                bits,
                start,
                group_size: 32,
                ..Default::default()
            }),
            ..greedy(16)
        };
        let requests = [
            greedy(16),
            quantized(8, 0),
            quantized(4, 0),
            quantized(8, prompt.len() + 6),
        ];
        let mut batcher = Batcher::new(&model, BatcherOptions::default()).unwrap();
        for options in &requests {
            batcher.submit(prompt.clone(), options.clone()).unwrap();
        }
        let (tokens, _) = run(&mut batcher, requests.len(), 100);
        for (i, options) in requests.into_iter().enumerate() {
            let alone = generate(&model, &prompt, options).unwrap();
            let alone: Vec<u32> = alone.collect::<nuvec::Result<_>>().unwrap();
            assert_eq!(tokens[i], alone, "{name}: request {i}");
        }
    }
}

/// A request reaching an end-of-sequence token while its next step is already in flight
/// emits nothing after it, and the others go on with their solo tokens.
#[test]
fn a_request_ending_with_a_step_in_flight_emits_nothing_more() {
    if !gpu() {
        return;
    }
    for name in ["qwen3_f32", "qwen3_5_f32"] {
        let (mut model, prompt) = fixture(name);
        model.config.eos_token_ids.clear();
        let first = solo(&model, &prompt[..5], 8);
        // Its third token ends it (where it first appears).
        let eos = first[2];
        let end = first.iter().position(|&t| t == eos).expect("present");
        model.config.eos_token_ids = vec![eos];
        let mut batcher = Batcher::new(
            &model,
            BatcherOptions {
                max_batch: 2,
                ..Default::default()
            },
        )
        .unwrap();
        batcher.submit(prompt[..5].to_vec(), greedy(8)).unwrap();
        batcher.submit(prompt[1..7].to_vec(), greedy(8)).unwrap();
        let (tokens, finished) = run(&mut batcher, 2, 100);
        assert_eq!(tokens[0], first[..end], "{name}");
        assert_eq!(finished[0], Some(FinishReason::EndOfSequence), "{name}");
        let other = solo(&model, &prompt[1..7], 8);
        assert_eq!(tokens[1], other, "{name}");
    }
}
