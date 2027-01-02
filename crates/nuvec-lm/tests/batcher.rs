//! The serving batcher never loses, starves or corrupts a request: one-token
//! prompts, prompts that can never fit, requests that outgrow the memory, preemption,
//! cancellation, sessions and shared starts. On the tiny fixture models of `tests/lm.rs`; skipped
//! without a Metal or CUDA device.

#![cfg(any(target_os = "macos", target_os = "linux"))]

use std::path::PathBuf;

use nuvec::{Array, Device, Stream, set_default_stream};
use nuvec_lm::{
    Batcher, BatcherOptions, Context, Event, FinishReason, GenerateOptions, KvQuant, Model,
    Session, generate, load_model,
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
        for event in batcher.step() {
            match event {
                Event::Token { id, token } => {
                    assert!(
                        finished[id].is_none(),
                        "request {id}: a token after finishing"
                    );
                    tokens[id].push(token);
                }
                Event::Finished { id, reason, .. } => {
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
        for event in batcher.step() {
            match event {
                Event::Token { id, token } => tokens[id].push(token),
                Event::Finished { reason, .. } => assert_eq!(reason, FinishReason::Length),
            }
        }
        let stats = batcher.stats();
        assert!(stats.nbytes <= stats.memory_limit);
        most = most.max(stats.running);
        if !batcher.is_busy() {
            break;
        }
    }
    assert_eq!(most, 3, "as many as fit");
    assert!(batcher.stats().preemptions > 0);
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
    // A step reads prompts for a limited time, and a GPU's first one compiles its kernels.
    for _ in 0..100 {
        for event in batcher.step() {
            if let Event::Token { id, token } = event {
                tokens[id].push(token);
            }
        }
        if batcher.stats().running == 2 {
            break;
        }
    }
    assert_eq!(batcher.stats().running, 2);
    assert!(batcher.cancel(running));
    assert!(batcher.cancel(waiting));
    assert!(!batcher.cancel(running), "already cancelled");
    assert!(!batcher.cancel(99), "unknown");
    let events = batcher.step();
    for id in [running, waiting] {
        assert!(
            events.contains(&Event::Finished {
                id,
                reason: FinishReason::Cancelled,
                cached_tokens: 0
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

/// A session goes on from what its last request has read, whatever ended that, and is busy in
/// between: every kind of layer gives the tokens of `generate` with that session.
#[test]
fn a_session_goes_on_in_the_batch() {
    if !gpu() {
        return;
    }
    for name in ["qwen3_f32", "gpt_oss_f32", "qwen3_5_f32", "lfm2_f32"] {
        let (model, prompt) = fixture(name);
        let with = |session: &Session, max| GenerateOptions {
            session: Some(session.clone()),
            ..greedy(max)
        };
        let mut batcher = Batcher::new(&model, BatcherOptions::default()).unwrap();
        let session = Session::new();
        let first = batcher.submit(prompt.clone(), with(&session, 6)).unwrap();
        assert!(batcher.submit(prompt.clone(), with(&session, 6)).is_err());
        batcher.submit(prompt[2..].to_vec(), greedy(30)).unwrap();
        let (tokens, _) = run(&mut batcher, 2, 100);
        assert_eq!(tokens[first], solo(&model, &prompt, 6), "{name}");
        let read = session.context().unwrap().expect("given back");
        assert_eq!(read.len(), prompt.len() + 5, "{name}");
        let mut longer = read.tokens().to_vec();
        longer.extend(&prompt[..4]);
        let alone = Session::from_context(read.clone());
        let mut g = generate(&model, &longer, with(&alone, 8)).unwrap();
        let want: Vec<u32> = g.by_ref().collect::<nuvec::Result<_>>().unwrap();
        assert_eq!(g.cached_tokens(), read.len(), "{name}");
        drop(g);
        let next = batcher.submit(longer, with(&session, 8)).unwrap();
        let mut tokens = Vec::new();
        while batcher.is_busy() {
            for event in batcher.step() {
                match event {
                    Event::Token { token, .. } => tokens.push(token),
                    Event::Finished { cached_tokens, .. } => assert_eq!(cached_tokens, read.len()),
                }
            }
        }
        assert_eq!(tokens, want, "{name}");
        // Cancelled, dropped with the batcher or refused: the session has its state again.
        let id = batcher.submit(prompt.clone(), with(&session, 8)).unwrap();
        assert_eq!(id, next + 1);
        batcher.step();
        assert!(session.context().is_err(), "{name}: busy");
        batcher.cancel(id);
        batcher.step();
        let read = session.context().unwrap().unwrap();
        assert_eq!(read.tokens()[..prompt.len()], prompt, "{name}");
        batcher.submit(prompt.clone(), with(&session, 8)).unwrap();
        batcher.step();
        drop(batcher);
        assert!(session.context().unwrap().is_some(), "{name}");
    }
    // A context of another model is refused.
    let (model, prompt) = fixture("qwen3_f32");
    let (hybrid, _) = fixture("qwen3_5_f32");
    let mut foreign = Context::new(&hybrid);
    foreign.read(&hybrid, &prompt[..3], 64).unwrap();
    let foreign = Session::from_context(foreign);
    let mut batcher = Batcher::new(&model, BatcherOptions::default()).unwrap();
    let options = GenerateOptions {
        session: Some(foreign.clone()),
        ..greedy(1)
    };
    assert!(batcher.submit(prompt, options).is_err());
    assert_eq!(foreign.context().unwrap().unwrap().len(), 3);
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
    let options = GenerateOptions {
        session: Some(Session::from_context(context)),
        ..greedy(4)
    };
    let mut batcher = with_memory(&model, 512, 2);
    assert!(batcher.submit(other.clone(), options.clone()).is_err());
    let mut batcher = with_memory(&model, 768, 2);
    batcher.submit(other.clone(), options).unwrap();
    let (tokens, _) = run(&mut batcher, 1, 20);
    assert_eq!(tokens[0], solo(&model, &other, 4));
}

/// Steps until idle: each request's tokens and how many of its prompt tokens were read before.
fn reused(batcher: &mut Batcher<'_>, tokens: &mut [Vec<u32>]) -> Vec<usize> {
    let mut cached = vec![0; tokens.len()];
    while batcher.is_busy() {
        for event in batcher.step() {
            match event {
                Event::Token { id, token } => tokens[id].push(token),
                Event::Finished {
                    id,
                    reason,
                    cached_tokens,
                } => {
                    assert_eq!(reason, FinishReason::Length);
                    cached[id] = cached_tokens;
                }
            }
        }
        let stats = batcher.stats();
        assert!(stats.nbytes <= stats.memory_limit);
    }
    cached
}

/// Requests go on from what a kept, a running or a half-read one has read, and give the tokens
/// they give from nothing; not those that are row-exact, and none with sharing off.
#[test]
fn shared_starts_are_read_once() {
    if !gpu() {
        return;
    }
    let free = |max_tokens| GenerateOptions {
        max_tokens,
        // Several chunks per prompt.
        prefill_step: 40,
        ..Default::default()
    };
    for name in [
        "qwen3_f32",
        "gpt_oss_f32",
        "gemma3_f32",
        "qwen3_5_f32",
        "lfm2_f32",
        "granite4_moe_f32",
        "qwen4_moe_f32",
    ] {
        let (mut model, prompt) = fixture(name);
        model.config.eos_token_ids.clear();
        let start: Vec<u32> = prompt.iter().cycle().take(150).copied().collect();
        let asks: Vec<Vec<u32>> = (0..5u32)
            .map(|i| [&start[..], &[i + 1, 7, i + 3]].concat())
            .collect();
        let want: Vec<Vec<u32>> = asks
            .iter()
            .map(|p| {
                let g = generate(&model, p, free(12)).unwrap();
                g.collect::<nuvec::Result<_>>().unwrap()
            })
            .collect();
        for shared_prefixes in [16, 1, 0] {
            let options = BatcherOptions {
                shared_prefixes,
                ..Default::default()
            };
            let mut batcher = Batcher::new(&model, options).unwrap();
            // Three at once: the first reads, the others wait for it. One more while they
            // run, and one when all have finished.
            let mut tokens = vec![Vec::new(); 4];
            for p in &asks[..3] {
                batcher.submit(p.clone(), free(12)).unwrap();
            }
            while tokens[0].len() < 3 {
                for event in batcher.step() {
                    if let Event::Token { id, token } = event {
                        tokens[id].push(token);
                    }
                }
            }
            batcher.submit(asks[3].clone(), free(12)).unwrap();
            let mut cached = reused(&mut batcher, &mut tokens);
            batcher.submit(asks[4].clone(), free(12)).unwrap();
            tokens.push(Vec::new());
            cached.push(reused(&mut batcher, &mut tokens)[4]);
            assert_eq!(tokens, want, "{name}");
            let shared = if shared_prefixes == 0 { 0 } else { 150 };
            assert_eq!(cached[0], 0, "{name}");
            for (i, &c) in cached.iter().enumerate().skip(1) {
                // The last one shares at least the start.
                assert_eq!(c, shared, "{name}: request {i}, {shared_prefixes} kept");
            }
            let stats = batcher.stats();
            assert!(stats.kept <= shared_prefixes, "{name}: {stats:?}");
            assert_eq!(stats.cached_tokens, cached.iter().sum::<usize>());
            assert_eq!(stats.generated_tokens, 5 * 12);
        }
        // A row-exact request takes nothing from others.
        let mut batcher = Batcher::new(&model, BatcherOptions::default()).unwrap();
        batcher.submit(asks[0].clone(), free(4)).unwrap();
        batcher.submit(asks[1].clone(), greedy(4)).unwrap();
        let mut tokens = vec![Vec::new(); 2];
        assert_eq!(reused(&mut batcher, &mut tokens), [0, 0], "{name}");
    }
}

/// Kept state makes room: requests that fill the memory run as if there were none.
#[test]
fn kept_state_gives_way() {
    if !gpu() {
        return;
    }
    let (model, prompt) = fixture("qwen3_f32");
    let cycled = |from: usize, n| prompt.iter().cycle().skip(from).take(n).copied().collect();
    let mut batcher = with_memory(&model, 3 * 512, 4);
    let options = || GenerateOptions {
        max_tokens: 4,
        ..Default::default()
    };
    for i in 0..6 {
        batcher.submit(cycled(i, 60), options()).unwrap();
    }
    let mut tokens = vec![Vec::new(); 7];
    reused(&mut batcher, &mut tokens);
    assert!(batcher.stats().kept > 0);
    batcher.submit(cycled(0, 1100), options()).unwrap();
    reused(&mut batcher, &mut tokens);
    assert_eq!(tokens[6], solo(&model, &cycled(0, 1100), 4));
    assert_eq!(batcher.stats().preemptions, 0);
}

/// While a long prompt is read, a running request goes on, a short prompt passes, and a
/// cancelled one ends at the next step.
#[test]
fn a_long_prompt_holds_nobody_up() {
    if !gpu() {
        return;
    }
    let (model, prompt) = fixture("qwen3_f32");
    let long = |n: usize| -> Vec<u32> { prompt.iter().cycle().skip(1).take(n).copied().collect() };
    let mut batcher = Batcher::new(&model, BatcherOptions::default()).unwrap();
    let running = batcher.submit(prompt.clone(), greedy(400)).unwrap();
    batcher.step();
    let whole = batcher.submit(long(20_000), greedy(4)).unwrap();
    let short = batcher.submit(prompt[3..7].to_vec(), greedy(4)).unwrap();
    let mut order = Vec::new();
    let mut beside = 0;
    while !order.contains(&whole) {
        let read = batcher.stats().reading > 0;
        for event in batcher.step() {
            match event {
                Event::Token { id, .. } => beside += usize::from(id == running && read),
                Event::Finished { id, .. } => order.push(id),
            }
        }
    }
    assert!(beside > 3, "{beside} tokens beside the prompt");
    assert_eq!(order[0], short, "{order:?}");
    let doomed = batcher.submit(long(20_000), greedy(4)).unwrap();
    batcher.step();
    assert!(batcher.cancel(doomed));
    let events = batcher.step();
    let ended = |e: &Event| matches!(e, Event::Finished { id, .. } if *id == doomed);
    assert!(events.iter().any(ended), "{events:?}");
}

/// The queue holds as many as it may, and refuses more with an error of its own kind.
#[test]
fn a_full_queue_refuses() {
    if !gpu() {
        return;
    }
    let (model, prompt) = fixture("qwen3_f32");
    let options = BatcherOptions {
        max_waiting: 2,
        ..Default::default()
    };
    let mut batcher = Batcher::new(&model, options).unwrap();
    for _ in 0..2 {
        batcher.submit(prompt.clone(), greedy(4)).unwrap();
    }
    let session = Session::new();
    let more = GenerateOptions {
        session: Some(session.clone()),
        ..greedy(4)
    };
    let refused = batcher.submit(prompt.clone(), more.clone()).unwrap_err();
    assert!(matches!(refused, nuvec::Error::Busy(_)), "{refused}");
    assert!(session.context().is_ok(), "not taken");
    batcher.step();
    batcher.submit(prompt.clone(), more).unwrap();
    let (tokens, _) = run(&mut batcher, 3, 100);
    assert_eq!(tokens[2], solo(&model, &prompt, 4));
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

/// Prompts read as one batch give way between layers: a step returns soon, one of them can be
/// cancelled, and the others give the tokens they give alone.
#[test]
fn prompts_read_together_can_be_cancelled() {
    if !gpu() {
        return;
    }
    let (model, _) = fixture("qwen2_q4");
    let prompts: Vec<Vec<u32>> = (0..4)
        .map(|i| (0..400).map(|j| (i * 37 + j * 11) % 120).collect())
        .collect();
    let mut batcher = Batcher::new(&model, BatcherOptions::default()).unwrap();
    for prompt in &prompts {
        batcher.submit(prompt.clone(), greedy(5)).unwrap();
    }
    assert!(batcher.cancel(1));
    let (tokens, finished) = run(&mut batcher, 4, 100);
    for (i, prompt) in prompts.iter().enumerate() {
        match i {
            1 => assert_eq!(finished[i], Some(FinishReason::Cancelled)),
            _ => assert_eq!(tokens[i], solo(&model, prompt, 5), "request {i}"),
        }
    }
}
