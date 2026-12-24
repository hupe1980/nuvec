//! Generation throughput for several prompt lengths with one model load, as mlx-lm's
//! `stream_generate` measures it (prompt time includes the first token; memory is wired
//! before the clock starts). Prints one JSON object per run.
//!
//! ```text
//! cargo run --release -p nuvec --example bench -- --model mlx-community/Qwen3-8B-4bit \
//!     --text "Some paragraph. " --repeats 1,40,160 [--runs 2] [--max-tokens 128]
//! ```
//!
//! Each prompt is `text` repeated; generation is greedy and stops at an end-of-sequence
//! token or after `--max-tokens` (`--ignore-eos` always runs to `--max-tokens`;
//! `--stops N` adds `N` stop strings that never match, to time matching). With
//! `NUVEC_PROFILE=1`, the GPU time per kernel of each prompt length's last run goes to
//! stderr (every dispatch then runs alone, so throughput drops; `--max-tokens 1` profiles
//! prefill). `--draft N` decodes speculatively with drafts of up to `N` tokens and adds
//! the draft counts: `--drafter lookup` (default), `mtp` (with `--mtp-weights FILE` from
//! `scripts/extract_mtp.py` unless the checkpoint has its `mtp.*` weights), `suffix` or
//! `dflash` (with `--dflash-dir DIR`, a DFlash drafter's directory; `--dflash-bits 4`
//! quantizes its full-precision weights);
//! `--policy auto` (default: the drafter's measured length and kill switch; `--draft`
//! then only switches speculation on), `adaptive` (pause after rejected drafts) or
//! `fixed`. `--row-exact` makes speculative and batched tokens plain decoding's, bit for
//! bit (`GenerateOptions::row_exact`). `--text-file F` reads the prompt text from a file.
//!
//! Token-id prompts (files with one prompt per line, comma-separated ids):
//!
//! - `--ids-file A[,B…]`: time to first token of each file's first line, per run.
//! - `--phase memory-load|memory-decode|memory-prefill:N --ids-file F`: one phase in this
//!   process, then the peak memory (allocator plus mapped files) and its parts.
//! - `--phase load --first-token-ids F`: seconds to a loaded model and to the first token.
//! - `--paged-kv8` selects eight-bit pages for batch timing. `--timing-only` skips the solo replay.
//! - `--batch N --ids-file F`: the first `N` lines served together by a `Batcher`
//!   (128 tokens each, end-of-sequence ignored), compared with each prompt alone.
//!
//! `--trace FILE` replays a multi-turn trace (turns separated by `---` lines; each turn's
//! prompt is the history so far, earlier outputs included, plus the turn) with plain
//! decoding, prompt lookup and SuffixDecoding (whose store remembers each finished turn),
//! and prints one JSON object per drafter: decode tokens/s over the trace, drafts, and
//! whether every turn's tokens equal plain decoding's.

use std::time::Instant;

use nuvec::lm::{
    Batcher, BatcherOptions, DraftPolicy, Drafter, Event, GenerateOptions, MtpDrafter,
    PromptLookup, Stop, SuffixDecoding, WiredLimit, generate, load, speculative_generate,
};

/// The prompts of an ids file: one per line, comma-separated token ids.
fn read_ids(path: &str) -> Vec<Vec<u32>> {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| fail(&format!("{path}: {e}")));
    text.lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            l.split(',')
                .map(|t| {
                    t.trim()
                        .parse()
                        .unwrap_or_else(|_| fail(&format!("{path}: bad id {t:?}")))
                })
                .collect()
        })
        .collect()
}

fn fail(msg: &str) -> ! {
    eprintln!("bench: {msg}");
    std::process::exit(1)
}

fn decode_rate(tokens: usize, seconds: f64) -> f64 {
    if seconds > 0.0 {
        tokens.saturating_sub(1) as f64 / seconds
    } else {
        0.0
    }
}

#[test]
fn decode_excludes_first_token() {
    assert_eq!(decode_rate(0, 0.01), 0.0);
    assert_eq!(decode_rate(1, 0.01), 0.0);
    assert_eq!(decode_rate(3, 0.0), 0.0);
    assert_eq!(decode_rate(3, 0.5), 4.0);
}

fn main() -> nuvec::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let value = |flag: &str| {
        args.iter()
            .position(|a| a == flag)
            .and_then(|i| args.get(i + 1))
            .cloned()
    };
    let number = |flag: &str, default: usize| {
        value(flag).map_or(default, |v| {
            v.parse()
                .unwrap_or_else(|_| fail(&format!("{flag}: not a number")))
        })
    };
    if nuvec::default_device() == nuvec::Device::cpu() {
        fail("no GPU");
    }
    let model_id = value("--model").unwrap_or_else(|| "mlx-community/Qwen3-8B-4bit".into());
    let text = match value("--text-file") {
        Some(f) => std::fs::read_to_string(&f).unwrap_or_else(|e| fail(&format!("{f}: {e}"))),
        None => value("--text").unwrap_or_else(|| "Hello. ".into()),
    };
    let drafter = value("--drafter").unwrap_or_else(|| "lookup".into());
    let policy = value("--policy").unwrap_or_else(|| "auto".into());
    let repeats: Vec<usize> = value("--repeats").map_or_else(Vec::new, |v| {
        v.split(',')
            .map(|r| {
                r.parse()
                    .unwrap_or_else(|_| fail("--repeats: not a number"))
            })
            .collect()
    });
    let runs = number("--runs", 2);
    let draft = number("--draft", 0);
    let ignore_eos = args.iter().any(|a| a == "--ignore-eos");
    let phase = value("--phase");
    let mut options = GenerateOptions {
        max_tokens: number("--max-tokens", 128),
        row_exact: args.iter().any(|a| a == "--row-exact"),
        ..Default::default()
    };
    let stops = number("--stops", 0);

    let load_start = Instant::now();
    let (mut model, tokenizer) = load(&model_id)?;
    if let Some(path) = value("--mtp-weights") {
        model.attach_mtp(&path)?;
    }
    let model_ready = load_start.elapsed().as_secs_f64();
    if stops > 0 {
        // Stop strings that never match, to time matching itself (`--stops N`).
        let strings: Vec<String> = (0..stops).map(|i| format!("\u{1}stop {i}\u{2}")).collect();
        options.stop = Stop::strings(&tokenizer, &strings)?;
    }
    if ignore_eos || value("--batch").is_some() || phase.is_some() {
        model.config.eos_token_ids.clear();
    }
    let _wired = WiredLimit::new();

    // The time to the first token, then the tokens after it, the time they took and the
    // count (the first included).
    let drafts = std::cell::Cell::new(nuvec::lm::SpeculativeStats::default());
    let emit_ids = args.iter().any(|a| a == "--emit-ids");
    let profile = args.iter().any(|a| a == "--time-stages");
    let rounds = std::cell::RefCell::new(Vec::new());
    let output_ids = std::cell::RefCell::new(Vec::new());
    let run = |ids: &[u32], options: GenerateOptions| -> nuvec::Result<(f64, f64, usize)> {
        let start = Instant::now();
        let mut speculative = None;
        let mut plain = None;
        let generation: &mut dyn Iterator<Item = nuvec::Result<u32>> = if draft > 0 {
            let d: Box<dyn Drafter> = match drafter.as_str() {
                "lookup" => Box::new(PromptLookup::default()),
                "mtp" => Box::new(MtpDrafter::new(&model)?),
                "suffix" => Box::new(SuffixDecoding::default()),
                "dflash" => {
                    let dir = value("--dflash-dir").unwrap_or_else(|| fail("--dflash-dir"));
                    let d = match value("--dflash-bits") {
                        Some(b) => nuvec::lm::DFlashDrafter::load_quantized(
                            &dir,
                            &model,
                            nuvec::Quant::affine(
                                64,
                                b.parse().unwrap_or_else(|_| fail("--dflash-bits")),
                            ),
                        )?,
                        None => nuvec::lm::DFlashDrafter::load(&dir, &model)?,
                    };
                    Box::new(d)
                }
                d => fail(&format!("--drafter {d}: lookup, mtp, suffix or dflash")),
            };
            let policy = match policy.as_str() {
                "auto" => DraftPolicy::Auto,
                "adaptive" => DraftPolicy::Adaptive(draft),
                "fixed" => DraftPolicy::Fixed(draft),
                "tree" => DraftPolicy::Tree(draft),
                p => fail(&format!("--policy {p}: auto, adaptive, fixed or tree")),
            };
            let mut g = speculative_generate(&model, ids, options, d, policy)?;
            if emit_ids || profile {
                g.record_rounds(profile);
            }
            speculative.insert(g)
        } else {
            plain.insert(generate(&model, ids, options)?)
        };
        let first = generation.next().map_or(Ok(None), |t| t.map(Some))?;
        let first_seconds = start.elapsed().as_secs_f64();
        let decode_start = Instant::now();
        let mut count = 0;
        output_ids.borrow_mut().clear();
        // Both end at an end-of-sequence token (not yielded).
        for id in first.into_iter().map(Ok).chain(generation) {
            let token = id?;
            if emit_ids {
                output_ids.borrow_mut().push(token);
            }
            count += 1;
        }
        let decode_seconds = decode_start.elapsed().as_secs_f64();
        if let Some(g) = &mut speculative {
            rounds.replace(g.take_rounds());
            let stats = g.stats();
            drafts.set(stats);
            if stats.pauses > 0 {
                eprintln!("kill switch: {} pauses", stats.pauses);
            }
        }
        Ok((first_seconds, decode_seconds, count))
    };
    let warm_up = || run(&tokenizer.encode(&text), options.clone());

    match phase.as_deref() {
        Some("load") => {
            let path = value("--first-token-ids").unwrap_or_else(|| fail("--first-token-ids"));
            let ids = &read_ids(&path)[0];
            let one = GenerateOptions {
                max_tokens: 1,
                ..options
            };
            let (first, _, _) = run(ids, one)?;
            println!(
                "{{\"phase\": \"load\", \"model_ready_s\": {model_ready:.4}, \
                 \"first_token_s\": {:.4}}}",
                model_ready + first
            );
            return Ok(());
        }
        Some(p) if p.starts_with("memory-") => {
            if p != "memory-load" {
                let path = value("--ids-file").unwrap_or_else(|| fail("--ids-file"));
                let ids = &read_ids(&path)[0];
                warm_up()?;
                nuvec::memory::reset_peak_memory();
                let max_tokens = if p == "memory-decode" {
                    options.max_tokens
                } else {
                    1
                };
                run(
                    ids,
                    GenerateOptions {
                        max_tokens,
                        ..options
                    },
                )?;
            }
            let m = nuvec::memory::stats();
            println!(
                "{{\"phase\": \"{p}\", \"peak_with_mapped_bytes\": {}, \"peak_bytes\": {}, \
                 \"active_bytes\": {}, \"mapped_bytes\": {}}}",
                m.peak_with_mapped,
                m.peak,
                m.active,
                m.active_with_mapped.saturating_sub(m.active)
            );
            return Ok(());
        }
        Some(p) => fail(&format!("unknown phase {p:?}")),
        None => {}
    }

    if let Some(path) = value("--trace") {
        let text = std::fs::read_to_string(&path).unwrap_or_else(|e| fail(&format!("{path}: {e}")));
        let turns: Vec<&str> = text
            .split("\n---\n")
            .map(str::trim)
            .filter(|t| !t.is_empty())
            .collect();
        warm_up()?;
        let mut reference: Vec<Vec<u32>> = Vec::new();
        for which in ["plain", "lookup", "suffix"] {
            let mut suffix = SuffixDecoding::default();
            let mut context: Vec<u32> = Vec::new();
            let (mut tokens, mut seconds, mut drafted, mut accepted, mut verifies) =
                (0usize, 0.0f64, 0usize, 0usize, 0usize);
            let mut matches = true;
            for (i, turn) in turns.iter().enumerate() {
                context.extend(tokenizer.encode(&format!("{turn}\n")));
                let mut speculative = None;
                let mut plain = None;
                let generation: &mut dyn Iterator<Item = nuvec::Result<u32>> = match which {
                    "plain" => plain.insert(generate(&model, &context, options.clone())?),
                    "lookup" => speculative.insert(speculative_generate(
                        &model,
                        &context,
                        options.clone(),
                        Box::new(PromptLookup::default()) as Box<dyn Drafter>,
                        DraftPolicy::Auto,
                    )?),
                    _ => speculative.insert(speculative_generate(
                        &model,
                        &context,
                        options.clone(),
                        Box::new(&mut suffix) as Box<dyn Drafter + '_>,
                        DraftPolicy::Auto,
                    )?),
                };
                let first = generation.next().transpose()?;
                let start = Instant::now();
                let mut out: Vec<u32> = first.into_iter().collect();
                for id in generation {
                    out.push(id?);
                }
                seconds += start.elapsed().as_secs_f64();
                tokens += out.len().saturating_sub(1);
                if let Some(g) = &speculative {
                    let stats = g.stats();
                    (drafted, accepted, verifies) = (
                        drafted + stats.drafted,
                        accepted + stats.accepted,
                        verifies + stats.verifies,
                    );
                }
                drop(speculative);
                match which {
                    "plain" => reference.push(out.clone()),
                    _ => matches &= reference.get(i) == Some(&out),
                }
                if which == "suffix" {
                    suffix.remember(&[context.as_slice(), &out].concat());
                }
                context.extend(&out);
            }
            println!(
                "{{\"trace\": \"{}\", \"drafter\": \"{which}\", \"turns\": {}, \
                 \"tokens\": {tokens}, \"decode\": {:.2}, \"drafted\": {drafted}, \
                 \"accepted\": {accepted}, \"verifies\": {verifies}, \"matches_plain\": {matches}}}",
                std::path::Path::new(&path)
                    .file_stem()
                    .map_or_else(String::new, |f| f.to_string_lossy().into_owned()),
                turns.len(),
                tokens as f64 / seconds.max(1e-9),
            );
        }
        return Ok(());
    }

    if let Some(n) = value("--batch") {
        let n: usize = n.parse().unwrap_or_else(|_| fail("--batch: not a number"));
        let path = value("--ids-file").unwrap_or_else(|| fail("--ids-file"));
        let prompts: Vec<Vec<u32>> = read_ids(&path).into_iter().take(n).collect();
        if n == 0 {
            fail("--batch must be positive");
        }
        if prompts.len() < n {
            fail(&format!("{path}: fewer than {n} prompts"));
        }
        warm_up()?;
        let longest = prompts.iter().map(Vec::len).max().unwrap_or(0);
        let block_size = 16;
        let blocks = n * (longest + options.max_tokens).div_ceil(block_size) + n;
        let config = BatcherOptions {
            blocks: Some(blocks),
            block_size,
            max_batch: n,
            ..Default::default()
        };
        let kv8 = args.iter().any(|s| s == "--paged-kv8");
        let mut batcher = if kv8 {
            Batcher::new_quantized(&model, config)?
        } else {
            Batcher::new(&model, config)?
        };
        let kv_capacity_bytes = batcher.kv_capacity_bytes();
        nuvec::memory::reset_peak_memory();
        let mut prefill_peak = 0;
        let mut first_token_s = 0.0;
        let mut itl = Vec::new();
        let mut last_token = vec![None::<Instant>; n];
        nuvec::metal::profile::reset();
        let start = Instant::now();
        let mut outputs = vec![Vec::new(); n];
        let mut ids = Vec::new();
        for p in &prompts {
            ids.push(batcher.submit(p.clone(), options.clone())?);
        }
        let mut finished = 0;
        let mut first_tokens = 0;
        let mut decode_tokens = 0;
        let mut decode_start = start;
        while finished < n {
            for event in batcher.step()? {
                match event {
                    Event::Token { id, token } => {
                        let i = ids
                            .iter()
                            .position(|&r| r == id)
                            .expect("a submitted request");
                        if first_tokens == n {
                            decode_tokens += 1;
                        }
                        let now = Instant::now();
                        if let Some(last) = last_token[i].replace(now) {
                            itl.push(now.duration_since(last).as_secs_f64());
                        }
                        if outputs[i].is_empty() {
                            if first_tokens == 0 {
                                first_token_s = start.elapsed().as_secs_f64();
                            }
                            first_tokens += 1;
                            if first_tokens == n {
                                decode_start = Instant::now();
                                prefill_peak = nuvec::memory::stats().peak_with_mapped;
                                nuvec::memory::reset_peak_memory();
                            }
                        }
                        outputs[i].push(token);
                    }
                    Event::Finished { id, reason } => {
                        if reason != nuvec::lm::FinishReason::Length {
                            fail(&format!("batch request {id} ended early: {reason:?}"));
                        }
                        finished += 1;
                    }
                }
            }
        }
        let wall = start.elapsed().as_secs_f64();
        let decode_wall = decode_start.elapsed().as_secs_f64();
        let decode_peak = nuvec::memory::stats().peak_with_mapped;
        drop(batcher);
        if nuvec::metal::profile::enabled() {
            print_profile(&format!("{n} requests"));
        }
        if outputs
            .iter()
            .any(|tokens| tokens.len() != options.max_tokens)
        {
            fail("incomplete batch output");
        }
        let total: usize = outputs.iter().map(Vec::len).sum();
        let matches = if kv8 || args.iter().any(|s| s == "--timing-only") {
            None // The dense solo generator uses a different first-position quantization schedule.
        } else {
            let mut matches = true;
            for (prompt, out) in prompts.iter().zip(&outputs) {
                let solo = generate(&model, prompt, options.clone())?
                    .collect::<nuvec::Result<Vec<_>>>()?;
                matches &= &solo == out;
            }
            Some(matches)
        };
        itl.sort_by(f64::total_cmp);
        let optional =
            |value: Option<&f64>| value.map_or_else(|| "null".to_owned(), ToString::to_string);
        let matches = matches.map_or("null", |yes| if yes { "true" } else { "false" });
        let format = if kv8 { "affine8-g64" } else { "dense" };
        println!(
            "{{\"level\": {n}, \"total_tokens\": {total}, \"wall_s\": {wall:.4}, \
             \"decode_wall_s\": {decode_wall:.4}, \"decode_tokens\": {}, \"matches_solo\": {matches}, \
             \"kv_format\": \"{format}\", \"kv_capacity_bytes\": {kv_capacity_bytes}, \
             \"prefill_peak_bytes\": {prefill_peak}, \"decode_peak_bytes\": {decode_peak}, \
             \"first_token_s\": {first_token_s}, \"itl_p50_s\": {}, \"itl_p95_s\": {}}}",
            decode_tokens,
            optional(itl.get(itl.len() / 2)),
            optional(itl.get(95 * itl.len() / 100))
        );
        return Ok(());
    }

    // Warm-up (kernel compilation, first faults of the weights).
    warm_up()?;
    nuvec::memory::reset_peak_memory();
    if let Some(files) = value("--ids-file") {
        let one = GenerateOptions {
            max_tokens: 1,
            ..options.clone()
        };
        for path in files.split(',') {
            let ids = &read_ids(path)[0];
            for _ in 0..runs {
                nuvec::metal::profile::reset();
                let (first, _, _) = run(ids, one.clone())?;
                let peak = nuvec::memory::stats().peak_with_mapped;
                println!(
                    "{{\"ids_file\": \"{}\", \"prompt_tokens\": {}, \"ttft_s\": {first:.4}, \
                     \"prefill\": {:.2}, \"peak_bytes\": {peak}}}",
                    std::path::Path::new(path)
                        .file_name()
                        .map_or_else(String::new, |f| f.to_string_lossy().into_owned()),
                    ids.len(),
                    ids.len() as f64 / first
                );
            }
            if nuvec::metal::profile::enabled() {
                print_profile(&format!("{} prompt tokens", ids.len()));
            }
        }
    }
    for &r in &repeats {
        let ids = tokenizer.encode(&text.repeat(r));
        for _ in 0..runs {
            nuvec::metal::profile::reset();
            let (first, decode_seconds, tokens) = run(&ids, options.clone())?;
            let prefill = ids.len() as f64 / first;
            let decode = decode_rate(tokens, decode_seconds);
            // The one peak metric: allocator memory plus mapped weights (MLX's
            // `get_peak_memory` counts its copied weights).
            let peak = nuvec::memory::stats().peak_with_mapped;
            let stats = drafts.get();
            let details = if emit_ids || profile {
                let trace = rounds.borrow().iter().map(|r| {
                    let elapsed = r.target_time.map_or_else(|| "null".to_owned(), |t| t.as_secs_f64().to_string());
                    format!("{{\"start\":{},\"draft\":{:?},\"accepted\":{},\"next\":{},\"target_s\":{elapsed}}}",
                            r.start, r.draft, r.accepted, r.next)
                }).collect::<Vec<_>>().join(",");
                format!(
                    ", \"ids\": {:?}, \"verifies\": {}, \"max_verify_rows\": {}, \"draft_s\": {}, \"verify_s\": {}, \"rounds\": [{trace}]",
                    output_ids.borrow(),
                    stats.verifies,
                    stats.max_verify_rows,
                    stats.draft_time.as_secs_f64(),
                    stats.verify_time.as_secs_f64()
                )
            } else {
                String::new()
            };
            println!(
                "{{\"repeats\": {r}, \"prompt_tokens\": {}, \"prefill\": {prefill:.2}, \
                 \"model_ready_s\": {model_ready:.6}, \"ttft_s\": {first:.6}, \"decode\": {decode:.2}, \"decode_s\": \
                 {decode_seconds:.6}, \"tokens\": {tokens}, \"peak_bytes\": {peak}, \
                 \"drafted\": {}, \"accepted\": {}{details}}}",
                ids.len(),
                stats.drafted,
                stats.accepted
            );
        }
        if nuvec::metal::profile::enabled() {
            print_profile(&format!("{} prompt tokens", ids.len()));
        }
    }
    Ok(())
}

/// The profiler's GPU time per kernel since the last report (the top 25), to stderr.
fn print_profile(what: &str) {
    let rows = nuvec::metal::profile::report();
    let total: f64 = rows.iter().map(|r| r.2).sum();
    let dispatches: u64 = rows.iter().map(|r| r.1).sum();
    eprintln!(
        "GPU time, {what}: {:.1} ms in {dispatches} dispatches",
        total * 1e3
    );
    for (kernel, n, seconds) in rows.iter().take(25) {
        eprintln!(
            "{:>8.2} ms {:>5.1}% {n:>6}  {kernel}",
            seconds * 1e3,
            100.0 * seconds / total
        );
    }
}
