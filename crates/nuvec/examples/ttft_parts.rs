//! Measure one prefill chunk and the first completed token on Metal.
//! Use the same prompt with `scripts/benchmarks/ttft_parts.py` for MLX.
//!
//! ```text
//! cargo run --release -p nuvec --example ttft_parts -- --model DIR [--tokens N | --ids-file FILE] [--runs N] [--generate | --no-clear]
//! ```

use std::io::Read;
use std::time::Instant;

use nuvec::lm::load_model;
use nuvec::{Array, Device, Stream, async_eval, eval, set_default_stream};

fn prompt_ids(input: impl Read) -> Result<Vec<u32>, &'static str> {
    let mut row = String::new();
    input
        .take(32769)
        .read_to_string(&mut row)
        .map_err(|_| "cannot read prompt")?;
    if row.len() > 32768 || row.lines().count() != 1 {
        return Err("expected one prompt line up to 32 KiB");
    }
    let ids = row
        .split(',')
        .map(|s| {
            let s = s.trim();
            if !s.bytes().all(|b| b.is_ascii_digit()) {
                return Err("expected decimal token IDs");
            }
            s.parse().map_err(|_| "invalid token ID")
        })
        .collect::<Result<Vec<_>, _>>()?;
    if !(2..=2049).contains(&ids.len()) {
        return Err("expected 2 to 2049 tokens");
    }
    Ok(ids)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let mut dir = None;
    let mut prompt = None;
    let mut runs = 20usize;
    let mut clear = true;
    let mut whole = false;
    while let Some(flag) = args.next() {
        match flag.as_str() {
            "--model" => dir = Some(args.next().ok_or("missing model path")?),
            "--runs" => runs = args.next().ok_or("missing run count")?.parse()?,
            "--generate" => whole = true,
            "--no-clear" => clear = false,
            "--tokens" | "--ids-file" if prompt.is_some() => {
                return Err("choose one prompt source".into());
            }
            "--ids-file" => {
                prompt = Some(prompt_ids(std::fs::File::open(
                    args.next().ok_or("missing prompt file")?,
                )?)?)
            }
            "--tokens" => {
                let n: u32 = args.next().ok_or("missing token count")?.parse()?;
                if !(2..=2049).contains(&n) {
                    return Err("expected 2 to 2049 tokens".into());
                }
                prompt = Some((1000..1000 + n).collect());
            }
            _ => return Err("unknown option".into()),
        }
    }
    if runs == 0 || (whole && !clear) {
        return Err("use positive --runs and choose either --generate or --no-clear".into());
    }
    let prompt = prompt.unwrap_or_else(|| (1000..1025).collect());
    let tokens = prompt.len();
    set_default_stream(Stream::default_for(Device::gpu(0)));
    let model = load_model(std::path::Path::new(&dir.ok_or("expected --model DIR")?))?;
    if prompt
        .iter()
        .any(|&id| id as usize >= model.config.vocab_size)
    {
        return Err("token ID outside model vocabulary".into());
    }
    let ms = |a: Instant, b: Instant| (b - a).as_secs_f64() * 1e3;
    if whole {
        // `generate` itself, timed as the parity record times it.
        let options = nuvec::lm::GenerateOptions {
            max_tokens: 1,
            ignore_eos: true,
            ..Default::default()
        };
        for run in 0..=runs {
            let t0 = Instant::now();
            let mut g = nuvec::lm::generate(&model, &prompt, options.clone())?;
            let t1 = Instant::now();
            let token = g.next().ok_or("no first token")??;
            let t2 = Instant::now();
            if run > 0 {
                println!(
                    r#"{{"engine":"nuvec","mode":"generate","tokens":{tokens},"start_ms":{:.3},"next_ms":{:.3},"first_token_ms":{:.3},"token":{token}}}"#,
                    ms(t0, t1),
                    ms(t1, t2),
                    ms(t0, t2)
                );
            }
        }
        return Ok(());
    }
    for run in 0..=runs {
        let mut cache = model.new_cache();
        let t0 = Instant::now();
        let _wired = nuvec::lm::WiredLimit::new();
        let start = nuvec::memory::stats();
        let head = Array::from_slice(&prompt[..tokens - 1], [1, tokens as i32 - 1]);
        let _ = model.forward(&head, &mut cache).check()?;
        let state: Vec<_> = cache.iter().flat_map(|c| c.state()).collect();
        async_eval(&state)?;
        let encoded = Instant::now();
        eval(&state)?;
        let t1 = Instant::now();
        let before = nuvec::memory::stats();
        if clear {
            nuvec::memory::clear_cache();
        }
        let after = nuvec::memory::stats();
        let t2 = Instant::now();
        let last = Array::from_slice(&prompt[tokens - 1..], [1, 1]);
        let y = step(&model, &last, &mut cache);
        async_eval(std::slice::from_ref(&y))?;
        let t3 = Instant::now();
        let token = y.item::<u32>()?;
        let t4 = Instant::now();
        let made = nuvec::memory::stats().system_allocations - after.system_allocations;
        if run == 0 {
            continue;
        }
        println!(
            "{{\"engine\":\"nuvec\",\"tokens\":{tokens},\"clear\":{clear},\"chunk_ms\":{:.3},\"encode_ms\":{:.3},\"clear_ms\":{:.3},\"submit_ms\":{:.3},\"wait_ms\":{:.3},\"first_token_ms\":{:.3},\"cache_before\":{},\"cache_after\":{},\"made\":{made},\"chunk_made\":{},\"chunk_new_bytes\":{},\"token\":{token}}}",
            ms(t0, t1),
            ms(t0, encoded),
            ms(t1, t2),
            ms(t2, t3),
            ms(t3, t4),
            ms(t0, t4),
            before.cache,
            after.cache,
            before.system_allocations - start.system_allocations,
            (before.active + before.cache) as i64 - (start.active + start.cache) as i64,
        );
    }
    Ok(())
}

/// nuvec-lm's greedy step: the last position's logits, then the token.
fn step(model: &nuvec::lm::Model, x: &Array, cache: &mut [nuvec::lm::KvCache]) -> Array {
    let logits = model.forward(x, cache);
    logits.i((.., -1..)).reshape([1, -1]).argmax(-1)
}

#[test]
fn one_prompt_chunk() {
    assert_eq!(prompt_ids(&b"0, 7,9\r\n"[..]).unwrap(), [0, 7, 9]);
    for row in ["", "1", "1,2\n3,4", "1,", "-1,1", "1,4294967296", "2,3.0"] {
        assert!(prompt_ids(row.as_bytes()).is_err());
    }
    assert!(prompt_ids("1,2".repeat(2049).as_bytes()).is_err());
    assert!(prompt_ids(format!("{}1,2", " ".repeat(32768)).as_bytes()).is_err());
}
