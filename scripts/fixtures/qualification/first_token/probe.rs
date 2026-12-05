//! Built only in the two isolated, instrumented qualification workspaces.
use nuvec_lm::{generate, load, GenerateOptions, WiredLimit};
use std::time::Instant;

fn main() -> nuvec::Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let ids: Vec<u32> = args[1].split(',').map(|s| s.parse().unwrap()).collect();
    assert!(nuvec::metal::is_available());
    let start = Instant::now();
    let (mut model, _tokenizer) = load(&args[0])?;
    let ready = start.elapsed().as_nanos();
    model.config.eos_token_ids.clear();
    let _wired = WiredLimit::new();
    println!("{ready}");
    for _ in 0..2 {
        let options = GenerateOptions { max_tokens: 1, ..Default::default() };
        nuvec_lm::stage_mark("start");
        let mut generation = generate(&model, &ids, options)?;
        let token = generation.next().expect("expected one token")?;
        nuvec_lm::stage_mark("finish");
        println!("{token} {}", nuvec_lm::stage_report());
    }
    Ok(())
}
