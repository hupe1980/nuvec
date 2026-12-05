//! Isolated first-prefix qualification worker.
use nuvec_lm::{generate, load, GenerateOptions, WiredLimit};
fn main() -> nuvec::Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let ids: Vec<u32> = args[1].split(',').map(|s| s.parse().unwrap()).collect();
    assert!(nuvec::metal::is_available());
    let (mut model, _) = load(&args[0])?;
    model.config.eos_token_ids.clear();
    let _wired = WiredLimit::new();
    for _ in 0..2 {
        let options = GenerateOptions { max_tokens: 1, ..Default::default() };
        let mut generation = generate(&model, &ids, options)?;
        let token = generation.next().expect("expected one token")?;
        println!("{token} {}", nuvec::metal::prefix_cost::report());
    }
    Ok(())
}
