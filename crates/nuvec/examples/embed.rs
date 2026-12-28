//! Rank passages by how well they answer a question.
//!
//!     cargo run --release -p nuvec --example embed -- Qwen/Qwen3-Embedding-0.6B QUESTION PASSAGE...

use nuvec::lm::{EmbedOptions, LocalModel};

fn main() -> nuvec::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [source, question, passages @ ..] = &args[..] else {
        eprintln!("usage: embed MODEL QUESTION PASSAGE...");
        std::process::exit(2);
    };
    let model = LocalModel::open(source)?;
    let query = EmbedOptions {
        prompt: Some("query".into()),
        ..Default::default()
    };
    let question = model.embed(&[question], &query)?.vectors;
    let vectors = model.embed(passages, &EmbedOptions::default())?.vectors;
    let scores = vectors.matmul(&question.reshape([-1])).to_vec::<f32>()?;
    let mut ranked: Vec<_> = scores.iter().zip(passages).collect();
    ranked.sort_by(|a, b| b.0.total_cmp(a.0));
    for (score, passage) in ranked {
        println!("{score:.3}  {passage}");
    }
    Ok(())
}
