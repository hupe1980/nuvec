//! Order passages by how likely each answers a question, with a reranking checkpoint whose
//! chat template has the roles `query` and `document`.
//!
//!     cargo run --release -p nuvec --example rerank -- MODEL QUESTION PASSAGE...

use nuvec::lm::{LocalModel, RenderOptions, chat::message};

fn main() -> nuvec::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [source, question, passages @ ..] = &args[..] else {
        eprintln!("usage: rerank MODEL QUESTION PASSAGE...");
        std::process::exit(2);
    };
    let model = LocalModel::open(source)?;
    let mut prompts = Vec::new();
    for passage in passages {
        let messages = [message("query", question), message("document", passage)];
        prompts.push(model.chat_ids(&messages, RenderOptions::new())?);
    }
    let logits = model.score(&prompts, &["yes", "no"])?;
    let shares = nuvec::ops::softmax(&logits, -1).to_vec::<f32>()?;
    let mut ranked: Vec<_> = shares.iter().step_by(2).zip(passages).collect();
    ranked.sort_by(|a, b| b.0.total_cmp(a.0));
    for (share, passage) in ranked {
        println!("{share:.3}  {passage}");
    }
    Ok(())
}
