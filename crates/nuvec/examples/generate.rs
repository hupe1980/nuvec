//! Streams a model's answer.
//!
//! ```text
//! cargo run --release -p nuvec --example generate -- mlx-community/Qwen3-0.6B-4bit "Hello"
//! ```

use std::io::Write;

use nuvec::lm::{GenerateOptions, LocalModel, OutputEvent, chat::message};

fn main() -> nuvec::Result<()> {
    let mut args = std::env::args().skip(1);
    let (Some(model), Some(prompt)) = (args.next(), args.next()) else {
        eprintln!("usage: generate <model> <prompt>");
        std::process::exit(2);
    };
    let model = LocalModel::from_hub(&model)?;
    let options = GenerateOptions {
        max_tokens: 512,
        ..Default::default()
    };
    let mut answer = model.stream_chat(&[message("user", &prompt)], Default::default(), options)?;
    for event in answer.by_ref() {
        if let OutputEvent::Text(text) = event? {
            print!("{text}");
            let _ = std::io::stdout().flush();
        }
    }
    println!();
    eprintln!("{:.1} tokens/s", answer.generation().generation_tps());
    Ok(())
}
