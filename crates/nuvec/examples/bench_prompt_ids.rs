//! Untimed tokenizer probe for the text-mode benchmark, including tagged peers.

use std::{env, error::Error};

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = env::args().skip(1);
    let path = args.next().ok_or("missing tokenizer.json path")?;
    let text = args.next().ok_or("missing prompt text")?;
    let tokenizer = nuvec::lm::Tokenizer::from_file(path)?;
    for arg in args {
        let repeats: usize = arg.parse()?;
        println!("{:?}", tokenizer.encode(&text.repeat(repeats)));
    }
    Ok(())
}
