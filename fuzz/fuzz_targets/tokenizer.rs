//! A `tokenizer.json` (and the same bytes as a model `config.json`): loading, then
//! encoding and decoding through the loaded tokenizer.
#![no_main]

use libfuzzer_sys::fuzz_target;
use nuvec_io::json;
use nuvec_lm::{Config, Tokenizer};

fuzz_target!(|data: &[u8]| {
    let Ok(file) = json::parse(data) else { return };
    let _ = Config::from_json(&file);
    let Ok(tokenizer) = Tokenizer::from_json(&file) else { return };
    let ids = tokenizer.encode("Hello, wörld! <|im_start|> 123\n\t  ");
    let _ = tokenizer.decode(&ids);
    let vocab = u32::try_from(tokenizer.vocab_size()).unwrap_or(u32::MAX);
    let _ = tokenizer.decode(&[0, 1, vocab.saturating_sub(1), vocab, u32::MAX]);
});
