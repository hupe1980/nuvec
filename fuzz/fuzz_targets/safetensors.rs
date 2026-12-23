//! A safetensors file (checkpoints, prompt caches, adapters): the streaming header check
//! and the full decode must return an error, never panic, over-allocate or hang.
#![no_main]

use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    if let Ok(prefix) = nuvec_io::safetensors_prefix(data) {
        let _ = nuvec_io::safetensors_header(data, prefix.file_len);
    }
    let _ = nuvec_io::decode_safetensors(data);
    let _ = nuvec_io::json::parse(data);
});
