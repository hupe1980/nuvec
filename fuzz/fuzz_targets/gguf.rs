//! A GGUF file (llama.cpp checkpoints) and an IDX file (MNIST-style datasets): decoding
//! must return an error, never panic, over-allocate or hang.
#![no_main]

use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let _ = nuvec_io::decode_gguf(data);
    let _ = nuvec_io::parse_idx(data);
});
