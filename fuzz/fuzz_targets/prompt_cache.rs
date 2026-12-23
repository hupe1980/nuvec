//! A saved prompt cache (`save_prompt_cache`'s KV file) loaded onto the small Qwen3 test
//! model: the container, its metadata and every cache tensor's shape and dtype.
#![no_main]

use std::path::PathBuf;
use std::sync::LazyLock;

use libfuzzer_sys::fuzz_target;
use nuvec_lm::Model;

const MODEL: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../crates/nuvec-lm/tests/fixtures/qwen3_f32");

static FILE: LazyLock<PathBuf> = LazyLock::new(|| {
    std::env::temp_dir().join(format!("nuvec-fuzz-prompt-cache-{}.safetensors", std::process::id()))
});

thread_local! {
    static QWEN3: Model = nuvec_lm::load_model(MODEL).expect("fixture model");
}

fuzz_target!(|data: &[u8]| {
    std::fs::write(&*FILE, data).expect("temporary file");
    QWEN3.with(|model| {
        let _ = nuvec_lm::load_prompt_cache(&*FILE, model);
    });
});
