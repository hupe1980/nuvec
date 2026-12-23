//! An adapter directory (`adapter_config.json`, then a NUL byte, then
//! `adapters.safetensors`) loaded onto a fresh copy of the small Qwen3 test model.
#![no_main]

use std::path::PathBuf;
use std::sync::LazyLock;

use libfuzzer_sys::fuzz_target;
use nuvec_lm::Model;

const MODEL: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../crates/nuvec-lm/tests/fixtures/qwen3_f32");

static DIR: LazyLock<PathBuf> = LazyLock::new(|| {
    let dir = std::env::temp_dir().join(format!("nuvec-fuzz-adapters-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temporary directory");
    dir
});

thread_local! {
    static QWEN3: Model = nuvec_lm::load_model(MODEL).expect("fixture model");
}

fuzz_target!(|data: &[u8]| {
    let (config, weights) = match data.iter().position(|&b| b == 0) {
        Some(i) => (&data[..i], &data[i + 1..]),
        None => (data, &[][..]),
    };
    std::fs::write(DIR.join("adapter_config.json"), config).expect("temporary file");
    std::fs::write(DIR.join("adapters.safetensors"), weights).expect("temporary file");
    let mut model = QWEN3.with(Model::clone);
    let _ = nuvec_lm::lora::load_adapters(&*DIR, &mut model);
});
