use std::{fs, path::PathBuf};
pub(crate) struct Fixture(pub(crate) PathBuf);
impl Fixture {
    pub(crate) fn new(name: &str) -> Self {
        let path = std::env::temp_dir().join(format!("nuvec-{name}-{}", std::process::id()));
        fs::create_dir(&path).unwrap();
        for file in ["config.json", "model.safetensors"] {
            fs::copy(
                PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                    .join("tests/fixtures/qwen3_f32")
                    .join(file),
                path.join(file),
            )
            .unwrap();
        }
        fs::write(path.join("tokenizer.json"),r#"{"pre_tokenizer":{"type":"ByteLevel"},"model":{"type":"BPE","vocab":{"a":3,"b":27,"Ċ":77},"merges":[]}}"#).unwrap();
        Self(path)
    }
    pub(crate) fn path(&self) -> &str {
        self.0.to_str().unwrap()
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
