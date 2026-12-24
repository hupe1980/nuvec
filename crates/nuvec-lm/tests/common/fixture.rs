//! The tiny models of `tests/fixtures` with mlx-lm's logits and greedy tokens.

use std::path::PathBuf;

/// The directory, prompt, logits with their shape, and greedy continuation of `name`.
pub(crate) fn fixture(name: &str) -> (PathBuf, Vec<u32>, Vec<f32>, Vec<i32>, Vec<u32>) {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name);
    let expected = nuvec_io::load_safetensors(dir.join("expected.safetensors"))
        .unwrap()
        .tensors;
    let logits = &expected["logits"];
    (
        dir,
        expected["prompt"].to_vec::<u32>().unwrap(),
        logits.to_vec::<f32>().unwrap(),
        logits.shape().to_vec(),
        expected["greedy"].to_vec::<u32>().unwrap(),
    )
}
