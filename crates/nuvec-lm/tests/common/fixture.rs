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
    // Qwen 4's fixtures hold two prompts; the long one passes its attention index's budget.
    let of = |name: &str, long: &str| expected.get(name).unwrap_or_else(|| &expected[long]);
    let logits = of("logits", "long_logits");
    let ids = |a: &nuvec::Array| a.astype(nuvec::DType::U32).to_vec::<u32>().unwrap();
    let prompt = ids(of("prompt", "long_prompt"));
    // One batch row, which Qwen 4's fixtures leave out.
    let shape = logits
        .reshape([1, prompt.len() as i32, -1])
        .shape()
        .to_vec();
    let greedy = ids(of("greedy", "long_tokens"));
    (dir, prompt, logits.to_vec::<f32>().unwrap(), shape, greedy)
}
