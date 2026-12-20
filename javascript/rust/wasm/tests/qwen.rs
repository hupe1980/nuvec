#![cfg(feature = "language")]
use nuvec::{Array, DType, Device, with_stream};
use nuvec_nn::Module;
#[test]
#[ignore = "set NUVEC_QWEN_DIR to the pinned Qwen3 snapshot"]
fn native_reference() -> nuvec::Result<()> {
    let source = std::env::var("NUVEC_QWEN_DIR").unwrap();
    check_model(&source, "standard")
}

#[test]
#[ignore = "set NUVEC_QWEN_BASE_DIR to the pinned Base snapshot"]
fn native_base_reference() -> nuvec::Result<()> {
    check_model(&std::env::var("NUVEC_QWEN_BASE_DIR").unwrap(), "base")
}

fn check_model(source: &str, profile: &str) -> nuvec::Result<()> {
    let (mut cpu, tokenizer) = with_stream(Device::cpu(), || nuvec_lm::load(source))?;
    // The CPU oracle must use the same accumulator and activation precision.
    with_stream(Device::cpu(), || {
        let weights = cpu
            .parameters()
            .into_iter()
            .map(|(name, t)| {
                let value = if matches!(t.dtype(), DType::BF16 | DType::F16) {
                    t.astype(DType::F32)
                } else {
                    t
                };
                (name, value)
            })
            .collect::<std::collections::BTreeMap<_, _>>();
        cpu.load_weights(weights)
    })?;
    let references = nuvec::io::json::parse(include_bytes!("../../../tests/qwen.json"))?;
    for (key, values) in references.get(profile).unwrap().as_object().unwrap() {
        let expected: Vec<u32> = values
            .as_array()
            .unwrap()
            .iter()
            .map(|id| u32::try_from(id.as_i64().unwrap()).unwrap())
            .collect();
        let mut ids = if let Ok(n) = key.parse::<usize>() {
            let digits: String = "314159265358979".chars().cycle().take(n - 5).collect();
            let ids = tokenizer.encode(&(digits + " The capital of France is"));
            assert_eq!(ids.len(), n);
            ids
        } else {
            tokenizer.encode(key)
        };
        let mut cache = cpu.new_cache();
        let mut tokens = Vec::new();
        for _ in 0..expected.len() {
            let id = with_stream(Device::cpu(), || {
                let x = Array::from_slice(&ids, [1, ids.len()]);
                cpu.forward(&x, &mut cache)
                    .i((.., -1, ..))
                    .argmax(-1)
                    .item::<u32>()
            })?;
            tokens.push(id);
            ids = vec![id];
        }
        assert_eq!(tokens, expected, "{profile}: {key}");
    }
    Ok(())
}
