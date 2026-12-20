//! Compare every logit with a precision-matched CPU oracle on a real checkpoint.
//! The full readback is confined to this test. Generation reads one ID per step.
use nuvec::{Array, DType, Device, with_stream};
use nuvec_nn::Module;

#[test]
#[ignore = "requires CUDA and a local Qwen3-0.6B-4bit snapshot"]
fn qwen_decode() -> nuvec::Result<()> {
    let source = std::env::var("NUVEC_QWEN_DIR").expect("set NUVEC_QWEN_DIR to a local snapshot");
    let cuda = Device::cuda(0)?;
    let (mut cpu, tokenizer) = with_stream(Device::cpu(), || nuvec_lm::load(&source))?;
    let gpu = with_stream(cuda, || nuvec_lm::load_model(&source))?;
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
    with_stream(cuda, || {
        let options = nuvec_lm::GenerateOptions::default();
        assert!(nuvec_lm::generate(&gpu, &[u32::MAX], options).is_err());
    });
    for text in ["a", "Hello", "The capital of France is"] {
        let mut ids = tokenizer.encode(text);
        let mut cc = cpu.new_cache();
        let mut gc = gpu.new_cache();
        for step in 0..16 {
            let run = |dev, model: &nuvec_lm::Model, cache: &mut Vec<_>| {
                with_stream(dev, || -> nuvec::Result<_> {
                    let x = Array::from_slice(&ids, [1, ids.len()]);
                    let y = model.forward(&x, cache).i((.., -1, ..));
                    let best = y.argmax(-1).item::<u32>()?;
                    Ok((best, y.to_vec::<f32>()?))
                })
            };
            let (a, x) = run(Device::cpu(), &cpu, &mut cc)?;
            let (b, y) = run(cuda, &gpu, &mut gc)?;
            assert_eq!(x.len(), y.len());
            assert!(x.iter().chain(&y).all(|v| v.is_finite()));
            let delta = x
                .iter()
                .zip(&y)
                .map(|(x, y)| (x - y).abs())
                .fold(0., f32::max);
            let margin = x[a as usize]
                - x.iter()
                    .enumerate()
                    .filter(|(i, _)| *i != a as usize)
                    .map(|(_, x)| *x)
                    .fold(f32::NEG_INFINITY, f32::max);
            eprintln!("{text:?} step {step}, max error {delta}, top-two margin {margin}");
            assert!(delta < 0.001, "logit error {delta}");
            assert_eq!(a, b);
            if cpu.config.eos_token_ids.contains(&a) {
                break;
            }
            ids = vec![a];
        }
    }
    // Incremental writes across both growth boundaries must agree with
    // a single uncached prefill over exactly the same token IDs.
    with_stream(cuda, || -> nuvec::Result<()> {
        let tokens: Vec<u32> = (0..65).collect();
        let mut cache = gpu.new_cache();
        let mut start = 0;
        for end in [32, 33, 64, 65] {
            let input = Array::from_slice(&tokens[start..end], [1, end - start]);
            let cached = gpu
                .forward(&input, &mut cache)
                .i((.., -1, ..))
                .to_vec::<f32>()?;
            let full = Array::from_slice(&tokens[..end], [1, end]);
            let reference = gpu
                .forward_uncached(&full)
                .i((.., -1, ..))
                .to_vec::<f32>()?;
            assert_eq!(cached.len(), reference.len());
            assert!(
                cached
                    .iter()
                    .zip(reference)
                    .all(|(a, b)| (a - b).abs() < 0.001),
                "cache length {end}"
            );
            start = end;
        }
        Ok(())
    })
}
