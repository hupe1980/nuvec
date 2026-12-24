//! Compare every logit with a precision-matched CPU oracle on a real checkpoint.
//! The full readback is confined to this test. Generation reads one ID per step.
use nuvec::{Array, DType, Device, with_stream};
use nuvec_nn::Module;

/// The largest accepted logit differences from a row-exact prefill: with split f32 factors, in
/// TF32 and in the checkpoint's bf16.
const F32_ERROR: f32 = 0.001;
const TF32_ERROR: f32 = 0.02;
const BF16_ERROR: f32 = 0.5;

/// Full-precision activations, normalization and packed factors.
fn widen(model: &mut nuvec_lm::Model) -> nuvec::Result<()> {
    let weights = model
        .parameters()
        .into_iter()
        .map(|(name, t)| {
            let half = matches!(t.dtype(), DType::BF16 | DType::F16);
            (name, if half { t.astype(DType::F32) } else { t })
        })
        .collect::<std::collections::BTreeMap<_, _>>();
    model.load_weights(weights)
}

#[test]
#[ignore = "requires CUDA and a local Qwen3-0.6B-4bit snapshot"]
fn qwen_decode() -> nuvec::Result<()> {
    let source = std::env::var("NUVEC_QWEN_DIR").expect("set NUVEC_QWEN_DIR to a local snapshot");
    let cuda = Device::cuda(0)?;
    let (mut cpu, tokenizer) = with_stream(Device::cpu(), || nuvec_lm::load(&source))?;
    let mut gpu = with_stream(cuda, || nuvec_lm::load_model(&source))?;
    let long: Vec<u32> = (0..512).map(|i| 1_000 + i * 7).collect();
    let prefill = |length: usize| -> nuvec::Result<Vec<f32>> {
        with_stream(cuda, || {
            let input = Array::from_slice(&long[..length], [1, length]);
            let last = gpu.forward_uncached(&input).i((.., -1, ..));
            last.astype(DType::F32).to_vec()
        })
    };
    let lengths = [32, 128, 512];
    // The checkpoint's bf16, before both models widen to f32 for the strict comparison.
    let half = lengths.map(prefill);
    with_stream(Device::cpu(), || widen(&mut cpu))?;
    with_stream(cuda, || widen(&mut gpu))?;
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
    // a single uncached prefill over exactly the same token IDs. Row-exact products keep
    // both in full precision.
    with_stream(cuda, || {
        nuvec::with_row_exact(|| -> nuvec::Result<()> {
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
    })?;
    // Long prompts take the tensor cores.
    with_stream(cuda, || -> nuvec::Result<()> {
        for (length, half) in lengths.into_iter().zip(half) {
            let run = || -> nuvec::Result<Vec<f32>> {
                let input = Array::from_slice(&long[..length], [1, length]);
                gpu.forward_uncached(&input).i((.., -1, ..)).to_vec()
            };
            // Few rows at a time take the row kernels.
            let mut cache = gpu.new_cache();
            let mut exact: Vec<f32> = Vec::new();
            for part in long[..length].chunks(8) {
                let input = Array::from_slice(part, [1, part.len()]);
                exact = gpu.forward(&input, &mut cache).i((.., -1, ..)).to_vec()?;
            }
            let error = |x: &[f32]| {
                let errors = x.iter().zip(&exact).map(|(a, b)| (a - b).abs());
                errors.fold(0., f32::max)
            };
            let full = error(&run()?);
            nuvec::set_tf32(true);
            let rounded = run();
            nuvec::set_tf32(false);
            let (tf32, half) = (error(&rounded?), error(&half?));
            eprintln!("prompt {length}, logit error {full} in f32, {tf32} in TF32, {half} in bf16");
            assert!(full < F32_ERROR && tf32 < TF32_ERROR && half < BF16_ERROR);
        }
        Ok(())
    })
}

/// Prints milliseconds per prompt and per token and the share spent submitting the token, as
/// medians of five runs, and the greedy tokens.
#[test]
#[ignore = "requires CUDA and a local Qwen3-0.6B-4bit snapshot"]
fn qwen_speed() -> nuvec::Result<()> {
    let source = std::env::var("NUVEC_QWEN_DIR").expect("set NUVEC_QWEN_DIR to a local snapshot");
    with_stream(Device::cuda(0)?, || {
        let model = nuvec_lm::load_model(&source)?;
        for prompt in [5, 128, 512] {
            let ids: Vec<u32> = (0..prompt).map(|i| 1_000 + i * 7).collect();
            let (mut first, mut rest, mut host) = (Vec::new(), Vec::new(), Vec::new());
            let mut tokens = Vec::new();
            for run in 0..6 {
                let mut cache = model.new_cache();
                let mut input = ids.clone();
                let mut start = std::time::Instant::now();
                let mut submit = 0.0;
                let before = std::mem::take(&mut tokens);
                for step in 0..33 {
                    let step_start = std::time::Instant::now();
                    let x = Array::from_slice(&input, [1, input.len()]);
                    let y = model.forward(&x, &mut cache).i((.., -1, ..));
                    let token = y.argmax(-1);
                    nuvec::async_eval(&token)?;
                    if step > 0 {
                        submit += step_start.elapsed().as_secs_f64() * 1e3;
                    }
                    input = vec![token.item::<u32>()?];
                    tokens.push(input[0]);
                    if step == 0 && run > 0 {
                        first.push(start.elapsed().as_secs_f64() * 1e3);
                    }
                    if step == 0 {
                        start = std::time::Instant::now();
                    }
                }
                if run > 0 {
                    assert_eq!(tokens, before);
                    rest.push(start.elapsed().as_secs_f64() * 1e3 / 32.0);
                    host.push(submit / 32.0);
                }
            }
            for times in [&mut first, &mut rest, &mut host] {
                times.sort_by(f64::total_cmp);
            }
            eprintln!(
                "prompt {prompt}: {:.2} ms, then {:.3} ms/token ({:.3} submitting)",
                first[2], rest[2], host[2]
            );
            eprintln!("tokens {prompt}: {tokens:?}");
        }
        Ok(())
    })
}
