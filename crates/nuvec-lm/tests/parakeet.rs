//! Parakeet-TDT against parakeet-mlx 0.8.2 on a tiny random checkpoint
//! (`scripts/fixtures/parakeet_fixtures.py`), and the loader's and the decoder's limits.

use std::path::{Path, PathBuf};

use nuvec::{Array, DType, Device, with_stream};
use nuvec_lm::speech::parakeet::Parakeet;

fn fixture() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/speech/parakeet")
}

fn expected() -> std::collections::BTreeMap<String, Array> {
    nuvec_io::load_safetensors(fixture().join("expected.safetensors"))
        .unwrap()
        .tensors
}

fn devices() -> Vec<Device> {
    let mut devices = vec![Device::cpu()];
    if nuvec::metal::is_available() {
        devices.push(Device::gpu(0));
    }
    // An error without Linux, the `cuda` feature or a driver.
    if let Ok(cuda) = Device::cuda(0) {
        devices.push(cuda);
    }
    devices
}

/// A copy of the fixture with `config.json` rewritten and tensors replaced or removed.
fn variant(
    name: &str,
    config: impl Fn(String) -> String,
    tensors: impl Fn(&mut std::collections::BTreeMap<String, Array>),
) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("nuvec-parakeet-{}-{name}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let text = std::fs::read_to_string(fixture().join("config.json")).unwrap();
    std::fs::write(dir.join("config.json"), config(text)).unwrap();
    let mut all = nuvec_io::load_safetensors(fixture().join("model.safetensors"))
        .unwrap()
        .tensors;
    tensors(&mut all);
    let list: Vec<(&str, &Array)> = all.iter().map(|(k, v)| (k.as_str(), v)).collect();
    nuvec_io::save_safetensors(dir.join("model.safetensors"), &list, &[]).unwrap();
    dir
}

fn failure(dir: &Path) -> String {
    let message = match Parakeet::open(dir, DType::F32) {
        Ok(_) => panic!("{} loaded", dir.display()),
        Err(e) => e.to_string(),
    };
    std::fs::remove_dir_all(dir).unwrap();
    message
}

#[test]
fn the_encoder_matches_parakeet_mlx() {
    let want = expected();
    for device in devices() {
        with_stream(device, || {
            let model = Parakeet::open(fixture(), DType::F32).unwrap();
            let encoded = model.encode(&want["features"]);
            assert_eq!(encoded.shape(), want["encoded"].shape());
            let (got, want) = (
                encoded.to_vec::<f32>().unwrap(),
                want["encoded"].to_vec::<f32>().unwrap(),
            );
            let worst = got
                .iter()
                .zip(&want)
                .map(|(g, w)| (g - w).abs())
                .fold(0.0, f32::max);
            assert!(worst <= 2e-4, "{device}: largest error {worst}");
        });
    }
}

#[test]
fn half_precision_encoders_stay_close() {
    let want = expected();
    let reference = want["encoded"].to_vec::<f32>().unwrap();
    for dtype in [DType::F16, DType::BF16] {
        let model = Parakeet::open(fixture(), dtype).unwrap();
        let got = model.encode(&want["features"]).astype(DType::F32);
        let got = got.to_vec::<f32>().unwrap();
        let worst = got
            .iter()
            .zip(&reference)
            .map(|(g, w)| (g - w).abs())
            .fold(0.0, f32::max);
        assert!(worst <= 0.15, "{dtype:?}: largest error {worst}");
    }
}

#[test]
fn greedy_decoding_matches_parakeet_mlx() {
    let want = expected();
    let model = Parakeet::open(fixture(), DType::F32).unwrap();
    let transcript = model.decode(&want["encoded"]).unwrap();
    let ids: Vec<i32> = transcript.tokens.iter().map(|t| t.id as i32).collect();
    assert_eq!(ids, want["tokens"].to_vec::<i32>().unwrap());
    let frame = model.frame_seconds();
    assert!((frame - 0.08).abs() < 1e-6);
    let frames: Vec<i32> = transcript
        .tokens
        .iter()
        .map(|t| (t.start / frame).round() as i32)
        .collect();
    assert_eq!(frames, want["frames"].to_vec::<i32>().unwrap());
    let durations: Vec<i32> = transcript
        .tokens
        .iter()
        .map(|t| ((t.end - t.start) / frame).round() as i32)
        .collect();
    assert_eq!(durations, want["durations"].to_vec::<i32>().unwrap());
    // Words are the tokens between leading spaces; the text is the words.
    let pieces: String = transcript.tokens.iter().map(|t| t.text.as_str()).collect();
    assert_eq!(
        transcript.text.replace(' ', ""),
        pieces.replace(' ', ""),
        "the text holds every token"
    );
    assert!(
        transcript
            .words
            .windows(2)
            .all(|w| w[0].start <= w[1].start)
    );
}

#[test]
fn scores_that_are_not_numbers_are_an_error() {
    let dir = variant(
        "nan",
        |c| c,
        |tensors| {
            tensors.insert(
                "joint.joint_net.2.bias".into(),
                Array::from_slice(&[f32::NAN; 36], [36]),
            );
        },
    );
    let model = Parakeet::open(&dir, DType::F32).unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
    let message = model
        .decode(&expected()["encoded"])
        .unwrap_err()
        .to_string();
    assert!(message.contains("not numbers"), "{message}");
}

#[test]
fn a_model_that_never_advances_still_ends() {
    // Every step emits token 1 with duration 0: three symbols per frame, then the next frame.
    let dir = variant(
        "stuck",
        |c| c,
        |tensors| {
            let mut bias = vec![0f32; 36];
            (bias[1], bias[31]) = (1e4, 1e4);
            tensors.insert(
                "joint.joint_net.2.bias".into(),
                Array::from_slice(&bias, [36]),
            );
        },
    );
    let model = Parakeet::open(&dir, DType::F32).unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
    let encoded = &expected()["encoded"];
    let frames = encoded.shape()[1] as usize;
    let transcript = model.decode(encoded).unwrap();
    assert_eq!(transcript.tokens.len(), 3 * frames);
    assert!(
        transcript
            .tokens
            .iter()
            .all(|t| t.id == 1 && t.start == t.end)
    );
}

#[test]
fn checkpoints_that_do_not_fit_are_errors() {
    let unchanged = |_: &mut std::collections::BTreeMap<String, Array>| {};
    let same = |c: String| c;
    let missing = failure(&variant("missing", same, |t| {
        t.remove("encoder.layers.1.self_attn.linear_pos.weight");
    }));
    assert!(
        missing.contains("encoder.layers.1.self_attn.linear_pos.weight"),
        "{missing}"
    );
    let shaped = failure(&variant("shaped", same, |t| {
        t.insert(
            "joint.joint_net.2.weight".into(),
            nuvec::ops::zeros([35, 20], DType::F32),
        );
    }));
    assert!(
        shaped.contains("joint.joint_net.2.weight") && shaped.contains("[36, 20]"),
        "{shaped}"
    );
    let typed = failure(&variant("typed", same, |t| {
        t.insert(
            "encoder.pre_encode.out.bias".into(),
            nuvec::ops::zeros([32], DType::F16),
        );
    }));
    assert!(typed.contains("encoder.pre_encode.out.bias"), "{typed}");
    for (name, from, to, key) in [
        ("heads", "\"n_heads\": 4", "\"n_heads\": 5", "encoder"),
        (
            "layers",
            "\"n_layers\": 2",
            "\"n_layers\": 3",
            "encoder.layers.2",
        ),
        (
            "huge",
            "\"d_model\": 32",
            "\"d_model\": 2000000000",
            "encoder.d_model",
        ),
        (
            "negative",
            "\"pred_rnn_layers\": 2",
            "\"pred_rnn_layers\": 0",
            "pred_rnn_layers",
        ),
        (
            "classes",
            "\"num_classes\": 30",
            "\"num_classes\": 31",
            "joint.vocabulary",
        ),
        (
            "durations",
            "\"durations\": [\n   0,",
            "\"durations\": [\n   -1,",
            "decoding.durations",
        ),
        (
            "kind",
            "\"model_type\": \"tdt\"",
            "\"model_type\": \"rnnt\"",
            "TDT",
        ),
        (
            "rate",
            "\"sample_rate\": 16000",
            "\"sample_rate\": 8000",
            "8000",
        ),
        (
            "window",
            "\"window_size\": 0.025",
            "\"window_size\": 0.5",
            "preprocessor",
        ),
        (
            "hop",
            "\"window_stride\": 0.01",
            "\"window_stride\": 0.001",
            "window_stride",
        ),
    ] {
        let dir = variant(
            name,
            |c| {
                assert!(
                    c.contains(from),
                    "{name}: the fixture's config has no {from}"
                );
                c.replacen(from, to, 1)
            },
            unchanged,
        );
        let message = failure(&dir);
        assert!(message.contains(key), "{name}: {message}");
    }
    let dir = variant("syntax", |_| "{".into(), unchanged);
    assert!(failure(&dir).contains("config.json"));
}

#[test]
fn clips_must_be_one_row_of_samples() {
    let model = Parakeet::open(fixture(), DType::F32).unwrap();
    let batch = nuvec::ops::zeros([2, 1_600], DType::F32);
    assert!(model.transcribe(&batch).is_err());
    let none = nuvec::ops::zeros([100], DType::F32);
    assert_eq!(model.transcribe(&none).unwrap().tokens.len(), 0);
    let short = nuvec::random::normal([4_000], DType::F32, 0.0, 0.1, None);
    let transcript = model.transcribe(&short).unwrap();
    assert!(transcript.tokens.len() <= 3 * 4);
}

/// Noise whose loudness moves, so that windows differ.
fn recording(seconds: usize) -> Array {
    let mut state = 7u64;
    let samples: Vec<f32> = (0..16_000 * seconds)
        .map(|i| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let noise = ((state >> 40) as f32 / (1u64 << 24) as f32) - 0.5;
            noise * (0.2 + 0.1 * (i as f32 / 16_000.0).sin())
        })
        .collect();
    Array::from_slice(&samples, [samples.len() as i32])
}

#[test]
fn transcribing_samples_is_the_front_end_the_encoder_and_the_decoder() {
    use nuvec_lm::speech::LogMel;
    let clip = recording(6);
    for device in devices() {
        with_stream(device, || {
            let model = Parakeet::open(fixture(), DType::F32).unwrap();
            // The fixture's front end, with the value Parakeet adds before the logarithm.
            let features = LogMel::nemo(512, 400, 160, 16).guard(1e-5).features(&clip);
            let staged = model
                .decode(&model.encode(&features).astype(DType::F32))
                .unwrap();
            let whole = model.transcribe(&clip).unwrap();
            assert!(!whole.tokens.is_empty());
            assert_eq!(whole.tokens, staged.tokens);
            assert_eq!(whole.text, staged.text);
        });
    }
    let model = Parakeet::open(fixture(), DType::F32).unwrap();
    // Other shapes are errors, not panics.
    assert!(
        model
            .decode(&nuvec::ops::zeros([4, 32], DType::F32))
            .is_err()
    );
    assert!(
        model
            .encode(&nuvec::ops::zeros([40, 17], DType::F32))
            .eval()
            .is_err()
    );
}

#[test]
fn a_recording_over_two_minutes_is_read_in_overlapping_windows() {
    let model = Parakeet::open(fixture(), DType::F32).unwrap();
    let clip = recording(250);
    let whole = model.transcribe(&clip).unwrap();
    assert!(!whole.tokens.is_empty());
    assert!(whole.tokens.windows(2).all(|p| p[0].start <= p[1].start));
    assert!(
        whole
            .tokens
            .iter()
            .all(|t| t.start <= t.end && t.end <= 251.0)
    );
    // Before the first overlap the tokens are the first window's, after the last overlap
    // the last window's, moved to its place.
    let first = model.transcribe(&clip.i(..120 * 16_000)).unwrap();
    let early = |t: &&nuvec_lm::speech::Token| t.start < 105.0;
    assert_eq!(
        whole.tokens.iter().filter(early).collect::<Vec<_>>(),
        first.tokens.iter().filter(early).collect::<Vec<_>>()
    );
    let last = model.transcribe(&clip.i(210 * 16_000..)).unwrap();
    let late: Vec<(u32, f32)> = whole
        .tokens
        .iter()
        .filter(|t| t.start >= 226.0)
        .map(|t| (t.id, t.start))
        .collect();
    let moved: Vec<(u32, f32)> = last
        .tokens
        .iter()
        .filter(|t| t.start + 210.0 >= 226.0)
        .map(|t| (t.id, t.start + 210.0))
        .collect();
    assert!(!late.is_empty());
    assert_eq!(late.len(), moved.len());
    for (a, b) in late.iter().zip(&moved) {
        assert!(a.0 == b.0 && (a.1 - b.1).abs() < 1e-3, "{a:?} {b:?}");
    }
}
