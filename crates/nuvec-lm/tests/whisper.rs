//! Whisper against mlx-whisper 0.4.3's model on a tiny random checkpoint
//! (`scripts/fixtures/whisper_fixtures.py`), and the loader's limits.

use std::f64::consts::PI;
use std::path::{Path, PathBuf};

use nuvec::{Array, DType, Device, with_stream};
use nuvec_lm::speech::whisper::Whisper;

fn fixture() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/speech/whisper")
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

/// Two tones that move, as the fixture script's `clip`.
fn clip(seconds: f64) -> Array {
    let n = (16_000.0 * seconds) as usize;
    let samples: Vec<f32> = (0..n)
        .map(|i| {
            let t = i as f64 / 16_000.0;
            let low = (2.0 * PI * (200.0 + 50.0 * t) * t).sin();
            let high = (2.0 * PI * 1300.0 * t + 3.0 * (2.0 * PI * 3.0 * t).sin()).sin();
            (0.4 * low + 0.2 * high) as f32
        })
        .collect();
    Array::from_slice(&samples, [n as i32])
}

fn window(model: &Whisper, samples: &Array) -> Array {
    let padded = nuvec::ops::pad(samples, &[(0, 480_000)], nuvec::ops::PadMode::Constant, 0.0);
    model.front_end().features(&padded).i(..3000)
}

fn close(got: &Array, want: &Array, tolerance: f32) {
    assert_eq!(got.shape(), want.shape());
    let (got, want) = (got.to_vec::<f32>().unwrap(), want.to_vec::<f32>().unwrap());
    let scale = want.iter().fold(0f32, |m, v| m.max(v.abs()));
    for (i, (g, w)) in got.iter().zip(&want).enumerate() {
        assert!((g - w).abs() <= tolerance * scale, "{i}: {g} {w}");
    }
}

/// A copy of the fixture with `config.json` rewritten and tensors replaced or removed.
fn variant(
    name: &str,
    config: impl Fn(String) -> String,
    tensors: impl Fn(&mut std::collections::BTreeMap<String, Array>),
) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("nuvec-whisper-{}-{name}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let text = std::fs::read_to_string(fixture().join("config.json")).unwrap();
    std::fs::write(dir.join("config.json"), config(text)).unwrap();
    let mut all = nuvec_io::load_safetensors(fixture().join("weights.safetensors"))
        .unwrap()
        .tensors;
    tensors(&mut all);
    let list: Vec<(&str, &Array)> = all.iter().map(|(k, v)| (k.as_str(), v)).collect();
    nuvec_io::save_safetensors(dir.join("weights.safetensors"), &list, &[]).unwrap();
    dir
}

fn failure(dir: &Path) -> String {
    let message = match Whisper::open(dir, DType::F32) {
        Ok(_) => panic!("{} loaded", dir.display()),
        Err(e) => e.to_string(),
    };
    std::fs::remove_dir_all(dir).unwrap();
    message
}

#[test]
fn the_encoder_and_the_logits_match_mlx_whisper() {
    let expected = expected();
    let fed: Vec<u32> = expected["fed"]
        .to_vec::<i32>()
        .unwrap()
        .into_iter()
        .map(|t| t as u32)
        .collect();
    for device in devices() {
        with_stream(device, || {
            let model = Whisper::open(fixture(), DType::F32).unwrap();
            let encoded = model.encode(&window(&model, &clip(8.0)));
            close(&encoded, &expected["encoded"], 2e-3);
            let logits = model.logits(&encoded, &fed).unwrap();
            assert_eq!(logits.shape(), [fed.len() as i32, 51866]);
            let part = nuvec::ops::concatenate(
                &[logits.i((.., ..300)), logits.i((.., 51866 - 1700..))],
                1,
            );
            close(&part, &expected["logits"], 2e-3);
            // One token at a time gives the logits of all at once.
            let one = model.logits(&encoded, &fed[..1]).unwrap();
            close(&one, &logits.i(..1), 1e-4);
            assert_eq!(model.logits(&encoded, &[]).unwrap().shape(), [0, 51866]);
            assert!(model.logits(&encoded, &[51866]).is_err());
        });
    }
}

#[test]
fn half_precision_stays_close() {
    let expected = expected();
    for dtype in [DType::F16, DType::BF16] {
        let model = Whisper::open(fixture(), dtype).unwrap();
        let encoded = model.encode(&window(&model, &clip(8.0)));
        close(&encoded.astype(DType::F32), &expected["encoded"], 0.1);
    }
}

#[test]
fn greedy_decoding_follows_openais_rules() {
    let expected = expected();
    for device in devices() {
        with_stream(device, || {
            let model = Whisper::open(fixture(), DType::F32).unwrap();
            for (name, seconds) in [("short", 16.0), ("long", 45.0)] {
                let transcript = model.transcribe(&clip(seconds)).unwrap();
                let tokens: Vec<i32> = transcript.tokens.iter().map(|t| t.id as i32).collect();
                let want = expected[&format!("{name}.tokens")].to_vec::<i32>().unwrap();
                assert_eq!(tokens, want, "{name}");
                let segments = expected[&format!("{name}.segments")]
                    .to_vec::<f32>()
                    .unwrap();
                assert_eq!(transcript.segments.len(), segments.len() / 3, "{name}");
                for (got, want) in transcript.segments.iter().zip(segments.chunks(3)) {
                    assert!(
                        (got.start - want[0]).abs() < 1e-3,
                        "{name}: {got:?} {want:?}"
                    );
                    assert!((got.end - want[1]).abs() < 1e-3, "{name}: {got:?} {want:?}");
                }
                let language = expected[&format!("{name}.language")]
                    .to_vec::<i32>()
                    .unwrap()[0];
                let codes = [(50267, "pt"), (50295, "mi")];
                let code = codes.iter().find(|(id, _)| *id == language).map(|c| c.1);
                assert_eq!(
                    transcript.language.as_deref(),
                    code,
                    "{name}: token {language}"
                );
                assert!(
                    transcript
                        .segments
                        .windows(2)
                        .all(|p| p[0].start <= p[1].start)
                );
                // mlx-whisper's alignment, word by word: the first token's start and the
                // last token's end.
                let times = expected[&format!("{name}.times")].to_vec::<f32>().unwrap();
                let mut at = 0;
                for word in times.chunks(3) {
                    let last = at + word[0] as usize - 1;
                    let (start, end) = (transcript.tokens[at].start, transcript.tokens[last].end);
                    assert!(
                        (start - word[1]).abs() < 1e-3,
                        "{name} token {at}: {start} {word:?}"
                    );
                    assert!(
                        (end - word[2]).abs() < 1e-3,
                        "{name} token {last}: {end} {word:?}"
                    );
                    at = last + 1;
                }
                assert_eq!(at, transcript.tokens.len(), "{name}");
                // mlx-whisper's words after its rules for pauses and segment marks.
                let words = expected[&format!("{name}.words")].to_vec::<f32>().unwrap();
                assert_eq!(transcript.words.len(), words.len() / 2, "{name}");
                for (got, want) in transcript.words.iter().zip(words.chunks(2)) {
                    assert!(
                        (got.start - want[0]).abs() < 6e-3 && (got.end - want[1]).abs() < 6e-3,
                        "{name}: {got:?} {want:?}"
                    );
                }
                assert!(
                    transcript
                        .words
                        .iter()
                        .all(|w| w.start <= w.end && !w.text.is_empty())
                );
                assert!(transcript.tokens.iter().all(|t| t.start <= t.end));
            }
        });
    }
}

#[test]
fn the_language_can_be_set() {
    let model = Whisper::open(fixture(), DType::F32).unwrap();
    let Err(error) = Whisper::open(fixture(), DType::F32).unwrap().language("xx") else {
        panic!("xx is no language");
    };
    assert!(error.to_string().contains("no language \"xx\""), "{error}");
    let german = model.language("de").unwrap();
    assert_eq!(
        german.transcribe(&clip(3.0)).unwrap().language.as_deref(),
        Some("de")
    );
}

#[test]
fn clips_must_be_one_row_of_samples() {
    let model = Whisper::open(fixture(), DType::F32).unwrap();
    let two = nuvec::ops::zeros([2, 16_000], DType::F32);
    assert!(
        model
            .transcribe(&two)
            .unwrap_err()
            .to_string()
            .contains("one clip")
    );
    let none = model
        .transcribe(&nuvec::ops::zeros([100], DType::F32))
        .unwrap();
    assert!(none.text.is_empty() && none.segments.is_empty());
    let short = nuvec::ops::zeros([100, 80], DType::F32);
    assert!(model.encode(&short).eval().is_err());
}

#[test]
fn checkpoints_that_do_not_fit_are_errors() {
    let unchanged = |_: &mut std::collections::BTreeMap<String, Array>| {};
    let same = |c: String| c;
    let missing = failure(&variant("missing", same, |t| {
        t.remove("decoder.blocks.1.cross_attn.key.weight");
    }));
    assert!(
        missing.contains("decoder.blocks.1.cross_attn.key.weight"),
        "{missing}"
    );
    let shaped = failure(&variant("shaped", same, |t| {
        t.insert(
            "encoder.conv1.weight".into(),
            nuvec::ops::zeros([8, 3, 81], DType::F16),
        );
    }));
    assert!(
        shaped.contains("encoder.conv1.weight") && shaped.contains("[8, 3, 80]"),
        "{shaped}"
    );
    let typed = failure(&variant("typed", same, |t| {
        t.insert("decoder.ln.bias".into(), nuvec::ops::zeros([8], DType::I32));
    }));
    assert!(typed.contains("decoder.ln.bias"), "{typed}");
    for (name, from, to, key) in [
        (
            "heads",
            "\"n_audio_head\": 2",
            "\"n_audio_head\": 3",
            "n_audio_state",
        ),
        (
            "layers",
            "\"n_text_layer\": 2",
            "\"n_text_layer\": 3",
            "decoder.blocks.2",
        ),
        (
            "huge",
            "\"n_audio_state\": 8",
            "\"n_audio_state\": 2000000000",
            "n_audio_state",
        ),
        (
            "vocabulary",
            "\"n_vocab\": 51866",
            "\"n_vocab\": 51864",
            "n_vocab",
        ),
        (
            "positions",
            "\"n_audio_ctx\": 1500",
            "\"n_audio_ctx\": 0",
            "n_audio_ctx",
        ),
        (
            "text",
            "\"n_text_ctx\": 448",
            "\"n_text_ctx\": -1",
            "n_text_ctx",
        ),
        (
            "widths",
            "\"n_text_state\": 8",
            "\"n_text_state\": 16",
            "n_text_state",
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
    // The heads that time the words are heads of the decoder.
    for (name, pairs, shape) in [("far", [0, 2], [1, 2]), ("flat", [0, 1], [2, 1])] {
        let message = failure(&variant(name, same, |t| {
            t.insert("alignment_heads".into(), Array::from_slice(&pairs, shape));
        }));
        assert!(message.contains("alignment_heads"), "{name}: {message}");
    }
    // English-only checkpoints and other weight formats are named as such.
    let english = failure(&variant(
        "english",
        |c| c.replace("\"n_vocab\": 51866", "\"n_vocab\": 51864"),
        unchanged,
    ));
    assert!(english.contains("English-only"), "{english}");
    let dir = variant("npz", same, unchanged);
    std::fs::remove_file(dir.join("weights.safetensors")).unwrap();
    let npz = failure(&dir);
    assert!(npz.contains("weights.safetensors"), "{npz}");
    let dir = variant("syntax", |_| "{".into(), unchanged);
    assert!(failure(&dir).contains("config.json"));
}

#[test]
fn a_window_that_never_ends_is_cut_at_half_the_text_positions() {
    // 16 text positions: a window may decode 8 tokens, fewer than this model writes.
    let dir = variant(
        "short-text",
        |c| c.replace("\"n_text_ctx\": 448", "\"n_text_ctx\": 16"),
        |t| {
            let positions = t["decoder.positional_embedding"].i(..16);
            t.insert("decoder.positional_embedding".into(), positions);
        },
    );
    let model = Whisper::open(&dir, DType::F32).unwrap();
    let cut = model.transcribe(&clip(47.3)).unwrap();
    // A cut window reads on at least a second later: at most 48 windows of 8 tokens.
    assert!(!cut.tokens.is_empty() && cut.tokens.len() <= 8 * 48);
    assert!(cut.tokens.iter().all(|t| t.start <= t.end && t.end <= 78.0));
    assert!(cut.segments.iter().all(|s| s.start <= s.end));
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn scores_that_are_not_numbers_are_an_error() {
    let dir = variant(
        "nan",
        |c| c,
        |tensors| {
            let bias = &tensors["decoder.ln.bias"];
            let damaged = nuvec::ops::full(bias.shape(), f32::NAN);
            tensors.insert("decoder.ln.bias".into(), damaged);
        },
    );
    for device in devices() {
        with_stream(device, || {
            let model = Whisper::open(&dir, DType::F32).unwrap();
            let sound = nuvec::ops::ones([16_000], DType::F32) * 0.1;
            let message = model.transcribe(&sound).unwrap_err().to_string();
            assert!(message.contains("not numbers"), "{device:?}: {message}");
        });
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_silent_window_is_skipped() {
    // The silence token's score after the start token is its embedding times the decoder's
    // output: one of the two signs makes it certain.
    let silent = [100.0f32, -100.0].iter().any(|scale| {
        let dir = variant(
            "silent",
            |c| c,
            |t| {
                let all = t["decoder.token_embedding.weight"].astype(DType::F32);
                let row = 50363; // the silence token of a vocabulary of 51,866
                let scaled = nuvec::ops::concatenate(
                    &[all.i(..row), all.i(row..row + 1) * *scale, all.i(row + 1..)],
                    0,
                );
                t.insert("decoder.token_embedding.weight".into(), scaled);
            },
        );
        let transcript = Whisper::open(&dir, DType::F32)
            .unwrap()
            .transcribe(&clip(40.0))
            .unwrap();
        std::fs::remove_dir_all(dir).unwrap();
        assert!(transcript.language.is_some());
        transcript.tokens.is_empty() && transcript.segments.is_empty() && transcript.text.is_empty()
    });
    assert!(silent);
    let heard = Whisper::open(fixture(), DType::F32)
        .unwrap()
        .transcribe(&clip(40.0))
        .unwrap();
    assert!(!heard.tokens.is_empty());
}
