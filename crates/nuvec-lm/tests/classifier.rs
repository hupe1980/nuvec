//! Sequence classifiers against Hugging Face's implementations and ONNX exports
//! (`scripts/fixtures/classifiers.py`).

use std::path::{Path, PathBuf};
use std::time::Instant;

use nuvec::{Array, DType, Device};
use nuvec_lm::SequenceClassifier;

const NAMES: [&str; 2] = ["bert_classifier", "deberta_classifier"];

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}

/// Ids, mask, segments and the logits to expect.
fn reference(dir: &Path) -> [Array; 4] {
    let mut all = nuvec_io::load_safetensors(dir.join("reference.safetensors"))
        .unwrap()
        .tensors;
    ["input_ids", "attention_mask", "token_type_ids", "logits"].map(|n| all.remove(n).unwrap())
}

fn numbers(a: &Array) -> Vec<f32> {
    a.reshape([-1]).to_vec::<f32>().unwrap()
}

fn furthest(a: &Array, b: &Array) -> f32 {
    assert_eq!(a.shape(), b.shape());
    let pairs = numbers(a).into_iter().zip(numbers(b));
    pairs.map(|(a, b)| (a - b).abs()).fold(0.0, f32::max)
}

#[test]
fn logits_are_those_of_the_original() {
    for name in NAMES {
        let dir = fixture(name);
        let [ids, mask, segments, expected] = reference(&dir);
        for device in [Device::cpu(), nuvec::default_stream().device] {
            nuvec::with_stream(device, || {
                let model = SequenceClassifier::load(&dir).unwrap();
                let logits = model.logits(&ids, &mask, Some(&segments)).unwrap();
                assert_eq!(logits.dtype(), DType::F32);
                let off = furthest(&logits, &expected);
                assert!(off < 2e-5, "{name} on {device:?}: off by {off}");
                // The last row repeats the third.
                let width = model.labels().len();
                let all = numbers(&logits);
                assert_eq!(all[2 * width..3 * width], all[7 * width..]);
            });
        }
    }
}

#[test]
fn a_row_does_not_depend_on_the_others() {
    for name in NAMES {
        let dir = fixture(name);
        let model = SequenceClassifier::load(&dir).unwrap();
        let [ids, mask, segments, expected] = reference(&dir);
        let order = Array::from_slice(&[4u32, 2, 6, 0, 7, 1, 3, 5], [8]);
        let of = |a: &Array| nuvec::ops::take(a, &order, 0);
        let mixed = model
            .logits(&of(&ids), &of(&mask), Some(&of(&segments)))
            .unwrap();
        assert!(furthest(&mixed, &of(&expected)) < 2e-5, "{name}");
        for (i, len) in [64, 50, 17, 2, 33, 64, 9].into_iter().enumerate() {
            let row = |a: &Array| a.i((i as i32..i as i32 + 1, ..len)).astype(DType::I32);
            let alone = model
                .logits(&row(&ids), &row(&mask), Some(&row(&segments)))
                .unwrap();
            let expected = expected.i(i as i32..i as i32 + 1);
            assert!(furthest(&alone, &expected) < 2e-5, "{name} row {i}");
        }
    }
}

#[test]
fn segments_default_to_zero() {
    for name in NAMES {
        let dir = fixture(name);
        let model = SequenceClassifier::load(&dir).unwrap();
        let [ids, mask, segments, _] = reference(&dir);
        let none = model.logits(&ids, &mask, None).unwrap();
        let zeros = nuvec::ops::zeros(ids.shape().to_vec(), DType::U32);
        let zero = model.logits(&ids, &mask, Some(&zeros)).unwrap();
        assert_eq!(numbers(&none), numbers(&zero), "{name}");
        let given = model.logits(&ids, &mask, Some(&segments)).unwrap();
        let same = numbers(&none) == numbers(&given);
        assert_eq!(same, name == "deberta_classifier", "{name}");
    }
}

#[test]
fn labels_are_the_checkpoints() {
    let load = |name| SequenceClassifier::load(fixture(name)).unwrap();
    assert_eq!(load("bert_classifier").labels(), ["LABEL_0"]);
    let deberta = load("deberta_classifier");
    assert_eq!(deberta.labels(), ["contradiction", "entailment", "neutral"]);
    assert_eq!(deberta.max_tokens(), 64);
}

#[test]
fn what_it_cannot_read_is_an_error() {
    let model = SequenceClassifier::load(fixture("bert_classifier")).unwrap();
    let ints = |v: &[i32], shape: [i32; 2]| Array::from_slice(v, shape);
    let (ids, mask) = (ints(&[5, 6, 7, 8], [2, 2]), ints(&[1, 1, 1, 0], [2, 2]));
    let refused = |ids: &Array, mask: &Array, segments: Option<&Array>, says: &str| {
        let e = model.logits(ids, mask, segments).unwrap_err().to_string();
        assert!(e.contains(says), "{e}");
    };
    refused(&ids.reshape([4]), &mask, None, "[batch, tokens]");
    refused(&ids, &ints(&[1, 1], [1, 2]), None, "the mask's values are");
    refused(&ids.astype(DType::F32), &mask, None, "not integers");
    refused(&ints(&[5, 6, 7, 64], [2, 2]), &mask, None, "64 in row 1");
    refused(&ints(&[5, -1, 7, 8], [2, 2]), &mask, None, "-1 in row 0");
    refused(&ids, &ints(&[1, 2, 1, 0], [2, 2]), None, "2 in row 0");
    refused(
        &ids,
        &mask,
        Some(&ints(&[0, 1, 0, 2], [2, 2])),
        "2 in row 1",
    );
    refused(
        &ids,
        &ints(&[1, 1, 0, 1], [2, 2]),
        None,
        "row 1 begins with padding",
    );
    refused(
        &ids,
        &ints(&[1, 1, 0, 0], [2, 2]),
        None,
        "row 1 begins with padding",
    );
    let long = nuvec::ops::ones([1, 65], DType::I32);
    refused(&long, &long, None, "65 tokens; the model reads at most 64");
    let none = ints(&[], [0, 2]);
    assert_eq!(model.logits(&none, &none, None).unwrap().shape(), [0, 1]);
    let empty = ints(&[], [2, 0]);
    refused(&empty, &empty, None, "row 0 begins with padding");
}

#[test]
fn a_language_model_loader_points_to_the_classifier() {
    for name in NAMES {
        let error = nuvec_lm::load_model(fixture(name)).unwrap_err().to_string();
        assert!(error.contains("SequenceClassifier"), "{error}");
    }
}

/// A copy of a fixture with its configuration changed.
fn changed(name: &str, from: &str, to: &str) -> String {
    let dir = std::env::temp_dir().join(format!(
        "nuvec-classifier-{}-{:?}",
        std::process::id(),
        std::thread::current().id()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let config = std::fs::read_to_string(fixture(name).join("config.json")).unwrap();
    assert!(config.contains(from), "{from}");
    std::fs::write(dir.join("config.json"), config.replace(from, to)).unwrap();
    let weights = fixture(name).join("model.safetensors");
    std::fs::copy(weights, dir.join("model.safetensors")).unwrap();
    let error = SequenceClassifier::load(&dir).unwrap_err().to_string();
    std::fs::remove_dir_all(&dir).unwrap();
    error
}

#[test]
fn a_checkpoint_it_does_not_compute_is_refused() {
    let (bert, deberta) = ("bert_classifier", "deberta_classifier");
    for (name, from, to, says) in [
        (
            bert,
            "ForSequenceClassification",
            "ForMaskedLM",
            "unsupported architecture BertForMaskedLM",
        ),
        (
            bert,
            r#""hidden_act": "gelu""#,
            r#""hidden_act": "gelu_new""#,
            "gelu",
        ),
        (
            bert,
            r#""vocab_size": 64"#,
            r#""vocab_size": 65"#,
            "word_embeddings",
        ),
        (
            bert,
            r#""num_hidden_layers": 2"#,
            r#""num_hidden_layers": 1"#,
            "has no place",
        ),
        (
            bert,
            r#""num_hidden_layers": 2"#,
            r#""num_hidden_layers": 3"#,
            "has no `bert.encoder.layer.2",
        ),
        (
            bert,
            r#""num_attention_heads": 4"#,
            r#""num_attention_heads": 5"#,
            "multiple",
        ),
        (
            deberta,
            r#""share_att_key": true"#,
            r#""share_att_key": false"#,
            "share_att_key",
        ),
        (
            deberta,
            r#""position_biased_input": false"#,
            r#""position_biased_input": true"#,
            "position_biased_input",
        ),
        (deberta, r#""p2c","#, r#""p2p","#, "pos_att_type"),
        (
            deberta,
            r#""position_buckets": 16"#,
            r#""position_buckets": -1"#,
            "position_buckets",
        ),
        (
            deberta,
            r#""type_vocab_size": 0"#,
            r#""type_vocab_size": 0, "conv_kernel_size": 3"#,
            "conv_kernel_size",
        ),
        (
            deberta,
            r#""2": "neutral""#,
            r#""3": "neutral""#,
            "id2label",
        ),
    ] {
        let error = changed(name, from, to);
        assert!(error.contains(says), "{to}: {error}");
    }
}

/// `NUVEC_CLASSIFIERS=DIR,DIR cargo test --release -p nuvec-lm --test classifier -- --ignored
/// --nocapture`, each directory a checkpoint with the `reference.safetensors` of
/// `scripts/fixtures/classifiers.py --checkpoint`.
#[test]
#[ignore = "real checkpoints (NUVEC_CLASSIFIERS)"]
fn checkpoints_have_the_logits_of_their_onnx_export() {
    for dir in std::env::var("NUVEC_CLASSIFIERS").unwrap().split(',') {
        let [ids, mask, segments, expected] = reference(Path::new(dir));
        for device in [Device::cpu(), nuvec::default_stream().device] {
            nuvec::with_stream(device, || {
                let start = Instant::now();
                let model = SequenceClassifier::load(dir).unwrap();
                let loaded = start.elapsed();
                let logits = model.logits(&ids, &mask, Some(&segments)).unwrap();
                let off = furthest(&logits, &expected);
                let pairs = std::iter::zip(numbers(&logits), numbers(&expected));
                let relative = pairs
                    .map(|(a, b)| (a - b).abs() / b.abs())
                    .fold(0.0, f32::max);
                println!(
                    "{dir} on {device:?}: off by {off:.2e}, relative {relative:.2e}, loaded in {loaded:?}"
                );
                let best = |a: &Array| a.argmax(-1).to_vec::<u32>().unwrap();
                assert_eq!(best(&logits), best(&expected));
                assert!(off < 1e-3);
            });
        }
    }
}
