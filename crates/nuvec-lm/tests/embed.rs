//! Embeddings: rows together as alone, what a checkpoint asks for, and reference vectors.
#[path = "common/checkpoint.rs"]
mod checkpoint;
use checkpoint::Fixture;
use nuvec::{Array, Device};
use nuvec_lm::{EmbedOptions, LocalModel};

fn rows(a: &Array) -> Vec<Vec<f32>> {
    let width = a.shape()[1] as usize;
    let all = a.to_vec::<f32>().unwrap();
    all.chunks(width).map(<[f32]>::to_vec).collect()
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

#[test]
fn rows_together_are_the_rows_alone() {
    let d = Fixture::new("embed");
    std::fs::write(
        d.0.join("config_sentence_transformers.json"),
        r#"{"prompts": {"query": "ab ", "document": ""}, "default_prompt_name": null}"#,
    )
    .unwrap();
    nuvec::with_stream(Device::cpu(), || {
        let m = LocalModel::open(d.path()).unwrap();
        let plain = EmbedOptions::default();
        let texts = ["b", "abba ab", "a b", "abababababab", "b"];
        let all = m.embed(&texts, &plain).unwrap();
        let together = rows(&all.vectors);
        let mut tokens = 0;
        for (text, row) in texts.iter().zip(&together) {
            let alone = m.embed(&[text], &plain).unwrap();
            tokens += alone.tokens;
            assert!((dot(row, row) - 1.).abs() < 1e-5);
            assert!((dot(row, &rows(&alone.vectors)[0]) - 1.).abs() < 1e-5);
        }
        assert_eq!(all.tokens, tokens);
        assert_eq!(together[0], together[4]);
        assert!(dot(&together[0], &together[1]) < 0.9999);

        let query = EmbedOptions {
            prompt: Some("query".into()),
            ..Default::default()
        };
        let asked = m.embed(&["b"], &query).unwrap();
        let spelled = m.embed(&["ab b"], &plain).unwrap();
        assert_eq!(rows(&asked.vectors), rows(&spelled.vectors));

        let short = EmbedOptions {
            dimensions: Some(8),
            ..Default::default()
        };
        let cut = rows(&m.embed(&texts, &short).unwrap().vectors);
        for (cut, row) in cut.iter().zip(&together) {
            let norm = dot(&row[..8], &row[..8]).sqrt();
            assert_eq!(cut.len(), 8);
            assert!(
                cut.iter()
                    .zip(row)
                    .all(|(c, r)| (c - r / norm).abs() < 1e-5)
            );
        }
        let none = m.embed(&[] as &[&str], &short).unwrap();
        assert_eq!(
            (none.vectors.shape().to_vec(), none.tokens),
            (vec![0, 8], 0)
        );

        for (options, reason) in [
            (
                EmbedOptions {
                    prompt: Some("qery".into()),
                    ..Default::default()
                },
                "document, query",
            ),
            (
                EmbedOptions {
                    dimensions: Some(0),
                    ..Default::default()
                },
                "dimensions 0",
            ),
            (
                EmbedOptions {
                    dimensions: Some(1 << 20),
                    ..Default::default()
                },
                "dimensions",
            ),
        ] {
            let error = m.embed(&["a"], &options).unwrap_err().to_string();
            assert!(error.contains(reason), "{error}");
        }
    });
}

#[test]
fn vectors_on_the_gpu_are_those_of_the_cpu() {
    let backend = if cfg!(target_os = "macos") {
        "metal"
    } else {
        "cuda"
    };
    let gpu = match Device::from_backend(backend) {
        Ok(device) => device,
        Err(e) if std::env::var("NUVEC_REQUIRE_GPU").as_deref() == Ok("1") => panic!("{e}"),
        Err(e) => return eprintln!("skipped: {e}"),
    };
    let d = Fixture::new("embed-gpu");
    let run = |device| {
        nuvec::with_stream(device, || {
            let m = LocalModel::open(d.path()).unwrap();
            let texts = ["b", "abba ab", "a b", "abababababab"];
            rows(&m.embed(&texts, &EmbedOptions::default()).unwrap().vectors)
        })
    };
    for (got, want) in run(gpu).iter().zip(run(Device::cpu())) {
        assert!(got.iter().zip(&want).all(|(a, b)| (a - b).abs() < 1e-4));
    }
}

#[test]
fn other_recipes_are_refused() {
    for (file, text, reason) in [
        (
            "modules.json",
            r#"[{"type": "sentence_transformers.models.Dense"}]"#,
            "`Dense` layer",
        ),
        (
            "1_Pooling/config.json",
            r#"{"pooling_mode_mean_tokens": true}"#,
            "pooling_mode_mean_tokens",
        ),
        ("modules.json", "[", "modules.json"),
    ] {
        let d = Fixture::new("embed-refused");
        let path = d.0.join(file);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, text).unwrap();
        nuvec::with_stream(Device::cpu(), || {
            // The model still opens for everything else.
            let m = LocalModel::open(d.path()).unwrap();
            let error = m
                .embed(&["a"], &EmbedOptions::default())
                .unwrap_err()
                .to_string();
            assert!(error.contains(reason), "{error}");
        });
    }
    for (key, value) in [
        ("use_bidirectional_attention", "true"),
        ("architectures", r#"["Lfm2BidirectionalModel"]"#),
        ("max_position_embeddings", "2"),
    ] {
        let d = Fixture::new("embed-config");
        let path = d.0.join("config.json");
        let config = std::fs::read_to_string(&path).unwrap();
        let config = config.trim_start().strip_prefix('{').unwrap();
        // The first of two equal keys may lose, so the old one is renamed.
        let config = config.replace(&format!("\"{key}\""), &format!("\"old_{key}\""));
        std::fs::write(&path, format!("{{\"{key}\": {value}, {config}")).unwrap();
        nuvec::with_stream(Device::cpu(), || {
            let m = LocalModel::open(d.path()).unwrap();
            let error = m.embed(&["a", "a b a b"], &EmbedOptions::default());
            let error = error.unwrap_err().to_string();
            let reason = if value == "2" {
                "text 1 has"
            } else {
                "both directions"
            };
            assert!(error.contains(reason), "{error}");
        });
    }
}

/// Hugging Face's headless classes save `layers.0…` instead of `model.layers.0…`.
#[test]
fn names_without_a_prefix_load() {
    let d = Fixture::new("embed-bare");
    nuvec::with_stream(Device::cpu(), || {
        let embed = || {
            let m = LocalModel::open(d.path()).unwrap();
            rows(
                &m.embed(&["abba"], &EmbedOptions::default())
                    .unwrap()
                    .vectors,
            )
        };
        let named = embed();
        let path = d.0.join("model.safetensors");
        let weights = nuvec_io::load_safetensors(&path).unwrap().tensors;
        let bare: Vec<(&str, &Array)> = weights
            .iter()
            .filter_map(|(k, v)| Some((k.strip_prefix("model.")?, v)))
            .collect();
        nuvec::eval(&weights.values().cloned().collect::<Vec<_>>()).unwrap();
        nuvec_io::save_safetensors(&path, &bare, &[]).unwrap();
        assert_eq!(embed(), named);
    });
}

/// The vectors of transformers for the original checkpoint.
#[test]
#[ignore = "set NUVEC_EMBED_DIR to a Qwen3-Embedding-0.6B snapshot"]
fn reference() {
    let dir = std::path::PathBuf::from(std::env::var_os("NUVEC_EMBED_DIR").unwrap());
    let least: f32 = std::env::var("NUVEC_EMBED_COSINE").map_or(0.999, |s| s.parse().unwrap());
    let fixtures =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/embedding");
    let lines = std::fs::read_to_string(fixtures.join("pairs.tsv")).unwrap();
    let (queries, mut passages): (Vec<_>, Vec<_>) = lines
        .lines()
        .map(|line| line.split_once('\t').unwrap())
        .unzip();
    passages.push(passages[0]);
    let instruction = "Instruct: Given a web search query, retrieve relevant passages that \
                       answer the query\nQuery: ";
    let queries: Vec<_> = queries
        .iter()
        .map(|q| format!("{instruction}{q}"))
        .collect();
    let texts: Vec<&str> = queries.iter().map(String::as_str).chain(passages).collect();
    let m = LocalModel::open(dir).unwrap();
    let got = m.embed(&texts, &EmbedOptions::default()).unwrap();
    let ids = std::fs::read_to_string(fixtures.join("ids.txt")).unwrap();
    assert_eq!(got.tokens, ids.split_whitespace().count());
    let got = rows(&got.vectors);
    let expected = std::fs::read(fixtures.join("vectors.bin")).unwrap();
    let mut worst = 1f32;
    for (row, expected) in got.iter().zip(expected.chunks_exact(4096)) {
        let expected: Vec<f32> = expected
            .chunks_exact(4)
            .map(|x| f32::from_le_bytes(x.try_into().unwrap()))
            .collect();
        worst = worst.min(dot(row, &expected));
    }
    println!("least cosine {worst}");
    assert!(worst >= least);
    for (i, q) in got[..20].iter().enumerate() {
        let best = (0..20)
            .max_by(|&a, &b| dot(q, &got[a + 20]).total_cmp(&dot(q, &got[b + 20])))
            .unwrap();
        assert_eq!(i, best);
    }
}
