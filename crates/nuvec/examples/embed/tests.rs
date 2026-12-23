use super::*;
use std::time::Instant;

#[test]
fn bounded_utf8_lines() {
    for s in [
        "",
        "one",
        "a\n \n",
        "\t\nb",
        "private query\n\nprivate passage",
    ] {
        let err = read_texts(s.as_bytes()).unwrap_err();
        assert!(!err.to_string().contains("private"));
    }
    assert!(read_texts(&b"a\n\xff"[..]).is_err());
    let full = format!("{}\r\n{}", "a".repeat(MAX_BYTES), "文\n".repeat(32));
    assert_eq!(read_texts(full.as_bytes()).unwrap().len(), 33);
    assert!(read_texts(format!("{full}extra").as_bytes()).is_err());
    assert!(read_texts(format!("x{full}").as_bytes()).is_err());
}

#[test]
fn invalid_vectors_and_recovery() {
    for x in [0., f32::NAN, f32::INFINITY] {
        assert!(normalize(vec![x]).is_err());
    }
    assert_eq!(normalize(vec![3., 4.]).unwrap(), [0.6, 0.8]);
}

#[test]
fn tiny_rank_preserves_duplicate_order() -> Result<()> {
    nuvec::with_stream(Device::cpu(), || {
        let model = nuvec::lm::load_model(
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../nuvec-lm/tests/fixtures/qwen3_f32"),
        )?;
        let ids = vec![7, 12, 23];
        let scores = rank(&model, &[ids.clone(), ids.clone(), ids])?;
        assert_eq!((scores[0].0, scores[1].0), (0, 1));
        assert_eq!(scores[0].1, scores[1].1);
        assert!((scores[0].1 - 1.).abs() < 1e-5);
        Ok(())
    })
}

#[test]
#[ignore = "set NUVEC_EMBED_DIR to the local Qwen3-Embedding-0.6B snapshot"]
fn reference() -> Result<()> {
    let dir = std::path::PathBuf::from(env::var_os("NUVEC_EMBED_DIR").unwrap());
    let name = env::var("NUVEC_EMBED_DEVICE").unwrap_or("cpu".into());
    let device = Device::from_backend(&name)?;
    nuvec::set_default_stream(nuvec::Stream::default_for(device));
    let fixtures =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../nuvec-lm/tests/fixtures/embedding");
    let lines = std::fs::read_to_string(fixtures.join("pairs.tsv")).unwrap();
    let (queries, mut docs): (Vec<_>, Vec<_>) = lines
        .lines()
        .map(|line| line.split_once('\t').unwrap())
        .unzip();
    assert_eq!(queries.len(), 20);
    docs.push(docs[0]);
    let tok = tokenizer(&dir)?;
    for n in [511, 512, 513] {
        let text = " a".repeat(n - 1);
        assert_eq!(tok.encode(&text).len(), n);
        assert_eq!(encode(&tok, &text, false).is_ok(), n <= 512);
    }
    let start = Instant::now();
    let inputs = queries
        .iter()
        .chain(&docs)
        .enumerate()
        .map(|(i, text)| encode(&tok, text, i < 20))
        .collect::<Result<Vec<_>>>()?;
    println!("tokenize {:?}", start.elapsed());
    let ids = std::fs::read_to_string(fixtures.join("ids.txt")).unwrap();
    assert_eq!(ids.lines().count(), 41);
    for (got, line) in inputs.iter().zip(ids.lines()) {
        assert_eq!(
            *got,
            line.split_whitespace()
                .map(|s| s.parse::<u32>().unwrap())
                .collect::<Vec<_>>()
        );
    }
    let vectors = std::fs::read(fixtures.join("vectors.bin")).unwrap();
    assert_eq!(vectors.len(), 41 * 1024 * 4);
    let start = Instant::now();
    let model = model(&dir)?;
    println!("load {:?}", start.elapsed());
    let start = Instant::now();
    let trial = [
        inputs[0].clone(),
        inputs[21].clone(),
        inputs[20].clone(),
        inputs[40].clone(),
    ];
    let result = rank(&model, &trial)?;
    println!("first ranking {:?}", start.elapsed());
    assert_eq!(result.iter().map(|p| p.0).collect::<Vec<_>>(), [1, 2, 0]);
    assert_eq!(result[0].1, result[1].1);
    let mut reordered = trial.clone();
    reordered.swap(1, 2);
    assert_eq!(rank(&model, &reordered)?[0].0, 0);
    assert_eq!(rank(&model, &trial)?, result);
    let mut min = 1f32;
    let mut outputs = Vec::new();
    for (ids, row) in inputs.iter().zip(vectors.chunks_exact(4096)) {
        let expected: Vec<_> = row
            .chunks_exact(4)
            .map(|x| f32::from_le_bytes(x.try_into().unwrap()))
            .collect();
        let got = embed(&model, ids)?;
        assert_eq!(got.len(), 1024);
        assert!((dot(&got, &got).sqrt() - 1.).abs() <= 1e-5);
        let cosine = dot(&got, &expected);
        assert!(cosine >= 0.999, "row {} cosine {cosine}", outputs.len());
        min = min.min(cosine);
        outputs.push(got);
    }
    for (index, q) in outputs[..20].iter().enumerate() {
        let best = (0..20)
            .max_by(|&a, &b| dot(q, &outputs[a + 20]).total_cmp(&dot(q, &outputs[b + 20])))
            .unwrap();
        assert_eq!(index, best);
    }
    println!("{name}: minimum cosine {min}, all 20 top choices correct");
    for n in [16, 128, 512] {
        let ids = encode(&tok, &" a".repeat(n - 1), false)?;
        assert_eq!(ids.len(), n);
        nuvec::memory::reset_peak_memory();
        for i in -1..5 {
            let start = Instant::now();
            let _ = embed(&model, &ids)?;
            println!(
                "tokens {n} sample {i} {:?} peak {}",
                start.elapsed(),
                nuvec::memory::peak_memory()
            );
        }
    }
    Ok(())
}
