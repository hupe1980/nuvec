//! Compare streamed and collected answers with the token iterator.
#[path = "common/checkpoint.rs"]
mod checkpoint;
use checkpoint::Fixture;
use nuvec_lm::{FinishReason, GenerateOptions, LocalModel, Stop};
#[test]
fn raw() {
    let d = Fixture::new("stream");
    nuvec::with_stream(nuvec::Device::cpu(), || {
        let m = LocalModel::open(d.path()).unwrap();
        let options = || GenerateOptions {
            max_tokens: 1,
            ..Default::default()
        };
        assert!(m.stream_text("", options()).is_err());
        drop(m.stream_text("a", options()).unwrap());
        let mut s = m.stream_text("a", options()).unwrap();
        assert_eq!(s.prompt_tokens(), 1);
        assert_eq!(s.finish_reason(), None);
        assert_eq!(s.next().unwrap().unwrap(), "b");
        assert!(s.next().is_none() && s.next().is_none());
        assert_eq!(s.finish_reason(), Some(&FinishReason::Length));
        let c = m.generate_text("a", options()).unwrap();
        assert_eq!(c.text, "b");
        assert_eq!(c.prompt_tokens, 1);
        assert_eq!(c.generated_tokens, 1);
        assert_eq!(
            m.stream_ids(&[3, 3, 3], options()).unwrap().prompt_tokens(),
            3
        );
        for (stop, visible) in [("b", None), ("bc", Some("b"))] {
            let mut stream = m
                .stream_text(
                    "a",
                    GenerateOptions {
                        stop: Stop::strings(m.tokenizer(), [stop]).unwrap(),
                        ..options()
                    },
                )
                .unwrap();
            assert_eq!(stream.first_text_time(), None);
            assert_eq!(stream.next().transpose().unwrap().as_deref(), visible);
            let first = stream.first_text_time();
            assert_eq!(first.is_some(), visible.is_some());
            let token = stream.first_token_time().unwrap();
            assert!(first.is_none_or(|t| t >= token));
            assert!(stream.next().is_none());
            assert_eq!(stream.first_text_time(), first);
            assert_eq!(stream.generated_tokens(), 1);
        }
        let stopped = m
            .generate_text(
                "a",
                GenerateOptions {
                    stop: Stop::strings(m.tokenizer(), ["b"]).unwrap(),
                    ..options()
                },
            )
            .unwrap();
        assert_eq!(stopped.text, "");
        assert!(matches!(stopped.finish_reason, FinishReason::Stop(_)));
    });
}

/// An owned stream moves to other threads and outlives its model's handle.
#[test]
fn owned() {
    let d = Fixture::new("owned");
    nuvec::with_stream(nuvec::Device::cpu(), || {
        let m = LocalModel::open(d.path()).unwrap();
        let options = || GenerateOptions {
            max_tokens: 6,
            ignore_eos: true,
            ..Default::default()
        };
        let whole = m.generate_text("a", options()).unwrap();
        let ids = nuvec_lm::generate(m.model(), &[3], options()).unwrap();
        let ids = ids.collect::<nuvec::Result<Vec<_>>>().unwrap();
        let mut stream = m.stream_text("a", options()).unwrap().into_owned();
        drop(m);
        let mut text = String::new();
        loop {
            let (part, rest) = std::thread::spawn(move || {
                nuvec::with_stream(nuvec::Device::cpu(), || (stream.next(), stream))
            })
            .join()
            .unwrap();
            stream = rest;
            match part {
                Some(part) => text.push_str(&part.unwrap()),
                None => break,
            }
        }
        assert_eq!(text, whole.text);
        assert_eq!(stream.token_ids(), ids);
        assert_eq!(stream.finish_reason(), Some(&FinishReason::Length));
    });
}

#[cfg(feature = "chat")]
#[test]
fn frozen_template() {
    let d = Fixture::new("template");
    let ask = [nuvec_lm::chat::message("user", "private")];
    let m = LocalModel::open(d.path()).unwrap();
    assert!(
        m.stream_chat(&ask, Default::default(), Default::default())
            .err()
            .is_some_and(|e| !e.to_string().contains("private"))
    );
    std::fs::write(d.0.join("chat_template.jinja"), "a").unwrap();
    let m = LocalModel::open(d.path()).unwrap();
    std::fs::remove_file(d.0.join("chat_template.jinja")).unwrap();
    let c = m
        .chat(
            &ask,
            Default::default(),
            GenerateOptions {
                max_tokens: 1,
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(c.prompt_tokens, 1);
    assert_eq!(c.generated_tokens, 1);
    assert_eq!(c.output.text, "b");
    // The model would answer without having seen them.
    let tools = nuvec_io::json::parse(br#"[{"name": "f"}]"#).unwrap();
    let render = nuvec_lm::RenderOptions::new().tools(tools);
    let refused = m.chat(&ask, render, Default::default()).unwrap_err();
    assert!(refused.to_string().contains("takes no tools"), "{refused}");
}

#[test]
fn differential() {
    let d = Fixture::new("differential");
    let m = LocalModel::open(d.path()).unwrap();
    for max_tokens in [0, 1, 6] {
        let mut options = GenerateOptions {
            max_tokens,
            seed: Some(41),
            ..Default::default()
        };
        options.sampler.temperature = 0.8;
        let mut decoder = nuvec_lm::TextStream::new(m.tokenizer(), &options);
        let mut tokens = nuvec_lm::generate(m.model(), &[3], options.clone()).unwrap();
        let ids = tokens.by_ref().collect::<nuvec::Result<Vec<_>>>().unwrap();
        let mut text = String::new();
        for id in &ids {
            text.push_str(&decoder.push(*id));
        }
        text.push_str(&decoder.finish());
        let result = m.generate_text("a", options).unwrap();
        assert_eq!(result.finish_reason, *tokens.finish_reason().unwrap());
        assert_eq!(result.generated_tokens, ids.len());
        assert_eq!(result.text, text);
    }
}

/// Alternate the two paths on a warmed model. Keep timing assertions out of CI.
#[test]
#[ignore = "timing study on a quiet host"]
fn paired_streaming_cost() {
    use std::time::Instant;
    let d = Fixture::new("stream-cost");
    let m = LocalModel::open(d.path()).unwrap();
    let run = |facade: bool| {
        let opts = GenerateOptions {
            max_tokens: 32,
            ignore_eos: true,
            ..Default::default()
        };
        let start = Instant::now();
        let mut first = None;
        let mut text = String::new();
        let mut emit = |part: String| {
            if !part.is_empty() {
                first.get_or_insert_with(|| start.elapsed());
                text.push_str(&part);
            }
        };
        let count = if facade {
            let mut s = m.stream_text("a", opts).unwrap();
            for part in s.by_ref() {
                emit(part.unwrap());
            }
            s.generated_tokens()
        } else {
            let ids = m.tokenizer().encode("a");
            let mut decoder = nuvec_lm::TextStream::new(m.tokenizer(), &opts);
            let mut count = 0;
            for token in nuvec_lm::generate(m.model(), &ids, opts).unwrap() {
                count += 1;
                emit(decoder.push(token.unwrap()));
            }
            emit(decoder.finish());
            count
        };
        let seconds = start.elapsed().as_secs_f64();
        assert_eq!(count, 32);
        (
            text,
            first.unwrap().as_secs_f64() * 1000.,
            count as f64 / seconds,
        )
    };
    let reference = run(false).0;
    assert_eq!(run(true).0, reference);
    for pair in 0..5 {
        for facade in [pair % 2 == 0, pair % 2 != 0] {
            let (text, ms, rate) = run(facade);
            assert_eq!(text, reference);
            println!("pair={pair} facade={facade} first_ms={ms:.5} tok_s={rate:.4}");
        }
    }
}

#[test]
fn split_unicode_stop_and_cancel() {
    let d = Fixture::new("unicode");
    nuvec::with_stream(nuvec::Device::cpu(), || {
        let opts = || GenerateOptions {
            max_tokens: 2,
            ignore_eos: true,
            ..Default::default()
        };
        let m = LocalModel::open(d.path()).unwrap();
        let ids = nuvec_lm::generate(m.model(), &[3], opts())
            .unwrap()
            .collect::<nuvec::Result<Vec<_>>>()
            .unwrap();
        assert_ne!(ids[0], ids[1]);
        // ByteLevel maps the UTF-8 bytes of é to two different token strings.
        std::fs::write(d.0.join("tokenizer.json"),format!(r#"{{"pre_tokenizer":{{"type":"ByteLevel"}},"model":{{"type":"BPE","vocab":{{"Ã":{},"©":{}}},"merges":[]}}}}"#,ids[0],ids[1])).unwrap();
        let m = LocalModel::open(d.path()).unwrap();
        let mut stream = m.stream_ids(&[3], opts()).unwrap();
        assert_eq!(stream.next().unwrap().unwrap(), "é");
        assert!(stream.next().is_none());
        let mut stream = m
            .stream_ids(
                &[3],
                GenerateOptions {
                    stop: Stop::strings(m.tokenizer(), ["é", "éx"]).unwrap(),
                    ..opts()
                },
            )
            .unwrap();
        assert!(stream.next().is_none());
        assert_eq!(stream.generated_tokens(), 2);
        assert!(matches!(
            stream.finish_reason(),
            Some(FinishReason::Stop(_))
        ));
        let mut stream = m
            .stream_ids(
                &[3],
                GenerateOptions {
                    max_tokens: 8,
                    ..opts()
                },
            )
            .unwrap();
        assert!(stream.next().unwrap().is_ok());
        drop(stream);
        assert_eq!(
            m.stream_ids(&[3], opts()).unwrap().next().unwrap().unwrap(),
            "é"
        );
        assert!(
            m.stream_ids(
                &[3],
                GenerateOptions {
                    min_tokens: 4,
                    ..opts()
                }
            )
            .is_err()
        );
    });
}

/// XTC takes the likeliest tokens away, but not the one that ends the text.
#[test]
fn xtc_spares_the_end() {
    let d = Fixture::new("xtc");
    nuvec::with_stream(nuvec::Device::cpu(), || {
        let mut m = LocalModel::open(d.path()).unwrap();
        let eos = 5;
        m.model_mut().config.eos_token_ids = vec![eos];
        let ended = |special: Vec<u32>| {
            (0..20).any(|seed| {
                let mut options = GenerateOptions {
                    max_tokens: 1,
                    seed: Some(seed),
                    ..Default::default()
                };
                options.sampler.temperature = 1.0;
                options.sampler.xtc_probability = 1.0;
                options.sampler.xtc_threshold = 0.1;
                options.sampler.xtc_special_tokens = special.clone();
                options.penalties.logit_bias = vec![(eos, 1001.0), (3, 1000.0)];
                let answer = m.generate_text("a", options).unwrap();
                answer.finish_reason == FinishReason::EndOfSequence
            })
        };
        assert!(ended(Vec::new()));
        assert!(!ended(vec![7]));
    });
}
