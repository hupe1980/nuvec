//! The messages of common mistakes, each naming the cause and the next action. The
//! bindings pass them through unchanged. `NUVEC_UPDATE_SNAPSHOTS=1` rewrites the snapshot.
#[path = "common/checkpoint.rs"]
mod checkpoint;
use std::fs;
use std::path::{Path, PathBuf};

use checkpoint::Fixture;
use nuvec::{DType, Device};
use nuvec_lm::{
    Batcher, BatcherOptions, GenerateOptions, LocalModel, Penalties, Sampler, generate, hub,
};

/// The error of `r`, with the run-specific temporary directory replaced by `<dir>`.
fn message<T>(r: nuvec::Result<T>, dir: &Path) -> String {
    let e = match r {
        Ok(_) => return "<no error>".into(),
        Err(e) => e.to_string(),
    };
    let e = e
        .replace(dir.to_str().unwrap(), "<dir>")
        .replace(&format!("-{}", std::process::id()), "");
    // Caller locations change with every edit of this file.
    match e.find(" (at ") {
        Some(i) if e.ends_with(')') => e[..i].to_owned(),
        _ => e,
    }
}

fn snapshot_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/errors.txt")
}

#[test]
fn common_mistakes_name_cause_and_action() {
    let d = Fixture::new("errors");
    let dir = PathBuf::from(d.path());
    let base = dir.parent().unwrap().to_path_buf();
    let copy = |name: &str, edit: &dyn Fn(&Path)| {
        let to = base.join(format!("nuvec-errors-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&to);
        fs::create_dir(&to).unwrap();
        for f in fs::read_dir(&dir).unwrap() {
            let f = f.unwrap();
            fs::copy(f.path(), to.join(f.file_name())).unwrap();
        }
        edit(&to);
        to
    };
    let cache = base.join(format!("nuvec-errors-cache-{}", std::process::id()));
    // The cache is this run's, so messages that name it are the same on every machine.
    // SAFETY: this binary has one test, so no other thread reads the environment.
    unsafe { std::env::set_var("HF_HUB_CACHE", &cache) };
    let mut cases: Vec<(&str, String)> = Vec::new();
    nuvec::with_stream(Device::cpu(), || {
        let open = |p: &Path| LocalModel::open(p.to_str().unwrap());
        // Loading.
        cases.push((
            "missing directory",
            message(open(&base.join("nuvec-nope")), &base),
        ));
        cases.push((
            "uncached hub id",
            message(LocalModel::open("nuvec-test/not-downloaded"), &base),
        ));
        let no_config = copy("no-config", &|p| {
            fs::remove_file(p.join("config.json")).unwrap()
        });
        cases.push(("no config.json", message(open(&no_config), &base)));
        let family = copy("family", &|p| {
            let c = fs::read_to_string(p.join("config.json")).unwrap();
            fs::write(
                p.join("config.json"),
                c.replace("\"qwen3\"", "\"nuvec_unknown\""),
            )
            .unwrap();
        });
        cases.push(("unsupported family", message(open(&family), &base)));
        let no_tok = copy("no-tokenizer", &|p| {
            fs::remove_file(p.join("tokenizer.json")).unwrap()
        });
        cases.push(("no tokenizer", message(open(&no_tok), &base)));
        let no_weights = copy("no-weights", &|p| {
            fs::remove_file(p.join("model.safetensors")).unwrap()
        });
        cases.push(("no weights", message(open(&no_weights), &base)));
        let corrupt = copy("corrupt", &|p| {
            fs::write(p.join("model.safetensors"), b"\x08\0\0\0\0\0\0\0{\"a\":1}").unwrap()
        });
        cases.push(("corrupt weights", message(open(&corrupt), &base)));
        let bad_json = copy("bad-json", &|p| {
            fs::write(p.join("config.json"), "{").unwrap()
        });
        cases.push(("malformed config", message(open(&bad_json), &base)));

        // Downloading (no network: offline, or an invalid id).
        let options = hub::Options {
            store: Some(hub::Store::HfCache(cache.clone())),
            ..Default::default()
        };
        cases.push((
            "invalid hub id",
            message(hub::download("a/b/c", &options), &base),
        ));
        // SAFETY: as above.
        unsafe { std::env::set_var("HF_HUB_OFFLINE", "1") };
        cases.push((
            "offline and uncached",
            message(hub::download("nuvec-test/not-downloaded", &options), &base),
        ));
        // SAFETY: as above.
        unsafe { std::env::remove_var("HF_HUB_OFFLINE") };

        // A device this machine lacks.
        cases.push((
            "missing GPU",
            message(
                nuvec::with_stream(Device::gpu(7), || {
                    (&nuvec::Array::from(1.0f32) + 1.0).eval()
                }),
                &base,
            ),
        ));

        // Generating.
        let m = open(&dir).unwrap();
        let run = |o: GenerateOptions| m.generate_text("a", o).map(|_| ());
        cases.push((
            "no chat template",
            message(
                m.chat(
                    &[nuvec_lm::chat::message("user", "a")],
                    Default::default(),
                    Default::default(),
                ),
                &base,
            ),
        ));
        cases.push((
            "empty prompt",
            message(m.generate_text("", Default::default()), &base),
        ));
        cases.push((
            "token outside vocabulary",
            message(m.stream_ids(&[u32::MAX], Default::default()), &base),
        ));
        let sampler = |s: Sampler| GenerateOptions {
            sampler: s,
            ..Default::default()
        };
        cases.push((
            "negative temperature",
            message(
                run(sampler(Sampler {
                    temperature: -1.0,
                    ..Default::default()
                })),
                &base,
            ),
        ));
        cases.push((
            "top_p out of range",
            message(
                run(sampler(Sampler {
                    top_p: 2.0,
                    ..Default::default()
                })),
                &base,
            ),
        ));
        cases.push((
            "min_tokens above max_tokens",
            message(
                run(GenerateOptions {
                    max_tokens: 1,
                    min_tokens: 2,
                    ..Default::default()
                }),
                &base,
            ),
        ));
        let mut batcher = Batcher::new(m.model(), BatcherOptions::default()).unwrap();
        cases.push((
            "negative repetition penalty in a batch",
            message(
                batcher.submit(
                    vec![3],
                    GenerateOptions {
                        penalties: Penalties {
                            repetition_penalty: -1.0,
                            ..Default::default()
                        },
                        ..Default::default()
                    },
                ),
                &base,
            ),
        ));
        let biased = GenerateOptions {
            penalties: Penalties {
                logit_bias: vec![(1 << 30, 1.0)],
                ..Default::default()
            },
            ..Default::default()
        };
        cases.push((
            "logit bias outside the vocabulary",
            message(
                generate(m.model(), &[3], biased).and_then(|mut g| g.next().unwrap()),
                &base,
            ),
        ));

        // Arrays.
        let a = nuvec::ops::zeros([2, 3], DType::F32);
        let b = nuvec::ops::zeros([4, 5], DType::F32);
        cases.push(("shape mismatch", message(a.matmul(&b).check(), &base)));
        cases.push(("reshape size", message(a.reshape([4, 2]).check(), &base)));
        cases.push(("invalid axis", message(a.sum(5).check(), &base)));
        cases.push((
            "dtype not supported",
            message(a.bitwise_and(&a).check(), &base),
        ));
    });
    // Out of memory: a limit below the weights. The byte counts depend on the page size.
    if nuvec::default_device() != Device::cpu() {
        let limit = nuvec::memory::set_memory_limit(4096);
        let error = message(LocalModel::open(dir.to_str().unwrap()), &base);
        nuvec::memory::set_memory_limit(limit);
        for part in [
            "out of memory: loading needs",
            "4096 are left",
            "set_memory_limit",
        ] {
            assert!(error.contains(part), "{error}");
        }
    }
    // Devices.
    let cuda = nuvec::device_report()
        .into_iter()
        .find(|r| r.backend == "cuda")
        .and_then(|r| r.action().map(str::to_owned))
        .unwrap_or_default();
    // Outside the snapshot: it depends on the build's features and platform.
    if !cfg!(all(feature = "cuda", target_os = "linux")) {
        assert!(
            cuda.contains("CUDA needs Linux") && cuda.contains("CPU"),
            "{cuda}"
        );
    }
    let _ = fs::remove_dir_all(&cache);
    for p in fs::read_dir(&base).unwrap().flatten() {
        let name = p.file_name();
        let name = name.to_string_lossy();
        if name.starts_with("nuvec-errors-") && name.ends_with(&std::process::id().to_string()) {
            let _ = fs::remove_dir_all(p.path());
        }
    }

    let text: String = cases
        .iter()
        .map(|(case, m)| format!("{case}: {m}\n"))
        .collect();
    if std::env::var_os("NUVEC_UPDATE_SNAPSHOTS").is_some() {
        fs::write(snapshot_path(), &text).unwrap();
    }
    let expected = fs::read_to_string(snapshot_path()).unwrap_or_default();
    for (got, want) in text.lines().zip(expected.lines()) {
        assert_eq!(
            got, want,
            "rerun with NUVEC_UPDATE_SNAPSHOTS=1 after reviewing"
        );
    }
    assert_eq!(text.lines().count(), expected.lines().count());
}
