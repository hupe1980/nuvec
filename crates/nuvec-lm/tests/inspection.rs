//! Local checkpoint selection, structural validation and byte accounting.
#[path = "common/checkpoint.rs"]
mod checkpoint;
use checkpoint::Fixture;
use nuvec_lm::{Readiness, inspect};
use std::fs;

#[test]
fn local_report() {
    let d = Fixture::new("inspect");
    let file = d.0.join("model.safetensors");
    let expected = nuvec::io::safetensors_footprint(&file).unwrap();
    fs::write(d.0.join("adapter.safetensors"), b"ignore").unwrap();
    let r = inspect(d.path()).unwrap();
    assert_eq!(r.text, Readiness::Ready, "{:?}", r.issues);
    assert_eq!((r.mapped, r.copied), (expected.mapped, expected.copied));
    assert_eq!(r.files.len(), 1);
    assert!(nuvec::io::json::parse(r.to_json().as_bytes()).is_ok());
    fs::remove_file(d.0.join("tokenizer.json")).unwrap();
    let r = inspect(d.path()).unwrap();
    assert_eq!(r.text, Readiness::Missing);
    assert_eq!(r.model, Readiness::Ready);
    fs::copy(&file, d.0.join("model2.safetensors")).unwrap();
    assert_eq!(inspect(d.path()).unwrap().model, Readiness::Invalid);
}
#[test]
fn malformed() {
    let d = Fixture::new("broken");
    let idx = d.0.join("model.safetensors.index.json");
    for map in [
        r#"{"x":"../weights"}"#,
        r#"{"x":"model.safetensors","x":"model.safetensors"}"#,
        r#"{"x":"model.safetensors"}"#,
    ] {
        fs::write(&idx, format!(r#"{{"weight_map":{map}}}"#)).unwrap();
        assert_eq!(inspect(d.path()).unwrap().model, Readiness::Invalid);
    }
    fs::remove_file(idx).unwrap();
    fs::write(d.0.join("model.safetensors"), u64::MAX.to_le_bytes()).unwrap();
    assert_eq!(inspect(d.path()).unwrap().model, Readiness::Invalid);
}

#[test]
fn cache_selection_with_tied_times() {
    let d = Fixture::new("cached-inspection");
    let repo = d.0.join("models--author--test");
    let snapshots = repo.join("snapshots");
    for rev in ["a", "b"] {
        let dir = snapshots.join(rev);
        fs::create_dir_all(&dir).unwrap();
        fs::copy(d.0.join("config.json"), dir.join("config.json")).unwrap();
    }
    let a = snapshots.join("a");
    let b = snapshots.join("b");
    for name in ["model.safetensors", "tokenizer.json"] {
        fs::copy(d.0.join(name), a.join(name)).unwrap();
    }
    fs::create_dir(repo.join("refs")).unwrap();
    let main = repo.join("refs/main");
    fs::write(&main, "b").unwrap();
    for dir in [&a, &b] {
        fs::File::open(dir)
            .unwrap()
            .set_modified(std::time::UNIX_EPOCH + std::time::Duration::from_secs(12345))
            .unwrap();
    }
    // Exercise the real resolver in a child so tests never mutate global environment.
    let child = |expected: &str| {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .env("HF_HUB_CACHE", &d.0)
            .env("NUVEC_EXPECT_SELECTION", expected)
            .args(["--exact", "cache_child"])
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stdout)
        );
    };
    child("b");
    fs::write(&main, "stale").unwrap();
    child("a");
    fs::write(&main, "../a").unwrap();
    child("invalid");
}
#[test]
fn cache_child() {
    let Ok(expected) = std::env::var("NUVEC_EXPECT_SELECTION") else {
        return;
    };
    let report = inspect("author/test").unwrap();
    if expected == "invalid" {
        assert_eq!(report.model, Readiness::Invalid);
        return;
    }
    assert_eq!(report.revision.as_deref(), Some(expected.as_str()));
    assert_eq!(
        report.text,
        if expected == "a" {
            Readiness::Ready
        } else {
            Readiness::Missing
        }
    );
}
#[cfg(unix)]
#[test]
fn blob_links_and_limits() {
    use std::os::unix::fs::symlink;
    let d = Fixture::new("snapshot");
    let repo = d.0.join("models--author--name");
    let root = repo.join("snapshots/abc");
    fs::create_dir_all(&root).unwrap();
    fs::create_dir(repo.join("blobs")).unwrap();
    for file in ["config.json", "model.safetensors", "tokenizer.json"] {
        let blob = repo.join("blobs").join(file);
        fs::copy(d.0.join(file), &blob).unwrap();
        symlink(blob, root.join(file)).unwrap();
    }
    let check = || inspect(root.to_str().unwrap()).unwrap();
    assert_eq!(check().text, Readiness::Ready);
    let global = d.0.join("blobs/ab").join("ab".repeat(32));
    fs::create_dir_all(global.parent().unwrap()).unwrap();
    let local = repo.join("blobs/model.safetensors");
    fs::rename(&local, &global).unwrap();
    symlink(&global, &local).unwrap();
    assert_eq!(check().text, Readiness::Ready);
    fs::remove_file(root.join("model.safetensors")).unwrap();
    symlink(
        d.0.join("model.safetensors"),
        root.join("model.safetensors"),
    )
    .unwrap();
    assert_eq!(check().model, Readiness::Invalid);
    let file = fs::File::options()
        .append(true)
        .open(root.join("config.json"))
        .unwrap();
    file.set_len((4 << 20) + 1).unwrap();
    assert!(check().issues.iter().any(|i| i.cause.contains("4194304")));
}

#[test]
fn filtered_shards() {
    let d = Fixture::new("filtered");
    let original = d.0.join("model.safetensors");
    fs::remove_file(original).unwrap();
    let mut expected = (0, 0);
    for (file, key) in [
        ("model-a.safetensors", "x"),
        ("model-b.safetensors", "visual.x"),
    ] {
        let path = d.0.join(file);
        let mut header =
            format!(r#"{{"{key}":{{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}}}"#);
        if key == "x" {
            while header.len() % 4 != 1 {
                header.push(' ');
            }
        }
        let mut buf = (header.len() as u64).to_le_bytes().to_vec();
        buf.extend(header.bytes());
        buf.extend([0; 4]);
        fs::write(&path, buf).unwrap();
        let fp = nuvec::io::safetensors_footprint_filtered(&path, |k| k == "x").unwrap();
        let loaded = nuvec::io::load_safetensors_filtered(&path, |k| k == "x").unwrap();
        assert_eq!(loaded.tensors.len(), usize::from(key == "x"));
        expected.0 += fp.mapped;
        expected.1 += fp.copied;
    }
    assert_eq!(inspect(d.path()).unwrap().model, Readiness::Unknown);
    fs::write(
        d.0.join("model.safetensors.index.json"),
        r#"{"weight_map":{"x":"model-a.safetensors","visual.x":"model-b.safetensors"}}"#,
    )
    .unwrap();
    let r = inspect(d.path()).unwrap();
    assert_eq!(r.text, Readiness::Ready);
    assert_eq!((r.mapped, r.copied), expected);
    assert_eq!(r.bytes, 4);
    fs::remove_file(d.0.join("model-b.safetensors")).unwrap();
    let r = inspect(d.path()).unwrap();
    assert_eq!(r.model, Readiness::Missing);
    assert_eq!(r.issues[0].file, "model-b.safetensors");
}
#[test]
fn bounded_config() {
    let d = Fixture::new("too-many-layers");
    let config = d.0.join("config.json");
    let original = fs::read_to_string(&config).unwrap();
    fs::write(
        &config,
        original.replace(
            "\"num_hidden_layers\": 2",
            "\"num_hidden_layers\": 9223372036854775807",
        ),
    )
    .unwrap();
    assert_eq!(inspect(d.path()).unwrap().model, Readiness::Invalid);
    fs::write(&config, original.replace("qwen3", "future-model")).unwrap();
    assert_eq!(inspect(d.path()).unwrap().model, Readiness::Unsupported);
}

#[test]
fn normal_load_skips_inspection_index() {
    let d = Fixture::new("ordinary");
    fs::write(d.0.join("model.safetensors.index.json"), "{broken").unwrap();
    assert_eq!(inspect(d.path()).unwrap().model, Readiness::Invalid);
    nuvec::with_stream(nuvec::Device::cpu(), || nuvec_lm::load(d.path()).unwrap());
}

#[test]
fn duplicate_header_fields() {
    let d = Fixture::new("duplicate");
    for header in [
        r#"{"norm.weight":{"dtype":"BF16","shape":[0],"data_offsets":[0,0]},"norm.weight":{"dtype":"BF16","shape":[0],"data_offsets":[0,0]}}"#,
        r#"{"__metadata__":null,"__metadata__":null}"#,
        r#"{"__metadata__":{"x":"x","x":"y"}}"#,
        r#"{"x":{"dtype":"F32","dtype":"F32","shape":[0],"data_offsets":[0,0]}}"#,
    ] {
        let mut buf = (header.len() as u64).to_le_bytes().to_vec();
        buf.extend(header.bytes());
        fs::write(d.0.join("model.safetensors"), buf).unwrap();
        let r = inspect(d.path()).unwrap();
        assert!(r.issues.iter().any(|i| i.cause.contains("duplicate")));
    }
}
