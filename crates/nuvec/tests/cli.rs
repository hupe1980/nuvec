//! The `nuvec` command, run as a program on a tiny checkpoint.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

use nuvec::io::json::{self, Json};

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../nuvec-lm/tests/fixtures")
}

/// A directory that goes with its test.
struct Dir(PathBuf);

impl Dir {
    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// The `qwen3_f32` fixture with a tokenizer that knows the prompt and both answers.
fn checkpoint(name: &str) -> Dir {
    let name = format!("nuvec-cli-{name}-{}", std::process::id());
    let dir = Dir(std::env::temp_dir().join(name));
    std::fs::create_dir(dir.path()).unwrap();
    for file in ["config.json", "model.safetensors"] {
        std::fs::copy(
            fixtures().join("qwen3_f32").join(file),
            dir.path().join(file),
        )
        .unwrap();
    }
    std::fs::write(
        dir.path().join("tokenizer.json"),
        r#"{"pre_tokenizer":{"type":"ByteLevel"},"model":{"type":"BPE","vocab":{"a":3,"b":27,"Ċ":77},"merges":[]}}"#,
    )
    .unwrap();
    dir
}

fn nuvec(args: &[&str], input: &str) -> Output {
    let mut child = Command::new(env!("CARGO_BIN_EXE_nuvec"))
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(input.as_bytes())
        .unwrap();
    child.wait_with_output().unwrap()
}

/// mlx-lm's logits for the input `a` select `b` on the base model and a newline with the
/// adapter.
#[test]
fn generates_from_a_base_model_and_an_adapter() {
    let dir = checkpoint("generate");
    let model = dir.path().to_str().unwrap();
    let adapter = fixtures().join("adapters_qwen3");
    let base = [
        "generate",
        model,
        "-",
        "--max-tokens",
        "1",
        "--device",
        "cpu",
        "--json",
    ];
    let adapted = [&base[..], &["--adapter-path", adapter.to_str().unwrap()]].concat();
    let stopped = [&base[..], &["--stop=--never", "--stop", "b"]].concat();
    for (args, text, reason) in [
        (&base[..], "b", "length"),
        (&adapted, "\n", "length"),
        (&stopped, "", "stop"),
    ] {
        let out = nuvec(args, "a");
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        let record = json::parse(&out.stdout).unwrap();
        let field = |name| record.get(name).and_then(Json::as_str);
        assert_eq!(
            (field("text"), field("finish_reason")),
            (Some(text), Some(reason))
        );
        assert_eq!(record.get("prompt_tokens").and_then(Json::as_i64), Some(1));
        assert_eq!(
            record.get("generation_tokens").and_then(Json::as_i64),
            Some(1)
        );
    }
    let out = nuvec(
        &[
            "generate",
            model,
            "a",
            "--max-tokens",
            "1",
            "--device",
            "cpu",
        ],
        "",
    );
    assert_eq!(out.stdout, b"b\n");
}

#[test]
fn inspect_reports_in_plain_lines() {
    let dir = checkpoint("inspect");
    let model = dir.path().to_str().unwrap();
    let out = nuvec(&["inspect", model], "");
    let text = String::from_utf8(out.stdout).unwrap();
    assert!(text.contains("  text          ready\n"), "{text}");
    assert!(text.contains("  family        qwen3\n"), "{text}");
    std::fs::remove_file(dir.path().join("tokenizer.json")).unwrap();
    let out = nuvec(&["inspect", model], "");
    let text = String::from_utf8(out.stdout).unwrap();
    assert_eq!(out.status.code(), Some(2));
    assert!(text.contains("tokenizer.json: missing: "), "{text}");
}

#[test]
fn chat_options_need_a_template() {
    let dir = checkpoint("chat");
    let model = dir.path().to_str().unwrap();
    let args = ["run", model, "a", "--system-prompt", "b", "--device", "cpu"];
    let out = nuvec(&args, "");
    assert_eq!(out.status.code(), Some(1));
    let text = String::from_utf8(out.stderr).unwrap();
    assert!(text.contains("no chat template"), "{text}");
}
