//! Generate text from a base model or a saved adapter.
//!
//! ```text
//! cargo run --release -p nuvec --example generate -- --model MODEL_DIR \
//!     --adapter-path ADAPTER_DIR --prompt "Write a story"
//! ```
//!
//! `--prompt -` reads UTF-8 verbatim from standard input. A command-line prompt accepts
//! the escapes `\n` and `\t`. By default the example streams text and prints mlx-lm-style
//! throughput statistics. With `--raw-output`, stdout carries only the decoded response,
//! and stderr includes one `GENERATE` JSON record after successful completion.

use std::collections::HashSet;
use std::io::{IsTerminal, Read, Write};
use std::path::PathBuf;
use std::str::FromStr;
use std::time::Instant;

use nuvec::lm::chat::{self, RenderOptions};
use nuvec::lm::stop::{MAX_STOP_BYTES, MAX_STOP_STRINGS};
use nuvec::lm::{GenerateOptions, KvQuant, LocalModel, Readiness, Stop, inspect};
use nuvec::nn::Module;
use nuvec_io::json::{self, Json};

const HELP: &str = "\
Usage: generate [--model DIR_OR_CACHED_REPO] [--adapter-path DIR] [--prompt TEXT|-]

Generate greedily by default. Omit --adapter-path to use the base model.
  --device cpu|metal|cuda     Select the backend before loading weights
  --inspect                   Check local metadata, print JSON and exit (only with --model)
  --adapter-path DIR          Load adapter_config.json and adapters.safetensors
  --raw-output                Stream exact text on stdout, emit GENERATE JSON on stderr
  --stop TEXT                 Hide a literal stop string (repeatable, use --stop=--marker for flags)
  --max-tokens N              Maximum generated tokens (default 256)
  --temp N --top-p N --min-p N --top-k N
                              Sampling settings (default 0, greedy)
  --system-prompt TEXT --prefill-response TEXT
                              Chat messages for the checkpoint's template
  --chat-template-config JSON Pass a JSON object to that template
  --ignore-chat-template      Tokenize the prompt directly
  --kv-bits N                 Quantize the KV cache (2, 3, 4, 5, 6 or 8 bits)
  --kv-group-size N --quantized-kv-start N --kv-rotate
                              KV group size, start position and optional key rotation
  --help, -h                  Show this help";

fn invalid(message: impl Into<String>) -> nuvec::Error {
    nuvec::Error::InvalidArgument(message.into())
}

fn io_error(error: std::io::Error) -> nuvec::Error {
    nuvec::Error::Io(error.to_string())
}

fn number<T: FromStr>(flag: &str, value: &str) -> nuvec::Result<T> {
    value
        .parse()
        .map_err(|_| invalid(format!("{flag}: invalid number {value:?}")))
}

struct Command {
    model: String,
    device: Option<String>,
    inspect: bool,
    require_template: bool,
    adapter: Option<PathBuf>,
    prompt: String,
    system: Option<String>,
    prefill: Option<String>,
    template_args: RenderOptions,
    ignore_template: bool,
    raw: bool,
    stops: Vec<String>,
    generation: GenerateOptions,
}

impl Command {
    fn parse(mut args: impl Iterator<Item = String>) -> nuvec::Result<Option<Self>> {
        let mut cmd = Self {
            device: None,
            inspect: false,
            require_template: false,
            model: "mlx-community/Qwen3-8B-4bit".into(),
            adapter: None,
            prompt: "Hello".into(),
            system: None,
            prefill: None,
            template_args: RenderOptions::new(),
            ignore_template: false,
            raw: false,
            stops: Vec::new(),
            generation: GenerateOptions::default(),
        };
        let mut kv = KvQuant::default();
        let mut seen = HashSet::new();
        while let Some(flag) = args.next() {
            let inline_stop = flag.strip_prefix("--stop=");
            let flag = if inline_stop.is_some() {
                "--stop"
            } else {
                flag.as_str()
            };
            if !seen.insert(flag.to_owned()) && flag != "--stop" {
                return Err(invalid(format!("duplicate option {flag}")));
            }
            let mut value = || {
                args.next()
                    .filter(|s| !s.starts_with("--") && s != "-h")
                    .ok_or_else(|| invalid(format!("{flag} needs a value")))
            };
            match flag {
                "--help" | "-h" => return Ok(None),
                "--inspect" => cmd.inspect = true,
                "--stop" => {
                    let stop = match inline_stop {
                        Some(s) => s.to_owned(),
                        None => value()?,
                    };
                    if cmd.stops.len() == MAX_STOP_STRINGS {
                        return Err(invalid(format!("at most {MAX_STOP_STRINGS} --stop values")));
                    }
                    if stop.is_empty() || stop.len() > MAX_STOP_BYTES {
                        return Err(invalid(format!(
                            "--stop requires 1 to {MAX_STOP_BYTES} bytes"
                        )));
                    }
                    cmd.stops.push(stop);
                }
                "--device" => {
                    let name = value()?;
                    if !matches!(name.as_str(), "cpu" | "metal" | "cuda") {
                        return Err(invalid("--device expects cpu, metal or cuda"));
                    }
                    cmd.device = Some(name);
                }
                "--model" => cmd.model = value()?,
                "--adapter-path" => {
                    let path = value()?;
                    if path.is_empty() {
                        return Err(invalid("--adapter-path needs a directory"));
                    }
                    cmd.adapter = Some(path.into());
                }
                "--prompt" => cmd.prompt = value()?.replace("\\n", "\n").replace("\\t", "\t"),
                "--system-prompt" => cmd.system = Some(value()?),
                "--prefill-response" => cmd.prefill = Some(value()?),
                "--raw-output" => cmd.raw = true,
                "--ignore-chat-template" => cmd.ignore_template = true,
                "--chat-template-config" => {
                    let Json::Object(fields) = json::parse(value()?.as_bytes())? else {
                        return Err(invalid("--chat-template-config needs a JSON object"));
                    };
                    for (k, v) in fields {
                        cmd.template_args = cmd.template_args.arg(k, v);
                    }
                }
                "--max-tokens" => cmd.generation.max_tokens = number(flag, &value()?)?,
                "--temp" => cmd.generation.sampler.temperature = number(flag, &value()?)?,
                "--top-p" => cmd.generation.sampler.top_p = number(flag, &value()?)?,
                "--min-p" => cmd.generation.sampler.min_p = number(flag, &value()?)?,
                "--top-k" => cmd.generation.sampler.top_k = number(flag, &value()?)?,
                "--kv-bits" => kv.bits = number(flag, &value()?)?,
                "--kv-group-size" => kv.group_size = number(flag, &value()?)?,
                "--quantized-kv-start" => kv.start = number(flag, &value()?)?,
                "--kv-rotate" => kv.rotate = true,
                _ => return Err(invalid(format!("unknown option {flag:?}; see --help"))),
            }
        }
        if cmd.inspect
            && seen
                .iter()
                .any(|f| !matches!(f.as_str(), "--inspect" | "--model"))
        {
            return Err(invalid("--inspect accepts only --model"));
        }
        cmd.require_template = cmd.system.is_some()
            || cmd.prefill.is_some()
            || seen.contains("--chat-template-config");
        if cmd.ignore_template && cmd.require_template {
            return Err(invalid(
                "--ignore-chat-template conflicts with chat options",
            ));
        }
        if seen.contains("--kv-bits") {
            cmd.generation.kv_quant = Some(kv);
        } else if ["--kv-group-size", "--quantized-kv-start", "--kv-rotate"]
            .iter()
            .any(|&s| seen.contains(s))
        {
            return Err(invalid("KV cache options require --kv-bits"));
        }
        cmd.generation.validate()?;
        Ok(Some(cmd))
    }
}

fn main() -> nuvec::Result<std::process::ExitCode> {
    use std::process::ExitCode;
    let Some(cmd) = Command::parse(std::env::args().skip(1))? else {
        println!("{HELP}");
        return Ok(ExitCode::SUCCESS);
    };
    if cmd.inspect {
        let report = inspect(&cmd.model)?;
        writeln!(std::io::stdout().lock(), "{}", report.to_json()).map_err(io_error)?;
        return Ok(if report.text == Readiness::Ready {
            ExitCode::SUCCESS
        } else {
            ExitCode::from(2)
        });
    }
    let device = match cmd.device.as_deref() {
        Some(name) => nuvec::Device::from_backend(name)?,
        None => nuvec::default_stream().device,
    };
    if device.backend() == "metal"
        && !cmd.raw
        && std::io::stderr().is_terminal()
        && nuvec::metal::METALLIB_MODE == nuvec::metal::MetallibMode::RuntimeSource
    {
        eprintln!(
            "This build compiles Metal shaders on first GPU use. For faster startup, install the Metal toolchain and rebuild with NUVEC_REQUIRE_METALLIB=1."
        );
    }
    nuvec::with_stream(device, || {
        run(
            cmd,
            std::io::stdin().lock(),
            std::io::stdout().lock(),
            std::io::stderr().lock(),
        )
    })?;
    Ok(ExitCode::SUCCESS)
}

fn run(
    cmd: Command,
    mut input: impl Read,
    mut out: impl Write,
    mut stats: impl Write,
) -> nuvec::Result<()> {
    if let Some(dir) = &cmd.adapter
        && !dir.is_dir()
    {
        return Err(invalid(format!(
            "--adapter-path needs a saved adapter directory: {}",
            dir.display()
        )));
    }
    let mut prompt = cmd.prompt;
    if prompt == "-" {
        prompt.clear();
        input.read_to_string(&mut prompt).map_err(io_error)?;
    }
    let mut model = LocalModel::open(&cmd.model)?;
    if let Some(dir) = cmd.adapter {
        nuvec::lm::lora::load_adapters(dir, model.model_mut())?;
        model.model_mut().train(false);
    }
    let template = if cmd.ignore_template {
        None
    } else {
        model.template()?
    };
    if cmd.require_template && template.is_none() {
        return Err(invalid("chat options require a checkpoint template"));
    }
    let ids = chat::prompt_ids(
        template,
        model.tokenizer(),
        &prompt,
        cmd.system.as_deref(),
        cmd.prefill.as_deref(),
        cmd.template_args,
    )?;

    let mut generation = cmd.generation;
    generation.stop = Stop::strings(model.tokenizer(), cmd.stops)?;
    if !cmd.raw {
        writeln!(out, "==========").map_err(io_error)?;
    }
    let start = Instant::now();
    let mut stream = model.stream_ids(&ids, generation)?;
    for chunk in stream.by_ref() {
        write!(out, "{}", chunk?).map_err(io_error)?;
        out.flush().map_err(io_error)?;
    }
    out.flush().map_err(io_error)?;
    let count = stream.generated_tokens();
    let generation_seconds = start.elapsed().as_secs_f64();
    let prompt_seconds = stream
        .first_token_time()
        .map_or(generation_seconds, |d| d.as_secs_f64());
    let decode_seconds = (generation_seconds - prompt_seconds).max(f64::EPSILON);
    let peak = match nuvec::default_stream().device.backend() {
        "cuda" => nuvec::memory::cuda_stats().map(|stats| stats.peak_bytes),
        "metal" => Some(nuvec::memory::stats().peak),
        _ => None,
    };
    if cmd.raw {
        let peak_json = peak.map_or_else(|| "null".into(), |n| n.to_string());
        writeln!(
            stats,
            "GENERATE {{\"prompt_tokens\":{},\"generated_tokens\":{count},\"generation_seconds\":{generation_seconds},\"peak_allocator_bytes\":{peak_json}}}",
            ids.len()
        ).map_err(io_error)?;
    } else {
        writeln!(out, "\n==========").map_err(io_error)?;
        writeln!(
            out,
            "Prompt: {} tokens, {:.3} tokens-per-sec",
            ids.len(),
            ids.len() as f64 / prompt_seconds
        )
        .map_err(io_error)?;
        writeln!(
            out,
            "Generation: {count} tokens, {:.3} tokens-per-sec",
            count.saturating_sub(1) as f64 / decode_seconds
        )
        .map_err(io_error)?;
        if let Some(peak) = peak {
            writeln!(
                out,
                "Peak memory: {:.3} GB allocated (memory-mapped weights not included)",
                peak as f64 / 1e9
            )
            .map_err(io_error)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{fs, path::Path};

    fn parse(flags: &[&str]) -> nuvec::Result<Option<Command>> {
        Command::parse(flags.iter().map(|s| (*s).into()))
    }

    #[test]
    fn arguments_are_checked_before_loading() {
        assert!(parse(&["--help"]).unwrap().is_none());
        let long = "秘密".repeat(MAX_STOP_BYTES / 6 + 1);
        let err = parse(&["--stop", &long]).err().unwrap().to_string();
        assert!(err.contains("bytes") && !err.contains("秘密"));
        let mut flags = ["--stop", "x"].repeat(MAX_STOP_STRINGS);
        assert!(parse(&flags).is_ok());
        flags.extend(["--stop", "y"]);
        assert!(parse(&flags).is_err());
        for (flags, message) in [
            (vec!["--device", "auto"], "expects"),
            (vec!["--device", "cpu", "--device", "cuda"], "duplicate"),
            (vec!["--inspect", "--device", "cpu"], "only"),
            (vec!["--stop", ""], "bytes"),
            (vec!["--stop", "--raw-output"], "needs a value"),
            (vec!["--inspect", "--stop=--private"], "only"),
            (vec!["--inspect", "--raw-output"], "only"),
            (
                vec!["--ignore-chat-template", "--system-prompt", "abc"],
                "conflicts",
            ),
            (vec!["--adapter-path"], "needs a value"),
            (vec!["--adapter-path", "--raw-output"], "needs a value"),
            (vec!["--adapter-path", ""], "needs a directory"),
            (vec!["--adaptr-path", "saved"], "unknown option"),
            (
                vec!["--adapter-path", "a", "--adapter-path", "b"],
                "duplicate",
            ),
            (vec!["--max-tokens", "oops"], "--max-tokens"),
            (vec!["--temp", "NaN"], "finite"),
            (vec!["--kv-rotate"], "--kv-bits"),
        ] {
            let error = parse(&flags).err().unwrap().to_string();
            assert!(error.contains(message), "{error}");
        }
    }

    #[test]
    fn raw_generation_matches_saved_reference_and_preserves_whitespace() {
        // The independent mlx-lm reference logits for input [3] select token 27
        // on the base, and token 77 on the adapter with dropout disabled.
        let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("../nuvec-lm/tests/fixtures");
        let checkpoint = fixtures.join("qwen3_f32");
        let saved = fixtures.join("adapters_qwen3");
        let dir = std::env::temp_dir().join(format!("nuvec-generate-test-{}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        for file in ["config.json", "model.safetensors"] {
            fs::copy(checkpoint.join(file), dir.join(file)).unwrap();
        }
        fs::write(
            dir.join("tokenizer.json"),
            r#"{"pre_tokenizer":{"type":"ByteLevel"},"model":{"type":"BPE","vocab":{"a":3,"b":27,"Ċ":77},"merges":[]}}"#,
        )
        .unwrap();
        nuvec::with_stream(nuvec::Device::cpu(), || {
            let cli = |adapter: Option<&Path>, raw: bool| {
                let mut flags = vec![
                    "--model",
                    dir.to_str().unwrap(),
                    "--prompt",
                    "-",
                    "--max-tokens",
                    "1",
                ];
                if let Some(adapter) = adapter {
                    flags.extend(["--adapter-path", adapter.to_str().unwrap()]);
                }
                if raw {
                    flags.push("--raw-output");
                }
                let cmd = parse(&flags).unwrap().unwrap();
                let (mut text, mut stats) = (Vec::new(), Vec::new());
                let result = run(cmd, "a".as_bytes(), &mut text, &mut stats);
                (
                    result,
                    String::from_utf8(text).unwrap(),
                    String::from_utf8(stats).unwrap(),
                )
            };
            for (adapter, expected) in [(None, "b"), (Some(saved.as_path()), "\n")] {
                let (result, text, stats) = cli(adapter, true);
                result.unwrap();
                assert_eq!(text, expected);
                let stats =
                    json::parse(stats.strip_prefix("GENERATE ").unwrap().as_bytes()).unwrap();
                assert_eq!(stats.get("prompt_tokens").and_then(Json::as_i64), Some(1));
                assert_eq!(
                    stats.get("generated_tokens").and_then(Json::as_i64),
                    Some(1)
                );
                assert!(stats.get("generation_seconds").unwrap().as_f64().unwrap() > 0.0);
            }
            let cmd = parse(&[
                "--model",
                dir.to_str().unwrap(),
                "--prompt",
                "a",
                "--max-tokens",
                "1",
                "--raw-output",
                "--stop=--private",
                "--stop",
                "b",
            ])
            .unwrap()
            .unwrap();
            let (mut text, mut stats) = (Vec::new(), Vec::new());
            run(cmd, std::io::empty(), &mut text, &mut stats).unwrap();
            assert!(text.is_empty());
            let stats = String::from_utf8(stats).unwrap();
            assert!(!stats.contains("private"));
            let report = json::parse(stats.strip_prefix("GENERATE ").unwrap().as_bytes()).unwrap();
            assert_eq!(
                report.get("generated_tokens").and_then(Json::as_i64),
                Some(1)
            );
            // A closed output pipe must not produce success metrics.
            let cmd = parse(&[
                "--model",
                dir.to_str().unwrap(),
                "--prompt",
                "a",
                "--max-tokens",
                "1",
                "--raw-output",
            ])
            .unwrap()
            .unwrap();
            let mut stats = Vec::new();
            let mut closed = [0u8; 0];
            let failure = run(cmd, std::io::empty(), closed.as_mut_slice(), &mut stats);
            assert!(matches!(failure, Err(nuvec::Error::Io(_))));
            assert!(stats.is_empty());
            let (result, text, stats) = cli(None, false);
            result.unwrap();
            assert!(text.starts_with("==========\nb\n==========\nPrompt: 1 tokens, "));
            assert!(stats.is_empty());
            let (result, text, stats) = cli(Some(&dir), true);
            assert!(
                result
                    .unwrap_err()
                    .to_string()
                    .contains("adapter_config.json")
            );
            assert!(text.is_empty() && stats.is_empty());
        });
        fs::remove_dir_all(dir).unwrap();
    }
}
