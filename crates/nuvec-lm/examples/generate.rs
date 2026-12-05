//! Generate text from a base model or a saved adapter.
//!
//! ```text
//! cargo run --release -p nuvec-lm --example generate -- --model MODEL_DIR \
//!     --adapter-path ADAPTER_DIR --prompt "Write a story"
//! ```
//!
//! `--prompt -` reads UTF-8 verbatim from standard input. A command-line prompt accepts
//! the escapes `\n` and `\t`. By default the example streams text and prints mlx-lm-style
//! throughput statistics. With `--raw-output`, stdout carries only the decoded response,
//! and stderr includes one `GENERATE` JSON record after successful completion.

use std::collections::HashSet;
use std::io::{Read, Write};
use std::path::PathBuf;
use std::str::FromStr;
use std::time::Instant;

use nuvec::io::json::{self, Json};
use nuvec_lm::chat::{self, ChatTemplate, RenderOptions};
use nuvec_lm::{
    GenerateOptions, KvQuant, StreamDecoder, TokenizerConfig, WiredLimit, generate, load,
};
use nuvec_nn::Module;

const HELP: &str = "\
Usage: generate [--model DIR_OR_CACHED_REPO] [--adapter-path DIR] [--prompt TEXT|-]

Generate greedily by default. Omit --adapter-path to use the base model.
  --adapter-path DIR          Load adapter_config.json and adapters.safetensors
  --raw-output                Stream exact text on stdout, emit GENERATE JSON on stderr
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
    adapter: Option<PathBuf>,
    prompt: String,
    system: Option<String>,
    prefill: Option<String>,
    template_args: RenderOptions,
    ignore_template: bool,
    raw: bool,
    generation: GenerateOptions,
}

impl Command {
    fn parse(mut args: impl Iterator<Item = String>) -> nuvec::Result<Option<Self>> {
        let mut cmd = Self {
            model: "mlx-community/Qwen3-8B-4bit".into(),
            adapter: None,
            prompt: "Hello".into(),
            system: None,
            prefill: None,
            template_args: RenderOptions::new(),
            ignore_template: false,
            raw: false,
            generation: GenerateOptions::default(),
        };
        let mut kv = KvQuant::default();
        let mut seen = HashSet::new();
        while let Some(flag) = args.next() {
            if !seen.insert(flag.clone()) {
                return Err(invalid(format!("duplicate option {flag}")));
            }
            let mut value = || {
                args.next()
                    .filter(|s| !s.starts_with("--") && s != "-h")
                    .ok_or_else(|| invalid(format!("{flag} needs a value")))
            };
            match flag.as_str() {
                "--help" | "-h" => return Ok(None),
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
                "--max-tokens" => cmd.generation.max_tokens = number(&flag, &value()?)?,
                "--temp" => cmd.generation.sampler.temperature = number(&flag, &value()?)?,
                "--top-p" => cmd.generation.sampler.top_p = number(&flag, &value()?)?,
                "--min-p" => cmd.generation.sampler.min_p = number(&flag, &value()?)?,
                "--top-k" => cmd.generation.sampler.top_k = number(&flag, &value()?)?,
                "--kv-bits" => kv.bits = number(&flag, &value()?)?,
                "--kv-group-size" => kv.group_size = number(&flag, &value()?)?,
                "--quantized-kv-start" => kv.start = number(&flag, &value()?)?,
                "--kv-rotate" => kv.rotate = true,
                _ => return Err(invalid(format!("unknown option {flag:?}; see --help"))),
            }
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

fn main() -> nuvec::Result<()> {
    let Some(cmd) = Command::parse(std::env::args().skip(1))? else {
        println!("{HELP}");
        return Ok(());
    };
    run(
        cmd,
        std::io::stdin().lock(),
        std::io::stdout().lock(),
        std::io::stderr().lock(),
    )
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
    let (mut model, tokenizer) = load(&cmd.model)?;
    if let Some(dir) = cmd.adapter {
        nuvec_lm::lora::load_adapters(dir, &mut model)?;
        model.train(false);
    }
    let template = if cmd.ignore_template {
        None
    } else {
        let config = TokenizerConfig::from_dir(nuvec_lm::resolve(&cmd.model)?)?;
        if config.templates.is_empty() {
            None
        } else {
            Some(ChatTemplate::from_config(&config)?)
        }
    };
    let ids = chat::prompt_ids(
        template.as_ref(),
        &tokenizer,
        &prompt,
        cmd.system.as_deref(),
        cmd.prefill.as_deref(),
        cmd.template_args,
    )?;

    if !cmd.raw {
        writeln!(out, "==========").map_err(io_error)?;
    }
    let _wired = WiredLimit::new();
    let start = Instant::now();
    let mut generation = generate(&model, &ids, cmd.generation)?;
    let first = generation.next().transpose()?;
    let prompt_seconds = start.elapsed().as_secs_f64();
    let decode_start = Instant::now();
    let mut decoder = StreamDecoder::default();
    let mut count = 0usize;
    for id in first.into_iter().map(Ok).chain(generation) {
        count += 1;
        write!(out, "{}", decoder.push(&tokenizer, id?)).map_err(io_error)?;
        out.flush().map_err(io_error)?;
    }
    write!(out, "{}", decoder.finish()).map_err(io_error)?;
    out.flush().map_err(io_error)?;
    let decode_seconds = decode_start.elapsed().as_secs_f64();
    let generation_seconds = start.elapsed().as_secs_f64();
    let peak = nuvec::metal::is_available().then(|| nuvec::memory::stats().peak);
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
        for (flags, message) in [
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
        let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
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
