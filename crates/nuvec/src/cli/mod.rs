//! The `nuvec` command: run, generate, pull, inspect, bench, lora and doctor for local
//! language models, and transcribe for speech. No server: for an OpenAI- or Anthropic-compatible endpoint, use mrun.
//!
//! `main` takes the arguments after the program name and returns the exit code, so
//! other front ends (the Python wheel's console script) run the same command.

use std::io::{BufRead, IsTerminal, Write};
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use nuvec::io::json::{Json, quote};
use nuvec::lm::{GenerateOptions, LocalModel, Penalties, Prompt, Sampler, hub};
use nuvec::{self, Error, Result};

mod lora;

const HELP: &str = "\
nuvec: run local language models

Usage:
  nuvec run <model> [prompt]        Chat (interactive without a prompt)
  nuvec generate <model> <prompt>   Generate from a raw prompt
  nuvec pull <model>                Download a model into the Hugging Face cache
  nuvec inspect <model>             Check a checkpoint without loading weights
  nuvec bench <model> [-p N] [-g N] [-n N]
                                    Prompt and generation speed (mlx_lm.benchmark's flags)
  nuvec lora --model <model> --data <dir> --train
                                    Fine-tune an adapter (mlx_lm.lora's flags; --help)
  nuvec transcribe <recording.wav> [model] [--language CODE]
                                    Speech to text with Parakeet-TDT (default) or Whisper
  nuvec doctor                      Version, devices and backends

<model> is a Hub id (mlx-community/Qwen3-0.6B-4bit) or a local directory.

Options:
  --max-tokens N   Tokens to generate (default 512)
  --temp X --top-p X --top-k N --min-p X --seed N
                   Sampling (default: greedy)
  --xtc-probability X --xtc-threshold X
                   Exclude top choices (XTC)
  --repetition-penalty X --presence-penalty X --frequency-penalty X
                   Penalties over the last 20 tokens
  --language CODE  The spoken language for Whisper, such as de (default: detected)
  --revision REV   Branch, tag or commit for Hub ids (default main)
  --json           Machine-readable output
  -h, --help       Show this help
  -V, --version    Show the version";

/// Runs the command line `args` (without the program name) and returns the exit code.
pub fn main(args: impl IntoIterator<Item = String>) -> u8 {
    let args: Vec<String> = args.into_iter().collect();
    let result = match args.split_first() {
        // `mlx_lm.lora`'s own flags, parsed by the subcommand.
        Some((command, rest)) if command == "lora" => lora::run(rest.to_vec(), &|model| {
            Cli {
                command: "lora".into(),
                positional: vec![model.into()],
                ..Cli::default()
            }
            .pull()
        }),
        _ => Cli::parse(args).and_then(|cli| cli.run()),
    };
    match result {
        Ok(()) => 0,
        Err(e) => {
            let _ = writeln!(std::io::stderr(), "nuvec: {e}");
            1
        }
    }
}

#[derive(Debug, Default)]
struct Cli {
    command: String,
    positional: Vec<String>,
    json: bool,
    revision: Option<String>,
    language: Option<String>,
    max_tokens: Option<usize>,
    temp: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<usize>,
    min_p: Option<f32>,
    seed: Option<u64>,
    xtc_probability: Option<f32>,
    xtc_threshold: Option<f32>,
    repetition_penalty: Option<f32>,
    presence_penalty: Option<f32>,
    frequency_penalty: Option<f32>,
    prompt_tokens: usize,
    generation_tokens: usize,
    trials: usize,
}

fn invalid(message: impl Into<String>) -> Error {
    Error::InvalidArgument(message.into())
}

fn number<T: std::str::FromStr>(flag: &str, value: Option<String>) -> Result<T> {
    let value = value.ok_or_else(|| invalid(format!("{flag} needs a value")))?;
    value
        .parse()
        .map_err(|_| invalid(format!("{flag}: not a number: {value:?}")))
}

impl Cli {
    fn parse(args: impl IntoIterator<Item = String>) -> Result<Self> {
        let mut cli = Cli {
            prompt_tokens: 512,
            generation_tokens: 128,
            trials: 3,
            ..Cli::default()
        };
        let mut args = args.into_iter();
        while let Some(arg) = args.next() {
            match arg.as_str() {
                "-h" | "--help" => cli.command = "help".into(),
                "-V" | "--version" => cli.command = "version".into(),
                "--json" => cli.json = true,
                "--revision" => {
                    cli.revision = Some(
                        args.next()
                            .ok_or_else(|| invalid("--revision needs a value"))?,
                    )
                }
                "--language" => {
                    cli.language = Some(
                        args.next()
                            .ok_or_else(|| invalid("--language needs a value"))?,
                    )
                }
                "--max-tokens" => cli.max_tokens = Some(number(&arg, args.next())?),
                "--temp" => cli.temp = Some(number(&arg, args.next())?),
                "--top-p" => cli.top_p = Some(number(&arg, args.next())?),
                "--top-k" => cli.top_k = Some(number(&arg, args.next())?),
                "--min-p" => cli.min_p = Some(number(&arg, args.next())?),
                "--seed" => cli.seed = Some(number(&arg, args.next())?),
                "--xtc-probability" => cli.xtc_probability = Some(number(&arg, args.next())?),
                "--xtc-threshold" => cli.xtc_threshold = Some(number(&arg, args.next())?),
                "--repetition-penalty" => {
                    cli.repetition_penalty = Some(number(&arg, args.next())?);
                }
                "--presence-penalty" => cli.presence_penalty = Some(number(&arg, args.next())?),
                "--frequency-penalty" => cli.frequency_penalty = Some(number(&arg, args.next())?),
                "-p" | "--prompt-tokens" => cli.prompt_tokens = number(&arg, args.next())?,
                "-g" | "--generation-tokens" => cli.generation_tokens = number(&arg, args.next())?,
                "-n" | "--num-trials" => cli.trials = number(&arg, args.next())?,
                flag if flag.starts_with('-') && flag.len() > 1 => {
                    return Err(invalid(format!(
                        "unknown option {flag}; see `nuvec --help`"
                    )));
                }
                _ if cli.command.is_empty() => cli.command = arg,
                _ => cli.positional.push(arg),
            }
        }
        Ok(cli)
    }

    fn run(&self) -> Result<()> {
        match self.command.as_str() {
            "" | "help" => {
                println!("{HELP}");
                Ok(())
            }
            "version" => {
                println!("nuvec {}", env!("CARGO_PKG_VERSION"));
                Ok(())
            }
            "run" | "chat" => self.chat(),
            "generate" => self.generate(),
            "pull" => self.pull().map(|_| ()),
            "inspect" => self.inspect(),
            "bench" => self.bench(),
            "doctor" => self.doctor(),
            "transcribe" => self.transcribe(),
            other => Err(invalid(format!(
                "unknown command {other:?}; commands: run, generate, pull, inspect, bench, lora, transcribe, doctor"
            ))),
        }
    }

    /// The text of a WAV file; with `--json`, also each word with its start and end in seconds.
    fn transcribe(&self) -> Result<()> {
        use nuvec::speech::{self, Transcriber};
        let recording = self
            .positional
            .first()
            .ok_or_else(|| invalid("`nuvec transcribe` needs a recording: a WAV file"))?;
        // Read the recording first: a wrong path should not cost a download.
        let samples = speech::read_wav(recording)?;
        let name = self
            .positional
            .get(1)
            .map_or("mlx-community/parakeet-tdt-0.6b-v3", String::as_str);
        let dir = match Path::new(name).is_dir() {
            true => name.into(),
            false => hub::download(name, &self.options())?,
        };
        if std::io::stderr().is_terminal() && !self.json {
            eprint!("\r\x1b[2K");
        }
        let model = Transcriber::open(dir)?;
        let model = match &self.language {
            Some(code) => model.language(code)?,
            None => model,
        };
        let transcript = model.transcribe(&samples)?;
        if !self.json {
            println!("{}", transcript.text);
            return Ok(());
        }
        let timed = |text: &str, start: f32, end: f32| {
            format!(
                "{{\"text\":{},\"start\":{start:.2},\"end\":{end:.2}}}",
                quote(text)
            )
        };
        let segments: Vec<String> = transcript
            .segments
            .iter()
            .map(|s| timed(&s.text, s.start, s.end))
            .collect();
        let words: Vec<String> = transcript
            .words
            .iter()
            .map(|w| timed(&w.text, w.start, w.end))
            .collect();
        println!(
            "{{\"text\":{},\"language\":{},\"segments\":[{}],\"words\":[{}]}}",
            quote(&transcript.text),
            transcript.language.as_deref().map_or("null".into(), quote),
            segments.join(","),
            words.join(",")
        );
        Ok(())
    }

    fn model_arg(&self) -> Result<&str> {
        self.positional.first().map(String::as_str).ok_or_else(|| {
            invalid(format!(
                "`nuvec {}` needs a model: a Hub id or a directory",
                self.command
            ))
        })
    }

    fn options(&self) -> hub::Options {
        let mut options = hub::Options::default();
        if let Some(r) = &self.revision {
            options.revision.clone_from(r);
        }
        if std::io::stderr().is_terminal() && !self.json {
            let started = Instant::now();
            options.progress = Some(Arc::new(move |p: &hub::Progress<'_>| {
                let pct = if p.total == 0 {
                    100.0
                } else {
                    p.done as f64 * 100.0 / p.total as f64
                };
                let secs = started.elapsed().as_secs_f64().max(1e-3);
                let mbps = p.done as f64 / secs / 1e6;
                eprint!(
                    "\r\x1b[2Kpulling {:5.1}%  {:.2} / {:.2} GB  {mbps:.0} MB/s  {}",
                    pct,
                    p.done as f64 / 1e9,
                    p.total as f64 / 1e9,
                    p.file
                );
            }));
        }
        options
    }

    /// The model directory: local, or downloaded.
    fn pull(&self) -> Result<std::path::PathBuf> {
        let model = self.model_arg()?;
        if Path::new(model).is_dir() {
            return Ok(model.into());
        }
        let dir = hub::download(model, &self.options())?;
        if std::io::stderr().is_terminal() && !self.json {
            eprintln!("\r\x1b[2K{model} ready");
        }
        if self.command == "pull" {
            if self.json {
                println!(
                    "{{\"model\":{},\"path\":{}}}",
                    quote(model),
                    quote(&dir.to_string_lossy())
                );
            } else {
                println!("{}", dir.display());
            }
        }
        Ok(dir)
    }

    fn load(&self) -> Result<LocalModel> {
        let dir = self.pull()?;
        LocalModel::open(&dir.to_string_lossy())
    }

    fn generation(&self, model: &LocalModel) -> GenerateOptions {
        let mut sampler = Sampler::default();
        if let Some(t) = self.temp {
            sampler.temperature = t;
        }
        if let Some(p) = self.top_p {
            sampler.top_p = p;
        }
        if let Some(k) = self.top_k {
            sampler.top_k = k;
        }
        if let Some(m) = self.min_p {
            sampler.min_p = m;
        }
        if let Some(p) = self.xtc_probability {
            sampler.xtc_probability = p;
            // As mlx_lm.generate: XTC never removes the newline or end-of-sequence tokens.
            sampler.xtc_special_tokens = model.tokenizer().encode("\n");
            sampler
                .xtc_special_tokens
                .extend(&model.model().config.eos_token_ids);
        }
        if let Some(t) = self.xtc_threshold {
            sampler.xtc_threshold = t;
        }
        let mut penalties = Penalties::default();
        if let Some(p) = self.repetition_penalty {
            penalties.repetition_penalty = p;
        }
        if let Some(p) = self.presence_penalty {
            penalties.presence_penalty = p;
        }
        if let Some(p) = self.frequency_penalty {
            penalties.frequency_penalty = p;
        }
        GenerateOptions {
            max_tokens: self.max_tokens.unwrap_or(512),
            sampler,
            penalties,
            seed: self.seed,
            ..Default::default()
        }
    }

    fn prompt_arg(&self) -> Option<String> {
        (self.positional.len() > 1).then(|| self.positional[1..].join(" "))
    }

    fn generate(&self) -> Result<()> {
        let prompt = self
            .prompt_arg()
            .ok_or_else(|| invalid("`nuvec generate` needs a prompt"))?;
        let model = self.load()?;
        self.stream(&model, Prompt::Raw(&prompt))
    }

    fn chat(&self) -> Result<()> {
        let model = self.load()?;
        if let Some(prompt) = self.prompt_arg() {
            return self.stream(&model, chat_prompt(&model, &prompt));
        }
        let template = model.template()?;
        let mut history: Vec<Json> = Vec::new();
        let stdin = std::io::stdin();
        let interactive = stdin.is_terminal();
        if interactive {
            eprintln!("Type a message; /clear starts over, /bye or Ctrl-D exits.");
        }
        loop {
            if interactive {
                eprint!(">>> ");
                let _ = std::io::stderr().flush();
            }
            let mut line = String::new();
            if stdin
                .lock()
                .read_line(&mut line)
                .map_err(|e| Error::Io(e.to_string()))?
                == 0
            {
                break;
            }
            let line = line.trim_end_matches(['\n', '\r']);
            match line.trim() {
                "" => continue,
                "/bye" | "/exit" => break,
                "/clear" => {
                    history.clear();
                    continue;
                }
                _ => {}
            }
            history.push(message("user", line));
            let ids = match template {
                Some(t) => t.encode(
                    model.tokenizer(),
                    &history,
                    &nuvec::lm::chat::mlx_lm_options(
                        model.tokenizer(),
                        nuvec::lm::RenderOptions::new().generation_prompt(true),
                    ),
                )?,
                None => model.tokenizer().encode(line),
            };
            let reply = self.print_stream(model.stream_ids(&ids, self.generation(&model))?)?;
            history.push(message("assistant", &reply));
        }
        Ok(())
    }

    fn stream(&self, model: &LocalModel, prompt: Prompt<'_>) -> Result<()> {
        let generation = model.stream_text(prompt, self.generation(model))?;
        self.print_stream(generation).map(|_| ())
    }

    /// Prints fragments as they arrive (or one JSON record) and returns the text.
    fn print_stream(&self, mut generation: nuvec::lm::TextGeneration<'_>) -> Result<String> {
        let mut text = String::new();
        let mut out = std::io::stdout().lock();
        let terminal = out.is_terminal();
        for part in generation.by_ref() {
            let part = part?;
            if !self.json {
                let shown = if terminal {
                    printable(&part)
                } else {
                    part.as_str().into()
                };
                let _ = out.write_all(shown.as_bytes());
                let _ = out.flush();
            }
            text.push_str(&part);
        }
        let tokens = generation.generated_tokens();
        let prompt_tps = generation.prompt_tps();
        let gen_tps = generation.generation_tps();
        let peak = nuvec::memory::peak_memory() as f64 / 1e9;
        let reason = generation
            .finish_reason()
            .map_or("unknown".to_owned(), |r| format!("{r:?}").to_lowercase());
        if self.json {
            println!(
                "{{\"text\":{},\"prompt_tokens\":{},\"generation_tokens\":{tokens},\"prompt_tps\":{prompt_tps:.3},\"generation_tps\":{gen_tps:.3},\"peak_memory_gb\":{peak:.3},\"finish_reason\":{}}}",
                quote(&text),
                generation.prompt_tokens(),
                quote(&reason)
            );
        } else {
            let _ = writeln!(out);
            if std::io::stderr().is_terminal() {
                eprintln!(
                    "\x1b[2m{} prompt tokens at {prompt_tps:.1} tok/s, {tokens} tokens at {gen_tps:.1} tok/s, peak {peak:.2} GB\x1b[0m",
                    generation.prompt_tokens()
                );
            }
        }
        Ok(text)
    }

    fn inspect(&self) -> Result<()> {
        let model = self.model_arg()?;
        let report = nuvec::lm::inspect(model)?;
        if self.json {
            println!("{}", report.to_json());
        } else {
            println!("{report:#?}");
        }
        Ok(())
    }

    fn bench(&self) -> Result<()> {
        let model = self.load()?;
        let vocab = model.tokenizer().vocab_size().max(2) as u32;
        // Deterministic token ids spread over the vocabulary (mlx_lm.benchmark uses random ones).
        let ids: Vec<u32> = (0..self.prompt_tokens as u64)
            .map(|i| ((i.wrapping_mul(2_654_435_761) >> 7) % u64::from(vocab)) as u32)
            .collect();
        let options = || GenerateOptions {
            max_tokens: self.generation_tokens,
            ignore_eos: true,
            ..Default::default()
        };
        // Warm-up: compiles kernels.
        for part in model.stream_ids(
            &ids[..ids.len().min(16)],
            GenerateOptions {
                max_tokens: 4,
                ignore_eos: true,
                ..Default::default()
            },
        )? {
            part?;
        }
        let (mut prompt_tps, mut gen_tps, mut peak) = (Vec::new(), Vec::new(), 0f64);
        for trial in 0..self.trials.max(1) {
            nuvec::memory::reset_peak_memory();
            let mut generation = model.stream_ids(&ids, options())?;
            for part in generation.by_ref() {
                part?;
            }
            let (p, g) = (generation.prompt_tps(), generation.generation_tps());
            let m = nuvec::memory::peak_memory() as f64 / 1e9;
            if !self.json {
                println!(
                    "Trial {}:  prompt_tps={p:.3}, generation_tps={g:.3}, peak_memory={m:.3}",
                    trial + 1
                );
            }
            prompt_tps.push(p);
            gen_tps.push(g);
            peak = peak.max(m);
        }
        let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
        if self.json {
            println!(
                "{{\"model\":{},\"prompt_tokens\":{},\"generation_tokens\":{},\"trials\":{},\"prompt_tps\":{:.3},\"generation_tps\":{:.3},\"peak_memory_gb\":{peak:.3}}}",
                quote(self.model_arg()?),
                self.prompt_tokens,
                self.generation_tokens,
                prompt_tps.len(),
                mean(&prompt_tps),
                mean(&gen_tps)
            );
        } else {
            println!(
                "Averages: prompt_tps={:.3}, generation_tps={:.3}, peak_memory={peak:.3}",
                mean(&prompt_tps),
                mean(&gen_tps)
            );
        }
        Ok(())
    }

    fn doctor(&self) -> Result<()> {
        let reports = nuvec::device_report();
        let cache = hub::cache_dir()
            .map(|p| p.display().to_string())
            .unwrap_or_default();
        let memory = nuvec::memory::physical_memory() as f64 / 1e9;
        if self.json {
            let devices = reports
                .iter()
                .map(|r| {
                    format!(
                        "{{\"backend\":{},\"selected\":{},\"status\":{},\"action\":{}}}",
                        quote(r.backend),
                        r.selected,
                        quote(&format!("{:?}", r.status)),
                        r.action().map_or("null".into(), quote)
                    )
                })
                .collect::<Vec<_>>()
                .join(",");
            println!(
                "{{\"version\":{},\"os\":{},\"arch\":{},\"memory_gb\":{memory:.1},\"hf_cache\":{},\"devices\":[{devices}]}}",
                quote(env!("CARGO_PKG_VERSION")),
                quote(std::env::consts::OS),
                quote(std::env::consts::ARCH),
                quote(&cache)
            );
            return Ok(());
        }
        println!(
            "nuvec {}  {} {}  {memory:.1} GB",
            env!("CARGO_PKG_VERSION"),
            std::env::consts::OS,
            std::env::consts::ARCH
        );
        println!("Hugging Face cache: {cache}");
        for r in &reports {
            let mark = if matches!(r.status, nuvec::BackendStatus::Ready) {
                "ok "
            } else {
                "-- "
            };
            let selected = if r.selected { " (default)" } else { "" };
            println!("{mark}{:<6} {:?}{selected}", r.backend, r.status);
            if let Some(action) = r.action() {
                println!("       {action}");
            }
        }
        Ok(())
    }
}

/// `text` for a terminal: control characters other than newline and tab (escape
/// sequences that could clear the screen, move the cursor or set the title) become U+FFFD.
fn printable(text: &str) -> std::borrow::Cow<'_, str> {
    let unsafe_char = |c: char| c.is_control() && c != '\n' && c != '\t';
    if text.chars().any(unsafe_char) {
        text.chars()
            .map(|c| if unsafe_char(c) { '\u{fffd}' } else { c })
            .collect::<String>()
            .into()
    } else {
        text.into()
    }
}

fn message(role: &str, content: &str) -> Json {
    Json::Object(vec![
        ("role".into(), Json::Str(role.into())),
        ("content".into(), Json::Str(content.into())),
    ])
}

/// A chat prompt when the checkpoint has a template, else the raw text.
fn chat_prompt<'a>(model: &LocalModel, prompt: &'a str) -> Prompt<'a> {
    if model.template().is_ok_and(|t| t.is_some()) {
        Prompt::Chat(prompt)
    } else {
        Prompt::Raw(prompt)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(args: &[&str]) -> Result<Cli> {
        Cli::parse(args.iter().map(|s| (*s).to_owned()))
    }

    #[test]
    fn parses_commands_and_flags() {
        let cli = parse(&["bench", "m", "-p", "2048", "-g", "128", "--json"]).unwrap();
        assert_eq!(
            (
                cli.command.as_str(),
                cli.prompt_tokens,
                cli.generation_tokens,
                cli.json
            ),
            ("bench", 2048, 128, true)
        );
        let cli = parse(&["run", "m", "hello", "world", "--temp", "0.7"]).unwrap();
        assert_eq!(cli.prompt_arg().as_deref(), Some("hello world"));
        assert_eq!(cli.temp, Some(0.7));
    }

    #[test]
    fn terminal_output_drops_escape_sequences() {
        assert_eq!(printable("a\tb\nc"), "a\tb\nc");
        assert_eq!(
            printable("x\u{1b}[2Jy\u{1b}]0;t\u{7}"),
            "x\u{fffd}[2Jy\u{fffd}]0;t\u{fffd}"
        );
        assert_eq!(printable("\u{9b}31m"), "\u{fffd}31m");
    }

    #[test]
    fn transcribe_reads_the_recording_before_any_model() {
        let err = parse(&["transcribe"]).unwrap().run().unwrap_err();
        assert!(err.to_string().contains("needs a recording"), "{err}");
        let err = parse(&["transcribe", "/no/such/clip.wav", "/no/such/model"])
            .unwrap()
            .run()
            .unwrap_err();
        assert!(err.to_string().contains("/no/such/clip.wav"), "{err}");
    }

    #[test]
    fn rejects_unknown_flags_and_missing_values() {
        assert!(parse(&["run", "--nope"]).is_err());
        assert!(parse(&["run", "m", "--max-tokens"]).is_err());
        assert!(parse(&["run", "m", "--max-tokens", "x"]).is_err());
        let err = parse(&["run"]).unwrap().run().unwrap_err();
        assert!(err.to_string().contains("needs a model"), "{err}");
        assert!(parse(&["frobnicate"]).unwrap().run().is_err());
    }
}
