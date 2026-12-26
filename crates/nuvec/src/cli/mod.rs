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
use nuvec::lm::{
    GenerateOptions, LocalModel, Output, OutputEvent, Penalties, RenderOptions, Sampler, Session,
    TextGeneration, chat, hub,
};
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
  --max-tokens N   Tokens to generate (default 2048)
  --temp X --top-p X --top-k N --min-p X --seed N
                   Sampling (default: greedy)
  --xtc-probability X --xtc-threshold X
                   Exclude top choices (XTC)
  --repetition-penalty X --presence-penalty X --frequency-penalty X
                   Penalties over the last 20 tokens
  --schema JSON    Output that fits a JSON schema (or a file with one)
  --regex RE       Output that a regular expression matches
  --grammar FILE   Output that fits a Lark grammar (llguidance's dialect)
  --language CODE  The spoken language for Whisper, such as de (default: detected)
  --revision REV   Branch, tag or commit for Hub ids (default main)
  --json           Machine-readable output
  --               What follows is no option, such as a prompt that starts with a dash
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
        })
        .map(|()| 0),
        _ => Cli::parse(args).and_then(|cli| cli.run()),
    };
    match result {
        Ok(code) => code,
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
    schema: Option<String>,
    regex: Option<String>,
    grammar: Option<String>,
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

fn text(flag: &str, value: Option<String>) -> Result<String> {
    value.ok_or_else(|| invalid(format!("{flag} needs a value")))
}

fn read(path: &str) -> Result<String> {
    std::fs::read_to_string(path).map_err(|e| Error::Io(format!("{path}: {e}")))
}

fn number<T: std::str::FromStr>(flag: &str, value: Option<String>) -> Result<T> {
    let value = text(flag, value)?;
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
        let mut flags = Vec::new();
        while let Some(arg) = args.next() {
            if arg.starts_with('-') && arg.len() > 1 {
                flags.push(arg.clone());
            }
            match arg.as_str() {
                "--" => {
                    flags.pop();
                    cli.positional.extend(args.by_ref());
                }
                "-h" | "--help" => cli.command = "help".into(),
                "-V" | "--version" => cli.command = "version".into(),
                "--json" => cli.json = true,
                "--revision" => {
                    cli.revision = Some(text(&arg, args.next())?);
                }
                "--language" => {
                    cli.language = Some(text(&arg, args.next())?);
                }
                "--max-tokens" => cli.max_tokens = Some(number(&arg, args.next())?),
                "--temp" => cli.temp = Some(number(&arg, args.next())?),
                "--top-p" => cli.top_p = Some(number(&arg, args.next())?),
                "--top-k" => cli.top_k = Some(number(&arg, args.next())?),
                "--min-p" => cli.min_p = Some(number(&arg, args.next())?),
                "--seed" => cli.seed = Some(number(&arg, args.next())?),
                "--schema" => cli.schema = Some(text(&arg, args.next())?),
                "--regex" => cli.regex = Some(text(&arg, args.next())?),
                "--grammar" => cli.grammar = Some(text(&arg, args.next())?),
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
        match flags.iter().find(|f| !cli.takes(f)) {
            Some(flag) => Err(invalid(format!(
                "`nuvec {}` takes no {flag}; see `nuvec --help`",
                cli.command
            ))),
            None => Ok(cli),
        }
    }

    /// Whether `flag`, one that [`Self::parse`] knows, has an effect on the command.
    fn takes(&self, flag: &str) -> bool {
        let command = self.command.as_str();
        match flag {
            "-h" | "--help" | "-V" | "--version" | "--json" => true,
            "--revision" => !matches!(command, "doctor"),
            "--language" => command == "transcribe",
            "-p" | "--prompt-tokens" | "-g" | "--generation-tokens" | "-n" | "--num-trials" => {
                command == "bench"
            }
            _ => matches!(command, "run" | "chat" | "generate"),
        }
    }

    /// The exit code: 0, or 2 for a checkpoint that `inspect` finds unusable.
    fn run(&self) -> Result<u8> {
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
            "inspect" => return self.inspect(),
            "bench" => self.bench(),
            "doctor" => self.doctor(),
            "transcribe" => self.transcribe(),
            other => Err(invalid(format!(
                "unknown command {other:?}; commands: run, generate, pull, inspect, bench, lora, transcribe, doctor"
            ))),
        }
        .map(|()| 0)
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
        LocalModel::open(dir)
    }

    fn generation(&self, model: &LocalModel) -> Result<GenerateOptions> {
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
        let defaults = GenerateOptions::default();
        Ok(GenerateOptions {
            max_tokens: self.max_tokens.unwrap_or(defaults.max_tokens),
            sampler,
            penalties,
            seed: self.seed,
            constraint: self.constraint(model)?,
            ..defaults
        })
    }

    /// What `--schema`, `--regex` or `--grammar` ask for.
    fn constraint(&self, model: &LocalModel) -> Result<Option<nuvec::lm::Constraint>> {
        use nuvec::lm::Grammar;
        let grammar = match (&self.schema, &self.regex, &self.grammar) {
            (None, None, None) => return Ok(None),
            (Some(schema), None, None) if schema.trim_start().starts_with('{') => {
                Grammar::json_schema(schema)?
            }
            (Some(path), None, None) => Grammar::json_schema(&read(path)?)?,
            (None, Some(regex), None) => Grammar::Regex(regex.clone()),
            (None, None, Some(path)) => Grammar::Lark(read(path)?),
            _ => {
                return Err(invalid(
                    "--schema, --regex and --grammar exclude each other",
                ));
            }
        };
        model.constraint(&grammar).map(Some)
    }

    fn prompt_arg(&self) -> Option<String> {
        (self.positional.len() > 1).then(|| self.positional[1..].join(" "))
    }

    fn generate(&self) -> Result<()> {
        let prompt = self
            .prompt_arg()
            .ok_or_else(|| invalid("`nuvec generate` needs a prompt"))?;
        let model = self.load()?;
        self.complete(&model, &prompt, None).map(|_| ())
    }

    fn chat(&self) -> Result<()> {
        let model = self.load()?;
        if let Some(prompt) = self.prompt_arg() {
            return self
                .answer(&model, &[chat::message("user", &prompt)], &prompt, None)
                .map(|_| ());
        }
        let mut history: Vec<Json> = Vec::new();
        let mut session = Session::new();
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
                    session = Session::new();
                    continue;
                }
                _ => {}
            }
            history.push(chat::message("user", line));
            let reply = self.answer(&model, &history, line, Some(session.clone()))?;
            history.push(chat::message("assistant", &reply));
        }
        Ok(())
    }

    /// Print the answer to a conversation, or the completion of `last` if the checkpoint
    /// has no template. Returns the text without the reasoning, which goes to a terminal's
    /// standard error.
    fn answer(
        &self,
        model: &LocalModel,
        messages: &[Json],
        last: &str,
        session: Option<Session>,
    ) -> Result<String> {
        if model.template()?.is_none() {
            return self.complete(model, last, session);
        }
        let options = GenerateOptions {
            session,
            ..self.generation(model)?
        };
        let mut stream = model.stream_chat(messages, RenderOptions::new(), options)?;
        let thoughts = !self.json && std::io::stderr().is_terminal();
        let (mut output, mut thinking) = (Output::default(), false);
        for event in stream.by_ref() {
            let event = event?;
            match &event {
                OutputEvent::Reasoning(text) if thoughts => {
                    eprint!("\x1b[2m{}\x1b[0m", printable(text));
                    thinking = true;
                }
                OutputEvent::Text(text) => {
                    if std::mem::take(&mut thinking) {
                        eprintln!("\n");
                    }
                    self.show(text);
                }
                // The command declares no tools, but a model may still call one.
                OutputEvent::CallStart { name, .. } => self.show(name),
                OutputEvent::CallArguments { json, .. } => self.show(json),
                _ => {}
            }
            output.push(event);
        }
        self.summary(&output.text, Some(&output.reasoning), stream.generation());
        Ok(output.text)
    }

    /// Print the completion of `prompt` and return it.
    fn complete(
        &self,
        model: &LocalModel,
        prompt: &str,
        session: Option<Session>,
    ) -> Result<String> {
        let options = GenerateOptions {
            session,
            ..self.generation(model)?
        };
        let mut generation = model.stream_text(prompt, options)?;
        let mut text = String::new();
        for part in generation.by_ref() {
            let part = part?;
            self.show(&part);
            text.push_str(&part);
        }
        self.summary(&text, None, &generation);
        Ok(text)
    }

    /// Print a fragment, unless the output is one JSON record.
    fn show(&self, part: &str) {
        if self.json {
            return;
        }
        let mut out = std::io::stdout().lock();
        let shown = if out.is_terminal() {
            printable(part)
        } else {
            part.into()
        };
        let _ = out.write_all(shown.as_bytes());
        let _ = out.flush();
    }

    /// End the output: one JSON record, or a line of speeds on a terminal.
    fn summary(&self, text: &str, reasoning: Option<&str>, generation: &TextGeneration<'_>) {
        let (prompt, tokens) = (generation.prompt_tokens(), generation.generated_tokens());
        let (prompt_tps, gen_tps) = (generation.prompt_tps(), generation.generation_tps());
        let peak = nuvec::memory::peak_memory() as f64 / 1e9;
        if self.json {
            let reason = generation
                .finish_reason()
                .map_or("unknown".to_owned(), |r| format!("{r:?}").to_lowercase());
            let reasoning =
                reasoning.map_or(String::new(), |r| format!("\"reasoning\":{},", quote(r)));
            println!(
                "{{\"text\":{},{reasoning}\"prompt_tokens\":{prompt},\"generation_tokens\":{tokens},\"prompt_tps\":{prompt_tps:.3},\"generation_tps\":{gen_tps:.3},\"peak_memory_gb\":{peak:.3},\"finish_reason\":{}}}",
                quote(text),
                quote(&reason)
            );
        } else {
            println!();
            if std::io::stderr().is_terminal() {
                eprintln!(
                    "\x1b[2m{prompt} prompt tokens at {prompt_tps:.1} tok/s, {tokens} tokens at {gen_tps:.1} tok/s, peak {peak:.2} GB\x1b[0m"
                );
            }
        }
    }

    fn inspect(&self) -> Result<u8> {
        let model = self.model_arg()?;
        let report = match &self.revision {
            Some(revision) => nuvec::lm::inspect_revision(model, revision)?,
            None => nuvec::lm::inspect(model)?,
        };
        if self.json {
            println!("{}", report.to_json());
        } else {
            println!("{report:#?}");
        }
        let ready = [report.model, report.text] == [nuvec::lm::Readiness::Ready; 2];
        Ok(if ready { 0 } else { 2 })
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
            // One token per step, as mlx_lm.benchmark: random ids say nothing about drafts.
            row_exact: true,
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
        let cli = parse(&["run", "m", "--regex", "a+", "hi"]).unwrap();
        assert_eq!(cli.regex.as_deref(), Some("a+"));
        assert!(parse(&["run", "m", "--schema"]).is_err());
        assert!(parse(&["run", "m", "--max-tokens"]).is_err());
        assert!(parse(&["run", "m", "--max-tokens", "x"]).is_err());
        let err = parse(&["run"]).unwrap().run().unwrap_err();
        assert!(err.to_string().contains("needs a model"), "{err}");
        assert!(parse(&["frobnicate"]).unwrap().run().is_err());
    }

    #[test]
    fn refuses_flags_without_effect_and_reads_what_follows_a_double_dash() {
        for (args, flag) in [
            (&["bench", "m", "--temp", "1"][..], "--temp"),
            (&["--max-tokens", "9", "pull", "m"], "--max-tokens"),
            (&["run", "m", "-p", "9"], "-p"),
            (&["generate", "m", "hi", "--language", "de"], "--language"),
            (&["transcribe", "a.wav", "--regex", "a"], "--regex"),
            (&["doctor", "--revision", "x"], "--revision"),
        ] {
            let err = parse(args).unwrap_err().to_string();
            assert!(err.contains(&format!("takes no {flag};")), "{err}");
        }
        assert!(parse(&["inspect", "m", "--revision", "x", "--json"]).is_ok());
        assert!(parse(&["run", "--help"]).is_ok());
        let missing = parse(&["inspect", "nuvec-test/not-there", "--json"]).unwrap();
        assert_eq!(missing.run().unwrap(), 2);
        let cli = parse(&["generate", "m", "--temp", "1", "--", "--temp", "-x"]).unwrap();
        assert_eq!(cli.prompt_arg().as_deref(), Some("--temp -x"));
    }
}
