//! `nuvec lora`: train or evaluate an adapter with `mlx_lm.lora`'s options, checkpoints and
//! dataset formats.
//!
//! ```text
//! nuvec lora --model MODEL --data DATA --train --adapter-path ADAPTER
//! nuvec lora --model MODEL --data DATA --test --adapter-path ADAPTER --compare-base
//! ```
//!
//! Text, chat and prompt/completion records live in the split’s JSONL file.
//! Use `--token-batch FILE` for pretokenized rows. In test mode an omitted
//! adapter selects the base checkpoint. `--compare-base` scores both states
//! on the same examples and prints a machine-readable `COMPARE` record.

use std::path::{Path, PathBuf};

use nuvec::io::json::Json;
use nuvec::lm::lora::{self, AdapterConfig, FineTuneType, LoraParams};
use nuvec::lm::tuner::{self, DataOptions, Dataset, Evaluation, Event, TrainingArgs};
use nuvec::lm::{ChatTemplate, Model, Tokenizer, TokenizerConfig, load_model};
use nuvec::nn::Module;
use nuvec::nn::optim::LearningRate;
use nuvec::{Device, Stream, set_default_stream};

/// mlx-lm's options: the command line, then the `--config` file.
struct Options {
    args: Vec<String>,
    config: Json,
}

impl Options {
    fn check_args(&self) -> nuvec::Result<()> {
        let mut args = self.args.iter();
        while let Some(key) = args.next() {
            match key.as_str() {
                "--train" | "--test" | "--compare-base" | "--grad-checkpoint" | "--mask-prompt" => {
                    continue;
                }
                "--model"
                | "--data"
                | "--config"
                | "--token-batch"
                | "--adapter-path"
                | "--resume-adapter-file"
                | "--fine-tune-type"
                | "--optimizer"
                | "--learning-rate"
                | "--num-layers"
                | "--batch-size"
                | "--iters"
                | "--val-batches"
                | "--test-batches"
                | "--steps-per-report"
                | "--steps-per-eval"
                | "--save-every"
                | "--max-seq-length"
                | "--grad-accumulation-steps"
                | "--seed"
                | "--text-feature"
                | "--chat-feature"
                | "--prompt-feature"
                | "--completion-feature" => {
                    if args.next().is_none_or(|value| value.starts_with("--")) {
                        return Err(invalid(format!("{key} needs a value")));
                    }
                }
                _ => return Err(invalid(format!("unrecognized argument {key:?}"))),
            }
        }
        Ok(())
    }

    fn flag(&self, name: &str) -> bool {
        self.args
            .iter()
            .any(|a| a == &format!("--{}", name.replace('_', "-")))
            || matches!(self.config.get(name), Some(Json::Bool(true)))
    }

    fn text(&self, name: &str) -> Option<String> {
        let flag = format!("--{}", name.replace('_', "-"));
        let given = self
            .args
            .iter()
            .position(|a| *a == flag)
            .and_then(|i| self.args.get(i + 1));
        match given {
            Some(v) => Some(v.clone()),
            None => match self.config.get(name) {
                Some(Json::Str(s)) => Some(s.clone()),
                Some(Json::Int(i)) => Some(i.to_string()),
                Some(Json::Float(f)) => Some(f.to_string()),
                _ => None,
            },
        }
    }

    fn number<T: std::str::FromStr>(&self, name: &str, default: T) -> nuvec::Result<T> {
        self.text(name).map_or(Ok(default), |v| {
            v.parse().map_err(|_| {
                invalid(format!(
                    "--{} expects a number, got {v:?}",
                    name.replace('_', "-")
                ))
            })
        })
    }
}

fn invalid(message: impl Into<String>) -> nuvec::Error {
    nuvec::Error::InvalidArgument(message.into())
}

/// Replay a single immutable batch of unpadded token rows.
fn token_batch(path: &str, vocab: usize) -> nuvec::Result<Dataset> {
    let bytes = std::fs::read(path).map_err(|e| nuvec::Error::Io(format!("{path}: {e}")))?;
    let value = nuvec::io::json::parse(&bytes)?;
    let rows = value
        .as_array()
        .filter(|rows| !rows.is_empty())
        .ok_or_else(|| invalid("token batch must contain a nonempty array of rows"))?;
    let tokens =
        rows.iter()
            .enumerate()
            .map(|(i, row)| {
                let ids = row.as_array().filter(|r| r.len() >= 2).ok_or_else(|| {
                    invalid(format!("token row {} needs at least two IDs", i + 1))
                })?;
                ids.iter()
                    .map(|id| {
                        id.as_i64()
                            .and_then(|n| u32::try_from(n).ok())
                            .filter(|&n| (n as usize) < vocab)
                            .ok_or_else(|| {
                                invalid(format!(
                                    "token row {} needs integer IDs in 0..{vocab}",
                                    i + 1
                                ))
                            })
                    })
                    .collect::<nuvec::Result<Vec<_>>>()
            })
            .collect::<nuvec::Result<Vec<_>>>()?;
    Ok(Dataset::from_tokens(tokens))
}

fn adapter_config(o: &Options) -> nuvec::Result<AdapterConfig> {
    let kind = FineTuneType::from_name(&o.text("fine_tune_type").unwrap_or_else(|| "lora".into()))?;
    let lp = o.config.get("lora_parameters");
    let lora_number = |key: &str, default: f64| {
        lp.and_then(|l| l.get(key)).map_or(Ok(default), |v| {
            v.as_f64()
                .ok_or_else(|| invalid(format!("lora_parameters.{key} must be a number")))
        })
    };
    let d = LoraParams::default();
    let rank = lora_number("rank", f64::from(d.rank))?;
    if rank.fract() != 0.0 || !(1.0..=f64::from(i32::MAX)).contains(&rank) {
        return Err(invalid("lora_parameters.rank must be a positive integer"));
    }
    let params = LoraParams {
        rank: rank as i32,
        scale: lora_number("scale", f64::from(d.scale))? as f32,
        dropout: lora_number("dropout", f64::from(d.dropout))? as f32,
    };
    // mlx-lm's -1 is every layer.
    let layers = usize::try_from(o.number("num_layers", 16i64)?).unwrap_or(usize::MAX);
    let mut config = AdapterConfig::new(layers, params).fine_tune_type(kind);
    if let Some(keys) = lp
        .and_then(|l| l.get("keys"))
        .filter(|v| !matches!(v, Json::Null))
    {
        let keys = keys
            .as_array()
            .ok_or_else(|| invalid("lora_parameters.keys must be a list of strings"))?;
        config = config.keys(
            keys.iter()
                .map(|k| {
                    k.as_str()
                        .ok_or_else(|| invalid("lora_parameters.keys must contain strings"))
                })
                .collect::<nuvec::Result<Vec<_>>>()?,
        );
    }
    Ok(config)
}

/// Runs `nuvec lora` with the arguments after `lora`; `resolve` turns `--model` (a Hub id or
/// a directory) into a checkpoint directory.
pub(crate) fn run(
    args: Vec<String>,
    resolve: &dyn Fn(&str) -> nuvec::Result<PathBuf>,
) -> nuvec::Result<()> {
    if args.iter().any(|a| a == "--help" || a == "-h") {
        println!("Train an adapter: nuvec lora --model MODEL --data DIR --train [--adapter-path DIR]
Evaluate: nuvec lora --model MODEL --test (--data DIR | --token-batch FILE) [--adapter-path SAVED_DIR [--compare-base]]
MODEL is a Hub id or a local directory; adapters load in mlx-lm.
Omit --adapter-path to score the base model. The EVAL JSON line gives targets, sum_nll and mean_nll.
Add --compare-base to see the saved adapter’s change in nats per target in a COMPARE JSON line.
Training and testing accept frozen token rows with --token-batch FILE in place of --data.
Use --grad-checkpoint to recompute activations, --max-seq-length N to bound context, or --config FILE for training options.");
        return Ok(());
    }
    let mut o = Options {
        args,
        config: Json::Null,
    };
    o.check_args()?;
    if let Some(path) = o.text("config") {
        println!("Loading configuration file {path}");
        o.config = tuner::read_config(path)?;
    }
    let model_dir = resolve(
        &o.text("model")
            .ok_or_else(|| invalid("--model MODEL is required"))?,
    )?;
    let data = o.text("data").map(PathBuf::from);
    let frozen = o.text("token_batch");
    let train = o.flag("train");
    let test = o.flag("test");
    let adapter = o.text("adapter_path").map(PathBuf::from);
    let compare = o.flag("compare_base");
    if compare && (!test || train || adapter.is_none()) {
        return Err(invalid(
            "--compare-base requires standalone --test and --adapter-path SAVED_DIR",
        ));
    }
    if !train && !test {
        return Err(invalid("choose --train, --test, or both"));
    }
    if data.is_some() == frozen.is_some() {
        return Err(invalid(
            "choose exactly one of --data DIR and --token-batch FILE",
        ));
    }
    if frozen.is_some() && train && test {
        return Err(invalid(
            "use separate --train and --test runs for frozen token files",
        ));
    }
    if frozen.is_some() && o.flag("mask_prompt") {
        return Err(invalid(
            "--token-batch scores all next tokens and has no prompt offsets",
        ));
    }
    if !train && o.text("resume_adapter_file").is_some() {
        return Err(invalid(
            "--resume-adapter-file needs --train; use --adapter-path DIR for evaluation",
        ));
    }
    if frozen.is_some() && test && o.number::<i64>("test_batches", -1)? != -1 {
        return Err(invalid(
            "frozen token evaluation scores every row; omit --test-batches or use -1",
        ));
    }
    let d = TrainingArgs::default();
    let train_args = TrainingArgs {
        batch_size: o.number("batch_size", d.batch_size)?,
        iters: o.number("iters", d.iters)?,
        val_batches: match o.number::<i64>("val_batches", 25)? {
            n if n < 0 => None,
            n => Some(n as usize),
        },
        steps_per_report: o.number("steps_per_report", d.steps_per_report)?,
        steps_per_eval: o.number("steps_per_eval", d.steps_per_eval)?,
        steps_per_save: o.number("save_every", d.steps_per_save)?,
        max_seq_length: o.number("max_seq_length", d.max_seq_length)?,
        adapter_path: o.text("adapter_path").map_or(d.adapter_path, PathBuf::from),
        grad_accumulation_steps: o.number("grad_accumulation_steps", 1)?,
        seed: o.number("seed", 0)?,
        grad_checkpoint: o.flag("grad_checkpoint"),
    };

    set_default_stream(Stream::default_for(Device::gpu(0)));
    let mut model = load_model(&model_dir)?;
    let text_data = if let Some(dir) = data {
        let tokenizer = Tokenizer::from_dir(&model_dir)?;
        let eos = tuner::eos_token_id(
            &tokenizer,
            &TokenizerConfig::from_dir(&model_dir)?,
            &model.config,
        )
        .ok_or_else(|| invalid("the checkpoint names no EOS token"))?;
        Some((dir, tokenizer, ChatTemplate::from_dir(&model_dir).ok(), eos))
    } else {
        None
    };
    let d = DataOptions::default();
    let data_options = DataOptions {
        mask_prompt: o.flag("mask_prompt"),
        text_feature: o.text("text_feature").unwrap_or(d.text_feature),
        chat_feature: o.text("chat_feature").unwrap_or(d.chat_feature),
        prompt_feature: o.text("prompt_feature").unwrap_or(d.prompt_feature),
        completion_feature: o.text("completion_feature").unwrap_or(d.completion_feature),
        ..d
    };
    let vocab = model.config.vocab_size;
    let load = |split: &str| -> nuvec::Result<Option<Dataset>> {
        if let Some(path) = &frozen {
            let selected_split = if train { "train" } else { "test" };
            return (split == selected_split)
                .then(|| token_batch(path, vocab))
                .transpose();
        }
        let (dir, tokenizer, template, eos) = text_data
            .as_ref()
            .ok_or_else(|| invalid("--data DIR is required"))?;
        let path = dir.join(format!("{split}.jsonl"));
        path.exists()
            .then(|| Dataset::load_with(&path, tokenizer, template.as_ref(), *eos, &data_options))
            .transpose()
    };
    if train {
        let mut config = adapter_config(&o)?;
        config.num_layers = match config.num_layers {
            usize::MAX => model.config.num_hidden_layers,
            n => n,
        };
        if model.config.num_hidden_layers < config.num_layers {
            return Err(nuvec::Error::InvalidArgument(format!(
                "requested to train {} layers but the model only has {} layers",
                config.num_layers, model.config.num_hidden_layers
            )));
        }
        // mlx-lm seeds MLX's generator before the adapters are drawn (`mx.random.seed`).
        nuvec::random::seed(u64::from(train_args.seed));
        lora::apply(&mut model, &config)?;
        if let Some(file) = o.text("resume_adapter_file") {
            println!("Loading fine-tuned weights from {file}");
            lora::load_weights(&file, &mut model)?;
        }
        // As mlx-lm counts: a packed quantized weight by the values it holds.
        let bits = model
            .config
            .quantization
            .as_ref()
            .map_or(32, |q| q.default.bits as usize);
        let count = |ps: Vec<(String, nuvec::Array)>| {
            ps.iter()
                .map(|(_, a)| match a.dtype() {
                    nuvec::DType::U32 => a.size() * 32 / bits,
                    _ => a.size(),
                })
                .sum::<usize>()
        };
        let (trainable, total) = (
            count(model.trainable_parameters()),
            count(model.parameters()),
        );
        println!(
            "Trainable parameters: {:.3}% ({:.3}M/{:.3}M)",
            100.0 * trainable as f64 / total as f64,
            trainable as f64 / 1e6,
            total as f64 / 1e6
        );

        let train_set = load("train")?
            .ok_or_else(|| nuvec::Error::InvalidArgument("missing train.jsonl".into()))?;
        let valid_set = load("valid")?;
        let learning_rate = match o.config.get("lr_schedule") {
            Some(s) if !matches!(s, Json::Null) => tuner::build_schedule(s)?,
            _ => LearningRate::Constant(o.number("learning_rate", 1e-5)?),
        };
        let name = o.text("optimizer").unwrap_or_else(|| "adam".into());
        let optimizer_config = o
            .config
            .get("optimizer_config")
            .and_then(|c| c.get(&name.to_ascii_lowercase()))
            .cloned()
            .unwrap_or(Json::Null);
        let mut optimizer = tuner::build_optimizer(&name, &optimizer_config, learning_rate)?;
        tuner::train(
            &mut model,
            &mut optimizer,
            &train_set,
            valid_set.as_ref(),
            &train_args,
            &config,
            |event| report(event, &train_args),
        )?;
    }
    if test {
        let test_set = load("test")?
            .ok_or_else(|| nuvec::Error::InvalidArgument("missing test.jsonl".into()))?;
        let batches = if frozen.is_some() {
            if let Some((row, len)) = test_set
                .rows()
                .enumerate()
                .map(|(i, (tokens, _))| (i + 1, tokens.len()))
                .find(|&(_, len)| len > train_args.max_seq_length)
            {
                return Err(invalid(format!(
                    "token row {row} has {len} IDs, exceeding --max-seq-length {}; raise the limit to score every target",
                    train_args.max_seq_length
                )));
            }
            None
        } else {
            match o.number::<i64>("test_batches", 500)? {
                n if n < 0 => None,
                n => Some(n as usize),
            }
        };
        let saved = if train { None } else { adapter.as_deref() };
        let (base, result) =
            score_test(&mut model, &test_set, saved, compare, &train_args, batches)?;
        let loss = result.mean_nll();
        if let Some(base) = base {
            let base_mean = base.mean_nll();
            let delta = loss - base_mean;
            println!(
                "Base loss {base_mean:.3}, adapter loss {loss:.3}, change {delta:+.6} nats/target."
            );
            println!(
                "COMPARE {{\"targets\":{},\"base_sum_nll\":{},\"adapter_sum_nll\":{},\"base_mean_nll\":{base_mean},\"adapter_mean_nll\":{loss},\"delta_mean_nll\":{delta}}}",
                result.targets, base.sum_nll, result.sum_nll
            );
        } else {
            println!("Test loss {loss:.3}, Test ppl {:.3}.", loss.exp());
            println!(
                "EVAL {{\"targets\":{},\"sum_nll\":{},\"mean_nll\":{loss}}}",
                result.targets, result.sum_nll
            );
        }
    }
    if nuvec::metal::profile::enabled() {
        let rows = nuvec::metal::profile::report();
        let total: f64 = rows.iter().map(|r| r.2).sum();
        eprintln!("GPU time: {:.1} ms", total * 1e3);
        for (kernel, n, seconds) in rows.iter().take(30) {
            eprintln!(
                "{:>9.2} ms {:>5.1}% {n:>7}  {kernel}",
                seconds * 1e3,
                100.0 * seconds / total
            );
        }
    }
    Ok(())
}

/// Each score replays the same batch selection with the evaluation seed.
fn score_test(
    model: &mut Model,
    dataset: &Dataset,
    saved: Option<&Path>,
    compare: bool,
    args: &TrainingArgs,
    batches: Option<usize>,
) -> nuvec::Result<(Option<Evaluation>, Evaluation)> {
    let evaluate =
        |m: &Model| tuner::evaluate_nll(m, dataset, args.batch_size, batches, args.max_seq_length);
    model.train(false);
    let base = compare.then(|| evaluate(model)).transpose()?;
    if let Some(dir) = saved {
        lora::load_adapters(dir, model)?;
        model.train(false);
    }
    let result = evaluate(model)?;
    if base.is_some_and(|b| b.targets != result.targets) {
        return Err(invalid("base and adapter have different target counts"));
    }
    Ok((base, result))
}

/// Prints a training event as `mlx_lm.lora` does, with a `REPORT {json}` line per report.
fn report(event: &Event, args: &TrainingArgs) {
    match event {
        Event::Train {
            iteration,
            loss,
            iterations_per_second,
            tokens_per_second,
            trained_tokens,
            peak_memory,
        } => {
            let peak = *peak_memory as f64 / 1e9;
            println!(
                "Iter {iteration}: Train loss {loss:.3}, It/sec {iterations_per_second:.3}, \
                 Tokens/sec {tokens_per_second:.3}, Trained Tokens {trained_tokens}, Peak mem {peak:.3} GB"
            );
            println!(
                "REPORT {{\"iteration\": {iteration}, \"train_loss\": {loss}, \
                 \"iterations_per_second\": {iterations_per_second}, \"tokens_per_second\": \
                 {tokens_per_second}, \"trained_tokens\": {trained_tokens}, \"peak_memory\": {peak}, \"peak_bytes\": {peak_memory}}}"
            );
        }
        Event::Validation {
            iteration,
            loss,
            seconds,
        } => {
            println!("Iter {iteration}: Val loss {loss:.3}, Val took {seconds:.3}s");
        }
        Event::Saved { iteration } => {
            println!(
                "Iter {iteration}: Saved adapter weights to {}",
                args.adapter_path.display()
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn comparison_matches_base_and_adapter_reference_logits() {
        nuvec::with_stream(Device::cpu(), || {
            let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("../nuvec-lm/tests/fixtures");
            let checkpoint = fixtures.join("qwen3_f32");
            let saved = fixtures.join("adapters_qwen3");
            let reference = |dir: &Path| {
                nuvec::io::load_safetensors(dir.join("expected.safetensors"))
                    .unwrap()
                    .tensors
            };
            let base_ref = reference(&checkpoint);
            let tokens = base_ref["prompt"].to_vec::<u32>().unwrap();
            let lengths = [2, 3, tokens.len()];
            let rows =
                Dataset::from_tokens(lengths.iter().map(|&len| tokens[..len].to_vec()).collect());
            // These are independently recorded mlx-lm logits for the same causal prefixes.
            let expected = |logits: &nuvec::Array| -> f64 {
                let vocab = *logits.shape().last().unwrap() as usize;
                let values = logits.astype(nuvec::DType::F32).to_vec::<f32>().unwrap();
                lengths
                    .iter()
                    .map(|&len| {
                        tokens[1..len]
                            .iter()
                            .enumerate()
                            .map(|(i, &id)| {
                                let row = &values[i * vocab..(i + 1) * vocab];
                                row.iter().map(|&x| f64::from(x).exp()).sum::<f64>().ln()
                                    - f64::from(row[id as usize])
                            })
                            .sum::<f64>()
                    })
                    .sum()
            };
            let base_sum = expected(&base_ref["logits"]);
            let adapter_sum = expected(&reference(&saved)["logits"]);
            let mut model = load_model(checkpoint).unwrap();
            let args = TrainingArgs {
                batch_size: 2,
                max_seq_length: 32,
                ..TrainingArgs::default()
            };
            let (base, adapter) =
                score_test(&mut model, &rows, Some(&saved), true, &args, None).unwrap();
            let base = base.unwrap();
            let count = lengths.iter().map(|len| (len - 1) as u64).sum::<u64>();
            assert_eq!((base.targets, adapter.targets), (count, count));
            assert!((base.sum_nll - base_sum).abs() < 1e-4);
            assert!((adapter.sum_nll - adapter_sum).abs() < 1e-4);
            let delta = (adapter_sum - base_sum) / count as f64;
            assert!(delta.abs() > 1e-4, "{delta}");
            assert!((adapter.mean_nll() - base.mean_nll() - delta).abs() < 1e-5);

            // The saved fixture configures dropout. Validation must preserve training
            // mode while scoring precisely the same inference distribution.
            model.train(true);
            let validation = tuner::evaluate_nll(&model, &rows, 2, None, 32).unwrap();
            assert!(model.training());
            assert_eq!(validation.sum_nll, adapter.sum_nll);
        });
    }

    #[test]
    fn rejects_malformed_frozen_rows_and_cli_typos() {
        let path =
            std::env::temp_dir().join(format!("nuvec-eval-tokens-{}.json", std::process::id()));
        for (contents, expected) in [
            ("[]", "nonempty"),
            ("[[0,1],[3]]", "row 2"),
            ("[[0,-1]]", "integer IDs"),
            ("[[0,1.5]]", "integer IDs"),
            ("[[0,16]]", "0..16"),
        ] {
            std::fs::write(&path, contents).unwrap();
            let error = token_batch(path.to_str().unwrap(), 16)
                .err()
                .unwrap()
                .to_string();
            assert!(error.contains(expected), "{error}");
        }
        std::fs::remove_file(path).unwrap();
        for args in [["--adpater-path", "saved"], ["--adapter-path", "--test"]] {
            let options = Options {
                args: args.map(String::from).to_vec(),
                config: Json::Null,
            };
            assert!(options.check_args().is_err());
        }
    }
}
