//! LLM runtime with mlx-lm's behaviour and speed:
//!
//! - **Models:** Llama, Mistral, Ministral 3, Qwen 2, Qwen 3, Qwen 3 MoE, Qwen 3.5 (hybrid
//!   Gated DeltaNet and attention, dense or mixture-of-experts), Qwen 4 (with sparse
//!   attention and n-gram embeddings), gpt-oss, Gemma 2, 3 and 4, Granite 4 (Mamba-2 and
//!   attention) and LFM2 and LFM2-MoE (short convolutions and attention), and the text models
//!   of their vision-language checkpoints, from Hugging Face or MLX checkpoints, including MLX's quantized ones. Aligned files are memory-mapped
//!   without a copy. By default, misaligned files are copied at load.
//! - **Tokenizer:** BPE read from `tokenizer.json` or `tiktoken.model`: byte-level (GPT-2, Llama 3, Qwen 2/3/3.5,
//!   gpt-oss's o200k, Mistral's Tekken and others with their split patterns) and
//!   SentencePiece-style with byte fallback (Gemma, Llama 2, Mistral v0.1–v0.3).
//! - **Chat templates** (feature `chat`, default): a checkpoint's own templates rendered
//!   as transformers renders them ([`chat`]).
//! - **Generation:** chunked prefill, a pipelined decode loop with the KV cache updated in
//!   place, stopping at the model's end-of-sequence tokens (`config.json` and
//!   `generation_config.json`), mlx-lm's samplers (temperature, top-p, min-p, top-k), and
//!   [speculative decoding](speculative) with pluggable drafters; memory is wired while
//!   generating ([`WiredLimit`]); quantized KV caches as mlx-lm's `kv_bits` ([`KvQuant`]).
//! - **Serving:** a [`Batcher`] serves many requests at once within a memory limit; a
//!   [`Context`] holds what one sequence has read, for a scheduler of your own; prompt
//!   caches saved and loaded in mlx-lm's file format ([`save_prompt_cache`],
//!   [`load_prompt_cache`]).
//! - **Fine-tuning:** a [`Model`] is a `nuvec_nn::Module` (Hugging Face's parameter names);
//!   [`lora`] replaces projections by path with LoRA layers and reads and writes mlx-lm's
//!   adapter directories; [`tuner`] trains on mlx-lm's text, chat and completion data.
//!
//! - **Chat:** [`LocalModel::stream_chat`] renders the checkpoint's template and takes the
//!   answer apart while it streams into reasoning, text and tool calls ([`output`]).
//!
//! - **Speech:** [`speech::Transcriber`] transcribes recordings with word times, with
//!   NVIDIA's Parakeet-TDT ([`speech::parakeet::Parakeet`]) or OpenAI's Whisper
//!   ([`speech::whisper::Whisper`]); [`speech::LogMel`] computes their log-mel features.
//!
//! - **Hub:** [`hub::download`] fetches a model at a pinned commit into the Hugging Face
//!   cache shared with mlx-lm, verified, over parallel ranges, resumable.
//!
//! One dependency is enough: this crate re-exports the array crate as [`nuvec`].
//! Use [inspect] to diagnose a partial checkpoint before loading its weights. For
//! individual tokens and KV cache access, use [generate()] directly.
//!
//! ```no_run
//! use nuvec_lm::{GenerateOptions, LocalModel};
//!
//! # fn main() -> nuvec::Result<()> {
//! let model = LocalModel::from_hub("mlx-community/Qwen3-0.6B-4bit")?;
//! let options = GenerateOptions { max_tokens: 8, ..Default::default() };
//! let answer = model.generate_text("The capital of France is", options)?;
//! println!("{}", answer.text);
//! # Ok(())
//! # }
//! ```
//!
//! A forward pass returns an array: nothing runs until a boundary (`eval`, `item`,
//! `to_vec`) asks for it; errors surface at `check` (without evaluating) or there.
//!
//! ```no_run
//! use nuvec::Array;
//! use nuvec_lm::load_model;
//!
//! # fn main() -> nuvec::Result<()> {
//! let model = load_model("models/Qwen3-0.6B")?;
//! let mut cache = model.new_cache();
//! let tokens = Array::from_slice(&[9707u32, 11], [1, 2]);
//! let logits = model.forward(&tokens, &mut cache); // [1, 2, vocab]
//! let next = logits.i((.., -1)).argmax(-1).item::<u32>()?;
//! println!("next token: {next}");
//! # Ok(())
//! # }
//! ```
//!
//! **Stability:** semver covers this crate and every item reachable through `nuvec::` paths;
//! the pinned items are listed in `nuvec`'s `tests/api_surface.rs`.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use nuvec::{Array, Error, Quant, QuantMode, Result};
use nuvec_nn::Module;

pub mod batch;
#[cfg(feature = "chat")]
pub mod chat;
mod classifier;
pub use classifier::SequenceClassifier;
pub mod config;
#[cfg(feature = "constrain")]
pub mod constrain;
mod context;
pub use context::{Checkpoint, Context, Hidden, Reading, Segment, Step};
mod inspection;
pub use inspection::{
    CheckpointReport, Finding, Readiness, Selection, Shard, inspect, inspect_revision,
};
mod embed;
pub use embed::{EmbedOptions, Embeddings};
mod footprint;
pub use footprint::{MemoryFootprint, footprint, footprint_with};
pub mod dflash;
pub mod generate;
#[cfg(unix)]
pub mod hub;
pub mod lora;
pub mod model;
pub mod output;
pub mod pipeline;
pub mod quant;
pub mod sample;
mod score;
mod serve;
pub use serve::Batch;
mod session;
pub use session::Session;
pub mod speculative;
pub mod speech;
pub mod stop;
mod suffix;
mod text;
pub mod tokenizer;
#[cfg(feature = "constrain")]
pub use text::ToolChoice;
#[cfg(feature = "chat")]
pub use text::{ChatCompletion, ChatGeneration};
pub use text::{Completion, LocalModel, TextGeneration};
mod tokenizer_config;
pub mod tuner;

pub use batch::{Batcher, BatcherOptions, BatcherStats, Event, RequestId};
#[cfg(feature = "chat")]
pub use chat::{ChatTemplate, RenderOptions};
pub use config::{
    Activation, Config, Gemma, LayerQuant, PackedFormat, PositionScale, Quantization,
};
#[cfg(feature = "constrain")]
pub use constrain::{Constraint, Grammar};
pub use dflash::{DFlashConfig, DFlashDrafter};
pub use generate::{
    FinishReason, GenerateOptions, Generation, TokenGeneration, WiredLimit, generate, generate_from,
};
pub use model::{KvCache, KvQuant, Model, load_prompt_cache, save_prompt_cache};
pub use output::{Output, OutputEvent, OutputFormat, OutputParser, ToolCall, ToolFormat};
pub use pipeline::{Split, Stage, load_model_pipelined, load_model_sharded};
pub use sample::{Penalties, Sampler};
pub use speculative::{
    Auto, Candidates, Draft, DraftPolicy, Drafter, MtpDrafter, PromptLookup, SpeculativeGeneration,
    SpeculativeStats, SuffixDecoding, speculative_generate, verify_rows,
};
pub use stop::{Stop, Stopped, TextStream};
pub use tokenizer::{StreamDecoder, Tokenizer};
pub use tokenizer_config::TokenizerConfig;

/// The version of this crate.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// The directory of `model`: a path, or a Hugging Face repository id (`org/name`) found
/// in the local cache (`$HF_HUB_CACHE`, else `$HF_HOME/hub`, else
/// `~/.cache/huggingface/hub`, as `huggingface_hub`): the snapshot `refs/main` names if it
/// has a `config.json`, otherwise the most recently modified snapshot with that file.
/// Resolution does not check the tokenizer or weights. Nothing is downloaded.
pub fn resolve(model: impl AsRef<Path>) -> Result<PathBuf> {
    Ok(inspection::select_checkpoint(model.as_ref(), None)?.0)
}

fn model_files(dir: &Path) -> Result<Vec<PathBuf>> {
    let io = |e| Error::Io(format!("{}: {e}", dir.display()));
    let mut files = Vec::new();
    for entry in std::fs::read_dir(dir).map_err(io)? {
        let path = entry.map_err(io)?.path();
        if path
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.starts_with("model") && n.ends_with(".safetensors"))
        {
            files.push(path);
        }
    }
    files.sort();
    Ok(files)
}

/// Loads a model and its tokenizer from a directory with `config.json`,
/// `model*.safetensors` files and a tokenizer ([`Tokenizer::from_dir`]; see [`resolve`] for
/// `model`).
///
/// Aligned weight files are memory-mapped without a copy. By default, selected tensors
/// in misaligned files are copied at load. A linear or embedding layer is quantized when
/// the checkpoint has its `scales` (as mlx-lm).
pub fn load(model: impl AsRef<Path>) -> Result<(Model, Tokenizer)> {
    let dir = resolve(model)?;
    let tokenizer = Tokenizer::from_dir(&dir)?;
    let config = TokenizerConfig::from_dir(&dir).unwrap_or_default();
    let mut model = load_model(dir)?;
    stop_at_eos(&mut model, &tokenizer, &config);
    Ok((model, tokenizer))
}

/// Adds the tokenizer's `eos_token` to the ids that end a generation, as in mlx-lm.
fn stop_at_eos(model: &mut Model, tokenizer: &Tokenizer, config: &TokenizerConfig) {
    let id = config
        .special_token("eos_token")
        .and_then(|t| tokenizer.token_id(t));
    let ids = &mut model.config.eos_token_ids;
    if let Some(id) = id.filter(|id| !ids.contains(id)) {
        ids.push(id);
    }
}

/// Whether mlx-lm's `sanitize` drops a checkpoint weight: vision and audio weights, and
/// Gemma 4's clipping ranges and the keys and values
/// of its KV-shared layers. [`load_model`] does not read them.
fn dropped(name: &str, config: &Config) -> bool {
    const TOWERS: [&str; 7] = [
        "vision_tower",
        "multi_modal_projector",
        "audio_tower",
        "embed_audio",
        "embed_vision",
        "vision_embedder",
        "visual",
    ];
    let bare = name.strip_prefix("model.").unwrap_or(name);
    if TOWERS.iter().any(|t| bare.starts_with(t)) {
        return true;
    }
    let Some(g) = &config.gemma else {
        return false;
    };
    const CLIPS: [&str; 5] = [
        "self_attn.rotary_emb",
        "input_max",
        "input_min",
        "output_max",
        "output_min",
    ];
    if CLIPS.iter().any(|c| name.contains(c)) {
        return true;
    }
    let first_shared = g.first_shared(config.num_hidden_layers);
    let layer = name
        .split_once("layers.")
        .and_then(|(_, rest)| rest.split('.').next())
        .and_then(|i| i.parse::<usize>().ok());
    layer.is_some_and(|i| i >= first_shared)
        && [
            ".self_attn.k_proj",
            ".self_attn.v_proj",
            ".self_attn.k_norm",
        ]
        .iter()
        .any(|s| name.contains(s))
}

/// mlx-lm's `sanitize` of hybrid and multimodal checkpoints: the language model's weights
/// under their text-model names (vision and audio weights dropped) and, in
/// Hugging Face checkpoints (convolutions stored `[C, 1, K]`), the convolutions as
/// `[C, K, 1]` and the zero-centred norm weights plus one.
fn sanitize(
    weights: BTreeMap<String, Array>,
    config: &mut Config,
) -> Result<BTreeMap<String, Array>> {
    let weights = match config.model_type.as_str() {
        "gpt_oss" => sanitize_gpt_oss(weights)?,
        "granitemoehybrid" | "lfm2" | "lfm2_moe" => sanitize_granite_lfm2(weights, config)?,
        _ => weights,
    };
    // Hugging Face's headless classes (`Qwen3Model`) save without the `model.` prefix, and
    // without a head, whatever the configuration says.
    let weights = match weights.contains_key("embed_tokens.weight") {
        true => {
            config.tie_word_embeddings = true;
            let named = weights.into_iter().map(|(k, v)| (format!("model.{k}"), v));
            named.collect()
        }
        false => weights,
    };
    let folded = config.qwen4.is_some() && model::qwen4::zero_centred(&weights);
    let mut weights: BTreeMap<String, Array> = weights
        .into_iter()
        .filter(|(k, _)| !dropped(k, config))
        .map(|(k, v)| {
            let k = match (
                k.strip_prefix("model.language_model."),
                k.strip_prefix("language_model."),
            ) {
                (Some(rest), _) => format!("model.{rest}"),
                (_, Some(rest)) => rest.to_owned(),
                _ => k,
            };
            let k = match k.strip_prefix("model.mtp.") {
                Some(rest) => format!("mtp.{rest}"),
                None => k,
            };
            (k, v)
        })
        .collect();
    if let Some(q) = &mut config.qwen4 {
        q.factors_apart = model::qwen4::factors_apart(&weights);
        weights = model::qwen4::sanitize(weights, q, (config.vocab_size, folded))?;
    }
    if let Some(g) = &config.gemma {
        for (k, v) in &mut weights {
            if g.zero_centred(k) {
                *v = v.add(1.0).check()?;
            }
        }
    }
    // Gemma 4's Hugging Face experts: `experts.gate_up_proj` (`[E, 2·I, D]`, gate then up)
    // and `experts.down_proj`, as mlx-lm's `switch_glu` weights.
    if config.gemma.is_some() {
        let fused: Vec<String> = weights
            .keys()
            .filter(|k| k.ends_with(".experts.gate_up_proj") || k.ends_with(".experts.down_proj"))
            .cloned()
            .collect();
        for key in fused {
            let v = weights.remove(&key).expect("listed");
            if let Some(base) = key.strip_suffix(".gate_up_proj") {
                let [gate, up] = v.split_n::<2>(-2);
                weights.insert(format!("{base}.switch_glu.gate_proj.weight"), gate.check()?);
                weights.insert(format!("{base}.switch_glu.up_proj.weight"), up.check()?);
            } else if let Some(base) = key.strip_suffix(".down_proj") {
                weights.insert(format!("{base}.switch_glu.down_proj.weight"), v);
            }
        }
    }
    // Hugging Face MoE checkpoints fuse each layer's expert gate and up projections
    // (`experts.gate_up_proj`, `[E, 2·I, D]`), as mlx-lm's `qwen3_5_moe.sanitize` splits.
    let fused: Vec<String> = weights
        .keys()
        .filter(|k| k.ends_with(".mlp.experts.gate_up_proj"))
        .cloned()
        .collect();
    for key in fused {
        let prefix = key.trim_end_matches("experts.gate_up_proj").to_owned();
        let mut gate_up = weights.remove(&key).expect("listed");
        // Qwen 3-VL stores its experts transposed (`[E, D, 2·I]`).
        let transposed = config.model_type == "qwen3_moe";
        let stored = |v: Array| match transposed {
            true => v.swapaxes(-1, -2),
            false => v,
        };
        gate_up = stored(gate_up);
        let [gate, up] = gate_up.split_n::<2>(-2);
        weights.insert(format!("{prefix}switch_mlp.up_proj.weight"), up.check()?);
        weights.insert(
            format!("{prefix}switch_mlp.gate_proj.weight"),
            gate.check()?,
        );
        if let Some(down) = weights.remove(&format!("{prefix}experts.down_proj")) {
            let down = stored(down).check()?;
            weights.insert(format!("{prefix}switch_mlp.down_proj.weight"), down);
        }
    }
    // Hugging Face Qwen 3 MoE checkpoints store each expert's projections separately
    // (`experts.{e}.{name}.weight`), stacked as mlx-lm's `qwen3_moe.sanitize` does.
    let first: Vec<String> = weights
        .keys()
        .filter(|k| k.ends_with(".mlp.experts.0.up_proj.weight"))
        .cloned()
        .collect();
    for key in first {
        let prefix = key.trim_end_matches("experts.0.up_proj.weight").to_owned();
        for name in ["up_proj", "down_proj", "gate_proj"] {
            let mut experts = Vec::new();
            while let Some(w) =
                weights.remove(&format!("{prefix}experts.{}.{name}.weight", experts.len()))
            {
                experts.push(w);
            }
            weights.insert(
                format!("{prefix}switch_mlp.{name}.weight"),
                nuvec::ops::stack(&experts, 0).check()?,
            );
        }
    }
    // Qwen 3.5's Hugging Face checkpoints (only): `[C, 1, K]` convolutions mark norm weights
    // stored zero-centred.
    let unsanitized = config.linear_attention.is_some()
        && config.qwen4.is_none()
        && weights
            .iter()
            .any(|(k, v)| k.contains("conv1d.weight") && v.shape().last() != Some(&1));
    if unsanitized {
        const NORMS: [&str; 8] = [
            ".input_layernorm.weight",
            ".post_attention_layernorm.weight",
            "model.norm.weight",
            ".q_norm.weight",
            ".k_norm.weight",
            "mtp.norm.weight",
            "mtp.pre_fc_norm_embedding.weight",
            "mtp.pre_fc_norm_hidden.weight",
        ];
        for (k, v) in &mut weights {
            if k.contains("conv1d.weight") && v.shape().last() != Some(&1) {
                *v = v.transpose([0, 2, 1]).check()?;
            } else if v.ndim() == 1 && NORMS.iter().any(|n| k.ends_with(n)) {
                *v = v.add(1.0).check()?;
            }
        }
    }
    Ok(weights)
}

/// mlx-lm's `granitemoehybrid.sanitize` and `lfm2.sanitize`: convolutions stored `[C, 1, K]`
/// as `[C, K, 1]`; Granite 4's experts (`input_linear` `[E, 2·I, D]`: gate then up;
/// `output_linear`) as `switch_mlp`, and a dense model's `shared_mlp` as its `mlp`; a
/// redundant `lm_head.weight` beside tied embeddings dropped; LFM2-MoE's `w1`/`w3`/`w2` as
/// `gate_proj`/`up_proj`/`down_proj` and its per-expert tensors stacked (`lfm2_moe.sanitize`).
fn sanitize_granite_lfm2(
    weights: BTreeMap<String, Array>,
    config: &Config,
) -> Result<BTreeMap<String, Array>> {
    let mut out = BTreeMap::new();
    // LFM2-MoE in Hugging Face's layout: `w1`/`w3`/`w2` names and one tensor per expert,
    // stacked as mlx-lm's `sanitize` stacks them.
    let lfm2_moe = config.model_type == "lfm2_moe";
    let mut experts: BTreeMap<String, Vec<(usize, Array)>> = BTreeMap::new();
    for (k, v) in weights {
        let k = match lfm2_moe {
            true => k
                .replace(".w1.weight", ".gate_proj.weight")
                .replace(".w3.weight", ".up_proj.weight")
                .replace(".w2.weight", ".down_proj.weight"),
            false => k,
        };
        if lfm2_moe
            && let Some((base, rest)) = k.split_once(".feed_forward.experts.")
            && let Some((e, proj)) = rest.split_once('.')
            && let Ok(e) = e.parse::<usize>()
        {
            let key = format!("{base}.feed_forward.switch_mlp.{proj}");
            experts.entry(key).or_default().push((e, v));
            continue;
        }
        let conv = k.ends_with("conv1d.weight") || k.ends_with(".conv.conv.weight");
        if conv && v.ndim() == 3 && v.shape()[2] != 1 {
            out.insert(k, v.transpose([0, 2, 1]).check()?);
        } else if k == "lm_head.weight" && config.tie_word_embeddings {
            continue;
        } else if let Some(base) = k.strip_suffix(".block_sparse_moe.input_linear.weight") {
            let [gate, up] = v.split_n::<2>(-2);
            let p = format!("{base}.block_sparse_moe.switch_mlp");
            out.insert(format!("{p}.gate_proj.weight"), gate.check()?);
            out.insert(format!("{p}.up_proj.weight"), up.check()?);
        } else if let Some(base) = k.strip_suffix(".block_sparse_moe.output_linear.weight") {
            out.insert(
                format!("{base}.block_sparse_moe.switch_mlp.down_proj.weight"),
                v,
            );
        } else if config.moe.is_none()
            && let Some(base) = k.strip_suffix(".shared_mlp.input_linear.weight")
        {
            let [gate, up] = v.split_n::<2>(0);
            out.insert(format!("{base}.mlp.gate_proj.weight"), gate.check()?);
            out.insert(format!("{base}.mlp.up_proj.weight"), up.check()?);
        } else if config.moe.is_none()
            && let Some(base) = k.strip_suffix(".shared_mlp.output_linear.weight")
        {
            out.insert(format!("{base}.mlp.down_proj.weight"), v);
        } else {
            out.insert(k, v);
        }
    }
    for (key, mut parts) in experts {
        parts.sort_by_key(|(e, _)| *e);
        let parts: Vec<Array> = parts.into_iter().map(|(_, v)| v).collect();
        out.insert(key, nuvec::ops::stack(&parts, 0).check()?);
    }
    Ok(out)
}

/// gpt-oss's Hugging Face experts as mlx-lm's `SwitchGLU` (`experts.{gate,up,down}_proj`):
/// the fused `gate_up_proj` interleaves gate and up rows. MXFP4 originals
/// (`*_blocks`/`*_scales`, `[E, 2·I, D / 32, 16]`) keep their packing, as mlx-lm's
/// `gpt_oss.sanitize` (blocks viewed as uint32 codes, E8M0 scales unchanged); full-precision
/// ones (transformers' layout, `gate_up_proj` `[E, D, 2·I]`, `down_proj` `[E, I, D]`) are
/// split along the last axis and transposed to MLX's `[E, out, in]`. Biases are split too.
fn sanitize_gpt_oss(weights: BTreeMap<String, Array>) -> Result<BTreeMap<String, Array>> {
    if weights.keys().any(|k| k.contains("experts.gate_proj.")) {
        return Ok(weights); // converted already (mlx-community)
    }
    // Every other entry along `axis`, from `first` (`v[..., first::2, ...]`); errors are
    // sticky and surface where the loader checks the weights.
    if let Some((k, v)) = weights
        .iter()
        .find(|(k, v)| k.contains("gate_up_proj") && v.ndim() < 2)
    {
        return Err(Error::InvalidArgument(format!(
            "{k}: {} dimensions, at least 2 expected",
            v.ndim()
        )));
    }
    let rows = |v: &Array, first: i32, axis: i32| -> Array {
        let n = v.shape()[(axis + v.ndim() as i32) as usize];
        v.take(&nuvec::ops::arange(first, n, 2), axis)
    };
    let mut out = BTreeMap::new();
    for (k, v) in weights {
        if let Some(prefix) = k.strip_suffix("gate_up_proj_bias") {
            out.insert(format!("{prefix}gate_proj.bias"), rows(&v, 0, -1));
            out.insert(format!("{prefix}up_proj.bias"), rows(&v, 1, -1));
        } else if let Some(prefix) = k.strip_suffix("down_proj_bias") {
            out.insert(format!("{prefix}down_proj.bias"), v);
        } else if let Some(prefix) = k.strip_suffix("gate_up_proj_blocks") {
            let codes = quant::mxfp4_from_hf_blocks(&v);
            out.insert(format!("{prefix}gate_proj.weight"), rows(&codes, 0, -2));
            out.insert(format!("{prefix}up_proj.weight"), rows(&codes, 1, -2));
        } else if let Some(prefix) = k.strip_suffix("gate_up_proj_scales") {
            out.insert(format!("{prefix}gate_proj.scales"), rows(&v, 0, -2));
            out.insert(format!("{prefix}up_proj.scales"), rows(&v, 1, -2));
        } else if let Some(prefix) = k.strip_suffix("down_proj_blocks") {
            out.insert(
                format!("{prefix}down_proj.weight"),
                quant::mxfp4_from_hf_blocks(&v),
            );
        } else if let Some(prefix) = k.strip_suffix("down_proj_scales") {
            out.insert(format!("{prefix}down_proj.scales"), v);
        } else if let Some(prefix) = k.strip_suffix("experts.gate_up_proj") {
            let t = |a: Array| a.transpose([0, 2, 1]);
            out.insert(
                format!("{prefix}experts.gate_proj.weight"),
                t(rows(&v, 0, -1)),
            );
            out.insert(
                format!("{prefix}experts.up_proj.weight"),
                t(rows(&v, 1, -1)),
            );
        } else if let Some(prefix) = k.strip_suffix("experts.down_proj") {
            out.insert(
                format!("{prefix}experts.down_proj.weight"),
                v.transpose([0, 2, 1]),
            );
        } else {
            out.insert(k, v);
        }
    }
    Ok(out)
}

/// The quantization a layer's tensors were packed with (mlx-lm's `infer_quant_config`):
/// uint8 scales mean a floating-point mode, told apart by the packed codes per group (2 for
/// nvfp4, 4 for mxfp4, 8 for mxfp8); other scales are affine. The words per group give bits
/// times group size: the config's settings if they fit, else its group size with other bits,
/// else its bits with another group size.
fn infer_quant(weight: &Array, scales: &Array, default: Quant) -> Quant {
    let last = |a: &Array| a.shape().last().copied().unwrap_or(0);
    let (packed, groups) = (last(weight), last(scales).max(1));
    if scales.dtype() != nuvec::DType::U8 {
        let default = match default.mode {
            QuantMode::Affine => default,
            _ => Quant::default(),
        };
        let bits_per_group = packed / groups * 32;
        let bits = bits_per_group / default.group_size.max(1);
        return if bits * default.group_size == bits_per_group && matches!(bits, 2..=6 | 8) {
            Quant { bits, ..default }
        } else {
            Quant {
                group_size: bits_per_group / default.bits.max(1),
                ..default
            }
        };
    }
    match packed / groups {
        2 => Quant::new(QuantMode::Nvfp4),
        8 => Quant::new(QuantMode::Mxfp8),
        _ => Quant::new(QuantMode::Mxfp4),
    }
}

/// Loads a model (without its tokenizer) from a directory with `config.json` and
/// `model*.safetensors` files, as [`load`]. Aligned files are memory-mapped; misaligned
/// ones (as MLX writes them) are read in parallel, so their weights are in memory when it
/// returns, as mlx-lm evaluates its weights when it loads. Vision weights are not read, a
/// multi-token-prediction head only where [`Model::generate`] can draft with it, and
/// Qwen 4's n-gram tables stay in their files. Nothing runs through the model: [`Model::warm_up`] builds its kernels before a latency-sensitive first prompt.
/// A `generation_config.json` adds its end-of-sequence ids ([`Config::from_file`]); a
/// config without `tie_word_embeddings` is tied when the checkpoint has no `lm_head`.
pub fn load_model(dir: impl AsRef<Path>) -> Result<Model> {
    load_model_with(dir.as_ref(), None)
}

/// Decides a pipeline stage from the configuration and the checkpoint's tensors (names and
/// sizes from the headers) before any weight is read.
pub(crate) type StagePlan<'a> =
    &'a dyn Fn(&Config, &[nuvec_io::TensorInfo]) -> Result<pipeline::Stage>;

/// [`load_model`], or with `stage`, only that stage's tensors (the others stay unloaded).
pub(crate) fn load_model_with(dir: &Path, stage: Option<StagePlan<'_>>) -> Result<Model> {
    let (mut config, tie_set) = Config::read(&dir.join("config.json"))?;
    let files = model_files(dir)?;
    if files.is_empty() {
        return Err(Error::InvalidArgument(format!(
            "{}: no model*.safetensors files",
            dir.display()
        )));
    }
    // A pipeline stage: decided from the headers, then only its tensors are read.
    let mut has_head = None;
    let stage = match stage {
        Some(plan) => {
            let mut index = Vec::new();
            for file in &files {
                index.extend(nuvec_io::safetensors_tensors(file)?);
            }
            index.retain(|t| !dropped(&t.name, &config));
            has_head = Some(index.iter().any(|t| t.name == "lm_head.weight"));
            if !tie_set {
                config.tie_word_embeddings = has_head == Some(false);
            }
            Some(plan(&config, &index)?)
        }
        None => None,
    };
    let ngrams = config.qwen4.as_ref().and_then(|q| q.ngrams.clone());
    let keep = |k: &str| {
        !dropped(k, &config)
            && !(ngrams.is_some() && model::qwen4::in_tables(k))
            && stage
                .as_ref()
                .is_none_or(|s| pipeline::in_stage(k, s, config.tie_word_embeddings))
    };
    let mut weights: BTreeMap<String, Array> = BTreeMap::new();
    // `NUVEC_ALIGNED_CACHE`: misaligned checkpoints (mlx-community's) load from aligned
    // copies there, mapped without a copy after the first load.
    let cache = std::env::var_os("NUVEC_ALIGNED_CACHE").filter(|d| !d.is_empty());
    for file in &files {
        // Weights `sanitize` drops are not read (mlx-lm never evaluates them either).
        let loaded = match &cache {
            Some(dir) => nuvec_io::load_safetensors_cached(file, dir, keep)?,
            None => nuvec_io::load_safetensors_filtered(file, keep)?,
        };
        weights.extend(loaded.tensors);
    }
    let mut weights = sanitize(weights, &mut config)?;
    // AWQ and GPTQ packings in MLX's affine layout.
    if let Some(q) = &config.quantization
        && let Some(format) = q.packed
    {
        weights = quant::convert_packed(weights, format, q.default)?;
    }
    // Without `tie_word_embeddings` (Hugging Face's default is tied), a checkpoint
    // without an output head is tied.
    if !tie_set {
        config.tie_word_embeddings =
            !has_head.unwrap_or_else(|| weights.contains_key("lm_head.weight"));
    }
    // mlx-lm's `sanitize`: drop precomputed rotary frequencies and tied heads.
    weights.retain(|name, _| !name.contains("rotary_emb.inv_freq"));
    if config.tie_word_embeddings {
        weights.retain(|name, _| !name.starts_with("lm_head."));
    }
    let quantization = config.quantization.clone();
    // mlx-lm's rule: a layer the config names takes its entry; any other layer with scales is
    // recognised from its tensors (`infer_quant_config`), with a global scale when the
    // checkpoint has one.
    let quantized = |path: &str| -> Option<LayerQuant> {
        let q = quantization.as_ref()?;
        if let Some(entry) = q.for_layer(path) {
            return Some(entry.clone());
        }
        let scales = weights.get(&format!("{path}.scales"))?;
        let weight = weights.get(&format!("{path}.weight"))?;
        Some(LayerQuant {
            path: path.to_owned(),
            quant: Some(infer_quant(weight, scales, q.default)),
            global_scale: weights.contains_key(&format!("{path}.global_scale")),
        })
    };
    let mut model = Model::new(&config, &quantized)?;
    if let Some(n) = &ngrams {
        let tables = model::qwen4::FileTables::open(&files, n, &|path, weight, scales| {
            let q = quantization.as_ref()?;
            // The tables take the settings of the shards they are stored as.
            let shard = path.replace(".ngram_embedding.", ".ngram_embedding.shards.");
            let entry = q.for_layer(path).or_else(|| q.for_layer(&shard));
            entry.cloned().or_else(|| {
                scales.map(|_| LayerQuant {
                    path: weight.name.clone(),
                    quant: Some(q.default),
                    global_scale: false,
                })
            })
        })?;
        model.attach_tables(tables);
    }
    // Multi-token-prediction weights (original checkpoints keep them): the head is built
    // when they are present.
    if config.mtp_layers > 0
        && (weights.contains_key("mtp.fc.weight") || weights.contains_key("mtp.fc_hidden.weight"))
    {
        model.build_mtp(&quantized)?;
    } else {
        weights.retain(|k, _| !k.starts_with("mtp."));
    }
    match stage {
        // The other stages' parameters stay unloaded placeholders (no memory).
        Some(mut stage) => {
            model.load_weights_partial(weights)?;
            pipeline::share_activations(&model, &mut stage)?;
            model.set_stage(stage);
        }
        None => model.load_weights(weights)?,
    }
    // Evaluation mode, as `mlx_lm.load` leaves models (dropout in LoRA layers is off;
    // `model.train(true)` switches it on for fine-tuning).
    model.train(false);
    Ok(model)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unnamed_layers_take_their_format_from_their_tensors() {
        let zeros = |n: i32, dtype| nuvec::ops::zeros([8, n], dtype);
        let default = Quant::default();
        // Input width, bits and group size of a layer in a checkpoint of 4 bits and groups of 64.
        for (width, bits, group_size) in [
            (512, 4, 64),
            (512, 8, 64),
            (512, 6, 64),
            (512, 2, 64),
            (512, 4, 128),
        ] {
            let weight = zeros(width * bits / 32, nuvec::DType::U32);
            let scales = zeros(width / group_size, nuvec::DType::F16);
            let got = infer_quant(&weight, &scales, default);
            assert_eq!(
                got.bits * got.group_size,
                bits * group_size,
                "{bits} {group_size}"
            );
            if group_size == default.group_size {
                assert_eq!(got.bits, bits);
            }
        }
    }
}
