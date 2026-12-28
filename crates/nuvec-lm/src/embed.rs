//! Embeddings: one vector per text, for search and comparison.

use crate::tokenizer_config::read_json;
use crate::{LocalModel, Model};
use nuvec::{Array, DType, Error, Result, async_eval, ops};
use nuvec_io::json::Json;
use std::{collections::BTreeMap, path::Path};

/// The tokens that run in one pass, padding included. Larger passes were no faster.
const GROUP: usize = 2048;

/// How [`LocalModel::embed`] makes its vectors.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct EmbedOptions {
    /// The checkpoint's name for the instruction in front of every text
    /// (`config_sentence_transformers.json`): Qwen3-Embedding wants `"query"` for questions
    /// and nothing for passages. `None`: the checkpoint's default, usually none.
    pub prompt: Option<String>,
    /// Keep this many features of each vector, for a smaller index. The model must be trained
    /// for it (Matryoshka), as Qwen3-Embedding is.
    pub dimensions: Option<usize>,
}

/// The vectors of [`LocalModel::embed`].
#[derive(Debug, Clone)]
pub struct Embeddings {
    /// One float32 row of length 1 per text, `[texts, features]`. The product of two rows is
    /// their cosine similarity.
    pub vectors: Array,
    /// Tokens read, instructions and special tokens included.
    pub tokens: usize,
}

/// What a checkpoint says about its embeddings.
#[derive(Debug)]
pub(crate) struct Recipe {
    prompts: BTreeMap<String, String>,
    default: Option<String>,
    longest: usize,
}

fn unsupported(what: impl std::fmt::Display) -> Error {
    Error::InvalidArgument(format!(
        "embeddings of this checkpoint need {what}; nuvec embeds with causal decoders that \
         pool the last token, such as Qwen3-Embedding"
    ))
}

impl Recipe {
    pub(crate) fn from_dir(dir: &Path) -> Result<Self> {
        let config = read_json(&dir.join("config.json"))?.unwrap_or(Json::Null);
        let text = config.get("text_config").unwrap_or(&config);
        let bidirectional = |c: &Json| {
            c.get("use_bidirectional_attention").and_then(Json::as_bool) == Some(true)
                || c.get("is_causal").and_then(Json::as_bool) == Some(false)
        };
        let named = config
            .get("architectures")
            .and_then(Json::as_array)
            .into_iter()
            .flatten()
            .filter_map(Json::as_str)
            .any(|a| a.contains("Bidirectional"));
        if named || bidirectional(&config) || bidirectional(text) {
            return Err(unsupported("attention in both directions"));
        }
        let modules = read_json(&dir.join("modules.json"))?;
        for module in modules.iter().filter_map(Json::as_array).flatten() {
            let kind = module.get("type").and_then(Json::as_str).unwrap_or("");
            let kind = kind.rsplit('.').next().unwrap_or(kind);
            if !["Transformer", "Pooling", "Normalize"].contains(&kind) {
                return Err(unsupported(format_args!("a `{kind}` layer")));
            }
        }
        if let Some(Json::Object(pooling)) = read_json(&dir.join("1_Pooling/config.json"))? {
            let other = pooling.iter().find(|(key, on)| {
                key.starts_with("pooling_mode_")
                    && key.as_str() != "pooling_mode_lasttoken"
                    && on.as_bool() == Some(true)
            });
            if let Some((key, _)) = other {
                return Err(unsupported(format_args!("`{key}`")));
            }
        }
        let sentence = read_json(&dir.join("config_sentence_transformers.json"))?;
        let sentence = sentence.as_ref();
        let prompts = match sentence.and_then(|s| s.get("prompts")) {
            Some(Json::Object(prompts)) => prompts
                .iter()
                .filter_map(|(name, text)| Some((name.to_string(), text.as_str()?.to_owned())))
                .collect(),
            _ => BTreeMap::new(),
        };
        Ok(Self {
            prompts,
            default: sentence
                .and_then(|s| s.get("default_prompt_name"))
                .and_then(Json::as_str)
                .map(str::to_owned),
            longest: text
                .get("max_position_embeddings")
                .and_then(Json::as_f64)
                .map_or(usize::MAX, |n| n as usize),
        })
    }

    fn prompt(&self, name: Option<&str>) -> Result<&str> {
        let Some(name) = name.or(self.default.as_deref()) else {
            return Ok("");
        };
        self.prompts.get(name).map(String::as_str).ok_or_else(|| {
            let known: Vec<_> = self.prompts.keys().map(String::as_str).collect();
            Error::InvalidArgument(match known.is_empty() {
                true => format!(
                    "prompt {name:?}: the checkpoint names no prompts; put the instruction in \
                     front of the text"
                ),
                false => format!("prompt {name:?}: the checkpoint has {}", known.join(", ")),
            })
        })
    }
}

impl LocalModel {
    /// One vector per text, from an embedding checkpoint such as
    /// `mlx-community/Qwen3-Embedding-0.6B-4bit-DWQ`: the state of its last token, scaled to
    /// length 1. Texts of similar length run together. Rows are in the texts' order.
    ///
    /// A text longer than the model reads is an error, as is a checkpoint that makes its
    /// vectors in another way. A chat model gives vectors too, but poor ones.
    pub fn embed(&self, texts: &[impl AsRef<str>], options: &EmbedOptions) -> Result<Embeddings> {
        let recipe = self.recipe.as_ref().map_err(Clone::clone)?;
        let prompt = recipe.prompt(options.prompt.as_deref())?;
        let mut rows = Vec::with_capacity(texts.len());
        for (i, text) in texts.iter().enumerate() {
            let ids = self
                .tokenizer()
                .encode(&format!("{prompt}{}", text.as_ref()));
            if ids.is_empty() || ids.len() > recipe.longest {
                return Err(Error::InvalidArgument(format!(
                    "text {i} has {} tokens; the model reads 1 to {}",
                    ids.len(),
                    recipe.longest
                )));
            }
            rows.push(ids);
        }
        Ok(Embeddings {
            tokens: rows.iter().map(Vec::len).sum(),
            vectors: self.model().embed_rows(&rows, options.dimensions)?,
        })
    }
}

impl Model {
    /// The unit vectors of token rows, in their order.
    fn embed_rows(&self, rows: &[Vec<u32>], dimensions: Option<usize>) -> Result<Array> {
        if self.stage().is_some() {
            return Err(Error::InvalidArgument(
                "a pipelined model does not embed".into(),
            ));
        }
        let width = self.config.hidden_size;
        let kept = dimensions.unwrap_or(width);
        if !(1..=width).contains(&kept) {
            return Err(Error::InvalidArgument(format!(
                "dimensions {kept}: the model has 1 to {width}"
            )));
        }
        if rows.is_empty() {
            return ops::zeros([0, kept], DType::F32).check();
        }
        let mut order: Vec<usize> = (0..rows.len()).collect();
        order.sort_by_key(|&i| std::cmp::Reverse(rows[i].len()));
        let mut groups: Vec<Array> = Vec::new();
        let mut rest = &order[..];
        while let Some(&first) = rest.first() {
            let longest = rows[first].len();
            let (group, later) = rest.split_at((GROUP / longest).clamp(1, rest.len()));
            rest = later;
            // No token sees a later one, so the padding needs no mask.
            let mut ids = vec![0u32; group.len() * longest];
            let mut last = Vec::with_capacity(group.len());
            for (row, (&i, ids)) in group.iter().zip(ids.chunks_mut(longest)).enumerate() {
                ids[..rows[i].len()].copy_from_slice(&rows[i]);
                last.push((row * longest + rows[i].len() - 1) as u32);
            }
            let ids = Array::from_slice(&ids, [group.len(), longest]);
            let hidden = self.head_input(&self.forward_hidden_uncached(&ids));
            let states = ops::take(
                &hidden.reshape([-1, width as i32]),
                &Array::from_slice(&last, [last.len()]),
                0,
            );
            let states = states.i((.., ..kept as i32)).astype(DType::F32);
            let vectors = &states / states.square().sum_keepdims(-1).sqrt();
            async_eval(&vectors)?;
            // One group runs while the next is prepared.
            if let Some(before) = groups.last() {
                before.eval()?;
            }
            groups.push(vectors);
        }
        let mut place = vec![0u32; rows.len()];
        for (at, &i) in order.iter().enumerate() {
            place[i] = at as u32;
        }
        let vectors = ops::take(
            &ops::concatenate(&groups, 0),
            &Array::from_slice(&place, [place.len()]),
            0,
        );
        vectors.eval()?;
        Ok(vectors)
    }
}
