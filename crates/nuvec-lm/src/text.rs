//! Single-request generation with stop-aware text decoding.
use crate::{FinishReason, GenerateOptions, Generation, Model, TextStream, Tokenizer, generate};
use nuvec::{Error, Result};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// An explicit prompt format. Raw text never invokes a template.
pub enum Prompt<'a> {
    /// Encode the input verbatim.
    Raw(&'a str),
    /// Render a user message with the checkpoint's template.
    #[cfg(feature = "chat")]
    Chat(&'a str),
}

/// A model, tokenizer and optional chat template loaded from one local snapshot.
pub struct LocalModel {
    model: Model,
    tokenizer: Arc<Tokenizer>,
    #[cfg(feature = "chat")]
    template: Result<Option<crate::ChatTemplate>>,
}
impl LocalModel {
    /// Open a directory or locally cached repository ID. No downloads.
    /// Template errors are deferred until chat is requested.
    pub fn open(source: &str) -> Result<Self> {
        let dir = crate::resolve(source)?;
        for file in ["config.json", "tokenizer.json"] {
            if !dir.join(file).is_file() {
                return Err(Error::InvalidArgument(format!(
                    "{}: no {file}; a model directory holds config.json, tokenizer.json and \
                     model*.safetensors, as mlx-community checkpoints do",
                    dir.display()
                )));
            }
        }
        let tokenizer = Tokenizer::from_file(dir.join("tokenizer.json"))?;
        #[cfg(feature = "chat")]
        let template = crate::TokenizerConfig::from_dir(&dir).and_then(|c| {
            if c.templates.is_empty() {
                Ok(None)
            } else {
                crate::ChatTemplate::from_config(&c).map(Some)
            }
        });
        Ok(Self {
            model: crate::load_model(dir)?,
            tokenizer: Arc::new(tokenizer),
            #[cfg(feature = "chat")]
            template,
        })
    }
    /// Download a Hub model (once; later calls read the cache) and open it, e.g.
    /// `LocalModel::from_hub("mlx-community/Qwen3-0.6B-4bit")`. See [`crate::hub`].
    #[cfg(unix)]
    pub fn from_hub(repo: &str) -> Result<Self> {
        Self::from_hub_with(repo, &crate::hub::Options::default())
    }
    /// [`LocalModel::from_hub`] with a revision, store, transport or progress callback.
    #[cfg(unix)]
    pub fn from_hub_with(repo: &str, options: &crate::hub::Options) -> Result<Self> {
        let dir = crate::hub::download(repo, options)?;
        Self::open(&dir.to_string_lossy())
    }
    /// Underlying model for token-level generation.
    pub fn model(&self) -> &Model {
        &self.model
    }
    /// Mutable model access for attaching adapters.
    pub fn model_mut(&mut self) -> &mut Model {
        &mut self.model
    }
    /// The checkpoint tokenizer, including its stop-token vocabulary.
    pub fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }
    /// The optional chat template captured at open time.
    #[cfg(feature = "chat")]
    pub fn template(&self) -> Result<Option<&crate::ChatTemplate>> {
        self.template
            .as_ref()
            .map(Option::as_ref)
            .map_err(Clone::clone)
    }
    /// Stream nonempty UTF-8 fragments. Drop the iterator to abandon the request.
    pub fn stream_text(
        &self,
        prompt: Prompt<'_>,
        options: GenerateOptions,
    ) -> Result<TextGeneration<'_>> {
        let ids = match prompt {
            Prompt::Raw(s) => self.tokenizer.encode(s),
            #[cfg(feature = "chat")]
            Prompt::Chat(s) => {
                let template = self.template()?.ok_or_else(|| {
                    Error::InvalidArgument(
                        "this checkpoint has no chat template; use Prompt::Raw, or add \
                         chat_template.jinja to the model directory"
                            .into(),
                    )
                })?;
                crate::chat::prompt_ids(
                    Some(template),
                    &self.tokenizer,
                    s,
                    None,
                    None,
                    crate::RenderOptions::new(),
                )?
            }
        };
        self.stream_ids(&ids, options)
    }
    /// Decode a pre-tokenized prompt, for example after rendering a multi-turn chat.
    pub fn stream_ids(&self, ids: &[u32], options: GenerateOptions) -> Result<TextGeneration<'_>> {
        let decoder = TextStream::shared(self.tokenizer.clone(), &options);
        let start = Instant::now();
        let tokens = generate(&self.model, ids, options)?;
        Ok(TextGeneration {
            tokens,
            decoder,
            prompt_tokens: ids.len(),
            ids: Vec::new(),
            done: false,
            reason: None,
            start,
            first: None,
            last: None,
            first_text: None,
        })
    }
    /// Collect exactly the fragments emitted by [Self::stream_text].
    pub fn generate_text(
        &self,
        prompt: Prompt<'_>,
        options: GenerateOptions,
    ) -> Result<Completion> {
        let mut stream = self.stream_text(prompt, options)?;
        let mut text = String::new();
        for part in stream.by_ref() {
            text.push_str(&part?);
        }
        let finish_reason = stream
            .reason
            .take()
            .ok_or_else(|| Error::Backend("generation ended without a reason".into()))?;
        Ok(Completion {
            text,
            prompt_tokens: stream.prompt_tokens,
            generated_tokens: stream.ids.len(),
            finish_reason,
        })
    }
}
/// Collected answer and token-level termination details.
#[derive(Debug)]
pub struct Completion {
    /// Decoded output excluding any stop sequence.
    pub text: String,
    /// Number of input IDs, including any chat formatting.
    pub prompt_tokens: usize,
    /// Count of token IDs yielded by the underlying generator.
    pub generated_tokens: usize,
    /// Why generation finished.
    pub finish_reason: FinishReason,
}
/// UTF-8 stream. A chunk may span several tokens or end inside a decoded token.
pub struct TextGeneration<'a> {
    tokens: Generation<'a>,
    decoder: TextStream<'static>,
    prompt_tokens: usize,
    ids: Vec<u32>,
    done: bool,
    reason: Option<FinishReason>,
    start: Instant,
    first: Option<Duration>,
    last: Option<Duration>,
    first_text: Option<Duration>,
}
impl TextGeneration<'_> {
    /// Number of input IDs including any chat formatting, available before iteration.
    pub fn prompt_tokens(&self) -> usize {
        self.prompt_tokens
    }

    /// Available on successful exhaustion, including a zero-length response.
    pub fn finish_reason(&self) -> Option<&FinishReason> {
        self.reason.as_ref()
    }
    /// Number of [`TextGeneration::token_ids`].
    pub fn generated_tokens(&self) -> usize {
        self.ids.len()
    }
    /// IDs yielded so far, including those whose text is suppressed by string stops.
    pub fn token_ids(&self) -> &[u32] {
        &self.ids
    }
    /// This stream holding its own handle to the model (the weights are shared), so that it
    /// can outlive the [`LocalModel`], for example inside a binding's object.
    pub fn into_owned(self) -> TextGeneration<'static> {
        TextGeneration {
            tokens: self.tokens.into_owned(),
            decoder: self.decoder,
            prompt_tokens: self.prompt_tokens,
            ids: self.ids,
            done: self.done,
            reason: self.reason,
            start: self.start,
            first: self.first,
            last: self.last,
            first_text: self.first_text,
        }
    }
    /// Time from generator creation through first token readback, excluding tokenization.
    pub fn first_token_time(&self) -> Option<Duration> {
        self.first
    }
    /// Elapsed time until the first nonempty fragment, including any wait between polls.
    /// Uses the same start as [Self::first_token_time]. Empty answers return `None`.
    pub fn first_text_time(&self) -> Option<Duration> {
        self.first_text
    }
    /// Prompt tokens per second: the prompt length over [Self::first_token_time], as
    /// mlx-lm's `prompt_tps`. Zero before the first token.
    pub fn prompt_tps(&self) -> f64 {
        self.first.map_or(0.0, |t| {
            self.prompt_tokens as f64 / t.as_secs_f64().max(1e-9)
        })
    }
    /// Tokens per second after the first, as mlx-lm's `generation_tps`. Zero until two
    /// tokens have arrived.
    pub fn generation_tps(&self) -> f64 {
        match (self.first, self.last) {
            (Some(first), Some(last)) if self.ids.len() > 1 => {
                (self.ids.len() - 1) as f64 / (last - first).as_secs_f64().max(1e-9)
            }
            _ => 0.0,
        }
    }
}
impl Iterator for TextGeneration<'_> {
    type Item = Result<String>;
    fn next(&mut self) -> Option<Self::Item> {
        while !self.done {
            let part = match self.tokens.next() {
                Some(Ok(id)) => {
                    let now = self.start.elapsed();
                    self.first.get_or_insert(now);
                    self.last = Some(now);
                    self.ids.push(id);
                    self.decoder.push(id)
                }
                Some(Err(e)) => {
                    self.done = true;
                    return Some(Err(e));
                }
                None => {
                    self.done = true;
                    self.reason = self.tokens.finish_reason().cloned();
                    self.decoder.finish()
                }
            };
            if !part.is_empty() {
                self.first_text.get_or_insert_with(|| self.start.elapsed());
                return Some(Ok(part));
            }
        }
        None
    }
}
impl std::iter::FusedIterator for TextGeneration<'_> {}
