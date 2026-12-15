//! Single-request generation with stop-aware text decoding.
use crate::{FinishReason, GenerateOptions, Generation, Model, TextStream, Tokenizer, generate};
use nuvec::{Error, Result};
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
    tokenizer: Tokenizer,
    #[cfg(feature = "chat")]
    template: Result<Option<crate::ChatTemplate>>,
}
impl LocalModel {
    /// Open a directory or locally cached repository ID. No downloads.
    /// Template errors are deferred until chat is requested.
    pub fn open(source: &str) -> Result<Self> {
        let dir = crate::resolve(source)?;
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
            tokenizer,
            #[cfg(feature = "chat")]
            template,
        })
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
                    Error::InvalidArgument("chat requires a checkpoint template".into())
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
        let decoder = TextStream::new(&self.tokenizer, &options);
        let start = Instant::now();
        let tokens = generate(&self.model, ids, options)?;
        Ok(TextGeneration {
            tokens,
            decoder,
            count: 0,
            done: false,
            reason: None,
            start,
            first: None,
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
            generated_tokens: stream.count,
            finish_reason,
        })
    }
}
/// Collected answer and token-level termination details.
#[derive(Debug)]
pub struct Completion {
    /// Decoded output excluding any stop sequence.
    pub text: String,
    /// Count of token IDs yielded by the underlying generator.
    pub generated_tokens: usize,
    /// Why generation finished.
    pub finish_reason: FinishReason,
}
/// UTF-8 stream. A chunk may span several tokens or end inside a decoded token.
pub struct TextGeneration<'a> {
    tokens: Generation<'a>,
    decoder: TextStream<'a>,
    count: usize,
    done: bool,
    reason: Option<FinishReason>,
    start: Instant,
    first: Option<Duration>,
    first_text: Option<Duration>,
}
impl TextGeneration<'_> {
    /// Available on successful exhaustion, including a zero-length response.
    pub fn finish_reason(&self) -> Option<&FinishReason> {
        self.reason.as_ref()
    }
    /// IDs yielded so far, including those whose text is suppressed by string stops.
    pub fn generated_tokens(&self) -> usize {
        self.count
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
}
impl Iterator for TextGeneration<'_> {
    type Item = Result<String>;
    fn next(&mut self) -> Option<Self::Item> {
        while !self.done {
            let part = match self.tokens.next() {
                Some(Ok(id)) => {
                    if self.count == 0 {
                        self.first = Some(self.start.elapsed());
                    }
                    self.count += 1;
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
