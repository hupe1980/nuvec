//! Single-request generation: text, or the parts of a chat answer.
#[cfg(feature = "chat")]
use crate::output::{Output, OutputEvent, OutputFormat, OutputParser, Specials, ToolFormat};
use crate::{
    FinishReason, GenerateOptions, Model, SpeculativeStats, TextStream, TokenGeneration, Tokenizer,
};
use nuvec::{Error, Result};
use std::sync::Arc;
use std::task::{Context, Poll, ready};
use std::time::{Duration, Instant};

/// Whether the model calls a tool ([`LocalModel::tool_calls`]).
#[cfg(feature = "constrain")]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ToolChoice<'a> {
    /// If it wants to, once or several times, after text or without.
    #[default]
    Auto,
    /// One or more times, and nothing else.
    Required,
    /// The tool of this name, once, and nothing else.
    Tool(&'a str),
}

/// `"auto"`, `"required"` or a tool's name.
#[cfg(feature = "constrain")]
impl<'a> From<&'a str> for ToolChoice<'a> {
    fn from(name: &'a str) -> Self {
        match name {
            "auto" => Self::Auto,
            "required" => Self::Required,
            name => Self::Tool(name),
        }
    }
}

/// A model, tokenizer and optional chat template loaded from one local snapshot.
pub struct LocalModel {
    model: Model,
    tokenizer: Arc<Tokenizer>,
    special_tokens: Vec<(String, String)>,
    pub(crate) recipe: Result<crate::embed::Recipe>,
    /// The tokens it reads at most.
    pub(crate) longest: usize,
    #[cfg(feature = "chat")]
    template: Result<Option<crate::ChatTemplate>>,
    #[cfg(feature = "chat")]
    format: OutputFormat,
    #[cfg(feature = "chat")]
    specials: Arc<Specials>,
    /// Built when the first grammar is compiled.
    #[cfg(feature = "constrain")]
    grammars: std::sync::OnceLock<Result<crate::constrain::GrammarCompiler>>,
}
impl LocalModel {
    /// Open a directory or locally cached repository ID. No downloads.
    /// Template errors are deferred until chat is requested.
    pub fn open(source: impl AsRef<std::path::Path>) -> Result<Self> {
        let dir = crate::resolve(source)?;
        for file in ["config.json", "tokenizer.json"] {
            let tiktoken = file != "config.json" && dir.join("tiktoken.model").is_file();
            if !dir.join(file).is_file() && !tiktoken {
                return Err(Error::InvalidArgument(format!(
                    "{}: no {file}; a model directory holds config.json, tokenizer.json and \
                     model*.safetensors, as mlx-community checkpoints do",
                    dir.display()
                )));
            }
        }
        let tokenizer = Tokenizer::from_dir(&dir)?;
        let config = crate::TokenizerConfig::from_dir(&dir);
        let recipe = crate::embed::Recipe::from_dir(&dir);
        // The loader names what is wrong with a configuration best.
        let mut model = crate::load_model(&dir)?;
        let longest = crate::embed::longest(&dir)?;
        if let Ok(config) = &config {
            crate::stop_at_eos(&mut model, &tokenizer, config);
        }
        #[cfg(feature = "chat")]
        let format = {
            let sources: String = config
                .iter()
                .flat_map(|c| c.templates.iter().map(|(_, source)| source.as_str()))
                .collect();
            let mut format = OutputFormat::detect(Some(&sources), &tokenizer);
            let named = config.iter().find_map(|c| c.tool_parser.as_deref());
            format.tools = named.and_then(ToolFormat::from_name).or(format.tools);
            format
        };
        let special_tokens = config
            .as_ref()
            .map_or_else(|_| Vec::new(), |c| c.special_tokens.clone());
        #[cfg(feature = "chat")]
        let template = config.and_then(|c| {
            if c.templates.is_empty() {
                Ok(None)
            } else {
                crate::ChatTemplate::from_config(&c).map(Some)
            }
        });
        Ok(Self {
            model,
            special_tokens,
            recipe,
            longest,
            #[cfg(feature = "chat")]
            specials: Arc::new(Specials::of(&tokenizer)),
            tokenizer: Arc::new(tokenizer),
            #[cfg(feature = "chat")]
            template,
            #[cfg(feature = "chat")]
            format,
            #[cfg(feature = "constrain")]
            grammars: Default::default(),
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
        Self::open(dir)
    }
    /// Underlying model for token-level generation.
    pub fn model(&self) -> &Model {
        &self.model
    }
    /// Attaches the adapter directory that `nuvec lora` or `mlx_lm.lora` wrote.
    pub fn load_adapter(&mut self, dir: impl AsRef<std::path::Path>) -> Result<()> {
        crate::lora::load_adapters(dir, &mut self.model)?;
        nuvec_nn::Module::train(&mut self.model, false);
        Ok(())
    }
    /// Mutable model access.
    pub fn model_mut(&mut self) -> &mut Model {
        &mut self.model
    }
    /// The checkpoint's `bos_token`, `eos_token`, `pad_token`, … and its id.
    pub fn special_token(&self, name: &str) -> Option<(String, u32)> {
        let (_, token) = self.special_tokens.iter().find(|(n, _)| n == name)?;
        Some((token.clone(), self.tokenizer.token_id(token)?))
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
    #[cfg(feature = "chat")]
    fn required_template(&self) -> Result<&crate::ChatTemplate> {
        self.template()?.ok_or_else(|| {
            Error::InvalidArgument(
                "this checkpoint has no chat template; pass the prompt as text, or add \
                 chat_template.jinja to the model directory"
                    .into(),
            )
        })
    }
    /// Compiles `grammar` for this model, for [`GenerateOptions::constraint`]. The first call
    /// also reads the vocabulary, which takes a fraction of a second.
    #[cfg(feature = "constrain")]
    pub fn constraint(&self, grammar: &crate::Grammar) -> Result<crate::Constraint> {
        self.grammars
            .get_or_init(|| {
                let eos = &self.model.config.eos_token_ids;
                crate::constrain::GrammarCompiler::new(&self.tokenizer, eos)
            })
            .as_ref()
            .map_err(Clone::clone)?
            .compile(grammar)
    }
    /// The [`Constraint`](crate::Constraint) that holds the model's calls to the schemas of
    /// `tools`, and makes it call as `choice` says.
    #[cfg(feature = "constrain")]
    pub fn tool_calls(
        &self,
        tools: &[nuvec_io::json::Json],
        choice: ToolChoice<'_>,
    ) -> Result<crate::Constraint> {
        let only = match choice {
            ToolChoice::Tool(name) => Some(name),
            _ => None,
        };
        let named = |tool: &&nuvec_io::json::Json| {
            let tool = tool.get("function").unwrap_or(tool);
            only.is_none_or(|name| tool.get("name").and_then(|n| n.as_str()) == Some(name))
        };
        let tools: Vec<_> = tools.iter().filter(named).cloned().collect();
        if let (Some(name), true) = (only, tools.is_empty()) {
            return Err(Error::InvalidArgument(format!("no tool is named {name:?}")));
        }
        let format = self.format.tools.ok_or_else(|| {
            Error::InvalidArgument("this checkpoint's chat template writes no tool calls".into())
        })?;
        self.constraint(&crate::Grammar::ToolCalls {
            format,
            tools,
            parallel: only.is_none(),
            required: choice != ToolChoice::Auto,
        })
    }
    /// How this checkpoint writes reasoning and tool calls.
    #[cfg(feature = "chat")]
    pub fn output_format(&self) -> OutputFormat {
        self.format
    }
    /// Answer a conversation, taken apart into reasoning, text and tool calls while it
    /// streams.
    ///
    /// `messages` are `{"role", "content"}` objects. `render` holds the tools
    /// ([`RenderOptions::tools`](crate::RenderOptions::tools)) and the template's own
    /// arguments, such as `enable_thinking`. Tools that the template would leave out are an
    /// error. A constraint applies after the reasoning.
    #[cfg(feature = "chat")]
    pub fn stream_chat(
        &self,
        messages: &[nuvec_io::json::Json],
        render: crate::RenderOptions,
        mut options: GenerateOptions,
    ) -> Result<ChatGeneration<'_>> {
        let shared = options.session.is_some();
        let chat = self.prepare_chat(messages, render, &mut options, shared)?;
        if let (Some(session), Some(mark)) = (&options.session, chat.mark) {
            session.mark(mark);
        }
        Ok(self.stream_ids(&chat.ids, options)?.parsed(chat.parser))
    }
    /// The prompt that asks for the answer to `messages`, for [`score`](Self::score) and
    /// [`stream_ids`](Self::stream_ids). What a message says cannot spell a control token.
    #[cfg(feature = "chat")]
    pub fn chat_ids(
        &self,
        messages: &[nuvec_io::json::Json],
        render: crate::RenderOptions,
    ) -> Result<Vec<u32>> {
        let render = render.generation_prompt(true).continue_final_message(false);
        let render = crate::chat::mlx_lm_options(&self.tokenizer, render);
        self.required_template()?
            .encode(&self.tokenizer, messages, &render)
    }
    /// What answers a conversation. `shared`: whether a later prompt may go on from this one.
    #[cfg(feature = "chat")]
    pub(crate) fn prepare_chat(
        &self,
        messages: &[nuvec_io::json::Json],
        render: crate::RenderOptions,
        options: &mut GenerateOptions,
        shared: bool,
    ) -> Result<PreparedChat> {
        let template = self.required_template()?;
        let render = crate::chat::mlx_lm_options(
            &self.tokenizer,
            render.generation_prompt(true).continue_final_message(false),
        );
        let tools = render.tools.as_ref().and_then(|t| t.as_array());
        if tools.is_some_and(|t| !t.is_empty()) && !template.variables(&render)?.contains("tools") {
            return Err(Error::InvalidArgument(
                "this checkpoint's chat template takes no tools".into(),
            ));
        }
        let ids = template.encode(&self.tokenizer, messages, &render)?;
        let mut mark = None;
        if shared && !self.model.rewinds_freely() {
            // The next prompt has this answer where this one asks for it, so the two part here.
            let open = render.clone().generation_prompt(false);
            let before = template.encode(&self.tokenizer, messages, &open)?;
            let shared = std::iter::zip(&before, &ids).take_while(|(a, b)| a == b);
            mark = Some(shared.count());
        }
        let parser = self.output_parser(&ids, tools.unwrap_or(&[]));
        #[cfg(feature = "constrain")]
        if let Some(constraint) = options.constraint.take() {
            let tokenizer = &self.tokenizer;
            options.constraint = Some(self.format.free_reasoning(constraint, &ids, tokenizer));
        }
        #[cfg(not(feature = "constrain"))]
        let _ = options;
        Ok(PreparedChat { ids, parser, mark })
    }
    /// A parser for the answer to the prompt `ids`, which may already have opened the
    /// reasoning. `tools` are those the prompt declares.
    #[cfg(feature = "chat")]
    pub fn output_parser(&self, ids: &[u32], tools: &[nuvec_io::json::Json]) -> OutputParser {
        OutputParser::new(self.format, self.specials.clone(), tools)
            .in_reasoning(self.format.starts_in_reasoning(ids, &self.tokenizer))
    }
    /// [`Self::stream_chat`], collected.
    #[cfg(feature = "chat")]
    pub fn chat(
        &self,
        messages: &[nuvec_io::json::Json],
        render: crate::RenderOptions,
        options: GenerateOptions,
    ) -> Result<ChatCompletion> {
        self.stream_chat(messages, render, options)?.collect_all()
    }
    /// Complete `prompt` as it is, in nonempty UTF-8 fragments. Drop the iterator to
    /// abandon the request.
    pub fn stream_text(
        &self,
        prompt: &str,
        options: GenerateOptions,
    ) -> Result<TextGeneration<'_>> {
        self.stream_ids(&self.tokenizer.encode(prompt), options)
    }
    /// Decode a pre-tokenized prompt, for example after rendering a multi-turn chat. The
    /// tokens come from [`Model::generate`].
    pub fn stream_ids(
        &self,
        ids: &[u32],
        mut options: GenerateOptions,
    ) -> Result<TextGeneration<'_>> {
        let text = self.prepare_text(ids.len(), &mut options);
        Ok(text.with(self.model.generate(ids, options)?))
    }
    /// The text of an answer to `prompt_tokens` tokens, with the defaults that depend on the
    /// tokenizer in `options`.
    pub(crate) fn prepare_text(
        &self,
        prompt_tokens: usize,
        options: &mut GenerateOptions,
    ) -> PreparedText {
        let sampler = &mut options.sampler;
        if sampler.xtc_probability > 0.0 && sampler.xtc_special_tokens.is_empty() {
            sampler.xtc_special_tokens = self.tokenizer.encode_text("\n");
            let eos = &self.model.config.eos_token_ids;
            sampler.xtc_special_tokens.extend(eos);
        }
        PreparedText {
            decoder: TextStream::shared(self.tokenizer.clone(), options),
            prompt_tokens,
            start: Instant::now(),
        }
    }
    /// Collect exactly the fragments emitted by [Self::stream_text].
    pub fn generate_text(&self, prompt: &str, options: GenerateOptions) -> Result<Completion> {
        self.stream_text(prompt, options)?.collect_all()
    }
}

/// A conversation ready to be answered.
#[cfg(feature = "chat")]
pub(crate) struct PreparedChat {
    pub(crate) ids: Vec<u32>,
    pub(crate) parser: OutputParser,
    /// Where a later prompt will probably part from this one, if the model must know.
    pub(crate) mark: Option<usize>,
}

/// A [`TextGeneration`] that needs its tokens.
pub(crate) struct PreparedText {
    decoder: TextStream<'static>,
    prompt_tokens: usize,
    start: Instant,
}

impl PreparedText {
    pub(crate) fn with(self, tokens: TokenGeneration<'_>) -> TextGeneration<'_> {
        TextGeneration {
            tokens,
            decoder: self.decoder,
            prompt_tokens: self.prompt_tokens,
            ids: Vec::new(),
            done: false,
            reason: None,
            start: self.start,
            first: None,
            last: None,
            first_text: None,
        }
    }
}

/// What a poll without a context gave.
pub(crate) fn waited<T>(poll: Poll<T>) -> T {
    match poll {
        Poll::Ready(value) => value,
        Poll::Pending => unreachable!("waits without a context"),
    }
}

/// Collected answer and token-level termination details.
#[derive(Debug)]
pub struct Completion {
    /// Decoded output excluding any stop sequence.
    pub text: String,
    /// Number of input IDs, including any chat formatting.
    pub prompt_tokens: usize,
    /// How many of them had been read before, by a session or for others in a batch.
    pub cached_tokens: usize,
    /// Count of token IDs yielded by the underlying generator.
    pub generated_tokens: usize,
    /// Why generation finished.
    pub finish_reason: FinishReason,
}
/// UTF-8 stream. A chunk may span several tokens or end inside a decoded token.
pub struct TextGeneration<'a> {
    tokens: TokenGeneration<'a>,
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
/// A token and the text it made visible.
type Part = (Option<u32>, String);

impl<'a> TextGeneration<'a> {
    /// The next token and the text it made visible; `None` as the token for the text held
    /// back until the end. Waits for it without `cx`.
    fn advance(&mut self, cx: Option<&mut Context<'_>>) -> Poll<Option<Result<Part>>> {
        if self.done {
            return Poll::Ready(None);
        }
        let part = match ready!(self.tokens.advance(cx)) {
            Some(Ok(id)) => {
                let now = self.start.elapsed();
                self.first.get_or_insert(now);
                self.last = Some(now);
                self.ids.push(id);
                (Some(id), self.decoder.push(id))
            }
            Some(Err(e)) => {
                self.done = true;
                return Poll::Ready(Some(Err(e)));
            }
            None => {
                self.done = true;
                self.reason = self.tokens.finish_reason().cloned();
                (None, self.decoder.finish())
            }
        };
        if !part.1.is_empty() {
            self.first_text.get_or_insert_with(|| self.start.elapsed());
        }
        Poll::Ready(Some(Ok(part)))
    }

    /// The next fragment, for async code: `Pending` while another thread computes it, which
    /// then wakes `cx`. Only the answers of a [`Batch`](crate::Batch) are; every other one is
    /// computed here, as by [`next`](Iterator::next).
    pub fn poll_next(&mut self, cx: &mut Context<'_>) -> Poll<Option<Result<String>>> {
        self.fragment(Some(cx))
    }

    fn fragment(&mut self, mut cx: Option<&mut Context<'_>>) -> Poll<Option<Result<String>>> {
        loop {
            match ready!(self.advance(cx.as_deref_mut())) {
                Some(Ok((_, text))) if text.is_empty() => {}
                part => return Poll::Ready(part.map(|p| p.map(|(_, text)| text))),
            }
        }
    }

    pub(crate) fn collect_all(mut self) -> Result<Completion> {
        let text = self.by_ref().collect::<Result<String>>()?;
        Ok(Completion {
            text,
            prompt_tokens: self.prompt_tokens,
            cached_tokens: self.cached_tokens(),
            generated_tokens: self.ids.len(),
            finish_reason: self.take_reason()?,
        })
    }

    fn take_reason(&mut self) -> Result<FinishReason> {
        self.reason
            .take()
            .ok_or_else(|| Error::Backend("generation ended without a reason".into()))
    }

    /// Take the text apart with `parser` ([`LocalModel::output_parser`]).
    #[cfg(feature = "chat")]
    pub fn parsed(self, parser: OutputParser) -> ChatGeneration<'a> {
        ChatGeneration {
            text: self,
            parser,
            ready: Default::default(),
        }
    }

    /// Number of input IDs including any chat formatting, available before iteration.
    pub fn prompt_tokens(&self) -> usize {
        self.prompt_tokens
    }

    /// How many of the prompt's IDs had been read before, by a session or for others in a batch.
    pub fn cached_tokens(&self) -> usize {
        self.tokens.cached_tokens()
    }

    /// Available on successful exhaustion, including a zero-length response.
    pub fn finish_reason(&self) -> Option<&FinishReason> {
        self.reason.as_ref()
    }
    /// The draft counts, if the model drafts ([`Model::generate`]).
    pub fn draft_stats(&self) -> Option<SpeculativeStats> {
        self.tokens.draft_stats()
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
    /// Prompt tokens per second: those read for this answer over [Self::first_token_time], as
    /// mlx-lm's `prompt_tps`. Zero before the first token.
    pub fn prompt_tps(&self) -> f64 {
        let read = self.prompt_tokens - self.cached_tokens();
        self.first
            .map_or(0.0, |t| read as f64 / t.as_secs_f64().max(1e-9))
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
        waited(self.fragment(None))
    }
}
impl std::iter::FusedIterator for TextGeneration<'_> {}

/// A chat answer while it is generated ([`LocalModel::stream_chat`]).
#[cfg(feature = "chat")]
pub struct ChatGeneration<'a> {
    text: TextGeneration<'a>,
    parser: OutputParser,
    ready: std::collections::VecDeque<OutputEvent>,
}
#[cfg(feature = "chat")]
impl ChatGeneration<'_> {
    /// Token counts, times and the reason the generation ended.
    pub fn generation(&self) -> &TextGeneration<'_> {
        &self.text
    }
    /// The next part, for async code: [`TextGeneration::poll_next`].
    pub fn poll_next(&mut self, cx: &mut Context<'_>) -> Poll<Option<Result<OutputEvent>>> {
        self.event(Some(cx))
    }

    fn event(&mut self, mut cx: Option<&mut Context<'_>>) -> Poll<Option<Result<OutputEvent>>> {
        loop {
            if let Some(event) = self.ready.pop_front() {
                return Poll::Ready(Some(Ok(event)));
            }
            let (id, text) = match ready!(self.text.advance(cx.as_deref_mut())) {
                Some(Ok(part)) => part,
                Some(Err(e)) => return Poll::Ready(Some(Err(e))),
                None => return Poll::Ready(None),
            };
            let held = self.text.decoder.held();
            // Text released at the end belongs to no token.
            let id_or_none = id.unwrap_or(u32::MAX);
            self.ready.extend(self.parser.push(id_or_none, &text, held));
            if let (None, Some(reason)) = (id, &self.text.reason) {
                self.ready.extend(self.parser.finish(reason));
            }
        }
    }

    pub(crate) fn collect_all(mut self) -> Result<ChatCompletion> {
        let mut output = Output::default();
        for event in self.by_ref() {
            output.push(event?);
        }
        Ok(ChatCompletion {
            output,
            prompt_tokens: self.text.prompt_tokens,
            cached_tokens: self.text.cached_tokens(),
            generated_tokens: self.text.ids.len(),
            finish_reason: self.text.take_reason()?,
        })
    }

    /// See [`TextGeneration::into_owned`].
    pub fn into_owned(self) -> ChatGeneration<'static> {
        ChatGeneration {
            text: self.text.into_owned(),
            parser: self.parser,
            ready: self.ready,
        }
    }
}
#[cfg(feature = "chat")]
impl Iterator for ChatGeneration<'_> {
    type Item = Result<OutputEvent>;
    fn next(&mut self) -> Option<Self::Item> {
        waited(self.event(None))
    }
}
#[cfg(feature = "chat")]
impl std::iter::FusedIterator for ChatGeneration<'_> {}

/// A collected chat answer ([`LocalModel::chat`]).
#[cfg(feature = "chat")]
#[derive(Debug)]
pub struct ChatCompletion {
    /// Reasoning, text and tool calls.
    pub output: Output,
    /// Number of input IDs.
    pub prompt_tokens: usize,
    /// How many of them had been read before, by a session or for others in a batch.
    pub cached_tokens: usize,
    /// Count of token IDs generated.
    pub generated_tokens: usize,
    /// Why generation finished.
    pub finish_reason: FinishReason,
}
