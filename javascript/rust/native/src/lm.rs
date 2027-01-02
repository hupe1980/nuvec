//! Language models: a stream lives here, and JavaScript pulls one piece of text at a time.
use crate::{OnProgress, Source, choose, error};
use napi::{
    Env, Error, Result, Status, Task,
    bindgen_prelude::{AsyncTask, Float32Array},
    threadsafe_function::{ThreadsafeFunction, ThreadsafeFunctionCallMode},
};
use napi_derive::napi;
use nuvec::io::json::{Json, parse};
use nuvec::lm::{
    Batch as Shared, BatcherOptions, ChatGeneration, FinishReason, GenerateOptions, Grammar,
    LocalModel, Output, OutputEvent, OutputFormat, OutputParser, RenderOptions, Session as State,
    Stop, output::Specials,
};
use nuvec::{Device, with_stream};
use std::sync::{Arc, Mutex, Weak};
use std::task::{Context, Poll, Wake, Waker};

type Model = (Arc<LocalModel>, Device);

/// Tells JavaScript that a stream of a batch has more. Called on the batch's thread.
type OnReady = ThreadsafeFunction<(), (), (), Status, false>;

struct Ready(OnReady);

impl Wake for Ready {
    fn wake(self: Arc<Self>) {
        self.0.call((), ThreadsafeFunctionCallMode::NonBlocking);
    }
}

/// An error whose `code` says that the same call can succeed later.
fn refused(e: nuvec::Error) -> Error {
    match e {
        nuvec::Error::Busy(message) => Error::new(Status::QueueFull, message),
        e => error(e),
    }
}

/// Load a checkpoint from a directory or the Hugging Face Hub.
#[napi]
pub fn load_model(
    source: String,
    revision: Option<String>,
    device: Option<String>,
    float32: Option<bool>,
    adapter: Option<String>,
    progress: Option<OnProgress>,
) -> AsyncTask<Load> {
    AsyncTask::new(Load {
        source: Source::new(source, revision, progress),
        device,
        float32: float32 == Some(true),
        adapter,
    })
}

pub struct Load {
    source: Source,
    device: Option<String>,
    float32: bool,
    adapter: Option<String>,
}

impl Task for Load {
    type Output = Model;
    type JsValue = LanguageModel;

    fn compute(&mut self) -> Result<Model> {
        let device = choose(self.device.as_deref())?;
        with_stream(device, || {
            let mut model = LocalModel::open(self.source.fetch()?).map_err(error)?;
            if let Some(dir) = &self.adapter {
                model.load_adapter(dir).map_err(error)?;
            }
            if self.float32 {
                model.model_mut().to_float32().map_err(error)?;
            }
            Ok((Arc::new(model), device))
        })
    }

    fn resolve(&mut self, _: Env, model: Model) -> Result<LanguageModel> {
        Ok(LanguageModel {
            model: Mutex::new(Some(model)),
        })
    }
}

/// One of the three is set.
#[napi(object, object_to_js = false)]
pub struct Input {
    pub text: Option<String>,
    pub tokens: Option<Vec<f64>>,
    /// Messages as JSON.
    pub messages: Option<String>,
    /// Variables of the chat template as a JSON object.
    pub template: Option<String>,
    /// The tool choice, if calls must fit the tools' schemas.
    pub tool_choice: Option<String>,
}

/// Numbers arrive as JavaScript has them; [`Options::checked`] refuses what does not fit.
#[napi(object, object_to_js = false)]
pub struct Options {
    pub max_tokens: Option<f64>,
    pub min_tokens: Option<f64>,
    pub temperature: Option<f64>,
    pub top_p: Option<f64>,
    pub min_p: Option<f64>,
    pub min_tokens_to_keep: Option<f64>,
    pub top_k: Option<f64>,
    pub xtc_probability: Option<f64>,
    pub xtc_threshold: Option<f64>,
    pub xtc_special_tokens: Option<Vec<f64>>,
    pub logit_bias: Option<Vec<Vec<f64>>>,
    pub repetition_penalty: Option<f64>,
    pub repetition_context_size: Option<f64>,
    pub presence_penalty: Option<f64>,
    pub presence_context_size: Option<f64>,
    pub frequency_penalty: Option<f64>,
    pub frequency_context_size: Option<f64>,
    pub seed: Option<f64>,
    pub stop: Option<Vec<String>>,
    /// A JSON schema.
    pub schema: Option<String>,
    pub regex: Option<String>,
    pub grammar: Option<String>,
}

/// The largest integer below which JavaScript numbers hold every integer.
const SAFE: f64 = 9_007_199_254_740_991.0;

fn integer(name: &str, value: f64, max: f64) -> Result<u64> {
    if value.fract() != 0.0 || !(0.0..=max).contains(&value) {
        return Err(error(format!(
            "{name} must be an integer from 0 to {max}, not {value}"
        )));
    }
    Ok(value as u64)
}

fn token(name: &str, value: f64) -> Result<u32> {
    integer(name, value, f64::from(u32::MAX)).map(|v| v as u32)
}

impl Options {
    fn checked(&self, model: &LocalModel) -> Result<GenerateOptions> {
        let mut out = GenerateOptions::default();
        let count = |name, value: Option<f64>, into: &mut usize| -> Result<()> {
            if let Some(value) = value {
                *into = token(name, value)? as usize;
            }
            Ok(())
        };
        let real = |value: Option<f64>, into: &mut f32| {
            if let Some(value) = value {
                *into = value as f32;
            }
        };
        count("maxTokens", self.max_tokens, &mut out.max_tokens)?;
        count("minTokens", self.min_tokens, &mut out.min_tokens)?;
        let s = &mut out.sampler;
        real(self.temperature, &mut s.temperature);
        real(self.top_p, &mut s.top_p);
        real(self.min_p, &mut s.min_p);
        let keep = &mut s.min_tokens_to_keep;
        count("minTokensToKeep", self.min_tokens_to_keep, keep)?;
        count("topK", self.top_k, &mut s.top_k)?;
        real(self.xtc_probability, &mut s.xtc_probability);
        real(self.xtc_threshold, &mut s.xtc_threshold);
        for &id in self.xtc_special_tokens.iter().flatten() {
            s.xtc_special_tokens.push(token("xtcSpecialTokens", id)?);
        }
        let p = &mut out.penalties;
        for pair in self.logit_bias.iter().flatten() {
            let &[id, bias] = pair.as_slice() else {
                return Err(error("logitBias must map token ids to numbers"));
            };
            p.logit_bias.push((token("logitBias", id)?, bias as f32));
        }
        real(self.repetition_penalty, &mut p.repetition_penalty);
        real(self.presence_penalty, &mut p.presence_penalty);
        real(self.frequency_penalty, &mut p.frequency_penalty);
        let (repetition, presence, frequency) = (
            &mut p.repetition_context_size,
            &mut p.presence_context_size,
            &mut p.frequency_context_size,
        );
        let sizes = [
            (
                "repetitionContextSize",
                self.repetition_context_size,
                repetition,
            ),
            ("presenceContextSize", self.presence_context_size, presence),
            (
                "frequencyContextSize",
                self.frequency_context_size,
                frequency,
            ),
        ];
        for (name, value, into) in sizes {
            count(name, value, into)?;
        }
        out.seed = match self.seed {
            Some(seed) => Some(integer("seed", seed, SAFE)?),
            None => None,
        };
        if let Some(stop) = &self.stop {
            out.stop = Stop::strings(model.tokenizer(), stop).map_err(error)?;
        }
        let grammar = match (&self.schema, &self.regex, &self.grammar) {
            (Some(schema), ..) => Some(Grammar::json_schema(schema).map_err(error)?),
            (_, Some(regex), _) => Some(Grammar::Regex(regex.clone())),
            (.., Some(lark)) => Some(Grammar::Lark(lark.clone())),
            _ => None,
        };
        if let Some(grammar) = grammar {
            out.constraint = Some(model.constraint(&grammar).map_err(error)?);
        }
        out.validate().map_err(error)?;
        Ok(out)
    }
}

fn read(json: &Option<String>) -> Result<Json> {
    parse(json.as_deref().unwrap_or("null").as_bytes()).map_err(error)
}

impl Input {
    /// The token ids of a prompt that is not messages.
    fn given(&self, model: &LocalModel) -> Option<Result<Vec<u32>>> {
        match (&self.tokens, &self.text) {
            (Some(ids), _) => Some(ids.iter().map(|&id| token("A token id", id)).collect()),
            (_, Some(text)) => Some(Ok(model.tokenizer().encode(text))),
            _ => None,
        }
    }

    fn messages(&self) -> Result<Vec<Json>> {
        match read(&self.messages)? {
            Json::Array(messages) => Ok(messages),
            _ => Err(error("The prompt must be text, messages or token ids")),
        }
    }

    /// The token ids of any prompt.
    fn ids(&self, model: &LocalModel) -> Result<Vec<u32>> {
        if let Some(ids) = self.given(model) {
            return ids;
        }
        let mut render = RenderOptions::new();
        if let Json::Object(variables) = read(&self.template)? {
            for (name, value) in variables {
                render = render.arg(name, value);
            }
        }
        model.chat_ids(&self.messages()?, render).map_err(error)
    }

    fn start(
        &self,
        model: &LocalModel,
        batch: Option<&Shared>,
        mut options: GenerateOptions,
    ) -> Result<ChatGeneration<'static>> {
        if let Some(ids) = self.given(model) {
            let parser = OutputParser::new(OutputFormat::default(), Specials::default(), &[]);
            let text = match batch {
                Some(batch) => batch.stream_ids(&ids?, options),
                None => model.stream_ids(&ids?, options),
            };
            return Ok(text.map_err(refused)?.parsed(parser).into_owned());
        }
        let messages = self.messages()?;
        let mut render = RenderOptions::new();
        if let Json::Object(variables) = read(&self.template)? {
            for (name, value) in variables {
                render = match name.as_str() {
                    "tools" => {
                        if let Some(choice) = &self.tool_choice {
                            let tools = value.as_array().unwrap_or(&[]);
                            let calls = model.tool_calls(tools, choice.as_str().into());
                            options.constraint = Some(calls.map_err(error)?);
                        }
                        render.tools(value)
                    }
                    _ => render.arg(name, value),
                };
            }
        }
        let chat = match batch {
            Some(batch) => batch.stream_chat(&messages, render, options),
            None => model.stream_chat(&messages, render, options),
        };
        chat.map(ChatGeneration::into_owned).map_err(refused)
    }
}

fn start(
    model: Model,
    batch: Option<(Shared, OnReady)>,
    input: Input,
    options: Options,
    session: Option<&Session>,
) -> Result<AsyncTask<Start>> {
    let session = match session {
        Some(s) if !std::ptr::eq(s.model.as_ptr(), Arc::as_ptr(&model.0)) => {
            return Err(error("The session belongs to another model"));
        }
        session => session.map(|s| s.state.clone()),
    };
    Ok(AsyncTask::new(Start {
        model,
        batch,
        input,
        options,
        session,
    }))
}

#[napi]
pub struct LanguageModel {
    /// Behind a lock: Node-API lends the handle out while a task runs.
    model: Mutex<Option<Model>>,
}

#[napi]
impl LanguageModel {
    fn model(&self) -> Result<Model> {
        self.model
            .lock()
            .map_err(error)?
            .clone()
            .ok_or_else(|| error("The model was disposed"))
    }

    /// Check the options, encode the prompt and read what the session has not.
    #[napi]
    pub fn start(
        &self,
        input: Input,
        options: Options,
        session: Option<&Session>,
    ) -> Result<AsyncTask<Start>> {
        start(self.model()?, None, input, options, session)
    }

    /// Answer requests together, on a thread of its own.
    #[napi]
    pub fn batch(&self, options: BatchOptions) -> Result<Batch> {
        let model = self.model()?;
        let options = options.checked()?;
        let batch = with_stream(model.1, || Shared::new(model.0.clone(), options));
        Ok(Batch {
            batch: Mutex::new(Some(batch.map_err(error)?)),
            model,
        })
    }

    /// An empty session, or the one in a file.
    #[napi]
    pub fn session(&self, path: Option<String>) -> Result<AsyncTask<OpenSession>> {
        let model = self.model()?;
        Ok(AsyncTask::new(OpenSession { model, path }))
    }

    /// One vector of length 1 per text.
    #[napi]
    pub fn embed(
        &self,
        texts: Vec<String>,
        prompt: Option<String>,
        dimensions: Option<u32>,
    ) -> Result<AsyncTask<Embed>> {
        let options = nuvec::lm::EmbedOptions {
            prompt,
            dimensions: dimensions.map(|n| n as usize),
        };
        Ok(AsyncTask::new(Embed {
            model: self.model()?,
            texts,
            options,
        }))
    }

    /// The logits of each answer after each prompt.
    #[napi]
    pub fn score(&self, prompts: Vec<Input>, answers: Vec<String>) -> Result<AsyncTask<Score>> {
        Ok(AsyncTask::new(Score {
            model: self.model()?,
            prompts,
            answers,
        }))
    }

    #[napi]
    pub fn encode(&self, text: String) -> Result<Vec<u32>> {
        Ok(self.model()?.0.tokenizer().encode(&text))
    }

    #[napi]
    pub fn decode(&self, tokens: Vec<f64>) -> Result<String> {
        let ids: Result<Vec<u32>> = tokens.iter().map(|&t| token("A token id", t)).collect();
        Ok(self.model()?.0.tokenizer().decode(&ids?))
    }

    /// Release the weights once the running streams end.
    #[napi]
    pub fn dispose(&self) -> Result<()> {
        self.model.lock().map_err(error)?.take();
        Ok(())
    }
}

#[napi(object, object_to_js = false)]
pub struct BatchOptions {
    pub max_batch: Option<f64>,
    pub max_waiting: Option<f64>,
    pub shared_prefixes: Option<f64>,
    pub memory: Option<f64>,
}

impl BatchOptions {
    fn checked(&self) -> Result<BatcherOptions> {
        let mut out = BatcherOptions::default();
        let count = |name, value: Option<f64>| {
            value
                .map(|value| integer(name, value, SAFE).map(|v| v as usize))
                .transpose()
        };
        out.max_batch = count("maxBatch", self.max_batch)?.unwrap_or(out.max_batch);
        out.max_waiting = count("maxWaiting", self.max_waiting)?.unwrap_or(out.max_waiting);
        let shared = count("sharedPrefixes", self.shared_prefixes)?;
        out.shared_prefixes = shared.unwrap_or(out.shared_prefixes);
        out.memory = count("memory", self.memory)?;
        Ok(out)
    }
}

#[napi(object, object_from_js = false)]
pub struct BatchStats {
    pub waiting: f64,
    pub reading: f64,
    pub running: f64,
    pub kept: f64,
    pub nbytes: f64,
    pub memory_limit: f64,
    pub preemptions: f64,
    pub prompt_tokens: f64,
    pub cached_tokens: f64,
    pub generated_tokens: f64,
}

/// Requests answered together.
#[napi]
pub struct Batch {
    /// `None` once closed.
    batch: Mutex<Option<Shared>>,
    model: Model,
}

#[napi]
impl Batch {
    fn batch(&self) -> Result<Shared> {
        let batch = self.batch.lock().map_err(error)?.clone();
        batch.ok_or_else(|| error("The batch was closed"))
    }

    /// `ready` is called when a stream whose `poll` had nothing has more.
    #[napi]
    pub fn start(
        &self,
        input: Input,
        options: Options,
        session: Option<&Session>,
        ready: OnReady,
    ) -> Result<AsyncTask<Start>> {
        let batch = Some((self.batch()?, ready));
        start(self.model.clone(), batch, input, options, session)
    }

    #[napi]
    pub fn stats(&self) -> Result<BatchStats> {
        let s = self.batch()?.stats();
        Ok(BatchStats {
            waiting: s.waiting as f64,
            reading: s.reading as f64,
            running: s.running as f64,
            kept: s.kept as f64,
            nbytes: s.nbytes as f64,
            memory_limit: s.memory_limit as f64,
            preemptions: s.preemptions as f64,
            prompt_tokens: s.prompt_tokens as f64,
            cached_tokens: s.cached_tokens as f64,
            generated_tokens: s.generated_tokens as f64,
        })
    }

    /// Take no more requests. Off the main thread, which would wait for the last step.
    #[napi]
    pub fn close(&self) -> Result<AsyncTask<CloseBatch>> {
        let batch = self.batch.lock().map_err(error)?.take();
        Ok(AsyncTask::new(CloseBatch(batch)))
    }
}

pub struct CloseBatch(Option<Shared>);

impl Task for CloseBatch {
    type Output = ();
    type JsValue = ();

    fn compute(&mut self) -> Result<()> {
        drop(self.0.take());
        Ok(())
    }

    fn resolve(&mut self, _: Env, (): ()) -> Result<()> {
        Ok(())
    }
}

/// What a model has read of a conversation.
#[napi]
pub struct Session {
    state: State,
    model: Weak<LocalModel>,
    device: Device,
}

#[napi]
impl Session {
    #[napi(getter)]
    pub fn tokens(&self) -> Result<u32> {
        let context = self.state.context().map_err(error)?;
        Ok(context.map_or(0, |c| c.len() as u32))
    }

    #[napi]
    pub fn save(&self, path: String) -> Result<AsyncTask<SaveSession>> {
        let model = self.model.upgrade();
        Ok(AsyncTask::new(SaveSession {
            model: (
                model.ok_or_else(|| error("The model was disposed"))?,
                self.device,
            ),
            state: self.state.clone(),
            path,
        }))
    }
}

pub struct Embed {
    model: Model,
    texts: Vec<String>,
    options: nuvec::lm::EmbedOptions,
}

impl Task for Embed {
    type Output = Vec<Vec<f32>>;
    type JsValue = Vec<Float32Array>;

    fn compute(&mut self) -> Result<Self::Output> {
        let (model, device) = &self.model;
        let vectors = with_stream(*device, || {
            model.embed(&self.texts, &self.options)?.vectors.to_vec()
        });
        let vectors: Vec<f32> = vectors.map_err(error)?;
        let width = vectors.len() / self.texts.len().max(1);
        Ok(vectors.chunks(width.max(1)).map(<[f32]>::to_vec).collect())
    }

    fn resolve(&mut self, _: Env, rows: Self::Output) -> Result<Self::JsValue> {
        Ok(rows.into_iter().map(Float32Array::new).collect())
    }
}

pub struct Score {
    model: Model,
    prompts: Vec<Input>,
    answers: Vec<String>,
}

impl Task for Score {
    type Output = Vec<Vec<f32>>;
    type JsValue = Vec<Float32Array>;

    fn compute(&mut self) -> Result<Self::Output> {
        let (model, device) = &self.model;
        let prompts: Result<Vec<_>> = self.prompts.iter().map(|p| p.ids(model)).collect();
        let prompts = prompts?;
        let scores = with_stream(*device, || model.score(&prompts, &self.answers)?.to_vec());
        let scores: Vec<f32> = scores.map_err(error)?;
        let rows = scores.chunks(self.answers.len().max(1));
        Ok(rows.map(<[f32]>::to_vec).collect())
    }

    fn resolve(&mut self, _: Env, rows: Self::Output) -> Result<Self::JsValue> {
        Ok(rows.into_iter().map(Float32Array::new).collect())
    }
}

pub struct OpenSession {
    model: Model,
    path: Option<String>,
}

impl Task for OpenSession {
    type Output = State;
    type JsValue = Session;

    fn compute(&mut self) -> Result<State> {
        let (model, device) = &self.model;
        match &self.path {
            Some(path) => with_stream(*device, || State::load(path, model.model()).map_err(error)),
            None => Ok(State::new()),
        }
    }

    fn resolve(&mut self, _: Env, state: State) -> Result<Session> {
        Ok(Session {
            state,
            model: Arc::downgrade(&self.model.0),
            device: self.model.1,
        })
    }
}

pub struct SaveSession {
    model: Model,
    state: State,
    path: String,
}

impl Task for SaveSession {
    type Output = ();
    type JsValue = ();

    fn compute(&mut self) -> Result<()> {
        let (model, device) = &self.model;
        with_stream(*device, || {
            self.state.save(&self.path, model.model()).map_err(error)
        })
    }

    fn resolve(&mut self, _: Env, (): ()) -> Result<()> {
        Ok(())
    }
}

pub struct Start {
    model: Model,
    batch: Option<(Shared, OnReady)>,
    input: Input,
    options: Options,
    session: Option<State>,
}

impl Task for Start {
    type Output = Generation;
    type JsValue = Stream;

    fn compute(&mut self) -> Result<Generation> {
        let (model, device) = &self.model;
        with_stream(*device, || {
            let options = GenerateOptions {
                session: self.session.take(),
                ..self.options.checked(model)?
            };
            let (batch, ready) = self.batch.take().unzip();
            Ok(Generation {
                stream: self.input.start(model, batch.as_ref(), options)?,
                waker: ready.map(|ready| Arc::new(Ready(ready)).into()),
                output: Output::default(),
                read: 0,
                device: *device,
            })
        })
    }

    fn resolve(&mut self, _: Env, generation: Generation) -> Result<Stream> {
        Ok(Stream {
            generation: Arc::new(Mutex::new(Some(generation))),
        })
    }
}

pub struct Generation {
    stream: ChatGeneration<'static>,
    /// Of a stream of a batch.
    waker: Option<Waker>,
    /// All of it so far.
    output: Output,
    /// Token ids already handed out.
    read: usize,
    device: Device,
}

#[napi]
pub struct Stream {
    /// `None` once ended or closed.
    generation: Arc<Mutex<Option<Generation>>>,
}

#[napi]
impl Stream {
    /// The next piece of the answer; the last one has a `finish_reason`.
    #[napi]
    pub fn next(&self) -> AsyncTask<Next> {
        AsyncTask::new(Next {
            generation: self.generation.clone(),
        })
    }

    /// Of a stream of a batch: the next piece, or nothing until `ready` is called.
    #[napi]
    pub fn poll(&self) -> Result<Option<Chunk>> {
        next(&self.generation)
    }

    /// Release the cache. Runs after a step in progress, off the main thread.
    #[napi]
    pub fn close(&self) -> AsyncTask<Close> {
        AsyncTask::new(Close {
            generation: self.generation.clone(),
        })
    }
}

#[napi(object, object_from_js = false)]
pub struct ToolCall {
    pub id: Option<String>,
    pub name: String,
    pub arguments: String,
    pub valid: bool,
}

#[napi(object, object_from_js = false)]
pub struct Chunk {
    pub text: String,
    pub reasoning: Option<String>,
    pub tool_call: Option<ToolCall>,
    /// The assistant's message as JSON, in the last chunk.
    pub message: Option<String>,
    pub tokens: Vec<u32>,
    pub prompt_tokens: u32,
    pub cached_tokens: u32,
    pub prompt_tps: f64,
    pub generation_tps: f64,
    pub finish_reason: Option<&'static str>,
}

/// The next piece of an answer; `None` until a batch has it.
fn next(generation: &Mutex<Option<Generation>>) -> Result<Option<Chunk>> {
    let mut held = generation.lock().map_err(error)?;
    let Some(mut now) = held.take() else {
        return Err(error("The stream has ended"));
    };
    // An error drops the generation, on its own device's stream.
    with_stream(now.device, || {
        let waker = now.waker.clone();
        let mut cx = Context::from_waker(waker.as_ref().unwrap_or(Waker::noop()));
        let (mut text, mut reasoning, mut tool_call) = (String::new(), None, None);
        let more = loop {
            let event = match now.stream.poll_next(&mut cx) {
                Poll::Ready(Some(event)) => event.map_err(error)?,
                Poll::Ready(None) => break false,
                Poll::Pending => {
                    *held = Some(now);
                    return Ok(None);
                }
            };
            now.output.push(event.clone());
            match event {
                OutputEvent::Text(s) => text = s,
                OutputEvent::Reasoning(s) => reasoning = Some(s),
                OutputEvent::CallEnd { call, .. } => {
                    tool_call = Some(ToolCall {
                        id: call.id,
                        name: call.name,
                        arguments: call.arguments,
                        valid: call.valid,
                    });
                }
                _ => continue,
            }
            break true;
        };
        let generation = now.stream.generation();
        let finish_reason = match (more, generation.finish_reason()) {
            (true, _) => None,
            (_, Some(FinishReason::Error(e))) => return Err(error(e)),
            (_, Some(reason)) => Some(reason.code()),
            (_, None) => return Err(error("The generation ended without a reason")),
        };
        let ids = generation.token_ids();
        let chunk = Chunk {
            text,
            reasoning,
            tool_call,
            message: finish_reason.map(|_| now.output.message().to_string()),
            tokens: ids[now.read..].to_vec(),
            prompt_tokens: generation.prompt_tokens() as u32,
            cached_tokens: generation.cached_tokens() as u32,
            prompt_tps: generation.prompt_tps(),
            generation_tps: generation.generation_tps(),
            finish_reason,
        };
        now.read = ids.len();
        if chunk.finish_reason.is_none() {
            *held = Some(now);
        }
        Ok(Some(chunk))
    })
}

pub struct Next {
    generation: Arc<Mutex<Option<Generation>>>,
}

impl Task for Next {
    type Output = Chunk;
    type JsValue = Chunk;

    fn compute(&mut self) -> Result<Chunk> {
        next(&self.generation)?.ok_or_else(|| error("A batch's stream is polled"))
    }

    fn resolve(&mut self, _: Env, chunk: Chunk) -> Result<Chunk> {
        Ok(chunk)
    }
}

pub struct Close {
    generation: Arc<Mutex<Option<Generation>>>,
}

impl Task for Close {
    type Output = ();
    type JsValue = ();

    fn compute(&mut self) -> Result<()> {
        if let Some(generation) = self.generation.lock().map_err(error)?.take() {
            with_stream(generation.device, || drop(generation.stream));
        }
        Ok(())
    }

    fn resolve(&mut self, _: Env, (): ()) -> Result<()> {
        Ok(())
    }
}
