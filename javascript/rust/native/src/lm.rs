//! Language models: a stream lives here, and JavaScript pulls one piece of text at a time.
use crate::{OnProgress, Source, choose, error};
use napi::{Env, Result, Task, bindgen_prelude::AsyncTask};
use napi_derive::napi;
use nuvec::io::json::{Json, parse};
use nuvec::lm::{
    ChatGeneration, FinishReason, GenerateOptions, Grammar, LocalModel, Output, OutputEvent,
    OutputFormat, OutputParser, RenderOptions, Session as State, Stop, output::Specials,
};
use nuvec::{Device, with_stream};
use std::sync::{Arc, Mutex, Weak};

type Model = Arc<(LocalModel, Device)>;

/// Load a checkpoint from a directory or the Hugging Face Hub.
#[napi]
pub fn load_model(
    source: String,
    revision: Option<String>,
    device: Option<String>,
    progress: Option<OnProgress>,
) -> AsyncTask<Load> {
    AsyncTask::new(Load {
        source: Source::new(source, revision, progress),
        device,
    })
}

pub struct Load {
    source: Source,
    device: Option<String>,
}

impl Task for Load {
    type Output = Model;
    type JsValue = LanguageModel;

    fn compute(&mut self) -> Result<Model> {
        let device = choose(self.device.as_deref())?;
        with_stream(device, || {
            let model = LocalModel::open(self.source.fetch()?);
            Ok(Arc::new((model.map_err(error)?, device)))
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

impl Input {
    fn start(
        &self,
        model: &LocalModel,
        mut options: GenerateOptions,
    ) -> Result<ChatGeneration<'static>> {
        let ids: Option<Result<Vec<u32>>> = match (&self.tokens, &self.text) {
            (Some(ids), _) => Some(ids.iter().map(|&id| token("A token id", id)).collect()),
            (_, Some(text)) => Some(Ok(model.tokenizer().encode(text))),
            _ => None,
        };
        if let Some(ids) = ids {
            let parser = OutputParser::new(OutputFormat::default(), Specials::default(), &[]);
            let text = model.stream_ids(&ids?, options).map_err(error)?;
            return Ok(text.parsed(parser).into_owned());
        }
        let read = |json: &Option<String>| {
            parse(json.as_deref().unwrap_or("null").as_bytes()).map_err(error)
        };
        let Json::Array(messages) = read(&self.messages)? else {
            return Err(error("The prompt must be text, messages or token ids"));
        };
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
        model
            .stream_chat(&messages, render, options)
            .map(ChatGeneration::into_owned)
            .map_err(error)
    }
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
        let model = self.model()?;
        let session = match session {
            Some(s) if !std::ptr::eq(s.model.as_ptr(), Arc::as_ptr(&model)) => {
                return Err(error("The session belongs to another model"));
            }
            session => session.map(|s| s.state.clone()),
        };
        Ok(AsyncTask::new(Start {
            model,
            input,
            options,
            session,
        }))
    }

    /// An empty session, or the one in a file.
    #[napi]
    pub fn session(&self, path: Option<String>) -> Result<AsyncTask<OpenSession>> {
        let model = self.model()?;
        Ok(AsyncTask::new(OpenSession { model, path }))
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

/// What a model has read of a conversation.
#[napi]
pub struct Session {
    state: State,
    model: Weak<(LocalModel, Device)>,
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
            model: model.ok_or_else(|| error("The model was disposed"))?,
            state: self.state.clone(),
            path,
        }))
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
        let (model, device) = &*self.model;
        match &self.path {
            Some(path) => with_stream(*device, || State::load(path, model.model()).map_err(error)),
            None => Ok(State::new()),
        }
    }

    fn resolve(&mut self, _: Env, state: State) -> Result<Session> {
        Ok(Session {
            state,
            model: Arc::downgrade(&self.model),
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
        let (model, device) = &*self.model;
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
    input: Input,
    options: Options,
    session: Option<State>,
}

impl Task for Start {
    type Output = Generation;
    type JsValue = Stream;

    fn compute(&mut self) -> Result<Generation> {
        let (model, device) = &*self.model;
        with_stream(*device, || {
            let options = GenerateOptions {
                session: self.session.take(),
                ..self.options.checked(model)?
            };
            Ok(Generation {
                stream: self.input.start(model, options)?,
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

pub struct Next {
    generation: Arc<Mutex<Option<Generation>>>,
}

impl Task for Next {
    type Output = Chunk;
    type JsValue = Chunk;

    fn compute(&mut self) -> Result<Chunk> {
        let mut held = self.generation.lock().map_err(error)?;
        let Some(mut now) = held.take() else {
            return Err(error("The stream has ended"));
        };
        // An error drops the generation, on its own device's stream.
        with_stream(now.device, || {
            let (mut text, mut reasoning, mut tool_call) = (String::new(), None, None);
            let mut more = false;
            for event in now.stream.by_ref() {
                let event = event.map_err(error)?;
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
                more = true;
                break;
            }
            let generation = now.stream.generation();
            let finish_reason = match (more, generation.finish_reason()) {
                (true, _) => None,
                (_, Some(FinishReason::Length)) => Some("length"),
                (_, Some(FinishReason::EndOfSequence)) => Some("eos"),
                (_, Some(FinishReason::Stop(_))) => Some("stop"),
                (_, Some(FinishReason::Error(e))) => return Err(error(e)),
                _ => return Err(error("The generation ended without a reason")),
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
            Ok(chunk)
        })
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
