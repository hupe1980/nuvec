//! Language models: a stream lives here, and JavaScript pulls one piece of text at a time.
use crate::{OnProgress, Source, choose, error};
use napi::{Env, Result, Task, bindgen_prelude::AsyncTask};
use napi_derive::napi;
use nuvec::io::json::{Json, parse};
use nuvec::lm::{
    ChatTemplate, FinishReason, GenerateOptions, LocalModel, RenderOptions, Stop, TextGeneration,
    chat,
};
use nuvec::{Device, with_stream};
use std::sync::{Arc, Mutex};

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
            let model = LocalModel::open(&self.source.fetch()?.to_string_lossy());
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
        out.validate().map_err(error)?;
        Ok(out)
    }
}

impl Input {
    fn ids(&self, model: &LocalModel) -> Result<Vec<u32>> {
        if let Some(ids) = &self.tokens {
            return ids.iter().map(|&id| token("A token id", id)).collect();
        }
        if let Some(text) = &self.text {
            return Ok(model.tokenizer().encode(text));
        }
        let read = |json: &Option<String>| {
            parse(json.as_deref().unwrap_or("null").as_bytes()).map_err(error)
        };
        let Json::Array(messages) = read(&self.messages)? else {
            return Err(error("The prompt must be text, messages or token ids"));
        };
        let template: &ChatTemplate = model.template().map_err(error)?.ok_or_else(|| {
            error("This checkpoint has no chat template: pass the prompt as text")
        })?;
        let mut options = RenderOptions::new().generation_prompt(true);
        if let Json::Object(variables) = read(&self.template)? {
            for (name, value) in variables {
                options = options.arg(name, value);
            }
        }
        let tokenizer = model.tokenizer();
        let options = chat::mlx_lm_options(tokenizer, options);
        template
            .encode(tokenizer, &messages, &options)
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

    /// Check the options, encode the prompt and read it.
    #[napi]
    pub fn start(&self, input: Input, options: Options) -> Result<AsyncTask<Start>> {
        Ok(AsyncTask::new(Start {
            model: self.model()?,
            input,
            options,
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

pub struct Start {
    model: Model,
    input: Input,
    options: Options,
}

impl Task for Start {
    type Output = Generation;
    type JsValue = Stream;

    fn compute(&mut self) -> Result<Generation> {
        let (model, device) = &*self.model;
        with_stream(*device, || {
            let options = self.options.checked(model)?;
            let ids = self.input.ids(model)?;
            let text = model.stream_ids(&ids, options).map_err(error)?.into_owned();
            Ok(Generation {
                text,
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
    text: TextGeneration<'static>,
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
    /// The next piece of text; the last one has a `finish_reason`.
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
pub struct Chunk {
    pub text: String,
    pub tokens: Vec<u32>,
    pub prompt_tokens: u32,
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
            let part = now.text.next().transpose().map_err(error)?;
            let finish_reason = match (&part, now.text.finish_reason()) {
                (Some(_), _) => None,
                (None, Some(FinishReason::Length)) => Some("length"),
                (None, Some(FinishReason::EndOfSequence)) => Some("eos"),
                (None, Some(FinishReason::Stop(_))) => Some("stop"),
                (None, Some(FinishReason::Error(e))) => return Err(error(e)),
                (None, _) => return Err(error("The generation ended without a reason")),
            };
            let ids = now.text.token_ids();
            let chunk = Chunk {
                text: part.unwrap_or_default(),
                tokens: ids[now.read..].to_vec(),
                prompt_tokens: now.text.prompt_tokens() as u32,
                prompt_tps: now.text.prompt_tps(),
                generation_tps: now.text.generation_tps(),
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
            with_stream(generation.device, || drop(generation.text));
        }
        Ok(())
    }

    fn resolve(&mut self, _: Env, (): ()) -> Result<()> {
        Ok(())
    }
}
