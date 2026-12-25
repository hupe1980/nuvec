//! Speech recognition: the models live here, and JavaScript holds a handle.
use crate::{OnProgress, Source, choose, error};
use napi::{
    Env, Result, Task,
    bindgen_prelude::{AsyncTask, Float32Array},
};
use napi_derive::napi;
use nuvec::speech::{self, SAMPLE_RATE, Transcriber};
use nuvec::{Array, Device, with_stream};
use std::sync::{Arc, Mutex};

type Model = Arc<(Transcriber, Device)>;

/// Text with its start and end in seconds.
#[napi(object, object_from_js = false)]
pub struct Span {
    pub text: String,
    pub start: f64,
    pub end: f64,
}

#[napi(object, object_from_js = false)]
pub struct Token {
    pub id: u32,
    pub text: String,
    pub start: f64,
    pub end: f64,
}

#[napi(object, object_from_js = false)]
pub struct Transcript {
    pub text: String,
    pub segments: Vec<Span>,
    pub words: Vec<Span>,
    pub tokens: Vec<Token>,
    pub language: Option<String>,
}

/// Seconds to the millisecond: the models time sound in steps of 20 ms or more.
fn seconds(s: f32) -> f64 {
    (f64::from(s) * 1e3).round() / 1e3
}

/// Load a checkpoint from a directory or the Hugging Face Hub.
#[napi]
pub fn load_transcriber(
    source: String,
    revision: Option<String>,
    language: Option<String>,
    device: Option<String>,
    progress: Option<OnProgress>,
) -> AsyncTask<Load> {
    AsyncTask::new(Load {
        source: Source::new(source, revision, progress),
        language,
        device,
    })
}

pub struct Load {
    source: Source,
    language: Option<String>,
    device: Option<String>,
}

impl Task for Load {
    type Output = Model;
    type JsValue = SpeechModel;

    fn compute(&mut self) -> Result<Model> {
        let device = choose(self.device.as_deref())?;
        with_stream(device, || {
            let model = Transcriber::open(self.source.fetch()?).map_err(error)?;
            let model = match &self.language {
                Some(code) => model.language(code).map_err(error)?,
                None => model,
            };
            Ok(Arc::new((model, device)))
        })
    }

    fn resolve(&mut self, _: Env, model: Model) -> Result<SpeechModel> {
        Ok(SpeechModel {
            model: Mutex::new(Some(model)),
        })
    }
}

#[napi]
pub struct SpeechModel {
    /// Behind a lock: Node-API lends the handle out while a transcription runs.
    model: Mutex<Option<Model>>,
}

#[napi]
impl SpeechModel {
    /// The transcript of a WAV file, or of mono samples at `rate`.
    #[napi]
    pub fn transcribe(
        &self,
        path: Option<String>,
        samples: Option<Float32Array>,
        rate: u32,
    ) -> Result<AsyncTask<Transcribe>> {
        let model = self
            .model
            .lock()
            .map_err(error)?
            .clone()
            .ok_or_else(|| error("The speech model was disposed"))?;
        // Copied before the call returns: the caller may reuse its buffer.
        let samples = samples.map(|s| s.to_vec());
        Ok(AsyncTask::new(Transcribe {
            model,
            path,
            samples,
            rate,
        }))
    }

    /// Release the weights once the running transcriptions end.
    #[napi]
    pub fn dispose(&self) -> Result<()> {
        self.model.lock().map_err(error)?.take();
        Ok(())
    }
}

pub struct Transcribe {
    model: Model,
    path: Option<String>,
    samples: Option<Vec<f32>>,
    rate: u32,
}

impl Task for Transcribe {
    type Output = speech::Transcript;
    type JsValue = Transcript;

    fn compute(&mut self) -> Result<Self::Output> {
        let (model, device) = &*self.model;
        with_stream(*device, || {
            let samples = if let Some(path) = &self.path {
                speech::read_wav(path).map_err(error)?
            } else {
                let mut samples = self.samples.take().unwrap_or_default();
                if self.rate != SAMPLE_RATE as u32 {
                    samples = speech::resample(&samples, self.rate).map_err(error)?;
                }
                let len = i32::try_from(samples.len())
                    .map_err(|_| error("The recording has more than 2³¹ samples"))?;
                Array::from_slice(&samples, [len])
            };
            model.transcribe(&samples).map_err(error)
        })
    }

    fn resolve(&mut self, _: Env, t: Self::Output) -> Result<Transcript> {
        let span = |text, start, end| Span {
            text,
            start: seconds(start),
            end: seconds(end),
        };
        Ok(Transcript {
            text: t.text,
            segments: t
                .segments
                .into_iter()
                .map(|s| span(s.text, s.start, s.end))
                .collect(),
            words: t
                .words
                .into_iter()
                .map(|w| span(w.text, w.start, w.end))
                .collect(),
            tokens: t
                .tokens
                .into_iter()
                .map(|k| Token {
                    id: k.id,
                    text: k.text,
                    start: seconds(k.start),
                    end: seconds(k.end),
                })
                .collect(),
            language: t.language,
        })
    }
}
