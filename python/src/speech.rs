//! `nuvec.speech`.

use std::path::PathBuf;

use nuvec::lm::speech;
use pyo3::prelude::*;

use crate::array::{PyArr, out};
use crate::convert::ArrayArg;
use crate::device::{StreamArg, on};
use crate::dtype::DtypeArg;
use crate::error;

/// A log-mel front end for 16 kHz samples: ``[..., samples]`` to ``[..., frames, bands]``.
#[pyclass(frozen, name = "LogMel", module = "nuvec.speech")]
pub(crate) struct LogMel(speech::LogMel);

#[pymethods]
impl LogMel {
    /// Whisper's features: 25 ms windows every 10 ms, 80 or 128 mel bands.
    #[staticmethod]
    #[pyo3(signature = (n_mels = 128), text_signature = "(n_mels=128)")]
    fn whisper(n_mels: i32) -> Self {
        Self(speech::LogMel::whisper(n_mels))
    }

    /// NeMo's features (Parakeet, Canary): symmetric Hann windows of ``window`` samples in
    /// transforms of ``n_fft`` every ``hop``, each band normalized over the clip. ``guard`` is
    /// added to the mel power before the logarithm (NeMo: 2⁻²⁴).
    #[staticmethod]
    #[pyo3(
        signature = (n_fft = 512, window = 400, hop = 160, n_mels = 128, guard = None),
        text_signature = "(n_fft=512, window=400, hop=160, n_mels=128, guard=None)"
    )]
    fn nemo(n_fft: i32, window: i32, hop: i32, n_mels: i32, guard: Option<f32>) -> Self {
        let front = speech::LogMel::nemo(n_fft, window, hop, n_mels);
        Self(match guard {
            Some(guard) => front.guard(guard),
            None => front,
        })
    }

    /// The features of ``samples`` (float32 in −1..1), with ``samples // hop`` frames.
    #[pyo3(signature = (samples, stream = None))]
    fn __call__(&self, samples: ArrayArg, stream: Option<StreamArg>) -> PyResult<PyArr> {
        out(on(stream, || self.0.features(&samples.0)))
    }
}

/// librosa's Slaney mel filters from 0 Hz to half the sample rate: ``[n_mels, n_fft // 2 + 1]``.
#[pyfunction]
#[pyo3(
    signature = (sample_rate, n_fft, n_mels, stream = None),
    text_signature = "(sample_rate, n_fft, n_mels, stream=None)"
)]
pub(crate) fn mel_filters(
    sample_rate: i32,
    n_fft: i32,
    n_mels: i32,
    stream: Option<StreamArg>,
) -> PyResult<PyArr> {
    out(on(stream, || {
        speech::mel_filters(sample_rate, n_fft, n_mels)
    }))
}

/// A WAV file as 16 kHz mono float32 samples in −1..1 (integer PCM of 16, 24 or 32 bits or
/// 32-bit float; channels averaged, other sample rates resampled).
#[pyfunction]
#[pyo3(text_signature = "(path)")]
pub(crate) fn read_wav(py: Python<'_>, path: std::path::PathBuf) -> PyResult<PyArr> {
    out(py.detach(|| speech::read_wav(path)).map_err(error)?)
}

/// ``samples`` (one clip, float32) recorded at ``rate`` Hz as 16 kHz samples.
#[pyfunction]
#[pyo3(text_signature = "(samples, rate)")]
pub(crate) fn resample(py: Python<'_>, samples: ArrayArg, rate: u32) -> PyResult<PyArr> {
    if samples.0.ndim() != 1 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "resample expects one clip of samples",
        ));
    }
    let resampled = py
        .detach(|| {
            let host = samples.0.astype(nuvec::DType::F32).to_vec::<f32>()?;
            let host = speech::resample(&host, rate)?;
            let len = i32::try_from(host.len())
                .map_err(|_| nuvec::Error::InvalidArgument("resample: too long".into()))?;
            Ok(nuvec::Array::from_slice(&host, [len]))
        })
        .map_err(error)?;
    out(resampled)
}

/// A token of a transcript: its ``id``, ``text`` (a leading space starts a word) and its
/// ``start`` and ``end`` in seconds.
#[pyclass(frozen, get_all, name = "Token", module = "nuvec.speech")]
pub(crate) struct Token {
    id: u32,
    text: String,
    start: f32,
    end: f32,
}

/// A word of a transcript: its ``text`` and its ``start`` and ``end`` in seconds.
#[pyclass(frozen, get_all, name = "Word", module = "nuvec.speech")]
pub(crate) struct Word {
    text: String,
    start: f32,
    end: f32,
}

#[pymethods]
impl Word {
    fn __repr__(&self) -> String {
        format!("Word({:?}, {:.2}–{:.2} s)", self.text, self.start, self.end)
    }
}

#[pymethods]
impl Token {
    fn __repr__(&self) -> String {
        format!(
            "Token({}, {:?}, {:.2}–{:.2} s)",
            self.id, self.text, self.start, self.end
        )
    }
}

/// A stretch of a transcript (a sentence from Parakeet, the text between two of Whisper's
/// time marks): its ``text`` and its ``start`` and ``end`` in seconds.
#[pyclass(frozen, get_all, name = "Segment", module = "nuvec.speech")]
pub(crate) struct Segment {
    text: String,
    start: f32,
    end: f32,
}

#[pymethods]
impl Segment {
    fn __repr__(&self) -> String {
        format!(
            "Segment({:?}, {:.2}–{:.2} s)",
            self.text, self.start, self.end
        )
    }
}

/// What a clip says: its ``text``, ``segments``, ``words`` and ``tokens``, and its
/// ``language`` (a code such as ``en``) from models that tell it.
#[pyclass(frozen, get_all, name = "Transcript", module = "nuvec.speech")]
pub(crate) struct Transcript {
    text: String,
    segments: Vec<Py<Segment>>,
    words: Vec<Py<Word>>,
    tokens: Vec<Py<Token>>,
    language: Option<String>,
}

#[pymethods]
impl Transcript {
    fn __str__(&self) -> String {
        self.text.clone()
    }

    fn __repr__(&self) -> String {
        format!("Transcript({:?})", self.text)
    }
}

/// The directory of a checkpoint: ``source`` itself, or the Hub repository it names.
fn checkpoint(source: &std::path::Path) -> nuvec::Result<PathBuf> {
    match source.is_dir() {
        true => Ok(source.to_owned()),
        false => nuvec::lm::hub::download(
            &source.to_string_lossy(),
            &nuvec::lm::hub::Options::default(),
        ),
    }
}

/// The speech recognizer of a checkpoint: a ``Parakeet`` or a ``Whisper``, in half precision.
///
/// ``source`` is a directory or a Hub id such as ``mlx-community/parakeet-tdt-0.6b-v3`` or
/// ``mlx-community/whisper-large-v3-turbo``; ``language`` sets Whisper's (default: detected).
#[pyfunction]
#[pyo3(signature = (source, language = None) -> "Parakeet | Whisper")]
pub(crate) fn load(py: Python<'_>, source: PathBuf, language: Option<&str>) -> PyResult<Py<PyAny>> {
    let model = py
        .detach(|| {
            let model = speech::Transcriber::open(checkpoint(&source)?)?;
            match language {
                Some(code) => model.language(code),
                None => Ok(model),
            }
        })
        .map_err(error)?;
    Ok(match model {
        speech::Transcriber::Parakeet(m) => Py::new(py, Parakeet(*m))?.into_any(),
        speech::Transcriber::Whisper(m) => Py::new(py, Whisper(*m))?.into_any(),
    })
}

/// NVIDIA's Parakeet-TDT speech recognizer.
///
/// ``source`` is a directory with ``config.json`` and ``model.safetensors`` or a Hub id such
/// as ``mlx-community/parakeet-tdt-0.6b-v3``; ``dtype`` is the encoder's (default:
/// ``bfloat16``, and ``float32`` on the CPU).
#[pyclass(frozen, name = "Parakeet", module = "nuvec.speech")]
pub(crate) struct Parakeet(speech::parakeet::Parakeet);

#[pymethods]
impl Parakeet {
    #[new]
    #[pyo3(signature = (source, dtype = None))]
    fn new(py: Python<'_>, source: PathBuf, dtype: Option<DtypeArg>) -> PyResult<Self> {
        let dtype = dtype.map_or_else(|| speech::weight_dtype(nuvec::DType::BF16), |d| d.0);
        py.detach(|| speech::parakeet::Parakeet::open(checkpoint(&source)?, dtype))
            .map(Self)
            .map_err(error)
    }

    /// The transcript of one clip of 16 kHz mono samples (float32 in −1..1), of any length.
    #[pyo3(text_signature = "($self, samples)")]
    fn transcribe(&self, py: Python<'_>, samples: ArrayArg) -> PyResult<Transcript> {
        let t = py
            .detach(|| self.0.transcribe(&samples.0.astype(nuvec::DType::F32)))
            .map_err(error)?;
        transcript(py, t)
    }
}

/// OpenAI's Whisper speech recognizer.
///
/// ``source`` is a directory with ``config.json`` and ``weights.safetensors`` or a Hub id such
/// as ``mlx-community/whisper-large-v3-turbo``; ``dtype`` defaults to ``float16``, and
/// to ``float32`` on the CPU; ``language`` is a code such as ``en`` (default: detected).
#[pyclass(frozen, name = "Whisper", module = "nuvec.speech")]
pub(crate) struct Whisper(speech::whisper::Whisper);

#[pymethods]
impl Whisper {
    #[new]
    #[pyo3(signature = (source, dtype = None, language = None))]
    fn new(
        py: Python<'_>,
        source: PathBuf,
        dtype: Option<DtypeArg>,
        language: Option<&str>,
    ) -> PyResult<Self> {
        let dtype = dtype.map_or_else(|| speech::weight_dtype(nuvec::DType::F16), |d| d.0);
        py.detach(|| {
            let model = speech::whisper::Whisper::open(checkpoint(&source)?, dtype)?;
            match language {
                Some(code) => model.language(code),
                None => Ok(model),
            }
        })
        .map(Self)
        .map_err(error)
    }

    /// The transcript of one clip of 16 kHz mono samples (float32 in −1..1), of any length.
    #[pyo3(text_signature = "($self, samples)")]
    fn transcribe(&self, py: Python<'_>, samples: ArrayArg) -> PyResult<Transcript> {
        let t = py
            .detach(|| self.0.transcribe(&samples.0.astype(nuvec::DType::F32)))
            .map_err(error)?;
        transcript(py, t)
    }
}

fn transcript(py: Python<'_>, t: speech::Transcript) -> PyResult<Transcript> {
    let segments = t
        .segments
        .into_iter()
        .map(|s| {
            Py::new(
                py,
                Segment {
                    text: s.text,
                    start: s.start,
                    end: s.end,
                },
            )
        })
        .collect::<PyResult<_>>()?;
    let words = t
        .words
        .into_iter()
        .map(|w| {
            Py::new(
                py,
                Word {
                    text: w.text,
                    start: w.start,
                    end: w.end,
                },
            )
        })
        .collect::<PyResult<_>>()?;
    let tokens = t
        .tokens
        .into_iter()
        .map(|k| {
            Py::new(
                py,
                Token {
                    id: k.id,
                    text: k.text,
                    start: k.start,
                    end: k.end,
                },
            )
        })
        .collect::<PyResult<_>>()?;
    Ok(Transcript {
        text: t.text,
        segments,
        words,
        tokens,
        language: t.language,
    })
}
