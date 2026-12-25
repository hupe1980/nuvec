//! Speech: recognition with word times, WAV files and log-mel features.
//!
//! [`LogMel`] turns 16 kHz samples into the features of Whisper ([`LogMel::whisper`]) or of
//! NVIDIA's NeMo models such as Parakeet ([`LogMel::nemo`]), on Metal and the CPU.
//! [`read_wav`] reads a WAV file as such samples, and a [`Transcriber`] ([`parakeet::Parakeet`]
//! or [`whisper::Whisper`]) turns them into text with times.
//!
//! ```
//! use nuvec::{DType, ops};
//! use nuvec_lm::speech::LogMel;
//!
//! let samples = ops::zeros([16_000], DType::F32); // one second
//! let features = LogMel::whisper(128).features(&samples);
//! assert_eq!(features.shape(), [100, 128]); // frames, mel bands
//! ```

use nuvec::fft::{self, Stft};
use nuvec::ops::{self, PadMode};
use nuvec::{Array, DType, Error, OpErrorKind, Result, VarOptions};

pub mod parakeet;
pub mod whisper;

/// The sample rate of every speech model here, in Hz.
pub const SAMPLE_RATE: i32 = 16_000;

/// How a power spectrum on the mel scale becomes features.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Scale {
    /// `log10`, at most 8 below the clip's maximum, mapped to about −1..1.
    Whisper,
    /// The natural logarithm, then each band of a clip to mean 0 and deviation 1.
    PerBand,
}

/// A log-mel front end: `[.., samples]` at 16 kHz to `[.., frames, mel bands]`, one frame
/// every `hop` samples.
#[derive(Debug, Clone)]
pub struct LogMel {
    stft: Stft,
    hop: i32,
    /// `[frequencies, mel bands]`.
    filters: Array,
    preemphasis: Option<f32>,
    scale: Scale,
    /// Added to the mel power before the logarithm of [`Scale::PerBand`].
    guard: f32,
}

impl LogMel {
    /// Whisper's features: 25 ms periodic Hann windows every 10 ms, 80 or 128 mel bands
    /// (128 from large-v3 on).
    pub fn whisper(n_mels: i32) -> Self {
        let window = ops::hanning(401).i(..400);
        Self {
            stft: Stft::new(400).hop(160).window(&window),
            hop: 160,
            filters: mel_filters(SAMPLE_RATE, 400, n_mels).t(),
            preemphasis: None,
            scale: Scale::Whisper,
            guard: 0.0,
        }
    }

    /// NeMo's features (Parakeet, Canary, Nemotron) as its `AudioToMelSpectrogramPreprocessor`
    /// computes them when evaluating: pre-emphasis 0.97, symmetric Hann windows of `window`
    /// samples in transforms of `n_fft` every `hop`, each band normalized over the clip.
    /// Parakeet-TDT-0.6B-v3 uses `nemo(512, 400, 160, 128)`.
    pub fn nemo(n_fft: i32, window: i32, hop: i32, n_mels: i32) -> Self {
        Self {
            stft: Stft::new(n_fft)
                .hop(hop)
                .window(&ops::hanning(window))
                .pad_mode(PadMode::Constant),
            hop,
            filters: mel_filters(SAMPLE_RATE, n_fft, n_mels).t(),
            preemphasis: Some(0.97),
            scale: Scale::PerBand,
            guard: 2f32.powi(-24),
        }
    }

    /// The value added to the mel power before the logarithm of NeMo's features, in place
    /// of NeMo's 2⁻²⁴. A larger one keeps silent bands near the level of speech.
    pub fn guard(mut self, value: f32) -> Self {
        self.guard = value;
        self
    }

    /// The features of `samples` (`[.., samples]`, float32 in −1..1): `[.., frames, bands]`
    /// with `samples / hop` frames. Each clip of a batch is scaled on its own.
    #[track_caller]
    pub fn features(&self, samples: &Array) -> Array {
        let n = samples.shape().last().copied().unwrap_or(0);
        // A hop below 1 and a missing samples axis are the transform's errors to report.
        let frames = match samples.ndim() {
            0 => 1,
            _ if self.hop < 1 => 1,
            _ => n / self.hop,
        };
        let samples = match self.preemphasis {
            Some(k) if n > 1 => ops::concatenate(
                &[
                    samples.i((nuvec::Ellipsis, ..1)),
                    samples.i((nuvec::Ellipsis, 1..)) - samples.i((nuvec::Ellipsis, ..n - 1)) * k,
                ],
                -1,
            ),
            _ => samples.clone(),
        };
        // `[.., frequencies, frames]`; the frame centered past the last hop is not a feature.
        if frames == 0 {
            let mut shape = samples.shape().to_vec();
            shape.pop();
            // Filters that could not be built are the error to report.
            let Some(&bands) = self.filters.shape().get(1) else {
                return self.filters.clone();
            };
            shape.extend([0, bands]);
            return ops::zeros(&shape[..], DType::F32);
        }
        let power = fft::spectrogram(&samples, &self.stft)
            .i((nuvec::Ellipsis, ..frames))
            .swapaxes(-1, -2);
        let mel = power.matmul(&self.filters);
        match self.scale {
            Scale::Whisper => {
                let log = mel.maximum(1e-10).log10();
                let floor = log.max_keepdims([-2, -1]) - 8.0;
                (log.maximum(&floor) + 4.0) / 4.0
            }
            Scale::PerBand => {
                let log = (mel + self.guard).log();
                let options = VarOptions {
                    ddof: 1,
                    keepdims: true,
                };
                let deviation = log.std_with(-2, options);
                // One frame has no deviation: NeMo counts it as 0.
                let deviation = ops::nan_to_num(&deviation, ops::NanToNum::new());
                (&log - log.mean_keepdims(-2)) / (deviation + 1e-5)
            }
        }
    }
}

fn hz_to_mel(hz: f64) -> f64 {
    if hz >= 1000.0 {
        15.0 + (hz / 1000.0).ln() / (6.4f64.ln() / 27.0)
    } else {
        hz * 3.0 / 200.0
    }
}

fn mel_to_hz(mel: f64) -> f64 {
    if mel >= 15.0 {
        1000.0 * ((6.4f64.ln() / 27.0) * (mel - 15.0)).exp()
    } else {
        mel * 200.0 / 3.0
    }
}

/// The triangular mel filters of librosa's `filters.mel` (Slaney's scale and area
/// normalization, 0 Hz to half the sample rate): `[n_mels, n_fft / 2 + 1]`, float32.
#[track_caller]
pub fn mel_filters(sample_rate: i32, n_fft: i32, n_mels: i32) -> Array {
    if sample_rate < 1 || !(1..=1 << 24).contains(&n_fft) || !(1..=1 << 12).contains(&n_mels) {
        return Array::failure(
            "speech::mel_filters",
            OpErrorKind::InvalidArgument(format!(
                "{n_mels} mel bands over transforms of {n_fft} values at {sample_rate} Hz"
            )),
        );
    }
    let (bands, bins) = (n_mels as usize, (n_fft / 2 + 1) as usize);
    let top = hz_to_mel(f64::from(sample_rate) / 2.0);
    let edges: Vec<f64> = (0..bands + 2)
        .map(|i| mel_to_hz(top * i as f64 / (bands + 1) as f64))
        .collect();
    let mut weights = Vec::with_capacity(bands * bins);
    for band in 0..bands {
        let (low, mid, high) = (edges[band], edges[band + 1], edges[band + 2]);
        for bin in 0..bins {
            let hz = bin as f64 * f64::from(sample_rate) / f64::from(n_fft);
            let triangle = ((hz - low) / (mid - low)).min((high - hz) / (high - mid));
            // librosa rounds the triangle to float32 before it scales it.
            let triangle = f64::from(triangle.max(0.0) as f32);
            weights.push((triangle * 2.0 / (high - low)) as f32);
        }
    }
    Array::from_slice(&weights, [bands as i32, bins as i32])
}

/// A token of a transcript with its time in the clip, in seconds.
#[derive(Debug, Clone, PartialEq)]
pub struct Token {
    /// The index in the vocabulary.
    pub id: u32,
    /// The piece of text, a leading space for the start of a word.
    pub text: String,
    /// When it starts.
    pub start: f32,
    /// When it ends.
    pub end: f32,
}

/// A word of a transcript with its time in the clip, in seconds.
#[derive(Debug, Clone, PartialEq)]
pub struct Word {
    /// The word with its punctuation.
    pub text: String,
    /// When it starts.
    pub start: f32,
    /// When it ends.
    pub end: f32,
}

/// A stretch of a transcript with its time in the clip, in seconds: a sentence from
/// Parakeet, the text between two of Whisper's time marks.
#[derive(Debug, Clone, PartialEq)]
pub struct Segment {
    /// The text.
    pub text: String,
    /// When it starts.
    pub start: f32,
    /// When it ends.
    pub end: f32,
}

/// What a clip says.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Transcript {
    /// The text.
    pub text: String,
    /// Its segments.
    pub segments: Vec<Segment>,
    /// Its words.
    pub words: Vec<Word>,
    /// Its tokens.
    pub tokens: Vec<Token>,
    /// The language as a code such as `en`, from models that tell it.
    pub language: Option<String>,
}

/// A speech recognizer, chosen by the checkpoint's `config.json`: [`whisper::Whisper`] or
/// [`parakeet::Parakeet`].
pub enum Transcriber {
    /// Parakeet-TDT.
    Parakeet(Box<parakeet::Parakeet>),
    /// Whisper.
    Whisper(Box<whisper::Whisper>),
}

/// `dtype` for the weights of a model on a GPU, float32 for one on the CPU, which computes in it.
#[must_use]
pub fn weight_dtype(dtype: DType) -> DType {
    match nuvec::default_stream().device.kind {
        nuvec::DeviceKind::Cpu => DType::F32,
        _ => dtype,
    }
}

impl Transcriber {
    /// Downloads a checkpoint from the Hub (once) and loads it in half precision, on the CPU
    /// in float32.
    #[cfg(unix)]
    pub fn from_hub(repo: &str) -> Result<Self> {
        Self::open(crate::hub::download(repo, &crate::hub::Options::default())?)
    }

    /// Loads the checkpoint in `dir` in half precision, on the CPU in float32.
    pub fn open(dir: impl AsRef<std::path::Path>) -> Result<Self> {
        let dir = dir.as_ref();
        let file = dir.join("config.json");
        let fail = |m: String| Error::InvalidArgument(format!("{}: {m}", file.display()));
        let config = std::fs::read(&file).map_err(|e| fail(e.to_string()))?;
        let config = nuvec_io::json::parse(&config).map_err(|e| fail(e.to_string()))?;
        if config.get("n_audio_ctx").is_some() {
            let dtype = weight_dtype(DType::F16);
            Ok(Self::Whisper(Box::new(whisper::Whisper::open(dir, dtype)?)))
        } else if config.get("decoding").is_some() {
            let dtype = weight_dtype(DType::BF16);
            Ok(Self::Parakeet(Box::new(parakeet::Parakeet::open(
                dir, dtype,
            )?)))
        } else {
            Err(fail(
                "neither an MLX Whisper checkpoint (n_audio_ctx) nor a Parakeet-TDT one (decoding); \
                 try mlx-community/whisper-large-v3-turbo or mlx-community/parakeet-tdt-0.6b-v3"
                    .into(),
            ))
        }
    }

    /// Sets the spoken language as a code such as `de`, for models that detect it otherwise.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidArgument`] for a code the model does not know, and for Parakeet,
    /// which takes no language.
    pub fn language(self, code: &str) -> Result<Self> {
        match self {
            Self::Whisper(model) => Ok(Self::Whisper(Box::new(model.language(code)?))),
            Self::Parakeet(_) => Err(Error::InvalidArgument(
                "parakeet: the language cannot be set; the model takes no language prompt".into(),
            )),
        }
    }

    /// The transcript of one clip of 16 kHz samples (`[samples]`, float32 in −1..1), of any
    /// length.
    pub fn transcribe(&self, samples: &Array) -> Result<Transcript> {
        match self {
            Self::Parakeet(model) => model.transcribe(samples),
            Self::Whisper(model) => model.transcribe(samples),
        }
    }
}

/// A WAV file as 16 kHz mono samples in −1..1: `[samples]`, float32.
///
/// Reads 16, 24 and 32-bit integer and 32-bit float PCM. Channels are averaged, and any other
/// sample rate goes through [`resample`].
///
/// # Errors
///
/// [`Error::Io`] for a file that cannot be read; [`Error::InvalidArgument`] for one that is
/// not such a WAV file, holds no whole sample or holds a sample that is not a number.
pub fn read_wav(path: impl AsRef<std::path::Path>) -> Result<Array> {
    let path = path.as_ref();
    let fail = |m: &str| Error::InvalidArgument(format!("{}: {m}", path.display()));
    let bytes = std::fs::read(path).map_err(|e| Error::Io(format!("{}: {e}", path.display())))?;
    let (samples, rate) = wav(&bytes).map_err(fail)?;
    let samples = resample(&samples, rate).map_err(|_| fail("too long"))?;
    let len = i32::try_from(samples.len()).map_err(|_| fail("too long"))?;
    Ok(Array::from_slice(&samples, [len]))
}

/// The mono samples and the sample rate of a WAV file's bytes.
fn wav(bytes: &[u8]) -> std::result::Result<(Vec<f32>, u32), &'static str> {
    let u16_at = |b: &[u8], at: usize| u16::from_le_bytes([b[at], b[at + 1]]);
    let u32_at = |b: &[u8], at: usize| u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]]);
    if bytes.len() < 12 || &bytes[..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err("not a RIFF WAVE file");
    }
    let mut format = None;
    let mut at = 12;
    while bytes.len() - at >= 8 {
        let size = u32_at(bytes, at + 4) as usize;
        // A chunk that claims more than the file holds ends with the file.
        let body = &bytes[at + 8..(at + 8).saturating_add(size).min(bytes.len())];
        match &bytes[at..at + 4] {
            b"fmt " if body.len() >= 16 => {
                let extensible = u16_at(body, 0) == 0xFFFE && body.len() >= 26;
                let tag = u16_at(body, if extensible { 24 } else { 0 });
                format = Some((tag, u16_at(body, 2), u32_at(body, 4), u16_at(body, 14)));
            }
            b"data" => {
                let (tag, channels, rate, bits) = format.ok_or("no fmt chunk before the data")?;
                if !(1..=64).contains(&channels) || !(1_000..=768_000).contains(&rate) {
                    return Err("unsupported channel count or sample rate");
                }
                let value: fn(&[u8]) -> f32 = match (tag, bits) {
                    (1, 16) => |b| f32::from(i16::from_le_bytes([b[0], b[1]])) / 32768.0,
                    (1, 24) => {
                        |b| (i32::from_le_bytes([0, b[0], b[1], b[2]]) >> 8) as f32 / 8388608.0
                    }
                    (1, 32) => {
                        |b| i32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f32 / 2147483648.0
                    }
                    (3, 32) => |b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]),
                    _ => {
                        return Err("only 16, 24 and 32-bit integer and 32-bit float PCM are read");
                    }
                };
                let width = usize::from(bits / 8);
                let channels = usize::from(channels);
                let samples: Vec<f32> = body
                    .chunks_exact(width * channels)
                    .map(|frame| {
                        frame.chunks_exact(width).map(value).sum::<f32>() / channels as f32
                    })
                    .collect();
                if samples.is_empty() {
                    return Err("no samples");
                }
                if samples.iter().any(|x| !x.is_finite() || x.abs() > 1e6) {
                    return Err("a sample that is not a sound level");
                }
                return Ok((samples, rate));
            }
            _ => {}
        }
        // Chunks are padded to an even size.
        at = (at + 8)
            .saturating_add(size)
            .saturating_add(size & 1)
            .min(bytes.len());
    }
    Err("no data chunk")
}

/// `samples` at `rate` Hz as 16 kHz samples: a Kaiser-windowed sinc filter with 16 zero
/// crossings on each side, cut off just below the lower of the two Nyquist frequencies.
///
/// # Errors
///
/// [`Error::InvalidArgument`] for a rate outside 1,000 to 768,000 Hz and for more than
/// 2³¹ − 1 resulting samples.
pub fn resample(samples: &[f32], rate: u32) -> Result<Vec<f32>> {
    let to = SAMPLE_RATE as u64;
    let from = u64::from(rate);
    if !(1_000..=768_000).contains(&rate) {
        return Err(Error::InvalidArgument(format!(
            "resample: a rate of {rate} Hz; 1,000 to 768,000 Hz are read"
        )));
    }
    if (samples.len() as u64).saturating_mul(to) / from > i32::MAX as u64 {
        return Err(Error::InvalidArgument("resample: too many samples".into()));
    }
    if from == to || samples.is_empty() {
        return Ok(samples.to_vec());
    }
    let gcd = {
        let (mut a, mut b) = (from, to);
        while b != 0 {
            (a, b) = (b, a % b);
        }
        a
    };
    // Output `n` sits at input position `n · step / phases`.
    let (phases, step) = (to / gcd, from / gcd);
    // The cutoff in cycles per input sample, and the taps on each side.
    let cutoff = 0.5 * 0.95 * (to as f64 / from as f64).min(1.0);
    let half = (16.0 / (2.0 * cutoff)).ceil() as i64;
    let bessel = |x: f64| {
        let (mut sum, mut term) = (1.0, 1.0);
        for k in 1..32 {
            term *= (x / (2.0 * k as f64)).powi(2);
            sum += term;
        }
        sum
    };
    let beta = 9.0;
    // One row of taps per phase, made when an output first needs it.
    let row = |phase: u64| -> Vec<f32> {
        let shift = phase as f64 / phases as f64;
        let row: Vec<f64> = (-half..=half)
            .map(|k| {
                let t = k as f64 - shift;
                let x = 2.0 * cutoff * t;
                let sinc = if x == 0.0 {
                    1.0
                } else {
                    (std::f64::consts::PI * x).sin() / (std::f64::consts::PI * x)
                };
                let u = t / (half as f64 + 1.0);
                sinc * bessel(beta * (1.0 - u * u).max(0.0).sqrt())
            })
            .collect();
        let sum: f64 = row.iter().sum();
        row.into_iter().map(|v| (v / sum) as f32).collect()
    };
    let mut rows: Vec<Vec<f32>> = vec![Vec::new(); phases as usize];
    let len = (samples.len() as u64 * phases).div_ceil(step);
    Ok((0..len)
        .map(|n| {
            let at = (n * step / phases) as i64;
            let phase = n * step % phases;
            let taps = &mut rows[phase as usize];
            if taps.is_empty() {
                *taps = row(phase);
            }
            let first = at - half;
            taps.iter()
                .enumerate()
                .filter_map(|(i, w)| {
                    usize::try_from(first + i as i64)
                        .ok()
                        .and_then(|p| samples.get(p))
                        .map(|x| x * w)
                })
                .sum()
        })
        .collect())
}
