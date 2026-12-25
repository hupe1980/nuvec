//! OpenAI's Whisper: a transformer encoder over 30 s of sound and a text decoder.
//!
//! - **Checkpoints:** MLX conversions of the multilingual models, such as
//!   `mlx-community/whisper-large-v3-turbo` (`config.json` and `weights.safetensors`).
//! - **Encoder and decoder:** on the default device, in the dtype chosen at load. The
//!   decoder keeps its keys and values between tokens.
//! - **Decoding:** greedy with OpenAI's rules for time marks. A recording is read in windows
//!   of 30 s, each starting at the last time mark of the one before.
//! - **Words:** each token's time comes from the decoder's attention to the sound, aligned
//!   by dynamic time warping.
//! - **Language:** detected from the first window unless [`Whisper::language`] sets it.
//!
//! ```no_run
//! use nuvec_lm::speech::whisper::Whisper;
//!
//! # fn main() -> nuvec::Result<()> {
//! let model = Whisper::from_hub("mlx-community/whisper-large-v3-turbo")?;
//! let samples = nuvec::ops::zeros([16_000 * 5], nuvec::DType::F32); // 16 kHz, −1..1
//! let transcript = model.transcribe(&samples)?;
//! println!("{:?}: {}", transcript.language, transcript.text);
//! # Ok(())
//! # }
//! ```

use std::path::Path;

use nuvec::fast::{self, AttentionMask, AttentionOptions};
use nuvec::ops;
use nuvec::{Array, DType, Error, Result};
use nuvec_io::json::{self, Json};

use super::{LogMel, SAMPLE_RATE, Segment, Token, Transcript, Word};

/// The token bytes of ids below the special tokens: a length byte, then the bytes.
const VOCABULARY: &[u8] = include_bytes!("whisper/vocab.bin");

/// Ids below this one are text.
const END_OF_TEXT: u32 = 50257;
const START: u32 = 50258;

/// The languages in the order of their tokens.
const LANGUAGES: [&str; 100] = [
    "en", "zh", "de", "es", "ru", "ko", "fr", "ja", "pt", "tr", "pl", "ca", "nl", "ar", "sv", "it",
    "id", "hi", "fi", "vi", "he", "uk", "el", "ms", "cs", "ro", "da", "hu", "ta", "no", "th", "ur",
    "hr", "bg", "lt", "la", "mi", "ml", "cy", "sk", "te", "fa", "lv", "bn", "sr", "az", "sl", "kn",
    "et", "mk", "br", "eu", "is", "hy", "ne", "mn", "bs", "kk", "sq", "sw", "gl", "mr", "pa", "si",
    "km", "sn", "yo", "so", "af", "oc", "ka", "be", "tg", "sd", "gu", "am", "yi", "lo", "uz", "fo",
    "ht", "ps", "tk", "nn", "mt", "sa", "lb", "my", "bo", "tl", "mg", "as", "tt", "haw", "ln",
    "ha", "ba", "jw", "su", "yue",
];

/// Tokens that are not speech (brackets, notes, quotes on their own), never sampled.
const NON_SPEECH: [u32; 82] = [
    1, 2, 7, 8, 9, 10, 14, 25, 26, 27, 28, 29, 31, 58, 59, 60, 61, 62, 63, 90, 91, 92, 93, 359,
    503, 522, 542, 873, 893, 902, 918, 922, 931, 1350, 1853, 1982, 2460, 2627, 3246, 3253, 3268,
    3536, 3846, 3961, 4183, 4667, 6585, 6647, 7273, 9061, 9383, 10428, 10929, 11938, 12033, 12331,
    12562, 13793, 14157, 14635, 15265, 15618, 16553, 16604, 18362, 18956, 20075, 21675, 22520,
    26130, 26161, 26435, 28279, 29464, 31650, 32302, 32470, 36865, 42863, 47425, 49870, 50254,
];

/// Seconds per time mark.
const MARK_SECONDS: f32 = 0.02;
/// Feature frames per time mark.
const MARK_FRAMES: i32 = 2;
/// The first time mark of a window is at most this many marks in (1 s).
const FIRST_MARK_LIMIT: u32 = 50;
/// A window without speech is skipped above this probability of silence, unless the
/// decoded text is confident.
const SILENCE: f32 = 0.6;
/// The mean log-probability from which a text counts as confident.
const CONFIDENT: f32 = -1.0;

fn invalid(m: impl std::fmt::Display) -> Error {
    Error::InvalidArgument(format!("whisper: {m}"))
}

struct Linear {
    /// `[inputs, outputs]`: the transposed weight.
    weight: Array,
    bias: Option<Array>,
}

impl Linear {
    fn run(&self, x: &Array) -> Array {
        let y = x.matmul(&self.weight);
        match &self.bias {
            Some(b) => y + b,
            None => y,
        }
    }
}

struct Norm {
    weight: Array,
    bias: Array,
}

impl Norm {
    fn run(&self, x: &Array) -> Array {
        fast::layer_norm(x, &self.weight, &self.bias, 1e-5)
    }
}

struct Attention {
    query: Linear,
    key: Linear,
    value: Linear,
    out: Linear,
}

struct Layer {
    attention: Attention,
    attention_norm: Norm,
    /// Attention to the encoded sound, in the decoder.
    cross: Option<(Attention, Norm)>,
    mlp: [Linear; 2],
    mlp_norm: Norm,
}

/// The ids of the tokens that depend on the number of languages.
#[derive(Debug, Clone, Copy)]
struct Special {
    languages: u32,
    transcribe: u32,
    no_speech: u32,
    no_marks: u32,
    /// The first time mark: 0 s.
    mark: u32,
}

/// The decoder's state for one window: the sound's keys and values per layer, and those of
/// the tokens so far.
struct State {
    cross: Vec<(Array, Array)>,
    own: Vec<Option<(Array, Array)>>,
    tokens: i32,
}

/// A chosen token and what the rules for the next one depend on, `[1]` each.
#[derive(Clone)]
struct Choice {
    token: Array,
    /// Its log-probability.
    gain: Array,
    /// Whether it is a time mark, and whether the token before was one.
    is_mark: Array,
    after_mark: Array,
    /// The last time mark so far, or −1.
    latest: Array,
}

/// The tokens of a window.
struct Decoded {
    tokens: Vec<u32>,
    mean_log_probability: f32,
    silence: f32,
    /// The window reached the token limit before the model ended it.
    cut: bool,
}

/// A Whisper model.
pub struct Whisper {
    front: LogMel,
    /// `[state, 3, bands]` and `[state, 3, state]` with their biases.
    convs: [(Array, Array); 2],
    /// `[positions, state]`.
    positions: Array,
    encoder: Vec<Layer>,
    encoder_norm: Norm,
    /// `[vocabulary, state]`.
    embedding: Array,
    /// `[text positions, state]`.
    text_positions: Array,
    decoder: Vec<Layer>,
    decoder_norm: Norm,
    special: Special,
    /// See [`Whisper::bars`].
    bars: [Array; 2],
    vocabulary: Vec<&'static [u8]>,
    heads: i32,
    text_heads: i32,
    /// Feature frames per window.
    frames: i32,
    dtype: DType,
    language: Option<u32>,
    /// The decoder's (layer, head) pairs whose attention follows the sound in time.
    alignment: Vec<(usize, usize)>,
}

struct Weights {
    tensors: std::collections::BTreeMap<String, Array>,
    dtype: DType,
}

impl Weights {
    fn take(&mut self, name: &str, shape: &[i32]) -> Result<Array> {
        let a = self
            .tensors
            .remove(name)
            .ok_or_else(|| invalid(format!("the checkpoint has no tensor {name}")))?;
        if a.shape() != shape || !matches!(a.dtype(), DType::F16 | DType::F32) {
            return Err(invalid(format!(
                "tensor {name} is {:?} of shape {:?}, not float16 or float32 of shape {shape:?}",
                a.dtype(),
                a.shape()
            )));
        }
        Ok(a.astype(self.dtype))
    }

    fn linear(&mut self, name: &str, outputs: i32, inputs: i32, bias: bool) -> Result<Linear> {
        Ok(Linear {
            weight: self
                .take(&format!("{name}.weight"), &[outputs, inputs])?
                .t(),
            bias: match bias {
                true => Some(self.take(&format!("{name}.bias"), &[outputs])?),
                false => None,
            },
        })
    }

    fn norm(&mut self, name: &str, width: i32) -> Result<Norm> {
        Ok(Norm {
            weight: self.take(&format!("{name}.weight"), &[width])?,
            bias: self.take(&format!("{name}.bias"), &[width])?,
        })
    }

    fn attention(&mut self, name: &str, width: i32) -> Result<Attention> {
        Ok(Attention {
            query: self.linear(&format!("{name}.query"), width, width, true)?,
            key: self.linear(&format!("{name}.key"), width, width, false)?,
            value: self.linear(&format!("{name}.value"), width, width, true)?,
            out: self.linear(&format!("{name}.out"), width, width, true)?,
        })
    }

    fn layer(&mut self, name: &str, width: i32, cross: bool) -> Result<Layer> {
        Ok(Layer {
            attention: self.attention(&format!("{name}.attn"), width)?,
            attention_norm: self.norm(&format!("{name}.attn_ln"), width)?,
            cross: match cross {
                true => Some((
                    self.attention(&format!("{name}.cross_attn"), width)?,
                    self.norm(&format!("{name}.cross_attn_ln"), width)?,
                )),
                false => None,
            },
            mlp: [
                self.linear(&format!("{name}.mlp1"), 4 * width, width, true)?,
                self.linear(&format!("{name}.mlp2"), width, 4 * width, true)?,
            ],
            mlp_norm: self.norm(&format!("{name}.mlp_ln"), width)?,
        })
    }
}

fn int(config: &Json, key: &str, range: std::ops::RangeInclusive<i64>) -> Result<i32> {
    match config.get(key).and_then(Json::as_i64) {
        Some(v) if range.contains(&v) => Ok(v as i32),
        _ => Err(invalid(format!(
            "config.json: {key} must be an integer in {range:?}"
        ))),
    }
}

/// `[.., positions, width]` as `[.., heads, positions, width / heads]`.
fn split(x: &Array, heads: i32) -> Array {
    let shape = x.shape();
    let (clips, positions, width) = (shape[0], shape[1], shape[2]);
    x.reshape([clips, positions, heads, width / heads])
        .transpose([0, 2, 1, 3])
}

fn attend(a: &Attention, q: &Array, k: &Array, v: &Array, heads: i32, causal: bool) -> Array {
    let shape = q.shape().to_vec();
    let scale = ((shape[2] / heads) as f32).powf(-0.5);
    let mut options = AttentionOptions::default();
    if causal {
        options.mask = AttentionMask::Causal;
    }
    let o = fast::scaled_dot_product_attention(&split(q, heads), k, v, scale, &options);
    a.out.run(&o.transpose([0, 2, 1, 3]).reshape(&shape[..]))
}

fn mlp(layer: &Layer, x: &Array) -> Array {
    layer.mlp[1].run(&nuvec_nn::gelu(&layer.mlp[0].run(&layer.mlp_norm.run(x))))
}

fn ids(tokens: &[u32]) -> Array {
    let ids: Vec<i32> = tokens.iter().map(|t| *t as i32).collect();
    Array::from_slice(&ids, [ids.len() as i32])
}

/// The median of each value and its three neighbours on either side, mirrored at the ends of
/// `line`, which has at least four values. Sorts eight places at once.
fn median_of_7(line: &[f32]) -> Vec<f32> {
    const LANES: usize = 8;
    /// Sorts seven values.
    const NETWORK: [(usize, usize); 16] = [
        (0, 6),
        (2, 3),
        (4, 5),
        (0, 2),
        (1, 4),
        (3, 6),
        (0, 1),
        (2, 5),
        (3, 4),
        (1, 2),
        (4, 6),
        (2, 3),
        (4, 5),
        (1, 2),
        (3, 4),
        (5, 6),
    ];
    let n = line.len();
    let mut wide: Vec<f32> = line[1..4].iter().rev().copied().collect();
    wide.extend_from_slice(line);
    wide.extend(line[n - 4..n - 1].iter().rev());
    wide.resize(n + 6 + LANES, 0.0);
    let mut out = Vec::with_capacity(n + LANES);
    for at in (0..n).step_by(LANES) {
        let mut near = [[0f32; LANES]; 7];
        for (k, lanes) in near.iter_mut().enumerate() {
            lanes.copy_from_slice(&wide[at + k..][..LANES]);
        }
        for (low, high) in NETWORK {
            let (a, b) = (near[low], near[high]);
            for l in 0..LANES {
                near[low][l] = if b[l] < a[l] { b[l] } else { a[l] };
                near[high][l] = if b[l] < a[l] { a[l] } else { b[l] };
            }
        }
        out.extend_from_slice(&near[3]);
    }
    out.truncate(n);
    out
}

/// Dynamic time warping over `cost` (`rows × columns`): the column at which the cheapest
/// monotonic path from the first cell to the last enters each row.
fn warp(cost: &[f32], rows: usize, columns: usize) -> Vec<usize> {
    let width = columns + 1;
    let mut total = vec![f32::INFINITY; (rows + 1) * width];
    // 0: from the row and column before; 1: from the row before; 2: from the column before.
    let mut from = vec![2u8; (rows + 1) * width];
    total[0] = 0.0;
    for i in 1..=rows {
        from[i * width] = 1;
        for j in 1..=columns {
            let (both, row, column) = (
                total[(i - 1) * width + j - 1],
                total[(i - 1) * width + j],
                total[i * width + j - 1],
            );
            let (least, step) = if both < row && both < column {
                (both, 0)
            } else if row < both && row < column {
                (row, 1)
            } else {
                (column, 2)
            };
            total[i * width + j] = cost[(i - 1) * columns + j - 1] + least;
            from[i * width + j] = step;
        }
    }
    let mut starts = vec![0usize; rows];
    let (mut i, mut j) = (rows, columns);
    while i > 0 && j > 0 {
        // The path is walked backwards: the last visit of a row is its first column.
        starts[i - 1] = j - 1;
        match from[i * width + j] {
            0 => (i, j) = (i - 1, j - 1),
            1 => i -= 1,
            _ => j -= 1,
        }
    }
    starts
}

/// The text of each token: tokens that only together are whole characters give their text
/// at the last of them, and bytes that never become a character are replaced.
fn whole(pieces: &[&[u8]]) -> Vec<String> {
    let mut texts = vec![String::new(); pieces.len()];
    let mut bytes: Vec<u8> = Vec::new();
    for (i, piece) in pieces.iter().enumerate() {
        let held = bytes.len();
        bytes.extend_from_slice(piece);
        let unfinished = |b: &[u8]| std::str::from_utf8(b).is_err_and(|e| e.error_len().is_none());
        if held > 0 && std::str::from_utf8(&bytes).is_err() && !unfinished(&bytes) {
            // The tokens before this one never became a character.
            texts[i - 1] = String::from_utf8_lossy(&bytes[..held]).into_owned();
            bytes.drain(..held);
        }
        if unfinished(&bytes) && i + 1 < pieces.len() {
            continue;
        }
        texts[i] = String::from_utf8_lossy(&bytes).into_owned();
        bytes.clear();
    }
    texts
}

/// A word and the index of its first token.
struct Timed {
    word: Word,
    first: usize,
}

/// The words of timed tokens, as OpenAI's `split_to_word_tokens`, `merge_punctuations` and
/// `add_word_timestamps`: a word starts at a space (or at every character in languages
/// written without spaces), punctuation joins the word it belongs to, and words beside a
/// pause are cut to a plausible length. `segments` are the token counts and times of the
/// window's segments; `spoken` is where speech last ended, and is moved on.
fn words(
    tokens: &[Token],
    pieces: &[&[u8]],
    spaces: bool,
    segments: &mut [(usize, f32, f32)],
    spoken: &mut f32,
) -> Vec<Vec<Word>> {
    let mut units: Vec<Timed> = Vec::new();
    let mut start = None;
    for (i, (token, text)) in tokens.iter().zip(whole(pieces)).enumerate() {
        let (first, begin) = *start.get_or_insert((i, token.start));
        if !text.is_empty() || i + 1 == tokens.len() {
            units.push(Timed {
                word: Word {
                    text,
                    start: begin,
                    end: token.end,
                },
                first,
            });
            start = None;
        }
    }
    let mut words: Vec<Timed> = Vec::new();
    for unit in units {
        let text = unit.word.text.trim();
        let mark = "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~".contains(text);
        match words.last_mut() {
            Some(last) if spaces && !unit.word.text.starts_with(' ') && !mark => {
                last.word.text.push_str(&unit.word.text);
                last.word.end = unit.word.end;
            }
            _ => words.push(unit),
        }
    }
    // A long word beside the end of a sentence took a pause: at most twice the median.
    let mut durations: Vec<f32> = words
        .iter()
        .map(|w| w.word.end - w.word.start)
        .filter(|d| *d > 0.0)
        .collect();
    durations.sort_unstable_by(f32::total_cmp);
    let n = durations.len();
    let median = match n {
        0 => 0.0,
        _ if n.is_multiple_of(2) => (durations[n / 2 - 1] + durations[n / 2]) / 2.0,
        _ => durations[n / 2],
    }
    .min(0.7);
    let longest = 2.0 * median;
    let ends_sentence = |w: &Word| matches!(w.text.as_str(), "." | "。" | "!" | "！" | "?" | "？");
    if n > 0 {
        for i in 1..words.len() {
            if words[i].word.end - words[i].word.start > longest {
                if ends_sentence(&words[i].word) {
                    words[i].word.end = words[i].word.start + longest;
                } else if ends_sentence(&words[i - 1].word) {
                    words[i].word.start = words[i].word.end - longest;
                }
            }
        }
    }
    // Opening punctuation joins the next word, closing punctuation the one before; the
    // word keeps its own times, as punctuation has no sound.
    let mut merged: Vec<Timed> = Vec::new();
    let mut opening: Option<Timed> = None;
    for timed in words {
        let text = timed.word.text.trim();
        if text.is_empty() {
            continue;
        }
        let opens = timed.word.text.starts_with(' ') && "\"'“¿([{-".contains(text);
        let closes = "\"'.。,，!！?？:：”)]}、".contains(timed.word.text.as_str());
        if opens {
            match &mut opening {
                Some(o) => o.word.text.push_str(&timed.word.text),
                None => opening = Some(timed),
            }
        } else if let (true, None, Some(last)) = (closes, &opening, merged.last_mut()) {
            last.word.text.push_str(&timed.word.text);
        } else {
            let mut timed = timed;
            if let Some(o) = opening.take() {
                timed.word.text = o.word.text + &timed.word.text;
                timed.first = o.first;
            }
            merged.push(timed);
        }
    }
    merged.extend(opening);
    // Per segment: the first words after a pause do not hold the pause; the model's own
    // marks win where the first or last word reaches far past them, and the words' times
    // win everywhere else.
    let mut merged = merged.into_iter().peekable();
    let mut to = 0;
    segments
        .iter_mut()
        .map(|(count, start, end)| {
            to += *count;
            let mut inside: Vec<Word> = Vec::new();
            while let Some(timed) = merged.next_if(|t| t.first < to) {
                inside.push(Word {
                    text: timed.word.text.trim().to_owned(),
                    ..timed.word
                });
            }
            let Some(z) = inside.len().checked_sub(1) else {
                return inside;
            };
            let pair = z >= 1;
            if inside[0].end - *spoken > 4.0 * median
                && (inside[0].end - inside[0].start > longest
                    || (pair && inside[1].end - inside[0].start > 2.0 * longest))
            {
                if pair && inside[1].end - inside[1].start > longest {
                    let boundary = (inside[1].end / 2.0).max(inside[1].end - longest);
                    inside[0].end = boundary;
                    inside[1].start = boundary;
                }
                inside[0].start = (inside[0].end - longest).max(0.0);
            }
            if *start < inside[0].end && *start - 0.5 > inside[0].start {
                inside[0].start = (inside[0].end - median).min(*start).max(0.0);
            } else {
                *start = inside[0].start;
            }
            if *end > inside[z].start && *end + 0.5 < inside[z].end {
                inside[z].end = (inside[z].start + median).max(*end);
            } else {
                *end = inside[z].end;
            }
            *spoken = *end;
            inside
        })
        .collect()
}

impl Whisper {
    /// Downloads a checkpoint from the Hub (once) and loads it in float16, on the CPU in
    /// float32.
    #[cfg(unix)]
    pub fn from_hub(repo: &str) -> Result<Self> {
        let dir = crate::hub::download(repo, &crate::hub::Options::default())?;
        Self::open(&dir, super::weight_dtype(DType::F16))
    }

    /// Loads the checkpoint in `dir` with weights in `dtype` (float16, bfloat16 or float32).
    pub fn open(dir: impl AsRef<Path>, dtype: DType) -> Result<Self> {
        let dir = dir.as_ref();
        if !matches!(dtype, DType::F32 | DType::F16 | DType::BF16) {
            return Err(invalid(format!("no model in {dtype:?}")));
        }
        let path = dir.join("config.json");
        let bytes =
            std::fs::read(&path).map_err(|e| invalid(format!("{}: {e}", path.display())))?;
        let config =
            json::parse(&bytes).map_err(|e| invalid(format!("{}: {e}", path.display())))?;
        let mels = int(&config, "n_mels", 1..=512)?;
        let positions = int(&config, "n_audio_ctx", 1..=6000)?;
        let width = int(&config, "n_audio_state", 2..=8192)?;
        let heads = int(&config, "n_audio_head", 1..=256)?;
        let layers = int(&config, "n_audio_layer", 1..=128)?;
        if config.get("n_vocab").and_then(Json::as_i64) == Some(51864) {
            return Err(invalid(
                "config.json: n_vocab 51864 is an English-only checkpoint; multilingual ones \
                 such as mlx-community/whisper-large-v3-turbo are read",
            ));
        }
        let vocabulary = int(&config, "n_vocab", 51865..=51866)?;
        let text_positions = int(&config, "n_text_ctx", 16..=4096)?;
        let text_width = int(&config, "n_text_state", 2..=8192)?;
        let text_heads = int(&config, "n_text_head", 1..=256)?;
        let text_layers = int(&config, "n_text_layer", 1..=128)?;
        if width % 2 != 0
            || width % heads != 0
            || text_width % text_heads != 0
            || text_width != width
        {
            return Err(invalid(
                "config.json: n_audio_state and n_text_state must be one even width that their \
                 head counts divide",
            ));
        }
        let path = dir.join("weights.safetensors");
        if !path.is_file() {
            return Err(invalid(format!(
                "{} has no weights.safetensors; safetensors conversions such as \
                 mlx-community/whisper-large-v3-turbo are read",
                dir.display()
            )));
        }
        let tensors = nuvec_io::load_safetensors(&path)
            .map_err(|e| invalid(format!("{}: {e}", path.display())))?
            .tensors;
        let mut w = Weights { tensors, dtype };
        let convs = [
            (
                w.take("encoder.conv1.weight", &[width, 3, mels])?,
                w.take("encoder.conv1.bias", &[width])?,
            ),
            (
                w.take("encoder.conv2.weight", &[width, 3, width])?,
                w.take("encoder.conv2.bias", &[width])?,
            ),
        ];
        let encoder = (0..layers)
            .map(|i| w.layer(&format!("encoder.blocks.{i}"), width, false))
            .collect::<Result<Vec<_>>>()?;
        let encoder_norm = w.norm("encoder.ln_post", width)?;
        let embedding = w.take("decoder.token_embedding.weight", &[vocabulary, width])?;
        let learned = w.take("decoder.positional_embedding", &[text_positions, width])?;
        let decoder = (0..text_layers)
            .map(|i| w.layer(&format!("decoder.blocks.{i}"), width, true))
            .collect::<Result<Vec<_>>>()?;
        let decoder_norm = w.norm("decoder.ln", width)?;
        let alignment = match w.tensors.remove("alignment_heads") {
            Some(heads) => {
                let pairs = heads.astype(DType::I32).to_vec::<i32>()?;
                if heads.ndim() != 2 || heads.shape()[1] != 2 || pairs.is_empty() {
                    return Err(invalid(
                        "tensor alignment_heads must be pairs of layer and head",
                    ));
                }
                pairs
                    .chunks(2)
                    .map(|p| match (0..text_layers).contains(&p[0]) && (0..text_heads).contains(&p[1]) {
                        true => Ok((p[0] as usize, p[1] as usize)),
                        false => Err(invalid(format!(
                            "tensor alignment_heads names layer {} head {}, outside the decoder",
                            p[0], p[1]
                        ))),
                    })
                    .collect::<Result<Vec<_>>>()?
            }
            // Every head of the decoder's second half.
            None => (text_layers as usize / 2..text_layers as usize)
                .flat_map(|l| (0..text_heads as usize).map(move |h| (l, h)))
                .collect(),
        };

        // Sines, then cosines, of each position at `width / 2` rates.
        let half = (width / 2) as usize;
        let step = 10000f32.ln() / (half.max(2) - 1) as f32;
        let mut table = Vec::with_capacity(positions as usize * 2 * half);
        for position in 0..positions as usize {
            let angle = |i: usize| position as f32 * (-step * i as f32).exp();
            table.extend((0..half).map(|i| angle(i).sin()));
            table.extend((0..half).map(|i| angle(i).cos()));
        }
        let languages = vocabulary as u32 - 51766;
        let transcribe = START + languages + 2;
        let mut tokens = Vec::with_capacity(END_OF_TEXT as usize);
        let mut rest = VOCABULARY;
        while let Some((&len, tail)) = rest.split_first() {
            let (token, tail) = tail.split_at(usize::from(len));
            tokens.push(token);
            rest = tail;
        }
        let special = Special {
            languages,
            transcribe,
            no_speech: transcribe + 3,
            no_marks: transcribe + 4,
            mark: transcribe + 5,
        };
        let embedding_rows = embedding.shape()[0] as usize;
        let model = Self {
            front: LogMel::whisper(mels),
            convs,
            positions: Array::from_slice(&table, [positions, width]).astype(dtype),
            encoder,
            encoder_norm,
            embedding,
            text_positions: learned,
            decoder,
            decoder_norm,
            bars: Self::bars(special, embedding_rows),
            special,
            vocabulary: tokens,
            heads,
            text_heads,
            frames: 2 * positions,
            dtype,
            language: None,
            alignment,
        };
        model.materialize()?;
        Ok(model)
    }

    /// Evaluates the prepared weights once, so that no call repeats their preparation.
    fn materialize(&self) -> Result<()> {
        let mut owned = vec![
            self.positions.clone(),
            self.embedding.clone(),
            self.text_positions.clone(),
        ];
        owned.extend(self.bars.clone());
        for (weight, bias) in &self.convs {
            owned.extend([weight.clone(), bias.clone()]);
        }
        let mut norm = |n: &Norm| owned.extend([n.weight.clone(), n.bias.clone()]);
        norm(&self.encoder_norm);
        norm(&self.decoder_norm);
        for layer in self.encoder.iter().chain(&self.decoder) {
            let attentions = [Some(&layer.attention), layer.cross.as_ref().map(|c| &c.0)];
            for a in attentions.into_iter().flatten() {
                for l in [&a.query, &a.key, &a.value, &a.out] {
                    owned.push(l.weight.clone());
                    owned.extend(l.bias.clone());
                }
            }
            for l in &layer.mlp {
                owned.push(l.weight.clone());
                owned.extend(l.bias.clone());
            }
            let norms = [
                Some(&layer.attention_norm),
                Some(&layer.mlp_norm),
                layer.cross.as_ref().map(|c| &c.1),
            ];
            for n in norms.into_iter().flatten() {
                owned.extend([n.weight.clone(), n.bias.clone()]);
            }
        }
        nuvec::eval(&owned)
    }

    /// The model reading `code` (`en`, `de`, ...) instead of detecting the language.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidArgument`] for a code the model does not know.
    pub fn language(mut self, code: &str) -> Result<Self> {
        let known = &LANGUAGES[..self.special.languages as usize];
        let at = known
            .iter()
            .position(|l| *l == code)
            .ok_or_else(|| invalid(format!("no language {code:?}; known: {}", known.join(" "))))?;
        self.language = Some(START + 1 + at as u32);
        Ok(self)
    }

    /// The front end of the checkpoint.
    pub fn front_end(&self) -> &LogMel {
        &self.front
    }

    /// The encoder's output for the features of one window of 30 s (`[frames, bands]` or
    /// `[clips, frames, bands]`): `[clips, frames / 2, width]`.
    #[track_caller]
    pub fn encode(&self, features: &Array) -> Array {
        let x = match features.ndim() {
            2 => features.expand_dims(0),
            _ => features.clone(),
        };
        if x.ndim() != 3 || x.shape()[1] != self.frames {
            return Array::failure(
                "whisper",
                nuvec::OpErrorKind::InvalidArgument(format!(
                    "the encoder reads {} feature frames, not shape {:?}",
                    self.frames,
                    features.shape()
                )),
            );
        }
        let mut x = x.astype(self.dtype);
        for (stride, (weight, bias)) in [1, 2].into_iter().zip(&self.convs) {
            x = nuvec_nn::gelu(&(ops::conv1d(&x, weight, stride, 1, 1, 1) + bias));
        }
        let mut x = x + &self.positions;
        for layer in &self.encoder {
            let y = layer.attention_norm.run(&x);
            let a = &layer.attention;
            let (k, v) = (
                split(&a.key.run(&y), self.heads),
                split(&a.value.run(&y), self.heads),
            );
            x = &x + attend(a, &a.query.run(&y), &k, &v, self.heads, false);
            x = &x + mlp(layer, &x);
        }
        self.encoder_norm.run(&x)
    }

    /// The decoder's logits for `tokens` after the sound `encoded` (`[1, positions, width]`
    /// from [`Whisper::encode`]): `[tokens, vocabulary]` in float32.
    pub fn logits(&self, encoded: &Array, tokens: &[u32]) -> Result<Array> {
        let vocabulary = self.embedding.shape()[0];
        if encoded.ndim() != 3 || encoded.shape()[0] != 1 {
            return Err(invalid(format!(
                "the sound of one window is expected, not shape {:?}",
                encoded.shape()
            )));
        }
        if let Some(t) = tokens.iter().find(|t| **t >= vocabulary as u32) {
            return Err(invalid(format!("no token {t}")));
        }
        if tokens.is_empty() {
            return Ok(ops::zeros([0, vocabulary], DType::F32));
        }
        let logits = self.step(&mut self.state(encoded)?, &ids(tokens))?;
        logits.eval()?;
        Ok(logits)
    }

    /// The decoder's state for encoded sound `[1, positions, width]`.
    fn state(&self, encoded: &Array) -> Result<State> {
        let cross: Vec<(Array, Array)> = self
            .decoder
            .iter()
            .filter_map(|layer| layer.cross.as_ref())
            .map(|(a, _)| {
                (
                    split(&a.key.run(encoded), self.text_heads),
                    split(&a.value.run(encoded), self.text_heads),
                )
            })
            .collect();
        let all: Vec<Array> = cross
            .iter()
            .flat_map(|(k, v)| [k.clone(), v.clone()])
            .collect();
        nuvec::eval(&all)?;
        Ok(State {
            own: vec![None; cross.len()],
            cross,
            tokens: 0,
        })
    }

    /// The same sound for another text.
    fn fresh(&self, state: &State) -> State {
        State {
            cross: state.cross.clone(),
            own: vec![None; state.cross.len()],
            tokens: 0,
        }
    }

    /// Feeds `tokens` (`[tokens]`, int32) and returns the decoder's last layer for them,
    /// `[1, tokens, width]`.
    /// `watch` collects, per alignment head, how the tokens score each position of the
    /// sound: `[tokens, positions]`.
    fn forward(
        &self,
        state: &mut State,
        tokens: &Array,
        mut watch: Option<&mut Vec<Array>>,
    ) -> Result<Array> {
        let n = tokens.shape()[0];
        if state.tokens + n > self.text_positions.shape()[0] {
            return Err(invalid("more tokens than the decoder has positions"));
        }
        let mut x = (ops::take(&self.embedding, tokens, 0)
            + self.text_positions.i(state.tokens..state.tokens + n))
        .expand_dims(0);
        for (i, layer) in self.decoder.iter().enumerate() {
            let y = layer.attention_norm.run(&x);
            let a = &layer.attention;
            let mut k = split(&a.key.run(&y), self.text_heads);
            let mut v = split(&a.value.run(&y), self.text_heads);
            if let Some((before_k, before_v)) = &state.own[i] {
                k = ops::concatenate(&[before_k.clone(), k], 2);
                v = ops::concatenate(&[before_v.clone(), v], 2);
            }
            x = &x + attend(a, &a.query.run(&y), &k, &v, self.text_heads, true);
            state.own[i] = Some((k, v));
            if let Some((cross, norm)) = &layer.cross {
                let (k, v) = &state.cross[i];
                let q = cross.query.run(&norm.run(&x));
                if let Some(watch) = watch.as_deref_mut() {
                    let heads = split(&q, self.text_heads);
                    let scale = ((q.shape()[2] / self.text_heads) as f32).powf(-0.5);
                    for (_, head) in self.alignment.iter().filter(|(l, _)| *l == i) {
                        let (q, k) = (heads.i((0, *head as i32)), k.i((0, *head as i32)));
                        watch.push(q.matmul(&k.t()).astype(DType::F32) * scale);
                    }
                }
                x = &x + attend(cross, &q, k, v, self.text_heads, false);
            }
            x = &x + mlp(layer, &x);
        }
        state.tokens += n;
        Ok(x)
    }

    /// Feeds `tokens` and returns their logits, `[tokens, vocabulary]` in float32.
    fn step(&self, state: &mut State, tokens: &Array) -> Result<Array> {
        let x = self.forward(state, tokens, None)?.squeeze(0);
        let logits = self.decoder_norm.run(&x).matmul(&self.embedding.t());
        Ok(logits.astype(DType::F32))
    }

    /// When each of `text`'s tokens starts and ends in a window of `size` feature frames,
    /// in seconds: the path of least cost through the alignment heads' attention, as
    /// OpenAI's `find_alignment`.
    fn times(
        &self,
        sound: &State,
        language: u32,
        text: &[u32],
        size: i32,
    ) -> Result<Vec<(f32, f32)>> {
        let s = self.special;
        let mut fed = vec![START, language, s.transcribe, s.no_marks];
        fed.extend(text);
        fed.push(END_OF_TEXT);
        let mut watched = Vec::new();
        // Only the watched scores are needed, not the last layer.
        let _ = self.forward(&mut self.fresh(sound), &ids(&fed), Some(&mut watched))?;
        let positions = (size / MARK_FRAMES).max(1);
        // `[heads, rows, positions]`: each row a distribution over the sound, then each
        // position scaled over the rows.
        let scores = ops::stack(&watched, 0).i((.., .., ..positions));
        let weights = ops::softmax_precise(&scores, -1);
        let mean = weights.mean_keepdims(-2);
        let whole = nuvec::VarOptions {
            ddof: 0,
            keepdims: true,
        };
        let deviation = weights.std_with(-2, whole).maximum(1e-12);
        let weights = ((&weights - mean) / deviation).to_vec::<f32>()?;
        let (heads, rows, positions) = (watched.len(), fed.len(), positions as usize);
        // The median of 7 positions (reflected at the ends), then the mean of the heads,
        // for the rows that predict the text and its end.
        let n = text.len() + 1;
        let mut cost = vec![0f32; n * positions];
        for head in 0..heads {
            for row in 0..n {
                let line = &weights[(head * rows + row + 3) * positions..][..positions];
                let smooth = match positions > 3 {
                    true => median_of_7(line),
                    false => line.to_vec(),
                };
                for (cost, value) in cost[row * positions..].iter_mut().zip(smooth) {
                    *cost -= value / heads as f32;
                }
            }
        }
        let starts = warp(&cost, n, positions);
        Ok((0..text.len())
            .map(|i| {
                (
                    starts[i] as f32 * MARK_SECONDS,
                    starts[i + 1] as f32 * MARK_SECONDS,
                )
            })
            .collect())
    }

    /// The language token the sound most likely starts with.
    fn detect(&self, state: &State) -> Result<u32> {
        let logits = self.step(&mut self.fresh(state), &ids(&[START]))?;
        let first = START as i32 + 1;
        let languages = logits.i((0, first..first + self.special.languages as i32));
        Ok(START + 1 + ops::argmax(&languages, 0).item::<u32>()?)
    }

    /// The scores that no step may choose, as −∞ to add to the logits: those of the first
    /// token of a window, and those of the others.
    fn bars(special: Special, vocabulary: usize) -> [Array; 2] {
        let s = special;
        let mut later = vec![0f32; vocabulary];
        // The start, task, prompt and silence tokens and the mark-free mode are no speech.
        let tasks = [START, s.transcribe - 1, s.transcribe, s.transcribe + 1];
        let others = [s.transcribe + 2, s.no_speech, s.no_marks];
        for t in NON_SPEECH.iter().chain(&tasks).chain(&others) {
            later[*t as usize] = f32::NEG_INFINITY;
        }
        // A window starts with a time mark in its first second.
        let mark = s.mark as usize;
        let mut first = later.clone();
        first[..mark].fill(f32::NEG_INFINITY);
        first[(mark + FIRST_MARK_LIMIT as usize + 1).min(vocabulary)..].fill(f32::NEG_INFINITY);
        [first, later].map(|b| Array::from_slice(&b, [vocabulary as i32]))
    }

    /// The likeliest token under OpenAI's rules, given the logits `[vocabulary]` and what was
    /// chosen before (`None` at the start of a window). Runs on the device.
    fn choose(&self, logits: &Array, past: Option<&Choice>) -> Choice {
        let (mark, end) = (self.special.mark as i32, END_OF_TEXT as i32);
        let off = f32::NEG_INFINITY;
        let mut scores = logits + &self.bars[usize::from(past.is_some())];
        if let Some(past) = past {
            let ids = ops::arange(0, logits.shape()[0], 1);
            let marks = ops::greater_equal(&ids, mark);
            // Two marks in a row: text follows. A mark after text: another mark or the end.
            let text_next = ops::logical_and(&past.is_mark, &past.after_mark);
            let mark_next = ops::greater(&past.is_mark, &past.after_mark);
            // Marks do not go back, and a segment is not empty.
            let from = &past.latest + ops::logical_not(&mark_next).astype(DType::I32);
            let early = ops::logical_and(&marks, ops::less(&ids, &from));
            let barred = ops::logical_or(
                ops::logical_or(&early, ops::logical_and(&marks, &text_next)),
                ops::logical_and(&mark_next, ops::less(&ids, end)),
            );
            scores = ops::where_(&barred, off, &scores);
        }
        // A mark when all marks together are likelier than any text token.
        let total = scores.logsumexp(0);
        let marks = scores.i(mark..).logsumexp(0);
        let timed = ops::greater(&marks, scores.i(..mark).max(0));
        let ids = ops::arange(0, logits.shape()[0], 1);
        let untimed = ops::logical_and(&timed, ops::less(&ids, mark));
        let scores = ops::where_(&untimed, off, &scores);
        let token = ops::argmax_keepdims(&scores, 0).astype(DType::I32);
        // One score that is no number makes the total none, and with it the gain.
        let whole = ops::where_(
            ops::logical_and(&timed, ops::equal(&total, &total)),
            &marks,
            &total,
        );
        let gain = ops::take(&scores, &token, 0) - whole;
        let is_mark = ops::greater_equal(&token, mark);
        Choice {
            gain,
            latest: match past {
                Some(past) => ops::where_(&is_mark, &token, &past.latest),
                None => ops::where_(&is_mark, &token, -1),
            },
            after_mark: match past {
                Some(past) => past.is_mark.clone(),
                None => ops::ones([1], DType::Bool),
            },
            is_mark,
            token,
        }
    }

    /// Greedy decoding of one window. The device works on the next token while the host
    /// reads the last.
    fn decode(&self, state: &mut State, language: u32) -> Result<Decoded> {
        let limit = self.text_positions.shape()[0] as usize / 2;
        let mut tokens: Vec<u32> = Vec::new();
        let logits = self.step(state, &ids(&[START, language, self.special.transcribe]))?;
        // The probability of the silence token right after the start token.
        let start = logits.i(0);
        let silence = (start.i(self.special.no_speech as i32) - start.logsumexp(0)).exp();
        let mut next = self.choose(&logits.i(-1), None);
        let begin = |state: &State, choice: &Choice| {
            let mut all = vec![&choice.token, &choice.gain, &choice.latest, &choice.is_mark];
            all.extend(state.own.iter().flatten().flat_map(|(k, v)| [k, v]));
            nuvec::async_eval(&all)
        };
        nuvec::async_eval(&silence)?;
        begin(state, &next)?;
        let mut sum = 0f32;
        let mut cut = true;
        for at in 1..=limit {
            let chosen = next;
            next = if at < limit {
                let logits = self.step(state, &chosen.token)?;
                let next = self.choose(&logits.squeeze(0), Some(&chosen));
                begin(state, &next)?;
                next
            } else {
                chosen.clone()
            };
            let gain = chosen.gain.to_vec::<f32>()?[0];
            if gain.is_nan() {
                return Err(invalid(
                    "the model's scores are not numbers: the checkpoint is damaged or overflows \
                     in this dtype (try float32)",
                ));
            }
            sum += gain;
            let token = chosen.token.to_vec::<i32>()?[0] as u32;
            if token == END_OF_TEXT {
                cut = false;
                break;
            }
            tokens.push(token);
        }
        Ok(Decoded {
            mean_log_probability: sum / (tokens.len() + 1) as f32,
            tokens,
            silence: silence.item::<f32>()?,
            cut,
        })
    }

    /// The bytes of a text token.
    fn piece(&self, token: u32) -> &'static [u8] {
        self.vocabulary.get(token as usize).copied().unwrap_or(&[])
    }

    fn text(&self, tokens: &[u32]) -> String {
        let bytes: Vec<u8> = tokens
            .iter()
            .filter_map(|t| self.vocabulary.get(*t as usize))
            .flat_map(|b| b.iter().copied())
            .collect();
        String::from_utf8_lossy(&bytes).into_owned()
    }

    /// The transcript of one clip of 16 kHz samples (`[samples]`, float32 in −1..1), of any
    /// length.
    pub fn transcribe(&self, samples: &Array) -> Result<Transcript> {
        if samples.ndim() != 1 {
            return Err(invalid(format!(
                "one clip of 16 kHz mono float32 samples is expected, not shape {:?}",
                samples.shape()
            )));
        }
        let hop = SAMPLE_RATE / 100;
        let content = samples.shape()[0] / hop;
        if content == 0 {
            return Ok(Transcript::default());
        }
        // The features of the whole clip, scaled as one, with silence for the last window.
        let padded = ops::pad(
            samples,
            &[(0, self.frames * hop)],
            ops::PadMode::Constant,
            0.0,
        );
        let features = self.front.features(&padded);
        features.eval()?;
        let mark = self.special.mark;
        let mut language = self.language;
        let mut transcript = Transcript::default();
        let mut spoken = 0.0;
        let mut seek = 0;
        while seek < content {
            let previous = seek;
            let size = self.frames.min(content - seek);
            let offset = (seek * hop) as f32 / SAMPLE_RATE as f32;
            let window = ops::pad(
                &features.i(seek..seek + size),
                &[(0, self.frames - size), (0, 0)],
                ops::PadMode::Constant,
                0.0,
            );
            let mut state = self.state(&self.encode(&window))?;
            let language = match language {
                Some(l) => l,
                None => *language.insert(self.detect(&state)?),
            };
            let decoded = self.decode(&mut state, language)?;
            if decoded.silence > SILENCE && decoded.mean_log_probability <= CONFIDENT {
                seek += size;
                continue;
            }
            let tokens = &decoded.tokens;
            let first = transcript.tokens.len();
            let mut pieces: Vec<(usize, f32, f32)> = Vec::new();
            let is_mark = |i: usize| tokens[i] >= mark;
            let seconds = |t: u32| (t - mark) as f32 * MARK_SECONDS;
            let mut segment = |piece: &[u32], start: f32, end: f32| {
                let text: Vec<u32> = piece.iter().copied().filter(|t| *t < END_OF_TEXT).collect();
                if text.is_empty() {
                    return;
                }
                let bytes: Vec<&[u8]> = text.iter().map(|t| self.piece(*t)).collect();
                for (t, text) in text.iter().zip(whole(&bytes)) {
                    transcript.tokens.push(Token {
                        id: *t,
                        text,
                        start,
                        end,
                    });
                }
                pieces.push((text.len(), start, end));
                transcript.segments.push(Segment {
                    text: self.text(&text),
                    start,
                    end,
                });
            };
            // Segments end where two marks meet: the end of one, the start of the next.
            let mut cuts: Vec<usize> = (1..tokens.len())
                .filter(|i| is_mark(*i - 1) && is_mark(*i))
                .collect();
            let n = tokens.len();
            // A window cut at the token limit did not end where its last mark is.
            let ends_on_one_mark =
                !decoded.cut && n >= 1 && is_mark(n - 1) && !(n >= 2 && is_mark(n - 2));
            if cuts.is_empty() {
                let last = tokens.iter().rev().find(|t| **t > mark);
                let duration = last.map_or(size as f32 * 0.01, |t| seconds(*t));
                segment(tokens, offset, offset + duration);
                seek += size;
            } else {
                if ends_on_one_mark {
                    cuts.push(n);
                }
                let mut from = 0;
                for cut in &cuts {
                    let piece = &tokens[from..*cut];
                    segment(
                        piece,
                        offset + seconds(piece[0]),
                        offset + seconds(piece[piece.len() - 1]),
                    );
                    from = *cut;
                }
                seek += match ends_on_one_mark {
                    true => size,
                    // Read on from the last mark; a mark at 0 would not move.
                    false => (((tokens[from - 1] - mark) as i32) * MARK_FRAMES).max(1),
                };
            }
            let text: Vec<u32> = transcript.tokens[first..].iter().map(|t| t.id).collect();
            if !text.is_empty() {
                let times = self.times(&state, language, &text, size)?;
                for (token, (start, end)) in transcript.tokens[first..].iter_mut().zip(times) {
                    (token.start, token.end) = (offset + start, offset + end);
                }
                let bytes: Vec<&[u8]> = text.iter().map(|t| self.piece(*t)).collect();
                let code = LANGUAGES[(language - START - 1) as usize];
                let spaces = !matches!(code, "zh" | "ja" | "th" | "lo" | "my" | "yue");
                let found = words(
                    &transcript.tokens[first..],
                    &bytes,
                    spaces,
                    &mut pieces,
                    &mut spoken,
                );
                let last = found.iter().rev().find_map(|w| w.last()).map(|w| w.end);
                if let Some(end) = last {
                    spoken = end;
                    if !ends_on_one_mark && end > offset {
                        // Read on from the last word; a window cut at the token limit at
                        // least a second on.
                        let frames = ((end - offset) * 100.0).round() as i32;
                        let least = if decoded.cut { 100.min(size) } else { 1 };
                        seek = previous + frames.clamp(least, size);
                    }
                }
                // Segments take their words' times; one without duration or text goes.
                let tokens = transcript.tokens.split_off(first);
                let at = transcript.segments.len() - pieces.len();
                let segments = transcript.segments.split_off(at);
                let mut from = 0;
                for ((segment, (count, start, end)), words) in
                    segments.into_iter().zip(pieces).zip(found)
                {
                    let tokens = &tokens[from..from + count];
                    from += count;
                    if start == end || segment.text.trim().is_empty() {
                        continue;
                    }
                    transcript.segments.push(Segment {
                        start,
                        end,
                        ..segment
                    });
                    transcript.tokens.extend_from_slice(tokens);
                    transcript.words.extend(words);
                }
            }
        }
        transcript.text = transcript
            .segments
            .iter()
            .map(|s| s.text.as_str())
            .collect::<String>()
            .trim()
            .to_owned();
        for s in &mut transcript.segments {
            s.text = s.text.trim().to_owned();
        }
        transcript.language = language.map(|l| LANGUAGES[(l - START - 1) as usize].to_owned());
        Ok(transcript)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn flat(
        tokens: &[Token],
        pieces: &[&[u8]],
        spaces: bool,
        segments: &[(usize, f32, f32)],
        spoken: &mut f32,
    ) -> Vec<Word> {
        words(tokens, pieces, spaces, &mut segments.to_vec(), spoken).concat()
    }

    #[test]
    fn medians_are_those_of_the_sorted_neighbours() {
        for n in [4, 7, 8, 9, 100] {
            let line: Vec<f32> = (0..n).map(|i| ((i * 37 + 11) % 23) as f32 - 9.0).collect();
            let want: Vec<f32> = (0..n as isize)
                .map(|at| {
                    let mut near: Vec<f32> = (at - 3..=at + 3)
                        .map(|p| line[(n as isize - 1 - (n as isize - 1 - p.abs()).abs()) as usize])
                        .collect();
                    near.sort_by(f32::total_cmp);
                    near[3]
                })
                .collect();
            assert_eq!(median_of_7(&line), want, "{n} values");
        }
        // Every order of high and low values: a network that sorts those sorts all.
        for bits in 0..128u32 {
            let line: Vec<f32> = (0..7).map(|i| (bits >> i & 1) as f32).collect();
            let want = f32::from(bits.count_ones() > 3);
            assert_eq!(median_of_7(&line)[3], want, "{bits:07b}");
        }
    }

    #[test]
    fn warping_finds_where_each_row_starts() {
        // Three tokens over six positions: cheap where the token is spoken.
        #[rustfmt::skip]
        let cost = [
            -1.0, -1.0,  5.0,  5.0,  5.0,  5.0,
             5.0,  5.0, -1.0,  5.0,  5.0,  5.0,
             5.0,  5.0,  5.0, -1.0, -1.0, -1.0,
        ];
        assert_eq!(warp(&cost, 3, 6), [0, 2, 3]);
        assert_eq!(warp(&cost[..6], 1, 6), [0]);
        // More rows than columns: rows share a column.
        assert_eq!(warp(&[0.0, 0.0, 0.0], 3, 1), [0, 0, 0]);
    }

    fn token(text: &str, start: f32) -> Token {
        Token {
            id: 0,
            text: text.to_owned(),
            start,
            end: start + 0.2,
        }
    }

    #[test]
    fn words_start_at_spaces_and_keep_their_punctuation() {
        let pieces = [
            " He", "llo", ",", " \"", "wor", "ld", "\"", ".", " \u{e4}", " ok",
        ];
        let tokens: Vec<Token> = pieces
            .iter()
            .enumerate()
            .map(|(i, p)| token(p, i as f32))
            .collect();
        let mut bytes: Vec<&[u8]> = pieces.iter().map(|p| p.as_bytes()).collect();
        // A character split over two tokens is one piece of text.
        let split = " \u{e4}".as_bytes();
        bytes[8] = &split[..2];
        bytes.insert(9, &split[2..]);
        let mut tokens = tokens;
        tokens.insert(9, token("", 8.1));
        let whole_segment = [(tokens.len(), 0.0, 9.3)];
        let got = flat(&tokens, &bytes, true, &whole_segment, &mut 1.2);
        let texts: Vec<&str> = got.iter().map(|w| w.text.as_str()).collect();
        assert_eq!(texts, ["Hello,", "\"world\".", "\u{e4}", "ok"]);
        assert_eq!((got[0].start, got[0].end), (0.0, 1.2));
        assert_eq!((got[1].start, got[1].end), (3.0, 5.2));
        assert_eq!((got[2].start, got[2].end), (8.0, 8.3));
        // Without spaces every character is a word.
        let got = flat(
            &tokens[..2],
            &["你".as_bytes(), "好".as_bytes()],
            false,
            &[(2, 0.0, 1.2)],
            &mut 0.0,
        );
        assert_eq!(got.len(), 2);
        // Bytes that never become a character do not swallow the words after them.
        let broken = [
            &"你".as_bytes()[..2],
            " hello".as_bytes(),
            " world".as_bytes(),
        ];
        let got = flat(&tokens[..3], &broken, true, &[(3, 0.0, 2.2)], &mut 0.0);
        let texts: Vec<&str> = got.iter().map(|w| w.text.as_str()).collect();
        assert_eq!(texts, ["\u{fffd}", "hello", "world"]);
        assert_eq!(whole(&broken), ["\u{fffd}", " hello", " world"]);
    }

    #[test]
    fn words_beside_a_pause_follow_the_segment() {
        // Five words of 0.2 s; the first starts 8 s early, the last ends 3 s late.
        let pieces = [" one", " two", " three", " four", " five"];
        let mut tokens: Vec<Token> = pieces
            .iter()
            .enumerate()
            .map(|(i, p)| Token {
                id: 0,
                text: (*p).to_owned(),
                start: 8.0 + 0.2 * i as f32,
                end: 8.2 + 0.2 * i as f32,
            })
            .collect();
        tokens[0].start = 0.0;
        tokens[4].end = 12.0;
        let bytes: Vec<&[u8]> = pieces.iter().map(|p| p.as_bytes()).collect();
        let mut spoken = 0.0;
        let got = flat(&tokens, &bytes, true, &[(5, 8.0, 9.0)], &mut spoken);
        assert_eq!(got.len(), 5);
        assert!(
            (got[0].start - 7.8).abs() < 1e-4 && got[0].end == 8.2,
            "{:?}",
            got[0]
        );
        assert!((got[4].end - 9.0).abs() < 1e-4, "{:?}", got[4]);
        assert_eq!(spoken, 9.0);
        // A segment takes its words' times where they stay near the model's marks.
        tokens[0].start = 8.0;
        tokens[4].end = 9.0;
        let mut segments = [(2, 7.9, 8.6), (3, 8.6, 9.2)];
        let found = words(&tokens, &bytes, true, &mut segments, &mut 0.0);
        assert_eq!((found[0].len(), found[1].len()), (2, 3));
        assert_eq!(segments, [(2, 8.0, 8.4), (3, 8.4, 9.0)]);
    }

    #[test]
    fn a_run_of_punctuation_is_a_word_of_its_own() {
        let pieces = [" Stop", "!\"", " now"];
        let tokens: Vec<Token> = pieces
            .iter()
            .enumerate()
            .map(|(i, p)| token(p, i as f32))
            .collect();
        let bytes: Vec<&[u8]> = pieces.iter().map(|p| p.as_bytes()).collect();
        let got = flat(&tokens, &bytes, true, &[(3, 0.0, 3.0)], &mut 0.0);
        let texts: Vec<&str> = got.iter().map(|w| w.text.as_str()).collect();
        assert_eq!(texts, ["Stop", "!\"", "now"]);
    }
}
