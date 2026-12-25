//! NVIDIA's Parakeet-TDT: a FastConformer encoder with a token-and-duration transducer.
//!
//! - **Checkpoints:** MLX conversions such as `mlx-community/parakeet-tdt-0.6b-v3`
//!   (`config.json` and `model.safetensors`).
//! - **Encoder:** one lazy graph on the default device, in the dtype chosen at load.
//! - **Decoding:** greedy, in float32 on the same device, without waiting for the host between
//!   tokens. The windows of a long recording are decoded side by side.
//!
//! ```no_run
//! use nuvec_lm::speech::parakeet::Parakeet;
//!
//! # fn main() -> nuvec::Result<()> {
//! let model = Parakeet::from_hub("mlx-community/parakeet-tdt-0.6b-v3")?;
//! let samples = nuvec::ops::zeros([16_000 * 5], nuvec::DType::F32); // 16 kHz, −1..1
//! let transcript = model.transcribe(&samples)?;
//! println!("{}", transcript.text);
//! # Ok(())
//! # }
//! ```

use std::collections::VecDeque;
use std::path::Path;
use std::sync::Mutex;

use nuvec::fast::{self, AttentionMask, AttentionOptions};
use nuvec::ops;
use nuvec::{Array, DType, Error, Result};
use nuvec_io::json::{self, Json};

use super::{LogMel, SAMPLE_RATE, Segment, Token, Transcript, Word};

fn invalid(m: impl std::fmt::Display) -> Error {
    Error::InvalidArgument(format!("parakeet: {m}"))
}

/// Added to the mel power before the logarithm, as parakeet-mlx does: with NeMo's 2⁻²⁴ a
/// band that is silent in part of a long recording falls far below the level of speech.
const LOG_GUARD: f32 = 1e-5;

/// Seconds of sound the encoder reads at once.
pub const WINDOW_SECONDS: i32 = 120;

/// Seconds two neighbouring windows share.
pub const OVERLAP_SECONDS: i32 = 15;

/// How far apart two windows may time a word they both heard: three encoder frames.
const AGREE_SECONDS: f32 = 0.24;

/// A stretch without a word is read again from this length on, when it has at least
/// [`LOUD`] times the power of the sound with words, with [`AROUND_SECONDS`] of sound on
/// either side.
const UNHEARD_SECONDS: f32 = 2.0;
const AROUND_SECONDS: f32 = 2.0;
const LOUD: f32 = 0.25;

/// Decoding steps the device gets at once. The host reads their tokens while the next run.
const MAX_STEPS: i32 = 16;

/// Fewer steps at once cost more in waiting than the ones that may not be needed.
const MIN_STEPS: i32 = 4;

/// Windows decoded side by side: an hour and more of sound, whose encoder output takes 200 MB.
const MAX_WINDOWS: usize = 32;

/// Samples per value of the sound's power: a tenth of a second.
const POWER_SAMPLES: i32 = SAMPLE_RATE / 10;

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

struct Block {
    norm_ff1: Norm,
    ff1: [Linear; 2],
    norm_att: Norm,
    q: Linear,
    k: Linear,
    v: Linear,
    out: Linear,
    pos: Linear,
    /// `[heads, 1, head size]`.
    bias_u: Array,
    bias_v: Array,
    norm_conv: Norm,
    pointwise1: Linear,
    /// `[channels, kernel, 1]`, the batch norm folded in.
    depthwise: Array,
    depthwise_bias: Array,
    pointwise2: Linear,
    norm_ff2: Norm,
    ff2: [Linear; 2],
    norm_out: Norm,
}

/// A convolution of the subsampling stack: `[out, 3 or 1, 3 or 1, in / groups]`.
struct Conv {
    weight: Array,
    bias: Array,
    stride: i32,
    groups: i32,
}

/// The weights of the decoder in float32.
struct Decoder {
    /// `[vocabulary + 1, 4 · hidden]`: what each token adds to the gates of the first layer,
    /// its embedding times that layer's input weights.
    inputs: Array,
    /// Per layer the transposed weights and the bias. The first layer has those of the state,
    /// `[hidden, 4 · hidden]`, the others input over state, `[2 · hidden, 4 · hidden]`.
    lstm: Vec<(Array, Array)>,
    joint_enc: Linear,
    joint_pred: Linear,
    joint_out: Linear,
    hidden: usize,
}

/// A loaded Parakeet-TDT model.
pub struct Parakeet {
    front: LogMel,
    convs: Vec<Conv>,
    pre_out: Linear,
    blocks: Vec<Block>,
    decoder: Decoder,
    vocabulary: Vec<String>,
    durations: Vec<usize>,
    max_symbols: usize,
    heads: i32,
    width: i32,
    mels: i32,
    dtype: DType,
    /// Seconds per encoder frame.
    frame: f32,
    /// The last table of [`Parakeet::positions`]: windows of one length share it.
    positions: Mutex<Option<(i32, Array)>>,
    /// Whether the vocabulary marks the first token of a word.
    marked: bool,
}

/// The tensors of a checkpoint, each taken once with its shape checked.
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
        if a.shape() != shape || a.dtype() != DType::F32 {
            return Err(invalid(format!(
                "tensor {name} is {:?} of shape {:?}, not float32 of shape {shape:?}",
                a.dtype(),
                a.shape()
            )));
        }
        Ok(a)
    }

    fn linear(&mut self, name: &str, outputs: i32, inputs: i32, bias: bool) -> Result<Linear> {
        let weight = self.take(&format!("{name}.weight"), &[outputs, inputs])?;
        let bias = match bias {
            true => Some(
                self.take(&format!("{name}.bias"), &[outputs])?
                    .astype(self.dtype),
            ),
            false => None,
        };
        Ok(Linear {
            weight: weight.t().astype(self.dtype),
            bias,
        })
    }

    fn norm(&mut self, name: &str, width: i32) -> Result<Norm> {
        Ok(Norm {
            weight: self
                .take(&format!("{name}.weight"), &[width])?
                .astype(self.dtype),
            bias: self
                .take(&format!("{name}.bias"), &[width])?
                .astype(self.dtype),
        })
    }
}

fn int(config: &Json, path: &[&str], range: std::ops::RangeInclusive<i64>) -> Result<i32> {
    let mut at = config;
    for key in path {
        at = at
            .get(key)
            .ok_or_else(|| invalid(format!("config.json has no {}", path.join("."))))?;
    }
    match at.as_i64() {
        Some(v) if range.contains(&v) => Ok(v as i32),
        _ => Err(invalid(format!(
            "config.json: {} must be an integer in {range:?}",
            path.join(".")
        ))),
    }
}

fn text<'a>(config: &'a Json, path: &[&str]) -> Option<&'a str> {
    let mut at = config;
    for key in path {
        at = at.get(key)?;
    }
    at.as_str()
}

impl Parakeet {
    /// Downloads a checkpoint from the Hub (once) and loads it in bfloat16, on the CPU in
    /// float32.
    #[cfg(unix)]
    pub fn from_hub(repo: &str) -> Result<Self> {
        let dir = crate::hub::download(repo, &crate::hub::Options::default())?;
        Self::open(&dir, super::weight_dtype(DType::BF16))
    }

    /// Loads the checkpoint in `dir` with encoder weights in `dtype` (float32, float16 or
    /// bfloat16).
    pub fn open(dir: impl AsRef<Path>, dtype: DType) -> Result<Self> {
        let dir = dir.as_ref();
        if !matches!(dtype, DType::F32 | DType::F16 | DType::BF16) {
            return Err(invalid(format!("no encoder in {dtype:?}")));
        }
        let path = dir.join("config.json");
        let bytes =
            std::fs::read(&path).map_err(|e| invalid(format!("{}: {e}", path.display())))?;
        let config =
            json::parse(&bytes).map_err(|e| invalid(format!("{}: {e}", path.display())))?;
        let supported = text(&config, &["decoding", "model_type"]) == Some("tdt")
            && text(&config, &["encoder", "subsampling"]) == Some("dw_striding")
            && text(&config, &["encoder", "self_attention_model"]) == Some("rel_pos")
            && text(&config, &["joint", "jointnet", "activation"]) == Some("relu")
            && text(&config, &["preprocessor", "normalize"]) == Some("per_feature")
            && text(&config, &["preprocessor", "window"]) == Some("hann");
        if !supported {
            return Err(invalid(
                "config.json: only TDT models with depthwise striding, relative positions, a \
                 ReLU joint network and per-feature normalized Hann features are supported",
            ));
        }
        let encoder = |key: &str, range| int(&config, &["encoder", key], range);
        let mels = encoder("feat_in", 1..=1024)?;
        let layers = encoder("n_layers", 1..=256)?;
        let width = encoder("d_model", 2..=8192)?;
        let heads = encoder("n_heads", 1..=256)?;
        let expansion = encoder("ff_expansion_factor", 1..=16)?;
        let factor = encoder("subsampling_factor", 2..=64)?;
        let channels = encoder("subsampling_conv_channels", 1..=4096)?;
        let kernel = encoder("conv_kernel_size", 1..=255)?;
        if width % heads != 0
            || width % 2 != 0
            || kernel % 2 == 0
            || !(factor as u32).is_power_of_two()
        {
            return Err(invalid(
                "config.json: the encoder's width, heads, kernel and subsampling do not fit",
            ));
        }
        if config
            .get("encoder")
            .and_then(|e| e.get("use_bias"))
            .and_then(Json::as_bool)
            != Some(false)
        {
            return Err(invalid("config.json: encoder.use_bias must be false"));
        }
        let hidden = int(&config, &["decoder", "prednet", "pred_hidden"], 1..=8192)?;
        let rnn_layers = int(&config, &["decoder", "prednet", "pred_rnn_layers"], 1..=8)?;
        let joint = int(&config, &["joint", "jointnet", "joint_hidden"], 1..=8192)?;
        let classes = int(&config, &["joint", "num_classes"], 1..=1 << 20)?;
        let vocabulary: Vec<String> = config
            .get("joint")
            .and_then(|j| j.get("vocabulary"))
            .and_then(Json::as_array)
            .ok_or_else(|| invalid("config.json has no joint.vocabulary"))?
            .iter()
            .map(|v| v.as_str().map(str::to_owned))
            .collect::<Option<_>>()
            .ok_or_else(|| invalid("config.json: joint.vocabulary must hold strings"))?;
        let durations: Vec<usize> = config
            .get("decoding")
            .and_then(|d| d.get("durations"))
            .and_then(Json::as_array)
            .ok_or_else(|| invalid("config.json has no decoding.durations"))?
            .iter()
            .map(|v| {
                v.as_i64()
                    .filter(|d| (0..=64).contains(d))
                    .map(|d| d as usize)
            })
            .collect::<Option<_>>()
            .ok_or_else(|| invalid("config.json: decoding.durations must be 0 to 64"))?;
        if vocabulary.len() != classes as usize || durations.is_empty() || durations.len() > 64 {
            return Err(invalid(
                "config.json: joint.num_classes, joint.vocabulary and decoding.durations disagree",
            ));
        }
        let max_symbols = config
            .get("decoding")
            .and_then(|d| d.get("greedy"))
            .and_then(|g| g.get("max_symbols"))
            .and_then(Json::as_i64)
            .map_or(10, |m| m.clamp(1, 64) as usize);
        let rate = int(&config, &["preprocessor", "sample_rate"], 1..=1 << 20)?;
        if rate != SAMPLE_RATE {
            return Err(invalid(format!("config.json: a sample rate of {rate} Hz")));
        }
        let seconds = |key: &str| {
            config
                .get("preprocessor")
                .and_then(|p| p.get(key))
                .and_then(Json::as_f64)
                .map(|s| (s * f64::from(rate)) as i32)
                .filter(|s| (1..=1 << 16).contains(s))
                .ok_or_else(|| invalid(format!("config.json: preprocessor.{key}")))
        };
        let (window, hop) = (seconds("window_size")?, seconds("window_stride")?);
        let n_fft = int(&config, &["preprocessor", "n_fft"], 1..=1 << 16)?;
        // At most 50 encoder frames per second: the hop sets the cost of every window.
        if hop * factor < 320 {
            return Err(invalid("config.json: preprocessor.window_stride"));
        }
        if int(&config, &["preprocessor", "features"], 1..=1024)? != mels || window > n_fft {
            return Err(invalid(
                "config.json: the preprocessor does not fit the encoder",
            ));
        }

        let file = dir.join("model.safetensors");
        let tensors = nuvec_io::load_safetensors(&file)?.tensors;
        let mut w = Weights { tensors, dtype };
        // Each stride-2 convolution halves the mel bands, rounding up.
        let stages = factor.trailing_zeros() as usize;
        let mut bands = mels;
        let mut convs = Vec::new();
        for stage in 0..stages {
            bands = (bands - 1) / 2 + 1;
            let conv = |w: &mut Weights, at: usize, k: i32, ins: i32, stride, groups| {
                let name = format!("encoder.pre_encode.conv.{at}");
                Ok::<_, Error>(Conv {
                    weight: w
                        .take(&format!("{name}.weight"), &[channels, k, k, ins])?
                        .astype(dtype),
                    bias: w.take(&format!("{name}.bias"), &[channels])?.astype(dtype),
                    stride,
                    groups,
                })
            };
            if stage == 0 {
                convs.push(conv(&mut w, 0, 3, 1, 2, 1)?);
            } else {
                convs.push(conv(&mut w, 3 * stage - 1, 3, 1, 2, channels)?);
                convs.push(conv(&mut w, 3 * stage, 1, channels, 1, 1)?);
            }
        }
        let pre_out = w.linear("encoder.pre_encode.out", width, channels * bands, true)?;
        let head = width / heads;
        let mut blocks = Vec::with_capacity(layers as usize);
        for i in 0..layers {
            let at = |name: &str| format!("encoder.layers.{i}.{name}");
            let ff = |w: &mut Weights, name: &str| -> Result<[Linear; 2]> {
                Ok([
                    w.linear(
                        &at(&format!("{name}.linear1")),
                        width * expansion,
                        width,
                        false,
                    )?,
                    w.linear(
                        &at(&format!("{name}.linear2")),
                        width,
                        width * expansion,
                        false,
                    )?,
                ])
            };
            let pointwise = |w: &mut Weights, name: &str, outputs: i32| -> Result<Linear> {
                let weight = w.take(&at(&format!("conv.{name}.weight")), &[outputs, 1, width])?;
                Ok(Linear {
                    weight: weight.reshape([outputs, width]).t().astype(dtype),
                    bias: None,
                })
            };
            // The batch norm of evaluation is a scale and a shift per channel.
            let norm = |w: &mut Weights, name: &str| {
                w.take(&at(&format!("conv.batch_norm.{name}")), &[width])
            };
            let scale = norm(&mut w, "weight")? / (norm(&mut w, "running_var")? + 1e-5).sqrt();
            let shift = norm(&mut w, "bias")? - norm(&mut w, "running_mean")? * &scale;
            let depthwise = w.take(&at("conv.depthwise_conv.weight"), &[width, kernel, 1])?;
            let bias = |w: &mut Weights, name: &str| -> Result<Array> {
                Ok(w.take(&at(name), &[heads, head])?
                    .reshape([heads, 1, head])
                    .astype(dtype))
            };
            blocks.push(Block {
                norm_ff1: w.norm(&at("norm_feed_forward1"), width)?,
                ff1: ff(&mut w, "feed_forward1")?,
                norm_att: w.norm(&at("norm_self_att"), width)?,
                q: w.linear(&at("self_attn.linear_q"), width, width, false)?,
                k: w.linear(&at("self_attn.linear_k"), width, width, false)?,
                v: w.linear(&at("self_attn.linear_v"), width, width, false)?,
                out: w.linear(&at("self_attn.linear_out"), width, width, false)?,
                pos: w.linear(&at("self_attn.linear_pos"), width, width, false)?,
                bias_u: bias(&mut w, "self_attn.pos_bias_u")?,
                bias_v: bias(&mut w, "self_attn.pos_bias_v")?,
                norm_conv: w.norm(&at("norm_conv"), width)?,
                pointwise1: pointwise(&mut w, "pointwise_conv1", 2 * width)?,
                depthwise: (depthwise * scale.reshape([width, 1, 1])).astype(dtype),
                depthwise_bias: shift.astype(dtype),
                pointwise2: pointwise(&mut w, "pointwise_conv2", width)?,
                norm_ff2: w.norm(&at("norm_feed_forward2"), width)?,
                ff2: ff(&mut w, "feed_forward2")?,
                norm_out: w.norm(&at("norm_out"), width)?,
            });
        }
        // The greedy choice compares scores that bfloat16 cannot tell apart.
        w.dtype = DType::F32;
        let embed = w.take("decoder.prediction.embed.weight", &[classes + 1, hidden])?;
        let (mut lstm, mut inputs) = (Vec::new(), None);
        for i in 0..rnn_layers {
            let name = format!("decoder.prediction.dec_rnn.lstm.{i}");
            let wx = w.take(&format!("{name}.Wx"), &[4 * hidden, hidden])?;
            let wh = w.take(&format!("{name}.Wh"), &[4 * hidden, hidden])?;
            let bias = w.take(&format!("{name}.bias"), &[4 * hidden])?;
            // The first layer reads only embeddings: their products become a table.
            let weight = if inputs.is_none() {
                inputs = Some(embed.matmul(&wx.t()));
                wh.t()
            } else {
                ops::concatenate(&[wx, wh], 1).t()
            };
            lstm.push((weight, bias));
        }
        let outputs = classes + 1 + durations.len() as i32;
        let decoder = Decoder {
            inputs: inputs.unwrap_or(embed),
            lstm,
            joint_enc: w.linear("joint.enc", joint, width, true)?,
            joint_pred: w.linear("joint.pred", joint, hidden, true)?,
            joint_out: w.linear("joint.joint_net.2", outputs, joint, true)?,
            hidden: hidden as usize,
        };
        let marked = vocabulary.iter().any(|v| v.starts_with('▁'));
        let model = Self {
            front: LogMel::nemo(n_fft, window, hop, mels).guard(LOG_GUARD),
            convs,
            pre_out,
            blocks,
            decoder,
            vocabulary,
            durations,
            max_symbols,
            heads,
            width,
            mels,
            dtype,
            frame: (hop * factor) as f32 / rate as f32,
            marked,
            positions: Mutex::new(None),
        };
        model.materialize()?;
        Ok(model)
    }

    /// Evaluates the prepared weights once, so that no call repeats their preparation.
    fn materialize(&self) -> Result<()> {
        let mut owned: Vec<Array> = Vec::new();
        let mut push = |l: &Linear| {
            owned.push(l.weight.clone());
            owned.extend(l.bias.clone());
        };
        push(&self.pre_out);
        for b in &self.blocks {
            for l in b.ff1.iter().chain(&b.ff2) {
                push(l);
            }
            for l in [
                &b.q,
                &b.k,
                &b.v,
                &b.out,
                &b.pos,
                &b.pointwise1,
                &b.pointwise2,
            ] {
                push(l);
            }
        }
        for l in [
            &self.decoder.joint_enc,
            &self.decoder.joint_pred,
            &self.decoder.joint_out,
        ] {
            push(l);
        }
        for b in &self.blocks {
            for n in [
                &b.norm_ff1,
                &b.norm_att,
                &b.norm_conv,
                &b.norm_ff2,
                &b.norm_out,
            ] {
                owned.extend([n.weight.clone(), n.bias.clone()]);
            }
            owned.extend([
                b.bias_u.clone(),
                b.bias_v.clone(),
                b.depthwise.clone(),
                b.depthwise_bias.clone(),
            ]);
        }
        for c in &self.convs {
            owned.extend([c.weight.clone(), c.bias.clone()]);
        }
        for (w, b) in &self.decoder.lstm {
            owned.extend([w.clone(), b.clone()]);
        }
        owned.push(self.decoder.inputs.clone());
        nuvec::eval(&owned)
    }

    /// The front end of the checkpoint.
    pub fn front_end(&self) -> &LogMel {
        &self.front
    }

    /// Seconds per encoder frame.
    pub fn frame_seconds(&self) -> f32 {
        self.frame
    }

    /// The encoder's output for features `[frames, bands]` or `[clips, frames, bands]`:
    /// `[clips, frames / subsampling, width]`. Clips of a batch are not masked: pass clips
    /// of one length.
    #[track_caller]
    pub fn encode(&self, features: &Array) -> Array {
        let x = match features.ndim() {
            2 => features.expand_dims(0),
            _ => features.clone(),
        };
        if x.ndim() != 3 || x.shape()[2] != self.mels {
            return Array::failure(
                "parakeet",
                nuvec::OpErrorKind::InvalidArgument(format!(
                    "the encoder reads features of {} bands, not shape {:?}",
                    self.mels,
                    features.shape()
                )),
            );
        }
        // `[clips, frames, bands, 1]`: the bands are the image's width.
        let mut x = x.astype(self.dtype).expand_dims(-1);
        for (i, conv) in self.convs.iter().enumerate() {
            let pad = if conv.weight.shape()[1] == 3 { 1 } else { 0 };
            x = ops::conv2d(&x, &conv.weight, conv.stride, pad, 1, conv.groups) + &conv.bias;
            // After the first convolution and after each pointwise one.
            if i == 0 || conv.stride == 1 {
                x = x.maximum(0.0);
            }
        }
        // `[clips, frames, bands, channels]` to `[clips, frames, channels · bands]`.
        let shape = x.shape().to_vec();
        let x = x
            .swapaxes(2, 3)
            .reshape([shape[0], shape[1], shape[2] * shape[3]]);
        let mut x = self.pre_out.run(&x);
        let positions = self.positions(shape[1]);
        for block in &self.blocks {
            x = self.block(block, &x, &positions);
        }
        x
    }

    /// Sinusoids of the relative positions `frames − 1` down to `1 − frames`:
    /// `[2 · frames − 1, width]`.
    fn positions(&self, frames: i32) -> Array {
        let mut last = self.positions.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((for_frames, table)) = &*last
            && *for_frames == frames
        {
            return table.clone();
        }
        let table = self.sinusoids(frames);
        *last = Some((frames, table.clone()));
        table
    }

    fn sinusoids(&self, frames: i32) -> Array {
        let (frames, width) = (frames.max(1) as usize, self.width as usize);
        let rates: Vec<f32> = (0..width / 2)
            .map(|i| (-(10000f32.ln()) * (2 * i) as f32 / width as f32).exp())
            .collect();
        let mut table = Vec::with_capacity((2 * frames - 1) * width);
        for at in 0..2 * frames - 1 {
            let position = frames as f32 - 1.0 - at as f32;
            for rate in &rates {
                let angle = position * rate;
                table.extend([angle.sin(), angle.cos()]);
            }
        }
        Array::from_slice(&table, [(2 * frames - 1) as i32, width as i32]).astype(self.dtype)
    }

    fn block(&self, b: &Block, x: &Array, positions: &Array) -> Array {
        let feed = |ff: &[Linear; 2], x: &Array| {
            let h = ff[0].run(x);
            ff[1].run(&(&h * h.sigmoid()))
        };
        let x = x + feed(&b.ff1, &b.norm_ff1.run(x)) * 0.5;
        let x = &x + self.attention(b, &b.norm_att.run(&x), positions);
        let x = &x + self.convolution(b, &b.norm_conv.run(&x));
        let x = &x + feed(&b.ff2, &b.norm_ff2.run(&x)) * 0.5;
        b.norm_out.run(&x)
    }

    fn attention(&self, b: &Block, x: &Array, positions: &Array) -> Array {
        let shape = x.shape().to_vec();
        let (clips, frames, heads) = (shape[0], shape[1], self.heads);
        let head = self.width / heads;
        let split = |a: Array, len: i32, lead: i32| {
            a.reshape([lead, len, heads, head]).transpose([0, 2, 1, 3])
        };
        let q = split(b.q.run(x), frames, clips);
        let k = split(b.k.run(x), frames, clips);
        let v = split(b.v.run(x), frames, clips);
        let p = split(b.pos.run(positions), 2 * frames - 1, 1);
        let scale = (head as f32).powf(-0.5);
        let by_position = (&q + &b.bias_v).matmul(&p.swapaxes(-1, -2)) * scale;
        // Query `i`'s score for key `j` is entry `frames − 1 − i + j` of its row: one value in
        // front of each row, read as rows of `frames` values, drops that offset.
        let widths = [(0, 0), (0, 0), (0, 0), (1, 0)];
        let shifted = ops::pad(&by_position, &widths, ops::PadMode::Constant, 0.0)
            .reshape([clips, heads, 2 * frames, frames])
            .i((.., .., 1.., ..))
            .reshape([clips, heads, frames, 2 * frames - 1])
            .i((.., .., .., ..frames));
        let mut options = AttentionOptions::default();
        options.mask = AttentionMask::Array(&shifted);
        let o = fast::scaled_dot_product_attention(&(&q + &b.bias_u), &k, &v, scale, &options);
        b.out.run(
            &o.transpose([0, 2, 1, 3])
                .reshape([clips, frames, self.width]),
        )
    }

    fn convolution(&self, b: &Block, x: &Array) -> Array {
        let [a, gate] = b.pointwise1.run(x).split_n::<2>(-1);
        let x = a * gate.sigmoid();
        let kernel = b.depthwise.shape()[1];
        let x =
            ops::conv1d(&x, &b.depthwise, 1, (kernel - 1) / 2, 1, self.width) + &b.depthwise_bias;
        b.pointwise2.run(&(&x * x.sigmoid()))
    }

    /// The transcript of one clip of 16 kHz samples (`[samples]`, float32 in −1..1).
    ///
    /// A clip longer than [`WINDOW_SECONDS`] is read in windows that overlap by
    /// [`OVERLAP_SECONDS`]; each window's words count up to the middle of the overlap. A
    /// stretch of two seconds or more without a word that is about as loud as the speech
    /// is read again on its own: the model at times skips speech in a long window.
    pub fn transcribe(&self, samples: &Array) -> Result<Transcript> {
        if samples.ndim() != 1 {
            return Err(invalid(format!(
                "one clip of 16 kHz mono float32 samples is expected, not shape {:?}",
                samples.shape()
            )));
        }
        let tokens = self.read(samples)?;
        Ok(transcript(self.reread(samples, tokens)?))
    }

    /// The tokens of a clip, window by window.
    fn read(&self, samples: &Array) -> Result<Vec<Token>> {
        let rate = SAMPLE_RATE;
        let (window, overlap) = (WINDOW_SECONDS * rate, OVERLAP_SECONDS * rate);
        let total = samples.shape()[0];
        let mut starts = vec![0i32];
        while starts[starts.len() - 1].saturating_add(window) < total {
            starts.push(starts[starts.len() - 1] + window - overlap);
        }
        let mut tokens: Vec<Token> = Vec::new();
        for starts in starts.chunks(MAX_WINDOWS) {
            let windows: Vec<Array> = starts
                .iter()
                .map(|&at| samples.i(at..at.saturating_add(window).min(total)))
                .collect();
            for (&start, mut next) in starts.iter().zip(self.windows(&windows)?) {
                if start == 0 {
                    tokens = next;
                    continue;
                }
                let offset = start as f32 / rate as f32;
                for t in &mut next {
                    t.start += offset;
                    t.end += offset;
                }
                let middle = offset + OVERLAP_SECONDS as f32 / 2.0;
                tokens = join(tokens, next, middle, self.marked);
            }
        }
        Ok(tokens)
    }

    /// `tokens` with the words of each loud stretch in which the first reading heard none.
    fn reread(&self, samples: &Array, tokens: Vec<Token>) -> Result<Vec<Token>> {
        let rate = SAMPLE_RATE as f32;
        let total = samples.shape()[0];
        let seconds = total as f32 / rate;
        let stretches = unheard(&tokens, seconds, self.frame, self.marked);
        if stretches.is_empty() {
            return Ok(tokens);
        }
        // The power of each tenth of a second around its own mean: an offset is no sound.
        let values = total / POWER_SAMPLES;
        let sound = samples
            .i(..values * POWER_SAMPLES)
            .astype(DType::F32)
            .reshape([values, POWER_SAMPLES]);
        let power = (sound.square().mean(1) - sound.mean(1).square()).to_vec::<f32>()?;
        let value =
            |seconds: f32| ((seconds * rate) as usize / POWER_SAMPLES as usize).min(power.len());
        let mean = |powers: &mut dyn Iterator<Item = f32>| {
            let (sum, n) = powers.fold((0f32, 0usize), |(sum, n), p| (sum + p, n + 1));
            sum / n.max(1) as f32
        };
        let mut worded = vec![true; power.len()];
        for &(_, from, to) in &stretches {
            worded[value(from)..value(to)].fill(false);
        }
        let level = mean(
            &mut power
                .iter()
                .zip(&worded)
                .filter(|(_, w)| **w)
                .map(|(p, _)| *p),
        );
        let mut out = Vec::with_capacity(tokens.len());
        let mut stretches = stretches.into_iter().peekable();
        let count = tokens.len();
        let mut tokens = tokens.into_iter().enumerate().peekable();
        loop {
            let at = tokens.peek().map_or(count, |(at, _)| *at);
            if let Some((_, from, to)) = stretches.next_if(|(before, ..)| *before == at) {
                let loud = mean(&mut power[value(from)..value(to)].iter().copied());
                if level > 0.0 && loud >= LOUD * level {
                    let first = ((from - AROUND_SECONDS).max(0.0) * rate) as i32;
                    let last = (((to + AROUND_SECONDS) * rate) as i32).min(total);
                    let mut heard = self.read(&samples.i(first..last))?;
                    for t in &mut heard {
                        t.start += first as f32 / rate;
                        t.end += first as f32 / rate;
                    }
                    // The last stretch ends with the clip, whatever the last token's length.
                    let to = if at == count { f32::INFINITY } else { to };
                    let next = tokens.peek().map(|(_, t)| t);
                    out.extend(inside(heard, from, to, out.last(), next, self.marked));
                }
            }
            match tokens.next() {
                Some((_, token)) => out.push(token),
                None => return Ok(out),
            }
        }
    }

    fn windows(&self, clips: &[Array]) -> Result<Vec<Vec<Token>>> {
        let mut encoded = Vec::with_capacity(clips.len());
        for clip in clips {
            let features = self.front.features(clip);
            if let Some(error) = features.error() {
                return Err(error.clone());
            }
            encoded.push(if features.shape()[0] == 0 {
                ops::zeros([1, 0, self.width], DType::F32)
            } else {
                let encoded = self.encode(&features).astype(DType::F32);
                nuvec::async_eval(&encoded)?;
                encoded
            });
        }
        self.decode_all(&encoded)
    }

    /// Greedy decoding of one clip's encoder output `[1, frames, width]`.
    pub fn decode(&self, encoded: &Array) -> Result<Transcript> {
        if let Some(error) = encoded.error() {
            return Err(error.clone());
        }
        if encoded.ndim() != 3 || encoded.shape()[0] != 1 {
            return Err(invalid(format!(
                "the encoder's output for one clip [1, frames, width] is expected, not shape {:?}",
                encoded.shape()
            )));
        }
        let encoded = encoded.astype(DType::F32);
        let mut tokens = self.decode_all(std::slice::from_ref(&encoded))?;
        Ok(transcript(tokens.pop().unwrap_or_default()))
    }

    /// The tokens of clips decoded side by side, from their encoder outputs
    /// `[1, frames, width]` in float32.
    ///
    /// The loop stays on the device: each step feeds the next, and the host reads the tokens
    /// of a group of steps while the next group runs. One pass over the weights serves every
    /// clip.
    fn decode_all(&self, encoded: &[Array]) -> Result<Vec<Vec<Token>>> {
        let d = &self.decoder;
        let blank = self.vocabulary.len() as i32;
        let frames: Vec<i32> = encoded.iter().map(|e| e.shape()[1]).collect();
        let mut out = vec![Vec::new(); frames.len()];
        // Clips of no frames have no tokens.
        let clips: Vec<usize> = (0..frames.len()).filter(|&c| frames[c] > 0).collect();
        if clips.is_empty() {
            return Ok(out);
        }
        let rows: Vec<Array> = clips
            .iter()
            .map(|&c| d.joint_enc.run(&encoded[c].squeeze(0)))
            .collect();
        let projected = ops::concatenate(&rows, 0);
        let count = clips.len() as i32;
        let ints = |v: &[i32]| Array::from_slice(v, [v.len() as i32]);
        let lengths = ints(&clips.iter().map(|&c| frames[c]).collect::<Vec<_>>());
        let first: Vec<i32> = clips
            .iter()
            .scan(0, |at, &c| Some(std::mem::replace(at, *at + frames[c])))
            .collect();
        let first = ints(&first);
        let durations: Vec<i32> = self.durations.iter().map(|&v| v as i32).collect();
        // The most frames one step advances.
        let stride = durations.iter().copied().max().unwrap_or(0).max(1);
        let durations = ints(&durations);
        let hidden = d.hidden as i32;

        let zeros = |width| ops::zeros([count, width], DType::F32);
        let silent = vec![(zeros(hidden), zeros(hidden)); d.lstm.len()];
        let (mut predicted, mut state) = self.predict(&zeros(4 * hidden), &silent);
        let mut step = ops::zeros([count], DType::I32);
        let mut stuck = ops::zeros([count], DType::I32);

        // Frames that the last clip to end still has to go, as far as the host knows, and the
        // groups the device is working on: steps and results.
        let mut left = clips.iter().map(|&c| frames[c]).max().unwrap_or(0);
        let mut running: VecDeque<(i32, Array)> = VecDeque::new();
        while left > 0 {
            // Only steps that are needed even if every one advances by the longest duration.
            let mut sure = left - stride * running.iter().map(|r| r.0).sum::<i32>();
            while sure > 0 && running.len() < 2 {
                let steps = ((sure + stride - 1) / stride).clamp(MIN_STEPS, MAX_STEPS);
                let mut results = Vec::with_capacity(steps as usize);
                for _ in 0..steps {
                    let active = ops::less(&step, &lengths);
                    let at = &first + ops::minimum(&step, &lengths - 1);
                    let sum = ops::take(&projected, &at, 0) + &predicted;
                    let scores = d.joint_out.run(&sum.maximum(0.0));
                    let broken = ops::logical_and(&active, ops::isnan(&scores.sum(1)));
                    let token = ops::argmax(&scores.i((.., ..=blank)), 1).astype(DType::I32);
                    let duration = ops::argmax(&scores.i((.., blank + 1..)), 1);
                    let duration = ops::take(&durations, &duration, 0);
                    let heard = ops::logical_and(&active, ops::not_equal(&token, blank));
                    let entry = [
                        ops::where_(&heard, &token, -1),
                        step.clone(),
                        duration.clone(),
                        broken.astype(DType::I32),
                    ];
                    results.push(ops::stack(&entry, 1));
                    let (p, s) = self.predict(&ops::take(&d.inputs, &token, 0), &state);
                    let heard = heard.expand_dims(1);
                    predicted = ops::where_(&heard, p, &predicted);
                    for (old, new) in state.iter_mut().zip(s) {
                        old.0 = ops::where_(&heard, new.0, &old.0);
                        old.1 = ops::where_(&heard, new.1, &old.1);
                    }
                    // A frame takes at most `max_symbols` symbols that do not advance.
                    let waits = ops::where_(ops::equal(&duration, 0), &stuck + 1, 0);
                    let full = ops::greater_equal(&waits, self.max_symbols as i32);
                    stuck = ops::where_(&full, 0, waits);
                    step = &step + duration + full.astype(DType::I32);
                }
                let results = ops::stack(&results, 0);
                let mut all = vec![&results, &step, &stuck, &predicted];
                all.extend(state.iter().flat_map(|(h, c)| [h, c]));
                nuvec::async_eval(&all)?;
                running.push_back((steps, results));
                sure -= stride * steps;
            }
            let Some((_, results)) = running.pop_front() else {
                break;
            };
            let results = results.to_vec::<i32>()?;
            for row in results.chunks_exact(4 * clips.len()) {
                left = 0;
                for (&clip, entry) in clips.iter().zip(row.chunks_exact(4)) {
                    let &[token, step, duration, broken] = entry else {
                        continue;
                    };
                    if broken != 0 {
                        return Err(invalid(
                            "the model's scores are not numbers: the checkpoint is damaged or overflows in this dtype (try float32)",
                        ));
                    }
                    let end = step + duration;
                    left = left.max(frames[clip] - end);
                    if token >= 0 {
                        let text = self.vocabulary[token as usize].replace('▁', " ");
                        let start = step as f32 * self.frame;
                        let end = end.min(frames[clip]) as f32 * self.frame;
                        let (start, end) = heard_at(&text, start, end, out[clip].last());
                        out[clip].push(Token {
                            id: token as u32,
                            text,
                            start,
                            end,
                        });
                    }
                }
            }
        }
        Ok(out)
    }

    /// One step of the predictor for several clips: its projection for the joint network and
    /// the new state. `input` is what the token adds to the gates of the first layer.
    fn predict(&self, input: &Array, state: &[(Array, Array)]) -> (Array, Vec<(Array, Array)>) {
        let d = &self.decoder;
        let mut below: Option<Array> = None;
        let mut next = Vec::with_capacity(state.len());
        for ((weight, bias), (hidden, cell)) in d.lstm.iter().zip(state) {
            let gates = match &below {
                None => hidden.matmul(weight) + bias + input,
                Some(x) => ops::concatenate(&[x.clone(), hidden.clone()], 1).matmul(weight) + bias,
            };
            let [take, keep, new, give] = gates.split_n::<4>(1);
            let cell = keep.sigmoid() * cell + take.sigmoid() * new.tanh();
            let hidden = give.sigmoid() * cell.tanh();
            below = Some(hidden.clone());
            next.push((hidden, cell));
        }
        let projected = below.map_or_else(|| input.clone(), |x| d.joint_pred.run(&x));
        (projected, next)
    }
}

/// The tokens of two overlapping windows as one sequence.
///
/// The windows meet at the word both heard closest to `middle` (the same text, at most
/// [`AGREE_SECONDS`] apart). Without one, whole words of `earlier` that start before the first
/// word of `later` at or after `middle` are kept, then `later` from that word on. A vocabulary
/// without word marks is joined token by token.
fn join(mut earlier: Vec<Token>, later: Vec<Token>, middle: f32, marked: bool) -> Vec<Token> {
    let word = |t: &Token| !marked || t.text.starts_with(' ');
    // Each word: where it starts in its window, and its text.
    let spell = |tokens: &[Token]| -> Vec<(usize, String)> {
        let starts: Vec<usize> = (0..tokens.len()).filter(|i| word(&tokens[*i])).collect();
        starts
            .iter()
            .enumerate()
            .map(|(k, &at)| {
                let to = starts.get(k + 1).copied().unwrap_or(tokens.len());
                (at, tokens[at..to].iter().map(|t| t.text.as_str()).collect())
            })
            .collect()
    };
    let (heard, again) = (spell(&earlier), spell(&later));
    let near = |at: usize| (later[at].start - middle).abs();
    let agreed = again
        .iter()
        .filter_map(|(at, text)| {
            let same = heard.iter().find(|(e, t)| {
                t == text && (earlier[*e].start - later[*at].start).abs() <= AGREE_SECONDS
            })?;
            Some((same.0, *at))
        })
        .min_by(|a, b| near(a.1).total_cmp(&near(b.1)));
    let (keep, from) = match agreed {
        Some((keep, from)) => (keep, Some(from)),
        None => {
            let from = later.iter().position(|t| word(t) && t.start >= middle);
            let cut = from.map_or(middle, |from| later[from].start);
            let keep = earlier
                .iter()
                .position(|t| word(t) && t.start >= cut)
                .unwrap_or(earlier.len());
            (keep, from)
        }
    };
    earlier.truncate(keep);
    let Some(from) = from else {
        return earlier;
    };
    // A word the windows disagree on is kept whole and ends where the next one starts.
    let cut = later[from].start;
    for t in earlier.iter_mut().rev().take_while(|t| t.end > cut) {
        (t.start, t.end) = (t.start.min(cut), cut);
    }
    earlier.extend(later.into_iter().skip(from));
    earlier
}

/// When a token is heard: a mark that closes a word has no sound, and the model may write
/// it only after the pause that follows, so it takes the end of the token before it.
fn heard_at(text: &str, start: f32, end: f32, before: Option<&Token>) -> (f32, f32) {
    let mark = !text.is_empty() && text.chars().all(|c| ".,!?;:…".contains(c));
    match before {
        Some(before) if mark => (before.end, before.end),
        _ => (start, end),
    }
}

/// The stretches of [`UNHEARD_SECONDS`] or more without a token, as the index of the token
/// after each, its start and its end in seconds. A stretch starts a frame after the start
/// of the token before it at the earliest, and none lies inside a word.
fn unheard(tokens: &[Token], seconds: f32, frame: f32, marked: bool) -> Vec<(usize, f32, f32)> {
    let mut out = Vec::new();
    if tokens.is_empty() {
        return out;
    }
    let mut from = 0f32;
    for (at, t) in tokens.iter().enumerate() {
        if t.start - from >= UNHEARD_SECONDS && (!marked || t.text.starts_with(' ')) {
            out.push((at, from, t.start));
        }
        from = from.max(t.end).max(t.start + frame);
    }
    if seconds - from >= UNHEARD_SECONDS {
        out.push((tokens.len(), from, seconds));
    }
    out
}

/// The words of `tokens` that lie whole between `from` and `to`, without a first word that
/// is the word of `before` and a last word that is the word starting with `after`, heard
/// again at the edge.
fn inside(
    tokens: Vec<Token>,
    from: f32,
    to: f32,
    before: Option<&Token>,
    after: Option<&Token>,
    marked: bool,
) -> Vec<Token> {
    let starts = |t: &Token| !marked || t.text.starts_with(' ');
    let mut out: Vec<Token> = Vec::new();
    let mut word = 0;
    let mut whole = false;
    for t in tokens {
        if starts(&t) {
            word = out.len();
            whole = t.start >= from && t.start < to;
        }
        if whole && t.end > to {
            out.truncate(word);
            whole = false;
        }
        if whole {
            out.push(t);
        }
    }
    let again = |a: &Token, b: &Token| a.id == b.id && (a.start - b.start).abs() <= AGREE_SECONDS;
    if let (Some(first), Some(before)) = (out.first(), before)
        && (!starts(first) || again(first, before))
    {
        let next = out
            .iter()
            .skip(1)
            .position(starts)
            .map_or(out.len(), |n| n + 1);
        out.drain(..next);
    }
    if let (Some(last), Some(after)) = (out.iter().rposition(starts), after)
        && again(&out[last], after)
    {
        out.truncate(last);
    }
    out
}

/// The text and words of tokens, without the space NeMo's tokenizer leaves before `.`, `!`
/// and `?`.
fn transcript(tokens: Vec<Token>) -> Transcript {
    let mut words: Vec<Word> = Vec::new();
    for t in &tokens {
        match words.last_mut() {
            Some(word) if !t.text.starts_with(' ') => {
                word.text.push_str(&t.text);
                word.end = t.end;
            }
            _ => words.push(Word {
                text: t.text.trim_start().to_owned(),
                start: t.start,
                end: t.end,
            }),
        }
    }
    let mut merged: Vec<Word> = Vec::new();
    for word in words {
        match merged.last_mut() {
            Some(last) if matches!(word.text.as_str(), "." | "!" | "?") => {
                last.text.push_str(&word.text);
                last.end = word.end;
            }
            _ => merged.push(word),
        }
    }
    let text = merged
        .iter()
        .map(|w| w.text.as_str())
        .collect::<Vec<_>>()
        .join(" ");
    // A segment is a sentence: it ends with the word that ends in `.`, `!` or `?`.
    let mut segments: Vec<Segment> = Vec::new();
    let mut open = false;
    for word in &merged {
        match segments.last_mut() {
            Some(segment) if open => {
                segment.text.push(' ');
                segment.text.push_str(&word.text);
                segment.end = word.end;
            }
            _ => segments.push(Segment {
                text: word.text.clone(),
                start: word.start,
                end: word.end,
            }),
        }
        open = !word.text.ends_with(['.', '!', '?']);
    }
    Transcript {
        text,
        segments,
        words: merged,
        tokens,
        language: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn token(text: &str, start: f32) -> Token {
        Token {
            id: 0,
            text: text.to_owned(),
            start,
            end: start + 0.08,
        }
    }

    #[test]
    fn overlapping_windows_join_at_a_word() {
        let earlier = vec![
            token(" one", 100.0),
            token(" tw", 112.0),
            token("o", 112.6),
            token(" thr", 112.9),
            token("ee", 113.0),
            token(" fo", 119.9),
        ];
        let later = vec![
            token("ne", 105.0),
            token(" two", 112.1),
            token(" three", 112.8),
            token(" four", 119.8),
            token(" five", 130.0),
        ];
        let text = |tokens: Vec<Token>| transcript(tokens).text;
        let sentences = transcript(vec![
            token(" Hi", 0.0),
            token(".", 0.1),
            token(" Who", 1.0),
            token(" is", 1.2),
            token(" it", 1.3),
            token("?", 1.4),
            token(" Me", 2.0),
        ])
        .segments;
        let texts: Vec<&str> = sentences.iter().map(|s| s.text.as_str()).collect();
        assert_eq!(texts, ["Hi.", "Who is it?", "Me"]);
        assert_eq!((sentences[1].start, sentences[1].end), (1.0, 1.4 + 0.08));
        assert_eq!(
            text(join(earlier.clone(), later.clone(), 112.5, true)),
            "one two three four five"
        );
        // No word after the middle in the later window: the earlier one is kept up to it.
        assert_eq!(
            text(join(earlier.clone(), later[..2].to_vec(), 112.5, true)),
            "one two"
        );
        assert_eq!(
            text(join(Vec::new(), later, 112.5, true)),
            "three four five"
        );
        assert_eq!(text(join(earlier, Vec::new(), 112.5, true)), "one two");
        // A word both windows heard is said once, whichever window timed it first.
        let before = vec![
            token(" one", 100.0),
            token(" thr", 112.8),
            token("ee", 112.9),
        ];
        let after = vec![token(" three", 112.9), token(" four", 119.8)];
        assert_eq!(text(join(before, after, 112.5, true)), "one three four");
        // The last word is kept when the windows put it on either side of the middle.
        let before = vec![token(" one", 100.0), token(" two", 112.52)];
        assert_eq!(
            text(join(before, vec![token(" two", 112.48)], 112.5, true)),
            "one two"
        );
        // A closing mark written after a pause ends with its word.
        let him = token(" him", 5.0);
        assert_eq!(heard_at(".", 9.0, 9.32, Some(&him)), (him.end, him.end));
        assert_eq!(heard_at(" so", 9.0, 9.32, Some(&him)), (9.0, 9.32));
        assert_eq!(heard_at("?", 9.0, 9.32, None), (9.0, 9.32));
        // Of a stretch read again, the words that lie whole inside it count.
        let heard = vec![
            token("ro", 9.9),
            token(" one", 10.0),
            token(" tw", 10.5),
            token("o", 10.6),
            token(" thr", 11.9),
            token("ee", 12.0),
            token(" four", 12.5),
        ];
        assert_eq!(
            text(inside(heard.clone(), 10.0, 12.0, None, None, true)),
            "one two"
        );
        // A neighbour heard again at the edge is no new word; the clip's end takes any length.
        let (one, three) = (token(" one", 10.08), token(" thr", 11.9));
        assert_eq!(
            text(inside(
                heard.clone(),
                9.95,
                12.2,
                Some(&one),
                Some(&three),
                true
            )),
            "two"
        );
        assert_eq!(
            text(inside(heard, 10.2, f32::INFINITY, None, None, true)),
            "two three four"
        );
        // Stretches without a token: before the first, between two, and up to the clip's end,
        // but not inside a word and not when nothing was heard.
        let spoken = vec![
            token(" a", 2.0),
            token(" b", 4.07),
            token(" c", 7.0),
            token("d", 9.5),
            token(" e", 9.6),
        ];
        assert_eq!(
            unheard(&spoken, 12.0, 0.08, true),
            [(0, 0.0, 2.0), (2, 4.07 + 0.08, 7.0), (5, 9.6 + 0.08, 12.0)]
        );
        assert_eq!(unheard(&spoken, 11.0, 0.08, true).len(), 2);
        assert_eq!(unheard(&spoken, 12.0, 0.08, false).len(), 4);
        assert!(unheard(&[], 60.0, 0.08, true).is_empty());
        // A vocabulary without word marks is joined token by token.
        let before = vec![token("a", 100.0), token("b", 112.0), token("c", 113.0)];
        let after = vec![token("b", 112.04), token("c", 113.04), token("d", 119.0)];
        let joined = join(before, after, 112.5, false);
        let ids: Vec<&str> = joined.iter().map(|t| t.text.as_str()).collect();
        assert_eq!(ids, ["a", "b", "c", "d"]);
    }
}
