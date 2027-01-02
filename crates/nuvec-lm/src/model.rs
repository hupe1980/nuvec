//! The Llama-family transformer, as mlx-lm's `llama`, `qwen2` and `qwen3` models, and its
//! hybrid with Gated DeltaNet layers, as mlx-lm's `qwen3_5`, with parameter names matching
//! Hugging Face checkpoints.
//!
//! The forward passes return arrays (a failed array carries the first error, see
//! [`Array::check`]); construction returns `Result`.

use std::sync::LazyLock;

use nuvec::fast::{self, AttentionMask};
use nuvec::{Array, DType, GatherQmm, OpErrorKind, Param, Quant, QuantMode, Result, ops};
use nuvec_nn::{
    Embedding, Linear, LoraLinear, Module, QuantizedEmbedding, QuantizedLinear, RmsNorm, silu,
};

use crate::config::{
    Activation, Config, LayerQuant, LayerType, LinearAttention, MixtureOfExperts, PositionScale,
    RopeScaling,
};

mod gemma;
mod indexed_attention;
mod prompt_cache;
pub use prompt_cache::{load_prompt_cache, save_prompt_cache};
mod mtp;
pub(crate) mod qwen4;
#[cfg(test)]
mod routed_lora_tests;
mod shard;

/// A stand-in of `shape` and `dtype` for a weight not loaded yet (no memory): a failed
/// array, so a forward pass or `save_weights` before the weights load reports it.
fn placeholder(shape: &[usize], dtype: DType) -> Array {
    Array::failure(
        "load_weights",
        OpErrorKind::InvalidArgument("this weight has not been loaded".into()),
    )
    .astype(dtype)
    .broadcast_to(shape)
}

/// A placeholder parameter.
fn param(shape: &[usize], dtype: DType) -> Param {
    Param::new(placeholder(shape, dtype))
}

/// A size of the configuration as an array dimension.
fn int(what: &str, v: usize) -> Result<i32> {
    i32::try_from(v).map_err(|_| nuvec::Error::InvalidArgument(format!("{what}: {v} is too large")))
}

/// A compiled function of two arrays (traced once per input signature, element-wise chains
/// fused), as mlx-lm compiles its activations. On failed inputs it gives failed outputs.
type Compiled2 = Box<dyn Fn(&(Array, Array)) -> Result<Array> + Send + Sync>;
/// [`Compiled2`] of three arrays.
type Compiled3 = Box<dyn Fn(&(Array, Array, Array)) -> Result<Array> + Send + Sync>;

use nuvec_nn::swiglu;

/// A linear layer, full precision or quantized. Variants are transparent in parameter
/// names (`q_proj.weight`).
#[derive(Debug, Clone, Module)]
#[non_exhaustive]
pub enum Projection {
    /// Full precision.
    Dense(Linear),
    /// MLX's affine quantization.
    Quantized(QuantizedLinear),
    /// A LoRA adapter over a full-precision or quantized base (mlx-lm's names:
    /// `linear.weight`, `lora_a`, `lora_b`); see [`crate::lora`].
    Lora(Box<LoraLinear>),
}

impl Projection {
    /// The output features.
    pub(crate) fn outputs(&self) -> usize {
        let rows = match self {
            Self::Dense(l) => l.weight.value().shape()[0],
            Self::Quantized(q) => q.weight.shape()[0],
            Self::Lora(l) => l.lora_b.value().shape()[1],
        };
        rows as usize
    }

    /// `x Wᵀ (+ b)`.
    #[track_caller]
    pub fn forward(&self, x: &Array) -> Array {
        match self {
            Self::Dense(l) => l.forward(x),
            Self::Quantized(q) => q.forward(x),
            Self::Lora(l) => l.forward(x),
        }
    }
}

/// An output head as a function of a chunk of hidden states and its weights.
type HeadFn = dyn Fn(&Array, &[Array]) -> Array + Send + Sync;

/// A token embedding, full precision or quantized.
#[derive(Debug, Clone, Module)]
pub(crate) enum TokenEmbedding {
    /// Full precision.
    Dense(Embedding),
    /// MLX's affine quantization.
    Quantized(QuantizedEmbedding),
}

impl TokenEmbedding {
    #[track_caller]
    fn forward(&self, x: &Array) -> Array {
        match self {
            Self::Dense(e) => e.forward(x),
            Self::Quantized(q) => q.forward(x),
        }
    }

    #[track_caller]
    fn as_linear(&self, x: &Array) -> Array {
        match self {
            Self::Dense(e) => e.as_linear(x),
            Self::Quantized(q) => q.as_linear(x),
        }
    }
}

/// The groups of `features` features in quantization groups of `group_size` (an error
/// for an empty group).
fn groups(path: &str, features: usize, group_size: usize) -> Result<usize> {
    features
        .checked_div(group_size)
        .ok_or_else(|| nuvec::Error::InvalidArgument(format!("{path}: quantization group size 0")))
}

/// Builds layers with placeholder parameters; `quantized(path)` gives the quantization of
/// quantized layers.
struct Builder<'a> {
    quantized: &'a dyn Fn(&str) -> Option<LayerQuant>,
}

/// Placeholders of a quantized layer with `rows` outputs over `input` values: the codes,
/// the scales (affine: float; floating-point modes: uint8) and, for affine, the biases.
fn quantized_placeholders(
    path: &str,
    batch: &[usize],
    rows: usize,
    input: usize,
    quant: Quant,
) -> Result<(Array, Array, Option<Array>)> {
    let shape = |last: usize| {
        let mut s = batch.to_vec();
        s.extend([rows, last]);
        s
    };
    let bits = usize::try_from(quant.bits).unwrap_or(0);
    let group_size = usize::try_from(quant.group_size).unwrap_or(0);
    let groups = groups(path, input, group_size)?;
    let weight = placeholder(&shape(input * bits / 32), DType::U32);
    if quant.mode == QuantMode::Affine {
        let scales = placeholder(&shape(groups), DType::F32);
        return Ok((weight, scales.clone(), Some(scales)));
    }
    Ok((weight, placeholder(&shape(groups), DType::U8), None))
}

impl Builder<'_> {
    /// The settings of the quantized layer at `path` and whether it has a global scale.
    fn quant(&self, path: &str) -> Option<(Quant, bool)> {
        let l = (self.quantized)(path)?;
        l.quant.map(|q| (q, l.global_scale))
    }

    fn projection(
        &self,
        path: &str,
        input: usize,
        output: usize,
        bias: bool,
    ) -> Result<Projection> {
        let bias = bias.then(|| param(&[output], DType::F32));
        Ok(match self.quant(path) {
            Some((quant, _)) => {
                let (weight, scales, biases) =
                    quantized_placeholders(path, &[], output, input, quant)?;
                Projection::Quantized(QuantizedLinear {
                    weight,
                    scales,
                    biases,
                    bias,
                    quant,
                })
            }
            None => Projection::Dense(Linear {
                weight: param(&[output, input], DType::F32),
                bias,
            }),
        })
    }

    fn switch(
        &self,
        path: &str,
        input: usize,
        output: usize,
        experts: usize,
        bias: bool,
    ) -> Result<SwitchProjection> {
        let bias = bias.then(|| param(&[experts, output], DType::F32));
        Ok(SwitchProjection::Base(match self.quant(path) {
            Some((quant, global)) => {
                let (weight, scales, biases) =
                    quantized_placeholders(path, &[experts], output, input, quant)?;
                SwitchBase::Quantized {
                    weight,
                    scales,
                    biases,
                    global_scale: global.then(|| placeholder(&[experts], DType::F32)),
                    quant,
                    bias,
                }
            }
            None => SwitchBase::Dense {
                weight: param(&[experts, output, input], DType::F32),
                bias,
            },
        }))
    }

    fn embedding(&self, path: &str, count: usize, dims: usize) -> Result<TokenEmbedding> {
        Ok(match self.quant(path) {
            Some((quant, _)) => {
                let (weight, scales, biases) =
                    quantized_placeholders(path, &[], count, dims, quant)?;
                TokenEmbedding::Quantized(QuantizedEmbedding {
                    weight,
                    scales,
                    biases,
                    quant,
                })
            }
            None => TokenEmbedding::Dense(Embedding {
                weight: param(&[count, dims], DType::F32),
            }),
        })
    }

    fn norm(dims: usize, eps: f32) -> RmsNorm {
        RmsNorm {
            weight: param(&[dims], DType::F32),
            eps,
        }
    }
}

/// The rotary embedding of every head's features (nuvec-nn's `Rope`, no parameters), with
/// the fused norm, rotation and cache write nuvec-lm uses.
#[derive(Debug, Clone, Module)]
struct Rope {
    rope: nuvec_nn::Rope,
    /// No rotation (Granite 4's `nope`): queries and keys are only normalised.
    #[tree(skip)]
    identity: bool,
}

impl Rope {
    fn new(dims: usize, config: &Config) -> Result<Self> {
        Self::with(
            dims,
            (config.rope_theta, &config.rope_scaling),
            config.rope_traditional,
        )
    }

    /// Over `dims` features with a base and scaling.
    fn with(dims: usize, (base, scaling): (f32, &RopeScaling), traditional: bool) -> Result<Self> {
        let identity = dims == 0;
        let mut rope = nuvec_nn::Rope::scaled(int("rope dims", dims.max(2))?, base, scaling);
        if traditional {
            rope = rope.traditional();
        }
        Ok(Self { rope, identity })
    }

    fn rotation(&self) -> fast::Rotation<'_> {
        self.rope.rotation()
    }

    /// No rotation (keys already rotated).
    fn identity() -> Self {
        Self {
            rope: nuvec_nn::Rope::new(2),
            identity: true,
        }
    }

    /// `x` (`[1, H, L, D]`) normalised by `norm` (if any) and each position `l` rotated at
    /// `positions[l]` (a draft tree's depths): [`fast::norm_rope_at`] over the positions as
    /// a batch.
    #[track_caller]
    fn norm_rope_tree(&self, x: &Array, norm: Option<&RmsNorm>, positions: &Array) -> Array {
        if self.identity {
            return norm.map_or_else(
                || x.clone(),
                |n| fast::rms_norm(x, Some(n.weight.value()), n.eps),
            );
        }
        let norm = norm.map(|n| (n.weight.value(), n.eps));
        let rows = x.transpose([2, 1, 0, 3]);
        fast::norm_rope_at(&rows, norm, self.rotation(), positions).transpose([2, 1, 0, 3])
    }

    /// `x` (`[B, H, L, D]`) normalised by `norm` (if any) and rotated at positions
    /// `offset..`, written into `cache` if given ([`fast::norm_rope`]: one kernel from the
    /// projection to the cache).
    #[track_caller]
    fn norm_rope(
        &self,
        x: &Array,
        norm: Option<&RmsNorm>,
        at: i32,
        cache: Option<&Array>,
    ) -> Array {
        if self.identity {
            let x = norm.map_or_else(
                || x.clone(),
                |n| fast::rms_norm(x, Some(n.weight.value()), n.eps),
            );
            let l = x.shape().get(2).copied().unwrap_or_default();
            // Written in place at evaluation (the cache's only other handle is the caller's).
            return match cache {
                Some(c) => c.clone().at((.., .., at..at + l)).set(&x),
                None => x,
            };
        }
        let norm = norm.map(|n| (n.weight.value(), n.eps));
        fast::norm_rope(x, norm, self.rotation(), at, cache)
    }

    /// `x` (`[B, H, L, D]`) normalised by `norm` (if any) and rotated at each sequence's
    /// position (`positions`, `[B]`).
    #[track_caller]
    fn norm_rope_at(&self, x: &Array, norm: Option<&RmsNorm>, positions: &Array) -> Array {
        let norm = norm.map(|n| (n.weight.value(), n.eps));
        fast::norm_rope_at(x, norm, self.rotation(), positions)
    }
}

/// `[B, L, H, D]` as `[B, H, L, D]` and back (a transposition of axes 1 and 2).
const HEADS_FIRST: [i32; 4] = [0, 2, 1, 3];

/// One layer's cache. Attention layers keep keys and values, `[B, kv_heads, capacity,
/// head_dim]`, as mlx-lm's `KVCache`: the capacity grows in steps of 256 positions or up to
/// an eighth of its length, and each step's keys and values are written into it (in place),
/// so buffers keep their size between growths. Gated DeltaNet layers keep the convolution's last inputs and the
/// recurrent state instead, as mlx-lm's `ArraysCache`.
///
/// A sliding-window layer (window `W`) keeps only what later queries read: when its
/// buffer is full (or holds a long prefill), it drops the positions before the last
/// `W − 1` plus a slack of 256, which [`trim`](Self::trim) can still roll back into. Its
/// positions stay in temporal order (no ring, unlike mlx-lm's `RotatingKVCache`), so
/// attention reads one contiguous view of the last `W − 1 + L` positions.
#[derive(Debug, Clone, Default)]
pub struct KvCache {
    keys: Option<Array>,
    values: Option<Array>,
    /// A sliding-window layer's window.
    window: Option<i32>,
    /// The position of the buffers' first entry (dropped positions before it).
    start: i32,
    /// The convolution's last `kernel - 1` inputs, `[B, kernel - 1, channels]`.
    conv: Option<Array>,
    /// The recurrent state, `[B, value_heads, value_head_dim, key_head_dim]` (float32).
    recurrent: Option<Array>,
    /// Positions cached.
    offset: i32,
    /// Positions the prompt being read will reach ([`KvCache::expect`]).
    expected: i32,
    /// Whether recurrent and convolution layers keep every step's state
    /// ([`KvCache::keep_steps`]).
    keep_steps: bool,
    /// From the last forward with `keep_steps`: every step's recurrent state (`[B, T, ...]`;
    /// none for a short convolution) and the convolution's input
    /// (`[B, kernel − 1 + T, channels]`).
    steps: Option<(Option<Array>, Array)>,
    /// Attention keys and values are returned, not kept ([`Model::forward_uncached`]).
    uncached: bool,
    /// Quantized keys and values (codes, scales, biases each), once quantized ([`KvCache::to_quantized`]).
    qkeys: Option<[Array; 3]>,
    qvalues: Option<[Array; 3]>,
    /// The quantization of keys and values written from now on.
    quant: Option<KvQuant>,
    /// The quantization applied once the cache holds `start` positions
    /// ([`KvCache::quantize_at`]).
    auto: Option<KvQuant>,
    /// The draft tree of the next forward (one verification): positions by depth and
    /// attention to ancestors only.
    tree: Option<TreeMask>,
    /// Qwen 4's index of the cached keys.
    index: Option<qwen4::BlockKeys>,
    /// Qwen 4's n-gram layer's last tokens and convolution inputs.
    ngram: Option<qwen4::NgramState>,
}

/// A draft tree as attention sees it: each of the `L` new positions at the cache's offset
/// plus its `depth` (`[L]`, int32), attending to the cached positions and to its
/// `ancestors` (`[L, L]`, bool, itself included).
#[derive(Debug, Clone)]
pub(crate) struct TreeMask {
    depth: Array,
    ancestors: Array,
    /// The mask of layers without a window after `base` cached positions, and the
    /// positions there, built once.
    plain: (i32, Array, Array),
}

impl TreeMask {
    /// A tree of `depth` (`[L]`) and `ancestors` (`[L, L]`) written after `base` cached
    /// positions.
    pub(crate) fn new(depth: Array, ancestors: Array, base: usize) -> Self {
        let l = depth.shape()[0];
        let base = base as i32;
        let plain = ops::concatenate(&[ops::full([l, base], true), ancestors.clone()], 1)
            .reshape([1, 1, l, base + l]);
        let positions = &depth + base;
        Self {
            depth,
            ancestors,
            plain: (base, plain, positions),
        }
    }

    /// The positions of the new entries after `at` cached ones.
    fn positions(&self, at: i32) -> Array {
        match at == self.plain.0 {
            true => self.plain.2.clone(),
            false => &self.depth + at,
        }
    }

    /// The mask of `L` queries over `s` keys, the last `L` the new ones: the earlier keys
    /// within `window` of each query's position, then the ancestors.
    fn mask(&self, at: i32, s: i32, window: Option<i32>) -> Array {
        let l = self.depth.shape()[0];
        let cached = s - l;
        if window.is_none() && cached == self.plain.0 {
            return self.plain.1.clone();
        }
        let (keep, ancestors) = match window {
            None => (ops::full([l, cached], true), self.ancestors.clone()),
            Some(w) => {
                let query = self.positions(at).reshape([l, 1]);
                let key = ops::arange(at - cached, at, 1).reshape([1, cached]);
                let near = (&self.depth.reshape([l, 1]) - &self.depth.reshape([1, l])).less(w);
                (
                    (&query - &key).less(w),
                    ops::logical_and(&self.ancestors, &near),
                )
            }
        };
        ops::concatenate(&[keep, ancestors], 1).reshape([1, 1, l, s])
    }
}

/// mlx-lm's KV cache quantization (`kv_bits`, `kv_group_size`, `quantized_kv_start`): once an
/// attention layer's cache holds `start` positions, its keys and values are quantized
/// (affine, `bits` per value, a scale and a bias per `group_size` values), and so is every
/// later write. Sliding-window layers and sinks are supported (mlx-lm refuses them).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvQuant {
    /// Bits per value (2, 3, 4, 5, 6 or 8).
    pub bits: i32,
    /// Values per scale and bias (32, 64 or 128); head dimensions must be multiples of it.
    pub group_size: i32,
    /// Cached positions from which a layer's cache is quantized (mlx-lm's 5000).
    pub start: usize,
    /// Rotates each head's keys by the orthonormal Hadamard transform before quantizing them
    /// (and the queries to match: `(Hq)·(Hk) = q·k`), which spreads the keys' outlier
    /// features over the head and lowers the error of 3- and 4-bit caches; values, whose
    /// outliers are per position, are quantized as they are. Head sizes `m · 2^k` (`m` in
    /// 1, 12, 20, 28). Not in mlx-lm's format: prompt caches with rotated layers are not
    /// saved.
    pub rotate: bool,
}

impl Default for KvQuant {
    fn default() -> Self {
        Self {
            bits: 8,
            group_size: 64,
            start: 5000,
            rotate: false,
        }
    }
}

impl KvQuant {
    fn quant(self) -> nuvec::Quant {
        nuvec::Quant::affine(self.group_size, self.bits)
    }

    /// `a`'s heads (its last axis) rotated, if this quantization rotates (the transform is
    /// its own inverse).
    pub(crate) fn rotated(self, a: &Array) -> Array {
        match self.rotate {
            true => ops::hadamard_transform(a, None),
            false => a.clone(),
        }
    }

    /// Keys quantized as this quantization stores them (rotated if it rotates): codes,
    /// scales and biases.
    fn encode(self, a: &Array) -> [Array; 3] {
        let q = self.rotated(a).quantize(self.quant());
        [q.weight, q.scales, q.biases.expect("affine")]
    }

    /// Values quantized (never rotated).
    fn encode_values(self, a: &Array) -> [Array; 3] {
        let q = a.quantize(self.quant());
        [q.weight, q.scales, q.biases.expect("affine")]
    }

    pub(crate) fn validate(self) -> Result<()> {
        if !matches!(self.bits, 2..=6 | 8) || !matches!(self.group_size, 32 | 64 | 128) {
            return Err(nuvec::Error::InvalidArgument(format!(
                "KV quantization takes 2–6 or 8 bits and groups of 32, 64 or 128, not {} bits \
                 in groups of {}",
                self.bits, self.group_size
            )));
        }
        Ok(())
    }

    /// [`validate`](Self::validate) for heads of `dims` features.
    pub(crate) fn validate_heads(self, dims: [i32; 2]) -> Result<()> {
        if dims.iter().any(|d| d % self.group_size != 0) {
            return Err(nuvec::Error::InvalidArgument(format!(
                "head dimensions {} and {} are not multiples of the KV quantization's group \
                 size {}",
                dims[0], dims[1], self.group_size
            )));
        }
        let hadamard = |d: i32| {
            [1, 12, 20, 28]
                .iter()
                .any(|&m| d % m == 0 && (d / m).count_ones() == 1)
        };
        if self.rotate && !dims.into_iter().all(hadamard) {
            return Err(nuvec::Error::InvalidArgument(format!(
                "rotated KV quantization: head dimensions {} and {} have no Hadamard transform \
                 (m · 2^k, m in 1, 12, 20, 28)",
                dims[0], dims[1]
            )));
        }
        Ok(())
    }
}

/// An attention layer's cached keys and values as attention reads them.
#[derive(Debug, Clone)]
pub(crate) enum Kv {
    Dense(Array, Array),
    /// Codes, scales and biases of the keys, then of the values.
    Quantized([Array; 3], [Array; 3], KvQuant),
}

impl From<(Array, Array)> for Kv {
    fn from((k, v): (Array, Array)) -> Self {
        Self::Dense(k, v)
    }
}

impl Kv {
    /// The keys and values, unless they are quantized.
    fn floats(&self) -> Option<(Array, Array)> {
        match self {
            Self::Dense(k, v) => Some((k.clone(), v.clone())),
            Self::Quantized(..) => None,
        }
    }

    /// The queries `q` in the keys' basis (quantized caches can hold rotated ones) and the
    /// keys and values in `q`'s dtype.
    fn dense(&self, q: &Array) -> (Array, Array, Array) {
        match self {
            Self::Dense(k, v) => (q.clone(), k.clone(), v.clone()),
            Self::Quantized(k, v, quant) => {
                let dense = |t: &[Array; 3]| {
                    let [w, s, b] = t.clone();
                    nuvec::Quantized::affine(w, s, b, quant.group_size, quant.bits)
                        .dequantize(q.dtype())
                };
                (quant.rotated(q), dense(k), dense(v))
            }
        }
    }
}

/// Positions added to a cache's capacity at a time, at least.
const CACHE_STEP: i32 = 256;

/// The capacity of a cache that has to hold `n` positions: whole steps of 256, or of up to an
/// eighth of `n`, so that a long cache is seldom copied.
pub(crate) const fn roomy(n: usize) -> usize {
    let eighth = match (n / 8).checked_ilog2() {
        Some(log) => 1 << log,
        None => 1,
    };
    let least = CACHE_STEP as usize;
    n.next_multiple_of(if eighth > least { eighth } else { least })
}

/// Positions a sliding-window cache keeps beyond its window, for [`KvCache::trim`].
const WINDOW_SLACK: i32 = 256;

impl KvCache {
    /// An empty cache for a layer attending to a sliding window of `window` keys.
    pub(crate) fn windowed(window: i32) -> Self {
        Self {
            window: Some(window),
            ..Self::default()
        }
    }

    /// Positions cached.
    pub fn offset(&self) -> usize {
        usize::try_from(self.offset).unwrap_or_default()
    }

    /// Writes `keys` and `values` (`[B, kv_heads, L, head_dim]`) after the cached positions,
    /// the keys normalised by `norm` (if any) and rotated as they are written, and returns
    /// all cached positions.
    #[track_caller]
    fn update(&mut self, rope: &Rope, norm: Option<&RmsNorm>, keys: &Array, values: &Array) -> Kv {
        let (prev, start) = (self.offset, self.start);
        let l = values.shape().get(2).copied().unwrap_or_default();
        let end = prev + l;
        if let Some(tree) = &self.tree {
            // Rotated at their depths, then written as unrotated entries.
            let rotated = rope.norm_rope_tree(keys, norm, &tree.positions(prev));
            let tree = self.tree.take();
            let kv = self.update(&Rope::identity(), None, &rotated, values);
            self.tree = tree;
            return kv;
        }
        if self.uncached {
            self.offset = end;
            return Kv::Dense(rope.norm_rope(keys, norm, prev, None), values.clone());
        }
        // mlx-lm quantizes after the forward in which the cache reaches `start` positions:
        // here, before the next write.
        if let Some(q) = self.auto
            && self.quant.is_none()
            && prev > 0
            && usize::try_from(prev).is_ok_and(|p| p >= q.start)
        {
            self.convert(q);
        }
        if let Some(quant) = self.quant {
            return self.update_quantized(quant, &rope.norm_rope(keys, norm, prev, None), values);
        }
        let fits = self
            .keys
            .as_ref()
            .is_some_and(|k| end - start <= k.shape()[2]);
        // A window keeps the last `W − 1` positions (what the next queries read) and the slack.
        let keep = self.keep();
        let excess = keep.is_some_and(|keep| prev - start > keep + 2 * CACHE_STEP);
        let (k, v) = if fits && !excess {
            // Each write takes the cache's only handle, so it is done in place.
            let all = self.values.take().expect("allocated with the keys");
            let at = prev - start..end - start;
            let k = if start == 0 {
                rope.norm_rope(keys, norm, prev, self.keys.take().as_ref())
            } else {
                let rotated = rope.norm_rope(keys, norm, prev, None);
                let cached = self.keys.take().expect("allocated with the values");
                cached.at((.., .., at.clone())).set(&rotated)
            };
            (k, all.at((.., .., at)).set(values))
        } else {
            let (from, pad) = self.growth(l);
            let keys = rope.norm_rope(keys, norm, prev, None);
            let kept = (from - start, prev - start);
            let k = grow(self.keys.take(), kept, &keys, pad);
            self.start = from;
            (k, grow(self.values.take(), kept, values, pad))
        };
        self.offset = end;
        self.keys = Some(k.clone());
        self.values = Some(v.clone());
        let view = self.view(prev, end);
        Kv::Dense(view(&k), view(&v))
    }

    /// Whether keys and values are kept as they are, so that
    /// [`fast::attention_step`] can write them.
    fn is_plain(&self) -> bool {
        self.quant.is_none() && self.auto.is_none() && self.tree.is_none() && !self.uncached
    }

    /// The keys and values, with room for one more position, and the positions that one's
    /// query attends, in the buffers. `like` has the shape of a position (`[_, kv_heads, 1,
    /// D]`). [`put_step`](Self::put_step) gives them back.
    fn take_for_step(&mut self, like: &Array) -> ([Array; 2], std::ops::RangeInclusive<usize>) {
        let (prev, start) = (self.offset, self.start);
        let old = [self.keys.take(), self.values.take()];
        let fits = matches!(&old, [Some(k), Some(_)] if prev - start < k.shape()[2]);
        let excess = self
            .keep()
            .is_some_and(|keep| prev - start > keep + 2 * CACHE_STEP);
        let kv = if fits && !excess {
            old.map(|a| a.expect("allocated together"))
        } else {
            let (from, pad) = self.growth(1);
            let mut shape = like.shape().to_vec();
            shape[0] = 1;
            let next = ops::broadcast_to(&ops::zeros((), like.dtype()), shape);
            self.start = from;
            old.map(|a| grow(a, (from - start, prev - start), &next, pad))
        };
        (kv, self.span(prev))
    }

    /// Where the buffers hold the positions that the query at `at` attends.
    fn span(&self, at: i32) -> std::ops::RangeInclusive<usize> {
        let first = self
            .window
            .map_or(self.start, |w| (at - (w - 1)).max(self.start));
        let place = |p: i32| usize::try_from(p - self.start).unwrap_or_default();
        place(first)..=place(at)
    }

    /// The keys and values of [`take_for_step`](Self::take_for_step), the step written.
    fn put_step(&mut self, [k, v]: [Array; 2]) {
        (self.keys, self.values) = (Some(k), Some(v));
        self.offset += 1;
    }

    /// The keys and values as they are, and the positions the last step attended.
    fn last_step(&self) -> ([Array; 2], std::ops::RangeInclusive<usize>) {
        let held = |a: &Option<Array>| a.clone().expect("a step was cached");
        let kv = [held(&self.keys), held(&self.values)];
        (kv, self.span(self.offset - 1))
    }

    /// What the last step attended to.
    fn last(&self) -> Kv {
        let view = self.view(self.offset - 1, self.offset);
        let quantized = self
            .quant
            .zip(self.qkeys.as_ref())
            .zip(self.qvalues.as_ref());
        match (quantized, &self.keys, &self.values) {
            (Some(((quant, k), v)), ..) => {
                Kv::Quantized(k.each_ref().map(&view), v.each_ref().map(&view), quant)
            }
            (None, Some(k), Some(v)) => Kv::Dense(view(k), view(v)),
            _ => unreachable!("a step was cached"),
        }
    }

    /// [`update`](Self::update) of a quantized cache: the rotated keys and the values
    /// quantized, then written as the dense ones.
    #[track_caller]
    fn update_quantized(&mut self, quant: KvQuant, keys: &Array, values: &Array) -> Kv {
        let (prev, start) = (self.offset, self.start);
        let l = values.shape().get(2).copied().unwrap_or_default();
        let end = prev + l;
        let new = [quant.encode(keys), quant.encode_values(values)];
        let fits = self
            .qkeys
            .as_ref()
            .is_some_and(|k| end - start <= k[0].shape()[2]);
        let excess = self
            .keep()
            .is_some_and(|keep| prev - start > keep + 2 * CACHE_STEP);
        let old = [self.qkeys.take(), self.qvalues.take()];
        let [k, v] = if fits && !excess {
            // Each write takes the cache's only handle, so it is done in place.
            let at = prev - start..end - start;
            let [ok, ov] = old.map(|o| o.expect("allocated together"));
            let [[k0, k1, k2], [v0, v1, v2]] = [ok, ov];
            let set =
                |a: Array, side: usize, i: usize| a.at((.., .., at.clone())).set(&new[side][i]);
            [
                [set(k0, 0, 0), set(k1, 0, 1), set(k2, 0, 2)],
                [set(v0, 1, 0), set(v1, 1, 1), set(v2, 1, 2)],
            ]
        } else {
            let (from, pad) = self.growth(l);
            let kept = (from - start, prev - start);
            self.start = from;
            std::array::from_fn(|side| {
                std::array::from_fn(|i| {
                    let old = old[side].as_ref().map(|o| o[i].clone());
                    grow(old, kept, &new[side][i], pad)
                })
            })
        };
        self.offset = end;
        self.qkeys = Some(k.clone());
        self.qvalues = Some(v.clone());
        let view = self.view(prev, end);
        Kv::Quantized(k.each_ref().map(&view), v.each_ref().map(&view), quant)
    }

    /// The positions a sliding-window cache keeps: the last `W − 1` (what the next queries
    /// read) and the slack.
    fn keep(&self) -> Option<i32> {
        self.window.map(|w| w - 1 + WINDOW_SLACK)
    }

    /// Makes the next growth leave room for a prompt of `l` more positions and the token after
    /// it, so that a prompt read in chunks allocates once.
    pub(crate) fn expect(&mut self, l: usize) {
        let end = self.offset + i32::try_from(l + 1).unwrap_or(0);
        self.expected = self.expected.max(end);
    }

    /// Where a growth of `l` positions starts and the zeros after them. Grown by whole steps
    /// ([`roomy`]), written in one concatenation: the kept positions, the new ones, then
    /// zeros up to the step (no copy of the grown cache to update it). A window drops what no
    /// later query reads and keeps a step of room, so it compacts once per step.
    fn growth(&self, l: i32) -> (i32, i32) {
        let (prev, start) = (self.offset, self.start);
        let keep = self.keep();
        let from = keep.map_or(start, |keep| (prev - keep).max(start));
        let n = prev - from + l;
        if keep.is_some() {
            return (
                from,
                (n + CACHE_STEP - 1) / CACHE_STEP * CACHE_STEP - n + CACHE_STEP,
            );
        }
        let all = n.max(self.expected - from);
        // Short requests on CUDA do without the zeros of a whole step.
        if all < CACHE_STEP && nuvec::default_stream().device.backend() == "cuda" {
            return (from, (all.max(32) as u32).next_power_of_two() as i32 - n);
        }
        (from, roomy(all as usize) as i32 - n)
    }

    /// The view attention reads after a write of positions `prev..end`: the last `W − 1 + L`
    /// positions (all of them without a window).
    fn view(&self, prev: i32, end: i32) -> impl Fn(&Array) -> Array + use<> {
        let first = self
            .window
            .map_or(self.start, |w| (prev - (w - 1)).max(self.start));
        let (from, to) = (first - self.start, end - self.start);
        move |a: &Array| between(a, from, to)
    }

    /// Quantizes this attention layer's keys and values now (mlx-lm's
    /// `KVCache.to_quantized`) and every later write. Gated DeltaNet layers are left as
    /// they are.
    pub fn to_quantized(&mut self, quant: KvQuant) -> Result<()> {
        quant.validate()?;
        if let (Some(k), Some(v)) = (&self.keys, &self.values) {
            quant.validate_heads([k.shape()[3], v.shape()[3]])?;
        }
        self.convert(quant);
        Ok(())
    }

    /// Quantizes this attention layer's cache once it holds `quant.start` positions, as
    /// mlx-lm's generation does with `kv_bits` (after the forward that reaches them).
    pub fn quantize_at(&mut self, quant: KvQuant) -> Result<()> {
        quant.validate()?;
        self.auto = Some(quant);
        Ok(())
    }

    fn convert(&mut self, quant: KvQuant) {
        if self.quant.is_some() || self.conv.is_some() || self.recurrent.is_some() {
            return;
        }
        if let (Some(k), Some(v)) = (self.keys.take(), self.values.take()) {
            self.qkeys = Some(quant.encode(&k));
            self.qvalues = Some(quant.encode_values(&v));
        }
        self.quant = Some(quant);
    }

    /// Whether the keys and values are quantized ([`to_quantized`](Self::to_quantized)).
    pub fn is_quantized(&self) -> bool {
        self.quant.is_some()
    }

    /// The bytes of the cached arrays.
    pub fn nbytes(&self) -> usize {
        self.state().iter().map(Array::nbytes).sum()
    }

    /// Makes recurrent and convolution layers (Gated DeltaNet, Mamba-2, short convolutions)
    /// keep the state after every position of the following forwards, so that
    /// [`trim`](Self::trim) can roll them back. It costs writing each position's state (and
    /// Mamba-2 runs its one-step update per position, as plain decoding does); speculative
    /// decoding turns it on for verification only. Attention layers ignore it.
    pub fn keep_steps(&mut self, on: bool) {
        self.keep_steps = on;
        if !on {
            self.steps = None;
            if let Some(n) = &mut self.ngram {
                n.forget_steps();
            }
        }
    }

    /// Makes the next forward verify a draft tree (or not, with `None`): its positions by
    /// depth, its attention to ancestors. Attention layers only.
    pub(crate) fn set_tree(&mut self, tree: Option<TreeMask>) {
        self.tree = tree;
    }

    /// The entries of the tree positions `path` (indices into the `L` positions written
    /// after `base` cached ones; `path[0] == 0`, the root), gathered from each buffer, for
    /// [`keep_path`](Self::keep_path); none if the path is the first `path.len()` positions.
    /// Evaluate them before `keep_path`, so it writes in place.
    pub(crate) fn path_rows(&self, base: usize, path: &[usize]) -> Result<Vec<Array>> {
        let invalid = |m: String| nuvec::Error::InvalidArgument(m);
        if self.conv.is_some() || self.recurrent.is_some() {
            return Err(invalid("draft trees need attention layers".into()));
        }
        let written = self.offset() - base;
        if path.iter().any(|&p| p >= written) {
            return Err(invalid(format!(
                "a path of {path:?} over {written} positions"
            )));
        }
        if path.iter().enumerate().all(|(j, &p)| p == j) {
            return Ok(Vec::new());
        }
        let at = base as i32 - self.start;
        let moved: Vec<i32> = path.iter().map(|&p| at + p as i32).collect();
        let index = Array::from_slice(&moved, [path.len() as i32]);
        let buffers = [&self.keys, &self.values].into_iter().flatten();
        let quantized = [&self.qkeys, &self.qvalues].into_iter().flatten().flatten();
        Ok(buffers
            .chain(quantized)
            .map(|a| ops::take(a, &index, 2))
            .collect())
    }

    /// Keeps the tree positions `path` as positions `base..base + path.len()`, in order,
    /// writing `rows` ([`path_rows`](Self::path_rows)), and forgets the others.
    pub(crate) fn keep_path(&mut self, base: usize, path: &[usize], rows: Vec<Array>) {
        let at = base as i32 - self.start;
        let n = path.len() as i32;
        let mut rows = rows.into_iter();
        let mut write = |a: Array| match rows.next() {
            // The cache's only handle: written in place.
            Some(r) => a.at((.., .., at..at + n)).set(&r),
            None => a,
        };
        for a in [&mut self.keys, &mut self.values] {
            *a = a.take().map(&mut write);
        }
        for t in [&mut self.qkeys, &mut self.qvalues] {
            *t = t.take().map(|t| t.map(&mut write));
        }
        self.offset = base as i32 + n;
    }

    /// Forgets the last `n` positions (rejected speculative tokens): later writes overwrite
    /// them. A Gated DeltaNet layer rolls back to the state after the position before them,
    /// which needs the last forward to have kept its steps ([`keep_steps`](Self::keep_steps))
    /// and `n` to be less than that forward's length.
    pub fn trim(&mut self, n: usize) -> Result<()> {
        let invalid = |msg: String| nuvec::Error::InvalidArgument(msg);
        if self.conv.is_some() || self.recurrent.is_some() {
            if n == 0 {
                return Ok(());
            }
            let Some((states, input)) = self.steps.take() else {
                return Err(invalid(
                    "a recurrent or convolution layer rolls back only after a forward that \
                     kept its steps (KvCache::keep_steps)"
                        .into(),
                ));
            };
            // The convolution's window: the input holds it before the forward's positions.
            let window = self.conv.as_ref().map_or(0, |c| c.shape()[1]);
            let t = input.shape()[1] - window;
            let Some(kept) = i32::try_from(n).ok().filter(|&n| n < t).map(|n| t - n) else {
                return Err(invalid(format!(
                    "cannot roll back {n} of the last forward's {t} positions"
                )));
            };
            if let Some(states) = states {
                self.recurrent = Some(states.i((.., kept - 1)));
            }
            // The last `kernel − 1` inputs before the rejected positions (a copy: the view
            // would keep the whole input alive).
            self.conv = Some(input.i((.., kept..kept + window)).multiply(1.0));
            if let Some(n) = &mut self.ngram {
                n.keep(kept);
            }
            self.offset -= t - kept;
            return Ok(());
        }
        let Some(n) = i32::try_from(n).ok().filter(|&n| n <= self.offset) else {
            return Err(invalid(format!(
                "cannot trim {n} of {} cached positions",
                self.offset
            )));
        };
        // A window's next queries read the `W − 1` positions before the new offset.
        if let Some(w) = self.window
            && self.start > 0
            && self.offset - n - (w - 1) < self.start
        {
            return Err(invalid(format!(
                "cannot trim {n} positions: a sliding-window cache keeps {WINDOW_SLACK} \
                 beyond its window ({} cached from position {})",
                self.offset - self.start,
                self.start
            )));
        }
        self.offset -= n;
        if let Some(index) = &mut self.index {
            index.trim(self.offset);
        }
        Ok(())
    }

    /// The cached keys and values of an attention layer, `[B, kv_heads, offset − start,
    /// head_dim]` (views of positions [`start`](Self::start)`..offset`), if any.
    pub(crate) fn keys_values(&self) -> Option<(Array, Array)> {
        let n = self.offset - self.start;
        match (&self.keys, &self.values) {
            (Some(k), Some(v)) => Some((positions(k, n), positions(v, n))),
            _ => None,
        }
    }

    /// The quantized keys and values (codes, scales, biases each) of positions
    /// [`start`](Self::start)`..offset`, and their quantization, if quantized.
    pub(crate) fn quantized_keys_values(&self) -> Option<([Array; 3], [Array; 3], KvQuant)> {
        let n = self.offset - self.start;
        let view = |t: &[Array; 3]| t.each_ref().map(|a| positions(a, n));
        Some((
            view(self.qkeys.as_ref()?),
            view(self.qvalues.as_ref()?),
            self.quant?,
        ))
    }

    /// Sequence `i` of a batched cache, in arrays of its own. Kept steps, Qwen 4's index and
    /// n-grams are not carried.
    pub(crate) fn row(&self, i: usize) -> KvCache {
        let own = |a: &Array| row(a, i).copy();
        let row = |a: &Option<Array>| a.as_ref().map(own);
        KvCache {
            keys: row(&self.keys),
            values: row(&self.values),
            window: self.window,
            start: self.start,
            conv: row(&self.conv),
            recurrent: row(&self.recurrent),
            offset: self.offset,
            expected: self.expected,
            keep_steps: false,
            steps: None,
            uncached: self.uncached,
            qkeys: self.qkeys.as_ref().map(|t| t.each_ref().map(own)),
            qvalues: self.qvalues.as_ref().map(|t| t.each_ref().map(own)),
            quant: self.quant,
            auto: self.auto,
            tree: None,
            index: None,
            ngram: None,
        }
    }

    /// The cache of `rows` sequences that all begin with this one's. Kept steps, Qwen 4's
    /// index and n-grams are not carried.
    pub(crate) fn repeated(&self, rows: usize) -> KvCache {
        let all = |a: &Array| {
            let mut shape = a.shape().to_vec();
            shape[0] = rows as i32;
            ops::broadcast_to(a, shape)
        };
        let each = |a: &Option<Array>| a.as_ref().map(all);
        KvCache {
            keys: each(&self.keys),
            values: each(&self.values),
            conv: each(&self.conv),
            recurrent: each(&self.recurrent),
            qkeys: self.qkeys.as_ref().map(|t| t.each_ref().map(all)),
            qvalues: self.qvalues.as_ref().map(|t| t.each_ref().map(all)),
            steps: None,
            tree: None,
            index: None,
            ngram: None,
            ..self.clone()
        }
    }

    /// Keeps no keys and values from now on: the next forward is the only one.
    pub(crate) fn forget(&mut self) {
        self.uncached = true;
    }

    /// Whether [`trim`](Self::trim) can go back to the state after `at` positions.
    pub(crate) fn reaches(&self, at: usize) -> bool {
        let at = i32::try_from(at).unwrap_or(i32::MAX);
        if at >= self.offset || self.state().is_empty() {
            return true;
        }
        if self.conv.is_some() || self.recurrent.is_some() {
            // The states a verification kept.
            let window = self.conv.as_ref().map_or(0, |c| c.shape()[1]);
            return self
                .steps
                .as_ref()
                .is_some_and(|(_, input)| self.offset - at < input.shape()[1] - window);
        }
        if self.ngram.is_some() {
            return false;
        }
        match self.window {
            Some(w) => self.start == 0 || at - (w - 1) >= self.start,
            None => true,
        }
    }

    /// What it takes to come back to this position from a later one, if trimming does not
    /// always do: handles to the arrays, no copies.
    pub(crate) fn saved(&self) -> Option<KvCache> {
        let replaced = self.conv.is_some() || self.recurrent.is_some();
        if replaced || self.window.is_some() && !self.state().is_empty() {
            return Some(KvCache {
                steps: None,
                tree: None,
                ..self.clone()
            });
        }
        self.ngram.as_ref().map(|ngram| KvCache {
            ngram: Some(ngram.clone()),
            offset: self.offset,
            ..KvCache::default()
        })
    }

    /// [`saved`](Self::saved) of a layer whose next step replaces its state (a window's next
    /// step can be cut off).
    pub(crate) fn replaced(&self) -> Option<KvCache> {
        match self.window {
            Some(_) => None,
            None => self.saved(),
        }
    }

    /// Goes back to where `saved` was taken.
    pub(crate) fn restore(&mut self, saved: &KvCache) -> Result<()> {
        if saved.ngram.is_some() && saved.conv.is_none() && saved.recurrent.is_none() {
            self.ngram = None;
            self.trim(self.offset().saturating_sub(saved.offset()))?;
            self.ngram.clone_from(&saved.ngram);
            return Ok(());
        }
        *self = saved.clone();
        Ok(())
    }

    /// The rows from position `at` on, as arrays of their own: keys and values, or quantized
    /// the three parts of each.
    pub(crate) fn rows_from(&self, at: usize) -> Vec<Array> {
        let from = at as i32 - self.start;
        let to = self.offset - self.start;
        self.buffers()
            .iter()
            .map(|a| between(a, from, to).multiply(1))
            .collect()
    }

    /// Refuses `rows` ([`rows_from`](Self::rows_from)) of another layout.
    pub(crate) fn takes(&self, rows: &[Array], quant: Option<KvQuant>) -> Result<()> {
        let old = self.buffers();
        let layout = |a: &Array| {
            let s = a.shape();
            (s.len() == 4).then(|| (s[0], s[1], s[3], a.dtype()))
        };
        let coding = |q: Option<KvQuant>| q.map(|q| (q.bits, q.group_size, q.rotate));
        let l = rows.first().filter(|r| r.ndim() == 4).map(|r| r.shape()[2]);
        let fits = l.is_some_and(|l| rows.iter().all(|r| r.shape().get(2) == Some(&l)))
            && rows.len() == if quant.is_some() { 6 } else { 2 }
            && match old.is_empty() {
                true => self.offset == 0 && rows.iter().all(|r| layout(r).is_some()),
                false => {
                    coding(self.quant) == coding(quant)
                        && old.iter().map(layout).eq(rows.iter().map(layout))
                }
            };
        match fits {
            true => Ok(()),
            false => Err(nuvec::Error::InvalidArgument(
                "the rows do not fit this cache".into(),
            )),
        }
    }

    /// Writes `rows` after the cached positions, into the room that is there or into larger
    /// buffers, and says whether there was room. Only for rows it [`takes`](Self::takes).
    pub(crate) fn append_rows(&mut self, rows: &[Array], quant: Option<KvQuant>) -> bool {
        let l = rows[0].shape()[2];
        let old = self.buffers();
        // The handles in `old` are the only ones, so that writes are done in place.
        (self.keys, self.values) = (None, None);
        (self.qkeys, self.qvalues) = (None, None);
        let at = self.offset - self.start..self.offset - self.start + l;
        let fits = old.first().is_some_and(|a| at.end <= a.shape()[2]);
        let (from, pad) = match fits {
            true => (self.start, 0),
            false => self.growth(l),
        };
        let kept = (from - self.start, at.start);
        let mut old = old.into_iter();
        let mut next = rows.iter().map(|new| match old.next() {
            Some(old) if fits => old.at((.., .., at.clone())).set(new),
            old => grow(old, kept, new, pad),
        });
        let mut next = || next.next().expect("as many as rows");
        if quant.is_some() {
            self.qkeys = Some(std::array::from_fn(|_| next()));
            self.qvalues = Some(std::array::from_fn(|_| next()));
            self.quant = quant;
        } else {
            (self.keys, self.values) = (Some(next()), Some(next()));
        }
        self.start = from;
        self.offset += l;
        fits
    }

    /// The buffers of keys and values, or of the three parts of each.
    fn buffers(&self) -> Vec<Array> {
        let dense = [&self.keys, &self.values].into_iter().flatten();
        let quantized = [&self.qkeys, &self.qvalues].into_iter().flatten().flatten();
        dense.chain(quantized).cloned().collect()
    }

    /// Drops the room past the cached positions and what the arrays share with others. `held`
    /// are the arrays (by id) that a checkpoint keeps anyway.
    pub(crate) fn shrink(&mut self, held: &std::collections::HashSet<usize>) {
        self.expected = 0;
        let n = self.offset - self.start;
        let kept = |a: &Array| held.contains(&nuvec::graph::id(a));
        let cut = |a: Array| match a.shape()[2] > n && !kept(&a) {
            true => positions(&a, n).multiply(1),
            false => a,
        };
        for a in [&mut self.keys, &mut self.values] {
            *a = a.take().map(cut);
        }
        for t in [&mut self.qkeys, &mut self.qvalues] {
            *t = t.take().map(|t| t.map(cut));
        }
        // A step with others leaves these as rows of one array for all.
        for a in [&mut self.conv, &mut self.recurrent] {
            *a = a.take().map(|a| match kept(&a) {
                true => a,
                false => a.copy(),
            });
        }
    }

    /// An empty cache for the same layer.
    pub(crate) fn emptied(&self) -> Self {
        Self {
            window: self.window,
            auto: self.auto,
            quant: self.quant.filter(|_| self.auto.is_none()),
            ..Self::default()
        }
    }

    /// Whether it holds more than rows (Qwen 4's index of the keys).
    pub(crate) fn indexed(&self) -> bool {
        self.index.is_some()
    }

    /// The quantization of the cached keys and values.
    pub(crate) fn quantization(&self) -> Option<KvQuant> {
        self.quant
    }

    /// The states of a verification's positions, kept to go back to
    /// ([`keep_steps`](Self::keep_steps)).
    pub(crate) fn kept_steps(&self) -> impl Iterator<Item = Array> + '_ {
        let own = self
            .steps
            .iter()
            .flat_map(|(states, input)| states.iter().chain(std::iter::once(input)));
        own.chain(self.ngram.iter().flat_map(qwen4::NgramState::steps))
            .cloned()
    }

    /// The most positions the buffers have room for while `tokens` more are read, `step` at a
    /// time.
    pub(crate) fn most_rows(&self, tokens: usize, step: usize) -> usize {
        // The same cache without its arrays.
        let mut next = Self {
            window: self.window,
            start: self.start,
            offset: self.offset,
            expected: self.expected,
            ..Self::default()
        };
        next.expect(tokens);
        let mut room = self.buffers().first().map_or(0, |a| a.shape()[2]);
        let mut most = room;
        // Without a window the first growth makes room for all.
        let step = match self.window {
            Some(_) => step.clamp(1, tokens.max(1)),
            None => tokens.max(1),
        };
        for at in (0..tokens).step_by(step) {
            let l = step.min(tokens - at) as i32;
            let held = next.offset - next.start;
            let excess = next.keep().is_some_and(|k| held > k + 2 * CACHE_STEP);
            if held + l > room || excess {
                let (from, pad) = next.growth(l);
                next.start = from;
                room = next.offset - from + l + pad;
                most = most.max(room);
            }
            next.offset += l;
        }
        most as usize
    }

    /// Makes room for `l` more positions and the token after them, and says whether that
    /// replaced the buffers. `position` gives the keys and values of one position, for a cache
    /// that has none yet. Layers with a window replace their buffers as they read, and recurrent
    /// layers their states: nothing to prepare.
    pub(crate) fn reserve(
        &mut self,
        l: usize,
        position: impl FnOnce() -> Option<[Array; 2]>,
    ) -> bool {
        let replaced = self.conv.is_some() || self.recurrent.is_some();
        if self.window.is_some() || self.uncached || replaced {
            return false;
        }
        self.expect(l);
        let mut old = self.buffers();
        let room = old.first().map_or(0, |a| a.shape()[2]);
        if self.expected - self.start <= room {
            return false;
        }
        let quantized = self.quant.is_some();
        if old.is_empty() {
            let Some([k, v]) = position() else {
                return false;
            };
            old = match self.quant {
                Some(q) => [q.encode(&k), q.encode_values(&v)].concat(),
                None => vec![k, v],
            };
        }
        let (from, pad) = self.growth(1);
        let kept = (from - self.start, self.offset - self.start);
        let mut grown = old.into_iter().map(|a| {
            let mut shape = a.shape().to_vec();
            shape[2] = 1;
            let next = ops::broadcast_to(&ops::zeros((), a.dtype()), shape);
            grow(Some(a), kept, &next, pad)
        });
        let mut next = || grown.next().expect("as many as buffers");
        if quantized {
            self.qkeys = Some(std::array::from_fn(|_| next()));
            self.qvalues = Some(std::array::from_fn(|_| next()));
        } else {
            (self.keys, self.values) = (Some(next()), Some(next()));
        }
        self.start = from;
        true
    }

    /// The cached arrays (to evaluate them).
    pub fn state(&self) -> Vec<Array> {
        [&self.keys, &self.values, &self.conv, &self.recurrent]
            .into_iter()
            .flatten()
            .chain(self.qkeys.iter().flatten())
            .chain(self.qvalues.iter().flatten())
            .chain(self.index.iter().flat_map(qwen4::BlockKeys::state))
            .chain(self.ngram.iter().flat_map(qwen4::NgramState::state))
            .cloned()
            .collect()
    }

    /// Makes the state's evaluation evaluate `dep` first (a pipeline stage's send, so that
    /// evaluating the caches, as prefill does, also sends).
    pub(crate) fn attach(&mut self, dep: &Array) {
        for a in [
            &mut self.keys,
            &mut self.values,
            &mut self.conv,
            &mut self.recurrent,
        ]
        .into_iter()
        .flatten()
        .chain(self.qkeys.iter_mut().flatten())
        .chain(self.qvalues.iter_mut().flatten())
        {
            *a = nuvec::ops::depends(a, std::slice::from_ref(dep));
        }
    }
}

/// The first `n` positions (axis 2) of a cache array, as a view.
#[track_caller]
fn positions(a: &Array, n: i32) -> Array {
    if a.shape().get(2) == Some(&n) {
        return a.clone();
    }
    a.i((.., .., ..n))
}

/// Positions `from..to` (axis 2) of a cache array, as a view.
#[track_caller]
fn between(a: &Array, from: i32, to: i32) -> Array {
    if from == 0 {
        return positions(a, to);
    }
    a.i((.., .., from..to))
}

/// `old`'s positions `kept.0..kept.1` (axis 2), then `new`, then `pad` positions of zeros,
/// in one concatenation.
#[track_caller]
fn grow(old: Option<Array>, kept: (i32, i32), new: &Array, pad: i32) -> Array {
    let mut parts = Vec::with_capacity(3);
    if let Some(old) = old
        && kept.1 > kept.0
    {
        parts.push(between(&old, kept.0, kept.1));
    }
    parts.push(new.clone());
    if pad > 0 {
        let mut shape = new.shape().to_vec();
        if let Some(d) = shape.get_mut(2) {
            *d = pad;
        }
        // A broadcast zero: the concatenation writes the zeros on the stream's device, as
        // mlx-lm's lazy `mx.zeros`.
        parts.push(ops::broadcast_to(&ops::zeros((), new.dtype()), shape));
    }
    ops::concatenate(&parts, 2)
}

#[derive(Debug, Clone, Module)]
struct Attention {
    q_proj: Projection,
    /// `None` in KV-shared layers (Gemma 4), which read another layer's keys and values.
    k_proj: Option<Projection>,
    /// `None` also with K = V (Gemma 4's full layers: the keys' projection is the values').
    v_proj: Option<Projection>,
    /// `o_proj`, or LFM2's `out_proj` (transparent).
    #[tree(rename = "")]
    o_proj: OutProj,
    q_norm: Option<RmsNorm>,
    k_norm: Option<RmsNorm>,
    /// LFM2's names for the query and key norms.
    q_layernorm: Option<RmsNorm>,
    k_layernorm: Option<RmsNorm>,
    #[tree(skip)]
    heads: i32,
    #[tree(skip)]
    kv_heads: i32,
    #[tree(skip)]
    scale: f32,
    rope: Rope,
    /// The query projection also yields a gate of the output (`o · sigmoid(gate)`).
    #[tree(skip)]
    gate: bool,
    /// Learned attention sinks, one logit per query head (gpt-oss).
    sinks: Option<Param>,
    /// A sliding window of this many keys.
    #[tree(skip)]
    window: Option<i32>,
    /// The RoPE scaling's input scale (YaRN's mscale; 1 otherwise), folded into the
    /// attention scale.
    #[tree(skip)]
    mscale: f32,
    /// The values' RMS normalisation without a weight (Gemma 4's `v_norm`), its epsilon.
    #[tree(skip)]
    v_norm: Option<f32>,
    /// The scores' tanh soft cap (Gemma 2).
    #[tree(skip)]
    softcap: Option<f32>,
    /// The rotated queries' factor by position (Ministral 3).
    #[tree(skip)]
    position_scale: Option<PositionScale>,
    /// Picks the keys each query reads (Qwen 4).
    indexer: Option<Box<qwen4::Indexer>>,
}

/// The attention's output projection, under the family's name.
#[derive(Debug, Clone, Module)]
pub(crate) enum OutProj {
    #[tree(rename = "o_proj")]
    O(Projection),
    #[tree(rename = "out_proj")]
    Out(Projection),
}

impl OutProj {
    pub(crate) fn get(&self) -> &Projection {
        match self {
            Self::O(p) | Self::Out(p) => p,
        }
    }
}

/// The position of each sequence of a joint step as an array, shared by the layers: they are
/// all at the same ones, and the array reaches the GPU once.
#[derive(Default)]
struct Positions(Vec<i32>, Option<Array>);

impl Positions {
    #[track_caller]
    fn at(&mut self, positions: Vec<i32>) -> &Array {
        if self.0 != positions {
            (self.0, self.1) = (positions, None);
        }
        self.1
            .get_or_insert_with(|| Array::from_slice(&self.0, [self.0.len() as i32]))
    }
}

impl Attention {
    /// The query and key norms, under either name.
    fn qk_norms(&self) -> [Option<&RmsNorm>; 2] {
        [
            self.q_norm.as_ref().or(self.q_layernorm.as_ref()),
            self.k_norm.as_ref().or(self.k_layernorm.as_ref()),
        ]
    }

    /// The norms the rotation of `dtype` queries and keys applies: none where
    /// [`Attention::input_scale`] has applied them.
    fn rotation_norms(&self, dtype: DType) -> [Option<&RmsNorm>; 2] {
        match self.explicit_mscale(dtype) {
            true => [None; 2],
            false => self.qk_norms(),
        }
    }

    fn new(b: &Builder<'_>, path: &str, c: &Config, window: Option<usize>) -> Result<Self> {
        let (d, hd) = (c.hidden_size, c.head_dim);
        let (q, kv) = (c.num_attention_heads * hd, c.num_key_value_heads * hd);
        let p = |name: &str| format!("{path}.{name}");
        let norm = || c.qk_norm.then(|| Builder::norm(hd, c.rms_norm_eps));
        let gate = c.attn_output_gate;
        let rope = Rope::new(c.rope_dims, c)?;
        // mlx-lm multiplies the rotated features of q and k by the scaling's mscale (YaRN):
        // the scores scale by mscale², folded into the attention scale (both rotations stay
        // one fused kernel each).
        let mscale = rope.rope.mscale();
        if mscale != 1.0 && c.rope_dims != hd {
            return Err(nuvec::Error::InvalidArgument(format!(
                "{path}: a RoPE scaling with an input scale over {} of {hd} features is not \
                 supported",
                c.rope_dims
            )));
        }
        Ok(Self {
            q_proj: b.projection(&p("q_proj"), d, q * (1 + usize::from(gate)), c.qkv_bias)?,
            k_proj: Some(b.projection(&p("k_proj"), d, kv, c.qkv_bias)?),
            v_proj: Some(b.projection(&p("v_proj"), d, kv, c.qkv_bias)?),
            o_proj: match c.lfm2 {
                Some(_) => OutProj::Out(b.projection(&p("out_proj"), q, d, c.o_bias)?),
                None => OutProj::O(b.projection(&p("o_proj"), q, d, c.o_bias)?),
            },
            q_norm: norm().filter(|_| c.lfm2.is_none()),
            k_norm: norm().filter(|_| c.lfm2.is_none()),
            q_layernorm: norm().filter(|_| c.lfm2.is_some()),
            k_layernorm: norm().filter(|_| c.lfm2.is_some()),
            heads: int(path, c.num_attention_heads)?,
            kv_heads: int(path, c.num_key_value_heads)?,
            // Granite 4's attention scale is its `attention_multiplier`.
            scale: c
                .granite
                .map_or((hd as f32).powf(-0.5), |g| g.attention_multiplier),
            mscale,
            rope,
            gate,
            sinks: c
                .attention_sinks
                .then(|| param(&[c.num_attention_heads], DType::F32)),
            window: window.map(|w| int(path, w)).transpose()?,
            v_norm: None,
            softcap: None,
            position_scale: c.position_scale,
            indexer: c
                .qwen4
                .as_ref()
                .map(|q| qwen4::Indexer::new(b, &p("indexer"), c, q.index).map(Box::new))
                .transpose()?,
        })
    }

    /// The key projection (layers that project keys).
    fn k_proj(&self) -> &Projection {
        self.k_proj.as_ref().expect("a layer with its own keys")
    }

    /// Whether the mscale is applied to q and k explicitly (mlx-lm's multiply, rounded per
    /// element in half precision) rather than folded into the attention scale (float32:
    /// the same up to rounding, without the two multiplications).
    fn explicit_mscale(&self, dtype: DType) -> bool {
        self.mscale != 1.0 && dtype != DType::F32
    }

    /// `x` (queries or keys before the rotation) normalised by `norm` and times the mscale,
    /// where it is explicit. Elsewhere `x`: its norm runs with the rotation
    /// ([`Attention::rotation_norms`]).
    #[track_caller]
    fn input_scale(&self, x: Array, norm: Option<&RmsNorm>) -> Array {
        match self.explicit_mscale(x.dtype()) {
            true => match norm {
                Some(n) => fast::rms_norm(&x, Some(n.weight.value()), n.eps),
                None => x,
            }
            .multiply(self.mscale),
            false => x,
        }
    }

    /// The attention scale for activations of `dtype` (with the folded mscale²).
    fn scale(&self, dtype: DType) -> f32 {
        match self.mscale == 1.0 || self.explicit_mscale(dtype) {
            true => self.scale,
            false => self.scale * self.mscale * self.mscale,
        }
    }

    /// The attention options: the layer's window (causal) and sinks.
    fn options<'a>(&'a self, mask: AttentionMask<'a>) -> fast::AttentionOptions<'a> {
        let options = match self.window {
            Some(w) => fast::AttentionOptions::causal().window(w),
            None => mask.into(),
        };
        options.sinks(self.sinks.as_ref().map(Param::value))
    }

    /// The queries `[B, L, H, D]` and, with an output gate, the gate `[B, L, H·D]` (each
    /// head's projection is its query, then its gate).
    #[track_caller]
    fn query(&self, x: &Array, [b, l]: [i32; 2]) -> (Array, Option<Array>) {
        let q = self.q_proj.forward(x).reshape([b, l, self.heads, -1]);
        if !self.gate {
            return (q, None);
        }
        let [q, g] = q.split_n::<2>(-1);
        (q, Some(g.reshape([b, l, -1])))
    }

    /// The attention output `o` (`[B, H, L, D]`) through the output projection, gated.
    #[track_caller]
    fn output(&self, o: &Array, gate: Option<Array>, [b, l]: [i32; 2]) -> Array {
        let o = o.transpose(HEADS_FIRST).reshape([b, l, -1]);
        match gate {
            Some(g) => self.o_proj.get().forward(&o.multiply(g.sigmoid())),
            None => self.o_proj.get().forward(&o),
        }
    }

    /// The rotated queries `q` (`[B, H, L, D]`) from position `at` (or a draft `tree`'s
    /// positions) times their position factor. Nothing is computed where it is 1, and one
    /// multiplication by a scalar where it is the same for every query.
    #[track_caller]
    fn scale_positions(&self, q: Array, at: i32, tree: Option<&TreeMask>) -> Array {
        let Some(s) = self.position_scale else {
            return q;
        };
        let l = q.shape().get(2).copied().unwrap_or_default();
        let (first, last) = (at.max(0) as usize, (at + l).max(1) as usize - 1);
        if last < s.positions {
            return q;
        }
        if first / s.positions == last / s.positions {
            return q.multiply(s.at(first));
        }
        // A tree's positions are depths below its length.
        let positions = tree.map_or_else(|| ops::arange(at, at + l, 1), |t| t.positions(at));
        let step = positions
            .floor_divide(s.positions as i32)
            .astype(DType::F32);
        let factor = (step + 1.0).log() * s.beta + 1.0;
        &q * factor.astype(q.dtype()).reshape([l, 1])
    }

    #[track_caller]
    fn forward(&self, x: &Array, mask: AttentionMask<'_>, cache: &mut KvCache) -> Array {
        self.forward_kv(x, mask, cache, None).0
    }

    /// [`Attention::forward`], also giving the keys and values attended to; a KV-shared
    /// layer attends to `shared` (another layer's, with the position of its first query)
    /// and leaves its own cache's arrays empty (its offset advances).
    #[track_caller]
    fn forward_kv(
        &self,
        x: &Array,
        mask: AttentionMask<'_>,
        cache: &mut KvCache,
        shared: Option<(&Kv, i32)>,
    ) -> (Array, Kv) {
        let [b, l, _] = x.shape_n::<3>().unwrap_or_default();
        let (q, gate) = self.query(x, [b, l]);
        let q = q.transpose(HEADS_FIRST);
        let own = || self.keys_values(x, [b, l]);
        let (o, kv) = self.attend((x, q, &own), mask, cache, shared);
        (self.output(&o, gate, [b, l]), kv)
    }

    /// The keys and values of `x`, `[B, kv_heads, L, D]`, not rotated.
    #[track_caller]
    fn keys_values(&self, x: &Array, [b, l]: [i32; 2]) -> (Array, Array) {
        let heads = [b, l, self.kv_heads, -1];
        let k = self
            .k_proj()
            .forward(x)
            .reshape(heads)
            .transpose(HEADS_FIRST);
        let v = match &self.v_proj {
            Some(v) => v.forward(x).reshape(heads).transpose(HEADS_FIRST),
            None => k.clone(),
        };
        let v = match self.v_norm {
            Some(eps) => fast::rms_norm(&v, None, eps),
            None => v,
        };
        (self.input_scale(k, self.qk_norms()[1]), v)
    }

    /// [`Attention::forward`] for one token of each of several sequences, `[B, 1, D]`: the
    /// projections run for all of them, and so does the attention where
    /// [`fast::attention_step`] covers it. A KV-shared layer (`shared`) gets the caches of the
    /// layer it shares, which hold the step already.
    #[track_caller]
    fn forward_together(
        &self,
        x: &Array,
        caches: &mut [&mut KvCache],
        positions: &mut Positions,
        shared: bool,
    ) -> Array {
        let size = [caches.len() as i32, 1];
        let (q, gate) = self.query(x, size);
        let q = q.transpose(HEADS_FIRST);
        let own = (!shared).then(|| self.keys_values(x, size));
        let plain = self.softcap.is_none()
            && self.indexer.is_none()
            && self.position_scale.is_none()
            && !self.rope.identity
            // The shared kernel has the bits of attention alone up to heads of 256.
            && (q.shape()[3] <= 256 || !nuvec::row_exact());
        if plain && caches.iter().all(|c| c.is_plain()) {
            let ahead = i32::from(shared);
            let positions = positions.at(caches.iter().map(|c| c.offset - ahead).collect());
            let [qn, kn] = self.rotation_norms(q.dtype());
            let rotated = |x: &Array, norm| self.rope.norm_rope_at(x, norm, positions);
            let q = rotated(&self.input_scale(q, self.qk_norms()[0]), qn);
            let new = own.map(|(k, v)| (rotated(&k, kn), v));
            let (held, spans): (Vec<_>, Vec<_>) = caches
                .iter_mut()
                .map(|c| match &new {
                    Some((k, _)) => c.take_for_step(k),
                    None => c.last_step(),
                })
                .unzip();
            let sinks = self.sinks.as_ref().map(Param::value);
            let scale = self.scale(q.dtype());
            let kv = new.as_ref().map(|(k, v)| [k, v]);
            let (rows, written) = fast::attention_step(&q, kv, held, &spans, scale, sinks);
            if new.is_some() {
                for (cache, kv) in caches.iter_mut().zip(written) {
                    cache.put_step(kv);
                }
            }
            return self.output(&rows, gate, size);
        }
        let rows = each(caches, |i, cache| {
            let q = row(&q, i);
            match &own {
                Some((k, v)) => {
                    let own = || (row(k, i), row(v, i));
                    self.attend((&row(x, i), q, &own), AttentionMask::None, cache, None)
                }
                None => {
                    let (kv, at) = (cache.last(), cache.offset - 1);
                    let own = || unreachable!("shared");
                    let (none, cache) = (AttentionMask::None, &mut KvCache::default());
                    self.attend((&row(x, i), q, &own), none, cache, Some((&kv, at)))
                }
            }
            .0
        });
        self.output(&rows, gate, size)
    }

    /// The attention of the queries `q` (`[B, H, L, D]`, not rotated) of `x` before the output
    /// projection. `own` projects the layer's keys and values, unless they are `shared`.
    #[track_caller]
    fn attend(
        &self,
        (x, q, own): (&Array, Array, &dyn Fn() -> (Array, Array)),
        mask: AttentionMask<'_>,
        cache: &mut KvCache,
        shared: Option<(&Kv, i32)>,
    ) -> (Array, Kv) {
        let l = q.shape().get(2).copied().unwrap_or_default();
        let at = shared.map_or(cache.offset, |(_, at)| at);
        // The query and key (written into the cache) normalised and rotated in one kernel.
        let norms = self.rotation_norms(q.dtype());
        let q = self.input_scale(q, self.qk_norms()[0]);
        let tree = cache.tree.clone();
        let q = match &tree {
            Some(t) => self.rope.norm_rope_tree(&q, norms[0], &t.positions(at)),
            None => self.rope.norm_rope(&q, norms[0], at, None),
        };
        let q = self.scale_positions(q, at, tree.as_ref());
        let kv = match shared {
            Some((kv, _)) => {
                cache.offset += l;
                kv.clone()
            }
            None => {
                let (k, v) = own();
                cache.update(&self.rope, norms[1], &k, &v)
            }
        };
        let scale = self.scale(q.dtype());
        if let Some(indexer) = &self.indexer {
            let o = indexer.attend(x, (&q, &kv, scale), mask, (at, cache));
            return (o, kv);
        }
        // A tree's mask holds the window.
        let keys = match &kv {
            Kv::Dense(k, _) => k.shape()[2],
            Kv::Quantized(k, ..) => k[0].shape()[2],
        };
        let tree = tree.map(|t| t.mask(at, keys, self.window));
        let (mask, window) = match &tree {
            Some(m) => (AttentionMask::Array(m), None),
            None => (mask, self.window),
        };
        if let Some(cap) = self.softcap {
            let (q, k, v) = kv.dense(&q);
            let o = softcapped_attention(&q, (&k, &v), (scale, cap), mask, window);
            return (o, kv);
        }
        let o = match &kv {
            Kv::Dense(k, v) => {
                let options = match &tree {
                    Some(_) => fast::AttentionOptions::from(mask)
                        .sinks(self.sinks.as_ref().map(Param::value)),
                    None => self.options(mask),
                };
                fast::scaled_dot_product_attention(&q, k, v, scale, &options)
            }
            Kv::Quantized(k, v, quant) => {
                let sinks = self.sinks.as_ref().map(Param::value);
                let layer = (self.kv_heads, window, sinks);
                // Rotated keys: `(Hq)·(Hk) = q·k`.
                let q = quant.rotated(&q);
                quantized_attention(&q, (k, v, *quant), scale, mask, layer)
            }
        };
        (o, kv)
    }
}

/// Attention over quantized keys and values (`[B, kv_heads, S, ·]` triples): mlx-lm's
/// `quantized_scaled_dot_product_attention` (scaled queries, `quantized_matmul` with
/// the keys, the mask, a precise softmax, `quantized_matmul` with the values), with the
/// layer's window and sinks, which mlx-lm refuses. Outside row-exact mode one query row runs
/// [`nuvec::fast::quantized_attention`], and several the fused attention over the
/// dequantized cache.
#[track_caller]
fn quantized_attention(
    q: &Array,
    (k, v, quant): (&[Array; 3], &[Array; 3], KvQuant),
    scale: f32,
    mask: AttentionMask<'_>,
    (kv_heads, window, sinks): (i32, Option<i32>, Option<&Array>),
) -> Array {
    let (l, s) = (
        q.shape().get(2).copied().unwrap_or_default(),
        k[0].shape()[2],
    );
    // One query row without a mask array: `fast::quantized_attention` (its kernel, or the
    // composition where the kernel does not apply), over the window's keys. Row-exact
    // decoding keeps the composition, whose rows equal a verification's.
    if l == 1 && !matches!(mask, AttentionMask::Array(_)) && !nuvec::row_exact() {
        let from = window.map_or(0, |w| (s - w).max(0));
        let side = |t: &[Array; 3]| {
            let [w, sc, bi] = t.each_ref().map(|a| a.i((.., .., from..)));
            nuvec::Quantized::affine(w, sc, bi, quant.group_size, quant.bits)
        };
        return nuvec::fast::quantized_attention(q, &side(k), &side(v), scale, sinks);
    }
    // Several query rows (prompts, verification): the cache dequantized and the fused
    // attention, so no score matrix is materialized. Row-exact keeps mlx-lm's composition
    // (its bits; verified rows equal decoded rows).
    if !nuvec::row_exact() {
        let dense = |t: &[Array; 3]| {
            let [w, sc, bi] = t.clone();
            nuvec::Quantized::affine(w, sc, bi, quant.group_size, quant.bits).dequantize(q.dtype())
        };
        let options = match (mask, window) {
            (AttentionMask::Array(_), _) | (_, None) => fast::AttentionOptions::from(mask),
            (_, Some(w)) => fast::AttentionOptions::causal().window(w),
        };
        return fast::scaled_dot_product_attention(
            q,
            &dense(k),
            &dense(v),
            scale,
            &options.sinks(sinks),
        );
    }
    quantized_attention_composed(q, (k, v, quant), scale, mask, (kv_heads, window, sinks))
}

/// mlx-lm's `quantized_scaled_dot_product_attention` (its bits), with windows and sinks.
#[track_caller]
fn quantized_attention_composed(
    q: &Array,
    (k, v, quant): (&[Array; 3], &[Array; 3], KvQuant),
    scale: f32,
    mask: AttentionMask<'_>,
    (kv_heads, window, sinks): (i32, Option<i32>, Option<&Array>),
) -> Array {
    let [b, hq, l, d] = q.shape_n::<4>().unwrap_or_default();
    let hkv = kv_heads;
    let rep = hq / hkv;
    let q = (q * scale).reshape([b, hkv, rep, l, d]);
    let weights = |t: &[Array; 3]| {
        let [w, sc, bi] = t.each_ref().map(|a| a.expand_dims(-3));
        nuvec::Quantized::affine(w, sc, bi, quant.group_size, quant.bits)
    };
    let scores = q.quantized_matmul(&weights(k), true);
    attention_probs(scores, mask, window, sinks)
        .quantized_matmul(&weights(v), false)
        .reshape([b, hq, l, -1])
}

/// Attention whose scaled scores pass a tanh soft cap before the softmax (Gemma 2), composed
/// as in mlx-lm: `q` is `[B, H, L, D]`, `k` and `v` `[B, kv_heads, S, D]`.
#[track_caller]
fn softcapped_attention(
    q: &Array,
    (k, v): (&Array, &Array),
    (scale, cap): (f32, f32),
    mask: AttentionMask<'_>,
    window: Option<i32>,
) -> Array {
    let [b, hq, l, d] = q.shape_n::<4>().unwrap_or_default();
    let hkv = k.shape().get(1).copied().unwrap_or(1);
    let q = (q * scale).reshape([b, hkv, hq / hkv.max(1), l, d]);
    let scores = q.matmul(&k.expand_dims(2).swapaxes(-1, -2));
    let scores = nuvec_nn::logit_softcap(&scores, cap);
    attention_probs(scores, mask, window, None)
        .matmul(&v.expand_dims(2))
        .reshape([b, hq, l, -1])
}

/// The precise softmax of `scores` (`[B, kv_heads, repeats, L, S]`) under `mask`, a layer's
/// `window` and learned `sinks`.
#[track_caller]
fn attention_probs(
    mut scores: Array,
    mask: AttentionMask<'_>,
    window: Option<i32>,
    sinks: Option<&Array>,
) -> Array {
    let [b, hkv, rep, l, s] = scores.shape_n::<5>().unwrap_or_default();
    let lowest = |dtype: DType| match dtype {
        DType::F16 => -65504.0,
        DType::BF16 => -3.389_531_389_251_535e38,
        _ => f64::from(f32::MIN),
    };
    // Query `i` is position `S − L + i` of the keys: causal and window masks.
    let causal = (l > 1 && (window.is_some() || matches!(mask, AttentionMask::Causal)))
        || window.is_some_and(|w| s > w);
    if causal {
        let qi = ops::arange(s - l, s, 1).reshape([l, 1]);
        let ki = ops::arange(0, s, 1).reshape([1, s]);
        let mut keep = qi.greater_equal(&ki);
        if let Some(w) = window {
            keep = ops::logical_and(&keep, (&qi - &ki).less(w));
        }
        scores = ops::where_(&keep, &scores, lowest(scores.dtype()));
    } else if let AttentionMask::Array(m) = mask {
        let m = match m.ndim() {
            4 if m.shape()[1] == 1 => m.expand_dims(2),
            4 => m.reshape([m.shape()[0], hkv, rep, m.shape()[2], m.shape()[3]]),
            _ => m.clone(),
        };
        scores = match m.dtype() {
            DType::Bool => ops::where_(&m, &scores, lowest(scores.dtype())),
            _ => &scores + &m,
        };
    }
    match sinks {
        Some(sinks) => {
            let column = sinks.astype(scores.dtype()).reshape([1, hkv, rep, 1, 1]);
            let column = ops::broadcast_to(&column, [b, hkv, rep, l, 1]);
            let p = ops::softmax_precise(&ops::concatenate(&[scores, column], -1), -1);
            p.i((.., .., .., .., ..s))
        }
        None => ops::softmax_precise(&scores, -1),
    }
}

/// `silu(z) · n` (or `sigmoid(z) · n`) in float32, rounded to `n`'s dtype, uncompiled.
#[track_caller]
fn gated_norm_graph(n: &Array, z: &Array, sigmoid: bool) -> Array {
    let (nf, zf) = (n.astype(DType::F32), z.astype(DType::F32));
    let gate = match sigmoid {
        true => zf.sigmoid(),
        false => silu(&zf),
    };
    gate.multiply(&nf).astype(n.dtype())
}

/// The gated RMS normalisation of Gated DeltaNet's output (mlx-lm's
/// `Qwen3NextRMSNormGated` with its compiled `precise_swiglu`): `silu(z) · rms_norm(x)`, in
/// float32.
#[track_caller]
fn gated_norm(x: &Array, z: &Array, norm: &RmsNorm, sigmoid: bool) -> Array {
    fn compiled(sigmoid: bool) -> Compiled2 {
        Box::new(nuvec_compile::compile(move |(n, z): &(Array, Array)| {
            gated_norm_graph(n, z, sigmoid)
        }))
    }
    static SILU: LazyLock<Compiled2> = LazyLock::new(|| compiled(false));
    static SIGMOID: LazyLock<Compiled2> = LazyLock::new(|| compiled(true));
    let n = norm.forward(x);
    let gate = if sigmoid { &SIGMOID } else { &SILU };
    gate(&(n.clone(), z.clone())).unwrap_or_else(|_| gated_norm_graph(&n, z, sigmoid))
}

/// `exp(−exp(A_log) · softplus(a + dt_bias))` in float32, uncompiled.
#[track_caller]
fn decay_graph(a: &Array, dt_bias: &Array, a_log: &Array) -> Array {
    let rate = a_log.astype(DType::F32).exp();
    rate.negative()
        .multiply(nuvec_nn::softplus(&a.add(dt_bias)))
        .exp()
}

/// Gated DeltaNet's per-head decay, `exp(−exp(A_log) · softplus(a + dt_bias))` in float32
/// (mlx-lm's compiled `compute_g`).
#[track_caller]
fn decay(a: &Array, dt_bias: &Array, a_log: &Array) -> Array {
    static DECAY: LazyLock<Compiled3> = LazyLock::new(|| {
        Box::new(nuvec_compile::compile(
            |(a, dt, log): &(Array, Array, Array)| decay_graph(a, dt, log),
        ))
    });
    DECAY(&(a.clone(), dt_bias.clone(), a_log.clone()))
        .unwrap_or_else(|_| decay_graph(a, dt_bias, a_log))
}

/// Gated DeltaNet's head counts and sizes and its convolution's kernel, as dimensions.
#[derive(Debug, Clone, Copy, nuvec::Static)]
struct DeltaSizes {
    hk: i32,
    hv: i32,
    dk: i32,
    dv: i32,
    kernel: i32,
}

/// A Gated DeltaNet layer (mlx-lm's `qwen3_5.GatedDeltaNet`): a causal depthwise
/// convolution over the query, key and value projections, then the gated delta rule
/// ([`nuvec::fast::gated_delta`]) with per-head decays and write strengths, and a gated
/// normalisation of the output.
#[derive(Debug, Clone, Module)]
struct GatedDeltaNet {
    in_proj_qkv: Projection,
    in_proj_z: Projection,
    in_proj_b: Projection,
    in_proj_a: Projection,
    /// The depthwise convolution's weights, `[channels, kernel, 1]`.
    #[tree(rename = "conv1d.weight")]
    conv1d: Param,
    dt_bias: Param,
    #[tree(rename = "A_log")]
    a_log: Param,
    norm: RmsNorm,
    out_proj: Projection,
    #[tree(skip)]
    sizes: DeltaSizes,
    /// The output gate is a sigmoid (Qwen 4), not SiLU.
    #[tree(skip)]
    sigmoid_gate: bool,
}

impl GatedDeltaNet {
    fn new(b: &Builder<'_>, path: &str, c: &Config, sizes: LinearAttention) -> Result<Self> {
        let d = c.hidden_size;
        let key_dim = sizes.key_heads * sizes.key_head_dim;
        let value_dim = sizes.value_heads * sizes.value_head_dim;
        let conv_dim = 2 * key_dim + value_dim;
        let p = |name: &str| format!("{path}.{name}");
        let hv = sizes.value_heads;
        Ok(Self {
            in_proj_qkv: b.projection(&p("in_proj_qkv"), d, conv_dim, false)?,
            in_proj_z: b.projection(&p("in_proj_z"), d, value_dim, false)?,
            in_proj_b: b.projection(&p("in_proj_b"), d, hv, false)?,
            in_proj_a: b.projection(&p("in_proj_a"), d, hv, false)?,
            conv1d: param(&[conv_dim, sizes.conv_kernel, 1], DType::F32),
            dt_bias: param(&[hv], DType::F32),
            a_log: param(&[hv], DType::F32),
            norm: Builder::norm(sizes.value_head_dim, c.rms_norm_eps),
            out_proj: b.projection(&p("out_proj"), value_dim, d, false)?,
            sizes: DeltaSizes {
                hk: int(path, sizes.key_heads)?,
                hv: int(path, hv)?,
                dk: int(path, sizes.key_head_dim)?,
                dv: int(path, sizes.value_head_dim)?,
                kernel: int(path, sizes.conv_kernel)?,
            },
            sigmoid_gate: c.qwen4.as_ref().is_some_and(|q| q.sigmoid_gate),
        })
    }

    /// The convolution's output split into queries, keys and values (`[B, L, H, D]`),
    /// normalised as mlx-lm's `normalize_qk`, unit queries and keys with the 1/sqrt(Dk)
    /// scale in the query.
    #[track_caller]
    fn qkv(&self, conv: &Array, [b, l]: [i32; 2]) -> [Array; 3] {
        let DeltaSizes { hk, hv, dk, dv, .. } = self.sizes;
        let parts = conv.split_at(&[hk * dk, 2 * hk * dk], -1);
        let [q, k, v]: [Array; 3] = parts.try_into().expect("three parts");
        let inv = (dk as f32).powf(-0.5);
        let eps = 1e-6 * inv * inv;
        let q =
            fast::rms_norm(&q.reshape([b, l, hk, dk]), None, eps).multiply(f64::from(inv * inv));
        let k = fast::rms_norm(&k.reshape([b, l, hk, dk]), None, eps).multiply(f64::from(inv));
        [q, k, v.reshape([b, l, hv, dv])]
    }

    /// The gated normalisation of the delta rule's output, through the output projection.
    #[track_caller]
    fn output(&self, out: &Array, z: &Array, [b, l]: [i32; 2]) -> Array {
        let DeltaSizes { hv, dv, .. } = self.sizes;
        let out = gated_norm(
            out,
            &z.reshape([b, l, hv, dv]),
            &self.norm,
            self.sigmoid_gate,
        );
        self.out_proj.forward(&out.reshape([b, l, -1]))
    }

    #[track_caller]
    fn forward(&self, x: &Array, cache: &mut KvCache) -> Array {
        let [b, l, _] = x.shape_n::<3>().unwrap_or_default();
        let z = self.in_proj_z.forward(x);
        let out = self.recur(self.inputs(x), cache);
        self.output(&out, &z, [b, l])
    }

    /// The convolution's input (queries, keys and values joined), and each head's decay and
    /// write strength (mlx-lm's `compute_g`, in float32).
    #[track_caller]
    fn inputs(&self, x: &Array) -> [Array; 3] {
        let qkv = self.in_proj_qkv.forward(x);
        let (beta, a) = (self.in_proj_b.forward(x), self.in_proj_a.forward(x));
        [qkv, decay(&a, &self.dt_bias, &self.a_log), beta.sigmoid()]
    }

    /// The convolution and the delta rule over [`inputs`](Self::inputs), from and to `cache`.
    #[track_caller]
    fn recur(&self, [qkv, g, beta]: [Array; 3], cache: &mut KvCache) -> Array {
        let DeltaSizes {
            hv, dv, dk, kernel, ..
        } = self.sizes;
        let [b, l, channels] = qkv.shape_n::<3>().unwrap_or_default();
        // The causal convolution sees the previous step's last `kernel - 1` inputs.
        let state = match cache.conv.take() {
            Some(c) => c,
            None => ops::zeros([b, kernel - 1, channels], qkv.dtype()),
        };
        let input = cache
            .keep_steps
            .then(|| ops::concatenate(&[state.clone(), qkv.clone()], 1));
        let (conv, kept) = fast::causal_conv1d(&qkv, &self.conv1d, &state, true);
        cache.conv = Some(kept);
        let [q, k, v] = self.qkv(&conv, [b, l]);
        let state = match cache.recurrent.take() {
            Some(s) => s,
            None => ops::zeros([b, hv, dv, dk], DType::F32),
        };
        cache.offset += l;
        if let Some(input) = input {
            let (out, states) = fast::gated_delta_steps(&q, &k, &v, &g, &beta, &state);
            cache.recurrent = Some(states.i((.., l - 1)));
            cache.steps = Some((Some(states), input));
            return out;
        }
        let (out, state) = fast::gated_delta(&q, &k, &v, &g, &beta, &state);
        cache.recurrent = Some(state);
        out
    }
}

/// The causal depthwise convolution of a recurrent mixer over `input` (`[B, L, C]`), with
/// the previous step's last `kernel − 1` inputs from `cache` (zeros at first); keeps the
/// last `kernel − 1` inputs for the next step and returns the convolution's input
/// (`[B, kernel − 1 + L, C]`).
#[track_caller]
fn conv_input(cache: &mut KvCache, input: &Array, kernel: i32) -> Array {
    let [b, l, channels] = input.shape_n::<3>().unwrap_or_default();
    let state = match cache.conv.take() {
        Some(c) => c,
        None => ops::zeros([b, kernel - 1, channels], input.dtype()),
    };
    let input = ops::concatenate(&[state, input.clone()], 1);
    let kept = input.i((.., l..l + kernel - 1));
    // After a prompt, a copy: the view would keep the whole input alive.
    cache.conv = Some(if l > 1 { kept.multiply(1.0) } else { kept });
    input
}

/// A depthwise convolution (`weight` `[C, K, 1]`) with an optional bias, as MLX's `Conv1d`.
#[track_caller]
fn depthwise(input: &Array, weight: &Array, bias: Option<&Param>) -> Array {
    let channels = weight.shape().first().copied().unwrap_or_default();
    let y = input.conv1d(weight, 1, 0, 1, channels);
    match bias {
        Some(b) => y.add(b.value()),
        None => y,
    }
}

/// Granite 4's Mamba-2 mixer (mlx-lm's `GraniteMoeHybridMamba2Mixer`): one projection into
/// the gate, the convolution's input and `dt`; a causal depthwise convolution and SiLU;
/// Mamba-2's SSM ([`fast::ssm_scan`] for a prompt or without a state, [`fast::ssm_update`]
/// for one token); the gated RMS norm (`rms_norm(silu(gate) · y)`); the output projection.
#[derive(Debug, Clone, Module)]
struct Mamba2 {
    in_proj: Projection,
    conv1d: Conv1d,
    dt_bias: Param,
    #[tree(rename = "A_log")]
    a_log: Param,
    #[tree(rename = "D")]
    d: Param,
    norm: RmsNorm,
    out_proj: Projection,
    #[tree(skip)]
    sizes: MambaSizes,
}

/// A depthwise convolution's parameters (`weight` `[C, K, 1]`, optional `bias`).
#[derive(Debug, Clone, Module)]
struct Conv1d {
    weight: Param,
    bias: Option<Param>,
}

/// Mamba-2's sizes as dimensions, and `dt`'s clip range.
#[derive(Debug, Clone, Copy, nuvec::Static)]
struct MambaSizes {
    heads: i32,
    head_dim: i32,
    state: i32,
    groups: i32,
    kernel: i32,
    /// `time_step_limit`'s bounds as bits (hashed exactly).
    limit: (u32, u32),
}

impl Mamba2 {
    fn new(b: &Builder<'_>, path: &str, c: &Config) -> Result<Self> {
        let m = c
            .granite
            .ok_or_else(|| nuvec::Error::InvalidArgument(format!("{path}: no Mamba settings")))?
            .mamba;
        let inner = m.heads * m.head_dim;
        let conv_dim = inner + 2 * m.groups * m.state;
        let p = |name: &str| format!("{path}.{name}");
        Ok(Self {
            in_proj: b.projection(
                &p("in_proj"),
                c.hidden_size,
                inner + conv_dim + m.heads,
                m.proj_bias,
            )?,
            conv1d: Conv1d {
                weight: param(&[conv_dim, m.conv_kernel, 1], DType::F32),
                bias: m.conv_bias.then(|| param(&[conv_dim], DType::F32)),
            },
            dt_bias: param(&[m.heads], DType::F32),
            a_log: param(&[m.heads], DType::F32),
            d: param(&[m.heads], DType::F32),
            norm: Builder::norm(inner, c.rms_norm_eps),
            out_proj: b.projection(&p("out_proj"), inner, c.hidden_size, m.proj_bias)?,
            sizes: MambaSizes {
                heads: int(path, m.heads)?,
                head_dim: int(path, m.head_dim)?,
                state: int(path, m.state)?,
                groups: int(path, m.groups)?,
                kernel: int(path, m.conv_kernel)?,
                limit: (m.time_step_limit.0.to_bits(), m.time_step_limit.1.to_bits()),
            },
        })
    }

    #[track_caller]
    fn forward(&self, x: &Array, cache: &mut KvCache) -> Array {
        let MambaSizes {
            heads,
            head_dim,
            state,
            groups,
            kernel,
            limit,
        } = self.sizes;
        let [b, l, _] = x.shape_n::<3>().unwrap_or_default();
        let inner = heads * head_dim;
        let projected = self.in_proj.forward(x);
        let conv_dim = inner + 2 * groups * state;
        let parts = projected.split_at(&[inner, inner + conv_dim], -1);
        let [gate, conv, dt]: [Array; 3] = parts.try_into().expect("three parts");
        let input = conv_input(cache, &conv, kernel);
        let conv = silu(&depthwise(
            &input,
            self.conv1d.weight.value(),
            self.conv1d.bias.as_ref(),
        ));
        let kept_input = cache.keep_steps.then(|| input.clone());
        let parts = conv.split_at(&[inner, inner + groups * state], -1);
        let [h, bm, cm]: [Array; 3] = parts.try_into().expect("three parts");
        let h = h.reshape([b, l, heads, head_dim]);
        let bm = bm.reshape([b, l, groups, state]);
        let cm = cm.reshape([b, l, groups, state]);
        // mlx-lm's `compute_dt`: `clip(softplus(dt + dt_bias))` in float32.
        let (lo, hi) = (f32::from_bits(limit.0), f32::from_bits(limit.1));
        let dt = nuvec_nn::softplus(&dt.astype(DType::F32).add(self.dt_bias.value()))
            .maximum(f64::from(lo))
            .minimum(f64::from(hi));
        let d = self.d.value().astype(h.dtype());
        let a_log = self.a_log.value();
        let (y, next) = match (cache.recurrent.take(), kept_input) {
            // Verification keeping its steps: plain decoding's one-step update per position
            // (so each position has decoding's bits), every state kept for a rollback.
            (Some(mut s), Some(input)) => {
                let (mut ys, mut states) = (Vec::new(), Vec::new());
                for t in 0..l {
                    let at = |a: &Array| a.i((.., t..t + 1));
                    let (y, next) =
                        fast::ssm_update(&at(&h), a_log, &at(&bm), &at(&cm), &d, &at(&dt), &s);
                    ys.push(y);
                    states.push(next.expand_dims(1));
                    s = next;
                }
                cache.steps = Some((Some(ops::concatenate(&states, 1)), input));
                (ops::concatenate(&ys, 1), s)
            }
            (Some(s), None) if l == 1 => fast::ssm_update(&h, a_log, &bm, &cm, &d, &dt, &s),
            (s, _) => fast::ssm_scan(&h, a_log, &bm, &cm, &d, &dt, s.as_ref()),
        };
        cache.recurrent = Some(next);
        cache.offset += l;
        let y = swiglu(&gate, &y.reshape([b, l, inner]));
        let y = fast::rms_norm(&y, Some(self.norm.weight.value()), self.norm.eps);
        self.out_proj.forward(&y)
    }
}

/// LFM2's gated short convolution (mlx-lm's `ShortConv`): one projection into `B`, `C` and
/// `x`; a causal depthwise convolution of `B · x`; `C ·` the convolution; the output
/// projection.
#[derive(Debug, Clone, Module)]
struct ShortConv {
    conv: Conv1d,
    in_proj: Projection,
    out_proj: Projection,
    #[tree(skip)]
    kernel: i32,
}

impl ShortConv {
    fn new(b: &Builder<'_>, path: &str, c: &Config) -> Result<Self> {
        let l = c
            .lfm2
            .ok_or_else(|| nuvec::Error::InvalidArgument(format!("{path}: no LFM2 settings")))?;
        let d = c.hidden_size;
        let p = |name: &str| format!("{path}.{name}");
        Ok(Self {
            conv: Conv1d {
                weight: param(&[d, l.conv_kernel, 1], DType::F32),
                bias: l.conv_bias.then(|| param(&[d], DType::F32)),
            },
            in_proj: b.projection(&p("in_proj"), d, 3 * d, l.conv_bias)?,
            out_proj: b.projection(&p("out_proj"), d, d, l.conv_bias)?,
            kernel: int(path, l.conv_kernel)?,
        })
    }

    #[track_caller]
    fn forward(&self, x: &Array, cache: &mut KvCache) -> Array {
        let l = x.shape().get(1).copied().unwrap_or_default();
        let parts = self.in_proj.forward(x).split(3, -1);
        let [bm, cm, h]: [Array; 3] = parts.try_into().expect("three parts");
        let input = conv_input(cache, &bm.multiply(&h), self.kernel);
        if cache.keep_steps {
            cache.steps = Some((None, input.clone()));
        }
        let conv = depthwise(&input, self.conv.weight.value(), self.conv.bias.as_ref());
        cache.offset += l;
        self.out_proj.forward(&cm.multiply(&conv))
    }
}

/// A layer's token mixer, named as mlx-lm's (`self_attn`, `linear_attn`).
#[derive(Debug, Clone, Module)]
enum Mixer {
    #[tree(rename = "self_attn")]
    Attention(Attention),
    #[tree(rename = "linear_attn")]
    Linear(GatedDeltaNet),
    #[tree(rename = "mamba")]
    Mamba(Mamba2),
    #[tree(rename = "conv")]
    ShortConv(ShortConv),
}

#[derive(Debug, Clone, Module)]
struct Mlp {
    gate_proj: Projection,
    up_proj: Projection,
    down_proj: Projection,
    /// `gelu_approx(gate) · up` (Gemma) instead of SwiGLU.
    #[tree(skip)]
    geglu: bool,
}

impl Mlp {
    fn new(b: &Builder<'_>, path: &str, input: usize, hidden: usize, bias: bool) -> Result<Self> {
        let p = |name: &str| format!("{path}.{name}");
        Ok(Self {
            gate_proj: b.projection(&p("gate_proj"), input, hidden, bias)?,
            up_proj: b.projection(&p("up_proj"), input, hidden, bias)?,
            down_proj: b.projection(&p("down_proj"), hidden, input, bias)?,
            geglu: false,
        })
    }

    #[track_caller]
    fn forward(&self, x: &Array) -> Array {
        let (gate, up) = (self.gate_proj.forward(x), self.up_proj.forward(x));
        let gated = match self.geglu {
            true => nuvec_nn::geglu(&gate, &up),
            false => swiglu(&gate, &up),
        };
        self.down_proj.forward(&gated)
    }
}

/// One linear layer per expert, `[experts, out, in]`, applied to each row with its own
/// expert (mlx-lm's `SwitchLinear` and `QuantizedSwitchLinear`).
#[derive(Debug, Clone, Module)]
pub(crate) enum SwitchProjection {
    Base(SwitchBase),
    Lora(Box<RoutedLora>),
}

/// Frozen expert projection under an adapter, or the original unwrapped expert.
#[derive(Debug, Clone, Module)]
pub(crate) enum SwitchBase {
    /// Full precision: [`Array::gather_mm`]; a bias per expert (`[E, out]`, gpt-oss).
    Dense { weight: Param, bias: Option<Param> },
    /// Quantized experts: [`Array::gather_qmm`]; the packed weights are buffers.
    Quantized {
        /// A bias per expert (`[E, out]`, gpt-oss).
        bias: Option<Param>,
        #[tree(buffer)]
        weight: Array,
        #[tree(buffer)]
        scales: Array,
        #[tree(buffer)]
        biases: Option<Array>,
        /// nvfp4: one float32 scale per expert (mlx-lm's `global_scale`).
        #[tree(buffer)]
        global_scale: Option<Array>,
        #[tree(skip)]
        quant: Quant,
    },
}

impl SwitchProjection {
    /// Whether `pairs` (token, expert) pairs are sorted by expert: from 64 on (mlx-lm's
    /// rule), or as soon as the grouped gather takes them.
    fn sorts(&self, pairs: usize, dtype: DType) -> bool {
        pairs >= 64 || self.groups(pairs, dtype)
    }

    /// Whether sorted pairs take the grouped gather (quantized experts).
    fn groups(&self, pairs: usize, dtype: DType) -> bool {
        let base = match self {
            Self::Base(base) => base,
            Self::Lora(lora) => &lora.linear,
        };
        let SwitchBase::Quantized { weight, quant, .. } = base else {
            return false;
        };
        let experts = weight.shape().first().copied().unwrap_or(1).max(1) as usize;
        GatherQmm::groups(pairs, experts, *quant, dtype)
    }

    /// Whether a batch of `b` items of `pairs` (token, expert) pairs each takes the
    /// kernels each item takes alone, so every row keeps its bits (quantized experts; dense
    /// ones are not batched).
    fn batches_like_items(&self, b: usize, pairs: usize, dtype: DType) -> bool {
        let path = |n: usize| (self.sorts(n, dtype), self.groups(n, dtype));
        matches!(self, Self::Base(SwitchBase::Quantized { .. })) && path(pairs) == path(b * pairs)
    }

    #[track_caller]
    fn forward(&self, x: &Array, indices: &Array, sorted: bool) -> Array {
        match self {
            Self::Base(base) => base.forward(x, indices, sorted),
            Self::Lora(lora) => lora.forward(x, indices, sorted),
        }
    }
}

/// mlx-lm's LoRASwitchLinear. The same indices choose both low-rank factors and the base.
#[derive(Debug, Clone, Module)]
pub(crate) struct RoutedLora {
    linear: SwitchBase,
    lora_a: Param,
    lora_b: Param,
    dropout: nuvec_nn::Dropout,
    #[tree(skip)]
    scale: f32,
}

impl RoutedLora {
    pub(crate) fn new(mut linear: SwitchBase, params: crate::lora::LoraParams) -> Result<Self> {
        let [experts, output, input] = match &linear {
            SwitchBase::Dense { weight, .. } => weight.value().shape_n::<3>()?,
            SwitchBase::Quantized { scales, quant, .. } => {
                let [e, o, groups] = scales.shape_n::<3>()?;
                [e, o, groups * quant.group_size]
            }
        };
        let limit = (1.0 / f64::from(input)).sqrt();
        let draw = |shape: &[i32]| nuvec::random::uniform(-limit, limit, shape, DType::F32, None);
        // from_base creates and then replaces a temporary SwitchLinear in mlx-lm.
        let _ = draw(&[experts, output, input]);
        linear.freeze(|_| true)?;
        Ok(Self {
            linear,
            lora_a: Param::new(draw(&[experts, params.rank, input]).check()?),
            lora_b: Param::new(ops::zeros([experts, output, params.rank], DType::F32).check()?),
            dropout: nuvec_nn::Dropout::new(params.dropout),
            scale: params.scale,
        })
    }

    fn forward(&self, x: &Array, indices: &Array, sorted: bool) -> Array {
        let project = |input: &Array, factor: &Param| {
            input.gather_mm(&factor.transpose([0, 2, 1]), None, Some(indices), sorted)
        };
        let low = project(&self.dropout.forward(x), &self.lora_a);
        let update = project(&low, &self.lora_b)
            .multiply(f64::from(self.scale))
            .astype(x.dtype());
        self.linear.forward(x, indices, sorted).add(update)
    }
}

impl SwitchBase {
    /// `x` (`[..., 1, in]`) through expert `indices` (broadcast with `x`'s batch); rows
    /// sorted by expert if `sorted`.
    #[track_caller]
    fn forward(&self, x: &Array, indices: &Array, sorted: bool) -> Array {
        let (y, bias) = match self {
            Self::Dense { weight, bias } => (
                x.gather_mm(&weight.transpose([0, 2, 1]), None, Some(indices), sorted),
                bias,
            ),
            Self::Quantized {
                weight,
                scales,
                biases,
                global_scale,
                quant,
                bias,
            } => {
                let options = GatherQmm::default().sorted_indices(sorted);
                let mut q =
                    nuvec::Quantized::new(weight.clone(), scales.clone(), biases.clone(), *quant);
                q.global_scale = global_scale.clone();
                (x.gather_qmm(&q, None, Some(indices), options), bias)
            }
        };
        // mlx-lm's `SwitchLinear`: each row's expert's bias (`bias[indices]`, `[.., 1, out]`).
        match bias {
            Some(b) => y.add(b.value().take(indices, 0).expand_dims(-2)),
            None => y,
        }
    }
}

/// The experts' SwiGLU MLPs (mlx-lm's `SwitchGLU`).
#[derive(Debug, Clone, Module)]
struct SwitchGlu {
    gate_proj: SwitchProjection,
    up_proj: SwitchProjection,
    down_proj: SwitchProjection,
    #[tree(skip)]
    activation: Activation,
}

impl SwitchGlu {
    /// Rows `x` through the experts `idx`.
    #[track_caller]
    fn through(&self, x: &Array, idx: &Array, sorted: bool) -> Array {
        let up = self.up_proj.forward(x, idx, sorted);
        let gate = self.gate_proj.forward(x, idx, sorted);
        let h = match self.activation {
            Activation::SwiGluOai { alpha, limit } => {
                nuvec_nn::swiglu_oai(&gate, &up, alpha, limit)
            }
            Activation::GeGlu => nuvec_nn::geglu(&gate, &up),
            _ => swiglu(&gate, &up),
        };
        self.down_proj.forward(&h, idx, sorted)
    }

    /// `x` (`[B, L, D]`) through each token's experts `indices` (`[B, L, k]`):
    /// `[B, L, k, D]`. With many rows, they are sorted by expert first, so that each
    /// expert's weights are read once (mlx-lm's `_gather_sort`).
    #[track_caller]
    fn forward(&self, x: &Array, indices: &Array) -> Array {
        let [b, l, d] = x.shape_n::<3>().unwrap_or_default();
        // Several prompts prefilled together row-exact by a `Batcher`: where an item
        // alone would take other kernels (sorting and the grouped kernels depend on the
        // number of rows), each item goes through the experts alone, so it keeps its bits.
        let k = indices.shape().get(2).copied().unwrap_or_default();
        if b > 1
            && l > 1
            && nuvec::row_exact()
            && ![&self.gate_proj, &self.up_proj, &self.down_proj]
                .iter()
                .all(|p| p.batches_like_items(b as usize, (l * k) as usize, x.dtype()))
        {
            let items: Vec<Array> = (0..b)
                .map(|i| self.forward(&x.i(i..i + 1), &indices.i(i..i + 1)))
                .collect();
            return ops::concatenate(&items, 0);
        }
        if !self.gate_proj.sorts(indices.size(), x.dtype()) {
            let x = x.expand_dims([-3, -2]); // [B, L, 1, 1, D]
            return self.through(&x, indices, false).squeeze(-2);
        }
        let flat = indices.reshape([-1]);
        let order = flat.argsort(0);
        let restore = order.argsort(0);
        // Each pair's token: pair `t·k + j` belongs to token `t`.
        let tokens = ops::arange(0, b * l, 1).astype(DType::U32);
        let tokens = tokens
            .reshape([-1, 1])
            .broadcast_to([b * l, k])
            .reshape([-1]);
        let rows = x.reshape([-1, 1, d]).take(&tokens.take(&order, 0), 0);
        let out = self.through(&rows, &flat.take(&order, 0), true);
        out.take(&restore, 0).reshape([b, l, k, d])
    }
}

/// A mixture-of-experts MLP (mlx-lm's `Qwen3NextSparseMoeBlock`): a softmax router picks
/// each token's best experts, whose outputs are summed with the (renormalised) router
/// weights, plus a shared expert gated by a sigmoid.
#[derive(Debug, Clone, Module)]
struct MoeMlp {
    gate: Projection,
    switch_mlp: SwitchGlu,
    /// Qwen 3.5's gated shared expert and its gate.
    shared_expert: Option<Mlp>,
    shared_expert_gate: Option<Projection>,
    #[tree(skip)]
    experts_per_token: i32,
    #[tree(skip)]
    norm_topk_prob: bool,
    /// The router works in float32 and its weights are the softmax of the best logits
    /// (Qwen 4), not of all.
    #[tree(skip)]
    float_router: bool,
}

impl MoeMlp {
    fn new(b: &Builder<'_>, path: &str, d: usize, moe: &MixtureOfExperts) -> Result<Self> {
        let p = |name: &str| format!("{path}.{name}");
        let e = moe.experts;
        Ok(Self {
            gate: b.projection(&p("gate"), d, e, false)?,
            switch_mlp: SwitchGlu::new(b, &p("switch_mlp"), d, moe)?,
            shared_expert: moe
                .shared_intermediate_size
                .map(|size| Mlp::new(b, &p("shared_expert"), d, size, false))
                .transpose()?,
            shared_expert_gate: moe
                .shared_intermediate_size
                .map(|_| b.projection(&p("shared_expert_gate"), d, 1, false))
                .transpose()?,
            experts_per_token: int(path, moe.experts_per_token)?,
            norm_topk_prob: moe.norm_topk_prob,
            float_router: false,
        })
    }

    #[track_caller]
    fn forward(&self, x: &Array) -> Array {
        let k = self.experts_per_token;
        if self.float_router {
            let logits = self.gate.forward(&x.astype(DType::F32));
            let (top, best) = fast::moe_route(&logits, k, false);
            let weights = best.softmax(-1).expand_dims(-1);
            let experts = self.switch_mlp.forward(x, &top);
            let y = experts.multiply(weights).sum(-2).astype(x.dtype());
            return self.with_shared(x, y);
        }
        // As mlx-lm's MoE blocks (`Qwen3MoeSparseMoeBlock`, `Qwen3NextSparseMoeBlock`): the
        // router's probabilities (a precise softmax, in the activations' type), the best `k`
        // by probability, renormalised over them if configured, and the experts' outputs
        // weighted and summed in the activations' type (`moe_route` and `weighted_sum`: one
        // kernel each, the same bits).
        let gates = self.gate.forward(x).softmax_precise(-1);
        let (top, scores) = fast::moe_route(&gates, k, self.norm_topk_prob);
        let experts = self.switch_mlp.forward(x, &top);
        self.with_shared(x, fast::weighted_sum(&experts, &scores))
    }

    /// `y` plus the gated shared expert's output, if there is one.
    #[track_caller]
    fn with_shared(&self, x: &Array, y: Array) -> Array {
        let (Some(expert), Some(gate)) = (&self.shared_expert, &self.shared_expert_gate) else {
            return y;
        };
        y.add(gate.forward(x).sigmoid().multiply(expert.forward(x)))
    }
}

impl SwitchGlu {
    fn new(b: &Builder<'_>, path: &str, d: usize, moe: &MixtureOfExperts) -> Result<Self> {
        let p = |name: &str| format!("{path}.{name}");
        let (e, i, bias) = (moe.experts, moe.intermediate_size, moe.expert_bias);
        Ok(Self {
            gate_proj: b.switch(&p("gate_proj"), d, i, e, bias)?,
            up_proj: b.switch(&p("up_proj"), d, i, e, bias)?,
            down_proj: b.switch(&p("down_proj"), i, d, e, bias)?,
            activation: moe.activation,
        })
    }
}

/// gpt-oss's mixture of experts (mlx-lm's `MLPBlock`): a biased router, the softmax of
/// the best `k` logits (precise), biased experts with the clamped SwiGLU, and their outputs
/// weighted and summed in the activations' dtype, as mlx-lm.
#[derive(Debug, Clone, Module)]
struct GptOssMlp {
    router: Projection,
    experts: SwitchGlu,
    #[tree(skip)]
    experts_per_token: i32,
}

impl GptOssMlp {
    fn new(b: &Builder<'_>, path: &str, d: usize, moe: &MixtureOfExperts) -> Result<Self> {
        Ok(Self {
            router: b.projection(&format!("{path}.router"), d, moe.experts, moe.router_bias)?,
            experts: SwitchGlu::new(b, &format!("{path}.experts"), d, moe)?,
            experts_per_token: int(path, moe.experts_per_token)?,
        })
    }

    #[track_caller]
    fn forward(&self, x: &Array) -> Array {
        let k = self.experts_per_token;
        let logits = self.router.forward(x);
        let (top, best) = fast::moe_route(&logits, k, false);
        let weights = best.softmax_precise(-1);
        let y = self.experts.forward(x, &top);
        fast::weighted_sum(&y, &weights)
    }
}

/// Granite 4's MLP (mlx-lm's `GraniteMoeHybridMoE` and `GraniteMoeHybridSharedMLP`): the
/// experts' output plus the shared MLP's.
#[derive(Debug, Clone, Module)]
struct GraniteMlp {
    block_sparse_moe: GraniteMoe,
    shared_mlp: SharedMlp,
}

/// Granite 4's experts: a router (`router.layer`), the softmax of the best `k` logits
/// (precise), SwiGLU experts, and their outputs weighted and summed (as gpt-oss's).
#[derive(Debug, Clone, Module)]
struct GraniteMoe {
    router: Router,
    switch_mlp: SwitchGlu,
    #[tree(skip)]
    experts_per_token: i32,
}

#[derive(Debug, Clone, Module)]
struct Router {
    layer: Projection,
}

/// Granite 4's shared MLP: `input_linear` gives the gate and the up projection.
#[derive(Debug, Clone, Module)]
struct SharedMlp {
    input_linear: Projection,
    output_linear: Projection,
}

impl GraniteMlp {
    fn new(b: &Builder<'_>, path: &str, d: usize, moe: &MixtureOfExperts) -> Result<Self> {
        let p = |name: &str| format!("{path}.{name}");
        let shared = moe
            .shared_intermediate_size
            .unwrap_or(moe.intermediate_size);
        Ok(Self {
            block_sparse_moe: GraniteMoe {
                router: Router {
                    layer: b.projection(
                        &p("block_sparse_moe.router.layer"),
                        d,
                        moe.experts,
                        false,
                    )?,
                },
                switch_mlp: SwitchGlu::new(b, &p("block_sparse_moe.switch_mlp"), d, moe)?,
                experts_per_token: int(path, moe.experts_per_token)?,
            },
            shared_mlp: SharedMlp {
                input_linear: b.projection(&p("shared_mlp.input_linear"), d, 2 * shared, false)?,
                output_linear: b.projection(&p("shared_mlp.output_linear"), shared, d, false)?,
            },
        })
    }

    #[track_caller]
    fn forward(&self, x: &Array) -> Array {
        let moe = &self.block_sparse_moe;
        let logits = moe.router.layer.forward(x);
        let (top, best) = fast::moe_route(&logits, moe.experts_per_token, false);
        let weights = best.softmax_precise(-1);
        let experts = fast::weighted_sum(&moe.switch_mlp.forward(x, &top), &weights);
        let parts = self.shared_mlp.input_linear.forward(x).split(2, -1);
        let shared = self
            .shared_mlp
            .output_linear
            .forward(&swiglu(&parts[0], &parts[1]));
        experts.add(shared)
    }
}

/// LFM2's MLP (`w2(swiglu(w1 · x, w3 · x))`).
#[derive(Debug, Clone, Module)]
struct FeedForward {
    w1: Projection,
    w3: Projection,
    w2: Projection,
}

impl FeedForward {
    fn new(b: &Builder<'_>, path: &str, d: usize, hidden: usize) -> Result<Self> {
        let p = |name: &str| format!("{path}.{name}");
        Ok(Self {
            w1: b.projection(&p("w1"), d, hidden, false)?,
            w3: b.projection(&p("w3"), d, hidden, false)?,
            w2: b.projection(&p("w2"), hidden, d, false)?,
        })
    }

    #[track_caller]
    fn forward(&self, x: &Array) -> Array {
        self.w2
            .forward(&swiglu(&self.w1.forward(x), &self.w3.forward(x)))
    }
}

/// LFM2-MoE's experts (mlx-lm's `Lfm2MoeSparseMoeBlock`): sigmoid router scores; the best
/// `k` by score plus the expert bias, which chooses but does not weight; the unbiased scores
/// of those, renormalised (`+ 1e-6`) if configured, scaled by `routed_scaling_factor` and
/// cast to the activations' type, weight the SwiGLU experts' outputs.
#[derive(Debug, Clone, Module)]
struct Lfm2MoeMlp {
    gate: Projection,
    switch_mlp: SwitchGlu,
    expert_bias: Option<Param>,
    #[tree(skip)]
    experts_per_token: i32,
    #[tree(skip)]
    norm_topk_prob: bool,
    #[tree(skip)]
    scale: f32,
}

impl Lfm2MoeMlp {
    fn new(b: &Builder<'_>, path: &str, c: &Config, moe: &MixtureOfExperts) -> Result<Self> {
        let p = |name: &str| format!("{path}.{name}");
        let (d, e) = (c.hidden_size, moe.experts);
        let lfm2 = c.lfm2.unwrap_or_else(|| unreachable!("an LFM2 model"));
        Ok(Self {
            gate: b.projection(&p("gate"), d, e, false)?,
            switch_mlp: SwitchGlu::new(b, &p("switch_mlp"), d, moe)?,
            expert_bias: lfm2.expert_bias.then(|| param(&[e], DType::F32)),
            experts_per_token: int(path, moe.experts_per_token)?,
            norm_topk_prob: moe.norm_topk_prob,
            scale: lfm2.routed_scaling_factor,
        })
    }

    #[track_caller]
    fn forward(&self, x: &Array) -> Array {
        let k = self.experts_per_token;
        let scores = self.gate.forward(x).sigmoid();
        let choose = match &self.expert_bias {
            Some(bias) => scores.astype(DType::F32).add(bias.value()),
            None => scores.clone(),
        };
        let e = choose.shape().last().copied().unwrap_or(k);
        let top = ops::argpartition(&choose, e - k, -1).i((nuvec::Ellipsis, e - k..));
        let mut weights = ops::take_along_axis(&scores, &top, -1);
        if self.norm_topk_prob {
            weights = weights.divide(weights.sum_keepdims(-1).add(1e-6f32));
        }
        let weights = weights.multiply(self.scale).astype(x.dtype());
        fast::weighted_sum(&self.switch_mlp.forward(x, &top), &weights)
    }
}

/// A layer's MLP.
#[derive(Debug, Clone, Module)]
enum BlockMlp {
    #[tree(rename = "mlp")]
    Dense(Box<Mlp>),
    #[tree(rename = "mlp")]
    Moe(Box<MoeMlp>),
    #[tree(rename = "mlp")]
    GptOss(Box<GptOssMlp>),
    /// Granite 4's experts and shared MLP (`block_sparse_moe`, `shared_mlp`).
    Granite(Box<GraniteMlp>),
    #[tree(rename = "feed_forward")]
    Lfm2(Box<FeedForward>),
    /// LFM2-MoE's dense layers (`gate_proj`, `up_proj`, `down_proj`).
    #[tree(rename = "feed_forward")]
    Lfm2Dense(Box<Mlp>),
    #[tree(rename = "feed_forward")]
    Lfm2Moe(Box<Lfm2MoeMlp>),
}

impl BlockMlp {
    #[track_caller]
    fn forward(&self, x: &Array) -> Array {
        match self {
            Self::Dense(m) => m.forward(x),
            Self::Moe(m) => m.forward(x),
            Self::GptOss(m) => m.forward(x),
            Self::Granite(m) => m.forward(x),
            Self::Lfm2(m) => m.forward(x),
            Self::Lfm2Dense(m) => m.forward(x),
            Self::Lfm2Moe(m) => m.forward(x),
        }
    }
}

#[derive(Debug, Clone, Module)]
struct Block {
    /// Transparent: the mixer names itself (`self_attn`, `linear_attn`).
    #[tree(rename = "")]
    mixer: Mixer,
    /// Transparent: each variant names itself (`mlp`, `feed_forward`, Granite's parts).
    #[tree(rename = "")]
    mlp: BlockMlp,
    /// Transparent: the norms under the family's names.
    #[tree(rename = "")]
    norms: Norms,
    /// Granite 4's factor on the mixer's and the MLP's outputs.
    #[tree(skip)]
    residual_multiplier: Option<f32>,
    /// The group the block is split across ([`Model::shard`]): its attention and MLP
    /// outputs are summed over it.
    #[tree(skip, static_unchecked)]
    group: Option<nuvec::distributed::Group>,
    /// Gemma 4's further norms, per-layer input and experts (transparent: named as
    /// mlx-lm's decoder layer).
    #[tree(rename = "")]
    gemma: Option<Box<gemma::Parts>>,
    /// Qwen 4's n-gram embeddings, added before this layer.
    #[tree(rename = "ple")]
    ngrams: Option<Box<qwen4::NgramLayer>>,
}

/// A block's two norms: before the mixer and before the MLP.
#[derive(Debug, Clone, Module)]
pub(crate) enum Norms {
    Standard {
        input_layernorm: RmsNorm,
        post_attention_layernorm: RmsNorm,
    },
    /// LFM2's names.
    Lfm2 {
        operator_norm: RmsNorm,
        ffn_norm: RmsNorm,
    },
    /// Qwen 4's mixes of its residual streams, which normalise them.
    Hyper {
        attn_hyper_connection: Box<qwen4::HyperConnection>,
        mlp_hyper_connection: Box<qwen4::HyperConnection>,
    },
}

impl Norms {
    pub(crate) fn standard(input: RmsNorm, post: RmsNorm) -> Self {
        Self::Standard {
            input_layernorm: input,
            post_attention_layernorm: post,
        }
    }

    pub(crate) fn input(&self) -> &RmsNorm {
        match self {
            Self::Standard {
                input_layernorm: n, ..
            }
            | Self::Lfm2 {
                operator_norm: n, ..
            } => n,
            Self::Hyper { .. } => unreachable!("Qwen 4 has its own forward"),
        }
    }

    pub(crate) fn post(&self) -> &RmsNorm {
        match self {
            Self::Standard {
                post_attention_layernorm: n,
                ..
            }
            | Self::Lfm2 { ffn_norm: n, .. } => n,
            Self::Hyper { .. } => unreachable!("Qwen 4 has its own forward"),
        }
    }
}

/// Causal (aligned to the last positions) for several tokens; one token sees all.
fn causal(tokens: &Array) -> AttentionMask<'static> {
    match tokens.shape().get(1) {
        Some(&l) if l > 1 => AttentionMask::Causal,
        _ => AttentionMask::None,
    }
}

/// Sequence `i` of a batch, a view.
#[track_caller]
fn row(a: &Array, i: usize) -> Array {
    let i = i as i32;
    a.i(i..=i)
}

/// `f` of each sequence's cache, joined to a batch.
#[track_caller]
fn each(caches: &mut [&mut KvCache], mut f: impl FnMut(usize, &mut KvCache) -> Array) -> Array {
    let rows = caches.iter_mut().enumerate().map(|(i, c)| f(i, c));
    ops::concatenate(&rows.collect::<Vec<_>>(), 0)
}

/// `f` of `x`, one token of each of several sequences, with their recurrent and convolution
/// states joined to one batch. After a step the states are rows of one array, which join again
/// without a copy.
#[track_caller]
fn as_batch(
    x: &Array,
    caches: &mut [&mut KvCache],
    f: impl Fn(&Array, &mut KvCache) -> Array,
) -> Array {
    let has = |c: &KvCache| (c.conv.is_some(), c.recurrent.is_some());
    if caches
        .iter()
        .any(|c| c.keep_steps || has(c) != has(caches[0]))
    {
        return each(caches, |i, cache| f(&row(x, i), cache));
    }
    let mut join = |of: fn(&mut KvCache) -> &mut Option<Array>| {
        let rows: Option<Vec<Array>> = caches.iter_mut().map(|c| of(c).take()).collect();
        rows.map(|rows| ops::concatenate(&rows, 0))
    };
    let mut batch = KvCache {
        conv: join(|c| &mut c.conv),
        recurrent: join(|c| &mut c.recurrent),
        ..KvCache::default()
    };
    let y = f(x, &mut batch);
    let conv = batch.conv.map(|a| a.contiguous());
    for (i, cache) in caches.iter_mut().enumerate() {
        cache.conv = conv.as_ref().map(|a| row(a, i));
        cache.recurrent = batch.recurrent.as_ref().map(|a| row(a, i));
        cache.offset += batch.offset;
    }
    y
}

/// The last position of `[B, L, D]`, as `[B, 1, D]`.
#[track_caller]
fn last_position(x: &Array) -> Array {
    x.i((.., -1..))
}

/// `x + r` and its normalisation, in one kernel ([`fast::add_rms_norm`]); `x` alone
/// without `r`.
#[track_caller]
fn add_norm(x: &Array, r: Option<&Array>, norm: &RmsNorm) -> (Array, Array) {
    match r {
        Some(r) => fast::add_rms_norm(x, r, norm.weight.value(), norm.eps),
        None => (x.clone(), norm.forward(x)),
    }
}

/// `f` of `input` through a gradient checkpoint: its activations are recomputed in the
/// backward pass. A failure is `failed` of it.
#[track_caller]
fn recomputed<I, O>(
    input: &I,
    failed: impl FnOnce(Array) -> O,
    f: impl Fn(&I) -> O + Send + Sync + 'static,
) -> O
where
    I: nuvec::Tree + Send + Sync,
    O: nuvec::Tree + Send + Sync,
{
    nuvec::checkpoint(f)(input).unwrap_or_else(|e| {
        failed(Array::failure(
            "grad_checkpoint",
            OpErrorKind::InvalidArgument(e.to_string()),
        ))
    })
}

impl Block {
    /// The block on `x + pending` (the previous block's MLP output, not yet added):
    /// gives the residual stream after attention and this block's MLP output. Each
    /// residual addition is fused with the normalisation that follows it, so a layer has
    /// no dependent dispatch for the additions.
    #[track_caller]
    fn forward(
        &self,
        x: &Array,
        pending: Option<&Array>,
        mask: AttentionMask<'_>,
        cache: &mut KvCache,
    ) -> (Array, Array) {
        let (x, mixed) = self.mix(x, pending, mask, cache);
        self.finish(&x, &mixed)
    }

    /// The first half of [`Block::forward`]: the residual stream and the mixer's output.
    #[track_caller]
    fn mix(
        &self,
        x: &Array,
        pending: Option<&Array>,
        mask: AttentionMask<'_>,
        cache: &mut KvCache,
    ) -> (Array, Array) {
        let (x, n) = add_norm(x, pending, self.norms.input());
        let mixed = match &self.mixer {
            Mixer::Attention(a) => a.forward(&n, mask, cache),
            Mixer::Linear(l) => l.forward(&n, cache),
            Mixer::Mamba(m) => m.forward(&n, cache),
            Mixer::ShortConv(m) => m.forward(&n, cache),
        };
        (x, self.scaled(self.reduce(mixed)))
    }

    /// The second half, which treats every position alone: the MLP.
    #[track_caller]
    fn finish(&self, x: &Array, mixed: &Array) -> (Array, Array) {
        let (h, n) = add_norm(x, Some(mixed), self.norms.post());
        (h, self.scaled(self.reduce(self.mlp.forward(&n))))
    }

    /// `y` times Granite 4's residual multiplier (mlx-lm's `h · residual_multiplier`).
    #[track_caller]
    fn scaled(&self, y: Array) -> Array {
        match self.residual_multiplier {
            Some(m) => y.multiply(f64::from(m)),
            None => y,
        }
    }

    /// A sharded block's partial output summed over its group.
    #[track_caller]
    fn reduce(&self, y: Array) -> Array {
        match &self.group {
            Some(g) => nuvec::distributed::all_sum(&y, Some(g)),
            None => y,
        }
    }

    /// [`Block::forward`] for one token of each of several sequences, `[B, 1, D]`, each with
    /// its own cache.
    #[track_caller]
    fn forward_together(
        &self,
        x: &Array,
        pending: Option<&Array>,
        caches: &mut [&mut KvCache],
        positions: &mut Positions,
    ) -> (Array, Array) {
        let (x, n) = add_norm(x, pending, self.norms.input());
        let mixed = match &self.mixer {
            Mixer::Attention(a) => a.forward_together(&n, caches, positions, false),
            Mixer::Linear(l) => as_batch(&n, caches, |x, cache| l.forward(x, cache)),
            Mixer::Mamba(m) => as_batch(&n, caches, |x, cache| m.forward(x, cache)),
            Mixer::ShortConv(m) => as_batch(&n, caches, |x, cache| m.forward(x, cache)),
        };
        self.finish(&x, &self.scaled(self.reduce(mixed)))
    }
}

#[derive(Debug, Clone, Module)]
struct Body {
    embed_tokens: TokenEmbedding,
    layers: Vec<Block>,
    /// Transparent: `norm`, or LFM2's `embedding_norm`.
    #[tree(rename = "")]
    norm: FinalNorm,
    /// Gemma 4's per-layer inputs (transparent: named as mlx-lm's text model).
    #[tree(rename = "")]
    per_layer: Option<Box<gemma::PerLayer>>,
}

/// The norm after the last layer, under the family's name.
#[derive(Debug, Clone, Module)]
pub(crate) enum FinalNorm {
    #[tree(rename = "norm")]
    Norm(RmsNorm),
    #[tree(rename = "embedding_norm")]
    Embedding(RmsNorm),
    /// Qwen 4's last mix of its residual streams.
    #[tree(rename = "hyper_connection_mixer")]
    Mixer(Box<qwen4::HyperConnection>),
}

impl FinalNorm {
    pub(crate) fn get(&self) -> &RmsNorm {
        match self {
            Self::Norm(n) | Self::Embedding(n) => n,
            Self::Mixer(_) => unreachable!("Qwen 4 has its own forward"),
        }
    }
}

/// A causal language model of the Llama family. A [`Module`] with Hugging Face's
/// parameter names (`model.layers.0.self_attn.q_proj.weight`).
#[derive(Debug, Clone, Module)]
pub struct Model {
    /// Training or evaluation mode (MLX's `Module.training`): the mode new layers (LoRA
    /// adapters) take; [`crate::load_model`] leaves models in evaluation mode.
    #[tree(mode)]
    training: bool,
    /// The configuration it was built from (not hashed into the structure).
    #[tree(skip, static_unchecked)]
    pub config: Config,
    model: Body,
    lm_head: Option<Projection>,
    /// The multi-token-prediction head (Qwen 3.5–3.8), when its weights are loaded.
    mtp: Option<mtp::MtpHead>,
    /// This rank's stage of a pipeline ([`Model::pipeline`]); `None` runs every layer.
    #[tree(skip, static_unchecked)]
    stage: Option<crate::pipeline::Stage>,
    /// The group a sharded model is split across ([`Model::shard`]).
    #[tree(skip, static_unchecked)]
    sharding: Option<nuvec::distributed::Group>,
    /// Whether the output head keeps this rank's vocabulary rows (its logits are gathered).
    #[tree(skip)]
    vocab_sharded: bool,
    /// Whether blocks without a cache recompute their activations in the backward pass
    /// ([`Model::set_grad_checkpoint`]).
    #[tree(skip)]
    grad_checkpoint: bool,
}

impl Model {
    /// The model's structure with placeholder parameters (no memory), to be filled by
    /// [`Module::load_weights`] (until then, a forward pass gives a failed array).
    /// `quantized(path)` gives each quantized layer's settings (`None`, or an entry without
    /// settings, for full precision).
    pub fn new(config: &Config, quantized: &dyn Fn(&str) -> Option<LayerQuant>) -> Result<Self> {
        let b = Builder { quantized };
        let c = config;
        if let Some(g) = &c.gemma {
            return gemma::model(&b, c, g);
        }
        let layers = (0..c.num_hidden_layers)
            .map(|i| {
                let path = |s: &str| format!("model.layers.{i}.{s}");
                let mixer = match (c.layer_types[i], c.linear_attention) {
                    (LayerType::Linear, Some(sizes)) => {
                        Mixer::Linear(GatedDeltaNet::new(&b, &path("linear_attn"), c, sizes)?)
                    }
                    (LayerType::Mamba, _) => Mixer::Mamba(Mamba2::new(&b, &path("mamba"), c)?),
                    (LayerType::ShortConv, _) => {
                        Mixer::ShortConv(ShortConv::new(&b, &path("conv"), c)?)
                    }
                    _ => Mixer::Attention(Attention::new(
                        &b,
                        &path("self_attn"),
                        c,
                        c.layer_windows.get(i).copied().flatten(),
                    )?),
                };
                Ok(Block {
                    mixer,
                    mlp: match c.moe.as_ref().filter(|m| m.is_sparse(i)) {
                        Some(moe) if c.lfm2.is_some() => BlockMlp::Lfm2Moe(Box::new(
                            Lfm2MoeMlp::new(&b, &path("feed_forward"), c, moe)?,
                        )),
                        None if c.model_type == "lfm2_moe" => {
                            BlockMlp::Lfm2Dense(Box::new(Mlp::new(
                                &b,
                                &path("feed_forward"),
                                c.hidden_size,
                                c.intermediate_size,
                                false,
                            )?))
                        }
                        Some(moe) if c.granite.is_some() => BlockMlp::Granite(Box::new(
                            GraniteMlp::new(&b, &format!("model.layers.{i}"), c.hidden_size, moe)?,
                        )),
                        None if c.lfm2.is_some() => BlockMlp::Lfm2(Box::new(FeedForward::new(
                            &b,
                            &path("feed_forward"),
                            c.hidden_size,
                            c.intermediate_size,
                        )?)),
                        Some(moe) if c.model_type == "gpt_oss" => BlockMlp::GptOss(Box::new(
                            GptOssMlp::new(&b, &path("mlp"), c.hidden_size, moe)?,
                        )),
                        Some(moe) => {
                            let mut mlp = MoeMlp::new(&b, &path("mlp"), c.hidden_size, moe)?;
                            mlp.float_router = c.qwen4.is_some();
                            BlockMlp::Moe(Box::new(mlp))
                        }
                        None => BlockMlp::Dense(Box::new(Mlp::new(
                            &b,
                            &path("mlp"),
                            c.hidden_size,
                            c.intermediate_size,
                            c.mlp_bias,
                        )?)),
                    },
                    norms: match (&c.qwen4, c.lfm2) {
                        (Some(q), _) => {
                            let mix = |s: &str| {
                                qwen4::HyperConnection::new(&b, &path(s), c, q, false).map(Box::new)
                            };
                            Norms::Hyper {
                                attn_hyper_connection: mix("attn_hyper_connection")?,
                                mlp_hyper_connection: mix("mlp_hyper_connection")?,
                            }
                        }
                        (_, Some(_)) => Norms::Lfm2 {
                            operator_norm: Builder::norm(c.hidden_size, c.rms_norm_eps),
                            ffn_norm: Builder::norm(c.hidden_size, c.rms_norm_eps),
                        },
                        _ => Norms::standard(
                            Builder::norm(c.hidden_size, c.rms_norm_eps),
                            Builder::norm(c.hidden_size, c.rms_norm_eps),
                        ),
                    },
                    residual_multiplier: c.granite.map(|g| g.residual_multiplier),
                    group: None,
                    gemma: None,
                    ngrams: c
                        .qwen4
                        .as_ref()
                        .map(|q| qwen4::NgramLayer::for_layer(&b, &path("ple"), c, q, i))
                        .transpose()?
                        .flatten(),
                })
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            training: true,
            config: config.clone(),
            model: Body {
                embed_tokens: b.embedding("model.embed_tokens", c.vocab_size, c.hidden_size)?,
                layers,
                norm: match (&c.qwen4, c.lfm2) {
                    (Some(q), _) => FinalNorm::Mixer(Box::new(qwen4::HyperConnection::new(
                        &b,
                        "model.hyper_connection_mixer",
                        c,
                        q,
                        true,
                    )?)),
                    (_, Some(_)) => {
                        FinalNorm::Embedding(Builder::norm(c.hidden_size, c.rms_norm_eps))
                    }
                    _ => FinalNorm::Norm(Builder::norm(c.hidden_size, c.rms_norm_eps)),
                },
                per_layer: None,
            },
            lm_head: (!c.tie_word_embeddings)
                .then(|| b.projection("lm_head", c.hidden_size, c.vocab_size, false))
                .transpose()?,
            mtp: None,
            stage: None,
            sharding: None,
            vocab_sharded: false,
            grad_checkpoint: false,
        })
    }

    /// Runs one token through the model (and discards the result), so that the first
    /// prompt does not pay for first use: on the GPU, memory-mapped weights are made
    /// resident when a command buffer first reads them, and kernels are compiled when
    /// first dispatched. [`load_model`](crate::load_model) does not call it (as mlx-lm's
    /// `load`, it only loads the weights): a server can, before its first request. Its
    /// KV cache and activations add to the peak memory.
    pub fn warm_up(&self) -> Result<()> {
        let token = Array::from_slice(&[0u32], [1, 1]);
        self.forward(&token, &mut self.new_cache()).eval()
    }

    /// The bytes one position of a sequence takes: the keys and values of this stage's
    /// attention layers without a window, in the activations' dtype. Layers with a window hold
    /// no more than that, recurrent layers a fixed state.
    pub fn kv_bytes_per_position(&self) -> usize {
        let (_, bytes) = self.kv_layer_bytes();
        let range = self.stage.as_ref().map_or(0..bytes.len(), |s| s.layers());
        let full = |b: &Block| matches!(&b.mixer, Mixer::Attention(a) if a.window.is_none());
        std::iter::zip(&self.model.layers[range.clone()], &bytes[range])
            .filter_map(|(layer, bytes)| full(layer).then_some(bytes))
            .sum()
    }

    /// The activations' dtype, and what each layer keeps per position, in bytes: keys and
    /// values of its own.
    pub(crate) fn kv_layer_bytes(&self) -> (DType, Vec<usize>) {
        let dtype = match self.stage() {
            Some(stage) => stage.activations(),
            None => self.embed(&Array::from_slice(&[0u32], [1, 1])).dtype(),
        };
        let bytes = |b: &Block| match &b.mixer {
            Mixer::Attention(a) => a
                .k_proj
                .as_ref()
                .map_or(0, |k| 2 * k.outputs() * dtype.size()),
            _ => 0,
        };
        (dtype, self.model.layers.iter().map(bytes).collect())
    }

    /// The keys and values of one position of layer `i`, all zeros. `None` without own keys.
    pub(crate) fn blank_position(&self, i: usize, dtype: DType) -> Option<[Array; 2]> {
        let Mixer::Attention(a) = &self.model.layers.get(i)?.mixer else {
            return None;
        };
        let keys = a.k_proj.as_ref()?.outputs();
        let values = a.v_proj.as_ref().map_or(keys, Projection::outputs);
        Some([keys, values].map(|width| {
            let d = width as i32 / a.kv_heads;
            ops::broadcast_to(&ops::zeros((), dtype), [1, a.kv_heads, 1, d])
        }))
    }

    /// An empty cache per layer.
    pub fn new_cache(&self) -> Vec<KvCache> {
        self.model
            .layers
            .iter()
            .map(|b| match &b.mixer {
                Mixer::Attention(a) => a.window.map_or_else(KvCache::default, KvCache::windowed),
                Mixer::Linear(_) | Mixer::Mamba(_) | Mixer::ShortConv(_) => KvCache::default(),
            })
            .collect()
    }

    /// How many layers, from the first, have a cache of their own.
    pub(crate) fn own_caches(&self) -> usize {
        let shares = |m: &Mixer| matches!(m, Mixer::Attention(a) if a.k_proj.is_none());
        let layers = &self.model.layers;
        layers
            .iter()
            .position(|b| shares(&b.mixer))
            .unwrap_or(layers.len())
    }

    /// Whether layer `i` is a short convolution (LFM2).
    pub(crate) fn short_conv(&self, i: usize) -> bool {
        matches!(
            self.model.layers.get(i).map(|b| &b.mixer),
            Some(Mixer::ShortConv(_))
        )
    }

    /// Whether every layer is an attention layer (no recurrent or convolution state).
    pub(crate) fn attention_only(&self) -> bool {
        self.model
            .layers
            .iter()
            .all(|b| matches!(b.mixer, Mixer::Attention(_)))
    }

    /// Whether a [`Context`](crate::Context) of this model goes back to any position by itself.
    /// Models with sliding-window, recurrent or convolution layers need
    /// [checkpoints](crate::Context::checkpoint).
    pub fn rewinds_freely(&self) -> bool {
        self.config.qwen4.is_none()
            && self.model.layers.iter().all(|b| match &b.mixer {
                Mixer::Attention(a) => a.window.is_none(),
                _ => false,
            })
    }

    /// The factor between mlx-lm's cached keys and this model's for layer `layer` at
    /// `dtype`: YaRN's mscale where it is folded into the attention scale (float32), else 1.
    pub(crate) fn cached_key_factor(&self, layer: usize, dtype: DType) -> f32 {
        match self.model.layers.get(layer).map(|b| &b.mixer) {
            Some(Mixer::Attention(a)) if a.mscale != 1.0 && !a.explicit_mscale(dtype) => a.mscale,
            _ => 1.0,
        }
    }

    /// The logits `[B, L, vocab]` for tokens `[B, L]` with no cache, as mlx-lm's
    /// `model(inputs)`: for training and scoring, the keys and values are not kept.
    #[track_caller]
    pub fn forward_uncached(&self, tokens: &Array) -> Array {
        let mut cache = self.new_cache();
        for c in &mut cache {
            c.uncached = true;
        }
        self.forward(tokens, &mut cache)
    }

    /// The logits `[B, L, vocab]` for tokens `[B, L]` (integers) following the cached
    /// positions, which are extended. `cache` has one entry per layer
    /// ([`Model::new_cache`]); another length gives a failed array (and leaves the cache
    /// alone).
    ///
    /// Nothing is evaluated: errors surface at [`Array::check`] or [`Array::eval`].
    #[track_caller]
    pub fn forward(&self, tokens: &Array, cache: &mut [KvCache]) -> Array {
        if cache.len() != self.model.layers.len() {
            return mismatched_layers(cache.len(), self.model.layers.len());
        }
        if self.config.gemma.is_some() {
            return gemma::forward(self, tokens, cache);
        }
        self.forward_hidden(tokens, cache).0
    }

    /// [`Model::forward`], also giving the final hidden states `[B, L, hidden_size]` (after
    /// the final norm), which [`Model::logits`] and [`Model::mtp_forward`] take. Qwen 4's are
    /// its residual streams, `[B, L, streams · hidden_size]`.
    #[track_caller]
    pub fn forward_hidden(&self, tokens: &Array, cache: &mut [KvCache]) -> (Array, Array) {
        if cache.len() != self.model.layers.len() {
            let e = mismatched_layers(cache.len(), self.model.layers.len());
            return (e.clone(), e);
        }
        if self.config.gemma.is_some() {
            let h = gemma::hidden(self, tokens, cache);
            return (gemma::logits(self, &h), h);
        }
        if self.config.qwen4.is_some() {
            let h = qwen4::hidden(self, tokens, cache);
            return (self.logits(&h), h);
        }
        if let Some(stage) = &self.stage {
            return self.forward_stage(stage, tokens, causal(tokens), cache);
        }
        let h = self.decode(tokens, cache, false);
        (self.head(&h), h)
    }

    /// The logits `[B, 1, vocab]` after the last of `tokens`, as [`Model::forward`] gives them:
    /// the last layer's MLP and the head run for that position only.
    #[track_caller]
    pub(crate) fn last_logits(&self, tokens: &Array, cache: &mut [KvCache]) -> Array {
        if self.stage.is_some() || cache.len() != self.model.layers.len() {
            // A stage without the head gives zeros in place of the logits.
            return last_position(&self.forward(tokens, cache));
        }
        if self.config.gemma.is_some() || self.config.qwen4.is_some() {
            let (_, h) = self.forward_hidden(tokens, cache);
            return self.logits(&last_position(&h));
        }
        self.head(&self.decode(tokens, cache, true))
    }

    /// The final hidden states of the common architectures; with `last`, of the last position.
    #[track_caller]
    fn decode(&self, tokens: &Array, cache: &mut [KvCache], last: bool) -> Array {
        let mask = causal(tokens);
        let mut h = self.embed(tokens);
        let mut pending = None;
        let end = self.model.layers.len() - 1;
        for (i, (layer, c)) in self.model.layers.iter().zip(cache).enumerate() {
            let (next, mlp) = match self.grad_checkpoint && c.uncached {
                true => {
                    let fresh = c.clone();
                    recomputed(
                        &(layer.clone(), h, pending),
                        |e| (e.clone(), e),
                        move |(layer, h, pending): &(Block, Array, Option<Array>)| {
                            layer.forward(h, pending.as_ref(), mask, &mut fresh.clone())
                        },
                    )
                }
                false if last && i == end => {
                    let (x, mixed) = layer.mix(&h, pending.as_ref(), mask, c);
                    layer.finish(&last_position(&x), &last_position(&mixed))
                }
                false => layer.forward(&h, pending.as_ref(), mask, c),
            };
            (h, pending) = (next, Some(mlp));
        }
        add_norm(&h, pending.as_ref(), self.model.norm.get()).1
    }

    /// [`Model::forward`], also giving the outputs of decoder layers `ids` (0-indexed: each
    /// block's residual stream, before the final norm), concatenated along the features
    /// (`[B, L, ids.len() · hidden_size]`), as DFlash drafters read them. Pipelined models
    /// give a failed array for the features.
    #[track_caller]
    pub fn forward_layers(
        &self,
        tokens: &Array,
        cache: &mut [KvCache],
        ids: &[usize],
    ) -> (Array, Array) {
        if self.stage.is_some() {
            let failed = OpErrorKind::InvalidArgument("not supported for a pipelined model".into());
            let logits = self.forward(tokens, cache);
            return (logits, Array::failure("forward_layers", failed));
        }
        let (h, features) = self.decode_layers(tokens, cache, ids);
        (self.logits(&h), features)
    }

    /// [`forward_layers`](Self::forward_layers) with the final hidden states in place of the
    /// logits.
    #[track_caller]
    pub(crate) fn decode_layers(
        &self,
        tokens: &Array,
        cache: &mut [KvCache],
        ids: &[usize],
    ) -> (Array, Array) {
        if cache.len() != self.model.layers.len() {
            let e = mismatched_layers(cache.len(), self.model.layers.len());
            return (e.clone(), e);
        }
        let unsupported = |what: &str| {
            Array::failure(
                "forward_layers",
                nuvec::OpErrorKind::InvalidArgument(format!("not supported for {what}")),
            )
        };
        if let Some(&i) = ids.iter().find(|&&i| i >= self.model.layers.len()) {
            return (
                unsupported(&format!("layer {i}")),
                unsupported(&format!("layer {i}")),
            );
        }
        if self.config.gemma.is_some() {
            return gemma::hidden_with(self, tokens, cache, ids);
        }
        if self.config.qwen4.is_some() {
            return (qwen4::hidden(self, tokens, cache), unsupported("Qwen 4"));
        }
        let mask = causal(tokens);
        let mut h = self.embed(tokens);
        let mut pending = None;
        let mut outputs = vec![None; ids.len()];
        for (i, (layer, c)) in self.model.layers.iter().zip(cache).enumerate() {
            let (next, mlp) = layer.forward(&h, pending.as_ref(), mask, c);
            for (slot, _) in ids.iter().enumerate().filter(|&(_, &id)| id == i) {
                outputs[slot] = Some(next.add(&mlp));
            }
            (h, pending) = (next, Some(mlp));
        }
        let (_, h) = add_norm(&h, pending.as_ref(), self.model.norm.get());
        let features: Vec<Array> = outputs.into_iter().flatten().collect();
        (h, ops::concatenate(&features, -1))
    }

    /// One token of each of several sequences (`[B, 1]`), each with its own cache of any
    /// length. Every product with the weights runs once for all of them.
    #[track_caller]
    pub(crate) fn forward_together(
        &self,
        tokens: &Array,
        caches: &mut [&mut [KvCache]],
        hidden: crate::Hidden<'_>,
    ) -> crate::Step {
        use crate::Hidden;
        let ids = match hidden {
            Hidden::Layers(ids) => ids,
            _ => &[],
        };
        let (h, features) = if self.config.gemma.is_some() {
            gemma::hidden_together(self, tokens, caches, ids)
        } else if self.config.qwen4.is_some() {
            (qwen4::hidden_together(self, tokens, caches), Vec::new())
        } else {
            let stage = self.stage.as_ref();
            let (mut h, mut pending) = match stage {
                Some(stage) => self.stage_input(stage, tokens),
                None => (self.embed(tokens), None),
            };
            let range = stage.map_or(0..self.model.layers.len(), |s| s.layers());
            let mut positions = Positions::default();
            let mut outputs = vec![None; ids.len()];
            for i in range {
                let layer = &self.model.layers[i];
                let mut own: Vec<&mut KvCache> = caches.iter_mut().map(|c| &mut c[i]).collect();
                let (next, mlp) =
                    layer.forward_together(&h, pending.as_ref(), &mut own, &mut positions);
                for (slot, _) in ids.iter().enumerate().filter(|&(_, &id)| id == i) {
                    outputs[slot] = Some(next.add(&mlp));
                }
                (h, pending) = (next, Some(mlp));
            }
            if let Some(stage) = stage.filter(|s| !s.is_last()) {
                let (logits, h, _) = self.stage_output(stage, tokens, &h, pending);
                let hidden = matches!(hidden, Hidden::Last).then_some(h);
                return crate::Step { logits, hidden };
            }
            let (_, h) = add_norm(&h, pending.as_ref(), self.model.norm.get());
            (h, outputs.into_iter().flatten().collect())
        };
        let logits = self.logits(&h);
        let hidden = match hidden {
            Hidden::None => None,
            Hidden::Last => Some(h),
            Hidden::Layers(ids) if features.len() < ids.len() => Some(Array::failure(
                "forward_layers",
                OpErrorKind::InvalidArgument(format!("not given: the outputs of layers {ids:?}")),
            )),
            Hidden::Layers(_) => Some(ops::concatenate(&features, -1)),
        };
        crate::Step { logits, hidden }
    }

    /// Sets whether each block recomputes its activations in the backward pass instead of
    /// keeping them (mlx-lm's `grad_checkpoint`), for forward passes without a cache
    /// ([`Model::forward_uncached`], [`Model::forward_hidden_uncached`]): less memory for
    /// one more forward pass per block.
    pub fn set_grad_checkpoint(&mut self, on: bool) {
        self.grad_checkpoint = on;
    }

    /// One stage's part of [`Model::forward_hidden`]: the first stage embeds, the others
    /// receive the residual stream and the last layer's MLP output not yet added
    /// (`[B, L, 2·hidden]`, so the next layer fuses the addition as the whole model
    /// does); the local layers run; the stage then sends both on, or (rank 0) runs the norm
    /// and the head. A stage that sends returns zero logits of the head's shape, evaluated
    /// after its send; the send is attached to its last layer's cache, so prefill (which
    /// evaluates the caches) sends too.
    #[track_caller]
    fn forward_stage(
        &self,
        stage: &crate::pipeline::Stage,
        tokens: &Array,
        mask: AttentionMask<'_>,
        cache: &mut [KvCache],
    ) -> (Array, Array) {
        let (mut h, mut pending) = self.stage_input(stage, tokens);
        let layers = stage.layers();
        for (layer, c) in self.model.layers[layers.clone()]
            .iter()
            .zip(&mut cache[layers.clone()])
        {
            let (next, mlp) = layer.forward(&h, pending.as_ref(), mask, c);
            (h, pending) = (next, Some(mlp));
        }
        if stage.is_last() {
            let (_, h) = add_norm(&h, pending.as_ref(), self.model.norm.get());
            return (self.head(&h), h);
        }
        let (logits, h, sent) = self.stage_output(stage, tokens, &h, pending);
        if let Some(c) = cache.get_mut(layers.end - 1) {
            c.attach(&sent);
        }
        (logits, h)
    }

    /// A stage's input: the first stage's embeddings, or the residual stream and the
    /// previous layer's MLP output received from the stage before (`[B, L, 2·hidden]`).
    #[track_caller]
    fn stage_input(
        &self,
        stage: &crate::pipeline::Stage,
        tokens: &Array,
    ) -> (Array, Option<Array>) {
        if stage.is_first() {
            return (self.embed(tokens), None);
        }
        let shape = tokens.shape();
        let hidden = self.config.hidden_size as i32;
        let wire = [shape[0], shape.get(1).copied().unwrap_or(1), 2 * hidden];
        let got = nuvec::distributed::recv(
            wire,
            stage.activations(),
            stage.previous(),
            Some(stage.group()),
        );
        let parts = got.split(2, -1);
        (parts[0].clone(), Some(parts[1].clone()))
    }

    /// A non-last stage's output: sends the residual stream and the last layer's MLP output
    /// on, and gives zero logits of the head's shape and the residual stream, both
    /// evaluated after the send, and the send.
    #[track_caller]
    fn stage_output(
        &self,
        stage: &crate::pipeline::Stage,
        tokens: &Array,
        h: &Array,
        pending: Option<Array>,
    ) -> (Array, Array, Array) {
        let pending = pending.expect("a stage runs at least one layer");
        let wire = nuvec::ops::concatenate(&[h.clone(), pending], -1);
        let sent = nuvec::distributed::send(&wire, stage.next(), Some(stage.group()));
        let shape = tokens.shape();
        let logits = nuvec::ops::zeros(
            [
                shape[0],
                shape.get(1).copied().unwrap_or(1),
                self.config.vocab_size as i32,
            ],
            stage.activations(),
        );
        let after = |a: &Array| nuvec::ops::depends(a, std::slice::from_ref(&sent));
        (after(&logits), after(h), sent)
    }

    /// The token embeddings of `tokens` (not evaluated), times Granite 4's
    /// `embedding_multiplier`.
    /// The embedding table's rows times the embedding module's own scale (Gemma: √hidden,
    /// mlx-lm's `embed_scale`; not Granite's multiplier), as DFlash drafters embed.
    pub(crate) fn draft_embed(&self, tokens: &Array) -> Array {
        let h = self.model.embed_tokens.forward(tokens);
        match &self.config.gemma {
            Some(g) => h.multiply(g.embed_scale),
            None => h,
        }
    }

    pub(crate) fn embed(&self, tokens: &Array) -> Array {
        let h = self.model.embed_tokens.forward(tokens);
        match self.config.granite {
            Some(g) => h.multiply(f64::from(g.embedding_multiplier)),
            None => h,
        }
    }

    pub(crate) fn set_stage(&mut self, stage: crate::pipeline::Stage) {
        self.stage = Some(stage);
    }

    pub(crate) fn stage_ref(&self) -> Option<&crate::pipeline::Stage> {
        self.stage.as_ref()
    }

    /// Replaces every weight outside `stage` by an unloaded placeholder of its shape and
    /// dtype (no memory).
    pub(crate) fn drop_outside(&mut self, stage: &crate::pipeline::Stage) -> Result<()> {
        let tied = self.config.tie_word_embeddings;
        let blank: std::collections::BTreeMap<String, Array> = self
            .parameters()
            .into_iter()
            .filter(|(name, _)| !crate::pipeline::in_stage(name, stage, tied))
            .map(|(name, a)| {
                let shape: Vec<usize> = a.shape().iter().map(|&d| d as usize).collect();
                (name, placeholder(&shape, a.dtype()))
            })
            .collect();
        nuvec_nn::Module::load_weights_partial(self, blank)
    }

    /// The logits of final hidden states ([`Model::forward_hidden`]): the output head, after
    /// Qwen 4's last mix of its streams and with Gemma's soft cap.
    #[track_caller]
    pub fn logits(&self, hidden: &Array) -> Array {
        match self.config.gemma {
            Some(_) => gemma::logits(self, hidden),
            None => self.head(&self.head_input(hidden)),
        }
    }

    /// What the output head reads of final hidden states: Qwen 4's mix of them, else they.
    #[track_caller]
    pub(crate) fn head_input(&self, hidden: &Array) -> Array {
        match self.config.qwen4 {
            Some(_) => qwen4::mixed(self, hidden),
            None => hidden.clone(),
        }
    }

    /// The final hidden states `[B, L, hidden_size]` of tokens `[B, L]` with no cache (as
    /// [`Model::forward_uncached`]): for losses over [`Model::token_losses`].
    #[track_caller]
    pub fn forward_hidden_uncached(&self, tokens: &Array) -> Array {
        let mut cache = self.new_cache();
        cache.iter_mut().for_each(KvCache::forget);
        self.forward_hidden(tokens, &mut cache).1
    }

    /// The cross entropy of [`Model::logits`] of final hidden states `[..., hidden_size]`
    /// against next tokens `targets` (`hidden`'s shape without the last axis), per token, in
    /// the logits' dtype: `nn.losses.cross_entropy(model.logits(hidden), targets)`. Computed
    /// in row chunks ([`nuvec::fast::linear_cross_entropy`]), so the `[..., vocab]` logits
    /// never exist, for dense, quantized and tied heads; a LoRA or vocabulary-sharded head
    /// computes the full logits.
    #[track_caller]
    pub fn token_losses(&self, hidden: &Array, targets: &Array) -> Array {
        let hidden = &self.head_input(hidden);
        let cap = self
            .config
            .gemma
            .as_ref()
            .and_then(|g| g.final_logit_softcap);
        let capped = move |z: Array| match cap {
            Some(c) => nuvec_nn::logit_softcap(&z, c),
            None => z,
        };
        let chunked = |weights: Vec<Array>, head: Box<HeadFn>| {
            nuvec::fast::linear_cross_entropy(
                hidden,
                targets,
                &weights,
                move |x, w| capped(head(x, w)),
                None,
            )
        };
        let quantized = |q: nuvec::Quantized, bias: Option<Array>| {
            let (quant, with_biases) = (q.quant, q.biases.is_some());
            let mut weights = vec![q.weight, q.scales];
            weights.extend(q.biases);
            let with_bias = bias.is_some();
            weights.extend(bias);
            chunked(
                weights,
                Box::new(move |x, w| {
                    let biases = with_biases.then(|| w[2].clone());
                    let q = nuvec::Quantized::new(w[0].clone(), w[1].clone(), biases, quant);
                    let z = x.quantized_matmul(&q, true);
                    match with_bias {
                        true => z + &w[w.len() - 1],
                        false => z,
                    }
                }),
            )
        };
        let dense = |weight: Array, bias: Option<Array>| {
            let with_bias = bias.is_some();
            let mut weights = vec![weight];
            weights.extend(bias);
            chunked(
                weights,
                Box::new(move |x, w| {
                    let z = x.matmul(&w[0].t());
                    match with_bias {
                        true => z + &w[1],
                        false => z,
                    }
                }),
            )
        };
        if self.sharding.is_some() && self.vocab_sharded {
            return self.unchunked_losses(hidden, targets);
        }
        match (&self.lm_head, &self.model.embed_tokens) {
            (Some(Projection::Dense(l)), _) => dense(
                l.weight.value().clone(),
                l.bias.as_ref().map(|b| b.value().clone()),
            ),
            (Some(Projection::Quantized(q)), _) => {
                quantized(q.quantized(), q.bias.as_ref().map(|b| b.value().clone()))
            }
            (Some(Projection::Lora(_)), _) => self.unchunked_losses(hidden, targets),
            (None, TokenEmbedding::Dense(e)) => dense(e.weight.value().clone(), None),
            (None, TokenEmbedding::Quantized(q)) => quantized(q.quantized(), None),
        }
    }

    /// [`Model::token_losses`] over the full logits.
    #[track_caller]
    fn unchunked_losses(&self, hidden: &Array, targets: &Array) -> Array {
        let logits = self.logits(hidden);
        nuvec::fast::cross_entropy(&logits, targets).astype(logits.dtype())
    }

    /// The output head on the final hidden states.
    #[track_caller]
    pub(crate) fn head(&self, h: &Array) -> Array {
        let logits = self.raw_head(h);
        // Granite 4's logits are divided by its `logits_scaling`.
        match self.config.granite {
            Some(g) => logits.divide(f64::from(g.logits_scaling)),
            None => logits,
        }
    }

    /// The output head alone (`lm_head` or the tied embedding; every rank's vocabulary rows
    /// when sharded), without Granite's scaling or Gemma's soft cap: what DFlash drafters
    /// read.
    pub(crate) fn raw_head(&self, h: &Array) -> Array {
        let logits = match &self.lm_head {
            Some(head) => head.forward(h),
            None => self.model.embed_tokens.as_linear(h),
        };
        match (&self.sharding, self.vocab_sharded) {
            // Every rank's vocabulary rows, joined along the last axis (the gather joins
            // along the first).
            (Some(g), true) => {
                let d = logits.ndim();
                let front: Vec<usize> = std::iter::once(d - 1).chain(0..d - 1).collect();
                let back: Vec<usize> = (1..d).chain(std::iter::once(0)).collect();
                let gathered = nuvec::distributed::all_gather(&logits.transpose(front), Some(g));
                gathered.transpose(back)
            }
            _ => logits,
        }
    }
}

/// The failed array of a forward pass given a cache of `got` layers for a model of
/// `layers`, located at the caller of `forward`.
#[track_caller]
fn mismatched_layers(got: usize, layers: usize) -> Array {
    Array::failure(
        "forward",
        nuvec::OpErrorKind::InvalidArgument(format!(
            "a cache of {got} layers for a model of {layers}"
        )),
    )
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// Growing a cache keeps `old`'s kept positions, appends `new` and pads with zeros, in
    /// every dtype, on the CPU and the GPU (the padding is a broadcast zero, written by the
    /// concatenation).
    #[test]
    fn grow_keeps_appends_and_pads_with_zeros() {
        let devices = [
            Some(nuvec::Device::cpu()),
            nuvec::metal::is_available().then(|| nuvec::Device::gpu(0)),
        ];
        for device in devices.into_iter().flatten() {
            nuvec::with_stream(nuvec::Stream::default_for(device), || {
                for dtype in [DType::F32, DType::F16, DType::BF16] {
                    let old = ops::arange(0.0, 24.0, 1.0)
                        .reshape([1, 2, 6, 2])
                        .astype(dtype);
                    let new = ops::arange(100.0, 104.0, 1.0)
                        .reshape([1, 2, 1, 2])
                        .astype(dtype);
                    let grown = grow(Some(old), (1, 4), &new, 3);
                    assert_eq!(grown.shape(), [1, 2, 7, 2]);
                    assert_eq!(grown.dtype(), dtype);
                    let got = grown.astype(DType::F32).to_vec::<f32>().unwrap();
                    let head = |h: f32| {
                        let base = h * 12.0;
                        let mut row: Vec<f32> = (2..8).map(|i| base + i as f32).collect();
                        row.extend([100.0 + 2.0 * h, 101.0 + 2.0 * h]);
                        row.extend([0.0; 6]);
                        row
                    };
                    let want: Vec<f32> = [head(0.0), head(1.0)].concat();
                    assert_eq!(got, want, "{dtype:?} on {device:?}");
                    // No kept positions and no padding: `new` alone.
                    let alone = grow(None, (0, 0), &new, 0);
                    assert_eq!(alone.shape(), new.shape());
                }
            });
        }
    }

    /// A model of the `qwen3_f32` fixture, or `None` without a Metal device.
    /// A position's bytes are the full-attention pools' bytes per position once a
    /// sequence brought them (windows, K = V and Gated DeltaNet layers included).
    /// Attention over a quantized cache equals the fused kernel over the dequantized cache
    /// (within float tolerance): grouped queries, causal prefill and one-query decode,
    /// sliding windows and sinks (which mlx-lm's quantized path refuses).
    #[test]
    fn quantized_attention_equals_the_dequantized_reference() {
        use nuvec::random::{key, normal};
        if !nuvec::metal::is_available() {
            return;
        }
        let _gpu = nuvec::Stream::default_for(nuvec::Device::gpu(0));
        nuvec::set_default_stream(_gpu);
        let (b, hq, hkv, d, s) = (1, 4, 2, 64, 40);
        let quant = KvQuant {
            bits: 8,
            group_size: 32,
            start: 0,
            rotate: false,
        };
        let k = normal([b, hkv, s, d], DType::F32, 0.0, 1.0, &key(1));
        let v = normal([b, hkv, s, d], DType::F32, 0.0, 1.0, &key(2));
        let sinks = normal([hq], DType::F32, 0.0, 1.0, &key(3));
        let triple = |a: &Array| {
            let q = a.quantize(quant.quant());
            [
                q.weight.clone(),
                q.scales.clone(),
                q.biases.clone().unwrap(),
            ]
        };
        let (kq, vq) = (triple(&k), triple(&v));
        let deq = |t: &[Array; 3]| {
            let q = nuvec::Quantized::affine(t[0].clone(), t[1].clone(), t[2].clone(), 32, 8);
            q.dequantize(DType::F32)
        };
        let (kd, vd) = (deq(&kq), deq(&vq));
        for l in [1, 6] {
            let q = normal([b, hq, l, d], DType::F32, 0.0, 1.0, &key(4));
            for window in [None, Some(9)] {
                for with_sinks in [false, true] {
                    let mask = if l > 1 {
                        AttentionMask::Causal
                    } else {
                        AttentionMask::None
                    };
                    let sinks = with_sinks.then_some(&sinks);
                    let got = quantized_attention(
                        &q,
                        (&kq, &vq, quant),
                        0.125,
                        mask,
                        (hkv, window, sinks),
                    );
                    let mut options: fast::AttentionOptions<'_> = mask.into();
                    if let Some(w) = window {
                        options = fast::AttentionOptions::causal().window(w);
                    }
                    let want = fast::scaled_dot_product_attention(
                        &q,
                        &kd,
                        &vd,
                        0.125,
                        &options.sinks(sinks),
                    );
                    let (g, w) = (got.to_vec::<f32>().unwrap(), want.to_vec::<f32>().unwrap());
                    let diff = g
                        .iter()
                        .zip(&w)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0, f32::max);
                    assert!(
                        diff < 1e-4,
                        "L={l} window {window:?} sinks {with_sinks}: {diff}"
                    );
                }
            }
        }
        // A draft tree of 6 rows (root, two children, two grandchildren under the first, one
        // under the second) over the quantized cache, as `Attention::forward_kv` passes it:
        // the tree's mask (window folded in) and no window.
        let l = 6;
        let parents = [0usize, 0, 0, 1, 1, 2];
        let mut depth = vec![0i32; l];
        let mut ancestors = vec![false; l * l];
        for i in 0..l {
            let mut a = i;
            loop {
                ancestors[i * l + a] = true;
                if a == 0 {
                    break;
                }
                depth[i] += 1;
                a = parents[a];
            }
        }
        let tree = TreeMask::new(
            Array::from_slice(&depth, [l as i32]),
            Array::from_slice(&ancestors, [l as i32, l as i32]),
            (s - l as i32) as usize,
        );
        let q = normal([b, hq, l as i32, d], DType::F32, 0.0, 1.0, &key(5));
        for window in [None, Some(9)] {
            for with_sinks in [false, true] {
                let sinks = with_sinks.then_some(&sinks);
                let mask = tree.mask(s - l as i32, s, window);
                let got = quantized_attention(
                    &q,
                    (&kq, &vq, quant),
                    0.125,
                    AttentionMask::Array(&mask),
                    (hkv, None, sinks),
                );
                let options =
                    fast::AttentionOptions::from(AttentionMask::Array(&mask)).sinks(sinks);
                let want = fast::scaled_dot_product_attention(&q, &kd, &vd, 0.125, &options);
                let (g, w) = (got.to_vec::<f32>().unwrap(), want.to_vec::<f32>().unwrap());
                let diff = g
                    .iter()
                    .zip(&w)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0, f32::max);
                assert!(
                    diff < 1e-4,
                    "tree, window {window:?} sinks {with_sinks}: {diff}"
                );
            }
        }
    }

    /// The attention equals mlx-lm's `quantized_scaled_dot_product_attention` bit for bit on
    /// the GPU the fixture was recorded on (within float tolerance elsewhere): grouped
    /// queries, one query and a causal prefill, float32 and bfloat16, 8 and 4 bits.
    #[test]
    fn quantized_attention_equals_mlx_lm() {
        if !nuvec::metal::is_available() {
            return;
        }
        nuvec::set_default_stream(nuvec::Stream::default_for(nuvec::Device::gpu(0)));
        let recorded =
            nuvec::metal::device_info().is_some_and(|d| d.architecture == "applegpu_g16s");
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/kv_quant_attention.safetensors");
        let t = nuvec_io::load_safetensors(path).unwrap().tensors;
        for dt in ["f32", "bf16"] {
            for bits in [8, 4] {
                for l in [1, 6] {
                    let tag = format!("{dt}_b{bits}_l{l}");
                    let get = |k: &str| t[&format!("{tag}_{k}")].clone();
                    let k = [get("k0"), get("k1"), get("k2")];
                    let v = [get("v0"), get("v1"), get("v2")];
                    let quant = KvQuant {
                        bits,
                        group_size: 32,
                        start: 0,
                        rotate: false,
                    };
                    let mask = if l > 1 {
                        AttentionMask::Causal
                    } else {
                        AttentionMask::None
                    };
                    // mlx-lm's bits: the composition; the default paths (one row's kernel,
                    // several rows' fused attention) within float tolerance of them.
                    let run = || {
                        quantized_attention(
                            &get("q"),
                            (&k, &v, quant),
                            0.125,
                            mask,
                            (2, None, None),
                        )
                    };
                    let fused = run();
                    let tol = if dt == "f32" { 1e-5 } else { 2e-2 };
                    let (f, o) = (
                        fused.astype(DType::F32).to_vec::<f32>().unwrap(),
                        get("out").astype(DType::F32).to_vec::<f32>().unwrap(),
                    );
                    let d = f
                        .iter()
                        .zip(&o)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0, f32::max);
                    assert!(d < tol, "{tag}: fused {d} from mlx-lm");
                    let got = quantized_attention_composed(
                        &get("q"),
                        (&k, &v, quant),
                        0.125,
                        mask,
                        (2, None, None),
                    );
                    let (g, w) = (
                        got.astype(DType::F32).to_vec::<f32>().unwrap(),
                        get("out").astype(DType::F32).to_vec::<f32>().unwrap(),
                    );
                    let d = g
                        .iter()
                        .zip(&w)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0, f32::max);
                    if recorded {
                        assert!(
                            g.iter().zip(&w).all(|(a, b)| a.to_bits() == b.to_bits()),
                            "{tag}: differs from mlx-lm by {d}"
                        );
                    } else {
                        assert!(d < 1e-2, "{tag}: {d} from mlx-lm");
                    }
                }
            }
        }
    }

    /// Rotation takes head sizes with a Hadamard transform (`m · 2^k`, `m` in 1, 12, 20, 28).
    #[test]
    fn rotated_kv_quantization_checks_head_sizes() {
        let quant = |group_size| KvQuant {
            group_size,
            rotate: true,
            ..Default::default()
        };
        for d in [64, 128, 256, 96] {
            assert!(quant(32).validate_heads([d, d]).is_ok(), "{d}");
        }
        assert!(quant(32).validate_heads([160, 160]).is_ok(), "20 · 8");
        assert!(quant(32).validate_heads([224, 224]).is_ok(), "28 · 8");
        assert!(
            quant(32).validate_heads([288, 288]).is_err(),
            "288 = 9 · 32"
        );
        assert!(
            quant(64).validate_heads([96, 96]).is_err(),
            "group 64 of 96"
        );
        let plain = KvQuant {
            group_size: 32,
            ..Default::default()
        };
        assert!(plain.validate_heads([288, 288]).is_ok());
    }

    pub(crate) fn fixture_model(name: &str) -> Option<Model> {
        nuvec::set_default_stream(nuvec::Stream::default_for(nuvec::Device::gpu(0)));
        if (&Array::from(1.0f32) + 1.0).eval().is_err() {
            eprintln!("skipped: no Metal device");
            return None;
        }
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures")
            .join(name);
        Some(crate::load_model(dir).unwrap())
    }

    /// `token_losses` (row chunks) equals the losses of the full logits, with their
    /// hidden-state gradients, for dense, quantized, tied and soft-capped heads.
    #[test]
    fn token_losses_equal_the_full_logits_losses() {
        // Dense untied, quantized untied, quantized tied, dense tied with a soft cap.
        for name in ["qwen3_f32", "qwen3_moe_q4", "qwen2_q4", "gemma4_e_f32"] {
            let Some(model) = fixture_model(name) else {
                return;
            };
            let v = model.config.vocab_size as i32;
            let ids: Vec<i32> = (0..74).map(|i| i * 7 % v).collect();
            let tokens = Array::from_slice(&ids, [2, 37]);
            let hidden = model.forward_hidden_uncached(&tokens.i((.., 0..36)));
            let targets = tokens.i((.., 1..37)).astype(DType::I32);
            let cot = ops::arange(0, 72, 1)
                .astype(DType::F32)
                .divide(72.0)
                .reshape([2, 36]);
            let run = |chunked: bool| {
                nuvec::vjp(
                    |h: &Array| match chunked {
                        true => model.token_losses(h, &targets),
                        false => model.unchunked_losses(h, &targets),
                    },
                    &hidden,
                    &cot.astype(hidden.dtype()),
                )
                .unwrap()
            };
            let ((l1, g1), (l2, g2)) = (run(true), run(false));
            for (what, a, b) in [("losses", &l1, &l2), ("hidden gradient", &g1, &g2)] {
                let tol = if a.dtype() == DType::F32 { 1e-4 } else { 3e-2 };
                let d = a
                    .subtract(b)
                    .abs()
                    .max(..)
                    .astype(DType::F32)
                    .item::<f32>()
                    .unwrap();
                let m = b
                    .abs()
                    .max(..)
                    .astype(DType::F32)
                    .item::<f32>()
                    .unwrap()
                    .max(1e-3);
                assert!(
                    d <= tol * m,
                    "{name} {what}: max difference {d} (scale {m})"
                );
            }
        }
    }
}
