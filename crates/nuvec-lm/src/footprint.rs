//! Memory a model needs before it is loaded, from its configuration and weight headers.
use crate::config::LayerType;
use crate::inspection::{Readiness, inspect};
use crate::{Config, GenerateOptions, KvQuant};
use nuvec::{DType, Error, Result, fast};
use nuvec_io::safetensors_layout;

/// Peak memory of generating `context` positions with one sequence, in bytes: what
/// [`nuvec::memory::peak_memory`] reports from loading on, on this device. Weights, cache
/// and states are exact; the scratch is modelled on the Metal scheduler's measured peaks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct MemoryFootprint {
    /// Weights, mapped or copied. Qwen 4's n-gram tables stay in their files.
    pub weights: u64,
    /// Attention keys and values for `context` positions, in the cache's growth steps, and
    /// Qwen 4's index of the keys.
    pub kv: u64,
    /// Convolution and recurrent states (Gated DeltaNet, Mamba-2, short convolutions,
    /// n-grams).
    pub recurrent: u64,
    /// Activations of the largest prefill step.
    pub scratch: u64,
    /// The sum of the above.
    pub total: u64,
    /// Key and value bytes per position of the full-attention layers.
    pub kv_per_token: u64,
}

impl MemoryFootprint {
    /// Versioned machine-readable form.
    pub fn to_json(&self) -> String {
        format!(
            r#"{{"version":1,"weights":{},"kv":{},"recurrent":{},"scratch":{},"total":{},"kv_per_token":{}}}"#,
            self.weights, self.kv, self.recurrent, self.scratch, self.total, self.kv_per_token
        )
    }
}

/// [`footprint_with`] with the default [`GenerateOptions`].
pub fn footprint(model: &str, context: usize) -> Result<MemoryFootprint> {
    footprint_with(model, context, &GenerateOptions::default())
}

/// The memory of generating `context` positions (prompt and output) with `model` (a
/// directory or cached Hub id, as [`crate::inspect`]), honouring `options`' `prefill_step`
/// and `kv_quant`. Reads `config.json` and the weight headers only.
pub fn footprint_with(
    model: &str,
    context: usize,
    options: &GenerateOptions,
) -> Result<MemoryFootprint> {
    let report = inspect(model)?;
    if report.model != Readiness::Ready {
        let cause = report
            .issues
            .iter()
            .find(|i| i.file != "tokenizer.json")
            .map_or_else(
                || format!("{:?}", report.model),
                |i| format!("{}: {}", i.file, i.cause),
            );
        return Err(Error::InvalidArgument(format!("{model}: {cause}")));
    }
    let config = Config::from_file(report.directory.join("config.json"))?;
    let dtype = activations(&report.directory)?;
    let weights = report.mapped + report.copied;
    Ok(estimate(&config, dtype, weights, context, options))
}

/// The activations' dtype: the embedding's output (its scales when quantized).
fn activations(dir: &std::path::Path) -> Result<DType> {
    let float = |d: DType| matches!(d, DType::F16 | DType::BF16 | DType::F32);
    let mut found = None;
    for path in crate::model_files(dir)? {
        let (tensors, _) = safetensors_layout(&path, |_| true)?;
        for t in tensors {
            let rank = match t.name.rsplit_once("embed_tokens.") {
                Some((_, "scales")) => 0,
                Some((_, "weight")) => 1,
                _ if t.name.ends_with("norm.weight") => 2,
                _ => continue,
            };
            if float(t.dtype) && found.is_none_or(|(r, _)| rank < r) {
                found = Some((rank, t.dtype));
            }
        }
    }
    Ok(found.map_or(DType::BF16, |(_, d)| d))
}

/// What one layer's cache holds.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Kind {
    /// Keys and values of `bytes` per position, over a window or all positions.
    Keys { bytes: usize, window: Option<usize> },
    /// Keys and values read from an earlier layer.
    Shared,
    /// A fixed recurrent state of `bytes`.
    State { bytes: usize },
}

/// Per layer, what its cache holds, in `dtype`.
fn layers(c: &Config, dtype: DType) -> Vec<Kind> {
    let size = dtype.size();
    (0..c.num_hidden_layers)
        .map(|i| {
            let window = c.layer_windows.get(i).copied().flatten();
            match c
                .layer_types
                .get(i)
                .copied()
                .unwrap_or(LayerType::Attention)
            {
                LayerType::Attention => {
                    let kv = match &c.gemma {
                        Some(g)
                            if g.first_shared(c.num_hidden_layers) <= i
                                && g.kv_shared_layers > 0 =>
                        {
                            return Kind::Shared;
                        }
                        Some(g) if window.is_none() => {
                            let heads = match g.k_eq_v {
                                true => g.global_kv_heads,
                                false => c.num_key_value_heads,
                            };
                            heads * g.global_head_dim
                        }
                        _ => c.num_key_value_heads * c.head_dim,
                    };
                    Kind::Keys {
                        bytes: 2 * kv * size,
                        window,
                    }
                }
                LayerType::Linear => {
                    let Some(l) = c.linear_attention else {
                        return Kind::State { bytes: 0 };
                    };
                    let channels =
                        2 * l.key_heads * l.key_head_dim + l.value_heads * l.value_head_dim;
                    Kind::State {
                        bytes: (l.conv_kernel - 1) * channels * size
                            + l.value_heads * l.value_head_dim * l.key_head_dim * 4,
                    }
                }
                LayerType::Mamba => {
                    let Some(m) = c.granite.map(|g| g.mamba) else {
                        return Kind::State { bytes: 0 };
                    };
                    let inner = m.heads * m.head_dim;
                    Kind::State {
                        bytes: (m.conv_kernel - 1) * (inner + 2 * m.groups * m.state) * size
                            + inner * m.state * 4,
                    }
                }
                LayerType::ShortConv => Kind::State {
                    bytes: c
                        .lfm2
                        .map_or(0, |l| (l.conv_kernel - 1) * c.hidden_size * size),
                },
            }
        })
        .collect()
}

/// Positions added to a cache at a time and kept beyond a window ([`crate::KvCache`]'s).
const STEP: usize = 256;

/// The largest buffer, in positions, a layer's cache holds over a generation of `context`
/// positions prefilled `step` at a time.
fn capacity(window: Option<usize>, context: usize, step: usize) -> usize {
    let keep = window.map(|w| w.saturating_sub(1) + STEP);
    let (mut prev, mut start, mut cap, mut peak) = (0, 0, 0, 0);
    let mut write = |l: usize| {
        let end = prev + l;
        let excess = keep.is_some_and(|k| prev - start > k + 2 * STEP);
        if end - start > cap || excess {
            let from = keep.map_or(start, |k| prev.saturating_sub(k).max(start));
            let n = prev - from + l;
            cap = match keep {
                Some(_) => n.next_multiple_of(STEP) + STEP,
                None => crate::model::roomy(n),
            };
            start = from;
            peak = peak.max(cap);
        }
        prev = end;
    };
    let prompt = context.saturating_sub(1);
    let mut done = 0;
    while done < prompt {
        let n = (prompt - done).min(step);
        write(n);
        done += n;
    }
    if context > 0 {
        write(1);
    }
    peak
}

/// The bytes of one sequence's state, from the configuration alone.
#[derive(Debug, Clone)]
pub(crate) struct StateSize {
    /// What layers hold, and how many hold the same.
    layers: Vec<(Kind, usize)>,
    /// Bytes per element of the activations.
    element: usize,
    /// Of Qwen 4's key indexes: how many, the bytes of a row, and the keys per block.
    index: Option<(usize, usize, usize)>,
    /// Of Qwen 4's n-gram layers.
    ngrams: usize,
}

/// What one layer's state takes, in bytes.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct LayerBytes {
    /// A position's keys and values.
    pub(crate) position: usize,
    /// Qwen 4's index of all keys.
    pub(crate) index: usize,
    /// The state that every step replaces.
    pub(crate) replaced: usize,
}

/// What `model`'s layers hold, as loaded, and the activations' dtype.
fn loaded(model: &crate::Model) -> (Vec<Kind>, DType) {
    let (dtype, keys) = model.kv_layer_bytes();
    let mut kinds = layers(&model.config, dtype);
    for (kind, own) in kinds.iter_mut().zip(keys) {
        if let Kind::Keys { bytes, .. } = kind {
            *bytes = own;
        }
    }
    (kinds, dtype)
}

/// The bytes of a position whose `bytes` of keys and values are quantized: codes, and a scale
/// and a bias per group.
fn stored(bytes: usize, element: usize, quant: Option<KvQuant>) -> usize {
    let Some(q) = quant else { return bytes };
    let elements = bytes / element;
    elements * q.bits.unsigned_abs() as usize / 8
        + elements / q.group_size.unsigned_abs().max(1) as usize * 2 * element
}

/// What each layer of `model` takes at `context` positions. `quant` gives the quantization of
/// a layer's keys and values.
pub(crate) fn by_layer(
    model: &crate::Model,
    context: usize,
    quant: impl Fn(usize) -> Option<KvQuant>,
) -> Vec<LayerBytes> {
    let (kinds, dtype) = loaded(model);
    let size = StateSize::with(&model.config, dtype, Vec::new());
    let index = size.index.map_or(0, |(_, row, ratio)| {
        (size.indexed(context, context) + ratio) * row
    });
    let ngrams = model.config.qwen4.as_ref().and_then(|q| q.ngrams.as_ref());
    let layer = |(i, kind)| {
        let mut layer = match kind {
            Kind::Keys { bytes, .. } => LayerBytes {
                position: stored(bytes, dtype.size(), quant(i)),
                index,
                replaced: 0,
            },
            Kind::State { bytes } => LayerBytes {
                replaced: bytes,
                ..LayerBytes::default()
            },
            Kind::Shared => LayerBytes::default(),
        };
        if let Some(n) = ngrams.filter(|n| n.layers.contains(&i)) {
            layer.replaced += size.ngrams / n.layers.len();
        }
        layer
    };
    kinds.into_iter().enumerate().map(layer).collect()
}

impl StateSize {
    fn new(c: &Config, dtype: DType) -> Self {
        Self::with(c, dtype, layers(c, dtype))
    }

    /// Of `model` as loaded: a shard has part of the heads. Of a pipeline, all stages'.
    pub(crate) fn of(model: &crate::Model) -> Self {
        let (kinds, dtype) = loaded(model);
        Self::with(&model.config, dtype, kinds)
    }

    fn with(c: &Config, dtype: DType, kinds: Vec<Kind>) -> Self {
        let element = dtype.size();
        let mut layers: Vec<(Kind, usize)> = Vec::new();
        for kind in kinds {
            match layers.iter_mut().find(|(k, _)| *k == kind) {
                Some((_, n)) => *n += 1,
                None => layers.push((kind, 1)),
            }
        }
        let q = c.qwen4.as_ref();
        let index = q.map(|q| {
            let attention = c.layer_types.iter().filter(|t| **t == LayerType::Attention);
            (attention.count(), q.index.head_dim * element, q.index.ratio)
        });
        let ngrams = q.and_then(|q| Some((q, q.ngrams.as_ref()?))).map(|(q, n)| {
            let conv = (n.conv_kernel - 1) * n.size * q.streams * c.hidden_size * element;
            n.layers.len() * (conv + (n.size - 1) * 8)
        });
        Self {
            layers,
            element,
            index,
            ngrams: ngrams.unwrap_or(0),
        }
    }

    /// The most bytes at `context` positions of keys and values, and of recurrent states.
    fn parts(&self, context: usize, options: &GenerateOptions) -> (usize, usize) {
        let step = options.prefill_step.max(1);
        let quant = options.kv_quant.filter(|q| context > q.start);
        let (mut kv, mut recurrent) = (0, self.ngrams);
        for &(kind, n) in &self.layers {
            match kind {
                Kind::Keys { bytes, window } => {
                    kv += n * stored(bytes, self.element, quant) * capacity(window, context, step);
                }
                Kind::State { bytes } => recurrent += n * bytes,
                Kind::Shared => {}
            }
        }
        if let Some((n, row, _)) = self.index {
            kv += n * self.indexed(context, step) * row;
        }
        (kv, recurrent)
    }

    /// The rows of one of Qwen 4's key indexes: every key, and one per block.
    fn indexed(&self, context: usize, step: usize) -> usize {
        let rows = capacity(None, context, step);
        rows + self
            .index
            .map_or(0, |(_, _, ratio)| capacity(None, rows / ratio, step))
    }

    /// The most bytes at `context` positions.
    pub(crate) fn bytes(&self, context: usize, options: &GenerateOptions) -> usize {
        let (kv, recurrent) = self.parts(context, options);
        kv + recurrent
    }

    /// Key and value bytes per position of the layers without a window.
    fn per_position(&self) -> usize {
        let full = |&(kind, n): &(Kind, usize)| match kind {
            Kind::Keys {
                bytes,
                window: None,
            } => n * bytes,
            _ => 0,
        };
        self.layers.iter().map(full).sum()
    }
}

fn estimate(
    c: &Config,
    dtype: DType,
    weights: u64,
    context: usize,
    options: &GenerateOptions,
) -> MemoryFootprint {
    let step = options.prefill_step.max(1);
    let state = StateSize::new(c, dtype);
    let (kv, recurrent) = state.parts(context, options);
    let scratch = scratch(c, dtype.size(), step.min(context.saturating_sub(1)).max(1))
        + attention(c, dtype, context, step);
    let [kv, recurrent, scratch] = [kv, recurrent, scratch].map(|b| b as u64);
    MemoryFootprint {
        weights,
        kv,
        recurrent,
        scratch,
        total: weights + kv + recurrent + scratch,
        kv_per_token: state.per_position() as u64,
    }
}

/// The largest scratch of one attention call over a prefill of `context − 1` positions in
/// steps of `step` ([`nuvec::fast::plan_attention`]'s: score matrices where no fused kernel
/// covers the head size).
fn attention(c: &Config, dtype: DType, context: usize, step: usize) -> usize {
    let int = |n: usize| i32::try_from(n).unwrap_or(i32::MAX);
    let mut heads = Vec::new();
    for i in 0..c.num_hidden_layers {
        if c.layer_types
            .get(i)
            .is_some_and(|&t| t != LayerType::Attention)
        {
            continue;
        }
        let window = c.layer_windows.get(i).copied().flatten();
        let (kv_heads, d) = match &c.gemma {
            Some(g) if window.is_none() => (
                if g.k_eq_v {
                    g.global_kv_heads
                } else {
                    c.num_key_value_heads
                },
                g.global_head_dim,
            ),
            _ => (c.num_key_value_heads, c.head_dim),
        };
        let layer = (kv_heads, d, window);
        if !heads.contains(&layer) {
            heads.push(layer);
        }
    }
    let prompt = context.saturating_sub(1);
    let mut peak = 0;
    for (kv_heads, d, window) in heads {
        let mut done = 0;
        while done < prompt {
            let lq = (prompt - done).min(step);
            let mut lk = window.map_or(done + lq, |w| (done + lq).min(w.saturating_sub(1) + lq));
            let mut scores = 0;
            if let Some(q) = &c.qwen4 {
                // Past its budget a query reads its best blocks, after a float32 score of each.
                scores = lq * (lk / q.index.ratio) * 4;
                lk = lk.min(q.index.budget + lq);
            }
            let options = match window {
                Some(w) => fast::AttentionOptions::causal().window(int(w)),
                None => fast::AttentionOptions::causal(),
            };
            let q = [1, int(c.num_attention_heads), int(lq), int(d)];
            let k = [1, int(kv_heads), int(lk), int(d)];
            if let Ok(plan) = fast::plan_attention(&q, &k, &k, dtype, &options) {
                peak = peak.max(plan.scratch_bytes + scores);
            }
            done += lq;
        }
    }
    peak
}

/// Outputs from this size on return to the allocator as soon as they are consumed; smaller
/// ones when their command buffer is committed (nuvec-core's GPU scheduler).
const LARGE: usize = 16 << 20;

/// The peak of one prefill step of `tokens` positions beyond weights and cache, as measured
/// on Metal: one layer's outputs (several layers' when all are small, as the scheduler
/// then holds them for a whole command buffer), plus each Gated DeltaNet layer's
/// convolution input, held until the step's end.
/// The factors are fitted to Qwen 3, Qwen 3.5, Llama, LFM2 and gpt-oss peaks.
fn scratch(c: &Config, size: usize, tokens: usize) -> usize {
    let bytes = |w: usize| tokens * w * size;
    let (d, kv) = (c.hidden_size, c.num_key_value_heads * c.head_dim);
    let q = c.num_attention_heads * c.head_dim;
    let mlp: Vec<usize> = match &c.moe {
        Some(m) => {
            let (k, i) = (m.experts_per_token, m.intermediate_size);
            vec![k * d, k * i, k * i, k * i, k * d, d]
        }
        None => vec![c.intermediate_size; 3]
            .into_iter()
            .chain([d, d])
            .collect(),
    };
    let has = |t: LayerType| c.layer_types.contains(&t);
    let mut kinds = vec![vec![d, q, kv, kv, q, kv, q, d, d, d]];
    let (mut held_inputs, mut purged) = (0, false);
    if has(LayerType::ShortConv) {
        kinds.push(vec![d, 3 * d, d, d, d, d, d, d, d]);
    }
    if let (true, Some(m)) = (has(LayerType::Mamba), c.granite.map(|g| g.mamba)) {
        let inner = m.heads * m.head_dim;
        let conv = inner + 2 * m.groups * m.state;
        kinds.push(vec![
            d,
            inner + conv + m.heads,
            conv,
            conv,
            inner,
            inner,
            d,
            d,
            d,
        ]);
    }
    if let (true, Some(l)) = (has(LayerType::Linear), c.linear_attention) {
        let channels = 2 * l.key_heads * l.key_head_dim + l.value_heads * l.value_head_dim;
        let linear = c
            .layer_types
            .iter()
            .filter(|&&t| t == LayerType::Linear)
            .count();
        held_inputs = bytes(channels) * linear * 6 / 5;
        purged = bytes(channels) >= LARGE;
    }
    let kinds: Vec<Vec<usize>> = kinds
        .into_iter()
        .map(|k| {
            k.into_iter()
                .chain(mlp.iter().copied())
                .map(bytes)
                .collect()
        })
        .collect();
    purged |= kinds.iter().flatten().any(|&b| b >= LARGE);
    let held = kinds
        .iter()
        .map(|outputs| {
            let small: usize = outputs.iter().filter(|&&b| b < LARGE).sum();
            let mut large: Vec<usize> = outputs.iter().copied().filter(|&b| b >= LARGE).collect();
            large.sort_unstable();
            match purged {
                true => small + large.iter().rev().take(3).sum::<usize>(),
                false => small * 9 / 4,
            }
        })
        .max()
        .unwrap_or(0);
    held * 116 / 100 + held_inputs
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::tests::fixture_model;

    /// The per-layer cache bytes derived from the configuration are the loaded model's.
    #[test]
    fn kv_matches_the_loaded_model() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
        for name in [
            "qwen3_f32",
            "llama_bf16",
            "qwen3_5_q4",
            "gemma4_e_bf16",
            "gemma3_text_bf16",
            "gemma2_bf16",
            "gpt_oss_q4",
            "lfm2_q4",
            "qwen4_moe_q4",
        ] {
            let Some(model) = fixture_model(name) else {
                return;
            };
            let dtype = activations(&dir.join(name)).unwrap();
            let derived: Vec<usize> = layers(&model.config, dtype)
                .iter()
                .map(|k| match k {
                    Kind::Keys { bytes, .. } => *bytes,
                    _ => 0,
                })
                .collect();
            assert_eq!(derived, model.kv_layer_bytes().1, "{name}");
            let path = dir.join(name);
            let f = footprint(path.to_str().unwrap(), 64).unwrap();
            assert_eq!(
                f.kv_per_token as usize,
                model.kv_bytes_per_position(),
                "{name}"
            );
        }
    }

    /// Qwen 4's caches, its key index and n-gram states included, hold the derived bytes.
    #[test]
    fn qwen4_caches_hold_the_derived_bytes() {
        let name = "qwen4_moe_bf16";
        let Some(model) = fixture_model(name) else {
            return;
        };
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
        let options = GenerateOptions::default();
        for context in [41, 700] {
            let f = footprint_with(dir.join(name).to_str().unwrap(), context, &options).unwrap();
            let tokens = vec![1u32; context - 1];
            let mut cache = model.new_cache();
            let prompt = nuvec::Array::from_slice(&tokens, [1, context - 1]);
            let last = nuvec::Array::from_slice(&[1u32], [1, 1]);
            let _ = model.forward(&prompt, &mut cache);
            let _ = model.forward(&last, &mut cache);
            let held: usize = cache
                .iter()
                .flat_map(|c| c.state())
                .map(|a| a.nbytes())
                .sum();
            let tail = (context % 4) * 2 * model.config.qwen4.as_ref().unwrap().index.head_dim;
            let indexed = model.config.layer_types.iter();
            let indexed = indexed.filter(|t| **t == LayerType::Attention).count();
            assert_eq!(
                held - tail * indexed,
                (f.kv + f.recurrent) as usize,
                "{context}"
            );
        }
    }

    #[test]
    fn capacity_grows_in_steps_and_windows_stay_bounded() {
        assert_eq!(capacity(None, 4096, 2048), 4096);
        assert_eq!(capacity(None, 4097, 2048), 4608);
        assert_eq!(capacity(None, 16_385, 2048), 18_432);
        assert_eq!(capacity(None, 1, 2048), 256);
        let window = capacity(Some(128), 100_000, 2048);
        assert!(window <= 127 + STEP + 2048 + 2 * STEP, "{window}");
        assert_eq!(window, capacity(Some(128), 200_000, 2048));
    }
}
