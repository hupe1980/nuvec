//! Qwen 4's parts around the Qwen 3.5 decoder, as mlx-lm's `qwen4_exp`: several residual
//! streams that learned hyper-connections mix before each branch, attention over the blocks
//! of keys an indexer picks ([`Indexer`]), and embeddings of hashed n-grams added before one
//! layer ([`NgramLayer`]).

use super::indexed_attention::{self, indexed_attention};
use super::*;
use crate::config::{NgramEmbeddings, Qwen4, SparseIndex};
use nuvec::FileRows;
use nuvec_io::TensorInfo;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::slice::from_ref;

/// Key blocks scored at a time in a prompt, so that only one part of the scores is alive.
const SCORED_BLOCKS: i32 = 4096;

/// An RMS normalisation of each stream (`[.., streams · width]`) with one weight per feature.
#[derive(Debug, Clone, Module)]
pub(super) struct StreamNorm {
    weight: Param,
    #[tree(skip)]
    eps: f32,
    #[tree(skip)]
    width: i32,
}

impl StreamNorm {
    fn new(streams: usize, width: i32, eps: f32) -> Self {
        Self {
            weight: param(&[streams * width as usize], DType::F32),
            eps,
            width,
        }
    }

    #[track_caller]
    fn forward(&self, x: &Array) -> Array {
        let shape = x.shape().to_vec();
        let streams = ops::unflatten(x, -1, &[-1, self.width]);
        fast::rms_norm(&streams, None, self.eps)
            .reshape(shape)
            .multiply(self.weight.value())
    }
}

/// The mix of the streams a branch reads and, unless it is the last, the factor of its
/// output in each stream (mlx-lm's `GatedResidual`).
#[derive(Debug, Clone, Module)]
pub(crate) struct HyperConnection {
    hc_norm: StreamNorm,
    /// The mix's low-rank half and, in its last rows, the factors.
    input_mix_weight_down: Projection,
    input_mix_weight_up: Projection,
    /// The factors, where a checkpoint quantizes them unlike the mix.
    block_inject_weight: Option<Projection>,
    #[tree(skip)]
    streams: i32,
    #[tree(skip)]
    rank: i32,
}

impl HyperConnection {
    pub(super) fn new(
        b: &Builder<'_>,
        path: &str,
        c: &Config,
        q: &Qwen4,
        last: bool,
    ) -> Result<Self> {
        let all = q.streams * c.hidden_size;
        let factors = if last { 0 } else { q.streams };
        let apart = q.factors_apart && !last;
        let down = q.rank + if apart { 0 } else { factors };
        Ok(Self {
            block_inject_weight: apart
                .then(|| b.projection(&format!("{path}.block_inject_weight"), all, factors, false))
                .transpose()?,
            hc_norm: StreamNorm::new(q.streams, int(path, c.hidden_size)?, c.rms_norm_eps),
            input_mix_weight_down: b.projection(
                &format!("{path}.input_mix_weight_down"),
                all,
                down,
                false,
            )?,
            input_mix_weight_up: b.projection(
                &format!("{path}.input_mix_weight_up"),
                q.rank,
                all,
                false,
            )?,
            streams: int(path, q.streams)?,
            rank: int(path, q.rank)?,
        })
    }

    /// The mix of the streams `h` (`[B, L, streams · D]`) and the factors `[B, L, streams]`
    /// (empty for the last).
    #[track_caller]
    fn mix(&self, h: &Array) -> (Array, Array) {
        let n = self.hc_norm.forward(h);
        let down = self.input_mix_weight_down.forward(&n);
        let count = weak(self.streams as f32, &down);
        let low = low_rank_gate(&down.i((.., .., ..self.rank)), &count);
        let up = self.input_mix_weight_up.forward(&low);
        let streams = [self.streams, -1];
        let mixed = gated_mean(
            &ops::unflatten(&up, -1, &streams),
            &ops::unflatten(&n, -1, &streams),
        );
        let factors = match &self.block_inject_weight {
            Some(p) => p.forward(&n),
            None => down.i((.., .., self.rank..)),
        };
        (mixed, stream_factors(&factors, &count))
    }
}

/// `v` as an array of `x`'s dtype.
fn weak(v: f32, x: &Array) -> Array {
    Array::from(v).astype(x.dtype())
}

/// `silu(x / streams)` in one kernel.
#[track_caller]
fn low_rank_gate(x: &Array, streams: &Array) -> Array {
    fn graph(x: &Array, streams: &Array) -> Array {
        let x = x.divide(streams);
        x.multiply(x.sigmoid())
    }
    static F: LazyLock<Compiled2> = LazyLock::new(|| {
        Box::new(nuvec_compile::compile(|(x, s): &(Array, Array)| {
            graph(x, s)
        }))
    });
    F(&(x.clone(), streams.clone())).unwrap_or_else(|_| graph(x, streams))
}

/// Each stream's factor, `2 · sigmoid(x / streams)`, in one kernel.
#[track_caller]
fn stream_factors(x: &Array, streams: &Array) -> Array {
    fn graph(x: &Array, streams: &Array) -> Array {
        x.divide(streams).sigmoid().multiply(2.0)
    }
    static F: LazyLock<Compiled2> = LazyLock::new(|| {
        Box::new(nuvec_compile::compile(|(x, s): &(Array, Array)| {
            graph(x, s)
        }))
    });
    F(&(x.clone(), streams.clone())).unwrap_or_else(|_| graph(x, streams))
}

/// The mean over the streams (axis −2) of `sigmoid(gate) · x`, in one kernel.
#[track_caller]
fn gated_mean(gate: &Array, x: &Array) -> Array {
    fn graph(gate: &Array, x: &Array) -> Array {
        let streams = x.shape().get(2).copied().unwrap_or(1);
        let gated = |s: i32| gate.i((.., .., s)).sigmoid().multiply(x.i((.., .., s)));
        let sum = (1..streams).fold(gated(0), |sum, s| sum.add(gated(s)));
        sum.divide(f64::from(streams))
    }
    static F: LazyLock<Compiled2> = LazyLock::new(|| {
        Box::new(nuvec_compile::compile(|(g, x): &(Array, Array)| {
            graph(g, x)
        }))
    });
    F(&(gate.clone(), x.clone())).unwrap_or_else(|_| graph(gate, x))
}

/// `h` plus the branch's output `x` in every stream, times the stream's factor, in one
/// kernel.
#[track_caller]
fn inject(h: &Array, x: &Array, factors: &Array) -> Array {
    fn graph(h: &Array, x: &Array, factors: &Array) -> Array {
        h.add(x.multiply(factors))
    }
    static F: LazyLock<Compiled3> = LazyLock::new(|| {
        Box::new(nuvec_compile::compile(
            |(h, x, f): &(Array, Array, Array)| graph(h, x, f),
        ))
    });
    let width = x.shape().last().copied().unwrap_or(1);
    let streams = ops::unflatten(h, -1, &[-1, width]);
    let (x, factors) = (x.expand_dims(-2), factors.expand_dims(-1));
    F(&(streams.clone(), x.clone(), factors.clone()))
        .unwrap_or_else(|_| graph(&streams, &x, &factors))
        .reshape(h.shape().to_vec())
}

/// The keys the indexer has seen: every position's raw key (to trim to any position), and
/// one summary per complete block.
#[derive(Debug, Clone, Default)]
pub(crate) struct BlockKeys {
    raw: Option<Array>,
    blocks: Option<Array>,
    /// The raw keys of the block that is not complete yet.
    tail: Option<Array>,
    rows: i32,
    /// Positions per block.
    ratio: i32,
}

impl BlockKeys {
    pub(super) fn state(&self) -> impl Iterator<Item = &Array> {
        [&self.raw, &self.blocks, &self.tail].into_iter().flatten()
    }

    /// Forgets the positions from `rows` on.
    pub(super) fn trim(&mut self, rows: i32) {
        self.rows = rows;
        let first = rows - rows % self.ratio.max(1);
        self.tail = self
            .raw
            .as_ref()
            .filter(|_| first < rows)
            .map(|r| between(r, first, rows).multiply(1.0));
    }

    /// Adds the raw keys `[B, 1, L, D]` and the summaries of the blocks they complete
    /// (`summary(keys, first block)`), and gives all summaries.
    #[track_caller]
    fn push(
        &mut self,
        raw: &Array,
        ratio: i32,
        summary: impl FnOnce(&Array, i32) -> Array,
    ) -> Option<Array> {
        let l = raw.shape().get(2).copied().unwrap_or_default();
        self.ratio = ratio;
        let (rows, end) = (self.rows, self.rows + l);
        let (first, blocks) = (rows / ratio, end / ratio);
        let open = match self.tail.take() {
            Some(tail) => ops::concatenate(&[tail, raw.clone()], 2),
            None => raw.clone(),
        };
        let whole = (blocks - first) * ratio;
        if blocks > first {
            let new = summary(&between(&open, 0, whole), first);
            append(&mut self.blocks, first, &new);
        }
        if end % ratio != 0 {
            // A copy: the view would keep the whole prompt's keys alive.
            let rest = between(&open, whole, whole + end % ratio);
            self.tail = Some(if l > 1 { rest.multiply(1.0) } else { rest });
        }
        append(&mut self.raw, rows, raw);
        self.rows = end;
        self.blocks.as_ref().map(|b| between(b, 0, blocks))
    }
}

/// Writes `new` after the first `used` rows (axis 2) of `buffer`, in place where it fits.
#[track_caller]
fn append(buffer: &mut Option<Array>, used: i32, new: &Array) {
    let end = used + new.shape().get(2).copied().unwrap_or_default();
    *buffer = Some(match buffer.take() {
        Some(b) if end <= b.shape()[2] => b.at((.., .., used..end)).set(new),
        old => {
            let pad = roomy(end as usize) as i32 - end;
            grow(old, (0, used), new, pad)
        }
    });
}

/// Picks, for each query, the blocks of keys it attends to (mlx-lm's `QSAIndexer`): the
/// best by the sum over heads of `relu(q · k)` between its own small queries and one key per
/// block, the mean of the block's keys.
#[derive(Debug, Clone, Module)]
pub(super) struct Indexer {
    index_qk_proj: Projection,
    q_layernorm: RmsNorm,
    k_layernorm: RmsNorm,
    rope: Rope,
    #[tree(skip)]
    theta: f32,
    #[tree(skip)]
    rope_dims: i32,
    #[tree(skip)]
    settings: SparseIndex,
}

impl Indexer {
    pub(super) fn new(b: &Builder<'_>, path: &str, c: &Config, s: SparseIndex) -> Result<Self> {
        let norm = || Builder::norm(s.head_dim, c.rms_norm_eps);
        Ok(Self {
            index_qk_proj: b.projection(
                &format!("{path}.index_qk_proj"),
                c.hidden_size,
                (s.heads + 1) * s.head_dim,
                false,
            )?,
            q_layernorm: norm(),
            k_layernorm: norm(),
            rope: Rope::new(c.rope_dims, c)?,
            theta: c.rope_theta,
            rope_dims: int(path, c.rope_dims)?,
            settings: s,
        })
    }

    /// Attention of the rotated queries `q` (at positions `at..`) over the keys the index
    /// picks for the layer's input `x`: every key while they fit in the budget.
    #[track_caller]
    pub(super) fn attend(
        &self,
        x: &Array,
        (q, kv, scale): (&Array, &Kv, f32),
        mask: AttentionMask<'_>,
        (at, cache): (i32, &mut KvCache),
    ) -> Array {
        let keys = cache.index.get_or_insert_default();
        let picks = self.select(x, keys, at);
        // Not every step reads the index: evaluated with the queries, its graph stays small.
        let state: Vec<Array> = keys.state().cloned().collect();
        let q = ops::depends(q, &state);
        let picked = match (&picks, kv) {
            (Some(p), Kv::Dense(k, v)) => return indexed_attention(&q, k, v, p, scale),
            (Some(p), Kv::Quantized(k, ..)) => Some(indexed_attention::mask(p, k[0].shape()[2])),
            (None, _) => None,
        };
        let mask = picked.as_ref().map_or(mask, AttentionMask::Array);
        let (q, k, v) = kv.dense(&q);
        fast::scaled_dot_product_attention(&q, &k, &v, scale, &mask.into())
    }

    /// The positions each query at `at..` attends to, `[B, L, K]` with -1 for none, unless
    /// every key fits in the budget.
    #[track_caller]
    fn select(&self, x: &Array, keys: &mut BlockKeys, at: i32) -> Option<Array> {
        let [b, l, _] = x.shape_n::<3>().unwrap_or_default();
        let s = &self.settings;
        let (heads, d) = (s.heads as i32, s.head_dim as i32);
        let (budget, r) = (s.budget as i32, s.ratio as i32);
        let qk = self.index_qk_proj.forward(x);
        let raw = qk.i((.., .., heads * d..)).reshape([b, 1, l, d]);
        let block_keys = keys.push(&raw, r, |whole, first| {
            let mean = whole
                .astype(DType::F32)
                .reshape([b, 1, -1, r, d])
                .mean(-2)
                .astype(raw.dtype());
            // Block `n` stands at its first position, `n · r`.
            fast::rope(
                &self.k_layernorm.forward(&mean),
                self.rope_dims,
                false,
                Some(self.theta),
                r as f32,
                &Array::from(first),
                None,
            )
        });
        let total = at + l;
        if total <= budget {
            return None;
        }
        let block_keys = block_keys?.astype(DType::F32).swapaxes(-1, -2);
        let q = qk
            .i((.., .., ..heads * d))
            .reshape([b, l, heads, d])
            .transpose(HEADS_FIRST);
        let q = self
            .rope
            .norm_rope(&q, Some(&self.q_layernorm), at, None)
            .astype(DType::F32);
        // Only blocks wholly in a query's past count.
        let blocks = total / r;
        let complete = ops::arange(at + 1, at + 1 + l, 1)
            .floor_divide(r)
            .reshape([1, l, 1]);
        let all_visible = at + 1 >= blocks * r;
        let k = (budget / r).min(blocks);
        let step = if l <= 16 {
            blocks
        } else {
            SCORED_BLOCKS.max(k)
        };
        let mut best: Option<(Array, Array)> = None;
        let mut from = 0;
        while from < blocks {
            let to = (from + step).min(blocks);
            let mut part = block_keys.i((.., .., .., from..to));
            if let Some((scores, _)) = &best {
                part = ops::depends(&part, from_ref(scores));
            }
            let scores = q.matmul(&part).maximum(0.0).sum(1) / f64::from(d).sqrt();
            let ids = ops::arange(from, to, 1);
            let scores = match all_visible {
                true => scores,
                false => ops::where_(ids.less(&complete), &scores, f32::NEG_INFINITY),
            };
            let ids = ops::broadcast_to(&ids, scores.shape().to_vec());
            let (scores, ids) = match best.take() {
                Some((s, i)) => (
                    ops::concatenate(&[s, scores], -1),
                    ops::concatenate(&[i, ids], -1),
                ),
                None => (scores, ids),
            };
            let top = ops::argpartition(&scores.negative(), k - 1, -1).i((.., .., ..k));
            let top = top.stop_gradient();
            best = Some((
                ops::take_along_axis(&scores, &top, -1),
                ops::take_along_axis(&ids, &top, -1),
            ));
            from = to;
        }
        let (scores, ids) = best?;
        // The picked blocks, then the query's own block up to the query.
        let own = ops::broadcast_to(&complete, [b, l, 1]).astype(ids.dtype());
        let blocks = ops::concatenate(&[ids, own], -1).expand_dims(-1);
        let positions = (blocks * r + ops::arange(0, r, 1)).reshape([b, l, -1]);
        let picked = ops::concatenate(
            &[
                scores.greater(f32::NEG_INFINITY),
                ops::ones([b, l, 1], DType::Bool),
            ],
            -1,
        );
        let last = ops::arange(at, total, 1).reshape([l, 1]);
        let valid = ops::logical_and(ops::repeat(&picked, r, -1), positions.less_equal(&last));
        Some(ops::where_(&valid, &positions, -1).stop_gradient())
    }
}

/// What an n-gram layer keeps between steps.
#[derive(Debug, Clone, Default)]
pub(crate) struct NgramState {
    /// The last `n − 1` tokens, `[B, n − 1]`.
    tokens: Option<Array>,
    /// The convolution's last inputs, `[B, (kernel − 1) · n, C]`.
    conv: Option<Array>,
    /// The last forward's tokens and convolution inputs with those before them, to roll
    /// back ([`KvCache::keep_steps`]).
    steps: Option<(Array, Array)>,
}

impl NgramState {
    pub(super) fn state(&self) -> impl Iterator<Item = &Array> {
        [&self.tokens, &self.conv].into_iter().flatten()
    }

    /// What a verification keeps to roll back.
    pub(super) fn steps(&self) -> impl Iterator<Item = &Array> {
        self.steps.iter().flat_map(|(tokens, conv)| [tokens, conv])
    }

    pub(super) fn forget_steps(&mut self) {
        self.steps = None;
    }

    /// Keeps the first `kept` positions of the last forward.
    pub(super) fn keep(&mut self, kept: i32) {
        let Some((tokens, conv)) = self.steps.take() else {
            return;
        };
        let back = |all: &Array, now: &Option<Array>| {
            let n = now.as_ref().map_or(0, |a| a.shape()[1]);
            Some(all.i((.., kept..kept + n)).multiply(1))
        };
        self.tokens = back(&tokens, &self.tokens);
        self.conv = back(&conv, &self.conv);
    }
}

/// The tables of hashed n-grams, one per head: in memory, or read from a checkpoint's files.
#[derive(Debug, Clone, Module)]
struct NgramTables {
    /// Empty with `files`.
    ngram_embedding: Vec<TokenEmbedding>,
    #[tree(skip, static_unchecked)]
    files: Option<FileTables>,
}

impl NgramTables {
    /// The features of every head at `rows` (`[B, L, heads]`), `[B, L, heads · D]`.
    #[track_caller]
    fn forward(&self, rows: &Array) -> Array {
        if let Some(files) = &self.files {
            return files.forward(rows);
        }
        let heads: Vec<Array> = (0..)
            .zip(&self.ngram_embedding)
            .map(|(h, table)| table.forward(&rows.i((.., .., h))))
            .collect();
        ops::concatenate(&heads, -1)
    }
}

/// A layer's n-gram tables in a checkpoint's files, which hold them one after the other (as
/// one tensor per table, or cut into equal shards). A step reads a row per table; in memory
/// they would be a third of a 4-bit Qwen4-35B-A3B.
#[derive(Debug, Clone)]
pub(crate) struct FileTables {
    layer: usize,
    /// The codes, scales and biases, or the weights of tables in full precision.
    parts: Vec<(&'static str, FileRows)>,
    quant: Option<nuvec::Quant>,
    /// Each table's first row, `[heads]`.
    first: Array,
}

/// A tensor of an n-gram table's place in its layer: `(layer, shard, part)`, from any
/// layout's name.
fn table_part(name: &str) -> Option<(usize, usize, &str)> {
    let (base, rest) = name.split_once(".ple.ple_embedding.ngram_embedding.")?;
    let layer = base.rsplit_once("layers.")?.1.parse().ok()?;
    let rest = rest.strip_prefix("shards.").unwrap_or(rest);
    let (shard, part) = rest
        .strip_prefix("shard_")
        .unwrap_or(rest)
        .split_once('.')?;
    Some((layer, shard.parse().ok()?, part))
}

/// Where tables of `rows` rows start when they follow each other.
fn starts(rows: &[usize]) -> impl Iterator<Item = i64> {
    rows.iter().scan(0, |at, &r| {
        let start = *at;
        *at += r as i64;
        Some(start)
    })
}

/// Whether [`FileTables::open`] takes care of a checkpoint's tensor.
pub(crate) fn in_tables(name: &str) -> bool {
    name.contains(".ple.ple_embedding.ngram_embedding.")
}

/// The settings of a table: of its name, its codes and its scales.
type TableQuant<'a> = dyn Fn(&str, &TensorInfo, Option<&TensorInfo>) -> Option<LayerQuant> + 'a;

impl FileTables {
    /// The tables of every n-gram layer in the safetensors `files`. `quantized` gives a
    /// table's settings.
    pub(crate) fn open(
        files: &[PathBuf],
        n: &NgramEmbeddings,
        quantized: &TableQuant<'_>,
    ) -> Result<Vec<Self>> {
        let mut found = BTreeMap::new();
        for file in files {
            for t in nuvec_io::safetensors_tensors(file)? {
                if let Some((layer, shard, part)) = table_part(&t.name) {
                    let part = part.to_owned();
                    found.insert((layer, part, shard), (file.as_path(), t));
                }
            }
        }
        (0..)
            .zip(&n.layers)
            .map(|(i, &layer)| {
                let rows = n.table_rows(i);
                let name = format!("model.layers.{layer}.ple.ple_embedding.ngram_embedding");
                let invalid = |m: String| nuvec::Error::InvalidArgument(format!("{name}: {m}"));
                let part = |part: &str| -> Vec<&(&Path, TensorInfo)> {
                    let of = |shard| (layer, part.to_owned(), shard);
                    (0..).map_while(|s| found.get(&of(s))).collect()
                };
                let table = |shards: &[&(&Path, TensorInfo)]| -> Result<FileRows> {
                    let (_, first) = shards[0];
                    let row = first.shape.get(1..).unwrap_or_default();
                    let same = |t: &TensorInfo| {
                        t.dtype == first.dtype && t.shape.len() == 2 && t.shape[1..] == *row
                    };
                    if let Some((_, t)) = shards.iter().find(|(_, t)| !same(t)) {
                        return Err(invalid(format!(
                            "{} is {} {:?}, its first part {} {:?}",
                            t.name, t.dtype, t.shape, first.dtype, first.shape
                        )));
                    }
                    let places: Vec<(&Path, u64, usize)> = shards
                        .iter()
                        .map(|(file, t)| (*file, t.offset as u64, t.shape[0]))
                        .collect();
                    let table = FileRows::open(&places, row, first.dtype)?;
                    let need: usize = rows.iter().sum();
                    match table.shape()[0] < need {
                        true => Err(invalid(format!(
                            "{} rows, the configuration's tables have {need}",
                            table.shape()[0]
                        ))),
                        false => Ok(table),
                    }
                };
                let weight = part("weight");
                let Some((_, first)) = weight.first() else {
                    return Err(invalid("no tables in the checkpoint".into()));
                };
                let scales = part("scales");
                let quant = quantized(&format!("{name}.0"), first, scales.first().map(|s| &s.1))
                    .and_then(|l| l.quant);
                let mut parts = vec![("weight", table(&weight)?)];
                let dims = n.dims / n.heads();
                let width = parts[0].1.shape()[1];
                let codes = match quant {
                    None => dims,
                    Some(q) if q.mode == QuantMode::Affine && !scales.is_empty() => {
                        for (name, shards) in [("scales", scales), ("biases", part("biases"))] {
                            if shards.is_empty() {
                                return Err(invalid(format!("no {name}")));
                            }
                            let t = table(&shards)?;
                            if t.shape()[1] * q.group_size as usize != dims {
                                return Err(invalid(format!(
                                    "{} {name} per row for {dims} features in groups of {}",
                                    t.shape()[1],
                                    q.group_size
                                )));
                            }
                            parts.push((name, t));
                        }
                        dims * q.bits as usize / 32
                    }
                    Some(q) => {
                        return Err(invalid(format!("{:?} tables are not supported", q.mode)));
                    }
                };
                let dtype = parts[0].1.dtype();
                if width != codes || (dtype.category() == nuvec::Category::Float) == quant.is_some()
                {
                    return Err(invalid(format!(
                        "rows of {width} {dtype} values for {dims} features"
                    )));
                }
                let starts: Vec<i64> = starts(&rows).collect();
                Ok(Self {
                    layer,
                    parts,
                    quant,
                    first: Array::from_slice(&starts, [starts.len() as i32]),
                })
            })
            .collect()
    }

    #[track_caller]
    fn forward(&self, rows: &Array) -> Array {
        let rows = rows.astype(DType::I64).add(&self.first);
        let mut parts = self.parts.iter().map(|(_, table)| table.take(&rows));
        let weight = parts.next().expect("built with one");
        let features = match (self.quant, parts.next(), parts.next()) {
            (Some(q), Some(scales), Some(biases)) => {
                let dtype = scales.dtype();
                nuvec::Quantized::affine(weight, scales, biases, q.group_size, q.bits)
                    .dequantize(dtype)
            }
            _ => weight,
        };
        ops::flatten(&features, -2, -1)
    }
}

/// Embeddings of the 2- to n-grams that end at each token, gated by the streams and added to
/// them (mlx-lm's `PLELayer`).
#[derive(Debug, Clone, Module)]
pub(super) struct NgramLayer {
    ple_embedding: NgramTables,
    key_proj: Projection,
    value_proj: Projection,
    norm_key: StreamNorm,
    norm_query: StreamNorm,
    norm_conv: StreamNorm,
    #[tree(rename = "conv1d.weight")]
    conv1d: Param,
    #[tree(skip, static_unchecked)]
    settings: NgramEmbeddings,
    /// The hash: each token's factor, newest first, and each table's rows.
    #[tree(skip, static_unchecked)]
    factors: Vec<i64>,
    #[tree(skip, static_unchecked)]
    table_rows: Vec<i64>,
    #[tree(skip)]
    streams: i32,
    #[tree(skip)]
    width: i32,
}

impl NgramLayer {
    /// Layer `layer`'s embeddings, if it adds any.
    pub(super) fn for_layer(
        b: &Builder<'_>,
        path: &str,
        c: &Config,
        q: &Qwen4,
        layer: usize,
    ) -> Result<Option<Box<Self>>> {
        let Some(n) = &q.ngrams else {
            return Ok(None);
        };
        let index = n.layers.iter().position(|&l| l == layer);
        index
            .map(|i| Self::new(b, path, c, q, (i, n)).map(Box::new))
            .transpose()
    }

    fn new(
        b: &Builder<'_>,
        path: &str,
        c: &Config,
        q: &Qwen4,
        (index, n): (usize, &NgramEmbeddings),
    ) -> Result<Self> {
        let (d, all) = (c.hidden_size, q.streams * c.hidden_size);
        let width = int(path, d)?;
        let norm = || StreamNorm::new(q.streams, width, c.rms_norm_eps);
        let tables = format!("{path}.ple_embedding.ngram_embedding");
        let table_rows = n.table_rows(index);
        let ngram_embedding = table_rows
            .iter()
            .enumerate()
            .map(|(i, &rows)| b.embedding(&format!("{tables}.{i}"), rows, n.dims / n.heads()))
            .collect::<Result<_>>()?;
        Ok(Self {
            ple_embedding: NgramTables {
                ngram_embedding,
                files: None,
            },
            key_proj: b.projection(&format!("{path}.key_proj"), n.dims, all, false)?,
            value_proj: b.projection(&format!("{path}.value_proj"), n.dims, d, false)?,
            norm_key: norm(),
            norm_query: norm(),
            norm_conv: norm(),
            conv1d: param(&[all, n.conv_kernel, 1], DType::F32),
            settings: n.clone(),
            factors: n.multipliers(index, c.vocab_size),
            table_rows: table_rows.iter().map(|&r| r as i64).collect(),
            streams: int(path, q.streams)?,
            width,
        })
    }

    /// Each head's row in its own table, `[B, L, heads]`, for `tokens` (`[B, L]`) after the
    /// `n − 1` before them. `history` is all of them, int64.
    #[track_caller]
    fn rows(&self, history: &Array, l: i32) -> Array {
        let s = &self.settings;
        let (n, eos) = (s.size as i32, i64::from(s.eos));
        let per_size = s.heads_per_size as i32;
        let tables = Array::from_slice(&self.table_rows, [self.table_rows.len() as i32]);
        let mut token = history.i((.., n - 1..));
        let mut mixed = token.multiply(self.factors[0]);
        let mut rows = Vec::new();
        for back in 1..n {
            let from = n - 1 - back;
            let older = history.i((.., from..from + l));
            // Nothing is remembered past an end of sequence (the newest token may be one).
            token = match back {
                1 => older,
                _ => ops::where_(token.equal(eos), eos, &older),
            };
            mixed = mixed.bitwise_xor(token.multiply(self.factors[back as usize]));
            let heads = tables.i((back - 1) * per_size..back * per_size);
            rows.push(mixed.expand_dims(-1).remainder(heads));
        }
        ops::concatenate(&rows, -1)
    }

    #[track_caller]
    fn embed(&self, tokens: &Array, cache: &mut KvCache) -> Array {
        let n = self.settings.size as i32;
        let [b, l] = tokens.shape_n::<2>().unwrap_or_default();
        let tokens = tokens.astype(DType::I64);
        let state = cache.ngram.get_or_insert_default();
        let before = state.tokens.take().unwrap_or_else(|| {
            ops::full([b, n - 1], i64::from(self.settings.eos)).astype(DType::I64)
        });
        let history = ops::concatenate(&[before, tokens], 1);
        let last = history.i((.., l..));
        state.tokens = Some(if l > 1 { last.multiply(1) } else { last });
        let rows = self.rows(&history, l).astype(DType::I32);
        if cache.keep_steps {
            state.steps = Some((history.clone(), history));
        }
        self.ple_embedding.forward(&rows)
    }

    /// What the layer adds to the streams `h` at `tokens`.
    #[track_caller]
    fn forward(&self, h: &Array, tokens: &Array, cache: &mut KvCache) -> Array {
        let [b, l, all] = h.shape_n::<3>().unwrap_or_default();
        let streams = [b, l, self.streams, self.width];
        let e = self.embed(tokens, cache);
        let key = self.norm_key.forward(&self.key_proj.forward(&e));
        let value = self.value_proj.forward(&e).expand_dims(-2);
        let query = self.norm_query.forward(h);
        let gate = key
            .reshape(streams)
            .multiply(query.reshape(streams))
            .sum_keepdims(-1)
            / f64::from(self.width).sqrt();
        let gate = gate.abs().maximum(1e-6).sqrt().multiply(gate.sign());
        let gated = gate.sigmoid().multiply(value).reshape([b, l, all]);

        let input = self.norm_conv.forward(&gated);
        let (kernel, dilation) = (self.settings.conv_kernel as i32, self.settings.size as i32);
        let kept = (kernel - 1) * dilation;
        let state = cache.ngram.get_or_insert_default();
        let before = state
            .conv
            .take()
            .unwrap_or_else(|| ops::zeros([b, kept, all], input.dtype()));
        let input = ops::concatenate(&[before, input], 1);
        let last = input.i((.., l..));
        state.conv = Some(if l > 1 { last.multiply(1.0) } else { last });
        if let Some((_, conv)) = &mut state.steps {
            *conv = input.clone();
        }
        gated.add(silu(&input.conv1d(&self.conv1d, 1, 0, dilation, all)))
    }
}

impl Model {
    /// Reads the n-gram tables from `tables` instead of parameters.
    pub(crate) fn attach_tables(&mut self, tables: Vec<FileTables>) {
        for t in tables {
            let layer = self.model.layers.get_mut(t.layer);
            if let Some(ngrams) = layer.and_then(|l| l.ngrams.as_mut()) {
                ngrams.ple_embedding.ngram_embedding.clear();
                ngrams.ple_embedding.files = Some(t);
            }
        }
    }
}

/// One layer on the streams `h`.
#[track_caller]
fn forward_layer(
    layer: &Block,
    h: &Array,
    tokens: &Array,
    mask: AttentionMask<'_>,
    cache: &mut KvCache,
) -> Array {
    let ngrams = |n: &NgramLayer, h: &Array, cache: &mut KvCache| n.forward(h, tokens, cache);
    let mix = |mixer: &Mixer, x: &Array, cache: &mut KvCache| match mixer {
        Mixer::Attention(a) => a.forward(x, mask, cache),
        Mixer::Linear(l) => l.forward(x, cache),
        Mixer::Mamba(_) | Mixer::ShortConv(_) => unreachable!("built by Model::new"),
    };
    layer_with(layer, h, cache, ngrams, mix)
}

/// [`forward_layer`] for one token of each of several sequences, each with its own cache.
#[track_caller]
fn forward_layer_together(
    layer: &Block,
    h: &Array,
    tokens: &Array,
    caches: &mut [&mut KvCache],
    positions: &mut Positions,
) -> Array {
    let ngrams = |n: &NgramLayer, h: &Array, caches: &mut [&mut KvCache]| {
        each(caches, |i, cache| {
            n.forward(&row(h, i), &row(tokens, i), cache)
        })
    };
    let mix = |mixer: &Mixer, x: &Array, caches: &mut [&mut KvCache]| match mixer {
        Mixer::Attention(a) => a.forward_together(x, caches, positions, false),
        Mixer::Linear(l) => as_batch(x, caches, |x, cache| l.forward(x, cache)),
        Mixer::Mamba(_) | Mixer::ShortConv(_) => unreachable!("built by Model::new"),
    };
    layer_with(layer, h, caches, ngrams, mix)
}

/// One layer on the streams `h`, given how its n-gram embeddings and its mixer run with the
/// state `cache`.
#[track_caller]
fn layer_with<C: ?Sized>(
    layer: &Block,
    h: &Array,
    cache: &mut C,
    ngrams: impl FnOnce(&NgramLayer, &Array, &mut C) -> Array,
    mix: impl FnOnce(&Mixer, &Array, &mut C) -> Array,
) -> Array {
    let Norms::Hyper {
        attn_hyper_connection,
        mlp_hyper_connection,
    } = &layer.norms
    else {
        unreachable!("built by Model::new");
    };
    let mut h = h.clone();
    if let Some(n) = &layer.ngrams {
        h = h.add(ngrams(n, &h, cache));
    }
    let (x, factors) = attn_hyper_connection.mix(&h);
    h = inject(&h, &mix(&layer.mixer, &x, cache), &factors);
    let (x, factors) = mlp_hyper_connection.mix(&h);
    inject(&h, &layer.mlp.forward(&x), &factors)
}

/// The embeddings of `tokens` in every stream.
#[track_caller]
fn streams(m: &Model, tokens: &Array) -> Array {
    let streams = m.config.qwen4.as_ref().map_or(1, |q| q.streams);
    ops::concatenate(&vec![m.embed(tokens); streams], -1)
}

/// [`hidden`] for one token of each of several sequences, each with its own caches.
#[track_caller]
pub(super) fn hidden_together(m: &Model, tokens: &Array, caches: &mut [&mut [KvCache]]) -> Array {
    let mut h = streams(m, tokens);
    let mut positions = Positions::default();
    for (i, layer) in m.model.layers.iter().enumerate() {
        let mut own: Vec<&mut KvCache> = caches.iter_mut().map(|c| &mut c[i]).collect();
        h = forward_layer_together(layer, &h, tokens, &mut own, &mut positions);
    }
    h
}

/// The streams after every layer, `[B, L, streams · D]`.
#[track_caller]
pub(super) fn hidden(m: &Model, tokens: &Array, cache: &mut [KvCache]) -> Array {
    let mask = match tokens.shape().get(1) {
        Some(&l) if l > 1 => AttentionMask::Causal,
        _ => AttentionMask::None,
    };
    let mut h = streams(m, tokens);
    for (layer, c) in m.model.layers.iter().zip(cache) {
        h = match m.grad_checkpoint && c.uncached {
            true => {
                let fresh = c.clone();
                recomputed(
                    &(layer.clone(), h, tokens.clone()),
                    |e| e,
                    move |(layer, h, tokens): &(Block, Array, Array)| {
                        forward_layer(layer, h, tokens, mask, &mut fresh.clone())
                    },
                )
            }
            false => forward_layer(layer, &h, tokens, mask, c),
        };
    }
    h
}

/// The final mix of the streams `h`, which the output head reads.
#[track_caller]
pub(super) fn mixed(m: &Model, h: &Array) -> Array {
    let FinalNorm::Mixer(mixer) = &m.model.norm else {
        unreachable!("built by Model::new");
    };
    mixer.mix(h).0
}

/// The multi-token-prediction head (mlx-vlm's `qwen4_exp_mtp`): the next token's embedding
/// added to each of the target's streams, sparse-attention layers over them, and a final mix
/// of its own.
#[derive(Debug, Clone, Module)]
pub(crate) struct MtpStreams {
    pre_fc_norm_embedding: RmsNorm,
    /// Over all streams at once.
    pre_fc_norm_hidden: RmsNorm,
    fc_embedding: Projection,
    fc_hidden: Projection,
    pub(super) layers: Vec<Block>,
    hyper_connection_mixer: HyperConnection,
}

impl MtpStreams {
    pub(super) fn new(b: &Builder<'_>, c: &Config, q: &Qwen4) -> Result<Self> {
        let d = c.hidden_size;
        let layer = |i: usize| {
            let path = |s: &str| format!("mtp.layers.{i}.{s}");
            let mix = |s: &str| HyperConnection::new(b, &path(s), c, q, false).map(Box::new);
            let moe = c.moe.as_ref().ok_or_else(|| {
                nuvec::Error::InvalidArgument("qwen4_moe: no experts configured".into())
            })?;
            let mut mlp = MoeMlp::new(b, &path("mlp"), d, moe)?;
            mlp.float_router = true;
            Ok(Block {
                mixer: Mixer::Attention(Attention::new(b, &path("self_attn"), c, None)?),
                mlp: BlockMlp::Moe(Box::new(mlp)),
                norms: Norms::Hyper {
                    attn_hyper_connection: mix("attn_hyper_connection")?,
                    mlp_hyper_connection: mix("mlp_hyper_connection")?,
                },
                residual_multiplier: None,
                group: None,
                gemma: None,
                ngrams: None,
            })
        };
        Ok(Self {
            pre_fc_norm_embedding: Builder::norm(d, c.rms_norm_eps),
            pre_fc_norm_hidden: Builder::norm(q.streams * d, c.rms_norm_eps),
            fc_embedding: b.projection("mtp.fc_embedding", d, d, false)?,
            fc_hidden: b.projection("mtp.fc_hidden", d, d, false)?,
            layers: (0..c.mtp_layers).map(layer).collect::<Result<_>>()?,
            hyper_connection_mixer: HyperConnection::new(
                b,
                "mtp.hyper_connection_mixer",
                c,
                q,
                true,
            )?,
        })
    }

    /// The streams after the head, from the next `tokens`, their embeddings `e` and the
    /// streams `h` before them.
    #[track_caller]
    pub(super) fn forward(
        &self,
        tokens: &Array,
        e: &Array,
        h: &Array,
        mask: AttentionMask<'_>,
        cache: &mut [KvCache],
    ) -> Array {
        let e = self
            .fc_embedding
            .forward(&self.pre_fc_norm_embedding.forward(e));
        let width = e.shape().last().copied().unwrap_or(1);
        let streams = ops::unflatten(&self.pre_fc_norm_hidden.forward(h), -1, &[-1, width]);
        let mut h = self
            .fc_hidden
            .forward(&streams)
            .add(e.expand_dims(-2))
            .reshape(h.shape().to_vec());
        for (layer, c) in self.layers.iter().zip(cache) {
            h = forward_layer(layer, &h, tokens, mask, c);
        }
        h
    }

    /// The mix of the head's streams, which the output head reads.
    #[track_caller]
    pub(super) fn mixed(&self, h: &Array) -> Array {
        self.hyper_connection_mixer.mix(h).0
    }
}

/// Whether a checkpoint stores the norms' weights minus one: Hugging Face's and mlx-vlm's
/// layouts do, mlx-lm's holds them whole (and the mixes joined to their factors).
pub(crate) fn zero_centred(weights: &BTreeMap<String, Array>) -> bool {
    weights.keys().any(|k| {
        k.starts_with("model.language_model.")
            || (k.starts_with("language_model.") && k.contains(".block_inject_weight."))
    })
}

/// Whether a hyper-connection's factors are quantized unlike its mix, so that the two cannot
/// be one matrix.
pub(crate) fn factors_apart(weights: &BTreeMap<String, Array>) -> bool {
    // The dtype, and the widths of a row's codes and scales.
    let form = |layer: &str| {
        let width = |part: &str| {
            let a = weights.get(&format!("{layer}.{part}"))?;
            Some((a.dtype(), a.shape().last().copied()))
        };
        (width("weight"), width("scales"))
    };
    weights
        .keys()
        .filter_map(|k| k.strip_suffix(".block_inject_weight.weight"))
        .any(|base| {
            form(&format!("{base}.block_inject_weight"))
                != form(&format!("{base}.input_mix_weight_down"))
        })
}

/// The weights under this model's names (mlx-lm's `qwen4_exp.sanitize`), from any of the
/// layouts: `[C, 1, K]` convolutions turned, zero-centred norms (`folded`) plus one, each
/// hyper-connection's factors joined to its mix (unless [`factors_apart`]), and the hash's constants checked against the
/// ones the configuration gives. The n-gram tables stay in their files ([`FileTables`]).
pub(crate) fn sanitize(
    weights: BTreeMap<String, Array>,
    q: &Qwen4,
    (vocab, folded): (usize, bool),
) -> Result<BTreeMap<String, Array>> {
    const NORMS: [&str; 10] = [
        "pre_fc_norm_embedding.weight",
        "pre_fc_norm_hidden.weight",
        "q_layernorm.weight",
        "k_layernorm.weight",
        "q_norm.weight",
        "k_norm.weight",
        "hc_norm.weight",
        "norm_key.weight",
        "norm_query.weight",
        "norm_conv.weight",
    ];
    let invalid = |m: String| nuvec::Error::InvalidArgument(m);
    // The number of an n-gram layer among them, from a weight's name.
    let number = |k: &str| {
        let layer = k
            .split_once("layers.")?
            .1
            .split('.')
            .next()?
            .parse::<usize>()
            .ok()?;
        let n = q.ngrams.as_ref()?;
        Some((n, n.layers.iter().position(|&l| l == layer)?))
    };
    let mut out = BTreeMap::new();
    for (k, v) in weights {
        if let Some((_, constant)) = k.split_once(".ple_embedding.")
            && let Some((n, i)) = number(&k)
        {
            let rows = n.table_rows(i);
            let own: Option<Vec<i64>> = match constant {
                "layer_multipliers" => Some(n.multipliers(i, vocab)),
                "ngram_heads_vocab_sizes" => Some(rows.iter().map(|&r| r as i64).collect()),
                "ngram_heads_offsets" => Some(starts(&rows).collect()),
                _ => None,
            };
            if let Some(own) = own {
                let stored: Vec<i64> = v.astype(DType::I64).to_vec()?;
                if stored != own {
                    return Err(invalid(format!(
                        "{k}: the checkpoint hashes n-grams with {stored:?}, its configuration \
                         gives {own:?} (`seed`, `ngram_*`)"
                    )));
                }
                continue;
            }
        }
        let v = if k.ends_with("conv1d.weight") && v.ndim() == 3 && v.shape()[1] == 1 {
            v.transpose([0, 2, 1])
        } else if folded && NORMS.iter().any(|n| k.ends_with(n)) {
            v.add(1.0)
        } else {
            v
        };
        out.insert(k, v.check()?);
    }

    let factors: Vec<String> = out
        .keys()
        .filter_map(|k| k.strip_suffix(".block_inject_weight.weight"))
        .filter(|_| !q.factors_apart)
        .map(str::to_owned)
        .collect();
    for base in factors {
        for part in ["weight", "scales", "biases"] {
            let down = format!("{base}.input_mix_weight_down.{part}");
            let factors = out.remove(&format!("{base}.block_inject_weight.{part}"));
            if let (Some(mix), Some(factors)) = (out.remove(&down), factors) {
                out.insert(down, ops::concatenate(&[mix, factors], 0).check()?);
            }
        }
    }
    Ok(out)
}
