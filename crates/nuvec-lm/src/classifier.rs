//! Encoders that classify a text or a pair of texts: BERT and DeBERTa-v2 cross-encoders, which
//! rank passages for a question or tell whether one sentence follows from another.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::sync::LazyLock;

use nuvec::{Array, DType, Device, Error, Result, async_eval, fast, ops, with_stream};
use nuvec_io::json::Json;
use nuvec_nn::{LayerNorm, Linear, Param, gelu};

use crate::tokenizer_config::read_json;

/// The tokens of one pass at most, padding included.
const PASS: usize = 8192;

fn invalid(message: impl std::fmt::Display) -> Error {
    Error::InvalidArgument(format!("classifier: {message}"))
}

/// A loaded classifier: `BertForSequenceClassification` or
/// `DebertaV2ForSequenceClassification`, in float32.
///
/// ```no_run
/// # fn f(ids: &[u32], mask: &[u32]) -> nuvec::Result<()> {
/// use nuvec::Array;
/// use nuvec_lm::SequenceClassifier;
///
/// let model = SequenceClassifier::load("cross-encoder/nli-deberta-v3-small")?;
/// let shape = [2, ids.len() as i32 / 2];
/// let logits = model.logits(&Array::from_slice(ids, shape), &Array::from_slice(mask, shape), None)?;
/// println!("{:?}: {logits}", model.labels());
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone)]
pub struct SequenceClassifier {
    labels: Vec<String>,
    vocab: usize,
    /// The most tokens a row can have.
    longest: usize,
    words: Array,
    /// BERT's.
    positions: Option<Array>,
    segments: Option<Array>,
    norm: LayerNorm,
    layers: Vec<Layer>,
    /// DeBERTa's buckets of relative positions, on each side of zero.
    buckets: Option<Buckets>,
    pooler: Linear,
    pooler_activation: Activation,
    head: Linear,
}

#[derive(Debug, Clone)]
struct Layer {
    query: Linear,
    key: Linear,
    value: Linear,
    attended: Linear,
    attended_norm: LayerNorm,
    up: Linear,
    down: Linear,
    norm: LayerNorm,
    heads: i32,
    /// DeBERTa's keys and queries of the relative positions, `[1, heads, positions, D]`.
    relative: Option<[Array; 2]>,
}

/// How far apart two tokens are, in buckets that grow with the distance.
#[derive(Debug, Clone, Copy)]
struct Buckets {
    /// Buckets on each side of zero.
    span: usize,
    /// The distance of the last one.
    furthest: usize,
}

impl Buckets {
    /// The row of the relative embeddings for a distance (Hugging Face's
    /// `make_log_bucket_position`, in its float32 steps).
    fn row(self, distance: i64) -> i32 {
        let (span, mid) = (self.span as i64, self.span as i64 / 2);
        let far = distance.abs();
        let bucket = if far <= mid {
            far
        } else {
            let scale = ((self.furthest - 1) as f64 / mid as f64) as f32;
            let log = (far as f32 / mid as f32).ln() / scale.ln();
            (log * (mid - 1) as f32).ceil() as i64 + mid
        };
        (bucket * distance.signum() + span).clamp(0, 2 * span - 1) as i32
    }

    /// The rows for every query and key among `l` tokens, `[1, 1, l, l]`, counted from the first
    /// one used, and the range used.
    fn rows(self, l: usize) -> (Array, std::ops::Range<i32>) {
        let last = l as i64 - 1;
        let all: Vec<i32> = (-last..=last).map(|d| self.row(d)).collect();
        let (from, to) = (all[0], all[all.len() - 1] + 1);
        let mut rows = Vec::with_capacity(l * l);
        for query in 0..l {
            rows.extend((0..l).map(|key| all[query + l - 1 - key] - from));
        }
        (Array::from_slice(&rows, [1, 1, l, l]), from..to)
    }
}

#[derive(Debug, Clone, Copy)]
enum Activation {
    Gelu,
    Tanh,
}

impl Activation {
    fn named(name: &str) -> Result<Self> {
        match name {
            "gelu" => Ok(Self::Gelu),
            "tanh" => Ok(Self::Tanh),
            other => Err(invalid(format_args!("unsupported activation {other:?}"))),
        }
    }

    #[track_caller]
    fn of(self, x: &Array) -> Array {
        type Compiled = Box<dyn Fn(&Array) -> Result<Array> + Send + Sync>;
        static GELU: LazyLock<Compiled> =
            LazyLock::new(|| Box::new(nuvec_compile::compile(|x: &Array| gelu(x))));
        match self {
            Self::Gelu => GELU(x).unwrap_or_else(|_| gelu(x)),
            Self::Tanh => x.tanh(),
        }
    }
}

/// The checkpoint's settings that select what is computed.
struct Settings<'a>(&'a Json);

impl Settings<'_> {
    fn size(&self, key: &str) -> Result<usize> {
        let n = self.0.get(key).and_then(Json::as_f64);
        n.filter(|n| *n >= 1.0 && *n <= f64::from(1 << 24) && n.fract() == 0.0)
            .map(|n| n as usize)
            .ok_or_else(|| invalid(format_args!("`{key}` must be a positive integer")))
    }

    fn text(&self, key: &str) -> Option<&str> {
        self.0.get(key).and_then(Json::as_str)
    }

    fn on(&self, key: &str) -> Option<bool> {
        self.0.get(key).and_then(Json::as_bool)
    }

    /// The labels in the order of the logits.
    fn labels(&self) -> Result<Vec<String>> {
        let Some(Json::Object(names)) = self.0.get("id2label") else {
            return Ok(Vec::new());
        };
        let mut labels: Vec<Option<String>> = vec![None; names.len()];
        for (id, name) in names.iter() {
            let id: Option<usize> = id.to_string().parse().ok();
            let (Some(place), Some(name)) = (id.and_then(|i| labels.get_mut(i)), name.as_str())
            else {
                return Err(invalid("`id2label` does not number its labels from 0"));
            };
            *place = Some(name.to_owned());
        }
        labels
            .into_iter()
            .collect::<Option<_>>()
            .ok_or_else(|| invalid("`id2label` names a label twice"))
    }
}

/// A checkpoint's tensors, taken by name.
struct Weights(BTreeMap<String, Array>);

impl Weights {
    fn take(&mut self, name: &str, shape: &[usize]) -> Result<Array> {
        let found = self
            .0
            .remove(name)
            .ok_or_else(|| invalid(format_args!("the checkpoint has no `{name}`")))?;
        let float = matches!(found.dtype(), DType::F16 | DType::BF16 | DType::F32);
        let fits = found.ndim() == shape.len()
            && std::iter::zip(found.shape(), shape).all(|(a, b)| *a as usize == *b);
        if !fits || !float {
            return Err(invalid(format_args!(
                "`{name}` is {:?} {:?}, not floating-point {shape:?}",
                found.dtype(),
                found.shape()
            )));
        }
        Ok(found.astype(DType::F32))
    }

    fn linear(&mut self, name: &str, [from, to]: [usize; 2]) -> Result<Linear> {
        let weight = self.take(&format!("{name}.weight"), &[to, from])?;
        let bias = self.take(&format!("{name}.bias"), &[to])?;
        Linear::from_weights(weight, Some(bias))
    }

    fn norm(&mut self, name: &str, size: usize, eps: f32) -> Result<LayerNorm> {
        let mut norm = LayerNorm::new(1).eps(eps);
        norm.weight = Some(Param::new(self.take(&format!("{name}.weight"), &[size])?));
        norm.bias = Some(Param::new(self.take(&format!("{name}.bias"), &[size])?));
        Ok(norm)
    }
}

impl SequenceClassifier {
    /// Loads a classifier from a directory or a cached Hugging Face repository
    /// ([`resolve`](crate::resolve)) with `config.json` and `model.safetensors`. Nothing is
    /// downloaded. An architecture or a setting it does not compute is an error.
    pub fn load(model: impl AsRef<Path>) -> Result<Self> {
        let dir = crate::resolve(model)?;
        let config = read_json(&dir.join("config.json"))?
            .ok_or_else(|| invalid(format_args!("{}: no config.json", dir.display())))?;
        let mut weights = BTreeMap::new();
        for file in crate::model_files(&dir)? {
            weights.extend(nuvec_io::load_safetensors(&file)?.tensors);
        }
        Self::from_weights(&config, weights)
    }

    fn from_weights(config: &Json, weights: BTreeMap<String, Array>) -> Result<Self> {
        let c = Settings(config);
        let mut w = Weights(weights);
        let named = config.get("architectures").and_then(Json::as_array);
        let named: Vec<&str> = named
            .into_iter()
            .flatten()
            .filter_map(Json::as_str)
            .collect();
        let deberta = match named[..] {
            ["BertForSequenceClassification"] => false,
            ["DebertaV2ForSequenceClassification"] => true,
            _ => {
                return Err(invalid(format_args!(
                    "unsupported architecture {}; supported: BertForSequenceClassification, \
                     DebertaV2ForSequenceClassification",
                    named.join(", ")
                )));
            }
        };
        let width = c.size("hidden_size")?;
        let heads = c.size("num_attention_heads")?;
        let (vocab, longest) = (c.size("vocab_size")?, c.size("max_position_embeddings")?);
        let inner = c.size("intermediate_size")?;
        if !width.is_multiple_of(heads) {
            return Err(invalid("`hidden_size` is no multiple of the heads"));
        }
        let eps = config.get("layer_norm_eps").and_then(Json::as_f64);
        let eps = eps.ok_or_else(|| invalid("`layer_norm_eps` is missing"))? as f32;
        let activation = Activation::named(c.text("hidden_act").unwrap_or("gelu"))?;
        if !matches!(activation, Activation::Gelu) {
            return Err(invalid("`hidden_act` must be \"gelu\""));
        }
        let root = if deberta { "deberta" } else { "bert" };

        let (mut buckets, mut relative) = (None, None);
        if deberta {
            let b = check_deberta(&c, longest)?;
            let rows = w.take(
                &format!("{root}.encoder.rel_embeddings.weight"),
                &[2 * b.span, width],
            )?;
            let norm = w.norm(&format!("{root}.encoder.LayerNorm"), width, eps)?;
            (buckets, relative) = (Some(b), Some(norm.forward(&rows)));
        } else if c
            .text("position_embedding_type")
            .is_some_and(|t| t != "absolute")
        {
            return Err(invalid("`position_embedding_type` must be \"absolute\""));
        }

        let table = |w: &mut Weights, name: &str, rows: usize| {
            w.take(
                &format!("{root}.embeddings.{name}_embeddings.weight"),
                &[rows, width],
            )
        };
        let words = table(&mut w, "word", vocab)?;
        let (mut positions, mut segments) = (None, None);
        if !deberta {
            positions = Some(table(&mut w, "position", longest)?);
            segments = Some(table(&mut w, "token_type", c.size("type_vocab_size")?)?);
        }
        let norm = w.norm(&format!("{root}.embeddings.LayerNorm"), width, eps)?;

        let suffix = if deberta { "_proj" } else { "" };
        let mut layers = Vec::new();
        for i in 0..c.size("num_hidden_layers")? {
            let p = format!("{root}.encoder.layer.{i}");
            let square = [width, width];
            let query = w.linear(&format!("{p}.attention.self.query{suffix}"), square)?;
            let key = w.linear(&format!("{p}.attention.self.key{suffix}"), square)?;
            let heads = heads as i32;
            let relative = relative.as_ref().map(|rows| {
                [&key, &query].map(|by| split(&by.forward(&rows.expand_dims(0)), heads))
            });
            layers.push(Layer {
                value: w.linear(&format!("{p}.attention.self.value{suffix}"), square)?,
                attended: w.linear(&format!("{p}.attention.output.dense"), square)?,
                attended_norm: w.norm(&format!("{p}.attention.output.LayerNorm"), width, eps)?,
                up: w.linear(&format!("{p}.intermediate.dense"), [width, inner])?,
                down: w.linear(&format!("{p}.output.dense"), [inner, width])?,
                norm: w.norm(&format!("{p}.output.LayerNorm"), width, eps)?,
                query,
                key,
                heads,
                relative,
            });
        }
        let (pooler, pooler_activation) = match deberta {
            true => (
                "pooler.dense",
                c.text("pooler_hidden_act").unwrap_or("gelu"),
            ),
            false => ("bert.pooler.dense", "tanh"),
        };
        let pooler = w.linear(pooler, [width, width])?;
        let mut labels = c.labels()?;
        let classes = w.0.get("classifier.bias").map_or(0, Array::size);
        if labels.is_empty() {
            labels = (0..classes).map(|i| format!("LABEL_{i}")).collect();
        }
        let model = Self {
            head: w.linear("classifier", [width, labels.len()])?,
            labels,
            vocab,
            longest,
            words,
            positions,
            segments,
            norm,
            layers,
            buckets,
            pooler,
            pooler_activation: Activation::named(pooler_activation)?,
        };
        // Position indices are buffers of the original implementation.
        let unread =
            w.0.keys()
                .find(|name| !name.ends_with("embeddings.position_ids"));
        if let Some(name) = unread {
            return Err(invalid(format_args!(
                "the checkpoint's `{name}` has no place in this architecture"
            )));
        }
        let fixed = model.layers.iter().filter_map(|l| l.relative.as_ref());
        nuvec::eval(&fixed.flatten().cloned().collect::<Vec<_>>())?;
        Ok(model)
    }

    /// The names of the classes, in the order of the logits (`id2label`).
    pub fn labels(&self) -> &[String] {
        &self.labels
    }

    /// The most tokens a row can have.
    pub fn max_tokens(&self) -> usize {
        self.longest
    }

    /// The raw logits of each row, `[batch, labels]` in float32, in the order of the rows:
    /// before any sigmoid or softmax.
    ///
    /// `ids`, `mask` (1 for a token, 0 for padding) and `segments` (BERT's
    /// `token_type_ids`; 0 without them) are integers `[batch, tokens]`, special tokens
    /// included, as a tokenizer gives them for a pair. Padding goes behind the tokens, since the
    /// first one is what the classifier reads. DeBERTa checkpoints without segment embeddings
    /// ignore `segments`, as the original does.
    ///
    /// Rows of similar length run together, whatever they are padded to. Equal rows run once
    /// and have equal logits.
    pub fn logits(&self, ids: &Array, mask: &Array, segments: Option<&Array>) -> Result<Array> {
        let [batch, width] = match *ids.shape() {
            [batch, width] => [batch as usize, width as usize],
            ref other => {
                return Err(invalid(format_args!(
                    "ids are {other:?}, not [batch, tokens]"
                )));
            }
        };
        let read = |what: &str, a: &Array, below: usize| -> Result<Vec<u32>> {
            if a.shape() != ids.shape() {
                return Err(invalid(format_args!(
                    "{what} are {:?}, ids {:?}",
                    a.shape(),
                    ids.shape()
                )));
            }
            if matches!(
                a.dtype(),
                DType::F16 | DType::BF16 | DType::F32 | DType::F64 | DType::Complex64
            ) {
                return Err(invalid(format_args!(
                    "{what} are {:?}, not integers",
                    a.dtype()
                )));
            }
            // On the CPU: three small conversions would each wait for the GPU.
            let values = with_stream(Device::cpu(), || a.astype(DType::I64)).to_vec::<i64>()?;
            let wrong = values.iter().position(|&v| v < 0 || v >= below as i64);
            match wrong {
                Some(at) => Err(invalid(format_args!(
                    "{what}: {} in row {} is outside 0 to {}",
                    values[at],
                    at / width,
                    below - 1
                ))),
                None => Ok(values.into_iter().map(|v| v as u32).collect()),
            }
        };
        let words = read("ids", ids, self.vocab)?;
        let mask = read("the mask's values", mask, 2)?;
        let kinds = self.segments.as_ref().map_or(1, |s| s.shape()[0] as usize);
        let segments = match (segments, &self.segments) {
            (Some(s), Some(_)) => read("segments", s, kinds)?,
            (Some(s), None) => {
                read("segments", s, usize::MAX >> 1)?;
                vec![0; words.len()]
            }
            (None, _) => vec![0; words.len()],
        };

        // Each row up to its last token; equal rows once.
        let mut rows: Vec<Row<'_>> = Vec::new();
        let mut known = HashMap::new();
        let mut place = Vec::with_capacity(batch);
        for i in 0..batch {
            let all = i * width..(i + 1) * width;
            let own = &mask[all.clone()];
            let len = own.iter().rposition(|&m| m == 1).map_or(0, |last| last + 1);
            if own.first() != Some(&1) {
                return Err(invalid(format_args!(
                    "row {i} begins with padding; the classifier reads the first token, so \
                     padding goes behind the tokens"
                )));
            }
            if len > self.longest {
                return Err(invalid(format_args!(
                    "row {i} has {len} tokens; the model reads at most {}",
                    self.longest
                )));
            }
            let cut = all.start..all.start + len;
            let row = Row {
                words: &words[cut.clone()],
                mask: &mask[cut.clone()],
                segments: &segments[cut],
            };
            place.push(*known.entry(row).or_insert_with(|| {
                rows.push(row);
                rows.len() - 1
            }));
        }
        if batch == 0 {
            return ops::zeros([0, self.labels.len()], DType::F32).check();
        }
        let mut order: Vec<usize> = (0..rows.len()).collect();
        order.sort_by_key(|&i| std::cmp::Reverse(rows[i].words.len()));
        let mut passes: Vec<Array> = Vec::new();
        let mut left = &order[..];
        while let Some(&first) = left.first() {
            let n = (PASS / rows[first].words.len()).clamp(1, left.len());
            let (group, later) = left.split_at(n);
            left = later;
            let group: Vec<Row<'_>> = group.iter().map(|&i| rows[i]).collect();
            let out = self.pass(&group);
            async_eval(&out)?;
            // One pass runs while the next is prepared.
            if let Some(before) = passes.last() {
                before.eval()?;
            }
            passes.push(out);
        }
        // Put in order here: another pass of the GPU takes longer.
        let classes = self.labels.len();
        let mut ran = vec![0; rows.len()];
        for (at, &i) in order.iter().enumerate() {
            ran[i] = at * classes;
        }
        let mut values = Vec::with_capacity(rows.len() * classes);
        for pass in &passes {
            values.extend(pass.to_vec::<f32>()?);
        }
        if !values.iter().all(|x| x.is_finite()) {
            return Err(invalid(
                "the logits are not finite; the weights are damaged",
            ));
        }
        let logits: Vec<f32> = place
            .iter()
            .flat_map(|&i| &values[ran[i]..ran[i] + classes])
            .copied()
            .collect();
        Ok(Array::from_slice(&logits, [batch, classes]))
    }

    /// The logits of rows that fit in one pass, the longest first.
    #[track_caller]
    fn pass(&self, rows: &[Row<'_>]) -> Array {
        let (batch, l) = (rows.len(), rows[0].words.len());
        let padded = |of: for<'a> fn(&'a Row<'_>) -> &'a [u32]| {
            let mut all = vec![0u32; batch * l];
            for (row, all) in rows.iter().zip(all.chunks_mut(l)) {
                all[..of(row).len()].copy_from_slice(of(row));
            }
            Array::from_slice(&all, [batch, l])
        };
        let whole = rows
            .iter()
            .all(|r| r.words.len() == l && r.mask.iter().all(|&m| m == 1));
        let mask = (!whole).then(|| padded(|r| r.mask).not_equal(0).reshape([batch, 1, 1, l]));
        let mut x = ops::take(&self.words, &padded(|r| r.words), 0);
        if let Some(segments) = &self.segments {
            x = x.add(ops::take(segments, &padded(|r| r.segments), 0));
        }
        if let Some(positions) = &self.positions {
            x = x.add(positions.i(..l as i32));
        }
        x = self.norm.forward(&x);
        let relative = self.buckets.map(|b| b.rows(l));
        for (i, layer) in self.layers.iter().enumerate() {
            // The classifier reads the first token only.
            let last = i + 1 == self.layers.len();
            x = layer.forward(&x, mask.as_ref(), relative.as_ref(), last);
        }
        let first = self
            .pooler_activation
            .of(&self.pooler.forward(&x.i((.., 0))));
        self.head.forward(&first)
    }
}

/// One text or pair, without its padding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct Row<'a> {
    words: &'a [u32],
    mask: &'a [u32],
    segments: &'a [u32],
}

/// Refuses DeBERTa settings that change the computation in ways not covered here, and gives the
/// buckets of the relative positions.
fn check_deberta(c: &Settings<'_>, longest: usize) -> Result<Buckets> {
    let must = |ok: bool, what: &str| match ok {
        true => Ok(()),
        false => Err(invalid(format_args!("DeBERTa needs {what}"))),
    };
    must(
        c.on("relative_attention") == Some(true),
        "`relative_attention`",
    )?;
    must(c.on("share_att_key") == Some(true), "`share_att_key`")?;
    must(
        c.on("position_biased_input") == Some(false),
        "`position_biased_input: false`",
    )?;
    must(
        c.text("norm_rel_ebd") == Some("layer_norm"),
        "`norm_rel_ebd: \"layer_norm\"`",
    )?;
    let types = c.0.get("pos_att_type").and_then(Json::as_array);
    let types: Vec<&str> = types
        .into_iter()
        .flatten()
        .filter_map(Json::as_str)
        .collect();
    must(
        types.len() == 2 && types.contains(&"p2c") && types.contains(&"c2p"),
        "`pos_att_type` of p2c and c2p",
    )?;
    let number = |key: &str| c.0.get(key).and_then(Json::as_f64).unwrap_or(0.0);
    must(number("type_vocab_size") == 0.0, "`type_vocab_size: 0`")?;
    must(number("conv_kernel_size") == 0.0, "no `conv_kernel_size`")?;
    let same = |key: &str| c.0.get(key).is_none() || c.size(key).ok() == c.size("hidden_size").ok();
    must(same("embedding_size"), "embeddings of the hidden size")?;
    must(same("pooler_hidden_size"), "a pooler of the hidden size")?;
    let furthest = match number("max_relative_positions") {
        n if n < 1.0 => longest,
        _ => c.size("max_relative_positions")?,
    };
    let span = c.size("position_buckets")?;
    must(
        span >= 4 && span.is_multiple_of(2) && furthest > span / 2 + 1,
        "an even number of `position_buckets` below twice the positions",
    )?;
    Ok(Buckets { span, furthest })
}

/// `[B, L, heads · D]` as `[B, heads, L, D]`.
#[track_caller]
fn split(x: &Array, heads: i32) -> Array {
    let [b, l, _] = x.shape_n::<3>().unwrap_or_default();
    x.reshape([b, l, heads, -1]).transpose([0, 2, 1, 3])
}

impl Layer {
    /// The layer over `x`, or with `first` only its first position.
    #[track_caller]
    fn forward(
        &self,
        x: &Array,
        mask: Option<&Array>,
        relative: Option<&(Array, std::ops::Range<i32>)>,
        first: bool,
    ) -> Array {
        let [b, l, width] = x.shape_n::<3>().unwrap_or_default();
        let asking = if first { x.i((.., ..1)) } else { x.clone() };
        let asked = if first { 1 } else { l };
        let q = split(&self.query.forward(&asking), self.heads);
        let k = split(&self.key.forward(x), self.heads);
        let v = split(&self.value.forward(x), self.heads);
        let d = width / self.heads;
        let parts = if self.relative.is_some() { 3.0 } else { 1.0 };
        let scale = (d as f32 * parts).sqrt().recip();
        let mut added = None;
        if let (Some([keys, queries]), Some((rows, used))) = (&self.relative, relative) {
            // A query's product with the key of each distance, and a key's with the query of it.
            let of = |a: &Array| a.i((.., .., used.clone()));
            let rows = rows.i((.., .., ..asked));
            let to_position = q.matmul(&of(keys).swapaxes(-1, -2));
            let to_position = ops::take_along_axis(&to_position, &rows, -1);
            let from_position = of(queries).matmul(&k.swapaxes(-1, -2));
            let from_position = ops::take_along_axis(&from_position, &rows, 2);
            let bias = to_position.add(from_position).multiply(scale);
            added = Some(match mask {
                Some(mask) => ops::where_(mask, &bias, f32::NEG_INFINITY),
                None => bias,
            });
        }
        let mask = match added.as_ref().or(mask) {
            Some(mask) => fast::AttentionMask::Array(mask),
            None => fast::AttentionMask::None,
        };
        let y = fast::scaled_dot_product_attention(&q, &k, &v, scale, &mask.into());
        let y = y.transpose([0, 2, 1, 3]).reshape([b, asked, width]);
        let x = self
            .attended_norm
            .forward(&self.attended.forward(&y).add(&asking));
        let y = self
            .down
            .forward(&Activation::Gelu.of(&self.up.forward(&x)));
        self.norm.forward(&y.add(&x))
    }
}

#[cfg(test)]
mod tests {
    use super::Buckets;

    /// Every distance of DeBERTa-v3's 512 positions, as `make_log_bucket_position` gives it.
    #[test]
    fn distances_fall_into_the_original_buckets() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/deberta_classifier/buckets.safetensors");
        let expected = nuvec_io::load_safetensors(path).unwrap().tensors["buckets"].clone();
        let buckets = Buckets {
            span: 256,
            furthest: 512,
        };
        let rows: Vec<i64> = (-511..512)
            .map(|d| i64::from(buckets.row(d)) - 256)
            .collect();
        assert_eq!(rows, expected.to_vec::<i64>().unwrap());
    }
}
