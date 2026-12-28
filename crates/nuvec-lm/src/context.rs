//! What a model has read: the tokens and the state after them.
//!
//! A [`Context`] goes on from where it stands ([`Context::read`], [`generate_from`]), goes back
//! to an earlier position ([`Context::rewind`]), gives rows away and takes them back
//! ([`Context::detach`], [`Context::attach`]) and lives in a file ([`Context::save`]). Attention
//! caches go back to any position. Sliding windows, recurrent and convolution layers replace
//! their state as they read, so they go back only to a [`Context::checkpoint`].
//!
//! For a scheduler that serves several, a context reads a few layers at a time
//! ([`Context::begin`]), steps together with others ([`Context::decode`]) and verifies drafts
//! ([`Context::verify`]).
//!
//! [`Session`](crate::Session) does all of this by itself for a conversation.
//!
//! [`generate_from`]: crate::generate_from

use std::collections::BTreeMap;
use std::path::Path;

use nuvec::{Array, Error, Result, eval};

use crate::model::{KvCache, KvQuant, Model};

mod steps;

pub use steps::{Hidden, Reading, Step};

/// Checkpoints kept at most.
const CHECKPOINTS: usize = 4;

fn invalid(message: impl std::fmt::Display) -> Error {
    Error::InvalidArgument(format!("context: {message}"))
}

/// The tokens a model has read and its state after them. Cloning shares the arrays; the first
/// write after it copies them.
#[derive(Debug, Clone)]
pub struct Context {
    pub(crate) tokens: Vec<u32>,
    pub(crate) cache: Vec<KvCache>,
    checkpoints: Vec<Checkpoint>,
    /// The position before the last [`decode`](Self::decode).
    previous: Option<Checkpoint>,
}

/// The state of the layers that cannot go back by themselves, at one position
/// ([`Context::snapshot`]).
#[derive(Debug, Clone)]
pub struct Checkpoint {
    at: usize,
    layers: Vec<Option<KvCache>>,
    /// The digest of the tokens before it, in a caller's own.
    before: Option<u64>,
}

impl Checkpoint {
    /// How many tokens were read.
    pub fn position(&self) -> usize {
        self.at
    }

    /// The bytes it holds. Arrays that a context still uses count too.
    pub fn nbytes(&self) -> usize {
        self.layers.iter().flatten().map(KvCache::nbytes).sum()
    }
}

/// The rows [`Context::detach`] took out.
#[derive(Debug, Clone)]
pub struct Segment {
    start: usize,
    tokens: Vec<u32>,
    /// A digest of the tokens before the rows, which their values depend on.
    before: u64,
    layers: Vec<Rows>,
}

#[derive(Debug, Clone)]
enum Rows {
    /// A layer without a state of its own (Gemma 4 shares some layers' keys).
    Nothing,
    Attention(Vec<Array>, Option<KvQuant>),
    /// The whole state after the segment, of a layer that keeps no rows.
    State(Box<KvCache>),
}

impl Context {
    /// Nothing read yet.
    pub fn new(model: &Model) -> Self {
        Self::from_cache(model.new_cache())
    }

    pub(crate) fn from_cache(cache: Vec<KvCache>) -> Self {
        Self {
            tokens: Vec::new(),
            cache,
            checkpoints: Vec::new(),
            previous: None,
        }
    }

    /// The tokens read.
    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    /// How many tokens were read.
    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    /// Whether nothing was read.
    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    /// The bytes of the state, with the room for tokens to come and with what only the
    /// checkpoints hold.
    pub fn nbytes(&self) -> usize {
        let saved = self
            .checkpoints
            .iter()
            .chain(&self.previous)
            .flat_map(|c| c.layers.iter().flatten());
        let mut seen = std::collections::HashSet::new();
        self.cache
            .iter()
            .chain(saved)
            .flat_map(KvCache::state)
            .filter(|a| seen.insert((nuvec::graph::id(a), nuvec::graph::output_index(a))))
            .map(|a| a.nbytes())
            .sum()
    }

    /// The bytes its checkpoints hold.
    pub(crate) fn saved_bytes(&self) -> usize {
        self.checkpoints.iter().map(Checkpoint::nbytes).sum()
    }

    /// Reads `tokens`, `step` at a time ([`GenerateOptions::prefill_step`]).
    ///
    /// [`GenerateOptions::prefill_step`]: crate::GenerateOptions::prefill_step
    pub fn read(&mut self, model: &Model, tokens: &[u32], step: usize) -> Result<()> {
        self.check(model, tokens)?;
        self.settle();
        self.cache.iter_mut().for_each(|c| c.expect(tokens.len()));
        for chunk in tokens.chunks(step.max(1)) {
            if let Err(e) = crate::generate::prefill(model, &mut self.cache, chunk, step) {
                self.clear();
                return Err(e);
            }
            self.tokens.extend(chunk);
        }
        Ok(())
    }

    /// Reads `tokens` (at least one), `step` at a time, and gives the logits after the last one,
    /// `[1, 1, vocabulary]`, for a sampler of your own.
    pub fn logits(&mut self, model: &Model, tokens: &[u32], step: usize) -> Result<Array> {
        let Some((last, rest)) = tokens.split_last() else {
            return Err(invalid("logits need a token"));
        };
        self.cache.iter_mut().for_each(|c| c.expect(tokens.len()));
        let tail = rest.len() % step.max(1);
        let (rest, tail) = rest.split_at(rest.len() - tail);
        self.read(model, rest, step)?;
        self.check(model, &tokens[rest.len()..])?;
        let ids: Vec<u32> = tail.iter().chain([last]).copied().collect();
        let ids_array = Array::from_slice(&ids, [1, ids.len() as i32]);
        let logits = model.last_logits(&ids_array, &mut self.cache);
        let state = self.cache.iter().flat_map(KvCache::state);
        if let Err(e) = eval(
            &std::iter::once(logits.clone())
                .chain(state)
                .collect::<Vec<_>>(),
        ) {
            self.clear();
            return Err(e);
        }
        self.tokens.extend(ids);
        Ok(logits)
    }

    /// Refuses what this context cannot read.
    pub(crate) fn check(&self, model: &Model, tokens: &[u32]) -> Result<()> {
        if model.stage().is_some() {
            return Err(invalid("a pipeline stage holds only its own layers"));
        }
        if self.cache.len() != model.config.num_hidden_layers {
            return Err(invalid("it was read by another model"));
        }
        match tokens
            .iter()
            .all(|&id| (id as usize) < model.config.vocab_size)
        {
            true => Ok(()),
            false => Err(invalid("a token outside the model's vocabulary")),
        }
    }

    /// Remembers this position, to come back to. Costs handles to the arrays, no copies, and
    /// nothing for a model whose layers all [go back by themselves](Model::rewinds_freely). Four
    /// are kept, spread over the tokens: the first, the last and two between them.
    pub fn checkpoint(&mut self) {
        let layers: Vec<_> = self.cache.iter().map(KvCache::saved).collect();
        let at = self.len();
        if at == 0 || layers.iter().all(Option::is_none) {
            return;
        }
        self.checkpoints.retain(|c| c.at < at);
        self.checkpoints.push(Checkpoint {
            at,
            layers,
            before: None,
        });
        if self.checkpoints.len() > CHECKPOINTS {
            // Without this one, the rest is spread most evenly. The first and the last stay.
            let gap = |i: &usize| self.checkpoints[i + 1].at - self.checkpoints[i - 1].at;
            let least = (1..self.checkpoints.len() - 1).min_by_key(gap);
            self.checkpoints.remove(least.unwrap_or(0));
        }
    }

    /// This position as a checkpoint of your own, for a caller that keeps more than the four of
    /// [`checkpoint`](Self::checkpoint) or chooses which. It goes back with
    /// [`restore`](Self::restore).
    pub fn snapshot(&self) -> Checkpoint {
        Checkpoint {
            at: self.len(),
            layers: self.cache.iter().map(KvCache::saved).collect(),
            before: Some(self.digest(self.len())),
        }
    }

    /// Goes back to `checkpoint`, taken after the same tokens by this context or another of the
    /// same model.
    pub fn restore(&mut self, checkpoint: &Checkpoint) -> Result<()> {
        let at = checkpoint.at;
        let fits = std::iter::zip(&self.cache, &checkpoint.layers)
            .all(|(cache, saved)| saved.is_some() || cache.reaches(at));
        let ahead = at > self.len() || self.cache.len() != checkpoint.layers.len();
        if ahead || !fits || checkpoint.before != Some(self.digest(at)) {
            return Err(invalid(format!("no way back to a checkpoint at {at}")));
        }
        self.go_back(at, Some(checkpoint))
    }

    /// The last position up to `at` that [`rewind`](Self::rewind) can go back to.
    pub fn reach(&self, at: usize) -> usize {
        if at >= self.len() || self.cache.iter().all(|c| c.reaches(at)) {
            return at.min(self.len());
        }
        self.checkpoints
            .iter()
            .chain(&self.previous)
            .map(|c| c.at)
            .filter(|&c| c <= at)
            .max()
            .unwrap_or(0)
    }

    /// Goes back to the last position up to `at` it can [`reach`](Self::reach), and returns it.
    pub fn rewind(&mut self, at: usize) -> Result<usize> {
        let to = self.reach(at);
        if to == self.len() {
            return Ok(to);
        }
        let saved = self
            .checkpoints
            .iter()
            .chain(&self.previous)
            .find(|c| c.at == to)
            .cloned();
        self.go_back(to, saved.as_ref())?;
        Ok(to)
    }

    fn go_back(&mut self, to: usize, saved: Option<&Checkpoint>) -> Result<()> {
        if to == 0 {
            self.clear();
            return Ok(());
        }
        for (i, cache) in self.cache.iter_mut().enumerate() {
            if cache.state().is_empty() {
                continue;
            }
            match saved.and_then(|c| c.layers[i].as_ref()) {
                Some(saved) => cache.restore(saved)?,
                None => cache.trim(cache.offset().saturating_sub(to))?,
            }
        }
        self.tokens.truncate(to);
        self.checkpoints.retain(|c| c.at <= to);
        self.previous = self.previous.take().filter(|c| c.at <= to);
        Ok(())
    }

    /// What tells the first `at` tokens from others.
    fn digest(&self, at: usize) -> u64 {
        digest(self.tokens[..at].iter().flat_map(|t| t.to_le_bytes()))
    }

    /// Forgets everything.
    pub fn clear(&mut self) {
        self.tokens.clear();
        self.checkpoints.clear();
        self.previous = None;
        for cache in &mut self.cache {
            *cache = cache.emptied();
        }
    }

    /// Takes the tokens from `at` on out, with their rows of the state, which are copied, and
    /// goes back to `at`. The room they had stays, unless [`shrink`](Self::shrink) gives it
    /// back. `at` must be a position that [`reach`](Self::reach) confirms.
    pub fn detach(&mut self, at: usize) -> Result<Segment> {
        if at >= self.len() || self.reach(at) != at {
            return Err(invalid(format!("cannot cut {} tokens at {at}", self.len())));
        }
        if self.cache.iter().any(KvCache::indexed) {
            return Err(invalid("Qwen 4's key index has no rows to detach"));
        }
        let mut layers = Vec::with_capacity(self.cache.len());
        for cache in &self.cache {
            layers.push(if cache.state().is_empty() {
                Rows::Nothing
            } else if let Some(state) = cache.saved() {
                Rows::State(Box::new(state))
            } else {
                let rows = cache.rows_from(at);
                eval(&rows)?;
                Rows::Attention(rows, cache.quantization())
            });
        }
        let segment = Segment {
            start: at,
            tokens: self.tokens[at..].to_vec(),
            before: self.digest(at),
            layers,
        };
        self.rewind(at)?;
        Ok(segment)
    }

    /// Puts a segment back behind the tokens it was detached from.
    pub fn attach(&mut self, segment: &Segment) -> Result<()> {
        let here = self.digest(self.len());
        if self.len() != segment.start
            || here != segment.before
            || self.cache.len() != segment.layers.len()
        {
            return Err(invalid("the segment continues other tokens"));
        }
        let mut next = self.cache.clone();
        for (cache, rows) in next.iter_mut().zip(&segment.layers) {
            match rows {
                Rows::Nothing => {}
                Rows::State(state) => *cache = (**state).clone(),
                Rows::Attention(rows, quant) => {
                    cache.append_rows(rows, *quant).map_err(invalid)?;
                }
            }
        }
        eval(&next.iter().flat_map(KvCache::state).collect::<Vec<_>>())?;
        self.cache = next;
        self.tokens.extend(&segment.tokens);
        Ok(())
    }

    /// Gives back the room for tokens to come, and what the last [`decode`](Self::decode) with
    /// others shares with them. For a context that rests: the next token allocates it again.
    pub fn shrink(&mut self) -> Result<()> {
        // One layer at a time: only one is there twice.
        for cache in &mut self.cache {
            cache.shrink();
            eval(&cache.state())?;
        }
        Ok(())
    }

    /// Writes the context to a safetensors file, for [`load`](Self::load). mlx-lm loads it too,
    /// as a prompt cache.
    ///
    /// A model whose layers need checkpoints is saved as it was at the last one.
    pub fn save(&self, path: impl AsRef<Path>, model: &Model) -> Result<()> {
        self.check(model, &[])?;
        let mut at = self.clone();
        if let (false, Some(last)) = (model.rewinds_freely(), self.checkpoints.last()) {
            at.rewind(last.at)?;
        }
        let tokens: Vec<String> = at.tokens.iter().map(u32::to_string).collect();
        let metadata = BTreeMap::from([
            (TOKENS.to_owned(), tokens.join(" ")),
            (MODEL.to_owned(), fingerprint(model)?),
        ]);
        crate::save_prompt_cache(path, model, &at.cache, &metadata)
    }

    /// Reads a context saved for this model. One of another architecture, quantization, or
    /// other weights is an error.
    pub fn load(path: impl AsRef<Path>, model: &Model) -> Result<Self> {
        let path = path.as_ref();
        let (cache, metadata) = crate::load_prompt_cache(path, model)?;
        let entry = |name: &str| {
            metadata
                .get(name)
                .ok_or_else(|| invalid(format!("{} was not saved by nuvec", path.display())))
        };
        let (saved, own) = (entry(MODEL)?, fingerprint(model)?);
        if *saved != own {
            let what = saved.split(' ').zip(own.split(' ')).find(|(a, b)| a != b);
            let (saved, own) = what.unwrap_or((saved, &own));
            return Err(invalid(format!(
                "{} is of another model: {saved}, this one is {own}",
                path.display()
            )));
        }
        let tokens = entry(TOKENS)?
            .split_whitespace()
            .map(|t| t.parse().map_err(|_| invalid(format!("the token {t:?}"))))
            .collect::<Result<Vec<u32>>>()?;
        let mut context = Self::from_cache(cache);
        context.check(model, &tokens)?;
        let fits = |c: &KvCache| c.state().is_empty() || c.offset() == tokens.len();
        if !context.cache.iter().all(fits) {
            return Err(invalid(format!(
                "{}: the state is not that of its {} tokens",
                path.display(),
                tokens.len()
            )));
        }
        context.tokens = tokens;
        context.checkpoint();
        Ok(context)
    }
}

impl Segment {
    /// The position its first token has.
    pub fn start(&self) -> usize {
        self.start
    }

    /// Its tokens.
    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    /// The bytes of its arrays.
    pub fn nbytes(&self) -> usize {
        self.layers
            .iter()
            .map(|rows| match rows {
                Rows::Nothing => 0,
                Rows::Attention(rows, _) => rows.iter().map(Array::nbytes).sum(),
                Rows::State(state) => state.nbytes(),
            })
            .sum()
    }
}

/// The metadata entries of a context's file.
const TOKENS: &str = "nuvec.tokens";
const MODEL: &str = "nuvec.model";

/// FNV-1a.
fn digest(bytes: impl IntoIterator<Item = u8>) -> u64 {
    bytes.into_iter().fold(0xcbf2_9ce4_8422_2325, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
    })
}

/// What tells a model from others: its type and size, how its weights are stored, and the
/// first values of every matrix, which another quantization, fine-tune or adapter changes.
fn fingerprint(model: &Model) -> Result<String> {
    use nuvec_nn::Module as _;
    let config = &model.config;
    let weights = model.parameters();
    let mut heads = Vec::with_capacity(weights.len());
    let mut names = Vec::new();
    for (name, w) in &weights {
        names.extend(
            name.bytes()
                .chain(format!("{:?}{:?}", w.dtype(), w.shape()).bytes()),
        );
        if w.ndim() < 2 || name.ends_with(".scales") || name.ends_with(".biases") {
            continue;
        }
        let first = i32::try_from(w.size().min(16)).unwrap_or(16);
        heads.push(w.reshape([-1]).i(..first).view(nuvec::DType::U8));
    }
    eval(&heads)?;
    let mut bytes = names;
    for head in &heads {
        bytes.extend(head.to_vec::<u8>()?);
    }
    Ok(format!(
        "{}-{}x{} weights-{:016x}",
        config.model_type,
        config.num_hidden_layers,
        config.hidden_size,
        digest(bytes)
    ))
}
