//! Token generation, as mlx-lm's `generate_step`: the prompt is prefilled in chunks, then
//! each step is built and submitted while the GPU runs the previous one, and the previous
//! token is read afterwards; the KV cache is updated in place. While it runs,
//! the GPU keeps memory resident up to its recommended working set (mlx-lm's
//! `wired_limit`). Generation ends at the model's end-of-sequence tokens, as mlx-lm's
//! `stream_generate` (they are not yielded).

use std::borrow::Cow;
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::task::Poll;

use nuvec::{Array, DeviceKind, Result, async_eval, default_stream, eval};

use crate::context::Context;
use crate::model::{KvCache, KvQuant, Model};
use crate::sample::{Penalties, Sampler};
use crate::serve::Ticket;
use crate::session::Session;
use crate::speculative::{self, DraftPolicy, MtpDrafter, SpeculativeGeneration, SpeculativeStats};
use crate::stop::{Stop, StopState, Stopped};

/// How tokens are chosen and where generation ends.
#[derive(Debug, Clone)]
pub struct GenerateOptions {
    /// Tokens to generate at most.
    pub max_tokens: usize,
    /// How each token is chosen (greedy by default).
    pub sampler: Sampler,
    /// Logit bias and repetition, presence and frequency penalties (mlx-lm's logits
    /// processors); none by default.
    pub penalties: Penalties,
    /// Prompt tokens per prefill step (mlx-lm's 2048).
    pub prefill_step: usize,
    /// Sampling keys from this seed (one per token), so that the same seed gives the same
    /// tokens, alone or batched; without, the thread's key sequence ([`nuvec::random`]).
    pub seed: Option<u64>,
    /// Stop tokens and stop strings ([`crate::stop`]); none by default.
    pub stop: Stop,
    /// Whether the model's end-of-sequence tokens are ordinary tokens, emitted, so that
    /// generation runs to `max_tokens` or a stop (vLLM's `ignore_eos`).
    pub ignore_eos: bool,
    /// The first `min_tokens` tokens are never end-of-sequence or stop tokens (their
    /// probability is zero), and no stop string ends generation before the
    /// `min_tokens`-th token (vLLM's `min_tokens`).
    pub min_tokens: usize,
    /// Quantized attention caches (mlx-lm's `kv_bits`, `kv_group_size`,
    /// `quantized_kv_start`); none by default.
    pub kv_quant: Option<KvQuant>,
    /// Whether a request gets the same tokens, bit for bit, however it runs: alone, in a
    /// batch or with drafts. Every row is then computed as a step of its own computes it
    /// ([`nuvec::with_row_exact`]), the prompt's last token included, at some cost in speed.
    /// Off by default: products route as MLX's, so the low bits (and so, at a near tie, a
    /// token) can depend on how the request runs, as with mlx-lm. [`Model::generate`] never
    /// drafts with it.
    pub row_exact: bool,
    /// What the output must look like ([`crate::LocalModel::constraint`]); anything by
    /// default. Generation ends once it is complete. [`Model::generate`] does not draft with
    /// it; speculative decoding, a pipeline stage and [`GenerateOptions::min_tokens`] refuse
    /// it.
    #[cfg(feature = "constrain")]
    pub constraint: Option<crate::Constraint>,
    /// What the model has read of this conversation before, so that it reads only what is new;
    /// nothing by default. A pipeline stage refuses it.
    pub session: Option<Session>,
}

/// The sampling keys of one generation: split from its seed, one per token, or none (the
/// thread's sequence is used).
#[derive(Debug, Clone)]
pub(crate) struct Keys(Option<Array>);

impl Keys {
    pub(crate) fn new(seed: Option<u64>) -> Self {
        Keys(seed.map(nuvec::random::key))
    }

    /// The key for the next token.
    pub(crate) fn next(&mut self) -> Result<Option<Array>> {
        let Some(key) = self.0.take() else {
            return Ok(None);
        };
        let [keep, out] = nuvec::random::split_n::<2>(&key);
        self.0 = Some(keep);
        Ok(Some(out.check()?))
    }
}

impl Default for GenerateOptions {
    fn default() -> Self {
        Self {
            max_tokens: 2048,
            sampler: Sampler::default(),
            penalties: Penalties::default(),
            prefill_step: 2048,
            seed: None,
            stop: Stop::default(),
            ignore_eos: false,
            min_tokens: 0,
            kv_quant: None,
            row_exact: false,
            #[cfg(feature = "constrain")]
            constraint: None,
            session: None,
        }
    }
}

impl GenerateOptions {
    /// Checks the sampler's settings ([`Sampler::validate`]) and that `min_tokens` is at
    /// most `max_tokens`.
    pub fn validate(&self) -> Result<()> {
        self.sampler.validate()?;
        self.penalties.validate()?;
        if let Some(q) = self.kv_quant {
            q.validate()?;
        }
        if self.min_tokens > self.max_tokens {
            return Err(nuvec::Error::InvalidArgument(format!(
                "generate: min_tokens ({}) exceeds max_tokens ({})",
                self.min_tokens, self.max_tokens
            )));
        }
        if self.min_tokens > 0 && self.constrained() {
            return Err(nuvec::Error::InvalidArgument(
                "generate: min_tokens and a constraint contradict each other".into(),
            ));
        }
        Ok(())
    }

    pub(crate) fn constrained(&self) -> bool {
        #[cfg(feature = "constrain")]
        return self.constraint.is_some();
        #[cfg(not(feature = "constrain"))]
        false
    }

    /// An error if there is a constraint or a session, which `what` cannot apply.
    pub(crate) fn plain_only(&self, what: &str) -> Result<()> {
        let extra = match (self.constrained(), &self.session) {
            (true, _) => "a constraint",
            (_, Some(_)) => "a session",
            _ => return Ok(()),
        };
        Err(nuvec::Error::InvalidArgument(format!(
            "{what} cannot apply {extra}"
        )))
    }

    /// `logits` (`[rows, vocab]`) for the `n`-th generated token (from 1): within the
    /// first `min_tokens`, the tokens that would end generation (`eos` unless ignored, and
    /// the stop tokens) are at `-inf`.
    pub(crate) fn mask(&self, logits: Array, eos: &[u32], n: usize) -> Array {
        if n > self.min_tokens {
            return logits;
        }
        let vocab = logits.shape().last().map_or(0, |&v| v as u32);
        let ids: Vec<u32> = (!self.ignore_eos)
            .then_some(eos)
            .into_iter()
            .flatten()
            .chain(self.stop.stop_tokens())
            .copied()
            .filter(|&t| t < vocab)
            .collect();
        if ids.is_empty() {
            return logits;
        }
        let n = ids.len() as i32;
        logits
            .at((.., &Array::from_slice(&ids, [n])))
            .set(f32::NEG_INFINITY)
    }
}

/// Why a generation finished ([`Generation::finish_reason`], [`crate::Event::Finished`]).
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum FinishReason {
    /// The model produced an end-of-sequence token (not emitted).
    EndOfSequence,
    /// It produced its `max_tokens`.
    Length,
    /// A stop token (not emitted) or a stop string ([`GenerateOptions::stop`]).
    Stop(Stopped),
    /// Its prompt and tokens no longer fit in the cache, even alone (a batched request).
    CacheFull,
    /// It was cancelled ([`crate::Batcher::cancel`]).
    Cancelled,
    /// Admitting or decoding it failed; a batcher's other requests go on.
    Error(nuvec::Error),
}

impl FinishReason {
    /// Stable code shared by the command line, Python and JavaScript.
    pub const fn code(&self) -> &'static str {
        match self {
            Self::EndOfSequence => "eos",
            Self::Length => "length",
            Self::Stop(_) => "stop",
            Self::CacheFull => "cache_full",
            Self::Cancelled => "cancelled",
            Self::Error(_) => "error",
        }
    }
}

/// What `token`, the `n`-th generated (from 1), does: whether it is emitted, and why
/// generation ends with it. Shared by every generation path, so they end alike.
pub(crate) fn judge(
    options: &GenerateOptions,
    eos: &[u32],
    stops: &mut StopState,
    token: u32,
    n: usize,
) -> (bool, Option<FinishReason>) {
    if !options.ignore_eos && eos.contains(&token) {
        return (false, Some(FinishReason::EndOfSequence));
    }
    match stops.push(&options.stop, token, n, options.min_tokens) {
        Some(s @ Stopped::Token(_)) => (false, Some(FinishReason::Stop(s))),
        Some(s) => (true, Some(FinishReason::Stop(s))),
        None if n >= options.max_tokens => (true, Some(FinishReason::Length)),
        None => (true, None),
    }
}

/// The tokens generated after a prompt, one per `next` (an iterator).
#[derive(Debug)]
pub struct Generation<'a> {
    model: Cow<'a, Model>,
    context: Context,
    /// How many tokens of the prompt did not run.
    cached: usize,
    options: GenerateOptions,
    /// The next token, submitted but maybe not computed yet.
    next: Option<Array>,
    /// With a constraint, the logits after that token, submitted too: which tokens they may
    /// give is known only once the token is.
    ahead: Option<Array>,
    produced: usize,
    wired: WiredLimit,
    keys: Keys,
    stops: StopState,
    finished: Option<FinishReason>,
    /// The last tokens the penalties look back over, `[n]`, when there are penalties.
    history: Option<Array>,
}

/// mlx-lm's `wired_limit`: while it lives, the GPU keeps memory (the model's weights
/// first) resident up to its recommended working set; the previous limit returns when it is
/// dropped. [`generate`] holds one; holding one around it moves the cost of wiring out of
/// the generation (as mlx-lm's benchmarks do). Does nothing off the GPU, or when the limit
/// is already as high.
///
/// The limit is shared by the process: overlapping `WiredLimit`s (concurrent generations)
/// raise it once, and the previous limit returns when the last one is dropped.
#[derive(Debug)]
pub struct WiredLimit {
    /// Whether this one counts as a holder (on the GPU).
    pub(crate) active: bool,
}

/// The live [`WiredLimit`]s of the process, and the limit to restore after the last.
#[derive(Debug)]
struct Wired {
    holders: usize,
    previous: Option<usize>,
}

impl Wired {
    /// A new holder; the first raises the limit (`raise` returns the limit to restore).
    fn acquire(&mut self, raise: impl FnOnce() -> Option<usize>) {
        if self.holders == 0 {
            self.previous = raise();
        }
        self.holders += 1;
    }

    /// A holder ends; after the last, the previous limit is restored.
    fn release(&mut self, restore: impl FnOnce(usize)) {
        self.holders -= 1;
        if self.holders == 0
            && let Some(previous) = self.previous.take()
        {
            restore(previous);
        }
    }
}

static WIRED: Mutex<Wired> = Mutex::new(Wired {
    holders: 0,
    previous: None,
});

fn wired() -> MutexGuard<'static, Wired> {
    WIRED.lock().unwrap_or_else(PoisonError::into_inner)
}

impl WiredLimit {
    /// Raises the wired limit to the recommended working set.
    pub fn new() -> Self {
        if default_stream().device.kind != DeviceKind::Gpu {
            return WiredLimit { active: false };
        }
        let info = nuvec::metal::device_info();
        let Some(info) = info else {
            return WiredLimit { active: false };
        };
        wired().acquire(|| {
            let limit = info.recommended_working_set as usize;
            // Already as high (set by the caller): nothing to restore.
            nuvec::memory::set_wired_limit(limit)
                .ok()
                .filter(|&previous| previous < limit)
        });
        WiredLimit { active: true }
    }
}

impl Default for WiredLimit {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for WiredLimit {
    fn drop(&mut self) {
        if self.active {
            wired().release(|previous| {
                let _ = nuvec::memory::set_wired_limit(previous);
            });
        }
    }
}

impl Drop for Generation<'_> {
    /// Waits for the submitted step before its memory is unwired (errors were or would
    /// have been reported by `next`), and hands a session its context back.
    fn drop(&mut self) {
        let session = self.options.session.take();
        if self.wired.active || session.is_some() {
            let context = self.take_context();
            if let Some(session) = session {
                session.put(context);
            }
        }
    }
}

/// Starts generating after `prompt` (at least one token): prefills it and submits the
/// first step. Tokens are produced by iterating, up to `max_tokens`. An end-of-sequence
/// token of the model ([`crate::Config::eos_token_ids`]) or a stop token ends the
/// generation and is not yielded; a stop string ends it after the token that completes it
/// ([`crate::stop`]). [`Generation::finish_reason`] says why it ended. The options are
/// checked first ([`GenerateOptions::validate`]).
pub fn generate<'a>(
    model: &'a Model,
    prompt: &[u32],
    options: GenerateOptions,
) -> Result<Generation<'a>> {
    let Some(session) = &options.session else {
        return generate_from(model, Context::new(model), prompt, options);
    };
    let (mut context, mark) = session.take(model)?;
    match start(model, &mut context, prompt, mark, &options) {
        // The generation puts the context back when it is dropped.
        Ok(next) => Generation::new(Cow::Borrowed(model), context, next, options),
        Err(e) => {
            session.put(context);
            Err(e)
        }
    }
}

/// [`generate()`] with what `context` has read already: the tokens it shares with the start of
/// `prompt` do not run again. It goes back to the last position it can reach there, reads the
/// rest, and [`Generation::into_context`] returns it with the answer read as well.
pub fn generate_from<'a>(
    model: &'a Model,
    mut context: Context,
    prompt: &[u32],
    options: GenerateOptions,
) -> Result<Generation<'a>> {
    if options.session.is_some() {
        return Err(nuvec::Error::InvalidArgument(
            "generate_from: a session has a context of its own".into(),
        ));
    }
    let next = start(model, &mut context, prompt, None, &options)?;
    Generation::new(Cow::Borrowed(model), context, next, options)
}

/// What a generation starts with: its last logits, and the state of its options.
struct Start {
    /// None if no token was asked for.
    last: Option<Array>,
    history: Option<Array>,
    wired: WiredLimit,
    /// How many tokens of the prompt did not run.
    cached: usize,
}

/// Checks a request and takes `context` back to what it shares with `prompt`: how many tokens
/// that is. The last one runs in any case, for its logits.
pub(crate) fn open(
    model: &Model,
    context: &mut Context,
    prompt: &[u32],
    options: &GenerateOptions,
) -> Result<usize> {
    let invalid = |m: &str| Err(nuvec::Error::InvalidArgument(m.into()));
    if prompt.is_empty() {
        return invalid("generate: empty prompt");
    }
    if prompt
        .iter()
        .any(|&id| id as usize >= model.config.vocab_size)
    {
        return invalid("generate: prompt token outside the model vocabulary");
    }
    options.validate()?;
    if model.stage().is_some() {
        options.plain_only("generate: a pipeline stage")?;
    }
    if !context.is_empty() {
        context.check(model, &[])?;
    }
    if let Some(q) = options.kv_quant {
        for c in &mut context.cache {
            c.quantize_at(q)?;
        }
    }
    let shared = std::iter::zip(context.tokens(), prompt)
        .take(prompt.len() - 1)
        .take_while(|(a, b)| a == b)
        .count();
    let cached = context.rewind(shared)?;
    context.settle();
    Ok(cached)
}

/// Reads `prompt` into `context` and gives the logits after it. `mark`: the position in the
/// prompt to leave a checkpoint at.
fn start(
    model: &Model,
    context: &mut Context,
    prompt: &[u32],
    mark: Option<usize>,
    options: &GenerateOptions,
) -> Result<Start> {
    let wired = WiredLimit::new();
    let cached = open(model, context, prompt, options)?;
    let mut run = || {
        let step = options.prefill_step;
        if let Some(mark) = mark.filter(|&m| m > cached && m < prompt.len()) {
            context.read(model, &prompt[cached..mark], step)?;
            context.checkpoint();
        }
        let rest = &prompt[context.len()..];
        if options.max_tokens == 0 {
            let rest = &rest[..rest.len() - 1];
            prefill(model, &mut context.cache, rest, step)?;
            context.tokens.extend(rest);
            return Ok(None);
        }
        let last = prompt_logits(model, &mut context.cache, rest, options)?;
        context.tokens.extend(rest);
        Ok(Some(last))
    };
    let last = run().inspect_err(|_| context.clear())?;
    let history = (!options.penalties.is_empty()).then(|| {
        let tail = &prompt[prompt.len().saturating_sub(options.penalties.window())..];
        Array::from_slice(tail, [tail.len() as i32])
    });
    Ok(Start {
        last,
        history,
        wired,
        cached,
    })
}

/// The tokens [`Model::generate`] yields, one per `next` (an iterator).
#[derive(Debug)]
pub struct TokenGeneration<'a>(Tokens<'a>);

#[derive(Debug)]
enum Tokens<'a> {
    Plain(Box<Generation<'a>>),
    /// Holds its own handle to the model.
    Drafted(Box<SpeculativeGeneration<'static, MtpDrafter>>),
    /// Computed by a batch's thread.
    Batched(Ticket),
}

impl Model {
    /// Generates after `prompt` the fastest way this model has: a checkpoint with a
    /// multi-token-prediction head ([`Model::has_mtp`]) drafts with it as long as that is
    /// faster ([`DraftPolicy::Auto`]), every other one runs [`generate()`].
    ///
    /// Drafted tokens are distributed as plain ones, but which of them share a step depends on
    /// measured times. Requests that must repeat therefore never draft: a seed with a
    /// temperature, and [`GenerateOptions::row_exact`].
    pub fn generate(
        &self,
        prompt: &[u32],
        options: GenerateOptions,
    ) -> Result<TokenGeneration<'_>> {
        if !self.drafts(&options) {
            return generate(self, prompt, options)
                .map(|g| TokenGeneration(Tokens::Plain(Box::new(g))));
        }
        let drafter = MtpDrafter::new(self)?;
        let model = Cow::Owned(self.clone());
        speculative::start(model, prompt, options, drafter, DraftPolicy::Auto)
            .map(|g| TokenGeneration(Tokens::Drafted(Box::new(g))))
    }

    /// Whether [`Model::generate`] drafts.
    fn drafts(&self, options: &GenerateOptions) -> bool {
        self.has_mtp()
            && self.stage().is_none()
            && !options.row_exact
            && !options.constrained()
            && (options.sampler.temperature == 0.0 || options.seed.is_none())
    }
}

impl TokenGeneration<'_> {
    pub(crate) fn batched(ticket: Ticket) -> Self {
        Self(Tokens::Batched(ticket))
    }

    /// The next token. Waits for it without `cx`.
    pub(crate) fn advance(
        &mut self,
        cx: Option<&mut std::task::Context<'_>>,
    ) -> Poll<Option<Result<u32>>> {
        match &mut self.0 {
            Tokens::Plain(g) => Poll::Ready(g.next()),
            Tokens::Drafted(g) => Poll::Ready(g.next()),
            Tokens::Batched(t) => t.advance(cx),
        }
    }

    /// Why the generation ended, once it has (the iterator returned its last item).
    pub fn finish_reason(&self) -> Option<&FinishReason> {
        match &self.0 {
            Tokens::Plain(g) => g.finish_reason(),
            Tokens::Drafted(g) => g.finish_reason(),
            Tokens::Batched(t) => t.finish_reason(),
        }
    }

    /// How many tokens of the prompt had been read before ([`GenerateOptions::session`]).
    pub fn cached_tokens(&self) -> usize {
        match &self.0 {
            Tokens::Plain(g) => g.cached_tokens(),
            Tokens::Drafted(g) => g.cached_tokens(),
            Tokens::Batched(t) => t.cached_tokens(),
        }
    }

    /// The draft counts, if this generation drafts.
    pub fn draft_stats(&self) -> Option<SpeculativeStats> {
        match &self.0 {
            Tokens::Plain(_) | Tokens::Batched(_) => None,
            Tokens::Drafted(g) => Some(g.stats()),
        }
    }

    /// This generation holding its own handle to the model ([`Generation::into_owned`]).
    pub fn into_owned(self) -> TokenGeneration<'static> {
        TokenGeneration(match self.0 {
            Tokens::Plain(g) => Tokens::Plain(Box::new(g.into_owned())),
            Tokens::Drafted(g) => Tokens::Drafted(g),
            Tokens::Batched(t) => Tokens::Batched(t),
        })
    }
}

impl Iterator for TokenGeneration<'_> {
    type Item = Result<u32>;

    fn next(&mut self) -> Option<Result<u32>> {
        crate::text::waited(self.advance(None))
    }
}

/// Empties the allocator's cache where mlx-lm does. On CUDA only once it holds more than an
/// eighth of the memory: the driver takes about 40 ms to give a prompt's blocks back and to map
/// them again for the next one.
pub(crate) fn release_cache() {
    let limit = nuvec::memory::stats().memory_limit;
    if !nuvec::memory::cuda_stats().is_some_and(|s| s.cached_bytes <= limit / 8) {
        nuvec::memory::clear_cache();
    }
}

/// The logits after `prompt`, not evaluated, with `cache` extended by all of it. Its last
/// token runs with the tokens before it, or alone where every token must have the bits of a
/// step of its own ([`GenerateOptions::row_exact`]).
fn prompt_logits(
    model: &Model,
    cache: &mut [KvCache],
    prompt: &[u32],
    options: &GenerateOptions,
) -> Result<Array> {
    let step = options.prefill_step.max(1);
    let end = match options.row_exact || model.stage().is_some() {
        true => 1,
        false => (prompt.len() - 1) % step + 1,
    };
    cache.iter_mut().for_each(|c| c.expect(prompt.len()));
    let (rest, end) = prompt.split_at(prompt.len() - end);
    prefill(model, cache, rest, step)?;
    let end = Array::from_slice(end, [1, end.len() as i32]);
    model.last_logits(&end, cache).check()
}

/// Runs `tokens` through the model in chunks of `step`, extending `cache` (the logits are
/// never computed).
pub(crate) fn prefill(
    model: &Model,
    cache: &mut [KvCache],
    tokens: &[u32],
    step: usize,
) -> Result<()> {
    prefill_rows(model, cache, &[tokens], step)
}

/// [`prefill`] for several sequences of the same length at once (`cache` holds a batch of
/// `rows.len()`): each chunk is one `[B, n]` forward pass, chunked as `prefill` chunks one
/// sequence.
pub(crate) fn prefill_rows(
    model: &Model,
    cache: &mut [KvCache],
    rows: &[&[u32]],
    step: usize,
) -> Result<()> {
    let len = rows.first().map_or(0, |r| r.len());
    if rows.iter().any(|r| r.len() != len) {
        return Err(nuvec::Error::InvalidArgument(
            "prefill: sequences of different lengths".into(),
        ));
    }
    let b = i32::try_from(rows.len())
        .map_err(|_| nuvec::Error::InvalidArgument("prefill: too many sequences".into()))?;
    cache.iter_mut().for_each(|c| c.expect(len));
    let mut start = 0;
    while start < len {
        let n = (len - start).min(step.max(1));
        let chunk: Vec<u32> = rows
            .iter()
            .flat_map(|r| &r[start..start + n])
            .copied()
            .collect();
        let chunk = Array::from_slice(&chunk, [b, n as i32]);
        let _ = model.forward(&chunk, cache).check()?;
        eval(&cache.iter().flat_map(KvCache::state).collect::<Vec<_>>())?;
        // The chunk's intermediates leave the allocator's cache, as mlx-lm's prefill.
        release_cache();
        start += n;
    }
    Ok(())
}

impl<'a> Generation<'a> {
    /// Chooses the first token and submits it.
    fn new(
        model: Cow<'a, Model>,
        context: Context,
        start: Start,
        options: GenerateOptions,
    ) -> Result<Self> {
        let mut g = Self {
            history: start.history,
            model,
            context,
            cached: start.cached,
            next: None,
            ahead: None,
            produced: 0,
            wired: start.wired,
            keys: Keys::new(options.seed),
            stops: StopState::default(),
            finished: None,
            options,
        };
        let Some(last) = start.last else {
            g.finished = Some(FinishReason::Length);
            return Ok(g);
        };
        let first = g.choose(&last)?;
        let state = g.context.cache.iter().flat_map(KvCache::state);
        async_eval(
            &std::iter::once(first.clone())
                .chain(state)
                .collect::<Vec<_>>(),
        )?;
        if g.options.constrained() && g.options.max_tokens > 1 {
            g.look_ahead(&first)?;
        }
        g.next = Some(first);
        Ok(g)
    }
}

impl Generation<'_> {
    /// This generation holding its own handle to the model (a cheap clone: the weights
    /// are shared), so it can outlive the borrow, for example inside a binding's object.
    pub fn into_owned(mut self) -> Generation<'static> {
        use std::mem::take;
        // `self` is dropped with an inactive limit and no step, so its drop does nothing.
        Generation {
            model: Cow::Owned(Model::clone(&self.model)),
            context: std::mem::replace(&mut self.context, Context::from_cache(Vec::new())),
            cached: self.cached,
            options: take(&mut self.options),
            next: self.next.take(),
            ahead: self.ahead.take(),
            produced: self.produced,
            wired: std::mem::replace(&mut self.wired, WiredLimit { active: false }),
            keys: std::mem::replace(&mut self.keys, Keys(None)),
            stops: take(&mut self.stops),
            finished: self.finished.take(),
            history: self.history.take(),
        }
    }

    /// Ends the generation and returns what the model has read: the prompt and the tokens
    /// yielded, but for the last one if the generation ran to its limit.
    pub fn into_context(mut self) -> Context {
        self.take_context()
    }

    fn take_context(&mut self) -> Context {
        let empty = Context::from_cache(Vec::new());
        let mut context = std::mem::replace(&mut self.context, empty);
        let (next, ahead) = (self.next.take(), self.ahead.take());
        let submitted: Vec<Array> = next.iter().chain(&ahead).cloned().collect();
        let mut sound = eval(&submitted).is_ok();
        // With a constraint, the token to yield next has run already.
        if let (Some(next), Some(_)) = (next, ahead) {
            match next.item::<u32>() {
                Ok(token) => context.tokens.push(token),
                Err(_) => sound = false,
            }
        }
        if !sound || matches!(self.finished, Some(FinishReason::Error(_))) {
            context.clear();
        }
        context
    }

    /// The token following `input` (`[L]` ids), not evaluated.
    fn step(&mut self, input: &Array) -> Result<Array> {
        let last = self.logits(input);
        self.sample(&last)
    }

    /// The logits after `input`, not evaluated.
    fn logits(&mut self, input: &Array) -> Array {
        let input = input.reshape([1, -1]);
        let last = self.model.last_logits(&input, &mut self.context.cache);
        if let Some(history) = &self.history {
            // The input joins the history before the processors run, as in mlx-lm.
            let joined = nuvec::ops::concatenate(&[history.clone(), input.reshape([-1])], 0);
            let len = joined.shape()[0];
            let keep = (self.options.penalties.window() as i32).min(len);
            self.history = Some(joined.i(len - keep..));
        }
        last
    }

    /// Submits the forward pass over `token`, the last one chosen.
    fn look_ahead(&mut self, token: &Array) -> Result<()> {
        let logits = self.logits(token);
        async_eval(std::slice::from_ref(&logits))?;
        self.ahead = Some(logits);
        Ok(())
    }

    /// [`Self::sample`] among the tokens the constraint allows next, if there is one.
    fn choose(&mut self, logits: &Array) -> Result<Array> {
        #[cfg(feature = "constrain")]
        if let Some(constraint) = &mut self.options.constraint {
            let vocab = logits.size() as i32;
            if let Some(allowed) = constraint.allowed(vocab as usize)? {
                let allowed = Array::from_slice(&allowed, [1, 1, vocab]);
                let logits = logits.reshape([1, 1, -1]);
                let none = Array::from(f32::NEG_INFINITY).astype(logits.dtype());
                return self.sample(&nuvec::ops::where_(&allowed, &logits, &none));
            }
        }
        self.sample(logits)
    }

    /// The step after `token`, whose logits are already on the way.
    #[cfg(feature = "constrain")]
    fn constrained_step(&mut self, ahead: Array, token: u32) -> Result<Option<Array>> {
        if let Some(constraint) = &mut self.options.constraint {
            constraint.accept(token)?;
            if constraint.is_done() {
                self.end(FinishReason::EndOfSequence, Some(ahead));
                return Ok(None);
            }
        }
        let next = self.choose(&ahead)?;
        async_eval(std::slice::from_ref(&next))?;
        if self.produced + 1 < self.options.max_tokens {
            self.look_ahead(&next)?;
        }
        Ok(Some(next))
    }

    /// The token drawn from the logits `[1, 1, vocab]`, not evaluated.
    fn sample(&mut self, logits: &Array) -> Result<Array> {
        let last = logits.reshape([1, -1]);
        let last = match &self.history {
            Some(history) => self.options.penalties.apply(history, &last)?,
            None => last,
        };
        let eos = &self.model.config.eos_token_ids;
        let last = self.options.mask(last, eos, self.produced + 1);
        let sampler = &self.options.sampler;
        let token = if sampler.temperature == 0.0 {
            sampler.sample(&last)?
        } else {
            let key = self.keys.next()?;
            // Log-probabilities, as mlx-lm samples from.
            let logprobs = last.subtract(last.logsumexp_keepdims(-1));
            sampler.sample_with(&logprobs, key.as_ref())?
        };
        // A pipeline stage yields rank 0's token (the only rank that runs the head).
        let deterministic = sampler.temperature == 0.0 || self.options.seed.is_some();
        Ok(self.model.share_sampled(&token, deterministic))
    }

    /// The cache (one per layer), for inspection (its length, its memory): the positions
    /// the model has been fed, that is the prompt and the tokens yielded so far, the last
    /// one only if the step after it was submitted (it is unless the generation ended).
    pub fn cache(&self) -> &[KvCache] {
        &self.context.cache
    }

    /// How many tokens of the prompt had been read before ([`GenerateOptions::session`]).
    pub fn cached_tokens(&self) -> usize {
        self.cached
    }

    /// Why the generation ended, once it has (the iterator returned its last item).
    pub fn finish_reason(&self) -> Option<&FinishReason> {
        self.finished.as_ref()
    }

    /// Ends the generation: the step submitted after the last token, if any, is waited
    /// for and dropped.
    fn end(&mut self, reason: FinishReason, submitted: Option<Array>) {
        if let Some(step) = submitted {
            let _ = eval(std::slice::from_ref(&step));
        }
        self.finished = Some(reason);
    }
}

/// Whether the allocator's cache is emptied when the caller asks for the token after
/// `produced` tokens: after the first and every 256 after it, as mlx-lm's `generate_step`
/// clears after yielding token `n` with `n % 256 == 0` (outside that token's time).
fn clears_before(produced: usize) -> bool {
    produced > 0 && (produced - 1).is_multiple_of(256)
}

impl Iterator for Generation<'_> {
    type Item = Result<u32>;

    fn next(&mut self) -> Option<Result<u32>> {
        let y = self.next.take()?;
        if clears_before(self.produced) {
            release_cache();
        }
        self.produced += 1;
        let mut next = self.ahead.take();
        let ahead = next.is_some();
        if self.produced < self.options.max_tokens && !ahead {
            // Submit the following step, then wait for this token (mlx-lm's order): the GPU
            // never waits for the host between steps. The cache the step writes is still in
            // flight; nothing else refers to it, so it is updated in place.
            let step = match self.step(&y) {
                Ok(step) => step,
                Err(e) => {
                    self.end(FinishReason::Error(e.clone()), None);
                    return Some(Err(e));
                }
            };
            if let Err(e) = async_eval(std::slice::from_ref(&step)) {
                self.end(FinishReason::Error(e.clone()), None);
                return Some(Err(e));
            }
            next = Some(step);
        }
        let token = match y.item::<u32>() {
            Ok(token) => token,
            Err(e) => {
                self.end(FinishReason::Error(e.clone()), next);
                return Some(Err(e));
            }
        };
        if next.is_some() {
            self.context.tokens.push(token);
        }
        let eos = &self.model.config.eos_token_ids;
        let (emit, reason) = judge(&self.options, eos, &mut self.stops, token, self.produced);
        if let Some(reason) = reason {
            self.end(reason, next);
            return emit.then_some(Ok(token));
        }
        #[cfg(feature = "constrain")]
        if let Some(logits) = next.take_if(|_| ahead) {
            next = match self.constrained_step(logits, token) {
                Ok(next) => next,
                Err(e) => {
                    self.end(FinishReason::Error(e.clone()), None);
                    return Some(Err(e));
                }
            };
        }
        self.next = next;
        Some(Ok(token))
    }
}

#[cfg(test)]
mod tests {
    /// mlx-lm's schedule: token `n` (0-based) is followed by a clear when `n % 256 == 0`.
    #[test]
    fn the_cache_is_cleared_after_mlx_lm_s_tokens() {
        let clears: Vec<usize> = (0..800).filter(|&p| super::clears_before(p)).collect();
        assert_eq!(clears, [1, 257, 513, 769]);
    }

    /// Prefilling prompts of the same length together gives each row's cache the keys and
    /// values of the prompt prefilled alone (the `Batcher`'s grouped prefill), for every
    /// family's attention layers: sliding windows, K = V layers with their own KV-head
    /// count, KV-shared layers, Gated DeltaNet states.
    #[test]
    fn grouped_prefill_rows_equal_each_prompt_alone() {
        nuvec::with_row_exact(|| {
            use super::prefill_rows;
            use nuvec::Array;
            if !nuvec::with_stream(nuvec::Device::gpu(0), || {
                (nuvec::Array::from(1.0f32) + 1.0).eval().is_ok()
            }) {
                return;
            }
            let bits = |a: &Array| {
                a.astype(nuvec::DType::F32)
                    .view(nuvec::DType::U32)
                    .to_vec::<u32>()
                    .unwrap()
            };
            for name in [
                "gemma4_moe_q4",
                "qwen3_5_q4",
                "qwen3_5_moe_q4",
                "gpt_oss_q4",
            ] {
                let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                    .join("tests/fixtures")
                    .join(name);
                let model = crate::load_model(&dir).unwrap();
                for len in [9u32, 70, 186] {
                    let rows: Vec<Vec<u32>> = (0..4u32)
                        .map(|r| (0..len).map(|t| (t * 7 + r * 3) % 50 + 1).collect())
                        .collect();
                    let refs: Vec<&[u32]> = rows.iter().map(Vec::as_slice).collect();
                    let mut both = model.new_cache();
                    prefill_rows(&model, &mut both, &refs, 2048).unwrap();
                    for (i, row) in rows.iter().enumerate() {
                        let mut alone = model.new_cache();
                        prefill_rows(&model, &mut alone, &[row.as_slice()], 2048).unwrap();
                        for (layer, (b, a)) in both.iter().zip(&alone).enumerate() {
                            let b = b.row(i);
                            let (bs, as_) = (b.state(), a.state());
                            assert_eq!(bs.len(), as_.len(), "{name} layer {layer}");
                            for (x, y) in bs.iter().zip(&as_) {
                                assert_eq!(x.shape(), y.shape(), "{name} layer {layer} row {i}");
                                assert!(
                                    bits(x) == bits(y),
                                    "{name} length {len} layer {layer} row {i}: cache differs"
                                );
                            }
                        }
                    }
                }
            }
        });
    }
    use std::cell::Cell;

    use super::Wired;

    /// A prompt read in chunks allocates its keys and values once, with room for a token, and
    /// so does the next one read after it.
    #[test]
    fn a_prompt_in_chunks_allocates_once() {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/qwen3_f32");
        let model = crate::load_model(std::path::Path::new(dir)).unwrap();
        nuvec::with_stream(nuvec::Device::cpu(), || {
            let mut context = crate::Context::new(&model);
            for (read, capacity) in [(512, 768), (700, 1280)] {
                let tokens: Vec<u32> = (0..read).map(|t| t % 50 + 1).collect();
                context.read(&model, &tokens, 100).unwrap();
                for state in context.cache.iter().flat_map(|c| c.state()) {
                    assert_eq!(state.shape()[2], capacity);
                }
            }
        });
    }

    #[test]
    fn cpu_stream_leaves_wired_limit_alone() {
        nuvec::with_stream(nuvec::Device::cpu(), || {
            assert!(!super::WiredLimit::new().active);
        });
    }

    /// Two overlapping holders raise the limit once and restore the original only after
    /// both ended, whatever order they end in.
    #[test]
    fn overlapping_wired_limits_restore_after_the_last() {
        let limit = Cell::new(100usize);
        let raise = || Some(limit.replace(1000)).filter(|&previous| previous < 1000);
        let restore = |previous| limit.set(previous);
        let mut wired = Wired {
            holders: 0,
            previous: None,
        };
        wired.acquire(raise);
        wired.acquire(|| unreachable!("raised once"));
        assert_eq!(limit.get(), 1000);
        wired.release(restore);
        assert_eq!(limit.get(), 1000, "the other generation still runs");
        wired.release(restore);
        assert_eq!(limit.get(), 100, "restored after the last");
        // A limit already as high is left alone.
        limit.set(1000);
        wired.acquire(raise);
        wired.release(|_| unreachable!("nothing to restore"));
        assert_eq!(limit.get(), 1000);
    }
}
