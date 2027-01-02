//! Serving many requests at once: a [`Batcher`] admits requests while there is room, reads
//! their prompts, and decodes every running request in one forward pass per step, finishing
//! each at an end-of-sequence token (not emitted) or its token budget.
//!
//! [`Batch`](crate::Batch) runs one on a thread of its own and speaks text and messages.
//!
//! # Prompts
//!
//! Prompts are read beside the running requests, a few layers at a time, for about as long per
//! step as decoding takes. Turns alternate between the oldest prompt and the one with the least
//! left to read. While nothing decodes, prompts of one length (more than 64 tokens) are read
//! together on quantized models, as in mlx-lm's `BatchGenerator`.
//!
//! A request goes on from the longest start it shares with another: one that runs, one that is
//! being read, or one of the last that finished ([`BatcherOptions::shared_prefixes`]). A
//! request with a [`Session`] goes on from that.
//!
//! # Decoding
//!
//! Products route as MLX routes them, so a request's tokens can depend in their low bits
//! on the requests batched with it, as in mlx-lm. A request with
//! [`row_exact`](GenerateOptions::row_exact) gets the tokens it gets alone: while it is
//! in the batcher, every decoding step runs row-exact ([`nuvec::with_row_exact`]), at some cost
//! in throughput, and it shares no start.
//!
//! Decoding is pipelined as [`generate`](crate::generate()): a step submits the next
//! decoding step, fed with the tokens of the step before, then reads those tokens (one
//! host read per step, every row sampled on the GPU), so the GPU never waits for the host.
//! With a constraint in the batch, the next forward pass is submitted instead, and what it may
//! sample is worked out while it runs. At most one step is in flight (on a pipeline stage, one
//! micro-batch of the running requests per stage, so every stage works on a different one). A
//! request that ends while its next step is in flight emits nothing from it. The step after a
//! request joins or is preempted runs without lookahead.
//!
//! # Limits
//!
//! State counts against the memory limit. At the limit, kept state goes first; then the
//! youngest request is preempted: it waits again with its prompt and the tokens it has
//! produced, to be read anew. Reading them instead of decoding them can change the low bits
//! of what follows. A request that no longer fits even alone finishes with
//! [`FinishReason::CacheFull`].
//!
//! When a batched forward pass cannot be built (a constraint or a shape is at fault), each
//! request is run alone; the requests that fail alone finish with [`FinishReason::Error`]
//! and the others go on (a request may still emit the token that was in flight before the
//! failing step). When its evaluation fails, such as a GPU out of memory, the state it was to
//! write is lost, and the requests in it finish with the error. A request whose prompt cannot be
//! read, or whose constraint cannot go on, finishes the same way.

use std::collections::VecDeque;
use std::time::{Duration, Instant};

use nuvec::{Array, Error, Result, async_eval, distributed, eval, ops};

use crate::context::{Context, Hidden, Reading, Step};
use crate::footprint::StateSize;
pub use crate::generate::FinishReason;
use crate::generate::{GenerateOptions, Keys, judge, open, prefill, prefill_rows};
use crate::model::{KvCache, KvQuant, Model};
use crate::session::Session;
use crate::stop::StopState;

/// Tokens to read from which prompts of one length are read in one batch (more than every
/// quantized product's matrix-vector limit, 33 rows), and how many prompts at most (mlx-lm's
/// `prefill_batch_size`).
const BATCHED_PREFILL_MIN: usize = 64;
const BATCHED_PREFILL_ROWS: usize = 8;

/// The positions a request has room for when it is admitted, so that a full batcher does not
/// admit a request only to preempt it.
const HEADROOM: usize = 256;

/// Prompt tokens per chunk while others decode: a layer of it takes about as long as a step.
const CHUNK: usize = 512;

/// How long a step reads prompts when nothing decodes.
const IDLE: Duration = Duration::from_millis(100);

/// A start shorter than this is read again rather than shared.
const SHARED_MIN: usize = 32;

/// A request of a [`Batcher`].
pub type RequestId = usize;

/// What a [`Batcher::step`] produced.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Event {
    /// The next token of a request.
    Token {
        /// The request.
        id: RequestId,
        /// The token.
        token: u32,
    },
    /// A request has finished (after its last token).
    Finished {
        /// The request.
        id: RequestId,
        /// Why it finished.
        reason: FinishReason,
        /// How many tokens of its prompt had been read before, by its session or by others.
        cached_tokens: usize,
    },
}

/// What a [`Batcher`] is doing and has done ([`Batcher::stats`]).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct BatcherStats {
    /// Requests that wait to be admitted.
    pub waiting: usize,
    /// Requests whose prompts are being read.
    pub reading: usize,
    /// Requests that decode.
    pub running: usize,
    /// Finished requests whose state is kept for others.
    pub kept: usize,
    /// The bytes of all state: read, running and kept.
    pub nbytes: usize,
    /// The bytes it may take ([`BatcherOptions::memory`]).
    pub memory_limit: usize,
    /// Requests preempted so far, each counted once per preemption.
    pub preemptions: usize,
    /// Prompt tokens of all requests so far that were admitted.
    pub prompt_tokens: usize,
    /// How many of them did not have to be read.
    pub cached_tokens: usize,
    /// Tokens generated so far.
    pub generated_tokens: usize,
}

/// A request, waiting, reading its prompt or running.
#[derive(Debug)]
pub(crate) struct Request {
    id: RequestId,
    /// The prompt, followed by the tokens produced so far.
    tokens: Vec<u32>,
    options: GenerateOptions,
    /// Gets the context back at the end.
    session: Option<Session>,
    produced: usize,
    /// Its sampling keys (from its seed), continued across preemptions.
    keys: Keys,
    /// Its progress through its stop strings, continued across preemptions.
    stops: StopState,
    /// What it has read: while waiting, what it goes on from; while running, all but its last
    /// token (that too once the next step is in flight). Empty while a chunk is read.
    context: Context,
    /// The chunk being read, with the context.
    chunk: Option<Reading>,
    /// Whether the chunk ends where a checkpoint is needed.
    marked: bool,
    /// Whether its prompt was begun: what it goes on from is settled.
    begun: bool,
    /// Whether reading its prompt together with others has failed.
    apart: bool,
    /// The position a later prompt probably shares ([`Context::checkpoint`]).
    mark: Option<usize>,
    /// How many tokens of the prompt had been read before; `None` until it is known.
    cached: Option<usize>,
    /// The bytes of the checkpoints its context came with, and of all it came with.
    saved: usize,
    held: usize,
}

impl Request {
    /// Gives up a request that was never queued.
    pub(crate) fn withdraw(self) {
        if let Some(session) = self.session {
            session.put(self.context);
        }
    }

    /// The state, wherever it is.
    fn state(&self) -> &Context {
        self.chunk.as_ref().map_or(&self.context, Reading::context)
    }

    /// The prompt tokens left to read.
    fn left(&self) -> usize {
        (self.tokens.len() - 1).saturating_sub(self.state().len())
    }

    /// Whether other requests may go on from its state, and it from theirs.
    fn shares(&self) -> bool {
        !self.options.row_exact
    }

    /// The tokens that may come next, by id; `None` for all of them.
    fn allowed(&mut self, vocab: usize) -> Result<Option<Vec<bool>>> {
        #[cfg(feature = "constrain")]
        if let Some(constraint) = &mut self.options.constraint {
            return constraint.allowed(vocab);
        }
        let _ = vocab;
        Ok(None)
    }

    /// Goes on after `token`; whether the output is complete.
    fn accept(&mut self, token: u32) -> Result<bool> {
        #[cfg(feature = "constrain")]
        if let Some(constraint) = &mut self.options.constraint {
            constraint.accept(token)?;
            return Ok(constraint.is_done());
        }
        let _ = token;
        Ok(false)
    }
}

/// A queue with `waiting` requests refuses one more.
pub(crate) fn full(waiting: usize) -> Error {
    Error::Busy(format!("batcher: {waiting} requests are waiting already"))
}

/// Checks a request where it is made, so that it fails no other one.
#[derive(Debug, Clone)]
pub(crate) struct Intake {
    /// The most bytes all state may take.
    memory: usize,
    /// What a state takes.
    size: StateSize,
}

impl Intake {
    /// The request for the tokens after `prompt`, with the state of its session. `mark`: where a
    /// later prompt will probably part from this one.
    pub(crate) fn request(
        &self,
        model: &Model,
        prompt: Vec<u32>,
        mut options: GenerateOptions,
        mark: Option<usize>,
    ) -> Result<Request> {
        let invalid = |msg: String| Error::InvalidArgument(format!("batcher: {msg}"));
        if prompt.is_empty() {
            return Err(invalid("empty prompt".into()));
        }
        options.validate()?;
        if model.stage().is_some() {
            options.plain_only("Batcher: a pipeline stage")?;
        }
        let vocab = model.config.vocab_size;
        let biased = options.penalties.logit_bias.iter().map(|&(id, _)| id);
        let mut ids = prompt.iter().copied().chain(biased);
        if let Some(id) = ids.find(|&id| id as usize >= vocab) {
            return Err(invalid(format!(
                "token {id} is outside the vocabulary of {vocab}"
            )));
        }
        let session = options.session.take();
        let (context, marked) = match &session {
            Some(session) => session.take(model)?,
            None => (Context::new(model), None),
        };
        let request = Request {
            id: 0,
            tokens: prompt,
            keys: Keys::new(options.seed),
            options,
            session,
            produced: 0,
            stops: StopState::default(),
            saved: context.saved_bytes(),
            held: context.nbytes(),
            context,
            chunk: None,
            marked: false,
            begun: false,
            apart: false,
            mark: mark.or(marked),
            cached: None,
        };
        let refused = match request.context.is_empty() {
            true => Ok(()),
            false => request.context.check(model, &[]),
        };
        let refused = refused.and_then(|()| match self.fits(&request) {
            true => Ok(()),
            false => Err(invalid(format!(
                "a prompt of {} tokens needs {} bytes of the {} there are",
                request.tokens.len(),
                self.state_bytes(&request, 1),
                self.memory
            ))),
        });
        match refused {
            Ok(()) => Ok(request),
            Err(e) => {
                request.withdraw();
                Err(e)
            }
        }
    }

    /// The most bytes of `request`'s state once it has read all its tokens and `ahead` more.
    fn state_bytes(&self, request: &Request, ahead: usize) -> usize {
        let positions = request.tokens.len() + ahead;
        let read = request.saved + self.size.bytes(positions, &request.options);
        // A context it shares only the start of keeps its longer caches.
        read.max(request.held)
    }

    /// Whether `request` fits alone, with room for one more token.
    fn fits(&self, request: &Request) -> bool {
        self.state_bytes(request, 1) <= self.memory
    }
}

/// Prompts of one length, being read as one batch.
#[derive(Debug)]
struct Together {
    ids: Vec<RequestId>,
    exact: bool,
    chunk: Reading,
}

/// The caches of each of `rows` sequences in a batch.
fn split(batch: Vec<KvCache>, rows: usize) -> Result<Vec<Vec<KvCache>>> {
    let mut caches = vec![Vec::with_capacity(batch.len()); rows];
    // One layer at a time: only one is there twice.
    for layer in batch {
        let rows: Vec<KvCache> = (0..rows).map(|i| layer.row(i)).collect();
        eval(&rows.iter().flat_map(KvCache::state).collect::<Vec<_>>())?;
        caches.iter_mut().zip(rows).for_each(|(c, r)| c.push(r));
    }
    Ok(caches)
}

/// What a finished request has read, for others that begin alike.
#[derive(Debug)]
struct Kept {
    context: Context,
    /// The context's bytes, which do not change while it is kept.
    nbytes: usize,
    quant: Option<KvQuant>,
}

/// How many tokens `a` and `b` begin with alike.
fn common(a: &[u32], b: &[u32]) -> usize {
    std::iter::zip(a, b).take_while(|(a, b)| a == b).count()
}

/// A submitted step whose tokens have not been read.
#[derive(Debug)]
struct InFlight {
    /// Its requests, in row order (one finished since is skipped).
    rows: Vec<RequestId>,
    /// Their tokens, `[rows]`, submitted.
    tokens: Array,
    /// Requests whose contexts have read these tokens already, and the logits after them,
    /// submitted too: with a constraint, what they may give is known only once the tokens are.
    ahead: Option<(Vec<RequestId>, Array)>,
    submitted: Instant,
}

impl InFlight {
    fn new(rows: Vec<RequestId>, tokens: Array) -> Self {
        Self {
            rows,
            tokens,
            ahead: None,
            submitted: Instant::now(),
        }
    }

    /// Waits for it.
    fn wait(&self) {
        let logits = self.ahead.iter().map(|(_, logits)| logits);
        let all: Vec<Array> = logits.chain([&self.tokens]).cloned().collect();
        let _ = eval(&all);
    }
}

/// `logits` (`[rows, vocab]`) of the tokens that `masks` allow, the others at `-inf`.
fn constrained(logits: &Array, masks: &[Option<Vec<bool>>]) -> Array {
    if masks.iter().all(Option::is_none) {
        return logits.clone();
    }
    let vocab = logits.shape()[1];
    let all = vec![true; vocab as usize];
    let rows: Vec<&[bool]> = masks
        .iter()
        .map(|m| m.as_ref().unwrap_or(&all).as_slice())
        .collect();
    let allowed = Array::from_slice(&rows.concat(), [rows.len() as i32, vocab]);
    let none = Array::from(f32::NEG_INFINITY).astype(logits.dtype());
    ops::where_(&allowed, logits, &none)
}

/// `f`, row-exact ([`nuvec::with_row_exact`]) if `exact`.
fn exactly<R>(exact: bool, f: impl FnOnce() -> R) -> R {
    match exact {
        true => nuvec::with_row_exact(f),
        false => f(),
    }
}

/// Why submitting a step failed.
enum Failed {
    /// The forward pass: the contexts are as they were.
    Forward(Error),
    /// Sampling, after the contexts have read the step's tokens: they cannot go on.
    Sample(Error),
}

/// How a [`Batcher`] is sized and run. Start from the defaults and set what differs:
/// `BatcherOptions { max_batch: 4, ..Default::default() }`.
#[derive(Debug, Clone, PartialEq)]
pub struct BatcherOptions {
    /// The bytes that all state may take: keys, values and recurrent
    /// states, with the room caches grow by. `None` (the default): `memory_fraction` of the
    /// memory left once the model is loaded. A cache that grows is there twice until its copy
    /// is done.
    ///
    /// On a pipeline it counts all stages' state, and every rank needs the same.
    pub memory: Option<usize>,
    /// The share of the free memory that the default limit takes (0.9).
    pub memory_fraction: f64,
    /// Requests read and decoded together at most (32, as mlx-lm's `BatchGenerator`).
    pub max_batch: usize,
    /// Requests that wait at most (1,024). One more is refused with [`Error::Busy`].
    pub max_waiting: usize,
    /// Finished requests whose state is kept for others that begin alike (16), as long as
    /// memory allows. With 0, no request uses another's state: for clients that must not learn,
    /// from how fast an answer starts, what others have sent.
    pub shared_prefixes: usize,
    /// On a pipelined model, the micro-batches the running requests are split into, each
    /// with its own step in flight. `None` (the default): one per stage, so every stage
    /// works on a different one; 1 steps them as one batch. No effect on a whole model.
    pub micro_batches: Option<usize>,
}

impl Default for BatcherOptions {
    fn default() -> Self {
        Self {
            memory: None,
            memory_fraction: 0.9,
            max_batch: 32,
            max_waiting: 1024,
            shared_prefixes: 16,
            micro_batches: None,
        }
    }
}

impl BatcherOptions {
    /// Checks every field, naming the one that is invalid.
    pub fn validate(&self) -> Result<()> {
        let invalid = |msg: &str| Err(Error::InvalidArgument(format!("batcher: {msg}")));
        if self.max_batch == 0 || self.max_waiting == 0 {
            return invalid("max_batch and max_waiting must be at least 1");
        }
        if self.memory == Some(0) {
            return invalid("memory must be at least 1 byte");
        }
        if self.micro_batches == Some(0) {
            return invalid("micro_batches must be at least 1");
        }
        if !(self.memory_fraction > 0.0 && self.memory_fraction <= 1.0) {
            return invalid(&format!(
                "memory_fraction must be in (0, 1], not {}",
                self.memory_fraction
            ));
        }
        Ok(())
    }

    /// The limit in bytes, the same on every rank of a group.
    fn limit(&self, model: &Model) -> Result<usize> {
        if let Some(bytes) = self.memory {
            return Ok(bytes);
        }
        let free = nuvec::memory::available_memory()
            .unwrap_or_else(|| usize::try_from(nuvec::memory::physical_memory()).unwrap_or(0));
        let own = free as f64 * self.memory_fraction;
        let (group, share) = match (model.stage(), model.sharding()) {
            // This stage's part of the state, which is counted whole.
            (Some(stage), _) => {
                let (_, layers) = model.kv_layer_bytes();
                let all: usize = layers.iter().sum();
                let here: usize = layers[stage.layers()].iter().sum();
                (stage.group(), here.max(1) as f64 / all.max(1) as f64)
            }
            (None, Some(group)) => (group, 1.0),
            (None, None) => return Ok(own as usize),
        };
        let least = distributed::all_min(&Array::from((own / share) as f32), Some(group));
        Ok(least.item::<f32>()? as usize)
    }
}

/// Requests served together (see the [module documentation](self)).
#[derive(Debug)]
pub struct Batcher<'a> {
    model: &'a Model,
    options: BatcherOptions,
    intake: Intake,
    waiting: VecDeque<Request>,
    /// Requests whose prompts are being read.
    reading: Vec<Request>,
    /// Those of them that are read together, while nothing decodes.
    together: Option<Together>,
    running: Vec<Request>,
    /// The least recently used first.
    kept: Vec<Kept>,
    next_id: RequestId,
    /// The totals; the rest is counted when asked for.
    stats: BatcherStats,
    /// Requests to finish as cancelled at the next step.
    cancelled: Vec<RequestId>,
    /// The steps submitted and not read yet, oldest first: one, or on a pipeline stage one
    /// micro-batch per stage.
    in_flight: VecDeque<InFlight>,
    /// Whether the oldest prompt has the next turn.
    oldest: bool,
    /// Seconds per layer and prompt token, once measured.
    pace: Option<f64>,
    /// A fault hook: the forward pass fails whenever it includes this request.
    #[cfg(test)]
    fault: Option<RequestId>,
    /// Batched prefills so far.
    #[cfg(test)]
    batched: usize,
    /// Steps read so far (the allocator's cache is emptied every 512, as mlx-lm's).
    steps: usize,
    /// Keeps the weights resident between requests, as mlx-lm's `BatchGenerator`.
    _wired: crate::WiredLimit,
}

impl Drop for Batcher<'_> {
    /// Waits for the step in flight (its errors are moot) and gives sessions their contexts.
    fn drop(&mut self) {
        let all = self.reading.iter().chain(&self.running);
        self.cancelled = all.chain(&self.waiting).map(|r| r.id).collect();
        self.finish_cancelled(&mut Vec::new());
        self.in_flight.iter().for_each(InFlight::wait);
    }
}

impl<'a> Batcher<'a> {
    /// A batcher for `model` as `options` say ([`BatcherOptions`]); the options are
    /// checked first.
    pub fn new(model: &'a Model, options: BatcherOptions) -> Result<Self> {
        options.validate()?;
        Ok(Self {
            model,
            intake: Intake {
                memory: options.limit(model)?,
                size: StateSize::of(model),
            },
            options,
            waiting: VecDeque::new(),
            reading: Vec::new(),
            together: None,
            running: Vec::new(),
            kept: Vec::new(),
            next_id: 0,
            stats: BatcherStats::default(),
            cancelled: Vec::new(),
            in_flight: VecDeque::new(),
            oldest: true,
            pace: None,
            #[cfg(test)]
            fault: None,
            #[cfg(test)]
            batched: 0,
            steps: 0,
            _wired: crate::WiredLimit::new(),
        })
    }

    /// Queues a request and returns its id. The prompt must have at least one token and fit
    /// alone (with room for one token). Invalid settings and tokens outside the vocabulary are
    /// refused here, so that they fail no other request.
    ///
    /// Every option of [`generate()`](crate::generate()) applies. A
    /// [session](GenerateOptions::session) is busy until the request finishes. A full queue
    /// ([`BatcherOptions::max_waiting`]) is [`Error::Busy`].
    pub fn submit(&mut self, prompt: Vec<u32>, options: GenerateOptions) -> Result<RequestId> {
        if self.waiting.len() >= self.options.max_waiting {
            return Err(full(self.waiting.len()));
        }
        let request = self.intake.request(self.model, prompt, options, None)?;
        Ok(self.enqueue(request))
    }

    /// Queues a request from [`Intake::request`].
    pub(crate) fn enqueue(&mut self, mut request: Request) -> RequestId {
        let id = self.next_id;
        self.next_id += 1;
        request.id = id;
        if request.options.max_tokens == 0 {
            // Nothing to produce: finished at the next step.
            self.waiting.push_front(request);
        } else {
            self.waiting.push_back(request);
        }
        id
    }

    /// What decides whether a request can be queued.
    pub(crate) fn intake(&self) -> Intake {
        self.intake.clone()
    }

    /// How many prompt tokens of an admitted request had been read before.
    pub(crate) fn cached_tokens(&self, id: RequestId) -> Option<usize> {
        let mut all = self.running.iter().chain(&self.reading);
        all.find(|r| r.id == id)?.cached
    }

    /// Cancels a request: it finishes with
    /// [`FinishReason::Cancelled`] at the next [`Batcher::step`], which frees its state
    /// (no token of a step in flight is emitted). Returns `false` (and nothing happens)
    /// for an unknown, finished or already cancelled request.
    pub fn cancel(&mut self, id: RequestId) -> bool {
        let mut all = self
            .waiting
            .iter()
            .chain(&self.reading)
            .chain(&self.running);
        if !all.any(|r| r.id == id) || self.cancelled.contains(&id) {
            return false;
        }
        self.cancelled.push(id);
        true
    }

    /// Whether any request has not finished.
    pub fn is_busy(&self) -> bool {
        !(self.waiting.is_empty() && self.reading.is_empty() && self.running.is_empty())
    }

    /// What it is doing, and the totals since it was made.
    pub fn stats(&self) -> BatcherStats {
        let requests = self.reading.iter().chain(&self.running).map(Request::state);
        let together = self.together.iter().map(|group| group.chunk.context());
        let contexts = requests.chain(together).map(Context::nbytes);
        let kept = self.kept.iter().map(|k| k.nbytes);
        BatcherStats {
            waiting: self.waiting.len(),
            reading: self.reading.len(),
            running: self.running.len(),
            kept: self.kept.len(),
            nbytes: contexts.chain(kept).sum(),
            memory_limit: self.intake.memory,
            ..self.stats
        }
    }

    /// The index of running request `id`.
    fn index(&self, id: RequestId) -> Option<usize> {
        self.running.iter().position(|r| r.id == id)
    }

    /// The bytes of the admitted requests once each has read `ahead` more tokens.
    fn used(&self, ahead: usize) -> usize {
        let admitted = self.reading.iter().chain(&self.running);
        admitted.map(|r| self.intake.state_bytes(r, ahead)).sum()
    }

    /// Drops kept state, the least recently used first, until it fits beside `used` bytes;
    /// whether those fit at all.
    fn make_way(&mut self, used: usize) -> bool {
        let sizes: Vec<usize> = self.kept.iter().map(|k| k.nbytes).collect();
        let mut kept: usize = sizes.iter().sum();
        let drop = sizes.iter().take_while(|&&size| {
            let over = used + kept > self.intake.memory;
            kept -= if over { size } else { 0 };
            over
        });
        let drop = drop.count();
        self.kept.drain(..drop);
        used <= self.intake.memory
    }

    /// Finishes the cancelled requests.
    fn finish_cancelled(&mut self, events: &mut Vec<Event>) {
        for id in std::mem::take(&mut self.cancelled) {
            let place = |all: &[Request]| all.iter().position(|r| r.id == id);
            let request = if let Some(i) = self.waiting.iter().position(|r| r.id == id) {
                self.waiting.remove(i)
            } else if let Some(i) = place(&self.reading) {
                Some(self.reading.remove(i))
            } else {
                self.catch_up(id);
                place(&self.running).map(|i| self.running.remove(i))
            };
            if let Some(request) = request {
                self.finish(request, FinishReason::Cancelled, events);
            }
        }
    }

    /// Tells the context of running request `id` the token it has read in a step in flight.
    fn catch_up(&mut self, id: RequestId) {
        for flight in &self.in_flight {
            let read = |(ids, _): &(Vec<RequestId>, Array)| ids.contains(&id);
            if !flight.ahead.as_ref().is_some_and(read) {
                continue;
            }
            let row = flight.rows.iter().position(|&r| r == id);
            let tokens = flight.tokens.to_vec::<u32>().ok();
            let token = tokens.zip(row).map(|(tokens, row)| tokens[row]);
            if let Some(r) = self.running.iter_mut().find(|r| r.id == id) {
                match token {
                    Some(token) => r.context.tokens.push(token),
                    None => r.context.clear(),
                }
            }
        }
    }

    /// Whether the first waiting request would be admitted (or finished) by
    /// [`admit`](Self::admit) now.
    fn admissible(&self) -> bool {
        self.waiting.front().is_some_and(|front| {
            front.options.max_tokens == front.produced
                || !self.intake.fits(front)
                || self.has_room_for(front)
        })
    }

    /// Whether `request` can run next to the admitted requests, without kept state.
    fn has_room_for(&self, request: &Request) -> bool {
        let admitted = self.reading.len() + self.running.len();
        admitted == 0
            || admitted < self.options.max_batch
                && self.used(HEADROOM) + self.intake.state_bytes(request, HEADROOM)
                    <= self.intake.memory
    }

    /// Admits waiting requests while there is room.
    fn admit(&mut self, events: &mut Vec<Event>) {
        while self.admissible() {
            let request = self.waiting.pop_front().expect("front");
            if request.options.max_tokens == request.produced {
                self.finish(request, FinishReason::Length, events);
            } else if !self.intake.fits(&request) {
                // Grown by preemption beyond what fits.
                self.finish(request, FinishReason::CacheFull, events);
            } else {
                self.make_way(self.used(HEADROOM) + self.intake.state_bytes(&request, HEADROOM));
                self.reading.push(request);
            }
        }
    }

    /// Reads prompts beside the running requests: for as long as the step in flight takes, or
    /// [`IDLE`] when nothing decodes. Requests that have read theirs join the running ones.
    fn read_prompts(&mut self, events: &mut Vec<Event>) {
        if self.model.stage().is_some() {
            return self.read_whole(events);
        }
        if self.running.is_empty() {
            let start = Instant::now();
            while start.elapsed() < IDLE {
                if let Some(group) = self.together.take() {
                    self.read_together(group);
                    continue;
                }
                let group = self.group();
                if group.len() > 1 {
                    match self.gather(&group) {
                        Ok(group) => self.together = Some(group),
                        Err(_) => group.iter().for_each(|&i| self.reading[i].apart = true),
                    }
                } else if let Some(i) = self.turn() {
                    self.read_on(i, 1, events);
                } else {
                    return;
                }
            }
        } else if !self.reading.is_empty() {
            // How long the step takes, with nothing of ours behind it yet.
            let decoding = self.in_flight.back().map_or(Duration::ZERO, |flight| {
                flight.wait();
                flight.submitted.elapsed()
            });
            let mut time = decoding.as_secs_f64();
            let mut behind = true;
            while let Some(i) = self.turn() {
                let next = self.reading[i].chunk.as_ref();
                let tokens = next.map_or(self.reading[i].left().min(CHUNK), Reading::tokens);
                // Without a measurement, enough layers to make one.
                let (layer, least) = match self.pace {
                    Some(pace) => (pace * tokens as f64, 1),
                    None => (f64::MAX, 3),
                };
                if std::mem::take(&mut behind) && next.is_some() {
                    // The step waited for the layer left running.
                    time -= layer;
                }
                let layers = ((time / layer) as usize).max(least);
                time -= self.read_on(i, layers, events) as f64 * layer;
                if time < layer {
                    break;
                }
            }
        }
    }

    /// Whose turn it is to read: the oldest request's, or that of the one with the least left.
    /// One that will share what another is reading waits for it.
    fn turn(&mut self) -> Option<usize> {
        let ready = (0..self.reading.len()).filter(|&i| !self.waits(i));
        let left = |&i: &usize| (self.reading[i].left(), self.reading[i].id);
        let next = match self.oldest {
            true => ready.min_by_key(|&i| self.reading[i].id),
            false => ready.min_by_key(left),
        };
        self.oldest = !self.oldest;
        next
    }

    /// Whether request `i` of those reading waits for the start it shares with one that is
    /// further on.
    fn waits(&self, i: usize) -> bool {
        let request = &self.reading[i];
        if request.begun || !self.shares(request) {
            return false;
        }
        let found = self.donor(request).map_or(0, |(_, at)| at);
        self.reading.iter().any(|r| {
            let same = r.begun && r.shares() && r.options.kv_quant == request.options.kv_quant;
            same && common(&r.tokens[..r.tokens.len() - 1], &request.tokens)
                > found.max(request.state().len()).max(SHARED_MIN - 1)
        })
    }

    /// Whether `request` uses the state of others.
    fn shares(&self, request: &Request) -> bool {
        self.options.shared_prefixes > 0 && request.shares()
    }

    /// The state that shares the longest start with `request`, if it helps, and how long that
    /// is: of kept (`Ok`) or other requests (`Err`), those at rest.
    fn donor(&self, request: &Request) -> Option<(std::result::Result<usize, RequestId>, usize)> {
        let end = request.tokens.len() - 1;
        let reach = |context: &Context, end: usize| {
            context.reach(common(context.tokens(), &request.tokens[..end]))
        };
        // One that has read a token still on its way is past the end of its tokens.
        let steps = self.in_flight.iter().flat_map(|f| &f.ahead);
        let ahead: Vec<RequestId> = steps.flat_map(|(ids, _)| ids).copied().collect();
        let quant = request.options.kv_quant;
        let kept = self.kept.iter().enumerate();
        let kept = kept
            .filter(|(_, k)| k.quant == quant)
            .map(|(i, k)| (Ok(i), reach(&k.context, end)));
        let others = self.reading.iter().chain(&self.running);
        let others = others
            .filter(|r| r.id != request.id && r.shares() && r.options.kv_quant == quant)
            .map(|r| {
                let last = r.context.len() - usize::from(ahead.contains(&r.id));
                (Err(r.id), reach(&r.context, end.min(last)))
            });
        let own = request
            .context
            .reach(common(request.context.tokens(), &request.tokens));
        kept.chain(others)
            .max_by_key(|&(_, at)| at)
            .filter(|&(_, at)| at >= SHARED_MIN && at > own)
    }

    /// Settles what request `i` of those reading goes on from, and takes it back to there.
    fn begin(&mut self, i: usize) -> Result<()> {
        let mut request = self.reading.remove(i);
        let begun = self.share(&mut request).and_then(|()| {
            let Request {
                context,
                tokens,
                options,
                ..
            } = &mut request;
            open(self.model, context, tokens, options)
        });
        if let Ok(cached) = begun {
            request.begun = true;
            if request.cached.is_none() {
                request.cached = Some(cached);
                self.stats.prompt_tokens += request.tokens.len();
                self.stats.cached_tokens += cached;
            }
            let left = request.left();
            request
                .context
                .cache
                .iter_mut()
                .for_each(|c| c.expect(left));
        }
        self.reading.insert(i, request);
        begun.map(drop)
    }

    /// Gives `request` the state of another that begins alike.
    fn share(&mut self, request: &mut Request) -> Result<()> {
        if !self.shares(request) {
            return Ok(());
        }
        let Some((donor, at)) = self.donor(request) else {
            return Ok(());
        };
        let mut context = match donor {
            // One that goes on with most of it needs no copy.
            Ok(k) if at * 2 >= self.kept[k].context.len() => self.kept.remove(k).context,
            Ok(k) => {
                let kept = self.kept.remove(k);
                let context = kept.context.clone();
                self.kept.push(kept);
                context
            }
            Err(id) => {
                let mut others = self.reading.iter().chain(&self.running);
                let other = others.find(|r| r.id == id);
                other.expect("a donor").context.clone()
            }
        };
        context.rewind(at)?;
        if context.nbytes()
            > self
                .intake
                .size
                .bytes(request.tokens.len() + HEADROOM, &request.options)
        {
            context.shrink()?;
        }
        (request.saved, request.held) = (context.saved_bytes(), context.nbytes());
        let fits = self.used(0) + self.intake.state_bytes(request, HEADROOM);
        if self.make_way(fits) {
            request.context = context;
        } else {
            (request.saved, request.held) =
                (request.context.saved_bytes(), request.context.nbytes());
        }
        Ok(())
    }

    /// Runs up to `layers` layers of the prompt of request `i` of those reading, and says how
    /// many. The request moves on once it has read all but the last token, or fails.
    fn read_on(&mut self, i: usize, layers: usize, events: &mut Vec<Event>) -> usize {
        match self.read_layers(i, layers) {
            Ok(ran) => {
                if self.reading[i].begun && self.reading[i].left() == 0 {
                    let mut request = self.reading.remove(i);
                    request.context.checkpoint();
                    self.running.push(request);
                }
                ran
            }
            Err(e) => {
                let request = self.reading.remove(i);
                self.finish(request, FinishReason::Error(e), events);
                0
            }
        }
    }

    fn read_layers(&mut self, i: usize, layers: usize) -> Result<usize> {
        if !self.reading[i].begun {
            self.begin(i)?;
        }
        let fresh = self.reading[i].chunk.is_none();
        if fresh {
            let (end, marked) = self.chunk_end(i);
            let request = &mut self.reading[i];
            request.marked = marked;
            let at = request.context.len();
            if at == end {
                return Ok(0);
            }
            let tokens = &request.tokens[at..end];
            request.chunk = Some(request.context.begin(self.model, tokens, Hidden::None)?);
        }
        let request = &mut self.reading[i];
        let chunk = request.chunk.as_mut().expect("a chunk");
        let (left, tokens) = (chunk.left(), chunk.tokens());
        if left == 0 {
            let chunk = request.chunk.take().expect("a chunk");
            request.context = chunk.finish()?.0;
            if request.marked {
                request.context.checkpoint();
            }
            return Ok(0);
        }
        let ran = left.min(layers);
        let start = Instant::now();
        chunk.submit(ran)?;
        // The layers waited for: not the last, nor the first, whose keys and values come before
        // most of its work.
        let waited = ran.saturating_sub(1 + usize::from(fresh));
        if waited > 0 {
            let layer = start.elapsed().as_secs_f64() / waited as f64;
            self.pace = Some(layer / tokens as f64);
        } else {
            // One that is too high would never be measured again.
            self.pace = self.pace.map(|pace| pace * 0.9995);
        }
        Ok(ran)
    }

    /// Where the next chunk of request `i` of those reading ends: after
    /// [`GenerateOptions::prefill_step`] tokens, sooner while others decode, and where another
    /// request will go on from, if the model needs a checkpoint there (then `true`).
    fn chunk_end(&self, i: usize) -> (usize, bool) {
        let request = &self.reading[i];
        let (at, end) = (request.context.len(), request.tokens.len() - 1);
        let mut step = request.options.prefill_step.max(1);
        if !self.running.is_empty() && request.shares() {
            step = step.min(CHUNK);
        }
        let end = end.min(at + step);
        if self.model.rewinds_freely() {
            return (end, false);
        }
        let others = self.reading.iter().chain(&self.waiting);
        let shared = others
            .filter(|r| self.shares(request) && self.shares(r) && !r.begun)
            .map(|r| common(&r.tokens[..r.tokens.len() - 1], &request.tokens))
            .filter(|&shared| shared >= SHARED_MIN);
        let marks = shared.chain(request.mark);
        let next = marks.filter(|&m| m > at && m <= end).min();
        (next.unwrap_or(end), next.is_some())
    }

    /// The requests, of those that wait for their first turn, to read as one batch: those of
    /// the oldest's length that share no long start with it, one chunk of tokens at most.
    /// Longer prompts gain nothing and would hold others up.
    fn group(&self) -> Vec<usize> {
        let fresh = |r: &Request| {
            !r.begun
                && !r.apart
                && r.context.is_empty()
                && !(self.shares(r) && self.donor(r).is_some())
        };
        let Some(first) = self.reading.iter().position(fresh) else {
            return Vec::new();
        };
        let a = &self.reading[first];
        let with = |&i: &usize| {
            let b = &self.reading[i];
            let shared = common(&a.tokens, &b.tokens) * 2 >= a.tokens.len();
            i == first
                || fresh(b) && self.reads_with(a, b) && !(self.shares(a) && b.shares() && shared)
        };
        let group = (first..self.reading.len()).filter(with);
        let rows = a.options.prefill_step / a.tokens.len();
        group.take(rows.min(BATCHED_PREFILL_ROWS)).collect()
    }

    /// Whether the prompts of `a` and `b` are read in one batch: of the same length, from
    /// [`BATCHED_PREFILL_MIN`] tokens on, with nothing read yet, on quantized models. Row-exact,
    /// every product there runs tiled with its K partitions chosen per sequence, so each
    /// sequence gets the bits it gets alone (fewer rows run matrix-vector kernels alone;
    /// unquantized products choose their tiles from all rows). CUDA chooses every tile from all
    /// rows, so row-exact prompts run alone there.
    fn reads_with(&self, a: &Request, b: &Request) -> bool {
        let by_rows = nuvec::default_stream().device.backend() == "cuda";
        let how = |r: &Request| (r.tokens.len(), r.options.prefill_step, r.options.kv_quant);
        !(by_rows && (a.options.row_exact || b.options.row_exact))
            && self.model.config.quantization.is_some()
            // Its key index and n-grams are not split by row.
            && self.model.config.qwen4.is_none()
            && a.tokens.len() > BATCHED_PREFILL_MIN
            && how(a) == how(b)
            && a.context.is_empty()
            && b.context.is_empty()
    }

    /// Starts to read the prompts of a [`group`](Self::group) of those reading.
    fn gather(&self, group: &[usize]) -> Result<Together> {
        let (mut context, rows, exact) = self.stacked(group)?;
        let chunk = exactly(exact, || {
            context.begin_rows(self.model, &rows, Hidden::None)
        })?;
        Ok(Together {
            ids: group.iter().map(|&i| self.reading[i].id).collect(),
            exact,
            chunk,
        })
    }

    /// A context for the prompts of a group, those prompts without their last tokens, and
    /// whether they run row-exact: one prompt alone takes the kernels it takes in `generate`.
    fn stacked(&self, group: &[usize]) -> Result<(Context, Vec<&[u32]>, bool)> {
        let requests: Vec<&Request> = group.iter().map(|&i| &self.reading[i]).collect();
        let mut cache = self.model.new_cache();
        for layer in &mut cache {
            let quant = requests[0].options.kv_quant;
            quant.map_or(Ok(()), |quant| layer.quantize_at(quant))?;
        }
        let exact = requests.iter().any(|r| r.options.row_exact);
        let rows = requests
            .iter()
            .map(|r| &r.tokens[..r.tokens.len() - 1])
            .collect();
        Ok((Context::from_cache(cache), rows, exact))
    }

    /// Reads one layer of the prompts being read together. At the end they join the running
    /// ones. If that fails, each is read alone (one bad request fails alone).
    fn read_together(&mut self, mut group: Together) {
        let live = |id: &RequestId| self.reading.iter().any(|r| r.id == *id);
        if !group.ids.iter().any(live) {
            return;
        }
        if group.chunk.left() == 0 {
            let read = group.chunk.finish();
            let caches = read.and_then(|(context, _)| split(context.cache, group.ids.len()));
            self.join(&group.ids, caches);
        } else {
            match exactly(group.exact, || group.chunk.submit(1)) {
                Ok(()) => self.together = Some(group),
                Err(e) => self.join(&group.ids, Err(e)),
            }
        }
    }

    /// Lets the requests `ids` of those reading run, with the caches that hold their prompts, or
    /// marks them to be read alone.
    fn join(&mut self, ids: &[RequestId], caches: Result<Vec<Vec<KvCache>>>) {
        let mut caches = caches.map(Vec::into_iter);
        for &id in ids {
            let cache = caches.as_mut().ok().and_then(Iterator::next);
            let Some(i) = self.reading.iter().position(|r| r.id == id) else {
                continue;
            };
            let Some(cache) = cache else {
                self.reading[i].apart = true;
                continue;
            };
            let mut request = self.reading.remove(i);
            request.context = Context::from_cache(cache);
            let read = &request.tokens[..request.tokens.len() - 1];
            request.context.tokens.extend(read);
            request.context.checkpoint();
            request.begun = true;
            if request.cached.replace(0).is_none() {
                self.stats.prompt_tokens += request.tokens.len();
            }
            let at = self.running.partition_point(|r| r.id < id);
            self.running.insert(at, request);
        }
        #[cfg(test)]
        {
            self.batched += usize::from(caches.is_ok());
        }
    }

    /// Reads every admitted prompt at once: on a pipeline, whose ranks take the same steps.
    fn read_whole(&mut self, events: &mut Vec<Event>) {
        while !self.reading.is_empty() {
            let group = self.group();
            if group.len() > 1 {
                let step = self.reading[group[0]].options.prefill_step;
                let caches = self.stacked(&group).and_then(|(mut context, rows, exact)| {
                    let cache = &mut context.cache;
                    exactly(exact, || prefill_rows(self.model, cache, &rows, step))?;
                    split(context.cache, rows.len())
                });
                let ids: Vec<RequestId> = group.iter().map(|&i| self.reading[i].id).collect();
                self.join(&ids, caches);
                continue;
            }
            let mut request = self.reading.remove(0);
            let rest = &request.tokens[..request.tokens.len() - 1];
            let step = request.options.prefill_step;
            let cache = &mut request.context.cache;
            let quantized = request.options.kv_quant.map_or(Ok(()), |quant| {
                cache.iter_mut().try_for_each(|c| c.quantize_at(quant))
            });
            match quantized.and_then(|()| prefill(self.model, cache, rest, step)) {
                Ok(()) => {
                    request.context.tokens.extend(rest);
                    request.cached.get_or_insert(0);
                    self.running.push(request);
                }
                Err(e) => self.finish(request, FinishReason::Error(e), events),
            }
        }
    }

    /// Makes room for one more position of each running request: preempts the youngest
    /// request until they fit, or finishes one alone and still out of room with
    /// `CacheFull`.
    fn make_room(&mut self, events: &mut Vec<Event>) {
        while !self.make_way(self.used(0)) {
            let youngest = |all: &[Request]| {
                let ids = all.iter().enumerate().map(|(i, r)| (r.id, i));
                ids.max()
            };
            let (read, run) = (youngest(&self.reading), youngest(&self.running));
            let mut last = match (read, run) {
                (Some((_, i)), None) => self.reading.remove(i),
                (Some((a, i)), Some((b, _))) if a > b => self.reading.remove(i),
                (_, Some((_, i))) => self.running.remove(i),
                (None, None) => return,
            };
            if self.reading.is_empty() && self.running.is_empty() {
                // Alone and still out of room: it can never go on.
                self.finish(last, FinishReason::CacheFull, events);
                return;
            }
            last.chunk = None;
            last.context = Context::new(self.model);
            (last.saved, last.held, last.begun) = (0, 0, false);
            self.stats.preemptions += 1;
            self.waiting.push_front(last);
        }
    }

    /// One step: finishes cancelled requests, admits what fits, submits the next decoding step
    /// and reads the tokens of the one before (see the module documentation), then reads
    /// prompts for about as long. Returns the tokens produced and the requests finished, in
    /// order.
    pub fn step(&mut self) -> Vec<Event> {
        let mut events = Vec::new();
        self.finish_cancelled(&mut events);
        // Steps whose requests have all finished: only their work is left.
        let (live, done): (Vec<InFlight>, Vec<InFlight>) = std::mem::take(&mut self.in_flight)
            .into_iter()
            .partition(|f| f.rows.iter().any(|&id| self.index(id).is_some()));
        self.in_flight = live.into();
        done.iter().for_each(InFlight::wait);
        let staged = self.model.stage().is_some();
        if self.in_flight.is_empty() || !staged {
            self.admit(&mut events);
        }
        if self.running.is_empty() || staged && self.in_flight.is_empty() {
            self.read_prompts(&mut events);
        }
        if self.in_flight.is_empty() {
            self.make_room(&mut events);
        }
        exactly(self.row_exact(), || self.decode(&mut events));
        if !staged && !self.reading.is_empty() && !self.running.is_empty() {
            self.read_prompts(&mut events);
        }
        events
    }

    /// Whether steps run row-exact: a request that has not finished asks for it
    /// ([`GenerateOptions::row_exact`]).
    fn row_exact(&self) -> bool {
        let mut requests = self
            .waiting
            .iter()
            .chain(&self.reading)
            .chain(&self.running);
        requests.any(|r| r.options.row_exact)
    }

    /// Submits the step after the one in flight (both, if there is none) and reads that one.
    fn decode(&mut self, events: &mut Vec<Event>) {
        if self.in_flight.is_empty() {
            if self.running.is_empty() {
                return;
            }
            // One micro-batch per pipeline stage (one batch otherwise), by request, each
            // submitted before any is read, so every stage runs a different one.
            let ids: Vec<RequestId> = self.running.iter().map(|r| r.id).collect();
            let parts = self.depth().min(ids.len());
            for part in 0..parts {
                let (from, to) = (ids.len() * part / parts, ids.len() * (part + 1) / parts);
                if let Some(f) = self.submit_rows(&ids[from..to], events) {
                    self.in_flight.push_back(f);
                }
            }
        }
        let Some(flight) = self.in_flight.pop_front() else {
            return;
        };
        if flight.ahead.is_some() || self.running.iter().any(|r| r.options.constrained()) {
            self.decode_constrained(flight, events);
        } else {
            let mut failed = Vec::new();
            let next = self.look_ahead(&flight, &mut failed);
            let fed = next.as_ref().map(|n| n.rows.clone()).unwrap_or_default();
            if self.read(&flight, &fed, failed, events) {
                self.in_flight.extend(next);
            } else if let Some(next) = next {
                next.wait();
            }
        }
        self.steps += 1;
        if self.steps.is_multiple_of(512) {
            crate::generate::release_cache();
        }
    }

    /// [`decode`](Self::decode) where a request has a constraint: the forward pass after
    /// `flight` runs while its tokens decide what may be sampled from it.
    fn decode_constrained(&mut self, mut flight: InFlight, events: &mut Vec<Event>) {
        let ahead = flight.ahead.take().or_else(|| self.forward_ahead(&flight));
        let (ids, logits) = ahead.unzip();
        let ids = ids.unwrap_or_default();
        let read = self.read(&flight, &ids, Vec::new(), events);
        let Some(logits) = logits else { return };
        let (live, masks) = self.masks(&ids, events);
        if !read || live.is_empty() {
            let _ = eval(std::slice::from_ref(&logits));
            return;
        }
        let logits = match live.len() == ids.len() {
            true => logits,
            false => {
                let of = |id| ids.iter().position(|i| i == id).expect("a row") as i32;
                let rows: Vec<i32> = live.iter().map(of).collect();
                ops::take(&logits, &Array::from(rows), 0)
            }
        };
        let rows: Vec<usize> = live.iter().filter_map(|&id| self.index(id)).collect();
        let sampled = self.sample(&rows, &logits, &masks, &flight.tokens, false);
        let submitted = sampled.and_then(|tokens| {
            async_eval(std::slice::from_ref(&tokens))?;
            Ok(tokens)
        });
        match submitted {
            Ok(tokens) => {
                let mut next = InFlight::new(live, tokens);
                next.ahead = self.forward_ahead(&next);
                self.in_flight.push_back(next);
            }
            Err(e) => {
                for id in live {
                    self.finish_running(id, FinishReason::Error(e.clone()), events);
                }
            }
        }
    }

    /// Submits the forward pass over the tokens of `flight` for its requests that go on past
    /// it, if there can be one: those, and their logits `[rows, vocab]`.
    fn forward_ahead(&mut self, flight: &InFlight) -> Option<(Vec<RequestId>, Array)> {
        let (rows, tokens) = self.going_on(flight)?;
        let logits = match self.forward(&rows, &tokens) {
            Ok(logits) => logits,
            // The next step runs without lookahead and isolates the failure.
            Err(_) => return None,
        };
        let caches = rows.iter().flat_map(|&i| &self.running[i].context.cache);
        let state = caches.flat_map(KvCache::state);
        let all: Vec<Array> = std::iter::once(logits.clone()).chain(state).collect();
        // An error shows when the logits are sampled.
        let _ = async_eval(&all);
        let ids = rows.iter().map(|&i| self.running[i].id).collect();
        Some((ids, logits))
    }

    /// What each of `ids` that still runs may sample. One whose constraint cannot go on
    /// finishes with an error.
    #[allow(clippy::type_complexity)]
    fn masks(
        &mut self,
        ids: &[RequestId],
        events: &mut Vec<Event>,
    ) -> (Vec<RequestId>, Vec<Option<Vec<bool>>>) {
        let vocab = self.model.config.vocab_size;
        let (mut live, mut masks) = (Vec::new(), Vec::new());
        for &id in ids {
            let Some(i) = self.index(id) else { continue };
            match self.running[i].allowed(vocab) {
                Ok(mask) => {
                    live.push(id);
                    masks.push(mask);
                }
                Err(e) => self.finish_running(id, FinishReason::Error(e), events),
            }
        }
        (live, masks)
    }

    /// The steps kept in flight: one per stage on a pipeline stage (or as set), else one.
    fn depth(&self) -> usize {
        match self.model.stage() {
            Some(s) => self
                .options
                .micro_batches
                .unwrap_or(s.group().size())
                .max(1),
            None => 1,
        }
    }

    /// Submits a step for running requests `ids`, fed with their last tokens; when the
    /// batched forward pass fails, each request is run alone and those failing alone
    /// finish with an error.
    fn submit_rows(&mut self, ids: &[RequestId], events: &mut Vec<Event>) -> Option<InFlight> {
        let (ids, masks) = self.masks(ids, events);
        let rows: Vec<usize> = ids.iter().filter_map(|&id| self.index(id)).collect();
        if rows.is_empty() {
            return None;
        }
        let fed = |b: &Self, rows: &[usize]| -> Vec<u32> {
            let last = |&i: &usize| *b.running[i].tokens.last().expect("never empty");
            rows.iter().map(last).collect()
        };
        let mut finished: Vec<(RequestId, Error)> = Vec::new();
        let mut parts: Vec<InFlight> = Vec::new();
        let tokens = fed(self, &rows);
        match self.launch(&rows, &Array::from(tokens), &masks, false) {
            Ok(f) => parts.push(f),
            Err(Failed::Sample(e)) => {
                finished.extend(rows.iter().map(|&i| (self.running[i].id, e.clone())));
            }
            Err(Failed::Forward(_)) => {
                for (&i, mask) in rows.iter().zip(&masks) {
                    let tokens = fed(self, &[i]);
                    let mask = std::slice::from_ref(mask);
                    match self.launch(&[i], &Array::from(tokens), mask, false) {
                        Ok(f) => parts.push(f),
                        Err(Failed::Forward(e) | Failed::Sample(e)) => {
                            finished.push((self.running[i].id, e));
                        }
                    }
                }
            }
        }
        for (id, e) in finished {
            self.finish_running(id, FinishReason::Error(e), events);
        }
        if parts.len() <= 1 {
            return parts.pop();
        }
        let tokens: Vec<Array> = parts.iter().map(|f| f.tokens.clone()).collect();
        Some(InFlight::new(
            parts.into_iter().flat_map(|f| f.rows).collect(),
            ops::concatenate(&tokens, 0),
        ))
    }

    /// The requests of `flight` that go on past it, by row, and their tokens in it. `None` if
    /// there are none, a request has joined that is in no step yet, one could be admitted on a
    /// pipeline, or memory runs out: then the next step runs without lookahead.
    fn going_on(&mut self, flight: &InFlight) -> Option<(Vec<usize>, Array)> {
        let staged = self.model.stage().is_some();
        let steps = || self.in_flight.iter().chain([flight]);
        let stepping = |r: &Request| steps().any(|f| f.rows.contains(&r.id));
        if staged && self.admissible() || !self.running.iter().all(stepping) {
            return None;
        }
        if !self.make_way(self.used(1)) {
            return None;
        }
        let mut positions = Vec::new();
        let mut rows = Vec::new();
        for (j, &id) in flight.rows.iter().enumerate() {
            if let Some(i) = self.index(id) {
                let r = &self.running[i];
                if r.produced + 1 < r.options.max_tokens {
                    positions.push(j as i32);
                    rows.push(i);
                }
            }
        }
        if rows.is_empty() {
            return None;
        }
        let tokens = if rows.len() == flight.rows.len() {
            flight.tokens.clone()
        } else {
            ops::take(&flight.tokens, &Array::from(positions), 0)
        };
        Some((rows, tokens))
    }

    /// Submits the step after `flight` for its requests that [go on](Self::going_on), fed with
    /// its tokens. Requests whose step cannot be sampled go to `failed`.
    fn look_ahead(
        &mut self,
        flight: &InFlight,
        failed: &mut Vec<(RequestId, Error)>,
    ) -> Option<InFlight> {
        let (rows, tokens) = self.going_on(flight)?;
        match self.launch(&rows, &tokens, &[], true) {
            Ok(next) => Some(next),
            // The next step runs without lookahead and isolates the failure.
            Err(Failed::Forward(_)) => None,
            Err(Failed::Sample(e)) => {
                failed.extend(rows.iter().map(|&i| (self.running[i].id, e.clone())));
                None
            }
        }
    }

    /// Reads the tokens of `flight` (one host read), emits them and finishes the requests
    /// that are done (and those in `failed`). The contexts of `fed` have read them already.
    /// Whether there were tokens: without, the requests have finished.
    fn read(
        &mut self,
        flight: &InFlight,
        fed: &[RequestId],
        failed: Vec<(RequestId, Error)>,
        events: &mut Vec<Event>,
    ) -> bool {
        let tokens = match flight.tokens.to_vec::<u32>() {
            Ok(tokens) => tokens,
            Err(e) => {
                // No token came out: these requests cannot go on (the step after them
                // depends on this one and is dropped).
                for &id in &flight.rows {
                    self.finish_running(id, FinishReason::Error(e.clone()), events);
                }
                return false;
            }
        };
        let eos = &self.model.config.eos_token_ids;
        let mut finished: Vec<(RequestId, FinishReason)> = Vec::new();
        for (&id, &token) in flight.rows.iter().zip(&tokens) {
            let Some(r) = self.running.iter_mut().find(|r| r.id == id) else {
                continue;
            };
            if fed.contains(&id) {
                r.context.tokens.push(token);
            }
            r.produced += 1;
            self.stats.generated_tokens += 1;
            let (emit, mut reason) = judge(&r.options, eos, &mut r.stops, token, r.produced);
            if emit {
                r.tokens.push(token);
                events.push(Event::Token { id, token });
            }
            if reason.is_none() {
                reason = match r.accept(token) {
                    Ok(done) => done.then_some(FinishReason::EndOfSequence),
                    Err(e) => Some(FinishReason::Error(e)),
                };
            }
            finished.extend(reason.map(|reason| (id, reason)));
        }
        for (id, e) in failed {
            // It has read a token that nobody knows.
            if let Some(i) = self.index(id) {
                self.running[i].context.clear();
            }
            if !finished.iter().any(|&(f, _)| f == id) {
                finished.push((id, FinishReason::Error(e)));
            }
        }
        for (id, reason) in finished {
            self.finish_running(id, reason, events);
        }
        true
    }

    /// Finishes running request `id`, if it still runs.
    fn finish_running(&mut self, id: RequestId, reason: FinishReason, events: &mut Vec<Event>) {
        if let Some(i) = self.index(id) {
            let request = self.running.remove(i);
            self.finish(request, reason, events);
        }
    }

    /// Reports `request` as finished. What it has read goes to its session, or is kept for
    /// others.
    fn finish(&mut self, request: Request, reason: FinishReason, events: &mut Vec<Event>) {
        let shares = self.shares(&request) && self.model.stage().is_none();
        let mut context = match request.chunk {
            Some(chunk) => chunk.cancel(),
            None => request.context,
        };
        if matches!(reason, FinishReason::Error(_)) {
            context.clear();
        }
        if let Some(session) = request.session {
            session.put(context);
        } else if shares && context.len() >= SHARED_MIN {
            // One that this goes on from has nothing more to give.
            let whole = |k: &Kept| {
                let shared = common(k.context.tokens(), context.tokens());
                shared == k.context.len() && context.reach(shared) == shared
            };
            self.kept.retain(|k| !whole(k));
            self.kept.push(Kept {
                nbytes: context.nbytes(),
                context,
                quant: request.options.kv_quant,
            });
            let over = self.kept.len().saturating_sub(self.options.shared_prefixes);
            self.kept.drain(..over);
        }
        events.push(Event::Finished {
            id: request.id,
            reason,
            cached_tokens: request.cached.unwrap_or(0),
        });
    }

    /// Submits a step for running requests `rows` fed with `tokens` (`[rows]`): runs the
    /// forward pass and samples on the GPU, what `masks` allow ([`Self::masks`]; empty: all).
    /// `fresh`: `tokens` were sampled by a step not read
    /// yet (lookahead), so the requests lack them.
    fn launch(
        &mut self,
        rows: &[usize],
        tokens: &Array,
        masks: &[Option<Vec<bool>>],
        fresh: bool,
    ) -> std::result::Result<InFlight, Failed> {
        let logits = self.forward(rows, tokens).map_err(Failed::Forward)?;
        let sampled = self.sample(rows, &logits, masks, tokens, fresh);
        let next = sampled.map_err(Failed::Sample)?;
        // The caches too, so that none keeps the step (and with it every other cache) alive.
        let caches = rows.iter().flat_map(|&i| &self.running[i].context.cache);
        let state = caches.flat_map(KvCache::state);
        let all: Vec<Array> = std::iter::once(next.clone()).chain(state).collect();
        async_eval(&all).map_err(Failed::Sample)?;
        if !fresh {
            for &i in rows {
                let r = &mut self.running[i];
                r.context.tokens.extend(r.tokens.last());
            }
        }
        let ids = rows.iter().map(|&i| self.running[i].id).collect();
        Ok(InFlight::new(ids, next))
    }

    /// The logits `[rows, vocab]` of a step of `rows` (indices of running requests) fed with
    /// `tokens`, not evaluated. When it fails, the caches are as they were.
    fn forward(&mut self, rows: &[usize], tokens: &Array) -> Result<Array> {
        // Handles, not copies: dropped before anything is evaluated, so that the step still
        // writes in place.
        let before: Vec<Vec<KvCache>> = rows
            .iter()
            .map(|&i| self.running[i].context.cache.clone())
            .collect();
        debug_assert!(rows.is_sorted(), "caches are in the order of the requests");
        let mut caches: Vec<&mut [KvCache]> = Vec::with_capacity(rows.len());
        for (i, r) in self.running.iter_mut().enumerate() {
            if rows.contains(&i) {
                caches.push(&mut r.context.cache);
            }
        }
        let n = rows.len() as i32;
        let step = Step::together(
            self.model,
            &tokens.reshape([n, 1]),
            &mut caches,
            Hidden::None,
        );
        let written = caches
            .iter()
            .flat_map(|c| c.iter())
            .flat_map(KvCache::state);
        let error = written.into_iter().find_map(|a| a.error().cloned());
        let logits = match error {
            Some(e) => Err(e),
            None => step.logits.reshape([n, -1]).check(),
        };
        #[cfg(test)]
        let logits = match rows.iter().any(|&i| Some(self.running[i].id) == self.fault) {
            true => Err(Error::InvalidArgument("injected failure".into())),
            false => logits,
        };
        if logits.is_err() {
            for (&i, cache) in rows.iter().zip(before) {
                self.running[i].context.cache = cache;
            }
        }
        logits
    }

    /// The next token of each of `rows` (running requests) from its row of `logits`
    /// (`[rows, vocab]`), as one array `[rows]`, not evaluated: one argmax for greedy rows,
    /// each other row's sampler with its own keys (as `generate` samples alone, so a seeded
    /// request gets the same tokens).
    fn sample(
        &mut self,
        rows: &[usize],
        logits: &Array,
        masks: &[Option<Vec<bool>>],
        input: &Array,
        fresh: bool,
    ) -> Result<Array> {
        let logits = &constrained(logits, masks);
        let logits = &self.masked(rows, &self.penalized(rows, logits, input, fresh)?, fresh);
        let greedy = logits.argmax(-1);
        let sampled = |i: usize| self.running[i].options.sampler.temperature != 0.0;
        if !rows.iter().any(|&i| sampled(i)) {
            // A pipeline stage yields rank 0's tokens (the only rank that runs the head).
            return self.model.share_sampled(&greedy, true).check();
        }
        let mut parts = Vec::with_capacity(rows.len());
        for (j, &i) in rows.iter().enumerate() {
            let j = j as i32;
            let r = &mut self.running[i];
            if r.options.sampler.temperature == 0.0 {
                parts.push(greedy.i(j..j + 1));
                continue;
            }
            let key = r.keys.next()?;
            let row = logits.i(j..j + 1);
            // Log-probabilities, as mlx-lm samples from.
            let logprobs = row.subtract(row.logsumexp_keepdims(-1));
            parts.push(
                r.options
                    .sampler
                    .sample_with(&logprobs, key.as_ref())?
                    .reshape([1])
                    .astype(greedy.dtype()),
            );
        }
        let seeded = rows.iter().all(|&i| {
            let o = &self.running[i].options;
            o.sampler.temperature == 0.0 || o.seed.is_some()
        });
        self.model
            .share_sampled(&ops::concatenate(&parts, 0), seeded)
            .check()
    }

    /// `logits` (`[rows, vocab]`) after each row's penalties and logit bias
    /// ([`GenerateOptions::penalties`]), given its tokens and, when `fresh`, its token in
    /// `input`.
    fn penalized(
        &self,
        rows: &[usize],
        logits: &Array,
        input: &Array,
        fresh: bool,
    ) -> Result<Array> {
        let penalties = |i: usize| &self.running[i].options.penalties;
        if rows.iter().all(|&i| penalties(i).is_empty()) {
            return Ok(logits.clone());
        }
        let parts = rows
            .iter()
            .enumerate()
            .map(|(j, &i)| {
                let j = j as i32;
                let row = logits.i(j..j + 1);
                let p = penalties(i);
                if p.is_empty() {
                    return Ok(row);
                }
                let tokens = &self.running[i].tokens;
                let tail = &tokens[tokens.len().saturating_sub(p.window())..];
                let mut history = Array::from_slice(tail, [tail.len() as i32]);
                if fresh {
                    let fed = input.i(j..j + 1).astype(nuvec::DType::U32);
                    history = ops::concatenate(&[history, fed], 0);
                }
                p.apply(&history, &row)
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(ops::concatenate(&parts, 0))
    }

    /// `logits` with each row's end tokens masked while the token it samples is within
    /// the request's `min_tokens` ([`GenerateOptions::min_tokens`]).
    fn masked(&self, rows: &[usize], logits: &Array, fresh: bool) -> Array {
        let eos = &self.model.config.eos_token_ids;
        // The token a row samples now: those read, those in flight (the one fed in when
        // `fresh`), then this one.
        let n = |i: usize| {
            let r = &self.running[i];
            let pending = self.in_flight.iter().filter(|f| f.rows.contains(&r.id));
            r.produced + pending.count() + usize::from(fresh) + 1
        };
        if !rows
            .iter()
            .any(|&i| n(i) <= self.running[i].options.min_tokens)
        {
            return logits.clone();
        }
        let parts: Vec<Array> = rows
            .iter()
            .enumerate()
            .map(|(j, &i)| {
                let j = j as i32;
                self.running[i].options.mask(logits.i(j..j + 1), eos, n(i))
            })
            .collect();
        ops::concatenate(&parts, 0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::generate;
    use crate::model::tests::fixture_model;

    /// The weights stay resident between requests, as in a generation.
    #[test]
    fn a_batcher_wires_memory_while_it_lives() {
        let Some(model) = fixture_model("qwen3_f32") else {
            return;
        };
        let batcher = Batcher::new(&model, BatcherOptions::default()).unwrap();
        assert_eq!(batcher._wired.active, crate::WiredLimit::new().active);
    }

    /// Each invalid field is named; by default the state gets a share of the free memory.
    #[test]
    fn options_are_checked_and_the_default_limit_fits_memory() {
        let Some(model) = fixture_model("qwen3_f32") else {
            return;
        };
        let d = BatcherOptions::default;
        for (options, field) in [
            (
                BatcherOptions {
                    max_batch: 0,
                    ..d()
                },
                "max_batch",
            ),
            (
                BatcherOptions {
                    memory: Some(0),
                    ..d()
                },
                "memory must",
            ),
            (
                BatcherOptions {
                    micro_batches: Some(0),
                    ..d()
                },
                "micro_batches",
            ),
            (
                BatcherOptions {
                    memory_fraction: 0.0,
                    ..d()
                },
                "memory_fraction",
            ),
            (
                BatcherOptions {
                    memory_fraction: 1.5,
                    ..d()
                },
                "memory_fraction",
            ),
        ] {
            let e = Batcher::new(&model, options).unwrap_err().to_string();
            assert!(e.contains(field), "{field}: {e}");
        }
        let free = nuvec::memory::available_memory().unwrap_or(usize::MAX);
        let mut b = Batcher::new(&model, d()).unwrap();
        let limit = b.stats().memory_limit;
        assert!(limit > 0 && limit <= free);
        let id = b.submit(vec![1, 2, 3], greedy(4)).unwrap();
        let mut done = None;
        while b.is_busy() {
            for e in b.step() {
                if let Event::Finished { id: f, reason, .. } = e {
                    assert_eq!(f, id);
                    done = Some(reason);
                }
            }
        }
        assert!(done.is_some());
    }

    fn greedy(max_tokens: usize) -> GenerateOptions {
        GenerateOptions {
            max_tokens,
            row_exact: true,
            ..Default::default()
        }
    }

    fn solo(model: &Model, prompt: &[u32], max_tokens: usize) -> Vec<u32> {
        generate(model, prompt, greedy(max_tokens))
            .unwrap()
            .collect::<Result<_>>()
            .unwrap()
    }

    /// Steps until idle (a watchdog of `limit` steps), collecting each request's tokens
    /// and finish reason; `before(step, batcher)` runs before each step.
    fn run(
        batcher: &mut Batcher<'_>,
        requests: usize,
        limit: usize,
        mut before: impl FnMut(usize, &mut Batcher<'_>),
    ) -> (Vec<Vec<u32>>, Vec<Option<FinishReason>>) {
        let mut tokens = vec![Vec::new(); requests];
        let mut finished = vec![None; requests];
        for step in 0..limit {
            if !batcher.is_busy() {
                return (tokens, finished);
            }
            before(step, batcher);
            for event in batcher.step() {
                match event {
                    Event::Token { id, token } => tokens[id].push(token),
                    Event::Finished { id, reason, .. } => {
                        assert!(finished[id].is_none(), "request {id} finished twice");
                        finished[id] = Some(reason);
                    }
                }
            }
        }
        panic!("still busy after {limit} steps");
    }

    /// A forward pass that fails for one request finishes that request with an error (after
    /// the token in flight); the others go on with the tokens of a run without the fault, and
    /// later requests are served.
    #[test]
    fn a_failing_request_does_not_poison_the_batch() {
        for name in ["qwen3_f32", "qwen3_5_f32", "lfm2_f32"] {
            let Some(model) = fixture_model(name) else {
                return;
            };
            let prompt = [3u32, 17, 92, 5, 64, 33, 101, 8, 77];
            let prompts = [&prompt[..5], &prompt[2..9], &prompt[1..4]];
            let mut batcher = Batcher::new(
                &model,
                BatcherOptions {
                    max_batch: 3,
                    ..Default::default()
                },
            )
            .unwrap();
            for p in prompts {
                batcher.submit(p.to_vec(), greedy(8)).unwrap();
            }
            // The second request fails from its fourth token on.
            let (tokens, finished) = run(&mut batcher, 3, 50, |_, b| {
                if b.running.iter().any(|r| r.id == 1 && r.produced == 3) {
                    b.fault = Some(1);
                }
            });
            assert!(
                matches!(&finished[1], Some(FinishReason::Error(m)) if m.to_string().contains("injected")),
                "{name}: {:?}",
                finished[1]
            );
            // Its tokens up to the fault, and the one in flight when it was set.
            assert_eq!(tokens[1].len(), 4, "{name}");
            assert_eq!(
                tokens[1],
                solo(&model, prompts[1], 4),
                "{name}: before the fault"
            );
            // The one-row step after the fault can differ from the batched row in its
            // low bits, so the greedy tokens are compared.
            for i in [0, 2] {
                assert_eq!(
                    tokens[i],
                    solo(&model, prompts[i], 8),
                    "{name}: request {i}"
                );
                assert_eq!(finished[i], Some(FinishReason::Length));
            }
            assert_eq!(batcher.stats().nbytes, 0, "{name}");
            batcher.fault = None;
            batcher.submit(prompts[1].to_vec(), greedy(8)).unwrap();
            let (tokens, _) = run(&mut batcher, 4, 50, |_, _| {});
            assert_eq!(tokens[3], solo(&model, prompts[1], 8), "{name}: after");
        }
    }

    /// A mixed workload (a one-token prompt, a prompt that never fits, requests cancelled
    /// waiting and running, one outgrowing the memory, one failing) runs to completion;
    /// every request that does not fail gets `generate`'s tokens.
    #[test]
    fn a_mixed_workload_runs_to_completion() {
        for name in ["qwen3_f32", "qwen3_5_f32", "lfm2_f32"] {
            let Some(model) = fixture_model(name) else {
                return;
            };
            let base = [3u32, 17, 92, 5, 64, 33, 101, 8, 77, 2, 45, 120, 9, 56];
            let prompt = |n: usize| base.iter().cycle().take(n).copied().collect::<Vec<_>>();
            // Room for two or three new requests.
            let size = StateSize::of(&model);
            let bytes = |n: usize| size.bytes(n, &greedy(1));
            let memory = 2 * bytes(512);
            let full = (1..).map(|i| 256 * i).take_while(|&n| bytes(n) <= memory);
            let full = full.last().unwrap();
            let options = BatcherOptions {
                memory: Some(memory),
                max_batch: 3,
                ..Default::default()
            };
            let mut batcher = Batcher::new(&model, options).unwrap();
            assert!(
                batcher.submit(prompt(full), greedy(1)).is_err(),
                "never fits"
            );
            let requests = [
                (prompt(1), 6),         // 0: one token
                (prompt(4), 6),         // 1: cancelled waiting
                (prompt(6), 12),        // 2: cancelled running
                (prompt(full - 9), 60), // 3: outgrows the memory
                (prompt(3), 6),         // 4: fails
                (prompt(7), 8),         // 5: plain
            ];
            for (p, max) in &requests {
                batcher.submit(p.clone(), greedy(*max)).unwrap();
            }
            batcher.fault = Some(4);
            assert!(batcher.cancel(1));
            let (tokens, finished) = run(&mut batcher, requests.len(), 500, |step, b| {
                if step == 2 {
                    assert!(b.cancel(2));
                }
            });
            assert!(!batcher.is_busy(), "{name}");
            assert_eq!(finished[1], Some(FinishReason::Cancelled), "{name}");
            assert!(tokens[1].is_empty());
            assert_eq!(finished[2], Some(FinishReason::Cancelled), "{name}");
            assert_eq!(finished[3], Some(FinishReason::CacheFull), "{name}");
            assert!(
                matches!(finished[4], Some(FinishReason::Error(_))),
                "{name}: {:?}",
                finished[4]
            );
            for i in [0, 5] {
                let (p, max) = &requests[i];
                assert_eq!(tokens[i], solo(&model, p, *max), "{name}: request {i}");
                assert_eq!(
                    finished[i],
                    Some(FinishReason::Length),
                    "{name}: request {i}"
                );
            }
            for i in [2, 3] {
                let (p, max) = &requests[i];
                let want = solo(&model, p, *max);
                assert!(
                    want.starts_with(&tokens[i]),
                    "{name}: request {i}: {:?} not a prefix of {want:?}",
                    tokens[i]
                );
            }
            assert_eq!(batcher.stats().nbytes, 0);
        }
    }

    /// Requests admitted together with prompts of the same length are prefilled in one
    /// batch on quantized models (long enough prompts) and still get `generate`'s tokens:
    /// greedy, seeded sampled, and next to a prompt of another length. Other models and
    /// short prompts are prefilled alone.
    #[test]
    fn equal_length_prompts_prefilled_together_get_their_solo_tokens() {
        use crate::Sampler;
        for (name, n, batched) in [
            ("qwen3_5_q4", 70, true),
            ("qwen3_moe_q4", 70, true),
            ("lfm2_q4", 70, true),
            ("granite4_moe_q4", 70, true),
            ("qwen4_moe_q4", 70, false),
            ("qwen3_5_q4", 12, false),
            ("qwen3_f32", 70, false),
        ] {
            let Some(model) = fixture_model(name) else {
                return;
            };
            let base = [3u32, 17, 92, 5, 64, 33, 101, 8, 77, 2, 45, 120, 9, 56];
            let cycled = |skip: usize, n: usize| -> Vec<u32> {
                base.iter().cycle().skip(skip).take(n).copied().collect()
            };
            let sampled = GenerateOptions {
                max_tokens: 8,
                sampler: Sampler {
                    temperature: 0.8,
                    top_p: 0.9,
                    ..Default::default()
                },
                seed: Some(11),
                ..Default::default()
            };
            let requests = [
                (cycled(0, n), greedy(8)),
                (cycled(1, n), greedy(8)),
                (cycled(2, n), sampled),
                (cycled(3, n - 3), greedy(8)),
                (cycled(4, n), greedy(8)),
            ];
            let mut batcher = Batcher::new(
                &model,
                BatcherOptions {
                    max_batch: requests.len(),
                    ..Default::default()
                },
            )
            .unwrap();
            let requests = requests.map(|(p, o)| {
                let row_exact = true;
                (p, GenerateOptions { row_exact, ..o })
            });
            for (p, o) in &requests {
                batcher.submit(p.clone(), o.clone()).unwrap();
            }
            let (tokens, _) = run(&mut batcher, requests.len(), 100, |_, _| {});
            assert_eq!(batcher.batched > 0, batched, "{name} ({n} tokens)");
            for (i, (p, o)) in requests.iter().enumerate() {
                let want: Vec<u32> = generate(&model, p, o.clone())
                    .unwrap()
                    .collect::<Result<_>>()
                    .unwrap();
                assert_eq!(tokens[i], want, "{name} ({n} tokens): request {i}");
            }
        }
    }
}
