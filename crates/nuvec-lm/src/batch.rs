//! Serving many requests at once: a [`Batcher`] admits requests while there is room, reads
//! their prompts, and decodes every running request in one forward pass per step, finishing
//! each at an end-of-sequence token (not emitted) or its token budget.
//!
//! Every request has a [`Context`] of its own. One that has finished gives it back
//! ([`Batcher::take`]), and a request that begins with the same tokens can go on from it
//! ([`Batcher::submit_from`]), so nothing is read twice.
//!
//! Requests admitted at the same step whose prompts have the same length (more than 64
//! tokens) are read together on quantized models, one batched forward pass per chunk (as
//! mlx-lm's `BatchGenerator`).
//!
//! Products route as MLX routes them, so a request's tokens can depend in their low bits
//! on the requests batched with it, as in mlx-lm. A request with
//! [`row_exact`](GenerateOptions::row_exact) gets the tokens it gets alone: while it is
//! queued or running, every decoding step runs row-exact ([`nuvec::with_row_exact`]), at some cost
//! in throughput.
//!
//! Decoding is pipelined as [`generate`](crate::generate()): a step submits the next
//! decoding step, fed with the tokens of the step before, then reads those tokens (one
//! host read per step, every row sampled on the GPU), so the GPU never waits for the host.
//! At most one step is in flight (on a pipeline stage, one micro-batch of the running
//! requests per stage, so every stage works on a different one). A request that ends while
//! its next step is in flight emits nothing from it. Admitting requests, preemption and
//! cancellation wait for the step in flight (the following step runs without lookahead).
//!
//! When the running requests reach the memory limit, the most recently admitted one is
//! preempted: its state is freed and it waits again with its prompt and the tokens it has
//! produced, to be read anew. Reading them instead of decoding them can change the low bits
//! of what follows. A request that no longer fits even alone finishes with
//! [`FinishReason::CacheFull`].
//!
//! When a batched forward pass fails, each request is run alone; the requests that fail
//! alone finish with [`FinishReason::Error`] and the others go on (a request may still emit
//! the token that was in flight before the failing step). A request whose prompt cannot be
//! read finishes the same way.

use std::collections::VecDeque;

use nuvec::{Array, Error, Result, async_eval, distributed, eval, ops};

use crate::context::{Context, Hidden, Step};
use crate::footprint::StateSize;
pub use crate::generate::FinishReason;
use crate::generate::{GenerateOptions, Keys, judge, open, prefill, prefill_rows};
use crate::model::{KvCache, Model};
use crate::stop::StopState;

/// Tokens to read from which prompts of the same length admitted together are read in one
/// batch (more than every quantized product's matrix-vector limit, 33 rows).
const BATCHED_PREFILL_MIN: usize = 64;

/// The positions a request has room for when it is admitted, so that a full batcher does not
/// admit a request only to preempt it.
const HEADROOM: usize = 256;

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
    },
}

/// A request, waiting or running.
#[derive(Debug)]
struct Request {
    id: RequestId,
    /// The prompt, followed by the tokens produced so far.
    tokens: Vec<u32>,
    options: GenerateOptions,
    produced: usize,
    /// Its sampling keys (from its seed), continued across preemptions.
    keys: Keys,
    /// Its progress through its stop strings, continued across preemptions.
    stops: StopState,
    /// What it has read: while waiting, what it goes on from; while running, all but its last
    /// token (that too once the next step is in flight).
    context: Context,
    /// The bytes of the checkpoints its context came with, and of all it came with.
    saved: usize,
    held: usize,
}

/// A submitted step whose tokens have not been read.
#[derive(Debug)]
struct InFlight {
    /// Its requests, in row order (one finished since is skipped).
    rows: Vec<RequestId>,
    /// Their tokens, `[rows]`, submitted.
    tokens: Array,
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
    /// The bytes that the state of all running requests may take: keys, values and recurrent
    /// states, with the room caches grow by. `None` (the default): `memory_fraction` of the
    /// memory left once the model is loaded. A cache that grows is there twice until its copy
    /// is done.
    ///
    /// On a pipeline it counts all stages' state, and every rank needs the same.
    pub memory: Option<usize>,
    /// The share of the free memory that the default limit takes (0.9).
    pub memory_fraction: f64,
    /// Requests decoded together at most (32, as mlx-lm's `BatchGenerator`).
    pub max_batch: usize,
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
            micro_batches: None,
        }
    }
}

impl BatcherOptions {
    /// Checks every field, naming the one that is invalid.
    pub fn validate(&self) -> Result<()> {
        let invalid = |msg: &str| Err(Error::InvalidArgument(format!("batcher: {msg}")));
        if self.max_batch == 0 {
            return invalid("max_batch must be at least 1");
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
    max_batch: usize,
    /// The most bytes the running requests' state may take, and what a state takes.
    memory: usize,
    size: StateSize,
    waiting: VecDeque<Request>,
    running: Vec<Request>,
    /// What the requests finished in the last step have read.
    finished: Vec<(RequestId, Context)>,
    next_id: RequestId,
    preemptions: usize,
    /// Requests to finish as cancelled at the next step.
    cancelled: Vec<RequestId>,
    /// The steps submitted and not read yet, oldest first: one, or on a pipeline stage one
    /// micro-batch per stage.
    in_flight: VecDeque<InFlight>,
    /// A fault hook: the forward pass fails whenever it includes this request.
    #[cfg(test)]
    fault: Option<RequestId>,
    /// Batched prefills so far.
    #[cfg(test)]
    batched: usize,
    /// Micro-batches kept in flight ([`BatcherOptions::micro_batches`]); `None`: one per
    /// stage.
    micro: Option<usize>,
    /// Steps read so far (the allocator's cache is emptied every 512, as mlx-lm's).
    steps: usize,
    /// Keeps the weights resident between requests, as mlx-lm's `BatchGenerator`.
    _wired: crate::WiredLimit,
}

impl Drop for Batcher<'_> {
    /// Waits for the step in flight (its errors are moot).
    fn drop(&mut self) {
        for f in std::mem::take(&mut self.in_flight) {
            let _ = eval(std::slice::from_ref(&f.tokens));
        }
    }
}

impl<'a> Batcher<'a> {
    /// A batcher for `model` as `options` say ([`BatcherOptions`]); the options are
    /// checked first.
    pub fn new(model: &'a Model, options: BatcherOptions) -> Result<Self> {
        options.validate()?;
        Ok(Self {
            model,
            max_batch: options.max_batch,
            memory: options.limit(model)?,
            size: StateSize::of(model),
            waiting: VecDeque::new(),
            running: Vec::new(),
            finished: Vec::new(),
            next_id: 0,
            preemptions: 0,
            cancelled: Vec::new(),
            in_flight: VecDeque::new(),
            #[cfg(test)]
            fault: None,
            #[cfg(test)]
            batched: 0,
            micro: options.micro_batches,
            steps: 0,
            _wired: crate::WiredLimit::new(),
        })
    }

    /// Queues a request and returns its id. The prompt must have at least one token and fit
    /// alone (with room for one token). Invalid settings and tokens outside the vocabulary are
    /// refused here, so that they fail no other request.
    pub fn submit(&mut self, prompt: Vec<u32>, options: GenerateOptions) -> Result<RequestId> {
        self.submit_from(Context::new(self.model), prompt, options)
    }

    /// [`submit`](Self::submit) with what `context` has read already, as
    /// [`generate_from`](crate::generate_from): the tokens it shares with the start of `prompt`
    /// do not run again.
    pub fn submit_from(
        &mut self,
        context: Context,
        prompt: Vec<u32>,
        options: GenerateOptions,
    ) -> Result<RequestId> {
        let invalid = |msg: String| Err(Error::InvalidArgument(format!("batcher: {msg}")));
        if prompt.is_empty() {
            return invalid("empty prompt".into());
        }
        options.validate()?;
        options.plain_only("Batcher")?;
        if !context.is_empty() {
            context.check(self.model, &[])?;
        }
        let vocab = self.model.config.vocab_size;
        let biased = options.penalties.logit_bias.iter().map(|&(id, _)| id);
        if let Some(id) = prompt
            .iter()
            .copied()
            .chain(biased)
            .find(|&id| id as usize >= vocab)
        {
            return invalid(format!("token {id} is outside the vocabulary of {vocab}"));
        }
        let request = Request {
            id: self.next_id,
            tokens: prompt,
            keys: Keys::new(options.seed),
            options,
            produced: 0,
            stops: StopState::default(),
            saved: context.saved_bytes(),
            held: context.nbytes(),
            context,
        };
        if !self.fits(&request) {
            return invalid(format!(
                "a prompt of {} tokens needs {} bytes of the {} there are",
                request.tokens.len(),
                self.state_bytes(&request, 1),
                self.memory
            ));
        }
        self.next_id += 1;
        let id = request.id;
        if request.options.max_tokens == 0 {
            // Nothing to produce: finished at the next step.
            self.waiting.push_front(request);
        } else {
            self.waiting.push_back(request);
        }
        Ok(id)
    }

    /// What a request has read, once: its prompt and its tokens, for
    /// [`submit_from`](Self::submit_from) or anything else a [`Context`] does. `None` for a
    /// request that has not finished in the last [`step`](Self::step), or finished with an
    /// error.
    pub fn take(&mut self, id: RequestId) -> Option<Context> {
        let at = self.finished.iter().position(|(f, _)| *f == id)?;
        Some(self.finished.swap_remove(at).1)
    }

    /// Cancels a waiting or running request: it finishes with
    /// [`FinishReason::Cancelled`] at the next [`Batcher::step`], which frees its state
    /// (no token of a step in flight is emitted). Returns `false` (and nothing happens)
    /// for an unknown, finished or already cancelled request.
    pub fn cancel(&mut self, id: RequestId) -> bool {
        let known = self.waiting.iter().any(|w| w.id == id) || self.index(id).is_some();
        if !known || self.cancelled.contains(&id) {
            return false;
        }
        self.cancelled.push(id);
        true
    }

    /// Whether requests are waiting or running.
    pub fn is_busy(&self) -> bool {
        !self.waiting.is_empty() || !self.running.is_empty()
    }

    /// Requests running (decoding) now.
    pub fn running(&self) -> usize {
        self.running.len()
    }

    /// Requests preempted so far (each counted once per preemption).
    pub fn preemptions(&self) -> usize {
        self.preemptions
    }

    /// The bytes that the state of the running requests may take
    /// ([`BatcherOptions::memory`]).
    pub fn memory_limit(&self) -> usize {
        self.memory
    }

    /// The bytes that the state of the running requests takes.
    pub fn nbytes(&self) -> usize {
        self.running.iter().map(|r| r.context.nbytes()).sum()
    }

    /// The index of running request `id`.
    fn index(&self, id: RequestId) -> Option<usize> {
        self.running.iter().position(|r| r.id == id)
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

    /// Whether the running requests fit once each has read `ahead` more tokens.
    fn room(&self, ahead: usize) -> bool {
        let used = |r| self.state_bytes(r, ahead);
        self.running.iter().map(used).sum::<usize>() <= self.memory
    }

    /// Finishes the cancelled requests.
    fn finish_cancelled(&mut self, events: &mut Vec<Event>) {
        for id in std::mem::take(&mut self.cancelled) {
            let request = match self.waiting.iter().position(|w| w.id == id) {
                Some(i) => self.waiting.remove(i),
                None => self.index(id).map(|i| self.running.remove(i)),
            };
            if let Some(request) = request {
                self.finish(request, FinishReason::Cancelled, events);
            }
        }
    }

    /// Whether the first waiting request would be admitted (or finished) by
    /// [`admit`](Self::admit) now.
    fn admissible(&self) -> bool {
        self.waiting.front().is_some_and(|front| {
            front.options.max_tokens == front.produced
                || !self.fits(front)
                || self.has_room_for(front, &[])
        })
    }

    /// Whether `request` can run next to the running requests and those `admitted` with it.
    fn has_room_for(&self, request: &Request, admitted: &[Request]) -> bool {
        let mut others = self.running.iter().chain(admitted).peekable();
        if others.peek().is_none() {
            return true;
        }
        let bytes = |r| self.state_bytes(r, HEADROOM);
        self.running.len() + admitted.len() < self.max_batch
            && others.map(bytes).sum::<usize>() + bytes(request) <= self.memory
    }

    /// Admits waiting requests while there is room, reading their prompts (those of the same
    /// length together). A request that fails to be admitted finishes with an error.
    fn admit(&mut self, events: &mut Vec<Event>) {
        let mut admitted: Vec<Request> = Vec::new();
        while let Some(front) = self.waiting.front() {
            let finished = if front.options.max_tokens == front.produced {
                Some(FinishReason::Length)
            } else if !self.fits(front) {
                // Grown by preemption beyond what fits.
                Some(FinishReason::CacheFull)
            } else if self.has_room_for(front, &admitted) {
                None
            } else {
                break;
            };
            let request = self.waiting.pop_front().expect("front");
            match finished {
                Some(reason) => self.finish(request, reason, events),
                None => admitted.push(request),
            }
        }
        let n = admitted.len();
        let mut read: Vec<Option<Result<()>>> = (0..n).map(|_| None).collect();
        for i in 0..n {
            if read[i].is_some() {
                continue;
            }
            let group: Vec<usize> = (i..n)
                .filter(|&j| read[j].is_none() && self.reads_with(&admitted[i], &admitted[j]))
                .collect();
            // A group that fails is read request by request (one bad request fails alone).
            if group.len() > 1 && self.read_group(&mut admitted, &group).is_ok() {
                group.into_iter().for_each(|j| read[j] = Some(Ok(())));
            } else {
                read[i] = Some(self.read_prompt(&mut admitted[i]));
            }
        }
        for (request, read) in admitted.into_iter().zip(read) {
            match read.expect("every admitted request read") {
                Ok(()) => self.running.push(request),
                Err(e) => self.finish(request, FinishReason::Error(e), events),
            }
        }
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

    /// Reads a request's tokens but the last, going on from what its context shares with them.
    fn read_prompt(&mut self, request: &mut Request) -> Result<()> {
        let Request {
            context,
            tokens,
            options,
            ..
        } = request;
        let read = open(self.model, context, tokens, options)?;
        let rest = &tokens[read..tokens.len() - 1];
        prefill(self.model, &mut context.cache, rest, options.prefill_step)
            .inspect_err(|_| context.clear())?;
        context.tokens.extend(rest);
        Ok(())
    }

    /// [`read_prompt`](Self::read_prompt) for the requests `group`, which
    /// [read together](Self::reads_with).
    fn read_group(&mut self, requests: &mut [Request], group: &[usize]) -> Result<()> {
        let heads: Vec<&[u32]> = group
            .iter()
            .map(|&i| &requests[i].tokens[..requests[i].tokens.len() - 1])
            .collect();
        let options = &requests[group[0]].options;
        let mut batch = self.model.new_cache();
        if let Some(quant) = options.kv_quant {
            batch.iter_mut().try_for_each(|c| c.quantize_at(quant))?;
        }
        // One prompt alone takes the kernels it takes in `generate`.
        let exact = group.iter().any(|&i| requests[i].options.row_exact);
        exactly(exact, || {
            prefill_rows(self.model, &mut batch, &heads, options.prefill_step)
        })?;
        let mut caches = vec![Vec::with_capacity(batch.len()); group.len()];
        // One layer at a time: only one is there twice.
        for layer in batch {
            let rows: Vec<KvCache> = (0..group.len()).map(|i| layer.row(i)).collect();
            eval(&rows.iter().flat_map(KvCache::state).collect::<Vec<_>>())?;
            caches.iter_mut().zip(rows).for_each(|(c, r)| c.push(r));
        }
        for (&i, cache) in group.iter().zip(caches) {
            let request = &mut requests[i];
            request.context = Context::from_cache(cache);
            let read = &request.tokens[..request.tokens.len() - 1];
            request.context.tokens.extend(read);
        }
        #[cfg(test)]
        {
            self.batched += 1;
        }
        Ok(())
    }

    /// Makes room for one more position of each running request: preempts the most recently
    /// admitted one until they fit, or finishes a request alone and still out of room with
    /// `CacheFull`.
    fn make_room(&mut self, events: &mut Vec<Event>) {
        while !self.room(0) {
            let Some(mut last) = self.running.pop() else {
                return;
            };
            if self.running.is_empty() {
                // Alone and still out of room: it can never go on.
                self.finish(last, FinishReason::CacheFull, events);
                return;
            }
            last.context.clear();
            (last.saved, last.held) = (0, 0);
            self.preemptions += 1;
            self.waiting.push_front(last);
        }
    }

    /// One step: finishes cancelled requests; with no step in flight, admits what fits
    /// and submits a step for every running request; then submits the next step when
    /// nothing else waits (see the module documentation) and reads the step in flight.
    /// Returns the tokens produced and the requests finished, in order.
    pub fn step(&mut self) -> Result<Vec<Event>> {
        self.finished.clear();
        let mut events = Vec::new();
        self.finish_cancelled(&mut events);
        // Steps whose requests have all finished: only their work is left.
        let (live, done): (Vec<InFlight>, Vec<InFlight>) = std::mem::take(&mut self.in_flight)
            .into_iter()
            .partition(|f| f.rows.iter().any(|&id| self.index(id).is_some()));
        self.in_flight = live.into();
        for f in done {
            let _ = eval(std::slice::from_ref(&f.tokens));
        }
        if self.in_flight.is_empty() {
            self.admit(&mut events);
            self.make_room(&mut events);
        }
        exactly(self.row_exact(), || self.decode(&mut events));
        Ok(events)
    }

    /// Whether steps run row-exact: a queued or running request asks for it
    /// ([`GenerateOptions::row_exact`]).
    fn row_exact(&self) -> bool {
        let mut requests = self.waiting.iter().chain(&self.running);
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
                let rows: Vec<usize> = ids[from..to]
                    .iter()
                    .filter_map(|&id| self.index(id))
                    .collect();
                if let Some(f) = self.submit_rows(&rows, events) {
                    self.in_flight.push_back(f);
                }
            }
        }
        let Some(flight) = self.in_flight.pop_front() else {
            return;
        };
        let mut failed = Vec::new();
        let next = self.look_ahead(&flight, &mut failed);
        self.read(flight, next, failed, events);
        self.steps += 1;
        if self.steps.is_multiple_of(512) {
            crate::generate::release_cache();
        }
    }

    /// The steps kept in flight: one per stage on a pipeline stage (or as set), else one.
    fn depth(&self) -> usize {
        match self.model.stage() {
            Some(s) => self.micro.unwrap_or(s.group().size()).max(1),
            None => 1,
        }
    }

    /// Submits a step for running requests `rows`, fed with their last tokens; when the
    /// batched forward pass fails, each request is run alone and those failing alone
    /// finish with an error.
    fn submit_rows(&mut self, rows: &[usize], events: &mut Vec<Event>) -> Option<InFlight> {
        let fed = |b: &Self, rows: &[usize]| -> Vec<u32> {
            let last = |&i: &usize| *b.running[i].tokens.last().expect("never empty");
            rows.iter().map(last).collect()
        };
        let mut finished: Vec<(RequestId, Error)> = Vec::new();
        let mut parts: Vec<InFlight> = Vec::new();
        let tokens = fed(self, rows);
        match self.launch(rows, &Array::from(tokens), false) {
            Ok(f) => parts.push(f),
            Err(Failed::Sample(e)) => {
                finished.extend(rows.iter().map(|&i| (self.running[i].id, e.clone())));
            }
            Err(Failed::Forward(_)) => {
                for &i in rows {
                    let tokens = fed(self, &[i]);
                    match self.launch(&[i], &Array::from(tokens), false) {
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
        Some(InFlight {
            rows: parts.into_iter().flat_map(|f| f.rows).collect(),
            tokens: ops::concatenate(&tokens, 0),
        })
    }

    /// Submits the step after `flight` for its requests that go on past it, fed with its
    /// tokens, unless a request could be admitted or memory runs out (then the next step runs
    /// without lookahead). Requests whose step cannot be sampled go to `failed`.
    fn look_ahead(
        &mut self,
        flight: &InFlight,
        failed: &mut Vec<(RequestId, Error)>,
    ) -> Option<InFlight> {
        if self.admissible() || !self.room(1) {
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
        match self.launch(&rows, &tokens, true) {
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
    /// that are done (and those in `failed`); `next` becomes the step in flight.
    fn read(
        &mut self,
        flight: InFlight,
        next: Option<InFlight>,
        failed: Vec<(RequestId, Error)>,
        events: &mut Vec<Event>,
    ) {
        let tokens = match flight.tokens.to_vec::<u32>() {
            Ok(tokens) => tokens,
            Err(e) => {
                // No token came out: these requests cannot go on (the step after them
                // depends on this one and is dropped).
                if let Some(next) = next {
                    let _ = eval(std::slice::from_ref(&next.tokens));
                }
                for id in flight.rows {
                    self.finish_running(id, FinishReason::Error(e.clone()), events);
                }
                return;
            }
        };
        let eos = &self.model.config.eos_token_ids;
        let mut finished: Vec<(RequestId, FinishReason)> = Vec::new();
        for (&id, &token) in flight.rows.iter().zip(&tokens) {
            let Some(r) = self.running.iter_mut().find(|r| r.id == id) else {
                continue;
            };
            if next.as_ref().is_some_and(|n| n.rows.contains(&id)) {
                // The next step reads it already.
                r.context.tokens.push(token);
            }
            r.produced += 1;
            let (emit, reason) = judge(&r.options, eos, &mut r.stops, token, r.produced);
            if emit {
                r.tokens.push(token);
                events.push(Event::Token { id, token });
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
        self.in_flight.extend(next);
        for (id, reason) in finished {
            self.finish_running(id, reason, events);
        }
    }

    /// Finishes running request `id`, if it still runs.
    fn finish_running(&mut self, id: RequestId, reason: FinishReason, events: &mut Vec<Event>) {
        if let Some(i) = self.index(id) {
            let request = self.running.remove(i);
            self.finish(request, reason, events);
        }
    }

    /// Reports `request` as finished and keeps what it has read until the next step.
    fn finish(&mut self, request: Request, reason: FinishReason, events: &mut Vec<Event>) {
        let Request { id, context, .. } = request;
        if !matches!(reason, FinishReason::Error(_)) {
            self.finished.push((id, context));
        }
        events.push(Event::Finished { id, reason });
    }

    /// Submits a step for running requests `rows` fed with `tokens` (`[rows]`): runs the
    /// forward pass and samples on the GPU. `fresh`: `tokens` were sampled by a step not read
    /// yet (lookahead), so the requests lack them.
    fn launch(
        &mut self,
        rows: &[usize],
        tokens: &Array,
        fresh: bool,
    ) -> std::result::Result<InFlight, Failed> {
        let logits = self.forward(rows, tokens).map_err(Failed::Forward)?;
        let sampled = self.sample(rows, &logits, tokens, fresh);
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
        Ok(InFlight {
            rows: rows.iter().map(|&i| self.running[i].id).collect(),
            tokens: next,
        })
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
        input: &Array,
        fresh: bool,
    ) -> Result<Array> {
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
        assert!(b.memory_limit() > 0 && b.memory_limit() <= free);
        let id = b.submit(vec![1, 2, 3], greedy(4)).unwrap();
        let mut done = None;
        while b.is_busy() {
            for e in b.step().unwrap() {
                if let Event::Finished { id: f, reason } = e {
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
            for event in batcher.step().unwrap() {
                match event {
                    Event::Token { id, token } => tokens[id].push(token),
                    Event::Finished { id, reason } => {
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
            let (tokens, finished) = run(&mut batcher, 3, 50, |step, b| {
                if step == 3 {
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
            assert_eq!(batcher.nbytes(), 0, "{name}");
            assert!(
                batcher.take(1).is_none(),
                "{name}: a failed request's state"
            );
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
            assert_eq!(batcher.nbytes(), 0);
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
            for (p, o) in &requests {
                let o = GenerateOptions {
                    row_exact: true,
                    ..o.clone()
                };
                batcher.submit(p.clone(), o).unwrap();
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
