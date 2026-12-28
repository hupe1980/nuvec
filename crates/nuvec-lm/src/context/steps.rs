//! What a scheduler does with contexts: reads that yield between layers, one step for several
//! contexts, and drafts verified in one pass.

use nuvec::{Array, Result, async_eval, eval};

use super::{Checkpoint, Context, invalid};
use crate::model::{KvCache, Model};

/// Which hidden states come with a forward pass: what a [`Drafter`](crate::Drafter) says it
/// observes ([`needs_hidden`](crate::Drafter::needs_hidden),
/// [`hidden_layers`](crate::Drafter::hidden_layers)).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Hidden<'a> {
    /// None.
    #[default]
    None,
    /// The final ones, `[B, L, hidden_size]`, as [`Model::forward_hidden`] gives them.
    Last,
    /// The outputs of these layers joined, as [`Model::forward_layers`] gives them.
    Layers(&'a [usize]),
}

/// What a forward pass gave, possibly still being computed.
#[derive(Debug, Clone)]
pub struct Step {
    /// The logits after every token, `[contexts, tokens, vocabulary]`.
    pub logits: Array,
    /// The hidden states asked for, `[contexts, tokens, ·]`.
    pub hidden: Option<Array>,
}

impl Step {
    pub(crate) fn run(
        model: &Model,
        tokens: &Array,
        cache: &mut [KvCache],
        hidden: Hidden<'_>,
    ) -> Self {
        let (logits, hidden) = match hidden {
            Hidden::None => (model.forward(tokens, cache), None),
            Hidden::Last => {
                let (logits, h) = model.forward_hidden(tokens, cache);
                (logits, Some(h))
            }
            Hidden::Layers(ids) => {
                let (logits, h) = model.forward_layers(tokens, cache, ids);
                (logits, Some(h))
            }
        };
        Self { logits, hidden }
    }

    /// One token (`[B, 1]`) of each of several sequences, each with its own caches.
    pub(crate) fn together(
        model: &Model,
        tokens: &Array,
        caches: &mut [&mut [KvCache]],
        hidden: Hidden<'_>,
    ) -> Self {
        match caches {
            [cache] => Self::run(model, tokens, cache, hidden),
            _ => model.forward_together(tokens, caches, hidden),
        }
    }

    fn arrays(&self) -> Vec<Array> {
        std::iter::once(&self.logits)
            .chain(&self.hidden)
            .cloned()
            .collect()
    }
}

/// Tokens being read a few layers at a time ([`Context::begin`]). It holds the context's state
/// until [`finish`](Self::finish) or [`cancel`](Self::cancel) gives it back.
#[derive(Debug)]
pub struct Reading {
    context: Context,
    tokens: Vec<u32>,
    /// Each layer's cache before the tokens. None once a layer ran that can cut them off again.
    before: Vec<Option<KvCache>>,
    /// The next layer.
    next: usize,
    /// The state of the layer submitted last.
    running: Vec<Array>,
    hidden: Option<Array>,
    failed: bool,
}

impl Reading {
    /// Runs up to `layers` more layers, and says whether the tokens are read. The last layer of
    /// each call is still running when it returns.
    ///
    /// After an error [`cancel`](Self::cancel) gives an empty context: the state is lost.
    pub fn advance(&mut self, layers: usize) -> Result<bool> {
        let run = self.run(layers);
        self.failed |= run.is_err();
        run
    }

    fn run(&mut self, layers: usize) -> Result<bool> {
        self.submit(layers)?;
        if self.next < self.before.len() {
            return Ok(false);
        }
        self.running.extend(self.hidden.clone());
        eval(&std::mem::take(&mut self.running))?;
        Ok(true)
    }

    /// Submits up to `layers` more layers, and waits for all of them but the last.
    /// [`finish`](Self::finish) waits for that.
    pub(crate) fn submit(&mut self, layers: usize) -> Result<()> {
        let end = self.next.saturating_add(layers).min(self.before.len());
        while self.next < end {
            let cache = &self.context.cache[self.next];
            let before = &mut self.before[self.next];
            // Without other handles, the layer writes in place.
            *before = match before.take() {
                Some(_) if cache.reaches(self.context.tokens.len()) => None,
                Some(b) => Some(b.saved().unwrap_or(b)),
                None => None,
            };
            self.next += 1;
            let state = cache.state();
            // Layers that share another's keys have none of their own.
            if !state.is_empty() {
                async_eval(&state)?;
                eval(&std::mem::replace(&mut self.running, state))?;
            }
        }
        Ok(())
    }

    /// The state while it is being read, for its size.
    pub(crate) fn context(&self) -> &Context {
        &self.context
    }

    /// How many tokens it reads.
    pub(crate) fn tokens(&self) -> usize {
        self.tokens.len()
    }

    /// How many layers are left.
    pub(crate) fn left(&self) -> usize {
        self.before.len() - self.next
    }

    /// Runs the layers left and gives back the context, with the hidden states asked for.
    pub fn finish(mut self) -> Result<(Context, Option<Array>)> {
        if self.failed {
            return Err(invalid("the reading failed"));
        }
        self.run(usize::MAX)?;
        self.context.tokens.extend(&self.tokens);
        crate::generate::release_cache();
        Ok((self.context, self.hidden))
    }

    /// Gives back the context as it was before the tokens.
    pub fn cancel(mut self) -> Context {
        let ran = self.next;
        let mut layers = self.context.cache.iter_mut().zip(self.before).enumerate();
        let undone = layers.try_for_each(|(i, (cache, before))| match before {
            Some(before) if i < ran => cache.restore(&before),
            Some(before) => {
                *cache = before;
                Ok(())
            }
            None => cache.trim(self.tokens.len()),
        });
        if self.failed || undone.is_err() {
            self.context.clear();
        }
        self.context
    }
}

impl Context {
    /// Starts reading `tokens` as one chunk, a few layers at a time: other contexts can step
    /// between them, and stopping costs a layer, not the chunk. Nothing runs yet. The state
    /// moves to the [`Reading`], and this context is empty until it is given back:
    ///
    /// ```no_run
    /// # fn f(model: &nuvec_lm::Model, mut context: nuvec_lm::Context, tokens: &[u32],
    /// #      cancelled: &dyn Fn() -> bool) -> nuvec::Result<nuvec_lm::Context> {
    /// use nuvec_lm::Hidden;
    ///
    /// let mut reading = context.begin(model, tokens, Hidden::None)?;
    /// while !reading.advance(4)? {
    ///     if cancelled() {
    ///         return Ok(reading.cancel());
    ///     }
    /// }
    /// Ok(reading.finish()?.0)
    /// # }
    /// ```
    pub fn begin(&mut self, model: &Model, tokens: &[u32], hidden: Hidden<'_>) -> Result<Reading> {
        self.begin_rows(model, &[tokens], hidden)
    }

    /// [`begin`](Self::begin) for a batch of sequences of the same length. The context holds all
    /// of them in its caches, and counts the tokens of the first.
    pub(crate) fn begin_rows(
        &mut self,
        model: &Model,
        rows: &[&[u32]],
        hidden: Hidden<'_>,
    ) -> Result<Reading> {
        let (tokens, all) = (rows[0], rows.concat());
        self.check(model, &all)?;
        if tokens.is_empty() {
            return Err(invalid("nothing to read"));
        }
        self.settle();
        let before: Vec<_> = self.cache.iter().cloned().map(Some).collect();
        let ids = Array::from_slice(&all, [rows.len() as i32, tokens.len() as i32]);
        let step = Step::run(model, &ids, &mut self.cache, hidden);
        if let Err(e) = step
            .logits
            .check()
            .and(step.hidden.clone().map_or(Ok(()), |h| h.check().map(drop)))
        {
            for (cache, before) in self.cache.iter_mut().zip(before.into_iter().flatten()) {
                *cache = before;
            }
            return Err(e);
        }
        let empty = Self::from_cache(self.cache.iter().map(KvCache::emptied).collect());
        Ok(Reading {
            context: std::mem::replace(self, empty),
            tokens: tokens.to_vec(),
            before,
            next: 0,
            running: Vec::new(),
            hidden: step.hidden,
            failed: false,
        })
    }

    /// Reads one token into each of `contexts`, in one pass that shares every product with the
    /// weights. `tokens` (`[contexts]`, integers) can still be on their way from a sampler: the
    /// step is submitted before they are read here. The result is still running when this
    /// returns, so sample from it lazily and call again.
    ///
    /// Each row is what stepping its context alone gives, up to rounding, and bit for bit within
    /// [`nuvec::with_row_exact`]. Every context can [`rewind`](Self::rewind) by this token.
    /// An error clears the contexts, except for one about the arguments.
    pub fn decode(
        model: &Model,
        contexts: &mut [&mut Self],
        tokens: &Array,
        hidden: Hidden<'_>,
    ) -> Result<Step> {
        for context in &*contexts {
            context.check(model, &[])?;
        }
        let n = contexts.len();
        if n == 0 || tokens.size() != n {
            return Err(invalid(format!(
                "{} tokens for {n} contexts",
                tokens.size()
            )));
        }
        let tokens = tokens.reshape([n as i32, 1]).check()?;
        let run = Self::step_all(model, contexts, &tokens, hidden);
        if run.is_err() {
            contexts.iter_mut().for_each(|c| c.clear());
        }
        run
    }

    fn step_all(
        model: &Model,
        contexts: &mut [&mut Self],
        tokens: &Array,
        hidden: Hidden<'_>,
    ) -> Result<Step> {
        // On their own, so that reading them does not wait for the step's first kernels.
        async_eval(std::slice::from_ref(tokens))?;
        for context in &mut *contexts {
            context.settle();
            let layers = context.cache.iter().map(KvCache::replaced).collect();
            let at = context.len();
            context.previous = Some(Checkpoint {
                at,
                layers,
                before: None,
            });
        }
        let mut caches: Vec<&mut [KvCache]> =
            contexts.iter_mut().map(|c| &mut c.cache[..]).collect();
        let step = Step::together(model, tokens, &mut caches, hidden);
        // The caches too, so that none keeps the step (and with it every other cache) alive.
        let state = contexts
            .iter()
            .flat_map(|c| &c.cache)
            .flat_map(KvCache::state);
        async_eval(&step.arrays().into_iter().chain(state).collect::<Vec<_>>())?;
        let read = tokens
            .reshape([-1])
            .astype(nuvec::DType::U32)
            .to_vec::<u32>()?;
        for (context, token) in contexts.iter_mut().zip(read) {
            context.check(model, &[token])?;
            context.tokens.push(token);
        }
        Ok(step)
    }

    /// Reads `tokens` (the last token and a draft of what follows, for one) and gives the logits
    /// after each. Until this context reads on, it can [`rewind`](Self::rewind) to any position
    /// from the first of them on, whatever its layers. An error clears it, except for one about
    /// the arguments.
    ///
    /// Within [`nuvec::with_row_exact`] each row has the bits of decoding token by token, up to
    /// [`verify_rows`](crate::verify_rows) tokens.
    pub fn verify(&mut self, model: &Model, tokens: &[u32], hidden: Hidden<'_>) -> Result<Step> {
        self.check(model, tokens)?;
        if tokens.is_empty() {
            return Err(invalid("nothing to verify"));
        }
        self.settle();
        for cache in &mut self.cache {
            cache.keep_steps(true);
        }
        let ids = Array::from_slice(tokens, [1, tokens.len() as i32]);
        let step = Step::run(model, &ids, &mut self.cache, hidden);
        let state = self.cache.iter().flat_map(KvCache::state);
        if let Err(e) = eval(&step.arrays().into_iter().chain(state).collect::<Vec<_>>()) {
            self.clear();
            return Err(e);
        }
        self.tokens.extend(tokens);
        Ok(step)
    }

    /// Before reading on: the positions of the last [`verify`](Self::verify) are final.
    pub(crate) fn settle(&mut self) {
        for cache in &mut self.cache {
            cache.keep_steps(false);
        }
    }
}
