//! One batch for a whole program: a thread steps a [`Batcher`], and every caller has the
//! methods of a [`LocalModel`].

use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError, mpsc};
use std::task::{Context, Poll, Waker};
use std::thread::{self, JoinHandle};

use nuvec::{Error, Result, default_stream, with_stream};

use crate::batch::{Intake, Request, full};
use crate::{
    Batcher, BatcherOptions, BatcherStats, Completion, Event, FinishReason, GenerateOptions,
    LocalModel, RequestId, TextGeneration, TokenGeneration,
};
#[cfg(feature = "chat")]
use crate::{ChatCompletion, ChatGeneration};

/// Answers requests from any number of threads or tasks together ([`Batcher`]), on a thread of
/// its own. It has the methods of a [`LocalModel`], and every option applies.
///
/// A clone is another handle. Dropping an answer cancels its request. The thread ends with the
/// last handle and answer.
///
/// ```no_run
/// use std::sync::Arc;
/// use nuvec_lm::{Batch, LocalModel};
/// # fn main() -> nuvec::Result<()> {
/// let model = LocalModel::open("mlx-community/Qwen3-8B-4bit")?;
/// let batch = Batch::new(Arc::new(model), Default::default())?;
/// std::thread::scope(|threads| {
///     for question in ["What is a monad?", "Who was Ada Lovelace?"] {
///         let batch = &batch;
///         threads.spawn(move || {
///             let messages = [nuvec_lm::chat::message("user", question)];
///             let answer = batch.chat(&messages, Default::default(), Default::default());
///             println!("{question} {}", answer.unwrap().output.text);
///         });
///     }
/// });
/// # Ok(())
/// # }
/// ```
///
/// An async task reads an answer with [`TextGeneration::poll_next`], for example through
/// `std::future::poll_fn`.
#[derive(Clone)]
pub struct Batch(Arc<Worker>);

impl std::fmt::Debug for Batch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Batch")
            .field("stats", &self.stats())
            .finish_non_exhaustive()
    }
}

impl Batch {
    /// A batch for `model`, sized as `options` say, on the thread's default device.
    ///
    /// The parts of a model that is split over several processes must run the same steps, which
    /// needs a [`Batcher`] on each.
    pub fn new(model: Arc<LocalModel>, options: BatcherOptions) -> Result<Self> {
        if model.model().stage().is_some() || model.model().sharding().is_some() {
            return Err(Error::InvalidArgument(
                "a batch runs whole models: step a Batcher on every rank instead".into(),
            ));
        }
        let max_waiting = options.max_waiting;
        #[cfg(feature = "chat")]
        let shares = options.shared_prefixes > 0;
        let inbox = Arc::new(Inbox::default());
        let (opened, open) = mpsc::channel();
        let thread = {
            let (model, inbox, stream) = (model.clone(), inbox.clone(), default_stream());
            let run = move || {
                with_stream(stream, || match Batcher::new(model.model(), options) {
                    Ok(batcher) => {
                        let _ = opened.send(Ok(batcher.intake()));
                        Serving::new(batcher, &inbox).run();
                    }
                    Err(e) => drop(opened.send(Err(e))),
                });
            };
            thread::Builder::new().name("nuvec-batch".into()).spawn(run)
        };
        let thread = thread.map_err(|e| Error::Io(format!("batch: {e}")))?;
        let intake = open.recv().unwrap_or_else(|_| Err(stopped()))?;
        Ok(Self(Arc::new(Worker {
            model,
            intake,
            max_waiting,
            #[cfg(feature = "chat")]
            shares,
            inbox,
            thread: Some(thread),
        })))
    }

    /// The model.
    pub fn model(&self) -> &LocalModel {
        &self.0.model
    }

    /// [`LocalModel::stream_chat`].
    #[cfg(feature = "chat")]
    pub fn stream_chat(
        &self,
        messages: &[nuvec_io::json::Json],
        render: crate::RenderOptions,
        mut options: GenerateOptions,
    ) -> Result<ChatGeneration<'static>> {
        let shared = self.0.shares || options.session.is_some();
        let chat = self
            .0
            .model
            .prepare_chat(messages, render, &mut options, shared)?;
        Ok(self
            .stream(chat.ids, options, chat.mark)?
            .parsed(chat.parser))
    }

    /// [`LocalModel::chat`].
    #[cfg(feature = "chat")]
    pub fn chat(
        &self,
        messages: &[nuvec_io::json::Json],
        render: crate::RenderOptions,
        options: GenerateOptions,
    ) -> Result<ChatCompletion> {
        self.stream_chat(messages, render, options)?.collect_all()
    }

    /// [`LocalModel::stream_text`].
    pub fn stream_text(
        &self,
        prompt: &str,
        options: GenerateOptions,
    ) -> Result<TextGeneration<'static>> {
        self.stream(self.0.model.tokenizer().encode(prompt), options, None)
    }

    /// [`LocalModel::generate_text`].
    pub fn generate_text(&self, prompt: &str, options: GenerateOptions) -> Result<Completion> {
        self.stream_text(prompt, options)?.collect_all()
    }

    /// [`LocalModel::stream_ids`].
    pub fn stream_ids(
        &self,
        ids: &[u32],
        options: GenerateOptions,
    ) -> Result<TextGeneration<'static>> {
        self.stream(ids.to_vec(), options, None)
    }

    /// What it is doing, as of the last step, and the totals since it was made.
    pub fn stats(&self) -> BatcherStats {
        let inbox = self.0.inbox.lock();
        BatcherStats {
            waiting: inbox.waiting(),
            ..inbox.stats
        }
    }

    fn stream(
        &self,
        ids: Vec<u32>,
        mut options: GenerateOptions,
        mark: Option<usize>,
    ) -> Result<TextGeneration<'static>> {
        let worker = &self.0;
        let text = worker.model.prepare_text(ids.len(), &mut options);
        // Before the prompt is checked, as an overloaded server wants it.
        worker.inbox.lock().open(worker.max_waiting)?;
        let has_session = options.session.is_some();
        let request = worker
            .intake
            .request(worker.model.model(), ids, options, mark)?;
        let answer = Arc::new(Answer::default());
        let mut inbox = worker.inbox.lock();
        if let Err(e) = inbox.open(worker.max_waiting) {
            drop(inbox);
            request.withdraw();
            return Err(e);
        }
        inbox
            .messages
            .push_back(Message::Submit(Box::new(request), answer.clone()));
        inbox.submitted += 1;
        drop(inbox);
        worker.inbox.arrived.notify_one();
        Ok(text.with(TokenGeneration::batched(Ticket {
            worker: worker.clone(),
            answer,
            has_session,
            cached: 0,
            reason: None,
        })))
    }
}

/// The thread, until the last handle or answer is gone.
struct Worker {
    model: Arc<LocalModel>,
    intake: Intake,
    max_waiting: usize,
    /// Whether requests may go on from each other's state.
    #[cfg(feature = "chat")]
    shares: bool,
    inbox: Arc<Inbox>,
    thread: Option<JoinHandle<()>>,
}

impl Worker {
    /// Whether this is the batch's own thread, which a waker can drop an answer on. It cannot
    /// wait for itself.
    fn is_current(&self) -> bool {
        let id = self.thread.as_ref().map(|t| t.thread().id());
        id == Some(thread::current().id())
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        self.inbox.lock().closed = true;
        self.inbox.arrived.notify_one();
        if !self.is_current()
            && let Some(thread) = self.thread.take()
        {
            let _ = thread.join();
        }
    }
}

enum Message {
    Submit(Box<Request>, Arc<Answer>),
    Cancel(Arc<Answer>),
}

/// What the thread has to do next.
#[derive(Default)]
struct Inbox {
    state: Mutex<Messages>,
    arrived: Condvar,
}

#[derive(Default)]
struct Messages {
    messages: VecDeque<Message>,
    /// How many of them submit a request.
    submitted: usize,
    /// No message will be read anymore.
    closed: bool,
    /// The batcher's, after its last step.
    stats: BatcherStats,
}

impl Inbox {
    fn lock(&self) -> MutexGuard<'_, Messages> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl Messages {
    fn waiting(&self) -> usize {
        self.stats.waiting + self.submitted
    }

    /// Whether another request may come.
    fn open(&self, max_waiting: usize) -> Result<()> {
        match self.waiting() {
            _ if self.closed => Err(stopped()),
            waiting if waiting >= max_waiting => Err(full(waiting)),
            _ => Ok(()),
        }
    }
}

fn stopped() -> Error {
    Error::Backend("the batch's thread has stopped".into())
}

/// What a request has produced and its reader has not taken.
#[derive(Default)]
struct Answer {
    state: Mutex<Produced>,
    changed: Condvar,
}

#[derive(Default)]
struct Produced {
    tokens: VecDeque<u32>,
    cached: Option<usize>,
    finished: Option<FinishReason>,
    waker: Option<Waker>,
}

impl Answer {
    fn lock(&self) -> MutexGuard<'_, Produced> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn wake(&self) {
        let waker = self.lock().waker.take();
        self.changed.notify_all();
        if let Some(waker) = waker {
            waker.wake();
        }
    }
}

/// A caller's side of a request.
pub(crate) struct Ticket {
    worker: Arc<Worker>,
    answer: Arc<Answer>,
    /// Whether the request gives a session back when it ends.
    has_session: bool,
    cached: usize,
    reason: Option<FinishReason>,
}

impl std::fmt::Debug for Ticket {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Ticket")
            .field("reason", &self.reason)
            .finish_non_exhaustive()
    }
}

impl Ticket {
    /// The next token. Waits for it without `cx`.
    pub(crate) fn advance(&mut self, cx: Option<&mut Context<'_>>) -> Poll<Option<Result<u32>>> {
        if self.reason.is_some() {
            return Poll::Ready(None);
        }
        let mut answer = self.answer.lock();
        loop {
            self.cached = answer.cached.unwrap_or(self.cached);
            if let Some(token) = answer.tokens.pop_front() {
                return Poll::Ready(Some(Ok(token)));
            }
            if let Some(reason) = answer.finished.clone() {
                let error = match &reason {
                    FinishReason::Error(e) => Some(Err(e.clone())),
                    _ => None,
                };
                self.reason = Some(reason);
                return Poll::Ready(error);
            }
            let Some(cx) = &cx else {
                let changed = &self.answer.changed;
                answer = changed.wait(answer).unwrap_or_else(PoisonError::into_inner);
                continue;
            };
            answer.waker = Some(cx.waker().clone());
            return Poll::Pending;
        }
    }

    pub(crate) fn finish_reason(&self) -> Option<&FinishReason> {
        self.reason.as_ref()
    }

    pub(crate) fn cached_tokens(&self) -> usize {
        self.cached
    }
}

impl Drop for Ticket {
    /// Cancels the request, and waits until its session is free again.
    fn drop(&mut self) {
        if self.answer.lock().finished.is_some() {
            return;
        }
        let mut inbox = self.worker.inbox.lock();
        inbox
            .messages
            .push_back(Message::Cancel(self.answer.clone()));
        drop(inbox);
        self.worker.inbox.arrived.notify_one();
        if self.has_session && !self.worker.is_current() {
            let answer = self.answer.lock();
            let running = |answer: &mut Produced| answer.finished.is_none();
            drop(self.answer.changed.wait_while(answer, running));
        }
    }
}

/// The thread's side.
struct Serving<'a> {
    batcher: Batcher<'a>,
    inbox: &'a Inbox,
    answers: HashMap<RequestId, Arc<Answer>>,
}

impl<'a> Serving<'a> {
    fn new(batcher: Batcher<'a>, inbox: &'a Inbox) -> Self {
        inbox.lock().stats = batcher.stats();
        Self {
            batcher,
            inbox,
            answers: HashMap::new(),
        }
    }

    /// Steps the batcher whenever there is something to do, until no handle is left.
    fn run(mut self) {
        while self.receive() {
            let mut changed: Vec<Arc<Answer>> = Vec::new();
            for event in self.batcher.step() {
                let (Event::Token { id, .. } | Event::Finished { id, .. }) = event;
                let Some(answer) = self.answers.get(&id).cloned() else {
                    continue;
                };
                let mut produced = answer.lock();
                match event {
                    Event::Token { token, .. } => {
                        if produced.cached.is_none() {
                            produced.cached = self.batcher.cached_tokens(id);
                        }
                        produced.tokens.push_back(token);
                    }
                    Event::Finished {
                        reason,
                        cached_tokens,
                        ..
                    } => {
                        produced.cached = Some(cached_tokens);
                        produced.finished = Some(reason);
                        self.answers.remove(&id);
                    }
                }
                drop(produced);
                if !changed
                    .last()
                    .is_some_and(|last| Arc::ptr_eq(last, &answer))
                {
                    changed.push(answer);
                }
            }
            self.inbox.lock().stats = self.batcher.stats();
            changed.iter().for_each(|answer| answer.wake());
        }
    }

    /// Takes the messages in, waiting for one if there is nothing to do; `false` at the end.
    fn receive(&mut self) -> bool {
        let mut inbox = self.inbox.lock();
        while inbox.messages.is_empty() && !self.batcher.is_busy() {
            if inbox.closed {
                return false;
            }
            let arrived = &self.inbox.arrived;
            inbox = arrived.wait(inbox).unwrap_or_else(PoisonError::into_inner);
        }
        for message in std::mem::take(&mut inbox.messages) {
            match message {
                Message::Submit(request, answer) => {
                    self.answers.insert(self.batcher.enqueue(*request), answer);
                }
                Message::Cancel(answer) => {
                    let mut all = self.answers.iter();
                    if let Some((&id, _)) = all.find(|(_, a)| Arc::ptr_eq(a, &answer)) {
                        self.batcher.cancel(id);
                    }
                }
            }
        }
        inbox.submitted = 0;
        inbox.stats.waiting = self.batcher.stats().waiting;
        true
    }
}

impl Drop for Serving<'_> {
    /// Nobody waits forever, even after a panic.
    fn drop(&mut self) {
        let mut inbox = self.inbox.lock();
        inbox.closed = true;
        let messages = std::mem::take(&mut inbox.messages);
        drop(inbox);
        let mut left: Vec<Arc<Answer>> = self.answers.drain().map(|(_, a)| a).collect();
        for message in messages {
            if let Message::Submit(request, answer) = message {
                request.withdraw();
                left.push(answer);
            }
        }
        for answer in left {
            answer.lock().finished = Some(FinishReason::Error(stopped()));
            answer.wake();
        }
    }
}

const _: fn() = || {
    fn shared<T: Send + Sync>() {}
    shared::<Batch>();
    fn sent<T: Send>() {}
    sent::<TextGeneration<'static>>();
};
