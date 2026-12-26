//! A conversation the model does not read twice.

use std::path::Path;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use nuvec::{Error, Result};

use crate::context::Context;
use crate::model::Model;

/// What a model has read of a conversation, kept between its answers. Give the same session to
/// every request ([`GenerateOptions::session`](crate::GenerateOptions::session)): only the part
/// of the prompt that is new runs.
///
/// Prompts stay whole: each one is compared with what was read, and the session goes back to
/// where they part. A session belongs to one model and answers one request at a time; a clone
/// is another handle to it.
///
/// ```no_run
/// use nuvec_lm::{GenerateOptions, LocalModel, Session, chat::message};
/// # fn main() -> nuvec::Result<()> {
/// let model = LocalModel::open("mlx-community/Qwen3-8B-4bit")?;
/// let session = Session::new();
/// let mut messages = Vec::new();
/// for question in ["What is a monad?", "Show one in Rust."] {
///     messages.push(message("user", question));
///     let options = GenerateOptions { session: Some(session.clone()), ..Default::default() };
///     let answer = model.chat(&messages, Default::default(), options)?;
///     println!("{} ({} tokens reused)", answer.output.text, answer.cached_tokens);
///     messages.push(answer.output.message());
/// }
/// session.save("monads.safetensors", model.model())
/// # }
/// ```
#[derive(Debug, Clone, Default)]
pub struct Session(Arc<Mutex<State>>);

#[derive(Debug, Default)]
struct State {
    kept: Kept,
    /// Where the next prompt gets a checkpoint.
    mark: Option<usize>,
}

#[derive(Debug, Default)]
enum Kept {
    #[default]
    Nothing,
    Context(Box<Context>),
    /// A generation has it.
    Away,
}

impl Session {
    /// A session that has read nothing.
    pub fn new() -> Self {
        Self::default()
    }

    /// A session that goes on from `context`.
    pub fn from_context(context: Context) -> Self {
        let session = Self::default();
        session.put(context);
        session
    }

    fn state(&self) -> MutexGuard<'_, State> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// A copy of what was read, without copying arrays; `None` if that is nothing yet.
    pub fn context(&self) -> Result<Option<Context>> {
        match &self.state().kept {
            Kept::Nothing => Ok(None),
            Kept::Context(context) => Ok(Some(Context::clone(context))),
            Kept::Away => Err(busy()),
        }
    }

    /// Writes the session to a file ([`Context::save`]).
    pub fn save(&self, path: impl AsRef<Path>, model: &Model) -> Result<()> {
        let context = self.context()?;
        let context = context.unwrap_or_else(|| Context::new(model));
        context.save(path, model)
    }

    /// Reads a session that was saved for `model` ([`Context::load`]).
    pub fn load(path: impl AsRef<Path>, model: &Model) -> Result<Self> {
        Context::load(path, model).map(Self::from_context)
    }

    /// Leaves a checkpoint after `at` tokens of the next prompt.
    #[cfg(feature = "chat")]
    pub(crate) fn mark(&self, at: usize) {
        self.state().mark = Some(at);
    }

    /// Hands the context and the mark to a generation, which must [`put`](Self::put) it back.
    pub(crate) fn take(&self, model: &Model) -> Result<(Context, Option<usize>)> {
        let mut state = self.state();
        let mark = state.mark.take();
        match std::mem::replace(&mut state.kept, Kept::Away) {
            Kept::Nothing => Ok((Context::new(model), mark)),
            Kept::Context(context) => Ok((*context, mark)),
            Kept::Away => Err(busy()),
        }
    }

    pub(crate) fn put(&self, context: Context) {
        self.state().kept = Kept::Context(Box::new(context));
    }
}

fn busy() -> Error {
    Error::InvalidArgument("the session is still giving another answer: finish or drop it".into())
}
