//! Output that fits a grammar: a JSON schema, a regular expression, a Lark grammar or tool
//! calls. [`Constraint`] says after every token which tokens may come next; the engine is
//! [llguidance](https://github.com/guidance-ai/llguidance).
//!
//! ```no_run
//! use nuvec_lm::{GenerateOptions, Grammar, LocalModel};
//!
//! # fn main() -> nuvec::Result<()> {
//! let model = LocalModel::open("Qwen3-0.6B-4bit")?;
//! let schema = r#"{"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}"#;
//! let options = GenerateOptions {
//!     constraint: Some(model.constraint(&Grammar::json_schema(schema)?)?),
//!     ..GenerateOptions::default()
//! };
//! println!("{}", model.generate_text("The capital of Norway as JSON: ", options)?.text);
//! # Ok(())
//! # }
//! ```

use std::sync::Arc;

use llguidance::api::TopLevelGrammar;
use llguidance::toktrie::{ApproximateTokEnv, TokRxInfo, TokTrie};
use llguidance::{Matcher, ParserFactory};
use nuvec::{Error, Result};
use nuvec_io::json::{self, Json};

#[cfg(doc)]
use crate::OutputFormat;
use crate::Tokenizer;
use crate::output::{Specials, ToolFormat, json_schema, tool_grammar};

/// What an output must look like.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum Grammar {
    /// JSON text that fits this schema, compact or indented. `{}` allows any value.
    JsonSchema(Json),
    /// Text that this regular expression matches as a whole.
    Regex(String),
    /// A grammar in [llguidance's Lark dialect](https://github.com/guidance-ai/llguidance/blob/main/docs/syntax.md).
    Lark(String),
    /// Tool calls with arguments that fit the tools' schemas.
    ToolCalls {
        /// How the model writes calls ([`crate::LocalModel::output_format`]).
        format: ToolFormat,
        /// The tools to choose from, as the chat template gets them.
        tools: Vec<Json>,
        /// Whether more than one call may follow.
        parallel: bool,
        /// Whether the output is calls and nothing else. Otherwise the model writes what it
        /// wants until it starts a call; only calls may follow that. Formats that start a call
        /// without a token of its own (gpt-oss, Kimi K3) cannot leave it open.
        required: bool,
    },
}

impl Grammar {
    /// [`Grammar::JsonSchema`] from the schema's text.
    pub fn json_schema(schema: &str) -> Result<Self> {
        json::parse(schema.as_bytes()).map(Self::JsonSchema)
    }
}

fn invalid(what: impl std::fmt::Display) -> Error {
    Error::InvalidArgument(format!("constraint: {what}"))
}

/// Compiles grammars for one vocabulary. Building it takes a fraction of a second, a grammar
/// milliseconds, so keep one per model; [`crate::LocalModel::constraint`] does.
pub struct GrammarCompiler {
    factory: ParserFactory,
    specials: Specials,
    vocabulary: Arc<Vocabulary>,
}

struct Vocabulary {
    size: usize,
    eos: Vec<u32>,
    /// Tokens of line breaks only.
    newlines: Vec<u32>,
}

impl std::fmt::Debug for GrammarCompiler {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GrammarCompiler")
            .field("vocab_size", &self.vocabulary.size)
            .finish_non_exhaustive()
    }
}

impl GrammarCompiler {
    /// A compiler for the vocabulary of `tokenizer`. The model ends its output with one of
    /// `eos` ([`crate::Config::eos_token_ids`]).
    pub fn new(tokenizer: &Tokenizer, eos: &[u32]) -> Result<Self> {
        let words = (0..tokenizer.vocab_size() as u32)
            .map(|id| tokenizer.token_bytes(&[id]))
            .collect();
        Self::from_vocabulary(words, Specials::of(tokenizer), eos)
    }

    /// The same from each token's bytes by id, empty where an id is unused, and the added
    /// tokens. Grammars match those as tokens, never by their characters.
    pub fn from_vocabulary(
        mut words: Vec<Vec<u8>>,
        specials: Specials,
        eos: &[u32],
    ) -> Result<Self> {
        let size = words.len();
        let eos: Vec<u32> = eos
            .iter()
            .copied()
            .filter(|&e| (e as usize) < size)
            .collect();
        // The engine needs an end-of-sequence token; one past the vocabulary is never allowed.
        let mut ends = eos.clone();
        if ends.is_empty() {
            ends.push(size as u32);
        }
        let newlines = (0..size as u32)
            .filter(|&id| {
                let word = &words[id as usize];
                !word.is_empty() && word.iter().all(|&b| b == b'\n')
            })
            .collect();
        for (id, text) in specials.iter() {
            if let Some(word) = words.get_mut(id as usize) {
                *word = [&[TokTrie::SPECIAL_TOKEN_MARKER], text.as_bytes()].concat();
            }
        }
        words.resize(size.max(ends[0] as usize + 1), Vec::new());
        let info = TokRxInfo::new(words.len() as u32, ends[0]);
        let trie = TokTrie::from(&info, &words).with_eos_tokens(&ends);
        let env = Arc::new(ApproximateTokEnv::new(trie));
        let mut factory = ParserFactory::new_simple(&(env as _)).map_err(invalid)?;
        factory.quiet().limits_mut().verbose_errors = false;
        Ok(Self {
            factory,
            specials,
            vocabulary: Arc::new(Vocabulary {
                size,
                eos,
                newlines,
            }),
        })
    }

    /// Compiles `grammar`. A schema or tool that cannot be enforced exactly is an error that
    /// names the construct.
    pub fn compile(&self, grammar: &Grammar) -> Result<Constraint> {
        let tools = matches!(grammar, Grammar::ToolCalls { .. });
        let start = match grammar {
            Grammar::ToolCalls {
                format,
                required: false,
                ..
            } => {
                let open = format.opening();
                let token = self.specials.iter().find(|(_, text)| *text == open);
                let token = token.filter(|_| !open.is_empty());
                Some(token.map(|(id, _)| id).ok_or_else(|| {
                    invalid(format_args!(
                        "{format:?} calls have no token of their own to start them, so they can \
                         only be required"
                    ))
                })?)
            }
            _ => None,
        };
        let grammar = match grammar {
            Grammar::JsonSchema(schema) => {
                TopLevelGrammar::from_tagged_str("json_schema", &json_schema(schema))
                    .map_err(invalid)?
            }
            Grammar::Regex(regex) => TopLevelGrammar::from_regex(regex),
            Grammar::Lark(lark) => TopLevelGrammar::from_lark(lark.clone()),
            Grammar::ToolCalls {
                format,
                tools,
                parallel,
                ..
            } => {
                TopLevelGrammar::from_lark(tool_grammar(*format, tools, *parallel, &self.specials)?)
            }
        };
        let mut matcher = Matcher::new(self.factory.create_parser(grammar));
        if let Some(error) = matcher.get_error() {
            return Err(stuck(error));
        }
        // A grammar that nothing fits, such as a schema that only refers to itself.
        if !matcher.is_stopped() {
            matcher.compute_mask().map_err(stuck)?;
        }
        Ok(Constraint {
            matcher,
            vocabulary: self.vocabulary.clone(),
            phase: start.map_or(Phase::Answer, Phase::Free),
            reasoning: None,
            tools,
            start,
        })
    }
}

/// The tokens that may come next, as bits by token id.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TokenMask {
    words: Vec<u32>,
    len: usize,
}

impl TokenMask {
    fn new(len: usize, fill: bool) -> Self {
        let mut mask = Self {
            words: vec![if fill { u32::MAX } else { 0 }; len.div_ceil(32)],
            len,
        };
        mask.trim();
        mask
    }

    /// Clears the bits past the last token.
    fn trim(&mut self) {
        if let (true, Some(last)) = (!self.len.is_multiple_of(32), self.words.last_mut()) {
            *last &= (1 << (self.len % 32)) - 1;
        }
    }

    /// Whether `token` may come next.
    pub fn allows(&self, token: u32) -> bool {
        let word = self.words.get(token as usize / 32);
        word.is_some_and(|w| w >> (token % 32) & 1 == 1)
    }

    fn set(&mut self, token: u32, allowed: bool) {
        if let Some(word) = self.words.get_mut(token as usize / 32) {
            let bit = 1 << (token % 32);
            *word = if allowed { *word | bit } else { *word & !bit };
        }
    }

    /// The bits, 32 tokens per word, the lowest bit first.
    pub fn words(&self) -> &[u32] {
        &self.words
    }

    /// The number of tokens.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether the mask covers no tokens at all.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Phase {
    /// Before the answer: `matched` tokens of the reasoning's opening marker were written.
    /// They may also be the start of the answer while `answer` holds.
    Start {
        matched: usize,
        answer: bool,
    },
    /// In the reasoning; the last tokens of it are those of the closing marker up to there.
    Reasoning,
    /// Any text, until this token starts the answer.
    Free(u32),
    /// Right after the reasoning: a line break may come before the answer.
    Lead,
    Answer,
}

#[derive(Debug, Clone)]
struct Reasoning {
    open: Vec<u32>,
    close: Vec<u32>,
    /// The last tokens, as many as the marker looked for has.
    tail: Vec<u32>,
}

impl Reasoning {
    /// Whether `token` completes the closing or the opening marker.
    fn ends(&mut self, token: u32, close: bool) -> bool {
        let marker = if close { &self.close } else { &self.open };
        self.tail.push(token);
        let extra = self.tail.len().saturating_sub(marker.len());
        self.tail.drain(..extra);
        let found = !marker.is_empty() && self.tail == *marker;
        if found {
            self.tail.clear();
        }
        found
    }
}

/// A compiled [`Grammar`] and how far an output has got in it. A clone goes on by itself.
///
/// [`crate::GenerateOptions::constraint`] applies one while generating. With a model loop of
/// your own, take a [`Constraint::mask`] before each token and pass the token to
/// [`Constraint::accept`], until [`Constraint::is_done`].
pub struct Constraint {
    matcher: Matcher,
    vocabulary: Arc<Vocabulary>,
    phase: Phase,
    reasoning: Option<Reasoning>,
    tools: bool,
    /// The token that starts the answer; the text before it is free.
    start: Option<u32>,
}

impl Clone for Constraint {
    fn clone(&self) -> Self {
        Self {
            matcher: self.matcher.deep_clone(),
            vocabulary: self.vocabulary.clone(),
            phase: self.phase,
            reasoning: self.reasoning.clone(),
            tools: self.tools,
            start: self.start,
        }
    }
}

impl std::fmt::Debug for Constraint {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Constraint")
            .field("phase", &self.phase)
            .field("done", &self.is_done())
            .finish_non_exhaustive()
    }
}

impl Constraint {
    /// Leaves the model's reasoning free: the grammar applies after it. `open` and `close`
    /// are the tokens of its markers; `inside` if the prompt has already opened it.
    /// Reasoning stays optional, unless `open` is empty. [`OutputFormat::free_reasoning`]
    /// knows a checkpoint's.
    pub fn after_reasoning(mut self, open: &[u32], close: &[u32], inside: bool) -> Self {
        if close.is_empty() {
            return self;
        }
        self.phase = match self.start {
            _ if inside || open.is_empty() => Phase::Reasoning,
            Some(start) => Phase::Free(start),
            None => Phase::Start {
                matched: 0,
                answer: true,
            },
        };
        self.reasoning = Some(Reasoning {
            open: open.to_vec(),
            close: close.to_vec(),
            tail: Vec::new(),
        });
        self
    }

    /// The tokens that may come next: at least one, the end-of-sequence tokens among them
    /// where the output may end.
    pub fn mask(&mut self) -> Result<TokenMask> {
        let size = self.vocabulary.size;
        let mut mask = match self.phase {
            Phase::Reasoning => {
                let mut mask = TokenMask::new(size, true);
                for &eos in &self.vocabulary.eos {
                    mask.set(eos, false);
                }
                return Ok(mask);
            }
            Phase::Free(_) => return Ok(TokenMask::new(size, true)),
            Phase::Start { answer: false, .. } => TokenMask::new(size, false),
            _ => {
                let bits = self.matcher.compute_mask().map_err(stuck)?;
                let mut words = bits.as_slice().to_vec();
                words.resize(size.div_ceil(32), 0);
                let mut mask = TokenMask { words, len: size };
                mask.trim();
                mask
            }
        };
        match (self.phase, &self.reasoning) {
            (Phase::Start { matched, .. }, Some(r)) => mask.set(r.open[matched], true),
            (Phase::Lead, _) => {
                for &id in &self.vocabulary.newlines {
                    mask.set(id, true);
                }
            }
            _ => {}
        }
        Ok(mask)
    }

    /// Goes on after `token`. An error if the mask does not allow it.
    pub fn accept(&mut self, token: u32) -> Result<()> {
        match (self.phase, &mut self.reasoning) {
            (Phase::Reasoning, Some(r)) => {
                if r.ends(token, true) {
                    self.phase = self.start.map_or(Phase::Lead, Phase::Free);
                }
                Ok(())
            }
            (Phase::Free(start), reasoning) if start != token => {
                if reasoning.as_mut().is_some_and(|r| r.ends(token, false)) {
                    self.phase = Phase::Reasoning;
                }
                Ok(())
            }
            (Phase::Start { matched, answer }, Some(r)) => {
                let answer = answer
                    && self
                        .matcher
                        .try_consume_tokens(&[token])
                        .is_ok_and(|n| n == 1);
                if r.open[matched] != token {
                    self.phase = Phase::Answer;
                    return if answer { Ok(()) } else { Err(refused(token)) };
                }
                let matched = matched + 1;
                self.phase = if matched == r.open.len() {
                    self.matcher.reset().map_err(invalid)?;
                    Phase::Reasoning
                } else {
                    Phase::Start { matched, answer }
                };
                Ok(())
            }
            (phase, _) => {
                self.phase = Phase::Answer;
                match self.matcher.try_consume_tokens(&[token]).map_err(stuck)? {
                    1 => Ok(()),
                    _ if phase == Phase::Lead && self.vocabulary.newlines.contains(&token) => {
                        Ok(())
                    }
                    _ => Err(refused(token)),
                }
            }
        }
    }

    /// The [mask](Self::mask) over the logits of `vocab` tokens; `None` if any may come next.
    pub(crate) fn allowed(&mut self, vocab: usize) -> Result<Option<Vec<bool>>> {
        if matches!(self.phase, Phase::Free(_)) {
            return Ok(None);
        }
        let mask = self.mask()?;
        let mut allowed = vec![false; vocab];
        for (some, &word) in allowed.chunks_mut(32).zip(mask.words()) {
            if word != 0 {
                let bits = some.iter_mut().enumerate();
                bits.for_each(|(i, a)| *a = word >> i & 1 == 1);
            }
        }
        match allowed.contains(&true) {
            true => Ok(Some(allowed)),
            false => Err(invalid("the model has no token to go on with")),
        }
    }

    /// Whether the grammar is [`Grammar::ToolCalls`].
    pub(crate) fn calls_tools(&self) -> bool {
        self.tools
    }

    /// Whether the output is complete and nothing may follow.
    pub fn is_done(&self) -> bool {
        self.phase == Phase::Answer && self.matcher.is_stopped()
    }
}

/// Why the grammar cannot go on: llguidance's reason, in words where it is a name.
fn stuck(error: impl std::fmt::Display) -> Error {
    let error = error.to_string();
    let reason = error.lines().next().unwrap_or_default();
    match reason.starts_with("NoExtension") {
        true => invalid("no token of the vocabulary fits the grammar here"),
        false => invalid(reason),
    }
}

fn refused(token: u32) -> Error {
    invalid(format_args!("token {token} is not allowed here"))
}
