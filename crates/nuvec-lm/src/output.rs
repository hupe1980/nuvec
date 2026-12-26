//! What a chat model writes, taken apart while it streams: reasoning, text and tool calls.
//!
//! Each checkpoint family has its own markers. [`OutputFormat::detect`] reads them off the
//! chat template and the vocabulary, as mlx-lm does, and [`OutputParser`] turns the decoded
//! text into [`OutputEvent`]s. The events do not depend on where the text was split. Markers
//! are recognized by their tokens: a model that quotes `<tool_call>` in prose starts no call.
//!
//! ```
//! use nuvec_io::json;
//! use nuvec_lm::FinishReason;
//! use nuvec_lm::output::{OutputEvent, OutputFormat, OutputParser, Specials, ToolFormat};
//!
//! # fn main() -> nuvec::Result<()> {
//! let format = OutputFormat {
//!     reasoning: Some(("<think>", "</think>")),
//!     tools: Some(ToolFormat::Json),
//! };
//! let tools = json::parse(br#"[{"name": "ls", "parameters": {}}]"#)?;
//! let mut parser = OutputParser::new(format, Specials::default(), tools.as_array().unwrap());
//! let text = "<think>list</think><tool_call>{\"name\": \"ls\", \"arguments\": {}}</tool_call>";
//! let mut events = parser.push(0, text, 0);
//! events.extend(parser.finish(&FinishReason::EndOfSequence));
//! assert_eq!(events[0], OutputEvent::Reasoning("list".into()));
//! # Ok(())
//! # }
//! ```

use std::sync::Arc;

use nuvec_io::json::Json;

use crate::{FinishReason, Tokenizer};

mod calls;
#[cfg(feature = "constrain")]
mod grammar;
mod markers;
mod values;

use calls::{Call, Calls, Scan, Step, Value, json_value};
#[cfg(feature = "constrain")]
pub(crate) use grammar::{json_schema, tool_grammar};
use markers::HoldBack;
pub use markers::Specials;
use values::Tools;

const THINK: (&str, &str) = ("<think>", "</think>");
const XTML_THINK: (&str, &str) = ("<|open|>think<|sep|>", "<|close|>think<|sep|>");
/// Kimi K3's frame around an answer, which is not part of it.
const XTML_FRAME: [&str; 3] = [
    "<|open|>response<|sep|>",
    "<|close|>response<|sep|>",
    "<|close|>message<|sep|>",
];
const CHANNEL: &str = "<|channel|>";
const MESSAGE: &str = "<|message|>";
/// gpt-oss's markers between messages; the first two begin a header.
const FRAME: [&str; 5] = [CHANNEL, "<|start|>", "<|end|>", "<|return|>", "<|call|>"];

/// How a family writes tool calls.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ToolFormat {
    /// `<tool_call>{"name": …, "arguments": …}</tool_call>`: Qwen 2.5 and 3, Hermes.
    Json,
    /// `<tool_call><function=name><parameter=key>…`: Qwen3-Coder, Qwen 3.5 and later.
    QwenXml,
    /// `<tool_call>name<arg_key>…</arg_key><arg_value>…`: GLM 4.5 and later, Laguna.
    Glm,
    /// `<longcat_tool_call>name<longcat_arg_key>…`: LongCat.
    LongCat,
    /// `[TOOL_CALLS]name[ARGS]{…}` or `[TOOL_CALLS][{…}]`: Mistral.
    Mistral,
    /// `<|tool_call>call:name{key:<|"|>text<|"|>}<tool_call|>`: Gemma 4.
    Gemma4,
    /// `<start_function_call>call:name{key:<escape>text<escape>}`: FunctionGemma.
    FunctionGemma,
    /// `<|tool_calls_section_begin|><|tool_call_begin|>functions.name:0…`: Kimi K2.
    KimiK2,
    /// `<|open|>tools<|sep|><|open|>call tool="name"…`: Kimi K3.
    KimiK3,
    /// `<minimax:tool_call><invoke name="name">…`: MiniMax M2.
    MiniMax,
    /// `<function name="name"><param name="key">…`: MiniCPM 5.
    MiniCpm,
    /// `<atem:function_calls><atem:invoke name="name">…`: Muse Spark.
    MuseSpark,
    /// `<|tool_call_start|>[name(key="text")]<|tool_call_end|>`: LFM2.
    Pythonic,
    /// `<|channel|>commentary to=functions.name<|message|>{…}`: gpt-oss, whose channels
    /// carry the reasoning too.
    GptOss,
}

impl ToolFormat {
    /// The format by mlx-lm's name for it (`tool_parser_type` in `tokenizer_config.json`).
    pub fn from_name(name: &str) -> Option<Self> {
        Some(match name {
            "json_tools" => Self::Json,
            "qwen3_coder" => Self::QwenXml,
            "glm47" | "laguna" => Self::Glm,
            "longcat" => Self::LongCat,
            "mistral" => Self::Mistral,
            "gemma4" => Self::Gemma4,
            "function_gemma" => Self::FunctionGemma,
            "kimi_k2" => Self::KimiK2,
            "kimi_k3" => Self::KimiK3,
            "minimax_m2" => Self::MiniMax,
            "minicpm5" => Self::MiniCpm,
            "muse_spark" => Self::MuseSpark,
            "pythonic" => Self::Pythonic,
            _ => return None,
        })
    }

    /// The format a chat template writes, by mlx-lm's rules.
    fn of_template(template: &str) -> Option<Self> {
        let has = |s: &str| template.contains(s);
        Some(if has("<minimax:tool_call>") {
            Self::MiniMax
        } else if has("<|tool_call>") && has("<tool_call|>") {
            Self::Gemma4
        } else if has("<start_function_call>") {
            Self::FunctionGemma
        } else if has("<longcat_tool_call>") {
            Self::LongCat
        } else if has("<arg_key>") {
            Self::Glm
        } else if has("<|tool_list_start|>") || has("<|tool_call_start|>") {
            Self::Pythonic
        } else if has("<tool_call>\\n<function=") || has("<tool_call>\n<function=") {
            Self::QwenXml
        } else if has("<|tool_calls_section_begin|>") {
            Self::KimiK2
        } else if has("<function name=\"") && has("<param name=\"") {
            Self::MiniCpm
        } else if has("[TOOL_CALLS]") {
            Self::Mistral
        } else if has("<atem:function_calls>") {
            Self::MuseSpark
        } else if has("<tool_call>") && has("tool_call.name") {
            Self::Json
        } else if has(CHANNEL) && has(MESSAGE) {
            Self::GptOss
        } else {
            return None;
        })
    }
}

/// The markers of a checkpoint's output.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct OutputFormat {
    /// The markers around reasoning.
    pub reasoning: Option<(&'static str, &'static str)>,
    /// How tool calls are written.
    pub tools: Option<ToolFormat>,
}

impl OutputFormat {
    /// The format of a checkpoint with the chat template `template`, by mlx-lm's rules: tool
    /// calls by the template, else by the vocabulary; reasoning by the vocabulary.
    pub fn detect(template: Option<&str>, tokenizer: &Tokenizer) -> Self {
        let has = |tokens: &[&str]| tokens.iter().all(|t| tokenizer.token_id(t).is_some());
        let xtml = has(&["<|open|>", "<|close|>", "<|sep|>", "<|end_of_msg|>"]);
        let tools = template.and_then(ToolFormat::of_template).or_else(|| {
            if xtml {
                Some(ToolFormat::KimiK3)
            } else if has(&["<|tool_call_start|>", "<|tool_call_end|>"]) {
                Some(ToolFormat::Pythonic)
            } else {
                None
            }
        });
        let reasoning = [
            THINK,
            ("<longcat_think>", "</longcat_think>"),
            ("<|think:start|>", "<|think:end|>"),
        ]
        .into_iter()
        .find(|(open, close)| has(&[open, close]))
        .or_else(|| {
            has(&["<|channel>", "<channel|>"]).then_some(("<|channel>thought", "<channel|>"))
        })
        .or_else(|| xtml.then_some(XTML_THINK));
        Self { reasoning, tools }
    }

    /// `constraint`, a new one, applied after the reasoning in an answer to the prompt `ids`.
    #[cfg(feature = "constrain")]
    pub fn free_reasoning(
        &self,
        constraint: crate::Constraint,
        ids: &[u32],
        tokenizer: &Tokenizer,
    ) -> crate::Constraint {
        let tokens = |marker: &str| tokenizer.encode_text(marker);
        if self.tools == Some(ToolFormat::GptOss) {
            // Calls follow the reasoning in a message of their own, other answers in the
            // channel `final`.
            return match constraint.calls_tools() {
                true => constraint.after_reasoning(
                    &tokens("<|channel|>analysis"),
                    &tokens("<|end|><|start|>assistant"),
                    false,
                ),
                false => {
                    constraint.after_reasoning(&[], &tokens("<|channel|>final<|message|>"), true)
                }
            };
        }
        match self.reasoning {
            Some((open, close)) => constraint.after_reasoning(
                &tokens(open),
                &tokens(close),
                self.starts_in_reasoning(ids, tokenizer),
            ),
            None => constraint,
        }
    }

    /// Whether the prompt `ids` ends inside a reasoning block that it opened, as templates do
    /// that switch thinking on.
    pub fn starts_in_reasoning(&self, ids: &[u32], tokenizer: &Tokenizer) -> bool {
        let Some((open, close)) = self.reasoning else {
            return false;
        };
        let last = |marker: &str| {
            let marker = tokenizer.encode_text(marker);
            ids.windows(marker.len().max(1)).rposition(|w| w == marker)
        };
        last(open) > last(close)
    }
}

/// A part of the output. The parts of one kind follow each other; adjacent ones belong
/// together.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum OutputEvent {
    /// Text of the answer.
    Text(String),
    /// Text of the model's reasoning.
    Reasoning(String),
    /// A tool call begins.
    CallStart {
        /// Counts the calls of an output from 0.
        index: usize,
        /// The model's own id for the call, if its format writes one before the arguments.
        id: Option<String>,
        /// The tool; the model may name one that does not exist.
        name: String,
    },
    /// The next piece of a call's arguments.
    CallArguments {
        /// The call.
        index: usize,
        /// JSON text, to be appended to the pieces before it.
        json: String,
    },
    /// A tool call is over.
    CallEnd {
        /// The call.
        index: usize,
        /// All of it; its arguments are the pieces together.
        call: ToolCall,
    },
}

/// A collected tool call.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ToolCall {
    /// The model's own id for the call, if its format has one.
    pub id: Option<String>,
    /// The tool.
    pub name: String,
    /// Its arguments as JSON text.
    pub arguments: String,
    /// The call is complete and its arguments are a JSON object. Not checked against the
    /// tool's schema.
    pub valid: bool,
}

/// A whole output, collected from its events.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Output {
    /// The answer.
    pub text: String,
    /// The reasoning before it.
    pub reasoning: String,
    /// The tool calls in order.
    pub calls: Vec<ToolCall>,
}

impl Output {
    /// Adds an event.
    pub fn push(&mut self, event: OutputEvent) {
        match event {
            OutputEvent::Text(s) => self.text.push_str(&s),
            OutputEvent::Reasoning(s) => self.reasoning.push_str(&s),
            OutputEvent::CallStart { .. } | OutputEvent::CallArguments { .. } => {}
            OutputEvent::CallEnd { call, .. } => self.calls.push(call),
        }
    }

    /// The assistant's message, to continue the conversation with: `content`, and
    /// `reasoning_content` and `tool_calls` if there are any.
    pub fn message(&self) -> Json {
        let string = |s: &str| Json::Str(s.into());
        let mut message = vec![
            ("role".into(), string("assistant")),
            ("content".into(), string(&self.text)),
        ];
        if !self.reasoning.is_empty() {
            message.push(("reasoning_content".into(), string(&self.reasoning)));
        }
        let calls = self.calls.iter().map(|call| {
            let mut fields = vec![("type".into(), string("function"))];
            fields.extend(call.id.iter().map(|id| ("id".into(), string(id))));
            // Templates iterate over the arguments; broken ones stay text.
            let arguments = nuvec_io::json::parse(call.arguments.as_bytes())
                .unwrap_or_else(|_| string(&call.arguments));
            let function = vec![
                ("name".into(), string(&call.name)),
                ("arguments".into(), arguments),
            ];
            fields.push(("function".into(), Json::Object(function)));
            Json::Object(fields)
        });
        if !self.calls.is_empty() {
            message.push(("tool_calls".into(), Json::Array(calls.collect())));
        }
        Json::Object(message)
    }
}

impl Extend<OutputEvent> for Output {
    fn extend<T: IntoIterator<Item = OutputEvent>>(&mut self, events: T) {
        events.into_iter().for_each(|e| self.push(e));
    }
}

#[derive(Debug)]
enum Mode {
    Text,
    Reasoning,
    Calls(Box<Calls>),
    /// gpt-oss: in a message's header, and in the arguments of a call.
    Header,
    Arguments(Box<(Call, Scan, bool)>),
}

/// Takes one output apart ([module documentation](self)).
#[derive(Debug)]
pub struct OutputParser {
    format: OutputFormat,
    tools: Tools,
    pending: HoldBack,
    mode: Mode,
    /// Line breaks next to a marker are not part of the text.
    skip_lines: bool,
    /// Something other than white space was written.
    begun: bool,
    /// The next call's index.
    next: usize,
}

impl OutputParser {
    /// A parser for one output. `tools` are the request's tool definitions as the chat
    /// template gets them; their schemas give arguments written as plain text a type.
    pub fn new(format: OutputFormat, specials: impl Into<Arc<Specials>>, tools: &[Json]) -> Self {
        Self {
            format,
            tools: Tools::new(tools),
            pending: HoldBack::new(specials.into()),
            mode: Mode::Text,
            skip_lines: false,
            begun: false,
            next: 0,
        }
    }

    /// Starts inside the reasoning block that the prompt opened
    /// ([`OutputFormat::starts_in_reasoning`]).
    pub fn in_reasoning(mut self, yes: bool) -> Self {
        if yes {
            self.mode = Mode::Reasoning;
            self.skip_lines = true;
            self.begun = true;
        }
        self
    }

    /// The events of the next token `id` and the `text` it made visible. `held`: the bytes
    /// the text decoder still holds back ([`crate::TextStream::held`]), 0 without stop
    /// strings.
    pub fn push(&mut self, id: u32, text: &str, held: usize) -> Vec<OutputEvent> {
        self.pending.push(id, text, held);
        let mut out = Vec::new();
        while self.step(&mut out) {}
        out
    }

    /// The events of the text still waiting. A call that is not complete ends as not valid.
    pub fn finish(&mut self, reason: &FinishReason) -> Vec<OutputEvent> {
        let mut out = Vec::new();
        let stopped = matches!(reason, FinishReason::EndOfSequence | FinishReason::Stop(_));
        match std::mem::replace(&mut self.mode, Mode::Text) {
            Mode::Text => {}
            Mode::Reasoning => {
                self.lines();
                let rest = self.pending.as_str().trim_end_matches('\n').to_owned();
                push_text(&mut out, OutputEvent::Reasoning, rest);
                self.pending.skip(self.pending.as_str().len());
            }
            Mode::Header => self.pending.skip(self.pending.as_str().len()),
            Mode::Arguments(state) => {
                let (call, _, ended) = *state;
                call.end(ended, &mut self.next, &mut out);
                self.pending.skip(self.pending.as_str().len());
            }
            Mode::Calls(mut calls) => {
                let step = calls.finish(
                    stopped,
                    &mut self.pending,
                    &self.tools,
                    &mut self.next,
                    &mut out,
                );
                if step == Step::Text {
                    push_text(&mut out, OutputEvent::Text, std::mem::take(&mut calls.raw));
                }
            }
        }
        self.lines();
        let rest = self.pending.as_str().to_owned();
        self.pending.skip(rest.len());
        push_text(&mut out, OutputEvent::Text, rest);
        out
    }

    /// Drops the line breaks next to a marker.
    fn lines(&mut self) {
        if self.skip_lines {
            self.pending.trim(|c| c == '\n');
            self.skip_lines = self.pending.is_empty();
        }
    }

    /// Reads up to the next change of mode; false when it needs more text.
    fn step(&mut self, out: &mut Vec<OutputEvent>) -> bool {
        let channels = self.format.tools == Some(ToolFormat::GptOss);
        match &mut self.mode {
            Mode::Header => {
                let Some((at, _)) = self.pending.find(0, &[MESSAGE]) else {
                    return false;
                };
                let head = self.pending.take(at).to_owned();
                self.pending.skip(MESSAGE.len());
                self.mode = message(&head);
                true
            }
            Mode::Arguments(state) => {
                let (call, scan, ended) = &mut **state;
                if *ended {
                    // Nothing follows the arguments but the end of the message.
                    let end = self.pending.find(0, &FRAME).map(|(at, _)| at);
                    let n = end.unwrap_or_else(|| self.pending.safe(&FRAME));
                    self.pending.skip(n);
                    if end.is_none() {
                        return false;
                    }
                } else {
                    let mut args = String::new();
                    let value = json_value(&mut self.pending, scan, &FRAME, &mut args);
                    call.extend(&args);
                    *ended = value == Value::Ended;
                    if value != Value::Cut {
                        call.send(&mut self.next, out);
                        return *ended;
                    }
                }
                if let Mode::Arguments(state) = std::mem::replace(&mut self.mode, Mode::Text) {
                    let (call, _, ended) = *state;
                    call.end(ended, &mut self.next, out);
                }
                true
            }
            Mode::Calls(calls) => {
                match calls.step(&mut self.pending, &self.tools, &mut self.next, out) {
                    Step::More => return false,
                    Step::Again => return true,
                    Step::Done => self.skip_lines = true,
                    Step::Text => {
                        push_text(out, OutputEvent::Text, std::mem::take(&mut calls.raw));
                    }
                }
                self.mode = Mode::Text;
                true
            }
            Mode::Reasoning => {
                self.lines();
                let markers = if channels {
                    FRAME.to_vec()
                } else {
                    let close = self.format.reasoning.map_or(THINK.1, |(_, close)| close);
                    let mut markers = vec![close];
                    markers.extend(self.call_marker());
                    markers
                };
                let found = self.pending.find(0, &markers);
                let n = found.map_or_else(|| self.pending.safe(&markers), |(at, _)| at);
                let keep = self.pending.as_str()[..n].trim_end_matches('\n').len();
                push_text(
                    out,
                    OutputEvent::Reasoning,
                    self.pending.take(keep).to_owned(),
                );
                let Some((at, i)) = found else { return false };
                self.pending.skip(at - keep);
                self.enter(markers[i]);
                true
            }
            Mode::Text => {
                self.lines();
                let mut markers = Vec::new();
                if channels {
                    markers.extend(FRAME);
                } else {
                    if let Some((open, close)) = self.format.reasoning {
                        markers.push(close);
                        // Spelled out in the middle of an answer, it is text.
                        if !self.begun || self.pending.gated(open) {
                            markers.push(open);
                        }
                    }
                    markers.extend(self.call_marker());
                    if self.format.tools == Some(ToolFormat::KimiK3) {
                        markers.extend(XTML_FRAME);
                    }
                    if self.format.tools == Some(ToolFormat::QwenXml) {
                        markers.push(FUNCTION);
                    }
                }
                let found = self.pending.find(0, &markers);
                let n = found.map_or_else(|| self.pending.safe(&markers), |(at, _)| at);
                let text = self.pending.take(n).to_owned();
                let begins = !self.begun && !text.trim().is_empty();
                self.begun |= begins;
                push_text(out, OutputEvent::Text, text);
                let Some((_, i)) = found else { return false };
                let opens = self
                    .format
                    .reasoning
                    .is_some_and(|(open, _)| open == markers[i]);
                if begins && opens && !self.pending.gated(markers[i]) {
                    // Text came first: the marker is text too.
                    return true;
                }
                if markers[i] == FUNCTION {
                    return self.function(out);
                }
                self.enter(markers[i]);
                true
            }
        }
    }

    fn call_marker(&self) -> Option<&'static str> {
        Some(self.format.tools?.layout()?.open)
    }

    /// Goes on after the `marker` at the front of the pending text.
    fn enter(&mut self, marker: &'static str) {
        self.pending.skip(marker.len());
        self.begun = true;
        self.skip_lines = !FRAME.contains(&marker);
        self.mode = if FRAME[..2].contains(&marker) {
            Mode::Header
        } else if self.call_marker() == Some(marker) {
            let layout = self.format.tools.and_then(ToolFormat::layout);
            layout.map_or(Mode::Text, |l| Mode::Calls(Box::new(Calls::new(l, true))))
        } else if self
            .format
            .reasoning
            .is_some_and(|(open, _)| open == marker)
        {
            Mode::Reasoning
        } else {
            Mode::Text
        };
    }

    /// Qwen's models sometimes leave out `<tool_call>`: `<function=name>` begins a call if
    /// the tool exists.
    fn function(&mut self, out: &mut Vec<OutputEvent>) -> bool {
        let rest = &self.pending.as_str()[FUNCTION.len()..];
        let name = rest.split(['>', '\n']).next().unwrap_or("");
        if rest.len() == name.len() && name.len() <= 256 {
            return false;
        }
        if rest[name.len()..].starts_with('>') && self.tools.declares(name.trim()) {
            if let Some(layout) = ToolFormat::QwenXml.layout() {
                self.mode = Mode::Calls(Box::new(Calls::new(layout, false)));
            }
        } else {
            let text = self.pending.take(FUNCTION.len()).to_owned();
            push_text(out, OutputEvent::Text, text);
        }
        true
    }
}

const FUNCTION: &str = "<function=";

/// What a gpt-oss message with the header `head` holds.
fn message(head: &str) -> Mode {
    let channel = head.rsplit(CHANNEL).next().unwrap_or(head).trim_start();
    if let Some((_, to)) = head.split_once("to=") {
        let to = to
            .split(|c: char| c.is_whitespace() || c == '<')
            .next()
            .unwrap_or("");
        let name = to.strip_prefix("functions.").unwrap_or(to);
        if !name.is_empty() {
            return Mode::Arguments(Box::new((
                Call::named(name.to_owned()),
                Scan::default(),
                false,
            )));
        }
    }
    if channel.starts_with("analysis") {
        Mode::Reasoning
    } else {
        Mode::Text
    }
}

fn push_text(out: &mut Vec<OutputEvent>, event: fn(String) -> OutputEvent, text: String) {
    if !text.is_empty() {
        out.push(event(text));
    }
}
