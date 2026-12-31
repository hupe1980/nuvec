//! Tool calls inside their markers. Every format is one of four shapes:
//! - a JSON object with the name and the arguments;
//! - a header with the name, then the arguments as a JSON value;
//! - the name and one tag pair per parameter;
//! - a whole call read once it is complete.

use nuvec_io::json::{self, Json, quote};

use super::markers::HoldBack;
use super::values::{Cursor, Tools, Type, Undeclared, coerce, is_object, literal};
use super::{OutputEvent, ToolCall, ToolFormat};

/// The longest function or parameter name; longer text is not a call.
const MAX_NAME: usize = 256;

/// How a format writes calls.
#[derive(Debug)]
pub(super) struct Layout {
    /// Starts the calls.
    pub(super) open: &'static str,
    /// Ends them; empty if only the end of the output does.
    pub(super) close: &'static str,
    pub(super) shape: Shape,
}

/// Reads a whole section: each call's name and its arguments as JSON.
type ReadCalls = fn(&str) -> Option<Vec<(String, String)>>;

#[derive(Debug, Clone, Copy)]
pub(super) enum Shape {
    Json,
    Header(&'static Header),
    Tagged(&'static Tags),
    Whole(ReadCalls),
}

#[derive(Debug)]
pub(super) struct Header {
    /// Starts one call (empty: the section's marker does).
    pub(super) open: &'static str,
    /// Between the name and the arguments.
    pub(super) args: &'static str,
    /// Ends one call (empty: the end of the JSON value does).
    pub(super) close: &'static str,
}

/// How a tag names its function or parameter.
#[derive(Debug, Clone, Copy)]
pub(super) enum Name {
    /// `<tag=name>` or `<tag="name">`.
    Bare,
    /// `<tag … name="…">`, by the attribute's name.
    Attribute(&'static str),
}

/// What of a value's surrounding white space belongs to the format.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Trim {
    None,
    /// One line break on each side.
    Line,
    All,
}

impl Trim {
    /// `value` without the white space at its end that belongs to the format.
    fn end(self, value: &str) -> &str {
        match self {
            Self::None => value,
            Self::Line => value.strip_suffix('\n').unwrap_or(value),
            Self::All => value.trim_end(),
        }
    }
}

#[derive(Debug)]
pub(super) struct Tags {
    /// Opens a function; empty if the section's marker already did.
    pub(super) call: &'static str,
    /// Ends the head of a function's tag; empty: the name runs to the first parameter.
    pub(super) call_end: &'static str,
    pub(super) call_name: Name,
    /// Closes a function; empty: the section's end does.
    pub(super) call_close: &'static str,
    pub(super) param: &'static str,
    pub(super) param_end: &'static str,
    pub(super) param_name: Name,
    /// Between a parameter's name and its value.
    pub(super) value: &'static str,
    pub(super) param_close: &'static str,
    /// Arguments as one JSON object instead of parameters: its opening tag and its end.
    pub(super) object: Option<(&'static str, &'static str)>,
    pub(super) trim: Trim,
    pub(super) undeclared: Undeclared,
}

const QWEN: Tags = Tags {
    call: "<function=",
    call_end: ">",
    call_name: Name::Bare,
    call_close: "</function>",
    param: "<parameter=",
    param_end: ">",
    param_name: Name::Bare,
    value: "",
    param_close: "</parameter>",
    object: None,
    trim: Trim::Line,
    undeclared: Undeclared::Container,
};
const GLM: Tags = Tags {
    call: "",
    call_end: "",
    call_close: "",
    param: "<arg_key>",
    param_end: "</arg_key>",
    value: "<arg_value>",
    param_close: "</arg_value>",
    trim: Trim::All,
    undeclared: Undeclared::Literal,
    ..QWEN
};
const LONGCAT: Tags = Tags {
    param: "<longcat_arg_key>",
    param_end: "</longcat_arg_key>",
    value: "<longcat_arg_value>",
    param_close: "</longcat_arg_value>",
    ..GLM
};
const MINIMAX: Tags = Tags {
    call: "<invoke name=",
    call_close: "</invoke>",
    param: "<parameter name=",
    trim: Trim::All,
    undeclared: Undeclared::Text,
    ..QWEN
};
const MINICPM: Tags = Tags {
    call: "",
    param: "<param name=",
    param_close: "</param>",
    ..MINIMAX
};
const MUSE: Tags = Tags {
    call: "<atem:invoke",
    call_name: Name::Attribute("name"),
    call_close: "</atem:invoke>",
    param: "<atem:parameter",
    param_name: Name::Attribute("name"),
    param_close: "</atem:parameter>",
    trim: Trim::All,
    undeclared: Undeclared::Literal,
    ..QWEN
};
const KIMI_K3: Tags = Tags {
    call: "<|open|>call",
    call_end: "<|sep|>",
    call_name: Name::Attribute("tool"),
    call_close: "<|close|>call<|sep|>",
    param: "<|open|>argument",
    param_end: "<|sep|>",
    param_name: Name::Attribute("key"),
    param_close: "<|close|>argument<|sep|>",
    object: Some(("<|open|>json", "<|close|>json<|sep|>")),
    trim: Trim::None,
    undeclared: Undeclared::Literal,
    ..QWEN
};

impl ToolFormat {
    /// The marker that starts calls, as the parser looks for it; empty for gpt-oss.
    #[cfg(feature = "constrain")]
    pub(crate) fn opening(self) -> &'static str {
        self.layout().map_or("", |l| l.open)
    }

    /// The markers and the shape; `None` for gpt-oss, whose channels [`super`] reads.
    pub(super) fn layout(self) -> Option<Layout> {
        let layout = |open, close, shape| Some(Layout { open, close, shape });
        match self {
            Self::Json => layout("<tool_call>", "</tool_call>", Shape::Json),
            Self::QwenXml => layout("<tool_call>", "</tool_call>", Shape::Tagged(&QWEN)),
            Self::Glm => layout("<tool_call>", "</tool_call>", Shape::Tagged(&GLM)),
            Self::LongCat => layout(
                "<longcat_tool_call>",
                "</longcat_tool_call>",
                Shape::Tagged(&LONGCAT),
            ),
            Self::MiniMax => layout(
                "<minimax:tool_call>",
                "</minimax:tool_call>",
                Shape::Tagged(&MINIMAX),
            ),
            Self::MiniCpm => layout("<function name=", "</function>", Shape::Tagged(&MINICPM)),
            Self::MuseSpark => layout(
                "<atem:function_calls>",
                "</atem:function_calls>",
                Shape::Tagged(&MUSE),
            ),
            Self::KimiK3 => layout(
                "<|open|>tools<|sep|>",
                "<|close|>tools<|sep|>",
                Shape::Tagged(&KIMI_K3),
            ),
            Self::KimiK2 => layout(
                "<|tool_calls_section_begin|>",
                "<|tool_calls_section_end|>",
                Shape::Header(&Header {
                    open: "<|tool_call_begin|>",
                    args: "<|tool_call_argument_begin|>",
                    close: "<|tool_call_end|>",
                }),
            ),
            Self::Mistral => layout(
                "[TOOL_CALLS]",
                "",
                Shape::Header(&Header {
                    open: "",
                    args: "[ARGS]",
                    close: "",
                }),
            ),
            Self::Gemma4 => layout("<|tool_call>", "<tool_call|>", Shape::Whole(gemma4)),
            Self::FunctionGemma => layout(
                "<start_function_call>",
                "<end_function_call>",
                Shape::Whole(function_gemma),
            ),
            Self::Pythonic => layout(
                "<|tool_call_start|>",
                "<|tool_call_end|>",
                Shape::Whole(pythonic),
            ),
            Self::GptOss => None,
        }
    }
}

/// A call while it is read.
#[derive(Debug, Default)]
pub(super) struct Call {
    name: Option<String>,
    id: Option<String>,
    /// The arguments so far, as JSON.
    args: String,
    index: usize,
    /// Bytes of `args` sent.
    sent: usize,
    started: bool,
}

impl Call {
    pub(super) fn named(name: String) -> Self {
        Self {
            name: Some(name),
            ..Self::default()
        }
    }

    /// Adds to the arguments.
    pub(super) fn extend(&mut self, json: &str) {
        self.args.push_str(json);
    }

    /// Announces the call once its name is known and sends the new part of its arguments.
    pub(super) fn send(&mut self, next: &mut usize, out: &mut Vec<OutputEvent>) {
        let Some(name) = &self.name else { return };
        if !self.started {
            self.started = true;
            self.index = *next;
            *next += 1;
            out.push(OutputEvent::CallStart {
                index: self.index,
                id: self.id.clone(),
                name: name.clone(),
            });
        }
        if self.args.len() > self.sent {
            out.push(OutputEvent::CallArguments {
                index: self.index,
                json: self.args[self.sent..].to_owned(),
            });
            self.sent = self.args.len();
        }
    }

    /// Ends the call; `complete` if nothing of it is missing.
    pub(super) fn end(mut self, complete: bool, next: &mut usize, out: &mut Vec<OutputEvent>) {
        if complete && self.args.trim().is_empty() {
            self.args = "{}".into();
        }
        self.send(next, out);
        out.push(OutputEvent::CallEnd {
            index: self.index,
            call: ToolCall {
                id: self.id,
                name: self.name.unwrap_or_default(),
                valid: complete && is_object(&self.args),
                arguments: self.args,
            },
        });
    }
}

/// Finds where a JSON value ends without parsing it.
#[derive(Debug, Default)]
pub(super) struct Scan {
    kind: Option<Kind>,
    depth: usize,
    string: bool,
    escaped: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Container,
    Scalar,
}

impl Scan {
    /// How many bytes of `text` belong to the value, and whether it ends there. A `<` outside
    /// a string is no JSON: the scan stops before it, for the caller to compare with its
    /// markers.
    pub(super) fn run(&mut self, text: &str) -> (usize, bool) {
        for (i, b) in text.bytes().enumerate() {
            if self.string {
                match b {
                    _ if self.escaped => self.escaped = false,
                    b'\\' => self.escaped = true,
                    b'"' => {
                        self.string = false;
                        if self.depth == 0 {
                            return (i + 1, true);
                        }
                    }
                    _ => {}
                }
                continue;
            }
            match b {
                b'<' => return (i, false),
                b'"' => {
                    self.string = true;
                    self.kind.get_or_insert(Kind::Container);
                }
                b'{' | b'[' => {
                    self.depth += 1;
                    self.kind.get_or_insert(Kind::Container);
                }
                b'}' | b']' | b',' if self.depth == 0 => return (i, true),
                b'}' | b']' => {
                    self.depth -= 1;
                    if self.depth == 0 {
                        return (i + 1, true);
                    }
                }
                _ if b.is_ascii_whitespace() => {
                    if self.depth == 0 && self.kind == Some(Kind::Scalar) {
                        return (i, true);
                    }
                }
                _ => {
                    self.kind.get_or_insert(Kind::Scalar);
                }
            }
        }
        (text.len(), false)
    }
}

/// How reading a value went.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Value {
    /// Text is missing.
    More,
    /// It is complete.
    Ended,
    /// A closing marker came first; it is still pending.
    Cut,
}

/// Moves the JSON value at the front of `hb` to `into`. `closes`: the markers that end it
/// early.
pub(super) fn json_value(
    hb: &mut HoldBack,
    scan: &mut Scan,
    closes: &[&'static str],
    into: &mut String,
) -> Value {
    loop {
        // A produced marker ends the value even inside an unfinished string.
        let mut hard = None;
        for &close in closes {
            if !close.is_empty() && hb.gated(close) {
                let at = hb.find(0, &[close]).map(|(at, _)| at);
                hard = [hard, at].into_iter().flatten().min();
            }
        }
        let limit = hard.unwrap_or(hb.as_str().len());
        let (n, ended) = scan.run(&hb.as_str()[..limit]);
        into.push_str(hb.take(n));
        if ended {
            return Value::Ended;
        }
        if n == limit {
            return if hard.is_some() {
                Value::Cut
            } else {
                Value::More
            };
        }
        if closes.iter().any(|c| hb.at(0, c)) {
            return Value::Cut;
        }
        if closes.iter().any(|c| hb.begins(0, c)) {
            return Value::More;
        }
        // No JSON, but the value has begun.
        scan.kind.get_or_insert(Kind::Container);
        into.push_str(hb.take(1));
    }
}

/// What a step of the reader did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Step {
    /// It needs more text.
    More,
    /// It read something; there may be more to read.
    Again,
    /// The calls are over.
    Done,
    /// This is no call: [`Calls::raw`] is text.
    Text,
}

#[derive(Debug, Default)]
enum Stage {
    /// Before a call.
    #[default]
    Seek,
    /// JSON: before a key, before its colon and value, and in the value.
    Key,
    Colon(String),
    Field(Field),
    /// JSON: after something that is no call's, up to the closing marker.
    Broken,
    /// Header or tag: in the name.
    Name,
    /// Header: in the arguments, and after them.
    Args(Scan),
    ArgsEnd,
    /// Tags: between parameters.
    Between,
    /// Tags: after a parameter's name.
    BeforeValue(String, Vec<Type>),
    /// Tags: in a value.
    Param(Param),
    /// Tags: in the JSON object that replaces parameters.
    Object(Scan),
}

/// A field of a JSON call whose value is being read.
#[derive(Debug, Default)]
struct Field {
    key: String,
    scan: Scan,
    /// The value, unless it is the arguments.
    text: String,
}

/// A parameter whose value is being read.
#[derive(Debug, Default)]
struct Param {
    key: String,
    types: Vec<Type>,
    /// White space before the value was handled.
    entered: bool,
    /// Sent as it arrives: the key and the opening quote are written.
    streams: bool,
    /// The value so far, if it does not stream.
    text: String,
    /// Offset in the stream up to which no end was found.
    seen: usize,
    /// Offset of a closing tag that is the last thing read, so far.
    closing: Option<usize>,
}

/// Reads the calls between a format's markers.
#[derive(Debug)]
pub(super) struct Calls {
    layout: Layout,
    stage: Stage,
    call: Option<Call>,
    /// Consumed text while it is not certain that it is a call.
    pub(super) raw: String,
    /// A call was announced.
    any: bool,
    /// The section's opening marker was there (Qwen's functions are also read without it).
    opened: bool,
    /// Parameters written.
    params: usize,
    /// The output is over, and whether the model ended it.
    over: Option<bool>,
}

impl Calls {
    pub(super) fn new(layout: Layout, opened: bool) -> Self {
        let raw = if opened { layout.open } else { "" };
        Self {
            raw: raw.to_owned(),
            layout,
            stage: Stage::Seek,
            call: None,
            any: false,
            opened,
            params: 0,
            over: None,
        }
    }

    fn eat(&mut self, hb: &mut HoldBack, n: usize) {
        if self.any {
            hb.skip(n);
        } else {
            self.raw.push_str(hb.take(n));
        }
    }

    fn eat_ws(&mut self, hb: &mut HoldBack) {
        let s = hb.as_str();
        let n = s.len() - s.trim_start().len();
        self.eat(hb, n);
    }

    fn send(&mut self, next: &mut usize, out: &mut Vec<OutputEvent>) {
        if let Some(call) = &mut self.call {
            call.send(next, out);
            if call.started {
                self.any = true;
                self.raw.clear();
            }
        }
    }

    fn end_call(&mut self, complete: bool, next: &mut usize, out: &mut Vec<OutputEvent>) {
        self.stage = Stage::Seek;
        self.params = 0;
        if let Some(call) = self.call.take()
            && call.name.is_some()
        {
            call.end(complete, next, out);
            self.any = true;
            self.raw.clear();
        }
    }

    /// Not a call, or not another one: text before the first call, over after it.
    fn stray(&self) -> Step {
        if self.any { Step::Done } else { Step::Text }
    }

    pub(super) fn step(
        &mut self,
        hb: &mut HoldBack,
        tools: &Tools,
        next: &mut usize,
        out: &mut Vec<OutputEvent>,
    ) -> Step {
        let step = match self.layout.shape {
            Shape::Json => self.json(hb, next, out),
            Shape::Header(header) => self.header(hb, header, next, out),
            Shape::Tagged(tags) => self.tagged(hb, tags, tools, next, out),
            Shape::Whole(read) => self.whole(hb, read, next, out),
        };
        self.send(next, out);
        step
    }

    /// The output is over; `stopped` if the model ended it. Reads what is left, reports an
    /// unfinished call as such, and returns the step that ended it: on [`Step::Text`],
    /// [`Self::raw`] and what is pending are text.
    pub(super) fn finish(
        &mut self,
        stopped: bool,
        hb: &mut HoldBack,
        tools: &Tools,
        next: &mut usize,
        out: &mut Vec<OutputEvent>,
    ) -> Step {
        self.over = Some(stopped);
        loop {
            match self.step(hb, tools, next, out) {
                Step::Again => {}
                Step::More => break,
                step => return step,
            }
        }
        // What is left belongs to a call that is not complete, unless only its closing
        // markers are missing.
        let complete = match &self.stage {
            Stage::Seek => return self.stray(),
            Stage::Key | Stage::ArgsEnd => self.call.as_ref().is_some_and(|c| is_object(&c.args)),
            Stage::Between => {
                matches!(self.layout.shape, Shape::Tagged(t) if t.call_close.is_empty()) && stopped
            }
            _ => false,
        };
        if self.call.as_ref().is_none_or(|c| c.name.is_none()) {
            return self.stray();
        }
        if complete && matches!(self.layout.shape, Shape::Tagged(_)) {
            self.close_params();
        } else if let Stage::Param(mut param) = std::mem::take(&mut self.stage) {
            let rest = hb.as_str().to_owned();
            if let (Some(at), Shape::Tagged(tags)) = (param.closing, self.layout.shape) {
                self.last_piece(&mut param, tags.trim.end(&rest[..at - hb.offset()]));
                self.end_param(tags, param);
            } else if let (true, Some(call)) = (param.streams, &mut self.call) {
                push_escaped(&mut call.args, &rest);
            }
        }
        let n = hb.as_str().len();
        hb.skip(n);
        self.end_call(complete, next, out);
        Step::Done
    }

    /// The section's end at the front of `hb`: `Some` with what to do about it.
    fn closing(&mut self, hb: &mut HoldBack) -> Option<Step> {
        let close = self.layout.close;
        if hb.at(0, close) {
            if !self.any {
                self.eat(hb, close.len());
                return Some(Step::Text);
            }
            hb.skip(close.len());
            return Some(Step::Done);
        }
        if !self.opened && self.any && !hb.is_empty() && !hb.begins(0, close) {
            return Some(Step::Done);
        }
        // Mistral repeats the marker before each call.
        if close.is_empty() && hb.at(0, self.layout.open) {
            hb.skip(self.layout.open.len());
            return Some(Step::Again);
        }
        let waits = hb.begins(0, close) || close.is_empty() && hb.begins(0, self.layout.open);
        waits.then_some(Step::More)
    }

    fn json(&mut self, hb: &mut HoldBack, next: &mut usize, out: &mut Vec<OutputEvent>) -> Step {
        let close = self.layout.close;
        if matches!(self.stage, Stage::Broken) {
            return self.broken(hb, next, out);
        }
        if matches!(&self.stage, Stage::Field(f) if f.scan.kind.is_none()) {
            self.eat_ws(hb);
        }
        if let Stage::Field(field) = &mut self.stage {
            let call = self.call.get_or_insert_default();
            let mut streams = matches!(field.key.as_str(), "arguments" | "parameters");
            if streams && field.scan.kind.is_none() {
                match hb.as_str().chars().next() {
                    None => return Step::More,
                    // A second time; the first may be sent.
                    Some(_) if !call.args.is_empty() => return self.broken(hb, next, out),
                    // Arguments written as a JSON string are decoded once complete.
                    Some('"') => field.key = "encoded".into(),
                    Some(_) => {}
                }
                streams = field.key != "encoded";
            }
            let into = if streams {
                &mut call.args
            } else {
                &mut field.text
            };
            let before = into.len();
            let state = json_value(hb, &mut field.scan, &[close], into);
            if !self.any {
                self.raw.push_str(&into[before..]);
            }
            return match state {
                Value::More => Step::More,
                Value::Cut => self.broken(hb, next, out),
                Value::Ended => {
                    if let Ok(Json::Str(text)) = json::parse(field.text.as_bytes()) {
                        match field.key.as_str() {
                            "name" | "function" => call.name = Some(text),
                            "id" => call.id = Some(text),
                            "encoded" => call.args = text,
                            _ => {}
                        }
                    }
                    self.stage = Stage::Key;
                    Step::Again
                }
            };
        }
        self.eat_ws(hb);
        let Some(c) = hb.as_str().chars().next() else {
            return Step::More;
        };
        match (&self.stage, c) {
            (Stage::Seek, '{') => {
                self.eat(hb, 1);
                self.call = Some(Call::default());
                self.stage = Stage::Key;
            }
            (Stage::Seek, _) => {
                if let Some(step) = self.closing(hb) {
                    return step;
                }
                match c {
                    '[' | ']' | ',' => self.eat(hb, 1),
                    _ if close.is_empty() || !self.any => return self.stray(),
                    // Something between a call and the closing marker.
                    _ => hb.skip(c.len_utf8()),
                }
            }
            (Stage::Key, ',') => self.eat(hb, 1),
            (Stage::Key, '}') => {
                self.eat(hb, 1);
                if self.call.as_ref().is_none_or(|c| c.name.is_none()) {
                    return self.stray();
                }
                self.end_call(true, next, out);
            }
            (Stage::Key, '"') => {
                let mut scan = Scan::default();
                let (n, ended) = scan.run(hb.as_str());
                if n > MAX_NAME {
                    return self.broken(hb, next, out);
                }
                if !ended {
                    return Step::More;
                }
                match json::parse(&hb.as_str().as_bytes()[..n]) {
                    Ok(Json::Str(key)) => self.stage = Stage::Colon(key),
                    _ => return self.broken(hb, next, out),
                }
                self.eat(hb, n);
            }
            (Stage::Colon(_), ':') => {
                self.eat(hb, 1);
                if let Stage::Colon(key) = std::mem::take(&mut self.stage) {
                    self.stage = Stage::Field(Field {
                        key,
                        ..Field::default()
                    });
                }
            }
            _ => return self.broken(hb, next, out),
        }
        Step::Again
    }

    fn header(
        &mut self,
        hb: &mut HoldBack,
        header: &'static Header,
        next: &mut usize,
        out: &mut Vec<OutputEvent>,
    ) -> Step {
        match &mut self.stage {
            Stage::Seek => {
                self.eat_ws(hb);
                if hb.is_empty() {
                    return Step::More;
                }
                if let Some(step) = self.closing(hb) {
                    return step;
                }
                if header.open.is_empty() {
                    if hb.as_str().starts_with(['[', '{']) {
                        self.layout.shape = Shape::Json;
                    } else {
                        self.stage = Stage::Name;
                    }
                } else if hb.at(0, header.open) {
                    self.eat(hb, header.open.len());
                    self.stage = Stage::Name;
                } else if hb.begins(0, header.open) {
                    return Step::More;
                } else if self.any {
                    let n = hb.as_str().chars().next().map_or(0, char::len_utf8);
                    hb.skip(n);
                } else {
                    // Kimi K2 also writes one call without its own markers.
                    self.stage = Stage::Name;
                }
                Step::Again
            }
            Stage::Name => {
                // The same text is refused whether or not its end has arrived.
                let bad = |head: &str, longest: usize| {
                    head.len() > longest || head.trim_start().contains(['\n', '{'])
                };
                let Some((at, _)) = hb.find(0, &[header.args]) else {
                    let bad = bad(hb.as_str(), 2 * MAX_NAME + header.args.len());
                    return if bad { self.stray() } else { Step::More };
                };
                if bad(&hb.as_str()[..at], 2 * MAX_NAME) {
                    return self.stray();
                }
                let head = hb.as_str()[..at].trim().to_owned();
                self.eat(hb, at + header.args.len());
                self.call = Some(if header.open.is_empty() {
                    // `name[CALL_ID]id[ARGS]`
                    let (name, id) = head.split_once("[CALL_ID]").unwrap_or((&head, ""));
                    Call {
                        name: Some(name.trim().to_owned()),
                        id: (!id.is_empty()).then(|| id.trim().to_owned()),
                        ..Call::default()
                    }
                } else {
                    // `functions.name:0`
                    let name = head.strip_prefix("functions.").unwrap_or(&head);
                    let name = name.rsplit_once(':').map_or(name, |(name, _)| name);
                    Call {
                        name: Some(name.to_owned()),
                        id: Some(head.clone()),
                        ..Call::default()
                    }
                });
                self.stage = Stage::Args(Scan::default());
                Step::Again
            }
            Stage::Args(scan) => {
                if scan.kind.is_none() {
                    hb.trim(char::is_whitespace);
                }
                let call = self.call.get_or_insert_default();
                let closes = [header.close, self.layout.close];
                match json_value(hb, scan, &closes, &mut call.args) {
                    Value::More => Step::More,
                    Value::Ended => {
                        self.stage = Stage::ArgsEnd;
                        Step::Again
                    }
                    Value::Cut => {
                        if hb.at(0, header.close) {
                            hb.skip(header.close.len());
                        }
                        self.end_call(false, next, out);
                        Step::Again
                    }
                }
            }
            _ => {
                if !header.close.is_empty() {
                    hb.trim(char::is_whitespace);
                    if hb.begins(0, header.close) {
                        return Step::More;
                    }
                    if hb.at(0, header.close) {
                        hb.skip(header.close.len());
                    }
                }
                self.end_call(true, next, out);
                Step::Again
            }
        }
    }

    fn whole(
        &mut self,
        hb: &mut HoldBack,
        read: ReadCalls,
        next: &mut usize,
        out: &mut Vec<OutputEvent>,
    ) -> Step {
        let end = hb.find(0, &[self.layout.close]).map(|(at, _)| at);
        let n = match (end, self.over) {
            (Some(at), _) => at,
            (None, Some(true)) => hb.as_str().len(),
            (None, Some(false)) => return Step::Text,
            (None, None) => return Step::More,
        };
        let Some(calls) = read(&hb.as_str()[..n]).filter(|c| !c.is_empty()) else {
            let marker = end.map_or(0, |_| self.layout.close.len());
            self.eat(hb, n + marker);
            return Step::Text;
        };
        hb.skip(n + end.map_or(0, |_| self.layout.close.len()));
        for (name, args) in calls {
            self.call = Some(Call {
                args,
                ..Call::named(name)
            });
            self.end_call(true, next, out);
        }
        Step::Done
    }

    /// JSON that is not a call's: skips to the closing marker.
    fn broken(&mut self, hb: &mut HoldBack, next: &mut usize, out: &mut Vec<OutputEvent>) -> Step {
        if self.call.as_ref().is_none_or(|c| c.name.is_none()) {
            return self.stray();
        }
        let close = self.layout.close;
        match hb.find(0, &[close]) {
            Some((at, _)) => {
                hb.skip(at + close.len());
                self.end_call(false, next, out);
                Step::Done
            }
            None => {
                self.stage = Stage::Broken;
                let n = hb.safe(&[close]);
                hb.skip(n);
                Step::More
            }
        }
    }

    fn tagged(
        &mut self,
        hb: &mut HoldBack,
        tags: &'static Tags,
        tools: &Tools,
        next: &mut usize,
        out: &mut Vec<OutputEvent>,
    ) -> Step {
        let close = self.layout.close;
        match &mut self.stage {
            Stage::Seek => {
                if tags.call.is_empty() && !self.any {
                    self.stage = Stage::Name;
                    return Step::Again;
                }
                self.eat_ws(hb);
                if hb.is_empty() {
                    return Step::More;
                }
                if hb.at(0, tags.call) {
                    self.eat(hb, tags.call.len());
                    self.stage = Stage::Name;
                    return Step::Again;
                }
                if let Some(step) = self.closing(hb) {
                    return step;
                }
                if hb.begins(0, tags.call) {
                    return Step::More;
                }
                if !self.any {
                    return Step::Text;
                }
                let n = hb.as_str().chars().next().map_or(0, char::len_utf8);
                hb.skip(n);
                Step::Again
            }
            Stage::Name => self.function(hb, tags, next, out),
            Stage::Between => self.between(hb, tags, tools, next, out),
            Stage::BeforeValue(key, types) => {
                hb.trim(char::is_whitespace);
                if hb.at(0, tags.value) {
                    hb.skip(tags.value.len());
                    self.stage = Stage::Param(Param {
                        key: std::mem::take(key),
                        types: std::mem::take(types),
                        ..Param::default()
                    });
                    Step::Again
                } else if hb.begins(0, tags.value) {
                    Step::More
                } else {
                    // A name without a value.
                    self.stage = Stage::Between;
                    Step::Again
                }
            }
            Stage::Param(param) => {
                let mut param = std::mem::take(param);
                let step = self.value(hb, tags, &mut param);
                if step == Step::More {
                    self.stage = Stage::Param(param);
                } else {
                    self.end_param(tags, param);
                    self.stage = Stage::Between;
                }
                step
            }
            Stage::Object(scan) => {
                let end = tags.object.map_or("", |(_, end)| end);
                let call = self.call.get_or_insert_default();
                let state = json_value(hb, scan, &[end, tags.call_close, close], &mut call.args);
                match state {
                    Value::More => return Step::More,
                    Value::Cut if !hb.at(0, end) => {
                        self.end_call(false, next, out);
                        return Step::Again;
                    }
                    _ => {}
                }
                if hb.at(0, end) {
                    hb.skip(end.len());
                }
                self.stage = Stage::Between;
                Step::Again
            }
            _ => self.stray(),
        }
    }

    /// The name of a function, up to the end of its tag.
    fn function(
        &mut self,
        hb: &mut HoldBack,
        tags: &'static Tags,
        next: &mut usize,
        out: &mut Vec<OutputEvent>,
    ) -> Step {
        let close = self.layout.close;
        if tags.call_end.is_empty() {
            // The name runs to the first parameter or the end of the call.
            let found = hb.find(0, &[tags.param, close]);
            let (at, bare) = match (found, self.over) {
                (Some((at, i)), _) => (at, i == 1),
                (None, Some(true)) => (hb.as_str().len(), true),
                (None, _) => return Step::More,
            };
            let head = hb.as_str()[..at].trim().to_owned();
            let (name, args) = match bare.then(|| loose_call(&head)) {
                Some(Some(call)) => call,
                Some(None) => {
                    self.eat(hb, at);
                    return Step::Text;
                }
                None => (head, String::new()),
            };
            hb.skip(at);
            self.call = Some(Call {
                args,
                ..Call::named(name)
            });
            if bare {
                if hb.at(0, close) {
                    hb.skip(close.len());
                }
                self.end_call(true, next, out);
                return Step::Done;
            }
            self.stage = Stage::Between;
            return Step::Again;
        }
        match tag_name(hb, 0, tags.call_end, tags.call_name) {
            Tag::More => Step::More,
            Tag::Other => self.stray(),
            Tag::Named(name, n) => {
                self.eat(hb, n);
                self.call = Some(Call::named(name));
                self.stage = Stage::Between;
                Step::Again
            }
        }
    }

    fn between(
        &mut self,
        hb: &mut HoldBack,
        tags: &'static Tags,
        tools: &Tools,
        next: &mut usize,
        out: &mut Vec<OutputEvent>,
    ) -> Step {
        let close = self.layout.close;
        let object = tags.object.map_or("", |(open, _)| open);
        hb.trim(char::is_whitespace);
        if hb.is_empty() {
            return Step::More;
        }
        if hb.at(0, tags.param) {
            return match tag_name(hb, tags.param.len(), tags.param_end, tags.param_name) {
                Tag::More => Step::More,
                Tag::Other => {
                    hb.skip(1);
                    Step::Again
                }
                Tag::Named(key, n) => {
                    // Kimi K3 writes the type into the tag.
                    let written = attribute(&hb.as_str()[tags.param.len()..n], "type");
                    let types = match written.as_deref().and_then(Type::named) {
                        Some(ty) => vec![ty],
                        None => {
                            let name = self.call.as_ref().and_then(|c| c.name.as_deref());
                            tools.types(name.unwrap_or(""), &key)
                        }
                    };
                    hb.skip(n);
                    self.stage = if tags.value.is_empty() {
                        Stage::Param(Param {
                            key,
                            types,
                            ..Param::default()
                        })
                    } else {
                        Stage::BeforeValue(key, types)
                    };
                    Step::Again
                }
            };
        }
        if self.params == 0 && hb.at(0, object) {
            let Some(n) = hb.as_str().find(tags.param_end) else {
                return Step::More;
            };
            hb.skip(n + tags.param_end.len());
            self.stage = Stage::Object(Scan::default());
            return Step::Again;
        }
        let ends_call = hb.at(0, tags.call_close);
        if ends_call || hb.at(0, close) {
            hb.skip(if ends_call { tags.call_close } else { close }.len());
            self.close_params();
            self.end_call(true, next, out);
            // Where the function's tag is the section's marker, both are closed.
            return if !ends_call || tags.call.is_empty() {
                Step::Done
            } else {
                Step::Again
            };
        }
        if [tags.param, object, tags.call_close, close]
            .iter()
            .any(|m| hb.begins(0, m))
        {
            return Step::More;
        }
        // Stray text between parameters.
        let n = hb.as_str().chars().next().map_or(0, char::len_utf8);
        hb.skip(n);
        Step::Again
    }

    /// Reads a value: [`Step::Again`] once it ended.
    fn value(&mut self, hb: &mut HoldBack, tags: &'static Tags, param: &mut Param) -> Step {
        if !param.entered {
            match tags.trim {
                Trim::None => {}
                Trim::Line if hb.is_empty() => return Step::More,
                Trim::Line => {
                    if hb.as_str().starts_with('\n') {
                        hb.skip(1);
                    }
                }
                Trim::All => {
                    hb.trim(char::is_whitespace);
                    const CDATA: &str = "<![CDATA[";
                    if hb.begins(0, CDATA) && self.over.is_none() {
                        return Step::More;
                    }
                    if hb.at(0, CDATA) {
                        let Some(n) = hb.as_str().find("]]>") else {
                            return Step::More;
                        };
                        hb.skip(CDATA.len());
                        param.text.push_str(hb.take(n - CDATA.len()));
                        hb.skip(3);
                        hb.trim(char::is_whitespace);
                        if hb.at(0, tags.param_close) {
                            hb.skip(tags.param_close.len());
                        }
                        return Step::Again;
                    }
                }
            }
            param.entered = true;
            param.streams = param.types.contains(&Type::Str)
                || param.types.is_empty() && tags.undeclared == Undeclared::Text;
            if param.streams {
                self.write_key(&param.key);
                self.push('"');
            }
        }
        let close = self.layout.close;
        let from = param.seen.saturating_sub(hb.offset());
        // The value ends at its closing tag if the format goes on after it; the same tag
        // inside the value does not.
        let followers = [tags.param, tags.call_close, close];
        let mut at = from;
        let mut end = None;
        let mut open = None;
        while let Some((i, _)) = hb.find(at, &[tags.param_close]) {
            let after = i + tags.param_close.len();
            let rest = &hb.as_str()[after..];
            let next = after + (rest.len() - rest.trim_start().len());
            if followers.iter().any(|m| hb.at(next, m)) {
                end = Some((i, after));
                break;
            }
            if followers.iter().any(|m| hb.begins(next, m)) {
                open = Some(i);
                break;
            }
            at = i + 1;
        }
        // The call's end inside a value: the value ends at the first tag, without the closing
        // tags that were found to be part of it.
        let tags_in_call = [tags.param, tags.call_close];
        let cut = match hb.find(from, &[close]) {
            Some((i, _)) => Some(i),
            None if self.over == Some(true) && hb.find(0, &[tags.call_close]).is_some() => {
                Some(hb.as_str().len())
            }
            None => None,
        };
        if let Some(cut) = cut
            && end.is_none_or(|(i, _)| cut < i)
        {
            let tag = hb.find(0, &tags_in_call).map_or(cut, |(i, _)| i.min(cut));
            end = Some(match hb.find(at, &[tags.param_close]) {
                Some((i, _)) if i < tag => (i, i + tags.param_close.len()),
                _ => (tag, tag),
            });
        }
        if let Some((n, after)) = end {
            let value = hb.take(n);
            self.last_piece(param, tags.trim.end(value));
            hb.skip(after - n);
            return Step::Again;
        }
        // Text from a possible end on waits.
        let longest = [tags.param_close, tags.param, tags.call_close, close];
        let len = hb.as_str().len();
        let reach = longest.iter().map(|m| m.len()).max().unwrap_or(0);
        let mut safe = open.unwrap_or(len).min(hb.safe(&longest));
        if let Some((i, _)) = hb.find(0, &tags_in_call) {
            safe = safe.min(i);
        }
        let s = &hb.as_str()[..safe];
        safe = tags.trim.end(s).len();
        let mut seen = open.unwrap_or(len.saturating_sub(reach)).max(safe);
        while !hb.as_str().is_char_boundary(seen) {
            seen -= 1;
        }
        param.seen = hb.offset() + seen;
        param.closing = open.map(|i| hb.offset() + i);
        if param.streams {
            let chunk = hb.take(safe).to_owned();
            self.push_escaped(&chunk);
        }
        Step::More
    }

    /// Adds the end of a value.
    fn last_piece(&mut self, param: &mut Param, value: &str) {
        if param.streams {
            self.push_escaped(value);
        } else {
            param.text.push_str(value);
        }
    }

    fn end_param(&mut self, tags: &'static Tags, param: Param) {
        if param.streams {
            self.push('"');
        } else {
            self.write_key(&param.key);
            let cdata = param.types.is_empty() && !param.entered;
            let undeclared = if cdata {
                Undeclared::Text
            } else {
                tags.undeclared
            };
            let value = coerce(&param.text, &param.types, undeclared);
            self.push_str(&value);
        }
    }

    fn push(&mut self, c: char) {
        self.call.get_or_insert_default().args.push(c);
    }

    fn push_str(&mut self, s: &str) {
        self.call.get_or_insert_default().args.push_str(s);
    }

    fn push_escaped(&mut self, text: &str) {
        push_escaped(&mut self.call.get_or_insert_default().args, text);
    }

    fn write_key(&mut self, key: &str) {
        let before = if self.params == 0 { "{" } else { ", " };
        self.params += 1;
        let key = quote(key);
        self.push_str(before);
        self.push_str(&key);
        self.push_str(": ");
    }

    fn close_params(&mut self) {
        if self.params > 0 {
            self.push('}');
        }
    }
}

/// Appends `text` as the inside of a JSON string.
fn push_escaped(json: &mut String, text: &str) {
    let quoted = quote(text);
    json.push_str(&quoted[1..quoted.len() - 1]);
}

enum Tag {
    More,
    /// Not such a tag.
    Other,
    /// The name, and the bytes up to the end of the tag.
    Named(String, usize),
}

/// The name in the tag whose fixed part ends at byte `from`.
fn tag_name(hb: &HoldBack, from: usize, end: &'static str, name: Name) -> Tag {
    let s = &hb.as_str()[from..];
    let Some(n) = s.find(end) else {
        // As long as the end that is accepted below could still come.
        return if s.len() > 2 * MAX_NAME + end.len() {
            Tag::Other
        } else {
            Tag::More
        };
    };
    let head = &s[..n];
    let found = match name {
        Name::Bare => {
            let bare = head.trim();
            let quoted = ['"', '\'']
                .iter()
                .find_map(|&q| bare.strip_prefix(q)?.strip_suffix(q));
            Some(quoted.unwrap_or(bare).to_owned())
        }
        Name::Attribute(key) => attribute(head, key),
    };
    match found {
        Some(found) if !found.is_empty() && n <= 2 * MAX_NAME && !found.contains('\n') => {
            Tag::Named(found, from + n + end.len())
        }
        _ => Tag::Other,
    }
}

/// The value of `key="…"` in a tag.
fn attribute(tag: &str, key: &str) -> Option<String> {
    let mut c = Cursor::new(tag);
    loop {
        let name = c.word(|c| c.is_alphanumeric() || "_-:".contains(c))?;
        if !c.eat("=\"") {
            continue;
        }
        let value = c.through("\"")?;
        if name == key {
            return Some(value.replace("&quot;", "\"").replace("&amp;", "&"));
        }
    }
}

/// GLM's and LongCat's calls without parameter tags: JSON, `name {…}`, `name key=value …` or
/// a name alone.
fn loose_call(text: &str) -> Option<(String, String)> {
    if let Ok(value) = json::parse(text.as_bytes()) {
        let value = value.as_array().and_then(<[Json]>::first).unwrap_or(&value);
        let inner = value.get("tool").unwrap_or(value);
        let name = inner.get("name").or_else(|| inner.get("function"))?;
        // The arguments keep their spelling: read again as a Hermes call would be.
        let args = raw_field(text, "arguments").unwrap_or_default();
        return Some((name.as_str()?.to_owned(), args));
    }
    let (name, rest) = match text.split_once(char::is_whitespace) {
        Some((name, rest)) => (name, rest.trim()),
        None => (text, ""),
    };
    if name.is_empty() || name.contains(['<', '{', '[']) {
        return None;
    }
    let args = if rest.is_empty() {
        String::new()
    } else if let Some(object) = literal(rest).filter(|v| v.starts_with('{')) {
        object
    } else {
        pairs(rest).unwrap_or_else(|| format!("{{\"raw\": {}}}", quote(rest)))
    };
    Some((name.to_owned(), args))
}

/// The text of the first field `key` of a JSON text.
fn raw_field(text: &str, key: &str) -> Option<String> {
    let key = quote(key);
    let rest = text[text.find(&key)? + key.len()..].trim_start();
    let rest = rest.strip_prefix(':')?.trim_start();
    let (n, ended) = Scan::default().run(rest);
    if let Ok(Json::Str(s)) = json::parse(&rest.as_bytes()[..n]) {
        return Some(s);
    }
    ended.then(|| rest[..n].to_owned())
}

/// `key=value key="two words"` as a JSON object.
fn pairs(text: &str) -> Option<String> {
    let mut c = Cursor::new(text);
    let mut out = Vec::new();
    loop {
        c.ws();
        if c.rest().is_empty() {
            break;
        }
        let key = c.word(|c| !c.is_whitespace() && !"='\"".contains(c))?;
        if !c.rest().starts_with('=') {
            return None;
        }
        c.eat("=");
        let quote_mark = c.rest().chars().next().filter(|q| "'\"".contains(*q));
        let value = match quote_mark {
            Some(q) => {
                c.eat(&q.to_string());
                c.through(&q.to_string())?
            }
            None => c.word(|c| !c.is_whitespace()).unwrap_or(""),
        };
        out.push(format!(
            "{}: {}",
            quote(key),
            literal(value).unwrap_or_else(|| quote(value))
        ));
    }
    Some(format!("{{{}}}", out.join(", ")))
}

fn gemma4(text: &str) -> Option<Vec<(String, String)>> {
    gemma(text, "<|\"|>")
}

fn function_gemma(text: &str) -> Option<Vec<(String, String)>> {
    gemma(text, "<escape>")
}

/// `call:name{key:value,…}` with bare keys and strings between `mark`s.
fn gemma(text: &str, mark: &str) -> Option<Vec<(String, String)>> {
    let mut c = Cursor::new(text);
    let mut calls = Vec::new();
    while c.through("call:").is_some() {
        let name = c.word(|c| c.is_alphanumeric() || "_-.".contains(c))?;
        c.rest().starts_with('{').then_some(())?;
        calls.push((name.to_owned(), gemma_value(&mut c, mark, 0)?));
    }
    Some(calls)
}

fn gemma_value(c: &mut Cursor<'_>, mark: &str, depth: usize) -> Option<String> {
    if depth > 64 {
        return None;
    }
    if c.eat(mark) {
        return c.through(mark).map(quote);
    }
    if c.eat("{") {
        let mut out = Vec::new();
        while !c.eat("}") {
            let key = if c.eat(mark) {
                c.through(mark)?
            } else {
                c.until(&[':', '}']).trim_matches('"')
            };
            c.eat(":").then_some(())?;
            out.push(format!(
                "{}: {}",
                quote(key),
                gemma_value(c, mark, depth + 1)?
            ));
            c.eat(",");
        }
        return Some(format!("{{{}}}", out.join(", ")));
    }
    if c.eat("[") {
        let mut out = Vec::new();
        while !c.eat("]") {
            out.push(gemma_value(c, mark, depth + 1)?);
            if !c.eat(",") {
                c.eat("]").then_some(())?;
                break;
            }
        }
        return Some(format!("[{}]", out.join(", ")));
    }
    let bare = c.until(&[',', '}', ']']);
    (!c.rest().is_empty()).then(|| literal(bare).unwrap_or_else(|| quote(bare)))
}

/// `[name(key=value, …), …]`.
fn pythonic(text: &str) -> Option<Vec<(String, String)>> {
    let mut c = Cursor::new(&text[text.find('[')?..]);
    c.eat("[");
    let mut calls = Vec::new();
    while !c.eat("]") {
        let name = c.word(|c| c.is_alphanumeric() || "_.-".contains(c))?;
        c.eat("(").then_some(())?;
        let mut args = Vec::new();
        while !c.eat(")") {
            let key = c.word(|c| c.is_alphanumeric() || c == '_')?;
            c.eat("=").then_some(())?;
            c.ws();
            let bare = Cursor::new(c.rest()).until(&[',', ')']).to_owned();
            let mut ahead = Cursor::new(c.rest());
            let value = ahead.literal(0);
            ahead.ws();
            let value = if value.is_some() && ahead.rest().starts_with([',', ')']) {
                c = ahead;
                value?
            } else {
                // Text without quotes.
                c.until(&[',', ')']);
                quote(&bare)
            };
            args.push(format!("{}: {value}", quote(key)));
            if !c.eat(",") {
                c.eat(")").then_some(())?;
                break;
            }
        }
        calls.push((name.to_owned(), format!("{{{}}}", args.join(", "))));
        c.eat(",");
    }
    Some(calls)
}
