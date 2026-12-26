//! Message text that spells a control token stays text.
//!
//! Before the template runs, a mark goes in front of every such spelling; where the marks come
//! out in the rendered text, the tokenizer reads ordinary text. A conversation without such
//! text is rendered as it is.

use std::ops::Range;

use nuvec::{Error, Result};
use nuvec_io::json::Json;

use super::RenderOptions;
use crate::Tokenizer;

/// Code points that are no characters and that Unicode reserves for a program's own use.
const MARKS: std::ops::RangeInclusive<char> = '\u{FDD0}'..='\u{FDEF}';

pub(super) fn render(
    tokenizer: &Tokenizer,
    messages: &[Json],
    options: &RenderOptions,
    render: impl Fn(&[Json], &RenderOptions) -> Result<String>,
) -> Result<(String, Vec<Range<usize>>)> {
    let mut marker = Marker {
        tokenizer,
        mark: None,
        found: false,
    };
    let mut marked = messages.to_vec();
    let mut options = options.clone();
    marker.conversation(&mut marked, &mut options);
    if !marker.found {
        return Ok((render(messages, &options)?, Vec::new()));
    }
    // A mark the conversation does not contain itself.
    let mark = MARKS.into_iter().find(|&c| {
        let has = |json: &Json| contains(json, c);
        !messages.iter().any(has)
            && !options.tools.iter().chain(&options.documents).any(has)
            && !options.args.iter().any(|(_, value)| has(value))
    });
    let mark = mark.ok_or_else(|| {
        Error::InvalidArgument("the conversation uses every noncharacter from U+FDD0".into())
    })?;
    marker.mark = Some(mark);
    marker.conversation(&mut marked, &mut options);
    Ok(unmark(&render(&marked, &options)?, mark, tokenizer))
}

/// `text` without its marks, and the spelled tokens they stood in front of.
fn unmark(text: &str, mark: char, tokenizer: &Tokenizer) -> (String, Vec<Range<usize>>) {
    // `tojson(ensure_ascii=true)` writes the mark as an escape.
    let escape = format!("\\u{:04x}", u32::from(mark));
    let text = text.replace(&escape, mark.encode_utf8(&mut [0; 4]));
    let mut out = String::with_capacity(text.len());
    let mut starts = Vec::new();
    for (k, part) in text.split(mark).enumerate() {
        if k > 0 {
            starts.push(out.len());
        }
        out.push_str(part);
    }
    let mut literal = tokenizer.spelled_tokens(&out, false);
    literal.retain(|range| {
        let next = starts.partition_point(|&at| at < range.start);
        starts.get(next).is_some_and(|&at| at < range.end)
    });
    (out, literal)
}

fn contains(json: &Json, c: char) -> bool {
    match json {
        Json::Str(text) => text.contains(c),
        Json::Array(items) => items.iter().any(|item| contains(item, c)),
        Json::Object(fields) => fields
            .iter()
            .any(|(key, value)| key.contains(c) || contains(value, c)),
        _ => false,
    }
}

struct Marker<'a> {
    tokenizer: &'a Tokenizer,
    /// Without one, the strings are only searched.
    mark: Option<char>,
    found: bool,
}

impl Marker<'_> {
    fn conversation(&mut self, messages: &mut [Json], options: &mut RenderOptions) {
        for message in messages {
            let Json::Object(fields) = message else {
                continue;
            };
            let role = fields.iter().find(|(key, _)| key == "role");
            let ours = matches!(
                role.and_then(|(_, role)| role.as_str()),
                Some("system" | "developer" | "assistant")
            );
            for (key, value) in fields {
                // What the assistant said may hold its reasoning in tags. The arguments it
                // wrote are data.
                self.json(value, ours && key != "tool_calls");
            }
        }
        if let Some(tools) = &mut options.tools {
            self.json(tools, true);
        }
        if let Some(documents) = &mut options.documents {
            self.json(documents, false);
        }
    }

    /// Marks the added tokens spelled in `json`, or with `special` the special ones only.
    fn json(&mut self, json: &mut Json, special: bool) {
        match json {
            Json::Str(text) => self.text(text, special),
            Json::Array(items) => {
                for item in items {
                    self.json(item, special);
                }
            }
            Json::Object(fields) => {
                for (key, value) in fields {
                    self.text(key, special);
                    self.json(value, special);
                }
            }
            _ => {}
        }
    }

    fn text(&mut self, text: &mut String, special: bool) {
        let spelled = self.tokenizer.spelled_tokens(text, special);
        self.found |= !spelled.is_empty();
        if let Some(mark) = self.mark {
            let (mut out, mut from) = (String::with_capacity(text.len()), 0);
            for range in &spelled {
                out.push_str(&text[from..range.start]);
                out.push(mark);
                from = range.start;
            }
            out.push_str(&text[from..]);
            *text = out;
        }
    }
}
