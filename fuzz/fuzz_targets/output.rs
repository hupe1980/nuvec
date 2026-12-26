//! What a model writes: any text, split anywhere, in every output format. The events do not
//! depend on the split, and a call's pieces are its arguments.
#![no_main]

use std::sync::LazyLock;

use libfuzzer_sys::fuzz_target;
use nuvec_io::json::{self, Json};
use nuvec_lm::output::Specials;
use nuvec_lm::{FinishReason, Output, OutputEvent, OutputFormat, OutputParser, ToolFormat};

static TOOLS: LazyLock<Vec<Json>> = LazyLock::new(|| {
    let text = br#"[{"name": "f", "parameters": {"properties": {
        "s": {"type": "string"}, "i": {"type": "integer"}, "o": {"type": "object"}}}}]"#;
    match json::parse(text) {
        Ok(Json::Array(tools)) => tools,
        _ => unreachable!("valid tools"),
    }
});

const NAMES: [&str; 13] = [
    "json_tools", "qwen3_coder", "glm47", "longcat", "mistral", "gemma4", "function_gemma",
    "kimi_k2", "kimi_k3", "minimax_m2", "minicpm5", "muse_spark", "pythonic",
];

fn run(tools: ToolFormat, pieces: &[&str], end: &FinishReason) -> Output {
    let format = OutputFormat { reasoning: Some(("<think>", "</think>")), tools: Some(tools) };
    let mut parser = OutputParser::new(format, Specials::default(), &TOOLS);
    let mut events: Vec<OutputEvent> = pieces.iter().flat_map(|p| parser.push(0, p, 0)).collect();
    events.extend(parser.finish(end));
    let mut args = String::new();
    for event in &events {
        match event {
            OutputEvent::CallArguments { json, .. } => args.push_str(json),
            OutputEvent::CallEnd { call, .. } => {
                assert_eq!(std::mem::take(&mut args), call.arguments);
            }
            _ => {}
        }
    }
    let mut out = Output::default();
    out.extend(events);
    out
}

fuzz_target!(|data: &[u8]| {
    let [which, size, stopped, rest @ ..] = data else { return };
    let Ok(text) = std::str::from_utf8(rest) else { return };
    let tools = NAMES
        .get(usize::from(*which) % (NAMES.len() + 1))
        .and_then(|n| ToolFormat::from_name(n))
        .unwrap_or(ToolFormat::GptOss);
    let end = if *stopped % 2 == 0 { FinishReason::EndOfSequence } else { FinishReason::Length };
    let whole = run(tools, &[text], &end);
    let chars: Vec<char> = text.chars().collect();
    let pieces: Vec<String> =
        chars.chunks(usize::from(*size % 16) + 1).map(|c| c.iter().collect()).collect();
    let pieces: Vec<&str> = pieces.iter().map(String::as_str).collect();
    assert_eq!(run(tools, &pieces, &end), whole);
});
