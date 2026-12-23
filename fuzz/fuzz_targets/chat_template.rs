//! A chat template (`chat_template.jinja` or `tokenizer_config.json`'s `chat_template`):
//! compiling and rendering a fixed conversation with tools and a generation prompt.
#![no_main]

use std::sync::LazyLock;
use std::time::{Duration, UNIX_EPOCH};

use libfuzzer_sys::fuzz_target;
use nuvec_io::json::{self, Json};
use nuvec_lm::{ChatTemplate, RenderOptions};

static MESSAGES: LazyLock<Vec<Json>> = LazyLock::new(|| {
    let text = br#"[
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "Hi <b>&</b>"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"type": "function", "function": {"name": "f", "arguments": {"x": 1}}}]},
        {"role": "tool", "content": "{\"y\": [1, 2.5, null, true]}"},
        {"role": "user", "content": [{"type": "text", "text": "and?"}]}
    ]"#;
    match json::parse(text) {
        Ok(Json::Array(messages)) => messages,
        _ => unreachable!("valid fixture"),
    }
});

static TOOLS: LazyLock<Json> = LazyLock::new(|| {
    json::parse(br#"[{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}]"#)
        .expect("valid fixture")
});

fuzz_target!(|data: &[u8]| {
    let Ok(source) = std::str::from_utf8(data) else { return };
    let Ok(template) = ChatTemplate::new(source) else { return };
    let options = RenderOptions::new()
        .generation_prompt(true)
        .tools(TOOLS.clone())
        .now(UNIX_EPOCH + Duration::from_secs(1_700_000_000))
        .arg("enable_thinking", Json::Bool(false));
    let _ = template.render(&MESSAGES, &options);
    let _ = template.render(&MESSAGES[..2], &RenderOptions::new());
});
