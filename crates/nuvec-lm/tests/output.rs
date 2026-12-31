//! The output parser against mlx-lm's tool parsers, over every split of every output, and
//! against the streaming cases of an agent server.

use nuvec::Result;
use nuvec_io::json::{self, Json};
use nuvec_lm::output::Specials;
use nuvec_lm::stop::Stopped;
use nuvec_lm::{
    FinishReason, Output, OutputEvent, OutputFormat, OutputParser, ToolCall, ToolFormat,
};

const THINK: Option<(&str, &str)> = Some(("<think>", "</think>"));
const EOS: FinishReason = FinishReason::EndOfSequence;

fn format(tools: ToolFormat) -> OutputFormat {
    OutputFormat {
        reasoning: THINK,
        tools: Some(tools),
    }
}

/// Merges neighbouring pieces, and checks that the pieces of a call are its arguments.
fn merged(events: Vec<OutputEvent>) -> Vec<OutputEvent> {
    let mut out: Vec<OutputEvent> = Vec::new();
    let mut args = String::new();
    for event in events {
        match (out.last_mut(), event) {
            (Some(OutputEvent::Text(a)), OutputEvent::Text(b))
            | (Some(OutputEvent::Reasoning(a)), OutputEvent::Reasoning(b)) => a.push_str(&b),
            (_, OutputEvent::CallArguments { json, .. }) => args.push_str(&json),
            (_, event) => {
                if let OutputEvent::CallEnd { call, .. } = &event {
                    assert_eq!(std::mem::take(&mut args), call.arguments);
                }
                out.push(event);
            }
        }
    }
    assert_eq!(args, "", "arguments without an end");
    out
}

fn run(make: &dyn Fn() -> OutputParser, pieces: &[&str], end: &FinishReason) -> Vec<OutputEvent> {
    let mut parser = make();
    let mut events = Vec::new();
    for piece in pieces {
        events.extend(parser.push(u32::MAX, piece, 0));
    }
    events.extend(parser.finish(end));
    merged(events)
}

/// The events of `text`, equal for every two-way split, one character at a time, and in
/// pieces of a few characters.
fn parse(make: &dyn Fn() -> OutputParser, text: &str, end: &FinishReason) -> Vec<OutputEvent> {
    let whole = run(make, &[text], end);
    for (cut, _) in text.char_indices().skip(1) {
        assert_eq!(
            run(make, &[&text[..cut], &text[cut..]], end),
            whole,
            "cut at {cut}: {text}"
        );
    }
    for size in 1..=7 {
        let chars: Vec<char> = text.chars().collect();
        let pieces: Vec<String> = chars.chunks(size).map(|c| c.iter().collect()).collect();
        let pieces: Vec<&str> = pieces.iter().map(String::as_str).collect();
        assert_eq!(run(make, &pieces, end), whole, "pieces of {size}: {text}");
    }
    whole
}

fn collect(events: Vec<OutputEvent>) -> Output {
    let mut out = Output::default();
    out.extend(events);
    out
}

fn text(s: &str) -> OutputEvent {
    OutputEvent::Text(s.into())
}

fn thought(s: &str) -> OutputEvent {
    OutputEvent::Reasoning(s.into())
}

fn call(index: usize, name: &str, arguments: &str, valid: bool) -> [OutputEvent; 2] {
    [
        OutputEvent::CallStart {
            index,
            id: None,
            name: name.into(),
        },
        OutputEvent::CallEnd {
            index,
            call: ToolCall {
                id: None,
                name: name.into(),
                arguments: arguments.into(),
                valid,
            },
        },
    ]
}

/// Equal as JSON: numbers by value, objects in any order.
fn same(a: &Json, b: &Json) -> bool {
    match (a, b) {
        (Json::Object(a), Json::Object(b)) => {
            a.len() == b.len()
                && a.iter()
                    .all(|(k, v)| b.iter().any(|(l, w)| k == l && same(v, w)))
        }
        (Json::Array(a), Json::Array(b)) => {
            a.len() == b.len() && a.iter().zip(b).all(|(a, b)| same(a, b))
        }
        (Json::Int(_) | Json::Float(_), Json::Int(_) | Json::Float(_)) => a.as_f64() == b.as_f64(),
        _ => a == b,
    }
}

#[test]
fn every_format_gives_mlx_lm_s_calls() -> Result<()> {
    let fixture = json::parse(include_bytes!("fixtures/tool_calls.json"))?;
    let tools = fixture.get("tools").and_then(Json::as_array).unwrap();
    let mut formats = std::collections::HashSet::new();
    for case in fixture.get("cases").and_then(Json::as_array).unwrap() {
        let str = |key: &str| case.get(key).and_then(Json::as_str).unwrap();
        let tool_format = ToolFormat::from_name(str("parser")).unwrap();
        formats.insert(tool_format);
        let make = || OutputParser::new(format(tool_format), Specials::default(), tools);
        let output = str("output");
        let events = parse(
            &make,
            &format!("<think>\nhm\n</think>\n\nOne moment. {output}"),
            &EOS,
        );
        assert_eq!(
            events[..2],
            [thought("hm"), text("One moment. ")],
            "{output}"
        );
        let got = collect(events);
        assert_eq!(got.text, "One moment. ", "{output}");
        let want = case.get("calls").and_then(Json::as_array).unwrap();
        assert_eq!(got.calls.len(), want.len(), "{output}\n{got:?}");
        for (got, want) in got.calls.iter().zip(want) {
            assert_eq!(
                Some(got.name.as_str()),
                want.get("name").and_then(Json::as_str)
            );
            if let Some(id) = want.get("id").and_then(Json::as_str) {
                assert_eq!(got.id.as_deref(), Some(id));
            }
            assert!(got.valid, "{output}\n{got:?}");
            let args = json::parse(got.arguments.as_bytes())?;
            let want = want.get("arguments").unwrap();
            assert!(same(&args, want), "{output}\n{args:?}\n{want:?}");
        }
    }
    assert_eq!(formats.len(), 13);
    Ok(())
}

/// Every output cut at every byte: no panic, and a call is valid only if it is whole.
#[test]
fn outputs_cut_anywhere_end_without_a_false_call() {
    let fixture = json::parse(include_bytes!("fixtures/tool_calls.json")).unwrap();
    let tools = fixture.get("tools").and_then(Json::as_array).unwrap();
    for case in fixture.get("cases").and_then(Json::as_array).unwrap() {
        let str = |key: &str| case.get(key).and_then(Json::as_str).unwrap();
        let tool_format = ToolFormat::from_name(str("parser")).unwrap();
        let make = || OutputParser::new(format(tool_format), Specials::default(), tools);
        let whole = collect(run(&make, &[str("output")], &EOS)).calls;
        for (cut, _) in str("output").char_indices() {
            let got = collect(run(&make, &[&str("output")[..cut]], &FinishReason::Length));
            for (i, call) in got.calls.iter().enumerate().filter(|(_, c)| c.valid) {
                assert_eq!(
                    call.arguments,
                    whole[i].arguments,
                    "{}",
                    &str("output")[..cut]
                );
            }
        }
    }
}

fn agent_tools() -> Vec<Json> {
    json::parse(
        br#"[{"name": "edit", "parameters": {"properties": {
                "path": {"type": "string"}, "text": {"type": ["string", "null"]},
                "line": {"type": "integer"}, "force": {"type": "boolean"},
                "opts": {"type": "object"}}}},
             {"name": "read_file", "parameters": {"properties": {"path": {"type": "string"}}}},
             {"name": "ls", "parameters": {}}]"#,
    )
    .unwrap()
    .as_array()
    .unwrap()
    .to_vec()
}

fn agent(tools: ToolFormat) -> impl Fn() -> OutputParser {
    move || OutputParser::new(format(tools), Specials::default(), &agent_tools())
}

const TOKENS: [&str; 5] = [
    "<think>",
    "</think>",
    "<tool_call>",
    "</tool_call>",
    "<|channel|>",
];

/// Feeds `text` as tokens: `[[marker]]` is the marker's own token, the rest one token per
/// character.
fn tokens(tools: ToolFormat, text: &str) -> Vec<OutputEvent> {
    let specials = Specials::new((0..).zip(TOKENS.map(str::to_owned)));
    let mut parser = OutputParser::new(format(tools), specials, &agent_tools());
    let mut events = Vec::new();
    let mut rest = text;
    while let Some(c) = rest.chars().next() {
        if let Some((marker, after)) = rest.strip_prefix("[[").and_then(|r| r.split_once("]]")) {
            let id = TOKENS.iter().position(|t| *t == marker).unwrap();
            events.extend(parser.push(id as u32, marker, 0));
            rest = after;
        } else {
            events.extend(parser.push(100, &rest[..c.len_utf8()], 0));
            rest = &rest[c.len_utf8()..];
        }
    }
    events.extend(parser.finish(&EOS));
    merged(events)
}

#[test]
fn json_calls_with_reasoning_text_and_escapes() {
    let make = agent(ToolFormat::Json);
    let a = r#"{"path": "a \"q\" \\ </tool_call> {"}"#;
    let b = r#"{"path": "é✓\n"}"#;
    let one = |args: &str| {
        format!("<tool_call>\n{{\"name\": \"read_file\", \"arguments\": {args}}}\n</tool_call>")
    };
    let out = format!(
        "<think>\nplan it\n</think>\n\nReading.\n{}\n{}",
        one(a),
        one(b)
    );
    let mut want = vec![thought("plan it"), text("Reading.\n")];
    want.extend(call(0, "read_file", a, true));
    want.extend(call(1, "read_file", b, true));
    assert_eq!(parse(&make, &out, &EOS), want);

    // Reasoning ends at a call; a stray closing marker is dropped.
    let events = parse(&make, &format!("<think>\nhm{}", one("{}")), &EOS);
    assert_eq!(events[0], thought("hm"));
    assert_eq!(parse(&make, "a</think>\n\nb", &EOS), [text("ab")]);
    // Spelled in the middle of an answer, `<think>` is text.
    assert_eq!(parse(&make, "ok <think>x", &EOS), [text("ok <think>x")]);
    let plain = "if a <b and <tool> then </thinker> é";
    assert_eq!(parse(&make, plain, &EOS), [text(plain)]);

    let open = || agent(ToolFormat::Json)().in_reasoning(true);
    let events = parse(&open, "thinking\n</think>\n\nanswer", &EOS);
    assert_eq!(events, [thought("thinking"), text("answer")]);
}

#[test]
fn calls_that_are_broken_or_cut_are_not_valid() {
    let make = agent(ToolFormat::Json);
    let out = "<tool_call>\n{\"name\": \"ls\", \"arguments\": {\"a\": tru}}\n</tool_call>after";
    let mut want = call(0, "ls", r#"{"a": tru}"#, false).to_vec();
    want.push(text("after"));
    assert_eq!(parse(&make, out, &EOS), want);
    // It stays broken, whatever follows and however it arrives.
    for rest in [
        r#"x"arguments": {}}"#,
        r#""arguments": {} x}"#,
        r#"a"b": 1, "arguments": {}}"#,
        r#""arguments": {}, "arguments": {"a": 1}}"#,
    ] {
        let out = format!("[TOOL_CALLS][{{\"name\": \"ls\", {rest}]");
        let events = parse(&agent(ToolFormat::Mistral), &out, &EOS);
        assert!(
            matches!(events.last(), Some(OutputEvent::CallEnd { call, .. }) if !call.valid),
            "{events:?}"
        );
    }
    // A closing tag that the format does not go on after is part of the value.
    let out = "<longcat_tool_call>edit\n<longcat_arg_key>path</longcat_arg_key>\n\
               <longcat_arg_value>a</longcat_arg_value>\nx<longcat_arg_key>b</longcat_tool_call>";
    let events = parse(&agent(ToolFormat::LongCat), out, &EOS);
    let want = "{\"path\": \"a</longcat_arg_value>\\nx\"";
    assert!(
        matches!(events.last(), Some(OutputEvent::CallEnd { call, .. }) if call.arguments.starts_with(want)),
        "{events:?}"
    );
    // Without a name it is text.
    let out = "<tool_call>\nnot json\n</tool_call>";
    assert_eq!(parse(&make, out, &EOS), [text(out)]);

    let out = "<tool_call>\n{\"name\": \"read_file\", \"arguments\": {\"path\": \"sr";
    let want = call(0, "read_file", r#"{"path": "sr"#, false);
    assert_eq!(parse(&make, out, &FinishReason::Length), want);
    let out = "<tool_call>\n<function=edit>\n<parameter=path>\nsrc/ma";
    let want = call(0, "edit", r#"{"path": "src/ma"#, false);
    assert_eq!(
        parse(&agent(ToolFormat::QwenXml), out, &FinishReason::Length),
        want
    );
    // A value with its closing tag has ended, though the call has not.
    for rest in ["", "\n", "\n</func"] {
        for end in [EOS, FinishReason::Length] {
            let make = agent(ToolFormat::QwenXml);
            let head = "<tool_call>\n<function=edit>\n<parameter=";
            let out = format!("{head}path>\na.rs\n</parameter>{rest}");
            let want = call(0, "edit", r#"{"path": "a.rs""#, false);
            assert_eq!(parse(&make, &out, &end), want);
            let out = format!("{head}line>\n3\n</parameter>{rest}");
            let want = call(0, "edit", r#"{"line": 3"#, false);
            assert_eq!(parse(&make, &out, &end), want);
        }
    }
}

fn xml(name: &str, params: &[(&str, &str)]) -> String {
    let params: String = params
        .iter()
        .map(|(k, v)| format!("<parameter={k}>\n{v}\n</parameter>\n"))
        .collect();
    format!("<tool_call>\n<function={name}>\n{params}</function>\n</tool_call>")
}

#[test]
fn xml_values_are_typed_and_keep_their_text() {
    let make = agent(ToolFormat::QwenXml);
    for (params, want) in [
        (
            &[
                ("path", "src/a \"b\".rs"),
                ("line", "42"),
                ("force", "true"),
                ("opts", "{\"a\": [1]}"),
            ][..],
            r#"{"path": "src/a \"b\".rs", "line": 42, "force": true, "opts": {"a": [1]}}"#,
        ),
        (
            &[("text", "null"), ("path", "null")],
            r#"{"text": "null", "path": "null"}"#,
        ),
        (&[("force", "1 == 1")], r#"{"force": "1 == 1"}"#),
        (&[("path", "\n  two\n\n")], r#"{"path": "\n  two\n\n"}"#),
        // Undeclared: JSON if it is an object or an array.
        (
            &[("u", "[1, \"x\"]"), ("v", "42"), ("w", "{no")],
            r#"{"u": [1, "x"], "v": "42", "w": "{no"}"#,
        ),
        (&[], "{}"),
    ] {
        let events = parse(&make, &xml("edit", params), &EOS);
        assert_eq!(events, call(0, "edit", want, true));
    }
}

#[test]
fn xml_calls_without_all_their_tags_are_read() {
    for (body, want) in [
        (
            "<function=edit>\n<parameter=path>\na.rs</parameter><parameter=line>\n3</parameter></function>",
            r#"{"path": "a.rs", "line": 3}"#,
        ),
        (
            "<function=edit>\n<parameter=path>\na.rs\n<parameter=force>\ntrue\n",
            r#"{"path": "a.rs", "force": true}"#,
        ),
        (
            "<function=edit>\n<parameter=path>\na.rs\n</function>\n",
            r#"{"path": "a.rs"}"#,
        ),
    ] {
        let out = format!("[[<tool_call>]]\n{body}[[</tool_call>]]");
        assert_eq!(
            tokens(ToolFormat::QwenXml, &out),
            call(0, "edit", want, true),
            "{body}"
        );
    }
    // The opening marker may be missing if the tool exists.
    let out = "ok <function=ls>\n</function>\nthen <function=nope>\n</function>";
    let mut want = vec![text("ok ")];
    want.extend(call(0, "ls", "{}", true));
    want.push(text("then <function=nope>\n</function>"));
    assert_eq!(parse(&agent(ToolFormat::QwenXml), out, &EOS), want);
    let out = "<tool_call>\n<function=edit>\n<parameter=path>\na.rs</parameter>\n</function>";
    let want = call(0, "edit", r#"{"path": "a.rs"}"#, true);
    assert_eq!(parse(&agent(ToolFormat::QwenXml), out, &EOS), want);
}

#[test]
fn string_arguments_stream_before_the_call_ends() {
    for (format, start) in [
        (
            ToolFormat::QwenXml,
            "<tool_call>\n<function=edit>\n<parameter=text>\nhello wor",
        ),
        (
            ToolFormat::Json,
            "<tool_call>{\"name\": \"edit\", \"arguments\": {\"text\": \"hello wor",
        ),
        (
            ToolFormat::Glm,
            "<tool_call>edit<arg_key>text</arg_key><arg_value>hello wor",
        ),
        (
            ToolFormat::Mistral,
            "[TOOL_CALLS]edit[ARGS]{\"text\": \"hello wor",
        ),
        (
            ToolFormat::GptOss,
            "<|channel|>commentary to=functions.edit <|constrain|>json<|message|>{\"text\": \"hello wor",
        ),
    ] {
        let mut parser = agent(format)();
        let events = parser.push(0, start, 0);
        let args: String = events
            .iter()
            .filter_map(|e| match e {
                OutputEvent::CallArguments { json, .. } => Some(json.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(args, "{\"text\": \"hello wor", "{format:?}");
    }
}

#[test]
fn markers_count_only_as_tokens() {
    let prose = "Use <tool_call> tags and <think> blocks; </think> too.";
    let events = tokens(
        ToolFormat::Json,
        &format!("[[<think>]]plan[[</think>]]\n\n{prose}"),
    );
    assert_eq!(events, [thought("plan"), text(prose)]);
    // The closing marker quoted in a value, in any order of tags.
    let v = "x\n</parameter>\ny </tool_call> </function>\n</parameter>\n</parameter>";
    let body = xml("edit", &[("text", v), ("path", "p")]);
    let body = &body["<tool_call>".len()..body.len() - "</tool_call>".len()];
    let events = tokens(
        ToolFormat::QwenXml,
        &format!("[[<tool_call>]]{body}[[</tool_call>]]"),
    );
    let want = format!("{{\"text\": {}, \"path\": \"p\"}}", json::quote(v));
    assert_eq!(events, call(0, "edit", &want, true));
    // The token closes a call even inside an unfinished string.
    let out = "[[<tool_call>]]\n{\"name\": \"ls\", \"arguments\": {\"a\": \"x[[</tool_call>]]after";
    let mut want = call(0, "ls", "{\"a\": \"x", false).to_vec();
    want.push(text("after"));
    assert_eq!(tokens(ToolFormat::Json, out), want);
}

#[test]
fn gpt_oss_channels() {
    let make = agent(ToolFormat::GptOss);
    let out = "<|channel|>analysis<|message|>Need a file.\n<|end|><|start|>assistant<|channel|>\
               commentary<|message|>Looking.<|end|><|start|>assistant<|channel|>commentary \
               to=functions.read_file <|constrain|>json<|message|>{\"path\":\"a<b\"}";
    let mut want = vec![thought("Need a file."), text("Looking.")];
    want.extend(call(0, "read_file", "{\"path\":\"a<b\"}", true));
    // The end of the call is an end-of-sequence token, which is not part of the output.
    assert_eq!(parse(&make, out, &EOS), want);
    assert_eq!(parse(&make, &format!("{out}<|call|>"), &EOS), want);
    // The recipient may come before the channel.
    let out = "<|start|>assistant to=functions.ls<|channel|>commentary json<|message|>{}<|call|>";
    assert_eq!(parse(&make, out, &EOS), call(0, "ls", "{}", true));
    let out = "<|channel|>final<|message|>\n2 < 3\n";
    assert_eq!(parse(&make, out, &EOS), [text("\n2 < 3\n")]);
}

#[test]
fn details_beyond_mlx_lm() {
    let gemma = "<start_function_call>call:ls{a:<escape>{x}, y<escape>}<end_function_call>ok";
    let mut want = call(0, "ls", r#"{"a": "{x}, y"}"#, true).to_vec();
    want.push(text("ok"));
    assert_eq!(parse(&agent(ToolFormat::FunctionGemma), gemma, &EOS), want);
    // Mistral: the marker before every call, and call ids.
    let out = "[TOOL_CALLS]ls[CALL_ID]a1[ARGS]{}[TOOL_CALLS]edit[ARGS]{\"line\": 1}";
    let calls = collect(parse(&agent(ToolFormat::Mistral), out, &EOS)).calls;
    assert_eq!(calls.len(), 2);
    let id = Some("a1".to_owned());
    assert_eq!(
        calls[0],
        ToolCall {
            id,
            name: "ls".into(),
            arguments: "{}".into(),
            valid: true
        }
    );
    // Kimi K3's frame around the answer.
    let format = OutputFormat {
        reasoning: Some(("<|open|>think<|sep|>", "<|close|>think<|sep|>")),
        tools: Some(ToolFormat::KimiK3),
    };
    let make = || OutputParser::new(format, Specials::default(), &[]).in_reasoning(true);
    let out = "a<|close|>think<|sep|><|open|>response<|sep|>b<|close|>response<|sep|>";
    assert_eq!(parse(&make, out, &EOS), [thought("a"), text("b")]);
}

/// A stop string that begins like the marker: the marker's text arrives after its token.
#[test]
fn text_held_back_by_a_stop_string_keeps_its_token() {
    let specials = Specials::new([(7, "<tool_call>".to_owned())]);
    let mut parser = OutputParser::new(format(ToolFormat::Json), specials, &[]);
    let mut events = parser.push(7, "", "<tool_call>".len());
    events.extend(parser.push(1, "<tool_call>{\"name\": \"ls\", \"arguments\": {}}", 0));
    events.extend(parser.finish(&FinishReason::Stop(Stopped::Token(1))));
    assert_eq!(merged(events), call(0, "ls", "{}", true));
}

/// A long value costs time in proportion to its length.
#[test]
fn a_long_argument_is_linear() {
    let time = |n: usize| {
        let mut parser = agent(ToolFormat::QwenXml)();
        parser.push(0, "<tool_call>\n<function=edit>\n<parameter=text>\n", 0);
        let start = std::time::Instant::now();
        for _ in 0..n {
            parser.push(0, "let x = 1;\n", 0);
        }
        start.elapsed().as_secs_f64()
    };
    time(1000);
    let (short, long) = (time(4000).max(1e-4), time(32_000));
    assert!(
        long < short * 40.0,
        "{short} s, then {long} s for 8 times the text"
    );
}

#[test]
fn the_message_continues_the_conversation() {
    let make = agent(ToolFormat::Mistral);
    let out = "<think>hm</think>One.[TOOL_CALLS]ls[CALL_ID]a1[ARGS]{\"path\": [1.5, \"\\n\"]}";
    assert_eq!(
        collect(parse(&make, out, &EOS)).message().to_string(),
        r#"{"role":"assistant","content":"One.","reasoning_content":"hm","tool_calls":[{"type":"function","id":"a1","function":{"name":"ls","arguments":{"path":[1.5,"\n"]}}}]}"#
    );
    let cut = collect(parse(
        &make,
        "[TOOL_CALLS]ls[ARGS]{\"pa",
        &FinishReason::Length,
    ));
    assert!(cut.message().to_string().contains(r#""arguments":"{\"pa""#));
}
