//! Constraints: every walk a grammar allows gives output that fits it.
#![cfg(feature = "constrain")]

use nuvec_io::json::{self, Json};
use nuvec_lm::constrain::GrammarCompiler;
use nuvec_lm::output::Specials;
use nuvec_lm::{Constraint, FinishReason, Grammar, Output, OutputFormat, OutputParser, ToolFormat};

const EOS: u32 = 256;
const FORMATS: [ToolFormat; 14] = [
    ToolFormat::Json,
    ToolFormat::QwenXml,
    ToolFormat::Glm,
    ToolFormat::LongCat,
    ToolFormat::Mistral,
    ToolFormat::Gemma4,
    ToolFormat::FunctionGemma,
    ToolFormat::KimiK2,
    ToolFormat::KimiK3,
    ToolFormat::MiniMax,
    ToolFormat::MiniCpm,
    ToolFormat::MuseSpark,
    ToolFormat::Pythonic,
    ToolFormat::GptOss,
];
/// The markers that are tokens of their own in the formats' checkpoints.
const SPECIALS: [&str; 39] = [
    "<|eos|>",
    "<think>",
    "</think>",
    "<tool_call>",
    "</tool_call>",
    "<arg_key>",
    "</arg_key>",
    "<arg_value>",
    "</arg_value>",
    "<longcat_tool_call>",
    "</longcat_tool_call>",
    "<longcat_arg_key>",
    "</longcat_arg_key>",
    "<longcat_arg_value>",
    "</longcat_arg_value>",
    "[TOOL_CALLS]",
    "[ARGS]",
    "<|tool_call>",
    "<tool_call|>",
    "<|\"|>",
    "<start_function_call>",
    "<end_function_call>",
    "<escape>",
    "<|tool_calls_section_begin|>",
    "<|tool_calls_section_end|>",
    "<|tool_call_begin|>",
    "<|tool_call_argument_begin|>",
    "<|tool_call_end|>",
    "<|open|>",
    "<|close|>",
    "<|sep|>",
    "<minimax:tool_call>",
    "</minimax:tool_call>",
    "<|tool_call_start|>",
    "<|tool_call_end|>x",
    "<|channel|>",
    "<|message|>",
    "<|constrain|>",
    "<|start|>",
];
/// Ordinary tokens of several bytes, so that a random walk ends its texts soon.
const PIECES: [&str; 19] = [
    "</arg_value>",
    "</longcat_arg_value>",
    "<|close|>argument<|sep|>",
    "<escape>",
    "<|\"|>",
    "\n\n",
    "\"}",
    "\": \"",
    "</parameter>",
    "\n</parameter>",
    "</param>",
    "</atem:parameter>",
    "</",
    "\",",
    "word ",
    "Tōkyō",
    "{\"",
    "<parameter",
    "\n</",
];

/// Bytes, the added tokens and a few longer tokens.
struct Vocab {
    words: Vec<Vec<u8>>,
    specials: Specials,
    compiler: GrammarCompiler,
}

fn vocab(specials: &[&str]) -> Vocab {
    let mut words: Vec<Vec<u8>> = (0..=255).map(|b| vec![b]).collect();
    words.extend(
        specials
            .iter()
            .chain(&PIECES)
            .map(|t| t.as_bytes().to_vec()),
    );
    let named = || (256..).zip(specials.iter().map(|t| (*t).to_owned()));
    let compiler =
        GrammarCompiler::from_vocabulary(words.clone(), Specials::new(named()), &[EOS]).unwrap();
    Vocab {
        words,
        specials: Specials::new(named()),
        compiler,
    }
}

impl Vocab {
    /// The ids of `text`: added tokens, then bytes.
    fn ids(&self, text: &str) -> Vec<u32> {
        let mut ids = Vec::new();
        let mut rest = text.as_bytes();
        while let Some(&byte) = rest.first() {
            let special = (256..256 + SPECIALS.len())
                .filter(|&i| i < self.words.len() && rest.starts_with(&self.words[i]))
                .max_by_key(|&i| self.words[i].len());
            ids.push(special.map_or(u32::from(byte), |i| i as u32));
            rest = &rest[special.map_or(1, |i| self.words[i].len())..];
        }
        ids
    }

    fn text(&self, ids: &[u32]) -> String {
        let bytes = ids.iter().flat_map(|&i| self.words[i as usize].clone());
        String::from_utf8(bytes.collect()).expect("whole characters")
    }

    /// Tokens drawn at random from the masks until the output may end.
    fn walk(&self, constraint: Constraint, seed: u64) -> Option<Vec<u32>> {
        self.try_walk(constraint, seed).unwrap()
    }

    fn try_walk(&self, mut constraint: Constraint, seed: u64) -> nuvec::Result<Option<Vec<u32>>> {
        let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
        let mut ids = Vec::new();
        for _ in 0..3000 {
            if constraint.is_done() {
                return Ok(Some(ids));
            }
            let mask = constraint.mask()?;
            if mask.allows(EOS) {
                return Ok(Some(ids));
            }
            // Plain characters and the longer tokens, so that walks end.
            let allowed: Vec<u32> = (0..self.words.len() as u32)
                .filter(|&i| mask.allows(i) && (i >= 256 || i < 128 && i != 0))
                .collect();
            let long: Vec<u32> = allowed.iter().copied().filter(|&i| i >= 256).collect();
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let from = if long.is_empty() || state.is_multiple_of(4) {
                &allowed
            } else {
                &long
            };
            assert!(!from.is_empty(), "stuck after {:?}", self.text(&ids));
            let id = from[(state >> 8) as usize % from.len()];
            constraint.accept(id)?;
            ids.push(id);
        }
        Ok(None)
    }

    fn parse(&self, format: ToolFormat, tools: &[Json], ids: &[u32]) -> Output {
        let format = OutputFormat {
            reasoning: Some(("<think>", "</think>")),
            tools: Some(format),
        };
        let mut parser = OutputParser::new(format, self.specials.clone(), tools);
        let mut output = Output::default();
        let mut bytes = Vec::new();
        for &id in ids {
            bytes.extend_from_slice(&self.words[id as usize]);
            let text = std::str::from_utf8(&bytes).unwrap_or("").to_owned();
            if !text.is_empty() {
                bytes.clear();
            }
            output.extend(parser.push(id, &text, 0));
        }
        output.extend(parser.finish(&FinishReason::EndOfSequence));
        output
    }
}

/// Whether `value` fits `schema`: the keywords these tests use.
fn fits(value: &Json, schema: &Json, root: &Json) -> bool {
    if let Some(name) = schema.get("$ref").and_then(Json::as_str) {
        let name = name.strip_prefix("#/$defs/").unwrap();
        return fits(value, root.get("$defs").unwrap().get(name).unwrap(), root);
    }
    if let Some(options) = schema.get("anyOf").and_then(Json::as_array) {
        return options.iter().any(|s| fits(value, s, root));
    }
    if let Some(values) = schema.get("enum").and_then(Json::as_array) {
        return values.contains(value);
    }
    let is = |ty: &str| match (ty, value) {
        ("null", Json::Null) | ("boolean", Json::Bool(_)) | ("string", Json::Str(_)) => true,
        ("integer" | "number", Json::Int(_)) | ("number", Json::Float(_)) => true,
        ("object", Json::Object(_)) | ("array", Json::Array(_)) => true,
        // Beyond 64 bits.
        ("integer", Json::Float(f)) => f.fract() == 0.0,
        _ => false,
    };
    let typed = match schema.get("type") {
        Some(Json::Str(ty)) => is(ty),
        Some(Json::Array(types)) => types.iter().any(|t| is(t.as_str().unwrap())),
        _ => true,
    };
    let int = |key| schema.get(key).and_then(Json::as_i64);
    typed
        && value.as_str().is_none_or(|s| {
            let n = s.chars().count() as i64;
            int("minLength").is_none_or(|min| n >= min)
                && int("maxLength").is_none_or(|max| n <= max)
        })
        && value.as_array().is_none_or(|items| {
            let schema = schema.get("items");
            schema.is_none_or(|s| items.iter().all(|i| fits(i, s, root)))
        })
        && value.as_object().is_none_or(|fields| {
            let required = schema
                .get("required")
                .and_then(Json::as_array)
                .unwrap_or(&[]);
            let properties = schema.get("properties");
            required
                .iter()
                .all(|k| value.get(k.as_str().unwrap()).is_some())
                && fields.iter().all(|(key, v)| {
                    properties
                        .and_then(|p| p.get(key))
                        .is_none_or(|s| fits(v, s, root))
                })
        })
}

fn tools() -> Vec<Json> {
    let tools = json::parse(
        r##"[
        {"type": "function", "function": {"name": "get_weather", "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string", "minLength": 1},
                "days": {"type": "integer"},
                "unit": {"enum": ["celsius", "fahrenheit"]},
                "scale": {"type": "number"},
                "metric": {"type": "boolean"},
                "note": {"type": ["string", "null"]},
                "where": {"$ref": "#/$defs/place"},
                "tags": {"type": "array", "items": {"type": "string"}}
            },
            "required": ["city", "where", "unit"],
            "$defs": {"place": {"type": "object",
                "properties": {"lat": {"type": "number"}, "name": {"type": "string"}},
                "required": ["lat"], "additionalProperties": false}}
        }}},
        {"name": "now", "parameters": {"type": "object", "properties": {}, "additionalProperties": false}}
    ]"##
            .as_bytes(),
    );
    tools.unwrap().as_array().unwrap().to_vec()
}

fn schema(tool: &Json) -> &Json {
    let tool = tool.get("function").unwrap_or(tool);
    tool.get("parameters").unwrap()
}

/// Whatever a tool grammar lets a model write, the parser reads as calls of the declared
/// tools with arguments that fit.
#[test]
fn every_format_s_grammar_gives_valid_calls() {
    let tools = tools();
    let new = vocab(&SPECIALS);
    // A checkpoint whose vocabulary has no such tokens; Mistral then writes a JSON array.
    let bare = vocab(&["<|eos|>", "[TOOL_CALLS]"]);
    for format in FORMATS {
        for v in [&new, &bare] {
            for parallel in [false, true] {
                let grammar = Grammar::ToolCalls {
                    format,
                    tools: tools.clone(),
                    parallel,
                    required: true,
                };
                let constraint = v.compiler.compile(&grammar).unwrap();
                let (mut ended, mut most, mut names) = (0, 0, [0, 0]);
                for seed in 0..60 {
                    let Some(ids) = v.walk(constraint.clone(), seed) else {
                        continue;
                    };
                    ended += 1;
                    let output = v.parse(format, &tools, &ids);
                    let text = v.text(&ids);
                    assert!(!output.calls.is_empty(), "{format:?}: no call in {text:?}");
                    assert_eq!(output.text.trim(), "", "{format:?}: {text:?}");
                    for call in &output.calls {
                        assert!(call.valid, "{format:?}: {call:?} of {text:?}");
                        let i = usize::from(call.name == "now");
                        names[i] += 1;
                        let arguments = json::parse(call.arguments.as_bytes()).unwrap();
                        let schema = schema(&tools[i]);
                        assert!(
                            fits(&arguments, schema, schema),
                            "{format:?}: {:?} of {text:?} {}",
                            output.calls,
                            v.words.len()
                        );
                    }
                    most = most.max(output.calls.len());
                }
                assert!(ended > 30, "{format:?}: {ended} walks ended");
                assert!(names[0] > 0 && names[1] > 0, "{format:?}: {names:?}");
                assert!(parallel || most == 1, "{format:?}");
            }
        }
    }
}

/// Text and reasoning are free; from its first token on a call fits its schema.
#[test]
fn a_call_is_held_to_its_schema_where_it_starts() {
    let v = vocab(&SPECIALS);
    let tools = tools();
    let (open, close) = (v.ids("<think>"), v.ids("</think>"));
    let mut left_open = 0;
    for format in FORMATS {
        let grammar = |required| Grammar::ToolCalls {
            format,
            tools: tools.clone(),
            parallel: true,
            required,
        };
        let auto = match v.compiler.compile(&grammar(false)) {
            Ok(c) => c.after_reasoning(&open, &close, false),
            Err(e) => {
                assert!(e.to_string().contains("only be required"), "{e}");
                continue;
            }
        };
        left_open += 1;
        let mut ended = 0;
        for seed in 0..20 {
            let Some(call) = v.walk(v.compiler.compile(&grammar(true)).unwrap(), seed) else {
                continue;
            };
            ended += 1;
            // A marker inside the reasoning is the reasoning's.
            let mut ids = v.ids("Let me see. <think>a ");
            ids.push(call[0]);
            ids.extend(v.ids(" b</think>So:\n"));
            let start = ids.len();
            ids.extend(&call);
            let (mut c, mut strict) = (auto.clone(), v.compiler.compile(&grammar(true)).unwrap());
            for (i, &id) in ids.iter().enumerate() {
                let mask = c.mask().unwrap();
                assert!(mask.allows(id), "{format:?}: {:?}", v.text(&ids[..=i]));
                if i > start {
                    assert_eq!(mask, strict.mask().unwrap(), "{format:?}");
                }
                if i >= start {
                    strict.accept(id).unwrap();
                }
                c.accept(id).unwrap();
            }
        }
        assert!(ended > 5, "{format:?}");
        // Text alone may end anywhere.
        let mut c = auto;
        for id in v.ids("no call") {
            assert!(c.mask().unwrap().allows(EOS));
            c.accept(id).unwrap();
        }
        assert!(c.mask().unwrap().allows(EOS));
    }
    assert!(left_open >= 9, "{left_open} of {}", FORMATS.len());
}

/// The grammars take what mlx-lm's parsers read.
#[test]
fn mlx_lm_s_outputs_are_allowed() {
    let text = include_str!("fixtures/tool_calls.json");
    let fixture = json::parse(text.as_bytes()).unwrap();
    let tools = fixture.get("tools").unwrap().as_array().unwrap();
    let v = vocab(&SPECIALS);
    let mut read = std::collections::BTreeSet::new();
    for case in fixture.get("cases").unwrap().as_array().unwrap() {
        let name = case.get("parser").and_then(Json::as_str).unwrap();
        let grammar = Grammar::ToolCalls {
            format: ToolFormat::from_name(name).unwrap(),
            tools: tools.to_vec(),
            parallel: true,
            required: true,
        };
        let mut constraint = v.compiler.compile(&grammar).unwrap();
        let output = case.get("output").and_then(Json::as_str).unwrap();
        let ids = v.ids(output);
        let taken = ids
            .iter()
            .take_while(|&&id| constraint.accept(id).is_ok())
            .count();
        if taken == ids.len()
            && (constraint.is_done() || constraint.mask().is_ok_and(|m| m.allows(EOS)))
        {
            read.insert(name.to_owned());
        } else {
            println!(
                "{name}: {:?} / {:?}",
                v.text(&ids[..taken]),
                v.text(&ids[taken..])
            );
        }
    }
    println!("{read:?}");
    assert!(read.len() >= 10, "{read:?}");
}

#[test]
fn json_schemas_regexes_and_lark_grammars_hold() {
    let v = vocab(&SPECIALS);
    let tools = tools();
    let root = schema(&tools[0]);
    let constraint = v
        .compiler
        .compile(&Grammar::JsonSchema(root.clone()))
        .unwrap();
    let mut ended = 0;
    for seed in 0..60 {
        if let Some(ids) = v.walk(constraint.clone(), seed) {
            let text = v.text(&ids);
            let value = json::parse(text.as_bytes()).unwrap();
            assert!(fits(&value, root, root), "{text}");
            // Strings escape theirs, so these would be between tokens.
            assert!(!text.contains("\n\n"), "{text:?}");
            ended += 1;
        }
    }
    assert!(ended > 30, "{ended}");
    for grammar in [
        Grammar::Regex("[0-9]{4}-[0-9]{2}".into()),
        Grammar::Lark("start: YEAR \"-\" MONTH\nYEAR: /[0-9]{4}/\nMONTH: /[0-9]{2}/".into()),
    ] {
        let constraint = v.compiler.compile(&grammar).unwrap();
        for seed in 0..10 {
            let text = v.text(&v.walk(constraint.clone(), seed).unwrap());
            assert!(text.len() == 7 && text.as_bytes()[4] == b'-', "{text}");
        }
        let mut constraint = constraint.clone();
        assert!(constraint.accept(u32::from(b'a')).is_err());
    }
}

#[test]
fn what_cannot_be_enforced_is_refused_by_name() {
    let v = vocab(&SPECIALS);
    let refused = |grammar: Grammar, name: &str| {
        let error = v.compiler.compile(&grammar).unwrap_err().to_string();
        assert!(error.contains(name), "{error}");
    };
    let schema = |s: &str| Grammar::json_schema(s).unwrap();
    refused(
        schema(r#"{"type": "array", "uniqueItems": true}"#),
        "uniqueItems",
    );
    refused(schema(r#"{"type": "strin"}"#), "strin");
    refused(schema(r#"{"type": "string", "format": "regex"}"#), "regex");
    // A format that JSON Schema does not define asks for nothing, and a value is no schema.
    let own = r#"{"type": "string", "format": "topic", "maxLength": 3}"#;
    assert!(v.compiler.compile(&schema(own)).is_ok());
    let value = r#"{"const": {"format": "topic"}}"#;
    let walked = v
        .walk(v.compiler.compile(&schema(value)).unwrap(), 1)
        .unwrap();
    assert!(v.text(&walked).contains("topic"));
    // Nothing fits a schema that is only itself.
    refused(schema(r##"{"$ref": "#"}"##), "no token");
    refused(Grammar::Regex("(".into()), "constraint");
    refused(Grammar::Lark("start: missing".into()), "missing");
    let tool = |format, tool: &str| Grammar::ToolCalls {
        format,
        tools: vec![json::parse(tool.as_bytes()).unwrap()],
        parallel: false,
        required: true,
    };
    let pattern = r#"{"name": "f", "parameters": {"properties": {"x": {"type": "string", "pattern": "^a"}}}}"#;
    refused(tool(ToolFormat::QwenXml, pattern), "`pattern`");
    v.compiler
        .compile(&tool(ToolFormat::Json, pattern))
        .unwrap();
    refused(tool(ToolFormat::QwenXml, r#"{"name": "a b"}"#), "\"a b\"");
    refused(
        Grammar::ToolCalls {
            format: ToolFormat::Json,
            tools: Vec::new(),
            parallel: false,
            required: true,
        },
        "no tools",
    );
}

/// Reasoning is free, and the grammar holds after it.
#[test]
fn the_grammar_applies_after_the_reasoning() {
    let v = vocab(&SPECIALS);
    let (open, close) = (v.ids("<think>"), v.ids("</think>"));
    let grammar = Grammar::Regex("[ab]+c".into());
    let new = || v.compiler.compile(&grammar).unwrap();
    let run = |mut c: Constraint, text: &str| -> Result<Constraint, usize> {
        for (i, id) in v.ids(text).into_iter().enumerate() {
            let allowed = c.mask().unwrap().allows(id);
            assert_eq!(c.accept(id).is_ok(), allowed, "{text:?} at {i}");
            if !allowed {
                return Err(i);
            }
        }
        Ok(c)
    };
    let free = |inside| new().after_reasoning(&open, &close, inside);
    assert!(
        run(free(false), "<think>x\n</think>\nabc")
            .unwrap()
            .is_done()
    );
    assert!(
        run(free(false), "abc").unwrap().is_done(),
        "reasoning is optional"
    );
    assert!(run(free(true), "x<think>\n</think>ac").unwrap().is_done());
    assert_eq!(run(free(false), "x").unwrap_err(), 0);
    assert_eq!(run(new(), "<think>").unwrap_err(), 0);
    assert_eq!(
        run(free(false), "<think></think>\n\nac").unwrap_err(),
        3,
        "one break"
    );
    // Reasoning cannot end the output.
    let mut inside = run(free(false), "<think>x").unwrap();
    assert!(!inside.mask().unwrap().allows(EOS) && !inside.is_done());
    // The markers may share their start with the answer (gpt-oss's channels).
    let grammar = Grammar::Lark(format!(
        "start: <[{}]> \"commentary\"",
        v.ids("<|channel|>")[0]
    ));
    let shared = || {
        v.compiler.compile(&grammar).unwrap().after_reasoning(
            &v.ids("<|channel|>an"),
            &v.ids("<|start|>assistant"),
            false,
        )
    };
    assert!(run(shared(), "<|channel|>commentary").unwrap().is_done());
    let after = "<|channel|>analysis<|start|>assistant<|channel|>commentary";
    assert!(run(shared(), after).unwrap().is_done());
    assert!(run(shared(), "<|channel|>b").is_err());
}

/// A constrained generation obeys its grammar and otherwise chooses what an unconstrained one
/// chooses: the best allowed token of the same logits.
#[test]
fn generation_follows_the_grammar() {
    use nuvec_lm::{GenerateOptions, Sampler, Stop, generate};
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/qwen3_f32");
    nuvec::with_stream(nuvec::Device::cpu(), || {
        let model = nuvec_lm::load_model(dir).unwrap();
        let vocab = model.config.vocab_size as u32;
        // Token n is the character n of this alphabet; the last one ends the output.
        let char_of = |id: u32| char::from_u32(0x4e00 + id).unwrap();
        let words = (0..vocab)
            .map(|id| char_of(id).to_string().into_bytes())
            .collect();
        let compiler =
            GrammarCompiler::from_vocabulary(words, Specials::default(), &[vocab - 1]).unwrap();
        let regex = |from: u32, to: u32, n: usize| {
            Grammar::Regex(format!("[{}-{}]{{{n}}}", char_of(from), char_of(to)))
        };
        let options = |grammar: &Grammar, max_tokens, temperature| GenerateOptions {
            max_tokens,
            seed: Some(3),
            sampler: Sampler {
                temperature,
                ..Sampler::default()
            },
            constraint: Some(compiler.compile(grammar).unwrap()),
            ..GenerateOptions::default()
        };
        let prompt = [5u32, 9, 2, 40, 7];
        let run = |options: GenerateOptions| {
            let mut stream = generate(&model, &prompt, options).unwrap();
            let ids: Vec<u32> = stream.by_ref().map(Result::unwrap).collect();
            (ids, stream.finish_reason().cloned().unwrap())
        };
        let free = run(GenerateOptions {
            max_tokens: 12,
            ..GenerateOptions::default()
        });
        let any = options(&regex(0, vocab - 2, 12), 12, 0.0);
        assert_eq!(run(any).0, free.0, "a grammar that allows everything");
        for temperature in [0.0, 1.0] {
            let (ids, reason) = run(options(&regex(20, 25, 6), 50, temperature));
            assert_eq!((ids.len(), reason), (6, FinishReason::EndOfSequence));
            assert!(ids.iter().all(|id| (20..=25).contains(id)), "{ids:?}");
        }
        // Greedy: each token is the best allowed one after those before it.
        let (ids, _) = run(options(&regex(20, 25, 6), 50, 0.0));
        for n in 0..ids.len() {
            let all: Vec<u32> = prompt.iter().chain(&ids[..n]).copied().collect();
            let logits = model.forward(
                &nuvec::Array::from_slice(&all, [1, all.len() as i32]),
                &mut model.new_cache(),
            );
            let row = logits.reshape([-1, vocab as i32]).to_vec::<f32>().unwrap();
            let last = &row[row.len() - vocab as usize..];
            let best =
                (20..=25).max_by(|&a: &u32, &b| last[a as usize].total_cmp(&last[b as usize]));
            assert_eq!(best, Some(ids[n]), "token {n}");
        }
        let (ids, reason) = run(options(&regex(20, 25, 6), 4, 0.0));
        assert_eq!((ids.len(), reason), (4, FinishReason::Length));
        let stop = GenerateOptions {
            stop: Stop::tokens([ids[2]]),
            ..options(&regex(20, 25, 6), 50, 0.0)
        };
        assert!(matches!(run(stop).1, FinishReason::Stop(_)));
        // What cannot apply a constraint says so.
        let refused = GenerateOptions {
            min_tokens: 2,
            ..options(&regex(20, 25, 6), 50, 0.0)
        };
        let error = generate(&model, &prompt, refused).unwrap_err().to_string();
        assert!(error.contains("min_tokens"), "{error}");
        // In a batch, next to requests without a grammar and one whose grammar has nothing the
        // model could write, each gives what it gives alone.
        let stuck = {
            let words = (0..vocab).map(|id| vec![b'a' + (id % 26) as u8]).collect();
            let other = GrammarCompiler::from_vocabulary(words, Specials::default(), &[]).unwrap();
            let mut constraint = other.compile(&Grammar::Regex("ab".into())).unwrap();
            constraint.accept(0).unwrap();
            constraint.accept(1).unwrap();
            constraint
        };
        assert!(stuck.is_done());
        let exact = |options| GenerateOptions {
            row_exact: true,
            ..options
        };
        let requests = [
            options(&regex(20, 25, 6), 50, 0.0),
            GenerateOptions {
                max_tokens: 9,
                ..GenerateOptions::default()
            },
            options(&regex(20, 25, 9), 50, 1.0),
            GenerateOptions {
                constraint: Some(stuck),
                ..GenerateOptions::default()
            },
            options(&regex(30, 60, 20), 7, 1.0),
            GenerateOptions {
                seed: Some(5),
                max_tokens: 30,
                sampler: Sampler {
                    temperature: 0.7,
                    ..Sampler::default()
                },
                ..GenerateOptions::default()
            },
        ]
        .map(exact);
        let mut batcher = nuvec_lm::Batcher::new(
            &model,
            nuvec_lm::BatcherOptions {
                max_batch: 5,
                ..Default::default()
            },
        )
        .unwrap();
        for options in &requests {
            batcher.submit(prompt.to_vec(), options.clone()).unwrap();
        }
        let mut got = vec![(Vec::new(), None); requests.len()];
        while batcher.is_busy() {
            for event in batcher.step() {
                match event {
                    nuvec_lm::Event::Token { id, token } => got[id].0.push(token),
                    nuvec_lm::Event::Finished { id, reason, .. } => got[id].1 = Some(reason),
                }
            }
        }
        for (i, (options, (ids, reason))) in requests.into_iter().zip(got).enumerate() {
            let reason = reason.unwrap();
            if i == 3 {
                assert!(matches!(reason, FinishReason::Error(_)), "{reason:?}");
                assert!(ids.is_empty());
                continue;
            }
            assert_eq!((ids, reason), run(options), "request {i}");
        }
    });
}

/// Whatever a client sends ends with a constraint or an error, soon.
#[test]
fn hostile_grammars_end() {
    let v = vocab(&SPECIALS);
    let schema = |s: String| Grammar::json_schema(&s);
    // Each definition twice the one before it.
    let doubled: Vec<String> = (0..40)
        .map(|i| {
            let next = format!("{{\"$ref\": \"#/$defs/d{}\"}}", i + 1);
            format!("\"d{i}\": {{\"type\": \"object\", \"properties\": {{\"a\": {next}, \"b\": {next}}}, \"required\": [\"a\", \"b\"]}}")
        })
        .collect();
    let laughs = format!(
        "{{\"$defs\": {{{}, \"d40\": {{\"type\": \"null\"}}}}, \"$ref\": \"#/$defs/d0\"}}",
        doubled.join(", ")
    );
    let either: Vec<String> = (0..2000)
        .map(|i| format!("{{\"properties\": {{\"k{i}\": {{\"type\": \"string\"}}}}}}"))
        .collect();
    let nested =
        |open: &str, close: &str, n: usize| format!("{}{{}}{}", open.repeat(n), close.repeat(n));
    let grammars: Vec<(&str, nuvec::Result<Grammar>)> = vec![
        ("doubling", schema(laughs)),
        (
            "a recursion",
            schema(r##"{"properties": {"a": {"$ref": "#"}}}"##.into()),
        ),
        ("deep", schema(nested(r#"{"items": "#, "}", 100))),
        ("too deep", schema(nested(r#"{"items": "#, "}", 100_000))),
        (
            "many choices",
            schema(format!("{{\"anyOf\": [{}]}}", either.join(", "))),
        ),
        (
            "long",
            schema(r#"{"type": "string", "minLength": 1000000000}"#.into()),
        ),
        (
            "many items",
            schema(r#"{"type": "array", "minItems": 1000000000}"#.into()),
        ),
        (
            "backtracking",
            schema(r#"{"type": "string", "pattern": "^(a+)+(b|a)*(a|aa)+$"}"#.into()),
        ),
        (
            "repetition",
            Ok(Grammar::Regex("((a{1000}){1000}){1000}".into())),
        ),
        ("states", Ok(Grammar::Regex("(a|b)*a(a|b){60}".into()))),
        ("groups", Ok(Grammar::Regex("(".repeat(100_000)))),
        (
            "ambiguity",
            Ok(Grammar::Lark("start: start start | \"a\" | \"\"".into())),
        ),
    ];
    for (what, grammar) in grammars {
        let started = std::time::Instant::now();
        let end = match grammar.and_then(|g| v.compiler.compile(&g)) {
            Ok(constraint) => match v.try_walk(constraint, 7) {
                Ok(Some(_)) => "walked".to_owned(),
                Ok(None) => "stopped".to_owned(),
                Err(e) => format!("ended by {e}"),
            },
            Err(e) => format!(
                "refused by {}",
                &e.to_string()[..e.to_string().len().min(120)]
            ),
        };
        let took = started.elapsed();
        println!("{what}: {end} after {took:?}");
        assert!(took.as_secs() < 20, "{what}: {end} after {took:?}");
    }
}
