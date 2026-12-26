//! The grammar of a format's tool calls, from the same tables that read them.

use nuvec::{Error, Result};
use nuvec_io::json::{Json, quote};

use super::calls::{Header, Layout, Name, Shape, Tags, Trim};
use super::markers::Specials;
use super::values::{Type, resolve, types_of};
use super::{CHANNEL, MESSAGE, ToolFormat};

/// How deep a schema may nest where the format has its own way to write values.
const MAX_DEPTH: usize = 32;

/// The calls of `tools` in llguidance's Lark dialect: one, or with `parallel` one or more.
pub(crate) fn tool_grammar(
    format: ToolFormat,
    tools: &[Json],
    parallel: bool,
    specials: &Specials,
) -> Result<String> {
    if tools.is_empty() {
        return Err(Error::InvalidArgument(
            "constraint: no tools to call".into(),
        ));
    }
    let mut lark = Lark {
        specials,
        rules: String::new(),
        count: 0,
    };
    let layout = format.layout();
    let named = |marker: &str| specials.iter().any(|(_, t)| t == marker);
    let as_json = match &layout {
        Some(Layout { shape, .. }) => match shape {
            Shape::Json => true,
            // Mistral's older models write a JSON array.
            Shape::Header(h) => h.open.is_empty() && !named(h.args),
            _ => false,
        },
        None => false,
    };
    let mut calls = Vec::new();
    for tool in tools {
        let tool = Tool::of(tool, as_json)?;
        let call = match &layout {
            _ if as_json => {
                let name = quote(&format!("{},", quote(tool.name)));
                format!(
                    "\"{{\\\"name\\\":\" sp {name} sp \"\\\"arguments\\\":\" sp {} \"}}\"",
                    tool.arguments()
                )
            }
            None => {
                let to = format!(
                    "{CHANNEL}commentary to=functions.{} <|constrain|>json",
                    tool.name
                );
                format!("{} {}", lark.text(&(to + MESSAGE)), tool.arguments())
            }
            Some(layout) => match layout.shape {
                Shape::Header(h) if h.open.is_empty() => {
                    let head = format!("{}{}", tool.name, h.args);
                    format!("{} {}", lark.text(&head), tool.arguments())
                }
                Shape::Header(h) => lark.kimi_k2(h, &tool),
                Shape::Tagged(tags) => lark.tagged(tags, &tool)?,
                _ => match format {
                    ToolFormat::Gemma4 => lark.gemma(&tool, "<|\"|>")?,
                    ToolFormat::FunctionGemma => lark.gemma(&tool, "<escape>")?,
                    _ => lark.pythonic(&tool)?,
                },
            },
        };
        calls.push(lark.rule(&call));
    }
    let call = lark.rule(&calls.join(" | "));
    // Whether each call has the section's markers of its own.
    let (open, close, repeats) = match &layout {
        None => return Ok(lark.finish(&call)),
        Some(l) => (
            l.open,
            l.close,
            match l.shape {
                Shape::Json => true,
                Shape::Header(h) => h.open.is_empty() && !as_json,
                Shape::Tagged(t) => t.call.is_empty() || format == ToolFormat::QwenXml,
                Shape::Whole(_) => format != ToolFormat::Pythonic,
            },
        ),
    };
    // MiniCPM's marker is the start of the tag that names the function.
    let (open, close) = (lark.text(open), lark.text(close));
    let start = if repeats {
        let section = lark.rule(&format!("{open} nl {call} nl {close}"));
        match parallel {
            true => format!("{section} (nl {section})*"),
            false => section,
        }
    } else {
        let (before, between, after) = match format {
            ToolFormat::Pythonic => ("\"[\"", "\", \"", "\"]\""),
            _ if as_json => ("\"[\"", "\", \"", "\"]\""),
            _ => ("nl", "nl", "nl"),
        };
        let more = match parallel {
            true => format!("({between} {call})*"),
            false => String::new(),
        };
        format!("{open} {before} {call} {more} {after} {close}")
    };
    Ok(lark.finish(&start))
}

/// The text of `schema` for llguidance. White space between tokens is a space, or a line break
/// and an indentation: JSON allows any amount, and small models lose themselves in it.
pub(crate) fn json_schema(schema: &Json) -> String {
    let mut fields = match known_formats(schema.clone()) {
        Json::Object(fields) => fields,
        Json::Bool(true) | Json::Null => Vec::new(),
        schema => return schema.to_string(),
    };
    if schema.get("x-guidance").is_none() {
        let pattern = Json::Str(" |\\n[ \\t]{0,64}".into());
        let options = Json::Object(vec![("whitespace_pattern".into(), pattern)]);
        fields.push(("x-guidance".into(), options));
    }
    Json::Object(fields).to_string()
}

/// The formats JSON Schema defines.
const FORMATS: [&str; 19] = [
    "date",
    "date-time",
    "duration",
    "email",
    "hostname",
    "idn-email",
    "idn-hostname",
    "ipv4",
    "ipv6",
    "iri",
    "iri-reference",
    "json-pointer",
    "regex",
    "relative-json-pointer",
    "time",
    "uri",
    "uri-reference",
    "uri-template",
    "uuid",
];

/// `schema` without the formats that are somebody's own: to a validator they are remarks.
fn known_formats(schema: Json) -> Json {
    match schema {
        Json::Object(mut fields) => {
            fields.retain(|(key, value)| {
                key != "format" || value.as_str().is_none_or(|f| FORMATS.contains(&f))
            });
            for (key, value) in &mut fields {
                // These hold values, not schemas.
                if !["const", "enum", "default", "examples"].contains(&key.as_str()) {
                    *value = known_formats(std::mem::replace(value, Json::Null));
                }
            }
            Json::Object(fields)
        }
        Json::Array(items) => Json::Array(items.into_iter().map(known_formats).collect()),
        other => other,
    }
}

/// A tool's name and the schema of its arguments.
struct Tool<'a> {
    name: &'a str,
    schema: Json,
}

const NO_SCHEMA: Json = Json::Null;

impl<'a> Tool<'a> {
    fn of(tool: &'a Json, as_json: bool) -> Result<Self> {
        let tool = tool.get("function").unwrap_or(tool);
        let name = tool.get("name").and_then(Json::as_str).unwrap_or("");
        if name.is_empty() || !as_json && !plain(name) {
            return Err(Error::InvalidArgument(format!(
                "constraint: {name:?} cannot be a tool's name"
            )));
        }
        let schema = tool.get("parameters").or_else(|| tool.get("input_schema"));
        let schema = match schema {
            Some(schema @ Json::Object(fields)) if !fields.is_empty() => {
                let mut fields = fields.clone();
                if schema.get("type").is_none() {
                    fields.insert(0, ("type".into(), Json::Str("object".into())));
                }
                Json::Object(fields)
            }
            _ => object_of("object"),
        };
        Ok(Self { name, schema })
    }

    fn arguments(&self) -> String {
        format!("%json{}", json_schema(&self.schema))
    }

    fn error(&self, at: &str, what: &str) -> Error {
        Error::InvalidArgument(format!(
            "constraint: tool {:?}{at}: {what} cannot be enforced in this model's tool calls",
            self.name
        ))
    }

    /// The parameters in order, and whether each is required.
    fn parameters<'s>(
        &'s self,
        schema: &'s Json,
        at: &str,
    ) -> Result<Vec<(&'s str, &'s Json, bool)>> {
        self.refuse(
            schema,
            at,
            &[
                "anyOf",
                "oneOf",
                "allOf",
                "not",
                "if",
                "patternProperties",
                "propertyNames",
                "minProperties",
                "maxProperties",
                "dependentRequired",
                "dependentSchemas",
                "dependencies",
                "enum",
                "const",
            ],
        )?;
        let properties = schema
            .get("properties")
            .and_then(Json::as_object)
            .unwrap_or(&[]);
        let required = schema
            .get("required")
            .and_then(Json::as_array)
            .unwrap_or(&[]);
        let required: Vec<&str> = required.iter().filter_map(Json::as_str).collect();
        let mut out: Vec<(&str, &Json, bool)> = properties
            .iter()
            .map(|(name, schema)| (name.as_str(), schema, required.contains(&name.as_str())))
            .collect();
        for name in required {
            if !out.iter().any(|p| p.0 == name) {
                out.push((name, &NO_SCHEMA, true));
            }
        }
        match out.iter().find(|p| !plain(p.0)) {
            Some(p) => Err(self.error(at, &format!("the name {:?}", p.0))),
            None => Ok(out),
        }
    }

    fn refuse(&self, schema: &Json, at: &str, keys: &[&str]) -> Result<()> {
        match keys.iter().find(|key| schema.get(key).is_some()) {
            Some(key) => Err(self.error(at, &format!("`{key}`"))),
            None => Ok(()),
        }
    }

    fn resolve<'s>(&'s self, schema: &'s Json, at: &str) -> Result<&'s Json> {
        resolve(&self.schema, schema)
            .ok_or_else(|| self.error(at, &format!("the reference in {schema}")))
    }

    /// `schema` as JSON, with the definitions its references need.
    fn json(&self, schema: &Json) -> String {
        let mut schema = match schema {
            Json::Null => Json::Object(Vec::new()),
            schema => schema.clone(),
        };
        let refers = schema.to_string().contains("\"$ref\"");
        if let (true, Json::Object(fields)) = (refers, &mut schema) {
            for key in ["$defs", "definitions"] {
                if let (None, Some(defs)) =
                    (fields.iter().find(|(k, _)| k == key), self.schema.get(key))
                {
                    fields.push((key.into(), defs.clone()));
                }
            }
        }
        format!("%json{}", json_schema(&schema))
    }
}

/// Whether a name can stand in a tag or before a colon as it is.
fn plain(name: &str) -> bool {
    !name.is_empty()
        && !name.contains(|c: char| c.is_whitespace() || "<>\"'{}[]():=,|&".contains(c))
}

fn object_of(ty: &str) -> Json {
    Json::Object(vec![("type".into(), Json::Str(ty.into()))])
}

/// The JSON type's name in a schema.
fn type_name(ty: Type) -> &'static str {
    match ty {
        Type::Null => "null",
        Type::Bool => "boolean",
        Type::Int => "integer",
        Type::Number => "number",
        Type::Object => "object",
        Type::Array => "array",
        Type::Str => "string",
    }
}

/// The values a schema lists.
fn listed(schema: &Json) -> Option<Vec<&Json>> {
    let values: Vec<&Json> = match (
        schema.get("enum").and_then(Json::as_array),
        schema.get("const"),
    ) {
        (Some(values), _) => values.iter().collect(),
        (None, Some(value)) => vec![value],
        _ => return None,
    };
    (!values.is_empty()).then_some(values)
}

/// How many characters a string of `schema` has, as a regular expression's repetition.
fn count(schema: &Json) -> String {
    let bound = |key| schema.get(key).and_then(Json::as_i64).map(|n| n.max(0));
    match (bound("minLength"), bound("maxLength")) {
        (None, None) => "*".to_owned(),
        (min, None) => format!("{{{},}}", min.unwrap_or(0)),
        (min, Some(max)) => format!("{{{},{max}}}", min.unwrap_or(0)),
    }
}

struct Lark<'a> {
    specials: &'a Specials,
    rules: String,
    count: usize,
}

impl Lark<'_> {
    fn finish(self, start: &str) -> String {
        format!(
            "start: {start}\nnl: \"\\n\"?\nsp: \" \"?\nfree: /(.|\\n)*/\n{}",
            self.rules
        )
    }

    /// Adds a rule and returns its name.
    fn rule(&mut self, body: &str) -> String {
        self.count += 1;
        let name = format!("r{}", self.count);
        self.rules.push_str(&format!("{name}: {body}\n"));
        name
    }

    /// The first added token in `text`: where it starts, its id and its length.
    fn special(&self, text: &str) -> Option<(usize, u32, usize)> {
        self.specials
            .iter()
            .filter_map(|(id, token)| Some((text.find(token)?, id, token.len())))
            .min_by_key(|&(at, _, len)| (at, std::cmp::Reverse(len)))
    }

    /// `text` as it is: added tokens by id, the rest by its characters.
    fn text(&self, mut text: &str) -> String {
        let mut parts = Vec::new();
        while !text.is_empty() {
            let (at, id, len) = self.special(text).unwrap_or((text.len(), 0, 0));
            if at > 0 {
                parts.push(quote(&text[..at]));
            }
            if len > 0 {
                parts.push(format!("<[{id}]>"));
            }
            text = &text[at + len..];
        }
        parts.join(" ")
    }

    /// Text of `schema`'s length without `end` in it, and `end`. `trimmed`: the reader drops
    /// the white space around it.
    fn exactly(&mut self, schema: &Json, end: &str, trimmed: bool) -> String {
        self.count += 1;
        let name = format!("T{}", self.count);
        let spelled: String = end
            .chars()
            .map(|c| format!("\\x{{{:X}}}", u32::from(c)))
            .collect();
        let edges = match trimmed {
            true => " & /(\\S((.|\\n)*\\S)?)?/",
            false => "",
        };
        let text = format!(
            "(/(.|\\n){}/{edges} & ~/(.|\\n)*{spelled}(.|\\n)*/)",
            count(schema)
        );
        let end = self.text(end);
        // An end that is no token belongs to the same terminal, which it ends.
        let (inside, after) = match end.starts_with('"') {
            true => (end, String::new()),
            false => (String::new(), end),
        };
        self.rules.push_str(&format!("{name}: {text} {inside}\n"));
        format!("{name} {after}")
    }

    /// Any text of `schema`'s length up to and including `end`.
    fn until(&mut self, schema: &Json, end: &str, trimmed: bool) -> String {
        if count(schema) != "*" {
            return self.exactly(schema, end, trimmed);
        }
        // A token ends the text by itself; other markers end it where they first occur.
        let line = end.strip_prefix('\n').unwrap_or(end);
        if self.special(line).is_some_and(|(at, ..)| at == 0) {
            return format!("free {}", self.text(line));
        }
        self.count += 1;
        let name = format!("r{}", self.count);
        self.rules
            .push_str(&format!("{name}[suffix={}]: /(.|\\n)*/\n", quote(end)));
        name
    }

    fn kimi_k2(&mut self, header: &Header, tool: &Tool<'_>) -> String {
        format!(
            "{} /[0-9]+/ {} {} {}",
            self.text(&format!("{}functions.{}:", header.open, tool.name)),
            self.text(header.args),
            tool.arguments(),
            self.text(header.close)
        )
    }

    fn tagged(&mut self, tags: &Tags, tool: &Tool<'_>) -> Result<String> {
        let k3 = tags.object.is_some();
        let named = |tag: &str, name: Name, value: &str, end: &str| match name {
            Name::Attribute(key) => format!("{tag} {key}=\"{value}\"{end}"),
            Name::Bare if tag.ends_with(" name=") => format!("{tag}\"{value}\"{end}"),
            Name::Bare => format!("{tag}{value}{end}"),
        };
        // Kimi K3 counts the calls.
        let mut call = if k3 {
            let head = named(tags.call, tags.call_name, tool.name, " index=\"");
            format!(
                "{} /[0-9]+/ {}",
                self.text(&head),
                self.text(&format!("\"{}", tags.call_end))
            )
        } else if tags.call.is_empty() && tags.param.starts_with("<param") {
            // MiniCPM: the section's marker has opened the tag.
            quote(&format!("\"{}\">", tool.name))
        } else {
            self.text(&named(tags.call, tags.call_name, tool.name, tags.call_end))
        };
        for (name, schema, required) in tool.parameters(&tool.schema, "")? {
            let at = format!(", parameter {name:?}");
            let schema = tool.resolve(schema, &at)?;
            let types = types_of(schema);
            let (before, after) = match tags.trim {
                Trim::Line => ("\n", "\n"),
                _ => ("", ""),
            };
            let end = format!("{after}{}", tags.param_close);
            // The value and its end, once for each type where the tag names it.
            let mut forms = Vec::new();
            let text = types.is_empty() || types.contains(&Type::Str);
            if let Some(values) = listed(schema) {
                for value in values {
                    let written = match value {
                        Json::Str(s) => s.clone(),
                        value => value.to_string(),
                    };
                    let ty = types_of(&Json::Object(vec![("const".into(), value.clone())]));
                    forms.push((ty[0], self.text(&(written + &end))));
                }
            } else if text {
                tool.refuse(schema, &at, &["pattern", "allOf", "not", "if"])?;
                forms.push((Type::Str, self.until(schema, &end, tags.trim == Trim::All)));
            } else {
                let kinds = if k3 { &types[..] } else { &types[..1] };
                for &ty in kinds {
                    let schema = if k3 {
                        with_type(schema, ty)
                    } else {
                        schema.clone()
                    };
                    forms.push((ty, format!("{} {}", tool.json(&schema), self.text(&end))));
                }
            }
            let forms: Vec<String> = forms
                .into_iter()
                .map(|(ty, value)| {
                    let mut open = named(tags.param, tags.param_name, name, "");
                    if k3 {
                        let ty = if ty == Type::Int { Type::Number } else { ty };
                        open.push_str(&format!(" type=\"{}\"", type_name(ty)));
                    }
                    open.push_str(tags.param_end);
                    let mut parts = vec![self.text(&open)];
                    if !tags.value.is_empty() {
                        parts.push(format!("nl {}", self.text(tags.value)));
                    }
                    if !before.is_empty() {
                        parts.push(quote(before));
                    }
                    parts.push(value);
                    parts.join(" ")
                })
                .collect();
            let rule = self.rule(&forms.join(" | "));
            let rule = self.rule(&format!("nl {rule}"));
            call.push_str(&format!(" {rule}{}", if required { "" } else { "?" }));
        }
        if !tags.call.is_empty() && !tags.call_close.is_empty() {
            call.push_str(&format!(" nl {}", self.text(tags.call_close)));
        }
        Ok(call)
    }

    /// `items` in order with `between` them; those that are not required may be missing.
    fn list(&mut self, items: &[(String, bool)], between: &str) -> String {
        let mut rest = String::new();
        let mut firsts: Vec<String> = Vec::new();
        let mut optional = true;
        for (item, required) in items.iter().rev() {
            if *required {
                firsts.clear();
                optional = false;
            }
            firsts.push(format!("{item} {rest}"));
            let next = format!("{} {item}", quote(between));
            let next = match required {
                true => format!("{next} {rest}"),
                false => format!("({next})? {rest}"),
            };
            rest = self.rule(&next);
        }
        match (firsts.is_empty(), optional) {
            (true, _) => String::new(),
            (_, true) => format!("({})?", firsts.join(" | ")),
            (_, false) => format!("({})", firsts.join(" | ")),
        }
    }

    fn pythonic(&mut self, tool: &Tool<'_>) -> Result<String> {
        let mut items = Vec::new();
        for (name, schema, required) in tool.parameters(&tool.schema, "")? {
            let schema = tool.resolve(schema, &format!(", parameter {name:?}"))?;
            let value = match types_of(schema)[..] {
                [Type::Bool] if listed(schema).is_none() => "(\"True\" | \"False\")".into(),
                _ => tool.json(schema),
            };
            items.push((
                self.rule(&format!("{} {value}", quote(&format!("{name}=")))),
                required,
            ));
        }
        let list = self.list(&items, ", ");
        Ok(format!(
            "{} {list} \")\"",
            quote(&format!("{}(", tool.name))
        ))
    }

    fn gemma(&mut self, tool: &Tool<'_>, mark: &str) -> Result<String> {
        let args = self.gemma_object(tool, &tool.schema, mark, "", 0)?;
        Ok(format!("{} {args}", quote(&format!("call:{}", tool.name))))
    }

    fn gemma_object(
        &mut self,
        tool: &Tool<'_>,
        schema: &Json,
        mark: &str,
        at: &str,
        depth: usize,
    ) -> Result<String> {
        let mut items = Vec::new();
        for (name, schema, required) in tool.parameters(schema, at)? {
            let value =
                self.gemma_value(tool, schema, mark, &format!("{at}, {name:?}"), depth + 1)?;
            items.push((
                self.rule(&format!("{} {value}", quote(&format!("{name}:")))),
                required,
            ));
        }
        Ok(format!("\"{{\" {} \"}}\"", self.list(&items, ",")))
    }

    /// Bare keys, strings between `mark`s, everything else as JSON.
    fn gemma_value(
        &mut self,
        tool: &Tool<'_>,
        schema: &Json,
        mark: &str,
        at: &str,
        depth: usize,
    ) -> Result<String> {
        if depth > MAX_DEPTH {
            return Err(tool.error(at, "a schema this deep"));
        }
        let schema = tool.resolve(schema, at)?;
        if let Some(values) = listed(schema) {
            let mut out = Vec::new();
            for value in values {
                out.push(match value {
                    Json::Str(s) => self.text(&format!("{mark}{s}{mark}")),
                    Json::Array(_) | Json::Object(_) => {
                        return Err(tool.error(at, "a listed object or array"));
                    }
                    value => quote(&value.to_string()),
                });
            }
            return Ok(format!("({})", out.join(" | ")));
        }
        tool.refuse(schema, at, &["allOf", "not", "if"])?;
        for key in ["anyOf", "oneOf"] {
            if let Some(options) = schema.get(key).and_then(Json::as_array) {
                let options: Result<Vec<String>> = options
                    .iter()
                    .map(|s| self.gemma_value(tool, s, mark, at, depth + 1))
                    .collect();
                return Ok(self.rule(&options?.join(" | ")));
            }
        }
        let types = types_of(schema);
        if types.is_empty() {
            return Ok(self.gemma_any(mark));
        }
        let mut out = Vec::new();
        for ty in types {
            out.push(match ty {
                Type::Str => {
                    tool.refuse(schema, at, &["pattern"])?;
                    format!("{} {}", self.text(mark), self.exactly(schema, mark, false))
                }
                Type::Object if schema.get("properties").is_some() => {
                    self.gemma_object(tool, schema, mark, at, depth)?
                }
                Type::Object => {
                    let value = match schema.get("additionalProperties") {
                        Some(schema @ Json::Object(_)) => {
                            self.gemma_value(tool, schema, mark, at, depth + 1)?
                        }
                        Some(Json::Bool(false)) => String::new(),
                        _ => self.gemma_any(mark),
                    };
                    match value.as_str() {
                        "" => "\"{}\"".into(),
                        value => format!("\"{{\" ({KEY} {value} (\",\" {KEY} {value})*)? \"}}\""),
                    }
                }
                Type::Array => {
                    tool.refuse(
                        schema,
                        at,
                        &[
                            "minItems",
                            "maxItems",
                            "uniqueItems",
                            "prefixItems",
                            "contains",
                        ],
                    )?;
                    let items = schema.get("items").unwrap_or(&NO_SCHEMA);
                    let item = self.gemma_value(tool, items, mark, at, depth + 1)?;
                    format!("\"[\" ({item} (\",\" {item})*)? \"]\"")
                }
                ty => tool.json(&with_type(schema, ty)),
            });
        }
        Ok(self.rule(&out.join(" | ")))
    }

    /// Any value.
    fn gemma_any(&mut self, mark: &str) -> String {
        if !self.rules.contains("\nany: ") {
            let text = self.exactly(&NO_SCHEMA, mark, false);
            let mark = self.text(mark);
            self.rules.push_str(&format!(
                "\nany: {mark} {text} | %json{{\"type\":[\"number\",\"boolean\",\"null\"]}} \
                 | \"{{\" ({KEY} any (\",\" {KEY} any)*)? \"}}\" | \"[\" (any (\",\" any)*)? \"]\"\n"
            ));
        }
        "any".into()
    }
}

/// A bare key and its colon.
const KEY: &str = "/[A-Za-z_][A-Za-z0-9_.\\-]*/ \":\"";

/// `schema` for one of its types.
fn with_type(schema: &Json, ty: Type) -> Json {
    let mut fields = schema.as_object().unwrap_or(&[]).to_vec();
    fields.retain(|(key, _)| key != "type");
    fields.insert(0, ("type".into(), Json::Str(type_name(ty).into())));
    Json::Object(fields)
}
