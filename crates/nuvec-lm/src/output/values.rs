//! Argument values: the types a tool's schema declares, and the JSON of a value written as
//! plain text, as JSON or as a Python literal.

use nuvec_io::json::{self, Json, quote};

/// How deep a Python literal may nest, and how many references may follow each other.
const MAX_DEPTH: usize = 64;

/// The tools of a request, as passed to the chat template: `{"type": "function", "function":
/// {"name", "parameters"}}` or the inner object alone.
#[derive(Debug, Clone, Default)]
pub(super) struct Tools(Vec<(String, Json)>);

impl Tools {
    pub(super) fn new(tools: &[Json]) -> Self {
        let read = |tool: &Json| {
            let tool = tool.get("function").unwrap_or(tool);
            let schema = tool.get("parameters").or_else(|| tool.get("input_schema"));
            Some((
                tool.get("name")?.as_str()?.to_owned(),
                schema.cloned().unwrap_or(Json::Null),
            ))
        };
        Self(tools.iter().filter_map(read).collect())
    }

    pub(super) fn declares(&self, name: &str) -> bool {
        self.0.iter().any(|(n, _)| n == name)
    }

    /// The types the schema allows for `tool`'s parameter `key`; empty if it names none.
    pub(super) fn types(&self, tool: &str, key: &str) -> Vec<Type> {
        let root = self.0.iter().find(|(n, _)| n == tool).map(|(_, s)| s);
        root.and_then(|root| resolve(root, root.get("properties")?.get(key)?))
            .map_or_else(Vec::new, types_of)
    }
}

/// `schema`, or what its `$ref` into `root` points to; `None` if that is nothing.
pub(super) fn resolve<'a>(root: &'a Json, mut schema: &'a Json) -> Option<&'a Json> {
    for _ in 0..MAX_DEPTH {
        let Some(target) = schema.get("$ref").and_then(Json::as_str) else {
            return Some(schema);
        };
        let path = target.strip_prefix('#')?.split('/').skip(1);
        schema = path.into_iter().try_fold(root, |at, key| {
            at.get(&key.replace("~1", "/").replace("~0", "~"))
        })?;
    }
    None
}

/// The types `schema` allows, in the order values are tried; empty if it names none.
pub(super) fn types_of(schema: &Json) -> Vec<Type> {
    let mut types = Vec::new();
    collect(schema, 0, &mut types);
    types.sort_unstable();
    types.dedup();
    types
}

/// A JSON type, in the order values are tried.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Type {
    Null,
    Bool,
    Int,
    Number,
    Object,
    Array,
    Str,
}

impl Type {
    /// A type by its name in a schema, with the other names Qwen's and MiniMax's parsers know.
    pub(super) fn named(name: &str) -> Option<Self> {
        let name = name.trim().to_ascii_lowercase();
        let starts = |prefixes: &[&str]| prefixes.iter().any(|p| name.starts_with(p));
        Some(match name.as_str() {
            "null" => Self::Null,
            "string" | "str" | "text" | "varchar" | "char" | "enum" => Self::Str,
            "boolean" | "bool" | "binary" => Self::Bool,
            "object" => Self::Object,
            "array" | "arr" => Self::Array,
            _ if starts(&["int", "uint", "long", "short", "unsigned"]) => Self::Int,
            _ if starts(&["num", "float", "double"]) => Self::Number,
            _ if starts(&["dict"]) => Self::Object,
            _ if starts(&["list"]) => Self::Array,
            _ => return None,
        })
    }
}

fn collect(schema: &Json, depth: usize, out: &mut Vec<Type>) {
    match schema.get("type") {
        Some(Json::Str(t)) => out.extend(Type::named(t)),
        Some(Json::Array(list)) => {
            out.extend(list.iter().filter_map(Json::as_str).filter_map(Type::named));
        }
        _ => {}
    }
    let listed = schema.get("enum").and_then(Json::as_array).unwrap_or(&[]);
    for value in listed.iter().chain(schema.get("const")) {
        out.push(match value {
            Json::Null => Type::Null,
            Json::Bool(_) => Type::Bool,
            Json::Int(_) => Type::Int,
            Json::Float(_) => Type::Number,
            Json::Str(_) => Type::Str,
            Json::Array(_) => Type::Array,
            Json::Object(_) => Type::Object,
        });
    }
    if depth < 8 {
        for key in ["anyOf", "oneOf", "allOf"] {
            for schema in schema.get(key).and_then(Json::as_array).unwrap_or(&[]) {
                collect(schema, depth + 1, out);
            }
        }
    }
}

/// What a value is whose type the schema does not name.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Undeclared {
    /// Text.
    Text,
    /// JSON if it is an object or an array, text otherwise.
    Container,
    /// Whatever JSON or Python literal it reads as, text otherwise.
    Literal,
}

/// `text` as JSON of one of `types`; a value that fits none stays a string.
pub(super) fn coerce(text: &str, types: &[Type], undeclared: Undeclared) -> String {
    let t = text.trim();
    let container = |want: Type| {
        let value = literal(t)?;
        value
            .starts_with(if want == Type::Object { '{' } else { '[' })
            .then_some(value)
    };
    if types.is_empty() {
        let value = match undeclared {
            Undeclared::Text => None,
            Undeclared::Container => json::parse(t.as_bytes())
                .ok()
                .filter(|v| matches!(v, Json::Object(_) | Json::Array(_)))
                .map(|_| t.to_owned()),
            Undeclared::Literal => literal(t),
        };
        return value.unwrap_or_else(|| quote(text));
    }
    for ty in types {
        let value = match ty {
            Type::Null => (t.eq_ignore_ascii_case("null") || t == "None").then(|| "null".into()),
            Type::Bool if t.eq_ignore_ascii_case("true") => Some("true".into()),
            Type::Bool if t.eq_ignore_ascii_case("false") => Some("false".into()),
            Type::Bool => None,
            Type::Int => whole(t),
            Type::Number => number(t).map(|n| whole(t).unwrap_or(n)),
            Type::Object | Type::Array => container(*ty),
            Type::Str => None,
        };
        if let Some(value) = value {
            return value;
        }
    }
    quote(text)
}

/// `t` as a JSON number, spelled as it is where JSON allows it.
fn number(t: &str) -> Option<String> {
    if matches!(json::parse(t.as_bytes()), Ok(Json::Int(_) | Json::Float(_))) {
        return Some(t.to_owned());
    }
    // Digits, a point and an exponent only: `inf` and `nan` have no JSON.
    if !t.starts_with(|c: char| c.is_ascii_digit() || "+-.".contains(c))
        || !t.ends_with(|c: char| c.is_ascii_digit() || c == '.')
    {
        return None;
    }
    let x: f64 = t.parse().ok()?;
    x.is_finite().then(|| format!("{x:?}"))
}

/// `t` as a JSON integer: digits of any length, or a number without a fraction.
fn whole(t: &str) -> Option<String> {
    let t = t.strip_prefix('+').unwrap_or(t);
    let digits = t.strip_prefix('-').unwrap_or(t);
    if !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()) {
        return (digits.len() == 1 || !digits.starts_with('0')).then(|| t.to_owned());
    }
    let x: f64 = number(t)?.parse().ok()?;
    (x.fract() == 0.0 && x.abs() < 9.0e15).then(|| format!("{}", x as i64))
}

/// The JSON of `t` if it is JSON (kept as written) or a Python literal.
pub(super) fn literal(t: &str) -> Option<String> {
    if json::parse(t.as_bytes()).is_ok() {
        return Some(t.to_owned());
    }
    let mut c = Cursor::new(t);
    let value = c.literal(0)?;
    c.ws();
    c.rest().is_empty().then_some(value)
}

/// Whether `raw` is a JSON object.
pub(super) fn is_object(raw: &str) -> bool {
    matches!(json::parse(raw.as_bytes()), Ok(Json::Object(_)))
}

/// Reads literals off the front of a text and writes them as JSON.
pub(super) struct Cursor<'a> {
    s: &'a str,
    i: usize,
}

impl<'a> Cursor<'a> {
    pub(super) fn new(s: &'a str) -> Self {
        Self { s, i: 0 }
    }

    pub(super) fn rest(&self) -> &'a str {
        &self.s[self.i..]
    }

    fn peek(&self) -> Option<char> {
        self.rest().chars().next()
    }

    pub(super) fn ws(&mut self) {
        self.i = self.s.len() - self.rest().trim_start().len();
    }

    /// Skips white space, then `token` if it comes next.
    pub(super) fn eat(&mut self, token: &str) -> bool {
        self.ws();
        let hit = self.rest().starts_with(token);
        if hit {
            self.i += token.len();
        }
        hit
    }

    /// Skips white space and takes the characters that match, if any do.
    pub(super) fn word(&mut self, matches: impl Fn(char) -> bool) -> Option<&'a str> {
        self.ws();
        let rest = self.rest();
        let n = rest.find(|c| !matches(c)).unwrap_or(rest.len());
        self.i += n;
        (n > 0).then_some(&rest[..n])
    }

    /// Everything before the first of `ends`, trimmed (to the end without one).
    pub(super) fn until(&mut self, ends: &[char]) -> &'a str {
        let rest = self.rest();
        let n = rest.find(|c| ends.contains(&c)).unwrap_or(rest.len());
        self.i += n;
        rest[..n].trim()
    }

    /// Everything before `end`, which is skipped.
    pub(super) fn through(&mut self, end: &str) -> Option<&'a str> {
        let rest = self.rest();
        let n = rest.find(end)?;
        self.i += n + end.len();
        Some(&rest[..n])
    }

    /// A Python literal; also JSON's `true`, `false` and `null`, which templates write inside
    /// containers.
    pub(super) fn literal(&mut self, depth: usize) -> Option<String> {
        if depth > MAX_DEPTH {
            return None;
        }
        self.ws();
        match self.peek()? {
            '\'' | '"' => self.string().map(|s| quote(&s)),
            open @ ('[' | '(') => {
                self.i += 1;
                let close = if open == '[' { "]" } else { ")" };
                let mut out = Vec::new();
                while !self.eat(close) {
                    out.push(self.literal(depth + 1)?);
                    if !self.eat(",") {
                        self.eat(close).then_some(())?;
                        break;
                    }
                }
                Some(format!("[{}]", out.join(", ")))
            }
            '{' => {
                self.i += 1;
                let mut out = Vec::new();
                while !self.eat("}") {
                    let key = self.literal(depth + 1)?;
                    // JSON keys are strings.
                    let key = match key.chars().next()? {
                        '"' => key,
                        '[' | '{' => return None,
                        _ => quote(&key),
                    };
                    self.eat(":").then_some(())?;
                    out.push(format!("{key}: {}", self.literal(depth + 1)?));
                    if !self.eat(",") {
                        self.eat("}").then_some(())?;
                        break;
                    }
                }
                Some(format!("{{{}}}", out.join(", ")))
            }
            _ => {
                let word = self.word(|c| c.is_alphanumeric() || "+-._".contains(c))?;
                match word {
                    "None" | "null" => Some("null".into()),
                    "True" | "true" => Some("true".into()),
                    "False" | "false" => Some("false".into()),
                    _ if word.contains(['.', 'e', 'E']) => number(word),
                    _ => whole(word),
                }
            }
        }
    }

    /// A quoted string with Python's escapes.
    fn string(&mut self) -> Option<String> {
        let rest = self.rest();
        let mark = rest.chars().next()?;
        let mut chars = rest.char_indices().skip(1);
        let mut out = String::new();
        while let Some((at, c)) = chars.next() {
            if c == mark {
                self.i += at + 1;
                return Some(out);
            }
            if c != '\\' {
                out.push(c);
                continue;
            }
            let (_, e) = chars.next()?;
            let mut code = |n: usize| {
                let mut v = 0;
                for _ in 0..n {
                    v = v * 16 + chars.next()?.1.to_digit(16)?;
                }
                char::from_u32(v)
            };
            match e {
                'n' => out.push('\n'),
                't' => out.push('\t'),
                'r' => out.push('\r'),
                '0' => out.push('\0'),
                'x' => out.push(code(2)?),
                'u' => out.push(code(4)?),
                'U' => out.push(code(8)?),
                '\n' => {}
                '\\' | '\'' | '"' | '/' => out.push(e),
                _ => out.extend(['\\', e]),
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn values_follow_the_declared_types() {
        use Type::{Array, Bool, Int, Null, Number, Object, Str};
        let text = Undeclared::Text;
        for (value, types, want) in [
            (" 42 ", &[Int][..], "42"),
            ("4.0", &[Int], "4"),
            (
                "123456789012345678901234567890",
                &[Int],
                "123456789012345678901234567890",
            ),
            ("4.5", &[Int], "\"4.5\""),
            ("2.50", &[Number], "2.50"),
            ("7", &[Number], "7"),
            (".5", &[Number], "0.5"),
            ("inf", &[Number], "\"inf\""),
            ("True", &[Bool], "true"),
            ("yes", &[Bool], "\"yes\""),
            ("null", &[Null, Int], "null"),
            ("None", &[Null, Object], "null"),
            ("3", &[Bool, Int], "3"),
            ("[1, 2]", &[Array], "[1, 2]"),
            ("[1, 2", &[Array], "\"[1, 2\""),
            ("{'a': (1, None)}", &[Object], "{\"a\": [1, null]}"),
            ("42", &[Str], "\"42\""),
        ] {
            assert_eq!(coerce(value, types, text), want, "{value}");
        }
        assert_eq!(coerce("[1]", &[], text), "\"[1]\"");
        assert_eq!(coerce("[1]", &[], Undeclared::Container), "[1]");
        assert_eq!(coerce("1", &[], Undeclared::Container), "\"1\"");
        assert_eq!(coerce("1", &[], Undeclared::Literal), "1");
        assert_eq!(coerce("a b", &[], Undeclared::Literal), "\"a b\"");
    }

    #[test]
    fn schemas_name_types_directly_in_unions_and_by_example() {
        let tools = json::parse(
            br#"[{"type": "function", "function": {"name": "f", "parameters": {"properties": {
                "a": {"type": ["integer", "null"]},
                "b": {"anyOf": [{"type": "STRING"}, {"type": "null"}]},
                "c": {"enum": ["x", 1]},
                "d": {"description": "any"}}}}},
               {"name": "g", "input_schema": {"properties": {"a": {"type": "bool"}}}}]"#,
        )
        .unwrap();
        let tools = Tools::new(tools.as_array().unwrap());
        assert_eq!(tools.types("f", "a"), [Type::Null, Type::Int]);
        assert_eq!(tools.types("f", "b"), [Type::Null, Type::Str]);
        assert_eq!(tools.types("f", "c"), [Type::Int, Type::Str]);
        assert!(tools.types("f", "d").is_empty());
        assert_eq!(tools.types("g", "a"), [Type::Bool]);
        assert!(tools.declares("g") && !tools.declares("h"));
    }

    #[test]
    fn python_literals_become_json() {
        for (python, want) in [
            ("'it''s'", None),
            (r"'a\'b\n\x41'", Some(r#""a'b\nA""#)),
            ("(1, 2.0, -3e2,)", Some("[1, 2.0, -3e2]")),
            (
                "{1: True, 'b': [false, null]}",
                Some(r#"{"1": true, "b": [false, null]}"#),
            ),
            ("hello", None),
            ("[1, 2", None),
            ("'open", None),
        ] {
            assert_eq!(literal(python).as_deref(), want, "{python}");
        }
        let deep = "[".repeat(100_000);
        assert_eq!(literal(&deep), None);
    }
}
