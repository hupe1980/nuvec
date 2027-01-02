//! Byte-level BPE tokenizers read from Hugging Face `tokenizer.json` files, or from a
//! `tiktoken.model` whose split pattern `tokenizer_config.json` names (Qwen 4): those whose
//! pre-tokenizer splits by the GPT-2 pattern, a GPT-4-style one (GPT-2, Llama 3, Qwen
//! 2/3/3.5) or o200k's (GPT-4o, gpt-oss); and SentencePiece-style BPE over characters
//! with byte fallback (Gemma, Llama 2, Mistral v0.1–v0.3: spaces as `▁`, characters
//! outside the vocabulary as `<0xNN>` bytes). Other split patterns (Mistral's Tekken among
//! them) are rejected when the file is read.
//!
//! Encoding follows the `tokenizers` library: added tokens are split off first (in one
//! pass, the longest match at the earliest position); the rest is normalized (NFC, when
//! the file says so), split by the pre-tokenizer's pattern (matched by a hand-written
//! scanner with the same leftmost-first semantics as the regular expression), mapped to
//! byte-level characters and merged by rank (lowest first, with a priority queue, and a
//! cache of recent words), so encoding time grows about linearly with the text.

use std::borrow::Cow;
use std::collections::{BTreeMap, BinaryHeap, HashMap, HashSet};
use std::ops::Range;
use std::path::Path;
use std::sync::{Mutex, PoisonError};

use nuvec::{Error, Result};
use nuvec_io::json::{self, Json};
use unicode_general_category::{GeneralCategory, get_general_category};
use unicode_normalization::{UnicodeNormalization, is_nfc};

fn invalid(msg: impl std::fmt::Display) -> Error {
    Error::InvalidArgument(format!("tokenizer.json: {msg}"))
}

/// The pre-tokenizer's split pattern.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Pattern {
    /// GPT-2: `'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+`.
    Gpt2,
    /// GPT-4 style (Llama 3, Qwen): case-insensitive contractions, letters with one
    /// leading non-letter, runs of at most `digits` digits, punctuation with trailing
    /// newlines, newlines, then whitespace.
    Gpt4 {
        /// The longest digit run (`\p{N}` is 1, `\p{N}{1,3}` is 3).
        digits: usize,
        /// Words also take combining marks, which are not punctuation (`[\p{L}\p{M}]+`,
        /// Qwen 3.5).
        marks: bool,
    },
    /// o200k (GPT-4o, gpt-oss): words as upper-case letters then lower-case ones (marks
    /// in both), each with an optional contraction, runs of at most 3 digits, punctuation
    /// with trailing newlines or slashes, newlines, then whitespace.
    O200k,
    /// Tekken (Mistral NeMo, Ministral, Mistral Small 3): o200k without the contractions,
    /// digits one at a time.
    Tekken,
}

const GPT2: &str = r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+";
const GPT4_PREFIX: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}";
const GPT4_SUFFIX: &str = r"| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const MARKS_PREFIX: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}";
const MARKS_SUFFIX: &str = r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const O200K: &str = concat!(
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+",
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+",
    r"[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}",
    r"| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+",
);
const TEKKEN: &str = concat!(
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+",
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}",
    r"| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+",
);

impl Pattern {
    fn parse(regex: &str) -> Result<Self> {
        if regex == GPT2 {
            return Ok(Self::Gpt2);
        }
        if regex == O200K {
            return Ok(Self::O200k);
        }
        if regex == TEKKEN {
            return Ok(Self::Tekken);
        }
        let quantified = |prefix: &str, suffix: &str| {
            regex
                .strip_prefix(prefix)
                .and_then(|rest| rest.strip_suffix(suffix))
                .and_then(|quantifier| match quantifier {
                    "" => Some(1),
                    "{1,3}" => Some(3),
                    _ => None,
                })
        };
        let gpt4 = quantified(GPT4_PREFIX, GPT4_SUFFIX).map(|digits| (digits, false));
        let marks = quantified(MARKS_PREFIX, MARKS_SUFFIX).map(|digits| (digits, true));
        gpt4.or(marks)
            .map(|(digits, marks)| Self::Gpt4 { digits, marks })
            .ok_or_else(|| invalid(format!("unsupported pre-tokenizer pattern {regex:?}")))
    }

    /// The pieces of `text`, in order (they cover it exactly).
    fn split(self, text: &str) -> Vec<&str> {
        let chars: Vec<(usize, char)> = text.char_indices().collect();
        let mut pieces = Vec::new();
        let mut i = 0;
        while i < chars.len() {
            let n = match self {
                Self::Gpt2 => gpt2_match(&chars, i),
                Self::Gpt4 { digits, marks } => gpt4_match(&chars, i, digits, marks),
                Self::O200k => o200k_match(&chars, i, true, 3),
                Self::Tekken => o200k_match(&chars, i, false, 1),
            }
            .max(1);
            let start = chars[i].0;
            let end = chars.get(i + n).map_or(text.len(), |c| c.0);
            pieces.push(&text[start..end]);
            i += n;
        }
        pieces
    }
}

fn is_letter(c: char) -> bool {
    use GeneralCategory as G;
    matches!(
        get_general_category(c),
        G::UppercaseLetter
            | G::LowercaseLetter
            | G::TitlecaseLetter
            | G::ModifierLetter
            | G::OtherLetter
    )
}

/// `\p{M}`: combining marks.
fn is_mark(c: char) -> bool {
    use GeneralCategory as G;
    matches!(
        get_general_category(c),
        G::NonspacingMark | G::SpacingMark | G::EnclosingMark
    )
}

/// `\p{N}`: decimal digits, letter numbers and other numbers.
fn is_number(c: char) -> bool {
    c.is_numeric()
}

fn is_other(c: char) -> bool {
    !c.is_whitespace() && !is_letter(c) && !is_number(c)
}

fn run(chars: &[(usize, char)], from: usize, f: impl Fn(char) -> bool) -> usize {
    chars[from..].iter().take_while(|(_, c)| f(*c)).count()
}

/// A contraction at `i` (`'s`, `'t`, `'re`, `'ve`, `'m`, `'ll`, `'d`), case-insensitively
/// or not: its length.
fn contraction(chars: &[(usize, char)], i: usize, any_case: bool) -> usize {
    if chars[i].1 != '\'' {
        return 0;
    }
    let at = |k: usize| {
        chars
            .get(i + k)
            .map(|&(_, c)| if any_case { c.to_ascii_lowercase() } else { c })
    };
    for word in ["s", "t", "re", "ve", "m", "ll", "d"] {
        if word.chars().enumerate().all(|(k, w)| at(k + 1) == Some(w)) {
            return 1 + word.len();
        }
    }
    0
}

/// `\s+(?!\S)` then `\s+`: whitespace at `i`, leaving the last space before a
/// non-space to the next piece.
fn spaces(chars: &[(usize, char)], i: usize) -> usize {
    let n = run(chars, i, char::is_whitespace);
    if n == 0 {
        return 0;
    }
    if i + n == chars.len() || n == 1 {
        n
    } else {
        n - 1
    }
}

fn gpt2_match(chars: &[(usize, char)], i: usize) -> usize {
    let c = chars[i].1;
    let n = contraction(chars, i, false);
    if n > 0 {
        return n;
    }
    let space = usize::from(c == ' ');
    for class in [is_letter as fn(char) -> bool, is_number, is_other] {
        let n = run(chars, i + space, class);
        if n > 0 {
            return space + n;
        }
    }
    spaces(chars, i)
}

fn gpt4_match(chars: &[(usize, char)], i: usize, digits: usize, marks: bool) -> usize {
    let c = chars[i].1;
    let n = contraction(chars, i, true);
    if n > 0 {
        return n;
    }
    // `\p{L}`, or `[\p{L}\p{M}]` with marks.
    let word = |c: char| is_letter(c) || (marks && is_mark(c));
    // `[^\r\n\p{L}\p{N}]?\p{L}+`
    if !matches!(c, '\r' | '\n') && !is_letter(c) && !is_number(c) {
        let n = run(chars, i + 1, word);
        if n > 0 {
            return 1 + n;
        }
    }
    let n = run(chars, i, word);
    if n > 0 {
        return n;
    }
    // `\p{N}{1,digits}`
    let n = run(chars, i, is_number);
    if n > 0 {
        return n.min(digits);
    }
    // ` ?[^\s\p{L}\p{N}]+[\r\n]*` (and not `\p{M}`, with marks)
    let space = usize::from(c == ' ');
    let n = run(chars, i + space, |c| is_other(c) && !(marks && is_mark(c)));
    if n > 0 {
        let end = i + space + n;
        return space + n + run(chars, end, |c| matches!(c, '\r' | '\n'));
    }
    // `\s*[\r\n]+`: through the last newline of the whitespace run.
    let ws = run(chars, i, char::is_whitespace);
    if let Some(last) = (i..i + ws)
        .rev()
        .find(|&k| matches!(chars[k].1, '\r' | '\n'))
    {
        return last + 1 - i;
    }
    spaces(chars, i)
}

/// o200k's upper-case class `[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]`.
fn is_upper_class(c: char) -> bool {
    use GeneralCategory as G;
    is_mark(c)
        || matches!(
            get_general_category(c),
            G::UppercaseLetter | G::TitlecaseLetter | G::ModifierLetter | G::OtherLetter
        )
}

/// o200k's lower-case class `[\p{Ll}\p{Lm}\p{Lo}\p{M}]`.
fn is_lower_class(c: char) -> bool {
    use GeneralCategory as G;
    is_mark(c)
        || matches!(
            get_general_category(c),
            G::LowercaseLetter | G::ModifierLetter | G::OtherLetter
        )
}

/// o200k's two word alternatives at `j` (after the optional prefix), as the regular
/// expression backtracks: `U*L+` (the longest `U*` that leaves an `L`), then `U+L*`; each
/// with an optional contraction (if `contractions`). Their length, or `None`.
fn o200k_word(
    chars: &[(usize, char)],
    j: usize,
    upper_first: bool,
    contractions: bool,
) -> Option<usize> {
    let ups = run(chars, j, is_upper_class);
    let end = if upper_first {
        // `U*L+`: give back upper-class characters until an `L` follows.
        (0..=ups).rev().find_map(|m| {
            let k = j + m;
            (k < chars.len() && is_lower_class(chars[k].1))
                .then(|| k + run(chars, k, is_lower_class))
        })?
    } else {
        // `U+L*`
        if ups == 0 {
            return None;
        }
        j + ups + run(chars, j + ups, is_lower_class)
    };
    let tail = if contractions && end < chars.len() {
        contraction(chars, end, true)
    } else {
        0
    };
    Some(end + tail - j)
}

/// o200k's (or Tekken's, without contractions and with single digits) match at `i`.
fn o200k_match(chars: &[(usize, char)], i: usize, contractions: bool, digits: usize) -> usize {
    let c = chars[i].1;
    // `[^\r\n\p{L}\p{N}]?`, with the prefix tried first.
    let prefix = !matches!(c, '\r' | '\n') && !is_letter(c) && !is_number(c);
    for upper_first in [true, false] {
        if prefix
            && i + 1 < chars.len()
            && let Some(n) = o200k_word(chars, i + 1, upper_first, contractions)
        {
            return 1 + n;
        }
        if let Some(n) = o200k_word(chars, i, upper_first, contractions) {
            return n;
        }
    }
    // `\p{N}{1,3}` (o200k) or `\p{N}` (Tekken)
    let n = run(chars, i, is_number);
    if n > 0 {
        return n.min(digits);
    }
    // ` ?[^\s\p{L}\p{N}]+[\r\n/]*`
    let space = usize::from(c == ' ');
    let n = run(chars, i + space, is_other);
    if n > 0 {
        let end = i + space + n;
        return space + n + run(chars, end, |c| matches!(c, '\r' | '\n' | '/'));
    }
    // `\s*[\r\n]+`: through the last newline of the whitespace run.
    let ws = run(chars, i, char::is_whitespace);
    if let Some(last) = (i..i + ws)
        .rev()
        .find(|&k| matches!(chars[k].1, '\r' | '\n'))
    {
        return last + 1 - i;
    }
    spaces(chars, i)
}

/// The most a normalizer may multiply the length of a text by.
const MAX_GROWTH: usize = 64;

/// A SentencePiece-style tokenizer's normalizer step.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Normalize {
    Nfc,
    /// `Prepend`: the text before a non-empty segment.
    Prepend(String),
    /// `Replace` of a string.
    Replace(String, String),
}

/// How a SentencePiece-style pre-tokenizer splits a segment (`Split` on a string, or
/// `Metaspace`'s split on its replacement).
#[derive(Debug, Clone, PartialEq, Eq)]
enum SplitOn {
    Nothing,
    /// The delimiter ends the piece before it (`MergedWithPrevious`).
    After(String),
    /// The delimiter starts the piece after it (`MergedWithNext`, `Metaspace`).
    Before(String),
    /// The delimiter is a piece of its own (`Isolated`).
    Isolated(String),
}

/// `Metaspace`'s prepend scheme.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Prepend {
    Always,
    First,
    Never,
}

/// SentencePiece-style BPE (`byte_fallback`, `Metaspace`): BPE over characters, spaces
/// as the replacement character, characters outside the vocabulary as their bytes'
/// `<0xNN>` tokens (or the unknown token).
#[derive(Debug, Clone)]
struct Spm {
    normalize: Vec<Normalize>,
    /// `Metaspace` as the pre-tokenizer: its replacement and prepend scheme.
    metaspace: Option<(char, Prepend)>,
    split: SplitOn,
    /// The `<0xNN>` tokens' ids by byte.
    bytes: Vec<Option<u32>>,
    /// The byte of each `<0xNN>` token.
    byte_of: HashMap<u32, u8>,
    unk: Option<u32>,
    /// Consecutive unknown characters give one unknown token (`fuse_unk`).
    fuse_unk: bool,
    /// The character the decoder turns back into a space.
    replacement: char,
    /// Spaces the decoder strips from the start of the text (`Strip` after `Fuse`, or
    /// `Metaspace`'s prepended space).
    strip: usize,
}

impl Spm {
    /// The normalizer's and pre-tokenizer's pieces of a segment (`first`: it starts the
    /// text).
    fn pieces(&self, text: &str, first: bool) -> Vec<String> {
        let mut t: String = text.to_owned();
        for step in &self.normalize {
            t = match step {
                Normalize::Nfc => t.nfc().collect(),
                Normalize::Prepend(p) if !t.is_empty() => format!("{p}{t}"),
                Normalize::Prepend(_) => t,
                Normalize::Replace(a, b) => t.replace(a.as_str(), b),
            };
        }
        if let Some((r, scheme)) = self.metaspace {
            t = t.replace(' ', r.encode_utf8(&mut [0; 4]));
            let prepend = match scheme {
                Prepend::Always => true,
                Prepend::First => first,
                Prepend::Never => false,
            };
            if prepend && !t.is_empty() && !t.starts_with(r) {
                t.insert(0, r);
            }
        }
        let cut = |t: &str, d: &str, f: &dyn Fn(usize) -> (usize, usize)| -> Vec<String> {
            let mut out = Vec::new();
            let mut start = 0;
            for (at, _) in t.match_indices(d) {
                let (end, next) = f(at);
                if end > start {
                    out.push(t[start..end].to_owned());
                }
                if next > end {
                    out.push(t[end..next].to_owned());
                }
                start = next;
            }
            if start < t.len() {
                out.push(t[start..].to_owned());
            }
            out
        };
        match &self.split {
            SplitOn::Nothing => vec![t],
            SplitOn::After(d) => cut(&t, d, &|at| (at + d.len(), at + d.len())),
            SplitOn::Before(d) => cut(&t, d, &|at| (at, at)),
            SplitOn::Isolated(d) => cut(&t, d, &|at| (at, at + d.len())),
        }
    }
}

/// GPT-2's map from bytes to printable characters (byte-level BPE).
fn byte_chars() -> [char; 256] {
    let mut table = ['\0'; 256];
    let mut next = 256u32;
    for b in 0..=255u8 {
        let printable = matches!(b, b'!'..=b'~' | 0xA1..=0xAC | 0xAE..=0xFF);
        table[b as usize] = if printable {
            char::from(b)
        } else {
            next += 1;
            char::from_u32(next - 1).expect("valid")
        };
    }
    table
}

/// A BPE tokenizer: byte-level (GPT-2 style) or SentencePiece-style with byte fallback.
#[derive(Debug, Clone)]
pub struct Tokenizer {
    vocab: HashMap<String, u32>,
    /// Token strings by id (byte-level characters, or added tokens' text).
    tokens: Vec<Option<String>>,
    /// `(left, right) -> (rank, merged)`.
    merges: HashMap<(u32, u32), (u32, u32)>,
    /// Added tokens (special or not), longest first.
    added: Vec<Added>,
    /// The added tokens (indices into `added`, longest first) by their first byte.
    added_by_byte: HashMap<u8, Vec<usize>>,
    /// The added tokens' ids.
    added_ids: HashSet<u32>,
    nfc: bool,
    pattern: Pattern,
    /// SentencePiece-style BPE instead of byte-level.
    spm: Option<Box<Spm>>,
    ignore_merges: bool,
    to_char: [char; 256],
    to_byte: HashMap<char, u8>,
    /// Special tokens the post-processor puts around a single sequence (Llama's
    /// `<|begin_of_text|>`): before and after it.
    template: Template,
    /// The ids of recently encoded words.
    words: WordCache,
}

/// Words cached at most (as the `tokenizers` library's BPE cache).
const WORD_CACHE_CAPACITY: usize = 10_000;
/// Longer words (in bytes) are not cached.
const WORD_CACHE_LONGEST: usize = 256;

/// The ids of the most recently used words (least recently used evicted first), shared
/// by the threads encoding with one tokenizer. A clone starts empty.
#[derive(Default)]
struct WordCache(Mutex<Lru>);

#[derive(Default)]
struct Lru {
    /// Each word's ids and when it was last used.
    words: HashMap<String, (Vec<u32>, u64)>,
    /// The words by when they were last used.
    order: BTreeMap<u64, String>,
    clock: u64,
}

impl Lru {
    fn get(&mut self, word: &str) -> Option<Vec<u32>> {
        let (ids, used) = self.words.get_mut(word)?;
        let key = self.order.remove(used).expect("ordered");
        self.clock += 1;
        *used = self.clock;
        self.order.insert(self.clock, key);
        Some(ids.clone())
    }

    fn insert(&mut self, word: &str, ids: &[u32]) {
        if word.len() > WORD_CACHE_LONGEST || self.words.contains_key(word) {
            return;
        }
        if self.words.len() >= WORD_CACHE_CAPACITY
            && let Some((_, oldest)) = self.order.pop_first()
        {
            self.words.remove(&oldest);
        }
        self.clock += 1;
        self.words
            .insert(word.to_owned(), (ids.to_vec(), self.clock));
        self.order.insert(self.clock, word.to_owned());
    }
}

impl Clone for WordCache {
    fn clone(&self) -> Self {
        Self::default()
    }
}

impl std::fmt::Debug for WordCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let words = self
            .0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .words
            .len();
        f.debug_struct("WordCache").field("words", &words).finish()
    }
}

/// A stretch of a text to encode.
enum Segment {
    /// Text between added tokens.
    Text(Range<usize>),
    Token(u32, Range<usize>),
}

/// Whether normalization can compose a character with the one before it: marks, and the vowels
/// and final consonants of Hangul syllables.
fn joins(c: char) -> bool {
    is_mark(c) || matches!(c, '\u{1160}'..='\u{11FF}')
}

/// Special tokens (text and id) before and after a sequence.
type Template = (Vec<(String, u32)>, Vec<(String, u32)>);

/// A token matched in the text before the model sees it.
#[derive(Debug, Clone)]
struct Added {
    text: String,
    id: u32,
    /// Takes the whitespace before it, or after it.
    lstrip: bool,
    rstrip: bool,
    /// Matches only between characters that are not part of a word.
    single_word: bool,
    /// A control token of the model, not a word of its output formats.
    special: bool,
}

impl Added {
    /// The token of a `tokenizer.json` or `added_tokens_decoder` entry.
    fn new(text: &str, id: u32, entry: &Json) -> Self {
        let flag = |name| entry.get(name).and_then(Json::as_bool) == Some(true);
        Self {
            text: text.to_owned(),
            id,
            lstrip: flag("lstrip"),
            rstrip: flag("rstrip"),
            single_word: flag("single_word"),
            special: flag("special"),
        }
    }

    /// Whether the token may stand between `before` and `after`.
    fn fits(&self, before: &str, after: &str) -> bool {
        let word = |c: Option<char>| c.is_some_and(|c| c.is_alphanumeric() || c == '_');
        !self.single_word || !word(before.chars().next_back()) && !word(after.chars().next())
    }
}

/// The special tokens around sequence `A` in a `TemplateProcessing` post-processor (also
/// inside a `Sequence`).
fn template(post: Option<&Json>) -> Template {
    let Some(post) = post else {
        return Default::default();
    };
    if post.get("type").and_then(Json::as_str) == Some("Sequence") {
        return post
            .get("processors")
            .and_then(Json::as_array)
            .unwrap_or_default()
            .iter()
            .map(|p| template(Some(p)))
            .find(|(before, after)| !before.is_empty() || !after.is_empty())
            .unwrap_or_default();
    }
    if post.get("type").and_then(Json::as_str) != Some("TemplateProcessing") {
        return Default::default();
    }
    let special = post.get("special_tokens");
    let (mut before, mut after, mut seen) = (Vec::new(), Vec::new(), false);
    for piece in post
        .get("single")
        .and_then(Json::as_array)
        .unwrap_or_default()
    {
        if piece.get("Sequence").is_some() {
            seen = true;
        } else if let Some(name) = piece
            .get("SpecialToken")
            .and_then(|t| t.get("id"))
            .and_then(Json::as_str)
        {
            let ids = special
                .and_then(|s| s.get(name))
                .and_then(|t| t.get("ids"))
                .and_then(Json::as_array)
                .unwrap_or_default();
            for id in ids.iter().filter_map(|id| token_id(id.as_i64()?).ok()) {
                let side = if seen { &mut after } else { &mut before };
                side.push((name.to_owned(), id));
            }
        }
    }
    (before, after)
}

/// tiktoken's vocabulary file.
const TIKTOKEN: &str = "tiktoken.model";
/// The longest token such a file may hold, in bytes (Qwen 4's longest has 128).
const LONGEST_TOKEN: usize = 1024;

/// The bytes of padded standard base64, or `None`.
fn base64(text: &str) -> Option<Vec<u8>> {
    let data = text.trim_end_matches('=');
    if !text.len().is_multiple_of(4) || text.len() - data.len() > 2 {
        return None;
    }
    let (mut out, mut bits, mut held) = (Vec::with_capacity(data.len()), 0u32, 0);
    for c in data.bytes() {
        let value = match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            _ => return None,
        };
        (bits, held) = (bits << 6 | u32::from(value), held + 6);
        if held >= 8 {
            held -= 8;
            out.push((bits >> held) as u8);
        }
    }
    Some(out)
}

/// The largest token id a `tokenizer.json` may use. Real vocabularies stay below 2^20;
/// the cap keeps a hostile file from sizing the id table to gigabytes.
const MAX_TOKEN_ID: i64 = (1 << 24) - 1;

/// A token id from `tokenizer.json`, checked to lie in `0..=MAX_TOKEN_ID`.
fn token_id(id: i64) -> Result<u32> {
    if (0..=MAX_TOKEN_ID).contains(&id) {
        Ok(id as u32)
    } else {
        Err(invalid(format!("token id {id} out of range")))
    }
}

impl Tokenizer {
    /// Reads the tokenizer of the checkpoint in `dir`: its `tokenizer.json`, or its
    /// `tiktoken.model` with the split pattern (`pretokenize_regex`) and special tokens
    /// (`added_tokens_decoder`) of its `tokenizer_config.json`.
    pub fn from_dir(dir: impl AsRef<Path>) -> Result<Self> {
        let dir = dir.as_ref();
        let (file, ranks) = (dir.join("tokenizer.json"), dir.join(TIKTOKEN));
        if file.is_file() || !ranks.is_file() {
            return Self::from_file(file);
        }
        let read = |path: &Path| {
            std::fs::read(path)
                .map_err(|e| Error::InvalidArgument(format!("{}: {e}", path.display())))
        };
        let config = json::parse(&read(&dir.join("tokenizer_config.json"))?)?;
        Self::from_tiktoken(&read(&ranks)?, &config)
    }

    /// Builds a tokenizer from the bytes of a `tiktoken.model` (a base64 token and its rank per
    /// line) and a parsed `tokenizer_config.json` ([`Tokenizer::from_dir`]).
    pub fn from_tiktoken(ranks: &[u8], config: &Json) -> Result<Self> {
        let invalid = |m: String| Error::InvalidArgument(format!("{TIKTOKEN}: {m}"));
        let regex = config.get("pretokenize_regex").and_then(Json::as_str);
        let regex = regex.ok_or_else(|| {
            invalid("tokenizer_config.json has no pretokenize_regex, the split pattern".into())
        })?;
        let to_char = byte_chars();
        let mut order: Vec<(u32, String)> = Vec::new();
        for (i, line) in ranks.split(|&b| b == b'\n').enumerate() {
            let line = line.trim_ascii();
            if line.is_empty() {
                continue;
            }
            let entry = || {
                let (token, rank) = std::str::from_utf8(line).ok()?.split_once(' ')?;
                let token = base64(token).filter(|t| (1..=LONGEST_TOKEN).contains(&t.len()))?;
                let token = token.iter().map(|&b| to_char[b as usize]).collect();
                Some((token_id(rank.parse().ok()?).ok()?, token))
            };
            let bad = || invalid(format!("line {} is not a token and its rank", i + 1));
            order.push(entry().ok_or_else(bad)?);
        }
        order.sort_unstable();
        let vocab: HashMap<String, u32> = order.iter().map(|(id, t)| (t.clone(), *id)).collect();
        if vocab.len() != order.len() || order.windows(2).any(|w| w[0].0 == w[1].0) {
            return Err(invalid("a token or a rank is listed twice".into()));
        }
        let mut added = Vec::new();
        for (id, token) in config
            .get("added_tokens_decoder")
            .and_then(Json::as_object)
            .unwrap_or_default()
        {
            let id = id.parse().ok().and_then(|id| token_id(id).ok());
            let id = id.ok_or_else(|| invalid("an added token's id is out of range".into()))?;
            if let Some(content) = token.get("content").and_then(Json::as_str)
                && !content.is_empty()
            {
                added.push(Added::new(content, id, token));
            }
        }
        // tiktoken merges the neighbours whose bytes together are the lowest-ranked token, so any
        // two tokens that make up a third are a merge. A token may rank before its parts.
        let mut merges = HashMap::with_capacity(2 * order.len());
        for (id, token) in &order {
            for (at, _) in token.char_indices().skip(1) {
                let (l, r) = token.split_at(at);
                if let (Some(&l), Some(&r)) = (vocab.get(l), vocab.get(r)) {
                    merges.insert((l, r), (*id, *id));
                }
            }
        }
        let mut out = Self::assemble(vocab, merges, added, Pattern::parse(regex)?);
        // A word that is a token is encoded as it, whatever its merges.
        out.ignore_merges = true;
        Ok(out)
    }

    /// A byte-level tokenizer without a normalizer or post-processor.
    fn assemble(
        vocab: HashMap<String, u32>,
        merges: HashMap<(u32, u32), (u32, u32)>,
        mut added: Vec<Added>,
        pattern: Pattern,
    ) -> Self {
        let ids = vocab.values().chain(added.iter().map(|a| &a.id));
        let mut tokens = vec![None; ids.max().map_or(0, |&id| id as usize + 1)];
        for (token, &id) in vocab.iter().chain(added.iter().map(|a| (&a.text, &a.id))) {
            tokens[id as usize] = Some(token.clone());
        }
        added.sort_by_key(|a| std::cmp::Reverse(a.text.len()));
        let mut added_by_byte: HashMap<u8, Vec<usize>> = HashMap::new();
        for (i, Added { text: content, .. }) in added.iter().enumerate() {
            let first = content.as_bytes()[0];
            added_by_byte.entry(first).or_default().push(i);
        }
        let to_char = byte_chars();
        Self {
            vocab,
            tokens,
            merges,
            added_by_byte,
            added_ids: added.iter().map(|a| a.id).collect(),
            added,
            nfc: false,
            pattern,
            spm: None,
            ignore_merges: false,
            to_char,
            to_byte: (0..=255).map(|b: u8| (to_char[b as usize], b)).collect(),
            template: Template::default(),
            words: WordCache::default(),
        }
    }

    /// Reads a `tokenizer.json` file.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let bytes = std::fs::read(path)
            .map_err(|e| Error::InvalidArgument(format!("{}: {e}", path.display())))?;
        Self::from_json(&json::parse(&bytes)?)
    }

    /// Builds a tokenizer from a parsed `tokenizer.json`.
    pub fn from_json(file: &Json) -> Result<Self> {
        let model = file.get("model").ok_or_else(|| invalid("no model"))?;
        if model.get("type").and_then(Json::as_str) != Some("BPE") {
            return Err(invalid("only BPE models are supported"));
        }
        let metaspace_pre = |p: Option<&Json>| {
            p.and_then(|p| p.get("type")).and_then(Json::as_str) == Some("Metaspace")
        };
        let spm_mode = model.get("byte_fallback").and_then(Json::as_bool) == Some(true)
            || metaspace_pre(file.get("pre_tokenizer"));
        let entries = model
            .get("vocab")
            .and_then(Json::as_object)
            .ok_or_else(|| invalid("no vocab"))?;
        let mut vocab = HashMap::with_capacity(entries.len());
        for (token, id) in entries {
            let id = token_id(id.as_i64().ok_or_else(|| invalid("bad id"))?)?;
            vocab.insert(token.clone(), id);
        }
        let rules = model
            .get("merges")
            .and_then(Json::as_array)
            .unwrap_or_default();
        let mut merges = HashMap::with_capacity(rules.len().min(vocab.len()));
        let mut joined = String::new();
        for (rank, m) in rules.iter().enumerate() {
            let (a, b) = match m {
                Json::Str(s) => s.split_once(' ').ok_or_else(|| invalid("bad merge"))?,
                Json::Array(pair) if pair.len() == 2 => (
                    pair[0].as_str().ok_or_else(|| invalid("bad merge"))?,
                    pair[1].as_str().ok_or_else(|| invalid("bad merge"))?,
                ),
                _ => return Err(invalid("bad merge")),
            };
            let id = |s: &str| vocab.get(s).copied();
            let (Some(l), Some(r)) = (id(a), id(b)) else {
                continue;
            };
            joined.clear();
            joined.push_str(a);
            joined.push_str(b);
            if let Some(m) = id(&joined) {
                merges.insert((l, r), (rank as u32, m));
            }
        }
        let mut added = Vec::new();
        for t in file
            .get("added_tokens")
            .and_then(Json::as_array)
            .unwrap_or_default()
        {
            let content = t.get("content").and_then(Json::as_str);
            let id = t.get("id").and_then(Json::as_i64);
            if let (Some(content), Some(id)) = (content, id)
                && !content.is_empty()
            {
                added.push(Added::new(content, token_id(id)?, t));
            }
        }
        let (nfc, pattern, spm) = if spm_mode {
            let spm = Self::spm(file, model, &vocab)?;
            (false, Pattern::Gpt2, Some(Box::new(spm)))
        } else {
            let nfc = match file.get("normalizer") {
                None | Some(Json::Null) => false,
                Some(n) => match n.get("type").and_then(Json::as_str) {
                    Some("NFC") => true,
                    _ => return Err(invalid("unsupported normalizer")),
                },
            };
            (nfc, Self::pattern(file.get("pre_tokenizer"))?, None)
        };
        let ignore_merges = model.get("ignore_merges").and_then(Json::as_bool);
        Ok(Self {
            nfc,
            spm,
            ignore_merges: ignore_merges.unwrap_or(false),
            template: template(file.get("post_processor")),
            ..Self::assemble(vocab, merges, added, pattern)
        })
    }

    /// A SentencePiece-style tokenizer's normalizer, pre-tokenizer and decoder.
    fn spm(file: &Json, model: &Json, vocab: &HashMap<String, u32>) -> Result<Spm> {
        fn steps(n: &Json, out: &mut Vec<Normalize>) -> Result<()> {
            let text = |k: &str| n.get(k).and_then(Json::as_str).map(str::to_owned);
            match n.get("type").and_then(Json::as_str) {
                Some("Sequence") => {
                    for n in n
                        .get("normalizers")
                        .and_then(Json::as_array)
                        .unwrap_or_default()
                    {
                        steps(n, out)?;
                    }
                }
                Some("NFC") => out.push(Normalize::Nfc),
                Some("Prepend") => out.push(Normalize::Prepend(
                    text("prepend").ok_or_else(|| invalid("Prepend without text"))?,
                )),
                Some("Replace") => {
                    let pattern = n
                        .get("pattern")
                        .and_then(|p| p.get("String"))
                        .and_then(Json::as_str)
                        .ok_or_else(|| invalid("Replace of a regular expression"))?;
                    let content =
                        text("content").ok_or_else(|| invalid("Replace without content"))?;
                    out.push(Normalize::Replace(pattern.to_owned(), content));
                }
                other => return Err(invalid(format!("unsupported normalizer {other:?}"))),
            }
            Ok(())
        }
        let mut normalize = Vec::new();
        if let Some(n) = file.get("normalizer").filter(|n| **n != Json::Null) {
            steps(n, &mut normalize)?;
        }
        // Repeated replacements multiply a text's length: real ones turn a space into `▁`.
        let mut growth = 1usize;
        for step in &normalize {
            if let Normalize::Replace(pattern, content) = step {
                if pattern.is_empty() {
                    return Err(invalid("Replace of an empty pattern"));
                }
                growth = growth.saturating_mul(content.len().div_ceil(pattern.len()).max(1));
            }
        }
        if growth > MAX_GROWTH || normalize.len() > 64 {
            return Err(invalid("the normalizer grows a text without bound"));
        }
        let one_char = |s: Option<&str>| s.and_then(|s| s.chars().next()).unwrap_or('▁');
        let (mut metaspace, mut split) = (None, SplitOn::Nothing);
        let pre = file.get("pre_tokenizer").filter(|p| **p != Json::Null);
        let pres: Vec<&Json> = match pre {
            Some(p) if p.get("type").and_then(Json::as_str) == Some("Sequence") => p
                .get("pretokenizers")
                .and_then(Json::as_array)
                .unwrap_or_default()
                .iter()
                .collect(),
            Some(p) => vec![p],
            None => Vec::new(),
        };
        for p in pres {
            match p.get("type").and_then(Json::as_str) {
                Some("Metaspace") => {
                    let r = one_char(p.get("replacement").and_then(Json::as_str));
                    let scheme = match p.get("prepend_scheme").and_then(Json::as_str) {
                        Some("first") => Prepend::First,
                        Some("never") => Prepend::Never,
                        Some("always") => Prepend::Always,
                        None if p.get("add_prefix_space").and_then(Json::as_bool)
                            == Some(false) =>
                        {
                            Prepend::Never
                        }
                        None => Prepend::Always,
                        Some(other) => {
                            return Err(invalid(format!("unsupported prepend scheme {other:?}")));
                        }
                    };
                    metaspace = Some((r, scheme));
                    if p.get("split").and_then(Json::as_bool) != Some(false) {
                        split = SplitOn::Before(r.to_string());
                    }
                }
                Some("Split") => {
                    let d = p
                        .get("pattern")
                        .and_then(|p| p.get("String"))
                        .and_then(Json::as_str)
                        .ok_or_else(|| invalid("Split on a regular expression"))?
                        .to_owned();
                    if p.get("invert").and_then(Json::as_bool) == Some(true) {
                        return Err(invalid("inverted Split"));
                    }
                    split = match p.get("behavior").and_then(Json::as_str) {
                        Some("MergedWithPrevious") => SplitOn::After(d),
                        Some("MergedWithNext") => SplitOn::Before(d),
                        Some("Isolated") | None => SplitOn::Isolated(d),
                        other => return Err(invalid(format!("unsupported split {other:?}"))),
                    };
                }
                other => return Err(invalid(format!("unsupported pre-tokenizer {other:?}"))),
            }
        }
        // The decoder: `▁` back to spaces, then (after `Fuse`) the leading spaces stripped.
        let mut replacement = metaspace.map_or('▁', |(r, _)| r);
        let mut strip = 0;
        let decoders: Vec<&Json> = match file.get("decoder").filter(|d| **d != Json::Null) {
            Some(d) if d.get("type").and_then(Json::as_str) == Some("Sequence") => d
                .get("decoders")
                .and_then(Json::as_array)
                .unwrap_or_default()
                .iter()
                .collect(),
            Some(d) => vec![d],
            None => Vec::new(),
        };
        for d in decoders {
            match d.get("type").and_then(Json::as_str) {
                Some("Replace") => {
                    let from = d
                        .get("pattern")
                        .and_then(|p| p.get("String"))
                        .and_then(Json::as_str);
                    if d.get("content").and_then(Json::as_str) == Some(" ") {
                        replacement = one_char(from);
                    }
                }
                Some("Strip") => {
                    if d.get("content").and_then(Json::as_str) == Some(" ") {
                        strip = d.get("start").and_then(Json::as_i64).unwrap_or(0).max(0) as usize;
                    }
                }
                Some("Metaspace") => {
                    replacement = one_char(d.get("replacement").and_then(Json::as_str));
                    let scheme = d.get("prepend_scheme").and_then(Json::as_str);
                    let added = d.get("add_prefix_space").and_then(Json::as_bool);
                    if scheme.map_or(added != Some(false), |s| s != "never") {
                        strip = 1;
                    }
                }
                _ => {}
            }
        }
        let bytes: Vec<Option<u32>> = (0..=255u8)
            .map(|b| vocab.get(&format!("<0x{b:02X}>")).copied())
            .collect();
        let byte_of = bytes
            .iter()
            .enumerate()
            .filter_map(|(b, id)| Some((id.as_ref().copied()?, b as u8)))
            .collect();
        let unk = model
            .get("unk_token")
            .and_then(Json::as_str)
            .and_then(|t| vocab.get(t).copied());
        Ok(Spm {
            normalize,
            metaspace,
            split,
            bytes,
            byte_of,
            unk,
            fuse_unk: model
                .get("fuse_unk")
                .and_then(Json::as_bool)
                .unwrap_or(false),
            replacement,
            strip,
        })
    }

    /// The split pattern of a `Split` + `ByteLevel` sequence, or of a `ByteLevel`
    /// pre-tokenizer with its own (GPT-2) pattern.
    fn pattern(pre: Option<&Json>) -> Result<Pattern> {
        let pre = pre.ok_or_else(|| invalid("no pre_tokenizer"))?;
        let kind = pre.get("type").and_then(Json::as_str);
        match kind {
            Some("ByteLevel") if pre.get("use_regex").and_then(Json::as_bool) != Some(false) => {
                if pre.get("add_prefix_space").and_then(Json::as_bool) == Some(true) {
                    return Err(invalid("add_prefix_space is not supported"));
                }
                Ok(Pattern::Gpt2)
            }
            Some("Sequence") => {
                let parts = pre
                    .get("pretokenizers")
                    .and_then(Json::as_array)
                    .unwrap_or_default();
                let mut pattern = None;
                for p in parts {
                    match p.get("type").and_then(Json::as_str) {
                        Some("Split") => {
                            // The supported patterns match every character, so isolating
                            // the matches equals removing the inverted gaps.
                            let behavior = p.get("behavior").and_then(Json::as_str);
                            let invert = p.get("invert").and_then(Json::as_bool).unwrap_or(false);
                            match (behavior, invert) {
                                (Some("Isolated") | None, false) | (Some("Removed"), true) => {}
                                other => {
                                    return Err(invalid(format!("unsupported split {other:?}")));
                                }
                            }
                            let regex = p
                                .get("pattern")
                                .and_then(|r| r.get("Regex"))
                                .and_then(Json::as_str)
                                .ok_or_else(|| invalid("split without a regex"))?;
                            pattern = Some(Pattern::parse(regex)?);
                        }
                        Some("ByteLevel")
                            if p.get("use_regex").and_then(Json::as_bool) == Some(false) => {}
                        other => {
                            return Err(invalid(format!("unsupported pre-tokenizer {other:?}")));
                        }
                    }
                }
                pattern.ok_or_else(|| invalid("no split pattern"))
            }
            other => Err(invalid(format!("unsupported pre-tokenizer {other:?}"))),
        }
    }

    /// Whether `id` is a special token, such as `<|im_end|>`.
    pub fn is_special(&self, id: u32) -> bool {
        self.added.iter().any(|a| a.special && a.id == id)
    }

    /// The id of a token string (an added token's text or a byte-level vocabulary entry).
    pub fn token_id(&self, token: &str) -> Option<u32> {
        self.added
            .iter()
            .find(|a| a.text == token)
            .map(|a| a.id)
            .or_else(|| self.vocab.get(token).copied())
    }

    /// The added tokens (`<|im_start|>`, `<tool_call>`, …) as `(id, text)`.
    pub fn added_tokens(&self) -> impl Iterator<Item = (u32, &str)> {
        self.added.iter().map(|a| (a.id, a.text.as_str()))
    }

    /// The number of ids (the largest id plus one).
    pub fn vocab_size(&self) -> usize {
        self.tokens.len()
    }

    /// The ids of `text`, with the special tokens the tokenizer's post-processor adds
    /// (Llama's `<|begin_of_text|>`) unless the text already starts with them, as mlx-lm
    /// encodes prompts. Added tokens (`<|im_start|>`, …) in the text are encoded as such.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let (before, after) = &self.template;
        let present = !before.is_empty() && text.starts_with(&before[0].0);
        if before.is_empty() && after.is_empty() || present {
            return self.encode_text(text);
        }
        let mut ids: Vec<u32> = before.iter().map(|(_, id)| *id).collect();
        ids.extend(self.encode_text(text));
        ids.extend(after.iter().map(|(_, id)| *id));
        ids
    }

    /// The ids of `text` alone, without the post-processor's special tokens.
    pub fn encode_text(&self, text: &str) -> Vec<u32> {
        self.encode_literal(text, &[])
    }

    /// [`encode_text`](Self::encode_text), with the text in `literal` (sorted, disjoint byte
    /// ranges) as ordinary text: an added token spelled inside one of them is encoded as if
    /// the vocabulary did not have it.
    pub(crate) fn encode_literal(&self, text: &str, literal: &[Range<usize>]) -> Vec<u32> {
        let mut ids = Vec::new();
        self.segments(text, literal, |segment| match segment {
            Segment::Text(at) => self.encode_plain(&text[at.clone()], at.start == 0, &mut ids),
            Segment::Token(id, _) => ids.push(id),
        });
        ids
    }

    /// The ids of `text` and the bytes of `text` each one stands for.
    ///
    /// Text in `literal` (sorted, disjoint byte ranges) cannot become a control token, as with
    /// [`ChatTemplate::encode`](crate::ChatTemplate::encode); pass the ranges that hold what
    /// others wrote. A range can start or end inside a character that several tokens share. A
    /// space the tokenizer puts in front has no bytes, and characters that normalization
    /// changes belong as a whole to each of their tokens.
    pub fn encode_spans(
        &self,
        text: &str,
        literal: &[Range<usize>],
    ) -> (Vec<u32>, Vec<Range<usize>>) {
        let (mut ids, mut spans) = (Vec::new(), Vec::new());
        self.segments(text, literal, |segment| match segment {
            Segment::Text(at) => {
                let from = ids.len();
                self.encode_plain(&text[at.clone()], at.start == 0, &mut ids);
                self.plain_spans(&text[at.clone()], at.start, &ids[from..], &mut spans);
            }
            Segment::Token(id, at) => {
                ids.push(id);
                spans.push(at);
            }
        });
        (ids, spans)
    }

    /// Where an added token stands in `text`: any of them, or with `special` only the model's
    /// control tokens. Ranges are sorted and disjoint.
    #[cfg(feature = "chat")]
    pub(crate) fn spelled_tokens(&self, text: &str, special: bool) -> Vec<Range<usize>> {
        let mut out: Vec<Range<usize>> = Vec::new();
        for (i, byte) in text.bytes().enumerate() {
            let Some(candidates) = self.added_by_byte.get(&byte) else {
                continue;
            };
            let longest = candidates
                .iter()
                .map(|&k| &self.added[k])
                .find(|a| (a.special || !special) && text[i..].starts_with(a.text.as_str()));
            let Some(token) = longest else { continue };
            let end = i + token.text.len();
            match out.last_mut() {
                Some(last) if last.end > i => last.end = last.end.max(end),
                _ => out.push(i..end),
            }
        }
        out
    }

    /// Cuts `text` into added tokens and what lies between them.
    fn segments(&self, text: &str, literal: &[Range<usize>], mut each: impl FnMut(Segment)) {
        let bytes = text.as_bytes();
        // One pass: at each position, the longest added token starting there (the earliest
        // match wins). A match starts at a character boundary: its first byte begins a
        // character.
        let (mut plain, mut i, mut next) = (0, 0, 0);
        while i < bytes.len() {
            let Some(candidates) = self.added_by_byte.get(&bytes[i]) else {
                i += 1;
                continue;
            };
            while literal.get(next).is_some_and(|range| range.end <= i) {
                next += 1;
            }
            let inside = |end| {
                literal
                    .get(next)
                    .is_some_and(|range| range.start <= i && end <= range.end)
            };
            let found = candidates
                .iter()
                .map(|&k| &self.added[k])
                .find(|a| bytes[i..].starts_with(a.text.as_bytes()) && !inside(i + a.text.len()));
            let Some(token) = found else {
                i += 1;
                continue;
            };
            let (start, end) = (i, i + token.text.len());
            i = end;
            if !token.fits(&text[..start], &text[end..]) {
                continue;
            }
            let kept = match token.lstrip {
                true => plain + text[plain..start].trim_end().len(),
                false => start,
            };
            if kept > plain {
                each(Segment::Text(plain..kept));
            }
            each(Segment::Token(token.id, start..end));
            if token.rstrip {
                i = text.len() - text[end..].trim_start().len();
            }
            plain = i;
        }
        if plain < text.len() {
            each(Segment::Text(plain..text.len()));
        }
    }

    /// The bytes of `text` (at `offset` of the whole) that each of its `ids` stands for.
    fn plain_spans(&self, text: &str, offset: usize, ids: &[u32], spans: &mut Vec<Range<usize>>) {
        let spm = self.spm.as_deref();
        let nfc = self.nfc || spm.is_some_and(|s| s.normalize.contains(&Normalize::Nfc));
        // The normalized text, and where normalization changed it: there (from, to).
        let mut changed: Vec<(Range<usize>, Range<usize>)> = Vec::new();
        let normalized = match nfc && !is_nfc(text) {
            false => Cow::Borrowed(text),
            true => {
                let mut out = String::with_capacity(text.len());
                let mut start = 0;
                while start < text.len() {
                    // A character and those that can join it.
                    let end = text[start..]
                        .char_indices()
                        .skip(1)
                        .find(|&(_, c)| !joins(c))
                        .map_or(text.len(), |(at, _)| start + at);
                    let from = out.len();
                    out.extend(text[start..end].nfc());
                    if out[from..] != text[start..end] {
                        changed.push((from..out.len(), start..end));
                    }
                    start = end;
                }
                out.into()
            }
        };
        // The byte of `text` for one of the normalized text. One inside a changed stretch is
        // that stretch's start or end.
        let source = |at: usize, end: bool| {
            let k = changed.partition_point(|(to, _)| to.end <= at);
            match changed.get(k) {
                Some((to, from)) if to.start < at && end => from.end,
                Some((to, from)) if to.start < at => from.start,
                _ => match k.checked_sub(1).map(|k| &changed[k]) {
                    Some((to, from)) => from.end + (at - to.end),
                    None => at,
                },
            }
        };
        // How far each token reaches in the normalized text.
        let mut at = 0;
        let mut ends: Vec<usize> = Vec::with_capacity(ids.len());
        for &id in ids {
            at += match spm {
                Some(spm) if spm.unk == Some(id) => {
                    let unknown = |c: &char| !self.vocab.contains_key(&c.to_string());
                    let rest = normalized.get(at..).unwrap_or("").chars();
                    let count = if spm.fuse_unk { usize::MAX } else { 1 };
                    rest.take(count)
                        .take_while(unknown)
                        .map(char::len_utf8)
                        .sum()
                }
                _ => self.token_bytes(&[id]).len(),
            };
            ends.push(at);
        }
        let prepended = at.saturating_sub(normalized.len());
        let mut from = 0;
        for end in ends {
            let to = end.saturating_sub(prepended).min(normalized.len());
            let start = source(from, false);
            let stop = if to > from { source(to, true) } else { start };
            spans.push(offset + start..offset + stop);
            from = to;
        }
    }

    /// A segment between added tokens (`first`: it starts the text).
    fn encode_plain(&self, text: &str, first: bool, ids: &mut Vec<u32>) {
        if text.is_empty() {
            return;
        }
        if let Some(spm) = &self.spm {
            let mut words = self.words.0.lock().unwrap_or_else(PoisonError::into_inner);
            for piece in spm.pieces(text, first) {
                if let Some(cached) = words.get(&piece) {
                    ids.extend(cached);
                    continue;
                }
                let merged = self.merge(self.spm_symbols(spm, &piece));
                words.insert(&piece, &merged);
                ids.extend(merged);
            }
            return;
        }
        let normalized: String;
        let text = if self.nfc {
            normalized = text.nfc().collect();
            &normalized
        } else {
            text
        };
        let mut words = self.words.0.lock().unwrap_or_else(PoisonError::into_inner);
        for piece in self.pattern.split(text) {
            let word: String = piece.bytes().map(|b| self.to_char[b as usize]).collect();
            if self.ignore_merges
                && let Some(&id) = self.vocab.get(&word)
            {
                ids.push(id);
                continue;
            }
            if let Some(cached) = words.get(&word) {
                ids.extend(cached);
                continue;
            }
            let merged = self.bpe(&word);
            words.insert(&word, &merged);
            ids.extend(merged);
        }
    }

    /// Merges a word's byte-level characters by rank (lowest first, leftmost on ties):
    /// the candidate merges in a priority queue over a linked list of symbols, so a word
    /// of n characters takes O(n log n) (a merge that no longer applies is skipped when
    /// it comes up).
    fn bpe(&self, word: &str) -> Vec<u32> {
        let symbols: Vec<u32> = word
            .chars()
            .filter_map(|c| self.vocab.get(c.encode_utf8(&mut [0; 4]) as &str).copied())
            .collect();
        self.merge(symbols)
    }

    /// A SentencePiece-style piece's symbols: each character's token, or its bytes'
    /// `<0xNN>` tokens, or the unknown token (consecutive ones fused with `fuse_unk`).
    fn spm_symbols(&self, spm: &Spm, piece: &str) -> Vec<u32> {
        let mut symbols = Vec::with_capacity(piece.len());
        for c in piece.chars() {
            let mut buf = [0; 4];
            let s = c.encode_utf8(&mut buf);
            if let Some(&id) = self.vocab.get(s as &str) {
                symbols.push(id);
                continue;
            }
            let bytes: Option<Vec<u32>> = s.bytes().map(|b| spm.bytes[b as usize]).collect();
            match (bytes, spm.unk) {
                (Some(bytes), _) => symbols.extend(bytes),
                (None, Some(unk)) if !(spm.fuse_unk && symbols.last() == Some(&unk)) => {
                    symbols.push(unk);
                }
                _ => {}
            }
        }
        symbols
    }

    /// Merges symbols by rank (lowest first, leftmost on ties).
    fn merge(&self, mut symbols: Vec<u32>) -> Vec<u32> {
        let n = symbols.len();
        if n < 2 {
            return symbols;
        }
        const NONE: usize = usize::MAX;
        // Neighbours in the list (`NONE` at the ends); merged-away symbols are dead.
        let mut prev: Vec<usize> = (0..n).map(|i| i.checked_sub(1).unwrap_or(NONE)).collect();
        let mut next: Vec<usize> = (1..=n).map(|i| if i < n { i } else { NONE }).collect();
        let mut alive = vec![true; n];
        let mut queue = BinaryHeap::new();
        let rank = |symbols: &[u32], i: usize, j: usize| {
            self.merges.get(&(symbols[i], symbols[j])).map(|&(r, _)| r)
        };
        for i in 0..n - 1 {
            if let Some(r) = rank(&symbols, i, i + 1) {
                queue.push(std::cmp::Reverse((r, i)));
            }
        }
        while let Some(std::cmp::Reverse((r, i))) = queue.pop() {
            let j = next[i];
            // Stale: `i` was merged away, or its pair changed since.
            if !alive[i] || j == NONE || rank(&symbols, i, j) != Some(r) {
                continue;
            }
            symbols[i] = self.merges[&(symbols[i], symbols[j])].1;
            alive[j] = false;
            next[i] = next[j];
            if next[i] != NONE {
                prev[next[i]] = i;
            }
            if prev[i] != NONE
                && let Some(r) = rank(&symbols, prev[i], i)
            {
                queue.push(std::cmp::Reverse((r, prev[i])));
            }
            if next[i] != NONE
                && let Some(r) = rank(&symbols, i, next[i])
            {
                queue.push(std::cmp::Reverse((r, i)));
            }
        }
        let mut out = Vec::new();
        let mut i = 0;
        while i != NONE {
            out.push(symbols[i]);
            i = next[i];
        }
        out
    }

    /// The bytes of `ids` (added tokens as their text), with the decoder's leading
    /// spaces stripped (SentencePiece-style tokenizers).
    pub fn decode_bytes(&self, ids: &[u32]) -> Vec<u8> {
        let mut out = self.token_bytes(ids);
        self.strip_leading(&mut out);
        out
    }

    /// The bytes of `ids`, token by token (nothing stripped).
    pub(crate) fn token_bytes(&self, ids: &[u32]) -> Vec<u8> {
        let mut out = Vec::new();
        for &id in ids {
            let Some(Some(token)) = self.tokens.get(id as usize) else {
                continue;
            };
            // A `<0xNN>` byte token is its byte even when listed as an added token.
            let byte = self.spm.as_ref().and_then(|spm| spm.byte_of.get(&id));
            if let Some(&b) = byte {
                out.push(b);
            } else if self.added_ids.contains(&id) {
                out.extend_from_slice(token.as_bytes());
            } else if let Some(spm) = &self.spm {
                let mut buf = [0; 4];
                let space = spm.replacement.encode_utf8(&mut buf);
                out.extend_from_slice(token.replace(&*space, " ").as_bytes());
            } else {
                out.extend(token.chars().filter_map(|c| self.to_byte.get(&c)));
            }
        }
        out
    }

    /// How many leading spaces the decoder strips from the start of a text.
    pub(crate) fn strip_count(&self) -> usize {
        self.spm.as_ref().map_or(0, |s| s.strip)
    }

    /// Strips the decoder's leading spaces from the start of a text.
    fn strip_leading(&self, out: &mut Vec<u8>) {
        let n = self.strip_count();
        let spaces = out.iter().take(n).take_while(|&&b| b == b' ').count();
        out.drain(..spaces);
    }

    /// The text of `ids` (invalid UTF-8, such as a split character, is replaced).
    pub fn decode(&self, ids: &[u32]) -> String {
        String::from_utf8_lossy(&self.decode_bytes(ids)).into_owned()
    }
}

/// Turns a stream of ids into text, holding back bytes until they form whole characters.
#[derive(Debug, Clone)]
pub struct StreamDecoder {
    pending: Vec<u8>,
    /// Leading spaces stripped so far, or `None` once text other than them came out.
    stripped: Option<usize>,
}

impl Default for StreamDecoder {
    fn default() -> Self {
        Self {
            pending: Vec::new(),
            stripped: Some(0),
        }
    }
}

impl StreamDecoder {
    /// The text completed by `id`: whole characters, an invalid byte sequence as one
    /// U+FFFD, and an unfinished character at the end held back.
    pub fn push(&mut self, tokenizer: &Tokenizer, id: u32) -> String {
        let mut bytes = tokenizer.token_bytes(&[id]);
        if let Some(done) = self.stripped {
            let limit = tokenizer
                .spm
                .as_ref()
                .map_or(0, |s| s.strip)
                .saturating_sub(done);
            let n = bytes.iter().take(limit).take_while(|&&b| b == b' ').count();
            bytes.drain(..n);
            self.stripped = bytes.is_empty().then_some(done + n);
        }
        self.pending.extend(bytes);
        let mut text = String::new();
        let mut done = 0;
        loop {
            match std::str::from_utf8(&self.pending[done..]) {
                Ok(s) => {
                    text.push_str(s);
                    done = self.pending.len();
                    break;
                }
                Err(e) => {
                    let valid = done + e.valid_up_to();
                    text.push_str(
                        std::str::from_utf8(&self.pending[done..valid]).expect("valid up to"),
                    );
                    done = valid;
                    match e.error_len() {
                        // An invalid sequence: replaced, then the rest.
                        Some(n) => {
                            text.push(char::REPLACEMENT_CHARACTER);
                            done += n;
                        }
                        // An unfinished character: held back.
                        None => break,
                    }
                }
            }
        }
        self.pending.drain(..done);
        text
    }

    /// The text of any bytes still held back.
    pub fn finish(&mut self) -> String {
        let text = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        text
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// o200k's pattern (GPT-4o, gpt-oss) against Hugging Face `tokenizers`
    /// (`scripts/fixtures/lm_fixtures.py --only o200k`).
    #[test]
    fn o200k_splits_as_tokenizers() {
        let file = include_str!("../tests/fixtures/o200k_splits.json");
        let fixture = json::parse(file.as_bytes()).unwrap();
        let pattern = fixture.get("pattern").and_then(Json::as_str).unwrap();
        assert_eq!(Pattern::parse(pattern).unwrap(), Pattern::O200k);
        for case in fixture.get("cases").and_then(Json::as_array).unwrap() {
            let text = case.get("text").and_then(Json::as_str).unwrap();
            let want: Vec<&str> = case
                .get("pieces")
                .and_then(Json::as_array)
                .unwrap()
                .iter()
                .map(|p| p.as_str().unwrap())
                .collect();
            assert_eq!(pieces(Pattern::O200k, text), want, "{text:?}");
        }
    }

    fn pieces(p: Pattern, s: &str) -> Vec<&str> {
        p.split(s)
    }

    #[test]
    fn gpt4_pattern_splits_like_the_regex() {
        let qwen = Pattern::Gpt4 {
            digits: 1,
            marks: false,
        };
        assert_eq!(
            pieces(qwen, "Hello world, it's 2024!\n\n  ok  "),
            [
                "Hello", " world", ",", " it", "'s", " ", "2", "0", "2", "4", "!\n\n", " ", " ok",
                "  "
            ]
        );
        let llama3 = Pattern::Gpt4 {
            digits: 3,
            marks: false,
        };
        assert_eq!(pieces(llama3, "12345 x"), ["123", "45", " x"]);
        // Case-insensitive contractions; a leading non-letter joins a word.
        assert_eq!(pieces(qwen, "I'LL (go)"), ["I", "'LL", " (", "go", ")"]);
        assert_eq!(pieces(qwen, "a\n\n b"), ["a", "\n\n", " b"]);
        assert_eq!(pieces(qwen, "x \n y"), ["x", " \n", " y"]);
        assert_eq!(pieces(qwen, "é漢字"), ["é漢字"]);
    }

    #[test]
    fn gpt2_pattern_splits_like_the_regex() {
        assert_eq!(
            pieces(Pattern::Gpt2, "Hello  world's 123!?"),
            ["Hello", " ", " world", "'s", " 123", "!?"]
        );
    }

    /// Qwen 3.5's pattern, against Hugging Face `tokenizers` (`Split`, isolated).
    #[test]
    fn marks_pattern_splits_like_the_regex() {
        let qwen35 = Pattern::Gpt4 {
            digits: 1,
            marks: true,
        };
        let cases: [(&str, &[&str]); 5] = [
            (
                "cafe\u{301} ete\u{301}!",
                &["cafe\u{301}", " ete\u{301}", "!"],
            ),
            ("नमस्ते दुनिया", &["नमस्ते", " दुनिया"]),
            ("x\u{301}?\u{301} a", &["x\u{301}", "?\u{301}", " a"]),
            (
                "\u{301}\u{301}b 12.5%",
                &["\u{301}\u{301}b", " ", "1", "2", ".", "5", "%"],
            ),
            (
                "Hello world, it's 2024!\n\n  ok  ",
                &[
                    "Hello", " world", ",", " it", "'s", " ", "2", "0", "2", "4", "!\n\n", " ",
                    " ok", "  ",
                ],
            ),
        ];
        for (text, want) in cases {
            assert_eq!(pieces(qwen35, text), want, "{text:?}");
        }
    }

    #[test]
    fn patterns_are_recognised() {
        let qwen = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
        assert_eq!(
            Pattern::parse(qwen).unwrap(),
            Pattern::Gpt4 {
                digits: 1,
                marks: false
            }
        );
        let qwen35 = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
        assert_eq!(
            Pattern::parse(qwen35).unwrap(),
            Pattern::Gpt4 {
                digits: 1,
                marks: true
            }
        );
        assert!(Pattern::parse(r"\w+").is_err());
    }

    /// Ids from the `tokenizers` library.
    #[test]
    fn added_tokens_take_whitespace_and_respect_words() {
        let vocab: Vec<String> = (byte_chars().iter().enumerate())
            .map(|(i, c)| format!("{}:{i}", json_quote(&c.to_string())))
            .collect();
        let text = format!(
            r#"{{"normalizer":{{"type":"NFC"}},
              "pre_tokenizer":{{"type":"ByteLevel","add_prefix_space":false,"use_regex":true}},
              "added_tokens":[
                {{"id":256,"content":"<|l|>","lstrip":true}},
                {{"id":257,"content":"<|r|>","rstrip":true}},
                {{"id":258,"content":"cat","single_word":true}},
                {{"id":259,"content":"<|b|>","lstrip":true,"rstrip":true}}],
              "model":{{"type":"BPE","vocab":{{{}}},"merges":[]}}}}"#,
            vocab.join(",")
        );
        let t = Tokenizer::from_json(&json::parse(text.as_bytes()).unwrap()).unwrap();
        for (text, ids) in [
            ("a  <|l|> b", &[97, 256, 32, 98][..]),
            ("a <|r|> \n b", &[97, 32, 257, 98]),
            (
                "cat cats _cat a,cat",
                &[
                    258, 32, 99, 97, 116, 115, 32, 95, 99, 97, 116, 32, 97, 44, 258,
                ],
            ),
            ("  <|b|>  <|l|> <|r|> x", &[259, 256, 32, 257, 120]),
            ("<|r|>  <|l|>", &[257, 256]),
            ("ücat cat", &[195, 188, 99, 97, 116, 32, 258]),
        ] {
            assert_eq!(t.encode_text(text), ids, "{text:?}");
        }
    }

    /// A tiny byte-level tokenizer: the 256 byte characters plus merges for "he", "ll",
    /// "hell" and "hello", and one added token.
    pub(crate) fn tiny() -> Tokenizer {
        let chars = byte_chars();
        let mut vocab: Vec<String> = chars.iter().map(|c| c.to_string()).collect();
        vocab.extend(["he", "ll", "hell", "hello"].map(String::from));
        let entries: Vec<String> = vocab
            .iter()
            .enumerate()
            .map(|(i, t)| format!("{}:{i}", json_quote(t)))
            .collect();
        let text = format!(
            r#"{{"normalizer":{{"type":"NFC"}},
              "pre_tokenizer":{{"type":"ByteLevel","add_prefix_space":false,"use_regex":true}},
              "added_tokens":[{{"id":300,"content":"<|end|>","special":true}}],
              "model":{{"type":"BPE","vocab":{{{}}},"merges":["h e","l l","he ll",["hell","o"]]}}}}"#,
            entries.join(",")
        );
        Tokenizer::from_json(&json::parse(text.as_bytes()).unwrap()).unwrap()
    }

    fn json_quote(s: &str) -> String {
        let mut out = String::from("\"");
        for c in s.chars() {
            match c {
                '"' => out.push_str("\\\""),
                '\\' => out.push_str("\\\\"),
                c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
                c => out.push(c),
            }
        }
        out.push('"');
        out
    }

    /// Llama's post-processor puts `<|begin_of_text|>` first, unless the text has it.
    #[test]
    fn template_special_tokens_are_added_once() {
        let chars = byte_chars();
        let entries: Vec<String> = chars
            .iter()
            .enumerate()
            .map(|(i, c)| format!("{}:{i}", json_quote(&c.to_string())))
            .collect();
        let text = format!(
            r#"{{"pre_tokenizer":{{"type":"ByteLevel","add_prefix_space":false,"use_regex":true}},
              "added_tokens":[{{"id":300,"content":"<|bos|>","special":true}}],
              "post_processor":{{"type":"Sequence","processors":[{{"type":"ByteLevel"}},
                {{"type":"TemplateProcessing","single":[{{"SpecialToken":{{"id":"<|bos|>","type_id":0}}}},
                  {{"Sequence":{{"id":"A","type_id":0}}}}],
                  "special_tokens":{{"<|bos|>":{{"id":"<|bos|>","ids":[300],"tokens":["<|bos|>"]}}}}}}]}},
              "model":{{"type":"BPE","vocab":{{{}}},"merges":[]}}}}"#,
            entries.join(",")
        );
        let t = Tokenizer::from_json(&json::parse(text.as_bytes()).unwrap()).unwrap();
        assert_eq!(
            t.encode("hi"),
            [300, t.token_id("h").unwrap(), t.token_id("i").unwrap()]
        );
        assert_eq!(t.encode("<|bos|>hi"), t.encode("hi"));
        assert_eq!(t.encode_text("hi").len(), 2);
        assert_eq!(tiny().encode("hello"), tiny().encode_text("hello"));
    }

    #[test]
    fn merge_ranks_survive_skipped_rules_and_shorter_pairs() {
        let file = json::parse(
            r#"{"pre_tokenizer":{"type":"ByteLevel"},
               "model":{"type":"BPE","vocab":{"long":0,"er":1,"longer":2,"é":3,"a":4,"éa":5},
                "merges":["long er",["missing","a"],"a er",["é","a"]]}}"#
                .as_bytes(),
        )
        .unwrap();
        let tokenizer = Tokenizer::from_json(&file).unwrap();
        assert_eq!(tokenizer.merges.len(), 2);
        assert_eq!(tokenizer.merges[&(0, 1)], (0, 2));
        assert_eq!(tokenizer.merges[&(3, 4)], (3, 5));
    }

    #[test]
    fn reads_tiktoken_files() {
        let regex = format!("{MARKS_PREFIX}{MARKS_SUFFIX}").replace('\\', "\\\\");
        let config = |rest: &str| {
            json::parse(format!(r#"{{"pretokenize_regex": "{regex}"{rest}}}"#).as_bytes()).unwrap()
        };
        let end = r#", "added_tokens_decoder": {"9": {"content": "<end>", "special": true}}"#;
        // a, b, c, a space, then "ab", "bc", " ab" and "abc".
        let ranks = "YQ== 0\nYg== 1\nYw== 2\nIA== 3\nYWI= 4\nYmM= 5\nIGFi 6\nYWJj 7\n";
        let t = Tokenizer::from_tiktoken(ranks.as_bytes(), &config(end)).unwrap();
        assert_eq!(t.encode("abc ab<end>abcb"), [7, 6, 9, 7, 1]);
        assert_eq!(t.decode(&[7, 6, 9]), "abc ab<end>");
        assert_eq!(t.token_id("<end>"), Some(9));
        assert_eq!(t.vocab_size(), 10);

        let long = format!("{} 0", "YWFh".repeat(LONGEST_TOKEN / 3 + 1));
        for bad in [
            "YQ==",
            "YQ== x",
            "YQ 0",
            "Y!== 0",
            "=== 0",
            " 0",
            "YQ== -1",
            "YQ== 16777216",
            "YQ== 0\nYQ== 1",
            "YQ== 0\nYg== 0",
            &long,
        ] {
            let e = Tokenizer::from_tiktoken(bad.as_bytes(), &config("")).unwrap_err();
            assert!(e.to_string().contains("tiktoken.model"), "{bad}: {e}");
        }
        let e = Tokenizer::from_tiktoken(ranks.as_bytes(), &json::parse(b"{}").unwrap());
        assert!(e.unwrap_err().to_string().contains("pretokenize_regex"));
        let outside = r#", "added_tokens_decoder": {"99999999": {"content": "<x>"}}"#;
        assert!(Tokenizer::from_tiktoken(ranks.as_bytes(), &config(outside)).is_err());
    }

    #[test]
    fn out_of_range_token_ids_are_errors() {
        for id in ["-1", "4294967296", "16777216"] {
            for text in [
                format!(r#"{{"model":{{"type":"BPE","vocab":{{"a":{id}}},"merges":[]}}}}"#),
                format!(
                    r#"{{"added_tokens":[{{"id":{id},"content":"<x>"}}],
                       "model":{{"type":"BPE","vocab":{{"a":0}},"merges":[]}}}}"#
                ),
            ] {
                let file = json::parse(text.as_bytes()).unwrap();
                assert!(Tokenizer::from_json(&file).is_err(), "{text}");
            }
        }
    }

    #[test]
    fn a_normalizer_that_multiplies_a_text_is_an_error() {
        let unbounded = |steps: &[&str]| {
            let steps: Vec<String> = steps
                .iter()
                .map(|content| {
                    format!(
                        r#"{{"type":"Replace","pattern":{{"String":"a"}},"content":"{content}"}}"#
                    )
                })
                .collect();
            let text = format!(
                r#"{{"normalizer":{{"type":"Sequence","normalizers":[{}]}},
                   "model":{{"type":"BPE","byte_fallback":true,"vocab":{{"a":0}},
                   "merges":[]}}}}"#,
                steps.join(",")
            );
            let made = Tokenizer::from_json(&json::parse(text.as_bytes()).unwrap());
            made.is_err_and(|e| e.to_string().contains("grows a text without bound"))
        };
        let ten = "a".repeat(10);
        assert!(!unbounded(&["▁"]) && !unbounded(&[&ten]));
        assert!(unbounded(&[&ten, &ten]));
    }

    #[test]
    fn encodes_and_decodes_byte_level_bpe() {
        let t = tiny();
        let ids = t.encode("hello<|end|>hell é");
        let hello = t.token_id("hello").unwrap();
        let hell = t.token_id("hell").unwrap();
        assert_eq!(ids[..3], [hello, 300, hell]);
        assert_eq!(t.decode(&ids), "hello<|end|>hell é");
        // Streaming holds back a split two-byte character.
        let mut s = StreamDecoder::default();
        let text: String = ids.iter().map(|&id| s.push(&t, id)).collect();
        assert_eq!(text + &s.finish(), "hello<|end|>hell é");
        let e_bytes = t.encode("é");
        assert_eq!(e_bytes.len(), 2);
        let mut s = StreamDecoder::default();
        assert_eq!(s.push(&t, e_bytes[0]), "");
        assert_eq!(s.push(&t, e_bytes[1]), "é");
    }

    #[test]
    fn literal_text_and_spans() {
        let vocab = "\"<\": 0, \"e\": 1, \"n\": 2, \"d\": 3, \">\": 4, \"|\": 5, \"\u{c3}\": 6, \"\u{a9}\": 7, \"nd\": 8";
        let json = format!(
            r#"{{"normalizer": {{"type": "NFC"}}, "pre_tokenizer": {{"type": "ByteLevel"}},
                "added_tokens": [{{"id": 20, "content": "<|end|>", "special": true}},
                                 {{"id": 21, "content": "<end>", "special": false}}],
                "model": {{"type": "BPE", "vocab": {{{vocab}}}, "merges": ["n d"]}}}}"#
        );
        let t = Tokenizer::from_json(&json::parse(json.as_bytes()).unwrap()).unwrap();
        let text = "<|end|><end><end>";
        assert_eq!(t.encode_text(text), [20, 21, 21]);
        let (ids, spans) = t.encode_spans(text, &[7..12, 17..17]);
        assert_eq!(ids, [20, 0, 1, 8, 4, 21]);
        assert_eq!(spans, [0..7, 7..8, 8..9, 9..11, 11..12, 12..17]);
        // A token that only reaches into the range is one.
        assert_eq!(t.encode_literal(text, &[8..14, 17..17]), [20, 21, 21]);
        // `é` as two characters: both of its bytes' tokens stand for all three bytes.
        let (ids, spans) = t.encode_spans("de\u{301}d<end>", &[]);
        assert_eq!(ids, [3, 6, 7, 3, 21]);
        assert_eq!(spans, [0..1, 1..4, 1..4, 4..5, 5..10]);
        #[cfg(feature = "chat")]
        {
            assert_eq!(t.spelled_tokens("a<|end|>b<end>", false), [1..8, 9..14]);
            assert_eq!(t.spelled_tokens("a<|end|>b<end>", true).len(), 1);
        }
    }
}
