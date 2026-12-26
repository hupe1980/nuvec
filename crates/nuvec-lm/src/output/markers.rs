//! Text that may be the start of a marker waits until the marker is complete or ruled out. A
//! marker that begins with an added token of the vocabulary counts only where the model
//! produced that token, so the same characters quoted in prose or code stay text.

use std::collections::{BTreeSet, HashMap};
use std::sync::Arc;

use crate::Tokenizer;

/// The added tokens of a vocabulary (`<tool_call>`, `<|im_end|>`, …) by id.
#[derive(Debug, Clone, Default)]
pub struct Specials(HashMap<u32, String>);

impl Specials {
    /// From `(id, text)` pairs.
    pub fn new(tokens: impl IntoIterator<Item = (u32, String)>) -> Self {
        Self(tokens.into_iter().filter(|(_, t)| !t.is_empty()).collect())
    }

    /// The added tokens of `tokenizer`.
    pub fn of(tokenizer: &Tokenizer) -> Self {
        Self::new(
            tokenizer
                .added_tokens()
                .map(|(id, text)| (id, text.to_owned())),
        )
    }

    /// The tokens as `(id, text)`.
    #[cfg(feature = "constrain")]
    pub(crate) fn iter(&self) -> impl Iterator<Item = (u32, &str)> {
        self.0.iter().map(|(&id, text)| (id, text.as_str()))
    }

    /// Whether `marker` begins with an added token.
    fn gates(&self, marker: &str) -> bool {
        self.0.values().any(|t| marker.starts_with(t.as_str()))
    }
}

/// Text received and not yet classified.
#[derive(Debug, Default)]
pub(super) struct HoldBack {
    buf: String,
    /// Bytes of `buf` already taken.
    start: usize,
    /// Offset in the stream of `buf[0]`.
    base: usize,
    specials: Arc<Specials>,
    /// Stream offsets where the text of a produced added token starts.
    produced: BTreeSet<usize>,
    /// Whether a marker is gated, by marker.
    gated: HashMap<&'static str, bool>,
}

impl HoldBack {
    pub(super) fn new(specials: Arc<Specials>) -> Self {
        Self {
            specials,
            ..Self::default()
        }
    }

    /// A token and the text it made visible; `held` counts the bytes a stop matcher still
    /// holds back, the token's own text possibly among them.
    pub(super) fn push(&mut self, id: u32, text: &str, held: usize) {
        // The taken front is dropped once it outweighs the rest: linear over the stream.
        if self.start > 4096 && self.start * 2 > self.buf.len() {
            self.buf.drain(..self.start);
            self.base += self.start;
            self.start = 0;
            self.produced = self.produced.split_off(&self.base);
        }
        self.buf.push_str(text);
        if let Some(special) = self.specials.0.get(&id) {
            let end = self.base + self.buf.len() + held;
            self.produced.insert(end.saturating_sub(special.len()));
        }
    }

    pub(super) fn as_str(&self) -> &str {
        &self.buf[self.start..]
    }

    pub(super) fn is_empty(&self) -> bool {
        self.start == self.buf.len()
    }

    /// Offset in the stream of the pending text.
    pub(super) fn offset(&self) -> usize {
        self.base + self.start
    }

    /// Whether `marker` counts only where its token was produced.
    pub(super) fn gated(&mut self, marker: &'static str) -> bool {
        let specials = &self.specials;
        *self
            .gated
            .entry(marker)
            .or_insert_with(|| specials.gates(marker))
    }

    fn counts(&mut self, at: usize, marker: &'static str) -> bool {
        !self.gated(marker) || self.produced.contains(&(self.offset() + at))
    }

    /// Whether the pending text continues with `marker` at byte `at`.
    pub(super) fn at(&mut self, at: usize, marker: &'static str) -> bool {
        !marker.is_empty() && self.as_str()[at..].starts_with(marker) && self.counts(at, marker)
    }

    /// Whether the pending text from byte `at` on is a proper prefix of `marker`.
    pub(super) fn begins(&mut self, at: usize, marker: &'static str) -> bool {
        let rest = &self.as_str()[at..];
        rest.len() < marker.len()
            && marker.starts_with(rest)
            && (rest.is_empty() || self.counts(at, marker))
    }

    /// The first occurrence of any marker from byte `from` on, as `(byte, index)`; the
    /// longest marker at equal places.
    pub(super) fn find(&mut self, from: usize, markers: &[&'static str]) -> Option<(usize, usize)> {
        let mut best: Option<(usize, usize)> = None;
        for (i, &marker) in markers.iter().enumerate() {
            if marker.is_empty() {
                continue;
            }
            let mut from = from;
            while let Some(at) = self.as_str()[from..].find(marker).map(|n| from + n) {
                if self.counts(at, marker) {
                    let longer = |b: (usize, usize)| {
                        at < b.0 || at == b.0 && marker.len() > markers[b.1].len()
                    };
                    if best.is_none_or(longer) {
                        best = Some((at, i));
                    }
                    break;
                }
                // Markers are ASCII, so the next byte starts a character.
                from = at + 1;
            }
        }
        best
    }

    /// The bytes before an ending that could still begin one of `markers`.
    pub(super) fn safe(&mut self, markers: &[&'static str]) -> usize {
        let len = self.as_str().len();
        let mut keep = 0;
        for &marker in markers {
            let held = (1..marker.len().min(len + 1))
                .rev()
                .find(|&n| self.as_str().ends_with(&marker[..n]) && self.counts(len - n, marker));
            keep = keep.max(held.unwrap_or(0));
        }
        len - keep
    }

    /// Removes and returns the first `n` bytes.
    pub(super) fn take(&mut self, n: usize) -> &str {
        let start = self.start;
        self.start += n;
        &self.buf[start..self.start]
    }

    /// Drops the first `n` bytes.
    pub(super) fn skip(&mut self, n: usize) {
        self.start += n;
    }

    /// Drops leading characters that match, returning how many bytes went.
    pub(super) fn trim(&mut self, matches: impl Fn(char) -> bool) -> usize {
        let s = self.as_str();
        let n = s.len() - s.trim_start_matches(matches).len();
        self.start += n;
        n
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const CALL: &str = "<tool_call>";

    #[test]
    fn a_partial_marker_waits_and_is_released_on_a_mismatch() {
        let mut hb = HoldBack::default();
        hb.push(0, "é <tool", 0);
        let n = hb.safe(&[CALL]);
        assert_eq!(hb.take(n), "é ");
        hb.push(0, "box>", 0);
        let n = hb.safe(&[CALL]);
        assert_eq!(hb.take(n), "<toolbox>");
        assert!(hb.is_empty());
    }

    #[test]
    fn a_marker_with_a_token_counts_only_where_the_token_was_produced() {
        let specials = Specials::new([(7, CALL.to_owned()), (8, "<|open|>".to_owned())]);
        let mut hb = HoldBack::new(Arc::new(specials));
        hb.push(1, "say <tool_call> ", 0);
        assert_eq!(hb.find(0, &[CALL]), None);
        let n = hb.as_str().len();
        assert_eq!(hb.safe(&[CALL]), n);
        // The token's text is held by a stop matcher and arrives later.
        hb.push(7, "", CALL.len());
        hb.push(2, "<tool_call>x", 0);
        assert_eq!(hb.find(0, &[CALL]), Some((n, 0)));
        // A marker of several tokens is gated by its first.
        hb.push(8, "<|open|>", 0);
        hb.push(3, "tools", 0);
        let at = n + CALL.len() + 1;
        assert_eq!(hb.find(0, &["<|open|>tools"]), Some((at, 0)));
    }

    #[test]
    fn long_streams_keep_only_what_is_pending() {
        let mut hb = HoldBack::default();
        for _ in 0..10_000 {
            hb.push(0, "some text ", 0);
            let n = hb.as_str().len();
            hb.skip(n);
        }
        assert!(hb.buf.len() < 20_000);
        assert_eq!(hb.offset(), 100_000);
    }
}
