//! Scores of given next tokens for many prompts, and the pass over rows of tokens that
//! scores and embeddings share.

use std::collections::HashSet;

use crate::model::KvCache;
use crate::{LocalModel, Model};
use nuvec::{Array, DType, Error, Result, async_eval, ops};
use nuvec_nn::Module;

/// The tokens that run in one pass, padding included. Larger passes were no faster.
const PASS: usize = 2048;
/// Rows in one pass at most: the output head gives each the logits of the whole vocabulary.
const ROWS: usize = 64;
/// Positions that the caches of one pass hold at most, beginnings included.
const POSITIONS: usize = 8192;
/// Tokens that a shared beginning must save to be read by itself, which takes a pass.
const SAVING: usize = 256;

fn invalid(message: String) -> Error {
    Error::InvalidArgument(message)
}

/// The tokens that all `rows` begin with, but never the whole of one.
fn beginning(rows: &[impl AsRef<[u32]>]) -> usize {
    let Some((first, rest)) = rows.split_first() else {
        return 0;
    };
    let first = first.as_ref();
    rest.iter().fold(first.len() - 1, |n, row| {
        let row = row.as_ref();
        let alike = std::iter::zip(&first[..n], &row[..row.len() - 1]);
        alike.take_while(|(a, b)| a == b).count()
    })
}

/// How many of the rows with these lengths, the longest first, run in the next pass after
/// `shared` positions that each has in its cache.
fn pass(longest: usize, shared: usize, rows: usize) -> usize {
    let most = (PASS / longest).min(POSITIONS / (shared + longest));
    most.clamp(1, ROWS).min(rows)
}

impl Model {
    /// The logits of `tokens` after the last token of each of `rows`, `[rows, tokens]` in
    /// float32, before any sampling: to choose among given answers without generating.
    ///
    /// Rows of similar length run together, and what all rows begin with is read once. That
    /// changes a score by rounding: by up to about 0.3 in a bfloat16 model, and by less than
    /// 0.001 after [`to_float32`](Self::to_float32).
    ///
    /// ```no_run
    /// # fn f(model: &nuvec_lm::Model, prompts: &[Vec<u32>], yes: u32, no: u32) -> nuvec::Result<()> {
    /// let scores = model.next_logits(prompts, &[yes, no])?.to_vec::<f32>()?;
    /// let margins: Vec<f32> = scores.chunks(2).map(|s| s[0] - s[1]).collect();
    /// # Ok(())
    /// # }
    /// ```
    pub fn next_logits(&self, rows: &[impl AsRef<[u32]>], tokens: &[u32]) -> Result<Array> {
        if tokens.is_empty() {
            return Err(invalid("scores need at least one token".into()));
        }
        self.known(tokens, "the tokens to score")?;
        if rows.is_empty() {
            return ops::zeros([0, tokens.len()], DType::F32).check();
        }
        let asked = Array::from_slice(tokens, [tokens.len()]);
        self.after_rows(rows, |hidden| {
            ops::take(&self.logits(hidden), &asked, -1).astype(DType::F32)
        })
    }

    /// Computes in float32 from now on: quantized weights keep their codes and compute with
    /// float32 scales, other weights take twice the memory. Scores and embeddings then hardly
    /// depend on what runs together.
    pub fn to_float32(&mut self) -> Result<()> {
        for (name, a) in self.parameters() {
            if matches!(a.dtype(), DType::F16 | DType::BF16) {
                let a = a.astype(DType::F32);
                a.eval()?;
                self.load_weights_partial(std::collections::BTreeMap::from([(name, a)]))?;
            }
        }
        Ok(())
    }

    fn known(&self, ids: &[u32], what: &str) -> Result<()> {
        let size = self.config.vocab_size;
        match ids.iter().find(|&&id| id as usize >= size) {
            Some(id) => Err(invalid(format!(
                "{what}: {id} is outside the vocabulary of {size}"
            ))),
            None => Ok(()),
        }
    }

    /// `head` of the final hidden states (as [`Model::forward_hidden`] gives them,
    /// `[n, 1, ·]`) at the last token of each of `rows` (at least one), in their order.
    pub(crate) fn after_rows(
        &self,
        rows: &[impl AsRef<[u32]>],
        head: impl Fn(&Array) -> Array,
    ) -> Result<Array> {
        if self.stage().is_some() {
            return Err(invalid("a pipeline stage holds only its own layers".into()));
        }
        for (i, row) in rows.iter().enumerate() {
            if row.as_ref().is_empty() {
                return Err(invalid(format!("row {i} has no tokens")));
            }
            self.known(row.as_ref(), &format!("row {i}"))?;
        }
        let mut shared = beginning(rows);
        // Qwen 4 keeps an index of its keys that rows cannot share.
        if shared * (rows.len() - 1) < SAVING || self.config.qwen4.is_some() {
            shared = 0;
        }
        let mut begun = self.new_cache();
        if shared > 0 {
            crate::generate::prefill(self, &mut begun, &rows[0].as_ref()[..shared], PASS)?;
            begun.iter_mut().for_each(|c| c.shrink(&HashSet::new()));
        }
        let rest = |i: usize| &rows[i].as_ref()[shared..];
        let mut order: Vec<usize> = (0..rows.len()).collect();
        order.sort_by_key(|&i| std::cmp::Reverse(rest(i).len()));
        let mut passes: Vec<Array> = Vec::new();
        let mut left = &order[..];
        while let Some(&first) = left.first() {
            let mut longest = rest(first).len();
            let (group, later) = left.split_at(pass(longest, shared, left.len()));
            left = later;
            let mut cache: Vec<KvCache> = begun.iter().map(|c| c.repeated(group.len())).collect();
            // Only a row alone is longer than a pass.
            let read = (longest - 1) / PASS * PASS;
            if read > 0 {
                crate::generate::prefill(self, &mut cache, &rest(first)[..read], PASS)?;
                longest -= read;
            } else if shared == 0 {
                cache.iter_mut().for_each(KvCache::forget);
            }
            // No token sees a later one, so the padding needs no mask.
            let mut ids = vec![0u32; group.len() * longest];
            let mut last = Vec::with_capacity(group.len());
            for (row, (&i, ids)) in group.iter().zip(ids.chunks_mut(longest)).enumerate() {
                let new = &rest(i)[read..];
                ids[..new.len()].copy_from_slice(new);
                last.push((row * longest + new.len() - 1) as u32);
            }
            let ids = Array::from_slice(&ids, [group.len(), longest]);
            let hidden = self.forward_hidden(&ids, &mut cache).1;
            let width = hidden.shape().last().copied().unwrap_or(1);
            let last = Array::from_slice(&last, [last.len()]);
            let states = ops::take(&hidden.reshape([-1, width]), &last, 0);
            let out = head(&states.expand_dims(1)).squeeze(1);
            async_eval(&out)?;
            // One pass runs while the next is prepared.
            if let Some(before) = passes.last() {
                before.eval()?;
            }
            passes.push(out);
        }
        let mut place = vec![0u32; rows.len()];
        for (at, &i) in order.iter().enumerate() {
            place[i] = at as u32;
        }
        let place = Array::from_slice(&place, [place.len()]);
        let out = ops::take(&ops::concatenate(&passes, 0), &place, 0);
        out.eval()?;
        Ok(out)
    }
}

impl LocalModel {
    /// How strongly the model expects each of `answers` next after each of `prompts` (token
    /// ids): `[prompts, answers]` logits in float32, as [`Model::next_logits`]. The softmax of
    /// a row gives the answers' shares, the difference of two their log odds.
    ///
    /// An answer is one token of the vocabulary, such as `"yes"` or `"A"`; others are an
    /// error, as is a prompt longer than the model reads. [`chat_ids`](Self::chat_ids) makes
    /// the prompt of a conversation.
    pub fn score(
        &self,
        prompts: &[impl AsRef<[u32]>],
        answers: &[impl AsRef<str>],
    ) -> Result<Array> {
        let mut tokens = Vec::with_capacity(answers.len());
        for answer in answers.iter().map(AsRef::as_ref) {
            match self.tokenizer().encode_text(answer)[..] {
                [id] => tokens.push(id),
                ref ids => {
                    return Err(invalid(format!(
                        "the answer {answer:?} is {} tokens of this model; give answers of one \
                         token",
                        ids.len()
                    )));
                }
            }
        }
        for (i, prompt) in prompts.iter().enumerate() {
            self.fits(&format!("prompt {i}"), prompt.as_ref().len())?;
        }
        self.model().next_logits(prompts, &tokens)
    }

    /// Refuses a text of `tokens` tokens that the model cannot read.
    pub(crate) fn fits(&self, what: &str, tokens: usize) -> Result<()> {
        match (1..=self.longest).contains(&tokens) {
            true => Ok(()),
            false => Err(invalid(format!(
                "{what} has {tokens} tokens; the model reads 1 to {}",
                self.longest
            ))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{POSITIONS, ROWS, beginning, pass};

    #[test]
    fn a_shared_beginning_leaves_every_row_a_token() {
        assert_eq!(beginning(&[] as &[Vec<u32>]), 0);
        assert_eq!(beginning(&[vec![1, 2, 3]]), 2);
        assert_eq!(beginning(&[vec![1, 2, 3], vec![1, 2, 3]]), 2);
        assert_eq!(beginning(&[vec![1, 2, 3, 4], vec![1, 2]]), 1);
        assert_eq!(beginning(&[vec![1, 2], vec![1, 2, 3, 4]]), 1);
        assert_eq!(beginning(&[vec![1, 2, 3], vec![1, 5, 3], vec![1, 2, 3]]), 1);
        assert_eq!(beginning(&[vec![1], vec![1, 2]]), 0);
    }

    #[test]
    fn a_pass_is_bounded() {
        assert_eq!(pass(100, 0, 1000), 20);
        assert_eq!(pass(1, 0, 1000), ROWS);
        assert_eq!(pass(3000, 0, 1000), 1);
        assert_eq!(pass(10, 0, 3), 3);
        for shared in [0, 100, 4000, 100_000] {
            for longest in [1, 30, 2048] {
                let rows = pass(longest, shared, 1000);
                assert!(rows == 1 || rows * (shared + longest) <= POSITIONS);
            }
        }
    }
}
