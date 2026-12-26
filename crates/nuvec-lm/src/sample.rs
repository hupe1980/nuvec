//! Token sampling, as mlx-lm's `sample_utils`: filters on log-probabilities (top-p,
//! min-p, XTC, top-k; masked tokens get `-inf`), categorical sampling at a temperature,
//! and the logit processors ([`Penalties`]: logit bias, repetition, presence and frequency
//! penalties).

use std::sync::LazyLock;

use nuvec::{Array, DType, Error, Result, ScanOptions, random};

fn invalid(msg: String) -> Error {
    Error::InvalidArgument(msg)
}

/// Keeps the most likely tokens whose probabilities sum to at least `top_p` (nucleus
/// sampling, mlx-lm's `apply_top_p`).
pub fn apply_top_p(logprobs: &Array, top_p: f32) -> Result<Array> {
    let sorted = logprobs.sort(-1);
    let probs = sorted.astype(DType::F32).exp();
    // The mass of the tokens after each one (a reversed, exclusive running sum).
    let after = ScanOptions {
        reverse: true,
        exclusive: true,
    };
    let above = probs.cumsum_with(-1, after);
    let total = above
        .i((nuvec::Ellipsis, ..1))
        .add(probs.i((nuvec::Ellipsis, ..1)));
    let dropped = above.greater_equal(total.multiply(f64::from(top_p)));
    let threshold = sorted.take_along_axis(&dropped.sum_keepdims(-1), -1);
    logprobs
        .less(&threshold)
        .select(f64::NEG_INFINITY, logprobs)
        .check()
}

/// Keeps tokens at least `min_p` times as likely as the most likely one, and at least
/// `min_tokens_to_keep` tokens (mlx-lm's `apply_min_p`).
pub fn apply_min_p(logprobs: &Array, min_p: f32, min_tokens_to_keep: usize) -> Result<Array> {
    if !(0.0..=1.0).contains(&min_p) {
        return Err(invalid(format!("min_p must be in [0, 1], got {min_p}")));
    }
    if min_tokens_to_keep < 1 {
        return Err(invalid("min_tokens_to_keep must be at least 1".into()));
    }
    let scaled = logprobs.max_keepdims(-1).add(f64::from(min_p).ln());
    let mut remove = logprobs.less(&scaled);
    if min_tokens_to_keep > 1 {
        let keep = i32::try_from(min_tokens_to_keep)
            .map_err(|_| invalid(format!("min_tokens_to_keep {min_tokens_to_keep} too large")))?;
        let order = logprobs.argpartition(-keep, -1);
        let top_indices = order.i((nuvec::Ellipsis, -keep..));
        remove = remove.put_along_axis(&top_indices, Array::from(false), -1);
    }
    remove.select(f64::NEG_INFINITY, logprobs).check()
}

/// Keeps the `top_k` most likely tokens (mlx-lm's `apply_top_k`).
pub fn apply_top_k(logprobs: &Array, top_k: usize) -> Result<Array> {
    let vocab = logprobs.shape().last().copied().unwrap_or(0);
    let k = i32::try_from(top_k).ok().filter(|k| (1..vocab).contains(k));
    let Some(k) = k else {
        return Err(invalid(format!(
            "top_k must be in (0, {vocab}), got {top_k}"
        )));
    };
    let order = logprobs.negative().argpartition(k - 1, -1);
    let masked = order.i((nuvec::Ellipsis, k..));
    let inf = Array::from(f32::NEG_INFINITY).astype(logprobs.dtype());
    logprobs.put_along_axis(&masked, &inf, -1).check()
}

/// Exclude Top Choices (XTC): with probability `probability`, every token more likely than
/// `threshold` except the least likely of them is removed, sparing `special` tokens
/// (mlx-lm's `apply_xtc`). Each row tosses its own coin, with `key` or the next key of this
/// thread's sequence.
pub fn apply_xtc(
    logits: &Array,
    probability: f32,
    threshold: f32,
    special: &[u32],
    key: Option<&Array>,
) -> Result<Array> {
    if !(0.0..=0.5).contains(&threshold) {
        return Err(invalid(format!(
            "xtc_threshold must be in [0, 0.5], got {threshold}"
        )));
    }
    if !(0.0..=1.0).contains(&probability) {
        return Err(invalid(format!(
            "xtc_probability must be in [0, 1], got {probability}"
        )));
    }
    let probs = nuvec::ops::softmax(logits, -1);
    let least = probs
        .greater(f64::from(threshold))
        .select(&probs, f64::INFINITY)
        .min_keepdims(-1);
    let mut mask = probs.greater(&least);
    if !special.is_empty() {
        let ids = Array::from_slice(special, [special.len() as i32]);
        mask = mask.at((nuvec::Ellipsis, ids)).set(false);
    }
    let mut coins = logits.shape().to_vec();
    if let Some(last) = coins.last_mut() {
        *last = 1;
    }
    let coin = random::uniform(0.0, 1.0, coins, DType::F32, key);
    coin.greater(f64::from(probability))
        .select(logits, mask.select(f64::NEG_INFINITY, logits))
        .check()
}

/// A compiled draw: `(key, logits, 1 / temperature)` to the token.
type Compiled = Box<dyn Fn(&(Array, Array, Array)) -> Result<Array> + Send + Sync>;

/// A token drawn from `logits / temperature` (MLX's `random.categorical`, Gumbel-max), with
/// the next key of this thread's sequence. Compiled, as mlx-lm's `categorical_sampling`:
/// the noise, the scaling and the sum run as one kernel before the argmax.
pub fn categorical(logits: &Array, temperature: f32) -> Result<Array> {
    categorical_with(logits, temperature, None)
}

/// [`categorical`] with `key`, or the next key of this thread's sequence without.
pub fn categorical_with(logits: &Array, temperature: f32, key: Option<&Array>) -> Result<Array> {
    static DRAW: LazyLock<Compiled> = LazyLock::new(|| {
        Box::new(nuvec_compile::compile(
            |(key, logits, inverse): &(Array, Array, Array)| {
                let u = random::uniform(1e-30, 1.0, logits.shape(), DType::F32, key);
                let gumbel = u.log().negative().log().negative();
                let scaled = logits.astype(DType::F32).multiply(inverse);
                scaled.add(&gumbel).argmax(-1)
            },
        ))
    });
    // `1 / temperature` rounded to float32 once, as the weak scalar it replaces.
    let inverse = Array::from((1.0 / f64::from(temperature)) as f32);
    let key = match key {
        Some(k) => k.clone(),
        None => random::next_key(),
    };
    DRAW(&(key.check()?, logits.clone().check()?, inverse))
}

/// How the next token is chosen (mlx-lm's `make_sampler`).
#[derive(Debug, Clone, PartialEq)]
pub struct Sampler {
    /// At least 0 and finite; 0 picks the most likely token (the filters are then
    /// unused).
    pub temperature: f32,
    /// Nucleus sampling: keep the most likely tokens up to this probability mass, in
    /// [0, 1] (0 and 1 are off).
    pub top_p: f32,
    /// Keep tokens at least this fraction as likely as the most likely one, in [0, 1] (0
    /// is off).
    pub min_p: f32,
    /// Tokens min-p always keeps (at least 1).
    pub min_tokens_to_keep: usize,
    /// Keep only this many most likely tokens (0, or the vocabulary size or more, is off).
    pub top_k: usize,
    /// How often XTC removes the top choices, in [0, 1] (0 is off).
    pub xtc_probability: f32,
    /// The probability above which XTC counts a token as a top choice, in [0, 0.5].
    pub xtc_threshold: f32,
    /// Tokens XTC never removes. If there are none, [`LocalModel`](crate::LocalModel) puts in
    /// the line break and the end-of-sequence tokens, as mlx-lm's command.
    pub xtc_special_tokens: Vec<u32>,
}

impl Default for Sampler {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_p: 0.0,
            min_p: 0.0,
            min_tokens_to_keep: 1,
            top_k: 0,
            xtc_probability: 0.0,
            xtc_threshold: 0.1,
            xtc_special_tokens: Vec::new(),
        }
    }
}

impl Sampler {
    /// Checks the settings: a finite temperature of at least 0, `top_p` and `min_p` in
    /// [0, 1], and `min_tokens_to_keep` at least 1 (NaN is never valid). Generation calls
    /// it before it starts ([`generate`](crate::generate()), [`crate::speculative_generate`],
    /// [`crate::Batcher::submit`]).
    pub fn validate(&self) -> Result<()> {
        if !(self.temperature.is_finite() && self.temperature >= 0.0) {
            return Err(invalid(format!(
                "sampler: temperature must be finite and at least 0, got {}",
                self.temperature
            )));
        }
        if !(0.0..=1.0).contains(&self.top_p) {
            return Err(invalid(format!(
                "sampler: top_p must be in [0, 1], got {}",
                self.top_p
            )));
        }
        if !(0.0..=1.0).contains(&self.min_p) {
            return Err(invalid(format!(
                "sampler: min_p must be in [0, 1], got {}",
                self.min_p
            )));
        }
        if self.min_tokens_to_keep < 1 {
            return Err(invalid(
                "sampler: min_tokens_to_keep must be at least 1".into(),
            ));
        }
        if !(0.0..=1.0).contains(&self.xtc_probability) {
            return Err(invalid(format!(
                "sampler: xtc_probability must be in [0, 1], got {}",
                self.xtc_probability
            )));
        }
        if !(0.0..=0.5).contains(&self.xtc_threshold) {
            return Err(invalid(format!(
                "sampler: xtc_threshold must be in [0, 0.5], got {}",
                self.xtc_threshold
            )));
        }
        Ok(())
    }

    /// The next token for log-probabilities `[1, vocab]`: the filters in mlx-lm's order
    /// (top-p, min-p, XTC, top-k, as `make_sampler` chains them), then a categorical draw;
    /// greedy at temperature 0.
    pub fn sample(&self, logprobs: &Array) -> Result<Array> {
        self.sample_with(logprobs, None)
    }

    /// [`Sampler::sample`] drawing with `key` (or, without, the next key of this thread's
    /// sequence).
    pub fn sample_with(&self, logprobs: &Array, key: Option<&Array>) -> Result<Array> {
        self.validate()?;
        if self.temperature == 0.0 {
            return logprobs.argmax(-1).check();
        }
        // XTC's coin and the draw use separate keys.
        let (xtc_key, key) = match (self.xtc_probability > 0.0, key) {
            (true, Some(k)) => {
                let [a, b] = random::split_n::<2>(k);
                (Some(a), Some(b))
            }
            (_, k) => (None, k.cloned()),
        };
        let lp = self.filter(logprobs, xtc_key.as_ref())?;
        categorical_with(&lp, self.temperature, key.as_ref())
    }

    /// The distribution [`Sampler::sample`] draws from, `[..., vocab]` float32: the
    /// filters (top-p, min-p, XTC, top-k, in mlx-lm's order; XTC's coins are drawn), then the softmax at the
    /// temperature (a one-hot argmax at temperature 0). Speculative decoding verifies
    /// against it.
    pub fn probabilities(&self, logprobs: &Array) -> Result<Array> {
        self.validate()?;
        let vocab = logprobs.shape().last().copied().unwrap_or(0);
        if self.temperature == 0.0 {
            let best = logprobs.argmax_keepdims(-1);
            return nuvec::ops::arange(0, vocab, 1)
                .equal(&best)
                .astype(DType::F32)
                .check();
        }
        let lp = self.filter(logprobs, None)?;
        let inverse = (1.0 / f64::from(self.temperature)) as f32;
        nuvec::ops::softmax(&lp.astype(DType::F32).multiply(inverse), -1).check()
    }

    /// The filters in mlx-lm's order: top-p, min-p, XTC, top-k.
    fn filter(&self, logprobs: &Array, xtc_key: Option<&Array>) -> Result<Array> {
        let mut lp = logprobs.clone();
        if 0.0 < self.top_p && self.top_p < 1.0 {
            lp = apply_top_p(&lp, self.top_p)?;
        }
        if self.min_p != 0.0 {
            lp = apply_min_p(&lp, self.min_p, self.min_tokens_to_keep)?;
        }
        if self.xtc_probability > 0.0 {
            lp = apply_xtc(
                &lp,
                self.xtc_probability,
                self.xtc_threshold,
                &self.xtc_special_tokens,
                xtc_key,
            )?;
        }
        let vocab = logprobs.shape().last().map_or(0, |&v| v as usize);
        // Keeping the whole vocabulary (or more) filters nothing.
        if self.top_k > 0 && self.top_k < vocab {
            lp = apply_top_k(&lp, self.top_k)?;
        }
        Ok(lp)
    }
}

/// Logit processors applied before sampling, in mlx-lm's order (`make_logits_processors`):
/// the bias, then the repetition, presence and frequency penalties over the last tokens
/// (the prompt's included). None by default.
#[derive(Debug, Clone, PartialEq)]
pub struct Penalties {
    /// Added to the logits of these tokens.
    pub logit_bias: Vec<(u32, f32)>,
    /// Divides the positive and multiplies the negative logits of recent tokens, at least 0
    /// (0 is off; 1 changes nothing).
    pub repetition_penalty: f32,
    /// The tokens the repetition penalty looks back over (mlx-lm's 20).
    pub repetition_context_size: usize,
    /// Subtracted once from the logit of each recent token (0 is off).
    pub presence_penalty: f32,
    /// The tokens the presence penalty looks back over (mlx-lm's 20).
    pub presence_context_size: usize,
    /// Subtracted from the logit of a recent token once per occurrence (0 is off).
    pub frequency_penalty: f32,
    /// The tokens the frequency penalty looks back over (mlx-lm's 20).
    pub frequency_context_size: usize,
}

impl Default for Penalties {
    fn default() -> Self {
        Self {
            logit_bias: Vec::new(),
            repetition_penalty: 0.0,
            repetition_context_size: 20,
            presence_penalty: 0.0,
            presence_context_size: 20,
            frequency_penalty: 0.0,
            frequency_context_size: 20,
        }
    }
}

impl Penalties {
    /// Checks the settings: finite values, and a repetition penalty of at least 0.
    pub fn validate(&self) -> Result<()> {
        if !(self.repetition_penalty.is_finite() && self.repetition_penalty >= 0.0) {
            return Err(invalid(format!(
                "penalties: repetition_penalty must be finite and at least 0, got {}",
                self.repetition_penalty
            )));
        }
        let finite = [self.presence_penalty, self.frequency_penalty]
            .into_iter()
            .chain(self.logit_bias.iter().map(|&(_, b)| b))
            .all(f32::is_finite);
        if !finite {
            return Err(invalid(
                "penalties: presence, frequency and bias values must be finite".into(),
            ));
        }
        Ok(())
    }

    /// Whether nothing is applied.
    pub fn is_empty(&self) -> bool {
        self.logit_bias.is_empty() && self.window() == 0
    }

    /// How many recent tokens the active penalties look back over.
    pub(crate) fn window(&self) -> usize {
        [
            (self.repetition_penalty, self.repetition_context_size),
            (self.presence_penalty, self.presence_context_size),
            (self.frequency_penalty, self.frequency_context_size),
        ]
        .into_iter()
        .filter(|&(p, _)| p != 0.0)
        .map(|(_, n)| n)
        .max()
        .unwrap_or(0)
    }

    /// `logits` (`[1, vocab]`) after the processors, given the token history (`[n]`,
    /// oldest first).
    pub fn apply(&self, history: &Array, logits: &Array) -> Result<Array> {
        let mut logits = logits.clone();
        if !self.logit_bias.is_empty() {
            let (ids, bias): (Vec<u32>, Vec<f32>) = self.logit_bias.iter().copied().unzip();
            let vocab = logits.shape().last().copied().unwrap_or(0);
            if let Some(id) = ids.iter().find(|&&id| i64::from(id) >= i64::from(vocab)) {
                return Err(invalid(format!(
                    "penalties: logit_bias names token {id}, outside the vocabulary of {vocab}"
                )));
            }
            let n = ids.len() as i32;
            let ids = Array::from_slice(&ids, [1, n]);
            let bias = Array::from_slice(&bias, [1, n]).astype(logits.dtype());
            logits = logits.scatter_add_along_axis(&ids, &bias, -1);
        }
        let len = history.shape().first().copied().unwrap_or(0);
        let recent = |size: usize| {
            let size = i32::try_from(size).unwrap_or(i32::MAX).min(len);
            history.i(len - size..).reshape([1, -1])
        };
        if len > 0 && self.repetition_penalty != 0.0 {
            let ids = recent(self.repetition_context_size);
            let picked = logits.take_along_axis(&ids, -1);
            let p = f64::from(self.repetition_penalty);
            let penalized = picked
                .less(0.0)
                .select(picked.multiply(p), picked.divide(p));
            logits = logits.put_along_axis(&ids, &penalized, -1);
        }
        if len > 0 && self.presence_penalty != 0.0 {
            let ids = recent(self.presence_context_size);
            let picked = logits.take_along_axis(&ids, -1);
            let penalized = picked.subtract(f64::from(self.presence_penalty));
            logits = logits.put_along_axis(&ids, &penalized, -1);
        }
        if len > 0 && self.frequency_penalty != 0.0 {
            let ids = recent(self.frequency_context_size);
            let minus = Array::from(-self.frequency_penalty)
                .astype(logits.dtype())
                .broadcast_to(ids.shape());
            logits = logits.scatter_add_along_axis(&ids, &minus, -1);
        }
        logits.check()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Expected values from mlx-lm 0.32.2's `make_logits_processors` and `apply_xtc`.
    #[test]
    fn penalties_match_mlx_lm() {
        let logits = Array::from_slice(&[1.0f32, -2.0, 3.0, 0.5, -1.0, 2.0], [1, 6]);
        let history = Array::from_slice(&[5u32, 0, 1, 1, 4], [5]);
        let penalties = Penalties {
            logit_bias: vec![(2, 1.0), (3, -0.5)],
            repetition_penalty: 2.0,
            repetition_context_size: 4,
            presence_penalty: 0.5,
            presence_context_size: 3,
            frequency_penalty: 0.25,
            frequency_context_size: 20,
        };
        assert_eq!(penalties.window(), 20);
        let out = penalties.apply(&history, &logits).unwrap();
        assert_eq!(
            out.to_vec::<f32>().unwrap(),
            [0.25, -5.0, 4.0, 0.0, -2.75, 1.75]
        );
        assert!(Penalties::default().is_empty());
        let bad = Penalties {
            repetition_penalty: -1.0,
            ..Default::default()
        };
        assert!(bad.validate().is_err());
    }

    #[test]
    fn xtc_matches_mlx_lm() {
        let lp = Array::from_slice(&[0.0f32, -0.5, -1.0, -3.0, -4.0], [1, 5]);
        let inf = f32::NEG_INFINITY;
        let out = apply_xtc(&lp, 1.0, 0.1, &[], None).unwrap();
        assert_eq!(out.to_vec::<f32>().unwrap(), [inf, inf, -1.0, -3.0, -4.0]);
        let out = apply_xtc(&lp, 1.0, 0.1, &[0], None).unwrap();
        assert_eq!(out.to_vec::<f32>().unwrap(), [0.0, inf, -1.0, -3.0, -4.0]);
        let out = apply_xtc(&lp, 0.0, 0.1, &[], None).unwrap();
        assert_eq!(out.to_vec::<f32>().unwrap(), [0.0, -0.5, -1.0, -3.0, -4.0]);
        assert!(apply_xtc(&lp, 1.0, 0.6, &[], None).is_err());
        // Every row tosses its own coin.
        let rows = lp.broadcast_to([64, lp.shape()[1]]);
        let key = random::key(3);
        let out = apply_xtc(&rows, 0.5, 0.1, &[], Some(&key)).unwrap();
        let cut = out.equal(f64::NEG_INFINITY).any(-1);
        let cut = cut.astype(DType::I32).sum(..).item::<i32>().unwrap();
        assert!((16..=48).contains(&cut), "{cut} of 64 rows cut");
    }
}
