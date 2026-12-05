//! Four-stream hyper-connections and conditional-memory components for porting
//! DeepSeek-V4.1-Flash text layers. These use materialized floating-point weights.
//! The caller supplies checkpoint-derived token compression and hash parameters.
//! See the [original reference](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/tree/314113f8a7dadb388215396ba5fbee2c610a04d6/inference).

use nuvec::{Array, DType, Error, Result};

fn invalid(what: &str) -> Error {
    Error::InvalidArgument(format!("DeepSeek V4.1: {what}"))
}

fn float(x: &Array) -> bool {
    matches!(x.dtype(), DType::F32 | DType::F16 | DType::BF16)
}

fn stream_shape(x: &Array) -> Result<(i32, i32, i32)> {
    match x.shape() {
        &[b, t, 4, d] if b > 0 && t > 0 && d > 0 && float(x) => Ok((b, t, d)),
        _ => Err(invalid(
            "expected floating residuals [batch, length, 4, hidden]",
        )),
    }
}

/// Learned hyper-connection coefficients for one attention or feed-forward sublayer.
pub struct HyperMix {
    /// Carry these coefficients to the *next* sublayer's input collapse.
    pub next_pre: Array,
    post: Array,
    combine: Array,
}

impl HyperMix {
    /// Project the flattened, RMS-normalized stream and balance the four-by-four
    /// residual matrix using the V4.1 checkpoint's twenty Sinkhorn iterations.
    pub fn from_stream(
        stream: &Array,
        weight: &Array,
        scale: &Array,
        base: &Array,
    ) -> Result<Self> {
        let (b, t, d) = stream_shape(stream)?;
        let flat = d
            .checked_mul(4)
            .ok_or_else(|| invalid("stream width overflows"))?;
        if weight.shape() != [24, flat]
            || scale.shape() != [3]
            || base.shape() != [24]
            || ![weight, scale, base].into_iter().all(float)
        {
            return Err(invalid(
                "expected floating mix weights [24, 4*hidden], scales [3] and biases [24]",
            ));
        }
        let x = stream.reshape([b, t, flat]).astype(DType::F32);
        let rms = x.square().mean_keepdims(-1).add(1e-20f32).rsqrt();
        let projected = x.matmul(&weight.astype(DType::F32).t()).multiply(rms);
        let groups = projected.split_at(&[4, 8], -1);
        let biases = base.astype(DType::F32).split_at(&[4, 8], -1);
        let scales = scale.astype(DType::F32).split(3, -1);
        let mix = |i: usize| groups[i].multiply(&scales[i]).add(&biases[i]);
        let eps = 1e-6f32;
        let next_pre = mix(0).sigmoid().add(eps);
        let post = mix(1).sigmoid().multiply(2.0f32);
        let mut combine = mix(2).reshape([b, t, 4, 4]).softmax_precise(-1).add(eps);
        combine = combine.divide(combine.sum_keepdims(-2).add(eps));
        for _ in 1..20 {
            combine = combine.divide(combine.sum_keepdims(-1).add(eps));
            combine = combine.divide(combine.sum_keepdims(-2).add(eps));
        }
        Ok(Self {
            next_pre,
            post,
            combine,
        })
    }

    /// Collapse the incoming residual streams with the carried coefficients.
    /// For the first sublayer use [1, 0, 0, 0] at every position.
    pub fn collapse(stream: &Array, carried: &Array) -> Result<Array> {
        let (b, t, _) = stream_shape(stream)?;
        if carried.shape() != [b, t, 4] || !float(carried) {
            return Err(invalid(
                "expected floating carried weights [batch, length, 4]",
            ));
        }
        Ok(stream
            .astype(DType::F32)
            .multiply(carried.astype(DType::F32).expand_dims(-1))
            .sum(-2)
            .astype(stream.dtype()))
    }

    /// Expand the sublayer output and mix the original residual copies into it.
    pub fn expand(&self, stream: &Array, output: &Array) -> Result<Array> {
        let (b, t, d) = stream_shape(stream)?;
        if self.post.shape() != [b, t, 4]
            || output.shape() != [b, t, d]
            || output.dtype() != stream.dtype()
        {
            return Err(invalid(
                "sublayer output or saved mix does not match the residual stream",
            ));
        }
        let residual = self
            .combine
            .swapaxes(-1, -2)
            .matmul(&stream.astype(DType::F32));
        Ok(residual
            .add(
                self.post
                    .expand_dims(-1)
                    .multiply(output.astype(DType::F32).expand_dims(-2)),
            )
            .astype(stream.dtype()))
    }
}

/// Checkpoint-specific address parameters for one trained Engram table, shared across requests.
pub struct EngramLayout {
    token_map: Vec<u32>,
    pad: u32,
    multipliers: [i64; 4],
    buckets: [Vec<i32>; 3],
    heads: usize,
}

/// The three most recent compressed IDs of one sequence. A blocked position cuts lookback.
#[derive(Clone, Default)]
pub struct EngramHistory([Option<u32>; 3]);

impl EngramLayout {
    /// `pad_token` is an original token ID. Bucket sizes are ordered by n-gram length, then head.
    pub fn new(
        token_map: Vec<u32>,
        pad_token: u32,
        multipliers: [i64; 4],
        buckets: [Vec<i32>; 3],
    ) -> Result<Self> {
        let pad = *token_map
            .get(pad_token as usize)
            .ok_or_else(|| invalid("padding ID outside token map"))?;
        let heads = buckets[0].len();
        if heads == 0
            || buckets.iter().any(|b| b.len() != heads)
            || multipliers.iter().any(|m| *m <= 0 || m % 2 == 0)
        {
            return Err(invalid(
                "expected equally many hash heads and four positive odd multipliers",
            ));
        }
        buckets.iter().flatten().try_fold(0i32, |sum, &size| {
            if size < 2 {
                return Err(invalid("bucket size must be at least two"));
            }
            sum.checked_add(size)
                .ok_or_else(|| invalid("table row count exceeds i32"))
        })?;
        Ok(Self {
            token_map,
            pad,
            multipliers,
            buckets,
            heads,
        })
    }

    /// Produce position-major row IDs for one sequence. A `None` input denotes a blocked token.
    /// A rejected chunk leaves `history` usable for a retry.
    pub fn addresses(
        &self,
        history: &mut EngramHistory,
        tokens: &[Option<u32>],
    ) -> Result<Vec<i32>> {
        if tokens
            .iter()
            .flatten()
            .any(|&v| v as usize >= self.token_map.len())
        {
            return Err(invalid("token ID outside compression map"));
        }
        let count = tokens
            .len()
            .checked_mul(self.heads)
            .and_then(|n| n.checked_mul(3))
            .ok_or_else(|| invalid("hash result size overflows"))?;
        let mut result = Vec::new();
        result
            .try_reserve_exact(count)
            .map_err(|_| invalid("hash output exceeds available memory"))?;
        for &token in tokens {
            let current = token.map(|i| self.token_map[i as usize]);
            let mut rolling =
                i64::from(current.unwrap_or(self.pad)).wrapping_mul(self.multipliers[0]);
            let mut blocked = current.is_none();
            let mut offset = 0;
            for (lag, sizes) in self.buckets.iter().enumerate() {
                let prior = history.0[lag];
                blocked |= prior.is_none();
                let id = if blocked {
                    self.pad
                } else {
                    prior.unwrap_or(self.pad)
                };
                rolling ^= i64::from(id).wrapping_mul(self.multipliers[lag + 1]);
                for &size in sizes {
                    result.push(offset + rolling.rem_euclid(i64::from(size)) as i32);
                    offset += size;
                }
            }
            history.0.rotate_right(1);
            history.0[0] = current;
        }
        Ok(result)
    }
}

/// Read the selected rows of a materialized Engram table and inject a shared value into
/// each residual copy. `projection` maps the concatenated embeddings to four keys and one
/// value. `visible` has shape [batch, length] and disables the gate on blocked tokens.
pub fn engram_read(
    stream: &Array,
    row_ids: &[i32],
    table: &Array,
    projection: &Array,
    query_weight: &Array,
    key_weight: &Array,
    visible: &Array,
) -> Result<Array> {
    let (b, t, d) = stream_shape(stream)?;
    let positions = b as usize * t as usize;
    let [rows, width] = *table.shape() else {
        return Err(invalid("expected rank-two Engram table"));
    };
    let channels =
        i32::try_from(row_ids.len() / positions).map_err(|_| invalid("too many hash channels"))?;
    let packed = channels
        .checked_mul(width)
        .ok_or_else(|| invalid("embedding width overflows"))?;
    let projected = d
        .checked_mul(5)
        .ok_or_else(|| invalid("projection shape overflows"))?;
    if row_ids.is_empty()
        || !row_ids.len().is_multiple_of(positions)
        || channels % 3 != 0
        || width < 1
        || row_ids.iter().any(|i| !(0..rows).contains(i))
        || projection.shape() != [projected, packed]
        || query_weight.shape() != [4, d]
        || key_weight.shape() != [4, d]
        || ![table, projection, query_weight, key_weight]
            .into_iter()
            .all(float)
        || visible.shape() != [b, t]
        || visible.dtype() != DType::Bool
    {
        return Err(invalid(
            "invalid Engram row IDs, table, projection, stream weights or visibility mask",
        ));
    }
    let ids = Array::from_slice(row_ids, [b, t, channels]);
    let embedding = table
        .take(&ids, 0)
        .reshape([b, t, packed])
        .astype(DType::F32);
    let kv = embedding.matmul(&projection.astype(DType::F32).t());
    let parts = kv.split_at(&[4 * d], -1);
    let key = parts[0].reshape([b, t, 4, d]);
    let x = stream.astype(DType::F32);
    let weights = query_weight
        .astype(DType::F32)
        .multiply(key_weight.astype(DType::F32));
    let norm = |a: &Array| a.square().mean_keepdims(-1).add(1e-20f32).rsqrt();
    let dot = x
        .multiply(weights)
        .multiply(&key)
        .sum_keepdims(-1)
        .multiply(norm(&x))
        .multiply(norm(&key))
        .multiply((d as f32).sqrt().recip());
    let root = dot.abs().maximum(1e-6f32).sqrt();
    let negative = nuvec::ops::view(&dot, DType::I32).less(0i32);
    let gate = negative.select(root.negative(), &root).sigmoid();
    let gate = visible.expand_dims(-1).expand_dims(-1).select(gate, 0.0f32);
    Ok(x.add(gate.multiply(parts[1].expand_dims(-2)))
        .astype(stream.dtype()))
}
