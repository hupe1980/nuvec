use nuvec::{Array, DType, Error, Result, fast, graph, ops, with_stream};

/// Fixed-capacity causal attention for one inference layer and one request.
///
/// Feed only new `[batch, heads, tokens, width]` float32 chunks. Rotate new queries
/// and keys at [`Self::len`] before appending if the checkpoint uses RoPE.
pub struct AttentionCache {
    capacity: i32,
    len: i32,
    storage: Option<[Array; 2]>,
}

impl AttentionCache {
    /// Reserve a token limit. The first call to [`Self::attend`] sets the layout and device.
    pub fn new(capacity: i32) -> Result<Self> {
        if capacity <= 0 {
            return Err(Error::InvalidArgument(
                "attention cache capacity must be positive".into(),
            ));
        }
        Ok(Self {
            capacity,
            len: 0,
            storage: None,
        })
    }

    /// Maximum tokens per batch entry.
    pub fn capacity(&self) -> i32 {
        self.capacity
    }

    /// Number of committed tokens per batch entry.
    pub fn len(&self) -> i32 {
        self.len
    }

    /// Whether there are no committed tokens.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Start a new request with the same layout. Retains the allocation without erasing it.
    pub fn clear(&mut self) {
        self.len = 0;
    }

    /// Discard a suffix, for example after cancelling between steps.
    pub fn truncate(&mut self, len: i32) -> Result<()> {
        if !(0..=self.len).contains(&len) {
            return Err(Error::InvalidArgument(
                "cannot extend the attention cache by truncating".into(),
            ));
        }
        self.len = len;
        Ok(())
    }

    /// Append projected keys and values and return the new causal outputs on the input device.
    /// Uses the inverse square root of the head width as scale. This operation evaluates
    /// synchronously. Invalid inputs leave the prefix intact. A backend failure during
    /// execution discards the cache because the buffers may have been modified.
    pub fn attend(&mut self, q: &Array, k: &Array, v: &Array) -> Result<Array> {
        let invalid = |msg: &str| Error::InvalidArgument(format!("attention cache: {msg}"));
        let [batch, heads, tokens, width] = q.shape_n::<4>()?;
        let [_, kv, _, _] = k.shape_n::<4>()?;
        if batch <= 0
            || kv <= 0
            || heads <= 0
            || heads % kv != 0
            || tokens <= 0
            || width <= 0
            || k.shape() != [batch, kv, tokens, width]
            || v.shape_n::<4>()? != [batch, kv, tokens, width]
        {
            return Err(invalid(
                "expected matching [batch, heads, tokens, width] chunks and a whole number of queries per KV head",
            ));
        }
        if [q, k, v]
            .iter()
            .any(|a| a.dtype() != DType::F32 || a.stream() != q.stream() || graph::is_tracer(a))
        {
            return Err(invalid(
                "expected float32 inference inputs on the same stream",
            ));
        }
        if q.device().backend() == "cuda" && !matches!(width, 64 | 128 | 256) {
            return Err(invalid("CUDA requires head width 64, 128 or 256"));
        }
        let remaining = self.capacity - self.len;
        if tokens > remaining {
            return Err(invalid(&format!(
                "token capacity exceeded ({tokens} requested, {remaining} available). For a longer sequence, replay the prefix in a larger cache"
            )));
        }
        let shape = [batch, kv, self.capacity, width];
        if let Some([keys, _]) = &self.storage
            && (keys.shape() != shape || keys.stream() != q.stream())
        {
            return Err(invalid("layout or stream changed; create a new cache"));
        }
        with_stream(q.stream(), || {
            let [keys, values] = match self.storage.take() {
                Some(pair) => pair,
                None => [
                    ops::zeros(shape, DType::F32).check()?,
                    ops::zeros(shape, DType::F32).check()?,
                ],
            };
            // Release old handles before scheduling so the executor can donate both buffers.
            let start = std::mem::take(&mut self.len);
            let end = start + tokens;
            let write =
                |buffer: Array, chunk: &Array| buffer.slice_update(chunk, (.., .., start..end, ..));
            let keys = write(keys, k);
            let values = write(values, v);
            let y = fast::scaled_dot_product_attention(
                q,
                &keys.i((.., .., ..end)),
                &values.i((.., .., ..end)),
                (width as f32).sqrt().recip(),
                &fast::AttentionOptions::causal(),
            );
            y.eval()?;
            self.storage = Some([keys, values]);
            self.len = end;
            Ok(y)
        })
    }
}

#[test]
fn reuses_storage_after_clear() -> Result<()> {
    for device in ["cpu", "metal", "cuda"] {
        let Ok(device) = nuvec::Device::from_backend(device) else {
            continue;
        };
        with_stream(device, || -> Result<()> {
            let x = ops::ones([1, 2, 1, 64], DType::F32);
            let mut cache = AttentionCache::new(4)?;
            let ids =
                |c: &AttentionCache| c.storage.as_ref().unwrap().each_ref().map(Array::buffer_id);
            let first = cache.attend(&x, &x, &x)?;
            let initial = ids(&cache);
            assert!(initial.iter().all(Option::is_some));
            cache.attend(&x, &x, &x)?.eval()?;
            assert_eq!(ids(&cache), initial, "{device:?}");
            cache.clear();
            cache.attend(&x, &x, &x)?.eval()?;
            assert_eq!(ids(&cache), initial, "{device:?}");
            first.eval()
        })?;
    }
    Ok(())
}
