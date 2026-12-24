//! Mini-batches of aligned arrays. The first axis identifies examples.
//!
//! ```
//! use nuvec_core::Array;
//! use nuvec_io::data::Batches;
//!
//! # fn main() -> nuvec_core::Result<()> {
//! let x = Array::from([1., 2., 3., 4., 5., 6.]).reshape([3, 2]);
//! let y = Array::from([0, 1, 0]);
//! let mut epoch = Batches::new(2).shuffle(7).iter([&x, &y])?;
//! let [features, labels] = epoch.next().unwrap();
//! assert_eq!(features.shape(), [2, 2]);
//! assert_eq!(labels.to_vec::<i32>()?, [0, 1]);
//! assert_eq!(epoch.next().unwrap()[0].shape(), [1, 2]);
//! # Ok(()) }
//! ```

use nuvec_core::{Array, Error, Result, with_stream};

/// A reusable batch layout. Each call to [`iter`](Self::iter) starts a new epoch.
#[derive(Clone, Copy, Debug)]
#[must_use]
pub struct Batches {
    size: usize,
    seed: Option<u32>,
    drop_last: bool,
}

impl Batches {
    /// Visit rows in order, keeping the final partial batch.
    pub fn new(size: usize) -> Self {
        Self {
            size,
            seed: None,
            drop_last: false,
        }
    }

    /// Shuffle rows before batching, using NumPy RandomState order.
    /// Change the seed for a different order each epoch.
    pub fn shuffle(mut self, seed: u32) -> Self {
        self.seed = Some(seed);
        self
    }

    /// Omit an incomplete final batch, for example to keep compiled shapes fixed.
    pub fn drop_last(mut self) -> Self {
        self.drop_last = true;
        self
    }

    fn ranges(self, rows: usize) -> Result<impl ExactSizeIterator<Item = std::ops::Range<usize>>> {
        if self.size == 0 {
            return Err(Error::InvalidArgument("batch size must be positive".into()));
        }
        let count = if self.drop_last {
            rows / self.size
        } else {
            rows.div_ceil(self.size)
        };
        Ok((0..count).map(move |i| {
            let start = i * self.size;
            start..start.saturating_add(self.size).min(rows)
        }))
    }

    /// Read aligned C-order NumPy columns on the stream selected at creation.
    ///
    /// The largest emitted batch must fit `max_bytes` across all columns. The
    /// budget excludes allocator overhead, device transfers and batches you retain.
    /// Each step reads its own range. Use `?` on the item to stop on I/O failure.
    /// Global shuffling requires resident arrays and is rejected here.
    ///
    /// ```no_run
    /// use nuvec_io::{NpyRows, data::Batches};
    /// # fn main() -> nuvec_core::Result<()> {
    /// let x = NpyRows::open("features.npy")?;
    /// let y = NpyRows::open("labels.npy")?;
    /// for batch in Batches::new(256).read_npy([&x, &y], 8 << 20)? {
    ///     let [features, labels] = batch?;
    ///     assert_eq!(features.shape()[0], labels.shape()[0]);
    /// }
    /// # Ok(()) }
    /// ```
    pub fn read_npy<const N: usize>(
        self,
        columns: [&crate::NpyRows; N],
        max_bytes: usize,
    ) -> Result<impl ExactSizeIterator<Item = Result<[Array; N]>>> {
        self.npy_epoch(columns, max_bytes, false)
    }

    /// Read up to the requested row count, shrinking batches to fit `max_bytes`
    /// across all columns. Every nonempty file must fit at least one row.
    ///
    /// [`drop_last`](Self::drop_last) drops a tail shorter than this adjusted
    /// size. For an exact row count use [`read_npy`](Self::read_npy).
    ///
    /// ```no_run
    /// use nuvec_io::{NpyRows, data::Batches};
    /// # fn main() -> nuvec_core::Result<()> {
    /// let x = NpyRows::open("features.npy")?;
    /// let y = NpyRows::open("targets.npy")?;
    /// for batch in Batches::new(4096).read_npy_up_to([&x, &y], 16 << 20)? {
    ///     let [features, targets] = batch?;
    ///     assert!(features.nbytes() + targets.nbytes() <= 16 << 20);
    /// }
    /// # Ok(()) }
    /// ```
    pub fn read_npy_up_to<const N: usize>(
        self,
        columns: [&crate::NpyRows; N],
        max_bytes: usize,
    ) -> Result<impl ExactSizeIterator<Item = Result<[Array; N]>>> {
        self.npy_epoch(columns, max_bytes, true)
    }

    /// Read the largest whole batches that fit a combined input byte limit.
    ///
    /// Rows stay in file order. The last batch may be smaller. Empty columns
    /// produce no batches and zero-byte rows fit together in one batch.
    /// The budget excludes retained results, allocator overhead and transfers.
    /// Use [`read_npy`](Self::read_npy) for an explicit row count.
    ///
    /// ```no_run
    /// use nuvec_io::{NpyRows, data::Batches};
    /// # fn main() -> nuvec_core::Result<()> {
    /// let x = NpyRows::open("features.npy")?;
    /// let y = NpyRows::open("labels.npy")?;
    /// for batch in Batches::read_npy_by_bytes([&x, &y], 8 << 20)? {
    ///     let [features, labels] = batch?;
    ///     assert_eq!(features.shape()[0], labels.shape()[0]);
    /// }
    /// # Ok(()) }
    /// ```
    pub fn read_npy_by_bytes<const N: usize>(
        columns: [&crate::NpyRows; N],
        max_bytes: usize,
    ) -> Result<impl ExactSizeIterator<Item = Result<[Array; N]>>> {
        Self::new(usize::MAX).read_npy_up_to(columns, max_bytes)
    }

    fn npy_epoch<const N: usize>(
        mut self,
        columns: [&crate::NpyRows; N],
        max_bytes: usize,
        shrink: bool,
    ) -> Result<impl ExactSizeIterator<Item = Result<[Array; N]>>> {
        if self.seed.is_some() {
            return Err(Error::InvalidArgument(
                "NumPy file batches require sequential access, omit shuffle".into(),
            ));
        }
        let rows = columns
            .first()
            .ok_or_else(|| Error::InvalidArgument("expected at least one column".into()))?
            .len();
        let mut row_bytes = 0usize;
        for (i, column) in columns.iter().enumerate() {
            if column.len() != rows {
                return Err(Error::InvalidArgument(format!(
                    "column {i} has {} rows, expected {rows}",
                    column.len()
                )));
            }
            if rows != 0 {
                row_bytes = row_bytes
                    .checked_add(column.row_bytes())
                    .ok_or_else(|| Error::InvalidArgument("combined row size overflow".into()))?;
            }
        }
        // Keep capacity independent of file length so drop_last recognizes short files.
        let capacity = max_bytes.checked_div(row_bytes).unwrap_or(usize::MAX);
        if shrink {
            self.size = self.size.min(capacity.max(1));
        }
        let ranges = self.ranges(rows)?;
        if (shrink || ranges.len() != 0) && self.size.min(rows) > capacity {
            if capacity == 0 {
                return Err(Error::InvalidArgument(format!(
                    "one row needs {row_bytes} bytes, budget is {max_bytes}"
                )));
            }
            return Err(Error::InvalidArgument(format!(
                "budget of {max_bytes} bytes allows a maximum batch size of {capacity} at {row_bytes} bytes per row"
            )));
        }
        let stream = nuvec_core::default_stream();
        Ok(ranges.map(move |range| {
            with_stream(stream, || {
                let arrays = columns
                    .iter()
                    .enumerate()
                    .map(|(i, column)| {
                        column.read(range.clone()).map_err(|error| match error {
                            Error::Io(message) => {
                                Error::Io(format!("column {i}, rows {range:?}: {message}"))
                            }
                            other => other,
                        })
                    })
                    .collect::<Result<Vec<_>>>()?;
                Ok(arrays.try_into().expect("one array per input column"))
            })
        }))
    }

    /// Iterate over aligned columns on the first column's stream.
    ///
    /// Ordered batches are slices. Shuffling stores one i32 per row and gathers
    /// only the requested batch. Empty inputs with a row axis yield no batches.
    /// Returns an error for zero batch size, missing columns, scalar or failed
    /// arrays, different devices or unequal row counts.
    pub fn iter<const N: usize>(
        self,
        columns: [&Array; N],
    ) -> Result<impl ExactSizeIterator<Item = [Array; N]>> {
        let first = columns
            .first()
            .ok_or_else(|| Error::InvalidArgument("expected at least one column".into()))?;
        for (i, column) in columns.iter().enumerate() {
            if let Some(error) = column.error() {
                return Err(error.clone());
            }
            if column.ndim() == 0 {
                return Err(Error::InvalidArgument(format!(
                    "column {i} needs a row axis"
                )));
            }
            if column.shape()[0] != first.shape()[0] || column.device() != first.device() {
                return Err(Error::InvalidArgument(format!(
                    "column {i} must have {} rows on {:?}",
                    first.shape()[0],
                    first.device()
                )));
            }
        }
        let rows = first.shape()[0] as usize;
        let ranges = self.ranges(rows)?;
        let order = if let Some(seed) = self.seed.filter(|_| ranges.len() != 0) {
            let mut ids = Vec::new();
            ids.try_reserve_exact(rows)
                .map_err(|_| Error::OutOfMemory {
                    bytes: rows.saturating_mul(4),
                    free: None,
                })?;
            ids.extend(0..first.shape()[0]);
            Shuffle::new(seed).shuffle(&mut ids);
            Some(ids)
        } else {
            None
        };
        let stream = first.stream();
        Ok(ranges.map(move |range| {
            with_stream(stream, || match &order {
                Some(ids) => {
                    let index = Array::from(&ids[range.clone()]);
                    columns.map(|x| x.take(&index, 0))
                }
                None => columns.map(|x| x.i(range.clone())),
            })
        }))
    }
}

/// Seeded Fisher–Yates shuffling for custom samplers and variable-length batches.
/// Repeated calls advance the same MT19937 state, as in NumPy RandomState.
pub struct Shuffle {
    mt: [u32; 624],
    index: usize,
}

impl Shuffle {
    /// Start a reproducible sequence of permutations.
    pub fn new(seed: u32) -> Self {
        let mut mt = [0u32; 624];
        mt[0] = seed;
        for i in 1..624 {
            mt[i] = 1_812_433_253u32
                .wrapping_mul(mt[i - 1] ^ (mt[i - 1] >> 30))
                .wrapping_add(i as u32);
        }
        Self { mt, index: 624 }
    }

    fn next_u32(&mut self) -> u32 {
        if self.index >= 624 {
            for i in 0..624 {
                let y = (self.mt[i] & 0x8000_0000) | (self.mt[(i + 1) % 624] & 0x7fff_ffff);
                self.mt[i] = self.mt[(i + 397) % 624] ^ (y >> 1) ^ ((y & 1) * 0x9908_b0df);
            }
            self.index = 0;
        }
        let mut y = self.mt[self.index];
        self.index += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c_5680;
        y ^= (y << 15) & 0xefc6_0000;
        y ^ (y >> 18)
    }

    /// `random_interval(max)`: uniform in `0..=max` by masked rejection.
    fn interval(&mut self, max: u32) -> u32 {
        if max == 0 {
            return 0;
        }
        let mask = u32::MAX >> max.leading_zeros();
        loop {
            let v = self.next_u32() & mask;
            if v <= max {
                return v;
            }
        }
    }

    /// Reorder a slice in place without allocating another copy.
    pub fn shuffle<T>(&mut self, values: &mut [T]) {
        for i in (1..values.len()).rev() {
            let j = if let Ok(max) = u32::try_from(i) {
                self.interval(max) as usize
            } else {
                let mask = usize::MAX >> i.leading_zeros();
                loop {
                    let bits = (u64::from(self.next_u32()) << 32) | u64::from(self.next_u32());
                    let value = bits as usize & mask;
                    if value <= i {
                        break value;
                    }
                }
            };
            values.swap(i, j);
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn first_draw_matches_random_state() {
        assert_eq!(super::Shuffle::new(0).next_u32(), 2_357_136_044);
    }
}
