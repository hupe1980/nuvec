//! Freed device memory that waits for another use, by size.

use std::collections::{HashMap, VecDeque};

/// Free blocks by their addresses.
#[derive(Default)]
pub(crate) struct Cache {
    /// Each size's blocks with the time they were freed, oldest first.
    blocks: HashMap<usize, VecDeque<(u64, u64)>>,
    now: u64,
    bytes: usize,
}

impl Cache {
    pub(crate) fn bytes(&self) -> usize {
        self.bytes
    }

    pub(crate) fn put(&mut self, block: u64, size: usize) {
        self.now += 1;
        self.bytes += size;
        let blocks = self.blocks.entry(size).or_default();
        blocks.push_back((block, self.now));
    }

    /// The block of `size` freed last.
    pub(crate) fn take(&mut self, size: usize) -> Option<u64> {
        let (block, _) = self.blocks.get_mut(&size)?.pop_back()?;
        self.bytes -= size;
        Some(block)
    }

    /// Takes the blocks unused longest: `excess` bytes, and at least a quarter of all. Giving
    /// memory back waits for the GPU, so it has to stay rare.
    pub(crate) fn evict(&mut self, excess: usize) -> Vec<u64> {
        let wanted = excess.max(self.bytes / 4).min(self.bytes);
        let sizes = self.blocks.iter();
        let mut ages: Vec<(u64, usize)> = sizes
            .flat_map(|(&size, blocks)| blocks.iter().map(move |&(_, age)| (age, size)))
            .collect();
        ages.sort_unstable();
        let kept = self.bytes - wanted;
        let mut out = Vec::new();
        for (_, size) in ages {
            if self.bytes <= kept {
                break;
            }
            let oldest = self.blocks.get_mut(&size).and_then(VecDeque::pop_front);
            out.extend(oldest.map(|(block, _)| block));
            self.bytes -= size;
        }
        self.blocks.retain(|_, blocks| !blocks.is_empty());
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_oldest_blocks_leave_and_a_quarter_at_least() {
        let mut c = Cache::default();
        for block in 0..8 {
            c.put(block, if block % 2 == 0 { 100 } else { 300 });
        }
        assert_eq!(c.bytes(), 1600);
        // Used again, block 0 is the newest.
        assert_eq!(c.take(100), Some(6));
        c.put(6, 100);
        assert_eq!(c.evict(1), [0, 1]);
        assert_eq!(c.evict(500), [2, 3, 4]);
        assert_eq!((c.bytes(), c.take(300)), (700, Some(7)));
        assert_eq!(c.evict(usize::MAX), [5, 6]);
        assert_eq!((c.bytes(), c.take(100)), (0, None));
        assert!(c.evict(1).is_empty());
    }

    /// Steps that allocate and free while blocks nobody asks for fill the cache.
    #[test]
    fn a_full_cache_settles() {
        const LIMIT: usize = 1 << 20;
        let mut c = Cache::default();
        for block in 0..16 {
            c.put(block, 64 << 10);
        }
        let (mut waits, mut misses, mut next) = (0, 0, 100);
        for step in 0..1000 {
            let held = [48 << 10, 80 << 10].map(|size| {
                let block = c.take(size).unwrap_or_else(|| {
                    next += 1;
                    misses += usize::from(step > 1);
                    next
                });
                (block, size)
            });
            for (block, size) in held {
                c.put(block, size);
                if c.bytes() > LIMIT {
                    assert!(!c.evict(c.bytes() - LIMIT).is_empty());
                    waits += 1;
                }
            }
        }
        assert_eq!((waits, misses), (1, 0));
    }
}
