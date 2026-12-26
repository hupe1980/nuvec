//! Tables that stay in files and are read a few rows at a time.

use std::fs::File;
use std::hash::{Hash, Hasher};
use std::panic::Location;
use std::path::Path;
use std::sync::Arc;

use crate::buffer::Buffer;
use crate::file::read_exact_at;
use crate::primitive::Primitive;
use crate::{Array, Category, DType, Error, Result, ops, shape};

/// Rows looked up per reading thread, or their bytes: fewer are read on the evaluating thread.
const PER_THREAD: usize = 512;
const BYTES_PER_THREAD: usize = 4 << 20;
/// At most this many reading threads.
const MAX_THREADS: usize = 8;

/// A table stored in files, whose rows are read when an evaluated
/// [`take`](FileRows::take) needs them. It holds no memory besides the open files: for embedding tables too
/// large to load, of which each step reads a few rows. The system's file cache keeps the
/// rows in use.
///
/// The bytes are read as they are (little-endian elements at any alignment), so a table can
/// be a tensor of a checkpoint, or several that follow each other.
///
/// ```
/// use nuvec_core::{DType, FileRows, array};
///
/// # fn main() -> nuvec_core::Result<()> {
/// # if cfg!(miri) { return Ok(()); } // no file system under Miri's isolation
/// let path = std::env::temp_dir().join("nuvec-file-rows-doc.bin");
/// let bytes: Vec<u8> = (0..6).flat_map(|v| (v as f32).to_le_bytes()).collect();
/// std::fs::write(&path, bytes).unwrap();
/// // Rows 0 and 1 start at byte 8, row 2 at byte 0.
/// let table = FileRows::open(&[(&path, 8, 2), (&path, 0, 1)], &[2], DType::F32)?;
/// let rows = table.take(&array![2, 0]);
/// assert_eq!(rows.to_vec::<f32>()?, [0.0, 1.0, 2.0, 3.0]);
/// # Ok(())
/// # }
/// ```
#[derive(Clone)]
pub struct FileRows {
    table: Arc<Table>,
}

struct Table {
    parts: Vec<Part>,
    rows: usize,
    /// A row's shape and bytes.
    row: Vec<usize>,
    row_bytes: usize,
    /// Bytes of each row that no file holds, zeros behind the others.
    room: usize,
    dtype: DType,
}

struct Part {
    file: Arc<File>,
    path: Arc<Path>,
    /// Where its first row starts in the file.
    offset: u64,
    /// The table's row it starts at.
    first: usize,
}

impl std::fmt::Debug for FileRows {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FileRows")
            .field("shape", &self.shape())
            .field("dtype", &self.table.dtype)
            .finish_non_exhaustive()
    }
}

/// Equal by identity: two lookups are the same work only in one open table.
impl PartialEq for FileRows {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.table, &other.table)
    }
}

impl Eq for FileRows {}

impl Hash for FileRows {
    fn hash<H: Hasher>(&self, state: &mut H) {
        (Arc::as_ptr(&self.table) as usize).hash(state);
    }
}

impl FileRows {
    /// A table of rows of shape `row` out of `parts`, in order: `(file, the byte its first
    /// row starts at, its rows)`. The rows of a part follow each other.
    pub fn open<P: AsRef<Path>>(
        parts: &[(P, u64, usize)],
        row: &[usize],
        dtype: DType,
    ) -> Result<Self> {
        let row_bytes = shape::checked_nbytes(row, dtype.size())?;
        let mut open: Vec<(Arc<Path>, Arc<File>, u64)> = Vec::new();
        let mut rows = 0usize;
        let mut table = Vec::with_capacity(parts.len());
        for (path, offset, n) in parts {
            let path = path.as_ref();
            let io = |e: std::io::Error| Error::Io(format!("{}: {e}", path.display()));
            let known = open.iter().find(|(p, ..)| **p == *path).cloned();
            let (path, file, len) = match known {
                Some(file) => file,
                None => {
                    let file = File::open(path).map_err(io)?;
                    let len = file.metadata().map_err(io)?.len();
                    open.push((path.into(), Arc::new(file), len));
                    open[open.len() - 1].clone()
                }
            };
            let end = (*n as u64)
                .checked_mul(row_bytes as u64)
                .and_then(|n| offset.checked_add(n));
            if end.is_none_or(|end| end > len) {
                return Err(Error::Io(format!(
                    "{}: {n} rows of {row_bytes} bytes at byte {offset} exceed the file's {len} \
                     bytes",
                    path.display()
                )));
            }
            table.push(Part {
                file,
                path,
                offset: *offset,
                first: rows,
            });
            rows = rows
                .checked_add(*n)
                .filter(|&rows| i32::try_from(rows).is_ok())
                .ok_or_else(|| Error::InvalidArgument("a table has too many rows".into()))?;
        }
        Ok(Self {
            table: Arc::new(Table {
                parts: table,
                rows,
                row: row.to_vec(),
                row_bytes,
                room: 0,
                dtype,
            }),
        })
    }

    /// The table's shape: its rows, then a row's shape.
    pub fn shape(&self) -> Vec<usize> {
        let mut shape = vec![self.table.rows];
        shape.extend(&self.table.row);
        shape
    }

    /// The elements' dtype.
    pub fn dtype(&self) -> DType {
        self.table.dtype
    }

    /// The bytes of the whole table in its files.
    pub fn nbytes(&self) -> usize {
        self.table.rows * self.table.row_bytes
    }

    /// The rows at `rows` (integers of any shape, which a row's shape follows), read from the
    /// files when the result is evaluated, on the CPU. A row outside the table fails the
    /// evaluation. No gradient flows into the table.
    #[track_caller]
    pub fn take(&self, rows: &Array) -> Array {
        Array::sticky("file_rows", Location::caller(), &[rows], || {
            if !matches!(
                rows.dtype().category(),
                Category::Signed | Category::Unsigned
            ) {
                return Err(Error::unsupported_dtype("file_rows", rows.dtype()));
            }
            let rows = rows.try_astype(DType::I64)?;
            Ok(Array::from_op(Primitive::FileRows(self.clone()), vec![rows])?.swap_remove(0))
        })
    }

    /// The whole table as an array, read when it is evaluated.
    #[track_caller]
    pub fn array(&self) -> Array {
        self.take(&ops::arange(0, self.table.rows as i64, 1))
    }

    /// The shape of the rows at indices of shape `at`.
    pub(crate) fn taken(&self, at: &[usize]) -> Vec<usize> {
        [at, &self.table.row].concat()
    }

    /// Reads the rows at `rows`.
    pub(crate) fn read(&self, rows: &[i64]) -> Result<Buffer> {
        // Browsers have no files, so no table opens there; its reader would only add size.
        if cfg!(target_arch = "wasm32") {
            return Err(Error::Io("no file system".into()));
        }
        let t = &*self.table;
        let row_bytes = t.row_bytes + t.room;
        let len = shape::checked_nbytes(&[rows.len()], row_bytes)?;
        let mut out = Buffer::try_alloc(len)?;
        if len == 0 {
            return Ok(out);
        }
        let threads = std::thread::available_parallelism()
            .map_or(1, usize::from)
            .min(MAX_THREADS)
            .min(rows.len().div_ceil(PER_THREAD).max(len / BYTES_PER_THREAD))
            .min(rows.len());
        let each = rows.len().div_ceil(threads);
        let bytes = &mut out.bytes_mut()[..len];
        let mut work = rows.chunks(each).zip(bytes.chunks_mut(each * row_bytes));
        let mine = work.next();
        std::thread::scope(|s| {
            let others: Vec<_> = work.map(|(r, b)| s.spawn(|| t.read(r, b))).collect();
            let mut result = mine.map_or(Ok(()), |(r, b)| t.read(r, b));
            for other in others {
                let other = other.join().unwrap_or_else(|_| {
                    Err(Error::Io("a thread reading table rows panicked".into()))
                });
                result = result.and(other);
            }
            result
        })?;
        Ok(out)
    }
}

/// An open file whose arrays are read when they are evaluated: the reads run while the GPU
/// works on what comes before them. The file may be replaced meanwhile, not written to.
///
/// ```
/// use nuvec_core::{DType, LazyFile};
///
/// # fn main() -> nuvec_core::Result<()> {
/// # if cfg!(miri) { return Ok(()); } // no file system under Miri's isolation
/// let path = std::env::temp_dir().join("nuvec-lazy-file-doc.bin");
/// let bytes: Vec<u8> = [1.0f32, 2.0, 3.0, 4.0].iter().flat_map(|v| v.to_le_bytes()).collect();
/// std::fs::write(&path, bytes).unwrap();
/// let file = LazyFile::open(&path)?;
/// let a = file.array(0, DType::F32, &[2, 2])?;
/// assert_eq!(a.to_vec::<f32>()?, [1.0, 2.0, 3.0, 4.0]);
/// // Zeros up to a length of 3 along axis 1, to be written later.
/// let a = file.array_with_room(0, DType::F32, &[2, 2], (1, 3))?;
/// assert_eq!(a.to_vec::<f32>()?, [1.0, 2.0, 0.0, 3.0, 4.0, 0.0]);
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone)]
pub struct LazyFile {
    file: Arc<File>,
    path: Arc<Path>,
    len: u64,
}

impl LazyFile {
    /// Opens the file at `path`.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let file = File::open(path).map_err(|e| Error::Io(format!("{}: {e}", path.display())))?;
        Self::from_file(file, path)
    }

    /// An open file; errors name `path`.
    pub fn from_file(file: File, path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let meta = file.metadata();
        let meta = meta.map_err(|e| Error::Io(format!("{}: {e}", path.display())))?;
        Ok(Self {
            file: Arc::new(file),
            path: path.into(),
            len: meta.len(),
        })
    }

    /// The row-major array of `dtype` and `shape` at byte `offset`, of any alignment.
    pub fn array(&self, offset: u64, dtype: DType, shape: &[usize]) -> Result<Array> {
        let axis = shape.len().saturating_sub(2);
        self.lay_out(offset, dtype, shape, axis, None)
    }

    /// [`array`](Self::array) with zeros behind it along `axis`, up to a length of `n`. The
    /// room costs no copy: the file's bytes are read to where they stay.
    pub fn array_with_room(
        &self,
        offset: u64,
        dtype: DType,
        shape: &[usize],
        (axis, n): (usize, usize),
    ) -> Result<Array> {
        if shape.get(axis).is_none_or(|&d| d > n) {
            return Err(Error::InvalidArgument(format!(
                "no room up to {n} along axis {axis} of {shape:?}"
            )));
        }
        self.lay_out(offset, dtype, shape, axis, Some(n))
    }

    /// The array as a table whose rows are what follows the axes before `axis`.
    fn lay_out(
        &self,
        offset: u64,
        dtype: DType,
        shape: &[usize],
        axis: usize,
        room: Option<usize>,
    ) -> Result<Array> {
        let nbytes = shape::checked_nbytes(shape, dtype.size())?;
        if offset
            .checked_add(nbytes as u64)
            .is_none_or(|end| end > self.len)
        {
            return Err(Error::Io(format!(
                "{}: {nbytes} bytes at byte {offset} exceed the file's {} bytes",
                self.path.display(),
                self.len
            )));
        }
        let (outer, row) = shape.split_at(axis);
        let rows: usize = outer.iter().product();
        let mut full = row.to_vec();
        if let (Some(d), Some(n)) = (full.first_mut(), room) {
            *d = n;
        }
        let row_bytes = shape::checked_nbytes(row, dtype.size())?;
        let table = FileRows {
            table: Arc::new(Table {
                parts: vec![Part {
                    file: self.file.clone(),
                    path: self.path.clone(),
                    offset,
                    first: 0,
                }],
                rows,
                room: shape::checked_nbytes(&full, dtype.size())? - row_bytes,
                row: full,
                row_bytes,
                dtype,
            }),
        };
        let index: Vec<i64> = (0..rows as i64).collect();
        let outer: Vec<i32> = outer.iter().map(|&d| d as i32).collect();
        table.take(&Array::from_slice(&index, outer)).check()
    }
}

impl Table {
    fn read(&self, rows: &[i64], out: &mut [u8]) -> Result<()> {
        let each = self.row_bytes + self.room;
        for (&row, out) in rows.iter().zip(out.chunks_exact_mut(each)) {
            let (out, room) = out.split_at_mut(self.row_bytes);
            room.fill(0);
            let at = usize::try_from(row)
                .ok()
                .filter(|&r| r < self.rows)
                .ok_or_else(|| {
                    Error::InvalidArgument(format!("row {row} of a table of {} rows", self.rows))
                })?;
            // The last part that starts at or before the row (empty parts start where the
            // next one does).
            let part = &self.parts[self.parts.partition_point(|p| p.first <= at) - 1];
            let offset = part.offset + ((at - part.first) * self.row_bytes) as u64;
            read_exact_at(&part.file, out, offset)
                .map_err(|e| Error::Io(format!("{}: {e}", part.path.display())))?;
        }
        Ok(())
    }
}

#[cfg(test)]
#[cfg_attr(miri, allow(unused))]
mod tests {
    use super::*;
    use crate::{array, grad, vmap};

    /// Rows of `[2]` i32: `[10·row, 10·row + 1]`, in two files at odd offsets, one part empty.
    fn table(name: &str) -> FileRows {
        let dir = std::env::temp_dir();
        let path = |part: usize| {
            dir.join(format!(
                "nuvec-file-rows-{name}-{part}-{}",
                std::process::id()
            ))
        };
        let bytes = |rows: std::ops::Range<i32>| -> Vec<u8> {
            rows.flat_map(|r| [10 * r, 10 * r + 1])
                .flat_map(i32::to_le_bytes)
                .collect()
        };
        let first = [vec![7u8; 3], bytes(0..5), vec![7; 2], bytes(9..2000)].concat();
        let second = [vec![7u8; 1], bytes(5..9)].concat();
        std::fs::write(path(0), first).unwrap();
        std::fs::write(path(1), second).unwrap();
        let parts = [
            (path(0), 3, 5),
            (path(1), 0, 0),
            (path(1), 1, 4),
            (path(0), 45, 1991),
        ];
        let table = FileRows::open(&parts, &[2], DType::I32).unwrap();
        for part in [0, 1] {
            std::fs::remove_file(path(part)).unwrap(); // it stays open
        }
        table
    }

    #[test]
    #[cfg_attr(miri, ignore)] // no file system under Miri's isolation
    fn takes_rows_across_parts() {
        let t = table("take");
        assert_eq!(t.shape(), [2000, 2]);
        let rows = array![[4, 5, 1999], [8, 9, 0]];
        let got = t.take(&rows);
        assert_eq!(got.shape(), [2, 3, 2]);
        let want: Vec<i32> = [4, 5, 1999, 8, 9, 0]
            .iter()
            .flat_map(|r| [10 * r, 10 * r + 1])
            .collect();
        assert_eq!(got.to_vec::<i32>().unwrap(), want);
        // Enough rows for several threads.
        let all: Vec<i32> = (0..2000).flat_map(|r| [10 * r, 10 * r + 1]).collect();
        assert_eq!(t.array().to_vec::<i32>().unwrap(), all);
        let none = t.take(&Array::from_slice::<i32>(&[], [0]));
        assert_eq!(none.shape(), [0, 2]);
        none.eval().unwrap();
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn lazy_arrays_have_room() {
        let path = std::env::temp_dir().join(format!("nuvec-lazy-{}", std::process::id()));
        // Large enough for several threads, at an odd offset.
        let (h, n, d) = (3, 700, 1024);
        let values: Vec<f32> = (0..h * n * d).map(|v| v as f32).collect();
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(&path, [&[9u8][..], &bytes].concat()).unwrap();
        let file = LazyFile::open(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        let shape = [1, h, n, d];
        let whole = file.array(1, DType::F32, &shape).unwrap();
        assert_eq!(whole.to_vec::<f32>().unwrap(), values);
        let roomy = file
            .array_with_room(1, DType::F32, &shape, (2, 768))
            .unwrap();
        assert_eq!(roomy.shape(), [1, h as i32, 768, d as i32]);
        let kept = roomy.i((.., .., ..n as i32));
        assert_eq!(kept.to_vec::<f32>().unwrap(), values);
        let room = roomy.i((.., .., n as i32..)).abs().max(..);
        assert_eq!(room.item::<f32>().unwrap(), 0.0);
        for (at, shape) in [(1, &[0usize, 4][..]), (1, &[]), (5, &[2])] {
            let a = file.array(at, DType::F32, shape).unwrap();
            let first = (at as usize - 1) / 4;
            let want = &values[first..first + a.size()];
            assert_eq!(a.to_vec::<f32>().unwrap(), want);
        }
        assert!(file.array(2, DType::F32, &shape).is_err()); // past the end
        assert!(file.array(u64::MAX, DType::F32, &[1]).is_err());
        assert!(
            file.array_with_room(1, DType::F32, &shape, (2, 699))
                .is_err()
        );
        assert!(file.array_with_room(1, DType::F32, &shape, (4, 9)).is_err());
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn refuses_rows_outside_the_table() {
        let t = table("outside");
        for row in [-1, 2000] {
            let e = t.take(&array![0, row]).eval().unwrap_err().to_string();
            assert!(e.contains(&format!("row {row} of a table of 2000")), "{e}");
        }
        assert!(t.take(&array![1.0f32]).check().is_err());
        let path =
            std::env::temp_dir().join(format!("nuvec-file-rows-short-{}", std::process::id()));
        std::fs::write(&path, [0u8; 15]).unwrap();
        let e = FileRows::open(&[(&path, 0, 2)], &[2], DType::I32).unwrap_err();
        std::fs::remove_file(&path).unwrap();
        assert!(e.to_string().contains("exceed the file's 15 bytes"), "{e}");
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn batches_and_differentiates() {
        let t = table("vmap");
        let rows = array![[4, 5, 6], [8, 9, 0]];
        for axis in [0, 1] {
            let batched = vmap(|r: &Array| t.take(r))
                .in_axes(axis)
                .call(&rows)
                .unwrap();
            let want = t.take(&if axis == 0 {
                rows.clone()
            } else {
                rows.transpose(..)
            });
            assert_eq!(
                batched.to_vec::<i32>().unwrap(),
                want.to_vec::<i32>().unwrap()
            );
        }
        let f = |x: &Array| {
            let row = x.astype(DType::I32);
            t.take(&row).astype(DType::F32).multiply(x).sum(..)
        };
        assert_eq!(
            grad(f)(&array![3.0f32]).unwrap().item::<f32>().unwrap(),
            61.0
        );
    }
}
