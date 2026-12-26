//! NumPy's `.npy` format: a magic string, a version, a Python-literal header (`descr`,
//! `fortran_order`, `shape`), then the elements.
//!
//! Loading maps the file without a copy (see [`MappedFile`]); Fortran-order files load as
//! transposed views.

use std::{fs::File, io::Read, path::Path};

use nuvec_core::{Array, DType, Error, MappedFile, Result};

use crate::safetensors::{array_bytes, write_atomically};

fn invalid(msg: impl Into<String>) -> Error {
    Error::InvalidArgument(format!("npy: {}", msg.into()))
}

/// NumPy's type string (little-endian) for a dtype; bfloat16 has none.
fn descr_of(dtype: DType) -> Option<&'static str> {
    Some(match dtype {
        DType::Bool => "|b1",
        DType::U8 => "|u1",
        DType::U16 => "<u2",
        DType::U32 => "<u4",
        DType::U64 => "<u8",
        DType::I8 => "|i1",
        DType::I16 => "<i2",
        DType::I32 => "<i4",
        DType::I64 => "<i8",
        DType::F16 => "<f2",
        DType::F32 => "<f4",
        DType::F64 => "<f8",
        DType::Complex64 => "<c8",
        _ => return None,
    })
}

fn dtype_of(descr: &str) -> Option<DType> {
    // Single-byte types carry no byte order; `=` is native (little-endian on Apple Silicon).
    let canonical = match descr.as_bytes() {
        [b'=' | b'<' | b'|', rest @ ..] => format!("<{}", std::str::from_utf8(rest).ok()?),
        _ => return None,
    };
    [
        DType::Bool,
        DType::U8,
        DType::U16,
        DType::U32,
        DType::U64,
        DType::I8,
        DType::I16,
        DType::I32,
        DType::I64,
        DType::F16,
        DType::F32,
        DType::F64,
        DType::Complex64,
    ]
    .into_iter()
    .find(|&d| descr_of(d).is_some_and(|s| s[1..] == canonical[1..]))
}

struct Header {
    dtype: DType,
    shape: Vec<usize>,
    fortran: bool,
    offset: usize,
}

fn io(error: std::io::Error) -> Error {
    Error::Io(format!("npy: {error}"))
}

fn quoted(input: &str) -> Result<(&str, &str)> {
    let quote = match input.as_bytes().first() {
        Some(b'\'') => '\'',
        Some(b'"') => '"',
        _ => return Err(invalid("expected a quoted string")),
    };
    input[1..]
        .split_once(quote)
        .ok_or_else(|| invalid("unterminated string"))
}

// The supported header is a flat dictionary, never executable Python.
fn header(mut reader: impl Read, file_size: u64) -> Result<Header> {
    let mut prefix = [0; 10];
    reader.read_exact(&mut prefix).map_err(io)?;
    if &prefix[..6] != b"\x93NUMPY" || prefix[7] != 0 {
        return Err(invalid("expected a NumPy v1.0, v2.0 or v3.0 file"));
    }
    let (len, start) = match prefix[6] {
        1 => (usize::from(u16::from_le_bytes([prefix[8], prefix[9]])), 10),
        2 | 3 => {
            let mut size = [prefix[8], prefix[9], 0, 0];
            reader.read_exact(&mut size[2..]).map_err(io)?;
            (u32::from_le_bytes(size) as usize, 12)
        }
        v => return Err(invalid(format!("unsupported version {v}"))),
    };
    if len > 10_000 {
        return Err(invalid("header exceeds 10000 bytes"));
    }
    let mut bytes = vec![0; len];
    reader.read_exact(&mut bytes).map_err(io)?;
    let mut rest = std::str::from_utf8(&bytes)
        .ok()
        .and_then(|s| s.trim().strip_prefix('{'))
        .and_then(|s| s.strip_suffix('}'))
        .ok_or_else(|| invalid("bad header dictionary"))?
        .trim();
    let (mut dtype, mut shape, mut fortran) = (None, None, None);
    while !rest.is_empty() {
        let (key, tail) = quoted(rest)?;
        let value = tail
            .trim_start()
            .strip_prefix(':')
            .ok_or_else(|| invalid("expected colon"))?
            .trim_start();
        rest = match key {
            "descr" if dtype.is_none() => {
                let (descr, next) = quoted(value)?;
                dtype = Some(dtype_of(descr).ok_or_else(|| invalid("unsupported dtype"))?);
                next
            }
            "fortran_order" if fortran.is_none() => {
                let (flag, next) = value.split_at(value.find(',').unwrap_or(value.len()));
                fortran = Some(match flag.trim() {
                    "True" => true,
                    "False" => false,
                    _ => return Err(invalid("expected True or False for fortran_order")),
                });
                next
            }
            "shape" if shape.is_none() => {
                let (dims, next) = value
                    .strip_prefix('(')
                    .and_then(|s| s.split_once(')'))
                    .ok_or_else(|| invalid("bad shape"))?;
                let mut sizes = Vec::new();
                for part in dims.trim().split_terminator(',') {
                    let dim = part
                        .trim()
                        .parse::<usize>()
                        .map_err(|_| invalid("bad dimension"))?;
                    if dim > i32::MAX as usize || sizes.len() >= 64 {
                        return Err(invalid("unsupported dimension or rank"));
                    }
                    sizes.push(dim);
                }
                if sizes.len() == 1 && !dims.trim_end().ends_with(',') {
                    return Err(invalid("one-dimensional shape needs a trailing comma"));
                }
                shape = Some(sizes);
                next
            }
            _ => return Err(invalid("unknown or duplicate field")),
        }
        .trim_start();
        if !rest.is_empty() {
            rest = rest
                .strip_prefix(',')
                .ok_or_else(|| invalid("expected comma"))?
                .trim_start();
        }
    }
    let dtype = dtype.ok_or_else(|| invalid("missing descr"))?;
    let shape = shape.ok_or_else(|| invalid("missing shape"))?;
    let fortran = fortran.ok_or_else(|| invalid("missing fortran_order"))?;
    let offset = start + len;
    let payload = shape
        .iter()
        .rev()
        .try_fold(dtype.size(), |n, &d| n.checked_mul(d))
        .filter(|&n| n <= isize::MAX as usize)
        .ok_or_else(|| invalid("shape exceeds addressable storage"))?;
    if (offset + payload) as u64 != file_size {
        return Err(invalid("file length differs from declared shape"));
    }
    Ok(Header {
        dtype,
        shape,
        fortran,
        offset,
    })
}

/// Loads one NumPy array. On Metal, aligned data shares the immutable file mapping.
/// For sequential access with bounded storage, use [`NpyRows`].
pub fn load_npy(path: impl AsRef<Path>) -> Result<Array> {
    let file = MappedFile::open(path)?;
    let Header {
        dtype,
        mut shape,
        fortran,
        offset,
    } = header(file.bytes(), file.len() as u64)?;
    if fortran && shape.len() > 1 {
        shape.reverse();
        Ok(file.array(offset, dtype, &shape)?.t())
    } else {
        file.array(offset, dtype, &shape)
    }
}

/// A C-order NumPy file opened for independent, positional row reads.
/// Keep the contents unchanged during an epoch. Returned arrays own their bytes.
pub struct NpyRows {
    file: File,
    header: Header,
    row_bytes: usize,
}

impl NpyRows {
    /// Read and validate just the header and file size. Use [`load_npy`] for
    /// scalars and Fortran-order inputs.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let mut file = File::open(path.as_ref())
            .map_err(|e| Error::Io(format!("{}: {e}", path.as_ref().display())))?;
        let size = file.metadata().map_err(io)?.len();
        let header = header(&mut file, size)?;
        if header.fortran || header.shape.is_empty() {
            return Err(invalid("row reads need a C-order array with a row axis"));
        }
        let row_bytes = header.shape[1..]
            .iter()
            .try_fold(header.dtype.size(), |n, &d| n.checked_mul(d))
            .ok_or_else(|| invalid("row size overflow"))?;
        Ok(Self {
            file,
            header,
            row_bytes,
        })
    }

    /// Dimensions including the row axis.
    pub fn shape(&self) -> &[usize] {
        &self.header.shape
    }
    /// Element type stored on disk.
    pub fn dtype(&self) -> DType {
        self.header.dtype
    }
    /// Number of rows.
    pub fn len(&self) -> usize {
        self.shape()[0]
    }
    /// Whether there are no rows.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// Payload bytes per row.
    pub fn row_bytes(&self) -> usize {
        self.row_bytes
    }

    /// Read a contiguous row range on the current stream without loading preceding rows.
    pub fn read(&self, rows: std::ops::Range<usize>) -> Result<Array> {
        if rows.start > rows.end || rows.end > self.len() {
            return Err(invalid(format!(
                "row range {rows:?} outside 0..{}",
                self.len()
            )));
        }
        // Opening checked the entire payload before these bounds were accepted.
        let offset = self.header.offset + rows.start * self.row_bytes;
        let mut shape = self.header.shape.clone();
        shape[0] = rows.len();
        MappedFile::read_array_at(&self.file, offset as u64, self.dtype(), &shape)
    }
}

/// Saves `a` (evaluating it) as a C-order `.npy` file (version 1), written to `path.tmp` and
/// renamed into place.
/// Plain NPY descriptors cannot identify bfloat16, so it is rejected.
pub fn save_npy(path: impl AsRef<Path>, a: &Array) -> Result<()> {
    if a.shape().len() > 64 {
        return Err(invalid("unsupported rank"));
    }
    let descr = descr_of(a.dtype())
        .ok_or_else(|| invalid(format!("{} has no standard NPY descriptor", a.dtype())))?;
    let shape = match a.shape() {
        [n] => format!("({n},)"),
        s => format!(
            "({})",
            s.iter().map(i32::to_string).collect::<Vec<_>>().join(", ")
        ),
    };
    let mut header = format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': {shape}, }}");
    // Pad so the data starts 64-byte aligned; the header ends with a newline.
    while (10 + header.len() + 1) % 64 != 0 {
        header.push(' ');
    }
    header.push('\n');
    let mut out = b"\x93NUMPY\x01\x00".to_vec();
    out.extend((header.len() as u16).to_le_bytes());
    out.extend(header.into_bytes());
    out.extend(array_bytes(a)?);
    write_atomically(path.as_ref(), |file| {
        std::io::Write::write_all(file, &out).map_err(|e| Error::Io(e.to_string()))
    })
}
