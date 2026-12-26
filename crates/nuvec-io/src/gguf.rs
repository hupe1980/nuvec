//! GGUF, llama.cpp's model format: a header with typed metadata and tensor descriptions,
//! then the tensors' bytes, each at an aligned offset of the data section.
//!
//! Read as MLX reads it. `F32`, `F16`, `I8`, `I16`, `I32`, `I64` and `F64` tensors load
//! as arrays of that type, views of the mapped file when aligned. `Q4_0`, `Q4_1` and `Q8_0`
//! tensors load as MLX's affine-quantized triple with group size 32: `name` holds the
//! packed `uint32` weights (4 or 8 bits), and `prefix.scales` and `prefix.biases` the
//! `float16` scales and biases, where `prefix` is `name` without its `.weight` suffix.
//! `BF16`, `Q2_K`, `Q4_K` and `Q6_K` tensors are dequantized to `float16`. GGUF lists a
//! tensor's dimensions innermost first; shapes here are row-major, the reverse.
//!
//! Metadata scalars and numeric arrays become arrays (`float64` values as `float32`),
//! strings become strings and string arrays lists of strings.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use nuvec_core::{Array, DType, Element, Error, MappedFile, Result, bf16, f16};

fn invalid(msg: impl Into<String>) -> Error {
    Error::InvalidArgument(format!("gguf: {}", msg.into()))
}

/// A GGUF metadata value, as MLX represents it.
#[derive(Debug, Clone)]
pub enum GgufValue {
    /// A scalar or a one-dimensional numeric or boolean array.
    Array(Array),
    /// A string.
    String(String),
    /// An array of strings.
    Strings(Vec<String>),
}

impl From<Array> for GgufValue {
    fn from(a: Array) -> Self {
        Self::Array(a)
    }
}

impl From<&str> for GgufValue {
    fn from(s: &str) -> Self {
        Self::String(s.to_owned())
    }
}

impl From<String> for GgufValue {
    fn from(s: String) -> Self {
        Self::String(s)
    }
}

impl From<Vec<String>> for GgufValue {
    fn from(v: Vec<String>) -> Self {
        Self::Strings(v)
    }
}

/// The tensors and metadata of a GGUF file.
#[derive(Debug, Clone, Default)]
pub struct Gguf {
    /// The arrays by name (a quantized tensor contributes three).
    pub tensors: BTreeMap<String, Array>,
    /// The metadata by key.
    pub metadata: BTreeMap<String, GgufValue>,
}

const MAGIC: &[u8; 4] = b"GGUF";
const VERSION: u32 = 3;
const DEFAULT_ALIGNMENT: u64 = 32;
/// gguflib's limit on a tensor's dimensions.
const MAX_DIMS: usize = 8;

// Metadata value types.
const STRING: u32 = 8;
const ARRAY: u32 = 9;

/// The array type of a numeric or boolean metadata value type and its size in the file.
fn value_type(t: u32) -> Option<(DType, usize)> {
    Some(match t {
        0 => (DType::U8, 1),
        1 => (DType::I8, 1),
        2 => (DType::U16, 2),
        3 => (DType::I16, 2),
        4 => (DType::U32, 4),
        5 => (DType::I32, 4),
        6 => (DType::F32, 4),
        7 => (DType::Bool, 1),
        10 => (DType::U64, 8),
        11 => (DType::I64, 8),
        12 => (DType::F64, 8),
        _ => return None,
    })
}

fn value_type_of(dtype: DType) -> Option<u32> {
    Some(match dtype {
        DType::U8 => 0,
        DType::I8 => 1,
        DType::U16 => 2,
        DType::I16 => 3,
        DType::U32 => 4,
        DType::I32 => 5,
        DType::F32 => 6,
        DType::Bool => 7,
        DType::U64 => 10,
        DType::I64 => 11,
        _ => return None,
    })
}

/// How a ggml tensor type loads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Plain(DType),
    Bf16,
    Q40,
    Q41,
    Q80,
    Q2K,
    Q4K,
    Q6K,
}

/// A loadable ggml type: how it loads, the elements per block and the bytes per block.
fn tensor_type(t: u32) -> Option<(Kind, usize, usize)> {
    Some(match t {
        0 => (Kind::Plain(DType::F32), 1, 4),
        1 => (Kind::Plain(DType::F16), 1, 2),
        2 => (Kind::Q40, 32, 18),
        3 => (Kind::Q41, 32, 20),
        8 => (Kind::Q80, 32, 34),
        10 => (Kind::Q2K, 256, 84),
        12 => (Kind::Q4K, 256, 144),
        14 => (Kind::Q6K, 256, 210),
        24 => (Kind::Plain(DType::I8), 1, 1),
        25 => (Kind::Plain(DType::I16), 1, 2),
        26 => (Kind::Plain(DType::I32), 1, 4),
        27 => (Kind::Plain(DType::I64), 1, 8),
        28 => (Kind::Plain(DType::F64), 1, 8),
        30 => (Kind::Bf16, 1, 2),
        _ => return None,
    })
}

fn tensor_type_of(dtype: DType) -> Option<u32> {
    Some(match dtype {
        DType::F32 => 0,
        DType::F16 => 1,
        DType::I8 => 24,
        DType::I16 => 25,
        DType::I32 => 26,
        DType::I64 => 27,
        DType::F64 => 28,
        DType::BF16 => 30,
        _ => return None,
    })
}

/// ggml's name of a tensor type, for errors.
fn type_name(t: u32) -> String {
    const NAMES: [&str; 40] = [
        "F32",
        "F16",
        "Q4_0",
        "Q4_1",
        "Q4_2",
        "Q4_3",
        "Q5_0",
        "Q5_1",
        "Q8_0",
        "Q8_1",
        "Q2_K",
        "Q3_K",
        "Q4_K",
        "Q5_K",
        "Q6_K",
        "Q8_K",
        "IQ2_XXS",
        "IQ2_XS",
        "IQ3_XXS",
        "IQ1_S",
        "IQ4_NL",
        "IQ3_S",
        "IQ2_S",
        "IQ4_XS",
        "I8",
        "I16",
        "I32",
        "I64",
        "F64",
        "IQ1_M",
        "BF16",
        "Q4_0_4_4",
        "Q4_0_4_8",
        "Q4_0_8_8",
        "TQ1_0",
        "TQ2_0",
        "IQ4_NL_4_4",
        "IQ4_NL_4_8",
        "IQ4_NL_8_8",
        "MXFP4",
    ];
    match NAMES.get(t as usize) {
        Some(name) => format!("{name} ({t})"),
        None => t.to_string(),
    }
}

/// A bounds-checked reader over the header.
struct Reader<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: u64, what: &str) -> Result<&'a [u8]> {
        let end = usize::try_from(n)
            .ok()
            .and_then(|n| self.at.checked_add(n))
            .filter(|&end| end <= self.bytes.len())
            .ok_or_else(|| invalid(format!("{what} extends past the end of the file")))?;
        let out = &self.bytes[self.at..end];
        self.at = end;
        Ok(out)
    }

    fn u32(&mut self, what: &str) -> Result<u32> {
        let b = self.take(4, what)?;
        Ok(u32::from_le_bytes(b.try_into().expect("4 bytes")))
    }

    fn u64(&mut self, what: &str) -> Result<u64> {
        let b = self.take(8, what)?;
        Ok(u64::from_le_bytes(b.try_into().expect("8 bytes")))
    }

    fn string(&mut self, what: &str) -> Result<String> {
        let n = self.u64(what)?;
        Ok(String::from_utf8_lossy(self.take(n, what)?).into_owned())
    }

    /// The number of items of at least `min` bytes each that can still follow: the
    /// capacity to reserve for a count read from the file.
    fn room(&self, count: u64, min: usize) -> usize {
        let left = (self.bytes.len() - self.at) / min;
        usize::try_from(count).map_or(left, |n| n.min(left))
    }
}

/// `n` little-endian elements of `T` from `raw`.
fn le<T: Element, const N: usize>(raw: &[u8], f: impl Fn([u8; N]) -> T) -> Vec<T> {
    raw.chunks_exact(N)
        .map(|c| f(c.try_into().expect("N bytes")))
        .collect()
}

/// A metadata array of `dtype` and `shape` from its little-endian bytes.
fn value_array(raw: &[u8], dtype: DType, shape: &[i32]) -> Result<Array> {
    let a = match dtype {
        DType::U8 => Array::from_slice(raw, shape),
        DType::I8 => Array::from_slice(&le(raw, i8::from_le_bytes), shape),
        DType::Bool => Array::from_slice(&raw.iter().map(|&b| b != 0).collect::<Vec<_>>(), shape),
        DType::U16 => Array::from_slice(&le(raw, u16::from_le_bytes), shape),
        DType::I16 => Array::from_slice(&le(raw, i16::from_le_bytes), shape),
        DType::U32 => Array::from_slice(&le(raw, u32::from_le_bytes), shape),
        DType::I32 => Array::from_slice(&le(raw, i32::from_le_bytes), shape),
        DType::F32 => Array::from_slice(&le(raw, f32::from_le_bytes), shape),
        DType::U64 => Array::from_slice(&le(raw, u64::from_le_bytes), shape),
        DType::I64 => Array::from_slice(&le(raw, i64::from_le_bytes), shape),
        // MLX reads float64 metadata as float32.
        _ => Array::from_slice(&le(raw, |b| f64::from_le_bytes(b) as f32), shape),
    };
    a.check()
}

fn read_value(r: &mut Reader<'_>, t: u32, key: &str) -> Result<GgufValue> {
    let what = format!("metadata value `{key}`");
    if t == STRING {
        return Ok(GgufValue::String(r.string(&what)?));
    }
    if t == ARRAY {
        let elem = r.u32(&what)?;
        if elem == ARRAY {
            return Err(invalid(format!(
                "`{key}`: only one level of nested arrays is supported"
            )));
        }
        let n = r.u64(&what)?;
        if elem == STRING {
            let mut items = Vec::with_capacity(r.room(n, 8));
            for _ in 0..n {
                items.push(r.string(&what)?);
            }
            return Ok(GgufValue::Strings(items));
        }
        let (dtype, size) = value_type(elem)
            .ok_or_else(|| invalid(format!("`{key}`: unknown metadata value type {elem}")))?;
        let len = i32::try_from(n)
            .map_err(|_| invalid(format!("`{key}`: array of {n} elements is too long")))?;
        let raw = r.take(n.saturating_mul(size as u64), &what)?;
        return Ok(GgufValue::Array(value_array(raw, dtype, &[len])?));
    }
    let (dtype, size) = value_type(t)
        .ok_or_else(|| invalid(format!("`{key}`: unknown metadata value type {t}")))?;
    let raw = r.take(size as u64, &what)?;
    Ok(GgufValue::Array(value_array(raw, dtype, &[])?))
}

/// A tensor's description: its name, row-major shape, type and file range.
struct TensorInfo {
    name: String,
    shape: Vec<usize>,
    kind: Kind,
    begin: usize,
    end: usize,
}

/// A parsed and validated file: the metadata and the tensors' ranges in the file.
struct Header {
    metadata: BTreeMap<String, GgufValue>,
    tensors: Vec<TensorInfo>,
}

fn parse(bytes: &[u8]) -> Result<Header> {
    if bytes.get(..4) != Some(MAGIC.as_slice()) {
        return Err(invalid("not a GGUF file (bad magic number)"));
    }
    let mut r = Reader { bytes, at: 4 };
    let version = r.u32("the version")?;
    if !(2..=3).contains(&version) {
        return Err(invalid(format!("unsupported version {version}")));
    }
    let n_tensors = r.u64("the tensor count")?;
    let n_kv = r.u64("the metadata count")?;

    let mut metadata = BTreeMap::new();
    let mut alignment = DEFAULT_ALIGNMENT;
    for _ in 0..n_kv {
        let key = r.string("a metadata key")?;
        let t = r.u32("a metadata type")?;
        let value = read_value(&mut r, t, &key)?;
        if key == "general.alignment" && t == 4 {
            let GgufValue::Array(a) = &value else {
                unreachable!("a uint32 value")
            };
            alignment = u64::from(a.item::<u32>()?);
            if alignment == 0 {
                return Err(invalid("general.alignment must not be 0"));
            }
        }
        // As MLX, a repeated key keeps its last value.
        metadata.insert(key, value);
    }

    // Name, dimension count, type and offset: at least 24 bytes.
    let mut infos = Vec::with_capacity(r.room(n_tensors, 24));
    for _ in 0..n_tensors {
        let name = r.string("a tensor name")?;
        let what = format!("tensor `{name}`");
        let ndim = r.u32(&what)? as usize;
        if ndim > MAX_DIMS {
            return Err(invalid(format!(
                "{what} has {ndim} dimensions, more than {MAX_DIMS}"
            )));
        }
        let mut shape = Vec::with_capacity(ndim);
        for _ in 0..ndim {
            let d = r.u64(&what)?;
            shape.push(
                usize::try_from(d)
                    .ok()
                    .filter(|&d| i32::try_from(d).is_ok())
                    .ok_or_else(|| invalid(format!("{what}: dimension {d} is too large")))?,
            );
        }
        shape.reverse();
        let t = r.u32(&what)?;
        let offset = r.u64(&what)?;
        infos.push((name, shape, t, offset));
    }

    let data = u64::try_from(r.at)
        .ok()
        .and_then(|at| at.checked_next_multiple_of(alignment))
        .ok_or_else(|| invalid("data section offset overflows"))?;
    let mut tensors = Vec::with_capacity(infos.len());
    for (name, shape, t, offset) in infos {
        let (kind, block, block_bytes) = tensor_type(t).ok_or_else(|| {
            invalid(format!(
                "tensor `{name}` has unsupported type {}",
                type_name(t)
            ))
        })?;
        let n = shape
            .iter()
            .try_fold(1usize, |n, &d| n.checked_mul(d))
            .ok_or_else(|| invalid(format!("tensor `{name}`: size overflows")))?;
        if block > 1 && shape.last().is_none_or(|last| last % block != 0) {
            return Err(invalid(format!(
                "tensor `{name}` of type {} has incompatible last dimension {:?}",
                type_name(t),
                shape.last()
            )));
        }
        let size = (n / block)
            .checked_mul(block_bytes)
            .ok_or_else(|| invalid(format!("tensor `{name}`: size overflows")))?;
        let end = data
            .checked_add(offset)
            .and_then(|b| b.checked_add(size as u64))
            .and_then(|e| usize::try_from(e).ok())
            .filter(|&e| e <= bytes.len())
            .ok_or_else(|| {
                invalid(format!(
                    "tensor `{name}` extends past the end of the file; perhaps an incomplete \
                     download or a corrupt file"
                ))
            })?;
        tensors.push(TensorInfo {
            name,
            shape,
            kind,
            begin: end - size,
            end,
        });
    }
    Ok(Header { metadata, tensors })
}

impl TensorInfo {
    /// The bytes of the arrays this tensor becomes that are not views of the file.
    fn converted_bytes(&self) -> usize {
        let n: usize = self.shape.iter().product();
        match self.kind {
            Kind::Plain(_) => 0,
            Kind::Bf16 | Kind::Q2K | Kind::Q4K | Kind::Q6K => n * 2,
            // Packed weights plus a float16 scale and bias per 32 elements.
            Kind::Q40 | Kind::Q41 => n / 2 + n / 8,
            Kind::Q80 => n + n / 8,
        }
    }
}

fn shape_i32(shape: &[usize]) -> Vec<i32> {
    shape.iter().map(|&d| d as i32).collect()
}

fn half(b: &[u8]) -> f32 {
    f16::from_le_bytes([b[0], b[1]]).to_f32()
}

/// MLX's affine reading of a `Q4_0`, `Q4_1` or `Q8_0` tensor: the packed weights, scales
/// and biases (group size 32).
fn affine(kind: Kind, raw: &[u8]) -> (Vec<u32>, Vec<f16>, Vec<f16>) {
    let block = match kind {
        Kind::Q40 => 18,
        Kind::Q41 => 20,
        _ => 34,
    };
    let blocks = raw.len() / block;
    let words = if kind == Kind::Q80 { 8 } else { 4 };
    let mut w = Vec::with_capacity(blocks * words);
    let mut scales = Vec::with_capacity(blocks);
    let mut biases = Vec::with_capacity(blocks);
    for b in raw.chunks_exact(block) {
        let d = f16::from_le_bytes([b[0], b[1]]);
        scales.push(d);
        match kind {
            Kind::Q40 | Kind::Q41 => {
                let (bias, qs) = if kind == Kind::Q40 {
                    (f16::from_f32(-8.0 * d.to_f32()), &b[2..18])
                } else {
                    (f16::from_le_bytes([b[2], b[3]]), &b[4..20])
                };
                biases.push(bias);
                // Elements 0..16 are the low nibbles, 16..32 the high ones.
                let q = |k: usize| u32::from(if k < 16 { qs[k] & 15 } else { qs[k - 16] >> 4 });
                for word in 0..4 {
                    w.push((0..8).fold(0, |acc, j| acc | q(8 * word + j) << (4 * j)));
                }
            }
            _ => {
                biases.push(f16::from_f32(-128.0 * d.to_f32()));
                for c in b[2..34].chunks_exact(4) {
                    w.push(u32::from_le_bytes([
                        c[0] ^ 0x80,
                        c[1] ^ 0x80,
                        c[2] ^ 0x80,
                        c[3] ^ 0x80,
                    ]));
                }
            }
        }
    }
    (w, scales, biases)
}

/// ggml's dequantization of a `Q2_K`, `Q4_K` or `Q6_K` tensor (or a `BF16` one), to
/// `float16`.
fn dequantize(kind: Kind, raw: &[u8]) -> Vec<f16> {
    let mut y: Vec<f32> = Vec::with_capacity(raw.len() * 4);
    match kind {
        Kind::Bf16 => {
            return raw
                .chunks_exact(2)
                .map(|c| f16::from_f32(bf16::from_le_bytes([c[0], c[1]]).to_f32()))
                .collect();
        }
        Kind::Q2K => {
            for b in raw.chunks_exact(84) {
                let (scales, qs) = (&b[..16], &b[16..80]);
                let (d, min) = (half(&b[80..]), half(&b[82..]));
                let mut is = 0;
                for q in qs.chunks_exact(32) {
                    for shift in [0, 2, 4, 6] {
                        for part in [&q[..16], &q[16..]] {
                            let sc = scales[is];
                            is += 1;
                            let dl = d * f32::from(sc & 0xF);
                            let ml = min * f32::from(sc >> 4);
                            y.extend(part.iter().map(|&x| dl * f32::from((x >> shift) & 3) - ml));
                        }
                    }
                }
            }
        }
        Kind::Q4K => {
            for b in raw.chunks_exact(144) {
                let (d, min) = (half(&b[0..]), half(&b[2..]));
                let (scales, qs) = (&b[4..16], &b[16..144]);
                let scale_min = |j: usize| {
                    if j < 4 {
                        (scales[j] & 63, scales[j + 4] & 63)
                    } else {
                        (
                            (scales[j + 4] & 0xF) | ((scales[j - 4] >> 6) << 4),
                            (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4),
                        )
                    }
                };
                for (i, q) in qs.chunks_exact(32).enumerate() {
                    let (s1, m1) = scale_min(2 * i);
                    let (s2, m2) = scale_min(2 * i + 1);
                    let (d1, m1) = (d * f32::from(s1), min * f32::from(m1));
                    let (d2, m2) = (d * f32::from(s2), min * f32::from(m2));
                    y.extend(q.iter().map(|&x| d1 * f32::from(x & 0xF) - m1));
                    y.extend(q.iter().map(|&x| d2 * f32::from(x >> 4) - m2));
                }
            }
        }
        _ => {
            for b in raw.chunks_exact(210) {
                let d = half(&b[208..]);
                for n in [0, 128] {
                    let ql = &b[n / 2..n / 2 + 64];
                    let qh = &b[128 + n / 4..128 + n / 4 + 32];
                    let sc = |i: usize| f32::from(b[192 + n / 16 + i] as i8);
                    let mut out = [0f32; 128];
                    for l in 0..32 {
                        let is = l / 16;
                        let q1 = ((ql[l] & 0xF) | ((qh[l] & 3) << 4)) as i8 - 32;
                        let q2 = ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) as i8 - 32;
                        let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i8 - 32;
                        let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i8 - 32;
                        out[l] = d * sc(is) * f32::from(q1);
                        out[l + 32] = d * sc(is + 2) * f32::from(q2);
                        out[l + 64] = d * sc(is + 4) * f32::from(q3);
                        out[l + 96] = d * sc(is + 6) * f32::from(q4);
                    }
                    y.extend(out);
                }
            }
        }
    }
    y.into_iter().map(f16::from_f32).collect()
}

/// The arrays of the parsed file whose bytes are `file`.
fn restore(file: &MappedFile, header: Header) -> Result<Gguf> {
    let mut tensors = BTreeMap::new();
    let mut insert = |name: String, a: Array| -> Result<()> {
        if tensors.contains_key(&name) {
            return Err(invalid(format!(
                "duplicate tensor name `{name}` (quantized tensors add `.scales` and `.biases`)"
            )));
        }
        tensors.insert(name, a.check()?);
        Ok(())
    };
    let bytes = file.bytes();
    for t in header.tensors {
        let raw = &bytes[t.begin..t.end];
        match t.kind {
            Kind::Plain(dtype) => insert(t.name, file.array(t.begin, dtype, &t.shape)?)?,
            Kind::Q40 | Kind::Q41 | Kind::Q80 => {
                let (w, scales, biases) = affine(t.kind, raw);
                let mut shape = shape_i32(&t.shape);
                let last = shape.len() - 1;
                let groups = shape[last] / 32;
                shape[last] /= if t.kind == Kind::Q80 { 4 } else { 8 };
                let weights = Array::from_slice(&w, shape.as_slice());
                shape[last] = groups;
                let prefix = t.name.strip_suffix(".weight").unwrap_or(&t.name).to_owned();
                insert(
                    format!("{prefix}.scales"),
                    Array::from_slice(&scales, shape.as_slice()),
                )?;
                insert(
                    format!("{prefix}.biases"),
                    Array::from_slice(&biases, shape.as_slice()),
                )?;
                insert(t.name, weights)?;
            }
            kind => insert(
                t.name,
                Array::from_slice(&dequantize(kind, raw), shape_i32(&t.shape).as_slice()),
            )?,
        }
    }
    Ok(Gguf {
        tensors,
        metadata: header.metadata,
    })
}

/// Loads a GGUF file. The file is memory-mapped: tensors stored as `F32`, `F16`, `I8`,
/// `I16`, `I32`, `I64` or `F64` at offsets aligned to their element size are views of it;
/// the others are converted (see the module documentation). The header is checked before
/// any tensor is read; a malformed or truncated file is an error naming the file.
///
/// ```
/// # fn main() -> nuvec_core::Result<()> {
/// # if cfg!(miri) { return Ok(()); }
/// use nuvec_core::array;
/// use nuvec_io::GgufValue;
///
/// let path = std::env::temp_dir().join("nuvec-gguf-doc.gguf");
/// let name = GgufValue::from("tiny");
/// nuvec_io::save_gguf(&path, &[("w", &array![1.0, 2.0])], &[("general.name", &name)])?;
/// let file = nuvec_io::load_gguf(&path)?;
/// assert_eq!(file.tensors["w"].to_vec::<f32>()?, [1.0, 2.0]);
/// assert!(matches!(&file.metadata["general.name"], GgufValue::String(s) if s == "tiny"));
/// # Ok(())
/// # }
/// ```
pub fn load_gguf(path: impl AsRef<Path>) -> Result<Gguf> {
    let path = path.as_ref();
    let named = |e: Error| match e {
        Error::InvalidArgument(m) => Error::InvalidArgument(format!("{}: {m}", path.display())),
        Error::Io(m) => Error::Io(format!("{}: {m}", path.display())),
        e => e,
    };
    let len = std::fs::metadata(path)
        .map_err(|e| Error::Io(format!("{}: {e}", path.display())))?
        .len();
    let room = MappedFile::headroom();
    let mapping = MappedFile::mapping_size(len);
    if let Some(room) = room
        && mapping > room
    {
        return Err(named(Error::Io(format!(
            "out of memory: mapping needs {mapping} bytes, {room} are left under the memory \
             limit"
        ))));
    }
    let file = MappedFile::open(path).map_err(named)?;
    let header = parse(file.bytes()).map_err(named)?;
    let converted: u64 = header
        .tensors
        .iter()
        .map(|t| MappedFile::copy_size(t.converted_bytes() as u64))
        .fold(0, u64::saturating_add);
    if let Some(room) = room
        && mapping.saturating_add(converted) > room
    {
        return Err(named(Error::Io(format!(
            "out of memory: loading needs {} bytes (mapped and converted), {room} are left \
             under the memory limit",
            mapping.saturating_add(converted)
        ))));
    }
    restore(&file, header).map_err(named)
}

/// Decodes GGUF bytes. The returned arrays own their storage independently of the input;
/// the header is checked before anything is copied.
pub fn decode_gguf(bytes: &[u8]) -> Result<Gguf> {
    let header = parse(bytes)?;
    restore(&MappedFile::from_bytes(bytes)?, header)
}

fn put_string(out: &mut Vec<u8>, s: &str) {
    out.extend((s.len() as u64).to_le_bytes());
    out.extend(s.as_bytes());
}

/// The file's bytes for `tensors` (evaluating them) and `metadata`, as MLX's `save_gguf`
/// writes them: GGUF version 3, the metadata and tensors in the given order, the data
/// section and every tensor aligned to 32 bytes (or to `general.alignment` when it is a
/// `uint32` scalar), no padding after the last tensor.
///
/// Tensors may be `float32`, `float16`, `int8`, `int16` or `int32` (as MLX's), or
/// `bfloat16`, `float64` or `int64`, with at most 8 dimensions. Metadata arrays are scalars or one-dimensional and nonempty, of
/// `bool`, `uint8` to `uint64`, `int8` to `int64` or `float32`.
pub fn encode_gguf(tensors: &[(&str, &Array)], metadata: &[(&str, &GgufValue)]) -> Result<Vec<u8>> {
    let mut out = MAGIC.to_vec();
    out.extend(VERSION.to_le_bytes());
    out.extend((tensors.len() as u64).to_le_bytes());
    out.extend((metadata.len() as u64).to_le_bytes());

    let mut alignment = DEFAULT_ALIGNMENT;
    let mut keys = BTreeSet::new();
    for &(key, value) in metadata {
        if !keys.insert(key) {
            return Err(invalid(format!("duplicate metadata key `{key}`")));
        }
        put_string(&mut out, key);
        match value {
            GgufValue::String(s) => {
                out.extend(STRING.to_le_bytes());
                put_string(&mut out, s);
            }
            GgufValue::Strings(items) => {
                out.extend(ARRAY.to_le_bytes());
                out.extend(STRING.to_le_bytes());
                out.extend((items.len() as u64).to_le_bytes());
                for s in items {
                    put_string(&mut out, s);
                }
            }
            GgufValue::Array(a) => {
                let t = value_type_of(a.dtype()).ok_or_else(|| {
                    invalid(format!(
                        "`{key}`: metadata arrays of {} are not supported",
                        a.dtype()
                    ))
                })?;
                if a.ndim() > 1 {
                    return Err(invalid(format!(
                        "`{key}`: metadata arrays must have at most one dimension"
                    )));
                }
                if a.size() == 0 {
                    return Err(invalid(format!(
                        "`{key}`: metadata arrays must not be empty"
                    )));
                }
                let raw = crate::safetensors::array_bytes(a)?;
                if a.ndim() == 0 {
                    out.extend(t.to_le_bytes());
                    if key == "general.alignment" && a.dtype() == DType::U32 {
                        alignment = u64::from(a.item::<u32>()?);
                        if alignment == 0 {
                            return Err(invalid("general.alignment must not be 0"));
                        }
                    }
                } else {
                    out.extend(ARRAY.to_le_bytes());
                    out.extend(t.to_le_bytes());
                    out.extend((a.size() as u64).to_le_bytes());
                }
                out.extend(raw);
            }
        }
    }

    let mut names = BTreeSet::new();
    let mut offset = 0u64;
    let mut data = Vec::with_capacity(tensors.len());
    for &(name, a) in tensors {
        if !names.insert(name) {
            return Err(invalid(format!("duplicate tensor name `{name}`")));
        }
        let t = tensor_type_of(a.dtype())
            .ok_or_else(|| invalid(format!("`{name}`: dtype {} is not supported", a.dtype())))?;
        if a.ndim() > MAX_DIMS {
            return Err(invalid(format!(
                "`{name}` has {} dimensions, more than {MAX_DIMS}",
                a.ndim()
            )));
        }
        put_string(&mut out, name);
        out.extend((a.ndim() as u32).to_le_bytes());
        for &d in a.shape().iter().rev() {
            out.extend((d as u64).to_le_bytes());
        }
        out.extend(t.to_le_bytes());
        out.extend(offset.to_le_bytes());
        let raw = crate::safetensors::array_bytes(a)?;
        offset = (offset + raw.len() as u64).next_multiple_of(alignment);
        data.push(raw);
    }
    for raw in data {
        out.resize((out.len() as u64).next_multiple_of(alignment) as usize, 0);
        out.extend(raw);
    }
    Ok(out)
}

/// Saves `tensors` (evaluating them) and `metadata` as a GGUF file ([`encode_gguf`]),
/// written to `path.tmp` and renamed into place.
pub fn save_gguf(
    path: impl AsRef<Path>,
    tensors: &[(&str, &Array)],
    metadata: &[(&str, &GgufValue)],
) -> Result<()> {
    let bytes = encode_gguf(tensors, metadata)?;
    crate::safetensors::write_atomically(path.as_ref(), |out| {
        std::io::Write::write_all(out, &bytes).map_err(|e| Error::Io(e.to_string()))
    })
}
