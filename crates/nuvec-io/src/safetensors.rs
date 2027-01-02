//! The safetensors format: an 8-byte little-endian header size, a JSON header mapping
//! tensor names to their dtype, shape and byte range, then the tensors' bytes.
//!
//! The default loader maps the file without a copy (see [`MappedFile`]): every tensor is a view of the
//! mapped bytes, read from disk (or the page cache) when first used. Files whose tensors are
//! not aligned to their element sizes (MLX before 0.33 wrote headers without padding) are not mapped:
//! their tensors are read once, with parallel positioned reads, into one buffer per file
//! where each starts at a multiple of 256 bytes ([`MappedFile::read_ranges`]).

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use nuvec_core::{Array, DType, Error, MappedFile, Result};

use crate::json::{self, Json};

fn invalid(msg: impl Into<String>) -> Error {
    Error::InvalidArgument(format!("safetensors: {}", msg.into()))
}

/// The tensors and metadata of a safetensors file.
#[derive(Debug, Clone, Default)]
pub struct SafeTensors {
    /// The tensors by name.
    pub tensors: BTreeMap<String, Array>,
    /// The `__metadata__` strings.
    pub metadata: BTreeMap<String, String>,
}

/// safetensors' dtype names, with MLX's `C64` for complex64 and fp8 tensors read as bytes.
fn dtype_of(name: &str) -> Option<DType> {
    Some(match name {
        "BOOL" => DType::Bool,
        "U8" => DType::U8,
        "U16" => DType::U16,
        "U32" => DType::U32,
        "U64" => DType::U64,
        "I8" => DType::I8,
        "I16" => DType::I16,
        "I32" => DType::I32,
        "I64" => DType::I64,
        "F16" => DType::F16,
        "BF16" => DType::BF16,
        "F32" => DType::F32,
        "F64" => DType::F64,
        "C64" => DType::Complex64,
        // MLX's reading of fp8 tensors: bytes (`to_fp8`/`from_fp8`, quantization scales);
        // `F8_E5M2` has no reading (MLX rejects it too).
        "F8_E4M3" | "F8_E8M0" => DType::U8,
        _ => return None,
    })
}

fn name_of(dtype: DType) -> &'static str {
    match dtype {
        DType::Bool => "BOOL",
        DType::U8 => "U8",
        DType::U16 => "U16",
        DType::U32 => "U32",
        DType::U64 => "U64",
        DType::I8 => "I8",
        DType::I16 => "I16",
        DType::I32 => "I32",
        DType::I64 => "I64",
        DType::F16 => "F16",
        DType::BF16 => "BF16",
        DType::F32 => "F32",
        DType::F64 => "F64",
        _ => "C64",
    }
}

fn usize_of(v: &Json, what: &str) -> Result<usize> {
    match v {
        Json::Int(n) => usize::try_from(*n).map_err(|_| invalid(format!("{what} is out of range"))),
        _ => Err(invalid(format!("{what} must be a non-negative integer"))),
    }
}

/// The reference implementation's limit on the header size.
const MAX_HEADER: usize = 100_000_000;

/// Where tensors read from a misaligned file start in their buffer: multiples of 256 bytes
/// (decode at 0.99 → 1.00× mlx-lm on Gemma 4 E4B; 1 KiB and 16 KiB pages measured the same).
const TENSOR_ALIGN: usize = 256;

/// A parsed and validated header: the metadata and the tensors' byte ranges (sorted, tiling
/// the data section from `start` to the end of the file).
struct Header {
    metadata: BTreeMap<String, String>,
    /// `(begin, end, name, dtype, shape)`, relative to the data section.
    ranges: Vec<(usize, usize, String, DType, Vec<usize>)>,
    /// Where the data section starts (8 + the header's length).
    start: usize,
}

impl Header {
    /// Whether every tensor is aligned to its element size in the file (else the loader
    /// reads the tensors instead of mapping the file).
    fn aligned(&self) -> bool {
        self.ranges
            .iter()
            .all(|(begin, _, _, dtype, _)| (self.start + begin).is_multiple_of(dtype.size()))
    }

    /// Where the tensors `keep` accepts go in one buffer read from the file: in file order,
    /// each continuing the previous kept tensor's file range if it follows it in the file
    /// and lands at a multiple of [`TENSOR_ALIGN`], else starting a new range at the next
    /// one. (MLX's tensors are separate allocations; at the file's own offsets, a
    /// quantized product ran up to 4% slower, depending on where its weights fell relative
    /// to its scales.)
    fn plan(&self, keep: &dyn Fn(&str) -> bool) -> Result<ReadPlan> {
        let overflow = || invalid("aligned tensor storage overflows");
        let mut plan = ReadPlan::default();
        // The file end of the current range, if any.
        let mut file_end = None;
        for (index, (begin, end, name, _, _)) in self.ranges.iter().enumerate() {
            if !keep(name) {
                continue;
            }
            let at = (self.start + begin) as u64;
            let n = end - begin;
            let offset = if file_end == Some(at) && plan.len.is_multiple_of(TENSOR_ALIGN) {
                let last = plan.ranges.last_mut().expect("an open range");
                last.2 += n;
                plan.len
            } else {
                let offset = plan
                    .len
                    .checked_next_multiple_of(TENSOR_ALIGN)
                    .ok_or_else(overflow)?;
                plan.ranges.push((at, offset, n));
                offset
            };
            plan.tensors.push((index, offset));
            plan.len = offset.checked_add(n).ok_or_else(overflow)?;
            file_end = Some(at + n as u64);
        }
        Ok(plan)
    }
}

impl Header {
    /// The byte ranges of the file a filtered load of an aligned file maps: each kept
    /// tensor's range rounded out to whole pages of `page` bytes, merged where they touch,
    /// as `(offset, length)` in file order. Keeping every tensor maps the whole file
    /// (header included) as one range. Empty tensors take no range.
    fn runs(&self, file_len: usize, page: u64, keep: &dyn Fn(&str) -> bool) -> Vec<(u64, u64)> {
        let up = |x: u64| x.div_ceil(page) * page;
        if self.ranges.iter().all(|(_, _, name, _, _)| keep(name)) {
            return vec![(0, up(file_len as u64))];
        }
        let mut runs: Vec<(u64, u64)> = Vec::new();
        for (begin, end, name, _, _) in &self.ranges {
            if begin == end || !keep(name) {
                continue;
            }
            let lo = (self.start + begin) as u64 / page * page;
            let hi = up((self.start + end) as u64);
            match runs.last_mut() {
                Some((at, len)) if lo <= *at + *len => *len = hi.max(*at + *len) - *at,
                _ => runs.push((lo, hi - lo)),
            }
        }
        runs
    }
}

/// The reads loading a misaligned file makes ([`Header::plan`]).
#[derive(Default)]
struct ReadPlan {
    /// `(file offset, buffer offset, length)`, increasing and disjoint in the buffer.
    ranges: Vec<(u64, usize, usize)>,
    /// `(index into Header::ranges, buffer offset)` of each kept tensor.
    tensors: Vec<(usize, usize)>,
    /// The buffer's length.
    len: usize,
}

/// The data section's start from the 8-byte header size, for a file of `file_len` bytes.
fn header_end(size: [u8; 8], file_len: usize) -> Result<usize> {
    usize::try_from(u64::from_le_bytes(size))
        .ok()
        .filter(|&n| n <= MAX_HEADER)
        .and_then(|n| n.checked_add(8))
        .filter(|&end| end <= file_len)
        .ok_or_else(|| invalid("header larger than the file or 100 MB"))
}

/// Parses and validates the JSON header (`json`, the bytes after the size) of a file of
/// `file_len` bytes whose data starts at `start`.
fn parse_header(json_bytes: &[u8], start: usize, file_len: usize) -> Result<Header> {
    let (header, declared) = parse_layout(json_bytes, start)?;
    if declared != file_len {
        return Err(invalid(
            "the tensors do not cover the data to the end of the file",
        ));
    }
    Ok(header)
}

fn parse_layout(json_bytes: &[u8], start: usize) -> Result<(Header, usize)> {
    let Json::Object(entries) = json::parse(json_bytes)? else {
        return Err(invalid("the header must be a JSON object"));
    };
    let mut metadata = BTreeMap::new();
    let mut ranges = Vec::new();
    let mut names = BTreeSet::new();
    for (name, entry) in entries {
        if !names.insert(name.clone()) {
            return Err(invalid(format!("duplicate tensor `{name}`")));
        }
        if name == "__metadata__" {
            match entry {
                Json::Null => {}
                Json::Object(fields) => {
                    for (k, v) in fields {
                        let Json::Str(s) = v else {
                            return Err(invalid("metadata values must be strings"));
                        };
                        if metadata.insert(k, s).is_some() {
                            return Err(invalid("duplicate metadata key"));
                        }
                    }
                }
                _ => return Err(invalid("`__metadata__` must be an object")),
            }
            continue;
        }
        let Json::Object(mut fields) = entry else {
            return Err(invalid(format!("entry `{name}` must be an object")));
        };
        // Usually three fields. Check uniqueness without allocating per tensor.
        fields.sort_unstable_by(|a, b| a.0.cmp(&b.0));
        if fields.windows(2).any(|p| p[0].0 == p[1].0) {
            return Err(invalid(format!("duplicate field in {name}")));
        }
        let field = |key: &str| fields.iter().find(|(k, _)| k == key).map(|(_, v)| v);
        let dtype = match field("dtype") {
            Some(Json::Str(d)) => {
                dtype_of(d).ok_or_else(|| invalid(format!("`{name}`: unsupported dtype {d}")))?
            }
            _ => return Err(invalid(format!("`{name}`: missing dtype"))),
        };
        let shape = match field("shape") {
            Some(Json::Array(dims)) => dims
                .iter()
                .map(|d| usize_of(d, "a dimension"))
                .collect::<Result<Vec<_>>>()?,
            _ => return Err(invalid(format!("`{name}`: missing shape"))),
        };
        // Arrays count an axis in 31 bits.
        if let Some(d) = shape.iter().find(|&&d| i32::try_from(d).is_err()) {
            return Err(invalid(format!("`{name}`: an axis of {d} is too long")));
        }
        let (begin, end) = match field("data_offsets") {
            Some(Json::Array(o)) if o.len() == 2 => {
                (usize_of(&o[0], "an offset")?, usize_of(&o[1], "an offset")?)
            }
            _ => return Err(invalid(format!("`{name}`: missing data_offsets"))),
        };
        let expected = shape
            .iter()
            .try_fold(dtype.size(), |n, &d| n.checked_mul(d))
            .ok_or_else(|| invalid(format!("`{name}`: size overflows")))?;
        if end.checked_sub(begin) != Some(expected) {
            return Err(invalid(format!(
                "`{name}`: data_offsets [{begin}, {end}] do not hold {expected} bytes"
            )));
        }
        ranges.push((begin, end, name, dtype, shape));
    }
    // The ranges must tile the data exactly.
    ranges.sort_by_key(|r| (r.0, r.1));
    let mut at = 0;
    for (begin, end, name, ..) in &ranges {
        if *begin != at {
            return Err(invalid(format!(
                "`{name}`: data_offsets overlap or leave a gap"
            )));
        }
        at = *end;
    }
    let declared = start
        .checked_add(at)
        .ok_or_else(|| invalid("file length overflow"))?;
    Ok((
        Header {
            metadata,
            ranges,
            start,
        },
        declared,
    ))
}

/// Reads and validates a file's header with ordinary reads (nothing is mapped), returning
/// it and the file's length.
fn read_header(path: &Path) -> Result<(Header, usize)> {
    open_header(path).map(|(_, header, len)| (header, len))
}

fn open_header(path: &Path) -> Result<(std::fs::File, Header, usize)> {
    let io = |e: std::io::Error| Error::Io(format!("{}: {e}", path.display()));
    let mut file = std::fs::File::open(path).map_err(io)?;
    let file_len = usize::try_from(file.metadata().map_err(io)?.len())
        .map_err(|_| Error::Io(format!("{}: too large", path.display())))?;
    let (header, len) = header_from(&mut file, path, file_len)?;
    Ok((file, header, len))
}

fn header_from(
    file: &mut impl std::io::Read,
    path: &Path,
    file_len: usize,
) -> Result<(Header, usize)> {
    let io = |e: std::io::Error| Error::Io(format!("{}: {e}", path.display()));
    let mut size = [0u8; 8];
    file.read_exact(&mut size).map_err(|_| {
        invalid(format!(
            "{}: file shorter than its header size",
            path.display()
        ))
    })?;
    let start = header_end(size, file_len).map_err(|e| named(path, e))?;
    let mut json_bytes = vec![0u8; start - 8];
    file.read_exact(&mut json_bytes).map_err(io)?;
    let header = parse_header(&json_bytes, start, file_len).map_err(|e| named(path, e))?;
    Ok((header, file_len))
}

/// `e` with the file's name in front of its message.
fn named(path: &Path, e: Error) -> Error {
    match e {
        Error::InvalidArgument(m) => Error::InvalidArgument(format!("{}: {m}", path.display())),
        Error::Io(m) => Error::Io(format!("{}: {m}", path.display())),
        e => e,
    }
}

/// What loading safetensors checkpoints holds in the GPU allocator, in bytes (see
/// [`safetensors_footprint`]). Compare with
/// `nuvec_gpu::MemoryStats`'s `mapped`, `active` and `peak_with_mapped`.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Footprint {
    /// Kept mapped: of aligned files, the page-rounded ranges of the kept tensors (the whole
    /// file, header included, when every tensor is kept).
    pub mapped: u64,
    /// Read into allocator memory: the size-class-rounded tensors of files whose tensors are
    /// not aligned (as MLX before 0.33 wrote them; mlx-community checkpoints). Such files are not
    /// mapped.
    pub copied: u64,
    /// The peak of `mapped + copied` while loading: `mapped + copied` (no file is mapped
    /// and copied at once).
    pub transient: u64,
}

impl Footprint {
    /// The footprint of one file of `file_len` bytes with this header, loading the tensors
    /// `keep` accepts.
    fn of(header: &Header, file_len: usize, keep: &dyn Fn(&str) -> bool) -> Result<Self> {
        Ok(if header.aligned() {
            let page = nuvec_core::MappedRanges::page_size() as u64;
            let mapping = header.runs(file_len, page, keep).iter().map(|r| r.1).sum();
            Footprint {
                mapped: mapping,
                copied: 0,
                transient: mapping,
            }
        } else {
            let copied = nuvec_core::MappedFile::copy_size(header.plan(keep)?.len as u64);
            Footprint {
                mapped: 0,
                copied,
                transient: copied,
            }
        })
    }
}

/// What loading a safetensors file, or every `*.safetensors` file of a directory, will
/// hold, from their headers only (ordinary reads; nothing is mapped, copied or wired):
/// the bytes kept mapped, the bytes copied, and the transient peak of the load.
///
/// After [`load_safetensors`] (file by file for a directory) the GPU allocator's `mapped`
/// grows by `mapped`, its `active` by `copied`, and `peak_with_mapped` rises by at most
/// `transient`, which is `mapped + copied`: misaligned files are read, not mapped.
/// [`load_safetensors_filtered`] copies at most `copied`.
///
/// ```
/// # fn main() -> nuvec_core::Result<()> {
/// # if cfg!(miri) { return Ok(()); }
/// use nuvec_core::array;
///
/// let path = std::env::temp_dir().join("nuvec-footprint-doc.safetensors");
/// nuvec_io::save_safetensors(&path, &[("w", &array![1.0, 2.0])], &[])?;
/// let fp = nuvec_io::safetensors_footprint(&path)?;
/// assert_eq!(fp.copied, 0); // nuvec writes aligned files: mapped, not copied
/// assert!(fp.mapped >= std::fs::metadata(&path).unwrap().len());
/// # Ok(())
/// # }
/// ```
pub fn safetensors_footprint(path: impl AsRef<Path>) -> Result<Footprint> {
    safetensors_footprint_filtered(path, |_| true)
}

/// What [`load_safetensors_filtered`] with `keep` will hold, as [`safetensors_footprint`]
/// (a file, or every `*.safetensors` file of a directory): `copied` counts only the kept
/// tensors of misaligned files, and only the kept tensors' pages of aligned files.
///
/// ```
/// # fn main() -> nuvec_core::Result<()> {
/// # if cfg!(miri) { return Ok(()); }
/// use nuvec_core::array;
///
/// let path = std::env::temp_dir().join("nuvec-footprint-filtered-doc.safetensors");
/// nuvec_io::save_safetensors(&path, &[("a", &array![1.0]), ("b", &array![2.0])], &[])?;
/// let all = nuvec_io::safetensors_footprint(&path)?;
/// let some = nuvec_io::safetensors_footprint_filtered(&path, |name| name == "b")?;
/// assert_eq!(some, all); // a tiny file: both tensors share its one page
/// # Ok(())
/// # }
/// ```
pub fn safetensors_footprint_filtered(
    path: impl AsRef<Path>,
    keep: impl Fn(&str) -> bool,
) -> Result<Footprint> {
    let keep = |name: &str| !name.starts_with(PAD) && keep(name);
    let path = path.as_ref();
    let files = if path.is_dir() {
        let mut files: Vec<_> = std::fs::read_dir(path)
            .map_err(|e| Error::Io(format!("{}: {e}", path.display())))?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|x| x == "safetensors"))
            .collect();
        files.sort();
        files
    } else {
        vec![path.to_path_buf()]
    };
    let mut total = Footprint::default();
    for file in &files {
        let (header, len) = read_header(file)?;
        let one = Footprint::of(&header, len, &keep)?;
        total.mapped += one.mapped;
        total.copied += one.copied;
    }
    total.transient = total.mapped + total.copied;
    Ok(total)
}

/// A tensor of a safetensors header ([`safetensors_tensors`]).
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct TensorInfo {
    /// The tensor's name.
    pub name: String,
    /// Its dtype.
    pub dtype: DType,
    /// Its shape.
    pub shape: Vec<usize>,
    /// Absolute byte offset of the tensor data from the start of the file.
    pub offset: usize,
    /// Its bytes in the file.
    pub bytes: usize,
}

/// The tensors of a safetensors file, from its header alone (no tensor data is read or
/// mapped), in file order.
///
/// ```
/// # fn main() -> nuvec_core::Result<()> {
/// # if cfg!(miri) { return Ok(()); }
/// use nuvec_core::array;
///
/// let path = std::env::temp_dir().join("nuvec-tensors-doc.safetensors");
/// nuvec_io::save_safetensors(&path, &[("w", &array![[1.0, 2.0]])], &[])?;
/// let t = nuvec_io::safetensors_tensors(&path)?;
/// assert_eq!((t[0].name.as_str(), t[0].shape.as_slice(), t[0].bytes), ("w", &[1, 2][..], 8));
/// # Ok(())
/// # }
/// ```
pub fn safetensors_tensors(path: impl AsRef<Path>) -> Result<Vec<TensorInfo>> {
    let path = path.as_ref();
    let (header, _) = read_header(path)?;
    Ok(tensor_info(header))
}

/// Validate an in-memory Safetensors header and list tensors in file order.
///
/// Supply the eight-byte size and complete JSON header in `prefix`. Tensor data
/// can be omitted. Ranges are checked against the entire `file_len` in bytes.
/// This checks structure only. Authenticate untrusted files separately.
pub fn safetensors_header(prefix: &[u8], file_len: usize) -> Result<Vec<TensorInfo>> {
    Ok(safetensors_header_with_metadata(prefix, file_len)?.0)
}

/// Validate the same prefix as [`safetensors_header`] and retain file metadata.
fn safetensors_header_with_metadata(
    prefix: &[u8],
    file_len: usize,
) -> Result<(Vec<TensorInfo>, BTreeMap<String, String>)> {
    let layout = safetensors_prefix(prefix)?;
    if layout.file_len != file_len {
        return Err(invalid(
            "the tensors do not cover the data to the end of the file",
        ));
    }
    Ok((layout.tensors, layout.metadata))
}

/// A validated Safetensors index for a stream whose body has yet to arrive.
#[derive(Debug)]
#[non_exhaustive]
pub struct SafetensorsPrefix {
    /// Expected total bytes including header and padding.
    pub file_len: usize,
    /// Tensor ranges in file order, excluding padding.
    pub tensors: Vec<TensorInfo>,
    /// String metadata from the file header.
    pub metadata: BTreeMap<String, String>,
}

/// Inspect the eight-byte size and complete JSON header before reading the payload.
/// Cap the declared length before allocation and verify the actual length at EOF.
/// This validates the layout only. Authenticate untrusted files separately.
pub fn safetensors_prefix(prefix: &[u8]) -> Result<SafetensorsPrefix> {
    let size = prefix
        .first_chunk::<8>()
        .ok_or_else(|| invalid("missing header size"))?;
    let start = header_end(*size, prefix.len())?;
    let json = prefix
        .get(8..start)
        .ok_or_else(|| invalid("truncated header"))?;
    if json.first() != Some(&b'{') {
        return Err(invalid("expected a JSON object at the start of the header"));
    }
    let (mut header, file_len) = parse_layout(json, start)?;
    let metadata = std::mem::take(&mut header.metadata);
    Ok(SafetensorsPrefix {
        file_len,
        tensors: tensor_info(header),
        metadata,
    })
}

fn tensor_info(header: Header) -> Vec<TensorInfo> {
    header
        .ranges
        .into_iter()
        .filter(|(_, _, name, _, _)| !name.starts_with(PAD))
        .map(|(begin, end, name, dtype, shape)| TensorInfo {
            name,
            dtype,
            shape,
            offset: header.start + begin,
            bytes: end - begin,
        })
        .collect()
}

/// Lists all original tensors and estimates the filtered load footprint in one
/// header read. No tensor data is read or mapped. Padding is excluded.
pub fn safetensors_layout(
    path: impl AsRef<Path>,
    keep: impl Fn(&str) -> bool,
) -> Result<(Vec<TensorInfo>, Footprint)> {
    let (header, len) = read_header(path.as_ref())?;
    let footprint = Footprint::of(&header, len, &|name| !name.starts_with(PAD) && keep(name))?;
    Ok((tensor_info(header), footprint))
}

/// Loads a safetensors file. The tensors are views of the memory-mapped file or, if they
/// are not aligned to their element sizes (MLX before 0.33 wrote headers without padding), of one
/// buffer they are read into with parallel positioned reads (the file is then not mapped).
///
/// Validation follows the reference implementation: a header of at most 100 MB, an
/// optional (or `null`) `__metadata__` of strings, and tensors whose byte ranges, sorted
/// by offset, tile the data from its start to the end of the file.
///
/// Before mapping or reading, the file's load transient ([`safetensors_footprint`]) is
/// checked against the GPU's memory limit: a load that would pass it fails with an error
/// naming the file, with nothing mapped or allocated.
pub fn load_safetensors(path: impl AsRef<Path>) -> Result<SafeTensors> {
    load_safetensors_filtered(path, |_| true)
}

/// A safetensors file whose tensors are read when they are evaluated, each to its own memory,
/// while the GPU works on what comes before them: for state that is used layer by layer. The
/// file may be replaced meanwhile, not written to.
///
/// ```
/// # fn main() -> nuvec_core::Result<()> {
/// # if cfg!(miri) { return Ok(()); }
/// use nuvec_core::array;
///
/// let path = std::env::temp_dir().join("nuvec-lazy-doc.safetensors");
/// nuvec_io::save_safetensors(&path, &[("a", &array![1.0, 2.0])], &[("step", "3")])?;
/// let file = nuvec_io::LazySafetensors::open(&path)?;
/// assert_eq!(file.metadata()["step"], "3");
/// assert_eq!(file.tensor("a")?.to_vec::<f32>()?, [1.0, 2.0]);
/// assert_eq!(file.tensor_with_room("a", (0, 3))?.to_vec::<f32>()?, [1.0, 2.0, 0.0]);
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone)]
pub struct LazySafetensors {
    file: nuvec_core::LazyFile,
    tensors: BTreeMap<String, TensorInfo>,
    metadata: BTreeMap<String, String>,
}

impl LazySafetensors {
    /// Reads and checks the header.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let (file, mut header, _) = open_header(path)?;
        let metadata = std::mem::take(&mut header.metadata);
        let tensors = tensor_info(header).into_iter();
        Ok(Self {
            file: nuvec_core::LazyFile::from_file(file, path)?,
            tensors: tensors.map(|t| (t.name.clone(), t)).collect(),
            metadata,
        })
    }

    /// The file's metadata.
    pub fn metadata(&self) -> &BTreeMap<String, String> {
        &self.metadata
    }

    /// Where a tensor is, its shape and dtype. `None` if the file has none of the name.
    pub fn info(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.get(name)
    }

    /// A tensor.
    pub fn tensor(&self, name: &str) -> Result<Array> {
        let t = self.known(name)?;
        self.file.array(t.offset as u64, t.dtype, &t.shape)
    }

    /// A tensor with zeros behind it up to a length of `n` along `axis`, to be written later
    /// without copying it.
    pub fn tensor_with_room(&self, name: &str, (axis, n): (usize, usize)) -> Result<Array> {
        let t = self.known(name)?;
        self.file
            .array_with_room(t.offset as u64, t.dtype, &t.shape, (axis, n))
    }

    fn known(&self, name: &str) -> Result<&TensorInfo> {
        self.info(name)
            .ok_or_else(|| invalid(format!("no tensor `{name}`")))
    }
}

/// Read all or selected tensors into shared owned storage from one open file.
///
/// Names are exact, unique and nonempty. The full header and selection are
/// validated before reading any payload. Unselected tensors are never read.
/// Keep the file stable during the call. Use [`load_safetensors_checked`] to
/// authenticate a complete snapshot.
pub fn load_safetensors_owned(
    path: impl AsRef<Path>,
    names: Option<&[&str]>,
) -> Result<SafeTensors> {
    let path = path.as_ref();
    let (file, header, _) = open_header(path)?;
    read_owned(&file, header, names).map_err(|e| named(path, e))
}

fn read_owned(
    file: &std::fs::File,
    mut header: Header,
    names: Option<&[&str]>,
) -> Result<SafeTensors> {
    let mut wanted = BTreeSet::new();
    if let Some(names) = names {
        if names.is_empty() {
            return Err(invalid("expected at least one tensor name"));
        }
        for &name in names {
            if name.is_empty() || !wanted.insert(name) {
                return Err(invalid(format!("empty or repeated tensor name `{name}`")));
            }
        }
    }
    header.ranges.retain(|(_, _, name, _, _)| {
        !name.starts_with(PAD) && (names.is_none() || wanted.remove(name.as_str()))
    });
    if let Some(name) = wanted.first() {
        return Err(invalid(format!("missing tensor `{name}`")));
    }
    let plan = header.plan(&|_| true)?;
    let need = MappedFile::copy_size(plan.len as u64);
    if let Some(room) = MappedFile::headroom()
        && need > room
    {
        return Err(Error::Io(format!(
            "loading needs {need} bytes, {room} available"
        )));
    }
    let data = MappedFile::read_ranges_from(file, &plan.ranges, plan.len)?;
    let mut tensors = BTreeMap::new();
    for ((_, _, name, dtype, shape), (_, offset)) in header.ranges.into_iter().zip(plan.tensors) {
        tensors.insert(name, data.array(offset, dtype, &shape)?);
    }
    Ok(SafeTensors {
        tensors,
        metadata: header.metadata,
    })
}

/// Verify and load a single owned snapshot of a checkpoint.
///
/// Supply the exact byte count from a trusted manifest and a verifier that checks
/// the complete file against a trusted digest. A size mismatch fails before allocation.
/// Verification runs once before header parsing. The loader never reopens the path.
///
/// Unlike [`load_safetensors`], this reads the whole file into memory. Aligned tensors
/// share the snapshot. Misaligned tensors need additional storage for their copies.
pub fn load_safetensors_checked(
    path: impl AsRef<Path>,
    expected_len: usize,
    verify: impl FnOnce(&[u8]) -> bool,
) -> Result<SafeTensors> {
    if expected_len < 8 {
        return Err(invalid(
            "expected file length is shorter than the header size",
        ));
    }
    let file = MappedFile::read_snapshot(path, expected_len)?;
    let bytes = file.bytes();
    if !verify(bytes) {
        return Err(invalid("checkpoint verification failed"));
    }
    restore(&file, snapshot_header(bytes)?)
}

/// Decode Safetensors bytes. The returned arrays own their storage independently
/// of the input. The header and all byte ranges are checked before copying.
pub fn decode_safetensors(bytes: &[u8]) -> Result<SafeTensors> {
    let header = snapshot_header(bytes)?;
    restore(&MappedFile::from_bytes(bytes)?, header)
}

fn snapshot_header(bytes: &[u8]) -> Result<Header> {
    let prefix = bytes
        .first_chunk()
        .ok_or_else(|| invalid("missing header length"))?;
    let start = header_end(*prefix, bytes.len())?;
    parse_header(&bytes[8..start], start, bytes.len())
}

fn restore(file: &MappedFile, header: Header) -> Result<SafeTensors> {
    let start = header.start;
    let mut out = SafeTensors {
        metadata: header.metadata,
        ..SafeTensors::default()
    };
    for (begin, _, name, dtype, shape) in header.ranges {
        if !name.starts_with(PAD) {
            out.tensors
                .insert(name, file.array(start + begin, dtype, &shape)?);
        }
    }
    Ok(out)
}

/// [`load_safetensors`], returning only the tensors whose names `keep` accepts. In files
/// that are read rather than mapped (misaligned ones, as MLX before 0.33 wrote them), the others are
/// not read at all: loading a language model from a multimodal checkpoint, say, skips the
/// vision weights.
///
/// ```
/// # fn main() -> nuvec_core::Result<()> {
/// # if cfg!(miri) { return Ok(()); }
/// use nuvec_core::array;
///
/// let path = std::env::temp_dir().join("nuvec-filtered-doc.safetensors");
/// nuvec_io::save_safetensors(&path, &[("a", &array![1.0]), ("b", &array![2.0])], &[])?;
/// let loaded = nuvec_io::load_safetensors_filtered(&path, |name| name == "b")?;
/// assert_eq!(loaded.tensors.keys().collect::<Vec<_>>(), ["b"]);
/// # Ok(())
/// # }
/// ```
pub fn load_safetensors_filtered(
    path: impl AsRef<Path>,
    keep: impl Fn(&str) -> bool,
) -> Result<SafeTensors> {
    let keep = |name: &str| !name.starts_with(PAD) && keep(name);
    let path = path.as_ref();
    let (file, header, len) = open_header(path)?;
    let aligned = header.aligned();
    let plan = (!aligned).then(|| header.plan(&keep)).transpose()?;
    let page = nuvec_core::MappedRanges::page_size() as u64;
    let runs = header.runs(len, page, &keep);
    let need = match &plan {
        Some(plan) => nuvec_core::MappedFile::copy_size(plan.len as u64),
        None => runs.iter().map(|r| r.1).sum(),
    };
    if let Some(room) = nuvec_core::MappedFile::headroom()
        && need > room
    {
        return Err(Error::Io(format!(
            "{}: out of memory: loading needs {need} bytes (mapped or read), {room} \
             are left under the memory limit; raise it with set_memory_limit, free memory \
             or choose a smaller quantization",
            path.display()
        )));
    }
    let oom = |e| match e {
        Error::OutOfMemory { bytes: n, .. } => Error::Io(format!(
            "{}: out of memory: {n} bytes pass the memory limit; raise it with \
             set_memory_limit, free memory or choose a smaller quantization",
            path.display()
        )),
        e => e,
    };
    let mut out = SafeTensors {
        metadata: header.metadata,
        ..SafeTensors::default()
    };
    match plan {
        // Read (not mapped): a mapping besides the copy would hold the checkpoint twice.
        Some(plan) => {
            let data = MappedFile::read_ranges_from(&file, &plan.ranges, plan.len)
                .map_err(|e| named(path, e))
                .map_err(oom)?;
            let mut ranges: Vec<_> = header.ranges.into_iter().map(Some).collect();
            for (index, offset) in plan.tensors {
                let (_, _, name, dtype, shape) = ranges[index].take().expect("kept once");
                out.tensors.insert(name, data.array(offset, dtype, &shape)?);
            }
        }
        // Some tensors dropped: only the kept tensors' pages are mapped.
        None if runs != [(0, len.div_ceil(page as usize) as u64 * page)] => {
            // Within page-rounded ranges of a file of `len` bytes: the last range may end
            // past it, inside its last page; map it to the file's end.
            let ranges: Vec<(u64, u64)> = runs
                .iter()
                .map(|&(o, n)| (o, n.min(len as u64 - o)))
                .collect();
            let file = nuvec_core::MappedRanges::open(path, &ranges).map_err(oom)?;
            for (begin, end, name, dtype, shape) in header.ranges {
                if keep(&name) {
                    let tensor = if begin == end {
                        nuvec_core::ops::zeros(
                            shape.iter().map(|&d| d as i32).collect::<Vec<_>>(),
                            dtype,
                        )
                    } else {
                        file.array(header.start + begin, dtype, &shape)?
                    };
                    out.tensors.insert(name, tensor);
                }
            }
        }
        None => {
            let file = MappedFile::open(path).map_err(oom)?;
            // The file is the one whose header was read; it must not change while it is
            // mapped (see `MappedFile`), so a different length is an error.
            if file.len() != len {
                return Err(Error::Io(format!(
                    "{}: the file changed while it was loaded",
                    path.display()
                )));
            }
            for (begin, _, name, dtype, shape) in header.ranges {
                if keep(&name) {
                    let tensor = file.array(header.start + begin, dtype, &shape)?;
                    out.tensors.insert(name, tensor);
                }
            }
        }
    }
    Ok(out)
}

/// The array's elements as little-endian bytes, row-major.
pub(crate) fn array_bytes(a: &Array) -> Result<Vec<u8>> {
    match a.dtype() {
        DType::Bool => Ok(a.to_vec::<bool>()?.into_iter().map(u8::from).collect()),
        // The memory of the little-endian machines that nuvec runs on.
        _ => a.reshape([-1]).view(DType::U8).to_vec::<u8>(),
    }
}

/// The file's bytes for `tensors` (evaluating them) and `metadata`, byte for byte as MLX
/// 0.33's `save_safetensors` writes them: the data ordered by descending element size, then
/// by name (each tensor aligned to its element size in the file), the header's keys sorted,
/// `"__metadata__":null` without metadata, and the header padded with spaces to a multiple
/// of 8 bytes.
pub fn encode_safetensors(
    tensors: &[(&str, &Array)],
    metadata: &[(&str, &str)],
) -> Result<Vec<u8>> {
    let file = Encoded::new(tensors, metadata)?;
    let mut out = Vec::new();
    out.try_reserve_exact(file.len)
        .map_err(|_| Error::OutOfMemory {
            bytes: file.len,
            free: None,
        })?;
    file.write(&mut out)?;
    Ok(out)
}

/// A safetensors file about to be written: its size and header, and its tensors in order.
struct Encoded<'a> {
    head: Vec<u8>,
    tensors: Vec<&'a Array>,
    len: usize,
}

impl Encoded<'_> {
    /// One tensor at a time, so that a large file is never in memory as a whole.
    fn write(&self, out: &mut dyn std::io::Write) -> Result<()> {
        let io = |e: std::io::Error| Error::Io(e.to_string());
        out.write_all(&self.head).map_err(io)?;
        for a in &self.tensors {
            out.write_all(&array_bytes(a)?).map_err(io)?;
        }
        Ok(())
    }

    /// The header and the order of `tensors`, checked.
    fn new<'a>(tensors: &[(&str, &'a Array)], metadata: &[(&str, &str)]) -> Result<Encoded<'a>> {
        let mut sorted: Vec<&(&str, &Array)> = tensors.iter().collect();
        sorted.sort_by(|(ln, la), (rn, ra)| {
            ra.dtype().size().cmp(&la.dtype().size()).then(ln.cmp(rn))
        });
        let mut entries: BTreeMap<&str, String> = BTreeMap::new();
        let map: BTreeMap<String, String> = metadata
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect();
        let meta = if map.is_empty() {
            "null".to_owned()
        } else {
            json::object(&map)
        };
        entries.insert("__metadata__", meta);
        let mut len = 0usize;
        for &(name, a) in &sorted {
            if *name == "__metadata__" || name.starts_with(PAD) || entries.contains_key(name) {
                return Err(invalid(format!(
                    "reserved or duplicate tensor name `{name}`"
                )));
            }
            let end = len
                .checked_add(a.nbytes())
                .ok_or_else(|| invalid("payload too large"))?;
            let shape: Vec<String> = a.shape().iter().map(i32::to_string).collect();
            entries.insert(
                name,
                format!(
                    "{{\"data_offsets\":[{len},{end}],\"dtype\":\"{}\",\"shape\":[{}]}}",
                    name_of(a.dtype()),
                    shape.join(",")
                ),
            );
            len = end;
        }
        let header: Vec<String> = entries
            .iter()
            .map(|(k, v)| format!("{}:{v}", json::quote(k)))
            .collect();
        let mut header = format!("{{{}}}", header.join(",")).into_bytes();
        header.resize(header.len().next_multiple_of(8), b' ');
        if header.len() > MAX_HEADER {
            return Err(invalid("header larger than 100 MB"));
        }
        let total = len
            .checked_add(8 + header.len())
            .ok_or_else(|| invalid("file too large"))?;
        let mut head = (header.len() as u64).to_le_bytes().to_vec();
        head.extend(header);
        Ok(Encoded {
            head,
            tensors: sorted.into_iter().map(|&(_, a)| a).collect(),
            len: total,
        })
    }
}

/// The name prefix of the padding tensors [`align_safetensors`] writes between tensors
/// (safetensors allows no gaps): never loaded or listed.
const PAD: &str = "__nuvec_pad_";

/// Writes a copy of the safetensors file `src` at `dst` in which every tensor starts at a
/// multiple of 256 bytes of the file (the fastest placement measured), with the same
/// tensors, bit for bit, in the same order, and the same metadata. Gaps are filled with
/// padding tensors that nuvec never loads, so `dst` is a valid safetensors file that nuvec
/// maps without a copy. Tensors are streamed with positioned reads (no whole-file copy in
/// memory); `dst` is written through a temporary file and a rename.
pub fn align_safetensors(src: impl AsRef<Path>, dst: impl AsRef<Path>) -> Result<()> {
    use std::io::Write;
    let (src, dst) = (src.as_ref(), dst.as_ref());
    let (header, _) = read_header(src)?;
    let mut entries = Vec::new();
    if !header.metadata.is_empty() {
        entries.push(format!(
            "\"__metadata__\":{}",
            json::object(&header.metadata)
        ));
    }
    // (file offset in src, length, offset in dst's data section) of each tensor.
    let mut copies = Vec::new();
    let mut at = 0usize;
    let tensors = header.ranges.iter();
    // The padding of a file that is aligned already is replaced.
    let tensors = tensors.filter(|(_, _, name, _, _)| !name.starts_with(PAD));
    for (i, (begin, end, name, dtype, shape)) in tensors.enumerate() {
        let pad = at.next_multiple_of(TENSOR_ALIGN) - at;
        if pad > 0 {
            entries.push(format!(
                "\"{PAD}{i}\":{{\"dtype\":\"U8\",\"shape\":[{pad}],\"data_offsets\":[{at},{}]}}",
                at + pad
            ));
            at += pad;
        }
        let n = end - begin;
        let dims: Vec<String> = shape.iter().map(usize::to_string).collect();
        entries.push(format!(
            "{}:{{\"dtype\":\"{}\",\"shape\":[{}],\"data_offsets\":[{at},{}]}}",
            json::quote(name),
            name_of(*dtype),
            dims.join(","),
            at + n
        ));
        copies.push(((header.start + begin) as u64, n, at));
        at += n;
    }
    // The data section starts at a multiple of 256 too.
    let mut json = format!("{{{}}}", entries.join(",")).into_bytes();
    json.resize((8 + json.len()).next_multiple_of(TENSOR_ALIGN) - 8, b' ');
    fn io(p: &Path) -> impl Fn(std::io::Error) -> Error + '_ {
        move |e| Error::Io(format!("{}: {e}", p.display()))
    }
    let tmp = dst.with_extension("safetensors.tmp");
    let input = std::fs::File::open(src).map_err(io(src))?;
    let mut out =
        std::io::BufWriter::with_capacity(16 << 20, std::fs::File::create(&tmp).map_err(io(&tmp))?);
    out.write_all(&(json.len() as u64).to_le_bytes())
        .map_err(io(&tmp))?;
    out.write_all(&json).map_err(io(&tmp))?;
    let mut written = 0usize;
    let mut chunk = vec![0u8; 16 << 20];
    for (from, n, to) in copies {
        out.write_all(&vec![0u8; to - written]).map_err(io(&tmp))?;
        let mut done = 0;
        while done < n {
            let k = (n - done).min(chunk.len());
            #[cfg(unix)]
            std::os::unix::fs::FileExt::read_exact_at(&input, &mut chunk[..k], from + done as u64)
                .map_err(io(src))?;
            #[cfg(not(unix))]
            {
                use std::io::{Read, Seek, SeekFrom};
                let mut f = &input;
                f.seek(SeekFrom::Start(from + done as u64))
                    .map_err(io(src))?;
                f.read_exact(&mut chunk[..k]).map_err(io(src))?;
            }
            out.write_all(&chunk[..k]).map_err(io(&tmp))?;
            done += k;
        }
        written = to + n;
    }
    out.into_inner()
        .map_err(|e| Error::Io(format!("{}: {e}", tmp.display())))?
        .sync_all()
        .map_err(io(&tmp))?;
    std::fs::rename(&tmp, dst).map_err(io(dst))
}

/// [`load_safetensors_filtered`] through an aligned copy: an aligned file is loaded (mapped)
/// as it is; a misaligned one (mlx-community checkpoints) is loaded from an aligned copy in
/// `cache_dir` ([`align_safetensors`]), written on first use and rewritten when the source's
/// size or modification time changes, so later loads map it without a copy. If the copy
/// cannot be written (no room, no permission), the file is read as usual.
pub fn load_safetensors_cached(
    path: impl AsRef<Path>,
    cache_dir: impl AsRef<Path>,
    keep: impl Fn(&str) -> bool,
) -> Result<SafeTensors> {
    use std::hash::{Hash, Hasher};
    let (path, cache_dir) = (path.as_ref(), cache_dir.as_ref());
    let (header, len) = read_header(path)?;
    if header.aligned() {
        return load_safetensors_filtered(path, keep);
    }
    let meta =
        std::fs::metadata(path).map_err(|e| Error::Io(format!("{}: {e}", path.display())))?;
    let mtime = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_nanos());
    let mut h = std::collections::hash_map::DefaultHasher::new();
    std::fs::canonicalize(path)
        .unwrap_or_else(|_| path.to_path_buf())
        .hash(&mut h);
    let stem = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("tensors");
    let copy = cache_dir.join(format!(
        "{stem}-{:016x}-{len}-{mtime}.safetensors",
        h.finish()
    ));
    if !copy.exists() {
        let made = std::fs::create_dir_all(cache_dir)
            .map_err(|e| Error::Io(format!("{}: {e}", cache_dir.display())))
            .and_then(|()| align_safetensors(path, &copy));
        if let Err(e) = made {
            static WARNED: std::sync::Once = std::sync::Once::new();
            WARNED.call_once(|| {
                eprintln!("nuvec: no aligned copy ({e}); reading {}", path.display())
            });
            return load_safetensors_filtered(path, keep);
        }
    }
    load_safetensors_filtered(&copy, keep)
}

/// Writes a file atomically: to `path.tmp`, renamed over `path` once `write` succeeded.
pub(crate) fn write_atomically(
    path: &Path,
    write: impl FnOnce(&mut std::fs::File) -> Result<()>,
) -> Result<()> {
    let io = |e: std::io::Error| Error::Io(format!("{}: {e}", path.display()));
    let mut tmp = path.as_os_str().to_owned();
    tmp.push(".tmp");
    let tmp = std::path::PathBuf::from(tmp);
    let written = std::fs::File::create(&tmp)
        .map_err(io)
        .and_then(|mut file| write(&mut file).map_err(|e| named(path, e)));
    written
        .and_then(|()| std::fs::rename(&tmp, path).map_err(io))
        .inspect_err(|_| {
            let _ = std::fs::remove_file(&tmp);
        })
}

/// Saves `tensors` (evaluating them) and `metadata` as a safetensors file, written to
/// `path.tmp` and renamed into place.
///
/// As the reference implementation, tensors are laid out by decreasing element size (then
/// by name) after a header padded to 8 bytes, so every tensor is aligned to its element
/// size and loads without a copy.
pub fn save_safetensors(
    path: impl AsRef<Path>,
    tensors: &[(&str, &Array)],
    metadata: &[(&str, &str)],
) -> Result<()> {
    let file = Encoded::new(tensors, metadata)?;
    write_atomically(path.as_ref(), |out| file.write(out))
}

/// A background safetensors write ([`save_safetensors_async`]). [`SaveHandle::wait`]
/// returns its result; dropping the handle waits for the write to finish.
#[must_use = "wait() returns the write's result; dropping the handle only waits"]
#[derive(Debug)]
pub struct SaveHandle {
    thread: Option<std::thread::JoinHandle<Result<()>>>,
}

impl SaveHandle {
    /// Waits for the write and returns its result.
    pub fn wait(mut self) -> Result<()> {
        self.join()
    }

    fn join(&mut self) -> Result<()> {
        match self.thread.take() {
            Some(t) => t
                .join()
                .unwrap_or_else(|_| Err(Error::Io("the safetensors writer panicked".into()))),
            None => Ok(()),
        }
    }
}

impl Drop for SaveHandle {
    fn drop(&mut self) {
        let _ = self.join();
    }
}

/// [`save_safetensors`] in the background, for snapshots taken while work continues (a
/// KV cache or recurrent state copied with `copy`, say): the arrays are submitted for
/// evaluation ([`nuvec_core::async_eval`]) and returned at once with a handle; a
/// background thread waits for them and writes `path.tmp`, renamed into place on success.
/// The file is byte-identical to [`save_safetensors`]'s. The handle holds the arrays until
/// the write is done, so an in-place update of one of them copies instead of writing into
/// memory being saved.
///
/// ```
/// # fn main() -> nuvec_core::Result<()> {
/// # if cfg!(miri) { return Ok(()); }
/// use nuvec_core::array;
///
/// let path = std::env::temp_dir().join("nuvec-async-save-doc.safetensors");
/// let state = array![1.0, 2.0, 3.0];
/// let handle = nuvec_io::save_safetensors_async(&path, &[("state", &state.copy())], &[]);
/// // ... more work here ...
/// handle.wait()?;
/// assert_eq!(nuvec_io::load_safetensors(&path)?.tensors["state"].to_vec::<f32>()?, [1.0, 2.0, 3.0]);
/// # Ok(())
/// # }
/// ```
pub fn save_safetensors_async(
    path: impl AsRef<Path>,
    tensors: &[(&str, &Array)],
    metadata: &[(&str, &str)],
) -> SaveHandle {
    let path = path.as_ref().to_path_buf();
    let tensors: Vec<(String, Array)> = tensors
        .iter()
        .map(|(n, a)| ((*n).to_string(), (*a).clone()))
        .collect();
    let metadata: Vec<(String, String)> = metadata
        .iter()
        .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
        .collect();
    let submitted = nuvec_core::async_eval(&tensors.iter().map(|(_, a)| a).collect::<Vec<_>>());
    let thread = std::thread::spawn(move || {
        submitted?;
        let tensors: Vec<(&str, &Array)> = tensors.iter().map(|(n, a)| (n.as_str(), a)).collect();
        let metadata: Vec<(&str, &str)> = metadata
            .iter()
            .map(|(k, v)| (k.as_str(), v.as_str()))
            .collect();
        let file = Encoded::new(&tensors, &metadata)?;
        write_atomically(&path, |out| file.write(out))
    });
    SaveHandle {
        thread: Some(thread),
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn snapshots_are_owned_and_reject_ambiguous_names() {
        let x = nuvec_core::array![1.0, 2.0];
        let mut bytes = super::encode_safetensors(&[("x", &x)], &[("kind", "test")]).unwrap();
        let state = super::decode_safetensors(&bytes).unwrap();
        assert_eq!(state.metadata["kind"], "test");
        for end in 0..bytes.len() {
            assert!(super::decode_safetensors(&bytes[..end]).is_err());
        }
        bytes.fill(0);
        assert_eq!(state.tensors["x"].to_vec::<f32>().unwrap(), [1., 2.]);
        for name in ["x", "__metadata__", "__nuvec_pad_0"] {
            assert!(super::encode_safetensors(&[("x", &x), (name, &x)], &[]).is_err());
        }
    }

    #[test]
    fn header_only_validates_the_entire_payload() {
        let json = br#"{"b":{"dtype":"F32","shape":[],"data_offsets":[4,8]},"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#;
        let mut bytes = (json.len() as u64).to_le_bytes().to_vec();
        bytes.extend(json);
        let start = bytes.len();
        let info = super::safetensors_header(&bytes, start + 8).unwrap();
        assert_eq!(info[0].name, "a");
        assert_eq!(info[1].offset, start + 4);
        for prefix in 0..start {
            assert!(super::safetensors_header(&bytes[..prefix], start + 8).is_err());
        }
        for size in [start, start + 7, start + 9, usize::MAX] {
            assert!(super::safetensors_header(&bytes, size).is_err());
        }
        let json = br#"{"a":{"dtype":"F32","shape":[0,4294967296],"data_offsets":[0,0]}}"#;
        let mut bytes = (json.len() as u64).to_le_bytes().to_vec();
        bytes.extend(json);
        let error = super::safetensors_header(&bytes, bytes.len()).unwrap_err();
        assert!(error.to_string().contains("4294967296"), "{error}");
    }

    #[test]
    fn checked_snapshot_verifies_before_parsing() {
        let path = std::env::temp_dir().join(format!("nuvec-checked-{}", std::process::id()));
        std::fs::create_dir(&path).unwrap();
        let file = path.join("model");
        let load =
            |len, verify: fn(&[u8]) -> bool| super::load_safetensors_checked(&file, len, verify);
        std::fs::write(&file, [255; 8]).unwrap();
        for n in [0, 7, 9, usize::MAX] {
            assert!(load(n, |_| panic!("size not checked")).is_err());
        }
        let err = load(8, |_| false).unwrap_err();
        assert!(err.to_string().contains("verification failed"));
        assert!(load(8, |_| true).is_err());
        for shift in [0, 1] {
            let mut header = br#"{
                "__metadata__":{"kind":"test"},
                "__nuvec_pad_0":{"dtype":"U8","shape":[1],"data_offsets":[4,5]},
                "x":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}
            }"#
            .to_vec();
            header.resize(header.len().next_multiple_of(8) + shift, b' ');
            let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
            bytes.extend(header);
            bytes.extend(7f32.to_le_bytes());
            bytes.push(0);
            std::fs::write(&file, &bytes).unwrap();
            let loaded = super::load_safetensors_checked(&file, bytes.len(), |snapshot| {
                std::fs::remove_file(&file).unwrap();
                std::fs::write(&file, vec![0; bytes.len()]).unwrap();
                snapshot == bytes
            })
            .unwrap();
            std::fs::remove_file(&file).unwrap();
            assert_eq!(loaded.tensors.len(), 1);
            assert_eq!(loaded.metadata["kind"], "test");
            assert_eq!(loaded.tensors["x"].to_vec::<f32>().unwrap(), [7.]);
        }
        std::fs::remove_dir(path).unwrap();
    }

    #[test]
    fn owned_reads_keep_the_handle_and_skip_excluded_ranges() {
        let path = std::env::temp_dir().join(format!("nuvec-owned-{}", std::process::id()));
        let bytes = super::encode_safetensors(
            &[
                ("a", &nuvec_core::array![1.0]),
                ("b", &nuvec_core::array![2.0]),
            ],
            &[],
        )
        .unwrap();
        std::fs::write(&path, &bytes).unwrap();
        let (file, header, _) = super::open_header(&path).unwrap();
        // An unavailable second payload must not be touched when selecting the first.
        std::fs::write(&path, &bytes[..bytes.len() - 4]).unwrap();
        let state = super::read_owned(&file, header, Some(&["a"])).unwrap();
        assert_eq!(state.tensors["a"].item::<f32>().unwrap(), 1.0);
        std::fs::write(&path, &bytes).unwrap();
        let (file, header, _) = super::open_header(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        std::fs::write(&path, b"replacement").unwrap();
        let state = super::read_owned(&file, header, None).unwrap();
        assert_eq!(state.tensors["b"].item::<f32>().unwrap(), 2.0);
        std::fs::write(&path, &bytes).unwrap();
        let (file, header, _) = super::open_header(&path).unwrap();
        std::fs::write(&path, &bytes[..bytes.len() - 4]).unwrap();
        assert!(super::read_owned(&file, header, None).is_err());
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn header_access_stops_before_payload() {
        let header = br#"{"x":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#;
        let mut file = (header.len() as u64).to_le_bytes().to_vec();
        file.extend(header);
        let boundary = file.len();
        let layout = safetensors_prefix(&file).unwrap();
        assert_eq!(layout.file_len, boundary + 4);
        assert_eq!(layout.tensors[0].offset, boundary);
        assert!(safetensors_prefix(&file[..boundary - 1]).is_err());
        assert!(safetensors_header(&file, boundary + 3).is_err());
        assert!(safetensors_header(&file, boundary + 5).is_err());
        file.extend([1, 2, 3, 4]);
        let mut reader = std::io::Cursor::new(&file);
        super::header_from(&mut reader, std::path::Path::new("fixture"), file.len()).unwrap();
        assert_eq!(reader.position() as usize, boundary);
        assert!(super::header_end(100_000_001u64.to_le_bytes(), usize::MAX).is_err());
    }

    use super::*;

    #[test]
    fn read_tensors_start_at_multiples_of_tensor_align() {
        // As MLX before 0.33 wrote them: an unpadded header (data at an odd offset), tensors back to
        // back. `a` (300 bytes) ends off the alignment; `b` follows it; `skip` is rejected;
        // `c` (256 bytes) is followed by `d`, which then lands aligned and continues `c`.
        let json = br#"{"a":{"dtype":"U32","shape":[75],"data_offsets":[0,300]},
            "b":{"dtype":"BF16","shape":[5],"data_offsets":[300,310]},
            "skip":{"dtype":"U8","shape":[2],"data_offsets":[310,312]},
            "c":{"dtype":"U32","shape":[64],"data_offsets":[312,568]},
            "d":{"dtype":"U32","shape":[1],"data_offsets":[568,572]}}"#;
        let start = 8 + json.len();
        let header = parse_header(json, start, start + 572).unwrap();
        let plan = header.plan(&|name| name != "skip").unwrap();
        let offsets: Vec<usize> = plan.tensors.iter().map(|&(_, at)| at).collect();
        assert_eq!(offsets, [0, 512, 768, 1024]);
        assert!(offsets.iter().all(|o| o.is_multiple_of(TENSOR_ALIGN)));
        let s = start as u64;
        assert_eq!(
            plan.ranges,
            [(s, 0, 300), (s + 300, 512, 10), (s + 312, 768, 260)]
        );
        assert_eq!(plan.len, 1028);
    }

    #[test]
    fn filtered_aligned_loads_map_page_runs_of_the_kept_tensors() {
        // Pages of 64 bytes for the test. Data starts at 8 + 376 = 384 (a padded header).
        let json = format!(
            "{:<376}",
            r#"{"a":{"dtype":"F32","shape":[8],"data_offsets":[0,32]},"#.to_string()
                + r#""b":{"dtype":"F32","shape":[8],"data_offsets":[32,64]},"#
                + r#""big":{"dtype":"F32","shape":[64],"data_offsets":[64,320]},"#
                + r#""e":{"dtype":"F32","shape":[0],"data_offsets":[320,320]},"#
                + r#""z":{"dtype":"F32","shape":[8],"data_offsets":[320,352]}}"#
        );
        assert_eq!(json.len(), 376);
        let start = 8 + json.len();
        let len = start + 352;
        let header = parse_header(json.as_bytes(), start, len).unwrap();
        // Everything: the whole file, one run.
        assert_eq!(header.runs(len, 64, &|_| true), [(0, 768)]);
        // `a` and `b` share their pages: one run; `big` dropped; `z` its own pages.
        let some = header.runs(len, 64, &|n| n != "big");
        assert_eq!(some, [(384, 64), (704, 64)]);
        // Touching runs merge.
        assert_eq!(header.runs(len, 64, &|n| n != "z"), [(384, 320)]);
        // An empty tensor takes nothing; nothing kept, nothing mapped.
        assert_eq!(header.runs(len, 64, &|n| n == "e"), []);
    }
}
