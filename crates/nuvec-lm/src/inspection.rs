//! Offline structural checks. Source selection and shard discovery are shared with loading.
use super::{Config, Tokenizer, dropped, model_files};
use nuvec::{Error, Result};
use nuvec_io::{
    json::{self, Json, quote},
    safetensors_layout,
};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    io::Read,
    path::{Path, PathBuf},
};

/// How the directory was chosen.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Selection {
    /// Caller supplied a directory.
    Directory,
    /// The cached main ref had a configuration.
    Main,
    /// The revision that was asked for.
    Revision,
    /// Most recent snapshot containing a configuration, ties by revision.
    Latest,
    /// No usable directory.
    Unresolved,
}
impl Selection {
    /// Stable code, as in [`CheckpointReport::to_json`].
    pub const fn code(self) -> &'static str {
        match self {
            Self::Directory => "directory",
            Self::Main => "main",
            Self::Revision => "revision",
            Self::Latest => "latest",
            Self::Unresolved => "unresolved",
        }
    }
}
/// Structural assessment only. A successful load still depends on tensor contents and shapes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Readiness {
    /// All applicable structural checks passed.
    Ready,
    /// Shard completeness cannot be established.
    Unknown,
    /// A required file is absent.
    Missing,
    /// A declared format is unsupported.
    Unsupported,
    /// Metadata is inconsistent or malformed.
    Invalid,
}
impl Readiness {
    /// Stable code, as in [`CheckpointReport::to_json`].
    pub const fn code(self) -> &'static str {
        match self {
            Self::Ready => "ready",
            Self::Unknown => "unknown",
            Self::Missing => "missing",
            Self::Unsupported => "unsupported",
            Self::Invalid => "invalid",
        }
    }
}
/// One actionable structural problem.
#[derive(Debug)]
pub struct Finding {
    /// Relative file name or component.
    pub file: String,
    /// Stable classification.
    pub status: Readiness,
    /// Diagnostic detail.
    pub cause: String,
    /// Suggested repair.
    pub action: &'static str,
}
/// Selected weight bytes and original-layout footprint for one shard.
#[derive(Debug)]
pub struct Shard {
    /// File name within the directory.
    pub file: String,
    /// Sum of the selected tensors' logical sizes.
    pub bytes: u64,
    /// Mapped bytes including page rounding.
    pub mapped: u64,
    /// Bytes copied by the ordinary uncached read plan.
    pub copied: u64,
    /// Bytes read from the file as tokens need them, never held whole.
    pub on_demand: u64,
}
/// A read-only structural report. Byte totals cover successfully inspected files.
/// They exclude conversion, aligned cache copies, KV state and runtime allocations.
#[derive(Debug)]
pub struct CheckpointReport {
    /// Resolved local directory.
    pub directory: PathBuf,
    /// Selection reason.
    pub selection: Selection,
    /// Cached revision when known.
    pub revision: Option<String>,
    /// Model loading status.
    pub model: Readiness,
    /// Model and tokenizer status.
    pub text: Readiness,
    /// Configured text architecture.
    pub family: Option<String>,
    /// Default quantization mode, bits and group size when declared.
    pub quantization: Option<String>,
    /// Per-shard original layout.
    pub files: Vec<Shard>,
    /// Selected tensor bytes.
    pub bytes: u64,
    /// Total mapped bytes.
    pub mapped: u64,
    /// Total copied bytes.
    pub copied: u64,
    /// Total bytes read from the files as tokens need them (Qwen 4's n-gram tables).
    pub on_demand: u64,
    /// Problems in stable file order.
    pub issues: Vec<Finding>,
    /// Caveats for interpreting the estimate.
    pub warnings: Vec<&'static str>,
}
impl CheckpointReport {
    fn issue(&mut self, file: &str, status: Readiness, cause: impl ToString) {
        if file != "tokenizer.json" {
            self.model = self.model.max(status);
        }
        self.text = self.text.max(status);
        let action = match status {
            Readiness::Unknown => "Supply a matching model.safetensors.index.json.",
            Readiness::Missing => "Restore the missing file or select a complete local directory.",
            Readiness::Unsupported => "Use a supported model and tokenizer format.",
            _ => "Replace the invalid metadata or select a consistent snapshot.",
        };
        self.issues.push(Finding {
            file: file.into(),
            status,
            cause: cause.to_string(),
            action,
        });
    }
    /// Versioned machine-readable report.
    pub fn to_json(&self) -> String {
        let optional = |v: &Option<String>| v.as_deref().map_or_else(|| "null".into(), quote);
        let files = self
            .files
            .iter()
            .map(|s| {
                format!(
                    r#"{{"file":{},"bytes":{},"mapped":{},"copied":{},"on_demand":{}}}"#,
                    quote(&s.file),
                    s.bytes,
                    s.mapped,
                    s.copied,
                    s.on_demand
                )
            })
            .collect::<Vec<_>>()
            .join(",");
        let issues = self
            .issues
            .iter()
            .map(|i| {
                format!(
                    r#"{{"file":{},"status":"{}","cause":{},"action":{}}}"#,
                    quote(&i.file),
                    i.status.code(),
                    quote(&i.cause),
                    quote(i.action)
                )
            })
            .collect::<Vec<_>>()
            .join(",");
        let warnings = self
            .warnings
            .iter()
            .map(|w| quote(w))
            .collect::<Vec<_>>()
            .join(",");
        format!(
            r#"{{"version":1,"directory":{},"selection":"{}","revision":{},"model":"{}","text":"{}","family":{},"quantization":{},"bytes":{},"mapped":{},"copied":{},"on_demand":{},"files":[{files}],"issues":[{issues}],"warnings":[{warnings}]}}"#,
            quote(&self.directory.to_string_lossy()),
            self.selection.code(),
            optional(&self.revision),
            self.model.code(),
            self.text.code(),
            optional(&self.family),
            optional(&self.quantization),
            self.bytes,
            self.mapped,
            self.copied,
            self.on_demand
        )
    }
}
fn invalid(s: impl ToString) -> Error {
    Error::InvalidArgument(s.to_string())
}
fn io(e: std::io::Error) -> Error {
    Error::Io(e.to_string())
}
fn basename(s: &str) -> bool {
    !s.is_empty() && s != "." && s != ".." && !s.contains(['/', '\\', '\0'])
}
fn bounded(path: &Path, limit: u64) -> Result<Vec<u8>> {
    let file = fs::File::open(path).map_err(io)?;
    let meta = file.metadata().map_err(io)?;
    let limit_error = || {
        invalid(format!(
            "{} must be a regular file of at most {limit} bytes",
            path.display()
        ))
    };
    if !meta.is_file() || meta.len() > limit {
        return Err(limit_error());
    }
    let mut bytes = Vec::new();
    file.take(limit + 1).read_to_end(&mut bytes).map_err(io)?;
    if bytes.len() as u64 > limit {
        return Err(limit_error());
    }
    Ok(bytes)
}
/// The Hugging Face hub cache directory: `HF_HUB_CACHE`, else `$HF_HOME/hub`, else
/// `~/.cache/huggingface/hub`.
pub(crate) fn cache_dir() -> Result<PathBuf> {
    std::env::var_os("HF_HUB_CACHE")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HF_HOME").map(|h| PathBuf::from(h).join("hub")))
        .or_else(|| {
            std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache/huggingface/hub"))
        })
        .ok_or_else(|| invalid("no Hugging Face cache directory: set HF_HUB_CACHE or HOME"))
}
/// The directory `path` is, or the snapshot of the Hub id it names: that of `revision`, or by
/// default `main`'s, else the latest.
pub(super) fn select_checkpoint(
    path: &Path,
    revision: Option<&str>,
) -> Result<(PathBuf, Selection)> {
    if path.is_dir() {
        return Ok((path.to_owned(), Selection::Directory));
    }
    cached(&cache_dir()?, &path.to_string_lossy(), revision)
}
fn cached(hub: &Path, model: &str, revision: Option<&str>) -> Result<(PathBuf, Selection)> {
    if !model.split('/').all(basename) {
        return Err(invalid(format!(
            "{model}: not a local directory or a Hub id (owner/name)"
        )));
    }
    let repo = hub.join(format!("models--{}", model.replace('/', "--")));
    let snapshots = repo.join("snapshots");
    let named = repo.join("refs").join(revision.unwrap_or("main"));
    let missing = || {
        let (at, flag) = match revision {
            Some(r) => (format!(" at {r}"), format!(" --revision {r}")),
            None => Default::default(),
        };
        invalid(format!(
            "{model}: not a local directory and not in the Hugging Face cache at {}{at}; \
             download it with `nuvec pull {model}{flag}`",
            hub.display()
        ))
    };
    if !snapshots.is_dir() {
        return Err(missing());
    }
    let root = repo.canonicalize().map_err(io)?;
    if snapshots.canonicalize().map_err(io)? != root.join("snapshots") {
        return Err(invalid("invalid snapshot root"));
    }
    let valid = |p: &Path| {
        p.symlink_metadata().is_ok_and(|m| m.is_dir()) && p.join("config.json").is_file()
    };
    let selection = match revision {
        Some(_) => Selection::Revision,
        None => Selection::Main,
    };
    if let Some(commit) = revision.filter(|r| basename(r) && valid(&snapshots.join(r))) {
        return Ok((snapshots.join(commit), selection));
    }
    if named.exists() {
        let path = named.canonicalize().map_err(io)?;
        if !path.starts_with(&root) || !path.is_file() {
            return Err(invalid("invalid cache ref"));
        }
        let bytes = bounded(&path, 4096)?;
        let rev = std::str::from_utf8(&bytes).map_err(invalid)?.trim();
        if !basename(rev) {
            return Err(invalid("invalid snapshot revision in a cache ref"));
        }
        let dir = snapshots.join(rev);
        if valid(&dir) {
            return Ok((dir, selection));
        }
    }
    if revision.is_some() {
        return Err(missing());
    }
    let mut choice = None;
    for entry in fs::read_dir(snapshots).map_err(io)? {
        let dir = entry.map_err(io)?.path();
        if valid(&dir) {
            choice = choice.max(Some((
                dir.metadata().and_then(|m| m.modified()).ok(),
                std::cmp::Reverse(dir),
            )));
        }
    }
    choice
        .map(|(_, d)| (d.0, Selection::Latest))
        .ok_or_else(missing)
}

fn checked_file(root: &Path, name: &str) -> Result<PathBuf> {
    let path = root.join(name).canonicalize().map_err(io)?;
    let cached = root
        .parent()
        .filter(|p| p.ends_with("snapshots"))
        .and_then(Path::parent)
        .filter(|repo| {
            repo.file_name()
                .is_some_and(|s| s.to_string_lossy().starts_with("models--"))
        })
        .is_some_and(|repo| {
            if path.parent() == Some(repo.join("blobs").as_path()) {
                return true;
            }
            // Deduplicated Hub caches have a second link from the repository's
            // blob into hub/blobs/ab/ab... . Accept only that exact layout.
            let Some(hub) = repo.parent() else {
                return false;
            };
            let Some(hash) = path.file_name().and_then(|n| n.to_str()) else {
                return false;
            };
            if hash.len() != 64
                || !hash.bytes().all(|c| c.is_ascii_hexdigit())
                || path != hub.join("blobs").join(&hash[..2]).join(hash)
            {
                return false;
            }
            let Ok(link) = root.join(name).read_link() else {
                return false;
            };
            let link = root.join(link);
            link.parent().and_then(|p| p.canonicalize().ok()).as_deref()
                == Some(repo.join("blobs").as_path())
        });
    if !path.is_file() || !(path.starts_with(root) || cached) {
        return Err(invalid(format!(
            "invalid file or link outside snapshot: {name}"
        )));
    }
    Ok(path)
}
fn unique(json: &Json) -> Result<()> {
    match json {
        Json::Object(entries) => {
            let mut keys = BTreeSet::new();
            for (k, v) in entries {
                if !keys.insert(k) {
                    return Err(invalid(format!("duplicate key {k}")));
                }
                unique(v)?;
            }
        }
        Json::Array(items) => {
            for v in items {
                unique(v)?;
            }
        }
        _ => {}
    }
    Ok(())
}
fn sidecar(root: &Path, file: &str, limit: u64) -> Result<Json> {
    let json = json::parse(&bounded(&checked_file(root, file)?, limit)?)?;
    unique(&json)?;
    Ok(json)
}
fn status(error: &Error) -> Readiness {
    let message = error.to_string();
    if message.contains("unsupported") || message.contains("only BPE models are supported") {
        Readiness::Unsupported
    } else {
        Readiness::Invalid
    }
}
fn add(a: u64, b: u64) -> Result<u64> {
    a.checked_add(b)
        .ok_or_else(|| invalid("checkpoint byte total overflow"))
}
const INDEX: &str = "model.safetensors.index.json";
fn check_index(
    root: &Path,
    actual: &BTreeMap<String, String>,
    report: &mut CheckpointReport,
) -> Result<()> {
    let index = sidecar(root, INDEX, 64 << 20)?;
    let weights = index
        .get("weight_map")
        .and_then(Json::as_object)
        .ok_or_else(|| invalid("expected a weight_map object"))?;
    let mut missing = std::collections::BTreeSet::new();
    for (key, value) in weights {
        let file = value
            .as_str()
            .filter(|s| basename(s) && s.starts_with("model") && s.ends_with(".safetensors"))
            .ok_or_else(|| invalid(format!("invalid shard reference for {key}")))?;
        if !report.files.iter().any(|f| f.file == file) {
            missing.insert(file);
        } else if actual.get(key).map(String::as_str) != Some(file) {
            return Err(invalid(format!("{key} absent from {file}")));
        }
    }
    // Conversions to one file can keep the index of the shards they were made from.
    let unsharded = |f: &Shard| f.file == "model.safetensors";
    if report.files.iter().any(unsharded)
        && !weights
            .iter()
            .any(|(_, f)| f.as_str() == Some("model.safetensors"))
    {
        report
            .warnings
            .push("The index names shards of another checkpoint and is ignored.");
        return Ok(());
    }
    for file in missing {
        report.issue(file, Readiness::Missing, "shard listed in index");
    }
    if weights.len() != actual.len() && report.model == Readiness::Ready {
        return Err(invalid("index does not cover all tensors"));
    }
    Ok(())
}

/// Inspects the selected local snapshot without loading weights or writing cache files.
/// Inspect [CheckpointReport::text] before using the tokenizer. This is a structural
/// check for a stable directory, not an integrity check on the weight payload.
pub fn inspect(model: impl AsRef<Path>) -> Result<CheckpointReport> {
    report(model.as_ref(), None)
}

/// [`inspect`] for a branch, tag or commit of a Hub id in the local cache.
pub fn inspect_revision(model: impl AsRef<Path>, revision: &str) -> Result<CheckpointReport> {
    report(model.as_ref(), Some(revision))
}

fn report(model: &Path, revision: Option<&str>) -> Result<CheckpointReport> {
    let mut r = CheckpointReport {
        directory: model.into(),
        selection: Selection::Unresolved,
        revision: None,
        model: Readiness::Ready,
        text: Readiness::Ready,
        family: None,
        quantization: None,
        files: vec![],
        bytes: 0,
        mapped: 0,
        copied: 0,
        on_demand: 0,
        issues: vec![],
        warnings: vec![],
    };
    let (dir, selection) = match select_checkpoint(model, revision) {
        Ok(v) => v,
        Err(e @ Error::Io(_)) => return Err(e),
        Err(e) => {
            r.issue("source", Readiness::Invalid, e);
            return Ok(r);
        }
    };
    let root = dir.canonicalize().map_err(io)?;
    r.selection = selection;
    if root.parent().is_some_and(|p| p.ends_with("snapshots")) {
        r.revision = root.file_name().map(|n| n.to_string_lossy().into_owned());
    }
    r.directory = dir;
    const CONFIG: &str = "config.json";
    const TOK: &str = "tokenizer.json";
    let mut config = None;
    const RANKS: &str = "tiktoken.model";
    let exists = |name: &str| root.join(name).try_exists().map_err(io);
    let tiktoken = !exists(TOK)? && exists(RANKS)?;
    if tiktoken {
        let ranks = checked_file(&root, RANKS).and_then(|p| bounded(&p, 64 << 20));
        let config = sidecar(&root, "tokenizer_config.json", 4 << 20);
        let read = ranks.and_then(|r| Tokenizer::from_tiktoken(&r, &config?));
        if let Err(e) = read {
            r.issue(TOK, status(&e), e);
        }
    }
    for name in [CONFIG, "generation_config.json", TOK] {
        if name == TOK && tiktoken {
            continue;
        }
        if !root.join(name).try_exists().map_err(io)? {
            if name != "generation_config.json" {
                r.issue(name, Readiness::Missing, "required file absent");
            }
            continue;
        }
        let outcome =
            sidecar(&root, name, if name == TOK { 64 << 20 } else { 4 << 20 }).and_then(|json| {
                match name {
                    CONFIG => {
                        r.family = json
                            .get("model_type")
                            .and_then(Json::as_str)
                            .map(str::to_owned);
                        let c = Config::from_json(&json)?;
                        r.family = Some(c.model_type.clone());
                        if let Some(q) = &c.quantization {
                            r.quantization = Some(format!(
                                "{:?} {} bit, group {}",
                                q.default.mode, q.default.bits, q.default.group_size
                            ));
                            if q.packed.is_some() {
                                r.warnings
                                    .push("Packed weight conversion can change memory use.");
                            }
                        }
                        config = Some(c);
                    }
                    TOK => {
                        Tokenizer::from_json(&json)?;
                    }
                    _ => {
                        crate::config::eos_ids(json.get("eos_token_id"))?;
                    }
                }
                Ok(())
            });
        if let Err(e) = outcome {
            if matches!(e, Error::Io(_)) {
                return Err(e);
            }
            r.issue(name, status(&e), e);
        }
    }
    let paths = model_files(&root)?;
    if paths.is_empty() {
        r.issue("model*.safetensors", Readiness::Missing, "no model shards");
    }
    if let Some(c) = config {
        let mut actual = BTreeMap::new();
        for path in &paths {
            let name = path.file_name().unwrap_or_default().to_string_lossy();
            let keep = |k: &str| !dropped(k, &c);
            if !path.try_exists().map_err(io)? {
                r.issue(&name, Readiness::Missing, "broken shard link");
                continue;
            }
            let streamed = |k: &str| {
                c.qwen4.as_ref().is_some_and(|q| q.ngrams.is_some())
                    && crate::model::qwen4::in_tables(k)
            };
            let result = checked_file(&root, &name)
                .and_then(|p| safetensors_layout(p, |k| keep(k) && !streamed(k)));
            let (tensors, footprint) = match result {
                Ok(v) => v,
                Err(e @ Error::Io(_)) => return Err(e),
                Err(e) => {
                    r.issue(&name, status(&e), e);
                    continue;
                }
            };
            let (mut bytes, mut on_demand) = (0, 0);
            for tensor in tensors {
                if keep(&tensor.name) {
                    bytes = add(bytes, tensor.bytes as u64)?;
                    if streamed(&tensor.name) {
                        on_demand = add(on_demand, tensor.bytes as u64)?;
                    }
                }
                if actual
                    .insert(tensor.name.clone(), name.to_string())
                    .is_some()
                {
                    r.issue(
                        &name,
                        Readiness::Invalid,
                        format!("duplicate tensor {}", tensor.name),
                    );
                }
            }
            r.bytes = add(r.bytes, bytes)?;
            r.mapped = add(r.mapped, footprint.mapped)?;
            r.copied = add(r.copied, footprint.copied)?;
            r.on_demand = add(r.on_demand, on_demand)?;
            r.files.push(Shard {
                file: name.into_owned(),
                bytes,
                mapped: footprint.mapped,
                copied: footprint.copied,
                on_demand,
            });
        }
        if !paths.is_empty() && r.files.len() == paths.len() && r.bytes == 0 {
            r.issue(
                "model*.safetensors",
                Readiness::Invalid,
                "no usable weight data",
            );
        }
        if root.join(INDEX).try_exists().map_err(io)? {
            if let Err(e) = check_index(&root, &actual, &mut r) {
                if matches!(e, Error::Io(_)) {
                    return Err(e);
                }
                r.issue(INDEX, Readiness::Invalid, e);
            }
        } else if paths.len() > 1
            || paths.iter().any(|p| {
                p.file_name()
                    .is_some_and(|n| n.to_string_lossy().contains("-of-"))
            })
        {
            r.issue(INDEX, Readiness::Unknown, "unindexed shards");
        }
        if r.copied > 0 {
            r.warnings
                .push("An aligned cache can replace copies with mappings.");
        }
    }
    r.issues
        .sort_by(|a, b| (&a.file, a.status, &a.cause).cmp(&(&b.file, b.status, &b.cause)));
    Ok(r)
}
