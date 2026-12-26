//! Hugging Face Hub downloads.
//!
//! [`download`] fetches the files a model needs at a pinned commit, verifies sizes and
//! SHA-256 hashes, and places them atomically. By default it writes the standard Hugging
//! Face cache layout, which mlx-lm and `huggingface_hub` share: a model they have fetched
//! is reused without network traffic. Large files download over several parallel ranges
//! and resume after an interruption.
//!
//! The default [`Transport`] runs the system `curl`, so Nuvec contains no TLS code. An
//! application can supply its own transport (for example one over its HTTP client).
//!
//! Environment: `HF_HUB_CACHE` or `HF_HOME` (cache location), `HF_ENDPOINT` (Hub URL),
//! `HF_TOKEN` (access token), `HF_HUB_OFFLINE=1` (never touch the network).

use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::ops::Range;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use nuvec::{Error, Result};
use nuvec_io::json::{self, Json};
use sha2::{Digest, Sha256};

/// Files at least this large download over parallel ranges.
const SPLIT_BYTES: u64 = 64 << 20;
/// How often (in bytes per range) resume state is saved.
const CHECKPOINT_BYTES: u64 = 16 << 20;

/// One HTTP GET: the whole resource, or the byte range `range`.
#[derive(Debug, Clone)]
pub struct Request<'a> {
    /// The URL; redirects must be followed.
    pub url: &'a str,
    /// The bytes to fetch (end exclusive), or `None` for the whole resource.
    pub range: Option<Range<u64>>,
    /// A bearer token for the `Authorization` header.
    pub token: Option<&'a str>,
}

/// Fetches bytes over HTTP. Implementations must follow redirects and fail on HTTP
/// errors: 401 and 403 as [`io::ErrorKind::PermissionDenied`], 404 as
/// [`io::ErrorKind::NotFound`].
pub trait Transport: Send + Sync {
    /// Writes the response body of `request` to `out`.
    fn fetch(&self, request: &Request<'_>, out: &mut dyn Write) -> io::Result<()>;
}

/// The default transport: the system `curl`, with retries.
#[derive(Debug, Default, Clone, Copy)]
pub struct Curl;

impl Transport for Curl {
    fn fetch(&self, request: &Request<'_>, out: &mut dyn Write) -> io::Result<()> {
        if request.token.is_some_and(|t| !valid_token(t)) {
            // Never echo the token: it goes into curl's configuration.
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "HF_TOKEN holds characters a Hugging Face token cannot (letters, digits, - and _ only)",
            ));
        }
        let mut cmd = Command::new("curl");
        cmd.args(["--fail", "--location", "--silent", "--show-error"])
            .args(["--retry", "3", "--connect-timeout", "30"])
            .args(["--user-agent", concat!("nuvec/", env!("CARGO_PKG_VERSION"))])
            // Headers come from stdin, so a token never appears in the process list.
            .args(["--config", "-"]);
        if let Some(r) = &request.range {
            cmd.args([
                "--range",
                &format!("{}-{}", r.start, r.end.saturating_sub(1)),
            ]);
        }
        if request.url.starts_with("https://") {
            // A redirect never downgrades to plain HTTP.
            cmd.args(["--proto-redir", "=https"]);
        }
        cmd.args(["--url", request.url])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        let mut child = cmd.spawn().map_err(|e| {
            if e.kind() == io::ErrorKind::NotFound {
                io::Error::new(
                    e.kind(),
                    "curl is not installed; install it or pass a Transport",
                )
            } else {
                e
            }
        })?;
        let mut stdin = child.stdin.take().expect("piped stdin");
        if let Some(token) = request.token {
            writeln!(stdin, "header = \"Authorization: Bearer {token}\"")?;
        }
        drop(stdin);
        let mut stdout = child.stdout.take().expect("piped stdout");
        let copied = io::copy(&mut stdout, out);
        let mut stderr = String::new();
        if let Some(mut e) = child.stderr.take() {
            let _ = e.read_to_string(&mut stderr);
        }
        let status = child.wait()?;
        copied?;
        if status.success() {
            return Ok(());
        }
        let kind = match stderr.rsplit("returned error: ").next().map(str::trim) {
            Some("401" | "403") => io::ErrorKind::PermissionDenied,
            Some("404") => io::ErrorKind::NotFound,
            _ => io::ErrorKind::Other,
        };
        Err(io::Error::new(
            kind,
            format!("curl {}: {}", request.url, stderr.trim()),
        ))
    }
}

/// Whether `token` can be a Hugging Face token, so it cannot break out of the header line
/// in curl's configuration.
fn valid_token(token: &str) -> bool {
    !token.is_empty()
        && token
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'-' | b'_' | b'.'))
}

/// Download progress over all files of one call.
#[derive(Debug, Clone)]
pub struct Progress<'a> {
    /// The file being written.
    pub file: &'a str,
    /// Bytes present so far, including bytes found from an earlier run.
    pub done: u64,
    /// Bytes of all files to fetch.
    pub total: u64,
}

/// Where downloaded files go.
#[derive(Debug, Clone)]
pub enum Store {
    /// The Hugging Face cache layout under this hub directory, shared with mlx-lm and
    /// `huggingface_hub`.
    HfCache(PathBuf),
    /// Plain directories `<root>/<owner>--<name>/<commit>/`, with every safetensors file
    /// aligned so Nuvec maps its weights without a copy. Only Nuvec reads the padding
    /// these files contain.
    Aligned(PathBuf),
}

/// A progress callback.
pub type ProgressFn = Arc<dyn Fn(&Progress<'_>) + Send + Sync>;

/// Download options. `Options::default()` fetches `main` into the Hugging Face cache
/// with `curl` over 8 connections per large file.
#[derive(Clone)]
pub struct Options {
    /// A branch, tag or 40-character commit.
    pub revision: String,
    /// Where files go; `None` is the Hugging Face cache ([`cache_dir`]).
    pub store: Option<Store>,
    /// The transport; `None` is [`Curl`].
    pub transport: Option<Arc<dyn Transport>>,
    /// Called as bytes arrive, at most once per MiB.
    pub progress: Option<ProgressFn>,
    /// Parallel ranges per large file.
    pub connections: usize,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            revision: "main".into(),
            store: None,
            transport: None,
            progress: None,
            connections: 8,
        }
    }
}

impl std::fmt::Debug for Options {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Options")
            .field("revision", &self.revision)
            .field("store", &self.store)
            .field("connections", &self.connections)
            .finish_non_exhaustive()
    }
}

/// The Hugging Face hub cache directory: `HF_HUB_CACHE`, else `$HF_HOME/hub`, else
/// `~/.cache/huggingface/hub`.
pub fn cache_dir() -> Result<PathBuf> {
    crate::inspection::cache_dir()
}

/// The access token: `HF_TOKEN`, else the one `hf auth login` stored, unless
/// `HF_HUB_DISABLE_IMPLICIT_TOKEN` forbids that.
fn token() -> Option<String> {
    let given = |t: String| Some(t.trim().to_owned()).filter(|t| !t.is_empty());
    if let Some(token) = std::env::var("HF_TOKEN").ok().and_then(given) {
        return Some(token);
    }
    if switched_on("HF_HUB_DISABLE_IMPLICIT_TOKEN") {
        return None;
    }
    let path = std::env::var_os("HF_TOKEN_PATH")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HF_HOME").map(|h| PathBuf::from(h).join("token")))
        .or_else(|| {
            std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache/huggingface/token"))
        })?;
    fs::read_to_string(path).ok().and_then(given)
}

fn switched_on(name: &str) -> bool {
    std::env::var(name)
        .is_ok_and(|v| matches!(v.to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on"))
}

fn offline() -> bool {
    switched_on("HF_HUB_OFFLINE")
}

fn endpoint() -> String {
    std::env::var("HF_ENDPOINT")
        .ok()
        .filter(|e| !e.is_empty())
        .unwrap_or_else(|| "https://huggingface.co".into())
        .trim_end_matches('/')
        .to_owned()
}

fn invalid(s: impl ToString) -> Error {
    Error::InvalidArgument(s.to_string())
}

fn io_err(path: &Path) -> impl Fn(io::Error) -> Error + '_ {
    move |e| Error::Io(format!("{}: {e}", path.display()))
}

/// The folder of named chat templates, the only one with files a model needs.
const TEMPLATES: &str = "additional_chat_templates";

/// Whether a repository file is needed to run a model (as mlx-lm's download patterns).
fn wanted(name: &str) -> bool {
    if let Some((dir, file)) = name.split_once('/') {
        return dir == TEMPLATES
            && file.ends_with(".jinja")
            && !file.starts_with('.')
            && !file.contains('/');
    }
    let ext = name.rsplit_once('.').map_or("", |(_, e)| e);
    match ext {
        "json" | "txt" | "jsonl" | "jinja" | "tiktoken" => true,
        // `weights.safetensors` is mlx-whisper's name.
        "safetensors" => {
            name.starts_with("model")
                || name.starts_with("consolidated")
                || name == "weights.safetensors"
        }
        "model" => name == "tokenizer.model" || name == "tiktoken.model",
        _ => false,
    }
}

fn valid_repo(repo: &str) -> bool {
    let mut parts = repo.split('/');
    let ok = |p: Option<&str>| {
        p.is_some_and(|p| {
            !p.is_empty()
                && !p.starts_with('.')
                && p.bytes()
                    .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'-' | b'_' | b'.'))
        })
    };
    ok(parts.next()) && ok(parts.next()) && parts.next().is_none()
}

/// A branch, tag or commit; `refs/pr/1` is one too. It becomes a path in the cache.
fn valid_revision(rev: &str) -> bool {
    rev.split('/').all(|part| {
        !part.is_empty() && !part.starts_with('.') && !part.contains(['\\', '\0', '\n'])
    })
}

fn is_commit(rev: &str) -> bool {
    rev.len() == 40 && rev.bytes().all(|c| c.is_ascii_hexdigit())
}

/// One file of the commit.
#[derive(Debug, Clone)]
struct Entry {
    name: String,
    size: u64,
    /// SHA-256 for LFS files.
    sha256: Option<String>,
    /// The cache blob name: the SHA-256 for LFS files, the git blob id otherwise.
    blob: String,
    /// The git blob id (SHA-1 of `blob <len>\0` and the bytes) of a file without LFS.
    git_blob: Option<String>,
}

/// Downloads the files `repo` needs to run (configs, tokenizer, weights) at
/// `options.revision` and returns the directory that holds them.
///
/// Files already present are not fetched again. Offline (`HF_HUB_OFFLINE=1`), or when
/// the Hub cannot be reached, a complete cached snapshot is returned instead.
pub fn download(repo: &str, options: &Options) -> Result<PathBuf> {
    if !valid_repo(repo) {
        return Err(invalid(format!(
            "{repo}: not a Hub id (expected owner/name)"
        )));
    }
    if !valid_revision(&options.revision) {
        return Err(invalid(format!(
            "{repo}: `{}` is not a branch, tag or commit",
            options.revision
        )));
    }
    let store = match &options.store {
        Some(s) => s.clone(),
        None => Store::HfCache(cache_dir()?),
    };
    if is_commit(&options.revision)
        && let Some(dir) = complete_snapshot(&store, repo, &options.revision)
    {
        return Ok(dir);
    }
    if offline() {
        return cached(&store, repo, &options.revision).ok_or_else(|| {
            invalid(format!(
                "{repo}: offline (HF_HUB_OFFLINE) and not in the cache; run `nuvec pull {repo}` with network access"
            ))
        });
    }
    let transport: Arc<dyn Transport> = options.transport.clone().unwrap_or(Arc::new(Curl));
    let token = token();
    let (commit, entries) = match list(&*transport, repo, &options.revision, token.as_deref()) {
        Ok(found) => found,
        Err(e) => {
            return cached(&store, repo, &options.revision).ok_or(e);
        }
    };
    let plan = Plan {
        repo,
        commit: &commit,
        store: &store,
        transport: &*transport,
        token: token.as_deref(),
        progress: options.progress.as_deref(),
        connections: options.connections.max(1),
    };
    plan.run(&options.revision, &entries)
}

/// The commit and wanted files of `repo` at `revision`.
fn list(
    transport: &dyn Transport,
    repo: &str,
    revision: &str,
    token: Option<&str>,
) -> Result<(String, Vec<Entry>)> {
    let url = format!(
        "{}/api/models/{repo}/revision/{}?blobs=true",
        endpoint(),
        percent_encode(revision)
    );
    let mut body = Vec::new();
    transport
        .fetch(
            &Request {
                url: &url,
                range: None,
                token,
            },
            &mut body,
        )
        .map_err(|e| match e.kind() {
            // The Hub answers 401 for missing and private repos alike.
            io::ErrorKind::PermissionDenied | io::ErrorKind::NotFound => invalid(format!(
                "{repo}: no such model at {revision}, or it is private; check the id{}",
                if token.is_some() {
                    " and that your token can read it"
                } else {
                    ", or run `hf auth login`"
                }
            )),
            _ => Error::Io(format!("{repo}: cannot list files at {revision}: {e}")),
        })?;
    let info = json::parse(&body)?;
    let commit = info
        .get("sha")
        .and_then(Json::as_str)
        .filter(|s| is_commit(s))
        .ok_or_else(|| invalid(format!("{repo}: the Hub returned no commit")))?
        .to_owned();
    let mut entries = Vec::new();
    for s in info.get("siblings").and_then(Json::as_array).unwrap_or(&[]) {
        let Some(name) = s.get("rfilename").and_then(Json::as_str) else {
            continue;
        };
        if !wanted(name) {
            continue;
        }
        let size = s.get("size").and_then(Json::as_i64).unwrap_or(0).max(0) as u64;
        let sha256 = s
            .get("lfs")
            .and_then(|l| l.get("sha256"))
            .and_then(Json::as_str)
            .map(str::to_owned);
        let blob_id = s.get("blobId").and_then(Json::as_str).unwrap_or_default();
        let blob = sha256.clone().unwrap_or_else(|| blob_id.to_owned());
        let git_blob = (sha256.is_none() && blob_id.len() == 40).then(|| blob_id.to_owned());
        if blob.is_empty() || !blob.bytes().all(|c| c.is_ascii_hexdigit()) {
            return Err(invalid(format!(
                "{repo}/{name}: the Hub returned no blob id"
            )));
        }
        entries.push(Entry {
            name: name.to_owned(),
            size,
            sha256,
            blob,
            git_blob,
        });
    }
    // A snapshot counts as complete once it has its configuration.
    entries.sort_by_key(|e| e.name == "config.json");
    if !entries.iter().any(|e| e.name == "config.json") {
        return Err(invalid(format!(
            "{repo}: no config.json at {revision}; not a model repository"
        )));
    }
    Ok((commit, entries))
}

fn percent_encode(s: &str) -> String {
    let mut out = String::new();
    for b in s.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

fn repo_dir(store: &Store, repo: &str) -> PathBuf {
    match store {
        Store::HfCache(hub) => hub.join(format!("models--{}", repo.replace('/', "--"))),
        Store::Aligned(root) => root.join(repo.replace('/', "--")),
    }
}

fn snapshot_dir(store: &Store, repo: &str, commit: &str) -> PathBuf {
    match store {
        Store::HfCache(_) => repo_dir(store, repo).join("snapshots").join(commit),
        Store::Aligned(_) => repo_dir(store, repo).join(commit),
    }
}

/// A complete snapshot for `commit`. Aligned stores mark completion with a file; in the
/// shared Hugging Face cache (also written by other tools) a snapshot counts as complete
/// when it has a config and every weight file its index names, or the unsharded weights
/// (some conversions keep the index of the checkpoint they were made from).
fn complete_snapshot(store: &Store, repo: &str, commit: &str) -> Option<PathBuf> {
    let dir = snapshot_dir(store, repo, commit);
    let complete = match store {
        Store::Aligned(_) => dir.join(".complete").is_file(),
        Store::HfCache(_) => dir.join("config.json").is_file() && weights_present(&dir),
    };
    complete.then_some(dir)
}

fn weights_present(dir: &Path) -> bool {
    if dir.join("model.safetensors").is_file() {
        return true;
    }
    let index = dir.join("model.safetensors.index.json");
    if let Ok(bytes) = fs::read(&index) {
        let Ok(info) = json::parse(&bytes) else {
            return false;
        };
        return info
            .get("weight_map")
            .and_then(Json::as_object)
            .is_some_and(|m| {
                m.iter()
                    .all(|(_, f)| f.as_str().is_some_and(|f| dir.join(f).is_file()))
            });
    }
    fs::read_dir(dir).is_ok_and(|entries| {
        entries.flatten().any(|e| {
            e.file_name().to_string_lossy().ends_with(".safetensors") && e.path().is_file()
        })
    })
}

/// A cached snapshot for `revision`: the commit it names or the ref points to.
fn cached(store: &Store, repo: &str, revision: &str) -> Option<PathBuf> {
    let commit = if is_commit(revision) {
        revision.to_owned()
    } else {
        let refs = match store {
            Store::HfCache(_) => repo_dir(store, repo).join("refs").join(revision),
            Store::Aligned(_) => repo_dir(store, repo).join(format!("{revision}.ref")),
        };
        fs::read_to_string(refs).ok()?.trim().to_owned()
    };
    if !is_commit(&commit) {
        return None;
    }
    complete_snapshot(store, repo, &commit)
}

struct Plan<'a> {
    repo: &'a str,
    commit: &'a str,
    store: &'a Store,
    transport: &'a dyn Transport,
    token: Option<&'a str>,
    progress: Option<&'a (dyn Fn(&Progress<'_>) + Send + Sync)>,
    connections: usize,
}

impl Plan<'_> {
    fn run(&self, revision: &str, entries: &[Entry]) -> Result<PathBuf> {
        let snapshot = snapshot_dir(self.store, self.repo, self.commit);
        let repo = repo_dir(self.store, self.repo);
        let staging = match self.store {
            Store::HfCache(_) => repo.join("blobs"),
            Store::Aligned(_) => repo.join(".incomplete"),
        };
        for dir in [&snapshot, &staging] {
            fs::create_dir_all(dir).map_err(io_err(dir))?;
        }
        let total = entries.iter().map(|e| e.size).sum();
        let missing: Vec<&Entry> = entries
            .iter()
            .filter(|e| !snapshot.join(&e.name).is_file() && !staging.join(&e.blob).is_file())
            .collect();
        let mut needed: u64 = missing.iter().map(|e| e.size).sum();
        if matches!(self.store, Store::Aligned(_)) {
            // A file is aligned into a copy before its download is removed.
            needed += missing.iter().map(|e| e.size).max().unwrap_or(0);
        }
        check_space(self.repo, needed, free_bytes(&staging))?;
        let done = AtomicU64::new(0);
        for entry in entries {
            let dst = snapshot.join(&entry.name);
            if dst.is_file() && fs::metadata(&dst).is_ok_and(|m| m.len() > 0 || entry.size == 0) {
                done.fetch_add(entry.size, Ordering::Relaxed);
                continue;
            }
            let blob = staging.join(&entry.blob);
            if !blob.is_file() {
                self.fetch(entry, &blob, &done, total)?;
            } else {
                done.fetch_add(entry.size, Ordering::Relaxed);
            }
            self.place(entry, &blob, &dst)?;
        }
        match self.store {
            Store::HfCache(_) => {
                if !is_commit(revision) {
                    write_ref(&repo.join("refs").join(revision), self.commit)?;
                }
            }
            Store::Aligned(_) => {
                if !is_commit(revision) {
                    write_ref(&repo.join(format!("{revision}.ref")), self.commit)?;
                }
                let _ = fs::remove_dir_all(&staging);
            }
        }
        if matches!(self.store, Store::Aligned(_)) {
            write_atomic(&snapshot.join(".complete"), b"")?;
        }
        Ok(snapshot)
    }

    /// Downloads one file to `blob`, verified, through `<blob>.incomplete`.
    fn fetch(&self, entry: &Entry, blob: &Path, done: &AtomicU64, total: u64) -> Result<()> {
        let part = blob.with_extension("incomplete");
        let lock_path = blob.with_extension("lock");
        let lock = OpenOptions::new()
            .create(true)
            .truncate(false)
            .write(true)
            .open(&lock_path)
            .map_err(io_err(&lock_path))?;
        lock.lock().map_err(io_err(&lock_path))?;
        // Another process may have finished it while this one waited.
        if blob.is_file() {
            done.fetch_add(entry.size, Ordering::Relaxed);
            return Ok(());
        }
        let url = format!(
            "{}/{}/resolve/{}/{}",
            endpoint(),
            self.repo,
            self.commit,
            entry
                .name
                .split('/')
                .map(percent_encode)
                .collect::<Vec<_>>()
                .join("/")
        );
        let state_path = blob.with_extension("ranges");
        // The ranges describe the partial file: without it they say nothing.
        if !fs::metadata(&part).is_ok_and(|m| m.len() == entry.size) {
            let _ = fs::remove_file(&state_path);
        }
        let file = OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(&part)
            .map_err(io_err(&part))?;
        let ranges: Vec<Range<u64>> = if entry.size >= SPLIT_BYTES {
            let n = self.connections as u64;
            let step = entry.size.div_ceil(n);
            (0..n)
                .map(|k| k * step..((k + 1) * step).min(entry.size))
                .filter(|r| !r.is_empty())
                .collect()
        } else {
            std::iter::once(0..entry.size).collect()
        };
        let resumed = read_state(&state_path, ranges.len());
        let progress = ranges
            .iter()
            .zip(&resumed)
            .map(|(r, &d)| AtomicU64::new(d.min(r.end - r.start)))
            .collect::<Vec<_>>();
        done.fetch_add(
            progress.iter().map(|p| p.load(Ordering::Relaxed)).sum(),
            Ordering::Relaxed,
        );
        file.set_len(entry.size).map_err(io_err(&part))?;
        let saving = Mutex::new(());
        let save = || {
            let _guard = saving
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let text = progress
                .iter()
                .map(|p| p.load(Ordering::Relaxed).to_string())
                .collect::<Vec<_>>()
                .join("\n");
            let _ = write_atomic(&state_path, text.as_bytes());
        };
        let single = ranges.len() == 1;
        let ranges = &ranges[..];
        let results = std::thread::scope(|scope| {
            let handles = ranges
                .iter()
                .zip(&progress)
                .map(|(range, got)| {
                    let (file, url, save) = (&file, &url, &save);
                    scope.spawn(move || {
                        let start = range.start + got.load(Ordering::Relaxed);
                        if start >= range.end {
                            return Ok(());
                        }
                        let mut writer = RangeWriter {
                            file,
                            pos: start,
                            got,
                            done,
                            since_save: 0,
                            save,
                            report: &|| self.report(&entry.name, done, total),
                        };
                        let whole = single && start == 0;
                        self.transport.fetch(
                            &Request {
                                url,
                                range: (!whole).then_some(start..range.end),
                                token: self.token,
                            },
                            &mut writer,
                        )
                    })
                })
                .collect::<Vec<_>>();
            handles
                .into_iter()
                .map(|h| {
                    h.join()
                        .unwrap_or_else(|_| Err(io::Error::other("download thread panicked")))
                })
                .collect::<Vec<_>>()
        });
        save();
        if let Some(e) = results.into_iter().find_map(io::Result::err) {
            let repo = self.repo;
            return Err(if e.kind() == io::ErrorKind::PermissionDenied {
                invalid(format!(
                    "{repo} is gated: accept its terms at {}/{repo}, then {}",
                    endpoint(),
                    if self.token.is_some() {
                        "check that your token belongs to that account"
                    } else {
                        "run `hf auth login`, or set HF_TOKEN"
                    }
                ))
            } else {
                Error::Io(format!("{repo}/{}: {e}", entry.name))
            });
        }
        drop(file);
        if let Err(e) = verify(&part, entry) {
            let _ = fs::remove_file(&state_path);
            return Err(e);
        }
        fs::rename(&part, blob).map_err(io_err(blob))?;
        let _ = fs::remove_file(&state_path);
        let _ = fs::remove_file(&lock_path);
        self.report(&entry.name, done, total);
        Ok(())
    }

    fn report(&self, file: &str, done: &AtomicU64, total: u64) {
        if let Some(p) = self.progress {
            p(&Progress {
                file,
                done: done.load(Ordering::Relaxed),
                total,
            });
        }
    }

    /// Makes a verified blob visible at `dst`.
    fn place(&self, entry: &Entry, blob: &Path, dst: &Path) -> Result<()> {
        let up = entry.name.matches('/').count();
        if let Some(dir) = dst.parent().filter(|_| up > 0) {
            fs::create_dir_all(dir).map_err(io_err(dir))?;
        }
        match self.store {
            Store::HfCache(_) => {
                let target = Path::new(&"../".repeat(up + 2))
                    .join("blobs")
                    .join(&entry.blob);
                let tmp = temp_beside(dst);
                std::os::unix::fs::symlink(&target, &tmp).map_err(io_err(&tmp))?;
                fs::rename(&tmp, dst).map_err(io_err(dst))
            }
            Store::Aligned(_) => {
                if entry.name.ends_with(".safetensors") {
                    let tmp = temp_beside(dst);
                    nuvec_io::align_safetensors(blob, &tmp)?;
                    fs::rename(&tmp, dst).map_err(io_err(dst))?;
                    fs::remove_file(blob).map_err(io_err(blob))
                } else {
                    fs::rename(blob, dst).map_err(io_err(dst))
                }
            }
        }
    }
}

/// Records which commit a branch or tag names.
fn write_ref(path: &Path, commit: &str) -> Result<()> {
    if let Some(dir) = path.parent() {
        fs::create_dir_all(dir).map_err(io_err(dir))?;
    }
    write_atomic(path, commit.as_bytes())
}

/// The hex digest of `path`'s bytes, after what `hasher` already holds.
fn hash_file<D: Digest>(path: &Path, mut hasher: D) -> Result<String> {
    let mut file = File::open(path).map_err(io_err(path))?;
    let mut buf = vec![0u8; 8 << 20];
    loop {
        let n = file.read(&mut buf).map_err(io_err(path))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hasher
        .finalize()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect())
}

/// The free bytes of the volume holding `dir`, from POSIX `df -Pk`; `None` if unknown.
fn free_bytes(dir: &Path) -> Option<u64> {
    let out = Command::new("df").arg("-Pk").arg(dir).output().ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8(out.stdout).ok()?;
    // Device and mount names may hold spaces: "Available" precedes the "Capacity" column.
    let fields: Vec<&str> = text.lines().nth(1)?.split_whitespace().collect();
    let capacity = fields.iter().position(|f| f.ends_with('%'))?;
    let kib: u64 = fields.get(capacity.checked_sub(1)?)?.parse().ok()?;
    Some(kib * 1024)
}

/// Refuses a download that cannot fit on its volume, before anything is written.
fn check_space(repo: &str, needed: u64, free: Option<u64>) -> Result<()> {
    match free {
        Some(free) if needed > free => Err(Error::Io(format!(
            "{repo}: needs {:.2} GB but {:.2} GB are free; free space or choose another store",
            needed as f64 / 1e9,
            free as f64 / 1e9
        ))),
        _ => Ok(()),
    }
}

/// Checks the size and the SHA-256 (LFS files) or git blob id (other files) of a
/// downloaded file; a mismatching file is removed.
fn verify(path: &Path, entry: &Entry) -> Result<()> {
    let len = fs::metadata(path).map_err(io_err(path))?.len();
    if len != entry.size {
        return Err(Error::Io(format!(
            "{}: {len} bytes, expected {}",
            entry.name, entry.size
        )));
    }
    let (kind, want, got) = if let Some(want) = &entry.sha256 {
        ("SHA-256", want, hash_file(path, Sha256::new())?)
    } else if let Some(want) = &entry.git_blob {
        let mut hasher = sha1::Sha1::new();
        hasher.update(format!("blob {len}\0").as_bytes());
        ("git blob id", want, hash_file(path, hasher)?)
    } else {
        return Ok(());
    };
    if !got.eq_ignore_ascii_case(want) {
        let _ = fs::remove_file(path);
        return Err(Error::Io(format!(
            "{}: {kind} {got} does not match the Hub's {want}; the download was removed",
            entry.name
        )));
    }
    Ok(())
}

fn read_state(path: &Path, n: usize) -> Vec<u64> {
    let mut state = vec![0; n];
    if let Ok(text) = fs::read_to_string(path) {
        let values: Vec<u64> = text.lines().filter_map(|l| l.trim().parse().ok()).collect();
        if values.len() == n {
            state = values;
        }
    }
    state
}

/// A temporary name beside `path`, unique to this process and call, so that concurrent
/// downloads never remove each other's files before their atomic rename.
fn temp_beside(path: &Path) -> PathBuf {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let n = NEXT.fetch_add(1, Ordering::Relaxed);
    let mut name = path.file_name().unwrap_or_default().to_os_string();
    name.push(format!(".{}-{n}.tmp", std::process::id()));
    path.with_file_name(name)
}

fn write_atomic(path: &Path, bytes: &[u8]) -> Result<()> {
    let tmp = temp_beside(path);
    fs::write(&tmp, bytes).map_err(io_err(&tmp))?;
    fs::rename(&tmp, path).map_err(io_err(path))
}

/// Writes one range of a file with positioned writes, counting progress.
struct RangeWriter<'a> {
    file: &'a File,
    pos: u64,
    got: &'a AtomicU64,
    done: &'a AtomicU64,
    since_save: u64,
    save: &'a (dyn Fn() + Sync),
    report: &'a (dyn Fn() + Sync),
}

impl Write for RangeWriter<'_> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.file.write_all_at(buf, self.pos)?;
        let n = buf.len() as u64;
        self.pos += n;
        self.got.fetch_add(n, Ordering::Relaxed);
        let before = self.done.fetch_add(n, Ordering::Relaxed);
        if (before >> 20) != ((before + n) >> 20) {
            (self.report)();
        }
        self.since_save += n;
        if self.since_save >= CHECKPOINT_BYTES {
            self.since_save = 0;
            (self.save)();
        }
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Serves files from memory, with ranges; counts requests.
    struct Fake {
        files: Vec<(String, Vec<u8>)>,
        requests: AtomicU64,
    }

    impl Transport for Fake {
        fn fetch(&self, request: &Request<'_>, out: &mut dyn Write) -> io::Result<()> {
            self.requests.fetch_add(1, Ordering::Relaxed);
            for (suffix, body) in &self.files {
                if request.url.contains(suffix.as_str()) {
                    let r = request.range.clone().unwrap_or(0..body.len() as u64);
                    return out.write_all(&body[r.start as usize..r.end as usize]);
                }
            }
            Err(io::Error::other(format!("404 {}", request.url)))
        }
    }

    fn sha(bytes: &[u8]) -> String {
        Sha256::digest(bytes)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect()
    }

    fn git_blob(bytes: &[u8]) -> String {
        let mut h = sha1::Sha1::new();
        h.update(format!("blob {}\0", bytes.len()).as_bytes());
        h.update(bytes);
        h.finalize().iter().map(|b| format!("{b:02x}")).collect()
    }

    #[test]
    fn small_files_are_checked_against_their_git_blob_id() {
        assert_eq!(git_blob(b"{}"), "9e26dfeeb6e641a33dae4961196235bdb965b21b");
        let dir = tempdir("hub-git-blob");
        let mut t = fake(&unaligned_safetensors());
        for (suffix, body) in &mut t.files {
            if suffix == "/config.json" {
                *body = b"[]".to_vec();
            }
        }
        let err = download("o/m", &options(&dir, Arc::new(t))).unwrap_err();
        assert!(
            err.to_string().contains("config.json: git blob id"),
            "{err}"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn hostile_listing_names_never_leave_the_store() {
        for name in [
            "../x.json",
            "a/b.json",
            "/etc/x.json",
            "..",
            "sub/model.safetensors",
            "additional_chat_templates/../x.jinja",
            "additional_chat_templates/.x.jinja",
            "additional_chat_templates/x.json",
        ] {
            assert!(!wanted(name), "{name}");
        }
        // Language models' and Whisper's weights are wanted, other formats are not.
        assert!(wanted("model.safetensors") && wanted("weights.safetensors"));
        assert!(!wanted("weights.npz") && !wanted("other.bin"));
        let dir = tempdir("hub-hostile");
        let listing = format!(
            r#"{{"sha":"{}","siblings":[
            {{"rfilename":"config.json","blobId":"../../../../tmp/nuvec-pwned","size":2}}]}}"#,
            "a".repeat(40)
        );
        let t = Fake {
            files: vec![
                ("/api/models/".into(), listing.into_bytes()),
                ("/config.json".into(), b"{}".to_vec()),
            ],
            requests: AtomicU64::new(0),
        };
        let err = download("o/m", &options(&dir, Arc::new(t))).unwrap_err();
        assert!(err.to_string().contains("no blob id"), "{err}");
        assert!(!Path::new("/tmp/nuvec-pwned").exists());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn tokens_cannot_inject_curl_configuration() {
        assert!(valid_token("hf_AbC123-x_y"));
        for bad in ["", "a\"b", "a\nurl = http://x", "a b", "a\\b"] {
            assert!(!valid_token(bad), "{bad:?}");
        }
        let secret = "hf_x\"\noutput = /tmp/pwned";
        let err = Curl
            .fetch(
                &Request {
                    url: "https://127.0.0.1:9/x",
                    range: None,
                    token: Some(secret),
                },
                &mut Vec::new(),
            )
            .unwrap_err();
        assert!(!err.to_string().contains("hf_x"), "{err}");
    }

    /// Counts the weight bytes it serves; the first weight request can stop half-way.
    struct Flaky {
        inner: Fake,
        cut: AtomicU64,
        served: AtomicU64,
    }

    impl Transport for Flaky {
        fn fetch(&self, request: &Request<'_>, out: &mut dyn Write) -> io::Result<()> {
            if !request.url.contains("/model.safetensors") {
                return self.inner.fetch(request, out);
            }
            let mut body = Vec::new();
            self.inner.fetch(request, &mut body)?;
            let cut = self.cut.swap(0, Ordering::Relaxed) as usize;
            let n = if cut > 0 {
                cut.min(body.len())
            } else {
                body.len()
            };
            out.write_all(&body[..n])?;
            self.served.fetch_add(n as u64, Ordering::Relaxed);
            if cut > 0 {
                return Err(io::Error::other("connection reset"));
            }
            Ok(())
        }
    }

    #[test]
    fn concurrent_and_interrupted_downloads_stay_complete() {
        let weights: Vec<u8> = (0..1_000_000u32).map(|i| (i * 7) as u8).collect();
        let half = weights.len() as u64 / 2;
        // Interrupted half-way, then resumed: the second run fetches only the rest.
        let dir = tempdir("hub-resume");
        let t = Arc::new(Flaky {
            inner: fake(&weights),
            cut: AtomicU64::new(half),
            served: AtomicU64::new(0),
        });
        assert!(download("o/m", &options(&dir, t.clone())).is_err());
        let snap = dir.join("models--o--m/snapshots").join("a".repeat(40));
        assert!(!snap.join("model.safetensors").exists());
        let snap = download("o/m", &options(&dir, t.clone())).unwrap();
        assert_eq!(fs::read(snap.join("model.safetensors")).unwrap(), weights);
        assert_eq!(t.served.load(Ordering::Relaxed), weights.len() as u64);
        let _ = fs::remove_dir_all(&dir);

        // Two downloads at once: one fetches, the other waits on the lock and reuses it.
        let dir = tempdir("hub-concurrent");
        let t = Arc::new(Flaky {
            inner: fake(&weights),
            cut: AtomicU64::new(0),
            served: AtomicU64::new(0),
        });
        let snaps: Vec<PathBuf> = std::thread::scope(|scope| {
            let runs: Vec<_> = (0..2)
                .map(|_| scope.spawn(|| download("o/m", &options(&dir, t.clone())).unwrap()))
                .collect();
            runs.into_iter().map(|r| r.join().unwrap()).collect()
        });
        assert_eq!(snaps[0], snaps[1]);
        assert_eq!(
            fs::read(snaps[0].join("model.safetensors")).unwrap(),
            weights
        );
        assert_eq!(t.served.load(Ordering::Relaxed), weights.len() as u64);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn unsharded_weights_beside_a_stale_index_are_complete() {
        let dir = tempdir("hub-stale-index");
        fs::create_dir_all(&dir).unwrap();
        let index = r#"{"weight_map": {"a": "model-00001-of-00002.safetensors"}}"#;
        fs::write(dir.join("model.safetensors.index.json"), index).unwrap();
        assert!(!weights_present(&dir));
        fs::write(dir.join("model.safetensors"), b"").unwrap();
        assert!(weights_present(&dir));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn refuses_downloads_larger_than_the_free_space() {
        assert!(check_space("o/m", 10, Some(20)).is_ok());
        assert!(check_space("o/m", 10, None).is_ok());
        let err = check_space("o/m", 3_000_000_000, Some(1_000_000_000)).unwrap_err();
        assert!(
            err.to_string()
                .contains("needs 3.00 GB but 1.00 GB are free"),
            "{err}"
        );
        assert!(free_bytes(&std::env::temp_dir()).is_some_and(|b| b > 0));
    }

    fn fake(weights: &[u8]) -> Fake {
        let commit = "a".repeat(40);
        let listing = format!(
            r#"{{"sha":"{commit}","siblings":[
            {{"rfilename":"config.json","blobId":"{g}","size":2}},
            {{"rfilename":"README.md","blobId":"{c}","size":1}},
            {{"rfilename":"model.safetensors","blobId":"{c}","size":{n},"lfs":{{"sha256":"{s}","size":{n}}}}}]}}"#,
            c = "b".repeat(40),
            g = git_blob(b"{}"),
            n = weights.len(),
            s = sha(weights),
        );
        Fake {
            files: vec![
                ("/api/models/".into(), listing.into_bytes()),
                ("/config.json".into(), b"{}".to_vec()),
                ("/model.safetensors".into(), weights.to_vec()),
            ],
            requests: AtomicU64::new(0),
        }
    }

    fn options(dir: &Path, transport: Arc<dyn Transport>) -> Options {
        Options {
            store: Some(Store::HfCache(dir.to_owned())),
            transport: Some(transport),
            connections: 4,
            ..Options::default()
        }
    }

    #[test]
    fn downloads_verifies_and_reuses_the_cache() {
        let dir = tempdir("hub-cache");
        let weights: Vec<u8> = (0..(SPLIT_BYTES as usize + 12345))
            .map(|i| (i * 31) as u8)
            .collect();
        let t = Arc::new(fake(&weights));
        let snap = download("o/m", &options(&dir, t.clone())).unwrap();
        assert_eq!(fs::read(snap.join("model.safetensors")).unwrap(), weights);
        assert_eq!(fs::read(snap.join("config.json")).unwrap(), b"{}");
        assert!(!snap.join("README.md").exists());
        assert!(
            fs::symlink_metadata(snap.join("model.safetensors"))
                .unwrap()
                .is_symlink()
        );
        assert_eq!(
            fs::read_to_string(dir.join("models--o--m/refs/main")).unwrap(),
            "a".repeat(40)
        );
        // listing + config + 4 ranges
        assert_eq!(t.requests.load(Ordering::Relaxed), 6);
        // A second call lists again but fetches nothing.
        let again = download("o/m", &options(&dir, t.clone())).unwrap();
        assert_eq!(again, snap);
        assert_eq!(t.requests.load(Ordering::Relaxed), 7);
        // By commit: no request at all.
        let by_commit = Options {
            revision: "a".repeat(40),
            ..options(&dir, t.clone())
        };
        download("o/m", &by_commit).unwrap();
        assert_eq!(t.requests.load(Ordering::Relaxed), 7);
    }

    #[test]
    fn a_wrong_hash_is_rejected() {
        let dir = tempdir("hub-bad");
        let mut t = fake(b"weights");
        t.files[2].1 = b"WEIGHTS".to_vec();
        let err = download("o/m", &options(&dir, Arc::new(t))).unwrap_err();
        assert!(err.to_string().contains("does not match"), "{err}");
        // The next try starts over.
        let snap = download("o/m", &options(&dir, Arc::new(fake(b"weights")))).unwrap();
        assert_eq!(
            fs::read(snap.join("model.safetensors")).unwrap(),
            b"weights"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_cut_download_of_a_commit_is_not_complete() {
        let dir = tempdir("hub-cut-commit");
        let (weights, template) = (b"weights", b"named");
        let mut whole = fake(weights);
        let listing = String::from_utf8(whole.files[0].1.clone()).unwrap();
        let more = format!(
            r#",{{"rfilename":"additional_chat_templates/tool_use.jinja","blobId":"{}","size":5}}]}}"#,
            git_blob(template)
        );
        whole.files[0].1 = (listing.trim_end_matches("]}").to_owned() + &more).into_bytes();
        let listing = whole.files[0].1.clone();
        // The template cannot be fetched: everything before it is in place.
        let commit = |t: Fake| Options {
            revision: "a".repeat(40),
            ..options(&dir, Arc::new(t))
        };
        let cut = Fake {
            files: whole.files,
            requests: AtomicU64::new(0),
        };
        for _ in 0..2 {
            assert!(download("o/m", &commit(fake_copy(&cut))).is_err());
        }
        let mut whole = fake(weights);
        whole.files[0].1 = listing;
        whole.files.push((
            "/additional_chat_templates/tool_use.jinja".into(),
            template.to_vec(),
        ));
        let snap = download("o/m", &commit(whole)).unwrap();
        let file = snap.join("additional_chat_templates/tool_use.jinja");
        assert_eq!(fs::read(file).unwrap(), template);
        let _ = fs::remove_dir_all(&dir);
    }

    fn fake_copy(t: &Fake) -> Fake {
        Fake {
            files: t.files.clone(),
            requests: AtomicU64::new(0),
        }
    }

    #[test]
    fn revisions_may_be_references_but_not_paths() {
        let dir = tempdir("hub-revision");
        let at = |revision: &str| Options {
            revision: revision.into(),
            ..options(&dir, Arc::new(fake(b"weights")))
        };
        download("o/m", &at("refs/pr/3")).unwrap();
        assert!(dir.join("models--o--m/refs/refs/pr/3").is_file());
        for bad in ["", "..", "/etc", "a/../b", "a//b"] {
            let err = download("o/m", &at(bad)).unwrap_err();
            assert!(err.to_string().contains("not a branch"), "{bad}: {err}");
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn unreachable_hub_falls_back_to_the_cache() {
        let dir = tempdir("hub-fallback");
        download("o/m", &options(&dir, Arc::new(fake(b"w")))).unwrap();
        let down = Fake {
            files: vec![],
            requests: AtomicU64::new(0),
        };
        let snap = download("o/m", &options(&dir, Arc::new(down))).unwrap();
        assert!(snap.join("config.json").is_file());
    }

    struct Denied {
        inner: Fake,
        listing: bool,
    }

    impl Transport for Denied {
        fn fetch(&self, request: &Request<'_>, out: &mut dyn Write) -> io::Result<()> {
            if self.listing || request.url.contains("/resolve/") {
                return Err(io::Error::new(io::ErrorKind::PermissionDenied, "401"));
            }
            self.inner.fetch(request, out)
        }
    }

    #[test]
    fn gated_and_private_models_say_how_to_get_access() {
        let dir = tempdir("hub-gated");
        let run = |listing| {
            let t = Arc::new(Denied {
                inner: fake(b"w"),
                listing,
            });
            download("o/m", &options(&dir, t)).unwrap_err().to_string()
        };
        let gated = run(false);
        assert!(
            gated
                .starts_with("o/m is gated: accept its terms at https://huggingface.co/o/m, then "),
            "{gated}"
        );
        assert!(gated.contains("HF_TOKEN"), "{gated}");
        let private = run(true);
        assert!(
            private.starts_with("o/m: no such model at main, or it is private; check the id"),
            "{private}"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn rejects_bad_ids() {
        for id in ["", "a", "a/b/c", "../x", "a/.b", "a/b c"] {
            assert!(download(id, &Options::default()).is_err(), "{id}");
        }
    }

    /// A safetensors file as mlx-community checkpoints are often laid out: a 2-byte tensor
    /// before a float32 one, so the float32 data is not element aligned.
    fn unaligned_safetensors() -> Vec<u8> {
        let data: Vec<u8> = (0..4096u32)
            .flat_map(|i| (i as f32).to_le_bytes())
            .collect();
        let mut header = format!(
            r#"{{"a":{{"dtype":"BF16","shape":[1],"data_offsets":[0,2]}},"w":{{"dtype":"F32","shape":[4096],"data_offsets":[2,{}]}}}}"#,
            2 + data.len()
        );
        while header.len() % 8 != 0 {
            header.push(' ');
        }
        let mut file = (header.len() as u64).to_le_bytes().to_vec();
        file.extend(header.as_bytes());
        file.extend([0x80, 0x3f]);
        file.extend(&data);
        file
    }

    // SC-006: an aligned store maps the weights instead of copying them.
    #[test]
    fn aligned_store_loads_without_copies() {
        let weights = unaligned_safetensors();
        let dir = tempdir("hub-aligned");
        let original = dir.join("original.safetensors");
        fs::write(&original, &weights).unwrap();
        assert!(nuvec_io::safetensors_footprint(&original).unwrap().copied > 0);
        let aligned = Options {
            store: Some(Store::Aligned(dir.join("store"))),
            ..options(&dir, Arc::new(fake(&weights)))
        };
        let snap = download("o/m", &aligned).unwrap();
        let file = snap.join("model.safetensors");
        let footprint = nuvec_io::safetensors_footprint(&file).unwrap();
        assert_eq!(footprint.copied, 0);
        assert!(footprint.mapped > 0);
        let loaded = nuvec_io::load_safetensors(&file).unwrap();
        assert_eq!(loaded.tensors["w"].to_vec::<f32>().unwrap()[4095], 4095.0);
        let _ = fs::remove_dir_all(&dir);
    }

    fn tempdir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("nuvec-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }
}
