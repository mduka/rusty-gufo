//! Parallel, resumable downloads of pinned Hugging Face files into the model
//! store's blobs, and the Hub's settings and reads: Gufo 0.43.0's
//! `src/ext/extension_manager/src/transfer/{download,hub,sha256}.rs` (Gufo
//! #1582, which ported `src/cli/model/download.cpp` to Rust), ported over
//! the [`Environment`] the host is handed instead of the process's. Each
//! file is resolved once to its CDN location, then fetched as byte ranges
//! over several connections; a file is hashed as soon as its last range
//! lands, while the others keep downloading. Files already in the store or in
//! the Hugging Face cache are not downloaded again. Part files are created
//! only once the free space they take was checked, and one a failed call
//! created without a finished range is removed (Gufo #2100).
//!
//! As in Gufo, each transfer runs on a worker thread of its own over
//! `gufo-http-client`, one connection each, and so does each hash; the
//! calling thread schedules them and handles their results: ranges in file
//! order, retries with backoff, a fresh download after one SHA-256 mismatch.
//! A range is written as it arrives (`pwrite`), where Gufo collects 8 MiB
//! before it writes under the part file's lock; the requests, results and
//! messages are Gufo's.

use std::fmt;
use std::fs;
use std::io::{self, Read as _};
use std::os::unix::fs::{FileExt as _, MetadataExt as _};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use gufo_http_client::{Abort, Head, Hooks, Method, Request};
use serde_json::json;
use sha2::{Digest as _, Sha256};

use crate::store;
use crate::{Console, Environment, Error, Result};

const MAXIMUM_ATTEMPTS: u32 = 10;
const CONNECT_TIMEOUT: Duration = Duration::from_secs(30);
/// A transfer that receives fewer than 1024 bytes a second over any 60 s,
/// also while connecting and waiting for the head, fails and is retried.
const LOW_SPEED: (u64, Duration) = (1024 * 60, Duration::from_secs(60));
const MAXIMUM_REDIRECTS: u32 = 30;

/// One file to bring into `<store>/blobs/<sha256>` (`host::Item`).
pub use gufo_extension_manager::host::Item;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Options {
    /// Parallel connections.
    pub connections: usize,
    /// The bytes of one ranged request.
    pub chunk_bytes: u64,
}

impl Default for Options {
    fn default() -> Self {
        Self { connections: 16, chunk_bytes: 64 << 20 }
    }
}

/// HF_ENDPOINT, else https://huggingface.co, without a trailing '/'.
pub fn endpoint(environment: &Environment) -> String {
    let mut endpoint = environment.text("HF_ENDPOINT");
    if endpoint.is_empty() {
        endpoint = "https://huggingface.co".into();
    }
    while endpoint.ends_with('/') {
        endpoint.pop();
    }
    endpoint
}

/// HF_HOME, else `<user cache>/huggingface`.
fn hf_home(environment: &Environment) -> Option<PathBuf> {
    environment
        .path("HF_HOME")
        .or_else(|| environment.user_cache_directory().map(|cache| cache.join("huggingface")))
}

/// HF_TOKEN, else the token `hf auth login` saved; empty when there is none.
pub fn token(environment: &Environment) -> String {
    let token = environment.text("HF_TOKEN");
    if !token.is_empty() {
        return token;
    }
    let Some(home) = hf_home(environment) else {
        return String::new();
    };
    let text = fs::read_to_string(home.join("token")).unwrap_or_default();
    text.lines().next().unwrap_or_default().trim_end_matches(['\r', ' ']).to_owned()
}

/// HF_HUB_CACHE, else `$HF_HOME/hub`, else `<user cache>/huggingface/hub`.
pub fn hub_cache(environment: &Environment) -> Option<PathBuf> {
    environment.path("HF_HUB_CACHE").or_else(|| hf_home(environment).map(|home| home.join("hub")))
}

/// `EscapePath`: RFC 3986 unreserved bytes and '/' stay; the rest become
/// `%XX`.
pub fn escape_path(path: impl AsRef<[u8]>) -> String {
    let path = path.as_ref();
    let mut escaped = String::with_capacity(path.len());
    for &byte in path {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'.' | b'_' | b'~' | b'/') {
            escaped.push(char::from(byte));
        } else {
            escaped.push_str(&format!("%{byte:02X}"));
        }
    }
    escaped
}

/// Lowercase hex of `bytes`.
pub(crate) fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

/// The SHA-256 of a file in lowercase hex; stops early when `abort` is set.
pub fn sha256_file(path: &Path, abort: Option<&AtomicBool>) -> io::Result<String> {
    let mut file = fs::File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buffer = vec![0; 4 << 20];
    loop {
        if abort.is_some_and(|abort| abort.load(Ordering::Relaxed)) {
            return Err(io::Error::new(io::ErrorKind::Interrupted, "download aborted"));
        }
        let read = file.read(&mut buffer)?;
        if read == 0 {
            return Ok(hex(&hasher.finalize()));
        }
        hasher.update(&buffer[..read]);
    }
}

/// The Hugging Face Hub as `gufo model` reaches it: the endpoint, the token,
/// the Hugging Face cache and the options of its transfers.
pub struct Client {
    options: Options,
    endpoint: String,
    token: String,
    hub_cache: Option<PathBuf>,
}

impl fmt::Debug for Client {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Client")
            .field("endpoint", &self.endpoint)
            .field("hub_cache", &self.hub_cache)
            .finish_non_exhaustive()
    }
}

impl Client {
    pub fn new(environment: &Environment, options: Options) -> Self {
        let options = Options {
            connections: options.connections.max(1),
            chunk_bytes: options.chunk_bytes.max(1),
        };
        Self {
            options,
            endpoint: endpoint(environment),
            token: token(environment),
            hub_cache: hub_cache(environment),
        }
    }

    pub fn endpoint(&self) -> &str {
        &self.endpoint
    }

    /// HTTPS only, unless HF_ENDPOINT is plain HTTP: then redirects may go
    /// between http and https.
    fn https_only(&self) -> bool {
        !self.endpoint.starts_with("http://")
    }

    /// The body of a GET of a Hub `url`, at most `limit` bytes. Fails on a
    /// transfer or HTTP error (`Get`). The client sends the token only while
    /// redirects keep the first request's scheme, host and port.
    pub fn get(&self, url: &str, limit: u64) -> Result<Vec<u8>> {
        let authorization = format!("Bearer {}", self.token);
        let mut headers: Vec<(&[u8], &[u8])> = vec![(b"User-Agent", b"gufo-model")];
        if !self.token.is_empty() {
            headers.push((b"Authorization", authorization.as_bytes()));
        }
        let request = Request {
            method: Method::Get,
            url,
            headers: &headers,
            body: &[],
            connect_timeout: CONNECT_TIMEOUT,
            total_timeout: Some(Duration::from_secs(300)),
            max_body_bytes: limit,
            https_only: self.https_only(),
            direct: false,
            max_redirects: MAXIMUM_REDIRECTS,
            low_speed: None,
        };
        let mut body = Vec::new();
        let mut append = |bytes: &[u8]| {
            body.extend_from_slice(bytes);
            Ok(())
        };
        let hooks = Hooks { head: None, body: &mut append, allow: None, cancelled: None };
        let fail = |reason: &str| Error::new(format!("cannot read {url}: {reason}"));
        let status =
            gufo_http_client::fetch(&request, hooks).map_err(|error| fail(failure(error)))?;
        if status >= 400 {
            return Err(fail(&format!("HTTP {status}")));
        }
        Ok(body)
    }
}

/// The client's name of a failure; a callback that stopped the transfer is
/// "internal_error", as Gufo's C interface reports it.
fn failure(error: gufo_http_client::Error) -> &'static str {
    match error {
        gufo_http_client::Error::Aborted => "internal_error",
        error => error.code().to_str().unwrap_or("internal_error"),
    }
}

/// The total of a `Content-Range` value: what follows its last '/', read
/// as `strtoull` reads it.
fn range_total(value: &[u8]) -> Option<u64> {
    let slash = value.iter().rposition(|&byte| byte == b'/')?;
    let rest = value[slash + 1..].trim_ascii_start();
    let digits = &rest[..rest.iter().position(|byte| !byte.is_ascii_digit()).unwrap_or(rest.len())];
    if digits.is_empty() {
        return Some(0);
    }
    Some(std::str::from_utf8(digits).ok()?.parse().unwrap_or(u64::MAX))
}

/// `%.2f GB` or `%.1f MB`.
fn bytes(bytes: u64) -> String {
    let value = bytes as f64;
    if value >= 1e9 { format!("{:.2} GB", value / 1e9) } else { format!("{:.1} MB", value / 1e6) }
}

struct Chunk {
    begin: u64,
    /// Exclusive.
    end: u64,
    /// The next byte to write.
    cursor: u64,
    done: bool,
    active: bool,
    attempts: u32,
    not_before: Instant,
}

struct Job {
    item: Item,
    part: PathBuf,
    progress: PathBuf,
    resolve_url: String,
    /// The CDN location of a ranged file, once resolved.
    url: String,
    ranged: bool,
    resolving: bool,
    resolve_attempts: u32,
    resolve_not_before: Instant,
    chunks: Vec<Chunk>,
    done: usize,
    active: usize,
    file: Option<Arc<fs::File>>,
    hashing: bool,
    finished: bool,
    verified_once: bool,
    /// The part file starts over: this call creates it at its full size.
    fresh: bool,
}

/// What a transfer or a hash thread reports.
enum Event {
    Resolved {
        job: usize,
        outcome: Outcome,
    },
    Range {
        job: usize,
        chunk: usize,
        /// The location the request went to.
        url: String,
        outcome: Outcome,
        /// A failed write of the part file.
        write_error: Option<String>,
        cursor: u64,
    },
    Hashed {
        job: usize,
        digest: std::result::Result<String, String>,
    },
}

/// One GET of a transfer on its worker thread (`Work`), over a connection
/// of its own.
struct Transfer {
    url: String,
    /// `<first>-<last>` of the Range header.
    range: String,
    /// The bearer token, for a request to the endpoint.
    token: Option<String>,
    https_only: bool,
    /// Set when the downloader goes: the transfer stops within a second.
    abort: Arc<AtomicBool>,
}

/// How a transfer ended.
#[derive(Default)]
struct Outcome {
    /// The transfer completed.
    ok: bool,
    status: u16,
    /// Where the redirects led.
    url: String,
    /// The Content-Range total.
    total: u64,
    /// The client's name of a failure, unless a callback stopped it.
    error: Option<String>,
}

impl Transfer {
    /// Sends the request: `accept` decides from the final status whether its
    /// body is wanted, and `body` takes it.
    fn run(&self, accept: impl Fn(u16) -> bool, body: gufo_http_client::Sink<'_>) -> Outcome {
        let range = format!("bytes={}", self.range);
        let authorization = self.token.as_ref().map(|token| format!("Bearer {token}"));
        let mut headers: Vec<(&[u8], &[u8])> =
            vec![(b"User-Agent", b"gufo-model"), (b"Range", range.as_bytes())];
        if let Some(authorization) = &authorization {
            headers.push((b"Authorization", authorization.as_bytes()));
        }
        let request = Request {
            method: Method::Get,
            url: &self.url,
            headers: &headers,
            body: &[],
            connect_timeout: CONNECT_TIMEOUT,
            total_timeout: None,
            // The body's sink checks the range.
            max_body_bytes: u64::MAX,
            https_only: self.https_only,
            direct: false,
            max_redirects: MAXIMUM_REDIRECTS,
            low_speed: Some(LOW_SPEED),
        };
        let mut outcome = Outcome::default();
        let mut head = |head: &Head| {
            outcome.status = head.status;
            outcome.url = head.url.to_owned();
            for value in head.headers.get_all("content-range") {
                if let Some(total) = range_total(value.as_bytes()) {
                    outcome.total = total;
                }
            }
            if accept(head.status) { Ok(()) } else { Err(Abort) }
        };
        let cancelled = || self.abort.load(Ordering::Relaxed);
        let hooks = Hooks { head: Some(&mut head), body, allow: None, cancelled: Some(&cancelled) };
        match gufo_http_client::fetch(&request, hooks) {
            Ok(_) => outcome.ok = true,
            Err(gufo_http_client::Error::Aborted) => {}
            Err(error) => outcome.error = Some(failure(error).to_owned()),
        }
        outcome
    }
}

/// One ranged GET into the part file, written as it arrives.
struct Range {
    transfer: Transfer,
    job: usize,
    chunk: usize,
    /// The request covers the whole file: a server that ignores the range
    /// may answer 200.
    whole: bool,
    sink: Sink,
}

/// Where a range's bytes go.
struct Sink {
    file: Arc<fs::File>,
    /// The next byte to write.
    cursor: u64,
    /// Exclusive.
    end: u64,
    written: Arc<AtomicU64>,
    write_error: Option<String>,
}

impl Range {
    fn run(self) -> Event {
        let Self { transfer, job, chunk, whole, mut sink } = self;
        // A server that ignores the range must not overwrite other ranges.
        let accept = |status| status == 206 || (status == 200 && whole);
        let outcome = transfer.run(accept, &mut |bytes| sink.receive(bytes));
        Event::Range {
            job,
            chunk,
            url: transfer.url,
            outcome,
            write_error: sink.write_error,
            cursor: sink.cursor,
        }
    }
}

impl Sink {
    /// Writes `bytes` at the cursor; more bytes than the range holds, or a
    /// failed write, stop the transfer.
    fn receive(&mut self, bytes: &[u8]) -> std::result::Result<(), Abort> {
        if self.cursor + bytes.len() as u64 > self.end {
            return Err(Abort);
        }
        if let Err(error) = self.file.write_all_at(bytes, self.cursor) {
            self.write_error = Some(error.to_string());
            return Err(Abort);
        }
        self.cursor += bytes.len() as u64;
        self.written.fetch_add(bytes.len() as u64, Ordering::Relaxed);
        Ok(())
    }
}

struct Downloader<'a> {
    store: PathBuf,
    options: Options,
    client: &'a Client,
    /// The free space of the store's file system ([`available_space`] but
    /// in tests; `Disk::available_space`).
    space: &'a mut dyn FnMut(&Path) -> Result<u64>,
    jobs: Vec<Job>,
    /// Transfers in flight.
    active: usize,
    sender: Sender<Event>,
    events: Receiver<Event>,
    /// Set when the downloader goes: transfers stop within a second, hashes
    /// at their next read.
    abort: Arc<AtomicBool>,
    /// The transfer and hash threads not yet known to have ended.
    threads: Vec<JoinHandle<()>>,
    written: Arc<AtomicU64>,
    reused_files: usize,
    reused_bytes: u64,
    total: u64,
    started: Instant,
    reported: Instant,
}

impl Drop for Downloader<'_> {
    /// Stops and joins every thread (`~Downloader`).
    fn drop(&mut self) {
        self.abort.store(true, Ordering::Relaxed);
        for thread in self.threads.drain(..) {
            let _ = thread.join();
        }
        for job in &mut self.jobs {
            // A part this call created that holds no finished range is only
            // reserved space (all of it on NTFS): the next call would start
            // it over anyway.
            if job.fresh && !job.finished && !job.progress.exists() {
                job.file = None;
                let _ = fs::remove_file(&job.part);
            }
        }
    }
}

fn backoff(attempts: u32) -> Instant {
    Instant::now() + Duration::from_secs(30.min(1u64 << attempts.min(5)))
}

/// The space an unprivileged process may still take on the file system of
/// `store`.
fn available_space(store: &Path) -> Result<u64> {
    let space = rustix::fs::statvfs(store).map_err(|error| {
        Error::io(
            format!("cannot read the free space of {}", store.display()),
            &io::Error::from(error),
        )
    })?;
    Ok(space.f_bavail.saturating_mul(space.f_frsize))
}

/// The bytes of `path` on disk: the blocks the file system allocated (a
/// sparse file holds only the ranges written).
fn allocated(path: &Path) -> u64 {
    fs::metadata(path).map_or(0, |metadata| metadata.blocks().saturating_mul(512))
}

/// The free space a prepared job still takes: its remaining ranges, less
/// what a resumed part file already holds of them.
fn needed_space(job: &Job) -> u64 {
    let remaining = job.chunks.iter().map(|chunk| chunk.end - chunk.cursor).sum::<u64>();
    if job.fresh {
        return remaining;
    }
    remaining.min(job.item.size.saturating_sub(allocated(&job.part)))
}

/// `<repo>@<revision> <path>: `, the start of a download's error.
fn location(item: &Item) -> String {
    let revision = item.revision.get(..12).unwrap_or(&item.revision);
    format!("{}@{revision} {}: ", item.repo, item.path)
}

fn describe(item: &Item, error: Option<&str>, status: u16) -> String {
    let at = location(item);
    match (status, error) {
        (401 | 403, _) => format!(
            "{at}access denied (HTTP {status}). Accept the model's terms on Hugging Face and set HF_TOKEN."
        ),
        (404, _) => format!("{at}not found at the pinned revision (HTTP 404)"),
        (400.., _) => format!("{at}HTTP {status}"),
        (_, Some(error)) => format!("{at}{error}"),
        _ => format!("{at}unexpected response"),
    }
}

impl<'a> Downloader<'a> {
    fn new(
        store: &Path,
        client: &'a Client,
        space: &'a mut dyn FnMut(&Path) -> Result<u64>,
    ) -> Self {
        let (sender, events) = mpsc::channel();
        let now = Instant::now();
        Self {
            store: store.to_owned(),
            options: client.options,
            client,
            space,
            jobs: Vec::new(),
            active: 0,
            sender,
            events,
            abort: Arc::new(AtomicBool::new(false)),
            threads: Vec::new(),
            written: Arc::new(AtomicU64::new(0)),
            reused_files: 0,
            reused_bytes: 0,
            total: 0,
            started: now,
            reported: now,
        }
    }

    fn run(&mut self, items: &[Item], console: &mut Console) -> Result<()> {
        for directory in ["blobs", "downloads"] {
            let path = self.store.join(directory);
            fs::create_dir_all(&path)
                .map_err(|error| Error::io(format!("cannot create {}", path.display()), &error))?;
        }
        let (mut remaining, mut needed) = (0u64, 0u64);
        let mut prepared = Vec::new();
        for item in items {
            if self.present(item) {
                continue;
            }
            let downloads = self.store.join("downloads");
            self.jobs.push(Job {
                part: downloads.join(format!("{}.part", item.sha256)),
                progress: downloads.join(format!("{}.progress", item.sha256)),
                resolve_url: format!(
                    "{}/{}/resolve/{}/{}",
                    self.client.endpoint,
                    item.repo,
                    item.revision,
                    escape_path(&item.path)
                ),
                url: String::new(),
                ranged: false,
                resolving: false,
                resolve_attempts: 0,
                resolve_not_before: Instant::now(),
                chunks: Vec::new(),
                done: 0,
                active: 0,
                file: None,
                hashing: false,
                finished: false,
                verified_once: false,
                fresh: false,
                item: item.clone(),
            });
            let index = self.jobs.len() - 1;
            if self.reuse(index)? {
                continue;
            }
            self.prepare(index, console)?;
            let job = &self.jobs[index];
            remaining += job.chunks.iter().map(|chunk| chunk.end - chunk.cursor).sum::<u64>();
            needed += needed_space(job);
            prepared.push(index);
        }
        if self.jobs.is_empty() {
            return Ok(());
        }
        if self.reused_files > 0 {
            let cache = self.client.hub_cache.clone().unwrap_or_default();
            console.err(&format!(
                "Reusing {} files ({}) from {}\n",
                self.reused_files,
                bytes(self.reused_bytes),
                cache.display()
            ));
        }
        let available = (self.space)(&self.store)?;
        if available < needed {
            return Err(Error::new(format!(
                "downloading needs {}, but {} has {} free",
                bytes(needed),
                self.store.display(),
                bytes(available)
            )));
        }
        for index in prepared {
            self.allocate(index)?;
        }
        self.total = remaining;
        self.started = Instant::now();
        self.reported = self.started;
        if remaining > 0 {
            console.err(&format!(
                "Downloading {} over {} connections\n",
                bytes(remaining),
                self.options.connections
            ));
        }
        self.wait(console)?;
        self.report(true, console);
        Ok(())
    }

    /// Already in the store: blobs are only ever written after verification.
    fn present(&self, item: &Item) -> bool {
        fs::metadata(store::blob_path(&self.store, &item.sha256))
            .is_ok_and(|metadata| metadata.is_file() && metadata.len() == item.size)
    }

    /// Links a matching blob of the Hugging Face cache instead of downloading
    /// it (a reflink where no hard link reaches it, as across btrfs
    /// subvolumes; a copy only where neither can); it is verified like a
    /// download. The candidate is staged beside the part file and replaces
    /// it only once complete, so a reuse that fails keeps a resumable part
    /// and its progress.
    fn reuse(&mut self, index: usize) -> Result<bool> {
        let Some(hub) = &self.client.hub_cache else {
            return Ok(false);
        };
        let job = &self.jobs[index];
        // A repository without a '/' is its own owner and name, as in Gufo.
        let repo = job.item.repo.as_str();
        let (owner, name) = repo.split_once('/').unwrap_or((repo, repo));
        let cached =
            hub.join(format!("models--{owner}--{name}")).join("blobs").join(&job.item.sha256);
        if !fs::metadata(&cached)
            .is_ok_and(|metadata| metadata.is_file() && metadata.len() == job.item.size)
        {
            return Ok(false);
        }
        // A blob may be a symlink into a shared store, often relative: link
        // its target, since a link to the symlink dangles once moved.
        let Ok(cached) = fs::canonicalize(&cached) else {
            return Ok(false);
        };
        // Stage beside the resumable file. Only replace it once the complete
        // cached candidate is available for verification.
        let staged = job.part.with_extension("reuse");
        if let Err(error) = fs::remove_file(&staged)
            && error.kind() != io::ErrorKind::NotFound
        {
            return Ok(false);
        }
        // A copy does not replace what a failed reflink left, as
        // `fs::copy_file` refused to in Gufo.
        if fs::hard_link(&cached, &staged).is_err()
            && store::clone_file(&cached, &staged).is_err()
            && (staged.exists() || fs::copy(&cached, &staged).is_err())
        {
            let _ = fs::remove_file(&staged);
            return Ok(false);
        }
        if fs::rename(&staged, &job.part).is_err() {
            let _ = fs::remove_file(&staged);
            return Ok(false);
        }
        let _ = fs::remove_file(&job.progress);
        self.reused_files += 1;
        self.reused_bytes += job.item.size;
        self.start_hash(index)?;
        Ok(true)
    }

    /// Splits the file into ranges and recovers the ones a previous run
    /// wrote; a part file that cannot resume is removed, for [`allocate`]
    /// to create.
    ///
    /// [`allocate`]: Self::allocate
    fn prepare(&mut self, index: usize, console: &mut Console) -> Result<()> {
        let chunk_bytes = self.options.chunk_bytes;
        let job = &mut self.jobs[index];
        let size = job.item.size;
        job.ranged = size > chunk_bytes;
        let now = Instant::now();
        job.chunks = (0..size.div_ceil(chunk_bytes))
            .map(|i| {
                let begin = i * chunk_bytes;
                Chunk {
                    begin,
                    end: size.min(begin + chunk_bytes),
                    cursor: begin,
                    done: false,
                    active: false,
                    attempts: 0,
                    not_before: now,
                }
            })
            .collect();
        job.done = 0;
        let resumed = fs::metadata(&job.part)
            .is_ok_and(|metadata| metadata.is_file() && metadata.len() == size)
            && job.progress.exists()
            && Self::resume(job, chunk_bytes);
        if !resumed {
            for chunk in &mut job.chunks {
                chunk.done = false;
                chunk.cursor = chunk.begin;
            }
            job.done = 0;
            let _ = fs::remove_file(&job.progress);
            // A new file: the old one may be a hard link into the Hugging
            // Face cache, which must not be truncated.
            let _ = fs::remove_file(&job.part);
        } else if job.done > 0 {
            console.err(&format!("Resuming {}\n", job.item.path));
        }
        job.fresh = !resumed;
        Ok(())
    }

    /// Creates a fresh part file at its full size, which NTFS allocates at
    /// once, so only after the free space was checked.
    fn allocate(&mut self, index: usize) -> Result<()> {
        let job = &self.jobs[index];
        if job.fresh {
            fs::File::create(&job.part).and_then(|file| file.set_len(job.item.size)).map_err(
                |error| Error::io(format!("cannot resize {}", job.part.display()), &error),
            )?;
        }
        if job.chunks.is_empty() || job.done == job.chunks.len() {
            self.start_hash(index)?;
        }
        Ok(())
    }

    /// Marks the ranges a previous run's progress file lists; false when it
    /// was written for another size or range size, or cannot be read.
    fn resume(job: &mut Job, chunk_bytes: u64) -> bool {
        let Ok(text) = fs::read_to_string(&job.progress) else {
            return false;
        };
        let Ok(state) = gufo_core::json::parse_str(&text) else {
            return false;
        };
        if state.member_double("size", 0.0) != job.item.size as f64
            || state.member_double("chunk", 0.0) != chunk_bytes as f64
        {
            return false;
        }
        let done = state.find("done").map_or(&[][..], |done| done.items());
        for index in done {
            let count = job.chunks.len();
            let Some(chunk) = job.chunks.get_mut(index.as_size(count)) else {
                continue;
            };
            if !chunk.done {
                chunk.done = true;
                chunk.cursor = chunk.end;
                job.done += 1;
            }
        }
        true
    }

    fn save_progress(&self, job: &Job) -> Result<()> {
        let done: Vec<usize> = job
            .chunks
            .iter()
            .enumerate()
            .filter(|(_, chunk)| chunk.done)
            .map(|(index, _)| index)
            .collect();
        let state = json!({"size": job.item.size, "chunk": self.options.chunk_bytes, "done": done});
        let mut temporary = job.progress.clone().into_os_string();
        temporary.push(".tmp");
        let temporary = PathBuf::from(temporary);
        fs::write(&temporary, state.to_string())
            .map_err(|error| Error::io(format!("cannot write {}", temporary.display()), &error))?;
        store::rename(&temporary, &job.progress)
    }

    fn spawn(&mut self, name: &str, work: impl FnOnce() + Send + 'static) -> Result<()> {
        self.threads.retain(|thread| !thread.is_finished());
        let thread = std::thread::Builder::new()
            .name(name.into())
            .spawn(work)
            .map_err(|error| Error::io("cannot start a download thread", &error))?;
        self.threads.push(thread);
        Ok(())
    }

    /// A transfer of `range` from `url`, with the token when `authenticate`.
    fn transfer(&self, url: String, range: String, authenticate: bool) -> Transfer {
        let token = &self.client.token;
        Transfer {
            url,
            range,
            token: (authenticate && !token.is_empty()).then(|| token.clone()),
            https_only: self.client.https_only(),
            abort: Arc::clone(&self.abort),
        }
    }

    fn start_hash(&mut self, index: usize) -> Result<()> {
        let job = &mut self.jobs[index];
        job.file = None;
        job.hashing = true;
        let part = job.part.clone();
        let sender = self.sender.clone();
        let abort = Arc::clone(&self.abort);
        self.spawn("gufo-model-hash", move || {
            let digest = sha256_file(&part, Some(&abort)).map_err(|error| error.to_string());
            let _ = sender.send(Event::Hashed { job: index, digest });
        })
    }

    fn finish_hash(
        &mut self,
        index: usize,
        digest: std::result::Result<String, String>,
        console: &mut Console,
    ) -> Result<()> {
        let job = &mut self.jobs[index];
        job.hashing = false;
        let digest = digest
            .map_err(|error| Error::new(format!("cannot read {}: {error}", job.part.display())))?;
        if digest == job.item.sha256 {
            store::rename(&job.part, &store::blob_path(&self.store, &job.item.sha256))?;
            let _ = fs::remove_file(&job.progress);
            job.finished = true;
            return Ok(());
        }
        let _ = fs::remove_file(&job.progress);
        if job.verified_once {
            return Err(Error::new(format!(
                "{}/{}: SHA-256 {digest} does not match {}",
                job.item.repo, job.item.path, job.item.sha256
            )));
        }
        // One fresh download: a resumed or cached copy may have been damaged.
        job.verified_once = true;
        let _ = fs::remove_file(&job.part);
        self.total += job.item.size;
        self.prepare(index, console)?;
        self.allocate(index)
    }

    fn start_resolve(&mut self, index: usize) -> Result<()> {
        let job = &mut self.jobs[index];
        job.resolving = true;
        let url = job.resolve_url.clone();
        self.active += 1;
        // One byte proves access and gives the size and the CDN location;
        // the body is dropped.
        let transfer = self.transfer(url, "0-0".into(), true);
        let sender = self.sender.clone();
        self.spawn("gufo-model-resolve", move || {
            let outcome = transfer.run(|_| true, &mut |_| Ok(()));
            let _ = sender.send(Event::Resolved { job: index, outcome });
        })
    }

    fn start_range(&mut self, index: usize, chunk: usize) -> Result<()> {
        let job = &mut self.jobs[index];
        let file = match &job.file {
            Some(file) => Arc::clone(file),
            None => {
                let file = fs::OpenOptions::new().read(true).write(true).open(&job.part).map_err(
                    |error| Error::io(format!("cannot open {}", job.part.display()), &error),
                )?;
                let file = Arc::new(file);
                job.file = Some(Arc::clone(&file));
                file
            }
        };
        // A ranged file goes straight to its CDN location, without the
        // token.
        let url = if job.ranged { job.url.clone() } else { job.resolve_url.clone() };
        let authenticate = !job.ranged;
        let state = &mut job.chunks[chunk];
        state.active = true;
        let (cursor, end) = (state.cursor, state.end);
        let whole = cursor == 0 && end == job.item.size;
        job.active += 1;
        self.active += 1;
        let range = Range {
            transfer: self.transfer(url, format!("{cursor}-{}", end - 1), authenticate),
            job: index,
            chunk,
            whole,
            sink: Sink { file, cursor, end, written: Arc::clone(&self.written), write_error: None },
        };
        let sender = self.sender.clone();
        self.spawn("gufo-model-range", move || {
            let _ = sender.send(range.run());
        })
    }

    /// Starts work until every connection is busy, in file order so files
    /// complete, and get hashed, one after another.
    fn fill(&mut self) -> Result<()> {
        let now = Instant::now();
        for index in 0..self.jobs.len() {
            if self.active >= self.options.connections {
                return Ok(());
            }
            let job = &self.jobs[index];
            if job.finished || job.hashing || job.done == job.chunks.len() {
                continue;
            }
            if job.ranged && job.url.is_empty() {
                if !job.resolving && now >= job.resolve_not_before {
                    self.start_resolve(index)?;
                }
                continue;
            }
            for chunk in 0..self.jobs[index].chunks.len() {
                if self.active >= self.options.connections {
                    return Ok(());
                }
                let state = &self.jobs[index].chunks[chunk];
                if !state.done && !state.active && now >= state.not_before {
                    self.start_range(index, chunk)?;
                }
            }
        }
        Ok(())
    }

    fn complete(&mut self, event: Event, console: &mut Console) -> Result<()> {
        match event {
            Event::Hashed { job, digest } => self.finish_hash(job, digest, console),
            Event::Resolved { job: index, outcome } => {
                self.active -= 1;
                let job = &mut self.jobs[index];
                job.resolving = false;
                let Outcome { ok, status, url, total, error } = outcome;
                if ok && (status == 206 || status == 200) {
                    if status == 206 && total != job.item.size {
                        return Err(Error::new(format!(
                            "{} is {total} bytes; the lock says {}",
                            describe(&job.item, error.as_deref(), status),
                            job.item.size
                        )));
                    }
                    job.url = url;
                    return Ok(());
                }
                job.resolve_attempts += 1;
                if matches!(status, 401 | 403 | 404) || job.resolve_attempts > MAXIMUM_ATTEMPTS {
                    return Err(Error::new(describe(&job.item, error.as_deref(), status)));
                }
                job.resolve_not_before = backoff(job.resolve_attempts);
                Ok(())
            }
            Event::Range { job: index, chunk, url, outcome, write_error, cursor } => {
                self.active -= 1;
                let job = &mut self.jobs[index];
                job.active -= 1;
                let state = &mut job.chunks[chunk];
                state.active = false;
                state.cursor = cursor;
                if let Some(error) = write_error {
                    return Err(Error::new(format!(
                        "cannot write {}: {error}",
                        job.part.display()
                    )));
                }
                let Outcome { ok, status, error, .. } = outcome;
                if ok && state.cursor == state.end {
                    state.done = true;
                    job.done += 1;
                    let finished = job.done == job.chunks.len() && job.active == 0;
                    self.save_progress(&self.jobs[index])?;
                    if finished {
                        self.start_hash(index)?;
                    }
                    return Ok(());
                }
                if ok && status < 400 {
                    // A short body without an error: retry the remainder.
                } else if job.ranged && matches!(status, 401 | 403 | 410) {
                    // The signed CDN location expired: resolve the file
                    // again, once for all the ranges that went there.
                    if job.url == url {
                        job.resolve_attempts += 1;
                        if job.resolve_attempts > MAXIMUM_ATTEMPTS {
                            return Err(Error::new(describe(&job.item, error.as_deref(), status)));
                        }
                        job.url.clear();
                    }
                } else if matches!(status, 401 | 403 | 404 | 416) {
                    return Err(Error::new(describe(&job.item, error.as_deref(), status)));
                }
                let state = &mut job.chunks[chunk];
                state.attempts += 1;
                if state.attempts > MAXIMUM_ATTEMPTS {
                    return Err(Error::new(describe(&job.item, error.as_deref(), status)));
                }
                state.not_before = backoff(state.attempts);
                Ok(())
            }
        }
    }

    fn report(&mut self, last: bool, console: &mut Console) {
        if self.total == 0 {
            return;
        }
        let now = Instant::now();
        let interval =
            if console.terminal() { Duration::from_millis(250) } else { Duration::from_secs(15) };
        if !last && now - self.reported < interval {
            return;
        }
        self.reported = now;
        let seconds = (now - self.started).as_secs_f64();
        let done = self.written.load(Ordering::Relaxed);
        let rate = if seconds > 0.0 { done as f64 / seconds } else { 0.0 };
        let speed = format!("{:.0} MB/s", rate / 1e6);
        let text = if last {
            format!("Downloaded {} in {seconds:.1} s ({speed})", bytes(done))
        } else {
            let mut text = format!("{} / {}  {speed}", bytes(done), bytes(self.total));
            if rate > 0.0 {
                let left = (self.total.saturating_sub(done) as f64 / rate) as u64;
                text += &format!("  {}m{}s left", left / 60, left % 60);
            }
            text
        };
        if console.terminal() {
            console.err(&format!("\r\x1b[K{text}{}", if last { "\n" } else { "" }));
        } else {
            console.err(&format!("{text}\n"));
        }
    }

    fn wait(&mut self, console: &mut Console) -> Result<()> {
        loop {
            if self.jobs.iter().all(|job| job.finished) {
                return Ok(());
            }
            self.fill()?;
            match self.events.recv_timeout(Duration::from_millis(100)) {
                Ok(event) => {
                    self.complete(event, console)?;
                    while let Ok(event) = self.events.try_recv() {
                        self.complete(event, console)?;
                    }
                }
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => {
                    return Err(Error::new("the download threads stopped"));
                }
            }
            self.report(false, console);
        }
    }
}

/// Brings every item into `<store>/blobs/<sha256>`, keeping partial downloads
/// in `<store>/downloads` for the next call. Fails when an item cannot be
/// fetched or does not match its SHA-256.
pub fn fetch(items: &[Item], store: &Path, client: &Client, console: &mut Console) -> Result<()> {
    Downloader::new(store, client, &mut available_space).run(items, console)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn escapes_like_curl() {
        assert_eq!(escape_path("UD-Q4_K_XL/a b~.gguf"), "UD-Q4_K_XL/a%20b~.gguf");
        assert_eq!(escape_path("ä/%?#"), "%C3%A4/%25%3F%23");
    }

    #[test]
    fn hub_settings_follow_the_environment() {
        let home = tempfile::tempdir().unwrap();
        let mut environment = Environment::default();
        environment.set("HOME", home.path());
        assert_eq!(endpoint(&environment), "https://huggingface.co");
        assert_eq!(hub_cache(&environment).unwrap(), home.path().join(".cache/huggingface/hub"));
        assert_eq!(token(&environment), "");
        fs::create_dir_all(home.path().join(".cache/huggingface")).unwrap();
        fs::write(home.path().join(".cache/huggingface/token"), "hf_saved \r\nsecond\n").unwrap();
        assert_eq!(token(&environment), "hf_saved");
        environment.set("HF_TOKEN", "hf_env");
        environment.set("HF_ENDPOINT", "http://mirror.test//");
        environment.set("HF_HOME", "/hf");
        assert_eq!(token(&environment), "hf_env");
        assert_eq!(endpoint(&environment), "http://mirror.test");
        assert_eq!(hub_cache(&environment).unwrap(), Path::new("/hf/hub"));
        environment.set("HF_HUB_CACHE", "/cache");
        assert_eq!(hub_cache(&environment).unwrap(), Path::new("/cache"));
    }

    #[test]
    fn sizes_and_describe() {
        assert_eq!(bytes(1_500_000), "1.5 MB");
        assert_eq!(bytes(17_659_407_264), "17.66 GB");
        let item = Item {
            repo: "owner/repo".into(),
            revision: "0123456789abcdef0123456789abcdef01234567".into(),
            path: "w.gguf".into(),
            size: 1,
            sha256: String::new(),
        };
        assert_eq!(
            describe(&item, None, 401),
            "owner/repo@0123456789ab w.gguf: access denied (HTTP 401). Accept the model's terms on Hugging Face and set HF_TOKEN."
        );
        assert_eq!(describe(&item, Some("reset"), 0), "owner/repo@0123456789ab w.gguf: reset");
        assert_eq!(describe(&item, None, 503), "owner/repo@0123456789ab w.gguf: HTTP 503");
    }

    #[test]
    fn a_repository_without_owner_reuses_its_own_cache_entry() {
        let root = tempfile::tempdir().unwrap();
        let data = b"cached weights";
        let sha256 = hex(&Sha256::digest(data));
        // `models--<repo>--<repo>`, as Gufo names it.
        let blobs = root.path().join("hub/models--repo--repo/blobs");
        fs::create_dir_all(&blobs).unwrap();
        fs::write(blobs.join(&sha256), data).unwrap();
        let mut environment = Environment::default();
        environment.set("HF_HUB_CACHE", root.path().join("hub"));
        // Nothing listens there: the file must come from the cache.
        environment.set("HF_ENDPOINT", "http://127.0.0.1:9");
        let client = Client::new(&environment, Options::default());
        let item = Item {
            repo: "repo".into(),
            revision: "0123456789abcdef0123456789abcdef01234567".into(),
            path: "w.bin".into(),
            size: data.len() as u64,
            sha256: sha256.clone(),
        };
        let (mut out, mut err) = (Vec::new(), Vec::new());
        let mut console = Console::new(&mut out, &mut err, false);
        let store = root.path().join("store");
        fetch(std::slice::from_ref(&item), &store, &client, &mut console).unwrap();
        assert_eq!(fs::read(store.join("blobs").join(&sha256)).unwrap(), data);
        let reused = String::from_utf8(err).unwrap();
        assert!(reused.starts_with("Reusing 1 files (0.0 MB) from "), "{reused}");
    }

    /// An endpoint that answers 404 to every request.
    fn missing_endpoint() -> String {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        std::thread::spawn(move || {
            for mut stream in listener.incoming().flatten() {
                let mut request = [0u8; 4096];
                let _ = std::io::Read::read(&mut stream, &mut request);
                let _ = std::io::Write::write_all(
                    &mut stream,
                    b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\n\r\n",
                );
            }
        });
        format!("http://{address}")
    }

    #[test]
    fn free_space_is_checked_before_part_files_take_it() {
        let root = tempfile::tempdir().unwrap();
        let mut environment = Environment::default();
        environment.set("HF_ENDPOINT", missing_endpoint());
        environment.set("HF_HUB_CACHE", root.path().join("hub"));
        let (store, mib) = (root.path().join("store"), 1u64 << 20);
        let client = Client::new(&environment, Options { connections: 2, chunk_bytes: mib });
        let item = |name: &str, sha256: char| Item {
            repo: "a/b".into(),
            revision: "main".into(),
            path: name.into(),
            size: 3 * mib,
            sha256: sha256.to_string().repeat(64),
        };
        let items = [item("x", 'a'), item("y", 'b')];
        let downloads = store.join("downloads");
        // A disk that, like NTFS, takes a part file's whole length from its
        // free space.
        let parts = || -> u64 {
            let entries = fs::read_dir(&downloads).unwrap();
            entries.map(|entry| entry.unwrap().metadata().unwrap().len()).sum()
        };
        let fetch = |items: &[Item], capacity: u64| {
            let (mut out, mut err) = (Vec::new(), Vec::new());
            let mut console = Console::new(&mut out, &mut err, false);
            let mut space = |_: &Path| Ok(capacity.saturating_sub(parts()));
            let result = Downloader::new(&store, &client, &mut space).run(items, &mut console);
            result.unwrap_err().to_string()
        };

        // 6 MiB fit in 7: the transfer starts, then fails, and releases the
        // part files it created.
        let failed = fetch(&items, 7 * mib);
        assert!(failed.contains("404"), "{failed}");
        assert_eq!(parts(), 0);
        // 6 MiB do not fit in 5, and nothing was reserved for them.
        let refused = fetch(&items, 5 * mib);
        assert!(refused.starts_with("downloading needs 6.3 MB, but "), "{refused}");
        assert!(refused.ends_with(" has 5.2 MB free"), "{refused}");
        assert_eq!(parts(), 0);
        // A resumed part already holds its remaining ranges, and is kept.
        let part = downloads.join(format!("{}.part", items[0].sha256));
        let progress = downloads.join(format!("{}.progress", items[0].sha256));
        fs::write(&part, vec![0u8; (3 * mib) as usize]).unwrap();
        fs::write(&progress, format!(r#"{{"size":{},"chunk":{mib},"done":[0]}}"#, 3 * mib))
            .unwrap();
        let failed = fetch(&items[..1], 4 * mib);
        assert!(failed.contains("404"), "{failed}");
        assert!(part.exists() && progress.exists());
    }
}
