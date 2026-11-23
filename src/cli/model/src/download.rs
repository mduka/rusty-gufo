//! Parallel, resumable downloads of pinned Hugging Face files into the model
//! store's blobs (`src/cli/model/download.cpp`). Each file is resolved once
//! to its CDN location, then fetched as byte ranges over several
//! connections; a file is hashed as soon as its last range lands, while the
//! others keep downloading. Files already in the store or in the Hugging Face
//! cache are not downloaded again.
//!
//! Gufo drives libcurl's multi interface from one thread; here each transfer
//! and each hash runs on a thread of its own over ureq, and the calling
//! thread schedules them and handles their results in the same order of
//! decisions: ranges in file order, retries with backoff, a fresh download
//! after one SHA-256 mismatch.

use std::fmt;
use std::fs;
use std::io::{self, Read as _};
use std::os::unix::fs::FileExt as _;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
use std::time::{Duration, Instant};

use serde_json::{Value, json};
use sha2::{Digest as _, Sha256};
use ureq::Agent;
use ureq::config::RedirectAuthHeaders;
use ureq::tls::{RootCerts, TlsConfig};
use ureq::unversioned::resolver::DefaultResolver;
use ureq::unversioned::transport::time::Duration as NextDuration;
use ureq::unversioned::transport::{
    Buffers, ConnectionDetails, Connector, DefaultConnector, NextTimeout, Transport,
};

use crate::store;
use crate::{Console, Environment, Error, Result};

const MAXIMUM_ATTEMPTS: u32 = 10;
/// The bytes one read of a transfer writes at once.
const READ_BYTES: usize = 1 << 20;
/// libcurl's low-speed abort (`CURLOPT_LOW_SPEED_TIME`): a connection that
/// delivers nothing for this long fails and is retried.
const STALL: Duration = Duration::from_secs(60);

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Item {
    pub repo: String,
    pub revision: String,
    pub path: String,
    pub size: u64,
    pub sha256: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Options {
    /// Parallel connections.
    pub connections: usize,
    /// The bytes of one ranged request.
    pub chunk_bytes: u64,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            connections: 16,
            chunk_bytes: 64 << 20,
        }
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
    environment.path("HF_HOME").or_else(|| {
        environment
            .user_cache_directory()
            .map(|cache| cache.join("huggingface"))
    })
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
    text.lines()
        .next()
        .unwrap_or_default()
        .trim_end_matches(['\r', ' '])
        .to_owned()
}

/// HF_HUB_CACHE, else `$HF_HOME/hub`, else `<user cache>/huggingface/hub`.
pub fn hub_cache(environment: &Environment) -> Option<PathBuf> {
    environment
        .path("HF_HUB_CACHE")
        .or_else(|| hf_home(environment).map(|home| home.join("hub")))
}

/// `path` with each '/'-separated part URL-escaped as `curl_easy_escape`
/// does: every byte but `A-Za-z0-9-._~` as `%XX`.
pub fn escape_path(path: &str) -> String {
    let mut escaped = String::with_capacity(path.len());
    for byte in path.bytes() {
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
            return Err(io::Error::new(
                io::ErrorKind::Interrupted,
                "download aborted",
            ));
        }
        let read = file.read(&mut buffer)?;
        if read == 0 {
            return Ok(hex(&hasher.finalize()));
        }
        hasher.update(&buffer[..read]);
    }
}

/// A transport whose reads and writes give up after [`STALL`] without
/// progress, whatever the request's own deadline: ureq has no low-speed
/// limit, and a download's body has no total deadline.
#[derive(Debug)]
struct Stalling(Box<dyn Transport>);

impl Stalling {
    fn limit(timeout: NextTimeout) -> NextTimeout {
        if *timeout.after > STALL {
            NextTimeout {
                after: NextDuration::Exact(STALL),
                reason: timeout.reason,
            }
        } else {
            timeout
        }
    }
}

impl Transport for Stalling {
    fn buffers(&mut self) -> &mut dyn Buffers {
        self.0.buffers()
    }

    fn transmit_output(
        &mut self,
        amount: usize,
        timeout: NextTimeout,
    ) -> std::result::Result<(), ureq::Error> {
        self.0.transmit_output(amount, Self::limit(timeout))
    }

    fn await_input(&mut self, timeout: NextTimeout) -> std::result::Result<bool, ureq::Error> {
        self.0.await_input(Self::limit(timeout))
    }

    fn is_open(&mut self) -> bool {
        self.0.is_open()
    }

    fn is_tls(&self) -> bool {
        self.0.is_tls()
    }
}

/// Wraps every connection of the default connector in [`Stalling`].
#[derive(Debug)]
struct StallLimit;

impl Connector<Box<dyn Transport>> for StallLimit {
    type Out = Stalling;

    fn connect(
        &self,
        _: &ConnectionDetails,
        chained: Option<Box<dyn Transport>>,
    ) -> std::result::Result<Option<Self::Out>, ureq::Error> {
        Ok(chained.map(Stalling))
    }
}

/// The Hugging Face Hub as `gufo model` reaches it: the endpoint, the token,
/// the Hugging Face cache and an HTTP client.
pub struct Client {
    options: Options,
    endpoint: String,
    token: String,
    hub_cache: Option<PathBuf>,
    agent: Agent,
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
    /// HTTPS only, unless HF_ENDPOINT is plain HTTP (then redirects may be
    /// either); one connection per transfer, up to `options.connections`
    /// kept open. A redirect to another host drops the token, as libcurl
    /// does with a bearer token.
    pub fn new(environment: &Environment, options: Options) -> Self {
        let options = Options {
            connections: options.connections.max(1),
            chunk_bytes: options.chunk_bytes.max(1),
        };
        let connections = options.connections;
        let endpoint = endpoint(environment);
        let config = Agent::config_builder()
            .https_only(!endpoint.starts_with("http://"))
            .http_status_as_error(false)
            .redirect_auth_headers(RedirectAuthHeaders::SameHost)
            .user_agent("gufo-model")
            .timeout_connect(Some(Duration::from_secs(30)))
            .max_idle_connections(connections)
            .max_idle_connections_per_host(connections)
            .tls_config(
                TlsConfig::builder()
                    .root_certs(RootCerts::PlatformVerifier)
                    .build(),
            )
            .build();
        Self {
            options,
            token: token(environment),
            hub_cache: hub_cache(environment),
            agent: Agent::with_parts(
                config,
                DefaultConnector::new().chain(StallLimit),
                DefaultResolver::default(),
            ),
            endpoint,
        }
    }

    pub fn endpoint(&self) -> &str {
        &self.endpoint
    }

    /// A GET with the token, when there is one; ureq drops it on a redirect
    /// to another host.
    fn request(
        &self,
        url: &str,
        authenticate: bool,
    ) -> ureq::RequestBuilder<ureq::typestate::WithoutBody> {
        let request = self.agent.get(url);
        if authenticate && !self.token.is_empty() {
            request.header("Authorization", format!("Bearer {}", self.token))
        } else {
            request
        }
    }

    /// The body of a GET of a Hub `url`, at most `limit` bytes. Fails on a
    /// transfer or HTTP error (`Get`).
    pub fn get(&self, url: &str, limit: u64) -> Result<Vec<u8>> {
        let fail = |reason: String| Error::new(format!("cannot read {url}: {reason}"));
        let response = self
            .request(url, true)
            .config()
            .timeout_global(Some(Duration::from_secs(300)))
            .build()
            .call()
            .map_err(|error| fail(error.to_string()))?;
        let status = response.status().as_u16();
        if status >= 400 {
            return Err(fail(format!("HTTP {status}")));
        }
        let mut body = Vec::new();
        response
            .into_body()
            .into_reader()
            .take(limit.saturating_add(1))
            .read_to_end(&mut body)
            .map_err(|error| fail(error.to_string()))?;
        if body.len() as u64 > limit {
            return Err(fail(format!("more than {limit} bytes")));
        }
        Ok(body)
    }
}

/// `%.2f GB` or `%.1f MB`.
fn bytes(bytes: u64) -> String {
    let value = bytes as f64;
    if value >= 1e9 {
        format!("{:.2} GB", value / 1e9)
    } else {
        format!("{:.1} MB", value / 1e6)
    }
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
}

/// What a transfer or a hash thread reports.
enum Event {
    Resolved {
        job: usize,
        status: u16,
        error: Option<String>,
        /// The Content-Range total.
        total: u64,
        /// Where the redirects led.
        url: String,
    },
    Range {
        job: usize,
        chunk: usize,
        /// The location the request went to.
        url: String,
        status: u16,
        error: Option<String>,
        /// A wrong status, or more bytes than requested.
        rejected: bool,
        /// A failed write of the part file.
        write_error: Option<String>,
        cursor: u64,
    },
    Hashed {
        job: usize,
        digest: std::result::Result<String, String>,
    },
}

/// One ranged GET into the part file, written as it arrives.
struct Range {
    request: ureq::RequestBuilder<ureq::typestate::WithoutBody>,
    job: usize,
    chunk: usize,
    url: String,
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
    abort: Arc<AtomicBool>,
}

/// How a transfer's body ended: a transfer error, too many bytes, or a
/// failed write of the part file.
#[derive(Default)]
struct Received {
    error: Option<String>,
    rejected: bool,
    write_error: Option<String>,
}

impl Range {
    fn run(self) -> Event {
        let Self {
            request,
            job,
            chunk,
            url,
            whole,
            mut sink,
        } = self;
        let request = request.header("Range", format!("bytes={}-{}", sink.cursor, sink.end - 1));
        let mut status = 0;
        let received = match request.call() {
            Err(error) => Received {
                error: Some(error.to_string()),
                ..Received::default()
            },
            Ok(response) => {
                status = response.status().as_u16();
                // A server that ignores the range must not overwrite other
                // ranges.
                let rejected = status < 400 && status != 206 && !(status == 200 && whole);
                if status >= 400 || rejected {
                    Received {
                        rejected,
                        ..Received::default()
                    }
                } else {
                    sink.receive(response.into_body())
                }
            }
        };
        Event::Range {
            job,
            chunk,
            url,
            status,
            error: received.error,
            rejected: received.rejected,
            write_error: received.write_error,
            cursor: sink.cursor,
        }
    }
}

impl Sink {
    fn receive(&mut self, body: ureq::Body) -> Received {
        let mut reader = body.into_reader();
        let mut buffer = vec![0; READ_BYTES];
        loop {
            if self.abort.load(Ordering::Relaxed) {
                return Received {
                    error: Some("download aborted".into()),
                    ..Received::default()
                };
            }
            let read = match reader.read(&mut buffer) {
                Ok(0) => return Received::default(),
                Ok(read) => read,
                Err(error) => {
                    return Received {
                        error: Some(error.to_string()),
                        ..Received::default()
                    };
                }
            };
            if self.cursor + read as u64 > self.end {
                return Received {
                    rejected: true,
                    ..Received::default()
                };
            }
            if let Err(error) = self.file.write_all_at(&buffer[..read], self.cursor) {
                return Received {
                    write_error: Some(error.to_string()),
                    ..Received::default()
                };
            }
            self.cursor += read as u64;
            self.written.fetch_add(read as u64, Ordering::Relaxed);
        }
    }
}

struct Downloader<'a> {
    store: PathBuf,
    options: Options,
    client: &'a Client,
    jobs: Vec<Job>,
    /// Transfers in flight.
    active: usize,
    sender: Sender<Event>,
    events: Receiver<Event>,
    /// Set when the downloader goes: transfers and hashes still running stop
    /// at their next read.
    abort: Arc<AtomicBool>,
    written: Arc<AtomicU64>,
    reused_files: usize,
    reused_bytes: u64,
    total: u64,
    started: Instant,
    reported: Instant,
}

impl Drop for Downloader<'_> {
    fn drop(&mut self) {
        self.abort.store(true, Ordering::Relaxed);
    }
}

fn spawn(name: &str, work: impl FnOnce() + Send + 'static) -> Result<()> {
    std::thread::Builder::new()
        .name(name.into())
        .spawn(work)
        .map(|_| ())
        .map_err(|error| Error::io("cannot start a download thread", &error))
}

fn backoff(attempts: u32) -> Instant {
    Instant::now() + Duration::from_secs(30.min(1u64 << attempts.min(5)))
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
    fn new(store: &Path, client: &'a Client) -> Self {
        let (sender, events) = mpsc::channel();
        let now = Instant::now();
        Self {
            store: store.to_owned(),
            options: client.options,
            client,
            jobs: Vec::new(),
            active: 0,
            sender,
            events,
            abort: Arc::new(AtomicBool::new(false)),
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
        let mut needed = 0;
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
                item: item.clone(),
            });
            let job = self.jobs.len() - 1;
            if self.reuse(job)? {
                continue;
            }
            self.prepare(job, console)?;
            needed += self.jobs[job]
                .chunks
                .iter()
                .map(|chunk| chunk.end - chunk.cursor)
                .sum::<u64>();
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
        let space = rustix::fs::statvfs(self.store.as_path()).map_err(|error| {
            Error::io(
                format!("cannot read the free space of {}", self.store.display()),
                &io::Error::from(error),
            )
        })?;
        let available = space.f_bavail.saturating_mul(space.f_frsize);
        if available < needed {
            return Err(Error::new(format!(
                "downloading needs {}, but {} has {} free",
                bytes(needed),
                self.store.display(),
                bytes(available)
            )));
        }
        self.total = needed;
        self.started = Instant::now();
        self.reported = self.started;
        if needed > 0 {
            console.err(&format!(
                "Downloading {} over {} connections\n",
                bytes(needed),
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
    /// download.
    fn reuse(&mut self, index: usize) -> Result<bool> {
        let Some(hub) = &self.client.hub_cache else {
            return Ok(false);
        };
        let job = &self.jobs[index];
        let (owner, name) = job
            .item
            .repo
            .split_once('/')
            .unwrap_or((&job.item.repo, ""));
        let cached = hub
            .join(format!("models--{owner}--{name}"))
            .join("blobs")
            .join(&job.item.sha256);
        if !fs::metadata(&cached)
            .is_ok_and(|metadata| metadata.is_file() && metadata.len() == job.item.size)
        {
            return Ok(false);
        }
        let _ = fs::remove_file(&job.part);
        let _ = fs::remove_file(&job.progress);
        if fs::hard_link(&cached, &job.part).is_err()
            && store::clone_file(&cached, &job.part).is_err()
            && fs::copy(&cached, &job.part).is_err()
        {
            return Ok(false);
        }
        self.reused_files += 1;
        self.reused_bytes += job.item.size;
        self.start_hash(index)?;
        Ok(true)
    }

    /// Splits the file into ranges and recovers the ones a previous run
    /// wrote.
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
            fs::File::create(&job.part)
                .and_then(|file| file.set_len(size))
                .map_err(|error| {
                    Error::io(format!("cannot create {}", job.part.display()), &error)
                })?;
        } else if job.done > 0 {
            console.err(&format!("Resuming {}\n", job.item.path));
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
        let Ok(state) = serde_json::from_str::<Value>(&text) else {
            return false;
        };
        let number = |key: &str| state.get(key).and_then(Value::as_f64).unwrap_or(0.0);
        if number("size") != job.item.size as f64 || number("chunk") != chunk_bytes as f64 {
            return false;
        }
        for index in state
            .get("done")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
        {
            let Some(chunk) = index
                .as_u64()
                .and_then(|index| usize::try_from(index).ok())
                .and_then(|index| job.chunks.get_mut(index))
            else {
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

    fn start_hash(&mut self, index: usize) -> Result<()> {
        let job = &mut self.jobs[index];
        job.file = None;
        job.hashing = true;
        let part = job.part.clone();
        let sender = self.sender.clone();
        let abort = Arc::clone(&self.abort);
        spawn("gufo-model-hash", move || {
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
        self.prepare(index, console)
    }

    fn start_resolve(&mut self, index: usize) -> Result<()> {
        let job = &mut self.jobs[index];
        job.resolving = true;
        self.active += 1;
        // One byte proves access and gives the size and the CDN location.
        let request = self
            .client
            .request(&job.resolve_url, true)
            .header("Range", "bytes=0-0");
        let sender = self.sender.clone();
        spawn("gufo-model-resolve", move || {
            let event = match request.call() {
                Err(error) => Event::Resolved {
                    job: index,
                    status: 0,
                    error: Some(error.to_string()),
                    total: 0,
                    url: String::new(),
                },
                Ok(response) => {
                    use ureq::ResponseExt as _;
                    let total = response
                        .headers()
                        .get("content-range")
                        .and_then(|value| value.to_str().ok())
                        .and_then(|value| value.rsplit('/').next())
                        .map(|total| {
                            let digits: String = total
                                .trim()
                                .chars()
                                .take_while(char::is_ascii_digit)
                                .collect();
                            digits.parse().unwrap_or(0)
                        })
                        .unwrap_or(0);
                    let url = response.get_uri().to_string();
                    let status = response.status().as_u16();
                    // Read the byte, so the connection can serve again; a
                    // server that ignores the range is cut off.
                    let mut rest = Vec::new();
                    let _ = response
                        .into_body()
                        .into_reader()
                        .take(1 << 16)
                        .read_to_end(&mut rest);
                    Event::Resolved {
                        job: index,
                        status,
                        error: None,
                        total,
                        url,
                    }
                }
            };
            let _ = sender.send(event);
        })
    }

    fn start_range(&mut self, index: usize, chunk: usize) -> Result<()> {
        let job = &mut self.jobs[index];
        let file = match &job.file {
            Some(file) => Arc::clone(file),
            None => {
                let file = fs::OpenOptions::new()
                    .read(true)
                    .write(true)
                    .open(&job.part)
                    .map_err(|error| {
                        Error::io(format!("cannot open {}", job.part.display()), &error)
                    })?;
                let file = Arc::new(file);
                job.file = Some(Arc::clone(&file));
                file
            }
        };
        // A ranged file goes straight to its CDN location, without the
        // token.
        let url = if job.ranged {
            job.url.clone()
        } else {
            job.resolve_url.clone()
        };
        let state = &mut job.chunks[chunk];
        state.active = true;
        job.active += 1;
        self.active += 1;
        let range = Range {
            request: self.client.request(&url, !job.ranged),
            job: index,
            chunk,
            url,
            whole: state.cursor == 0 && state.end == job.item.size,
            sink: Sink {
                file,
                cursor: state.cursor,
                end: state.end,
                written: Arc::clone(&self.written),
                abort: Arc::clone(&self.abort),
            },
        };
        let sender = self.sender.clone();
        spawn("gufo-model-range", move || {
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
            Event::Resolved {
                job: index,
                status,
                error,
                total,
                url,
            } => {
                self.active -= 1;
                let job = &mut self.jobs[index];
                job.resolving = false;
                if error.is_none() && (status == 206 || status == 200) {
                    if status == 206 && total != job.item.size {
                        return Err(Error::new(format!(
                            "{}the file is {total} bytes; the lock says {}",
                            location(&job.item),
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
            Event::Range {
                job: index,
                chunk,
                url,
                status,
                error,
                rejected,
                write_error,
                cursor,
            } => {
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
                let ok = error.is_none() && !rejected;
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
        let interval = if console.terminal() {
            Duration::from_millis(250)
        } else {
            Duration::from_secs(15)
        };
        if !last && now - self.reported < interval {
            return;
        }
        self.reported = now;
        let seconds = (now - self.started).as_secs_f64();
        let done = self.written.load(Ordering::Relaxed);
        let rate = if seconds > 0.0 {
            done as f64 / seconds
        } else {
            0.0
        };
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
    Downloader::new(store, client).run(items, console)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn escapes_like_curl() {
        assert_eq!(
            escape_path("UD-Q4_K_XL/a b~.gguf"),
            "UD-Q4_K_XL/a%20b~.gguf"
        );
        assert_eq!(escape_path("ä/%?#"), "%C3%A4/%25%3F%23");
    }

    #[test]
    fn hub_settings_follow_the_environment() {
        let home = tempfile::tempdir().unwrap();
        let mut environment = Environment::default();
        environment.set("HOME", home.path());
        assert_eq!(endpoint(&environment), "https://huggingface.co");
        assert_eq!(
            hub_cache(&environment).unwrap(),
            home.path().join(".cache/huggingface/hub")
        );
        assert_eq!(token(&environment), "");
        fs::create_dir_all(home.path().join(".cache/huggingface")).unwrap();
        fs::write(
            home.path().join(".cache/huggingface/token"),
            "hf_saved \r\nsecond\n",
        )
        .unwrap();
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
        assert_eq!(
            describe(&item, Some("reset"), 0),
            "owner/repo@0123456789ab w.gguf: reset"
        );
        assert_eq!(
            describe(&item, None, 503),
            "owner/repo@0123456789ab w.gguf: HTTP 503"
        );
    }
}
