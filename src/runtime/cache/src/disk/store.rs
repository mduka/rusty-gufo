//! The disk store (`DiskStore` of `src/cache/disk.cpp`): directory ownership,
//! startup discovery, publication, reads, quarantine, retirement and orphan
//! reclamation.
//!
//! Layout under the configured root: `LOCK` (an exclusive `flock` for the
//! store's lifetime) and `v2/{manifests,chunks,private,tmp}`, each file named
//! by its 16-byte ID in hex. A manifest becomes durable only after its
//! dependencies and their directories are synced; retirement removes the
//! manifest durably before any dependency. Startup reads manifests and stats
//! dependencies but reads no payload and reclaims nothing.
//!
//! Locks: the I/O lock (`state`) serializes publication, retirement and
//! reclamation; the index lock guards the entries and is never held across
//! I/O except to stat and read under publication; stats and verification
//! records have short locks of their own.

use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::{self, ErrorKind};
use std::os::fd::{AsFd, OwnedFd};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, TryLockError, Weak};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use crate::checkpoint::CheckpointId;
use crate::error::{Error, Result};
use crate::ledger::{ResourceCategory, ResourceCharge, ResourceLedger};
use crate::memory::Region;
use crate::stop::StopToken;
use crate::types::{ComponentDescriptor, Rows, first_chunk_row};

use super::format::{
    decode_manifest, disk_checksum, disk_file_name, encode_manifest, invalid, parse_name,
    plan_metadata,
};
use super::io::{self as fsio, FileInfo, FileMode, Io, ReadKind};
use super::{
    DiskAvailability, DiskFileId, DiskManifest, DiskPayload, DiskPublicationStats, DiskReadPin,
    DiskReadStats, DiskRetireResult, DiskStagingAccess, DiskStartupStats, DiskUseHistory,
    DiskWriteBuffer, DiskWriteSource, MAX_MANIFEST_BYTES,
};

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

fn nanoseconds(start: Instant) -> u64 {
    start.elapsed().as_nanos() as u64
}

/// Adds the time `f` takes to `cost`.
fn timed<T>(cost: &mut u64, f: impl FnOnce() -> T) -> T {
    let start = Instant::now();
    let result = f();
    *cost += nanoseconds(start);
    result
}

fn io_error(message: &str, error: io::Error) -> Error {
    Error::Runtime(format!("{message}: {error}"))
}

fn checked_add(a: u64, b: u64) -> Result<u64> {
    a.checked_add(b).map_or_else(invalid, Ok)
}

fn checked_multiply(a: u64, b: u64) -> Result<u64> {
    a.checked_mul(b).map_or_else(invalid, Ok)
}

fn charge(ledger: &ResourceLedger, bytes: usize) -> Result<ResourceCharge> {
    ledger.reserve(ResourceCategory::Metadata, bytes)?.convert()
}

/// New payloads are synchronized in batches by concurrent threads.
const PAYLOAD_SYNC_BATCH: usize = 128;
/// An index slot also pays for its entry's shared manifest object: the
/// `DiskManifest` header and the `Arc` counts beside it.
const ENTRY_SLOT_BYTES: usize =
    std::mem::size_of::<Entry>() + std::mem::size_of::<DiskManifest>() + 64;
const PAYLOAD_SYNC_THREADS: usize = 32;

/// The files of one concurrent sync and its first failure.
struct SyncJob {
    io: Io,
    files: Vec<File>,
    next: AtomicUsize,
    failure: Mutex<Option<io::Error>>,
}

impl SyncJob {
    fn work(&self) {
        while let Some(file) = self.files.get(self.next.fetch_add(1, Ordering::Relaxed)) {
            if let Err(error) = self.io.sync(file.as_fd()) {
                lock(&self.failure).get_or_insert(error);
            }
        }
    }
}

/// Synchronizes files on helper threads while the caller continues;
/// [`ConcurrentSync::wait`] helps finish them. File systems commit
/// concurrent synchronizations together, while one at a time each small file
/// waits for its own commit (#1180).
struct ConcurrentSync {
    job: Arc<SyncJob>,
    workers: Vec<JoinHandle<()>>,
    begin: Instant,
}

impl ConcurrentSync {
    fn new(io: &Io, files: Vec<File>, threads: usize) -> Self {
        let begin = Instant::now();
        let threads = threads.min(files.len());
        let job = Arc::new(SyncJob {
            io: io.clone(),
            files,
            next: AtomicUsize::new(0),
            failure: Mutex::new(None),
        });
        let mut workers = Vec::with_capacity(threads);
        for _ in 0..threads {
            let job = job.clone();
            match std::thread::Builder::new()
                .name("cache-disk-sync".into())
                .spawn(move || job.work())
            {
                Ok(worker) => workers.push(worker),
                // `wait` completes the remaining files.
                Err(_) => break,
            }
        }
        Self {
            job,
            workers,
            begin,
        }
    }

    /// Joins the helpers; a helper that panicked leaves its file unsynced.
    fn stop(&mut self) {
        for worker in self.workers.drain(..) {
            if worker.join().is_err() {
                lock(&self.job.failure)
                    .get_or_insert_with(|| io::Error::other("cache sync helper panicked"));
            }
        }
    }

    /// Syncs the remaining files and joins the helpers: the files, the wall
    /// time since the start and the first failure, once every file has been
    /// attempted.
    fn wait(mut self) -> (Arc<SyncJob>, u64, Option<io::Error>) {
        self.job.work();
        self.stop();
        let elapsed = nanoseconds(self.begin);
        let failure = lock(&self.job.failure).take();
        (self.job.clone(), elapsed, failure)
    }
}

impl Drop for ConcurrentSync {
    fn drop(&mut self) {
        self.stop();
    }
}

fn difference(after: &DiskPublicationStats, before: &DiskPublicationStats) -> DiskPublicationStats {
    DiskPublicationStats {
        fsync_calls: after.fsync_calls - before.fsync_calls,
        fsync_ns: after.fsync_ns - before.fsync_ns,
        filesystem_ns: after.filesystem_ns - before.filesystem_ns,
        checksum_ns: after.checksum_ns - before.checksum_ns,
        metadata_lock_ns: after.metadata_lock_ns - before.metadata_lock_ns,
        io_lock_ns: after.io_lock_ns - before.io_lock_ns,
    }
}

/// True if `manifest` names `payload` as a dependency of the given kind.
fn contains(manifest: &DiskManifest, private_file: bool, payload: &DiskPayload) -> bool {
    manifest.components.iter().any(|c| {
        if private_file {
            c.tail.as_ref() == Some(payload) || c.private_state.as_ref() == Some(payload)
        } else {
            c.chunks.contains(payload)
        }
    })
}

/// Every payload a manifest references, with its kind.
fn references(manifest: &DiskManifest) -> impl Iterator<Item = (bool, &DiskPayload)> {
    manifest.components.iter().flat_map(|c| {
        c.chunks.iter().map(|p| (false, p)).chain(
            [&c.tail, &c.private_state]
                .into_iter()
                .flatten()
                .map(|p| (true, p)),
        )
    })
}

fn reference_count(manifest: &DiskManifest) -> usize {
    manifest
        .components
        .iter()
        .map(|c| {
            c.chunks.len() + usize::from(c.tail.is_some()) + usize::from(c.private_state.is_some())
        })
        .sum()
}

/// The geometry a shared file must have in every manifest that names it:
/// lineage, component layout, first row, size, checksum and window.
type Geometry = [u64; 9];

/// Visits each reference with its geometry.
fn each_reference(
    manifest: &DiskManifest,
    visit: &mut dyn FnMut(bool, DiskFileId, Geometry) -> Result<()>,
) -> Result<()> {
    for c in &manifest.components {
        let d = &c.descriptor;
        let mut first = first_chunk_row(d, c.position.valid_rows);
        let geometry = |p: &DiskPayload, first: u64| {
            [
                manifest.lineage.0,
                u64::from(d.id.0),
                u64::from(d.layout_version),
                d.row_bytes as u64,
                d.rows_per_chunk,
                first,
                p.bytes,
                p.checksum,
                d.window_rows,
            ]
        };
        for p in &c.chunks {
            visit(false, p.file, geometry(p, first))?;
            first = checked_add(first, d.rows_per_chunk)?;
        }
        for p in [&c.tail, &c.private_state].into_iter().flatten() {
            visit(true, p.file, geometry(p, first))?;
        }
    }
    Ok(())
}

/// One discovered or published checkpoint of the store, as
/// [`DiskStore::entries`] reports it.
#[derive(Debug, Clone)]
pub struct DurableEntry {
    pub(crate) file: DiskFileId,
    pub(crate) manifest: Arc<DiskManifest>,
    pub(crate) durable: bool,
    pub(crate) payload_verified: bool,
    pub(crate) epoch: u64,
}

impl DurableEntry {
    pub fn file(&self) -> DiskFileId {
        self.file
    }

    pub fn manifest(&self) -> &DiskManifest {
        &self.manifest
    }

    /// Startup attests metadata and dependency sizes only; a streaming
    /// restore validates payload checksums before making a destination
    /// executable.
    pub fn durable(&self) -> bool {
        self.durable
    }

    pub fn payload_verified(&self) -> bool {
        self.payload_verified
    }

    pub fn epoch(&self) -> u64 {
        self.epoch
    }
}

/// An indexed checkpoint with its charges.
struct Entry {
    /// Immutable once durable, then shared by descriptions and snapshots,
    /// which also share `metadata`: the manifest is stored and charged once.
    manifest: Arc<DiskManifest>,
    file: DiskFileId,
    durable: bool,
    payload_verified: bool,
    /// False once a dependency was found missing or corrupt.
    available: bool,
    availability: Arc<DiskAvailability>,
    epoch: u64,
    /// Shared by every read pin of this publication; more than one strong
    /// reference blocks retirement.
    pin: Arc<ResourceCharge>,
    metadata: ResourceCharge,
}

/// Admitted immutable metadata without a dependency pin or any RAM payload.
/// Epochs keep an old description from acquiring a replacement publication
/// with the same ID. A description does not keep its store open.
pub struct DiskDescription {
    pub(crate) manifest: Arc<DiskManifest>,
    /// The entry's manifest charge, released after the shared manifest.
    pub(crate) _manifest_metadata: ResourceCharge,
    pub(crate) availability: Arc<DiskAvailability>,
    pub(crate) store: Weak<StoreShared>,
    pub(crate) epoch: u64,
    pub(crate) _metadata: ResourceCharge,
}

impl std::fmt::Debug for DiskDescription {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DiskDescription")
            .field("checkpoint", &self.manifest.checkpoint)
            .field("epoch", &self.epoch)
            .finish_non_exhaustive()
    }
}

impl DiskDescription {
    pub fn manifest(&self) -> &DiskManifest {
        &self.manifest
    }

    pub fn epoch(&self) -> u64 {
        self.epoch
    }

    /// Both descriptions belong to the same store.
    pub fn same_store(&self, other: &DiskDescription) -> bool {
        Weak::ptr_eq(&self.store, &other.store)
    }

    /// Pins this exact publication; an empty pin once it was retired,
    /// replaced or its store closed.
    pub fn pin(&self) -> Result<DiskReadPin> {
        Ok(self
            .store
            .upgrade()
            .map(|store| store.pin(self.manifest.checkpoint, self.epoch))
            .unwrap_or_default())
    }

    /// Quarantine survives physical retirement; ordinary eviction does not
    /// poison a coherent RAM copy bound to this publication.
    pub fn quarantined(&self) -> bool {
        self.availability.quarantined()
    }
}

/// The entry's manifest, shared with its charge, plus a dependency pin,
/// stable across index changes. The store must outlive every read using it.
pub struct DiskSnapshot {
    pub(crate) manifest: Arc<DiskManifest>,
    pub(crate) pin: DiskReadPin,
    pub(crate) store: Weak<StoreShared>,
    pub(crate) _metadata: ResourceCharge,
}

impl DiskSnapshot {
    pub fn manifest(&self) -> &DiskManifest {
        &self.manifest
    }

    pub fn epoch(&self) -> u64 {
        self.pin.epoch
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Area {
    Manifests,
    Chunks,
    Private,
    Temporary,
    /// Advisory use history, one record per manifest file.
    Uses,
}

fn payload_area(private_file: bool) -> Area {
    if private_file {
        Area::Private
    } else {
        Area::Chunks
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct FileIdentity {
    info: FileInfo,
    checksum: u64,
}

struct VerifiedFile {
    identity: FileIdentity,
    _charge: ResourceCharge,
}

/// State under the I/O lock.
#[derive(Default)]
pub(crate) struct IoState {
    publication_stats: DiskPublicationStats,
    /// Durability of an earlier deletion or manifest rename is uncertain:
    /// publication and retirement wait for orphan recovery.
    recovery_required: bool,
    #[cfg(feature = "testing")]
    crash_hook: Option<Box<dyn Fn(super::DiskPublicationStep) + Send + Sync>>,
}

impl IoState {
    #[cfg(feature = "testing")]
    fn step(&self, step: super::DiskPublicationStep) {
        if let Some(hook) = &self.crash_hook {
            hook(step);
        }
    }

    #[cfg(not(feature = "testing"))]
    fn step(&self, _: Step) {}
}

#[cfg(feature = "testing")]
use super::DiskPublicationStep as Step;

/// Publication steps without the testing hook.
#[cfg(not(feature = "testing"))]
#[derive(Clone, Copy)]
enum Step {
    PayloadWritten,
    PayloadSynced,
    PayloadRenamed,
    TemporaryDirectorySynced,
    ChunkDirectorySynced,
    DependenciesSynced,
    ManifestWritten,
    ManifestSynced,
    ManifestRenamed,
    ManifestDirectorySynced,
    FinalTemporaryDirectorySynced,
    Indexed,
}

#[derive(Default)]
struct IndexState {
    entries: Vec<Entry>,
    /// The charge of `entries`' capacity.
    _capacity: ResourceCharge,
    next_epoch: u64,
}

/// State shared by the store facade, its worker, descriptions and snapshots.
pub(crate) struct StoreShared {
    state: Mutex<IoState>,
    index: Mutex<IndexState>,
    stats: Mutex<DiskStartupStats>,
    verified: Mutex<HashMap<(bool, DiskFileId), VerifiedFile>>,
    ledger: ResourceLedger,
    io: Io,
    manifests: OwnedFd,
    chunks: OwnedFd,
    private_files: OwnedFd,
    temporary: OwnedFd,
    uses: OwnedFd,
    _version: OwnedFd,
    /// Held exclusively (`flock`) while the store is open.
    _lock: File,
    _root: OwnedFd,
    budget_bytes: u64,
    _metadata: ResourceCharge,
}

/// Fills one piece (offset, length) through the reader it is given, which
/// copies that many bytes of the file into a destination.
type ReadPiece<'a> =
    dyn FnMut(u64, usize, &mut dyn FnMut(&mut [u8]) -> Result<()>) -> Result<()> + 'a;

/// Linux directory ownership; no payload reads or reclamation at startup.
/// Mutating operations serialize through one I/O lock (including writers),
/// protecting their dependencies from eviction. Pin/open/stats use short
/// locks without waiting for I/O. The budget counts every managed file:
/// referenced, temporary and orphaned. A directory above the budget (after
/// lowering it) still opens; publication refuses until retirement or orphan
/// reclamation brings it back within the budget.
pub struct DiskStore {
    shared: Arc<StoreShared>,
    reclamation: Mutex<Option<JoinHandle<Result<()>>>>,
}

impl std::fmt::Debug for DiskStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DiskStore").finish_non_exhaustive()
    }
}

/// What startup reads from one manifest.
struct Discovered {
    manifest: DiskManifest,
    availability: Arc<DiskAvailability>,
    pin: Arc<ResourceCharge>,
    metadata: ResourceCharge,
}

impl StoreShared {
    fn dir(&self, area: Area) -> &OwnedFd {
        match area {
            Area::Manifests => &self.manifests,
            Area::Chunks => &self.chunks,
            Area::Private => &self.private_files,
            Area::Temporary => &self.temporary,
            Area::Uses => &self.uses,
        }
    }

    fn new_availability(&self) -> Result<Arc<DiskAvailability>> {
        let metadata = charge(&self.ledger, std::mem::size_of::<DiskAvailability>() + 64)?;
        Ok(Arc::new(DiskAvailability {
            _metadata: metadata,
            quarantined: Default::default(),
        }))
    }

    fn verification_cached(&self, key: (bool, DiskFileId), identity: &FileIdentity) -> bool {
        lock(&self.verified)
            .get(&key)
            .is_some_and(|verified| verified.identity == *identity)
    }

    fn remember_verified(&self, key: (bool, DiskFileId), identity: FileIdentity) {
        let mut verified = lock(&self.verified);
        if let Some(existing) = verified.get_mut(&key) {
            existing.identity = identity;
            return;
        }
        // Verification caching is optional; the completed read stays valid.
        if let Ok(charge) = charge(&self.ledger, 256) {
            verified.insert(
                key,
                VerifiedFile {
                    identity,
                    _charge: charge,
                },
            );
        }
    }

    fn forget_verified(&self, key: (bool, DiskFileId)) {
        let removed = lock(&self.verified).remove(&key);
        // The charge returns to the ledger outside the verification lock.
        drop(removed);
    }

    fn sync(&self, st: &mut IoState, fd: &OwnedFd) -> Result<()> {
        let begin = Instant::now();
        let synced = self.io.sync(fd.as_fd());
        st.publication_stats.fsync_calls += 1;
        st.publication_stats.fsync_ns += nanoseconds(begin);
        synced.map_err(|error| io_error("sync cache file/directory", error))
    }

    fn sync_file(&self, st: &mut IoState, file: &File) -> Result<()> {
        let begin = Instant::now();
        let synced = self.io.sync(file.as_fd());
        st.publication_stats.fsync_calls += 1;
        st.publication_stats.fsync_ns += nanoseconds(begin);
        synced.map_err(|error| io_error("sync cache file/directory", error))
    }

    /// Waits for a concurrent sync and records its wall time from the start.
    fn wait_sync(&self, st: &mut IoState, sync: ConcurrentSync) -> Result<Arc<SyncJob>> {
        let (job, elapsed, failure) = sync.wait();
        st.publication_stats.fsync_calls += job.files.len() as u64;
        st.publication_stats.fsync_ns += elapsed;
        match failure {
            Some(error) => Err(io_error("sync cache file/directory", error)),
            None => Ok(job),
        }
    }

    /// Removes a managed file, if present and managed (a regular file with
    /// one link); other entries stay. True when a file was removed.
    fn remove(&self, area: Area, name: &str) -> Result<bool> {
        let info = match fsio::stat_at(self.dir(area), name) {
            Ok(info) => info,
            Err(error) if error.kind() == ErrorKind::NotFound => return Ok(false),
            Err(error) => return Err(io_error("stat cache removal", error)),
        };
        if !info.managed() {
            return Ok(false);
        }
        if matches!(area, Area::Chunks | Area::Private)
            && let Some(id) = parse_name(name.as_bytes())
        {
            self.forget_verified((area == Area::Private, id));
        }
        self.io
            .unlink(self.dir(area), name)
            .map_err(|error| io_error("remove cache file", error))?;
        let mut stats = lock(&self.stats);
        stats.managed_bytes = stats.managed_bytes.saturating_sub(info.size);
        Ok(true)
    }

    fn referenced(&self, area: Area, id: DiskFileId) -> bool {
        let index = lock(&self.index);
        index.entries.iter().any(|entry| match area {
            Area::Manifests | Area::Uses => entry.file == id,
            Area::Chunks => entry
                .manifest
                .components
                .iter()
                .any(|c| c.chunks.iter().any(|p| p.file == id)),
            Area::Private => entry.manifest.components.iter().any(|c| {
                [&c.tail, &c.private_state]
                    .into_iter()
                    .flatten()
                    .any(|p| p.file == id)
            }),
            Area::Temporary => false,
        })
    }

    fn require_recovered(st: &IoState) -> Result<()> {
        if st.recovery_required {
            return Err(Error::Runtime(
                "cache durability outcome uncertain; run orphan recovery before publication or retirement"
                    .into(),
            ));
        }
        Ok(())
    }

    fn scan(&self, area: Area) -> Result<Vec<(Vec<u8>, FileInfo)>> {
        let mut entries =
            fsio::list(self.dir(area)).map_err(|error| io_error("scan cache directory", error))?;
        // Callers expect regular files only.
        entries.retain(|(_, info)| info.regular);
        Ok(entries)
    }

    /// Removes every unreferenced managed file. Manifests go first, durably,
    /// so that a crash never resurrects a manifest with deleted bytes.
    fn reclaim(&self, st: &mut IoState) -> Result<()> {
        // An incomplete cleanup must establish deletion durability before
        // its released capacity can fund another publication.
        st.recovery_required = true;
        for area in [
            Area::Manifests,
            Area::Chunks,
            Area::Private,
            Area::Temporary,
            Area::Uses,
        ] {
            for (name, _) in self.scan(area)? {
                if let Some(id) = parse_name(&name)
                    && !self.referenced(area, id)
                {
                    let _ = self.remove(area, &disk_file_name(id))?;
                }
            }
            self.sync(st, self.dir(area))?;
        }
        // A failed unlink can leave its outcome uncertain. Reconcile the
        // conservative charge with the actual namespace.
        let mut managed = 0u64;
        for area in [
            Area::Manifests,
            Area::Chunks,
            Area::Private,
            Area::Temporary,
            Area::Uses,
        ] {
            for (name, info) in self.scan(area)? {
                if parse_name(&name).is_some() {
                    managed = checked_add(managed, info.size)?;
                }
            }
        }
        lock(&self.stats).managed_bytes = managed;
        st.recovery_required = false;
        Ok(())
    }

    fn rename(&self, st: &mut IoState, target: Area, name: &str) -> Result<()> {
        timed(&mut st.publication_stats.filesystem_ns, || {
            fsio::rename_no_replace(&self.temporary, self.dir(target), name)
        })
        .map_err(|error| io_error("publish cache file", error))
    }

    fn write_file(&self, st: &mut IoState, file: &File, mut bytes: &[u8]) -> Result<()> {
        while !bytes.is_empty() {
            let written = timed(&mut st.publication_stats.filesystem_ns, || {
                self.io.write(file, bytes)
            });
            let n = match written {
                Ok(0) => return Err(io_error("write cache file", ErrorKind::WriteZero.into())),
                Ok(n) => n,
                Err(error) if error.kind() == ErrorKind::Interrupted => continue,
                Err(error) => return Err(io_error("write cache file", error)),
            };
            let mut stats = timed(&mut st.publication_stats.metadata_lock_ns, || {
                lock(&self.stats)
            });
            stats.managed_bytes += n as u64;
            drop(stats);
            bytes = &bytes[n..];
        }
        Ok(())
    }

    fn create(&self, st: &mut IoState, name: &str) -> Result<File> {
        timed(&mut st.publication_stats.filesystem_ns, || {
            fsio::open_at(&self.temporary, name, FileMode::CreateNew)
        })
        .map_err(|error| io_error("create temporary cache file", error))
    }

    fn exists(&self, st: &mut IoState, area: Area, name: &str) -> Result<bool> {
        match timed(&mut st.publication_stats.filesystem_ns, || {
            fsio::stat_at(self.dir(area), name)
        }) {
            Ok(_) => Ok(true),
            Err(error) if error.kind() == ErrorKind::NotFound => Ok(false),
            Err(error) => Err(io_error("stat publication destination", error)),
        }
    }

    /// Marks every entry that names the file unavailable and quarantined.
    fn quarantine(&self, private_file: bool, file: DiskFileId) {
        let mut index = lock(&self.index);
        for entry in &mut index.entries {
            let matches =
                references(&entry.manifest).any(|(kind, p)| kind == private_file && p.file == file);
            if matches {
                entry.available = false;
                entry
                    .availability
                    .quarantined
                    .store(true, std::sync::atomic::Ordering::Release);
            }
        }
    }

    fn dependency_failure<T>(&self, private_file: bool, file: DiskFileId) -> Result<T> {
        self.quarantine(private_file, file);
        Err(Error::DiskDependency { private_file, file })
    }

    /// Verifies an existing dependency against the store's attested length
    /// and checksum, rereading it only when its identity changed since the
    /// store last verified it.
    fn verify(
        &self,
        st: &mut IoState,
        area: Area,
        payload: &DiskPayload,
        staging: &mut [u8],
        access: Option<&DiskStagingAccess<'_>>,
    ) -> Result<()> {
        let private_file = area == Area::Private;
        // Reject a caller's conflicting claim without poisoning existing
        // owners. Only a failure against the attested checksum quarantines.
        {
            let index = lock(&self.index);
            for entry in &index.entries {
                for (kind, existing) in references(&entry.manifest) {
                    if kind == private_file && existing.file == payload.file && existing != payload
                    {
                        return invalid();
                    }
                }
            }
        }
        let opened = timed(&mut st.publication_stats.filesystem_ns, || {
            fsio::open_at(
                self.dir(area),
                &disk_file_name(payload.file),
                FileMode::Read,
            )
        });
        let Ok(file) = opened else {
            return self.dependency_failure(private_file, payload.file);
        };
        let status = timed(&mut st.publication_stats.filesystem_ns, || {
            fsio::stat(&file)
        });
        let info = match status {
            Ok(info) if info.managed() && info.size == payload.bytes => info,
            _ => return self.dependency_failure(private_file, payload.file),
        };
        // Each publication inherits the chunks of earlier checkpoints.
        let key = (private_file, payload.file);
        let identity = FileIdentity {
            info,
            checksum: payload.checksum,
        };
        if self.verification_cached(key, &identity) {
            return Ok(());
        }
        let mut allocated = Vec::new();
        let _charge;
        let staging = if staging.is_empty() {
            _charge = charge(&self.ledger, 65536)?;
            allocated.resize(65536, 0);
            &mut allocated[..]
        } else {
            staging
        };
        let mut remaining = payload.bytes;
        let mut crc = 0;
        while remaining != 0 {
            if let Some(access) = access
                && let Err(error) = (access.acquire)()
            {
                (access.release)();
                return Err(error);
            }
            let piece = remaining.min(staging.len() as u64) as usize;
            let read = timed(&mut st.publication_stats.filesystem_ns, || {
                self.io
                    .read(&file, &mut staging[..piece], ReadKind::Payload)
            });
            let n = match read {
                Err(error) if error.kind() == ErrorKind::Interrupted => {
                    if let Some(access) = access {
                        (access.release)();
                    }
                    continue;
                }
                Ok(n) if n != 0 => n,
                _ => {
                    if let Some(access) = access {
                        (access.release)();
                    }
                    return self.dependency_failure(private_file, payload.file);
                }
            };
            crc = timed(&mut st.publication_stats.checksum_ns, || {
                disk_checksum(&staging[..n], crc)
            });
            if let Some(access) = access {
                (access.release)();
            }
            remaining -= n as u64;
        }
        let after = timed(&mut st.publication_stats.filesystem_ns, || {
            fsio::stat(&file)
        });
        match after {
            Ok(after) if crc == payload.checksum && after.managed() && after == info => {}
            _ => return self.dependency_failure(private_file, payload.file),
        }
        self.remember_verified(key, identity);
        // Verified; drop the pages this reread brought in.
        timed(&mut st.publication_stats.filesystem_ns, || {
            fsio::advise(&file, 0, 0, false)
        });
        Ok(())
    }

    /// Applies startup's reference rules to the publication candidate, the
    /// last entry. Indexed entries were validated against each other, so
    /// only pairs involving the candidate can conflict. The catalog is sized
    /// by the candidate rather than by every reference on disk: charged
    /// while the RAM cache fills its share of the ledger, a full catalog
    /// would refuse every later publication (#1121, #1030).
    fn validate_candidate(&self, entries: &[Entry]) -> Result<()> {
        let Some((candidate, stored)) = entries.split_last() else {
            return Err(Error::Logic("no publication candidate"));
        };
        let candidate = &candidate.manifest;
        let count = reference_count(candidate);
        let _working = charge(
            &self.ledger,
            (count * (std::mem::size_of::<((bool, DiskFileId), Geometry)>() + 64)).max(1),
        )?;
        let mut claims: BTreeMap<(bool, DiskFileId), Geometry> = BTreeMap::new();
        each_reference(candidate, &mut |private_file, file, geometry| match claims
            .get(&(private_file, file))
        {
            None => {
                claims.insert((private_file, file), geometry);
                Ok(())
            }
            Some(existing) if private_file || *existing != geometry => invalid(),
            Some(_) => Ok(()),
        })?;
        for entry in stored {
            let m = &entry.manifest;
            if m.checkpoint == candidate.checkpoint {
                return invalid();
            }
            let compatible = m.compatibility == candidate.compatibility;
            each_reference(m, &mut |private_file, file, geometry| match claims
                .get(&(private_file, file))
            {
                Some(claim) if private_file || !compatible || *claim != geometry => invalid(),
                _ => Ok(()),
            })?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn publish(
        &self,
        st: &mut IoState,
        file: DiskFileId,
        m: &DiskManifest,
        buffers: &[DiskWriteBuffer<'_>],
        sources: &mut [DiskWriteSource<'_>],
        staging: &mut [u8],
        access: Option<&DiskStagingAccess<'_>>,
    ) -> Result<()> {
        Self::require_recovered(st)?;
        // Admission covers encoding, validation and the dependency map before
        // allocating them. Host buffers remain caller-owned.
        let mut estimate = checked_add(
            128,
            checked_add(
                m.input.len() as u64,
                checked_multiply(m.tokens.len() as u64, 4)?,
            )?,
        )?;
        for c in &m.components {
            estimate = checked_add(
                estimate,
                checked_add(128, checked_multiply(c.chunks.len() as u64, 32)?)?,
            )?;
        }
        let refs = reference_count(m) as u64;
        let _working = charge(
            &self.ledger,
            checked_add(checked_multiply(estimate, 2)?, checked_multiply(refs, 256)?)? as usize,
        )?;
        let mut bytes = encode_manifest(m)?;
        let plan = plan_metadata(&bytes)?;
        let mut retained = self
            .ledger
            .reserve(ResourceCategory::Metadata, plan.retained)?;
        let candidate_manifest = decode_manifest(&bytes)?;
        let availability = self.new_availability()?;
        let pin = Arc::new(charge(&self.ledger, std::mem::size_of::<ResourceCharge>())?);
        let metadata = retained.convert()?;
        let mut candidate = Some(Entry {
            manifest: Arc::new(candidate_manifest),
            file,
            durable: false,
            payload_verified: false,
            available: true,
            availability,
            epoch: 0,
            pin,
            metadata,
        });
        let name = disk_file_name(file);
        if self.exists(st, Area::Manifests, &name)? || self.exists(st, Area::Temporary, &name)? {
            return invalid();
        }
        let mut dependencies: BTreeMap<(bool, DiskFileId), DiskPayload> = BTreeMap::new();
        for (private_file, p) in references(m) {
            dependencies.entry((private_file, p.file)).or_insert(*p);
        }
        // Reject surplus or duplicate buffers; a reused chunk may come with a
        // buffer, but its existing immutable file is still verified.
        for (i, b) in buffers.iter().enumerate() {
            match dependencies.get(&(b.private_file, b.file)) {
                Some(p)
                    if b.bytes.len() as u64 == p.bytes
                        && disk_checksum(b.bytes, 0) == p.checksum => {}
                _ => return invalid(),
            }
            if buffers[..i]
                .iter()
                .any(|other| other.file == b.file && other.private_file == b.private_file)
            {
                return invalid();
            }
        }
        for i in 0..sources.len() {
            let source = &sources[i];
            match dependencies.get(&(source.private_file, source.file)) {
                Some(p)
                    if source.bytes == p.bytes
                        && source.alignment != 0
                        && staging.len() >= source.alignment
                        && source.bytes.is_multiple_of(source.alignment as u64) => {}
                _ => return invalid(),
            }
            if sources[..i]
                .iter()
                .any(|other| other.file == source.file && other.private_file == source.private_file)
            {
                return invalid();
            }
        }
        // Most writes fit even if every payload were new. Inspect stored
        // ownership only when that upper bound exceeds the remaining
        // capacity.
        let managed = lock(&self.stats).managed_bytes;
        let mut remaining = self.budget_bytes.saturating_sub(managed);
        let mut check_capacity = bytes.len() as u64 > remaining;
        if !check_capacity {
            remaining -= bytes.len() as u64;
            for payload in dependencies.values() {
                if payload.bytes > remaining {
                    check_capacity = true;
                    break;
                }
                remaining -= payload.bytes;
            }
        }
        if check_capacity {
            let mut required = bytes.len() as u64;
            for (&(private_file, _), payload) in &dependencies {
                if !self.referenced(payload_area(private_file), payload.file) {
                    required = checked_add(required, payload.bytes)?;
                }
            }
            // Eviction can retry this publication many times. Refuse it
            // before reading and checksumming the shared prefix each time.
            if managed > self.budget_bytes || required > self.budget_bytes - managed {
                return Err(Error::DiskExhausted);
            }
        }
        let mut additional = bytes.len() as u64;
        let keys: Vec<(bool, DiskFileId)> = dependencies.keys().copied().collect();
        for key in &keys {
            let (private_file, id) = *key;
            let area = payload_area(private_file);
            let streamed = sources
                .iter()
                .any(|s| s.private_file == private_file && s.file == id);
            if self.referenced(area, id) {
                let mut p = dependencies[key];
                // Streamed captures do not hash immutable sources up front. A
                // queued continuation may reuse a chunk an earlier job
                // published: resolve its checksum from the store's
                // attestation, then verify the file against it.
                if p.checksum == 0 && streamed {
                    {
                        let index = lock(&self.index);
                        for entry in &index.entries {
                            for (kind, existing) in references(&entry.manifest) {
                                if kind != private_file || existing.file != id {
                                    continue;
                                }
                                if existing.bytes != p.bytes {
                                    return invalid();
                                }
                                p.checksum = existing.checksum;
                            }
                        }
                    }
                    if let Some(candidate) = candidate.as_mut() {
                        set_checksum(
                            Arc::make_mut(&mut candidate.manifest),
                            private_file,
                            id,
                            p.checksum,
                        );
                    }
                    dependencies.insert(*key, p);
                }
                self.verify(st, area, &p, staging, access)?;
                continue;
            }
            let payload_name = disk_file_name(id);
            if self.exists(st, area, &payload_name)?
                || self.exists(st, Area::Temporary, &payload_name)?
            {
                return invalid();
            }
            if id == file {
                // The temporary namespace is shared.
                return invalid();
            }
            let buffered = buffers
                .iter()
                .any(|b| b.private_file == private_file && b.file == id);
            if !buffered && !streamed {
                return invalid();
            }
            additional = checked_add(additional, dependencies[key].bytes)?;
        }
        // A directory opened above its budget admits nothing until
        // retirement or reclamation brings it back within the budget.
        let managed = lock(&self.stats).managed_bytes;
        if managed > self.budget_bytes || additional > self.budget_bytes - managed {
            return Err(Error::DiskExhausted);
        }
        let mut index = timed(&mut st.publication_stats.metadata_lock_ns, || {
            lock(&self.index)
        });
        for entry in index.entries.iter().filter(|entry| !entry.available) {
            for (private_file, p) in references(&entry.manifest) {
                if dependencies.contains_key(&(private_file, p.file)) {
                    return Err(Error::DiskDependency {
                        private_file,
                        file: p.file,
                    });
                }
            }
        }
        if index.entries.len() == index.entries.capacity() {
            let charge = charge(&self.ledger, (index.entries.len() + 1) * ENTRY_SLOT_BYTES)?;
            index.entries.reserve_exact(1);
            // Release the old allocation while its capacity charge is live.
            index._capacity = charge;
        }
        if index.next_epoch == u64::MAX {
            return Err(Error::Overflow("disk publication epochs exhausted"));
        }
        let mut candidate = candidate
            .take()
            .ok_or(Error::Logic("missing publication candidate"))?;
        candidate.epoch = index.next_epoch;
        index.next_epoch += 1;
        index.entries.push(candidate);
        let mut manifest_attempted = false;
        let written = (|| -> Result<()> {
            self.validate_candidate(&index.entries)?;
            drop(index);
            // The candidate is invisible to pinned snapshots until committed.
            // Reuse comes from filesystem existence after validating claims,
            // never from this candidate.
            // Each payload is renamed into place only after its own sync. A
            // batch syncs on helper threads while the next one is written.
            type Names = Vec<(Area, String)>;
            let mut written: (Vec<File>, Names) = (
                Vec::with_capacity(PAYLOAD_SYNC_BATCH),
                Vec::with_capacity(PAYLOAD_SYNC_BATCH),
            );
            let mut syncing: Option<(ConcurrentSync, Names)> = None;
            let finish_sync =
                |st: &mut IoState, syncing: &mut Option<(ConcurrentSync, Names)>| -> Result<()> {
                    let Some((sync, names)) = syncing.take() else {
                        return Ok(());
                    };
                    let job = self.wait_sync(st, sync)?;
                    for (target, (area, payload_name)) in job.files.iter().zip(&names) {
                        // The payload is durable; drop its clean pages so large
                        // snapshots don't accumulate in the page cache.
                        timed(&mut st.publication_stats.filesystem_ns, || {
                            fsio::advise(target, 0, 0, false)
                        });
                        st.step(Step::PayloadSynced);
                        self.rename(st, *area, payload_name)?;
                        st.step(Step::PayloadRenamed);
                    }
                    Ok(())
                };
            let start_sync = |st: &mut IoState,
                              written: &mut (Vec<File>, Names),
                              syncing: &mut Option<(ConcurrentSync, Names)>|
             -> Result<()> {
                finish_sync(st, syncing)?;
                let (files, names) = std::mem::replace(
                    written,
                    (
                        Vec::with_capacity(PAYLOAD_SYNC_BATCH),
                        Vec::with_capacity(PAYLOAD_SYNC_BATCH),
                    ),
                );
                if !files.is_empty() {
                    let sync = ConcurrentSync::new(&self.io, files, PAYLOAD_SYNC_THREADS);
                    *syncing = Some((sync, names));
                }
                Ok(())
            };
            for key in &keys {
                let (private_file, id) = *key;
                let area = payload_area(private_file);
                let payload_name = disk_file_name(id);
                if self.exists(st, area, &payload_name)? {
                    continue;
                }
                let target = self.create(st, &payload_name)?;
                if let Some(buffer) = buffers
                    .iter()
                    .find(|b| b.private_file == private_file && b.file == id)
                {
                    self.write_file(st, &target, buffer.bytes)?;
                } else {
                    let source = sources
                        .iter_mut()
                        .find(|s| s.private_file == private_file && s.file == id)
                        .ok_or(Error::Logic("missing publication source"))?;
                    let total = dependencies[key].bytes;
                    let piece_bytes = staging.len() / source.alignment * source.alignment;
                    let mut offset = 0u64;
                    let mut crc = 0;
                    while offset < total {
                        if let Some(access) = access
                            && let Err(error) = (access.acquire)()
                        {
                            (access.release)();
                            return Err(error);
                        }
                        let piece = (piece_bytes as u64).min(total - offset) as usize;
                        let result = (|| -> Result<()> {
                            (source.read)(offset, &mut staging[..piece])?;
                            crc = timed(&mut st.publication_stats.checksum_ns, || {
                                disk_checksum(&staging[..piece], crc)
                            });
                            self.write_file(st, &target, &staging[..piece])
                        })();
                        if let Some(access) = access {
                            (access.release)();
                        }
                        result?;
                        offset += piece as u64;
                    }
                    let expected = dependencies[key].checksum;
                    if expected != 0 && expected != crc {
                        return invalid();
                    }
                    if let Some(p) = dependencies.get_mut(key) {
                        p.checksum = crc;
                    }
                    let mut index = lock(&self.index);
                    if let Some(entry) = index.entries.last_mut() {
                        set_checksum(Arc::make_mut(&mut entry.manifest), private_file, id, crc);
                    }
                }
                st.step(Step::PayloadWritten);
                written.0.push(target);
                written.1.push((area, payload_name));
                if written.0.len() == PAYLOAD_SYNC_BATCH {
                    start_sync(st, &mut written, &mut syncing)?;
                }
            }
            start_sync(st, &mut written, &mut syncing)?;
            finish_sync(st, &mut syncing)?;
            self.sync(st, &self.temporary)?;
            st.step(Step::TemporaryDirectorySynced);
            self.sync(st, &self.chunks)?;
            st.step(Step::ChunkDirectorySynced);
            self.sync(st, &self.private_files)?;
            st.step(Step::DependenciesSynced);
            let final_manifest = {
                let index = lock(&self.index);
                let entry = index
                    .entries
                    .last()
                    .ok_or(Error::Logic("missing publication candidate"))?;
                if !entry.available {
                    return Err(Error::Runtime("checkpoint dependency quarantined".into()));
                }
                (!sources.is_empty()).then(|| entry.manifest.clone())
            };
            if let Some(manifest) = final_manifest {
                // Free the provisional encoding before allocating the final.
                drop(std::mem::take(&mut bytes));
                bytes = encode_manifest(&manifest)?;
            }
            let target = self.create(st, &name)?;
            self.write_file(st, &target, &bytes)?;
            st.step(Step::ManifestWritten);
            self.sync_file(st, &target)?;
            st.step(Step::ManifestSynced);
            manifest_attempted = true;
            self.rename(st, Area::Manifests, &name)?;
            st.step(Step::ManifestRenamed);
            self.sync(st, &self.manifests)?;
            st.step(Step::ManifestDirectorySynced);
            self.sync(st, &self.temporary)?;
            st.step(Step::FinalTemporaryDirectorySynced);
            let mut index = lock(&self.index);
            let entry = index
                .entries
                .last_mut()
                .ok_or(Error::Logic("missing publication candidate"))?;
            if !entry.available {
                return Err(Error::Runtime("checkpoint dependency quarantined".into()));
            }
            entry.payload_verified = true;
            entry.durable = true;
            st.step(Step::Indexed);
            Ok(())
        })();
        if let Err(error) = written {
            let mut index = lock(&self.index);
            if manifest_attempted {
                st.recovery_required = true;
            }
            // Conservatively keep every byte as an orphan, including an
            // uncertain manifest rename. Recovery removes manifests durably
            // before payloads.
            index.entries.pop();
            return Err(error);
        }
        Ok(())
    }

    fn read_manifest(
        &self,
        name: &str,
        found: &FileInfo,
        stats: &mut DiskStartupStats,
    ) -> Result<Discovered> {
        if !found.managed() || found.size < 20 || found.size > MAX_MANIFEST_BYTES as u64 {
            return invalid();
        }
        let Ok(file) = fsio::open_at(&self.manifests, name, FileMode::Read) else {
            return invalid();
        };
        match fsio::stat(&file) {
            Ok(info) if info.managed() && info.size == found.size => {}
            _ => return invalid(),
        }
        let _read = charge(&self.ledger, found.size as usize)?;
        let mut bytes = vec![0; found.size as usize];
        let mut offset = 0;
        while offset < bytes.len() {
            match self
                .io
                .read(&file, &mut bytes[offset..], ReadKind::Manifest)
            {
                Err(error) if error.kind() == ErrorKind::Interrupted => continue,
                Ok(n) if n != 0 => {
                    offset += n;
                    stats.manifest_bytes_read += n as u64;
                }
                _ => return invalid(),
            }
        }
        let plan = plan_metadata(&bytes)?;
        let mut retained = self
            .ledger
            .reserve(ResourceCategory::Metadata, plan.retained)?;
        let _validation = if plan.references != 0 {
            Some(charge(
                &self.ledger,
                plan.references
                    * (std::mem::size_of::<DiskFileId>() + 4 * std::mem::size_of::<usize>()),
            )?)
        } else {
            None
        };
        let manifest = decode_manifest(&bytes)?;
        let availability = self.new_availability()?;
        // Decoding reserves exact capacities.
        let mut actual = manifest.input.capacity()
            + manifest.tokens.capacity() * std::mem::size_of::<crate::types::Token>()
            + manifest.components.capacity() * std::mem::size_of::<super::DiskComponent>();
        for c in &manifest.components {
            actual += c.chunks.capacity() * std::mem::size_of::<DiskPayload>();
        }
        if actual != plan.retained {
            return Err(Error::Logic("unexpected disk manifest capacity"));
        }
        let pin = Arc::new(charge(&self.ledger, std::mem::size_of::<ResourceCharge>())?);
        let metadata = retained.convert()?;
        Ok(Discovered {
            manifest,
            availability,
            pin,
            metadata,
        })
    }

    /// Rejects every side of a conflicting claim at startup: shared files
    /// must describe the same immutable lineage, range and layout; private
    /// bytes cannot be aliased; a checkpoint ID has one manifest. Each
    /// distinct dependency is stat'ed once; an owner whose dependency is
    /// missing, of another type or another size is rejected before the
    /// conflict checks, which only complete owners take part in.
    fn validate_references(
        &self,
        entries: &mut Vec<Entry>,
        stats: &mut DiskStartupStats,
    ) -> Result<()> {
        if entries.is_empty() {
            return Ok(());
        }
        /// One distinct dependency: first its filesystem observation, then
        /// its borrowed canonical claim.
        #[derive(Default)]
        struct Claim<'a> {
            manifest: Option<&'a DiskManifest>,
            descriptor: Option<&'a ComponentDescriptor>,
            payload: Option<&'a DiskPayload>,
            first: Rows,
            observed_bytes: u64,
            regular: bool,
            conflict: bool,
        }
        type Key = (bool, DiskFileId);
        let geometry = |c: &Claim<'_>| -> Option<Geometry> {
            let (m, d, p) = (c.manifest?, c.descriptor?, c.payload?);
            Some([
                m.lineage.0,
                u64::from(d.id.0),
                u64::from(d.layout_version),
                d.row_bytes as u64,
                d.rows_per_chunk,
                c.first,
                p.bytes,
                p.checksum,
                d.window_rows,
            ])
        };
        let mut decoded = 0u64;
        for entry in entries.iter() {
            decoded = checked_add(decoded, reference_count(&entry.manifest) as u64)?;
        }
        stats.dependency_references = decoded;
        // One temporary node per distinct dependency, the tree's overhead
        // and the two compact arrays: working capacity, released when
        // recovery ends.
        let _working = charge(
            &self.ledger,
            checked_add(
                checked_add(
                    checked_multiply(
                        decoded,
                        (std::mem::size_of::<Claim<'_>>()
                            + std::mem::size_of::<Key>()
                            + 8 * std::mem::size_of::<usize>()) as u64,
                    )?,
                    checked_multiply(
                        entries.len() as u64,
                        std::mem::size_of::<usize>() as u64 + 1,
                    )?,
                )?,
                2 * 64,
            )? as usize,
        )?;
        let mut rejected = vec![false; entries.len()];
        {
            let mut claims: BTreeMap<Key, Claim<'_>> = BTreeMap::new();
            for (i, entry) in entries.iter().enumerate() {
                for (private_file, p) in references(&entry.manifest) {
                    let observed = match claims.entry((private_file, p.file)) {
                        std::collections::btree_map::Entry::Occupied(slot) => slot.into_mut(),
                        std::collections::btree_map::Entry::Vacant(slot) => {
                            stats.dependency_stats += 1;
                            let mut claim = Claim::default();
                            match fsio::stat_at(
                                self.dir(payload_area(private_file)),
                                &disk_file_name(p.file),
                            ) {
                                Ok(info) => {
                                    claim.regular = info.managed();
                                    claim.observed_bytes = info.size;
                                }
                                // Allocation pressure is not evidence of a
                                // corrupt dependency: abort recovery and
                                // relinquish ownership.
                                Err(error)
                                    if error.raw_os_error()
                                        == Some(rustix::io::Errno::NOMEM.raw_os_error()) =>
                                {
                                    return Err(Error::Alloc);
                                }
                                Err(_) => {}
                            }
                            slot.insert(claim)
                        }
                    };
                    // Each reference is compared with the actual size, so a
                    // bad claim cannot poison later compatible owners.
                    rejected[i] |= !observed.regular || observed.observed_bytes != p.bytes;
                }
            }
            stats.distinct_dependency_files = claims.len() as u64;
            let mut checkpoints: Vec<usize> = Vec::with_capacity(entries.len());
            for (i, entry) in entries.iter().enumerate() {
                if rejected[i] {
                    continue;
                }
                checkpoints.push(i);
                let m = &entry.manifest;
                for c in &m.components {
                    let d = &c.descriptor;
                    let mut first = first_chunk_row(d, c.position.valid_rows);
                    let payloads = c.chunks.iter().map(|p| (false, p)).chain(
                        [&c.tail, &c.private_state]
                            .into_iter()
                            .flatten()
                            .map(|p| (true, p)),
                    );
                    for (private_file, p) in payloads {
                        let current = Claim {
                            manifest: Some(m),
                            descriptor: Some(d),
                            payload: Some(p),
                            first,
                            ..Claim::default()
                        };
                        let previous = claims
                            .get_mut(&(private_file, p.file))
                            .ok_or(Error::Logic("missing dependency observation"))?;
                        match previous.manifest {
                            None => {
                                previous.manifest = current.manifest;
                                previous.descriptor = current.descriptor;
                                previous.payload = current.payload;
                                previous.first = current.first;
                            }
                            Some(owner) => {
                                if private_file
                                    || owner.compatibility != m.compatibility
                                    || geometry(previous) != geometry(&current)
                                {
                                    previous.conflict = true;
                                }
                            }
                        }
                        if !private_file {
                            first = checked_add(first, d.rows_per_chunk)?;
                        }
                    }
                }
            }
            for (i, entry) in entries.iter().enumerate() {
                if rejected[i] {
                    continue;
                }
                rejected[i] = references(&entry.manifest)
                    .any(|(private_file, p)| claims[&(private_file, p.file)].conflict);
            }
            let checkpoint = |i: usize| entries[i].manifest.checkpoint.0;
            checkpoints.sort_by_key(|&i| checkpoint(i));
            for owners in checkpoints.chunk_by(|&a, &b| checkpoint(a) == checkpoint(b)) {
                if owners.len() > 1 {
                    for &i in owners {
                        rejected[i] = true;
                    }
                }
            }
        }
        let mut i = 0;
        entries.retain(|_| {
            let keep = !rejected[i];
            i += 1;
            if !keep {
                stats.rejected_manifests += 1;
            }
            keep
        });
        Ok(())
    }

    fn pin(&self, checkpoint: CheckpointId, epoch: u64) -> DiskReadPin {
        let index = lock(&self.index);
        index
            .entries
            .iter()
            .find(|entry| {
                entry.durable
                    && entry.available
                    && entry.manifest.checkpoint == checkpoint
                    && (epoch == 0 || epoch == entry.epoch)
            })
            .map(|entry| DiskReadPin {
                token: Some(entry.pin.clone()),
                epoch: entry.epoch,
            })
            .unwrap_or_default()
    }

    fn retire(
        &self,
        st: &mut IoState,
        checkpoint: CheckpointId,
        epoch: u64,
    ) -> Result<DiskRetireResult> {
        Self::require_recovered(st)?;
        let retired = {
            let mut index = lock(&self.index);
            let Some(position) = index
                .entries
                .iter()
                .position(|entry| entry.manifest.checkpoint == checkpoint)
            else {
                return Ok(DiskRetireResult::Missing);
            };
            let entry = &index.entries[position];
            if epoch != 0 && entry.epoch != epoch {
                return Ok(DiskRetireResult::Missing);
            }
            if Arc::strong_count(&entry.pin) > 1 {
                return Ok(DiskRetireResult::Pinned);
            }
            // Remove the index claim before unlinking: an I/O error can report
            // an uncertain outcome even when the entry disappeared. Keep
            // dependencies until the manifest-directory barrier succeeds.
            index.entries.remove(position)
        };
        let removed = (|| -> Result<()> {
            self.remove(Area::Manifests, &disk_file_name(retired.file))?;
            self.sync(st, &self.manifests)?;
            for (private_file, p) in references(&retired.manifest) {
                let area = payload_area(private_file);
                if !self.referenced(area, p.file) {
                    self.remove(area, &disk_file_name(p.file))?;
                }
            }
            if self.remove(Area::Uses, &disk_file_name(retired.file))? {
                self.sync(st, &self.uses)?;
            }
            self.sync(st, &self.chunks)?;
            self.sync(st, &self.private_files)
        })();
        if let Err(error) = removed {
            // Checkpoint identity and freed capacity stay uncertain until
            // every deletion crossed its directory durability barrier.
            st.recovery_required = true;
            return Err(error);
        }
        Ok(DiskRetireResult::Retired)
    }
}

/// Sets the checksum of every reference to `file` of the given kind.
fn set_checksum(manifest: &mut DiskManifest, private_file: bool, file: DiskFileId, checksum: u64) {
    for c in &mut manifest.components {
        if private_file {
            for p in [&mut c.tail, &mut c.private_state].into_iter().flatten() {
                if p.file == file {
                    p.checksum = checksum;
                }
            }
        } else {
            for p in &mut c.chunks {
                if p.file == file {
                    p.checksum = checksum;
                }
            }
        }
    }
}

fn sync_startup(io: &Io, fd: &OwnedFd) -> Result<()> {
    io.sync(fd.as_fd())
        .map_err(|error| io_error("sync cache file/directory", error))
}

impl DiskStore {
    /// Opens (creating as needed) the store at `directory` with a budget of
    /// `budget_bytes` managed bytes, taking ownership of the directory.
    pub fn open(ledger: &ResourceLedger, directory: &Path, budget_bytes: u64) -> Result<Self> {
        Self::open_with(ledger, directory, budget_bytes, Io::default())
    }

    /// As [`DiskStore::open`], with injected I/O faults and observations.
    #[cfg(feature = "testing")]
    pub fn open_with_faults(
        ledger: &ResourceLedger,
        directory: &Path,
        budget_bytes: u64,
        faults: Arc<super::io::IoFaults>,
    ) -> Result<Self> {
        Self::open_with(
            ledger,
            directory,
            budget_bytes,
            Io {
                faults: Some(faults),
            },
        )
    }

    fn open_with(
        ledger: &ResourceLedger,
        directory: &Path,
        budget_bytes: u64,
        io: Io,
    ) -> Result<Self> {
        let metadata = charge(ledger, std::mem::size_of::<StoreShared>())?;
        let open_error = |error: io::Error| {
            io_error(
                &format!("open cache directory {}", directory.display()),
                error,
            )
        };
        let root = fsio::open_root(directory).map_err(open_error)?;
        let lock_file = fsio::open_at(&root, "LOCK", FileMode::OpenOrCreate);
        let lock_file = match lock_file {
            Ok(file) if fsio::stat(&file).is_ok_and(|info| info.managed()) => file,
            _ => {
                return Err(Error::Runtime(format!(
                    "invalid cache ownership lock in {}",
                    directory.display()
                )));
            }
        };
        if fsio::try_lock_exclusive(&lock_file).is_err() {
            return Err(Error::Runtime(format!(
                "cache directory ownership unavailable (another process may own it): {}",
                directory.display()
            )));
        }
        let at = |parent: &OwnedFd, name: &str| {
            fsio::directory_at(parent, name)
                .map_err(|error| io_error(&format!("open cache directory {name}"), error))
        };
        let version = at(&root, "v2")?;
        let manifests = at(&version, "manifests")?;
        let chunks = at(&version, "chunks")?;
        let private_files = at(&version, "private")?;
        let temporary = at(&version, "tmp")?;
        let uses = at(&version, "uses")?;
        // Persist the layout, including a newly created root and ancestors,
        // before any checkpoint can rely on these directory entries.
        sync_startup(&io, &version)?;
        sync_startup(&io, &root)?;
        fsio::sync_ancestors(&io, &root)
            .map_err(|error| io_error("sync cache ancestors", error))?;
        let shared = StoreShared {
            state: Mutex::new(IoState::default()),
            index: Mutex::new(IndexState {
                next_epoch: 1,
                ..IndexState::default()
            }),
            stats: Mutex::new(DiskStartupStats::default()),
            verified: Mutex::new(HashMap::new()),
            ledger: ledger.clone(),
            io,
            manifests,
            chunks,
            private_files,
            temporary,
            uses,
            _version: version,
            _lock: lock_file,
            _root: root,
            budget_bytes,
            _metadata: metadata,
        };
        shared.discover()?;
        Ok(Self {
            shared: Arc::new(shared),
            reclamation: Mutex::new(None),
        })
    }

    /// A snapshot of the indexed checkpoints, sorted by manifest file at
    /// startup and in publication order after it.
    pub fn entries(&self) -> Vec<DurableEntry> {
        lock(&self.shared.index)
            .entries
            .iter()
            .map(|entry| DurableEntry {
                file: entry.file,
                manifest: entry.manifest.clone(),
                durable: entry.durable,
                payload_verified: entry.payload_verified,
                epoch: entry.epoch,
            })
            .collect()
    }

    /// The advisory use history of `id`, independently checksummed and
    /// budgeted: invalid or absent history reads as zero.
    pub fn use_history(&self, id: CheckpointId) -> DiskUseHistory {
        let shared = &self.shared;
        let _io = lock(&shared.state);
        let file = {
            let index = lock(&shared.index);
            match index.entries.iter().find(|e| e.manifest.checkpoint == id) {
                Some(entry) => entry.file,
                None => return DiskUseHistory::default(),
            }
        };
        let Ok(mut file) = fsio::open_at(&shared.uses, &disk_file_name(file), FileMode::Read)
        else {
            return DiskUseHistory::default();
        };
        let mut bytes = [0u8; 40];
        let size = match fsio::stat(&file) {
            Ok(info) if info.managed() && (info.size == 16 || info.size == 40) => {
                info.size as usize
            }
            _ => return DiskUseHistory::default(),
        };
        if std::io::Read::read_exact(&mut file, &mut bytes[..size]).is_err() {
            return DiskUseHistory::default();
        }
        let word = |offset: usize| {
            u64::from_le_bytes(bytes[offset..offset + 8].try_into().expect("eight bytes"))
        };
        let payload = size - 8;
        if word(payload) != disk_checksum(&bytes[..payload], id.0) {
            return DiskUseHistory::default();
        }
        if size == 16 {
            return DiskUseHistory {
                last_used: word(0),
                ..DiskUseHistory::default()
            };
        }
        if word(16) > 1 || (word(16) != 0 && word(24) > word(8)) {
            return DiskUseHistory::default();
        }
        DiskUseHistory {
            last_used: word(0),
            admitted_bytes: word(8),
            reused_at: (word(16) != 0).then(|| word(24)),
        }
    }

    pub fn last_use(&self, id: CheckpointId) -> u64 {
        self.use_history(id).last_used
    }

    /// Records a use without waiting for a busy store; false when busy,
    /// recovering, unknown, over budget or on failure, which leaves the
    /// checkpoint and its dependencies unchanged.
    pub fn try_record_use(&self, id: CheckpointId, used: u64) -> bool {
        self.try_record_use_history(
            id,
            &DiskUseHistory {
                last_used: used,
                ..DiskUseHistory::default()
            },
        )
    }

    /// [`DiskStore::try_record_use`] with the whole history.
    pub fn try_record_use_history(&self, id: CheckpointId, history: &DiskUseHistory) -> bool {
        if history
            .reused_at
            .is_some_and(|at| at > history.admitted_bytes)
        {
            return false;
        }
        let shared = &self.shared;
        let mut st = match shared.state.try_lock() {
            Ok(guard) => guard,
            Err(TryLockError::Poisoned(poisoned)) => poisoned.into_inner(),
            Err(TryLockError::WouldBlock) => return false,
        };
        if st.recovery_required {
            return false;
        }
        let file = {
            let index = lock(&shared.index);
            match index
                .entries
                .iter()
                .find(|e| e.durable && e.available && e.manifest.checkpoint == id)
            {
                Some(entry) => entry.file,
                None => return false,
            }
        };
        let name = disk_file_name(file);
        let released = fsio::stat_at(&shared.uses, &name)
            .ok()
            .filter(FileInfo::managed)
            .map_or(0, |info| info.size);
        {
            let stats = lock(&shared.stats);
            let after_removal = stats.managed_bytes - stats.managed_bytes.min(released);
            if after_removal > shared.budget_bytes || shared.budget_bytes - after_removal < 40 {
                return false;
            }
        }
        let mut bytes = [0u8; 40];
        let words = [
            history.last_used,
            history.admitted_bytes,
            u64::from(history.reused_at.is_some()),
            history.reused_at.unwrap_or(0),
        ];
        for (i, word) in words.into_iter().enumerate() {
            bytes[i * 8..i * 8 + 8].copy_from_slice(&word.to_le_bytes());
        }
        let checksum = disk_checksum(&bytes[..32], id.0);
        bytes[32..].copy_from_slice(&checksum.to_le_bytes());
        // Use history is advisory: unlinking the old record before its
        // replacement may lose recency on a crash, never restore
        // eligibility. A partial file stays an orphan that recovery
        // reclaims.
        (|| -> Result<()> {
            shared.remove(Area::Uses, &name)?;
            shared.remove(Area::Temporary, &name)?;
            let target = shared.create(&mut st, &name)?;
            shared.write_file(&mut st, &target, &bytes)?;
            shared.sync_file(&mut st, &target)?;
            shared.rename(&mut st, Area::Uses, &name)?;
            shared.sync(&mut st, &shared.uses)
        })()
        .is_ok()
    }

    /// Initialized, retained manifest storage the RAM ledger holds (inputs,
    /// tokens, components and chunk references of every entry), for the
    /// startup RAM sizing; not an RSS measurement. Excludes spare capacity,
    /// owner and index estimates, temporary validation, payloads and
    /// reservations. Use at quiescence with the host observation.
    pub fn owned_manifest_bytes(&self) -> Result<usize> {
        let index = lock(&self.shared.index);
        let mut owned = 0usize;
        for entry in &index.entries {
            let m = &entry.manifest;
            let mut bytes = m
                .input
                .len()
                .checked_add(m.tokens.len() * std::mem::size_of::<crate::types::Token>())
                .and_then(|b| {
                    b.checked_add(m.components.len() * std::mem::size_of::<super::DiskComponent>())
                });
            for c in &m.components {
                bytes = bytes.and_then(|b| {
                    b.checked_add(c.chunks.len() * std::mem::size_of::<DiskPayload>())
                });
            }
            let bytes = bytes.ok_or(Error::Overflow("owned manifest storage overflows"))?;
            // Decoding initialized these elements before converting their
            // admission; an estimate elsewhere in the ledger proves no such
            // backing.
            let retained = entry.metadata.info().map(|info| info.bytes).unwrap_or(0);
            if !entry.metadata.is_active() || bytes > retained {
                return Err(Error::Logic("manifest storage exceeds retained charge"));
            }
            owned = owned
                .checked_add(bytes)
                .ok_or(Error::Overflow("owned manifest storage overflows"))?;
        }
        Ok(owned)
    }

    pub fn stats(&self) -> DiskStartupStats {
        *lock(&self.shared.stats)
    }

    pub fn publication_stats(&self) -> DiskPublicationStats {
        lock(&self.shared.state).publication_stats
    }

    /// Publishes from host buffers the caller keeps admitted until return.
    pub fn publish(
        &self,
        manifest_file: DiskFileId,
        manifest: &DiskManifest,
        buffers: &[DiskWriteBuffer<'_>],
    ) -> Result<()> {
        let mut st = lock(&self.shared.state);
        self.shared.publish(
            &mut st,
            manifest_file,
            manifest,
            buffers,
            &mut [],
            &mut [],
            None,
        )
    }

    /// Publishes from sources through one caller-admitted staging piece; no
    /// payload-sized allocation. Waiting for the I/O lock honours `stop`.
    #[allow(clippy::too_many_arguments)]
    pub fn publish_stream(
        &self,
        manifest_file: DiskFileId,
        manifest: &DiskManifest,
        sources: &mut [DiskWriteSource<'_>],
        staging: &mut [u8],
        observation: Option<&mut DiskPublicationStats>,
        access: Option<&DiskStagingAccess<'_>>,
        stop: &StopToken,
    ) -> Result<DiskPublicationStats> {
        if staging.is_empty() {
            return Err(Error::InvalidArgument("empty streamed publication staging"));
        }
        let begin = Instant::now();
        let mut st = loop {
            if stop.stop_requested() {
                if let Some(observation) = observation {
                    observation.io_lock_ns += nanoseconds(begin);
                }
                return Err(Error::Cancelled("cache publication cancelled"));
            }
            match self.shared.state.try_lock() {
                Ok(guard) => break guard,
                Err(TryLockError::Poisoned(poisoned)) => break poisoned.into_inner(),
                Err(TryLockError::WouldBlock) => std::thread::sleep(Duration::from_millis(1)),
            }
        };
        let before = st.publication_stats;
        st.publication_stats.io_lock_ns += nanoseconds(begin);
        let result = if stop.stop_requested() {
            Err(Error::Cancelled("cache publication cancelled"))
        } else {
            self.shared.publish(
                &mut st,
                manifest_file,
                manifest,
                &[],
                sources,
                staging,
                access,
            )
        };
        let observed = difference(&st.publication_stats, &before);
        if let Some(observation) = observation {
            *observation = observed;
        }
        result.map(|()| observed)
    }

    /// Pins an available durable checkpoint and shares its manifest and charge.
    pub fn open_snapshot(&self, checkpoint: CheckpointId) -> Result<Option<DiskSnapshot>> {
        let index = lock(&self.shared.index);
        let Some(entry) = index.entries.iter().find(|entry| {
            entry.durable && entry.available && entry.manifest.checkpoint == checkpoint
        }) else {
            return Ok(None);
        };
        Ok(Some(DiskSnapshot {
            manifest: entry.manifest.clone(),
            pin: DiskReadPin {
                token: Some(entry.pin.clone()),
                epoch: entry.epoch,
            },
            store: Arc::downgrade(&self.shared),
            _metadata: entry.metadata.clone(),
        }))
    }

    /// Admitted metadata of an available durable checkpoint, without a pin.
    pub fn describe(&self, checkpoint: CheckpointId) -> Result<Option<Arc<DiskDescription>>> {
        let index = lock(&self.shared.index);
        let Some(entry) = index.entries.iter().find(|entry| {
            entry.durable && entry.available && entry.manifest.checkpoint == checkpoint
        }) else {
            return Ok(None);
        };
        let metadata = charge(
            &self.shared.ledger,
            std::mem::size_of::<DiskDescription>() + 64,
        )?;
        Ok(Some(Arc::new(DiskDescription {
            manifest: entry.manifest.clone(),
            _manifest_metadata: entry.metadata.clone(),
            availability: entry.availability.clone(),
            store: Arc::downgrade(&self.shared),
            epoch: entry.epoch,
            _metadata: metadata,
        })))
    }

    fn owns(&self, snapshot: &DiskSnapshot) -> bool {
        std::ptr::eq(snapshot.store.as_ptr(), Arc::as_ptr(&self.shared)) && snapshot.pin.is_active()
    }

    /// Optional bounded page-cache hint for an owned dependency. Attests
    /// nothing; [`DiskStore::read_payload`] still validates the read.
    pub fn prefetch_payload(
        &self,
        snapshot: &DiskSnapshot,
        private_file: bool,
        payload: &DiskPayload,
        bytes: u64,
    ) -> Result<()> {
        if !self.owns(snapshot) || !contains(&snapshot.manifest, private_file, payload) {
            return Err(Error::InvalidArgument("invalid disk prefetch dependency"));
        }
        let bytes = bytes.min(payload.bytes);
        if bytes == 0 {
            return Ok(());
        }
        let area = payload_area(private_file);
        if let Ok(file) = fsio::open_at(
            self.shared.dir(area),
            &disk_file_name(payload.file),
            FileMode::Read,
        ) && fsio::stat(&file).is_ok_and(|info| info.managed())
        {
            fsio::advise(&file, 0, bytes, true);
        }
        Ok(())
    }

    /// Reads one dependency, calls `consume` only with complete pieces, and
    /// checks its CRC and stable file identity before returning. Consumers
    /// keep their destination non-executable until every dependency passed.
    pub fn read_payload(
        &self,
        snapshot: &DiskSnapshot,
        private_file: bool,
        payload: &DiskPayload,
        staging: &mut [u8],
        consume: &mut dyn FnMut(u64, &[u8]) -> Result<()>,
        observation: Option<&mut DiskReadStats>,
    ) -> Result<DiskReadStats> {
        let capacity = staging.len();
        self.read_pieces(
            snapshot,
            private_file,
            payload,
            capacity,
            &mut |offset, length, read| {
                read(&mut staging[..length])?;
                consume(offset, &staging[..length])
            },
            observation,
        )
    }

    /// [`DiskStore::read_payload`] into host staging memory: each piece is
    /// read straight into the start of `staging` and handed to `consume` as
    /// a region, so a transfer can take it without another host copy. Host
    /// access to the region ends before `consume` runs.
    pub fn read_payload_into(
        &self,
        snapshot: &DiskSnapshot,
        private_file: bool,
        payload: &DiskPayload,
        staging: &Region,
        consume: &mut dyn FnMut(u64, &Region) -> Result<()>,
        observation: Option<&mut DiskReadStats>,
    ) -> Result<DiskReadStats> {
        self.read_pieces(
            snapshot,
            private_file,
            payload,
            staging.len(),
            &mut |offset, length, read| {
                let piece = staging.sub(0, length)?;
                let mut result = Ok(());
                piece.write(&mut |bytes| result = read(bytes))?;
                result?;
                consume(offset, &piece)
            },
            observation,
        )
    }

    /// [`DiskStore::read_payload_into`] with each piece read into
    /// `buffer(offset)`, a region of at least `capacity` bytes that may
    /// differ per piece: a reader can fill one staging piece while another
    /// is copied out.
    #[allow(clippy::too_many_arguments)]
    pub fn read_payload_pieces(
        &self,
        snapshot: &DiskSnapshot,
        private_file: bool,
        payload: &DiskPayload,
        capacity: usize,
        buffer: &mut dyn FnMut(u64) -> Result<Region>,
        consume: &mut dyn FnMut(u64, &Region) -> Result<()>,
        observation: Option<&mut DiskReadStats>,
    ) -> Result<DiskReadStats> {
        self.read_pieces(
            snapshot,
            private_file,
            payload,
            capacity,
            &mut |offset, length, read| {
                let piece = buffer(offset)?;
                if piece.len() < length {
                    return Err(Error::InvalidArgument("invalid disk read staging"));
                }
                let piece = piece.prefix(length)?;
                let mut result = Ok(());
                piece.write(&mut |bytes| result = read(bytes))?;
                result?;
                consume(offset, &piece)
            },
            observation,
        )
    }

    /// Reads an owned dependency through `buffer` so a later read finds it
    /// in the page cache, without validating it: a hint like
    /// [`DiskStore::prefetch_payload`], but complete on return. Returns the
    /// bytes read; stops early on a short file or when `stop` is requested.
    pub fn warm_payload(
        &self,
        snapshot: &DiskSnapshot,
        private_file: bool,
        payload: &DiskPayload,
        buffer: &mut [u8],
        stop: &StopToken,
    ) -> Result<u64> {
        if !self.owns(snapshot)
            || buffer.is_empty()
            || !contains(&snapshot.manifest, private_file, payload)
        {
            return Err(Error::InvalidArgument("invalid disk warm-up dependency"));
        }
        let Ok(file) = fsio::open_at(
            self.shared.dir(payload_area(private_file)),
            &disk_file_name(payload.file),
            FileMode::Read,
        ) else {
            return Ok(0);
        };
        let mut read = 0u64;
        while read < payload.bytes && !stop.stop_requested() {
            let length = (buffer.len() as u64).min(payload.bytes - read) as usize;
            match std::io::Read::read(&mut &file, &mut buffer[..length]) {
                Err(error) if error.kind() == ErrorKind::Interrupted => continue,
                Ok(n) if n != 0 => read += n as u64,
                _ => break,
            }
        }
        Ok(read)
    }

    /// Reads one dependency in pieces of at most `capacity` bytes. `piece`
    /// receives each piece's offset and length and a reader that fills a
    /// destination of that length from the file; the CRC and the stable
    /// file identity are checked before returning.
    fn read_pieces(
        &self,
        snapshot: &DiskSnapshot,
        private_file: bool,
        payload: &DiskPayload,
        capacity: usize,
        piece: &mut ReadPiece<'_>,
        observation: Option<&mut DiskReadStats>,
    ) -> Result<DiskReadStats> {
        if !self.owns(snapshot) || capacity == 0 {
            return Err(Error::InvalidArgument("invalid disk read lease or staging"));
        }
        if !contains(&snapshot.manifest, private_file, payload) {
            return Err(Error::InvalidArgument("payload outside disk snapshot"));
        }
        let shared = &self.shared;
        let mut stats = DiskReadStats::default();
        let result = (|| -> Result<()> {
            let mut begin = Instant::now();
            let area = payload_area(private_file);
            let opened = fsio::open_at(
                shared.dir(area),
                &disk_file_name(payload.file),
                FileMode::Read,
            );
            let Ok(file) = opened else {
                return shared.dependency_failure(private_file, payload.file);
            };
            let before = match fsio::stat(&file) {
                Ok(info) if info.managed() && info.size == payload.bytes => info,
                _ => return shared.dependency_failure(private_file, payload.file),
            };
            let identity = FileIdentity {
                info: before,
                checksum: payload.checksum,
            };
            stats.filesystem_ns += nanoseconds(begin);
            let key = (private_file, payload.file);
            stats.verification_cached = shared.verification_cached(key, &identity);
            let mut offset = 0u64;
            let mut checksum = 0;
            while offset < payload.bytes {
                let length = (capacity as u64).min(payload.bytes - offset) as usize;
                let mut read = |destination: &mut [u8]| -> Result<()> {
                    let begin = Instant::now();
                    let mut filled = 0;
                    while filled < length {
                        match shared.io.read(
                            &file,
                            &mut destination[filled..length],
                            ReadKind::Payload,
                        ) {
                            Err(error) if error.kind() == ErrorKind::Interrupted => continue,
                            Ok(n) if n != 0 => filled += n,
                            _ => return shared.dependency_failure(private_file, payload.file),
                        }
                    }
                    stats.filesystem_ns += nanoseconds(begin);
                    if !stats.verification_cached {
                        let begin = Instant::now();
                        checksum = disk_checksum(&destination[..length], checksum);
                        stats.checksum_ns += nanoseconds(begin);
                    }
                    stats.bytes += length as u64;
                    Ok(())
                };
                piece(offset, length, &mut read)?;
                offset += length as u64;
            }
            begin = Instant::now();
            match fsio::stat(&file) {
                Ok(after)
                    if after.managed()
                        && after == identity.info
                        && (stats.verification_cached || checksum == payload.checksum) => {}
                _ => return shared.dependency_failure(private_file, payload.file),
            }
            // The consumer holds the bytes now; drop the page-cache copy.
            fsio::advise(&file, 0, 0, false);
            stats.filesystem_ns += nanoseconds(begin);
            if !stats.verification_cached {
                shared.remember_verified(key, identity);
            }
            Ok(())
        })();
        if let Some(observation) = observation {
            *observation = stats;
        }
        result.map(|()| stats)
    }

    /// Pins an available durable checkpoint (`epoch` zero: any epoch).
    pub fn pin(&self, checkpoint: CheckpointId, epoch: u64) -> DiskReadPin {
        self.shared.pin(checkpoint, epoch)
    }

    /// Short logical quarantine; keeps filesystem references until
    /// retirement.
    pub fn invalidate(&self, checkpoint: CheckpointId, epoch: u64) {
        let mut index = lock(&self.shared.index);
        for entry in &mut index.entries {
            if entry.manifest.checkpoint == checkpoint && entry.epoch == epoch {
                entry.available = false;
                entry
                    .availability
                    .quarantined
                    .store(true, std::sync::atomic::Ordering::Release);
            }
        }
    }

    /// Quarantines every checkpoint that names the file, including
    /// provisional writers, without the I/O lock. New claims cannot reuse
    /// dependencies of quarantined entries before reclamation.
    pub fn invalidate_dependency(&self, private_file: bool, file: DiskFileId) {
        self.shared.quarantine(private_file, file);
    }

    /// False for a missing or pinned checkpoint. Unlinks and syncs its
    /// manifest before releasing any dependency; shared chunks stay.
    pub fn retire(&self, checkpoint: CheckpointId) -> Result<bool> {
        let mut st = lock(&self.shared.state);
        Ok(self.shared.retire(&mut st, checkpoint, 0)? == DiskRetireResult::Retired)
    }

    /// As [`DiskStore::retire`] for one publication epoch, without waiting
    /// for a busy I/O lock.
    pub fn try_retire(&self, checkpoint: CheckpointId, epoch: u64) -> Result<DiskRetireResult> {
        let mut st = match self.shared.state.try_lock() {
            Ok(guard) => guard,
            Err(TryLockError::Poisoned(poisoned)) => poisoned.into_inner(),
            Err(TryLockError::WouldBlock) => return Ok(DiskRetireResult::Busy),
        };
        self.shared.retire(&mut st, checkpoint, epoch)
    }

    /// Schedules orphan reclamation on a worker after complete startup
    /// discovery. Reports the previous run's unobserved failure first; this
    /// run's result arrives through [`DiskStore::wait_for_reclamation`].
    pub fn reclaim_orphans(&self) -> Result<()> {
        self.wait_for_reclamation()?;
        let shared = self.shared.clone();
        let worker = std::thread::Builder::new()
            .name("cache-disk-reclaim".into())
            .spawn(move || {
                let mut st = lock(&shared.state);
                shared.reclaim(&mut st)
            })
            .map_err(Error::Io)?;
        *lock(&self.reclamation) = Some(worker);
        Ok(())
    }

    pub fn wait_for_reclamation(&self) -> Result<()> {
        let worker = lock(&self.reclamation).take();
        match worker {
            None => Ok(()),
            Some(worker) => worker
                .join()
                .unwrap_or_else(|_| Err(Error::Runtime("cache reclamation panicked".into()))),
        }
    }

    /// Called at every publication step, for crash tests.
    #[cfg(feature = "testing")]
    pub fn set_crash_hook(&self, hook: Box<dyn Fn(super::DiskPublicationStep) + Send + Sync>) {
        lock(&self.shared.state).crash_hook = Some(hook);
    }
}

impl Drop for DiskStore {
    fn drop(&mut self) {
        let _ = self.wait_for_reclamation();
    }
}

impl StoreShared {
    /// Startup discovery: managed bytes, manifests and their dependency
    /// sizes, reference conflicts, then a namespace barrier.
    fn discover(&self) -> Result<()> {
        let mut stats = DiskStartupStats::default();
        let mut manifest_count = 0usize;
        for area in [
            Area::Manifests,
            Area::Chunks,
            Area::Private,
            Area::Temporary,
            Area::Uses,
        ] {
            for (name, info) in self.scan(area)? {
                if parse_name(&name).is_some() {
                    stats.managed_bytes = checked_add(stats.managed_bytes, info.size)?;
                    if area == Area::Manifests {
                        manifest_count += 1;
                    }
                }
            }
        }
        let mut capacity = ResourceCharge::default();
        let mut entries: Vec<Entry> = Vec::new();
        if manifest_count != 0 {
            capacity = charge(&self.ledger, manifest_count * ENTRY_SLOT_BYTES)?;
            entries.reserve_exact(manifest_count);
        }
        let mut next_epoch = 1;
        for (name, info) in self.scan(Area::Manifests)? {
            let Some(id) = parse_name(&name) else {
                continue;
            };
            let name = disk_file_name(id);
            match self.read_manifest(&name, &info, &mut stats) {
                Ok(discovered) => {
                    entries.push(Entry {
                        manifest: Arc::new(discovered.manifest),
                        file: id,
                        durable: true,
                        payload_verified: false,
                        available: true,
                        availability: discovered.availability,
                        epoch: next_epoch,
                        pin: discovered.pin,
                        metadata: discovered.metadata,
                    });
                    next_epoch += 1;
                }
                Err(Error::InvalidArgument(_)) => stats.rejected_manifests += 1,
                Err(error) => return Err(error),
            }
        }
        self.validate_references(&mut entries, &mut stats)?;
        // Rejected manifests still own on-disk claims until durably
        // reclaimed; a new write could otherwise fill their missing
        // dependencies and resurrect conflicting checkpoints on restart.
        lock(&self.state).recovery_required = stats.rejected_manifests != 0;
        // A process abort can leave unsynced renames or deletions in any
        // managed namespace. Persist it before exposing entries or spending
        // deletion credits.
        for area in [
            Area::Manifests,
            Area::Chunks,
            Area::Private,
            Area::Temporary,
        ] {
            sync_startup(&self.io, self.dir(area))?;
        }
        entries.sort_by_key(|entry| entry.file);
        *lock(&self.stats) = stats;
        let mut index = lock(&self.index);
        index.entries = entries;
        index._capacity = capacity;
        index.next_epoch = next_epoch;
        Ok(())
    }
}
