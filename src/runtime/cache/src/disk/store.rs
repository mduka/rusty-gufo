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
//! reclamation; the index lock guards the entries and their claim index and
//! is never held across I/O except to stat and read under publication; stats
//! and verification records have short locks of their own.

use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::hash::{BuildHasherDefault, Hash, Hasher};
use std::io::{self, ErrorKind};
use std::os::fd::{AsFd, OwnedFd};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, TryLockError, Weak};
use std::thread::JoinHandle;
use std::time::Instant;

use crate::checkpoint::CheckpointId;
use crate::error::{Error, Result};
use crate::ledger::{ResourceCategory, ResourceCharge, ResourceLedger, ResourceReservation};
use crate::memory::Region;
use crate::signal::Signal;
use crate::stop::StopToken;
use crate::types::{ComponentDescriptor, Rows, Token, first_chunk_row};

use super::format::{
    MetadataPlan, decode_manifest, disk_checksum, disk_file_name, encode, invalid, parse_name,
    plan_metadata, retained_metadata, validate_and_size,
};
use super::io::{self as fsio, FileInfo, FileMode, Io, ReadKind};
use super::{
    CompatibilityDigest, DiskAvailability, DiskFileId, DiskFileIdKey, DiskManifest, DiskPayload,
    DiskPublicationStats, DiskReadPin, DiskReadStats, DiskRecoveredTokens, DiskRetireResult,
    DiskStagingAccess, DiskStartupStats, DiskTokenStorage, DiskTokens, DiskUseHistory,
    DiskWriteBuffer, DiskWriteSource, HeldTokens, MAX_MANIFEST_BYTES, WordHasher, disk_file_hash,
    disk_file_key, payload_key_hash,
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
/// A `uses/` record: last use, admitted bytes, reuse flag and position, the
/// wall-clock use time, then the checksum. Shorter records from earlier
/// versions still read; they lack the later fields (Gufo #2061).
const USE_RECORD_BYTES: usize = 48;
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
        Self { job, workers, begin }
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

/// The time one payload write spent, on whichever thread wrote it.
#[derive(Debug, Default)]
struct WriteCost {
    filesystem_ns: u64,
    metadata_lock_ns: u64,
    checksum_ns: u64,
}

impl WriteCost {
    fn add_to(&self, stats: &mut DiskPublicationStats) {
        stats.filesystem_ns += self.filesystem_ns;
        stats.metadata_lock_ns += self.metadata_lock_ns;
        stats.checksum_ns += self.checksum_ns;
    }
}

/// One `syncfs` barrier over the temporary directory's filesystem: on a
/// helper thread while the next batch is written, or done inline when no
/// thread could start. Yields its outcome and duration.
enum FilesystemSync {
    Running(Option<JoinHandle<(io::Result<()>, u64)>>),
    Done(Option<(io::Result<()>, u64)>),
}

impl FilesystemSync {
    fn start(io: &Io, dir: &OwnedFd) -> Self {
        let run = |io: &Io, dir: std::os::fd::BorrowedFd<'_>| {
            let begin = Instant::now();
            let synced = io.sync_filesystem(dir);
            (synced, nanoseconds(begin))
        };
        let spawned = dir.try_clone().ok().and_then(|owned| {
            let io = io.clone();
            std::thread::Builder::new()
                .name("cache-disk-syncfs".into())
                .spawn(move || run(&io, owned.as_fd()))
                .ok()
        });
        match spawned {
            Some(worker) => Self::Running(Some(worker)),
            // No thread to spare: sync here, without the overlap.
            None => Self::Done(Some(run(io, dir.as_fd()))),
        }
    }

    fn wait(&mut self) -> (io::Result<()>, u64) {
        let done = match self {
            Self::Running(worker) => worker.take().map(|worker| {
                worker
                    .join()
                    .unwrap_or_else(|_| (Err(io::Error::other("cache syncfs helper panicked")), 0))
            }),
            Self::Done(done) => done.take(),
        };
        done.unwrap_or_else(|| (Err(io::Error::other("cache syncfs already waited")), 0))
    }
}

impl Drop for FilesystemSync {
    fn drop(&mut self) {
        // Joined before the publication unwinds, as Gufo joins its worker.
        if let Self::Running(Some(_)) = self {
            let _ = self.wait();
        }
    }
}

/// How a batch of written payloads becomes durable.
enum BatchSync {
    Filesystem(FilesystemSync),
    Files(ConcurrentSync),
}

/// A batch of written payloads on its way to durability, with their final
/// names; `files` stays empty while a [`ConcurrentSync`] holds them.
struct SyncBatch {
    files: Vec<File>,
    names: Vec<(Area, String)>,
    sync: BatchSync,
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

/// The live ids of the manifest, chunk and private directories
/// ([`StoreShared::live_ids`]).
struct LiveIds {
    manifests: IdSet,
    chunks: IdSet,
    private: IdSet,
}

const ID_USED: u8 = 1;
const ID_MAX_LOAD_PERCENT: usize = 70;
const ID_INITIAL_SLOTS: usize = 16;

/// The set of file ids one directory must keep (`IdSet`, Gufo #1551).
///
/// The manifest set is a DAG: a descendant inherits its ancestor's chunks,
/// so one id appears once per manifest that carries it. A vector of every
/// reference therefore holds a copy per manifest (a million copies over a
/// thousand checkpoints that share a thousand chunks), and sorting it
/// orders all of them to answer questions about a thousand distinct ids.
/// Open addressing costs one probe per reference and one slot per distinct
/// id, and the sweep's answers are the same; only the order it visits them
/// in differs.
struct IdSet {
    slots: Vec<DiskFileId>,
    /// Per slot: [`ID_USED`]. An all-zero id is a legal file id, so the
    /// state, not the key, tells a free slot from an occupied one.
    state: Vec<u8>,
    size: usize,
}

impl IdSet {
    fn new() -> Self {
        Self {
            slots: vec![DiskFileId::default(); ID_INITIAL_SLOTS],
            state: vec![0; ID_INITIAL_SLOTS],
            size: 0,
        }
    }

    /// Holds `expected` ids below the load factor in one allocation, for a
    /// caller that knows how many distinct ids it will insert. Sizing for
    /// anything larger is worse than growing: doubling rehashes only the
    /// ids already present, while an oversized table pays in the pages it
    /// touches.
    fn reserve(&mut self, expected: usize) {
        let mut wanted = ID_INITIAL_SLOTS;
        while wanted < Self::min_slots(expected) {
            wanted *= 2;
        }
        if wanted > self.slots.len() {
            self.rehash(wanted);
        }
    }

    fn insert(&mut self, id: &DiskFileId) {
        if self.size + 1 > self.capacity() {
            self.rehash(self.slots.len() * 2);
        }
        let slot = self.probe(id);
        if self.state[slot] & ID_USED != 0 {
            return;
        }
        self.slots[slot] = *id;
        self.state[slot] = ID_USED;
        self.size += 1;
    }

    fn contains(&self, id: &DiskFileId) -> bool {
        self.state[self.probe(id)] & ID_USED != 0
    }

    /// Ids the table holds at the load factor. Both the growth test and the
    /// reserve arithmetic read the percent through these helpers, so the two
    /// cannot disagree about its scale: an insert past the capacity would
    /// leave no free slot to end a probe run.
    fn capacity(&self) -> usize {
        self.slots.len() * ID_MAX_LOAD_PERCENT / 100
    }

    fn min_slots(ids: usize) -> usize {
        ids.saturating_mul(100).div_ceil(ID_MAX_LOAD_PERCENT)
    }

    /// The slot holding `id`, or the free slot its probe run ends on.
    fn probe(&self, id: &DiskFileId) -> usize {
        let mask = self.slots.len() - 1;
        let mut slot = disk_file_hash(id) as usize & mask;
        while self.state[slot] & ID_USED != 0 && self.slots[slot] != *id {
            slot = (slot + 1) & mask;
        }
        slot
    }

    fn rehash(&mut self, wider: usize) {
        let mut slots = vec![DiskFileId::default(); wider];
        let mut state = vec![0u8; wider];
        for (id, &used) in self.slots.iter().zip(&self.state) {
            if used & ID_USED == 0 {
                continue;
            }
            let mut target = disk_file_hash(id) as usize & (wider - 1);
            while state[target] & ID_USED != 0 {
                target = (target + 1) & (wider - 1);
            }
            slots[target] = *id;
            state[target] = used;
        }
        self.slots = slots;
        self.state = state;
    }
}

/// Every payload a manifest references, with its kind.
fn references(manifest: &DiskManifest) -> impl Iterator<Item = (bool, &DiskPayload)> {
    manifest.components.iter().flat_map(|c| {
        c.chunks
            .iter()
            .map(|p| (false, p))
            .chain([&c.tail, &c.private_state].into_iter().flatten().map(|p| (true, p)))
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

/// The nine values that must agree before two manifests may share one
/// payload file: one lineage, one component layout, the same rows, bytes
/// and checksum (Gufo #1551). Recovery checks them between every pair
/// already on disk and publication checks them against the candidate, so
/// the rule has one definition; comparison stops at the first difference.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Geometry {
    lineage: u64,
    descriptor: u64,
    layout_version: u64,
    row_bytes: u64,
    rows_per_chunk: u64,
    first: u64,
    bytes: u64,
    checksum: u64,
    window_rows: u64,
}

impl Geometry {
    fn of(
        manifest: &DiskManifest,
        descriptor: &ComponentDescriptor,
        payload: &DiskPayload,
        first: Rows,
    ) -> Self {
        Self {
            lineage: manifest.lineage.0,
            descriptor: u64::from(descriptor.id.0),
            layout_version: u64::from(descriptor.layout_version),
            row_bytes: descriptor.row_bytes as u64,
            rows_per_chunk: descriptor.rows_per_chunk,
            first,
            bytes: payload.bytes,
            checksum: payload.checksum,
            window_rows: descriptor.window_rows,
        }
    }
}

/// An in-memory map key of a payload: whether it is private, and its id
/// as [`disk_file_key`], which orders as the id's bytes do (Gufo #1551).
type PayloadKey = (bool, DiskFileIdKey);

fn payload_key(private_file: bool, file: &DiskFileId) -> PayloadKey {
    (private_file, disk_file_key(file))
}

/// Visits each reference with its geometry.
fn each_reference(
    manifest: &DiskManifest,
    visit: &mut dyn FnMut(bool, DiskFileId, Geometry) -> Result<()>,
) -> Result<()> {
    for c in &manifest.components {
        let d = &c.descriptor;
        let mut first = first_chunk_row(d, c.position.valid_rows);
        for p in &c.chunks {
            visit(false, p.file, Geometry::of(manifest, d, p, first))?;
            first = checked_add(first, d.rows_per_chunk)?;
        }
        for p in [&c.tail, &c.private_state].into_iter().flatten() {
            visit(true, p.file, Geometry::of(manifest, d, p, first))?;
        }
    }
    Ok(())
}

/// A claim-index key, hashed as Gufo's `KeyHash` ([`payload_key_hash`]).
#[derive(Clone, Copy, PartialEq, Eq)]
struct ClaimKey(PayloadKey);

impl Hash for ClaimKey {
    fn hash<H: Hasher>(&self, state: &mut H) {
        let (private_file, key) = &self.0;
        state.write_u64(payload_key_hash(*private_file, key));
    }
}

/// What a later publication must agree with about one payload file
/// (`ClaimEntry`, Gufo #1593), held for every indexed entry so publication
/// and retirement answer from the index instead of walking the tier.
/// Geometry and digest are single-valued per file: sharing requires equal
/// geometry and an equal digest, enforced at every commit and by recovery,
/// so one row describes every owner.
struct ClaimRow {
    /// Carries the payload's bytes and checksum: sharing requires equal
    /// geometry, so one row answers reuse without fields of its own.
    geometry: Geometry,
    compatibility: CompatibilityDigest,
    owners: u32,
    /// Charged per row ([`CLAIM_BYTES`]), held until the file's last owner
    /// goes. Not in the catalog's metadata allowance; opening a store admits
    /// one row per file its manifests reference.
    _charge: ResourceCharge,
}

/// One row per payload file the indexed entries reference, under the index
/// lock.
type Claims = HashMap<ClaimKey, ClaimRow, BuildHasherDefault<WordHasher>>;

/// Slot, links and allocator overhead per claim, derived like the
/// catalog's per-reference constant.
const CLAIM_BYTES: usize = std::mem::size_of::<(ClaimKey, ClaimRow)>() + 64;

/// Registers one manifest's references (`IndexClaimRefs`). With `changed`,
/// every key this call touched is reported, newest last, so an unwinding
/// publication can give back exactly what it took: a row's ledger
/// admission can fail partway, and a charge held as a claim cannot fund
/// another reservation.
fn index_claims(
    ledger: &ResourceLedger,
    claims: &mut Claims,
    m: &DiskManifest,
    mut changed: Option<&mut Vec<PayloadKey>>,
) -> Result<()> {
    each_reference(m, &mut |private_file, file, geometry| {
        let key = payload_key(private_file, &file);
        match claims.get_mut(&ClaimKey(key)) {
            Some(row) => {
                // Disagreement cannot be a legal store state: every earlier
                // commit validated its geometry and digest against this
                // row. The payload's bytes and checksum are part of the
                // geometry.
                if row.geometry != geometry || row.compatibility != m.compatibility {
                    return invalid();
                }
                row.owners += 1;
            }
            None => {
                let charge = charge(ledger, CLAIM_BYTES)?;
                claims.insert(
                    ClaimKey(key),
                    ClaimRow {
                        geometry,
                        compatibility: m.compatibility,
                        owners: 1,
                        _charge: charge,
                    },
                );
            }
        }
        if let Some(changed) = changed.as_deref_mut() {
            changed.push(key);
        }
        Ok(())
    })
}

/// Gives back what [`index_claims`] reported as changed (`RollbackClaims`).
/// Validation refuses a manifest that references one file at two
/// positions, so a publication registers each distinct key at most once.
fn rollback_claims(claims: &mut Claims, changed: &[PayloadKey]) {
    for &key in changed {
        let Some(row) = claims.get_mut(&ClaimKey(key)) else {
            continue;
        };
        row.owners -= 1;
        if row.owners == 0 {
            claims.remove(&ClaimKey(key));
        }
    }
}

/// Retires one manifest's references together with the entry's removal
/// (`UnlinkClaimRefs`), and returns the payload files that lost their last
/// owner. Distinct ids per manifest make one decrement each. A live entry's
/// reference missing from the index means table and entries disagree: the
/// caller hands the store to recovery rather than unlink payload on a count
/// that cannot be trusted, which the second value asks for.
fn unlink_claims(claims: &mut Claims, m: &DiskManifest) -> (Vec<(bool, DiskFileId)>, bool) {
    let mut gone = Vec::new();
    let mut missing = false;
    for (private_file, p) in references(m) {
        let key = ClaimKey(payload_key(private_file, &p.file));
        let Some(row) = claims.get_mut(&key) else {
            missing = true;
            continue;
        };
        row.owners -= 1;
        if row.owners == 0 {
            gone.push((private_file, p.file));
            claims.remove(&key);
        }
    }
    (gone, missing)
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
    pub(crate) token_count: u64,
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

    /// The checkpoint's token count in either token storage.
    pub fn token_count(&self) -> u64 {
        self.token_count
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
    /// `Separate` only: the tokens until released, with their charge.
    tokens: Option<Arc<HeldTokens>>,
    token_count: u64,
}

impl Entry {
    fn view(&self) -> DurableEntry {
        DurableEntry {
            file: self.file,
            manifest: self.manifest.clone(),
            durable: self.durable,
            payload_verified: self.payload_verified,
            epoch: self.epoch,
            token_count: self.token_count,
        }
    }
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
    /// The entry's position in the index when described: a hint, since
    /// retirement can move it.
    pub(crate) entry_index: usize,
    pub(crate) epoch: u64,
    pub(crate) token_count: u64,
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

    /// The checkpoint's token count in either token storage.
    pub fn token_count(&self) -> u64 {
        self.token_count
    }

    /// [`DiskStore::tokens`] for this publication's ID and epoch; empty once
    /// its store closed.
    pub fn tokens(&self) -> DiskTokens {
        self.store
            .upgrade()
            .map(|store| store.tokens(self.manifest.checkpoint, self.epoch))
            .unwrap_or_default()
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

    /// [`DiskStore::try_record_use_history`] only while this publication
    /// remains available: a description of an ID published again records
    /// nothing. Looks at the entry's described position first.
    pub fn try_record_use(&self, history: &DiskUseHistory) -> bool {
        self.store.upgrade().is_some_and(|store| {
            store.try_record_use_at(self.manifest.checkpoint, history, Some(self))
        })
    }
}

/// The entry's manifest, shared with its charge, plus a dependency pin,
/// stable across index changes. The store must outlive every read using it.
pub struct DiskSnapshot {
    pub(crate) manifest: Arc<DiskManifest>,
    pub(crate) pin: DiskReadPin,
    pub(crate) store: Weak<StoreShared>,
    pub(crate) token_count: u64,
    pub(crate) _metadata: ResourceCharge,
}

impl DiskSnapshot {
    pub fn manifest(&self) -> &DiskManifest {
        &self.manifest
    }

    /// The checkpoint's token count in either token storage.
    pub fn token_count(&self) -> u64 {
        self.token_count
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
    if private_file { Area::Private } else { Area::Chunks }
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
/// One orphan of the startup listing (`ListedOrphan`).
struct ListedOrphan {
    area: Area,
    file: DiskFileId,
    bytes: u64,
}

/// The most orphans the startup listing names; past this the first sweep
/// lists the cache (`kListedOrphans`).
const LISTED_ORPHANS: usize = 1 << 16;

/// The sweep's order of the managed directories (`SweepOrder`). Manifests
/// go first, and that removal is made durable before dependencies: a crash
/// must never resurrect a manifest with deleted bytes.
const SWEEP_ORDER: [Area; 5] =
    [Area::Manifests, Area::Chunks, Area::Private, Area::Uses, Area::Temporary];

/// Names an orphan the startup listing found (`ListOrphan`). Removal skips
/// anything but a singly linked regular file.
fn list_orphan(
    listed: &mut Option<Vec<ListedOrphan>>,
    area: Area,
    file: DiskFileId,
    info: &FileInfo,
) {
    let Some(orphans) = listed else {
        return;
    };
    if !info.managed() {
        return;
    }
    if orphans.len() == LISTED_ORPHANS {
        *listed = None;
    } else {
        orphans.push(ListedOrphan { area, file, bytes: info.size });
    }
}

/// What recovery knows about one payload file a manifest references: how
/// the directory listing saw it, and the first complete manifest's claim on
/// it (`RecoveredClaim`).
#[derive(Clone, Copy, Default)]
struct RecoveredClaim<'a> {
    file: DiskFileId,
    manifest: Option<&'a DiskManifest>,
    descriptor: Option<&'a ComponentDescriptor>,
    payload: Option<&'a DiskPayload>,
    first: Rows,
    observed_bytes: u64,
    used: bool,
    regular: bool,
    conflict: bool,
}

/// One directory's claims in an open-addressing table (`RecoveredClaims`,
/// Gufo #1934). A node per claim made recovery of a million-file cache
/// spend most of its time allocating and chasing them. The table's bytes
/// are charged as it grows, so the charge follows distinct files rather
/// than a worst case per reference.
struct RecoveredClaims<'a> {
    ledger: ResourceLedger,
    _charge: ResourceReservation,
    slots: Vec<RecoveredClaim<'a>>,
    size: usize,
}

impl<'a> RecoveredClaims<'a> {
    fn new(ledger: &ResourceLedger) -> Self {
        Self {
            ledger: ledger.clone(),
            _charge: ResourceReservation::default(),
            slots: Vec::new(),
            size: 0,
        }
    }

    fn insert(&mut self, id: &DiskFileId) -> Result<&mut RecoveredClaim<'a>> {
        if (self.size + 1) * 4 > self.slots.len() * 3 {
            self.grow(16usize.max(self.slots.len() * 2))?;
        }
        let slot = Self::probe(&self.slots, id);
        let claim = &mut self.slots[slot];
        if !claim.used {
            claim.used = true;
            claim.file = *id;
            self.size += 1;
        }
        Ok(claim)
    }

    fn find(&mut self, id: &DiskFileId) -> Option<&mut RecoveredClaim<'a>> {
        if self.slots.is_empty() {
            return None;
        }
        let slot = Self::probe(&self.slots, id);
        Some(&mut self.slots[slot]).filter(|claim| claim.used)
    }

    fn size(&self) -> usize {
        self.size
    }

    /// The slot holding `id`, or the free slot its probe run ends on. The
    /// load stays under three quarters, so a run always ends.
    fn probe(slots: &[RecoveredClaim<'a>], id: &DiskFileId) -> usize {
        let mask = slots.len() - 1;
        let mut slot = disk_file_hash(id) as usize & mask;
        while slots[slot].used && slots[slot].file != *id {
            slot = (slot + 1) & mask;
        }
        slot
    }

    fn grow(&mut self, wider: usize) -> Result<()> {
        let bytes =
            checked_multiply(wider as u64, std::mem::size_of::<RecoveredClaim<'_>>() as u64)?;
        let charge = self.ledger.reserve(ResourceCategory::Metadata, bytes as usize)?;
        let mut next = Vec::new();
        next.try_reserve_exact(wider).map_err(|_| Error::Alloc)?;
        next.resize(wider, RecoveredClaim::default());
        for claim in self.slots.iter().filter(|claim| claim.used) {
            let slot = Self::probe(&next, &claim.file);
            next[slot] = *claim;
        }
        // The old table goes before its charge.
        self.slots = next;
        self._charge = charge;
        Ok(())
    }
}

/// Whether the durability of an earlier deletion or manifest rename is
/// uncertain (`Recovery`, Gufo #1973).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
enum Recovery {
    #[default]
    None,
    /// Startup rejects, inconsistent claim counts or an interrupted sweep:
    /// publication and retirement wait for explicit orphan recovery.
    Explicit,
    /// Only a failed durability barrier, which the next streamed
    /// publication sweeps before it reads its sources.
    BeforeStream,
}

#[derive(Default)]
pub(crate) struct IoState {
    publication_stats: DiskPublicationStats,
    /// Durability of an earlier deletion or manifest rename is uncertain:
    /// publication and retirement wait for orphan recovery.
    recovery: Recovery,
    /// Publications batch durability with one `syncfs` until it fails other
    /// than with a writeback error; from then on they fsync each payload
    /// (Gufo #1549).
    syncfs_disabled: bool,
    /// The orphans the startup listing of the cache found: what the first
    /// sweep removes, so a restart does not list the cache again. `None`
    /// (the sweep then lists everything) once it is no longer the whole
    /// answer: past [`LISTED_ORPHANS`], when recovery rejected a manifest
    /// whose payload files it does not name, or when a publication or
    /// retirement ran first and may have changed what is referenced
    /// (Gufo #1934).
    listed_orphans: Option<Vec<ListedOrphan>>,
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
    /// The payload files `entries` reference, with their owner counts
    /// (Gufo #1593). A publication joins once its payloads are durable,
    /// before its manifest names them; a retirement leaves with its entry.
    claims: Claims,
}

impl IndexState {
    /// Cross-checks the claim index against a full walk of the entries
    /// (`CheckClaims`).
    #[cfg(feature = "testing")]
    fn check_claims(&self) -> Result<()> {
        let mut walked: HashMap<PayloadKey, u32> = HashMap::new();
        for entry in &self.entries {
            for (private_file, p) in references(&entry.manifest) {
                *walked.entry(payload_key(private_file, &p.file)).or_default() += 1;
            }
        }
        if walked.len() != self.claims.len() {
            return Err(Error::Logic("claim index size drifted from the tier"));
        }
        for (key, owners) in walked {
            if self.claims.get(&ClaimKey(key)).is_none_or(|row| row.owners != owners) {
                return Err(Error::Logic("claim index owners drifted from the tier"));
            }
        }
        Ok(())
    }
}

/// The I/O lock ([`StoreShared::lock_io`]). Its fields drop in order: the
/// mutex unlocks, then the release is announced.
struct IoGuard<'a> {
    state: MutexGuard<'a, IoState>,
    _released: IoReleased<'a>,
}

struct IoReleased<'a>(&'a Signal);

impl Drop for IoReleased<'_> {
    fn drop(&mut self) {
        self.0.notify();
    }
}

impl std::ops::Deref for IoGuard<'_> {
    type Target = IoState;
    fn deref(&self) -> &IoState {
        &self.state
    }
}

impl std::ops::DerefMut for IoGuard<'_> {
    fn deref_mut(&mut self) -> &mut IoState {
        &mut self.state
    }
}

/// State shared by the store facade, its worker, descriptions and snapshots.
pub(crate) struct StoreShared {
    /// Locked only through [`StoreShared::lock_io`] and
    /// [`StoreShared::try_lock_io`], which announce each release.
    state: Mutex<IoState>,
    /// Notified after every release of the I/O lock: a streamed publication
    /// waiting for it sleeps on it ([`DiskStore::publish_stream`]).
    io_released: Arc<Signal>,
    index: Mutex<IndexState>,
    stats: Mutex<DiskStartupStats>,
    verified: Mutex<HashMap<PayloadKey, VerifiedFile>>,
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
    token_storage: DiskTokenStorage,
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
    /// Held while scheduling or joining orphan reclamation, so both are
    /// safe to call concurrently and wait for a running worker.
    reclamation: Mutex<Reclamation>,
}

/// Orphan reclamation's worker and the failure it left (Gufo #1549): kept
/// for every later [`DiskStore::wait_for_reclamation`] until the next
/// [`DiskStore::reclaim_orphans`], which reports it unless a wait has.
#[derive(Default)]
struct Reclamation {
    worker: Option<JoinHandle<Result<()>>>,
    error: Option<Error>,
    reported: bool,
}

impl Reclamation {
    /// Joins a scheduled run, keeping its failure.
    fn join(&mut self) {
        if let Some(worker) = self.worker.take()
            && let Err(error) = worker
                .join()
                .unwrap_or_else(|_| Err(Error::Runtime("cache reclamation panicked".into())))
        {
            self.error = Some(error);
        }
    }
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
    tokens: Option<Arc<HeldTokens>>,
    token_count: u64,
}

impl StoreShared {
    /// Records `history` for the available durable publication `id`
    /// (`TryRecordUseAt`); with a description, only for that publication
    /// (its epoch), at its described position when retirement has not
    /// moved it.
    fn try_record_use_at(
        &self,
        id: CheckpointId,
        history: &DiskUseHistory,
        description: Option<&DiskDescription>,
    ) -> bool {
        if history.reused_at.is_some_and(|at| at > history.admitted_bytes) {
            return false;
        }
        let shared = self;
        let Some(mut st) = shared.try_lock_io() else {
            return false;
        };
        if st.recovery != Recovery::None {
            return false;
        }
        let file = {
            let index = lock(&shared.index);
            let matches = |e: &&Entry| {
                e.durable
                    && e.available
                    && description.is_none_or(|d| e.epoch == d.epoch)
                    && e.manifest.checkpoint == id
            };
            // Retirement can move the entry: check the remembered position
            // under the index lock, else look it up as an ID-only caller.
            let hinted = description.and_then(|d| index.entries.get(d.entry_index));
            match hinted.filter(matches).or_else(|| index.entries.iter().find(matches)) {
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
            if after_removal > shared.budget_bytes
                || shared.budget_bytes - after_removal < USE_RECORD_BYTES as u64
            {
                return false;
            }
        }
        let mut bytes = [0u8; USE_RECORD_BYTES];
        let words = [
            history.last_used,
            history.admitted_bytes,
            u64::from(history.reused_at.is_some()),
            history.reused_at.unwrap_or(0),
            history.used_at_seconds.max(0) as u64,
        ];
        for (i, word) in words.into_iter().enumerate() {
            bytes[i * 8..i * 8 + 8].copy_from_slice(&word.to_le_bytes());
        }
        const PAYLOAD: usize = USE_RECORD_BYTES - 8;
        let checksum = disk_checksum(&bytes[..PAYLOAD], id.0);
        bytes[PAYLOAD..].copy_from_slice(&checksum.to_le_bytes());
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

    /// The `uses/` record `name` of checkpoint `id`; zero when absent or
    /// invalid (`ReadUseHistory`). Records of 16 and 40 bytes from earlier
    /// versions still read; they lack the later fields.
    fn read_use_history(&self, id: CheckpointId, name: &str) -> DiskUseHistory {
        let Ok(mut file) = fsio::open_at(&self.uses, name, FileMode::Read) else {
            return DiskUseHistory::default();
        };
        let mut bytes = [0u8; USE_RECORD_BYTES];
        let size = match fsio::stat(&file) {
            Ok(info)
                if info.managed()
                    && (info.size == 16
                        || info.size == 40
                        || info.size == USE_RECORD_BYTES as u64) =>
            {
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
            return DiskUseHistory { last_used: word(0), ..DiskUseHistory::default() };
        }
        if word(16) > 1 || (word(16) != 0 && word(24) > word(8)) {
            return DiskUseHistory::default();
        }
        let used_at = if size == USE_RECORD_BYTES { word(32) } else { 0 };
        let Ok(used_at_seconds) = i64::try_from(used_at) else {
            return DiskUseHistory::default();
        };
        DiskUseHistory {
            last_used: word(0),
            admitted_bytes: word(8),
            reused_at: (word(16) != 0).then(|| word(24)),
            used_at_seconds,
        }
    }

    /// The I/O lock.
    fn lock_io(&self) -> IoGuard<'_> {
        IoGuard { state: lock(&self.state), _released: IoReleased(&self.io_released) }
    }

    /// The I/O lock, unless another thread holds it.
    fn try_lock_io(&self) -> Option<IoGuard<'_>> {
        let state = match self.state.try_lock() {
            Ok(guard) => guard,
            Err(TryLockError::Poisoned(poisoned)) => poisoned.into_inner(),
            Err(TryLockError::WouldBlock) => return None,
        };
        Some(IoGuard { state, _released: IoReleased(&self.io_released) })
    }

    /// The charge a decoded manifest of `plan` keeps beside its tokens, and
    /// the tokens' own, which `Separate` holds apart: retained = manifest +
    /// tokens.
    fn reserve_retained(
        &self,
        plan: &MetadataPlan,
    ) -> Result<(ResourceReservation, Option<ResourceReservation>)> {
        let tokens = if self.token_storage == DiskTokenStorage::Separate {
            plan.tokens.checked_mul(std::mem::size_of::<Token>()).map_or_else(invalid, Ok)?
        } else {
            0
        };
        let manifest = self.ledger.reserve(ResourceCategory::Metadata, plan.retained - tokens)?;
        let separate = if tokens != 0 {
            Some(self.ledger.reserve(ResourceCategory::Metadata, tokens)?)
        } else {
            None
        };
        Ok((manifest, separate))
    }

    /// The token count and, under `Separate`, the decoded tokens moved out
    /// of the not yet shared manifest, under their own charge.
    fn separate_tokens(
        &self,
        manifest: &mut DiskManifest,
        reservation: Option<ResourceReservation>,
    ) -> Result<(Option<Arc<HeldTokens>>, u64)> {
        let count = manifest.tokens.len() as u64;
        if self.token_storage != DiskTokenStorage::Separate {
            return Ok((None, count));
        }
        let tokens = std::mem::take(&mut manifest.tokens);
        let held = match reservation {
            Some(mut reservation) => {
                Some(Arc::new(HeldTokens { tokens, _metadata: reservation.convert()? }))
            }
            None => None,
        };
        Ok((held, count))
    }

    fn held(&self, entry: &Entry) -> DiskTokens {
        match self.token_storage {
            DiskTokenStorage::Manifest => DiskTokens::of_manifest(entry.manifest.clone()),
            DiskTokenStorage::Separate => {
                entry.tokens.clone().map(DiskTokens::held).unwrap_or_default()
            }
        }
    }

    /// The tokens of the durable publication `id` (at `epoch` when
    /// nonzero).
    fn tokens(&self, id: CheckpointId, epoch: u64) -> DiskTokens {
        let index = lock(&self.index);
        index
            .entries
            .iter()
            .find(|entry| {
                entry.durable
                    && entry.manifest.checkpoint == id
                    && (epoch == 0 || epoch == entry.epoch)
            })
            .map(|entry| self.held(entry))
            .unwrap_or_default()
    }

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
        Ok(Arc::new(DiskAvailability { _metadata: metadata, quarantined: Default::default() }))
    }

    fn verification_cached(&self, key: PayloadKey, identity: &FileIdentity) -> bool {
        lock(&self.verified).get(&key).is_some_and(|verified| verified.identity == *identity)
    }

    fn remember_verified(&self, key: PayloadKey, identity: FileIdentity) {
        let mut verified = lock(&self.verified);
        if let Some(existing) = verified.get_mut(&key) {
            existing.identity = identity;
            return;
        }
        // Verification caching is optional; the completed read stays valid.
        if let Ok(charge) = charge(&self.ledger, 256) {
            verified.insert(key, VerifiedFile { identity, _charge: charge });
        }
    }

    fn forget_verified(&self, key: PayloadKey) {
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
        self.remove_known(area, name, None)
    }

    /// [`Self::remove`] with `known`, the status a directory listing in
    /// progress observed. No path rewrites a file in place (even a `uses/`
    /// record is replaced by unlinking and renaming a new one under the I/O
    /// lock), so a listing's status stays true until the unlink; passing it
    /// drops the second stat per removal (Gufo #1576).
    fn remove_known(&self, area: Area, name: &str, known: Option<&FileInfo>) -> Result<bool> {
        let info = match known {
            Some(info) => *info,
            None => match fsio::stat_at(self.dir(area), name) {
                Ok(info) => info,
                Err(error) if error.kind() == ErrorKind::NotFound => return Ok(false),
                Err(error) => return Err(io_error("stat cache removal", error)),
            },
        };
        if !info.managed() {
            return Ok(false);
        }
        if matches!(area, Area::Chunks | Area::Private)
            && let Some(id) = parse_name(name.as_bytes())
        {
            self.forget_verified(payload_key(area == Area::Private, &id));
        }
        match self.io.unlink(self.dir(area), name) {
            Ok(()) => {}
            Err(error) if known.is_some() && error.kind() == ErrorKind::NotFound => {
                return Ok(false);
            }
            Err(error) => return Err(io_error("remove cache file", error)),
        }
        let mut stats = lock(&self.stats);
        stats.managed_bytes = stats.managed_bytes.saturating_sub(info.size);
        Ok(true)
    }

    /// The ids the manifest, chunk and private directories keep
    /// (`IndexLiveIds`). [`StoreShared::reclaim`] builds them once: asking
    /// the question per file costs O(files x references), and a full cache
    /// held the store lock for hours (Gufo #1472).
    fn live_ids(&self) -> LiveIds {
        let index = lock(&self.index);
        let mut live =
            LiveIds { manifests: IdSet::new(), chunks: IdSet::new(), private: IdSet::new() };
        // The manifest set knows its own size. The payload sets are not
        // sized: how many distinct ids they hold depends on how much the
        // checkpoints share, and reserving for every reference would size
        // the table for the duplicates the set exists to drop (Gufo #1551).
        live.manifests.reserve(index.entries.len());
        for entry in &index.entries {
            live.manifests.insert(&entry.file);
            for (private_file, p) in references(&entry.manifest) {
                if private_file {
                    live.private.insert(&p.file)
                } else {
                    live.chunks.insert(&p.file)
                }
            }
        }
        live
    }

    fn require_recovered(st: &IoState) -> Result<()> {
        if st.recovery != Recovery::None {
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
    /// so that a crash never resurrects a manifest with deleted bytes. The
    /// first run after opening removes the orphans the startup listing
    /// found, unless a publication or retirement ran first; other runs list
    /// every managed directory (Gufo #1934).
    fn reclaim(&self, st: &mut IoState) -> Result<()> {
        // An incomplete cleanup must establish deletion durability before
        // its released capacity can fund another publication. A failed
        // sweep before a stream keeps that barrier for the next job.
        if st.recovery == Recovery::None {
            st.recovery = Recovery::Explicit;
        }
        if let Some(listed) = st.listed_orphans.take() {
            // The startup listing saw the cache and nothing has changed it
            // since: remove what it found. The managed bytes it counted stay
            // exact.
            for area in SWEEP_ORDER {
                for orphan in listed.iter().filter(|orphan| orphan.area == area) {
                    let known = FileInfo {
                        size: orphan.bytes,
                        regular: true,
                        links: 1,
                        ..FileInfo::default()
                    };
                    let _ = self.remove_known(area, &disk_file_name(orphan.file), Some(&known))?;
                }
                self.sync(st, self.dir(area))?;
            }
            st.recovery = Recovery::None;
            return Ok(());
        }
        // One pass over the manifests, then every directory sweep below is a
        // lookup. The per-file query was O(entries x references): in Gufo, a
        // 700k-file cache over 1.8k manifests spent ~5e11 comparisons and was
        // still running after 15 minutes, holding the store lock the
        // publisher waits for (Gufo #1472).
        let live = self.live_ids();
        // A failed unlink can leave its outcome uncertain. The sweep's own
        // listing, taken under the store lock, gives the bytes that remain:
        // everything it visits and does not remove.
        let mut managed = 0u64;
        for area in SWEEP_ORDER {
            // `uses/` is keyed by the manifest file id; no manifest
            // references a temporary, so each is an orphan and needs no
            // lookup.
            let live = match area {
                Area::Manifests | Area::Uses => Some(&live.manifests),
                Area::Chunks => Some(&live.chunks),
                Area::Private => Some(&live.private),
                Area::Temporary => None,
            };
            for (name, info) in self.scan(area)? {
                let Some(id) = parse_name(&name) else {
                    continue;
                };
                if live.is_some_and(|live| live.contains(&id)) || !info.managed() {
                    managed = checked_add(managed, info.size)?;
                } else {
                    let _ = self.remove_known(area, &disk_file_name(id), Some(&info))?;
                }
            }
            self.sync(st, self.dir(area))?;
        }
        lock(&self.stats).managed_bytes = managed;
        st.recovery = Recovery::None;
        Ok(())
    }

    fn rename(&self, st: &mut IoState, target: Area, name: &str) -> Result<()> {
        timed(&mut st.publication_stats.filesystem_ns, || {
            fsio::rename_no_replace(&self.temporary, self.dir(target), name)
        })
        .map_err(|error| io_error("publish cache file", error))
    }

    fn write_file(&self, st: &mut IoState, file: &File, bytes: &[u8]) -> Result<()> {
        let mut cost = WriteCost::default();
        let written = self.write_all(&mut cost, file, bytes);
        cost.add_to(&mut st.publication_stats);
        written
    }

    /// Writes `bytes` whole, counting them as managed as they land; on any
    /// thread, with its time in `cost`.
    fn write_all(&self, cost: &mut WriteCost, file: &File, mut bytes: &[u8]) -> Result<()> {
        while !bytes.is_empty() {
            let written = timed(&mut cost.filesystem_ns, || self.io.write(file, bytes));
            let n = match written {
                Ok(0) => return Err(io_error("write cache file", ErrorKind::WriteZero.into())),
                Ok(n) => n,
                Err(error) if error.kind() == ErrorKind::Interrupted => continue,
                Err(error) => return Err(io_error("write cache file", error)),
            };
            let mut stats = timed(&mut cost.metadata_lock_ns, || lock(&self.stats));
            stats.managed_bytes += n as u64;
            drop(stats);
            bytes = &bytes[n..];
        }
        Ok(())
    }

    /// Streams `source` into `target` through two lanes of `staging`
    /// (`half` bytes each): a helper thread checksums and writes one lane
    /// while this thread reads the next, and `access` is held across both
    /// (Gufo #1549). The payload's checksum, or `None` when no helper
    /// thread could start, before anything was read: the caller then writes
    /// one piece at a time. Gufo keeps one helper for the whole publication;
    /// this one lives for one payload, so lanes borrow staging only while
    /// it is written.
    #[allow(clippy::too_many_arguments)]
    fn write_lanes(
        &self,
        st: &mut IoState,
        target: &File,
        source: &mut DiskWriteSource<'_>,
        total: u64,
        staging: &mut [u8],
        half: usize,
        access: Option<&DiskStagingAccess<'_>>,
    ) -> Result<Option<u64>> {
        type Done<'l> = (&'l mut [u8], u64, Result<()>, WriteCost);
        // Takes the written lane back, with its checksum and its write's
        // outcome.
        fn settle<'l>(
            st: &mut IoState,
            done: &std::sync::mpsc::Receiver<Done<'l>>,
            lanes: &mut [Option<&'l mut [u8]>; 2],
            in_flight: &mut Option<usize>,
            crc: &mut u64,
        ) -> Result<()> {
            let Some(lane) = in_flight.take() else {
                return Ok(());
            };
            let (bytes, next, written, cost) =
                done.recv().map_err(|_| Error::Runtime("cache write helper stopped".into()))?;
            lanes[lane] = Some(bytes);
            cost.add_to(&mut st.publication_stats);
            *crc = next;
            written
        }
        std::thread::scope(|scope| {
            let (work, work_rx) = std::sync::mpsc::channel::<(&mut [u8], usize, u64)>();
            let (done_tx, done) = std::sync::mpsc::channel::<Done<'_>>();
            let helper = std::thread::Builder::new().name("cache-disk-write".into()).spawn_scoped(
                scope,
                move || {
                    for (lane, len, crc) in work_rx {
                        let mut cost = WriteCost::default();
                        let crc = timed(&mut cost.checksum_ns, || disk_checksum(&lane[..len], crc));
                        let written = self.write_all(&mut cost, target, &lane[..len]);
                        if done_tx.send((lane, crc, written, cost)).is_err() {
                            return;
                        }
                    }
                },
            );
            if helper.is_err() {
                return Ok(None);
            }
            let (first, rest) = staging.split_at_mut(half);
            let mut lanes = [Some(first), Some(&mut rest[..half])];
            let mut crc = 0u64;
            let mut offset = 0u64;
            let mut current = 0usize;
            // The lane the helper writes, if any.
            let mut in_flight: Option<usize> = None;
            while offset < total {
                if let Some(access) = access
                    && let Err(error) = (access.acquire)()
                {
                    (access.release)();
                    return Err(error);
                }
                let filled = (|| -> Result<()> {
                    loop {
                        let piece = (half as u64).min(total - offset) as usize;
                        let lane = lanes[current]
                            .take()
                            .ok_or(Error::Logic("cache write lane in flight"))?;
                        let read = (source.read)(offset, &mut lane[..piece]);
                        if let Err(error) = read {
                            lanes[current] = Some(lane);
                            return Err(error);
                        }
                        offset += piece as u64;
                        settle(st, &done, &mut lanes, &mut in_flight, &mut crc)?;
                        work.send((lane, piece, crc))
                            .map_err(|_| Error::Runtime("cache write helper stopped".into()))?;
                        in_flight = Some(current);
                        current ^= 1;
                        if current == 0 || offset >= total {
                            return Ok(());
                        }
                    }
                })();
                // Both lanes are on file before the staging access goes.
                let settled = settle(st, &done, &mut lanes, &mut in_flight, &mut crc);
                if let Some(access) = access {
                    (access.release)();
                }
                filled?;
                settled?;
            }
            Ok(Some(crc))
        })
    }

    fn create(&self, st: &mut IoState, name: &str) -> Result<File> {
        timed(&mut st.publication_stats.filesystem_ns, || {
            fsio::open_at(&self.temporary, name, FileMode::CreateNew)
        })
        .map_err(|error| io_error("create temporary cache file", error))
    }

    fn exists(&self, st: &mut IoState, area: Area, name: &str) -> Result<bool> {
        match timed(&mut st.publication_stats.filesystem_ns, || fsio::stat_at(self.dir(area), name))
        {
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
                entry.availability.quarantined.store(true, std::sync::atomic::Ordering::Release);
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
        let opened = timed(&mut st.publication_stats.filesystem_ns, || {
            fsio::open_at(self.dir(area), &disk_file_name(payload.file), FileMode::Read)
        });
        let Ok(file) = opened else {
            return self.dependency_failure(private_file, payload.file);
        };
        let status = timed(&mut st.publication_stats.filesystem_ns, || fsio::stat(&file));
        let info = match status {
            Ok(info) if info.managed() && info.size == payload.bytes => info,
            _ => return self.dependency_failure(private_file, payload.file),
        };
        // Each publication inherits the chunks of earlier checkpoints.
        let key = payload_key(private_file, &payload.file);
        let identity = FileIdentity { info, checksum: payload.checksum };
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
                self.io.read(&file, &mut staging[..piece], ReadKind::Payload)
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
            crc =
                timed(&mut st.publication_stats.checksum_ns, || disk_checksum(&staging[..n], crc));
            if let Some(access) = access {
                (access.release)();
            }
            remaining -= n as u64;
        }
        let after = timed(&mut st.publication_stats.filesystem_ns, || fsio::stat(&file));
        match after {
            Ok(after) if crc == payload.checksum && after.managed() && after == info => {}
            _ => return self.dependency_failure(private_file, payload.file),
        }
        self.remember_verified(key, identity);
        // Verified; drop the pages this reread brought in.
        timed(&mut st.publication_stats.filesystem_ns, || fsio::advise(&file, 0, 0, false));
        Ok(())
    }

    /// Applies startup's reference rules to the publication candidate, the
    /// last entry. Indexed entries were validated against each other, so
    /// only pairs involving the candidate can conflict, and the claim index
    /// carries the other side of every pair (Gufo #1593). The candidate's
    /// own claims are sized by the candidate rather than by every reference
    /// on disk: charged while the RAM cache fills its share of the ledger, a
    /// full catalog would refuse every later publication (#1121, #1030).
    fn validate_candidate(&self, entries: &[Entry], claims: &Claims) -> Result<()> {
        let Some((candidate, stored)) = entries.split_last() else {
            return Err(Error::Logic("no publication candidate"));
        };
        let candidate = &candidate.manifest;
        let count = reference_count(candidate);
        let _working = charge(
            &self.ledger,
            (count * (std::mem::size_of::<(PayloadKey, Geometry)>() + 64)).max(1),
        )?;
        let mut candidate_claims: BTreeMap<PayloadKey, Geometry> = BTreeMap::new();
        each_reference(candidate, &mut |private_file, file, geometry| match candidate_claims
            .get(&payload_key(private_file, &file))
        {
            None => {
                candidate_claims.insert(payload_key(private_file, &file), geometry);
                Ok(())
            }
            Some(existing) if private_file || *existing != geometry => invalid(),
            Some(_) => Ok(()),
        })?;
        // Shared payload files require an equal digest and equal geometry; a
        // private file hit is an alias, since the candidate is not indexed
        // yet.
        for (key, geometry) in &candidate_claims {
            let Some(owner) = claims.get(&ClaimKey(*key)) else {
                continue;
            };
            if key.0
                || owner.compatibility != candidate.compatibility
                || owner.geometry != *geometry
            {
                return invalid();
            }
        }
        if stored.iter().any(|entry| entry.manifest.checkpoint == candidate.checkpoint) {
            return invalid();
        }
        Ok(())
    }

    /// Encodes a publication's manifest ([`encode`]).
    fn encode(&self, m: &DiskManifest, tokens: &[Token], bytes: &mut Vec<u8>) -> Result<()> {
        if self.io.manifest_encode_fails() {
            return Err(Error::Alloc);
        }
        encode(m, tokens, bytes)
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
        // The startup listing no longer knows what is referenced.
        st.listed_orphans = None;
        // Admission covers encoding, validation and the dependency map before
        // allocating them. Host buffers remain caller-owned.
        let mut estimate = checked_add(
            128,
            checked_add(m.input.len() as u64, checked_multiply(m.tokens.len() as u64, 4)?)?,
        )?;
        for c in &m.components {
            estimate = checked_add(
                estimate,
                checked_add(128, checked_multiply(c.chunks.len() as u64, 32)?)?,
            )?;
        }
        // What the decoded manifest would retain, counted from `m`.
        let counts = gufo_cache_manifest::Plan {
            input_bytes: m.input.len(),
            tokens: m.tokens.len(),
            components: m.components.len(),
            chunks: m.components.iter().map(|c| c.chunks.len()).sum(),
            references: reference_count(m),
        };
        let _working = charge(
            &self.ledger,
            checked_add(
                checked_multiply(estimate, 2)?,
                checked_multiply(counts.references as u64, 256)?,
            )? as usize,
        )?;
        // Streamed checksums are final only after the payloads are written:
        // validate the manifest and reserve its encoding before admitting
        // any disk writes, and encode it once they are durable.
        let streamed = !staging.is_empty();
        let mut bytes = Vec::new();
        let manifest_bytes = if streamed {
            let total = validate_and_size(m)?;
            bytes.reserve_exact(total);
            total
        } else {
            self.encode(m, &m.tokens, &mut bytes)?;
            bytes.len()
        } as u64;
        let (mut retained, tokens) = self.reserve_retained(&retained_metadata(&counts)?)?;
        let mut candidate_manifest = m.clone();
        let (held, token_count) = self.separate_tokens(&mut candidate_manifest, tokens)?;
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
            tokens: held,
            token_count,
        });
        let name = disk_file_name(file);
        if self.exists(st, Area::Manifests, &name)? || self.exists(st, Area::Temporary, &name)? {
            return invalid();
        }
        let mut dependencies: BTreeMap<PayloadKey, Dependency> = BTreeMap::new();
        for (private_file, p) in references(m) {
            dependencies
                .entry(payload_key(private_file, &p.file))
                .or_insert_with(|| Dependency::new(*p));
        }
        // Reject surplus or duplicate buffers; a reused chunk may come with a
        // buffer, but its existing immutable file is still verified.
        for (i, b) in buffers.iter().enumerate() {
            match dependencies.get_mut(&payload_key(b.private_file, &b.file)) {
                Some(d)
                    if d.buffer.is_none()
                        && b.bytes.len() as u64 == d.payload.bytes
                        && disk_checksum(b.bytes, 0) == d.payload.checksum =>
                {
                    d.buffer = Some(i);
                }
                _ => return invalid(),
            }
        }
        for (i, source) in sources.iter().enumerate() {
            match dependencies.get_mut(&payload_key(source.private_file, &source.file)) {
                Some(d)
                    if d.source.is_none()
                        && source.bytes == d.payload.bytes
                        && source.alignment != 0
                        && staging.len() >= source.alignment
                        && source.bytes.is_multiple_of(source.alignment as u64) =>
                {
                    d.source = Some(i);
                }
                _ => return invalid(),
            }
        }
        // Look this publication's claims up in the index: the row of a
        // claimed file holds the payload every owner shares, so reuse and new
        // bytes are known per candidate reference without walking the tier
        // (Gufo #1593). The I/O lock keeps ownership stable until publication
        // ends; the index lock here guards the table.
        if !dependencies.is_empty() {
            let index = lock(&self.index);
            for (key, d) in dependencies.iter_mut() {
                if let Some(claimed) = index.claims.get(&ClaimKey(*key)) {
                    // Key equality carries the file id: owners agree on it
                    // as on every value of the row.
                    d.attested = Some(DiskPayload {
                        file: d.payload.file,
                        bytes: claimed.geometry.bytes,
                        checksum: claimed.geometry.checksum,
                    });
                }
            }
        }
        // Most writes fit even if every payload were new. Use that upper
        // bound to skip calculating the exact new bytes when capacity is
        // sufficient.
        let managed = lock(&self.stats).managed_bytes;
        let mut remaining = self.budget_bytes.saturating_sub(managed);
        let mut check_capacity = manifest_bytes > remaining;
        if !check_capacity {
            remaining -= manifest_bytes;
            for d in dependencies.values() {
                if d.payload.bytes > remaining {
                    check_capacity = true;
                    break;
                }
                remaining -= d.payload.bytes;
            }
        }
        if check_capacity {
            let mut required = manifest_bytes;
            for d in dependencies.values() {
                if d.attested.is_none() {
                    required = checked_add(required, d.payload.bytes)?;
                }
            }
            // Eviction can retry this publication many times. Refuse it
            // before reading and checksumming the shared prefix each time.
            if managed > self.budget_bytes || required > self.budget_bytes - managed {
                return Err(Error::DiskExhausted);
            }
        }
        // A streamed publication may leave a published chunk's checksum at 0,
        // with or without new sources (Gufo #1549).
        let mut additional = manifest_bytes;
        for (&(private_file, _), d) in dependencies.iter_mut() {
            let id = d.payload.file;
            let area = payload_area(private_file);
            if let Some(attested) = d.attested {
                // Streamed captures do not hash immutable sources up front. A
                // queued continuation may reuse a chunk an earlier job
                // published: resolve its checksum from the store's
                // attestation, then verify the file against it.
                if d.payload.checksum == 0 && streamed {
                    d.payload.checksum = attested.checksum;
                    d.inherited_checksum = true;
                }
                // Reject a claim the index disagrees with before I/O can
                // quarantine a valid owner.
                if d.payload != attested {
                    return invalid();
                }
                self.verify(st, area, &d.payload, staging, access)?;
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
            if d.buffer.is_none() && d.source.is_none() {
                return invalid();
            }
            additional = checked_add(additional, d.payload.bytes)?;
        }
        // A directory opened above its budget admits nothing until
        // retirement or reclamation brings it back within the budget.
        let managed = lock(&self.stats).managed_bytes;
        if managed > self.budget_bytes || additional > self.budget_bytes - managed {
            return Err(Error::DiskExhausted);
        }
        if streamed && let Some(candidate) = candidate.as_mut() {
            apply_checksums(Arc::make_mut(&mut candidate.manifest), &dependencies, true);
        }
        let mut index = timed(&mut st.publication_stats.metadata_lock_ns, || lock(&self.index));
        for entry in index.entries.iter().filter(|entry| !entry.available) {
            for (private_file, p) in references(&entry.manifest) {
                if dependencies.contains_key(&payload_key(private_file, &p.file)) {
                    return Err(Error::DiskDependency { private_file, file: p.file });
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
        let mut candidate =
            candidate.take().ok_or(Error::Logic("missing publication candidate"))?;
        candidate.epoch = index.next_epoch;
        index.next_epoch += 1;
        index.entries.push(candidate);
        let mut manifest_attempted = false;
        let mut claims_registered: Vec<PayloadKey> = Vec::new();
        let written = (|| -> Result<()> {
            self.validate_candidate(&index.entries, &index.claims)?;
            drop(index);
            // The candidate is invisible to pinned snapshots until committed.
            // Reuse comes from filesystem existence after validating claims,
            // never from this candidate.
            // Each payload is renamed into place only after its batch is
            // durable. A batch syncs on helper threads while the next one is
            // written: one `syncfs` barrier, or an `fsync` per payload where
            // `syncfs` does not work (Gufo #1549).
            let mut written = SyncBatch {
                files: Vec::with_capacity(PAYLOAD_SYNC_BATCH),
                names: Vec::with_capacity(PAYLOAD_SYNC_BATCH),
                sync: BatchSync::Filesystem(FilesystemSync::Done(None)),
            };
            let mut syncing: Option<SyncBatch> = None;
            // A failed `syncfs` may have reported, and so consumed, the
            // writeback error of a payload written beside it: fsync each
            // payload from then on, which reports each file's own errors.
            let mut syncfs_failed = false;
            let finish_written =
                |st: &mut IoState, files: &[File], names: &[(Area, String)]| -> Result<()> {
                    for (target, (area, payload_name)) in files.iter().zip(names) {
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
            let finish_sync = |st: &mut IoState,
                               syncing: &mut Option<SyncBatch>,
                               syncfs_failed: &mut bool|
             -> Result<()> {
                let Some(mut batch) = syncing.take() else {
                    return Ok(());
                };
                let sync = match &mut batch.sync {
                    BatchSync::Filesystem(sync) => {
                        let (synced, ns) = sync.wait();
                        st.publication_stats.fsync_ns += ns;
                        match synced {
                            Ok(()) => {
                                st.publication_stats.fsync_calls += 1;
                                return finish_written(st, &batch.files, &batch.names);
                            }
                            Err(error) => {
                                // `syncfs` also reports other files' writeback
                                // errors on this filesystem, and sandboxes or
                                // filesystems may refuse it. Settle this batch
                                // with an fsync per file, which reports only its
                                // own errors. An I/O error may not recur;
                                // anything else means `syncfs` does not work
                                // here.
                                if !matches!(
                                    error.raw_os_error(),
                                    Some(code) if code == rustix::io::Errno::IO.raw_os_error()
                                        || code == rustix::io::Errno::NOSPC.raw_os_error()
                                ) {
                                    st.syncfs_disabled = true;
                                }
                                *syncfs_failed = true;
                                ConcurrentSync::new(
                                    &self.io,
                                    std::mem::take(&mut batch.files),
                                    PAYLOAD_SYNC_THREADS,
                                )
                            }
                        }
                    }
                    BatchSync::Files(_) => {
                        let BatchSync::Files(sync) = std::mem::replace(
                            &mut batch.sync,
                            BatchSync::Filesystem(FilesystemSync::Done(None)),
                        ) else {
                            return Err(Error::Logic("cache sync batch changed"));
                        };
                        sync
                    }
                };
                let job = self.wait_sync(st, sync)?;
                finish_written(st, &job.files, &batch.names)
            };
            let start_sync = |st: &mut IoState,
                              written: &mut SyncBatch,
                              syncing: &mut Option<SyncBatch>,
                              syncfs_failed: &mut bool|
             -> Result<()> {
                finish_sync(st, syncing, syncfs_failed)?;
                if written.files.is_empty() {
                    return Ok(());
                }
                let files =
                    std::mem::replace(&mut written.files, Vec::with_capacity(PAYLOAD_SYNC_BATCH));
                let names =
                    std::mem::replace(&mut written.names, Vec::with_capacity(PAYLOAD_SYNC_BATCH));
                *syncing = Some(if !st.syncfs_disabled && !*syncfs_failed {
                    SyncBatch {
                        files,
                        names,
                        sync: BatchSync::Filesystem(FilesystemSync::start(
                            &self.io,
                            &self.temporary,
                        )),
                    }
                } else {
                    SyncBatch {
                        files: Vec::new(),
                        names,
                        sync: BatchSync::Files(ConcurrentSync::new(
                            &self.io,
                            files,
                            PAYLOAD_SYNC_THREADS,
                        )),
                    }
                });
                Ok(())
            };
            for (&(private_file, _), d) in dependencies.iter_mut() {
                let id = d.payload.file;
                let area = payload_area(private_file);
                let payload_name = disk_file_name(id);
                if self.exists(st, area, &payload_name)? {
                    continue;
                }
                let target = self.create(st, &payload_name)?;
                if let Some(buffer) = d.buffer {
                    self.write_file(st, &target, buffers[buffer].bytes)?;
                } else {
                    let source = d
                        .source
                        .and_then(|source| sources.get_mut(source))
                        .ok_or(Error::Logic("missing publication source"))?;
                    let total = d.payload.bytes;
                    let half = (staging.len() / 2) / source.alignment * source.alignment;
                    // With room for two pieces of 64 KiB or more, read one
                    // while the other is checksummed and written.
                    let mut crc = None;
                    if half >= 64 << 10 && total > half as u64 {
                        crc =
                            self.write_lanes(st, &target, source, total, staging, half, access)?;
                    }
                    let crc = match crc {
                        Some(crc) => crc,
                        None => {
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
                            crc
                        }
                    };
                    if d.payload.checksum != 0 && d.payload.checksum != crc {
                        return invalid();
                    }
                    d.payload.checksum = crc;
                }
                st.step(Step::PayloadWritten);
                written.files.push(target);
                written.names.push((area, payload_name));
                if written.files.len() == PAYLOAD_SYNC_BATCH {
                    start_sync(st, &mut written, &mut syncing, &mut syncfs_failed)?;
                }
            }
            start_sync(st, &mut written, &mut syncing, &mut syncfs_failed)?;
            finish_sync(st, &mut syncing, &mut syncfs_failed)?;
            self.sync(st, &self.temporary)?;
            st.step(Step::TemporaryDirectorySynced);
            self.sync(st, &self.chunks)?;
            st.step(Step::ChunkDirectorySynced);
            self.sync(st, &self.private_files)?;
            st.step(Step::DependenciesSynced);
            let final_manifest = {
                let mut index = lock(&self.index);
                let IndexState { entries, claims, .. } = &mut *index;
                let entry =
                    entries.last_mut().ok_or(Error::Logic("missing publication candidate"))?;
                if !entry.available {
                    return Err(Error::Runtime("checkpoint dependency quarantined".into()));
                }
                if streamed {
                    apply_checksums(Arc::make_mut(&mut entry.manifest), &dependencies, false);
                }
                // The payload bytes are durable and their checksums final;
                // the claim index joins them before the manifest names them.
                // A failure from here on rolls the registration back, and a
                // store that had already started writing its manifest
                // recovers from disk either way (Gufo #1593).
                index_claims(&self.ledger, claims, &entry.manifest, Some(&mut claims_registered))?;
                // Releases skip the candidate until it is durable.
                streamed.then(|| (entry.manifest.clone(), self.held(entry)))
            };
            if let Some((manifest, tokens)) = final_manifest {
                // The payload bytes are durable and their checksums final:
                // encode the one manifest into the storage reserved above.
                self.encode(&manifest, &tokens, &mut bytes)?;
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
            let entry =
                index.entries.last_mut().ok_or(Error::Logic("missing publication candidate"))?;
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
                st.recovery = Recovery::BeforeStream;
            }
            index.entries.pop();
            rollback_claims(&mut index.claims, &claims_registered);
            drop(index);
            // Conservatively keep every byte as an orphan once the manifest
            // may be durable. Recovery removes manifests durably before
            // payloads. Before that, no manifest refers to the payloads this
            // publication created, nor to its temporary manifest (existing
            // files were refused above, and publications are serialized):
            // remove them, so a later write of the same shared chunk, which
            // the persistence queue hands to a dependent, does not find it
            // taken. Outside the index lock, as retirement removes files.
            // Best effort: what stays is reclaimed as an orphan at startup
            // (Gufo #1549).
            if !manifest_attempted {
                let _ = self.remove(Area::Temporary, &name);
                for (&(private_file, _), d) in &dependencies {
                    if d.attested.is_some() || (d.buffer.is_none() && d.source.is_none()) {
                        continue;
                    }
                    let payload_name = disk_file_name(d.payload.file);
                    let _ = self.remove(Area::Temporary, &payload_name);
                    let _ = self.remove(payload_area(private_file), &payload_name);
                }
            }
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
            match self.io.read(&file, &mut bytes[offset..], ReadKind::Manifest) {
                Err(error) if error.kind() == ErrorKind::Interrupted => continue,
                Ok(n) if n != 0 => {
                    offset += n;
                    stats.manifest_bytes_read += n as u64;
                }
                _ => return invalid(),
            }
        }
        let plan = plan_metadata(&bytes)?;
        let (mut retained, tokens) = self.reserve_retained(&plan)?;
        let _validation = if plan.references != 0 {
            Some(charge(
                &self.ledger,
                plan.references
                    * (std::mem::size_of::<DiskFileId>() + 4 * std::mem::size_of::<usize>()),
            )?)
        } else {
            None
        };
        let mut manifest = decode_manifest(&bytes)?;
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
        let (tokens, token_count) = self.separate_tokens(&mut manifest, tokens)?;
        Ok(Discovered { manifest, availability, pin, metadata, tokens, token_count })
    }

    /// Lists one payload directory at startup (`ListPayloads`): counts
    /// every managed file and hands each to `referenced`, which says whether
    /// a manifest names it; the others are orphans.
    fn list_payloads(
        &self,
        private_file: bool,
        stats: &mut DiskStartupStats,
        listed: &mut Option<Vec<ListedOrphan>>,
        mut referenced: impl FnMut(&DiskFileId, &FileInfo) -> bool,
    ) -> Result<()> {
        let area = payload_area(private_file);
        for (name, info) in self.scan(area)? {
            let Some(id) = parse_name(&name) else {
                continue;
            };
            stats.managed_bytes = checked_add(stats.managed_bytes, info.size)?;
            if !referenced(&id, &info) {
                list_orphan(listed, area, id, &info);
            }
        }
        Ok(())
    }

    /// Rejects every side of a conflicting claim at startup: shared files
    /// must describe the same immutable lineage, range and layout; private
    /// bytes cannot be aliased; a checkpoint ID has one manifest. The
    /// payload directories' listing observes each distinct dependency once,
    /// with no stat per dependency (Gufo #1934); an owner whose dependency
    /// the listing does not show as a managed file of its size is rejected
    /// before the conflict checks, which only complete owners take part in.
    fn validate_references(
        &self,
        entries: &mut Vec<Entry>,
        stats: &mut DiskStartupStats,
        listed: &mut Option<Vec<ListedOrphan>>,
    ) -> Result<()> {
        if entries.is_empty() {
            for private_file in [false, true] {
                self.list_payloads(private_file, stats, listed, |_, _| false)?;
            }
            return Ok(());
        }
        let geometry = |c: &RecoveredClaim<'_>| -> Option<Geometry> {
            Some(Geometry::of(c.manifest?, c.descriptor?, c.payload?, c.first))
        };
        let mut decoded = 0u64;
        for entry in entries.iter() {
            decoded = checked_add(decoded, reference_count(&entry.manifest) as u64)?;
        }
        stats.dependency_references = decoded;
        // One temporary row per distinct dependency: first its filesystem
        // observation, then its borrowed canonical claim. The tables charge
        // themselves; this covers the two compact arrays. Working capacity,
        // released when recovery ends.
        let _working = charge(
            &self.ledger,
            checked_add(
                checked_multiply(entries.len() as u64, std::mem::size_of::<usize>() as u64 + 1)?,
                2 * 64,
            )? as usize,
        )?;
        let mut rejected = vec![false; entries.len()];
        {
            // Chunks, then private files: the two id namespaces.
            let mut tables =
                [RecoveredClaims::new(&self.ledger), RecoveredClaims::new(&self.ledger)];
            for entry in entries.iter() {
                for (private_file, p) in references(&entry.manifest) {
                    tables[usize::from(private_file)].insert(&p.file)?;
                }
            }
            // The directory listing is the observation: one per file. A
            // dependency the listing does not show as a regular file stays
            // unobserved, and rejects its owners below.
            for private_file in [false, true] {
                let table = &mut tables[usize::from(private_file)];
                self.list_payloads(private_file, stats, listed, |file, info| {
                    let Some(observed) = table.find(file) else {
                        return false;
                    };
                    observed.regular = info.managed();
                    observed.observed_bytes = info.size;
                    true
                })?;
            }
            stats.distinct_dependency_files = (tables[0].size() + tables[1].size()) as u64;
            stats.dependency_stats = stats.distinct_dependency_files;
            let mut checkpoints: Vec<usize> = Vec::with_capacity(entries.len());
            for (i, entry) in entries.iter().enumerate() {
                // Each reference is compared with the actual size, so a bad
                // claim cannot poison later compatible owners.
                for (private_file, p) in references(&entry.manifest) {
                    let observed = tables[usize::from(private_file)]
                        .find(&p.file)
                        .ok_or(Error::Logic("missing dependency observation"))?;
                    rejected[i] |= !observed.regular || observed.observed_bytes != p.bytes;
                }
                if rejected[i] {
                    continue;
                }
                checkpoints.push(i);
                let m = &entry.manifest;
                for c in &m.components {
                    let d = &c.descriptor;
                    let mut first = first_chunk_row(d, c.position.valid_rows);
                    let payloads = c.chunks.iter().map(|p| (false, p)).chain(
                        [&c.tail, &c.private_state].into_iter().flatten().map(|p| (true, p)),
                    );
                    for (private_file, p) in payloads {
                        let current = RecoveredClaim {
                            manifest: Some(m),
                            descriptor: Some(d),
                            payload: Some(p),
                            first,
                            ..RecoveredClaim::default()
                        };
                        let previous = tables[usize::from(private_file)]
                            .find(&p.file)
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
                rejected[i] = references(&entry.manifest).any(|(private_file, p)| {
                    tables[usize::from(private_file)].find(&p.file).is_some_and(|c| c.conflict)
                });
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
            .map(|entry| DiskReadPin { token: Some(entry.pin.clone()), epoch: entry.epoch })
            .unwrap_or_default()
    }

    fn retire(
        &self,
        st: &mut IoState,
        checkpoint: CheckpointId,
        epoch: u64,
    ) -> Result<DiskRetireResult> {
        Self::require_recovered(st)?;
        // The startup listing no longer knows what is referenced.
        st.listed_orphans = None;
        let (retired, gone) = {
            let mut index = lock(&self.index);
            let Some(position) =
                index.entries.iter().position(|entry| entry.manifest.checkpoint == checkpoint)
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
            let retired = index.entries.remove(position);
            // The entry's claims leave with it; a count that did not follow
            // hands the store to recovery.
            let (gone, missing) = unlink_claims(&mut index.claims, &retired.manifest);
            if missing {
                st.recovery = Recovery::Explicit;
            }
            (retired, gone)
        };
        let removed = (|| -> Result<()> {
            self.remove(Area::Manifests, &disk_file_name(retired.file))?;
            self.sync(st, &self.manifests)?;
            // A payload file is free when its last owner leaves: the claim
            // index counted the remaining owners as the entry came out of
            // the index, so a retirement answers from its own reference list
            // instead of consulting the rest of the tier (Gufo #1593). A
            // descendant inherits its ancestors' chunks, and their claims
            // have been holding the files. Unlinked in id order, as before:
            // the order is what the filesystem sees.
            for private_file in [false, true] {
                let mut files: Vec<DiskFileId> = gone
                    .iter()
                    .filter(|(kind, _)| *kind == private_file)
                    .map(|&(_, id)| id)
                    .collect();
                files.sort_unstable_by_key(disk_file_key);
                for id in files {
                    self.remove(payload_area(private_file), &disk_file_name(id))?;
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
            if st.recovery == Recovery::None {
                st.recovery = Recovery::BeforeStream;
            }
            return Err(error);
        }
        Ok(DiskRetireResult::Retired)
    }
}

/// One payload a publication depends on: the caller's claim, the buffer or
/// source that writes it, and what the claim index attests for it.
struct Dependency {
    payload: DiskPayload,
    buffer: Option<usize>,
    source: Option<usize>,
    attested: Option<DiskPayload>,
    inherited_checksum: bool,
}

impl Dependency {
    fn new(payload: DiskPayload) -> Self {
        Self { payload, buffer: None, source: None, attested: None, inherited_checksum: false }
    }
}

/// Sets every reference's checksum from its dependency: only inherited
/// checksums, or all of them once the sources were hashed.
fn apply_checksums(
    manifest: &mut DiskManifest,
    dependencies: &BTreeMap<PayloadKey, Dependency>,
    inherited_only: bool,
) {
    let apply = |private_file: bool, payload: &mut DiskPayload| {
        if let Some(d) = dependencies.get(&payload_key(private_file, &payload.file))
            && (!inherited_only || d.inherited_checksum)
        {
            payload.checksum = d.payload.checksum;
        }
    };
    for c in &mut manifest.components {
        for p in &mut c.chunks {
            apply(false, p);
        }
        for p in [&mut c.tail, &mut c.private_state].into_iter().flatten() {
            apply(true, p);
        }
    }
}

fn sync_startup(io: &Io, fd: &OwnedFd) -> Result<()> {
    io.sync(fd.as_fd()).map_err(|error| io_error("sync cache file/directory", error))
}

impl DiskStore {
    /// Opens (creating as needed) the store at `directory` with a budget of
    /// `budget_bytes` managed bytes, taking ownership of the directory.
    pub fn open(ledger: &ResourceLedger, directory: &Path, budget_bytes: u64) -> Result<Self> {
        Self::open_with(
            ledger,
            directory,
            budget_bytes,
            Io::default(),
            DiskTokenStorage::Manifest,
            None,
        )
    }

    /// As [`DiskStore::open`], keeping decoded tokens as `storage` says.
    /// `recovered` requires `Separate`: recovered entries then hand their
    /// tokens to it instead of holding them (Gufo #1476).
    pub fn open_with_token_storage(
        ledger: &ResourceLedger,
        directory: &Path,
        budget_bytes: u64,
        storage: DiskTokenStorage,
        recovered: Option<&mut DiskRecoveredTokens<'_>>,
    ) -> Result<Self> {
        if recovered.is_some() && storage != DiskTokenStorage::Separate {
            return Err(Error::InvalidArgument(
                "recovered disk tokens require separate token storage",
            ));
        }
        Self::open_with(ledger, directory, budget_bytes, Io::default(), storage, recovered)
    }

    /// As [`DiskStore::open`], with injected I/O faults and observations.
    #[cfg(feature = "testing")]
    pub fn open_with_faults(
        ledger: &ResourceLedger,
        directory: &Path,
        budget_bytes: u64,
        faults: Arc<super::io::IoFaults>,
    ) -> Result<Self> {
        Self::open_with_storage_and_faults(
            ledger,
            directory,
            budget_bytes,
            DiskTokenStorage::Manifest,
            faults,
        )
    }

    /// As [`DiskStore::open_with_faults`], keeping decoded tokens as
    /// `storage` says.
    #[cfg(feature = "testing")]
    pub fn open_with_storage_and_faults(
        ledger: &ResourceLedger,
        directory: &Path,
        budget_bytes: u64,
        storage: DiskTokenStorage,
        faults: Arc<super::io::IoFaults>,
    ) -> Result<Self> {
        Self::open_with(ledger, directory, budget_bytes, Io { faults: Some(faults) }, storage, None)
    }

    fn open_with(
        ledger: &ResourceLedger,
        directory: &Path,
        budget_bytes: u64,
        io: Io,
        token_storage: DiskTokenStorage,
        recovered: Option<&mut DiskRecoveredTokens<'_>>,
    ) -> Result<Self> {
        let metadata = charge(ledger, std::mem::size_of::<StoreShared>())?;
        let open_error = |error: io::Error| {
            io_error(&format!("open cache directory {}", directory.display()), error)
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
            io_released: Arc::new(Signal::new()),
            index: Mutex::new(IndexState { next_epoch: 1, ..IndexState::default() }),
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
            token_storage,
            _metadata: metadata,
        };
        shared.discover(recovered)?;
        Ok(Self { shared: Arc::new(shared), reclamation: Mutex::new(Reclamation::default()) })
    }

    /// A snapshot of the indexed checkpoints, sorted by manifest file at
    /// startup and in publication order after it.
    pub fn entries(&self) -> Vec<DurableEntry> {
        lock(&self.shared.index).entries.iter().map(Entry::view).collect()
    }

    /// The advisory use history of `id`, independently checksummed and
    /// budgeted: invalid or absent history reads as zero, except
    /// `used_at_seconds`: a record without it gives the manifest's
    /// modification time, the publication's (Gufo #2061).
    pub fn use_history(&self, id: CheckpointId) -> DiskUseHistory {
        let shared = &self.shared;
        let _io = shared.lock_io();
        let file = {
            let index = lock(&shared.index);
            match index.entries.iter().find(|e| e.manifest.checkpoint == id) {
                Some(entry) => entry.file,
                None => return DiskUseHistory::default(),
            }
        };
        let name = disk_file_name(file);
        let mut history = shared.read_use_history(id, &name);
        if history.used_at_seconds == 0 {
            // Records written before the wall-clock field, or lost to a
            // crash: the manifest was written once, at publication.
            if let Ok(manifest) = fsio::stat_at(&shared.manifests, &name)
                && manifest.managed()
            {
                history.used_at_seconds = (manifest.modified_ns / 1_000_000_000).max(1);
            }
        }
        history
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
            &DiskUseHistory { last_used: used, ..DiskUseHistory::default() },
        )
    }

    /// [`DiskStore::try_record_use`] with the whole history.
    pub fn try_record_use_history(&self, id: CheckpointId, history: &DiskUseHistory) -> bool {
        self.shared.try_record_use_at(id, history, None)
    }

    /// Initialized, retained manifest storage the RAM ledger holds (inputs,
    /// tokens, components and chunk references of every entry, including
    /// tokens a `Separate` store holds beside its manifests), for the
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
            let mut bytes = bytes;
            if let Some(held) = entry.tokens.as_ref().filter(|held| !held.tokens.is_empty()) {
                let tokens = held.tokens.len() * std::mem::size_of::<Token>();
                let charged = held._metadata.info().map(|info| info.bytes).unwrap_or(0);
                if !held._metadata.is_active() || tokens > charged {
                    return Err(Error::Logic("held tokens exceed their retained charge"));
                }
                bytes = bytes
                    .checked_add(tokens)
                    .ok_or(Error::Overflow("owned manifest storage overflows"))?;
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
        self.shared.lock_io().publication_stats
    }

    /// Publishes from host buffers the caller keeps admitted until return.
    pub fn publish(
        &self,
        manifest_file: DiskFileId,
        manifest: &DiskManifest,
        buffers: &[DiskWriteBuffer<'_>],
    ) -> Result<()> {
        let mut st = self.shared.lock_io();
        self.shared.publish(&mut st, manifest_file, manifest, buffers, &mut [], &mut [], None)
    }

    /// Publishes from sources through one caller-admitted staging piece; no
    /// payload-sized allocation. Waiting for the I/O lock honours `stop`: it
    /// sleeps until the lock is released or `stop` is requested, where Gufo
    /// retries every 1 ms.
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
            // Read before trying, so a release after the attempt ends the
            // wait below.
            let seen = self.shared.io_released.epoch();
            if stop.stop_requested() {
                if let Some(observation) = observation {
                    observation.io_lock_ns += nanoseconds(begin);
                }
                return Err(Error::Cancelled("cache publication cancelled"));
            }
            if let Some(guard) = self.shared.try_lock_io() {
                break guard;
            }
            self.shared.io_released.wait_or_stop(seen, stop, None);
        };
        let before = st.publication_stats;
        st.publication_stats.io_lock_ns += nanoseconds(begin);
        let result = (|| {
            if stop.stop_requested() {
                return Err(Error::Cancelled("cache publication cancelled"));
            }
            if st.recovery == Recovery::BeforeStream {
                // The failed job may have consumed its sources. Sweep under
                // the store lock before reading any of this new job's
                // sources; a failed sweep leaves the barrier in place for
                // the next job.
                self.shared.reclaim(&mut st)?;
                if stop.stop_requested() {
                    return Err(Error::Cancelled("cache publication cancelled"));
                }
            }
            self.shared.publish(&mut st, manifest_file, manifest, &[], sources, staging, access)
        })();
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
            pin: DiskReadPin { token: Some(entry.pin.clone()), epoch: entry.epoch },
            store: Arc::downgrade(&self.shared),
            token_count: entry.token_count,
            _metadata: entry.metadata.clone(),
        }))
    }

    /// Admitted metadata of an available durable checkpoint, without a pin.
    pub fn describe(&self, checkpoint: CheckpointId) -> Result<Option<Arc<DiskDescription>>> {
        let index = lock(&self.shared.index);
        let Some(entry_index) = index.entries.iter().position(|entry| {
            entry.durable && entry.available && entry.manifest.checkpoint == checkpoint
        }) else {
            return Ok(None);
        };
        let entry = &index.entries[entry_index];
        let metadata = charge(&self.shared.ledger, std::mem::size_of::<DiskDescription>() + 64)?;
        Ok(Some(Arc::new(DiskDescription {
            manifest: entry.manifest.clone(),
            _manifest_metadata: entry.metadata.clone(),
            availability: entry.availability.clone(),
            store: Arc::downgrade(&self.shared),
            entry_index,
            epoch: entry.epoch,
            token_count: entry.token_count,
            _metadata: metadata,
        })))
    }

    pub fn token_storage(&self) -> DiskTokenStorage {
        self.shared.token_storage
    }

    /// The tokens of the durable publication with this ID (and this epoch
    /// when nonzero): its `manifest().tokens` under `Manifest`, the held
    /// tokens under `Separate`. Empty when missing, retired, in flight or
    /// released. A linear scan of the entries under a short lock, like
    /// [`Self::describe`].
    pub fn tokens(&self, checkpoint: CheckpointId, epoch: u64) -> DiskTokens {
        self.shared.tokens(checkpoint, epoch)
    }

    /// `Separate`: frees the held tokens of that durable publication. An
    /// in-flight publication keeps its tokens until it is durable, as it
    /// still encodes them into its manifest. Idempotent; a no-op under
    /// `Manifest`.
    pub fn release_tokens(&self, checkpoint: CheckpointId) {
        let mut index = lock(&self.shared.index);
        for entry in &mut index.entries {
            if entry.durable && entry.manifest.checkpoint == checkpoint {
                entry.tokens = None;
            }
        }
    }

    /// [`Self::release_tokens`] of every durable publication.
    pub fn release_all_tokens(&self) {
        let mut index = lock(&self.shared.index);
        for entry in &mut index.entries {
            if entry.durable {
                entry.tokens = None;
            }
        }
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
        if let Ok(file) =
            fsio::open_at(self.shared.dir(area), &disk_file_name(payload.file), FileMode::Read)
            && fsio::stat(&file).is_ok_and(|info| info.managed())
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
            let opened =
                fsio::open_at(shared.dir(area), &disk_file_name(payload.file), FileMode::Read);
            let Ok(file) = opened else {
                return shared.dependency_failure(private_file, payload.file);
            };
            let before = match fsio::stat(&file) {
                Ok(info) if info.managed() && info.size == payload.bytes => info,
                _ => return shared.dependency_failure(private_file, payload.file),
            };
            let identity = FileIdentity { info: before, checksum: payload.checksum };
            stats.filesystem_ns += nanoseconds(begin);
            let key = payload_key(private_file, &payload.file);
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
                entry.availability.quarantined.store(true, std::sync::atomic::Ordering::Release);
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
        let mut st = self.shared.lock_io();
        Ok(self.shared.retire(&mut st, checkpoint, 0)? == DiskRetireResult::Retired)
    }

    /// As [`DiskStore::retire`] for one publication epoch, without waiting
    /// for a busy I/O lock.
    pub fn try_retire(&self, checkpoint: CheckpointId, epoch: u64) -> Result<DiskRetireResult> {
        let Some(mut st) = self.shared.try_lock_io() else {
            return Ok(DiskRetireResult::Busy);
        };
        self.shared.retire(&mut st, checkpoint, epoch)
    }

    /// Schedules orphan reclamation on a worker after complete startup
    /// discovery. A run's failure is reported by every
    /// [`DiskStore::wait_for_reclamation`] until this call, which clears it
    /// and schedules a new run; when no wait has reported it, this call
    /// reports it instead of scheduling (Gufo #1549).
    pub fn reclaim_orphans(&self) -> Result<()> {
        let mut reclamation = lock(&self.reclamation);
        reclamation.join();
        if let Some(error) = reclamation.error.take()
            && !std::mem::take(&mut reclamation.reported)
        {
            return Err(error);
        }
        let shared = self.shared.clone();
        let worker = std::thread::Builder::new()
            .name("cache-disk-reclaim".into())
            .spawn(move || {
                let mut st = shared.lock_io();
                shared.reclaim(&mut st)
            })
            .map_err(Error::Io)?;
        reclamation.worker = Some(worker);
        Ok(())
    }

    /// Waits for a scheduled reclamation; reports its failure, and keeps
    /// reporting it until the next [`DiskStore::reclaim_orphans`].
    pub fn wait_for_reclamation(&self) -> Result<()> {
        let mut reclamation = lock(&self.reclamation);
        reclamation.join();
        let error = reclamation.error.as_ref().map(Error::duplicate);
        if error.is_some() {
            reclamation.reported = true;
        }
        error.map_or(Ok(()), Err)
    }

    /// Called at every publication step, for crash tests.
    #[cfg(feature = "testing")]
    pub fn set_crash_hook(&self, hook: Box<dyn Fn(super::DiskPublicationStep) + Send + Sync>) {
        self.shared.lock_io().crash_hook = Some(hook);
    }

    /// Fails if the claim index of per-file owners drifted from a full walk
    /// of the store's entries (`CheckClaimsForTesting`, Gufo #1593).
    #[cfg(feature = "testing")]
    pub fn check_claims_for_testing(&self) -> Result<()> {
        let _io = self.shared.lock_io();
        lock(&self.shared.index).check_claims()
    }
}

impl Drop for DiskStore {
    fn drop(&mut self) {
        let _ = self.wait_for_reclamation();
    }
}

impl StoreShared {
    /// Startup discovery: managed bytes, manifests and their dependency
    /// sizes, reference conflicts, then a namespace barrier. Every managed
    /// directory is listed once: the listing gives the managed bytes, each
    /// dependency's size for [`Self::validate_references`] and the orphans
    /// for the first sweep, so a file is stat'ed once per start
    /// (Gufo #1934).
    fn discover(&self, mut recovered: Option<&mut DiskRecoveredTokens<'_>>) -> Result<()> {
        let mut stats = DiskStartupStats::default();
        let mut listed = Some(Vec::new());
        let list = |area: Area, stats: &mut DiskStartupStats| -> Result<_> {
            let mut files = Vec::new();
            for (name, info) in self.scan(area)? {
                if let Some(id) = parse_name(&name) {
                    stats.managed_bytes = checked_add(stats.managed_bytes, info.size)?;
                    files.push((id, info));
                }
            }
            Ok(files)
        };
        let manifest_files = list(Area::Manifests, &mut stats)?;
        let use_files = list(Area::Uses, &mut stats)?;
        // No manifest references a temporary: each is a publication that
        // never renamed.
        for (id, info) in list(Area::Temporary, &mut stats)? {
            list_orphan(&mut listed, Area::Temporary, id, &info);
        }
        let mut capacity = ResourceCharge::default();
        let mut entries: Vec<Entry> = Vec::new();
        if !manifest_files.is_empty() {
            capacity = charge(&self.ledger, manifest_files.len() * ENTRY_SLOT_BYTES)?;
            entries.reserve_exact(manifest_files.len());
        }
        let mut next_epoch = 1;
        for &(id, info) in &manifest_files {
            let name = disk_file_name(id);
            match self.read_manifest(&name, &info, &mut stats) {
                Ok(discovered) => {
                    let mut entry = Entry {
                        manifest: Arc::new(discovered.manifest),
                        file: id,
                        durable: true,
                        payload_verified: false,
                        available: true,
                        availability: discovered.availability,
                        epoch: next_epoch,
                        pin: discovered.pin,
                        metadata: discovered.metadata,
                        tokens: discovered.tokens,
                        token_count: discovered.token_count,
                    };
                    next_epoch += 1;
                    if let Some(recovered) = recovered.as_deref_mut() {
                        // Hand the tokens off now, so recovery holds one
                        // manifest's tokens at a time rather than every
                        // checkpoint's. The sink's failures are its own,
                        // never a rejected manifest.
                        let tokens = entry.tokens.take();
                        let held: &[Token] = tokens.as_ref().map_or(&[], |held| &held.tokens);
                        recovered(&entry.view(), held)?;
                    }
                    entries.push(entry);
                }
                Err(Error::InvalidArgument(_)) => stats.rejected_manifests += 1,
                Err(error) => return Err(error),
            }
        }
        let undecoded = stats.rejected_manifests;
        self.validate_references(&mut entries, &mut stats, &mut listed)?;
        // A manifest that did not decode names no payload, so the listing
        // already knows its orphans. One rejected for its references leaves
        // payload files only it named: the full sweep finds those.
        if stats.rejected_manifests != undecoded {
            listed = None;
        }
        if listed.is_some() {
            let mut live = IdSet::new();
            live.reserve(entries.len());
            for entry in &entries {
                live.insert(&entry.file);
            }
            // `uses/` is keyed by the manifest file id.
            for (area, files) in [(Area::Manifests, &manifest_files), (Area::Uses, &use_files)] {
                for (id, info) in files {
                    if !live.contains(id) {
                        list_orphan(&mut listed, area, *id, info);
                    }
                }
            }
        }

        // The claim index holds the surviving entries only: validation saw
        // every entry, rejected ones included, and a rejected first claim
        // must not become the row later publications agree with. Its
        // working map and charge are gone by now, so the rows do not stack
        // on their peak (Gufo #1593).
        let mut claims = Claims::default();
        for entry in &entries {
            index_claims(&self.ledger, &mut claims, &entry.manifest, None)?;
        }
        // Rejected manifests still own on-disk claims until durably
        // reclaimed; a new write could otherwise fill their missing
        // dependencies and resurrect conflicting checkpoints on restart.
        {
            let mut st = self.lock_io();
            if stats.rejected_manifests != 0 {
                st.recovery = Recovery::Explicit;
            }
            st.listed_orphans = listed;
        }
        // A process abort can leave unsynced renames or deletions in any
        // managed namespace. Persist it before exposing entries or spending
        // deletion credits.
        for area in [Area::Manifests, Area::Chunks, Area::Private, Area::Temporary] {
            sync_startup(&self.io, self.dir(area))?;
        }
        entries.sort_by_key(|entry| disk_file_key(&entry.file));
        *lock(&self.stats) = stats;
        let mut index = lock(&self.index);
        index.entries = entries;
        index._capacity = capacity;
        index.next_epoch = next_epoch;
        index.claims = claims;
        Ok(())
    }
}
