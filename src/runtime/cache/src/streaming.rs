//! Bounded transfers between cache storage, staging and the disk store
//! (`src/cache/streaming.{hpp,cpp}`, `prefetch_cursor.hpp`).
//!
//! [`StreamedStore`] owns one staging allocation, admitted at
//! initialization and leased per piece to writers and held by foreground
//! restores; optional yielding never holds staging or a stream.
//! [`PersistenceQueue`] runs one optional disk writer that yields to the
//! model for a bounded time and coalesces pending boundaries.
//!
//! Restores divide staging into pieces: reader threads read and check files
//! straight into them while the restoring thread copies earlier pieces into
//! the slot, each piece rewritten only after its copy settled. The disk
//! store writes from host byte slices, so writers gather pieces in a host
//! buffer of two pieces beside the (pinned) staging region.

use std::cell::{Cell, RefCell};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use crate::adapter::Adapter;
use crate::checkpoint::{CheckpointId, CheckpointPurpose};
use crate::completion::{Completion, CompletionSignal, Stream, StreamLease, TransferResult};
use crate::disk::{
    CompatibilityDigest, DiskComponent, DiskFileId, DiskManifest, DiskPayload,
    DiskPublicationStats, DiskReadStats, DiskSnapshot, DiskStagingAccess, DiskStore,
    DiskWriteSource,
};
use crate::error::{Error, Result};
use crate::ledger::{PersistencePin, ResourceCategory, ResourceCharge, ResourceLedger};
use crate::memory::Region;
use crate::signal::Signal;
use crate::slot::{self, BorrowedRows, RowPin};
use crate::stop::{self as stops, StopSource, StopToken, StopWake};
use crate::types::{ComponentDescriptor, ComponentPosition, Rows, Token, first_chunk_row};

/// Disk writes move two pieces at a time, reading one while writing the
/// other. A restore reads and checks files into [`DISK_RESTORE_READERS`]
/// pieces in parallel while it copies others out.
pub const DISK_STAGING_PIECE_BYTES: usize = 1 << 20;
pub const DISK_RESTORE_READERS: usize = 8;
pub const DEFAULT_DISK_STAGING_BYTES: usize = DISK_RESTORE_READERS * DISK_STAGING_PIECE_BYTES;
/// Files read from disk at once by a restore's read-ahead or a warm-up. One
/// thread reads the encrypted NVMe of the reference host at 0.8 GB/s; whole
/// 1 MiB files at 4 at a time 3.9 GB/s, 16 6.0 GB/s, 32 6.7 GB/s (measured).
pub const DISK_READS_IN_FLIGHT: usize = 16;
pub const PERSISTENCE_YIELD_LIMIT: Duration = Duration::from_millis(500);

thread_local! {
    static COPYING_BESIDE_DECODE: Cell<bool> = const { Cell::new(false) };
}

/// Marks the calling thread, for its lifetime, as running a restore's
/// copies beside decode. A runner that does so holds one around the copies,
/// so a provider can lease restore streams that never wait behind decode
/// work there ([`crate::resources::ComponentCacheResources::restore_beside_decode`])
/// and its faster shared ones elsewhere.
pub struct BesideDecodeScope {
    previous: bool,
    // Thread-bound: the mark belongs to the thread that set it.
    _thread: std::marker::PhantomData<*const ()>,
}

impl BesideDecodeScope {
    #[allow(clippy::new_without_default)]
    pub fn new() -> Self {
        Self {
            previous: COPYING_BESIDE_DECODE.with(|copying| copying.replace(true)),
            _thread: std::marker::PhantomData,
        }
    }
}

impl Drop for BesideDecodeScope {
    fn drop(&mut self) {
        COPYING_BESIDE_DECODE.with(|copying| copying.set(self.previous));
    }
}

/// Whether the calling thread is inside a [`BesideDecodeScope`].
pub fn copying_beside_decode() -> bool {
    COPYING_BESIDE_DECODE.with(Cell::get)
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

fn elapsed(start: Instant) -> u64 {
    start.elapsed().as_nanos() as u64
}

fn add(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b).ok_or(Error::InvalidArgument("transfer size overflow"))
}

fn multiply(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b).ok_or(Error::InvalidArgument("transfer size overflow"))
}

fn check_stop(stop: &StopToken) -> Result<()> {
    if stop.stop_requested() {
        return Err(Error::Cancelled("cache transfer cancelled"));
    }
    Ok(())
}

/// What a disk write yields to before each staging piece: it waits while
/// the model is busy, until `deadline` or a stop. Gufo polls `idle` every
/// 2 ms; this sleeps until `changed` announces that the model may have gone
/// idle, as a timed poll costs GPU clock on gfx1151.
#[derive(Clone, Copy)]
pub struct ModelYield<'a> {
    /// Whether the model is idle. Called without any lock of the writer but
    /// the disk store's I/O lock.
    pub idle: &'a (dyn Fn() -> bool + Sync),
    /// Notified after every change that may turn `idle` true.
    pub changed: &'a Arc<Signal>,
    /// From then on the write no longer yields.
    pub deadline: Option<Instant>,
}

impl ModelYield<'_> {
    fn wait(&self, stop: &StopToken) -> Result<()> {
        loop {
            // Read before checking, so a change after the check ends the
            // wait below.
            let seen = self.changed.epoch();
            if self.deadline.is_some_and(|deadline| Instant::now() >= deadline) || (self.idle)() {
                return Ok(());
            }
            check_stop(stop)?;
            self.changed.wait_or_stop(seen, stop, self.deadline);
        }
    }
}

/// Restores and observed-row captures move whole rows per staging piece; a
/// smaller staging budget can never restore a checkpoint of these
/// components.
pub fn minimum_staging_bytes(components: &[ComponentDescriptor]) -> usize {
    components.iter().filter(|d| d.kind.has_rows()).map(|d| d.row_bytes).fold(1, usize::max)
}

/// Allocates committed host staging of the requested size (pinned when the
/// backing provides it). Admission happens in [`StreamedStore::new`] before
/// the allocator is called.
pub type StagingAllocator = Arc<dyn Fn(usize) -> Result<Region> + Send + Sync>;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TransferTiming {
    pub allocator_ns: u64,
    pub stream_acquire_ns: u64,
    pub stream_wait_ns: u64,
    pub metadata_lock_ns: u64,
    pub filesystem_ns: u64,
    pub fsync_ns: u64,
    pub checksum_ns: u64,
    pub yield_ns: u64,
    pub bytes: u64,
    pub pieces: u64,
    pub staging_wait_ns: u64,
    pub io_lock_ns: u64,
}

impl TransferTiming {
    pub fn accumulate(&mut self, other: &TransferTiming) {
        self.allocator_ns += other.allocator_ns;
        self.stream_acquire_ns += other.stream_acquire_ns;
        self.stream_wait_ns += other.stream_wait_ns;
        self.metadata_lock_ns += other.metadata_lock_ns;
        self.filesystem_ns += other.filesystem_ns;
        self.fsync_ns += other.fsync_ns;
        self.checksum_ns += other.checksum_ns;
        self.yield_ns += other.yield_ns;
        self.bytes += other.bytes;
        self.pieces += other.pieces;
        self.staging_wait_ns += other.staging_wait_ns;
        self.io_lock_ns += other.io_lock_ns;
    }

    fn publication(&mut self, costs: &DiskPublicationStats) {
        self.filesystem_ns += costs.filesystem_ns;
        self.fsync_ns += costs.fsync_ns;
        self.checksum_ns += costs.checksum_ns;
        self.metadata_lock_ns += costs.metadata_lock_ns;
        self.io_lock_ns += costs.io_lock_ns;
    }
}

/// Waits for `completion`, charging the wait to `timing`.
fn settle(mut completion: Completion, timing: &mut TransferTiming) -> Result<()> {
    let start = Instant::now();
    let result = completion.wait();
    timing.stream_wait_ns += elapsed(start);
    if result != TransferResult::Succeeded {
        return Err(Error::Transfer("cache transfer failed"));
    }
    Ok(())
}

/// Copies host bytes between two regions.
fn copy_host(source: &Region, destination: &Region) -> Result<()> {
    if source.len() != destination.len() {
        return Err(Error::InvalidArgument("copy length mismatch"));
    }
    let mut written = Ok(());
    source.read(&mut |bytes| written = destination.copy_from(bytes))?;
    written
}

/// A transfer that holds a source pin until it settles.
struct PinnedRowSignal {
    // The completion drops (drains) before the pin releases the source.
    completion: Completion,
    _pin: RowPin,
}

impl CompletionSignal for PinnedRowSignal {
    fn ready(&self) -> bool {
        self.completion.ready()
    }

    fn wait(&mut self) -> TransferResult {
        self.completion.wait()
    }
}

/// Copies one piece of committed payload: offset into the payload, then the
/// destination piece of staging and a leased stream.
pub type SourceCopy =
    Box<dyn Fn(u64, &Region, &mut dyn Stream) -> Result<Completion> + Send + Sync>;

/// Copies a source view of rows (`source`) into staging (`destination`).
pub type CopyRows =
    Arc<dyn Fn(&Region, &Region, &mut dyn Stream) -> Result<Completion> + Send + Sync>;

enum Reader {
    Committed(SourceCopy),
    /// Backed rows read from their backing once preserved.
    Backed,
    /// Backed rows read live from the slot while still borrowed.
    Live(CopyRows),
    /// Discardable observed rows starting at `first_byte` of the view.
    Observed {
        first_byte: usize,
        copy: CopyRows,
    },
}

const DEPENDENCY_PENDING: u8 = 0;
const DEPENDENCY_WRITTEN: u8 = 1;
const DEPENDENCY_LOST: u8 = 2;

/// [`DependencyState::heir`] values besides a pending slot's index.
const NO_HEIR: usize = usize::MAX;
const INCOMING_HEIR: usize = usize::MAX - 1;

/// The state behind a [`PersistenceDependency`] (Gufo #1549).
struct DependencyState {
    file: DiskFileId,
    /// Set before `value` becomes written (release), read after (acquire).
    writer: AtomicU64,
    value: AtomicU8,
    // The rest is accessed only under the queue mutex; atomics give the
    // shared state interior mutability without `unsafe`.
    /// Set once the queue takes the source; a pending state stays held until
    /// it is written or lost.
    held: AtomicBool,
    /// Release scratch: the source is in a job being coalesced, displaced,
    /// discarded or failed, and the remaining job that inherits it (a
    /// pending slot, [`INCOMING_HEIR`] or [`NO_HEIR`]).
    releasing: AtomicBool,
    heir: AtomicUsize,
    /// How many queued jobs, and the incoming one, still require it.
    required: AtomicUsize,
}

impl DependencyState {
    fn written(&self) -> bool {
        self.value.load(Ordering::Acquire) == DEPENDENCY_WRITTEN
    }

    fn lost(&self) -> bool {
        self.value.load(Ordering::Acquire) == DEPENDENCY_LOST
    }

    /// Marks a pending state lost; written stays written.
    fn lose(&self) {
        let _ = self.value.compare_exchange(
            DEPENDENCY_PENDING,
            DEPENDENCY_LOST,
            Ordering::AcqRel,
            Ordering::Acquire,
        );
    }
}

/// A later job may reference a shared chunk file that an earlier queued job
/// still has to write. The writer's source hands out a dependency on that
/// file: pending until the queue publishes the writer, written after, and
/// lost once the source is dropped unwritten (a failed write, or a
/// discarded, coalesced or displaced job that no queued job needs the file
/// from). Such a job's source otherwise moves to the earliest remaining job
/// that requires it (Gufo #1549). The default is empty.
#[derive(Clone, Default)]
pub struct PersistenceDependency {
    state: Option<Arc<DependencyState>>,
}

impl PersistenceDependency {
    /// No dependency: a private file's.
    pub fn is_empty(&self) -> bool {
        self.state.is_none()
    }

    pub fn file(&self) -> DiskFileId {
        self.state.as_ref().map_or_else(DiskFileId::default, |state| state.file)
    }

    /// The checkpoint whose publication wrote the file; the default until
    /// written.
    pub fn writer(&self) -> CheckpointId {
        match &self.state {
            Some(state) if state.written() => CheckpointId(state.writer.load(Ordering::Relaxed)),
            _ => CheckpointId::default(),
        }
    }

    pub fn written(&self) -> bool {
        self.state.as_ref().is_some_and(|state| state.written())
    }

    pub fn lost(&self) -> bool {
        self.state.as_ref().is_some_and(|state| state.lost())
    }
}

/// One file of a durable checkpoint and where its bytes come from. Sources
/// retain immutable storage, assigned spill backing or discardable
/// observations. Backed borrowers wait for preservation before disk work
/// unless they read live pieces; live reads and observations pin one piece
/// until its transfer completes. Capture supplies private state and tails
/// before submitting a job. Dropping a source marks its unwritten
/// dependency lost.
pub struct PersistenceSource {
    reader: Reader,
    rows: Option<Arc<BorrowedRows>>,
    /// Retains the committed storage while the job is pending.
    _owner: Option<Region>,
    /// Taken when the queue admits the job.
    held_pin: PersistencePin,
    charge: ResourceCharge,
    live_reads: bool,
    private_file: bool,
    file: DiskFileId,
    bytes: u64,
    alignment: usize,
    /// Pinned bytes the owning job counted for this source (its capacity
    /// then).
    counted: usize,
    dependency: Option<Arc<DependencyState>>,
}

impl Drop for PersistenceSource {
    fn drop(&mut self) {
        if let Some(dependency) = &self.dependency {
            dependency.lose();
        }
    }
}

impl PersistenceSource {
    /// Committed immutable payload: `charge` owns `owner`'s allocation, and
    /// `copy` produces each piece.
    pub fn committed(
        private_file: bool,
        file: DiskFileId,
        bytes: u64,
        alignment: usize,
        charge: ResourceCharge,
        owner: Region,
        copy: SourceCopy,
    ) -> Result<Self> {
        if !charge.is_active() || alignment == 0 || !bytes.is_multiple_of(alignment as u64) {
            return Err(Error::InvalidArgument("invalid committed persistence source"));
        }
        let info = charge.info()?;
        if info.reserved
            || bytes > info.bytes as u64
            || (info.pool_backing && !info.assigned_backing)
        {
            return Err(Error::InvalidArgument("persistence source does not own its allocation"));
        }
        if !matches!(
            info.category,
            ResourceCategory::BackingMaterialized
                | ResourceCategory::PrivateState
                | ResourceCategory::PrivateTail
        ) {
            return Err(Error::InvalidArgument("persistence source is not committed payload"));
        }
        Ok(Self {
            reader: Reader::Committed(copy),
            rows: None,
            _owner: Some(owner),
            held_pin: PersistencePin::default(),
            charge,
            live_reads: false,
            private_file,
            file,
            bytes,
            alignment,
            counted: 0,
            dependency: None,
        })
    }

    /// A [`SourceCopy`] reading host bytes of `owner` without a device
    /// transfer.
    pub fn host_copy(owner: Region) -> SourceCopy {
        Box::new(move |offset, destination, _| {
            let offset = usize::try_from(offset)
                .map_err(|_| Error::InvalidArgument("invalid persistence piece"))?;
            copy_host(&owner.sub(offset, destination.len())?, destination)?;
            Ok(Completion::succeeded())
        })
    }

    /// Backed borrowed rows. Without `read_live`, the writer waits until slot
    /// preservation has copied them to their backing. With it, a piece still
    /// in the slot is read from there under a reader pin held through
    /// completion, so a busy or reused slot cannot hold the job back.
    pub fn borrowed(
        private_file: bool,
        file: DiskFileId,
        bytes: u64,
        alignment: usize,
        rows: Arc<BorrowedRows>,
        read_live: Option<CopyRows>,
    ) -> Result<Self> {
        if !rows.is_valid()
            || !rows.has_backing()
            || alignment == 0
            || !bytes.is_multiple_of(alignment as u64)
            || bytes > rows.bytes() as u64
        {
            return Err(Error::InvalidArgument("invalid borrowed persistence source"));
        }
        let reader = match read_live {
            Some(copy) if rows.source_view_bytes() as u64 >= bytes => Reader::Live(copy),
            _ => Reader::Backed,
        };
        Ok(Self {
            live_reads: matches!(reader, Reader::Live(_)),
            reader,
            rows: Some(rows),
            _owner: None,
            held_pin: PersistencePin::default(),
            charge: ResourceCharge::default(),
            private_file,
            file,
            bytes,
            alignment,
            counted: 0,
            dependency: None,
        })
    }

    /// Discardable live rows, for histories exceeding RAM. Reads pin exactly
    /// one staging piece through completion; mutation retires unread
    /// sources. No backing is assigned.
    pub fn observed(
        private_file: bool,
        file: DiskFileId,
        bytes: u64,
        alignment: usize,
        rows: Arc<BorrowedRows>,
        first_byte: usize,
        copy: CopyRows,
    ) -> Result<Self> {
        if !rows.is_valid()
            || rows.has_backing()
            || alignment == 0
            || !bytes.is_multiple_of(alignment as u64)
            || first_byte > rows.bytes()
            || bytes > (rows.bytes() - first_byte) as u64
        {
            return Err(Error::InvalidArgument("invalid observed persistence source"));
        }
        Ok(Self {
            reader: Reader::Observed { first_byte, copy },
            rows: Some(rows),
            _owner: None,
            held_pin: PersistencePin::default(),
            charge: ResourceCharge::default(),
            live_reads: false,
            private_file,
            file,
            bytes,
            alignment,
            counted: 0,
            dependency: None,
        })
    }

    pub fn file(&self) -> DiskFileId {
        self.file
    }

    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    /// The dependency later jobs take on this source's shared file; empty
    /// for private files. Call before submitting the job that owns the
    /// source (Gufo #1549).
    pub fn dependency(&mut self) -> PersistenceDependency {
        if self.private_file {
            return PersistenceDependency::default();
        }
        let file = self.file;
        let state = self.dependency.get_or_insert_with(|| {
            Arc::new(DependencyState {
                file,
                writer: AtomicU64::new(0),
                value: AtomicU8::new(DEPENDENCY_PENDING),
                held: AtomicBool::new(false),
                releasing: AtomicBool::new(false),
                heir: AtomicUsize::new(NO_HEIR),
                required: AtomicUsize::new(0),
            })
        });
        PersistenceDependency { state: Some(state.clone()) }
    }

    fn pin_persistence(&self) -> Result<PersistencePin> {
        match &self.rows {
            Some(rows) => rows.pin_persistence(),
            None => self.charge.pin_persistence(),
        }
    }

    fn capacity(&self) -> usize {
        match &self.rows {
            Some(rows) if rows.has_backing() => rows.bytes(),
            Some(_) => 0,
            None => self.charge.info().map_or(0, |info| info.bytes),
        }
    }

    /// Copies `destination.len()` bytes from `offset` into `destination`.
    fn read(
        &self,
        offset: u64,
        destination: &Region,
        stream: &mut dyn Stream,
    ) -> Result<Completion> {
        let start = usize::try_from(offset)
            .map_err(|_| Error::InvalidArgument("invalid persistence piece"))?;
        match &self.reader {
            Reader::Committed(copy) => copy(offset, destination, stream),
            Reader::Backed => {
                // Writes wait for preservation first; the owner refuses
                // retired or still-live rows, so this never reads a slot.
                let rows =
                    self.rows.as_ref().ok_or(Error::Logic("borrowed source without rows"))?;
                let owner = rows
                    .owner()?
                    .ok_or_else(|| Error::Runtime("borrowed persistence source retired".into()))?;
                copy_host(&owner.sub(start, destination.len())?, destination)?;
                Ok(Completion::succeeded())
            }
            Reader::Live(copy) => {
                // Preserved rows are read from their backing, the others from
                // the slot. Either way the pin keeps the bytes until the copy
                // completes.
                let rows =
                    self.rows.as_ref().ok_or(Error::Logic("borrowed source without rows"))?;
                let pin = rows.pin(&StopToken::none())?;
                let source = pin
                    .bytes()
                    .ok_or(Error::Logic("pinned rows have no readable view"))?
                    .sub(start, destination.len())?;
                if pin.location().is_none() {
                    copy_host(&source, destination)?;
                    return Ok(Completion::succeeded());
                }
                let completion = copy(&source, destination, stream)?;
                Ok(Completion::new(Box::new(PinnedRowSignal { completion, _pin: pin })))
            }
            Reader::Observed { first_byte, copy } => {
                if offset > self.bytes || destination.len() as u64 > self.bytes - offset {
                    return Err(Error::InvalidArgument("invalid observed persistence piece"));
                }
                let rows =
                    self.rows.as_ref().ok_or(Error::Logic("observed source without rows"))?;
                let pin = rows.pin(&StopToken::none())?;
                let source = pin
                    .bytes()
                    .ok_or(Error::Logic("pinned rows have no readable view"))?
                    .sub(first_byte + start, destination.len())?;
                let completion = copy(&source, destination, stream)?;
                Ok(Completion::new(Box::new(PinnedRowSignal { completion, _pin: pin })))
            }
        }
    }
}

/// Scheduling state of the restore readahead, protected by its mutex.
/// `offsets` holds one cumulative byte position per file and the total size
/// after the last file.
#[derive(Debug, Clone, Default)]
pub struct PrefetchCursor {
    next: usize,
    reader: usize,
}

impl PrefetchCursor {
    pub fn reading(&mut self, index: usize) {
        self.reader = index;
        // A reader can overtake helpers while they hint an earlier file.
        // Skip consumed files so the unsigned distance cannot underflow
        // (#877).
        self.next = self.next.max(self.reader);
    }

    pub fn ready(&self, offsets: &[u64], window: u64) -> bool {
        !offsets.is_empty()
            && self.next < offsets.len() - 1
            && offsets[self.next] - offsets[self.reader] < window
    }

    pub fn take(&mut self) -> usize {
        let next = self.next;
        self.next += 1;
        next
    }
}

/// One payload file the restore reads, in reading order.
struct PrefetchItem<'a> {
    private_file: bool,
    payload: &'a DiskPayload,
}

struct PrefetchState {
    cursor: PrefetchCursor,
    stopped: bool,
}

/// Cold checkpoints are thousands of small files, and one thread hinting
/// them in turn waits on each: 0.4 GB/s on gfx1151's NVMe against 3.2 GB/s
/// for four helpers and about 6 GB/s for [`DISK_READS_IN_FLIGHT`]
/// (measured). Helpers hint whole files up to a bounded byte window ahead
/// of the readers, which still read and check every file.
struct Prefetcher {
    state: Mutex<PrefetchState>,
    wake: Condvar,
    offsets: Vec<u64>,
}

const PREFETCH_WINDOW_BYTES: u64 = 256 << 20;

impl Prefetcher {
    fn new(items: &[PrefetchItem<'_>]) -> Self {
        let mut offsets = Vec::with_capacity(items.len() + 1);
        offsets.push(0);
        for item in items {
            offsets.push(offsets.last().copied().unwrap_or(0) + item.payload.bytes);
        }
        Self {
            state: Mutex::new(PrefetchState { cursor: PrefetchCursor::default(), stopped: false }),
            wake: Condvar::new(),
            offsets,
        }
    }

    /// The reader is about to read item `index`.
    fn reading(&self, index: usize) {
        lock(&self.state).cursor.reading(index);
        self.wake.notify_all();
    }

    fn stop(&self) {
        lock(&self.state).stopped = true;
        self.wake.notify_all();
    }

    fn run(&self, disk: &DiskStore, snapshot: &DiskSnapshot, items: &[PrefetchItem<'_>]) {
        loop {
            let index = {
                let mut state = lock(&self.state);
                loop {
                    if state.stopped {
                        return;
                    }
                    if state.cursor.ready(&self.offsets, PREFETCH_WINDOW_BYTES) {
                        break state.cursor.take();
                    }
                    state = self.wake.wait(state).unwrap_or_else(PoisonError::into_inner);
                }
            };
            let item = &items[index];
            // A hint only; the reader validates every dependency it reads.
            let _ = disk.prefetch_payload(
                snapshot,
                item.private_file,
                item.payload,
                item.payload.bytes,
            );
        }
    }
}

/// Stops the prefetch helpers when the restore leaves its scope, on every
/// path.
struct StopPrefetch<'a>(&'a Prefetcher);

impl Drop for StopPrefetch<'_> {
    fn drop(&mut self) {
        self.0.stop();
    }
}

/// The staging lease: held per piece by writers and for a whole restore.
/// `busy` is a leaf lock.
struct StagingLock {
    busy: Mutex<bool>,
    released: Condvar,
}

struct StagingGuard<'a> {
    lock: &'a StagingLock,
}

impl Drop for StagingGuard<'_> {
    fn drop(&mut self) {
        *lock(&self.lock.busy) = false;
        // Every waiter rechecks: one that leaves for its stop request must
        // not take the only notification.
        self.lock.released.notify_all();
    }
}

/// Ends a stop-aware wait for staging.
impl StopWake for StagingLock {
    fn wake(&self) {
        drop(lock(&self.busy));
        self.released.notify_all();
    }
}

impl StagingLock {
    fn new() -> Self {
        Self { busy: Mutex::new(false), released: Condvar::new() }
    }

    /// Waits for staging until its holder releases it or `stop` is
    /// requested; Gufo polls `stop` every 2 ms.
    fn acquire<'a>(
        self: &'a Arc<Self>,
        stop: &StopToken,
        timing: &mut TransferTiming,
    ) -> Result<StagingGuard<'a>> {
        let start = Instant::now();
        let result = (|| {
            let (mut busy, _) =
                stops::wait_until(&self.released, lock(&self.busy), stop, self, |busy| !*busy);
            check_stop(stop)?;
            *busy = true;
            Ok(StagingGuard { lock: self })
        })();
        timing.staging_wait_ns += elapsed(start);
        result
    }
}

/// One initialization-time staging allocation, leased by piece to writers
/// and held by foreground restores. The disk store, ledger and stream
/// provider outlive this object.
pub struct StreamedStore {
    disk: Arc<DiskStore>,
    lease: StreamLease,
    /// Optional stream classes of disk writes and restores; `None`, or an
    /// exhausted class, takes `lease`.
    write_lease: Option<StreamLease>,
    restore_lease: Option<StreamLease>,
    /// Restores divide staging into pieces of this size; writes use one.
    piece_bytes: usize,
    // Physical staging drops before its charge.
    staging: Region,
    staging_lock: Arc<StagingLock>,
    ledger: ResourceLedger,
    allocation_ns: u64,
    _staging_charge: ResourceCharge,
    _metadata: ResourceCharge,
}

impl StreamedStore {
    /// With pieces of [`DISK_STAGING_PIECE_BYTES`].
    pub fn new(
        ledger: &ResourceLedger,
        disk: Arc<DiskStore>,
        staging_bytes: usize,
        allocator: StagingAllocator,
        lease: StreamLease,
    ) -> Result<Self> {
        Self::with_pieces(ledger, disk, staging_bytes, DISK_STAGING_PIECE_BYTES, allocator, lease)
    }

    /// Restores divide `staging_bytes` into pieces of `piece_bytes` (see
    /// [`DISK_RESTORE_READERS`]); writes use one.
    pub fn with_pieces(
        ledger: &ResourceLedger,
        disk: Arc<DiskStore>,
        staging_bytes: usize,
        piece_bytes: usize,
        allocator: StagingAllocator,
        lease: StreamLease,
    ) -> Result<Self> {
        let metadata =
            ledger.reserve(ResourceCategory::Metadata, std::mem::size_of::<Self>())?.convert()?;
        if staging_bytes == 0 || piece_bytes == 0 {
            return Err(Error::InvalidArgument("invalid streaming configuration"));
        }
        let start = Instant::now();
        let mut admission = ledger.reserve(ResourceCategory::TransferStaging, staging_bytes)?;
        // The allocation drops before its admission on failure.
        let staging = allocator(staging_bytes)?;
        if staging.len() != staging_bytes || !staging.is_host() {
            return Err(Error::InvalidArgument("staging allocator returned wrong capacity"));
        }
        let staging_charge = admission.convert()?;
        Ok(Self {
            disk,
            lease,
            write_lease: None,
            restore_lease: None,
            piece_bytes,
            staging,
            staging_lock: Arc::new(StagingLock::new()),
            ledger: ledger.clone(),
            allocation_ns: elapsed(start),
            _staging_charge: staging_charge,
            _metadata: metadata,
        })
    }

    /// With the default staging, [`DEFAULT_DISK_STAGING_BYTES`].
    pub fn with_default_staging(
        ledger: &ResourceLedger,
        disk: Arc<DiskStore>,
        allocator: StagingAllocator,
        lease: StreamLease,
    ) -> Result<Self> {
        Self::new(ledger, disk, DEFAULT_DISK_STAGING_BYTES, allocator, lease)
    }

    pub fn staging_bytes(&self) -> usize {
        self.staging.len()
    }

    pub fn startup_allocator_nanoseconds(&self) -> u64 {
        self.allocation_ns
    }

    pub fn disk(&self) -> &Arc<DiskStore> {
        &self.disk
    }

    /// Optional stream classes for disk writes and restores; `None` keeps
    /// the constructor's lease. Set before the first write or restore.
    pub fn set_stream_classes(&mut self, write: Option<StreamLease>, restore: Option<StreamLease>) {
        self.write_lease = write;
        self.restore_lease = restore;
    }

    fn stream(
        &self,
        timing: &mut TransferTiming,
        preferred: Option<&StreamLease>,
    ) -> Result<Box<dyn Stream>> {
        let start = Instant::now();
        // A busy stream class falls back to the shared pool rather than wait.
        let stream = preferred.and_then(|lease| lease()).or_else(|| (self.lease)());
        timing.stream_acquire_ns += elapsed(start);
        stream.ok_or(Error::Exhausted)
    }

    /// Publishes `manifest` with the payload of `sources`. Preservation runs
    /// independently through slot guards and idle workers; this never holds
    /// staging, a stream, publication locks or a live source pin while
    /// waiting, so a foreground restore can preempt it. `model_idle` gates
    /// each piece. Waiting for a borrowed source's preservation sleeps until
    /// a slot announces a preservation transition, where Gufo polls every
    /// 1 ms.
    pub fn write(
        &self,
        file: DiskFileId,
        manifest: &DiskManifest,
        sources: &mut [PersistenceSource],
        timing: &mut TransferTiming,
        stop: &StopToken,
        model_idle: Option<ModelYield<'_>>,
    ) -> Result<()> {
        check_stop(stop)?;
        let preservation_start = Instant::now();
        for source in sources.iter() {
            let Some(rows) = source.rows.as_ref().filter(|rows| rows.has_backing()) else {
                continue;
            };
            if source.live_reads {
                continue;
            }
            loop {
                // Read before checking the rows, so a transition after the
                // check ends the wait below.
                let epoch = slot::preservation_epoch();
                check_stop(stop)?;
                if !rows.is_valid() {
                    return Err(Error::Runtime("borrowed persistence source retired".into()));
                }
                if rows.preservation_failed() {
                    return Err(Error::Runtime("borrowed persistence source spill failed".into()));
                }
                if rows.location().is_none() {
                    break;
                }
                slot::wait_for_preservation_or_stop(epoch, stop);
            }
        }
        timing.yield_ns += elapsed(preservation_start);
        let start = Instant::now();
        let observed = Mutex::new(TransferTiming::default());
        let result = self.publish(file, manifest, sources, &observed, start, stop, model_idle);
        timing.accumulate(&observed.into_inner().unwrap_or_else(PoisonError::into_inner));
        result
    }

    #[allow(clippy::too_many_arguments)]
    fn publish(
        &self,
        file: DiskFileId,
        manifest: &DiskManifest,
        sources: &mut [PersistenceSource],
        timing: &Mutex<TransferTiming>,
        start: Instant,
        stop: &StopToken,
        model_idle: Option<ModelYield<'_>>,
    ) -> Result<()> {
        let prepared = (|| -> Result<_> {
            let reservation = self.ledger.reserve(
                ResourceCategory::Metadata,
                add(
                    128,
                    multiply(
                        sources.len(),
                        std::mem::size_of::<DiskWriteSource<'_>>()
                            + std::mem::size_of::<PersistencePin>()
                            + 64,
                    )?,
                )?,
            )?;
            let mut pins = Vec::with_capacity(sources.len());
            for source in sources.iter() {
                pins.push(source.pin_persistence()?);
            }
            Ok((reservation, pins))
        })();
        let (_reservation, _pins) = match prepared {
            Ok(prepared) => prepared,
            Err(error) => {
                lock(timing).allocator_ns += elapsed(start);
                return Err(error);
            }
        };
        let piece = Mutex::new(None::<StagingGuard<'_>>);
        let acquire = || -> Result<()> {
            check_stop(stop)?;
            if let Some(model) = &model_idle {
                let yield_start = Instant::now();
                let waited = model.wait(stop);
                lock(timing).yield_ns += elapsed(yield_start);
                waited?;
            }
            let mut costs = TransferTiming::default();
            let guard = self.staging_lock.acquire(stop, &mut costs);
            lock(timing).accumulate(&costs);
            *lock(&piece) = Some(guard?);
            Ok(())
        };
        let release = || {
            lock(&piece).take();
        };
        let access = DiskStagingAccess { acquire: &acquire, release: &release };
        let mut writes: Vec<DiskWriteSource<'_>> = Vec::with_capacity(sources.len());
        for source in sources.iter() {
            writes.push(DiskWriteSource {
                private_file: source.private_file,
                file: source.file,
                bytes: source.bytes,
                read: Box::new(move |offset, piece: &Region| {
                    check_stop(stop)?;
                    let mut costs = TransferTiming::default();
                    let result = (|| {
                        let mut stream = self.stream(&mut costs, self.write_lease.as_ref())?;
                        settle(source.read(offset, piece, stream.as_mut())?, &mut costs)?;
                        check_stop(stop)?;
                        costs.bytes += piece.len() as u64;
                        costs.pieces += 1;
                        Ok(())
                    })();
                    lock(timing).accumulate(&costs);
                    result
                }),
                alignment: source.alignment,
            });
        }
        // Writes use two pieces of staging, reading one while the other is
        // checksummed and written, and still release the staging access and
        // recheck `model_idle` every two pieces for foreground restores
        // (Gufo #1549).
        let staging = self.staging.prefix(self.staging.len().min(2 * self.piece_bytes))?;
        lock(timing).allocator_ns += elapsed(start);
        let mut costs = DiskPublicationStats::default();
        let published = self.disk.publish_stream(
            file,
            manifest,
            &mut writes,
            &staging,
            Some(&mut costs),
            Some(&access),
            stop,
        );
        lock(timing).publication(&costs);
        drop(writes);
        release();
        published.map(|_| ())
    }

    /// Restores checkpoint `id` into `slot`. Every dependency validates
    /// before the slot becomes executable. On failure the slot is
    /// invalidated first; `dependency_failed` then runs only for filesystem
    /// or checksum failures, and `fallback` unless cancelled. Returns false
    /// on any failure; an error only when the slot cannot be invalidated.
    #[allow(clippy::too_many_arguments)]
    pub fn restore<A: Adapter + ?Sized>(
        &self,
        id: CheckpointId,
        expected_compatibility: CompatibilityDigest,
        adapter: &A,
        slot: &mut A::Slot,
        timing: &mut TransferTiming,
        stop: &StopToken,
        fallback: Option<RestoreFallback<'_, A::Slot>>,
        dependency_failed: Option<DependencyFailed<'_>>,
    ) -> Result<bool> {
        self.restore_with(
            id,
            expected_compatibility,
            adapter,
            slot,
            timing,
            stop,
            fallback,
            dependency_failed,
            None,
        )
    }

    /// [`StreamedStore::restore`] with its copy phase run by `run_copies`;
    /// `begin_restore`, `validate` and `invalidate` stay on the calling
    /// thread, and `None` runs the copies there too.
    #[allow(clippy::too_many_arguments)]
    pub fn restore_with<A: Adapter + ?Sized>(
        &self,
        id: CheckpointId,
        expected_compatibility: CompatibilityDigest,
        adapter: &A,
        slot: &mut A::Slot,
        timing: &mut TransferTiming,
        stop: &StopToken,
        fallback: Option<RestoreFallback<'_, A::Slot>>,
        dependency_failed: Option<DependencyFailed<'_>>,
        run_copies: Option<RestoreCopyRunner<'_>>,
    ) -> Result<bool> {
        let mut failed: Option<(bool, DiskFileId)> = None;
        let restored = self.restore_into(
            id,
            expected_compatibility,
            adapter,
            slot,
            timing,
            stop,
            &mut failed,
            run_copies,
        );
        if restored.is_ok() {
            return Ok(true);
        }
        // Every completion settled before unwinding. A failed begin_restore
        // may also have disabled execution, so invalidate in every case.
        if !adapter.invalidate(slot) {
            return Err(Error::Logic("cannot invalidate failed disk restore"));
        }
        if let (Some((private_file, file)), Some(callback)) = (failed, dependency_failed) {
            callback(private_file, file);
        }
        if !stop.stop_requested()
            && let Some(fallback) = fallback
        {
            fallback(slot);
        }
        Ok(false)
    }

    #[allow(clippy::too_many_arguments)]
    fn restore_into<A: Adapter + ?Sized>(
        &self,
        id: CheckpointId,
        expected_compatibility: CompatibilityDigest,
        adapter: &A,
        slot: &mut A::Slot,
        timing: &mut TransferTiming,
        stop: &StopToken,
        failed: &mut Option<(bool, DiskFileId)>,
        run_copies: Option<RestoreCopyRunner<'_>>,
    ) -> Result<()> {
        let _guard = self.staging_lock.acquire(stop, timing)?;
        let start = Instant::now();
        let snapshot = self.disk.open_snapshot(id);
        timing.metadata_lock_ns += elapsed(start);
        let snapshot = snapshot?.ok_or_else(|| Error::Runtime("missing disk checkpoint".into()))?;
        let manifest = snapshot.manifest();
        let capabilities = adapter.capabilities();
        if manifest.compatibility != expected_compatibility
            || !capabilities.continuation
            || !capabilities.persistent_encoding
            || adapter.components().len() != manifest.components.len()
        {
            return Err(Error::InvalidArgument("unsupported checkpoint adapter"));
        }
        let _metadata = self.ledger.reserve(
            ResourceCategory::Metadata,
            multiply(manifest.components.len(), std::mem::size_of::<ComponentPosition>())?,
        )?;
        let mut positions = Vec::with_capacity(manifest.components.len());
        for c in &manifest.components {
            let matches =
                adapter.components().iter().find(|d| d.id == c.descriptor.id).is_some_and(|d| {
                    d.layout_version == c.descriptor.layout_version
                        && d.kind == c.descriptor.kind
                        && d.row_bytes == c.descriptor.row_bytes
                        && d.rows_per_chunk == c.descriptor.rows_per_chunk
                        && d.state_bytes == c.descriptor.state_bytes
                        && d.window_rows == c.descriptor.window_rows
                        && !(d.kind.has_rows() && d.row_bytes > self.staging.len())
                });
            if !matches {
                return Err(Error::InvalidArgument("checkpoint component layout mismatch"));
            }
            positions.push(c.position);
        }
        check_stop(stop)?;
        adapter.begin_restore(slot, &positions)?;
        let mut items = Vec::new();
        for c in &manifest.components {
            items.extend(
                c.chunks.iter().map(|payload| PrefetchItem { private_file: false, payload }),
            );
            items.extend(c.tail.iter().map(|payload| PrefetchItem { private_file: true, payload }));
            items.extend(
                c.private_state.iter().map(|payload| PrefetchItem { private_file: true, payload }),
            );
        }
        let prefetch = Prefetcher::new(&items);
        // Plan the copies first, exactly as one staging piece would gather
        // them: adjacent row files that fit a piece form one unit; a larger
        // row file or a private state is copied in units of one piece.
        let pieces =
            StagingPieces::divide(self.staging.len(), self.piece_bytes, adapter.components());
        let plan = RestorePlan::new(manifest, &pieces);
        let disk = self.disk.as_ref();
        let pipeline = RestorePipeline::new(plan.units.len(), plan.items.len(), &pieces);
        let reader = RestoreReader {
            store: self,
            snapshot: &snapshot,
            plan: &plan,
            pieces,
            prefetch: &prefetch,
            pipeline: &pipeline,
            stop,
        };
        let mut copies = RestoreCopies {
            store: self,
            adapter,
            slot: &mut *slot,
            manifest,
            plan: &plan,
            pieces,
            pipeline: &pipeline,
            lanes: (0..pieces.lanes).map(|_| None).collect(),
            outstanding: VecDeque::with_capacity(pieces.lanes),
            timing: &mut *timing,
            stop,
        };
        let mut copy_phase = || {
            std::thread::scope(|scope| -> Result<()> {
                let _stop_helpers = StopPrefetch(&prefetch);
                for _ in 0..DISK_READS_IN_FLIGHT {
                    let (prefetch, snapshot, items) = (&prefetch, &snapshot, &items);
                    scope.spawn(move || prefetch.run(disk, snapshot, items));
                }
                // Readers read and check items into their own pieces while this
                // thread submits the copies in order: one reader read, checked
                // and copied a piece at a time, so a 2.47 GB restore spent 474 ms
                // reading, 135 ms checking and 161 ms waiting for copies one
                // after another.
                let result = if pipeline.threaded() {
                    let _stop_readers = StopReaders(&pipeline);
                    for _ in 0..pipeline.threads {
                        let reader = &reader;
                        scope.spawn(move || reader.run());
                    }
                    copies.submit_in_order()
                } else {
                    // Without readers this thread reads every item itself and
                    // submits each unit as soon as it is read.
                    (0..plan.items.len())
                        .try_for_each(|item| reader.read_item(item, &mut copies))
                        .and_then(|()| copies.finish())
                };
                // Every exit, failures included: no copy reads staging once
                // this returns; the readers stop and join with the scope.
                pipeline.stop();
                copies.drain();
                result
            })
        };
        let copied = match run_copies {
            Some(run) => run(&mut copy_phase),
            None => copy_phase(),
        };
        drop(copies);
        timing.filesystem_ns += pipeline.filesystem_ns.load(Ordering::Relaxed);
        timing.checksum_ns += pipeline.checksum_ns.load(Ordering::Relaxed);
        if let Err(error) = copied {
            *failed = pipeline.failed_file();
            return Err(error);
        }
        check_stop(stop)?;
        if !adapter.validate(slot, &positions)? {
            return Err(Error::Runtime("checkpoint position validation failed".into()));
        }
        Ok(())
    }
}

/// Runs a restore's copy phase: the file reads, checks and the adapter's
/// `copy_rows_in` and `load_private_piece` calls with their completions, no
/// other adapter call. It may run `copies` on another thread and do other
/// work meanwhile, but returns only once `copies` has, with its result.
pub type RestoreCopyRunner<'a> =
    &'a mut dyn FnMut(&mut (dyn FnMut() -> Result<()> + Send)) -> Result<()>;

/// Runs after a failed restore invalidated the slot, unless cancelled: the
/// caller's cold path on the same slot.
pub type RestoreFallback<'a, S> = &'a mut dyn FnMut(&mut S);

/// Runs after invalidation, before the fallback, for a filesystem or
/// checksum failure of one dependency (private file, file ID); it can
/// quarantine reverse dependencies.
pub type DependencyFailed<'a> = &'a mut dyn FnMut(bool, DiskFileId);

/// How a restore divides staging: `lanes` pieces of `bytes` that readers
/// fill in turn. Staging too small for two pieces, or rows wider than one,
/// keeps a single piece read and copied one at a time on the restoring
/// thread.
#[derive(Debug, Clone, Copy)]
struct StagingPieces {
    bytes: usize,
    lanes: usize,
    readers: usize,
}

impl StagingPieces {
    fn divide(staging: usize, piece: usize, components: &[ComponentDescriptor]) -> Self {
        if staging < piece.saturating_mul(2) || minimum_staging_bytes(components) > piece {
            return Self { bytes: staging, lanes: 1, readers: 0 };
        }
        let lanes = staging / piece;
        Self { bytes: piece, lanes, readers: lanes.min(DISK_RESTORE_READERS) }
    }

    /// The staging piece unit `unit` is read into.
    fn lane(&self, staging: &Region, unit: usize) -> Result<Region> {
        staging.sub(unit % self.lanes * self.bytes, self.bytes)
    }
}

/// One payload file of a restore item, with its read-ahead position.
struct PlanFile<'m> {
    private_file: bool,
    payload: &'m DiskPayload,
    prefetch: usize,
}

/// What one reader reads at a time: a group of adjacent small row files
/// into one unit, or one larger file piece by piece into successive units.
struct PlanItem<'m> {
    files: Vec<PlanFile<'m>>,
    unit: usize,
    capacity: usize,
    /// One file read in pieces of `capacity`, one unit each.
    pieces: bool,
}

/// One copy into the slot: at most one staging piece.
struct PlanUnit {
    component: usize,
    first: Rows,
    offset: u64,
    bytes: usize,
    private_state: bool,
}

struct RestorePlan<'m> {
    items: Vec<PlanItem<'m>>,
    units: Vec<PlanUnit>,
}

impl<'m> RestorePlan<'m> {
    fn new(manifest: &'m DiskManifest, pieces: &StagingPieces) -> Self {
        let mut plan = Self { items: Vec::new(), units: Vec::new() };
        let mut prefetch = 0;
        for (ci, c) in manifest.components.iter().enumerate() {
            let mut first = first_chunk_row(&c.descriptor, c.position.valid_rows);
            let capacity = if c.descriptor.kind.has_rows() {
                pieces.bytes / c.descriptor.row_bytes * c.descriptor.row_bytes
            } else {
                pieces.bytes
            };
            let mut open: Option<usize> = None;
            let mut add = |private_file: bool, payload: &'m DiskPayload, private_state: bool| {
                if let Some(item) = open
                    && (private_state
                        || payload.bytes
                            > (capacity - plan.units[plan.items[item].unit].bytes) as u64)
                {
                    open = None;
                }
                if !private_state && payload.bytes <= capacity as u64 {
                    let item = *open.get_or_insert_with(|| {
                        plan.items.push(PlanItem {
                            files: Vec::new(),
                            unit: plan.units.len(),
                            capacity,
                            pieces: false,
                        });
                        plan.units.push(PlanUnit {
                            component: ci,
                            first,
                            offset: 0,
                            bytes: 0,
                            private_state: false,
                        });
                        plan.items.len() - 1
                    });
                    plan.items[item].files.push(PlanFile { private_file, payload, prefetch });
                    let unit = plan.items[item].unit;
                    plan.units[unit].bytes += payload.bytes as usize;
                    if plan.units[unit].bytes == capacity {
                        open = None;
                    }
                } else {
                    let piece = if private_state { pieces.bytes } else { capacity };
                    plan.items.push(PlanItem {
                        files: vec![PlanFile { private_file, payload, prefetch }],
                        unit: plan.units.len(),
                        capacity: piece,
                        pieces: true,
                    });
                    let mut offset = 0;
                    while offset < payload.bytes {
                        plan.units.push(PlanUnit {
                            component: ci,
                            first,
                            offset,
                            bytes: (piece as u64).min(payload.bytes - offset) as usize,
                            private_state,
                        });
                        offset += piece as u64;
                    }
                }
                if !private_state {
                    first += payload.bytes / c.descriptor.row_bytes as u64;
                }
                prefetch += 1;
            };
            for chunk in &c.chunks {
                add(false, chunk, false);
            }
            if let Some(tail) = &c.tail {
                add(true, tail, false);
            }
            if let Some(private_state) = &c.private_state {
                add(true, private_state, true);
            }
        }
        plan
    }
}

struct PipelineState {
    /// Per unit: its lane holds its bytes.
    read: Vec<bool>,
    /// Per lane: the next unit that may use it.
    next_lane: Vec<usize>,
    next_item: usize,
    abort: bool,
    error: Option<Error>,
    failed: Option<(bool, DiskFileId)>,
}

/// The lanes a restore's readers fill and its restoring thread copies out:
/// unit `u` takes lane `u % lanes` once the copy out of that lane for unit
/// `u - lanes` has settled, so a piece is never rewritten while a transfer
/// reads it. Only the restoring thread calls the adapter or waits for
/// copies; readers touch files and staging alone.
struct RestorePipeline {
    state: Mutex<PipelineState>,
    wake: Condvar,
    items: usize,
    threads: usize,
    filesystem_ns: AtomicU64,
    checksum_ns: AtomicU64,
}

impl RestorePipeline {
    fn new(units: usize, items: usize, pieces: &StagingPieces) -> Self {
        Self {
            state: Mutex::new(PipelineState {
                read: vec![false; units],
                next_lane: (0..pieces.lanes).collect(),
                next_item: 0,
                abort: false,
                error: None,
                failed: None,
            }),
            wake: Condvar::new(),
            items,
            threads: pieces.readers.min(items),
            filesystem_ns: AtomicU64::new(0),
            checksum_ns: AtomicU64::new(0),
        }
    }

    fn threaded(&self) -> bool {
        self.threads != 0
    }

    fn observe(&self, costs: &DiskReadStats) {
        self.filesystem_ns.fetch_add(costs.filesystem_ns, Ordering::Relaxed);
        self.checksum_ns.fetch_add(costs.checksum_ns, Ordering::Relaxed);
    }

    fn fail(&self, error: Error) {
        let mut state = lock(&self.state);
        if state.error.is_none() {
            state.error = Some(error);
        }
        state.abort = true;
        drop(state);
        self.wake.notify_all();
    }

    fn failed(&self, private_file: bool, file: DiskFileId) {
        lock(&self.state).failed.get_or_insert((private_file, file));
    }

    fn failed_file(&self) -> Option<(bool, DiskFileId)> {
        lock(&self.state).failed
    }

    /// Stops the readers at their next wait.
    fn stop(&self) {
        lock(&self.state).abort = true;
        self.wake.notify_all();
    }

    /// The next item a reader takes, until every item is taken or the
    /// restore stops.
    fn next_item(&self) -> Option<usize> {
        let mut state = lock(&self.state);
        if state.abort || state.next_item >= self.items {
            return None;
        }
        state.next_item += 1;
        Some(state.next_item - 1)
    }

    fn lane_free(&self, unit: usize) -> bool {
        let state = lock(&self.state);
        state.next_lane[unit % state.next_lane.len()] == unit
    }

    /// Reader side: blocks until `unit`'s lane is free.
    fn wait_lane(&self, unit: usize) -> Result<()> {
        let mut state = lock(&self.state);
        let lane = unit % state.next_lane.len();
        while !state.abort && state.next_lane[lane] != unit {
            state = self.wake.wait(state).unwrap_or_else(PoisonError::into_inner);
        }
        if state.abort {
            return Err(Error::Cancelled("cache transfer cancelled"));
        }
        Ok(())
    }

    /// Reader side: `unit`'s lane holds its bytes.
    fn mark_read(&self, unit: usize) {
        lock(&self.state).read[unit] = true;
        self.wake.notify_all();
    }

    /// The copy out of `unit`'s lane settled: the lane takes the unit one
    /// round later.
    fn settled(&self, unit: usize) {
        let mut state = lock(&self.state);
        let lanes = state.next_lane.len();
        state.next_lane[unit % lanes] = unit + lanes;
        drop(state);
        self.wake.notify_all();
    }
}

/// Stops a restore's readers when the copies leave their scope, on every
/// path.
struct StopReaders<'a>(&'a RestorePipeline);

impl Drop for StopReaders<'_> {
    fn drop(&mut self) {
        self.0.stop();
    }
}

/// Where a reader's units go: the threaded pipeline, or straight to the
/// restoring thread's copies.
trait ReadSide {
    /// Blocks until `unit`'s lane is free.
    fn wait_lane(&mut self, unit: usize) -> Result<()>;
    /// `unit`'s lane holds its bytes.
    fn read(&mut self, unit: usize) -> Result<()>;
}

/// A reader thread's side.
struct ThreadSide<'a>(&'a RestorePipeline);

impl ReadSide for ThreadSide<'_> {
    fn wait_lane(&mut self, unit: usize) -> Result<()> {
        self.0.wait_lane(unit)
    }

    fn read(&mut self, unit: usize) -> Result<()> {
        self.0.mark_read(unit);
        Ok(())
    }
}

/// Reads and checks a restore's files into staging lanes; no adapter call.
struct RestoreReader<'a> {
    store: &'a StreamedStore,
    snapshot: &'a DiskSnapshot,
    plan: &'a RestorePlan<'a>,
    pieces: StagingPieces,
    prefetch: &'a Prefetcher,
    pipeline: &'a RestorePipeline,
    stop: &'a StopToken,
}

impl RestoreReader<'_> {
    /// A reader thread: items in turn until none is left or the restore
    /// stops; the first failure stops the restore.
    fn run(&self) {
        let mut side = ThreadSide(self.pipeline);
        while let Some(item) = self.pipeline.next_item() {
            if let Err(error) = self.read_item(item, &mut side) {
                self.pipeline.fail(error);
                return;
            }
        }
    }

    fn read_item(&self, index: usize, side: &mut dyn ReadSide) -> Result<()> {
        let item = &self.plan.items[index];
        let staging = &self.store.staging;
        if !item.pieces {
            side.wait_lane(item.unit)?;
        }
        let mut offset = 0;
        for file in &item.files {
            check_stop(self.stop)?;
            self.prefetch.reading(file.prefetch);
            let mut costs = DiskReadStats::default();
            let read = if item.pieces {
                let unit_of = |at: u64| item.unit + (at / item.capacity as u64) as usize;
                let side = RefCell::new(&mut *side);
                self.store.disk.read_payload_pieces(
                    self.snapshot,
                    file.private_file,
                    file.payload,
                    item.capacity,
                    &mut |at| {
                        let unit = unit_of(at);
                        side.borrow_mut().wait_lane(unit)?;
                        self.pieces.lane(staging, unit)?.prefix(item.capacity)
                    },
                    &mut |at, _| {
                        check_stop(self.stop)?;
                        side.borrow_mut().read(unit_of(at))
                    },
                    Some(&mut costs),
                )
            } else {
                let target = self
                    .pieces
                    .lane(staging, item.unit)?
                    .sub(offset, file.payload.bytes as usize)?;
                self.store.disk.read_payload_into(
                    self.snapshot,
                    file.private_file,
                    file.payload,
                    &target,
                    &mut |_, _| Ok(()),
                    Some(&mut costs),
                )
            };
            self.pipeline.observe(&costs);
            if let Err(error) = read {
                if let Error::DiskDependency { private_file, file } = error {
                    self.pipeline.failed(private_file, file);
                }
                return Err(error);
            }
            offset += file.payload.bytes as usize;
        }
        if !item.pieces {
            side.read(item.unit)?;
        }
        Ok(())
    }
}

/// The restoring thread's side: submits each unit's copy into the slot and
/// settles copies oldest first, freeing their lanes for readers.
struct RestoreCopies<'a, A: Adapter + ?Sized> {
    store: &'a StreamedStore,
    adapter: &'a A,
    slot: &'a mut A::Slot,
    manifest: &'a DiskManifest,
    plan: &'a RestorePlan<'a>,
    pieces: StagingPieces,
    pipeline: &'a RestorePipeline,
    /// Per lane: the copy reading it and the stream it was submitted on,
    /// which returns to its pool only once the copy settled.
    lanes: Vec<Option<(Box<dyn Stream>, Completion)>>,
    outstanding: VecDeque<usize>,
    timing: &'a mut TransferTiming,
    stop: &'a StopToken,
}

impl<A: Adapter + ?Sized> RestoreCopies<'_, A> {
    fn submit(&mut self, index: usize) -> Result<()> {
        let unit = &self.plan.units[index];
        let c = &self.manifest.components[unit.component];
        let d = &c.descriptor;
        let source = self.pieces.lane(&self.store.staging, index)?.prefix(unit.bytes)?;
        let mut stream = self.store.stream(self.timing, self.store.restore_lease.as_ref())?;
        let completion = if unit.private_state {
            let at = usize::try_from(unit.offset)
                .map_err(|_| Error::InvalidArgument("invalid payload piece"))?;
            self.adapter.load_private_piece(self.slot, d.id, at, &source, stream.as_mut())?
        } else {
            let row_bytes = d.row_bytes as u64;
            self.adapter.copy_rows_in(
                self.slot,
                d.id,
                unit.first + unit.offset / row_bytes,
                unit.first + (unit.offset + unit.bytes as u64) / row_bytes,
                &source,
                stream.as_mut(),
            )?
        };
        self.lanes[index % self.pieces.lanes] = Some((stream, completion));
        self.outstanding.push_back(index);
        self.timing.pieces += 1;
        self.timing.bytes += unit.bytes as u64;
        Ok(())
    }

    /// Settles the oldest copy and frees its lane.
    fn settle_oldest(&mut self) -> Result<()> {
        let unit = self
            .outstanding
            .pop_front()
            .ok_or(Error::Logic("restore lane has no copy to settle"))?;
        let Some((stream, completion)) = self.lanes[unit % self.pieces.lanes].take() else {
            return Err(Error::Logic("restore lane has no copy to settle"));
        };
        let settled = settle(completion, self.timing);
        drop(stream);
        settled?;
        self.pipeline.settled(unit);
        Ok(())
    }

    /// Threaded: submits every unit in order as readers read it, settling
    /// finished copies while it waits; then settles the last copies.
    fn submit_in_order(&mut self) -> Result<()> {
        for unit in 0..self.plan.units.len() {
            loop {
                check_stop(self.stop)?;
                {
                    let mut state = lock(&self.pipeline.state);
                    if self.outstanding.is_empty() {
                        while !state.read[unit] && !state.abort {
                            state = self
                                .pipeline
                                .wake
                                .wait(state)
                                .unwrap_or_else(PoisonError::into_inner);
                        }
                    }
                    if state.read[unit] {
                        break;
                    }
                    if state.abort {
                        return Err(state
                            .error
                            .take()
                            .unwrap_or(Error::Cancelled("cache transfer cancelled")));
                    }
                }
                // Copies finish on their own; waiting for the oldest always
                // advances.
                self.settle_oldest()?;
            }
            self.submit(unit)?;
        }
        self.finish()
    }

    /// Settles the copies still outstanding after the last submission.
    fn finish(&mut self) -> Result<()> {
        while !self.outstanding.is_empty() {
            self.settle_oldest()?;
        }
        Ok(())
    }

    /// Every exit: waits for each outstanding copy, so none reads staging
    /// once the restore returns.
    fn drain(&mut self) {
        while let Some(unit) = self.outstanding.pop_front() {
            if let Some((stream, completion)) = self.lanes[unit % self.pieces.lanes].take() {
                let _ = settle(completion, self.timing);
                drop(stream);
            }
        }
    }
}

/// Without reader threads: each unit is submitted as soon as it is read,
/// and a lane still being copied out is settled first.
impl<A: Adapter + ?Sized> ReadSide for RestoreCopies<'_, A> {
    fn wait_lane(&mut self, unit: usize) -> Result<()> {
        while !self.pipeline.lane_free(unit) {
            self.settle_oldest()?;
        }
        Ok(())
    }

    fn read(&mut self, unit: usize) -> Result<()> {
        self.submit(unit)
    }
}

fn manifest_capacity(manifest: &DiskManifest) -> Result<usize> {
    let mut bytes = add(std::mem::size_of::<DiskManifest>(), manifest.input.len())?;
    bytes = add(bytes, multiply(manifest.tokens.len(), std::mem::size_of::<Token>())?)?;
    bytes = add(bytes, multiply(manifest.components.len(), std::mem::size_of::<DiskComponent>())?)?;
    for component in &manifest.components {
        bytes = add(bytes, multiply(component.chunks.len(), std::mem::size_of::<DiskPayload>())?)?;
    }
    Ok(bytes)
}

/// One durable publication waiting for the queue's writer.
pub struct PersistenceJob {
    manifest: Arc<DiskManifest>,
    sources: Vec<PersistenceSource>,
    /// Shared files the manifest inherits from jobs that may still be
    /// queued.
    requires: Vec<Arc<DependencyState>>,
    /// Metadata for sources moved in from coalesced, displaced, discarded or
    /// failed jobs, and how many.
    transferred_metadata: ResourceCharge,
    transferred_sources: usize,
    file: DiskFileId,
    pinned_bytes: usize,
    submitted: u64,
    _metadata: ResourceCharge,
}

impl PersistenceJob {
    pub fn new(
        ledger: &ResourceLedger,
        file: DiskFileId,
        manifest: &DiskManifest,
        sources: Vec<PersistenceSource>,
    ) -> Result<Self> {
        Self::with_dependencies(ledger, file, manifest, sources, Vec::new())
    }

    /// A job whose manifest inherits shared files named by `dependencies`
    /// from jobs that may still be queued: the queue writes it only after
    /// each is written, and drops it once one is lost.
    /// [`PersistenceQueue::try_submit`] refuses a dependency that is lost,
    /// or pending without a queued job holding it (Gufo #1549).
    pub fn with_dependencies(
        ledger: &ResourceLedger,
        file: DiskFileId,
        manifest: &DiskManifest,
        mut sources: Vec<PersistenceSource>,
        dependencies: Vec<PersistenceDependency>,
    ) -> Result<Self> {
        // Dependency states are charged to the job whose sources create
        // them, though dependents may keep them, a few dozen bytes each, a
        // little longer.
        let states = sources.iter().filter(|source| source.dependency.is_some()).count();
        let mut reservation = ledger.reserve(
            ResourceCategory::Metadata,
            add(
                add(
                    add(std::mem::size_of::<Self>(), manifest_capacity(manifest)?)?,
                    multiply(sources.capacity(), std::mem::size_of::<PersistenceSource>())?,
                )?,
                add(
                    multiply(states, std::mem::size_of::<DependencyState>())?,
                    multiply(
                        dependencies.capacity(),
                        std::mem::size_of::<PersistenceDependency>(),
                    )?,
                )?,
            )?,
        )?;
        let mut pinned_bytes = 0;
        for source in &mut sources {
            source.counted = source.capacity();
            pinned_bytes = add(pinned_bytes, source.counted)?;
        }
        Ok(Self {
            manifest: Arc::new(manifest.clone()),
            sources,
            requires: dependencies.into_iter().filter_map(|dependency| dependency.state).collect(),
            transferred_metadata: ResourceCharge::default(),
            transferred_sources: 0,
            file,
            pinned_bytes,
            submitted: 0,
            _metadata: reservation.convert()?,
        })
    }

    /// Whether every dependency is written.
    fn ready(&self) -> bool {
        self.requires.iter().all(|dependency| dependency.written())
    }

    /// Whether backed borrowed rows are preserved, unless read live: false
    /// while one still lives in its slot. Retired or failed rows count as
    /// preserved: the write fails at once.
    fn preserved(&self) -> bool {
        for source in &self.sources {
            let Some(rows) = source.rows.as_ref().filter(|rows| rows.has_backing()) else {
                continue;
            };
            if source.live_reads {
                continue;
            }
            if !rows.is_valid() || rows.preservation_failed() {
                return true;
            }
            if rows.location().is_some() {
                return false;
            }
        }
        true
    }

    /// Marks the shared sources a leaving job kept (no heir took them) lost
    /// while still under the queue mutex, so no submission in between sees
    /// them held.
    fn lose_kept(&self) {
        for dependency in self.sources.iter().filter_map(|source| source.dependency.as_ref()) {
            dependency.lose();
        }
    }

    pub fn manifest(&self) -> &DiskManifest {
        &self.manifest
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PersistenceQueueStats {
    pub accepted: u64,
    pub skipped: u64,
    pub coalesced: u64,
    pub superseded: u64,
    pub completed: u64,
    pub failed: u64,
    pub pending: usize,
    pub pinned_bytes: usize,
    pub peak_pending: usize,
    pub peak_pinned_bytes: usize,
    pub timing: TransferTiming,
}

/// Why a queued write did not publish its checkpoint.
#[derive(Debug, Clone, Copy)]
pub enum Unpublished<'a> {
    /// A newer queued write covers it, or it was discarded before it began.
    Superseded,
    /// A write whose files it shares did not publish them.
    DependencyLost,
    /// The queue stopped.
    Stopped,
    /// The store refused or failed the write.
    Failed(&'a Error),
}

impl std::fmt::Display for Unpublished<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Superseded => f.write_str("superseded"),
            Self::DependencyLost => f.write_str("dependency_lost"),
            Self::Stopped => f.write_str("stopped"),
            Self::Failed(error) => write!(f, "failed error=\"{error}\""),
        }
    }
}

/// Called with a checkpoint and whether it was published. Runs outside the
/// queue lock.
pub type PersistenceCompleted =
    Arc<dyn Fn(CheckpointId, std::result::Result<(), Unpublished<'_>>) + Send + Sync>;

/// Asked to free disk capacity for a job refused for want of it; true
/// retries the write.
pub type PersistenceReclaim = Arc<dyn Fn(&DiskManifest) -> bool + Send + Sync>;

/// Limits and callbacks of a [`PersistenceQueue`]. Callbacks must be
/// thread-safe and nonblocking.
#[derive(Clone)]
pub struct PersistenceQueueConfig {
    /// Jobs pending, including the active one's slot once taken.
    pub max_depth: usize,
    pub max_pinned_bytes: usize,
    pub model_idle: Arc<dyn Fn() -> bool + Send + Sync>,
    /// Notified after every change that may turn `model_idle` true: the
    /// writer sleeps on it while it yields ([`ModelYield`]).
    pub model_idle_changed: Arc<Signal>,
    pub completed: Option<PersistenceCompleted>,
    pub reclaim: Option<PersistenceReclaim>,
    pub yield_limit: Duration,
}

impl PersistenceQueueConfig {
    pub fn new(
        max_depth: usize,
        max_pinned_bytes: usize,
        model_idle: Arc<dyn Fn() -> bool + Send + Sync>,
        model_idle_changed: Arc<Signal>,
    ) -> Self {
        Self {
            max_depth,
            max_pinned_bytes,
            model_idle,
            model_idle_changed,
            completed: None,
            reclaim: None,
            yield_limit: PERSISTENCE_YIELD_LIMIT,
        }
    }
}

fn same_job(a: &DiskManifest, b: &DiskManifest) -> bool {
    a.checkpoint == b.checkpoint
        && a.lineage == b.lineage
        && a.compatibility == b.compatibility
        && a.input == b.input
        && a.tokens == b.tokens
        && a.components.len() == b.components.len()
        && a.components.iter().zip(&b.components).all(|(x, y)| {
            x.position == y.position
                && x.descriptor.id == y.descriptor.id
                && x.descriptor.layout_version == y.descriptor.layout_version
                && x.descriptor.kind == y.descriptor.kind
                && x.descriptor.row_bytes == y.descriptor.row_bytes
                && x.descriptor.rows_per_chunk == y.descriptor.rows_per_chunk
                && x.descriptor.state_bytes == y.descriptor.state_bytes
                && x.descriptor.window_rows == y.descriptor.window_rows
        })
}

fn extends(next: &DiskManifest, prior: &DiskManifest) -> bool {
    next.compatibility == prior.compatibility
        && (next.input == prior.input || next.lineage == prior.lineage)
        && prior.tokens.len() < next.tokens.len()
        && next.tokens[..prior.tokens.len()] == prior.tokens[..]
}

/// What [`choose_replaced`] chose: the slot the job takes over, if any,
/// whether it coalesces redundant work, and how many jobs it releases.
struct Replacement {
    slot: Option<usize>,
    redundant: bool,
    displaced: usize,
}

/// Marks in `chosen` the pending jobs `job` coalesces or displaces; `None`
/// when the queue refuses the job. The caller checks that the job then fits
/// with the exact sizes of [`QueueState::mark`].
fn choose_replaced(
    state: &QueueState,
    chosen: &mut [bool],
    job: &PersistenceJob,
    max_bytes: usize,
) -> Option<Replacement> {
    chosen.fill(false);
    let pending = &state.pending;
    let stats = &state.stats;
    let is_generated = |m: &DiskManifest| m.purpose == CheckpointPurpose::Generated;
    let generated = is_generated(&job.manifest);
    // Exact frontiers are optional write-through work: they neither displace
    // an unrelated conversation's pending prompt anchor when the queue is
    // full nor take more than half its pinned byte budget.
    let frontier_budget = max_bytes / 2;
    let full = stats.pending == pending.len()
        || job.pinned_bytes > max_bytes - stats.pinned_bytes
        || (generated
            && job.pinned_bytes > frontier_budget - frontier_budget.min(stats.pinned_bytes));
    let present = |chosen: &[bool], j: usize| pending[j].as_ref().filter(|_| !chosen[j]);
    let covered = |chosen: &[bool], i: usize| {
        let Some(other) = present(chosen, i) else {
            return false;
        };
        if other.manifest.purpose == CheckpointPurpose::Learned {
            return false;
        }
        let extended = extends(&job.manifest, &other.manifest);
        // A generated frontier must not coalesce away the prompt checkpoint
        // an edit or a retry of this request needs.
        if !is_generated(&other.manifest) && (!extended || generated) {
            return false;
        }
        // Each generated frontier is a turn end that an edit or a branch
        // restores, which no descendant covers. One coalesces only when the
        // queue has no room for this job, so whether a turn end reaches disk
        // does not depend on how far behind the writer is. Any
        // conversation's turn end with two newer queued ones qualifies, so
        // one conversation's backlog cannot crowd out another's newest one.
        if is_generated(&other.manifest) {
            if !full {
                return false;
            }
            let mut newer = usize::from(extended && generated);
            newer += (0..pending.len())
                .filter(|&j| {
                    j != i
                        && present(chosen, j).is_some_and(|peer| {
                            is_generated(&peer.manifest) && extends(&peer.manifest, &other.manifest)
                        })
                })
                .count();
            newer +=
                usize::from(state.active.as_ref().is_some_and(|active| {
                    is_generated(active) && extends(active, &other.manifest)
                }));
            if newer < 2 {
                return false;
            }
        }
        // Keep the first pending boundary until its write starts. A busy
        // writer may belong to another conversation; replacing this anchor
        // would leave only a deep checkpoint after shutdown. A prompt
        // checkpoint is the disk spacing prior: the checkpoints within one
        // step above it were refused for it. Only an earlier prompt
        // checkpoint anchors it; a learned, grid or generated one spaces
        // nothing (Gufo #2015).
        let anchors = |earlier: &DiskManifest| {
            (other.manifest.purpose != CheckpointPurpose::Prompt
                || earlier.purpose == CheckpointPurpose::Prompt)
                && extends(&other.manifest, earlier)
        };
        state.active.as_ref().is_some_and(|active| anchors(active))
            || (0..pending.len()).any(|j| {
                j != i && present(chosen, j).is_some_and(|earlier| anchors(&earlier.manifest))
            })
    };
    // A released job's shared sources that a queued job, or this one, still
    // requires stay pinned by their heir: count requirers, so the choice
    // below credits coalescing only with what it frees (Gufo #1549).
    let clear = |item: &PersistenceJob| {
        for dependency in item.sources.iter().filter_map(|source| source.dependency.as_ref()) {
            dependency.required.store(0, Ordering::Relaxed);
        }
        for dependency in &item.requires {
            dependency.required.store(0, Ordering::Relaxed);
        }
    };
    pending.iter().flatten().for_each(|item| clear(item));
    clear(job);
    let require = |requirer: &PersistenceJob, more: bool| {
        for dependency in &requirer.requires {
            if more {
                dependency.required.fetch_add(1, Ordering::Relaxed);
            } else {
                dependency.required.fetch_sub(1, Ordering::Relaxed);
            }
        }
    };
    pending.iter().flatten().for_each(|item| require(item, true));
    require(job, true);
    let frees = |item: &PersistenceJob| {
        let kept: usize = item
            .sources
            .iter()
            .filter(|source| {
                source
                    .dependency
                    .as_ref()
                    .is_some_and(|dependency| dependency.required.load(Ordering::Relaxed) != 0)
            })
            .map(|source| source.counted)
            .sum();
        item.pinned_bytes - kept.min(item.pinned_bytes)
    };
    let fits = |released: usize, displaced: usize| {
        let pinned = stats.pinned_bytes - released;
        stats.pending - displaced < pending.len()
            && job.pinned_bytes <= max_bytes - pinned
            && (!generated || job.pinned_bytes <= frontier_budget - frontier_budget.min(pinned))
    };
    // A larger turn end can need more than one covered turn end to make
    // room, so a full queue keeps coalescing until it fits instead of
    // skipping the newest turn end.
    let mut displaced = 0;
    let mut replacement = None;
    while let Some(i) = (0..pending.len()).find(|&i| covered(chosen, i)) {
        replacement.get_or_insert(i);
        chosen[i] = true;
        if let Some(item) = &pending[i] {
            require(item, false);
        }
        // A choice can free what earlier ones kept for it.
        let released = (0..pending.len())
            .filter(|&j| chosen[j])
            .filter_map(|j| pending[j].as_deref())
            .map(&frees)
            .sum();
        displaced += 1;
        if !generated || !full || fits(released, displaced) {
            break;
        }
    }
    let redundant = replacement.is_some();
    if !redundant && full && generated {
        return None;
    }
    if !redundant
        && (stats.pending == pending.len() || job.pinned_bytes > max_bytes - stats.pinned_bytes)
    {
        for (i, other) in pending.iter().enumerate() {
            let Some(other) = other else {
                continue;
            };
            if other.manifest.purpose == CheckpointPurpose::Learned
                && job.manifest.purpose != CheckpointPurpose::Learned
            {
                continue;
            }
            // Generated jobs go first, then the oldest.
            let other_generated = is_generated(&other.manifest);
            let better = replacement.and_then(|r| pending[r].as_deref()).is_none_or(|current| {
                let current_generated = is_generated(&current.manifest);
                (other_generated && !current_generated)
                    || (other_generated == current_generated && other.submitted < current.submitted)
            });
            if better {
                replacement = Some(i);
            }
        }
        if let Some(r) = replacement {
            chosen[r] = true;
            displaced = 1;
        }
    }
    Some(Replacement { slot: replacement, redundant, displaced })
}

struct QueueState {
    pending: Vec<Option<Box<PersistenceJob>>>,
    /// `try_submit` scratch, sized with `pending` so submission allocates
    /// no table.
    chosen: Vec<bool>,
    /// Per pending slot: the sources it inherits from released jobs.
    extra: Vec<usize>,
    /// The manifest the writer is publishing.
    active: Option<Arc<DiskManifest>>,
    stats: PersistenceQueueStats,
    stopped: bool,
    /// Discard callbacks still running outside the lock.
    discard_callbacks: usize,
    sequence: u64,
}

/// Pinned bytes the released jobs free, and those the incoming job takes.
#[derive(Default)]
struct Release {
    freed: usize,
    incoming_bytes: usize,
    incoming_sources: usize,
}

/// Charges metadata for `count` more moved-in sources and reserves room for
/// them, so [`QueueState::move_sources`] allocates nothing. A later failure
/// leaves only spare capacity and a larger charge behind.
fn make_room(ledger: &ResourceLedger, heir: &mut PersistenceJob, count: usize) -> Result<()> {
    let mut reservation = ledger.reserve(
        ResourceCategory::Metadata,
        multiply(add(heir.transferred_sources, count)?, std::mem::size_of::<PersistenceSource>())?,
    )?;
    heir.sources.try_reserve(count).map_err(|_| Error::Alloc)?;
    heir.transferred_metadata = reservation.convert()?;
    Ok(())
}

/// Releasing jobs (`chosen`, and `failed` once out of `pending`) hand each
/// shared source to the earliest remaining pending job that requires it,
/// else to the incoming job when it does, so a capture that inherited the
/// source still has its rows written. Jobs only require states that earlier
/// jobs hold, so an heir never waits on its own dependents. Under the
/// mutex: `mark`, then `reserve`, then `move_sources`; `unmark` on any exit
/// that does not move (Gufo #1549).
impl QueueState {
    fn for_released_jobs(
        &self,
        failed: Option<&PersistenceJob>,
        mut visit: impl FnMut(&PersistenceJob),
    ) {
        for (job, _) in self.pending.iter().zip(&self.chosen).filter(|(_, chosen)| **chosen) {
            if let Some(job) = job {
                visit(job);
            }
        }
        if let Some(job) = failed {
            visit(job);
        }
    }

    fn for_released(
        &self,
        failed: Option<&PersistenceJob>,
        mut visit: impl FnMut(&DependencyState),
    ) {
        self.for_released_jobs(failed, |job| {
            for dependency in job.sources.iter().filter_map(|source| source.dependency.as_ref()) {
                visit(dependency);
            }
        });
    }

    fn unmark(&self, failed: Option<&PersistenceJob>) {
        self.for_released(failed, |dependency| {
            dependency.releasing.store(false, Ordering::Relaxed);
            dependency.heir.store(NO_HEIR, Ordering::Relaxed);
        });
    }

    fn mark(
        &mut self,
        failed: Option<&PersistenceJob>,
        incoming: Option<&PersistenceJob>,
    ) -> Release {
        self.for_released(failed, |dependency| {
            dependency.releasing.store(true, Ordering::Relaxed);
            dependency.heir.store(NO_HEIR, Ordering::Relaxed);
        });
        for (i, job) in self.pending.iter().enumerate() {
            let Some(job) = job.as_ref().filter(|_| !self.chosen[i]) else {
                continue;
            };
            for dependency in &job.requires {
                if !dependency.releasing.load(Ordering::Relaxed) {
                    continue;
                }
                let heir = dependency.heir.load(Ordering::Relaxed);
                let earlier = heir == NO_HEIR
                    || self.pending[heir]
                        .as_ref()
                        .is_none_or(|heir| job.submitted < heir.submitted);
                if earlier {
                    dependency.heir.store(i, Ordering::Relaxed);
                }
            }
        }
        if let Some(incoming) = incoming {
            for dependency in &incoming.requires {
                if dependency.releasing.load(Ordering::Relaxed)
                    && dependency.heir.load(Ordering::Relaxed) == NO_HEIR
                {
                    dependency.heir.store(INCOMING_HEIR, Ordering::Relaxed);
                }
            }
        }
        let mut extra = std::mem::take(&mut self.extra);
        extra.fill(0);
        let mut result = Release::default();
        self.for_released_jobs(failed, |item| {
            let mut kept = 0;
            for source in &item.sources {
                let Some(dependency) = &source.dependency else {
                    continue;
                };
                match dependency.heir.load(Ordering::Relaxed) {
                    NO_HEIR => {}
                    INCOMING_HEIR => {
                        result.incoming_bytes += source.counted;
                        result.incoming_sources += 1;
                    }
                    heir => {
                        kept += source.counted;
                        extra[heir] += 1;
                    }
                }
            }
            result.freed += item.pinned_bytes - kept;
        });
        self.extra = extra;
        result
    }

    fn reserve(
        &mut self,
        ledger: &ResourceLedger,
        incoming: Option<&mut PersistenceJob>,
        release: &Release,
    ) -> Result<()> {
        if let Some(incoming) = incoming
            && release.incoming_sources != 0
        {
            make_room(ledger, incoming, release.incoming_sources)?;
        }
        for (job, &extra) in self.pending.iter_mut().zip(&self.extra) {
            if extra != 0
                && let Some(job) = job
            {
                make_room(ledger, job, extra)?;
            }
        }
        Ok(())
    }

    /// Moves `item`'s marked sources to their heirs; `item` is out of
    /// `pending`. Allocates nothing.
    fn move_sources(
        &mut self,
        item: &mut PersistenceJob,
        mut incoming: Option<&mut PersistenceJob>,
    ) {
        let moving = item.sources.extract_if(.., |source| {
            source.dependency.as_ref().is_some_and(|dependency| {
                dependency.releasing.store(false, Ordering::Relaxed);
                dependency.heir.load(Ordering::Relaxed) != NO_HEIR
            })
        });
        for source in moving {
            let Some(dependency) = source.dependency.clone() else {
                continue;
            };
            let at = dependency.heir.swap(NO_HEIR, Ordering::Relaxed);
            let heir = if at == INCOMING_HEIR {
                incoming.as_deref_mut()
            } else {
                self.pending.get_mut(at).and_then(Option::as_deref_mut)
            };
            let Some(heir) = heir else {
                continue;
            };
            heir.requires.retain(|required| !Arc::ptr_eq(required, &dependency));
            heir.pinned_bytes += source.counted;
            heir.transferred_sources += 1;
            if at != INCOMING_HEIR {
                self.stats.pinned_bytes += source.counted;
            }
            heir.sources.push(source);
        }
    }

    /// A job that leaves the queue unwritten for its own reasons (a failed
    /// write, a lost dependency) still hands its shared sources to the
    /// earliest queued job requiring each. `job` is not pending.
    fn hand_over(&mut self, ledger: &ResourceLedger, job: &mut PersistenceJob) {
        self.chosen.fill(false);
        let release = self.mark(Some(job), None);
        match self.reserve(ledger, None, &release) {
            Ok(()) => self.move_sources(job, None),
            Err(_) => self.unmark(Some(job)),
        }
        job.lose_kept();
    }
}

struct QueueShared {
    store: Arc<StreamedStore>,
    ledger: ResourceLedger,
    config: PersistenceQueueConfig,
    state: Mutex<QueueState>,
    wake: Condvar,
    stop: StopSource,
    /// Advances, under the state mutex, on every queue event the writer may
    /// wait for.
    generation: AtomicU64,
    /// The writer sleeps on slot preservation (set under the state mutex).
    preservation_wait: AtomicBool,
}

impl QueueShared {
    /// Advances the generation; call under the state mutex, then
    /// [`QueueShared::notify`].
    fn advance(&self) {
        self.generation.fetch_add(1, Ordering::SeqCst);
    }

    /// Wakes the writer and [`PersistenceQueue::drain`], also while the
    /// writer sleeps on slot preservation. Call after releasing the state
    /// mutex.
    fn notify(&self) {
        self.wake.notify_all();
        if self.preservation_wait.load(Ordering::SeqCst) {
            slot::wake_preservation_waiters();
        }
    }

    /// Runs `change` and advances the generation under the mutex, then
    /// wakes the writer and drain.
    fn change(&self, change: impl FnOnce(&mut QueueState)) {
        {
            let mut state = lock(&self.state);
            change(&mut state);
            self.advance();
        }
        self.notify();
    }

    /// The next job to write, or one that fails unwritten (`Err`): jobs run
    /// oldest first among those ready, with preserved sources and written
    /// dependencies. `None` once stopped.
    fn next(&self) -> Option<std::result::Result<Box<PersistenceJob>, Box<PersistenceJob>>> {
        let mut state = lock(&self.state);
        loop {
            while !state.stopped && state.stats.pending == 0 {
                state = self.wake.wait(state).unwrap_or_else(PoisonError::into_inner);
            }
            if state.stopped {
                return None;
            }
            // A lost dependency fails its job unwritten. Its own sources go
            // to the earliest queued job requiring each (`hand_over`), which
            // follows in turn if it needs the lost file too; the rest are
            // lost.
            let lost = state.pending.iter().position(|job| {
                job.as_ref().is_some_and(|job| job.requires.iter().any(|d| d.lost()))
            });
            if let Some(mut doomed) = lost.and_then(|i| state.pending[i].take()) {
                state.hand_over(&self.ledger, &mut doomed);
                state.stats.pinned_bytes -= doomed.pinned_bytes;
                state.stats.pending -= 1;
                state.stats.failed += 1;
                state.discard_callbacks += 1;
                return Some(Err(doomed));
            }
            // Read before checking rows, so a transition after the check
            // ends the wait below.
            let epoch = slot::preservation_epoch();
            let mut preserving = false;
            let mut oldest: Option<usize> = None;
            for (i, job) in state.pending.iter().enumerate() {
                let Some(job) = job.as_ref().filter(|job| job.ready()) else {
                    continue;
                };
                if !job.preserved() {
                    preserving = true;
                    continue;
                }
                let older = oldest
                    .and_then(|o| state.pending[o].as_ref())
                    .is_none_or(|current| job.submitted < current.submitted);
                if older {
                    oldest = Some(i);
                }
            }
            if let Some(job) = oldest.and_then(|i| state.pending[i].take()) {
                state.active = Some(job.manifest.clone());
                return Some(Ok(job));
            }
            // Dependencies change only through queue events, which notify.
            // Preservation completes outside the queue: Gufo #1549 polls it
            // (1 ms, backing off to 16 ms); this sleeps until a slot
            // announces a transition or a queue event.
            let seen = self.generation.load(Ordering::SeqCst);
            if preserving {
                self.preservation_wait.store(true, Ordering::SeqCst);
                drop(state);
                slot::wait_for_preservation(epoch, || {
                    self.generation.load(Ordering::SeqCst) == seen
                });
                state = lock(&self.state);
                self.preservation_wait.store(false, Ordering::SeqCst);
            } else {
                while !state.stopped && self.generation.load(Ordering::SeqCst) == seen {
                    state = self.wake.wait(state).unwrap_or_else(PoisonError::into_inner);
                }
            }
        }
    }

    fn run(&self) {
        let token = self.stop.token();
        loop {
            let mut job = match self.next() {
                None => return,
                Some(Ok(job)) => job,
                Some(Err(doomed)) => {
                    let id = doomed.manifest.checkpoint;
                    drop(doomed);
                    if let Some(completed) = &self.config.completed {
                        completed(id, Err(Unpublished::DependencyLost));
                    }
                    self.change(|state| state.discard_callbacks -= 1);
                    continue;
                }
            };
            let mut succeeded = false;
            let mut failure = None;
            let mut timing = TransferTiming::default();
            // Yield to the model only for a bounded time. Under continuous
            // load the model is never idle, and a job that never starts
            // keeps its sources pinned, so later captures fail for want of
            // RAM.
            let model = ModelYield {
                idle: &*self.config.model_idle,
                changed: &self.config.model_idle_changed,
                deadline: Some(Instant::now() + self.config.yield_limit),
            };
            while !token.stop_requested() {
                let job = &mut *job;
                match self.store.write(
                    job.file,
                    &job.manifest,
                    &mut job.sources,
                    &mut timing,
                    &token,
                    Some(model),
                ) {
                    Ok(()) => {
                        succeeded = true;
                        for dependency in
                            job.sources.iter().filter_map(|source| source.dependency.as_ref())
                        {
                            dependency.writer.store(job.manifest.checkpoint.0, Ordering::Relaxed);
                            dependency.value.store(DEPENDENCY_WRITTEN, Ordering::Release);
                        }
                        break;
                    }
                    Err(Error::DiskExhausted) => {
                        if self
                            .config
                            .reclaim
                            .as_ref()
                            .is_some_and(|reclaim| reclaim(&job.manifest))
                        {
                            continue;
                        }
                        failure = Some(Error::DiskExhausted);
                        break;
                    }
                    // Non-capacity failures never evict another checkpoint.
                    Err(error) => {
                        failure = Some(error);
                        break;
                    }
                }
            }
            // As for discarded jobs, dependents take over or see the loss
            // before the completion runs. Its pins leave the stats here,
            // with the move, so the heirs' share is never counted twice.
            if !succeeded {
                self.change(|state| {
                    state.hand_over(&self.ledger, &mut job);
                    // Its pins go with its budget: what no heir took is
                    // dropped.
                    job.sources.clear();
                    state.stats.pinned_bytes -= job.pinned_bytes;
                    job.pinned_bytes = 0;
                });
            }
            if let Some(completed) = &self.config.completed {
                // Publication stays durable and discoverable at restart even
                // if optional serving metadata cannot be admitted now.
                let outcome = match &failure {
                    _ if succeeded => Ok(()),
                    // A stop also ends the write it interrupts.
                    Some(error) if !token.stop_requested() => Err(Unpublished::Failed(error)),
                    _ => Err(Unpublished::Stopped),
                };
                completed(job.manifest.checkpoint, outcome);
            }
            self.change(|state| {
                if succeeded {
                    state.stats.completed += 1;
                } else {
                    state.stats.failed += 1;
                }
                state.stats.timing.accumulate(&timing);
                state.stats.pinned_bytes -= job.pinned_bytes;
                state.stats.pending -= 1;
                state.active = None;
                // Free the job before its admission and pins can be reused.
                drop(job);
            });
        }
    }
}

/// One optional writer. Capacity counts the active job as well as pending
/// jobs; [`PersistenceQueue::try_submit`] never waits for capacity.
/// [`PersistenceQueue::stop`] cancels active and pending work and joins.
/// The first pending boundary stays; later pending ancestors coalesce into
/// their newest descendant. Generated frontiers coalesce only when the queue
/// has no room, keeping two newer ones. Under pressure, recent jobs may
/// replace the oldest pending non-learned job; active writes are untouched.
/// Jobs run oldest first among those ready: preserved sources and written
/// dependencies. A job whose dependency is lost fails without a write.
pub struct PersistenceQueue {
    shared: Arc<QueueShared>,
    worker: Mutex<Option<JoinHandle<()>>>,
    _metadata: ResourceCharge,
}

impl PersistenceQueue {
    pub fn new(
        ledger: &ResourceLedger,
        store: Arc<StreamedStore>,
        config: PersistenceQueueConfig,
    ) -> Result<Self> {
        let metadata = ledger
            .reserve(
                ResourceCategory::Metadata,
                add(
                    std::mem::size_of::<QueueShared>(),
                    multiply(config.max_depth, 2 * std::mem::size_of::<usize>() + 1)?,
                )?,
            )?
            .convert()?;
        if config.max_depth == 0 || config.max_pinned_bytes == 0 {
            return Err(Error::InvalidArgument("invalid persistence queue limits"));
        }
        let shared = Arc::new(QueueShared {
            store,
            ledger: ledger.clone(),
            state: Mutex::new(QueueState {
                pending: (0..config.max_depth).map(|_| None).collect(),
                chosen: vec![false; config.max_depth],
                extra: vec![0; config.max_depth],
                active: None,
                stats: PersistenceQueueStats::default(),
                stopped: false,
                discard_callbacks: 0,
                sequence: 0,
            }),
            config,
            wake: Condvar::new(),
            stop: StopSource::new(),
            generation: AtomicU64::new(0),
            preservation_wait: AtomicBool::new(false),
        });
        let worker = {
            let shared = shared.clone();
            std::thread::Builder::new()
                .name("cache-persistence".into())
                .spawn(move || shared.run())
                .map_err(Error::Io)?
        };
        Ok(Self { shared, worker: Mutex::new(Some(worker)), _metadata: metadata })
    }

    /// Queues `job` without waiting. False when stopped, coalesced into an
    /// equal job, refused for want of depth or pinned bytes, for rows
    /// retired since capture, or for a dependency that is lost or that no
    /// queued job holds.
    pub fn try_submit(&self, job: PersistenceJob) -> bool {
        let shared = &*self.shared;
        let mut state = lock(&shared.state);
        // A lost dependency can never be written, and one no queued job
        // holds never will be: the job would only fail, or wait forever.
        let unheld = job.requires.iter().any(|dependency| {
            dependency.lost() || (!dependency.written() && !dependency.held.load(Ordering::Relaxed))
        });
        if state.stopped || unheld {
            state.stats.skipped += 1;
            return false;
        }
        let duplicate = state.active.as_ref().is_some_and(|active| same_job(active, &job.manifest))
            || state.pending.iter().flatten().any(|other| same_job(&other.manifest, &job.manifest));
        if duplicate {
            state.stats.coalesced += 1;
            return false;
        }
        let mut slot = state.pending.iter().position(Option::is_none);
        let max_bytes = shared.config.max_pinned_bytes;
        let mut chosen = std::mem::take(&mut state.chosen);
        let plan = choose_replaced(&state, &mut chosen, &job, max_bytes);
        state.chosen = chosen;
        let Some(Replacement { slot: replacement, redundant, displaced }) = plan else {
            state.stats.skipped += 1;
            return false;
        };
        // Exact sizes for the released set, before changing anything.
        let release = state.mark(None, Some(&job));
        {
            // Rows retired since capture cannot be pinned or written: refuse
            // before changing anything, so no job is released for one that
            // fails.
            let retired = job
                .sources
                .iter()
                .any(|source| source.rows.as_ref().is_some_and(|rows| !rows.is_valid()));
            let generated = job.manifest.purpose == CheckpointPurpose::Generated;
            let frontier_budget = max_bytes / 2;
            let stats = &state.stats;
            let pinned = stats.pinned_bytes - release.freed;
            let incoming = job.pinned_bytes + release.incoming_bytes;
            if retired
                || stats.pending - displaced >= state.pending.len()
                || incoming > max_bytes - pinned
                || (generated && incoming > frontier_budget - frontier_budget.min(pinned))
            {
                state.unmark(None);
                state.stats.skipped += 1;
                return false;
            }
        }
        let mut superseded = Vec::new();
        // Allocate room for moved sources before discarding anything.
        // Release the old pins before admitting new ones, also when the new
        // admission then fails.
        let mut next = Box::new(job);
        // Moved-in sources keep the pins their jobs took.
        let own_sources = next.sources.len();
        let accepted = match state.reserve(&shared.ledger, Some(&mut next), &release) {
            Err(_) => {
                state.unmark(None);
                false
            }
            Ok(()) => {
                for i in 0..state.chosen.len() {
                    if !state.chosen[i] {
                        continue;
                    }
                    let Some(mut item) = state.pending[i].take() else {
                        continue;
                    };
                    state.move_sources(&mut item, Some(&mut next));
                    superseded.push(item.manifest.checkpoint);
                    let stats = &mut state.stats;
                    stats.pinned_bytes -= item.pinned_bytes;
                    stats.pending -= 1;
                    stats.superseded += 1;
                    if redundant {
                        stats.coalesced += 1;
                    }
                }
                if replacement.is_some() {
                    slot = replacement;
                }
                let pinned =
                    next.sources[..own_sources].iter_mut().try_for_each(|source| -> Result<()> {
                        source.held_pin = source.pin_persistence()?;
                        if let Some(dependency) = &source.dependency {
                            dependency.held.store(true, Ordering::Relaxed);
                        }
                        Ok(())
                    });
                match (pinned, slot) {
                    (Ok(()), Some(slot)) => {
                        state.sequence += 1;
                        next.submitted = state.sequence;
                        let pinned_bytes = next.pinned_bytes;
                        state.pending[slot] = Some(next);
                        let stats = &mut state.stats;
                        stats.accepted += 1;
                        stats.pending += 1;
                        stats.pinned_bytes += pinned_bytes;
                        stats.peak_pending = stats.peak_pending.max(stats.pending);
                        stats.peak_pinned_bytes = stats.peak_pinned_bytes.max(stats.pinned_bytes);
                        true
                    }
                    // Pinning rows retired since capture. Superseded jobs
                    // still report their completion below.
                    _ => false,
                }
            }
        };
        if !accepted {
            state.stats.skipped += 1;
        }
        // Accepted, or moves may already have readied a pending heir.
        shared.advance();
        drop(state);
        if let Some(completed) = &shared.config.completed {
            for id in superseded {
                completed(id, Err(Unpublished::Superseded));
            }
        }
        shared.notify();
        accepted
    }

    /// Discards one queued (never active) write and releases its source
    /// pins. Queued jobs that inherited its shared files take over those
    /// sources. Reports a false completion outside the queue lock before
    /// returning; counted as superseded work. [`PersistenceQueue::drain`]
    /// also waits for that callback. With `keep_heirs`, a job holding
    /// sources moved in from another job is kept: a capture not yet
    /// submitted may inherit them (Gufo #1549).
    pub fn discard_pending(&self, id: CheckpointId, keep_heirs: bool) -> bool {
        let shared = &*self.shared;
        let discarded = {
            let mut state = lock(&shared.state);
            let found = state
                .pending
                .iter()
                .position(|job| job.as_ref().is_some_and(|job| job.manifest.checkpoint == id));
            let Some(found) = found else {
                return false;
            };
            if keep_heirs
                && state.pending[found].as_ref().is_some_and(|job| job.transferred_sources != 0)
            {
                return false;
            }
            // Queued writes that inherited its shared chunks keep them: they
            // take over the sources. Without room for that, they fail with
            // it.
            state.chosen.fill(false);
            state.chosen[found] = true;
            let release = state.mark(None, None);
            let reserved = state.reserve(&shared.ledger, None, &release);
            if reserved.is_err() {
                state.unmark(None);
            }
            let Some(mut job) = state.pending[found].take() else {
                return false;
            };
            if reserved.is_ok() {
                state.move_sources(&mut job, None);
            }
            job.lose_kept();
            shared.advance();
            state.stats.pinned_bytes -= job.pinned_bytes;
            state.stats.pending -= 1;
            state.stats.superseded += 1;
            state.discard_callbacks += 1;
            job
        };
        // A heir may be ready now: wake the writer before the callback runs.
        shared.notify();
        drop(discarded);
        if let Some(completed) = &shared.config.completed {
            completed(id, Err(Unpublished::Superseded));
        }
        shared.change(|state| state.discard_callbacks -= 1);
        true
    }

    /// Writes the writer runs before `id`'s: 0 while active. `None` when
    /// `id` is not queued, or waits on slot preservation (directly or
    /// through an earlier job's dependency), which completes outside the
    /// queue (Gufo #1549's `SIZE_MAX`).
    pub fn writes_ahead(&self, id: CheckpointId) -> Option<usize> {
        let state = lock(&self.shared.state);
        if state.active.as_ref().is_some_and(|active| active.checkpoint == id) {
            return Some(0);
        }
        let target = state
            .pending
            .iter()
            .flatten()
            .find(|job| job.manifest.checkpoint == id)
            .filter(|job| job.preserved())?;
        // Earlier jobs hold every unwritten dependency, so they run first;
        // only preservation, which completes outside the queue, can hold
        // them back.
        let waits = !target.ready();
        let mut ahead = usize::from(state.active.is_some());
        for job in state.pending.iter().flatten() {
            if job.submitted >= target.submitted {
                continue;
            }
            if !job.preserved() {
                if waits {
                    return None;
                }
                continue;
            }
            ahead += 1;
        }
        Some(ahead)
    }

    /// Waits until no job is pending or active and no discard callback runs.
    pub fn drain(&self) {
        let mut state = lock(&self.shared.state);
        while state.stats.pending != 0 || state.discard_callbacks != 0 {
            state = self.shared.wake.wait(state).unwrap_or_else(PoisonError::into_inner);
        }
    }

    /// Cancels pending and active work and joins the writer. Safe to call
    /// concurrently and repeatedly.
    pub fn stop(&self) {
        // Joining is serialized separately from the state, which the worker
        // needs while settling.
        let mut worker = lock(&self.worker);
        self.shared.change(|state| {
            state.stopped = true;
            // Its wakes take only leaf locks (staging, the signals of the
            // model's idleness, preservation and the disk store's I/O lock),
            // so they may run under the state lock.
            self.shared.stop.request_stop();
            let QueueState { pending, stats, .. } = state;
            for job in pending.iter_mut() {
                if let Some(job) = job.take() {
                    stats.pending -= 1;
                    stats.pinned_bytes -= job.pinned_bytes;
                    stats.skipped += 1;
                }
            }
        });
        if let Some(handle) = worker.take() {
            let _ = handle.join();
        }
    }

    pub fn stats(&self) -> PersistenceQueueStats {
        lock(&self.shared.state).stats
    }

    pub fn store(&self) -> &Arc<StreamedStore> {
        &self.shared.store
    }
}

impl Drop for PersistenceQueue {
    fn drop(&mut self) {
        self.stop();
    }
}
