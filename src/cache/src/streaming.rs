//! Bounded transfers between cache storage, staging and the disk store
//! (`src/cache/streaming.{hpp,cpp}`, `prefetch_cursor.hpp`).
//!
//! [`StreamedStore`] owns one staging allocation, admitted at
//! initialization and leased per piece to writers and held by foreground
//! restores; optional yielding never holds staging or a stream.
//! [`PersistenceQueue`] runs one optional disk writer that yields to the
//! model for a bounded time and coalesces pending boundaries.
//!
//! Restores read each piece from its file straight into the staging region
//! that the adapter's transfer then reads. The disk store writes from host
//! byte slices, so writers gather each piece in a host buffer of the staging
//! size beside the (pinned) staging region.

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
use crate::slot::{BorrowedRows, RowPin};
use crate::stop::{StopSource, StopToken};
use crate::types::{ComponentDescriptor, ComponentPosition, Rows, Token, first_chunk_row};

pub const DEFAULT_DISK_STAGING_BYTES: usize = 1 << 20;
pub const PERSISTENCE_YIELD_LIMIT: Duration = Duration::from_millis(500);

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

fn elapsed(start: Instant) -> u64 {
    start.elapsed().as_nanos() as u64
}

fn add(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b)
        .ok_or(Error::InvalidArgument("transfer size overflow"))
}

fn multiply(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b)
        .ok_or(Error::InvalidArgument("transfer size overflow"))
}

fn check_stop(stop: &StopToken) -> Result<()> {
    if stop.stop_requested() {
        return Err(Error::Cancelled("cache transfer cancelled"));
    }
    Ok(())
}

/// Sleeps up to `duration`, waking early once `stop` is requested.
fn pause(stop: &StopToken, duration: Duration) {
    let deadline = Instant::now() + duration;
    loop {
        let now = Instant::now();
        if now >= deadline || stop.stop_requested() {
            return;
        }
        std::thread::sleep((deadline - now).min(crate::stop::POLL));
    }
}

/// Restores and observed-row captures move whole rows per staging piece; a
/// smaller staging budget can never restore a checkpoint of these
/// components.
pub fn minimum_staging_bytes(components: &[ComponentDescriptor]) -> usize {
    components
        .iter()
        .filter(|d| d.kind.has_rows())
        .map(|d| d.row_bytes)
        .fold(1, usize::max)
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

/// One file of a durable checkpoint and where its bytes come from. Sources
/// retain immutable storage, assigned spill backing or discardable
/// observations. Backed borrowers wait for preservation before disk work
/// unless they read live pieces; live reads and observations pin one piece
/// until its transfer completes. Capture supplies private state and tails
/// before submitting a job.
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
            return Err(Error::InvalidArgument(
                "invalid committed persistence source",
            ));
        }
        let info = charge.info()?;
        if info.reserved
            || bytes > info.bytes as u64
            || (info.pool_backing && !info.assigned_backing)
        {
            return Err(Error::InvalidArgument(
                "persistence source does not own its allocation",
            ));
        }
        if !matches!(
            info.category,
            ResourceCategory::BackingMaterialized
                | ResourceCategory::PrivateState
                | ResourceCategory::PrivateTail
        ) {
            return Err(Error::InvalidArgument(
                "persistence source is not committed payload",
            ));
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
            return Err(Error::InvalidArgument(
                "invalid borrowed persistence source",
            ));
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
            return Err(Error::InvalidArgument(
                "invalid observed persistence source",
            ));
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
        })
    }

    pub fn file(&self) -> DiskFileId {
        self.file
    }

    pub fn bytes(&self) -> u64 {
        self.bytes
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
                let rows = self
                    .rows
                    .as_ref()
                    .ok_or(Error::Logic("borrowed source without rows"))?;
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
                let rows = self
                    .rows
                    .as_ref()
                    .ok_or(Error::Logic("borrowed source without rows"))?;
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
                Ok(Completion::new(Box::new(PinnedRowSignal {
                    completion,
                    _pin: pin,
                })))
            }
            Reader::Observed { first_byte, copy } => {
                if offset > self.bytes || destination.len() as u64 > self.bytes - offset {
                    return Err(Error::InvalidArgument("invalid observed persistence piece"));
                }
                let rows = self
                    .rows
                    .as_ref()
                    .ok_or(Error::Logic("observed source without rows"))?;
                let pin = rows.pin(&StopToken::none())?;
                let source = pin
                    .bytes()
                    .ok_or(Error::Logic("pinned rows have no readable view"))?
                    .sub(first_byte + start, destination.len())?;
                let completion = copy(&source, destination, stream)?;
                Ok(Completion::new(Box::new(PinnedRowSignal {
                    completion,
                    _pin: pin,
                })))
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
/// for four helpers (measured). Helpers hint whole files up to a bounded
/// byte window ahead of the reader, which still reads, checks and copies
/// every file in order.
struct Prefetcher {
    state: Mutex<PrefetchState>,
    wake: Condvar,
    offsets: Vec<u64>,
}

const PREFETCH_HELPERS: usize = 4;
const PREFETCH_WINDOW_BYTES: u64 = 32 << 20;

impl Prefetcher {
    fn new(items: &[PrefetchItem<'_>]) -> Self {
        let mut offsets = Vec::with_capacity(items.len() + 1);
        offsets.push(0);
        for item in items {
            offsets.push(offsets.last().copied().unwrap_or(0) + item.payload.bytes);
        }
        Self {
            state: Mutex::new(PrefetchState {
                cursor: PrefetchCursor::default(),
                stopped: false,
            }),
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
                    state = self
                        .wake
                        .wait(state)
                        .unwrap_or_else(PoisonError::into_inner);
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
        self.lock.released.notify_one();
    }
}

impl StagingLock {
    fn new() -> Self {
        Self {
            busy: Mutex::new(false),
            released: Condvar::new(),
        }
    }

    /// Waits for staging, polling `stop` every 2 ms.
    fn acquire(&self, stop: &StopToken, timing: &mut TransferTiming) -> Result<StagingGuard<'_>> {
        let start = Instant::now();
        let result = (|| {
            let mut busy = lock(&self.busy);
            while *busy {
                check_stop(stop)?;
                busy = self
                    .released
                    .wait_timeout(busy, Duration::from_millis(2))
                    .unwrap_or_else(PoisonError::into_inner)
                    .0;
            }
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
    // Physical staging drops before its charge.
    staging: Region,
    staging_lock: StagingLock,
    ledger: ResourceLedger,
    allocation_ns: u64,
    _staging_charge: ResourceCharge,
    _metadata: ResourceCharge,
}

impl StreamedStore {
    pub fn new(
        ledger: &ResourceLedger,
        disk: Arc<DiskStore>,
        staging_bytes: usize,
        allocator: StagingAllocator,
        lease: StreamLease,
    ) -> Result<Self> {
        let metadata = ledger
            .reserve(ResourceCategory::Metadata, std::mem::size_of::<Self>())?
            .convert()?;
        if staging_bytes == 0 {
            return Err(Error::InvalidArgument("invalid streaming configuration"));
        }
        let start = Instant::now();
        let mut admission = ledger.reserve(ResourceCategory::TransferStaging, staging_bytes)?;
        // The allocation drops before its admission on failure.
        let staging = allocator(staging_bytes)?;
        if staging.len() != staging_bytes || !staging.is_host() {
            return Err(Error::InvalidArgument(
                "staging allocator returned wrong capacity",
            ));
        }
        let staging_charge = admission.convert()?;
        Ok(Self {
            disk,
            lease,
            staging,
            staging_lock: StagingLock::new(),
            ledger: ledger.clone(),
            allocation_ns: elapsed(start),
            _staging_charge: staging_charge,
            _metadata: metadata,
        })
    }

    /// With the default 1 MiB of staging.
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

    fn stream(&self, timing: &mut TransferTiming) -> Result<Box<dyn Stream>> {
        let start = Instant::now();
        let stream = (self.lease)();
        timing.stream_acquire_ns += elapsed(start);
        stream.ok_or(Error::Exhausted)
    }

    /// Publishes `manifest` with the payload of `sources`. Preservation runs
    /// independently through slot guards and idle workers; this never holds
    /// staging, a stream, publication locks or a live source pin while
    /// waiting, so a foreground restore can preempt it. `model_idle` gates
    /// each piece.
    pub fn write(
        &self,
        file: DiskFileId,
        manifest: &DiskManifest,
        sources: &mut [PersistenceSource],
        timing: &mut TransferTiming,
        stop: &StopToken,
        model_idle: Option<&(dyn Fn() -> bool + Sync)>,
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
                check_stop(stop)?;
                if !rows.is_valid() {
                    return Err(Error::Runtime("borrowed persistence source retired".into()));
                }
                if rows.preservation_failed() {
                    return Err(Error::Runtime(
                        "borrowed persistence source spill failed".into(),
                    ));
                }
                if rows.location().is_none() {
                    break;
                }
                pause(stop, Duration::from_millis(1));
            }
        }
        timing.yield_ns += elapsed(preservation_start);
        let start = Instant::now();
        let observed = Mutex::new(TransferTiming::default());
        let result = self.publish(file, manifest, sources, &observed, start, stop, model_idle);
        timing.accumulate(
            &observed
                .into_inner()
                .unwrap_or_else(PoisonError::into_inner),
        );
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
        model_idle: Option<&(dyn Fn() -> bool + Sync)>,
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
            if let Some(idle) = model_idle {
                let yield_start = Instant::now();
                let waited: Result<()> = (|| {
                    while !idle() {
                        check_stop(stop)?;
                        pause(stop, Duration::from_millis(2));
                    }
                    Ok(())
                })();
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
        let access = DiskStagingAccess {
            acquire: &acquire,
            release: &release,
        };
        let staging = &self.staging;
        let mut writes: Vec<DiskWriteSource<'_>> = Vec::with_capacity(sources.len());
        for source in sources.iter() {
            writes.push(DiskWriteSource {
                private_file: source.private_file,
                file: source.file,
                bytes: source.bytes,
                read: Box::new(move |offset, piece: &mut [u8]| {
                    check_stop(stop)?;
                    let mut costs = TransferTiming::default();
                    let result = (|| {
                        let mut stream = self.stream(&mut costs)?;
                        let destination = staging.sub(0, piece.len())?;
                        settle(
                            source.read(offset, &destination, stream.as_mut())?,
                            &mut costs,
                        )?;
                        destination.copy_to(piece)?;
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
        let mut host = vec![0; self.staging.len()];
        lock(timing).allocator_ns += elapsed(start);
        let mut costs = DiskPublicationStats::default();
        let published = self.disk.publish_stream(
            file,
            manifest,
            &mut writes,
            &mut host,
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
        let mut failed: Option<(bool, DiskFileId)> = None;
        let restored = self.restore_into(
            id,
            expected_compatibility,
            adapter,
            slot,
            timing,
            stop,
            &mut failed,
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
            multiply(
                manifest.components.len(),
                std::mem::size_of::<ComponentPosition>(),
            )?,
        )?;
        let mut positions = Vec::with_capacity(manifest.components.len());
        for c in &manifest.components {
            let matches = adapter
                .components()
                .iter()
                .find(|d| d.id == c.descriptor.id)
                .is_some_and(|d| {
                    d.layout_version == c.descriptor.layout_version
                        && d.kind == c.descriptor.kind
                        && d.row_bytes == c.descriptor.row_bytes
                        && d.rows_per_chunk == c.descriptor.rows_per_chunk
                        && d.state_bytes == c.descriptor.state_bytes
                        && d.window_rows == c.descriptor.window_rows
                        && !(d.kind.has_rows() && d.row_bytes > self.staging.len())
                });
            if !matches {
                return Err(Error::InvalidArgument(
                    "checkpoint component layout mismatch",
                ));
            }
            positions.push(c.position);
        }
        check_stop(stop)?;
        adapter.begin_restore(slot, &positions)?;
        let mut items = Vec::new();
        for c in &manifest.components {
            items.extend(c.chunks.iter().map(|payload| PrefetchItem {
                private_file: false,
                payload,
            }));
            items.extend(c.tail.iter().map(|payload| PrefetchItem {
                private_file: true,
                payload,
            }));
            items.extend(c.private_state.iter().map(|payload| PrefetchItem {
                private_file: true,
                payload,
            }));
        }
        let prefetch = Prefetcher::new(&items);
        let disk = self.disk.as_ref();
        std::thread::scope(|scope| -> Result<()> {
            let _stop_helpers = StopPrefetch(&prefetch);
            for _ in 0..PREFETCH_HELPERS {
                let (prefetch, snapshot, items) = (&prefetch, &snapshot, &items);
                scope.spawn(move || prefetch.run(disk, snapshot, items));
            }
            let mut run = RestoreRun {
                store: self,
                snapshot: &snapshot,
                adapter,
                slot: &mut *slot,
                timing: &mut *timing,
                stop,
                failed,
            };
            let mut reading = 0;
            for c in &manifest.components {
                run.component(c, &prefetch, &mut reading)?;
            }
            Ok(())
        })?;
        check_stop(stop)?;
        if !adapter.validate(slot, &positions)? {
            return Err(Error::Runtime(
                "checkpoint position validation failed".into(),
            ));
        }
        Ok(())
    }
}

/// Runs after a failed restore invalidated the slot, unless cancelled: the
/// caller's cold path on the same slot.
pub type RestoreFallback<'a, S> = &'a mut dyn FnMut(&mut S);

/// Runs after invalidation, before the fallback, for a filesystem or
/// checksum failure of one dependency (private file, file ID); it can
/// quarantine reverse dependencies.
pub type DependencyFailed<'a> = &'a mut dyn FnMut(bool, DiskFileId);

/// The reader side of one restore.
struct RestoreRun<'a, A: Adapter + ?Sized> {
    store: &'a StreamedStore,
    snapshot: &'a DiskSnapshot,
    adapter: &'a A,
    slot: &'a mut A::Slot,
    timing: &'a mut TransferTiming,
    stop: &'a StopToken,
    failed: &'a mut Option<(bool, DiskFileId)>,
}

/// One component's restore progress: the next row and the bytes gathered in
/// staging for one row transfer.
struct ComponentRun<'c> {
    component: &'c DiskComponent,
    first: Rows,
    staged: usize,
    /// Staging bytes usable for rows: a multiple of the row size.
    rows: usize,
}

impl<A: Adapter + ?Sized> RestoreRun<'_, A> {
    fn component(
        &mut self,
        c: &DiskComponent,
        prefetch: &Prefetcher,
        reading: &mut usize,
    ) -> Result<()> {
        let staging = self.store.staging.len();
        let mut run = ComponentRun {
            component: c,
            first: first_chunk_row(&c.descriptor, c.position.valid_rows),
            staged: 0,
            rows: if c.descriptor.kind.has_rows() {
                staging / c.descriptor.row_bytes * c.descriptor.row_bytes
            } else {
                staging
            },
        };
        for chunk in &c.chunks {
            check_stop(self.stop)?;
            prefetch.reading(*reading);
            *reading += 1;
            self.read(&mut run, false, chunk, false)?;
        }
        if let Some(tail) = &c.tail {
            prefetch.reading(*reading);
            *reading += 1;
            self.read(&mut run, true, tail, false)?;
        }
        if let Some(private_state) = &c.private_state {
            prefetch.reading(*reading);
            *reading += 1;
            self.read(&mut run, true, private_state, true)?;
        }
        self.flush(&mut run)
    }

    /// Moves the rows gathered in staging into the slot.
    fn flush(&mut self, run: &mut ComponentRun<'_>) -> Result<()> {
        if run.staged == 0 {
            return Ok(());
        }
        check_stop(self.stop)?;
        let d = &run.component.descriptor;
        let mut stream = self.store.stream(self.timing)?;
        let source = self.store.staging.sub(0, run.staged)?;
        let completion = self.adapter.copy_rows_in(
            self.slot,
            d.id,
            run.first - (run.staged / d.row_bytes) as Rows,
            run.first,
            &source,
            stream.as_mut(),
        )?;
        settle(completion, self.timing)?;
        self.timing.pieces += 1;
        self.timing.bytes += run.staged as u64;
        run.staged = 0;
        check_stop(self.stop)
    }

    /// Validates one file independently while gathering adjacent rows in
    /// the admitted staging. Large files keep the bounded streaming path.
    /// Staging is never reused before its transfer completes, and nothing
    /// executes before every dependency validates.
    fn read(
        &mut self,
        run: &mut ComponentRun<'_>,
        private_file: bool,
        payload: &DiskPayload,
        private_state: bool,
    ) -> Result<()> {
        if private_state || payload.bytes > (run.rows - run.staged) as u64 {
            self.flush(run)?;
        }
        let collect = !private_state && payload.bytes <= run.rows as u64;
        let (base, length) = if private_state {
            (0, self.store.staging.len())
        } else if collect {
            (run.staged, payload.bytes as usize)
        } else {
            (0, run.rows)
        };
        let d = run.component.descriptor;
        let first = run.first;
        let store = self.store;
        let snapshot = self.snapshot;
        let mut costs = DiskReadStats::default();
        let adapter = self.adapter;
        let slot = &mut *self.slot;
        let timing = &mut *self.timing;
        let stop = self.stop;
        // Pieces land in staging directly: gathered rows at their place
        // within the run, streamed pieces at its start.
        let target = store.staging.sub(base, length)?;
        let read = store.disk.read_payload_into(
            snapshot,
            private_file,
            payload,
            &target,
            &mut |offset, piece| {
                check_stop(stop)?;
                if collect {
                    return Ok(());
                }
                let at = usize::try_from(offset)
                    .map_err(|_| Error::InvalidArgument("invalid payload piece"))?;
                let mut stream = store.stream(timing)?;
                let completion = if private_state {
                    adapter.load_private_piece(slot, d.id, at, piece, stream.as_mut())?
                } else {
                    let row_bytes = d.row_bytes as u64;
                    adapter.copy_rows_in(
                        slot,
                        d.id,
                        first + offset / row_bytes,
                        first + (offset + piece.len() as u64) / row_bytes,
                        piece,
                        stream.as_mut(),
                    )?
                };
                settle(completion, timing)?;
                timing.pieces += 1;
                timing.bytes += piece.len() as u64;
                check_stop(stop)
            },
            Some(&mut costs),
        );
        self.timing.filesystem_ns += costs.filesystem_ns;
        self.timing.checksum_ns += costs.checksum_ns;
        if let Err(error) = read {
            if let Error::DiskDependency { private_file, file } = error {
                *self.failed = Some((private_file, file));
            }
            return Err(error);
        }
        if !private_state {
            if collect {
                run.staged += payload.bytes as usize;
            }
            run.first += payload.bytes / d.row_bytes as u64;
            if run.staged == run.rows {
                self.flush(run)?;
            }
        }
        Ok(())
    }
}

fn manifest_capacity(manifest: &DiskManifest) -> Result<usize> {
    let mut bytes = add(std::mem::size_of::<DiskManifest>(), manifest.input.len())?;
    bytes = add(
        bytes,
        multiply(manifest.tokens.len(), std::mem::size_of::<Token>())?,
    )?;
    bytes = add(
        bytes,
        multiply(
            manifest.components.len(),
            std::mem::size_of::<DiskComponent>(),
        )?,
    )?;
    for component in &manifest.components {
        bytes = add(
            bytes,
            multiply(component.chunks.len(), std::mem::size_of::<DiskPayload>())?,
        )?;
    }
    Ok(bytes)
}

/// One durable publication waiting for the queue's writer.
pub struct PersistenceJob {
    manifest: Arc<DiskManifest>,
    sources: Vec<PersistenceSource>,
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
        let mut reservation = ledger.reserve(
            ResourceCategory::Metadata,
            add(
                add(std::mem::size_of::<Self>(), manifest_capacity(manifest)?)?,
                multiply(sources.capacity(), std::mem::size_of::<PersistenceSource>())?,
            )?,
        )?;
        let mut pinned_bytes = 0;
        for source in &sources {
            pinned_bytes = add(pinned_bytes, source.capacity())?;
        }
        Ok(Self {
            manifest: Arc::new(manifest.clone()),
            sources,
            file,
            pinned_bytes,
            submitted: 0,
            _metadata: reservation.convert()?,
        })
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

/// Called with a checkpoint and whether its publication succeeded; false
/// also for superseded work. Runs outside the queue lock.
pub type PersistenceCompleted = Arc<dyn Fn(CheckpointId, bool) + Send + Sync>;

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
    pub completed: Option<PersistenceCompleted>,
    pub reclaim: Option<PersistenceReclaim>,
    pub yield_limit: Duration,
}

impl PersistenceQueueConfig {
    pub fn new(
        max_depth: usize,
        max_pinned_bytes: usize,
        model_idle: Arc<dyn Fn() -> bool + Send + Sync>,
    ) -> Self {
        Self {
            max_depth,
            max_pinned_bytes,
            model_idle,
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

/// Marks in `chosen` the pending jobs `job` coalesces or displaces. Returns
/// the slot the job takes over, if any, and whether it coalesces redundant
/// work; `None` when the queue refuses the job.
fn choose_replaced(
    state: &QueueState,
    chosen: &mut [bool],
    job: &PersistenceJob,
    max_bytes: usize,
) -> Option<(Option<usize>, bool)> {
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
        // would leave only a deep checkpoint after shutdown.
        state
            .active
            .as_ref()
            .is_some_and(|active| extends(&other.manifest, active))
            || (0..pending.len()).any(|j| {
                j != i
                    && present(chosen, j)
                        .is_some_and(|earlier| extends(&other.manifest, &earlier.manifest))
            })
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
    let (mut released, mut displaced) = (0, 0);
    let mut replacement = None;
    while let Some(i) = (0..pending.len()).find(|&i| covered(chosen, i)) {
        replacement.get_or_insert(i);
        chosen[i] = true;
        released += pending[i].as_ref().map_or(0, |job| job.pinned_bytes);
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
            let better = replacement
                .and_then(|r| pending[r].as_deref())
                .is_none_or(|current| {
                    let current_generated = is_generated(&current.manifest);
                    (other_generated && !current_generated)
                        || (other_generated == current_generated
                            && other.submitted < current.submitted)
                });
            if better {
                replacement = Some(i);
            }
        }
        if let Some(r) = replacement {
            chosen[r] = true;
            released = pending[r].as_ref().map_or(0, |job| job.pinned_bytes);
            displaced = 1;
        }
    }
    fits(released, displaced).then_some((replacement, redundant))
}

struct QueueState {
    pending: Vec<Option<Box<PersistenceJob>>>,
    /// `try_submit` scratch, sized with `pending` so submission allocates
    /// no table.
    chosen: Vec<bool>,
    /// The manifest the writer is publishing.
    active: Option<Arc<DiskManifest>>,
    stats: PersistenceQueueStats,
    stopped: bool,
    /// Discard callbacks still running outside the lock.
    discard_callbacks: usize,
    sequence: u64,
}

struct QueueShared {
    store: Arc<StreamedStore>,
    config: PersistenceQueueConfig,
    state: Mutex<QueueState>,
    wake: Condvar,
    stop: StopSource,
}

impl QueueShared {
    fn run(&self) {
        let token = self.stop.token();
        loop {
            let mut job = {
                let mut state = lock(&self.state);
                while !state.stopped && state.stats.pending == 0 {
                    state = self
                        .wake
                        .wait(state)
                        .unwrap_or_else(PoisonError::into_inner);
                }
                if state.stopped {
                    return;
                }
                let oldest = state
                    .pending
                    .iter()
                    .enumerate()
                    .filter_map(|(i, job)| job.as_ref().map(|job| (job.submitted, i)))
                    .min()
                    .map(|(_, i)| i);
                let Some(job) = oldest.and_then(|i| state.pending[i].take()) else {
                    continue;
                };
                state.active = Some(job.manifest.clone());
                job
            };
            let mut succeeded = false;
            let mut timing = TransferTiming::default();
            // Yield to the model only for a bounded time. Under continuous
            // load the model is never idle, and a job that never starts
            // keeps its sources pinned, so later captures fail for want of
            // RAM.
            let deadline = Instant::now() + self.config.yield_limit;
            let idle = &self.config.model_idle;
            let idle_or_late = || Instant::now() >= deadline || idle();
            while !token.stop_requested() {
                let job = &mut *job;
                match self.store.write(
                    job.file,
                    &job.manifest,
                    &mut job.sources,
                    &mut timing,
                    &token,
                    Some(&idle_or_late),
                ) {
                    Ok(()) => {
                        succeeded = true;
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
                        break;
                    }
                    // Non-capacity failures never evict another checkpoint.
                    Err(_) => break,
                }
            }
            if let Some(completed) = &self.config.completed {
                // Publication stays durable and discoverable at restart even
                // if optional serving metadata cannot be admitted now.
                completed(job.manifest.checkpoint, succeeded);
            }
            {
                let mut state = lock(&self.state);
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
            }
            self.wake.notify_all();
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
                    multiply(config.max_depth, std::mem::size_of::<usize>() + 1)?,
                )?,
            )?
            .convert()?;
        if config.max_depth == 0 || config.max_pinned_bytes == 0 {
            return Err(Error::InvalidArgument("invalid persistence queue limits"));
        }
        let shared = Arc::new(QueueShared {
            store,
            state: Mutex::new(QueueState {
                pending: (0..config.max_depth).map(|_| None).collect(),
                chosen: vec![false; config.max_depth],
                active: None,
                stats: PersistenceQueueStats::default(),
                stopped: false,
                discard_callbacks: 0,
                sequence: 0,
            }),
            config,
            wake: Condvar::new(),
            stop: StopSource::new(),
        });
        let worker = {
            let shared = shared.clone();
            std::thread::Builder::new()
                .name("cache-persistence".into())
                .spawn(move || shared.run())
                .map_err(Error::Io)?
        };
        Ok(Self {
            shared,
            worker: Mutex::new(Some(worker)),
            _metadata: metadata,
        })
    }

    /// Queues `job` without waiting. False when stopped, coalesced into an
    /// equal job, or refused for want of depth or pinned bytes.
    pub fn try_submit(&self, job: PersistenceJob) -> bool {
        let mut state = lock(&self.shared.state);
        if state.stopped {
            state.stats.skipped += 1;
            return false;
        }
        let duplicate = state
            .active
            .as_ref()
            .is_some_and(|active| same_job(active, &job.manifest))
            || state
                .pending
                .iter()
                .flatten()
                .any(|other| same_job(&other.manifest, &job.manifest));
        if duplicate {
            state.stats.coalesced += 1;
            return false;
        }
        let mut slot = state.pending.iter().position(Option::is_none);
        let mut chosen = std::mem::take(&mut state.chosen);
        let plan = choose_replaced(
            &state,
            &mut chosen,
            &job,
            self.shared.config.max_pinned_bytes,
        );
        let Some((replacement, redundant)) = plan else {
            state.chosen = chosen;
            state.stats.skipped += 1;
            return false;
        };
        let mut next = Box::new(job);
        let mut superseded = Vec::new();
        // Release the old pins before admitting new ones, also when the new
        // admission then fails.
        for (i, _) in chosen.iter().enumerate().filter(|(_, chosen)| **chosen) {
            let Some(old) = state.pending[i].take() else {
                continue;
            };
            superseded.push(old.manifest.checkpoint);
            let stats = &mut state.stats;
            stats.pinned_bytes -= old.pinned_bytes;
            stats.pending -= 1;
            stats.superseded += 1;
            if redundant {
                stats.coalesced += 1;
            }
        }
        state.chosen = chosen;
        if replacement.is_some() {
            slot = replacement;
        }
        let pinned = next
            .sources
            .iter_mut()
            .try_for_each(|source| -> Result<()> {
                source.held_pin = source.pin_persistence()?;
                Ok(())
            });
        let accepted = match (pinned, slot) {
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
            _ => {
                state.stats.skipped += 1;
                false
            }
        };
        drop(state);
        if let Some(completed) = &self.shared.config.completed {
            for id in superseded {
                completed(id, false);
            }
        }
        self.shared.wake.notify_all();
        accepted
    }

    /// Discards one queued (never active) write and releases its source
    /// pins. Reports a false completion outside the queue lock before
    /// returning; counted as superseded work. [`PersistenceQueue::drain`]
    /// also waits for that callback.
    pub fn discard_pending(&self, id: CheckpointId) -> bool {
        let discarded = {
            let mut state = lock(&self.shared.state);
            let found = state.pending.iter().position(|job| {
                job.as_ref()
                    .is_some_and(|job| job.manifest.checkpoint == id)
            });
            let Some(found) = found else {
                return false;
            };
            let job = state.pending[found].take();
            let pinned = job.as_ref().map_or(0, |job| job.pinned_bytes);
            state.stats.pinned_bytes -= pinned;
            state.stats.pending -= 1;
            state.stats.superseded += 1;
            state.discard_callbacks += 1;
            job
        };
        drop(discarded);
        if let Some(completed) = &self.shared.config.completed {
            completed(id, false);
        }
        lock(&self.shared.state).discard_callbacks -= 1;
        self.shared.wake.notify_all();
        true
    }

    /// Waits until no job is pending or active and no discard callback runs.
    pub fn drain(&self) {
        let mut state = lock(&self.shared.state);
        while state.stats.pending != 0 || state.discard_callbacks != 0 {
            state = self
                .shared
                .wake
                .wait(state)
                .unwrap_or_else(PoisonError::into_inner);
        }
    }

    /// Cancels pending and active work and joins the writer. Safe to call
    /// concurrently and repeatedly.
    pub fn stop(&self) {
        // Joining is serialized separately from the state, which the worker
        // needs while settling.
        let mut worker = lock(&self.worker);
        {
            let mut state = lock(&self.shared.state);
            state.stopped = true;
            self.shared.stop.request_stop();
            let QueueState { pending, stats, .. } = &mut *state;
            for job in pending.iter_mut() {
                if let Some(job) = job.take() {
                    stats.pending -= 1;
                    stats.pinned_bytes -= job.pinned_bytes;
                    stats.skipped += 1;
                }
            }
        }
        self.shared.wake.notify_all();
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
