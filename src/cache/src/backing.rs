//! Committed host backing for captured payloads
//! (`src/core/hip/committed_backing.{hpp,cpp}`).
//!
//! The pool divides its capacity into blocks and blocks into segments. A
//! segment is committed (pinned host pages from a [`PageProvider`], or
//! pageable ones when pinning is refused) ahead of a prefill, on a helper
//! thread, until free committed backing reaches the grow-ahead target
//! ([`grow_ahead_target`], as C++ `PreparePrefill` with a smaller target for
//! short prefills), or by a capture that finds no free run. Before readiness
//! the server commits a free reserve
//! ([`CommittedBackingPool::reserve`], `--cache-ram-reserve-bytes`; C++
//! commits a fixed 2 GiB). A segment whose payloads all dropped stays
//! committed while the server works, as C++ keeps it; after
//! [`IDLE_RELEASE`] without prefill, capture or restore every fully free
//! segment beyond the reserve is released (the user's choice for Rust: grow
//! ahead like C++, give free backing beyond the reserve back when idle; C++
//! keeps it all). Releasing while serving would
//! unregister pages beside running captures and commit them again before
//! the next prefill. A
//! payload never spans two segments, and adjacent block regions join only
//! within one segment, so a joined transfer never crosses a registration
//! (Gufo #1117).
//!
//! With [`StatePages`] (Gufo #1251), a segment may instead take pages of the
//! state pool that the CPU and the device reach at one address, when its own
//! admission rule allows; only those pages are lent back to sessions, whole
//! pages whose blocks are all free, evicting retained checkpoints
//! ([`BackingPoolConfig::shed`]) while too few are. A lent page's blocks
//! stay reserved until it comes back. Under host memory pressure
//! ([`CommittedBackingPool::surrender`], Gufo #1275) whole free state pages
//! go back to the driver, their blocks reserved, and growth commits them
//! again at their addresses before any new segment; segments of state pages
//! are never released whole (idle, trim).

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use gufo_mem::LendableRange;

use crate::adapter::Adapter;
use crate::checkpoint::{Payload, PayloadRequest};
use crate::error::{Error, Result};
use crate::ledger::{
    PersistencePin, ResourceAllocationInfo, ResourceCategory, ResourceCharge, ResourceLedger,
    ResourceReservation, charge,
};
use crate::memory::{HostMemory, Memory, Region};
use crate::slot::{AssignedBacking, BorrowedRows, SlotLease};
use crate::types::{ComponentId, Rows};

const PAGE: usize = 4096;

/// Free committed backing a prefill of at least [`LONG_PREFILL_TOKENS`]
/// tokens prepares ahead (C++ `prepare_prefill`); shorter turns need less for
/// private states and row tails. C++ grows 1 GiB ahead of them; 512 MiB, which
/// the default reserve holds, spares the first short request a growth beside
/// its prefill (Gemma 4: 10 ms) and costs later ones nothing measurable.
pub const GROW_AHEAD_LONG_BYTES: usize = 2 << 30;
pub const GROW_AHEAD_SHORT_BYTES: usize = 512 << 20;
pub const LONG_PREFILL_TOKENS: usize = 512;
/// Fully free segments are released after this long without prefill,
/// capture or restore.
pub const IDLE_RELEASE: Duration = Duration::from_secs(30);

/// The free committed backing to prepare before a prefill of `tokens`.
pub fn grow_ahead_target(tokens: usize) -> usize {
    grow_ahead_target_with(tokens, GROW_AHEAD_SHORT_BYTES)
}

/// [`grow_ahead_target`] with the model's target for short prefills in
/// place of [`GROW_AHEAD_SHORT_BYTES`]; never above the long target.
pub fn grow_ahead_target_with(tokens: usize, short_bytes: usize) -> usize {
    if tokens >= LONG_PREFILL_TOKENS {
        GROW_AHEAD_LONG_BYTES
    } else {
        short_bytes.min(GROW_AHEAD_LONG_BYTES)
    }
}

/// Device heap kept free for driver command submission (`kDispatchReserve`
/// of `src/core/hip/heap_placement.hpp`, `gufo_hip::DISPATCH_RESERVE`).
pub const DISPATCH_RESERVE: u64 = 4 << 30;

/// True when `bytes` can be taken from `free` and still leave
/// [`DISPATCH_RESERVE`] (`HeapFitsAboveReserve`).
pub fn heap_fits_above_reserve(free: u64, bytes: u64) -> bool {
    bytes <= free && free - bytes >= DISPATCH_RESERVE
}

/// True when a host-page registration that moved device heap free memory
/// from `free_before` to `free_after` still leaves [`DISPATCH_RESERVE`], or
/// took nothing from the heap. Whether registered pages are charged to the
/// heap differs between hosts, so the caller measures it (Gufo #903).
pub fn registration_keeps_reserve(free_before: u64, free_after: u64) -> bool {
    free_after >= free_before.min(DISPATCH_RESERVE)
}

/// True when registering `bytes` took at least half of them from the device
/// heap, so this host charges registered pages. Smaller drops are taken as
/// concurrent allocations rather than the registration itself.
pub fn registration_charged(bytes: u64, free_before: u64, free_after: u64) -> bool {
    free_before > free_after && free_before - free_after >= bytes / 2
}

/// State pages a pool's segments can be committed from (Gufo's
/// `BackingPoolConfig::lendable`): a [`LendableRange`] whose pages the CPU
/// and the device reach at one address, and the cache memory over them.
pub trait StatePages: LendableRange + std::fmt::Debug {
    /// Cache memory over pages `[first, first + count)`. Only committed
    /// pages that are not lent may be read, written or copied; the memory
    /// refuses the rest.
    fn memory(self: Arc<Self>, first: usize, count: usize) -> Result<Arc<dyn Memory>>;
}

/// Asked whether a segment of the given bytes may take state pages.
pub type AdmitStatePages = Arc<dyn Fn(usize) -> bool + Send + Sync>;

/// Evicts one retained checkpoint so sessions can borrow its pages back;
/// false when none can go.
pub type Shed = Arc<dyn Fn() -> bool + Send + Sync>;

/// Asked before lending any page; false lends none.
pub type MayLend = Arc<dyn Fn() -> bool + Send + Sync>;

/// Free pages in the state pool now.
pub type StatePoolFreePages = Arc<dyn Fn() -> usize + Send + Sync>;

/// Commits host pages for payload backing.
pub trait PageProvider: Send + Sync {
    /// At least `bytes` of zeroed host memory: pinned when possible, pageable
    /// otherwise. Dropping the memory releases its pages.
    fn commit(&self, bytes: usize) -> Result<Arc<dyn Memory>>;

    /// Free bytes of the device heap, when the platform reports them.
    fn device_heap_free(&self) -> Option<usize> {
        None
    }
}

/// Zeroed pageable host memory: the provider without a device.
#[derive(Debug, Default)]
pub struct HostPageProvider;

impl PageProvider for HostPageProvider {
    fn commit(&self, bytes: usize) -> Result<Arc<dyn Memory>> {
        Ok(HostMemory::zeroed(bytes))
    }
}

/// One committed segment: its pages and the original pool handles of its
/// blocks. Every region of a block holds the segment; the pages drop first,
/// then the block charges.
pub struct SegmentMemory {
    pages: Arc<dyn Memory>,
    blocks: Vec<ResourceCharge>,
    bytes: usize,
    /// State pages of the pool's range: never released whole; their free
    /// pages go back to the host only under pressure.
    state_pages: bool,
}

impl SegmentMemory {
    /// The provider's memory behind this segment.
    pub fn pages(&self) -> &Arc<dyn Memory> {
        &self.pages
    }
}

impl Memory for SegmentMemory {
    fn len(&self) -> usize {
        self.bytes
    }

    fn is_host(&self) -> bool {
        self.pages.is_host()
    }

    fn is_pinned(&self) -> bool {
        self.pages.is_pinned()
    }

    fn read(&self, offset: usize, len: usize, f: &mut dyn FnMut(&[u8])) -> Result<()> {
        self.pages.read(offset, len, f)
    }

    fn write(&self, offset: usize, len: usize, f: &mut dyn FnMut(&mut [u8])) -> Result<()> {
        self.pages.write(offset, len, f)
    }
}

/// The same bytes as a region of the provider's memory, for transfers that
/// need the provider's concrete type (a segment adds no offset).
pub fn resolve(region: &Region) -> Result<Region> {
    match region.downcast::<SegmentMemory>() {
        Some(segment) => Region::of(segment.pages.clone(), region.offset(), region.len()),
        None => Ok(region.clone()),
    }
}

/// Retains physical storage as well as accounting while a disk job holds it.
#[derive(Clone)]
pub struct BackingPin {
    _pin: PersistencePin,
    _memory: Region,
}

/// A run of blocks assigned to one payload. The whole run is charged,
/// including unused capacity. Dropping an unconverted block cancels the
/// capture; convert only after the copy succeeded. Keep this handle (or a
/// pin) until all users of its region have drained.
pub struct BackingBlock {
    region: Region,
    reservation: ResourceReservation,
    charge: ResourceCharge,
}

impl BackingBlock {
    /// The run's bytes (its full capacity).
    pub fn bytes(&self) -> &Region {
        &self.region
    }

    pub fn info(&self) -> Result<ResourceAllocationInfo> {
        if self.reservation.is_active() {
            self.reservation.info()
        } else {
            self.charge.info()
        }
    }

    /// Consumes the reservation once the copy into the block succeeded; a
    /// failed conversion keeps it.
    pub fn convert(&mut self) -> Result<()> {
        self.charge = self.reservation.convert()?;
        Ok(())
    }

    /// The converted block as a committed payload.
    pub fn take_payload(self) -> Result<Payload> {
        if !self.charge.is_active() || self.reservation.is_active() {
            return Err(Error::Logic("backing capture has not completed"));
        }
        Payload::committed(self.charge, self.region)
    }

    /// Consumes an unconverted assigned block as borrowed checkpoint backing.
    /// The payload is a prefix of the block; accounting still charges its
    /// full capacity. The rows keep the segment after the pool is gone.
    pub fn borrow<A: Adapter + ?Sized>(
        self,
        lease: &mut SlotLease<A>,
        component: ComponentId,
        first: Rows,
        end: Rows,
        payload_bytes: usize,
        source: Option<Region>,
    ) -> Result<Arc<BorrowedRows>> {
        if !self.reservation.is_active() || payload_bytes > self.region.len() {
            return Err(Error::InvalidArgument("invalid borrowed backing block"));
        }
        let bytes = self.region.prefix(payload_bytes)?;
        lease.borrow(
            component,
            first,
            end,
            AssignedBacking {
                reservation: self.reservation,
                owner: self.region,
                bytes,
            },
            source,
        )
    }

    pub fn pin_persistence(&self) -> Result<BackingPin> {
        let pin = if self.reservation.is_active() {
            self.reservation.pin_persistence()?
        } else {
            self.charge.pin_persistence()?
        };
        Ok(BackingPin {
            _pin: pin,
            _memory: self.region.clone(),
        })
    }
}

/// Asked before committing a segment of `bytes`; false keeps the pool at its
/// current size, for example to leave host memory to the system.
pub type AdmitSegment = Arc<dyn Fn(usize) -> bool + Send + Sync>;

/// Receives the pool's info log lines.
pub type BackingEvent = Arc<dyn Fn(&str) + Send + Sync>;

/// Asked after a segment of `bytes` committed, with the device heap's free
/// bytes before and after; false releases the segment again.
pub type KeepSegment = Arc<dyn Fn(usize, usize, usize) -> bool + Send + Sync>;

#[derive(Clone, Default)]
pub struct BackingPoolConfig {
    /// A share of the RAM budget, including metadata headroom. Block sizes
    /// are page multiples.
    pub ram_bytes: usize,
    pub block_bytes: usize,
    pub metadata_headroom_bytes: usize,
    /// Bytes committed at a time (a block multiple); zero commits the whole
    /// capacity as one segment, still only when a capture first needs it.
    pub segment_bytes: usize,
    pub admit_segment: Option<AdmitSegment>,
    /// Requires a provider that reports the device heap; a failed heap query
    /// refuses the segment.
    pub keep_segment: Option<KeepSegment>,
    /// Idle time before every fully free segment is released; `None` is
    /// [`IDLE_RELEASE`] (tests shorten it).
    pub idle_release: Option<Duration>,
    /// Info log lines: growth ahead of a prefill and idle releases.
    pub on_event: Option<BackingEvent>,
    /// State pages to commit segments from, so sessions can borrow whole
    /// free pages back. Needs on-demand segments and blocks that divide a
    /// page; otherwise ignored. A segment takes state pages when
    /// `admit_state_pages` allows them, else host pages under
    /// `admit_segment`, as without state pages; only state pages are lent.
    pub lendable: Option<Arc<dyn StatePages>>,
    pub admit_state_pages: Option<AdmitStatePages>,
    /// Evicts one retained checkpoint when too few pages are free; runs on
    /// the state pool's thread without any lock of this pool.
    pub shed: Option<Shed>,
    /// Asked before lending any page; `None` always lends. A backing that
    /// only stages captures on their way to disk has nothing to shed, and
    /// every page lent away refuses a capture (Gufo #1272).
    pub may_lend: Option<MayLend>,
    /// Optional: free pages in the state pool now. A checkpoint that shares
    /// session pages returns them straight to that pool when it is evicted,
    /// so a shed can satisfy a borrower without freeing a page of this
    /// pool: lending stops evicting once the state pool gained what was
    /// asked (Gufo #1308).
    pub state_pool_free_pages: Option<StatePoolFreePages>,
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

enum Growth {
    /// Another thread committed meanwhile: search again.
    Retry,
    Committed,
    Refused,
}

/// The pool's shared state, used by capture threads, the grow-ahead helper
/// and the idle releaser.
struct Shared {
    ledger: ResourceLedger,
    provider: Arc<dyn PageProvider>,
    block_bytes: usize,
    capacity: usize,
    segment_blocks: usize,
    /// Committed segments. A segment held only here has no block in use.
    segments: Mutex<Vec<Option<Arc<SegmentMemory>>>>,
    /// Increments with every committed segment.
    generation: AtomicU64,
    commits: AtomicUsize,
    /// Next-fit cursors (global block indices): rows and tails advance from
    /// the bottom, private states from the top, so restores can join
    /// adjacent row chunks and replaced private states do not fragment the
    /// longer-lived rows. Both may use the whole pool.
    next: AtomicUsize,
    next_private: AtomicUsize,
    /// Serializes commits and releases.
    growth: Mutex<()>,
    admit_segment: Option<AdmitSegment>,
    keep_segment: Option<KeepSegment>,
    growing_ahead: AtomicBool,
    /// Signalled, under its mutex, each time `growing_ahead` clears.
    ahead_idle: (Mutex<()>, Condvar),
    /// Free bytes the ahead thread grows to; a later, larger reserve raises
    /// it while the thread runs.
    ahead_target: AtomicUsize,
    /// Free committed bytes the idle release keeps ([`CommittedBackingPool::reserve`]).
    keep_free: AtomicUsize,
    idle: Mutex<Idle>,
    idle_changed: Condvar,
    idle_release: Duration,
    on_event: Option<BackingEvent>,
    lending: Option<Lending>,
    /// Set once loading ends: state pages then come only from free host
    /// memory, never from reclaim.
    serving: AtomicBool,
    _metadata: ResourceCharge,
}

/// The pool's state pages and what it lent of them.
struct Lending {
    range: Arc<dyn StatePages>,
    /// Blocks per state page.
    page_blocks: usize,
    admit: Option<AdmitStatePages>,
    shed: Option<Shed>,
    may_lend: Option<MayLend>,
    state_pool_free_pages: Option<StatePoolFreePages>,
    /// Per state page: why its blocks are reserved, if they are.
    held: Mutex<Vec<Option<Held>>>,
    lent_pages: AtomicUsize,
    lent_total: AtomicUsize,
    /// Bytes of state pages given back to the host and not committed again.
    surrendered_bytes: AtomicUsize,
}

/// The reservation of a state page's blocks, and why they are reserved.
struct Held {
    why: HeldFor,
    /// Dropping it frees the blocks.
    _reservation: ResourceReservation,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum HeldFor {
    /// Lent to a session until it comes back.
    Lent,
    /// Given back to the host until growth commits it again.
    Surrendered,
    /// A decommit could not unmap it: reserved for good.
    Retired,
}

impl Held {
    fn new(why: HeldFor, reservation: ResourceReservation) -> Self {
        Self {
            why,
            _reservation: reservation,
        }
    }
}

struct Idle {
    last: Instant,
    /// Activity since the last idle release.
    armed: bool,
    stop: bool,
}

/// The pool of committed backing. Thread safe: growth ahead of a prefill
/// runs on one helper thread at a time, and a capture that finds no free run
/// commits one segment on its own thread.
pub struct CommittedBackingPool {
    shared: Arc<Shared>,
    ahead: Mutex<Option<JoinHandle<()>>>,
    idle: Option<JoinHandle<()>>,
}

impl CommittedBackingPool {
    /// Reserves metadata for every block; commits no page. The ledger
    /// outlives the pool's charges.
    pub fn new(
        ledger: &ResourceLedger,
        provider: Arc<dyn PageProvider>,
        config: BackingPoolConfig,
    ) -> Result<Self> {
        if config.block_bytes == 0
            || !config.block_bytes.is_multiple_of(PAGE)
            || config.metadata_headroom_bytes > config.ram_bytes
            || !config.segment_bytes.is_multiple_of(config.block_bytes)
        {
            return Err(Error::InvalidArgument(
                "invalid committed backing budget/block size",
            ));
        }
        let capacity = (config.ram_bytes - config.metadata_headroom_bytes) / config.block_bytes;
        // Headroom also covers the ledger's per-block bookkeeping, borrower
        // tokens, pins and allocator overhead.
        const METADATA_PER_BLOCK: usize = 1024;
        let state_bytes = std::mem::size_of::<Shared>();
        if config.metadata_headroom_bytes < state_bytes
            || capacity > (config.metadata_headroom_bytes - state_bytes) / METADATA_PER_BLOCK
        {
            return Err(Error::InvalidArgument(
                "insufficient backing metadata headroom",
            ));
        }
        let metadata = charge(
            ledger,
            ResourceCategory::Metadata,
            config.metadata_headroom_bytes,
        )?;
        let mut segment_blocks = if config.segment_bytes != 0 {
            config.segment_bytes / config.block_bytes
        } else {
            capacity.max(1)
        };
        // State pages need on-demand segments of whole pages, blocks that
        // divide a page, and a range that holds the whole capacity.
        let lending = config.lendable.filter(|range| {
            let page = range.page_bytes();
            config.segment_bytes != 0
                && capacity != 0
                && page != 0
                && page.is_multiple_of(config.block_bytes)
                && range.bytes() >= (capacity * config.block_bytes).div_ceil(page) * page
        });
        let lending = lending.map(|range| {
            let page_blocks = range.page_bytes() / config.block_bytes;
            // Segments in whole pages, so each starts on a page of its own.
            segment_blocks = segment_blocks.div_ceil(page_blocks) * page_blocks;
            Lending {
                range,
                page_blocks,
                admit: config.admit_state_pages,
                shed: config.shed,
                may_lend: config.may_lend,
                state_pool_free_pages: config.state_pool_free_pages,
                held: Mutex::new((0..capacity.div_ceil(page_blocks)).map(|_| None).collect()),
                lent_pages: AtomicUsize::new(0),
                lent_total: AtomicUsize::new(0),
                surrendered_bytes: AtomicUsize::new(0),
            }
        });
        let segment_count = capacity.div_ceil(segment_blocks);
        let shared = Arc::new(Shared {
            ledger: ledger.clone(),
            provider,
            block_bytes: config.block_bytes,
            capacity,
            segment_blocks,
            segments: Mutex::new((0..segment_count).map(|_| None).collect()),
            generation: AtomicU64::new(0),
            commits: AtomicUsize::new(0),
            next: AtomicUsize::new(0),
            next_private: AtomicUsize::new(usize::MAX),
            growth: Mutex::new(()),
            admit_segment: config.admit_segment,
            keep_segment: config.keep_segment,
            growing_ahead: AtomicBool::new(false),
            ahead_idle: (Mutex::new(()), Condvar::new()),
            ahead_target: AtomicUsize::new(0),
            keep_free: AtomicUsize::new(0),
            idle: Mutex::new(Idle {
                last: Instant::now(),
                armed: false,
                stop: false,
            }),
            idle_changed: Condvar::new(),
            idle_release: config.idle_release.unwrap_or(IDLE_RELEASE),
            on_event: config.on_event,
            lending,
            serving: AtomicBool::new(false),
            _metadata: metadata,
        });
        if let Some(lending) = &shared.lending {
            let select = Arc::downgrade(&shared);
            let restore = select.clone();
            lending.range.set_owner(
                Arc::new(move |pages, out: &mut Vec<usize>| {
                    select
                        .upgrade()
                        .map_or(0, |shared| shared.select_pages(pages, out))
                }),
                Arc::new(move |page| {
                    if let Some(shared) = restore.upgrade() {
                        shared.restore_page(page);
                    }
                }),
            );
        }
        let idle = {
            let shared = shared.clone();
            std::thread::Builder::new()
                .name("cache-backing-idle".into())
                .spawn(move || shared.run_idle())
                .map_err(Error::Io)?
        };
        Ok(Self {
            shared,
            ahead: Mutex::new(None),
            idle: Some(idle),
        })
    }

    /// A run of blocks for `payload_bytes` (one block for zero). `None`
    /// declines the capture: no run fits and the pool may not grow, or a
    /// segment could not be committed.
    pub fn try_acquire(
        &self,
        category: ResourceCategory,
        payload_bytes: usize,
    ) -> Result<Option<BackingBlock>> {
        let shared = &self.shared;
        if !matches!(
            category,
            ResourceCategory::BackingAssigned
                | ResourceCategory::PrivateState
                | ResourceCategory::PrivateTail
        ) {
            return Err(Error::InvalidArgument(
                "invalid backing assignment category",
            ));
        }
        shared.note_activity();
        let blocks = shared.blocks_for(payload_bytes);
        if blocks > shared.segment_blocks.min(shared.capacity) {
            return Ok(None);
        }
        let from_end = category == ResourceCategory::PrivateState;
        loop {
            let generation = shared.generation.load(Ordering::Acquire);
            // The search reads the segment table in place under its lock, as
            // C++ searches one ledger snapshot: no copy of the table per
            // payload. Growth and releases wait for it.
            let segments = lock(&shared.segments);
            // A full pool is the usual reason for a miss. The ledger's free
            // backing bounds this pool's, so skip a scan that cannot succeed.
            if shared.free_backing() >= blocks * shared.block_bytes
                && let Some(block) = shared.search(&segments, blocks, category, from_end)?
            {
                drop(segments);
                return Ok(Some(block));
            }
            drop(segments);
            match shared.grow(generation)? {
                Growth::Retry | Growth::Committed => {}
                Growth::Refused => return Ok(None),
            }
        }
    }

    /// Prepares `reserve_bytes` of free committed backing on a helper thread
    /// so a later capture finds it ready (C++ `GrowAhead`), bounded by the
    /// capacity. At most one grower runs; a larger reserve asked while it
    /// runs raises its target, a smaller one or one already free does
    /// nothing. Free segments beyond the target stay until the idle release.
    pub fn grow_ahead(&self, reserve_bytes: usize) {
        let shared = &self.shared;
        shared.note_activity();
        if reserve_bytes == 0 || shared.block_count() == shared.capacity {
            return;
        }
        let target = reserve_bytes.min(shared.capacity * shared.block_bytes);
        let mut ahead = lock(&self.ahead);
        // A running thread follows the largest reserve asked of it. It
        // rechecks the target after clearing its flag, so either it sees
        // this raise and keeps the flag, or the flag is ours below and a new
        // thread starts.
        shared.ahead_target.fetch_max(target, Ordering::AcqRel);
        if shared.growing_ahead.swap(true, Ordering::AcqRel) {
            return;
        }
        // No thread grows now: one that cleared its flag only has to return,
        // so the join below never waits for growth.
        if shared.free_backing() >= target {
            shared.stop_growing_ahead();
            return;
        }
        shared.ahead_target.store(target, Ordering::Release);
        if let Some(previous) = ahead.take() {
            let _ = previous.join();
        }
        let worker = shared.clone();
        let spawned = std::thread::Builder::new()
            .name("cache-backing-ahead".into())
            .spawn(move || {
                loop {
                    let started = Instant::now();
                    let commits = worker.commits.load(Ordering::Relaxed);
                    let mut exhausted = false;
                    while worker.free_backing() < worker.ahead_target.load(Ordering::Acquire) {
                        let seen = worker.generation.load(Ordering::Acquire);
                        match worker.grow(seen) {
                            Ok(Growth::Committed | Growth::Retry) => {}
                            Ok(Growth::Refused) | Err(_) => {
                                exhausted = true;
                                break;
                            }
                        }
                    }
                    let grown = worker.commits.load(Ordering::Relaxed) - commits;
                    if grown != 0 {
                        worker.event(&format!(
                            "schema=component-cache-v1 event=backing_prepared committed_bytes={} segments={} long_term_pinned_bytes=0 grown_segments={grown} target_bytes={} grow_ms={:.3}",
                            worker.block_count() * worker.block_bytes,
                            worker.segment_count(),
                            worker.ahead_target.load(Ordering::Acquire),
                            started.elapsed().as_secs_f64() * 1e3
                        ));
                    }
                    worker.stop_growing_ahead();
                    if exhausted
                        || worker.free_backing() >= worker.ahead_target.load(Ordering::Acquire)
                        || worker.growing_ahead.swap(true, Ordering::AcqRel)
                    {
                        return;
                    }
                }
            });
        match spawned {
            Ok(handle) => *ahead = Some(handle),
            Err(_) => shared.stop_growing_ahead(),
        }
    }

    /// Commits `bytes` of free backing now (bounded by the capacity) and
    /// keeps that much free through idle releases: a reserve that the first
    /// captures, and those after an idle period, find committed. Where
    /// segment admission refuses (host or device heap reserve), less is
    /// committed; the idle release still keeps up to `bytes` free.
    pub fn reserve(&self, bytes: usize) {
        let shared = &self.shared;
        let bytes = bytes.min(shared.capacity * shared.block_bytes);
        shared.keep_free.store(bytes, Ordering::Release);
        self.grow_ahead(bytes);
        self.wait_for_growth();
    }

    /// Returns once no thread grows ahead: the reserve asked for is free, or
    /// growth stopped short of it. Unlike
    /// [`wait_for_growth`](Self::wait_for_growth) it takes no lock other
    /// threads need, so they keep calling [`grow_ahead`](Self::grow_ahead)
    /// and [`try_acquire`](Self::try_acquire) meanwhile. A reserve raised
    /// while it waits may hand growth to a new thread, which it does not
    /// wait for.
    pub fn wait_while_growing_ahead(&self) {
        let shared = &self.shared;
        let (mutex, idle) = &shared.ahead_idle;
        let mut guard = lock(mutex);
        while shared.growing_ahead.load(Ordering::Acquire) {
            guard = idle.wait(guard).unwrap_or_else(PoisonError::into_inner);
        }
    }

    /// Waits for the grow-ahead helper.
    pub fn wait_for_growth(&self) {
        if let Some(handle) = lock(&self.ahead).take() {
            let _ = handle.join();
        }
    }

    /// Records a restore (or other cache use) for the idle release.
    pub fn note_activity(&self) {
        self.shared.note_activity();
    }

    /// Releases fully free segments that free committed backing of at least
    /// `keep_bytes` can spare; returns the released bytes.
    pub fn trim(&self, keep_bytes: usize) -> usize {
        let _growth = lock(&self.shared.growth);
        self.shared.trim_locked(keep_bytes)
    }

    /// Releases every fully free segment beyond the reserve now, as the idle
    /// release does.
    pub fn release_free(&self) -> usize {
        self.shared.release_idle()
    }

    /// Gives up to about `bytes` of committed backing whose blocks are all
    /// free back to the host and returns the bytes released (`Surrender`,
    /// host memory pressure): whole state pages from the top first, their
    /// blocks reserved until growth commits them again, before any new
    /// segment and under the same admission rule; then whole segments of
    /// host pages from the top, the reserve included, which come back as
    /// captures need them, under the usual growth rules. Nothing is evicted
    /// here. Call it only while no device work runs: unmapping a state page
    /// waits for the device.
    pub fn surrender(&self, bytes: usize) -> usize {
        if bytes == 0 {
            return 0;
        }
        let shared = &self.shared;
        let before = shared.segment_count();
        let (state_pages, released) = {
            let _growth = lock(&shared.growth);
            let state_pages = shared.surrender_state_pages(bytes);
            let mut released = state_pages * shared.page_bytes();
            let mut taken = Vec::new();
            {
                let mut segments = lock(&shared.segments);
                for slot in segments.iter_mut().rev() {
                    if released >= bytes {
                        break;
                    }
                    // Segments of state pages stay; their free pages went
                    // above.
                    if slot.as_ref().is_some_and(|segment| {
                        Arc::strong_count(segment) == 1 && !segment.state_pages
                    }) && let Some(segment) = slot.take()
                    {
                        released += segment.bytes;
                        taken.push(segment);
                    }
                }
            }
            // Pages drop before their block charges.
            drop(taken);
            (state_pages, released)
        };
        if released != 0 {
            shared.event(&format!(
                "schema=component-cache-v1 event=backing_released reason=host_pressure segments={} state_pages={state_pages} released_bytes={released} committed_bytes={}",
                before - shared.segment_count(),
                shared.block_count() * shared.block_bytes
            ));
        }
        released
    }

    /// Bytes of state pages given back to the host and not committed again
    /// (`SurrenderedBytes` without the host segments, which leave the pool).
    pub fn surrendered_bytes(&self) -> usize {
        self.shared.lending.as_ref().map_or(0, |lending| {
            lending.surrendered_bytes.load(Ordering::Relaxed)
        })
    }

    /// Ends loading: with state pages, later segments take free host pages
    /// only, since a page made by reclaim may compact beside running work.
    pub fn start_serving(&self) {
        self.shared.serving.store(true, Ordering::Release);
    }

    /// True when segments may be state pages that sessions can borrow.
    pub fn lends(&self) -> bool {
        self.shared.lending.is_some()
    }

    /// Pages lent to sessions now.
    pub fn lent_pages(&self) -> usize {
        self.shared
            .lending
            .as_ref()
            .map_or(0, |lending| lending.lent_pages.load(Ordering::Relaxed))
    }

    /// Pages lent to sessions since the pool was created.
    pub fn lent_pages_total(&self) -> usize {
        self.shared
            .lending
            .as_ref()
            .map_or(0, |lending| lending.lent_total.load(Ordering::Relaxed))
    }

    /// Committed bytes of segments of host pages: what releases can give
    /// back once their payloads are gone. Segments of state pages stay.
    pub fn host_page_bytes(&self) -> usize {
        lock(&self.shared.segments)
            .iter()
            .flatten()
            .filter(|segment| !segment.state_pages)
            .map(|segment| segment.bytes)
            .sum()
    }

    /// Committed bytes [`surrender`](Self::surrender) can give back once
    /// their payloads are gone: segments of host pages, and the state pages
    /// that are neither lent, given back already, nor retired.
    pub fn releasable_bytes(&self) -> usize {
        let shared = &self.shared;
        let host = self.host_page_bytes();
        let Some(lending) = &shared.lending else {
            return host;
        };
        let state: usize = lock(&shared.segments)
            .iter()
            .flatten()
            .filter(|segment| segment.state_pages)
            .map(|segment| segment.bytes)
            .sum();
        let held = lock(&lending.held).iter().flatten().count() * shared.page_bytes();
        host + state.saturating_sub(held)
    }

    /// Rejects a whole capture only when its rounded payloads exceed free
    /// plus uncommitted capacity. Allocates nothing; fragmentation, growth
    /// limits and races still need [`CommittedBackingPool::try_acquire`].
    /// `held_bytes` is budget that payloads outside the pool hold (rows that
    /// share session pages, Gufo #1308): the pool cannot grow into it.
    pub fn can_fit(&self, payloads: &[PayloadRequest], held_bytes: usize) -> bool {
        let shared = &self.shared;
        let mut needed = 0usize;
        for payload in payloads {
            let blocks = shared.blocks_for(payload.bytes);
            if blocks > shared.segment_blocks.min(shared.capacity)
                || blocks > shared.capacity - needed
            {
                return false;
            }
            needed += blocks;
        }
        // Read the committed size first: concurrent growth can then only
        // overestimate the space, leaving admission to `try_acquire`.
        let growable = shared.capacity - shared.block_count();
        // Payloads kept outside the pool hold budget the pool cannot grow
        // into.
        let held = held_bytes.div_ceil(shared.block_bytes);
        let uncommitted = growable - growable.min(held);
        if needed <= uncommitted {
            return true;
        }
        // Other pools on this ledger can make this bound optimistic; it never
        // rejects a capture whose allocations could fit.
        needed - uncommitted <= shared.free_backing() / shared.block_bytes
    }

    /// Committed blocks.
    pub fn block_count(&self) -> usize {
        self.shared.block_count()
    }

    pub fn committed_bytes(&self) -> usize {
        self.block_count() * self.shared.block_bytes
    }

    /// Committed segments (C++ `PageCommitAllocations`).
    pub fn page_commit_allocations(&self) -> usize {
        self.shared.segment_count()
    }

    /// Segments committed since the pool was created, including released
    /// ones.
    pub fn segment_commits(&self) -> usize {
        self.shared.commits.load(Ordering::Relaxed)
    }

    /// Committed bytes the provider pinned.
    pub fn pinned_bytes(&self) -> usize {
        lock(&self.shared.segments)
            .iter()
            .flatten()
            .filter(|segment| segment.pages.is_pinned())
            .map(|segment| segment.bytes)
            .sum()
    }

    /// Linux long-term page pins (io_uring) are not used; registered pages
    /// remain the pinning path.
    pub fn long_term_pinned_bytes(&self) -> usize {
        0
    }

    /// Free committed backing (the ledger's free pool bytes).
    pub fn free_bytes(&self) -> usize {
        self.shared.free_backing()
    }

    pub fn capacity_blocks(&self) -> usize {
        self.shared.capacity
    }

    pub fn block_bytes(&self) -> usize {
        self.shared.block_bytes
    }

    pub fn segment_bytes(&self) -> usize {
        self.shared.segment_blocks * self.shared.block_bytes
    }
}

impl Drop for CommittedBackingPool {
    fn drop(&mut self) {
        self.wait_for_growth();
        lock(&self.shared.idle).stop = true;
        self.shared.idle_changed.notify_all();
        if let Some(handle) = self.idle.take() {
            let _ = handle.join();
        }
    }
}

impl Shared {
    fn event(&self, line: &str) {
        if let Some(on_event) = &self.on_event {
            on_event(line);
        }
    }

    fn segment_len(&self, segment: usize) -> usize {
        self.segment_blocks
            .min(self.capacity - segment * self.segment_blocks)
    }

    fn block_count(&self) -> usize {
        lock(&self.segments)
            .iter()
            .enumerate()
            .filter(|(_, segment)| segment.is_some())
            .map(|(index, _)| self.segment_len(index))
            .sum()
    }

    fn segment_count(&self) -> usize {
        lock(&self.segments).iter().flatten().count()
    }

    fn blocks_for(&self, payload_bytes: usize) -> usize {
        if payload_bytes == 0 {
            1
        } else {
            1 + (payload_bytes - 1) / self.block_bytes
        }
    }

    fn free_backing(&self) -> usize {
        self.ledger
            .snapshot()
            .category(ResourceCategory::BackingFree)
    }

    /// Clears `growing_ahead` and wakes its waiters.
    fn stop_growing_ahead(&self) {
        self.growing_ahead.store(false, Ordering::Release);
        let _guard = lock(&self.ahead_idle.0);
        self.ahead_idle.1.notify_all();
    }

    fn note_activity(&self) {
        let mut idle = lock(&self.idle);
        idle.last = Instant::now();
        if !idle.armed {
            idle.armed = true;
            drop(idle);
            self.idle_changed.notify_all();
        }
    }

    /// Releases fully free segments, highest first, that free committed
    /// backing of at least `keep_bytes` can spare; the growth lock is held.
    /// A segment held
    /// only by the pool has no block in use: every payload, borrower and
    /// capture holds a region of it. Pages drop before their block charges.
    fn trim_locked(&self, keep_bytes: usize) -> usize {
        let mut free = self.free_backing();
        if free <= keep_bytes {
            return 0;
        }
        let mut released = Vec::new();
        {
            let mut segments = lock(&self.segments);
            for slot in segments.iter_mut().rev() {
                if free <= keep_bytes {
                    break;
                }
                if slot.as_ref().is_some_and(|segment| {
                    Arc::strong_count(segment) == 1
                        && !segment.state_pages
                        && free.saturating_sub(segment.bytes) >= keep_bytes
                }) && let Some(segment) = slot.take()
                {
                    free = free.saturating_sub(segment.bytes);
                    released.push(segment);
                }
            }
        }
        let bytes = released.iter().map(|segment| segment.bytes).sum();
        drop(released);
        bytes
    }

    /// Releases every fully free segment beyond the reserve.
    fn release_idle(&self) -> usize {
        let before = self.segment_count();
        let released = {
            let _growth = lock(&self.growth);
            self.trim_locked(self.keep_free.load(Ordering::Acquire))
        };
        if released != 0 {
            self.event(&format!(
                "schema=component-cache-v1 event=backing_released reason=idle segments={} released_bytes={released} committed_bytes={}",
                before - self.segment_count(),
                self.block_count() * self.block_bytes
            ));
        }
        released
    }

    /// The idle releaser: after `idle_release` without activity, releases
    /// every fully free segment beyond the reserve, then sleeps until the
    /// next activity.
    fn run_idle(&self) {
        let mut idle = lock(&self.idle);
        loop {
            if idle.stop {
                return;
            }
            if !idle.armed {
                idle = self
                    .idle_changed
                    .wait(idle)
                    .unwrap_or_else(PoisonError::into_inner);
                continue;
            }
            let deadline = idle.last + self.idle_release;
            let now = Instant::now();
            if now < deadline {
                idle = self
                    .idle_changed
                    .wait_timeout(idle, deadline - now)
                    .unwrap_or_else(PoisonError::into_inner)
                    .0;
                continue;
            }
            idle.armed = false;
            drop(idle);
            self.release_idle();
            idle = lock(&self.idle);
        }
    }

    /// Searches the windows of candidate run starts in order and reserves the
    /// first free run: from the next-fit cursor's segment on, then the other
    /// live segments, then the cursor segment's runs before (rows) or above
    /// (private states) the cursor. The cursors are read once per search.
    fn search(
        &self,
        segments: &[Option<Arc<SegmentMemory>>],
        blocks: usize,
        category: ResourceCategory,
        from_end: bool,
    ) -> Result<Option<BackingBlock>> {
        let count = segments.len();
        let live = |s: usize| segments[s].is_some();
        let window = |segment: usize, lo: usize, hi: usize| {
            self.search_window(segments, segment, lo, hi, blocks, category, from_end)
        };
        if from_end {
            let cursor = self
                .next_private
                .load(Ordering::Relaxed)
                .min(self.capacity - 1);
            let s0 = cursor / self.segment_blocks;
            let offset = cursor % self.segment_blocks;
            let len0 = self.segment_len(s0);
            if live(s0)
                && let Some(block) = window(s0, 0, offset + 1)?
            {
                return Ok(Some(block));
            }
            for s in (0..s0).rev().chain((s0 + 1..count).rev()) {
                if live(s)
                    && let Some(block) = window(s, 0, self.segment_len(s))?
                {
                    return Ok(Some(block));
                }
            }
            // Runs that end above the cursor, inspected last.
            if live(s0) && offset + 1 < len0 {
                return window(s0, (offset + 2).saturating_sub(blocks), len0);
            }
        } else {
            let mut cursor = self.next.load(Ordering::Relaxed);
            if cursor >= self.capacity {
                cursor = 0;
            }
            let s0 = cursor / self.segment_blocks;
            let offset = cursor % self.segment_blocks;
            let len0 = self.segment_len(s0);
            if live(s0)
                && let Some(block) = window(s0, offset, len0)?
            {
                return Ok(Some(block));
            }
            for s in (s0 + 1..count).chain(0..s0) {
                if live(s)
                    && let Some(block) = window(s, 0, self.segment_len(s))?
                {
                    return Ok(Some(block));
                }
            }
            // Runs that start below the cursor, inspected last.
            if live(s0) && offset > 0 {
                return window(s0, 0, len0.min(offset + blocks - 1));
            }
        }
        Ok(None)
    }

    /// The first free run of `blocks` starting in `[lo, hi)` of `segment`,
    /// reserved; moves the next-fit cursor past it.
    #[allow(clippy::too_many_arguments)]
    fn search_window(
        &self,
        segments: &[Option<Arc<SegmentMemory>>],
        index: usize,
        mut lo: usize,
        mut hi: usize,
        blocks: usize,
        category: ResourceCategory,
        from_end: bool,
    ) -> Result<Option<BackingBlock>> {
        let Some(segment) = &segments[index] else {
            return Ok(None);
        };
        while hi > lo && hi - lo >= blocks {
            let range = &segment.blocks[lo..hi];
            let offset = ResourceCharge::find_free_backing(range, blocks, from_end)?;
            if offset == range.len() {
                break;
            }
            let first = lo + offset;
            match ResourceCharge::reserve_backing_group(
                &segment.blocks[first..first + blocks],
                category,
            ) {
                Ok(reservation) => {
                    let global = index * self.segment_blocks + first;
                    if from_end {
                        self.next_private.store(
                            if global == 0 { usize::MAX } else { global - 1 },
                            Ordering::Relaxed,
                        );
                    } else {
                        let next = global + blocks;
                        self.next.store(
                            if next >= self.capacity { 0 } else { next },
                            Ordering::Relaxed,
                        );
                    }
                    let memory: Arc<dyn Memory> = segment.clone();
                    let region =
                        Region::of(memory, first * self.block_bytes, blocks * self.block_bytes)?;
                    return Ok(Some(BackingBlock {
                        region,
                        reservation,
                        charge: ResourceCharge::default(),
                    }));
                }
                // A racing assignment or an injected bookkeeping failure:
                // inspect each candidate only once per scan.
                Err(error) if error.is_alloc() => {
                    if from_end {
                        hi = first + blocks - 1;
                    } else {
                        lo = first + 1;
                    }
                }
                Err(error) => return Err(error),
            }
        }
        Ok(None)
    }

    /// Commits the lowest uncommitted segment unless another thread
    /// committed one after `seen`. State pages given back under host
    /// pressure come back first, under the same rule as new ones.
    fn grow(&self, seen: u64) -> Result<Growth> {
        let _growth = lock(&self.growth);
        if self.generation.load(Ordering::Acquire) != seen {
            return Ok(Growth::Retry);
        }
        if self.recommit() {
            self.generation.fetch_add(1, Ordering::Release);
            return Ok(Growth::Committed);
        }
        let Some(index) = lock(&self.segments).iter().position(Option::is_none) else {
            return Ok(Growth::Refused);
        };
        let count = self.segment_len(index);
        let bytes = count * self.block_bytes;
        // State pages first, when their own rule admits them; otherwise
        // host pages under `admit_segment`, as without state pages.
        let state_pages = self
            .lending
            .as_ref()
            .is_some_and(|lending| lending.admit.as_ref().is_some_and(|admit| admit(bytes)));
        if !state_pages
            && let Some(admit) = &self.admit_segment
            && !admit(bytes)
        {
            return Ok(Growth::Refused);
        }
        let mut reservations = Vec::with_capacity(count);
        for _ in 0..count {
            match self
                .ledger
                .reserve(ResourceCategory::BackingFree, self.block_bytes)
            {
                Ok(reservation) => reservations.push(reservation),
                Err(error) if error.is_alloc() => return Ok(Growth::Refused),
                Err(error) => return Err(error),
            }
        }
        if let Some(lending) = self.lending.as_ref().filter(|_| state_pages) {
            // Whole pages; segments start on page boundaries. The pages are
            // the device heap's own, so the rule has checked its reserve.
            let page = lending.range.page_bytes();
            let first = index * self.segment_blocks * self.block_bytes / page;
            let pages = bytes.div_ceil(page);
            if lending
                .range
                .commit(first, pages, !self.serving.load(Ordering::Acquire))
            {
                let memory = lending.range.clone().memory(first, pages)?;
                return self.install(index, memory, &mut reservations, bytes, true);
            }
            // Pages a partial commit made stay in the range for a later
            // segment.
            if let Some(admit) = &self.admit_segment
                && !admit(bytes)
            {
                return Ok(Growth::Refused);
            }
        }
        let heap_before = match &self.keep_segment {
            Some(_) => match self.provider.device_heap_free() {
                Some(free) => free,
                None => return Ok(Growth::Refused),
            },
            None => 0,
        };
        let Ok(pages) = self.provider.commit(bytes) else {
            return Ok(Growth::Refused);
        };
        if pages.len() < bytes {
            return Err(Error::Logic(
                "page provider committed fewer bytes than asked",
            ));
        }
        if let Some(keep) = &self.keep_segment {
            match self.provider.device_heap_free() {
                Some(heap_after) if keep(bytes, heap_before, heap_after) => {}
                // Free the pages before their reservations unwind.
                _ => {
                    drop(pages);
                    return Ok(Growth::Refused);
                }
            }
        }
        self.install(index, pages, &mut reservations, bytes, false)
    }

    /// Converts a new segment's block reservations and publishes it.
    fn install(
        &self,
        index: usize,
        pages: Arc<dyn Memory>,
        reservations: &mut [ResourceReservation],
        bytes: usize,
        state_pages: bool,
    ) -> Result<Growth> {
        let mut charges = Vec::with_capacity(reservations.len());
        for reservation in reservations {
            match reservation.convert() {
                Ok(charge) => charges.push(charge),
                Err(error) if error.is_alloc() => {
                    // Free the pages before the converted charges unwind.
                    drop(pages);
                    drop(charges);
                    return Ok(Growth::Refused);
                }
                Err(error) => return Err(error),
            }
        }
        let segment = Arc::new(SegmentMemory {
            pages,
            blocks: charges,
            bytes,
            state_pages,
        });
        lock(&self.segments)[index] = Some(segment);
        self.commits.fetch_add(1, Ordering::Relaxed);
        self.generation.fetch_add(1, Ordering::Release);
        Ok(Growth::Committed)
    }

    /// The bytes of one state page; 0 without state pages.
    fn page_bytes(&self) -> usize {
        self.lending
            .as_ref()
            .map_or(0, |lending| lending.range.page_bytes())
    }

    /// The blocks of state page `p` while its segment holds state pages.
    fn state_page_blocks<'a>(
        &self,
        lending: &Lending,
        segments: &'a [Option<Arc<SegmentMemory>>],
        p: usize,
    ) -> Option<&'a [ResourceCharge]> {
        let first = p * lending.page_blocks;
        let index = first / self.segment_blocks;
        let segment = segments
            .get(index)?
            .as_ref()
            .filter(|segment| segment.state_pages)?;
        let local = first - index * self.segment_blocks;
        // None for a partial last page.
        segment.blocks.get(local..local + lending.page_blocks)
    }

    /// Gives back whole committed state pages whose blocks are all free,
    /// from the top, until about `want` bytes went; the growth lock is held.
    /// Their blocks stay reserved ([`Held::Surrendered`]) until
    /// [`Shared::recommit`]. Returns the pages released.
    fn surrender_state_pages(&self, want: usize) -> usize {
        let Some(lending) = &self.lending else {
            return 0;
        };
        let page = lending.range.page_bytes();
        let mut chosen = Vec::new();
        {
            let segments = lock(&self.segments);
            let mut held = lock(&lending.held);
            for p in (0..held.len()).rev() {
                if chosen.len() * page >= want {
                    break;
                }
                if held[p].is_some() {
                    continue; // Lent, given back, or retired.
                }
                let Some(blocks) = self.state_page_blocks(lending, &segments, p) else {
                    continue; // Not committed, host pages, or a partial page.
                };
                if ResourceCharge::find_free_backing(blocks, blocks.len(), false)
                    .map_or(true, |offset| offset != 0)
                {
                    continue;
                }
                // A capture may take one of them meanwhile.
                let Ok(reservation) = ResourceCharge::reserve_backing_group(
                    blocks,
                    ResourceCategory::BackingAssigned,
                ) else {
                    continue;
                };
                held[p] = Some(Held::new(HeldFor::Surrendered, reservation));
                chosen.push(p);
            }
        }
        if chosen.is_empty() {
            return 0;
        }
        // Without this pool's locks: the range may wait for the device and
        // for graph captures, and regions return lent pages meanwhile.
        let result = lending.range.decommit(&chosen);
        let mut held = lock(&lending.held);
        for &p in &result.retired {
            if let Some(page) = held[p]
                .as_mut()
                .filter(|page| page.why == HeldFor::Surrendered)
            {
                page.why = HeldFor::Retired;
            }
        }
        // Pages the range kept committed are the cache's again.
        for &p in &chosen {
            if !result.released.contains(&p) && !result.retired.contains(&p) {
                held[p] = None;
            }
        }
        lending
            .surrendered_bytes
            .fetch_add(result.released.len() * page, Ordering::Relaxed);
        result.released.len()
    }

    /// Commits the lowest state page given back under host pressure again,
    /// at its address, when the state-page rule admits a page; the growth
    /// lock is held. False when none is given back or the rule or the host
    /// refuses: pinned segments and new growth then follow their own rules,
    /// as without state pages.
    fn recommit(&self) -> bool {
        let Some(lending) = &self.lending else {
            return false;
        };
        if lending.surrendered_bytes.load(Ordering::Relaxed) == 0 {
            return false;
        }
        let Some(p) = lock(&lending.held).iter().position(|held| {
            held.as_ref()
                .is_some_and(|held| held.why == HeldFor::Surrendered)
        }) else {
            return false;
        };
        let page = lending.range.page_bytes();
        if !lending.admit.as_ref().is_some_and(|admit| admit(page))
            || !lending
                .range
                .commit(p, 1, !self.serving.load(Ordering::Acquire))
        {
            return false;
        }
        lending.surrendered_bytes.fetch_sub(page, Ordering::Relaxed);
        // The reservation goes: the page's blocks are free again.
        let reservation = lock(&lending.held)[p].take();
        drop(reservation);
        true
    }

    /// Up to `want` committed state pages whose blocks are all free,
    /// reserved for sessions until [`Shared::restore_page`] (`SelectPages`):
    /// evicts one retained checkpoint at a time while too few are free. Runs
    /// on the state pool's thread.
    fn select_pages(&self, want: usize, out: &mut Vec<usize>) -> usize {
        // Bounds one pass: a few evictions free whole pages unless payloads
        // are fragmented, and the pool asks again while it is short.
        const MAX_SHEDS: usize = 16;
        let Some(lending) = &self.lending else {
            return 0;
        };
        if lending
            .may_lend
            .as_ref()
            .is_some_and(|may_lend| !may_lend())
        {
            return 0;
        }
        let start = out.len();
        let pool_free = || {
            lending
                .state_pool_free_pages
                .as_ref()
                .map_or(0, |free| free())
        };
        let pool_before = pool_free();
        for sheds in 0.. {
            {
                let segments = lock(&self.segments);
                let mut held = lock(&lending.held);
                // From the top: the forward cursor refills low blocks first.
                for p in (0..held.len()).rev() {
                    if out.len() - start >= want {
                        break;
                    }
                    if held[p].is_some() {
                        continue; // Lent, given back, or retired.
                    }
                    let Some(blocks) = self.state_page_blocks(lending, &segments, p) else {
                        continue; // Not committed, host pages, or a partial page.
                    };
                    if ResourceCharge::find_free_backing(blocks, blocks.len(), false)
                        .map_or(true, |offset| offset != 0)
                    {
                        continue;
                    }
                    // A capture may take one of them meanwhile.
                    let Ok(reservation) = ResourceCharge::reserve_backing_group(
                        blocks,
                        ResourceCategory::BackingAssigned,
                    ) else {
                        continue;
                    };
                    held[p] = Some(Held::new(HeldFor::Lent, reservation));
                    out.push(p);
                    lending.lent_pages.fetch_add(1, Ordering::Relaxed);
                    lending.lent_total.fetch_add(1, Ordering::Relaxed);
                }
            }
            if out.len() - start >= want
                || sheds == MAX_SHEDS
                || !lending.shed.as_ref().is_some_and(|shed| shed())
            {
                break;
            }
            // Pages the evicted checkpoint shared with sessions are already
            // back in the state pool.
            let now = pool_free();
            if now > pool_before && out.len() - start + (now - pool_before) >= want {
                break;
            }
        }
        out.len() - start
    }

    /// A lent page is back: its blocks are free again.
    fn restore_page(&self, page: usize) {
        let Some(lending) = &self.lending else {
            return;
        };
        let reservation = {
            let mut held = lock(&lending.held);
            held.get_mut(page)
                .filter(|slot| slot.as_ref().is_some_and(|held| held.why == HeldFor::Lent))
                .and_then(Option::take)
        };
        if reservation.is_some() {
            lending.lent_pages.fetch_sub(1, Ordering::Relaxed);
        }
    }
}

impl Drop for Shared {
    fn drop(&mut self) {
        if let Some(lending) = &self.lending {
            lending.range.clear_owner();
            // Reservations go before the blocks they hold.
            lock(&lending.held).clear();
        }
    }
}

impl std::fmt::Debug for CommittedBackingPool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CommittedBackingPool")
            .field("block_bytes", &self.shared.block_bytes)
            .field("capacity", &self.shared.capacity)
            .field("segment_blocks", &self.shared.segment_blocks)
            .finish_non_exhaustive()
    }
}
