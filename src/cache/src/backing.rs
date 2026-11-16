//! Committed host backing for captured payloads
//! (`src/core/hip/committed_backing.{hpp,cpp}`), committed only on demand.
//!
//! The pool divides its capacity into blocks and blocks into segments. A
//! segment is committed (pinned host pages from a [`PageProvider`], or
//! pageable ones when pinning is refused) only when a capture finds no free
//! run of blocks: nothing is committed at load and nothing ahead of prefill.
//! The pool holds segments weakly and every block region holds its segment,
//! so a segment's pages and its free-block charges are released as soon as
//! the last payload in it drops. A payload never spans two segments, and
//! adjacent block regions join only within one segment, so a joined transfer
//! never crosses a registration (Gufo #1117).

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, Weak};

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
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

enum Growth {
    /// Another thread committed meanwhile: search again.
    Retry,
    Committed(Arc<SegmentMemory>),
    Refused,
}

/// A window of candidate run starts in one segment: `[lo, hi)` of its
/// blocks holds every candidate run.
struct Window {
    segment: usize,
    lo: usize,
    hi: usize,
}

/// The pool of committed backing. Thread safe; a capture that finds no free
/// run commits one segment on its own thread.
pub struct CommittedBackingPool {
    ledger: ResourceLedger,
    provider: Arc<dyn PageProvider>,
    block_bytes: usize,
    capacity: usize,
    segment_blocks: usize,
    segments: Mutex<Vec<Weak<SegmentMemory>>>,
    /// Increments with every committed segment.
    generation: AtomicU64,
    commits: AtomicUsize,
    /// Next-fit cursors (global block indices): rows and tails advance from
    /// the bottom, private states from the top, so restores can join
    /// adjacent row chunks and replaced private states do not fragment the
    /// longer-lived rows. Both may use the whole pool.
    next: AtomicUsize,
    next_private: AtomicUsize,
    growth: Mutex<()>,
    admit_segment: Option<AdmitSegment>,
    keep_segment: Option<KeepSegment>,
    _metadata: ResourceCharge,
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
        let state_bytes = std::mem::size_of::<Self>();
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
        let segment_blocks = if config.segment_bytes != 0 {
            config.segment_bytes / config.block_bytes
        } else {
            capacity.max(1)
        };
        let segment_count = capacity.div_ceil(segment_blocks);
        Ok(Self {
            ledger: ledger.clone(),
            provider,
            block_bytes: config.block_bytes,
            capacity,
            segment_blocks,
            segments: Mutex::new((0..segment_count).map(|_| Weak::new()).collect()),
            generation: AtomicU64::new(0),
            commits: AtomicUsize::new(0),
            next: AtomicUsize::new(0),
            next_private: AtomicUsize::new(usize::MAX),
            growth: Mutex::new(()),
            admit_segment: config.admit_segment,
            keep_segment: config.keep_segment,
            _metadata: metadata,
        })
    }

    fn segment_len(&self, segment: usize) -> usize {
        self.segment_blocks
            .min(self.capacity - segment * self.segment_blocks)
    }

    fn live(&self) -> Vec<Option<Arc<SegmentMemory>>> {
        lock(&self.segments).iter().map(Weak::upgrade).collect()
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

    /// A run of blocks for `payload_bytes` (one block for zero). `None`
    /// declines the capture: no run fits and the pool may not grow, or a
    /// segment could not be committed.
    pub fn try_acquire(
        &self,
        category: ResourceCategory,
        payload_bytes: usize,
    ) -> Result<Option<BackingBlock>> {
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
        let blocks = self.blocks_for(payload_bytes);
        if blocks > self.segment_blocks.min(self.capacity) {
            return Ok(None);
        }
        let from_end = category == ResourceCategory::PrivateState;
        // Segments this call committed stay alive until it has searched them.
        let mut committed = Vec::new();
        loop {
            let generation = self.generation.load(Ordering::Acquire);
            let segments = self.live();
            // A full pool is the usual reason for a miss. The ledger's free
            // backing bounds this pool's, so skip a scan that cannot succeed.
            if self.free_backing() >= blocks * self.block_bytes
                && let Some(block) = self.search(&segments, blocks, category, from_end)?
            {
                return Ok(Some(block));
            }
            match self.grow(generation)? {
                Growth::Retry => {}
                Growth::Committed(segment) => committed.push(segment),
                Growth::Refused => return Ok(None),
            }
        }
    }

    fn windows(
        &self,
        segments: &[Option<Arc<SegmentMemory>>],
        blocks: usize,
        from_end: bool,
    ) -> Vec<Window> {
        let count = segments.len();
        let live = |s: usize| segments[s].is_some();
        let mut windows = Vec::with_capacity(count + 1);
        if from_end {
            let cursor = self
                .next_private
                .load(Ordering::Relaxed)
                .min(self.capacity - 1);
            let s0 = cursor / self.segment_blocks;
            let offset = cursor % self.segment_blocks;
            let len0 = self.segment_len(s0);
            if live(s0) {
                windows.push(Window {
                    segment: s0,
                    lo: 0,
                    hi: offset + 1,
                });
            }
            for s in (0..s0).rev().chain((s0 + 1..count).rev()) {
                if live(s) {
                    windows.push(Window {
                        segment: s,
                        lo: 0,
                        hi: self.segment_len(s),
                    });
                }
            }
            // Runs that end above the cursor, inspected last.
            if live(s0) && offset + 1 < len0 {
                windows.push(Window {
                    segment: s0,
                    lo: (offset + 2).saturating_sub(blocks),
                    hi: len0,
                });
            }
        } else {
            let mut cursor = self.next.load(Ordering::Relaxed);
            if cursor >= self.capacity {
                cursor = 0;
            }
            let s0 = cursor / self.segment_blocks;
            let offset = cursor % self.segment_blocks;
            let len0 = self.segment_len(s0);
            if live(s0) {
                windows.push(Window {
                    segment: s0,
                    lo: offset,
                    hi: len0,
                });
            }
            for s in (s0 + 1..count).chain(0..s0) {
                if live(s) {
                    windows.push(Window {
                        segment: s,
                        lo: 0,
                        hi: self.segment_len(s),
                    });
                }
            }
            // Runs that start below the cursor, inspected last.
            if live(s0) && offset > 0 {
                windows.push(Window {
                    segment: s0,
                    lo: 0,
                    hi: len0.min(offset + blocks - 1),
                });
            }
        }
        windows
    }

    fn search(
        &self,
        segments: &[Option<Arc<SegmentMemory>>],
        blocks: usize,
        category: ResourceCategory,
        from_end: bool,
    ) -> Result<Option<BackingBlock>> {
        for window in self.windows(segments, blocks, from_end) {
            let Some(segment) = &segments[window.segment] else {
                continue;
            };
            let (mut lo, mut hi) = (window.lo, window.hi);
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
                        let global = window.segment * self.segment_blocks + first;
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
                        let region = Region::of(
                            memory,
                            first * self.block_bytes,
                            blocks * self.block_bytes,
                        )?;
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
        }
        Ok(None)
    }

    /// Commits the lowest uncommitted segment unless another thread
    /// committed one after `seen`.
    fn grow(&self, seen: u64) -> Result<Growth> {
        let _growth = lock(&self.growth);
        if self.generation.load(Ordering::Acquire) != seen {
            return Ok(Growth::Retry);
        }
        let Some(index) = lock(&self.segments)
            .iter()
            .position(|segment| segment.strong_count() == 0)
        else {
            return Ok(Growth::Refused);
        };
        let count = self.segment_len(index);
        let bytes = count * self.block_bytes;
        if let Some(admit) = &self.admit_segment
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
        let mut charges = Vec::with_capacity(count);
        for reservation in &mut reservations {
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
        });
        lock(&self.segments)[index] = Arc::downgrade(&segment);
        self.commits.fetch_add(1, Ordering::Relaxed);
        self.generation.fetch_add(1, Ordering::Release);
        Ok(Growth::Committed(segment))
    }

    /// Rejects a whole capture only when its rounded payloads exceed free
    /// plus uncommitted capacity. Allocates nothing; fragmentation, growth
    /// limits and races still need [`CommittedBackingPool::try_acquire`].
    pub fn can_fit(&self, payloads: &[PayloadRequest]) -> bool {
        let mut needed = 0usize;
        for payload in payloads {
            let blocks = self.blocks_for(payload.bytes);
            if blocks > self.segment_blocks.min(self.capacity) || blocks > self.capacity - needed {
                return false;
            }
            needed += blocks;
        }
        // Read the committed size first: concurrent growth can then only
        // overestimate the space, leaving admission to `try_acquire`.
        let uncommitted = self.capacity - self.block_count();
        if needed <= uncommitted {
            return true;
        }
        // Other pools on this ledger can make this bound optimistic; it never
        // rejects a capture whose allocations could fit.
        needed - uncommitted <= self.free_backing() / self.block_bytes
    }

    /// Committed blocks (of live segments).
    pub fn block_count(&self) -> usize {
        lock(&self.segments)
            .iter()
            .enumerate()
            .filter(|(_, segment)| segment.strong_count() != 0)
            .map(|(index, _)| self.segment_len(index))
            .sum()
    }

    pub fn committed_bytes(&self) -> usize {
        self.block_count() * self.block_bytes
    }

    /// Live segments (C++ `PageCommitAllocations`).
    pub fn page_commit_allocations(&self) -> usize {
        lock(&self.segments)
            .iter()
            .filter(|segment| segment.strong_count() != 0)
            .count()
    }

    /// Segments committed since the pool was created, including released
    /// ones.
    pub fn segment_commits(&self) -> usize {
        self.commits.load(Ordering::Relaxed)
    }

    /// Committed bytes the provider pinned.
    pub fn pinned_bytes(&self) -> usize {
        self.live()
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

    pub fn capacity_blocks(&self) -> usize {
        self.capacity
    }

    pub fn block_bytes(&self) -> usize {
        self.block_bytes
    }

    pub fn segment_bytes(&self) -> usize {
        self.segment_blocks * self.block_bytes
    }
}

impl std::fmt::Debug for CommittedBackingPool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CommittedBackingPool")
            .field("block_bytes", &self.block_bytes)
            .field("capacity", &self.capacity)
            .field("segment_blocks", &self.segment_blocks)
            .finish_non_exhaustive()
    }
}
