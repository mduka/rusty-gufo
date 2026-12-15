//! Resource accounting (`src/cache/ledger.{hpp,cpp}`).
//!
//! Admission precedes allocation and capture; dropping a reservation rolls it
//! back. Convert only after allocation/commit/copy succeeds. No physical
//! allocator is called here. One short lock protects only counters and state
//! transitions; no callbacks, allocations, I/O or device waits run under it.
//! Shared state lives until the final handle, even if the facade is dropped
//! earlier.

use std::sync::atomic::{AtomicBool, AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Instant;

use crate::error::{Error, Result};
use crate::signal::Signal;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(u8)]
pub enum ResourceCategory {
    BackingFree,
    BackingAssigned,
    BackingMaterialized,
    PrivateState,
    PrivateTail,
    Metadata,
    TransferStaging,
}

pub const RESOURCE_CATEGORY_COUNT: usize = 7;

impl ResourceCategory {
    pub const ALL: [Self; RESOURCE_CATEGORY_COUNT] = [
        Self::BackingFree,
        Self::BackingAssigned,
        Self::BackingMaterialized,
        Self::PrivateState,
        Self::PrivateTail,
        Self::Metadata,
        Self::TransferStaging,
    ];

    pub const fn index(self) -> usize {
        self as usize
    }

    fn from_u8(value: u8) -> Self {
        Self::ALL[value as usize]
    }
}

const FREE: ResourceCategory = ResourceCategory::BackingFree;
const SPILL: ResourceCategory = ResourceCategory::BackingAssigned;
const CHUNK: ResourceCategory = ResourceCategory::BackingMaterialized;
const STAGING: ResourceCategory = ResourceCategory::TransferStaging;
const METADATA: ResourceCategory = ResourceCategory::Metadata;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ResourceLimits {
    pub total_bytes: usize,
    /// Backing, private state and tails, and metadata.
    pub ram_bytes: usize,
    pub staging_bytes: usize,
    /// An overlay on RAM, not an additional charge.
    pub persistence_pinned_bytes: usize,
}

impl ResourceLimits {
    pub const fn new(
        total_bytes: usize,
        ram_bytes: usize,
        staging_bytes: usize,
        persistence_pinned_bytes: usize,
    ) -> Self {
        Self { total_bytes, ram_bytes, staging_bytes, persistence_pinned_bytes }
    }

    pub const UNLIMITED: Self = Self::new(usize::MAX, usize::MAX, usize::MAX, usize::MAX);
}

/// Includes admission reservations; `reserved_bytes` is a subset of `bytes`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ResourceSnapshot {
    pub bytes: [usize; RESOURCE_CATEGORY_COUNT],
    pub reserved_bytes: [usize; RESOURCE_CATEGORY_COUNT],
    pub total_bytes: usize,
    pub ram_bytes: usize,
    pub persistence_pinned_bytes: usize,
    pub peak_bytes: [usize; RESOURCE_CATEGORY_COUNT],
    pub peak_total_bytes: usize,
    pub peak_ram_bytes: usize,
    pub peak_persistence_pinned_bytes: usize,
}

impl ResourceSnapshot {
    pub fn category(&self, category: ResourceCategory) -> usize {
        self.bytes[category.index()]
    }

    fn peaks(&mut self) {
        for i in 0..RESOURCE_CATEGORY_COUNT {
            self.peak_bytes[i] = self.peak_bytes[i].max(self.bytes[i]);
        }
        self.peak_total_bytes = self.peak_total_bytes.max(self.total_bytes);
        self.peak_ram_bytes = self.peak_ram_bytes.max(self.ram_bytes);
        self.peak_persistence_pinned_bytes =
            self.peak_persistence_pinned_bytes.max(self.persistence_pinned_bytes);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum LedgerStep {
    Reserve,
    Convert,
    Pin,
    Release,
}

pub const LEDGER_STEP_COUNT: usize = 4;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LedgerLockCost {
    pub calls: u64,
    pub wait_ns: u64,
    pub hold_ns: u64,
    pub max_hold_ns: u64,
}

/// Stable allocation capacity and current ownership, read under the ledger
/// lock. An original pool handle cannot stand in for its assigned payload
/// owner.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResourceAllocationInfo {
    pub category: ResourceCategory,
    pub bytes: usize,
    pub reserved: bool,
    pub pool_backing: bool,
    pub assigned_backing: bool,
    /// A queued or active disk job holds this storage until its write ends.
    pub persistence_pinned: bool,
}

struct Inner {
    limits: ResourceLimits,
    snapshot: ResourceSnapshot,
    faults: [Option<usize>; LEDGER_STEP_COUNT],
    costs: [LedgerLockCost; LEDGER_STEP_COUNT],
}

impl Inner {
    fn fail(&mut self, step: LedgerStep) -> Result<()> {
        let fault = &mut self.faults[step as usize];
        match fault {
            None => Ok(()),
            Some(0) => {
                *fault = None;
                Err(Error::Alloc)
            }
            Some(count) => {
                *count -= 1;
                Ok(())
            }
        }
    }
}

struct LedgerState {
    inner: Mutex<Inner>,
    timing: bool,
    /// Notified after each release of backing, outside the lock
    /// ([`ResourceLedger::wait_for_backing_release`]).
    backing_released: Signal,
}

/// The ledger lock, timed per step when the ledger measures lock cost.
struct Lock<'a> {
    guard: MutexGuard<'a, Inner>,
    step: LedgerStep,
    times: Option<(Instant, Instant)>,
}

impl LedgerState {
    fn lock(&self, step: LedgerStep) -> Lock<'_> {
        let waiting = self.timing.then(Instant::now);
        let guard = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        Lock { guard, step, times: waiting.map(|waiting| (waiting, Instant::now())) }
    }

    fn plain(&self) -> MutexGuard<'_, Inner> {
        self.inner.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl std::ops::Deref for Lock<'_> {
    type Target = Inner;
    fn deref(&self) -> &Inner {
        &self.guard
    }
}

impl std::ops::DerefMut for Lock<'_> {
    fn deref_mut(&mut self) -> &mut Inner {
        &mut self.guard
    }
}

impl Drop for Lock<'_> {
    fn drop(&mut self) {
        if let Some((waiting, acquired)) = self.times {
            let end = Instant::now();
            let hold = (end - acquired).as_nanos() as u64;
            let cost = &mut self.guard.costs[self.step as usize];
            cost.calls += 1;
            cost.wait_ns += (acquired - waiting).as_nanos() as u64;
            cost.hold_ns += hold;
            cost.max_hold_ns = cost.max_hold_ns.max(hold);
        }
    }
}

/// One admitted block of bytes. The mutable fields change only under the
/// ledger lock; atomics make them shareable without another lock.
struct Allocation {
    ledger: Arc<LedgerState>,
    category: AtomicU8,
    /// Created as free pool backing.
    backing: bool,
    /// Changes only under the ledger lock ([`ResourceCharge::resize`]).
    bytes: AtomicUsize,
    admitted: AtomicBool,
    reserved: AtomicBool,
    pins: AtomicUsize,
}

impl Allocation {
    fn category(&self) -> ResourceCategory {
        ResourceCategory::from_u8(self.category.load(Ordering::Relaxed))
    }

    fn set_category(&self, category: ResourceCategory) {
        self.category.store(category as u8, Ordering::Relaxed);
    }

    fn reserved(&self) -> bool {
        self.reserved.load(Ordering::Relaxed)
    }

    fn pins(&self) -> usize {
        self.pins.load(Ordering::Relaxed)
    }

    fn bytes(&self) -> usize {
        self.bytes.load(Ordering::Relaxed)
    }
}

impl Drop for Allocation {
    fn drop(&mut self) {
        if !self.admitted.load(Ordering::Relaxed) {
            return;
        }
        let mut lock = self.ledger.lock(LedgerStep::Release);
        debug_assert_eq!(self.pins(), 0);
        let category = self.category();
        let bytes = self.bytes();
        let s = &mut lock.snapshot;
        s.bytes[category.index()] -= bytes;
        if self.reserved() {
            s.reserved_bytes[category.index()] -= bytes;
        }
        s.total_bytes -= bytes;
        if category != STAGING {
            s.ram_bytes -= bytes;
        }
        drop(lock);
        if category != STAGING && category != METADATA {
            self.ledger.backing_released.notify();
        }
    }
}

struct ChargeToken {
    allocation: Arc<Allocation>,
    additional: Vec<Arc<Allocation>>,
    /// An assignment of pool backing to a payload owner.
    pooled: bool,
    active: AtomicBool,
}

impl ChargeToken {
    fn each(&self) -> impl Iterator<Item = &Arc<Allocation>> {
        std::iter::once(&self.allocation).chain(self.additional.iter())
    }

    fn ledger(&self) -> &Arc<LedgerState> {
        &self.allocation.ledger
    }
}

impl Drop for ChargeToken {
    fn drop(&mut self) {
        if !self.pooled || !self.active.load(Ordering::Relaxed) {
            return;
        }
        let mut lock = self.allocation.ledger.lock(LedgerStep::Release);
        for block in self.each() {
            debug_assert!(block.pins() == 0 && block.backing && block.category() != FREE);
            let category = block.category();
            let s = &mut lock.snapshot;
            s.bytes[category.index()] -= block.bytes();
            if block.reserved() {
                s.reserved_bytes[category.index()] -= block.bytes();
            }
            s.bytes[FREE.index()] += block.bytes();
            block.set_category(FREE);
            block.reserved.store(false, Ordering::Relaxed);
        }
        lock.snapshot.peaks();
        drop(lock);
        self.allocation.ledger.backing_released.notify();
        // The allocations' references drop after this lock is released.
    }
}

struct PinToken {
    charge: Arc<ChargeToken>,
    active: bool,
}

impl Drop for PinToken {
    fn drop(&mut self) {
        if !self.active {
            return;
        }
        let mut lock = self.charge.ledger().lock(LedgerStep::Release);
        for block in self.charge.each() {
            debug_assert!(block.pins() > 0);
            if block.pins.fetch_sub(1, Ordering::Relaxed) == 1 {
                lock.snapshot.persistence_pinned_bytes -= block.bytes();
            }
        }
    }
}

/// An admission. Dropping it rolls back; [`ResourceReservation::convert`]
/// consumes it once the allocation, commit or copy succeeded.
#[derive(Default)]
pub struct ResourceReservation {
    token: Option<Arc<ChargeToken>>,
}

/// Copying a charge or pin shares its accounting; the last reference releases
/// it. These tokens account for bytes, not device objects. Owners retain the
/// tokens until actual allocation/buffer accesses finish, and free physical
/// resources before releasing the final charge.
#[derive(Clone, Default)]
pub struct ResourceCharge {
    token: Option<Arc<ChargeToken>>,
}

#[derive(Clone, Default)]
pub struct PersistencePin {
    token: Option<Arc<PinToken>>,
}

impl std::fmt::Debug for ResourceReservation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ResourceReservation").field("active", &self.token.is_some()).finish()
    }
}

impl std::fmt::Debug for ResourceCharge {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ResourceCharge").field("active", &self.token.is_some()).finish()
    }
}

impl std::fmt::Debug for PersistencePin {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PersistencePin").field("active", &self.token.is_some()).finish()
    }
}

fn info(token: &Option<Arc<ChargeToken>>) -> Result<ResourceAllocationInfo> {
    let token = token.as_ref().ok_or(Error::Logic("empty ledger handle"))?;
    let a = &token.allocation;
    let _lock = a.ledger.plain();
    let mut bytes = 0;
    let mut pinned = false;
    for block in token.each() {
        debug_assert!(
            block.category() == a.category()
                && block.reserved() == a.reserved()
                && block.backing == a.backing
        );
        bytes += block.bytes();
        pinned |= block.pins() != 0;
    }
    Ok(ResourceAllocationInfo {
        category: a.category(),
        bytes,
        reserved: a.reserved(),
        pool_backing: a.backing,
        assigned_backing: token.pooled,
        persistence_pinned: pinned,
    })
}

fn pin(token: &Option<Arc<ChargeToken>>) -> Result<PersistencePin> {
    let token = token.as_ref().ok_or(Error::Logic("empty ledger charge"))?;
    let mut lock = token.ledger().lock(LedgerStep::Pin);
    // Validate and admit the complete group before changing any pin counter.
    let mut newly_pinned = 0;
    for block in token.each() {
        let category = block.category();
        let payload = matches!(
            category,
            ResourceCategory::BackingAssigned
                | ResourceCategory::BackingMaterialized
                | ResourceCategory::PrivateState
                | ResourceCategory::PrivateTail
        );
        let borrowed = token.pooled
            && matches!(
                category,
                ResourceCategory::BackingAssigned | ResourceCategory::PrivateTail
            );
        if !payload || (block.reserved() && !borrowed) || (block.backing && !token.pooled) {
            return Err(Error::Logic("persistence pin requires owned payload"));
        }
        if block.pins() == 0 {
            newly_pinned += block.bytes();
        }
    }
    lock.fail(LedgerStep::Pin)?;
    let limit = lock.limits.persistence_pinned_bytes;
    let s = &mut lock.snapshot;
    if newly_pinned > limit - s.persistence_pinned_bytes {
        return Err(Error::Alloc);
    }
    s.persistence_pinned_bytes += newly_pinned;
    for block in token.each() {
        block.pins.fetch_add(1, Ordering::Relaxed);
    }
    s.peaks();
    drop(lock);
    Ok(PersistencePin { token: Some(Arc::new(PinToken { charge: token.clone(), active: true })) })
}

impl ResourceReservation {
    /// Consumes the reservation on success and retains it on failure.
    pub fn convert(&mut self) -> Result<ResourceCharge> {
        let token = self.token.as_ref().ok_or(Error::Logic("empty ledger reservation"))?;
        {
            let mut lock = token.ledger().lock(LedgerStep::Convert);
            lock.fail(LedgerStep::Convert)?;
            let s = &mut lock.snapshot;
            for block in token.each() {
                debug_assert!(block.reserved());
                let category = block.category();
                s.reserved_bytes[category.index()] -= block.bytes();
                block.reserved.store(false, Ordering::Relaxed);
                if category == SPILL {
                    s.bytes[SPILL.index()] -= block.bytes();
                    s.bytes[CHUNK.index()] += block.bytes();
                    block.set_category(CHUNK);
                }
            }
            s.peaks();
        }
        Ok(ResourceCharge { token: self.token.take() })
    }

    pub fn info(&self) -> Result<ResourceAllocationInfo> {
        info(&self.token)
    }

    /// Queued jobs may pin assigned spill or borrowed-tail backing before its
    /// rows materialize. Pending new allocations/private captures cannot be
    /// pinned.
    pub fn pin_persistence(&self) -> Result<PersistencePin> {
        pin(&self.token)
    }

    pub fn is_active(&self) -> bool {
        self.token.is_some()
    }
}

impl ResourceCharge {
    pub fn info(&self) -> Result<ResourceAllocationInfo> {
        info(&self.token)
    }

    pub fn is_active(&self) -> bool {
        self.token.is_some()
    }

    /// Reclassifies one committed free pool block as `BackingAssigned`
    /// (spill), `PrivateState` or `PrivateTail` without another admission.
    /// Fails with [`Error::Exhausted`] when another borrower holds it.
    pub fn reserve_backing(&self, category: ResourceCategory) -> Result<ResourceReservation> {
        Self::reserve_backing_group(std::slice::from_ref(self), category)
    }

    /// Atomically assigns adjacent physical blocks as one payload owner. Every
    /// input is a distinct original free pool handle from the same ledger.
    pub fn reserve_backing_group(
        blocks: &[ResourceCharge],
        category: ResourceCategory,
    ) -> Result<ResourceReservation> {
        if !matches!(
            category,
            ResourceCategory::BackingAssigned
                | ResourceCategory::PrivateState
                | ResourceCategory::PrivateTail
        ) {
            return Err(Error::InvalidArgument(
                "backing assignment requires spill, private state or tail",
            ));
        }
        if blocks.is_empty() {
            return Err(Error::InvalidArgument("empty backing assignment"));
        }
        let mut allocations = Vec::with_capacity(blocks.len());
        for block in blocks {
            let Some(token) = block.token.as_ref().filter(|t| !t.pooled && t.allocation.backing)
            else {
                return Err(Error::Logic("assignment requires original pool backing handles"));
            };
            allocations.push(token.allocation.clone());
        }
        let first = allocations[0].clone();
        if allocations
            .iter()
            .skip(1)
            .any(|allocation| !Arc::ptr_eq(&allocation.ledger, &first.ledger))
        {
            return Err(Error::InvalidArgument("backing assignment spans ledgers"));
        }
        // Sorted, not pairwise: a 15.7 GB private state is 240k blocks, and
        // comparing each with every earlier one held its capture for 20 s.
        if allocations.len() > 1 {
            let mut seen: Vec<*const Allocation> = allocations.iter().map(Arc::as_ptr).collect();
            seen.sort_unstable();
            if seen.windows(2).any(|pair| pair[0] == pair[1]) {
                return Err(Error::InvalidArgument("duplicate backing block"));
            }
        }
        let additional = allocations.split_off(1);
        let assignment = Arc::new(ChargeToken {
            allocation: first,
            additional,
            pooled: true,
            active: AtomicBool::new(false),
        });
        {
            let mut lock = assignment.ledger().lock(LedgerStep::Reserve);
            if assignment.each().any(|block| block.category() != FREE) {
                return Err(Error::Exhausted);
            }
            lock.fail(LedgerStep::Reserve)?;
            let s = &mut lock.snapshot;
            for block in assignment.each() {
                debug_assert!(!block.reserved());
                s.bytes[FREE.index()] -= block.bytes();
                s.bytes[category.index()] += block.bytes();
                s.reserved_bytes[category.index()] += block.bytes();
                block.set_category(category);
                block.reserved.store(true, Ordering::Relaxed);
            }
            assignment.active.store(true, Ordering::Relaxed);
            s.peaks();
        }
        Ok(ResourceReservation { token: Some(assignment) })
    }

    /// Finds a free run of `count` blocks under one ledger lock, scanning from
    /// either end. `blocks` holds original pool handles of one ledger in
    /// physical order. Returns `blocks.len()` when no run fits. Only a search:
    /// [`ResourceCharge::reserve_backing_group`] still arbitrates races.
    pub fn find_free_backing(
        blocks: &[ResourceCharge],
        count: usize,
        from_end: bool,
    ) -> Result<usize> {
        if count == 0 {
            return Err(Error::InvalidArgument("empty backing run"));
        }
        let Some(edge) = (if from_end { blocks.last() } else { blocks.first() }) else {
            return Ok(0);
        };
        // Tokens are read in place (C++ scans const references): no
        // reference count changes per scanned block.
        fn original(charge: &ResourceCharge) -> Result<&ChargeToken> {
            charge
                .token
                .as_deref()
                .filter(|t| !t.pooled && t.allocation.backing)
                .ok_or(Error::Logic("search requires original pool backing handles"))
        }
        let ledger = &original(edge)?.allocation.ledger;
        let _lock = ledger.plain();
        let mut run = 0;
        for i in 0..blocks.len() {
            let index = if from_end { blocks.len() - 1 - i } else { i };
            let block = original(&blocks[index])?;
            if !Arc::ptr_eq(&block.allocation.ledger, ledger) {
                return Err(Error::InvalidArgument("backing search spans ledgers"));
            }
            run = if block.allocation.category() == FREE { run + 1 } else { 0 };
            if run == count {
                return Ok(if from_end { index } else { index + 1 - count });
            }
        }
        Ok(blocks.len())
    }

    /// Only retained payload (assigned spill, chunks, private state and
    /// tails) counts as persistence-pinned bytes.
    pub fn pin_persistence(&self) -> Result<PersistencePin> {
        pin(&self.token)
    }

    /// Both handles share one accounting token.
    pub fn same(&self, other: &Self) -> bool {
        match (&self.token, &other.token) {
            (Some(a), Some(b)) => Arc::ptr_eq(a, b),
            _ => false,
        }
    }

    /// Admits or releases the difference to a new nonzero size of an
    /// unpinned converted host charge (metadata, staging, private captures
    /// or shared rows; not pool backing or its assignments), in one step
    /// under the ledger lock (`Resize`, Gufo #1929). Growth is admitted like
    /// [`ResourceLedger::reserve`], including its `Reserve` fault injection,
    /// and the change never appears as reserved bytes. A failed growth
    /// leaves the charge and snapshots unchanged; shrinking cannot fail.
    /// Grow before allocating the larger storage and shrink only after
    /// freeing it. Copies share the new size.
    pub fn resize(&self, bytes: usize) -> Result<()> {
        let token = self.token.as_ref().ok_or(Error::Logic("empty ledger charge"))?;
        let a = &token.allocation;
        if token.pooled || a.backing || !token.additional.is_empty() {
            return Err(Error::Logic("resize requires a host charge"));
        }
        if bytes == 0 {
            return Err(Error::InvalidArgument("ledger resize requires nonzero bytes"));
        }
        let grow = bytes > a.bytes();
        let mut lock =
            token.ledger().lock(if grow { LedgerStep::Reserve } else { LedgerStep::Release });
        // Pins count the bytes they pinned; only a converted charge resizes.
        if a.reserved() || a.pins() != 0 {
            return Err(Error::Logic("resize requires an unpinned converted charge"));
        }
        let category = a.category();
        let ram = category != STAGING;
        let current = a.bytes();
        if bytes > current {
            let delta = bytes - current;
            let limits = lock.limits;
            let s = &lock.snapshot;
            // Subtraction comparisons avoid overflow even for unlimited
            // budgets.
            let exceeds = delta > limits.total_bytes - s.total_bytes
                || if ram {
                    delta > limits.ram_bytes - s.ram_bytes
                } else {
                    delta > limits.staging_bytes - s.bytes[STAGING.index()]
                };
            if exceeds {
                return Err(Error::Exhausted);
            }
            lock.fail(LedgerStep::Reserve)?;
            let s = &mut lock.snapshot;
            s.bytes[category.index()] += delta;
            s.total_bytes += delta;
            if ram {
                s.ram_bytes += delta;
            }
            a.bytes.store(bytes, Ordering::Relaxed);
            s.peaks();
            return Ok(());
        }
        let delta = current - bytes;
        let s = &mut lock.snapshot;
        s.bytes[category.index()] -= delta;
        s.total_bytes -= delta;
        if ram {
            s.ram_bytes -= delta;
        }
        a.bytes.store(bytes, Ordering::Relaxed);
        Ok(())
    }
}

impl PersistencePin {
    pub fn is_active(&self) -> bool {
        self.token.is_some()
    }
}

/// The ledger facade; clones share one state.
#[derive(Clone)]
pub struct ResourceLedger {
    state: Arc<LedgerState>,
}

impl std::fmt::Debug for ResourceLedger {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ResourceLedger").finish_non_exhaustive()
    }
}

impl ResourceLedger {
    pub fn new(limits: ResourceLimits) -> Self {
        Self::with_timing(limits, false)
    }

    /// Clock instrumentation is opt-in for the step microbenchmark. Ordinary
    /// ledgers never read the clock; lock costs then stay zero.
    pub fn with_timing(limits: ResourceLimits, measure_lock_cost: bool) -> Self {
        Self {
            state: Arc::new(LedgerState {
                inner: Mutex::new(Inner {
                    limits,
                    snapshot: ResourceSnapshot::default(),
                    faults: [None; LEDGER_STEP_COUNT],
                    costs: [LedgerLockCost::default(); LEDGER_STEP_COUNT],
                }),
                timing: measure_lock_cost,
                backing_released: Signal::new(),
            }),
        }
    }

    /// Releases of backing so far: payload storage given back to the free
    /// pool, and admissions of backing, payload or shared rows dropped. Read
    /// it before an allocation of backing that may fail for want of room,
    /// then wait with [`ResourceLedger::wait_for_backing_release`].
    pub fn backing_releases(&self) -> u64 {
        self.state.backing_released.epoch()
    }

    /// Sleeps until a release of backing after `seen` or until `deadline`;
    /// true when one came.
    pub fn wait_for_backing_release(&self, seen: u64, deadline: Instant) -> bool {
        self.state.backing_released.wait(seen, Some(deadline), || true)
    }

    /// Both facades share one state.
    pub fn same(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.state, &other.state)
    }

    /// Admits physical payload allocation at initialization or quiescence, or
    /// host metadata/staging capacity. Request-time private capture and
    /// borrowed tails use [`ResourceCharge::reserve_backing`] on committed
    /// blocks instead.
    pub fn reserve(&self, category: ResourceCategory, bytes: usize) -> Result<ResourceReservation> {
        if category == SPILL || category == CHUNK || bytes == 0 {
            return Err(Error::InvalidArgument(
                "ledger reserve requires a nonzero allocation category",
            ));
        }
        self.admit(category, bytes)
    }

    /// Admits completed rows whose storage the cache shares with the
    /// session that wrote them, instead of copying them to pool backing
    /// (`ReserveShared`, Gufo #1308). Charged like a copy: the bytes count
    /// as [`ResourceCategory::BackingMaterialized`] and against RAM, and the
    /// converted charge is committed payload outside the pool.
    pub fn reserve_shared(&self, bytes: usize) -> Result<ResourceReservation> {
        if bytes == 0 {
            return Err(Error::InvalidArgument("shared payload has no bytes"));
        }
        self.admit(CHUNK, bytes)
    }

    fn admit(&self, category: ResourceCategory, bytes: usize) -> Result<ResourceReservation> {
        let allocation = Arc::new(Allocation {
            ledger: self.state.clone(),
            category: AtomicU8::new(category as u8),
            backing: category == FREE,
            bytes: AtomicUsize::new(bytes),
            admitted: AtomicBool::new(false),
            reserved: AtomicBool::new(true),
            pins: AtomicUsize::new(0),
        });
        let token = Arc::new(ChargeToken {
            allocation: allocation.clone(),
            additional: Vec::new(),
            pooled: false,
            active: AtomicBool::new(false),
        });
        let mut lock = self.state.lock(LedgerStep::Reserve);
        let limits = lock.limits;
        let s = &lock.snapshot;
        // Subtraction comparisons avoid overflow even for unlimited budgets.
        let exceeds = bytes > limits.total_bytes - s.total_bytes
            || if category == STAGING {
                bytes > limits.staging_bytes - s.bytes[STAGING.index()]
            } else {
                bytes > limits.ram_bytes - s.ram_bytes
            };
        if exceeds {
            return Err(Error::Exhausted);
        }
        // An armed fault is consumed only by a reservation that fits.
        lock.fail(LedgerStep::Reserve)?;
        let s = &mut lock.snapshot;
        s.bytes[category.index()] += bytes;
        s.reserved_bytes[category.index()] += bytes;
        s.total_bytes += bytes;
        if category != STAGING {
            s.ram_bytes += bytes;
        }
        allocation.admitted.store(true, Ordering::Relaxed);
        token.active.store(true, Ordering::Relaxed);
        s.peaks();
        drop(lock);
        Ok(ResourceReservation { token: Some(token) })
    }

    pub fn snapshot(&self) -> ResourceSnapshot {
        self.state.plain().snapshot
    }

    pub fn limits(&self) -> ResourceLimits {
        self.state.plain().limits
    }

    /// Initialization only, before workers start: lowers limits after
    /// execution slots allocate, keeping the charges already admitted.
    /// Rejects increases, and limits below current charges, atomically.
    pub fn constrain_limits(&self, limits: ResourceLimits) -> Result<()> {
        let mut lock = self.state.lock(LedgerStep::Reserve);
        let old = lock.limits;
        let s = &lock.snapshot;
        if limits.total_bytes > old.total_bytes
            || limits.ram_bytes > old.ram_bytes
            || limits.staging_bytes > old.staging_bytes
            || limits.persistence_pinned_bytes > old.persistence_pinned_bytes
        {
            return Err(Error::InvalidArgument("ledger limits may only decrease"));
        }
        if limits.total_bytes < s.total_bytes
            || limits.ram_bytes < s.ram_bytes
            || limits.staging_bytes < s.bytes[STAGING.index()]
            || limits.persistence_pinned_bytes < s.persistence_pinned_bytes
        {
            return Err(Error::Exhausted);
        }
        lock.limits = limits;
        Ok(())
    }

    /// Atomic end/start of a global reporting window. The returned snapshot
    /// keeps the ending peaks; next-window peaks start at the current charges.
    pub fn snapshot_and_reset_peaks(&self) -> ResourceSnapshot {
        let mut inner = self.state.plain();
        let previous = inner.snapshot;
        let s = &mut inner.snapshot;
        s.peak_bytes = s.bytes;
        s.peak_total_bytes = s.total_bytes;
        s.peak_ram_bytes = s.ram_bytes;
        s.peak_persistence_pinned_bytes = s.persistence_pinned_bytes;
        previous
    }

    pub fn lock_costs(&self) -> [LedgerLockCost; LEDGER_STEP_COUNT] {
        self.state.plain().costs
    }

    /// One-shot deterministic failure ([`Error::Alloc`]) after `n` valid
    /// attempts at `step`. Failures leave snapshots unchanged. Release cannot
    /// be failed.
    pub fn fail_after(&self, step: LedgerStep, n: usize) -> Result<()> {
        if step == LedgerStep::Release {
            return Err(Error::InvalidArgument("ledger release cannot fail"));
        }
        self.state.plain().faults[step as usize] = Some(n);
        Ok(())
    }

    pub fn clear_faults(&self) {
        self.state.plain().faults = [None; LEDGER_STEP_COUNT];
    }
}

/// Reserves and converts at once: bookkeeping charges whose allocation
/// cannot fail afterwards.
pub(crate) fn charge(
    ledger: &ResourceLedger,
    category: ResourceCategory,
    bytes: usize,
) -> Result<ResourceCharge> {
    ledger.reserve(category, bytes)?.convert()
}
