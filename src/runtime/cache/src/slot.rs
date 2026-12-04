//! Execution slots, leases and borrowed rows (`src/cache/slot.{hpp,cpp}`).
//!
//! One exclusive lease per model slot; distinct slots and leases run
//! concurrently. A lease moves the adapter's slot out of its [`LeasedSlot`]
//! for exclusive execution and returns it on commit or drop. Checkpoints may
//! borrow completed rows of a slot ([`SlotLease::borrow`]) instead of copying
//! them; the slot's [`MutationGuard`] preserves borrowed rows into their
//! assigned backing before the adapter overwrites or releases them, and an
//! optional idle worker copies them while the slot is not leased.
//!
//! Lock order: lease state, then row state, then slot source. The slot cell
//! is locked only by the thread that owns execution (a lease being acquired
//! or released, or the idle worker while `spilling`).

use std::collections::HashMap;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError, Weak};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use crate::adapter::{Adapter, MutationGuard};
use crate::completion::{Stream, StreamLease, TransferResult};
use crate::error::{Error, Result};
use crate::ledger::{
    PersistencePin, ResourceCategory, ResourceCharge, ResourceLedger, ResourceReservation, charge,
};
use crate::memory::Region;
use crate::signal::Signal;
use crate::stop::{self, StopSource, StopToken, StopWake};
use crate::types::{BorrowedLocation, ComponentId, Rows, SlotId};

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

fn wait<'a, T>(condvar: &Condvar, guard: MutexGuard<'a, T>) -> MutexGuard<'a, T> {
    condvar.wait(guard).unwrap_or_else(PoisonError::into_inner)
}

/// Process-wide notification of borrowed-row preservation transitions: rows
/// materialized or retired, a failed idle copy, a slot generation change.
/// The persistence queue's writer sleeps on it while every job it could run
/// waits for preservation, and a disk write while its borrowed sources do,
/// where Gufo #1549 polls (the writer every 1 ms, backing off to 16 ms; a
/// write every 1 ms); a timed poll costs GPU clock on gfx1151. Its gate is
/// a leaf.
static PRESERVATION: Signal = Signal::new();

/// The count of preservation transitions so far. Read it before checking
/// rows, then wait with [`wait_for_preservation`].
pub(crate) fn preservation_epoch() -> u64 {
    PRESERVATION.epoch()
}

/// Announces a preservation transition, after its state is published.
fn preservation_changed() {
    PRESERVATION.notify();
}

/// Wakes [`wait_for_preservation`] callers to recheck their condition,
/// which the caller changed before.
pub(crate) fn wake_preservation_waiters() {
    PRESERVATION.wake();
}

/// Sleeps until a preservation transition after epoch `seen`, or until
/// `waiting` (which may only read atomics) turns false.
pub(crate) fn wait_for_preservation(seen: u64, waiting: impl Fn() -> bool) {
    PRESERVATION.wait(seen, None, waiting);
}

/// Sleeps until a preservation transition after epoch `seen` or a stop
/// request.
pub(crate) fn wait_for_preservation_or_stop(seen: u64, stop: &StopToken) {
    let _registration = stop.register_static(&PRESERVATION);
    PRESERVATION.wait(seen, None, || !stop.stop_requested());
}

fn nanoseconds(start: Instant) -> u64 {
    start.elapsed().as_nanos() as u64
}

/// The identity and generation of a slot's source rows. Zero denotes a
/// destroyed source. A reset publishes after preservation, so readers that
/// see a new generation also see completed row copies.
pub(crate) struct SlotState {
    mutex: Mutex<()>,
    id: SlotId,
    generation: AtomicU64,
}

const MATERIALIZED: u32 = 1;
const RETIRED: u32 = 2;

struct RowInner {
    reservation: ResourceReservation,
    charge: ResourceCharge,
    copied: Rows,
    category: ResourceCategory,
    readers: usize,
    closing: bool,
    idle_copy_failed: bool,
}

pub(crate) struct RowState {
    // Physical storage before its charges: fields drop in order.
    /// The assigned backing block; `None` for discardable observations.
    owner: Option<Region>,
    /// The payload's bytes within `owner`.
    buffer: Option<Region>,
    source: Option<Region>,
    inner: Mutex<RowInner>,
    _metadata: ResourceCharge,
    changed: Condvar,
    slot: Arc<SlotState>,
    location: BorrowedLocation,
    component: ComponentId,
    first: Rows,
    end: Rows,
    row_bytes: usize,
    bytes: usize,
    /// Completion bits only accumulate. Published after the copy and the
    /// accounting conversion, so validity checks of completed rows need no
    /// reader mutex.
    completion: AtomicU32,
}

impl RowState {
    fn materialized(&self) -> bool {
        self.completion.load(Ordering::Relaxed) & MATERIALIZED != 0
    }

    fn retired(&self) -> bool {
        self.completion.load(Ordering::Relaxed) & RETIRED != 0
    }

    fn release_reader(&self) {
        let mut inner = lock(&self.inner);
        inner.readers -= 1;
        drop(inner);
        self.changed.notify_all();
    }
}

/// Ends stop-aware waits on the row state (pins, preservation's readers).
impl StopWake for RowState {
    fn wake(&self) {
        drop(lock(&self.inner));
        self.changed.notify_all();
    }
}

/// A source pin. A borrowed location pins the leased slot's rows; a
/// committed owner pins backing. Keep the pin through completion on every
/// stream. Dropping it releases the reader.
#[derive(Default)]
pub struct RowPin {
    state: Option<Arc<RowState>>,
    location: Option<BorrowedLocation>,
    charge: ResourceCharge,
    owner: Option<Region>,
    bytes: Option<Region>,
}

impl RowPin {
    pub fn location(&self) -> Option<BorrowedLocation> {
        self.location
    }

    /// The committed storage, `None` while the rows are read from their slot.
    pub fn owner(&self) -> Option<&Region> {
        self.owner.as_ref()
    }

    /// The readable bytes: the backing, or the slot's source view.
    pub fn bytes(&self) -> Option<&Region> {
        self.bytes.as_ref()
    }

    pub(crate) fn committed(charge: ResourceCharge, owner: Region) -> Self {
        Self { state: None, location: None, charge, owner: Some(owner.clone()), bytes: Some(owner) }
    }

    fn release(&mut self) {
        if let (Some(state), Some(_)) = (&self.state, self.location) {
            state.release_reader();
        }
        self.owner = None;
        self.bytes = None;
        self.charge = ResourceCharge::default();
        self.location = None;
        self.state = None;
    }
}

impl Clone for RowPin {
    fn clone(&self) -> Self {
        if let (Some(state), Some(_)) = (&self.state, self.location) {
            lock(&state.inner).readers += 1;
        }
        Self {
            state: self.state.clone(),
            location: self.location,
            charge: self.charge.clone(),
            owner: self.owner.clone(),
            bytes: self.bytes.clone(),
        }
    }
}

impl Drop for RowPin {
    fn drop(&mut self) {
        self.release();
    }
}

/// Stable indirection shared by a checkpoint payload and its slot's guard.
/// Preservation fills already reserved backing; it never changes checkpoint
/// or chunk topology.
pub struct BorrowedRows {
    state: Arc<RowState>,
}

impl BorrowedRows {
    /// Pins the rows for reading: their backing once preserved, otherwise the
    /// slot's source view. Waits while preservation is publishing.
    pub fn pin(&self, stop: &StopToken) -> Result<RowPin> {
        let r = &self.state;
        let guard = lock(&r.inner);
        let (guard, ready) = stop::wait_until(&r.changed, guard, stop, r, |inner| !inner.closing);
        if !ready || stop.stop_requested() {
            return Err(Error::Cancelled("borrowed row read cancelled"));
        }
        let mut guard = guard;
        if r.retired() {
            return Err(Error::Runtime("borrowed rows retired".into()));
        }
        let mut pin = RowPin {
            state: Some(r.clone()),
            location: None,
            charge: ResourceCharge::default(),
            owner: None,
            bytes: None,
        };
        if r.materialized() {
            pin.owner = r.owner.clone();
            pin.bytes = r.buffer.clone();
        } else {
            let _source = lock(&r.slot.mutex);
            let valid = r.slot.generation.load(Ordering::Relaxed) == r.location.generation;
            debug_assert!(valid, "adapter overwrote borrowed rows without a guard");
            if !valid {
                return Err(Error::Logic("borrowed slot generation mismatch"));
            }
            guard.readers += 1;
            pin.location = Some(r.location);
            pin.bytes = r.source.clone();
        }
        Ok(pin)
    }

    /// The live source while the rows are not yet preserved.
    pub fn location(&self) -> Option<BorrowedLocation> {
        let _inner = lock(&self.state.inner);
        (!self.state.materialized() && !self.state.retired()).then_some(self.state.location)
    }

    /// The backing once preserved; `None` once retired. Fails while the rows
    /// still live in their slot.
    pub fn owner(&self) -> Result<Option<Region>> {
        let _inner = lock(&self.state.inner);
        if self.state.retired() {
            return Ok(None);
        }
        if !self.state.materialized() {
            return Err(Error::Logic("borrowed rows require a source pin"));
        }
        Ok(self.state.owner.clone())
    }

    /// Observes validity; [`BorrowedRows::pin`] still serializes reads with
    /// preservation.
    pub fn is_valid(&self) -> bool {
        let r = &self.state;
        let completion = r.completion.load(Ordering::Acquire);
        if completion != 0 {
            return completion & RETIRED == 0;
        }
        if r.slot.generation.load(Ordering::Acquire) == r.location.generation {
            return true;
        }
        // Preservation may have finished between the two reads. A reset
        // publishes after completion, so recheck before rejecting the source.
        let completed = r.completion.load(Ordering::Acquire);
        completed & MATERIALIZED != 0 && completed & RETIRED == 0
    }

    /// An idle copy failed; foreground preservation may retry. Optional
    /// durable jobs fail rather than wait for an idle worker to resume.
    pub fn preservation_failed(&self) -> bool {
        let inner = lock(&self.state.inner);
        !self.state.materialized() && inner.idle_copy_failed
    }

    /// Allocation capacity.
    pub fn bytes(&self) -> usize {
        self.state.bytes
    }

    pub fn category(&self) -> ResourceCategory {
        lock(&self.state.inner).category
    }

    pub fn component(&self) -> ComponentId {
        self.state.component
    }

    pub fn rows(&self) -> (Rows, Rows) {
        (self.state.first, self.state.end)
    }

    pub fn pin_persistence(&self) -> Result<PersistencePin> {
        let inner = lock(&self.state.inner);
        if self.state.buffer.is_none() {
            return Ok(PersistencePin::default());
        }
        if self.state.retired() {
            return Err(Error::Runtime("borrowed rows retired".into()));
        }
        if self.state.materialized() {
            inner.charge.pin_persistence()
        } else {
            inner.reservation.pin_persistence()
        }
    }

    pub fn persistence_pinned(&self) -> bool {
        let inner = lock(&self.state.inner);
        if self.state.buffer.is_none() || self.state.retired() {
            return false;
        }
        let info =
            if self.state.materialized() { inner.charge.info() } else { inner.reservation.info() };
        info.is_ok_and(|info| info.persistence_pinned)
    }

    pub fn has_backing(&self) -> bool {
        self.state.buffer.is_some()
    }

    /// Bytes a pin of rows not yet preserved exposes from their slot.
    pub fn source_view_bytes(&self) -> usize {
        self.state.source.as_ref().map_or(0, Region::len)
    }
}

/// Idle preservation of borrowed rows while their slot is not leased.
#[derive(Clone)]
pub struct IdleSpillConfig {
    /// At least one complete row must fit. Each piece leases a fresh stream;
    /// `None` means the pool is busy and defers idle work.
    pub piece_bytes: usize,
    pub acquire_stream: StreamLease,
    /// Scheduler admission, checked before EVERY idle piece. False yields to
    /// device model work.
    pub device_idle: Arc<dyn Fn() -> bool + Send + Sync>,
    /// Cold reassignment may submit bounded complete ranges (at most 16)
    /// before waiting. One preserves the serial path.
    pub reassignment_batch_size: usize,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SpillMetrics {
    pub idle_bytes: usize,
    pub foreground_bytes: usize,
    pub idle_copy_ns: u64,
    pub foreground_copy_ns: u64,
    pub stream_wait_ns: u64,
    /// Cold acquisition: active idle-piece drain plus required preservation
    /// and reader waits. Includes stream acquisition; excludes slot
    /// recreation.
    pub residual_wait_ns: u64,
    pub reassignments: usize,
    pub idle_failures: usize,
}

struct Entry {
    rows: Weak<RowState>,
    // Immutable copies of the registration, so guards reject unrelated
    // ranges without upgrading every weak handle.
    component: ComponentId,
    first: Rows,
    end: Rows,
}

struct LeaseInner {
    rows: Vec<Entry>,
    /// The idle worker's position in `rows`, reset whenever execution
    /// releases the slot.
    idle_next: usize,
    /// Conservative per-component upper bound of registered ends. Appends at
    /// or beyond it skip the registry scan.
    borrowed_end: HashMap<u32, Rows>,
    leased: bool,
    live: bool,
    spilling: bool,
    idle_failed: bool,
    idle_pending: bool,
}

/// The guard of one slot: its borrowed-row registry and preservation.
pub(crate) struct GuardState<A: Adapter + ?Sized> {
    ledger: ResourceLedger,
    adapter: Arc<A>,
    stream: Mutex<Box<dyn Stream>>,
    source: Arc<SlotState>,
    inner: Mutex<LeaseInner>,
    changed: Condvar,
    spill: Option<IdleSpillConfig>,
    metrics: Mutex<SpillMetrics>,
    stop: Mutex<StopToken>,
    _metadata: ResourceCharge,
}

struct SourcePin(Arc<RowState>);

impl Drop for SourcePin {
    fn drop(&mut self) {
        self.0.release_reader();
    }
}

impl<A: Adapter + ?Sized> GuardState<A> {
    fn check_stop(&self) -> Result<()> {
        if lock(&self.stop).stop_requested() {
            return Err(Error::Cancelled("slot lease cancelled"));
        }
        Ok(())
    }

    fn stop_token(&self) -> StopToken {
        lock(&self.stop).clone()
    }

    fn piece_rows(&self, rows: &RowState) -> Rows {
        match &self.spill {
            Some(spill) => (spill.piece_bytes / rows.row_bytes) as Rows,
            None => Rows::MAX,
        }
    }

    /// Marks `r` materialized after its last piece. Call with its row lock.
    fn publish(r: &RowState, inner: &mut RowInner) -> Result<()> {
        inner.charge = inner.reservation.convert()?;
        inner.category = inner.charge.info()?.category;
        r.completion.fetch_or(MATERIALIZED, Ordering::Release);
        inner.idle_copy_failed = false;
        inner.closing = false;
        r.changed.notify_all();
        preservation_changed();
        Ok(())
    }

    /// Copies one piece of `r` into its backing. Execution is exclusive:
    /// either a foreground lease or one idle piece. False: an idle piece
    /// found no stream.
    fn copy_piece(
        &self,
        slot: &A::Slot,
        r: &Arc<RowState>,
        idle: bool,
        release: bool,
    ) -> Result<bool> {
        let (first, end, buffer) = {
            let mut inner = lock(&r.inner);
            if r.materialized() || r.retired() {
                return Ok(true);
            }
            let first = r.first + inner.copied;
            let end = first + self.piece_rows(r).min(r.end - first);
            let Some(backing) = &r.buffer else {
                return Err(Error::Logic("discardable rows have no backing"));
            };
            let buffer = backing
                .sub(inner.copied as usize * r.row_bytes, (end - first) as usize * r.row_bytes)?;
            let _source = lock(&self.source.mutex);
            if self.source.generation.load(Ordering::Relaxed) != r.location.generation {
                return Err(Error::Logic("spill source generation mismatch"));
            }
            inner.readers += 1;
            (first, end, buffer)
        };
        // A source pin also retains backing, reservation and generation;
        // always drop it, including on submission, wait and conversion
        // failures.
        let _pin = SourcePin(r.clone());
        if first != end {
            let mut leased: Option<Box<dyn Stream>> = None;
            if let Some(spill) = &self.spill {
                let start = Instant::now();
                loop {
                    leased = (spill.acquire_stream)();
                    if leased.is_some() {
                        break;
                    }
                    if idle {
                        return Ok(false);
                    }
                    if !release {
                        self.check_stop()?;
                    }
                    std::thread::sleep(Duration::from_millis(1));
                }
                lock(&self.metrics).stream_wait_ns += nanoseconds(start);
            }
            let start = Instant::now();
            let result = match leased.as_mut() {
                Some(stream) => self
                    .adapter
                    .copy_rows_out(slot, r.component, first, end, &buffer, stream.as_mut())
                    .map(|mut copy| copy.wait()),
                None => {
                    let mut stream = lock(&self.stream);
                    self.adapter
                        .copy_rows_out(slot, r.component, first, end, &buffer, stream.as_mut())
                        .map(|mut copy| copy.wait())
                }
            };
            if result? != TransferResult::Succeeded {
                return Err(Error::Transfer("borrowed row preservation failed"));
            }
            {
                let mut metrics = lock(&self.metrics);
                if idle {
                    metrics.idle_bytes += buffer.len();
                    metrics.idle_copy_ns += nanoseconds(start);
                } else {
                    metrics.foreground_bytes += buffer.len();
                    metrics.foreground_copy_ns += nanoseconds(start);
                }
            }
            lock(&r.inner).copied += end - first;
        }
        if !idle && !release {
            self.check_stop()?;
        }
        let mut inner = lock(&r.inner);
        if inner.copied == r.end - r.first {
            // Conversion and publication share the reader mutex. A partial
            // range remains borrowed even when some backing bytes are ready.
            Self::publish(r, &mut inner)?;
        }
        Ok(true)
    }

    fn preserve(&self, slot: Option<&A::Slot>, r: &Arc<RowState>, release: bool) -> Result<()> {
        let mut inner = lock(&r.inner);
        if r.buffer.is_none() {
            // A discardable disk source promises no RAM preservation. Closing
            // rejects future pieces; the one already reading must finish
            // before the adapter can overwrite or free its allocation.
            r.completion.fetch_or(RETIRED, Ordering::Release);
            inner.closing = false;
            r.changed.notify_all();
            preservation_changed();
        }
        if !r.materialized() && !r.retired() {
            inner.closing = true;
            drop(inner);
            let copied = (|| -> Result<()> {
                let slot = slot.ok_or(Error::Logic("borrowed rows outlived their slot"))?;
                loop {
                    if !release {
                        self.check_stop()?;
                    }
                    self.copy_piece(slot, r, false, release)?;
                    if r.materialized() {
                        return Ok(());
                    }
                }
            })();
            inner = lock(&r.inner);
            if let Err(error) = copied {
                inner.closing = false;
                if release {
                    r.completion.fetch_or(RETIRED, Ordering::Release);
                }
                r.changed.notify_all();
                preservation_changed();
                if !release {
                    return Err(error);
                }
            }
        }
        // Source readers admitted before publication still prevent overwrite.
        if release {
            while inner.readers != 0 {
                inner = wait(&r.changed, inner);
            }
        } else {
            let stop = self.stop_token();
            let (_inner, ready) =
                stop::wait_until(&r.changed, inner, &stop, r, |inner| inner.readers == 0);
            if !ready {
                return Err(Error::Cancelled("slot lease cancelled while waiting for readers"));
            }
        }
        Ok(())
    }

    /// Live registrations of `component` overlapping `[first, end)`, after
    /// dropping expired ones.
    fn overlapping(
        &self,
        component: Option<ComponentId>,
        first: Rows,
        end: Rows,
    ) -> Vec<Arc<RowState>> {
        let mut inner = lock(&self.inner);
        let mut result = Vec::new();
        let mut i = 0;
        while i < inner.rows.len() {
            let entry = &inner.rows[i];
            if component
                .is_some_and(|c| entry.component != c || end <= entry.first || entry.end <= first)
            {
                i += 1;
                continue;
            }
            match entry.rows.upgrade() {
                Some(rows) => {
                    result.push(rows);
                    i += 1;
                }
                None => {
                    inner.rows.remove(i);
                    if inner.idle_next > i {
                        inner.idle_next -= 1;
                    }
                }
            }
        }
        result
    }

    fn guard(
        &self,
        slot: &A::Slot,
        component: ComponentId,
        first: Rows,
        end: Rows,
        release: bool,
    ) -> Result<()> {
        if end < first {
            return Err(Error::InvalidArgument("reversed mutation range"));
        }
        if !release {
            self.check_stop()?;
        }
        {
            let inner = lock(&self.inner);
            match inner.borrowed_end.get(&component.0) {
                Some(&bound) if bound > first => {}
                _ => return Ok(()),
            }
        }
        for rows in self.overlapping(Some(component), first, end) {
            let preserved = self.preserve(Some(slot), &rows, release);
            if !release {
                preserved?;
            }
        }
        Ok(())
    }

    fn prepare_reassignment(&self, slot: Option<&A::Slot>) -> Result<()> {
        self.check_stop()?;
        if let (Some(spill), Some(slot)) = (&self.spill, slot)
            && spill.reassignment_batch_size > 1
        {
            self.prepare_batched_reassignment(slot, spill)?;
        } else {
            // Acquisition can refuse or cancel without mutating the old live
            // frontier. Adapter release remains nonthrowing.
            for rows in self.overlapping(None, 0, 0) {
                self.preserve(slot, &rows, false)?;
            }
        }
        // Every registered range is now preserved; later guards need no scan.
        lock(&self.inner).borrowed_end.clear();
        self.check_stop()
    }

    fn prepare_batched_reassignment(&self, slot: &A::Slot, spill: &IdleSpillConfig) -> Result<()> {
        struct Copy {
            rows: Arc<RowState>,
            stream: Box<dyn Stream>,
            completion: Option<crate::completion::Completion>,
            first: Rows,
            end: Rows,
            buffer: Region,
        }
        impl Drop for Copy {
            fn drop(&mut self) {
                // Also on cancellation or submission failure, drain before
                // releasing the source pin. An unpublished range can be
                // copied again on retry.
                if let Some(completion) = &mut self.completion {
                    let _ = completion.wait();
                }
                let mut inner = lock(&self.rows.inner);
                inner.readers -= 1;
                inner.closing = false;
                drop(inner);
                self.rows.changed.notify_all();
            }
        }
        let open = |rows: Arc<RowState>, stream: Box<dyn Stream>| -> Result<Copy> {
            let mut inner = lock(&rows.inner);
            let first = rows.first + inner.copied;
            let end = rows.end;
            let backing =
                rows.buffer.as_ref().ok_or(Error::Logic("discardable rows have no backing"))?;
            let offset = inner.copied as usize * rows.row_bytes;
            let buffer = backing.sub(offset, backing.len() - offset)?;
            {
                let _source = lock(&self.source.mutex);
                if self.source.generation.load(Ordering::Relaxed) != rows.location.generation {
                    return Err(Error::Logic("spill source generation mismatch"));
                }
            }
            inner.readers += 1;
            inner.closing = true;
            drop(inner);
            Ok(Copy { rows, stream, completion: None, first, end, buffer })
        };
        let finish_one = |copy: &mut Copy| -> Result<()> {
            let result = copy.completion.as_mut().map_or(TransferResult::Failed, |c| c.wait());
            if result != TransferResult::Succeeded {
                return Err(Error::Transfer("borrowed row preservation failed"));
            }
            let mut inner = lock(&copy.rows.inner);
            inner.copied += copy.end - copy.first;
            Self::publish(&copy.rows, &mut inner)
        };
        let mut copies: Vec<Copy> = Vec::with_capacity(spill.reassignment_batch_size);
        let mut started = Instant::now();
        let finish = |copies: &mut Vec<Copy>, started: Instant| -> Result<()> {
            if copies.is_empty() {
                return Ok(());
            }
            let mut bytes = 0;
            for copy in copies.iter_mut() {
                finish_one(copy)?;
                bytes += copy.buffer.len();
            }
            // Publish all rows before waiting for external readers: a reader
            // can hold one source pin while waiting for another range here.
            let completed: Vec<Arc<RowState>> =
                copies.drain(..).map(|copy| copy.rows.clone()).collect();
            {
                let mut metrics = lock(&self.metrics);
                metrics.foreground_bytes += bytes;
                metrics.foreground_copy_ns += nanoseconds(started);
            }
            for rows in &completed {
                self.preserve(Some(slot), rows, false)?;
            }
            Ok(())
        };
        for rows in self.overlapping(None, 0, 0) {
            self.check_stop()?;
            let eligible = {
                let inner = lock(&rows.inner);
                rows.buffer.is_some()
                    && !rows.materialized()
                    && !rows.retired()
                    && (rows.end - rows.first - inner.copied) as usize * rows.row_bytes
                        <= spill.piece_bytes
            };
            if !eligible {
                finish(&mut copies, started)?;
                self.preserve(Some(slot), &rows, false)?;
                continue;
            }
            if copies.len() == spill.reassignment_batch_size {
                finish(&mut copies, started)?;
            }
            let stream_start = Instant::now();
            let mut transfer = (spill.acquire_stream)();
            if transfer.is_none() && !copies.is_empty() {
                finish(&mut copies, started)?;
                transfer = (spill.acquire_stream)();
            }
            let transfer = loop {
                if let Some(transfer) = transfer.take() {
                    break transfer;
                }
                self.check_stop()?;
                std::thread::sleep(Duration::from_millis(1));
                transfer = (spill.acquire_stream)();
            };
            lock(&self.metrics).stream_wait_ns += nanoseconds(stream_start);
            if copies.is_empty() {
                started = Instant::now();
            }
            copies.push(open(rows, transfer)?);
            let copy = copies.last_mut().ok_or(Error::Logic("empty copy batch"))?;
            copy.completion = Some(self.adapter.copy_rows_out(
                slot,
                copy.rows.component,
                copy.first,
                copy.end,
                &copy.buffer,
                copy.stream.as_mut(),
            )?);
        }
        finish(&mut copies, started)
    }

    fn after_reset_now(&self) {
        let source = lock(&self.source.mutex);
        let generation = self.source.generation.load(Ordering::Relaxed);
        assert!(
            generation != 0 && generation != u64::MAX,
            "slot generation after a reset of a destroyed slot"
        );
        self.source.generation.store(generation + 1, Ordering::Release);
        drop(source);
        preservation_changed();
    }

    fn location(&self) -> BorrowedLocation {
        let _source = lock(&self.source.mutex);
        BorrowedLocation {
            slot: self.source.id,
            generation: self.source.generation.load(Ordering::Relaxed),
        }
    }

    fn register(&self, rows: &Arc<RowState>) {
        let mut inner = lock(&self.inner);
        // Raise the guard bound before registration: a failure afterwards may
        // only leave it conservatively high, never hide a registered range.
        let bound = inner.borrowed_end.entry(rows.component.0).or_insert(0);
        *bound = (*bound).max(rows.end);
        inner.rows.push(Entry {
            rows: Arc::downgrade(rows),
            component: rows.component,
            first: rows.first,
            end: rows.end,
        });
    }
}

/// Ends a stop-aware acquisition waiting for the idle piece.
impl<A: Adapter + ?Sized> StopWake for GuardState<A> {
    fn wake(&self) {
        drop(lock(&self.inner));
        self.changed.notify_all();
    }
}

impl<A: Adapter + ?Sized> MutationGuard<A::Slot> for GuardState<A> {
    fn before_overwrite(
        &self,
        slot: &A::Slot,
        id: ComponentId,
        first: Rows,
        end: Rows,
    ) -> Result<()> {
        self.guard(slot, id, first, end, false)?;
        self.check_stop()
    }

    fn before_release(&self, slot: &A::Slot, id: ComponentId, first: Rows, end: Rows) {
        let _ = self.guard(slot, id, first, end, true);
    }

    fn after_reset(&self) {
        self.after_reset_now();
    }
}

struct LeaseState<A: Adapter + ?Sized> {
    guard: Arc<GuardState<A>>,
    /// The slot while no lease executes it; `None` after a destroyed slot
    /// until the next cold acquisition recreates it.
    slot: Mutex<Option<Box<A::Slot>>>,
}

impl<A: Adapter + ?Sized> Drop for LeaseState<A> {
    fn drop(&mut self) {
        // The adapter's release guard runs while the generation still
        // matches its borrowers.
        let slot = lock(&self.slot).take();
        drop(slot);
        let source = lock(&self.guard.source.mutex);
        self.guard.source.generation.store(0, Ordering::Release);
        drop(source);
        preservation_changed();
    }
}

impl<A: Adapter + ?Sized> LeaseState<A> {
    /// Invalidates execution, destroying a slot whose adapter refuses.
    fn invalidate(&self, slot: &mut Option<Box<A::Slot>>) {
        lock(&self.guard.inner).live = false;
        if let Some(current) = slot.as_mut()
            && !self.guard.adapter.invalidate(current)
        {
            *slot = None;
            self.guard.after_reset_now();
        }
    }

    fn run_idle(&self, cancelled: &StopToken) {
        // Another slot's prefill keeps the device busy for seconds. Polling
        // every millisecond wakes a core 1000 times a second: on Strix Halo a
        // core of an otherwise sleeping CCD costs ~4 W of the package limit
        // the GPU shares, ~5% of a long prefill. Back off while deferred; the
        // delay only postpones optional idle work (#881).
        const DEFER_MIN: Duration = Duration::from_millis(1);
        const DEFER_MAX: Duration = Duration::from_millis(32);
        let guard = &self.guard;
        let Some(spill) = &guard.spill else {
            return;
        };
        let mut defer = DEFER_MIN;
        let mut inner = lock(&guard.inner);
        while !cancelled.stop_requested() {
            // No polling once retained ranges are complete. Only a released
            // lease adds work; stop-aware waiting also lets the facade drain
            // (`stop_idle_spill` notifies under the lock).
            let (next, _) = stop::wait_until_notified(&guard.changed, inner, cancelled, |inner| {
                !inner.leased && inner.live && inner.idle_pending && !inner.idle_failed
            });
            inner = next;
            if cancelled.stop_requested() {
                break;
            }
            if inner.leased || !inner.live || inner.idle_failed {
                continue;
            }
            let mut candidate = None;
            while inner.idle_next < inner.rows.len() {
                let index = inner.idle_next;
                let Some(rows) = inner.rows[index].rows.upgrade() else {
                    inner.rows.remove(index);
                    continue;
                };
                // Geometry is immutable; completion only accumulates. Keep
                // the cursor on a partial range, but visit completed
                // predecessors once instead of rescanning them per piece.
                if rows.buffer.is_none() || rows.completion.load(Ordering::Acquire) != 0 {
                    inner.idle_next += 1;
                    continue;
                }
                candidate = Some(rows);
                break;
            }
            let Some(candidate) = candidate else {
                inner.idle_pending = false;
                defer = DEFER_MIN;
                continue;
            };
            inner.spilling = true;
            drop(inner);
            let mut failed = false;
            let mut admitted = false;
            if !cancelled.stop_requested() && (spill.device_idle)() {
                let slot = lock(&self.slot);
                let copied = match slot.as_deref() {
                    Some(slot) => guard.copy_piece(slot, &candidate, true, false),
                    None => Err(Error::Logic("borrowed rows outlived their slot")),
                };
                match copied {
                    // Exhausted streams defer idle work, rather than retiring
                    // retention.
                    Ok(done) => admitted = done,
                    Err(_) => {
                        failed = true;
                        lock(&candidate.inner).idle_copy_failed = true;
                        candidate.changed.notify_all();
                        preservation_changed();
                        lock(&guard.metrics).idle_failures += 1;
                    }
                }
            }
            inner = lock(&guard.inner);
            inner.spilling = false;
            inner.idle_failed = failed;
            guard.changed.notify_all();
            if admitted {
                defer = DEFER_MIN;
            } else {
                inner = stop::wait_for_notified(&guard.changed, inner, cancelled, defer);
                defer = (defer * 2).min(DEFER_MAX);
            }
        }
    }
}

/// Committed backing assigned to borrowed rows: the reservation of the
/// assignment, the block it names and the payload's bytes within the block.
pub struct AssignedBacking {
    pub reservation: ResourceReservation,
    pub owner: Region,
    pub bytes: Region,
}

/// Exclusive execution of one slot. Dropping it without
/// [`SlotLease::commit`] invalidates the slot.
pub struct SlotLease<A: Adapter + ?Sized> {
    state: Option<Arc<LeaseState<A>>>,
    slot: Option<Box<A::Slot>>,
    committed: bool,
}

impl<A: Adapter + ?Sized> SlotLease<A> {
    fn state(&self) -> Result<&Arc<LeaseState<A>>> {
        self.state.as_ref().ok_or(Error::Logic("empty slot lease"))
    }

    /// The slot to execute; refuses once the lease's stop token stopped.
    pub fn execution(&mut self) -> Result<&mut A::Slot> {
        let state = self.state.as_ref().ok_or(Error::Logic("empty slot lease"))?;
        state.guard.check_stop()?;
        self.slot.as_deref_mut().ok_or(Error::Logic("empty slot lease"))
    }

    /// The slot for host queries.
    pub fn slot(&self) -> Result<&A::Slot> {
        self.slot.as_deref().ok_or(Error::Logic("empty slot lease"))
    }

    /// The slot for the start of a capture ([`Adapter::begin_capture`]),
    /// which leaves its contents as they are: unlike
    /// [`execution`](Self::execution), also after a stop request.
    pub fn capture_slot(&mut self) -> Result<&mut A::Slot> {
        self.slot.as_deref_mut().ok_or(Error::Logic("empty slot lease"))
    }

    pub fn location(&mut self) -> Result<BorrowedLocation> {
        self.execution()?;
        Ok(self.state()?.guard.location())
    }

    pub fn adapter(&self) -> Result<&Arc<A>> {
        Ok(&self.state()?.guard.adapter)
    }

    fn checked_component(
        &mut self,
        component: ComponentId,
        first: Rows,
        end: Rows,
    ) -> Result<(usize, Rows)> {
        let state = self.state()?.clone();
        let slot = self.execution()?;
        let adapter = &state.guard.adapter;
        let descriptor = adapter.components().iter().find(|d| d.id == component).copied();
        let position = adapter.positions(slot).into_iter().find(|p| p.id == component);
        match (descriptor, position) {
            (Some(d), Some(p))
                if adapter.is_valid(slot)
                    && d.kind.has_rows()
                    && first < end
                    && end <= p.valid_rows
                    && d.row_bytes != 0 =>
            {
                Ok((d.row_bytes, p.valid_rows))
            }
            _ => Err(Error::InvalidArgument("invalid borrowed row description")),
        }
    }

    /// Borrows `[first, end)` of `component` into assigned backing that the
    /// caller admitted and committed beforehand; `source` is the adapter's
    /// view of the rows. No backing is allocated here.
    pub fn borrow(
        &mut self,
        component: ComponentId,
        first: Rows,
        end: Rows,
        backing: AssignedBacking,
        source: Option<Region>,
    ) -> Result<Arc<BorrowedRows>> {
        let AssignedBacking { reservation, owner, bytes: backing } = backing;
        let (row_bytes, _) = self.checked_component(component, first, end)?;
        let info = reservation.info()?;
        let bytes = crate::error::bytes(end - first, row_bytes)
            .map_err(|_| Error::InvalidArgument("invalid borrowed row description"))?;
        if !info.assigned_backing
            || !info.reserved
            || !matches!(
                info.category,
                ResourceCategory::BackingAssigned | ResourceCategory::PrivateTail
            )
            || backing.len() != bytes
            || backing.len() > info.bytes
            || source.as_ref().is_some_and(|s| s.len() != bytes)
        {
            return Err(Error::InvalidArgument("invalid borrowed row description"));
        }
        let state = self.state()?.clone();
        let guard = &state.guard;
        let metadata = charge(
            &guard.ledger,
            ResourceCategory::Metadata,
            std::mem::size_of::<RowState>()
                + std::mem::size_of::<BorrowedRows>()
                + std::mem::size_of::<Entry>(),
        )?;
        let rows = Arc::new(RowState {
            owner: Some(owner),
            buffer: Some(backing),
            source,
            inner: Mutex::new(RowInner {
                reservation,
                charge: ResourceCharge::default(),
                copied: 0,
                category: info.category,
                readers: 0,
                closing: false,
                idle_copy_failed: false,
            }),
            _metadata: metadata,
            changed: Condvar::new(),
            slot: guard.source.clone(),
            location: guard.location(),
            component,
            first,
            end,
            row_bytes,
            bytes: info.bytes,
            completion: AtomicU32::new(0),
        });
        guard.register(&rows);
        Ok(Arc::new(BorrowedRows { state: rows }))
    }

    /// Optional durable capture only: no spill obligation or payload backing.
    /// Mutation or reassignment retires this view and drains only current
    /// readers. It cannot become a retained RAM payload.
    pub fn observe(
        &mut self,
        component: ComponentId,
        first: Rows,
        end: Rows,
        source: Region,
    ) -> Result<Arc<BorrowedRows>> {
        let (row_bytes, _) = self
            .checked_component(component, first, end)
            .map_err(|_| Error::InvalidArgument("invalid observed row description"))?;
        if crate::error::bytes(end - first, row_bytes).ok() != Some(source.len()) {
            return Err(Error::InvalidArgument("invalid observed row description"));
        }
        let state = self.state()?.clone();
        let guard = &state.guard;
        let metadata = charge(
            &guard.ledger,
            ResourceCategory::Metadata,
            std::mem::size_of::<RowState>()
                + std::mem::size_of::<BorrowedRows>()
                + std::mem::size_of::<Entry>(),
        )?;
        let bytes = source.len();
        let rows = Arc::new(RowState {
            owner: None,
            buffer: None,
            source: Some(source),
            inner: Mutex::new(RowInner {
                reservation: ResourceReservation::default(),
                charge: ResourceCharge::default(),
                copied: 0,
                category: ResourceCategory::BackingAssigned,
                readers: 0,
                closing: false,
                idle_copy_failed: false,
            }),
            _metadata: metadata,
            changed: Condvar::new(),
            slot: guard.source.clone(),
            location: guard.location(),
            component,
            first,
            end,
            row_bytes,
            bytes,
            completion: AtomicU32::new(0),
        });
        guard.register(&rows);
        Ok(Arc::new(BorrowedRows { state: rows }))
    }

    /// Invalidates the slot for a cold prefill within this lease.
    pub fn reset(&mut self) -> Result<()> {
        let state = self.state()?.clone();
        let slot = self.execution()?;
        if !state.guard.adapter.invalidate(slot) {
            return Err(Error::Logic("cannot reset a busy slot"));
        }
        lock(&state.guard.inner).live = false;
        self.committed = false;
        Ok(())
    }

    /// Validates successful execution or restore and keeps the live frontier.
    /// Releases this lease.
    pub fn commit(mut self) -> Result<()> {
        let adapter = self.state()?.guard.adapter.clone();
        if !adapter.is_valid(self.execution()?) {
            return Err(Error::Logic("cannot commit an invalid slot"));
        }
        self.committed = true;
        lock(&self.state()?.guard.inner).live = true;
        self.release();
        Ok(())
    }

    fn release(&mut self) {
        let Some(state) = self.state.take() else {
            return;
        };
        let mut slot = self.slot.take();
        if !self.committed || state.guard.check_stop().is_err() {
            state.invalidate(&mut slot);
        }
        *lock(&state.slot) = slot;
        let mut inner = lock(&state.guard.inner);
        inner.leased = false;
        inner.idle_next = 0;
        inner.idle_failed = false;
        inner.idle_pending = true;
        drop(inner);
        state.guard.changed.notify_all();
    }
}

impl<A: Adapter + ?Sized> Drop for SlotLease<A> {
    fn drop(&mut self) {
        self.release();
    }
}

/// One model slot with its guard and optional idle-spill worker. Distinct
/// slots and their leases run concurrently. External transfer completions
/// and source pins settle before commit, reset or lease drop; a pin may
/// outlive the lease on another thread (release waits for it).
pub struct LeasedSlot<A: Adapter + ?Sized> {
    state: Arc<LeaseState<A>>,
    worker: Mutex<Option<(StopSource, JoinHandle<()>)>>,
}

impl<A: Adapter + ?Sized> LeasedSlot<A> {
    pub fn new(
        ledger: &ResourceLedger,
        adapter: Arc<A>,
        stream: Box<dyn Stream>,
        id: SlotId,
        spill: Option<IdleSpillConfig>,
    ) -> Result<Self> {
        if id.0 == 0 {
            return Err(Error::InvalidArgument("zero slot identifier"));
        }
        if let Some(spill) = &spill {
            if spill.piece_bytes == 0
                || spill.reassignment_batch_size == 0
                || spill.reassignment_batch_size > 16
            {
                return Err(Error::InvalidArgument("invalid idle spill configuration"));
            }
            if adapter
                .components()
                .iter()
                .any(|c| c.kind.has_rows() && c.row_bytes > spill.piece_bytes)
            {
                return Err(Error::InvalidArgument("spill piece smaller than a row"));
            }
        }
        let metadata = charge(
            ledger,
            ResourceCategory::Metadata,
            std::mem::size_of::<GuardState<A>>() + std::mem::size_of::<SlotState>(),
        )?;
        let guard = Arc::new(GuardState {
            ledger: ledger.clone(),
            adapter: adapter.clone(),
            stream: Mutex::new(stream),
            source: Arc::new(SlotState {
                mutex: Mutex::new(()),
                id,
                generation: AtomicU64::new(1),
            }),
            inner: Mutex::new(LeaseInner {
                rows: Vec::new(),
                idle_next: 0,
                borrowed_end: HashMap::new(),
                leased: false,
                live: false,
                spilling: false,
                idle_failed: false,
                idle_pending: false,
            }),
            changed: Condvar::new(),
            spill,
            metrics: Mutex::new(SpillMetrics::default()),
            stop: Mutex::new(StopToken::none()),
            _metadata: metadata,
        });
        let slot = adapter.create_slot(guard.clone())?;
        let state = Arc::new(LeaseState { guard, slot: Mutex::new(Some(Box::new(slot))) });
        let worker = if state.guard.spill.is_some() {
            let source = StopSource::new();
            let token = source.token();
            let worker_state = state.clone();
            let handle = std::thread::Builder::new()
                .name("cache-idle-spill".into())
                .spawn(move || worker_state.run_idle(&token))
                .map_err(Error::Io)?;
            Some((source, handle))
        } else {
            None
        };
        Ok(Self { state, worker: Mutex::new(worker) })
    }

    /// Exclusive execution. `live` reuses the exact live frontier and checks
    /// its generation; `None` is a cold reassignment, which preserves every
    /// borrowed range and invalidates the slot first. Stale, busy or
    /// cancelled acquisition fails.
    pub fn acquire(
        &self,
        live: Option<BorrowedLocation>,
        stop: &StopToken,
    ) -> Result<SlotLease<A>> {
        let start = Instant::now();
        let guard = &self.state.guard;
        {
            let mut inner = lock(&guard.inner);
            if stop.stop_requested() {
                return Err(Error::Cancelled("slot acquisition cancelled"));
            }
            if inner.leased {
                return Err(Error::Busy);
            }
            if let Some(live) = live {
                let _source = lock(&guard.source.mutex);
                if !inner.live
                    || live.slot != guard.source.id
                    || live.generation != guard.source.generation.load(Ordering::Relaxed)
                {
                    return Err(Error::Logic("stale live frontier"));
                }
            }
            // Claim first so the worker cannot queue another piece. Drain the
            // current piece before making the slot executable.
            inner.leased = true;
            let (mut inner, ready) =
                stop::wait_until(&guard.changed, inner, stop, guard, |inner| !inner.spilling);
            if !ready || stop.stop_requested() {
                inner.leased = false;
                inner.idle_next = 0;
                drop(inner);
                guard.changed.notify_all();
                return Err(Error::Cancelled("slot acquisition cancelled during idle spill"));
            }
            *lock(&guard.stop) = stop.clone();
        }
        let mut slot = lock(&self.state.slot).take();
        let prepared = (|| -> Result<()> {
            if live.is_none() {
                // Finish cancellable admission, copies and reader waits BEFORE
                // the adapter's nonthrowing release path. On refusal the
                // original generation and frontier remain reusable.
                guard.prepare_reassignment(slot.as_deref())?;
                self.state.invalidate(&mut slot);
                {
                    let mut metrics = lock(&guard.metrics);
                    metrics.residual_wait_ns += nanoseconds(start);
                    metrics.reassignments += 1;
                }
                if slot.is_none() {
                    slot = Some(Box::new(guard.adapter.create_slot(guard.clone())?));
                }
            }
            Ok(())
        })();
        if let Err(error) = prepared {
            *lock(&self.state.slot) = slot;
            *lock(&guard.stop) = StopToken::none();
            let mut inner = lock(&guard.inner);
            inner.leased = false;
            inner.idle_next = 0;
            drop(inner);
            guard.changed.notify_all();
            return Err(error);
        }
        Ok(SlotLease { state: Some(self.state.clone()), slot, committed: false })
    }

    /// Snapshot only: busy slots report false.
    pub fn preservation_complete(&self) -> bool {
        let inner = lock(&self.state.guard.inner);
        if inner.leased {
            return false;
        }
        inner.rows.iter().all(|entry| {
            entry.rows.upgrade().is_none_or(|rows| rows.completion.load(Ordering::Acquire) != 0)
        })
    }

    pub fn execution_complete(&self) -> bool {
        let inner = lock(&self.state.guard.inner);
        if inner.leased {
            return false;
        }
        drop(inner);
        lock(&self.state.slot)
            .as_deref()
            .is_none_or(|slot| self.state.guard.adapter.execution_complete(slot))
    }

    pub fn metrics(&self) -> SpillMetrics {
        *lock(&self.state.guard.metrics)
    }

    pub fn id(&self) -> SlotId {
        self.state.guard.source.id
    }

    /// The live frontier's location, if the slot holds one.
    pub fn live_location(&self) -> Option<BorrowedLocation> {
        let inner = lock(&self.state.guard.inner);
        inner.live.then(|| self.state.guard.location())
    }

    /// Stops at a piece boundary, draining its completion and releasing
    /// source pins. Retained partial ranges stay borrowed and can finish in
    /// the foreground.
    pub fn stop_idle_spill(&self) {
        let worker = lock(&self.worker).take();
        if let Some((source, handle)) = worker {
            source.request_stop();
            // The worker does not poll its token: notify under its mutex so
            // the stop cannot fall between its check and its wait.
            {
                let _inner = lock(&self.state.guard.inner);
                self.state.guard.changed.notify_all();
            }
            let _ = handle.join();
        }
    }
}

impl<A: Adapter + ?Sized> Drop for LeasedSlot<A> {
    fn drop(&mut self) {
        self.stop_idle_spill();
    }
}

/// Cold assignment tries slots whose preservation is complete first, then
/// the remaining idle slots. Busy races are retried; cancellation and other
/// failures propagate.
pub fn acquire_slot<A: Adapter + ?Sized>(
    slots: &[&LeasedSlot<A>],
    stop: &StopToken,
) -> Result<SlotLease<A>> {
    for complete in [true, false] {
        for slot in slots {
            if stop.stop_requested() {
                return Err(Error::Cancelled("slot assignment cancelled"));
            }
            if complete && !slot.preservation_complete() {
                continue;
            }
            match slot.acquire(None, stop) {
                Ok(lease) => return Ok(lease),
                // Busy acquisition is harmless; cancellation must not try
                // another slot.
                Err(Error::Busy) if !stop.stop_requested() => {}
                Err(error) => return Err(error),
            }
        }
    }
    Err(Error::Runtime("no idle execution slot".into()))
}

#[cfg(test)]
mod tests {
    use std::sync::mpsc;
    use std::time::Duration;

    use super::*;

    /// Long enough that only a lost wakeup reaches it.
    const HANG: Duration = Duration::from_secs(10);

    /// A write waiting for preservation wakes on a transition or a stop
    /// request (the integration tests share the process-wide signal with
    /// other tests' slots, so only this binary isolates it).
    #[test]
    fn preservation_wait_ends_on_transition_or_stop() {
        for stop in [false, true] {
            let source = StopSource::new();
            let seen = preservation_epoch();
            let (sender, receiver) = mpsc::channel();
            {
                let token = source.token();
                std::thread::spawn(move || {
                    wait_for_preservation_or_stop(seen, &token);
                    let _ = sender.send(());
                });
            }
            std::thread::sleep(Duration::from_millis(20));
            assert!(receiver.try_recv().is_err(), "the wait did not sleep");
            if stop {
                source.request_stop();
            } else {
                preservation_changed();
            }
            assert!(receiver.recv_timeout(HANG).is_ok(), "lost wakeup (stop: {stop})");
        }
    }
}
