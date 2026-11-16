//! Port of `tests/cache/idle_spill_test.cpp`, including the backoff of idle
//! preservation (#881).
#![allow(clippy::unwrap_used)]

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use gufo_cache::testing::{FakeAdapter, FakeSlot, FakeStream, TARGET};
use gufo_cache::{
    Adapter, AssignedBacking, BorrowedRows, Capabilities, CheckpointPurpose, CheckpointRequest,
    Completion, CompletionSignal, ComponentDescriptor, ComponentId, ComponentPosition, Error,
    ExecutionHistory, HostMemory, Identity, IdleSpillConfig, InputIdentity, LeasedSlot, LedgerStep,
    Payload, Region, ResourceCategory, ResourceCharge, ResourceLedger, ResourceLimits, RowPin,
    Rows, SlotGuard, SlotId, SlotLease, StopSource, StopToken, Stream, Token, TransferResult,
    acquire_slot,
};

const MS20: Duration = Duration::from_millis(20);

/// A submitted read completes only after the test grants one permit. The
/// fake adapter owns the row copy; this wrapper controls completion.
#[derive(Default)]
struct Gate {
    state: Mutex<GateState>,
    changed: Condvar,
}

#[derive(Default)]
struct GateState {
    ranges: Vec<(Rows, Rows)>,
    permits: usize,
}

impl Gate {
    fn wait_for(&self, n: usize) {
        let guard = self.state.lock().unwrap();
        let (guard, timeout) = self
            .changed
            .wait_timeout_while(guard, Duration::from_secs(5), |state| {
                state.ranges.len() < n
            })
            .unwrap();
        assert!(!timeout.timed_out(), "{} of {n} ranges", guard.ranges.len());
    }

    fn allow(&self, n: usize) {
        self.state.lock().unwrap().permits += n;
        self.changed.notify_all();
    }

    fn ranges(&self) -> Vec<(Rows, Rows)> {
        self.state.lock().unwrap().ranges.clone()
    }
}

struct Signal {
    gate: Arc<Gate>,
    copy: Completion,
}

impl CompletionSignal for Signal {
    fn ready(&self) -> bool {
        false
    }

    fn wait(&mut self) -> TransferResult {
        {
            let guard = self.gate.state.lock().unwrap();
            let mut guard = self
                .gate
                .changed
                .wait_while(guard, |state| state.permits == 0)
                .unwrap();
            guard.permits -= 1;
        }
        self.copy.wait()
    }
}

/// The fake adapter with gated row reads.
struct Gated {
    fake: FakeAdapter,
    gate: Arc<Gate>,
}

impl Gated {
    fn new() -> Self {
        Self {
            fake: FakeAdapter::new(4),
            gate: Arc::default(),
        }
    }
}

impl Adapter for Gated {
    type Slot = FakeSlot;

    fn is_valid(&self, slot: &FakeSlot) -> bool {
        slot.is_valid()
    }

    fn capabilities(&self) -> Capabilities {
        self.fake.capabilities()
    }

    fn components(&self) -> &[ComponentDescriptor] {
        self.fake.components()
    }

    fn compatibility_identity(&self) -> Identity {
        self.fake.compatibility_identity()
    }

    fn create_slot(&self, guard: SlotGuard<FakeSlot>) -> gufo_cache::Result<FakeSlot> {
        self.fake.create_slot(guard)
    }

    fn positions(&self, slot: &FakeSlot) -> Vec<ComponentPosition> {
        self.fake.positions(slot)
    }

    fn plan_prefill(&self, slot: &FakeSlot, first: Rows, end: Rows) -> Vec<Rows> {
        self.fake.plan_prefill(slot, first, end)
    }

    fn begin_restore(
        &self,
        slot: &mut FakeSlot,
        positions: &[ComponentPosition],
    ) -> gufo_cache::Result<()> {
        self.fake.begin_restore(slot, positions)
    }

    fn capture_private(
        &self,
        slot: &FakeSlot,
        id: ComponentId,
        destination: &Region,
        stream: &mut dyn Stream,
    ) -> gufo_cache::Result<Completion> {
        self.fake.capture_private(slot, id, destination, stream)
    }

    fn copy_rows_out(
        &self,
        slot: &FakeSlot,
        id: ComponentId,
        first: Rows,
        end: Rows,
        destination: &Region,
        stream: &mut dyn Stream,
    ) -> gufo_cache::Result<Completion> {
        let copy = self
            .fake
            .copy_rows_out(slot, id, first, end, destination, stream)?;
        self.gate.state.lock().unwrap().ranges.push((first, end));
        self.gate.changed.notify_all();
        Ok(Completion::new(Box::new(Signal {
            gate: self.gate.clone(),
            copy,
        })))
    }

    fn borrow_rows_view(
        &self,
        slot: &FakeSlot,
        id: ComponentId,
        first: Rows,
        end: Rows,
    ) -> Option<Region> {
        self.fake.borrow_rows_view(slot, id, first, end)
    }

    fn copy_rows_in(
        &self,
        slot: &mut FakeSlot,
        id: ComponentId,
        first: Rows,
        end: Rows,
        source: &Region,
        stream: &mut dyn Stream,
    ) -> gufo_cache::Result<Completion> {
        self.fake.copy_rows_in(slot, id, first, end, source, stream)
    }

    fn load_private(
        &self,
        slot: &mut FakeSlot,
        id: ComponentId,
        source: &Region,
        stream: &mut dyn Stream,
    ) -> gufo_cache::Result<Completion> {
        self.fake.load_private(slot, id, source, stream)
    }

    fn validate(
        &self,
        slot: &mut FakeSlot,
        positions: &[ComponentPosition],
    ) -> gufo_cache::Result<bool> {
        self.fake.validate(slot, positions)
    }

    fn invalidate(&self, slot: &mut FakeSlot) -> bool {
        self.fake.invalidate(slot)
    }
}

const TOKENS: [Token; 5] = [1, 2, 3, 4, 5];
const BYTES: usize = std::mem::size_of::<[Token; 5]>();

fn token_bytes(tokens: &[Token]) -> Vec<u8> {
    tokens.iter().flat_map(|t| t.to_le_bytes()).collect()
}

fn none() -> StopToken {
    StopToken::none()
}

#[derive(Default)]
struct Flags {
    device_idle: AtomicBool,
    streams_available: AtomicBool,
    acquired: AtomicUsize,
    stream_attempts: AtomicUsize,
    idle_queries: AtomicUsize,
}

struct Fixture {
    rows: Option<Arc<BorrowedRows>>,
    lease: Option<SlotLease<Gated>>,
    slot: Arc<LeasedSlot<Gated>>,
    pool: ResourceCharge,
    buffer: Region,
    adapter: Arc<Gated>,
    flags: Arc<Flags>,
    ledger: ResourceLedger,
}

impl Fixture {
    fn new() -> Self {
        let ledger = ResourceLedger::new(ResourceLimits::new(1 << 20, 1 << 20, 0, 1 << 20));
        let adapter = Arc::new(Gated::new());
        let flags = Arc::new(Flags {
            device_idle: AtomicBool::new(true),
            streams_available: AtomicBool::new(true),
            ..Flags::default()
        });
        let (acquire, idle) = (flags.clone(), flags.clone());
        let slot = Arc::new(
            LeasedSlot::new(
                &ledger,
                adapter.clone(),
                FakeStream::boxed(),
                SlotId(1),
                Some(IdleSpillConfig {
                    piece_bytes: 8,
                    acquire_stream: Arc::new(move || -> Option<Box<dyn Stream>> {
                        acquire.stream_attempts.fetch_add(1, Ordering::SeqCst);
                        if !acquire.streams_available.load(Ordering::SeqCst) {
                            return None;
                        }
                        acquire.acquired.fetch_add(1, Ordering::SeqCst);
                        Some(Box::new(FakeStream::delayed()))
                    }),
                    device_idle: Arc::new(move || {
                        idle.idle_queries.fetch_add(1, Ordering::SeqCst);
                        idle.device_idle.load(Ordering::SeqCst)
                    }),
                    reassignment_batch_size: 1,
                }),
            )
            .unwrap(),
        );
        let mut lease = slot.acquire(None, &none()).unwrap();
        adapter
            .fake
            .append(lease.execution().unwrap(), &TOKENS, &TOKENS)
            .unwrap();
        let pool = ledger
            .reserve(ResourceCategory::BackingFree, BYTES)
            .unwrap()
            .convert()
            .unwrap();
        let buffer = HostMemory::region(BYTES);
        let rows = lease
            .borrow(
                TARGET,
                0,
                TOKENS.len() as Rows,
                AssignedBacking {
                    reservation: pool
                        .reserve_backing(ResourceCategory::BackingAssigned)
                        .unwrap(),
                    owner: buffer.clone(),
                    bytes: buffer.clone(),
                },
                None,
            )
            .unwrap();
        Self {
            rows: Some(rows),
            lease: Some(lease),
            slot,
            pool,
            buffer,
            adapter,
            flags,
            ledger,
        }
    }

    fn rows(&self) -> &Arc<BorrowedRows> {
        self.rows.as_ref().unwrap()
    }

    fn commit(&mut self) {
        self.lease.take().unwrap().commit().unwrap();
    }

    fn set_idle(&self, idle: bool) {
        self.flags.device_idle.store(idle, Ordering::SeqCst);
    }

    fn set_streams(&self, available: bool) {
        self.flags
            .streams_available
            .store(available, Ordering::SeqCst);
    }

    fn verify(&self) {
        assert!(self.rows().is_valid());
        assert!(self.rows().location().is_none());
        let pin = self.rows().pin(&none()).unwrap();
        assert!(pin.owner().is_some());
        assert_eq!(self.buffer.to_vec().unwrap(), token_bytes(&TOKENS));
    }

    fn acquire_async(&self, stop: StopToken) -> JoinHandle<gufo_cache::Result<SlotLease<Gated>>> {
        let slot = self.slot.clone();
        std::thread::spawn(move || slot.acquire(None, &stop))
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        self.adapter.gate.allow(100);
        self.slot.stop_idle_spill();
        self.lease = None;
        self.rows = None;
        self.pool = ResourceCharge::default();
        // The ledger is empty once the slot itself is gone (C++ LedgerAudit);
        // a placeholder on its own ledger takes the slot's place.
        let placeholder = LeasedSlot::new(
            &ResourceLedger::new(ResourceLimits::UNLIMITED),
            self.adapter.clone(),
            FakeStream::boxed(),
            SlotId(9),
            None,
        )
        .unwrap();
        drop(std::mem::replace(&mut self.slot, Arc::new(placeholder)));
        if !std::thread::panicking() {
            assert_eq!(self.ledger.snapshot().total_bytes, 0);
        }
    }
}

fn pending<T>(handle: &JoinHandle<T>, wait: Duration) -> bool {
    std::thread::sleep(wait);
    !handle.is_finished()
}

fn finished_within<T>(handle: &JoinHandle<T>, limit: Duration) -> bool {
    let deadline = Instant::now() + limit;
    while !handle.is_finished() {
        if Instant::now() >= deadline {
            return false;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    true
}

fn wait_until(mut condition: impl FnMut() -> bool) {
    let deadline = Instant::now() + Duration::from_secs(5);
    while !condition() {
        assert!(Instant::now() < deadline, "condition not reached");
        std::thread::yield_now();
    }
}

#[test]
fn idle_and_zero_idle() {
    for idle in [false, true] {
        let mut f = Fixture::new();
        f.set_idle(idle);
        let before = f.slot.metrics();
        f.commit();
        if idle {
            f.adapter.gate.wait_for(1);
            assert!(f.rows().location().is_some());
            // A partial chunk remains source-readable.
            assert!(f.rows().pin(&none()).unwrap().location().is_some());
            f.adapter.gate.allow(3);
            f.adapter.gate.wait_for(3);
            wait_until(|| f.slot.preservation_complete());
            f.verify();
        } else {
            f.adapter.gate.allow(3);
        }
        f.lease = Some(f.slot.acquire(None, &none()).unwrap());
        f.verify();
        let metrics = f.slot.metrics();
        assert_eq!(metrics.reassignments, before.reassignments + 1);
        assert!(metrics.residual_wait_ns >= before.residual_wait_ns);
        assert_eq!(metrics.idle_bytes, if idle { BYTES } else { 0 });
        assert_eq!(metrics.foreground_bytes, if idle { 0 } else { BYTES });
        // A fresh stream lease for every bounded piece.
        assert_eq!(f.flags.acquired.load(Ordering::SeqCst), 3);
        assert_eq!(f.adapter.gate.ranges(), vec![(0, 2), (2, 4), (4, 5)]);
    }
}

#[test]
fn mid_spill() {
    let mut f = Fixture::new();
    f.commit();
    f.adapter.gate.wait_for(1);
    f.adapter.gate.allow(1);
    f.adapter.gate.wait_for(2);
    // Even a completed first piece is unpublished.
    assert!(f.rows().location().is_some());
    let request = f.acquire_async(none());
    assert!(pending(&request, MS20));
    f.set_idle(false);
    f.adapter.gate.allow(2);
    f.lease = Some(request.join().unwrap().unwrap());
    f.verify();
    assert_eq!(f.slot.metrics().idle_bytes, 16);
    assert_eq!(f.slot.metrics().foreground_bytes, 4);
}

#[test]
fn cancellation_and_pins() {
    let mut f = Fixture::new();
    f.commit();
    f.adapter.gate.wait_for(1);
    let cancel = StopSource::new();
    let request = f.acquire_async(cancel.token());
    assert!(pending(&request, MS20));
    cancel.request_stop();
    assert!(finished_within(&request, Duration::from_secs(1)));
    assert!(matches!(request.join().unwrap(), Err(Error::Cancelled(_))));
    let slot = f.slot.clone();
    let shutdown = std::thread::spawn(move || slot.stop_idle_spill());
    assert!(pending(&shutdown, MS20));
    f.adapter.gate.allow(1);
    shutdown.join().unwrap();
    assert!(f.rows().location().is_some());
    // The cancelled worker's source pin is gone: reassignment completes once
    // the explicitly held reader releases, with no orphan reader.
    let pin = f.rows().pin(&none()).unwrap();
    f.adapter.gate.allow(2);
    let replacement = f.acquire_async(none());
    f.adapter.gate.wait_for(3);
    assert!(pending(&replacement, MS20));
    drop(pin);
    f.lease = Some(replacement.join().unwrap().unwrap());
    f.verify();
    assert_eq!(f.ledger.snapshot().persistence_pinned_bytes, 0);
}

#[test]
fn priority_and_pool_exhaustion() {
    let mut f = Fixture::new();
    f.set_idle(false);
    f.commit();
    std::thread::sleep(Duration::from_millis(10));
    assert_eq!(f.flags.acquired.load(Ordering::SeqCst), 0);
    f.set_streams(false);
    f.set_idle(true);
    std::thread::sleep(Duration::from_millis(10));
    assert_eq!(f.flags.acquired.load(Ordering::SeqCst), 0);
    assert_eq!(f.slot.metrics().idle_failures, 0);
    f.set_streams(true);
    f.adapter.gate.wait_for(1);
    f.set_idle(false);
    f.adapter.gate.allow(1);
    wait_until(|| f.slot.metrics().idle_bytes == 8);
    std::thread::sleep(Duration::from_millis(10));
    // The scheduler is consulted between pieces.
    assert_eq!(f.flags.acquired.load(Ordering::SeqCst), 1);
    f.adapter.gate.allow(2);
    f.lease = Some(f.slot.acquire(None, &none()).unwrap());
    f.verify();
}

/// A deferred worker backs off from 1 to 32 ms (#881): while another slot
/// keeps the device busy it asks the scheduler about a dozen times in 300 ms
/// instead of 300 times, and never leases a stream.
#[test]
fn deferred_polling_backs_off() {
    let mut f = Fixture::new();
    f.set_idle(false);
    let attempts = f.flags.stream_attempts.load(Ordering::SeqCst);
    f.commit();
    std::thread::sleep(Duration::from_millis(300));
    let queries = f.flags.idle_queries.load(Ordering::SeqCst);
    assert!(
        (1..=40).contains(&queries),
        "{queries} scheduler queries in 300 ms"
    );
    assert_eq!(f.flags.stream_attempts.load(Ordering::SeqCst), attempts);
    assert_eq!(f.slot.metrics().idle_failures, 0);
    // Once the device is idle, preservation completes.
    f.set_idle(true);
    f.adapter.gate.allow(3);
    wait_until(|| f.slot.preservation_complete());
    f.verify();
}

#[test]
fn failure() {
    for conversion in [false, true] {
        let mut f = Fixture::new();
        if conversion {
            f.ledger.fail_after(LedgerStep::Convert, 0).unwrap();
        } else {
            f.adapter.fake.fail_next_transfer();
        }
        f.adapter.gate.allow(3);
        f.commit();
        wait_until(|| f.slot.metrics().idle_failures != 0);
        assert!(f.rows().is_valid());
        assert!(f.rows().location().is_some());
        f.adapter.gate.allow(3);
        f.lease = Some(f.slot.acquire(None, &none()).unwrap());
        f.verify();
    }
}

struct Kept {
    first: Rows,
    end: Rows,
    rows: Option<Arc<BorrowedRows>>,
    buffer: Region,
}

fn borrow(
    ledger: &ResourceLedger,
    lease: &mut SlotLease<Gated>,
    pools: &mut Vec<ResourceCharge>,
    first: Rows,
    end: Rows,
) -> Kept {
    let bytes = (end - first) as usize * std::mem::size_of::<Token>();
    let buffer = HostMemory::region(bytes);
    let pool = ledger
        .reserve(ResourceCategory::BackingFree, bytes)
        .unwrap()
        .convert()
        .unwrap();
    let rows = lease
        .borrow(
            TARGET,
            first,
            end,
            AssignedBacking {
                reservation: pool
                    .reserve_backing(ResourceCategory::BackingAssigned)
                    .unwrap(),
                owner: buffer.clone(),
                bytes: buffer.clone(),
            },
            None,
        )
        .unwrap();
    pools.push(pool);
    Kept {
        first,
        end,
        rows: Some(rows),
        buffer,
    }
}

#[test]
fn many_ranges_and_foreground_edits() {
    const COUNT: usize = 2048;
    let ledger = ResourceLedger::new(ResourceLimits::new(32 << 20, 32 << 20, 0, 32 << 20));
    {
        let adapter = Arc::new(Gated::new());
        let slot = LeasedSlot::new(
            &ledger,
            adapter.clone(),
            FakeStream::boxed(),
            SlotId(1),
            Some(IdleSpillConfig {
                piece_bytes: 8,
                acquire_stream: Arc::new(|| -> Option<Box<dyn Stream>> {
                    Some(Box::new(FakeStream::delayed()))
                }),
                device_idle: Arc::new(|| true),
                reassignment_batch_size: 1,
            }),
        )
        .unwrap();
        let mut lease = slot.acquire(None, &none()).unwrap();
        let tokens: Vec<Token> = (1..=(2 * COUNT + 5) as Token).collect();
        adapter
            .fake
            .append(lease.execution().unwrap(), &tokens, &tokens)
            .unwrap();
        let mut pools = Vec::new();
        let mut kept = Vec::new();
        for i in 0..COUNT as Rows {
            kept.push(borrow(&ledger, &mut lease, &mut pools, 2 * i, 2 * i + 2));
            if i % 113 == 0 {
                // Expired registry holes.
                drop(borrow(&ledger, &mut lease, &mut pools, 2 * i, 2 * i + 1));
            }
        }
        // This last range needs three pieces; advancing after its first piece
        // would leave an incomplete copy even though later ones finish.
        kept.push(borrow(
            &ledger,
            &mut lease,
            &mut pools,
            2 * COUNT as Rows,
            tokens.len() as Rows,
        ));
        let reader = kept[0].rows.as_ref().unwrap().pin(&none()).unwrap();
        let live = lease.location().unwrap();
        adapter.gate.allow(COUNT + 3);
        let started = Instant::now();
        lease.commit().unwrap();
        adapter.gate.wait_for(COUNT + 3);
        wait_until(|| slot.preservation_complete());
        eprintln!(
            "idle {} retained ranges: {:.3} ms",
            kept.len(),
            started.elapsed().as_secs_f64() * 1e3
        );
        for item in &kept {
            let rows = item.rows.as_ref().unwrap();
            assert!(rows.is_valid() && rows.location().is_none());
            assert_eq!(
                item.buffer.to_vec().unwrap(),
                token_bytes(&tokens[item.first as usize..item.end as usize])
            );
        }
        assert_eq!(
            slot.metrics().idle_bytes,
            tokens.len() * std::mem::size_of::<Token>()
        );
        // A reader admitted before materialization still prevents overwrite.
        // Foreground erasure can invalidate the parked idle cursor or leave
        // it at the end; releasing this lease must find the new registration.
        assert!(reader.location().is_some());
        let mut lease = slot.acquire(Some(live), &none()).unwrap();
        kept.last_mut().unwrap().rows = None;
        let (adapter_guard, total) = (adapter.clone(), tokens.len() as Rows);
        let guard = std::thread::spawn(move || {
            adapter_guard
                .fake
                .guard_rows(lease.execution().unwrap(), TARGET, 0, total)
                .unwrap();
            lease
        });
        assert!(pending(&guard, MS20));
        drop(reader);
        let mut lease = guard.join().unwrap();
        let next = borrow(&ledger, &mut lease, &mut pools, 0, 3);
        adapter.gate.allow(2);
        lease.commit().unwrap();
        adapter.gate.wait_for(COUNT + 5);
        wait_until(|| slot.preservation_complete());
        assert!(next.rows.as_ref().unwrap().location().is_none());
        assert_eq!(next.buffer.to_vec().unwrap(), token_bytes(&tokens[..3]));
        assert_eq!(
            slot.metrics().idle_bytes,
            (tokens.len() + 3) * std::mem::size_of::<Token>()
        );
        assert_eq!(slot.metrics().foreground_bytes, 0);
        slot.stop_idle_spill();
        drop(kept);
        drop(next);
        drop(pools);
        drop(slot);
    }
    assert_eq!(ledger.snapshot().total_bytes, 0);
}

#[test]
fn foreground_stream_wait() {
    let mut f = Fixture::new();
    f.set_idle(false);
    f.set_streams(false);
    f.commit();
    let attempts = f.flags.stream_attempts.load(Ordering::SeqCst);
    let request = f.acquire_async(none());
    // The wait is timed inside acquire: start the 20 ms only once the
    // request is polling for a stream.
    wait_until(|| f.flags.stream_attempts.load(Ordering::SeqCst) != attempts);
    assert!(pending(&request, MS20));
    f.set_streams(true);
    f.adapter.gate.allow(3);
    f.lease = Some(request.join().unwrap().unwrap());
    f.verify();
    assert!(f.slot.metrics().stream_wait_ns >= 20_000_000);
}

#[test]
fn cancel_foreground_stream_wait() {
    let mut f = Fixture::new();
    f.set_idle(false);
    let live = f.lease.as_mut().unwrap().location().unwrap();
    f.commit();
    let stop = StopSource::new();
    let mut lease = f.slot.acquire(Some(live), &stop.token()).unwrap();
    f.set_streams(false);
    let adapter = f.adapter.clone();
    let mutation = std::thread::spawn(move || {
        let result = adapter
            .fake
            .guard_rows(lease.execution().unwrap(), TARGET, 0, 5);
        (lease, result)
    });
    assert!(pending(&mutation, MS20));
    stop.request_stop();
    let (lease, result) = mutation.join().unwrap();
    assert!(matches!(result, Err(Error::Cancelled(_))));
    assert!(f.rows().location().is_some());
    assert!(f.rows().pin(&none()).unwrap().location().is_some());
    f.set_streams(true);
    f.adapter.gate.allow(3);
    drop(lease);
    f.verify();
}

#[test]
fn cancel_cold_reassignment() {
    for phase in 0..3 {
        let mut f = Fixture::new();
        f.set_idle(false);
        let live = f.lease.as_mut().unwrap().location().unwrap();
        f.commit();
        let stop = StopSource::new();
        let mut pin = RowPin::default();
        if phase == 0 {
            f.set_streams(false);
        }
        if phase == 2 {
            pin = f.rows().pin(&none()).unwrap();
        }
        let request = f.acquire_async(stop.token());
        if phase == 0 {
            wait_until(|| f.flags.stream_attempts.load(Ordering::SeqCst) >= 3);
        } else {
            f.adapter.gate.wait_for(1);
            if phase == 2 {
                f.adapter.gate.allow(3);
                f.adapter.gate.wait_for(3);
                wait_until(|| f.rows().location().is_none());
            }
        }
        assert!(pending(&request, MS20));
        stop.request_stop();
        if phase == 1 {
            // Submitted work settles even after cancellation. Only this piece
            // finishes; the cancelled acquirer cannot enqueue the others.
            assert!(pending(&request, MS20));
            f.adapter.gate.allow(1);
        }
        assert!(finished_within(&request, Duration::from_secs(1)));
        assert!(request.join().unwrap().is_err());
        assert!(f.rows().is_valid());
        if phase != 2 {
            assert!(f.rows().location().is_some());
        }
        let mut lease = f.slot.acquire(Some(live), &none()).unwrap();
        assert_eq!(lease.location().unwrap(), live);
        assert_eq!(f.adapter.positions(lease.slot().unwrap())[0].valid_rows, 5);
        f.lease = Some(lease);
        drop(pin);
        f.set_streams(true);
        f.adapter.gate.allow(3);
        f.lease = None;
        f.verify();
    }
}

#[test]
fn slot_preference() {
    let mut f = Fixture::new();
    f.set_idle(false);
    f.commit();
    let complete = LeasedSlot::new(
        &f.ledger,
        f.adapter.clone(),
        FakeStream::boxed(),
        SlotId(2),
        None,
    )
    .unwrap();
    let slots = [&*f.slot, &complete];
    let mut chosen = acquire_slot(&slots, &none()).unwrap();
    assert_eq!(chosen.location().unwrap().slot, SlotId(2));
    f.adapter.gate.allow(3);
    let mut fallback = acquire_slot(&slots, &none()).unwrap();
    assert_eq!(fallback.location().unwrap().slot, SlotId(1));
    f.verify();
    drop(fallback);
    drop(chosen);
}

#[test]
fn retained_checkpoints() {
    for mode in 0..3 {
        let mut f = Fixture::new();
        f.set_idle(mode != 0);
        let mut history = ExecutionHistory::cold(
            &f.ledger,
            f.adapter.components(),
            f.adapter.compatibility_identity(),
        )
        .unwrap();
        let mut pools = Vec::new();
        let positions = f
            .adapter
            .positions(f.lease.as_ref().unwrap().slot().unwrap());
        let request = CheckpointRequest {
            tokens: &TOKENS,
            input: InputIdentity::plain(TOKENS.len() as Rows, Vec::new()),
            positions,
            purpose: CheckpointPurpose::Prompt,
            rank: 1,
        };
        let mut foreground = FakeStream::new();
        let (ledger, adapter) = (f.ledger.clone(), f.adapter.clone());
        let lease = f.lease.as_mut().unwrap();
        let checkpoint = history
            .capture(
                &request,
                &mut |r| {
                    let buffer = HostMemory::region(r.bytes);
                    let pool = ledger
                        .reserve(ResourceCategory::BackingFree, r.bytes)?
                        .convert()?;
                    let mut reservation = pool.reserve_backing(r.category)?;
                    pools.push(pool);
                    if r.category == ResourceCategory::PrivateState {
                        let mut copy = adapter.capture_private(
                            lease.execution()?,
                            r.component,
                            &buffer,
                            &mut foreground,
                        )?;
                        assert!(copy.succeeded_after_wait());
                        return Payload::committed(reservation.convert()?, buffer);
                    }
                    Payload::borrowed(lease.borrow(
                        r.component,
                        r.first,
                        r.end,
                        AssignedBacking {
                            reservation,
                            owner: buffer.clone(),
                            bytes: buffer,
                        },
                        None,
                    )?)
                },
                None,
            )
            .unwrap();
        f.commit();
        if mode == 2 {
            f.adapter.gate.wait_for(1);
            f.adapter.gate.allow(1);
            f.adapter.gate.wait_for(2);
            f.set_idle(false);
        }
        f.adapter.gate.allow(100);
        if mode == 1 {
            wait_until(|| f.slot.preservation_complete());
        }
        f.lease = Some(f.slot.acquire(None, &none()).unwrap());
        assert!(checkpoint.is_valid());
        for component in checkpoint.components() {
            for chunk in &component.chunks {
                let pin = chunk.storage().pin_rows(&none()).unwrap();
                let bytes = pin.owner().unwrap().to_vec().unwrap();
                let first = chunk.first() as usize;
                assert_eq!(bytes, token_bytes(&TOKENS[first..first + bytes.len() / 4]));
            }
            if let Some(tail) = &component.tail {
                let pin = tail.pin_rows(&none()).unwrap();
                let bytes = pin.owner().unwrap().to_vec().unwrap();
                assert_eq!(bytes, token_bytes(&TOKENS[4..4 + bytes.len() / 4]));
            }
        }
        let restored = ExecutionHistory::restored(&f.ledger, &checkpoint).unwrap();
        assert_eq!(restored.lineage(), history.lineage());
        drop(checkpoint);
        drop(pools);
    }
}

#[test]
fn persistence_publication_race() {
    let mut f = Fixture::new();
    f.commit();
    f.adapter.gate.wait_for(1);
    let finished = Arc::new(AtomicBool::new(false));
    let (rows, done) = (f.rows().clone(), finished.clone());
    let readers = std::thread::spawn(move || {
        while !done.load(Ordering::SeqCst) {
            let pin = rows.pin_persistence().unwrap();
            let _copy = pin.clone();
            let source = rows.pin(&StopToken::none()).unwrap();
            assert!(source.location().is_some() || source.owner().is_some());
        }
    });
    f.adapter.gate.allow(3);
    wait_until(|| f.slot.preservation_complete());
    finished.store(true, Ordering::SeqCst);
    readers.join().unwrap();
    f.lease = Some(f.slot.acquire(None, &none()).unwrap());
    f.verify();
}

#[test]
fn batched_reassignment() {
    for mode in 0..4 {
        let ledger = ResourceLedger::new(ResourceLimits::new(1 << 20, 1 << 20, 0, 1 << 20));
        {
            let adapter = Arc::new(Gated::new());
            let attempts = Arc::new(AtomicUsize::new(0));
            let counted = attempts.clone();
            let slot = Arc::new(
                LeasedSlot::new(
                    &ledger,
                    adapter.clone(),
                    FakeStream::boxed(),
                    SlotId(1),
                    Some(IdleSpillConfig {
                        piece_bytes: 8,
                        acquire_stream: Arc::new(move || -> Option<Box<dyn Stream>> {
                            if counted.fetch_add(1, Ordering::SeqCst) + 1 == 4 && mode == 3 {
                                return None;
                            }
                            Some(Box::new(FakeStream::delayed()))
                        }),
                        device_idle: Arc::new(|| false),
                        reassignment_batch_size: if mode == 3 { 4 } else { 3 },
                    }),
                )
                .unwrap(),
            );
            let mut lease = slot.acquire(None, &none()).unwrap();
            let tokens: Vec<Token> = (1..=13).collect();
            adapter
                .fake
                .append(lease.execution().unwrap(), &tokens, &tokens)
                .unwrap();
            let mut pools = Vec::new();
            let mut kept = Vec::new();
            let mut first = 0;
            while first < tokens.len() as Rows {
                let end = if first < 8 {
                    first + 2
                } else {
                    tokens.len() as Rows
                };
                kept.push(borrow(&ledger, &mut lease, &mut pools, first, end));
                first = end;
            }
            let live = lease.location().unwrap();
            let reader = kept[0].rows.as_ref().unwrap().pin(&none()).unwrap();
            lease.commit().unwrap();
            if mode == 2 {
                adapter.fake.fail_next_transfer();
            }
            let stop = StopSource::new();
            let replacement = {
                let (slot, token) = (slot.clone(), stop.token());
                std::thread::spawn(move || slot.acquire(None, &token))
            };
            // Every copy is gated. Three submissions before the first
            // completion prove the batch does not settle one range at a time.
            adapter.gate.wait_for(3);
            if mode == 1 {
                stop.request_stop();
            }
            adapter.gate.allow(3);
            if mode == 0 {
                wait_until(|| kept[2].rows.as_ref().unwrap().location().is_none());
                // Publication of other rows cannot wait behind this pin.
                assert!(pending(&replacement, MS20));
            }
            drop(reader);
            adapter.gate.allow(100);
            let mut lease = if mode == 1 || mode == 2 {
                assert!(replacement.join().unwrap().is_err());
                let mut lease = slot.acquire(Some(live), &none()).unwrap();
                let view = adapter
                    .fake
                    .borrow_rows_view(lease.slot().unwrap(), TARGET, 0, tokens.len() as Rows)
                    .unwrap();
                assert_eq!(view.to_vec().unwrap(), token_bytes(&tokens));
                lease.execution().unwrap();
                lease.commit().unwrap();
                slot.acquire(None, &none()).unwrap()
            } else {
                replacement.join().unwrap().unwrap()
            };
            lease.execution().unwrap();
            for k in &kept {
                let rows = k.rows.as_ref().unwrap();
                assert!(rows.is_valid() && rows.location().is_none());
                assert_eq!(
                    k.buffer.to_vec().unwrap(),
                    token_bytes(&tokens[k.first as usize..k.end as usize])
                );
            }
            assert_eq!(slot.metrics().idle_bytes, 0);
            slot.stop_idle_spill();
            drop(lease);
            drop(kept);
            drop(pools);
            drop(slot);
        }
        assert_eq!(ledger.snapshot().total_bytes, 0);
    }
}
