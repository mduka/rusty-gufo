//! Port of `tests/cache/slot_test.cpp`.
//!
//! The C++ tests keep a `Slot&` while another thread mutates it; here the
//! mutating thread owns the lease and the observer reads through
//! [`FakeSlotReader`]. `missed_guard` is a death test in C++ (a forked child
//! aborts on the debug assertion); here it expects the debug panic.
#![allow(clippy::unwrap_used)]
// Assignments that only drop the previous handle mirror C++ resets
// (`handle = {}`), whose release order the tests check.
#![allow(unused_assignments)]

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Barrier, mpsc};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use gufo_cache::prefix_index::{ComponentAvailability, PrefixIndex, PrefixQuery};
use gufo_cache::testing::{DRAFT, FakeAdapter, FakeSlot, FakeStream, RECURRENT, TARGET};
use gufo_cache::{
    Adapter, AssignedBacking, Checkpoint, CheckpointPurpose, CheckpointRequest, ChunkReference,
    ComponentId, Error, ExecutionHistory, HostMemory, InputIdentity, LeasedSlot, LedgerStep,
    Payload, PayloadRequest, ResourceCategory, ResourceCharge, ResourceLedger, ResourceLimits,
    Rows, SlotId, SlotLease, StopSource, StopToken, Stream, Token, TransferResult,
};

const LIMITS: ResourceLimits = ResourceLimits::new(1 << 20, 1 << 20, 1 << 20, 1 << 20);
const MS20: Duration = Duration::from_millis(20);

struct Fixture {
    lease: Option<SlotLease<FakeAdapter>>,
    slots: Option<LeasedSlot<FakeAdapter>>,
    pools: Vec<ResourceCharge>,
    stream: FakeStream,
    adapter: Arc<FakeAdapter>,
    tokens: Vec<Token>,
    ledger: ResourceLedger,
}

impl Fixture {
    fn new() -> Self {
        let ledger = ResourceLedger::new(LIMITS);
        let adapter = Arc::new(FakeAdapter::new(4));
        // The slot preserves on the fixture's own delayed FIFO.
        let stream = FakeStream::delayed();
        let slots = LeasedSlot::new(
            &ledger,
            adapter.clone(),
            Box::new(stream.share()),
            SlotId(1),
            None,
        )
        .expect("slot");
        let mut lease = slots.acquire(None, &StopToken::none()).expect("lease");
        let tokens = vec![1, 2, 3, 4, 5];
        adapter
            .append(lease.execution().expect("execution"), &tokens, &tokens)
            .expect("append");
        Self {
            lease: Some(lease),
            slots: Some(slots),
            pools: Vec::new(),
            stream,
            adapter,
            tokens,
            ledger,
        }
    }

    fn lease(&mut self) -> &mut SlotLease<FakeAdapter> {
        self.lease.as_mut().expect("lease")
    }

    fn execution(&mut self) -> &mut FakeSlot {
        self.lease().execution().expect("execution")
    }

    fn slot(&self) -> &FakeSlot {
        self.lease.as_ref().expect("lease").slot().expect("slot")
    }

    fn save(&mut self, r: &PayloadRequest) -> gufo_cache::Result<Payload> {
        let pool = self
            .ledger
            .reserve(ResourceCategory::BackingFree, r.bytes)?
            .convert()?;
        let mut reservation = pool.reserve_backing(r.category)?;
        self.pools.push(pool);
        let buffer = HostMemory::region(r.bytes);
        if r.category == ResourceCategory::PrivateState {
            let lease = self.lease.as_mut().expect("lease");
            let mut copy = self.adapter.capture_private(
                lease.execution()?,
                r.component,
                &buffer,
                &mut self.stream,
            )?;
            assert!(copy.succeeded_after_wait());
            return Payload::committed(reservation.convert()?, buffer);
        }
        let rows = self.lease().borrow(
            r.component,
            r.first,
            r.end,
            AssignedBacking {
                reservation,
                owner: buffer.clone(),
                bytes: buffer,
            },
            None,
        )?;
        Payload::borrowed(rows)
    }

    fn capture(&mut self, history: &mut ExecutionHistory) -> Arc<Checkpoint> {
        let tokens = self.tokens.clone();
        let adapter = self.adapter.clone();
        let positions = adapter.positions(self.slot());
        let request = CheckpointRequest {
            tokens: &tokens,
            input: InputIdentity::plain(tokens.len() as Rows, Vec::new()),
            positions,
            purpose: CheckpointPurpose::Prompt,
            rank: 1,
        };
        history
            .capture(&request, &mut |r| self.save(r), None)
            .expect("capture")
    }

    fn history(&self) -> ExecutionHistory {
        ExecutionHistory::cold(
            &self.ledger,
            self.adapter.components(),
            self.adapter.compatibility_identity(),
        )
        .expect("history")
    }

    fn read(
        &mut self,
        payload: &Payload,
        component: ComponentId,
        first: Rows,
        end: Rows,
    ) -> Vec<u8> {
        let pin = payload.pin_rows(&StopToken::none()).expect("pin");
        if let Some(owner) = pin.owner() {
            return owner.to_vec().expect("host bytes");
        }
        let bytes = HostMemory::region(payload.bytes());
        let lease = self.lease.as_mut().expect("lease");
        let mut copy = self
            .adapter
            .copy_rows_out(
                lease.slot().expect("slot"),
                component,
                first,
                end,
                &bytes,
                &mut self.stream,
            )
            .expect("copy");
        assert!(copy.succeeded_after_wait());
        bytes.to_vec().expect("host bytes")
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        self.lease = None;
        self.slots = None;
        self.pools.clear();
        if !std::thread::panicking() {
            assert_eq!(self.ledger.snapshot().total_bytes, 0);
        }
    }
}

fn running<T>(handle: &JoinHandle<T>, wait: Duration) -> bool {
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

#[test]
fn observed_rows() {
    let mut fixture = Fixture::new();
    let adapter = fixture.adapter.clone();
    let view = adapter
        .borrow_rows_view(fixture.slot(), TARGET, 0, 4)
        .expect("view");
    let rows = fixture
        .lease()
        .observe(TARGET, 0, 4, view)
        .expect("observe");
    assert!(rows.is_valid() && !rows.has_backing());
    let _persistence = rows.pin_persistence().expect("empty pin");
    assert_eq!(fixture.ledger.snapshot().persistence_pinned_bytes, 0);
    assert!(Payload::borrowed(rows.clone()).is_err());
    let pin = rows.pin(&StopToken::none()).expect("pin");
    assert_eq!(
        pin.bytes().expect("bytes").len(),
        4 * std::mem::size_of::<Token>()
    );
    let mut lease = fixture.lease.take().expect("lease");
    let mutate = std::thread::spawn(move || {
        adapter
            .guard_rows(lease.execution().expect("execution"), TARGET, 0, 4)
            .expect("guard");
        lease
    });
    let deadline = Instant::now() + Duration::from_secs(2);
    while rows.is_valid() && Instant::now() < deadline {
        std::thread::yield_now();
    }
    assert!(!rows.is_valid());
    assert!(!mutate.is_finished());
    // Optional jobs fail at their next row read.
    let _ = rows.pin_persistence().expect("empty pin");
    assert!(rows.pin(&StopToken::none()).is_err());
    drop(pin);
    assert!(finished_within(&mutate, Duration::from_secs(2)));
    fixture.lease = Some(mutate.join().expect("mutate"));
    assert_eq!(
        fixture
            .ledger
            .snapshot()
            .category(ResourceCategory::BackingFree),
        0
    );
}

/// Prefill/decode share append; rewind and speculative rollback share the
/// exact-shorter restore protocol. Reset, reassignment and destruction use
/// the release guard. Every path compares actual retained bytes.
#[test]
fn paths() {
    for path in 0..7 {
        let mut f = Fixture::new();
        let mut history = f.history();
        let checkpoint = f.capture(&mut history);
        let chunk = &checkpoint.components()[0].chunks[0];
        let expected = f.read(chunk.storage(), TARGET, 0, 4);
        let tail = checkpoint.components()[0].tail.as_ref().expect("tail");
        let expected_tail = f.read(tail, TARGET, 4, 5);
        let old = f.lease().location().expect("location");
        if path < 2 {
            let adapter = f.adapter.clone();
            adapter.append(f.execution(), &[9], &[9]).expect("append");
        } else if path < 4 {
            let adapter = f.adapter.clone();
            let mut positions = adapter.positions(f.slot());
            for p in &mut positions {
                p.valid_rows = 2;
            }
            adapter
                .begin_restore(f.execution(), &positions)
                .expect("restore");
            // Abandon this deliberately incomplete restore; dropping the
            // lease resets.
            f.lease = None;
        } else if path == 4 {
            f.lease().reset().expect("reset");
            assert!(f.lease().location().expect("location").generation > old.generation);
        } else if path == 5 {
            f.lease.take().expect("lease").commit().expect("commit");
            f.lease = Some(
                f.slots
                    .as_ref()
                    .expect("slots")
                    .acquire(None, &StopToken::none())
                    .expect("lease"),
            );
            assert!(f.lease().location().expect("location").generation > old.generation);
        } else {
            f.lease = None;
        }
        assert!(checkpoint.is_valid());
        assert!(chunk.storage().borrowed_from().is_none(), "path {path}");
        assert_eq!(f.read(chunk.storage(), TARGET, 0, 4), expected);
        assert_eq!(f.read(tail, TARGET, 4, 5), expected_tail);
    }
}

#[test]
fn failures() {
    for fault in 0..3 {
        let mut f = Fixture::new();
        let mut history = f.history();
        let checkpoint = f.capture(&mut history);
        let adapter = f.adapter.clone();
        let positions = adapter.positions(f.slot());
        let chunk = &checkpoint.components()[0].chunks[0];
        let bytes = f.read(chunk.storage(), TARGET, 0, 4);
        match fault {
            0 => adapter.fail_next_allocation(),
            1 => adapter.fail_next_transfer(),
            _ => f.ledger.fail_after(LedgerStep::Convert, 0).expect("fault"),
        }
        let result = if fault == 0 {
            adapter.begin_restore(f.execution(), &positions)
        } else {
            adapter.append(f.execution(), &[9], &[9])
        };
        assert!(result.is_err());
        assert!(checkpoint.is_valid());
        assert_eq!(adapter.positions(f.slot()), positions);
        assert_eq!(f.read(chunk.storage(), TARGET, 0, 4), bytes);
        f.ledger.clear_faults();
    }
}

#[test]
fn every_preservation_conversion() {
    for failed in 0..4 {
        let mut f = Fixture::new();
        let mut history = f.history();
        let checkpoint = f.capture(&mut history);
        let adapter = f.adapter.clone();
        let positions = adapter.positions(f.slot());
        let target = f.read(checkpoint.components()[0].chunks[0].storage(), TARGET, 0, 4);
        let draft = f.read(checkpoint.components()[1].chunks[0].storage(), DRAFT, 0, 4);
        f.ledger
            .fail_after(LedgerStep::Convert, failed)
            .expect("fault");
        assert!(adapter.append(f.execution(), &[9], &[9]).is_err());
        assert!(checkpoint.is_valid());
        assert_eq!(adapter.positions(f.slot()), positions);
        assert_eq!(
            f.read(checkpoint.components()[0].chunks[0].storage(), TARGET, 0, 4),
            target
        );
        assert_eq!(
            f.read(checkpoint.components()[1].chunks[0].storage(), DRAFT, 0, 4),
            draft
        );
    }
}

#[test]
fn chunk_pins_block_mutation() {
    let mut f = Fixture::new();
    let mut history = f.history();
    let checkpoint = f.capture(&mut history);
    let mut reader = checkpoint.components()[0].chunks[0]
        .pin_reader()
        .expect("reader");
    let mut persistence = checkpoint.components()[0].chunks[0]
        .pin_persistence()
        .expect("persistence");
    let adapter = f.adapter.clone();
    let mut lease = f.lease.take().expect("lease");
    let worker = std::thread::spawn(move || {
        adapter
            .guard_rows(lease.execution().expect("execution"), TARGET, 0, 1)
            .expect("guard");
        lease
    });
    while checkpoint.components()[0].chunks[0]
        .storage()
        .borrowed_from()
        .is_some()
    {
        std::thread::yield_now();
    }
    // Copying existing pins during mutation must not wait on its own readers.
    let mut reader_copy = reader.clone();
    let mut persistence_copy = persistence.clone();
    assert!(running(&worker, MS20));
    {
        let _moved = reader;
        let _moved_persistence = persistence;
    }
    assert!(running(&worker, MS20));
    reader_copy = ChunkReference::from(&checkpoint.components()[1].chunks[0]);
    persistence_copy = ChunkReference::from(&checkpoint.components()[1].chunks[0]);
    f.lease = Some(worker.join().expect("worker"));
    assert!(checkpoint.is_valid());
    reader = reader_copy;
    persistence = persistence_copy;
    drop((reader, persistence));
}

#[test]
fn concurrent_persistence_admission() {
    for _ in 0..20 {
        let mut f = Fixture::new();
        let mut history = f.history();
        let checkpoint = f.capture(&mut history);
        let ready = Arc::new(Barrier::new(5));
        let workers: Vec<_> = (0..4)
            .map(|_| {
                let (checkpoint, ready) = (checkpoint.clone(), ready.clone());
                std::thread::spawn(move || {
                    let chunk = &checkpoint.components()[0].chunks[0];
                    ready.wait();
                    for _ in 0..100 {
                        let pin = chunk.pin_persistence().expect("pin");
                        let _copy = pin.clone();
                    }
                })
            })
            .collect();
        ready.wait();
        let adapter = f.adapter.clone();
        adapter
            .guard_rows(f.execution(), TARGET, 0, 4)
            .expect("guard");
        for worker in workers {
            worker.join().expect("worker");
        }
        assert!(checkpoint.is_valid());
        assert!(
            checkpoint.components()[0].chunks[0]
                .storage()
                .borrowed_from()
                .is_none()
        );
        assert_eq!(f.ledger.snapshot().persistence_pinned_bytes, 0);
    }
}

#[test]
fn retirement() {
    let mut f = Fixture::new();
    let mut history = f.history();
    let checkpoint = f.capture(&mut history);
    let mut index = PrefixIndex::new(&f.ledger).expect("index");
    index
        .register(
            f.adapter.compatibility_identity(),
            f.adapter.components(),
            None,
        )
        .expect("register");
    let available = |id| ComponentAvailability {
        id,
        resident: true,
        durable: false,
    };
    index
        .insert_checkpoint(
            checkpoint.clone(),
            vec![available(TARGET), available(DRAFT), available(RECURRENT)],
            0,
        )
        .expect("insert");
    f.adapter.fail_next_transfer();
    f.lease().reset().expect("reset");
    assert!(!checkpoint.is_valid());
    assert!(ExecutionHistory::restored(&f.ledger, &checkpoint).is_err());
    let query = PrefixQuery {
        compatibility: f.adapter.compatibility_identity(),
        tokens: &f.tokens,
        input: InputIdentity::plain(f.tokens.len() as Rows, Vec::new()),
        stable_prefix_tokens: 0,
        reuse: true,
    };
    assert!(index.lookup(&query).expect("lookup").selected.is_none());
    assert_eq!(index.cached_prefix_tokens(&query).expect("cached"), 0);
    assert!(
        checkpoint.components()[0].chunks[0]
            .storage()
            .pin_rows(&StopToken::none())
            .is_err()
    );
}

#[test]
fn pins_and_cancellation() {
    for cancel in [false, true] {
        let mut f = Fixture::new();
        let mut history = f.history();
        let checkpoint = f.capture(&mut history);
        let live = f.lease().location().expect("location");
        f.lease.take().expect("lease").commit().expect("commit");
        let stop = StopSource::new();
        let mut lease = f
            .slots
            .as_ref()
            .expect("slots")
            .acquire(Some(live), &stop.token())
            .expect("live lease");
        let mut pin = Some(
            checkpoint.components()[0].chunks[0]
                .storage()
                .pin_rows(&StopToken::none())
                .expect("pin"),
        );
        let source_slot = lease.slot().expect("slot").reader();
        let adapter = f.adapter.clone();
        let (started_tx, started) = mpsc::channel();
        let worker = std::thread::spawn(move || {
            started_tx.send(()).expect("started");
            let result = adapter.append(lease.execution().expect("execution"), &[9], &[9]);
            (lease, result)
        });
        started.recv().expect("started");
        assert!(running(&worker, MS20));
        // New pins no longer keep a source reader alive after preservation.
        while checkpoint.components()[0].chunks[0]
            .storage()
            .borrowed_from()
            .is_some()
        {
            std::thread::yield_now();
        }
        let backing_pin = checkpoint.components()[0].chunks[0]
            .storage()
            .pin_rows(&StopToken::none())
            .expect("backing pin");
        assert!(backing_pin.owner().is_some());
        // A slow restore can still read its pinned source on another stream
        // after the guard has copied backing. Overwrite waits through
        // completion.
        let mut restore_stream = FakeStream::delayed();
        let source_bytes = HostMemory::region(4 * std::mem::size_of::<Token>());
        let mut restore_read = f
            .adapter
            .copy_rows_out_shared(
                &source_slot,
                TARGET,
                0,
                4,
                &source_bytes,
                &mut restore_stream,
            )
            .expect("restore read");
        assert!(!restore_read.ready());
        assert!(running(&worker, MS20));
        assert_eq!(restore_read.wait(), TransferResult::Succeeded);
        assert_eq!(
            source_bytes.to_vec().expect("bytes"),
            backing_pin.owner().expect("owner").to_vec().expect("bytes")
        );
        if cancel {
            stop.request_stop();
            assert!(finished_within(&worker, Duration::from_secs(1)));
            let (lease, result) = worker.join().expect("worker");
            assert!(result.is_err());
            let release = std::thread::spawn(move || drop(lease));
            assert!(running(&release, MS20));
            pin = None;
            release.join().expect("release");
        } else {
            pin = None;
            let (lease, result) = worker.join().expect("worker");
            result.expect("append");
            f.lease = Some(lease);
        }
        drop(pin);
        assert!(checkpoint.is_valid());
    }
}

#[test]
fn leases() {
    let ledger = ResourceLedger::new(LIMITS);
    {
        let adapter = Arc::new(FakeAdapter::new(4));
        let slot = Arc::new(
            LeasedSlot::new(&ledger, adapter, FakeStream::boxed(), SlotId(1), None).expect("slot"),
        );
        let none = StopToken::none();
        let mut lease = slot.acquire(None, &none).expect("lease");
        let live = lease.location().expect("location");
        assert!(matches!(slot.acquire(None, &none), Err(Error::Busy)));
        lease.commit().expect("commit");
        let mut lease = slot.acquire(Some(live), &none).expect("live");
        lease.reset().expect("reset");
        let reset = lease.location().expect("location");
        assert!(reset.generation > live.generation);
        lease.commit().expect("commit");
        assert!(slot.acquire(Some(live), &none).is_err());
        let next = slot.acquire(Some(reset), &none).expect("reset frontier");
        // An uncommitted lease invalidates live reuse.
        drop(next);
        assert!(slot.acquire(Some(reset), &none).is_err());
        let stop = StopSource::new();
        stop.request_stop();
        assert!(slot.acquire(None, &stop.token()).is_err());
        let acquired = Arc::new(AtomicUsize::new(0));
        let threads: Vec<_> = (0..8)
            .map(|_| {
                let (slot, acquired) = (slot.clone(), acquired.clone());
                std::thread::spawn(move || {
                    for _ in 0..200 {
                        match slot.acquire(None, &StopToken::none()) {
                            Ok(lease) => {
                                acquired.fetch_add(1, Ordering::SeqCst);
                                lease.commit().expect("commit");
                            }
                            Err(Error::Busy) => {}
                            Err(error) => panic!("{error:?}"),
                        }
                    }
                })
            })
            .collect();
        for thread in threads {
            thread.join().expect("thread");
        }
        assert!(acquired.load(Ordering::SeqCst) > 0);
    }
    assert_eq!(ledger.snapshot().total_bytes, 0);
}

#[test]
fn restore_and_continue() {
    let mut f = Fixture::new();
    let mut history = f.history();
    let checkpoint = f.capture(&mut history);
    let mut stream = FakeStream::new();
    let destination = LeasedSlot::new(
        &f.ledger,
        f.adapter.clone(),
        FakeStream::boxed(),
        SlotId(2),
        None,
    )
    .expect("slot");
    let mut restored = destination
        .acquire(None, &StopToken::none())
        .expect("lease");
    let positions: Vec<_> = checkpoint.components().iter().map(|c| c.position).collect();
    let adapter = f.adapter.clone();
    adapter
        .begin_restore(restored.execution().expect("execution"), &positions)
        .expect("restore");
    for c in checkpoint.components() {
        let mut load = |f: &mut Fixture, payload: &Payload, first: Rows, end: Rows| {
            let bytes = f.read(payload, c.descriptor.id, first, end);
            let region = HostMemory::from_vec(
                bytes[..(end - first) as usize * c.descriptor.row_bytes].to_vec(),
            );
            let mut copy = adapter
                .copy_rows_in(
                    restored.execution().expect("execution"),
                    c.descriptor.id,
                    first,
                    end,
                    &gufo_cache::Region::new(region),
                    &mut stream,
                )
                .expect("copy in");
            assert!(copy.succeeded_after_wait());
        };
        for chunk in &c.chunks {
            load(&mut f, chunk.storage(), chunk.first(), chunk.end());
        }
        if let Some(tail) = &c.tail {
            let end = c.position.valid_rows;
            load(&mut f, tail, end - end % c.descriptor.rows_per_chunk, end);
        }
        if let Some(private) = &c.private_state {
            let pin = private.pin_rows(&StopToken::none()).expect("pin");
            let buffer = pin.owner().expect("owner").clone();
            let mut copy = adapter
                .load_private(
                    restored.execution().expect("execution"),
                    c.descriptor.id,
                    &buffer,
                    &mut stream,
                )
                .expect("load");
            assert!(copy.succeeded_after_wait());
        }
    }
    assert!(
        adapter
            .validate(restored.execution().expect("execution"), &positions)
            .expect("validate")
    );
    assert_eq!(
        adapter.recurrent_hash(restored.slot().expect("slot")),
        adapter.recurrent_hash(f.slot())
    );
    let continuation = ExecutionHistory::restored(&f.ledger, &checkpoint).expect("restored");
    assert_eq!(continuation.lineage(), history.lineage());
    adapter
        .append(restored.execution().expect("execution"), &[7, 8], &[7, 8])
        .expect("append");
    adapter
        .append(f.execution(), &[7, 8], &[7, 8])
        .expect("append");
    assert_eq!(
        adapter.recurrent_hash(restored.slot().expect("slot")),
        adapter.recurrent_hash(f.slot())
    );
}

#[test]
fn cancellation_steps() {
    for phase in 0..3 {
        let mut f = Fixture::new();
        let mut history = f.history();
        let checkpoint = f.capture(&mut history);
        let live = f.lease().location().expect("location");
        f.lease.take().expect("lease").commit().expect("commit");
        let stop = StopSource::new();
        f.lease = Some(
            f.slots
                .as_ref()
                .expect("slots")
                .acquire(Some(live), &stop.token())
                .expect("lease"),
        );
        let adapter = f.adapter.clone();
        let original = adapter.positions(f.slot());
        let mut cancellation = None;
        {
            let lease = f.lease.as_mut().expect("lease");
            let source = lease.execution().expect("execution");
            if phase == 0 {
                stop.request_stop();
            }
            if phase == 1 {
                let stop = stop.clone();
                cancellation = Some(
                    f.stream
                        .submit(move || {
                            stop.request_stop();
                            TransferResult::Succeeded
                        })
                        .expect("submit"),
                );
            }
            if phase == 2 {
                stop.request_stop();
            }
            assert!(adapter.append(source, &[9], &[9]).is_err());
            assert_eq!(adapter.positions(source), original);
        }
        if phase == 2 {
            let charge = f
                .ledger
                .reserve(ResourceCategory::BackingFree, 16)
                .expect("reserve")
                .convert()
                .expect("convert");
            let buffer = HostMemory::region(16);
            let reservation = charge
                .reserve_backing(ResourceCategory::BackingAssigned)
                .expect("assign");
            let borrowed = f.lease().borrow(
                TARGET,
                0,
                4,
                AssignedBacking {
                    reservation,
                    owner: buffer.clone(),
                    bytes: buffer,
                },
                None,
            );
            assert!(borrowed.is_err());
            assert_eq!(
                charge.info().expect("info").category,
                ResourceCategory::BackingFree
            );
        }
        drop(cancellation);
        assert!(checkpoint.is_valid());
        f.lease = None;
        assert!(checkpoint.is_valid());
    }
}

#[test]
fn teardown_and_cancelled_admission() {
    let ledger = ResourceLedger::new(LIMITS);
    {
        let adapter = Arc::new(FakeAdapter::new(4));
        let slot = LeasedSlot::new(
            &ledger,
            adapter.clone(),
            FakeStream::boxed(),
            SlotId(1),
            None,
        )
        .expect("slot");
        let mut lease = slot.acquire(None, &StopToken::none()).expect("lease");
        let tokens = [1, 2, 3, 4];
        adapter
            .append(lease.execution().expect("execution"), &tokens, &tokens)
            .expect("append");
        let pool = ledger
            .reserve(ResourceCategory::BackingFree, 16)
            .expect("reserve")
            .convert()
            .expect("convert");
        let buffer = HostMemory::region(16);
        ledger.fail_after(LedgerStep::Reserve, 0).expect("fault");
        assert!(
            pool.reserve_backing(ResourceCategory::BackingAssigned)
                .is_err()
        );
        assert_eq!(
            pool.info().expect("info").category,
            ResourceCategory::BackingFree
        );
        let rows = lease
            .borrow(
                TARGET,
                0,
                4,
                AssignedBacking {
                    reservation: pool
                        .reserve_backing(ResourceCategory::BackingAssigned)
                        .expect("assign"),
                    owner: buffer.clone(),
                    bytes: buffer,
                },
                None,
            )
            .expect("borrow");
        // The exclusive lease keeps the slot and its guard alive.
        drop(slot);
        // Final destruction preserves retained rows.
        drop(lease);
        assert!(rows.is_valid());
        assert!(rows.location().is_none());
        assert!(rows.pin(&StopToken::none()).expect("pin").owner().is_some());
    }
    assert_eq!(ledger.snapshot().total_bytes, 0);
}

#[test]
fn concurrent_validity_during_teardown() {
    for backed in [false, true] {
        for _ in 0..20 {
            let mut f = Fixture::new();
            let adapter = f.adapter.clone();
            let source = adapter
                .borrow_rows_view(f.slot(), TARGET, 0, 4)
                .expect("view");
            let expected = source.to_vec().expect("bytes");
            let buffer = HostMemory::region(source.len());
            let pool = f
                .ledger
                .reserve(ResourceCategory::BackingFree, source.len())
                .expect("reserve")
                .convert()
                .expect("convert");
            let rows = if backed {
                let reservation = pool
                    .reserve_backing(ResourceCategory::BackingAssigned)
                    .expect("assign");
                f.lease()
                    .borrow(
                        TARGET,
                        0,
                        4,
                        AssignedBacking {
                            reservation,
                            owner: buffer.clone(),
                            bytes: buffer,
                        },
                        Some(source),
                    )
                    .expect("borrow")
            } else {
                f.lease().observe(TARGET, 0, 4, source).expect("observe")
            };
            let ready = Arc::new(Barrier::new(5));
            let finished = Arc::new(AtomicBool::new(false));
            let readers: Vec<_> = (0..4)
                .map(|_| {
                    let (rows, ready, finished) = (rows.clone(), ready.clone(), finished.clone());
                    std::thread::spawn(move || {
                        assert!(rows.is_valid());
                        ready.wait();
                        while !finished.load(Ordering::SeqCst) {
                            let valid = rows.is_valid();
                            if backed {
                                assert!(valid);
                            }
                        }
                        for _ in 0..100 {
                            assert_eq!(rows.is_valid(), backed);
                        }
                    })
                })
                .collect();
            ready.wait();
            // Completed backing stays valid across later source generations;
            // unbacked observations retire on the first reset.
            for _ in 0..8 {
                f.lease().reset().expect("reset");
                adapter
                    .append(f.execution(), &[9, 8, 7, 6], &[9, 8, 7, 6])
                    .expect("append");
            }
            f.slots = None;
            f.lease = None;
            finished.store(true, Ordering::SeqCst);
            for reader in readers {
                reader.join().expect("reader");
            }
            if backed {
                let pin = rows.pin(&StopToken::none()).expect("pin");
                assert!(pin.owner().is_some() && pin.location().is_none());
                assert_eq!(
                    pin.bytes().expect("bytes").to_vec().expect("bytes"),
                    expected
                );
            } else {
                assert!(rows.pin(&StopToken::none()).is_err());
            }
            drop(rows);
            drop(pool);
        }
    }
}

/// An adapter that resets its generation while omitting preservation. Debug
/// builds catch the overwrite at the next read (C++ aborts in a forked
/// child).
#[test]
#[cfg(debug_assertions)]
#[should_panic(expected = "adapter overwrote borrowed rows without a guard")]
fn missed_guard() {
    let ledger = ResourceLedger::new(LIMITS);
    let adapter = Arc::new(FakeAdapter::new(4));
    let slot = LeasedSlot::new(
        &ledger,
        adapter.clone(),
        FakeStream::boxed(),
        SlotId(1),
        None,
    )
    .expect("slot");
    let mut lease = slot.acquire(None, &StopToken::none()).expect("lease");
    let tokens = [1, 2, 3, 4];
    adapter
        .append(lease.execution().expect("execution"), &tokens, &tokens)
        .expect("append");
    let pool = ledger
        .reserve(ResourceCategory::BackingFree, 16)
        .expect("reserve")
        .convert()
        .expect("convert");
    let buffer = HostMemory::region(16);
    let rows = lease
        .borrow(
            TARGET,
            0,
            4,
            AssignedBacking {
                reservation: pool
                    .reserve_backing(ResourceCategory::BackingAssigned)
                    .expect("assign"),
                owner: buffer.clone(),
                bytes: buffer,
            },
            None,
        )
        .expect("borrow");
    assert!(rows.is_valid());
    adapter.reset_without_guard(lease.slot().expect("slot"));
    assert!(!rows.is_valid());
    let _ = rows.pin(&StopToken::none());
}

/// The stream trait object a slot uses can be a shared FIFO handle.
#[test]
fn shared_fifo_handles() {
    let stream = FakeStream::delayed();
    let mut shared: Box<dyn Stream> = Box::new(stream.share());
    let flag = Arc::new(AtomicBool::new(false));
    let set = flag.clone();
    let mut handle = stream.share();
    let mut completion = handle
        .submit(move || {
            set.store(true, Ordering::SeqCst);
            TransferResult::Succeeded
        })
        .expect("submit");
    assert!(!completion.ready());
    assert_eq!(shared.synchronize(), TransferResult::Succeeded);
    assert!(flag.load(Ordering::SeqCst));
    assert_eq!(completion.wait(), TransferResult::Succeeded);
}
