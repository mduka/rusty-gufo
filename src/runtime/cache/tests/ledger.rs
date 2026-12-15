//! Port of `tests/cache/ledger_test.cpp`.
#![allow(clippy::unwrap_used)]
// Assignments that only drop the previous handle mirror C++ resets
// (`handle = {}`), whose release order the tests check.
#![allow(unused_assignments)]

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Barrier};

use gufo_cache::ledger::RESOURCE_CATEGORY_COUNT;
use gufo_cache::{
    Error, LedgerStep, PersistencePin, ResourceCategory, ResourceCharge, ResourceLedger,
    ResourceLimits, ResourceReservation,
};

const FREE: ResourceCategory = ResourceCategory::BackingFree;
const SPILL: ResourceCategory = ResourceCategory::BackingAssigned;
const CHUNK: ResourceCategory = ResourceCategory::BackingMaterialized;
const PRIVATE: ResourceCategory = ResourceCategory::PrivateState;
const TAIL: ResourceCategory = ResourceCategory::PrivateTail;
const METADATA: ResourceCategory = ResourceCategory::Metadata;
const STAGING: ResourceCategory = ResourceCategory::TransferStaging;

fn limits(total: usize, ram: usize, staging: usize, pinned: usize) -> ResourceLimits {
    ResourceLimits::new(total, ram, staging, pinned)
}

/// C++ `catch (const std::bad_alloc&)`: allocation failure or exhaustion.
fn alloc<T>(result: gufo_cache::Result<T>) {
    match result {
        Err(error) => assert!(error.is_alloc(), "expected bad_alloc, got {error:?}"),
        Ok(_) => panic!("expected bad_alloc"),
    }
}

/// C++ `ResourceExhausted`.
fn exhausted<T>(result: gufo_cache::Result<T>) {
    match result {
        Err(error) => assert!(error.is_exhausted(), "expected exhaustion, got {error:?}"),
        Ok(_) => panic!("expected exhaustion"),
    }
}

/// C++ `std::logic_error`, which `std::invalid_argument` derives from.
fn logic<T>(result: gufo_cache::Result<T>) {
    match result {
        Err(Error::Logic(_) | Error::InvalidArgument(_)) => {}
        Err(error) => panic!("expected logic_error, got {error:?}"),
        Ok(_) => panic!("expected logic_error"),
    }
}

fn invalid<T>(result: gufo_cache::Result<T>) {
    match result {
        Err(Error::InvalidArgument(_)) => {}
        Err(error) => panic!("expected invalid_argument, got {error:?}"),
        Ok(_) => panic!("expected invalid_argument"),
    }
}

fn empty(ledger: &ResourceLedger) {
    let snapshot = ledger.snapshot();
    assert_eq!(snapshot.total_bytes, 0);
    assert_eq!(snapshot.ram_bytes, 0);
    assert_eq!(snapshot.persistence_pinned_bytes, 0);
    assert!(snapshot.bytes.iter().all(|&bytes| bytes == 0));
    assert!(snapshot.reserved_bytes.iter().all(|&bytes| bytes == 0));
}

fn charge(ledger: &ResourceLedger, category: ResourceCategory, bytes: usize) -> ResourceCharge {
    ledger.reserve(category, bytes).expect("reserve").convert().expect("convert")
}

#[test]
fn backing_and_pins() {
    let ledger = ResourceLedger::new(limits(128, 128, 32, 64));
    let mut reservation = ledger.reserve(FREE, 64).unwrap();
    assert_eq!(ledger.snapshot().reserved_bytes[FREE.index()], 64);
    // The caller has committed physical pages.
    let mut pool = reservation.convert().unwrap();
    // Borrower admission, whole pool block.
    let mut spill = pool.reserve_backing(SPILL).unwrap();
    assert_eq!(ledger.snapshot().bytes[FREE.index()], 0);
    assert_eq!(ledger.snapshot().bytes[SPILL.index()], 64);
    alloc(pool.reserve_backing(SPILL));
    // The caller has completed preservation.
    let mut chunk = spill.convert().unwrap();
    let mut child = chunk.clone();
    let mut pin = chunk.pin_persistence().unwrap();
    let mut second_pin = child.pin_persistence().unwrap();
    let mut job_reference = pin.clone();
    assert_eq!(ledger.snapshot().persistence_pinned_bytes, 64);
    assert_eq!(ledger.snapshot().total_bytes, 64);
    chunk = ResourceCharge::default();
    child = ResourceCharge::default();
    pool = ResourceCharge::default();
    pin = PersistencePin::default();
    second_pin = PersistencePin::default();
    assert_eq!(ledger.snapshot().bytes[CHUNK.index()], 64);
    job_reference = PersistencePin::default();
    empty(&ledger);
    assert_eq!(ledger.snapshot().peak_total_bytes, 64);
    let _ = (chunk, child, pool, pin, second_pin, job_reference);

    let mut block = charge(&ledger, FREE, 64);
    {
        let _cancelled = block.reserve_backing(SPILL).unwrap();
    }
    assert_eq!(ledger.snapshot().bytes[FREE.index()], 64);
    {
        let _materialized = block.reserve_backing(SPILL).unwrap().convert().unwrap();
    }
    assert_eq!(ledger.snapshot().bytes[FREE.index()], 64);
    logic(block.pin_persistence());
    block = ResourceCharge::default();
    empty(&ledger);

    block = charge(&ledger, FREE, 64);
    let mut borrowed = block.reserve_backing(SPILL).unwrap();
    let mut queued = borrowed.pin_persistence().unwrap();
    assert_eq!(ledger.snapshot().persistence_pinned_bytes, 64);
    borrowed = ResourceReservation::default();
    assert_eq!(ledger.snapshot().bytes[SPILL.index()], 64);
    alloc(block.reserve_backing(SPILL));
    queued = PersistencePin::default();
    assert_eq!(ledger.snapshot().bytes[FREE.index()], 64);
    borrowed = block.reserve_backing(SPILL).unwrap();
    queued = borrowed.pin_persistence().unwrap();
    let preserved = borrowed.convert().unwrap();
    assert_eq!(ledger.snapshot().bytes[CHUNK.index()], 64);
    assert_eq!(ledger.snapshot().persistence_pinned_bytes, 64);
    drop(preserved);
    drop(block);
    drop(queued);
    empty(&ledger);
}

#[test]
fn grouped_backing() {
    let ledger = ResourceLedger::new(limits(256, 256, 0, 128));
    let mut pages: Vec<ResourceCharge> = (0..4).map(|_| charge(&ledger, FREE, 64)).collect();
    let free = ledger.snapshot();
    ledger.fail_after(LedgerStep::Reserve, 0).unwrap();
    alloc(ResourceCharge::reserve_backing_group(&pages, PRIVATE));
    assert_eq!(ledger.snapshot(), free);
    ledger.clear_faults();
    let mut group = ResourceCharge::reserve_backing_group(&pages[..2], SPILL).unwrap();
    assert!(group.info().unwrap().bytes == 128 && group.info().unwrap().reserved);
    let mut occupied = ledger.snapshot();
    exhausted(ResourceCharge::reserve_backing_group(&pages, PRIVATE));
    assert_eq!(ledger.snapshot(), occupied);
    ledger.fail_after(LedgerStep::Convert, 0).unwrap();
    alloc(group.convert());
    assert!(ledger.snapshot() == occupied && group.info().unwrap().reserved);
    ledger.clear_faults();
    let first_pin = group.pin_persistence().unwrap();
    let payload = group.convert().unwrap();
    let second_pin = payload.pin_persistence().unwrap();
    assert!(payload.info().unwrap().bytes == 128 && !payload.info().unwrap().reserved);
    assert_eq!(ledger.snapshot().persistence_pinned_bytes, 128);
    let mut other = ResourceCharge::reserve_backing_group(&pages[2..], PRIVATE).unwrap();
    logic(other.pin_persistence());
    let other_payload = other.convert().unwrap();
    occupied = ledger.snapshot();
    alloc(other_payload.pin_persistence());
    assert_eq!(ledger.snapshot(), occupied);
    drop(payload);
    drop(first_pin);
    assert_eq!(ledger.snapshot().bytes[CHUNK.index()], 128);
    drop(second_pin);
    assert_eq!(ledger.snapshot().bytes[FREE.index()], 128);
    drop(other_payload);
    let duplicate = vec![pages[0].clone(), pages[0].clone()];
    invalid(ResourceCharge::reserve_backing_group(&duplicate, SPILL));
    let foreign = ResourceLedger::new(limits(64, 64, 0, 64));
    let mixed = vec![pages[0].clone(), charge(&foreign, FREE, 64)];
    invalid(ResourceCharge::reserve_backing_group(&mixed, SPILL));
    drop(mixed);
    drop(duplicate);
    let retained = ResourceCharge::reserve_backing_group(&pages, TAIL).unwrap();
    ledger.fail_after(LedgerStep::Pin, 0).unwrap();
    occupied = ledger.snapshot();
    alloc(retained.pin_persistence());
    assert_eq!(ledger.snapshot(), occupied);
    ledger.clear_faults();
    drop(retained);
    assert_eq!(ledger.snapshot().bytes[FREE.index()], 256);
    pages.clear();
    empty(&ledger);
    empty(&foreign);
}

/// A private state as large as 15.7 GB of 64 KiB blocks (240k blocks)
/// reserves its run in linear time. The pairwise duplicate check took 20 s
/// for it; this bound is far above the linear cost, even in a debug build.
#[test]
fn large_backing_group() {
    const COUNT: usize = 1 << 18;
    let ledger = ResourceLedger::new(limits(COUNT * 64, COUNT * 64, 0, COUNT * 64));
    let mut pages: Vec<ResourceCharge> = (0..COUNT).map(|_| charge(&ledger, FREE, 64)).collect();
    let started = std::time::Instant::now();
    let mut group = ResourceCharge::reserve_backing_group(&pages, PRIVATE).unwrap();
    assert!(started.elapsed() < std::time::Duration::from_secs(2));
    assert!(group.info().unwrap().bytes == COUNT * 64 && group.info().unwrap().reserved);
    group = ResourceReservation::default();
    // A repeat anywhere in a large run is still refused, leaving it free.
    let free = ledger.snapshot();
    let mut repeated = pages.clone();
    *repeated.last_mut().unwrap() = pages[COUNT / 2].clone();
    invalid(ResourceCharge::reserve_backing_group(&repeated, SPILL));
    assert_eq!(ledger.snapshot(), free);
    repeated.clear();
    pages.clear();
    let _ = group;
    empty(&ledger);
}

#[test]
fn free_backing_search() {
    const COUNT: usize = 9;
    let ledger = ResourceLedger::new(limits(COUNT * 64, COUNT * 64, 0, COUNT * 64));
    let pages: Vec<ResourceCharge> = (0..COUNT).map(|_| charge(&ledger, FREE, 64)).collect();
    // Exhaust independent occupied/free layouts and subranges, including runs
    // ending at a segment boundary and requests larger than the whole range.
    for mask in 0u32..(1 << COUNT) {
        let owners: Vec<ResourceCharge> = (0..COUNT)
            .filter(|i| mask & (1 << i) != 0)
            .map(|i| pages[i].reserve_backing(SPILL).unwrap().convert().unwrap())
            .collect();
        let before = ledger.snapshot();
        for begin in 0..=COUNT {
            let range = &pages[begin..];
            for wanted in 1..=COUNT + 1 {
                let free =
                    |first: usize| (0..wanted).all(|j| mask & (1 << (begin + first + j)) == 0);
                let expected = (0..range.len().saturating_sub(wanted - 1))
                    .take_while(|&first| first + wanted <= range.len())
                    .find(|&first| free(first))
                    .unwrap_or(range.len());
                assert_eq!(
                    ResourceCharge::find_free_backing(range, wanted, false).unwrap(),
                    expected
                );
                let reverse_expected = (wanted..=range.len())
                    .rev()
                    .find(|&end| free(end - wanted))
                    .map_or(range.len(), |end| end - wanted);
                assert_eq!(
                    ResourceCharge::find_free_backing(range, wanted, true).unwrap(),
                    reverse_expected
                );
            }
        }
        assert_eq!(ledger.snapshot(), before);
        drop(owners);
    }
    let mut reservation = pages[0].reserve_backing(SPILL).unwrap();
    let pin = reservation.pin_persistence().unwrap();
    assert_eq!(ResourceCharge::find_free_backing(&pages, COUNT, false).unwrap(), COUNT);
    assert_eq!(ResourceCharge::find_free_backing(&pages, COUNT, true).unwrap(), COUNT);
    reservation = ResourceReservation::default();
    assert_eq!(ResourceCharge::find_free_backing(&pages, COUNT, false).unwrap(), COUNT);
    assert_eq!(ResourceCharge::find_free_backing(&pages, COUNT, true).unwrap(), COUNT);
    drop(pin);
    assert_eq!(ResourceCharge::find_free_backing(&pages, COUNT, false).unwrap(), 0);
    assert_eq!(ResourceCharge::find_free_backing(&pages, COUNT, true).unwrap(), 0);
    invalid(ResourceCharge::find_free_backing(&pages, 0, false));
    let mut empty_handles = vec![ResourceCharge::default()];
    logic(ResourceCharge::find_free_backing(&empty_handles, 1, false));
    let owner = pages[0].reserve_backing(PRIVATE).unwrap().convert().unwrap();
    empty_handles[0] = owner;
    logic(ResourceCharge::find_free_backing(&empty_handles, 1, false));
    let foreign = ResourceLedger::new(limits(64, 64, 0, 0));
    let mixed = vec![pages[0].clone(), charge(&foreign, FREE, 64)];
    invalid(ResourceCharge::find_free_backing(&mixed, 1, false));
    let _ = reservation;
}

#[test]
fn limits_and_faults() {
    let ledger = ResourceLedger::new(limits(100, 80, 30, 20));
    let retained = charge(&ledger, PRIVATE, 70);
    let staging = charge(&ledger, STAGING, 30);
    let mut unchanged = ledger.snapshot();
    alloc(ledger.reserve(METADATA, 1));
    alloc(ledger.reserve(STAGING, 1));
    alloc(retained.pin_persistence());
    assert_eq!(ledger.snapshot(), unchanged);
    drop(retained);
    drop(staging);
    for category in [FREE, PRIVATE, TAIL, METADATA, STAGING] {
        ledger.fail_after(LedgerStep::Reserve, 0).unwrap();
        unchanged = ledger.snapshot();
        alloc(ledger.reserve(category, 10));
        assert_eq!(ledger.snapshot(), unchanged);
        let mut r = ledger.reserve(category, 10).unwrap();
        ledger.fail_after(LedgerStep::Convert, 0).unwrap();
        unchanged = ledger.snapshot();
        alloc(r.convert());
        assert_eq!(ledger.snapshot(), unchanged);
        // A failed conversion retains its reservation.
        let _c = r.convert().unwrap();
        logic(r.convert());
    }
    let mut pool = charge(&ledger, FREE, 20);
    ledger.fail_after(LedgerStep::Reserve, 0).unwrap();
    unchanged = ledger.snapshot();
    alloc(pool.reserve_backing(SPILL));
    assert_eq!(ledger.snapshot(), unchanged);
    let mut spill = pool.reserve_backing(SPILL).unwrap();
    ledger.fail_after(LedgerStep::Convert, 0).unwrap();
    unchanged = ledger.snapshot();
    alloc(spill.convert());
    assert_eq!(ledger.snapshot(), unchanged);
    let mut chunk = spill.convert().unwrap();
    ledger.fail_after(LedgerStep::Pin, 0).unwrap();
    unchanged = ledger.snapshot();
    alloc(chunk.pin_persistence());
    assert_eq!(ledger.snapshot(), unchanged);
    chunk = ResourceCharge::default();
    pool = ResourceCharge::default();
    empty(&ledger);
    let _ = (chunk, pool);

    let huge = ResourceLedger::new(limits(usize::MAX, usize::MAX, usize::MAX, 0));
    let _all = huge.reserve(PRIVATE, usize::MAX).unwrap();
    unchanged = huge.snapshot();
    alloc(huge.reserve(STAGING, 1));
    assert_eq!(huge.snapshot(), unchanged);
    // C++ also rejects an out-of-range category value; Rust's enum cannot
    // name one.
    for category in [SPILL, CHUNK] {
        invalid(ledger.reserve(category, 1));
    }
    invalid(ledger.reserve(PRIVATE, 0));
    // Shared rows are charged like a copied chunk, outside the pool (Gufo
    // #1308).
    invalid(ledger.reserve_shared(0));
    {
        let before = ledger.snapshot();
        let mut shared = ledger.reserve_shared(8).unwrap();
        let info = shared.info().unwrap();
        assert!(info.category == CHUNK && info.reserved && !info.pool_backing);
        let mut charge = shared.convert().unwrap();
        assert_eq!(ledger.snapshot().bytes[CHUNK.index()], before.bytes[CHUNK.index()] + 8);
        assert_eq!(ledger.snapshot().ram_bytes, before.ram_bytes + 8);
        {
            let _pin = charge.pin_persistence().unwrap();
            assert_eq!(
                ledger.snapshot().persistence_pinned_bytes,
                before.persistence_pinned_bytes + 8
            );
        }
        charge = ResourceCharge::default();
        assert_eq!(ledger.snapshot().bytes, before.bytes);
        assert_eq!(ledger.snapshot().ram_bytes, before.ram_bytes);
        exhausted(ledger.reserve_shared(ledger.limits().ram_bytes + 1));
        let _ = charge;
    }

    let partitions = ResourceLedger::new(limits(1000, 80, 30, 20));
    let ram = charge(&partitions, METADATA, 80);
    let _transfer = charge(&partitions, STAGING, 30);
    unchanged = partitions.snapshot();
    alloc(partitions.reserve(TAIL, 1));
    alloc(partitions.reserve(STAGING, 1));
    assert_eq!(partitions.snapshot(), unchanged);
    drop(ram);
    let small = charge(&partitions, TAIL, 20);
    let _pin = small.pin_persistence().unwrap();
    let _same_allocation = small.pin_persistence().unwrap();
    let extra = charge(&partitions, PRIVATE, 1);
    unchanged = partitions.snapshot();
    alloc(extra.pin_persistence());
    assert_eq!(partitions.snapshot(), unchanged);
    assert_eq!(unchanged.peak_ram_bytes, 80);
    assert_eq!(unchanged.peak_bytes[STAGING.index()], 30);
    assert_eq!(unchanged.peak_persistence_pinned_bytes, 20);

    {
        let _full = ledger.reserve(PRIVATE, ledger.limits().ram_bytes).unwrap();
        ledger.fail_after(LedgerStep::Reserve, 1).unwrap();
        unchanged = ledger.snapshot();
        exhausted(ledger.reserve(PRIVATE, 1));
        exhausted(ledger.reserve_shared(1));
        assert_eq!(ledger.snapshot(), unchanged);
        // Both declined attempts leave the armed fault untouched.
        let _fitting = ledger.reserve(STAGING, 1).unwrap();
        unchanged = ledger.snapshot();
        assert!(matches!(ledger.reserve(STAGING, 1), Err(Error::Alloc)));
        assert_eq!(ledger.snapshot(), unchanged);
        assert!(ledger.reserve(STAGING, 1).is_ok());
    }

    ledger.fail_after(LedgerStep::Reserve, 1).unwrap();
    let first = ledger.reserve(METADATA, 1).unwrap();
    logic(first.pin_persistence());
    unchanged = ledger.snapshot();
    alloc(ledger.reserve(METADATA, 1));
    assert_eq!(ledger.snapshot(), unchanged);
    let moved = first;
    let mut replacement = ledger.reserve(TAIL, 1).unwrap();
    // Assignment releases the replaced reservation.
    replacement = moved;
    assert_eq!(ledger.snapshot().bytes[TAIL.index()], 0);
    ledger.fail_after(LedgerStep::Convert, 1).unwrap();
    let mut charged = replacement.convert().unwrap();
    let mut retry = ledger.reserve(METADATA, 1).unwrap();
    unchanged = ledger.snapshot();
    alloc(retry.convert());
    assert_eq!(ledger.snapshot(), unchanged);
    let _succeeds = retry.convert().unwrap();
    let other = charge(&ledger, TAIL, 1);
    // Assignment releases the replaced ownership.
    charged = other;
    assert_eq!(ledger.snapshot().bytes[METADATA.index()], 1);
    logic(ResourceCharge::default().reserve_backing(SPILL));
    logic(ResourceCharge::default().pin_persistence());
    logic(charged.reserve_backing(SPILL));
    invalid(ledger.fail_after(LedgerStep::Release, 0));
}

#[test]
fn constrained_startup_limits() {
    let ledger = ResourceLedger::new(limits(256, 192, 64, 128));
    let _metadata = charge(&ledger, METADATA, 32);
    let backing = charge(&ledger, FREE, 64);
    let assigned = backing.reserve_backing(PRIVATE).unwrap().convert().unwrap();
    let _pin = assigned.pin_persistence().unwrap();
    let snapshot = ledger.snapshot();
    invalid(ledger.constrain_limits(limits(257, 192, 64, 128)));
    for constrained in [limits(95, 96, 64, 64), limits(160, 95, 64, 64), limits(160, 96, 64, 63)] {
        exhausted(ledger.constrain_limits(constrained));
    }
    assert_eq!(ledger.limits().total_bytes, 256);
    assert_eq!(ledger.snapshot(), snapshot);
    ledger.constrain_limits(limits(160, 96, 64, 64)).unwrap();
    assert_eq!(ledger.limits().ram_bytes, 96);
    exhausted(ledger.reserve(METADATA, 1));
    let _staging = charge(&ledger, STAGING, 64);
    exhausted(ledger.constrain_limits(limits(160, 96, 63, 64)));
}

/// Deterministic generator for the randomized sequences (C++ `mt19937`).
struct Random(u64);

impl Random {
    fn next(&mut self) -> usize {
        // splitmix64
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        (z ^ (z >> 31)) as usize
    }
}

/// Independent model: each record represents one physical allocation,
/// regardless of copied handles. Pins overlay it; spill states partition
/// backing.
struct Record {
    category: ResourceCategory,
    bytes: usize,
    reservation: ResourceReservation,
    owners: Vec<ResourceCharge>,
    pins: Vec<PersistencePin>,
    pool: ResourceCharge,
    reserved: bool,
}

#[test]
fn random_sequences() {
    for seed in 0..64u64 {
        let mut random = Random(seed);
        let ledger = ResourceLedger::new(limits(1024, 900, 200, 400));
        let mut records: Vec<Record> = Vec::new();
        let mut peak = 0;
        let mut check = |records: &[Record]| {
            let mut bytes = [0usize; RESOURCE_CATEGORY_COUNT];
            let mut reserved = [0usize; RESOURCE_CATEGORY_COUNT];
            let (mut pins, mut total) = (0, 0);
            for r in records {
                bytes[r.category.index()] += r.bytes;
                if r.reserved {
                    reserved[r.category.index()] += r.bytes;
                }
                if !r.pins.is_empty() {
                    pins += r.bytes;
                }
                total += r.bytes;
            }
            peak = peak.max(total);
            let actual = ledger.snapshot();
            assert_eq!(actual.bytes, bytes);
            assert_eq!(actual.reserved_bytes, reserved);
            assert_eq!(actual.persistence_pinned_bytes, pins);
            assert!(actual.total_bytes == total && total <= 1024);
            assert_eq!(actual.ram_bytes, total - bytes[STAGING.index()]);
            assert!(actual.ram_bytes <= 900 && bytes[STAGING.index()] <= 200);
            assert!(pins <= 400 && actual.peak_total_bytes == peak);
        };
        for _ in 0..2000 {
            if records.is_empty() || random.next().is_multiple_of(4) {
                let categories = [FREE, PRIVATE, TAIL, METADATA, STAGING];
                let category = categories[random.next() % categories.len()];
                let size = 1 + random.next() % 100;
                let before = ledger.snapshot();
                if random.next().is_multiple_of(5) {
                    ledger.fail_after(LedgerStep::Reserve, 0).unwrap();
                }
                match ledger.reserve(category, size) {
                    Ok(reservation) => records.push(Record {
                        category,
                        bytes: size,
                        reservation,
                        owners: Vec::new(),
                        pins: Vec::new(),
                        pool: ResourceCharge::default(),
                        reserved: true,
                    }),
                    Err(error) => {
                        assert!(error.is_alloc());
                        assert_eq!(ledger.snapshot(), before);
                    }
                }
                ledger.clear_faults();
            } else {
                let index = random.next() % records.len();
                let r = &mut records[index];
                let before = ledger.snapshot();
                let operation = random.next() % 7;
                let result: gufo_cache::Result<()> = (|| {
                    if operation == 0 && r.reservation.is_active() {
                        if random.next().is_multiple_of(4) {
                            ledger.fail_after(LedgerStep::Convert, 0)?;
                        }
                        let c = r.reservation.convert()?;
                        r.reserved = false;
                        if r.category == FREE {
                            r.pool = c;
                        } else {
                            r.owners.push(c);
                            if r.category == SPILL {
                                r.category = CHUNK;
                            }
                        }
                    } else if operation == 1 && r.category == FREE && !r.reserved {
                        if random.next().is_multiple_of(4) {
                            ledger.fail_after(LedgerStep::Reserve, 0)?;
                        }
                        let destinations = [SPILL, PRIVATE, TAIL];
                        let destination = destinations[random.next() % destinations.len()];
                        r.reservation = r.pool.reserve_backing(destination)?;
                        r.category = destination;
                        r.reserved = true;
                    } else if operation == 2 && !r.owners.is_empty() {
                        r.owners.push(r.owners[0].clone());
                    } else if operation == 3
                        && ((!r.owners.is_empty()
                            && r.category != METADATA
                            && r.category != STAGING)
                            || ((r.category == SPILL
                                || (r.category == TAIL && r.pool.is_active()))
                                && r.reservation.is_active()))
                    {
                        if random.next().is_multiple_of(4) {
                            ledger.fail_after(LedgerStep::Pin, 0)?;
                        }
                        let pin = if r.reservation.is_active() {
                            r.reservation.pin_persistence()?
                        } else {
                            r.owners[0].pin_persistence()?
                        };
                        r.pins.push(pin);
                    } else if operation == 4 && !r.pins.is_empty() {
                        if !random.next().is_multiple_of(2) {
                            r.pins.push(r.pins[0].clone());
                        } else {
                            r.pins.pop();
                        }
                    } else if operation == 5 {
                        if r.reservation.is_active() {
                            r.reservation = ResourceReservation::default();
                            if r.pins.is_empty() {
                                r.reserved = false;
                            }
                        } else if !r.owners.is_empty() {
                            r.owners.pop();
                        }
                    } else if operation == 6 {
                        r.pins.clear();
                        r.owners.clear();
                        r.reservation = ResourceReservation::default();
                        r.pool = ResourceCharge::default();
                        r.reserved = false;
                    }
                    Ok(())
                })();
                if let Err(error) = result {
                    assert!(error.is_alloc(), "{error:?}");
                    assert_eq!(ledger.snapshot(), before);
                }
                ledger.clear_faults();
                if !r.reservation.is_active() && r.owners.is_empty() && r.pins.is_empty() {
                    r.reserved = false;
                    if r.pool.is_active() {
                        r.category = FREE;
                    } else {
                        records.remove(index);
                    }
                }
            }
            check(&records);
        }
        records.clear();
        empty(&ledger);
    }
}

#[test]
fn contention_and_lifetime() {
    let ledger = ResourceLedger::new(limits(4096, 4096, 0, 4096));
    let common = charge(&ledger, PRIVATE, 256);
    let start = Arc::new(Barrier::new(8));
    let threads: Vec<_> = (0..8)
        .map(|_| {
            let ledger = ledger.clone();
            let common = common.clone();
            let start = start.clone();
            std::thread::spawn(move || {
                start.wait();
                for _ in 0..4000 {
                    let mut reservation = ledger.reserve(METADATA, 64).unwrap();
                    let charge = reservation.convert().unwrap();
                    let _reference = charge.clone();
                    let _pin = common.pin_persistence().unwrap();
                    assert!(ledger.snapshot().total_bytes <= 4096);
                }
            })
        })
        .collect();
    for thread in threads {
        thread.join().unwrap();
    }
    assert_eq!(ledger.snapshot().total_bytes, 256);
    drop(common);
    empty(&ledger);
    let survivor;
    {
        let short_lived = ResourceLedger::new(limits(64, 64, 0, 64));
        survivor = charge(&short_lived, PRIVATE, 64).pin_persistence().unwrap();
    }
    // The shared ledger state outlives its public facade.
    drop(survivor);
}

#[test]
fn private_backing_and_pin_categories() {
    let ledger = ResourceLedger::new(limits(128, 128, 0, 128));
    let pool = charge(&ledger, FREE, 128);
    alloc(ledger.reserve(PRIVATE, 1));
    for category in [PRIVATE, TAIL] {
        ledger.fail_after(LedgerStep::Reserve, 0).unwrap();
        let mut before = ledger.snapshot();
        alloc(pool.reserve_backing(category));
        assert_eq!(ledger.snapshot(), before);
        let mut reservation = pool.reserve_backing(category).unwrap();
        assert_eq!(ledger.snapshot().bytes[FREE.index()], 0);
        assert_eq!(ledger.snapshot().bytes[category.index()], 128);
        assert_eq!(ledger.snapshot().reserved_bytes[category.index()], 128);
        assert_eq!(ledger.snapshot().total_bytes, 128);
        alloc(pool.reserve_backing(SPILL));
        logic(pool.pin_persistence());
        let mut queued = PersistencePin::default();
        if category == PRIVATE {
            logic(reservation.pin_persistence());
        } else {
            queued = reservation.pin_persistence().unwrap();
        }
        ledger.fail_after(LedgerStep::Convert, 0).unwrap();
        before = ledger.snapshot();
        alloc(reservation.convert());
        assert_eq!(ledger.snapshot(), before);
        let captured = reservation.convert().unwrap();
        assert_eq!(ledger.snapshot().reserved_bytes[category.index()], 0);
        assert_eq!(ledger.snapshot().bytes[category.index()], 128);
        logic(pool.pin_persistence());
        logic(captured.reserve_backing(SPILL));
        let shared = captured.clone();
        let pin = captured.pin_persistence().unwrap();
        drop(captured);
        drop(shared);
        assert_eq!(ledger.snapshot().bytes[category.index()], 128);
        drop(pin);
        drop(queued);
        assert_eq!(ledger.snapshot().bytes[FREE.index()], 128);
        {
            let _cancelled = pool.reserve_backing(category).unwrap();
        }
        assert_eq!(ledger.snapshot().bytes[FREE.index()], 128);
        {
            let _retry = pool.reserve_backing(category).unwrap().convert().unwrap();
        }
        assert_eq!(ledger.snapshot().bytes[FREE.index()], 128);
    }
    for category in [FREE, CHUNK, METADATA, STAGING] {
        invalid(pool.reserve_backing(category));
    }
    drop(pool);
    empty(&ledger);

    let jobs = ResourceLedger::new(limits(128, 64, 64, 0));
    let metadata = charge(&jobs, METADATA, 64);
    let staging = charge(&jobs, STAGING, 64);
    let before = jobs.snapshot();
    logic(metadata.pin_persistence());
    logic(staging.pin_persistence());
    assert_eq!(jobs.snapshot(), before);
}

#[test]
fn peak_windows() {
    let ledger = ResourceLedger::new(limits(128, 128, 0, 128));
    let pool = charge(&ledger, FREE, 64);
    {
        let _temporary = charge(&ledger, PRIVATE, 64).pin_persistence().unwrap();
    }
    let previous = ledger.snapshot();
    assert_eq!(previous.peak_total_bytes, 128);
    assert_eq!(previous.peak_persistence_pinned_bytes, 64);
    assert_eq!(ledger.snapshot_and_reset_peaks(), previous);
    let mut window = ledger.snapshot();
    assert_eq!(window.peak_bytes, window.bytes);
    assert!(window.peak_total_bytes == 64 && window.peak_ram_bytes == 64);
    assert_eq!(window.peak_persistence_pinned_bytes, 0);
    let mut assigned = pool.reserve_backing(TAIL).unwrap();
    let tail = assigned.convert().unwrap();
    let pin = tail.pin_persistence().unwrap();
    let pinned = ledger.snapshot_and_reset_peaks();
    assert_eq!(pinned.peak_total_bytes, 64);
    assert_eq!(pinned.peak_bytes[FREE.index()], 64);
    assert_eq!(pinned.peak_bytes[TAIL.index()], 64);
    window = ledger.snapshot();
    assert_eq!(window.peak_bytes[FREE.index()], 0);
    assert_eq!(window.peak_bytes[TAIL.index()], 64);
    assert_eq!(window.peak_persistence_pinned_bytes, 64);
    drop(pin);
    drop(tail);
    drop(pool);
    empty(&ledger);
    let completed = ledger.snapshot_and_reset_peaks();
    assert_eq!(completed.peak_total_bytes, 64);
    assert_eq!(ledger.snapshot().peak_total_bytes, 0);
    assert_eq!(ledger.snapshot().peak_persistence_pinned_bytes, 0);
}

#[test]
fn admission_race() {
    for spill in [false, true] {
        let ledger = ResourceLedger::new(limits(64, 64, 0, 0));
        let pool = if spill { charge(&ledger, FREE, 64) } else { ResourceCharge::default() };
        let start = Arc::new(Barrier::new(8));
        let admitted = Arc::new(Barrier::new(8));
        let successes = Arc::new(AtomicUsize::new(0));
        let threads: Vec<_> = (0..8)
            .map(|_| {
                let (ledger, pool) = (ledger.clone(), pool.clone());
                let (start, admitted, successes) =
                    (start.clone(), admitted.clone(), successes.clone());
                std::thread::spawn(move || {
                    if spill {
                        assert_eq!(
                            ResourceCharge::find_free_backing(
                                std::slice::from_ref(&pool),
                                1,
                                false
                            )
                            .unwrap(),
                            0
                        );
                    }
                    start.wait();
                    let attempt = if spill {
                        pool.reserve_backing(SPILL)
                    } else {
                        ledger.reserve(PRIVATE, 64)
                    };
                    let _reservation = match attempt {
                        Ok(reservation) => {
                            successes.fetch_add(1, Ordering::SeqCst);
                            reservation
                        }
                        Err(error) => {
                            assert!(error.is_alloc());
                            ResourceReservation::default()
                        }
                    };
                    admitted.wait();
                    assert_eq!(successes.load(Ordering::SeqCst), 1);
                    let snapshot = ledger.snapshot();
                    assert_eq!(snapshot.total_bytes, 64);
                    assert_eq!(snapshot.bytes[if spill { SPILL } else { PRIVATE }.index()], 64);
                    // Keep the winner alive through every check.
                    admitted.wait();
                })
            })
            .collect();
        for thread in threads {
            thread.join().unwrap();
        }
        assert_eq!(ledger.snapshot().bytes[FREE.index()], if spill { 64 } else { 0 });
        drop(pool);
        empty(&ledger);
    }
}

/// Resize admits or releases the difference of a converted host charge in
/// one step: growth meets the same limits and `Reserve` faults as reserve
/// and never shows as reserved bytes; a failure, injected or real, changes
/// nothing (`ResizeAdmitsAndReleasesTheDifference`, Gufo #1929).
#[test]
fn resize_admits_and_releases_the_difference() {
    let ledger = ResourceLedger::new(limits(256, 160, 64, 128));
    let mut charge = charge(&ledger, METADATA, 40);
    let copy = charge.clone();
    charge.resize(100).unwrap();
    let snapshot = ledger.snapshot();
    assert_eq!(snapshot.bytes[METADATA.index()], 100);
    assert_eq!(snapshot.reserved_bytes[METADATA.index()], 0);
    assert!(snapshot.total_bytes == 100 && snapshot.ram_bytes == 100);
    assert_eq!(snapshot.peak_bytes[METADATA.index()], 100);
    assert_eq!(snapshot.peak_ram_bytes, 100);
    // Copies share the accounting, so either one sees the new size.
    let info = copy.info().unwrap();
    assert!(info.bytes == 100 && !info.reserved);
    // RAM is the binding limit here: 60 more fit, 61 do not.
    let unchanged = ledger.snapshot();
    exhausted(charge.resize(161));
    assert!(ledger.snapshot() == unchanged && charge.info().unwrap().bytes == 100);
    // An injected growth failure counts Reserve attempts, like reserve.
    ledger.fail_after(LedgerStep::Reserve, 1).unwrap();
    charge.resize(120).unwrap();
    let unchanged = ledger.snapshot();
    alloc(charge.resize(130));
    assert!(ledger.snapshot() == unchanged && charge.info().unwrap().bytes == 120);
    // Convert faults do not reach it, and shrinking cannot fail.
    ledger.fail_after(LedgerStep::Convert, 0).unwrap();
    ledger.fail_after(LedgerStep::Reserve, 0).unwrap();
    charge.resize(30).unwrap();
    let snapshot = ledger.snapshot();
    assert!(snapshot.bytes[METADATA.index()] == 30 && snapshot.total_bytes == 30);
    assert!(snapshot.ram_bytes == 30 && snapshot.peak_ram_bytes == 120);
    alloc(charge.resize(31));
    charge.resize(160).unwrap();
    ledger.clear_faults();
    assert_eq!(ledger.snapshot().ram_bytes, 160);
    // The copy still holds the resized charge after this handle drops.
    charge = ResourceCharge::default();
    assert_eq!(ledger.snapshot().ram_bytes, 160);
    drop(copy);
    empty(&ledger);
}

/// A resized charge releases its current size, once, with its last copy
/// (`ResizeReleasesWithTheLastCopy`).
#[test]
fn resize_releases_with_the_last_copy() {
    let ledger = ResourceLedger::new(limits(256, 160, 64, 128));
    {
        let mut charge = charge(&ledger, METADATA, 40);
        let copy = charge.clone();
        charge.resize(100).unwrap();
        charge = ResourceCharge::default();
        assert_eq!(ledger.snapshot().ram_bytes, 100);
        copy.resize(8).unwrap();
        assert_eq!(ledger.snapshot().ram_bytes, 8);
        drop(charge);
    }
    empty(&ledger);
    // Staging grows against the staging limit and outside RAM.
    {
        let staging = charge(&ledger, STAGING, 16);
        staging.resize(64).unwrap();
        let snapshot = ledger.snapshot();
        assert!(snapshot.bytes[STAGING.index()] == 64 && snapshot.ram_bytes == 0);
        assert_eq!(snapshot.total_bytes, 64);
        exhausted(staging.resize(65));
        staging.resize(1).unwrap();
        assert_eq!(ledger.snapshot().total_bytes, 1);
    }
    empty(&ledger);
}

/// Only an unpinned converted host charge resizes
/// (`ResizeRejectsOtherHandles`).
#[test]
fn resize_rejects_other_handles() {
    let ledger = ResourceLedger::new(limits(256, 256, 64, 128));
    logic(ResourceCharge::default().resize(8));
    let mut metadata = charge(&ledger, METADATA, 8);
    invalid(metadata.resize(0));
    // Pool backing and its assignments keep their block sizes.
    let mut pool = charge(&ledger, FREE, 64);
    logic(pool.resize(32));
    let mut tail = pool.reserve_backing(TAIL).unwrap().convert().unwrap();
    logic(tail.resize(32));
    tail = ResourceCharge::default();
    // A pin holds the bytes it pinned until it releases them.
    let mut shared = ledger.reserve_shared(16).unwrap().convert().unwrap();
    {
        let _pin = shared.pin_persistence().unwrap();
        logic(shared.resize(32));
    }
    shared.resize(32).unwrap();
    assert_eq!(ledger.snapshot().bytes[CHUNK.index()], 32);
    let unchanged = ledger.snapshot();
    assert!(unchanged.bytes[METADATA.index()] == 8 && pool.info().unwrap().bytes == 64);
    shared = ResourceCharge::default();
    metadata = ResourceCharge::default();
    pool = ResourceCharge::default();
    drop((tail, shared, metadata, pool));
    empty(&ledger);
}

/// A capture waiting for staged backing sleeps until backing comes back to
/// the pool (`ComponentTextCache`'s staging wait with the RAM cache off),
/// where Gufo polls every 20 ms. Metadata releases do not wake it.
#[test]
fn backing_release_wakes_a_staging_waiter() {
    use std::time::{Duration, Instant};
    let ledger = ResourceLedger::new(limits(1 << 20, 1 << 20, 0, 1 << 20));
    let pool = ledger.reserve(FREE, 64).unwrap().convert().unwrap();
    let staged = pool.reserve_backing(SPILL).unwrap().convert().unwrap();
    // The pool's only block is taken.
    exhausted(pool.reserve_backing(PRIVATE));
    let metadata = ledger.reserve(METADATA, 8).unwrap().convert().unwrap();
    let seen = ledger.backing_releases();
    drop(metadata);
    let start = Instant::now();
    assert!(!ledger.wait_for_backing_release(seen, start + Duration::from_millis(30)));
    assert!(start.elapsed() >= Duration::from_millis(30));
    let (sender, receiver) = std::sync::mpsc::channel();
    {
        let ledger = ledger.clone();
        std::thread::spawn(move || {
            let woken =
                ledger.wait_for_backing_release(seen, Instant::now() + Duration::from_secs(60));
            let _ = sender.send(woken);
        });
    }
    std::thread::sleep(Duration::from_millis(20));
    drop(staged);
    assert_eq!(receiver.recv_timeout(Duration::from_secs(10)).ok(), Some(true));
    let retried = pool.reserve_backing(PRIVATE).unwrap();
    // A release before the wait (after `seen`) ends it at once.
    let seen = ledger.backing_releases();
    drop(retried);
    assert!(ledger.wait_for_backing_release(seen, Instant::now() + Duration::from_secs(60)));
}
