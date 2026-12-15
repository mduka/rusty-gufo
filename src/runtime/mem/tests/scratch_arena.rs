//! Host checks of transient pass scratch (`src/runtime/mem/src/scratch_arena.rs`,
//! the bookkeeping of Gufo's `tests/mem/scratch_arena_test.cpp`) with a fake
//! backend: resident runs stay mapped while transient ones come and go,
//! carving stops at the reservation and while transient pages are mapped,
//! a remapped address settles the remap barrier first, a failed map leaves
//! only the resident pages, holds keep the pages, sets map apart, and the
//! arena's end hands every run back. Whether the device then reaches the pages is gufo-hip's
//! GPU test (`src/runtime/hip/tests/scratch_arena.rs`).

#![allow(clippy::unwrap_used)]

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use gufo_mem::{PAGE_BYTES, RemapBarrier, ScratchArena, ScratchBackend, ScratchError};

const BASE: usize = 0x7000_0000_0000;

/// The remap barrier is process-wide: the tests that count its settles run
/// one at a time.
fn serial() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(PoisonError::into_inner)
}

#[derive(Debug)]
struct FakeRun {
    first: usize,
    pages: usize,
}

#[derive(Default)]
struct Fake {
    /// Mapped flag per page of the one range.
    mapped: Mutex<Vec<bool>>,
    maps: AtomicUsize,
    unmaps: AtomicUsize,
    /// Map calls left before `map_run` fails.
    map_budget: Mutex<Option<usize>>,
    refuse_unmap: AtomicBool,
    /// `finish_release` calls.
    finished: AtomicUsize,
    released: Mutex<Option<(usize, usize)>>,
}

impl Fake {
    fn mapped_pages(&self) -> usize {
        self.mapped.lock().unwrap().iter().filter(|&&m| m).count()
    }
}

impl ScratchBackend for Fake {
    type Range = usize;
    type Run = FakeRun;

    fn reserve(&self, pages: usize) -> Option<usize> {
        *self.mapped.lock().unwrap() = vec![false; pages];
        Some(pages)
    }

    fn address(&self, _range: &usize) -> usize {
        BASE
    }

    fn map_run(&self, range: &usize, first: usize, pages: usize) -> Option<FakeRun> {
        let mut budget = self.map_budget.lock().unwrap();
        if let Some(left) = budget.as_mut() {
            if *left == 0 {
                return None;
            }
            *left -= 1;
        }
        let mut mapped = self.mapped.lock().unwrap();
        if pages == 0 || first + pages > *range || mapped[first..first + pages].iter().any(|&m| m) {
            return None;
        }
        mapped[first..first + pages].fill(true);
        self.maps.fetch_add(1, Ordering::SeqCst);
        Some(FakeRun { first, pages })
    }

    fn unmap_runs(&self, _range: &usize, runs: Vec<FakeRun>) -> Result<(), Vec<FakeRun>> {
        if self.refuse_unmap.load(Ordering::SeqCst) {
            return Err(runs);
        }
        let mut mapped = self.mapped.lock().unwrap();
        for run in runs {
            assert!(mapped[run.first..run.first + run.pages].iter().all(|&m| m));
            mapped[run.first..run.first + run.pages].fill(false);
            self.unmaps.fetch_add(1, Ordering::SeqCst);
        }
        Ok(())
    }

    fn finish_release(&self, _range: &usize) {
        self.finished.fetch_add(1, Ordering::SeqCst);
    }

    fn release(&self, range: usize, runs: Vec<FakeRun>) {
        let pages = runs.iter().map(|run| run.pages).sum();
        *self.released.lock().unwrap() = Some((range, pages));
    }
}

fn arena(pages: usize) -> (Arc<Fake>, Arc<ScratchArena<Fake>>) {
    let fake = Arc::new(Fake::default());
    let arena = ScratchArena::reserve(&fake, pages * PAGE_BYTES).unwrap();
    (fake, Arc::new(arena))
}

#[test]
fn transient_pages_come_and_go_beside_resident_ones() {
    let _serial = serial();
    let (fake, arena) = arena(64);
    assert_eq!(arena.base(), BASE);
    assert_eq!(arena.capacity_bytes(), 64 * PAGE_BYTES);
    // Two buffers: 3 pages wide with one resident, and 10 pages carved into
    // two sub-buffers, each with its first page resident.
    let a = arena.take(3 * PAGE_BYTES, PAGE_BYTES).unwrap();
    let b = arena.take(10 * PAGE_BYTES, 0).unwrap();
    assert_eq!(a, BASE);
    assert_eq!(b, BASE + 3 * PAGE_BYTES);
    arena.map_resident(b, PAGE_BYTES / 2).unwrap();
    arena.map_resident(b + 5 * PAGE_BYTES, PAGE_BYTES + 1).unwrap();
    // Mapping a resident range again changes nothing.
    arena.map_resident(b, PAGE_BYTES).unwrap();
    assert_eq!(arena.resident_bytes(), 4 * PAGE_BYTES);
    assert_eq!(arena.transient_bytes(), 9 * PAGE_BYTES);
    assert!(!arena.transient_mapped());
    assert_eq!(fake.mapped_pages(), 4);
    let maps = fake.maps.load(Ordering::SeqCst);
    for _ in 0..3 {
        arena.map_transient().unwrap();
        assert!(arena.transient_mapped());
        // Idempotent.
        arena.map_transient().unwrap();
        assert_eq!(fake.mapped_pages(), 13);
        assert!(arena.release_transient());
        assert!(!arena.transient_mapped());
        // The resident pages stay.
        assert_eq!(fake.mapped_pages(), 4);
    }
    // One run per gap between resident pages: a's tail, b's pages 1-4 and
    // b's pages 7-9, three times.
    assert_eq!(fake.maps.load(Ordering::SeqCst), maps + 9);
    // A no-op when released.
    assert!(arena.release_transient());
    assert_eq!(fake.unmaps.load(Ordering::SeqCst), 9);
}

#[test]
fn carving_stops_at_the_reservation_and_while_mapped() {
    let _serial = serial();
    let (_fake, arena) = arena(64);
    arena.take(3 * PAGE_BYTES, PAGE_BYTES).unwrap();
    arena.take(10 * PAGE_BYTES, 0).unwrap();
    assert_eq!(arena.take(52 * PAGE_BYTES, 0), Err(ScratchError::Exhausted));
    arena.map_transient().unwrap();
    assert_eq!(arena.take(PAGE_BYTES, 0), Err(ScratchError::Exhausted));
    assert_eq!(arena.map_resident(BASE, PAGE_BYTES), Err(ScratchError::OutsideArena));
    assert!(arena.release_transient());
    let c = arena.take(PAGE_BYTES, PAGE_BYTES).unwrap();
    assert_eq!(c, BASE + 13 * PAGE_BYTES);
    // Zero bytes take one page.
    assert_eq!(arena.take(0, 0).unwrap(), BASE + 14 * PAGE_BYTES);
    // A resident range outside the carved buffers is refused.
    assert_eq!(
        arena.map_resident(BASE + 40 * PAGE_BYTES, PAGE_BYTES),
        Err(ScratchError::OutsideArena)
    );
    assert_eq!(arena.map_resident(BASE - PAGE_BYTES, PAGE_BYTES), Err(ScratchError::OutsideArena));
    assert_eq!(arena.map_resident(usize::MAX - 4, 8), Err(ScratchError::OutsideArena));
    assert!(ScratchArena::reserve(&Arc::new(Fake::default()), 0).is_none());
}

#[test]
fn a_remap_settles_the_barrier_first() {
    let _serial = serial();
    let (_fake, arena) = arena(8);
    arena.take(4 * PAGE_BYTES, 0).unwrap();
    // Never-mapped addresses need no settle.
    let before = RemapBarrier::stats().settles;
    arena.map_transient().unwrap();
    assert_eq!(RemapBarrier::stats().settles, before);
    assert!(arena.release_transient());
    // The released addresses are dirty: mapping them again settles once.
    arena.map_transient().unwrap();
    assert_eq!(RemapBarrier::stats().settles, before + 1);
    assert!(arena.release_transient());
    // A settle in between makes them clean again.
    assert!(RemapBarrier::settle());
    let settled = RemapBarrier::stats().settles;
    arena.map_transient().unwrap();
    assert_eq!(RemapBarrier::stats().settles, settled);
    assert!(arena.release_transient());
}

/// A settle the barrier refuses (the drain may not wait on a thread that
/// captures) publishes no remapped row: the map fails like a failed one and
/// no pass can hold the pages, which stay mapped; nothing is carved
/// meanwhile, and the next map settles and publishes them without mapping
/// again.
#[test]
fn a_refused_settle_publishes_no_remapped_row() {
    let _serial = serial();
    fn refused() -> bool {
        false
    }
    let (fake, arena) = arena(8);
    arena.take(4 * PAGE_BYTES, 0).unwrap();
    arena.map_transient().unwrap();
    assert!(arena.release_transient());
    let maps = fake.maps.load(Ordering::SeqCst);
    let before = RemapBarrier::stats();
    RemapBarrier::set_device_drain(Some(refused));
    assert_eq!(arena.map_transient(), Err(ScratchError::SettleRefused));
    assert_eq!(arena.map_transient(), Err(ScratchError::SettleRefused));
    RemapBarrier::set_device_drain(None);
    assert!(!arena.transient_mapped());
    assert!(arena.hold().is_none(), "unsettled rows were published");
    assert_eq!(RemapBarrier::stats().undrained, before.undrained + 2);
    assert_eq!(RemapBarrier::stats().settles, before.settles);
    // Mapped once, kept for the next call; nothing is carved meanwhile.
    assert_eq!(fake.maps.load(Ordering::SeqCst), maps + 1);
    assert_eq!(fake.mapped_pages(), 4);
    assert_eq!(arena.take(PAGE_BYTES, 0), Err(ScratchError::Exhausted));
    arena.map_transient().unwrap();
    assert_eq!(RemapBarrier::stats().settles, before.settles + 1);
    assert_eq!(fake.maps.load(Ordering::SeqCst), maps + 1);
    assert!(arena.transient_mapped());
    assert!(arena.hold().is_some());
    assert!(arena.release_transient());
    // A refused settle followed by a release leaves nothing mapped, and the
    // next map maps and settles anew.
    RemapBarrier::set_device_drain(Some(refused));
    assert_eq!(arena.map_transient(), Err(ScratchError::SettleRefused));
    RemapBarrier::set_device_drain(None);
    assert!(arena.release_transient());
    assert_eq!(fake.mapped_pages(), 0);
    arena.map_transient().unwrap();
    assert_eq!(fake.mapped_pages(), 4);
    assert!(arena.release_transient());
}

#[test]
fn a_failed_map_leaves_only_the_resident_pages() {
    let _serial = serial();
    let (fake, arena) = arena(16);
    let a = arena.take(4 * PAGE_BYTES, PAGE_BYTES).unwrap();
    arena.take(4 * PAGE_BYTES, 0).unwrap();
    arena.map_resident(a + 2 * PAGE_BYTES, PAGE_BYTES).unwrap();
    assert_eq!(fake.mapped_pages(), 2);
    // Two transient runs (page 1, pages 3 to 7); the second fails.
    *fake.map_budget.lock().unwrap() = Some(1);
    assert_eq!(arena.map_transient(), Err(ScratchError::MapFailed));
    assert!(!arena.transient_mapped());
    assert_eq!(fake.mapped_pages(), 2);
    assert!(arena.hold().is_none());
    *fake.map_budget.lock().unwrap() = None;
    arena.map_transient().unwrap();
    assert_eq!(fake.mapped_pages(), 8);
    assert!(arena.release_transient());
}

#[test]
fn holds_keep_the_transient_pages() {
    let _serial = serial();
    let (fake, arena) = arena(8);
    arena.take(4 * PAGE_BYTES, 0).unwrap();
    assert!(arena.hold().is_none(), "nothing mapped to hold");
    arena.map_transient().unwrap();
    let hold = arena.hold().unwrap();
    let second = arena.hold().unwrap();
    assert_eq!(arena.holds(), 2);
    assert!(!arena.release_transient());
    assert!(arena.transient_mapped());
    drop(hold);
    assert!(!arena.release_transient());
    drop(second);
    assert_eq!(arena.holds(), 0);
    // A backend that cannot unmap now keeps everything as it was.
    fake.refuse_unmap.store(true, Ordering::SeqCst);
    assert!(!arena.release_transient());
    assert!(arena.transient_mapped());
    assert_eq!(fake.mapped_pages(), 4);
    fake.refuse_unmap.store(false, Ordering::SeqCst);
    assert!(arena.release_transient());
    assert_eq!(fake.mapped_pages(), 0);
}

/// Sets (`StartSet`, Gufo #1928's additions to `scratch_arena_test.cpp`):
/// buffers carved after a start map apart from the earlier sets', one set
/// at a time, and a map waits for what the last release let go of.
#[test]
fn sets_map_apart_from_each_other() {
    let _serial = serial();
    let (fake, arena) = arena(64);
    // Set 0: 3 pages with one resident, and 10 pages.
    arena.take(3 * PAGE_BYTES, PAGE_BYTES).unwrap();
    arena.take(10 * PAGE_BYTES, 0).unwrap();
    assert_eq!(arena.start_set(), 1);
    // An empty set is reused.
    assert_eq!(arena.start_set(), 1);
    assert_eq!(arena.take(4 * PAGE_BYTES, 0).unwrap(), BASE + 13 * PAGE_BYTES);
    assert_eq!(arena.start_set(), 2);
    assert_eq!(arena.take(6 * PAGE_BYTES, 0).unwrap(), BASE + 17 * PAGE_BYTES);
    assert_eq!(arena.set_transient_bytes(0), 12 * PAGE_BYTES);
    assert_eq!(arena.set_transient_bytes(1), 4 * PAGE_BYTES);
    assert_eq!(arena.set_transient_bytes(2), 6 * PAGE_BYTES);
    assert_eq!(arena.set_transient_bytes(3), 0);
    assert_eq!(arena.transient_bytes(), 12 * PAGE_BYTES);
    assert_eq!(arena.mapped_set(), None);
    let mapped = |pages: std::ops::Range<usize>| fake.mapped.lock().unwrap()[pages].to_vec();
    for _ in 0..2 {
        let finished = fake.finished.load(Ordering::SeqCst);
        arena.map_transient_set(1).unwrap();
        assert_eq!(fake.finished.load(Ordering::SeqCst), finished + 1);
        assert_eq!(arena.mapped_set(), Some(1));
        assert_eq!(fake.mapped_pages(), 1 + 4);
        assert_eq!(mapped(13..17), [true; 4]);
        // Another set is mapped: nothing changes.
        assert_eq!(arena.map_transient_set(2), Err(ScratchError::OtherSet));
        assert_eq!(arena.mapped_set(), Some(1));
        arena.map_transient_set(1).unwrap();
        assert!(arena.release_transient());
        assert_eq!(arena.mapped_set(), None);
        arena.map_transient_set(2).unwrap();
        assert_eq!(fake.mapped_pages(), 1 + 6);
        assert_eq!(mapped(17..23), [true; 6]);
        assert!(arena.hold().is_some());
        assert!(arena.release_transient());
        assert_eq!(fake.mapped_pages(), 1);
    }
    assert_eq!(arena.map_transient_set(3), Err(ScratchError::OtherSet));
    // Set 0 alone, without the later sets' pages.
    arena.map_transient().unwrap();
    assert_eq!(arena.mapped_set(), Some(0));
    assert_eq!(fake.mapped_pages(), 13);
    assert_eq!(mapped(13..23), [false; 10]);
    assert!(arena.release_transient());
}

#[test]
fn the_end_hands_every_run_back() {
    let _serial = serial();
    let (fake, arena) = arena(8);
    arena.take(4 * PAGE_BYTES, PAGE_BYTES).unwrap();
    arena.map_transient().unwrap();
    drop(arena);
    // The range and its resident and transient runs, four pages.
    assert_eq!(*fake.released.lock().unwrap(), Some((8, 4)));
}
