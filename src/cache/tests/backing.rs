//! Port of the host-testable parts of `tests/cache/backing_test.cpp`, for
//! the on-demand pool: nothing commits before a capture needs it, and a
//! segment is released with its last payload.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, Weak};

use gufo_cache::backing::{
    BackingPoolConfig, CommittedBackingPool, DISPATCH_RESERVE, PageProvider, registration_charged,
    registration_keeps_reserve, resolve,
};
use gufo_cache::resources::{
    BackingProvider, ComponentCacheHooks, ComponentCacheResources, component_cache_resources,
};
use gufo_cache::testing::{FakeAdapter, FakeStream, TARGET};
use gufo_cache::{
    Adapter, BackingClass, ComponentId, Error, HostMemory, LeasedSlot, LedgerStep, Memory,
    PayloadRequest, Region, ResourceCategory, ResourceLedger, ResourceLimits, Result, SlotId,
    StopToken, Stream,
};

type Category = ResourceCategory;

const BLOCK: usize = 64 << 10;
const METADATA: usize = 16 << 10;
const BUDGET: usize = 3 * BLOCK + METADATA;

fn limits(bytes: usize) -> ResourceLimits {
    ResourceLimits::new(bytes, bytes, 0, bytes)
}

/// Host pages that count commits and model a device heap that registrations
/// may charge.
#[derive(Default)]
struct Pages {
    commits: AtomicUsize,
    fail: AtomicBool,
    live: Mutex<Vec<Weak<HostMemory>>>,
    heap: Mutex<Option<usize>>,
    charges: AtomicBool,
    heap_fails: AtomicBool,
}

impl Pages {
    fn live(&self) -> usize {
        self.live
            .lock()
            .expect("live")
            .iter()
            .filter(|memory| memory.strong_count() != 0)
            .count()
    }

    fn set_heap(&self, heap: Option<usize>) {
        *self.heap.lock().expect("heap") = heap;
    }

    fn heap(&self) -> Option<usize> {
        *self.heap.lock().expect("heap")
    }
}

impl PageProvider for Pages {
    fn commit(&self, bytes: usize) -> Result<Arc<dyn Memory>> {
        if self.fail.load(Ordering::Relaxed) {
            return Err(Error::Runtime("cannot commit pinned cache backing".into()));
        }
        self.commits.fetch_add(1, Ordering::Relaxed);
        if self.charges.load(Ordering::Relaxed) {
            let mut heap = self.heap.lock().expect("heap");
            if let Some(free) = heap.as_mut() {
                *free = free.saturating_sub(bytes);
            }
        }
        let memory = HostMemory::zeroed(bytes);
        self.live
            .lock()
            .expect("live")
            .push(Arc::downgrade(&memory));
        Ok(memory)
    }

    fn device_heap_free(&self) -> Option<usize> {
        if self.heap_fails.load(Ordering::Relaxed) {
            return None;
        }
        self.heap()
    }
}

fn pool(
    ledger: &ResourceLedger,
    pages: &Arc<Pages>,
    config: BackingPoolConfig,
) -> CommittedBackingPool {
    CommittedBackingPool::new(ledger, pages.clone(), config).expect("pool")
}

fn config(ram: usize, block: usize, metadata: usize, segment: usize) -> BackingPoolConfig {
    BackingPoolConfig {
        ram_bytes: ram,
        block_bytes: block,
        metadata_headroom_bytes: metadata,
        segment_bytes: segment,
        admit_segment: None,
        keep_segment: None,
        idle_release: None,
        on_event: None,
        ..Default::default()
    }
}

fn free(ledger: &ResourceLedger) -> usize {
    ledger.snapshot().category(Category::BackingFree)
}

fn all_zero(region: &Region) -> bool {
    region.to_vec().expect("host bytes").iter().all(|&b| b == 0)
}

fn fill(region: &Region, value: u8) {
    region.write(&mut |bytes| bytes.fill(value)).expect("write");
}

fn all(region: &Region, value: u8) -> bool {
    region
        .to_vec()
        .expect("host bytes")
        .iter()
        .all(|&b| b == value)
}

#[test]
fn backing() {
    let ledger = ResourceLedger::new(limits(BUDGET));
    let pages = Arc::new(Pages::default());
    {
        let pool = pool(&ledger, &pages, config(BUDGET, BLOCK, METADATA, 0));
        // Nothing commits at construction; the first capture commits the
        // whole capacity as one segment.
        assert_eq!(pool.block_count(), 0);
        assert_eq!(pool.page_commit_allocations(), 0);
        assert_eq!(ledger.snapshot().total_bytes, METADATA);
        let mut state = pool
            .try_acquire(Category::PrivateState, 0)
            .expect("acquire");
        assert_eq!(pool.block_count(), 3);
        assert_eq!(pool.page_commit_allocations(), 1);
        assert_eq!(pool.committed_bytes(), 3 * BLOCK);
        assert_eq!(ledger.snapshot().total_bytes, BUDGET);
        let before = pages.commits.load(Ordering::Relaxed);
        let mut tail = pool.try_acquire(Category::PrivateTail, 0).expect("acquire");
        let mut spill = pool
            .try_acquire(Category::BackingAssigned, 0)
            .expect("acquire");
        let (s, t, p) = (
            state.as_mut().expect("state"),
            tail.as_mut().expect("tail"),
            spill.as_mut().expect("spill"),
        );
        let info = s.info().expect("info");
        assert!(info.bytes == BLOCK && info.reserved);
        assert_ne!(s.bytes().offset(), t.bytes().offset());
        assert!(all_zero(s.bytes()));
        s.convert().expect("convert");
        t.convert().expect("convert");
        p.convert().expect("convert");
        assert_eq!(
            p.info().expect("info").category,
            Category::BackingMaterialized
        );
        assert_eq!(ledger.snapshot().total_bytes, BUDGET);
        assert!(
            pool.try_acquire(Category::PrivateState, 0)
                .expect("acquire")
                .is_none()
        );
        let pin = state
            .as_ref()
            .expect("state")
            .pin_persistence()
            .expect("pin");
        let address = state.as_ref().expect("state").bytes().offset();
        drop(state.take());
        assert!(
            pool.try_acquire(Category::PrivateState, 0)
                .expect("acquire")
                .is_none()
        );
        drop(pin);
        state = pool
            .try_acquire(Category::PrivateState, 0)
            .expect("acquire");
        assert_eq!(state.as_ref().expect("state").bytes().offset(), address);
        // An unconverted reservation cancels.
        drop(state.take());
        ledger.fail_after(LedgerStep::Reserve, 0).expect("fault");
        assert!(
            pool.try_acquire(Category::PrivateTail, 0)
                .expect("acquire")
                .is_none()
        );
        state = pool.try_acquire(Category::PrivateTail, 0).expect("acquire");
        let s = state.as_mut().expect("state");
        ledger.fail_after(LedgerStep::Convert, 0).expect("fault");
        assert!(matches!(s.convert(), Err(Error::Alloc)));
        assert!(s.info().expect("info").reserved);
        s.convert().expect("convert");
        assert_eq!(pages.commits.load(Ordering::Relaxed), before);
        assert!(matches!(
            pool.try_acquire(Category::Metadata, 0),
            Err(Error::InvalidArgument(_))
        ));
        drop((state, tail, spill));
    }
    assert_eq!(ledger.snapshot().total_bytes, 0);
    assert_eq!(pages.live(), 0);
    // Physical memory survives facade and borrower destruction while pinned.
    let survivor;
    {
        let pool = pool(&ledger, &pages, config(BUDGET, BLOCK, METADATA, 0));
        let mut block = pool
            .try_acquire(Category::PrivateState, 0)
            .expect("acquire")
            .expect("block");
        block.convert().expect("convert");
        fill(block.bytes(), 7);
        survivor = block.pin_persistence().expect("pin");
    }
    assert_eq!(pages.live(), 1);
    assert_eq!(ledger.snapshot().total_bytes, 3 * BLOCK);
    drop(survivor);
    assert_eq!(ledger.snapshot().total_bytes, 0);
    assert_eq!(pages.live(), 0);
    // A failed commit declines the capture and keeps only the metadata.
    {
        let pool = pool(&ledger, &pages, config(BUDGET, BLOCK, METADATA, 0));
        pages.fail.store(true, Ordering::Relaxed);
        assert!(
            pool.try_acquire(Category::PrivateTail, 0)
                .expect("acquire")
                .is_none()
        );
        pages.fail.store(false, Ordering::Relaxed);
        assert_eq!(ledger.snapshot().total_bytes, METADATA);
        // A failed conversion of a block charge unwinds the whole segment.
        ledger.fail_after(LedgerStep::Convert, 1).expect("fault");
        assert!(
            pool.try_acquire(Category::PrivateTail, 0)
                .expect("acquire")
                .is_none()
        );
        assert_eq!(ledger.snapshot().total_bytes, METADATA);
        assert_eq!(pages.live(), 0);
    }
    assert_eq!(ledger.snapshot().total_bytes, 0);
    assert!(matches!(
        CommittedBackingPool::new(&ledger, pages.clone(), config(BUDGET, 1, METADATA, 0)),
        Err(Error::InvalidArgument(_))
    ));
    {
        let empty = pool(&ledger, &pages, config(METADATA, BLOCK, METADATA, 0));
        assert_eq!(empty.committed_bytes(), 0);
        assert!(
            empty
                .try_acquire(Category::PrivateTail, 0)
                .expect("acquire")
                .is_none()
        );
    }
    // Filling a large pool repeatedly; the cursor wraps around.
    {
        const COUNT: usize = 128;
        const HEADROOM: usize = (COUNT + 4) * 1024;
        const CAPACITY: usize = COUNT * BLOCK + HEADROOM;
        let large_ledger = ResourceLedger::new(limits(CAPACITY));
        let large = pool(&large_ledger, &pages, config(CAPACITY, BLOCK, HEADROOM, 0));
        let mut held = Vec::with_capacity(COUNT);
        for _ in 0..3 {
            for _ in 0..COUNT {
                held.push(
                    large
                        .try_acquire(Category::PrivateTail, 0)
                        .expect("acquire")
                        .expect("block"),
                );
            }
            assert_eq!(free(&large_ledger), 0);
            assert!(
                large
                    .try_acquire(Category::PrivateTail, 0)
                    .expect("acquire")
                    .is_none()
            );
            held.clear();
            // The free segment stays until released (here explicitly; the
            // server's pool releases it when idle).
            assert_eq!(large.block_count(), COUNT);
            assert!(large.trim(0) > 0);
            assert_eq!(large.block_count(), 0);
            assert_eq!(free(&large_ledger), 0);
        }
    }
    // Competing borrowers may never own the same physical block.
    let pool = pool(&ledger, &pages, config(BUDGET, BLOCK, METADATA, 0));
    let keep = pool
        .try_acquire(Category::PrivateTail, 0)
        .expect("acquire")
        .expect("block");
    let active = AtomicUsize::new(0);
    std::thread::scope(|scope| {
        for _ in 0..8 {
            scope.spawn(|| {
                for _ in 0..100 {
                    let Some(mut block) =
                        pool.try_acquire(Category::PrivateTail, 0).expect("acquire")
                    else {
                        continue;
                    };
                    let bit = 1usize << (block.bytes().offset() / BLOCK);
                    assert_eq!(active.fetch_or(bit, Ordering::SeqCst) & bit, 0);
                    block.convert().expect("convert");
                    assert_ne!(active.fetch_and(!bit, Ordering::SeqCst) & bit, 0);
                }
            });
        }
    });
    drop(keep);
}

#[test]
fn grouped_backing() {
    const PAGES: usize = 12;
    const HEADROOM: usize = 16 << 10;
    const CAPACITY: usize = PAGES * BLOCK + HEADROOM;
    let ledger = ResourceLedger::new(limits(CAPACITY));
    let pages = Arc::new(Pages::default());
    let pin;
    {
        let pool = pool(&ledger, &pages, config(CAPACITY, BLOCK, HEADROOM, 0));
        let mut first = pool
            .try_acquire(Category::PrivateState, 3 * BLOCK - 1)
            .expect("acquire")
            .expect("first");
        assert_eq!(first.bytes().len(), 3 * BLOCK);
        let first_offset = first.bytes().offset();
        fill(first.bytes(), 42);
        first.convert().expect("convert");
        let second = pool
            .try_acquire(Category::BackingAssigned, 9 * BLOCK)
            .expect("acquire")
            .expect("second");
        assert!(second.bytes().same_memory(first.bytes()));
        assert!(
            first_offset + 3 * BLOCK == second.bytes().offset()
                || second.bytes().offset() + 9 * BLOCK == first_offset
        );
        assert!(
            pool.try_acquire(Category::PrivateTail, 2 * BLOCK)
                .expect("acquire")
                .is_none()
        );
        drop(first);
        let reused = pool
            .try_acquire(Category::PrivateTail, 3 * BLOCK)
            .expect("acquire")
            .expect("reused");
        assert_eq!(reused.bytes().offset(), first_offset);
        drop(reused);
        // Capacity released by a row group serves a larger private state;
        // with the segment still held, no other commit is needed.
        let commits = pages.commits.load(Ordering::Relaxed);
        let holder = second;
        let state = pool
            .try_acquire(Category::PrivateState, 3 * BLOCK)
            .expect("acquire");
        assert!(state.is_some() && pages.commits.load(Ordering::Relaxed) == commits);
        drop((state, holder));
        // Without payloads the segment stays until released (idle or an
        // explicit trim); the next capture then commits again.
        assert_eq!(pool.block_count(), PAGES);
        pool.trim(0);
        assert_eq!(pool.block_count(), 0);
        let mut whole = pool
            .try_acquire(Category::PrivateState, PAGES * BLOCK)
            .expect("acquire")
            .expect("whole");
        assert_eq!(pages.commits.load(Ordering::Relaxed), commits + 1);
        whole.convert().expect("convert");
        let whole_pin = whole.pin_persistence().expect("pin");
        assert_eq!(ledger.snapshot().persistence_pinned_bytes, PAGES * BLOCK);
        drop(whole);
        assert!(
            pool.try_acquire(Category::PrivateTail, 0)
                .expect("acquire")
                .is_none()
        );
        drop(whole_pin);
        let anchor = pool
            .try_acquire(Category::PrivateTail, 0)
            .expect("acquire")
            .expect("anchor");
        let active = AtomicUsize::new(0);
        std::thread::scope(|scope| {
            for thread in 0..8usize {
                let pool = &pool;
                let active = &active;
                let anchor_offset = anchor.bytes().offset();
                scope.spawn(move || {
                    let n = 2 + thread % 2;
                    for _ in 0..100 {
                        let category = if thread % 2 == 1 {
                            Category::PrivateState
                        } else {
                            Category::BackingAssigned
                        };
                        let Some(mut group) =
                            pool.try_acquire(category, n * BLOCK).expect("acquire")
                        else {
                            continue;
                        };
                        let index = group.bytes().offset() / BLOCK;
                        assert!(group.bytes().offset() != anchor_offset);
                        let mask = ((1usize << n) - 1) << index;
                        assert_eq!(active.fetch_or(mask, Ordering::SeqCst) & mask, 0);
                        group.convert().expect("convert");
                        assert_eq!(active.fetch_and(!mask, Ordering::SeqCst) & mask, mask);
                    }
                });
            }
        });
        assert_eq!(active.load(Ordering::SeqCst), 0);
        let mut last = pool
            .try_acquire(Category::PrivateState, 4 * BLOCK)
            .expect("acquire")
            .expect("last");
        last.convert().expect("convert");
        pin = last.pin_persistence().expect("pin");
        assert_eq!(pool.page_commit_allocations(), 1);
        drop(anchor);
    }
    // The pages survive the facade while pinned.
    assert_eq!(pages.live(), 1);
    assert_eq!(ledger.snapshot().total_bytes, PAGES * BLOCK);
    drop(pin);
    assert_eq!(ledger.snapshot().total_bytes, 0);
    assert_eq!(pages.live(), 0);
}

#[test]
fn checkpoint_lifetimes() {
    const PAGES: usize = 12;
    const HEADROOM: usize = 16 << 10;
    const CAPACITY: usize = PAGES * BLOCK + HEADROOM;
    let ledger = ResourceLedger::new(limits(CAPACITY));
    let pages = Arc::new(Pages::default());
    {
        let pool = pool(&ledger, &pages, config(CAPACITY, BLOCK, HEADROOM, 0));
        let mut private_states = Vec::new();
        let mut shared_rows = Vec::new();
        // Adjacent checkpoints replace private state but keep sharing older
        // rows; private states come from the top so their holes do not
        // scatter between the long-lived rows.
        for checkpoint in 0..3u8 {
            let mut state = pool
                .try_acquire(Category::PrivateState, 2 * BLOCK)
                .expect("acquire")
                .expect("state");
            let mut rows = pool
                .try_acquire(Category::BackingAssigned, BLOCK)
                .expect("acquire")
                .expect("rows");
            state.convert().expect("convert");
            rows.convert().expect("convert");
            fill(rows.bytes(), checkpoint + 1);
            private_states.push(state);
            shared_rows.push(rows);
        }
        let commits = pages.commits.load(Ordering::Relaxed);
        // A restore joins chunks only when their order advances through
        // adjacent backing addresses.
        for pair in shared_rows.windows(2) {
            assert!(
                pair[1].bytes().follows(pair[0].bytes()),
                "rows are not contiguous"
            );
        }
        private_states.clear();
        assert_eq!(free(&ledger), 9 * BLOCK);
        let mut replacement = pool
            .try_acquire(Category::PrivateState, 9 * BLOCK)
            .expect("acquire")
            .expect("shared rows fragmented released private states");
        replacement.convert().expect("convert");
        fill(replacement.bytes(), 0x7f);
        for (i, rows) in shared_rows.iter().enumerate() {
            assert!(all(rows.bytes(), i as u8 + 1));
        }
        assert_eq!(pages.commits.load(Ordering::Relaxed), commits);
        assert!(
            pool.try_acquire(Category::PrivateTail, 0)
                .expect("acquire")
                .is_none()
        );
        drop(replacement);
        shared_rows.clear();
        // Neither category has a fixed share of the pool.
        for category in [Category::BackingAssigned, Category::PrivateTail] {
            assert!(
                pool.try_acquire(category, PAGES * BLOCK)
                    .expect("acquire")
                    .is_some()
            );
        }
    }
    assert_eq!(ledger.snapshot().total_bytes, 0);
}

#[test]
fn on_demand_backing() {
    // Five blocks in segments of two: nothing commits until a capture needs
    // it, runs stay inside one segment and the last segment is partial.
    const PAGES: usize = 5;
    const HEADROOM: usize = 16 << 10;
    const CAPACITY: usize = PAGES * BLOCK + HEADROOM;
    let ledger = ResourceLedger::new(limits(CAPACITY));
    let pages = Arc::new(Pages::default());
    let asked = Arc::new(AtomicUsize::new(0));
    let admit = Arc::new(AtomicBool::new(true));
    let pin;
    {
        let mut config = config(CAPACITY, BLOCK, HEADROOM, 2 * BLOCK);
        let (a, b) = (asked.clone(), admit.clone());
        config.admit_segment = Some(Arc::new(move |bytes| {
            a.fetch_add(bytes, Ordering::Relaxed);
            b.load(Ordering::Relaxed)
        }));
        let pool = pool(&ledger, &pages, config);
        assert!(pool.block_count() == 0 && pool.page_commit_allocations() == 0);
        assert_eq!(pages.commits.load(Ordering::Relaxed), 0);
        assert_eq!(ledger.snapshot().total_bytes, HEADROOM);
        assert!(
            pool.try_acquire(Category::PrivateState, 3 * BLOCK)
                .expect("acquire")
                .is_none()
        );
        assert_eq!(asked.load(Ordering::Relaxed), 0);
        let mut first = pool
            .try_acquire(Category::PrivateState, 0)
            .expect("acquire")
            .expect("first");
        assert!(pool.block_count() == 2 && pool.page_commit_allocations() == 1);
        assert_eq!(pages.commits.load(Ordering::Relaxed), 1);
        assert_eq!(asked.load(Ordering::Relaxed), 2 * BLOCK);
        assert!(all_zero(first.bytes()));
        first.convert().expect("convert");
        // One free block remains in the first segment; a pair needs the next.
        let pair = pool
            .try_acquire(Category::BackingAssigned, 2 * BLOCK)
            .expect("acquire");
        assert!(pair.is_some() && pool.block_count() == 4);
        assert_eq!(pages.commits.load(Ordering::Relaxed), 2);
        let single = pool
            .try_acquire(Category::PrivateTail, 0)
            .expect("acquire")
            .expect("single");
        assert_eq!(pool.block_count(), 4);
        assert!(single.bytes().follows(first.bytes()) || first.bytes().follows(single.bytes()));
        // A refused segment leaves the pool as it is; capture is declined.
        admit.store(false, Ordering::Relaxed);
        assert!(
            pool.try_acquire(Category::PrivateTail, 0)
                .expect("acquire")
                .is_none()
        );
        assert_eq!(pool.block_count(), 4);
        admit.store(true, Ordering::Relaxed);
        ledger.fail_after(LedgerStep::Reserve, 0).expect("fault");
        assert!(
            pool.try_acquire(Category::PrivateTail, 0)
                .expect("acquire")
                .is_none()
        );
        assert_eq!(pool.block_count(), 4);
        pages.fail.store(true, Ordering::Relaxed);
        assert!(
            pool.try_acquire(Category::PrivateTail, 0)
                .expect("acquire")
                .is_none()
        );
        pages.fail.store(false, Ordering::Relaxed);
        assert_eq!(pool.block_count(), 4);
        assert_eq!(ledger.snapshot().total_bytes, HEADROOM + 4 * BLOCK);
        let mut last = pool
            .try_acquire(Category::PrivateTail, 0)
            .expect("acquire")
            .expect("last");
        assert!(pool.block_count() == PAGES && pool.page_commit_allocations() == 3);
        assert_eq!(pool.committed_bytes(), PAGES * BLOCK);
        assert!(
            pool.try_acquire(Category::PrivateTail, 0)
                .expect("acquire")
                .is_none()
        );
        assert_eq!(pool.page_commit_allocations(), 3);
        last.convert().expect("convert");
        pin = last.pin_persistence().expect("pin");
        // Released blocks serve later captures without another segment: the
        // pair's segment stays until a trim, then the next pair commits it
        // again.
        drop(pair);
        assert_eq!(pool.page_commit_allocations(), 3);
        pool.trim(0);
        assert_eq!(pool.page_commit_allocations(), 2);
        let again = pool
            .try_acquire(Category::PrivateState, 2 * BLOCK)
            .expect("acquire");
        assert!(again.is_some() && pool.page_commit_allocations() == 3);
        drop((first, single, last));
    }
    // A segment and its pages survive the facade while pinned.
    assert_eq!(pages.live(), 1);
    drop(pin);
    assert_eq!(ledger.snapshot().total_bytes, 0);
    assert_eq!(pages.live(), 0);
    // Racing captures commit once per segment and never share a block.
    const MANY: usize = 64;
    const MANY_HEADROOM: usize = (MANY + 4) * 1024;
    const MANY_CAPACITY: usize = MANY * BLOCK + MANY_HEADROOM;
    let racing_ledger = ResourceLedger::new(limits(MANY_CAPACITY));
    let pool = pool(
        &racing_ledger,
        &pages,
        config(MANY_CAPACITY, BLOCK, MANY_HEADROOM, 8 * BLOCK),
    );
    let owned: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());
    let key = |region: &Region| {
        (
            Arc::as_ptr(region.memory()).cast::<()>() as usize,
            region.offset(),
        )
    };
    std::thread::scope(|scope| {
        for _ in 0..8 {
            scope.spawn(|| {
                let mut held = Vec::new();
                let release = |held: &mut Vec<gufo_cache::backing::BackingBlock>| {
                    let mut owned = owned.lock().expect("owned");
                    for block in held.drain(..) {
                        let k = key(block.bytes());
                        owned.retain(|&o| o != k);
                    }
                };
                for _ in 0..200 {
                    let Some(mut block) =
                        pool.try_acquire(Category::PrivateTail, 0).expect("acquire")
                    else {
                        release(&mut held);
                        continue;
                    };
                    {
                        let mut owned = owned.lock().expect("owned");
                        let k = key(block.bytes());
                        assert!(!owned.contains(&k));
                        owned.push(k);
                    }
                    block.convert().expect("convert");
                    held.push(block);
                    if held.len() == 12 {
                        release(&mut held);
                    }
                }
                release(&mut held);
            });
        }
    });
    assert!(owned.lock().expect("owned").is_empty());
    assert_eq!(pool.block_count() % 8, 0);
    assert_eq!(pool.page_commit_allocations(), pool.block_count() / 8);
    let mut every = Vec::new();
    while let Some(block) = pool.try_acquire(Category::PrivateTail, 0).expect("acquire") {
        every.push(block);
    }
    assert_eq!(every.len(), MANY);
    assert_eq!(pool.page_commit_allocations(), MANY / 8);
    drop(every);
    assert_eq!(pool.page_commit_allocations(), MANY / 8);
    pool.release_free();
    assert_eq!(pool.page_commit_allocations(), 0);
}

#[test]
fn heap_reserve_segments() {
    // Gufo #781: 2.9 GiB of heap free, where registered pages are not
    // charged.
    const TIGHT_HEAP: u64 = 2_912_776_192;
    assert!(registration_keeps_reserve(TIGHT_HEAP, TIGHT_HEAP));
    assert!(!registration_keeps_reserve(TIGHT_HEAP, TIGHT_HEAP - 4096));
    assert!(registration_keeps_reserve(
        DISPATCH_RESERVE + 100,
        DISPATCH_RESERVE
    ));
    assert!(!registration_keeps_reserve(
        DISPATCH_RESERVE + 100,
        DISPATCH_RESERVE - 1
    ));
    // Heap freed concurrently does not refuse a registration.
    assert!(registration_keeps_reserve(TIGHT_HEAP, TIGHT_HEAP + 4096));
    // A charge of at least half the segment marks a charging host.
    const GIB: u64 = 1 << 30;
    assert!(registration_charged(GIB, 10 * GIB, 9 * GIB));
    assert!(registration_charged(GIB, 10 * GIB, 10 * GIB - GIB / 2));
    assert!(!registration_charged(GIB, 10 * GIB, 10 * GIB - GIB / 2 + 1));
    assert!(!registration_charged(GIB, TIGHT_HEAP, TIGHT_HEAP));
    assert!(!registration_charged(GIB, TIGHT_HEAP, TIGHT_HEAP + 4096));
    // A segment is kept unless its own registration took the device heap
    // below the dispatch reserve, however little was free before (#781).
    const CAPACITY: usize = 4 * BLOCK + METADATA;
    let ledger = ResourceLedger::new(limits(CAPACITY));
    let pages = Arc::new(Pages::default());
    let asked: Arc<Mutex<Vec<[usize; 3]>>> = Arc::default();
    let mut config = config(CAPACITY, BLOCK, METADATA, BLOCK);
    let recorded = asked.clone();
    config.keep_segment = Some(Arc::new(move |bytes, before, after| {
        recorded.lock().expect("asked").push([bytes, before, after]);
        registration_keeps_reserve(before as u64, after as u64)
    }));
    let pool = pool(&ledger, &pages, config);
    const TIGHT: usize = 1 << 30;
    pages.set_heap(Some(TIGHT));
    let kept = pool
        .try_acquire(Category::PrivateState, 0)
        .expect("acquire");
    assert!(kept.is_some() && pool.block_count() == 1);
    assert_eq!(pages.commits.load(Ordering::Relaxed), 1);
    assert_eq!(*asked.lock().expect("asked"), vec![[BLOCK, TIGHT, TIGHT]]);
    pages.charges.store(true, Ordering::Relaxed);
    assert!(
        pool.try_acquire(Category::PrivateState, 0)
            .expect("acquire")
            .is_none()
    );
    assert!(pool.block_count() == 1 && pages.commits.load(Ordering::Relaxed) == 2);
    assert_eq!(
        asked.lock().expect("asked").last().expect("asked")[2],
        TIGHT - BLOCK
    );
    assert_eq!(ledger.snapshot().total_bytes, METADATA + BLOCK);
    assert_eq!(pages.live(), 1);
    pages.set_heap(Some(DISPATCH_RESERVE as usize + BLOCK));
    let charged = pool
        .try_acquire(Category::PrivateState, 0)
        .expect("acquire");
    assert!(charged.is_some() && pool.block_count() == 2);
    assert_eq!(pages.heap(), Some(DISPATCH_RESERVE as usize));
    pages.heap_fails.store(true, Ordering::Relaxed);
    assert!(
        pool.try_acquire(Category::PrivateState, 0)
            .expect("acquire")
            .is_none()
    );
    assert!(pool.block_count() == 2 && pages.commits.load(Ordering::Relaxed) == 3);
}

fn request(component: u32, category: Category, end: u64, bytes: usize) -> PayloadRequest {
    PayloadRequest {
        component: ComponentId(component),
        category,
        first: 0,
        end,
        bytes,
    }
}

#[test]
fn capture_capacity() {
    const PAGES: usize = 6;
    const HEADROOM: usize = 16 << 10;
    const CAPACITY: usize = PAGES * BLOCK + HEADROOM;
    let ledger = ResourceLedger::new(limits(CAPACITY));
    let pages = Arc::new(Pages::default());
    let pool = pool(
        &ledger,
        &pages,
        config(CAPACITY, BLOCK, HEADROOM, 3 * BLOCK),
    );
    let mut capture = [
        request(1, Category::PrivateState, 0, 2 * BLOCK - 1),
        request(2, Category::BackingAssigned, 8, BLOCK + 1),
    ];
    let before = ledger.snapshot();
    assert!(pool.can_fit(&capture, 0));
    assert!(pool.can_fit(&[], 0));
    // Budget that payloads outside the pool hold (rows sharing session
    // pages) is capacity the pool cannot grow into: the capture needs four
    // blocks (Gufo #1308).
    assert!(pool.can_fit(&capture, 2 * BLOCK));
    assert!(!pool.can_fit(&capture, 2 * BLOCK + 1));
    assert!(!pool.can_fit(&capture, usize::MAX));
    // Capacity checks neither commit pages nor charge metadata.
    assert!(pool.block_count() == 0 && ledger.snapshot() == before);
    assert_eq!(pages.commits.load(Ordering::Relaxed), 0);
    let mut first = pool
        .try_acquire(Category::PrivateState, 2 * BLOCK)
        .expect("acquire")
        .expect("first");
    assert!(pool.block_count() == 3 && pool.can_fit(&capture, 0));
    let second = pool
        .try_acquire(Category::PrivateTail, BLOCK)
        .expect("acquire")
        .expect("second");
    // Only three uncommitted blocks.
    assert!(!pool.can_fit(&capture, 0));
    first.convert().expect("convert");
    let pin = first.pin_persistence().expect("pin");
    drop(first);
    // Persistence retains the assignment.
    assert!(!pool.can_fit(&capture, 0));
    drop(pin);
    assert!(pool.can_fit(&capture, 0));
    let third = pool
        .try_acquire(Category::PrivateState, 3 * BLOCK)
        .expect("acquire");
    assert!(third.is_some() && pool.block_count() == PAGES);
    drop(third);
    let saved = ledger.snapshot();
    assert!(pool.can_fit(&capture, 0));
    assert_eq!(ledger.snapshot(), saved);
    // A payload cannot cross a segment.
    capture[0].bytes = 3 * BLOCK + 1;
    assert!(!pool.can_fit(&capture, 0));
    capture[0].bytes = usize::MAX;
    assert!(!pool.can_fit(&capture, 0));
    capture[0].bytes = 3 * BLOCK;
    capture[1].bytes = 3 * BLOCK;
    assert!(!pool.can_fit(&capture, 0));
    drop(second);
    assert!(pool.can_fit(&capture, 0));
    let a = pool
        .try_acquire(capture[0].category, capture[0].bytes)
        .expect("acquire");
    let b = pool
        .try_acquire(capture[1].category, capture[1].bytes)
        .expect("acquire");
    assert!(a.is_some() && b.is_some() && !pool.can_fit(&capture, 0));
    drop((a, b));
    let mut scattered: Vec<_> = (0..PAGES)
        .map(|_| {
            pool.try_acquire(Category::PrivateTail, 0)
                .expect("acquire")
                .expect("block")
        })
        .map(Some)
        .collect();
    for i in [1, 3, 5] {
        scattered[i] = None;
    }
    capture[0].bytes = 2 * BLOCK;
    assert!(pool.can_fit(&capture[..1], 0));
    assert!(
        pool.try_acquire(capture[0].category, capture[0].bytes)
            .expect("acquire")
            .is_none()
    );
}

#[test]
fn borrowed_pool_lifetime() {
    let ledger = ResourceLedger::new(limits(2 * BUDGET + (1 << 20)));
    let pages = Arc::new(Pages::default());
    {
        let adapter = Arc::new(FakeAdapter::new(4));
        let slot = LeasedSlot::new(
            &ledger,
            adapter.clone(),
            Box::new(FakeStream::new()),
            SlotId(1),
            None,
        )
        .expect("slot");
        let mut lease = slot.acquire(None, &StopToken::none()).expect("lease");
        let tokens: [u32; 5] = [1, 2, 3, 4, 5];
        adapter
            .append(lease.execution().expect("execution"), &tokens, &tokens)
            .expect("append");
        let rows;
        {
            let pool = pool(&ledger, &pages, config(BUDGET, BLOCK, METADATA, 0));
            let block = pool
                .try_acquire(Category::BackingAssigned, 0)
                .expect("acquire")
                .expect("block");
            let commits = pages.commits.load(Ordering::Relaxed);
            rows = block
                .borrow(
                    &mut lease,
                    TARGET,
                    0,
                    tokens.len() as u64,
                    4 * tokens.len(),
                    None,
                )
                .expect("borrow");
            assert_eq!(pages.commits.load(Ordering::Relaxed), commits);
            // Capacity padding stays charged.
            assert_eq!(rows.bytes(), BLOCK);
        }
        lease.commit().expect("commit");
        // Preserve into the segment after the pool facade is gone.
        let _lease = slot.acquire(None, &StopToken::none()).expect("lease");
        assert!(rows.location().is_none());
        let pin = rows.pin(&StopToken::none()).expect("pin");
        let owner = pin
            .owner()
            .expect("owner")
            .prefix(4 * tokens.len())
            .expect("prefix");
        let expected: Vec<u8> = tokens.iter().flat_map(|t| t.to_le_bytes()).collect();
        assert_eq!(owner.to_vec().expect("host bytes"), expected);
    }
    assert_eq!(ledger.snapshot().total_bytes, 0);
    assert_eq!(pages.live(), 0);
}

/// A segment without payloads is released by a trim (the idle release's),
/// never while any region of it is held.
#[test]
fn release_on_last_drop() {
    const CAPACITY: usize = 4 * BLOCK + METADATA;
    let ledger = ResourceLedger::new(limits(CAPACITY));
    let pages = Arc::new(Pages::default());
    let pool = pool(
        &ledger,
        &pages,
        config(CAPACITY, BLOCK, METADATA, 2 * BLOCK),
    );
    let request = request(3, Category::PrivateState, 0, BLOCK);
    let mut block = pool
        .try_acquire(request.category, request.bytes)
        .expect("acquire")
        .expect("block");
    block.convert().expect("convert");
    let payload = block.take_payload().expect("payload");
    let other = pool
        .try_acquire(Category::PrivateTail, 0)
        .expect("acquire")
        .expect("other");
    assert_eq!(pages.live(), 1);
    assert_eq!(ledger.snapshot().total_bytes, METADATA + 2 * BLOCK);
    // A pinned region of the payload keeps the segment.
    let pin = payload.pin_rows(&StopToken::none()).expect("pin");
    drop(payload);
    drop(other);
    assert_eq!(pages.live(), 1);
    // The resolved region names the provider's own memory at the same offset.
    let bytes = pin.bytes().expect("bytes").clone();
    let resolved = resolve(&bytes).expect("resolve");
    assert!(resolved.downcast::<HostMemory>().is_some());
    assert_eq!(resolved.offset(), bytes.offset());
    drop(pin);
    assert_eq!(pool.trim(0), 0, "a held region keeps its segment");
    drop(bytes);
    assert_eq!(pages.live(), 1, "kept until trimmed");
    // A resolved region keeps the pages alive, not the segment's blocks.
    assert_eq!(pool.trim(0), 2 * BLOCK);
    assert_eq!(pages.live(), 1);
    drop(resolved);
    assert_eq!(pages.live(), 0);
    assert_eq!(pool.block_count(), 0);
    assert_eq!(ledger.snapshot().total_bytes, METADATA);
    // The next capture commits again.
    let again = pool.try_acquire(Category::PrivateTail, 0).expect("acquire");
    assert!(again.is_some() && pages.commits.load(Ordering::Relaxed) == 2);
}

/// An adapter whose backing plan comes from the test.
struct Planned {
    inner: FakeAdapter,
    plan: Vec<BackingClass>,
}

impl Adapter for Planned {
    type Slot = <FakeAdapter as Adapter>::Slot;

    fn is_valid(&self, slot: &Self::Slot) -> bool {
        slot.is_valid()
    }

    fn backing_plan(&self, _ram_bytes: usize) -> Vec<BackingClass> {
        self.plan.clone()
    }
    fn capabilities(&self) -> gufo_cache::Capabilities {
        self.inner.capabilities()
    }
    fn components(&self) -> &[gufo_cache::ComponentDescriptor] {
        self.inner.components()
    }
    fn compatibility_identity(&self) -> gufo_cache::Identity {
        self.inner.compatibility_identity()
    }
    fn create_slot(&self, guard: gufo_cache::SlotGuard<Self::Slot>) -> Result<Self::Slot> {
        self.inner.create_slot(guard)
    }
    fn positions(&self, slot: &Self::Slot) -> Vec<gufo_cache::ComponentPosition> {
        self.inner.positions(slot)
    }
    fn plan_prefill(&self, slot: &Self::Slot, first: u64, end: u64) -> Vec<u64> {
        self.inner.plan_prefill(slot, first, end)
    }
    fn begin_restore(
        &self,
        slot: &mut Self::Slot,
        positions: &[gufo_cache::ComponentPosition],
    ) -> Result<()> {
        self.inner.begin_restore(slot, positions)
    }
    fn capture_private(
        &self,
        slot: &Self::Slot,
        id: ComponentId,
        destination: &Region,
        stream: &mut dyn Stream,
    ) -> Result<gufo_cache::Completion> {
        self.inner.capture_private(slot, id, destination, stream)
    }
    fn copy_rows_out(
        &self,
        slot: &Self::Slot,
        id: ComponentId,
        first: u64,
        end: u64,
        destination: &Region,
        stream: &mut dyn Stream,
    ) -> Result<gufo_cache::Completion> {
        self.inner
            .copy_rows_out(slot, id, first, end, destination, stream)
    }
    fn copy_rows_in(
        &self,
        slot: &mut Self::Slot,
        id: ComponentId,
        first: u64,
        end: u64,
        source: &Region,
        stream: &mut dyn Stream,
    ) -> Result<gufo_cache::Completion> {
        self.inner
            .copy_rows_in(slot, id, first, end, source, stream)
    }
    fn load_private(
        &self,
        slot: &mut Self::Slot,
        id: ComponentId,
        source: &Region,
        stream: &mut dyn Stream,
    ) -> Result<gufo_cache::Completion> {
        self.inner.load_private(slot, id, source, stream)
    }
    fn validate(
        &self,
        slot: &mut Self::Slot,
        positions: &[gufo_cache::ComponentPosition],
    ) -> Result<bool> {
        self.inner.validate(slot, positions)
    }
    fn invalidate(&self, slot: &mut Self::Slot) -> bool {
        self.inner.invalidate(slot)
    }
}

type Logs = Arc<Mutex<Vec<String>>>;

fn resources(
    plan: Vec<BackingClass>,
    pages: &Arc<Pages>,
    ledger: &ResourceLedger,
    streams: usize,
    ceiling: usize,
) -> (Result<ComponentCacheResources<Planned>>, Logs) {
    let logs: Logs = Arc::default();
    let (warn, info) = (logs.clone(), logs.clone());
    let mut hooks = ComponentCacheHooks::new(
        Arc::new(move || ceiling),
        Arc::new(move |line: &str| warn.lock().expect("logs").push(format!("warn {line}"))),
        Arc::new(move |line: &str| info.lock().expect("logs").push(format!("info {line}"))),
    );
    hooks.transfer_streams = streams;
    let backing = BackingProvider {
        pages: pages.clone(),
        streams: Arc::new(|| Some(FakeStream::boxed())),
        restore_streams: None,
        background_streams: None,
        restore_beside_decode: false,
        staging: Arc::new(|bytes| Ok(HostMemory::region(bytes))),
        copy_observed_rows: None,
        owner: None,
        state_pages: None,
        shared_rows: None,
    };
    let adapter = Arc::new(Planned {
        inner: FakeAdapter::new(4),
        plan,
    });
    (
        component_cache_resources(adapter, ledger, hooks, backing),
        logs,
    )
}

#[test]
fn resources_commit_on_demand() {
    let ledger = ResourceLedger::new(limits(64 << 20));
    let pages = Arc::new(Pages::default());
    // Zero transfer streams are refused (Gufo #1108).
    assert!(matches!(
        resources(Vec::new(), &pages, &ledger, 0, usize::MAX).0,
        Err(Error::InvalidArgument(_))
    ));
    // An adapter without exactly one backing class cannot commit backing.
    let (resources_without, _) = resources(Vec::new(), &pages, &ledger, 4, usize::MAX);
    let without = resources_without.expect("resources");
    let commit = without.commit_backing.clone().expect("commit");
    assert!(matches!(commit(1 << 20), Err(Error::Runtime(_))));
    assert!(matches!(
        (without.allocate)(&request(3, Category::PrivateState, 0, 32)),
        Err(Error::Exhausted)
    ));
    let plan = vec![BackingClass {
        block_bytes: 4096,
        blocks: 8,
        metadata_bytes: 64 << 10,
    }];
    let (built, logs) = resources(plan, &pages, &ledger, 4, usize::MAX);
    let cache = built.expect("resources");
    assert!(cache.prepare_prefill.is_some() && cache.backing_activity.is_some());
    (cache.commit_backing.clone().expect("commit"))(1 << 20).expect("commit");
    // Sizing commits nothing.
    assert_eq!(pages.commits.load(Ordering::Relaxed), 0);
    assert!(logs.lock().expect("logs").iter().any(|line| {
        line.starts_with("info schema=component-cache-v1 event=backing_prepared committed_bytes=0")
    }));
    let metrics = cache.backing_metrics.clone().expect("metrics");
    assert_eq!(metrics().committed_bytes, 0);
    let private = request(3, Category::PrivateState, 0, 32);
    assert!((cache.can_capture.clone().expect("can capture"))(&[
        private
    ]));
    // A payload above its class is refused.
    assert!(matches!(
        (cache.allocate)(&request(3, Category::PrivateState, 0, 4097)),
        Err(Error::Logic(_))
    ));
    let buffer = (cache.allocate)(&private).expect("allocate");
    assert_eq!(buffer.region().len(), 4096);
    assert_eq!(pages.commits.load(Ordering::Relaxed), 1);
    assert!(
        logs.lock()
            .expect("logs")
            .iter()
            .any(|line| line.starts_with("info schema=component-cache-v1 event=backing_grown committed_bytes=32768 segments=1"))
    );
    let payload = buffer.finish().expect("finish");
    assert_eq!(payload.category(), Category::PrivateState);
    assert_eq!(metrics().segments, 1);
    drop(payload);
    // A free segment stays committed until a trim or the idle release.
    assert_eq!(metrics().segments, 1);
    assert_eq!(pages.live(), 1);
    // Growth refused by the host reserve is logged once.
    let plan = vec![BackingClass {
        block_bytes: 4096,
        blocks: 8,
        metadata_bytes: 64 << 10,
    }];
    let (built, logs) = resources(plan, &pages, &ledger, 4, 4096);
    let limited = built.expect("resources");
    (limited.commit_backing.clone().expect("commit"))(1 << 20).expect("commit");
    for _ in 0..2 {
        assert!(matches!(
            (limited.allocate)(&private),
            Err(Error::Exhausted)
        ));
    }
    let refusals = logs
        .lock()
        .expect("logs")
        .iter()
        .filter(|line| line.contains("event=backing_limited reason=host_reserve"))
        .count();
    assert_eq!(refusals, 1);
}

/// Resources that end release the segments their backing committed: the
/// pool's own segment admission does not keep it.
#[test]
fn ended_resources_release_their_backing() {
    let ledger = ResourceLedger::new(limits(64 << 20));
    let pages = Arc::new(Pages::default());
    let plan = vec![BackingClass {
        block_bytes: 4096,
        blocks: 8,
        metadata_bytes: 64 << 10,
    }];
    let (built, _) = resources(plan, &pages, &ledger, 4, usize::MAX);
    let cache = built.expect("resources");
    (cache.commit_backing.clone().expect("commit"))(1 << 20).expect("commit");
    let payload = (cache.allocate)(&request(3, Category::PrivateState, 0, 32))
        .expect("allocate")
        .finish()
        .expect("finish");
    drop(payload);
    assert_eq!(pages.live(), 1);
    drop(cache);
    assert_eq!(pages.live(), 0, "ended resources keep their backing");
}
