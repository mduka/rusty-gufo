//! The RAM cache's lendable range and the pool's lending (Gufo's
//! `tests/mem/cache_lending_test.cpp` and `region_test.cpp` lending cases,
//! without the device) on a host fake: committed pages count as lendable,
//! the pool borrows them below its floor for regions, a region's release
//! returns them to the range and its owner, a page in use on the host is
//! never lent, an address whose mapping failed is never mapped again, free
//! pages go back to the driver under host pressure and come back at their
//! addresses behind the remap barrier, and a range that ends leaves its
//! pages to the pool.

use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use gufo_mem::{
    LendBackend, LendableRange, LendingRange, PAGE_BYTES, PagePool, Region, RegionShape,
    ReleasedPages, RemapBarrier, StateBackend, StateLedger, ViewDecommit, ViewMapError,
};

/// One physical page; handles of one page share its id.
#[derive(Clone, Debug)]
struct FakePage {
    id: Arc<usize>,
}

#[derive(Default)]
struct FakeRange {
    slots: Mutex<Vec<Option<FakePage>>>,
}

enum ViewSlot {
    Never,
    Mapped(FakePage),
    Lent(FakePage),
    /// Kept for good: a failed map or decommit.
    Retained,
    /// Lost its page (a decommit, or the range's end).
    Unmapped,
}

struct FakeView {
    base: usize,
    slots: Mutex<Vec<ViewSlot>>,
    /// Page indices a host access uses now.
    busy: Mutex<HashSet<usize>>,
}

#[derive(Default)]
struct Fake {
    next_id: AtomicUsize,
    next_base: AtomicUsize,
    /// The next view map fails after mapping: the index loses its mapping.
    fail_after_map: AtomicBool,
    /// The next decommit cannot unmap its page nor give the CPU its view
    /// back.
    fail_unmap: AtomicBool,
    released_views: AtomicUsize,
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

impl StateBackend for Fake {
    type Page = FakePage;
    type Range = FakeRange;
    type Whole = Vec<u8>;
    type Home = ();

    fn create_page(&self) -> Option<FakePage> {
        Some(FakePage { id: Arc::new(self.next_id.fetch_add(1, Ordering::SeqCst)) })
    }

    fn page_key(&self, page: &FakePage) -> Option<usize> {
        Some(*page.id)
    }

    fn reserve(&self, pages: usize) -> Option<FakeRange> {
        Some(FakeRange { slots: Mutex::new(vec![None; pages]) })
    }

    fn address(&self, _range: &FakeRange) -> usize {
        0x10_0000_0000
    }

    fn map(&self, range: &FakeRange, index: usize, page: FakePage) -> Result<(), FakePage> {
        let mut slots = lock(&range.slots);
        match slots.get_mut(index) {
            Some(slot @ None) => {
                *slot = Some(page);
                Ok(())
            }
            _ => Err(page),
        }
    }

    fn set_access(&self, _range: &FakeRange, _first: usize, _count: usize) -> bool {
        true
    }

    fn unmap(&self, range: &FakeRange, first: usize, count: usize) -> Vec<FakePage> {
        let mut slots = lock(&range.slots);
        slots[first..first + count].iter_mut().filter_map(Option::take).collect()
    }

    fn clear(&self, _range: &FakeRange, _pages: &[usize]) -> bool {
        true
    }

    fn allocate_whole(&self, _home: &(), bytes: usize) -> Option<Vec<u8>> {
        Some(vec![0; bytes])
    }

    fn whole_address(&self, whole: &Vec<u8>) -> usize {
        whole.as_ptr() as usize
    }
}

impl LendBackend for Fake {
    type View = FakeView;

    fn reserve_view(&self, pages: usize) -> Option<FakeView> {
        let base = (self.next_base.fetch_add(pages + 1, Ordering::SeqCst) + 1) * PAGE_BYTES;
        Some(FakeView {
            base,
            slots: Mutex::new((0..pages).map(|_| ViewSlot::Never).collect()),
            busy: Mutex::default(),
        })
    }

    fn view_address(&self, view: &FakeView) -> usize {
        view.base
    }

    fn map_view(
        &self,
        view: &FakeView,
        index: usize,
        page: FakePage,
    ) -> Result<(), ViewMapError<FakePage>> {
        let mut slots = lock(&view.slots);
        if !matches!(slots[index], ViewSlot::Never | ViewSlot::Unmapped) {
            return Err(ViewMapError::Unusable(page));
        }
        if self.fail_after_map.swap(false, Ordering::SeqCst) {
            // The view keeps the page at the address for good.
            slots[index] = ViewSlot::Retained;
            drop(page);
            return Err(ViewMapError::Retained);
        }
        slots[index] = ViewSlot::Mapped(page);
        Ok(())
    }

    fn lend_view(&self, view: &FakeView, index: usize) -> Option<FakePage> {
        if lock(&view.busy).contains(&index) {
            return None;
        }
        let mut slots = lock(&view.slots);
        let ViewSlot::Mapped(page) = std::mem::replace(&mut slots[index], ViewSlot::Unmapped)
        else {
            return None;
        };
        let lent = page.clone();
        slots[index] = ViewSlot::Lent(page);
        Some(lent)
    }

    fn take_back_view(
        &self,
        view: &FakeView,
        index: usize,
        page: FakePage,
    ) -> Result<(), FakePage> {
        let mut slots = lock(&view.slots);
        match &slots[index] {
            ViewSlot::Lent(own) if Arc::ptr_eq(&own.id, &page.id) => {}
            _ => return Err(page),
        }
        let ViewSlot::Lent(own) = std::mem::replace(&mut slots[index], ViewSlot::Unmapped) else {
            unreachable!();
        };
        slots[index] = ViewSlot::Mapped(own);
        Ok(())
    }

    fn decommit_view(&self, view: &FakeView, indices: &[usize]) -> Vec<ViewDecommit<FakePage>> {
        let busy = lock(&view.busy).clone();
        let mut slots = lock(&view.slots);
        indices
            .iter()
            .map(|&index| {
                if busy.contains(&index) || !matches!(slots[index], ViewSlot::Mapped(_)) {
                    return ViewDecommit::Kept;
                }
                if self.fail_unmap.swap(false, Ordering::SeqCst) {
                    slots[index] = ViewSlot::Retained;
                    return ViewDecommit::Retired;
                }
                match std::mem::replace(&mut slots[index], ViewSlot::Unmapped) {
                    ViewSlot::Mapped(page) => ViewDecommit::Released(page),
                    _ => unreachable!(),
                }
            })
            .collect()
    }

    fn release_view(&self, view: &FakeView, done: ReleasedPages<FakePage>) {
        if !lock(&view.busy).is_empty() {
            done(Vec::new());
            return;
        }
        self.released_views.fetch_add(1, Ordering::SeqCst);
        let pages = lock(&view.slots)
            .iter_mut()
            .filter_map(|slot| match std::mem::replace(slot, ViewSlot::Unmapped) {
                ViewSlot::Mapped(page) => Some(page),
                _ => None,
            })
            .collect();
        done(pages);
    }
}

/// One test at a time: they share the process's ledger.
fn serial() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    lock(&LOCK)
}

/// A pool whose thread is stopped, so pages move only through the test's
/// calls (as the C++ test stops the process pool). `may_create` answers for
/// free 2 MiB blocks above the floor.
fn pool(may_create: bool) -> Arc<PagePool<Fake>> {
    let pool = PagePool::new(
        Arc::new(Fake::default()),
        Box::new(move |_| may_create),
        Box::new(|| 0),
        0,
        None,
    )
    .expect("pool thread");
    pool.stop();
    pool
}

/// An owner that lends every committed page it is asked for, as a cache
/// whose payloads are all free, and records the pages that come back.
struct Owner {
    restored: Arc<Mutex<Vec<usize>>>,
}

fn own(range: &LendingRange<Fake>) -> Owner {
    let restored = Arc::new(Mutex::new(Vec::new()));
    let lent = Arc::new(Mutex::new(HashSet::new()));
    let pages = range.bytes() / PAGE_BYTES;
    let chosen = lent.clone();
    let back = restored.clone();
    range.set_owner(
        Arc::new(move |want, out: &mut Vec<usize>| {
            let mut lent = lock(&chosen);
            let start = out.len();
            for p in (0..pages).rev() {
                if out.len() - start == want {
                    break;
                }
                if lent.insert(p) {
                    out.push(p);
                }
            }
            out.len() - start
        }),
        Arc::new(move |p| {
            lock(&lent).remove(&p);
            lock(&back).push(p);
        }),
    );
    Owner { restored }
}

/// Committed pages are lendable; a region borrows them and its release
/// brings them back to the range and its owner, still mapped there.
#[test]
fn regions_borrow_cache_pages_and_return_them() {
    let _serial = serial();
    let pool = pool(true);
    let ledger = StateLedger::process();
    let before = ledger.totals().lendable_bytes;
    let range = LendingRange::create(&pool, 4 * PAGE_BYTES).expect("range");
    assert!(range.commit(0, 4, false));
    assert_eq!(range.committed_pages(), 4);
    assert_eq!(ledger.totals().lendable_bytes, before + 4 * PAGE_BYTES);
    // Without an owner nothing is lent.
    assert_eq!(pool.borrow(2), 0);
    let owner = own(&range);
    assert_eq!(pool.borrow(2), 2);
    assert_eq!(range.lent_pages(), 2);
    assert_eq!(ledger.totals().lendable_bytes, before + 2 * PAGE_BYTES);
    assert_eq!(pool.stats().lent, 2);
    {
        // The lent pages are recycled pages: a region maps them first.
        let region = Region::create(
            Some(&pool),
            pool.backend(),
            &(),
            RegionShape::new(4096, 2 * PAGE_BYTES / 4096),
            None,
            1,
        )
        .expect("region");
        region.ensure(region.shape().rows).expect("rows");
        assert_eq!(pool.stats().free_pages, 0);
        assert_eq!(pool.stats().created_on_demand, 0);
        assert_eq!(range.lent_pages(), 2);
    }
    // The region released them: back in the range, committed again.
    assert_eq!(range.lent_pages(), 0);
    assert_eq!(range.committed_pages(), 4);
    assert_eq!(pool.stats().returned, 2);
    let mut restored = lock(&owner.restored).clone();
    restored.sort_unstable();
    assert_eq!(restored, [2, 3]);
    assert_eq!(ledger.totals().lendable_bytes, before + 4 * PAGE_BYTES);
    drop(range);
    assert_eq!(ledger.totals().lendable_bytes, before);
    // The range's pages went to the pool for regions.
    assert_eq!(pool.stats().free_pages, 4);
    pool.release_free(usize::MAX);
}

/// A page the host is using is never lent: the owner gets it back at once.
#[test]
fn pages_in_use_on_the_host_are_not_lent() {
    let _serial = serial();
    let pool = pool(true);
    let range = LendingRange::create(&pool, 2 * PAGE_BYTES).expect("range");
    assert!(range.commit(0, 2, false));
    let owner = own(&range);
    lock(&range.view().busy).insert(1);
    // The owner picks both; page 1 is busy and comes back, page 0 goes.
    assert_eq!(pool.borrow(2), 1);
    assert_eq!(*lock(&owner.restored), [1]);
    assert_eq!(range.lent_pages(), 1);
    lock(&range.view().busy).clear();
    pool.release_free(usize::MAX);
    // Released from the pool's free pages, the lent page went home.
    assert_eq!(range.lent_pages(), 0);
}

/// Commits stop at the host floor, and an address whose mapping failed
/// after it was made is never mapped again.
#[test]
fn commits_respect_the_floor_and_retire_lost_addresses() {
    let _serial = serial();
    let refusing = pool(false);
    let range = LendingRange::create(&refusing, 2 * PAGE_BYTES).expect("range");
    // Below the floor (no free 2 MiB blocks, MemAvailable 0): no page.
    assert!(!range.commit(0, 2, true));
    assert_eq!(range.committed_pages(), 0);
    drop(range);

    let pool = pool(true);
    let range = LendingRange::create(&pool, 2 * PAGE_BYTES).expect("range");
    pool.backend().fail_after_map.store(true, Ordering::SeqCst);
    assert!(!range.commit(0, 1, false));
    // The view kept the page at its address, which is retired.
    assert_eq!(pool.stats().free_pages, 0);
    assert!(!range.commit(0, 2, false));
    assert!(range.commit(1, 1, false));
    assert_eq!(range.committed_pages(), 1);
    // The retired address is not given back either.
    assert_eq!(range.decommit(&[0]), Default::default());
    drop(range);
    pool.release_free(usize::MAX);
}

/// Under host pressure free committed pages go back to the driver, not to
/// the pool; lent pages, pages in use on the host and pages not committed
/// stay. A commit maps new pages at those addresses and notes the remap, so
/// the cache settles before the device writes there; a page whose unmap
/// failed is retired.
#[test]
fn decommitted_pages_come_back_behind_the_barrier() {
    let _serial = serial();
    let pool = pool(true);
    let ledger = StateLedger::process();
    let before = ledger.totals().lendable_bytes;
    let range = LendingRange::create(&pool, 4 * PAGE_BYTES).expect("range");
    assert!(range.commit(0, 3, false));
    // The owner lends page 2.
    range.set_owner(
        Arc::new(|_, out: &mut Vec<usize>| {
            out.push(2);
            1
        }),
        Arc::new(|_| {}),
    );
    assert_eq!(pool.borrow(1), 1);
    lock(&range.view().busy).insert(1);
    // The pool holds the lent page for regions.
    let pooled = pool.stats().free_pages;
    let result = range.decommit(&[0, 1, 2, 3, 9, 0]);
    assert_eq!(result.released, [0]);
    assert!(result.retired.is_empty());
    assert_eq!(range.committed_pages(), 1);
    assert_eq!(range.lent_pages(), 1);
    assert_eq!(ledger.totals().lendable_bytes, before + PAGE_BYTES);
    // The page went to the driver, not to the pool.
    assert_eq!(pool.stats().free_pages, pooled);
    lock(&range.view().busy).clear();
    // Committed again at its address: a remap the barrier settles.
    if RemapBarrier::pending() {
        assert!(RemapBarrier::settle());
    }
    assert!(range.commit(0, 1, false));
    assert!(RemapBarrier::pending());
    assert!(RemapBarrier::settle());
    assert!(!RemapBarrier::pending());
    assert_eq!(range.committed_pages(), 2);
    assert_eq!(ledger.totals().lendable_bytes, before + 2 * PAGE_BYTES);
    // A page that never had one needs no barrier.
    assert!(range.commit(3, 1, false));
    assert!(!RemapBarrier::pending());
    // An unmap that fails retires the page for good.
    pool.backend().fail_unmap.store(true, Ordering::SeqCst);
    let result = range.decommit(&[3]);
    assert_eq!(result.retired, [3]);
    assert!(!range.commit(3, 1, false));
    assert_eq!(ledger.totals().lendable_bytes, before + 2 * PAGE_BYTES);
    drop(range);
    assert_eq!(ledger.totals().lendable_bytes, before);
    pool.release_free(usize::MAX);
}

/// A range that ends while pages are lent leaves them with the region, then
/// with the pool.
#[test]
fn lent_pages_outlive_their_range() {
    let _serial = serial();
    let pool = pool(true);
    let range = LendingRange::create(&pool, 2 * PAGE_BYTES).expect("range");
    assert!(range.commit(0, 2, false));
    let _owner = own(&range);
    assert_eq!(pool.borrow(2), 2);
    let region = Region::create(
        Some(&pool),
        pool.backend(),
        &(),
        RegionShape::new(4096, 2 * PAGE_BYTES / 4096),
        None,
        1,
    )
    .expect("region");
    region.ensure(region.shape().rows).expect("rows");
    drop(range);
    assert_eq!(pool.backend().released_views.load(Ordering::SeqCst), 1);
    drop(region);
    assert_eq!(pool.stats().free_pages, 2);
    assert_eq!(pool.stats().returned, 0);
    pool.release_free(usize::MAX);
}

/// Below its floor the pool's thread borrows the cache's pages for the
/// working set regions will map, instead of making pages by compaction.
#[test]
fn the_pool_thread_borrows_below_the_floor() {
    let _serial = serial();
    let room = Arc::new(AtomicBool::new(true));
    let may_create = room.clone();
    let pool = PagePool::new(
        Arc::new(Fake::default()),
        Box::new(move |_| may_create.load(Ordering::SeqCst)),
        Box::new(|| 0),
        0,
        None,
    )
    .expect("pool thread");
    let range = LendingRange::create(&pool, 4 * PAGE_BYTES).expect("range");
    assert!(range.commit(0, 4, false));
    let _owner = own(&range);
    // The host reaches its floor; a session promises state.
    room.store(false, Ordering::SeqCst);
    let region = Region::create(
        Some(&pool),
        pool.backend(),
        &(),
        RegionShape::new(4096, 4 * PAGE_BYTES / 4096),
        None,
        1,
    )
    .expect("region");
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    while pool.stats().lent < 4 && std::time::Instant::now() < deadline {
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    assert_eq!(pool.stats().lent, 4);
    assert_eq!(pool.stats().created_ahead, 0);
    assert_eq!(range.lent_pages(), 4);
    drop(region);
    pool.stop();
    pool.release_free(usize::MAX);
    assert_eq!(range.lent_pages(), 0);
}

/// A pool without free 2 MiB blocks, with plenty of MemAvailable and the
/// fake `workingset_refault_file` counter `refaulted`.
fn reclaiming_pool(refaulted: &Arc<AtomicU64>) -> Arc<PagePool<Fake>> {
    let counter = refaulted.clone();
    PagePool::new(
        Arc::new(Fake::default()),
        Box::new(|_| false),
        Box::new(|| 1 << 40),
        0,
        Some(Box::new(move || Some(counter.load(Ordering::SeqCst)))),
    )
    .expect("pool thread")
}

/// Reclaim stops once the host reads back the cache it evicted, and goes on
/// while no one does (`region_test.cpp` `RefaultBrake`, Gufo #1363). Gufo's
/// pool thread checks the window on a 250 ms timer; this pool checks it at
/// the wakes it has and before each reclaim, so the reclaim one check
/// period after the first sees the refaults.
#[test]
fn refault_brake() {
    let _serial = serial();
    for read_back in [false, true] {
        let refaulted = Arc::new(AtomicU64::new(1000));
        let pool = reclaiming_pool(&refaulted);
        let first = pool.acquire_for_lender(true).expect("a page by reclaim");
        assert_eq!(pool.stats().created_by_reclaim, 1);
        if read_back {
            refaulted.fetch_add(PagePool::<Fake>::REFAULT_MIN_BYTES, Ordering::SeqCst);
        }
        std::thread::sleep(PagePool::<Fake>::REFAULT_CHECK);
        // Paused, reclaim makes no page; without free blocks, none comes
        // without reclaim either.
        let second = pool.acquire_for_lender(true);
        assert_eq!(second.is_some(), !read_back);
        assert_eq!(pool.stats().reclaim_brakes, usize::from(read_back));
        assert_eq!(pool.stats().created_by_reclaim, if read_back { 1 } else { 2 });
        assert!(pool.acquire_for_lender(false).is_none());
        drop((first, second));
        pool.stop();
    }
}

/// A brake gives the free pages beyond the high watermark back to the
/// host, at most as many as its window reclaimed (`CheckRefaults`).
#[test]
fn refault_brake_gives_back_pages_beyond_the_high_watermark() {
    let _serial = serial();
    let ledger = StateLedger::process();
    let pooled = ledger.totals().pooled_bytes;
    let refaulted = Arc::new(AtomicU64::new(0));
    let pool = reclaiming_pool(&refaulted);
    // Pages move only through this test's calls.
    pool.stop();
    let lent: Vec<_> =
        (0..4).map(|_| pool.acquire_for_lender(true).expect("a page by reclaim")).collect();
    let high = PagePool::<Fake>::HIGH_PAGES;
    for _ in 0..high + 10 {
        pool.recycle(pool.backend().create_page().expect("page"));
    }
    refaulted.fetch_add(PagePool::<Fake>::REFAULT_MIN_BYTES, Ordering::SeqCst);
    std::thread::sleep(PagePool::<Fake>::REFAULT_CHECK);
    assert!(pool.acquire_for_lender(true).is_none(), "reclaim is paused");
    let stats = pool.stats();
    assert_eq!(stats.reclaim_brakes, 1);
    assert_eq!(stats.free_pages, high + 6, "four reclaimed pages, four given back");
    assert_eq!(ledger.totals().pooled_bytes, pooled + (high + 6) * PAGE_BYTES);
    drop(lent);
    pool.release_free(usize::MAX);
    assert_eq!(ledger.totals().pooled_bytes, pooled);
}

/// A page the owner picks that is not committed here goes back to it at
/// once, so nothing stays reserved for it.
#[test]
fn pages_not_committed_go_back_to_the_owner() {
    let _serial = serial();
    let pool = pool(true);
    let range = LendingRange::create(&pool, 2 * PAGE_BYTES).expect("range");
    assert!(range.commit(0, 1, false));
    let owner = own(&range);
    assert_eq!(pool.borrow(2), 1);
    assert_eq!(*lock(&owner.restored), [1]);
    assert_eq!(range.lent_pages(), 1);
    pool.release_free(usize::MAX);
    assert_eq!(range.lent_pages(), 0);
}
