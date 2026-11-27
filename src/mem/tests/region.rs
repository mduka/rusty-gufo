//! The region and page-pool policy (Gufo's `tests/mem/region_test.cpp`
//! cases that need no kernel) on a host fake of the device backend: segment
//! growth, the ledger, capped accounts, map-ahead, recycled pages, the
//! whole-allocation fallback, and trimmed rows mapped again behind the
//! remap barrier.

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::thread::ThreadId;
use std::time::{Duration, Instant};

use gufo_mem::{
    PAGE_BYTES, PagePool, Region, RegionError, RegionShape, RemapBarrier, StateAccount,
    StateBackend, StateLedger, round_up_to_page,
};

/// Pages, ranges and mappings in host memory; a page only remembers whether
/// it holds rows (`dirty`).
#[derive(Default)]
struct Fake {
    refuse_reserve: AtomicBool,
    next_base: AtomicUsize,
    live_pages: Arc<AtomicUsize>,
    created: AtomicU64,
    cleared: AtomicUsize,
    /// While closed, `map` waits, and `waiting` tells that a mapper does.
    gate: Mutex<bool>,
    gate_changed: Condvar,
    waiting: AtomicBool,
    /// The threads that released regions through `release_region`.
    released_on: Mutex<Vec<ThreadId>>,
}

/// Keeps the fake's `map` waiting until dropped.
struct ClosedGate<'a>(&'a Fake);

impl Drop for ClosedGate<'_> {
    fn drop(&mut self) {
        *self.0.gate.lock().unwrap_or_else(PoisonError::into_inner) = false;
        self.0.gate_changed.notify_all();
    }
}

impl Fake {
    fn close_gate(&self) -> ClosedGate<'_> {
        *self.gate.lock().unwrap_or_else(PoisonError::into_inner) = true;
        ClosedGate(self)
    }

    fn released_on(&self) -> Vec<ThreadId> {
        self.released_on
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }
}

struct FakePage {
    dirty: bool,
    live: Arc<AtomicUsize>,
}

impl Drop for FakePage {
    fn drop(&mut self) {
        self.live.fetch_sub(1, Ordering::SeqCst);
    }
}

enum Slot {
    Never,
    Mapped { page: FakePage, accessible: bool },
    Unmapped,
}

struct FakeRange {
    base: usize,
    slots: Mutex<Vec<Slot>>,
}

impl FakeRange {
    fn slots(&self) -> MutexGuard<'_, Vec<Slot>> {
        self.slots.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Marks every mapped page as holding rows.
    fn write_all(&self) {
        for slot in self.slots().iter_mut() {
            if let Slot::Mapped { page, .. } = slot {
                page.dirty = true;
            }
        }
    }

    fn dirty_pages(&self) -> usize {
        self.slots()
            .iter()
            .filter(|slot| matches!(slot, Slot::Mapped { page, .. } if page.dirty))
            .count()
    }

    fn mapped_pages(&self) -> usize {
        self.slots()
            .iter()
            .filter(|slot| matches!(slot, Slot::Mapped { .. }))
            .count()
    }

    fn all_accessible(&self) -> bool {
        self.slots().iter().all(|slot| match slot {
            Slot::Mapped { accessible, .. } => *accessible,
            _ => true,
        })
    }
}

impl StateBackend for Fake {
    type Page = FakePage;
    type Range = FakeRange;
    type Whole = Vec<u8>;
    type Home = ();

    fn create_page(&self) -> Option<FakePage> {
        self.created.fetch_add(1, Ordering::SeqCst);
        self.live_pages.fetch_add(1, Ordering::SeqCst);
        Some(FakePage {
            dirty: false,
            live: self.live_pages.clone(),
        })
    }

    fn reserve(&self, pages: usize) -> Option<FakeRange> {
        if self.refuse_reserve.load(Ordering::SeqCst) {
            return None;
        }
        let base = (self.next_base.fetch_add(pages + 1, Ordering::SeqCst) + 1) * PAGE_BYTES;
        Some(FakeRange {
            base,
            slots: Mutex::new((0..pages).map(|_| Slot::Never).collect()),
        })
    }

    fn address(&self, range: &FakeRange) -> usize {
        range.base
    }

    fn map(&self, range: &FakeRange, index: usize, page: FakePage) -> Result<(), FakePage> {
        let mut closed = self.gate.lock().unwrap_or_else(PoisonError::into_inner);
        while *closed {
            self.waiting.store(true, Ordering::SeqCst);
            closed = self
                .gate_changed
                .wait(closed)
                .unwrap_or_else(PoisonError::into_inner);
        }
        drop(closed);
        let mut slots = range.slots();
        match slots.get(index) {
            Some(Slot::Never | Slot::Unmapped) => {}
            _ => return Err(page),
        }
        slots[index] = Slot::Mapped {
            page,
            accessible: false,
        };
        Ok(())
    }

    fn set_access(&self, range: &FakeRange, first: usize, count: usize) -> bool {
        let mut slots = range.slots();
        let Some(run) = slots.get_mut(first..first + count) else {
            return false;
        };
        for slot in run {
            let Slot::Mapped { accessible, .. } = slot else {
                return false;
            };
            *accessible = true;
        }
        true
    }

    fn unmap(&self, range: &FakeRange, first: usize, count: usize) -> Vec<FakePage> {
        let mut slots = range.slots();
        let Some(run) = slots.get_mut(first..first + count) else {
            return Vec::new();
        };
        if !run.iter().all(|slot| matches!(slot, Slot::Mapped { .. })) {
            return Vec::new();
        }
        run.iter_mut()
            .filter_map(|slot| match std::mem::replace(slot, Slot::Unmapped) {
                Slot::Mapped { page, .. } => Some(page),
                _ => None,
            })
            .collect()
    }

    fn clear(&self, range: &FakeRange, pages: &[usize]) -> bool {
        let mut slots = range.slots();
        for &p in pages {
            let Some(Slot::Mapped {
                page,
                accessible: true,
            }) = slots.get_mut(p)
            else {
                return false;
            };
            page.dirty = false;
            self.cleared.fetch_add(1, Ordering::SeqCst);
        }
        true
    }

    fn allocate_whole(&self, _home: &(), bytes: usize) -> Option<Vec<u8>> {
        Some(vec![0; bytes])
    }

    fn whole_address(&self, whole: &Vec<u8>) -> usize {
        whole.as_ptr() as usize
    }

    fn release_region(&self, region: Region<Self>) {
        self.released_on
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(std::thread::current().id());
        drop(region);
    }
}

/// One test at a time: they share the process's ledger.
fn serial() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(PoisonError::into_inner)
}

/// A pool over a fake backend whose thread stops when the test ends.
struct Pool(Arc<PagePool<Fake>>);

impl Pool {
    fn new(fake: Fake) -> Self {
        Self(
            PagePool::new(Arc::new(fake), Box::new(|_| true), Box::new(|| u64::MAX), 0)
                .expect("pool thread"),
        )
    }

    /// A pool whose thread never creates pages: writers make them on
    /// demand, and released pages stay recycled while regions promise them.
    fn on_demand(fake: Fake) -> Self {
        Self(
            PagePool::new(Arc::new(fake), Box::new(|_| false), Box::new(|| 0), 0)
                .expect("pool thread"),
        )
    }

    fn fake(&self) -> &Arc<Fake> {
        self.0.backend()
    }

    fn region(&self, shape: RegionShape, account: Option<&Arc<StateAccount>>) -> Arc<Region<Fake>> {
        Region::create(Some(&self.0), self.fake(), &(), shape, account, 1).expect("region")
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        self.0.stop();
    }
}

fn shape(row_bytes: usize, rows: usize, segments: usize) -> RegionShape {
    RegionShape {
        segments,
        ..RegionShape::new(row_bytes, rows)
    }
}

fn wait_until(mut done: impl FnMut() -> bool) -> bool {
    let deadline = Instant::now() + Duration::from_secs(5);
    while !done() {
        if Instant::now() > deadline {
            return false;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    true
}

/// Layer-major growth: every segment backs its first rows, odd strides share
/// boundary pages, and the address never moves.
#[test]
fn segments_grow_from_the_front() {
    let _serial = serial();
    let pool = Pool::new(Fake::default());
    let (row_bytes, rows, segments) = (3 * 1024, 5000, 7);
    let region = pool.region(shape(row_bytes, rows, segments), None);
    assert!(region.demand_mapped());
    assert_eq!(region.bytes(), segments * rows * row_bytes);
    let base = region.address();
    let range = region.range().unwrap();
    for backed in [1, 700, 2049, rows] {
        region.ensure(backed).unwrap();
        assert!(region.backed_rows() >= backed);
        assert_eq!(region.address(), base);
        assert!(range.all_accessible());
        // Every page the backed rows of every segment touch is mapped.
        let expected = shape(row_bytes, rows, segments).page_bytes(backed);
        assert!(region.mapped_bytes() >= expected, "{backed} rows");
    }
    // Rows past the shape clamp instead of failing.
    region.ensure(rows * 4).unwrap();
    assert!(region.mapped_bytes() <= round_up_to_page(region.bytes()));
    assert_eq!(range.mapped_pages() * PAGE_BYTES, region.mapped_bytes());
}

/// The ledger promises the whole region at creation and moves bytes from
/// outstanding to mapped as rows are backed; release returns everything.
#[test]
fn ledger_follows_the_region() {
    let _serial = serial();
    let pool = Pool::new(Fake::default());
    let ledger = StateLedger::process();
    let before = ledger.totals();
    {
        let region = pool.region(RegionShape::new(4096, 4096), None); // 16 MiB
        assert_eq!(
            ledger.totals().reserved_bytes,
            before.reserved_bytes + (16 << 20)
        );
        region.ensure(512).unwrap(); // one page
        assert_eq!(
            ledger.totals().mapped_bytes,
            before.mapped_bytes + PAGE_BYTES
        );
    }
    let after = ledger.totals();
    assert_eq!(after.reserved_bytes, before.reserved_bytes);
    assert_eq!(after.mapped_bytes, before.mapped_bytes);
}

/// A session's account charges its regions' pages under a promise cap:
/// writes past it fail and map nothing, map-ahead stops at the need, and a
/// trim gives back the pages rows no longer use.
#[test]
fn capped_accounts_map_only_their_need() {
    let _serial = serial();
    let pool = Pool::new(Fake::default());
    let ledger = StateLedger::process();
    let charged_before = ledger.charged_bytes();
    {
        let account = Arc::new(StateAccount::new(0));
        // Two segments of 8 MiB, rows of 2 KiB: 1,024 rows per page.
        let region = pool.region(shape(2048, 4096, 2), Some(&account));
        assert_eq!(account.full_bytes(), 8 * PAGE_BYTES);
        ledger.set_promise_cap(charged_before + 4 * PAGE_BYTES);
        assert!(account.claim(2048, None)); // two pages per segment
        assert_eq!(account.charged_bytes(), 4 * PAGE_BYTES);
        region.map_ahead(4096);
        pool.0.drain();
        assert_eq!(region.backed_rows(), 2048);
        assert_eq!(region.ensure(3000), Err(RegionError::Exhausted));
        assert_eq!(region.mapped_bytes(), 4 * PAGE_BYTES);
        // Trim to 1,024 rows: one page per segment returns, the rows stay.
        assert_eq!(account.trim_to(1024), 2 * PAGE_BYTES);
        assert_eq!(region.mapped_bytes(), 2 * PAGE_BYTES);
        assert_eq!(region.backed_rows(), 1024);
        assert_eq!(account.charged_bytes(), 2 * PAGE_BYTES);
        ledger.set_promise_cap(0);
    }
    assert_eq!(ledger.charged_bytes(), charged_before);
}

/// Trimming unmaps the pages rows no longer use, and growing again maps
/// new pages there only after the remap barrier.
#[test]
fn trimmed_pages_come_back_after_the_barrier() {
    let _serial = serial();
    let pool = Pool::on_demand(Fake::default());
    let account = Arc::new(StateAccount::new(0));
    let region = pool.region(shape(2048, 4096, 2), Some(&account));
    assert!(account.claim(2048, None));
    region.ensure(2048).unwrap();
    assert_eq!(region.mapped_bytes(), 4 * PAGE_BYTES);
    region.range().unwrap().write_all();
    // Trim to 1,024 rows: one page per segment returns, the rows stay.
    assert_eq!(account.trim_to(1024), 2 * PAGE_BYTES);
    assert_eq!(region.mapped_bytes(), 2 * PAGE_BYTES);
    assert_eq!(region.backed_rows(), 1024);
    assert_eq!(account.charged_bytes(), 2 * PAGE_BYTES);
    // Map-ahead stops at the dirty addresses; the writer runs the barrier.
    region.map_ahead(2048);
    pool.0.drain();
    assert_eq!(region.backed_rows(), 1024);
    let settles = RemapBarrier::stats().settles;
    assert!(account.claim(2048, None));
    region.ensure(2048).unwrap();
    assert!(RemapBarrier::stats().settles > settles);
    assert!(!RemapBarrier::pending());
    assert_eq!(region.backed_rows(), 2048);
    // The trimmed pages came back recycled and were cleared before the rows
    // were published; the pages kept hold their rows.
    assert_eq!(region.range().unwrap().dirty_pages(), 2);
    assert!(pool.fake().cleared.load(Ordering::SeqCst) >= 2);
}

/// Rust only: a settle the barrier refuses (its drain may not wait on this
/// thread, which captures a graph) publishes no remapped row; the next
/// ensure settles and clears the pages the refused one mapped.
#[test]
fn a_refused_settle_publishes_no_remapped_row() {
    let _serial = serial();
    fn refused() -> bool {
        false
    }
    let pool = Pool::on_demand(Fake::default());
    let account = Arc::new(StateAccount::new(0));
    let region = pool.region(shape(2048, 4096, 2), Some(&account));
    assert!(account.claim(2048, None));
    region.ensure(2048).unwrap();
    region.range().unwrap().write_all();
    assert_eq!(account.trim_to(1024), 2 * PAGE_BYTES);
    let cleared = pool.fake().cleared.load(Ordering::SeqCst);
    RemapBarrier::set_device_drain(Some(refused));
    assert!(account.claim(2048, None));
    assert_eq!(region.ensure(2048), Err(RegionError::SettleFailed));
    RemapBarrier::set_device_drain(None);
    assert_eq!(region.backed_rows(), 1024);
    assert!(RemapBarrier::pending());
    region.ensure(2048).unwrap();
    assert!(!RemapBarrier::pending());
    assert_eq!(region.backed_rows(), 2048);
    // The recycled pages the refused call mapped were cleared before their
    // rows were published; the pages kept hold their rows.
    assert!(pool.fake().cleared.load(Ordering::SeqCst) >= cleared + 2);
    assert_eq!(region.range().unwrap().dirty_pages(), 2);
}

/// A region created right after another gave its addresses back runs the
/// remap barrier first: the backend may hand it the same addresses.
#[test]
fn a_region_after_a_released_one_settles_first() {
    let _serial = serial();
    let pool = Pool::on_demand(Fake::default());
    {
        let region = pool.region(shape(2048, 2048, 1), None);
        region.ensure(2048).unwrap();
    }
    let settles = RemapBarrier::stats().settles;
    let _region = pool.region(shape(2048, 2048, 1), None);
    assert!(RemapBarrier::stats().settles > settles);
}

/// The pool thread maps ahead; a writer then finds its rows backed.
#[test]
fn map_ahead_runs_on_the_pool_thread() {
    let _serial = serial();
    let pool = Pool::new(Fake::default());
    let region = pool.region(shape(2048, 1 << 16, 4), None);
    region.ensure(16).unwrap();
    region.map_ahead(40_000);
    pool.0.drain();
    assert!(region.backed_rows() >= 40_000);
    region.ensure(40_000).unwrap();
}

/// Pages recycled from a released region come back cleared, as new ones
/// are zero.
#[test]
fn recycled_pages_are_cleared() {
    let _serial = serial();
    let pool = Pool::on_demand(Fake::default());
    let rows = 8 * PAGE_BYTES / 4096;
    let dirty = pool.region(RegionShape::new(4096, rows), None);
    dirty.ensure(rows).unwrap();
    dirty.range().unwrap().write_all();
    assert_eq!(dirty.range().unwrap().dirty_pages(), 8);
    // The next region promises the pages before the first lets them go, so
    // the pool keeps them.
    let clean = pool.region(RegionShape::new(4096, rows), None);
    drop(dirty);
    assert_eq!(pool.0.stats().free_pages, 8);
    let cleared = pool.fake().cleared.load(Ordering::SeqCst);
    clean.ensure(rows).unwrap();
    assert_eq!(clean.range().unwrap().dirty_pages(), 0);
    assert!(pool.fake().cleared.load(Ordering::SeqCst) > cleared);
}

/// The pool creates pages ahead up to what regions promised, and gives them
/// back to the driver once no region promises them.
#[test]
fn pool_keeps_pages_for_the_promise_only() {
    let _serial = serial();
    let pool = Pool::new(Fake::default());
    let live = pool.fake().live_pages.clone();
    {
        let region = pool.region(RegionShape::new(4096, 4 * PAGE_BYTES / 4096), None);
        assert!(wait_until(|| pool.0.stats().free_pages == 4));
        region.ensure(1).unwrap();
        assert_eq!(pool.0.stats().pages_in_use, 1);
    }
    assert!(wait_until(|| live.load(Ordering::SeqCst) == 0));
    assert!(pool.0.stats().created_ahead >= 4);
}

#[test]
fn release_free_gives_pages_to_the_driver() {
    let _serial = serial();
    let pool = Pool::new(Fake::default());
    let region = pool.region(RegionShape::new(4096, 4 * PAGE_BYTES / 4096), None);
    assert!(wait_until(|| pool.0.stats().free_pages == 4));
    assert_eq!(pool.0.release_free(3 * PAGE_BYTES), 3 * PAGE_BYTES);
    assert!(pool.0.stats().free_pages <= 4);
    // A writer still gets its pages, made on demand when the pool is empty.
    region.ensure(4 * PAGE_BYTES / 4096).unwrap();
    assert_eq!(region.mapped_bytes(), 4 * PAGE_BYTES);
}

/// Without a pool, or when no addresses can be reserved, a region is its
/// whole allocation, zeroed, with every row backed.
#[test]
fn whole_allocation_without_demand_mapping() {
    let _serial = serial();
    let fake = Arc::new(Fake::default());
    let region = Region::create(None, &fake, &(), shape(3 * 1024, 5000, 7), None, 1).unwrap();
    assert!(!region.demand_mapped());
    assert_eq!(region.backed_rows(), 5000);
    assert_eq!(region.mapped_bytes(), region.bytes());
    assert_eq!(region.whole_memory().unwrap().len(), 7 * 5000 * 3 * 1024);
    assert!(region.whole_memory().unwrap().iter().all(|&byte| byte == 0));
    region.ensure(1 << 20).unwrap();
    region.map_ahead(5000);
    assert_eq!(
        region.address(),
        region.whole_memory().unwrap().as_ptr() as usize
    );

    let pool = Pool::new(Fake::default());
    pool.fake().refuse_reserve.store(true, Ordering::SeqCst);
    let reserved = StateLedger::process().totals().reserved_bytes;
    let fallback = pool.region(RegionShape::new(4096, 16), None);
    assert!(!fallback.demand_mapped());
    assert_eq!(StateLedger::process().totals().reserved_bytes, reserved);
}

#[test]
fn invalid_shapes_are_refused() {
    let _serial = serial();
    let fake = Arc::new(Fake::default());
    for bad in [
        RegionShape::new(0, 1),
        RegionShape::new(1, 0),
        shape(1, 1, 0),
        RegionShape {
            segment_stride: 32,
            ..shape(64, 1, 2)
        },
        RegionShape::new(2, usize::MAX / 2 + 1),
        RegionShape::new(1, usize::MAX - PAGE_BYTES + 1),
    ] {
        assert_eq!(
            Region::create(None, &fake, &(), bad, None, 1).unwrap_err(),
            RegionError::InvalidShape,
            "{bad:?}"
        );
    }
}

/// A map-ahead job that outlives every other handle of its region hands the
/// last one to the backend on the pool's thread (gufo-hip defers it past any
/// graph capture), and the region's pages and addresses go back.
#[test]
fn the_pool_thread_hands_a_last_region_to_the_backend() {
    let _serial = serial();
    let pool = Pool::new(Fake::default());
    let fake = pool.fake().clone();
    let ledger = StateLedger::process();
    let before = ledger.totals();
    let region = pool.region(RegionShape::new(4096, 16 * PAGE_BYTES / 4096), None);
    let gate = fake.close_gate();
    region.map_ahead(region.shape().rows);
    assert!(wait_until(|| fake.waiting.load(Ordering::SeqCst)));
    // The job's handle is the last one now.
    drop(region);
    drop(gate);
    assert!(wait_until(|| fake.released_on().len() == 1));
    assert_ne!(fake.released_on()[0], std::thread::current().id());
    assert!(wait_until(
        || ledger.totals().reserved_bytes == before.reserved_bytes
    ));
    assert_eq!(ledger.totals().mapped_bytes, before.mapped_bytes);
}

/// While a handle outside the pool lives, a job drops only its own, and the
/// last holder's drop releases the region where it runs.
#[test]
fn a_held_region_is_not_handed_to_the_backend() {
    let _serial = serial();
    let pool = Pool::new(Fake::default());
    let fake = pool.fake().clone();
    let region = pool.region(RegionShape::new(4096, 16 * PAGE_BYTES / 4096), None);
    region.map_ahead(region.shape().rows);
    pool.0.drain();
    assert_eq!(region.backed_rows(), region.shape().rows);
    drop(region);
    assert!(fake.released_on().is_empty());
}
