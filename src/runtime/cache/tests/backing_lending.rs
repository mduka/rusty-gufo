//! The backing pool on state pages (Gufo #1251, #1272), host side of
//! `tests/mem/cache_lending_test.cpp` with a fake lendable range: segments
//! take state pages while their rule admits them and host pages after,
//! only state pages are lent, a lent page's blocks stay reserved until it
//! comes back, retained checkpoints are evicted (shed) to free whole pages,
//! a backing that may not lend gives nothing, and state pages go back to
//! the host only under host pressure (Gufo #1275), to be committed again at
//! their addresses before any new segment.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use gufo_cache::backing::{BackingPoolConfig, CommittedBackingPool, PageProvider, StatePages};
use gufo_cache::{HostMemory, Memory, ResourceCategory, ResourceLedger, ResourceLimits, Result};
use gufo_mem::{Decommitted, LendableRange, PAGE_BYTES, RestorePage, SelectPages};

const BLOCK: usize = 64 << 10;
const SEGMENT: usize = 8 * PAGE_BYTES;
const CAPACITY: usize = 2 * SEGMENT;
const METADATA: usize = (1 << 20) + CAPACITY / BLOCK * 1024;

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Host pages for the host-page segments.
struct Pages;

impl PageProvider for Pages {
    fn commit(&self, bytes: usize) -> Result<Arc<dyn Memory>> {
        Ok(HostMemory::zeroed(bytes))
    }
}

/// A range of state pages in host memory that lends what its owner selects.
#[derive(Default)]
struct Range {
    committed: Mutex<Vec<bool>>,
    owner: Mutex<Option<(SelectPages, RestorePage)>>,
    lent: Mutex<Vec<usize>>,
    /// Pages a decommit gave back, and recommits of them.
    decommits: AtomicUsize,
    recommits: AtomicUsize,
}

impl std::fmt::Debug for Range {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Range")
    }
}

impl Range {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            committed: Mutex::new(vec![false; CAPACITY / PAGE_BYTES]),
            ..Self::default()
        })
    }

    /// What the state pool's borrow asks of the range.
    fn lend(&self, pages: usize) -> usize {
        let Some((select, _)) = lock(&self.owner).clone() else {
            return 0;
        };
        let mut chosen = Vec::new();
        let count = select(pages, &mut chosen);
        lock(&self.lent).extend(chosen);
        count
    }

    /// A region released every lent page.
    fn take_back(&self) {
        let restore = lock(&self.owner).clone().map(|(_, restore)| restore);
        for page in std::mem::take(&mut *lock(&self.lent)) {
            if let Some(restore) = &restore {
                restore(page);
            }
        }
    }
}

impl LendableRange for Range {
    fn address(&self) -> usize {
        0x10_0000_0000
    }

    fn bytes(&self) -> usize {
        CAPACITY
    }

    fn page_bytes(&self) -> usize {
        PAGE_BYTES
    }

    fn commit(&self, first: usize, count: usize, _may_reclaim: bool) -> bool {
        let mut committed = lock(&self.committed);
        for page in &mut committed[first..first + count] {
            if !*page && self.decommits.load(Ordering::SeqCst) != 0 {
                self.recommits.fetch_add(1, Ordering::SeqCst);
            }
            *page = true;
        }
        true
    }

    fn set_owner(&self, select: SelectPages, restore: RestorePage) {
        *lock(&self.owner) = Some((select, restore));
    }

    fn clear_owner(&self) {
        *lock(&self.owner) = None;
    }

    fn decommit(&self, pages: &[usize]) -> Decommitted {
        let mut committed = lock(&self.committed);
        let mut result = Decommitted::default();
        for &p in pages {
            if committed.get(p) == Some(&true) && !lock(&self.lent).contains(&p) {
                committed[p] = false;
                self.decommits.fetch_add(1, Ordering::SeqCst);
                result.released.push(p);
            }
        }
        result
    }
}

impl StatePages for Range {
    fn memory(self: Arc<Self>, _first: usize, count: usize) -> Result<Arc<dyn Memory>> {
        Ok(HostMemory::zeroed(count * PAGE_BYTES))
    }
}

struct Fixture {
    ledger: ResourceLedger,
    range: Arc<Range>,
    pool: CommittedBackingPool,
    sheds: Arc<AtomicUsize>,
    may_lend: Arc<AtomicBool>,
    /// Payloads retention would evict, one per shed.
    held: Arc<Mutex<Vec<gufo_cache::backing::BackingBlock>>>,
}

/// One state-page segment, then host pages; lending allowed.
fn fixture(idle: Option<Duration>) -> Fixture {
    let ledger = ResourceLedger::new(ResourceLimits::new(
        CAPACITY + METADATA + (1 << 20),
        CAPACITY + METADATA,
        1 << 20,
        CAPACITY + METADATA,
    ));
    let range = Range::new();
    let state_segments = Arc::new(AtomicUsize::new(1));
    let sheds = Arc::new(AtomicUsize::new(0));
    let may_lend = Arc::new(AtomicBool::new(true));
    let held: Arc<Mutex<Vec<gufo_cache::backing::BackingBlock>>> = Arc::default();
    let pool = CommittedBackingPool::new(
        &ledger,
        Arc::new(Pages),
        BackingPoolConfig {
            ram_bytes: CAPACITY + METADATA,
            block_bytes: BLOCK,
            metadata_headroom_bytes: METADATA,
            segment_bytes: SEGMENT,
            idle_release: idle,
            lendable: Some(range.clone()),
            admit_state_pages: Some({
                let state_segments = state_segments.clone();
                Arc::new(move |_| {
                    state_segments
                        .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |n| n.checked_sub(1))
                        .is_ok()
                })
            }),
            shed: Some({
                let held = held.clone();
                let sheds = sheds.clone();
                Arc::new(move || {
                    // Eviction: drop one held payload, as retention would.
                    let dropped = lock(&held).pop().is_some();
                    if dropped {
                        sheds.fetch_add(1, Ordering::SeqCst);
                    }
                    dropped
                })
            }),
            may_lend: Some({
                let may_lend = may_lend.clone();
                Arc::new(move || may_lend.load(Ordering::SeqCst))
            }),
            ..Default::default()
        },
    )
    .expect("pool");
    Fixture {
        ledger,
        range,
        pool,
        sheds,
        may_lend,
        held,
    }
}

fn free(ledger: &ResourceLedger) -> usize {
    ledger.snapshot().category(ResourceCategory::BackingFree)
}

/// Fills both segments with one page-sized payload per page: the
/// state-page segment first, then the host-page one.
fn fill(fixture: &Fixture) {
    for _ in 0..CAPACITY / PAGE_BYTES {
        let block = fixture
            .pool
            .try_acquire(ResourceCategory::BackingAssigned, PAGE_BYTES)
            .expect("acquire")
            .expect("block");
        lock(&fixture.held).push(block);
    }
    assert_eq!(fixture.pool.committed_bytes(), CAPACITY);
    // Only the first segment took state pages.
    let committed = lock(&fixture.range.committed).clone();
    let pages = SEGMENT / PAGE_BYTES;
    assert!(committed[..pages].iter().all(|&page| page));
    assert!(committed[pages..].iter().all(|&page| !page));
}

/// Lending sheds held payloads until state pages are free; host-page
/// segments are never lent; a lent page's blocks stay reserved until it
/// comes back.
#[test]
fn lends_whole_free_state_pages_and_sheds_for_them() {
    let fixture = fixture(None);
    assert!(fixture.pool.lends());
    fill(&fixture);
    assert_eq!(fixture.pool.host_page_bytes(), SEGMENT);
    // A backing that may not lend gives sessions no page and sheds nothing.
    fixture.may_lend.store(false, Ordering::SeqCst);
    assert_eq!(fixture.range.lend(8), 0);
    assert_eq!(fixture.sheds.load(Ordering::SeqCst), 0);
    fixture.may_lend.store(true, Ordering::SeqCst);
    // The held payloads drop from the last taken (the host segment's) on:
    // those free no state page, then each frees one.
    let state_pages = SEGMENT / PAGE_BYTES;
    assert_eq!(fixture.range.lend(state_pages + 4), state_pages);
    assert_eq!(fixture.pool.lent_pages(), state_pages);
    assert!(fixture.sheds.load(Ordering::SeqCst) > state_pages);
    // Every payload is gone, but the lent pages' blocks stay reserved: only
    // the host segment is free.
    assert!(lock(&fixture.held).is_empty());
    assert_eq!(free(&fixture.ledger), SEGMENT);
    // Every page came back: their blocks are free again.
    fixture.range.take_back();
    assert_eq!(fixture.pool.lent_pages(), 0);
    assert_eq!(fixture.pool.lent_pages_total(), state_pages);
    assert_eq!(free(&fixture.ledger), CAPACITY);
}

/// Segments of state pages stay committed through trims and idle releases;
/// under host pressure their free pages go back, host segments whole, and
/// lent pages stay lent.
#[test]
fn state_pages_go_back_only_under_host_pressure() {
    let fixture = fixture(None);
    fill(&fixture);
    lock(&fixture.held).clear();
    assert_eq!(fixture.pool.trim(0), SEGMENT);
    assert_eq!(fixture.pool.release_free(), 0);
    assert_eq!(fixture.pool.committed_bytes(), SEGMENT);
    assert_eq!(fixture.pool.host_page_bytes(), 0);
    // Two pages are lent; the other six go back.
    let state_pages = SEGMENT / PAGE_BYTES;
    assert_eq!(fixture.range.lend(2), 2);
    assert_eq!(
        fixture.pool.releasable_bytes(),
        (state_pages - 2) * PAGE_BYTES
    );
    assert_eq!(
        fixture.pool.surrender(CAPACITY),
        (state_pages - 2) * PAGE_BYTES
    );
    assert_eq!(
        fixture.pool.surrendered_bytes(),
        (state_pages - 2) * PAGE_BYTES
    );
    assert_eq!(fixture.pool.releasable_bytes(), 0);
    assert_eq!(fixture.pool.lent_pages(), 2);
    // The segment stays; only its pages left.
    assert_eq!(fixture.pool.committed_bytes(), SEGMENT);
    assert_eq!(free(&fixture.ledger), 0);
    // A lent page that comes back is the cache's again, not given back.
    fixture.range.take_back();
    assert_eq!(free(&fixture.ledger), 2 * PAGE_BYTES);
    assert_eq!(fixture.pool.releasable_bytes(), 2 * PAGE_BYTES);
}

/// Host side of Gufo's `cache_surrender_test.cpp`: only units whose blocks
/// are all free go, state pages first; the released pages' blocks stay
/// reserved; growth commits them again before any new segment, under the
/// state pages' own rule, and refused state pages leave host segments to
/// theirs.
#[test]
fn surrendered_state_pages_come_back_before_new_segments() {
    let ledger = ResourceLedger::new(ResourceLimits::new(
        CAPACITY + METADATA + (1 << 20),
        CAPACITY + METADATA,
        1 << 20,
        CAPACITY + METADATA,
    ));
    let range = Range::new();
    let state_segments = Arc::new(AtomicUsize::new(1));
    let filled = Arc::new(AtomicBool::new(false));
    let host_has_room = Arc::new(AtomicBool::new(true));
    let state_pages_free = Arc::new(AtomicBool::new(true));
    let pool = CommittedBackingPool::new(
        &ledger,
        Arc::new(Pages),
        BackingPoolConfig {
            ram_bytes: CAPACITY + METADATA,
            block_bytes: BLOCK,
            metadata_headroom_bytes: METADATA,
            segment_bytes: SEGMENT,
            admit_segment: Some({
                let room = host_has_room.clone();
                Arc::new(move |_| room.load(Ordering::SeqCst))
            }),
            lendable: Some(range.clone()),
            admit_state_pages: Some({
                let (room, free, filled) = (
                    host_has_room.clone(),
                    state_pages_free.clone(),
                    filled.clone(),
                );
                Arc::new(move |_| {
                    if !room.load(Ordering::SeqCst) || !free.load(Ordering::SeqCst) {
                        return false;
                    }
                    filled.load(Ordering::SeqCst)
                        || state_segments
                            .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |n| n.checked_sub(1))
                            .is_ok()
                })
            }),
            may_lend: Some(Arc::new(|| false)),
            ..Default::default()
        },
    )
    .expect("pool");
    let acquire = || {
        pool.try_acquire(ResourceCategory::BackingAssigned, PAGE_BYTES)
            .expect("acquire")
    };
    let pages = CAPACITY / PAGE_BYTES;
    let mut held: Vec<_> = (0..pages).map(|_| acquire()).collect();
    assert!(held.iter().all(Option::is_some));
    assert_eq!(pool.committed_bytes(), CAPACITY);
    filled.store(true, Ordering::SeqCst);
    // Nothing is free: nothing goes.
    assert_eq!(pool.surrender(CAPACITY), 0);
    // Every other state page and the whole host segment go.
    let state_pages = SEGMENT / PAGE_BYTES;
    for (i, block) in held.iter_mut().enumerate() {
        if i >= state_pages || i % 2 == 0 {
            *block = None;
        }
    }
    let surrendered = state_pages / 2 * PAGE_BYTES;
    assert_eq!(pool.surrender(CAPACITY), surrendered + SEGMENT);
    assert_eq!(pool.surrendered_bytes(), surrendered);
    assert_eq!(range.decommits.load(Ordering::SeqCst), state_pages / 2);
    assert_eq!(free(&ledger), 0);
    assert_eq!(pool.surrender(CAPACITY), 0);
    // While the host refuses new pages, nothing comes back.
    host_has_room.store(false, Ordering::SeqCst);
    assert!(acquire().is_none());
    // State pages refused, host pages not: the host segment comes back.
    host_has_room.store(true, Ordering::SeqCst);
    state_pages_free.store(false, Ordering::SeqCst);
    let mut again: Vec<_> = (0..SEGMENT / PAGE_BYTES).map(|_| acquire()).collect();
    assert!(again.iter().all(Option::is_some));
    assert_eq!(pool.surrendered_bytes(), surrendered);
    assert_eq!(range.recommits.load(Ordering::SeqCst), 0);
    assert!(acquire().is_none());
    again.clear();
    // With room again the released pages come back first, at their
    // addresses, before the free host segment fills.
    state_pages_free.store(true, Ordering::SeqCst);
    let mut recommitted = Vec::new();
    for _ in 0..state_pages / 2 + SEGMENT / PAGE_BYTES {
        recommitted.push(acquire().expect("block"));
    }
    assert_eq!(pool.surrendered_bytes(), 0);
    assert_eq!(range.recommits.load(Ordering::SeqCst), state_pages / 2);
    assert_eq!(pool.committed_bytes(), CAPACITY);
    assert!(acquire().is_none());
    recommitted.clear();
    held.clear();
    assert_eq!(pool.surrender(CAPACITY), CAPACITY);
}

/// The idle release gives back free host segments only.
#[test]
fn idle_release_keeps_state_pages() {
    let fixture = fixture(Some(Duration::from_millis(20)));
    fill(&fixture);
    lock(&fixture.held).clear();
    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    while fixture.pool.committed_bytes() != SEGMENT && std::time::Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(5));
    }
    std::thread::sleep(Duration::from_millis(100));
    assert_eq!(fixture.pool.committed_bytes(), SEGMENT);
    assert_eq!(fixture.pool.host_page_bytes(), 0);
}
