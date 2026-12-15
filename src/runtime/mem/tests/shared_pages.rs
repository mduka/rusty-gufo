//! Shared state pages on a host fake of the device backend whose pages hold
//! words (Gufo's `tests/mem/region_test.cpp` at gufo-org/gufo#1429 and
//! #1562: SharedPages, SharedSegments, SharedCopiesSurviveFailedBarrier,
//! UnmapCancelsSettlingCopies, DroppedCopyAfterDirectBarrier,
//! UnqueuedAliasStaysMapped, FullScratch, SettleEndsHolds), plus the park,
//! the restore plan and the cache's view of the park ([`ParkedRows`]), the
//! failure paths of gufo-org/gufo#1531's `tests/mem/region_fault_test.cpp`
//! with failing maps, access changes, unmaps and clears, and #1562's threads
//! sharing the pool there (ReplaceQueuesAfterAccess,
//! SettleWaitsOnlyForOwnWork, TrimAfterLaunchWaitsForTheCopy,
//! StuckAliasShortensCopyRuns, StuckWithinWriteShortensTheRun,
//! TakesFreeAliasesAfterTheWait, AliasWaitLeavesOutSettles,
//! AliasWaitEndsUnderSteadyQueueing, LaterSettleWaitsOnlyWhileTheWaitLasts,
//! LaterSettleWaitsWhenNoneIsFree, WriteSharesTheAliasWait,
//! SettleBarrierLeavesQueuedWork, PageWaitsForEveryAlias), with the fake's
//! `fix_pages` held up where Gufo holds up its stream wait.
//! AllocationFailureTakesNoAlias has no counterpart: Rust aborts on a failed
//! allocation. The fake cannot model a stale translation: the GPU versions
//! in gufo-hip's `tests/state_region.rs` read through kernels.

#![allow(clippy::unwrap_used)]

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use gufo_mem::{
    DeviceWorkScope, PAGE_BYTES, PageFixup, PagePark, PagePool, ParkedPage, ParkedRows, Region,
    RegionError, RegionShape, RemapBarrier, RestorePlan, SharedPage, SharedRows, StateBackend,
    StateLedger,
};

const WORDS: usize = PAGE_BYTES / 4;

/// One physical page: its words, allocated at the first write (zero until
/// then), and the count of live pages.
struct PageData {
    words: Mutex<Option<Box<[u32]>>>,
    live: Arc<AtomicUsize>,
}

impl Drop for PageData {
    fn drop(&mut self) {
        self.live.fetch_sub(1, Ordering::SeqCst);
    }
}

impl PageData {
    fn words(&self) -> MutexGuard<'_, Option<Box<[u32]>>> {
        self.words.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn read(&self, at: usize, out: &mut [u32]) {
        match self.words().as_ref() {
            Some(words) => out.copy_from_slice(&words[at..at + out.len()]),
            None => out.fill(0),
        }
    }

    fn write(&self, at: usize, data: &[u32]) {
        let mut words = self.words();
        let words = words.get_or_insert_with(|| vec![0; WORDS].into_boxed_slice());
        words[at..at + data.len()].copy_from_slice(data);
    }

    fn clear(&self) {
        *self.words() = None;
    }

    fn copy_from(&self, source: &PageData) {
        let copied = source.words().clone();
        *self.words() = copied;
    }
}

/// A handle of a page; handles of one page share its data.
#[derive(Clone)]
struct FakePage(Arc<PageData>);

enum Slot {
    Never,
    Mapped {
        page: FakePage,
        accessible: bool,
    },
    Unmapped,
    /// Unmapped by a run's unmap that failed partway, while the backend
    /// still holds its page: the driver refuses to unmap it again, and says
    /// nothing is mapped there.
    Ghost(FakePage),
}

/// Calls of a kind left to succeed before `count` of them fail (`Fault`);
/// `None`: none fails.
#[derive(Default)]
struct Fault(Mutex<Option<(usize, usize)>>);

impl Fault {
    fn set(&self, before: usize, count: usize) {
        *self.0.lock().unwrap() = Some((before, count));
    }

    fn clear(&self) {
        *self.0.lock().unwrap() = None;
    }

    fn fails(&self) -> bool {
        let mut fault = self.0.lock().unwrap();
        let Some((before, count)) = fault.as_mut() else {
            return false;
        };
        if *before > 0 {
            *before -= 1;
            return false;
        }
        *count -= 1;
        if *count == 0 {
            *fault = None;
        }
        true
    }
}

struct FakeRange {
    slots: Mutex<Vec<Slot>>,
    base: usize,
}

impl FakeRange {
    fn slots(&self) -> MutexGuard<'_, Vec<Slot>> {
        self.slots.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The page at `index`, mapped and accessible, as the device reaches it
    /// (a fault otherwise).
    fn reach(&self, index: usize) -> Arc<PageData> {
        match self.slots().get(index) {
            Some(Slot::Mapped { page, accessible: true }) => page.0.clone(),
            _ => panic!("device fault: page {index} is not mapped and accessible"),
        }
    }

    fn write_words(&self, offset: usize, words: &[u32]) {
        assert_eq!(offset % 4, 0);
        let mut word = offset / 4;
        let mut done = 0;
        while done < words.len() {
            let (page, at) = (word / WORDS, word % WORDS);
            let n = (WORDS - at).min(words.len() - done);
            self.reach(page).write(at, &words[done..done + n]);
            done += n;
            word += n;
        }
    }

    fn read_words(&self, offset: usize, count: usize) -> Vec<u32> {
        assert_eq!(offset % 4, 0);
        let mut out = vec![0; count];
        let mut word = offset / 4;
        let mut done = 0;
        while done < count {
            let (page, at) = (word / WORDS, word % WORDS);
            let n = (WORDS - at).min(count - done);
            self.reach(page).read(at, &mut out[done..done + n]);
            done += n;
            word += n;
        }
        out
    }
}

#[derive(Default)]
struct Fake {
    live: Arc<AtomicUsize>,
    next_base: AtomicUsize,
    fixed: AtomicUsize,
    /// The base of a range whose maps fail; 0 for none.
    refuse_map_at: AtomicUsize,
    map_fault: Fault,
    access_fault: Fault,
    /// Every unmap fails and unmaps nothing.
    fail_unmaps: AtomicBool,
    /// An unmap of more than one page unmaps the first and then fails.
    fail_runs_partway: AtomicBool,
    /// Asking whether a refused page is mapped fails otherwise than for an
    /// address with nothing mapped.
    fail_access_queries: AtomicBool,
    /// Clears fail, the region's and the pool's.
    fail_clears: AtomicBool,
    /// Called in the access change that starts at this address, before it,
    /// once (`access_hook_at`).
    access_hook: Mutex<Option<AccessHook>>,
    /// The next `fix_pages` on this thread waits for `sync_release` after
    /// its copies and clears, having set `sync_entered`: Gufo's stream wait
    /// held up after the launch.
    sync_blocked: Mutex<Option<std::thread::ThreadId>>,
    sync_entered: AtomicBool,
    sync_release: AtomicBool,
    /// An unmap that covers this address fails, as for a page still mapped
    /// there; 0 for none.
    stuck_unmap_at: AtomicUsize,
    /// While a range's base: its unmaps ('u') and the end of every
    /// `fix_pages` ('c'), in order (`hip_calls`).
    calls_of: AtomicUsize,
    calls: Mutex<String>,
}

type AccessHook = (usize, Box<dyn FnOnce() + Send>);

impl Fake {
    fn log(&self, call: char) {
        self.calls.lock().unwrap().push(call);
    }
}

impl StateBackend for Fake {
    type Page = FakePage;
    type Range = FakeRange;
    type Whole = Vec<u8>;
    type Home = ();

    fn create_page(&self) -> Option<FakePage> {
        self.live.fetch_add(1, Ordering::SeqCst);
        Some(FakePage(Arc::new(PageData { words: Mutex::new(None), live: self.live.clone() })))
    }

    fn reserve(&self, pages: usize) -> Option<FakeRange> {
        let base = (self.next_base.fetch_add(pages + 1, Ordering::SeqCst) + 1) * PAGE_BYTES;
        Some(FakeRange { slots: Mutex::new((0..pages).map(|_| Slot::Never).collect()), base })
    }

    fn address(&self, range: &FakeRange) -> usize {
        range.base
    }

    fn page_key(&self, page: &FakePage) -> Option<usize> {
        Some(Arc::as_ptr(&page.0) as usize)
    }

    fn map(&self, range: &FakeRange, index: usize, page: FakePage) -> Result<(), FakePage> {
        if self.refuse_map_at.load(Ordering::SeqCst) == range.base || self.map_fault.fails() {
            return Err(page);
        }
        let mut slots = range.slots();
        match slots.get(index) {
            Some(Slot::Never | Slot::Unmapped) => {}
            _ => return Err(page),
        }
        slots[index] = Slot::Mapped { page, accessible: false };
        Ok(())
    }

    fn set_access(&self, range: &FakeRange, first: usize, count: usize) -> bool {
        let at = range.base + first * PAGE_BYTES;
        let hook = {
            let mut hook = self.access_hook.lock().unwrap();
            if hook.as_ref().is_some_and(|(hook_at, _)| *hook_at == at) {
                hook.take()
            } else {
                None
            }
        };
        if let Some((_, hook)) = hook {
            hook();
        }
        if self.access_fault.fails() {
            return false;
        }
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
        if self.calls_of.load(Ordering::SeqCst) == range.base {
            self.log('u');
        }
        let stuck = self.stuck_unmap_at.load(Ordering::SeqCst);
        let begin = range.base + first * PAGE_BYTES;
        if stuck != 0 && (begin..begin + count * PAGE_BYTES).contains(&stuck) {
            return Vec::new();
        }
        let mut slots = range.slots();
        let Some(run) = slots.get_mut(first..first + count) else {
            return Vec::new();
        };
        if !run.iter().all(|slot| matches!(slot, Slot::Mapped { .. }))
            || self.fail_unmaps.load(Ordering::SeqCst)
        {
            return Vec::new();
        }
        if count > 1 && self.fail_runs_partway.load(Ordering::SeqCst) {
            if let Slot::Mapped { page, .. } = std::mem::replace(&mut run[0], Slot::Unmapped) {
                run[0] = Slot::Ghost(page);
            }
            return Vec::new();
        }
        run.iter_mut()
            .filter_map(|slot| match std::mem::replace(slot, Slot::Unmapped) {
                Slot::Mapped { page, .. } => Some(page),
                _ => None,
            })
            .collect()
    }

    fn unmap_page(&self, range: &FakeRange, index: usize) -> Option<FakePage> {
        {
            let mut slots = range.slots();
            let slot = slots.get_mut(index)?;
            if matches!(slot, Slot::Ghost(_)) {
                // The driver refuses the unmap, and says nothing is mapped
                // there unless the question fails.
                if self.fail_access_queries.load(Ordering::SeqCst) {
                    return None;
                }
                let Slot::Ghost(page) = std::mem::replace(slot, Slot::Unmapped) else {
                    unreachable!()
                };
                return Some(page);
            }
        }
        self.unmap(range, index, 1).pop()
    }

    fn clear(&self, range: &FakeRange, pages: &[usize]) -> bool {
        if self.fail_clears.load(Ordering::SeqCst) {
            return false;
        }
        for &p in pages {
            range.reach(p).clear();
        }
        true
    }

    fn allocate_whole(&self, _home: &(), bytes: usize) -> Option<Vec<u8>> {
        Some(vec![0; bytes])
    }

    fn whole_address(&self, whole: &Vec<u8>) -> usize {
        whole.as_ptr() as usize
    }

    fn share_mapped(&self, range: &FakeRange, index: usize) -> Option<FakePage> {
        match range.slots().get(index) {
            Some(Slot::Mapped { page, .. }) => Some(page.clone()),
            _ => None,
        }
    }

    fn share_page(&self, page: &FakePage) -> Option<FakePage> {
        Some(page.clone())
    }

    fn fix_pages(&self, fixups: &[PageFixup<'_, FakeRange>]) -> bool {
        for fixup in fixups {
            match *fixup {
                PageFixup::Copy { destination, page, source, source_page } => {
                    destination.reach(page).copy_from(&source.reach(source_page))
                }
                PageFixup::Clear { destination, page } => {
                    if self.fail_clears.load(Ordering::SeqCst) {
                        return false;
                    }
                    destination.reach(page).clear()
                }
            }
            self.fixed.fetch_add(1, Ordering::SeqCst);
        }
        let me = std::thread::current().id();
        if self.sync_blocked.lock().unwrap().take_if(|blocked| *blocked == me).is_some() {
            self.sync_entered.store(true, Ordering::SeqCst);
            wait_for(&self.sync_release, Duration::from_secs(10));
        }
        if self.calls_of.load(Ordering::SeqCst) != 0 {
            self.log('c');
        }
        true
    }
}

/// One test at a time: they share the process's ledger and barrier.
fn serial() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    let lock = LOCK.lock().unwrap_or_else(PoisonError::into_inner);
    // The cache may hold device pages: regions share them.
    StateLedger::process().enable_lending();
    RemapBarrier::set_translation_flush(None);
    lock
}

/// A pool whose thread never creates pages: writers make them on demand.
struct Pool(Arc<PagePool<Fake>>);

impl Pool {
    fn new() -> Self {
        Self(
            PagePool::new(Arc::new(Fake::default()), Box::new(|_| false), Box::new(|| 0), 0, None)
                .expect("pool thread"),
        )
    }

    fn fake(&self) -> &Arc<Fake> {
        self.0.backend()
    }

    fn region(&self, shape: RegionShape) -> Arc<Region<Fake>> {
        Region::create(Some(&self.0), self.fake(), &(), shape, None, 1).expect("region")
    }

    fn park(&self) -> Arc<PagePark<Fake>> {
        PagePark::new(self.0.clone())
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        self.0.stop();
    }
}

fn shape(row_bytes: usize, rows: usize, segments: usize) -> RegionShape {
    RegionShape { segments, ..RegionShape::new(row_bytes, rows) }
}

/// `FillRows`' pattern from word `first` on: word `i` of segment `segment`
/// holds `salt ^ (segment * 1000003 + i)`.
fn pattern(segment: usize, first: usize, words: usize, salt: u32) -> Vec<u32> {
    (first..first + words)
        .map(|i| salt ^ (segment as u32).wrapping_mul(1_000_003).wrapping_add(i as u32))
        .collect()
}

/// Writes rows `[first, end)` of every segment with the pattern.
fn fill_rows(region: &Region<Fake>, first: usize, end: usize, salt: u32) {
    let shape = region.shape();
    let range = region.range().unwrap();
    let row_words = shape.row_bytes / 4;
    for segment in 0..shape.segments {
        range.write_words(
            segment * shape.stride() + first * shape.row_bytes,
            &pattern(segment, first * row_words, (end - first) * row_words, salt),
        );
    }
}

/// Whether rows `[first, end)` of every segment hold the pattern.
fn rows_match(region: &Region<Fake>, first: usize, end: usize, salt: u32) -> bool {
    let shape = region.shape();
    let range = region.range().unwrap();
    let row_words = shape.row_bytes / 4;
    (0..shape.segments).all(|segment| {
        range.read_words(
            segment * shape.stride() + first * shape.row_bytes,
            (end - first) * row_words,
        ) == pattern(segment, first * row_words, (end - first) * row_words, salt)
    })
}

/// Whether the parked page holds the pattern of words `[first, first +
/// WORDS)` of segment `segment`.
fn parked_matches(
    park: &PagePark<Fake>,
    parked: &ParkedPage<Fake>,
    segment: usize,
    first: usize,
    salt: u32,
) -> bool {
    let (range, offset) = park.range_of(parked.address()).unwrap();
    range.read_words(offset, WORDS) == pattern(segment, first, WORDS, salt)
}

fn zero(region: &Region<Fake>, offset: usize, words: usize) -> bool {
    region.range().unwrap().read_words(offset, words).iter().all(|&word| word == 0)
}

fn fail_flush() -> bool {
    false
}

/// A checkpoint keeps a session's pages instead of copying its rows: the
/// park maps them a second time, a second session restores them by
/// mapping, the writer copies a page only when it rewrites shared rows, and
/// the ledger counts every page once (`SharedPages`).
#[test]
fn shared_pages() {
    let _serial = serial();
    let pool = Pool::new();
    let park = pool.park();
    let ledger = StateLedger::process();
    let before = ledger.totals();
    let used_before = pool.0.stats().pages_in_use;
    let (row_bytes, rows_per_page) = (1024, PAGE_BYTES / 1024);
    let pages = 6;
    let rows = pages * rows_per_page;
    let a = pool.region(RegionShape::new(row_bytes, rows));
    let b = pool.region(RegionShape::new(row_bytes, rows));
    assert!(Arc::ptr_eq(&pool.0.find_region(a.address()).unwrap(), &a));
    assert!(Arc::ptr_eq(&pool.0.find_region(a.address() + a.bytes() - 1).unwrap(), &a));
    assert!(Arc::ptr_eq(&pool.0.find_region(b.address() + 5).unwrap(), &b));
    assert!(pool.0.find_region(a.address() + a.bytes()).is_none_or(|r| !Arc::ptr_eq(&r, &a)));
    // The writer fills four pages and half of the fifth.
    let frontier = 4 * rows_per_page + rows_per_page / 2;
    a.ensure(frontier).unwrap();
    fill_rows(&a, 0, frontier, 0xaa);
    let mapped = ledger.totals().mapped_bytes;
    // A checkpoint shares the rows written so far: no copy, no new page.
    let mut parked = Vec::new();
    for p in 0..5 {
        let end = ((p + 1) * PAGE_BYTES).min(frontier * row_bytes);
        let page = a.share(p, end).expect("shared page");
        let at = park.park(&page).expect("parked");
        assert!(Arc::ptr_eq(at.page(), &page));
        // One address per page.
        assert!(Arc::ptr_eq(&park.park(&page).unwrap(), &at));
        assert!(Arc::ptr_eq(&park.find(at.address() + 4096).unwrap(), &at));
        assert!(park.contains(at.address()));
        parked.push(at);
    }
    assert!(!park.contains(a.address()));
    assert_eq!(a.shared_pages(), 5);
    assert_eq!(ledger.totals().mapped_bytes, mapped);
    assert_eq!(ledger.totals().lendable_bytes, before.lendable_bytes);
    assert_eq!(pool.0.stats().pages_in_use, used_before + 5);
    for (p, at) in parked.iter().enumerate().take(4) {
        assert!(parked_matches(&park, at, 0, p * WORDS, 0xaa));
    }
    // Appending past the shared rows writes in place, even in a shared page.
    a.prepare_write(frontier, frontier + 16, frontier).unwrap();
    assert_eq!(a.shared_pages(), 5);
    // A second session restores the four whole pages by mapping them and
    // leaves the fifth, which the checkpoint only half fills, to a load.
    let mut plan: Vec<Option<Arc<SharedPage<Fake>>>> = vec![None; pages];
    for p in 0..4 {
        plan[p] = Some(parked[p].page().clone());
    }
    let adopted = b.restore(&plan, frontier);
    b.settle_remaps().unwrap();
    assert_eq!(adopted, [true, true, true, true, false, false]);
    assert_eq!(b.backed_rows(), 4 * rows_per_page);
    assert_eq!(b.shared_pages(), 4);
    // Still counted once.
    assert_eq!(ledger.totals().mapped_bytes, mapped);
    b.ensure(frontier).unwrap();
    assert_eq!(ledger.totals().mapped_bytes, mapped + PAGE_BYTES);
    assert!(rows_match(&b, 0, 4 * rows_per_page, 0xaa));
    // Restoring the same checkpoint again keeps what is already mapped.
    let adopted = b.restore(&plan, frontier);
    b.settle_remaps().unwrap();
    assert!(adopted[0] && adopted[3]);
    assert_eq!(b.shared_pages(), 4);
    // The second session rewinds into page 2 and rewrites from there: it
    // gets a copy of page 2, whose first rows it keeps, and a cleared page
    // 3; the others stay shared.
    let rewind = 2 * rows_per_page + 100;
    b.prepare_write(rewind, 4 * rows_per_page, rewind).unwrap();
    // The new pages are reachable, copied and cleared only after the
    // barrier.
    assert_eq!(pool.0.stats().fixups, 1);
    b.settle_remaps().unwrap();
    assert_eq!(pool.0.stats().fixups, 0);
    assert_eq!(b.shared_pages(), 2);
    assert_eq!(ledger.totals().mapped_bytes, mapped + 3 * PAGE_BYTES);
    assert!(rows_match(&b, 0, 3 * rows_per_page, 0xaa));
    assert!(zero(&b, 3 * PAGE_BYTES, WORDS));
    assert!(b.backed_rows() >= frontier);
    fill_rows(&b, rewind, 4 * rows_per_page, 0xbb);
    assert!(rows_match(&b, 0, rewind, 0xaa));
    assert!(rows_match(&b, rewind, rewind + 1, 0xbb));
    // Neither the writer nor the checkpoint saw that.
    assert!(rows_match(&a, 0, frontier, 0xaa));
    assert!(parked_matches(&park, &parked[3], 0, 3 * WORDS, 0xaa));
    // The writer is given to another conversation: the checkpoint keeps the
    // pages, now cache memory, and the writer maps new ones as it writes.
    let _ = a.restore(&[], rows);
    a.settle_remaps().unwrap();
    assert_eq!(a.backed_rows(), 0);
    assert_eq!(a.shared_pages(), 0);
    // Pages 0 and 1 are still mapped by the second session; 2, 3 and 4
    // only by the checkpoint.
    assert_eq!(ledger.totals().mapped_bytes, mapped);
    assert_eq!(ledger.totals().lendable_bytes, before.lendable_bytes + 3 * PAGE_BYTES);
    a.ensure(frontier).unwrap();
    fill_rows(&a, 0, frontier, 0xcc);
    for (p, at) in parked.iter().enumerate().take(4) {
        assert!(parked_matches(&park, at, 0, p * WORDS, 0xaa));
    }
    // The first session restores the checkpoint into its new pages: it
    // takes the shared pages back, and its own pages there return to the
    // pool.
    let adopted = a.restore(&plan, frontier);
    a.settle_remaps().unwrap();
    assert!(adopted[0] && adopted[3] && !adopted[4]);
    assert!(rows_match(&a, 0, 4 * rows_per_page, 0xaa));
    // The checkpoint is evicted: pages no session maps return to the pool,
    // the others stay with their sessions, and the park addresses go at the
    // next sweep.
    assert_eq!(park.stats().parked, 5);
    parked.clear();
    plan.clear();
    assert_eq!(park.stats().parked, 0);
    assert!(park.stats().stale >= 5);
    assert_eq!(ledger.totals().lendable_bytes, before.lendable_bytes);
    assert!(park.sweep() >= 5);
    assert_eq!(park.stats().stale, 0);
    assert!(rows_match(&a, 0, 4 * rows_per_page, 0xaa));
    assert!(rows_match(&b, 0, rewind, 0xaa));
    // A page with a single user left is that user's again: writes go in
    // place.
    let mapped_now = ledger.totals().mapped_bytes;
    assert_eq!(a.shared_pages(), 2);
    assert_eq!(b.shared_pages(), 2);
    a.prepare_write(2 * rows_per_page, 3 * rows_per_page, 2 * rows_per_page).unwrap();
    assert_eq!(ledger.totals().mapped_bytes, mapped_now);
    // Pages 0 and 1 are still shared by the two sessions: rewriting page 0
    // in place copies it, rows included.
    b.prepare_write(0, rows_per_page, rows_per_page).unwrap();
    b.settle_remaps().unwrap();
    assert_eq!(ledger.totals().mapped_bytes, mapped_now + PAGE_BYTES);
    assert_eq!(a.shared_pages(), 1);
    assert_eq!(b.shared_pages(), 1);
    assert!(rows_match(&a, 0, 4 * rows_per_page, 0xaa));
    assert!(rows_match(&b, 0, rewind, 0xaa));
    drop((a, b));
    let after = ledger.totals();
    assert_eq!(after.mapped_bytes, before.mapped_bytes);
    assert_eq!(after.lendable_bytes, before.lendable_bytes);
    assert_eq!(pool.0.stats().pages_in_use, used_before);
    assert_eq!(pool.0.stats().aliases, 0);
}

/// A region of several segments shares pages when each segment starts on a
/// page: every segment's rows are shared, restored and rewritten as one
/// segment's are (`SharedSegments`).
#[test]
fn shared_segments() {
    let _serial = serial();
    let pool = Pool::new();
    let park = pool.park();
    let ledger = StateLedger::process();
    let before = ledger.totals();
    let used_before = pool.0.stats().pages_in_use;
    let (row_bytes, rows_per_page) = (1024, PAGE_BYTES / 1024);
    let (segments, segment_pages) = (3, 4);
    let rows = segment_pages * rows_per_page;
    let a = pool.region(shape(row_bytes, rows, segments));
    let b = pool.region(shape(row_bytes, rows, segments));
    let stride = rows * row_bytes;
    let frontier = 2 * rows_per_page + rows_per_page / 2;
    a.ensure(frontier).unwrap();
    fill_rows(&a, 0, frontier, 0xaa);
    let mapped = ledger.totals().mapped_bytes;
    let mut parked = Vec::new();
    let mut plan: Vec<Option<Arc<SharedPage<Fake>>>> = vec![None; segments * segment_pages];
    for s in 0..segments {
        for p in 0..3 {
            let page = s * segment_pages + p;
            let shared = a
                .share(page, s * stride + ((p + 1) * PAGE_BYTES).min(frontier * row_bytes))
                .expect("shared page");
            parked.push(park.park(&shared).expect("parked"));
            if p < 2 {
                plan[page] = Some(shared);
            }
        }
    }
    assert_eq!(a.shared_pages(), 9);
    assert_eq!(ledger.totals().mapped_bytes, mapped);
    // Appending past the shared rows writes in place in every segment.
    a.prepare_write(frontier, frontier + 16, frontier).unwrap();
    assert_eq!(a.shared_pages(), 9);
    // A second region restores the whole pages of every segment by mapping.
    let adopted = b.restore(&plan, frontier);
    b.settle_remaps().unwrap();
    for (page, &adopted) in adopted.iter().enumerate() {
        assert_eq!(adopted, page % segment_pages < 2, "page {page}");
    }
    assert_eq!(b.backed_rows(), 2 * rows_per_page);
    assert_eq!(b.shared_pages(), 6);
    assert_eq!(ledger.totals().mapped_bytes, mapped);
    b.ensure(frontier).unwrap();
    assert_eq!(ledger.totals().mapped_bytes, mapped + segments * PAGE_BYTES);
    assert!(rows_match(&b, 0, 2 * rows_per_page, 0xaa));
    // It rewinds into the second page: a copy of that page in every
    // segment, whose first rows it keeps; the first pages stay shared.
    let rewind = rows_per_page + 100;
    b.prepare_write(rewind, frontier, rewind).unwrap();
    assert_eq!(pool.0.stats().fixups, segments);
    b.settle_remaps().unwrap();
    assert_eq!(b.shared_pages(), 3);
    assert_eq!(ledger.totals().mapped_bytes, mapped + 2 * segments * PAGE_BYTES);
    assert!(rows_match(&b, 0, rewind, 0xaa));
    // Its new rows reach neither the writer nor the checkpoint.
    fill_rows(&b, rewind, frontier, 0xbb);
    assert!(rows_match(&b, 0, rewind, 0xaa));
    assert!(rows_match(&a, 0, frontier, 0xaa));
    for s in 0..segments {
        assert!(parked_matches(&park, &parked[s * 3 + 1], s, WORDS, 0xaa));
    }
    // A restore that maps nothing releases what others share in the rows it
    // brings, in every segment.
    let _ = a.restore(&[], frontier);
    a.settle_remaps().unwrap();
    assert_eq!(a.shared_pages(), 0);
    assert_eq!(a.backed_rows(), 0);
    // Segments that do not start on a page share nothing.
    let c = pool.region(shape(1000, 5000, 2));
    c.ensure(5000).unwrap();
    assert!(c.share(0, 1000).is_none());
    parked.clear();
    plan.clear();
    let _ = park.sweep();
    drop((a, b, c));
    let after = ledger.totals();
    assert_eq!(after.mapped_bytes, before.mapped_bytes);
    assert_eq!(after.lendable_bytes, before.lendable_bytes);
    assert_eq!(pool.0.stats().pages_in_use, used_before);
}

/// Regions a and b over three pages: a holds rows with `salt`, b maps a's
/// pages, as a restore does (`Restored`).
struct Pair {
    a: Arc<Region<Fake>>,
    b: Arc<Region<Fake>>,
    parked: Vec<Arc<ParkedPage<Fake>>>,
}

const PAIR_ROW_BYTES: usize = 1024;
const PAIR_ROWS_PER_PAGE: usize = PAGE_BYTES / PAIR_ROW_BYTES;
const PAIR_ROWS: usize = 3 * PAIR_ROWS_PER_PAGE;

fn restored(pool: &Pool, park: &PagePark<Fake>, salt: u32) -> Pair {
    let a = pool.region(RegionShape::new(PAIR_ROW_BYTES, PAIR_ROWS));
    let b = pool.region(RegionShape::new(PAIR_ROW_BYTES, PAIR_ROWS));
    a.ensure(PAIR_ROWS).unwrap();
    fill_rows(&a, 0, PAIR_ROWS, salt);
    let mut parked = Vec::new();
    let mut plan = Vec::new();
    for p in 0..3 {
        let at = park.park(&a.share(p, (p + 1) * PAGE_BYTES).unwrap()).unwrap();
        plan.push(Some(at.page().clone()));
        parked.push(at);
    }
    let _ = b.restore(&plan, PAIR_ROWS);
    b.settle_remaps().unwrap();
    assert_eq!(b.shared_pages(), 3);
    Pair { a, b, parked }
}

/// b's rewind into page 1, which queues a copy of the page whose first 100
/// rows b keeps.
fn rewind(pair: &Pair) -> Result<(), RegionError> {
    let rewind = PAIR_ROWS_PER_PAGE + 100;
    pair.b.prepare_write(rewind, 2 * PAIR_ROWS_PER_PAGE, rewind)
}

fn rewound(pool: &Pool, park: &PagePark<Fake>, salt: u32) -> Pair {
    let pair = restored(pool, park, salt);
    rewind(&pair).unwrap();
    pair
}

/// b's page 1 holds its first 100 rows, copied from a's.
fn kept_rows_match(pair: &Pair, salt: u32) -> bool {
    rows_match(&pair.b, PAIR_ROWS_PER_PAGE, PAIR_ROWS_PER_PAGE + 100, salt)
}

/// The copies one region queued survive a failed barrier in another
/// region's settle: the pool serves every region of the device, and the
/// next barrier that succeeds runs them (`SharedCopiesSurviveFailedBarrier`).
#[test]
fn shared_copies_survive_a_failed_barrier() {
    let _serial = serial();
    let pool = Pool::new();
    let park = pool.park();
    let pair = rewound(&pool, &park, 0xbb);
    // a's call meets a failing flush and runs nothing.
    RemapBarrier::set_translation_flush(Some(fail_flush));
    assert_eq!(pair.a.settle_remaps(), Err(RegionError::SettleFailed));
    RemapBarrier::set_translation_flush(None);
    assert_eq!(pool.0.stats().fixups, 1);
    // b's own call still finds its copy.
    pair.b.settle_remaps().unwrap();
    assert_eq!(pool.0.stats().fixups, 0);
    assert!(kept_rows_match(&pair, 0xbb));
    assert_eq!(pair.b.backed_rows(), PAIR_ROWS);
}

/// A failed barrier in the writer's own settle runs nothing, also after
/// retries that fail; the next settle that succeeds runs the copy.
#[test]
fn a_failed_settle_runs_its_copy_at_the_next_barrier() {
    let _serial = serial();
    let pool = Pool::new();
    let park = pool.park();
    let pair = rewound(&pool, &park, 0x5a);
    RemapBarrier::set_translation_flush(Some(fail_flush));
    assert_eq!(pair.b.settle_remaps(), Err(RegionError::SettleFailed));
    assert_eq!(pair.b.settle_remaps(), Err(RegionError::SettleFailed));
    assert_eq!(pool.fake().fixed.load(Ordering::SeqCst), 0);
    assert!(RemapBarrier::pending());
    RemapBarrier::set_translation_flush(None);
    pair.b.settle_remaps().unwrap();
    assert_eq!(pool.fake().fixed.load(Ordering::SeqCst), 1);
    assert!(!RemapBarrier::pending());
    assert!(kept_rows_match(&pair, 0x5a));
}

/// The flush of `trim_during_settle`: its first call on the settling thread
/// lets the other thread trim and waits up to 2 s for the trim to end, and
/// notes whether it did. Every call flushes when `FLUSH_WORKS`, else fails.
static FLUSH_ENTERED: AtomicBool = AtomicBool::new(false);
static TRIM_STARTED: AtomicBool = AtomicBool::new(false);
static TRIM_DONE: AtomicBool = AtomicBool::new(false);
static TRIM_SEEN: AtomicBool = AtomicBool::new(false);
static FLUSH_WORKS: AtomicBool = AtomicBool::new(false);
static SETTLING: Mutex<Option<std::thread::ThreadId>> = Mutex::new(None);

fn wait_for(flag: &AtomicBool, limit: Duration) {
    let end = Instant::now() + limit;
    while !flag.load(Ordering::SeqCst) && Instant::now() < end {
        std::thread::yield_now();
    }
}

fn flush_after_trim() -> bool {
    let settling = *SETTLING.lock().unwrap_or_else(PoisonError::into_inner);
    if settling == Some(std::thread::current().id()) && !FLUSH_ENTERED.swap(true, Ordering::SeqCst)
    {
        wait_for(&TRIM_STARTED, Duration::from_secs(5));
        wait_for(&TRIM_DONE, Duration::from_secs(2));
        TRIM_SEEN.store(TRIM_DONE.load(Ordering::SeqCst), Ordering::SeqCst);
    }
    FLUSH_WORKS.load(Ordering::SeqCst)
}

/// a's settle takes b's copy into its page 1, and while its barrier runs,
/// another thread trims b to `rows`; the barrier then flushes or fails
/// (`flush`). Returns whether the trim ended while a's call ran
/// (`TrimDuringSettle`).
fn trim_during_settle(pair: &Pair, rows: usize, flush: bool) -> bool {
    for flag in [&FLUSH_ENTERED, &TRIM_STARTED, &TRIM_DONE, &TRIM_SEEN] {
        flag.store(false, Ordering::SeqCst);
    }
    FLUSH_WORKS.store(flush, Ordering::SeqCst);
    *SETTLING.lock().unwrap_or_else(PoisonError::into_inner) = Some(std::thread::current().id());
    RemapBarrier::set_translation_flush(Some(flush_after_trim));
    let b = pair.b.clone();
    let trimmer = std::thread::spawn(move || {
        wait_for(&FLUSH_ENTERED, Duration::from_secs(5));
        TRIM_STARTED.store(true, Ordering::SeqCst);
        b.trim_to(rows);
        TRIM_DONE.store(true, Ordering::SeqCst);
    });
    assert_eq!(pair.a.settle_remaps().is_ok(), flush);
    trimmer.join().unwrap();
    RemapBarrier::set_translation_flush(None);
    assert!(FLUSH_ENTERED.load(Ordering::SeqCst));
    assert_eq!(pair.b.backed_rows(), rows);
    TRIM_SEEN.load(Ordering::SeqCst)
}

/// A region that unmaps a page while another thread's settle holds the copy
/// queued into it does not wait for that call. The call drops the copy: a
/// barrier that fails queues it no more, one that succeeds launches it into
/// no address that lost its page. A copy into a page the trim keeps runs at
/// the next barrier (`UnmapCancelsSettlingCopies`).
#[test]
fn unmap_cancels_settling_copies() {
    let _serial = serial();
    let pool = Pool::new();
    let park = pool.park();
    for flush in [false, true] {
        // Trims pages 1 and 2.
        let salt = if flush { 0xcd } else { 0xcc };
        let pair = rewound(&pool, &park, salt);
        assert_eq!(pool.0.stats().fixups, 1);
        let fixed = pool.fake().fixed.load(Ordering::SeqCst);
        assert!(trim_during_settle(&pair, PAIR_ROWS_PER_PAGE, flush));
        let stats = pool.0.stats();
        assert_eq!((stats.fixups, stats.aliases), (0, usize::from(!flush)));
        assert_eq!(pool.fake().fixed.load(Ordering::SeqCst), fixed);
        pair.a.settle_remaps().unwrap();
        assert_eq!(pool.0.stats().aliases, 0);
        assert!(rows_match(&pair.b, 0, PAIR_ROWS_PER_PAGE, salt));
        assert!(rows_match(&pair.a, 0, PAIR_ROWS, salt));
    }
    // Trims page 2 alone: the copy into page 1 runs at the next barrier.
    let pair = rewound(&pool, &park, 0xdd);
    assert!(trim_during_settle(&pair, 2 * PAIR_ROWS_PER_PAGE, false));
    assert_eq!(pool.0.stats().fixups, 1);
    pair.b.settle_remaps().unwrap();
    assert_eq!(pool.0.stats().fixups, 0);
    assert!(kept_rows_match(&pair, 0xdd));
}

/// A copy dropped before its barrier leaves its alias mapped and its source
/// page held. A barrier another caller runs directly, as region creation
/// does, answers the remaps but unmaps no alias: the next settle still does
/// and lets the page go. A copy after it runs as before
/// (`DroppedCopyAfterDirectBarrier`).
#[test]
fn dropped_copy_after_a_direct_barrier() {
    let _serial = serial();
    let pool = Pool::new();
    let park = pool.park();
    {
        let pair = rewound(&pool, &park, 0xee);
        let stats = pool.0.stats();
        assert_eq!((stats.fixups, stats.aliases, stats.held_sources), (1, 1, 0));
        pair.b.trim_to(PAIR_ROWS_PER_PAGE);
        let stats = pool.0.stats();
        assert_eq!((stats.fixups, stats.aliases, stats.held_sources), (0, 1, 1));
        // The dropped copy's source: page 1, which a and the park hold too.
        let users = Arc::strong_count(pair.parked[1].page());
        assert!(RemapBarrier::settle());
        assert!(!RemapBarrier::pending());
        pair.b.settle_remaps().unwrap();
        let stats = pool.0.stats();
        assert_eq!((stats.aliases, stats.held_sources), (0, 0));
        assert_eq!(Arc::strong_count(pair.parked[1].page()), users - 1);
    }
    let pair = rewound(&pool, &park, 0xef);
    pair.b.settle_remaps().unwrap();
    assert!(kept_rows_match(&pair, 0xef));
    assert_eq!(pool.0.stats().aliases, 0);
    // An alias given back unqueued, as by a replacement that gave up.
    let alias = pool.0.alias_for_copy(pair.parked[0].page().handle().unwrap()).unwrap();
    alias.give_back(Some(pair.parked[0].page().clone()));
    assert_eq!(pool.0.stats().aliases, 1);
    assert_eq!(pool.0.stats().held_sources, 1);
    // It goes without a barrier.
    let settles = RemapBarrier::stats().settles;
    RemapBarrier::hold();
    pool.0.unmap_done_aliases();
    RemapBarrier::release();
    assert_eq!(pool.0.stats().aliases, 0);
    assert_eq!(pool.0.stats().held_sources, 0);
    assert_eq!(RemapBarrier::stats().settles, settles);
    // One that drops, with no page to hold, counts the same.
    let alias = pool.0.alias_for_copy(pair.parked[0].page().handle().unwrap()).unwrap();
    drop(alias);
    assert_eq!(pool.0.stats().aliases, 1);
    assert_eq!(pool.0.stats().held_sources, 0);
    assert!(RemapBarrier::settle());
    pair.b.settle_remaps().unwrap();
    assert_eq!(pool.0.stats().aliases, 0);
    // A done alias goes even when the barrier fails: the device never read
    // it.
    let failing = rewound(&pool, &park, 0xf5);
    failing.b.trim_to(PAIR_ROWS_PER_PAGE);
    RemapBarrier::set_translation_flush(Some(fail_flush));
    let settled = failing.b.settle_remaps();
    RemapBarrier::set_translation_flush(None);
    assert_eq!(settled, Err(RegionError::SettleFailed));
    assert_eq!(pool.0.stats().aliases, 0);
    assert_eq!(pool.0.stats().held_sources, 0);
    failing.b.settle_remaps().unwrap();
}

/// An alias a replacement holds before it queued its copy stays mapped
/// through every settle, after a barrier run directly too: its copy reads
/// it later. The alias of a copy that ran goes meanwhile, and the held one
/// once it came back (`UnqueuedAliasStaysMapped`).
#[test]
fn an_unqueued_alias_stays_mapped() {
    let _serial = serial();
    let pool = Pool::new();
    let park = pool.park();
    let pair = rewound(&pool, &park, 0xf1);
    let alias = pool.0.alias_for_copy(pair.parked[0].page().handle().unwrap()).unwrap();
    assert_eq!(pool.0.stats().aliases, 2);
    // b's copy runs and its alias goes; the held one stays.
    pair.b.settle_remaps().unwrap();
    assert!(kept_rows_match(&pair, 0xf1));
    let stats = pool.0.stats();
    assert_eq!((stats.fixups, stats.aliases, stats.held_sources), (0, 1, 0));
    assert!(RemapBarrier::settle());
    pair.a.settle_remaps().unwrap();
    assert_eq!(pool.0.stats().aliases, 1);
    alias.give_back(Some(pair.parked[0].page().clone()));
    pair.a.settle_remaps().unwrap();
    let stats = pool.0.stats();
    assert_eq!((stats.aliases, stats.held_sources), (0, 0));
}

/// A rewind that finds every scratch alias held waits for one: another
/// thread gives one back meanwhile. With all of them held for longer, it
/// fails after [`PagePool::ALIAS_WAIT`], and takes none for good
/// (`FullScratch`).
#[test]
fn a_full_scratch_waits_then_fails_the_rewind() {
    let _serial = serial();
    let pool = Pool::new();
    let park = pool.park();
    let pair = restored(&pool, &park, 0xf3);
    let page = pair.parked[0].page().clone();
    let holding = AtomicBool::new(false);
    let given_back = AtomicBool::new(false);
    let mut held = std::thread::scope(|scope| {
        let holder = scope.spawn(|| {
            let mut held: Vec<_> = (0..PagePool::<Fake>::SCRATCH_PAGES)
                .map(|_| pool.0.alias_for_copy(page.handle().unwrap()).unwrap())
                .collect();
            holding.store(true, Ordering::SeqCst);
            std::thread::sleep(Duration::from_millis(20));
            given_back.store(true, Ordering::SeqCst);
            drop(held.pop());
            held
        });
        while !holding.load(Ordering::SeqCst) {
            std::thread::yield_now();
        }
        rewind(&pair).unwrap();
        assert!(given_back.load(Ordering::SeqCst));
        holder.join().unwrap()
    });
    pair.b.settle_remaps().unwrap();
    assert!(kept_rows_match(&pair, 0xf3));
    // This thread holds them all now: nobody gives one back.
    let again = restored(&pool, &park, 0xf4);
    held.push(pool.0.alias_for_copy(page.handle().unwrap()).unwrap());
    assert_eq!(pool.0.stats().aliases, PagePool::<Fake>::SCRATCH_PAGES);
    let start = Instant::now();
    assert_eq!(rewind(&again), Err(RegionError::SettleFailed));
    assert!(start.elapsed() >= PagePool::<Fake>::ALIAS_WAIT);
    assert_eq!(pool.0.stats().aliases, PagePool::<Fake>::SCRATCH_PAGES);
    held.clear();
    rewind(&again).unwrap();
    again.b.settle_remaps().unwrap();
    assert!(kept_rows_match(&again, 0xf4));
    assert_eq!(pool.0.stats().aliases, 0);
}

/// settle_remaps ends this thread's holds also when it runs no barrier, as
/// when another thread's barrier answered the remaps they came with: other
/// threads' device work goes on at once (`SettleEndsHolds`).
#[test]
fn settle_ends_holds() {
    let _serial = serial();
    let pool = Pool::new();
    assert!(pool.0.settle_remaps());
    let settles = RemapBarrier::stats().settles;
    RemapBarrier::hold();
    RemapBarrier::hold();
    assert!(pool.0.settle_remaps());
    assert_eq!(RemapBarrier::stats().settles, settles);
    let start = Instant::now();
    std::thread::spawn(|| drop(DeviceWorkScope::new())).join().unwrap();
    assert!(start.elapsed() < RemapBarrier::HOLD_LIMIT / 2);
}

/// A restore plan maps only the pages the checkpoint's chunks fill
/// completely, where the region expects them: a half page, rows at another
/// offset, or rows that live elsewhere are left to a load.
#[test]
fn a_restore_plan_maps_only_complete_pages() {
    let _serial = serial();
    let pool = Pool::new();
    let park = pool.park();
    let rows_per_page = PAGE_BYTES / 1024;
    let a = pool.region(RegionShape::new(1024, 4 * rows_per_page));
    let b = pool.region(RegionShape::new(1024, 4 * rows_per_page));
    a.ensure(4 * rows_per_page).unwrap();
    fill_rows(&a, 0, 4 * rows_per_page, 0x11);
    let parked: Vec<_> =
        (0..4).map(|p| park.park(&a.share(p, (p + 1) * PAGE_BYTES).unwrap()).unwrap()).collect();
    let chunk = PAGE_BYTES / 4;
    let mut plan = RestorePlan::new(&b, Some(&park));
    // Page 0 in four chunks, page 1 only half, page 2 at the wrong offset,
    // page 3 whole but with one chunk from page 0's park address.
    for k in 0..4 {
        plan.add(k * chunk, parked[0].address() + k * chunk, chunk);
    }
    plan.add(PAGE_BYTES, parked[1].address(), PAGE_BYTES / 2);
    plan.add(2 * PAGE_BYTES + 1024, parked[2].address(), PAGE_BYTES - 1024);
    plan.add(3 * PAGE_BYTES, parked[3].address(), PAGE_BYTES / 2);
    plan.add(3 * PAGE_BYTES + PAGE_BYTES / 2, parked[0].address(), PAGE_BYTES / 2);
    let adopted = plan.apply(4 * rows_per_page);
    b.settle_remaps().unwrap();
    assert_eq!(adopted, [true, false, false, false]);
    assert_eq!(b.shared_pages(), 1);
    assert_eq!(b.backed_rows(), rows_per_page);
    assert!(rows_match(&b, 0, rows_per_page, 0x11));
    // Without a park the plan only releases what others share.
    let mut plan = RestorePlan::new(&b, None);
    plan.add(0, parked[0].address(), PAGE_BYTES);
    assert!(plan.apply(4 * rows_per_page).iter().all(|&adopted| !adopted));
    b.settle_remaps().unwrap();
    assert_eq!(b.shared_pages(), 0);
    assert_eq!(b.backed_rows(), 0);
}

/// The cache's view of the park: rows within one page of a region are
/// shared at their park address, rows across a page or outside any region
/// are not, and the view holds the page until it is dropped.
#[test]
fn parked_rows_share_rows_within_one_page() {
    let _serial = serial();
    let pool = Pool::new();
    let park = pool.park();
    let rows = ParkedRows::new(park.clone());
    let rows_per_page = PAGE_BYTES / 1024;
    let a = pool.region(RegionShape::new(1024, 2 * rows_per_page));
    a.ensure(2 * rows_per_page).unwrap();
    fill_rows(&a, 0, 2 * rows_per_page, 0x22);
    let view = rows.share(a.address() + PAGE_BYTES + 4096, 8192).expect("rows within page 1");
    assert_eq!(view.bytes(), 8192);
    assert!(rows.contains(view.address()));
    assert!(!rows.contains(a.address()));
    let (range, offset) = park.range_of(view.address()).unwrap();
    assert_eq!(range.read_words(offset, 2048), pattern(0, WORDS + 1024, 2048, 0x22));
    assert_eq!(a.shared_pages(), 1);
    assert!(rows.share(a.address() + PAGE_BYTES - 1024, 2048).is_none());
    assert!(rows.share(a.address(), 0).is_none());
    assert!(rows.share(a.address() + a.bytes() + PAGE_BYTES, 1024).is_none());
    // The same page shares one park address.
    let again = rows.share(a.address() + PAGE_BYTES, 1024).unwrap();
    assert_eq!(again.address(), view.address() - 4096);
    assert_eq!(park.stats().parked, 1);
    drop((view, again));
    assert_eq!(park.stats().parked, 0);
    rows.sweep();
    assert_eq!(park.stats().stale, 0);
    assert_eq!(a.shared_pages(), 0);
}

/// A rewind whose new page cannot be mapped leaves its rows unbacked and
/// gives the alias and the page back.
#[test]
fn a_refused_map_unbacks_the_replaced_rows() {
    let _serial = serial();
    let pool = Pool::new();
    let park = pool.park();
    let pair = restored(&pool, &park, 0x33);
    let refused = pair.b.address();
    pool.fake().refuse_map_at.store(refused, Ordering::SeqCst);
    assert_eq!(rewind(&pair), Err(RegionError::MapFailed));
    pool.fake().refuse_map_at.store(0, Ordering::SeqCst);
    assert_eq!(pair.b.backed_rows(), PAIR_ROWS_PER_PAGE);
    assert_eq!(pair.b.shared_pages(), 2);
    // The alias went back holding the old page, and nothing was queued.
    let stats = pool.0.stats();
    assert_eq!((stats.fixups, stats.aliases, stats.held_sources), (0, 1, 1));
    pair.b.settle_remaps().unwrap();
    let stats = pool.0.stats();
    assert_eq!((stats.fixups, stats.aliases, stats.held_sources), (0, 0, 0));
    assert_eq!(pool.fake().fixed.load(Ordering::SeqCst), 0);
    // Backing the rows again maps a new page behind the barrier.
    pair.b.ensure(PAIR_ROWS).unwrap();
    assert_eq!(pair.b.backed_rows(), PAIR_ROWS);
    assert!(rows_match(&pair.b, 0, PAIR_ROWS_PER_PAGE, 0x33));
    assert!(zero(&pair.b, PAGE_BYTES, WORDS));
}

// The failure paths of gufo-org/gufo#1531 (`region_fault_test.cpp`).

const FAULT_ROW_BYTES: usize = 4096;
const FAULT_ROWS_PER_PAGE: usize = PAGE_BYTES / FAULT_ROW_BYTES;
const FAULT_ROWS: usize = 2 * FAULT_ROWS_PER_PAGE;

/// Two pages of `source` in the park, as a checkpoint keeps them, the plan
/// that maps them, and a `target` that maps nothing yet (`SharedPages`).
struct Parked {
    _source: Arc<Region<Fake>>,
    target: Arc<Region<Fake>>,
    _parked: Vec<Arc<ParkedPage<Fake>>>,
    plan: Vec<Option<Arc<SharedPage<Fake>>>>,
}

fn park_two_pages(pool: &Pool, park: &PagePark<Fake>) -> Parked {
    let source = pool.region(RegionShape::new(FAULT_ROW_BYTES, FAULT_ROWS));
    let target = pool.region(RegionShape::new(FAULT_ROW_BYTES, FAULT_ROWS));
    source.ensure(FAULT_ROWS).unwrap();
    let parked: Vec<_> = (0..2)
        .map(|p| park.park(&source.share(p, (p + 1) * PAGE_BYTES).unwrap()).unwrap())
        .collect();
    let plan = parked.iter().map(|parked| Some(parked.page().clone())).collect();
    Parked { _source: source, target, _parked: parked, plan }
}

/// A map that fails partway keeps the pages it mapped at dirty addresses
/// before it unpublished, and owes their barrier and clear to the next
/// call, which backs the rows zeroed (`FailedMapGivesBackUnsettledPages`;
/// Gufo gives them back).
#[test]
fn a_failed_map_owes_the_barrier_and_clear_of_its_pages() {
    let _serial = serial();
    let pool = Pool::new();
    let rows = 4 * FAULT_ROWS_PER_PAGE;
    let region = pool.region(RegionShape::new(FAULT_ROW_BYTES, rows));
    region.ensure(rows).unwrap();
    fill_rows(&region, 0, rows, 0x5a);
    // Every address is dirty now; its old page comes back recycled.
    region.trim_to(0);
    pool.fake().map_fault.set(2, 1);
    assert_eq!(region.ensure(rows), Err(RegionError::MapFailed));
    pool.fake().map_fault.clear();
    assert_eq!(region.backed_rows(), 0);
    region.ensure(rows).unwrap();
    assert!(zero(&region, 0, rows * FAULT_ROW_BYTES / 4));
}

/// A failed access change leaves the pages it covered owed: the next call
/// makes them accessible before it publishes their rows, instead of finding
/// them mapped and leaving the device without access
/// (`FailedAccessGivesBackPages`; Gufo gives them back).
#[test]
fn a_failed_access_change_is_owed_to_the_next_call() {
    let _serial = serial();
    let pool = Pool::new();
    let region = pool.region(RegionShape::new(FAULT_ROW_BYTES, FAULT_ROWS));
    region.ensure(FAULT_ROWS_PER_PAGE).unwrap();
    pool.fake().access_fault.set(0, 1);
    assert_eq!(region.ensure(FAULT_ROWS), Err(RegionError::AccessFailed));
    pool.fake().access_fault.clear();
    assert_eq!(region.backed_rows(), FAULT_ROWS_PER_PAGE);
    region.ensure(FAULT_ROWS).unwrap();
    fill_rows(&region, 0, FAULT_ROWS, 0x3c);
    assert!(rows_match(&region, 0, FAULT_ROWS, 0x3c));
}

/// A restore whose access change fails keeps none of those pages: the loads
/// copy their rows instead of the device meeting pages it cannot reach
/// (`FailedRestoreAccessLeavesRowsForLoads`).
#[test]
fn a_failed_restore_access_leaves_rows_for_loads() {
    let _serial = serial();
    let pool = Pool::new();
    let park = pool.park();
    let pages = park_two_pages(&pool, &park);
    pool.fake().access_fault.set(0, 1);
    let adopted = pages.target.restore(&pages.plan, FAULT_ROWS);
    pool.fake().access_fault.clear();
    assert_eq!(adopted, [false, false]);
    assert_eq!((pages.target.mapped_bytes(), pages.target.shared_pages()), (0, 0));
    pages.target.settle_remaps().unwrap();
    pages.target.ensure(FAULT_ROWS).unwrap();
    assert!(zero(&pages.target, 0, FAULT_ROWS * FAULT_ROW_BYTES / 4));
}

/// A rewrite whose access change fails gives back the pages that replaced
/// the shared ones, with the clears queued into them
/// (`FailedReplaceAccessGivesBackPages`).
#[test]
fn a_failed_replace_access_gives_back_its_pages() {
    let _serial = serial();
    let pool = Pool::new();
    let park = pool.park();
    let pages = park_two_pages(&pool, &park);
    assert_eq!(pages.target.restore(&pages.plan, FAULT_ROWS), [true, true]);
    pages.target.settle_remaps().unwrap();
    assert_eq!(pages.target.shared_pages(), 2);
    pool.fake().access_fault.set(0, 1);
    assert_eq!(pages.target.prepare_write(0, FAULT_ROWS, 0), Err(RegionError::MapFailed));
    pool.fake().access_fault.clear();
    // No settle_remaps follows a failed write: its holds ended with it, and
    // other threads' device work goes on at once.
    let start = Instant::now();
    std::thread::spawn(|| drop(DeviceWorkScope::new())).join().unwrap();
    assert!(start.elapsed() < RemapBarrier::HOLD_LIMIT / 2);
    assert_eq!((pages.target.mapped_bytes(), pages.target.backed_rows()), (0, 0));
    assert_eq!(pool.0.stats().fixups, 0);
    pages.target.settle_remaps().unwrap();
    pages.target.ensure(FAULT_ROWS).unwrap();
    assert!(zero(&pages.target, 0, FAULT_ROWS * FAULT_ROW_BYTES / 4));
}

/// A clear this thread queued and another thread's settle gave up fails
/// this thread's next settle_remaps, once: not a settle_barrier, and also
/// when that call fails for its own barrier (`GivenUpWorkFailsItsOwner`).
#[test]
fn given_up_work_fails_its_owner() {
    let _serial = serial();
    let pool = Pool::new();
    let fake = pool.fake();
    let target = Arc::new(fake.reserve(1).unwrap());
    assert!(fake.map(&target, 0, fake.create_page().unwrap()).is_ok());
    assert!(fake.set_access(&target, 0, 1));
    let given_up_elsewhere = || {
        pool.0.queue_clear(&target, 0);
        fake.fail_clears.store(true, Ordering::SeqCst);
        let other = std::thread::scope(|s| s.spawn(|| pool.0.settle_remaps()).join().unwrap());
        fake.fail_clears.store(false, Ordering::SeqCst);
        assert!(!other);
        assert_eq!(pool.0.stats().fixups, 0);
    };
    given_up_elsewhere();
    assert!(pool.0.settle_barrier());
    assert!(!pool.0.settle_remaps());
    assert!(pool.0.settle_remaps());
    given_up_elsewhere();
    RemapBarrier::note_remap();
    RemapBarrier::set_translation_flush(Some(fail_flush));
    assert!(!pool.0.settle_remaps());
    RemapBarrier::set_translation_flush(None);
    assert!(pool.0.settle_remaps());
    drop(fake.unmap(&target, 0, 1));
}

/// An alias whose unmap the driver refused stays out of use until a later
/// call unmaps it, also one a run's unmap left unmapped when asking whether
/// it is mapped fails; the next copy gets another scratch address
/// (`StuckAliasIsNotHandedOut`).
#[test]
fn a_stuck_alias_is_not_handed_out() {
    let _serial = serial();
    let pool = Pool::new();
    let fake = pool.fake();
    let first = pool.0.acquire().unwrap().0;
    let second = pool.0.acquire().unwrap().0;
    let alias = pool.0.alias_for_copy(fake.share_page(&first).unwrap()).unwrap();
    let stuck = alias.slot();
    alias.give_back(None);
    fake.fail_unmaps.store(true, Ordering::SeqCst);
    assert!(pool.0.settle_remaps());
    fake.fail_unmaps.store(false, Ordering::SeqCst);
    assert_eq!(pool.0.stats().aliases, 1);
    let next = pool.0.alias_for_copy(fake.share_page(&second).unwrap()).unwrap();
    assert_ne!(next.slot(), stuck);
    next.give_back(None);
    // A call that runs work unmaps both.
    assert!(pool.0.settle_remaps());
    assert_eq!(pool.0.stats().aliases, 0);

    // A run that fails partway: the page it unmapped counts as unmapped
    // only where the driver says so.
    let a = pool.0.alias_for_copy(fake.share_page(&first).unwrap()).unwrap();
    let b = pool.0.alias_for_copy(fake.share_page(&second).unwrap()).unwrap();
    let a_slot = a.slot();
    assert_eq!(b.slot(), a_slot + 1);
    a.give_back(None);
    b.give_back(None);
    fake.fail_runs_partway.store(true, Ordering::SeqCst);
    fake.fail_access_queries.store(true, Ordering::SeqCst);
    assert!(pool.0.settle_remaps());
    fake.fail_runs_partway.store(false, Ordering::SeqCst);
    fake.fail_access_queries.store(false, Ordering::SeqCst);
    assert_eq!(pool.0.stats().aliases, 1);
    let next = pool.0.alias_for_copy(fake.share_page(&second).unwrap()).unwrap();
    assert_ne!(next.slot(), a_slot);
    next.give_back(None);
    assert!(pool.0.settle_remaps());
    assert_eq!(pool.0.stats().aliases, 0);
    pool.0.release(first);
    pool.0.release(second);
}

/// A run of aliases whose unmap failed partway frees every slot it did
/// unmap, and they serve again: the driver refuses to unmap those again
/// (`PartlyUnmappedRunFreesItsAliases`).
#[test]
fn a_partly_unmapped_run_frees_its_aliases() {
    let _serial = serial();
    let pool = Pool::new();
    let fake = pool.fake();
    let first = pool.0.acquire().unwrap().0;
    let second = pool.0.acquire().unwrap().0;
    let a = pool.0.alias_for_copy(fake.share_page(&first).unwrap()).unwrap();
    let b = pool.0.alias_for_copy(fake.share_page(&second).unwrap()).unwrap();
    let a_slot = a.slot();
    assert_eq!(b.slot(), a_slot + 1);
    a.give_back(None);
    b.give_back(None);
    fake.fail_runs_partway.store(true, Ordering::SeqCst);
    assert!(pool.0.settle_remaps());
    fake.fail_runs_partway.store(false, Ordering::SeqCst);
    assert_eq!(pool.0.stats().aliases, 0);
    let again = pool.0.alias_for_copy(fake.share_page(&first).unwrap()).unwrap();
    assert_eq!(again.slot(), a_slot);
    again.give_back(None);
    assert!(pool.0.settle_remaps());
    pool.0.release(first);
    pool.0.release(second);
}

/// A page that comes back to the pool while a stuck alias maps it goes back
/// only once the alias is unmapped, which release_free tries: one the
/// device got no access to, and one a copy-on-write short of scratch
/// addresses gave back unqueued, after the region and every other holder
/// let go of it. Until then it is not pooled: no region can take it
/// (`StuckAliasesKeepTheirPages`).
#[test]
fn stuck_aliases_keep_their_pages() {
    let _serial = serial();
    let pool = Pool::new();
    let fake = pool.fake();
    let _ = pool.0.release_free(usize::MAX);
    let pooled = StateLedger::process().totals().pooled_bytes;
    let page = pool.0.acquire().unwrap().0;
    fake.access_fault.set(0, 1);
    assert!(pool.0.alias_for_copy(fake.share_page(&page).unwrap()).is_none());
    fake.fail_unmaps.store(true, Ordering::SeqCst);
    assert!(pool.0.settle_remaps());
    fake.fail_unmaps.store(false, Ordering::SeqCst);
    let in_use = pool.0.stats().pages_in_use;
    pool.0.release(page);
    let stats = pool.0.stats();
    assert_eq!((stats.aliases, stats.held_sources, stats.pages_in_use), (1, 1, in_use));
    assert_eq!(StateLedger::process().totals().pooled_bytes, pooled);
    // Giving free pages back to the host tries the unmap again first.
    let _ = pool.0.release_free(0);
    let stats = pool.0.stats();
    assert_eq!((stats.aliases, stats.held_sources, stats.pages_in_use), (0, 0, in_use - 1));
    // The page was pooled once it came back, and is given back with the
    // rest.
    let _ = pool.0.release_free(usize::MAX);
    assert_eq!(StateLedger::process().totals().pooled_bytes, pooled);

    let park = pool.park();
    let pages = park_two_pages(&pool, &park);
    assert_eq!(pages.target.restore(&pages.plan, FAULT_ROWS), [true, true]);
    pages.target.settle_remaps().unwrap();
    // The first page gets its scratch address, the second none; the unmap
    // of the first is refused.
    fake.map_fault.set(1, 1);
    fake.fail_unmaps.store(true, Ordering::SeqCst);
    assert_eq!(
        pages.target.prepare_write(0, FAULT_ROWS, FAULT_ROWS),
        Err(RegionError::SettleFailed)
    );
    fake.map_fault.clear();
    fake.fail_unmaps.store(false, Ordering::SeqCst);
    let stats = pool.0.stats();
    assert_eq!((stats.aliases, stats.held_sources), (1, 0));
    drop(pages);
    let stats = pool.0.stats();
    assert_eq!((stats.aliases, stats.held_sources), (1, 1));
    RemapBarrier::hold();
    pool.0.unmap_done_aliases();
    RemapBarrier::release();
    let stats = pool.0.stats();
    assert_eq!((stats.aliases, stats.held_sources), (0, 0));
}

// gufo-org/gufo#1562: threads that share the pool (`region_fault_test.cpp`).

/// Page `p` of a one-segment `region` filled with the pattern of its words.
fn fill_page(region: &Region<Fake>, p: usize, salt: u32) {
    region.range().unwrap().write_words(p * PAGE_BYTES, &pattern(0, p * WORDS, WORDS, salt));
}

fn page_matches(region: &Region<Fake>, p: usize, salt: u32) -> bool {
    region.range().unwrap().read_words(p * PAGE_BYTES, WORDS) == pattern(0, p * WORDS, WORDS, salt)
}

/// A range of one page, mapped and accessible, as a copy or clear target
/// outside any region (Gufo's `hipMalloc`'d page); unmap it at the end.
fn target_page(fake: &Fake) -> Arc<FakeRange> {
    let target = Arc::new(fake.reserve(1).unwrap());
    assert!(fake.map(&target, 0, fake.create_page().unwrap()).is_ok());
    assert!(fake.set_access(&target, 0, 1));
    target
}

/// `count` handles of `page`, for one request of scratch addresses.
fn handles(fake: &Fake, page: &FakePage, count: usize) -> Vec<FakePage> {
    (0..count).map(|_| fake.share_page(page).unwrap()).collect()
}

fn clear_sync(fake: &Fake) {
    *fake.sync_blocked.lock().unwrap() = None;
    fake.sync_entered.store(false, Ordering::SeqCst);
    fake.sync_release.store(false, Ordering::SeqCst);
}

/// The next `fix_pages` on this thread is held up until `sync_release`.
fn block_my_sync(fake: &Fake) {
    *fake.sync_blocked.lock().unwrap() = Some(std::thread::current().id());
}

/// Until one `aliases_for_copy` call waits for other threads' aliases, past
/// its first settle (`WaitForAliasWait`).
fn wait_for_alias_wait(pool: &PagePool<Fake>) {
    let end = Instant::now() + Duration::from_secs(5);
    while pool.stats().alias_waits == 0 && Instant::now() < end {
        std::thread::yield_now();
    }
    assert_eq!(pool.stats().alias_waits, 1);
}

/// Two parked pages of `source` filled with `salt`, restored into the
/// target by mapping.
fn restored_two_pages(pool: &Pool, park: &PagePark<Fake>, salt: u32) -> Parked {
    let pages = park_two_pages(pool, park);
    fill_rows(&pages._source, 0, FAULT_ROWS, salt);
    assert_eq!(pages.target.restore(&pages.plan, FAULT_ROWS), [true, true]);
    pages.target.settle_remaps().unwrap();
    pages
}

/// A rewrite queues its copies only once the device may reach the pages
/// they fill: a settle another thread runs before the access change finds
/// none of them, and they run in the rewrite's own call
/// (`ReplaceQueuesAfterAccess`).
#[test]
fn a_replacement_queues_after_its_access_change() {
    let _serial = serial();
    let pool = Pool::new();
    let park = pool.park();
    let pages = restored_two_pages(&pool, &park, 0x6b);
    let fixups_at_access = Arc::new(AtomicUsize::new(usize::MAX));
    let settled_at_access = Arc::new(AtomicBool::new(false));
    let hook = {
        let pool = pool.0.clone();
        let (fixups, settled) = (fixups_at_access.clone(), settled_at_access.clone());
        move || {
            fixups.store(pool.stats().fixups, Ordering::SeqCst);
            let other = std::thread::spawn(move || pool.settle_remaps()).join().unwrap();
            settled.store(other, Ordering::SeqCst);
        }
    };
    *pool.fake().access_hook.lock().unwrap() = Some((pages.target.address(), Box::new(hook)));
    // Both pages keep their rows: one run of copies.
    let prepared = pages.target.prepare_write(0, FAULT_ROWS, FAULT_ROWS);
    assert!(pool.fake().access_hook.lock().unwrap().is_none());
    assert_eq!(fixups_at_access.load(Ordering::SeqCst), 0);
    assert!(settled_at_access.load(Ordering::SeqCst));
    prepared.unwrap();
    assert_eq!(pool.0.stats().fixups, 2);
    pages.target.settle_remaps().unwrap();
    assert_eq!(pages.target.shared_pages(), 0);
    assert!(rows_match(&pages.target, 0, FAULT_ROWS, 0x6b));
}

/// While one thread's settle waits for the copies it runs, another thread's
/// call waits for it only when it may run work of its own: a thread with
/// none queued returns at once, and the thread that queued the copies
/// returns only after they ran (`SettleWaitsOnlyForOwnWork`).
#[test]
fn a_settle_waits_only_for_its_own_work() {
    let _serial = serial();
    let pool = Pool::new();
    let park = pool.park();
    let fake = pool.fake();
    let pages = restored_two_pages(&pool, &park, 0x2d);
    pages.target.prepare_write(0, FAULT_ROWS, FAULT_ROWS).unwrap();
    clear_sync(fake);
    let idle_done = AtomicBool::new(false);
    let (idle_returned, released) = std::thread::scope(|scope| {
        let settler = scope.spawn(|| {
            block_my_sync(fake);
            assert!(pool.0.settle_remaps());
        });
        wait_for(&fake.sync_entered, Duration::from_secs(5));
        assert!(fake.sync_entered.load(Ordering::SeqCst));
        let idle = scope.spawn(|| {
            assert!(pool.0.settle_remaps());
            idle_done.store(true, Ordering::SeqCst);
        });
        wait_for(&idle_done, Duration::from_secs(2));
        let idle_returned = idle_done.load(Ordering::SeqCst);
        let releaser = scope.spawn(|| {
            std::thread::sleep(Duration::from_millis(20));
            fake.sync_release.store(true, Ordering::SeqCst);
        });
        pages.target.settle_remaps().unwrap();
        let released = fake.sync_release.load(Ordering::SeqCst);
        fake.sync_release.store(true, Ordering::SeqCst);
        releaser.join().unwrap();
        idle.join().unwrap();
        settler.join().unwrap();
        (idle_returned, released)
    });
    assert!(idle_returned && released);
    assert_eq!(pool.0.stats().fixups, 0);
    assert!(rows_match(&pages.target, 0, FAULT_ROWS, 0x2d));
}

/// A region that unmaps a page while another thread's settle waits for the
/// copy it launched into it waits for that copy before the unmap. The
/// settle lets go of the dropped copy without queueing it again
/// (`TrimAfterLaunchWaitsForTheCopy`). Here the trimming thread itself is
/// held up until the copies end, so another thread lets them end.
#[test]
fn a_trim_after_the_launch_waits_for_the_copy() {
    let _serial = serial();
    let pool = Pool::new();
    let park = pool.park();
    let fake = pool.fake();
    let pages = restored_two_pages(&pool, &park, 0x37);
    pages.target.prepare_write(0, FAULT_ROWS, FAULT_ROWS).unwrap();
    assert_eq!(pool.0.stats().fixups, 2);
    clear_sync(fake);
    fake.calls.lock().unwrap().clear();
    std::thread::scope(|scope| {
        let settler = scope.spawn(|| {
            block_my_sync(fake);
            assert!(pool.0.settle_remaps());
        });
        // Both copies launched: the settle waits for them.
        wait_for(&fake.sync_entered, Duration::from_secs(5));
        assert!(fake.sync_entered.load(Ordering::SeqCst));
        fake.calls_of.store(pages.target.address(), Ordering::SeqCst);
        let releaser = scope.spawn(|| {
            std::thread::sleep(Duration::from_millis(20));
            fake.sync_release.store(true, Ordering::SeqCst);
        });
        pages.target.trim_to(FAULT_ROWS_PER_PAGE);
        fake.calls_of.store(0, Ordering::SeqCst);
        fake.sync_release.store(true, Ordering::SeqCst);
        releaser.join().unwrap();
        settler.join().unwrap();
    });
    let calls = fake.calls.lock().unwrap().clone();
    let (copied, unmapped) = (calls.find('c'), calls.find('u'));
    assert!(copied.is_some() && unmapped.is_some() && copied < unmapped, "{calls}");
    let stats = pool.0.stats();
    assert_eq!((stats.fixups, stats.aliases), (0, 0));
    pages.target.settle_remaps().unwrap();
    assert!(rows_match(&pages.target, 0, FAULT_ROWS_PER_PAGE, 0x37));
}

/// A stuck scratch address shortens copy runs instead of failing them: a
/// write that copies 64 pages runs as 63 and 1 at once. Asking for more
/// scratch addresses than are not stuck gets those at once, without the
/// wait for other threads' (`StuckAliasShortensCopyRuns`).
#[test]
fn a_stuck_alias_shortens_copy_runs() {
    let _serial = serial();
    let pool = Pool::new();
    let park = pool.park();
    let fake = pool.fake();
    assert_eq!(pool.0.stats().aliases, 0);
    let pages = PagePool::<Fake>::SCRATCH_PAGES;
    let rows = pages * FAULT_ROWS_PER_PAGE;
    let source = pool.region(RegionShape::new(FAULT_ROW_BYTES, rows));
    let target = pool.region(RegionShape::new(FAULT_ROW_BYTES, rows));
    source.ensure(rows).unwrap();
    // A few pages hold words; the fake keeps the others unallocated.
    let filled = [0, pages - 2, pages - 1];
    for p in filled {
        fill_page(&source, p, 0x4e);
    }
    let parked: Vec<_> = (0..pages)
        .map(|p| park.park(&source.share(p, (p + 1) * PAGE_BYTES).unwrap()).unwrap())
        .collect();
    let plan: Vec<_> = parked.iter().map(|parked| Some(parked.page().clone())).collect();
    let _ = target.restore(&plan, rows);
    target.settle_remaps().unwrap();
    assert_eq!(target.shared_pages(), pages);
    let page = pool.0.acquire().unwrap().0;
    pool.0.alias_for_copy(fake.share_page(&page).unwrap()).unwrap().give_back(None);
    fake.fail_unmaps.store(true, Ordering::SeqCst);
    assert!(pool.0.settle_remaps());
    fake.fail_unmaps.store(false, Ordering::SeqCst);
    assert_eq!(pool.0.stats().aliases, 1);
    assert_eq!(pool.0.copy_run_limit(), pages - 1);
    let start = Instant::now();
    let got = pool.0.aliases_for_copy(handles(fake, &page, pages), None);
    assert_eq!(got.len(), pages - 1);
    assert!(start.elapsed() < PagePool::<Fake>::ALIAS_WAIT / 2);
    drop(got);
    let fixed = fake.fixed.load(Ordering::SeqCst);
    let start = Instant::now();
    target.prepare_write(0, rows, rows).unwrap();
    assert!(start.elapsed() < PagePool::<Fake>::ALIAS_WAIT / 2);
    target.settle_remaps().unwrap();
    assert_eq!(target.shared_pages(), 0);
    assert_eq!(fake.fixed.load(Ordering::SeqCst), fixed + pages);
    assert!(filled.iter().all(|&p| page_matches(&target, p, 0x4e)));
    assert!(zero(&target, PAGE_BYTES, WORDS));
    // A call that ran work unmapped the stuck one too.
    assert_eq!(pool.0.stats().aliases, 0);
    pool.0.release(page);
}

/// 128 pages of a source in the park, a few of them filled with `salt`, and
/// a target whose rows all share them, as after a restore (`ParkedRows`).
struct ManyParked {
    _source: Arc<Region<Fake>>,
    target: Arc<Region<Fake>>,
    _parked: Vec<Arc<ParkedPage<Fake>>>,
}

const MANY_PAGES: usize = 2 * PagePool::<Fake>::SCRATCH_PAGES;
const MANY_ROWS: usize = MANY_PAGES * FAULT_ROWS_PER_PAGE;
const MANY_FILLED: [usize; 4] = [0, 63, 64, MANY_PAGES - 1];

fn park_many(pool: &Pool, park: &PagePark<Fake>, salt: u32) -> ManyParked {
    let source = pool.region(RegionShape::new(FAULT_ROW_BYTES, MANY_ROWS));
    let target = pool.region(RegionShape::new(FAULT_ROW_BYTES, MANY_ROWS));
    source.ensure(MANY_ROWS).unwrap();
    for p in MANY_FILLED {
        fill_page(&source, p, salt);
    }
    let parked: Vec<_> = (0..MANY_PAGES)
        .map(|p| park.park(&source.share(p, (p + 1) * PAGE_BYTES).unwrap()).unwrap())
        .collect();
    let plan: Vec<_> = parked.iter().map(|parked| Some(parked.page().clone())).collect();
    let _ = target.restore(&plan, MANY_ROWS);
    target.settle_remaps().unwrap();
    assert_eq!(target.shared_pages(), MANY_PAGES);
    ManyParked { _source: source, target, _parked: parked }
}

fn many_match(parked: &ManyParked, salt: u32) -> bool {
    MANY_FILLED.iter().all(|&p| page_matches(&parked.target, p, salt))
        && zero(&parked.target, PAGE_BYTES, WORDS)
}

/// A scratch address whose unmap the driver refuses within a write, in the
/// settle that frees the aliases for its next run, shortens that run
/// instead of failing it: a write that copies 128 pages runs as 64, 63 and
/// 1, at once (`StuckWithinWriteShortensTheRun`).
#[test]
fn a_stuck_alias_within_a_write_shortens_the_run() {
    let _serial = serial();
    let pool = Pool::new();
    let park = pool.park();
    let fake = pool.fake();
    assert_eq!(pool.0.stats().aliases, 0);
    let parked = park_many(&pool, &park, 0x5a);
    // The first scratch address: the write's first run takes it too.
    let page = pool.0.acquire().unwrap().0;
    let alias = pool.0.alias_for_copy(fake.share_page(&page).unwrap()).unwrap();
    let first = alias.address();
    alias.give_back(None);
    assert!(pool.0.settle_remaps());
    assert_eq!(pool.0.stats().aliases, 0);
    pool.0.release(page);
    fake.stuck_unmap_at.store(first, Ordering::SeqCst);
    let fixed = fake.fixed.load(Ordering::SeqCst);
    let start = Instant::now();
    let prepared = parked.target.prepare_write(0, MANY_ROWS, MANY_ROWS);
    let took = start.elapsed();
    let limit = pool.0.copy_run_limit();
    fake.stuck_unmap_at.store(0, Ordering::SeqCst);
    prepared.unwrap();
    assert!(took < PagePool::<Fake>::ALIAS_WAIT / 2);
    assert_eq!(limit, PagePool::<Fake>::SCRATCH_PAGES - 1);
    parked.target.settle_remaps().unwrap();
    assert_eq!(parked.target.shared_pages(), 0);
    assert_eq!(fake.fixed.load(Ordering::SeqCst), fixed + MANY_PAGES);
    assert!(many_match(&parked, 0x5a));
    // A call that ran work unmapped the stuck one too.
    assert_eq!(pool.0.stats().aliases, 0);
}

/// Scratch addresses another thread still holds once the wait for them ran
/// out leave a request those free: a copy run goes on shorter instead of
/// failing (`TakesFreeAliasesAfterTheWait`).
#[test]
fn free_aliases_are_taken_after_the_wait() {
    let _serial = serial();
    let pool = Pool::new();
    let fake = pool.fake();
    assert!(pool.0.settle_remaps());
    assert_eq!(pool.0.stats().aliases, 0);
    let page = pool.0.acquire().unwrap().0;
    let held = std::thread::scope(|scope| {
        scope.spawn(|| pool.0.aliases_for_copy(handles(fake, &page, 2), None)).join().unwrap()
    });
    assert_eq!(held.len(), 2);
    let start = Instant::now();
    let got = pool.0.aliases_for_copy(handles(fake, &page, PagePool::<Fake>::SCRATCH_PAGES), None);
    let took = start.elapsed();
    assert_eq!(got.len(), PagePool::<Fake>::SCRATCH_PAGES - 2);
    assert!(took >= PagePool::<Fake>::ALIAS_WAIT);
    drop(got);
    drop(held);
    assert!(pool.0.settle_remaps());
    assert_eq!(pool.0.stats().aliases, 0);
    pool.0.release(page);
}

/// The wait for other threads' scratch addresses leaves out the settles
/// that free them: a request that first waits longer than
/// [`PagePool::ALIAS_WAIT`] for another thread's settle still waits for the
/// address a third thread gives back after it (`AliasWaitLeavesOutSettles`).
#[test]
fn the_alias_wait_leaves_out_settles() {
    let _serial = serial();
    let pool = Pool::new();
    let fake = pool.fake();
    assert!(pool.0.settle_remaps());
    assert_eq!(pool.0.stats().aliases, 0);
    let page = pool.0.acquire().unwrap().0;
    let held = pool.0.alias_for_copy(fake.share_page(&page).unwrap()).unwrap();
    let target = target_page(fake);
    clear_sync(fake);
    let got = std::thread::scope(|scope| {
        let settler = scope.spawn(|| {
            pool.0.queue_clear(&target, 0);
            block_my_sync(fake);
            assert!(pool.0.settle_remaps());
        });
        wait_for(&fake.sync_entered, Duration::from_secs(5));
        assert!(fake.sync_entered.load(Ordering::SeqCst));
        let asker = scope.spawn(|| {
            pool.0
                .aliases_for_copy(handles(fake, &page, PagePool::<Fake>::SCRATCH_PAGES), None)
                .len()
        });
        std::thread::sleep(PagePool::<Fake>::ALIAS_WAIT + Duration::from_millis(50));
        fake.sync_release.store(true, Ordering::SeqCst);
        settler.join().unwrap();
        std::thread::sleep(Duration::from_millis(100));
        held.give_back(None);
        asker.join().unwrap()
    });
    assert_eq!(got, PagePool::<Fake>::SCRATCH_PAGES);
    assert!(pool.0.settle_remaps());
    assert_eq!((pool.0.stats().aliases, pool.0.stats().fixups), (0, 0));
    drop(fake.unmap(&target, 0, 1));
    pool.0.release(page);
}

/// The wait for scratch addresses ends also while another thread keeps
/// queueing copies with one more held: the settles after the first count
/// against it, and the call takes the addresses free then. The other
/// thread leaves half of them free, as it would by not asking for addresses
/// at all: one thread per process asks, and a second one that took the
/// last free ones just before the wait ran out would leave this call none
/// (`AliasWaitEndsUnderSteadyQueueing`).
#[test]
fn the_alias_wait_ends_under_steady_queueing() {
    let _serial = serial();
    let pool = Pool::new();
    let fake = pool.fake();
    assert!(pool.0.settle_remaps());
    assert_eq!(pool.0.stats().aliases, 0);
    let page = pool.0.acquire().unwrap().0;
    let target = target_page(fake);
    let stop = AtomicBool::new(false);
    let holding = AtomicBool::new(false);
    let (got, took) = std::thread::scope(|scope| {
        let queuer = scope.spawn(|| {
            let mut held = pool.0.alias_for_copy(fake.share_page(&page).unwrap()).unwrap();
            holding.store(true, Ordering::SeqCst);
            let end = Instant::now() + Duration::from_secs(2);
            while !stop.load(Ordering::SeqCst) && Instant::now() < end {
                if pool.0.stats().aliases >= PagePool::<Fake>::SCRATCH_PAGES / 2 {
                    std::thread::yield_now();
                    continue;
                }
                let Some(next) = pool.0.alias_for_copy(fake.share_page(&page).unwrap()) else {
                    continue;
                };
                pool.0.queue_copy(&target, 0, std::mem::replace(&mut held, next), None);
            }
            drop(held);
            assert!(pool.0.settle_remaps());
        });
        wait_for(&holding, Duration::from_secs(5));
        assert!(holding.load(Ordering::SeqCst));
        let start = Instant::now();
        let got =
            pool.0.aliases_for_copy(handles(fake, &page, PagePool::<Fake>::SCRATCH_PAGES), None);
        let took = start.elapsed();
        stop.store(true, Ordering::SeqCst);
        queuer.join().unwrap();
        (got.len(), took)
    });
    assert!(got > 0 && took < 4 * PagePool::<Fake>::ALIAS_WAIT, "{got} after {took:?}");
    assert!(pool.0.settle_remaps());
    assert_eq!((pool.0.stats().aliases, pool.0.stats().fixups), (0, 0));
    drop(fake.unmap(&target, 0, 1));
    pool.0.release(page);
}

/// A later settle of a request for scratch addresses waits for another
/// thread's settle only while the request's wait lasts: with that settle
/// held up in its stream wait, the request takes the 63 addresses free once
/// the wait ran out instead of waiting for the settle to end
/// (`LaterSettleWaitsOnlyWhileTheWaitLasts`).
#[test]
fn a_later_settle_waits_only_while_the_wait_lasts() {
    let _serial = serial();
    let pool = Pool::new();
    let fake = pool.fake();
    assert!(pool.0.settle_remaps());
    assert_eq!(pool.0.stats().aliases, 0);
    let page = pool.0.acquire().unwrap().0;
    let held = pool.0.alias_for_copy(fake.share_page(&page).unwrap()).unwrap();
    let target = target_page(fake);
    let asked = AtomicBool::new(false);
    let (before_release, got) = std::thread::scope(|scope| {
        let asker = scope.spawn(|| {
            let got = pool
                .0
                .aliases_for_copy(handles(fake, &page, PagePool::<Fake>::SCRATCH_PAGES), None)
                .len();
            asked.store(true, Ordering::SeqCst);
            got
        });
        // Past its first settle, the request waits for the held alias.
        wait_for_alias_wait(&pool.0);
        // Then another thread's settle, held up in its stream wait.
        clear_sync(fake);
        let settler = scope.spawn(|| {
            pool.0.queue_clear(&target, 0);
            block_my_sync(fake);
            assert!(pool.0.settle_remaps());
        });
        wait_for(&fake.sync_entered, Duration::from_secs(5));
        assert!(fake.sync_entered.load(Ordering::SeqCst));
        // Wakes the request for a settle that would wait for that one.
        held.give_back(None);
        wait_for(&asked, Duration::from_secs(2));
        let before_release = asked.load(Ordering::SeqCst);
        fake.sync_release.store(true, Ordering::SeqCst);
        settler.join().unwrap();
        (before_release, asker.join().unwrap())
    });
    assert!(before_release);
    assert_eq!(got, PagePool::<Fake>::SCRATCH_PAGES - 1);
    assert!(pool.0.settle_remaps());
    assert_eq!((pool.0.stats().aliases, pool.0.stats().fixups), (0, 0));
    drop(fake.unmap(&target, 0, 1));
    pool.0.release(page);
}

/// With no scratch address free, a later settle of a request waits for
/// another thread's settle to the end, however long: giving up would leave
/// nothing to take, and the aliases that settle frees serve the request
/// (`LaterSettleWaitsWhenNoneIsFree`).
#[test]
fn a_later_settle_waits_when_none_is_free() {
    let _serial = serial();
    let pool = Pool::new();
    let fake = pool.fake();
    assert!(pool.0.settle_remaps());
    assert_eq!(pool.0.stats().aliases, 0);
    let page = pool.0.acquire().unwrap().0;
    let mut held =
        pool.0.aliases_for_copy(handles(fake, &page, PagePool::<Fake>::SCRATCH_PAGES), None);
    assert_eq!(held.len(), PagePool::<Fake>::SCRATCH_PAGES);
    let target = target_page(fake);
    const WANTED: usize = 4;
    let asked = AtomicBool::new(false);
    let (before_release, got) = std::thread::scope(|scope| {
        let asker = scope.spawn(|| {
            let got = pool.0.aliases_for_copy(handles(fake, &page, WANTED), None).len();
            asked.store(true, Ordering::SeqCst);
            got
        });
        wait_for_alias_wait(&pool.0);
        // Another thread's settle, held up in its stream wait with a clear
        // of its own, before this thread queues the copies that read every
        // alias.
        clear_sync(fake);
        let settler = scope.spawn(|| {
            pool.0.queue_clear(&target, 0);
            block_my_sync(fake);
            assert!(pool.0.settle_remaps());
        });
        wait_for(&fake.sync_entered, Duration::from_secs(5));
        assert!(fake.sync_entered.load(Ordering::SeqCst));
        for source in held.drain(..) {
            pool.0.queue_copy(&target, 0, source, None);
        }
        // Longer than the request's whole wait.
        wait_for(&asked, PagePool::<Fake>::ALIAS_WAIT * 3 / 2);
        let before_release = asked.load(Ordering::SeqCst);
        fake.sync_release.store(true, Ordering::SeqCst);
        settler.join().unwrap();
        (before_release, asker.join().unwrap())
    });
    assert!(!before_release);
    assert_eq!(got, WANTED);
    assert!(pool.0.settle_remaps());
    assert_eq!((pool.0.stats().aliases, pool.0.stats().fixups), (0, 0));
    drop(fake.unmap(&target, 0, 1));
    pool.0.release(page);
}

/// A write waits for scratch addresses other threads hold once, not once
/// per run: with one held throughout, a write that copies 128 pages waits
/// [`PagePool::ALIAS_WAIT`] in all and runs as 63, 63 and 2
/// (`WriteSharesTheAliasWait`).
#[test]
fn a_write_shares_the_alias_wait() {
    let _serial = serial();
    let pool = Pool::new();
    let park = pool.park();
    let fake = pool.fake();
    assert_eq!(pool.0.stats().aliases, 0);
    let parked = park_many(&pool, &park, 0x29);
    let page = pool.0.acquire().unwrap().0;
    let held = std::thread::scope(|scope| {
        scope.spawn(|| pool.0.alias_for_copy(fake.share_page(&page).unwrap())).join().unwrap()
    });
    assert!(held.is_some());
    let fixed = fake.fixed.load(Ordering::SeqCst);
    let start = Instant::now();
    let prepared = parked.target.prepare_write(0, MANY_ROWS, MANY_ROWS);
    let took = start.elapsed();
    drop(held);
    prepared.unwrap();
    let wait = PagePool::<Fake>::ALIAS_WAIT;
    assert!(took >= wait && took < wait + wait / 2, "{took:?}");
    parked.target.settle_remaps().unwrap();
    assert_eq!(parked.target.shared_pages(), 0);
    assert_eq!(fake.fixed.load(Ordering::SeqCst), fixed + MANY_PAGES);
    assert!(many_match(&parked, 0x29));
    assert!(pool.0.settle_remaps());
    assert_eq!(pool.0.stats().aliases, 0);
    pool.0.release(page);
}

/// A call within a map or a write runs none of the queued work, and the
/// barrier only while a remap is pending: another thread's clear waits for
/// that thread's settle_remaps (`SettleBarrierLeavesQueuedWork`).
#[test]
fn a_settle_barrier_leaves_queued_work() {
    let _serial = serial();
    let pool = Pool::new();
    let fake = pool.fake();
    let target = target_page(fake);
    target.write_words(0, &[0x11; WORDS]);
    assert!(pool.0.settle_remaps());
    assert!(!RemapBarrier::pending());
    pool.0.queue_clear(&target, 0);
    let settles = RemapBarrier::stats().settles;
    let other = || std::thread::scope(|scope| scope.spawn(|| pool.0.settle_barrier()).join());
    assert!(other().unwrap());
    assert_eq!(pool.0.stats().fixups, 1);
    assert_eq!(RemapBarrier::stats().settles, settles);
    RemapBarrier::note_remap();
    assert!(other().unwrap());
    assert!(!RemapBarrier::pending());
    assert_eq!(pool.0.stats().fixups, 1);
    assert_eq!(RemapBarrier::stats().settles, settles + 1);
    assert!(pool.0.settle_remaps());
    assert_eq!(pool.0.stats().fixups, 0);
    assert!(target.read_words(0, WORDS).iter().all(|&word| word == 0));
    drop(fake.unmap(&target, 0, 1));
}

/// A page that two given-back aliases map comes back only once both are
/// unmapped: the first one's unmap hands it to the second, whose unmap the
/// driver refused (`PageWaitsForEveryAlias`).
#[test]
fn a_page_waits_for_every_alias() {
    let _serial = serial();
    let pool = Pool::new();
    let fake = pool.fake();
    let stats = pool.0.stats();
    assert_eq!((stats.aliases, stats.held_sources), (0, 0));
    // As in stuck_aliases_keep_their_pages: only the page below changes the
    // pooled bytes.
    let _ = pool.0.release_free(usize::MAX);
    let pooled = StateLedger::process().totals().pooled_bytes;
    let page = pool.0.acquire().unwrap().0;
    let both = pool.0.aliases_for_copy(handles(fake, &page, 2), None);
    assert_eq!(both.len(), 2);
    fake.stuck_unmap_at.store(both[1].address(), Ordering::SeqCst);
    drop(both);
    let in_use = pool.0.stats().pages_in_use;
    pool.0.release(page);
    let stats = pool.0.stats();
    assert_eq!((stats.aliases, stats.held_sources, stats.pages_in_use), (2, 1, in_use));
    let unmap_done_aliases = || {
        RemapBarrier::hold();
        pool.0.unmap_done_aliases();
        RemapBarrier::release();
    };
    unmap_done_aliases();
    let stats = pool.0.stats();
    assert_eq!((stats.aliases, stats.held_sources, stats.pages_in_use), (1, 1, in_use));
    assert_eq!(StateLedger::process().totals().pooled_bytes, pooled);
    fake.stuck_unmap_at.store(0, Ordering::SeqCst);
    unmap_done_aliases();
    let stats = pool.0.stats();
    assert_eq!((stats.aliases, stats.held_sources, stats.pages_in_use), (0, 0, in_use - 1));
    let _ = pool.0.release_free(usize::MAX);
    assert_eq!(StateLedger::process().totals().pooled_bytes, pooled);
}
