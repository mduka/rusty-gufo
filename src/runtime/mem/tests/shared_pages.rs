//! Shared state pages on a host fake of the device backend whose pages hold
//! words (Gufo's `tests/mem/region_test.cpp` at gufo-org/gufo#1429:
//! SharedPages, SharedSegments, SharedCopiesSurviveFailedBarrier,
//! UnmapWaitsForSettlingCopies, DroppedCopyAfterDirectBarrier,
//! UnqueuedAliasStaysMapped, FullScratch), plus the park, the restore plan
//! and the cache's view of the park ([`ParkedRows`]), and the failure paths
//! of gufo-org/gufo#1531's `tests/mem/region_fault_test.cpp` with failing
//! maps, access changes, unmaps and clears. The fake cannot model a stale
//! translation: the GPU versions in gufo-hip's `tests/state_region.rs` read
//! through kernels.

#![allow(clippy::unwrap_used)]

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use gufo_mem::{
    PAGE_BYTES, PageFixup, PagePark, PagePool, ParkedPage, ParkedRows, Region, RegionError,
    RegionShape, RemapBarrier, RestorePlan, SharedPage, SharedRows, StateBackend, StateLedger,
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
            PagePool::new(Arc::new(Fake::default()), Box::new(|_| false), Box::new(|| 0), 0)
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

/// The flush of `trim_during_failed_settle`: its first call on the settling
/// thread lets the other thread trim and waits for the trim to end, for
/// `TRIM_WINDOW_MS` at most, and notes whether it did. Every call fails.
static FLUSH_ENTERED: AtomicBool = AtomicBool::new(false);
static TRIM_STARTED: AtomicBool = AtomicBool::new(false);
static TRIM_DONE: AtomicBool = AtomicBool::new(false);
static TRIM_SEEN: AtomicBool = AtomicBool::new(false);
static TRIM_WINDOW_MS: AtomicUsize = AtomicUsize::new(0);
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
        wait_for(&TRIM_DONE, Duration::from_millis(TRIM_WINDOW_MS.load(Ordering::SeqCst) as u64));
        TRIM_SEEN.store(TRIM_DONE.load(Ordering::SeqCst), Ordering::SeqCst);
    }
    false
}

/// a's settle takes b's copy into its page 1, and its flush fails while
/// another thread trims b to `rows`. Returns whether the trim ended while
/// a's call ran.
fn trim_during_failed_settle(pair: &Pair, rows: usize, window: Duration) -> bool {
    for flag in [&FLUSH_ENTERED, &TRIM_STARTED, &TRIM_DONE, &TRIM_SEEN] {
        flag.store(false, Ordering::SeqCst);
    }
    TRIM_WINDOW_MS.store(window.as_millis() as usize, Ordering::SeqCst);
    *SETTLING.lock().unwrap_or_else(PoisonError::into_inner) = Some(std::thread::current().id());
    RemapBarrier::set_translation_flush(Some(flush_after_trim));
    let b = pair.b.clone();
    let trimmer = std::thread::spawn(move || {
        wait_for(&FLUSH_ENTERED, Duration::from_secs(5));
        TRIM_STARTED.store(true, Ordering::SeqCst);
        b.trim_to(rows);
        TRIM_DONE.store(true, Ordering::SeqCst);
    });
    assert_eq!(pair.a.settle_remaps(), Err(RegionError::SettleFailed));
    trimmer.join().unwrap();
    RemapBarrier::set_translation_flush(None);
    assert!(FLUSH_ENTERED.load(Ordering::SeqCst));
    assert_eq!(pair.b.backed_rows(), rows);
    TRIM_SEEN.load(Ordering::SeqCst)
}

/// A region that unmaps a page while another thread's settle holds the copy
/// queued into it waits for that call, and drops the copy its failed
/// barrier queued again: no later barrier copies into an address that lost
/// its page. A page that no running copy targets is unmapped at once
/// (`UnmapWaitsForSettlingCopies`).
#[test]
fn unmap_waits_for_settling_copies() {
    let _serial = serial();
    let pool = Pool::new();
    let park = pool.park();
    {
        // Trims pages 1 and 2: the trim cannot end before a's call, which
        // waits 100 ms for it.
        let pair = rewound(&pool, &park, 0xcc);
        assert_eq!(pool.0.stats().fixups, 1);
        assert!(!trim_during_failed_settle(&pair, PAIR_ROWS_PER_PAGE, Duration::from_millis(100)));
        assert_eq!(pool.0.stats().fixups, 0);
        pair.a.settle_remaps().unwrap();
        assert!(rows_match(&pair.b, 0, PAIR_ROWS_PER_PAGE, 0xcc));
        assert!(rows_match(&pair.a, 0, PAIR_ROWS, 0xcc));
    }
    // Trims page 2 alone: the trim ends while a's call waits for it, and
    // the copy into page 1 runs at the next barrier.
    let pair = rewound(&pool, &park, 0xdd);
    assert!(trim_during_failed_settle(&pair, 2 * PAIR_ROWS_PER_PAGE, Duration::from_secs(5)));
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
    pool.0.return_alias(alias, Some(pair.parked[0].page().clone()));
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
    // One given back with no page to hold counts the same.
    let alias = pool.0.alias_for_copy(pair.parked[0].page().handle().unwrap()).unwrap();
    pool.0.return_alias(alias, None);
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
    pool.0.return_alias(alias, Some(pair.parked[0].page().clone()));
    pair.a.settle_remaps().unwrap();
    let stats = pool.0.stats();
    assert_eq!((stats.aliases, stats.held_sources), (0, 0));
}

/// A rewind that finds every scratch alias held fails, and takes none for
/// good. Once one comes back, the rewind's retry after its settle takes it
/// (`FullScratch`).
#[test]
fn a_full_scratch_fails_the_rewind() {
    let _serial = serial();
    let pool = Pool::new();
    let park = pool.park();
    let pair = restored(&pool, &park, 0xf3);
    let page = pair.parked[0].page().clone();
    let mut held: Vec<usize> = (0..PagePool::<Fake>::SCRATCH_PAGES)
        .map(|_| pool.0.alias_for_copy(page.handle().unwrap()).unwrap())
        .collect();
    assert_eq!(rewind(&pair), Err(RegionError::SettleFailed));
    assert_eq!(pool.0.stats().aliases, PagePool::<Fake>::SCRATCH_PAGES);
    pool.0.return_alias(held.pop().unwrap(), None);
    rewind(&pair).unwrap();
    for alias in held {
        pool.0.return_alias(alias, None);
    }
    pair.b.settle_remaps().unwrap();
    assert!(kept_rows_match(&pair, 0xf3));
    assert_eq!(pool.0.stats().aliases, 0);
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
    pool.0.return_alias(alias, None);
    fake.fail_unmaps.store(true, Ordering::SeqCst);
    assert!(pool.0.settle_remaps());
    fake.fail_unmaps.store(false, Ordering::SeqCst);
    assert_eq!(pool.0.stats().aliases, 1);
    let next = pool.0.alias_for_copy(fake.share_page(&second).unwrap()).unwrap();
    assert_ne!(next, alias);
    pool.0.return_alias(next, None);
    // A call that runs work unmaps both.
    assert!(pool.0.settle_remaps());
    assert_eq!(pool.0.stats().aliases, 0);

    // A run that fails partway: the page it unmapped counts as unmapped
    // only where the driver says so.
    let a = pool.0.alias_for_copy(fake.share_page(&first).unwrap()).unwrap();
    let b = pool.0.alias_for_copy(fake.share_page(&second).unwrap()).unwrap();
    assert_eq!(b, a + 1);
    pool.0.return_alias(a, None);
    pool.0.return_alias(b, None);
    fake.fail_runs_partway.store(true, Ordering::SeqCst);
    fake.fail_access_queries.store(true, Ordering::SeqCst);
    assert!(pool.0.settle_remaps());
    fake.fail_runs_partway.store(false, Ordering::SeqCst);
    fake.fail_access_queries.store(false, Ordering::SeqCst);
    assert_eq!(pool.0.stats().aliases, 1);
    let next = pool.0.alias_for_copy(fake.share_page(&second).unwrap()).unwrap();
    assert_ne!(next, a);
    pool.0.return_alias(next, None);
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
    assert_eq!(b, a + 1);
    pool.0.return_alias(a, None);
    pool.0.return_alias(b, None);
    fake.fail_runs_partway.store(true, Ordering::SeqCst);
    assert!(pool.0.settle_remaps());
    fake.fail_runs_partway.store(false, Ordering::SeqCst);
    assert_eq!(pool.0.stats().aliases, 0);
    let again = pool.0.alias_for_copy(fake.share_page(&first).unwrap());
    assert_eq!(again, Some(a));
    pool.0.return_alias(a, None);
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
    // The first page gets its scratch address, the second none in either
    // attempt; the unmap of the first is refused.
    fake.map_fault.set(1, 2);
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
