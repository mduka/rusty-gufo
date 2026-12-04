//! Physical pages of one device, made ahead of use (Gufo's
//! `src/core/hip/state_page_pool.{hpp,cpp}` at gufo-org/gufo#1429), with the
//! RAM cache's lending and the work that must follow the remap barrier when
//! regions replace shared pages: copies read through scratch aliases, and
//! clears.

use std::any::Any;
use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError, Weak};
use std::thread::JoinHandle;
use std::time::Duration;

use crate::backend::{PageFixup, StateBackend};
use crate::ledger::{PAGE_BYTES, StateLedger};
use crate::region::Region;
use crate::remap_barrier::RemapBarrier;

/// Whether `bytes` of pages can be made from free 2 MiB blocks without
/// reclaim ([`crate::can_create_pages_without_reclaim`] on a real host).
pub type MayCreate = Box<dyn Fn(u64) -> bool + Send + Sync>;

/// MemAvailable ([`crate::host_available_bytes`] on a real host).
pub type HostAvailable = Box<dyn Fn() -> u64 + Send + Sync>;

/// Something that holds pool pages it can give up: the RAM cache, whose
/// payloads live in pool pages (`PageLender`). [`PageLender::lend`] frees up
/// to `pages` of them (evicting what they held) and appends handles of
/// them; they stay mapped where the lender keeps them, unused until
/// [`PageLender::take_back`]. The pool maps them into regions as they are,
/// so lending a page is a map, never an unmap: no device drain and no page
/// creation under memory pressure.
pub trait PageLender<P>: Send + Sync {
    fn lend(&self, pages: usize, out: &mut Vec<P>) -> usize;

    /// A lent page a region no longer maps. `Err` when the lender cannot
    /// take it (it is shutting down); the pool then keeps the page.
    fn take_back(&self, page: P) -> Result<(), P>;
}

/// What [`PagePool::stats`] reports (`PagePoolStats`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PagePoolStats {
    pub free_pages: usize,
    pub pages_in_use: usize,
    /// Pages created on a caller's thread because the pool was empty.
    pub created_on_demand: usize,
    /// Pages created by the pool thread.
    pub created_ahead: usize,
    /// Background creations skipped because the host was below its floor.
    pub skipped_below_floor: usize,
    /// Pages the RAM cache lent to regions, and pages back with it.
    pub lent: usize,
    pub returned: usize,
    /// Copies and clears queued, or taken by a [`PagePool::settle_remaps`]
    /// that has not finished them.
    pub fixups: usize,
    /// Scratch aliases mapped as copy sources, until a settle unmaps them,
    /// and the source pages held until then.
    pub aliases: usize,
    pub held_sources: usize,
}

/// What keeps a page alive until the work that reads it is done (Gufo's
/// `std::shared_ptr<void> keep`): a region's replaced shared page.
pub type PageKeep = Arc<dyn Any + Send + Sync>;

/// A scratch address of the pool (`Alias`): handed out by
/// [`PagePool::alias_for_copy`], read by a queued copy, or done (its copy ran
/// or was dropped, or it came back) and waiting for a settle to unmap it,
/// with the page it maps held until then.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AliasState {
    Free,
    Held,
    Queued,
    Done,
}

struct Alias {
    state: AliasState,
    keep: Option<PageKeep>,
}

/// One page of work after the barrier (`Fixup`): a copy from a scratch
/// alias, or a clear.
struct Fixup<B: StateBackend> {
    destination: Arc<B::Range>,
    page: usize,
    /// The scratch slot of a copy's source; `None` for a clear.
    source: Option<usize>,
    keep: Option<PageKeep>,
}

/// The key of a destination range: its address, while a fixup holds it.
fn range_key<R>(range: &Arc<R>) -> usize {
    Arc::as_ptr(range).cast::<()>() as usize
}

struct Fixups<B: StateBackend> {
    queued: Vec<Fixup<B>>,
    /// The destinations (range key, page) of the work a settle took and
    /// has neither finished nor queued again (`taken_`): only that settle
    /// changes them; [`PagePool::drop_fixups`] reads them.
    taken: Vec<(usize, usize)>,
    /// The scratch addresses, reserved at the first alias.
    scratch: Option<Arc<B::Range>>,
    aliases: Vec<Alias>,
}

impl<B: StateBackend> Fixups<B> {
    fn done(&self) -> Vec<bool> {
        self.aliases
            .iter()
            .map(|alias| alias.state == AliasState::Done)
            .collect()
    }

    /// Frees the slots marked in `unmapped`, moving the pages they held into
    /// `sources` (`FreeAliases`). A failed unmap is ignored, as for every
    /// other unmap of the pool, the regions and the park.
    fn free(&mut self, unmapped: &[bool], sources: &mut Vec<PageKeep>) {
        for (alias, &unmapped) in self.aliases.iter_mut().zip(unmapped) {
            if !unmapped {
                continue;
            }
            if let Some(keep) = alias.keep.take() {
                sources.push(keep);
            }
            alias.state = AliasState::Free;
        }
    }
}

type Lender<B> = Weak<dyn PageLender<<B as StateBackend>::Page>>;

/// Lenders, and the lender each lent page belongs to, by page key. Never
/// locked together with the pool's state or during a call into a lender.
struct Lenders<B: StateBackend> {
    list: Vec<Lender<B>>,
    homes: HashMap<usize, Lender<B>>,
}

struct Job<B: StateBackend> {
    region: Weak<Region<B>>,
    rows: usize,
}

struct PoolState<B: StateBackend> {
    free: Vec<B::Page>,
    /// Pages that held another region's rows: cleared before a region uses
    /// them.
    recycled: Vec<B::Page>,
    /// Map-ahead requests by region id; requests for one region coalesce.
    jobs: BTreeMap<u64, Job<B>>,
    busy: bool,
    stop: bool,
    refilling: bool,
    /// Pages still owed to the warm-up at load, in bytes.
    warm_bytes: usize,
    in_use: usize,
    created_on_demand: usize,
    created_ahead: usize,
    skipped_below_floor: usize,
    lent: usize,
    returned: usize,
}

impl<B: StateBackend> PoolState<B> {
    fn pooled(&self) -> usize {
        self.free.len() + self.recycled.len()
    }

    /// Refill from the low to the high watermark, plus any warm-up still
    /// owed, but never beyond the pages regions may still map: demand
    /// mapping must not commit more than allocating every region whole did.
    fn target_free_pages(&mut self) -> usize {
        let free = self.pooled();
        if free < PagePool::<B>::LOW_PAGES {
            self.refilling = true;
        } else if free >= PagePool::<B>::HIGH_PAGES {
            self.refilling = false;
        }
        let unmapped = StateLedger::process().unmapped_bytes() / PAGE_BYTES;
        let watermark = if self.refilling {
            PagePool::<B>::HIGH_PAGES
        } else {
            PagePool::<B>::LOW_PAGES
        };
        unmapped.min(watermark.max(free + self.warm_bytes / PAGE_BYTES))
    }
}

/// Physical 2 MiB pages of one device, created ahead of use and never freed
/// while serving (`PagePool`). hipMemCreate costs 50-80 us idle and
/// 150-310 ms under memory pressure; mapping a pooled page costs about 8 us.
/// Releasing a mapping waits for all in-flight GPU work, so pages go back to
/// the pool, not to the driver.
///
/// One thread per pool creates pages while free host pages stay above the
/// background floor, and maps rows ahead of each region's frontier, so the
/// scheduler normally finds its rows mapped and makes no device call. Below
/// the floor it takes pages the RAM cache lends ([`PageLender`]) before it
/// creates any: a new page then comes from reclaim and compaction. The pool
/// never holds more free pages than regions have promised but not mapped:
/// with demand mapping, the host never commits more than it did with all
/// state allocated up front.
///
/// The thread holds the pool: [`PagePool::stop`] ends it, after which the
/// pool drops with its last holder.
pub struct PagePool<B: StateBackend> {
    backend: Arc<B>,
    may_create: MayCreate,
    host_available: HostAvailable,
    floor_bytes: u64,
    state: Mutex<PoolState<B>>,
    wake: Condvar,
    idle: Condvar,
    thread: Mutex<Option<JoinHandle<()>>>,
    lenders: Mutex<Lenders<B>>,
    /// One [`PagePool::settle_remaps`] at a time; never held with `state`.
    settle: Mutex<()>,
    fixups: Mutex<Fixups<B>>,
    /// Queued and taken fixups and done aliases (`unfinished_`): zero only
    /// when a settle has no copy or clear to finish and no alias to unmap.
    /// The fast paths of [`PagePool::settle_remaps`] and
    /// [`PagePool::drop_fixups`] read it.
    unfinished: AtomicUsize,
    /// Demand-mapped regions of this pool by base address, with their
    /// bytes (`Region::Find`'s registry: every demand-mapped region of the
    /// device comes from its pool).
    regions: Mutex<BTreeMap<usize, Registered<B>>>,
}

/// A region in the pool's registry: its bytes and a handle that does not
/// keep it.
type Registered<B> = (usize, Weak<Region<B>>);

impl<B: StateBackend> PagePool<B> {
    /// Free pages kept for map-ahead and first writes.
    pub const LOW_PAGES: usize = 256;
    pub const HIGH_PAGES: usize = 512;
    /// The working set created at load: 8 GiB, about 200 ms.
    pub const WARM_CAP_BYTES: usize = 8 << 30;
    /// Pages taken from lenders per pass: 128 MiB, a bounded eviction.
    pub const BORROW_BATCH_PAGES: usize = 64;
    /// Scratch addresses for copy sources (`kScratchPages`).
    pub const SCRATCH_PAGES: usize = 64;

    /// A pool over `backend` and its thread. `may_create(bytes)`: pages can
    /// be made from free 2 MiB blocks without reclaim; `host_available`
    /// reads MemAvailable; below `floor_bytes` of it no page comes from
    /// reclaim.
    pub fn new(
        backend: Arc<B>,
        may_create: MayCreate,
        host_available: HostAvailable,
        floor_bytes: u64,
    ) -> std::io::Result<Arc<Self>> {
        let pool = Arc::new(Self {
            backend,
            may_create,
            host_available,
            floor_bytes,
            state: Mutex::new(PoolState {
                free: Vec::new(),
                recycled: Vec::new(),
                jobs: BTreeMap::new(),
                busy: false,
                stop: false,
                refilling: false,
                warm_bytes: 0,
                in_use: 0,
                created_on_demand: 0,
                created_ahead: 0,
                skipped_below_floor: 0,
                lent: 0,
                returned: 0,
            }),
            wake: Condvar::new(),
            idle: Condvar::new(),
            thread: Mutex::new(None),
            lenders: Mutex::new(Lenders {
                list: Vec::new(),
                homes: HashMap::new(),
            }),
            settle: Mutex::new(()),
            fixups: Mutex::new(Fixups {
                queued: Vec::new(),
                taken: Vec::new(),
                scratch: None,
                aliases: (0..Self::SCRATCH_PAGES)
                    .map(|_| Alias {
                        state: AliasState::Free,
                        keep: None,
                    })
                    .collect(),
            }),
            unfinished: AtomicUsize::new(0),
            regions: Mutex::new(BTreeMap::new()),
        });
        let runner = pool.clone();
        let thread = std::thread::Builder::new()
            .name("gufo-state-pages".into())
            .spawn(move || runner.run())?;
        *pool.thread.lock().unwrap_or_else(PoisonError::into_inner) = Some(thread);
        Ok(pool)
    }

    pub fn backend(&self) -> &Arc<B> {
        &self.backend
    }

    fn lock(&self) -> MutexGuard<'_, PoolState<B>> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// A page from the pool, else a new one created here; `None` when the
    /// driver has no memory left. The flag is set when the page held another
    /// region's rows: new pages are zero, recycled ones are not.
    pub fn acquire(&self) -> Option<(B::Page, bool)> {
        {
            let mut state = self.lock();
            let recycled = !state.recycled.is_empty();
            let page = if recycled {
                state.recycled.pop()
            } else {
                state.free.pop()
            };
            if let Some(page) = page {
                StateLedger::process().remove_pooled(PAGE_BYTES);
                state.in_use += 1;
                if state.pooled() < Self::LOW_PAGES {
                    self.wake.notify_one();
                }
                return Some((page, recycled));
            }
            state.created_on_demand += 1;
        }
        self.wake.notify_one();
        let page = self.backend.create_page()?;
        self.lock().in_use += 1;
        Some((page, false))
    }

    /// Returns a page that is no longer mapped; a page a lender lent goes
    /// back to it.
    pub fn release(&self, page: B::Page) {
        let page = match self.return_home(page) {
            Ok(()) => {
                let mut state = self.lock();
                state.in_use = state.in_use.saturating_sub(1);
                return;
            }
            Err(page) => page,
        };
        {
            let mut state = self.lock();
            state.recycled.push(page);
            StateLedger::process().add_pooled(PAGE_BYTES);
            state.in_use = state.in_use.saturating_sub(1);
        }
        self.wake.notify_one();
    }

    /// Maps `rows` of `region` on the pool thread. Requests for the same
    /// region coalesce; the larger target wins.
    pub fn map_ahead(&self, region: &Arc<Region<B>>, rows: usize) {
        {
            let mut state = self.lock();
            let job = state.jobs.entry(region.id()).or_insert_with(|| Job {
                region: Arc::downgrade(region),
                rows,
            });
            job.rows = job.rows.max(rows);
        }
        self.wake.notify_one();
    }

    /// Creates up to `bytes` more pages ahead of use, while the host stays
    /// above the floor. Called when regions are reserved, so the expected
    /// working set is created at load, before memory fragments.
    pub fn warm(&self, bytes: usize) {
        {
            let mut state = self.lock();
            state.warm_bytes = Self::WARM_CAP_BYTES.min(state.warm_bytes.saturating_add(bytes));
        }
        self.wake.notify_one();
    }

    /// Blocks until queued map-ahead work has finished. For tests.
    pub fn drain(&self) {
        let state = self.lock();
        let _state = self
            .idle
            .wait_while(state, |state| !state.jobs.is_empty() || state.busy)
            .unwrap_or_else(PoisonError::into_inner);
    }

    /// Stops the pool thread; pages stay where they are. At process exit,
    /// and before a pool may drop.
    pub fn stop(&self) {
        self.lock().stop = true;
        self.wake.notify_all();
        let thread = self
            .thread
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take();
        if let Some(thread) = thread
            && thread.thread().id() != std::thread::current().id()
        {
            let _ = thread.join();
        }
    }

    pub fn stats(&self) -> PagePoolStats {
        let (fixups, aliases, held_sources) = {
            let fixups = self.fixups();
            (
                fixups.queued.len() + fixups.taken.len(),
                fixups
                    .aliases
                    .iter()
                    .filter(|alias| alias.state != AliasState::Free)
                    .count(),
                fixups
                    .aliases
                    .iter()
                    .filter(|alias| alias.keep.is_some())
                    .count(),
            )
        };
        let state = self.lock();
        PagePoolStats {
            free_pages: state.pooled(),
            pages_in_use: state.in_use,
            created_on_demand: state.created_on_demand,
            created_ahead: state.created_ahead,
            skipped_below_floor: state.skipped_below_floor,
            lent: state.lent,
            returned: state.returned,
            fixups,
            aliases,
            held_sources,
        }
    }

    /// A new page for a lender, never one of the free pages (the regions'
    /// working set; a restore right after load that found them gone made
    /// its pages on the scheduler thread). Made only from free 2 MiB blocks
    /// above the free floor, or, with `may_reclaim` (while loading, when a
    /// compaction stall costs nothing), while MemAvailable stays above the
    /// background floor (`AcquireForLender`).
    pub fn acquire_for_lender(&self, may_reclaim: bool) -> Option<B::Page> {
        if !(self.may_create)(PAGE_BYTES as u64)
            && !(may_reclaim
                && (self.host_available)() >= self.floor_bytes.saturating_add(PAGE_BYTES as u64))
        {
            return None;
        }
        self.backend.create_page()
    }

    /// Takes back a page that is mapped nowhere (any more) and was not
    /// acquired through [`PagePool::acquire`]; it is cleared before a region
    /// uses it (`Recycle`).
    pub fn recycle(&self, page: B::Page) {
        {
            let mut state = self.lock();
            state.recycled.push(page);
            StateLedger::process().add_pooled(PAGE_BYTES);
        }
        self.wake.notify_one();
    }

    fn lenders(&self) -> MutexGuard<'_, Lenders<B>> {
        self.lenders.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Registers a lender; its pages may be lent to regions. A call already
    /// in progress keeps the lender alive; pages it lent stay with the pool.
    pub fn add_lender(&self, lender: &Arc<dyn PageLender<B::Page>>) {
        self.lenders().list.push(Arc::downgrade(lender));
    }

    /// Forgets the lender at `lender` (its address) and the pages it lent:
    /// they stay with the regions, then with the pool.
    pub fn remove_lender(&self, lender: *const ()) {
        let mut lenders = self.lenders();
        let gone =
            |weak: &Lender<B>| weak.strong_count() == 0 || weak.as_ptr().cast::<()>() == lender;
        lenders.list.retain(|weak| !gone(weak));
        lenders.homes.retain(|_, weak| !gone(weak));
    }

    /// Records that the page with `key` belongs to `lender`: when a region
    /// releases it, it returns there instead of to the free pages.
    pub fn set_home(&self, key: usize, lender: &Arc<dyn PageLender<B::Page>>) {
        self.lenders().homes.insert(key, Arc::downgrade(lender));
    }

    /// Forgets the lender of a page about to leave its lender for good, so
    /// a later page with the same key never goes there.
    pub fn clear_home(&self, key: usize) {
        self.lenders().homes.remove(&key);
    }

    /// Sends a page with a home back to it. Called without the pool lock.
    fn return_home(&self, page: B::Page) -> Result<(), B::Page> {
        let home = {
            let mut lenders = self.lenders();
            if lenders.homes.is_empty() {
                return Err(page);
            }
            let Some(key) = self.backend.page_key(&page) else {
                return Err(page);
            };
            let Some(weak) = lenders.homes.get(&key) else {
                return Err(page);
            };
            match weak.upgrade() {
                Some(home) => home,
                None => {
                    lenders.homes.remove(&key);
                    return Err(page);
                }
            }
        };
        home.take_back(page)?;
        self.lock().returned += 1;
        Ok(())
    }

    /// Takes up to `pages` pages from lenders into the free pages now
    /// (`Borrow`). The pool thread does this while the host is below its
    /// floor; callers must not hold a lender's locks.
    pub fn borrow(&self, pages: usize) -> usize {
        let lenders: Vec<_> = self
            .lenders()
            .list
            .iter()
            .filter_map(Weak::upgrade)
            .collect();
        let mut handles = Vec::new();
        for lender in &lenders {
            if handles.len() >= pages {
                break;
            }
            lender.lend(pages - handles.len(), &mut handles);
        }
        drop(lenders);
        let count = handles.len();
        if count == 0 {
            return 0;
        }
        // A lent page holds the cache's bytes: it joins the recycled pages,
        // which a region clears before use.
        {
            let mut state = self.lock();
            state.recycled.extend(handles);
            state.lent += count;
        }
        StateLedger::process().add_pooled(count * PAGE_BYTES);
        self.wake.notify_one();
        count
    }

    /// Borrows when fewer than `pages` are free and the host is near its
    /// floor. Pool thread only, without the pool lock.
    fn borrow_below_floor(&self, pages: usize) {
        if self.lock().pooled() >= pages {
            return;
        }
        if !(self.may_create)((pages * PAGE_BYTES) as u64) {
            self.borrow(pages.max(Self::BORROW_BATCH_PAGES));
        }
    }

    /// Gives up to `bytes` of free pages back to the driver, and so to the
    /// host, and returns the bytes released; the pool makes pages again as
    /// regions need them. Releasing may wait for the device: call it only
    /// while no GPU work is in flight.
    pub fn release_free(&self, bytes: usize) -> usize {
        let mut released = 0;
        while released < bytes {
            let page = {
                let mut state = self.lock();
                let page = if state.recycled.is_empty() {
                    state.free.pop()
                } else {
                    state.recycled.pop()
                };
                let Some(page) = page else {
                    break;
                };
                StateLedger::process().remove_pooled(PAGE_BYTES);
                page
            };
            // A page the cache lent goes back to it; the cache gives up its
            // own.
            if let Err(page) = self.return_home(page) {
                drop(page);
                released += PAGE_BYTES;
            }
        }
        released
    }

    fn fixups(&self) -> MutexGuard<'_, Fixups<B>> {
        self.fixups.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn settle_lock(&self) -> MutexGuard<'_, ()> {
        self.settle.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Stores `unfinished` (`CountFixups`), under the fixups' lock.
    fn count_fixups(&self, fixups: &Fixups<B>) {
        let done = fixups
            .aliases
            .iter()
            .filter(|alias| alias.state == AliasState::Done)
            .count();
        self.unfinished.store(
            fixups.queued.len() + fixups.taken.len() + done,
            Ordering::Release,
        );
    }

    // Remaps and what must follow them. Memory mapped at an address that
    // just lost a mapping is not reachable there until the barrier ran
    // (RemapBarrier): a page that replaces another is filled or cleared only
    // after it. Regions queue that work here; settle_remaps runs the barrier
    // once for everything queued, then the work.

    /// Maps `page`, a handle of a shared page, at a scratch address as the
    /// source of a copy queued with [`PagePool::queue_copy`], or given back
    /// with [`PagePool::return_alias`], and returns its slot
    /// (`AliasForCopy`). `None` when no scratch address is free or the
    /// driver refuses. A settle unmaps an alias once its copy ran, was
    /// dropped or it came back; one handed out and neither queued nor given
    /// back stays mapped.
    pub fn alias_for_copy(&self, page: B::Page) -> Option<usize> {
        let mut fixups = self.fixups();
        if fixups.scratch.is_none() {
            fixups.scratch = Some(Arc::new(self.backend.reserve(Self::SCRATCH_PAGES)?));
        }
        let scratch = fixups.scratch.clone()?;
        let slot = fixups
            .aliases
            .iter()
            .position(|alias| alias.state == AliasState::Free)?;
        if self.backend.map(&scratch, slot, page).is_err() {
            return None;
        }
        if !self.backend.set_access(&scratch, slot, 1) {
            // Unmapped by the next settle, with the others.
            fixups.aliases[slot].state = AliasState::Done;
            self.count_fixups(&fixups);
            return None;
        }
        fixups.aliases[slot].state = AliasState::Held;
        // The scratch address had another page until an earlier settle: it
        // reaches this one only after the next, which runs before the copy.
        RemapBarrier::note_remap();
        Some(slot)
    }

    /// Gives back an alias no copy will read (`ReturnAlias`); `keep` holds
    /// the page it maps until a settle or [`PagePool::unmap_done_aliases`]
    /// unmaps it. Ignored for a slot that is not a handed-out alias.
    pub fn return_alias(&self, slot: usize, keep: Option<PageKeep>) {
        let mut fixups = self.fixups();
        let Some(alias) = fixups.aliases.get_mut(slot) else {
            return;
        };
        if alias.state != AliasState::Held {
            return;
        }
        alias.state = AliasState::Done;
        alias.keep = keep;
        self.count_fixups(&fixups);
    }

    /// Unmaps the aliases given back or of dropped copies now, without a
    /// barrier: the device never read them (`UnmapDoneAliases`). Call it
    /// within this thread's [`RemapBarrier::hold`]: an unmap waits for
    /// device work in flight.
    pub fn unmap_done_aliases(&self) {
        // Released after the locks, as in settle_remaps.
        let mut sources = Vec::new();
        let _settle = self.settle_lock();
        let (scratch, unmap) = {
            let fixups = self.fixups();
            (fixups.scratch.clone(), fixups.done())
        };
        let Some(scratch) = scratch else {
            return;
        };
        if !unmap.contains(&true) {
            return;
        }
        self.unmap_aliases(&scratch, &unmap);
        let mut fixups = self.fixups();
        fixups.free(&unmap, &mut sources);
        self.count_fixups(&fixups);
    }

    /// After the barrier: copies the page at scratch alias `slot` (`keep`
    /// holds its page until then) to page `page` of `destination`
    /// (`QueueCopy`).
    pub fn queue_copy(
        &self,
        destination: &Arc<B::Range>,
        page: usize,
        slot: usize,
        keep: Option<PageKeep>,
    ) {
        let mut fixups = self.fixups();
        fixups.queued.push(Fixup {
            destination: destination.clone(),
            page,
            source: Some(slot),
            keep,
        });
        if let Some(alias) = fixups.aliases.get_mut(slot)
            && alias.state == AliasState::Held
        {
            alias.state = AliasState::Queued;
        }
        self.count_fixups(&fixups);
    }

    /// After the barrier: clears page `page` of `destination` (`QueueClear`).
    pub fn queue_clear(&self, destination: &Arc<B::Range>, page: usize) {
        let mut fixups = self.fixups();
        fixups.queued.push(Fixup {
            destination: destination.clone(),
            page,
            source: None,
            keep: None,
        });
        self.count_fixups(&fixups);
    }

    /// Drops the queued fixups into pages `[first, end)` of `range` (the
    /// caller holds the fixups' lock); the pages a dropped copy's alias
    /// maps stay held by the alias until a settle unmaps it.
    fn drop_queued_into(
        &self,
        fixups: &mut Fixups<B>,
        range: &Arc<B::Range>,
        first: usize,
        end: usize,
        dropped: &mut Vec<Fixup<B>>,
    ) {
        let (gone, kept): (Vec<_>, Vec<_>) = std::mem::take(&mut fixups.queued)
            .into_iter()
            .partition(|fixup| {
                Arc::ptr_eq(&fixup.destination, range) && (first..end).contains(&fixup.page)
            });
        fixups.queued = kept;
        for mut fixup in gone {
            if let Some(slot) = fixup.source
                && let Some(alias) = fixups.aliases.get_mut(slot)
                && alias.state == AliasState::Queued
            {
                alias.state = AliasState::Done;
                alias.keep = fixup.keep.take();
            }
            dropped.push(fixup);
        }
        self.count_fixups(fixups);
    }

    /// Forgets the queued copies and clears into pages `[first, end)` of
    /// `range`, after a settle that runs some of them (`DropFixups`): a
    /// region calls it for the pages it unmaps. True when it waited for
    /// that settle, which may have ended the caller's
    /// [`RemapBarrier::hold`].
    pub fn drop_fixups(&self, range: &Arc<B::Range>, first: usize, end: usize) -> bool {
        // Zero only when no settle runs work it took either: such a call
        // finishes that work or queues it again.
        if self.unfinished.load(Ordering::Acquire) == 0 {
            return false;
        }
        let key = range_key(range);
        // Released after the locks: the last reference to a page sends it
        // back to the pool or to a lender.
        let mut dropped = Vec::new();
        {
            let mut fixups = self.fixups();
            if !fixups
                .taken
                .iter()
                .any(|&(taken, page)| taken == key && (first..end).contains(&page))
            {
                self.drop_queued_into(&mut fixups, range, first, end, &mut dropped);
                return false;
            }
        }
        // A settle runs work into these pages: wait for it, since a call
        // whose barrier fails queues that work again, for this one to drop.
        let _settle = self.settle_lock();
        let mut fixups = self.fixups();
        self.drop_queued_into(&mut fixups, range, first, end, &mut dropped);
        true
    }

    /// Unmaps the aliases marked in `unmap`, one call per run of
    /// neighbours (`UnmapAliases`); their handles go.
    fn unmap_aliases(&self, scratch: &B::Range, unmap: &[bool]) {
        let mut slot = 0;
        while slot < unmap.len() {
            if !unmap[slot] {
                slot += 1;
                continue;
            }
            let mut end = slot + 1;
            while end < unmap.len() && unmap[end] {
                end += 1;
            }
            // One call per run: each waits for device work in flight.
            drop(self.backend.unmap(scratch, slot, end - slot));
            slot = end;
        }
    }

    /// Runs the barrier when a remap waits for one
    /// ([`RemapBarrier::pending`]) or work is queued, then the queued work,
    /// and waits for it, as for the work another thread's call runs now,
    /// which may be this thread's (`SettleRemaps`). False when the barrier
    /// failed (or was refused on a thread that captures a graph), and then
    /// no queued work runs and it waits for the next call, or when a copy or
    /// a clear it ran failed, and then that work is given up. Call it after
    /// a batch of [`Region::prepare_write`] or [`Region::restore`] calls and
    /// before the device uses those rows, on the thread that runs the model,
    /// between its launches. With no remap pending, no work queued or
    /// running in any thread and no alias left to unmap, it costs two
    /// atomic reads.
    pub fn settle_remaps(&self) -> bool {
        // Work another thread's call runs counts as unfinished: it may be
        // this thread's, so this call waits for it below. So does a done
        // alias (its copy dropped, or given back): a barrier another caller
        // runs directly unmaps none, and alias_for_copy needs a free one.
        if self.unfinished.load(Ordering::Acquire) == 0 && !RemapBarrier::pending() {
            return true;
        }
        // Released after the locks and the aliases: a copy may hold the
        // last reference to its source page, which goes back to the pool or
        // to a lender.
        let work: Vec<Fixup<B>>;
        let mut sources: Vec<PageKeep> = Vec::new();
        // Another model's thread may be settling: its barrier does not cover
        // what this thread remapped after it began.
        let _settle = self.settle_lock();
        // The aliases this call unmaps: those done now, and those its copies
        // read once they ran. An alias handed out and not queued yet stays
        // mapped: a region between alias_for_copy and queue_copy queues its
        // copy later.
        let (scratch, mut unmap, copied) = {
            let mut fixups = self.fixups();
            // Still unfinished, and visible to drop_fixups, until it ran or
            // is queued again.
            work = std::mem::take(&mut fixups.queued);
            fixups.taken = work
                .iter()
                .map(|fixup| (range_key(&fixup.destination), fixup.page))
                .collect();
            let mut copied = vec![false; Self::SCRATCH_PAGES];
            for slot in work.iter().filter_map(|fixup| fixup.source) {
                if let Some(copied) = copied.get_mut(slot) {
                    *copied = true;
                }
            }
            (fixups.scratch.clone(), fixups.done(), copied)
        };
        let any = !work.is_empty();
        if (RemapBarrier::pending() || any) && !RemapBarrier::settle() {
            // The device may still reach the old pages: nothing runs through
            // them. Other threads' regions queued some of this work, and
            // their own call must still find it, so it waits, with the
            // aliases its copies read, for the next barrier that succeeds. A
            // region drops what targets the pages it unmaps meanwhile
            // (drop_fixups). The done aliases go now: the device never read
            // them, and an unmap needs no barrier.
            if let Some(scratch) = &scratch
                && unmap.contains(&true)
            {
                RemapBarrier::hold();
                self.unmap_aliases(scratch, &unmap);
                RemapBarrier::release();
            }
            let mut fixups = self.fixups();
            let newer = std::mem::take(&mut fixups.queued);
            fixups.queued = work;
            fixups.queued.extend(newer);
            fixups.taken.clear();
            fixups.free(&unmap, &mut sources);
            self.count_fixups(&fixups);
            return false;
        }
        for (unmap, &copied) in unmap.iter_mut().zip(&copied) {
            *unmap |= copied;
        }
        let unmapping = unmap.contains(&true);
        // The copies read aliases this thread unmaps right after: other
        // threads' device work stays held back until both are done.
        if any || unmapping {
            RemapBarrier::hold();
        }
        let mut ok = true;
        if any {
            let fixups: Option<Vec<PageFixup<'_, B::Range>>> = work
                .iter()
                .map(|fixup| match fixup.source {
                    Some(source_page) => scratch.as_deref().map(|source| PageFixup::Copy {
                        destination: &*fixup.destination,
                        page: fixup.page,
                        source,
                        source_page,
                    }),
                    None => Some(PageFixup::Clear {
                        destination: &*fixup.destination,
                        page: fixup.page,
                    }),
                })
                .collect();
            ok = fixups.is_some_and(|fixups| self.backend.fix_pages(&fixups));
        }
        // Idle here: nothing reads these aliases any more.
        if let Some(scratch) = &scratch
            && unmapping
        {
            self.unmap_aliases(scratch, &unmap);
        }
        {
            // Done, or a copy failed and the work is given up: callers
            // waiting for it may go on.
            let mut fixups = self.fixups();
            fixups.free(&unmap, &mut sources);
            fixups.taken.clear();
            self.count_fixups(&fixups);
        }
        RemapBarrier::release();
        ok
    }

    /// Whether nothing waits for [`PagePool::settle_remaps`]: no remap
    /// pending, no copy or clear queued or running, no alias left to unmap.
    /// Two atomic reads; never runs a barrier (the pool's thread asks it).
    pub fn settled(&self) -> bool {
        self.unfinished.load(Ordering::Acquire) == 0 && !RemapBarrier::pending()
    }

    /// Records a demand-mapped region of this pool for
    /// [`PagePool::find_region`].
    pub(crate) fn register_region(&self, base: usize, bytes: usize, region: Weak<Region<B>>) {
        self.regions
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(base, (bytes, region));
    }

    pub(crate) fn unregister_region(&self, base: usize) {
        self.regions
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .remove(&base);
    }

    /// The demand-mapped region of this pool whose range holds `address`
    /// (`Region::Find`), or `None`. A region leaves the registry before its
    /// addresses go. The caller hands a handle that turns out to be the
    /// region's last to [`StateBackend::release_region`].
    pub fn find_region(&self, address: usize) -> Option<Arc<Region<B>>> {
        let regions = self.regions.lock().unwrap_or_else(PoisonError::into_inner);
        let (&base, (bytes, region)) = regions.range(..=address).next_back()?;
        if address - base >= *bytes {
            return None;
        }
        region.upgrade()
    }

    fn run(self: Arc<Self>) {
        let ledger = StateLedger::process();
        let mut state = self.lock();
        while !state.stop {
            if let Some((_, job)) = state.jobs.pop_first() {
                state.busy = true;
                drop(state);
                if let Some(region) = job.region.upgrade() {
                    // A few pages per segment at a time, so a writer that
                    // needs the region now never waits for the whole window.
                    let step = (4 * PAGE_BYTES / region.shape().row_bytes.max(1)).max(1);
                    let mut rows = region.backed_rows();
                    while rows < region.ahead_limit(job.rows) {
                        // Below the floor, take the cache's lent pages before
                        // the region would create new ones from compaction.
                        self.borrow_below_floor(4 * region.shape().segments);
                        if !region.ensure_ahead(job.rows.min(rows.saturating_add(step))) {
                            break;
                        }
                        // No further: the next address needs the remap
                        // barrier, which the writer runs (Region::ensure).
                        if region.backed_rows() == rows {
                            break;
                        }
                        rows = region.backed_rows();
                    }
                    // The session may have ended meanwhile: the job then holds
                    // the region's last handle, which the backend releases.
                    if let Some(region) = Arc::into_inner(region) {
                        self.backend.release_region(region);
                    }
                }
                state = self.lock();
                state.busy = false;
                // Drain() waits for the map-ahead work only, not for pages
                // the pool still wants to create.
                if state.jobs.is_empty() {
                    self.idle.notify_all();
                }
                continue;
            }
            let free = state.pooled();
            if free < state.target_free_pages() {
                // Free 2 MiB blocks first: a page made from them costs no
                // reclaim. Pages from reclaim (possibly compaction) only for
                // the warm-up at load, or when writers would otherwise make
                // them on their own threads, and never below the floor of
                // MemAvailable.
                let mut create = (self.may_create)(PAGE_BYTES as u64);
                if !create && free < Self::LOW_PAGES {
                    // Otherwise take pages the RAM cache borrowed from the
                    // promised state: a map, no new memory. Only up to the
                    // low watermark: pages beyond it would sit idle here
                    // while the cache could serve them.
                    drop(state);
                    let borrowed =
                        self.borrow(Self::BORROW_BATCH_PAGES.min(Self::LOW_PAGES - free));
                    state = self.lock();
                    if borrowed != 0 || state.pooled() > free {
                        continue;
                    }
                }
                create = create
                    || ((state.warm_bytes > 0 || free < Self::LOW_PAGES)
                        && (self.host_available)()
                            >= self.floor_bytes.saturating_add(PAGE_BYTES as u64));
                if !create {
                    // Writers take pooled or on-demand pages. Look again
                    // once memory may have freed.
                    state.skipped_below_floor += 1;
                    state.warm_bytes = 0;
                    state = self
                        .wake
                        .wait_timeout_while(state, Duration::from_millis(250), |state| {
                            !(state.stop || !state.jobs.is_empty() || state.pooled() < free)
                        })
                        .unwrap_or_else(PoisonError::into_inner)
                        .0;
                    continue;
                }
                drop(state);
                let page = self.backend.create_page();
                state = self.lock();
                let Some(page) = page else {
                    state.warm_bytes = 0;
                    state = self
                        .wake
                        .wait_timeout_while(state, Duration::from_millis(250), |state| {
                            !(state.stop || !state.jobs.is_empty())
                        })
                        .unwrap_or_else(PoisonError::into_inner)
                        .0;
                    continue;
                };
                state.free.push(page);
                ledger.add_pooled(PAGE_BYTES);
                state.created_ahead += 1;
                state.warm_bytes = state.warm_bytes.saturating_sub(PAGE_BYTES);
                continue;
            }
            state.warm_bytes = 0;
            // Pages of released regions that no region promises any more go
            // back to the driver, on this thread only: a release may wait for
            // the device.
            let keep = ledger.unmapped_bytes() / PAGE_BYTES;
            if state.jobs.is_empty() && free > keep {
                let page = if state.recycled.is_empty() {
                    state.free.pop()
                } else {
                    state.recycled.pop()
                };
                if page.is_some() {
                    ledger.remove_pooled(PAGE_BYTES);
                }
                drop(state);
                // A page the cache lent goes back to it: the cache still maps
                // it, so releasing it to the driver would free nothing.
                if let Some(page) = page
                    && let Err(page) = self.return_home(page)
                {
                    drop(page);
                }
                state = self.lock();
                continue;
            }
            self.idle.notify_all();
            // Regions notify when they reserve or release; the timeout covers
            // mapped bytes that change the target without a notification.
            state = self
                .wake
                .wait_timeout_while(state, Duration::from_secs(1), |state| {
                    !(state.stop
                        || !state.jobs.is_empty()
                        || state.pooled() < state.target_free_pages())
                })
                .unwrap_or_else(PoisonError::into_inner)
                .0;
        }
        drop(state);
        self.idle.notify_all();
    }
}

impl<B: StateBackend> Drop for PagePool<B> {
    fn drop(&mut self) {
        let state = self.state.get_mut().unwrap_or_else(PoisonError::into_inner);
        StateLedger::process().remove_pooled(state.pooled() * PAGE_BYTES);
    }
}
