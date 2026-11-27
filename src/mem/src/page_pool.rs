//! Physical pages of one device, made ahead of use (Gufo's
//! `src/core/hip/state_page_pool.{hpp,cpp}`, with the RAM cache's lending,
//! without the remap fix-ups of shared pages).

use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError, Weak};
use std::thread::JoinHandle;
use std::time::Duration;

use crate::backend::StateBackend;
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
}

impl<B: StateBackend> PagePool<B> {
    /// Free pages kept for map-ahead and first writes.
    pub const LOW_PAGES: usize = 256;
    pub const HIGH_PAGES: usize = 512;
    /// The working set created at load: 8 GiB, about 200 ms.
    pub const WARM_CAP_BYTES: usize = 8 << 30;
    /// Pages taken from lenders per pass: 128 MiB, a bounded eviction.
    pub const BORROW_BATCH_PAGES: usize = 64;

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
        let state = self.lock();
        PagePoolStats {
            free_pages: state.pooled(),
            pages_in_use: state.in_use,
            created_on_demand: state.created_on_demand,
            created_ahead: state.created_ahead,
            skipped_below_floor: state.skipped_below_floor,
            lent: state.lent,
            returned: state.returned,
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

    /// Runs the remap barrier when a remap waits for one, so the device
    /// reaches memory mapped where other memory was unmapped
    /// (`SettleRemaps` without the queued copies and clears of shared
    /// pages). Call it on the thread that runs the model, between its
    /// launches. Two atomic reads when nothing waits. False when a remap
    /// waits and the barrier could not settle it on this thread (it
    /// captures a graph): the remapped addresses may not be used yet.
    pub fn settle_remaps(&self) -> bool {
        !RemapBarrier::pending() || RemapBarrier::settle()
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
