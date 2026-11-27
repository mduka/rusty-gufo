//! One buffer of session state at a fixed address, backed by pages as rows
//! are written (Gufo's `src/core/hip/state_region.{hpp,cpp}`, without the
//! shared pages of checkpoints, which come later).

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, Weak};

use crate::account::{RegionShape, StateAccount};
use crate::backend::StateBackend;
use crate::ledger::{PAGE_BYTES, StateLedger, round_up_to_page};
use crate::page_pool::PagePool;
use crate::remap_barrier::{DeviceWorkScope, RemapBarrier};

/// Why a region could not be created or backed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RegionError {
    /// No rows, or a span past the address space.
    InvalidShape,
    /// The whole allocation of a region without demand mapping failed.
    AllocationFailed,
    /// No page left, or the session's account cannot charge one more.
    Exhausted,
    /// The driver refused to map a page.
    MapFailed,
    /// The driver refused to make mapped pages accessible.
    AccessFailed,
    /// Clearing recycled pages failed.
    ClearFailed,
    /// The remap barrier's work failed.
    SettleFailed,
}

impl std::fmt::Display for RegionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::InvalidShape => "invalid state region shape",
            Self::AllocationFailed => "state region allocation failed",
            Self::Exhausted => "state memory exhausted",
            Self::MapFailed => "state page map failed",
            Self::AccessFailed => "state page access failed",
            Self::ClearFailed => "state page clear failed",
            Self::SettleFailed => {
                "state pages not settled: the remap barrier or a page copy failed"
            }
        })
    }
}

impl std::error::Error for RegionError {}

/// The stride and bytes of `shape` (`CheckedShape`), with room to round the
/// bytes up to a page.
fn checked_shape(shape: &RegionShape) -> Option<(usize, usize)> {
    if shape.row_bytes == 0 || shape.rows == 0 || shape.segments == 0 {
        return None;
    }
    let run = shape.rows.checked_mul(shape.row_bytes)?;
    let stride = if shape.segment_stride != 0 {
        shape.segment_stride
    } else {
        run
    };
    if stride < run {
        return None;
    }
    let bytes = (shape.segments - 1).checked_mul(stride)?.checked_add(run)?;
    (bytes <= usize::MAX - PAGE_BYTES).then_some((stride, bytes))
}

/// [`RemapBarrier::stamp`] of the last region that gave its address range
/// back. The driver may hand the same range to the next region, whose pages
/// would then be mapped where others were unmapped: a region created before
/// the device has been idle since runs the barrier first.
static FREED_AT: AtomicU64 = AtomicU64::new(0);

static NEXT_ID: AtomicU64 = AtomicU64::new(1);

struct Mapped<B: StateBackend> {
    pool: Arc<PagePool<B>>,
    /// `None` only while the region drops.
    range: Option<B::Range>,
    pages: usize,
    reserved_bytes: usize,
}

enum Memory<B: StateBackend> {
    Mapped(Mapped<B>),
    Whole { backend: Arc<B>, whole: B::Whole },
}

struct Pages {
    mapped: Vec<bool>,
    /// [`RemapBarrier::stamp`] of the moment each page's address last lost a
    /// mapping; 0 for an address that never had one.
    unmapped_at: Vec<u64>,
    requested_rows: usize,
    /// Recycled pages a failed call mapped but did not clear: the next call
    /// clears them before it publishes their rows.
    uncleared: Vec<usize>,
    /// A page was mapped at a dirty address and no settle answered it yet:
    /// no row of it is published before one does.
    remap_owed: bool,
}

/// One buffer at a fixed address for its whole size, backed by physical
/// pages from the front of each segment as rows are written (`Region`). The
/// address never changes, so captured graphs and kernel arguments stay
/// valid, and growth copies nothing.
///
/// Every writer backs its rows first: [`Region::ensure`] before the write,
/// at one choke point per model, including cache restores. Reads past the
/// backed rows fault, so a model maps a tile's worth of rows past its
/// frontier.
///
/// Without a page pool the region allocates its full size, zeroed, and
/// [`Region::ensure`] only clamps.
pub struct Region<B: StateBackend> {
    id: u64,
    shape: RegionShape,
    stride: usize,
    bytes: usize,
    memory: Memory<B>,
    account: Option<Arc<StateAccount>>,
    tokens_per_row: usize,
    pages: Mutex<Pages>,
    backed_rows: AtomicUsize,
    mapped_bytes: AtomicUsize,
}

impl<B: StateBackend> std::fmt::Debug for Region<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Region")
            .field("id", &self.id)
            .field("shape", &self.shape)
            .field("bytes", &self.bytes)
            .field("demand_mapped", &self.demand_mapped())
            .field("backed_rows", &self.backed_rows())
            .field("mapped_bytes", &self.mapped_bytes())
            .finish_non_exhaustive()
    }
}

impl<B: StateBackend> Region<B> {
    /// A demand-mapped region from `pool` when there is one and it can
    /// reserve the addresses, else the whole buffer from `backend`, zeroed
    /// like the pages and the buffers regions replace (`Region::Create`).
    /// With `account`, the region's pages are charged to that session, and
    /// its rows are `tokens_per_row` tokens each.
    pub fn create(
        pool: Option<&Arc<PagePool<B>>>,
        backend: &Arc<B>,
        home: &B::Home,
        shape: RegionShape,
        account: Option<&Arc<StateAccount>>,
        tokens_per_row: usize,
    ) -> Result<Arc<Self>, RegionError> {
        if let Some(pool) = pool
            && let Some(region) = Self::demand_mapped_in(pool, shape, account, tokens_per_row)?
        {
            return Ok(region);
        }
        Self::whole(backend, home, shape)
    }

    /// A demand-mapped region of `pool`; `None` when the addresses cannot be
    /// reserved.
    pub fn demand_mapped_in(
        pool: &Arc<PagePool<B>>,
        shape: RegionShape,
        account: Option<&Arc<StateAccount>>,
        tokens_per_row: usize,
    ) -> Result<Option<Arc<Self>>, RegionError> {
        let (stride, bytes) = checked_shape(&shape).ok_or(RegionError::InvalidShape)?;
        let backend = pool.backend();
        let pages = round_up_to_page(bytes) / PAGE_BYTES;
        let Some(range) = backend.reserve(pages) else {
            return Ok(None);
        };
        // Sessions are created at load and between requests, never mid-pass.
        if !RemapBarrier::clean(FREED_AT.load(Ordering::Acquire)) && !RemapBarrier::settle() {
            return Err(RegionError::SettleFailed);
        }
        let reserved_bytes = shape.page_bytes(shape.rows);
        let tokens_per_row = tokens_per_row.max(1);
        let region = Arc::new(Self {
            id: NEXT_ID.fetch_add(1, Ordering::Relaxed),
            shape,
            stride,
            bytes,
            memory: Memory::Mapped(Mapped {
                pool: pool.clone(),
                range: Some(range),
                pages,
                reserved_bytes,
            }),
            account: account.cloned(),
            tokens_per_row,
            pages: Mutex::new(Pages {
                mapped: vec![false; pages],
                unmapped_at: vec![0; pages],
                requested_rows: 0,
                uncleared: Vec::new(),
                remap_owed: false,
            }),
            backed_rows: AtomicUsize::new(0),
            mapped_bytes: AtomicUsize::new(0),
        });
        StateLedger::process().add_reserved(reserved_bytes);
        pool.warm(reserved_bytes);
        if let Some(account) = account {
            let weak: Weak<Self> = Arc::downgrade(&region);
            let backend = backend.clone();
            account.add_region(
                shape,
                tokens_per_row,
                Some(Arc::new(move |rows| {
                    if let Some(region) = weak.upgrade() {
                        region.trim_to(rows);
                        // The trim may hold the last handle, as a map-ahead
                        // job may.
                        if let Some(region) = Arc::into_inner(region) {
                            backend.release_region(region);
                        }
                    }
                })),
            );
        }
        Ok(Some(region))
    }

    /// The whole buffer of `shape` from `backend`, zeroed, with every row
    /// backed.
    pub fn whole(
        backend: &Arc<B>,
        home: &B::Home,
        shape: RegionShape,
    ) -> Result<Arc<Self>, RegionError> {
        let (stride, bytes) = checked_shape(&shape).ok_or(RegionError::InvalidShape)?;
        let whole = backend
            .allocate_whole(home, bytes)
            .ok_or(RegionError::AllocationFailed)?;
        Ok(Arc::new(Self {
            id: NEXT_ID.fetch_add(1, Ordering::Relaxed),
            shape,
            stride,
            bytes,
            memory: Memory::Whole {
                backend: backend.clone(),
                whole,
            },
            account: None,
            tokens_per_row: 1,
            pages: Mutex::new(Pages {
                mapped: Vec::new(),
                unmapped_at: Vec::new(),
                requested_rows: shape.rows,
                uncleared: Vec::new(),
                remap_owed: false,
            }),
            backed_rows: AtomicUsize::new(shape.rows),
            mapped_bytes: AtomicUsize::new(bytes),
        }))
    }

    /// A process-unique id.
    pub fn id(&self) -> u64 {
        self.id
    }

    /// The device address of the first byte.
    pub fn address(&self) -> usize {
        match &self.memory {
            Memory::Mapped(mapped) => mapped
                .range
                .as_ref()
                .map_or(0, |range| mapped.pool.backend().address(range)),
            Memory::Whole { backend, whole } => backend.whole_address(whole),
        }
    }

    pub fn bytes(&self) -> usize {
        self.bytes
    }

    pub fn shape(&self) -> &RegionShape {
        &self.shape
    }

    pub fn demand_mapped(&self) -> bool {
        matches!(self.memory, Memory::Mapped(_))
    }

    /// The reserved addresses of a demand-mapped region.
    pub fn range(&self) -> Option<&B::Range> {
        match &self.memory {
            Memory::Mapped(mapped) => mapped.range.as_ref(),
            Memory::Whole { .. } => None,
        }
    }

    /// The allocation of a region without demand mapping.
    pub fn whole_memory(&self) -> Option<&B::Whole> {
        match &self.memory {
            Memory::Whole { whole, .. } => Some(whole),
            Memory::Mapped(_) => None,
        }
    }

    /// The allocation of a region without demand mapping, while nothing
    /// else holds the region.
    pub fn whole_memory_mut(&mut self) -> Option<&mut B::Whole> {
        match &mut self.memory {
            Memory::Whole { whole, .. } => Some(whole),
            Memory::Mapped(_) => None,
        }
    }

    pub fn account(&self) -> Option<&Arc<StateAccount>> {
        self.account.as_ref()
    }

    /// Rows backed in every segment; lock-free.
    pub fn backed_rows(&self) -> usize {
        self.backed_rows.load(Ordering::Acquire)
    }

    pub fn mapped_bytes(&self) -> usize {
        self.mapped_bytes.load(Ordering::Relaxed)
    }

    fn lock(&self) -> MutexGuard<'_, Pages> {
        self.pages.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Backs rows `[0, rows)` of every segment now. Rows past the shape
    /// clamp. Lock-free when they are already backed.
    pub fn ensure(&self, rows: usize) -> Result<(), RegionError> {
        let rows = rows.min(self.shape.rows);
        if self.backed_rows() >= rows {
            return Ok(());
        }
        let Memory::Mapped(mapped) = &self.memory else {
            return Ok(());
        };
        let mut pages = self.lock();
        if self.backed_rows() >= rows {
            return Ok(());
        }
        self.map_pages(mapped, &mut pages, rows, false)
    }

    /// [`Region::ensure`] for map-ahead: backs at most
    /// [`Region::ahead_limit`] rows, read under the region's lock, so a
    /// session trimmed meanwhile (trimming lowers the need first) is not
    /// mapped again.
    pub fn ensure_ahead(&self, rows: usize) -> bool {
        let Memory::Mapped(mapped) = &self.memory else {
            return true;
        };
        let mut pages = self.lock();
        let rows = self.ahead_limit(rows);
        if self.backed_rows() >= rows {
            return true;
        }
        self.map_pages(mapped, &mut pages, rows, true).is_ok()
    }

    /// Asks the pool thread to back rows `[0, rows)`. Returns at once.
    /// While sessions share their state, only rows the account's need
    /// covers are mapped ahead.
    pub fn map_ahead(self: &Arc<Self>, rows: usize) {
        let rows = self.ahead_limit(rows);
        if let Memory::Mapped(mapped) = &self.memory
            && rows > self.backed_rows()
        {
            mapped.pool.map_ahead(self, rows);
        }
    }

    /// `rows` clamped to what map-ahead may back: the session's need, which
    /// may have fallen since a job was queued (a trimmed session).
    pub fn ahead_limit(&self, rows: usize) -> usize {
        let rows = rows.min(self.shape.rows);
        // Only sessions that share their state claim a need; the others map
        // ahead freely, as without accounts.
        match &self.account {
            Some(account) if StateLedger::process().promise_cap() != 0 => rows
                .min(account.rows_for(account.need_tokens(), self.tokens_per_row, self.shape.rows)),
            _ => rows,
        }
    }

    /// Unmaps every page that rows `[0, rows)` of no segment use. Unmapping
    /// waits for all in-flight GPU work on the device: call it only where
    /// nothing reads or writes this region. Pages return to the pool; rows
    /// backed again later map new pages at these addresses behind the remap
    /// barrier.
    pub fn trim_to(&self, rows: usize) {
        let Memory::Mapped(mapped) = &self.memory else {
            return;
        };
        let rows = rows.min(self.shape.rows);
        let mut pages = self.lock();
        let mut release = vec![true; mapped.pages];
        if rows != 0 {
            for segment in 0..self.shape.segments {
                let start = segment * self.stride;
                let end = (start + rows * self.shape.row_bytes).div_ceil(PAGE_BYTES);
                for keep in &mut release[start / PAGE_BYTES..end] {
                    *keep = false;
                }
            }
        }
        if !release
            .iter()
            .zip(&pages.mapped)
            .any(|(&release, &mapped)| release && mapped)
        {
            return;
        }
        RemapBarrier::hold();
        unmap_marked(
            mapped,
            &mut pages,
            &release,
            self.account.as_ref(),
            &self.mapped_bytes,
        );
        RemapBarrier::release();
        // Pages that went need no clear any more.
        let Pages {
            mapped: still_mapped,
            uncleared,
            ..
        } = &mut *pages;
        uncleared.retain(|&p| still_mapped[p]);
        pages.requested_rows = pages.requested_rows.min(rows);
        self.backed_rows
            .store(self.backed_rows().min(rows), Ordering::Release);
    }

    /// Rows of segment `segment` that pages ending at `pages_end_bytes` cover.
    fn covered_rows(&self, pages_end_bytes: usize, segment: usize) -> usize {
        let start = segment * self.stride;
        self.shape
            .rows
            .min(pages_end_bytes.saturating_sub(start) / self.shape.row_bytes)
    }

    fn map_pages(
        &self,
        mapped: &Mapped<B>,
        pages: &mut Pages,
        rows: usize,
        ahead: bool,
    ) -> Result<(), RegionError> {
        let backend = mapped.pool.backend();
        let Some(range) = mapped.range.as_ref() else {
            return Err(RegionError::MapFailed);
        };
        let ledger = StateLedger::process();
        // Pages mapped since the last hipMemSetAccess, made accessible in one
        // call per run.
        let (mut run_begin, mut run_end) = (0usize, 0usize);
        let flush = |begin: &mut usize, end: &mut usize| {
            let ok = *end == *begin || backend.set_access(range, *begin, *end - *begin);
            *begin = 0;
            *end = 0;
            ok
        };
        // Pages an earlier call mapped but could not clear come first.
        let mut recycled = std::mem::take(&mut pages.uncleared);
        let mut backed = self.shape.rows;
        // Every return after a page was mapped keeps what is still owed:
        // the clears of recycled pages, and the barrier of remapped ones.
        macro_rules! fail {
            ($error:expr) => {{
                pages.uncleared = recycled;
                return Err($error);
            }};
        }
        for segment in 0..self.shape.segments {
            let start = segment * self.stride;
            let first = (start + pages.requested_rows * self.shape.row_bytes) / PAGE_BYTES;
            let mut end = (start + rows * self.shape.row_bytes).div_ceil(PAGE_BYTES);
            for p in first..end {
                if pages.mapped[p] {
                    continue;
                }
                // An address that lost a page since the device was last idle
                // reaches its new page only after the barrier. The writer runs
                // it below; the pool's thread, beside running work, stops here
                // and leaves the rest to the writer.
                let dirty = !RemapBarrier::clean(pages.unmapped_at[p]);
                if dirty && ahead {
                    end = p;
                    break;
                }
                // A session under a capped budget maps only what it may
                // charge.
                if let Some(account) = &self.account
                    && !account.on_map(PAGE_BYTES)
                {
                    let _ = flush(&mut run_begin, &mut run_end);
                    fail!(RegionError::Exhausted);
                }
                let Some((page, reused)) = mapped.pool.acquire() else {
                    if let Some(account) = &self.account {
                        account.on_unmap(PAGE_BYTES);
                    }
                    let _ = flush(&mut run_begin, &mut run_end);
                    fail!(RegionError::Exhausted);
                };
                if let Err(page) = backend.map(range, p, page) {
                    mapped.pool.release(page);
                    if let Some(account) = &self.account {
                        account.on_unmap(PAGE_BYTES);
                    }
                    let _ = flush(&mut run_begin, &mut run_end);
                    fail!(RegionError::MapFailed);
                }
                pages.mapped[p] = true;
                if dirty {
                    RemapBarrier::note_remap();
                    pages.remap_owed = true;
                }
                if reused {
                    recycled.push(p);
                }
                ledger.add_mapped(PAGE_BYTES);
                self.mapped_bytes.fetch_add(PAGE_BYTES, Ordering::Relaxed);
                if run_end != p && !flush(&mut run_begin, &mut run_end) {
                    fail!(RegionError::AccessFailed);
                }
                if run_end == run_begin {
                    run_begin = p;
                }
                run_end = p + 1;
            }
            backed = backed.min(self.covered_rows((end * PAGE_BYTES).max(start), segment));
        }
        if !flush(&mut run_begin, &mut run_end) {
            fail!(RegionError::AccessFailed);
        }
        // Remapped pages, also those of an earlier call whose settle was
        // refused (this thread captured a graph), publish no row before the
        // barrier ran. The pool's thread leaves that to the writer.
        if pages.remap_owed {
            if ahead || !mapped.pool.settle_remaps() {
                fail!(RegionError::SettleFailed);
            }
            pages.remap_owed = false;
        }
        // New pages are zero, as the zero-filled buffers they replace were. A
        // recycled page holds another region's rows, possibly of another
        // type: tile reads masked past a frontier must never meet NaN
        // patterns there.
        if !recycled.is_empty() {
            // Device work of this thread's own when it is the pool's.
            let _work = DeviceWorkScope::new();
            if !backend.clear(range, &recycled) {
                fail!(RegionError::ClearFailed);
            }
        }
        pages.requested_rows = backed;
        self.backed_rows.store(backed, Ordering::Release);
        Ok(())
    }
}

/// Unmaps every mapped page marked in `release`, one call per run, and gives
/// the pages back to the pool. A run the backend refuses to unmap stays
/// mapped.
fn unmap_marked<B: StateBackend>(
    mapped: &Mapped<B>,
    pages: &mut Pages,
    release: &[bool],
    account: Option<&Arc<StateAccount>>,
    mapped_bytes: &AtomicUsize,
) {
    let Some(range) = mapped.range.as_ref() else {
        return;
    };
    let backend = mapped.pool.backend();
    let ledger = StateLedger::process();
    let mut p = 0;
    while p < mapped.pages {
        if !release[p] || !pages.mapped[p] {
            p += 1;
            continue;
        }
        let mut end = p + 1;
        while end < mapped.pages && release[end] && pages.mapped[end] {
            end += 1;
        }
        // One call for the run: each call waits for in-flight GPU work.
        let unmapped = backend.unmap(range, p, end - p);
        if unmapped.len() == end - p {
            // The device may go on reaching the old pages through these
            // addresses until it has been idle (RemapBarrier).
            let stamp = RemapBarrier::stamp();
            for page in unmapped {
                mapped.pool.release(page);
            }
            for q in p..end {
                pages.unmapped_at[q] = stamp;
                pages.mapped[q] = false;
                ledger.remove_mapped(PAGE_BYTES);
                mapped_bytes.fetch_sub(PAGE_BYTES, Ordering::Relaxed);
                if let Some(account) = account {
                    account.on_unmap(PAGE_BYTES);
                }
            }
        }
        p = end;
    }
}

impl<B: StateBackend> Drop for Region<B> {
    fn drop(&mut self) {
        let Memory::Mapped(mapped) = &mut self.memory else {
            return;
        };
        let pages = self.pages.get_mut().unwrap_or_else(PoisonError::into_inner);
        // Unmapping waits for all in-flight GPU work on the device; regions
        // end with their sessions, at shutdown or between requests, never
        // mid-pass.
        let all = vec![true; mapped.pages];
        unmap_marked(
            mapped,
            pages,
            &all,
            self.account.as_ref(),
            &self.mapped_bytes,
        );
        // Runs the backend refused to unmap go with the range.
        let left = pages.mapped.iter().filter(|&&mapped| mapped).count();
        let ledger = StateLedger::process();
        ledger.remove_mapped(left * PAGE_BYTES);
        if let Some(account) = &self.account {
            account.on_unmap(left * PAGE_BYTES);
        }
        FREED_AT.store(RemapBarrier::stamp(), Ordering::Release);
        ledger.remove_reserved(mapped.reserved_bytes);
        // The backend frees the addresses.
        drop(mapped.range.take());
    }
}
