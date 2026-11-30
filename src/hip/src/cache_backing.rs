//! HIP backing of the component cache (gufo-cache): pinned host pages,
//! transfer streams and the copies between device memory and those pages
//! (`src/core/hip/{committed_backing,transfer_pool,staging,snapshot_copy}`).
//!
//! The cache's policy (segments, growth, accounting) is safe code in
//! gufo-cache; this module holds only what needs the HIP runtime:
//!
//! * [`PinnedPages`]: anonymous base pages (no transparent huge pages),
//!   populated and registered with HIP when committed, unregistered and
//!   unmapped on a release thread when the last holder drops them. When
//!   registration is refused they stay pageable host memory. At process
//!   exit releases stop before HIP tears itself down, and the kernel
//!   reclaims the pages. The host reads and writes them only through
//!   [`Memory::read`] and [`Memory::write`], which refuse a range a device
//!   transfer is using, so no Rust reference ever aliases memory a DMA
//!   engine writes.
//! * [`TransferPool`]: streams and events created up front (Gufo #1108); a
//!   [`TransferStream`] lease accepts one transfer and its completion. A
//!   pool may share fewer FIFO streams between its leases, each fenced by
//!   its own event (Gufo #1195). Failed leases and streams are quarantined.
//!   A pool may create its streams at a HIP stream priority and give each
//!   lease a fence on the device's copy engine ([`crate::copy_engine`], Gufo
//!   #1251, #1291): a lease acquired on the engine copies settled restores
//!   ([`TransferStream::upload_settled`]) there wherever the engine reaches
//!   both sides, outside every stream, and its completion waits for that
//!   fence. [`StreamClasses`] are the restore and disk-write pools of a
//!   component cache.
//! * Copies: a copy from or into memory of an execution stream (`home`)
//!   starts after the work queued on `home` so far, and `home` waits for it
//!   before running anything queued later, like a [`Fork`](crate::Fork).
//!   Rows an adapter lends as [`DeviceRows`] are settled when lent (their
//!   stream was synchronized after their writers, [`Settled`]), so copies
//!   read them without waiting; lent ranges of one allocation join into one
//!   copy. That their bytes do not change while a transfer reads them is the
//!   cache's guard contract (a reader pin holds off the overwrite). Every
//!   copy keeps its memory allocated until its completion settles.
//! * Snapshot copies: copies with registered pages use Gufo's snapshot kernel
//!   (`shim/snapshot_copy.hip`, verbatim) on the pages' device alias when
//!   16-byte aligned and at least 4 KiB, as Gufo's `CopySnapshotToHost` and
//!   `CopySnapshotToDevice` do; pageable pages, short or unaligned ranges,
//!   rows another slot lends and observed rows keep `hipMemcpyAsync`.
//!   [`TransferStream::plain_copies`] opts out for a model whose Gufo adapter
//!   copies plainly. [`TransferStream::bind`] (Gufo `BindTo`) queues a
//!   restore's copies on the destination's home stream instead of a pool
//!   stream joined to it by events.
//! * [`CopyRuns`]: copies between memory of one stream and registered pages
//!   that a model's gather kernel performs in one launch on that stream
//!   (`launch.toml` kind `copy_runs`). This module checks every run and
//!   writes the descriptors, which the kernel reads in place from one of
//!   two pinned host regions through their device alias (no upload, as in
//!   the extension); a region is written again only after the gather that
//!   last read it completed. The launch's completion keeps the memory and
//!   the pages' accesses until it settles.
//!
//! A region never spans two [`PinnedPages`], and each is one registration,
//! so a copy never crosses a registration boundary (Gufo #1117).

use std::any::Any;
use std::ffi::c_void;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use gufo_cache::backing::{PageProvider, resolve};
use gufo_cache::resources::{
    BackingProvider, ComponentCacheHooks, ComponentCacheResources, CopyRows, StagingAllocator,
};
use gufo_cache::{
    Adapter, Completion, CompletionSignal, Memory, Region, ResourceLedger, TransferResult,
};
use gufo_mem::{PAGE_BYTES, ParkedPage, RemapBarrier, SharedRowsView};

use crate::copy_engine::{CopyEngine, EngineFence, copy_reachable, engine_readable};
use crate::deferred;
use crate::error::{HipError, check};
use crate::lendable::StatePageMemory;
use crate::memory::{Allocation, DeviceSlice, DeviceSliceMut, PinnedBuffer};
use crate::stream::{Event, Stream, StreamInner, device_memory};
use crate::sys;
use crate::vmm::HipStateBackend;

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// A HIP failure as a cache error.
pub fn cache_error(error: HipError) -> gufo_cache::Error {
    gufo_cache::Error::Runtime(error.to_string())
}

/// Bytes one population call of [`PinnedPages::commit`] faults at most
/// (C++ `piece` in `CommittedRange::Populate`).
const POPULATE_PIECE: usize = 64 << 10;

fn page_size() -> usize {
    // SAFETY: sysconf has no preconditions.
    let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    usize::try_from(page)
        .ok()
        .filter(|&page| page > 0)
        .unwrap_or(4096)
}

/// Host and device accesses to ranges of one memory: reads share, writes
/// are exclusive.
#[derive(Default)]
struct Accesses {
    list: Vec<(usize, usize, bool, u64)>,
    next: u64,
}

impl Accesses {
    fn acquire(&mut self, start: usize, end: usize, write: bool) -> Option<u64> {
        let conflict = self
            .list
            .iter()
            .any(|&(s, e, w, _)| s < end && start < e && (w || write));
        if conflict {
            return None;
        }
        self.next += 1;
        self.list.push((start, end, write, self.next));
        Some(self.next)
    }

    fn release(&mut self, id: u64) {
        self.list.retain(|&(_, _, _, access)| access != id);
    }
}

/// Committed host pages for cache payloads and staging.
pub struct PinnedPages {
    host: NonNull<u8>,
    mapped: usize,
    len: usize,
    registered: bool,
    /// The device alias of `host` (`hipHostGetDevicePointer`) while
    /// registered; zero when unregistered or the lookup failed. One
    /// registration maps the whole range contiguously.
    alias: usize,
    accesses: Mutex<Accesses>,
}

// SAFETY: the pages are plain host memory owned by this object; every access
// to their bytes goes through `accesses`, which excludes conflicting host and
// device accesses across threads.
unsafe impl Send for PinnedPages {}
// SAFETY: as above.
unsafe impl Sync for PinnedPages {}

impl PinnedPages {
    /// At least `bytes` of zeroed, populated base pages, registered with HIP
    /// when `pin` (`hipHostRegister`; while no graph is captured). A refused
    /// registration leaves pageable pages; a failed population unmaps them.
    pub fn commit(bytes: usize, pin: bool) -> Result<Arc<Self>, HipError> {
        let page = page_size();
        let mapped = bytes
            .max(1)
            .checked_next_multiple_of(page)
            .ok_or(HipError::refused("cache backing size overflow"))?;
        // SAFETY: a new private anonymous mapping at an address the kernel
        // chooses; nothing else maps it.
        let raw = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                mapped,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if raw == libc::MAP_FAILED {
            return Err(HipError::refused("mmap of cache backing failed"));
        }
        let host = NonNull::new(raw.cast::<u8>()).ok_or(HipError::refused("mmap returned null"))?;
        let unmap = |host: NonNull<u8>| {
            // SAFETY: the mapping created above, unmapped once on failure.
            unsafe {
                libc::munmap(host.as_ptr().cast(), mapped);
            }
        };
        // Base pages only: a registered range must not be collapsed into
        // huge pages behind HIP's back. Population commits every page now,
        // not on a later transfer's first touch.
        // SAFETY: advice on the mapping created above.
        unsafe { libc::madvise(raw, mapped, libc::MADV_NOHUGEPAGE) };
        // A population call holds the process's mapping lock while it faults,
        // and every mmap of another thread waits for it: one call per 128 MiB
        // segment held it ~10 ms, and the request running beside the growth
        // ahead of a prefill waited that long for each module load and
        // allocation. Bounded pieces, as C++ `CommittedRange::Populate`
        // (`src/core/platform/pages_posix.cpp`); its split across threads
        // starts at 256 MiB, which the 128 MiB segments never reach.
        let mut populated = 0;
        for offset in (0..mapped).step_by(POPULATE_PIECE) {
            // SAFETY: advice on a range inside the mapping created above.
            populated = unsafe {
                libc::madvise(
                    raw.cast::<u8>().add(offset).cast(),
                    POPULATE_PIECE.min(mapped - offset),
                    libc::MADV_POPULATE_WRITE,
                )
            };
            if populated != 0 {
                break;
            }
        }
        if populated != 0 {
            if std::io::Error::last_os_error().raw_os_error() != Some(libc::EINVAL) {
                unmap(host);
                return Err(HipError::refused("cannot populate cache backing pages"));
            }
            // Kernels before 5.14 lack MADV_POPULATE_WRITE: touch each page.
            for offset in (0..mapped).step_by(page) {
                // SAFETY: within the mapping, which only this function sees.
                unsafe { host.as_ptr().add(offset).write_volatile(0) };
            }
        }
        let registered = pin
            && match deferred::exclusive("hipHostRegister") {
                Ok(_exclusive) => {
                    // SAFETY: a live mapping of `mapped` bytes, registered
                    // once and unregistered when released.
                    let status = unsafe { sys::hipHostRegister(raw, mapped, 0) };
                    check(status, "hipHostRegister").is_ok()
                }
                Err(_) => false,
            };
        let mut alias = std::ptr::null_mut::<c_void>();
        if registered {
            // SAFETY: valid out-pointer and memory registered above.
            let status = unsafe { sys::hipHostGetDevicePointer(&mut alias, raw, 0) };
            if check(status, "hipHostGetDevicePointer").is_err() {
                alias = std::ptr::null_mut();
            }
        }
        Ok(Arc::new(Self {
            host,
            mapped,
            len: bytes,
            registered,
            alias: alias as usize,
            accesses: Mutex::new(Accesses::default()),
        }))
    }

    /// Registered with HIP (page-locked); false for the pageable fallback.
    pub fn is_registered(&self) -> bool {
        self.registered
    }

    fn range(&self, offset: usize, len: usize) -> gufo_cache::Result<usize> {
        offset
            .checked_add(len)
            .filter(|&end| end <= self.len)
            .ok_or(gufo_cache::Error::InvalidArgument(
                "access exceeds the pages",
            ))
    }

    fn access(
        self: &Arc<Self>,
        offset: usize,
        len: usize,
        write: bool,
    ) -> gufo_cache::Result<Access> {
        let end = self.range(offset, len)?;
        let id =
            lock(&self.accesses)
                .acquire(offset, end, write)
                .ok_or(gufo_cache::Error::Logic(
                    "cache memory is in use by a transfer",
                ))?;
        Ok(Access {
            pages: self.clone(),
            id,
        })
    }

    /// A host access of the range, released on drop (also on unwind).
    fn host_access(
        &self,
        offset: usize,
        len: usize,
        write: bool,
    ) -> gufo_cache::Result<HostAccess<'_>> {
        let end = self.range(offset, len)?;
        let id =
            lock(&self.accesses)
                .acquire(offset, end, write)
                .ok_or(gufo_cache::Error::Logic(
                    "cache memory is in use by a transfer",
                ))?;
        Ok(HostAccess {
            accesses: &self.accesses,
            id,
        })
    }

    /// The host address of byte `offset`; only for submitting a transfer
    /// that holds an [`Access`] of the range.
    fn address(&self, offset: usize) -> *mut u8 {
        self.host.as_ptr().wrapping_add(offset)
    }
}

/// One access to a range of [`PinnedPages`], released on drop.
struct Access {
    pages: Arc<PinnedPages>,
    id: u64,
}

impl Drop for Access {
    fn drop(&mut self) {
        lock(&self.pages.accesses).release(self.id);
    }
}

struct HostAccess<'a> {
    accesses: &'a Mutex<Accesses>,
    id: u64,
}

impl Drop for HostAccess<'_> {
    fn drop(&mut self) {
        lock(self.accesses).release(self.id);
    }
}

impl Memory for PinnedPages {
    fn len(&self) -> usize {
        self.len
    }

    fn is_host(&self) -> bool {
        true
    }

    fn is_pinned(&self) -> bool {
        self.registered
    }

    fn read(&self, offset: usize, len: usize, f: &mut dyn FnMut(&[u8])) -> gufo_cache::Result<()> {
        let _access = self.host_access(offset, len, false)?;
        // SAFETY: `len` bytes of the live mapping; the read access excludes
        // any write by the host or a device transfer until it is released.
        let bytes = unsafe { std::slice::from_raw_parts(self.address(offset), len) };
        f(bytes);
        Ok(())
    }

    fn write(
        &self,
        offset: usize,
        len: usize,
        f: &mut dyn FnMut(&mut [u8]),
    ) -> gufo_cache::Result<()> {
        let _access = self.host_access(offset, len, true)?;
        // SAFETY: as in `read`; the write access excludes every other access
        // to the range, so this is the only view of it.
        let bytes = unsafe { std::slice::from_raw_parts_mut(self.address(offset), len) };
        f(bytes);
        Ok(())
    }
}

impl Drop for PinnedPages {
    fn drop(&mut self) {
        // Every transfer holds the pages, so no access remains; a leftover
        // one would be a bug, and leaking beats unmapping memory in use.
        if !lock(&self.accesses).list.is_empty() {
            return;
        }
        release_pages(PagesRelease {
            address: self.host.as_ptr() as usize,
            bytes: self.mapped,
            registered: self.registered,
        });
    }
}

struct PagesRelease {
    address: usize,
    bytes: usize,
    registered: bool,
}

enum Release {
    Pages(PagesRelease),
    Flush(mpsc::Sender<()>),
}

/// Unregistering may synchronise the device and must not run during a graph
/// capture, so released pages go to a thread of their own rather than
/// stalling whoever dropped the last payload.
static RELEASER: Mutex<Option<mpsc::Sender<Release>>> = Mutex::new(None);

/// Set by [`stop_releases_at_exit`]. HIP tears itself down after the exit
/// handlers (`_dl_fini`), and a release still running then called into
/// freed runtime state (SIGSEGV in the release thread as every server with
/// a component cache exited); from now on releases leave the pages to the
/// kernel, which reclaims them with the process.
static EXITING: AtomicBool = AtomicBool::new(false);

/// How long the exit handler waits for the release under way, which may be
/// waiting for a capture to end.
const EXIT_WAIT: Duration = Duration::from_secs(10);

/// The exit handler registered with the release thread: stops further
/// releases and waits for the one under way, before HIP's teardown.
extern "C" fn stop_releases_at_exit() {
    EXITING.store(true, Ordering::SeqCst);
    if let Some(sender) = lock(&RELEASER).clone() {
        let (done, wait) = mpsc::channel();
        if sender.send(Release::Flush(done)).is_ok() {
            let _ = wait.recv_timeout(EXIT_WAIT);
        }
    }
}

fn release_now(release: PagesRelease) {
    if EXITING.load(Ordering::SeqCst) {
        return;
    }
    if release.registered {
        // Waits until no capture runs. Only the fallback without a release
        // thread runs on a thread that may capture, where it is refused:
        // the pages are leaked rather than unregistered inside a capture.
        let Ok(_exclusive) = deferred::exclusive("hipHostUnregister") else {
            return;
        };
        // SAFETY: registered once by `PinnedPages::commit`; no transfer uses
        // the pages any more.
        unsafe {
            let _ = sys::hipHostUnregister(release.address as *mut c_void);
        }
    }
    // SAFETY: the mapping of `bytes` that `PinnedPages::commit` created,
    // unmapped once; no view of it outlives its owner.
    unsafe {
        libc::munmap(release.address as *mut c_void, release.bytes);
    }
}

fn releaser() -> Option<mpsc::Sender<Release>> {
    let mut sender = lock(&RELEASER);
    if sender.is_none() {
        let (tx, rx) = mpsc::channel::<Release>();
        let spawned = std::thread::Builder::new()
            .name("cache-page-release".into())
            .spawn(move || {
                for release in rx {
                    match release {
                        Release::Pages(pages) => release_now(pages),
                        Release::Flush(done) => {
                            let _ = done.send(());
                        }
                    }
                }
            });
        if spawned.is_ok() {
            // SAFETY: the handler takes no arguments, cannot unwind and
            // touches only this module's statics. Exit handlers run in
            // reverse order of registration and all of them before
            // `_dl_fini`, where HIP tears itself down.
            unsafe {
                libc::atexit(stop_releases_at_exit);
            }
            *sender = Some(tx);
        }
    }
    sender.clone()
}

fn release_pages(release: PagesRelease) {
    match releaser() {
        Some(sender) => {
            if let Err(mpsc::SendError(Release::Pages(release))) =
                sender.send(Release::Pages(release))
            {
                release_now(release);
            }
        }
        None => release_now(release),
    }
}

/// Waits until every page release queued so far has been carried out.
pub fn flush_page_releases() {
    if let Some(sender) = lock(&RELEASER).clone() {
        let (done, wait) = mpsc::channel();
        if sender.send(Release::Flush(done)).is_ok() {
            let _ = wait.recv();
        }
    }
}

/// Pages for the cache's backing pool: pinned, or pageable when
/// registration is refused (or `pin` is false).
#[derive(Debug, Clone, Copy)]
pub struct PinnedPageProvider {
    pub pin: bool,
}

impl PageProvider for PinnedPageProvider {
    fn commit(&self, bytes: usize) -> gufo_cache::Result<Arc<dyn Memory>> {
        let pages = PinnedPages::commit(bytes, self.pin).map_err(cache_error)?;
        Ok(pages)
    }

    fn device_heap_free(&self) -> Option<usize> {
        device_memory().ok().map(|(free, _)| free)
    }
}

/// Disk staging: one pinned host allocation, zeroed and committed.
pub fn pinned_staging() -> StagingAllocator {
    Arc::new(|bytes| {
        let pages = PinnedPages::commit(bytes, true).map_err(cache_error)?;
        Ok(Region::new(pages))
    })
}

/// Proof that the work queued on a stream until the proof was made has
/// finished: the host synchronized the stream (Gufo's
/// `hipStreamSynchronize(arena.stream)` before `BorrowRowsView`). It names
/// the stream only; whoever holds it promises that no work writing the rows
/// it lends was queued on that stream since, as an adapter does for the
/// slot a capture holds ([`Adapter::begin_capture`]).
#[derive(Debug)]
pub struct Settled {
    stream: u64,
}

impl Settled {
    /// Synchronizes `stream` on the host. Refused while it records a graph.
    pub fn new(stream: &Stream) -> Result<Self, HipError> {
        stream.synchronize()?;
        Ok(Self {
            stream: stream.id(),
        })
    }

    /// Waits on the host for `fence`, without its stream: the proof covers
    /// the work queued on the fence's stream until its recording, and the
    /// holder promises, as for [`Settled::new`], that no work writing the
    /// rows it lends was queued on that stream since. Refused without a
    /// recording.
    pub fn after(fence: &crate::StreamFence) -> Result<Self, HipError> {
        Ok(Self {
            stream: fence.synchronize()?,
        })
    }

    /// The stream that was synchronized.
    pub fn stream(&self) -> u64 {
        self.stream
    }
}

/// Completed rows of an execution stream that an adapter lends to the cache
/// ([`Adapter::borrow_rows_view`], Gufo `BorrowRowsView`): a settled range
/// of one device allocation. The rows' writers finished before the lend
/// ([`Settled`]), so transfers read them without waiting for any stream.
/// The memory stays allocated while a region of it lives; that it is not
/// overwritten meanwhile is the cache's mutation-guard contract.
///
/// Rows lent from adjacent ranges of one allocation join into one region
/// ([`Memory::extent`]), so a restore copies a slot's lent chunks of a
/// component with one transfer, as Gufo joins borrowed rows of one owner.
/// A joined region covers exactly the lent ranges it was joined from: no
/// region of lent rows reaches bytes that were not lent.
///
/// Rows a checkpoint keeps in a session page (Gufo #1308) are device rows
/// too, at their address in the park ([`DeviceRows::is_parked`]): written
/// and settled before they were shared, and never written again (a session
/// that writes shared rows takes a page of its own first).
pub struct DeviceRows {
    /// Keeps the memory mapped while the rows live.
    keeper: RowsKeeper,
    address: usize,
    len: usize,
}

enum RowsKeeper {
    /// Rows of a device allocation of an execution stream.
    Allocation(Arc<Allocation>),
    /// Rows in a page of the park: the view holds the page at its address;
    /// the cache's accounting goes with the payload.
    Parked {
        _view: SharedRowsView,
        _keep: gufo_cache::resources::ShareKeep,
    },
}

impl DeviceRows {
    /// Lends `rows`, memory of the stream `settled` synchronized after their
    /// writers, as a cache region. Refused for memory of another stream and
    /// for memory a fork hands over to (or lends to) its side stream, whose
    /// writers the proof does not cover.
    pub fn lend(rows: DeviceSlice<'_, u8>, settled: &Settled) -> Result<Region, HipError> {
        if rows.allocation().home_stream() != Some(settled.stream)
            || rows.home_stream() != Some(settled.stream)
        {
            return Err(HipError::refused("rows of another stream"));
        }
        Ok(Region::new(Arc::new(Self {
            keeper: RowsKeeper::Allocation(rows.allocation().clone()),
            address: rows.address(),
            len: rows.len(),
        })))
    }

    /// The rows of `view`, which the park of this process's state pages
    /// keeps, as a cache region holding `keep` while it lives. Refused for a
    /// view that is not a parked page's, or whose bytes leave that page: the
    /// page stays mapped, and readable, while the view lives.
    fn parked(view: SharedRowsView, keep: gufo_cache::resources::ShareKeep) -> Option<Region> {
        let parked = view
            .owner()
            .as_ref()
            .downcast_ref::<ParkedPage<HipStateBackend>>()?;
        let (address, len) = (view.address(), view.bytes());
        let end = address.checked_add(len)?;
        if len == 0 || address < parked.address() || end > parked.address() + PAGE_BYTES {
            return None;
        }
        Some(Region::new(Arc::new(Self {
            keeper: RowsKeeper::Parked {
                _view: view,
                _keep: keep,
            },
            address,
            len,
        })))
    }

    /// Rows a checkpoint keeps in the park (device-only memory).
    pub fn is_parked(&self) -> bool {
        matches!(self.keeper, RowsKeeper::Parked { .. })
    }

    /// The device address of the first byte.
    pub fn address(&self) -> usize {
        self.address
    }
}

/// The device address of `region`'s first byte when it is device rows
/// ([`DeviceRows`]): a slot's lent rows, or rows a checkpoint keeps in the
/// park, whose pages a restore may map instead of copying them.
pub fn device_rows_address(region: &Region) -> Option<usize> {
    let rows = device_rows(region)?;
    (region.offset() + region.len() <= rows.len).then(|| rows.address + region.offset())
}

impl Memory for DeviceRows {
    fn len(&self) -> usize {
        self.len
    }

    fn is_host(&self) -> bool {
        false
    }

    fn read(&self, _: usize, _: usize, _: &mut dyn FnMut(&[u8])) -> gufo_cache::Result<()> {
        Err(gufo_cache::Error::Logic("device rows have no host bytes"))
    }

    fn write(&self, _: usize, _: usize, _: &mut dyn FnMut(&mut [u8])) -> gufo_cache::Result<()> {
        Err(gufo_cache::Error::Logic("device rows have no host bytes"))
    }

    /// The allocation, and these rows' device address in it; parked rows
    /// join nothing.
    fn extent(&self) -> Option<(u64, usize)> {
        match &self.keeper {
            RowsKeeper::Allocation(allocation) => Some((allocation.id(), self.address)),
            RowsKeeper::Parked { .. } => None,
        }
    }

    fn join(
        &self,
        first: std::ops::Range<usize>,
        next: &dyn Memory,
        second: std::ops::Range<usize>,
    ) -> Option<Arc<dyn Memory>> {
        let any: &dyn Any = next;
        let next = any.downcast_ref::<Self>()?;
        let (RowsKeeper::Allocation(allocation), RowsKeeper::Allocation(next_allocation)) =
            (&self.keeper, &next.keeper)
        else {
            return None;
        };
        let adjacent = first.start <= first.end
            && first.end <= self.len
            && second.start <= second.end
            && second.end <= next.len
            && Arc::ptr_eq(allocation, next_allocation)
            && self.address.checked_add(first.end) == next.address.checked_add(second.start);
        adjacent.then(|| {
            Arc::new(Self {
                keeper: RowsKeeper::Allocation(allocation.clone()),
                address: self.address + first.start,
                len: first.len() + second.len(),
            }) as Arc<dyn Memory>
        })
    }
}

/// Session pages the cache keeps for checkpoints where the process's state
/// pages can be shared (Gufo #1308's `CreateSharedRows` in
/// `CreateHipComponentCacheResources`), or `None`.
fn shared_rows_backing() -> Option<gufo_cache::resources::SharedRowsBacking> {
    let rows = gufo_mem::create_shared_rows()?;
    let share = {
        let rows = rows.clone();
        Arc::new(
            move |view: &Region, keep: gufo_cache::resources::ShareKeep| -> Option<Region> {
                // Rows a slot lends in place: their address in the session's
                // region.
                let lent = device_rows(view)?;
                if lent.is_parked() {
                    return None;
                }
                let address = device_rows_address(view)?;
                DeviceRows::parked(rows.share(address, view.len())?, keep)
            },
        ) as gufo_cache::resources::ShareView
    };
    let device_only =
        Arc::new(|region: &Region| device_rows(region).is_some_and(|rows| rows.is_parked()))
            as gufo_cache::resources::DeviceOnly;
    Some(gufo_cache::resources::SharedRowsBacking {
        rows,
        share,
        device_only,
        copy_device_only: crate::copy_engine::device_copy_engine().map(copy_device_only),
    })
}

/// Copies device-only rows (parked rows) into host staging on the copy
/// engine and waits (Gufo #1308's `copy_device_only`): a disk write's copy
/// on its stream completes only behind the decode rounds that share its
/// queue (2.2 GB took 6-13 s beside a decoder upstream). False, copying
/// nothing, where the engine does not reach both sides at their addresses
/// or refuses: the writer then copies through its stream. The copy is
/// device work of this thread's own for the remap barrier.
fn copy_device_only(engine: CopyEngine) -> gufo_cache::resources::CopyDeviceOnly {
    Arc::new(move |source: &Region, destination: &Region| -> bool {
        thread_local! {
            static FENCE: std::cell::RefCell<Option<EngineFence>> = const { std::cell::RefCell::new(None) };
        }
        let Some(rows) = device_rows(source) else {
            return false;
        };
        let Some(from) = device_rows_address(source) else {
            return false;
        };
        if !rows.is_parked() || source.len() != destination.len() {
            return false;
        }
        let Ok((host, access)) = host_side(destination, true) else {
            return false;
        };
        let (to, bytes) = (host.host as usize, source.len());
        if bytes == 0 {
            return true;
        }
        if engine_readable(from, bytes) < bytes || engine_readable(to, bytes) < bytes {
            return false;
        }
        FENCE.with(|fence| {
            let mut fence = fence.borrow_mut();
            if fence.is_none() {
                *fence = EngineFence::new(&engine).ok();
            }
            let Some(fence) = fence.as_ref() else {
                return false;
            };
            // Device work of this thread's own, for the remap barrier.
            let _work = gufo_mem::DeviceWorkScope::new();
            // SAFETY: the engine reaches both ranges at these addresses
            // (checked); they are `bytes` long and stay mapped until the
            // wait below: the source is parked rows that `rows` keeps and
            // nothing writes, the destination host pages under the write
            // access `access` holds.
            let queued = unsafe { fence.copy(to as *mut u8, from as *const u8, bytes) };
            if queued {
                fence.wait();
            }
            drop(access);
            queued
        })
    })
}

/// A native transfer stream. In a shared pool several leases queue on it
/// in FIFO order; a failure on it quarantines every lease mapped to it.
struct Lane {
    stream: sys::HipStream,
    failed: AtomicBool,
}

/// One lease's events: its completion fence and, in an exclusive pool, the
/// events that order its stream after and before an execution stream (null
/// in a shared pool, whose ordered transfers run on their execution stream).
struct Events {
    done: sys::HipEvent,
    fork: sys::HipEvent,
    join: sys::HipEvent,
}

struct PoolState {
    lanes: Vec<Lane>,
    events: Vec<Events>,
    /// Fewer lanes than leases: leases share lanes and fence with events.
    shared: bool,
    /// A lease failed since creation (Gufo `degraded`).
    degraded: AtomicBool,
    /// Per lease: leased, quarantined.
    status: Mutex<Vec<(bool, bool)>>,
    /// The copy engine that engine leases copy on (Gufo #1291), and one
    /// fence on it per lease. Every lease drains its fence before its slot
    /// returns, so the fences go with the pool.
    engine: Option<CopyEngine>,
    fences: Vec<EngineFence>,
}

// SAFETY: HIP stream and event handles may be used from any thread; the
// leases order each event's use and the lanes are FIFO queues.
unsafe impl Send for PoolState {}
// SAFETY: as above; `status` is behind a mutex, the flags are atomic.
unsafe impl Sync for PoolState {}

impl Drop for PoolState {
    fn drop(&mut self) {
        // SAFETY: handles created by `TransferPool::with_lanes` (null when
        // not created), destroyed once after their last lease drained.
        unsafe {
            for lane in &self.lanes {
                let _ = sys::hipStreamSynchronize(lane.stream);
                let _ = sys::hipStreamDestroy(lane.stream);
            }
            for events in &self.events {
                for event in [events.done, events.fork, events.join] {
                    if !event.is_null() {
                        let _ = sys::hipEventDestroy(event);
                    }
                }
            }
        }
    }
}

/// Nonblocking transfer streams with their events, created up front. A
/// lease accepts one transfer; it returns to the pool once both its stream
/// and its completion are released. Failed leases are quarantined.
#[derive(Clone)]
pub struct TransferPool {
    state: Arc<PoolState>,
}

impl TransferPool {
    /// `capacity` leases, each with an exclusive stream.
    pub fn new(capacity: usize) -> Result<Self, HipError> {
        Self::with_lanes(capacity, capacity)
    }

    /// `capacity` leases over `native_streams` FIFO streams created up
    /// front (Gufo #1195): lease `i` queues on stream `i % native_streams`.
    /// With fewer streams than leases, a lease's waits stop at its own
    /// event (with system-scope release), never at another lease's later
    /// work on the same stream, and its ordered transfers run on their
    /// execution stream (see [`TransferStream::download`]), so a stream
    /// carries only copies that wait for nothing but earlier copies on it.
    /// A failure on a stream quarantines every lease mapped to it. Equal
    /// counts keep exclusive streams, as [`new`](Self::new).
    pub fn with_lanes(capacity: usize, native_streams: usize) -> Result<Self, HipError> {
        Self::with_priority(capacity, native_streams, 0, None)
    }

    /// [`with_lanes`](Self::with_lanes) whose native streams have the HIP
    /// stream `priority` when it is nonzero (lower is greater; -1 is the
    /// greatest on gfx1151), and, with an `engine`, a fence on it for each
    /// lease, so that leases acquired on the engine
    /// ([`try_acquire_engine`](Self::try_acquire_engine)) copy there (Gufo
    /// #1251, #1291).
    pub fn with_priority(
        capacity: usize,
        native_streams: usize,
        priority: i32,
        engine: Option<CopyEngine>,
    ) -> Result<Self, HipError> {
        if capacity == 0 || native_streams == 0 || native_streams > capacity {
            return Err(HipError::refused("invalid transfer pool resource counts"));
        }
        crate::stream::require_build_runtime()?;
        let shared = native_streams < capacity;
        let mut state = PoolState {
            lanes: Vec::with_capacity(native_streams),
            events: Vec::with_capacity(capacity),
            shared,
            degraded: AtomicBool::new(false),
            status: Mutex::new(vec![(false, false); capacity]),
            engine,
            fences: Vec::with_capacity(capacity),
        };
        let flags = if shared {
            sys::HIP_EVENT_DISABLE_TIMING | sys::HIP_EVENT_RELEASE_TO_SYSTEM
        } else {
            sys::HIP_EVENT_DISABLE_TIMING
        };
        // A partial failure is cleaned up by `state`'s drop.
        for i in 0..capacity {
            if i < native_streams {
                let mut stream = std::ptr::null_mut();
                let status = if priority == 0 {
                    // SAFETY: valid out-pointer.
                    unsafe {
                        sys::hipStreamCreateWithFlags(&mut stream, sys::HIP_STREAM_NON_BLOCKING)
                    }
                } else {
                    // SAFETY: valid out-pointer.
                    unsafe {
                        sys::hipStreamCreateWithPriority(
                            &mut stream,
                            sys::HIP_STREAM_NON_BLOCKING,
                            priority,
                        )
                    }
                };
                check(
                    status,
                    if priority == 0 {
                        "hipStreamCreateWithFlags"
                    } else {
                        "hipStreamCreateWithPriority"
                    },
                )?;
                state.lanes.push(Lane {
                    stream,
                    failed: AtomicBool::new(false),
                });
            }
            state.events.push(Events {
                done: std::ptr::null_mut(),
                fork: std::ptr::null_mut(),
                join: std::ptr::null_mut(),
            });
            let events = state.events.last_mut().expect("pushed");
            let wanted = if shared { 1 } else { 3 };
            for event in [&mut events.done, &mut events.fork, &mut events.join]
                .into_iter()
                .take(wanted)
            {
                // SAFETY: valid out-pointer.
                let status = unsafe { sys::hipEventCreateWithFlags(event, flags) };
                check(status, "hipEventCreateWithFlags")?;
            }
            if let Some(engine) = &state.engine {
                state.fences.push(EngineFence::new(engine)?);
            }
        }
        Ok(Self {
            state: Arc::new(state),
        })
    }

    pub fn capacity(&self) -> usize {
        self.state.events.len()
    }

    /// The native streams the leases queue on.
    pub fn native_streams(&self) -> usize {
        self.state.lanes.len()
    }

    /// Whether leases can copy on a copy engine (Gufo `HasEngine`).
    pub fn has_engine(&self) -> bool {
        self.state.engine.is_some()
    }

    /// A free, healthy lease; `None` when every lease is taken or
    /// quarantined. A shared pool exhausted after any quarantine returns a
    /// stream that refuses every transfer instead, so its consumers fail
    /// rather than wait for lost capacity. Creates no HIP object.
    pub fn try_acquire(&self) -> Option<TransferStream> {
        self.acquire(false)
    }

    /// [`try_acquire`](Self::try_acquire) of a lease that copies on the
    /// pool's copy engine where the pool has one, else a plain lease (Gufo
    /// `TryAcquire(true)`). Only [`TransferStream::upload_settled`] copies
    /// there; transfers ordered against an execution stream keep HIP
    /// streams.
    pub fn try_acquire_engine(&self) -> Option<TransferStream> {
        self.acquire(true)
    }

    fn acquire(&self, on_engine: bool) -> Option<TransferStream> {
        let mut status = lock(&self.state.status);
        let lanes = self.state.lanes.len();
        let index = status.iter().enumerate().position(|(i, &(busy, failed))| {
            !busy && !failed && !self.state.lanes[i % lanes].failed.load(Ordering::Acquire)
        });
        let lost = match index {
            Some(index) => {
                status[index].0 = true;
                false
            }
            None if self.state.shared && self.state.degraded.load(Ordering::Acquire) => true,
            None => return None,
        };
        Some(TransferStream {
            snapshot: true,
            kernel_copies: 0,
            engine_copies: 0,
            lease: Arc::new(Lease {
                state: self.state.clone(),
                index: index.unwrap_or(0),
                failed: AtomicBool::new(lost),
                lost,
                on_engine: on_engine && !lost && self.state.engine.is_some(),
                engine_used: AtomicBool::new(false),
                fence: Mutex::new(Fence::default()),
                working: AtomicBool::new(false),
            }),
            sealed: false,
            keep: Vec::new(),
            bound: false,
            home: None,
        })
    }

    /// The pool as the cache's stream lease.
    pub fn lease(&self) -> gufo_cache::StreamLease {
        let pool = self.clone();
        Arc::new(move || {
            pool.try_acquire()
                .map(|stream| Box::new(stream) as Box<dyn gufo_cache::Stream>)
        })
    }

    /// The pool as the cache's stream lease, leasing on the copy engine
    /// while `on_engine()` holds on the leasing thread (Gufo
    /// `TryAcquire(cache::CopyingBesideDecode())`).
    pub fn engine_lease(&self, on_engine: fn() -> bool) -> gufo_cache::StreamLease {
        let pool = self.clone();
        Arc::new(move || {
            pool.acquire(on_engine())
                .map(|stream| Box::new(stream) as Box<dyn gufo_cache::Stream>)
        })
    }
}

/// Restore leases of a component cache (Gufo #1251). A restore's copies
/// submit in milliseconds but completed only after other sessions' captures
/// and persistence queued on the shared FIFO streams (up to 2.9 s measured;
/// 2.47 GB in 31 ms on the restore streams).
pub const RESTORE_LEASES: usize = 16;
/// The native streams the restore leases share.
pub const RESTORE_STREAMS: usize = 2;
/// The restore streams' HIP priority: the greatest on gfx1151.
pub const RESTORE_PRIORITY: i32 = -1;
/// Disk-persistence leases, on a stream of their own so that writes never
/// queue in front of a restore or a capture (Gufo #1251).
pub const BACKGROUND_LEASES: usize = 8;
/// The native streams the disk-persistence leases share.
pub const BACKGROUND_STREAMS: usize = 1;

/// The stream classes of a component cache beside its shared pool (Gufo
/// `restore` and `background` in `CreateHipComponentCacheResources`).
#[derive(Clone)]
pub struct StreamClasses {
    /// Foreground restores. With a copy engine, restores beside decode
    /// lease on it ([`TransferPool::engine_lease`], Gufo #1291): on these
    /// streams each copy waited behind a whole decode graph, as HIP pools
    /// them onto the executor's hardware queue (2.2 GB took 2.6 s beside
    /// decode, 0.25 s inline). Inline restores keep the copy kernel, faster
    /// alone (117-124 vs 54-65 GB/s).
    pub restore: TransferPool,
    /// Disk persistence.
    pub background: TransferPool,
}

impl StreamClasses {
    /// Both pools, the restore pool with `engine` ([`device_copy_engine`]
    /// in serving).
    ///
    /// [`device_copy_engine`]: crate::copy_engine::device_copy_engine
    pub fn new(engine: Option<CopyEngine>) -> Result<Self, HipError> {
        Ok(Self {
            restore: TransferPool::with_priority(
                RESTORE_LEASES,
                RESTORE_STREAMS,
                RESTORE_PRIORITY,
                engine,
            )?,
            background: TransferPool::with_lanes(BACKGROUND_LEASES, BACKGROUND_STREAMS)?,
        })
    }
}

/// A shared-pool lease's fence on its lane: whether it queued work there,
/// and the state of its completion event recorded behind that work.
#[derive(Default)]
struct Fence {
    lane_used: bool,
    recorded: bool,
    settled: bool,
    record_failed: bool,
}

struct Lease {
    state: Arc<PoolState>,
    index: usize,
    failed: AtomicBool,
    /// Capacity lost to quarantine: no lease behind this stream.
    lost: bool,
    /// Acquired to copy on the pool's copy engine (Gufo `on_engine`).
    on_engine: bool,
    /// An engine copy was queued: drains wait for the engine fence.
    engine_used: AtomicBool,
    /// Serializes drains of the stream and the completion (Gufo's
    /// `drain_mutex`); never held while the pool's status is locked.
    fence: Mutex<Fence>,
    /// Device work of this lease may be in flight (Gufo #1308's `working`):
    /// a remap barrier on another thread waits for it and holds new work
    /// back ([`RemapBarrier::enter`]).
    working: AtomicBool,
}

impl Lease {
    /// Work of this lease is about to be submitted: inside the remap
    /// barrier's bracket until it is drained (`Enter`). Waits while another
    /// thread's barrier holds device work back, at most its hold limit.
    fn enter(&self) {
        if !self.working.swap(true, Ordering::AcqRel) {
            RemapBarrier::enter();
        }
    }

    /// Nothing of this lease runs until its next submission (`Leave`).
    fn leave(&self) {
        if self.working.swap(false, Ordering::AcqRel) {
            RemapBarrier::leave();
        }
    }

    fn lane(&self) -> &Lane {
        &self.state.lanes[self.index % self.state.lanes.len()]
    }

    /// This lease's fence on the pool's copy engine, when it copies there.
    fn engine_fence(&self) -> Option<&EngineFence> {
        if self.on_engine {
            self.state.fences.get(self.index)
        } else {
            None
        }
    }

    /// No engine copy of this lease is in flight (Gufo `EngineDone`).
    fn engine_done(&self) -> bool {
        !self.engine_used.load(Ordering::Acquire)
            || self.engine_fence().is_none_or(EngineFence::done)
    }

    fn events(&self) -> &Events {
        &self.state.events[self.index]
    }

    fn failed(&self) -> bool {
        self.failed.load(Ordering::Acquire) || self.lane().failed.load(Ordering::Acquire)
    }

    /// Fails the lease and, when `lane` (its work may sit on its lane rather
    /// than on a bound execution stream), quarantines the lane.
    fn fail(&self, lane: bool) {
        self.failed.store(true, Ordering::Release);
        self.state.degraded.store(true, Ordering::Release);
        if lane {
            self.lane().failed.store(true, Ordering::Release);
        }
    }

    /// Work is about to be queued on the lane: a later drain must cover it.
    fn queue_on_lane(&self) {
        let mut fence = lock(&self.fence);
        fence.lane_used = true;
        fence.recorded = false;
        fence.settled = false;
    }

    /// The completion event was recorded on the lane (`recorded`), or the
    /// record failed.
    fn recorded_on_lane(&self, recorded: bool) {
        let mut fence = lock(&self.fence);
        fence.lane_used = true;
        fence.recorded = recorded;
        fence.record_failed = !recorded;
        fence.settled = false;
    }

    /// Settles all work this lease queued on its lane and its copy engine;
    /// reports any failure so far. An exclusive lease synchronizes its
    /// stream; a shared one waits for its own event, recorded behind its
    /// work, so it never waits for another lease's later work on the lane.
    fn drain(&self) -> TransferResult {
        if self.lost {
            return TransferResult::Failed;
        }
        let mut fence = lock(&self.fence);
        // Engine copies hold their operands until the engine finishes them,
        // even after a failure elsewhere in the lease.
        if self.engine_used.load(Ordering::Acquire)
            && let Some(engine) = self.engine_fence()
        {
            engine.wait();
        }
        if !self.state.shared {
            // SAFETY: a live stream handle of this lease.
            let status = unsafe { sys::hipStreamSynchronize(self.lane().stream) };
            if check(status, "hipStreamSynchronize").is_err() {
                self.fail(true);
            }
        } else if fence.lane_used {
            let done = self.events().done;
            if !fence.recorded && !fence.record_failed {
                // SAFETY: live handles; this lease's event is recorded by
                // this lease only, never while an earlier record is in
                // flight.
                let status = unsafe { sys::hipEventRecord(done, self.lane().stream) };
                if check(status, "hipEventRecord").is_ok() {
                    fence.recorded = true;
                    fence.settled = false;
                } else {
                    fence.record_failed = true;
                    self.fail(true);
                }
            }
            if fence.recorded && !fence.settled {
                // SAFETY: a live event handle of this lease.
                let status = unsafe { sys::hipEventSynchronize(done) };
                if check(status, "hipEventSynchronize").is_ok() {
                    fence.settled = true;
                } else {
                    self.fail(true);
                }
            }
            if !fence.settled {
                // An event error is no proof that the copies stopped:
                // quarantine, then drain the lane before any memory goes.
                self.fail(true);
                // SAFETY: a live stream handle of this lease's lane.
                let status = unsafe { sys::hipStreamSynchronize(self.lane().stream) };
                if check(status, "hipStreamSynchronize").is_ok() {
                    fence.settled = true;
                }
            }
        }
        // Drained: nothing of this lease runs until its next submission.
        self.leave();
        if self.failed() {
            TransferResult::Failed
        } else {
            TransferResult::Succeeded
        }
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        let _ = self.drain();
        self.leave();
        if !self.lost {
            lock(&self.state.status)[self.index] = (false, self.failed.load(Ordering::Acquire));
        }
    }
}

/// What a transfer keeps alive until its completion settles: memory
/// accesses, regions, device allocations and views.
type Keep = Box<dyn Any + Send>;

struct Signal {
    lease: Arc<Lease>,
    keep: Vec<Keep>,
    /// A bound transfer's home stream, which holds its copies.
    home: Option<Arc<StreamInner>>,
    /// The completion event was recorded behind work on a HIP stream; false
    /// for an engine lease that queued work on none.
    native: bool,
}

impl Signal {
    /// Settles the transfer: its completion event, and when that fails,
    /// every stream its copies may still run on (a bound transfer's home
    /// too), then its engine copies, so nothing uses the kept memory
    /// afterwards. A shared lease's completion on its lane is its drain
    /// fence.
    fn settle(&self) -> TransferResult {
        let on_lane = self.home.is_none();
        if self.native && (!self.lease.state.shared || !on_lane) {
            // SAFETY: a live event handle of this lease.
            let status = unsafe { sys::hipEventSynchronize(self.lease.events().done) };
            if check(status, "hipEventSynchronize").is_err() {
                self.lease.fail(on_lane);
                if let Some(home) = &self.home {
                    // SAFETY: a live stream, kept by `home`.
                    let _ = unsafe { sys::hipStreamSynchronize(home.raw) };
                }
            }
        }
        self.lease.drain()
    }
}

impl CompletionSignal for Signal {
    fn ready(&self) -> bool {
        if !self.lease.engine_done() {
            return false;
        }
        // An engine lease without work on a stream records no event.
        if !self.native {
            return true;
        }
        // SAFETY: a live event handle of this lease.
        let status = unsafe { sys::hipEventQuery(self.lease.events().done) };
        if status != sys::HIP_SUCCESS && status != sys::HIP_ERROR_NOT_READY {
            self.lease.fail(self.home.is_none());
        }
        // A query error is no proof that the transfer stopped.
        status == sys::HIP_SUCCESS
    }

    fn wait(&mut self) -> TransferResult {
        let result = self.settle();
        self.keep.clear();
        result
    }
}

impl Drop for Signal {
    fn drop(&mut self) {
        if !self.keep.is_empty() {
            let _ = self.settle();
        }
    }
}

/// A leased transfer stream: one transfer, then its [`Completion`].
pub struct TransferStream {
    lease: Arc<Lease>,
    sealed: bool,
    keep: Vec<Keep>,
    /// Copies with registered pages use the snapshot kernel (Gufo
    /// `CopySnapshotToHost`/`ToDevice`); false keeps `hipMemcpyAsync`.
    snapshot: bool,
    /// Snapshot kernel launches on this lease, for the tests.
    kernel_copies: usize,
    /// Copies queued on the copy engine, for the tests.
    engine_copies: usize,
    /// Gufo's `BindTo`: copies run on their memory's home stream.
    bound: bool,
    /// While bound, the home stream the copies were queued on until the
    /// completion is recorded behind them; drained with the lease.
    home: Option<Arc<StreamInner>>,
}

/// Host pages of a transfer: their address, and the device alias of the same
/// byte while they are registered. State pages ([`StatePageMemory`]) are
/// device memory the CPU maps at the same address: `device`, without an
/// alias, so their copies take `hipMemcpyAsync` and let HIP tell device
/// from host by the pointers, as Gufo's snapshot copy does for pages
/// `hipHostGetDevicePointer` does not know.
struct HostSide {
    host: *mut u8,
    alias: Option<usize>,
    device: bool,
}

impl HostSide {
    /// The same pages from byte `offset` on.
    fn at(&self, offset: usize) -> Self {
        Self {
            host: self.host.wrapping_add(offset),
            alias: self.alias.map(|alias| alias + offset),
            device: self.device,
        }
    }
}

/// The source of a restore copy: host pages, or the device address of rows
/// another slot lends ([`DeviceRows`], settled when lent).
enum UploadSource {
    Host(HostSide),
    Rows(usize),
}

impl UploadSource {
    fn address(&self) -> usize {
        match self {
            Self::Host(host) => host.host as usize,
            Self::Rows(address) => *address,
        }
    }

    /// The same source from byte `offset` on.
    fn at(&self, offset: usize) -> Self {
        match self {
            Self::Host(host) => Self::Host(host.at(offset)),
            Self::Rows(address) => Self::Rows(address + offset),
        }
    }
}

/// The host side of `region`'s pages, with an access of the range.
fn host_side(region: &Region, write: bool) -> Result<(HostSide, Keep), HipError> {
    let resolved = resolve(region).map_err(|_| HipError::refused("invalid cache region"))?;
    let memory: Arc<dyn Any + Send + Sync> = resolved.memory().clone();
    let pages = match memory.downcast::<PinnedPages>() {
        Ok(pages) => pages,
        Err(memory) => {
            let state = memory
                .downcast::<StatePageMemory>()
                .map_err(|_| HipError::refused("cache region is not host pages"))?;
            let (address, access) = state
                .access(resolved.offset(), resolved.len(), write)
                .map_err(|_| HipError::refused("cache memory is lent or in use"))?;
            return Ok((
                HostSide {
                    host: address as *mut u8,
                    alias: None,
                    device: true,
                },
                Box::new((access, region.clone())),
            ));
        }
    };
    let access = pages
        .access(resolved.offset(), resolved.len(), write)
        .map_err(|_| HipError::refused("cache memory is in use"))?;
    let address = pages.address(resolved.offset());
    let alias = (pages.registered && pages.alias != 0).then(|| pages.alias + resolved.offset());
    Ok((
        HostSide {
            host: address,
            alias,
            device: false,
        },
        Box::new((access, region.clone())),
    ))
}

/// The snapshot copy kernel's launcher (`shim/snapshot_copy.hip`).
mod snapshot_copy {
    use std::ffi::c_void;

    use crate::sys;

    unsafe extern "C" {
        pub fn gufo_hip_copy_aligned_snapshot(
            destination: *mut c_void,
            source: *const c_void,
            bytes: usize,
            stream: sys::HipStream,
        ) -> sys::HipError;
    }
}

/// The least bytes the snapshot kernel copies (Gufo `CopySnapshot`).
const SNAPSHOT_KERNEL_BYTES: usize = 4096;

fn aligned16(address: usize) -> bool {
    address.is_multiple_of(16)
}

fn device_rows(region: &Region) -> Option<Arc<DeviceRows>> {
    let memory: Arc<dyn Any + Send + Sync> = region.memory().clone();
    memory.downcast::<DeviceRows>().ok()
}

impl TransferStream {
    /// Where the copies go: the bound home stream, else the lease's lane.
    /// Called right before a submission (Gufo's `Native`): work on the lane
    /// is drained by the lease's fence, and the work is inside the remap
    /// barrier's bracket from now on.
    fn raw(&self) -> sys::HipStream {
        self.lease.enter();
        match &self.home {
            Some(home) => home.raw,
            None => {
                self.lease.queue_on_lane();
                self.lease.lane().stream
            }
        }
    }

    /// Settles all submitted work, also work queued on a bound home stream.
    fn drain(&self) -> TransferResult {
        if let Some(home) = &self.home {
            // SAFETY: a live stream, kept by `home`.
            let status = unsafe { sys::hipStreamSynchronize(home.raw) };
            if check(status, "hipStreamSynchronize").is_err() {
                self.lease.fail(false);
            }
        }
        self.lease.drain()
    }

    /// Gufo's `TransferStream::BindTo` for restores: the copies of this
    /// lease run on the home stream passed with them, in its order, instead
    /// of on the lease's stream ordered by events. The completion is recorded
    /// on the home stream behind them. Copies without a home stream
    /// (`*_settled`, observed rows) stay on the lease's stream. Only before
    /// the first copy.
    pub fn bind(&mut self) -> Result<(), HipError> {
        self.open()?;
        if self.home.is_some() || !self.keep.is_empty() {
            return Err(HipError::refused("transfer stream was already used"));
        }
        self.bound = true;
        Ok(())
    }

    fn open(&self) -> Result<(), HipError> {
        if self.lease.lost {
            return Err(HipError::refused(
                "transfer pool capacity lost to quarantine",
            ));
        }
        if self.sealed || self.lease.failed() {
            return Err(HipError::refused("transfer stream is sealed or failed"));
        }
        Ok(())
    }

    /// Fails the lease after a submission error: drain and report.
    fn fail(&self, error: HipError) -> HipError {
        self.lease.fail(self.home.is_none());
        let _ = self.drain();
        error
    }

    /// Orders this stream after the work queued on `home` so far; a bound
    /// transfer queues on `home` itself. In a shared pool every ordered
    /// transfer is bound: a FIFO lane that waited for an execution stream
    /// would hold back other leases' copies queued behind it, and an
    /// execution stream that waited for the lane would wait for every copy
    /// queued before it. Bound, the copies keep the same order against
    /// `home` (after its earlier work, before its later work) and the lanes
    /// carry only copies that wait for nothing but earlier copies.
    fn follow(&mut self, home: &Stream) -> Result<(), HipError> {
        home.ensure_healthy()?;
        if home.is_recording() {
            return Err(HipError::capture_violation("cache transfer"));
        }
        if self.lease.state.shared && !self.bound {
            if lock(&self.lease.fence).lane_used {
                return Err(HipError::refused("transfer stream was already used"));
            }
            self.bound = true;
        }
        if self.bound {
            if self
                .home
                .as_ref()
                .is_some_and(|bound| bound.id != home.id())
            {
                return Err(HipError::refused("bound transfer of another stream"));
            }
            self.home = Some(home.inner().clone());
            return Ok(());
        }
        // An exclusive pool: the lease's own stream waits for `home`.
        let (fork, stream) = (self.lease.events().fork, self.raw());
        // SAFETY: live handles; `home` is not capturing.
        let status = unsafe { sys::hipEventRecord(fork, home.as_raw()) };
        home.observe(check(status, "hipEventRecord"))?;
        // SAFETY: live handles.
        let status = unsafe { sys::hipStreamWaitEvent(stream, fork, 0) };
        check(status, "hipStreamWaitEvent").map_err(|error| self.fail(error))
    }

    /// Orders the work queued on `home` from now on after this transfer.
    fn join(&mut self, home: &Stream) -> Result<(), HipError> {
        if self.bound {
            return Ok(());
        }
        let (join, stream) = (self.lease.events().join, self.raw());
        // SAFETY: live handles.
        let status = unsafe { sys::hipEventRecord(join, stream) };
        check(status, "hipEventRecord").map_err(|error| self.fail(error))?;
        // SAFETY: live handles; `home` was checked not to capture.
        let status = unsafe { sys::hipStreamWaitEvent(home.as_raw(), join, 0) };
        home.observe(check(status, "hipStreamWaitEvent"))
            .map_err(|error| self.fail(error))
    }

    fn copy(
        &mut self,
        destination: *mut u8,
        source: *const u8,
        bytes: usize,
        kind: i32,
    ) -> Result<(), HipError> {
        if bytes == 0 {
            return Ok(());
        }
        // SAFETY: both ranges are `bytes` long and stay allocated until the
        // completion settles (kept by this stream); host ranges hold an
        // access that excludes conflicting use.
        let status = unsafe {
            sys::hipMemcpyAsync(destination.cast(), source.cast(), bytes, kind, self.raw())
        };
        check(status, "hipMemcpyAsync").map_err(|error| self.fail(error))
    }

    /// Gufo's `CopySnapshotToHost` (`download`) and `CopySnapshotToDevice`:
    /// between `device` (memory of a stream, kept by this transfer) and
    /// `host` pages, through the snapshot kernel on the pages' device alias
    /// when they are registered, all three addresses are 16-byte aligned and
    /// at least 4 KiB move; `hipMemcpyAsync` otherwise (pageable pages,
    /// unaligned or short ranges). A region never spans two registrations,
    /// so the alias is contiguous over the copy (Gufo #1117).
    fn copy_snapshot(
        &mut self,
        device: usize,
        host: &HostSide,
        bytes: usize,
        download: bool,
    ) -> Result<(), HipError> {
        if bytes == 0 {
            return Ok(());
        }
        let alias = host.alias.filter(|&alias| {
            self.snapshot
                && bytes >= SNAPSHOT_KERNEL_BYTES
                && aligned16(device)
                && aligned16(host.host as usize)
                && aligned16(alias)
        });
        let Some(alias) = alias else {
            // State pages are device memory: HIP tells by the pointers.
            return if download {
                self.copy(
                    host.host,
                    device as *const u8,
                    bytes,
                    if host.device {
                        sys::HIP_MEMCPY_DEFAULT
                    } else {
                        sys::HIP_MEMCPY_DEVICE_TO_HOST
                    },
                )
            } else {
                self.copy(
                    device as *mut u8,
                    host.host.cast_const(),
                    bytes,
                    if host.device {
                        sys::HIP_MEMCPY_DEFAULT
                    } else {
                        sys::HIP_MEMCPY_HOST_TO_DEVICE
                    },
                )
            };
        };
        let (destination, source) = if download {
            (alias, device)
        } else {
            (device, alias)
        };
        // SAFETY: `device` and the pages' range are `bytes` long, 16-byte
        // aligned and stay allocated (and the range reserved) until the
        // completion settles; the alias maps the registered range; the kernel
        // touches exactly `[0, bytes)` of both.
        let status = unsafe {
            snapshot_copy::gufo_hip_copy_aligned_snapshot(
                destination as *mut c_void,
                source as *const c_void,
                bytes,
                self.raw(),
            )
        };
        check(status, "snapshot copy").map_err(|error| self.fail(error))?;
        self.kernel_copies += 1;
        Ok(())
    }

    /// Snapshot kernel launches on this lease so far: which path the copies
    /// took.
    #[cfg(feature = "cache-testing")]
    pub fn kernel_copies(&self) -> usize {
        self.kernel_copies
    }

    /// Copies with plain `hipMemcpyAsync`, as a model whose Gufo adapter does
    /// not use the snapshot copy (Gemma 4).
    pub fn plain_copies(&mut self) {
        self.snapshot = false;
    }

    /// Whether this lease copies on its pool's copy engine (Gufo
    /// `OnEngine`): [`TransferPool::try_acquire_engine`] of a pool with one.
    pub fn on_engine(&self) -> bool {
        self.lease.on_engine
    }

    /// Copies queued on the copy engine by this lease so far: which path
    /// the copies took.
    #[cfg(feature = "cache-testing")]
    pub fn engine_copies(&self) -> usize {
        self.engine_copies
    }

    /// Queues one copy on the copy engine (Gufo `EngineCopy`), ordered
    /// against no stream and no other engine copy; the lease's drains and
    /// completion wait for it. A refusal fails the lease but not its lane:
    /// it implicates the engine. The caller checked both ranges with
    /// [`engine_readable`] and holds them as for any copy of the lease.
    fn engine_copy(
        &mut self,
        destination: usize,
        source: usize,
        bytes: usize,
    ) -> Result<(), HipError> {
        let Some(engine) = self.lease.engine_fence() else {
            return Err(HipError::refused(
                "transfer stream cannot copy on an engine",
            ));
        };
        self.lease.engine_used.store(true, Ordering::Release);
        // The barrier cannot wait for the engine: its copies stay inside
        // the bracket until the lease drains.
        self.lease.enter();
        if bytes == 0 {
            return Ok(());
        }
        // SAFETY: the engine reaches both ranges in place (the caller's
        // `engine_readable` check); they are `bytes` long and stay allocated,
        // host pages under their access, until the completion settles, which
        // waits for this fence. The source is under a read access or settled
        // lent rows, and nothing else writes the destination meanwhile (the
        // settled-restore contract of `upload_settled`).
        let queued = unsafe { engine.copy(destination as *mut u8, source as *const u8, bytes) };
        if queued {
            self.engine_copies += 1;
            return Ok(());
        }
        self.lease.fail(false);
        let _ = self.drain();
        Err(HipError::refused("the copy engine refused a copy"))
    }

    /// Gufo's `CopySnapshotToDevice` through a transfer lease: a lease on
    /// the copy engine copies there what the engine reaches in place from
    /// the start of the range (device memory, and registered host pages
    /// whose device alias is their own address); the rest, and every copy of
    /// another lease, takes the stream path on the lease's lane.
    fn copy_to_device(
        &mut self,
        destination: usize,
        source: &UploadSource,
        bytes: usize,
    ) -> Result<(), HipError> {
        let from = source.address();
        let done = if self.lease.on_engine {
            copy_reachable(
                bytes,
                // The engine writes by address too.
                |offset, left| {
                    engine_readable(from + offset, left)
                        .min(engine_readable(destination + offset, left))
                },
                |offset, run| self.engine_copy(destination + offset, from + offset, run),
            )?
        } else {
            0
        };
        if done == bytes {
            return Ok(());
        }
        self.copy_on_stream(destination + done, &source.at(done), bytes - done)
    }

    /// A restore copy on the lease's stream (or its bound home stream):
    /// host pages take the snapshot rule, rows another slot lends copy
    /// device to device (Gufo keeps HIP's copy for borrowed GPU rows).
    fn copy_on_stream(
        &mut self,
        destination: usize,
        source: &UploadSource,
        bytes: usize,
    ) -> Result<(), HipError> {
        match source {
            UploadSource::Host(host) => self.copy_snapshot(destination, host, bytes, false),
            UploadSource::Rows(address) => self.copy(
                destination as *mut u8,
                *address as *const u8,
                bytes,
                sys::HIP_MEMCPY_DEVICE_TO_DEVICE,
            ),
        }
    }

    /// The source of a restore copy, held until the completion settles:
    /// host pages under a read access, or rows another slot lends (settled
    /// when lent).
    fn upload_source(&mut self, source: &Region) -> Result<UploadSource, HipError> {
        if let Some(rows) = device_rows(source) {
            if source.offset() + source.len() > rows.len {
                return Err(HipError::refused("device rows range out of bounds"));
            }
            let address = rows.address + source.offset();
            self.keep.push(Box::new(rows));
            return Ok(UploadSource::Rows(address));
        }
        let (host, access) = host_side(source, false)?;
        self.keep.push(access);
        Ok(UploadSource::Host(host))
    }

    /// Seals the lease: the completion of everything submitted on it.
    pub fn complete(&mut self) -> Result<Completion, HipError> {
        self.open()?;
        let native = self.home.is_some() || lock(&self.lease.fence).lane_used;
        if self.lease.on_engine && !native {
            // No event: a marker on a native stream that shares a hardware
            // queue with decode graphs would complete only after them, as
            // copies there did.
            self.sealed = true;
            return Ok(Completion::new(Box::new(Signal {
                lease: self.lease.clone(),
                keep: std::mem::take(&mut self.keep),
                home: None,
                native: false,
            })));
        }
        let (done, stream) = (self.lease.events().done, self.raw());
        // SAFETY: live handles.
        let status = check(
            unsafe { sys::hipEventRecord(done, stream) },
            "hipEventRecord",
        );
        self.sealed = true;
        if self.home.is_none() {
            // A shared lease's completion is its fence; a failed record is
            // never repeated, as part of it may have been submitted.
            self.lease.recorded_on_lane(status.is_ok());
        }
        status.map_err(|error| self.fail(error))?;
        // Submitted: the barrier's own wait for the device covers what is
        // queued on a stream. Engine copies it cannot wait for stay counted
        // until the lease drains.
        if !self.lease.engine_used.load(Ordering::Acquire) {
            self.lease.leave();
        }
        // The completion's event follows every copy on the home stream; the
        // completion drains that stream only when the event fails.
        Ok(Completion::new(Box::new(Signal {
            lease: self.lease.clone(),
            keep: std::mem::take(&mut self.keep),
            home: self.home.take(),
            native: true,
        })))
    }

    /// Copies `source`, memory of `home`, into host pages at `destination`
    /// (a capture or a preservation).
    pub fn download(
        &mut self,
        source: DeviceSlice<'_, u8>,
        home: &Stream,
        destination: &Region,
    ) -> Result<Completion, HipError> {
        self.open()?;
        if source
            .home_stream()
            .is_some_and(|stream| stream != home.id())
        {
            return Err(HipError::refused("download of another stream's memory"));
        }
        if source.len() != destination.len() {
            return Err(HipError::refused("download length mismatch"));
        }
        let (host, access) = host_side(destination, true)?;
        self.keep.push(access);
        self.keep.push(Box::new(source.allocation().clone()));
        self.follow(home)?;
        self.copy_snapshot(source.address(), &host, source.len(), true)?;
        self.join(home)?;
        self.complete()
    }

    /// Copies `source` (host pages, or rows another slot lends) into
    /// `destination`, memory of `home` (a restore).
    pub fn upload(
        &mut self,
        source: &Region,
        mut destination: DeviceSliceMut<'_, u8>,
        home: &Stream,
    ) -> Result<Completion, HipError> {
        self.open()?;
        if destination.home_stream() != home.id() {
            return Err(HipError::refused("upload into another stream's memory"));
        }
        if source.len() != destination.len() {
            return Err(HipError::refused("upload length mismatch"));
        }
        // Rows another slot lends copy device to device, host pages take the
        // snapshot rule (`copy_on_stream`), also on a lease on the copy
        // engine: this transfer keeps `home`'s order. Lent rows are settled:
        // their writers finished before the lend.
        let source = self.upload_source(source)?;
        self.keep.push(Box::new(destination.allocation().clone()));
        self.follow(home)?;
        let bytes = destination.len();
        self.copy_on_stream(destination.as_mut_ptr() as usize, &source, bytes)?;
        self.join(home)?;
        self.complete()
    }

    /// [`download`](Self::download) of several pieces, each memory of `home`
    /// into host pages, with one completion: a component that spans several
    /// tensors.
    pub fn download_pieces(
        &mut self,
        pieces: &[(DeviceSlice<'_, u8>, Region)],
        home: &Stream,
    ) -> Result<Completion, HipError> {
        self.open()?;
        for (source, destination) in pieces {
            if source
                .home_stream()
                .is_some_and(|stream| stream != home.id())
            {
                return Err(HipError::refused("download of another stream's memory"));
            }
            if source.len() != destination.len() {
                return Err(HipError::refused("download length mismatch"));
            }
        }
        let mut hosts = Vec::with_capacity(pieces.len());
        for (_, destination) in pieces {
            let (host, access) = host_side(destination, true)?;
            self.keep.push(access);
            hosts.push(host);
        }
        self.follow(home)?;
        for ((source, _), host) in pieces.iter().zip(hosts) {
            self.keep.push(Box::new(source.allocation().clone()));
            self.copy_snapshot(source.address(), &host, source.len(), true)?;
        }
        self.join(home)?;
        self.complete()
    }

    /// [`upload`](Self::upload) of several pieces from host pages into
    /// memory of `home`, with one completion.
    pub fn upload_pieces(
        &mut self,
        pieces: Vec<(Region, DeviceSliceMut<'_, u8>)>,
        home: &Stream,
    ) -> Result<Completion, HipError> {
        self.open()?;
        for (source, destination) in &pieces {
            if destination.home_stream() != home.id() {
                return Err(HipError::refused("upload into another stream's memory"));
            }
            if source.len() != destination.len() {
                return Err(HipError::refused("upload length mismatch"));
            }
        }
        let mut hosts = Vec::with_capacity(pieces.len());
        for (source, _) in &pieces {
            let (host, access) = host_side(source, false)?;
            self.keep.push(access);
            hosts.push(host);
        }
        self.follow(home)?;
        for ((_, mut destination), host) in pieces.into_iter().zip(hosts) {
            self.keep.push(Box::new(destination.allocation().clone()));
            let bytes = destination.len();
            self.copy_snapshot(destination.as_mut_ptr() as usize, &host, bytes, false)?;
        }
        self.join(home)?;
        self.complete()
    }

    /// Copies several pieces of settled device memory into host pages with
    /// one completion: a component that spans several tensors (DeepSeek's
    /// layer frontiers). Settled: the memory's writers have finished on the
    /// host's word (a session whose calls end synchronized), so the copies
    /// order after no stream and no stream waits for them; the caller
    /// orders later writes after the completion. The allocations stay
    /// alive until it settles.
    pub fn download_settled(
        &mut self,
        pieces: &[(DeviceSlice<'_, u8>, Region)],
    ) -> Result<Completion, HipError> {
        self.open()?;
        if pieces
            .iter()
            .any(|(source, destination)| source.len() != destination.len())
        {
            return Err(HipError::refused("download length mismatch"));
        }
        let mut hosts = Vec::with_capacity(pieces.len());
        for (source, destination) in pieces {
            let (host, access) = host_side(destination, true)?;
            self.keep.push(access);
            self.keep.push(Box::new(source.allocation().clone()));
            hosts.push(host);
        }
        for ((source, _), host) in pieces.iter().zip(hosts) {
            self.copy_snapshot(source.address(), &host, source.len(), true)?;
        }
        self.complete()
    }

    /// Copies host pages, or rows another slot lends, into several pieces of
    /// settled device memory with one completion (a restore): no stream
    /// writes or reads the memory until the completion settled, which the
    /// caller waits for before the memory's owner runs again. A lease on the
    /// copy engine copies there whatever the engine reaches in place, the
    /// rest on its stream (Gufo's `CopySnapshotToDevice` through a
    /// `TransferStream`).
    pub fn upload_settled(
        &mut self,
        pieces: Vec<(Region, DeviceSliceMut<'_, u8>)>,
    ) -> Result<Completion, HipError> {
        self.open()?;
        if pieces
            .iter()
            .any(|(source, destination)| source.len() != destination.len())
        {
            return Err(HipError::refused("upload length mismatch"));
        }
        let mut sources = Vec::with_capacity(pieces.len());
        for (source, destination) in &pieces {
            sources.push(self.upload_source(source)?);
            self.keep.push(Box::new(destination.allocation().clone()));
        }
        for ((_, mut destination), source) in pieces.into_iter().zip(sources) {
            let bytes = destination.len();
            self.copy_to_device(destination.as_mut_ptr() as usize, &source, bytes)?;
        }
        self.complete()
    }

    /// Copies settled device `planes`, each `rows * width` contiguous
    /// bytes, into host pages `destination` of `rows` rows of
    /// `planes.len() * width` bytes: plane `i` fills the `i`-th `width`
    /// bytes of every row (Gufo's per-head `hipMemcpy2DAsync` from
    /// head-major planes into token-major rows), with one completion on the
    /// lease's stream. Settled as for
    /// [`download_settled`](Self::download_settled).
    pub fn download_interleaved_settled(
        &mut self,
        planes: &[DeviceSlice<'_, u8>],
        destination: &Region,
        width: usize,
    ) -> Result<Completion, HipError> {
        self.open()?;
        let rows = interleaved_rows(
            planes.iter().map(DeviceSlice::len),
            width,
            destination.len(),
        )
        .ok_or(HipError::refused("interleaved download size mismatch"))?;
        let (host, access) = host_side(destination, true)?;
        self.keep.push(access);
        for plane in planes {
            self.keep.push(Box::new(plane.allocation().clone()));
        }
        let pitch = planes.len() * width;
        for (i, plane) in planes.iter().enumerate() {
            self.copy_rows(
                host.host.wrapping_add(i * width) as usize,
                pitch,
                plane.address(),
                width,
                width,
                rows,
                sys::HIP_MEMCPY_DEVICE_TO_HOST,
            )?;
        }
        self.complete()
    }

    /// The reverse of
    /// [`download_interleaved_settled`](Self::download_interleaved_settled):
    /// host pages `source` of token-major rows into settled device
    /// `planes`, as for [`upload_settled`](Self::upload_settled).
    pub fn upload_interleaved_settled(
        &mut self,
        source: &Region,
        planes: Vec<DeviceSliceMut<'_, u8>>,
        width: usize,
    ) -> Result<Completion, HipError> {
        self.open()?;
        let rows = interleaved_rows(planes.iter().map(DeviceSliceMut::len), width, source.len())
            .ok_or(HipError::refused("interleaved upload size mismatch"))?;
        let (host, access) = host_side(source, false)?;
        self.keep.push(access);
        let pitch = planes.len() * width;
        for (i, mut plane) in planes.into_iter().enumerate() {
            self.keep.push(Box::new(plane.allocation().clone()));
            self.copy_rows(
                plane.as_mut_ptr() as usize,
                width,
                host.host.wrapping_add(i * width) as usize,
                pitch,
                width,
                rows,
                sys::HIP_MEMCPY_HOST_TO_DEVICE,
            )?;
        }
        self.complete()
    }

    /// One strided copy of `rows` rows of `width` bytes between ranges the
    /// caller checked and holds ([`interleaved_rows`]).
    #[allow(clippy::too_many_arguments)]
    fn copy_rows(
        &mut self,
        destination: usize,
        destination_pitch: usize,
        source: usize,
        source_pitch: usize,
        width: usize,
        rows: usize,
        kind: i32,
    ) -> Result<(), HipError> {
        if rows == 0 {
            return Ok(());
        }
        // SAFETY: each side spans `(rows - 1) * pitch + width` bytes inside
        // a range the caller checked against its region or device slice
        // (`interleaved_rows`) and keeps (the host range under its access,
        // the device allocation alive) until the completion settles; the
        // copy touches exactly `rows` rows of `width` bytes on each side.
        let status = unsafe {
            sys::hipMemcpy2DAsync(
                destination as *mut c_void,
                destination_pitch,
                source as *const c_void,
                source_pitch,
                width,
                rows,
                kind,
                self.raw(),
            )
        };
        check(status, "hipMemcpy2DAsync").map_err(|error| self.fail(error))
    }

    /// Copies lent rows (`source`, a [`DeviceRows`] region, settled when
    /// lent) into host pages: observed rows written to disk from a slot,
    /// without its stream.
    pub fn download_rows(
        &mut self,
        source: &Region,
        destination: &Region,
    ) -> Result<Completion, HipError> {
        self.open()?;
        let rows = device_rows(source).ok_or(HipError::refused("source is not device rows"))?;
        if source.offset() + source.len() > rows.len || source.len() != destination.len() {
            return Err(HipError::refused("device rows range mismatch"));
        }
        let (host, access) = host_side(destination, true)?;
        self.keep.push(access);
        self.keep.push(Box::new(rows.clone()));
        // Gufo's observed-row copy is a plain copy, not the snapshot kernel.
        self.copy(
            host.host,
            (rows.address + source.offset()) as *const u8,
            source.len(),
            sys::HIP_MEMCPY_DEVICE_TO_HOST,
        )?;
        self.complete()
    }
}

impl gufo_cache::Stream for TransferStream {
    fn synchronize(&mut self) -> TransferResult {
        let result = self.drain();
        self.keep.clear();
        result
    }
}

impl Drop for TransferStream {
    fn drop(&mut self) {
        let _ = self.drain();
        self.keep.clear();
    }
}

/// The rows of an interleaved copy between planes of `lens` bytes and
/// `host` bytes of token-major rows, `width` bytes per plane in each row:
/// every plane holds the same whole number of rows, and the host bytes hold
/// exactly those rows of all planes. `None` otherwise.
fn interleaved_rows(
    lens: impl ExactSizeIterator<Item = usize>,
    width: usize,
    host: usize,
) -> Option<usize> {
    let pitch = width.checked_mul(lens.len()).filter(|&pitch| pitch != 0)?;
    let mut rows = None;
    for len in lens {
        if !len.is_multiple_of(width) || *rows.get_or_insert(len / width) != len / width {
            return None;
        }
    }
    let rows = rows?;
    (rows.checked_mul(pitch)? == host).then_some(rows)
}

/// The cache's observed-row copy: [`TransferStream::download_rows`] on a
/// leased stream.
pub fn copy_observed_rows() -> CopyRows {
    Arc::new(|source, destination, stream| {
        let stream =
            stream
                .downcast_mut::<TransferStream>()
                .ok_or(gufo_cache::Error::InvalidArgument(
                    "not a HIP transfer stream",
                ))?;
        stream
            .download_rows(source, destination)
            .map_err(cache_error)
    })
}

/// The component-cache resources of `adapter` on this device: pinned pages
/// committed on demand, `hooks.transfer_streams` transfer streams carrying
/// `hooks.leases()` leases, pinned staging and the observed-row copy.
pub fn component_cache_resources<A: Adapter + ?Sized>(
    adapter: Arc<A>,
    ledger: &ResourceLedger,
    hooks: ComponentCacheHooks,
) -> gufo_cache::Result<ComponentCacheResources<A>> {
    if hooks.transfer_streams == 0 || hooks.leases() < hooks.transfer_streams {
        return Err(gufo_cache::Error::InvalidArgument(
            "component cache needs transfer streams and at least as many leases",
        ));
    }
    let pool =
        TransferPool::with_lanes(hooks.leases(), hooks.transfer_streams).map_err(cache_error)?;
    // Restores and disk writes take their own streams (Gufo #1251); restores
    // beside decode lease on the copy engine.
    let classes =
        StreamClasses::new(crate::copy_engine::device_copy_engine()).map_err(cache_error)?;
    (hooks.info)(&format!(
        "schema=component-cache-v1 event=transfer_resources native_streams={} \
         event_leases={} allocation=eager restore_engine={}",
        pool.native_streams(),
        pool.capacity(),
        if classes.restore.has_engine() {
            "sdma"
        } else {
            "none"
        }
    ));
    let backing = BackingProvider {
        pages: Arc::new(PinnedPageProvider { pin: true }),
        streams: pool.lease(),
        restore_streams: Some(
            classes
                .restore
                .engine_lease(gufo_cache::streaming::copying_beside_decode),
        ),
        background_streams: Some(classes.background.lease()),
        restore_beside_decode: classes.restore.has_engine(),
        staging: pinned_staging(),
        copy_observed_rows: Some(copy_observed_rows()),
        owner: Some(Arc::new((pool, classes))),
        // State pages of the state pool where they can be lent (Gufo #1251).
        state_pages: Some(Arc::new(crate::lendable::create_state_pages)),
        // Session pages checkpoints keep instead of copies (Gufo #1308).
        shared_rows: shared_rows_backing(),
    };
    gufo_cache::resources::component_cache_resources(adapter, ledger, hooks, backing)
}

/// One copy of a gather launch: the C++ `CopyRun` (`const void* from;
/// void* to; std::uint64_t bytes`), as three words.
const RUN_WORDS: usize = 3;
/// The most bytes one run may copy: 65,535 slabs of 64 KiB (the C++
/// launcher's grid limit).
const LONGEST_RUN: u64 = 65_535 << 16;
/// Gathers of one [`CopyRuns`] in flight, each reading its own descriptor
/// region (the extension's `kGathers`).
pub const GATHERS: usize = 2;

/// The host header a copy-runs launcher reads (`launch.toml` kind
/// `copy_runs`): the device address of the descriptor region the kernel
/// reads, the number of runs in it and the longest run.
#[repr(C)]
struct RunsHeader {
    runs: *const c_void,
    count: u32,
    reserved: u32,
    longest: u64,
}

/// The device address of `region` and an access of it while it is
/// registered host pages a kernel reads and writes in place, which the
/// device addresses at their host address (the alias HIP reported); `None`
/// for any other memory.
fn device_side(region: &Region, write: bool) -> Option<(usize, Keep)> {
    let resolved = resolve(region).ok()?;
    let memory: Arc<dyn Any + Send + Sync> = resolved.memory().clone();
    let pages = memory.downcast::<PinnedPages>().ok()?;
    if !pages.registered || pages.alias != pages.host.as_ptr() as usize {
        return None;
    }
    let access = pages
        .access(resolved.offset(), resolved.len(), write)
        .ok()?;
    let address = pages.address(resolved.offset()) as usize;
    Some((address, Box::new((access, region.clone()))))
}

/// The completion event of one gather, shared by the descriptor region the
/// gather reads and the gather's [`Completion`].
struct GatherDone(Event);

// SAFETY: the event is recorded once, before it is shared; afterwards it is
// only queried and synchronized (`hipEventQuery`, `hipEventSynchronize`),
// which HIP allows from several threads at once.
unsafe impl Sync for GatherDone {}

/// Who may use one descriptor region of a [`CopyRuns`].
enum RegionUse {
    /// No gather reads it: the host may write it.
    Free,
    /// The gather this event follows reads it until the event completes.
    Read(Arc<GatherDone>),
    /// A [`PreparedRuns`] holds it: a launch may read it and no event
    /// follows that launch yet. A leaked batch leaves the region here.
    Handed,
    /// A gather that may read it could not be confirmed finished.
    Lost,
}

impl RegionUse {
    /// No gather reads the region, without blocking.
    fn idle(&self) -> bool {
        match self {
            Self::Free => true,
            Self::Read(done) => done.0.query().unwrap_or(false),
            Self::Handed | Self::Lost => false,
        }
    }
}

/// Copies between memory of one stream and registered host pages that a
/// single kernel launch performs: the Gemma 4 extension's `CopyRuns` gather,
/// where a capture or restore of many row ranges would otherwise queue one
/// copy per range. A run is accepted only when both ends are 16-byte
/// aligned memory the kernel may touch in place (memory of the home stream,
/// or pages registered with HIP) and its length is a multiple of 16; the
/// batch keeps each range allocated and its host pages reserved (an access
/// that refuses conflicting host use and transfers) until the launch's
/// completion settles.
///
/// The kernel reads the descriptors in place from pinned host memory
/// (`hipHostMalloc`, allocated once), through its device alias, as the
/// extension does: [`GATHERS`] regions, used in turn, so a launch needs no
/// upload. Only [`CopyRuns::prepare`] writes a region, and only after the
/// gather that last read it completed; a region whose reader cannot be
/// confirmed finished is never written again, and its memory is leaked
/// rather than freed. The kernel dereferences no pointer this module did
/// not check.
pub struct CopyRuns {
    home: u64,
    capacity: usize,
    /// [`GATHERS`] regions of `capacity` descriptors each.
    descriptors: PinnedBuffer<u64>,
    /// The device address of `descriptors` (`hipHostGetDevicePointer`).
    alias: usize,
    regions: [RegionUse; GATHERS],
    /// The region the next launch reads.
    next: usize,
    runs: Vec<[u64; RUN_WORDS]>,
    longest: u64,
    keep: Vec<Keep>,
}

impl CopyRuns {
    /// A batch of at most `capacity` runs launched on `stream`. Its
    /// descriptor regions are pinned here, once: pinning later would wait
    /// for queued work.
    pub fn new(stream: &Stream, capacity: usize) -> Result<Self, HipError> {
        let words = capacity
            .max(1)
            .checked_mul(RUN_WORDS * GATHERS)
            .filter(|_| u32::try_from(capacity).is_ok())
            .ok_or(HipError::refused("copy-run capacity overflow"))?;
        let descriptors = PinnedBuffer::<u64>::zeroed(words)?;
        let host = descriptors.host()?.as_ptr();
        let mut alias = std::ptr::null_mut::<c_void>();
        // SAFETY: valid out-pointer; `host` is pinned memory hipHostMalloc
        // returned, live while `descriptors` is.
        let status = unsafe { sys::hipHostGetDevicePointer(&mut alias, host.cast_mut().cast(), 0) };
        check(status, "hipHostGetDevicePointer")?;
        if alias.is_null() {
            return Err(HipError::refused("hipHostGetDevicePointer returned null"));
        }
        Ok(Self {
            home: stream.id(),
            capacity,
            descriptors,
            alias: alias as usize,
            regions: std::array::from_fn(|_| RegionUse::Free),
            next: 0,
            runs: Vec::with_capacity(capacity),
            longest: 0,
            keep: Vec::new(),
        })
    }

    /// The stream the batch launches on.
    pub fn home(&self) -> u64 {
        self.home
    }

    pub fn len(&self) -> usize {
        self.runs.len()
    }

    pub fn is_empty(&self) -> bool {
        self.runs.is_empty()
    }

    /// Runs the batch takes before it is full.
    pub fn remaining(&self) -> usize {
        self.capacity - self.runs.len()
    }

    /// No gather launched from this batch still reads its descriptors (the
    /// extension's `GathersIdleLocked`): event queries, never blocking. A
    /// region whose reader cannot be confirmed finished never becomes idle.
    pub fn idle(&self) -> bool {
        self.regions.iter().all(RegionUse::idle)
    }

    /// A run the kernel can copy: 16-byte aligned ends, a nonzero 16-byte
    /// multiple within the launch's slab limit.
    fn admits(from: usize, to: usize, bytes: usize) -> bool {
        (from | to | bytes).is_multiple_of(16) && bytes != 0 && bytes as u64 <= LONGEST_RUN
    }

    /// Adds copies of each source (memory of the home stream) into its
    /// destination; false, changing nothing, when one of them cannot be
    /// gathered or the batch has no room for all.
    pub fn download(&mut self, pieces: Vec<(DeviceSlice<'_, u8>, Region)>) -> bool {
        let home = self.home;
        match self.download_runs(pieces, |source| {
            source.home_stream().is_none_or(|stream| stream == home)
        }) {
            Some((runs, keep)) => {
                self.commit(runs, keep);
                true
            }
            None => false,
        }
    }

    /// [`download`](Self::download) of memory of the stream `fence` was
    /// recorded on, read on `stream`, the batch's own: `stream` first waits,
    /// GPU side, for the work the fence holds (`hipStreamWaitEvent`), so a
    /// later launch of the batch reads the sources after their writers and
    /// after nothing else queued on their stream (the Gemma 4 extension
    /// gathers on a copy stream of its own behind per-session fences). The
    /// holder promises, as for [`Settled::after`], that no work writing the
    /// sources was queued on their stream since the recording, and that
    /// none is until the launch's completion settles. `Ok(false)`, changing
    /// nothing and waiting for nothing, when `download` would refuse or a
    /// source is not memory of the fence's stream.
    pub fn download_fenced(
        &mut self,
        stream: &Stream,
        pieces: Vec<(DeviceSlice<'_, u8>, Region)>,
        fence: &crate::StreamFence,
    ) -> Result<bool, HipError> {
        if stream.id() != self.home {
            return Err(HipError::refused("copy runs of another stream"));
        }
        let owner = fence.stream().ok_or(HipError::refused(
            "copy runs behind an unrecorded stream fence",
        ))?;
        // As for lent rows: memory of the fenced stream, not memory a fork
        // hands over to or lends to a side stream.
        let Some((runs, keep)) = self.download_runs(pieces, |source| {
            source.allocation().home_stream() == Some(owner) && source.home_stream() == Some(owner)
        }) else {
            return Ok(false);
        };
        stream.wait_event(fence.event())?;
        self.commit(runs, keep);
        Ok(true)
    }

    /// The runs of `pieces` with their accesses and memory, each source
    /// admitted by `owned`; `None` when one cannot be gathered or the batch
    /// has no room for all.
    #[allow(clippy::type_complexity)]
    fn download_runs(
        &self,
        pieces: Vec<(DeviceSlice<'_, u8>, Region)>,
        owned: impl Fn(&DeviceSlice<'_, u8>) -> bool,
    ) -> Option<(Vec<(usize, usize, usize)>, Vec<Keep>)> {
        if pieces.len() > self.remaining() {
            return None;
        }
        let mut runs = Vec::with_capacity(pieces.len());
        let mut keep: Vec<Keep> = Vec::with_capacity(2 * pieces.len());
        for (source, destination) in &pieces {
            if !owned(source) || source.len() != destination.len() {
                return None;
            }
            let (to, access) = device_side(destination, true)?;
            if !Self::admits(source.address(), to, source.len()) {
                return None;
            }
            keep.push(access);
            keep.push(Box::new(source.allocation().clone()));
            runs.push((source.address(), to, source.len()));
        }
        Some((runs, keep))
    }

    /// Adds copies of each source into its destination (memory of the home
    /// stream); false, changing nothing, when one of them cannot be gathered
    /// or the batch has no room for all.
    pub fn upload(&mut self, pieces: Vec<(Region, DeviceSliceMut<'_, u8>)>) -> bool {
        if pieces.len() > self.remaining() {
            return false;
        }
        let mut runs = Vec::with_capacity(pieces.len());
        let mut keep: Vec<Keep> = Vec::with_capacity(2 * pieces.len());
        for (source, destination) in &pieces {
            if destination.home_stream() != self.home || source.len() != destination.len() {
                return false;
            }
            let Some((from, access)) = device_side(source, false) else {
                return false;
            };
            if !Self::admits(from, destination.address(), destination.len()) {
                return false;
            }
            keep.push(access);
            keep.push(Box::new(destination.allocation().clone()));
            runs.push((from, destination.address(), destination.len()));
        }
        self.commit(runs, keep);
        true
    }

    fn commit(&mut self, runs: Vec<(usize, usize, usize)>, keep: Vec<Keep>) {
        for (from, to, bytes) in runs {
            self.push(from, to, bytes);
        }
        self.keep.extend(keep);
    }

    fn push(&mut self, from: usize, to: usize, bytes: usize) {
        self.runs.push([from as u64, to as u64, bytes as u64]);
        self.longest = self.longest.max(bytes as u64);
    }

    /// Writes the descriptors into the next region for one launch on
    /// `stream` (the home stream); `None` for an empty batch. When the
    /// gather that last read that region has not finished, waits for it
    /// first (the extension's `hipEventSynchronize(region->done)`). The
    /// launch must use the returned batch and end with
    /// [`PreparedRuns::finish`]. The prepared batch takes the runs and holds
    /// their memory and accesses itself, so a batch that is never finished
    /// (leaked) keeps them, and its region, for good. A refused or failed
    /// preparation drops the runs: none of their copies happens.
    pub fn prepare<'a>(
        &'a mut self,
        stream: &'a Stream,
    ) -> Result<Option<PreparedRuns<'a>>, HipError> {
        if stream.id() != self.home {
            self.clear();
            return Err(HipError::refused("copy runs of another stream"));
        }
        if stream.is_recording() {
            self.clear();
            return Err(HipError::capture_violation("copy runs"));
        }
        if self.runs.is_empty() {
            return Ok(None);
        }
        let region = self.next;
        let base = region * self.capacity * RUN_WORDS;
        let words = self.runs.len() * RUN_WORDS;
        let written = self.settle(region).and_then(|()| {
            self.descriptors.host_mut()?[base..base + words]
                .copy_from_slice(self.runs.as_flattened());
            Ok(())
        });
        if let Err(error) = written {
            self.clear();
            return Err(error);
        }
        self.regions[region] = RegionUse::Handed;
        self.next = (region + 1) % GATHERS;
        let header = RunsHeader {
            runs: (self.alias + base * size_of::<u64>()) as *const c_void,
            count: self.runs.len() as u32,
            reserved: 0,
            longest: self.longest,
        };
        let keep = std::mem::take(&mut self.keep);
        self.clear();
        Ok(Some(PreparedRuns {
            runs: self,
            stream,
            header,
            region,
            keep,
            finished: false,
        }))
    }

    /// Makes `region` free for host writes: waits for the gather that last
    /// read it. A region whose reader cannot be confirmed finished stays
    /// refused.
    fn settle(&mut self, region: usize) -> Result<(), HipError> {
        let settled = match &self.regions[region] {
            RegionUse::Free => return Ok(()),
            RegionUse::Read(done) => done.0.synchronize(),
            RegionUse::Handed | RegionUse::Lost => {
                return Err(HipError::refused("copy-run descriptors may still be read"));
            }
        };
        self.regions[region] = if settled.is_ok() {
            RegionUse::Free
        } else {
            RegionUse::Lost
        };
        settled
    }

    fn clear(&mut self) {
        self.runs.clear();
        self.keep.clear();
        self.longest = 0;
    }
}

impl Drop for CopyRuns {
    fn drop(&mut self) {
        // Gathers may still read the descriptors: the memory is freed after
        // they finished, or leaked when that cannot be confirmed.
        if !(0..GATHERS).all(|region| self.settle(region).is_ok()) {
            self.descriptors
                .set_unknown(HipError::refused("copy-run descriptors may still be read"));
        }
    }
}

/// A batch whose descriptors are written, for one launch of a `copy_runs`
/// launcher on its stream. It holds its descriptor region until
/// [`PreparedRuns::finish`] records the launch's completion behind it.
pub struct PreparedRuns<'a> {
    runs: &'a mut CopyRuns,
    stream: &'a Stream,
    header: RunsHeader,
    region: usize,
    /// The runs' memory and page accesses, until the launch settles.
    keep: Vec<Keep>,
    finished: bool,
}

impl PreparedRuns<'_> {
    /// The stream the runs belong to.
    pub fn home(&self) -> u64 {
        self.runs.home
    }

    /// The header the launcher reads, valid while this batch is borrowed.
    pub fn header(&self) -> *const c_void {
        std::ptr::from_ref::<RunsHeader>(&self.header).cast()
    }

    /// The completion of the launch that `launched` reports: settled after
    /// every run, keeping their memory until then; the descriptor region is
    /// written again only after it. A failed launch drains the stream
    /// before its memory is released.
    pub fn finish(
        mut self,
        launched: Result<(), crate::LaunchError>,
    ) -> Result<Completion, HipError> {
        self.finished = true;
        let keep = std::mem::take(&mut self.keep);
        let recorded = launched
            .map_err(|_| HipError::refused("copy-runs launch failed"))
            .and_then(|()| {
                let event = Event::new()?;
                self.stream.record(&event)?;
                Ok(event)
            });
        match recorded {
            Ok(event) => {
                let done = Arc::new(GatherDone(event));
                self.runs.regions[self.region] = RegionUse::Read(done.clone());
                Ok(Completion::new(Box::new(RunsSignal { done, keep })))
            }
            Err(error) => {
                self.drained(keep);
                Err(error)
            }
        }
    }

    /// Releases `keep` and the region after draining the stream; a stream
    /// that cannot be drained may still run the launch, so its memory stays
    /// claimed and allocated, and the region is never written again.
    fn drained(&mut self, keep: Vec<Keep>) {
        if self.stream.synchronize().is_ok() {
            self.runs.regions[self.region] = RegionUse::Free;
        } else {
            self.runs.regions[self.region] = RegionUse::Lost;
            std::mem::forget(keep);
        }
    }
}

impl Drop for PreparedRuns<'_> {
    fn drop(&mut self) {
        // A launch may have been queued: the memory and the descriptors
        // stay until it ran.
        if !self.finished {
            let keep = std::mem::take(&mut self.keep);
            self.drained(keep);
        }
    }
}

struct RunsSignal {
    done: Arc<GatherDone>,
    keep: Vec<Keep>,
}

impl CompletionSignal for RunsSignal {
    fn ready(&self) -> bool {
        self.done.0.query().unwrap_or(false)
    }

    fn wait(&mut self) -> TransferResult {
        let result = match self.done.0.synchronize() {
            Ok(()) => TransferResult::Succeeded,
            Err(_) => TransferResult::Failed,
        };
        // As a transfer stream's completion: released once waited, also
        // after a failure (the device ran nothing past it).
        self.keep.clear();
        result
    }
}

impl Drop for RunsSignal {
    fn drop(&mut self) {
        if !self.keep.is_empty() {
            let _ = self.done.0.synchronize();
        }
    }
}

#[cfg(test)]
mod host_tests {
    use super::interleaved_rows;

    /// An interleaved copy moves whole rows: every plane holds the same
    /// number, and the host bytes hold exactly those rows of all planes.
    #[test]
    fn interleaved_rows_need_whole_equal_rows() {
        assert_eq!(interleaved_rows([8, 8].into_iter(), 4, 16), Some(2));
        assert_eq!(interleaved_rows([0, 0].into_iter(), 4, 0), Some(0));
        assert_eq!(interleaved_rows([8, 4].into_iter(), 4, 12), None);
        assert_eq!(interleaved_rows([6, 6].into_iter(), 4, 12), None);
        assert_eq!(interleaved_rows([8, 8].into_iter(), 4, 20), None);
        assert_eq!(interleaved_rows([8, 8].into_iter(), 0, 0), None);
        assert_eq!(interleaved_rows(std::iter::empty(), 4, 0), None);
        assert_eq!(interleaved_rows([8, 8].into_iter(), usize::MAX, 0), None);
    }
}

#[cfg(all(test, feature = "gpu"))]
mod tests {
    use super::*;
    use crate::copy_engine::fake::FakeEngine;
    use crate::fault;
    use crate::memory::DeviceBuffer;

    #[test]
    fn failed_pairs_are_quarantined() {
        for operation in [
            "hipEventRecord",
            "hipEventSynchronize",
            "hipStreamSynchronize",
        ] {
            let pool = TransferPool::new(1).expect("pool");
            let mut stream = pool.try_acquire().expect("stream");
            match operation {
                "hipEventRecord" => {
                    fault::inject(operation, 1);
                    assert!(stream.complete().is_err());
                }
                _ => {
                    let mut completion = stream.complete().expect("complete");
                    fault::inject(operation, 1);
                    assert_eq!(completion.wait(), TransferResult::Failed);
                    assert_eq!(completion.wait(), TransferResult::Failed);
                }
            }
            assert_eq!(
                gufo_cache::Stream::synchronize(&mut stream),
                TransferResult::Failed
            );
            drop(stream);
            assert!(pool.try_acquire().is_none(), "{operation}");
        }
    }

    #[test]
    fn failed_copies_drain_and_quarantine() {
        for (bound, operation) in [
            (false, "hipMemcpyAsync"),
            (true, "hipMemcpyAsync"),
            (true, "hipEventRecord"),
        ] {
            let stream = Stream::new().expect("stream");
            let mut device = stream.alloc::<u8>(8192).expect("device");
            let pages = PinnedPages::commit(8192, true).expect("pages");
            let region = Region::new(pages.clone());
            let pool = TransferPool::new(1).expect("pool");
            let mut transfer = pool.try_acquire().expect("transfer");
            // Pageable-sized copies: 8 KiB of registered pages would take the
            // snapshot kernel, which has no injected fault.
            transfer.plain_copies();
            if bound {
                transfer.bind().expect("bind");
            }
            fault::inject(operation, 1);
            assert!(
                transfer
                    .upload(&region, device.as_mut_slice(), &stream)
                    .is_err()
            );
            // The access ended with the drained lease (and, bound, the
            // drained home stream): the host may use the pages.
            drop(transfer);
            assert!(region.copy_from(&[1; 8192]).is_ok());
            assert!(pool.try_acquire().is_none());
        }
    }

    /// Lending settled rows creates, records and waits for no event, and a
    /// restore from them waits for none: the proof is the host
    /// synchronization, which a failure refuses.
    #[test]
    fn lent_rows_use_no_event() {
        let home = Stream::new().expect("stream");
        let mut rows = home.alloc::<u8>(8192).expect("rows");
        home.fill_bytes(rows.as_mut_slice(), 7).expect("fill");
        // A failed (not sticky) synchronization proves nothing.
        fault::inject("hipStreamSynchronize", 1);
        assert!(Settled::new(&home).is_err());
        let settled = Settled::new(&home).expect("settled");
        for operation in [
            "hipEventCreateWithFlags",
            "hipEventRecord",
            "hipStreamWaitEvent",
        ] {
            fault::inject(operation, 1);
        }
        let lent: Vec<Region> = (0..4)
            .map(|i| DeviceRows::lend(rows.slice(i * 2048..(i + 1) * 2048), &settled))
            .collect::<Result<_, _>>()
            .expect("lend");
        let joined = lent[1..]
            .iter()
            .try_fold(lent[0].clone(), |joined, next| joined.join(next))
            .expect("join");
        for operation in [
            "hipEventCreateWithFlags",
            "hipEventRecord",
            "hipStreamWaitEvent",
        ] {
            assert!(fault::take(operation).is_some(), "{operation}");
        }
        // A bound restore from them: one copy and the completion's record.
        let target_stream = Stream::new().expect("stream");
        let mut target = target_stream.alloc::<u8>(8192).expect("target");
        let pool = TransferPool::new(1).expect("pool");
        let mut transfer = pool.try_acquire().expect("transfer");
        transfer.bind().expect("bind");
        fault::inject("hipStreamWaitEvent", 1);
        let mut done = transfer
            .upload(&joined, target.as_mut_slice(), &target_stream)
            .expect("upload");
        assert_eq!(done.wait(), TransferResult::Succeeded);
        assert!(fault::take("hipStreamWaitEvent").is_some());
        let mut back = vec![0; 8192];
        target_stream
            .download(target.as_slice(), &mut back)
            .expect("download");
        assert!(back.iter().all(|&b| b == 7));
    }

    /// One launch's worth of runs (no kernel: the completion follows the
    /// work queued on `stream`, which keeps the region read until then).
    fn gather(
        runs: &mut CopyRuns,
        stream: &Stream,
        source: &Region,
        device: &mut DeviceBuffer<u8>,
    ) -> Result<Completion, HipError> {
        assert!(runs.upload(vec![(source.clone(), device.as_mut_slice())]));
        let prepared = runs.prepare(stream)?.expect("a batch");
        prepared.finish(Ok(()))
    }

    /// A descriptor region is written again only after the gather that last
    /// read it: the third preparation waits for the first launch. A region
    /// whose gather cannot be confirmed finished, or that a leaked batch
    /// holds, is refused for good and never idle. The stream query never
    /// blocks and refuses a capture.
    #[test]
    fn copy_run_regions_wait_for_their_last_gather() {
        let stream = Stream::new().expect("stream");
        let mut busy = stream.alloc::<u8>(256 << 20).expect("busy");
        let mut device = stream.alloc::<u8>(4096).expect("device");
        let source = Region::new(PinnedPages::commit(4096, true).expect("pages"));
        let mut runs = CopyRuns::new(&stream, 4).expect("runs");
        assert!(runs.idle());
        for _ in 0..16 {
            stream.fill_bytes(busy.as_mut_slice(), 1).expect("fill");
        }
        assert!(!stream.query().expect("query"), "the stream is busy");
        let first = gather(&mut runs, &stream, &source, &mut device).expect("first");
        let mut second = gather(&mut runs, &stream, &source, &mut device).expect("second");
        assert!(!runs.idle(), "both regions are read");
        let mut third = gather(&mut runs, &stream, &source, &mut device).expect("third");
        assert!(
            first.ready(),
            "the first region was reused before its gather"
        );
        drop(first);
        assert_eq!(second.wait(), TransferResult::Succeeded);
        assert_eq!(third.wait(), TransferResult::Succeeded);
        assert!(runs.idle());
        assert!(stream.query().expect("query"), "the stream is idle");

        // The next preparation (the second region) cannot confirm its last
        // gather: refused, its runs dropped, and the region stays refused.
        fault::inject("hipEventSynchronize", 1);
        assert!(gather(&mut runs, &stream, &source, &mut device).is_err());
        assert!(runs.is_empty());
        assert!(!runs.idle());
        assert!(gather(&mut runs, &stream, &source, &mut device).is_err());

        // A leaked batch keeps its region; the other one goes on.
        let mut runs = CopyRuns::new(&stream, 4).expect("runs");
        assert!(runs.upload(vec![(source.clone(), device.as_mut_slice())]));
        std::mem::forget(runs.prepare(&stream).expect("prepare").expect("a batch"));
        assert!(!runs.idle());
        let mut next = gather(&mut runs, &stream, &source, &mut device).expect("next");
        assert_eq!(next.wait(), TransferResult::Succeeded);
        assert!(gather(&mut runs, &stream, &source, &mut device).is_err());
        drop(runs);

        let graph = crate::Graph::capture(&stream, |stream| {
            assert!(stream.query().is_err(), "a query during a capture");
            Ok(())
        });
        drop(graph);
    }

    /// A batch on a stream of its own takes memory of another stream behind
    /// a fence of that stream: refused without a recording, on another
    /// stream than the batch's and for memory of a third stream; accepted,
    /// the batch's stream waits for the fenced work, GPU side, before
    /// anything queued on it later, and the batch holds its pages until its
    /// launch settles.
    #[test]
    fn fenced_copy_runs_wait_for_the_fence() {
        let model = Stream::new().expect("stream");
        let copies = Stream::new().expect("stream");
        let other = Stream::new().expect("stream");
        let device = model.alloc::<u8>(4096).expect("device");
        let foreign = other.alloc::<u8>(4096).expect("foreign");
        let mut busy = model.alloc::<u8>(256 << 20).expect("busy");
        let pages = Region::new(PinnedPages::commit(4096, true).expect("pages"));
        let mut runs = CopyRuns::new(&copies, 4).expect("runs");
        let mut fence = crate::StreamFence::new().expect("fence");
        fn piece<'a>(
            source: &'a DeviceBuffer<u8>,
            pages: &Region,
        ) -> Vec<(DeviceSlice<'a, u8>, Region)> {
            vec![(source.as_slice(), pages.clone())]
        }
        assert!(
            runs.download_fenced(&copies, piece(&device, &pages), &fence)
                .is_err(),
            "an unrecorded fence"
        );
        for _ in 0..16 {
            model.fill_bytes(busy.as_mut_slice(), 1).expect("fill");
        }
        fence.record(&model).expect("record");
        assert!(
            runs.download_fenced(&model, piece(&device, &pages), &fence)
                .is_err()
        );
        assert!(
            !runs
                .download_fenced(&copies, piece(&foreign, &pages), &fence)
                .expect("checked")
        );
        assert!(runs.is_empty());
        assert!(
            runs.download_fenced(&copies, piece(&device, &pages), &fence)
                .expect("fenced")
        );
        assert_eq!(runs.len(), 1);
        let after = Event::new().expect("event");
        copies.record(&after).expect("record");
        assert!(
            !after.query().expect("query"),
            "the batch's stream waits for the fenced work"
        );
        assert!(
            pages.copy_from(&[1; 4096]).is_err(),
            "the batch holds the pages"
        );
        let prepared = runs.prepare(&copies).expect("prepare").expect("a batch");
        let mut done = prepared.finish(Ok(())).expect("finish");
        assert_eq!(done.wait(), TransferResult::Succeeded);
        drop(done);
        assert!(after.query().expect("query"));
        assert!(pages.copy_from(&[1; 4096]).is_ok());
        drop(busy);
    }

    /// A shared pool maps lease `i` to lane `i % lanes` (Gufo #1195). A
    /// lease's completion waits for its own fence, not for later work of
    /// another lease on the same lane, and its ordered transfers run on
    /// their home stream without touching the lane.
    #[test]
    fn shared_lanes_fence_each_lease() {
        assert!(TransferPool::with_lanes(2, 3).is_err());
        assert!(TransferPool::with_lanes(2, 0).is_err());
        let pool = TransferPool::with_lanes(4, 2).expect("pool");
        assert_eq!((pool.capacity(), pool.native_streams()), (4, 2));
        let home = Stream::new().expect("stream");
        let mut device = home.alloc::<u8>(8192).expect("device");
        home.fill_bytes(device.as_mut_slice(), 5).expect("fill");
        home.synchronize().expect("settle");
        let region = Region::new(PinnedPages::commit(8192, true).expect("pages"));
        let mut first = pool.try_acquire().expect("first");
        let other = pool.try_acquire().expect("second");
        let mut third = pool.try_acquire().expect("third");
        assert_eq!(first.lease.index % 2, third.lease.index % 2);
        assert!(std::ptr::eq(first.lease.lane(), third.lease.lane()));
        let mut done = first
            .download_settled(&[(device.as_slice(), region.clone())])
            .expect("download");
        // Long work of another lease queued on the same lane behind it.
        let mut busy = home.alloc::<u8>(256 << 20).expect("busy");
        let stream = third.raw();
        let (address, bytes) = (busy.as_mut_slice().as_mut_ptr(), busy.len());
        for _ in 0..16 {
            // SAFETY: a live allocation of `bytes` bytes, kept until the
            // lane drains below.
            let status = unsafe { sys::hipMemsetAsync(address.cast(), 1, bytes, stream) };
            check(status, "hipMemsetAsync").expect("memset");
        }
        let behind = third.complete().expect("complete");
        assert_eq!(done.wait(), TransferResult::Succeeded);
        assert!(!behind.ready(), "the fence waited for the later work");
        assert!(region.to_vec().expect("read").iter().all(|&b| b == 5));
        drop((behind, third));
        drop(busy);
        // An ordered transfer of a shared lease runs on its home stream.
        let mut fourth = pool.try_acquire().expect("fourth");
        let mut done = fourth
            .download(device.as_slice(), &home, &region)
            .expect("download");
        assert!(!lock(&fourth.lease.fence).lane_used);
        assert_eq!(done.wait(), TransferResult::Succeeded);
        drop((done, fourth, first, other));
    }

    /// A failure on a shared lane quarantines every lease on it; a shared
    /// pool exhausted after a quarantine hands out a stream that refuses
    /// every transfer instead of `None`, so consumers stop waiting. An
    /// exclusive pool still reports `None`.
    #[test]
    fn shared_lane_failures_quarantine_the_lane() {
        let pool = TransferPool::with_lanes(4, 2).expect("pool");
        let mut failed = pool.try_acquire().expect("lease");
        let lane = failed.lease.index % 2;
        fault::inject("hipEventRecord", 1);
        assert!(failed.complete().is_err());
        assert_eq!(
            gufo_cache::Stream::synchronize(&mut failed),
            TransferResult::Failed
        );
        drop(failed);
        let healthy: Vec<_> = (0..2)
            .map(|_| pool.try_acquire().expect("healthy lease"))
            .collect();
        assert!(healthy.iter().all(|stream| stream.lease.index % 2 != lane));
        let mut lost = pool.try_acquire().expect("a refusing stream");
        let Err(error) = lost.complete() else {
            panic!("a lost lease completed");
        };
        assert!(error.to_string().contains("lost to quarantine"), "{error}");
        assert_eq!(
            gufo_cache::Stream::synchronize(&mut lost),
            TransferResult::Failed
        );
        drop((lost, healthy));
        assert!(pool.try_acquire().is_some());
        let exclusive = TransferPool::new(1).expect("pool");
        let mut failed = exclusive.try_acquire().expect("lease");
        fault::inject("hipEventRecord", 1);
        assert!(failed.complete().is_err());
        drop(failed);
        assert!(exclusive.try_acquire().is_none());
    }

    /// A bound transfer's copies run on its home stream: when its
    /// completion event fails, the completion drains that stream before it
    /// releases the copies' memory, not only the lease's own stream.
    #[test]
    fn failed_bound_completions_drain_the_home_stream() {
        let stream = Stream::new().expect("stream");
        let mut device = stream.alloc::<u8>(8192).expect("device");
        let mut busy = stream.alloc::<u8>(256 << 20).expect("busy");
        let region = Region::new(PinnedPages::commit(8192, true).expect("pages"));
        let pool = TransferPool::new(1).expect("pool");
        let mut transfer = pool.try_acquire().expect("transfer");
        transfer.bind().expect("bind");
        let mut completion = transfer
            .upload(&region, device.as_mut_slice(), &stream)
            .expect("upload");
        // Work queued on the home stream behind the copy.
        for _ in 0..8 {
            stream.fill_bytes(busy.as_mut_slice(), 1).expect("fill");
        }
        let queued = Event::new().expect("event");
        stream.record(&queued).expect("record");
        fault::inject("hipEventSynchronize", 1);
        assert_eq!(completion.wait(), TransferResult::Failed);
        assert!(queued.query().expect("query"), "the home stream drained");
    }

    /// Performs a fake engine's copy as a blocking HIP copy.
    ///
    /// # Safety
    ///
    /// Both ranges are `bytes` of live memory HIP can copy between.
    unsafe fn hip_copy(destination: usize, source: usize, bytes: usize) {
        // SAFETY: the caller's contract.
        let status = unsafe {
            sys::hipMemcpyWithStream(
                destination as *mut c_void,
                source as *const c_void,
                bytes,
                4, // hipMemcpyDefault
                std::ptr::null_mut(),
            )
        };
        check(status, "fake engine copy").expect("fake engine copy");
    }

    fn fake_engine_pool(engine: &Arc<FakeEngine>, capacity: usize, lanes: usize) -> TransferPool {
        let engine = CopyEngine {
            engine: engine.clone(),
        };
        TransferPool::with_priority(capacity, lanes, RESTORE_PRIORITY, Some(engine)).expect("pool")
    }

    fn device_bytes(stream: &Stream, device: &DeviceBuffer<u8>) -> Vec<u8> {
        let mut bytes = vec![0; device.len()];
        stream
            .download_blocking(device.as_slice(), &mut bytes)
            .expect("download");
        bytes
    }

    /// Engine leases complete when their engine copies do, with no event on
    /// a native stream, so nothing waits behind work queued there; native
    /// work in the same lease is covered too. Releasing a lease waits for
    /// its engine copies, a refused copy fails the lease but not its lane,
    /// and the pool's fences go with the pool (Gufo `EngineTransfers`).
    #[test]
    fn engine_leases_complete_with_their_engine_copies() {
        const BYTES: usize = 8192;
        let engine = Arc::new(FakeEngine::new(hip_copy));
        let pool = fake_engine_pool(&engine, 4, 1);
        assert!(pool.has_engine());
        assert_eq!(engine.live(), 4);
        // Without asking, a lease copies on its stream.
        assert!(!pool.try_acquire().expect("plain").on_engine());

        let home = Stream::new().expect("stream");
        let mut device = home.alloc::<u8>(BYTES).expect("device");
        let mut second = home.alloc::<u8>(BYTES).expect("second");
        home.fill_bytes(device.as_mut_slice(), 0).expect("fill");
        home.fill_bytes(second.as_mut_slice(), 0).expect("fill");
        home.synchronize().expect("settle");
        let source = Region::new(PinnedPages::commit(BYTES, true).expect("pages"));
        source.copy_from(&[7; BYTES]).expect("write");
        let pageable = Region::new(PinnedPages::commit(BYTES, false).expect("pageable"));
        pageable.copy_from(&[9; BYTES]).expect("write");

        let mut lease = pool.try_acquire_engine().expect("engine lease");
        assert!(lease.on_engine());
        fault::inject("hipEventRecord", 1);
        let mut done = lease
            .upload_settled(vec![(source.clone(), device.as_mut_slice())])
            .expect("upload");
        assert!(
            fault::take("hipEventRecord").is_some(),
            "an engine-only completion recorded an event"
        );
        assert_eq!((lease.engine_copies, lease.kernel_copies), (1, 0));
        assert!(!done.ready());
        engine.finish_all();
        assert!(done.ready());
        assert_eq!(done.wait(), TransferResult::Succeeded);
        drop((done, lease));
        assert!(device_bytes(&home, &device).iter().all(|&b| b == 7));

        // Engine and stream work in one lease: both land. Pageable pages are
        // out of the engine's reach.
        home.fill_bytes(device.as_mut_slice(), 0).expect("fill");
        home.synchronize().expect("settle");
        let mut lease = pool.try_acquire_engine().expect("engine lease");
        let mut done = lease
            .upload_settled(vec![
                (source.clone(), device.as_mut_slice()),
                (pageable.clone(), second.as_mut_slice()),
            ])
            .expect("upload");
        assert_eq!(lease.engine_copies, 1);
        engine.finish_all();
        assert_eq!(done.wait(), TransferResult::Succeeded);
        drop((done, lease));
        assert!(device_bytes(&home, &device).iter().all(|&b| b == 7));
        assert!(device_bytes(&home, &second).iter().all(|&b| b == 9));

        // Releasing the completion waits for the engine copies.
        home.fill_bytes(device.as_mut_slice(), 0).expect("fill");
        home.synchronize().expect("settle");
        let waits = engine.state().waits;
        let mut lease = pool.try_acquire_engine().expect("engine lease");
        let done = lease
            .upload_settled(vec![(source.clone(), device.as_mut_slice())])
            .expect("upload");
        drop(done);
        assert!(engine.state().waits > waits);
        drop(lease);
        assert!(device_bytes(&home, &device).iter().all(|&b| b == 7));

        // A refused copy fails the lease, not the native lane.
        engine.state().refuse = true;
        let mut lease = pool.try_acquire_engine().expect("engine lease");
        assert!(
            lease
                .upload_settled(vec![(source.clone(), device.as_mut_slice())])
                .is_err()
        );
        assert_eq!(
            gufo_cache::Stream::synchronize(&mut lease),
            TransferResult::Failed
        );
        engine.state().refuse = false;
        let mut other = pool.try_acquire_engine().expect("a healthy lease");
        assert_eq!(
            gufo_cache::Stream::synchronize(&mut other),
            TransferResult::Succeeded
        );
        drop((lease, other));

        // The cache's lease asks the leasing thread whether to copy on the
        // engine (Gufo `TryAcquire(cache::CopyingBesideDecode())`).
        thread_local! {
            static BESIDE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
        }
        let leases = pool.engine_lease(|| BESIDE.with(std::cell::Cell::get));
        let on_engine = |mut stream: Box<dyn gufo_cache::Stream>| {
            stream
                .downcast_mut::<TransferStream>()
                .expect("a HIP transfer stream")
                .on_engine()
        };
        assert!(!on_engine(leases().expect("lease")));
        BESIDE.with(|beside| beside.set(true));
        assert!(on_engine(leases().expect("lease")));
        BESIDE.with(|beside| beside.set(false));
        drop((leases, pool));
        assert_eq!(engine.live(), 0);

        // A pool without an engine leases stream copies only.
        let plain = TransferPool::with_lanes(2, 1).expect("pool");
        assert!(!plain.has_engine());
        assert!(!plain.try_acquire_engine().expect("lease").on_engine());
    }

    /// The stream classes: restores on two greatest-priority streams, disk
    /// writes on one of their own. A pool whose stream or fence cannot be
    /// created fails, and the fences it created go with it.
    #[test]
    fn stream_classes_and_priority_pools() {
        let classes = StreamClasses::new(None).expect("classes");
        let restore = (classes.restore.capacity(), classes.restore.native_streams());
        let background = (
            classes.background.capacity(),
            classes.background.native_streams(),
        );
        assert_eq!((restore, background), ((16, 2), (8, 1)));
        assert!(!classes.restore.has_engine() && !classes.background.has_engine());
        fault::inject("hipStreamCreateWithPriority", 1);
        assert!(TransferPool::with_priority(2, 1, RESTORE_PRIORITY, None).is_err());
        assert!(fault::take("hipStreamCreateWithPriority").is_none());
        let engine = Arc::new(FakeEngine::new(hip_copy));
        engine.state().fence_limit = Some(2);
        let refused = TransferPool::with_priority(
            4,
            1,
            0,
            Some(CopyEngine {
                engine: engine.clone(),
            }),
        );
        assert!(refused.is_err());
        assert_eq!(engine.live(), 0);
    }
}
