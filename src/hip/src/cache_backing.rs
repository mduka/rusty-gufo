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
//!   registration is refused they stay pageable host memory. The host reads
//!   and writes them only through [`Memory::read`] and [`Memory::write`],
//!   which refuse a range a device transfer is using, so no Rust reference
//!   ever aliases memory a DMA engine writes.
//! * [`TransferPool`]: stream and event pairs created up front (Gufo #1108);
//!   a [`TransferStream`] lease accepts one transfer and its completion.
//!   Failed pairs are quarantined.
//! * Copies: a copy from or into memory of an execution stream (`home`)
//!   starts after the work queued on `home` so far, and `home` waits for it
//!   before running anything queued later, like a [`Fork`](crate::Fork).
//!   Rows an adapter lends as a [`DeviceRows`] view are read after the work
//!   queued when the view was made; that their bytes do not change while a
//!   transfer reads them is the cache's guard contract (a reader pin holds
//!   off the overwrite). Every copy keeps its memory allocated until its
//!   completion settles.
//! * [`CopyRuns`]: copies between memory of one stream and registered pages
//!   that a model's gather kernel performs in one launch on that stream
//!   (`launch.toml` kind `copy_runs`). This module checks every run and
//!   writes the device array the kernel reads; the launch's completion
//!   keeps the memory and the pages' accesses until it settles.
//!
//! A region never spans two [`PinnedPages`], and each is one registration,
//! so a copy never crosses a registration boundary (Gufo #1117).

use std::any::Any;
use std::ffi::c_void;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use gufo_cache::backing::{PageProvider, resolve};
use gufo_cache::resources::{
    BackingProvider, ComponentCacheHooks, ComponentCacheResources, CopyRows, StagingAllocator,
};
use gufo_cache::{
    Adapter, Completion, CompletionSignal, Memory, Region, ResourceLedger, TransferResult,
};

use crate::deferred;
use crate::error::{HipError, check};
use crate::memory::{Allocation, DeviceBuffer, DeviceSlice, DeviceSliceMut, PinnedBuffer};
use crate::stream::{Event, Stream, device_memory};
use crate::sys;

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// A HIP failure as a cache error.
pub fn cache_error(error: HipError) -> gufo_cache::Error {
    gufo_cache::Error::Runtime(error.to_string())
}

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
        let populated = unsafe {
            libc::madvise(raw, mapped, libc::MADV_NOHUGEPAGE);
            libc::madvise(raw, mapped, libc::MADV_POPULATE_WRITE)
        };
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
        Ok(Arc::new(Self {
            host,
            mapped,
            len: bytes,
            registered,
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

fn release_now(release: PagesRelease) {
    if release.registered {
        // Waits until no capture runs; never refused here, as the release
        // thread captures nothing.
        let _exclusive = deferred::exclusive("hipHostUnregister");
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

/// Completed rows of an execution stream that an adapter lends to the cache
/// ([`Adapter::borrow_rows_view`]). Transfers read them after the work queued
/// on their stream when the view was made. The memory stays allocated while
/// the view lives; that it is not overwritten meanwhile is the cache's
/// mutation-guard contract.
pub struct DeviceRows {
    /// Keeps the memory allocated while the view lives.
    _allocation: Arc<Allocation>,
    address: usize,
    len: usize,
    ready: Mutex<Event>,
}

impl DeviceRows {
    /// A view of `rows`, a range of memory `home` may read.
    pub fn new(rows: DeviceSlice<'_, u8>, home: &Stream) -> Result<Arc<Self>, HipError> {
        if rows.home_stream().is_some_and(|stream| stream != home.id()) {
            return Err(HipError::refused("rows of another stream"));
        }
        let ready = Event::new()?;
        home.record(&ready)?;
        Ok(Arc::new(Self {
            _allocation: rows.allocation().clone(),
            address: rows.address(),
            len: rows.len(),
            ready: Mutex::new(ready),
        }))
    }

    /// The view as a cache region.
    pub fn region(self: &Arc<Self>) -> Region {
        Region::new(self.clone())
    }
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
}

/// One stream with its completion event and the events that order it after
/// and before an execution stream.
struct Pair {
    stream: sys::HipStream,
    done: sys::HipEvent,
    fork: sys::HipEvent,
    join: sys::HipEvent,
}

struct PoolState {
    pairs: Vec<Pair>,
    /// Per pair: leased, quarantined.
    status: Mutex<Vec<(bool, bool)>>,
}

// SAFETY: HIP stream and event handles may be used from any thread; the
// leases order each pair's use.
unsafe impl Send for PoolState {}
// SAFETY: as above; `status` is behind a mutex.
unsafe impl Sync for PoolState {}

impl Drop for PoolState {
    fn drop(&mut self) {
        for pair in &self.pairs {
            // SAFETY: handles created by `TransferPool::new`, destroyed once
            // after their last lease drained.
            unsafe {
                let _ = sys::hipStreamSynchronize(pair.stream);
                let _ = sys::hipStreamDestroy(pair.stream);
                for event in [pair.done, pair.fork, pair.join] {
                    let _ = sys::hipEventDestroy(event);
                }
            }
        }
    }
}

/// Nonblocking transfer streams with their events, created up front. A
/// lease accepts one transfer; a pair returns to the pool once both its
/// stream and its completion are released. Failed pairs are quarantined.
#[derive(Clone)]
pub struct TransferPool {
    state: Arc<PoolState>,
}

impl TransferPool {
    pub fn new(capacity: usize) -> Result<Self, HipError> {
        if capacity == 0 {
            return Err(HipError::refused(
                "transfer pool requires a nonzero capacity",
            ));
        }
        crate::stream::require_build_runtime()?;
        let mut state = PoolState {
            pairs: Vec::with_capacity(capacity),
            status: Mutex::new(vec![(false, false); capacity]),
        };
        for _ in 0..capacity {
            let mut stream = std::ptr::null_mut();
            // SAFETY: valid out-pointer.
            let status =
                unsafe { sys::hipStreamCreateWithFlags(&mut stream, sys::HIP_STREAM_NON_BLOCKING) };
            check(status, "hipStreamCreateWithFlags")?;
            let mut events = [std::ptr::null_mut(); 3];
            let mut created = Ok(());
            for event in &mut events {
                // SAFETY: valid out-pointer.
                let status =
                    unsafe { sys::hipEventCreateWithFlags(event, sys::HIP_EVENT_DISABLE_TIMING) };
                created = created.and(check(status, "hipEventCreateWithFlags"));
            }
            if let Err(error) = created {
                // SAFETY: the handles just created, destroyed once.
                unsafe {
                    let _ = sys::hipStreamDestroy(stream);
                    for event in events.into_iter().filter(|event| !event.is_null()) {
                        let _ = sys::hipEventDestroy(event);
                    }
                }
                return Err(error);
            }
            state.pairs.push(Pair {
                stream,
                done: events[0],
                fork: events[1],
                join: events[2],
            });
        }
        Ok(Self {
            state: Arc::new(state),
        })
    }

    pub fn capacity(&self) -> usize {
        self.state.pairs.len()
    }

    /// A free, healthy pair; `None` when every pair is leased or
    /// quarantined. Creates no HIP object.
    pub fn try_acquire(&self) -> Option<TransferStream> {
        let mut status = lock(&self.state.status);
        let index = status.iter().position(|&(busy, failed)| !busy && !failed)?;
        status[index].0 = true;
        Some(TransferStream {
            lease: Arc::new(Lease {
                state: self.state.clone(),
                index,
                failed: AtomicBool::new(false),
            }),
            sealed: false,
            keep: Vec::new(),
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
}

struct Lease {
    state: Arc<PoolState>,
    index: usize,
    failed: AtomicBool,
}

impl Lease {
    fn pair(&self) -> &Pair {
        &self.state.pairs[self.index]
    }

    /// Settles all submitted work; reports any failure so far.
    fn drain(&self) -> TransferResult {
        // SAFETY: a live stream handle of this lease.
        let status = unsafe { sys::hipStreamSynchronize(self.pair().stream) };
        if check(status, "hipStreamSynchronize").is_err() {
            self.failed.store(true, Ordering::Release);
        }
        if self.failed.load(Ordering::Acquire) {
            TransferResult::Failed
        } else {
            TransferResult::Succeeded
        }
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        let _ = self.drain();
        lock(&self.state.status)[self.index] = (false, self.failed.load(Ordering::Acquire));
    }
}

/// What a transfer keeps alive until its completion settles: memory
/// accesses, regions, device allocations and views.
type Keep = Box<dyn Any + Send>;

struct Signal {
    lease: Arc<Lease>,
    keep: Vec<Keep>,
}

impl CompletionSignal for Signal {
    fn ready(&self) -> bool {
        // SAFETY: a live event handle of this lease.
        let status = unsafe { sys::hipEventQuery(self.lease.pair().done) };
        if status != sys::HIP_SUCCESS && status != sys::HIP_ERROR_NOT_READY {
            self.lease.failed.store(true, Ordering::Release);
        }
        // A query error is no proof that the transfer stopped.
        status == sys::HIP_SUCCESS
    }

    fn wait(&mut self) -> TransferResult {
        // SAFETY: a live event handle of this lease.
        let status = unsafe { sys::hipEventSynchronize(self.lease.pair().done) };
        if check(status, "hipEventSynchronize").is_err() {
            self.lease.failed.store(true, Ordering::Release);
        }
        // Drain on error too: nothing may still use the kept memory.
        let result = self.lease.drain();
        self.keep.clear();
        result
    }
}

impl Drop for Signal {
    fn drop(&mut self) {
        if !self.keep.is_empty() {
            let _ = self.lease.drain();
        }
    }
}

/// A leased transfer stream: one transfer, then its [`Completion`].
pub struct TransferStream {
    lease: Arc<Lease>,
    sealed: bool,
    keep: Vec<Keep>,
}

/// The device address of `pages` at `region`, with an access of the range.
fn host_side(region: &Region, write: bool) -> Result<(*mut u8, Keep), HipError> {
    let resolved = resolve(region).map_err(|_| HipError::refused("invalid cache region"))?;
    let memory: Arc<dyn Any + Send + Sync> = resolved.memory().clone();
    let pages = memory
        .downcast::<PinnedPages>()
        .map_err(|_| HipError::refused("cache region is not host pages"))?;
    let access = pages
        .access(resolved.offset(), resolved.len(), write)
        .map_err(|_| HipError::refused("cache memory is in use"))?;
    let address = pages.address(resolved.offset());
    Ok((address, Box::new((access, region.clone()))))
}

fn device_rows(region: &Region) -> Option<Arc<DeviceRows>> {
    let memory: Arc<dyn Any + Send + Sync> = region.memory().clone();
    memory.downcast::<DeviceRows>().ok()
}

impl TransferStream {
    fn raw(&self) -> sys::HipStream {
        self.lease.pair().stream
    }

    fn open(&self) -> Result<(), HipError> {
        if self.sealed || self.lease.failed.load(Ordering::Acquire) {
            return Err(HipError::refused("transfer stream is sealed or failed"));
        }
        Ok(())
    }

    /// Fails the lease after a submission error: drain and report.
    fn fail(&self, error: HipError) -> HipError {
        self.lease.failed.store(true, Ordering::Release);
        let _ = self.lease.drain();
        error
    }

    /// Orders this stream after the work queued on `home` so far.
    fn follow(&mut self, home: &Stream) -> Result<(), HipError> {
        home.ensure_healthy()?;
        if home.is_recording() {
            return Err(HipError::capture_violation("cache transfer"));
        }
        let pair = self.lease.pair();
        // SAFETY: live handles; `home` is not capturing.
        let status = unsafe { sys::hipEventRecord(pair.fork, home.as_raw()) };
        home.observe(check(status, "hipEventRecord"))?;
        // SAFETY: live handles.
        let status = unsafe { sys::hipStreamWaitEvent(pair.stream, pair.fork, 0) };
        check(status, "hipStreamWaitEvent").map_err(|error| self.fail(error))
    }

    /// Orders the work queued on `home` from now on after this transfer.
    fn join(&mut self, home: &Stream) -> Result<(), HipError> {
        let pair = self.lease.pair();
        // SAFETY: live handles.
        let status = unsafe { sys::hipEventRecord(pair.join, pair.stream) };
        check(status, "hipEventRecord").map_err(|error| self.fail(error))?;
        // SAFETY: live handles; `home` was checked not to capture.
        let status = unsafe { sys::hipStreamWaitEvent(home.as_raw(), pair.join, 0) };
        home.observe(check(status, "hipStreamWaitEvent"))
            .map_err(|error| self.fail(error))
    }

    /// Orders this stream after the work queued when `rows` was made.
    fn after_rows(&mut self, rows: &DeviceRows) -> Result<(), HipError> {
        let ready = lock(&rows.ready);
        // SAFETY: live handles.
        let status = unsafe { sys::hipStreamWaitEvent(self.raw(), ready.as_raw(), 0) };
        check(status, "hipStreamWaitEvent").map_err(|error| self.fail(error))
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

    /// Seals the lease: the completion of everything submitted on it.
    pub fn complete(&mut self) -> Result<Completion, HipError> {
        self.open()?;
        let pair = self.lease.pair();
        // SAFETY: live handles.
        let status = unsafe { sys::hipEventRecord(pair.done, pair.stream) };
        self.sealed = true;
        check(status, "hipEventRecord").map_err(|error| self.fail(error))?;
        Ok(Completion::new(Box::new(Signal {
            lease: self.lease.clone(),
            keep: std::mem::take(&mut self.keep),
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
        self.copy(
            host,
            source.as_ptr(),
            source.len(),
            sys::HIP_MEMCPY_DEVICE_TO_HOST,
        )?;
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
        let rows = device_rows(source);
        let (address, kind) = match &rows {
            Some(rows) => {
                if source.offset() + source.len() > rows.len {
                    return Err(HipError::refused("device rows range out of bounds"));
                }
                self.keep.push(Box::new(rows.clone()));
                (
                    (rows.address + source.offset()) as *const u8,
                    sys::HIP_MEMCPY_DEVICE_TO_DEVICE,
                )
            }
            None => {
                let (host, access) = host_side(source, false)?;
                self.keep.push(access);
                (host.cast_const(), sys::HIP_MEMCPY_HOST_TO_DEVICE)
            }
        };
        self.keep.push(Box::new(destination.allocation().clone()));
        if let Some(rows) = &rows {
            self.after_rows(rows)?;
        }
        self.follow(home)?;
        let bytes = destination.len();
        self.copy(destination.as_mut_ptr(), address, bytes, kind)?;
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
            self.copy(
                host,
                source.as_ptr(),
                source.len(),
                sys::HIP_MEMCPY_DEVICE_TO_HOST,
            )?;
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
            hosts.push(host.cast_const());
        }
        self.follow(home)?;
        for ((_, mut destination), host) in pieces.into_iter().zip(hosts) {
            self.keep.push(Box::new(destination.allocation().clone()));
            let bytes = destination.len();
            self.copy(
                destination.as_mut_ptr(),
                host,
                bytes,
                sys::HIP_MEMCPY_HOST_TO_DEVICE,
            )?;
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
            self.copy(
                host,
                source.as_ptr(),
                source.len(),
                sys::HIP_MEMCPY_DEVICE_TO_HOST,
            )?;
        }
        self.complete()
    }

    /// Copies host pages into several pieces of settled device memory with
    /// one completion (a restore): no stream writes or reads the memory
    /// until the completion settled, which the caller waits for before the
    /// memory's owner runs again.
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
        let mut hosts = Vec::with_capacity(pieces.len());
        for (source, destination) in &pieces {
            let (host, access) = host_side(source, false)?;
            self.keep.push(access);
            self.keep.push(Box::new(destination.allocation().clone()));
            hosts.push(host.cast_const());
        }
        for ((_, mut destination), host) in pieces.into_iter().zip(hosts) {
            let bytes = destination.len();
            self.copy(
                destination.as_mut_ptr(),
                host,
                bytes,
                sys::HIP_MEMCPY_HOST_TO_DEVICE,
            )?;
        }
        self.complete()
    }

    /// Copies lent rows (`source`, a [`DeviceRows`] region) into host pages:
    /// observed rows written to disk from a slot, without its stream.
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
        self.after_rows(&rows)?;
        self.copy(
            host,
            (rows.address + source.offset()) as *const u8,
            source.len(),
            sys::HIP_MEMCPY_DEVICE_TO_HOST,
        )?;
        self.complete()
    }
}

impl gufo_cache::Stream for TransferStream {
    fn synchronize(&mut self) -> TransferResult {
        let result = self.lease.drain();
        self.keep.clear();
        result
    }
}

impl Drop for TransferStream {
    fn drop(&mut self) {
        let _ = self.lease.drain();
        self.keep.clear();
    }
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
/// committed on demand, `hooks.transfer_streams` transfer streams, pinned
/// staging and the observed-row copy.
pub fn component_cache_resources<A: Adapter + ?Sized>(
    adapter: Arc<A>,
    ledger: &ResourceLedger,
    hooks: ComponentCacheHooks,
) -> gufo_cache::Result<ComponentCacheResources<A>> {
    if hooks.transfer_streams == 0 {
        return Err(gufo_cache::Error::InvalidArgument(
            "component cache needs at least one transfer stream",
        ));
    }
    let pool = TransferPool::new(hooks.transfer_streams).map_err(cache_error)?;
    let backing = BackingProvider {
        pages: Arc::new(PinnedPageProvider { pin: true }),
        streams: pool.lease(),
        staging: pinned_staging(),
        copy_observed_rows: Some(copy_observed_rows()),
        owner: Some(Arc::new(pool)),
    };
    gufo_cache::resources::component_cache_resources(adapter, ledger, hooks, backing)
}

/// One copy of a gather launch: the C++ `CopyRun` (`const void* from;
/// void* to; std::uint64_t bytes`), as three words.
const RUN_WORDS: usize = 3;
/// The most bytes one run may copy: 65,535 slabs of 64 KiB (the C++
/// launcher's grid limit).
const LONGEST_RUN: u64 = 65_535 << 16;

/// The host header a copy-runs launcher reads (`launch.toml` kind
/// `copy_runs`): the device array of runs, their count and the longest run.
#[repr(C)]
struct RunsHeader {
    runs: *const c_void,
    count: u32,
    reserved: u32,
    longest: u64,
}

/// The device address of `region` and an access of it while it is
/// registered host pages a kernel reads and writes in place; `None` for any
/// other memory.
fn device_side(region: &Region, write: bool) -> Option<(usize, Keep)> {
    let resolved = resolve(region).ok()?;
    let memory: Arc<dyn Any + Send + Sync> = resolved.memory().clone();
    let pages = memory.downcast::<PinnedPages>().ok()?;
    if !pages.registered {
        return None;
    }
    let access = pages
        .access(resolved.offset(), resolved.len(), write)
        .ok()?;
    let address = pages.address(resolved.offset()) as usize;
    Some((address, Box::new((access, region.clone()))))
}

/// Copies between memory of one stream and registered host pages that a
/// single kernel launch performs: the Gemma 4 extension's `CopyRuns` gather,
/// where a capture or restore of many row ranges would otherwise queue one
/// copy per range. A run is accepted only when both ends are 16-byte
/// aligned memory the kernel may touch in place (memory of the home stream,
/// or pages registered with HIP) and its length is a multiple of 16; the
/// batch keeps each range allocated and its host pages reserved (an access
/// that refuses conflicting host use and transfers) until the launch's
/// completion settles. Descriptors live in this object's device buffer,
/// written only here, so the kernel dereferences no pointer this module did
/// not check.
pub struct CopyRuns {
    home: u64,
    staging: PinnedBuffer<u64>,
    descriptors: DeviceBuffer<u64>,
    runs: Vec<[u64; RUN_WORDS]>,
    longest: u64,
    keep: Vec<Keep>,
}

impl CopyRuns {
    /// A batch of at most `capacity` runs launched on `stream`.
    pub fn new(stream: &Stream, capacity: usize) -> Result<Self, HipError> {
        let words = capacity
            .checked_mul(RUN_WORDS)
            .filter(|_| u32::try_from(capacity).is_ok())
            .ok_or(HipError::refused("copy-run capacity overflow"))?;
        Ok(Self {
            home: stream.id(),
            staging: PinnedBuffer::zeroed(words.max(RUN_WORDS))?,
            descriptors: stream.alloc_persistent::<u64>(words.max(RUN_WORDS))?,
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
        self.descriptors.len() / RUN_WORDS - self.runs.len()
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
        if pieces.len() > self.remaining() {
            return false;
        }
        let mut runs = Vec::with_capacity(pieces.len());
        let mut keep: Vec<Keep> = Vec::with_capacity(2 * pieces.len());
        for (source, destination) in &pieces {
            if source.home_stream().is_some_and(|home| home != self.home)
                || source.len() != destination.len()
            {
                return false;
            }
            let Some((to, access)) = device_side(destination, true) else {
                return false;
            };
            if !Self::admits(source.address(), to, source.len()) {
                return false;
            }
            keep.push(access);
            keep.push(Box::new(source.allocation().clone()));
            runs.push((source.address(), to, source.len()));
        }
        self.commit(runs, keep);
        true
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

    /// Writes the descriptors to the device in the order of `stream` (the
    /// home stream) for one launch; `None` for an empty batch. The launch
    /// must use the returned batch and end with [`PreparedRuns::finish`].
    pub fn prepare<'a>(
        &'a mut self,
        stream: &'a Stream,
    ) -> Result<Option<PreparedRuns<'a>>, HipError> {
        if stream.id() != self.home {
            return Err(HipError::refused("copy runs of another stream"));
        }
        if stream.is_recording() {
            return Err(HipError::capture_violation("copy runs"));
        }
        if self.runs.is_empty() {
            return Ok(None);
        }
        let words = self.runs.len() * RUN_WORDS;
        let prepared = (|| {
            self.staging.host_mut()?[..words].copy_from_slice(self.runs.as_flattened());
            stream.upload_async_front(
                &mut self.staging,
                words,
                self.descriptors.slice_mut(0..words),
            )
        })();
        if let Err(error) = prepared {
            self.clear();
            return Err(error);
        }
        let header = Box::new(RunsHeader {
            runs: self.descriptors.as_slice().as_ptr().cast(),
            count: self.runs.len() as u32,
            reserved: 0,
            longest: self.longest,
        });
        Ok(Some(PreparedRuns {
            runs: self,
            stream,
            header,
            finished: false,
        }))
    }

    fn clear(&mut self) {
        self.runs.clear();
        self.keep.clear();
        self.longest = 0;
    }
}

/// A batch whose descriptors are on the device, for one launch of a
/// `copy_runs` launcher on its stream.
pub struct PreparedRuns<'a> {
    runs: &'a mut CopyRuns,
    stream: &'a Stream,
    header: Box<RunsHeader>,
    finished: bool,
}

impl PreparedRuns<'_> {
    /// The stream the runs belong to.
    pub fn home(&self) -> u64 {
        self.runs.home
    }

    /// The header the launcher reads, valid while this batch lives.
    pub fn header(&self) -> *const c_void {
        std::ptr::from_ref::<RunsHeader>(&self.header).cast()
    }

    /// The completion of the launch that `launched` reports: settled after
    /// every run, keeping their memory until then. A failed launch drains
    /// the stream before its memory is released.
    pub fn finish(
        mut self,
        launched: Result<(), crate::LaunchError>,
    ) -> Result<Completion, HipError> {
        self.finished = true;
        let keep = std::mem::take(&mut self.runs.keep);
        self.runs.clear();
        let recorded = launched
            .map_err(|_| HipError::refused("copy-runs launch failed"))
            .and_then(|()| {
                let event = Event::new()?;
                self.stream.record(&event)?;
                Ok(event)
            });
        match recorded {
            Ok(event) => Ok(Completion::new(Box::new(RunsSignal { event, keep }))),
            Err(error) => {
                let _ = self.stream.synchronize();
                drop(keep);
                Err(error)
            }
        }
    }
}

impl Drop for PreparedRuns<'_> {
    fn drop(&mut self) {
        if !self.finished {
            // A launch may have been queued: the memory stays until it ran.
            let _ = self.stream.synchronize();
            self.runs.clear();
        }
    }
}

struct RunsSignal {
    event: Event,
    keep: Vec<Keep>,
}

impl CompletionSignal for RunsSignal {
    fn ready(&self) -> bool {
        self.event.query().unwrap_or(false)
    }

    fn wait(&mut self) -> TransferResult {
        let result = match self.event.synchronize() {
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
            let _ = self.event.synchronize();
        }
    }
}

#[cfg(all(test, feature = "gpu"))]
mod tests {
    use super::*;
    use crate::fault;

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
        let stream = Stream::new().expect("stream");
        let mut device = stream.alloc::<u8>(8192).expect("device");
        let pages = PinnedPages::commit(8192, true).expect("pages");
        let region = Region::new(pages.clone());
        let pool = TransferPool::new(1).expect("pool");
        let mut transfer = pool.try_acquire().expect("transfer");
        fault::inject("hipMemcpyAsync", 1);
        assert!(
            transfer
                .upload(&region, device.as_mut_slice(), &stream)
                .is_err()
        );
        // The access ended with the drained lease: the host may use the pages.
        drop(transfer);
        assert!(region.copy_from(&[1; 8192]).is_ok());
        assert!(pool.try_acquire().is_none());
    }
}
