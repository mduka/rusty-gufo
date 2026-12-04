//! Kernel-read probes of the remap hazard, for the GPU tests that show
//! whether the remap barrier holds on a host (feature `gpu`): Gufo
//! v0.36.0's `docs/internal/state-memory-shared-pages/{idle2,sdma,rules}.hip`.
//!
//! After `hipMemUnmap` and `hipMemMap` of another page, the device keeps
//! reaching the old page through an address it used until it has been idle
//! for a moment (upstream measured gfx1151, ROCm 10.1, Linux 7.3.3: 44 of 300
//! batches new at once, every one after 100-150 us idle; the copy engine
//! alike; with kernels running back to back on another thread, old pages for
//! more than 200 ms). Each probe gives every page its own constant, remaps
//! addresses, uses them after a [`Wait`], and reads every page through a
//! fresh witness address with a kernel.
//!
//! Old pages stay allocated until the probe ends, so a write that still
//! reaches one lands in memory the probe owns; only
//! [`released_page_writes`] releases a page before its address is used
//! again, and only behind the barrier or an idle wait. A probe ends with the
//! barrier, unmaps and releases its pages, and keeps its addresses reserved.

use std::collections::HashMap;
use std::ffi::c_void;
use std::ptr::NonNull;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use gufo_mem::{DeviceWorkScope, PAGE_BYTES, RemapBarrier};

use crate::error::{HipError, check};
use crate::memory::DeviceBuffer;
use crate::stream::Stream;
use crate::sys;
use crate::vmm::install_remap_drain;

/// Words of one page.
const WORDS: usize = PAGE_BYTES / 4;

mod ffi {
    use crate::sys;

    // SAFETY: the C launchers of shim/remap_probe.hip.
    unsafe extern "C" {
        pub fn gufo_hip_remap_probe_fill(
            data: *mut u32,
            words: usize,
            value: u32,
            stream: sys::HipStream,
        ) -> sys::HipError;
        pub fn gufo_hip_remap_probe_read(
            data: *const u32,
            stride_words: usize,
            count: u32,
            out: *mut u32,
            stream: sys::HipStream,
        ) -> sys::HipError;
    }
}

/// What happens between a remap and the first use of the addresses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Wait {
    /// Nothing: the address is used at once.
    AtOnce,
    /// The device stays idle this long (a busy spin on the host).
    Idle(Duration),
    /// [`RemapBarrier::note_remap`] and [`RemapBarrier::settle`], with the
    /// device drain and the translation flush installed.
    Barrier,
    /// Only [`crate::vmm::flush_translations`]: no idle time, no drain.
    Flush,
}

/// Device work of this process beside the probe.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Beside {
    Nothing,
    /// Another thread runs kernels back to back, each inside a
    /// [`DeviceWorkScope`], so the barrier holds it back.
    BracketedKernels,
    /// Another thread runs kernels back to back that the barrier cannot see.
    Kernels,
}

/// Results of [`remap_batches`] (`idle2.hip`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BatchCounts {
    pub batches: usize,
    /// Batches whose every address reached its new page at the first use.
    pub all_new: usize,
    /// Batches whose canary, remapped last, reached its new page.
    pub canary_new: usize,
    /// Reads where the canary was new while another address was still old.
    pub canary_unsound: usize,
    /// The longest time, polling every 100 us, until a batch that was not
    /// new at once reached every new page.
    pub settled_within: Duration,
    /// Batches that still reached an old page after 500 ms of polling.
    pub never_settled: usize,
    /// Barriers that gave up waiting for a quiet device during the batches.
    pub unquiet_barriers: u64,
}

/// Results of [`engine_copies`] (`sdma.hip`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EngineCounts {
    pub copies: usize,
    /// The copy reached the new page and the old page kept its bytes.
    pub new: usize,
    /// The copy reached the old page.
    pub old: usize,
    pub other: usize,
}

/// Pages, reserved addresses and the mappings between them, owned by one
/// probe, with a stream and a result buffer for its kernels. Kernels and
/// copies reach only addresses this space has mapped now.
struct Space {
    stream: Stream,
    out: DeviceBuffer<u32>,
    handles: Vec<Option<NonNull<c_void>>>,
    /// Mapped page address -> handle index.
    mapped: HashMap<usize, usize>,
}

impl Space {
    fn new() -> Result<Self, HipError> {
        if !crate::vmm::demand_mapping_supported() {
            return Err(HipError::refused("no virtual memory management"));
        }
        install_remap_drain();
        let stream = Stream::new()?;
        let out = stream.alloc_persistent::<u32>(64)?;
        Ok(Self {
            stream,
            out,
            handles: Vec::new(),
            mapped: HashMap::new(),
        })
    }

    /// `pages` pages of new addresses, kept reserved for the process.
    fn reserve(&mut self, pages: usize) -> Result<usize, HipError> {
        let mut base = std::ptr::null_mut();
        // SAFETY: a valid out-pointer; no fixed address is requested.
        let status = unsafe {
            sys::hipMemAddressReserve(
                &mut base,
                pages * PAGE_BYTES,
                PAGE_BYTES,
                std::ptr::null_mut(),
                0,
            )
        };
        check(status, "hipMemAddressReserve")?;
        Ok(base as usize)
    }

    fn create(&mut self) -> Result<usize, HipError> {
        let prop = crate::vmm::page_prop();
        let mut handle = std::ptr::null_mut();
        // SAFETY: valid out-pointer and property struct; one page.
        let status = unsafe { sys::hipMemCreate(&mut handle, PAGE_BYTES, &prop, 0) };
        check(status, "hipMemCreate")?;
        let handle = NonNull::new(handle).ok_or(HipError::refused("hipMemCreate returned null"))?;
        self.handles.push(Some(handle));
        Ok(self.handles.len() - 1)
    }

    fn handle(&self, page: usize) -> Result<NonNull<c_void>, HipError> {
        self.handles
            .get(page)
            .copied()
            .flatten()
            .ok_or(HipError::refused("released probe page"))
    }

    /// Maps `pages[i]` at page `i` from `address`, then makes the run
    /// accessible in one call (as the probes and regions do).
    fn map_run(&mut self, address: usize, pages: &[usize]) -> Result<(), HipError> {
        for (i, &page) in pages.iter().enumerate() {
            let at = address + i * PAGE_BYTES;
            if self.mapped.contains_key(&at) {
                return Err(HipError::refused("probe address mapped already"));
            }
            let handle = self.handle(page)?;
            // SAFETY: `at` is a page of a reservation of this space with no
            // mapping; the handle is a live page.
            let status =
                unsafe { sys::hipMemMap(at as *mut c_void, PAGE_BYTES, 0, handle.as_ptr(), 0) };
            check(status, "hipMemMap")?;
            self.mapped.insert(at, page);
        }
        let desc = crate::vmm::access();
        // SAFETY: every page of the run was mapped above.
        let status = unsafe {
            sys::hipMemSetAccess(address as *mut c_void, pages.len() * PAGE_BYTES, &desc, 1)
        };
        check(status, "hipMemSetAccess")
    }

    fn map(&mut self, address: usize, page: usize) -> Result<(), HipError> {
        self.map_run(address, &[page])
    }

    /// Unmaps `pages` mapped pages from `address` in one call.
    fn unmap(&mut self, address: usize, pages: usize) -> Result<(), HipError> {
        if !(0..pages).all(|i| self.mapped.contains_key(&(address + i * PAGE_BYTES))) {
            return Err(HipError::refused("probe address not mapped"));
        }
        // SAFETY: every page of the run is mapped by this space.
        let status = unsafe { sys::hipMemUnmap(address as *mut c_void, pages * PAGE_BYTES) };
        check(status, "hipMemUnmap")?;
        for i in 0..pages {
            self.mapped.remove(&(address + i * PAGE_BYTES));
        }
        Ok(())
    }

    /// Releases a page mapped nowhere.
    fn release(&mut self, page: usize) -> Result<(), HipError> {
        if self.mapped.values().any(|&mapped| mapped == page) {
            return Err(HipError::refused("probe page still mapped"));
        }
        let handle = self.handle(page)?;
        self.handles[page] = None;
        // SAFETY: a live handle of this space, mapped nowhere, released once.
        let status = unsafe { sys::hipMemRelease(handle.as_ptr()) };
        check(status, "hipMemRelease")
    }

    fn covers(&self, address: usize, bytes: usize) -> bool {
        let first = address - address % PAGE_BYTES;
        (first..address + bytes)
            .step_by(PAGE_BYTES)
            .all(|page| self.mapped.contains_key(&page))
    }

    /// Writes `value` into `words` words from `address` with a kernel and
    /// waits.
    fn fill(&self, address: usize, words: usize, value: u32) -> Result<(), HipError> {
        if !self.covers(address, words * 4) {
            return Err(HipError::refused("probe fill outside mapped pages"));
        }
        // SAFETY: the words lie in pages this space maps (checked); the
        // kernel writes exactly them, and the stream is synchronised before
        // anything unmaps them.
        let status = unsafe {
            ffi::gufo_hip_remap_probe_fill(address as *mut u32, words, value, self.stream.as_raw())
        };
        check(status, "gufo_hip_remap_probe_fill")?;
        self.stream.synchronize()
    }

    /// Reads word `i * stride_words` from `address` for `i < count` with a
    /// kernel.
    fn read(
        &mut self,
        address: usize,
        stride_words: usize,
        count: usize,
    ) -> Result<Vec<u32>, HipError> {
        if count == 0
            || count > 64
            || !(0..count).all(|i| self.covers(address + i * stride_words * 4, 4))
        {
            return Err(HipError::refused("probe read outside mapped pages"));
        }
        let out = self.out.as_mut_slice().as_mut_ptr();
        // SAFETY: every word read lies in a page this space maps (checked),
        // `out` holds 64 words of this stream, and the stream is synchronised
        // by the download below.
        let status = unsafe {
            ffi::gufo_hip_remap_probe_read(
                address as *const u32,
                stride_words,
                count as u32,
                out,
                self.stream.as_raw(),
            )
        };
        check(status, "gufo_hip_remap_probe_read")?;
        let mut words = vec![0; 64];
        self.stream.download(self.out.as_slice(), &mut words)?;
        words.truncate(count);
        Ok(words)
    }

    /// The first word of `page`, read with a kernel through a fresh address.
    fn witness(&mut self, page: usize) -> Result<u32, HipError> {
        let address = self.reserve(1)?;
        self.map(address, page)?;
        let word = self.read(address, 0, 1)?[0];
        self.unmap(address, 1)?;
        Ok(word)
    }
}

impl Drop for Space {
    fn drop(&mut self) {
        let mapped: Vec<usize> = self.mapped.keys().copied().collect();
        for address in mapped {
            let _ = self.unmap(address, 1);
        }
        // Let every translation of the probe's addresses go before the pages
        // go back to the driver; the addresses stay reserved, so a failed
        // settle leaves nothing that reaches the freed pages.
        let _ = RemapBarrier::settle();
        for page in 0..self.handles.len() {
            if self.handles[page].is_some() {
                let _ = self.release(page);
            }
        }
    }
}

fn spin(time: Duration) {
    let end = Instant::now() + time;
    while Instant::now() < end {
        std::hint::spin_loop();
    }
}

fn wait(how: Wait) {
    match how {
        Wait::AtOnce => {}
        Wait::Idle(time) => spin(time),
        Wait::Barrier => {
            RemapBarrier::note_remap();
            // A failed settle shows as old pages in the counts.
            let _ = RemapBarrier::settle();
        }
        Wait::Flush => {
            // A failed flush shows as old pages in the counts.
            let _ = crate::vmm::flush_translations();
        }
    }
}

/// Runs kernels back to back on a stream of its own until `stop`, each
/// inside a [`DeviceWorkScope`] when `bracketed`.
fn kernels_until(stop: &AtomicBool, bracketed: bool) -> Result<(), HipError> {
    let stream = Stream::new()?;
    // 16 MiB: a few tens of microseconds per kernel.
    let words = 4 << 20;
    let mut buffer = stream.alloc_persistent::<u32>(words)?;
    let mut value = 0u32;
    while !stop.load(Ordering::Acquire) {
        let _work = bracketed.then(DeviceWorkScope::new);
        value = value.wrapping_add(1);
        // SAFETY: the buffer holds `words` words of this stream; the stream
        // is synchronised before the next launch and before the buffer
        // drops.
        let status = unsafe {
            ffi::gufo_hip_remap_probe_fill(
                buffer.as_mut_slice().as_mut_ptr(),
                words,
                value,
                stream.as_raw(),
            )
        };
        check(status, "gufo_hip_remap_probe_fill")?;
        stream.synchronize()?;
    }
    Ok(())
}

/// Device work beside a probe, stopped when dropped.
struct Background {
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<Result<(), HipError>>>,
}

impl Background {
    fn start(beside: Beside) -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        let bracketed = match beside {
            Beside::Nothing => None,
            Beside::BracketedKernels => Some(true),
            Beside::Kernels => Some(false),
        };
        let thread = bracketed.map(|bracketed| {
            let stop = stop.clone();
            std::thread::spawn(move || kernels_until(&stop, bracketed))
        });
        // Let the first kernels run before the probe begins.
        if thread.is_some() {
            std::thread::sleep(Duration::from_millis(20));
        }
        Self { stop, thread }
    }

    fn finish(mut self) -> Result<(), HipError> {
        self.stop.store(true, Ordering::Release);
        match self.thread.take().map(JoinHandle::join) {
            Some(Ok(result)) => result,
            Some(Err(_)) => Err(HipError::refused("probe kernel thread panicked")),
            None => Ok(()),
        }
    }
}

impl Drop for Background {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

/// Fills `words` words of `range` from byte `offset` on with `value` by a
/// kernel, and waits: the device writes through its own translation of the
/// addresses, as a model's kernels do (a runtime copy can disagree with a
/// kernel after a remap, Gufo's region test). Refused unless every word lies
/// in a mapped, accessible page, which stays so until the kernel finished.
/// For the GPU tests of regions and the park.
pub fn kernel_fill(
    range: &crate::vmm::VirtualRange,
    offset: usize,
    words: usize,
    value: u32,
) -> Result<(), HipError> {
    let slots = range.locked();
    if !offset.is_multiple_of(4)
        || !words
            .checked_mul(4)
            .is_some_and(|bytes| slots.reaches(offset, bytes))
    {
        return Err(HipError::refused("kernel fill outside mapped pages"));
    }
    if words == 0 {
        return Ok(());
    }
    let stream = Stream::new()?;
    // SAFETY: the words lie in mapped, accessible pages of the range
    // (checked), which stay mapped while `slots` is held; the stream is
    // synchronised before that.
    let status = unsafe {
        ffi::gufo_hip_remap_probe_fill(
            (range.address() + offset) as *mut u32,
            words,
            value,
            stream.as_raw(),
        )
    };
    check(status, "gufo_hip_remap_probe_fill")?;
    stream.synchronize()
}

/// Reads `count` words of `range` (at most 64), the first at byte `offset`
/// and the others `stride_words` apart, with a kernel ([`kernel_fill`]'s
/// rules).
pub fn kernel_sample(
    range: &crate::vmm::VirtualRange,
    offset: usize,
    stride_words: usize,
    count: usize,
) -> Result<Vec<u32>, HipError> {
    let slots = range.locked();
    if !offset.is_multiple_of(4)
        || count == 0
        || count > 64
        || !(0..count).all(|i| {
            stride_words
                .checked_mul(4 * i)
                .and_then(|at| at.checked_add(offset))
                .is_some_and(|at| slots.reaches(at, 4))
        })
    {
        return Err(HipError::refused("kernel sample outside mapped pages"));
    }
    let stream = Stream::new()?;
    let mut out = stream.alloc_persistent::<u32>(64)?;
    // SAFETY: every word read lies in a mapped, accessible page (checked)
    // that stays mapped while `slots` is held; `out` holds 64 words of this
    // stream; the download below synchronises the stream.
    let status = unsafe {
        ffi::gufo_hip_remap_probe_read(
            (range.address() + offset) as *const u32,
            stride_words,
            count as u32,
            out.as_mut_slice().as_mut_ptr(),
            stream.as_raw(),
        )
    };
    check(status, "gufo_hip_remap_probe_read")?;
    let mut words = vec![0; 64];
    stream.download(out.as_slice(), &mut words)?;
    words.truncate(count);
    Ok(words)
}

/// Runs kernels back to back that this process's barrier cannot see, for
/// `time`: the load of a second process beside a probe.
pub fn run_kernels_for(time: Duration) -> Result<(), HipError> {
    let stop = Arc::new(AtomicBool::new(false));
    let thread = {
        let stop = stop.clone();
        std::thread::spawn(move || kernels_until(&stop, false))
    };
    std::thread::sleep(time);
    stop.store(true, Ordering::Release);
    thread
        .join()
        .unwrap_or(Err(HipError::refused("probe kernel thread panicked")))
}

/// Times of [`settle_cost`], one per settle.
#[derive(Clone, Debug, Default)]
pub struct SettleCost {
    /// [`RemapBarrier::settle`] as it runs: drain, drain, flush.
    pub barrier: Vec<Duration>,
    /// The same with Gufo's idle time (#1429's barrier): drain,
    /// [`RemapBarrier::IDLE_MICROS`] idle, drain, flush.
    pub with_idle: Vec<Duration>,
}

/// What a settle costs, and what it would cost with Gufo's idle time, on a
/// device with no other work: `reps` of each, alternating in blocks of 50,
/// each after a noted remap. The idle side runs the barrier's drains, the
/// idle time and the flush directly. Measure it on an otherwise idle
/// machine.
pub fn settle_cost(reps: usize) -> SettleCost {
    crate::vmm::install_remap_drain();
    let mut cost = SettleCost::default();
    while cost.barrier.len() < reps {
        for _ in 0..50 {
            RemapBarrier::note_remap();
            let start = Instant::now();
            let _ = RemapBarrier::settle();
            cost.barrier.push(start.elapsed());
        }
        for _ in 0..50 {
            RemapBarrier::note_remap();
            let start = Instant::now();
            let _ = crate::vmm::drain_device();
            spin(Duration::from_micros(RemapBarrier::IDLE_MICROS));
            let _ = crate::vmm::drain_device();
            let _ = crate::vmm::flush_translations();
            cost.with_idle.push(start.elapsed());
        }
    }
    // Answer the notes of the idle side.
    let _ = RemapBarrier::settle();
    cost
}

/// `idle2.hip`: eight addresses and a canary, remapped `reps` times, each
/// address cycling through five pages with their own constants so an old
/// page never looks new. Before each remap every address is read (so the
/// device caches its translation); after it, `wait`, then one kernel reads
/// all nine. With `pressure_pages`, a kernel touches that many other pages
/// right after the remap (translation pressure).
pub fn remap_batches(
    reps: usize,
    how: Wait,
    beside: Beside,
    pressure_pages: usize,
) -> Result<BatchCounts, HipError> {
    const K: usize = 8;
    const M: usize = 5;
    let mut space = Space::new()?;
    let constant = |set: usize, k: usize| 0x1000 * (set as u32 + 1) + k as u32;
    let mut pages = [[0usize; K + 1]; M];
    for (set, row) in pages.iter_mut().enumerate() {
        for (k, page) in row.iter_mut().enumerate() {
            *page = space.create()?;
            let home = space.reserve(1)?;
            space.map(home, *page)?;
            space.fill(home, WORDS, constant(set, k))?;
            space.unmap(home, 1)?;
        }
    }
    let pressure = if pressure_pages > 0 {
        Some(
            space
                .stream
                .alloc_persistent::<u32>(pressure_pages * WORDS)?,
        )
    } else {
        None
    };
    let x = space.reserve(K + 1)?;
    space.map_run(x, &pages[0])?;
    let background = Background::start(beside);
    let unquiet_before = RemapBarrier::stats().unquiet;
    let mut counts = BatchCounts {
        batches: reps,
        ..BatchCounts::default()
    };
    let mut set = 0;
    for _ in 0..reps {
        space.read(x, WORDS, K + 1)?;
        let next = (set + 1) % M;
        space.unmap(x, K + 1)?;
        space.map_run(x, &pages[next])?;
        if let Some(buffer) = &pressure {
            touch(&space.stream, buffer, &mut space.out)?;
        }
        wait(how);
        let judge = |words: &[u32]| {
            let new = (0..K).filter(|&k| words[k] == constant(next, k)).count();
            (new, words[K] == constant(next, K))
        };
        let (new, canary) = judge(&space.read(x, WORDS, K + 1)?);
        counts.all_new += usize::from(canary && new == K);
        counts.canary_new += usize::from(canary);
        counts.canary_unsound += usize::from(canary && new != K);
        let start = Instant::now();
        let mut done = canary && new == K;
        while !done && start.elapsed() < Duration::from_millis(500) {
            spin(Duration::from_micros(100));
            let (new, canary) = judge(&space.read(x, WORDS, K + 1)?);
            counts.canary_unsound += usize::from(canary && new != K);
            done = canary && new == K;
        }
        if done {
            counts.settled_within = counts.settled_within.max(start.elapsed());
        } else {
            counts.never_settled += 1;
        }
        set = next;
    }
    counts.unquiet_barriers = RemapBarrier::stats().unquiet - unquiet_before;
    background.finish()?;
    Ok(counts)
}

/// Reads one word of every page of `buffer` with kernels, 64 pages at a
/// time.
fn touch(
    stream: &Stream,
    buffer: &DeviceBuffer<u32>,
    out: &mut DeviceBuffer<u32>,
) -> Result<(), HipError> {
    let pages = buffer.len() / WORDS;
    let base = buffer.as_slice().as_ptr();
    for first in (0..pages).step_by(64) {
        let count = (pages - first).min(64);
        // SAFETY: words first * WORDS + i * WORDS for i < count lie inside
        // the buffer (pages * WORDS words) of this stream; `out` holds 64
        // words of this stream; the stream is synchronised below.
        let status = unsafe {
            ffi::gufo_hip_remap_probe_read(
                base.wrapping_add(first * WORDS),
                WORDS,
                count as u32,
                out.as_mut_slice().as_mut_ptr(),
                stream.as_raw(),
            )
        };
        check(status, "gufo_hip_remap_probe_read")?;
    }
    stream.synchronize()
}

/// `rules.hip` cases 40/41 behind a wait: a page is used, unmapped and
/// released, a new page is mapped at the same address, and after `wait`
/// a kernel writes through it. Returns how many writes reached the new page
/// and how many did not. Refused at once: those writes would land in memory
/// the driver had freed (upstream: 0 of 50 reached the new page).
pub fn released_page_writes(reps: usize, how: Wait) -> Result<(usize, usize), HipError> {
    if how == Wait::AtOnce {
        return Err(HipError::refused(
            "writes after a release without a wait reach freed memory",
        ));
    }
    let mut space = Space::new()?;
    let x = space.reserve(1)?;
    let (mut new, mut old) = (0, 0);
    for r in 0..reps {
        let marker = r as u32;
        let first = space.create()?;
        space.map(x, first)?;
        space.fill(x, WORDS, 0x100 + marker)?;
        space.unmap(x, 1)?;
        space.release(first)?;
        let second = space.create()?;
        space.map(x, second)?;
        wait(how);
        space.fill(x, WORDS, 0x200 + marker)?;
        if space.witness(second)? == 0x200 + marker {
            new += 1;
        } else {
            old += 1;
        }
        space.unmap(x, 1)?;
        // A clean slate for the next repetition, before the page goes.
        if !RemapBarrier::settle() {
            return Err(HipError::refused("remap barrier failed"));
        }
        space.release(second)?;
    }
    Ok((new, old))
}

/// `sdma.hip`: an address is touched by a copy-engine copy, remapped to
/// another page, and after `wait` the engine copies other bytes to it.
/// `None` where the device has no copy engine or the engine cannot reach
/// these addresses.
#[cfg(feature = "cache")]
pub fn engine_copies(
    reps: usize,
    how: Wait,
    beside: Beside,
) -> Result<Option<EngineCounts>, HipError> {
    use crate::copy_engine::{EngineFence, device_copy_engine, engine_readable};
    use crate::memory::PinnedBuffer;

    let Some(engine) = device_copy_engine() else {
        return Ok(None);
    };
    let mut space = Space::new()?;
    let page = |value: u32| std::iter::repeat_n(value, WORDS).collect::<Vec<u32>>();
    let sources = [
        PinnedBuffer::from_slice(&page(0xA0))?,
        PinnedBuffer::from_slice(&page(0xA1))?,
    ];
    let source =
        |i: usize| -> Result<*const u8, HipError> { Ok(sources[i].host()?.as_ptr().cast::<u8>()) };
    for i in 0..2 {
        if engine_readable(source(i)? as usize, PAGE_BYTES) != PAGE_BYTES {
            return Ok(None);
        }
    }
    let fence = EngineFence::new(&engine)?;
    let copy = |space: &Space, destination: usize, i: usize| -> Result<(), HipError> {
        if !space.covers(destination, PAGE_BYTES) {
            return Err(HipError::refused("probe copy outside mapped pages"));
        }
        // SAFETY: the destination page is mapped and accessible by this
        // space, and the engine reaches it (checked by the caller); the
        // source is a pinned page the engine reaches (checked above); both
        // stay allocated and untouched until the fence's wait below.
        let queued = unsafe { fence.copy(destination as *mut u8, source(i)?, PAGE_BYTES) };
        fence.wait();
        if queued {
            Ok(())
        } else {
            Err(HipError::refused("copy engine refused the copy"))
        }
    };
    let background = Background::start(beside);
    let mut counts = EngineCounts {
        copies: reps,
        ..EngineCounts::default()
    };
    for _ in 0..reps {
        let x = space.reserve(1)?;
        let (first, second) = (space.create()?, space.create()?);
        let home = space.reserve(1)?;
        space.map(home, second)?;
        space.fill(home, WORDS, 0x11)?;
        space.unmap(home, 1)?;
        space.map(x, first)?;
        if engine_readable(x, PAGE_BYTES) != PAGE_BYTES {
            return Ok(None);
        }
        copy(&space, x, 0)?;
        space.unmap(x, 1)?;
        space.map(x, second)?;
        wait(how);
        copy(&space, x, 1)?;
        let (seen_first, seen_second) = (space.witness(first)?, space.witness(second)?);
        if seen_first == 0xA0 && seen_second == 0xA1 {
            counts.new += 1;
        } else if seen_first == 0xA1 {
            counts.old += 1;
        } else {
            counts.other += 1;
        }
    }
    background.finish()?;
    Ok(Some(counts))
}
