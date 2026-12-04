//! Gufo's copy engine (`src/core/hip/copy_engine.{hpp,cpp}`, Gufo #1291):
//! copies into device memory on one of the GPU's SDMA engines (HSA async
//! copy), outside every HIP stream and compute queue. Beside running decode
//! graphs, a copy on a stream that shares a hardware queue with them
//! completes only after the whole graph, and one on a queue of its own takes
//! a compute queue from them; the engine does neither. It reads and writes by
//! GPU virtual address, so both sides must be device memory or host memory
//! the device maps at its own address ([`engine_readable`]). Its copies are
//! ordered against no stream: an [`EngineFence`] counts them until they
//! land, and the transfer lease that queued them (`cache_backing`) keeps
//! their memory, and everything else off it, until then.
//!
//! The HSA calls are in `shim/copy_engine.cpp`, compiled against the
//! installed ROCr headers, with ROCr resolved from the runtime HIP loaded
//! (never a second one). Where the runtime, the device's agents or an SDMA
//! engine is missing, [`device_copy_engine`] is `None` and restores keep HIP
//! streams, as in Gufo.

use std::ffi::c_void;
use std::ptr::NonNull;
use std::sync::{Arc, OnceLock};

use crate::error::HipError;

mod ffi {
    use std::ffi::c_void;

    // SAFETY: the declarations match shim/copy_engine.cpp.
    unsafe extern "C" {
        pub fn gufo_hip_copy_engine_open() -> *mut c_void;
        pub fn gufo_hip_copy_engine_create_fence(engine: *mut c_void, fence: *mut u64) -> i32;
        pub fn gufo_hip_copy_engine_destroy_fence(engine: *mut c_void, fence: u64);
        pub fn gufo_hip_copy_engine_copy(
            engine: *mut c_void,
            destination: *mut c_void,
            source: *const c_void,
            bytes: usize,
            fence: u64,
        ) -> i32;
        pub fn gufo_hip_copy_engine_done(engine: *const c_void, fence: u64) -> i32;
        pub fn gufo_hip_copy_engine_wait(engine: *mut c_void, fence: u64);
        pub fn gufo_hip_engine_readable(address: *const c_void, bytes: usize) -> usize;
    }
}

/// A copy engine as transfer leases use it (Gufo's abstract `CopyEngine`):
/// the device's HSA engine, or a fake in the tests. Fences are handles of
/// the engine that created them; [`EngineFence`] owns one.
pub(crate) trait Engine: Send + Sync {
    /// A new fence that counts no copy.
    fn create_fence(&self) -> Result<u64, HipError>;

    /// # Safety
    ///
    /// `fence` came from this engine's `create_fence`, counts no copy in
    /// flight, and is never used again.
    unsafe fn destroy_fence(&self, fence: u64);

    /// Queues a copy of `bytes` from `source` to `destination` that `fence`
    /// counts until the engine finishes it. False when the runtime refused
    /// it; nothing was queued then.
    ///
    /// # Safety
    ///
    /// `fence` is a live fence of this engine; both ranges are `bytes` long
    /// and reachable by the engine at these addresses ([`engine_readable`]),
    /// stay allocated, and nothing else writes the destination or the source
    /// until `fence` clears.
    unsafe fn copy(
        &self,
        destination: *mut u8,
        source: *const u8,
        bytes: usize,
        fence: u64,
    ) -> bool;

    /// Whether every copy `fence` counts has finished.
    ///
    /// # Safety
    ///
    /// `fence` is a live fence of this engine.
    unsafe fn done(&self, fence: u64) -> bool;

    /// Waits until every copy `fence` counts has finished, sleeping rather
    /// than spinning.
    ///
    /// # Safety
    ///
    /// `fence` is a live fence of this engine.
    unsafe fn wait(&self, fence: u64);
}

/// The shim's HSA engine, opened once per process and never closed.
struct HsaEngine(NonNull<c_void>);

// SAFETY: the shim's engine is immutable once opened and never freed; the
// HSA signal and copy calls it makes are thread-safe.
unsafe impl Send for HsaEngine {}
// SAFETY: as above.
unsafe impl Sync for HsaEngine {}

impl Engine for HsaEngine {
    fn create_fence(&self) -> Result<u64, HipError> {
        let mut fence = 0;
        // SAFETY: a live engine and a valid out-pointer.
        let created =
            unsafe { ffi::gufo_hip_copy_engine_create_fence(self.0.as_ptr(), &mut fence) };
        if created == 1 {
            Ok(fence)
        } else {
            Err(HipError::refused("cannot create a copy engine signal"))
        }
    }

    unsafe fn destroy_fence(&self, fence: u64) {
        // SAFETY: a live engine; the caller's contract covers the fence.
        unsafe { ffi::gufo_hip_copy_engine_destroy_fence(self.0.as_ptr(), fence) }
    }

    unsafe fn copy(
        &self,
        destination: *mut u8,
        source: *const u8,
        bytes: usize,
        fence: u64,
    ) -> bool {
        // SAFETY: a live engine; the caller's contract covers the fence and
        // both ranges.
        unsafe {
            ffi::gufo_hip_copy_engine_copy(
                self.0.as_ptr(),
                destination.cast(),
                source.cast(),
                bytes,
                fence,
            ) == 1
        }
    }

    unsafe fn done(&self, fence: u64) -> bool {
        // SAFETY: a live engine; the caller's contract covers the fence.
        unsafe { ffi::gufo_hip_copy_engine_done(self.0.as_ptr(), fence) == 1 }
    }

    unsafe fn wait(&self, fence: u64) {
        // SAFETY: a live engine; the caller's contract covers the fence.
        unsafe { ffi::gufo_hip_copy_engine_wait(self.0.as_ptr(), fence) }
    }
}

/// A copy engine for transfer pools (`TransferPool::with_priority`).
#[derive(Clone)]
pub struct CopyEngine {
    pub(crate) engine: Arc<dyn Engine>,
}

/// The current HIP device's copy engine, opened on first use; `None` where
/// the runtime has none (no ROCr loaded by HIP, no agent at the device's PCI
/// address, no SDMA engine from the CPU to it). Lives for the process (Gufo
/// `DeviceCopyEngine`).
pub fn device_copy_engine() -> Option<CopyEngine> {
    static ENGINE: OnceLock<Option<CopyEngine>> = OnceLock::new();
    ENGINE
        .get_or_init(|| {
            crate::stream::require_build_runtime().ok()?;
            // SAFETY: called once per process (the cell); the shim queries
            // HIP and ROCr and returns an engine it never frees, or null.
            let engine = NonNull::new(unsafe { ffi::gufo_hip_copy_engine_open() })?;
            Some(CopyEngine {
                engine: Arc::new(HsaEngine(engine)),
            })
        })
        .clone()
}

/// One fence of a copy engine (Gufo `CopyEngine::Fence`): counts the copies
/// queued with it until they land, and is reused once they did. Dropping it
/// waits for them before the runtime releases it.
pub(crate) struct EngineFence {
    engine: Arc<dyn Engine>,
    handle: u64,
}

impl EngineFence {
    pub(crate) fn new(engine: &CopyEngine) -> Result<Self, HipError> {
        Ok(Self {
            handle: engine.engine.create_fence()?,
            engine: engine.engine.clone(),
        })
    }

    /// Queues one copy that this fence counts (Gufo `CopyEngine::Copy`);
    /// false when the runtime refused it, and nothing was queued.
    ///
    /// # Safety
    ///
    /// Both ranges are `bytes` long and reachable by the engine at these
    /// addresses ([`engine_readable`]); they stay allocated, and nothing else
    /// writes the destination or the source, until [`done`](Self::done)
    /// reports or [`wait`](Self::wait) returns.
    pub(crate) unsafe fn copy(
        &self,
        destination: *mut u8,
        source: *const u8,
        bytes: usize,
    ) -> bool {
        // SAFETY: this fence is live while `self` is; the caller's contract
        // covers both ranges.
        unsafe { self.engine.copy(destination, source, bytes, self.handle) }
    }

    /// Whether every copy this fence counts has landed.
    pub(crate) fn done(&self) -> bool {
        // SAFETY: this fence is live while `self` is.
        unsafe { self.engine.done(self.handle) }
    }

    /// Waits until every copy this fence counts has landed.
    pub(crate) fn wait(&self) {
        // SAFETY: this fence is live while `self` is.
        unsafe { self.engine.wait(self.handle) }
    }
}

impl Drop for EngineFence {
    fn drop(&mut self) {
        self.wait();
        // SAFETY: created by this engine, its copies landed, and it is
        // destroyed once, with its owner.
        unsafe { self.engine.destroy_fence(self.handle) }
    }
}

/// Bytes from `address` that the copy engine reaches at that address, all
/// inside one HIP allocation or registration: device memory, or registered
/// host memory whose device alias is its own address. Zero when it cannot
/// reach `address` (Gufo `EngineReadable`).
pub(crate) fn engine_readable(address: usize, bytes: usize) -> usize {
    // SAFETY: the shim only asks HIP about the address (pointer attributes
    // and range); nothing is dereferenced.
    unsafe { ffi::gufo_hip_engine_readable(address as *const c_void, bytes) }
}

/// Copies the start of a range of `bytes` on the engine, run by run, as far
/// as the engine reaches both sides: `reach(offset, left)` is how many bytes
/// from `offset` (at most `left`) it reaches, `copy(offset, run)` queues one
/// run. Returns the offset of the first byte it cannot reach; the rest takes
/// the stream path (Gufo's `CopySnapshotToDevice` through a
/// `TransferStream`). A failed copy stops the split.
pub(crate) fn copy_reachable<E>(
    bytes: usize,
    mut reach: impl FnMut(usize, usize) -> usize,
    mut copy: impl FnMut(usize, usize) -> Result<(), E>,
) -> Result<usize, E> {
    let mut done = 0;
    while done < bytes {
        let run = reach(done, bytes - done).min(bytes - done);
        if run == 0 {
            break;
        }
        copy(done, run)?;
        done += run;
    }
    Ok(done)
}

/// A copy engine for the tests (Gufo's `FakeEngine`): copies queue until the
/// test finishes them, or a wait does, as a copy engine's would; `run`
/// performs one. Fences are checked: each is destroyed once, drained.
#[cfg(test)]
pub(crate) mod fake {
    use std::collections::HashMap;
    use std::sync::{Mutex, MutexGuard, PoisonError};

    use super::Engine;
    use crate::error::HipError;

    #[derive(Default)]
    pub(crate) struct FakeState {
        next: u64,
        pending: HashMap<u64, Vec<(usize, usize, usize)>>,
        pub(crate) copies: usize,
        pub(crate) waits: usize,
        pub(crate) refuse: bool,
        /// Fence creation fails once this many fences live.
        pub(crate) fence_limit: Option<usize>,
    }

    pub(crate) struct FakeEngine {
        state: Mutex<FakeState>,
        /// Performs one queued copy (destination, source, bytes).
        ///
        /// # Safety
        ///
        /// Called only for copies whose ranges the engine contract keeps
        /// valid until their fence clears.
        run: unsafe fn(usize, usize, usize),
    }

    impl FakeEngine {
        pub(crate) fn new(run: unsafe fn(usize, usize, usize)) -> Self {
            Self {
                state: Mutex::new(FakeState::default()),
                run,
            }
        }

        pub(crate) fn state(&self) -> MutexGuard<'_, FakeState> {
            self.state.lock().unwrap_or_else(PoisonError::into_inner)
        }

        /// Fences that live.
        pub(crate) fn live(&self) -> usize {
            self.state().pending.len()
        }

        pub(crate) fn finish(&self, fence: u64) {
            let work = std::mem::take(self.state().pending.get_mut(&fence).expect("a live fence"));
            for (destination, source, bytes) in work {
                // SAFETY: queued under the engine contract, which keeps both
                // ranges valid until this fence clears, which this does.
                unsafe { (self.run)(destination, source, bytes) };
            }
        }

        /// Finishes every queued copy (the GPU tests' engine).
        #[cfg(feature = "gpu")]
        pub(crate) fn finish_all(&self) {
            let fences: Vec<u64> = self.state().pending.keys().copied().collect();
            for fence in fences {
                self.finish(fence);
            }
        }
    }

    impl Engine for FakeEngine {
        fn create_fence(&self) -> Result<u64, HipError> {
            let mut state = self.state();
            if state.fence_limit == Some(state.pending.len()) {
                return Err(HipError::refused("fake fence limit"));
            }
            state.next += 1;
            let fence = state.next;
            state.pending.insert(fence, Vec::new());
            Ok(fence)
        }

        unsafe fn destroy_fence(&self, fence: u64) {
            let pending = self.state().pending.remove(&fence);
            assert!(pending.expect("a live fence").is_empty(), "fence in use");
        }

        unsafe fn copy(
            &self,
            destination: *mut u8,
            source: *const u8,
            bytes: usize,
            fence: u64,
        ) -> bool {
            let mut state = self.state();
            if state.refuse {
                return false;
            }
            state.copies += 1;
            state.pending.get_mut(&fence).expect("a live fence").push((
                destination as usize,
                source as usize,
                bytes,
            ));
            true
        }

        unsafe fn done(&self, fence: u64) -> bool {
            self.state().pending[&fence].is_empty()
        }

        // The engine finishes on its own: a wait runs whatever is queued.
        unsafe fn wait(&self, fence: u64) {
            self.state().waits += 1;
            self.finish(fence);
        }
    }
}

#[cfg(test)]
mod host_tests {
    use std::sync::Arc;

    use super::fake::FakeEngine;
    use super::*;

    /// # Safety
    ///
    /// Both ranges are valid host memory of `bytes`, not overlapping.
    unsafe fn host_copy(destination: usize, source: usize, bytes: usize) {
        // SAFETY: the caller's contract.
        unsafe { std::ptr::copy_nonoverlapping(source as *const u8, destination as *mut u8, bytes) }
    }

    /// A fence counts every copy queued with it until they all landed: it is
    /// done only then, one wait covers them all, a refused copy queues
    /// nothing, and dropping the fence waits for its copies before the
    /// engine releases it.
    #[test]
    fn fences_count_their_copies() {
        let engine = Arc::new(FakeEngine::new(host_copy));
        let copy_engine = CopyEngine {
            engine: engine.clone(),
        };
        let fence = EngineFence::new(&copy_engine).expect("fence");
        let other = EngineFence::new(&copy_engine).expect("fence");
        assert_eq!(engine.live(), 2);
        assert!(fence.done() && other.done());
        let source: Vec<u8> = (0..64).collect();
        let mut destination = vec![0_u8; 64];
        let (to, from) = (destination.as_mut_ptr(), source.as_ptr());
        for i in 0..4 {
            // SAFETY: disjoint 16-byte ranges of live vectors, untouched
            // until the wait below.
            let queued =
                unsafe { fence.copy(to.wrapping_add(16 * i), from.wrapping_add(16 * i), 16) };
            assert!(queued);
        }
        assert!(!fence.done() && other.done());
        engine.state().refuse = true;
        // SAFETY: as above; a refused copy queues nothing.
        assert!(!unsafe { other.copy(to, from, 64) });
        assert!(other.done());
        engine.state().refuse = false;
        fence.wait();
        assert!(fence.done());
        assert_eq!(destination, source);
        assert_eq!(engine.state().copies, 4);

        let mut late = vec![0_u8; 64];
        // SAFETY: live vectors, untouched until the fence is dropped.
        assert!(unsafe { other.copy(late.as_mut_ptr(), from, 64) });
        let waits = engine.state().waits;
        drop(other);
        assert!(engine.state().waits > waits, "the drop waited");
        assert_eq!(late, source);
        drop(fence);
        assert_eq!(engine.live(), 0);
    }

    /// The engine takes runs from the start for as long as it reaches both
    /// sides; the first byte it cannot reach ends the split, and a failed
    /// copy stops it.
    #[test]
    fn reachable_prefix_splits_into_runs() {
        let split = |bytes: usize, limit: usize, end: usize| {
            let mut runs = Vec::new();
            let done = copy_reachable(
                bytes,
                |offset, left| {
                    if offset >= end {
                        0
                    } else {
                        left.min(limit).min(end - offset)
                    }
                },
                |offset, run| {
                    runs.push((offset, run));
                    Ok::<(), ()>(())
                },
            )
            .expect("split");
            (runs, done)
        };
        assert_eq!(split(0, 8, 8), (vec![], 0));
        assert_eq!(split(10, 100, 100), (vec![(0, 10)], 10));
        assert_eq!(split(10, 4, 100), (vec![(0, 4), (4, 4), (8, 2)], 10));
        assert_eq!(split(10, 100, 6), (vec![(0, 6)], 6));
        assert_eq!(split(10, 4, 0), (vec![], 0));
        // A reach beyond what is left counts only what is left.
        let done = copy_reachable(
            5,
            |_, _| 99,
            |_, run| {
                assert_eq!(run, 5);
                Ok::<(), ()>(())
            },
        );
        assert_eq!(done, Ok(5));
        let mut calls = 0;
        let failed = copy_reachable(
            10,
            |_, left| left.min(3),
            |_, _| {
                calls += 1;
                if calls == 2 { Err("refused") } else { Ok(()) }
            },
        );
        assert_eq!((failed, calls), (Err("refused"), 2));
    }
}

#[cfg(all(test, feature = "gpu"))]
mod tests {
    use gufo_cache::Memory;

    use super::*;
    use crate::Stream;
    use crate::cache_backing::PinnedPages;

    fn pattern(len: usize) -> Vec<u8> {
        (0..len)
            .map(|i| ((i * 37 + (i >> 11) + (i >> 19)) & 255) as u8)
            .collect()
    }

    fn host_address(pages: &PinnedPages) -> usize {
        let mut address = 0;
        pages
            .read(0, 1, &mut |bytes| address = bytes.as_ptr() as usize)
            .expect("read");
        address
    }

    /// The device's engine copies byte-exactly into device memory, from
    /// device memory and from registered pages, at odd offsets and lengths
    /// (Gufo's `sdmatypes` and `sdmaodd` probes). A fence counts every copy
    /// queued with it until they all landed and is reused afterwards; host
    /// memory without a device alias at its own address is out of reach.
    #[test]
    fn device_engine_copies_byte_exact() {
        const BYTES: usize = 3 << 20;
        let engine = device_copy_engine().expect("gfx1151 has an SDMA copy engine");
        let fence = EngineFence::new(&engine).expect("fence");
        assert!(fence.done());
        let expected = pattern(BYTES);
        let stream = Stream::new().expect("stream");
        let mut source = stream.alloc::<u8>(BYTES).expect("source");
        stream
            .upload(&expected, source.as_mut_slice())
            .expect("upload");
        let mut target = stream.alloc::<u8>(BYTES).expect("target");
        let pages = PinnedPages::commit(BYTES, true).expect("pages");
        assert!(pages.is_registered());
        pages
            .write(0, BYTES, &mut |bytes| bytes.copy_from_slice(&expected))
            .expect("write");
        let host = host_address(&pages);
        let device_source = source.as_slice().address();
        assert_eq!(engine_readable(host + 5, 1000), 1000);
        assert_eq!(engine_readable(host + BYTES - 8, 1000), 8);
        assert_eq!(engine_readable(device_source + 3, 1000), 1000);
        let pageable = PinnedPages::commit(4096, false).expect("pageable");
        assert_eq!(engine_readable(host_address(&pageable), 4096), 0);
        let heap = vec![0_u8; 4096];
        assert_eq!(engine_readable(heap.as_ptr() as usize, 4096), 0);
        let guard = vec![0xcd_u8; BYTES];
        for size in [1, 15, 4095, 4096, 65537, (1 << 20) + 13] {
            for offset in [0, 1, 3, 15, 16] {
                for from_device in [false, true] {
                    stream.upload(&guard, target.as_mut_slice()).expect("guard");
                    stream.synchronize().expect("settle");
                    let from = if from_device { device_source } else { host } + offset;
                    let to = target
                        .as_mut_slice()
                        .as_mut_ptr()
                        .wrapping_add(BYTES - size - offset);
                    // SAFETY: both ranges lie inside live allocations the
                    // engine reaches (checked above); nothing else touches
                    // them until the wait below.
                    assert!(unsafe { fence.copy(to, from as *const u8, size) });
                    fence.wait();
                    assert!(fence.done());
                    let mut actual = vec![0; BYTES];
                    stream
                        .download_blocking(target.as_slice(), &mut actual)
                        .expect("download");
                    let first = BYTES - size - offset;
                    assert_eq!(
                        &actual[first..first + size],
                        &expected[offset..offset + size],
                        "size {size} offset {offset} device {from_device}"
                    );
                    assert!(actual[..first].iter().all(|&b| b == 0xcd));
                    assert!(actual[first + size..].iter().all(|&b| b == 0xcd));
                }
            }
        }
        // One fence counts several copies; one wait covers them all.
        stream.upload(&guard, target.as_mut_slice()).expect("guard");
        stream.synchronize().expect("settle");
        let quarter = BYTES / 4;
        let base = target.as_mut_slice().as_mut_ptr();
        for i in 0..4 {
            // SAFETY: as above; the four ranges are disjoint.
            let queued = unsafe {
                fence.copy(
                    base.wrapping_add(i * quarter),
                    (host + i * quarter) as *const u8,
                    quarter,
                )
            };
            assert!(queued);
        }
        fence.wait();
        let mut actual = vec![0; BYTES];
        stream
            .download_blocking(target.as_slice(), &mut actual)
            .expect("download");
        assert_eq!(actual, expected);
        drop(fence);
    }
}
