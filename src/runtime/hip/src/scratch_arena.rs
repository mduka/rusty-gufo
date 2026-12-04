//! The HIP calls of Gufo's `src/core/hip/scratch_arena.cpp` (#1265) behind
//! [`gufo_mem::ScratchBackend`]: pass scratch at fixed device addresses
//! whose wide rows take memory only while a wide pass runs. The policy
//! (which pages are resident, when transient pages map, the remap barrier,
//! holds) is gufo-mem's [`gufo_mem::ScratchArena`]; this module reserves the
//! addresses, maps runs of pages (one `hipMemCreate` allocation per run,
//! with the state pool's page properties), unmaps them, and hands out
//! device buffers over carved pieces ([`take`]).
//!
//! A carved buffer spans its widest size, but only mapped pages have
//! memory: a kernel or copy that reaches a page while it is not mapped
//! faults the device, so its owner uses the buffer only while it holds the
//! arena's transient pages ([`gufo_mem::ScratchArena::hold`]) or the pages
//! are resident. Each buffer keeps the arena alive; the arena's end unmaps
//! its pages through the queue of deferred frees, after a device
//! synchronisation outside any capture. The addresses stay reserved for the
//! process afterwards: the device may still hold translations of them to
//! the freed pages, and no later reservation may receive them.

use std::ffi::c_void;
use std::ptr::NonNull;
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError};

use gufo_mem::{PAGE_BYTES, ScratchBackend};

use crate::deferred::{self, Deferred};
use crate::error::{HipError, check};
use crate::memory::{DeviceBuffer, DeviceCopy};
use crate::stream::Stream;
use crate::sys;

/// gufo-mem's arena over this backend.
pub type ScratchArena = gufo_mem::ScratchArena<HipScratchBackend>;
/// A pass's hold of the arena's transient pages.
pub type TransientHold = gufo_mem::TransientHold<HipScratchBackend>;

/// Reserved device addresses of whole pages and which of them are mapped.
/// The host never dereferences them.
#[derive(Debug)]
pub struct ScratchSpace {
    base: NonNull<c_void>,
    pages: usize,
    state: Mutex<SpaceState>,
}

#[derive(Debug)]
struct SpaceState {
    /// One flag per page: mapped now, or kept mapped for good after a failed
    /// unmap.
    mapped: Vec<bool>,
    /// Bytes from the base handed out as buffers ([`take`]); later buffers
    /// start at or after it, so no two buffers share a byte.
    carved: usize,
}

// SAFETY: `base` is a device address the host never dereferences; the
// mappings behind it change only under `state`.
unsafe impl Send for ScratchSpace {}
// SAFETY: as above.
unsafe impl Sync for ScratchSpace {}

impl ScratchSpace {
    fn state(&self) -> MutexGuard<'_, SpaceState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn page_address(&self, index: usize) -> *mut c_void {
        self.base.as_ptr().wrapping_byte_add(index * PAGE_BYTES)
    }

    /// Hands out `[address, address + bytes)` once: refused outside the
    /// reservation and before the end of an earlier claim.
    fn claim(&self, address: usize, bytes: usize) -> Result<(), HipError> {
        let mut state = self.state();
        let base = self.base.as_ptr() as usize;
        let offset = address
            .checked_sub(base)
            .filter(|&offset| offset >= state.carved)
            .ok_or(HipError::refused("scratch buffer overlaps an earlier one"))?;
        let end = offset
            .checked_add(bytes)
            .filter(|&end| end <= self.pages * PAGE_BYTES)
            .ok_or(HipError::refused("scratch buffer outside the arena"))?;
        state.carved = end;
        Ok(())
    }
}

/// One allocation mapped at pages `[first, first + pages)` of a
/// [`ScratchSpace`]. Dropping it without [`ScratchBackend::unmap_runs`] or
/// [`ScratchBackend::release`] keeps its memory mapped for good.
#[derive(Debug)]
pub struct ScratchRun {
    handle: NonNull<c_void>,
    /// The base of the space it is mapped into.
    space: usize,
    first: usize,
    pages: usize,
}

// SAFETY: the handle is an opaque driver id that any thread may unmap and
// release; the run is consumed once by either.
unsafe impl Send for ScratchRun {}

/// The device side of the scratch arenas on device 0; see the module
/// documentation.
#[derive(Debug, Default)]
pub struct HipScratchBackend;

/// Unmaps and releases `run`, which `space` maps, and clears its pages; a
/// failed unmap keeps the pages mapped for good (and so the memory). The
/// caller has ensured that no device work in flight uses the run and that
/// no capture runs (the deferred queue's gate).
fn unmap_run(space: &ScratchSpace, state: &mut SpaceState, run: ScratchRun) {
    let bytes = run.pages * PAGE_BYTES;
    // SAFETY: the run lies inside the space and is mapped there (checked by
    // the caller); nothing on the device uses it (the caller synchronised
    // the device with no capture running).
    let status = unsafe { sys::hipMemUnmap(space.page_address(run.first), bytes) };
    if check(status, "hipMemUnmap").is_err() {
        return;
    }
    // SAFETY: the handle came from hipMemCreate, is mapped nowhere now and
    // is released once, here.
    unsafe {
        let _ = sys::hipMemRelease(run.handle.as_ptr());
    }
    state.mapped[run.first..run.first + run.pages].fill(false);
}

/// Whether `run` is one of `space`'s, with every page mapped.
fn mapped_in(space: &ScratchSpace, state: &SpaceState, run: &ScratchRun) -> bool {
    run.space == space.base.as_ptr() as usize
        && run
            .first
            .checked_add(run.pages)
            .and_then(|end| state.mapped.get(run.first..end))
            .is_some_and(|pages| !pages.is_empty() && pages.iter().all(|&mapped| mapped))
}

impl ScratchBackend for HipScratchBackend {
    type Range = ScratchSpace;
    type Run = ScratchRun;

    fn reserve(&self, pages: usize) -> Option<ScratchSpace> {
        let bytes = pages.checked_mul(PAGE_BYTES).filter(|&bytes| bytes != 0)?;
        let mut base = std::ptr::null_mut();
        // SAFETY: a valid out-pointer; no fixed address is requested.
        let status = unsafe {
            sys::hipMemAddressReserve(&mut base, bytes, PAGE_BYTES, std::ptr::null_mut(), 0)
        };
        check(status, "hipMemAddressReserve").ok()?;
        Some(ScratchSpace {
            base: NonNull::new(base)?,
            pages,
            state: Mutex::new(SpaceState {
                mapped: vec![false; pages],
                carved: 0,
            }),
        })
    }

    fn address(&self, range: &ScratchSpace) -> usize {
        range.base.as_ptr() as usize
    }

    fn map_run(&self, range: &ScratchSpace, first: usize, pages: usize) -> Option<ScratchRun> {
        let mut state = range.state();
        let end = first.checked_add(pages)?;
        if pages == 0 || state.mapped.get(first..end)?.iter().any(|&mapped| mapped) {
            return None;
        }
        let bytes = pages * PAGE_BYTES;
        let prop = crate::vmm::page_prop();
        let mut handle = std::ptr::null_mut();
        // SAFETY: valid out-pointer and property struct; the size is whole
        // pages, a multiple of the granularity (demand mapping is on).
        let status = unsafe { sys::hipMemCreate(&mut handle, bytes, &prop, 0) };
        check(status, "hipMemCreate").ok()?;
        let handle = NonNull::new(handle)?;
        let at = range.page_address(first);
        // SAFETY: the run lies inside the reservation and none of its pages
        // is mapped (checked above, under the lock); the handle is a live
        // allocation of exactly `bytes`.
        let status = unsafe { sys::hipMemMap(at, bytes, 0, handle.as_ptr(), 0) };
        if check(status, "hipMemMap").is_err() {
            // SAFETY: created above, mapped nowhere, released once.
            unsafe {
                let _ = sys::hipMemRelease(handle.as_ptr());
            }
            return None;
        }
        state.mapped[first..end].fill(true);
        let run = ScratchRun {
            handle,
            space: range.base.as_ptr() as usize,
            first,
            pages,
        };
        let desc = crate::vmm::access();
        // SAFETY: the run lies inside the reservation and is mapped; one
        // descriptor.
        let status = unsafe { sys::hipMemSetAccess(at, bytes, &desc, 1) };
        if check(status, "hipMemSetAccess").is_err() {
            // No access was granted, so the device never reached the run.
            // Unmapping may synchronise the device: only with no capture
            // running; otherwise the run stays mapped for good.
            if let Ok(_exclusive) = deferred::exclusive("scratch page unmap") {
                unmap_run(range, &mut state, run);
            }
            return None;
        }
        Some(run)
    }

    fn unmap_runs(
        &self,
        range: &ScratchSpace,
        runs: Vec<ScratchRun>,
    ) -> Result<(), Vec<ScratchRun>> {
        if runs.is_empty() {
            return Ok(());
        }
        // Unmapping waits for the device and may synchronise it: never on a
        // thread that captures, nor beside a capture on another one.
        let Ok(_exclusive) = deferred::exclusive("scratch page release") else {
            return Err(runs);
        };
        // Every pass that read or wrote the runs has finished before they go.
        // SAFETY: no arguments; no capture runs (exclusive).
        let synchronized = unsafe { sys::hipDeviceSynchronize() };
        if check(synchronized, "hipDeviceSynchronize").is_err() {
            return Err(runs);
        }
        let mut state = range.state();
        for run in runs {
            // A run of another space, or not mapped here, is not unmapped:
            // its memory stays where it is.
            if mapped_in(range, &state, &run) {
                unmap_run(range, &mut state, run);
            }
        }
        Ok(())
    }

    fn release(&self, range: ScratchSpace, runs: Vec<ScratchRun>) {
        // After the device's work and outside any capture: the queue runs
        // releases after a device synchronisation with its gate held.
        deferred::defer(Deferred::Release(Box::new(move || {
            let mut state = range.state();
            for run in runs {
                if mapped_in(&range, &state, &run) {
                    unmap_run(&range, &mut state, run);
                }
            }
            // The addresses stay reserved (see the module documentation).
        })));
    }
}

fn backend() -> Arc<HipScratchBackend> {
    static BACKEND: OnceLock<Arc<HipScratchBackend>> = OnceLock::new();
    BACKEND.get_or_init(|| Arc::new(HipScratchBackend)).clone()
}

/// An arena of `capacity` bytes of addresses (`ScratchArena::Reserve`):
/// `None` where state is not demand-mapped (no page pool,
/// [`crate::vmm::state_pool`]), for no capacity, or when the addresses
/// cannot be reserved. Callers then allocate their narrow scratch whole.
pub fn reserve(capacity: usize) -> Option<Arc<ScratchArena>> {
    // Demand mapping is on exactly where the state pool is: the same page
    // properties, and device pages that are host RAM.
    crate::vmm::state_pool()?;
    ScratchArena::reserve(&backend(), capacity).map(Arc::new)
}

/// The next carved piece of `arena` as a buffer of `len` values of `home`
/// (`Take` with no resident bytes). Its pages have memory only while the
/// arena's transient pages are mapped (or the caller made them resident):
/// use it only then.
pub fn take<T: DeviceCopy>(
    arena: &Arc<ScratchArena>,
    home: &Stream,
    len: usize,
) -> Result<DeviceBuffer<T>, HipError> {
    let bytes = len
        .checked_mul(size_of::<T>())
        .ok_or(HipError::refused("scratch buffer size overflow"))?;
    let address = arena
        .take(bytes, 0)
        .map_err(|_| HipError::refused("scratch arena exhausted"))?;
    arena
        .range()
        .ok_or(HipError::refused("scratch arena without addresses"))?
        .claim(address, bytes)?;
    DeviceBuffer::over_scratch(home.inner(), Arc::clone(arena), address, bytes)?.reinterpret()
}
