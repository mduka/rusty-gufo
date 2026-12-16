//! Device checks of transient pass scratch (`src/runtime/hip/src/scratch_arena.rs`,
//! Gufo's `tests/mem/scratch_arena_test.cpp`): the resident pages of every
//! buffer stay backed and keep their contents while the transient pages are
//! mapped and released again, transient pages are usable while mapped
//! (copies and memsets reach every carved byte), the reservation bounds
//! carving, sets map apart (their allocations freed on the backend's own
//! thread), and the arena goes with its last buffer. Gufo writes with a
//! kernel; here the device writes with `hipMemsetAsync` and copies.
//! cargo test --profile gpu-test -p gufo-hip --features gpu --test scratch_arena
//!
//! Map pages only with the user at the machine: a missed mapping faults the
//! GPU.

#![cfg(feature = "gpu")]
#![allow(clippy::unwrap_used)]

use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use gufo_hip::scratch_arena::{self, ScratchArena};
use gufo_hip::{DeviceBuffer, Stream, vmm};
use gufo_mem::{PAGE_BYTES, RemapBarrier, ScratchError};

/// One test at a time: the pool and the device are shared.
fn serial() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(PoisonError::into_inner)
}

/// An arena of `pages` pages, or `None` where state is not demand-mapped
/// (callers then allocate their narrow scratch whole).
fn arena(pages: usize) -> Option<Arc<ScratchArena>> {
    vmm::enable_demand_mapping();
    let arena = scratch_arena::reserve(pages * PAGE_BYTES);
    if vmm::state_pool().is_none() {
        assert!(arena.is_none(), "an arena without demand mapping");
        println!("scratch_arena: no demand mapping, arena unavailable");
        return None;
    }
    Some(arena.unwrap())
}

fn words(bytes: usize, salt: u32) -> Vec<u32> {
    (0..bytes / 4).map(|i| salt ^ (i as u32).wrapping_mul(2_654_435_761)).collect()
}

/// Writes the pattern into `[at, at + bytes)` of `buffer` and waits.
fn fill(stream: &Stream, buffer: &mut DeviceBuffer<u32>, at: usize, bytes: usize, salt: u32) {
    let first = at / 4;
    stream.upload(&words(bytes, salt), buffer.slice_mut(first..first + bytes / 4)).unwrap();
}

fn matches(
    stream: &Stream,
    buffer: &DeviceBuffer<u32>,
    at: usize,
    bytes: usize,
    salt: u32,
) -> bool {
    let first = at / 4;
    let mut back = vec![0u32; bytes / 4];
    stream.download(buffer.slice(first..first + bytes / 4), &mut back).unwrap();
    back == words(bytes, salt)
}

#[test]
fn resident_rows_survive_transient_cycles() {
    let _serial = serial();
    let Some(arena) = arena(64) else {
        return;
    };
    let stream = Stream::new().unwrap();
    // Two buffers: 3 pages with the first resident, and 10 pages whose first
    // page and pages 5-6 are resident (two sub-buffers of one carve).
    let mut a: DeviceBuffer<u32> =
        scratch_arena::take(&arena, &stream, 3 * PAGE_BYTES / 4).unwrap();
    arena.map_resident(a.as_slice().address(), PAGE_BYTES).unwrap();
    let mut b: DeviceBuffer<u32> =
        scratch_arena::take(&arena, &stream, 10 * PAGE_BYTES / 4).unwrap();
    let b_at = b.as_slice().address();
    assert_eq!(b_at % PAGE_BYTES, 0);
    arena.map_resident(b_at, PAGE_BYTES / 2).unwrap();
    arena.map_resident(b_at + 5 * PAGE_BYTES, PAGE_BYTES + 1).unwrap();
    assert_eq!(arena.resident_bytes(), 4 * PAGE_BYTES);
    assert_eq!(arena.transient_bytes(), 9 * PAGE_BYTES);
    assert!(!arena.transient_mapped());

    fill(&stream, &mut a, 0, PAGE_BYTES, 1);
    fill(&stream, &mut b, 0, PAGE_BYTES, 2);
    fill(&stream, &mut b, 5 * PAGE_BYTES, 2 * PAGE_BYTES, 3);
    let settles = RemapBarrier::stats().settles;
    for round in 0..3u32 {
        arena.map_transient().unwrap();
        assert!(arena.transient_mapped());
        arena.map_transient().unwrap();
        // Every carved byte is writable now, by copies and by a memset.
        fill(&stream, &mut a, PAGE_BYTES, 2 * PAGE_BYTES, 10 + round);
        fill(&stream, &mut b, PAGE_BYTES, 4 * PAGE_BYTES, 20 + round);
        fill(&stream, &mut b, 7 * PAGE_BYTES, 3 * PAGE_BYTES, 30 + round);
        assert!(matches(&stream, &a, PAGE_BYTES, 2 * PAGE_BYTES, 10 + round));
        assert!(matches(&stream, &b, 7 * PAGE_BYTES, 3 * PAGE_BYTES, 30 + round));
        let tail = PAGE_BYTES / 4..3 * PAGE_BYTES / 4;
        stream.fill_bytes(a.slice_mut(tail.clone()), 0x5a).unwrap();
        let mut back = vec![0u32; tail.len()];
        stream.download(a.slice(tail), &mut back).unwrap();
        assert!(back.iter().all(|&w| w == 0x5a5a_5a5a));
        // A pass holds the pages; a release waits for its end.
        let hold = arena.hold().unwrap();
        assert!(!arena.release_transient());
        drop(hold);
        assert!(arena.release_transient());
        assert!(!arena.transient_mapped());
        // Resident rows kept their contents through the cycle.
        assert!(matches(&stream, &a, 0, PAGE_BYTES, 1));
        assert!(matches(&stream, &b, 0, PAGE_BYTES, 2));
        assert!(matches(&stream, &b, 5 * PAGE_BYTES, 2 * PAGE_BYTES, 3));
    }
    // The second and third map settled the barrier over the released
    // addresses (others may settle too).
    assert!(RemapBarrier::stats().settles >= settles + 2);
    // A no-op when released.
    assert!(arena.release_transient());

    // Carving stops at the reservation, and while transient pages are
    // mapped.
    assert_eq!(arena.take(52 * PAGE_BYTES, 0), Err(ScratchError::Exhausted));
    assert!(scratch_arena::take::<u32>(&arena, &stream, 52 * PAGE_BYTES / 4).is_err());
    arena.map_transient().unwrap();
    assert_eq!(arena.take(PAGE_BYTES, 0), Err(ScratchError::Exhausted));
    assert!(arena.release_transient());
    let c = arena.take(PAGE_BYTES, PAGE_BYTES).unwrap();
    assert_eq!(c, b_at + 10 * PAGE_BYTES);
    // A resident range outside the carved buffers is refused.
    assert_eq!(
        arena.map_resident(arena.base() + 40 * PAGE_BYTES, PAGE_BYTES),
        Err(ScratchError::OutsideArena)
    );
    // The arena goes with its last buffer, through the deferred frees. The
    // last release's thread frees its pages under the deferred queue's gate,
    // which a collect running beside it skips: wait for it first.
    arena.finish_release();
    drop((a, b));
    gufo_hip::collect_deferred_frees();
    assert_eq!(Arc::strong_count(&arena), 1);
    drop(arena);
    gufo_hip::collect_deferred_frees();
}

/// Sets (Gufo #1928): buffers carved after `start_set` map apart from the
/// earlier sets', one set at a time; a release frees the set's allocations
/// on the backend's own thread, and the next map waits for them.
#[test]
fn sets_map_apart() {
    let _serial = serial();
    let Some(arena) = arena(32) else {
        return;
    };
    let stream = Stream::new().unwrap();
    let mut a: DeviceBuffer<u32> =
        scratch_arena::take(&arena, &stream, 3 * PAGE_BYTES / 4).unwrap();
    arena.map_resident(a.as_slice().address(), PAGE_BYTES).unwrap();
    fill(&stream, &mut a, 0, PAGE_BYTES, 1);
    assert_eq!(arena.start_set(), 1);
    assert_eq!(arena.start_set(), 1);
    let mut c: DeviceBuffer<u32> =
        scratch_arena::take(&arena, &stream, 4 * PAGE_BYTES / 4).unwrap();
    assert_eq!(arena.start_set(), 2);
    let mut d: DeviceBuffer<u32> =
        scratch_arena::take(&arena, &stream, 6 * PAGE_BYTES / 4).unwrap();
    assert_eq!(arena.set_transient_bytes(0), 2 * PAGE_BYTES);
    assert_eq!(arena.set_transient_bytes(1), 4 * PAGE_BYTES);
    assert_eq!(arena.set_transient_bytes(2), 6 * PAGE_BYTES);
    assert_eq!(arena.transient_bytes(), 6 * PAGE_BYTES);
    for round in 0..2u32 {
        arena.map_transient_set(1).unwrap();
        assert_eq!(arena.mapped_set(), Some(1));
        assert_eq!(arena.map_transient_set(2), Err(ScratchError::OtherSet));
        fill(&stream, &mut c, 0, 4 * PAGE_BYTES, 40 + round);
        assert!(matches(&stream, &c, 0, 4 * PAGE_BYTES, 40 + round));
        assert!(arena.release_transient());
        arena.map_transient_set(2).unwrap();
        fill(&stream, &mut d, 0, 6 * PAGE_BYTES, 50 + round);
        assert!(matches(&stream, &d, 0, 6 * PAGE_BYTES, 50 + round));
        assert!(arena.release_transient());
        arena.finish_release();
        assert!(matches(&stream, &a, 0, PAGE_BYTES, 1));
    }
    assert_eq!(arena.map_transient_set(3), Err(ScratchError::OtherSet));
    drop((a, c, d));
    gufo_hip::collect_deferred_frees();
    drop(arena);
    gufo_hip::collect_deferred_frees();
}

/// Rust only: buffers over carved pieces never share a byte, and a piece
/// the arena carved without a buffer is not handed out again.
#[test]
fn buffers_never_overlap() {
    let _serial = serial();
    let Some(arena) = arena(8) else {
        return;
    };
    let stream = Stream::new().unwrap();
    let first = scratch_arena::take::<u8>(&arena, &stream, 100).unwrap();
    let skipped = arena.take(PAGE_BYTES, 0).unwrap();
    let second = scratch_arena::take::<f32>(&arena, &stream, 10).unwrap();
    assert_eq!(first.as_slice().address(), arena.base());
    assert_eq!(skipped, arena.base() + PAGE_BYTES);
    assert_eq!(second.as_slice().address(), arena.base() + 2 * PAGE_BYTES);
    // Mapped, the pieces take the arena's memory and give it back after.
    arena.map_transient().unwrap();
    let mut back = vec![0f32; 10];
    stream.download(second.as_slice(), &mut back).unwrap();
    assert!(arena.release_transient());
}
