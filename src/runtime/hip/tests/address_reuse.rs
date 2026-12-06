//! Device checks of address ranges mapped by hand
//! (`gufo_mem::address_space`, Gufo's `tests/runtime/mem/address_reuse_test.cpp`):
//! the driver may hand a range given back to the next reservation, and the
//! device reaches the pages last unmapped there until a remap barrier. The
//! stamp of ranges given back only rises, and a region that gave back pages
//! raises it; a scratch arena, the page park and a lendable range reserved
//! after that run the barrier, or note a remap for it, before the device
//! uses them; the park refuses the page when that barrier fails.
//! cargo test --profile gpu-test -p gufo-hip --features gpu,cache --test address_reuse
//!
//! Rust's scratch arenas and lendable ranges keep their addresses for the
//! process, so only regions, park chunks and copy aliases give ranges back:
//! where Gufo's arena and lendable range leave the next reservation dirty,
//! these leave it as it was.
//!
//! Map pages only with the user at the machine: a missed mapping faults the
//! GPU.

#![cfg(feature = "gpu")]
#![allow(clippy::unwrap_used)]

use std::sync::{Mutex, MutexGuard, PoisonError};

use gufo_hip::lendable::create_state_pages_in;
use gufo_hip::{Stream, scratch_arena, vmm};
use gufo_mem::{LendableRange, PAGE_BYTES, RegionShape, RemapBarrier, address_space};

/// One test at a time: the stamp, the barrier, the pool and the park are
/// the process's.
fn serial() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Whether the process's pool is there (demand mapping), else the checks
/// are skipped.
fn demand_mapped() -> bool {
    vmm::enable_demand_mapping();
    if vmm::state_pool().is_none() {
        eprintln!("address_reuse: no demand mapping; skipped");
        return false;
    }
    true
}

/// Whether the ranges given back so far leave a new reservation clean.
fn given_back_clean() -> bool {
    RemapBarrier::clean(address_space::freed_at())
}

/// A region of one page, its page mapped.
fn mapped_region(home: &Stream) -> std::sync::Arc<vmm::StateRegion> {
    let region = vmm::create_state_region(home, RegionShape::new(PAGE_BYTES, 1), None, 1).unwrap();
    region.ensure(1).unwrap();
    region
}

/// Ends a region that had a page mapped: the device may still reach it.
fn give_back_mapped_region(home: &Stream) {
    drop(mapped_region(home));
    assert!(!given_back_clean());
}

/// Ranges given back on two threads may arrive out of order: the later
/// stamp stays.
#[test]
fn given_back_stamp_only_rises() {
    let _serial = serial();
    if !demand_mapped() {
        return;
    }
    let older = RemapBarrier::stamp();
    assert!(RemapBarrier::settle());
    let newer = RemapBarrier::stamp();
    assert!(newer > older);
    address_space::given_back(newer);
    address_space::given_back(older);
    assert_eq!(address_space::freed_at(), newer);
    assert!(!given_back_clean());
    assert!(RemapBarrier::settle());
    assert!(given_back_clean());
}

/// A region that gave back a mapped page leaves the next reservation dirty;
/// one that never mapped a page leaves it clean.
#[test]
fn regions_raise_the_stamp_only_with_pages() {
    let _serial = serial();
    if !demand_mapped() {
        return;
    }
    let home = Stream::new().unwrap();
    give_back_mapped_region(&home);
    assert!(RemapBarrier::settle());
    let region = vmm::create_state_region(&home, RegionShape::new(PAGE_BYTES, 1), None, 1).unwrap();
    assert!(given_back_clean());
    drop(region);
    assert!(given_back_clean());
}

/// The park maps a page at a new chunk where another range gave back pages:
/// it returns the page only after the barrier. So it does for any barrier
/// still pending, as when it reuses an address before its barrier because
/// the park is full. A barrier that fails refuses the page: the address it
/// was mapped at waits for its sweep, and the next park with a working
/// barrier parks it. One test: the first park reserves the park's first
/// chunk.
#[test]
fn park_settles_before_returning() {
    let _serial = serial();
    if !demand_mapped() {
        return;
    }
    let Some(park) = vmm::state_park() else {
        eprintln!("address_reuse: pages cannot be shared; park skipped");
        return;
    };
    let home = Stream::new().unwrap();
    let region = mapped_region(&home);
    region.settle_remaps().unwrap();
    let page = region.share(0, PAGE_BYTES).unwrap();
    give_back_mapped_region(&home);
    let settles = RemapBarrier::stats().settles;
    let parked = park.park(&page).unwrap();
    assert_eq!(RemapBarrier::stats().settles, settles + 1);
    assert!(!RemapBarrier::pending());
    RemapBarrier::note_remap();
    let settles = RemapBarrier::stats().settles;
    assert!(std::sync::Arc::ptr_eq(&park.park(&page).unwrap(), &parked));
    assert_eq!(RemapBarrier::stats().settles, settles + 1);
    assert!(!RemapBarrier::pending());
    drop(parked);

    let region = mapped_region(&home);
    region.settle_remaps().unwrap();
    let page = region.share(0, PAGE_BYTES).unwrap();
    let before = park.stats();
    RemapBarrier::set_translation_flush(Some(|| false));
    RemapBarrier::note_remap();
    let refused = park.park(&page);
    let pending = RemapBarrier::pending();
    let after = park.stats();
    vmm::install_remap_drain();
    assert!(refused.is_none());
    assert!(pending);
    assert_eq!(after.parked, before.parked);
    assert_eq!(after.stale, before.stale + 1);
    let parked = park.park(&page).unwrap();
    assert!(!RemapBarrier::pending());
    assert_eq!(park.stats().parked, before.parked + 1);
    drop(parked);
}

/// An arena reserved after a range gave back pages settles before the first
/// pages it maps there, resident or transient, and only then; its end gives
/// no addresses back.
#[test]
fn scratch_arena_settles_first() {
    let _serial = serial();
    if !demand_mapped() {
        return;
    }
    let home = Stream::new().unwrap();
    for resident in [0, PAGE_BYTES] {
        give_back_mapped_region(&home);
        let settles = RemapBarrier::stats().settles;
        let arena = scratch_arena::reserve(4 * PAGE_BYTES).unwrap();
        assert_eq!(RemapBarrier::stats().settles, settles);
        arena.take(2 * PAGE_BYTES, resident).unwrap();
        assert_eq!(RemapBarrier::stats().settles, settles + u64::from(resident != 0));
        arena.map_transient().unwrap();
        assert_eq!(RemapBarrier::stats().settles, settles + 1);
        drop(arena);
        assert!(given_back_clean());
    }
    assert!(RemapBarrier::settle());
    drop(scratch_arena::reserve(4 * PAGE_BYTES).unwrap());
    assert!(given_back_clean());
}

/// A lendable range reserved after a range gave back pages notes a remap for
/// the first page it commits, so the cache settles before the device writes
/// a capture there; its end gives no addresses back.
#[test]
fn lendable_range_notes_remap() {
    let _serial = serial();
    if !demand_mapped() {
        return;
    }
    let home = Stream::new().unwrap();
    give_back_mapped_region(&home);
    let Some(range) = create_state_pages_in(&vmm::state_pool().unwrap(), PAGE_BYTES) else {
        eprintln!("address_reuse: no lendable range; skipped");
        assert!(RemapBarrier::settle());
        return;
    };
    assert!(!RemapBarrier::pending());
    assert!(range.commit(0, 1, true));
    assert!(RemapBarrier::pending());
    assert!(RemapBarrier::settle());
    assert!(given_back_clean());
    drop(range);
    assert!(given_back_clean());
}
