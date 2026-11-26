//! GPU checks of the RAM cache on state pages (Gufo's
//! `tests/mem/cache_lending_test.cpp`, and the state-page half of
//! `cache_surrender_test.cpp` as it stands while remapping is off): segments
//! take state pages or pinned host pages, the state pages are one pointer for
//! the CPU and the GPU (host writes, transfers both ways, unaligned copies),
//! only state pages are lent to sessions, a lent page's blocks stay reserved
//! until it comes back, the cache's checkpoints are evicted (shed) to free
//! whole pages, a backing that may not lend gives sessions none, and a
//! host-pressure surrender gives back pinned segments only.
//!
//! cargo test --profile gpu-test -p gufo-hip --features gpu,cache --test
//! cache_lending -- --test-threads=1

#![allow(clippy::unwrap_used)]

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use gufo_cache::TransferResult;
use gufo_cache::backing::{BackingBlock, BackingPoolConfig, CommittedBackingPool};
use gufo_cache::{Region as CacheRegion, ResourceCategory, ResourceLedger, ResourceLimits};
use gufo_hip::Stream;
use gufo_hip::cache_backing::{PinnedPageProvider, TransferPool};
use gufo_hip::lendable::create_state_pages_in;
use gufo_hip::vmm::{StatePool, StateRegion, lending_supported, state_backend};
use gufo_mem::{
    LendableRange, PAGE_BYTES, PagePool, RegionShape, background_floor_bytes,
    can_create_pages_without_reclaim, host_available_bytes, host_total_bytes,
};

const BLOCK: usize = 64 << 10;
const SEGMENT: usize = 8 * PAGE_BYTES;
const SEGMENTS: usize = 2;
const CAPACITY: usize = SEGMENTS * SEGMENT;
const METADATA: usize = (1 << 20) + CAPACITY / BLOCK * 1024;

/// A pool of its own whose thread is stopped: it never borrows on its own
/// (it does below the free floor, as right after a large build), so every
/// page moves only through this test's calls.
fn stopped_pool() -> Arc<StatePool> {
    let pool = PagePool::new(
        state_backend().unwrap(),
        Box::new(can_create_pages_without_reclaim),
        Box::new(host_available_bytes),
        background_floor_bytes(host_total_bytes()),
    )
    .unwrap();
    pool.stop();
    pool
}

fn ledger() -> ResourceLedger {
    ResourceLedger::new(ResourceLimits::new(
        CAPACITY + METADATA + (1 << 20),
        CAPACITY + METADATA,
        1 << 20,
        CAPACITY + METADATA,
    ))
}

fn free(ledger: &ResourceLedger) -> usize {
    ledger.snapshot().category(ResourceCategory::BackingFree)
}

/// The payload's bytes as the CPU reads them, and as the GPU copies them
/// into device memory and back.
fn holds(home: &Stream, transfers: &TransferPool, region: &CacheRegion, value: u8) -> bool {
    let host = region.to_vec().unwrap();
    if host.iter().any(|&b| b != value) {
        return false;
    }
    let mut device = home.alloc::<u8>(region.len()).unwrap();
    let mut transfer = transfers.try_acquire().unwrap();
    let mut up = transfer
        .upload(region, device.as_mut_slice(), home)
        .unwrap();
    assert_eq!(up.wait(), TransferResult::Succeeded);
    let mut back = vec![0; region.len()];
    home.download(device.as_slice(), &mut back).unwrap();
    back == host
}

struct Fixture {
    pool: Arc<StatePool>,
    ledger: ResourceLedger,
    backing: CommittedBackingPool,
    held: Arc<Mutex<Vec<BackingBlock>>>,
    sheds: Arc<AtomicUsize>,
    may_lend: Arc<AtomicBool>,
}

/// The first segment takes state pages, the second pinned host pages; one
/// 2 MiB payload per page fills both.
fn filled() -> Option<Fixture> {
    if !lending_supported() {
        eprintln!("no exportable state pages here; skipped");
        return None;
    }
    let pool = stopped_pool();
    let ledger = ledger();
    let range = create_state_pages_in(&pool, CAPACITY).expect("state pages");
    assert!(range.bytes() >= CAPACITY);
    let state_segments = Arc::new(AtomicUsize::new(1));
    let sheds = Arc::new(AtomicUsize::new(0));
    let may_lend = Arc::new(AtomicBool::new(false));
    let held: Arc<Mutex<Vec<BackingBlock>>> = Arc::default();
    let backing = CommittedBackingPool::new(
        &ledger,
        Arc::new(PinnedPageProvider { pin: true }),
        BackingPoolConfig {
            ram_bytes: CAPACITY + METADATA,
            block_bytes: BLOCK,
            metadata_headroom_bytes: METADATA,
            segment_bytes: SEGMENT,
            admit_segment: Some(Arc::new(|_| true)),
            lendable: Some(range),
            admit_state_pages: Some({
                let state_segments = state_segments.clone();
                Arc::new(move |_| {
                    state_segments
                        .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |n| n.checked_sub(1))
                        .is_ok()
                })
            }),
            shed: Some({
                let held = held.clone();
                let sheds = sheds.clone();
                Arc::new(move || {
                    // Eviction: drop one held payload, as retention would.
                    let dropped = held.lock().unwrap().pop().is_some();
                    if dropped {
                        sheds.fetch_add(1, Ordering::SeqCst);
                    }
                    dropped
                })
            }),
            may_lend: Some({
                let may_lend = may_lend.clone();
                Arc::new(move || may_lend.load(Ordering::SeqCst))
            }),
            ..Default::default()
        },
    )
    .unwrap();
    assert!(backing.lends());
    for _ in 0..CAPACITY / PAGE_BYTES {
        let block = backing
            .try_acquire(ResourceCategory::BackingAssigned, PAGE_BYTES)
            .unwrap()
            .expect("block");
        block.bytes().write(&mut |bytes| bytes.fill(0x5a)).unwrap();
        held.lock().unwrap().push(block);
    }
    assert_eq!(backing.committed_bytes(), CAPACITY);
    assert_eq!(backing.pinned_bytes(), SEGMENT);
    Some(Fixture {
        pool,
        ledger,
        backing,
        held,
        sheds,
        may_lend,
    })
}

#[test]
fn sessions_borrow_state_pages_of_the_cache() {
    let Some(fixture) = filled() else {
        return;
    };
    let home = Stream::new().unwrap();
    let transfers = TransferPool::new(2).unwrap();
    // The state segment's pages are one pointer for the CPU and the GPU.
    let first = fixture.held.lock().unwrap()[0].bytes().clone();
    assert!(holds(&home, &transfers, &first, 0x5a));
    // A capture into state pages at unaligned ends, and back.
    let source: Vec<u8> = (0..PAGE_BYTES - 7).map(|i| (i * 31 % 251) as u8).collect();
    let mut device = home.alloc::<u8>(source.len()).unwrap();
    home.upload(&source, device.as_mut_slice()).unwrap();
    let inner = first.sub(3, source.len()).unwrap();
    let mut transfer = transfers.try_acquire().unwrap();
    let mut down = transfer.download(device.as_slice(), &home, &inner).unwrap();
    assert_eq!(down.wait(), TransferResult::Succeeded);
    drop(down);
    drop(transfer);
    assert_eq!(inner.to_vec().unwrap(), source);
    first.write(&mut |bytes| bytes.fill(0x5a)).unwrap();
    drop(first);

    // A backing that may not lend (with the RAM cache off it only stages
    // disk captures) gives sessions no page and sheds nothing.
    let state_pages = SEGMENT / PAGE_BYTES;
    assert_eq!(fixture.pool.borrow(state_pages), 0);
    assert_eq!(fixture.backing.lent_pages(), 0);
    assert_eq!(fixture.sheds.load(Ordering::SeqCst), 0);
    fixture.may_lend.store(true, Ordering::SeqCst);
    // Lending sheds held payloads until state pages are free; host-page
    // segments are never lent.
    let lent = fixture.pool.borrow(state_pages + 4);
    assert_eq!(lent, state_pages);
    assert_eq!(fixture.backing.lent_pages(), state_pages);
    assert!(fixture.sheds.load(Ordering::SeqCst) > 0);
    // The lent pages' blocks are reserved: the cache cannot hand them out.
    let free_before = free(&fixture.ledger);
    {
        let backend = state_backend().unwrap();
        let region = StateRegion::create(
            Some(&fixture.pool),
            &backend,
            &home,
            RegionShape::new(4096, state_pages * PAGE_BYTES / 4096),
            None,
            1,
        )
        .unwrap();
        region.ensure(region.shape().rows).unwrap();
        assert_eq!(fixture.pool.stats().created_on_demand, 0);
        assert_eq!(fixture.backing.lent_pages(), state_pages);
    }
    // The region released the pages: they are back, their blocks free again.
    assert_eq!(fixture.backing.lent_pages(), 0);
    assert!(free(&fixture.ledger) >= free_before + SEGMENT);
    assert_eq!(fixture.backing.lent_pages_total(), state_pages);
    // A page back from a session holds its bytes; a new capture overwrites
    // them and reads back for the CPU and the GPU.
    let block = fixture
        .backing
        .try_acquire(ResourceCategory::BackingAssigned, PAGE_BYTES)
        .unwrap()
        .expect("block");
    block.bytes().write(&mut |bytes| bytes.fill(0x3c)).unwrap();
    assert!(holds(&home, &transfers, block.bytes(), 0x3c));
    drop(block);
    fixture.held.lock().unwrap().clear();
    drop(fixture.backing);
    fixture.pool.release_free(usize::MAX);
}

/// Under host pressure only pinned segments go back while remapping is off:
/// state pages stay committed and keep their payloads for the CPU and the
/// GPU. Tearing the pool down leaves no HIP error.
#[test]
fn surrender_gives_back_pinned_segments_only() {
    let Some(fixture) = filled() else {
        return;
    };
    let home = Stream::new().unwrap();
    let transfers = TransferPool::new(2).unwrap();
    assert_eq!(fixture.backing.surrender(CAPACITY), 0);
    // Free every other state page and the whole host segment.
    let state_pages = SEGMENT / PAGE_BYTES;
    let kept: Vec<CacheRegion> = {
        let mut held = fixture.held.lock().unwrap();
        let blocks: Vec<BackingBlock> = held.drain(..).collect();
        let mut kept = Vec::new();
        for (i, block) in blocks.into_iter().enumerate() {
            if i < state_pages && i % 2 == 1 {
                kept.push(block.bytes().clone());
                held.push(block);
            }
        }
        kept
    };
    assert_eq!(fixture.backing.surrender(CAPACITY), SEGMENT);
    assert_eq!(fixture.backing.committed_bytes(), SEGMENT);
    assert_eq!(fixture.backing.host_page_bytes(), 0);
    for region in &kept {
        assert!(holds(&home, &transfers, region, 0x5a));
    }
    // Nothing more goes, also with every payload gone.
    drop(kept);
    fixture.held.lock().unwrap().clear();
    assert_eq!(fixture.backing.surrender(CAPACITY), 0);
    assert_eq!(fixture.backing.committed_bytes(), SEGMENT);
    drop(fixture.backing);
    fixture.pool.release_free(usize::MAX);
    assert!(home.synchronize().is_ok());
}
