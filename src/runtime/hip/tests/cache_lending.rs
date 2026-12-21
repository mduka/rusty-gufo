//! GPU checks of the RAM cache on state pages (Gufo's
//! `tests/mem/cache_lending_test.cpp` and `cache_surrender_test.cpp`):
//! segments take state pages or pinned host pages, the state pages are one
//! pointer for the CPU and the GPU (host writes, transfers both ways,
//! unaligned copies, the snapshot kernel at the pages' own address for whole
//! pages), only state pages are lent to sessions, a lent page's
//! blocks stay reserved until it comes back, the cache's checkpoints are
//! evicted (shed) to free whole pages, a backing that may not lend gives
//! sessions none, and a host-pressure surrender gives back free state pages
//! and pinned segments, the state pages committed again later at their
//! addresses behind the remap barrier.
//!
//! cargo test --profile gpu-test -p gufo-hip --features gpu,cache-testing
//! --test cache_lending

#![allow(clippy::unwrap_used)]

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use gufo_cache::TransferResult;
use gufo_cache::backing::{BackingBlock, BackingPoolConfig, CommittedBackingPool};
use gufo_cache::{Region as CacheRegion, ResourceCategory, ResourceLedger, ResourceLimits};
use gufo_hip::Stream;
use gufo_hip::cache_backing::{PinnedPageProvider, TransferPool};
use gufo_hip::lendable::create_state_pages_in;
use gufo_hip::vmm::{StatePool, StateRegion, lending_supported, state_backend};
use gufo_mem::{
    LendableRange, PAGE_BYTES, PagePool, RegionShape, RemapBarrier, background_floor_bytes,
    can_create_pages_without_reclaim, host_available_bytes, host_floor_bytes, host_total_bytes,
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
        None,
    )
    .unwrap();
    pool.stop();
    pool
}

/// Whether the host lends: lenders get pages from free 2 MiB blocks above
/// the free floor, else by reclaim above the background floor of
/// MemAvailable, and a host below both lends nothing, by design
/// (`region_test.cpp` `Lending`, Gufo #1363).
fn host_lends() -> bool {
    let bytes = CAPACITY as u64;
    if can_create_pages_without_reclaim(bytes)
        || host_available_bytes() >= host_floor_bytes().saturating_add(bytes)
    {
        return true;
    }
    eprintln!("host below its floors; lending skipped");
    false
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
    let mut up = transfer.upload(region, device.as_mut_slice(), home).unwrap();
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
    if !host_lends() {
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
    Some(Fixture { pool, ledger, backing, held, sheds, may_lend })
}

/// One test at a time, as upstream's run in one thread: the page pool, the
/// ledger and the device's free memory the surrender checks are shared.
fn serial() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(PoisonError::into_inner)
}

#[test]
fn sessions_borrow_state_pages_of_the_cache() {
    let _serial = serial();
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
    // Unaligned ends take `hipMemcpyAsync`, HIP telling the pages by their
    // pointer.
    let copies = transfer.kernel_copies();
    drop((down, transfer));
    assert_eq!(copies, 0);
    assert_eq!(inner.to_vec().unwrap(), source);
    // A whole page takes the snapshot kernel both ways, at the pages' own
    // address as their device alias (Gufo's `CopySnapshot`).
    let pattern: Vec<u8> = (0..first.len()).map(|i| (i * 7 % 253) as u8).collect();
    let mut whole = home.alloc::<u8>(first.len()).unwrap();
    home.upload(&pattern, whole.as_mut_slice()).unwrap();
    let mut transfer = transfers.try_acquire().unwrap();
    let mut down = transfer.download(whole.as_slice(), &home, &first).unwrap();
    assert_eq!(down.wait(), TransferResult::Succeeded);
    let copies = transfer.kernel_copies();
    drop((down, transfer));
    assert_eq!(copies, 1);
    assert_eq!(first.to_vec().unwrap(), pattern);
    let mut back = home.alloc::<u8>(first.len()).unwrap();
    let mut transfer = transfers.try_acquire().unwrap();
    let mut up = transfer.upload(&first, back.as_mut_slice(), &home).unwrap();
    assert_eq!(up.wait(), TransferResult::Succeeded);
    let copies = transfer.kernel_copies();
    drop((up, transfer));
    assert_eq!(copies, 1);
    let mut restored = vec![0; first.len()];
    home.download(back.as_slice(), &mut restored).unwrap();
    assert_eq!(restored, pattern);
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

/// Under host pressure (Gufo's `cache_surrender_test.cpp`) only units whose
/// blocks are all free go back, whole state pages first, then whole pinned
/// segments; the payloads that stay keep their bytes for the CPU and the
/// GPU, and the released state pages' blocks stay reserved. Growth commits
/// them again at their addresses before any new segment, under the same
/// admission rule, and the device reaches them after the remap barrier.
/// Tearing the pool down after a surrender leaves no HIP error.
#[test]
fn surrender_gives_back_free_state_pages_then_pinned_segments() {
    let _serial = serial();
    if !lending_supported() {
        eprintln!("no exportable state pages here; skipped");
        return;
    }
    if !host_lends() {
        return;
    }
    // The cache's allocations settle through this drain and flush.
    gufo_hip::vmm::install_remap_drain();
    let pool = stopped_pool();
    let ledger = ledger();
    let range = create_state_pages_in(&pool, CAPACITY).expect("state pages");
    // The first segment takes state pages, the second pinned host pages;
    // later state pages only while the host has room and free 2 MiB blocks.
    let state_segments = Arc::new(AtomicUsize::new(1));
    let filled = Arc::new(AtomicBool::new(false));
    let host_has_room = Arc::new(AtomicBool::new(true));
    let state_pages_free = Arc::new(AtomicBool::new(true));
    let backing = CommittedBackingPool::new(
        &ledger,
        Arc::new(PinnedPageProvider { pin: true }),
        BackingPoolConfig {
            ram_bytes: CAPACITY + METADATA,
            block_bytes: BLOCK,
            metadata_headroom_bytes: METADATA,
            segment_bytes: SEGMENT,
            admit_segment: Some({
                let room = host_has_room.clone();
                Arc::new(move |_| room.load(Ordering::SeqCst))
            }),
            lendable: Some(range),
            admit_state_pages: Some({
                let (room, free, filled) =
                    (host_has_room.clone(), state_pages_free.clone(), filled.clone());
                Arc::new(move |_| {
                    if !room.load(Ordering::SeqCst) || !free.load(Ordering::SeqCst) {
                        return false;
                    }
                    filled.load(Ordering::SeqCst)
                        || state_segments
                            .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |n| n.checked_sub(1))
                            .is_ok()
                })
            }),
            may_lend: Some(Arc::new(|| false)),
            ..Default::default()
        },
    )
    .unwrap();
    let home = Stream::new().unwrap();
    let transfers = TransferPool::new(2).unwrap();
    let acquire = || backing.try_acquire(ResourceCategory::BackingAssigned, PAGE_BYTES).unwrap();
    // One 2 MiB payload per page: the state segment's pages, then the host
    // segment's.
    let pages = CAPACITY / PAGE_BYTES;
    let mut held: Vec<Option<BackingBlock>> = (0..pages)
        .map(|_| {
            let block = acquire().expect("block");
            block.bytes().write(&mut |bytes| bytes.fill(0x5a)).unwrap();
            Some(block)
        })
        .collect();
    assert_eq!(backing.committed_bytes(), CAPACITY);
    assert_eq!(backing.pinned_bytes(), SEGMENT);
    filled.store(true, Ordering::SeqCst);

    // Nothing is free: nothing goes, and nothing is evicted here.
    assert_eq!(backing.surrender(CAPACITY), 0);
    assert_eq!(backing.surrendered_bytes(), 0);

    // Free every other state page and the whole host segment, then give
    // everything free back.
    let state_pages = SEGMENT / PAGE_BYTES;
    for (i, block) in held.iter_mut().enumerate() {
        if i >= state_pages || i % 2 == 0 {
            *block = None;
        }
    }
    let surrendered = state_pages / 2 * PAGE_BYTES;
    // Releasable counts what can go once its payloads are gone (the reclaim
    // ladder evicts while some is left): every state page and the host
    // segment.
    assert_eq!(backing.releasable_bytes(), CAPACITY);
    let (heap_before, _) = gufo_hip::device_memory_raw().unwrap();
    let released = backing.surrender(CAPACITY);
    let (heap_after, _) = gufo_hip::device_memory_raw().unwrap();
    assert_eq!(released, surrendered + SEGMENT);
    assert_eq!(backing.surrendered_bytes(), surrendered);
    // Left: the state pages whose payloads stayed.
    assert_eq!(backing.releasable_bytes(), SEGMENT - surrendered);
    // The state pages went back to the driver (the host segment's pinned
    // host pages are not device heap).
    assert!(heap_after >= heap_before + surrendered);
    // Released blocks are reserved or gone, not free; the payloads that
    // stayed are intact for the CPU and the GPU.
    assert_eq!(free(&ledger), 0);
    for block in held.iter().flatten() {
        assert!(holds(&home, &transfers, block.bytes(), 0x5a));
    }
    // A second call finds nothing more.
    assert_eq!(backing.surrender(CAPACITY), 0);

    // While the host refuses new pages, nothing comes back.
    host_has_room.store(false, Ordering::SeqCst);
    assert!(acquire().is_none());
    assert_eq!(backing.surrendered_bytes(), surrendered);

    // While state pages are refused but pinned host pages are not (free
    // pages below the floor, as page cache leaves them while serving), the
    // host segment comes back; the released state pages wait.
    host_has_room.store(true, Ordering::SeqCst);
    state_pages_free.store(false, Ordering::SeqCst);
    let mut again: Vec<BackingBlock> =
        (0..SEGMENT / PAGE_BYTES).map(|_| acquire().expect("block")).collect();
    assert_eq!(backing.surrendered_bytes(), surrendered);
    assert!(acquire().is_none());
    again.clear();

    // With room again, growth commits the released pages first, at their
    // addresses: the remap waits for the barrier, as the cache's allocation
    // runs it, and the pages then work for the CPU and the GPU.
    state_pages_free.store(true, Ordering::SeqCst);
    for _ in 0..state_pages / 2 + SEGMENT / PAGE_BYTES {
        let block = acquire().expect("block");
        block.bytes().write(&mut |bytes| bytes.fill(0x3c)).unwrap();
        again.push(block);
    }
    assert!(RemapBarrier::pending());
    assert!(RemapBarrier::settle());
    assert!(!RemapBarrier::pending());
    for block in &again {
        assert!(holds(&home, &transfers, block.bytes(), 0x3c));
    }
    assert_eq!(backing.surrendered_bytes(), 0);
    assert_eq!(backing.committed_bytes(), CAPACITY);
    assert!(acquire().is_none());
    for block in held.iter().flatten() {
        assert!(holds(&home, &transfers, block.bytes(), 0x5a));
    }

    // Teardown after a surrender: released pages hold nothing and leave no
    // HIP error behind.
    again.clear();
    held.clear();
    assert_eq!(backing.surrender(CAPACITY), CAPACITY);
    drop(backing);
    pool.release_free(usize::MAX);
    assert!(home.synchronize().is_ok());
}
