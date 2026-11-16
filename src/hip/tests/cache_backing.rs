//! The component cache's HIP backing (`tests/cache/backing_test.cpp`, device
//! parts): cargo test -p gufo-hip --features gpu,cache-testing --test cache_backing

#![allow(clippy::unwrap_used)]

use std::sync::Arc;

use gufo_cache::backing::{BackingPoolConfig, CommittedBackingPool};
use gufo_cache::resources::ComponentCacheHooks;
use gufo_cache::testing::FakeAdapter;
use gufo_cache::{
    BackingClass, Error, Memory, Region, ResourceCategory, ResourceLedger, ResourceLimits,
    TransferResult,
};
use gufo_hip::Stream;
use gufo_hip::cache_backing::{
    DeviceRows, PinnedPageProvider, PinnedPages, TransferPool, component_cache_resources,
    copy_observed_rows, flush_page_releases, pinned_staging,
};

/// Whether `address` lies in a mapping of this process (`/proc/self/maps`).
fn mapped(address: usize) -> bool {
    std::fs::read_to_string("/proc/self/maps")
        .unwrap()
        .lines()
        .filter_map(|line| line.split_whitespace().next())
        .filter_map(|range| range.split_once('-'))
        .any(|(start, end)| {
            let start = usize::from_str_radix(start, 16).unwrap();
            let end = usize::from_str_radix(end, 16).unwrap();
            (start..end).contains(&address)
        })
}

fn address(region: &Region) -> usize {
    let mut address = 0;
    region
        .read(&mut |bytes| address = bytes.as_ptr() as usize)
        .unwrap();
    address
}

fn pattern(len: usize, seed: u8) -> Vec<u8> {
    (0..len)
        .map(|i| (i as u8).wrapping_mul(31).wrapping_add(seed))
        .collect()
}

#[test]
fn pinned_pages_register_and_release() {
    const BYTES: usize = 8 << 20;
    let pages = PinnedPages::commit(BYTES, true).unwrap();
    assert!(pages.is_registered() && pages.is_pinned() && pages.is_host());
    assert_eq!(pages.len(), BYTES);
    let region = Region::new(pages.clone());
    assert!(region.to_vec().unwrap().iter().all(|&b| b == 0));
    let host = address(&region);
    assert!(mapped(host));
    // A region holds the pages; the last holder releases them.
    drop(pages);
    flush_page_releases();
    assert!(mapped(host));
    drop(region);
    flush_page_releases();
    assert!(!mapped(host));
    // Pageable pages work without registration.
    let pageable = PinnedPages::commit(4096, false).unwrap();
    assert!(!pageable.is_registered() && !pageable.is_pinned());
}

#[test]
fn byte_exact_copies() {
    let home = Stream::new().unwrap();
    let pool = TransferPool::new(4).unwrap();
    const N: usize = (64 << 10) - 3;
    let source = pattern(N, 7);
    let mut device = home.alloc::<u8>(N).unwrap();
    home.upload(&source, device.as_mut_slice()).unwrap();
    // Unaligned endpoints inside pinned and pageable pages.
    for pin in [true, false] {
        let pages = PinnedPages::commit(N + 2, pin).unwrap();
        let whole = Region::new(pages);
        whole.copy_from(&vec![0x33; N + 2]).unwrap();
        let destination = whole.sub(1, N).unwrap();
        let mut transfer = pool.try_acquire().unwrap();
        let mut down = transfer
            .download(device.as_slice(), &home, &destination)
            .unwrap();
        assert_eq!(down.wait(), TransferResult::Succeeded);
        assert!(down.ready());
        let bytes = whole.to_vec().unwrap();
        assert_eq!(bytes[0], 0x33);
        assert_eq!(bytes[N + 1], 0x33);
        assert_eq!(&bytes[1..=N], &source[..]);
        // A sealed lease refuses further transfers.
        assert!(transfer.complete().is_err());
        drop(down);
        drop(transfer);
        // And back into another buffer of the home stream.
        let mut copy = home.alloc::<u8>(N).unwrap();
        let mut transfer = pool.try_acquire().unwrap();
        let mut up = transfer
            .upload(&destination, copy.as_mut_slice(), &home)
            .unwrap();
        assert_eq!(up.wait(), TransferResult::Succeeded);
        let mut back = vec![0; N];
        home.download(copy.as_slice(), &mut back).unwrap();
        assert_eq!(back, source);
    }
    // An empty transfer completes.
    let pages = PinnedPages::commit(4096, true).unwrap();
    let empty = Region::new(pages).sub(0, 0).unwrap();
    let mut transfer = pool.try_acquire().unwrap();
    let mut done = transfer
        .download(device.as_slice().range(0..0), &home, &empty)
        .unwrap();
    assert_eq!(done.wait(), TransferResult::Succeeded);
}

#[test]
fn pending_transfers_refuse_host_access() {
    let home = Stream::new().unwrap();
    let pool = TransferPool::new(2).unwrap();
    let device = {
        let mut device = home.alloc::<u8>(1 << 20).unwrap();
        home.upload(&pattern(1 << 20, 3), device.as_mut_slice())
            .unwrap();
        device
    };
    let pages = PinnedPages::commit(2 << 20, true).unwrap();
    let first = Region::of(pages.clone(), 0, 1 << 20).unwrap();
    let second = Region::of(pages.clone(), 1 << 20, 1 << 20).unwrap();
    let mut transfer = pool.try_acquire().unwrap();
    let mut pending = transfer.download(device.as_slice(), &home, &first).unwrap();
    // Until the completion settles, the host neither reads nor writes the
    // range, nor does another transfer write it.
    assert!(matches!(first.to_vec(), Err(Error::Logic(_))));
    assert!(matches!(
        first.copy_from(&vec![0; 1 << 20]),
        Err(Error::Logic(_))
    ));
    let mut other = pool.try_acquire().unwrap();
    assert!(other.download(device.as_slice(), &home, &first).is_err());
    // A disjoint range of the same pages stays usable.
    assert!(second.copy_from(&vec![9; 1 << 20]).is_ok());
    assert_eq!(pending.wait(), TransferResult::Succeeded);
    assert_eq!(first.to_vec().unwrap(), pattern(1 << 20, 3));
    // Concurrent reads share a range: two restores from one checkpoint.
    let mut a = home.alloc::<u8>(1 << 20).unwrap();
    let mut b = home.alloc::<u8>(1 << 20).unwrap();
    // A waited completion holds its pair until it is dropped.
    drop((pending, transfer));
    let mut left = pool.try_acquire().unwrap();
    let mut right = other;
    let mut one = left.upload(&first, a.as_mut_slice(), &home).unwrap();
    let mut two = right.upload(&first, b.as_mut_slice(), &home).unwrap();
    assert!(first.to_vec().is_ok());
    assert_eq!(one.wait(), TransferResult::Succeeded);
    assert_eq!(two.wait(), TransferResult::Succeeded);
}

#[test]
fn transfer_pool_leases() {
    assert!(TransferPool::new(0).is_err());
    let pool = TransferPool::new(2).unwrap();
    let first = pool.try_acquire().unwrap();
    let mut second = pool.try_acquire().unwrap();
    assert!(pool.try_acquire().is_none());
    // A waited completion still holds its pair until it is dropped.
    let mut done = second.complete().unwrap();
    assert_eq!(done.wait(), TransferResult::Succeeded);
    drop(second);
    assert!(pool.try_acquire().is_none());
    drop(done);
    let third = pool.try_acquire().unwrap();
    drop((first, third));
    // Successful completions give the pair back for reuse.
    let reusable = TransferPool::new(1).unwrap();
    for _ in 0..10 {
        let mut lease = reusable.try_acquire().unwrap();
        let _done = lease.complete().unwrap();
    }
    // The cache's stream lease exhausts like the pool.
    let lease = pool.lease();
    let streams: Vec<_> = std::iter::from_fn(|| lease()).collect();
    assert_eq!(streams.len(), 2);
    drop(streams);
    assert!(lease().is_some());
}

#[test]
fn device_rows_views() {
    let home = Stream::new().unwrap();
    let pool = TransferPool::new(2).unwrap();
    const N: usize = 4096 * 3 + 5;
    let rows = pattern(N, 11);
    let mut device = home.alloc::<u8>(N).unwrap();
    home.upload(&rows, device.as_mut_slice()).unwrap();
    let view = DeviceRows::new(device.as_slice(), &home).unwrap();
    let region = view.region();
    assert!(!region.is_host());
    assert!(matches!(region.to_vec(), Err(Error::Logic(_))));
    // Observed rows to host pages, through the cache's copy hook.
    let destination = Region::new(PinnedPages::commit(N - 7, true).unwrap());
    let copy = copy_observed_rows();
    let mut stream: Box<dyn gufo_cache::Stream> = Box::new(pool.try_acquire().unwrap());
    let source = region.sub(7, N - 7).unwrap();
    let mut done = copy(&source, &destination, stream.as_mut()).unwrap();
    assert_eq!(done.wait(), TransferResult::Succeeded);
    assert_eq!(destination.to_vec().unwrap(), rows[7..]);
    drop((done, stream));
    // Lent rows restore into another slot's memory directly.
    let other = Stream::new().unwrap();
    let mut target = other.alloc::<u8>(N).unwrap();
    let mut transfer = pool.try_acquire().unwrap();
    let mut done = transfer
        .upload(&region, target.as_mut_slice(), &other)
        .unwrap();
    assert_eq!(done.wait(), TransferResult::Succeeded);
    let mut back = vec![0; N];
    other.download(target.as_slice(), &mut back).unwrap();
    assert_eq!(back, rows);
    // A view of another stream's memory is refused.
    assert!(DeviceRows::new(device.as_slice(), &other).is_err());
    // The view keeps the memory allocated after its buffer is gone.
    drop(device);
    let destination = Region::new(PinnedPages::commit(N, true).unwrap());
    let mut transfer = pool.try_acquire().unwrap();
    let mut done = transfer.download_rows(&region, &destination).unwrap();
    assert_eq!(done.wait(), TransferResult::Succeeded);
    assert_eq!(destination.to_vec().unwrap(), rows);
}

#[test]
fn backing_pool_on_pinned_pages() {
    const BLOCK: usize = 64 << 10;
    const METADATA: usize = 16 << 10;
    const CAPACITY: usize = 4 * BLOCK + METADATA;
    let ledger = ResourceLedger::new(ResourceLimits::new(CAPACITY, CAPACITY, 0, CAPACITY));
    let pool = CommittedBackingPool::new(
        &ledger,
        Arc::new(PinnedPageProvider { pin: true }),
        BackingPoolConfig {
            ram_bytes: CAPACITY,
            block_bytes: BLOCK,
            metadata_headroom_bytes: METADATA,
            segment_bytes: 2 * BLOCK,
            admit_segment: None,
            keep_segment: None,
        },
    )
    .unwrap();
    assert_eq!(pool.committed_bytes(), 0);
    let home = Stream::new().unwrap();
    let mut device = home.alloc::<u8>(BLOCK).unwrap();
    home.upload(&pattern(BLOCK, 5), device.as_mut_slice())
        .unwrap();
    let transfers = TransferPool::new(2).unwrap();
    let mut first = pool
        .try_acquire(ResourceCategory::BackingAssigned, BLOCK)
        .unwrap()
        .unwrap();
    let mut second = pool
        .try_acquire(ResourceCategory::BackingAssigned, BLOCK)
        .unwrap()
        .unwrap();
    let third = pool
        .try_acquire(ResourceCategory::BackingAssigned, BLOCK)
        .unwrap()
        .unwrap();
    assert_eq!(pool.page_commit_allocations(), 2);
    assert_eq!(pool.pinned_bytes(), 4 * BLOCK);
    // Blocks of one segment join; blocks of two segments (two
    // registrations) never do (Gufo #1117).
    assert!(second.bytes().follows(first.bytes()));
    assert!(!third.bytes().follows(second.bytes()) && !third.bytes().same_memory(second.bytes()));
    // Transfers address blocks through their segment.
    let mut transfer = transfers.try_acquire().unwrap();
    let mut done = transfer
        .download(device.as_slice(), &home, second.bytes())
        .unwrap();
    assert_eq!(done.wait(), TransferResult::Succeeded);
    assert_eq!(second.bytes().to_vec().unwrap(), pattern(BLOCK, 5));
    let host = address(third.bytes());
    first.convert().unwrap();
    second.convert().unwrap();
    drop((done, transfer, first, second));
    // The last payload of a segment releases its pages.
    drop(third);
    flush_page_releases();
    assert_eq!(pool.committed_bytes(), 0);
    assert!(!mapped(host));
    assert_eq!(ledger.snapshot().total_bytes, METADATA);
}

#[test]
fn staging_is_pinned_and_zeroed() {
    let staging = pinned_staging()(1 << 20).unwrap();
    assert!(staging.memory().is_pinned());
    assert_eq!(staging.len(), 1 << 20);
    assert!(staging.to_vec().unwrap().iter().all(|&b| b == 0));
}

/// The adapter's plan, for resources built on this device.
struct Planned(FakeAdapter);

impl gufo_cache::Adapter for Planned {
    type Slot = <FakeAdapter as gufo_cache::Adapter>::Slot;
    fn is_valid(&self, slot: &Self::Slot) -> bool {
        slot.is_valid()
    }
    fn backing_plan(&self, _: usize) -> Vec<BackingClass> {
        vec![BackingClass {
            block_bytes: 4096,
            blocks: 16,
            metadata_bytes: 64 << 10,
        }]
    }
    fn capabilities(&self) -> gufo_cache::Capabilities {
        self.0.capabilities()
    }
    fn components(&self) -> &[gufo_cache::ComponentDescriptor] {
        self.0.components()
    }
    fn compatibility_identity(&self) -> gufo_cache::Identity {
        self.0.compatibility_identity()
    }
    fn create_slot(
        &self,
        guard: gufo_cache::SlotGuard<Self::Slot>,
    ) -> gufo_cache::Result<Self::Slot> {
        self.0.create_slot(guard)
    }
    fn positions(&self, slot: &Self::Slot) -> Vec<gufo_cache::ComponentPosition> {
        self.0.positions(slot)
    }
    fn plan_prefill(&self, slot: &Self::Slot, first: u64, end: u64) -> Vec<u64> {
        self.0.plan_prefill(slot, first, end)
    }
    fn begin_restore(
        &self,
        slot: &mut Self::Slot,
        at: &[gufo_cache::ComponentPosition],
    ) -> gufo_cache::Result<()> {
        self.0.begin_restore(slot, at)
    }
    fn capture_private(
        &self,
        slot: &Self::Slot,
        id: gufo_cache::ComponentId,
        destination: &Region,
        stream: &mut dyn gufo_cache::Stream,
    ) -> gufo_cache::Result<gufo_cache::Completion> {
        self.0.capture_private(slot, id, destination, stream)
    }
    fn copy_rows_out(
        &self,
        slot: &Self::Slot,
        id: gufo_cache::ComponentId,
        first: u64,
        end: u64,
        destination: &Region,
        stream: &mut dyn gufo_cache::Stream,
    ) -> gufo_cache::Result<gufo_cache::Completion> {
        self.0
            .copy_rows_out(slot, id, first, end, destination, stream)
    }
    fn copy_rows_in(
        &self,
        slot: &mut Self::Slot,
        id: gufo_cache::ComponentId,
        first: u64,
        end: u64,
        source: &Region,
        stream: &mut dyn gufo_cache::Stream,
    ) -> gufo_cache::Result<gufo_cache::Completion> {
        self.0.copy_rows_in(slot, id, first, end, source, stream)
    }
    fn load_private(
        &self,
        slot: &mut Self::Slot,
        id: gufo_cache::ComponentId,
        source: &Region,
        stream: &mut dyn gufo_cache::Stream,
    ) -> gufo_cache::Result<gufo_cache::Completion> {
        self.0.load_private(slot, id, source, stream)
    }
    fn validate(
        &self,
        slot: &mut Self::Slot,
        at: &[gufo_cache::ComponentPosition],
    ) -> gufo_cache::Result<bool> {
        self.0.validate(slot, at)
    }
    fn invalidate(&self, slot: &mut Self::Slot) -> bool {
        self.0.invalidate(slot)
    }
}

/// The hooks' transfer streams set how many streams the resources lease
/// (Gufo #1108); the default keeps 64; zero is refused.
#[test]
fn configured_transfer_streams() {
    let leased = |count: Option<usize>| -> gufo_cache::Result<usize> {
        let ledger = ResourceLedger::new(ResourceLimits::new(1 << 30, 1 << 30, 0, 1 << 30));
        let mut hooks =
            ComponentCacheHooks::new(Arc::new(|| 1 << 30), Arc::new(|_| {}), Arc::new(|_| {}));
        if let Some(count) = count {
            hooks.transfer_streams = count;
        }
        let resources =
            component_cache_resources(Arc::new(Planned(FakeAdapter::new(4))), &ledger, hooks)?;
        let streams: Vec<_> = std::iter::from_fn(|| (resources.stream)()).collect();
        let size = streams.len();
        drop(streams);
        assert!((resources.stream)().is_some());
        Ok(size)
    };
    assert_eq!(leased(Some(1)).unwrap(), 1);
    assert_eq!(leased(Some(3)).unwrap(), 3);
    assert_eq!(leased(None).unwrap(), 64);
    assert!(matches!(leased(Some(0)), Err(Error::InvalidArgument(_))));
}

/// Resources on this device commit pinned backing only for a capture.
#[test]
fn resources_commit_pinned_backing_on_demand() {
    let ledger = ResourceLedger::new(ResourceLimits::new(1 << 30, 1 << 30, 1 << 20, 1 << 30));
    let hooks = ComponentCacheHooks::new(Arc::new(|| 1 << 30), Arc::new(|_| {}), Arc::new(|_| {}));
    let resources =
        component_cache_resources(Arc::new(Planned(FakeAdapter::new(4))), &ledger, hooks).unwrap();
    (resources.commit_backing.clone().unwrap())(1 << 20).unwrap();
    let metrics = resources.backing_metrics.clone().unwrap();
    assert_eq!(metrics().committed_bytes, 0);
    let request = gufo_cache::PayloadRequest {
        component: gufo_cache::ComponentId(3),
        category: ResourceCategory::PrivateState,
        first: 0,
        end: 0,
        bytes: 32,
    };
    let buffer = (resources.allocate)(&request).unwrap();
    assert!(buffer.region().memory().is_pinned());
    let payload = buffer.finish().unwrap();
    assert_eq!(metrics().pinned_bytes, 16 * 4096);
    drop(payload);
    assert_eq!(metrics().committed_bytes, 0);
}
