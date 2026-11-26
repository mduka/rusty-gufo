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
use gufo_hip::cache_backing::{
    CopyRuns, DeviceRows, PinnedPageProvider, PinnedPages, RESTORE_PRIORITY, Settled,
    StreamClasses, TransferPool, component_cache_resources, copy_observed_rows,
    flush_page_releases, pinned_staging,
};
use gufo_hip::copy_engine::device_copy_engine;
use gufo_hip::{Event, Graph, LaunchError};
use gufo_hip::{Stream, StreamFence};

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

/// Set in the child process of
/// `releases_queued_at_exit_end_before_the_runtime_tears_down`.
const RELEASE_AT_EXIT_CHILD: &str = "GUFO_TEST_RELEASE_AT_EXIT_CHILD";

/// Pages still queued for release when the process exits must not reach HIP
/// during its exit teardown: every server with a component cache once
/// crashed in the release thread as it exited (`cache-page-release`,
/// SIGSEGV). The child leaves device state for HIP to tear down, as a
/// server does, queues 4 GiB of registered pages and exits at once.
#[test]
fn releases_queued_at_exit_end_before_the_runtime_tears_down() {
    if std::env::var_os(RELEASE_AT_EXIT_CHILD).is_some() {
        for _ in 0..64 {
            let stream = Stream::new().unwrap();
            for _ in 0..64 {
                std::mem::forget(stream.alloc::<u8>(1 << 20).unwrap());
            }
            std::mem::forget(stream);
        }
        let pages: Vec<_> = (0..16)
            .map(|_| PinnedPages::commit(256 << 20, true).unwrap())
            .collect();
        assert!(pages.iter().all(|pages| pages.is_registered()));
        drop(pages);
        return;
    }
    for _ in 0..3 {
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "releases_queued_at_exit_end_before_the_runtime_tears_down",
                "--test-threads=1",
            ])
            .env(RELEASE_AT_EXIT_CHILD, "1")
            .stdout(std::process::Stdio::null())
            .status()
            .unwrap();
        // A crash in the release thread ends the child by a signal.
        assert!(status.success(), "child: {status}");
    }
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
    let mut rows = pattern(N, 11);
    let mut device = home.alloc::<u8>(N).unwrap();
    home.upload(&rows, device.as_mut_slice()).unwrap();
    // A queued write, then the lend: the proof synchronizes it.
    home.fill_bytes(device.slice_mut(0..64), 0xab).unwrap();
    rows[..64].fill(0xab);
    let settled = Settled::new(&home).unwrap();
    let region = DeviceRows::lend(device.as_slice(), &settled).unwrap();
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
    // Rows of another stream's memory, or settled on another stream, are
    // refused.
    let foreign = Settled::new(&other).unwrap();
    assert!(DeviceRows::lend(device.as_slice(), &foreign).is_err());
    assert!(DeviceRows::lend(target.as_slice(), &settled).is_err());
    // A region of lent rows reaches no byte beyond them.
    assert!(region.sub(N - 7, 8).is_err());
    // The rows keep the memory allocated after their buffer is gone.
    drop(device);
    let destination = Region::new(PinnedPages::commit(N, true).unwrap());
    let mut transfer = pool.try_acquire().unwrap();
    let mut done = transfer.download_rows(&region, &destination).unwrap();
    assert_eq!(done.wait(), TransferResult::Succeeded);
    assert_eq!(destination.to_vec().unwrap(), rows);
}

/// A fence proves its stream settled for the work queued before its
/// recording, from another thread and while the stream queues more; an
/// unrecorded or cleared fence proves nothing.
#[test]
fn stream_fence_settles_the_fenced_work() {
    let home = Stream::new().unwrap();
    const N: usize = 1 << 20;
    let mut device = home.alloc::<u8>(N).unwrap();
    let mut fence = StreamFence::new().unwrap();
    assert!(fence.stream().is_none());
    assert!(Settled::after(&fence).is_err());
    home.fill_bytes(device.as_mut_slice(), 0x5a).unwrap();
    fence.record(&home).unwrap();
    assert_eq!(fence.stream(), Some(home.id()));
    // Work queued after the recording is not part of the proof.
    home.fill_bytes(device.slice_mut(0..64), 0x11).unwrap();
    let settled = std::thread::scope(|scope| {
        scope
            .spawn(|| Settled::after(&fence).unwrap())
            .join()
            .unwrap()
    });
    assert_eq!(settled.stream(), home.id());
    // The proof lends the fenced stream's rows, and no other stream's.
    assert!(DeviceRows::lend(device.as_slice(), &settled).is_ok());
    let other = Stream::new().unwrap();
    let foreign = other.alloc::<u8>(64).unwrap();
    assert!(DeviceRows::lend(foreign.as_slice(), &settled).is_err());
    home.synchronize().unwrap();
    fence.clear();
    assert!(fence.stream().is_none());
    assert!(Settled::after(&fence).is_err());
}

/// Adjacent lent ranges of one allocation join into one region and one copy
/// (Gufo joins borrowed rows of one owner); ranges that are not adjacent, or
/// of another allocation, stay apart.
#[test]
fn lent_rows_join_adjacent_ranges() {
    let home = Stream::new().unwrap();
    let pool = TransferPool::new(1).unwrap();
    const CHUNK: usize = 2048 * 4;
    const CHUNKS: usize = 5;
    let rows = pattern(CHUNK * CHUNKS, 23);
    let mut device = home.alloc::<u8>(CHUNK * CHUNKS).unwrap();
    home.upload(&rows, device.as_mut_slice()).unwrap();
    let mut other = home.alloc::<u8>(CHUNK).unwrap();
    home.upload(&rows[..CHUNK], other.as_mut_slice()).unwrap();
    let settled = Settled::new(&home).unwrap();
    // One lend per chunk, as a capture borrows them.
    let lent: Vec<Region> = (0..CHUNKS)
        .map(|i| {
            let range = device.slice(i * CHUNK..(i + 1) * CHUNK);
            DeviceRows::lend(range, &settled).unwrap()
        })
        .collect();
    assert!(!lent[1].same_memory(&lent[0]));
    assert!(lent[1].follows(&lent[0]));
    assert!(!lent[0].follows(&lent[1]));
    assert!(!lent[2].follows(&lent[0]));
    let apart = DeviceRows::lend(other.as_slice(), &settled).unwrap();
    assert!(!apart.follows(&lent[CHUNKS - 1]));
    assert!(lent[CHUNKS - 1].join(&apart).is_err());
    assert!(lent[0].join(&lent[2]).is_err());
    // A suffix of one chunk joins the next chunk's prefix.
    let left = lent[1].sub(CHUNK / 2, CHUNK / 2).unwrap();
    let right = lent[2].prefix(CHUNK / 4).unwrap();
    assert!(right.follows(&left));
    let middle = left.join(&right).unwrap();
    assert_eq!(middle.len(), CHUNK / 2 + CHUNK / 4);
    // The whole run as one region, copied once into another slot.
    let mut joined = lent[0].clone();
    for next in &lent[1..] {
        joined = joined.join(next).unwrap();
    }
    assert_eq!(joined.len(), CHUNK * CHUNKS);
    assert!(joined.sub(1, CHUNK * CHUNKS).is_err());
    let target_stream = Stream::new().unwrap();
    let mut target = target_stream.alloc::<u8>(CHUNK * CHUNKS).unwrap();
    let mut transfer = pool.try_acquire().unwrap();
    transfer.bind().unwrap();
    let mut done = transfer
        .upload(&joined, target.as_mut_slice(), &target_stream)
        .unwrap();
    assert_eq!(done.wait(), TransferResult::Succeeded);
    drop((done, transfer));
    assert_eq!(device_bytes(&target_stream, target.as_slice()), rows);
    // A joined sub-range downloads byte-exact.
    let piece = joined.sub(CHUNK - 3, 2 * CHUNK).unwrap();
    let destination = Region::new(PinnedPages::commit(2 * CHUNK, true).unwrap());
    let mut transfer = pool.try_acquire().unwrap();
    let mut done = transfer.download_rows(&piece, &destination).unwrap();
    assert_eq!(done.wait(), TransferResult::Succeeded);
    assert_eq!(
        destination.to_vec().unwrap(),
        rows[CHUNK - 3..3 * CHUNK - 3]
    );
    drop((done, transfer));
    // So does a join of a chunk's suffix and the next chunk's prefix.
    let destination = Region::new(PinnedPages::commit(middle.len(), true).unwrap());
    let mut transfer = pool.try_acquire().unwrap();
    let mut done = transfer.download_rows(&middle, &destination).unwrap();
    assert_eq!(done.wait(), TransferResult::Succeeded);
    assert_eq!(
        destination.to_vec().unwrap(),
        rows[CHUNK + CHUNK / 2..2 * CHUNK + CHUNK / 4]
    );
}

/// Memory a fork hands over to its side stream, or lends to it for reading,
/// may be written beside the proof's stream: not lent.
#[test]
fn lent_rows_refuse_forked_memory() {
    let (parent, side) = (Stream::new().unwrap(), Stream::new().unwrap());
    let (start, done) = (Event::new().unwrap(), Event::new().unwrap());
    let mut handed = parent.alloc::<u8>(4096).unwrap();
    let mut read = parent.alloc::<u8>(4096).unwrap();
    parent.fill_bytes(handed.as_mut_slice(), 1).unwrap();
    parent.fill_bytes(read.as_mut_slice(), 2).unwrap();
    let settled = Settled::new(&parent).unwrap();
    {
        let fork = parent.fork(&side, &start, &done).unwrap();
        fork.hand_over(handed.allocation()).unwrap();
        fork.lend(read.allocation()).unwrap();
        assert!(DeviceRows::lend(handed.as_slice(), &settled).is_err());
        assert!(DeviceRows::lend(read.as_slice(), &settled).is_err());
        fork.join().unwrap();
    }
    let settled = Settled::new(&parent).unwrap();
    assert!(DeviceRows::lend(handed.as_slice(), &settled).is_ok());
    assert!(DeviceRows::lend(read.as_slice(), &settled).is_ok());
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
            idle_release: None,
            on_event: None,
            ..Default::default()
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
    // Free segments stay committed until released (beyond the grow-ahead
    // target, or after the idle period); releasing unregisters their pages.
    drop(third);
    assert_eq!(pool.committed_bytes(), 4 * BLOCK);
    assert_eq!(pool.release_free(), 4 * BLOCK);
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

/// Session-sized transfers (Gufo #1195): `sessions + 1` native streams
/// carry `18 * sessions + 1` leases, which the resources log; fewer leases
/// than streams are refused.
#[test]
fn planned_transfer_leases() {
    use gufo_cache::resources::plan_component_transfers;
    let plan = plan_component_transfers(4).unwrap();
    assert_eq!((plan.native_streams, plan.leases), (5, 73));
    assert!(plan_component_transfers(0).is_err());
    assert!(plan_component_transfers(usize::MAX / 2).is_err());
    let ledger = ResourceLedger::new(ResourceLimits::new(1 << 30, 1 << 30, 0, 1 << 30));
    let lines = Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
    let sink = lines.clone();
    let mut hooks = ComponentCacheHooks::new(
        Arc::new(|| 1 << 30),
        Arc::new(|_| {}),
        Arc::new(move |line| sink.lock().unwrap().push(line.to_string())),
    );
    let plan = plan_component_transfers(2).unwrap();
    hooks.transfer_streams = plan.native_streams;
    hooks.transfer_leases = plan.leases;
    let resources = component_cache_resources(
        Arc::new(Planned(FakeAdapter::new(4))),
        &ledger,
        hooks.clone(),
    )
    .unwrap();
    let streams: Vec<_> = std::iter::from_fn(|| (resources.stream)()).collect();
    assert_eq!(streams.len(), 37);
    drop(streams);
    assert!(lines.lock().unwrap().iter().any(|line| {
        line.contains("event=transfer_resources native_streams=3 event_leases=37 allocation=eager")
    }));
    hooks.transfer_leases = 2;
    assert!(matches!(
        component_cache_resources(Arc::new(Planned(FakeAdapter::new(4))), &ledger, hooks),
        Err(Error::InvalidArgument(_))
    ));
}

/// Resources on this device commit no backing before readiness; a capture
/// commits pinned backing, a prefill grows it ahead, and free segments
/// stay committed until released.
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
    // Kept until released: the pool's whole capacity is one segment here.
    assert_eq!(metrics().committed_bytes, 16 * 4096);
    (resources.prepare_prefill.clone().unwrap())(1024);
    assert_eq!(metrics().committed_bytes, 16 * 4096);
}

// Gufo's snapshot copy (`tests/models/qwen38_flash_next/snapshot_copy_test.cpp`):
// exact bytes and untouched guards for aligned and unaligned offsets and sizes
// around the kernel's 4 KiB threshold, copies ending at the pages' end, the
// kernel on registered pages and `hipMemcpyAsync` on pageable ones, borrowed
// device rows, and a copy while another thread captures a graph. Adjacent
// registrations need no case: a region never spans two `PinnedPages`.

const SNAPSHOT_BYTES: usize = 4 << 20;
const SIZES: [usize; 10] = [
    0,
    1,
    15,
    16,
    4095,
    4096,
    4097,
    65535,
    (1 << 20) + 13,
    3 << 20,
];
const OFFSETS: [usize; 5] = [0, 1, 3, 15, 16];

fn device_bytes(stream: &Stream, device: gufo_hip::DeviceSlice<'_, u8>) -> Vec<u8> {
    let mut bytes = vec![0; device.len()];
    stream.download_blocking(device, &mut bytes).unwrap();
    bytes
}

fn snapshot_pattern() -> Vec<u8> {
    (0..SNAPSHOT_BYTES)
        .map(|i| ((i * 37 + (i >> 11) + (i >> 19)) & 255) as u8)
        .collect()
}

/// Whether Gufo's rule takes the kernel: registered pages, at least 4 KiB,
/// 16-byte aligned ends (the device alias equals the host address here).
fn kernel_copy(registered: bool, size: usize, host: usize, device: usize) -> bool {
    registered && size >= 4096 && host.is_multiple_of(16) && device.is_multiple_of(16)
}

fn downloads(pages: &Arc<PinnedPages>, registered: bool) {
    let expected = snapshot_pattern();
    let home = Stream::new().unwrap();
    let mut device = home.alloc::<u8>(SNAPSHOT_BYTES).unwrap();
    home.upload(&expected, device.as_mut_slice()).unwrap();
    let pool = TransferPool::new(2).unwrap();
    let host = Region::new(pages.clone());
    let base = address(&host);
    for size in SIZES {
        for offset in OFFSETS {
            let destination = SNAPSHOT_BYTES - size - offset;
            let source = SNAPSHOT_BYTES - size - offset;
            host.write(&mut |bytes| bytes.fill(0xcd)).unwrap();
            let mut transfer = pool.try_acquire().unwrap();
            let mut done = transfer
                .download(
                    device.slice(source..source + size),
                    &home,
                    &host.sub(destination, size).unwrap(),
                )
                .unwrap();
            assert_eq!(done.wait(), TransferResult::Succeeded);
            let copies = transfer.kernel_copies();
            drop((done, transfer));
            let actual = host.to_vec().unwrap();
            assert_eq!(
                &actual[destination..destination + size],
                &expected[source..source + size]
            );
            assert!(actual[..destination].iter().all(|&b| b == 0xcd));
            assert!(actual[destination + size..].iter().all(|&b| b == 0xcd));
            let kernel = kernel_copy(
                registered,
                size,
                base + destination,
                device.as_slice().address() + source,
            );
            assert_eq!(copies, usize::from(kernel), "size {size} offset {offset}");
        }
    }
}

fn uploads(pages: &Arc<PinnedPages>, registered: bool) {
    let expected = snapshot_pattern();
    let home = Stream::new().unwrap();
    let mut device = home.alloc::<u8>(SNAPSHOT_BYTES).unwrap();
    let pool = TransferPool::new(2).unwrap();
    let host = Region::new(pages.clone());
    host.copy_from(&expected).unwrap();
    let base = address(&host);
    let guard = vec![0xcd_u8; SNAPSHOT_BYTES];
    for size in SIZES {
        for offset in OFFSETS {
            let first = SNAPSHOT_BYTES - size - offset;
            home.upload(&guard, device.as_mut_slice()).unwrap();
            let device_address = device.as_slice().address() + first;
            let mut transfer = pool.try_acquire().unwrap();
            let mut done = transfer
                .upload(
                    &host.sub(first, size).unwrap(),
                    device.slice_mut(first..first + size),
                    &home,
                )
                .unwrap();
            assert_eq!(done.wait(), TransferResult::Succeeded);
            let copies = transfer.kernel_copies();
            drop((done, transfer));
            let actual = device_bytes(&home, device.as_slice());
            assert_eq!(&actual[first..first + size], &expected[first..first + size]);
            assert!(actual[..first].iter().all(|&b| b == 0xcd));
            assert!(actual[first + size..].iter().all(|&b| b == 0xcd));
            let kernel = kernel_copy(registered, size, base + first, device_address);
            assert_eq!(copies, usize::from(kernel), "size {size} offset {offset}");
        }
    }
}

#[test]
fn snapshot_copies_registered_and_pageable() {
    let registered = PinnedPages::commit(SNAPSHOT_BYTES, true).unwrap();
    assert!(registered.is_registered());
    downloads(&registered, true);
    uploads(&registered, true);
    let pageable = PinnedPages::commit(SNAPSHOT_BYTES, false).unwrap();
    assert!(!pageable.is_registered());
    downloads(&pageable, false);
    uploads(&pageable, false);
}

/// Settled copies (no stream order) take the same rule.
#[test]
fn snapshot_copies_settled() {
    let expected = snapshot_pattern();
    let home = Stream::new().unwrap();
    let mut device = home.alloc::<u8>(SNAPSHOT_BYTES).unwrap();
    home.upload(&expected, device.as_mut_slice()).unwrap();
    home.synchronize().unwrap();
    let pages = PinnedPages::commit(SNAPSHOT_BYTES, true).unwrap();
    let host = Region::new(pages.clone());
    let pool = TransferPool::new(1).unwrap();
    let mut copies = 0;
    let mut transfer = pool.try_acquire().unwrap();
    let mut done = transfer
        .download_settled(&[(device.as_slice(), host.clone())])
        .unwrap();
    assert_eq!(done.wait(), TransferResult::Succeeded);
    copies += transfer.kernel_copies();
    drop((done, transfer));
    assert_eq!(host.to_vec().unwrap(), expected);
    home.upload(&vec![0; SNAPSHOT_BYTES], device.as_mut_slice())
        .unwrap();
    home.synchronize().unwrap();
    let mut transfer = pool.try_acquire().unwrap();
    let mut done = transfer
        .upload_settled(vec![(host.clone(), device.as_mut_slice())])
        .unwrap();
    assert_eq!(done.wait(), TransferResult::Succeeded);
    copies += transfer.kernel_copies();
    drop((done, transfer));
    assert_eq!(device_bytes(&home, device.as_slice()), expected);
    assert_eq!(copies, 2);
}

/// Rows another slot lends copy device to device, and a transfer stream that
/// opted out copies plainly: neither launches the kernel.
#[test]
fn snapshot_copies_skip_borrowed_rows_and_plain_streams() {
    let expected = snapshot_pattern();
    let home = Stream::new().unwrap();
    let mut lent = home.alloc::<u8>(SNAPSHOT_BYTES).unwrap();
    home.upload(&expected, lent.as_mut_slice()).unwrap();
    let rows = DeviceRows::lend(lent.as_slice(), &Settled::new(&home).unwrap()).unwrap();
    let mut destination = home.alloc::<u8>(SNAPSHOT_BYTES).unwrap();
    let pool = TransferPool::new(1).unwrap();
    let mut copies = 0;
    let mut transfer = pool.try_acquire().unwrap();
    let mut done = transfer
        .upload(&rows, destination.as_mut_slice(), &home)
        .unwrap();
    assert_eq!(done.wait(), TransferResult::Succeeded);
    copies += transfer.kernel_copies();
    drop((done, transfer));
    assert_eq!(device_bytes(&home, destination.as_slice()), expected);
    let pages = PinnedPages::commit(SNAPSHOT_BYTES, true).unwrap();
    let host = Region::new(pages.clone());
    let mut transfer = pool.try_acquire().unwrap();
    transfer.plain_copies();
    let mut done = transfer
        .download(destination.as_slice(), &home, &host)
        .unwrap();
    assert_eq!(done.wait(), TransferResult::Succeeded);
    copies += transfer.kernel_copies();
    drop((done, transfer));
    assert_eq!(host.to_vec().unwrap(), expected);
    assert_eq!(copies, 0);
}

/// What the slot's thread does with its stream and memory.
enum SlotJob {
    Transfer,
    Fill(u8),
    Read,
}

/// A frozen slot downloads (and a slot restores) on its own thread while
/// another thread records a graph on a third stream: the alias and the kernel
/// belong only to the transfer stream, and the graph replays without them.
fn copy_beside_capture(upload: bool) {
    let expected = snapshot_pattern();
    let pages = PinnedPages::commit(SNAPSHOT_BYTES, true).unwrap();
    let host = Region::new(pages.clone());
    if upload {
        host.copy_from(&expected).unwrap();
    } else {
        host.write(&mut |bytes| bytes.fill(0xcd)).unwrap();
    }
    let pool = TransferPool::new(1).unwrap();
    let (jobs, slot_jobs) = std::sync::mpsc::channel::<SlotJob>();
    let (slot_replies, replies) = std::sync::mpsc::channel::<Vec<u8>>();
    std::thread::scope(|scope| {
        scope.spawn(|| {
            let home = Stream::new().unwrap();
            let mut device = home.alloc::<u8>(SNAPSHOT_BYTES).unwrap();
            let initial = if upload {
                vec![0xcd; SNAPSHOT_BYTES]
            } else {
                expected.clone()
            };
            home.upload(&initial, device.as_mut_slice()).unwrap();
            home.synchronize().unwrap();
            for job in slot_jobs {
                let reply = match job {
                    SlotJob::Transfer => {
                        let mut transfer = pool.try_acquire().unwrap();
                        let mut done = if upload {
                            transfer.upload(&host, device.as_mut_slice(), &home)
                        } else {
                            transfer.download(device.as_slice(), &home, &host)
                        }
                        .unwrap();
                        assert_eq!(done.wait(), TransferResult::Succeeded);
                        vec![transfer.kernel_copies() as u8]
                    }
                    SlotJob::Fill(byte) => {
                        home.fill_bytes(device.as_mut_slice(), byte).unwrap();
                        home.synchronize().unwrap();
                        Vec::new()
                    }
                    SlotJob::Read => device_bytes(&home, device.as_slice()),
                };
                slot_replies.send(reply).unwrap();
            }
        });
        let request = |job| {
            jobs.send(job).unwrap();
            replies.recv().unwrap()
        };
        request(SlotJob::Read);
        let compute = Stream::new().unwrap();
        let mut marker = compute.alloc::<u8>(4096).unwrap();
        compute.fill_bytes(marker.as_mut_slice(), 0x39).unwrap();
        let mut scratch = compute.alloc::<u8>(4096).unwrap();
        let mut copies = Vec::new();
        let graph = Graph::capture(&compute, |stream| {
            stream.graph_copy(marker.as_slice(), scratch.as_mut_slice())?;
            copies = request(SlotJob::Transfer);
            Ok::<(), LaunchError>(())
        })
        .unwrap();
        assert_eq!(copies, [1]);
        assert_eq!(host.to_vec().unwrap(), expected);
        assert_eq!(request(SlotJob::Read), expected);
        host.write(&mut |bytes| bytes.fill(0xcd)).unwrap();
        if upload {
            request(SlotJob::Fill(0xcd));
        }
        for _ in 0..2 {
            compute.fill_bytes(scratch.as_mut_slice(), 0).unwrap();
            graph.launch(&compute).unwrap();
            compute.synchronize().unwrap();
            assert!(host.to_vec().unwrap().iter().all(|&b| b == 0xcd));
            if upload {
                assert!(request(SlotJob::Read).iter().all(|&b| b == 0xcd));
            }
            let actual = device_bytes(&compute, scratch.as_slice());
            assert!(actual.iter().all(|&b| b == 0x39));
        }
        drop(jobs);
    });
}

#[test]
fn snapshot_copies_beside_a_graph_capture() {
    copy_beside_capture(true);
    copy_beside_capture(false);
}

/// Gufo's `BindTo`: a bound restore queues its copies on the destination's
/// home stream, after the work queued there and before the work queued after
/// it, with the kernel for registered pages; a used stream refuses to bind.
#[test]
fn bound_restores_run_on_the_home_stream() {
    let expected = snapshot_pattern();
    let pages = PinnedPages::commit(SNAPSHOT_BYTES, true).unwrap();
    let host = Region::new(pages.clone());
    host.copy_from(&expected).unwrap();
    let home = Stream::new().unwrap();
    let mut device = home.alloc::<u8>(SNAPSHOT_BYTES).unwrap();
    let mut after = home.alloc::<u8>(SNAPSHOT_BYTES).unwrap();
    let pool = TransferPool::new(1).unwrap();
    for round in 0..2_u8 {
        // Queued before the restore, read after it: stream order only.
        home.fill_bytes(device.as_mut_slice(), 0xcd + round)
            .unwrap();
        let mut transfer = pool.try_acquire().unwrap();
        transfer.bind().unwrap();
        let mut done = transfer
            .upload(&host, device.as_mut_slice(), &home)
            .unwrap();
        assert!(transfer.bind().is_err());
        assert_eq!(transfer.kernel_copies(), 1);
        home.copy(device.as_slice(), after.as_mut_slice()).unwrap();
        assert_eq!(done.wait(), TransferResult::Succeeded);
        drop((done, transfer));
        assert_eq!(device_bytes(&home, after.as_slice()), expected);
    }
}

/// A prepared gather batch holds its runs' memory and page accesses itself:
/// a batch that is never finished (leaked while its launch may still run)
/// keeps the pages reserved after the `CopyRuns` that built it is gone. A
/// refused preparation drops its runs and their accesses.
#[test]
fn prepared_copy_runs_hold_their_accesses() {
    let stream = Stream::new().unwrap();
    let device = stream.alloc::<u8>(8192).unwrap();
    let pages = PinnedPages::commit(8192, true).unwrap();
    assert!(pages.is_registered());
    let region = Region::new(pages);
    let mut runs = CopyRuns::new(&stream, 4).unwrap();
    assert!(runs.download(vec![(device.as_slice(), region.clone())]));
    assert!(
        region.copy_from(&[1; 8192]).is_err(),
        "the batch holds the pages"
    );
    let prepared = runs.prepare(&stream).unwrap().unwrap();
    assert_eq!(prepared.home(), stream.id());
    std::mem::forget(prepared);
    assert!(runs.is_empty());
    drop(runs);
    assert!(
        region.copy_from(&[1; 8192]).is_err(),
        "a leaked batch keeps its accesses"
    );

    let other = Stream::new().unwrap();
    let region = Region::new(PinnedPages::commit(8192, true).unwrap());
    let mut runs = CopyRuns::new(&stream, 4).unwrap();
    assert!(runs.download(vec![(device.as_slice(), region.clone())]));
    assert!(runs.prepare(&other).is_err());
    assert!(runs.is_empty());
    assert!(region.copy_from(&[1; 8192]).is_ok());
}

/// Restores on the device's copy engine (Gufo #1291, its `sdmatypes` and
/// `sdmaodd` probes): settled uploads from registered pages and from lent
/// rows copy byte-exactly on the engine at odd offsets and lengths, without
/// the snapshot kernel; pageable pages, out of the engine's reach, keep the
/// stream path.
#[test]
fn copy_engine_restores_byte_exact() {
    let engine = device_copy_engine().expect("gfx1151 has an SDMA copy engine");
    let classes = StreamClasses::new(Some(engine)).unwrap();
    assert!(classes.restore.has_engine() && !classes.background.has_engine());
    let expected = snapshot_pattern();
    let home = Stream::new().unwrap();
    let mut device = home.alloc::<u8>(SNAPSHOT_BYTES).unwrap();
    let registered = Region::new(PinnedPages::commit(SNAPSHOT_BYTES, true).unwrap());
    registered.copy_from(&expected).unwrap();
    let pageable = Region::new(PinnedPages::commit(SNAPSHOT_BYTES, false).unwrap());
    pageable.copy_from(&expected).unwrap();
    let mut lent = home.alloc::<u8>(SNAPSHOT_BYTES).unwrap();
    home.upload(&expected, lent.as_mut_slice()).unwrap();
    let rows = DeviceRows::lend(lent.as_slice(), &Settled::new(&home).unwrap()).unwrap();
    let guard = vec![0xcd_u8; SNAPSHOT_BYTES];
    for (name, source, on_engine) in [
        ("registered", &registered, true),
        ("lent rows", &rows, true),
        ("pageable", &pageable, false),
    ] {
        for size in SIZES {
            for offset in OFFSETS {
                let first = SNAPSHOT_BYTES - size - offset;
                home.upload(&guard, device.as_mut_slice()).unwrap();
                home.synchronize().unwrap();
                let mut transfer = classes.restore.try_acquire_engine().unwrap();
                assert!(transfer.on_engine());
                let mut done = transfer
                    .upload_settled(vec![(
                        source.sub(first, size).unwrap(),
                        device.slice_mut(first..first + size),
                    )])
                    .unwrap();
                assert_eq!(done.wait(), TransferResult::Succeeded);
                let copies = (transfer.engine_copies(), transfer.kernel_copies());
                drop((done, transfer));
                let actual = device_bytes(&home, device.as_slice());
                let case = format!("{name} size {size} offset {offset}");
                assert_eq!(
                    &actual[first..first + size],
                    &expected[first..first + size],
                    "{case}"
                );
                assert!(actual[..first].iter().all(|&b| b == 0xcd), "{case}");
                assert!(actual[first + size..].iter().all(|&b| b == 0xcd), "{case}");
                let engine_copies = usize::from(on_engine && size > 0);
                assert_eq!(copies.0, engine_copies, "{case}");
                if on_engine {
                    assert_eq!(copies.1, 0, "{case}");
                }
            }
        }
    }
}

/// An engine restore completes while another stream is busy: its copies
/// queue behind no stream's work and its completion records no event, so a
/// restore beside decode no longer waits for whole decode graphs (Gufo
/// #1291).
#[test]
fn copy_engine_restores_beside_busy_streams() {
    let engine = device_copy_engine().expect("gfx1151 has an SDMA copy engine");
    let pool = TransferPool::with_priority(4, 1, RESTORE_PRIORITY, Some(engine)).unwrap();
    let expected = snapshot_pattern();
    let host = Region::new(PinnedPages::commit(SNAPSHOT_BYTES, true).unwrap());
    host.copy_from(&expected).unwrap();
    let home = Stream::new().unwrap();
    let mut device = home.alloc::<u8>(SNAPSHOT_BYTES).unwrap();
    home.fill_bytes(device.as_mut_slice(), 0).unwrap();
    home.synchronize().unwrap();
    // Long work on another stream, as decode graphs beside the restore.
    let decode = Stream::new().unwrap();
    let mut busy = decode.alloc::<u8>(256 << 20).unwrap();
    for _ in 0..64 {
        decode.fill_bytes(busy.as_mut_slice(), 1).unwrap();
    }
    let behind = Event::new().unwrap();
    decode.record(&behind).unwrap();
    let mut transfer = pool.try_acquire_engine().unwrap();
    let mut done = transfer
        .upload_settled(vec![(host.clone(), device.as_mut_slice())])
        .unwrap();
    assert_eq!(done.wait(), TransferResult::Succeeded);
    assert!(
        !behind.query().unwrap(),
        "the engine restore waited for the busy stream"
    );
    assert_eq!(transfer.engine_copies(), 1);
    drop((done, transfer));
    assert_eq!(device_bytes(&home, device.as_slice()), expected);
    decode.synchronize().unwrap();
}

/// Head-major planes to token-major rows and back (Gufo's per-head 2D
/// copies of the MTP head's cache): plane `i` fills the `i`-th `width`
/// bytes of every row, byte-exact for registered and pageable pages;
/// mismatched sizes are refused before any copy.
#[test]
fn interleaved_copies_transpose_planes() {
    const WIDTH: usize = 1024 + 4;
    const ROWS: usize = 37;
    const PLANES: usize = 3;
    let home = Stream::new().unwrap();
    let pool = TransferPool::new(2).unwrap();
    let expected: Vec<Vec<u8>> = (0..PLANES)
        .map(|i| pattern(ROWS * WIDTH, i as u8 * 41 + 3))
        .collect();
    let mut planes: Vec<_> = expected
        .iter()
        .map(|bytes| {
            let mut plane = home.alloc::<u8>(ROWS * WIDTH).unwrap();
            home.upload(bytes, plane.as_mut_slice()).unwrap();
            plane
        })
        .collect();
    home.synchronize().unwrap();
    for pin in [true, false] {
        let host = Region::new(PinnedPages::commit(ROWS * PLANES * WIDTH, pin).unwrap());
        let mut transfer = pool.try_acquire().unwrap();
        let views: Vec<_> = planes.iter().map(|plane| plane.as_slice()).collect();
        assert!(
            transfer
                .download_interleaved_settled(&views, &host.sub(0, WIDTH).unwrap(), WIDTH)
                .is_err()
        );
        let mut done = transfer
            .download_interleaved_settled(&views, &host, WIDTH)
            .unwrap();
        assert_eq!(done.wait(), TransferResult::Succeeded);
        drop((done, transfer));
        let rows = host.to_vec().unwrap();
        for (r, row) in rows.chunks(PLANES * WIDTH).enumerate() {
            for (i, part) in row.chunks(WIDTH).enumerate() {
                assert_eq!(
                    part,
                    &expected[i][r * WIDTH..(r + 1) * WIDTH],
                    "pinned {pin}"
                );
            }
        }
        for plane in &mut planes {
            home.fill_bytes(plane.as_mut_slice(), 0).unwrap();
        }
        home.synchronize().unwrap();
        let mut transfer = pool.try_acquire().unwrap();
        let targets: Vec<_> = planes
            .iter_mut()
            .map(|plane| plane.as_mut_slice())
            .collect();
        let mut done = transfer
            .upload_interleaved_settled(&host, targets, WIDTH)
            .unwrap();
        assert_eq!(done.wait(), TransferResult::Succeeded);
        drop((done, transfer));
        for (plane, bytes) in planes.iter().zip(&expected) {
            assert_eq!(
                &device_bytes(&home, plane.as_slice()),
                bytes,
                "pinned {pin}"
            );
        }
    }
}
