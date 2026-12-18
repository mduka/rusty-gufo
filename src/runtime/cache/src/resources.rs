//! The provider contract of one component cache (`src/cache/component_resources.hpp`)
//! and its backing policy (`src/core/hip/component_cache_resources.cpp`).
//!
//! The model supplies physical storage for captures; queueing, retention
//! and admission policy stay in the serving layer. [`component_cache_resources`]
//! builds the resources of any adapter with a backing plan from a page
//! provider and a transfer-stream pool (gufo-hip supplies both).
//! `commit_backing` sizes the pool without committing pages;
//! `reserve_backing` commits the free reserve before readiness (C++: a
//! fixed 2 GiB); `prepare_prefill` grows free backing ahead of each prefill
//! as C++ does, and the pool keeps fully free segments until an idle period,
//! then those beyond the reserve go ([`crate::backing`]).
//!
//! Where the provider has state pages ([`BackingProvider::state_pages`],
//! Gufo #1251), segments take them first when the host can spare them, and
//! sessions borrow them back while the host is at its floor: the serving
//! layer installs the eviction that frees them
//! ([`ComponentCacheResources::set_shed`]), and lending stays off without it
//! (Gufo #1272).

use std::any::Any;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, Weak};
use std::time::{Duration, Instant};

use gufo_mem::{RemapBarrier, StateLedger};

use crate::adapter::Adapter;
use crate::backing::{
    BackingBlock, BackingPoolConfig, CommittedBackingPool, GROW_AHEAD_SHORT_BYTES, PageProvider,
    Shed, StatePages, grow_ahead_target_with, heap_fits_above_reserve, registration_charged,
    registration_keeps_reserve,
};
use crate::checkpoint::{Payload, PayloadRequest};
use crate::completion::StreamLease;
use crate::error::{Error, Result};
use crate::ledger::ResourceLedger;
use crate::memory::Region;
use crate::slot::SlotLease;
/// The observed-row copy (`source, destination, stream`) and the staging
/// allocator are the persistence types.
pub use crate::streaming::{CopyRows, StagingAllocator};
use crate::types::ComponentKind;

/// What a capture buffer becomes once its transfer completed.
pub trait CaptureStorage<A: Adapter + ?Sized>: Send {
    /// A committed copy.
    fn finish(self: Box<Self>) -> Result<Payload>;

    /// Assigned backing for rows borrowed from `lease`'s slot, without
    /// copying them now; `source` is the adapter's view of the rows, kept
    /// immutable by the slot guard.
    fn borrow(self: Box<Self>, lease: &mut SlotLease<A>, source: Option<Region>)
    -> Result<Payload>;

    /// False for storage that only commits copies (C++ leaves `borrow`
    /// unset): captures then copy rows instead of borrowing them.
    fn can_borrow(&self) -> bool {
        true
    }
}

/// Storage for one capture payload: its bytes, then either a committed copy
/// or borrowed rows.
pub struct CaptureBuffer<A: Adapter + ?Sized> {
    region: Region,
    storage: Box<dyn CaptureStorage<A>>,
}

impl<A: Adapter + ?Sized> CaptureBuffer<A> {
    pub fn new(region: Region, storage: Box<dyn CaptureStorage<A>>) -> Self {
        Self { region, storage }
    }

    /// The bytes a capture writes. Adjacent buffers of one allocation join
    /// ([`Region::follows`]).
    pub fn region(&self) -> &Region {
        &self.region
    }

    pub fn finish(self) -> Result<Payload> {
        self.storage.finish()
    }

    pub fn borrow(self, lease: &mut SlotLease<A>, source: Option<Region>) -> Result<Payload> {
        self.storage.borrow(lease, source)
    }

    /// The storage can take borrowed rows.
    pub fn can_borrow(&self) -> bool {
        self.storage.can_borrow()
    }
}

/// Backing state for metrics: committed and pinned bytes, live segments.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BackingMetrics {
    pub committed_bytes: usize,
    /// The part of the committed backing given back to the host under
    /// memory pressure and not committed again yet; it holds no payload
    /// (`surrendered_backing_bytes`, Gufo #1995).
    pub surrendered_bytes: usize,
    /// The payload capacity the backing can grow to, below the budget by
    /// the share kept for index and metadata (`backing_capacity_bytes`).
    pub capacity_bytes: usize,
    pub pinned_bytes: usize,
    pub segments: usize,
    pub segment_commits: usize,
}

pub type Allocate<A> = Arc<dyn Fn(&PayloadRequest) -> Result<CaptureBuffer<A>> + Send + Sync>;
pub type PreparePrefill = Arc<dyn Fn(usize) + Send + Sync>;
pub type PrepareCapture = Arc<dyn Fn(usize) + Send + Sync>;
pub type AwaitCapture = Arc<dyn Fn() + Send + Sync>;
pub type ReserveBacking = Arc<dyn Fn(usize) + Send + Sync>;
pub type SetShortGrowAhead = Arc<dyn Fn(usize) + Send + Sync>;
pub type BackingActivity = Arc<dyn Fn() + Send + Sync>;
pub type CanCapture = Arc<dyn Fn(&[PayloadRequest]) -> bool + Send + Sync>;
pub type CommitBacking = Arc<dyn Fn(usize) -> Result<()> + Send + Sync>;
pub type PinnedBytes = Arc<dyn Fn() -> usize + Send + Sync>;
pub type ReleaseHost = Arc<dyn Fn(usize) -> usize + Send + Sync>;
pub type BackingMetricsFn = Arc<dyn Fn() -> BackingMetrics + Send + Sync>;
/// The reserve that stops the backing from growing now (`host_reserve`,
/// `own_share` or `device_heap_reserve`), or `None`.
pub type BackingLimit = Arc<dyn Fn() -> Option<&'static str> + Send + Sync>;
/// Installs (`Some`) or removes (`None`) the serving layer's eviction for
/// pages sessions borrow back.
pub type SetShed = Arc<dyn Fn(Option<Shed>) + Send + Sync>;
/// A range of state pages of at least the given bytes, or `None` where pages
/// cannot be lent.
pub type StatePagesFactory = Arc<dyn Fn(usize) -> Option<Arc<dyn StatePages>> + Send + Sync>;

/// A payload for completed append rows that shares their storage (`view`,
/// from [`Adapter::borrow_rows_view`]) instead of copying it, charged to the
/// ledger like a copy (Gufo #1308's `share`). The rows stay valid when the
/// slot is rewound, reused or dropped, so they need no borrow, guard or
/// preservation. `None` when this storage cannot be shared; the caller
/// then allocates.
pub type ShareRows = Arc<dyn Fn(&PayloadRequest, &Region) -> Option<Payload> + Send + Sync>;
/// Whether payload memory is readable by the device only (Gufo's
/// `device_only`): a reader on the host copies it through a stream
/// (`copy_observed_rows`) instead.
pub type DeviceOnly = Arc<dyn Fn(&Region) -> bool + Send + Sync>;
/// Copies device-only payload bytes (`source`) to host memory the device
/// can address (`destination`, staging), on the caller's thread and outside
/// every stream, and waits for the copy (Gufo's `copy_device_only`). False
/// when it cannot: the reader then copies through its stream, behind
/// whatever that stream's queue is running.
pub type CopyDeviceOnly = Arc<dyn Fn(&Region, &Region) -> bool + Send + Sync>;
/// Housekeeping that waits for the device (Gufo's `settle`: releasing the
/// addresses of shared storage that is gone). The serving layer calls it
/// on the thread that runs the model, between its launches, and while idle.
pub type Settle = Arc<dyn Fn() + Send + Sync>;
/// Keeps a shared payload counted until it drops.
pub type ShareKeep = Box<dyn Any + Send + Sync>;
/// The rows of an adapter's lent view kept in their session page, as a
/// payload region that holds `keep` while it lives; `None` when they
/// cannot be.
pub type ShareView = Arc<dyn Fn(&Region, ShareKeep) -> Option<Region> + Send + Sync>;

/// Session pages a checkpoint keeps instead of copying their rows (Gufo
/// #1308): the device's shared rows (`mem::CreateSharedRows`) and how the
/// provider turns a lent view of rows into a payload region in their page.
#[derive(Clone)]
pub struct SharedRowsBacking {
    pub rows: Arc<dyn gufo_mem::SharedRows>,
    pub share: ShareView,
    pub device_only: DeviceOnly,
    pub copy_device_only: Option<CopyDeviceOnly>,
}

/// The provider contract for one component cache.
pub struct ComponentCacheResources<A: Adapter + ?Sized> {
    /// Keeps provider state alive with the resources.
    pub owner: Option<Arc<dyn Any + Send + Sync>>,
    pub adapter: Arc<A>,
    /// Leases a transfer stream; `None` while the pool is exhausted.
    pub stream: StreamLease,
    /// Optional stream classes; `None`, or an exhausted class, falls back
    /// to `stream`. Foreground restores never queue behind captures or
    /// persistence on a shared FIFO stream, and disk writes never queue in
    /// front of a restore.
    pub restore_stream: Option<StreamLease>,
    pub background_stream: Option<StreamLease>,
    /// The restore leases copy on a copy engine inside a
    /// [`crate::streaming::BesideDecodeScope`], so restores may run beside
    /// decoders.
    pub restore_beside_decode: bool,
    pub allocate: Allocate<A>,
    pub staging: StagingAllocator,
    /// Prepares backing before the next prefill chunk of the given tokens,
    /// after any fallback capture, alongside the prefill's GPU work.
    pub prepare_prefill: Option<PreparePrefill>,
    /// Optional: prepares free backing for captures of about this many
    /// payload bytes off the calling thread. A disk restore asks before it
    /// starts for its checkpoint's bytes plus those of restores not
    /// captured yet, since the capture after each one needs its whole
    /// checkpoint.
    pub prepare_capture: Option<PrepareCapture>,
    /// Optional: returns once the backing `prepare_capture` asked for is
    /// free, or will not be. A disk restore whose copies run beside decoders
    /// calls it after them, on their thread: a restore can outrun the
    /// backing, and its capture would then wait for the rest on the serving
    /// thread, with every decoder. Any thread may call it while others
    /// capture.
    pub await_capture: Option<AwaitCapture>,
    /// After `commit_backing`, before readiness: commits this many bytes of
    /// free backing and keeps them free through idle periods
    /// (`--cache-ram-warm-bytes`); returns when they are committed.
    pub reserve_backing: Option<ReserveBacking>,
    /// Optional: the free backing `prepare_prefill` grows ahead of prompts
    /// shorter than [`crate::backing::LONG_PREFILL_TOKENS`], the model's in
    /// place of [`GROW_AHEAD_SHORT_BYTES`]; set before readiness.
    pub short_grow_ahead: Option<SetShortGrowAhead>,
    /// Records a restore for the backing's idle release.
    pub backing_activity: Option<BackingActivity>,
    /// Optional capacity bound before assigning a complete capture. False
    /// takes the ordinary reclamation path; true still requires every
    /// allocation.
    pub can_capture: Option<CanCapture>,
    /// Initialization after slots allocate: sizes the payload backing for
    /// the post-slot budget.
    pub commit_backing: Option<CommitBacking>,
    /// Host bytes the slots pinned and charged as they allocated.
    pub pinned_bytes: Option<PinnedBytes>,
    pub copy_observed_rows: Option<CopyRows>,
    pub backing_metrics: Option<BackingMetricsFn>,
    /// Optional: the reserve that stops the backing from growing now. A
    /// capture refused below the budget names it (`backing_limit`,
    /// Gufo #1903).
    pub backing_limit: Option<BackingLimit>,
    /// At most this many transfers of one capture or restore are in flight
    /// before waiting (16 at most).
    pub transfer_batch_size: usize,
    pub reassignment_batch_size: usize,
    /// Optional: gives up to about the bytes asked for of committed backing
    /// whose payloads are all gone back to the host, and returns the bytes
    /// it released; nothing is evicted. The serving layer calls it only
    /// while no work runs. Released backing comes back as captures need it,
    /// under the provider's usual growth rules.
    pub release_host: Option<ReleaseHost>,
    /// Optional: committed bytes `release_host` could give back once their
    /// payloads are gone (lent and given-back state pages excluded): once
    /// none is left, evicting checkpoints releases nothing more.
    pub host_releasable: Option<PinnedBytes>,
    /// Optional: installs how the provider evicts one retained checkpoint
    /// when sessions need its pages back (`None` removes it). The function
    /// returns false when nothing could go. Only a provider whose backing
    /// sessions can borrow sets this; it lends only while one is installed.
    pub set_shed: Option<SetShed>,
    /// Optional: loading has ended (after `reserve_backing`): state pages
    /// then come only from free 2 MiB blocks, never by compaction beside
    /// running work.
    pub start_serving: Option<BackingActivity>,
    /// Optional: payloads of completed append rows that share the session
    /// pages they live in ([`ShareRows`]); used only for an adapter that
    /// sets [`crate::Capabilities::shared_restore`].
    pub share: Option<ShareRows>,
    /// Optional: whether payload bytes are readable by the device only.
    pub device_only: Option<DeviceOnly>,
    /// Optional: copies device-only payload bytes to staging off every
    /// stream.
    pub copy_device_only: Option<CopyDeviceOnly>,
    /// Optional housekeeping that waits for the device.
    pub settle: Option<Settle>,
}

/// Policy inputs the backing provider does not own.
#[derive(Clone)]
pub struct ComponentCacheHooks {
    /// Always-available host headroom (the runtime's host snapshot ceiling).
    pub host_ceiling: Arc<dyn Fn() -> usize + Send + Sync>,
    pub warn: Arc<dyn Fn(&str) + Send + Sync>,
    pub info: Arc<dyn Fn(&str) + Send + Sync>,
    /// Native transfer streams created up front for captures, restores and
    /// idle spill (Gufo #1108). With `transfer_leases` zero each lease owns
    /// an exclusive stream; with more leases than streams, independently
    /// fenced leases share FIFO streams ([`plan_component_transfers`] sizes
    /// both from the serving slots). Must be nonzero.
    pub transfer_streams: usize,
    /// Logical stream leases created up front; zero means
    /// `transfer_streams`. They must cover each slot's preservation lease,
    /// its foreground batches, idle work and disk staging. Sharing streams
    /// never waits for another lease and creates nothing on acquisition.
    pub transfer_leases: usize,
}

/// Native transfer streams and leases for a component cache of
/// `sessions` slots (`PlanComponentTransfers`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ComponentTransferPlan {
    pub native_streams: usize,
    pub leases: usize,
}

/// Each exclusively leased slot runs one capture, restore or reassignment
/// batch (at most 16 transfers) and keeps one preservation lease; allow one
/// submitted idle piece per slot and one serialized disk-staging transfer.
/// The streams match the slot producers plus disk; transfers queue on a
/// shared stream, and the leases bound outstanding completions.
pub fn plan_component_transfers(sessions: usize) -> Result<ComponentTransferPlan> {
    if sessions == 0 {
        return Err(Error::InvalidArgument("cache transfer plan requires sessions"));
    }
    let leases = sessions
        .checked_mul(18)
        .and_then(|leases| leases.checked_add(1))
        .ok_or(Error::Overflow("cache transfer plan overflows"))?;
    Ok(ComponentTransferPlan { native_streams: sessions + 1, leases })
}

impl ComponentCacheHooks {
    pub const DEFAULT_TRANSFER_STREAMS: usize = 64;

    /// The leases these hooks ask for (`transfer_leases`, else one per
    /// stream).
    pub fn leases(&self) -> usize {
        if self.transfer_leases == 0 { self.transfer_streams } else { self.transfer_leases }
    }

    pub fn new(
        host_ceiling: Arc<dyn Fn() -> usize + Send + Sync>,
        warn: Arc<dyn Fn(&str) + Send + Sync>,
        info: Arc<dyn Fn(&str) + Send + Sync>,
    ) -> Self {
        Self {
            host_ceiling,
            warn,
            info,
            transfer_streams: Self::DEFAULT_TRANSFER_STREAMS,
            transfer_leases: 0,
        }
    }
}

/// The physical side of the resources: pages, streams, staging and the
/// observed-row copy.
pub struct BackingProvider {
    pub pages: Arc<dyn PageProvider>,
    pub streams: StreamLease,
    /// Restore and disk-write stream classes beside `streams`
    /// ([`ComponentCacheResources::restore_stream`]).
    pub restore_streams: Option<StreamLease>,
    pub background_streams: Option<StreamLease>,
    pub restore_beside_decode: bool,
    pub staging: StagingAllocator,
    pub copy_observed_rows: Option<CopyRows>,
    /// Keeps the provider's state (stream pool) alive.
    pub owner: Option<Arc<dyn Any + Send + Sync>>,
    /// State pages segments may take (`mem::CreateLendableRange`); `None`
    /// commits host pages only.
    pub state_pages: Option<StatePagesFactory>,
    /// Session pages checkpoints may keep (`mem::CreateSharedRows`); `None`
    /// copies rows to the backing.
    pub shared_rows: Option<SharedRowsBacking>,
}

/// Counts a shared payload's bytes until it drops (Gufo's `Counted`).
struct Counted {
    shared_bytes: Arc<AtomicUsize>,
    bytes: usize,
}

impl Counted {
    fn new(shared_bytes: &Arc<AtomicUsize>, bytes: usize) -> Self {
        shared_bytes.fetch_add(bytes, Ordering::Relaxed);
        Self { shared_bytes: shared_bytes.clone(), bytes }
    }
}

impl Drop for Counted {
    fn drop(&mut self) {
        self.shared_bytes.fetch_sub(self.bytes, Ordering::Relaxed);
    }
}

/// Logs what the remap barrier cost this server when the resources end
/// (Gufo's `~Backing`): `unquiet` counts settles that gave up waiting for a
/// quiet device, `unflushed` those whose translation flush failed.
struct BarrierReport {
    info: Arc<dyn Fn(&str) + Send + Sync>,
}

impl Drop for BarrierReport {
    fn drop(&mut self) {
        let barrier = RemapBarrier::stats();
        if barrier.settles != 0 {
            (self.info)(&format!(
                "{SCHEMA} event=remap_barrier settles={} unquiet={} unflushed={} total_us={}",
                barrier.settles, barrier.unquiet, barrier.unflushed, barrier.micros
            ));
        }
    }
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

struct BlockStorage {
    block: BackingBlock,
    request: PayloadRequest,
}

impl<A: Adapter + ?Sized> CaptureStorage<A> for BlockStorage {
    fn finish(self: Box<Self>) -> Result<Payload> {
        let mut block = self.block;
        block.convert()?;
        block.take_payload()
    }

    fn borrow(
        self: Box<Self>,
        lease: &mut SlotLease<A>,
        source: Option<Region>,
    ) -> Result<Payload> {
        let rows = self.block.borrow(
            lease,
            self.request.component,
            self.request.first,
            self.request.end,
            self.request.bytes,
            source,
        )?;
        Payload::borrowed(rows)
    }
}

/// Refusals of segment growth, logged once per refused period.
#[derive(Default)]
struct Limited {
    refused: Option<Instant>,
    active: bool,
    /// The reserve that refused growth while `active`.
    kind: &'static str,
    /// A registration was charged to the device heap; later segments are
    /// checked against the reserve before they commit.
    charged: bool,
}

const SCHEMA: &str = "schema=component-cache-v1";

/// The resources of `adapter`, whose `backing_plan` sizes one block class.
pub fn component_cache_resources<A: Adapter + ?Sized>(
    adapter: Arc<A>,
    ledger: &ResourceLedger,
    hooks: ComponentCacheHooks,
    backing: BackingProvider,
) -> Result<ComponentCacheResources<A>> {
    if hooks.transfer_streams == 0 {
        return Err(Error::InvalidArgument("component cache needs at least one transfer stream"));
    }
    let rounded = |bytes: usize| bytes.div_ceil(4096) * 4096;
    let classes: HashMap<u32, usize> = adapter
        .components()
        .iter()
        .map(|d| {
            let bytes = if d.kind == ComponentKind::PrivateState {
                d.state_bytes
            } else {
                d.row_bytes * d.rows_per_chunk as usize
            };
            (d.id.0, rounded(bytes))
        })
        .collect();
    let classes = Arc::new(classes);
    let pool: Arc<Mutex<Option<Arc<CommittedBackingPool>>>> = Arc::default();
    let pages = backing.pages.clone();
    let limited = Arc::new(Mutex::new(Limited::default()));
    // Set once loading ends (`start_serving`).
    let serving = Arc::new(AtomicBool::new(false));
    // The serving layer's eviction for borrowed pages. It is called without
    // this lock (it holds the cache's state through a weak handle), so a
    // cache that ends during a call is never waited for here.
    let shed_slot: Arc<Mutex<Option<Shed>>> = Arc::default();
    // Keeps checkpoint rows in the session pages that hold them; `None`
    // where rows are copied to the pool instead.
    let shared = backing.shared_rows.clone();
    // Bytes of payloads that share session pages, and the payload bytes the
    // RAM budget covers (set with the backing). Shared payloads and the
    // pool's committed blocks together stay within it: what the budget
    // holds beyond is the ledger's room for metadata, and a payload that
    // took it would fail every later capture and disk write.
    let shared_bytes = Arc::new(AtomicUsize::new(0));
    let payload_capacity = Arc::new(AtomicUsize::new(0));

    let commit_backing = {
        let shared = shared.clone();
        let shared_bytes = shared_bytes.clone();
        let payload_capacity = payload_capacity.clone();
        let pool = pool.clone();
        let adapter = adapter.clone();
        let ledger = ledger.clone();
        let hooks = hooks.clone();
        let classes = classes.clone();
        let pages = pages.clone();
        let limited = limited.clone();
        let serving = serving.clone();
        let shed_slot = shed_slot.clone();
        let state_pages = backing.state_pages.clone();
        Arc::new(move |budget: usize| -> Result<()> {
            let plan = adapter.backing_plan(budget);
            let [allocation] = plan.as_slice() else {
                return Err(Error::Runtime(format!(
                    "a RAM cache budget of {budget} bytes is too small for its backing; use a larger --cache-ram-bytes, or --cache-ram-bytes off"
                )));
            };
            // A payload cannot span segments, so segments of about 128 MiB
            // bound registration pauses and stranded edge space, fitting at
            // least two of the largest payloads.
            let largest = classes.values().copied().max().unwrap_or(0);
            let block = allocation.block_bytes;
            if block == 0 {
                return Err(Error::InvalidArgument("backing plan without a block size"));
            }
            let target = ((128usize << 20).max(2 * largest) / block).max(1);
            let parts = allocation.blocks.div_ceil(target).max(1);
            let segment = allocation.blocks.div_ceil(parts) * block;
            payload_capacity.store(allocation.blocks * block, Ordering::Relaxed);
            // Commit segments from state pages that sessions can borrow
            // back, when the state backend can lend them. The pages are
            // device heap pages, so the heap reserve applies from the first
            // segment.
            let lendable =
                state_pages.as_ref().and_then(|create| create(allocation.blocks * block));
            let lends = lendable.is_some();
            if lends {
                lock(&limited).charged = true;
            }
            // The cache grows only from free pages, above the free floor.
            // Below it the cache does not grow; sessions borrow its pages
            // back instead of making new ones.
            let floor = gufo_mem::host_free_floor_bytes();
            let refuse = {
                let warn = hooks.warn.clone();
                move |limited: &mut Limited, kind: &'static str, detail: String| {
                    if !limited.active {
                        warn(&format!("{SCHEMA} event=backing_limited reason={kind} {detail}"));
                    }
                    limited.active = true;
                    limited.kind = kind;
                    limited.refused = Some(Instant::now());
                    false
                }
            };
            let admit = {
                let limited = limited.clone();
                let refuse = refuse.clone();
                let host_ceiling = hooks.host_ceiling.clone();
                let pages = pages.clone();
                // The pool keeps this admission: a strong handle would keep
                // the pool, and every segment it committed, after the cache
                // ends.
                let pool: Weak<Mutex<Option<Arc<CommittedBackingPool>>>> = Arc::downgrade(&pool);
                let shared_bytes = shared_bytes.clone();
                let payload_capacity = payload_capacity.clone();
                Arc::new(move |bytes: usize| {
                    // The cache ended: nothing grows any more.
                    let Some(pool) = pool.upgrade() else {
                        return false;
                    };
                    // Read before the refusal state: the pool's lock is
                    // never taken under it.
                    let committed = lock(&pool).as_ref().map_or(0, |pool| pool.committed_bytes());
                    // Payloads that share session pages hold this part of
                    // the budget. The capture evicts and asks again, so no
                    // latch: the answer changes with the next eviction.
                    if committed
                        .saturating_add(bytes)
                        .saturating_add(shared_bytes.load(Ordering::Relaxed))
                        > payload_capacity.load(Ordering::Relaxed)
                    {
                        return false;
                    }
                    let mut limited = lock(&limited);
                    // Pressure retries ask once per capture; recheck at most
                    // once a second while growth is refused.
                    if limited.active
                        && limited
                            .refused
                            .is_some_and(|refused| refused.elapsed() < Duration::from_secs(1))
                    {
                        return false;
                    }
                    let ceiling = host_ceiling();
                    if ceiling < bytes {
                        return refuse(
                            &mut limited,
                            "host_reserve",
                            format!("segment_bytes={bytes} host_headroom_bytes={ceiling}"),
                        );
                    }
                    // Host pages beside state pages: within the cache's own
                    // share, as without state pages. Only state pages borrow.
                    if lends
                        && committed.saturating_add(bytes)
                            > StateLedger::process().lender_grant_bytes()
                    {
                        return refuse(
                            &mut limited,
                            "own_share",
                            format!("segment_bytes={bytes} committed_bytes={committed}"),
                        );
                    }
                    if !limited.charged {
                        return true;
                    }
                    // On a charging host, refuse before committing and
                    // registering a segment that would only be released.
                    let free = pages.device_heap_free();
                    if free.is_some_and(|free| heap_fits_above_reserve(free as u64, bytes as u64)) {
                        return true;
                    }
                    refuse(
                        &mut limited,
                        "device_heap_reserve",
                        format!(
                            "segment_bytes={bytes} device_heap_free_bytes={}",
                            free.unwrap_or(0)
                        ),
                    )
                })
            };
            // Registered pages are charged to the device heap on some hosts
            // only. Where they are, keep its dispatch reserve so session and
            // scratch allocations do not fall back to managed memory. A
            // provider without a heap (host only) keeps every segment.
            let keep = pages.device_heap_free().is_some().then(|| {
                let limited = limited.clone();
                let refuse = refuse.clone();
                Arc::new(move |bytes: usize, before: usize, after: usize| {
                    let mut limited = lock(&limited);
                    if registration_charged(bytes as u64, before as u64, after as u64) {
                        limited.charged = true;
                    }
                    if registration_keeps_reserve(before as u64, after as u64) {
                        limited.active = false;
                        return true;
                    }
                    refuse(
                        &mut limited,
                        "device_heap_reserve",
                        format!(
                            "segment_bytes={bytes} device_heap_free_bytes={before} device_heap_after_bytes={after}"
                        ),
                    )
                }) as crate::backing::KeepSegment
            });
            let created = CommittedBackingPool::new(
                &ledger,
                pages.clone(),
                BackingPoolConfig {
                    ram_bytes: allocation.blocks * block + allocation.metadata_bytes,
                    block_bytes: block,
                    metadata_headroom_bytes: allocation.metadata_bytes,
                    segment_bytes: segment,
                    admit_segment: Some(admit),
                    keep_segment: keep,
                    idle_release: None,
                    on_event: Some(hooks.info.clone()),
                    lendable,
                    // State pages: the cache's own share while loading,
                    // within the host reserve and reclaiming page cache if
                    // it must (a compaction stall costs nothing yet).
                    // Otherwise its own share or state sessions were
                    // promised but have not written, leaving the free floor.
                    // While loading, page cache counts as free: the loader
                    // is still dropping the model files' pages. While
                    // serving, only free 2 MiB blocks, so no page is made by
                    // compaction. A refusal is silent: the segment takes
                    // host pages instead.
                    admit_state_pages: Some({
                        let serving = serving.clone();
                        let host_ceiling = hooks.host_ceiling.clone();
                        Arc::new(move |bytes: usize| {
                            let loaded = serving.load(Ordering::Acquire);
                            let state = StateLedger::process();
                            let ceiling = host_ceiling();
                            if !loaded
                                && state.totals().lendable_bytes.saturating_add(bytes)
                                    <= state.lender_grant_bytes()
                                && ceiling >= bytes
                            {
                                return true;
                            }
                            let free = if loaded {
                                gufo_mem::host_free_bytes()
                            } else {
                                gufo_mem::host_available_bytes()
                            };
                            free >= floor
                                && free - floor >= bytes as u64
                                && (!loaded
                                    || gufo_mem::can_create_pages_without_reclaim(bytes as u64))
                                && (ceiling >= bytes || state.outstanding_bytes() >= bytes)
                        })
                    }),
                    shed: Some({
                        let shed_slot = shed_slot.clone();
                        Arc::new(move || {
                            let shed = lock(&shed_slot).clone();
                            shed.is_some_and(|shed| shed())
                        })
                    }),
                    // Lend only to a cache that retains checkpoints, and so
                    // installs a shed. With the RAM cache off the backing
                    // stages disk captures only; idle sessions keep the
                    // pages they borrow, so lending it would stop every
                    // later capture (Gufo #1260).
                    may_lend: Some({
                        let shed_slot = shed_slot.clone();
                        Arc::new(move || lock(&shed_slot).is_some())
                    }),
                    // An evicted checkpoint's shared pages go straight back
                    // to the state pool.
                    state_pool_free_pages: shared.as_ref().map(|shared| {
                        let rows = shared.rows.clone();
                        Arc::new(move || rows.free_pages()) as crate::backing::StatePoolFreePages
                    }),
                },
            )?;
            (hooks.info)(&format!(
                "{SCHEMA} event=backing_prepared committed_bytes={} long_term_pinned_bytes={} segment_bytes={segment} capacity_bytes={} backing={}",
                created.committed_bytes(),
                created.long_term_pinned_bytes(),
                allocation.blocks * allocation.block_bytes,
                if created.lends() { "state_pages" } else { "host_pages" }
            ));
            *lock(&pool) = Some(Arc::new(created));
            Ok(())
        })
    };

    let current = {
        let pool = pool.clone();
        move || lock(&pool).clone()
    };

    let allocate: Allocate<A> = {
        let current = current.clone();
        let classes = classes.clone();
        let info = hooks.info.clone();
        let shared_rows = shared.as_ref().map(|shared| shared.rows.clone());
        Arc::new(move |request: &PayloadRequest| -> Result<CaptureBuffer<A>> {
            // Bound the logical capture, then assign whole backing blocks.
            let capacity = classes
                .get(&request.component.0)
                .copied()
                .ok_or(Error::InvalidArgument("capture of an unknown component"))?;
            if request.bytes > capacity {
                return Err(Error::Logic("component capture exceeds its backing class"));
            }
            let pool = current().ok_or(Error::Exhausted)?;
            let commits = pool.segment_commits();
            let started = Instant::now();
            let block = pool.try_acquire(request.category, request.bytes)?;
            // Backing committed where a page was given back to the host
            // reaches the device only after the remap barrier; two
            // atomic reads otherwise. Without it (its flush failed, or
            // this thread captures a graph) the block cannot be used.
            // That is no lack of room, so the capture fails without
            // evicting anything (gufo-org/gufo#1429). With shared pages
            // the state pool's settle runs the barrier, as Gufo's.
            let settled = match &shared_rows {
                Some(rows) => rows.settle_remaps(),
                None => !RemapBarrier::pending() || RemapBarrier::settle(),
            };
            if pool.segment_commits() != commits {
                info(&format!(
                    "{SCHEMA} event=backing_grown committed_bytes={} segments={} long_term_pinned_bytes={} acquire_ms={:.6}",
                    pool.committed_bytes(),
                    pool.page_commit_allocations(),
                    pool.long_term_pinned_bytes(),
                    started.elapsed().as_secs_f64() * 1e3
                ));
            }
            let block = block.ok_or(Error::Exhausted)?;
            if !settled {
                return Err(Error::Runtime(
                    "component backing not settled: the remap barrier failed".into(),
                ));
            }
            Ok(CaptureBuffer::new(
                block.bytes().clone(),
                Box::new(BlockStorage { block, request: *request }),
            ))
        })
    };

    // Prepare after any fallback capture, alongside the prefill's work.
    // Short turns need a smaller reserve for private states and row tails,
    // how much smaller the model sets.
    let short_ahead = Arc::new(AtomicUsize::new(GROW_AHEAD_SHORT_BYTES));
    let prepare_prefill: PreparePrefill = {
        let current = current.clone();
        let short_ahead = short_ahead.clone();
        Arc::new(move |tokens: usize| {
            if let Some(pool) = current() {
                pool.grow_ahead(grow_ahead_target_with(
                    tokens,
                    short_ahead.load(Ordering::Relaxed),
                ));
            }
        })
    };
    let short_grow_ahead: SetShortGrowAhead =
        Arc::new(move |bytes: usize| short_ahead.store(bytes, Ordering::Relaxed));

    let prepare_capture: PrepareCapture = {
        let current = current.clone();
        Arc::new(move |bytes: usize| {
            if let Some(pool) = current() {
                pool.grow_ahead(bytes);
            }
        })
    };

    let await_capture: AwaitCapture = {
        let current = current.clone();
        Arc::new(move || {
            if let Some(pool) = current() {
                pool.wait_while_growing_ahead();
            }
        })
    };

    let reserve_backing: ReserveBacking = {
        let current = current.clone();
        Arc::new(move |bytes: usize| {
            if let Some(pool) = current() {
                pool.reserve(bytes);
            }
        })
    };

    let backing_activity: BackingActivity = {
        let current = current.clone();
        Arc::new(move || {
            if let Some(pool) = current() {
                pool.note_activity();
            }
        })
    };

    let can_capture = {
        let current = current.clone();
        let shared_bytes = shared_bytes.clone();
        Arc::new(move |payloads: &[PayloadRequest]| {
            current()
                .is_some_and(|pool| pool.can_fit(payloads, shared_bytes.load(Ordering::Relaxed)))
        })
    };

    let backing_metrics = {
        let current = current.clone();
        let payload_capacity = payload_capacity.clone();
        Arc::new(move || {
            current().map_or_else(BackingMetrics::default, |pool| BackingMetrics {
                committed_bytes: pool.committed_bytes(),
                surrendered_bytes: pool.surrendered_bytes(),
                capacity_bytes: payload_capacity.load(Ordering::Relaxed),
                pinned_bytes: pool.pinned_bytes(),
                segments: pool.page_commit_allocations(),
                segment_commits: pool.segment_commits(),
            })
        })
    };

    let release_host: ReleaseHost = {
        let current = current.clone();
        let shared_rows = shared.as_ref().map(|shared| shared.rows.clone());
        Arc::new(move |bytes: usize| {
            // Evicted checkpoints' shared pages are back in the state pool;
            // their park addresses still map them until swept.
            let mut released = 0;
            if let Some(rows) = &shared_rows {
                rows.sweep();
                released = rows.release_free(bytes);
            }
            if released < bytes {
                released += current().map_or(0, |pool| pool.surrender(bytes - released));
            }
            released
        })
    };

    (hooks.info)(&format!(
        "{SCHEMA} event=row_storage mode={}",
        if shared.is_some() { "shared_pages" } else { "backing" }
    ));
    // Completed rows in a session's own pages: the checkpoint keeps the
    // pages, mapped a second time in the park, instead of a copy. The
    // session goes on appending to them and copies a page only when it
    // rewrites rows a checkpoint holds.
    let share: Option<ShareRows> = shared.as_ref().map(|shared| {
        let current = current.clone();
        let ledger = ledger.clone();
        let shared_bytes = shared_bytes.clone();
        let payload_capacity = payload_capacity.clone();
        let view_share = shared.share.clone();
        Arc::new(move |request: &PayloadRequest, view: &Region| -> Option<Payload> {
            if view.len() != request.bytes {
                return None;
            }
            // Within the part of the budget the pool has not committed. Past
            // it the budget is in pool blocks, free or not: the rows go
            // there.
            let committed = current().map_or(0, |pool| pool.committed_bytes());
            if committed
                .saturating_add(shared_bytes.load(Ordering::Relaxed))
                .saturating_add(request.bytes)
                > payload_capacity.load(Ordering::Relaxed)
            {
                return None;
            }
            // The payload's owner holds the shared page, counted until it
            // drops.
            let rows = view_share(view, Box::new(Counted::new(&shared_bytes, request.bytes)))?;
            let mut reservation = ledger.reserve_shared(request.bytes).ok()?;
            let charge = reservation.convert().ok()?;
            Payload::committed(charge, rows).ok()
        }) as ShareRows
    });
    let settle: Option<Settle> = shared.as_ref().map(|shared| {
        let rows = shared.rows.clone();
        Arc::new(move || rows.sweep()) as Settle
    });

    let host_releasable: PinnedBytes = {
        let current = current.clone();
        Arc::new(move || current().map_or(0, |pool| pool.releasable_bytes()))
    };

    let set_shed: SetShed = {
        let shed_slot = shed_slot.clone();
        Arc::new(move |shed: Option<Shed>| *lock(&shed_slot) = shed)
    };

    // Ends loading: a refusal while loading is not a refusal while serving.
    let start_serving: BackingActivity = {
        let current = current.clone();
        let serving = serving.clone();
        let limited = limited.clone();
        Arc::new(move || {
            if let Some(pool) = current() {
                pool.start_serving();
            }
            serving.store(true, Ordering::Release);
            lock(&limited).active = false;
        })
    };

    let backing_limit: BackingLimit = Arc::new(move || {
        let limited = lock(&limited);
        limited.active.then_some(limited.kind)
    });

    let report = BarrierReport { info: hooks.info.clone() };
    let owner: Arc<dyn Any + Send + Sync> = Arc::new((pool, backing.owner, report));
    Ok(ComponentCacheResources {
        owner: Some(owner),
        adapter,
        stream: backing.streams,
        restore_stream: backing.restore_streams,
        background_stream: backing.background_streams,
        restore_beside_decode: backing.restore_beside_decode,
        allocate,
        staging: backing.staging,
        prepare_prefill: Some(prepare_prefill),
        prepare_capture: Some(prepare_capture),
        await_capture: Some(await_capture),
        reserve_backing: Some(reserve_backing),
        short_grow_ahead: Some(short_grow_ahead),
        backing_activity: Some(backing_activity),
        can_capture: Some(can_capture),
        commit_backing: Some(commit_backing),
        pinned_bytes: None,
        copy_observed_rows: backing.copy_observed_rows,
        backing_metrics: Some(backing_metrics),
        backing_limit: Some(backing_limit),
        transfer_batch_size: 16,
        reassignment_batch_size: 16,
        release_host: Some(release_host),
        host_releasable: Some(host_releasable),
        set_shed: Some(set_shed),
        start_serving: Some(start_serving),
        share,
        device_only: shared.as_ref().map(|shared| shared.device_only.clone()),
        copy_device_only: shared.as_ref().and_then(|shared| shared.copy_device_only.clone()),
        settle,
    })
}
