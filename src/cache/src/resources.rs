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

use std::any::Any;
use std::collections::HashMap;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use crate::adapter::Adapter;
use crate::backing::{
    BackingBlock, BackingPoolConfig, CommittedBackingPool, PageProvider, grow_ahead_target,
    heap_fits_above_reserve, registration_charged, registration_keeps_reserve,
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
    pub pinned_bytes: usize,
    pub segments: usize,
    pub segment_commits: usize,
}

pub type Allocate<A> = Arc<dyn Fn(&PayloadRequest) -> Result<CaptureBuffer<A>> + Send + Sync>;
pub type PreparePrefill = Arc<dyn Fn(usize) + Send + Sync>;
pub type PrepareCapture = Arc<dyn Fn(usize) + Send + Sync>;
pub type AwaitCapture = Arc<dyn Fn() + Send + Sync>;
pub type ReserveBacking = Arc<dyn Fn(usize) + Send + Sync>;
pub type BackingActivity = Arc<dyn Fn() + Send + Sync>;
pub type CanCapture = Arc<dyn Fn(&[PayloadRequest]) -> bool + Send + Sync>;
pub type CommitBacking = Arc<dyn Fn(usize) -> Result<()> + Send + Sync>;
pub type PinnedBytes = Arc<dyn Fn() -> usize + Send + Sync>;
pub type ReleaseHost = Arc<dyn Fn(usize) -> usize + Send + Sync>;
pub type BackingMetricsFn = Arc<dyn Fn() -> BackingMetrics + Send + Sync>;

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
    /// (`--cache-ram-reserve-bytes`); returns when they are committed.
    pub reserve_backing: Option<ReserveBacking>,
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
        return Err(Error::InvalidArgument(
            "cache transfer plan requires sessions",
        ));
    }
    let leases = sessions
        .checked_mul(18)
        .and_then(|leases| leases.checked_add(1))
        .ok_or(Error::Overflow("cache transfer plan overflows"))?;
    Ok(ComponentTransferPlan {
        native_streams: sessions + 1,
        leases,
    })
}

impl ComponentCacheHooks {
    pub const DEFAULT_TRANSFER_STREAMS: usize = 64;

    /// The leases these hooks ask for (`transfer_leases`, else one per
    /// stream).
    pub fn leases(&self) -> usize {
        if self.transfer_leases == 0 {
            self.transfer_streams
        } else {
            self.transfer_leases
        }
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
        return Err(Error::InvalidArgument(
            "component cache needs at least one transfer stream",
        ));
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

    let commit_backing = {
        let pool = pool.clone();
        let adapter = adapter.clone();
        let ledger = ledger.clone();
        let hooks = hooks.clone();
        let classes = classes.clone();
        let pages = pages.clone();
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
            let limited = Arc::new(Mutex::new(Limited::default()));
            let refuse = {
                let warn = hooks.warn.clone();
                move |limited: &mut Limited, reason: String| {
                    if !limited.active {
                        warn(&format!("{SCHEMA} event=backing_limited reason={reason}"));
                    }
                    limited.active = true;
                    limited.refused = Some(Instant::now());
                    false
                }
            };
            let admit = {
                let limited = limited.clone();
                let refuse = refuse.clone();
                let host_ceiling = hooks.host_ceiling.clone();
                let pages = pages.clone();
                Arc::new(move |bytes: usize| {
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
                            format!(
                                "host_reserve segment_bytes={bytes} host_headroom_bytes={ceiling}"
                            ),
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
                        format!(
                            "device_heap_reserve segment_bytes={bytes} device_heap_free_bytes={}",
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
                        format!(
                            "device_heap_reserve segment_bytes={bytes} device_heap_free_bytes={before} device_heap_after_bytes={after}"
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
                },
            )?;
            (hooks.info)(&format!(
                "{SCHEMA} event=backing_prepared committed_bytes={} long_term_pinned_bytes={} segment_bytes={segment}",
                created.committed_bytes(),
                created.long_term_pinned_bytes()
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
        Arc::new(
            move |request: &PayloadRequest| -> Result<CaptureBuffer<A>> {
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
                Ok(CaptureBuffer::new(
                    block.bytes().clone(),
                    Box::new(BlockStorage {
                        block,
                        request: *request,
                    }),
                ))
            },
        )
    };

    // Prepare after any fallback capture, alongside the prefill's work.
    // Short turns need a smaller reserve for private states and row tails.
    let prepare_prefill: PreparePrefill = {
        let current = current.clone();
        Arc::new(move |tokens: usize| {
            if let Some(pool) = current() {
                pool.grow_ahead(grow_ahead_target(tokens));
            }
        })
    };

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
        Arc::new(move |payloads: &[PayloadRequest]| {
            current().is_some_and(|pool| pool.can_fit(payloads))
        })
    };

    let backing_metrics = {
        let current = current.clone();
        Arc::new(move || {
            current().map_or_else(BackingMetrics::default, |pool| BackingMetrics {
                committed_bytes: pool.committed_bytes(),
                pinned_bytes: pool.pinned_bytes(),
                segments: pool.page_commit_allocations(),
                segment_commits: pool.segment_commits(),
            })
        })
    };

    let release_host: ReleaseHost = {
        let current = current.clone();
        Arc::new(move |bytes: usize| current().map_or(0, |pool| pool.surrender(bytes)))
    };

    let owner: Arc<dyn Any + Send + Sync> = Arc::new((pool, backing.owner));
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
        backing_activity: Some(backing_activity),
        can_capture: Some(can_capture),
        commit_backing: Some(commit_backing),
        pinned_bytes: None,
        copy_observed_rows: backing.copy_observed_rows,
        backing_metrics: Some(backing_metrics),
        transfer_batch_size: 16,
        reassignment_batch_size: 16,
        release_host: Some(release_host),
    })
}
