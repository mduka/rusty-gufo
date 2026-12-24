//! The component cache's serving orchestration (Gufo v0.34.0
//! `src/cli/serve/component_text_cache.{hpp,cpp}`): execution slots whose
//! states are the runner's adapter slots, the prefix index over live
//! frontiers, RAM checkpoints and disk publications, retention, the disk
//! tier and its persistence queue, and the leases the runner pool drives.
//!
//! Every text runner continues through this cache: its adapter describes the
//! state as components, and a lease's captures are component checkpoints.

use std::cell::{Cell, RefCell};
use std::io::Read as _;
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, Weak};
use std::time::{Duration, Instant};

use gufo_cache::checkpoint::{CheckpointRequest, PayloadRequest};
use gufo_cache::disk::{
    CompatibilityDigest, DiskCatalog, DiskCatalogTokens, DiskComponent, DiskDescription,
    DiskEviction, DiskFileId, DiskManifest, DiskPayload, DiskReadPin, DiskStore, DiskTokenStorage,
    DiskWallClock,
};
use gufo_cache::prefix_index::{
    IndexEntryId, LiveFrontier, PrefixCandidate, PrefixIndex, PrefixLookup, PrefixQuery,
};
use gufo_cache::resources::CaptureBuffer;
use gufo_cache::retention::{
    CapturePlanRequest, RetentionEvent, RetentionEventSink, RetentionPolicy, RetentionPurpose,
    RetentionRequest, grid_limit, plan_captures,
};
use gufo_cache::streaming::{
    PersistenceDependency, PersistenceJob, PersistenceQueue, PersistenceQueueConfig,
    PersistenceQueueStats, PersistenceSource, StreamedStore, TransferTiming, Unpublished,
    minimum_staging_bytes,
};
use gufo_cache::{
    Adapter, BorrowedLocation, BorrowedRows, Checkpoint, CheckpointId, CheckpointPurpose,
    Completion, ComponentDescriptor, ComponentKind, ComponentPosition, ExecutionHistory,
    IdleSpillConfig, InputPrefix, LeasedSlot, Region, ResourceCategory, ResourceCharge,
    ResourceLedger, ResourceLimits, ResourceSnapshot, RestoreSource, Rows, Signal, SlotId,
    SlotLease, SpillMetrics, StopSource, StopToken, Stream, TransferResult, first_chunk_row,
};
use gufo_core::json::Value;
use gufo_core::text::{
    CancellationCheck, ComponentCacheResources, Error, HostMemorySample, PromptContext, Result,
    TextModelRunner, TextRunnerState, Token,
};
use gufo_mem::{StateAccount, StateLedger, StateReservation};
use sha2::{Digest, Sha256};

use crate::continuation_types::{ContinuationLookup, SnapshotEventReason, SnapshotPurpose};
use crate::frontier_text::{TrimEdges, frontier_text_end};
use crate::logging::{self, LogLevel};
use crate::pool::{TextRunnerDiskCacheOptions, TextRunnerRamCacheOptions};
use crate::publication_wait::PendingPublication;
use crate::selection_partitions::{Partition, SelectionPartitions};
use crate::text_lora::RequestLora;

type DynAdapter<R> = dyn Adapter<Slot = <R as TextModelRunner>::State>;
type CacheResult<T> = gufo_cache::Result<T>;
type CacheInput = gufo_cache::InputIdentity;

const SCHEMA: &str = "schema=component-cache-v1";

/// What a lease refuses when the shared state budget cannot cover a
/// request's tokens (`StateMemoryShort`).
const STATE_MEMORY_SHORT: &str = "shared session state exhausted";

/// The tokens a request claims on the session it lands on, drawn on its
/// reservation first (Gufo #715, [`ComponentTextCache::acquire_claiming`]).
pub struct StateClaim<'a> {
    pub tokens: usize,
    pub reservation: &'a mut StateReservation,
    /// The pin of the idle live frontier the reservation credited
    /// ([`ComponentTextCache::reserve_state`]): the acquire takes that slot
    /// and lets go of the pin (Gufo #1716).
    pub pinned_slot: &'a mut Option<SlotPin>,
}

/// State reserved ahead of choosing a session
/// ([`ComponentTextCache::reserve_state`], `StateClaim`): the incremental
/// ledger bytes, and the pin on the idle live frontier the prompt continues
/// when the reservation credited it.
#[derive(Debug)]
pub struct ReservedState {
    pub reservation: StateReservation,
    pub pinned_slot: Option<SlotPin>,
}

/// A pin on the idle live frontier a reserved request continues
/// (`SlotPin`, Gufo #1716): neither state reclaim nor another request's
/// acquire takes that slot until the request's acquire does, or the pin
/// drops with its ticket.
pub struct SlotPin {
    /// Gone with the cache: the pin then has nothing to release.
    state: Weak<Mutex<State>>,
    slot: usize,
}

impl SlotPin {
    /// Pins `slot`; under the state lock (`PinSlotLocked`).
    fn new(state: &Arc<Mutex<State>>, st: &mut State, slot: usize) -> Self {
        st.entries[slot].reserved = true;
        Self { state: Arc::downgrade(state), slot }
    }

    /// The acquire took the slot and cleared its mark under the state lock:
    /// the pin releases nothing more (`Disarm`).
    fn disarm(mut self) {
        self.state = Weak::new();
    }
}

impl std::fmt::Debug for SlotPin {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SlotPin").field("slot", &self.slot).finish_non_exhaustive()
    }
}

impl Drop for SlotPin {
    fn drop(&mut self) {
        if let Some(state) = self.state.upgrade()
            && let Some(entry) = lock(&state).entries.get_mut(self.slot)
        {
            entry.reserved = false;
        }
    }
}
const PERSISTENCE_DEPTH: usize = 8;
/// Backing that disk captures copy through when the RAM cache is off. It
/// equals the small explicit budget used before off existed, and it retains
/// nothing.
const DISK_ONLY_BACKING_BYTES: usize = 512 << 20;
/// How long a disk-only capture waits for queued writes to release that
/// backing. Each write releases it within seconds; this bounds a stall.
const STAGING_WAIT: std::time::Duration = std::time::Duration::from_secs(20);
/// A frontier this far beyond every checkpoint of its prompt is the only
/// copy of that work.
const UNCOVERED_TOKENS: usize = 4096;
/// The refusal of a generated-frontier capture without room for one more
/// capture after it (`FrontierHeadroomRefused`).
const FRONTIER_HEADROOM: &str = "frontier capture headroom";

/// Why a disk-only capture failed (`CaptureDurable`'s exceptions): refused
/// for lack of room at `site`, with the bytes that step asked for, zero when
/// it asked for none (`DurableCaptureRefused`), or any other failure.
#[derive(Debug)]
enum DurableError {
    Refused { site: &'static str, requested: usize },
    Failed(gufo_cache::Error),
}

impl From<gufo_cache::Error> for DurableError {
    fn from(error: gufo_cache::Error) -> Self {
        Self::Failed(error)
    }
}

/// Why a capture failed (`Capture`'s exceptions): refused for lack of room,
/// with the reason and site its `capture_refused` event logged
/// (`CaptureRefused`, whose message is the reason), or any other failure.
#[derive(Debug)]
enum CaptureError {
    Refused { reason: &'static str, site: &'static str },
    Failed(gufo_cache::Error),
}

impl From<gufo_cache::Error> for CaptureError {
    fn from(error: gufo_cache::Error) -> Self {
        Self::Failed(error)
    }
}

impl From<CaptureError> for Error {
    fn from(error: CaptureError) -> Self {
        match error {
            CaptureError::Refused { reason, .. } => Error::runtime(reason),
            CaptureError::Failed(error) => error.into(),
        }
    }
}

impl CaptureError {
    /// The reason and site of a refused frontier capture, appended to its
    /// event (`FrontierRefusal`).
    fn frontier_refusal(&self) -> String {
        match self {
            Self::Refused { reason, site } => format!("reason={reason} site={site}"),
            Self::Failed(error) => format!("reason={error}"),
        }
    }
}

/// RAM a checkpoint holds at any depth: each private state, plus at most a
/// window and the partial chunk before it for each window component
/// (`FixedCheckpointBytes`).
fn fixed_checkpoint_bytes(components: &[gufo_cache::ComponentDescriptor]) -> usize {
    let mut bytes = 0;
    for d in components {
        match d.kind {
            ComponentKind::PrivateState => bytes += d.state_bytes,
            ComponentKind::WindowRows => {
                bytes += (d.window_rows + d.rows_per_chunk - 1) as usize * d.row_bytes;
            }
            ComponentKind::AppendRows => {}
        }
    }
    bytes
}

/// A checkpoint larger than the RAM budget is captured for disk only, so an
/// explicit budget that cannot hold one of the whole context stops holding
/// a long conversation's checkpoints in RAM past `covered_tokens`
/// (`WarnBudgetBelowContext`). Rows grow with the conversation; private
/// states and windows are a fixed charge. `covered_tokens` is an upper
/// bound: it ignores the metadata the ledger already charges and assumes
/// one conversation, whatever `--sessions` is.
fn warn_budget_below_context(
    components: &[gufo_cache::ComponentDescriptor],
    context: usize,
    budget: usize,
) {
    let fixed = fixed_checkpoint_bytes(components);
    let per_token: usize = components
        .iter()
        .filter(|d| d.kind == ComponentKind::AppendRows)
        .map(|d| d.row_bytes)
        .sum();
    if per_token == 0 || context == 0 {
        return;
    }
    let covered = if budget > fixed { (budget - fixed) / per_token } else { 0 };
    if covered >= context {
        return;
    }
    logging::warn(
        "cache",
        &format!(
            "{SCHEMA} event=ram_budget_below_context option=--cache-ram-bytes \
             budget_bytes={budget} covered_tokens={covered} context_tokens={context} \
             bytes_per_token={per_token} needed_bytes={}",
            fixed + context * per_token
        ),
    );
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

fn elapsed_ms(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1e3
}

/// What one request's cache use reports (`ComponentCacheMetrics`,
/// `usage.gufo.component_cache`).
#[derive(Debug, Clone, PartialEq)]
pub struct ComponentCacheMetrics {
    pub reuse: &'static str,
    pub selection_reason: u32,
    pub deepest_live: usize,
    pub deepest_ram: usize,
    pub deepest_disk: usize,
    pub selected: usize,
    pub restored_bytes: usize,
    pub prefilled: usize,
    pub captures: usize,
    pub captured_bytes: usize,
    pub borrowed_capacity_bytes: usize,
    pub copied_payload_bytes: usize,
    /// Restored bytes that took no copy, and captured bytes that share
    /// their session's pages (part of `borrowed_capacity_bytes`; Gufo
    /// #1308).
    pub remapped_bytes: usize,
    pub shared_payload_bytes: usize,
    pub captured_checkpoint_ids: Vec<u64>,
    pub disk_queued_bytes: usize,
    pub disk_enqueue_ms: f64,
    pub ledger: ResourceSnapshot,
    pub persistence: Option<PersistenceQueueStats>,
    pub spill: SpillMetrics,
}

impl Default for ComponentCacheMetrics {
    fn default() -> Self {
        Self {
            reuse: "none",
            selection_reason: 0,
            deepest_live: 0,
            deepest_ram: 0,
            deepest_disk: 0,
            selected: 0,
            restored_bytes: 0,
            prefilled: 0,
            captures: 0,
            captured_bytes: 0,
            borrowed_capacity_bytes: 0,
            copied_payload_bytes: 0,
            remapped_bytes: 0,
            shared_payload_bytes: 0,
            captured_checkpoint_ids: Vec::new(),
            disk_queued_bytes: 0,
            disk_enqueue_ms: 0.0,
            ledger: ResourceSnapshot::default(),
            persistence: None,
            spill: SpillMetrics::default(),
        }
    }
}

/// `usage.gufo.component_cache` (`ComponentCacheJson`).
pub fn component_cache_json(value: &ComponentCacheMetrics) -> Value {
    let mut result = Value::object()
        .with("schema", "component-cache-v1")
        .with("reuse", value.reuse)
        .with("selection_reason", value.selection_reason as usize)
        .with("deepest_live_tokens", value.deepest_live)
        .with("deepest_ram_tokens", value.deepest_ram)
        .with("deepest_disk_tokens", value.deepest_disk)
        .with("selected_tokens", value.selected)
        .with("restored_bytes", value.restored_bytes)
        .with("remapped_bytes", value.remapped_bytes)
        .with("prefilled_tokens", value.prefilled)
        .with("captures", value.captures)
        .with("captured_capacity_bytes", value.captured_bytes)
        .with("borrowed_capacity_bytes", value.borrowed_capacity_bytes)
        .with("copied_payload_bytes", value.copied_payload_bytes)
        .with("shared_payload_bytes", value.shared_payload_bytes);
    let mut checkpoints = Value::array();
    for id in &value.captured_checkpoint_ids {
        checkpoints.push(*id);
    }
    result.set("captured_checkpoint_ids", checkpoints);
    let spill = Value::object()
        .with("idle_bytes", value.spill.idle_bytes)
        .with("foreground_bytes", value.spill.foreground_bytes)
        .with("idle_copy_ms", value.spill.idle_copy_ns as f64 / 1e6)
        .with("foreground_copy_ms", value.spill.foreground_copy_ns as f64 / 1e6)
        .with("stream_wait_ms", value.spill.stream_wait_ns as f64 / 1e6)
        .with("residual_wait_ms", value.spill.residual_wait_ns as f64 / 1e6)
        .with("reassignments", value.spill.reassignments)
        .with("idle_failures", value.spill.idle_failures);
    result.set("global_spill", spill);
    // Contemporaneous global gauges, not request-local attribution.
    let ledger = &value.ledger;
    result.set("global_ledger_bytes", ledger.total_bytes);
    result.set("global_ram_bytes", ledger.ram_bytes);
    result.set("global_peak_ledger_bytes", ledger.peak_total_bytes);
    result.set("global_peak_ram_bytes", ledger.peak_ram_bytes);
    result.set("global_persistence_pinned_bytes", ledger.persistence_pinned_bytes);
    result.set("global_peak_persistence_pinned_bytes", ledger.peak_persistence_pinned_bytes);
    const NAMES: [&str; 7] = [
        "backing_free",
        "backing_assigned",
        "backing_materialized",
        "private_state",
        "private_tail",
        "metadata",
        "transfer_staging",
    ];
    let mut categories = Value::object();
    for (i, name) in NAMES.iter().enumerate() {
        categories.set(
            name,
            Value::object()
                .with("bytes", ledger.bytes[i])
                .with("reserved_bytes", ledger.reserved_bytes[i])
                .with("peak_bytes", ledger.peak_bytes[i]),
        );
    }
    result.set("global_categories", categories);
    if let Some(stats) = &value.persistence {
        // Queue capacities sum source ownership per job; the ledger above
        // counts shared physical allocations once.
        let queue = Value::object()
            .with("accepted_jobs", stats.accepted)
            .with("coalesced_jobs", stats.coalesced)
            .with("superseded_jobs", stats.superseded)
            .with("skipped_jobs", stats.skipped)
            .with("published_jobs", stats.completed)
            .with("failed_jobs", stats.failed)
            .with("pending_jobs", stats.pending)
            .with("peak_pending_jobs", stats.peak_pending)
            .with("pinned_source_capacity_bytes", stats.pinned_bytes)
            .with("peak_pinned_source_capacity_bytes", stats.peak_pinned_bytes)
            .with("transferred_bytes", stats.timing.bytes)
            .with("yield_ms", stats.timing.yield_ns as f64 / 1e6)
            .with("filesystem_ms", stats.timing.filesystem_ns as f64 / 1e6)
            .with("fsync_ms", stats.timing.fsync_ns as f64 / 1e6)
            .with("checksum_ms", stats.timing.checksum_ns as f64 / 1e6);
        result.set("global_persistence", queue);
    }
    result
}

/// A captured checkpoint on its way to retention (`ComponentSnapshot`): a
/// resident checkpoint or a disk-only capture.
pub struct ComponentSnapshot {
    pub(crate) checkpoint: Option<Arc<Checkpoint>>,
    pub(crate) durable: Option<Arc<DurableCapture>>,
    pub(crate) bytes: usize,
}

impl ComponentSnapshot {
    pub fn payload_bytes(&self) -> usize {
        self.bytes
    }

    /// The resident checkpoint's ID, or the disk-only capture's.
    pub fn checkpoint_id(&self) -> Option<u64> {
        self.checkpoint
            .as_ref()
            .map(|checkpoint| checkpoint.id().0)
            .or_else(|| self.durable.as_ref().map(|durable| durable.manifest.checkpoint.0))
    }
}

/// Keeps published chunks on disk for the captures that inherit them
/// (`ChunkCoverage`, Gufo #1549): pins on published checkpoints, and the
/// coverage of a still-queued capture they inherit from.
struct ChunkCoverage {
    /// Changed under the state lock.
    hold: Mutex<CoverageHold>,
    /// Every shared chunk the capture owning this coverage hands to its
    /// descendants (its sources' and dependencies'), sorted by file; fixed
    /// before the capture is queued. When the queue moves those sources to
    /// another write, that write's publication pins itself here.
    provides: Vec<PersistenceDependency>,
}

#[derive(Default)]
struct CoverageHold {
    pins: Vec<DiskReadPin>,
    pending: Option<Arc<ChunkCoverage>>,
}

impl ChunkCoverage {
    fn new(hold: CoverageHold, provides: Vec<PersistenceDependency>) -> Arc<Self> {
        Arc::new(Self { hold: Mutex::new(hold), provides })
    }

    fn provides_lost(&self) -> bool {
        self.provides.iter().any(PersistenceDependency::lost)
    }
}

/// What keeps a capture's chunks on disk (Gufo #1549): `inherits` keeps the
/// chunks it inherits, a pin on its published ancestor or the queued
/// capture's coverage it inherits from; `coverage` covers its own chunks for
/// its descendants, through `inherits` until it publishes, then with a pin
/// on itself alone. Its completion lets go of both, so a capture held on
/// for RAM pins nothing it does not inherit. Changed under the state lock.
#[derive(Default)]
struct CaptureCover {
    inherits: Option<Arc<ChunkCoverage>>,
    coverage: Option<Arc<ChunkCoverage>>,
}

/// A capture written to disk without a RAM checkpoint: its manifest and the
/// sources the persistence job takes.
pub(crate) struct DurableCapture {
    _metadata: ResourceCharge,
    branch: Option<Arc<u8>>,
    cover: Mutex<CaptureCover>,
    /// Shared chunks inherited from a still-queued capture's write.
    dependencies: Vec<PersistenceDependency>,
    /// [`Shared::discard_unused_frontier_writes`] chose this write: no
    /// capture inherits from it any more. Changed under the state lock.
    discarding: AtomicBool,
    manifest: DiskManifest,
    sources: Mutex<Vec<PersistenceSource>>,
    /// When the queue took the write, in submission order
    /// ([`State::queued_sequence`]); 0 before. Changed and read under the
    /// state lock.
    queued: AtomicU64,
}

impl DurableCapture {
    /// Lets go of what keeps chunks on disk for it; under the state lock.
    fn let_go(&self) {
        let released = std::mem::take(&mut *lock(&self.cover));
        drop(released);
    }

    /// Its coverage while a descendant holds it too (Gufo's
    /// `use_count() > 1`; the returned clone counts one more).
    fn shared_coverage(&self) -> Option<Arc<ChunkCoverage>> {
        lock(&self.cover).coverage.clone().filter(|coverage| Arc::strong_count(coverage) > 2)
    }
}

/// The identity of the prompt's inputs (`Inputs`).
fn inputs<C: PromptContext + ?Sized>(count: usize, context: Option<&C>) -> Result<CacheInput> {
    let Some(context) = context else {
        return Ok(CacheInput::plain(count as Rows, Vec::new()));
    };
    let prefixes = context
        .cache_prefixes()
        .iter()
        .map(|prefix| InputPrefix {
            token_count: prefix.token_count as Rows,
            identity: prefix.identity.clone(),
        })
        .collect();
    Ok(CacheInput::new(count as Rows, context.cache_identity().to_vec(), prefixes)?)
}

/// The identity of a request's inputs (`Inputs(count, lora.Inputs(context))`):
/// an adapted request's selection inputs, else its context's.
fn request_inputs<C: PromptContext + ?Sized>(
    count: usize,
    context: Option<&C>,
    lora: &RequestLora,
) -> Result<CacheInput> {
    match lora.inputs() {
        Some(adapted) => inputs(count, Some(adapted)),
        None => inputs(count, context),
    }
}

/// The input identity of the first `boundary` tokens (`At`); boundaries past
/// the prompt keep its complete identity.
fn at(input: &CacheInput, boundary: usize) -> gufo_cache::Identity {
    input.at((boundary as Rows).min(input.token_count())).map(<[u8]>::to_vec).unwrap_or_default()
}

fn payload_bytes(manifest: &DiskManifest) -> usize {
    manifest
        .components
        .iter()
        .map(|c| {
            c.chunks.iter().map(|p| p.bytes).sum::<u64>()
                + c.tail.map_or(0, |p| p.bytes)
                + c.private_state.map_or(0, |p| p.bytes)
        })
        .sum::<u64>() as usize
}

/// How long a restore of `bytes` stops the thread that runs it: RAM
/// restores copy ~55 GB/s, disk restores read ~13 GB/s from the page cache
/// (Flash-Next and Qwen 27B, November 2026, Gufo's measurement).
fn restore_estimate(bytes: usize, disk: bool) -> std::time::Duration {
    std::time::Duration::from_micros((bytes / if disk { 13_000 } else { 55_000 }) as u64)
}

/// Runs a restore's copies ([`gufo_cache::streaming::RestoreCopyRunner`]),
/// told how long they would stop the calling thread. It may run them on
/// another thread and do other work meanwhile, but returns only once they
/// have, with their result.
pub type RestoreRunner<'a> = &'a mut dyn FnMut(
    std::time::Duration,
    &mut (dyn FnMut() -> CacheResult<()> + Send),
) -> CacheResult<()>;

/// Reads every file of disk checkpoint `id` into the page cache with
/// [`gufo_cache::streaming::DISK_READS_IN_FLIGHT`] readers, then sets `done`
/// (the worker of [`ComponentTextCache::warm_disk`]).
fn warm_checkpoint(
    disk: &DiskStore,
    id: CheckpointId,
    boundary: Rows,
    stop: &StopToken,
    done: &AtomicBool,
) {
    let start = Instant::now();
    let read = AtomicU64::new(0);
    if let Ok(Some(snapshot)) = disk.open_snapshot(id) {
        let mut files = Vec::new();
        for c in &snapshot.manifest().components {
            files.extend(c.chunks.iter().map(|payload| (false, payload)));
            files.extend(c.tail.iter().map(|payload| (true, payload)));
            files.extend(c.private_state.iter().map(|payload| (true, payload)));
        }
        let next = AtomicUsize::new(0);
        let readers = gufo_cache::streaming::DISK_READS_IN_FLIGHT.min(files.len());
        std::thread::scope(|scope| {
            for _ in 0..readers {
                scope.spawn(|| {
                    let mut buffer = vec![0; gufo_cache::streaming::DISK_STAGING_PIECE_BYTES];
                    while !stop.stop_requested() {
                        let Some(&(private_file, payload)) =
                            files.get(next.fetch_add(1, Ordering::Relaxed))
                        else {
                            break;
                        };
                        // A hint only; the restore validates every file it
                        // reads.
                        if let Ok(bytes) =
                            disk.warm_payload(&snapshot, private_file, payload, &mut buffer, stop)
                        {
                            read.fetch_add(bytes, Ordering::Relaxed);
                        }
                    }
                });
            }
        });
    }
    logging::info(
        "cache",
        &format!(
            "{SCHEMA} event=disk_warm tokens={boundary} bytes={} ms={:.6}",
            read.load(Ordering::Relaxed),
            elapsed_ms(start)
        ),
    );
    done.store(true, Ordering::Release);
}

/// Disk eviction for admission or for the metadata allowance decides which
/// conversations survive a restart; names every retired entry so retention
/// losses can be traced.
fn log_disk_eviction(eviction: Option<&DiskEviction>, reason: &str) -> bool {
    let Some(eviction) = eviction else {
        return false;
    };
    let manifest = eviction.description.manifest();
    logging::info(
        "cache",
        &format!(
            "{SCHEMA} event=disk_entry_evicted reason={reason} tokens={} checkpoint_id={} \
             purpose={} superseded={} reused={} payload_bytes={}",
            eviction.description.token_count(),
            manifest.checkpoint.0,
            manifest.purpose as u32,
            u8::from(eviction.superseded),
            u8::from(eviction.reused),
            payload_bytes(manifest)
        ),
    );
    true
}

/// The terms behind a claimed host ceiling (the last ceiling sample), with
/// the sample's own ceiling when the claim differs: a runner clamped or
/// raised it, or a later call sampled again (`CeilingTermsText`, Gufo
/// #2066).
fn ceiling_terms_text(claimed: Option<usize>) -> String {
    let (Some(claimed), Some(sample)) = (claimed, gufo_core::text::last_snapshot_ceiling_sample())
    else {
        return String::new();
    };
    let mut text = format!(" {}", sample.describe_ceiling_terms());
    let own = sample.snapshot_ceiling_bytes();
    if own != claimed as u64 {
        text += &format!(" sample_ceiling_bytes={own}");
    }
    text
}

/// What a [`DiskMetadataTesting`] calls with a new cache's disk store.
pub type RecoveredDiskHook = Box<dyn Fn(&Arc<DiskStore>)>;

/// What a live [`DiskMetadataTesting`] installs on its thread.
struct DiskMetadataOverride {
    allowance_bytes: usize,
    recovered: Option<RecoveredDiskHook>,
}

thread_local! {
    static DISK_METADATA_TESTING: RefCell<Option<Rc<DiskMetadataOverride>>> =
        const { RefCell::new(None) };
}

/// Tests only (Gufo #1471). While one is alive, caches constructed on its
/// thread use `allowance_bytes` in place of
/// [`gufo_cache::disk::disk_metadata_allowance`] and pass their disk store
/// to `recovered` before fitting recovered checkpoints to it.
pub struct DiskMetadataTesting {
    previous: Option<Rc<DiskMetadataOverride>>,
}

impl DiskMetadataTesting {
    pub fn new(allowance_bytes: usize, recovered: Option<RecoveredDiskHook>) -> Self {
        let installed = Rc::new(DiskMetadataOverride { allowance_bytes, recovered });
        let previous = DISK_METADATA_TESTING.with(|testing| testing.replace(Some(installed)));
        Self { previous }
    }
}

impl Drop for DiskMetadataTesting {
    fn drop(&mut self) {
        let previous = self.previous.take();
        let _ = DISK_METADATA_TESTING.try_with(|testing| testing.replace(previous));
    }
}

thread_local! {
    /// The clock a live [`DiskClockTesting`] installs on its thread.
    static DISK_CLOCK_TESTING: RefCell<Option<DiskWallClock>> = const { RefCell::new(None) };
}

/// Tests only (Gufo #2061). While one is alive, caches constructed on its
/// thread stamp and age disk checkpoints with `clock` in place of the
/// system clock. The cache keeps a copy; what it captures must outlive the
/// cache.
pub struct DiskClockTesting {
    previous: Option<DiskWallClock>,
    /// Restored on the thread that installed it.
    _thread: std::marker::PhantomData<Rc<()>>,
}

impl DiskClockTesting {
    pub fn new(clock: DiskWallClock) -> Self {
        let previous = DISK_CLOCK_TESTING.with(|testing| testing.replace(Some(clock)));
        Self { previous, _thread: std::marker::PhantomData }
    }
}

impl Drop for DiskClockTesting {
    fn drop(&mut self) {
        let previous = self.previous.take();
        let _ = DISK_CLOCK_TESTING.try_with(|testing| testing.replace(previous));
    }
}

/// Retires the disk checkpoints whose last store or restore is older than
/// `max_age`, logging each and the pass (`RetireAgedDisk`, Gufo #2061).
fn retire_aged_disk(
    catalog: &mut DiskCatalog,
    index: &mut PrefixIndex,
    max_age: Duration,
) -> Result<usize> {
    let retired = catalog.retire_unused_for(max_age, index, &mut |eviction| {
        log_disk_eviction(Some(eviction), "max_age");
        Ok(())
    })?;
    if retired != 0 {
        logging::info(
            "cache",
            &format!(
                "{SCHEMA} event=disk_evicted reason=max_age entries={retired} max_age_s={}",
                max_age.as_secs()
            ),
        );
    }
    Ok(retired)
}

thread_local! {
    /// The cap a live [`WriteWaitTesting`] installs on its thread.
    static WRITE_WAIT_TESTING: Cell<Option<Duration>> = const { Cell::new(None) };
    /// The limit a live [`PersistenceYieldTesting`] installs on its thread.
    static PERSISTENCE_YIELD_TESTING: Cell<Option<Duration>> = const { Cell::new(None) };
    /// The checkpoint [`Shared::discard_retired_writes`] is discarding on
    /// this thread: its completion runs inside `discard_pending`, here, only
    /// when it was discarded.
    static DISCARDING_CHECKPOINT: Cell<u64> = const { Cell::new(0) };
}

/// Tests only (Gufo #1482). While one is alive, caches constructed on its
/// thread wait at most `other_cap` for another conversation's disk writes
/// that read the slot an acquire takes, in place of
/// [`OTHER_WRITE_WAIT_CAP`]: a test write may take longer than that on a
/// loaded host.
pub struct WriteWaitTesting {
    previous: Option<Duration>,
    /// Restored on the thread that installed it.
    _thread: std::marker::PhantomData<Rc<()>>,
}

impl WriteWaitTesting {
    pub fn new(other_cap: Duration) -> Self {
        let previous = WRITE_WAIT_TESTING.with(|testing| testing.replace(Some(other_cap)));
        Self { previous, _thread: std::marker::PhantomData }
    }
}

impl Drop for WriteWaitTesting {
    fn drop(&mut self) {
        let _ = WRITE_WAIT_TESTING.try_with(|testing| testing.set(self.previous));
    }
}

/// Tests only. While one is alive, caches constructed on its thread let
/// their disk writer yield to busy sessions for up to `limit` in place of
/// [`gufo_cache::streaming::PERSISTENCE_YIELD_LIMIT`]: beyond a test's
/// patience, only a session's end can start a yielding write.
pub struct PersistenceYieldTesting {
    previous: Option<Duration>,
    /// Restored on the thread that installed it.
    _thread: std::marker::PhantomData<Rc<()>>,
}

impl PersistenceYieldTesting {
    pub fn new(limit: Duration) -> Self {
        let previous = PERSISTENCE_YIELD_TESTING.with(|testing| testing.replace(Some(limit)));
        Self { previous, _thread: std::marker::PhantomData }
    }
}

impl Drop for PersistenceYieldTesting {
    fn drop(&mut self) {
        let _ = PERSISTENCE_YIELD_TESTING.try_with(|testing| testing.set(self.previous));
    }
}

/// Marks the checkpoint [`Shared::discard_retired_writes`] discards on this
/// thread until dropped.
struct Discarding;

impl Discarding {
    fn new(id: CheckpointId) -> Self {
        DISCARDING_CHECKPOINT.with(|discarding| discarding.set(id.0));
        Self
    }
}

impl Drop for Discarding {
    fn drop(&mut self) {
        let _ = DISCARDING_CHECKPOINT.try_with(|discarding| discarding.set(0));
    }
}

/// A published checkpoint that is still resident restores from RAM, so its
/// candidate carries no disk description; its availability still marks
/// every component durable.
fn published(candidate: &PrefixCandidate) -> bool {
    if candidate.durable.is_some() {
        return true;
    }
    candidate.availability.as_ref().is_some_and(|availability| {
        !availability.components.is_empty() && availability.components.iter().all(|c| c.durable)
    })
}

/// Only prompt checkpoints space later disk writes on the same prefix
/// (`Spaced`).
fn spaced(purpose: CheckpointPurpose) -> bool {
    purpose == CheckpointPurpose::Prompt
}

/// Generated, learned and grid checkpoints do not consume the disk spacing
/// allowance of the prompt boundaries (`SpacedCheckpoint`).
fn spaced_checkpoint(candidate: &PrefixCandidate) -> bool {
    candidate.checkpoint.as_ref().is_none_or(|c| spaced(c.purpose()))
        && candidate.durable.as_ref().is_none_or(|d| spaced(d.manifest().purpose))
}

/// Generated and learned captures never set the spacing of a later prompt
/// capture.
fn spacing_source(purpose: CheckpointPurpose) -> bool {
    !matches!(purpose, CheckpointPurpose::Generated | CheckpointPurpose::Learned)
}

fn same_branch(a: &Option<Arc<u8>>, b: &Option<Arc<u8>>) -> bool {
    match (a, b) {
        (Some(a), Some(b)) => Arc::ptr_eq(a, b),
        (None, None) => true,
        _ => false,
    }
}

fn check(mut completion: Completion) -> CacheResult<()> {
    if completion.wait() != TransferResult::Succeeded {
        return Err(gufo_cache::Error::Runtime("component cache transfer failed".into()));
    }
    Ok(())
}

/// Transfers of one capture or restore, at most `capacity` in flight
/// (`TransferBatch`). Jobs keep their streams and completions together; on
/// any error, dropping the batch drains every remaining transfer.
struct TransferBatch {
    jobs: Vec<(Completion, Box<dyn Stream>)>,
    capacity: usize,
}

impl TransferBatch {
    fn new(capacity: usize) -> CacheResult<Self> {
        if capacity == 0 || capacity > 16 {
            return Err(gufo_cache::Error::InvalidArgument("invalid cache transfer batch size"));
        }
        Ok(Self { jobs: Vec::with_capacity(capacity), capacity })
    }

    /// `acquire` returns `None` while the shared pool is exhausted: this
    /// batch settles its own leases before retrying, so a wide batch never
    /// fails a transfer a narrower one would have completed.
    fn add(
        &mut self,
        acquire: &dyn Fn() -> Option<Box<dyn Stream>>,
        submit: impl FnOnce(&mut dyn Stream) -> CacheResult<Completion>,
    ) -> CacheResult<()> {
        if self.jobs.len() == self.capacity {
            self.finish()?;
        }
        let mut stream = acquire();
        if stream.is_none() && !self.jobs.is_empty() {
            self.finish()?;
            stream = acquire();
        }
        let mut stream = stream
            .ok_or(gufo_cache::Error::Runtime("component cache transfer pool exhausted".into()))?;
        let completion = submit(stream.as_mut())?;
        self.jobs.push((completion, stream));
        Ok(())
    }

    fn finish(&mut self) -> CacheResult<()> {
        for (completion, stream) in self.jobs.drain(..) {
            check(completion)?;
            drop(stream);
        }
        Ok(())
    }
}

/// Retention events as `schema=component-cache-v1 event=retention` lines.
struct Events;

impl RetentionEventSink for Events {
    fn emit(&self, e: &RetentionEvent) {
        logging::info(
            "cache",
            &format!(
                "{SCHEMA} event=retention action={} reason={} tokens={} purpose={} rank={} \
                 unique_bytes_freed={} ledger_bytes={}",
                e.action as u8,
                e.reason as u8,
                e.boundary,
                e.purpose as u8,
                e.rank,
                e.unique_bytes_freed,
                e.ledger_bytes
            ),
        );
    }
}

/// Why a load with the RAM cache on is refused when the sessions leave the
/// cache nothing above the host reserve (`HostReserveMessage`).
fn host_reserve_message(sessions: usize, requested: usize, available: usize) -> String {
    const MIB: usize = 1 << 20;
    format!(
        "{sessions} {} {} MiB for the RAM cache above the {} MiB host reserve{}. Use fewer \
         --sessions, a smaller --context, a smaller --cache-ram-reserve-bytes, or \
         --cache-ram-bytes off to serve without RAM checkpoints",
        if sessions == 1 { "session leaves" } else { "sessions leave" },
        available / MIB,
        gufo_mem::host_reserve_bytes() / MIB as u64,
        if requested == 0 {
            String::new()
        } else {
            format!(" ({} MiB requested)", requested / MIB)
        }
    )
}

/// `SnapshotEventReason` as Gufo numbers it in `snapshot_skipped` lines.
fn reason_number(reason: SnapshotEventReason) -> u32 {
    reason as u32
}

fn retention_purpose(purpose: SnapshotPurpose) -> RetentionPurpose {
    match purpose {
        SnapshotPurpose::Retry => RetentionPurpose::Retry,
        SnapshotPurpose::History => RetentionPurpose::History,
        SnapshotPurpose::BranchPoint => RetentionPurpose::BranchPoint,
        SnapshotPurpose::Continuation => RetentionPurpose::Continuation,
    }
}

/// Per-slot cache state under the cache's mutex (`Impl::Entry`). While a
/// lease holds the slot (`busy`), the lease owns its execution history.
#[derive(Default)]
struct Entry {
    live: Option<IndexEntryId>,
    history: Option<ExecutionHistory>,
    /// Identity of uninterrupted native execution; token equality alone
    /// does not establish that a durable chunk belongs to this execution.
    branch: Option<Arc<u8>>,
    durable: Option<Arc<DiskDescription>>,
    /// The live frontier's prompt, to tell whether a checkpoint covers it.
    live_tokens: Vec<Token>,
    live_input: gufo_cache::Identity,
    /// The adapter selection its latest lease ran; `None` for stock.
    adapted: Option<Arc<Partition>>,
    /// Edges of replies within `live_tokens`, where a chat template trims
    /// whitespace from message content: where a reply begins, and where it
    /// ends or its final token begins. Kept across live continuations.
    reply_starts: Vec<usize>,
    reply_ends: Vec<usize>,
    /// Acquisition order; cold assignment replaces the oldest frontier.
    used: u64,
    busy: bool,
    /// Pinned by [`ComponentTextCache::reserve_state`] for a request about
    /// to continue this slot's live frontier, until its acquire takes the
    /// slot or its ticket drops ([`SlotPin`]).
    reserved: bool,
    /// A generated-frontier capture of this slot runs after its commit;
    /// admission waits for it (`frontier_ready`).
    frontier_active: bool,
    frontier_worker: Option<std::thread::JoinHandle<()>>,
    /// Disk writes that read this session's rows in place (`observe`): the
    /// tokens each covers, when it was captured and its checkpoint. Until a
    /// write finishes, state reclaim keeps those rows mapped and drops the
    /// frontier last, and a cold acquire may wait for it
    /// ([`Shared::awaited_writes`]).
    observed: Vec<ObservedWrite>,
    /// Consecutive waits for this slot's disk writes that ran out, and how
    /// many more acquires of this slot that would wait skip it because of
    /// them ([`Shared::await_writes`]). Per slot, whichever conversation
    /// wrote: see [`WRITE_WAIT_BACKOFF_STEPS`].
    write_wait_timeouts: u32,
    write_wait_skips: u32,
    /// An acquire waits for this slot's disk writes
    /// ([`Shared::await_writes`]): `busy` for it alone, so the writer does
    /// not yield to it.
    write_waiting: bool,
}

/// A disk write reading a session's rows in place.
struct ObservedWrite {
    rows: std::sync::Weak<BorrowedRows>,
    tokens: usize,
    captured: Instant,
    checkpoint: CheckpointId,
}

/// A cold acquire waits at most this long for disk writes that read the
/// slot it takes and save its own prompt's prefill
/// ([`Shared::awaited_writes`]). Admission waits meanwhile.
const WRITE_WAIT_CAP: Duration = Duration::from_secs(5);

/// The cap for another conversation's writes, which the request switching
/// branches pays for without using. As of November 2026, Flash-Next
/// branch-switch replays (Gufo #1481) published a 2.1 GB side-branch write
/// about 0.9 s into such a wait, which kept a 34 s branch; the next one,
/// 585 tokens deeper, took 2 s more to save 0.375 s. A 2.8 GB write already
/// writing at about 0.4 GB/s published 2 s in, and the 5 s cap timed out on
/// the two queued behind it (Gufo #1482).
const OTHER_WRITE_WAIT_CAP: Duration = Duration::from_millis(1500);

/// After this many consecutive timeouts a slot's acquires wait at most once
/// in `2^WRITE_WAIT_BACKOFF_STEPS` ([`Shared::await_writes`]): at most 5 s
/// per 16 turns for a write that cannot finish in time. The count is per
/// slot, not per conversation, since it bounds how long admission stalls on
/// that slot's writes: one conversation's timeout also skips the next wait
/// for another's write on that slot, and a published wait for either
/// resets it. A lineage is no conversation key here: a turn whose write
/// never published and that prefills cold starts a new one, so keying by it
/// would lose the bound for exactly the writes that cannot finish. The
/// timed-out write's prefix identity survives that, but admission stalls
/// per slot whichever conversation's write it waits for.
const WRITE_WAIT_BACKOFF_STEPS: u32 = 4;

/// A disk write that a cold acquire of a slot would retire and that is
/// worth waiting for (`WriteCandidate`): its checkpoint, the tokens it
/// covers, whether it is a prefix of the prompt (`own`), its in-place
/// component writes, and the prefill its publication saves beyond restoring
/// it from disk.
#[derive(Clone, Copy, Debug)]
struct WriteCandidate {
    id: CheckpointId,
    tokens: usize,
    own: bool,
    writes: usize,
    saved: f64,
}

/// The candidate that saves the most, the first of equals
/// (`std::ranges::max_element`).
fn deepest_saving(candidates: &[WriteCandidate]) -> Option<&WriteCandidate> {
    candidates.iter().fold(None, |best, candidate| match best {
        Some(best) if best.saved >= candidate.saved => Some(best),
        _ => Some(candidate),
    })
}

/// Whole milliseconds, rounded up, of `seconds`.
fn ceil_millis(seconds: f64) -> Duration {
    Duration::from_millis((1000.0 * seconds).ceil() as u64)
}

/// The writes an acquire waits for ([`Shared::awaited_writes`]): their
/// checkpoints and in-place component writes, the deepest-saving one's
/// tokens and `own`, how long to wait at most, and the acquire's query, to
/// recheck what each saves as writes settle ([`Shared::await_writes`]).
struct WriteWait<'q> {
    ids: Vec<CheckpointId>,
    writes: usize,
    tokens: usize,
    own: bool,
    limit: Duration,
    query: PrefixQuery<'q>,
    waited: u64,
}

/// What a wait for disk writes has decided so far
/// ([`Shared::await_writes`]): its deadline, the awaited writes still
/// pending at the last recheck, and whether none of them was worth it any
/// more.
struct WaitProgress {
    deadline: Instant,
    left: usize,
    needless: bool,
}

/// Disk writes still reading an entry's rows in place
/// ([`Entry::observed_writes`]): the deepest one's tokens and when the
/// oldest was captured.
#[derive(Clone, Copy, Debug, Default)]
struct PendingWrites {
    tokens: usize,
    since: Option<Instant>,
}

impl Entry {
    /// Disk writes still reading this entry's rows in place; forgets
    /// finished and retired ones (`ObservedWrites`). Under the cache's lock.
    fn observed_writes(&mut self) -> PendingWrites {
        let mut writes = PendingWrites::default();
        self.observed.retain(|write| {
            if !write.rows.upgrade().is_some_and(|rows| rows.is_valid()) {
                return false;
            }
            writes.tokens = writes.tokens.max(write.tokens);
            writes.since =
                Some(writes.since.map_or(write.captured, |since| since.min(write.captured)));
            true
        });
        writes
    }
}

/// Where cold assignment takes a slot from, lowest first (`ColdRank`): a
/// frontier far beyond every checkpoint of its prompt last (it is the only
/// copy of that work), then incomplete preservation, a live frontier, a deep
/// one, and the most recently used.
type ColdRank = (bool, bool, bool, bool, u64);

/// Everything the cache's mutex protects.
struct State {
    retention: RetentionPolicy,
    catalog: Option<DiskCatalog>,
    entries: Vec<Entry>,
    clock: u64,
    /// Queue ownership plus transient submissions before superseded
    /// callbacks release their serving handles.
    pending: Vec<Option<Arc<Checkpoint>>>,
    pending_durable: Vec<Option<Arc<DurableCapture>>>,
    /// Candidates of in-flight RAM restores. Their restores pin the pages,
    /// so evicting them frees nothing, and the restored session needs their
    /// records (Gufo #1432). Sheds leave them alone.
    restoring: Vec<CheckpointId>,
    /// Counts [`ComponentTextCache::wake_write_waits`] calls, so a wait for
    /// disk writes sees a wake that came before it slept.
    write_wakes: u64,
    /// Numbers [`DurableCapture::queued`] as `try_submit` accepts each
    /// capture.
    queued_sequence: u64,
    /// Coverage of superseded captures whose shared sources the queue moved
    /// to another write, while descendants hold it: that write pins itself
    /// there when it publishes (Gufo #1549).
    handed_over: Vec<Weak<ChunkCoverage>>,
    /// Adapter selections' partitions (Gufo #1536); stock needs none.
    selections: Option<SelectionPartitions>,
}

/// At most one pressure demotion may hold its payload beyond logical
/// removal; a full queue or this occupied slot drops further victims at
/// once. Retention fills it under the state lock (lock order: state, then
/// this).
#[derive(Default)]
struct DemotionSlot {
    checkpoint: Option<Arc<Checkpoint>>,
    id: CheckpointId,
}

/// What [`Shared::reclaim_for`] did for a capture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Reclaim {
    /// It removed a record.
    Freed,
    /// Nothing the request may evict is left.
    Nothing,
    /// Every pending-write slot is taken, so it evicted nothing for a disk
    /// write.
    PendingFull,
}

/// A disk checkpoint read into the page cache ahead of its restore
/// ([`ComponentTextCache::warm_disk`]); stopped and joined on teardown.
struct Warmup {
    id: CheckpointId,
    bytes: u64,
    done: Arc<AtomicBool>,
    stop: StopSource,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Drop for Warmup {
    fn drop(&mut self) {
        self.stop.request_stop();
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

/// The candidates one lookup put on [`State::restoring`], removed when its
/// restore loop ends. Other sessions' restores may hold the same ids, so
/// each removes one entry per id.
struct Restoring<'a> {
    state: &'a Mutex<State>,
    ids: Vec<CheckpointId>,
}

impl Drop for Restoring<'_> {
    fn drop(&mut self) {
        if self.ids.is_empty() {
            return;
        }
        let mut state = lock(self.state);
        for id in &self.ids {
            if let Some(at) = state.restoring.iter().position(|r| r == id) {
                state.restoring.swap_remove(at);
            }
        }
    }
}

impl State {
    fn index(&self) -> &PrefixIndex {
        self.retention.index()
    }

    fn idle(&self) -> bool {
        self.entries.iter().all(|entry| !entry.busy)
    }

    /// Whether the disk writer need not yield: no session is busy but for
    /// an acquire waiting for its writes ([`Shared::await_writes`]).
    fn writer_idle(&self) -> bool {
        self.entries.iter().all(|entry| !entry.busy || entry.write_waiting)
    }

    /// Stock's tree `model` for the model's `digest`, or a registered
    /// selection's tree; `None` for any other digest (`IdentityOf`).
    fn identity_of<'a>(
        &'a self,
        model: &'a gufo_cache::Identity,
        digest: &CompatibilityDigest,
        compatibility: &CompatibilityDigest,
    ) -> Option<&'a gufo_cache::Identity> {
        if compatibility == digest {
            return Some(model);
        }
        self.selections.as_ref()?.find(compatibility).map(|partition| &partition.identity)
    }

    /// A selection digest's partition beside the `model` identity's tree,
    /// registered if new (`Register`): an acquire's, or a recovered or
    /// published checkpoint's ([`State::join`]), even if pruned while it was
    /// queued.
    fn register(
        &mut self,
        model: &gufo_cache::Identity,
        components: &[ComponentDescriptor],
        compatibility: &CompatibilityDigest,
    ) -> CacheResult<Arc<Partition>> {
        let selections = match self.selections.take() {
            Some(selections) => selections,
            None => SelectionPartitions::new(self.retention.index().ledger())?,
        };
        let selections = self.selections.insert(selections);
        selections.register(compatibility, model, self.retention.index_mut(), components)
    }

    /// The tree a recovered or published checkpoint's digest names
    /// (`Join`): the model's for its `digest`, a selection's partition,
    /// registered again if pruned, or `None` for another model's.
    fn join(
        &mut self,
        model: &gufo_cache::Identity,
        digest: &CompatibilityDigest,
        components: &[ComponentDescriptor],
        compatibility: &CompatibilityDigest,
    ) -> CacheResult<Option<Tree>> {
        if compatibility == digest {
            return Ok(Some(Tree::Model));
        }
        if !SelectionPartitions::adapted(digest, compatibility) {
            return Ok(None);
        }
        Ok(Some(Tree::Selection(self.register(model, components, compatibility)?)))
    }
}

/// A tree of the cache's prefix index ([`State::join`]): the model's own
/// (stock) or an adapter selection's partition, which the holder keeps.
enum Tree {
    Model,
    Selection(Arc<Partition>),
}

impl Tree {
    /// Its compatibility identity, `model` for the model's own.
    fn identity<'a>(&'a self, model: &'a gufo_cache::Identity) -> &'a gufo_cache::Identity {
        match self {
            Self::Model => model,
            Self::Selection(partition) => &partition.identity,
        }
    }
}

/// The RAM cache's own share of the state pages it may hold
/// (`StateLedger::AddLenderGrant`), given back when the cache goes: lendable
/// pages up to it are the cache's, only those beyond it stand for promised
/// session state.
struct LenderGrant(usize);

impl LenderGrant {
    fn add(bytes: usize) -> Self {
        gufo_mem::StateLedger::process().add_lender_grant(bytes);
        Self(bytes)
    }
}

impl Drop for LenderGrant {
    fn drop(&mut self) {
        gufo_mem::StateLedger::process().remove_lender_grant(self.0);
    }
}

struct Shared<R: TextModelRunner> {
    // Drop order: the queue and streaming first, then retention (and the
    // index), then the slots, the disk store, the resources and the ledger.
    queue: Option<PersistenceQueue>,
    /// Joins the store's startup orphan reclamation; `None` without a disk
    /// cache.
    disk_reclamation: Option<Arc<DiskReclamation>>,
    streaming: Option<Arc<StreamedStore>>,
    state: Arc<Mutex<State>>,
    /// Signalled under `state` when a slot's frontier capture ends.
    frontier_ready: std::sync::Condvar,
    /// Notified, without `state`, once a disk write's completion has
    /// published or dropped it, and by
    /// [`ComponentTextCache::wake_write_waits`]. Waits on `state`.
    write_settled: Arc<std::sync::Condvar>,
    /// Held from `try_submit` through numbering its write, so the cache
    /// numbers writes in the queue's order. Taken before `state`, never
    /// under it: `try_submit` runs superseded writes' completions, which
    /// take `state`.
    submission: Mutex<()>,
    /// [`OTHER_WRITE_WAIT_CAP`], or a test's [`WriteWaitTesting`] at
    /// construction.
    other_write_wait_cap: Duration,
    demotion: Arc<Mutex<DemotionSlot>>,
    slots: Vec<LeasedSlot<DynAdapter<R>>>,
    /// Durable descriptions in the index keep using the store's
    /// publication pins until index and retention teardown finished.
    _disk: Option<Arc<DiskStore>>,
    resources: ComponentCacheResources<R::State>,
    runner: Arc<R>,
    identity: gufo_cache::Identity,
    digest: CompatibilityDigest,
    nonce: [u8; 16],
    disk_step: usize,
    /// `--cache-disk-max-age`; `None` keeps disk checkpoints until their
    /// space is needed.
    disk_max_age: Option<Duration>,
    /// The cache's own RAM budget; the ledger limit adds what slots pinned.
    /// Zero when the RAM cache is off.
    budget: usize,
    ram_enabled: bool,
    /// The backing disk captures copy through when the RAM cache is off.
    disk_backing: usize,
    /// Notified after every change that may make [`State::writer_idle`]
    /// true, so the disk writer sleeps while it yields to the model instead
    /// of polling it every 2 ms as Gufo does.
    writer_idle_changed: Arc<Signal>,
    /// Payload bytes of disk restores admitted but not captured yet. Their
    /// captures share no RAM chunks, so each needs backing for its whole
    /// checkpoint, and a new restore must prepare for all of them.
    pending_capture_bytes: AtomicUsize,
    /// Disk checkpoints read into the page cache ahead of their restore.
    warmups: Mutex<Vec<Warmup>>,
    ledger: ResourceLedger,
    _metadata: ResourceCharge,
    /// A host-pressure episode was logged; cleared when the shortfall ends.
    host_pressure_reported: AtomicBool,
    /// Checkpoints evicted so sessions could borrow their pages back.
    state_sheds: AtomicUsize,
    _lender_grant: Option<LenderGrant>,
    /// Each session's shared-state account (Gufo #715), learned at load
    /// while sessions share their demand-mapped state; `None` otherwise.
    accounts: Vec<Option<Arc<StateAccount>>>,
}

impl<R: TextModelRunner> Drop for Shared<R> {
    fn drop(&mut self) {
        // Sessions borrow no more pages through this cache.
        if let Some(set_shed) = &self.resources.set_shed {
            set_shed(None);
            logging::info(
                "cache",
                &format!(
                    "{SCHEMA} event=state_lending sheds={}",
                    self.state_sheds.load(Ordering::Relaxed)
                ),
            );
        }
        // Warm-ups stop first.
        drop(std::mem::take(&mut *lock(&self.warmups)));
        // Frontier captures end before disk jobs drain.
        self.join_frontier_workers();
        lock(&self.state).retention.set_demotion(None);
        self.drain_demotion();
        // Settle immutable-source readers before slots, resources and index
        // unwind.
        if let Some(queue) = &self.queue {
            queue.drain();
        }
        if let Some(reclamation) = &self.disk_reclamation {
            reclamation.wait();
        }
        let skipped = lock(&self.state).catalog.as_mut().map_or(0, DiskCatalog::flush_uses);
        if skipped != 0 {
            logging::warn(
                "cache",
                &format!("{SCHEMA} event=disk_use_history_flush_skipped entries={skipped}"),
            );
        }
        for slot in &self.slots {
            slot.stop_idle_spill();
        }
    }
}

impl<R: TextModelRunner> Shared<R> {
    /// Where cold assignment takes slot `i` from ([`ColdRank`]). Under the
    /// cache's lock.
    fn cold_rank(&self, st: &State, i: usize) -> ColdRank {
        let entry = &st.entries[i];
        let uncovered = entry.live.is_some()
            && entry.live_tokens.len() > UNCOVERED_TOKENS
            && !st
                .index()
                .has_checkpoint(
                    &self.query(
                        self.compatibility(entry.adapted.as_deref()),
                        &entry.live_tokens,
                        entry.live_input.clone(),
                    ),
                    (entry.live_tokens.len() - UNCOVERED_TOKENS) as Rows,
                )
                .unwrap_or(false);
        (
            uncovered,
            !self.slots[i].preservation_complete(),
            entry.live.is_some(),
            entry.live_tokens.len() >= UNCOVERED_TOKENS,
            entry.used,
        )
    }

    /// Joins every slot's frontier capture thread. The last of them may drop
    /// this state on its own thread, which must not join itself.
    fn join_frontier_workers(&self) {
        let workers: Vec<_> = lock(&self.state)
            .entries
            .iter_mut()
            .filter_map(|entry| entry.frontier_worker.take())
            .collect();
        let current = std::thread::current().id();
        for worker in workers {
            if worker.thread().id() != current {
                let _ = worker.join();
            }
        }
    }

    fn adapter(&self) -> &Arc<DynAdapter<R>> {
        &self.resources.adapter
    }

    fn alignment(&self) -> usize {
        self.runner.descriptor().capabilities.prefill_alignment.max(1)
    }

    fn query<'a>(
        &self,
        compatibility: &[u8],
        tokens: &'a [Token],
        input: gufo_cache::Identity,
    ) -> PrefixQuery<'a> {
        PrefixQuery::new(compatibility.to_vec(), tokens, input)
    }

    /// A partition's compatibility identity, the model's for stock
    /// (`Compatibility`).
    fn compatibility<'a>(&'a self, partition: Option<&'a Partition>) -> &'a gufo_cache::Identity {
        partition.map_or(&self.identity, |partition| &partition.identity)
    }

    /// A partition's digest, the model's for stock (`Digest`).
    fn partition_digest(&self, partition: Option<&Partition>) -> CompatibilityDigest {
        partition.map_or(self.digest, |partition| partition.digest)
    }

    /// The digest of the model's tree or a selection partition's, from the
    /// identity alone; reads no registry (`DigestOf`).
    fn digest_of(&self, tree: &[u8]) -> Option<CompatibilityDigest> {
        SelectionPartitions::digest_of(&self.identity, &self.digest, tree)
    }

    /// Stock's or a registered selection's tree; `None` for any other
    /// digest (`IdentityOf`).
    fn identity_of<'a>(
        &'a self,
        st: &'a State,
        compatibility: &CompatibilityDigest,
    ) -> Option<&'a gufo_cache::Identity> {
        st.identity_of(&self.identity, &self.digest, compatibility)
    }

    /// A selection's tree: stock's for none, `None` for an unregistered
    /// one, which holds nothing (`TreeOf`).
    fn tree_of<'a>(&'a self, st: &'a State, selection: &[u8]) -> Option<&'a gufo_cache::Identity> {
        if selection.is_empty() {
            return Some(&self.identity);
        }
        self.identity_of(st, &SelectionPartitions::digest_for(&self.digest, selection))
    }

    /// A selection digest's partition, registered if new (`Register`).
    fn register(
        &self,
        st: &mut State,
        compatibility: &CompatibilityDigest,
    ) -> CacheResult<Arc<Partition>> {
        st.register(&self.identity, self.adapter().components(), compatibility)
    }

    /// A payload file name: SHA-256 of the publication nonce, the kind and
    /// the ID (`File`).
    fn file(&self, kind: u64, id: u64) -> DiskFileId {
        let mut hash = Sha256::new();
        hash.update(self.nonce);
        let mut suffix = [0u8; 16];
        suffix[..8].copy_from_slice(&kind.to_le_bytes());
        suffix[8..].copy_from_slice(&id.to_le_bytes());
        hash.update(suffix);
        let bytes = hash.finalize();
        let mut file = DiskFileId::default();
        file.copy_from_slice(&bytes[..16]);
        file
    }

    /// Discards queued disk writes of generated copies nobody restored yet
    /// (`DiscardUnusedFrontierWrites`): selected under the state lock,
    /// discarded outside it. Active writes are left alone; foreground work
    /// never waits for disk I/O.
    fn discard_unused_frontier_writes(&self) {
        let Some(queue) = &self.queue else {
            return;
        };
        for i in 0..2 * PERSISTENCE_DEPTH {
            let id = {
                let state = lock(&self.state);
                state.pending[i]
                    .as_ref()
                    .map(|c| c.id())
                    .filter(|&id| state.retention.is_unused_frontier(id))
            };
            if let Some(id) = id {
                queue.discard_pending(id, false);
            }
        }
        // A write a later capture inherits chunks from is not unused: that
        // capture, whose prompt extends it, would fail with it. A chosen
        // write is flagged until discarded, so no capture starts inheriting
        // from it (Gufo #1549).
        for i in 0..2 * PERSISTENCE_DEPTH {
            let capture = {
                let state = lock(&self.state);
                let Some(capture) = state.pending_durable[i].clone() else {
                    continue;
                };
                if capture.manifest.purpose != CheckpointPurpose::Generated
                    || capture.shared_coverage().is_some()
                {
                    continue;
                }
                capture.discarding.store(true, Ordering::Relaxed);
                capture
            };
            // The queue keeps a write it moved another write's chunks into:
            // a capture may inherit them before that write's completion says
            // so.
            if !queue.discard_pending(capture.manifest.checkpoint, true) {
                let _state = lock(&self.state);
                capture.discarding.store(false, Ordering::Relaxed);
            }
        }
    }

    /// Queues the pending pressure demotion for disk (`DrainDemotion`);
    /// optional, never waits.
    fn drain_demotion(&self) {
        let Some(checkpoint) = lock(&self.demotion).checkpoint.take() else {
            return;
        };
        let queued =
            self.persist_checkpoint(&checkpoint, true, false).is_ok_and(|bytes| bytes != 0);
        if !queued {
            let mut slot = lock(&self.demotion);
            if slot.id == checkpoint.id() {
                slot.id = CheckpointId::default();
            }
        }
    }

    /// Backing bytes that captures hold. Without the RAM cache only
    /// captures on their way to disk hold any.
    fn staged_bytes(&self) -> usize {
        let snapshot = self.ledger.snapshot();
        [
            ResourceCategory::BackingAssigned,
            ResourceCategory::BackingMaterialized,
            ResourceCategory::PrivateState,
            ResourceCategory::PrivateTail,
        ]
        .iter()
        .map(|category| snapshot.bytes[category.index()])
        .sum()
    }

    /// Waits for a queued write to release staged backing: until the ledger
    /// releases backing after `seen`, its count before the allocation that
    /// failed, or until `deadline`. False when no capture holds any, or at
    /// the deadline. Gufo polls every 20 ms, and its write completion wakes
    /// the wait before the job releases the backing.
    fn await_staging(&self, seen: u64, deadline: Instant) -> bool {
        if Instant::now() >= deadline || self.staged_bytes() == 0 {
            return false;
        }
        self.ledger.wait_for_backing_release(seen, deadline)
    }

    /// Reclaims one record for a capture outside the index lock, after
    /// discarding unused frontier writes; queues a demotion it left.
    fn reclaim(&self, retain: &RetentionRequest<'_>) -> bool {
        self.reclaim_for(retain, false) == Reclaim::Freed
    }

    /// Frees what a capture needs (`ReclaimFor`): discards unused frontier
    /// writes, then removes one RAM record `retain` may evict and queues a
    /// demotion it left. For a disk capture's write (`disk_write`), it
    /// evicts nothing while every pending-write slot is still taken after
    /// that discard, since persisting would then skip the write
    /// (`persistence_skipped reason=pending_full`). This check is
    /// defensive: the queue holds at most `PERSISTENCE_DEPTH + 1` of the
    /// `2 * PERSISTENCE_DEPTH` slots, so all are taken only while about 7 or
    /// more captures race between taking a slot and its completion. No test
    /// reaches it. Refusals persisting decides later, `queue_refused` and
    /// `allocation`, are not checked (Gufo #1479).
    fn reclaim_for(&self, retain: &RetentionRequest<'_>, disk_write: bool) -> Reclaim {
        self.discard_unused_frontier_writes();
        let reclaimed = {
            let mut state = lock(&self.state);
            if disk_write && !state.pending_durable.iter().any(Option::is_none) {
                return Reclaim::PendingFull;
            }
            state.retention.reclaim(retain)
        };
        self.drain_demotion();
        if reclaimed { Reclaim::Freed } else { Reclaim::Nothing }
    }

    /// The disk writes a cold acquire of slot `index` would retire that are
    /// worth waiting for (`WorthyWrites`). A disk-only capture reads its
    /// rows in place from the slot, so assigning the slot to another prompt
    /// fails its queued write. A write is worth waiting for when the prefill
    /// it saves exceeds the cost of restoring it from disk. A prefix of the
    /// prompt in its selection saves the request's prefill from its best
    /// restorable boundary in `found`; any other write saves its own
    /// conversation's prefill past what is published or, in the prompt's
    /// selection only, shared with the prompt (Gufo #1536). Skips `waited`, a write
    /// the caller already waited for (the scheduler's publication wait),
    /// which decided that waiting longer is not worth it. One candidate per
    /// checkpoint, among `only` when it is not empty. Under the state lock.
    #[allow(clippy::too_many_arguments)]
    fn worthy_writes(
        &self,
        st: &mut State,
        index: usize,
        query: &PrefixQuery<'_>,
        found: &PrefixLookup,
        waited: u64,
        estimate: &gufo_cache::CostEstimate,
        only: &[CheckpointId],
    ) -> CacheResult<Vec<WriteCandidate>> {
        let _ = st.entries[index].observed_writes();
        // Each checkpoint with its in-place component writes.
        let mut checkpoints: Vec<(CheckpointId, usize)> = Vec::new();
        for write in &st.entries[index].observed {
            if (waited != 0 && write.checkpoint.0 == waited)
                || (!only.is_empty() && !only.contains(&write.checkpoint))
            {
                continue;
            }
            match checkpoints.iter_mut().find(|(id, _)| *id == write.checkpoint) {
                Some((_, writes)) => *writes += 1,
                None => checkpoints.push((write.checkpoint, 1)),
            }
        }
        let restorable = |lookup: &PrefixLookup, from: usize| {
            lookup
                .candidates
                .iter()
                .filter(|c| c.live.is_none() && (c.checkpoint.is_some() || c.durable.is_some()))
                .fold(from, |from, c| from.max(c.boundary as usize))
        };
        let prompt = query.tokens;
        let alignment = self.alignment();
        let best = restorable(found, 0);
        let mut worthy = Vec::new();
        for (id, writes) in checkpoints {
            let Some(capture) = st
                .pending_durable
                .iter()
                .flatten()
                .find(|pending| pending.manifest.checkpoint == id)
            else {
                continue;
            };
            let manifest = &capture.manifest;
            let tokens = &manifest.tokens;
            let same = self.digest_of(&query.compatibility) == Some(manifest.compatibility);
            let common = if same {
                tokens.iter().zip(prompt).take_while(|(a, b)| a == b).count()
            } else {
                0
            };
            // No prefix across selections; acquire skips unaligned interior
            // ones.
            let own = query.reuse
                && same
                && common == tokens.len()
                && manifest.input == at(&query.input, tokens.len())
                && (manifest.purpose == CheckpointPurpose::Generated
                    || tokens.len().is_multiple_of(alignment)
                    || tokens.len() == prompt.len());
            let from = if own {
                best
            } else {
                match self.identity_of(st, &manifest.compatibility) {
                    Some(compatibility) => restorable(
                        &st.index().lookup(&self.query(
                            compatibility,
                            tokens,
                            manifest.input.clone(),
                        ))?,
                        common,
                    ),
                    None => common,
                }
            };
            if from >= tokens.len() {
                continue;
            }
            let saved = estimate.prefill_seconds(from as Rows, tokens.len() as Rows)?
                - estimate.restore_seconds(payload_bytes(manifest), true)?;
            if saved > 0.0 {
                worthy.push(WriteCandidate { id, tokens: tokens.len(), own, writes, saved });
            }
        }
        Ok(worthy)
    }

    /// How long `candidate` alone is worth waiting for (`WaitSeconds`): its
    /// saving, within [`WRITE_WAIT_CAP`] for a prefix of the prompt and the
    /// other-conversation cap for another conversation's write.
    fn wait_cap(&self, candidate: &WriteCandidate) -> Duration {
        if candidate.own { WRITE_WAIT_CAP } else { self.other_write_wait_cap }
    }

    /// When the deepest saving is another conversation's, keeps its writes
    /// only when the writer runs them now or next (`KeepNowOrNext`): a
    /// backlog behind them would cost the request seconds and is evicted or
    /// retired anyway. Under the state lock.
    fn keep_now_or_next(&self, candidates: &mut Vec<WriteCandidate>) {
        if deepest_saving(candidates).is_some_and(|deepest| !deepest.own) {
            candidates.retain(|candidate| candidate.own || self.writes_ahead(candidate.id) <= 1);
        }
    }

    /// Writes the persistence queue runs before `id`'s, which it may take
    /// out of submission order (`WritesAhead`, Gufo #1549). Unknown
    /// (`usize::MAX`) while the write is not queued, or waits on
    /// preservation or another write. Under the state lock; the queue never
    /// calls back under its own lock.
    fn writes_ahead(&self, id: CheckpointId) -> usize {
        self.queue.as_ref().and_then(|queue| queue.writes_ahead(id)).unwrap_or(usize::MAX)
    }

    /// The writes worth waiting for before a cold acquire of slot `index`
    /// ([`Shared::worthy_writes`]), now or next when the deepest saving is
    /// another conversation's ([`Shared::keep_now_or_next`])
    /// (`AwaitedWrites`). Each write is awaited within its own cap
    /// ([`Shared::wait_cap`]), so a prefix of the prompt keeps
    /// [`WRITE_WAIT_CAP`] beside another conversation's write: the limit is
    /// the longest. No cost model: no wait. Under the state lock.
    fn awaited_writes<'q>(
        &self,
        st: &mut State,
        index: usize,
        query: PrefixQuery<'q>,
        found: &PrefixLookup,
        waited: u64,
    ) -> CacheResult<Option<WriteWait<'q>>> {
        if self.queue.is_none() {
            return Ok(None);
        }
        let Some(estimate) = self.adapter().cost() else {
            return Ok(None);
        };
        let mut candidates =
            self.worthy_writes(st, index, &query, found, waited, &estimate, &[])?;
        self.keep_now_or_next(&mut candidates);
        let Some(target) = deepest_saving(&candidates).copied() else {
            return Ok(None);
        };
        let mut wait = WriteWait {
            ids: Vec::with_capacity(candidates.len()),
            writes: 0,
            tokens: target.tokens,
            own: target.own,
            limit: Duration::ZERO,
            query,
            waited,
        };
        let mut seconds = 0.0f64;
        for candidate in &candidates {
            wait.ids.push(candidate.id);
            wait.writes += candidate.writes;
            seconds = seconds.max(candidate.saved.min(self.wait_cap(candidate).as_secs_f64()));
        }
        wait.limit = ceil_millis(seconds);
        Ok(Some(wait))
    }

    /// Waits for `wait`'s writes with slot `index` held busy and the state
    /// lock released (`AwaitWrites`), through `run_copies` when given: the
    /// wait touches no stream, so running decoders keep stepping beside it.
    /// Without `run_copies`, or when the runner keeps a short wait inline,
    /// the calling thread blocks. Each time one of the writes settles, the
    /// wait rechecks what the rest still save from what is published now,
    /// with [`Shared::awaited_writes`]' now-or-next rule: it stops once none
    /// is left, and otherwise waits for each at most its saving longer and
    /// within its own cap from the wait's start, never past the wait's
    /// limit. After a wait runs out, the next 1, 3, 7, then 15 acquires of
    /// the slot that would wait skip it, until one that waits finds a write
    /// published. A failure to wait is logged; the acquire proceeds as if it
    /// had timed out. False when cancelled. Takes the state lock and returns
    /// it held again.
    ///
    /// Gufo polls `cancelled` every 10 ms while it waits. This wait sleeps
    /// on [`Shared::write_settled`] until a write settles, its deadline
    /// passes or [`ComponentTextCache::wake_write_waits`] wakes it, and
    /// checks `cancelled` when it starts and on every such wake, on the
    /// thread that runs it: a timed poll would wake a core on a sleeping CCD
    /// and lower the GPU clock.
    fn await_writes<'a>(
        &'a self,
        mut guard: MutexGuard<'a, State>,
        index: usize,
        wait: &WriteWait<'_>,
        cancelled: Option<&CancellationCheck>,
        run_copies: Option<&mut RestoreRunner<'_>>,
    ) -> (MutexGuard<'a, State>, bool) {
        let started = Instant::now();
        // Logged outside the state lock; the caller selects again.
        let log = |guard: MutexGuard<'a, State>, outcome: &str, error: Option<String>| {
            let line = format!(
                "{SCHEMA} event=disk_write_awaited tokens={} own={} writes={} checkpoints={} \
                 limit_ms={} waited_ms={} outcome={outcome}",
                wait.tokens,
                u8::from(wait.own),
                wait.writes,
                wait.ids.len(),
                wait.limit.as_millis(),
                started.elapsed().as_millis()
            );
            drop(guard);
            match error {
                None => logging::info("cache", &line),
                Some(error) => logging::warn("cache", &format!("{line} error={error}")),
            }
            lock(&self.state)
        };
        if guard.entries[index].write_wait_skips != 0 {
            guard.entries[index].write_wait_skips -= 1;
            return (log(guard, "backoff", None), true);
        }
        let unsettled = |st: &State| {
            st.pending_durable
                .iter()
                .flatten()
                .filter(|capture| wait.ids.contains(&capture.manifest.checkpoint))
                .count()
        };
        let entry = &mut guard.entries[index];
        entry.busy = true;
        entry.write_waiting = true;
        self.writer_idle_changed.notify();
        // Both change under the state lock only.
        let mut progress = WaitProgress {
            deadline: started + wait.limit,
            left: unsettled(&guard),
            needless: false,
        };
        drop(guard);
        // Whether the wait is over: every write settled, or none left is
        // worth it. Rechecks the rest when one settled.
        let done = |progress: &mut WaitProgress, st: &mut State| -> bool {
            let left = unsettled(st);
            if left == 0 {
                return true;
            }
            if left == progress.left {
                return false;
            }
            progress.left = left;
            let recheck = (|| -> CacheResult<Option<Instant>> {
                let mut worthy = match self.adapter().cost() {
                    Some(estimate) => {
                        let found = st.index().lookup(&wait.query)?;
                        self.worthy_writes(
                            st,
                            index,
                            &wait.query,
                            &found,
                            wait.waited,
                            &estimate,
                            &wait.ids,
                        )?
                    }
                    None => Vec::new(),
                };
                self.keep_now_or_next(&mut worthy);
                if worthy.is_empty() {
                    return Ok(None);
                }
                // Each write that is left keeps its own cap from the wait's
                // start.
                let now = Instant::now();
                let mut until = now;
                for candidate in &worthy {
                    let cap = self.wait_cap(candidate);
                    until = until.max(
                        (started + cap)
                            .min(now + ceil_millis(candidate.saved.min(cap.as_secs_f64()))),
                    );
                }
                Ok(Some(until))
            })();
            match recheck {
                Ok(None) => {
                    progress.needless = true;
                    true
                }
                Ok(Some(until)) => {
                    progress.deadline = progress.deadline.min(until);
                    false
                }
                // Keep waiting as decided.
                Err(_) => false,
            }
        };
        let mut stopped = false;
        let mut await_settled = || -> CacheResult<()> {
            let mut st = lock(&self.state);
            loop {
                if done(&mut progress, &mut st) || Instant::now() >= progress.deadline {
                    return Ok(());
                }
                let wakes = st.write_wakes;
                drop(st);
                // Outside the lock: a cancellation check may take other
                // locks.
                if cancelled.is_some_and(|check| check()) {
                    stopped = true;
                    return Ok(());
                }
                st = lock(&self.state);
                // What changed while the lock was free is seen before
                // sleeping: a settled write here, a wake by `write_wakes`.
                if done(&mut progress, &mut st) {
                    return Ok(());
                }
                let now = Instant::now();
                if now >= progress.deadline {
                    return Ok(());
                }
                if st.write_wakes == wakes {
                    st = self
                        .write_settled
                        .wait_timeout(st, progress.deadline - now)
                        .unwrap_or_else(PoisonError::into_inner)
                        .0;
                }
            }
        };
        // Waiting is optional: a runner that fails leaves the acquire to
        // proceed.
        let waited = match run_copies {
            Some(run) => run(wait.limit, &mut await_settled),
            None => await_settled(),
        };
        let error = waited.err().map(|error| error.to_string());
        let mut guard = lock(&self.state);
        let entry = &mut guard.entries[index];
        entry.busy = false;
        entry.write_waiting = false;
        self.writer_idle_changed.notify();
        let outcome = if error.is_some() {
            "error"
        } else if stopped {
            "cancelled"
        } else if guard.catalog.as_ref().is_some_and(|catalog| {
            // A write that published and was evicted at once reads as
            // failed.
            wait.ids.iter().any(|&id| catalog.find(id).is_some())
        }) {
            "published"
        } else if !progress.needless && unsettled(&guard) != 0 {
            "timeout"
        } else {
            "failed"
        };
        let entry = &mut guard.entries[index];
        if outcome == "timeout" {
            entry.write_wait_timeouts =
                (entry.write_wait_timeouts + 1).min(WRITE_WAIT_BACKOFF_STEPS);
            entry.write_wait_skips = (1 << entry.write_wait_timeouts) - 1;
        } else if outcome == "published" {
            entry.write_wait_timeouts = 0;
        }
        (log(guard, outcome, error), !stopped)
    }

    /// A cold acquire or a state reclaim retired slot `index`'s rows: a
    /// queued write that reads them in place would fail, but only after its
    /// admission evicted disk checkpoints to make room
    /// (`DiscardRetiredWrites`). Discards those before they start, outside
    /// the state lock; one already writing fails as before. Only a write
    /// `discard_pending` discards logs `persistence_incomplete
    /// reason=retired`: it completes on this thread, inside that call
    /// ([`Discarding`]). Optional. A concurrent `observed_writes` of the
    /// slot, as `reclaim_state`'s runs over busy entries too, can forget the
    /// retired rows between the retiring acquire and this call; those writes
    /// are then missed and fail after admission, as without the discard. So
    /// are rows whose sources the queue moved to a descendant's write when
    /// it coalesced theirs: that write keeps another checkpoint ID (Gufo
    /// #1549). Rare and benign: the discard only spares evictions.
    fn discard_retired_writes(&self, index: usize) {
        let Some(queue) = &self.queue else {
            return;
        };
        let mut ids = Vec::new();
        for write in &lock(&self.state).entries[index].observed {
            if write.rows.upgrade().is_some_and(|rows| !rows.is_valid())
                && !ids.contains(&write.checkpoint)
            {
                ids.push(write.checkpoint);
            }
        }
        for id in ids {
            let _discarding = Discarding::new(id);
            queue.discard_pending(id, false);
        }
    }

    /// The deepest published or pending boundary below `tokens` in the tree
    /// of digest `own` lies within the minimum disk step (`WithinDiskStep`).
    /// The prefix lookup reserves metadata, which can fail under pressure.
    fn within_disk_step(
        &self,
        tokens: &[Token],
        input: &gufo_cache::Identity,
        own: &CompatibilityDigest,
    ) -> CacheResult<bool> {
        let state = lock(&self.state);
        let found = match self.identity_of(&state, own) {
            Some(registered) => {
                state.index().lookup(&self.query(registered, tokens, input.clone()))?
            }
            None => PrefixLookup::default(),
        };
        let mut prior = 0;
        for candidate in &found.candidates {
            if published(candidate) && spaced_checkpoint(candidate) {
                prior = prior.max(candidate.boundary as usize);
            }
        }
        let compatible = |prefix: &[Token], prefix_input: &[u8]| {
            prefix_input == input.as_slice()
                && prefix.len() <= tokens.len()
                && tokens.starts_with(prefix)
        };
        for checkpoint in state.pending.iter().flatten() {
            if self.digest_of(checkpoint.compatibility()).as_ref() == Some(own)
                && compatible(checkpoint.tokens(), checkpoint.input())
                && spaced(checkpoint.purpose())
            {
                prior = prior.max(checkpoint.boundary() as usize);
            }
        }
        for capture in state.pending_durable.iter().flatten() {
            if capture.manifest.compatibility == *own
                && compatible(&capture.manifest.tokens, &capture.manifest.input)
                && spaced(capture.manifest.purpose)
            {
                prior = prior.max(capture.manifest.tokens.len());
            }
        }
        Ok(prior != 0 && tokens.len() - prior < self.disk_step)
    }

    /// Queues a resident checkpoint for disk (`Persist`); the bytes queued.
    /// A pressure demotion (`demoting`) skips the spacing check; `grid`
    /// persists the one grid a lease selected.
    fn persist_checkpoint(
        &self,
        checkpoint: &Arc<Checkpoint>,
        demoting: bool,
        grid: bool,
    ) -> CacheResult<usize> {
        // Grid captures support RAM edits during prefill. Persist semantic
        // prompt and learned boundaries, plus the one grid a lease selects
        // to keep a long document's prefix on disk
        // (`ComponentLease::persist_grid`). Grids never count as spacing
        // priors, so they cannot consume the allowance of a turn.
        let Some(queue) = &self.queue else {
            return Ok(0);
        };
        let Some(compatibility) = self.digest_of(checkpoint.compatibility()) else {
            return Ok(0);
        };
        if checkpoint.purpose() == CheckpointPurpose::Grid && !grid {
            return Ok(0);
        }
        if !demoting && spacing_source(checkpoint.purpose()) {
            let state = lock(&self.state);
            let compatible_prefix = |tokens: &[Token], input: &[u8]| {
                input == checkpoint.input().as_slice()
                    && tokens.len() as Rows <= checkpoint.boundary()
                    && checkpoint.tokens().starts_with(tokens)
            };
            let found = state.index().lookup(&self.query(
                checkpoint.compatibility(),
                checkpoint.tokens(),
                checkpoint.input().clone(),
            ))?;
            let mut prior = 0;
            for candidate in &found.candidates {
                if published(candidate) && spaced_checkpoint(candidate) {
                    prior = prior.max(candidate.boundary as usize);
                }
            }
            for queued in state.pending.iter().flatten() {
                if self.digest_of(queued.compatibility()) == Some(compatibility)
                    && compatible_prefix(queued.tokens(), queued.input())
                    && spaced(queued.purpose())
                {
                    prior = prior.max(queued.boundary() as usize);
                }
            }
            for queued in state.pending_durable.iter().flatten() {
                if queued.manifest.compatibility == compatibility
                    && compatible_prefix(&queued.manifest.tokens, &queued.manifest.input)
                    && spaced(queued.manifest.purpose)
                {
                    prior = prior.max(queued.manifest.tokens.len());
                }
            }
            if prior != 0 && checkpoint.boundary() as usize - prior < self.disk_step {
                // As the disk step intends: debug level (Gufo #2120).
                logging::debug(
                    "cache",
                    &format!(
                        "{SCHEMA} event=persistence_refused reason=min_step tokens={} \
                         checkpoint_id={}",
                        checkpoint.boundary(),
                        checkpoint.id().0
                    ),
                );
                return Ok(0);
            }
        }
        let mut manifest = DiskManifest {
            checkpoint: checkpoint.id(),
            lineage: checkpoint.lineage(),
            compatibility,
            input: checkpoint.input().clone(),
            tokens: checkpoint.tokens().to_vec(),
            components: Vec::new(),
            purpose: checkpoint.purpose(),
            rank: checkpoint.rank(),
        };
        let mut sources = Vec::new();
        let private_id = checkpoint.id().0;
        let mut append = |payload: &gufo_cache::Payload,
                          bytes: usize,
                          private_file: bool,
                          file: DiskFileId|
         -> CacheResult<DiskPayload> {
            if let Some(rows) = payload.borrowed_storage() {
                // Read rows still in a slot from there: idle preservation
                // only runs while no request is busy, and a waiting job keeps
                // its pins.
                sources.push(PersistenceSource::borrowed(
                    private_file,
                    file,
                    bytes as u64,
                    1,
                    rows,
                    self.resources.copy_observed_rows.clone(),
                )?);
                return Ok(DiskPayload { file, bytes: bytes as u64, checksum: 0 });
            }
            let owner = payload
                .owner()?
                .ok_or(gufo_cache::Error::Logic("persistence source is not immutable"))?;
            let device_only =
                self.resources.device_only.as_ref().is_some_and(|device_only| device_only(&owner));
            let copy = match (&self.resources.copy_observed_rows, device_only) {
                // Shared session pages have no host view: the provider copies
                // them out on the writer's own thread where it can, outside
                // the write's stream, else through that stream as rows still
                // in a slot (Gufo #1308).
                (Some(copy), true) => {
                    let (copy, direct) = (copy.clone(), self.resources.copy_device_only.clone());
                    let source = owner.clone();
                    Box::new(
                        move |offset: u64,
                              destination: &Region,
                              stream: &mut dyn Stream|
                              -> CacheResult<Completion> {
                            let offset = usize::try_from(offset).map_err(|_| {
                                gufo_cache::Error::InvalidArgument("invalid persistence piece")
                            })?;
                            let source = source.sub(offset, destination.len())?;
                            if direct.as_ref().is_some_and(|direct| direct(&source, destination)) {
                                return Ok(Completion::succeeded());
                            }
                            copy(&source, destination, stream)
                        },
                    ) as gufo_cache::streaming::SourceCopy
                }
                _ => PersistenceSource::host_copy(owner.clone()),
            };
            sources.push(PersistenceSource::committed(
                private_file,
                file,
                bytes as u64,
                1,
                payload.committed_charge()?,
                owner,
                copy,
            )?);
            Ok(DiskPayload { file, bytes: bytes as u64, checksum: 0 })
        };
        for c in checkpoint.components() {
            let d = &c.descriptor;
            let mut component =
                DiskComponent { descriptor: *d, position: c.position, ..DiskComponent::default() };
            if let Some(private_state) = &c.private_state {
                component.private_state = Some(append(
                    private_state,
                    d.state_bytes,
                    true,
                    self.file(2 + u64::from(d.id.0), private_id),
                )?);
            }
            for chunk in &c.chunks {
                component.chunks.push(append(
                    chunk.storage(),
                    (chunk.end() - chunk.first()) as usize * d.row_bytes,
                    false,
                    self.file(0, chunk.id().0),
                )?);
            }
            if let Some(tail) = &c.tail {
                component.tail = Some(append(
                    tail,
                    (c.position.valid_rows % d.rows_per_chunk) as usize * d.row_bytes,
                    true,
                    self.file(0x1_0000_0000 + u64::from(d.id.0), private_id),
                )?);
            }
            manifest.components.push(component);
        }
        let bytes = payload_bytes(&manifest);
        let job = PersistenceJob::new(&self.ledger, self.file(1, private_id), &manifest, sources)?;
        // Logged outside the state lock.
        let skipped = |reason: &str| {
            logging::info(
                "cache",
                &format!(
                    "{SCHEMA} event=persistence_skipped reason={reason} tokens={} source={}",
                    checkpoint.boundary(),
                    if demoting { "demotion" } else { "checkpoint" }
                ),
            );
            Ok(0)
        };
        let slot = {
            let mut state = lock(&self.state);
            let slot = state.pending.iter().position(Option::is_none);
            if let Some(slot) = slot {
                state.pending[slot] = Some(checkpoint.clone());
            }
            slot
        };
        let Some(slot) = slot else {
            return skipped("pending_full");
        };
        let accepted = {
            let _submitting = lock(&self.submission);
            let accepted = queue.try_submit(job);
            let mut state = lock(&self.state);
            if !accepted
                && state.pending[slot]
                    .as_ref()
                    .is_some_and(|queued| Arc::ptr_eq(queued, checkpoint))
            {
                state.pending[slot] = None;
            }
            accepted
        };
        if accepted { Ok(bytes) } else { skipped("queue_refused") }
    }

    /// Queues a disk-only capture (`Persist`); the bytes queued.
    fn persist_durable(&self, capture: &Arc<DurableCapture>) -> CacheResult<usize> {
        let Some(queue) = &self.queue else {
            return Ok(0);
        };
        let sources = std::mem::take(&mut *lock(&capture.sources));
        if sources.is_empty() {
            // Never queued: nothing it inherits needs keeping for it.
            let _state = lock(&self.state);
            if capture.queued.load(Ordering::Relaxed) == 0 {
                capture.let_go();
            }
            return Ok(0);
        }
        // A refused capture pins nothing and keeps no ancestor write from
        // discard. Takes the state lock (Gufo #1549).
        let let_go = || {
            let _state = lock(&self.state);
            capture.let_go();
        };
        let skipped = |reason: &str| {
            let_go();
            logging::info(
                "cache",
                &format!(
                    "{SCHEMA} event=persistence_skipped reason={reason} tokens={} source=capture",
                    capture.manifest.tokens.len()
                ),
            );
            Ok(0)
        };
        // Both the prefix lookup and the job reserve metadata, which is
        // optional: a full ledger refuses the write, not the request that
        // captured it, and lets go of the observed rows and ancestor pins
        // at once (Gufo #1973). A refused capture lets go of its sources at
        // once too: rows it observes in place would otherwise read as a
        // pending write.
        let job = match self
            .within_disk_step(
                &capture.manifest.tokens,
                &capture.manifest.input,
                &capture.manifest.compatibility,
            )
            .and_then(|within| {
                if within && spacing_source(capture.manifest.purpose) {
                    return Ok(None);
                }
                PersistenceJob::with_dependencies(
                    &self.ledger,
                    self.file(1, capture.manifest.checkpoint.0),
                    &capture.manifest,
                    sources,
                    capture.dependencies.clone(),
                )
                .map(Some)
            }) {
            Ok(Some(job)) => job,
            Ok(None) => return skipped("disk_step"),
            Err(error) if error.is_alloc() => {
                let_go();
                logging::info(
                    "cache",
                    &format!(
                        "{SCHEMA} event=persistence_refused reason=allocation tokens={}",
                        capture.manifest.tokens.len()
                    ),
                );
                return Ok(0);
            }
            Err(error) => return Err(error),
        };
        let slot = {
            let mut guard = lock(&self.state);
            let state = &mut *guard;
            let slot = state.pending_durable.iter().position(Option::is_none);
            if let Some(slot) = slot {
                state.pending_durable[slot] = Some(capture.clone());
                // Dependencies written since capture, possibly by a write
                // that took them over from a superseded ancestor: pin those
                // writers, unless a completion has not tracked one yet and
                // pins it then. Optional, as at completion: an unpinned
                // write may fail.
                let inherits = lock(&capture.cover).inherits.clone();
                if let (Some(catalog), Some(inherits)) = (&state.catalog, inherits) {
                    let mut pinned: Vec<CheckpointId> = Vec::new();
                    for dependency in &capture.dependencies {
                        let writer = dependency.writer();
                        if writer.0 == 0 || pinned.contains(&writer) {
                            continue;
                        }
                        pinned.push(writer);
                        if let Some(description) = catalog.find(writer)
                            && let Ok(pin) = description.pin()
                            && pin.is_active()
                        {
                            lock(&inherits.hold).pins.push(pin);
                        }
                    }
                }
            }
            slot
        };
        // Logged outside the state lock; the job, and with it the sources,
        // goes first.
        let Some(slot) = slot else {
            drop(job);
            return skipped("pending_full");
        };
        // An ancestor's write failed or was dropped: this one would only
        // fail.
        if capture.dependencies.iter().any(PersistenceDependency::lost) {
            {
                let mut state = lock(&self.state);
                if state.pending_durable[slot].as_ref().is_some_and(|q| Arc::ptr_eq(q, capture)) {
                    state.pending_durable[slot] = None;
                }
            }
            drop(job);
            return skipped("ancestor_failed");
        }
        let accepted = {
            let _submitting = lock(&self.submission);
            let accepted = queue.try_submit(job);
            let mut state = lock(&self.state);
            if accepted {
                state.queued_sequence += 1;
                capture.queued.store(state.queued_sequence, Ordering::Relaxed);
            } else if state.pending_durable[slot]
                .as_ref()
                .is_some_and(|queued| Arc::ptr_eq(queued, capture))
            {
                state.pending_durable[slot] = None;
            }
            accepted
        };
        if accepted { Ok(payload_bytes(&capture.manifest)) } else { skipped("queue_refused") }
    }
}

/// Lets go of a completed capture's coverage when dropped
/// ([`DurableCapture::let_go`]).
struct LetGo(Option<Arc<DurableCapture>>);

impl Drop for LetGo {
    fn drop(&mut self) {
        if let Some(capture) = &self.0 {
            capture.let_go();
        }
    }
}

/// Waits for the store's startup orphan reclamation, warning once of its
/// failure, which the store reports to every waiter
/// (`WaitForDiskReclamation`, Gufo #1549).
struct DiskReclamation {
    store: Arc<DiskStore>,
    failure_logged: AtomicBool,
}

impl DiskReclamation {
    fn wait(&self) {
        if let Err(error) = self.store.wait_for_reclamation()
            && !self.failure_logged.swap(true, Ordering::Relaxed)
        {
            logging::warn(
                "cache",
                &format!("{SCHEMA} event=disk_reclamation_failed reason={error}"),
            );
        }
    }
}

/// Releases the store's copy of a publication's tokens when dropped.
struct ReleaseTokens<'a>(&'a DiskStore, CheckpointId);

impl Drop for ReleaseTokens<'_> {
    fn drop(&mut self) {
        self.0.release_tokens(self.1);
    }
}

/// What a completion needs of the model to join a publication to its tree
/// ([`State::join`]): its compatibility identity, digest and component
/// inventory.
struct ModelTree {
    identity: gufo_cache::Identity,
    digest: CompatibilityDigest,
    components: Vec<ComponentDescriptor>,
}

/// A queue's completed job: release its pending handle, track the
/// publication and attach it to the resident checkpoint or index it in its
/// selection's tree.
#[allow(clippy::too_many_arguments)]
fn persistence_completed(
    state: &Mutex<State>,
    store: &DiskStore,
    reclamation: &DiskReclamation,
    demotion: &Mutex<DemotionSlot>,
    model: &ModelTree,
    disk_step: usize,
    id: CheckpointId,
    outcome: std::result::Result<(), Unpublished<'_>>,
) {
    if outcome.is_ok() {
        reclamation.wait();
    }
    let mut guard = lock(state);
    let state = &mut *guard;
    let was_demoted = {
        let mut demotion = lock(demotion);
        let was = id == demotion.id;
        if was {
            demotion.id = CheckpointId::default();
        }
        was
    };
    let mut tokens = 0;
    let mut partition = None;
    for checkpoint in &mut state.pending {
        if let Some(c) = checkpoint.take_if(|c| c.id() == id) {
            tokens = c.tokens().len();
            partition =
                SelectionPartitions::digest_of(&model.identity, &model.digest, c.compatibility());
        }
    }
    let mut completed = None;
    for capture in &mut state.pending_durable {
        if let Some(c) = capture.take_if(|c| c.manifest.checkpoint == id) {
            tokens = c.manifest.tokens.len();
            partition = Some(c.manifest.compatibility);
            completed = Some(c);
        }
    }
    // Its descendants hold what they need of its coverage; dropped last,
    // still under the state lock (Gufo #1549).
    let _let_go = LetGo(completed.clone());
    // Once tracked and indexed, the publication's tokens live only in the
    // catalog's and the index's tries; release the store's copy on every
    // exit, including a failed track (Gufo #1476).
    let _release = ReleaseTokens(store, id);
    if let Err(reason) = outcome {
        // A descendant still needs what the queue handed on: the write
        // that took its sources pins itself there when it publishes.
        // Optional: an unpinned descendant write may fail.
        if let Some(coverage) = completed.as_ref().and_then(|c| c.shared_coverage())
            && !coverage.provides.iter().all(PersistenceDependency::lost)
        {
            state.handed_over.retain(|c| c.strong_count() != 0);
            state.handed_over.push(Arc::downgrade(&coverage));
        }
        // A write `discard_retired_writes` discarded completes on its
        // thread, inside `discard_pending`.
        let retired = DISCARDING_CHECKPOINT.with(Cell::get) == id.0;
        logging::info(
            "cache",
            &format!(
                "{SCHEMA} event=persistence_incomplete checkpoint_id={} tokens={tokens} reason={}",
                id.0,
                if retired { "retired".to_owned() } else { reason.to_string() }
            ),
        );
        return;
    }
    if state.catalog.is_none() {
        return;
    }
    // Rejoin its selection's partition before tracking: one pruned while
    // the write was queued registers again. When that does not fit, the
    // publication stays untracked, as after a failed track, and restart
    // recovers it.
    let tree = match partition
        .map(|partition| state.join(&model.identity, &model.digest, &model.components, &partition))
    {
        Some(Ok(tree)) => tree,
        Some(Err(_)) => return,
        None => None,
    };
    let Some(catalog) = state.catalog.as_mut() else {
        return;
    };
    let index = state.retention.index_mut();
    // Over the metadata allowance, older checkpoints retire first.
    let tracked = catalog.track(id, index, &mut |eviction| {
        log_disk_eviction(Some(eviction), "metadata");
        Ok(())
    });
    if tracked.is_err() {
        return;
    }
    if catalog.metadata_bytes() > catalog.metadata_allowance() {
        logging::warn(
            "cache",
            &format!(
                "{SCHEMA} event=disk_metadata_retirement_skipped metadata_bytes={} \
                 allowance_bytes={}",
                catalog.metadata_bytes(),
                catalog.metadata_allowance()
            ),
        );
    }
    let Some(description) = catalog.find(id) else {
        return;
    };
    let count = description.token_count();
    // Captures that inherit this write's chunks, written or not, now keep
    // it alone from eviction until they finish. A capture whose chunks it
    // wrote for a superseded ancestor pins it too. Optional: without the
    // pin, such a write fails, never publishes a missing chunk (Gufo
    // #1549).
    if let Ok(pin) = description.pin()
        && pin.is_active()
    {
        if let Some(coverage) = completed.as_ref().and_then(|c| c.shared_coverage()) {
            let mut hold = lock(&coverage.hold);
            let released = std::mem::replace(&mut hold.pins, vec![pin.clone()]);
            let pending = hold.pending.take();
            drop(hold);
            drop((released, pending));
        }
        let wrote = |dependencies: &[PersistenceDependency]| {
            dependencies.iter().any(|dependency| dependency.writer() == id)
        };
        for capture in state.pending_durable.iter().flatten() {
            let inherits = lock(&capture.cover).inherits.clone();
            if let Some(inherits) = inherits
                && wrote(&capture.dependencies)
            {
                lock(&inherits.hold).pins.push(pin.clone());
            }
        }
        for coverage in state.handed_over.iter().filter_map(Weak::upgrade) {
            if wrote(&coverage.provides) {
                lock(&coverage.hold).pins.push(pin.clone());
            }
        }
        state.handed_over.retain(|c| c.strong_count() != 0);
    }
    if let Some(completed) = &completed {
        for entry in &mut state.entries {
            if same_branch(&entry.branch, &completed.branch)
                && entry.durable.as_ref().is_none_or(|d| d.token_count() < count)
            {
                entry.durable = Some(description.clone());
            }
        }
    }
    let count = count as usize;
    let index = state.retention.index_mut();
    let tokens = description.tokens();
    let compatibility = tree.as_ref().map(|tree| tree.identity(&model.identity));
    let found = compatibility
        .map(|compatibility| {
            let input = description.manifest().input.clone();
            index.lookup(&PrefixQuery::new(compatibility.clone(), &tokens, input))
        })
        .and_then(|found| found.ok())
        .unwrap_or_default();
    let mut attached = false;
    for candidate in &found.candidates {
        if candidate.checkpoint.as_ref().is_some_and(|c| c.id() == id) {
            let _ = index.attach_durable(candidate.entry, description.clone());
            attached = true;
        }
    }
    if !attached && let Some(compatibility) = compatibility {
        let _ = index.insert_durable(compatibility, description.clone(), 0);
    }
    let prior = found
        .candidates
        .iter()
        .filter(|c| (c.boundary as usize) < count && published(c) && spaced_checkpoint(c))
        .map(|c| c.boundary as usize)
        .max()
        .unwrap_or(0);
    let purpose = description.manifest().purpose;
    let spacing_exempt =
        !spacing_source(purpose) || (was_demoted && prior != 0 && count - prior < disk_step);
    logging::info(
        "cache",
        &format!(
            "{SCHEMA} event=published tokens={} checkpoint_id={} purpose={} spacing_exempt={} \
             payload_bytes={}",
            count,
            id.0,
            purpose as u32,
            u8::from(spacing_exempt),
            payload_bytes(description.manifest())
        ),
    );
}

/// A fresh publication nonce for this server's file names.
fn random_nonce() -> Result<[u8; 16]> {
    let mut nonce = [0u8; 16];
    std::fs::File::open("/dev/urandom")
        .and_then(|mut file| file.read_exact(&mut nonce))
        .map_err(|_| Error::runtime("cannot obtain cache publication nonce"))?;
    Ok(nonce)
}

/// Serving state of the component cache for one runner.
pub struct ComponentTextCache<R: TextModelRunner> {
    shared: Arc<Shared<R>>,
}

impl<R: TextModelRunner> Drop for ComponentTextCache<R> {
    /// A frontier task holds the cache state until it ends: wait for it, so
    /// the state (its disk directory included) goes with this handle once no
    /// lease holds it either, as Gufo's teardown joins the task.
    fn drop(&mut self) {
        self.shared.join_frontier_workers();
    }
}

impl<R: TextModelRunner> ComponentTextCache<R> {
    /// Ledger room for index and request metadata when the RAM cache is
    /// off. It caps accounting only; the memory is not reserved.
    pub const OFF_METADATA_BYTES: usize = 64 << 20;

    /// Slots allocate under the larger of `ram_bytes` and `ceiling_bytes`, so
    /// a smaller budget does not refuse what they pin. The RAM limit then
    /// becomes the budget plus those pins, within the host ceiling. With
    /// `ram_enabled` false, `ram_bytes` is ignored: no checkpoint stays in
    /// RAM and no backing is committed, unless a disk cache needs some to
    /// stage captures.
    pub fn new(
        runner: Arc<R>,
        count: usize,
        ram_bytes: usize,
        disk: Option<&TextRunnerDiskCacheOptions>,
        automatic_ram: bool,
        ceiling_bytes: usize,
        ram_enabled: bool,
    ) -> Result<Self> {
        let slot_ceiling = ram_bytes.max(ceiling_bytes);
        let mut ram = ram_bytes;
        // Disk transfers lease one fixed pinned staging buffer: one piece for
        // writes, whose speed a larger piece does not change, and
        // DISK_RESTORE_READERS pieces that restores read in parallel. A
        // larger one only takes pinned RAM from the cache and the sessions.
        // Off disables
        // checkpoint retention, not metadata accounting (#934): disk recovery
        // and publication admit their bookkeeping from startup, and
        // persistence pins stay bounded by the disk-capture backing.
        let staging =
            if disk.is_some() { gufo_cache::streaming::DEFAULT_DISK_STAGING_BYTES } else { 0 };
        let ledger = ResourceLedger::new(if ram_enabled {
            ResourceLimits::new(slot_ceiling + staging, slot_ceiling, staging, slot_ceiling)
        } else {
            ResourceLimits::new(usize::MAX, usize::MAX, staging, DISK_ONLY_BACKING_BYTES)
        });
        // The backing's events (`backing_prepared`, ...) reach this log.
        gufo_core::text::set_cache_log(
            Arc::new(|line: &str| logging::info("cache", line)),
            Arc::new(|line: &str| logging::warn("cache", line)),
        );
        let mut resources = runner.create_cache_resources_for_sessions(&ledger, ram, count)?;
        let identity =
            crate::device_identity::on_this_device(resources.adapter.compatibility_identity());
        let index = PrefixIndex::new(&ledger)?;
        let mut retention = RetentionPolicy::new(
            &ledger,
            index,
            Some(Arc::new(Events)),
            RetentionPolicy::RECORD_LIMIT,
        )?;
        let metadata = ledger
            .reserve(ResourceCategory::Metadata, std::mem::size_of::<Shared<R>>())?
            .convert()?;
        let digest: CompatibilityDigest = Sha256::digest(&identity).into();
        let nonce = random_nonce()?;
        retention.index_mut().register(
            identity.clone(),
            resources.adapter.components(),
            Some(digest),
        )?;
        let mut store = None;
        // Recovered checkpoints hand their tokens straight to the catalog's
        // tries as the store decodes them; the catalog takes them over below.
        let mut recovered_tokens = None;
        if let Some(options) = disk {
            let row_bytes = minimum_staging_bytes(resources.adapter.components());
            // Writes move one staging piece at a time, whole rows per piece.
            if ledger.limits().staging_bytes.min(gufo_cache::streaming::DISK_STAGING_PIECE_BYTES)
                < row_bytes
            {
                return Err(Error::logic(format!(
                    "a {row_bytes}-byte cache row exceeds the disk staging piece"
                )));
            }
            if options.staging_capacity_bytes != 0 {
                logging::warn(
                    "cache",
                    &format!(
                        "{SCHEMA} event=option_ignored option=--cache-disk-staging-bytes \
                         requested_bytes={} staging_capacity_bytes={}",
                        options.staging_capacity_bytes,
                        ledger.limits().staging_bytes
                    ),
                );
            }
            // Take directory ownership before slots and backing commit, so a
            // second server fails without claiming its RAM budget first.
            // Disk checkpoint tokens live only in the catalog's and the
            // index's tries; publications release the store's copy once
            // indexed (Gufo #1329, #1476).
            let mut tokens = DiskCatalogTokens::new(&ledger);
            store = Some(Arc::new(DiskStore::open_with_token_storage(
                &ledger,
                &options.directory,
                options.capacity_bytes as u64,
                DiskTokenStorage::Separate,
                Some(&mut tokens.sink()),
            )?));
            recovered_tokens = Some(tokens);
        }
        let state = Arc::new(Mutex::new(State {
            retention,
            catalog: None,
            entries: (0..count).map(|_| Entry::default()).collect(),
            clock: 0,
            pending: (0..2 * PERSISTENCE_DEPTH).map(|_| None).collect(),
            pending_durable: (0..2 * PERSISTENCE_DEPTH).map(|_| None).collect(),
            restoring: Vec::new(),
            write_wakes: 0,
            queued_sequence: 0,
            handed_over: Vec::new(),
            selections: None,
        }));
        let demotion = Arc::new(Mutex::new(DemotionSlot::default()));
        let writer_idle_changed = Arc::new(Signal::new());
        let write_settled = Arc::new(std::sync::Condvar::new());
        let mut slots = Vec::with_capacity(count);
        for i in 0..count {
            let preservation = (resources.stream)()
                .ok_or_else(|| Error::runtime("component cache transfer pool exhausted"))?;
            let idle_state = state.clone();
            slots.push(LeasedSlot::new(
                &ledger,
                resources.adapter.clone(),
                preservation,
                SlotId(i as u64 + 1),
                Some(IdleSpillConfig {
                    piece_bytes: 1 << 20,
                    acquire_stream: resources.stream.clone(),
                    device_idle: Arc::new(move || lock(&idle_state).idle()),
                    reassignment_batch_size: resources.reassignment_batch_size,
                }),
            )?);
        }
        // Sessions that share their demand-mapped state (Gufo #715): learn
        // each session's account now, so admission can size and reclaim
        // state before a slot is chosen. Leasing an unused slot only creates
        // it.
        let mut accounts = vec![None; count];
        if gufo_mem::StateLedger::process().promise_cap() != 0 {
            for (slot, account) in slots.iter().zip(&mut accounts) {
                let lease = slot.acquire(None, &StopToken::none())?;
                *account = lease.slot()?.state_account();
            }
        }
        let mut automatic_bytes = 0;
        let mut max_bytes = 0;
        let mut slot_pinned_bytes = 0;
        let mut owned_manifest_bytes = 0;
        let mut pinned = 0;
        let mut limit = 0;
        let mut borrowable = 0;
        let mut own_grant = 0;
        if ram_enabled && resources.commit_backing.is_some() {
            let claim = runner.resource_claim();
            // The claim measures the host after the slots and disk recovery
            // allocated. Pinned slots sit above the cache budget; recovered
            // manifest vectors are already inside it. Compare only the
            // budget's remaining obligations with the remaining host
            // headroom: add both back, in full to the ceiling and half to
            // the automatic budget. Neither ledger reservations nor its
            // converted estimates establish materialized storage.
            pinned = resources.pinned_bytes.as_ref().map_or(0, |pinned| pinned());
            // Recovered tokens sit in the catalog's tries instead of
            // manifests.
            owned_manifest_bytes = match &store {
                Some(store) => store.owned_manifest_bytes()?.saturating_add(
                    recovered_tokens.as_ref().map_or(0, DiskCatalogTokens::token_bytes),
                ),
                None => 0,
            };
            let measured = claim.retained_snapshot_capacity_bytes.unwrap_or(0);
            let owned = pinned.saturating_add(owned_manifest_bytes);
            // Promised but unwritten session state the cache may borrow; its
            // pages go back to the sessions on demand. Zero without lending.
            borrowable = gufo_mem::StateLedger::process().borrowable_bytes();
            let automatic = measured.saturating_add(owned / 2).saturating_add(borrowable);
            let host_ceiling = claim.retained_snapshot_ceiling_bytes.unwrap_or(measured);
            let ceiling = host_ceiling.saturating_add(owned).saturating_add(borrowable);
            // A configured host reserve replaces the automatic cap: the cache
            // takes what the reserve leaves.
            automatic_bytes = if gufo_mem::host_reserve_configured() {
                automatic
            } else {
                TextRunnerRamCacheOptions::AUTOMATIC_MAX_BYTES.min(automatic)
            };
            // Staging is pinned host memory too, so the host keeps its
            // reserve only if both fit under the ceiling.
            let staging = ledger.limits().staging_bytes;
            let requested = ram;
            max_bytes = ceiling.saturating_sub(staging);
            ram = ram.min(max_bytes);
            if automatic_ram {
                ram = ram.min(automatic);
            }
            limit = ram.saturating_add(pinned).min(max_bytes).min(ledger.limits().ram_bytes);
            let charged = ledger.snapshot().ram_bytes;
            let granted = ram.min(limit.saturating_sub(pinned));
            // The same grant without borrowing: the cache's own share.
            if borrowable != 0 {
                let own_max = max_bytes.saturating_sub(borrowable);
                let mut own = requested.min(own_max);
                if automatic_ram {
                    own = own.min(automatic - borrowable);
                }
                let own_limit =
                    own.saturating_add(pinned).min(own_max).min(ledger.limits().ram_bytes);
                own_grant = own.min(own_limit.saturating_sub(pinned));
            }
            logging::info(
                "cache",
                &format!(
                    "{SCHEMA} event=ram_admission requested_bytes={requested} \
                     host_ceiling_bytes={host_ceiling}{} \
                     owned_manifest_bytes={owned_manifest_bytes} slot_pinned_bytes={pinned} \
                     staging_capacity_bytes={staging} ledger_ram_bytes={charged} \
                     borrowable_bytes={borrowable} \
                     proposed_grant_bytes={granted} additional_bytes={}",
                    ceiling_terms_text(claim.retained_snapshot_ceiling_bytes),
                    granted.saturating_sub(owned_manifest_bytes).saturating_add(staging)
                ),
            );
            // When the slots leave no RAM for the cache above the host
            // reserve, refuse the load with the remedies (#1053). An explicit
            // budget below the other charges is the operator's setting.
            let host_bound = automatic_ram || ram < requested;
            if max_bytes < charged || granted == 0 || (limit < charged && host_bound) {
                logging::warn(
                    "cache",
                    &format!(
                        "{SCHEMA} event=ram_cache_refused sessions={count} {}",
                        gufo_core::text::sample_host_memory().describe()
                    ),
                );
                return Err(Error::runtime(host_reserve_message(
                    count,
                    requested,
                    max_bytes.saturating_sub(pinned),
                )));
            }
            if limit < charged {
                return Err(Error::runtime(format!(
                    "--cache-ram-bytes {requested} is below the {charged} bytes the cache \
                     already holds for its sessions and metadata"
                )));
            }
        }
        let mut disk_backing = 0;
        let mut lender_grant = None;
        if !ram_enabled {
            // Only disk captures copy through backing, so without a disk
            // cache no pool exists.
            ram = if disk.is_some() { DISK_ONLY_BACKING_BYTES } else { 0 };
            disk_backing = ram;
            slot_pinned_bytes = resources.pinned_bytes.as_ref().map_or(0, |pinned| pinned());
            if let Some(commit) = resources.commit_backing.clone() {
                if ram != 0 {
                    // The staging backing is all the cache's own: no part
                    // of it stands for promised session state, and it lends
                    // no pages (Gufo #1260, #1272).
                    lender_grant = Some(LenderGrant::add(ram));
                    commit(ram)?;
                } else {
                    // No pool exists, so a payload allocation fails.
                    resources.prepare_prefill = None;
                    resources.prepare_capture = None;
                    resources.await_capture = None;
                    resources.can_capture = None;
                    resources.allocate = Arc::new(|_| Err(gufo_cache::Error::Exhausted));
                }
            }
        } else if let Some(commit) = resources.commit_backing.clone() {
            let staging = ledger.limits().staging_bytes;
            ledger.constrain_limits(ResourceLimits::new(limit + staging, limit, staging, limit))?;
            ram = ram.min(limit.saturating_sub(pinned));
            // Cache pages up to the grant it would have had without
            // borrowing are its own; only those beyond it stand for
            // promised session state. The backing reads it while
            // committing.
            lender_grant =
                Some(LenderGrant::add(if borrowable != 0 { own_grant.min(ram) } else { ram }));
            commit(ram)?;
            slot_pinned_bytes = pinned;
        } else {
            // Slots allocated under the host ceiling; return to the budget.
            let staging = ledger.limits().staging_bytes;
            ledger.constrain_limits(ResourceLimits::new(ram + staging, ram, staging, ram))?;
        }
        let budget = if ram_enabled { ram } else { 0 };
        let mut streaming = None;
        let mut queue = None;
        let mut disk_reclamation = None;
        let mut disk_capacity = 0;
        let mut disk_step = 0;
        let mut disk_max_age = None;
        // RAM that disk checkpoint metadata may hold
        // (`disk_metadata_allowance`); none without a disk cache.
        let mut disk_metadata_allowance = usize::MAX;
        if let (Some(options), Some(store)) = (disk, &store) {
            {
                let mut guard = lock(&state);
                let st = &mut *guard;
                let testing = DISK_METADATA_TESTING.with(|testing| testing.borrow().clone());
                disk_metadata_allowance = testing.as_ref().map_or_else(
                    || gufo_cache::disk::disk_metadata_allowance(budget),
                    |testing| testing.allowance_bytes,
                );
                // A reuse stays recent for one disk budget of admitted
                // bytes.
                let mut catalog = DiskCatalog::open(
                    &ledger,
                    store.clone(),
                    st.retention.index_mut(),
                    options.capacity_bytes as u64,
                    disk_metadata_allowance,
                    recovered_tokens.as_mut(),
                    DISK_CLOCK_TESTING.with(|testing| testing.borrow().clone()),
                )?;
                drop(recovered_tokens.take());
                if let Some(recovered) = testing.as_ref().and_then(|t| t.recovered.as_ref()) {
                    recovered(store);
                }
                // What is too old leaves before either trim ranks what is
                // left, and before indexing, like the metadata trim below;
                // orphan reclamation has not started yet.
                disk_max_age = options.max_age;
                if let Some(max_age) = disk_max_age {
                    retire_aged_disk(&mut catalog, st.retention.index_mut(), max_age)?;
                }
                // Recovered checkpoints over the allowance retire before
                // indexing, so their index records are never charged;
                // orphan reclamation has not started yet, so no wait is
                // needed.
                let evicted = catalog.fit_metadata(st.retention.index_mut(), &mut |eviction| {
                    log_disk_eviction(Some(eviction), "metadata");
                    Ok(())
                })?;
                if evicted != 0 {
                    logging::info(
                        "cache",
                        &format!(
                            "{SCHEMA} event=disk_evicted reason=metadata entries={evicted} \
                             metadata_bytes={} allowance_bytes={disk_metadata_allowance}",
                            catalog.metadata_bytes()
                        ),
                    );
                }
                if catalog.metadata_bytes() > disk_metadata_allowance {
                    logging::warn(
                        "cache",
                        &format!(
                            "{SCHEMA} event=disk_over_metadata_allowance metadata_bytes={} \
                             allowance_bytes={disk_metadata_allowance}",
                            catalog.metadata_bytes()
                        ),
                    );
                }
                for durable in store.entries() {
                    let manifest = durable.manifest();
                    ExecutionHistory::observe_durable_id(manifest.checkpoint)?;
                    // The model's checkpoints and its selections' (Gufo
                    // #1536), each in its own tree.
                    let Some(tree) = st.join(
                        &identity,
                        &digest,
                        resources.adapter.components(),
                        &manifest.compatibility,
                    )?
                    else {
                        continue;
                    };
                    // The store holds no recovered tokens: rebuild each from
                    // the catalog's trie, one checkpoint at a time.
                    let id = manifest.checkpoint;
                    let compatibility = tree.identity(&identity);
                    let index = st.retention.index_mut();
                    catalog.visit_tokens(id, &mut |tokens| {
                        if let Some(description) = catalog.find(id) {
                            let _ =
                                index.insert_durable_tokens(compatibility, description, tokens, 0);
                        }
                    })?;
                }
                st.catalog = Some(catalog);
            }
            let mut stream_store = StreamedStore::new(
                &ledger,
                store.clone(),
                ledger.limits().staging_bytes,
                resources.staging.clone(),
                resources.stream.clone(),
            )?;
            stream_store.set_stream_classes(
                resources.background_stream.clone(),
                resources.restore_stream.clone(),
            );
            let stream_store = Arc::new(stream_store);
            disk_capacity = options.capacity_bytes;
            disk_step = options.min_checkpoint_step_tokens;
            store.reclaim_orphans()?;
            if store.stats().managed_bytes > disk_capacity as u64 {
                // A lowered --cache-disk-bytes keeps its meaning: reclaim
                // orphans and temporaries first, then evict the oldest
                // checkpoints by creation (startup has no use history).
                store.wait_for_reclamation()?;
                let mut evicted = 0;
                while store.stats().managed_bytes > disk_capacity as u64 {
                    let mut guard = lock(&state);
                    let st = &mut *guard;
                    let Some(catalog) = st.catalog.as_mut() else {
                        break;
                    };
                    if catalog.evict_one(st.retention.index_mut(), None)?.is_none() {
                        break;
                    }
                    evicted += 1;
                }
                let managed = store.stats().managed_bytes;
                let fields = format!(" managed_bytes={managed} capacity_bytes={disk_capacity}");
                if evicted != 0 {
                    logging::info(
                        "cache",
                        &format!(
                            "{SCHEMA} event=disk_evicted reason=budget entries={evicted}{fields}"
                        ),
                    );
                }
                if managed > disk_capacity as u64 {
                    logging::warn("cache", &format!("{SCHEMA} event=disk_over_budget{fields}"));
                }
            }
            let idle_state = state.clone();
            let completed_state = state.clone();
            let completed_model = ModelTree {
                identity: identity.clone(),
                digest,
                components: resources.adapter.components().to_vec(),
            };
            let completed_store = store.clone();
            let reclaim_state = state.clone();
            let reclamation = Arc::new(DiskReclamation {
                store: store.clone(),
                failure_logged: AtomicBool::new(false),
            });
            let completed_reclamation = reclamation.clone();
            let reclaim_reclamation = reclamation.clone();
            disk_reclamation = Some(reclamation);
            // The writer does not yield to a slot that is busy only because
            // an acquire waits for its writes, but still yields to other busy
            // sessions, as long as it would without the wait: decoders
            // running beside the wait keep their pace. The yield window
            // starts when the writer takes a job, so the awaited write, and
            // each one queued ahead of it, may still yield its full window
            // to other busy sessions: under concurrent decode, a wait with a
            // shorter limit may time out, inline ones included, though those
            // sessions cannot step then. Idle preservation of other slots
            // still pauses while the waiting slot is busy: at most
            // `WRITE_WAIT_CAP`, and resuming it would compete with the write
            // (Gufo #1480).
            let mut config = PersistenceQueueConfig::new(
                PERSISTENCE_DEPTH,
                ram.max(1),
                Arc::new(move || lock(&idle_state).writer_idle()),
                writer_idle_changed.clone(),
            );
            if let Some(limit) = PERSISTENCE_YIELD_TESTING.with(Cell::get) {
                config.yield_limit = limit;
            }
            let completed_step = options.min_checkpoint_step_tokens;
            let completed_demotion = demotion.clone();
            let completed_settled = write_settled.clone();
            config.completed = Some(Arc::new(move |id, outcome| {
                persistence_completed(
                    &completed_state,
                    &completed_store,
                    &completed_reclamation,
                    &completed_demotion,
                    &completed_model,
                    completed_step,
                    id,
                    outcome,
                );
                // Wake acquires waiting for this write after it left
                // `pending_durable` and, on success, was tracked and indexed.
                completed_settled.notify_all();
            }));
            config.reclaim = Some(Arc::new(move |manifest: &DiskManifest| {
                // A checkpoint larger than the entire disk budget cannot be
                // admitted by deleting other conversations.
                if payload_bytes(manifest) > disk_capacity {
                    return false;
                }
                // Startup reclamation holds the store lock asynchronously and
                // eviction only tries that lock; join it once a write needs
                // room.
                reclaim_reclamation.wait();
                let mut guard = lock(&reclaim_state);
                let st = &mut *guard;
                // Admission keeps the just-published, never-read ancestors
                // this write extends (Gufo #1549).
                match st.catalog.as_mut() {
                    Some(catalog) => catalog
                        .evict_one(st.retention.index_mut(), Some(manifest))
                        .map(|eviction| log_disk_eviction(eviction.as_ref(), "admission"))
                        .unwrap_or(false),
                    None => false,
                }
            }));
            queue = Some(PersistenceQueue::new(&ledger, stream_store.clone(), config)?);
            streaming = Some(stream_store);
            if ram_enabled {
                // Pressure may queue one RAM-only victim for disk from its
                // retained payload; grid checkpoints stay in RAM. A RAM copy
                // of a disk checkpoint, such as the one a disk restore
                // captures again, is already on disk (`OnDisk`): demoting it
                // would write it again and pin its backing until that write
                // ends, so the byte pressure that evicts it would free
                // nothing meanwhile. The disk copy must have the same
                // purpose: disk eviction takes a superseded generated copy
                // first and keeps a learned one as a fork, so a twin of
                // another purpose could lose the boundary that demotion
                // would have kept. The query charges nothing, since pressure
                // runs it on a full ledger (Gufo #1479).
                let slot = demotion.clone();
                lock(&state).retention.set_demotion(Some(Box::new(
                    move |checkpoint: Arc<Checkpoint>, index: &PrefixIndex| {
                        let mut slot = lock(&slot);
                        if slot.id == CheckpointId::default()
                            && checkpoint.purpose() != CheckpointPurpose::Grid
                            && !index.has_durable_copy(&checkpoint)
                        {
                            slot.id = checkpoint.id();
                            slot.checkpoint = Some(checkpoint);
                        }
                    },
                )));
            }
        }
        if ram_enabled && !automatic_ram {
            warn_budget_below_context(
                resources.adapter.components(),
                runner.descriptor().max_context as usize,
                budget,
            );
        }
        logging::info(
            "cache",
            &format!(
                "{SCHEMA} event=configured sessions={count} snapshot_entries=128 \
                 capacity_bytes={budget} staging_capacity_bytes={} automatic_bytes={automatic_bytes} \
                 max_bytes={max_bytes} disk_capacity_bytes={disk_capacity} \
                 disk_metadata_allowance_bytes={} \
                 slot_pinned_bytes={slot_pinned_bytes} owned_manifest_bytes={owned_manifest_bytes} \
                 ram_cache={} disk_backing_bytes={disk_backing} borrowable_bytes={borrowable} \
                 own_grant_bytes={}",
                ledger.limits().staging_bytes,
                // Zero: no allowance (no disk cache, or the RAM cache is
                // off).
                if disk_metadata_allowance == usize::MAX { 0 } else { disk_metadata_allowance },
                if ram_enabled { "on" } else { "off" },
                lender_grant.as_ref().map_or(0, |grant| grant.0),
            ),
        );
        let shared = Arc::new(Shared {
            queue,
            disk_reclamation,
            streaming,
            state,
            frontier_ready: std::sync::Condvar::new(),
            write_settled,
            submission: Mutex::new(()),
            other_write_wait_cap: WRITE_WAIT_TESTING
                .with(Cell::get)
                .unwrap_or(OTHER_WRITE_WAIT_CAP),
            demotion,
            slots,
            _disk: store,
            resources,
            runner,
            identity,
            digest,
            nonce,
            disk_step,
            disk_max_age,
            budget,
            ram_enabled,
            disk_backing,
            writer_idle_changed,
            ledger,
            _metadata: metadata,
            host_pressure_reported: AtomicBool::new(false),
            pending_capture_bytes: AtomicUsize::new(0),
            warmups: Mutex::new(Vec::new()),
            state_sheds: AtomicUsize::new(0),
            _lender_grant: lender_grant,
            accounts,
        });
        // Sessions that need pages back while the host is at its floor evict
        // checkpoints here, as capture pressure does: the state pool's
        // thread then maps the freed pages into the session (no new
        // memory). The eviction holds the cache weakly: it ends with it.
        if ram_enabled && let Some(set_shed) = &shared.resources.set_shed {
            let cache = Arc::downgrade(&shared);
            set_shed(Some(Arc::new(move || {
                let Some(shared) = cache.upgrade() else {
                    return false;
                };
                shared.discard_unused_frontier_writes();
                let reclaimed = {
                    let mut guard = lock(&shared.state);
                    let state = &mut *guard;
                    let mut request = RetentionRequest::new(&[], Vec::new(), Vec::new());
                    request.protected_checkpoints = &state.restoring;
                    state.retention.reclaim(&request)
                };
                shared.drain_demotion();
                if reclaimed {
                    shared.state_sheds.fetch_add(1, Ordering::Relaxed);
                }
                reclaimed
            })));
        }
        Ok(Self { shared })
    }

    /// A lease on one slot for `prompt`, restoring the deepest usable
    /// checkpoint; `None` when cancelled before admission.
    #[allow(clippy::too_many_arguments)]
    pub fn acquire(
        &self,
        prompt: &[Token],
        cancelled: Option<&CancellationCheck>,
        context: Option<Arc<R::PromptContext>>,
        reuse: bool,
        stable: usize,
        stop_at_eos: bool,
        persist: bool,
    ) -> Result<Option<ComponentLease<R>>> {
        self.acquire_restoring(
            prompt,
            cancelled,
            context,
            reuse,
            stable,
            stop_at_eos,
            persist,
            None,
        )
    }

    /// [`acquire`](Self::acquire) whose restore runs its copies through
    /// `run_copies` when given.
    #[allow(clippy::too_many_arguments)]
    pub fn acquire_restoring(
        &self,
        prompt: &[Token],
        cancelled: Option<&CancellationCheck>,
        context: Option<Arc<R::PromptContext>>,
        reuse: bool,
        stable: usize,
        stop_at_eos: bool,
        persist: bool,
        run_copies: Option<RestoreRunner<'_>>,
    ) -> Result<Option<ComponentLease<R>>> {
        self.acquire_claiming(
            prompt,
            cancelled,
            context,
            reuse,
            stable,
            stop_at_eos,
            persist,
            run_copies,
            None,
            0,
            true,
            &RequestLora::default(),
        )
    }

    /// [`acquire_restoring`](Self::acquire_restoring) whose session claims
    /// `state`'s tokens from the shared state budget
    /// ([`StateAccount::claim`]), drawing on its reservation first, before a
    /// restore or prefill writes them (Gufo #715). Refused when the budget
    /// cannot cover them; the scheduler reserves first, so it does not.
    ///
    /// A restore's copies run through `run_copies` only when
    /// [`restores_beside_decode`](Self::restores_beside_decode); a wait for
    /// disk writes that read the slot in place runs through it whenever
    /// given, since it touches no stream, and calls `cancelled` on the
    /// thread that runs it, not only on the caller's. That wait skips
    /// `waited_checkpoint`, a write the caller already waited for as long as
    /// it is worth; 0 skips none (Gufo #1480).
    ///
    /// Without `capture` the lease is read-only (`cache_capture: false`,
    /// Gufo #1773): it restores as any other but captures nothing, and it
    /// does not continue another session's idle live frontier in place,
    /// which it would discard on release, unless it takes that frontier's
    /// slot cold anyway or its reservation was credited with it.
    ///
    /// An adapted request (`lora`, Gufo #1536) registers its selection's
    /// partition and looks up, restores, captures and keeps its frontier
    /// there alone, keyed by its selection's inputs; the lease installs the
    /// selection, or stock, on the state after its prompt context.
    #[allow(clippy::too_many_arguments)]
    pub fn acquire_claiming(
        &self,
        prompt: &[Token],
        cancelled: Option<&CancellationCheck>,
        context: Option<Arc<R::PromptContext>>,
        reuse: bool,
        stable: usize,
        stop_at_eos: bool,
        persist: bool,
        mut run_copies: Option<RestoreRunner<'_>>,
        state: Option<StateClaim<'_>>,
        waited_checkpoint: u64,
        capture: bool,
        lora: &RequestLora,
    ) -> Result<Option<ComponentLease<R>>> {
        let is_cancelled = || cancelled.is_some_and(|check| check());
        if is_cancelled() {
            return Ok(None);
        }
        let shared = &self.shared;
        let input = request_inputs(prompt.len(), context.as_deref(), lora)?;
        let (claim, pinned_slot) = match state {
            Some(StateClaim { tokens, reservation, pinned_slot }) => {
                (Some((tokens, reservation)), Some(pinned_slot))
            }
            None => (None, None),
        };
        let Some((found, index, mut live, reply_starts, reply_ends, common, history, adapted)) =
            self.select_entry(
                prompt,
                &input,
                reuse,
                stable,
                cancelled,
                run_copies.as_mut(),
                waited_checkpoint,
                pinned_slot,
                capture,
                lora.selection(),
            )?
        else {
            return Ok(None);
        };
        // Restore copies go beside decoders only on streams decode cannot
        // hold up; a wait for disk writes touches none (`await_writes`).
        let run_copies = run_copies.filter(|_| shared.resources.restore_beside_decode);
        // The slot's last frontier capture has ended (admission waited for
        // it); reap its thread before taking the slot.
        let worker = lock(&shared.state).entries[index].frontier_worker.take();
        if let Some(worker) = worker {
            let _ = worker.join();
        }
        let cold = live.is_none();
        let slot = match shared.slots[index].acquire(live, &StopToken::none()) {
            Ok(slot) => slot,
            Err(error) => {
                let mut state = lock(&shared.state);
                let entry = &mut state.entries[index];
                entry.history = history;
                entry.busy = false;
                shared.writer_idle_changed.notify();
                return Err(error.into());
            }
        };
        if cold {
            shared.discard_retired_writes(index);
        }
        let edit_metadata = match shared.ledger.reserve(
            ResourceCategory::Metadata,
            RetentionPolicy::RECORD_LIMIT * std::mem::size_of::<CheckpointId>(),
        ) {
            Ok(mut reservation) => reservation.convert(),
            Err(error) => Err(error),
        };
        let mut lease = ComponentLease {
            shared: shared.clone(),
            index,
            slot: Some(slot),
            history,
            input,
            adapted,
            prompt: prompt.to_vec(),
            cached: 0,
            restored: 0,
            remapped: 0,
            stable,
            capture_boundary: 0,
            disk_grid: 0,
            pending_capture: 0,
            restore_time: 0.0,
            disk_hit: false,
            active: true,
            preserve_source: false,
            persist,
            capture,
            generated_frontier: false,
            source: CheckpointId::default(),
            edit_boundaries: Vec::with_capacity(RetentionPolicy::RECORD_LIMIT),
            _edit_metadata: ResourceCharge::default(),
            purpose: SnapshotPurpose::Continuation,
            capture_tokens: Vec::new(),
            reply_starts: Vec::new(),
            reply_ends: Vec::new(),
            lookup_result: ContinuationLookup::default(),
            metrics: ComponentCacheMetrics::default(),
            account: None,
        };
        lease._edit_metadata = edit_metadata?;
        // Claim the request's tokens before a restore or prefill writes
        // them. An older frontier's need falls to them; its pages past them
        // stay charged until reclaimed.
        if let Some((tokens, reservation)) = claim.filter(|&(tokens, _)| tokens != 0)
            && let Some(account) = shared.accounts[index].clone()
        {
            if !account.claim(tokens, Some(reservation)) {
                return Err(Error::runtime(STATE_MEMORY_SHORT));
            }
            let _ = account.set_need(tokens);
            lease.account = Some(account);
        }
        // Any error from here invalidates the lease (its drop).
        lease.prepare(
            &found,
            &mut live,
            reply_starts,
            reply_ends,
            common,
            context,
            lora,
            reuse,
            cancelled,
            stop_at_eos,
            run_copies,
        )?;
        Ok(Some(lease))
    }

    /// Picks the slot of an exact live continuation, or a cold slot, and
    /// marks it busy (the selection of `Acquire`). Taking a slot cold fails
    /// disk writes that read its rows in place: it waits once for those
    /// worth it ([`Shared::await_writes`]), then selects again. A request
    /// whose reservation pinned a slot ([`SlotPin`]) takes that one, which
    /// no other request takes meanwhile, and lets go of the pin (Gufo
    /// #1716). A non-empty `selection` registers its partition first and
    /// selects in its tree; the entry and the returned partition keep it.
    #[allow(clippy::type_complexity, clippy::too_many_arguments)]
    fn select_entry(
        &self,
        prompt: &[Token],
        input: &CacheInput,
        reuse: bool,
        stable: usize,
        cancellation: Option<&CancellationCheck>,
        mut run_copies: Option<&mut RestoreRunner<'_>>,
        waited_checkpoint: u64,
        pinned_slot: Option<&mut Option<SlotPin>>,
        capture: bool,
        selection: &[u8],
    ) -> Result<
        Option<(
            PrefixLookup,
            usize,
            Option<BorrowedLocation>,
            Vec<usize>,
            Vec<usize>,
            usize,
            Option<ExecutionHistory>,
            Option<Arc<Partition>>,
        )>,
    > {
        let shared = &self.shared;
        let cancelled = || cancellation.is_some_and(|check| check());
        let pinned = pinned_slot.as_deref().and_then(Option::as_ref).map(|pin| pin.slot);
        let mut guard = lock(&shared.state);
        let adapted = if selection.is_empty() {
            None
        } else {
            let digest = SelectionPartitions::digest_for(&shared.digest, selection);
            Some(shared.register(&mut guard, &digest)?)
        };
        let compatibility = shared.compatibility(adapted.as_deref());
        let mut awaited = false;
        let (found, index, live, common) = loop {
            // A frontier capture after a commit runs alone on the device;
            // admission waits for it, then selects under the same lock.
            guard = shared
                .frontier_ready
                .wait_while(guard, |st| st.entries.iter().any(|entry| entry.frontier_active))
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if cancelled() {
                return Ok(None);
            }
            let st = &mut *guard;
            if let Some(catalog) = st.catalog.as_mut() {
                catalog.reconcile(st.retention.index_mut());
            }
            let found = st.index().lookup(&PrefixQuery {
                compatibility: compatibility.clone(),
                tokens: prompt,
                input: input.clone(),
                stable_prefix_tokens: stable as Rows,
                reuse,
            })?;
            // A miss reports how far a stored prompt agreed, so an empty cache
            // can be told apart from one holding only incompatible boundaries.
            let mut common = 0;
            if reuse && found.selected.is_none() {
                common = st.index().common_prefix_tokens(&PrefixQuery {
                    compatibility: compatibility.clone(),
                    tokens: prompt,
                    input: input.clone(),
                    stable_prefix_tokens: 0,
                    reuse: true,
                })? as usize;
            }
            let mut selected = None;
            let mut live = None;
            if let Some(slot) = pinned {
                if !st.entries[slot].busy {
                    selected = Some(slot);
                    live = found
                        .selected
                        .as_ref()
                        .and_then(|s| s.live)
                        .filter(|location| location.slot.0 as usize - 1 == slot);
                }
            } else if let Some(location) =
                found.selected.as_ref().and_then(|s| s.live).filter(|_| capture)
            {
                // A read-only lease keeps no frontier when it ends, so
                // continuing an idle one in place would discard that
                // session's live state.
                let index = location.slot.0 as usize - 1;
                if !st.entries[index].busy && !st.entries[index].reserved {
                    selected = Some(index);
                    live = Some(location);
                }
            }
            if selected.is_none() {
                // A frontier far beyond every checkpoint of its prompt is the
                // only copy of that work: take it last. Then completed
                // preservation first: it needs no foreground copy. Among those,
                // a live frontier holds generated tokens no checkpoint covers,
                // such as the tool call the next turn replays. Take a slot
                // without one, then a shallow frontier before a deep one, then
                // the least recently used.
                let has_checkpoint = |entry: &Entry, minimum: usize| {
                    st.index()
                        .has_checkpoint(
                            &shared.query(
                                shared.compatibility(entry.adapted.as_deref()),
                                &entry.live_tokens,
                                entry.live_input.clone(),
                            ),
                            minimum as Rows,
                        )
                        .unwrap_or(false)
                };
                type Rank = ColdRank;
                let rank = |i: usize| -> Rank { shared.cold_rank(st, i) };
                let mut selected_rank: Option<Rank> = None;
                for i in 0..st.entries.len() {
                    if st.entries[i].busy || st.entries[i].reserved {
                        continue;
                    }
                    let Some(current) = selected else {
                        selected = Some(i);
                        continue;
                    };
                    let current_rank = *selected_rank.get_or_insert_with(|| rank(current));
                    let candidate_rank = rank(i);
                    if candidate_rank < current_rank {
                        selected = Some(i);
                        selected_rank = Some(candidate_rank);
                    }
                }
                // Keep ordinary cold selection unchanged. Only a cancelled
                // executor with outstanding work needs an alternative.
                if let Some(current) = selected
                    && !shared.slots[current].execution_complete()
                {
                    let current_rank = *selected_rank.get_or_insert_with(|| rank(current));
                    let mut ready: Option<(usize, Rank)> = None;
                    for i in 0..st.entries.len() {
                        let candidate = &st.entries[i];
                        if i == current
                            || candidate.busy
                            || candidate.reserved
                            || !shared.slots[i].execution_complete()
                        {
                            continue;
                        }
                        let candidate_rank = rank(i);
                        // A ready slot must not sacrifice uncovered work or
                        // introduce foreground preservation. Keep a deep
                        // generated tail unless an exact checkpoint or another
                        // idle live copy still covers it.
                        let live_copy = || {
                            candidate.history.as_ref().is_some_and(|history| {
                                st.entries.iter().enumerate().any(|(j, other)| {
                                    j != i
                                        && !other.busy
                                        && !other.reserved
                                        && other.live.is_some()
                                        && other
                                            .history
                                            .as_ref()
                                            .is_some_and(|h| h.lineage() == history.lineage())
                                        && other.live_input == candidate.live_input
                                        && other.live_tokens == candidate.live_tokens
                                })
                            })
                        };
                        if (candidate_rank.0, candidate_rank.1) > (current_rank.0, current_rank.1)
                            || (candidate.live.is_some()
                                && candidate.live_tokens.len() >= UNCOVERED_TOKENS
                                && !has_checkpoint(candidate, candidate.live_tokens.len())
                                && !live_copy())
                        {
                            continue;
                        }
                        if ready.is_none_or(|(_, ready_rank)| candidate_rank < ready_rank) {
                            ready = Some((i, candidate_rank));
                        }
                    }
                    if let Some((i, _)) = ready {
                        selected = Some(i);
                    }
                }
                // A read-only lease that takes the frontier it matches cold
                // would discard it anyway: continue it in place instead of
                // recomputing.
                if !capture
                    && let Some(location) = found.selected.as_ref().and_then(|s| s.live)
                    && selected == Some(location.slot.0 as usize - 1)
                {
                    live = Some(location);
                }
            }
            let Some(index) = selected else {
                return Err(Error::runtime("slot busy"));
            };
            // Taking this slot cold fails disk writes that read its rows in
            // place. Wait once for those worth it, with only `busy` set, so
            // a cancelled or timed-out wait leaves the frontier usable; then
            // select again, finding what they published. Only once: should
            // reselection pick another slot whose writes read it in place,
            // they fail unawaited rather than stall admission again.
            if live.is_some() || awaited {
                break (found, index, live, common);
            }
            // Waiting is optional: without a lookup or estimate, proceed.
            let query = PrefixQuery {
                compatibility: compatibility.clone(),
                tokens: prompt,
                input: input.clone(),
                stable_prefix_tokens: stable as Rows,
                reuse,
            };
            let wait =
                shared.awaited_writes(st, index, query, &found, waited_checkpoint).ok().flatten();
            let Some(wait) = wait else {
                break (found, index, live, common);
            };
            awaited = true;
            let (relocked, proceed) =
                shared.await_writes(guard, index, &wait, cancellation, run_copies.as_deref_mut());
            guard = relocked;
            if !proceed {
                return Ok(None);
            }
        };
        let st = &mut *guard;
        if let Some(pin) = pinned_slot.and_then(Option::take) {
            st.entries[pin.slot].reserved = false;
            pin.disarm();
        }
        st.clock += 1;
        let clock = st.clock;
        let live_index = st.entries[index].live.take();
        if let Some(id) = live_index {
            st.retention.index_mut().erase(id);
        }
        let entry = &mut st.entries[index];
        entry.busy = true;
        entry.used = clock;
        entry.adapted = adapted.clone();
        if live.is_none() {
            entry.branch = Some(Arc::new(0));
            entry.durable = None;
        }
        entry.live_tokens.clear();
        let (reply_starts, reply_ends) = if live.is_some() {
            (std::mem::take(&mut entry.reply_starts), std::mem::take(&mut entry.reply_ends))
        } else {
            entry.reply_starts.clear();
            entry.reply_ends.clear();
            (Vec::new(), Vec::new())
        };
        let history = entry.history.take();
        Ok(Some((found, index, live, reply_starts, reply_ends, common, history, adapted)))
    }

    /// When the checkpoint [`acquire`](Self::acquire) would select for
    /// `prompt` is only on disk, starts reading its files into the page
    /// cache on a worker and returns a flag set when that finishes (Gufo
    /// `WarmDisk`). `None` when there is nothing to read, when the read
    /// would take free pages the host keeps
    /// ([`gufo_mem::host_free_floor_bytes`]), or when the restore would
    /// take `beside_after` or longer: the caller then copies it beside
    /// running work ([`RestoreRunner`]), which reads it there. Only the
    /// tree of `lora`'s selection counts (Gufo #1536).
    pub fn warm_disk(
        &self,
        prompt: &[Token],
        context: Option<&R::PromptContext>,
        lora: &RequestLora,
        stable: usize,
        beside_after: std::time::Duration,
    ) -> Option<Arc<AtomicBool>> {
        let shared = &self.shared;
        let disk = shared._disk.clone()?;
        shared.streaming.as_ref()?;
        let input = request_inputs(prompt.len(), context, lora).ok()?;
        let (id, boundary, bytes) = {
            let state = lock(&shared.state);
            let compatibility = shared.tree_of(&state, lora.selection())?;
            let found = state
                .index()
                .lookup(&PrefixQuery {
                    compatibility: compatibility.clone(),
                    tokens: prompt,
                    input,
                    stable_prefix_tokens: stable as Rows,
                    reuse: true,
                })
                .ok()?;
            let selected = found.selected.as_ref()?;
            if selected.live.is_some() || selected.checkpoint.is_some() {
                return None;
            }
            let manifest = selected.durable.as_ref()?.manifest();
            (manifest.checkpoint, selected.boundary, payload_bytes(manifest) as u64)
        };
        // A restore at least this long copies beside running work, which
        // reads its files there.
        if restore_estimate(bytes as usize, true) >= beside_after {
            logging::info(
                "cache",
                &format!("{SCHEMA} event=disk_warm skipped=beside tokens={boundary} bytes={bytes}"),
            );
            return None;
        }
        let mut warmups = lock(&shared.warmups);
        warmups.retain(|warmup| !warmup.done.load(Ordering::Acquire));
        let mut reading = 0u64;
        for warmup in warmups.iter() {
            if warmup.id == id {
                return Some(warmup.done.clone());
            }
            reading += warmup.bytes;
        }
        // Page cache read into the free pages the host keeps would make the
        // kernel reclaim and compact beside running work.
        let free = gufo_mem::host_free_bytes();
        let floor = gufo_mem::host_free_floor_bytes();
        if free < floor || free - floor < reading + bytes {
            logging::info(
                "cache",
                &format!(
                    "{SCHEMA} event=disk_warm skipped=floor tokens={boundary} bytes={bytes} \
                     free_bytes={free} floor_bytes={floor}"
                ),
            );
            return None;
        }
        // The restore after this read is captured in full: commit its
        // backing while the request waits, not in its capture beside running
        // decodes. Restores still reading, and restored ones not captured
        // yet, are captured too, so ask for all of them.
        if let Some(prepare) = &shared.resources.prepare_capture {
            prepare(
                shared.pending_capture_bytes.load(Ordering::Acquire) + (reading + bytes) as usize,
            );
        }
        let done = Arc::new(AtomicBool::new(false));
        let stop = StopSource::new();
        let thread = {
            let (done, token) = (done.clone(), stop.token());
            std::thread::Builder::new()
                .name("cache-disk-warm".into())
                .spawn(move || warm_checkpoint(&disk, id, boundary, &token, &done))
                .ok()?
        };
        warmups.push(Warmup { id, bytes, done: done.clone(), stop, thread: Some(thread) });
        Some(done)
    }

    /// Whether restores copy where decode work cannot hold them up, and so
    /// may run beside decode
    /// ([`ComponentCacheResources::restore_beside_decode`]).
    pub fn restores_beside_decode(&self) -> bool {
        self.shared.resources.restore_beside_decode
    }

    /// Waits until no frontier capture after a commit runs, as admission
    /// does; its disk write, if any, is queued then. For tests that model a
    /// client's gap between turns.
    pub fn await_frontier_captures(&self) {
        let shared = &self.shared;
        let _ready = shared
            .frontier_ready
            .wait_while(lock(&shared.state), |st| {
                st.entries.iter().any(|entry| entry.frontier_active)
            })
            .unwrap_or_else(PoisonError::into_inner);
    }

    /// Wakes acquires waiting for disk writes that read their slot in place
    /// ([`acquire_claiming`](Self::acquire_claiming)) to check their
    /// cancellation again. The wait does not poll it, so whoever cancels a
    /// waiting admission calls this, as the scheduler does between the
    /// decode rounds it runs beside the wait.
    pub fn wake_write_waits(&self) {
        lock(&self.shared.state).write_wakes += 1;
        self.shared.write_settled.notify_all();
    }

    /// A disk job writing a prefix of the prompt much deeper than any
    /// restorable boundary; admission may wait for it. A nonzero checkpoint
    /// ID follows that one job. Only jobs of `lora`'s selection count, also
    /// once its tree is gone; their digests are compared before their
    /// inputs (Gufo #1536).
    pub fn pending_publication(
        &self,
        prompt: &[Token],
        context: Option<&R::PromptContext>,
        lora: &RequestLora,
        checkpoint_id: u64,
    ) -> Option<PendingPublication> {
        let shared = &self.shared;
        shared.queue.as_ref()?;
        let input = request_inputs(prompt.len(), context, lora).ok()?;
        let alignment = shared.alignment();
        let digest = SelectionPartitions::digest_for(&shared.digest, lora.selection());
        let state = lock(&shared.state);
        let found = match shared.identity_of(&state, &digest) {
            Some(compatibility) => state
                .index()
                .lookup(&PrefixQuery {
                    compatibility: compatibility.clone(),
                    tokens: prompt,
                    input: input.clone(),
                    stable_prefix_tokens: 0,
                    reuse: true,
                })
                .ok()?,
            None => PrefixLookup::default(),
        };
        let best = found.selected.as_ref().map_or(0, |s| s.boundary as usize);
        let mut selected: Option<PendingPublication> = None;
        for capture in state.pending_durable.iter().flatten() {
            if capture.manifest.compatibility != digest {
                continue;
            }
            let id = capture.manifest.checkpoint.0;
            if checkpoint_id != 0 && id != checkpoint_id {
                continue;
            }
            let tokens = &capture.manifest.tokens;
            // Acquire skips an unaligned checkpoint below the prompt end.
            if tokens.len() > prompt.len()
                || (capture.manifest.purpose != CheckpointPurpose::Generated
                    && !tokens.len().is_multiple_of(alignment)
                    && tokens.len() < prompt.len())
                || capture.manifest.input != at(&input, tokens.len())
                || !prompt.starts_with(tokens)
            {
                continue;
            }
            let candidate = PendingPublication {
                checkpoint_id: id,
                available_tokens: best,
                pending_tokens: tokens.len(),
            };
            if checkpoint_id == 0 && candidate.gain() <= PendingPublication::MINIMUM_GAIN_TOKENS {
                continue;
            }
            if selected.is_none_or(|selected| {
                candidate.pending_tokens > selected.pending_tokens
                    || (candidate.pending_tokens == selected.pending_tokens
                        && id < selected.checkpoint_id)
            }) {
                selected = Some(candidate);
            }
        }
        selected
    }

    /// The longest prefix of `prompt` an acquire could reuse in the tree of
    /// `lora`'s selection, or with `common` the longest any record there
    /// shares with it; 0 for an unregistered selection (Gufo #1536).
    pub fn cached_prefix_tokens(
        &self,
        prompt: &[Token],
        context: Option<&R::PromptContext>,
        lora: &RequestLora,
        common: bool,
    ) -> usize {
        let Ok(input) = request_inputs(prompt.len(), context, lora) else {
            return 0;
        };
        let state = lock(&self.shared.state);
        let Some(compatibility) = self.shared.tree_of(&state, lora.selection()) else {
            return 0;
        };
        let query = PrefixQuery {
            compatibility: compatibility.clone(),
            tokens: prompt,
            input,
            stable_prefix_tokens: 0,
            reuse: true,
        };
        let tokens = if common {
            state.index().common_prefix_tokens(&query)
        } else {
            state.index().cached_prefix_tokens(&query)
        };
        tokens.unwrap_or(0) as usize
    }

    /// Re-tokenizing a conversation can split a previous answer differently
    /// from the tokens the model sampled, and a recurrent frontier cannot
    /// rewind to the first difference (#1154/#1158). When the prompt repeats
    /// the whole text of an idle live frontier, replace that part with the
    /// frontier's own tokens. With `trimmed` (a chat template rendered the
    /// prompt), whitespace it trimmed from the edges of a reply stays as the
    /// model generated it; whitespace missing anywhere else is an edit. A
    /// frontier ending inside a prompt token continues with the rest of that
    /// token. `stable` follows the rewrite, and the prompt stays below
    /// `max_tokens`. A `context` that is not tokenization independent is
    /// replaced by its [`realigned`](PromptContext::realigned) copy, and the
    /// rewrite needs one whose inputs match the frontier's (Gufo #1539,
    /// #1610). Only frontiers that ran `selection`
    /// ([`RequestLora::selection`], empty for stock) qualify, and a
    /// non-empty one stands for an independent context's inputs (Gufo
    /// #1536). Returns whether the prompt changed.
    pub fn align_to_live_frontier(
        &self,
        prompt: &mut Vec<Token>,
        context: &mut Option<Arc<R::PromptContext>>,
        stable: &mut usize,
        max_tokens: usize,
        trimmed: bool,
        selection: &[u8],
    ) -> bool {
        let shared = &self.shared;
        let state = lock(&shared.state);
        // A context that holds no token positions follows any tokenization;
        // others move their inputs through `realigned` (Gufo #1539). An
        // adapter selection's identity covers the whole prompt, so it needs
        // an independent context.
        let independent = context.as_deref().is_none_or(|context| {
            context.tokenization_independent() && context.cache_identity().is_empty()
        });
        if !independent && !selection.is_empty() {
            return false;
        }
        // Only the prompt's selection's frontiers count, live or retained:
        // other selections ran other states. An unregistered selection has
        // none.
        let Some(compatibility) = shared.tree_of(&state, selection) else {
            return false;
        };
        let same_tree = |entry: &Entry| {
            std::ptr::eq(shared.compatibility(entry.adapted.as_deref()), compatibility)
        };
        let movable = if independent { None } else { context.as_deref() };
        let inputs_of = |count: usize, moved: Option<&R::PromptContext>| {
            if independent {
                Ok(CacheInput::plain(count as Rows, selection.to_vec()))
            } else {
                inputs(count, moved)
            }
        };
        // The rewritten prompt and context of the deepest frontier so far.
        let mut selected: Vec<Token> = Vec::new();
        let mut selected_context: Option<Arc<R::PromptContext>> = None;
        let (mut depth, mut seam, mut split, mut exact_depth, mut aligned_stable) = (0, 0, 0, 0, 0);
        // The prompt's own tokens already begin a frontier, as an unchanged
        // retry does. Rewriting it to an older frontier's tokens would only
        // change what the identical request samples.
        let mut covered = false;
        let Ok(prompt_inputs) = inputs_of(prompt.len(), movable) else {
            return false;
        };
        let original: &[Token] = prompt;
        let original_context = context.as_ref();
        let original_stable = *stable;
        let mut consider = |frontier: &[Token], frontier_input: &[u8], edges: TrimEdges<'_>| {
            let (prompt, stable) = (original, original_stable);
            let common = frontier.iter().zip(prompt.iter()).take_while(|(a, b)| a == b).count();
            if common == prompt.len() {
                covered = true;
                return;
            }
            if common == frontier.len() {
                // Image placeholders repeat one token: other images are no
                // continuation.
                if at(&prompt_inputs, frontier.len()) == frontier_input {
                    exact_depth = exact_depth.max(frontier.len());
                }
                return;
            }
            if common == 0
                || (depth != 0 && frontier.len() <= depth)
                || frontier.len() <= exact_depth
            {
                return;
            }
            let Some(end) = frontier_text_end(frontier, prompt, common, &*shared.runner, edges)
            else {
                return;
            };
            let mut frontier = frontier;
            let mut mapped = 0;
            // A prompt ending inside the frontier gains only from a
            // checkpoint exactly at that end: an unchanged retry of an
            // aligned prompt, whose fresh tokenization would otherwise
            // diverge from the retained one.
            let inside = end.frontier < frontier.len();
            if inside {
                frontier = &frontier[..end.frontier];
                // The whole prompt is rewritten, so its stable boundary moves
                // to the frontier token boundary ending the same text, if
                // there is one.
                mapped = stable;
                if stable > common {
                    let at = frontier_text_end(
                        frontier,
                        &prompt[..stable],
                        common,
                        &*shared.runner,
                        edges,
                    );
                    match at {
                        Some(at) if at.partial.is_empty() && at.prompt == stable => {
                            mapped = at.frontier;
                        }
                        _ => return,
                    }
                }
                if (depth != 0 && frontier.len() <= depth) || frontier.len() <= exact_depth {
                    return;
                }
            } else if stable != 0 && stable < end.prompt {
                return;
            } else if stable != 0 {
                mapped = stable - end.prompt + frontier.len();
            }
            let mut tail = Vec::new();
            if !end.partial.is_empty() {
                // A fragment that does not tokenize back to its own bytes (a
                // split UTF-8 sequence, say) cannot follow the frontier.
                let Ok(text) = std::str::from_utf8(&end.partial) else {
                    return;
                };
                let Ok(tokens) = shared.runner.tokenize(text) else {
                    return;
                };
                if tokens.is_empty()
                    || shared.runner.decode(&tokens).ok().as_deref() != Some(&end.partial[..])
                {
                    return;
                }
                tail = tokens;
            }
            let aligned_seam = frontier.len() + tail.len();
            if aligned_seam + (prompt.len() - end.prompt) >= max_tokens {
                return;
            }
            let mut aligned = Vec::with_capacity(aligned_seam + prompt.len() - end.prompt);
            aligned.extend_from_slice(frontier);
            aligned.extend_from_slice(&tail);
            aligned.extend_from_slice(&prompt[end.prompt..]);
            // Inputs after the seam move with the rewrite, and those before
            // the frontier's end must be the ones the frontier ran.
            let moved = match movable {
                None => original_context.cloned(),
                Some(context) => {
                    match context.realigned(&aligned, common, end.prompt, aligned_seam) {
                        Some(moved) => Some(Arc::new(moved)),
                        None => return,
                    }
                }
            };
            let Ok(aligned_inputs) = inputs_of(aligned.len(), moved.as_deref()) else {
                return;
            };
            if inside {
                // The frontier's own identity covers its uncut end, which may
                // hold a later image: the checkpoint at the cut checks the
                // inputs reused (Gufo #1725, #1726).
                let query = PrefixQuery {
                    compatibility: compatibility.clone(),
                    tokens: frontier,
                    input: aligned_inputs.through(frontier.len() as Rows),
                    stable_prefix_tokens: 0,
                    reuse: true,
                };
                if state.index().cached_prefix_tokens(&query).unwrap_or(0) != frontier.len() as Rows
                {
                    return;
                }
            } else if at(&aligned_inputs, frontier.len()) != frontier_input {
                return;
            }
            selected = aligned;
            selected_context = moved;
            depth = frontier.len();
            seam = end.prompt;
            split = tail.len();
            aligned_stable = if stable != 0 { mapped + tail.len() } else { 0 };
        };
        for entry in &state.entries {
            let frontier = &entry.live_tokens;
            if entry.live.is_none() || entry.busy || frontier.is_empty() || !same_tree(entry) {
                continue;
            }
            let edges = if trimmed {
                TrimEdges { starts: &entry.reply_starts, ends: &entry.reply_ends }
            } else {
                TrimEdges { starts: &[], ends: &[] }
            };
            consider(frontier, &entry.live_input, edges);
        }
        // Retained checkpoints have no template whitespace-edge metadata of
        // their own: one that begins a live frontier shares its replies'
        // edges, as when a cancelled stream continued it. Otherwise only
        // byte-identical text may be rewritten, as after a cold assignment
        // or a restart. A checkpoint carries its images' identity.
        state.index().visit_generated(compatibility, &mut |frontier, input| {
            let edges = state
                .entries
                .iter()
                .find(|entry| {
                    trimmed
                        && entry.live.is_some()
                        && !entry.busy
                        && same_tree(entry)
                        && entry.live_tokens.starts_with(frontier)
                })
                .map_or(TrimEdges { starts: &[], ends: &[] }, |entry| TrimEdges {
                    starts: &entry.reply_starts,
                    ends: &entry.reply_ends,
                });
            consider(frontier, input, edges);
        });
        if covered || depth == 0 || exact_depth >= depth {
            return false;
        }
        if logging::enabled(LogLevel::Debug) {
            logging::debug(
                "cache",
                &format!(
                    "event=frontier_aligned frontier_tokens={depth} prompt_seam={seam} \
                     split_tokens={split} prompt_tokens={}",
                    prompt.len()
                ),
            );
        }
        *stable = aligned_stable;
        *prompt = selected;
        *context = selected_context;
        true
    }

    pub fn capacity(&self) -> usize {
        self.shared.slots.len()
    }

    /// RAM the cache may retain after host limits; zero with the RAM cache
    /// off.
    pub fn ram_budget(&self) -> usize {
        self.shared.budget
    }

    /// Ends loading for the backing: state pages then come only from free
    /// 2 MiB blocks, never by compaction beside running work
    /// (`CommittedBackingPool::StartServing`).
    pub fn start_serving(&self) {
        if let Some(start) = &self.shared.resources.start_serving {
            start();
        }
    }

    /// Commits `bytes` of free RAM-cache backing before readiness, within
    /// the budget, and keeps them free through idle periods
    /// (`--cache-ram-warm-bytes`). Nothing with the RAM cache off.
    pub fn reserve_backing(&self, bytes: usize) {
        if let Some(reserve) = &self.shared.resources.reserve_backing
            && self.shared.budget != 0
            && bytes != 0
        {
            reserve(bytes.min(self.shared.budget));
        }
    }

    /// The free backing grown ahead of short prompts (the model's
    /// [`TextModelRunner::ram_cache_short_grow_ahead_bytes`]); set before
    /// readiness.
    pub fn set_short_grow_ahead(&self, bytes: usize) {
        if let Some(set) = &self.shared.resources.short_grow_ahead {
            set(bytes);
        }
    }

    /// The cache's ledger, for gauges and tests.
    pub fn ledger(&self) -> &ResourceLedger {
        &self.shared.ledger
    }

    /// The runner's adapter.
    pub fn adapter(&self) -> &Arc<DynAdapter<R>> {
        self.shared.adapter()
    }

    /// Waits until every queued disk write finished.
    pub fn flush_disk(&self) {
        if let Some(queue) = &self.shared.queue {
            queue.drain();
        }
    }

    /// Released beyond the shortfall, so that pressure hovering at the
    /// reserve does not release a little on every idle tick
    /// (`kHostPressureReliefBytes`).
    pub const HOST_PRESSURE_RELIEF_BYTES: usize = 2 << 30;

    /// `--cache-disk-max-age`: retires disk checkpoints whose last store or
    /// restore is older than the limit (`RetireAgedDisk`, Gufo #2061). Call
    /// it only while no work runs (the idle scheduler); a no-op without the
    /// limit. Returns the number retired.
    pub fn retire_aged_disk(&self) -> Result<usize> {
        let shared = &self.shared;
        let Some(max_age) = shared.disk_max_age else {
            return Ok(0);
        };
        if let Some(reclamation) = &shared.disk_reclamation {
            reclamation.wait();
        }
        let mut guard = lock(&shared.state);
        let st = &mut *guard;
        let Some(catalog) = st.catalog.as_mut() else {
            return Ok(0);
        };
        retire_aged_disk(catalog, st.retention.index_mut(), max_age)
    }

    /// Host memory pressure from other processes (Gufo #932,
    /// `RelieveHostPressure`). When `sample` leaves `MemAvailable` short of
    /// the host reserve ([`HostMemorySample::reserve_shortfall_bytes`]),
    /// gives RAM-cache memory back to the host until the shortfall plus
    /// [`Self::HOST_PRESSURE_RELIEF_BYTES`] is covered, evicting the least
    /// valuable checkpoints as needed (disk copies stay). Returns the bytes
    /// released. Call it only while no work runs (the idle scheduler).
    pub fn relieve_host_pressure(&self, sample: &HostMemorySample) -> usize {
        let shared = &self.shared;
        // Idle: nothing is in flight, so what waits for the device costs
        // nothing (Gufo #1308).
        if let Some(settle) = &shared.resources.settle {
            settle();
        }
        let shortfall = sample.reserve_shortfall_bytes();
        if shortfall == 0 {
            shared.host_pressure_reported.store(false, Ordering::Relaxed);
            return 0;
        }
        let Some(release) = shared.resources.release_host.as_ref().filter(|_| shared.ram_enabled)
        else {
            return 0;
        };
        let want = usize::try_from(shortfall)
            .unwrap_or(usize::MAX)
            .saturating_add(Self::HOST_PRESSURE_RELIEF_BYTES);
        let start = Instant::now();
        let (mut released, mut evicted) = (0usize, 0usize);
        loop {
            released += release(want - released);
            if released >= want {
                break;
            }
            // Evictions help only while backing the release can give back
            // remains (lent and given-back state pages do not count).
            if shared.resources.host_releasable.as_ref().is_some_and(|releasable| releasable() == 0)
            {
                break;
            }
            // Free whole units by evicting the least valuable checkpoint.
            if !shared.reclaim(&RetentionRequest::new(&[], Vec::new(), Vec::new())) {
                break;
            }
            evicted += 1;
        }
        // Once per pressure episode when nothing more can go; each release.
        if released != 0
            || evicted != 0
            || !shared.host_pressure_reported.swap(true, Ordering::Relaxed)
        {
            shared.host_pressure_reported.store(true, Ordering::Relaxed);
            logging::warn(
                "cache",
                &format!(
                    "{SCHEMA} event=host_pressure_release shortfall_bytes={shortfall} \
                     wanted_bytes={want} released_bytes={released} evicted={evicted} ms={:.6} {}",
                    start.elapsed().as_secs_f64() * 1e3,
                    sample.describe()
                ),
            );
        }
        released
    }

    /// How long admission keeps an idle frontier for a disk write that
    /// reads it, from the write's capture (`kStateWriteWait`). Writes queue
    /// one after another and share the disk with restores: three queued 1.9
    /// GB Flash-Next frontiers beside five disk restores took 15 s. Losing
    /// one costs its whole prefill when the conversation returns (40 s at
    /// 66K tokens).
    pub const STATE_WRITE_WAIT: Duration = Duration::from_secs(30);

    /// Whether sessions share their demand-mapped state (Gufo #715).
    pub fn shared_state(&self) -> bool {
        StateLedger::process().promise_cap() != 0
            && self.shared.accounts.iter().any(Option::is_some)
    }

    /// Bytes a session that holds nothing would charge for `tokens`; zero
    /// without shared state.
    pub fn state_bytes_for(&self, tokens: usize) -> usize {
        if !self.shared_state() {
            return 0;
        }
        self.shared.accounts.iter().flatten().next().map_or(0, |account| account.bytes_for(tokens))
    }

    /// Charged bytes that [`reclaim_state`](Self::reclaim_state) could free:
    /// tails of all sessions and idle sessions' frontiers, but none of a
    /// pinned session's ([`SlotPin`]).
    pub fn reclaimable_state_bytes(&self) -> usize {
        if !self.shared_state() {
            return 0;
        }
        let state = lock(&self.shared.state);
        self.shared
            .accounts
            .iter()
            .zip(&state.entries)
            .filter(|(_, entry)| !entry.reserved)
            .filter_map(|(account, entry)| {
                account.as_ref().map(|account| {
                    if entry.busy { account.tail_bytes() } else { account.charged_bytes() }
                })
            })
            .sum()
    }

    /// Reserves `bytes` of shared state for `prompt` (`ReserveState`, Gufo
    /// #1716). With `reuse`, the idle live frontier `prompt` continues in the
    /// tree of `lora`'s selection (Gufo #1536), as the prefix lookup with the
    /// stable boundary `stable` selects it, is
    /// credited with what it holds and pinned ([`SlotPin`]): only the growth
    /// beyond it is reserved, and neither reclaim nor another request takes
    /// that slot before this request's acquire does. Other sessions' state
    /// is reclaimed when short ([`reclaim_state`](Self::reclaim_state)).
    /// A read-only request (`capture` false, Gufo #1773) keeps that frontier
    /// pinned while it first tries to fit beside it, reclaiming only state
    /// no disk write reads, and is credited with it otherwise. `None` when
    /// the bytes do not fit now. Call where no model work is in flight.
    #[allow(clippy::too_many_arguments)]
    pub fn reserve_state(
        &self,
        bytes: usize,
        prompt: &[Token],
        context: Option<&R::PromptContext>,
        lora: &RequestLora,
        write_wait: Duration,
        reuse: bool,
        stable: usize,
        capture: bool,
    ) -> Option<ReservedState> {
        let reservation = StateReservation::new(bytes);
        if reservation.ok() {
            return Some(ReservedState { reservation, pinned_slot: None });
        }
        drop(reservation);
        if !self.shared_state() {
            return None;
        }
        let shared = &self.shared;
        let lookup_stable = stable.min(prompt.len());
        let mut continued = 0;
        let mut pinned_slot = None;
        {
            // A frontier capture after a commit runs alone on the device;
            // admission waits for it, as an acquire does.
            let guard = lock(&shared.state);
            let mut guard = shared
                .frontier_ready
                .wait_while(guard, |st| st.entries.iter().any(|entry| entry.frontier_active))
                .unwrap_or_else(PoisonError::into_inner);
            let st = &mut *guard;
            if let Some(catalog) = st.catalog.as_mut() {
                catalog.reconcile(st.retention.index_mut());
            }
            let compatibility = if reuse { shared.tree_of(st, lora.selection()) } else { None };
            let continues = compatibility
                .and_then(|compatibility| {
                    let input = request_inputs(prompt.len(), context, lora).ok()?;
                    st.index()
                        .lookup(&PrefixQuery {
                            compatibility: compatibility.clone(),
                            tokens: prompt,
                            input,
                            stable_prefix_tokens: lookup_stable as Rows,
                            reuse: true,
                        })
                        .ok()
                })
                .and_then(|found| found.selected.and_then(|selected| selected.live))
                .map(|live| live.slot.0 as usize - 1);
            if let Some(slot) = continues
                && !st.entries[slot].busy
                && !st.entries[slot].reserved
                && let Some(account) = &shared.accounts[slot]
            {
                continued = account.charged_bytes();
                if continued != 0 {
                    pinned_slot = Some(SlotPin::new(&shared.state, st, slot));
                }
            }
        }
        // A read-only request keeps no frontier when it ends, so continuing
        // the pinned one in place would consume another session's live
        // state. While the pin protects it, fit the whole claim beside it
        // when state no disk write reads covers it: busy sessions' tails and
        // idle sessions' state. That reclaim is lossless, so it never waits
        // for or drops a write; otherwise continue the frontier as a
        // capturing request would. A race after this estimate (a session
        // committing, another reservation) can still leave the reclaim short
        // after it freed idle frontiers.
        if !capture && pinned_slot.is_some() {
            let mut beside = StateReservation::new(bytes);
            if !beside.ok() {
                let ready: usize = {
                    let mut state = lock(&shared.state);
                    state
                        .entries
                        .iter_mut()
                        .zip(&shared.accounts)
                        .filter_map(|(entry, account)| {
                            let account = account.as_ref()?;
                            if entry.reserved || entry.observed_writes().since.is_some() {
                                return None;
                            }
                            Some(if entry.busy {
                                account.tail_bytes()
                            } else {
                                account.charged_bytes()
                            })
                        })
                        .sum()
                };
                if StateLedger::process().chargeable_bytes().saturating_add(ready) >= bytes
                    && self.reclaim_state(
                        bytes,
                        prompt,
                        context,
                        lora,
                        write_wait,
                        reuse,
                        lookup_stable,
                        true,
                    )
                {
                    beside = StateReservation::new(bytes);
                }
            }
            if beside.ok() {
                return Some(ReservedState { reservation: beside, pinned_slot: None });
            }
        }
        let needed = bytes.saturating_sub(continued);
        if needed == 0 {
            return Some(ReservedState { reservation: StateReservation::new(0), pinned_slot });
        }
        let mut reservation = StateReservation::new(needed);
        if !reservation.ok() {
            drop(reservation);
            // Waiters retry on every scheduler turn: skip the reclaim when
            // even everything reclaimable would not cover them.
            if StateLedger::process()
                .chargeable_bytes()
                .saturating_add(self.reclaimable_state_bytes())
                < needed
                || !self.reclaim_state(
                    needed,
                    prompt,
                    context,
                    lora,
                    write_wait,
                    reuse,
                    lookup_stable,
                    false,
                )
            {
                return None;
            }
            reservation = StateReservation::new(needed);
            if !reservation.ok() {
                return None;
            }
        }
        Some(ReservedState { reservation, pinned_slot })
    }

    /// Frees state pages of sessions until `bytes` can be charged to the
    /// shared budget (`ReclaimState`): first pages mapped past each
    /// session's need (no state lost), then the live frontiers of idle
    /// sessions, the cheapest to lose first, never the one `prompt` would
    /// continue with `reuse` (looked up in the tree of `lora`'s selection
    /// with the stable boundary `stable`) nor a pinned one ([`SlotPin`]). Unmapping waits for the device: call
    /// it where no model work is in flight (the scheduler, between work
    /// units). Returns whether `bytes` can be charged now.
    ///
    /// A frontier that a disk write still reads in place goes last, and
    /// stays while the write is younger than `write_wait`: dropping it would
    /// fail the write. Admission waits for such writes
    /// ([`Self::STATE_WRITE_WAIT`]); a running request's decode does not
    /// wait. `lossless` skips such frontiers whatever their age, so no write
    /// is waited for or dropped (a read-only request fitting beside a
    /// frontier, Gufo #1773).
    #[allow(clippy::too_many_arguments)]
    pub fn reclaim_state(
        &self,
        bytes: usize,
        prompt: &[Token],
        context: Option<&R::PromptContext>,
        lora: &RequestLora,
        write_wait: Duration,
        reuse: bool,
        stable: usize,
        lossless: bool,
    ) -> bool {
        let ledger = StateLedger::process();
        if !self.shared_state() || ledger.chargeable_bytes() >= bytes {
            return true;
        }
        let shared = &self.shared;
        let start = Instant::now();
        let mut done = Reclaimed::default();
        let log = |done: &Reclaimed, enough: bool| {
            let line = format!(
                "event=state_reclaimed needed_bytes={bytes} tail_bytes={} frontier_bytes={} \
                 frontiers={} deferred_writes={} dropped_writes={} reassign_ms={:.6} \
                 unmap_ms={:.6} chargeable_bytes={} enough={enough} ms={:.6}",
                done.tail_bytes,
                done.frontier_bytes,
                done.frontiers,
                done.deferred,
                done.dropped_writes,
                done.reassign_ms,
                done.unmap_ms,
                ledger.chargeable_bytes(),
                elapsed_ms(start)
            );
            // Dropping a frontier with its disk write loses that checkpoint.
            if done.dropped_writes != 0 {
                logging::warn("memory", &line);
            } else {
                logging::info("memory", &line);
            }
        };
        // 1. Pages mapped past each session's need: ahead mappings and an
        // older, longer conversation's rows. No state is lost. Busy sessions
        // have no work in flight here either, and their need covers what
        // they write. A session without a live frontier may still lend rows
        // past its need to checkpoints that have not copied them: those go
        // through reassignment below, which preserves them first. A disk
        // write that reads rows in place keeps them mapped until it
        // finishes: unmapped, its later pieces would read pages mapped
        // again, zeroed.
        let tails: Vec<(usize, usize)> = {
            let mut state = lock(&shared.state);
            state
                .entries
                .iter_mut()
                .enumerate()
                .filter(|(i, entry)| {
                    shared.accounts[*i].is_some()
                        && !entry.reserved
                        && (entry.busy || entry.live.is_some())
                })
                .map(|(i, entry)| (i, entry.observed_writes().tokens))
                .collect()
        };
        for (i, written) in tails {
            let Some(account) = &shared.accounts[i] else {
                continue;
            };
            if account.tail_bytes() == 0 {
                continue;
            }
            let trimming = Instant::now();
            done.tail_bytes += account.trim_to(account.need_tokens().max(written));
            done.unmap_ms += elapsed_ms(trimming);
            if ledger.chargeable_bytes() >= bytes {
                log(&done, true);
                return true;
            }
        }
        // 2. Idle sessions' live frontiers, cheapest to lose first (the
        // order cold admission takes slots in), never the frontier this
        // prompt would continue. Reassigning the slot preserves checkpoints
        // that borrow its rows before they go. A frontier a disk write still
        // reads goes last: reassignment would fail that write, and with it
        // the checkpoint that lets the conversation come back. Within
        // `write_wait` of its capture it stays: the caller retries once the
        // write has finished.
        let mut order: Vec<(usize, Option<Instant>, ColdRank)> = {
            let mut guard = lock(&shared.state);
            let st = &mut *guard;
            let compatibility = if reuse { shared.tree_of(st, lora.selection()) } else { None };
            let keep = compatibility
                .and_then(|compatibility| {
                    let input = request_inputs(prompt.len(), context, lora).ok()?;
                    st.index()
                        .lookup(&PrefixQuery {
                            compatibility: compatibility.clone(),
                            tokens: prompt,
                            input,
                            stable_prefix_tokens: stable.min(prompt.len()) as Rows,
                            reuse: true,
                        })
                        .ok()
                })
                .and_then(|found| found.selected.and_then(|selected| selected.live))
                .map(|live| live.slot.0 as usize - 1);
            let mut order = Vec::new();
            for i in 0..st.entries.len() {
                let Some(account) = &shared.accounts[i] else {
                    continue;
                };
                if st.entries[i].busy
                    || st.entries[i].reserved
                    || keep == Some(i)
                    || account.charged_bytes() == 0
                {
                    continue;
                }
                let writing = st.entries[i].observed_writes().since;
                order.push((i, writing, shared.cold_rank(st, i)));
            }
            order
        };
        order.sort_by_key(|&(_, writing, rank)| (writing.is_some(), rank));
        let now = Instant::now();
        for (i, writing, _) in order {
            if writing.is_some_and(|since| lossless || now.duration_since(since) < write_wait) {
                done.deferred += 1;
                continue;
            }
            let Some(account) = shared.accounts[i].clone() else {
                continue;
            };
            let worker = {
                let mut guard = lock(&shared.state);
                let st = &mut *guard;
                if st.entries[i].busy || st.entries[i].reserved {
                    continue;
                }
                let still_writing = st.entries[i].observed_writes().since.is_some();
                if lossless && still_writing {
                    continue;
                }
                if writing.is_some() && still_writing {
                    done.dropped_writes += 1;
                }
                let entry = &mut st.entries[i];
                entry.busy = true;
                let live = entry.live.take();
                entry.live_tokens.clear();
                entry.reply_starts.clear();
                entry.reply_ends.clear();
                entry.branch = Some(Arc::new(0));
                entry.durable = None;
                let worker = entry.frontier_worker.take();
                if let Some(id) = live {
                    st.retention.index_mut().erase(id);
                }
                worker
            };
            if let Some(worker) = worker {
                let _ = worker.join();
            }
            let charged = account.charged_bytes();
            let reassigning = Instant::now();
            match shared.slots[i].acquire(None, &StopToken::none()) {
                Ok(lease) => {
                    done.reassign_ms += elapsed_ms(reassigning);
                    // Its queued in-place writes now fail: drop them before
                    // their admission evicts anything.
                    shared.discard_retired_writes(i);
                    let trimming = Instant::now();
                    account.trim_to(0);
                    done.unmap_ms += elapsed_ms(trimming);
                    drop(lease);
                    done.frontier_bytes += charged.saturating_sub(account.charged_bytes());
                    done.frontiers += 1;
                }
                Err(error) => {
                    logging::warn("memory", &format!("event=state_reclaim_failed reason={error}"))
                }
            }
            lock(&shared.state).entries[i].busy = false;
            shared.writer_idle_changed.notify();
            shared.frontier_ready.notify_all();
            if ledger.chargeable_bytes() >= bytes {
                log(&done, true);
                return true;
            }
        }
        // Nothing to free is the common case while requests wait: stay
        // quiet.
        if done.tail_bytes != 0 || done.frontiers != 0 {
            log(&done, false);
        }
        false
    }
}

/// What a [`ComponentTextCache::reclaim_state`] freed: tails trimmed past
/// sessions' needs, frontiers dropped, frontiers kept for a disk write and
/// those dropped with theirs, and where the time went (unmapping waits for
/// the device; reassigning a slot copies rows checkpoints still borrow).
#[derive(Default)]
struct Reclaimed {
    tail_bytes: usize,
    frontier_bytes: usize,
    frontiers: usize,
    deferred: usize,
    dropped_writes: usize,
    reassign_ms: f64,
    unmap_ms: f64,
}

/// Clears a slot's frontier barrier and wakes admission unless a frontier
/// task took it over.
struct FrontierBarrier<'a, R: TextModelRunner> {
    shared: &'a Shared<R>,
    index: usize,
    armed: bool,
}

impl<R: TextModelRunner> Drop for FrontierBarrier<'_, R> {
    fn drop(&mut self) {
        if self.armed {
            lock(&self.shared.state).entries[self.index].frontier_active = false;
            self.shared.frontier_ready.notify_all();
        }
    }
}

/// The generated-frontier capture of a committed slot, on its own thread
/// while no other slot is busy: it leases the slot again at its live
/// frontier, captures prompt and generated tokens as a generated
/// checkpoint, publishes it and keeps the frontier live.
struct FrontierTask<R: TextModelRunner> {
    shared: Arc<Shared<R>>,
    index: usize,
    location: BorrowedLocation,
    input: CacheInput,
    /// The lease's adapter selection; `None` for stock.
    adapted: Option<Arc<Partition>>,
    prompt: Vec<Token>,
    stable: usize,
    cached: usize,
    source: CheckpointId,
    persist: bool,
    live: Vec<Token>,
}

impl<R: TextModelRunner> FrontierTask<R> {
    fn run(self) {
        let shared = self.shared.clone();
        // Clears the barrier however the capture ends, a panic included:
        // admission must never wait for a task that is gone.
        let _barrier = FrontierBarrier { shared: &shared, index: self.index, armed: true };
        if let Err(error) = self.capture() {
            logging::info(
                "cache",
                &format!("event=frontier_capture_refused {}", error.frontier_refusal()),
            );
        }
    }

    fn capture(self) -> std::result::Result<(), CaptureError> {
        let shared = &self.shared;
        let slot = shared.slots[self.index].acquire(Some(self.location), &StopToken::none())?;
        // The lease owns the slot's history while it holds the slot; no
        // admission runs until the barrier clears.
        let history = lock(&shared.state).entries[self.index].history.take();
        let mut task = ComponentLease {
            shared: shared.clone(),
            index: self.index,
            slot: Some(slot),
            history,
            input: self.input,
            adapted: self.adapted,
            prompt: self.prompt,
            cached: self.cached,
            restored: 0,
            remapped: 0,
            stable: self.stable,
            capture_boundary: self.live.len(),
            disk_grid: 0,
            pending_capture: 0,
            restore_time: 0.0,
            disk_hit: false,
            // Dropping the task never invalidates the entry.
            active: false,
            preserve_source: false,
            persist: self.persist,
            capture: true,
            generated_frontier: true,
            source: self.source,
            edit_boundaries: Vec::new(),
            _edit_metadata: ResourceCharge::default(),
            purpose: SnapshotPurpose::Continuation,
            capture_tokens: self.live.clone(),
            reply_starts: Vec::new(),
            reply_ends: Vec::new(),
            lookup_result: ContinuationLookup::default(),
            metrics: ComponentCacheMetrics::default(),
            account: None,
        };
        let captured = task.capture_reporting().and_then(|frontier| {
            task.publish_snapshot(self.live, Arc::new(frontier), false).map_err(CaptureError::from)
        });
        let history = task.history.take();
        let slot = task.slot.take();
        lock(&shared.state).entries[self.index].history = history;
        if let Some(slot) = slot {
            slot.commit()?;
        }
        captured.map(|_| ())
    }
}

/// An optional checkpoint prefill captures on the way
/// (`Lease::PlannedCapture`). `branch` marks a point other prompts are
/// expected to share, from [`ComponentLease::planned_captures`]'
/// `branch_points`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PlannedCapture {
    pub boundary: usize,
    pub branch: bool,
}

/// One request's exclusive slot and its cache bookkeeping
/// (`ComponentTextCache::Lease`). Dropping it without commit invalidates
/// the slot.
pub struct ComponentLease<R: TextModelRunner> {
    shared: Arc<Shared<R>>,
    index: usize,
    /// The session's shared-state account; its need returns to the live
    /// frontier (or nothing) when the lease ends.
    account: Option<Arc<StateAccount>>,
    slot: Option<SlotLease<DynAdapter<R>>>,
    /// The entry's execution history while this lease holds the slot.
    history: Option<ExecutionHistory>,
    input: CacheInput,
    /// The request's adapter selection (Gufo #1536); `None` for stock.
    adapted: Option<Arc<Partition>>,
    prompt: Vec<Token>,
    cached: usize,
    restored: usize,
    /// Restored bytes that took no copy: rows whose pages the slot now
    /// shares (Gufo #1308).
    remapped: usize,
    stable: usize,
    capture_boundary: usize,
    /// The planned grid boundary this lease also persists (0: none).
    disk_grid: usize,
    /// Bytes of a disk restore whose first capture has not run yet, counted
    /// in the cache's `pending_capture_bytes` until then.
    pending_capture: usize,
    restore_time: f64,
    disk_hit: bool,
    active: bool,
    preserve_source: bool,
    /// False keeps every checkpoint this lease captures in RAM only.
    persist: bool,
    /// False skips all RAM, disk and live-frontier retention for this lease
    /// (`cache_capture: false`, Gufo #1773).
    capture: bool,
    /// Captures the executed frontier (prompt and generated tokens) after
    /// its commit, as a generated checkpoint.
    generated_frontier: bool,
    source: CheckpointId,
    edit_boundaries: Vec<CheckpointId>,
    _edit_metadata: ResourceCharge,
    purpose: SnapshotPurpose,
    capture_tokens: Vec<Token>,
    /// Reply edges of the live frontier this lease continues.
    reply_starts: Vec<usize>,
    reply_ends: Vec<usize>,
    lookup_result: ContinuationLookup,
    metrics: ComponentCacheMetrics,
}

/// The retention request of a lease's capture, built from its fields
/// (`Lease::Impl::Retain`).
#[allow(clippy::too_many_arguments)]
fn retention_request<'a>(
    identity: &gufo_cache::Identity,
    input: &CacheInput,
    prompt_tokens: usize,
    tokens: &'a [Token],
    purpose: SnapshotPurpose,
    stable: usize,
    source: CheckpointId,
    preserve_source: bool,
    new_payload_bytes: usize,
    protected: &'a [CheckpointId],
    cached: usize,
) -> RetentionRequest<'a> {
    let mut request =
        RetentionRequest::new(tokens, identity.clone(), at(input, tokens.len().min(prompt_tokens)));
    request.purpose = retention_purpose(purpose);
    request.stable = stable.min(tokens.len()) as Rows;
    request.source = source;
    request.preserve_source = preserve_source;
    request.new_payload_bytes = new_payload_bytes;
    request.protected_checkpoints = protected;
    request.reused = cached != 0;
    request.reused_tokens = cached as Rows;
    request
}

/// A durable capture's copy of one payload into RAM staging.
struct DurableCopy<A: Adapter + ?Sized> {
    request: PayloadRequest,
    buffer: Option<CaptureBuffer<A>>,
    file: DiskFileId,
    private_file: bool,
}

impl<R: TextModelRunner> ComponentLease<R> {
    /// Marks a retention request with this request's serving turn, its
    /// disk opt-out and whether it is an optional generated copy
    /// (`Lease::Impl::Retain`).
    fn serving_turn(&self, request: &mut RetentionRequest<'_>) {
        request.turn = lock(&self.shared.state).entries[self.index].used;
        request.persistable = self.persist;
        request.optional_frontier = self.generated_frontier;
    }

    /// What a disk-only capture protects from its reclaims: a nearby retry
    /// copy may replace its source even with `preserve_source`, but a disk
    /// capture publishes no RAM replacement, so this turn's edit boundaries
    /// and its restored source are protected explicitly.
    fn disk_protected(&self) -> Vec<CheckpointId> {
        let mut protected = self.edit_boundaries.clone();
        if self.source.0 != 0 {
            protected.push(self.source);
        }
        protected
    }

    /// What a disk-only capture of `tokens` may reclaim for `bytes` of RAM
    /// (`DiskRetain`): the source and `protected` stay, and the RAM records
    /// it supersedes go first (Gufo #1479).
    fn disk_retain<'a>(
        &self,
        tokens: &'a [Token],
        bytes: usize,
        protected: &'a [CheckpointId],
    ) -> RetentionRequest<'a> {
        let mut retain = retention_request(
            self.shared.compatibility(self.adapted.as_deref()),
            &self.input,
            self.prompt.len(),
            tokens,
            self.purpose,
            self.stable,
            self.source,
            true,
            bytes,
            protected,
            self.cached,
        );
        self.serving_turn(&mut retain);
        retain.supersedes_prefixes = true;
        retain
    }

    fn slot_lease(&self) -> CacheResult<&SlotLease<DynAdapter<R>>> {
        self.slot.as_ref().ok_or(gufo_cache::Error::Logic("inactive component lease"))
    }

    fn slot_ref(&self) -> CacheResult<&R::State> {
        self.slot_lease()?.slot()
    }

    fn history(&self) -> CacheResult<&ExecutionHistory> {
        self.history.as_ref().ok_or(gufo_cache::Error::Logic("component lease has no history"))
    }

    pub fn state(&self) -> Result<&R::State> {
        Ok(self.slot_ref()?)
    }

    pub fn state_mut(&mut self) -> Result<&mut R::State> {
        Ok(self
            .slot
            .as_mut()
            .ok_or(gufo_cache::Error::Logic("inactive component lease"))?
            .execution()?)
    }

    pub fn cache_hit(&self) -> bool {
        self.cached != 0
    }

    pub fn cached_tokens(&self) -> usize {
        self.cached
    }

    pub fn restored_snapshot_bytes(&self) -> usize {
        self.restored
    }

    pub fn restore_ms(&self) -> f64 {
        self.restore_time
    }

    /// Whether this lease keeps what it captures; false for a read-only
    /// request (`cache_capture: false`).
    pub fn capturing(&self) -> bool {
        self.capture
    }

    pub fn restored_from_disk(&self) -> bool {
        self.disk_hit
    }

    pub fn lookup(&self) -> ContinuationLookup {
        self.lookup_result
    }

    /// The prompt this lease was acquired for.
    pub fn prompt(&self) -> &[Token] {
        &self.prompt
    }

    /// Restores the deepest usable candidate into the leased slot, or
    /// starts cold, then reconciles the runner's state (the rest of
    /// `Acquire`).
    #[allow(clippy::too_many_arguments)]
    fn prepare(
        &mut self,
        found: &PrefixLookup,
        live: &mut Option<BorrowedLocation>,
        reply_starts: Vec<usize>,
        reply_ends: Vec<usize>,
        common: usize,
        context: Option<Arc<R::PromptContext>>,
        lora: &RequestLora,
        reuse: bool,
        cancelled: Option<&CancellationCheck>,
        stop_at_eos: bool,
        mut run_copies: Option<RestoreRunner<'_>>,
    ) -> Result<()> {
        let shared = self.shared.clone();
        let runner = shared.runner.clone();
        {
            let state = self.state_mut()?;
            state.set_cancellation_check(cancelled.cloned());
            state.set_stop_at_eos(stop_at_eos)?;
            runner.set_prompt_context(state, context.as_ref())?;
            lora.install(&*runner, state)?;
        }
        let started = Instant::now();
        // Cold acquisition has already reset the slot. Only an attempted
        // restore (or an unusable live frontier) needs another reset.
        let mut clean = live.is_none();
        let prompt_tokens = self.prompt.len();
        // A frontier captured between prefill passes cannot select the next
        // token of a prompt that ends there, and a runner may refuse other
        // prompts; serve those from a shallower boundary.
        let decodable = |state: &R::State, boundary: usize| {
            (boundary < prompt_tokens || runner.has_decode_frontier(state))
                && runner.can_continue(state, prompt_tokens)
        };
        // Prefill must not resume inside an indivisible input of this
        // prompt, which a checkpoint from another prompt with the same
        // tokens can do (#1011).
        let whole_inputs = |boundary: usize| {
            context.as_ref().is_none_or(|context| context.prefill_stop(boundary, false) == boundary)
        };
        if let Some(selected) = &found.selected
            && live.is_some()
        {
            let boundary = selected.boundary as usize;
            if !decodable(self.slot_ref()?, boundary) || !whole_inputs(boundary) {
                *live = None;
                let mut state = lock(&shared.state);
                let entry = &mut state.entries[self.index];
                entry.branch = Some(Arc::new(0));
                entry.durable = None;
            }
        }
        let mut restored = live.is_some();
        if live.is_some() {
            self.cached = found.selected.as_ref().map_or(0, |s| s.boundary as usize);
            self.reply_starts = reply_starts;
            self.reply_ends = reply_ends;
        }
        // Prefill continues a checkpoint exactly only from an aligned
        // position. The complete prompt stays off the alignment for an
        // unchanged retry; a longer prompt takes an aligned boundary.
        let alignment = shared.alignment();
        let is_cancelled = || cancelled.is_some_and(|check| check());
        // A restore makes session pages, which at the host's free floor sheds
        // checkpoints. Keep this lookup's candidates out of those sheds until
        // the loop ends: they share the restored rows and free little.
        let mut restoring = Restoring { state: &shared.state, ids: Vec::new() };
        if !restored {
            restoring.ids.extend(
                found.candidates.iter().filter_map(|c| c.checkpoint.as_ref().map(|c| c.id())),
            );
            lock(&shared.state).restoring.extend_from_slice(&restoring.ids);
        }
        for candidate in &found.candidates {
            if restored || is_cancelled() {
                break;
            }
            let boundary = candidate.boundary as usize;
            // A generated frontier restores at its own, unaligned end.
            let generated = candidate
                .checkpoint
                .as_ref()
                .is_some_and(|c| c.purpose() == CheckpointPurpose::Generated)
                || candidate
                    .durable
                    .as_ref()
                    .is_some_and(|d| d.manifest().purpose == CheckpointPurpose::Generated);
            if candidate.live.is_some()
                || !whole_inputs(boundary)
                || (!generated && !boundary.is_multiple_of(alignment) && boundary < prompt_tokens)
            {
                continue;
            }
            let attempt = self.restore_candidate(candidate, &mut clean, &mut run_copies);
            match attempt {
                Ok(true) => {
                    if !decodable(self.slot_ref()?, boundary) {
                        let adapter = shared.adapter().clone();
                        if !adapter.invalidate(self.state_mut()?) {
                            return Err(Error::runtime("component restore reset failed"));
                        }
                        self.history = None;
                        self.settle_capture();
                        self.source = CheckpointId::default();
                        self.restored = 0;
                        self.remapped = 0;
                        self.disk_hit = false;
                        continue;
                    }
                    restored = true;
                    self.cached = boundary;
                    lock(&shared.state).entries[self.index].durable = candidate.durable.clone();
                }
                Ok(false) => {}
                Err(error) => {
                    // A failed restore falls back to a shallower candidate or
                    // a cold prefill; say why, or the miss is unexplained
                    // (Gufo #1432).
                    logging::info(
                        "cache",
                        &format!("{SCHEMA} event=restore_failed tokens={boundary} reason={error}"),
                    );
                    self.settle_capture();
                    let adapter = shared.adapter().clone();
                    if !adapter.invalidate(self.state_mut()?) {
                        return Err(error.into());
                    }
                    clean = true;
                    self.restored = 0;
                    self.remapped = 0;
                }
            }
        }
        drop(restoring);
        if !restored {
            self.settle_capture();
            let adapter = shared.adapter().clone();
            if !clean && !adapter.invalidate(self.state_mut()?) {
                return Err(Error::runtime("component cold initialization failed"));
            }
            self.history = Some(ExecutionHistory::cold(
                &shared.ledger,
                adapter.components(),
                shared.compatibility(self.adapted.as_deref()).clone(),
            )?);
        }
        // Restore and reset may clear the attachment; install it, and this
        // request's selection, again.
        let cached = self.cached;
        {
            let state = self.state_mut()?;
            runner.set_prompt_context(state, context.as_ref())?;
            lora.install(&*runner, state)?;
            runner.reconcile_state(state, cached)?;
        }
        self.restore_time = if self.restored != 0 { elapsed_ms(started) } else { 0.0 };
        // A restore keeps the backing's free segments from the idle release.
        if self.restored != 0
            && let Some(activity) = &shared.resources.backing_activity
        {
            activity();
        }
        let reuse_name = if live.is_some() {
            "live"
        } else if self.disk_hit {
            "disk"
        } else if self.cached != 0 {
            "ram"
        } else {
            "none"
        };
        self.metrics.reuse = reuse_name;
        self.metrics.selection_reason = found.reason as u32;
        self.metrics.selected = self.cached;
        self.metrics.restored_bytes = self.restored;
        self.metrics.remapped_bytes = self.remapped;
        let mut nearest = 0;
        for candidate in &found.candidates {
            let boundary = candidate.boundary as usize;
            let deepest = if candidate.live.is_some() {
                &mut self.metrics.deepest_live
            } else if candidate.checkpoint.is_some() {
                &mut self.metrics.deepest_ram
            } else {
                &mut self.metrics.deepest_disk
            };
            *deepest = (*deepest).max(boundary);
            nearest = nearest.max(boundary);
        }
        self.lookup_result = ContinuationLookup {
            miss_reason: if self.cached != 0 {
                ""
            } else if !reuse {
                "disabled"
            } else if common != 0 || nearest != 0 {
                "no_compatible_boundary"
            } else {
                "no_checkpoint"
            },
            common_prefix_tokens: if self.cached != 0 { 0 } else { common },
            checkpoint_tokens: if self.cached != 0 { self.cached } else { nearest },
        };
        logging::info(
            "cache",
            &format!(
                "{SCHEMA} event=acquire reuse={reuse_name} selected_tokens={} restored_bytes={} \
                 remapped_bytes={} restore_ms={:.3}",
                self.cached, self.restored, self.remapped, self.restore_time
            ),
        );
        if let Some(estimate) = shared.adapter().cost() {
            logging::info(
                "cache",
                &format!(
                    "{SCHEMA} event=cost_estimate from={} to={} prefill_ms={:.6} restore_ms={:.6}",
                    self.cached,
                    prompt_tokens,
                    1000.0
                        * estimate.prefill_seconds(self.cached as Rows, prompt_tokens as Rows)?,
                    1000.0 * estimate.restore_seconds(self.restored, self.disk_hit)?
                ),
            );
        }
        Ok(())
    }

    /// Restores one RAM or disk candidate; false when the candidate has no
    /// usable source.
    fn restore_candidate(
        &mut self,
        candidate: &PrefixCandidate,
        clean: &mut bool,
        run_copies: &mut Option<RestoreRunner<'_>>,
    ) -> CacheResult<bool> {
        let shared = self.shared.clone();
        let adapter = shared.adapter().clone();
        if let Some(checkpoint) = &candidate.checkpoint {
            let positions: Vec<ComponentPosition> =
                checkpoint.components().iter().map(|c| c.position).collect();
            *clean = false;
            let slot =
                self.slot.as_mut().ok_or(gufo_cache::Error::Logic("inactive component lease"))?;
            // Chunks whose storage the adapter may share take no load: say
            // where they are. Rows still borrowed from a slot are left out;
            // that slot's guard may yet copy them (Gufo #1308).
            let none = StopToken::none();
            let mut sources = Vec::new();
            let mut source_pins = Vec::new();
            let mut _source_metadata = None;
            if shared.resources.share.is_some() && adapter.capabilities().shared_restore {
                let count: usize = checkpoint
                    .components()
                    .iter()
                    .filter(|c| c.descriptor.kind == ComponentKind::AppendRows)
                    .map(|c| c.chunks.len())
                    .sum();
                // A checkpoint shorter than one chunk has none: every row is
                // in its tails, and the ledger reserves no empty allocation.
                if count != 0 {
                    _source_metadata = Some(shared.ledger.reserve(
                        ResourceCategory::Metadata,
                        count
                            * (std::mem::size_of::<gufo_cache::RowPin>()
                                + std::mem::size_of::<RestoreSource>()),
                    )?);
                }
                sources.reserve(count);
                source_pins.reserve(count);
                for c in checkpoint.components() {
                    if c.descriptor.kind != ComponentKind::AppendRows {
                        continue;
                    }
                    for chunk in &c.chunks {
                        let storage = chunk.storage();
                        if storage.borrowed_from().is_some() {
                            continue;
                        }
                        let pin = storage.pin_rows(&none)?;
                        let bytes = (chunk.end() - chunk.first()) as usize * c.descriptor.row_bytes;
                        let Some(view) = pin.bytes() else {
                            continue;
                        };
                        if pin.location().is_some() || view.len() < bytes {
                            continue;
                        }
                        sources.push(RestoreSource {
                            component: c.descriptor.id,
                            first: chunk.first(),
                            end: chunk.end(),
                            bytes: view.prefix(bytes)?,
                        });
                        source_pins.push(pin);
                    }
                }
            }
            // Rows the adapter took in place, ascending per component.
            let taken = adapter.begin_shared_restore(slot.execution()?, &positions, &sources)?;
            let taken_bytes: usize = taken
                .iter()
                .map(|rows| {
                    checkpoint
                        .components()
                        .iter()
                        .filter(|c| c.descriptor.id == rows.component)
                        .map(|c| (rows.end - rows.first) as usize * c.descriptor.row_bytes)
                        .sum::<usize>()
                })
                .sum();
            self.remapped += taken_bytes;
            // Every pin outlives all submitted loads, including the failure
            // drain. Borrowed views name immutable native rows; materialized
            // views name assigned host backing.
            let pin_count: usize = checkpoint
                .components()
                .iter()
                .map(|c| {
                    c.chunks.len()
                        + usize::from(c.tail.is_some())
                        + usize::from(c.private_state.is_some())
                })
                .sum();
            let _pin_metadata = if pin_count != 0 {
                Some(shared.ledger.reserve(
                    ResourceCategory::Metadata,
                    pin_count * std::mem::size_of::<gufo_cache::RowPin>(),
                )?)
            } else {
                None
            };
            let mut pins = Vec::with_capacity(pin_count);
            for c in checkpoint.components() {
                if let Some(private_state) = &c.private_state {
                    pins.push(private_state.pin_rows(&none)?);
                }
                for chunk in &c.chunks {
                    pins.push(chunk.storage().pin_rows(&none)?);
                }
                if let Some(tail) = &c.tail {
                    pins.push(tail.pin_rows(&none)?);
                }
            }
            let restore_bytes: usize = checkpoint
                .components()
                .iter()
                .map(|c| {
                    if c.descriptor.kind == ComponentKind::PrivateState {
                        c.descriptor.state_bytes
                    } else {
                        c.position.valid_rows as usize * c.descriptor.row_bytes
                    }
                })
                .sum::<usize>()
                .saturating_sub(taken_bytes);
            let mut restored = 0;
            // Restore streams only: this may run beside decode rounds.
            let mut copies = || -> CacheResult<()> {
                // Restores take their own streams; a busy class falls back to the
                // shared pool rather than wait.
                let acquire = || {
                    shared
                        .resources
                        .restore_stream
                        .as_ref()
                        .and_then(|lease| lease())
                        .or_else(|| (shared.resources.stream)())
                };
                let mut transfers = TransferBatch::new(shared.resources.transfer_batch_size)?;
                let mut base = 0;
                for c in checkpoint.components() {
                    let d = c.descriptor;
                    // Loads rows [first, end), whose bytes start at the
                    // region's, except those the adapter already took in
                    // place (Gufo #1308), which count as restored.
                    let mut load = |region: Region,
                                    first: Rows,
                                    end: Rows,
                                    transfers: &mut TransferBatch|
                     -> CacheResult<()> {
                        let mut pieces = Vec::new();
                        if d.kind == ComponentKind::PrivateState {
                            pieces.push((region, first, end));
                        } else {
                            let offset = |row: Rows| (row - first) as usize * d.row_bytes;
                            let mut at = first;
                            for rows in taken.iter().filter(|rows| rows.component == d.id) {
                                if rows.end <= at {
                                    continue;
                                }
                                if rows.first >= end {
                                    break;
                                }
                                if rows.first > at {
                                    pieces.push((
                                        region.sub(offset(at), offset(rows.first) - offset(at))?,
                                        at,
                                        rows.first,
                                    ));
                                }
                                let skip = rows.end.min(end);
                                restored += (skip - rows.first.max(at)) as usize * d.row_bytes;
                                at = skip;
                            }
                            if at < end || first == end {
                                pieces.push((
                                    region.sub(offset(at), region.len() - offset(at))?,
                                    at,
                                    end,
                                ));
                            }
                        }
                        for (region, first, end) in pieces {
                            let state = slot.execution()?;
                            transfers.add(&acquire, |stream| {
                                if d.kind == ComponentKind::PrivateState {
                                    adapter.load_private(state, d.id, &region, stream)
                                } else {
                                    adapter.copy_rows_in(state, d.id, first, end, &region, stream)
                                }
                            })?;
                            restored += region.len();
                        }
                        Ok(())
                    };
                    let view = |pin: &gufo_cache::RowPin, bytes: usize| -> CacheResult<Region> {
                        pin.bytes()
                            .ok_or(gufo_cache::Error::Logic("RAM source has no readable view"))?
                            .prefix(bytes)
                    };
                    if c.private_state.is_some() {
                        let region = view(&pins[base], d.state_bytes)?;
                        load(region, 0, 0, &mut transfers)?;
                        base += 1;
                    }
                    if !d.kind.has_rows() {
                        continue;
                    }
                    let full_end = c.position.valid_rows / d.rows_per_chunk * d.rows_per_chunk;
                    let tail_bytes = (c.position.valid_rows - full_end) as usize * d.row_bytes;
                    let mut loaded_tail = false;
                    let mut i = 0;
                    while i < c.chunks.len() {
                        let chunk = &c.chunks[i];
                        let mut end = chunk.end();
                        let mut joined = view(
                            &pins[base + i],
                            (chunk.end() - chunk.first()) as usize * d.row_bytes,
                        )?;
                        let mut next = i + 1;
                        while next < c.chunks.len() && c.chunks[next].first() == end {
                            let following = &c.chunks[next];
                            let region = view(
                                &pins[base + next],
                                (following.end() - following.first()) as usize * d.row_bytes,
                            )?;
                            if !region.follows(&joined) {
                                break;
                            }
                            joined = joined.join(&region)?;
                            end = following.end();
                            next += 1;
                        }
                        if next == c.chunks.len() && c.tail.is_some() && end == full_end {
                            let region = view(&pins[base + c.chunks.len()], tail_bytes)?;
                            if region.follows(&joined) {
                                joined = joined.join(&region)?;
                                end = c.position.valid_rows;
                                loaded_tail = true;
                            }
                        }
                        load(joined, chunk.first(), end, &mut transfers)?;
                        i = next;
                    }
                    base += c.chunks.len();
                    if c.tail.is_some() {
                        if !loaded_tail {
                            let region = view(&pins[base], tail_bytes)?;
                            load(region, full_end, c.position.valid_rows, &mut transfers)?;
                        }
                        base += 1;
                    }
                }
                transfers.finish()
            };
            match run_copies.as_mut() {
                Some(run) => run(restore_estimate(restore_bytes, false), &mut copies)?,
                None => copies()?,
            }
            self.restored = restored;
            if !adapter.validate(slot.execution()?, &positions)? {
                return Err(gufo_cache::Error::Runtime(
                    "component RAM restore validation failed".into(),
                ));
            }
            self.history = Some(ExecutionHistory::restored(&shared.ledger, checkpoint)?);
            self.source = checkpoint.id();
            // Another session's capture may have evicted the record while the
            // copies ran. The pins kept its rows, and the restore validated:
            // keep it rather than prefill the whole prompt again.
            if lock(&shared.state).retention.touch(checkpoint.id()).is_err() {
                logging::info(
                    "cache",
                    &format!("{SCHEMA} event=restore_source_evicted tokens={}", candidate.boundary),
                );
            }
            return Ok(true);
        }
        let (Some(durable), Some(streaming)) = (&candidate.durable, &shared.streaming) else {
            return Ok(false);
        };
        *clean = false;
        let mut timing = TransferTiming::default();
        let id = durable.manifest().checkpoint;
        // The restored history shares no RAM chunks, so its next capture
        // needs backing for the whole checkpoint: commit it off this thread
        // while the restore reads, along with the backing of restores not
        // captured yet.
        self.settle_capture(); // An earlier candidate that failed.
        if self.capture {
            self.pending_capture = payload_bytes(durable.manifest());
            let pending =
                shared.pending_capture_bytes.fetch_add(self.pending_capture, Ordering::AcqRel)
                    + self.pending_capture;
            if let Some(prepare) = &shared.resources.prepare_capture {
                prepare(pending);
            }
        }
        let failure_state = shared.state.clone();
        let mut dependency_failed = |private_file: bool, file: DiskFileId| {
            let mut guard = lock(&failure_state);
            let state = &mut *guard;
            if let Some(catalog) = state.catalog.as_mut() {
                catalog.invalidate(private_file, file, state.retention.index_mut());
            }
        };
        let slot =
            self.slot.as_mut().ok_or(gufo_cache::Error::Logic("inactive component lease"))?;
        let estimate = restore_estimate(payload_bytes(durable.manifest()), true);
        // A read-only lease captures nothing: no backing to wait for.
        let await_capture = shared.resources.await_capture.clone().filter(|_| self.capture);
        let mut beside = run_copies.as_mut().map(|run| {
            move |copies: &mut (dyn FnMut() -> CacheResult<()> + Send)| {
                // Beside decoders the restore can outrun the backing its
                // capture needs: wait for it here, not in the capture on the
                // serving thread.
                run(estimate, &mut || {
                    copies()?;
                    if gufo_cache::streaming::copying_beside_decode()
                        && let Some(wait) = &await_capture
                    {
                        wait();
                    }
                    Ok(())
                })
            }
        });
        let restored = streaming.restore_with(
            id,
            shared.partition_digest(self.adapted.as_deref()),
            adapter.as_ref(),
            slot.execution()?,
            &mut timing,
            &StopToken::none(),
            None,
            Some(&mut dependency_failed),
            beside.as_mut().map(|run| run as gufo_cache::streaming::RestoreCopyRunner<'_>),
        )?;
        if !restored {
            return Ok(false);
        }
        self.disk_hit = true;
        self.restored = timing.bytes as usize;
        logging::info(
            "cache",
            &format!(
                "{SCHEMA} event=disk_restore tokens={} bytes={} pieces={} stream_acquire_ms={} \
                 stream_wait_ms={} filesystem_ms={} checksum_ms={} staging_wait_ms={}",
                candidate.boundary,
                timing.bytes,
                timing.pieces,
                timing.stream_acquire_ns as f64 / 1e6,
                timing.stream_wait_ns as f64 / 1e6,
                timing.filesystem_ns as f64 / 1e6,
                timing.checksum_ns as f64 / 1e6,
                timing.staging_wait_ns as f64 / 1e6
            ),
        );
        self.history = Some(ExecutionHistory::restored_unshared(
            &shared.ledger,
            adapter.components(),
            shared.compatibility(self.adapted.as_deref()).clone(),
        )?);
        let mut guard = lock(&shared.state);
        if let Some(catalog) = guard.catalog.as_mut() {
            let _ = catalog.touch(id);
        }
        Ok(true)
    }

    pub fn has_snapshot_for(&self, tokens: &[Token]) -> bool {
        let shared = &self.shared;
        let state = lock(&shared.state);
        state
            .index()
            .has_checkpoint(
                &shared.query(
                    shared.compatibility(self.adapted.as_deref()),
                    tokens,
                    at(&self.input, tokens.len()),
                ),
                tokens.len() as Rows,
            )
            .unwrap_or(false)
    }

    pub fn try_reserve_snapshot(
        &mut self,
        bytes: usize,
        boundary: usize,
        fallback: bool,
        purpose: SnapshotPurpose,
        tokens: &[Token],
    ) -> bool {
        if !self.capture {
            return false;
        }
        let shared = &self.shared;
        let disk = shared.queue.is_some();
        // Grids stay in RAM, except the one this lease persists.
        let ram_only = purpose == SnapshotPurpose::History && !self.disk_grid(boundary);
        if !shared.ram_enabled && (!disk || ram_only) {
            return false;
        }
        if boundary == 0
            || boundary > self.prompt.len()
            || (bytes > shared.budget && (!disk || ram_only))
        {
            return false;
        }
        let tokens = if tokens.is_empty() { &self.prompt[..boundary] } else { tokens };
        // A capture within the disk step has nowhere to go when the RAM
        // cache is off: refuse it here so callers do not log it as failed.
        // A lookup that cannot reserve its metadata leaves the decision to
        // persistence, which then refuses the write.
        if !shared.ram_enabled
            && purpose != SnapshotPurpose::BranchPoint
            && shared
                .within_disk_step(
                    tokens,
                    &at(&self.input, tokens.len()),
                    &shared.partition_digest(self.adapted.as_deref()),
                )
                .unwrap_or(false)
        {
            return false;
        }
        self.capture_boundary = boundary;
        self.capture_tokens = tokens.to_vec();
        self.preserve_source = fallback;
        self.purpose = purpose;
        true
    }

    pub fn skip_snapshot(&mut self, reason: SnapshotEventReason, bytes: usize, boundary: usize) {
        logging::info(
            "cache",
            &format!(
                "{SCHEMA} event=snapshot_skipped reason={} tokens={boundary} bytes={bytes}",
                reason_number(reason)
            ),
        );
    }

    /// New payload capacity a capture of the current frontier adds.
    pub fn capture_bytes(&self) -> Result<usize> {
        Ok(self.frontier_payload_bytes()?)
    }

    /// [`capture_bytes`](Self::capture_bytes) in the cache's terms; fails
    /// for a state invalidated or rewound since its last capture.
    fn frontier_payload_bytes(&self) -> CacheResult<usize> {
        let positions = self.shared.adapter().positions(self.slot_ref()?);
        self.history()?.new_payload_bytes(&positions)
    }

    /// New payload capacity an in-pass capture at `boundary` adds.
    /// The same for a checkpoint taken at `boundary` inside a prefill pass.
    /// `None` when the adapter cannot take one there: the caller captures at
    /// a pass boundary instead. Never a reason to fail the request (Gufo
    /// #1240).
    pub fn capture_bytes_at(&self, boundary: usize) -> Result<Option<usize>> {
        let positions =
            self.shared.adapter().prefill_checkpoint_positions(self.slot_ref()?, boundary as Rows);
        match self.history()?.new_payload_bytes(&positions) {
            Ok(bytes) => Ok(Some(bytes)),
            // An in-pass checkpoint is an optimisation; the adapter refusing
            // one here must not fail the request.
            Err(gufo_cache::Error::InvalidArgument(reason)) => {
                logging::info(
                    "cache",
                    &format!(
                        "{SCHEMA} event=in_pass_unsupported tokens={boundary} cached_tokens={} \
                         reason={reason}",
                        self.cached
                    ),
                );
                Ok(None)
            }
            Err(error) => Err(error.into()),
        }
    }

    /// Captures the slot's current frontier for the reserved boundary.
    /// Fails when nothing was captured: refused for capacity, failed, or a
    /// disk-only capture within the disk step of an earlier one.
    pub fn capture(&mut self) -> Result<ComponentSnapshot> {
        self.capture_reporting().map_err(Error::from)
    }

    /// [`capture`](Self::capture) that tells a refusal for lack of room,
    /// with its reason and site, from any other failure.
    fn capture_reporting(&mut self) -> std::result::Result<ComponentSnapshot, CaptureError> {
        let started = Instant::now();
        let captured = self.capture_scoped();
        // After this capture, a restored history shares its chunks like any
        // other.
        self.settle_capture();
        if let Ok(snapshot) = &captured {
            logging::info(
                "cache",
                &format!(
                    "{SCHEMA} event=captured tokens={} bytes={} capture_ms={:.3}",
                    self.capture_tokens.len(),
                    snapshot.bytes,
                    elapsed_ms(started)
                ),
            );
        }
        captured
    }

    /// Logs why the capture of `bytes` was refused and returns the
    /// refusal. `requested` is what `site` asked for: the payload for RAM,
    /// the metadata or staged bytes for the disk-only path.
    fn refused(
        &self,
        reason: &'static str,
        site: &'static str,
        bytes: usize,
        requested: usize,
    ) -> CaptureError {
        // The backing the refused capture had and what stopped it growing: a
        // refusal far below the budget is the host's reserve, not the budget
        // (Gufo #1903). The committed bytes include those given back under
        // host pressure, and the payload capacity sits below the budget by
        // the metadata share (Gufo #1995).
        let resources = &self.shared.resources;
        let backing = resources.backing_metrics.as_ref().map_or_else(String::new, |metrics| {
            let limit = resources.backing_limit.as_ref().and_then(|limit| limit());
            let metrics = metrics();
            format!(
                " backing_committed_bytes={} backing_surrendered_bytes={} \
                 backing_capacity_bytes={} backing_limited={}",
                metrics.committed_bytes,
                metrics.surrendered_bytes,
                metrics.capacity_bytes,
                limit.unwrap_or("none")
            )
        });
        logging::info(
            "cache",
            &format!(
                "{SCHEMA} event=capture_refused reason={reason} tokens={} bytes={bytes} \
                 budget_bytes={} site={site} requested_bytes={requested} \
                 ledger_ram_bytes={}{backing}",
                self.capture_tokens.len(),
                self.shared.budget,
                self.shared.ledger.snapshot().ram_bytes
            ),
        );
        CaptureError::Refused { reason, site }
    }

    fn failed(error: &gufo_cache::Error) {
        logging::info("cache", &format!("{SCHEMA} event=capture_failed reason={error}"));
    }

    /// The capture inside the adapter's capture scope
    /// ([`Adapter::begin_capture`]): this lease holds the slot and runs
    /// nothing on it until the scope ends, after every copy of the capture
    /// completed. Rows it lends were settled when lent; the slot's guard
    /// keeps them until their readers drained.
    fn capture_scoped(&mut self) -> std::result::Result<ComponentSnapshot, CaptureError> {
        let adapter = self.shared.adapter().clone();
        let slot = self
            .slot
            .as_mut()
            .ok_or(gufo_cache::Error::Logic("inactive component lease"))?
            .capture_slot()?;
        let scope = match adapter.begin_capture(slot) {
            Ok(scope) => scope,
            Err(error) => {
                Self::failed(&error);
                return Err(error.into());
            }
        };
        let captured = self.capture_checkpoint();
        drop(scope);
        captured
    }

    fn capture_checkpoint(&mut self) -> std::result::Result<ComponentSnapshot, CaptureError> {
        let shared = self.shared.clone();
        let adapter = shared.adapter().clone();
        let positions = adapter.positions(self.slot_ref()?);
        let bytes = self.history()?.new_payload_bytes(&positions)?;
        if !shared.ram_enabled || bytes > shared.budget {
            let reason = if shared.ram_enabled { "over_budget" } else { "ram_off" };
            return match self.capture_durable() {
                Ok(Some(snapshot)) => Ok(snapshot),
                Ok(None) => {
                    Err(gufo_cache::Error::Runtime("checkpoint within the disk step".into()).into())
                }
                Err(DurableError::Refused { site, requested }) => {
                    Err(self.refused(reason, site, bytes, requested))
                }
                Err(DurableError::Failed(error)) if error.is_exhausted() => {
                    Err(self.refused(reason, "other", bytes, 0))
                }
                Err(DurableError::Failed(error)) => {
                    Self::failed(&error);
                    Err(error.into())
                }
            };
        }
        let capture_tokens = self.capture_tokens.clone();
        let mut retain = retention_request(
            shared.compatibility(self.adapted.as_deref()),
            &self.input,
            self.prompt.len(),
            &capture_tokens,
            self.purpose,
            self.stable,
            self.source,
            self.preserve_source,
            bytes,
            &self.edit_boundaries,
            self.cached,
        );
        self.serving_turn(&mut retain);
        let reclaim = || shared.reclaim_for(&retain, false) == Reclaim::Freed;
        let generated = self.generated_frontier;
        let purpose = match self.purpose {
            _ if self.generated_frontier => CheckpointPurpose::Generated,
            SnapshotPurpose::History => CheckpointPurpose::Grid,
            SnapshotPurpose::BranchPoint => CheckpointPurpose::Learned,
            _ => CheckpointPurpose::Prompt,
        };
        let request = CheckpointRequest {
            tokens: &capture_tokens,
            input: self.input.through(capture_tokens.len() as Rows),
            positions: positions.clone(),
            purpose,
            rank: 0,
        };
        let history = self
            .history
            .as_mut()
            .ok_or(gufo_cache::Error::Logic("component lease has no history"))?;
        let slot = RefCell::new(
            self.slot.as_mut().ok_or(gufo_cache::Error::Logic("inactive component lease"))?,
        );
        let mut outcome = None;
        loop {
            let captured_capacity = Cell::new(0usize);
            let borrowed_capacity = Cell::new(0usize);
            let copied_payload = Cell::new(0usize);
            let shared_capacity = Cell::new(0usize);
            let buffers: RefCell<Vec<Option<CaptureBuffer<DynAdapter<R>>>>> =
                RefCell::new(Vec::new());
            let borrowed: RefCell<Vec<Option<Region>>> = RefCell::new(Vec::new());
            // Payloads that share their rows' storage; they need no buffer
            // (Gufo #1308).
            let shared_payloads: RefCell<Vec<Option<gufo_cache::Payload>>> =
                RefCell::new(Vec::new());
            let next_buffer = Cell::new(0usize);
            let mut buffer_metadata = None;
            let result = history.capture(
                &request,
                &mut |_request: &PayloadRequest| {
                    let i = next_buffer.get();
                    next_buffer.set(i + 1);
                    if let Some(storage) =
                        shared_payloads.borrow_mut().get_mut(i).and_then(Option::take)
                    {
                        captured_capacity.set(captured_capacity.get() + storage.bytes());
                        borrowed_capacity.set(borrowed_capacity.get() + storage.bytes());
                        shared_capacity.set(shared_capacity.get() + storage.bytes());
                        return Ok(storage);
                    }
                    let buffer = buffers
                        .borrow_mut()
                        .get_mut(i)
                        .and_then(Option::take)
                        .ok_or(gufo_cache::Error::Logic("missing capture buffer"))?;
                    let view = borrowed.borrow().get(i).cloned().flatten();
                    let storage = match view {
                        None => buffer.finish()?,
                        Some(view) => {
                            let mut lease = slot.borrow_mut();
                            buffer.borrow(&mut **lease, Some(view))?
                        }
                    };
                    captured_capacity.set(captured_capacity.get() + storage.bytes());
                    if borrowed.borrow()[i].is_some() {
                        borrowed_capacity.set(borrowed_capacity.get() + storage.bytes());
                    }
                    Ok(storage)
                },
                Some(&mut |payloads: &[PayloadRequest]| {
                    buffer_metadata = Some(shared.ledger.reserve(
                        ResourceCategory::Metadata,
                        payloads.len().max(1)
                            * (std::mem::size_of::<CaptureBuffer<DynAdapter<R>>>()
                                + std::mem::size_of::<Option<Region>>()
                                + std::mem::size_of::<usize>()
                                + std::mem::size_of::<Option<gufo_cache::Payload>>()),
                    )?);
                    // Rows whose pages the cache can share cost no backing
                    // and no copy, now or when the slot moves on; only for an
                    // adapter that keeps its writes off shared pages and
                    // restores them (`Capabilities::shared_restore`).
                    let share_rows = shared
                        .resources
                        .share
                        .as_ref()
                        .filter(|_| adapter.capabilities().shared_restore);
                    // Small row and tail allocations must not split the
                    // remaining runs that larger private states require.
                    let mut order: Vec<usize> = (0..payloads.len()).collect();
                    order.sort_by(|&a, &b| {
                        payloads[b].bytes.cmp(&payloads[a].bytes).then(a.cmp(&b))
                    });
                    loop {
                        // A generated frontier is optional: it needs room
                        // for one more capture after it.
                        if generated && let Some(can_capture) = &shared.resources.can_capture {
                            let _metadata = shared.ledger.reserve(
                                ResourceCategory::Metadata,
                                2 * payloads.len().max(1) * std::mem::size_of::<PayloadRequest>(),
                            )?;
                            let mut with_headroom = Vec::with_capacity(2 * payloads.len());
                            with_headroom.extend_from_slice(payloads);
                            with_headroom.extend_from_slice(payloads);
                            if !can_capture(&with_headroom) {
                                if reclaim() {
                                    continue;
                                }
                                return Err(gufo_cache::Error::Runtime(FRONTIER_HEADROOM.into()));
                            }
                        }
                        let allocated = (|| -> CacheResult<()> {
                            if let Some(can_capture) = &shared.resources.can_capture
                                && !can_capture(payloads)
                            {
                                return Err(gufo_cache::Error::Exhausted);
                            }
                            let mut buffers = buffers.borrow_mut();
                            let mut borrowed = borrowed.borrow_mut();
                            let mut shared_payloads = shared_payloads.borrow_mut();
                            buffers.clear();
                            borrowed.clear();
                            shared_payloads.clear();
                            buffers.resize_with(payloads.len(), || None);
                            borrowed.resize(payloads.len(), None);
                            shared_payloads.resize_with(payloads.len(), || None);
                            let lease = slot.borrow();
                            let state = lease.slot()?;
                            for &i in &order {
                                let payload = &payloads[i];
                                let rows = payload.category == ResourceCategory::BackingAssigned;
                                let mut view = None;
                                if rows && let Some(share) = share_rows {
                                    let lent = adapter.borrow_rows_view(
                                        state,
                                        payload.component,
                                        payload.first,
                                        payload.end,
                                    );
                                    if let Some(lent) =
                                        lent.as_ref().filter(|lent| !lent.is_empty())
                                        && let Some(storage) = share(payload, lent)
                                    {
                                        shared_payloads[i] = Some(storage);
                                        continue;
                                    }
                                    view = Some(lent);
                                }
                                let buffer = (shared.resources.allocate)(payload)?;
                                let can_borrow = buffer.can_borrow();
                                buffers[i] = Some(buffer);
                                borrowed[i] = if can_borrow && rows {
                                    view.unwrap_or_else(|| {
                                        adapter.borrow_rows_view(
                                            state,
                                            payload.component,
                                            payload.first,
                                            payload.end,
                                        )
                                    })
                                } else {
                                    None
                                };
                            }
                            Ok(())
                        })();
                        match allocated {
                            Ok(()) => break,
                            Err(error) if error.is_exhausted() => {
                                // No transfer has started. Release partial
                                // allocations before eviction, keeping the
                                // plan's shared chunks alive.
                                borrowed.borrow_mut().clear();
                                buffers.borrow_mut().clear();
                                shared_payloads.borrow_mut().clear();
                                if !reclaim() {
                                    return Err(error);
                                }
                            }
                            Err(error) => return Err(error),
                        }
                    }
                    let lease = slot.borrow();
                    let state = lease.slot()?;
                    let buffers = buffers.borrow();
                    let borrowed = borrowed.borrow();
                    let taken: Vec<bool> =
                        shared_payloads.borrow().iter().map(Option::is_some).collect();
                    let acquire = || (shared.resources.stream)();
                    let mut transfers = TransferBatch::new(shared.resources.transfer_batch_size)?;
                    let mut i = 0;
                    while i < payloads.len() {
                        if taken[i] || borrowed[i].is_some() {
                            i += 1;
                            continue;
                        }
                        let payload = &payloads[i];
                        let first = buffers[i]
                            .as_ref()
                            .ok_or(gufo_cache::Error::Logic("missing capture buffer"))?;
                        let mut region = first.region().prefix(payload.bytes)?;
                        let mut end = payload.end;
                        let mut next = i + 1;
                        if payload.category != ResourceCategory::PrivateState {
                            while next < payloads.len()
                                && !taken[next]
                                && borrowed[next].is_none()
                                && payloads[next].component == payload.component
                                && payloads[next].category != ResourceCategory::PrivateState
                                && payloads[next].first == end
                            {
                                let Some(following) = buffers[next].as_ref() else {
                                    break;
                                };
                                let following = following.region().prefix(payloads[next].bytes)?;
                                if !following.follows(&region) {
                                    break;
                                }
                                region = region.join(&following)?;
                                end = payloads[next].end;
                                next += 1;
                            }
                        }
                        transfers.add(&acquire, |stream| {
                            if payload.category == ResourceCategory::PrivateState {
                                adapter.capture_private(state, payload.component, &region, stream)
                            } else {
                                adapter.copy_rows_out(
                                    state,
                                    payload.component,
                                    payload.first,
                                    end,
                                    &region,
                                    stream,
                                )
                            }
                        })?;
                        copied_payload.set(copied_payload.get() + region.len());
                        i = next;
                    }
                    transfers.finish()
                }),
            );
            drop(buffer_metadata);
            match result {
                Ok(checkpoint) => {
                    outcome = Some((
                        checkpoint,
                        captured_capacity.get(),
                        borrowed_capacity.get(),
                        copied_payload.get(),
                        shared_capacity.get(),
                    ));
                    break;
                }
                Err(error) if error.is_exhausted() => {
                    if !reclaim() {
                        break;
                    }
                }
                Err(gufo_cache::Error::Runtime(message)) if message == FRONTIER_HEADROOM => {
                    // Do not bypass the foreground reserve through optional
                    // disk staging. The live frontier stays usable until its
                    // slot is reassigned.
                    logging::info("cache", "event=frontier_capture_refused reason=headroom");
                    return Ok(ComponentSnapshot { checkpoint: None, durable: None, bytes: 0 });
                }
                Err(error) => {
                    Self::failed(&error);
                    return Err(error.into());
                }
            }
        }
        let Some((checkpoint, captured, borrowed, copied, shared_bytes)) = outcome else {
            // RAM refused the copy. No disk fallback for this capture: RAM
            // was its only place.
            let mut site = "ram";
            let mut requested = bytes;
            if shared.queue.is_some()
                && (self.purpose != SnapshotPurpose::History
                    || self.disk_grid(self.capture_tokens.len()))
            {
                // The disk fallback returning nothing already holds a
                // checkpoint within its step of this boundary.
                site = "disk_step";
                requested = 0;
                match self.capture_durable() {
                    Ok(Some(snapshot)) => return Ok(snapshot),
                    Ok(None) => {}
                    // Disk staging or its metadata did not fit either.
                    Err(DurableError::Refused { site: at, requested: asked }) => {
                        site = at;
                        requested = asked;
                    }
                    Err(DurableError::Failed(error)) if error.is_exhausted() => site = "other",
                    Err(DurableError::Failed(error)) => {
                        Self::failed(&error);
                        return Err(error.into());
                    }
                }
            }
            return Err(self.refused("byte_capacity", site, bytes, requested));
        };
        self.metrics.captures += 1;
        self.metrics.captured_checkpoint_ids.push(checkpoint.id().0);
        self.metrics.captured_bytes += captured;
        self.metrics.borrowed_capacity_bytes += borrowed;
        self.metrics.copied_payload_bytes += copied;
        self.metrics.shared_payload_bytes += shared_bytes;
        Ok(ComponentSnapshot { checkpoint: Some(checkpoint), durable: None, bytes })
    }

    /// A disk-only capture (`CaptureDurable`): rows the slot lends are read
    /// from it by the persistence job, private state and tails staged in
    /// RAM backing. `None` when an earlier disk checkpoint lies within the
    /// disk step.
    fn capture_durable(&mut self) -> std::result::Result<Option<ComponentSnapshot>, DurableError> {
        let shared = self.shared.clone();
        let grid = self.purpose == SnapshotPurpose::History;
        let copy_observed = match &shared.resources.copy_observed_rows {
            Some(copy)
                if self.persist
                    && shared.queue.is_some()
                    && (!grid || self.disk_grid(self.capture_tokens.len())) =>
            {
                copy.clone()
            }
            _ => return Err(DurableError::Refused { site: "not_persisted", requested: 0 }),
        };
        let adapter = shared.adapter().clone();
        let capture_tokens = self.capture_tokens.clone();
        let capture_input = at(&self.input, capture_tokens.len().min(self.prompt.len()));
        if !self.generated_frontier
            && self.purpose != SnapshotPurpose::BranchPoint
            && shared
                .within_disk_step(
                    &capture_tokens,
                    &capture_input,
                    &shared.partition_digest(self.adapted.as_deref()),
                )
                .unwrap_or(false)
        {
            return Ok(None);
        }
        let positions = adapter.positions(self.slot_ref()?);
        let descriptors = adapter.components().to_vec();
        let mut pieces = 0usize;
        for d in &descriptors {
            let p = positions
                .iter()
                .find(|p| p.id == d.id)
                .ok_or(gufo_cache::Error::Logic("incomplete durable capture positions"))?;
            pieces += if d.kind == ComponentKind::PrivateState {
                1
            } else {
                ((p.valid_rows - first_chunk_row(d, p.valid_rows)) / d.rows_per_chunk) as usize
                    + usize::from(!p.valid_rows.is_multiple_of(d.rows_per_chunk))
            };
        }
        // Admit metadata before vectors and owners. No append payload
        // allocation is admitted for native rows: observations may be
        // retired at any guard.
        let metadata_bytes = std::mem::size_of::<DurableCapture>()
            + std::mem::size_of::<ComponentSnapshot>()
            + capture_tokens.len() * std::mem::size_of::<Token>()
            + capture_input.len()
            + descriptors.len() * std::mem::size_of::<DiskComponent>()
            // `inherits` and `coverage`, a few pins each.
            + 2 * (std::mem::size_of::<ChunkCoverage>() + 4 * std::mem::size_of::<DiskReadPin>())
            + pieces
                * (std::mem::size_of::<DiskPayload>()
                    + std::mem::size_of::<PersistenceSource>()
                    + std::mem::size_of::<DurableCopy<DynAdapter<R>>>()
                    + 256
                    + 2 * std::mem::size_of::<PersistenceDependency>());
        // A full ledger reclaims RAM checkpoints and retries, as staging
        // does below; with nothing left to reclaim, or no pending-write slot
        // for the write (`reclaim_for`), the capture is refused (Gufo
        // #1479).
        let protected = self.disk_protected();
        let metadata_retain = self.disk_retain(&capture_tokens, metadata_bytes, &protected);
        let mut admission = loop {
            match shared.ledger.reserve(ResourceCategory::Metadata, metadata_bytes) {
                Ok(admission) => break admission,
                Err(error) if error.is_exhausted() => {
                    match shared.reclaim_for(&metadata_retain, true) {
                        Reclaim::Freed => {}
                        Reclaim::PendingFull => {
                            return Err(DurableError::Refused {
                                site: "pending_full",
                                requested: metadata_bytes,
                            });
                        }
                        Reclaim::Nothing => {
                            return Err(DurableError::Refused {
                                site: "metadata",
                                requested: metadata_bytes,
                            });
                        }
                    }
                }
                Err(error) => return Err(error.into()),
            }
        };
        let metadata = admission.convert()?;
        let prompt_tokens = self.prompt.len();
        let (branch, mut ancestor, pending_ancestor) = {
            let state = lock(&shared.state);
            let entry = &state.entries[self.index];
            let mut ancestor = entry.durable.clone();
            // The store no longer holds the ancestor's tokens; its catalog
            // trie path does while it is tracked at this epoch. An untracked
            // ancestor inherits nothing, which costs a full write, never a
            // wrong chunk.
            if let Some(previous) = &ancestor {
                let prefix = match &state.catalog {
                    Some(catalog) => catalog.is_prefix_of(
                        previous.manifest().checkpoint,
                        previous.epoch(),
                        &capture_tokens,
                    )?,
                    None => false,
                };
                if !prefix {
                    ancestor = None;
                }
            }
            // Inputs are known up to the prompt: a longer checkpoint's input
            // is its prompt's, as for this capture (`capture_input`).
            if let Some(previous) = &ancestor
                && previous.manifest().input
                    != at(&self.input, (previous.token_count() as usize).min(prompt_tokens))
            {
                ancestor = None;
            }
            // A longer prefix whose write the queue has taken but not
            // finished lends its chunks too: this write then waits for that
            // one, and fails with it. Only taken writes, so the queue holds
            // every pending one (Gufo #1549).
            let mut best_tokens = ancestor.as_ref().map_or(0, |a| a.token_count() as usize);
            let mut pending_ancestor: Option<(Arc<DurableCapture>, Arc<ChunkCoverage>)> = None;
            for queued in state.pending_durable.iter().flatten() {
                let Some(coverage) = lock(&queued.cover).coverage.clone() else {
                    continue;
                };
                if queued.queued.load(Ordering::Relaxed) == 0
                    || !same_branch(&queued.branch, &entry.branch)
                    || queued.discarding.load(Ordering::Relaxed)
                    || coverage.provides_lost()
                {
                    continue;
                }
                let queued_tokens = queued.manifest.tokens.len();
                if queued_tokens <= best_tokens
                    || queued_tokens > capture_tokens.len()
                    || queued.manifest.tokens[..] != capture_tokens[..queued_tokens]
                    || queued.manifest.input != at(&self.input, queued_tokens.min(prompt_tokens))
                {
                    continue;
                }
                pending_ancestor = Some((queued.clone(), coverage));
                best_tokens = queued_tokens;
            }
            if pending_ancestor.is_some() {
                ancestor = None;
            }
            (entry.branch.clone(), ancestor, pending_ancestor)
        };
        // What keeps the inherited chunks on disk: the queued ancestor's
        // coverage, or a pin on the published one.
        let mut inherits = None;
        if let Some((_, coverage)) = &pending_ancestor {
            inherits = Some(ChunkCoverage::new(
                CoverageHold { pins: Vec::new(), pending: Some(coverage.clone()) },
                Vec::new(),
            ));
        } else if let Some(previous) = &ancestor {
            let pin = previous.pin()?;
            if pin.is_active() {
                inherits = Some(ChunkCoverage::new(
                    CoverageHold { pins: vec![pin], pending: None },
                    Vec::new(),
                ));
            } else {
                ancestor = None;
            }
        }
        let mut dependencies = Vec::new();
        let mut manifest = DiskManifest {
            checkpoint: ExecutionHistory::allocate_checkpoint_id()?,
            lineage: match (&pending_ancestor, &ancestor) {
                (Some((pending, _)), _) => pending.manifest.lineage,
                (None, Some(ancestor)) => ancestor.manifest().lineage,
                (None, None) => self.history()?.lineage(),
            },
            compatibility: shared.partition_digest(self.adapted.as_deref()),
            input: capture_input.clone(),
            tokens: capture_tokens.clone(),
            components: Vec::with_capacity(descriptors.len()),
            purpose: if self.generated_frontier {
                CheckpointPurpose::Generated
            } else if self.purpose == SnapshotPurpose::BranchPoint {
                CheckpointPurpose::Learned
            } else if grid {
                CheckpointPurpose::Grid
            } else {
                CheckpointPurpose::Prompt
            },
            rank: 0,
        };
        let mut sources = Vec::with_capacity(pieces);
        let mut copies: Vec<DurableCopy<DynAdapter<R>>> = Vec::with_capacity(pieces);
        let mut observed = Vec::new();
        for d in &descriptors {
            let Some(p) = positions.iter().find(|p| p.id == d.id).copied() else {
                return Err(gufo_cache::Error::Logic("incomplete durable capture positions").into());
            };
            let mut component =
                DiskComponent { descriptor: *d, position: p, ..DiskComponent::default() };
            let completed = if d.kind.has_rows() {
                p.valid_rows / d.rows_per_chunk * d.rows_per_chunk
            } else {
                0
            };
            // Window components start at their first retained chunk.
            let start = first_chunk_row(d, p.valid_rows);
            let mut inherited = start;
            let ancestor_components = match (&pending_ancestor, &ancestor) {
                (Some((pending, _)), _) => Some(&pending.manifest.components),
                (None, Some(ancestor)) => Some(&ancestor.manifest().components),
                (None, None) => None,
            };
            if completed > start
                && let Some(components) = ancestor_components
                && let Some(previous) = components.iter().find(|c| c.descriptor.id == d.id)
            {
                // The ancestor's chunk j covers row previous_first + j
                // rows_per_chunk; its window never starts past this one's.
                let previous_first = first_chunk_row(d, previous.position.valid_rows);
                let skip = previous
                    .chunks
                    .len()
                    .min(((start - previous_first) / d.rows_per_chunk) as usize);
                let chunks = (previous.chunks.len() - skip)
                    .min(((completed - start) / d.rows_per_chunk) as usize);
                component.chunks = previous.chunks[skip..skip + chunks].to_vec();
                inherited = start + chunks as Rows * d.rows_per_chunk;
                if let Some((_, coverage)) = &pending_ancestor {
                    for chunk in &component.chunks {
                        let provides = &coverage.provides;
                        let at = provides.partition_point(|p| p.file() < chunk.file);
                        if let Some(found) = provides.get(at).filter(|p| p.file() == chunk.file) {
                            dependencies.push(found.clone());
                        }
                    }
                }
            }
            let mut rows = None;
            if completed > start && inherited != completed {
                let lease = self
                    .slot
                    .as_mut()
                    .ok_or(gufo_cache::Error::Logic("inactive component lease"))?;
                if let Some(view) =
                    adapter.borrow_rows_view(lease.slot()?, d.id, inherited, completed)
                {
                    let observed_rows = lease.observe(d.id, inherited, completed, view)?;
                    observed.push(Arc::downgrade(&observed_rows));
                    rows = Some(observed_rows);
                }
            }
            let mut capture =
                |first: Rows, end: Rows, private_file: bool| -> CacheResult<DiskPayload> {
                    let bytes = if d.kind == ComponentKind::PrivateState {
                        d.state_bytes
                    } else {
                        (end - first) as usize * d.row_bytes
                    };
                    let file = shared.file(0, ExecutionHistory::allocate_checkpoint_id()?.0);
                    match &rows {
                        Some(rows) if !private_file => sources.push(PersistenceSource::observed(
                            false,
                            file,
                            bytes as u64,
                            d.row_bytes,
                            rows.clone(),
                            (first - inherited) as usize * d.row_bytes,
                            copy_observed.clone(),
                        )?),
                        _ => copies.push(DurableCopy {
                            request: PayloadRequest {
                                component: d.id,
                                category: if d.kind == ComponentKind::PrivateState {
                                    ResourceCategory::PrivateState
                                } else if private_file {
                                    ResourceCategory::PrivateTail
                                } else {
                                    ResourceCategory::BackingAssigned
                                },
                                first,
                                end,
                                bytes,
                            },
                            buffer: None,
                            file,
                            private_file,
                        }),
                    }
                    Ok(DiskPayload { file, bytes: bytes as u64, checksum: 0 })
                };
            if d.kind == ComponentKind::PrivateState {
                component.private_state = Some(capture(0, 0, true)?);
            } else {
                let mut first = inherited;
                while first < completed {
                    component.chunks.push(capture(first, first + d.rows_per_chunk, false)?);
                    first += d.rows_per_chunk;
                }
                if completed != p.valid_rows {
                    component.tail = Some(capture(completed, p.valid_rows, true)?);
                }
            }
            manifest.components.push(component);
        }
        // Private states, tails, and rows the slot cannot lend are staged in
        // RAM backing, largest first. Reclaim for the staged bytes only, as
        // a disk-only capture does (`disk_retain`).
        let requests: Vec<PayloadRequest> = copies.iter().map(|copy| copy.request).collect();
        let staged: usize = requests.iter().map(|r| r.bytes).sum();
        let mut order: Vec<usize> = (0..copies.len()).collect();
        order.sort_by(|&a, &b| requests[b].bytes.cmp(&requests[a].bytes).then(a.cmp(&b)));
        let retain = self.disk_retain(&capture_tokens, staged, &protected);
        // Without the RAM cache the backing retains nothing: it is full only
        // while other captures wait to be written, and each is queued as it
        // is staged (below). Wait for those writes rather than drop this
        // checkpoint. Exact frontiers stay optional, as in the persistence
        // queue.
        let await_staging = !shared.ram_enabled && !self.generated_frontier;
        let wait_start = Instant::now();
        let mut waited = false;
        while !copies.is_empty() {
            // Read before allocating, so a release after the attempt ends
            // the staging wait below.
            let released = shared.ledger.backing_releases();
            let allocated = (|| -> CacheResult<()> {
                if let Some(can_capture) = &shared.resources.can_capture
                    && !can_capture(&requests)
                {
                    return Err(gufo_cache::Error::Exhausted);
                }
                for &i in &order {
                    copies[i].buffer = Some((shared.resources.allocate)(&requests[i])?);
                }
                Ok(())
            })();
            match allocated {
                Ok(()) => break,
                Err(error) if error.is_exhausted() => {
                    for copy in &mut copies {
                        copy.buffer = None;
                    }
                    let reclaim = shared.reclaim_for(&retain, true);
                    if reclaim == Reclaim::Freed {
                        continue;
                    }
                    if await_staging && shared.await_staging(released, wait_start + STAGING_WAIT) {
                        waited = true;
                        continue;
                    }
                    // Staging allocates from the RAM budget when the RAM
                    // cache is on, else from the disk-only backing.
                    logging::info(
                        "cache",
                        &format!(
                            "{SCHEMA} event=staging_exhausted tokens={} staged_bytes={staged} \
                             held_bytes={} backing_bytes={} waited_ms={} frontier={} ram={} \
                             ancestor_tokens={}",
                            capture_tokens.len(),
                            shared.staged_bytes(),
                            if shared.ram_enabled { shared.budget } else { shared.disk_backing },
                            wait_start.elapsed().as_millis(),
                            u8::from(self.generated_frontier),
                            u8::from(shared.ram_enabled),
                            match (&pending_ancestor, &ancestor) {
                                (Some((pending, _)), _) => pending.manifest.tokens.len() as u64,
                                (None, Some(ancestor)) => ancestor.token_count(),
                                (None, None) => 0,
                            }
                        ),
                    );
                    return Err(DurableError::Refused {
                        site: if reclaim == Reclaim::PendingFull {
                            "pending_full"
                        } else {
                            "staging"
                        },
                        requested: staged,
                    });
                }
                Err(error) => return Err(error.into()),
            }
        }
        if waited {
            logging::info(
                "cache",
                &format!(
                    "{SCHEMA} event=staging_waited tokens={} staged_bytes={staged} waited_ms={}",
                    capture_tokens.len(),
                    wait_start.elapsed().as_millis()
                ),
            );
        }
        {
            let lease = self.slot_lease()?;
            let state = lease.slot()?;
            let acquire = || (shared.resources.stream)();
            let mut transfers = TransferBatch::new(shared.resources.transfer_batch_size)?;
            for copy in &copies {
                let r = &copy.request;
                let region = copy
                    .buffer
                    .as_ref()
                    .ok_or(gufo_cache::Error::Logic("missing capture buffer"))?
                    .region()
                    .prefix(r.bytes)?;
                transfers.add(&acquire, |stream| {
                    if r.category == ResourceCategory::PrivateState {
                        adapter.capture_private(state, r.component, &region, stream)
                    } else {
                        adapter.copy_rows_out(state, r.component, r.first, r.end, &region, stream)
                    }
                })?;
            }
            transfers.finish()?;
        }
        for copy in copies {
            let Some(buffer) = copy.buffer else {
                return Err(gufo_cache::Error::Logic("missing capture buffer").into());
            };
            let payload = buffer.finish()?;
            let owner = payload
                .owner()?
                .ok_or(gufo_cache::Error::Logic("persistence source is not immutable"))?;
            self.metrics.captured_bytes += payload.bytes();
            self.metrics.copied_payload_bytes += copy.request.bytes;
            let alignment = if copy.request.category == ResourceCategory::PrivateState {
                1
            } else {
                descriptors
                    .iter()
                    .find(|d| d.id == copy.request.component)
                    .map_or(1, |d| d.row_bytes)
            };
            sources.push(PersistenceSource::committed(
                copy.private_file,
                copy.file,
                copy.request.bytes as u64,
                alignment,
                payload.committed_charge()?,
                owner.clone(),
                PersistenceSource::host_copy(owner),
            )?);
        }
        // Every shared chunk this capture hands to its descendants, sorted
        // by file (Gufo #1549).
        let mut provides = Vec::with_capacity(sources.len() + dependencies.len());
        for source in &mut sources {
            let dependency = source.dependency();
            if !dependency.is_empty() {
                provides.push(dependency);
            }
        }
        provides.extend(dependencies.iter().cloned());
        provides.sort_by_key(PersistenceDependency::file);
        let coverage = ChunkCoverage::new(
            CoverageHold { pins: Vec::new(), pending: inherits.clone() },
            provides,
        );
        self.metrics.captures += 1;
        self.metrics.captured_checkpoint_ids.push(manifest.checkpoint.0);
        if !observed.is_empty() {
            let mut state = lock(&shared.state);
            let entry = &mut state.entries[self.index];
            let _ = entry.observed_writes();
            let captured = Instant::now();
            let checkpoint = manifest.checkpoint;
            entry.observed.extend(observed.into_iter().map(|rows| ObservedWrite {
                rows,
                tokens: capture_tokens.len(),
                captured,
                checkpoint,
            }));
        }
        let durable = Arc::new(DurableCapture {
            _metadata: metadata,
            branch,
            cover: Mutex::new(CaptureCover { inherits, coverage: Some(coverage) }),
            dependencies,
            discarding: AtomicBool::new(false),
            manifest,
            sources: Mutex::new(sources),
            queued: AtomicU64::new(0),
        });
        // The queued ancestor's capture and coverage stay held by `inherits`
        // only.
        drop(pending_ancestor);
        // Without the RAM cache nothing reads this capture but its disk
        // write, and the request may hold it until it ends. Queue it now, so
        // its staged backing returns while other captures wait for it.
        // Publication then finds no sources left to queue.
        if !shared.ram_enabled {
            let started = Instant::now();
            self.metrics.disk_queued_bytes += shared.persist_durable(&durable).unwrap_or(0);
            self.metrics.disk_enqueue_ms += elapsed_ms(started);
        }
        let bytes = self.history()?.new_payload_bytes(&positions)?;
        Ok(Some(ComponentSnapshot { checkpoint: None, durable: Some(durable), bytes }))
    }

    /// Retains `snapshot` for `tokens` and queues it for disk; the bytes
    /// retained.
    ///
    /// Admission weighs what a capture of the slot's current frontier would
    /// add (`Lease::Impl::Retain`), so publication fails when that frontier
    /// cannot be measured: invalidated, or rewound below the last capture.
    /// A request cancelled inside a step invalidates its state before it
    /// commits, and so keeps no prompt snapshot.
    pub fn publish_snapshot(
        &mut self,
        tokens: Vec<Token>,
        snapshot: Arc<ComponentSnapshot>,
        fallback: bool,
    ) -> CacheResult<usize> {
        let shared = self.shared.clone();
        if let Some(durable) = &snapshot.durable {
            let started = Instant::now();
            self.metrics.disk_queued_bytes += shared.persist_durable(durable).unwrap_or(0);
            self.metrics.disk_enqueue_ms += elapsed_ms(started);
            return Ok(0);
        }
        let Some(checkpoint) = &snapshot.checkpoint else {
            return Ok(0);
        };
        let new_payload_bytes = self.frontier_payload_bytes()?;
        let mut retain = retention_request(
            shared.compatibility(self.adapted.as_deref()),
            &self.input,
            self.prompt.len(),
            &tokens,
            self.purpose,
            self.stable,
            self.source,
            fallback,
            new_payload_bytes,
            &self.edit_boundaries,
            self.cached,
        );
        self.serving_turn(&mut retain);
        let admitted = lock(&shared.state).retention.admit(&retain, &mut || Ok(checkpoint.clone()));
        shared.drain_demotion();
        if !admitted {
            return Ok(0);
        }
        if self.purpose == SnapshotPurpose::History {
            if self.edit_boundaries.len() == RetentionPolicy::RECORD_LIMIT {
                logging::warn("cache", "too many edit boundaries in one turn");
                return Ok(snapshot.bytes);
            }
            self.edit_boundaries.push(checkpoint.id());
        }
        if !self.persist {
            return Ok(snapshot.bytes);
        }
        let started = Instant::now();
        let grid = self.disk_grid(checkpoint.boundary() as usize);
        match shared.persist_checkpoint(checkpoint, false, grid) {
            Ok(bytes) => self.metrics.disk_queued_bytes += bytes,
            Err(error) => {
                logging::info("cache", &format!("event=persistence_refused reason={error}"))
            }
        }
        self.metrics.disk_enqueue_ms += elapsed_ms(started);
        Ok(snapshot.bytes)
    }

    /// Publishes `snapshot` (if any) for `tokens` and keeps the live
    /// frontier at `live_tokens`; empty `live_tokens` keep no frontier.
    pub fn commit(
        &mut self,
        tokens: Vec<Token>,
        snapshot: Option<Arc<ComponentSnapshot>>,
        live_tokens: Vec<Token>,
    ) -> Result<usize> {
        if !self.capture {
            self.invalidate();
            return Ok(0);
        }
        let bytes = match snapshot {
            Some(snapshot) => self.publish_snapshot(tokens, snapshot, true)?,
            None => 0,
        };
        if live_tokens.is_empty() {
            self.invalidate();
            return Ok(bytes);
        }
        let shared = self.shared.clone();
        // The optional frontier capture runs after the commit when the
        // device is idle. Concurrent foreground leases keep the exclusive
        // capture path here; an idle task must never race their execution
        // or a new slot admission.
        let capture_frontier = live_tokens.len() > self.prompt.len()
            && (shared.ram_enabled || (self.persist && shared.queue.is_some()));
        // Clears admission's barrier even if the bookkeeping below fails
        // before the task starts.
        let mut barrier = FrontierBarrier { shared: &shared, index: self.index, armed: false };
        let mut async_frontier = false;
        if capture_frontier {
            let mut state = lock(&shared.state);
            async_frontier =
                state.entries.iter().enumerate().all(|(i, e)| {
                    i == self.index || (!e.busy && !e.reserved && !e.frontier_active)
                });
            if async_frontier {
                state.entries[self.index].frontier_active = true;
                barrier.armed = true;
            }
        }
        if capture_frontier && !async_frontier {
            self.generated_frontier = true;
            self.capture_tokens = live_tokens.clone();
            self.capture_boundary = live_tokens.len();
            self.purpose = SnapshotPurpose::Continuation;
            self.preserve_source = false;
            let published = self.capture_reporting().and_then(|frontier| {
                self.publish_snapshot(live_tokens.clone(), Arc::new(frontier), false)
                    .map_err(CaptureError::from)
            });
            if let Err(error) = published {
                logging::info(
                    "cache",
                    &format!("event=frontier_capture_refused {}", error.frontier_refusal()),
                );
            }
        }
        let mut slot = self.slot.take().ok_or(Error::logic("inactive component lease"))?;
        // Gufo reads the positions through the adapter's `CaptureState`,
        // which applies a chained recurrent state (`MaterializeGdnBeside`)
        // and throws if that fails: the frontier task then finds no work
        // left to wait for beside the next admission.
        if async_frontier
            && let Err(error) = shared.adapter().materialize_frontier(slot.capture_slot()?)
        {
            self.slot = None;
            self.invalidate();
            return Err(error.into());
        }
        let positions = shared.adapter().positions(slot.slot()?);
        let location = slot.location()?;
        if let Err(error) = slot.commit() {
            self.slot = None;
            self.invalidate();
            return Err(error.into());
        }
        // The inputs the frontier ran: prefill may have stopped before a
        // later image of the prompt (Gufo #1725, #1726).
        let live_input = at(&self.input, live_tokens.len().min(self.prompt.len()));
        let mut guard = lock(&shared.state);
        let state = &mut *guard;
        let entry = &mut state.entries[self.index];
        entry.reply_starts = std::mem::take(&mut self.reply_starts);
        entry.reply_ends = std::mem::take(&mut self.reply_ends);
        if live_tokens.len() > self.prompt.len() {
            entry.reply_starts.push(self.prompt.len());
            entry.reply_ends.push(live_tokens.len() - 1);
            entry.reply_ends.push(live_tokens.len());
        }
        // The idle session keeps its frontier's pages.
        if let Some(account) = &self.account {
            let _ = account.set_need(live_tokens.len());
        }
        entry.live_tokens = live_tokens;
        entry.live_input = live_input;
        entry.history = self.history.take();
        // The live frontier's index record is optional: a session without
        // one restores from a retained checkpoint, if any. A failed
        // allocation, such as a full ledger, reclaims retained records until
        // the record fits, then leaves the frontier unindexed rather than
        // failing the reply.
        let compatibility = shared.compatibility(self.adapted.as_deref());
        let index_live = |state: &mut State, index: usize| {
            let entry = &state.entries[index];
            let frontier = LiveFrontier {
                location,
                tokens: entry.live_tokens.clone(),
                compatibility: compatibility.clone(),
                input: entry.live_input.clone(),
                positions: positions.clone(),
                available: true,
            };
            let inserted = state.retention.index_mut().insert_live(frontier);
            if let Ok(id) = inserted {
                state.entries[index].live = Some(id);
            }
            inserted.map(|_| ())
        };
        let mut indexed = match index_live(state, self.index) {
            Ok(()) => true,
            Err(error) if error.is_alloc() => false,
            Err(error) => {
                let entry = &mut state.entries[self.index];
                entry.busy = false;
                entry.live_tokens.clear();
                shared.writer_idle_changed.notify();
                self.active = false;
                return Err(error.into());
            }
        };
        if indexed {
            state.entries[self.index].busy = false;
            shared.writer_idle_changed.notify();
        } else {
            drop(guard);
            // Retry under the reclaim's lock, before draining its demotion:
            // the demotion's disk job charges the metadata the reclaim just
            // freed. Queued disk writes are kept, since one may be this
            // turn's frontier checkpoint.
            let mut reclaimed = true;
            while !indexed && reclaimed {
                {
                    let mut guard = lock(&shared.state);
                    let state = &mut *guard;
                    reclaimed = state.retention.reclaim(&RetentionRequest::new(
                        &[],
                        Vec::new(),
                        Vec::new(),
                    ));
                    if reclaimed {
                        match index_live(state, self.index) {
                            Ok(()) => indexed = true,
                            Err(error) if error.is_alloc() => {}
                            // The reply stands; only the frontier's index
                            // record is lost.
                            Err(_) => reclaimed = false,
                        }
                    }
                }
                shared.drain_demotion();
            }
            guard = lock(&shared.state);
            let entry = &mut guard.entries[self.index];
            entry.busy = false;
            shared.writer_idle_changed.notify();
            if !indexed {
                logging::info(
                    "cache",
                    &format!(
                        "{SCHEMA} event=live_frontier_refused reason=allocation tokens={}",
                        entry.live_tokens.len()
                    ),
                );
            }
        }
        let state = &mut *guard;
        let entry = &mut state.entries[self.index];
        self.active = false;
        if async_frontier {
            // Every input of the task is independent of this request; the
            // handle is published under the lock before completion can wake
            // admission.
            let task = FrontierTask {
                shared: shared.clone(),
                index: self.index,
                location,
                input: self.input.clone(),
                adapted: self.adapted.clone(),
                prompt: self.prompt.clone(),
                stable: self.stable,
                cached: self.cached,
                source: self.source,
                persist: self.persist,
                live: entry.live_tokens.clone(),
            };
            let spawned =
                std::thread::Builder::new().name("cache-frontier".into()).spawn(move || task.run());
            if let Ok(worker) = spawned {
                state.entries[self.index].frontier_worker = Some(worker);
                barrier.armed = false;
            }
            // Otherwise the barrier releases admission; the live frontier
            // stays reusable.
        }
        drop(guard);
        Ok(bytes)
    }

    /// Ends the lease without a live frontier: the slot is invalidated and
    /// its execution branch forgotten.
    pub fn invalidate(&mut self) {
        if !self.active {
            return;
        }
        self.settle_capture();
        if let Some(slot) = self.slot.as_mut()
            && let Ok(state) = slot.execution()
        {
            state.set_cancellation_check(None);
        }
        self.slot = None;
        self.history = None;
        if let Some(account) = &self.account {
            let _ = account.set_need(0);
        }
        let mut state = lock(&self.shared.state);
        let entry = &mut state.entries[self.index];
        entry.history = None;
        entry.branch = None;
        entry.durable = None;
        entry.busy = false;
        self.shared.writer_idle_changed.notify();
        self.active = false;
    }

    pub fn prepare_prefill(&mut self, tokens: usize) {
        // Between this thread's launches: nothing of the model's is in
        // flight (Gufo #1308: release the addresses of shared rows that are
        // gone).
        if let Some(settle) = &self.shared.resources.settle {
            settle();
        }
        if let Some(prepare) = &self.shared.resources.prepare_prefill {
            prepare(tokens);
        }
    }

    pub fn metrics(&self) -> ComponentCacheMetrics {
        let shared = &self.shared;
        let mut report = self.metrics.clone();
        report.ledger = shared.ledger.snapshot();
        report.persistence = shared.queue.as_ref().map(PersistenceQueue::stats);
        for slot in &shared.slots {
            let spill = slot.metrics();
            report.spill.idle_bytes += spill.idle_bytes;
            report.spill.foreground_bytes += spill.foreground_bytes;
            report.spill.idle_copy_ns += spill.idle_copy_ns;
            report.spill.foreground_copy_ns += spill.foreground_copy_ns;
            report.spill.stream_wait_ns += spill.stream_wait_ns;
            report.spill.residual_wait_ns += spill.residual_wait_ns;
            report.spill.reassignments += spill.reassignments;
            report.spill.idle_failures += spill.idle_failures;
        }
        report
    }

    /// Optional checkpoints planned for this prompt's prefill, with the
    /// `branch_points` other prompts are expected to share (Gufo #1672).
    pub fn planned_captures(&self, stable: usize, branch_points: &[usize]) -> Vec<PlannedCapture> {
        let shared = &self.shared;
        // Off with no disk cache, or a read-only lease, keeps no checkpoint.
        if !self.capture || (!shared.ram_enabled && shared.queue.is_none()) {
            return Vec::new();
        }
        let adapter = shared.adapter();
        // Checkpoints closer than a window share their window rows, so this
        // bound can only plan fewer captures than RAM holds.
        let private_bytes = fixed_checkpoint_bytes(adapter.components());
        let Ok(state) = self.slot_ref() else {
            return Vec::new();
        };
        let branches: Vec<Rows> = branch_points.iter().map(|&position| position as Rows).collect();
        let plan = plan_captures(
            adapter.as_ref(),
            state,
            &CapturePlanRequest {
                prompt: self.prompt.len() as Rows,
                reused: self.cached as Rows,
                stable: stable as Rows,
                common: 0,
                grid: true,
                learn: false,
                already_retained: &[],
                grid_limit: grid_limit(shared.budget, private_bytes),
                branch_points: &branches,
            },
        );
        plan.unwrap_or_default()
            .into_iter()
            .filter(|capture| {
                !capture.required
                    && !self.has_snapshot_for(&self.prompt[..capture.boundary as usize])
            })
            .map(|capture| PlannedCapture {
                boundary: capture.boundary as usize,
                branch: capture.purpose == CheckpointPurpose::Learned,
            })
            .collect()
    }

    /// Also persists one of the `planned` grid captures: the deepest far
    /// enough below the prompt checkpoint at `boundary` to serve another
    /// question about the same prefix after RAM has lost it.
    pub fn persist_grid(&mut self, planned: &[usize], boundary: usize) {
        // A later question about the same long document diverges inside the
        // prompt this lease persists at `boundary`, so that checkpoint cannot
        // serve it. Persist the deepest planned grid clear of the question
        // too. The gap leaves the next prompt checkpoint its disk step above
        // the grid even when that question is up to an eighth of the prompt
        // long.
        self.disk_grid = 0;
        if !self.capture || !self.persist || self.shared.queue.is_none() {
            return;
        }
        let step = self.shared.disk_step;
        let gap = step.max(boundary / 8) + step;
        for &position in planned {
            if position < boundary && boundary - position >= gap {
                self.disk_grid = self.disk_grid.max(position);
            }
        }
    }

    /// Ends this lease's count in the cache's pending capture bytes.
    fn settle_capture(&mut self) {
        if self.pending_capture != 0 {
            self.shared.pending_capture_bytes.fetch_sub(self.pending_capture, Ordering::AcqRel);
        }
        self.pending_capture = 0;
    }

    /// `boundary` is the planned grid this lease persists.
    fn disk_grid(&self, boundary: usize) -> bool {
        self.disk_grid != 0 && boundary == self.disk_grid
    }
}

impl<R: TextModelRunner> Drop for ComponentLease<R> {
    fn drop(&mut self) {
        self.settle_capture();
        self.invalidate();
    }
}
