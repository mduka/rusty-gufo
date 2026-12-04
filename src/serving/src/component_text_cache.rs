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
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use gufo_cache::checkpoint::{CheckpointRequest, PayloadRequest};
use gufo_cache::disk::{
    CompatibilityDigest, DiskCatalog, DiskComponent, DiskDescription, DiskEviction, DiskFileId,
    DiskManifest, DiskPayload, DiskReadPin, DiskStore,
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
    PersistenceJob, PersistenceQueue, PersistenceQueueConfig, PersistenceQueueStats,
    PersistenceSource, StreamedStore, TransferTiming, minimum_staging_bytes,
};
use gufo_cache::{
    Adapter, BorrowedLocation, BorrowedRows, Checkpoint, CheckpointId, CheckpointPurpose,
    Completion, ComponentKind, ComponentPosition, ExecutionHistory, IdleSpillConfig, InputPrefix,
    LeasedSlot, Region, ResourceCategory, ResourceCharge, ResourceLedger, ResourceLimits,
    ResourceSnapshot, RestoreSource, Rows, SlotId, SlotLease, SpillMetrics, StopSource, StopToken,
    Stream, TransferResult, first_chunk_row,
};
use gufo_core::json::Value;
use gufo_core::text::{
    CancellationCheck, ComponentCacheResources, Error, HOST_SNAPSHOT_HEADROOM_BYTES,
    HostMemorySample, PromptContext, Result, TextModelRunner, TextRunnerState, Token,
};
use gufo_mem::{StateAccount, StateLedger, StateReservation};
use sha2::{Digest, Sha256};

use crate::continuation_types::{ContinuationLookup, SnapshotEventReason, SnapshotPurpose};
use crate::logging::{self, LogLevel};
use crate::pool::{TextRunnerDiskCacheOptions, TextRunnerRamCacheOptions};
use crate::publication_wait::PendingPublication;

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
        .with(
            "foreground_copy_ms",
            value.spill.foreground_copy_ns as f64 / 1e6,
        )
        .with("stream_wait_ms", value.spill.stream_wait_ns as f64 / 1e6)
        .with(
            "residual_wait_ms",
            value.spill.residual_wait_ns as f64 / 1e6,
        )
        .with("reassignments", value.spill.reassignments)
        .with("idle_failures", value.spill.idle_failures);
    result.set("global_spill", spill);
    // Contemporaneous global gauges, not request-local attribution.
    let ledger = &value.ledger;
    result.set("global_ledger_bytes", ledger.total_bytes);
    result.set("global_ram_bytes", ledger.ram_bytes);
    result.set("global_peak_ledger_bytes", ledger.peak_total_bytes);
    result.set("global_peak_ram_bytes", ledger.peak_ram_bytes);
    result.set(
        "global_persistence_pinned_bytes",
        ledger.persistence_pinned_bytes,
    );
    result.set(
        "global_peak_persistence_pinned_bytes",
        ledger.peak_persistence_pinned_bytes,
    );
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
            .or_else(|| {
                self.durable
                    .as_ref()
                    .map(|durable| durable.manifest.checkpoint.0)
            })
    }
}

/// A capture written to disk without a RAM checkpoint: its manifest and the
/// sources the persistence job takes.
pub(crate) struct DurableCapture {
    _metadata: ResourceCharge,
    branch: Option<Arc<u8>>,
    _ancestor_pin: DiskReadPin,
    manifest: DiskManifest,
    sources: Mutex<Vec<PersistenceSource>>,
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
    Ok(CacheInput::new(
        count as Rows,
        context.cache_identity().to_vec(),
        prefixes,
    )?)
}

/// The input identity of the first `boundary` tokens (`At`); boundaries past
/// the prompt keep its complete identity.
fn at(input: &CacheInput, boundary: usize) -> gufo_cache::Identity {
    input
        .at((boundary as Rows).min(input.token_count()))
        .map(<[u8]>::to_vec)
        .unwrap_or_default()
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

/// Disk eviction during admission decides which conversations survive a
/// restart; names every retired entry so retention losses can be traced.
fn log_disk_eviction(eviction: Option<DiskEviction>) -> bool {
    let Some(eviction) = eviction else {
        return false;
    };
    let manifest = eviction.description.manifest();
    logging::info(
        "cache",
        &format!(
            "{SCHEMA} event=disk_entry_evicted reason=admission tokens={} checkpoint_id={} \
             purpose={} superseded={} reused={} payload_bytes={}",
            manifest.tokens.len(),
            manifest.checkpoint.0,
            manifest.purpose as u32,
            u8::from(eviction.superseded),
            u8::from(eviction.reused),
            payload_bytes(manifest)
        ),
    );
    true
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
    candidate
        .checkpoint
        .as_ref()
        .is_none_or(|c| spaced(c.purpose()))
        && candidate
            .durable
            .as_ref()
            .is_none_or(|d| spaced(d.manifest().purpose))
}

/// Generated and learned captures never set the spacing of a later prompt
/// capture.
fn spacing_source(purpose: CheckpointPurpose) -> bool {
    !matches!(
        purpose,
        CheckpointPurpose::Generated | CheckpointPurpose::Learned
    )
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
        return Err(gufo_cache::Error::Runtime(
            "component cache transfer failed".into(),
        ));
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
            return Err(gufo_cache::Error::InvalidArgument(
                "invalid cache transfer batch size",
            ));
        }
        Ok(Self {
            jobs: Vec::with_capacity(capacity),
            capacity,
        })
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
        let mut stream = stream.ok_or(gufo_cache::Error::Runtime(
            "component cache transfer pool exhausted".into(),
        ))?;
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
         --sessions, a smaller --context, or --cache-ram-bytes off to serve without RAM \
         checkpoints",
        if sessions == 1 {
            "session leaves"
        } else {
            "sessions leave"
        },
        available / MIB,
        HOST_SNAPSHOT_HEADROOM_BYTES / MIB as u64,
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
    /// Edges of replies within `live_tokens`, where a chat template trims
    /// whitespace from message content: where a reply begins, and where it
    /// ends or its final token begins. Kept across live continuations.
    reply_starts: Vec<usize>,
    reply_ends: Vec<usize>,
    /// Acquisition order; cold assignment replaces the oldest frontier.
    used: u64,
    busy: bool,
    /// A generated-frontier capture of this slot runs after its commit;
    /// admission waits for it (`frontier_ready`).
    frontier_active: bool,
    frontier_worker: Option<std::thread::JoinHandle<()>>,
    /// Disk writes that read this session's rows in place (`observe`): the
    /// tokens each covers and when it was captured. Until a write finishes,
    /// state reclaim keeps those rows mapped and drops the frontier last.
    observed: Vec<ObservedWrite>,
}

/// A disk write reading a session's rows in place.
struct ObservedWrite {
    rows: std::sync::Weak<BorrowedRows>,
    tokens: usize,
    captured: Instant,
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
            writes.since = Some(
                writes
                    .since
                    .map_or(write.captured, |since| since.min(write.captured)),
            );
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

/// Signalled when a disk write completes, so captures waiting for staged
/// backing retry.
#[derive(Default)]
struct StagingSignal {
    mutex: Mutex<()>,
    released: std::sync::Condvar,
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

impl State {
    fn index(&self) -> &PrefixIndex {
        self.retention.index()
    }

    fn idle(&self) -> bool {
        self.entries.iter().all(|entry| !entry.busy)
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
    streaming: Option<Arc<StreamedStore>>,
    state: Arc<Mutex<State>>,
    /// Signalled under `state` when a slot's frontier capture ends.
    frontier_ready: std::sync::Condvar,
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
    /// The cache's own RAM budget; the ledger limit adds what slots pinned.
    /// Zero when the RAM cache is off.
    budget: usize,
    ram_enabled: bool,
    /// The backing disk captures copy through when the RAM cache is off.
    disk_backing: usize,
    staging: Arc<StagingSignal>,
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
                    &self.query(&entry.live_tokens, entry.live_input.clone()),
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
        self.runner
            .descriptor()
            .capabilities
            .prefill_alignment
            .max(1)
    }

    fn query<'a>(&self, tokens: &'a [Token], input: gufo_cache::Identity) -> PrefixQuery<'a> {
        PrefixQuery::new(self.identity.clone(), tokens, input)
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
                queue.discard_pending(id);
            }
        }
        for i in 0..2 * PERSISTENCE_DEPTH {
            let id = lock(&self.state).pending_durable[i]
                .as_ref()
                .filter(|c| c.manifest.purpose == CheckpointPurpose::Generated)
                .map(|c| c.manifest.checkpoint);
            if let Some(id) = id {
                queue.discard_pending(id);
            }
        }
    }

    /// Queues the pending pressure demotion for disk (`DrainDemotion`);
    /// optional, never waits.
    fn drain_demotion(&self) {
        let Some(checkpoint) = lock(&self.demotion).checkpoint.take() else {
            return;
        };
        let queued = self
            .persist_checkpoint(&checkpoint, true, false)
            .is_ok_and(|bytes| bytes != 0);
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

    /// Waits up to one short poll for a queued write to release staged
    /// backing. False when no capture holds any, or at the deadline.
    fn await_staging(&self, deadline: Instant) -> bool {
        let now = Instant::now();
        if now >= deadline || self.staged_bytes() == 0 {
            return false;
        }
        let guard = lock(&self.staging.mutex);
        let until = deadline.min(now + std::time::Duration::from_millis(20));
        let _ = self
            .staging
            .released
            .wait_timeout(guard, until.saturating_duration_since(now))
            .unwrap_or_else(PoisonError::into_inner);
        true
    }

    /// Reclaims one record for a capture outside the index lock, after
    /// discarding unused frontier writes; queues a demotion it left.
    fn reclaim(&self, retain: &RetentionRequest<'_>) -> bool {
        self.discard_unused_frontier_writes();
        let reclaimed = lock(&self.state).retention.reclaim(retain);
        self.drain_demotion();
        reclaimed
    }

    /// The deepest published or pending boundary below `tokens` lies within
    /// the minimum disk step (`WithinDiskStep`).
    fn within_disk_step(&self, tokens: &[Token], input: &gufo_cache::Identity) -> bool {
        let state = lock(&self.state);
        let found = state
            .index()
            .lookup(&self.query(tokens, input.clone()))
            .unwrap_or_default();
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
            if compatible(checkpoint.tokens(), checkpoint.input()) && spaced(checkpoint.purpose()) {
                prior = prior.max(checkpoint.boundary() as usize);
            }
        }
        for capture in state.pending_durable.iter().flatten() {
            if compatible(&capture.manifest.tokens, &capture.manifest.input)
                && spaced(capture.manifest.purpose)
            {
                prior = prior.max(capture.manifest.tokens.len());
            }
        }
        prior != 0 && tokens.len() - prior < self.disk_step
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
            let found = state
                .index()
                .lookup(&self.query(checkpoint.tokens(), checkpoint.input().clone()))?;
            let mut prior = 0;
            for candidate in &found.candidates {
                if published(candidate) && spaced_checkpoint(candidate) {
                    prior = prior.max(candidate.boundary as usize);
                }
            }
            for queued in state.pending.iter().flatten() {
                if compatible_prefix(queued.tokens(), queued.input()) && spaced(queued.purpose()) {
                    prior = prior.max(queued.boundary() as usize);
                }
            }
            for queued in state.pending_durable.iter().flatten() {
                if compatible_prefix(&queued.manifest.tokens, &queued.manifest.input)
                    && spaced(queued.manifest.purpose)
                {
                    prior = prior.max(queued.manifest.tokens.len());
                }
            }
            if prior != 0 && checkpoint.boundary() as usize - prior < self.disk_step {
                logging::info(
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
            compatibility: self.digest,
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
                return Ok(DiskPayload {
                    file,
                    bytes: bytes as u64,
                    checksum: 0,
                });
            }
            let owner = payload.owner()?.ok_or(gufo_cache::Error::Logic(
                "persistence source is not immutable",
            ))?;
            let device_only = self
                .resources
                .device_only
                .as_ref()
                .is_some_and(|device_only| device_only(&owner));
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
                            if direct
                                .as_ref()
                                .is_some_and(|direct| direct(&source, destination))
                            {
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
            Ok(DiskPayload {
                file,
                bytes: bytes as u64,
                checksum: 0,
            })
        };
        for c in checkpoint.components() {
            let d = &c.descriptor;
            let mut component = DiskComponent {
                descriptor: *d,
                position: c.position,
                ..DiskComponent::default()
            };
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
        let slot = {
            let mut state = lock(&self.state);
            let Some(slot) = state.pending.iter().position(Option::is_none) else {
                return Ok(0);
            };
            state.pending[slot] = Some(checkpoint.clone());
            slot
        };
        if !queue.try_submit(job) {
            let mut state = lock(&self.state);
            if state.pending[slot]
                .as_ref()
                .is_some_and(|queued| Arc::ptr_eq(queued, checkpoint))
            {
                state.pending[slot] = None;
            }
            return Ok(0);
        }
        Ok(bytes)
    }

    /// Queues a disk-only capture (`Persist`); the bytes queued.
    fn persist_durable(&self, capture: &Arc<DurableCapture>) -> CacheResult<usize> {
        let Some(queue) = &self.queue else {
            return Ok(0);
        };
        let sources = std::mem::take(&mut *lock(&capture.sources));
        if sources.is_empty() {
            return Ok(0);
        }
        if self.within_disk_step(&capture.manifest.tokens, &capture.manifest.input)
            && spacing_source(capture.manifest.purpose)
        {
            return Ok(0);
        }
        // The job's metadata is optional too: a full ledger refuses the
        // write, not the request that captured it.
        let job = match PersistenceJob::new(
            &self.ledger,
            self.file(1, capture.manifest.checkpoint.0),
            &capture.manifest,
            sources,
        ) {
            Ok(job) => job,
            Err(error) if error.is_alloc() => {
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
            let mut state = lock(&self.state);
            let Some(slot) = state.pending_durable.iter().position(Option::is_none) else {
                return Ok(0);
            };
            state.pending_durable[slot] = Some(capture.clone());
            slot
        };
        if !queue.try_submit(job) {
            let mut state = lock(&self.state);
            if state.pending_durable[slot]
                .as_ref()
                .is_some_and(|queued| Arc::ptr_eq(queued, capture))
            {
                state.pending_durable[slot] = None;
            }
            return Ok(0);
        }
        Ok(payload_bytes(&capture.manifest))
    }
}

/// A queue's completed job: release its pending handle, track the
/// publication and attach it to the resident checkpoint or index it.
fn persistence_completed(
    state: &Mutex<State>,
    demotion: &Mutex<DemotionSlot>,
    identity: &gufo_cache::Identity,
    disk_step: usize,
    id: CheckpointId,
    success: bool,
) {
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
    for checkpoint in &mut state.pending {
        if checkpoint.as_ref().is_some_and(|c| c.id() == id) {
            *checkpoint = None;
        }
    }
    let mut completed = None;
    for capture in &mut state.pending_durable {
        if capture
            .as_ref()
            .is_some_and(|c| c.manifest.checkpoint == id)
        {
            completed = capture.take();
        }
    }
    if !success {
        logging::info(
            "cache",
            &format!(
                "{SCHEMA} event=persistence_incomplete checkpoint_id={}",
                id.0
            ),
        );
        return;
    }
    let Some(catalog) = state.catalog.as_mut() else {
        return;
    };
    let index = state.retention.index_mut();
    if catalog.track(id, index).is_err() {
        return;
    }
    let Some(description) = catalog.find(id) else {
        return;
    };
    let tokens = description.manifest().tokens.clone();
    if let Some(completed) = &completed {
        for entry in &mut state.entries {
            if same_branch(&entry.branch, &completed.branch)
                && entry
                    .durable
                    .as_ref()
                    .is_none_or(|d| d.manifest().tokens.len() < tokens.len())
            {
                entry.durable = Some(description.clone());
            }
        }
    }
    let index = state.retention.index_mut();
    let query = PrefixQuery::new(
        identity.clone(),
        &tokens,
        description.manifest().input.clone(),
    );
    let found = index.lookup(&query).unwrap_or_default();
    let mut attached = false;
    for candidate in &found.candidates {
        if candidate.checkpoint.as_ref().is_some_and(|c| c.id() == id) {
            let _ = index.attach_durable(candidate.entry, description.clone());
            attached = true;
        }
    }
    if !attached {
        let _ = index.insert_durable(identity, description.clone(), 0);
    }
    let prior = found
        .candidates
        .iter()
        .filter(|c| (c.boundary as usize) < tokens.len() && published(c) && spaced_checkpoint(c))
        .map(|c| c.boundary as usize)
        .max()
        .unwrap_or(0);
    let purpose = description.manifest().purpose;
    let spacing_exempt =
        !spacing_source(purpose) || (was_demoted && prior != 0 && tokens.len() - prior < disk_step);
    logging::info(
        "cache",
        &format!(
            "{SCHEMA} event=published tokens={} checkpoint_id={} purpose={} spacing_exempt={} \
             payload_bytes={}",
            tokens.len(),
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
        let staging = if disk.is_some() {
            gufo_cache::streaming::DEFAULT_DISK_STAGING_BYTES
        } else {
            0
        };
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
        let identity = resources.adapter.compatibility_identity();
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
        if let Some(options) = disk {
            let row_bytes = minimum_staging_bytes(resources.adapter.components());
            // Writes move one staging piece at a time, whole rows per piece.
            if ledger
                .limits()
                .staging_bytes
                .min(gufo_cache::streaming::DISK_STAGING_PIECE_BYTES)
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
            store = Some(Arc::new(DiskStore::open(
                &ledger,
                &options.directory,
                options.capacity_bytes as u64,
            )?));
        }
        let state = Arc::new(Mutex::new(State {
            retention,
            catalog: None,
            entries: (0..count).map(|_| Entry::default()).collect(),
            clock: 0,
            pending: (0..2 * PERSISTENCE_DEPTH).map(|_| None).collect(),
            pending_durable: (0..2 * PERSISTENCE_DEPTH).map(|_| None).collect(),
        }));
        let demotion = Arc::new(Mutex::new(DemotionSlot::default()));
        let staging = Arc::new(StagingSignal::default());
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
            owned_manifest_bytes = match &store {
                Some(store) => store.owned_manifest_bytes()?,
                None => 0,
            };
            let measured = claim.retained_snapshot_capacity_bytes.unwrap_or(0);
            let owned = pinned.saturating_add(owned_manifest_bytes);
            // Promised but unwritten session state the cache may borrow; its
            // pages go back to the sessions on demand. Zero without lending.
            borrowable = gufo_mem::StateLedger::process().borrowable_bytes();
            let automatic = measured
                .saturating_add(owned / 2)
                .saturating_add(borrowable);
            let host_ceiling = claim.retained_snapshot_ceiling_bytes.unwrap_or(measured);
            let ceiling = host_ceiling
                .saturating_add(owned)
                .saturating_add(borrowable);
            automatic_bytes = TextRunnerRamCacheOptions::AUTOMATIC_MAX_BYTES.min(automatic);
            // Staging is pinned host memory too, so the host keeps its
            // reserve only if both fit under the ceiling.
            let staging = ledger.limits().staging_bytes;
            let requested = ram;
            max_bytes = ceiling.saturating_sub(staging);
            ram = ram.min(max_bytes);
            if automatic_ram {
                ram = ram.min(automatic);
            }
            limit = ram
                .saturating_add(pinned)
                .min(max_bytes)
                .min(ledger.limits().ram_bytes);
            let charged = ledger.snapshot().ram_bytes;
            let granted = ram.min(limit.saturating_sub(pinned));
            // The same grant without borrowing: the cache's own share.
            if borrowable != 0 {
                let own_max = max_bytes.saturating_sub(borrowable);
                let mut own = requested.min(own_max);
                if automatic_ram {
                    own = own.min(automatic - borrowable);
                }
                let own_limit = own
                    .saturating_add(pinned)
                    .min(own_max)
                    .min(ledger.limits().ram_bytes);
                own_grant = own.min(own_limit.saturating_sub(pinned));
            }
            logging::info(
                "cache",
                &format!(
                    "{SCHEMA} event=ram_admission requested_bytes={requested} \
                     host_ceiling_bytes={host_ceiling} \
                     owned_manifest_bytes={owned_manifest_bytes} slot_pinned_bytes={pinned} \
                     staging_capacity_bytes={staging} ledger_ram_bytes={charged} \
                     borrowable_bytes={borrowable} \
                     proposed_grant_bytes={granted} additional_bytes={}",
                    granted
                        .saturating_sub(owned_manifest_bytes)
                        .saturating_add(staging)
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
            ram = if disk.is_some() {
                DISK_ONLY_BACKING_BYTES
            } else {
                0
            };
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
            lender_grant = Some(LenderGrant::add(if borrowable != 0 {
                own_grant.min(ram)
            } else {
                ram
            }));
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
        let mut disk_capacity = 0;
        let mut disk_step = 0;
        if let (Some(options), Some(store)) = (disk, &store) {
            {
                let mut guard = lock(&state);
                let st = &mut *guard;
                // A reuse stays recent for one disk budget of admitted
                // bytes.
                let catalog = DiskCatalog::new(
                    &ledger,
                    store.clone(),
                    st.retention.index_mut(),
                    options.capacity_bytes as u64,
                )?;
                for durable in store.entries() {
                    let manifest = durable.manifest();
                    ExecutionHistory::observe_durable_id(manifest.checkpoint)?;
                    if manifest.compatibility == digest
                        && let Some(description) = catalog.find(manifest.checkpoint)
                    {
                        let _ = st
                            .retention
                            .index_mut()
                            .insert_durable(&identity, description, 0);
                    }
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
                    if catalog.evict_one(st.retention.index_mut())?.is_none() {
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
            let completed_identity = identity.clone();
            let reclaim_state = state.clone();
            let reclaim_store = store.clone();
            let mut config = PersistenceQueueConfig::new(
                PERSISTENCE_DEPTH,
                ram.max(1),
                Arc::new(move || lock(&idle_state).idle()),
            );
            let completed_step = options.min_checkpoint_step_tokens;
            let completed_demotion = demotion.clone();
            let completed_staging = staging.clone();
            config.completed = Some(Arc::new(move |id, success| {
                // The job releases its staged backing as it completes;
                // waiting captures also poll, so this only shortens their
                // wait.
                completed_staging.released.notify_all();
                persistence_completed(
                    &completed_state,
                    &completed_demotion,
                    &completed_identity,
                    completed_step,
                    id,
                    success,
                );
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
                if let Err(error) = reclaim_store.wait_for_reclamation() {
                    logging::warn(
                        "cache",
                        &format!("{SCHEMA} event=disk_reclamation_failed reason={error}"),
                    );
                }
                let mut guard = lock(&reclaim_state);
                let st = &mut *guard;
                match st.catalog.as_mut() {
                    Some(catalog) => catalog
                        .evict_one(st.retention.index_mut())
                        .map(log_disk_eviction)
                        .unwrap_or(false),
                    None => false,
                }
            }));
            queue = Some(PersistenceQueue::new(
                &ledger,
                stream_store.clone(),
                config,
            )?);
            streaming = Some(stream_store);
            if ram_enabled {
                // Pressure may queue one RAM-only victim for disk from its
                // retained payload; grid checkpoints stay in RAM.
                let slot = demotion.clone();
                lock(&state).retention.set_demotion(Some(Box::new(
                    move |checkpoint: Arc<Checkpoint>| {
                        let mut slot = lock(&slot);
                        if slot.id == CheckpointId::default()
                            && checkpoint.purpose() != CheckpointPurpose::Grid
                        {
                            slot.id = checkpoint.id();
                            slot.checkpoint = Some(checkpoint);
                        }
                    },
                )));
            }
        }
        logging::info(
            "cache",
            &format!(
                "{SCHEMA} event=configured sessions={count} snapshot_entries=128 \
                 capacity_bytes={budget} staging_capacity_bytes={} automatic_bytes={automatic_bytes} \
                 max_bytes={max_bytes} disk_capacity_bytes={disk_capacity} \
                 slot_pinned_bytes={slot_pinned_bytes} owned_manifest_bytes={owned_manifest_bytes} \
                 ram_cache={} disk_backing_bytes={disk_backing} borrowable_bytes={borrowable} \
                 own_grant_bytes={}",
                ledger.limits().staging_bytes,
                if ram_enabled { "on" } else { "off" },
                lender_grant.as_ref().map_or(0, |grant| grant.0),
            ),
        );
        let shared = Arc::new(Shared {
            queue,
            streaming,
            state,
            frontier_ready: std::sync::Condvar::new(),
            demotion,
            slots,
            _disk: store,
            resources,
            runner,
            identity,
            digest,
            nonce,
            disk_step,
            budget,
            ram_enabled,
            disk_backing,
            staging,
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
                let reclaimed = shared.reclaim(&RetentionRequest::new(&[], Vec::new(), Vec::new()));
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
        )
    }

    /// [`acquire_restoring`](Self::acquire_restoring) whose session claims
    /// `state`'s tokens from the shared state budget
    /// ([`StateAccount::claim`]), drawing on its reservation first, before a
    /// restore or prefill writes them (Gufo #715). Refused when the budget
    /// cannot cover them; the scheduler reserves first, so it does not.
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
        run_copies: Option<RestoreRunner<'_>>,
        state: Option<StateClaim<'_>>,
    ) -> Result<Option<ComponentLease<R>>> {
        let is_cancelled = || cancelled.is_some_and(|check| check());
        if is_cancelled() {
            return Ok(None);
        }
        let shared = &self.shared;
        let input = inputs(prompt.len(), context.as_deref())?;
        let Some((found, index, mut live, reply_starts, reply_ends, common, history)) =
            self.select_entry(prompt, &input, reuse, stable, &is_cancelled)?
        else {
            return Ok(None);
        };
        // The slot's last frontier capture has ended (admission waited for
        // it); reap its thread before taking the slot.
        let worker = lock(&shared.state).entries[index].frontier_worker.take();
        if let Some(worker) = worker {
            let _ = worker.join();
        }
        let slot = match shared.slots[index].acquire(live, &StopToken::none()) {
            Ok(slot) => slot,
            Err(error) => {
                let mut state = lock(&shared.state);
                let entry = &mut state.entries[index];
                entry.history = history;
                entry.busy = false;
                return Err(error.into());
            }
        };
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
        if let Some(claim) = state.filter(|claim| claim.tokens != 0)
            && let Some(account) = shared.accounts[index].clone()
        {
            if !account.claim(claim.tokens, Some(claim.reservation)) {
                return Err(Error::runtime(STATE_MEMORY_SHORT));
            }
            let _ = account.set_need(claim.tokens);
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
            reuse,
            cancelled,
            stop_at_eos,
            run_copies,
        )?;
        Ok(Some(lease))
    }

    /// Picks the slot of an exact live continuation, or a cold slot, and
    /// marks it busy (the selection of `Acquire`).
    #[allow(clippy::type_complexity)]
    fn select_entry(
        &self,
        prompt: &[Token],
        input: &CacheInput,
        reuse: bool,
        stable: usize,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<
        Option<(
            PrefixLookup,
            usize,
            Option<BorrowedLocation>,
            Vec<usize>,
            Vec<usize>,
            usize,
            Option<ExecutionHistory>,
        )>,
    > {
        let shared = &self.shared;
        // A frontier capture after a commit runs alone on the device;
        // admission waits for it, then selects under the same lock.
        let mut guard = shared
            .frontier_ready
            .wait_while(lock(&shared.state), |st| {
                st.entries.iter().any(|entry| entry.frontier_active)
            })
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if cancelled() {
            return Ok(None);
        }
        let st = &mut *guard;
        if let Some(catalog) = st.catalog.as_mut() {
            catalog.reconcile(st.retention.index_mut());
        }
        let found = st.index().lookup(&PrefixQuery {
            compatibility: shared.identity.clone(),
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
                compatibility: shared.identity.clone(),
                tokens: prompt,
                input: input.clone(),
                stable_prefix_tokens: 0,
                reuse: true,
            })? as usize;
        }
        let mut selected = None;
        let mut live = None;
        if let Some(location) = found.selected.as_ref().and_then(|s| s.live) {
            let index = location.slot.0 as usize - 1;
            if !st.entries[index].busy {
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
                        &shared.query(&entry.live_tokens, entry.live_input.clone()),
                        minimum as Rows,
                    )
                    .unwrap_or(false)
            };
            type Rank = ColdRank;
            let rank = |i: usize| -> Rank { shared.cold_rank(st, i) };
            let mut selected_rank: Option<Rank> = None;
            for i in 0..st.entries.len() {
                if st.entries[i].busy {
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
                    if i == current || candidate.busy || !shared.slots[i].execution_complete() {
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
        }
        let Some(index) = selected else {
            return Err(Error::runtime("slot busy"));
        };
        st.clock += 1;
        let clock = st.clock;
        let live_index = st.entries[index].live.take();
        if let Some(id) = live_index {
            st.retention.index_mut().erase(id);
        }
        let entry = &mut st.entries[index];
        entry.busy = true;
        entry.used = clock;
        if live.is_none() {
            entry.branch = Some(Arc::new(0));
            entry.durable = None;
        }
        entry.live_tokens.clear();
        let (reply_starts, reply_ends) = if live.is_some() {
            (
                std::mem::take(&mut entry.reply_starts),
                std::mem::take(&mut entry.reply_ends),
            )
        } else {
            entry.reply_starts.clear();
            entry.reply_ends.clear();
            (Vec::new(), Vec::new())
        };
        let history = entry.history.take();
        Ok(Some((
            found,
            index,
            live,
            reply_starts,
            reply_ends,
            common,
            history,
        )))
    }

    /// When the checkpoint [`acquire`](Self::acquire) would select for
    /// `prompt` is only on disk, starts reading its files into the page
    /// cache on a worker and returns a flag set when that finishes (Gufo
    /// `WarmDisk`). `None` when there is nothing to read, when the read
    /// would take free pages the host keeps
    /// ([`gufo_mem::host_free_floor_bytes`]), or when the restore would
    /// take `beside_after` or longer: the caller then copies it beside
    /// running work ([`RestoreRunner`]), which reads it there.
    pub fn warm_disk(
        &self,
        prompt: &[Token],
        context: Option<&R::PromptContext>,
        stable: usize,
        beside_after: std::time::Duration,
    ) -> Option<Arc<AtomicBool>> {
        let shared = &self.shared;
        let disk = shared._disk.clone()?;
        shared.streaming.as_ref()?;
        let input = inputs(prompt.len(), context).ok()?;
        let (id, boundary, bytes) = {
            let state = lock(&shared.state);
            let found = state
                .index()
                .lookup(&PrefixQuery {
                    compatibility: shared.identity.clone(),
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
            (
                manifest.checkpoint,
                selected.boundary,
                payload_bytes(manifest) as u64,
            )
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
        warmups.push(Warmup {
            id,
            bytes,
            done: done.clone(),
            stop,
            thread: Some(thread),
        });
        Some(done)
    }

    /// Whether restores copy where decode work cannot hold them up, and so
    /// may run beside decode
    /// ([`ComponentCacheResources::restore_beside_decode`]).
    pub fn restores_beside_decode(&self) -> bool {
        self.shared.resources.restore_beside_decode
    }

    /// A disk job writing a prefix of the prompt much deeper than any
    /// restorable boundary; admission may wait for it. A nonzero checkpoint
    /// ID follows that one job.
    pub fn pending_publication(
        &self,
        prompt: &[Token],
        context: Option<&R::PromptContext>,
        checkpoint_id: u64,
    ) -> Option<PendingPublication> {
        let shared = &self.shared;
        shared.queue.as_ref()?;
        let input = inputs(prompt.len(), context).ok()?;
        let alignment = shared.alignment();
        let state = lock(&shared.state);
        let found = state
            .index()
            .lookup(&PrefixQuery {
                compatibility: shared.identity.clone(),
                tokens: prompt,
                input: input.clone(),
                stable_prefix_tokens: 0,
                reuse: true,
            })
            .ok()?;
        let best = found.selected.as_ref().map_or(0, |s| s.boundary as usize);
        let mut selected: Option<PendingPublication> = None;
        for capture in state.pending_durable.iter().flatten() {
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

    pub fn cached_prefix_tokens(
        &self,
        prompt: &[Token],
        context: Option<&R::PromptContext>,
        common: bool,
    ) -> usize {
        let Ok(input) = inputs(prompt.len(), context) else {
            return 0;
        };
        let state = lock(&self.shared.state);
        let query = PrefixQuery {
            compatibility: self.shared.identity.clone(),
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
    /// `max_tokens`. Returns whether the prompt changed.
    pub fn align_to_live_frontier(
        &self,
        prompt: &mut Vec<Token>,
        stable: &mut usize,
        max_tokens: usize,
        trimmed: bool,
    ) -> bool {
        let shared = &self.shared;
        let state = lock(&shared.state);
        let mut selected: Vec<Token> = Vec::new();
        let (mut seam, mut exact_depth, mut aligned_stable) = (0, 0, 0);
        // The prompt's own tokens already begin a frontier, as an unchanged
        // retry does. Rewriting it to an older frontier's tokens would only
        // change what the identical request samples.
        let mut covered = false;
        // Tokens for the rest of a prompt token the frontier ends inside.
        let mut rest = Vec::new();
        let original: &[Token] = prompt;
        let original_stable = *stable;
        let mut consider = |frontier: &[Token], edges: TrimEdges<'_>| {
            let (prompt, stable) = (original, original_stable);
            let common = frontier
                .iter()
                .zip(prompt.iter())
                .take_while(|(a, b)| a == b)
                .count();
            if common == prompt.len() {
                covered = true;
                return;
            }
            if common == frontier.len() {
                exact_depth = exact_depth.max(frontier.len());
                return;
            }
            if common == 0
                || (!selected.is_empty() && frontier.len() <= selected.len())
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
            if end.frontier < frontier.len() {
                // A prompt ending inside the frontier gains only from a
                // checkpoint exactly at that end: an unchanged retry of an
                // aligned prompt, whose fresh tokenization would otherwise
                // diverge from the retained one.
                frontier = &frontier[..end.frontier];
                let query = shared.query(frontier, at(&CacheInput::plain(0, Vec::new()), 0));
                if state.index().cached_prefix_tokens(&query).unwrap_or(0) != frontier.len() as Rows
                {
                    return;
                }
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
                if (!selected.is_empty() && frontier.len() <= selected.len())
                    || frontier.len() <= exact_depth
                {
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
            if frontier.len() + tail.len() + (prompt.len() - end.prompt) >= max_tokens {
                return;
            }
            selected = frontier.to_vec();
            seam = end.prompt;
            aligned_stable = if stable != 0 { mapped + tail.len() } else { 0 };
            rest = tail;
        };
        for entry in &state.entries {
            let frontier = &entry.live_tokens;
            // Positions of image inputs would move with the rewrite.
            if entry.live.is_none()
                || entry.busy
                || frontier.is_empty()
                || !entry.live_input.is_empty()
            {
                continue;
            }
            let edges = if trimmed {
                TrimEdges {
                    starts: &entry.reply_starts,
                    ends: &entry.reply_ends,
                }
            } else {
                TrimEdges {
                    starts: &[],
                    ends: &[],
                }
            };
            consider(frontier, edges);
        }
        // Retained checkpoints have no template whitespace-edge metadata:
        // only byte-identical text is rewritten after a cold assignment or a
        // restart.
        state
            .index()
            .visit_generated(&shared.identity, &mut |frontier| {
                consider(
                    frontier,
                    TrimEdges {
                        starts: &[],
                        ends: &[],
                    },
                );
            });
        if covered || selected.is_empty() || exact_depth >= selected.len() {
            return false;
        }
        if logging::enabled(LogLevel::Debug) {
            logging::debug(
                "cache",
                &format!(
                    "event=frontier_aligned frontier_tokens={} prompt_seam={seam} split_tokens={} \
                     prompt_tokens={}",
                    selected.len(),
                    rest.len(),
                    prompt.len()
                ),
            );
        }
        *stable = aligned_stable;
        let mut aligned = Vec::with_capacity(selected.len() + rest.len() + prompt.len() - seam);
        aligned.extend_from_slice(&selected);
        aligned.extend_from_slice(&rest);
        aligned.extend_from_slice(&prompt[seam..]);
        *prompt = aligned;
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
    /// (`--cache-ram-reserve-bytes`). Nothing with the RAM cache off.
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
            shared
                .host_pressure_reported
                .store(false, Ordering::Relaxed);
            return 0;
        }
        let Some(release) = shared
            .resources
            .release_host
            .as_ref()
            .filter(|_| shared.ram_enabled)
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
            if shared
                .resources
                .host_releasable
                .as_ref()
                .is_some_and(|releasable| releasable() == 0)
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
        self.shared
            .accounts
            .iter()
            .flatten()
            .next()
            .map_or(0, |account| account.bytes_for(tokens))
    }

    /// Charged bytes that [`reclaim_state`](Self::reclaim_state) could free:
    /// tails of all sessions and idle sessions' frontiers.
    pub fn reclaimable_state_bytes(&self) -> usize {
        if !self.shared_state() {
            return 0;
        }
        let state = lock(&self.shared.state);
        self.shared
            .accounts
            .iter()
            .zip(&state.entries)
            .filter_map(|(account, entry)| {
                account.as_ref().map(|account| {
                    if entry.busy {
                        account.tail_bytes()
                    } else {
                        account.charged_bytes()
                    }
                })
            })
            .sum()
    }

    /// Frees state pages of sessions until `bytes` can be charged to the
    /// shared budget (`ReclaimState`): first pages mapped past each
    /// session's need (no state lost), then the live frontiers of idle
    /// sessions, the cheapest to lose first, never the one `prompt` would
    /// continue. Unmapping waits for the device: call it where no model work
    /// is in flight (the scheduler, between work units). Returns whether
    /// `bytes` can be charged now.
    ///
    /// A frontier that a disk write still reads in place goes last, and
    /// stays while the write is younger than `write_wait`: dropping it would
    /// fail the write. Admission waits for such writes
    /// ([`Self::STATE_WRITE_WAIT`]); a running request's decode does not
    /// wait.
    pub fn reclaim_state(
        &self,
        bytes: usize,
        prompt: &[Token],
        context: Option<&R::PromptContext>,
        write_wait: Duration,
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
                    shared.accounts[*i].is_some() && (entry.busy || entry.live.is_some())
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
            let keep = inputs(prompt.len(), context)
                .ok()
                .and_then(|input| {
                    st.index()
                        .lookup(&PrefixQuery {
                            compatibility: shared.identity.clone(),
                            tokens: prompt,
                            input,
                            stable_prefix_tokens: prompt.len() as Rows,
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
                if st.entries[i].busy || keep == Some(i) || account.charged_bytes() == 0 {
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
            if writing.is_some_and(|since| now.duration_since(since) < write_wait) {
                done.deferred += 1;
                continue;
            }
            let Some(account) = shared.accounts[i].clone() else {
                continue;
            };
            let worker = {
                let mut guard = lock(&shared.state);
                let st = &mut *guard;
                if st.entries[i].busy {
                    continue;
                }
                if writing.is_some() && st.entries[i].observed_writes().since.is_some() {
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
                    let trimming = Instant::now();
                    account.trim_to(0);
                    done.unmap_ms += elapsed_ms(trimming);
                    drop(lease);
                    done.frontier_bytes += charged.saturating_sub(account.charged_bytes());
                    done.frontiers += 1;
                }
                Err(error) => logging::warn(
                    "memory",
                    &format!("event=state_reclaim_failed reason={error}"),
                ),
            }
            lock(&shared.state).entries[i].busy = false;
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

/// Unicode White_Space and the separators Python's `str.strip` also
/// removes: what chat templates trim from the ends of message content.
fn trimmed_whitespace(text: &[u8]) -> bool {
    if text.is_empty() {
        return false;
    }
    let mut i = 0;
    while i < text.len() {
        let lead = text[i];
        let mut cp = u32::from(lead);
        let mut length = 1;
        if lead >= 0x80 {
            // No whitespace needs four bytes.
            if lead & 0xE0 == 0xC0 {
                cp = u32::from(lead & 0x1F);
                length = 2;
            } else if lead & 0xF0 == 0xE0 {
                cp = u32::from(lead & 0x0F);
                length = 3;
            } else {
                return false;
            }
            if i + length > text.len() {
                return false;
            }
            for &next in &text[i + 1..i + length] {
                if next & 0xC0 != 0x80 {
                    return false;
                }
                cp = (cp << 6) | u32::from(next & 0x3F);
            }
        }
        let whitespace = (0x09..=0x0D).contains(&cp)
            || cp == 0x20
            || (0x1C..=0x1F).contains(&cp)
            || cp == 0x85
            || cp == 0xA0
            || cp == 0x1680
            || (0x2000..=0x200A).contains(&cp)
            || cp == 0x2028
            || cp == 0x2029
            || cp == 0x202F
            || cp == 0x205F
            || cp == 0x3000;
        if !whitespace {
            return false;
        }
        i += length;
    }
    true
}

/// Where the text of all of a frontier ends in a prompt.
struct FrontierEnd {
    /// Prompt tokens the frontier's text covers.
    prompt: usize,
    /// Bytes of the last of them past the frontier's end, when it ends
    /// inside one, as a reply cut off by the token limit can.
    partial: Vec<u8>,
    /// Frontier tokens whose text the prompt covers: all of them, or fewer
    /// when the whole prompt is byte-identical text ending at a frontier
    /// token boundary (an unchanged retry of a prompt that was itself
    /// aligned).
    frontier: usize,
}

/// Where a chat template may have trimmed whitespace from a reply in the
/// frontier: at the start of a reply, or at its end or before its final
/// (end-of-turn) token. Without a template nothing was trimmed.
#[derive(Clone, Copy)]
struct TrimEdges<'a> {
    starts: &'a [usize],
    ends: &'a [usize],
}

/// Where the text of all of `frontier` ends in `prompt`, or `None` when the
/// texts differ first. A prompt whose whole text exactly equals a longer
/// prefix of the frontier, ending at one of its token boundaries, covers that
/// prefix. Only tokens past an ID mismatch are decoded; equal IDs at a shared
/// boundary are skipped as they are. Frontier whitespace the prompt lacks
/// matches only at the edges of a reply, where the frontier ends or both
/// continue with the same token.
fn frontier_text_end<R: TextModelRunner>(
    frontier: &[Token],
    prompt: &[Token],
    common: usize,
    runner: &R,
    edges: TrimEdges<'_>,
) -> Option<FrontierEnd> {
    let piece = |token: Token| runner.decode(&[token]).unwrap_or_default();
    let (mut f, mut p) = (common, common);
    // Bytes one side has consumed past the other's last token boundary.
    let mut ahead: Vec<u8> = Vec::new();
    let mut frontier_ahead = false;
    // Whitespace was just dropped at a reply edge. A prompt ending there
    // would gain whitespace it never had, unless later text follows the edge.
    let mut trimmed = false;
    loop {
        if ahead.is_empty() {
            if f == frontier.len() {
                return Some(FrontierEnd {
                    prompt: p,
                    partial: Vec::new(),
                    frontier: f,
                });
            }
            if p == prompt.len() {
                if trimmed || f == common {
                    return None;
                }
                return Some(FrontierEnd {
                    prompt: p,
                    partial: Vec::new(),
                    frontier: f,
                });
            }
            if frontier[f] == prompt[p] {
                f += 1;
                p += 1;
                trimmed = false;
                continue;
            }
            trimmed = false;
            ahead = piece(frontier[f]);
            f += 1;
            frontier_ahead = true;
            if ahead.is_empty() {
                return None;
            }
        }
        let (lagging, at) = if frontier_ahead {
            (prompt, &mut p)
        } else {
            (frontier, &mut f)
        };
        if *at == lagging.len() {
            if frontier_ahead {
                return None;
            }
            return Some(FrontierEnd {
                prompt: p,
                partial: ahead,
                frontier: f,
            });
        }
        let next = piece(lagging[*at]);
        *at += 1;
        let n = ahead.len().min(next.len());
        if next.is_empty() || ahead[..n] != next[..n] {
            *at -= 1;
            if !frontier_ahead || !trimmed_whitespace(&ahead) {
                return None;
            }
            // `ahead` is the rest of frontier token f - 1; all of it when the
            // whitespace starts at that token.
            let first = f - 1;
            let whole = ahead.len() == piece(frontier[first]).len();
            while f < frontier.len()
                && frontier[f] != prompt[p]
                && trimmed_whitespace(&piece(frontier[f]))
            {
                f += 1;
            }
            if f < frontier.len() && frontier[f] != prompt[p] {
                return None;
            }
            if !edges.ends.contains(&f) && (!whole || !edges.starts.contains(&first)) {
                return None;
            }
            trimmed = true;
            ahead.clear();
            continue;
        }
        if next.len() <= ahead.len() {
            ahead.drain(..n);
        } else {
            ahead = next[n..].to_vec();
            frontier_ahead = !frontier_ahead;
        }
    }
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
        let _barrier = FrontierBarrier {
            shared: &shared,
            index: self.index,
            armed: true,
        };
        if let Err(error) = self.capture() {
            logging::info(
                "cache",
                &format!("event=frontier_capture_refused reason={error}"),
            );
        }
    }

    fn capture(self) -> Result<()> {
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
        let captured = task
            .capture()
            .map(|frontier| task.publish_snapshot(self.live, Arc::new(frontier), false));
        let history = task.history.take();
        let slot = task.slot.take();
        lock(&shared.state).entries[self.index].history = history;
        if let Some(slot) = slot {
            slot.commit()?;
        }
        captured.map(|_| ())
    }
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
    let mut request = RetentionRequest::new(
        tokens,
        identity.clone(),
        at(input, tokens.len().min(prompt_tokens)),
    );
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

    fn slot_lease(&self) -> CacheResult<&SlotLease<DynAdapter<R>>> {
        self.slot
            .as_ref()
            .ok_or(gufo_cache::Error::Logic("inactive component lease"))
    }

    fn slot_ref(&self) -> CacheResult<&R::State> {
        self.slot_lease()?.slot()
    }

    fn history(&self) -> CacheResult<&ExecutionHistory> {
        self.history
            .as_ref()
            .ok_or(gufo_cache::Error::Logic("component lease has no history"))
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
            context
                .as_ref()
                .is_none_or(|context| context.prefill_stop(boundary, false) == boundary)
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
        if !restored {
            self.settle_capture();
            let adapter = shared.adapter().clone();
            if !clean && !adapter.invalidate(self.state_mut()?) {
                return Err(Error::runtime("component cold initialization failed"));
            }
            self.history = Some(ExecutionHistory::cold(
                &shared.ledger,
                adapter.components(),
                shared.identity.clone(),
            )?);
        }
        // Restore and reset may clear the attachment; install it again.
        let cached = self.cached;
        {
            let state = self.state_mut()?;
            runner.set_prompt_context(state, context.as_ref())?;
            runner.reconcile_state(state, cached)?;
        }
        self.restore_time = if self.restored != 0 {
            elapsed_ms(started)
        } else {
            0.0
        };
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
            checkpoint_tokens: if self.cached != 0 {
                self.cached
            } else {
                nearest
            },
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
            let slot = self
                .slot
                .as_mut()
                .ok_or(gufo_cache::Error::Logic("inactive component lease"))?;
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
            let _ = lock(&shared.state).retention.touch(checkpoint.id());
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
        self.pending_capture = payload_bytes(durable.manifest());
        let pending = shared
            .pending_capture_bytes
            .fetch_add(self.pending_capture, Ordering::AcqRel)
            + self.pending_capture;
        if let Some(prepare) = &shared.resources.prepare_capture {
            prepare(pending);
        }
        let failure_state = shared.state.clone();
        let mut dependency_failed = |private_file: bool, file: DiskFileId| {
            let mut guard = lock(&failure_state);
            let state = &mut *guard;
            if let Some(catalog) = state.catalog.as_mut() {
                catalog.invalidate(private_file, file, state.retention.index_mut());
            }
        };
        let slot = self
            .slot
            .as_mut()
            .ok_or(gufo_cache::Error::Logic("inactive component lease"))?;
        let estimate = restore_estimate(payload_bytes(durable.manifest()), true);
        let await_capture = shared.resources.await_capture.clone();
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
            shared.digest,
            adapter.as_ref(),
            slot.execution()?,
            &mut timing,
            &StopToken::none(),
            None,
            Some(&mut dependency_failed),
            beside
                .as_mut()
                .map(|run| run as gufo_cache::streaming::RestoreCopyRunner<'_>),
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
            shared.identity.clone(),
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
                &shared.query(tokens, at(&self.input, tokens.len())),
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
        let tokens = if tokens.is_empty() {
            &self.prompt[..boundary]
        } else {
            tokens
        };
        // A capture within the disk step has nowhere to go when the RAM
        // cache is off: refuse it here so callers do not log it as failed.
        if !shared.ram_enabled
            && purpose != SnapshotPurpose::BranchPoint
            && shared.within_disk_step(tokens, &at(&self.input, tokens.len()))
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
        let positions = self.shared.adapter().positions(self.slot_ref()?);
        Ok(self.history()?.new_payload_bytes(&positions)?)
    }

    /// New payload capacity an in-pass capture at `boundary` adds.
    /// The same for a checkpoint taken at `boundary` inside a prefill pass.
    /// `None` when the adapter cannot take one there: the caller captures at
    /// a pass boundary instead. Never a reason to fail the request (Gufo
    /// #1240).
    pub fn capture_bytes_at(&self, boundary: usize) -> Result<Option<usize>> {
        let positions = self
            .shared
            .adapter()
            .prefill_checkpoint_positions(self.slot_ref()?, boundary as Rows);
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
        match captured {
            Ok(snapshot) => Ok(snapshot),
            Err(error) => Err(error.into()),
        }
    }

    fn refused(&self) {
        logging::info(
            "cache",
            &format!(
                "{SCHEMA} event=capture_refused reason=byte_capacity tokens={}",
                self.capture_tokens.len()
            ),
        );
    }

    fn failed(error: &gufo_cache::Error) {
        logging::info(
            "cache",
            &format!("{SCHEMA} event=capture_failed reason={error}"),
        );
    }

    /// The capture inside the adapter's capture scope
    /// ([`Adapter::begin_capture`]): this lease holds the slot and runs
    /// nothing on it until the scope ends, after every copy of the capture
    /// completed. Rows it lends were settled when lent; the slot's guard
    /// keeps them until their readers drained.
    fn capture_scoped(&mut self) -> CacheResult<ComponentSnapshot> {
        let adapter = self.shared.adapter().clone();
        let scope = match adapter.begin_capture(self.slot_ref()?) {
            Ok(scope) => scope,
            Err(error) => {
                Self::failed(&error);
                return Err(error);
            }
        };
        let captured = self.capture_checkpoint();
        drop(scope);
        captured
    }

    fn capture_checkpoint(&mut self) -> CacheResult<ComponentSnapshot> {
        let shared = self.shared.clone();
        let adapter = shared.adapter().clone();
        let positions = adapter.positions(self.slot_ref()?);
        let bytes = self.history()?.new_payload_bytes(&positions)?;
        if !shared.ram_enabled || bytes > shared.budget {
            return match self.capture_durable() {
                Ok(Some(snapshot)) => Ok(snapshot),
                Ok(None) => Err(gufo_cache::Error::Runtime(
                    "checkpoint within the disk step".into(),
                )),
                Err(error) if error.is_exhausted() => {
                    self.refused();
                    Err(error)
                }
                Err(error) => {
                    Self::failed(&error);
                    Err(error)
                }
            };
        }
        let capture_tokens = self.capture_tokens.clone();
        let mut retain = retention_request(
            &shared.identity,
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
        let reclaim = || shared.reclaim(&retain);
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
            self.slot
                .as_mut()
                .ok_or(gufo_cache::Error::Logic("inactive component lease"))?,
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
                    if let Some(storage) = shared_payloads
                        .borrow_mut()
                        .get_mut(i)
                        .and_then(Option::take)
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
                    let taken: Vec<bool> = shared_payloads
                        .borrow()
                        .iter()
                        .map(Option::is_some)
                        .collect();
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
                    return Ok(ComponentSnapshot {
                        checkpoint: None,
                        durable: None,
                        bytes: 0,
                    });
                }
                Err(error) => {
                    Self::failed(&error);
                    return Err(error);
                }
            }
        }
        let Some((checkpoint, captured, borrowed, copied, shared_bytes)) = outcome else {
            // RAM refused the copy; the disk fallback, when there is one,
            // may still hold a checkpoint of this boundary.
            if shared.queue.is_some()
                && (self.purpose != SnapshotPurpose::History
                    || self.disk_grid(self.capture_tokens.len()))
            {
                match self.capture_durable() {
                    Ok(Some(snapshot)) => return Ok(snapshot),
                    Ok(None) => {}
                    Err(error) if error.is_exhausted() => {}
                    Err(error) => {
                        Self::failed(&error);
                        return Err(error);
                    }
                }
            }
            self.refused();
            return Err(gufo_cache::Error::Exhausted);
        };
        self.metrics.captures += 1;
        self.metrics.captured_checkpoint_ids.push(checkpoint.id().0);
        self.metrics.captured_bytes += captured;
        self.metrics.borrowed_capacity_bytes += borrowed;
        self.metrics.copied_payload_bytes += copied;
        self.metrics.shared_payload_bytes += shared_bytes;
        Ok(ComponentSnapshot {
            checkpoint: Some(checkpoint),
            durable: None,
            bytes,
        })
    }

    /// A disk-only capture (`CaptureDurable`): rows the slot lends are read
    /// from it by the persistence job, private state and tails staged in
    /// RAM backing. `None` when an earlier disk checkpoint lies within the
    /// disk step.
    fn capture_durable(&mut self) -> CacheResult<Option<ComponentSnapshot>> {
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
            _ => return Err(gufo_cache::Error::Exhausted),
        };
        let adapter = shared.adapter().clone();
        let capture_tokens = self.capture_tokens.clone();
        let capture_input = at(&self.input, capture_tokens.len().min(self.prompt.len()));
        if !self.generated_frontier
            && self.purpose != SnapshotPurpose::BranchPoint
            && shared.within_disk_step(&capture_tokens, &capture_input)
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
                .ok_or(gufo_cache::Error::Logic(
                    "incomplete durable capture positions",
                ))?;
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
        let mut admission = shared.ledger.reserve(
            ResourceCategory::Metadata,
            std::mem::size_of::<DurableCapture>()
                + std::mem::size_of::<ComponentSnapshot>()
                + capture_tokens.len() * std::mem::size_of::<Token>()
                + capture_input.len()
                + descriptors.len() * std::mem::size_of::<DiskComponent>()
                + pieces
                    * (std::mem::size_of::<DiskPayload>()
                        + std::mem::size_of::<PersistenceSource>()
                        + std::mem::size_of::<DurableCopy<DynAdapter<R>>>()
                        + 256),
        )?;
        let metadata = admission.convert()?;
        let (branch, mut ancestor) = {
            let state = lock(&shared.state);
            let entry = &state.entries[self.index];
            (entry.branch.clone(), entry.durable.clone())
        };
        let mut ancestor_pin = DiskReadPin::default();
        if let Some(previous) = &ancestor {
            let manifest = previous.manifest();
            if manifest.tokens.len() > capture_tokens.len()
                || !capture_tokens.starts_with(&manifest.tokens)
                || manifest.input != at(&self.input, manifest.tokens.len())
            {
                ancestor = None;
            } else {
                ancestor_pin = previous.pin()?;
                if !ancestor_pin.is_active() {
                    ancestor = None;
                }
            }
        }
        let mut manifest = DiskManifest {
            checkpoint: ExecutionHistory::allocate_checkpoint_id()?,
            lineage: match &ancestor {
                Some(ancestor) => ancestor.manifest().lineage,
                None => self.history()?.lineage(),
            },
            compatibility: shared.digest,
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
                return Err(gufo_cache::Error::Logic(
                    "incomplete durable capture positions",
                ));
            };
            let mut component = DiskComponent {
                descriptor: *d,
                position: p,
                ..DiskComponent::default()
            };
            let completed = if d.kind.has_rows() {
                p.valid_rows / d.rows_per_chunk * d.rows_per_chunk
            } else {
                0
            };
            // Window components start at their first retained chunk.
            let start = first_chunk_row(d, p.valid_rows);
            let mut inherited = start;
            if completed > start
                && let Some(ancestor) = &ancestor
                && let Some(previous) = ancestor
                    .manifest()
                    .components
                    .iter()
                    .find(|c| c.descriptor.id == d.id)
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
                    Ok(DiskPayload {
                        file,
                        bytes: bytes as u64,
                        checksum: 0,
                    })
                };
            if d.kind == ComponentKind::PrivateState {
                component.private_state = Some(capture(0, 0, true)?);
            } else {
                let mut first = inherited;
                while first < completed {
                    component
                        .chunks
                        .push(capture(first, first + d.rows_per_chunk, false)?);
                    first += d.rows_per_chunk;
                }
                if completed != p.valid_rows {
                    component.tail = Some(capture(completed, p.valid_rows, true)?);
                }
            }
            manifest.components.push(component);
        }
        // Private states, tails, and rows the slot cannot lend are staged in
        // RAM backing, largest first. Reclaim for the staged bytes only. The
        // disk checkpoint replaces no retained one, so keep the source, and
        // protect it explicitly with this turn's edit boundaries.
        let requests: Vec<PayloadRequest> = copies.iter().map(|copy| copy.request).collect();
        let staged: usize = requests.iter().map(|r| r.bytes).sum();
        let mut order: Vec<usize> = (0..copies.len()).collect();
        order.sort_by(|&a, &b| requests[b].bytes.cmp(&requests[a].bytes).then(a.cmp(&b)));
        let mut protected = self.edit_boundaries.clone();
        if self.source.0 != 0 {
            protected.push(self.source);
        }
        let mut retain = retention_request(
            &shared.identity,
            &self.input,
            self.prompt.len(),
            &capture_tokens,
            self.purpose,
            self.stable,
            self.source,
            true,
            staged,
            &protected,
            self.cached,
        );
        self.serving_turn(&mut retain);
        // Without the RAM cache the backing retains nothing: it is full only
        // while other captures wait to be written, and each is queued as it
        // is staged (below). Wait for those writes rather than drop this
        // checkpoint. Exact frontiers stay optional, as in the persistence
        // queue.
        let await_staging = !shared.ram_enabled && !self.generated_frontier;
        let wait_start = Instant::now();
        let mut waited = false;
        while !copies.is_empty() {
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
                    if shared.reclaim(&retain) {
                        continue;
                    }
                    if await_staging && shared.await_staging(wait_start + STAGING_WAIT) {
                        waited = true;
                        continue;
                    }
                    if !shared.ram_enabled {
                        logging::info(
                            "cache",
                            &format!(
                                "{SCHEMA} event=staging_exhausted tokens={} staged_bytes={staged} \
                                 held_bytes={} backing_bytes={} waited_ms={} frontier={}",
                                capture_tokens.len(),
                                shared.staged_bytes(),
                                shared.disk_backing,
                                wait_start.elapsed().as_millis(),
                                u8::from(self.generated_frontier)
                            ),
                        );
                    }
                    return Err(error);
                }
                Err(error) => return Err(error),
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
                return Err(gufo_cache::Error::Logic("missing capture buffer"));
            };
            let payload = buffer.finish()?;
            let owner = payload.owner()?.ok_or(gufo_cache::Error::Logic(
                "persistence source is not immutable",
            ))?;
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
        self.metrics.captures += 1;
        self.metrics
            .captured_checkpoint_ids
            .push(manifest.checkpoint.0);
        if !observed.is_empty() {
            let mut state = lock(&shared.state);
            let entry = &mut state.entries[self.index];
            let _ = entry.observed_writes();
            let captured = Instant::now();
            entry
                .observed
                .extend(observed.into_iter().map(|rows| ObservedWrite {
                    rows,
                    tokens: capture_tokens.len(),
                    captured,
                }));
        }
        let durable = Arc::new(DurableCapture {
            _metadata: metadata,
            branch,
            _ancestor_pin: ancestor_pin,
            manifest,
            sources: Mutex::new(sources),
        });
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
        Ok(Some(ComponentSnapshot {
            checkpoint: None,
            durable: Some(durable),
            bytes,
        }))
    }

    /// Retains `snapshot` for `tokens` and queues it for disk; the bytes
    /// retained.
    pub fn publish_snapshot(
        &mut self,
        tokens: Vec<Token>,
        snapshot: Arc<ComponentSnapshot>,
        fallback: bool,
    ) -> usize {
        let shared = self.shared.clone();
        if let Some(durable) = &snapshot.durable {
            let started = Instant::now();
            self.metrics.disk_queued_bytes += shared.persist_durable(durable).unwrap_or(0);
            self.metrics.disk_enqueue_ms += elapsed_ms(started);
            return 0;
        }
        let Some(checkpoint) = &snapshot.checkpoint else {
            return 0;
        };
        let new_payload_bytes = match self.capture_bytes() {
            Ok(bytes) => bytes,
            Err(_) => snapshot.bytes,
        };
        let mut retain = retention_request(
            &shared.identity,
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
        let admitted = lock(&shared.state)
            .retention
            .admit(&retain, &mut || Ok(checkpoint.clone()));
        shared.drain_demotion();
        if !admitted {
            return 0;
        }
        if self.purpose == SnapshotPurpose::History {
            if self.edit_boundaries.len() == RetentionPolicy::RECORD_LIMIT {
                logging::warn("cache", "too many edit boundaries in one turn");
                return snapshot.bytes;
            }
            self.edit_boundaries.push(checkpoint.id());
        }
        if !self.persist {
            return snapshot.bytes;
        }
        let started = Instant::now();
        let grid = self.disk_grid(checkpoint.boundary() as usize);
        match shared.persist_checkpoint(checkpoint, false, grid) {
            Ok(bytes) => self.metrics.disk_queued_bytes += bytes,
            Err(error) => logging::info(
                "cache",
                &format!("event=persistence_refused reason={error}"),
            ),
        }
        self.metrics.disk_enqueue_ms += elapsed_ms(started);
        snapshot.bytes
    }

    /// Publishes `snapshot` (if any) for `tokens` and keeps the live
    /// frontier at `live_tokens`; empty `live_tokens` keep no frontier.
    pub fn commit(
        &mut self,
        tokens: Vec<Token>,
        snapshot: Option<Arc<ComponentSnapshot>>,
        live_tokens: Vec<Token>,
    ) -> Result<usize> {
        let bytes = match snapshot {
            Some(snapshot) => self.publish_snapshot(tokens, snapshot, true),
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
        let mut barrier = FrontierBarrier {
            shared: &shared,
            index: self.index,
            armed: false,
        };
        let mut async_frontier = false;
        if capture_frontier {
            let mut state = lock(&shared.state);
            async_frontier = state
                .entries
                .iter()
                .enumerate()
                .all(|(i, e)| i == self.index || (!e.busy && !e.frontier_active));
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
            match self.capture() {
                Ok(frontier) => {
                    let _ = self.publish_snapshot(live_tokens.clone(), Arc::new(frontier), false);
                }
                Err(error) => logging::info(
                    "cache",
                    &format!("event=frontier_capture_refused reason={error}"),
                ),
            }
        }
        let mut slot = self
            .slot
            .take()
            .ok_or(Error::logic("inactive component lease"))?;
        let positions = shared.adapter().positions(slot.slot()?);
        let location = slot.location()?;
        if let Err(error) = slot.commit() {
            self.slot = None;
            self.invalidate();
            return Err(error.into());
        }
        let live_input = at(&self.input, self.prompt.len());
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
        let index_live = |state: &mut State, index: usize| {
            let entry = &state.entries[index];
            let frontier = LiveFrontier {
                location,
                tokens: entry.live_tokens.clone(),
                compatibility: shared.identity.clone(),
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
                self.active = false;
                return Err(error.into());
            }
        };
        if indexed {
            state.entries[self.index].busy = false;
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
                prompt: self.prompt.clone(),
                stable: self.stable,
                cached: self.cached,
                source: self.source,
                persist: self.persist,
                live: entry.live_tokens.clone(),
            };
            let spawned = std::thread::Builder::new()
                .name("cache-frontier".into())
                .spawn(move || task.run());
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

    /// Optional checkpoints planned for this prompt's prefill.
    pub fn planned_captures(&self, stable: usize) -> Vec<usize> {
        let shared = &self.shared;
        // Off with no disk cache keeps no checkpoint.
        if !shared.ram_enabled && shared.queue.is_none() {
            return Vec::new();
        }
        let adapter = shared.adapter();
        // Each grid checkpoint keeps its private state and at most a window
        // plus a partial leading chunk.
        let mut private_bytes = 0;
        for d in adapter.components() {
            match d.kind {
                ComponentKind::PrivateState => private_bytes += d.state_bytes,
                ComponentKind::WindowRows => {
                    private_bytes += (d.window_rows + d.rows_per_chunk - 1) as usize * d.row_bytes;
                }
                ComponentKind::AppendRows => {}
            }
        }
        let Ok(state) = self.slot_ref() else {
            return Vec::new();
        };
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
            },
        );
        plan.unwrap_or_default()
            .into_iter()
            .filter(|capture| {
                !capture.required
                    && !self.has_snapshot_for(&self.prompt[..capture.boundary as usize])
            })
            .map(|capture| capture.boundary as usize)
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
        if !self.persist || self.shared.queue.is_none() {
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
            self.shared
                .pending_capture_bytes
                .fetch_sub(self.pending_capture, Ordering::AcqRel);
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
