//! A bounded pool of runner states with exact-prefix continuation reuse
//! (`TextRunnerPool`, `src/cli/serve/text_model_runner.cpp`).
//!
//! A request leases one execution slot of the component cache for its
//! prompt, reusing the longest retained prefix from RAM (live frontier or
//! checkpoint) or disk, then drives prefill and decode work units. On commit
//! it publishes a checkpoint at the stable prompt boundary plus its live
//! frontier; on cancellation it keeps only completed work. Prompt captures
//! run on a worker thread while the request is frozen, so other requests
//! keep running.

use std::path::PathBuf;
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use gufo_core::sampling::SamplingConfig;
use gufo_core::text::{
    CancellationCheck, Error, HOST_SNAPSHOT_HEADROOM_BYTES, HostMemorySample, PromptContext,
    Result, Sampler, TextDecodeSelection, TextDecodeStep, TextExecutionPlan, TextExecutionPlanKind,
    TextModelRunner, TextPrefillStep, TextRunnerAdvance, TextRunnerCapabilities, TextRunnerDecode,
    TextRunnerDescriptor, TextRunnerResourceClaim, TextRunnerState, Token, sample_host_meminfo,
    sample_host_memory,
};

pub use crate::component_text_cache::RestoreRunner;
use crate::component_text_cache::{ComponentCacheMetrics, ComponentTextCache};
use crate::continuation_types::{ContinuationLookup, SnapshotEventReason, SnapshotPurpose};
use crate::logging;
use crate::publication_wait::PendingPublication;

mod acquire;
mod batch;
mod component;
mod events;
mod request;

use component::ComponentRequest;
use events::*;

const ADMISSION_POLL_INTERVAL: Duration = Duration::from_millis(10);

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TextRunnerDiskCacheOptions {
    pub directory: PathBuf,
    pub capacity_bytes: usize,
    /// Ignored with a warning (`--cache-disk-staging-bytes`): disk
    /// transfers stream through the cache's internal staging buffer.
    pub staging_capacity_bytes: usize,
    /// Shared prefixes shorter than this are cheaper to prefill than to
    /// restore.
    pub shared_prefix_min_tokens: usize,
    /// Zero shares no checkpoint at a prompt's whole common prefix with a
    /// retained one; otherwise such a prefix of at least
    /// `shared_prefix_min_tokens` is shared.
    pub shared_prefix_max_boundaries: usize,
    /// The least advance over a stored prefix worth persisting: a
    /// continuation moves a few hundred tokens per turn, and the tokens
    /// between two checkpoints are cheaper to prefill again than the
    /// rewrite. Zero disables the gate.
    pub min_checkpoint_step_tokens: usize,
}

impl TextRunnerDiskCacheOptions {
    pub const DEFAULT_CAPACITY_BYTES: usize = 8 << 30;
}

impl Default for TextRunnerDiskCacheOptions {
    fn default() -> Self {
        Self {
            directory: PathBuf::new(),
            capacity_bytes: Self::DEFAULT_CAPACITY_BYTES,
            staging_capacity_bytes: 0,
            shared_prefix_min_tokens: 128,
            shared_prefix_max_boundaries: 4,
            min_checkpoint_step_tokens: 2048,
        }
    }
}

/// The RAM snapshot cache (`TextRunnerRamCacheOptions`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TextRunnerRamCacheOptions {
    /// Zero selects min(the model's snapshot budget, 32 GiB) after session
    /// allocation; an explicit limit may exceed that budget up to the
    /// model's ceiling, which keeps 4 GiB of host RAM free.
    pub capacity_bytes: usize,
    /// False keeps no RAM checkpoints and reserves no RAM-cache backing, and
    /// `capacity_bytes` is ignored. Sessions still reuse their own live
    /// state.
    pub enabled: bool,
    /// Free backing committed before readiness and kept through idle
    /// periods, within the budget (`--cache-ram-reserve-bytes`; C++ commits
    /// a fixed 2 GiB and keeps everything). Zero commits nothing before the
    /// first prefill and returns all free backing when idle.
    pub reserve_bytes: usize,
}

impl Default for TextRunnerRamCacheOptions {
    fn default() -> Self {
        Self {
            capacity_bytes: 0,
            enabled: true,
            reserve_bytes: Self::DEFAULT_RESERVE_BYTES,
        }
    }
}

impl TextRunnerRamCacheOptions {
    pub const AUTOMATIC_MAX_BYTES: usize = 32 << 30;
    pub const DEFAULT_RESERVE_BYTES: usize = 512 << 20;
}

/// A `--cache-ram-bytes` value (`ParseRamCacheOption`): `off`, or a byte
/// count where 0 selects the automatic budget.
pub fn parse_ram_cache_option(
    text: &str,
) -> std::result::Result<TextRunnerRamCacheOptions, String> {
    if text == "off" {
        return Ok(TextRunnerRamCacheOptions {
            enabled: false,
            ..TextRunnerRamCacheOptions::default()
        });
    }
    // Digits only, as `std::from_chars` reads them: no sign or space.
    match text.parse::<usize>() {
        Ok(bytes) if text.bytes().all(|byte| byte.is_ascii_digit()) => {
            Ok(TextRunnerRamCacheOptions {
                capacity_bytes: bytes,
                ..TextRunnerRamCacheOptions::default()
            })
        }
        _ => Err(format!(
            "--cache-ram-bytes must be off or a byte count (0 = auto), not '{text}'"
        )),
    }
}

/// What a finished request published.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct CommitMetrics {
    /// The component cache's report, for runners served through it.
    pub component_cache: Option<ComponentCacheMetrics>,
    pub snapshot_bytes: usize,
    pub snapshot_ms: f64,
    pub disk_queued_bytes: usize,
    pub disk_enqueue_ms: f64,
    /// The n-gram embedding rows the request gathered, read before the
    /// commit returned the leased state (`Request::ngram_rows`).
    pub ngram_rows: gufo_core::text::TextRunnerNgramRows,
}

/// Options of `TextRunnerPool::acquire`.
pub struct AcquireOptions<C> {
    pub sampling: SamplingConfig,
    pub is_cancelled: Option<CancellationCheck>,
    pub context: Option<Arc<C>>,
    /// False bypasses prompt reuse (`cache_prompt: false`); the finished
    /// state may still be retained.
    pub reuse_prompt: bool,
    /// The stable prompt boundary before mutable assistant framing; zero
    /// means the whole prompt.
    pub cache_prefix_tokens: usize,
    /// False (`ignore_eos`) generates through the model's stop tokens.
    pub stop_at_eos: bool,
    /// False (`cache_persist: false`) keeps this request's checkpoints out of
    /// the disk cache; it may still restore existing disk checkpoints and
    /// use the RAM cache.
    pub persist: bool,
}

impl<C> Default for AcquireOptions<C> {
    fn default() -> Self {
        Self {
            sampling: SamplingConfig::default(),
            is_cancelled: None,
            context: None,
            reuse_prompt: true,
            cache_prefix_tokens: 0,
            stop_at_eos: true,
            persist: true,
        }
    }
}

struct Validated<R> {
    runner: Arc<R>,
    descriptor: TextRunnerDescriptor,
    plans: Vec<TextExecutionPlan>,
}

fn per_state_reservation_bytes(resources: &TextRunnerResourceClaim) -> Result<Option<usize>> {
    match (
        resources.per_request_state_bytes,
        resources.temporary_scratch_bytes,
    ) {
        (Some(state), Some(scratch)) => state
            .checked_add(scratch)
            .map(Some)
            .ok_or_else(|| Error::invalid("text runner resource claim overflows")),
        _ => Ok(None),
    }
}

/// `std::timed_mutex` with cancellation polling: publishes a live
/// checkpoint before another admission can fall back to an older snapshot.
struct AdmissionGate {
    held: Mutex<bool>,
    released: Condvar,
}

struct AdmissionGuard<'a>(&'a AdmissionGate);

impl AdmissionGate {
    fn lock(&self, is_cancelled: Option<&CancellationCheck>) -> Option<AdmissionGuard<'_>> {
        let mut held = self.held.lock().unwrap_or_else(|e| e.into_inner());
        while *held {
            let (guard, timeout) = self
                .released
                .wait_timeout(held, ADMISSION_POLL_INTERVAL)
                .unwrap_or_else(|e| e.into_inner());
            held = guard;
            if *held && timeout.timed_out() && is_cancelled.is_some_and(|c| c()) {
                return None;
            }
        }
        *held = true;
        Some(AdmissionGuard(self))
    }
}

impl Drop for AdmissionGuard<'_> {
    fn drop(&mut self) {
        *self.0.held.lock().unwrap_or_else(|e| e.into_inner()) = false;
        self.0.released.notify_one();
    }
}

pub struct TextRunnerPool<R: TextModelRunner> {
    validated: Arc<Validated<R>>,
    cache: ComponentTextCache<R>,
    admission: AdmissionGate,
    shared_prefix_min_tokens: usize,
    shared_prefix_max_boundaries: usize,
    /// Replaces the live host sample, for tests.
    host_sampler: Mutex<Option<HostSampler>>,
}

/// A source of host memory samples ([`gufo_core::text::sample_host_memory`]).
pub type HostSampler = Arc<dyn Fn() -> HostMemorySample + Send + Sync>;

/// One request's lease on a runner state; inactive when acquisition was
/// cancelled or after it committed.
pub struct PoolRequest<R: TextModelRunner> {
    inner: Option<Box<ComponentRequest<R>>>,
}

/// A planned checkpoint this close to a shared position is cheaper to use
/// than capturing another: followers prefill the gap themselves.
pub const SHARED_CHECKPOINT_SLACK: usize = 64;
/// A shared prefix must add at least this many tokens to what a request can
/// already restore before it waits for a peer's shared checkpoint; shorter
/// gaps cost less to prefill again.
pub const SHARED_PREFIX_MIN_TOKENS: usize = 512;
/// A prompt that diverges from a retained one after at least this many
/// common tokens publishes a checkpoint there for later prompts. Lower than
/// [`SHARED_PREFIX_MIN_TOKENS`]: nobody waits for it, and a short system
/// prompt shared by many short requests is worth one RAM copy.
pub const SHARED_BRANCH_MIN_TOKENS: usize = 192;

fn empty_request() -> Error {
    Error::logic("text runner request is empty")
}

fn elapsed_ms(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1e3
}

impl<R: TextModelRunner> TextRunnerPool<R> {
    pub fn new(
        runner: Arc<R>,
        state_count: usize,
        disk_cache: Option<TextRunnerDiskCacheOptions>,
    ) -> Result<Self> {
        Self::with_ram_cache(
            runner,
            state_count,
            disk_cache,
            TextRunnerRamCacheOptions::default(),
        )
    }

    pub fn with_ram_cache(
        runner: Arc<R>,
        state_count: usize,
        disk_cache: Option<TextRunnerDiskCacheOptions>,
        ram_cache: TextRunnerRamCacheOptions,
    ) -> Result<Self> {
        let validated = Arc::new(validate_runner(runner, state_count)?);
        let cache = Self::component_cache(
            &validated.runner,
            state_count,
            disk_cache.as_ref(),
            ram_cache,
        )?;
        let disk = disk_cache.as_ref();
        Ok(Self {
            validated,
            cache,
            admission: AdmissionGate {
                held: Mutex::new(false),
                released: Condvar::new(),
            },
            shared_prefix_min_tokens: disk.map_or(0, |d| d.shared_prefix_min_tokens),
            shared_prefix_max_boundaries: disk.map_or(0, |d| d.shared_prefix_max_boundaries),
            host_sampler: Mutex::new(None),
        })
    }

    pub fn runner(&self) -> &Arc<R> {
        &self.validated.runner
    }

    /// The descriptor validated at construction.
    pub fn descriptor(&self) -> &TextRunnerDescriptor {
        &self.validated.descriptor
    }

    pub fn capacity(&self) -> usize {
        self.cache.capacity()
    }

    /// Waits until every accepted disk write finished.
    pub fn flush_disk(&self) {
        self.cache.flush_disk();
    }

    /// A new request is refused while the host's shortfall below its
    /// reserve exceeds this (Gufo #932): `MemAvailable` below 2 GiB without
    /// free CMA pages (`kAdmissionShortfallBytes`).
    pub const ADMISSION_SHORTFALL_BYTES: u64 = HOST_SNAPSHOT_HEADROOM_BYTES / 2;

    /// The host sample, `live` when no test sampler is set.
    fn host_sample(&self, live: fn() -> HostMemorySample) -> HostMemorySample {
        let sampler = self
            .host_sampler
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        sampler.map_or_else(live, |sample| sample())
    }

    /// The scheduler is idle: nothing runs, is queued or waits (`Idle`).
    /// Called on its thread when it goes idle and about once a second while
    /// it stays idle, to return memory only running work holds
    /// ([`TextModelRunner::idle`]) and, when other processes leave the host
    /// short of its reserve, RAM-cache memory
    /// ([`ComponentTextCache::relieve_host_pressure`]).
    pub fn idle(&self) {
        self.validated.runner.idle();
        self.cache
            .relieve_host_pressure(&self.host_sample(sample_host_memory));
    }

    /// The host's shortfall below its reserve when it is too short to admit
    /// new work: more than [`Self::ADMISSION_SHORTFALL_BYTES`]
    /// (`AdmissionShortfall`). Running work then finishes, the scheduler goes
    /// idle and the RAM cache gives memory back.
    pub fn admission_shortfall(&self) -> Option<u64> {
        // Per request: `/proc/meminfo` alone, as the shortfall ignores
        // cgroup limits.
        let shortfall = self
            .host_sample(sample_host_meminfo)
            .reserve_shortfall_bytes();
        (shortfall > Self::ADMISSION_SHORTFALL_BYTES).then_some(shortfall)
    }

    /// Replaces the live host sample, for tests (`SetHostSampler`).
    pub fn set_host_sampler(&self, sampler: HostSampler) {
        *self.host_sampler.lock().unwrap_or_else(|e| e.into_inner()) = Some(sampler);
    }
}
