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
use std::sync::atomic::{AtomicU64, Ordering};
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
use gufo_mem::{SessionFit, StateLedger, StateReservation};

pub use crate::component_text_cache::RestoreRunner;
use crate::component_text_cache::{ComponentCacheMetrics, ComponentTextCache, SlotPin, StateClaim};
use crate::continuation_types::{ContinuationLookup, SnapshotEventReason, SnapshotPurpose};
use crate::logging;
use crate::publication_wait::PendingPublication;
use crate::text_lora::RequestLora;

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
    /// `--cache-disk-max-age`: retire a checkpoint whose last store or
    /// restore is older than this, at startup and while idle. `None` keeps
    /// it until its space is needed.
    pub max_age: Option<Duration>,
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
            max_age: None,
        }
    }
}

/// The RAM snapshot cache (`TextRunnerRamCacheOptions`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TextRunnerRamCacheOptions {
    /// Zero selects min(the model's snapshot budget, 32 GiB) after session
    /// allocation, or the whole budget when `--cache-ram-reserve-bytes` set
    /// the host reserve; an explicit limit may exceed that budget up to the
    /// model's ceiling, which keeps the host reserve free
    /// ([`gufo_mem::host_reserve_bytes`], 4 GiB by default).
    pub capacity_bytes: usize,
    /// False keeps no RAM checkpoints and reserves no RAM-cache backing, and
    /// `capacity_bytes` is ignored. Sessions still reuse their own live
    /// state.
    pub enabled: bool,
    /// Free backing committed before readiness and kept through idle
    /// periods, within the budget (`--cache-ram-warm-bytes`; C++ commits
    /// a fixed 2 GiB and keeps everything). Zero commits nothing before the
    /// first prefill and returns all free backing when idle; `None` takes the
    /// model's default ([`TextModelRunner::ram_cache_warm_bytes`]), else
    /// [`Self::DEFAULT_WARM_BYTES`].
    pub warm_bytes: Option<usize>,
}

impl Default for TextRunnerRamCacheOptions {
    fn default() -> Self {
        Self { capacity_bytes: 0, enabled: true, warm_bytes: None }
    }
}

impl TextRunnerRamCacheOptions {
    pub const AUTOMATIC_MAX_BYTES: usize = 32 << 30;
    /// The warm backing of a model that sets none of its own.
    pub const DEFAULT_WARM_BYTES: usize = 512 << 20;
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
        _ => Err(format!("--cache-ram-bytes must be off or a byte count (0 = auto), not '{text}'")),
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
    /// The end of the prefix new prompts are expected to repeat, such as a
    /// leading system message
    /// ([`TextPreparedPrompt`](gufo_core::text::TextPreparedPrompt)), or 0
    /// (Gufo #1672).
    pub shared_prefix_tokens: usize,
    /// False (`ignore_eos`) generates through the model's stop tokens.
    pub stop_at_eos: bool,
    /// False (`cache_persist: false`) keeps this request's checkpoints out of
    /// the disk cache; it may still restore existing disk checkpoints and
    /// use the RAM cache.
    pub persist: bool,
    /// False (`cache_capture: false`) makes the request read-only for the
    /// cache: it still restores matching checkpoints, but captures none,
    /// splits no prefill pass for one and keeps no live frontier.
    pub capture: bool,
    /// State the request reserved ahead of its session
    /// ([`TextRunnerPool::reserve_state`]): the session it lands on claims
    /// the ticket's tokens from its reservation, and what it does not claim
    /// returns to the budget with the ticket.
    pub state: Option<StateTicket>,
    /// A disk write admission does not wait for
    /// ([`PendingPublication::checkpoint_id`](crate::publication_wait::PendingPublication)):
    /// set it only when the caller already waited for that write as long as
    /// it is worth, else 0 (Gufo #1480).
    pub waited_checkpoint: u64,
    /// The request's adapter selection (Gufo #1536): the cache keys, keeps
    /// and restores its prompt in that selection's partition, and the lease
    /// installs it on the state. The default is stock.
    pub lora: RequestLora,
}

impl<C> Default for AcquireOptions<C> {
    fn default() -> Self {
        Self {
            sampling: SamplingConfig::default(),
            is_cancelled: None,
            context: None,
            reuse_prompt: true,
            cache_prefix_tokens: 0,
            shared_prefix_tokens: 0,
            stop_at_eos: true,
            persist: true,
            capture: true,
            state: None,
            waited_checkpoint: 0,
            lora: RequestLora::default(),
        }
    }
}

/// State a request reserved ahead of its session (`StateTicket`), with the
/// pin on the idle live frontier it continues when the reservation
/// credited that frontier's state (Gufo #1716).
#[derive(Debug)]
pub struct StateTicket {
    pub tokens: usize,
    pub reservation: StateReservation,
    pub pinned_slot: Option<SlotPin>,
}

struct Validated<R> {
    runner: Arc<R>,
    descriptor: TextRunnerDescriptor,
    plans: Vec<TextExecutionPlan>,
    /// Set when the sessions share their demand-mapped state (Gufo #715).
    shared_state: Option<SessionFit>,
}

/// Caps the state ledger's promise while sessions share their state, from
/// before their regions exist until after they are gone
/// (`SharedStateCap`).
struct SharedStateCap {
    active: bool,
}

impl SharedStateCap {
    fn new(fit: Option<&SessionFit>, sessions: usize, context: u32) -> Result<Self> {
        let Some(fit) = fit else {
            return Ok(Self { active: false });
        };
        let ledger = StateLedger::process();
        if ledger.promise_cap() != 0 {
            return Err(Error::logic("only one text model may share session state per process"));
        }
        ledger.set_promise_cap(fit.cap_bytes);
        logging::info(
            "memory",
            &format!(
                "event=sessions_share_state sessions={sessions} context={context} \
                 full_context_sessions={} shared_state_bytes={}",
                fit.full_sessions, fit.cap_bytes
            ),
        );
        Ok(Self { active: true })
    }
}

impl Drop for SharedStateCap {
    fn drop(&mut self) {
        if self.active {
            StateLedger::process().set_promise_cap(0);
        }
    }
}

fn per_state_reservation_bytes(resources: &TextRunnerResourceClaim) -> Result<Option<usize>> {
    match (resources.per_request_state_bytes, resources.temporary_scratch_bytes) {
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
    /// The runner's batch fallbacks already logged and counted.
    batch_fallbacks_seen: AtomicU64,
    /// Dropped after the cache: the cap outlives the sessions' regions.
    _shared_state_cap: SharedStateCap,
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
        Self::with_ram_cache(runner, state_count, disk_cache, TextRunnerRamCacheOptions::default())
    }

    pub fn with_ram_cache(
        runner: Arc<R>,
        state_count: usize,
        disk_cache: Option<TextRunnerDiskCacheOptions>,
        ram_cache: TextRunnerRamCacheOptions,
    ) -> Result<Self> {
        let validated = Arc::new(validate_runner(runner, state_count)?);
        let shared_state_cap = SharedStateCap::new(
            validated.shared_state.as_ref(),
            state_count,
            validated.descriptor.max_context,
        )?;
        let cache =
            Self::component_cache(&validated.runner, state_count, disk_cache.as_ref(), ram_cache)?;
        let disk = disk_cache.as_ref();
        Ok(Self {
            validated,
            cache,
            admission: AdmissionGate { held: Mutex::new(false), released: Condvar::new() },
            shared_prefix_min_tokens: disk.map_or(0, |d| d.shared_prefix_min_tokens),
            shared_prefix_max_boundaries: disk.map_or(0, |d| d.shared_prefix_max_boundaries),
            host_sampler: Mutex::new(None),
            batch_fallbacks_seen: AtomicU64::new(0),
            _shared_state_cap: shared_state_cap,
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
        let sampler = self.host_sampler.lock().unwrap_or_else(|e| e.into_inner()).clone();
        sampler.map_or_else(live, |sample| sample())
    }

    /// The scheduler is idle: nothing runs, is queued or waits (`Idle`).
    /// Called on its thread when it goes idle and about once a second while
    /// it stays idle, to return memory only running work holds
    /// ([`TextModelRunner::idle`]) and, when other processes leave the host
    /// short of its reserve, RAM-cache memory
    /// ([`ComponentTextCache::relieve_host_pressure`]), and to retire disk
    /// checkpoints past `--cache-disk-max-age`
    /// ([`ComponentTextCache::retire_aged_disk`]).
    pub fn idle(&self) {
        self.validated.runner.idle();
        self.cache.relieve_host_pressure(&self.host_sample(sample_host_memory));
        // A failed retirement retries on the next idle tick.
        let _ = self.cache.retire_aged_disk();
    }

    /// The host's shortfall below its reserve when it is too short to admit
    /// new work: more than [`Self::ADMISSION_SHORTFALL_BYTES`]
    /// (`AdmissionShortfall`). Running work then finishes, the scheduler goes
    /// idle and the RAM cache gives memory back.
    pub fn admission_shortfall(&self) -> Option<u64> {
        // Per request: `/proc/meminfo` alone, as the shortfall ignores
        // cgroup limits.
        let shortfall = self.host_sample(sample_host_meminfo).reserve_shortfall_bytes();
        (shortfall > Self::ADMISSION_SHORTFALL_BYTES).then_some(shortfall)
    }

    /// Replaces the live host sample, for tests (`SetHostSampler`).
    pub fn set_host_sampler(&self, sampler: HostSampler) {
        *self.host_sampler.lock().unwrap_or_else(|e| e.into_inner()) = Some(sampler);
    }

    /// Generated tokens a request claims ahead, at admission and each time
    /// decoding nears its claim (`kStateDecodeTokens`).
    pub const STATE_DECODE_TOKENS: usize = 8192;

    /// Whether sessions share their demand-mapped state (Gufo #715): more
    /// sessions are configured at full context than fit at once. Each
    /// request then claims the tokens it may write, and is admitted only
    /// when they fit.
    pub fn shared_state(&self) -> bool {
        self.cache.shared_state()
    }

    /// Tokens a request of `prompt_tokens` claims at admission: the prompt
    /// and up to [`Self::STATE_DECODE_TOKENS`] of `max_new_tokens`, within
    /// the context and as far as the shared state could ever hold
    /// (`StateClaimTokens`). `None` when not even the prompt and one token
    /// fit in it: the request can never run.
    pub fn state_claim_tokens(&self, prompt_tokens: usize, max_new_tokens: usize) -> Option<usize> {
        let context = self.validated.descriptor.max_context as usize;
        let tokens = context
            .min(prompt_tokens.saturating_add(max_new_tokens.min(Self::STATE_DECODE_TOKENS)));
        if !self.shared_state() {
            return Some(tokens);
        }
        let cap = StateLedger::process().promise_cap();
        let bytes = |tokens: usize| self.cache.state_bytes_for(tokens);
        if bytes(tokens) <= cap {
            return Some(tokens);
        }
        let least = context.min(prompt_tokens.saturating_add(1));
        if bytes(least) > cap {
            return None;
        }
        // The most decode tokens the budget could ever hold beside the
        // prompt.
        let (mut low, mut high) = (least, tokens);
        while high - low > 1 {
            let mid = low + (high - low) / 2;
            if bytes(mid) <= cap {
                low = mid;
            } else {
                high = mid;
            }
        }
        Some(low)
    }

    /// The longest prompt the shared state can hold with one generated
    /// token, at most one token short of the context (`MaxPromptTokens`).
    pub fn max_prompt_tokens(&self) -> usize {
        let context = self.validated.descriptor.max_context as usize;
        if !self.shared_state() {
            return context.saturating_sub(1);
        }
        let cap = StateLedger::process().promise_cap();
        let bytes = |tokens: usize| self.cache.state_bytes_for(tokens);
        if bytes(context) <= cap {
            return context.saturating_sub(1);
        }
        let (mut low, mut high) = (0, context);
        while high - low > 1 {
            let mid = low + (high - low) / 2;
            if bytes(mid) <= cap {
                low = mid;
            } else {
                high = mid;
            }
        }
        // One generated token beside the prompt.
        low.saturating_sub(1)
    }

    /// Reserves `tokens` of state for a request about to be admitted
    /// (`ReserveState`): with `reuse_prompt`, the idle live frontier
    /// `prompt` continues in `lora`'s selection (up to its stable boundary
    /// `cache_prefix_tokens`) is credited and pinned, so only the growth is
    /// reserved (Gufo #1716, #1536);
    /// idle sessions' state is reclaimed when short. A read-only request
    /// (`capture` false) first tries to fit beside that frontier (Gufo
    /// #1773). `None` when they do not fit now. Call where no model work is
    /// in flight.
    #[allow(clippy::too_many_arguments)]
    pub fn reserve_state(
        &self,
        tokens: usize,
        prompt: &[Token],
        context: Option<&R::PromptContext>,
        lora: &RequestLora,
        reuse_prompt: bool,
        cache_prefix_tokens: usize,
        capture: bool,
    ) -> Option<StateTicket> {
        let bytes = self.cache.state_bytes_for(tokens);
        let claim = self.cache.reserve_state(
            bytes,
            prompt,
            context,
            lora,
            ComponentTextCache::<R>::STATE_WRITE_WAIT,
            reuse_prompt,
            cache_prefix_tokens,
            capture,
        )?;
        Some(StateTicket { tokens, reservation: claim.reservation, pinned_slot: claim.pinned_slot })
    }

    /// Charged state bytes [`ComponentTextCache::reclaim_state`] could free.
    pub fn reclaimable_state_bytes(&self) -> usize {
        self.cache.reclaimable_state_bytes()
    }

    /// Raises a running request's claim to `tokens`, reclaiming idle
    /// sessions' state when short (`ExtendState`); `lora` is the request's
    /// selection, whose frontier it keeps. False when it does not fit now.
    pub fn extend_state(
        &self,
        request: &PoolRequest<R>,
        lora: &RequestLora,
        tokens: usize,
    ) -> bool {
        let Some(account) = request.state_account() else {
            return true;
        };
        let tokens = tokens.min(self.validated.descriptor.max_context as usize);
        if account.claim(tokens, None) {
            return true;
        }
        let needed = account.bytes_for(tokens).saturating_sub(account.charged_bytes());
        if StateLedger::process()
            .chargeable_bytes()
            .saturating_add(self.cache.reclaimable_state_bytes())
            < needed
        {
            return false;
        }
        self.cache.reclaim_state(
            needed,
            request.prompt(),
            request.prompt_context(),
            lora,
            Duration::ZERO,
            true,
            usize::MAX,
            false,
        ) && account.claim(tokens, None)
    }
}
