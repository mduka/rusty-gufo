//! Port of `tests/cli/text_model_runner_test.cpp`: the runner pool over the
//! component cache, with the C++ test's fake runner, whose state is a slot of
//! gufo-cache's fake adapter in host memory.

mod fake_cache;

use std::sync::{Arc, Mutex, MutexGuard};

use gufo_cache::ResourceLedger;
use gufo_cache::testing::FakeAdapter;
use gufo_core::sampling::SamplingConfig;
use gufo_core::text::{
    BatchFallbackLog, BatchFallbacks, CancellationCheck, ChatRequest, ComponentCacheResources,
    Error, ErrorKind, NoPromptContext, Result, Sampler, TextDecodeSelection, TextExecutionPlan,
    TextModelRunner, TextPrefillStep, TextRunnerAdvance, TextRunnerCapabilities,
    TextRunnerDescriptor, TextRunnerMeasuredResources, TextRunnerResourceClaim, TextRunnerState,
    TextSchedulingProfile, Token,
};
use gufo_serve::component_text_cache::component_cache_json;
use gufo_serve::logging::{self, LogLevel};
use gufo_serve::pool::{
    AcquireOptions, TextRunnerPool, TextRunnerRamCacheOptions, parse_ram_cache_option,
};
use gufo_serve::sched::PREFILL_UNIT_TOKENS;

use fake_cache::{
    FakeCacheOptions, Frontiers, ObservedAdapter, ObservedSlot, Observer, SlotFields,
    make_fake_cache_resources,
};

#[derive(Default)]
struct FakeStats {
    fail_after_advance: bool,
    states_created: usize,
    invalidations: usize,
    snapshot_restores: usize,
    snapshot_captures: usize,
    cancellation_bindings: usize,
    cancellation_clears: usize,
    prepared_prefixes: Vec<Vec<Token>>,
    prefill_spans: Vec<usize>,
    advanced_tokens: Vec<Token>,
    advanced_batches: Vec<Vec<Token>>,
}

type Stats = Arc<Mutex<FakeStats>>;

fn lock(stats: &Stats) -> MutexGuard<'_, FakeStats> {
    stats.lock().expect("stats")
}

fn stats() -> Stats {
    Arc::default()
}

/// Tests that run decode calls take this: `gufo_decode_submission_rows` is
/// the process's, and [`decode_submission_rows`] checks its exact increase.
fn decode_serial() -> MutexGuard<'static, ()> {
    static SERIAL: Mutex<()> = Mutex::new(());
    SERIAL.lock().unwrap_or_else(|e| e.into_inner())
}

/// What a checkpoint restores besides the adapter's rows.
#[derive(Debug, Clone, Default)]
struct FakeFrontier {
    position: usize,
    decode_count: usize,
    frontier: Option<Token>,
}

struct FakeFields {
    stats: Stats,
    frontier: FakeFrontier,
}

impl SlotFields for FakeFields {
    fn reset(&mut self) {
        self.frontier = FakeFrontier::default();
    }
}

type FakeState = ObservedSlot<FakeFields>;

impl TextRunnerState for FakeState {
    fn invalidate(&mut self) {
        let _ = ObservedSlot::invalidate(self);
        self.fields.reset();
    }

    fn set_cancellation_check(&mut self, check: Option<CancellationCheck>) {
        let mut stats = lock(&self.fields.stats);
        if check.is_some() {
            stats.cancellation_bindings += 1;
        } else {
            stats.cancellation_clears += 1;
        }
    }

    fn measured_resources(&self) -> TextRunnerMeasuredResources {
        TextRunnerMeasuredResources {
            per_request_state_bytes: Some(64),
            temporary_scratch_bytes: Some(16),
        }
    }
}

/// `ObservedAdapter`: counts slots, restores, captures and invalidations.
struct StatsObserver(Stats);

impl Observer for StatsObserver {
    fn slot_created(&self) {
        lock(&self.0).states_created += 1;
    }

    fn invalidated(&self, _executed: bool) {
        lock(&self.0).invalidations += 1;
    }

    fn private_captured(&self, _label: Token) {
        lock(&self.0).snapshot_captures += 1;
    }

    fn restore_began(&self) {
        lock(&self.0).snapshot_restores += 1;
    }
}

#[derive(Clone)]
struct FakeSampler;

impl Sampler for FakeSampler {
    fn accept(&mut self, _token: Token) {}
}

struct FakeRunner {
    stats: Stats,
    state_capacity_bytes: usize,
    max_context: u32,
    frontiers: Frontiers<FakeFrontier>,
    fallbacks: Arc<BatchFallbackLog>,
}

impl FakeRunner {
    fn new(stats: &Stats) -> Self {
        Self::sized(stats, 256)
    }

    fn sized(stats: &Stats, state_capacity_bytes: usize) -> Self {
        Self {
            stats: stats.clone(),
            state_capacity_bytes,
            max_context: 64,
            frontiers: Frontiers::default(),
            fallbacks: Arc::default(),
        }
    }

    /// A 32K context (`LongSnapshotRunner`).
    fn long(stats: &Stats) -> Self {
        Self { max_context: 32768, ..Self::new(stats) }
    }

    fn remember(&self, state: &FakeState) {
        self.frontiers.remember(state.recurrent_hash(), &state.fields.frontier);
    }

    fn recall(&self, state: &mut FakeState) {
        state.fields.frontier = self.frontiers.recall(state.recurrent_hash());
    }
}

impl TextModelRunner for FakeRunner {
    type State = FakeState;
    type Sampler = FakeSampler;
    type PromptContext = NoPromptContext;

    /// One unsplit pass of the scheduler's prompt unit beside decoders.
    fn scheduling_profile(&self) -> TextSchedulingProfile {
        TextSchedulingProfile {
            pass_tokens: PREFILL_UNIT_TOKENS,
            ..TextSchedulingProfile::default()
        }
    }

    fn descriptor(&self) -> TextRunnerDescriptor {
        TextRunnerDescriptor {
            model_id: "fake-model".into(),
            state_abi: "fake-state-v1".into(),
            max_context: self.max_context,
            capabilities: TextRunnerCapabilities {
                incremental_prefill: true,
                ..TextRunnerCapabilities::default()
            },
        }
    }

    fn resource_claim(&self) -> TextRunnerResourceClaim {
        TextRunnerResourceClaim {
            resident_weights_bytes: None,
            state_capacity_bytes: Some(self.state_capacity_bytes),
            per_request_state_bytes: Some(64),
            temporary_scratch_bytes: Some(16),
            retained_snapshot_capacity_bytes: Some(1 << 25),
            retained_snapshot_ceiling_bytes: None,
            requires_device_runtime_lock: false,
            demand_mapped_state_bytes: None,
        }
    }

    fn supported_plans(&self) -> Vec<TextExecutionPlan> {
        vec![
            TextExecutionPlan::SERIAL,
            TextExecutionPlan::batched(2),
            TextExecutionPlan::batched(4),
            TextExecutionPlan::batched(8),
        ]
    }

    fn tokenize(&self, text: &str) -> Result<Vec<Token>> {
        Ok(text.bytes().map(Token::from).collect())
    }

    fn render_and_tokenize(&self, request: &ChatRequest) -> Result<Option<Vec<Token>>> {
        request.messages.first().map(|m| self.tokenize(&m.content)).transpose()
    }

    fn decode(&self, tokens: &[Token]) -> Result<Vec<u8>> {
        Ok(tokens.iter().map(|t| t.to_string()).collect::<String>().into_bytes())
    }

    fn create_cache_resources(
        &self,
        ledger: &ResourceLedger,
        _ram_bytes: usize,
    ) -> Result<ComponentCacheResources<FakeState>> {
        let stats = self.stats.clone();
        let adapter = ObservedAdapter::with_fields(
            FakeAdapter::new(16),
            Arc::new(StatsObserver(self.stats.clone())),
            move || FakeFields { stats: stats.clone(), frontier: FakeFrontier::default() },
        );
        Ok(make_fake_cache_resources(
            ledger,
            Arc::new(adapter),
            FakeCacheOptions {
                private_blocks: 512,
                row_backing_bytes: 64,
                total_row_bytes: 1 << 20,
                ..FakeCacheOptions::default()
            },
        )?)
    }

    fn reconcile_state(&self, state: &mut FakeState, _position: usize) -> Result<()> {
        self.recall(state);
        Ok(())
    }

    fn create_sampler(&self, _config: &SamplingConfig, _prompt: &[Token]) -> Result<FakeSampler> {
        Ok(FakeSampler)
    }

    fn prepare_prefix_reuse(&self, state: &mut FakeState, prefix: &[Token]) -> Result<()> {
        if state.fields.frontier.position != prefix.len() {
            return Err(Error::logic("fake retained prefix position mismatch"));
        }
        lock(&self.stats).prepared_prefixes.push(prefix.to_vec());
        Ok(())
    }

    fn prefill(
        &self,
        state: &mut FakeState,
        prompt: &[Token],
        offset: usize,
        max_input_tokens: usize,
    ) -> Result<TextPrefillStep> {
        if offset != state.fields.frontier.position || offset >= prompt.len() {
            return Err(Error::logic("invalid fake prefill position"));
        }
        let consumed = max_input_tokens.min(prompt.len() - offset);
        lock(&self.stats).prefill_spans.push(consumed);
        state.append(&prompt[offset..offset + consumed])?;
        let fake = &mut state.fields.frontier;
        fake.position += consumed;
        let ready = fake.position == prompt.len();
        if ready {
            fake.frontier = Some(90);
        }
        self.remember(state);
        Ok(TextPrefillStep { consumed_tokens: consumed, decode_ready: ready })
    }

    fn select_next(
        &self,
        state: &mut FakeState,
        _sampler: &mut FakeSampler,
    ) -> Result<TextDecodeSelection> {
        let fake = &state.fields.frontier;
        let frontier =
            fake.frontier.ok_or_else(|| Error::logic("fake state has no decode frontier"))?;
        if fake.decode_count == 2 {
            return Ok(TextDecodeSelection { stop: true, ..TextDecodeSelection::default() });
        }
        let token = frontier + fake.decode_count as Token;
        Ok(TextDecodeSelection {
            stop: false,
            token,
            piece: token.to_string().into_bytes(),
            logprobs: None,
        })
    }

    fn advance(&self, state: &mut FakeState, token: Token) -> Result<()> {
        let fail = {
            let mut stats = lock(&self.stats);
            stats.advanced_tokens.push(token);
            stats.fail_after_advance
        };
        state.append(&[token])?;
        state.fields.frontier.position += 1;
        state.fields.frontier.decode_count += 1;
        self.remember(state);
        if fail {
            return Err(Error::runtime("injected failure after state mutation"));
        }
        Ok(())
    }

    fn advance_batch(
        &self,
        advances: &mut [TextRunnerAdvance<'_, FakeState>],
    ) -> Result<Vec<Result<()>>> {
        lock(&self.stats).advanced_batches.push(advances.iter().map(|a| a.token).collect());
        for advance in advances.iter_mut() {
            self.advance(advance.state, advance.token)?;
        }
        Ok(advances.iter().map(|_| Ok(())).collect())
    }

    fn checkpoint_position(&self, state: &FakeState) -> Result<usize> {
        Ok(state.fields.frontier.position)
    }

    fn batch_fallbacks(&self) -> BatchFallbacks {
        self.fallbacks.snapshot()
    }
}

fn pool(runner: FakeRunner, states: usize) -> TextRunnerPool<FakeRunner> {
    TextRunnerPool::new(Arc::new(runner), states, None).expect("pool")
}

fn stable_prefix(tokens: usize) -> AcquireOptions<NoPromptContext> {
    AcquireOptions { cache_prefix_tokens: tokens, ..AcquireOptions::default() }
}

#[test]
fn bounded_prefill_decode_and_prefix_reuse() {
    let _serial = decode_serial();
    let stats = stats();
    let pool = pool(FakeRunner::new(&stats), 1);
    assert_eq!(pool.descriptor().model_id, "fake-model", "pool exposes the validated runner");
    assert_eq!(pool.capacity(), 1, "pool exposes its bounded capacity");
    {
        let mut request = pool.acquire(vec![1, 2, 3, 4]).expect("acquire");
        assert!(request.is_active(), "cold request acquires state");
        assert!(!request.cache_hit(), "first request is a miss");
        assert_eq!(request.cached_prompt_tokens(), 0, "cold request starts at token zero");
        let first = request.prefill(2).expect("prefill");
        assert!(
            first.consumed_tokens == 2 && !first.decode_ready,
            "first prefill obeys its input budget"
        );
        let second = request.prefill(8).expect("prefill");
        assert!(
            second.consumed_tokens == 2 && second.decode_ready,
            "second prefill reaches the decode frontier"
        );
        let token = request.select_next().expect("select");
        assert!(!token.stop && token.token == 90, "first frontier token is selected");
        request.advance().expect("advance");
        let token = request.select_next().expect("select");
        assert!(!token.stop && token.token == 91, "second frontier token is selected");
        request.advance().expect("advance");
        assert!(
            request.select_next().expect("select").stop,
            "runner reports an explicit stop boundary"
        );
        request.commit().expect("commit");
    }
    {
        let mut extension = pool.acquire(vec![1, 2, 3, 4, 90, 91, 7, 8]).expect("acquire");
        assert!(extension.cache_hit(), "exact extension reuses opaque state");
        assert_eq!(
            extension.cached_prompt_tokens(),
            6,
            "cache boundary includes advanced decode tokens"
        );
        assert_eq!(
            lock(&stats).prepared_prefixes,
            vec![vec![1, 2, 3, 4, 90, 91]],
            "runner prepares retained metadata before suffix prefill"
        );
        let suffix = extension.prefill(16).expect("prefill");
        assert!(
            suffix.consumed_tokens == 2 && suffix.decode_ready,
            "only the uncached suffix is prefetched"
        );
        extension.invalidate();
    }
    let stats = lock(&stats);
    assert_eq!(
        stats.prefill_spans,
        vec![2, 2, 2],
        "runner receives deterministic bounded prefill work units"
    );
    assert_eq!(
        stats.advanced_tokens,
        vec![90, 91],
        "runner receives one decode advance per emitted token"
    );
}

/// A long leading system message gets a branch point at its end, so the
/// next conversation repeating it resumes there. A read-only request and a
/// disabled cache plan none, so their first prefill pass is not split
/// (`TestSharedPrefixCheckpoint`, Gufo #1672).
#[test]
fn shared_prefix_checkpoint() {
    let prefill = |pool: &TextRunnerPool<FakeRunner>, prompt: Vec<Token>, capture: bool| {
        let options =
            AcquireOptions { capture, shared_prefix_tokens: 1100, ..AcquireOptions::default() };
        let mut request = pool.acquire_with(prompt, options).expect("acquire");
        while !request.prefill(4096).expect("prefill").decode_ready {}
        request.commit().expect("commit");
    };
    let prompt: Vec<Token> = vec![7; 1200];
    {
        let stats = stats();
        let pool = pool(FakeRunner::long(&stats), 1);
        prefill(&pool, prompt.clone(), true);
        assert_eq!(
            lock(&stats).prefill_spans,
            [1100, 100],
            "the first prefill pass ends at the shared prefix"
        );
        let mut repeated = prompt.clone();
        repeated.truncate(1100);
        // The same instructions, a new message.
        repeated.resize(1250, 9);
        let mut next = pool.acquire(repeated).expect("acquire");
        assert_eq!(
            next.cached_prompt_tokens(),
            1100,
            "a new conversation resumes at the shared prefix's end"
        );
        next.invalidate();
    }
    {
        let stats = stats();
        let pool = pool(FakeRunner::long(&stats), 1);
        prefill(&pool, prompt.clone(), false);
        assert_eq!(
            lock(&stats).prefill_spans,
            [1200],
            "a read-only request does not split its pass for a branch point"
        );
    }
    {
        let stats = stats();
        let pool = TextRunnerPool::with_ram_cache(
            Arc::new(FakeRunner::long(&stats)),
            1,
            None,
            TextRunnerRamCacheOptions { enabled: false, ..TextRunnerRamCacheOptions::default() },
        )
        .expect("pool");
        prefill(&pool, prompt, true);
        assert_eq!(
            lock(&stats).prefill_spans,
            [1200],
            "a disabled cache does not split the pass for a branch point"
        );
    }
}

#[test]
fn abandoned_request_rolls_back_state() {
    let stats = stats();
    let pool = pool(FakeRunner::new(&stats), 1);
    let before_release = {
        let mut request = pool.acquire(vec![4, 5, 6]).expect("acquire");
        request.prefill(3).expect("prefill");
        lock(&stats).invalidations
    };
    assert!(
        lock(&stats).invalidations > before_release,
        "abandoned request invalidates partially executed state"
    );
    let mut retry = pool.acquire(vec![4, 5, 6, 7]).expect("acquire");
    assert!(!retry.cache_hit(), "rolled-back state is not reusable");
    retry.invalidate();
}

#[test]
fn request_binds_and_clears_cancellation() {
    let stats = stats();
    let pool = pool(FakeRunner::new(&stats), 1);
    let mut request = pool
        .acquire_with(
            vec![4, 5, 6],
            AcquireOptions { is_cancelled: Some(Arc::new(|| false)), ..AcquireOptions::default() },
        )
        .expect("acquire");
    assert_eq!(
        lock(&stats).cancellation_bindings,
        1,
        "request binds its cancellation check to opaque state"
    );
    request.invalidate();
    assert!(
        lock(&stats).cancellation_clears >= 1,
        "request clears its cancellation check before releasing state"
    );
}

/// A batch the runner ran one request at a time after it failed logs the
/// reason at debug level and counts once in `/metrics`; the next batch
/// without a new fallback does neither.
#[test]
fn a_batch_fallback_is_logged_and_counted_once() {
    let _serial = decode_serial();
    let stats = stats();
    let runner = FakeRunner::new(&stats);
    let fallbacks = Arc::clone(&runner.fallbacks);
    let pool = pool(runner, 2);
    let mut first = pool.acquire(vec![1]).expect("acquire");
    let mut second = pool.acquire(vec![2]).expect("acquire");
    assert!(first.prefill(1).expect("prefill").decode_ready);
    assert!(second.prefill(1).expect("prefill").decode_ready);
    let plan = pool.select_decode_plan(2).expect("plan");
    let count = || {
        gufo_serve::metrics::sample("gufo_decode_batch_fallbacks_total")
            .and_then(|value| value.parse::<u64>().ok())
            .expect("the counter renders")
    };
    let before = count();
    fallbacks.record("batched decoding needs the stacked attention projection");
    for round in 0..2 {
        first.select_next().expect("select");
        second.select_next().expect("select");
        let (results, log) = logging::capture_at(LogLevel::Debug, || {
            pool.advance_batch(&mut [&mut first, &mut second], &plan)
        });
        assert!(results.expect("advance batch").iter().all(|r| r.is_ok()));
        let line = "[DEBUG] [scheduler] a batch of 2 requests fell back to decoding one at a \
                    time (1 so far): batched decoding needs the stacked attention projection";
        assert_eq!(log.contains(line), round == 0, "round {round}: {log}");
        assert_eq!(count() - before, 1, "round {round}");
    }
    first.invalidate();
    second.invalidate();
}

#[test]
fn batched_advance_preserves_independent_requests() {
    let _serial = decode_serial();
    let stats = stats();
    let pool = pool(FakeRunner::new(&stats), 2);
    let mut first = pool.acquire(vec![1]).expect("acquire");
    let mut second = pool.acquire(vec![2]).expect("acquire");
    assert!(
        first.prefill(1).expect("prefill").decode_ready
            && second.prefill(1).expect("prefill").decode_ready,
        "independent requests reach their decode frontiers"
    );
    assert!(
        first.select_next().expect("select").token == 90
            && second.select_next().expect("select").token == 90,
        "independent requests select their pending tokens"
    );
    let plan = pool.select_decode_plan(2).expect("plan");
    assert_eq!(plan, TextExecutionPlan::batched(2), "two ready requests select W=2");
    let results = pool.advance_batch(&mut [&mut first, &mut second], &plan).expect("advance batch");
    assert!(results.iter().all(|r| r.is_ok()));
    assert_eq!(
        lock(&stats).advanced_batches,
        vec![vec![90, 90]],
        "one batched runner call receives both request tokens"
    );
    assert!(
        first.select_next().expect("select").token == 91
            && second.select_next().expect("select").token == 91,
        "batched advance independently updates both request states"
    );
    first.invalidate();
    second.invalidate();
}

/// Gufo's `TestDecodeSubmissionRows`: each runner decode call observes the
/// rows it submits once, bucketed by the rows and not by the plan's width.
#[test]
fn decode_submission_rows() {
    let _serial = decode_serial();
    const NAME: &str = "gufo_decode_submission_rows";
    let sample = |series: String| -> f64 {
        gufo_serve::metrics::sample(&series)
            .and_then(|value| value.parse().ok())
            .expect("the histogram renders")
    };
    let count = || sample(format!("{NAME}_count"));
    let sum = || sample(format!("{NAME}_sum"));
    let bucket = |limit: usize| sample(format!("{NAME}_bucket{{le=\"{limit}\"}}"));
    let (count_before, sum_before) = (count(), sum());
    let (singles, small, total) = (bucket(1), bucket(4), bucket(8));

    let stats = stats();
    let pool = pool(FakeRunner::sized(&stats, 1024), 8);
    let plan = pool.select_decode_plan(8).expect("plan");
    let mut prompt: Token = 0;
    for width in [8, 8, 4, 1] {
        let mut requests: Vec<_> = (0..width)
            .map(|_| {
                prompt += 1;
                pool.acquire(vec![prompt]).expect("acquire")
            })
            .collect();
        for request in &mut requests {
            assert!(
                request.prefill(1).expect("prefill").decode_ready
                    && !request.select_next().expect("select").stop,
                "row ready to advance"
            );
        }
        if width == 1 {
            requests[0].advance().expect("advance");
        } else {
            // The four-row submission also uses the width-eight plan.
            let mut rows: Vec<_> = requests.iter_mut().collect();
            let results = pool.advance_batch(&mut rows, &plan).expect("advance batch");
            assert!(results.iter().all(|r| r.is_ok()));
        }
    }
    assert!(
        count() - count_before == 4.0 && sum() - sum_before == 21.0,
        "count each advance once and sum the rows submitted to the runner"
    );
    assert!(
        bucket(1) - singles == 1.0 && bucket(4) - small == 2.0 && bucket(8) - total == 4.0,
        "bucket submitted rows independently of the plan width"
    );
}

#[test]
fn resource_claims_are_validated_before_allocation() {
    let stats = stats();
    let result = TextRunnerPool::new(Arc::new(FakeRunner::sized(&stats, 159)), 2, None);
    assert!(
        matches!(result, Err(ref e) if e.kind() == ErrorKind::InvalidArgument),
        "aggregate request-state claim must fit capacity"
    );
    let message = result.err().map(|e| e.message().to_owned()).unwrap_or_default();
    assert!(
        message.contains("2 sessions at 64-token context")
            && message.contains("need 80 bytes")
            && message.contains("only 159 bytes")
            && message.contains("at most 1 session fits"),
        "capacity rejection reports the claim and the sessions that fit: {message}"
    );
    assert_eq!(
        lock(&stats).states_created,
        0,
        "invalid resource claim is rejected before state allocation"
    );
}

#[test]
fn ram_cache_option_parsing() {
    let off = parse_ram_cache_option("off").expect("off");
    assert!(!off.enabled, "off disables the RAM cache");
    let automatic = parse_ram_cache_option("0").expect("0");
    assert!(
        automatic.enabled && automatic.capacity_bytes == 0,
        "0 still selects the automatic budget"
    );
    let explicit = parse_ram_cache_option("17179869184").expect("bytes");
    assert!(
        explicit.enabled && explicit.capacity_bytes == 16 << 30,
        "a byte count is an explicit budget"
    );
    for bad in [
        "",
        "OFF",
        "Off",
        " off",
        "off ",
        "none",
        "-1",
        "+5",
        "1.5",
        "16G",
        "0x10",
        "99999999999999999999999",
    ] {
        let error = parse_ram_cache_option(bad).expect_err(bad);
        assert!(
            error.contains("off") && error.contains("--cache-ram-bytes"),
            "the error names the option and the off value: {bad}: {error}"
        );
    }
}

/// With several execution states, intermediate checkpoints are copied on a
/// worker while the scheduler could run peers; the next prefill joins the
/// copy before it changes the state.
#[test]
fn concurrent_sessions_capture_checkpoints_on_a_worker() {
    let stats = stats();
    let pool = pool(FakeRunner::long(&stats), 2);
    let mut prompt = vec![1; 10000];
    let mut original = pool.acquire_with(prompt.clone(), stable_prefix(9900)).expect("acquire");
    while !original.prefill_complete() {
        original.prefill(32768).expect("prefill");
        // A parked lease resumes once its copy is done.
        while original.snapshot_pending() {
            std::thread::yield_now();
        }
    }
    original.commit().expect("commit");
    assert!(lock(&stats).snapshot_captures >= 2, "the intermediate checkpoints were captured");
    prompt[9000] = 2;
    let mut late_edit = pool.acquire_with(prompt.clone(), stable_prefix(9900)).expect("acquire");
    assert!(
        late_edit.cache_hit() && late_edit.cached_prompt_tokens() == 8192,
        "worker-captured checkpoints restore like synchronous ones: {}",
        late_edit.cached_prompt_tokens()
    );
    late_edit.invalidate();
}

/// The admission and commit reports reach `usage.gufo.component_cache`
/// with Gufo's schema.
#[test]
fn commit_reports_the_component_cache() {
    let _serial = decode_serial();
    let stats = stats();
    let pool = pool(FakeRunner::new(&stats), 1);
    let mut request = pool.acquire(vec![1, 2, 3, 4, 5]).expect("acquire");
    let admission = request.component_cache_metrics().expect("admission report");
    assert_eq!(admission.prefilled, 0);
    assert!(request.prefill(64).expect("prefill").decode_ready);
    request.select_next().expect("select");
    request.advance().expect("advance");
    let commit = request.commit().expect("commit");
    let report = commit.component_cache.expect("commit report");
    assert_eq!(report.prefilled, 5);
    assert!(report.captures >= 1, "the prompt snapshot was captured");
    let json = component_cache_json(&report);
    assert_eq!(json.member_str("schema", ""), "component-cache-v1");
    for key in [
        "reuse",
        "selection_reason",
        "deepest_live_tokens",
        "deepest_ram_tokens",
        "deepest_disk_tokens",
        "selected_tokens",
        "restored_bytes",
        "remapped_bytes",
        "prefilled_tokens",
        "captures",
        "captured_capacity_bytes",
        "borrowed_capacity_bytes",
        "copied_payload_bytes",
        "shared_payload_bytes",
        "captured_checkpoint_ids",
        "global_spill",
        "global_ledger_bytes",
        "global_ram_bytes",
        "global_peak_ledger_bytes",
        "global_peak_ram_bytes",
        "global_persistence_pinned_bytes",
        "global_peak_persistence_pinned_bytes",
        "global_categories",
    ] {
        assert!(json.contains(key), "component_cache.{key}");
    }
    let categories = json.find("global_categories").expect("categories");
    assert_eq!(categories.members().len(), 7);
    assert!(!json.contains("global_persistence"), "no disk cache, no persistence queue");
}
