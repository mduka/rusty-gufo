#![allow(dead_code)]

//! The fake runner and helpers of `tests/cli/text_generation_scheduler_test.cpp`,
//! shared by the scheduler and server metrics tests. The runner's state is a
//! slot of gufo-cache's fake adapter on the component cache: prefill and
//! advance append rows, and the frontier a checkpoint restores is recalled
//! by the slot's recurrent hash. With [`Config::text_lora`] the runner also
//! offers text adapters, as upstream's `AdapterRunner` does.

use std::any::Any;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use gufo_cache::testing::FakeAdapter;
use gufo_cache::{ResourceLedger, Rows};
use gufo_core::sampling::{SamplingConfig, TokenLogprob, TokenLogprobs};
use gufo_core::text::lora::{
    TEXT_LORA_MAX_RANK, TextAdapterKind, TextLoraCapability, TextLoraHandle, TextLoraRegistration,
    TextLoraSelection,
};
use gufo_core::text::{
    ChatRequest, ComponentCacheResources, ContinuationInputPrefix, DeviceStatus, Error,
    GenerationErrorCode, PromptContext, Result, Sampler, TextDecodeSelection, TextDecodeStep,
    TextExecutionPlan, TextModelRunner, TextPrefillPass, TextPrefillProgress, TextPrefillStep,
    TextRunnerAdvance, TextRunnerCapabilities, TextRunnerDecode, TextRunnerDescriptor,
    TextRunnerResourceClaim, TextRunnerState, TextSchedulingProfile, Token, default_advance_batch,
    default_decode_batch, default_decode_step,
};
use gufo_serve::backend::GenerationResult;
use gufo_serve::pool::TextRunnerPool;
use gufo_serve::sched::PREFILL_UNIT_TOKENS;
use gufo_serve::scheduler::{
    RequestMetadata, SchedulerRequest, TextGenerationScheduler, TextSchedulerPolicy,
};

use crate::fake_cache::{
    FakeCacheOptions, Frontiers, ObservedAdapter, ObservedSlot, Observer, SlotFields,
    make_fake_cache_resources,
};

pub const TEST_TIMEOUT: Duration = Duration::from_secs(5);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EventKind {
    Prefill,
    Advance,
    /// A layered pass stops before its group `count`.
    Yield,
    /// It resumes there.
    Resume,
}

#[derive(Debug, Clone, Copy)]
pub struct Event {
    pub kind: EventKind,
    pub label: Token,
    pub count: usize,
}

#[derive(Default)]
pub struct Gate {
    pub events: Vec<Event>,
    pub advance_batches: Vec<Vec<Token>>,
    pub block_advance_label: Option<Token>,
    /// The labelled request's advance that blocks, counted from its first.
    pub block_advance_at: usize,
    pub block_prefill_label: Option<Token>,
    pub throw_advance_label: Option<Token>,
    /// Advancing this request panics on the scheduler thread.
    pub panic_advance_label: Option<Token>,
    pub advance_gate_label: Token,
    pub prefill_gate_label: Token,
    pub advance_gate_entered: bool,
    pub prefill_gate_entered: bool,
    pub release_advance: bool,
    pub release_prefill: bool,
    /// The first yield of this request's layered passes waits for
    /// `release_yield`, on the scheduler thread before the decode round.
    pub block_yield_label: Option<Token>,
    pub yield_gate_entered: bool,
    pub release_yield: bool,
}

/// Behaviour fixed before the scheduler starts.
#[derive(Clone)]
pub struct Config {
    pub incremental_prefill: bool,
    pub prefill_capacity: usize,
    pub supports_batched_advance: bool,
    pub final_token_advance_required: bool,
    pub incremental_text_is_exact: bool,
    pub multi_token_decode: bool,
    /// Greedy constrained requests take multi-token steps
    /// (`constrained_multi_token_decode`); others are refused there.
    pub constrained_multi_token_decode: bool,
    pub batched_multi_token_decode: bool,
    pub actual_batch_width: usize,
    pub prefix_reuse: bool,
    pub preview_first_token: bool,
    /// Counts the first-token previews the runner returned.
    pub previews: Arc<AtomicUsize>,
    /// The pieces of each request's generated tokens in order, with a stop
    /// after the last; empty means the token numbers.
    pub output_pieces: Vec<&'static str>,
    /// Text the pieces hold back ([`TextModelRunner::held_text`]); a `*`
    /// marks a selected token not advanced yet.
    pub held_text: &'static str,
    /// Reading this request's held text fails.
    pub throw_held_text_label: Option<Token>,
    /// Requests may carry a [`FakePromptContext`].
    pub accepts_prompt_context: bool,
    pub max_context: u32,
    /// Generation stops after this many decoded tokens.
    pub stop_after: Option<usize>,
    /// Selects EOS after this many decoded tokens, unless `ignore_eos`.
    pub eos_after: Option<usize>,
    /// Requests share nothing unless asked; a capture observer implies it.
    pub snapshots: bool,
    /// Runs as each capture reads the private state.
    pub snapshot_callback: Option<Arc<dyn Fn() + Send + Sync>>,
    /// Like `snapshot_callback`, with the label of the request that
    /// captures.
    pub labeled_snapshot_callback: Option<Arc<dyn Fn(Token) + Send + Sync>>,
    /// Runs with the prompt's label after a prefill enters, past the prefill
    /// gate, and before it updates the state.
    pub before_prefill: Option<Arc<dyn Fn(Token) + Send + Sync>>,
    /// `None`: an unsplit profile one scheduler unit wide
    /// ([`FakeControl::unit_tokens`]), so passes beside decoders take one
    /// unit.
    pub scheduling: Option<TextSchedulingProfile>,
    /// Each decode advance inside a yield takes this long.
    pub yield_advance_delay: Duration,
    /// Runs where a restore copies its first rows in, on the thread that
    /// runs the restore's copies.
    pub restore_callback: Option<Arc<dyn Fn() + Send + Sync>>,
    /// Restores may copy beside decode (a restore queue of their own).
    pub restore_beside_decode: bool,
    /// Shared session state (Gufo #715): sessions keep demand-mapped state
    /// of [`FAKE_STATE_ROW_BYTES`] per token in accounts, and the runner's
    /// capacity holds this many sessions at full context beside
    /// `shared_fixed_bytes` of fixed state each.
    pub shared_full_sessions: Option<usize>,
    /// With `shared_full_sessions`, the runner's state capacity in place of
    /// that many sessions at full context.
    pub shared_capacity_bytes: Option<usize>,
    pub shared_fixed_bytes: usize,
    /// With `supports_batched_advance`, the widest batched plan: 2 or 4
    /// (`max_batch_width`).
    pub max_batch_width: usize,
    /// Runs after each yield of a layered pass is logged, before the
    /// decode round (`before_yield`).
    pub before_yield: Option<Arc<dyn Fn() + Send + Sync>>,
    /// The runner offers the fake text adapter capability ([`FakeLora`],
    /// upstream's `AdapterRunner`).
    pub text_lora: bool,
}

/// 1,024 tokens per 2 MiB page (`kFakeStateRowBytes`).
pub const FAKE_STATE_ROW_BYTES: usize = gufo_mem::PAGE_BYTES / 1024;

impl Config {
    /// The runner retains continuations (`Retains`).
    pub fn retains(&self) -> bool {
        self.snapshots
            || self.snapshot_callback.is_some()
            || self.labeled_snapshot_callback.is_some()
    }
}

impl Default for Config {
    fn default() -> Self {
        Self {
            incremental_prefill: true,
            prefill_capacity: usize::MAX,
            supports_batched_advance: false,
            final_token_advance_required: true,
            incremental_text_is_exact: false,
            multi_token_decode: false,
            constrained_multi_token_decode: false,
            batched_multi_token_decode: false,
            actual_batch_width: 4,
            prefix_reuse: true,
            preview_first_token: false,
            previews: Arc::default(),
            output_pieces: Vec::new(),
            held_text: "",
            throw_held_text_label: None,
            accepts_prompt_context: false,
            max_context: 128,
            stop_after: None,
            eos_after: None,
            snapshots: false,
            snapshot_callback: None,
            labeled_snapshot_callback: None,
            before_prefill: None,
            scheduling: None,
            yield_advance_delay: Duration::ZERO,
            restore_callback: None,
            restore_beside_decode: true,
            shared_full_sessions: None,
            shared_capacity_bytes: None,
            shared_fixed_bytes: 0,
            max_batch_width: 4,
            before_yield: None,
            text_lora: false,
        }
    }
}

#[derive(Default)]
pub struct FakeControl {
    pub config: Config,
    pub gate: Mutex<Gate>,
    pub condition: Condvar,
    pub invalidations: AtomicUsize,
    pub states_created: AtomicUsize,
    pub decode_calls: AtomicUsize,
    pub batch_preparations: AtomicUsize,
    /// The fake device reports itself lost to probes, or else pending.
    pub device_lost: AtomicBool,
    pub device_pending: AtomicBool,
    pub device_probes: AtomicUsize,
    /// Calls of the runner's idle hook.
    pub idle_calls: AtomicUsize,
    pub first_request_advance_ns: AtomicI64,
    /// Between the layer groups of a pass.
    pub yielding: AtomicBool,
    /// Every decode advance takes this many microseconds.
    pub advance_delay_us: AtomicU64,
    /// The scheduler's prompt unit, set by [`make_scheduler`]; zero is
    /// [`PREFILL_UNIT_TOKENS`].
    pub unit_tokens: AtomicUsize,
    /// The sessions' accounts while they share their state.
    pub accounts: Mutex<Vec<Arc<gufo_mem::StateAccount>>>,
    /// Each delta [`FakeLora`] installed on a state, in order.
    pub lora_installs: Mutex<Vec<i32>>,
    /// Batched advances or decodes whose rows ran different selections.
    pub mixed_batches: AtomicUsize,
    /// The session counts [`FakeLora`] finalized registrations for.
    pub lora_finalized: Mutex<Vec<usize>>,
    /// With [`Config::text_lora`], chat prompts render as `[1]` after this
    /// many more failures (`AdapterRunner::render_failures`).
    pub render_failures: AtomicI64,
}

impl FakeControl {
    pub fn new(config: Config) -> Arc<Self> {
        Arc::new(Self { config, ..Self::default() })
    }

    pub fn with_gate(config: Config, setup: impl FnOnce(&mut Gate)) -> Arc<Self> {
        let control = Self::new(config);
        setup(&mut control.gate());
        control
    }

    pub fn gate(&self) -> MutexGuard<'_, Gate> {
        self.gate.lock().expect("gate")
    }

    pub fn wait_for_advance(&self, label: Token) {
        let gate = self.gate();
        let (_gate, timeout) = self
            .condition
            .wait_timeout_while(gate, TEST_TIMEOUT, |g| {
                !(g.advance_gate_entered && g.advance_gate_label == label)
            })
            .expect("gate");
        assert!(!timeout.timed_out(), "timed out waiting for blocked decode advance");
    }

    pub fn wait_for_prefill(&self, label: Token) {
        let gate = self.gate();
        let (_gate, timeout) = self
            .condition
            .wait_timeout_while(gate, TEST_TIMEOUT, |g| {
                !(g.prefill_gate_entered && g.prefill_gate_label == label)
            })
            .expect("gate");
        assert!(!timeout.timed_out(), "timed out waiting for blocked prefill");
    }

    pub fn release_advance(&self) {
        self.gate().release_advance = true;
        self.condition.notify_all();
    }

    pub fn release_prefill(&self) {
        self.gate().release_prefill = true;
        self.condition.notify_all();
    }

    pub fn wait_for_yield(&self) {
        let gate = self.gate();
        let (_gate, timeout) = self
            .condition
            .wait_timeout_while(gate, TEST_TIMEOUT, |g| !g.yield_gate_entered)
            .expect("gate");
        assert!(!timeout.timed_out(), "timed out waiting for a blocked yield");
    }

    pub fn release_yield(&self) {
        self.gate().release_yield = true;
        self.condition.notify_all();
    }

    pub fn record_invalidation(&self) {
        let _gate = self.gate();
        self.invalidations.fetch_add(1, Ordering::Relaxed);
        self.condition.notify_all();
    }

    pub fn wait_for_invalidations(&self, count: usize) {
        let gate = self.gate();
        let (_gate, timeout) = self
            .condition
            .wait_timeout_while(gate, TEST_TIMEOUT, |_| {
                self.invalidations.load(Ordering::Relaxed) < count
            })
            .expect("gate");
        assert!(!timeout.timed_out(), "timed out waiting for state invalidation");
    }

    pub fn events(&self) -> Vec<Event> {
        self.gate().events.clone()
    }

    pub fn advance_batches(&self) -> Vec<Vec<Token>> {
        self.gate().advance_batches.clone()
    }

    /// A new session's account while sessions share their state
    /// (`AccountFor`): its one region holds [`FAKE_STATE_ROW_BYTES`] per
    /// token of the context, and trimming unmaps what the rows no longer
    /// need, as a region does.
    pub fn new_account(&self) -> Option<Arc<gufo_mem::StateAccount>> {
        self.config.shared_full_sessions?;
        let account = Arc::new(gufo_mem::StateAccount::new(0));
        let shape =
            gufo_mem::RegionShape::new(FAKE_STATE_ROW_BYTES, self.config.max_context as usize);
        let weak = Arc::downgrade(&account);
        account.add_region(
            shape,
            1,
            Some(Arc::new(move |rows| {
                if let Some(account) = weak.upgrade() {
                    let keep = shape.page_bytes(rows);
                    let mapped = account.mapped_bytes();
                    if mapped > keep {
                        account.on_unmap(mapped - keep);
                    }
                }
            })),
        );
        self.accounts.lock().expect("accounts").push(account.clone());
        Some(account)
    }
}

/// What a checkpoint restores besides the adapter's rows.
#[derive(Debug, Clone, Default)]
pub struct FakeFrontier {
    pub label: Token,
    pub position: usize,
    pub decode_count: usize,
    pub frontier: Option<Token>,
}

/// The fake runner's fields in its slot.
pub struct FakeFields {
    pub frontier: FakeFrontier,
    pub stop_at_eos: bool,
    /// A layered pass between its groups.
    pub pass: Option<FakePass>,
    /// The session's shared-state account; kept across resets.
    pub account: Option<Arc<gufo_mem::StateAccount>>,
    /// The token delta of the selection [`FakeLora`] installed, which the
    /// sampled tokens show; `None` until one was installed. Kept across
    /// resets, as the executor keeps its selection (`installed_delta`).
    pub adapter_delta: Option<i32>,
}

impl Default for FakeFields {
    fn default() -> Self {
        Self {
            frontier: FakeFrontier::default(),
            stop_at_eos: true,
            pass: None,
            account: None,
            adapter_delta: None,
        }
    }
}

/// Maps the rows the state's position reached, as a model's write choke
/// point does: past what the shared budget allows it fails (`MapRows`).
fn map_rows(state: &FakeState) -> Result<()> {
    let Some(account) = &state.fields.account else {
        return Ok(());
    };
    let target = account.bytes_for(state.fields.frontier.position);
    let mapped = account.mapped_bytes();
    if target > mapped && !account.on_map(target - mapped) {
        return Err(Error::runtime("state memory exhausted"));
    }
    Ok(())
}

impl SlotFields for FakeFields {
    /// The request's `stop_at_eos` stays; executed work goes.
    fn reset(&mut self) {
        self.frontier = FakeFrontier::default();
        self.pass = None;
    }

    fn label(&self) -> Token {
        self.frontier.label
    }
}

pub type FakeState = ObservedSlot<FakeFields>;

/// A prompt context that may declare itself independent of the prompt's
/// tokenization ([`PromptContext::tokenization_independent`]), or carry a
/// movable image ([`PromptContext::realigned`]).
#[derive(Debug, Default)]
pub struct FakePromptContext {
    pub independent: bool,
    pub identity: Vec<u8>,
    /// A movable image at this position, or none (0).
    pub image: usize,
    pub prefixes: Vec<ContinuationInputPrefix>,
}

impl PromptContext for FakePromptContext {
    fn cache_identity(&self) -> &[u8] {
        &self.identity
    }

    fn cache_prefixes(&self) -> &[ContinuationInputPrefix] {
        &self.prefixes
    }

    fn tokenization_independent(&self) -> bool {
        self.independent
    }

    /// The image moves with the tokens after the seam.
    fn realigned(
        &self,
        _tokens: &[Token],
        _common: usize,
        seam: usize,
        aligned_seam: usize,
    ) -> Option<Self> {
        if self.image == 0 || self.image < seam {
            return None;
        }
        let image = self.image - seam + aligned_seam;
        Some(Self {
            independent: self.independent,
            identity: self.identity.clone(),
            image,
            prefixes: vec![ContinuationInputPrefix { token_count: image, identity: Vec::new() }],
        })
    }
}

/// A layered pass of the fake: its rows apply once every group has run.
pub struct FakePass {
    pub prompt_len: usize,
    pub rows: Vec<Token>,
    pub groups: usize,
    /// The group it stopped before.
    pub group: usize,
}

impl TextRunnerState for FakeState {
    fn invalidate(&mut self) {
        let _ = ObservedSlot::invalidate(self);
        self.fields.reset();
    }

    fn set_stop_at_eos(&mut self, stop_at_eos: bool) -> Result<()> {
        self.fields.stop_at_eos = stop_at_eos;
        Ok(())
    }

    fn state_account(&self) -> Option<Arc<gufo_mem::StateAccount>> {
        self.fields.account.clone()
    }
}

/// `ObservedAdapter`: counts the slots and the invalidations of executed
/// ones, and runs the snapshot callback as a capture reads private state.
struct ControlObserver(Arc<FakeControl>);

impl Observer for ControlObserver {
    fn slot_created(&self) {
        self.0.states_created.fetch_add(1, Ordering::Relaxed);
    }

    fn invalidated(&self, executed: bool) {
        // Assigning a cold slot also resets it; only discarded work counts.
        if executed {
            self.0.record_invalidation();
        }
    }

    fn private_captured(&self, label: Token) {
        if let Some(callback) = &self.0.config.snapshot_callback {
            callback();
        }
        if let Some(callback) = &self.0.config.labeled_snapshot_callback {
            callback(label);
        }
    }

    fn rows_copied_in(&self, first: Rows) {
        if first == 0
            && let Some(callback) = &self.0.config.restore_callback
        {
            callback();
        }
    }
}

#[derive(Clone)]
pub struct FakeSampler {
    /// The request's `logprobs`: selections then carry a fixed record.
    logprobs: Option<u32>,
    /// The request has a constraint and draws no random numbers.
    greedy_constrained: bool,
}

impl Sampler for FakeSampler {
    fn accept(&mut self, _token: Token) {}

    fn greedy_constrained(&self) -> bool {
        self.greedy_constrained
    }
}

pub struct FakeRunner {
    pub control: Arc<FakeControl>,
    frontiers: Frontiers<FakeFrontier>,
    lora: Option<FakeLora>,
}

impl FakeRunner {
    pub fn new(control: Arc<FakeControl>) -> Self {
        let lora = control.config.text_lora.then(|| FakeLora { control: control.clone() });
        Self { control, frontiers: Frontiers::default(), lora }
    }

    /// Counts a batch whose rows ran different selections (upstream's
    /// `AdapterRunner::AdvanceBatch` expectation).
    fn check_batch<'a>(&self, mut states: impl Iterator<Item = &'a FakeState>) {
        let Some(first) = states.next().map(|state| state.fields.adapter_delta) else {
            return;
        };
        if states.any(|state| state.fields.adapter_delta != first) {
            self.control.mixed_batches.fetch_add(1, Ordering::Relaxed);
        }
    }

    fn remember(&self, state: &FakeState) {
        self.frontiers.remember(state.recurrent_hash(), &state.fields.frontier);
    }

    fn recall(&self, state: &mut FakeState) {
        state.fields.frontier = self.frontiers.recall(state.recurrent_hash());
    }

    /// Logs a prefill pass and holds it at the prefill gate; the tokens it
    /// consumes.
    fn start_prefill(
        &self,
        state: &mut FakeState,
        prompt: &[Token],
        offset: usize,
        max_input_tokens: usize,
    ) -> Result<usize> {
        if offset != state.fields.frontier.position
            || prompt.is_empty()
            || state.fields.pass.is_some()
        {
            return Err(Error::logic("invalid scheduler fake prefill"));
        }
        let label = prompt[0];
        state.fields.frontier.label = label;
        let consumed =
            max_input_tokens.min(prompt.len() - offset).min(self.control.config.prefill_capacity);
        {
            let mut gate = self.control.gate();
            gate.events.push(Event { kind: EventKind::Prefill, label, count: consumed });
            if gate.block_prefill_label == Some(label) && !gate.prefill_gate_entered {
                gate.prefill_gate_entered = true;
                gate.prefill_gate_label = label;
                self.control.condition.notify_all();
                let (_gate, timeout) = self
                    .control
                    .condition
                    .wait_timeout_while(gate, TEST_TIMEOUT, |g| !g.release_prefill)
                    .expect("gate");
                if timeout.timed_out() {
                    return Err(Error::runtime("prefill gate timed out"));
                }
            }
        }
        if let Some(before_prefill) = &self.control.config.before_prefill {
            before_prefill(label);
        }
        Ok(consumed)
    }

    /// The rows of a prefill pass enter the state.
    fn apply_prefill(
        &self,
        state: &mut FakeState,
        prompt_len: usize,
        rows: &[Token],
    ) -> Result<TextPrefillStep> {
        state.append(rows)?;
        let frontier = &mut state.fields.frontier;
        frontier.position += rows.len();
        let ready = frontier.position == prompt_len;
        if ready {
            frontier.frontier = Some(adapted_token(frontier.label, state.fields.adapter_delta, 0));
        }
        map_rows(state)?;
        self.remember(state);
        Ok(TextPrefillStep { consumed_tokens: rows.len(), decode_ready: ready })
    }

    /// Stops a layered pass before its next group, or ends it.
    fn next_group(&self, state: &mut FakeState) -> Result<TextPrefillProgress> {
        let Some(pass) = state.fields.pass.as_ref() else {
            return Ok(TextPrefillProgress::Done(TextPrefillStep::default()));
        };
        if pass.group >= pass.groups {
            let pass = state.fields.pass.take().expect("pass");
            return self
                .apply_prefill(state, pass.prompt_len, &pass.rows)
                .map(TextPrefillProgress::Done);
        }
        let mut gate = self.control.gate();
        gate.events.push(Event {
            kind: EventKind::Yield,
            label: state.fields.frontier.label,
            count: pass.group,
        });
        if gate.block_yield_label == Some(state.fields.frontier.label) && !gate.yield_gate_entered {
            gate.yield_gate_entered = true;
            self.control.condition.notify_all();
            let _ =
                self.control.condition.wait_timeout_while(gate, TEST_TIMEOUT, |g| !g.release_yield);
        } else {
            drop(gate);
        }
        if let Some(before_yield) = &self.control.config.before_yield {
            before_yield();
        }
        self.control.yielding.store(true, Ordering::Relaxed);
        Ok(TextPrefillProgress::Paused)
    }
}

impl TextModelRunner for FakeRunner {
    type State = FakeState;
    type Sampler = FakeSampler;
    type PromptContext = FakePromptContext;

    fn descriptor(&self) -> TextRunnerDescriptor {
        let c = &self.control.config;
        TextRunnerDescriptor {
            model_id: "scheduler-fake".into(),
            state_abi: "scheduler-fake-v1".into(),
            max_context: c.max_context,
            capabilities: TextRunnerCapabilities {
                incremental_prefill: c.incremental_prefill,
                final_token_advance_required: c.final_token_advance_required,
                incremental_text_is_exact: c.incremental_text_is_exact,
                multi_token_decode: c.multi_token_decode,
                batched_multi_token_decode: c.batched_multi_token_decode,
                batched_multi_token_decode_max_width: 4,
                prefix_reuse: c.prefix_reuse && c.retains(),
                in_pass_checkpoint: false,
                constrained_multi_token_decode: c.constrained_multi_token_decode,
                ..TextRunnerCapabilities::default()
            },
        }
    }

    fn resource_claim(&self) -> TextRunnerResourceClaim {
        let c = &self.control.config;
        if let Some(full) = c.shared_full_sessions {
            let demand = c.max_context as usize * FAKE_STATE_ROW_BYTES;
            let session = demand + c.shared_fixed_bytes;
            return TextRunnerResourceClaim {
                resident_weights_bytes: Some(0),
                state_capacity_bytes: Some(c.shared_capacity_bytes.unwrap_or(full * session)),
                per_request_state_bytes: Some(session),
                temporary_scratch_bytes: Some(0),
                retained_snapshot_capacity_bytes: Some(1 << 25),
                retained_snapshot_ceiling_bytes: None,
                requires_device_runtime_lock: true,
                demand_mapped_state_bytes: Some(demand),
            };
        }
        TextRunnerResourceClaim {
            resident_weights_bytes: Some(0),
            state_capacity_bytes: Some(8 * 64),
            per_request_state_bytes: Some(64),
            temporary_scratch_bytes: Some(0),
            retained_snapshot_capacity_bytes: Some(1 << 25),
            retained_snapshot_ceiling_bytes: None,
            requires_device_runtime_lock: true,
            demand_mapped_state_bytes: None,
        }
    }

    fn supported_plans(&self) -> Vec<TextExecutionPlan> {
        let mut plans = vec![TextExecutionPlan::SERIAL];
        if self.control.config.supports_batched_advance {
            plans.push(TextExecutionPlan::batched(2));
            if self.control.config.max_batch_width >= 4 {
                plans.push(TextExecutionPlan::batched(4));
            }
        }
        plans
    }

    fn tokenize(&self, text: &str) -> Result<Vec<Token>> {
        Ok(vec![text.len() as Token])
    }

    fn render_and_tokenize(&self, _request: &ChatRequest) -> Result<Option<Vec<Token>>> {
        if !self.control.config.text_lora
            || self.control.render_failures.fetch_sub(1, Ordering::Relaxed) > 0
        {
            return Ok(None);
        }
        Ok(Some(vec![1]))
    }

    fn decode(&self, tokens: &[Token]) -> Result<Vec<u8>> {
        self.control.decode_calls.fetch_add(1, Ordering::Relaxed);
        Ok(tokens.iter().map(|t| t.to_string()).collect::<Vec<_>>().join(",").into_bytes())
    }

    fn create_cache_resources(
        &self,
        ledger: &ResourceLedger,
        _ram_bytes: usize,
    ) -> Result<ComponentCacheResources<FakeState>> {
        let control = self.control.clone();
        let adapter = ObservedAdapter::<FakeFields>::with_fields(
            FakeAdapter::new(64),
            Arc::new(ControlObserver(self.control.clone())),
            move || FakeFields { account: control.new_account(), ..FakeFields::default() },
        );
        Ok(make_fake_cache_resources(
            ledger,
            Arc::new(adapter),
            FakeCacheOptions {
                private_blocks: 512,
                row_backing_bytes: 1024,
                total_row_bytes: 1 << 24,
                restore_beside_decode: self.control.config.restore_beside_decode,
                ..FakeCacheOptions::default()
            },
        )?)
    }

    fn reconcile_state(&self, state: &mut FakeState, _position: usize) -> Result<()> {
        self.recall(state);
        Ok(())
    }

    fn create_sampler(&self, config: &SamplingConfig, _prompt: &[Token]) -> Result<FakeSampler> {
        Ok(FakeSampler {
            logprobs: config.logprobs,
            greedy_constrained: config.constraint.is_some() && !config.uses_random_sampling(),
        })
    }

    fn prepare_batch_execution(&self, _state: &mut FakeState) -> Result<()> {
        self.control.batch_preparations.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    fn scheduling_profile(&self) -> TextSchedulingProfile {
        self.control.config.scheduling.unwrap_or_else(|| {
            let unit = self.control.unit_tokens.load(Ordering::Relaxed);
            TextSchedulingProfile {
                pass_tokens: if unit == 0 { PREFILL_UNIT_TOKENS } else { unit },
                ..TextSchedulingProfile::default()
            }
        })
    }

    fn begin_prefill(
        &self,
        state: &mut FakeState,
        pass: TextPrefillPass<'_>,
    ) -> Result<TextPrefillProgress> {
        if self.control.config.scheduling.is_none() || pass.layer_groups <= 1 {
            return self
                .prefill(state, pass.prompt, pass.offset, pass.max_input_tokens)
                .map(TextPrefillProgress::Done);
        }
        let consumed =
            self.start_prefill(state, pass.prompt, pass.offset, pass.max_input_tokens)?;
        state.fields.pass = Some(FakePass {
            prompt_len: pass.prompt.len(),
            rows: pass.prompt[pass.offset..pass.offset + consumed].to_vec(),
            groups: pass.layer_groups,
            group: 1,
        });
        self.next_group(state)
    }

    fn resume_prefill(&self, state: &mut FakeState) -> Result<TextPrefillProgress> {
        self.control.yielding.store(false, Ordering::Relaxed);
        let label = state.fields.frontier.label;
        let pass = state
            .fields
            .pass
            .as_mut()
            .ok_or_else(|| Error::logic("scheduler fake has no paused pass"))?;
        self.control.gate().events.push(Event {
            kind: EventKind::Resume,
            label,
            count: pass.group,
        });
        pass.group += 1;
        self.next_group(state)
    }

    fn prefill(
        &self,
        state: &mut FakeState,
        prompt: &[Token],
        offset: usize,
        max_input_tokens: usize,
    ) -> Result<TextPrefillStep> {
        let consumed = self.start_prefill(state, prompt, offset, max_input_tokens)?;
        self.apply_prefill(state, prompt.len(), &prompt[offset..offset + consumed])
    }

    fn select_next(
        &self,
        state: &mut FakeState,
        sampler: &mut FakeSampler,
    ) -> Result<TextDecodeSelection> {
        let fake = &state.fields.frontier;
        let frontier =
            fake.frontier.ok_or_else(|| Error::logic("scheduler fake has no frontier"))?;
        let logprobs = sampler.logprobs.map(|_| TokenLogprobs {
            selected: TokenLogprob { token: frontier, logprob: -0.25 },
            top: Vec::new(),
        });
        let config = &self.control.config;
        let stop = config.stop_after.is_some_and(|count| fake.decode_count >= count);
        if stop
            || (state.fields.stop_at_eos
                && config.eos_after.is_some_and(|count| fake.decode_count >= count))
        {
            return Ok(TextDecodeSelection {
                stop: true,
                token: 0,
                piece: Vec::new(),
                logprobs: logprobs.filter(|_| stop),
            });
        }
        let pieces = &self.control.config.output_pieces;
        if !pieces.is_empty() {
            let index = (frontier - fake.label * 100) as usize;
            return Ok(match pieces.get(index) {
                Some(piece) => TextDecodeSelection {
                    stop: false,
                    token: frontier,
                    piece: piece.as_bytes().to_vec(),
                    logprobs,
                },
                None => {
                    TextDecodeSelection { stop: true, token: 0, piece: Vec::new(), logprobs: None }
                }
            });
        }
        Ok(TextDecodeSelection {
            stop: false,
            token: frontier,
            piece: frontier.to_string().into_bytes(),
            logprobs,
        })
    }

    fn set_prompt_context(
        &self,
        _state: &mut FakeState,
        context: Option<&Arc<FakePromptContext>>,
    ) -> Result<()> {
        if context.is_some() && !self.control.config.accepts_prompt_context {
            return Err(Error::invalid("model does not support this prompt context"));
        }
        Ok(())
    }

    fn held_text(&self, state: &FakeState, unadvanced: Option<Token>) -> Result<Vec<u8>> {
        let config = &self.control.config;
        if config.throw_held_text_label == Some(state.fields.frontier.label) {
            return Err(Error::runtime("injected held text failure"));
        }
        if config.held_text.is_empty() {
            return Ok(Vec::new());
        }
        let mut held = config.held_text.as_bytes().to_vec();
        if unadvanced.is_some() {
            held.push(b'*');
        }
        Ok(held)
    }

    fn preview_first_token(
        &self,
        state: &mut FakeState,
        sampler: &mut FakeSampler,
    ) -> Result<Option<TextDecodeSelection>> {
        if !self.control.config.preview_first_token {
            return Ok(None);
        }
        self.control.config.previews.fetch_add(1, Ordering::Relaxed);
        self.select_next(state, sampler).map(Some)
    }

    fn idle(&self) {
        {
            let _gate = self.control.gate();
            self.control.idle_calls.fetch_add(1, Ordering::Relaxed);
        }
        self.control.condition.notify_all();
    }

    fn poll_device(&self) -> DeviceStatus {
        {
            let _gate = self.control.gate();
            self.control.device_probes.fetch_add(1, Ordering::Relaxed);
        }
        self.control.condition.notify_all();
        if self.control.device_lost.load(Ordering::Relaxed) {
            DeviceStatus::Lost
        } else if self.control.device_pending.load(Ordering::Relaxed) {
            DeviceStatus::Pending
        } else {
            DeviceStatus::Usable
        }
    }

    fn advance(&self, state: &mut FakeState, token: Token) -> Result<()> {
        let started = Instant::now();
        let label = state.fields.frontier.label;
        if state.fields.frontier.frontier != Some(token) {
            return Err(Error::logic("scheduler fake frontier mismatch"));
        }
        if self.control.yielding.load(Ordering::Relaxed) {
            std::thread::sleep(self.control.config.yield_advance_delay);
        }
        let delay = self.control.advance_delay_us.load(Ordering::Relaxed);
        if delay != 0 {
            std::thread::sleep(Duration::from_micros(delay));
        }
        {
            let mut gate = self.control.gate();
            if gate.block_advance_label == Some(label)
                && state.fields.frontier.decode_count == gate.block_advance_at
                && !gate.advance_gate_entered
            {
                gate.advance_gate_entered = true;
                gate.advance_gate_label = label;
                self.control.condition.notify_all();
                let (released, timeout) = self
                    .control
                    .condition
                    .wait_timeout_while(gate, TEST_TIMEOUT, |g| !g.release_advance)
                    .expect("gate");
                gate = released;
                if timeout.timed_out() {
                    return Err(Error::runtime("advance gate timed out"));
                }
            }
            if gate.throw_advance_label == Some(label) {
                return Err(Error::runtime("injected scheduler runner failure"));
            }
            if gate.panic_advance_label == Some(label) {
                // Released first: the gate stays usable after the panic.
                drop(gate);
                panic!("injected scheduler runner panic");
            }
            gate.events.push(Event { kind: EventKind::Advance, label, count: 1 });
        }
        state.append(&[token])?;
        let delta = state.fields.adapter_delta;
        let frontier = &mut state.fields.frontier;
        frontier.position += 1;
        frontier.decode_count += 1;
        // An installed selection keeps shifting the label's tokens.
        frontier.frontier = Some(match delta {
            Some(_) => adapted_token(frontier.label, delta, frontier.decode_count),
            None => token + 1,
        });
        map_rows(state)?;
        self.remember(state);
        if label == 1 {
            self.control
                .first_request_advance_ns
                .fetch_add(started.elapsed().as_nanos() as i64, Ordering::Relaxed);
        }
        Ok(())
    }

    fn decode_step(
        &self,
        state: &mut FakeState,
        max_tokens: usize,
        sampler: &mut FakeSampler,
    ) -> Result<TextDecodeStep> {
        let config = &self.control.config;
        if !config.multi_token_decode && !config.constrained_multi_token_decode {
            return default_decode_step(self, state, max_tokens, sampler);
        }
        if state.fields.frontier.frontier.is_none() {
            return Err(Error::logic("scheduler fake has no multi-token frontier"));
        }
        if !config.multi_token_decode && !sampler.greedy_constrained {
            return Err(Error::logic("host sent an unconstrained request to DecodeStep"));
        }
        let count = max_tokens.min(3);
        let mut step = TextDecodeStep::default();
        for _ in 0..count {
            let selection = self.select_next(state, sampler)?;
            if selection.stop {
                step.stop = true;
                step.terminal_logprobs = selection.logprobs;
                break;
            }
            self.advance(state, selection.token)?;
            step.selections.push(selection);
        }
        step.draft_rounds = 1;
        step.draft_tokens = count + 1;
        step.draft_accepted_tokens = count;
        Ok(step)
    }

    fn decode_batch(
        &self,
        decodes: &mut [TextRunnerDecode<'_, FakeState, FakeSampler>],
    ) -> Result<Vec<Result<TextDecodeStep>>> {
        let width = self.control.config.actual_batch_width.min(decodes.len());
        self.check_batch(decodes.iter().map(|decode| &*decode.state));
        let mut steps = default_decode_batch(self, decodes);
        for step in steps.iter_mut().flatten() {
            step.execution_plan = if width > 1 {
                TextExecutionPlan::batched(width)
            } else {
                TextExecutionPlan::SERIAL
            };
        }
        Ok(steps)
    }

    fn advance_batch(
        &self,
        advances: &mut [TextRunnerAdvance<'_, FakeState>],
    ) -> Result<Vec<Result<()>>> {
        let labels = advances.iter().map(|a| a.state.fields.frontier.label).collect();
        self.check_batch(advances.iter().map(|advance| &*advance.state));
        self.control.gate().advance_batches.push(labels);
        Ok(default_advance_batch(self, advances))
    }

    fn checkpoint_position(&self, state: &FakeState) -> Result<usize> {
        Ok(state.fields.frontier.position)
    }

    fn text_lora(&self) -> Option<&dyn TextLoraCapability<FakeState>> {
        self.lora.as_ref().map(|lora| lora as &dyn TextLoraCapability<FakeState>)
    }
}

/// The `index`th token `label` samples under an installed selection's
/// `delta`.
fn adapted_token(label: Token, delta: Option<i32>, index: usize) -> Token {
    (label * 100 + index as Token).wrapping_add_signed(delta.unwrap_or(0))
}

/// A registered fake adapter (`AdapterRunner::Handle`): the token delta one
/// unit of its first multiplier adds.
pub struct FakeLoraHandle {
    pub delta: i32,
}

impl TextLoraHandle for FakeLoraHandle {
    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// The fake text adapter capability (upstream's `AdapterRunner`): "a" and
/// "b" are LoRA files of alpha 4 and ranks 2, 4 and 16 whose handles add
/// 10 and 20; "max" and "over" have one pair at the largest rank and one
/// above it. Steering "s" adds 100; "wrong-kind" and "with-ranks" return
/// registrations the registry must refuse. Installing a selection makes its
/// delta, each handle's times its first multiplier (a steering term's
/// scale), visible in the sampled tokens.
pub struct FakeLora {
    control: Arc<FakeControl>,
}

impl TextLoraCapability<FakeState> for FakeLora {
    fn register(&self, path: &str) -> Result<TextLoraRegistration> {
        let registration =
            |delta, fingerprint: char, prefix: &str, alpha, ranks| TextLoraRegistration {
                handle: Arc::new(FakeLoraHandle { delta }),
                fingerprint: fingerprint.to_string().repeat(64),
                task_name: path.to_owned(),
                prompt_prefix: prefix.to_owned(),
                alpha,
                ranks,
                kind: TextAdapterKind::Lora,
                warnings: Vec::new(),
            };
        match path {
            "max" | "over" => Ok(registration(
                0,
                'c',
                "",
                0.0,
                vec![TEXT_LORA_MAX_RANK + u32::from(path == "over")],
            )),
            "a" => Ok(registration(10, 'a', "prefix", 4.0, vec![2, 4, 16])),
            "b" => Ok(registration(20, 'b', "prefix", 4.0, vec![2, 4, 16])),
            _ => Err(Error::invalid("unrecognized fake adapter")),
        }
    }

    fn register_steering(&self, path: &str, kind: TextAdapterKind) -> Result<TextLoraRegistration> {
        if !matches!(path, "s" | "wrong-kind" | "with-ranks") {
            return Err(Error::invalid("unrecognized fake steering vector"));
        }
        let kind = match (path, kind) {
            ("wrong-kind", TextAdapterKind::SteeringAddition) => TextAdapterKind::SteeringAblation,
            ("wrong-kind", _) => TextAdapterKind::SteeringAddition,
            _ => kind,
        };
        Ok(TextLoraRegistration {
            handle: Arc::new(FakeLoraHandle { delta: 100 }),
            fingerprint: "c".repeat(64),
            task_name: String::new(),
            prompt_prefix: String::new(),
            alpha: 0.0,
            ranks: if path == "with-ranks" { vec![4] } else { Vec::new() },
            kind,
            warnings: vec!["fake hint".into()],
        })
    }

    fn install(
        &self,
        state: &mut FakeState,
        selection: Option<Arc<TextLoraSelection>>,
    ) -> Result<()> {
        let mut delta = 0;
        for term in selection.iter().flat_map(|terms| terms.iter()) {
            let handle = term
                .handle
                .as_any()
                .downcast_ref::<FakeLoraHandle>()
                .ok_or_else(|| Error::logic("foreign text adapter handle"))?;
            let multiplier = term.multipliers.first().copied().unwrap_or(term.scale);
            delta += (handle.delta as f32 * multiplier) as i32;
        }
        state.fields.adapter_delta = Some(delta);
        self.control.lora_installs.lock().expect("installs").push(delta);
        Ok(())
    }

    fn finalize_registration(&self, sessions: usize) -> Result<()> {
        self.control.lora_finalized.lock().expect("finalized").push(sessions);
        Ok(())
    }
}

pub type Scheduler = TextGenerationScheduler<FakeRunner>;

/// A scheduler over a fake runner; a non-zero `unit_tokens` shrinks the
/// scheduler's prompt unit and the default profile's pass with it.
pub fn try_make_scheduler(
    control: &Arc<FakeControl>,
    capacity: usize,
    unit_tokens: usize,
    mut scheduler_policy: TextSchedulerPolicy,
) -> Result<Scheduler> {
    if unit_tokens != 0 {
        scheduler_policy.prefill_unit_tokens = unit_tokens;
        control.unit_tokens.store(unit_tokens, Ordering::Relaxed);
    }
    let runner = Arc::new(FakeRunner::new(control.clone()));
    let pool = Arc::new(TextRunnerPool::new(runner, capacity, None).expect("pool"));
    // A host with room, without reading /proc on every submission: the
    // tests' timing does not depend on the machine's memory.
    pool.set_host_sampler(Arc::new(|| gufo_core::text::HostMemorySample {
        available: 64 << 30,
        ..gufo_core::text::HostMemorySample::default()
    }));
    TextGenerationScheduler::new(pool, scheduler_policy)
}

pub fn make_scheduler(
    control: &Arc<FakeControl>,
    capacity: usize,
    unit_tokens: usize,
    scheduler_policy: TextSchedulerPolicy,
) -> Scheduler {
    try_make_scheduler(control, capacity, unit_tokens, scheduler_policy).expect("scheduler")
}

pub fn scheduler(control: &Arc<FakeControl>, capacity: usize) -> Scheduler {
    make_scheduler(control, capacity, 0, TextSchedulerPolicy::default())
}

/// A scheduler whose prompt unit is `unit` tokens.
pub fn chunked(control: &Arc<FakeControl>, capacity: usize, unit: usize) -> Scheduler {
    make_scheduler(control, capacity, unit, TextSchedulerPolicy::default())
}

pub fn submit(scheduler: &Scheduler, prompt: &[Token], max_tokens: usize) -> SchedulerRequest {
    scheduler.submit_simple(prompt.to_vec(), max_tokens, 0.0).expect("submit")
}

pub fn submit_streaming(
    scheduler: &Scheduler,
    prompt: &[Token],
    max_tokens: usize,
) -> SchedulerRequest {
    scheduler
        .submit(
            prompt.to_vec(),
            max_tokens,
            &SamplingConfig::default(),
            None,
            true,
            RequestMetadata::default(),
        )
        .expect("submit")
}

pub fn submit_for(
    scheduler: &Scheduler,
    prompt: &[Token],
    max_tokens: usize,
    client: &str,
) -> Result<SchedulerRequest> {
    scheduler.submit(
        prompt.to_vec(),
        max_tokens,
        &SamplingConfig::default(),
        None,
        false,
        RequestMetadata { client_id: client.into(), ..RequestMetadata::default() },
    )
}

pub fn wait(request: &mut SchedulerRequest) -> GenerationResult {
    request.wait(None).expect("wait")
}

pub fn event_index(events: &[Event], kind: EventKind, label: Token, occurrence: usize) -> usize {
    events
        .iter()
        .enumerate()
        .filter(|(_, e)| e.kind == kind && e.label == label)
        .nth(occurrence)
        .map_or(events.len(), |(i, _)| i)
}

pub fn expected_tokens(label: Token, count: usize) -> Vec<Token> {
    (0..count as Token).map(|i| label * 100 + i).collect()
}

pub fn generation_code(error: &Error) -> Option<GenerationErrorCode> {
    error.generation_code()
}

/// `shared` prompt tokens common to every caller, then `tail` distinct ones.
pub fn shared_prompt(shared: usize, tail_start: Token, tail: usize) -> Vec<Token> {
    std::iter::once(1)
        .chain((1..shared as Token).map(|index| 1000 + index))
        .chain((0..tail as Token).map(|index| tail_start + index))
        .collect()
}

pub fn shared_prefix_control(snapshots: bool) -> Arc<FakeControl> {
    FakeControl::with_gate(
        Config {
            max_context: 4096,
            prefill_capacity: 256,
            snapshot_callback: snapshots.then(|| Arc::new(|| {}) as Arc<dyn Fn() + Send + Sync>),
            ..Config::default()
        },
        |gate| gate.block_prefill_label = Some(1),
    )
}
