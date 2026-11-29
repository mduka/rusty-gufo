//! The Qwen3.8 serving runner, a port of `QwenTextRunner` and
//! `QwenTextRunnerState` (`src/cli/serve/inference_backend.cpp`) for dense
//! Qwen, with the 27B's vision sidecar, autoregressive or with DFlash2
//! speculation.
//!
//! Target sessions live on the model's stream, draft sessions and the shared
//! draft scratch on a draft stream, so a proposal overlaps the target's
//! replay; one operation runs at a time under the model lock. The component
//! cache's adapter (`continuation.rs`) creates the states and moves their
//! components.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use gufo_core::gguf::Gguf;
use gufo_core::gguf_identity;
use gufo_core::json_constraint::{ConstraintVocabulary, ToolFormat};
use gufo_core::qwen_tokenizer::{QwenTokenizer, StopTokens};
use gufo_core::sampling::{SamplerState, SamplingConfig, TokenLogprobs, collect_logprobs};
use gufo_core::text::{
    self, ChatRequest, Error, InitialOutputState, ReasoningTags, Result, TextDecodeSelection,
    TextDecodeStep, TextExecutionPlan, TextExecutionPlanKind, TextModelRunner, TextPrefillPass,
    TextPrefillProgress, TextPrefillStep, TextPreparedPrompt, TextRunnerAdvance,
    TextRunnerCapabilities, TextRunnerDecode, TextRunnerDescriptor, TextRunnerMeasuredResources,
    TextRunnerResourceClaim, TextSchedulingProfile, Token, default_decode_batch,
    default_decode_step,
};
use gufo_hip::{DeviceProbe, DeviceProbeStatus, Stream};

use crate::config::ModelConfig;
use crate::continuation::{self, ComponentSlot, Frontier, FrontierRef, QwenAdapter};
use crate::dflash::draft::{DraftConfig, DraftContext, MAX_PENDING_ROWS};
use crate::dflash::executor::{DraftScratch, DraftSession};
use crate::dflash::model::DFlashModel;
use crate::dflash::policy::DraftPolicy;
use crate::engine::{
    MAX_WIDE_VERIFY_ROWS, Model, PromptError, PromptPass, PromptProgress, SSM_REPLAY_CAPACITY,
    Session, ssm_replay_bytes, yield_layers,
};
use crate::prefill_groups::{PREFILL_UNIT_TOKENS, PrefillPassTime, prefill_yield_layers};
use crate::verifier::{SpecExec, StepRequest, StepResult, Verifier};
use gufo_qwen::chat_template::{
    ChatTemplate, OFFICIAL_TEMPLATE_SHA256, render_and_tokenize, render_request, request_options,
    request_tools,
};
use gufo_qwen::vision::{Encoder, ImageCache, ImageContext, count_request_tokens, prepare_request};

/// `QwenStateAbi` for the production policy (FP16 KV, FP32 recurrent state).
const STATE_ABI: &str = "qwen-gfx1151-state-v2-fp16-kv";
const DFLASH_STATE_ABI: &str = "qwen-gfx1151-dflash-state-v3-fp16-kv";
/// The serving `SpeculativeOptions` the identity records.
const ROLLING_WINDOW: u32 = 16;
const TARGET_ACCEPTANCE: f32 = 0.70;
/// From this context decode attention splits (`kSplitKDecodeAttentionMinContext`)
/// into at most this many parts (`kSplitKDecodeAttentionMaxSplits`).
const SPLIT_K_MIN_CONTEXT: u32 = 128;
const SPLIT_K_MAX_SPLITS: u32 = 32;

fn engine(message: String) -> Error {
    Error::runtime(message)
}

/// The serving view of a device probe.
fn device_status(status: DeviceProbeStatus) -> text::DeviceStatus {
    match status {
        DeviceProbeStatus::Usable => text::DeviceStatus::Usable,
        DeviceProbeStatus::Pending => text::DeviceStatus::Pending,
        DeviceProbeStatus::Lost => text::DeviceStatus::Lost,
    }
}

/// `ForwardToken`'s check at the end of the context.
const TOKEN_BEYOND_CONTEXT: &str = "token position exceeds the GPU context length";
/// `ForwardVerificationBatch`'s check at the end of the context.
const VERIFICATION_BEYOND_CONTEXT: &str = "Qwen verification exceeds a session context";

/// `QwenCompatibilityIdentity`: what a persisted component checkpoint
/// depends on, byte for byte as the C++ runner writes it (the state ABI's
/// `-component-v2` suffix and the `qwen-component-v2` payload layout).
fn compatibility_identity(
    artifact_fingerprint: &str,
    max_context: u32,
    draft: Option<(&str, &DFlashOptions)>,
) -> Vec<u8> {
    let state_abi = if draft.is_some() {
        DFLASH_STATE_ABI
    } else {
        STATE_ABI
    };
    let state_abi = format!("{state_abi}-component-v2");
    let payload_layout = "qwen-component-v2";
    let mut identity = format!(
        "schema=gufo-text-continuation-v2\n\
         model_kind=qwen3.8\n\
         artifact_id={}:{artifact_fingerprint}\n\
         tokenizer=embedded-in-artifact\n\
         chat_template=qwen38-reasoning-compiled-v3\n\
         chat_template_reference_sha256={OFFICIAL_TEMPLATE_SHA256}\n\
         state_abi={state_abi}\n\
         payload_layout={payload_layout}\n\
         checkpoint_frontier=complete-prefix-v1\n\
         numerics=qwen-bf16-fp32-prefill-v1\n\
         rmsnorm=fused-square-sum-v1\n\
         prefill_attention=visible-causal-tail-v1\n\
         attention_split_min_context={SPLIT_K_MIN_CONTEXT}\n\
         attention_split_count={SPLIT_K_MAX_SPLITS}\n\
         kv_storage=fp16\n\
         recurrent_storage=fp32\n\
         context_tokens={max_context}\n\
         position_policy=absolute-v1\n\
         rope_window_policy=qwen-gguf-config-v1\n\
         adapters=none\n",
        gguf_identity::SCHEME
    );
    if let Some((fingerprint, options)) = draft {
        let policy = match options.policy {
            DraftPolicy::Fixed => "fixed",
            DraftPolicy::Adaptive => "adaptive",
        };
        identity.push_str(&format!(
            "draft_backend=dflash2-gfx1151-v1\n\
             draft_artifact_id={}:{fingerprint}\n\
             draft_state_layout=dflash-window-kv-and-frontier-v4\n\
             draft_policy={policy}-v3\n\
             draft_max_tokens={}\n\
             draft_min_tokens={}\n\
             draft_initial_tokens={}\n\
             draft_rolling_window={ROLLING_WINDOW}\n\
             draft_target_acceptance={}\n\
             draft_adaptive=false\n\
             draft_batched_verification=true\n\
             draft_target_verification=decode-equivalent-v1\n",
            gguf_identity::SCHEME,
            options.max_draft_tokens,
            options.min_draft_tokens,
            options.max_draft_tokens,
            max_digits10(TARGET_ACCEPTANCE),
        ));
    }
    identity.into_bytes()
}

/// `QwenProcessIdentity`: component checkpoints of a server without a disk
/// cache, valid in this process only.
fn process_identity(runner: u64, speculative: bool, max_context: u32) -> Vec<u8> {
    format!(
        "schema=gufo-process-qwen-component-v2\nmodel_instance={runner}\n\
         draft_instance={}\ncontext_tokens={max_context}\n",
        if speculative { runner } else { 0 }
    )
    .into_bytes()
}

/// `value` as `std::ostream` prints it at `max_digits10` (nine significant
/// digits, `%g` style).
fn max_digits10(value: f32) -> String {
    let value = f64::from(value);
    if value == 0.0 {
        return "0".into();
    }
    let exponent = value.abs().log10().floor() as i32;
    if (-5..9).contains(&exponent) {
        let decimals = (8 - exponent).max(0) as usize;
        let text = format!("{value:.decimals$}");
        let text = if text.contains('.') {
            text.trim_end_matches('0').trim_end_matches('.')
        } else {
            &text
        };
        return text.to_string();
    }
    let text = format!("{value:.8e}");
    let (mantissa, exponent) = text.split_once('e').unwrap_or((&text, "0"));
    let mantissa = mantissa.trim_end_matches('0').trim_end_matches('.');
    let exponent: i32 = exponent.parse().unwrap_or(0);
    format!(
        "{mantissa}e{}{:02}",
        if exponent < 0 { '-' } else { '+' },
        exponent.abs()
    )
}

pub struct RunnerOptions {
    pub model_path: PathBuf,
    pub max_context: u32,
    /// A disk cache: the component identity fingerprints the artifacts.
    pub persistence: bool,
    pub dflash: Option<DFlashOptions>,
    /// `--sessions`: DFlash2 wide copies narrow until this many sessions fit.
    pub sessions: usize,
    /// `--mmproj`: the vision sidecar of the 27B; without it the canonical
    /// one next to the model serves images when present.
    pub vision_model_path: Option<PathBuf>,
}

/// DFlash2 speculation (`TextSpeculativeConfig`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DFlashOptions {
    pub model_path: PathBuf,
    pub max_draft_tokens: u32,
    pub min_draft_tokens: u32,
    pub policy: DraftPolicy,
}

/// Whether the dense Qwen runner takes the model at `path`: a `qwen35`
/// artifact of a shape and formats the Rust kernels carry, with a pinned
/// template.
pub fn supports(path: &Path) -> bool {
    let Ok(file) = gufo_hip::MappedFile::open(path) else {
        return false;
    };
    let Ok(gguf) = Gguf::parse(file.bytes()) else {
        return false;
    };
    let architecture = gguf.string("general.architecture");
    let Ok(config) = ModelConfig::from_gguf(&gguf) else {
        return false;
    };
    architecture == Some(b"qwen35")
        && crate::engine::shape_supported(&config).is_ok()
        && crate::weights::formats_supported(&gguf, config.num_layers)
        && ChatTemplate::validate_gguf(&gguf, crate::config::is_qwen38_artifact(&gguf)).is_ok()
}

static NEXT_RUNNER: AtomicU64 = AtomicU64::new(1);

/// What runs under the model lock: the target and the shared draft.
pub(crate) struct Exec {
    pub(crate) model: Model,
    pub(crate) draft: Option<DraftExec>,
}

/// Beside decoders, prompts keep the 4,096-row pass and split it into layer
/// groups: one pass of the 27B takes about 6.5 s, a decode step about 82 ms.
const MAX_PREFILL_LAYER_GROUPS: usize = 16;
/// Cache boundaries one prefill step captures in place
/// (`kMaxInPassCheckpoints`): within a 4,096-row pass, its grid checkpoints
/// and both prompt targets.
const MAX_IN_PASS_CHECKPOINTS: usize = 4;

/// A prefill step that captures prompt checkpoints in place
/// (`PrefillThrough`, #1224): it runs the passes that separate steps ending
/// at each boundary would run, so every capture and output keeps their
/// arithmetic, and the host's layer groups span the passes. Between two
/// passes the state is the frontier at a boundary, which the cache captures
/// ([`TextPrefillProgress::Boundary`]); it then takes no call but
/// `resume_prefill` and `invalidate`.
struct InPassStep {
    /// The step's prompt tokens, from `offset` to its end.
    tokens: Vec<u32>,
    offset: usize,
    /// Where each pass ends: the boundaries, then the step's end.
    ends: Vec<usize>,
    /// The step's end is the prompt's, so its last pass is decode-ready.
    completes: bool,
    /// The layers each pass yields before.
    yields: Vec<Vec<u32>>,
    /// The pass running, or the one whose boundary the cache reads.
    pass: usize,
    /// The cache reads the frontier the pass left (`at_boundary`).
    at_boundary: bool,
}

impl InPassStep {
    /// Where pass `pass` starts.
    fn start(&self, pass: usize) -> usize {
        match pass.checked_sub(1) {
            Some(previous) => self.ends[previous],
            None => self.offset,
        }
    }
}

/// A prefill step stopped between two layer groups (#1079), with the work
/// that finishes it after the pass and the entry a cancellation returns
/// to. Its session holds the step's prefill pin while it waits.
struct PausedPrefill {
    pass: PromptPass,
    end: PassEnd,
    entry: PrefillEntry,
}

/// Where a prefill step started (the C++ runner's `PrefillScope` with the
/// adapter's `prefill_position`): what a step the request's cancellation
/// cuts short returns to. The session keeps the recurrent state pinned
/// ([`Model::pin_prefill`]); position, logits flag, frontier, frontier
/// logits and sequence change only once the pass has ended, so of the host
/// state only the pending tokens need a copy, which a mismatched first
/// token clears before the pass. A fixed array, as C++'s: no allocation per
/// step.
struct PrefillEntry {
    pending: [u32; MAX_RESUME_TOKENS],
    pending_len: usize,
    position: usize,
}

impl PrefillEntry {
    fn new(state: &QwenState) -> Result<Self> {
        let mut pending = [0; MAX_RESUME_TOKENS];
        pending
            .get_mut(..state.resume_tokens.len())
            .ok_or_else(|| Error::logic("Qwen state has too many pending tokens"))?
            .copy_from_slice(&state.resume_tokens);
        Ok(Self {
            pending,
            pending_len: state.resume_tokens.len(),
            position: state.position,
        })
    }
}

/// What finishes a prefill step once its pass ends.
enum PassEnd {
    /// Autoregressive: the frontier after `consumed` tokens from `offset`.
    Autoregressive {
        offset: usize,
        consumed: usize,
        decode_ready: bool,
    },
    /// DFlash's first pass: the draft primes on the pass's tokens
    /// (`Prime`).
    Prime { decode_ready: bool },
    /// DFlash behind a retained prefix (`ExtendPrompt`).
    Extend { position: u32, decode_ready: bool },
}

/// The draft scratch and the stream it and every draft session live on,
/// apart from the target's: a proposal overlaps the target's replay.
pub(crate) struct DraftExec {
    pub(crate) stream: Stream,
    pub(crate) scratch: DraftScratch,
}

/// Tokens a frontier keeps pending for resumption (`kQwenMaxResumeTokens`).
const MAX_RESUME_TOKENS: usize = 9;
// A step that keeps more rows than an ordinary verification (a wide copy)
// leaves the draft caught up and cannot rewind (`FinishSpeculativeDecode`).
const _: () = assert!(MAX_RESUME_TOKENS == MAX_PENDING_ROWS + 1);

/// Extra device bytes of a session whose wide copies verify up to `rows`
/// rows: its SSM replay ring grows from [`SSM_REPLAY_CAPACITY`] slots to
/// `rows.next_power_of_two()` (`QwenGpuArena::EnsureSsmReplayCapacity`).
fn wide_copy_bytes(config: &ModelConfig, rows: u32) -> usize {
    let ring = (rows as usize).next_power_of_two();
    if ring <= SSM_REPLAY_CAPACITY {
        return 0;
    }
    ssm_replay_bytes(config, ring) - ssm_replay_bytes(config, SSM_REPLAY_CAPACITY)
}

/// The widest copy the configured sessions fit (`LimitCopyRows` in
/// `CreateQwenTextRunner`): from [`MAX_WIDE_VERIFY_ROWS`] it halves while
/// `sessions` states of `state_bytes` and `scratch_bytes`, the larger ring
/// added, exceed the free device memory, down to an ordinary verification's
/// rows. Without a free figure the width stays.
fn copy_rows_for(
    config: &ModelConfig,
    sessions: usize,
    state_bytes: usize,
    scratch_bytes: usize,
    demand_bytes: usize,
    free: Option<usize>,
) -> u32 {
    let widest = MAX_WIDE_VERIFY_ROWS as u32;
    let Some(free) = free else {
        return widest;
    };
    let fit = |rows: u32| {
        gufo_mem::fit_sessions(
            sessions,
            state_bytes + scratch_bytes + wide_copy_bytes(config, rows),
            demand_bytes,
            free,
        )
        .kind
    };
    let mut rows = widest;
    while rows as usize > SSM_REPLAY_CAPACITY && fit(rows) != gufo_mem::FitKind::Fits {
        rows /= 2;
    }
    // When no width fits every session at full context, the sessions share
    // their K/V (`fit_sessions`): keep the widest width that allows it.
    if fit(rows) != gufo_mem::FitKind::Fits {
        rows = widest;
        while rows as usize > SSM_REPLAY_CAPACITY && fit(rows) == gufo_mem::FitKind::Refused {
            rows /= 2;
        }
    }
    rows
}

/// The draft side of a DFlash2 runner. The model is immutable after load,
/// so captures read it without the lock.
pub(crate) struct DFlash {
    pub(crate) model: DFlashModel,
    pub(crate) config: DraftConfig,
    min_draft_tokens: u32,
    max_draft_tokens: u32,
    history_capacity: u32,
    /// Rows a lookup copy of a request decoding alone may verify
    /// (`copy_rows_`, [`DraftConfig::max_copy_rows`]); the ring it needs is
    /// part of the resource claim.
    pub(crate) copy_rows: u32,
}

impl DFlash {
    /// Per-session scratch beyond the state: the draft table
    /// (`DraftTableBytes`) and the wider replay ring of wide copies
    /// (`ResourceClaim`).
    fn scratch_bytes(&self, config: &ModelConfig) -> usize {
        DraftSession::table_bytes(&self.model) + wide_copy_bytes(config, self.copy_rows)
    }
}

pub struct QwenRunner {
    /// Shared with the component cache's adapter, which creates states and
    /// copies their components.
    exec: Arc<Mutex<Exec>>,
    dflash: Option<Arc<DFlash>>,
    /// The model identity of component checkpoints: the persistent
    /// compatibility identity with a disk cache, else a process identity.
    component_identity: Vec<u8>,
    config: ModelConfig,
    tokenizer: QwenTokenizer,
    max_context: u32,
    max_prompt_batch: usize,
    state_bytes: usize,
    /// The part of `state_bytes` in demand-mapped K/V regions; zero without
    /// demand mapping.
    demand_mapped_bytes: usize,
    /// The 27B's vision encoder; hashes the sidecar for image prompts on
    /// HTTP threads.
    vision: Option<Arc<Encoder>>,
    /// Decoded and resized images of earlier requests.
    image_cache: ImageCache,
    /// Tells a lost GPU context from an ordinary failure.
    device_probe: DeviceProbe,
}

/// A request's sequence state and its frontier (`QwenTextRunnerState`).
pub struct QwenState {
    session: Session,
    position: usize,
    frontier: Option<u32>,
    frontier_logits: Vec<f32>,
    frontier_published: bool,
    resume_tokens: Vec<u32>,
    /// `Invalidate` resets the device state before the next use.
    reset_pending: bool,
    state_bytes: usize,
    /// The draft table's bytes of a speculative state.
    table_bytes: usize,
    verifier: Option<Verifier>,
    /// The speculative sequence; its last token anchors a proposal.
    sequence: Vec<u32>,
    /// The frontier before an unfinished verification, for cancellation.
    rollback_position: Option<usize>,
    rollback_tokens: Vec<u32>,
    rollback_logits: Vec<f32>,
    /// False for an `ignore_eos` request: stop tokens are published and
    /// generation continues. Verification still ends its accepted run at
    /// every stop token, which clips the draft window there.
    stop_at_eos: bool,
    /// A prefill step waiting between two layer groups; the state takes no
    /// other work until it ends.
    paused: Option<PausedPrefill>,
    /// A prefill step of several passes that captures checkpoints in place.
    in_pass: Option<InPassStep>,
    /// The session's logits buffer holds the last executed row's logits
    /// (`logits_valid`), which a component capture keeps.
    logits_valid: bool,
    /// The component cache's guard and restore bookkeeping.
    pub(crate) component: ComponentSlot,
}

impl Drop for QwenState {
    fn drop(&mut self) {
        // Every borrower of this state's rows is preserved or retired before
        // its KV cache goes (`~State`). Settled transfers only: a pending
        // one holds its own references.
        continuation::release_rows(self);
    }
}

impl QwenState {
    pub(crate) fn position(&self) -> usize {
        self.position
    }

    pub(crate) fn position_u32(&self) -> u32 {
        u32::try_from(self.position).unwrap_or(u32::MAX)
    }

    /// The logits buffer holds the frontier's logits.
    pub(crate) fn logits_valid(&self) -> bool {
        self.logits_valid && self.frontier.is_some()
    }

    /// The frontier a capture writes, borrowed (no copy of the logits).
    pub(crate) fn frontier_ref(&self) -> FrontierRef<'_> {
        FrontierRef {
            token: self.frontier,
            published: self.frontier_published,
            pending: &self.resume_tokens,
            logits: &self.frontier_logits,
        }
    }

    pub(crate) fn paused_pass(&self) -> bool {
        self.paused.is_some()
    }

    /// An in-pass checkpoint consumer reads the frontier a prefill step's
    /// pass left (`at_boundary`): the state refuses execution, reset and
    /// invalidation by the cache.
    pub(crate) fn at_boundary(&self) -> bool {
        self.in_pass.as_ref().is_some_and(|step| step.at_boundary)
    }

    pub(crate) fn session_ref(&self) -> &Session {
        &self.session
    }

    pub(crate) fn session_mut(&mut self) -> &mut Session {
        &mut self.session
    }

    pub(crate) fn verifier_ref(&self) -> Option<&Verifier> {
        self.verifier.as_ref()
    }

    pub(crate) fn verifier_mut(&mut self) -> Option<&mut Verifier> {
        self.verifier.as_mut()
    }

    /// Host state before a component restore's loads: no frontier, no paused
    /// pass (`BeginRestore`).
    pub(crate) fn begin_component_restore(&mut self) {
        self.paused = None;
        self.in_pass = None;
        self.reset_pending = false;
        self.logits_valid = false;
        self.position = 0;
        self.frontier = None;
        self.frontier_logits.clear();
        self.frontier_published = false;
        self.resume_tokens.clear();
        self.rollback_position = None;
        self.rollback_tokens.clear();
        self.rollback_logits.clear();
        self.sequence.clear();
    }

    /// The restored frontier after a validated component restore.
    pub(crate) fn finish_component_restore(
        &mut self,
        position: usize,
        logits_valid: bool,
        frontier: Frontier,
    ) {
        self.position = position;
        self.logits_valid = logits_valid;
        self.frontier = frontier.token;
        self.frontier_published = frontier.published;
        self.resume_tokens = frontier.pending;
        self.frontier_logits = frontier.logits;
    }

    /// A valid empty state after the component adapter reset its session
    /// (`Invalidate`).
    pub(crate) fn reset_for_component(&mut self) {
        text::TextRunnerState::invalidate(self);
        self.reset_pending = false;
        if let Some(verifier) = self.verifier.as_mut() {
            verifier.draft_mut().reset();
        }
    }

    /// Refuses work on a state whose prefill step waits between layer
    /// groups or at an in-pass checkpoint.
    fn check_running(&self) -> Result<()> {
        if self.paused.is_some() {
            return Err(Error::logic("Qwen state has a paused prefill pass"));
        }
        if self.in_pass.is_some() {
            return Err(Error::logic("Qwen state waits at an in-pass checkpoint"));
        }
        Ok(())
    }

    fn set_frontier(&mut self, frontier: u32) {
        self.frontier = Some(frontier);
        self.frontier_logits.clear();
        self.frontier_published = false;
        self.resume_tokens.clear();
    }

    fn set_pending_token(&mut self, token: Option<u32>) {
        self.resume_tokens.clear();
        self.resume_tokens.extend(token);
    }

    fn verifier(&mut self) -> Result<&mut Verifier> {
        self.verifier
            .as_mut()
            .ok_or_else(|| Error::logic("Qwen state has no speculative verifier"))
    }

    /// `VerificationRequest`: the step of this state, which may be rolled
    /// back to the current frontier until it completes.
    fn verification_request<'a>(
        &'a mut self,
        remaining: usize,
        sampler: &'a mut SamplerState,
        stops: StopTokens,
    ) -> Result<StepRequest<'a>> {
        let frontier = self
            .frontier
            .ok_or_else(|| Error::logic("Qwen speculative state has no frontier"))?;
        let position = u32::try_from(self.position)
            .map_err(|_| Error::length("token position exceeds the GPU context length"))?;
        self.rollback_position = Some(self.position);
        self.rollback_tokens.clear();
        self.rollback_tokens.push(frontier);
        self.rollback_logits = std::mem::take(&mut self.frontier_logits);
        let verifier = self
            .verifier
            .as_mut()
            .ok_or_else(|| Error::logic("Qwen state has no speculative verifier"))?;
        Ok(StepRequest {
            verifier,
            session: &mut self.session,
            sequence: &self.sequence,
            position,
            current_token: frontier,
            stops,
            max_emitted: u32::try_from(remaining).unwrap_or(u32::MAX),
            sampler,
        })
    }
}

impl text::TextRunnerState for QwenState {
    fn invalidate(&mut self) {
        self.component.fence.clear();
        self.paused = None;
        self.in_pass = None;
        self.logits_valid = false;
        if let Some(verifier) = self.verifier.as_mut() {
            verifier.reset();
        }
        self.reset_pending = true;
        self.sequence.clear();
        self.position = 0;
        self.frontier = None;
        self.frontier_logits.clear();
        self.frontier_published = false;
        self.resume_tokens.clear();
        self.rollback_position = None;
        self.rollback_tokens.clear();
        self.rollback_logits.clear();
    }

    fn set_stop_at_eos(&mut self, stop_at_eos: bool) -> Result<()> {
        self.stop_at_eos = stop_at_eos;
        Ok(())
    }

    fn set_cancellation_check(&mut self, check: Option<text::CancellationCheck>) {
        self.session.set_cancellation_check(check);
    }

    fn measured_resources(&self) -> TextRunnerMeasuredResources {
        TextRunnerMeasuredResources {
            per_request_state_bytes: Some(self.state_bytes),
            // Rollback scratch, not snapshot state: only the slots a wide
            // verification added to the ring (`GetMemoryUsage`).
            temporary_scratch_bytes: Some(self.table_bytes + self.session.wide_replay_bytes()),
        }
    }

    fn state_account(&self) -> Option<Arc<gufo_mem::StateAccount>> {
        self.session.state_account()
    }
}

/// A fresh state on the model: a session with the rollback pair, and the
/// draft of a DFlash runner (`ContinuationAdapter::CreateSlot`).
pub(crate) fn new_state(
    exec: &Mutex<Exec>,
    dflash: Option<&DFlash>,
    state_bytes: usize,
) -> Result<QwenState> {
    let mut exec = exec.lock().unwrap_or_else(PoisonError::into_inner);
    let mut session = exec
        .model
        .new_session()
        .map_err(|e| Error::runtime(format!("Failed to create GPU session: {e}")))?;
    // The rollback pair exists before readiness, as in C++
    // (`ContinuationAdapter::CreateSlot`): pinning a prefill step and a
    // request's first verification then allocate nothing.
    exec.model
        .prepare_rollback(&mut session)
        .map_err(|e| Error::runtime(format!("Failed to create GPU session: {e}")))?;
    let verifier = match dflash {
        Some(dflash) => {
            let spec = spec_parts(Some(dflash), &mut exec)?;
            let ctx = DraftContext {
                stream: spec.draft_stream,
                model: spec.draft_model,
                scratch: spec.draft_scratch,
            };
            // The verifier admits a wide lookup copy; the draft keeps
            // neural blocks and batched copies at `--draft-tokens`
            // (`BindComponentState`).
            let max_draft_tokens = if dflash.copy_rows > dflash.max_draft_tokens + 1 {
                dflash.copy_rows - 1
            } else {
                dflash.max_draft_tokens
            };
            Some(
                Verifier::new(
                    &ctx,
                    dflash.config,
                    dflash.min_draft_tokens,
                    max_draft_tokens,
                )
                .map_err(|e| Error::runtime(format!("Failed to create DFlash session: {e}")))?,
            )
        }
        None => None,
    };
    Ok(QwenState {
        session,
        position: 0,
        frontier: None,
        frontier_logits: Vec::new(),
        frontier_published: false,
        resume_tokens: Vec::with_capacity(MAX_RESUME_TOKENS),
        reset_pending: false,
        state_bytes,
        table_bytes: dflash.map_or(0, |dflash| DraftSession::table_bytes(&dflash.model)),
        verifier,
        sequence: Vec::new(),
        rollback_position: None,
        rollback_tokens: Vec::with_capacity(MAX_RESUME_TOKENS),
        rollback_logits: Vec::new(),
        stop_at_eos: true,
        paused: None,
        in_pass: None,
        logits_valid: false,
        component: ComponentSlot::default(),
    })
}

/// The target, draft and draft scratch of a speculative step.
fn spec_parts<'a>(dflash: Option<&'a DFlash>, exec: &'a mut Exec) -> Result<SpecExec<'a>> {
    let Exec { model, draft } = exec;
    match (dflash, draft.as_mut()) {
        (Some(dflash), Some(draft)) => Ok(SpecExec {
            model,
            draft_model: &dflash.model,
            draft_scratch: &mut draft.scratch,
            draft_stream: &draft.stream,
        }),
        _ => Err(Error::logic("Qwen state has no speculative verifier")),
    }
}

impl QwenRunner {
    /// The vision encoder, when the model serves images.
    pub fn vision_encoder(&self) -> Option<&Encoder> {
        self.vision.as_deref()
    }

    pub fn load(options: &RunnerOptions) -> Result<Self> {
        if let Some(dflash) = &options.dflash {
            if dflash.max_draft_tokens == 0
                || dflash.min_draft_tokens == 0
                || dflash.min_draft_tokens > dflash.max_draft_tokens
            {
                return Err(Error::invalid("HTTP speculative draft limits are invalid"));
            }
            if dflash.min_draft_tokens != 1 {
                return Err(Error::invalid(
                    "DFlash2 requires --min-draft-tokens 1; bound blocks with --draft-tokens",
                ));
            }
            if dflash.model_path.as_os_str().is_empty() {
                return Err(Error::invalid(
                    "DFlash HTTP decoding requires --dflash-model",
                ));
            }
        }
        let model = Model::load(&options.model_path, options.max_context).map_err(engine)?;
        let config = model.config().clone();
        let vision = if config.hidden_size == 5120 {
            let sidecar = options.vision_model_path.clone().unwrap_or_default();
            Encoder::open(&options.model_path, &sidecar, 5120)?
        } else if options.vision_model_path.is_some() {
            return Err(Error::invalid(
                "image input supports Qwen3.8-27B and Flash-Next",
            ));
        } else {
            None
        };
        let id = NEXT_RUNNER.fetch_add(1, Ordering::Relaxed);
        let mut component_identity =
            process_identity(id, options.dflash.is_some(), options.max_context);
        if options.persistence {
            let fingerprint =
                gguf_identity::identity_hex(std::slice::from_ref(&options.model_path))
                    .map_err(|e| Error::runtime(format!("Failed to fingerprint Qwen GGUF: {e}")))?;
            let draft_fingerprint = match &options.dflash {
                Some(dflash) => Some(
                    gguf_identity::identity_hex(std::slice::from_ref(&dflash.model_path)).map_err(
                        |e| Error::runtime(format!("Failed to fingerprint DFlash GGUF: {e}")),
                    )?,
                ),
                None => None,
            };
            let draft = draft_fingerprint.as_deref().zip(options.dflash.as_ref());
            component_identity = compatibility_identity(&fingerprint, options.max_context, draft);
        }
        let (dflash, draft) = match &options.dflash {
            Some(dflash) => {
                let draft_model =
                    DFlashModel::load(model.stream(), &dflash.model_path, model.weights())
                        .map_err(|e| {
                            Error::runtime(format!("Failed to create DFlash model: {e}"))
                        })?;
                let draft_config = DraftConfig::for_model(
                    &draft_model,
                    options.max_context,
                    dflash.max_draft_tokens,
                    dflash.policy,
                )
                .map_err(|e| Error::runtime(format!("Failed to create DFlash session: {e}")))?;
                let stream = Stream::new().map_err(|e| engine(format!("HIP stream: {e}")))?;
                let scratch = DraftScratch::new(&stream, &draft_model, options.max_context)
                    .map_err(|e| Error::runtime(format!("Failed to create DFlash session: {e}")))?;
                let history_capacity = options.max_context.min(draft_model.config.sliding_window);
                let max_draft_tokens = dflash.max_draft_tokens.max(1);
                (
                    Some(DFlash {
                        model: draft_model,
                        config: draft_config,
                        min_draft_tokens: dflash.min_draft_tokens.clamp(1, max_draft_tokens),
                        max_draft_tokens,
                        history_capacity,
                        copy_rows: MAX_WIDE_VERIFY_ROWS as u32,
                    }),
                    Some(DraftExec { stream, scratch }),
                )
            }
            None => (None, None),
        };
        let tokenizer = model.weights().tokenizer.clone();
        // The declared K/V (`KvBytes`), whole: what a session holds at full
        // context, mapped as its rows are written.
        let kv = crate::arena::kv_bytes(&config, options.max_context).map_err(Error::runtime)?;
        let ssm = config.ssm_layer_count() as usize;
        let recurrent = ssm * config.ssm_qkv_size() as usize * config.ssm_conv_kernel as usize * 4
            + ssm
                * config.ssm_time_step_rank as usize
                * config.ssm_state_size as usize
                * config.ssm_value_size() as usize
                * 4;
        let state_bytes = kv
            // Both buffers of the rollback pair: the second is
            // `RecurrentStateBytes` in `ResourceClaim`.
            + 2 * recurrent
            + config.vocab_size as usize * 4
            + crate::MAX_TARGET_TAPS * config.hidden_size as usize * 4
            // The draft's window rings (`QwenDFlashGpuExecutor::EstimateMemoryUsage`).
            + dflash.as_ref().map_or(0, |d| {
                2 * d.model.config.num_layers as usize
                    * d.history_capacity as usize
                    * d.model.config.kv_size()
                    * 4
            });
        // Sessions take K/V pages only as they write rows: the part of a
        // session the host may share when not all fit at full context.
        let demand_mapped_bytes = if gufo_hip::vmm::demand_mapped() {
            kv
        } else {
            0
        };
        // Each session's wide copies need a larger SSM replay ring. Narrow
        // the width until the configured sessions fit, rather than refusing
        // a session count the ordinary verification width fits.
        let mut dflash = dflash;
        if let Some(d) = dflash.as_mut() {
            let free = gufo_hip::device_memory().ok().map(|(free, _)| free);
            d.copy_rows = copy_rows_for(
                &config,
                options.sessions.max(1),
                state_bytes,
                DraftSession::table_bytes(&d.model),
                demand_mapped_bytes,
                free,
            );
            d.config = d.config.with_max_copy_rows(d.copy_rows);
        }
        Ok(Self {
            device_probe: DeviceProbe::new().map_err(|e| engine(format!("device probe: {e}")))?,
            max_prompt_batch: model.max_prompt_batch() as usize,
            exec: Arc::new(Mutex::new(Exec { model, draft })),
            dflash: dflash.map(Arc::new),
            component_identity,
            config,
            tokenizer,
            max_context: options.max_context,
            state_bytes,
            demand_mapped_bytes,
            vision,
            image_cache: ImageCache::default(),
        })
    }

    fn exec(&self) -> MutexGuard<'_, Exec> {
        self.exec
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// The target, draft and draft scratch of a speculative step.
    fn spec<'a>(&'a self, exec: &'a mut Exec) -> Result<SpecExec<'a>> {
        spec_parts(self.dflash.as_deref(), exec)
    }

    fn stop_tokens(&self) -> StopTokens {
        self.tokenizer.stop_tokens()
    }

    /// Two to eight sessions per batched step (`MaximumDecodeBatchWidth`);
    /// speculation reserves eight token rows per session.
    fn maximum_decode_batch_width(&self) -> usize {
        let rows_per_session = if self.dflash.is_some() { 8 } else { 1 };
        (self.max_context as usize / rows_per_session).clamp(1, 8)
    }

    fn reset_if_pending(&self, model: &Model, state: &mut QwenState) -> Result<()> {
        if state.reset_pending {
            model.reset(&mut state.session).map_err(engine)?;
            state.reset_pending = false;
        }
        Ok(())
    }

    /// `SelectFrontier`: the argmax frontier, or a draw from the frontier
    /// logits under the request's policy.
    fn select_frontier(
        model: &mut Model,
        state: &mut QwenState,
        sampler: &mut SamplerState,
    ) -> Result<u32> {
        let frontier = state
            .frontier
            .ok_or_else(|| Error::logic("Qwen state has no next-token frontier"))?;
        // Without a verifier the frontier is the unmodified argmax, which a
        // greedy request may take when the grammar admits it.
        if sampler.config().can_use_unmodified_argmax()
            || (state.verifier.is_none() && sampler.can_select_argmax(frontier, false)?)
        {
            return Ok(frontier);
        }
        let cached =
            (!state.frontier_logits.is_empty()).then_some(state.frontier_logits.as_slice());
        model
            .sample(&mut state.session, cached, sampler)
            .map_err(engine)
    }

    /// The log probabilities of `token` in the frontier logits
    /// (`CopyFrontierLogits`: the retained row, else the target's last) when
    /// the request asks for them.
    fn frontier_logprobs(
        model: &Model,
        state: &QwenState,
        token: u32,
        sampler: &SamplerState,
    ) -> Result<Option<TokenLogprobs>> {
        let count = sampler.config().logprobs;
        if count.is_none() {
            return Ok(None);
        }
        if state.frontier_logits.is_empty() {
            let logits = model.logits(&state.session).map_err(engine)?;
            collect_logprobs(&logits, token, count)
        } else {
            collect_logprobs(&state.frontier_logits, token, count)
        }
    }

    /// `Prefill` as a pass split into `groups` layer groups; one runs it
    /// through. The AR, DFlash prime (`PrimeSpeculative`: a fresh target and
    /// draft) and DFlash extension steps all run their target prompt as a
    /// [`PromptPass`]. The step pins the recurrent state after its resets
    /// (C++ pins before them and pins again in `AfterReset`), so the request's
    /// cancellation may stop it between layers: it then rolls back to its
    /// entry and returns [`TextPrefillProgress::Interrupted`], keeping every
    /// earlier step (`partial_prefill_retention`, `prefill_rollback`). A
    /// pending token the previous request published runs first, unpinned:
    /// decode arithmetic that no cancellation stops.
    fn start_prefill(
        &self,
        state: &mut QwenState,
        prompt: &[Token],
        offset: usize,
        max_input_tokens: usize,
        groups: usize,
    ) -> Result<TextPrefillProgress> {
        state.check_running()?;
        if offset != state.position {
            return Err(Error::logic(
                "Qwen prefill offset does not match retained state",
            ));
        }
        if offset >= prompt.len() {
            return Err(Error::logic("Qwen prefill has no remaining input"));
        }
        // Before the resume path, which clears a mismatched pending token.
        let entry = PrefillEntry::new(state)?;
        let max_input_tokens = max_input_tokens.min(self.max_prompt_batch);
        if max_input_tokens != 0
            && offset != 0
            && self.resume_generated_token(state, prompt[offset], offset + 1 == prompt.len())?
        {
            return Ok(TextPrefillProgress::Done(TextPrefillStep {
                consumed_tokens: 1,
                decode_ready: offset + 1 == prompt.len(),
            }));
        }
        let consumed = max_input_tokens.min(prompt.len() - offset);
        if consumed == 0 {
            return Err(Error::logic("Qwen prefill requires a nonzero token budget"));
        }
        let tokens = &prompt[offset..offset + consumed];
        let decode_ready = offset + consumed == prompt.len();
        let layers = yield_layers(self.config.num_layers, groups);
        self.start_pass(state, tokens, offset, decode_ready, layers, entry)
    }

    /// `PrefillPass`: one prompt pass over `tokens` from `offset`, stopping
    /// before the given `layers`, after the step's entry was taken. With
    /// `decode_ready` it completes the next-token frontier at its end, logits
    /// included, as a pass ending the model prompt does.
    fn start_pass(
        &self,
        state: &mut QwenState,
        tokens: &[u32],
        offset: usize,
        decode_ready: bool,
        layers: Vec<u32>,
        entry: PrefillEntry,
    ) -> Result<TextPrefillProgress> {
        let consumed = tokens.len();
        if consumed == 0 {
            return Err(Error::logic(if offset == 0 {
                "Qwen prefill requires a nonzero token budget"
            } else {
                "Qwen retained prefix has no suffix to prefill"
            }));
        }
        let start = u32::try_from(offset)
            .map_err(|_| Error::length("prompt exceeds the GPU context length"))?;
        continuation::guard_writes(state, offset, offset + consumed)?;
        let mut exec = self.exec();
        let begun = if state.verifier.is_some() {
            if offset != 0 && (state.frontier.is_none() || state.sequence.len() != state.position) {
                return Err(Error::logic(
                    "Qwen speculative sequence does not match retained position",
                ));
            }
            let mut spec = self.spec(&mut exec)?;
            let QwenState {
                verifier, session, ..
            } = &mut *state;
            let verifier = verifier
                .as_mut()
                .ok_or_else(|| Error::logic("Qwen state has no speculative verifier"))?;
            let end = if offset == 0 {
                verifier
                    .begin_prime(&mut spec, session, consumed)
                    .map_err(engine)?;
                PassEnd::Prime { decode_ready }
            } else {
                verifier
                    .begin_extend(&mut spec, session, consumed, start)
                    .map_err(engine)?;
                PassEnd::Extend {
                    position: start,
                    decode_ready,
                }
            };
            spec.model.pin_prefill(session, start).map_err(engine)?;
            spec.model
                .begin_prompt_yielding(session, tokens, start, decode_ready, layers)
                .map(|pass| (pass, end))
        } else {
            self.reset_if_pending(&exec.model, state)?;
            exec.model
                .pin_prefill(&mut state.session, start)
                .map_err(engine)?;
            let end = PassEnd::Autoregressive {
                offset,
                consumed,
                decode_ready,
            };
            exec.model
                .begin_prompt_yielding(&mut state.session, tokens, start, decode_ready, layers)
                .map(|pass| (pass, end))
        };
        match begun {
            Ok((pass, end)) => {
                self.run_prefill(&mut exec, state, PausedPrefill { pass, end, entry })
            }
            Err(PromptError::Cancelled) => Self::rollback_prefill(&mut exec, state, &entry),
            Err(PromptError::Failed(error)) => {
                exec.model.unpin_prefill(&mut state.session);
                Err(engine(error))
            }
        }
    }

    /// Where a step from `offset` with a budget of `max_input_tokens` ends
    /// when it can capture checkpoints in place (`InPassEnd`); none when it
    /// would replay a published token ([`Self::resume_generated_token`])
    /// instead of running a pass.
    fn in_pass_end(
        &self,
        state: &QwenState,
        prompt: &[Token],
        offset: usize,
        max_input_tokens: usize,
    ) -> Option<usize> {
        if offset != state.position
            || offset >= prompt.len()
            || (offset != 0 && state.resume_tokens.first() == Some(&prompt[offset]))
        {
            return None;
        }
        let count = max_input_tokens
            .min(self.max_prompt_batch)
            .min(prompt.len() - offset);
        (count != 0).then_some(offset + count)
    }

    /// `PrefillThrough`: starts a step that ends a pass at each of
    /// `boundaries` and stops there for the cache's capture. Its layer groups
    /// take about equal time over all passes: a short pass costs more per
    /// row than a long one, which shares its weight reads and may take the
    /// FP16 route, and DFlash2 then injects the pass's rows into its draft,
    /// about 0.12 ms per row, before the next pass can yield.
    fn begin_in_pass(
        &self,
        state: &mut QwenState,
        pass: TextPrefillPass<'_>,
    ) -> Result<TextPrefillProgress> {
        state.check_running()?;
        let TextPrefillPass {
            prompt,
            offset,
            max_input_tokens,
            boundaries,
            layer_groups,
            ..
        } = pass;
        let end = self
            .in_pass_end(state, prompt, offset, max_input_tokens)
            .filter(|&end| {
                boundaries.len() <= MAX_IN_PASS_CHECKPOINTS
                    && boundaries.first().is_some_and(|&first| first > offset)
                    && boundaries.last().is_some_and(|&last| last < end)
                    && boundaries.windows(2).all(|pair| pair[0] < pair[1])
            })
            .ok_or_else(|| Error::logic("invalid Qwen in-pass checkpoint request"))?;
        let mut ends = boundaries.to_vec();
        ends.push(end);
        let speculative = state.verifier.is_some();
        let times: Vec<PrefillPassTime> = {
            let exec = self.exec();
            let mut start = offset;
            ends.iter()
                .map(|&end| {
                    let rows = end - start;
                    start = end;
                    PrefillPassTime {
                        layers: exec.model.prefill_pass_cost(rows),
                        end: if speculative { 0.12 * rows as f64 } else { 0.0 },
                    }
                })
                .collect()
        };
        let yields = prefill_yield_layers(&times, self.config.num_layers, layer_groups);
        state.in_pass = Some(InPassStep {
            tokens: prompt[offset..end].to_vec(),
            offset,
            ends,
            completes: end == prompt.len(),
            yields,
            pass: 0,
            at_boundary: false,
        });
        self.start_in_pass(state)
    }

    /// Starts the current pass of the state's in-pass step. Each pass pins
    /// its own entry recurrence, as a separate step would. Published tokens
    /// the prompt does not continue with are dropped inside the first pass's
    /// scope, as [`Self::start_prefill`] drops them, so cancelling that pass
    /// keeps them.
    fn start_in_pass(&self, state: &mut QwenState) -> Result<TextPrefillProgress> {
        let Some(step) = state.in_pass.as_mut() else {
            return Err(Error::logic("Qwen state has no in-pass prefill step"));
        };
        let pass = step.pass;
        let (offset, start, end) = (step.offset, step.start(pass), step.ends[pass]);
        // A boundary is a complete frontier, logits included, like the prompt
        // snapshot target a pass ends at without in-pass checkpoints.
        let decode_ready = pass + 1 < step.ends.len() || step.completes;
        let tokens = step.tokens[start - offset..end - offset].to_vec();
        let layers = std::mem::take(&mut step.yields[pass]);
        let entry = match PrefillEntry::new(state) {
            Ok(entry) => entry,
            Err(error) => {
                state.in_pass = None;
                return Err(error);
            }
        };
        if pass == 0 && offset != 0 {
            state.resume_tokens.clear();
        }
        let progress = self.start_pass(state, &tokens, start, decode_ready, layers, entry);
        self.in_pass_progress(state, progress)
    }

    /// Where the state's in-pass step stands after its current pass's
    /// `progress`; other steps pass it through. A pass short of the step's
    /// end exposes its boundary, the last one ends the step. A cancelled
    /// first pass rolls the step back; a cancelled later pass rolls back only
    /// itself, and the completed passes stay, as their separate steps would
    /// have.
    fn in_pass_progress(
        &self,
        state: &mut QwenState,
        progress: Result<TextPrefillProgress>,
    ) -> Result<TextPrefillProgress> {
        if state.in_pass.is_none() {
            return progress;
        }
        let progress = match progress {
            Ok(TextPrefillProgress::Paused) => return Ok(TextPrefillProgress::Paused),
            Ok(progress) => progress,
            Err(error) => {
                state.in_pass = None;
                return Err(error);
            }
        };
        let Some(step) = state.in_pass.as_mut() else {
            return Err(Error::logic("Qwen state has no in-pass prefill step"));
        };
        let pass = step.pass;
        match progress {
            TextPrefillProgress::Done(_) if pass + 1 < step.ends.len() => {
                // The cache reads the frontier until the step resumes
                // (`CaptureAtBoundary`).
                step.at_boundary = true;
                Ok(TextPrefillProgress::Boundary(pass))
            }
            TextPrefillProgress::Done(_) => {
                let consumed_tokens = step.ends[pass] - step.offset;
                let decode_ready = step.completes;
                state.in_pass = None;
                Ok(TextPrefillProgress::Done(TextPrefillStep {
                    consumed_tokens,
                    decode_ready,
                }))
            }
            TextPrefillProgress::Interrupted if pass > 0 => {
                let consumed_tokens = step.start(pass) - step.offset;
                state.in_pass = None;
                Ok(TextPrefillProgress::Done(TextPrefillStep {
                    consumed_tokens,
                    decode_ready: false,
                }))
            }
            TextPrefillProgress::Interrupted => {
                state.in_pass = None;
                Ok(TextPrefillProgress::Interrupted)
            }
            TextPrefillProgress::Paused | TextPrefillProgress::Boundary(_) => {
                state.in_pass = None;
                Err(Error::logic("Qwen prefill pass stopped at a boundary"))
            }
        }
    }

    /// Runs a prefill step's pass to its next stop, which keeps it in
    /// `state` with its pin, or to its end, which finishes the step and
    /// releases the pin (after the draft's catch-up, as C++'s
    /// `FinishPrefill` runs when the step returns). A cancellation the pass
    /// sees, also one while it waited between groups, rolls the step back.
    fn run_prefill(
        &self,
        exec: &mut Exec,
        state: &mut QwenState,
        mut paused: PausedPrefill,
    ) -> Result<TextPrefillProgress> {
        let frontier = match exec.model.run_prompt(&mut state.session, &mut paused.pass) {
            Ok(PromptProgress::Done(frontier)) => frontier,
            Ok(PromptProgress::Stopped) => {
                state.paused = Some(paused);
                return Ok(TextPrefillProgress::Paused);
            }
            Err(PromptError::Cancelled) => {
                return Self::rollback_prefill(exec, state, &paused.entry);
            }
            Err(PromptError::Failed(error)) => {
                exec.model.unpin_prefill(&mut state.session);
                return Err(engine(error));
            }
        };
        let PausedPrefill { pass, end, .. } = paused;
        let step = self.finish_pass(exec, state, pass.tokens(), end, frontier);
        exec.model.unpin_prefill(&mut state.session);
        step.map(TextPrefillProgress::Done)
    }

    /// `PrefillScope::Rollback`: a step the request's cancellation cut short
    /// returns to its entry. The device state was pinned there
    /// ([`Model::rollback_prefill`]); the host state changes only after a
    /// pass, so only the pending tokens come back. The draft needs nothing:
    /// its catch-up runs after the pass, and a prime's reset left the empty
    /// state of position 0. The serving pool keeps the entry frontier.
    fn rollback_prefill(
        exec: &mut Exec,
        state: &mut QwenState,
        entry: &PrefillEntry,
    ) -> Result<TextPrefillProgress> {
        let position = exec
            .model
            .rollback_prefill(&mut state.session)
            .map_err(engine)?;
        if position as usize != entry.position || state.position != entry.position {
            return Err(Error::logic(
                "Qwen prefill rollback does not match its entry",
            ));
        }
        state.resume_tokens.clear();
        state
            .resume_tokens
            .extend_from_slice(&entry.pending[..entry.pending_len]);
        Ok(TextPrefillProgress::Interrupted)
    }

    /// The host side of a prefill step whose pass over `tokens` ended with
    /// `frontier`: the draft's catch-up and the new frontier.
    fn finish_pass(
        &self,
        exec: &mut Exec,
        state: &mut QwenState,
        tokens: &[u32],
        end: PassEnd,
        frontier: Option<u32>,
    ) -> Result<TextPrefillStep> {
        Ok(match end {
            PassEnd::Autoregressive {
                offset,
                consumed,
                decode_ready,
            } => {
                state.position = offset + consumed;
                state.logits_valid = decode_ready;
                if decode_ready {
                    state.set_frontier(
                        frontier.ok_or_else(|| Error::runtime("prefill returned no token"))?,
                    );
                }
                TextPrefillStep {
                    consumed_tokens: consumed,
                    decode_ready,
                }
            }
            PassEnd::Prime { decode_ready } => {
                let mut spec = self.spec(exec)?;
                state
                    .verifier()?
                    .finish_prime(&mut spec, tokens.len())
                    .map_err(engine)?;
                state.reset_pending = false;
                state.frontier = Some(frontier.unwrap_or(0));
                state.logits_valid = decode_ready;
                state.frontier_logits.clear();
                if decode_ready {
                    state.frontier_logits = spec.model.logits(&state.session).map_err(engine)?;
                }
                state.sequence.clear();
                state.sequence.extend_from_slice(tokens);
                state.position = tokens.len();
                state.frontier_published = false;
                state.resume_tokens.clear();
                state.rollback_position = None;
                TextPrefillStep {
                    consumed_tokens: tokens.len(),
                    decode_ready,
                }
            }
            PassEnd::Extend {
                position,
                decode_ready,
            } => {
                let mut spec = self.spec(exec)?;
                state
                    .verifier()?
                    .finish_extend(&mut spec, tokens.len(), position)
                    .map_err(engine)?;
                state.frontier = Some(frontier.unwrap_or(0));
                state.logits_valid = decode_ready;
                state.sequence.extend_from_slice(tokens);
                state.position += tokens.len();
                state.frontier_logits.clear();
                if decode_ready {
                    state.frontier_logits = spec.model.logits(&state.session).map_err(engine)?;
                }
                state.frontier_published = false;
                TextPrefillStep {
                    consumed_tokens: tokens.len(),
                    decode_ready,
                }
            }
        })
    }

    /// `AppendSpeculativeSelection`: publishes `token` with its log
    /// probabilities unless it stops.
    fn append_selection(
        &self,
        state: &mut QwenState,
        token: u32,
        sampler: &mut SamplerState,
        result: &mut TextDecodeStep,
        logprobs: Option<TokenLogprobs>,
    ) -> Result<bool> {
        if state.stop_at_eos && self.stop_tokens().contains(token) {
            result.terminal_logprobs = logprobs;
            result.stop = true;
            return Ok(false);
        }
        result.selections.push(TextDecodeSelection {
            stop: false,
            token,
            piece: self.tokenizer.decode(&[token]),
            logprobs,
        });
        state.sequence.push(token);
        state.set_pending_token(Some(token));
        sampler.accept(token)?;
        Ok(true)
    }

    /// `PrepareSpeculativeDecode`: publishes the frontier once; whether a
    /// verification step follows within `max_tokens`.
    fn prepare_speculative_decode(
        &self,
        model: &mut Model,
        state: &mut QwenState,
        max_tokens: usize,
        sampler: &mut SamplerState,
        result: &mut TextDecodeStep,
    ) -> Result<bool> {
        if state.verifier.is_none() || state.frontier.is_none() {
            return Err(Error::logic("Qwen speculative state has no frontier"));
        }
        if max_tokens == 0 {
            return Err(Error::invalid(
                "Qwen speculative decode budget must be at least one token",
            ));
        }
        state.resume_tokens.clear();
        if !state.frontier_published {
            if !sampler.config().can_use_unmodified_argmax() {
                state.frontier = Some(Self::select_frontier(model, state, sampler)?);
            }
            let frontier = state
                .frontier
                .ok_or_else(|| Error::logic("Qwen speculative state has no frontier"))?;
            let logprobs = Self::frontier_logprobs(model, state, frontier, sampler)?;
            if !self.append_selection(state, frontier, sampler, result, logprobs)? {
                return Ok(false);
            }
            state.frontier_published = true;
        }
        Ok(result.selections.len() < max_tokens)
    }

    /// `FinishSpeculativeDecode`: publishes the verified tokens up to a stop
    /// token and keeps the correction as the next frontier.
    fn finish_speculative_decode(
        &self,
        state: &mut QwenState,
        verification: StepResult,
        sampler: &mut SamplerState,
        result: &mut TextDecodeStep,
    ) -> Result<()> {
        result.draft_rounds = usize::from(verification.draft_count > 0);
        result.draft_tokens = verification.draft_count;
        result.draft_accepted_tokens = verification.accepted_count;
        result.lookup_tokens = verification.lookup_tokens;
        result.lookup_accepted_tokens = verification.lookup_accepted_tokens;
        result.execution_plan = TextExecutionPlan {
            kind: if verification.physical_width > 1 {
                TextExecutionPlanKind::Batched
            } else {
                TextExecutionPlanKind::Serial
            },
            physical_width: verification.physical_width,
        };
        let mut logprobs = verification.logprobs.into_iter();
        for &token in &verification.emitted {
            // Each prediction consumes one input, including a terminal
            // prediction; the stop token stays the unpublished frontier.
            state.position += 1;
            if !self.append_selection(state, token, sampler, result, logprobs.next())? {
                break;
            }
            state.rollback_tokens.push(token);
        }
        state.frontier = Some(verification.next_token);
        state.frontier_logits = verification.next_token_logits;
        state.frontier_published = !result.stop;
        let pending = state.frontier.filter(|_| state.frontier_published);
        state.set_pending_token(pending);
        // A wide copy that kept more rows than the draft may leave pending
        // has already injected them (`CatchUpPendingFeatures`): its state is
        // final, like a target-only step's.
        if verification.draft_count == 0 || verification.emitted.len() > MAX_PENDING_ROWS {
            state.rollback_position = None;
        }
        Ok(())
    }

    /// `DecodeSpeculative`: one verification step of a single state.
    fn decode_speculative(
        &self,
        state: &mut QwenState,
        max_tokens: usize,
        sampler: &mut SamplerState,
    ) -> Result<TextDecodeStep> {
        let mut result = TextDecodeStep::default();
        let mut working = sampler.clone();
        // A verification writes at most a wide copy's rows past the frontier.
        continuation::guard_writes(state, state.position, state.position + MAX_WIDE_VERIFY_ROWS)?;
        state.logits_valid = false;
        let mut exec = self.exec();
        if self.prepare_speculative_decode(
            &mut exec.model,
            state,
            max_tokens,
            &mut working,
            &mut result,
        )? {
            // At the end of the context the step has no draft and its decode
            // fails as C++ `ForwardToken` does; below it, drafts fit.
            if state.position >= self.max_context as usize {
                return Err(Error::length(TOKEN_BEYOND_CONTEXT));
            }
            let remaining = max_tokens - result.selections.len();
            let verification = {
                let mut spec = self.spec(&mut exec)?;
                let mut request =
                    state.verification_request(remaining, &mut working, self.stop_tokens())?;
                Verifier::verify_step(&mut spec, &mut request).map_err(engine)?
            };
            self.finish_speculative_decode(state, verification, &mut working, &mut result)?;
        }
        sampler.set_rng_state(working.rng_state());
        Ok(result)
    }

    /// `ResumeGeneratedToken`: a token the previous request published but
    /// did not feed runs with decode arithmetic before the new suffix.
    fn resume_generated_token(
        &self,
        state: &mut QwenState,
        token: u32,
        decode_ready: bool,
    ) -> Result<bool> {
        let Some(&front) = state.resume_tokens.first() else {
            return Ok(false);
        };
        if front != token {
            state.resume_tokens.clear();
            return Ok(false);
        }
        state.resume_tokens.remove(0);
        continuation::guard_writes(state, state.position, state.position + 1)?;
        let mut exec = self.exec();
        let position = u32::try_from(state.position)
            .map_err(|_| Error::length("token position exceeds the GPU context length"))?;
        let frontier = if state.verifier.is_some() {
            let mut spec = self.spec(&mut exec)?;
            let QwenState {
                verifier, session, ..
            } = &mut *state;
            let verifier = verifier
                .as_mut()
                .ok_or_else(|| Error::logic("Qwen state has no speculative verifier"))?;
            let frontier = verifier
                .advance_committed_token(&mut spec, session, token, position)
                .map_err(engine)?;
            state.sequence.push(token);
            frontier
        } else {
            exec.model
                .forward_token(&mut state.session, token, position, true)
                .map_err(engine)?
                .ok_or_else(|| Error::runtime("decode returned no token"))?
        };
        state.frontier = Some(frontier);
        state.position += 1;
        state.logits_valid = true;
        state.frontier_logits.clear();
        if decode_ready {
            state.frontier_logits = exec.model.logits(&state.session).map_err(engine)?;
        }
        Ok(true)
    }
}

impl TextModelRunner for QwenRunner {
    type State = QwenState;
    type Sampler = SamplerState;
    type PromptContext = ImageContext;

    fn descriptor(&self) -> TextRunnerDescriptor {
        let speculative = self.dflash.is_some();
        let width = self.maximum_decode_batch_width();
        TextRunnerDescriptor {
            model_id: self.config.model_name.clone(),
            state_abi: format!(
                "{}-component-v2",
                if speculative {
                    DFLASH_STATE_ABI
                } else {
                    STATE_ABI
                }
            ),
            max_context: self.max_context,
            capabilities: TextRunnerCapabilities {
                incremental_prefill: true,
                final_token_advance_required: !speculative,
                incremental_text_is_exact: true,
                multi_token_decode: speculative,
                batched_multi_token_decode: speculative && width > 1,
                batched_multi_token_decode_max_width: if speculative { width } else { 0 },
                prefix_reuse: true,
                in_pass_checkpoint: true,
                // A cancelled step rolls back to its entry, and every
                // completed step stays ([`QwenRunner::start_prefill`]).
                partial_prefill_retention: true,
                prefill_rollback: true,
                max_in_pass_checkpoints: MAX_IN_PASS_CHECKPOINTS,
                ..TextRunnerCapabilities::default()
            },
        }
    }

    fn resource_claim(&self) -> TextRunnerResourceClaim {
        let free = gufo_hip::device_memory().ok().map(|(free, _)| free);
        // Snapshot buffers are device allocations, but on a unified-memory
        // APU they come from the same RAM as host allocations, and HIP's free
        // figure does not see host pressure: cap them by the host budget too.
        let host = text::host_snapshot_budget_bytes();
        TextRunnerResourceClaim {
            resident_weights_bytes: None,
            state_capacity_bytes: free,
            per_request_state_bytes: Some(self.state_bytes),
            temporary_scratch_bytes: Some(
                self.dflash
                    .as_ref()
                    .map_or(0, |dflash| dflash.scratch_bytes(&self.config)),
            ),
            retained_snapshot_capacity_bytes: Some(free.map_or(host, |free| free.min(host))),
            retained_snapshot_ceiling_bytes: Some(
                free.map_or(text::host_snapshot_ceiling_bytes(), |free| {
                    free.min(text::host_snapshot_ceiling_bytes())
                }),
            ),
            requires_device_runtime_lock: true,
            demand_mapped_state_bytes: Some(self.demand_mapped_bytes),
        }
    }

    fn supported_plans(&self) -> Vec<TextExecutionPlan> {
        std::iter::once(TextExecutionPlan::SERIAL)
            .chain((2..=self.maximum_decode_batch_width()).map(TextExecutionPlan::batched))
            .collect()
    }

    fn tokenize(&self, text: &str) -> Result<Vec<Token>> {
        Ok(self.tokenizer.encode(text))
    }

    /// llama.cpp's Qwen3-Coder format forces `\n</think>` and also ends
    /// reasoning at a tool call.
    fn reasoning_budget_tags(&self) -> ReasoningTags {
        ReasoningTags {
            start: "<think>",
            forced_end: "\n</think>",
            ends: &["</think>", "<tool_call>"],
        }
    }

    fn render_and_tokenize(&self, request: &ChatRequest) -> Result<Option<Vec<Token>>> {
        Ok(render_and_tokenize(
            &self.tokenizer,
            &request.messages,
            request_tools(request),
            &request_options(request, self.max_context),
        )
        .ok())
    }

    fn render_prompt(&self, request: &ChatRequest) -> Result<Option<String>> {
        render_request(request, self.max_context)
            .map(Some)
            .map_err(Error::invalid)
    }

    fn prepare_prompt(
        &self,
        request: &ChatRequest,
    ) -> Result<Option<TextPreparedPrompt<ImageContext>>> {
        let (prepared, context) = prepare_request(
            &self.tokenizer,
            request,
            self.vision.as_deref(),
            self.max_context,
            &self.image_cache,
        )?;
        Ok(Some(TextPreparedPrompt {
            tokens: prepared.tokens,
            context,
            cache_prefix_tokens: prepared.cache_prefix_tokens,
        }))
    }

    fn count_prompt_tokens(&self, request: &ChatRequest) -> Result<Option<usize>> {
        count_request_tokens(
            &self.tokenizer,
            request,
            self.vision.as_deref(),
            self.max_context,
        )
    }

    fn set_prompt_context(
        &self,
        state: &mut QwenState,
        context: Option<&Arc<ImageContext>>,
    ) -> Result<()> {
        self.fenced(state, |state| {
            self.set_prompt_context_unfenced(state, context)
        })
    }

    fn tool_format(&self) -> ToolFormat {
        ToolFormat::Qwen
    }

    fn supports_images(&self) -> bool {
        self.vision.is_some()
    }

    fn poll_device(&self) -> text::DeviceStatus {
        device_status(self.device_probe.poll())
    }

    fn initial_output_state(&self, request: &ChatRequest) -> InitialOutputState {
        if request_options(request, self.max_context).enable_thinking {
            InitialOutputState::Reasoning
        } else {
            InitialOutputState::Content
        }
    }

    fn build_constraint_vocabulary(&self) -> Result<ConstraintVocabulary> {
        self.tokenizer.constraint_vocabulary()
    }

    fn decode(&self, tokens: &[Token]) -> Result<Vec<u8>> {
        Ok(self.tokenizer.decode(tokens))
    }

    fn create_sampler(&self, config: &SamplingConfig, prompt: &[Token]) -> Result<SamplerState> {
        SamplerState::new(config.clone(), prompt)
    }

    fn preview_first_token(
        &self,
        state: &mut QwenState,
        sampler: &mut SamplerState,
    ) -> Result<Option<TextDecodeSelection>> {
        self.fenced(state, |state| {
            self.preview_first_token_unfenced(state, sampler)
        })
    }

    fn prepare_prefix_reuse(&self, state: &mut QwenState, prefix: &[Token]) -> Result<()> {
        self.fenced(state, |state| {
            self.prepare_prefix_reuse_unfenced(state, prefix)
        })
    }

    fn prefill(
        &self,
        state: &mut QwenState,
        prompt: &[Token],
        offset: usize,
        max_input_tokens: usize,
    ) -> Result<TextPrefillStep> {
        self.fenced(state, |state| {
            self.prefill_unfenced(state, prompt, offset, max_input_tokens)
        })
    }

    /// Gufo's fixed 2 GiB: with the host's 512 MiB the 27B's first requests
    /// after load grow the backing inside their queue time (serving against
    /// Gufo 0.36.0: time to first token +1.1 to +1.7 %, four concurrent
    /// requests +1.2 to +2.0 % per token; with 2 GiB -0.4 to +0.9 % and +0.5
    /// to +1.8 %), for 1.5 GiB more RAM held when idle.
    fn ram_cache_reserve_bytes(&self) -> Option<usize> {
        Some(2 << 30)
    }

    /// Gufo's 1 GiB: four concurrent requests capture more than 512 MiB
    /// between prefills, so with the host's 512 MiB their captures grow the
    /// backing on their own threads (serving against Gufo 0.36.0, paired
    /// rounds: four concurrent requests +1.1 % per token).
    fn ram_cache_short_grow_ahead_bytes(&self) -> Option<usize> {
        Some(1 << 30)
    }

    /// Each session owns its caches and recurrent state, and a stopped pass
    /// parks the scratch rows it carries, so the decode steps between
    /// groups, batched ones included, share no buffer with it
    /// (`TextSchedulingProfile` of the C++ runner).
    fn scheduling_profile(&self) -> TextSchedulingProfile {
        TextSchedulingProfile {
            pass_tokens: self.max_prompt_batch,
            max_layer_groups: MAX_PREFILL_LAYER_GROUPS,
            max_yield_decode_width: self.maximum_decode_batch_width(),
        }
    }

    /// A boundary joins the step only when at most one prefill unit follows
    /// it, which would otherwise run as a step of its own, unsplit beside
    /// decoders; a boundary with more after it still ends the step, where
    /// the scheduler admits prompts that arrived meanwhile. Nor does a step
    /// of one unit or less take one: the scheduler runs it unsplit, so
    /// joining the passes would only make decoders wait for both. The step
    /// ends a pass at the boundary and the capture reads the live state
    /// there, so it needs no checkpoint memory of its own.
    fn prefill_checkpoint_bytes(
        &self,
        state: &QwenState,
        prompt: &[Token],
        offset: usize,
        max_input_tokens: usize,
        boundary: usize,
    ) -> Result<Option<usize>> {
        let Some(end) = self.in_pass_end(state, prompt, offset, max_input_tokens) else {
            return Ok(None);
        };
        if boundary <= offset
            || boundary >= end
            || end - boundary > PREFILL_UNIT_TOKENS
            || end - offset <= PREFILL_UNIT_TOKENS
        {
            return Ok(None);
        }
        Ok(Some(0))
    }

    fn begin_prefill(
        &self,
        state: &mut QwenState,
        pass: TextPrefillPass<'_>,
    ) -> Result<TextPrefillProgress> {
        self.fenced(state, |state| self.begin_prefill_unfenced(state, pass))
    }

    /// Continues a paused pass, or after the cache captured an in-pass
    /// boundary, starts the next pass. Every transfer reading the boundary
    /// has settled by then, because the next pass overwrites the recurrent
    /// state in place.
    fn resume_prefill(&self, state: &mut QwenState) -> Result<TextPrefillProgress> {
        self.fenced(state, |state| self.resume_prefill_unfenced(state))
    }

    fn select_next(
        &self,
        state: &mut QwenState,
        sampler: &mut SamplerState,
    ) -> Result<TextDecodeSelection> {
        self.fenced(state, |state| self.select_next_unfenced(state, sampler))
    }

    fn advance(&self, state: &mut QwenState, token: Token) -> Result<()> {
        self.fenced(state, |state| self.advance_unfenced(state, token))
    }

    fn decode_step(
        &self,
        state: &mut QwenState,
        max_tokens: usize,
        sampler: &mut SamplerState,
    ) -> Result<TextDecodeStep> {
        self.fenced(state, |state| {
            self.decode_step_unfenced(state, max_tokens, sampler)
        })
    }

    /// Verification steps of two to eight speculative states in shared
    /// passes (`DecodeBatch`).
    fn decode_batch(
        &self,
        decodes: &mut [TextRunnerDecode<'_, QwenState, SamplerState>],
    ) -> Result<Vec<Result<TextDecodeStep>>> {
        for item in decodes.iter_mut() {
            item.state.component.fence.clear();
        }
        let result = self.decode_batch_unfenced(decodes);
        self.record_fences(decodes.iter_mut().map(|item| &mut *item.state));
        result
    }

    fn advance_batch(
        &self,
        advances: &mut [TextRunnerAdvance<'_, QwenState>],
    ) -> Result<Vec<Result<()>>> {
        for item in advances.iter_mut() {
            item.state.component.fence.clear();
        }
        let result = self.advance_batch_unfenced(advances);
        self.record_fences(advances.iter_mut().map(|item| &mut *item.state));
        result
    }

    fn checkpoint_position(&self, state: &QwenState) -> Result<usize> {
        Ok(state.position)
    }

    /// `CreateComponentCacheResources`: the HIP backing of the Qwen adapter.
    /// Qwen's 256-row chunks are small, so preservation submits a bounded
    /// group before waiting instead of synchronizing every half-MiB range.
    /// The slots pin nothing of their own: the prompt-feature capture is one
    /// buffer of the model.
    fn create_cache_resources(
        &self,
        ledger: &gufo_cache::ResourceLedger,
        ram_bytes: usize,
    ) -> Result<text::ComponentCacheResources<QwenState>> {
        let _ = ram_bytes;
        let adapter = QwenAdapter::new(
            self.exec.clone(),
            self.dflash.clone(),
            self.state_bytes,
            self.config.clone(),
            self.max_context,
            self.max_prompt_batch,
            self.component_identity.clone(),
            // `--draft-tokens` as configured, before the draft's block clamp
            // (`QwenDFlashGpuDraftConfig::max_draft_tokens`).
            self.dflash
                .as_ref()
                .map_or(0, |dflash| dflash.max_draft_tokens),
        )
        .map_err(Error::invalid)?;
        let adapter: Arc<dyn gufo_cache::Adapter<Slot = QwenState>> = Arc::new(adapter);
        let hooks = text::component_cache_hooks();
        let mut resources =
            gufo_hip::cache_backing::component_cache_resources(adapter, ledger, hooks)?;
        resources.reassignment_batch_size = 16;
        Ok(resources)
    }

    /// `ReconcileComponentState`: the restored position; a partial prefill
    /// computes its frontier from the suffix.
    fn reconcile_state(&self, state: &mut QwenState, position: usize) -> Result<()> {
        self.fenced(state, |state| {
            self.reconcile_state_unfenced(state, position)
        })
    }

    fn has_decode_frontier(&self, state: &QwenState) -> bool {
        state.frontier.is_some() && (state.logits_valid() || !state.frontier_logits.is_empty())
    }

    /// `PrepareCancellation`: returns to the frontier before an unfinished
    /// verification; its tokens become pending again.
    fn prepare_cancellation(&self, state: &mut QwenState) -> Result<()> {
        self.fenced(state, |state| self.prepare_cancellation_unfenced(state))
    }
}
/// The runner calls on states, between clearing their capture fences and
/// recording them again (`continuation::CaptureFence`): every trait method
/// that may queue work for a state goes through [`QwenRunner::fenced`] or
/// [`QwenRunner::record_fences`].
impl QwenRunner {
    fn fenced<T>(&self, state: &mut QwenState, run: impl FnOnce(&mut QwenState) -> T) -> T {
        state.component.fence.clear();
        let result = run(state);
        self.record_fences(std::iter::once(state));
        result
    }

    /// Fences everything queued so far for `states`; a fence that cannot be
    /// recorded stays clear, so its capture waits behind the lock instead.
    fn record_fences<'a>(&self, states: impl Iterator<Item = &'a mut QwenState>) {
        let exec = self.exec();
        for state in states {
            if state.component.fence.record(&exec).is_err() {
                state.component.fence.clear();
            }
        }
    }

    fn set_prompt_context_unfenced(
        &self,
        state: &mut QwenState,
        context: Option<&Arc<ImageContext>>,
    ) -> Result<()> {
        let exec = self.exec();
        self.reset_if_pending(&exec.model, state)?;
        exec.model
            .configure_vision(
                &mut state.session,
                context.map(|c| Arc::clone(&c.prompt)),
                self.vision.clone(),
            )
            .map_err(Error::invalid)
    }

    fn preview_first_token_unfenced(
        &self,
        state: &mut QwenState,
        sampler: &mut SamplerState,
    ) -> Result<Option<TextDecodeSelection>> {
        self.select_next(state, sampler).map(Some)
    }

    fn prepare_prefix_reuse_unfenced(&self, state: &mut QwenState, prefix: &[Token]) -> Result<()> {
        if state.position != prefix.len() || state.frontier.is_none() {
            return Err(Error::logic(
                "Qwen retained prefix does not match its target state",
            ));
        }
        if let Some(verifier) = state.verifier.as_mut() {
            verifier.begin_request();
            state.sequence.clear();
            state.sequence.extend_from_slice(prefix);
            // Verification's frontier may be a sampled draw. A new request
            // selects from its distribution again, including when it
            // switches to greedy or omits the published pending token.
            if !state.resume_tokens.is_empty() && !state.frontier_logits.is_empty() {
                let mut greedy = SamplerState::new(SamplingConfig::default(), &[])?;
                state.frontier = Some(greedy.sample(&state.frontier_logits)?);
            }
        }
        state.frontier_published = false;
        state.rollback_position = None;
        Ok(())
    }

    fn prefill_unfenced(
        &self,
        state: &mut QwenState,
        prompt: &[Token],
        offset: usize,
        max_input_tokens: usize,
    ) -> Result<TextPrefillStep> {
        match self.start_prefill(state, prompt, offset, max_input_tokens, 1)? {
            TextPrefillProgress::Done(step) => Ok(step),
            // Rolled back to its entry, which stays valid.
            TextPrefillProgress::Interrupted => Err(Error::runtime("Qwen prefill cancelled")),
            _ => Err(Error::logic("Qwen prefill stopped without a layer group")),
        }
    }

    fn begin_prefill_unfenced(
        &self,
        state: &mut QwenState,
        pass: TextPrefillPass<'_>,
    ) -> Result<TextPrefillProgress> {
        if !pass.boundaries.is_empty() {
            return self.begin_in_pass(state, pass);
        }
        self.start_prefill(
            state,
            pass.prompt,
            pass.offset,
            pass.max_input_tokens,
            pass.layer_groups,
        )
    }

    fn resume_prefill_unfenced(&self, state: &mut QwenState) -> Result<TextPrefillProgress> {
        if let Some(paused) = state.paused.take() {
            let progress = {
                let mut exec = self.exec();
                self.run_prefill(&mut exec, state, paused)
            };
            return self.in_pass_progress(state, progress);
        }
        let step = state
            .in_pass
            .as_mut()
            .filter(|step| step.at_boundary)
            .ok_or_else(|| Error::logic("Qwen state has no paused prefill pass"))?;
        step.at_boundary = false;
        step.pass += 1;
        if state.component.pending() {
            state.in_pass = None;
            return Err(Error::logic(
                "Qwen in-pass capture returned with pending copies",
            ));
        }
        self.start_in_pass(state)
    }

    fn select_next_unfenced(
        &self,
        state: &mut QwenState,
        sampler: &mut SamplerState,
    ) -> Result<TextDecodeSelection> {
        state.check_running()?;
        let (token, logprobs) = {
            let model = &mut self.exec().model;
            let token = Self::select_frontier(model, state, sampler)?;
            (
                token,
                Self::frontier_logprobs(model, state, token, sampler)?,
            )
        };
        if state.stop_at_eos && self.stop_tokens().contains(token) {
            return Ok(TextDecodeSelection {
                stop: true,
                token,
                piece: Vec::new(),
                logprobs,
            });
        }
        // Keep the selected token apart from the argmax frontier: sampled
        // cancellation and prompt snapshot restore must not replace it.
        state.set_pending_token(Some(token));
        Ok(TextDecodeSelection {
            stop: false,
            token,
            piece: self.tokenizer.decode(&[token]),
            logprobs,
        })
    }

    fn advance_unfenced(&self, state: &mut QwenState, token: Token) -> Result<()> {
        state.check_running()?;
        if state.verifier.is_some() {
            return Err(Error::logic(
                "Qwen DFlash decoding requires a multi-token decode step",
            ));
        }
        if state.frontier.is_none() {
            return Err(Error::logic("Qwen decode state has no retained frontier"));
        }
        if state.position >= self.max_context as usize {
            return Err(Error::length(TOKEN_BEYOND_CONTEXT));
        }
        let position =
            u32::try_from(state.position).map_err(|_| Error::length(TOKEN_BEYOND_CONTEXT))?;
        continuation::guard_writes(state, state.position, state.position + 1)?;
        let frontier = self
            .exec()
            .model
            .forward_token(&mut state.session, token, position, true)
            .map_err(engine)?
            .ok_or_else(|| Error::runtime("decode returned no token"))?;
        state.position += 1;
        state.logits_valid = true;
        state.set_frontier(frontier);
        Ok(())
    }

    fn decode_step_unfenced(
        &self,
        state: &mut QwenState,
        max_tokens: usize,
        sampler: &mut SamplerState,
    ) -> Result<TextDecodeStep> {
        state.check_running()?;
        if state.verifier.is_none() {
            return default_decode_step(self, state, max_tokens, sampler);
        }
        self.decode_speculative(state, max_tokens, sampler)
    }

    fn reconcile_state_unfenced(&self, state: &mut QwenState, position: usize) -> Result<()> {
        state.position = position;
        if state.frontier.is_none() {
            state.set_frontier(0);
        }
        Ok(())
    }

    fn prepare_cancellation_unfenced(&self, state: &mut QwenState) -> Result<()> {
        let Some(rollback) = state.rollback_position else {
            return Ok(());
        };
        if state.rollback_tokens.is_empty()
            || state.rollback_tokens.len() > MAX_RESUME_TOKENS
            || state.rollback_logits.is_empty()
        {
            return Err(Error::logic(
                "Qwen cancelled verification has no exact frontier",
            ));
        }
        // Verification already saved the target state; its features are
        // still pending in the draft.
        let exec = self.exec();
        let position = u32::try_from(rollback)
            .map_err(|_| Error::length("token position exceeds the GPU context length"))?;
        state
            .verifier()?
            .draft_mut()
            .discard_pending(position)
            .map_err(engine)?;
        exec.model
            .restore_state(&mut state.session)
            .map_err(engine)?;
        state.position = rollback;
        state.logits_valid = false;
        state.sequence.resize(rollback, 0);
        state.frontier_logits = std::mem::take(&mut state.rollback_logits);
        let mut greedy = SamplerState::new(SamplingConfig::default(), &[])?;
        state.frontier = Some(greedy.sample(&state.frontier_logits)?);
        state.frontier_published = false;
        state.resume_tokens = std::mem::take(&mut state.rollback_tokens);
        state.rollback_position = None;
        Ok(())
    }

    fn decode_batch_unfenced(
        &self,
        decodes: &mut [TextRunnerDecode<'_, QwenState, SamplerState>],
    ) -> Result<Vec<Result<TextDecodeStep>>> {
        for decode in decodes.iter_mut() {
            decode.state.check_running()?;
        }
        if self.dflash.is_none()
            || decodes.len() < 2
            || decodes.len() > self.maximum_decode_batch_width()
        {
            return Ok(default_decode_batch(self, decodes));
        }
        let mut steps: Vec<TextDecodeStep> =
            decodes.iter().map(|_| TextDecodeStep::default()).collect();
        let mut samplers: Vec<SamplerState> = decodes.iter().map(|d| d.sampler.clone()).collect();
        let mut ready = vec![false; decodes.len()];
        for decode in decodes.iter_mut() {
            let position = decode.state.position;
            continuation::guard_writes(decode.state, position, position + MAX_WIDE_VERIFY_ROWS)?;
            decode.state.logits_valid = false;
        }
        let mut exec = self.exec();
        for (index, decode) in decodes.iter_mut().enumerate() {
            ready[index] = self.prepare_speculative_decode(
                &mut exec.model,
                decode.state,
                decode.max_tokens,
                &mut samplers[index],
                &mut steps[index],
            )?;
        }
        // A single step verifies like `decode_step`; several fail in the
        // batched verification at the end of a context.
        let verifying = ready.iter().filter(|&&r| r).count();
        if decodes
            .iter()
            .zip(&ready)
            .any(|(d, &r)| r && d.state.position >= self.max_context as usize)
        {
            return Err(Error::length(if verifying == 1 {
                TOKEN_BEYOND_CONTEXT
            } else {
                VERIFICATION_BEYOND_CONTEXT
            }));
        }
        let verified = {
            let mut requests = Vec::with_capacity(decodes.len());
            for (((decode, sampler), step), &ready) in decodes
                .iter_mut()
                .zip(samplers.iter_mut())
                .zip(&steps)
                .zip(&ready)
            {
                if ready {
                    requests.push(decode.state.verification_request(
                        decode.max_tokens - step.selections.len(),
                        sampler,
                        self.stop_tokens(),
                    )?);
                }
            }
            let mut spec = self.spec(&mut exec)?;
            Verifier::verify_batch(&mut spec, &mut requests).map_err(engine)?
        };
        let mut verified = verified.into_iter();
        for (index, decode) in decodes.iter_mut().enumerate() {
            if !ready[index] {
                continue;
            }
            let verification = verified.next().ok_or_else(|| {
                Error::runtime("target returned an incomplete verification batch")
            })?;
            self.finish_speculative_decode(
                decode.state,
                verification,
                &mut samplers[index],
                &mut steps[index],
            )?;
        }
        for (decode, sampler) in decodes.iter_mut().zip(&samplers) {
            decode.sampler.set_rng_state(sampler.rng_state());
        }
        Ok(steps.into_iter().map(Ok).collect())
    }

    fn advance_batch_unfenced(
        &self,
        advances: &mut [TextRunnerAdvance<'_, QwenState>],
    ) -> Result<Vec<Result<()>>> {
        for advance in advances.iter() {
            advance.state.check_running()?;
        }
        if self.dflash.is_some() {
            return Err(Error::logic(
                "Qwen DFlash sessions do not support batch advance",
            ));
        }
        if advances.len() < 2 || advances.len() > 8 {
            return Err(Error::invalid(
                "Qwen batched decode requires two to eight sessions",
            ));
        }
        for advance in advances.iter() {
            let position = advance.state.position;
            continuation::guard_writes(advance.state, position, position + 1)?;
        }
        let mut items = Vec::with_capacity(advances.len());
        for advance in advances.iter_mut() {
            let state = &mut *advance.state;
            if state.frontier.is_none() {
                return Err(Error::logic("Qwen batched state has no retained frontier"));
            }
            if state.position >= self.max_context as usize {
                return Err(Error::length(
                    "token position exceeds a batched Qwen session context",
                ));
            }
            let position = u32::try_from(state.position).map_err(|_| {
                Error::length("token position exceeds a batched Qwen session context")
            })?;
            items.push((&mut state.session, advance.token, position));
        }
        let frontiers = self
            .exec()
            .model
            .forward_token_batch(&mut items)
            .map_err(engine)?;
        drop(items);
        if frontiers.len() != advances.len() {
            return Err(Error::runtime(
                "Qwen batched decode returned an invalid frontier count",
            ));
        }
        for (advance, frontier) in advances.iter_mut().zip(frontiers) {
            advance.state.position += 1;
            advance.state.logits_valid = true;
            advance.state.set_frontier(frontier);
        }
        Ok(advances.iter().map(|_| Ok(())).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The Qwen3.8 27B shapes.
    fn config() -> ModelConfig {
        ModelConfig {
            architecture: "qwen35".into(),
            model_name: String::new(),
            num_layers: 64,
            hidden_size: 5120,
            intermediate_size: 17408,
            num_attention_heads: 24,
            num_key_value_heads: 4,
            head_dim: 256,
            vocab_size: 248_320,
            context_length: 262_144,
            full_attention_interval: 4,
            mtp_num_layers: 0,
            ssm_conv_kernel: 4,
            ssm_state_size: 128,
            ssm_group_count: 16,
            ssm_time_step_rank: 48,
            ssm_inner_size: 6144,
            rotary_dim: 64,
            rope_theta: 1e7,
        }
    }

    /// A wide copy claims only the slots its ring adds (about 91 MiB per
    /// 27B session at 64 rows), and the copy width narrows by halves until
    /// the sessions fit, never below an ordinary verification's rows;
    /// without a free figure it stays.
    #[test]
    fn copy_rows_narrow_until_sessions_fit() {
        let config = config();
        assert_eq!(wide_copy_bytes(&config, SSM_REPLAY_CAPACITY as u32), 0);
        assert_eq!(wide_copy_bytes(&config, 9), wide_copy_bytes(&config, 16));
        let wide = wide_copy_bytes(&config, 64);
        assert_eq!(wide, 48 * 48 * (10240 + 96) * 4);
        assert!(wide > wide_copy_bytes(&config, 32));
        assert_eq!(copy_rows_for(&config, 4, 1000, 24, 0, None), 64);
        assert_eq!(
            copy_rows_for(&config, 4, 1000, 24, 0, Some(4 * (1024 + wide))),
            64
        );
        assert_eq!(
            copy_rows_for(&config, 4, 1000, 24, 0, Some(4 * (1024 + wide) - 1)),
            32
        );
        assert_eq!(
            copy_rows_for(&config, 4, 1000, 24, 0, Some(0)),
            SSM_REPLAY_CAPACITY as u32
        );
    }

    /// When no width fits every session at full context but the sessions
    /// may share their K/V, the widest width that allows sharing stays
    /// (`CreateQwenTextRunner`).
    #[test]
    fn copy_rows_keep_the_widest_width_that_shares() {
        let config = config();
        let wide = wide_copy_bytes(&config, 64);
        // Two sessions fit at full context at the widest width; four share.
        let free = Some(2 * (11 * wide + 24));
        assert_eq!(copy_rows_for(&config, 4, 10 * wide, 24, 9 * wide, free), 64);
        // Without demand-mapped K/V nothing is shared: the narrowest width.
        assert_eq!(
            copy_rows_for(&config, 4, 10 * wide, 24, 0, free),
            SSM_REPLAY_CAPACITY as u32
        );
    }
}
