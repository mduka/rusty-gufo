//! The serving runner of Qwen3.8-Flash-Next, a port of
//! `QwenFlashNextTextRunner` (`src/cli/serve/inference_backend.cpp`): one
//! engine session per request, prefill through prompt sync, MTP decode
//! steps (batched across requests). The component cache's adapter
//! (`continuation.rs`) creates the states and moves their components.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use gufo_core::gguf::{Gguf, open_error};
use gufo_core::gguf_identity;
use gufo_core::json_constraint::{ConstraintVocabulary, ToolFormat};
use gufo_core::qwen_tokenizer::QwenTokenizer;
use gufo_core::sampling::{SamplerState, SamplingConfig, collect_logprobs};
use gufo_core::text::{
    self, CancellationCheck, ChatRequest, Error, InitialOutputState, ReasoningTags, Result,
    TextDecodeSelection, TextDecodeStep, TextExecutionPlan, TextModelRunner, TextPrefillPass,
    TextPrefillProgress, TextPrefillStep, TextPreparedPrompt, TextRunnerAdvance,
    TextRunnerCapabilities, TextRunnerDecode, TextRunnerDescriptor, TextRunnerMeasuredResources,
    TextRunnerNgramRows, TextRunnerResourceClaim, TextSchedulingProfile, Token,
};
use gufo_hip::{DeviceProbe, DeviceProbeStatus};
use gufo_qwen::chat_template::{
    ChatTemplate, is_qwen38_named, render_and_tokenize, render_request, request_options,
    request_tools,
};
use gufo_qwen::vision::{Encoder, ImageCache, ImageContext, count_request_tokens, prepare_request};

use crate::checkpoint::MAX_PASS_CHECKPOINTS;
use crate::continuation::{self, ComponentSlot, FlashNextAdapter, WriteFloor};
use crate::engine::{
    AdvanceRequest, DecodeRequest, DecodeResult, Model, ModelOptions, PausedSync, PrefillSteps,
    ReachedBoundary, Session, Snapshotter, SyncProgress,
};
use crate::executor::SessionMode;
use crate::rope_scaling::{resolve_rope_scaling, rope_position_policy};
use crate::weights::GgufFiles;

static NEXT_RUNNER: AtomicU64 = AtomicU64::new(1);

pub struct RunnerOptions {
    pub model_path: PathBuf,
    pub max_context: u32,
    /// A disk cache: the component identity fingerprints the artifacts.
    pub persistence: bool,
    pub mtp: Option<MtpOptions>,
    /// Serving sessions, the cost model's fixed concurrency (1..=8).
    pub sessions: usize,
    /// `--mmproj`: the vision sidecar; without it the canonical one next to
    /// the model serves images when present.
    pub vision_model_path: Option<PathBuf>,
    /// `--enable-yarn`: YaRN, required for (and only accepted with) a
    /// `max_context` above the native one; each session scales only past the
    /// native context.
    pub enable_yarn: bool,
}

/// The native context of the Flash-Next artifact at `path`, read from its
/// header before any weights load; 0 when unknown.
pub fn native_context(path: &Path) -> u32 {
    let Ok(file) = gufo_hip::MappedFile::open(path) else {
        return 0;
    };
    Gguf::parse(file.bytes())
        .ok()
        .and_then(|gguf| gguf.u32("qwen4exp.context_length"))
        .unwrap_or(0)
}

/// MTP speculation (`TextSpeculativeConfig` with the MTP backend).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MtpOptions {
    pub model_path: PathBuf,
    pub max_draft_tokens: u32,
}

/// Whether the model at `path` is a Flash-Next (`qwen4exp`) artifact; its
/// chat template is checked when the runner loads.
pub fn supports(path: &Path) -> bool {
    let Ok(file) = gufo_hip::MappedFile::open(path) else {
        return false;
    };
    Gguf::parse(file.bytes())
        .is_ok_and(|gguf| gguf.string("general.architecture") == Some(b"qwen4exp"))
}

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

pub struct FlashNextRunner {
    /// Tells a lost GPU context from an ordinary failure.
    device_probe: DeviceProbe,
    /// Shared with the component cache's adapter.
    exec: Arc<Mutex<Model>>,
    /// Sizes in-pass checkpoints without the model lock.
    snapshots: Snapshotter,
    tokenizer: QwenTokenizer,
    /// Hashes the sidecar for image prompts on HTTP threads.
    vision: Option<Arc<Encoder>>,
    /// Decoded and resized images of earlier requests.
    image_cache: ImageCache,
    name: String,
    max_context: u32,
    use_mtp: bool,
    prefill_capacity: usize,
    /// How steps are cut into passes, narrow or wide, planned without the
    /// model lock; also releases the wide pass scratch at idle.
    steps: PrefillSteps,
    /// Positions a prompt continues exactly from: one selection block.
    prefill_alignment: usize,
    resident_bytes: usize,
    state_bytes: usize,
    /// The part of `state_bytes` in demand-mapped K/V regions
    /// (`DemandMappedBytes`); zero without demand mapping.
    demand_mapped_bytes: usize,
    deferred_bytes: usize,
    expanded_q8_0: usize,
    /// The component cache's model identity (`component_identity_`).
    component_identity: Vec<u8>,
    /// Sessions take the YaRN factor their positions need.
    dynamic_yarn: bool,
}

/// A request's session and its checkpoint (`QwenFlashNextTextRunnerState`).
pub struct FlashNextState {
    pub(crate) session: Session,
    position: usize,
    /// `Invalidate` resets the device state before the next use.
    reset_pending: bool,
    /// The pending reset keeps the MTP scratch and graphs: the session was
    /// healthy when the cache reassigned it.
    reuse_mtp: bool,
    /// False for an `ignore_eos` request.
    stop_at_eos: bool,
    /// A prefill step waiting between two layer groups; the state takes no
    /// other work until it ends.
    paused: Option<PausedPrefill>,
    /// The component cache's side of the state.
    pub(crate) component: ComponentSlot,
}

impl FlashNextState {
    pub(crate) fn new(session: Session) -> Self {
        Self {
            session,
            position: 0,
            reset_pending: false,
            reuse_mtp: false,
            stop_at_eos: true,
            paused: None,
            component: ComponentSlot::default(),
        }
    }

    /// The engine session (logits and statistics for checks).
    pub fn session(&self) -> &Session {
        &self.session
    }

    /// A prefill step waits between two layer groups.
    pub(crate) fn paused_pass(&self) -> bool {
        self.paused.is_some()
    }

    /// The in-pass boundary the cache captures while a paused prefill step
    /// waits at it.
    pub(crate) fn boundary(&self) -> Option<&ReachedBoundary> {
        let index = self.component.boundary()?;
        self.paused.as_ref()?.sync.reached().get(index)
    }

    /// The runner's side of an emptied slot: no position, no pending step.
    pub(crate) fn clear_for_reuse(&mut self) {
        self.paused = None;
        self.position = 0;
        self.reset_pending = false;
        self.reuse_mtp = false;
    }
}

/// Beside decoders, prompts keep the 4,096-row pass and split it into layer
/// groups: one pass takes about 2.1 s, a decode step about 34 ms.
const MAX_PREFILL_LAYER_GROUPS: usize = 8;
/// Every batched plan between layer groups stays below the rows a stopped
/// pass parks, so each round decodes all decoders at once rather than one
/// in turn.
const MAX_BATCH_WIDTH: usize = 8;

/// A prefill step stopped between two layer groups (#1042), with what ends
/// the step after its pass.
struct PausedPrefill {
    sync: PausedSync,
    step: PrefillStep,
}

/// A step whose writes a cache slot guards ([`FlashNextRunner::guard_step`]).
#[derive(Clone, Copy)]
enum Step<'a> {
    /// A prefill step syncing the session to this prompt prefix.
    Prefill(&'a [i32]),
    /// A decode step of at most this many tokens.
    Decode(usize),
    /// One appended token.
    Advance,
}

/// What a prefill step consumes and returns.
#[derive(Clone, Copy)]
struct PrefillStep {
    consumed: usize,
    next: usize,
    decode_ready: bool,
}

/// Refuses work on a state whose prefill step waits between layer groups.
fn check_running(state: &FlashNextState) -> Result<()> {
    match state.paused {
        Some(_) => Err(Error::logic(
            "Qwen3.8-Flash-Next state has a paused prefill pass",
        )),
        None => Ok(()),
    }
}

impl text::TextRunnerState for FlashNextState {
    fn invalidate(&mut self) {
        // Transfers reading an exposed in-pass boundary settle before the
        // paused pass and its checkpoint storage go.
        self.component.set_boundary(None);
        self.paused = None;
        self.session.set_cancellation_check(None);
        if self.component.is_guarded() {
            // The cache's slot is emptied now, so its positions are those of
            // an empty session; a refusal (a pending transfer) leaves the
            // cache to retry.
            let _ = crate::continuation::invalidate_slot(self);
            self.position = 0;
            return;
        }
        // A healthy slot is reassigned without rebuilding its MTP graphs
        // (`ContinuationAdapter::Invalidate`).
        if !self.reset_pending {
            self.reuse_mtp = self.session.is_valid();
        }
        self.reset_pending = true;
        self.position = 0;
    }

    fn set_cancellation_check(&mut self, check: Option<CancellationCheck>) {
        self.session.set_cancellation_check(check);
    }

    fn set_stop_at_eos(&mut self, stop_at_eos: bool) -> Result<()> {
        self.stop_at_eos = stop_at_eos;
        Ok(())
    }

    fn measured_resources(&self) -> TextRunnerMeasuredResources {
        TextRunnerMeasuredResources {
            per_request_state_bytes: Some(self.session.allocated_bytes()),
            temporary_scratch_bytes: Some(0),
        }
    }

    /// The account every K/V region of the session charges (Gufo #715);
    /// `None` without demand mapping.
    fn state_account(&self) -> Option<Arc<gufo_mem::StateAccount>> {
        self.session
            .native()
            .attention
            .iter()
            .flatten()
            .find_map(|layer| layer.k_cache.state_region()?.account().cloned())
    }
}

impl FlashNextRunner {
    /// The HIP cache backing of the Flash-Next adapter; with `transfers`,
    /// its native streams and leases (`CreateCacheResources`).
    fn cache_resources(
        &self,
        ledger: &gufo_cache::ResourceLedger,
        transfers: Option<gufo_cache::resources::ComponentTransferPlan>,
    ) -> Result<text::ComponentCacheResources<FlashNextState>> {
        let adapter = FlashNextAdapter::new(
            self.exec.clone(),
            self.use_mtp,
            self.max_context,
            self.component_identity.clone(),
        )
        .map_err(Error::invalid)?;
        let adapter: Arc<dyn gufo_cache::Adapter<Slot = FlashNextState>> = Arc::new(adapter);
        let mut hooks = text::component_cache_hooks();
        if let Some(plan) = transfers {
            hooks.transfer_streams = plan.native_streams;
            hooks.transfer_leases = plan.leases;
        }
        Ok(gufo_hip::cache_backing::component_cache_resources(
            adapter, ledger, hooks,
        )?)
    }

    /// The committed tokens of an engine step with their log probabilities
    /// (`ResolveStepTokens`).
    fn step_selections(&self, decoded: &mut DecodeResult) -> Vec<TextDecodeSelection> {
        let mut logprobs = std::mem::take(&mut decoded.logprobs).into_iter();
        decoded
            .tokens
            .iter()
            .map(|&t| TextDecodeSelection {
                stop: false,
                token: t as Token,
                piece: self.piece(t),
                logprobs: logprobs.next(),
            })
            .collect()
    }

    /// The vision encoder, when the model serves images.
    pub fn vision_encoder(&self) -> Option<&Encoder> {
        self.vision.as_deref()
    }

    pub fn load(options: &RunnerOptions) -> Result<Self> {
        if options.sessions == 0 {
            return Err(Error::invalid("HTTP session count must be at least one"));
        }
        {
            let path = &options.model_path;
            let file =
                gufo_hip::MappedFile::open(path).map_err(|e| engine(open_error(path, &e)))?;
            let gguf = Gguf::parse(file.bytes()).map_err(engine)?;
            ChatTemplate::validate_gguf(&gguf, is_qwen38_named(&gguf)).map_err(|e| {
                Error::invalid(format!("Unsupported Qwen3.8-Flash-Next chat template: {e}"))
            })?;
        }
        if let Some(mtp) = &options.mtp
            && mtp.max_draft_tokens == 0
        {
            return Err(Error::invalid(
                "Flash-Next MTP requires a positive draft limit and --min-draft-tokens 1",
            ));
        }
        let decode_concurrency = options.sessions.clamp(1, 8) as u32;
        // YaRN changes sessions that grow past the native context, so a
        // context above it needs --enable-yarn; checked before any weights
        // load.
        let native = native_context(&options.model_path);
        let rope_scaling = resolve_rope_scaling(options.max_context, native, options.enable_yarn)
            .map_err(Error::invalid)?;
        let mut model = Model::load(
            &options.model_path,
            ModelOptions {
                rope_scaling,
                max_context: options.max_context,
                mtp_model_path: options.mtp.as_ref().map(|m| m.model_path.clone()),
                max_draft_tokens: options
                    .mtp
                    .as_ref()
                    .map_or(crate::policy::MAX_DRAFT_TOKENS, |m| m.max_draft_tokens),
                decode_concurrency,
                vision_model_path: options.vision_model_path.clone(),
            },
        )
        .map_err(|e| engine(format!("Failed to create Qwen3.8-Flash-Next model: {e}")))?;
        let use_mtp = options.mtp.is_some();
        let max_draft_tokens = options.mtp.as_ref().map_or(0, |m| m.max_draft_tokens);
        let id = NEXT_RUNNER.fetch_add(1, Ordering::Relaxed);
        // The model's identity for the component cache: its artifacts' for
        // a disk tier, this process's otherwise.
        let mut component_identity = continuation::process_identity(
            id,
            options.max_context,
            use_mtp,
            max_draft_tokens,
            decode_concurrency,
        );
        if options.persistence {
            // A split artifact is identified by all its shards, in order.
            let fingerprint = |label: &str, path: &Path| {
                GgufFiles::open(path)
                    .and_then(|files| gguf_identity::identity_hex(&files.paths))
                    .map_err(|e| engine(format!("Failed to fingerprint {label} GGUF: {e}")))
            };
            let artifact = fingerprint("Qwen3.8-Flash-Next", &options.model_path)?;
            let draft = match &options.mtp {
                Some(mtp) => Some(fingerprint("Qwen3.8-Flash-Next MTP", &mtp.model_path)?),
                None => None,
            };
            component_identity = continuation::compatibility_identity(
                &artifact,
                draft.as_deref().unwrap_or_default(),
                use_mtp,
                options.max_context,
                max_draft_tokens,
                decode_concurrency,
                &rope_position_policy(&model.config().rope_scaling),
            )
            .map_err(Error::invalid)?;
        }
        let mode = if use_mtp {
            SessionMode::Speculative
        } else {
            SessionMode::Autoregressive
        };
        Ok(Self {
            device_probe: DeviceProbe::new().map_err(|e| engine(format!("device probe: {e}")))?,
            snapshots: model.snapshotter().map_err(engine)?,
            tokenizer: model.tokenizer().clone(),
            vision: model.vision_encoder().cloned(),
            image_cache: ImageCache::default(),
            name: model.name().to_string(),
            max_context: options.max_context,
            use_mtp,
            prefill_capacity: model.prefill_capacity() as usize,
            steps: model.prefill_steps(),
            prefill_alignment: model.config().compress_ratio.max(1) as usize,
            resident_bytes: model.resident_bytes(),
            state_bytes: model.session_bytes(mode, options.max_context),
            demand_mapped_bytes: model
                .executor()
                .demand_mapped_bytes(mode, options.max_context),
            deferred_bytes: model.deferred_scratch_bytes(),
            expanded_q8_0: model.expanded_q8_0_tensors(),
            component_identity,
            dynamic_yarn: model.dynamic_yarn(),
            exec: Arc::new(Mutex::new(model)),
        })
    }

    /// Trunk tensors stored as Q8_0 that the official GGUF keeps in F32,
    /// expanded to F32 at load ([`Model::expanded_q8_0_tensors`]).
    pub fn expanded_q8_0_tensors(&self) -> usize {
        self.expanded_q8_0
    }

    /// The engine model the runner shares with its cache adapter, for
    /// checks that drive a slot's session on the engine directly
    /// ([`FlashNextAdapter::unguarded_session`]).
    pub fn model(&self) -> &Arc<Mutex<Model>> {
        &self.exec
    }

    fn exec(&self) -> MutexGuard<'_, Model> {
        self.exec.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn piece(&self, token: i32) -> Vec<u8> {
        self.tokenizer.decode(&[token as Token])
    }

    fn is_stop(&self, token: i32) -> bool {
        let stops = self.tokenizer.stop_tokens();
        u32::try_from(token).is_ok_and(|token| stops.contains(token))
    }

    /// Resets an invalidated state before it runs again; refuses a state
    /// whose prefill step waits between layer groups.
    fn ready(&self, model: &mut Model, state: &mut FlashNextState) -> Result<()> {
        check_running(state)?;
        if std::mem::take(&mut state.reset_pending) {
            if std::mem::take(&mut state.reuse_mtp) {
                model.reset_reusing_mtp(&mut state.session);
            } else {
                model.reset(&mut state.session);
            }
        }
        Ok(())
    }

    /// Guards the rows the next step of a cache slot may write, before the
    /// step takes the model lock (the adapter needs it to copy rows out):
    /// every row when the step resets the session (a pending reset, a failed
    /// session, or a `prompt` the session's tokens do not begin), else those
    /// from the frontier.
    fn guard_step(&self, state: &FlashNextState, step: Step<'_>) -> Result<()> {
        if !state.component.is_guarded() {
            return Ok(());
        }
        let session = &state.session;
        let mut resets = state.reset_pending
            || !session.is_valid()
            || matches!(step, Step::Prefill(prompt) if !prompt.starts_with(session.tokens()));
        // A YaRN factor change re-rotates every key row.
        if !resets && self.dynamic_yarn {
            let model = self.exec();
            let end = match step {
                Step::Prefill(prompt) => prompt.len(),
                Step::Decode(max_tokens) => model.decode_end(session, max_tokens),
                Step::Advance => session.tokens().len() + 1,
            };
            resets = model.rerotates(session, end);
        }
        if resets {
            continuation::guard_all(state)
        } else {
            continuation::guard_writes(state, WriteFloor::frontier(state.session.native()))
        }
    }

    /// One prefill step (`Prefill`; with boundaries `PrefillThrough`) as
    /// passes split into `pass.layer_groups` layer groups; one runs them
    /// through. A cache slot's step with boundaries
    /// (ascending, past the frontier) stops after each pass that reached
    /// some and exposes them one by one ([`TextPrefillProgress::Boundary`]):
    /// the cache captures the slot there, and `resume_prefill` goes on.
    fn start_prefill(
        &self,
        state: &mut FlashNextState,
        pass: TextPrefillPass<'_>,
    ) -> Result<TextPrefillProgress> {
        check_running(state)?;
        let TextPrefillPass {
            prompt,
            offset,
            max_input_tokens,
            boundaries,
            layer_groups,
            lookahead,
            ..
        } = pass;
        // Component boundaries (`PrefillThrough` with a consumer) pause the
        // step at each.
        let in_pass = !boundaries.is_empty();
        if in_pass && !state.component.is_guarded() {
            return Err(Error::logic("invalid component in-pass checkpoint request"));
        }
        if offset != state.position {
            return Err(Error::logic(
                "Qwen3.8-Flash-Next prefill offset does not match retained state",
            ));
        }
        let remaining = prompt.len().saturating_sub(offset);
        if remaining == 0 {
            return Err(Error::logic(
                "Qwen3.8-Flash-Next prefill has no remaining input",
            ));
        }
        // A wide pass when the budget allows one and the host can spare its
        // scratch (`StepCapacity`, `StepThrough` for an in-pass step).
        let consumed = self.step_tokens(
            offset,
            max_input_tokens,
            remaining,
            if in_pass {
                self.steps.step_through(remaining, max_input_tokens)
            } else {
                self.steps.step_capacity(remaining, max_input_tokens)
            },
        );
        // The next step most likely takes the same budget: its n-gram rows
        // are read during this one and used only if it does. A step ending
        // at a cache frontier continues into the host's lookahead.
        let next = offset + consumed;
        let rest = if next == prompt.len() {
            lookahead
        } else {
            &prompt[next..]
        };
        let following = engine_tokens(&rest[..self.prefill_budget(max_input_tokens, rest.len())])?;
        let prefix = engine_tokens(&prompt[..next])?;
        let step = PrefillStep {
            consumed,
            next,
            decode_ready: next == prompt.len(),
        };
        self.guard_step(state, Step::Prefill(&prefix))?;
        let groups = layer_groups.max(1);
        let progress = {
            let mut model = self.exec();
            self.ready(&mut model, state)?;
            if in_pass {
                model.begin_sync_paused(&mut state.session, &prefix, &following, boundaries, groups)
            } else {
                model.begin_sync(&mut state.session, &prefix, &following, &[], groups)
            }
        };
        self.prefill_progress(state, progress, step)
    }

    /// Prompt tokens one prefill step takes from `offset` (`StepTokens`):
    /// at most `budget`, `remaining` and `capacity`. A step the capacity ends
    /// before the prompt stops on a selection block (`prefill_alignment`),
    /// as the pool ends budget-limited ones, so the next step continues the
    /// prompt exactly from an unaligned reused frontier too.
    fn step_tokens(
        &self,
        offset: usize,
        budget: usize,
        remaining: usize,
        capacity: usize,
    ) -> usize {
        let mut count = budget.min(remaining).min(capacity);
        let over = (offset + count) % self.prefill_alignment;
        if count < remaining && count > over {
            count -= over;
        }
        count
    }

    /// Prompt tokens the step after this one most likely takes of
    /// `remaining`, whose n-gram rows this one reads: a remainder that fits
    /// the step's through capacity finishes in one pass.
    fn prefill_budget(&self, max_input_tokens: usize, remaining: usize) -> usize {
        max_input_tokens
            .min(remaining)
            .min(self.steps.step_capacity(remaining, max_input_tokens))
    }

    /// Ends the exposure of the reached boundary the cache captured
    /// (`BoundaryScope`): every transfer reading it settles first, also
    /// after a refused capture, and a capture that returned with one pending
    /// fails the step. Returns the next boundary the pass reached, if any.
    fn leave_boundary(&self, state: &mut FlashNextState) -> Result<Option<TextPrefillProgress>> {
        let Some(at) = state.component.boundary() else {
            return Ok(None);
        };
        let pending = state.component.pending();
        state.component.set_boundary(None);
        if pending {
            state.paused = None;
            state.position = 0;
            return Err(Error::logic(
                "in-pass capture returned with pending transfers",
            ));
        }
        let next = state
            .paused
            .as_ref()
            .and_then(|paused| paused.sync.reached().get(at + 1))
            .map(|reached| reached.index);
        Ok(next.map(|index| {
            state.component.set_boundary(Some(at + 1));
            TextPrefillProgress::Boundary(index)
        }))
    }

    /// Keeps a stopped step in `state`, or ends it. A pass that reached
    /// component boundaries exposes the first of them.
    fn prefill_progress(
        &self,
        state: &mut FlashNextState,
        progress: std::result::Result<SyncProgress, String>,
        step: PrefillStep,
    ) -> Result<TextPrefillProgress> {
        match progress {
            Ok(SyncProgress::Paused(sync)) => {
                let reached = sync.reached().first().map(|reached| reached.index);
                state.paused = Some(PausedPrefill { sync, step });
                return Ok(match reached {
                    Some(index) => {
                        state.component.set_boundary(Some(0));
                        TextPrefillProgress::Boundary(index)
                    }
                    None => TextPrefillProgress::Paused,
                });
            }
            Ok(SyncProgress::Done(_)) => {}
            Err(e) => {
                state.position = 0;
                return Err(engine(format!("Qwen3.8-Flash-Next prefill failed: {e}")));
            }
        }
        state.position = step.next;
        Ok(TextPrefillProgress::Done(TextPrefillStep {
            consumed_tokens: step.consumed,
            decode_ready: step.decode_ready,
        }))
    }
}

impl TextModelRunner for FlashNextRunner {
    type State = FlashNextState;
    type Sampler = SamplerState;
    type PromptContext = ImageContext;

    fn descriptor(&self) -> TextRunnerDescriptor {
        TextRunnerDescriptor {
            model_id: self.name.clone(),
            state_abi: continuation::STATE_ABI.into(),
            max_context: self.max_context,
            capabilities: TextRunnerCapabilities {
                incremental_prefill: true,
                final_token_advance_required: false,
                incremental_text_is_exact: true,
                multi_token_decode: self.use_mtp,
                batched_multi_token_decode: self.use_mtp,
                batched_multi_token_decode_max_width: if self.use_mtp {
                    MAX_BATCH_WIDTH
                } else {
                    0
                },
                prefix_reuse: true,
                in_pass_checkpoint: true,
                // Every prefill pass end restores exactly.
                partial_prefill_retention: true,
                prefill_rollback: false,
                // Sparse prefill tiles group four queries from each pass
                // start: one selection block (compress ratio).
                prefill_alignment: self.prefill_alignment,
                max_in_pass_checkpoints: MAX_PASS_CHECKPOINTS,
            },
        }
    }

    fn resource_claim(&self) -> TextRunnerResourceClaim {
        let capacity = gufo_hip::device_memory()
            .ok()
            .map(|(free, _)| free.saturating_sub(self.deferred_bytes));
        // Checkpoints live in host memory, not in the device state pool.
        TextRunnerResourceClaim {
            resident_weights_bytes: Some(self.resident_bytes),
            state_capacity_bytes: capacity,
            per_request_state_bytes: Some(self.state_bytes),
            temporary_scratch_bytes: Some(0),
            retained_snapshot_capacity_bytes: Some(text::host_snapshot_budget_bytes()),
            retained_snapshot_ceiling_bytes: Some(text::host_snapshot_ceiling_bytes()),
            requires_device_runtime_lock: true,
            demand_mapped_state_bytes: Some(self.demand_mapped_bytes),
        }
    }

    fn supported_plans(&self) -> Vec<TextExecutionPlan> {
        std::iter::once(TextExecutionPlan::SERIAL)
            .chain((2..=MAX_BATCH_WIDTH).map(TextExecutionPlan::batched))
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
        state: &mut FlashNextState,
        context: Option<&Arc<ImageContext>>,
    ) -> Result<()> {
        let mut model = self.exec();
        self.ready(&mut model, state)?;
        model
            .configure_vision(&mut state.session, context.map(|c| Arc::clone(&c.prompt)))
            .map_err(Error::invalid)
    }

    fn supports_images(&self) -> bool {
        self.vision.is_some()
    }

    /// A prefill that ends without advancing a token (cancelled, failed, or
    /// a stop token sampled from its logits) keeps the wide pass scratch,
    /// since decode steps and advances release it. Idle, nothing will use it
    /// soon: give it back to the host. Without the model lock: a pass that
    /// runs holds the scratch, and the release leaves it.
    fn idle(&self) {
        self.steps.release_wide_passes();
    }

    fn poll_device(&self) -> text::DeviceStatus {
        device_status(self.device_probe.poll())
    }

    fn tool_format(&self) -> ToolFormat {
        ToolFormat::Qwen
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
        state: &mut FlashNextState,
        sampler: &mut SamplerState,
    ) -> Result<Option<TextDecodeSelection>> {
        self.select_next(state, sampler).map(Some)
    }

    fn prepare_prefix_reuse(&self, state: &mut FlashNextState, prefix: &[Token]) -> Result<()> {
        if state.position != prefix.len() {
            return Err(Error::logic(
                "Qwen3.8-Flash-Next reused prefix does not match checkpoint",
            ));
        }
        state.session.reset_draft_policy();
        Ok(())
    }

    fn prefill(
        &self,
        state: &mut FlashNextState,
        prompt: &[Token],
        offset: usize,
        max_input_tokens: usize,
    ) -> Result<TextPrefillStep> {
        let pass = TextPrefillPass {
            prompt,
            offset,
            max_input_tokens,
            layer_groups: 1,
            ..TextPrefillPass::default()
        };
        match self.start_prefill(state, pass)? {
            TextPrefillProgress::Done(step) => Ok(step),
            _ => Err(Error::logic(
                "Qwen3.8-Flash-Next prefill stopped without layer groups",
            )),
        }
    }

    fn prefill_checkpoint_bytes(
        &self,
        state: &FlashNextState,
        prompt: &[Token],
        offset: usize,
        max_input_tokens: usize,
        boundary: usize,
    ) -> Result<Option<usize>> {
        let remaining = prompt.len().saturating_sub(offset);
        let consumed = self.step_tokens(
            offset,
            max_input_tokens,
            remaining,
            self.steps.step_through(remaining, max_input_tokens),
        );
        // The pass must reach past the boundary, behind at least two of its
        // rows.
        if boundary <= offset + 1 || boundary >= offset + consumed {
            return Ok(None);
        }
        Ok(
            match self
                .snapshots
                .checkpoint_bytes(&state.session, boundary as u32)
            {
                0 => None,
                bytes => usize::try_from(bytes).ok(),
            },
        )
    }

    /// The pass of a running request may be split into layer groups that
    /// let other requests decode in between: a stopped pass parks the rows
    /// of the shared scratch it carries (`TextSchedulingProfile` of the C++
    /// runner).
    fn scheduling_profile(&self) -> TextSchedulingProfile {
        TextSchedulingProfile {
            pass_tokens: self.prefill_capacity,
            max_layer_groups: MAX_PREFILL_LAYER_GROUPS,
            max_yield_decode_width: MAX_BATCH_WIDTH,
        }
    }

    fn begin_prefill(
        &self,
        state: &mut FlashNextState,
        pass: TextPrefillPass<'_>,
    ) -> Result<TextPrefillProgress> {
        self.start_prefill(state, pass)
    }

    fn resume_prefill(&self, state: &mut FlashNextState) -> Result<TextPrefillProgress> {
        // After the cache captured a reached boundary: the next one the
        // pass reached, or the rest of the step.
        if let Some(boundary) = self.leave_boundary(state)? {
            return Ok(boundary);
        }
        let paused = state
            .paused
            .take()
            .ok_or_else(|| Error::logic("Qwen3.8-Flash-Next state has no paused prefill pass"))?;
        // The stopped pass goes on from the frontier; the session is not
        // valid while a sync runs.
        if state.component.is_guarded() {
            continuation::guard_writes(state, WriteFloor::frontier(state.session.native()))?;
        }
        let progress = self.exec().resume_sync(&mut state.session, paused.sync);
        self.prefill_progress(state, progress, paused.step)
    }

    fn select_next(
        &self,
        state: &mut FlashNextState,
        sampler: &mut SamplerState,
    ) -> Result<TextDecodeSelection> {
        check_running(state)?;
        if state.position >= self.max_context as usize {
            return Ok(TextDecodeSelection {
                stop: true,
                ..TextDecodeSelection::default()
            });
        }
        let logits = state.session.logits();
        if logits.is_empty() {
            return Err(engine(
                "Qwen3.8-Flash-Next token selection has no logits".into(),
            ));
        }
        let token = sampler.sample(logits)? as i32;
        let logprobs = collect_logprobs(logits, token as Token, sampler.config().logprobs)?;
        let stop = state.stop_at_eos && self.is_stop(token);
        Ok(TextDecodeSelection {
            stop,
            token: token as Token,
            piece: if stop { Vec::new() } else { self.piece(token) },
            logprobs,
        })
    }

    fn advance(&self, state: &mut FlashNextState, token: Token) -> Result<()> {
        let token = engine_token(token)?;
        self.guard_step(state, Step::Advance)?;
        let mut model = self.exec();
        self.ready(&mut model, state)?;
        model
            .evaluate(&mut state.session, token)
            .map_err(|e| engine(format!("Qwen3.8-Flash-Next decode failed: {e}")))?;
        state.position += 1;
        Ok(())
    }

    fn decode_step(
        &self,
        state: &mut FlashNextState,
        max_tokens: usize,
        sampler: &mut SamplerState,
    ) -> Result<TextDecodeStep> {
        if !self.use_mtp || max_tokens == 1 {
            return text::default_decode_step(self, state, max_tokens, sampler);
        }
        if max_tokens == 0 {
            return Err(Error::invalid(
                "Qwen3.8-Flash-Next MTP decode budget must be at least one token",
            ));
        }
        if state.position >= self.max_context as usize {
            return Ok(TextDecodeStep {
                stop: true,
                ..TextDecodeStep::default()
            });
        }
        let before = state.session.statistics();
        let mut working = sampler.clone();
        // The engine bounds the physical block and stops at EOS; the whole
        // remaining budget lets its policy recognize a short tail.
        self.guard_step(state, Step::Decode(max_tokens))?;
        let mut decoded = {
            let mut model = self.exec();
            self.ready(&mut model, state)?;
            model
                .decode_step(
                    &mut state.session,
                    max_tokens,
                    &mut working,
                    state.stop_at_eos,
                    // One request stepping alone; batches go through
                    // `decode_batch`, which prices at the cohort.
                    1,
                )
                .map_err(|e| engine(format!("Qwen3.8-Flash-Next MTP decode failed: {e}")))?
        };
        // The pool accepts the returned tokens once; publish the RNG and a
        // residual draw so the next step keeps the rejection-conditioned
        // distribution.
        sampler.copy_draw_state_from(&working);
        state.position = state.session.position() as usize;
        let after = state.session.statistics();
        Ok(TextDecodeStep {
            selections: self.step_selections(&mut decoded),
            draft_rounds: (after.cycles - before.cycles) as usize,
            draft_tokens: (after.drafted - before.drafted) as usize,
            draft_accepted_tokens: (after.accepted - before.accepted) as usize,
            lookup_tokens: (after.lookup - before.lookup) as usize,
            lookup_accepted_tokens: (after.lookup_accepted - before.lookup_accepted) as usize,
            stop: decoded.stop,
            terminal_logprobs: decoded.terminal_logprobs,
            execution_plan: TextExecutionPlan::SERIAL,
        })
    }

    fn decode_batch(
        &self,
        decodes: &mut [TextRunnerDecode<'_, FlashNextState, SamplerState>],
    ) -> Result<Vec<Result<TextDecodeStep>>> {
        if decodes.len() < 2 || !self.use_mtp {
            return Ok(text::default_decode_batch(self, decodes));
        }
        let mut samplers: Vec<SamplerState> = decodes.iter().map(|d| d.sampler.clone()).collect();
        let before: Vec<_> = decodes
            .iter()
            .map(|d| d.state.session.statistics())
            .collect();
        for d in decodes.iter() {
            self.guard_step(d.state, Step::Decode(d.max_tokens))?;
        }
        let results = {
            let mut model = self.exec();
            for d in decodes.iter_mut() {
                self.ready(&mut model, d.state)?;
            }
            let mut requests: Vec<DecodeRequest<'_>> = decodes
                .iter_mut()
                .zip(samplers.iter_mut())
                .map(|(d, sampler)| DecodeRequest {
                    session: &mut d.state.session,
                    max_tokens: d.max_tokens,
                    sampler,
                    stop_at_eos: d.state.stop_at_eos,
                })
                .collect();
            model.decode_batch(&mut requests)
        };
        let active = results
            .iter()
            .filter(|r| r.as_ref().is_ok_and(|d| !d.tokens.is_empty()))
            .count();
        Ok(decodes
            .iter_mut()
            .zip(results)
            .zip(samplers.iter().zip(before))
            .map(|((d, result), (sampler, before))| {
                let mut decoded =
                    result.map_err(|e| engine(format!("Flash-Next MTP failed: {e}")))?;
                d.sampler.copy_draw_state_from(sampler);
                d.state.position = d.state.session.position() as usize;
                let after = d.state.session.statistics();
                Ok(TextDecodeStep {
                    execution_plan: if active > 1 && !decoded.tokens.is_empty() {
                        TextExecutionPlan::batched(active)
                    } else {
                        TextExecutionPlan::SERIAL
                    },
                    selections: self.step_selections(&mut decoded),
                    draft_rounds: (after.cycles - before.cycles) as usize,
                    draft_tokens: (after.drafted - before.drafted) as usize,
                    draft_accepted_tokens: (after.accepted - before.accepted) as usize,
                    lookup_tokens: (after.lookup - before.lookup) as usize,
                    lookup_accepted_tokens: (after.lookup_accepted - before.lookup_accepted)
                        as usize,
                    stop: decoded.stop,
                    terminal_logprobs: decoded.terminal_logprobs,
                })
            })
            .collect())
    }

    fn advance_batch(
        &self,
        advances: &mut [TextRunnerAdvance<'_, FlashNextState>],
    ) -> Result<Vec<Result<()>>> {
        if advances.len() < 2 {
            return Ok(text::default_advance_batch(self, advances));
        }
        let tokens = advances
            .iter()
            .map(|a| engine_token(a.token))
            .collect::<Result<Vec<_>>>()?;
        for a in advances.iter() {
            self.guard_step(a.state, Step::Advance)?;
        }
        let results = {
            let mut model = self.exec();
            for a in advances.iter_mut() {
                self.ready(&mut model, a.state)?;
            }
            let mut requests: Vec<AdvanceRequest<'_>> = advances
                .iter_mut()
                .zip(&tokens)
                .map(|(a, &token)| AdvanceRequest {
                    session: &mut a.state.session,
                    token,
                })
                .collect();
            model.evaluate_batch(&mut requests)
        };
        Ok(advances
            .iter_mut()
            .zip(results)
            .map(|(a, result)| {
                result.map_err(|e| engine(format!("Flash-Next advance failed: {e}")))?;
                a.state.position = a.state.session.position() as usize;
                Ok(())
            })
            .collect())
    }

    fn checkpoint_position(&self, state: &FlashNextState) -> Result<usize> {
        Ok(state.position)
    }

    fn ngram_rows(&self, state: &FlashNextState) -> TextRunnerNgramRows {
        let totals = state.session.ngram_row_totals();
        TextRunnerNgramRows {
            rows: totals.rows,
            dedup_rows: totals.dedup_rows,
            cache_hits: totals.cache_hits,
            disk_reads: totals.disk_reads,
        }
    }

    /// `CreateComponentCacheResources`: the HIP backing of the Flash-Next
    /// adapter with the default hooks.
    fn create_cache_resources(
        &self,
        ledger: &gufo_cache::ResourceLedger,
        ram_bytes: usize,
    ) -> Result<text::ComponentCacheResources<FlashNextState>> {
        let _ = ram_bytes;
        self.cache_resources(ledger, None)
    }

    /// `CreateComponentCacheResourcesForSessions`: `sessions + 1` native
    /// transfer streams shared by `18 * sessions + 1` leases
    /// ([`plan_component_transfers`](gufo_cache::resources::plan_component_transfers)).
    fn create_cache_resources_for_sessions(
        &self,
        ledger: &gufo_cache::ResourceLedger,
        ram_bytes: usize,
        sessions: usize,
    ) -> Result<text::ComponentCacheResources<FlashNextState>> {
        let _ = ram_bytes;
        let plan = gufo_cache::resources::plan_component_transfers(sessions)?;
        self.cache_resources(ledger, Some(plan))
    }

    /// `ReconcileComponentState`: the restored position.
    fn reconcile_state(&self, state: &mut FlashNextState, position: usize) -> Result<()> {
        state.position = position;
        Ok(())
    }
}

fn engine_token(token: Token) -> Result<i32> {
    i32::try_from(token)
        .map_err(|_| Error::invalid("Qwen3.8-Flash-Next token ID exceeds engine range"))
}

fn engine_tokens(tokens: &[Token]) -> Result<Vec<i32>> {
    tokens.iter().map(|&t| engine_token(t)).collect()
}
