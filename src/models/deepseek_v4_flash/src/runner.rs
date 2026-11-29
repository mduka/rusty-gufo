//! The serving runner of DeepSeek V4 Flash, a port of `DeepSeekTextRunner`
//! (upstream `src/cli/serve/inference_backend.cpp`): one engine session
//! per request, prefill through checkpoint sync, DSpark speculative cycles
//! (batched across requests), and continuations through the component
//! cache, whose adapter ([`crate::continuation`]) owns the sessions.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use gufo_core::gguf::{Gguf, open_error};
use gufo_core::gguf_identity;
use gufo_core::json;
use gufo_core::json_constraint::{ConstraintVocabulary, Piece, ToolFormat};
use gufo_core::sampling::{SamplerState, SamplingConfig, TokenId, TokenLogprobs, collect_logprobs};
use gufo_core::text::{
    self, CancellationCheck, ChatRequest, ChatRole, Error, InitialOutputState, NoPromptContext,
    Result, TextDecodeSelection, TextDecodeStep, TextExecutionPlan, TextModelRunner,
    TextPrefillPass, TextPrefillProgress, TextPrefillStep, TextPreparedPrompt, TextRunnerAdvance,
    TextRunnerCapabilities, TextRunnerDecode, TextRunnerDescriptor, TextRunnerMeasuredResources,
    TextRunnerResourceClaim, TextSchedulingProfile, Token, ToolChoice,
};
use gufo_hip::{DeviceProbe, DeviceProbeStatus};

use crate::chat_template::{
    self, CHAT_TEMPLATE_ID, ChatMessage, ChatTemplateOptions, ChatTool, ENCODER_REFERENCE_SHA256,
    ToolArgument, ToolCall,
};
use crate::continuation::{self, ComponentSlot, DeepSeekAdapter};
use crate::dspark_sampler::DsparkSampler;
use crate::engine::Engine;
use crate::graph::prefill_capacity;
use crate::session::{DsparkItem, Session, SyncProgress};
use crate::shape::MODEL_SHAPE_NAME;
use crate::tokenizer::Vocab;

/// `kDeepSeekStateAbi`.
const STATE_ABI: &str = "deepseek-v4-flash-gfx1151-state-v4";

static NEXT_RUNNER: AtomicU64 = AtomicU64::new(1);

pub struct RunnerOptions {
    pub model_path: PathBuf,
    /// Tokens per session; 0 serves the GGUF's native context.
    pub max_context: u32,
    /// A disk cache: the component identity fingerprints the artifacts.
    pub persistence: bool,
    /// The DSpark support model; `None` decodes autoregressively.
    pub dspark_model_path: Option<PathBuf>,
    /// At most this many support tokens per DSpark cycle; also part of the
    /// durable identity without DSpark, as in the C++ runner.
    pub max_draft_tokens: u32,
    /// Sessions the server creates (`--sessions`): whether they fit at full
    /// context decides how they keep their compressed rows.
    pub sessions: usize,
}

/// Whether the model at `path` is a DeepSeek V4 Flash (`deepseek4`)
/// artifact; its chat template is checked when the runner loads.
pub fn supports(path: &Path) -> bool {
    let Ok(file) = gufo_hip::MappedFile::open(path) else {
        return false;
    };
    Gguf::parse(file.bytes())
        .is_ok_and(|gguf| gguf.string("general.architecture") == Some(b"deepseek4"))
}

/// The context a runner serves without `--context`: the GGUF's
/// `deepseek4.context_length`, which must lie in [2, `u32::MAX`].
fn native_context(path: &Path) -> Result<u32> {
    const INVALID: &str = "GGUF has no valid native context length; specify --context";
    let failed = |e: String| Error::invalid(format!("Failed to open GGUF: {e}"));
    let file = gufo_hip::MappedFile::open(path).map_err(|e| failed(open_error(path, &e)))?;
    let gguf = Gguf::parse(file.bytes()).map_err(failed)?;
    let native = gguf.u64("deepseek4.context_length").unwrap_or(0);
    match u32::try_from(native) {
        Ok(context) if context >= 2 => Ok(context),
        _ => Err(Error::invalid(INVALID)),
    }
}

/// `IsSha256Hex`: 64 lowercase hex digits.
fn is_sha256_hex(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|c| matches!(c, b'0'..=b'9' | b'a'..=b'f'))
}

/// `DeepSeekCompatibilityIdentity`: what a persisted continuation depends
/// on, byte for byte as the C++ runner writes it. Only the artifact
/// fingerprint is checked; the support's may be empty, as C++ accepts it.
fn compatibility_identity(
    artifact: &str,
    support: &str,
    max_context: u32,
    max_draft_tokens: u32,
) -> Result<Vec<u8>> {
    if !is_sha256_hex(artifact) {
        return Err(Error::invalid(
            "DeepSeek disk cache requires an artifact fingerprint",
        ));
    }
    let scheme = gguf_identity::SCHEME;
    Ok(format!(
        "schema=gufo-text-continuation-v2\n\
         model_kind=deepseek4\n\
         artifact_id={scheme}:{artifact}\n\
         tokenizer=joyai-byte-bpe-v1\n\
         chat_template={CHAT_TEMPLATE_ID}\n\
         chat_template_reference_sha256={ENCODER_REFERENCE_SHA256}\n\
         state_abi={STATE_ABI}\n\
         payload_layout=ds4-rocm-v4-window128-continuation\n\
         numerics=ds4-scalar-verifier-v1\n\
         context_tokens={max_context}\n\
         position_policy=absolute-v1\n\
         rope_window_policy=deepseek4-compiled-v1\n\
         adapters=none\n\
         support_id={scheme}:{support}\n\
         max_draft_tokens={max_draft_tokens}\n\
         draft_policy=dspark-cost-v5-window128\n"
    )
    .into_bytes())
}

/// `DeepSeekProcessIdentity`: component checkpoints of a server without a
/// disk cache, valid in this process only.
fn process_identity(
    runner: u64,
    max_context: u32,
    use_dspark: bool,
    max_draft_tokens: u32,
) -> Vec<u8> {
    format!(
        "schema=gufo-process-text-continuation-v1\nmodel_instance={runner}\n\
         context_tokens={max_context}\ndspark={}\ndraft_max_tokens={max_draft_tokens}\n",
        u8::from(use_dspark)
    )
    .into_bytes()
}

/// What a session claims: its whole allocations and its demand-mapped rows
/// at full context, and the demand-mapped part of them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SessionClaim {
    session_bytes: usize,
    demand_mapped_bytes: usize,
}

/// Where state is demand-mapped, measures what a session allocates whole
/// and keeps the compressed rows in regions charged to each session, so the
/// host can share those rows when not all `sessions` sessions fit at full
/// context (Gufo #715, `CreateDeepSeekTextRunner`); returns what each then
/// claims. Configurations that do not fit even sharing their rows keep them
/// as before demand-mapped state, on the managed-memory policy, and claim
/// nothing (`event=state_unclaimed`).
fn fit_session_state(
    engine: &mut Engine,
    speculative: bool,
    context: u32,
    sessions: usize,
) -> Result<Option<SessionClaim>> {
    let demand = engine.demand_mapped_bytes(context);
    if demand == 0 {
        return Ok(None);
    }
    engine
        .measure_session_state(speculative, context)
        .map_err(|e| engine_error(format!("DeepSeek V4 Flash session: {e}")))?;
    let (Some(session), Ok(demand)) = (
        engine
            .session_bytes(context)
            .and_then(|bytes| usize::try_from(bytes).ok()),
        usize::try_from(demand),
    ) else {
        return Ok(None);
    };
    let claim = SessionClaim {
        session_bytes: session,
        demand_mapped_bytes: demand,
    };
    let Ok((free, _)) = gufo_hip::device_memory() else {
        return Ok(Some(claim));
    };
    if gufo_mem::fit_sessions(sessions, session, demand, free).kind != gufo_mem::FitKind::Refused {
        return Ok(Some(claim));
    }
    engine.disable_state_regions();
    eprintln!(
        "ds4: event=state_unclaimed sessions={sessions} context={context} \
         session_bytes={session} capacity_bytes={free}: the sessions do not fit even sharing \
         their compressed rows; they use the managed-memory policy and claim nothing, and long \
         requests may exhaust memory"
    );
    Ok(None)
}

fn engine_error(message: String) -> Error {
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

/// The template role of a request message (`ChatRoleName`): developer
/// messages keep their own role.
fn role_name(role: ChatRole) -> &'static str {
    match role {
        ChatRole::System => "system",
        ChatRole::Developer => "developer",
        ChatRole::User => "user",
        ChatRole::Assistant => "assistant",
        ChatRole::Tool => "tool",
    }
}

pub struct DeepSeekRunner {
    exec: Arc<Mutex<Engine>>,
    vocab: Arc<Vocab>,
    max_context: u32,
    use_dspark: bool,
    max_draft_tokens: u32,
    /// Sessions the server creates.
    sessions: usize,
    /// What each session claims: its whole allocations and its
    /// demand-mapped rows at full context; `None` without state regions.
    claim: Option<SessionClaim>,
    /// What component checkpoints depend on: the durable compatibility
    /// identity, or this process's without a disk cache.
    component_identity: Vec<u8>,
    /// Tells a lost GPU context from an ordinary failure.
    device_probe: DeviceProbe,
}

/// A request's session and its checkpoint (`DeepSeekTextRunnerState`).
pub struct DeepSeekState {
    session: Session,
    position: usize,
    /// False for an `ignore_eos` request.
    stop_at_eos: bool,
    /// The step a sync stopped between two layer groups ends with.
    paused_step: Option<PausedStep>,
    /// The component cache's guard and restore bookkeeping.
    pub(crate) component: ComponentSlot,
}

impl Drop for DeepSeekState {
    fn drop(&mut self) {
        // Every borrower of this state's rows is preserved or retired before
        // its caches go (`~State`).
        continuation::release_rows(self);
    }
}

/// The bookkeeping of a prefill step whose pass stopped (#1080).
#[derive(Debug, Clone, Copy)]
struct PausedStep {
    next: usize,
    consumed: usize,
    decode_ready: bool,
}

impl DeepSeekState {
    pub(crate) fn new(session: Session) -> Self {
        Self {
            session,
            position: 0,
            stop_at_eos: true,
            paused_step: None,
            component: ComponentSlot::default(),
        }
    }

    pub(crate) fn session(&self) -> &Session {
        &self.session
    }

    pub(crate) fn session_mut(&mut self) -> &mut Session {
        &mut self.session
    }

    /// No position until a component restore is validated.
    pub(crate) fn begin_component_restore(&mut self) {
        self.paused_step = None;
        self.position = 0;
    }

    /// An empty frontier after the adapter released the rows
    /// (`ds4_session_clear`).
    pub(crate) fn reset_for_component(&mut self) {
        self.session.clear();
        self.paused_step = None;
        self.position = 0;
    }

    /// A paused state takes no call but `resume_prefill` and `invalidate`.
    fn check_running(&self) -> Result<()> {
        if self.session.paused() {
            return Err(Error::logic("DeepSeek state has a paused prefill pass"));
        }
        Ok(())
    }
}

/// Beside decoders, prompts keep the full pass and split it into layer
/// groups: one 4,096-row pass takes about 8.2 s, a decode step about 56 ms.
const MAX_PREFILL_LAYER_GROUPS: usize = 16;
/// Batched AR decode and DSpark verification take two to eight sessions.
const MAX_BATCH_WIDTH: usize = 8;
/// Target rows a DSpark cycle may write past the frontier, rolled back
/// ones included: its anchor and verified block, at most the emitted cap.
const DSPARK_WRITE_ROWS: usize = 33;

impl text::TextRunnerState for DeepSeekState {
    /// `Invalidate`: the adapter's reset, rows released and the session
    /// cleared; a pending transfer leaves the frontier merely invalid.
    fn invalidate(&mut self) {
        self.session.set_cancellation(None);
        if !continuation::invalidate(self) {
            self.session.invalidate();
        }
        self.paused_step = None;
        self.position = 0;
    }

    fn set_cancellation_check(&mut self, check: Option<CancellationCheck>) {
        self.session.set_cancellation(
            check.map(|check| Box::new(move || check()) as Box<dyn Fn() -> bool + Send>),
        );
    }

    fn set_stop_at_eos(&mut self, stop_at_eos: bool) -> Result<()> {
        self.stop_at_eos = stop_at_eos;
        Ok(())
    }

    fn measured_resources(&self) -> TextRunnerMeasuredResources {
        match usize::try_from(self.session.payload_bytes()) {
            Ok(bytes) if bytes != 0 => TextRunnerMeasuredResources {
                per_request_state_bytes: Some(bytes),
                temporary_scratch_bytes: None,
            },
            _ => TextRunnerMeasuredResources::default(),
        }
    }

    fn state_account(&self) -> Option<Arc<gufo_mem::StateAccount>> {
        self.session.state_account().cloned()
    }
}

impl DeepSeekRunner {
    /// The DeepSeek branch of `InferenceBackend::load`: the template check,
    /// the engine with its optional support model, and the artifact
    /// fingerprints a disk cache keys on.
    pub fn load(options: &RunnerOptions) -> Result<Self> {
        let max_context = match options.max_context {
            0 => native_context(&options.model_path)?,
            context => context,
        };
        if max_context < 2 {
            return Err(Error::invalid(
                "DeepSeek V4 Flash context must be at least 2",
            ));
        }
        if max_context > i32::MAX as u32 {
            return Err(Error::invalid(
                "DeepSeek V4 Flash context exceeds engine limits",
            ));
        }
        let mut engine = Engine::open(&options.model_path, options.dspark_model_path.as_deref())
            .map_err(|_| {
                engine_error(
                    "Failed to create DeepSeek model: failed to load DeepSeek V4 Flash GGUF".into(),
                )
            })?;
        chat_template::validate_gguf_template(&engine.model)
            .map_err(|e| Error::invalid(format!("Unsupported DeepSeek chat template: {e}")))?;
        let use_dspark = options.dspark_model_path.is_some();
        let max_draft_tokens = options.max_draft_tokens.max(1);
        let sessions = options.sessions.max(1);
        let claim = fit_session_state(&mut engine, use_dspark, max_context, sessions)?;
        let component_identity = if options.persistence {
            let fingerprint = |label: &str, path: &Path| {
                gguf_identity::identity_hex(&[path.to_path_buf()])
                    .map_err(|e| engine_error(format!("Failed to fingerprint {label} GGUF: {e}")))
            };
            let artifact = fingerprint("DeepSeek", &options.model_path)?;
            let support = match &options.dspark_model_path {
                Some(path) => fingerprint("DSpark", path)?,
                None => String::new(),
            };
            if use_dspark && !is_sha256_hex(&support) {
                return Err(Error::invalid(
                    "DSpark disk cache requires a support SHA-256 fingerprint",
                ));
            }
            compatibility_identity(&artifact, &support, max_context, max_draft_tokens)?
        } else {
            process_identity(
                NEXT_RUNNER.fetch_add(1, Ordering::Relaxed),
                max_context,
                use_dspark,
                max_draft_tokens,
            )
        };
        Ok(Self {
            device_probe: DeviceProbe::new()
                .map_err(|e| engine_error(format!("device probe: {e}")))?,
            vocab: Arc::clone(&engine.vocab),
            max_context,
            use_dspark,
            max_draft_tokens,
            sessions,
            claim,
            component_identity,
            exec: Arc::new(Mutex::new(engine)),
        })
    }

    /// A prefill step whose pass `groups` layer groups split; one runs it
    /// unsplit (`prefill`).
    fn start_prefill(
        &self,
        state: &mut DeepSeekState,
        prompt: &[Token],
        offset: usize,
        max_input_tokens: usize,
        groups: usize,
    ) -> Result<TextPrefillProgress> {
        state.check_running()?;
        if offset != state.position {
            return Err(Error::logic(
                "DeepSeek prefill offset does not match retained state",
            ));
        }
        if offset >= prompt.len() {
            return Err(Error::logic("DeepSeek prefill has no remaining input"));
        }
        let consumed = max_input_tokens
            .min(prompt.len() - offset)
            .min(state.session.prefill_capacity() as usize);
        let next = offset + consumed;
        let prefix = engine_tokens(&prompt[..next])?;
        // A frontier the prefix extends writes the step's rows; anything
        // else resets the session (`BeforeWrite`, `BeforeReset`).
        if offset != 0
            && state.session.coherent()
            && state.session.checkpoint() == &prefix[..offset]
        {
            continuation::guard_writes(state, offset, next)?;
        } else {
            continuation::guard_all(state)?;
        }
        let progress = {
            let mut engine = self.exec();
            state
                .session
                .begin_sync(&mut engine, &prefix, groups.max(1))
        };
        Self::finish_prefill(
            state,
            progress,
            PausedStep {
                next,
                consumed,
                decode_ready: next == prompt.len(),
            },
        )
    }

    /// Keeps a stopped step for `resume_prefill`, or ends it.
    fn finish_prefill(
        state: &mut DeepSeekState,
        progress: std::result::Result<SyncProgress, crate::session::SessionError>,
        step: PausedStep,
    ) -> Result<TextPrefillProgress> {
        match progress.map_err(|e| engine_error(format!("DeepSeek prefill failed: {e}")))? {
            SyncProgress::Paused => {
                state.paused_step = Some(step);
                Ok(TextPrefillProgress::Paused)
            }
            SyncProgress::Done => {
                state.position = step.next;
                Ok(TextPrefillProgress::Done(TextPrefillStep {
                    consumed_tokens: step.consumed,
                    decode_ready: step.decode_ready,
                }))
            }
        }
    }

    /// The engine, for tests that drive the component adapter.
    #[cfg(all(test, feature = "gpu"))]
    pub(crate) fn engine(&self) -> Arc<Mutex<Engine>> {
        self.exec.clone()
    }

    fn exec(&self) -> MutexGuard<'_, Engine> {
        self.exec.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn piece(&self, token: i32) -> Vec<u8> {
        self.vocab.token_text(token)
    }

    fn is_stop(&self, token: i32) -> bool {
        self.vocab.is_stop(token)
    }

    /// The emitted tokens of a DSpark cycle up to the first stop token, with
    /// the log probabilities the cycle's hook observed, one per token, when
    /// the request asks for them.
    fn step(
        &self,
        emitted: &[i32],
        stop_at_eos: bool,
        logprobs: Option<&[TokenLogprobs]>,
    ) -> Result<TextDecodeStep> {
        let mut step = TextDecodeStep::default();
        for (index, &token) in emitted.iter().enumerate() {
            let logprobs = logprobs
                .map(|values| {
                    values.get(index).cloned().ok_or_else(|| {
                        engine_error("DeepSeek DSpark cycle lost a token's logprobs".into())
                    })
                })
                .transpose()?;
            if stop_at_eos && self.is_stop(token) {
                step.terminal_logprobs = logprobs;
                step.stop = true;
                break;
            }
            step.selections.push(TextDecodeSelection {
                stop: false,
                token: token as Token,
                piece: self.piece(token),
                logprobs,
            });
        }
        Ok(step)
    }

    /// The template input of a request (`ConvertChat`).
    fn template_input(
        request: &ChatRequest,
    ) -> Result<(Vec<ChatMessage>, Vec<ChatTool>, ChatTemplateOptions)> {
        let (messages, tools) = Self::conversation(request)?;
        let mut options = chat_template::resolve_chat_options(&request.reasoning);
        options.tools_present =
            !request.tools.is_empty() && request.tool_choice != ToolChoice::None;
        Ok((messages, tools, options))
    }

    /// The conversation through DeepSeek's template, as generation
    /// tokenizes it (`RenderChat`).
    fn render(request: &ChatRequest) -> Result<String> {
        let (messages, tools, options) = Self::template_input(request)?;
        Ok(chat_template::render_chat(&messages, &tools, &options))
    }

    fn conversation(request: &ChatRequest) -> Result<(Vec<ChatMessage>, Vec<ChatTool>)> {
        let messages = request
            .messages
            .iter()
            .map(|message| ChatMessage {
                role: role_name(message.role).into(),
                // The template reads the server's instructions as content.
                content: format!("{}{}", message.content, message.framing_suffix),
                reasoning_content: message.thought.clone(),
                tool_call_id: message.tool_call_id.clone(),
                tool_calls: message
                    .tool_calls
                    .iter()
                    .map(|call| ToolCall {
                        name: call.name.clone(),
                        id: call.id.clone(),
                        arguments: call
                            .arguments
                            .iter()
                            .map(|a| ToolArgument {
                                name: a.name.clone(),
                                value: a.value.clone(),
                                is_string: a.is_string,
                            })
                            .collect(),
                    })
                    .collect(),
            })
            .collect();
        let mut tools = Vec::new();
        if request.tool_choice != ToolChoice::None {
            for tool in &request.tools {
                let definition_json = if tool.definition_json.is_empty() {
                    String::new()
                } else {
                    let definition = json::parse(tool.definition_json.as_bytes())?;
                    definition
                        .find("function")
                        .cloned()
                        .unwrap_or_default()
                        .dump()?
                };
                tools.push(ChatTool {
                    name: tool.name.clone(),
                    description: tool.description.clone(),
                    parameters_json: tool.parameters_json.clone(),
                    definition_json,
                });
            }
        }
        Ok((messages, tools))
    }

    /// One DSpark cycle per request, the C++ `DecodeBatch` of a cohort.
    /// One DSpark step of `decodes` together; `None` when a request was
    /// cancelled, which the batch rejects before any session moves, so the
    /// others can step alone.
    fn try_dspark_cohort(
        &self,
        decodes: &mut [TextRunnerDecode<'_, DeepSeekState, SamplerState>],
    ) -> Result<Option<Vec<TextDecodeStep>>> {
        // Greedy and sampled requests share one cohort; requests without a
        // bridge keep the greedy verifier. Requested logprobs need the
        // bridge to observe every draw.
        let mut bridges: Vec<Option<DsparkSampler>> = decodes
            .iter()
            .map(|d| {
                let config = d.sampler.config();
                (!config.can_use_unmodified_argmax() || config.logprobs.is_some())
                    .then(|| DsparkSampler::new(d.sampler))
            })
            .collect();
        let before: Vec<_> = decodes
            .iter()
            .map(|d| d.state.session.dspark_stats())
            .collect();
        let emitted = {
            let mut engine = self.exec();
            let mut items: Vec<DsparkItem<'_>> = decodes
                .iter_mut()
                .zip(bridges.iter_mut())
                .map(|(d, bridge)| DsparkItem {
                    stop_at_eos: d.state.stop_at_eos,
                    session: &mut d.state.session,
                    max_tokens: d.max_tokens,
                    max_draft_tokens: self.max_draft_tokens,
                    sampler: bridge.as_mut(),
                    emitted: Vec::new(),
                })
                .collect();
            match Session::dspark_step_batch(&mut engine, &mut items) {
                Ok(()) => {}
                Err(e) if e.interrupted => return Ok(None),
                Err(e) => {
                    return Err(engine_error(format!(
                        "DeepSeek DSpark batch decode failed: {e}"
                    )));
                }
            }
            items
                .into_iter()
                .map(|item| item.emitted)
                .collect::<Vec<_>>()
        };
        let width = decodes.len();
        decodes
            .iter_mut()
            .zip(emitted)
            .zip(before.into_iter().zip(bridges))
            .map(|((d, emitted), (before, bridge))| {
                if emitted.is_empty() {
                    return Err(engine_error(
                        "DeepSeek DSpark batch produced no tokens".into(),
                    ));
                }
                if let Some(bridge) = &bridge {
                    d.sampler.set_rng_state(bridge.rng_state());
                }
                d.state.position = d.state.session.position();
                let logprobs = bridge
                    .as_ref()
                    .filter(|_| d.sampler.config().logprobs.is_some())
                    .map(DsparkSampler::logprobs);
                let mut step = self.step(&emitted, d.state.stop_at_eos, logprobs)?;
                if width > 1 {
                    step.execution_plan = TextExecutionPlan::batched(width);
                }
                let after = d.state.session.dspark_stats();
                step.draft_rounds = (after.steps - before.steps) as usize;
                step.draft_tokens = (after.support_drafted - before.support_drafted) as usize;
                step.draft_accepted_tokens =
                    (after.support_accepted - before.support_accepted) as usize;
                Ok(step)
            })
            .collect::<Result<Vec<_>>>()
            .map(Some)
    }
}

impl TextModelRunner for DeepSeekRunner {
    type State = DeepSeekState;
    type Sampler = SamplerState;
    type PromptContext = NoPromptContext;

    fn descriptor(&self) -> TextRunnerDescriptor {
        TextRunnerDescriptor {
            model_id: MODEL_SHAPE_NAME.into(),
            state_abi: STATE_ABI.into(),
            max_context: self.max_context,
            capabilities: TextRunnerCapabilities {
                incremental_prefill: true,
                final_token_advance_required: false,
                incremental_text_is_exact: true,
                multi_token_decode: self.use_dspark,
                batched_multi_token_decode: self.use_dspark,
                batched_multi_token_decode_max_width: 8,
                prefix_reuse: true,
                in_pass_checkpoint: false,
                // Alignment and checkpoint count as C++ leaves them.
                ..TextRunnerCapabilities::default()
            },
        }
    }

    fn resource_claim(&self) -> TextRunnerResourceClaim {
        // With demand-mapped compressed rows the sessions claim their worst
        // case, and share those rows when not all fit at full context (Gufo
        // #715). Otherwise (managed or whole allocations) no claim is made.
        let claim = self.claim;
        TextRunnerResourceClaim {
            resident_weights_bytes: None,
            state_capacity_bytes: gufo_hip::device_memory().ok().map(|(free, _)| free),
            per_request_state_bytes: claim.map(|claim| claim.session_bytes),
            temporary_scratch_bytes: claim.map(|_| 0),
            retained_snapshot_capacity_bytes: Some(text::host_snapshot_budget_bytes()),
            retained_snapshot_ceiling_bytes: Some(text::host_snapshot_ceiling_bytes()),
            requires_device_runtime_lock: true,
            demand_mapped_state_bytes: claim.map(|claim| claim.demand_mapped_bytes),
        }
    }

    fn supported_plans(&self) -> Vec<TextExecutionPlan> {
        std::iter::once(TextExecutionPlan::SERIAL)
            .chain((2..=8).map(TextExecutionPlan::batched))
            .collect()
    }

    /// Raw prompts map control-token spellings to their special tokens, as
    /// the C++ runner's `Tokenize` and llama-server's `/completion` do;
    /// control text such as `</think>` therefore needs no override of
    /// `tokenize_control`. Chat prompts keep caller text as text
    /// ([`Self::render_and_tokenize`]).
    fn tokenize(&self, text: &str) -> Result<Vec<Token>> {
        let mut tokens = Vec::new();
        self.vocab
            .tokenize_rendered_chat(text.as_bytes(), &mut tokens);
        runner_tokens(&tokens)
    }

    /// `RenderAndTokenize`: caller text never becomes a control token.
    fn render_and_tokenize(&self, request: &ChatRequest) -> Result<Option<Vec<Token>>> {
        let (messages, tools, options) = Self::template_input(request)?;
        let tokens = chat_template::encode_chat(&self.vocab, &messages, &tools, &options);
        if tokens.is_empty() {
            return Ok(None);
        }
        runner_tokens(&tokens).map(Some)
    }

    fn render_prompt(&self, request: &ChatRequest) -> Result<Option<String>> {
        Self::render(request).map(Some)
    }

    fn prepare_prompt(
        &self,
        request: &ChatRequest,
    ) -> Result<Option<TextPreparedPrompt<NoPromptContext>>> {
        if request.messages.iter().any(|m| !m.images.is_empty()) {
            return Err(Error::invalid("model does not support image input"));
        }
        let Some(tokens) = self.render_and_tokenize(request)? else {
            return Ok(None);
        };
        // DeepSeek joins adjacent user and tool messages into one user
        // block, so a new user turn after a discarded assistant can also
        // change the final token before the generation suffix: the stable
        // frontier comes from the renderer and tokenizer.
        let mut continuation = request.clone();
        continuation
            .messages
            .push(gufo_core::text::ChatMessage::new(ChatRole::User, ""));
        let cache_prefix_tokens = match self.render_and_tokenize(&continuation)? {
            Some(continued) => tokens
                .iter()
                .zip(&continued)
                .take_while(|(a, b)| a == b)
                .count(),
            None => 0,
        };
        Ok(Some(TextPreparedPrompt {
            tokens,
            context: None,
            cache_prefix_tokens,
        }))
    }

    fn poll_device(&self) -> text::DeviceStatus {
        device_status(self.device_probe.poll())
    }

    fn tool_format(&self) -> ToolFormat {
        ToolFormat::DeepSeek
    }

    fn initial_output_state(&self, request: &ChatRequest) -> InitialOutputState {
        if chat_template::resolve_chat_options(&request.reasoning).enable_thinking {
            InitialOutputState::Reasoning
        } else {
            InitialOutputState::Content
        }
    }

    fn build_constraint_vocabulary(&self) -> Result<ConstraintVocabulary> {
        ConstraintVocabulary::new(self.vocab.len() as u32, |id| {
            Ok(Piece {
                text: self.vocab.token_text(id as i32),
                stop: self.vocab.is_stop(id as i32),
            })
        })
    }

    fn decode(&self, tokens: &[Token]) -> Result<Vec<u8>> {
        let mut text = Vec::new();
        for &token in tokens {
            text.extend(self.vocab.token_text(engine_token(token)?));
        }
        Ok(text)
    }

    fn create_sampler(&self, config: &SamplingConfig, prompt: &[Token]) -> Result<SamplerState> {
        SamplerState::new(config.clone(), prompt)
    }

    fn preview_first_token(
        &self,
        state: &mut DeepSeekState,
        sampler: &mut SamplerState,
    ) -> Result<Option<TextDecodeSelection>> {
        state.check_running()?;
        if state.position >= self.max_context as usize {
            return Ok(Some(TextDecodeSelection {
                stop: true,
                ..TextDecodeSelection::default()
            }));
        }
        let logits = state.session.logits().ok_or_else(|| {
            engine_error("DeepSeek token preview failed: session has no valid checkpoint".into())
        })?;
        let token = sampler.sample(logits)? as i32;
        Ok(Some(TextDecodeSelection {
            stop: state.stop_at_eos && self.is_stop(token),
            token: token as Token,
            piece: self.piece(token),
            logprobs: collect_logprobs(logits, token as TokenId, sampler.config().logprobs)?,
        }))
    }

    fn prepare_prefix_reuse(&self, state: &mut DeepSeekState, prefix: &[Token]) -> Result<()> {
        state.check_running()?;
        if state.position != prefix.len() {
            return Err(Error::logic(
                "DeepSeek reused prefix does not match checkpoint",
            ));
        }
        state.session.begin_request();
        Ok(())
    }

    fn prefill(
        &self,
        state: &mut DeepSeekState,
        prompt: &[Token],
        offset: usize,
        max_input_tokens: usize,
    ) -> Result<TextPrefillStep> {
        match self.start_prefill(state, prompt, offset, max_input_tokens, 1)? {
            TextPrefillProgress::Done(step) => Ok(step),
            _ => Err(Error::logic("DeepSeek prefill stopped an unsplit pass")),
        }
    }

    /// Gufo's fixed 2 GiB: with the host's 512 MiB every request grows the
    /// backing by a segment of state pages, and a growth that waits for a
    /// running graph capture slows the decoders beside it (DSpark serving
    /// against Gufo 0.36.0, paired rounds: time to first token +2.3 %, three
    /// of eight rounds above 1.8 s; with 2 GiB +0.2 to +1.7 %, four
    /// concurrent requests even), for 1.5 GiB more RAM held when idle.
    fn ram_cache_reserve_bytes(&self) -> Option<usize> {
        Some(2 << 30)
    }

    /// Gufo's 1 GiB, as for the 27B: concurrent requests capture more than
    /// 512 MiB between prefills.
    fn ram_cache_short_grow_ahead_bytes(&self) -> Option<usize> {
        Some(1 << 30)
    }

    /// The decodes between layer groups, batched ones and DSpark
    /// verification included, use the engine's decode workspace
    /// (`rocm_graph_yield_prefill`).
    fn scheduling_profile(&self) -> TextSchedulingProfile {
        TextSchedulingProfile {
            pass_tokens: prefill_capacity(self.max_context) as usize,
            max_layer_groups: MAX_PREFILL_LAYER_GROUPS,
            max_yield_decode_width: MAX_BATCH_WIDTH,
        }
    }

    fn begin_prefill(
        &self,
        state: &mut DeepSeekState,
        pass: TextPrefillPass<'_>,
    ) -> Result<TextPrefillProgress> {
        if !pass.boundaries.is_empty() {
            return Err(Error::logic(
                "DeepSeek does not support in-pass checkpoints",
            ));
        }
        self.start_prefill(
            state,
            pass.prompt,
            pass.offset,
            pass.max_input_tokens,
            pass.layer_groups,
        )
    }

    fn resume_prefill(&self, state: &mut DeepSeekState) -> Result<TextPrefillProgress> {
        let step = state
            .paused_step
            .take()
            .ok_or_else(|| Error::logic("DeepSeek state has no paused prefill pass"))?;
        let progress = {
            let mut engine = self.exec();
            state.session.resume_sync(&mut engine)
        };
        Self::finish_prefill(state, progress, step)
    }

    fn select_next(
        &self,
        state: &mut DeepSeekState,
        sampler: &mut SamplerState,
    ) -> Result<TextDecodeSelection> {
        state.check_running()?;
        if state.position >= self.max_context as usize {
            return Ok(TextDecodeSelection {
                stop: true,
                ..TextDecodeSelection::default()
            });
        }
        // A sampled DSpark cycle may have drawn the next token already.
        let mut token = state.session.take_pending_dspark_token();
        let mut logprobs = None;
        if token < 0 || sampler.config().logprobs.is_some() {
            let logits = state.session.logits().ok_or_else(|| {
                engine_error(
                    "DeepSeek token selection failed: session has no valid checkpoint".into(),
                )
            })?;
            if token < 0 {
                token = sampler.sample(logits)? as i32;
            }
            logprobs = collect_logprobs(logits, token as TokenId, sampler.config().logprobs)?;
        }
        let stop = state.stop_at_eos && self.is_stop(token);
        Ok(TextDecodeSelection {
            stop,
            token: token as Token,
            piece: if stop { Vec::new() } else { self.piece(token) },
            logprobs,
        })
    }

    fn advance(&self, state: &mut DeepSeekState, token: Token) -> Result<()> {
        state.check_running()?;
        let token = engine_token(token)?;
        continuation::guard_writes(state, state.position, state.position + 1)?;
        let mut engine = self.exec();
        state
            .session
            .eval(&mut engine, token)
            .map_err(|e| engine_error(format!("DeepSeek decode failed: {e}")))?;
        state.position += 1;
        Ok(())
    }

    fn decode_step(
        &self,
        state: &mut DeepSeekState,
        max_tokens: usize,
        sampler: &mut SamplerState,
    ) -> Result<TextDecodeStep> {
        state.check_running()?;
        if !self.use_dspark {
            return text::default_decode_step(self, state, max_tokens, sampler);
        }
        if max_tokens == 0 {
            return Err(Error::invalid(
                "DeepSeek DSpark decode budget must be at least one token",
            ));
        }
        if state.position >= self.max_context as usize {
            return Ok(TextDecodeStep {
                stop: true,
                ..TextDecodeStep::default()
            });
        }
        continuation::guard_writes(state, state.position, state.position + DSPARK_WRITE_ROWS)?;
        let mut decodes = [TextRunnerDecode {
            state,
            max_tokens,
            sampler,
        }];
        let mut steps = self
            .try_dspark_cohort(&mut decodes)?
            .ok_or_else(|| engine_error("DeepSeek DSpark decode cancelled".into()))?;
        Ok(steps.remove(0))
    }

    fn decode_batch(
        &self,
        decodes: &mut [TextRunnerDecode<'_, DeepSeekState, SamplerState>],
    ) -> Result<Vec<Result<TextDecodeStep>>> {
        for decode in decodes.iter() {
            decode.state.check_running()?;
        }
        if !self.use_dspark || decodes.len() < 2 || decodes.len() > 8 {
            return Ok(text::default_decode_batch(self, decodes));
        }
        for decode in decodes.iter() {
            let position = decode.state.position;
            continuation::guard_writes(decode.state, position, position + DSPARK_WRITE_ROWS)?;
        }
        // Requests at the context limit stop; the others step together.
        let full: Vec<bool> = decodes
            .iter()
            .map(|d| d.state.position >= self.max_context as usize)
            .collect();
        let mut active: Vec<TextRunnerDecode<'_, DeepSeekState, SamplerState>> = decodes
            .iter_mut()
            .zip(&full)
            .filter(|(_, full)| !**full)
            .map(|(d, _)| TextRunnerDecode {
                state: &mut *d.state,
                max_tokens: d.max_tokens,
                sampler: &mut *d.sampler,
            })
            .collect();
        let mut active_steps = match active.len() {
            0 => Vec::new(),
            1 => {
                let first = &mut active[0];
                vec![self.decode_step(&mut *first.state, first.max_tokens, &mut *first.sampler)]
            }
            _ => match self.try_dspark_cohort(&mut active)? {
                Some(steps) => steps.into_iter().map(Ok).collect(),
                // Isolate a cancelled request instead of failing its peers.
                None => text::default_decode_batch(self, &mut active),
            },
        }
        .into_iter();
        Ok(full
            .iter()
            .map(|&full| {
                Ok(if full {
                    TextDecodeStep {
                        stop: true,
                        ..TextDecodeStep::default()
                    }
                } else {
                    active_steps
                        .next()
                        .unwrap_or_else(|| Ok(TextDecodeStep::default()))?
                })
            })
            .collect())
    }

    fn advance_batch(
        &self,
        advances: &mut [TextRunnerAdvance<'_, DeepSeekState>],
    ) -> Result<Vec<Result<()>>> {
        if advances.len() < 2 || advances.len() > 8 {
            return Err(Error::invalid(
                "DeepSeek batched decode requires two to eight sessions",
            ));
        }
        for advance in advances.iter() {
            advance.state.check_running()?;
            let position = advance.state.position;
            continuation::guard_writes(advance.state, position, position + 1)?;
        }
        let tokens = advances
            .iter()
            .map(|a| engine_token(a.token))
            .collect::<Result<Vec<_>>>()?;
        let interrupted = {
            let mut engine = self.exec();
            let mut items: Vec<(&mut Session, i32)> = advances
                .iter_mut()
                .zip(&tokens)
                .map(|(a, &token)| (&mut a.state.session, token))
                .collect();
            match Session::eval_batch(&mut engine, &mut items) {
                Ok(()) => false,
                Err(e) if e.interrupted => true,
                Err(e) => return Err(engine_error(format!("DeepSeek batch decode failed: {e}"))),
            }
        };
        // A cancelled request is rejected before any session moves: advance
        // the others alone instead of failing every client of the batch.
        if interrupted {
            return Ok(text::default_advance_batch(self, advances));
        }
        for advance in advances.iter_mut() {
            advance.state.position += 1;
        }
        Ok(advances.iter().map(|_| Ok(())).collect())
    }

    fn checkpoint_position(&self, state: &DeepSeekState) -> Result<usize> {
        state.check_running()?;
        Ok(state.position)
    }

    /// `CreateComponentCacheResources`: the HIP backing of the DeepSeek
    /// adapter.
    fn create_cache_resources(
        &self,
        ledger: &gufo_cache::ResourceLedger,
        ram_bytes: usize,
    ) -> Result<text::ComponentCacheResources<DeepSeekState>> {
        let _ = ram_bytes;
        let adapter = DeepSeekAdapter::new(
            self.exec.clone(),
            self.use_dspark,
            self.max_context,
            self.component_identity.clone(),
            self.sessions,
        )
        .map_err(Error::invalid)?;
        let adapter: Arc<dyn gufo_cache::Adapter<Slot = DeepSeekState>> = Arc::new(adapter);
        let hooks = text::component_cache_hooks();
        Ok(gufo_hip::cache_backing::component_cache_resources(
            adapter, ledger, hooks,
        )?)
    }

    /// `ReconcileComponentState`: the restored position.
    fn reconcile_state(&self, state: &mut DeepSeekState, position: usize) -> Result<()> {
        state.paused_step = None;
        state.position = position;
        Ok(())
    }
}

fn runner_tokens(tokens: &[i32]) -> Result<Vec<Token>> {
    tokens
        .iter()
        .map(|&t| {
            Token::try_from(t).map_err(|_| Error::invalid("DeepSeek token ID must not be negative"))
        })
        .collect()
}

fn engine_token(token: Token) -> Result<i32> {
    i32::try_from(token).map_err(|_| Error::invalid("DeepSeek token ID exceeds engine range"))
}

fn engine_tokens(tokens: &[Token]) -> Result<Vec<i32>> {
    tokens.iter().map(|&t| engine_token(t)).collect()
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::{compatibility_identity, native_context};

    /// A GGUF header with no tensors and `deepseek4.context_length` as the
    /// given GGUF value type (4: u32, 10: u64) and value, or without it.
    fn header(context: Option<(u32, u64)>) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&0x4655_4747u32.to_le_bytes());
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&0u64.to_le_bytes());
        out.extend_from_slice(&u64::from(context.is_some()).to_le_bytes());
        if let Some((ty, value)) = context {
            let key = b"deepseek4.context_length";
            out.extend_from_slice(&(key.len() as u64).to_le_bytes());
            out.extend_from_slice(key);
            out.extend_from_slice(&ty.to_le_bytes());
            let bytes = if ty == 4 { 4 } else { 8 };
            out.extend_from_slice(&value.to_le_bytes()[..bytes]);
        }
        while out.len() < 32 || !out.len().is_multiple_of(32) {
            out.push(0);
        }
        out
    }

    /// `continuation_identity_test.cpp`: the identities of a disk cache
    /// shared with C++, byte for byte, and the fingerprint check.
    #[test]
    fn compatibility_identities_match_the_cpp_goldens() {
        let fixture = |name: &str| {
            std::fs::read(format!(
                "{}/../../../tests/models/deepseek_v4_flash/fixtures/continuation_identity/{name}.txt",
                env!("CARGO_MANIFEST_DIR")
            ))
            .unwrap()
        };
        let artifact = "a".repeat(64);
        let draft = "b".repeat(64);
        for (name, artifact, support, context, limit) in [
            ("dspark", &artifact, draft.as_str(), 4096, 4),
            ("target-only", &artifact, "", 4096, 4),
            ("target-only-minimum", &artifact, "", 4096, 1),
            ("no-draft", &artifact, draft.as_str(), 4096, 0),
            ("context", &artifact, draft.as_str(), 131072, 4),
            ("draft-limit", &artifact, draft.as_str(), 4096, 7),
            ("artifact", &draft, artifact.as_str(), 4096, 4),
            ("empty-support", &artifact, "", 4096, 0),
        ] {
            assert_eq!(
                compatibility_identity(artifact, support, context, limit).unwrap(),
                fixture(name),
                "{name}"
            );
        }
        for bad in [
            String::new(),
            "a".repeat(63),
            "A".repeat(64),
            "g".repeat(64),
            "a".repeat(65),
        ] {
            let error = compatibility_identity(&bad, &draft, 4096, 4).unwrap_err();
            assert!(
                error
                    .to_string()
                    .contains("DeepSeek disk cache requires an artifact fingerprint"),
                "{bad}"
            );
        }
    }

    /// #946: without `--context` a runner serves the native context, and a
    /// GGUF without a usable one asks for `--context`.
    #[test]
    fn native_context_comes_from_the_gguf() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("model.gguf");
        let context = |value| {
            std::fs::write(&path, header(value)).unwrap();
            native_context(&path).map_err(|e| e.to_string())
        };
        assert_eq!(context(Some((4, 1_048_576))), Ok(1_048_576));
        assert_eq!(context(Some((10, 2))), Ok(2));
        assert_eq!(context(Some((10, u64::from(u32::MAX)))), Ok(u32::MAX));
        for invalid in [None, Some((4, 0)), Some((4, 1)), Some((10, 1 << 32))] {
            let error = context(invalid).unwrap_err();
            assert!(
                error.contains("GGUF has no valid native context length; specify --context"),
                "{invalid:?}: {error}"
            );
        }
    }
}
