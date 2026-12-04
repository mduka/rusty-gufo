//! The serving runner of Inkling 2 Mini (`runner.{hpp,cpp}`): one engine
//! session per request, the model's block framing as streamed text, the
//! runner-level token masks of tool calls and reasoning budgets, decode
//! steps that select each request's next token from the step's own logits
//! (the device argmax of greedy requests, the device draw of linear
//! sampling), batched across requests. The component cache's adapter
//! (`continuation.rs`) creates the states and moves their components.
//!
//! With `--mmproj` the vision encoder turns a request's images into the
//! rows that replace their placeholder tokens ([`crate::vision::prompt`]).
//!
//! Where this port differs from Gufo v0.39.0:
//!
//! - A prefill pass split into layer groups returns
//!   [`TextPrefillProgress::Paused`] between them, where the C++ engine
//!   calls the host's yield; the state holds the paused pass
//!   ([`Engine::begin_forward`]). A step is at most one ubatch, as in the
//!   C++, and its in-pass checkpoints are exposed after its last group
//!   ([`crate::continuation`]), where the C++ consumer reads each inside the
//!   pass; the session's rows are the same.
//! - The selection threads are scoped threads of each call, not a pool
//!   that stays up between steps (`LanePool`); the lanes, their split and
//!   the tokens and draws are the C++'s.

use std::cell::Cell;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Instant;

use gufo_core::gguf::{Gguf, open_error};
use gufo_core::gguf_identity;
use gufo_core::json_constraint::{ConstraintVocabulary, Piece, ToolFormat};
use gufo_core::prompt_lookup::{self as lookup, PromptLookup};
use gufo_core::sampling::{SamplerState, SamplingConfig, collect_logprobs};
use gufo_core::text::{
    self, CancellationCheck, ChatRequest, ContinuationInputPrefix, Error, InitialOutputState,
    PromptContext, ReasoningMarkup, ReasoningTags, Result, TextDecodeSelection, TextDecodeStep,
    TextExecutionPlan, TextModelRunner, TextPrefillPass, TextPrefillProgress, TextPrefillStep,
    TextPreparedPrompt, TextRunnerAdvance, TextRunnerCapabilities, TextRunnerDecode,
    TextRunnerDescriptor, TextRunnerMeasuredResources, TextRunnerResourceClaim,
    TextSchedulingProfile, Token, ToolChoice,
};
use gufo_hip::{DeviceProbe, DeviceProbeStatus, MappedFile};

use crate::continuation::{
    self, ComponentSlot, InPassStep, Inkling2Adapter, Reached, STATE_ABI, guard_writes,
};
use crate::drafter::{self, Coupled};
use crate::dspark_policy::{
    CopyBackoff, DsparkBackoff, DsparkCalibration, DsparkCosts, choose_dspark_batch_widths,
    choose_dspark_width,
};
use crate::engine::{
    self, CP_CONV_FLOATS, Engine, ForwardProgress, LinearSample, MAX_BATCH_VERIFY_ROWS,
    MAX_DECODE_BATCH, MAX_PASS_CHECKPOINTS, MAX_VERIFY_ROWS, PassCall, PrefillCheckpoint,
    ProposeRequest, Session,
};
use crate::state_layout::{Block, can_capture_in_pass};
use crate::text::gguf_meta::TokenizerData;
use crate::text::gufo_adapter as ga;
use crate::text::tokenizer::Tokenizer;
use crate::text::tool_dialect as dialect;
use crate::vision::prompt::{
    PromptImage, Vision, cache_identity, image_counts, place_images, refuse_images,
};

/// The model ID the runner serves (`kModelId`).
pub const MODEL_ID: &str = "inkling-2-mini";
/// Prompt tokens of a pass while another request could join or decodes: an
/// arrival waits for at most one such pass (about 0.9 s). A prompt nobody
/// can join takes the engine's wider passes (`kSharedPassTokens`).
const SHARED_PASS_TOKENS: usize = 2048;
/// Prompt tokens of one prefill step: one engine ubatch (`kMaxStepTokens`).
const MAX_STEP_TOKENS: usize = 4096;
/// Layer groups a prefill pass may be split into (`kMaxLayerGroups`).
const MAX_LAYER_GROUPS: usize = 16;
/// The context the model was trained for (`NativeContext`'s fallback).
const NATIVE_CONTEXT: u32 = 1_048_576;

static NEXT_RUNNER: AtomicU64 = AtomicU64::new(1);

/// Rows of an ordinary DSpark verification: the anchor and seven drafts
/// (`kNarrowRows`).
const NARROW_ROWS: usize = drafter::MAX_DRAFT + 1;
/// Generated tokens that must match a source beyond the DFlash2 drafter's
/// window before it is copied (`kFarMinMatch`).
const FAR_MIN_MATCH: usize = 6;
/// Host sampler passes that run one after another on the calling thread,
/// which is warm and has the sampler's own threads to itself (0.4 ms a
/// row; a selection thread started for one row costs more): more are spread
/// over the selection threads (`kSerialRows`).
const SERIAL_ROWS: usize = 3;

thread_local! {
    /// The thread runs a lane of [`Inkling2Runner::for_each_lane`]: a call
    /// from inside one runs its indices alone (the C++ pool takes one `Run`
    /// at a time).
    static IN_LANE: Cell<bool> = const { Cell::new(false) };
}

/// Runs `f(0 .. n)`, of which `sampled` make a host sampler pass over the
/// vocabulary (`ForEachLane`). Up to [`SERIAL_ROWS`] of those run one after
/// another on this thread; more are spread over up to `threads` selection
/// threads: the caller starts at once and each thread takes the next index
/// left. A call from inside a lane runs its indices alone.
fn for_each_lane(threads: usize, n: usize, sampled: usize, f: impl Fn(usize) + Sync) {
    if sampled <= SERIAL_ROWS || threads == 0 || n < 2 || IN_LANE.get() {
        (0..n).for_each(f);
        return;
    }
    let next = AtomicUsize::new(0);
    let work = || {
        let outer = IN_LANE.replace(true);
        loop {
            let k = next.fetch_add(1, Ordering::Relaxed);
            if k >= n {
                break;
            }
            f(k);
        }
        IN_LANE.set(outer);
    };
    std::thread::scope(|scope| {
        for _ in 0..threads.min(n - 1) {
            scope.spawn(work);
        }
        work();
    });
}

/// A slot's value, whatever a panicking lane left (the scope re-raises
/// the panic).
fn slot<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The drafter a runner loads (`--speculative`): both run behind the same
/// speculative loop (`Engine::propose`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Drafting {
    #[default]
    None,
    /// `--speculative dspark --dspark-model`.
    Dspark,
    /// `--speculative dflash2 --dflash-model`.
    Dflash2,
}

/// What the runner loads (`TextRunnerOptions` as the provider reads them).
#[derive(Debug, Clone, Default)]
pub struct RunnerOptions {
    pub model_path: PathBuf,
    /// Positions of each session; zero takes the native context.
    pub max_context: u32,
    /// A disk cache: the checkpoints' identity fingerprints the artifact.
    pub persistence: bool,
    pub drafting: Drafting,
    /// The drafter's GGUF (with a drafter).
    pub draft_model_path: PathBuf,
    /// Proposals per request and cycle (`--draft-tokens`; the drafter's
    /// block of seven at most).
    pub max_draft_tokens: u32,
    /// The vision projector's GGUF (`--mmproj`); empty: images are refused.
    pub vision_model_path: PathBuf,
}

/// Whether `path` is an Inkling 2 Mini GGUF (`ProbeInkling2`).
pub fn supports(path: &Path) -> bool {
    crate::probe::probe_inkling2(path)
}

/// The context the model was trained for (1,048,576 for Inkling 2 Mini):
/// the default when the command line names none (`NativeContext`).
pub fn native_context(gguf: &Gguf<'_>) -> u32 {
    let arch = gguf.string("general.architecture").unwrap_or(b"inkling2");
    gguf.u32(&format!("{}.context_length", String::from_utf8_lossy(arch))).unwrap_or(NATIVE_CONTEXT)
}

fn engine_error(e: engine::Error) -> Error {
    match e {
        engine::Error::Cancelled => Error::runtime("generation cancelled"),
        engine::Error::Failed(why) => Error::runtime(why),
    }
}

fn engine_token(token: Token) -> Result<i32> {
    i32::try_from(token).map_err(|_| Error::invalid("Inkling 2 Mini token ID exceeds engine range"))
}

/// The serving view of a device probe.
fn device_status(status: DeviceProbeStatus) -> text::DeviceStatus {
    match status {
        DeviceProbeStatus::Usable => text::DeviceStatus::Usable,
        DeviceProbeStatus::Pending => text::DeviceStatus::Pending,
        DeviceProbeStatus::Lost => text::DeviceStatus::Lost,
    }
}

/// Where the generated text stands inside the model's block structure and
/// what the request's tools allow (`Inkling2State`'s fields besides the
/// session). `block` lives with the slot: it is part of a checkpoint's
/// metadata; the rest is per request ([`TextModelRunner::set_prompt_context`]).
#[derive(Debug, Clone)]
pub(crate) struct Turn {
    pub block: Block,
    /// False for an `ignore_eos` request.
    pub stop_at_eos: bool,
    /// A reasoning budget closed the thought: no second thinking block may
    /// open (the model reopens one right after the forced close).
    budget_closed: bool,
    /// A thought of this turn closed. With a call required no second one
    /// may open (#1528).
    thought_closed: bool,
    /// A call is required: after a header the model writes a thought
    /// (unless a budget closed it) or one declared function name, then the
    /// invoke token. Ends at the call's invoke token.
    call_required: bool,
    /// Token ids of each declared name as the template writes it.
    call_names: Vec<Vec<Token>>,
    /// The name tokens written since the last header.
    call_prefix: Vec<Token>,
    /// At most one call: once a call's block closes only the stop token
    /// follows (#1529, #1532).
    single_call: bool,
    call_done: bool,
    /// Any text after a header may head a call: it is held back until the
    /// block shows whether it is a call or text (#1451).
    header_names: bool,
    /// The token a step selected after its last committed one but did not
    /// emit; the next step (or `select_next`) emits it first.
    pending: Option<TextDecodeSelection>,
    /// Copy drafts: the request's committed tokens (prompt and generated,
    /// valid when `history_ok`). They only propose: every token is still
    /// the one verification selects.
    history: Vec<i32>,
    history_ok: bool,
    /// The request's images (set by `set_prompt_context`; `None` for a
    /// text-only prompt).
    prompt: Option<Arc<Inkling2PromptContext>>,
}

impl Default for Turn {
    fn default() -> Self {
        Self {
            block: Block::Idle,
            stop_at_eos: true,
            budget_closed: false,
            thought_closed: false,
            call_required: false,
            call_names: Vec::new(),
            call_prefix: Vec::new(),
            single_call: false,
            call_done: false,
            header_names: false,
            pending: None,
            history: Vec::new(),
            history_ok: false,
            prompt: None,
        }
    }
}

/// A request's drafting state (`Inkling2State`'s `backoff`, `lookup`,
/// `copy_backoff` and wide copies). Per request.
#[derive(Default)]
pub(crate) struct Spec {
    backoff: DsparkBackoff,
    /// The index of [`Turn::history`].
    lookup: PromptLookup<i32>,
    copy_backoff: CopyBackoff,
    /// Wide copies (a request decoding alone): `copy_run` when the last
    /// cycle's copied proposals were all kept (the next cycle copies
    /// first); `copy_rows` the rows a copy may verify ([`NARROW_ROWS`],
    /// doubling to [`MAX_VERIFY_ROWS`] after two whole copies of that width
    /// in a row, back to [`NARROW_ROWS`] after any rejected copy).
    copy_run: bool,
    copy_rows: usize,
    copy_streak: usize,
}

impl Spec {
    /// Rows a wide copy may verify now, the anchor included (`CopyRows`).
    fn copy_rows(&self) -> usize {
        self.copy_rows.max(NARROW_ROWS)
    }
}

/// Which of the shared acceptance calibrations a proposal's outcome
/// teaches (`cal_`, `cal_coupled_`, `cal_copy_`, `cal_copy_sampled_`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CalKind {
    Drafted,
    Coupled,
    Copied,
    CopiedSampled,
}

/// The DSpark width policy, shared by the requests (what `dsp_mutex_`
/// guards).
struct Policy {
    cal: DsparkCalibration,
    cal_coupled: DsparkCalibration,
    /// Copied proposals (prompt lookup) of greedy and of sampled requests.
    cal_copy: DsparkCalibration,
    cal_copy_sampled: DsparkCalibration,
    /// What a plain step costs greedy and sampled requests.
    plain_greedy_ms: f64,
    plain_sampled_ms: f64,
    costs: DsparkCosts,
    /// Batched cycles: costs by total rows (several sessions' rows; plain
    /// batched steps too) and a back-off per batch width.
    costs_batch: DsparkCosts,
    batch_backoff: [DsparkBackoff; MAX_DECODE_BATCH + 1],
    /// Measured plain batched steps by request count (0: none yet).
    plain_batch_ms: [f64; MAX_DECODE_BATCH + 1],
}

impl Policy {
    fn new(dflash2: bool) -> Self {
        let mut policy = Self {
            cal: DsparkCalibration::default(),
            cal_coupled: DsparkCalibration::default(),
            cal_copy: DsparkCalibration::default(),
            cal_copy_sampled: DsparkCalibration::default(),
            plain_greedy_ms: 20.2,
            plain_sampled_ms: 20.8,
            costs: DsparkCosts::default(),
            costs_batch: DsparkCosts::batched(),
            batch_backoff: [DsparkBackoff::default(); MAX_DECODE_BATCH + 1],
            plain_batch_ms: [0.0; MAX_DECODE_BATCH + 1],
        };
        if dflash2 {
            policy.cal = DsparkCalibration::dflash2(false);
            policy.cal_coupled = DsparkCalibration::dflash2(true);
        } else {
            policy.costs = policy.costs.dspark();
            policy.costs_batch = policy.costs_batch.dspark();
        }
        policy
    }

    fn cal(&self, kind: CalKind) -> &DsparkCalibration {
        match kind {
            CalKind::Drafted => &self.cal,
            CalKind::Coupled => &self.cal_coupled,
            CalKind::Copied => &self.cal_copy,
            CalKind::CopiedSampled => &self.cal_copy_sampled,
        }
    }

    fn cal_mut(&mut self, kind: CalKind) -> &mut DsparkCalibration {
        match kind {
            CalKind::Drafted => &mut self.cal,
            CalKind::Coupled => &mut self.cal_coupled,
            CalKind::Copied => &mut self.cal_copy,
            CalKind::CopiedSampled => &mut self.cal_copy_sampled,
        }
    }
}

/// A request's session and its cache slot (`Inkling2State` with its
/// `Inkling2Slot`).
pub struct Inkling2State {
    pub(crate) session: Session,
    pub(crate) component: ComponentSlot,
    pub(crate) turn: Turn,
    pub(crate) spec: Spec,
    /// A prefill step stopped at its in-pass checkpoints; the state takes
    /// no other work until it ends.
    pub(crate) pass: Option<InPassStep>,
    /// A prefill step whose pass waits between two layer groups (in the
    /// session); the state takes no other work until it ends.
    pub(crate) paused: Option<PausedStep>,
    /// Polled between a prefill pass's visits.
    cancelled: Option<CancellationCheck>,
}

/// A prefill step whose pass is paused between two layer groups: what the
/// step does when the pass ends (`Prefill`, `PrefillThrough` after
/// `Engine::Forward` returns).
pub(crate) struct PausedStep {
    /// The step's first token and its tokens (for the input rows of a
    /// resumed call).
    offset: usize,
    consumed: usize,
    /// Each boundary's block, and the boundaries the pass reached.
    blocks: Vec<Block>,
    reached: Vec<Reached>,
    /// The block after the step, and with a drafter the history of copy
    /// drafts, when the step ends the prompt.
    decode_ready: bool,
    end_block: Block,
    history: Option<Vec<i32>>,
}

impl Inkling2State {
    pub(crate) fn new(session: Session) -> Self {
        Self {
            session,
            component: ComponentSlot::default(),
            turn: Turn::default(),
            spec: Spec::default(),
            pass: None,
            paused: None,
            cancelled: None,
        }
    }

    /// The engine session (position and logits for checks).
    pub fn session(&self) -> &Session {
        &self.session
    }

    /// Where the text stands in the model's block structure.
    pub fn block(&self) -> Block {
        self.turn.block
    }
}

impl text::TextRunnerState for Inkling2State {
    fn invalidate(&mut self) {
        // Transfers reading an exposed checkpoint settle before the step
        // and its storage go.
        self.component.set_boundary(None);
        let _ = continuation::invalidate_slot(self);
        self.turn.pending = None;
    }

    fn set_cancellation_check(&mut self, check: Option<CancellationCheck>) {
        self.cancelled = check;
    }

    fn set_stop_at_eos(&mut self, stop_at_eos: bool) -> Result<()> {
        self.turn.stop_at_eos = stop_at_eos;
        Ok(())
    }

    fn measured_resources(&self) -> TextRunnerMeasuredResources {
        TextRunnerMeasuredResources {
            per_request_state_bytes: Some(self.session.allocated_bytes()),
            temporary_scratch_bytes: Some(0),
        }
    }

    /// The account every global K/V region of the session charges.
    fn state_account(&self) -> Option<Arc<gufo_mem::StateAccount>> {
        self.session.account().cloned()
    }
}

/// Refuses work on a state whose prefill step stopped at a checkpoint or
/// between two layer groups.
fn check_running(state: &Inkling2State) -> Result<()> {
    if state.pass.is_some() {
        return Err(Error::logic("Inkling 2 Mini state has a prefill step at a checkpoint"));
    }
    if state.paused.is_some() || state.session.paused() {
        return Err(Error::logic("Inkling 2 Mini state has a paused prefill pass"));
    }
    Ok(())
}

/// What a request tells the runner beyond its tokens
/// (`Inkling2PromptContext`).
#[derive(Debug, Default)]
pub struct Inkling2PromptContext {
    call_required: bool,
    single_call: bool,
    call_names: Vec<Vec<Token>>,
    /// Any text after a header may head a call.
    header_names: bool,
    /// The prompt's tokens, the history of copy drafts (with a drafter).
    tokens: Vec<i32>,
    /// The request's images, placed at their placeholders.
    images: Vec<PromptImage>,
    /// With images: the encoder's and every image's identity, and the
    /// identities of the prefixes before each image ([`cache_identity`]).
    cache_identity: Vec<u8>,
    cache_prefixes: Vec<ContinuationInputPrefix>,
}

impl PromptContext for Inkling2PromptContext {
    fn cache_identity(&self) -> &[u8] {
        &self.cache_identity
    }

    fn cache_prefixes(&self) -> &[ContinuationInputPrefix] {
        &self.cache_prefixes
    }

    /// Tool names and the call requirement come from the request, not its
    /// tokens. Image rows sit at token positions. Copy drafts only propose,
    /// so another tokenization of the same text costs drafts, never output
    /// (`TokenizationIndependent`).
    fn tokenization_independent(&self) -> bool {
        self.images.is_empty()
    }
}

/// How a request's next row is selected (`RowMode`): greedy requests take
/// the device argmax, requests that sample with temperature only the
/// device's linear draw.
/// Requests that sample with temperature only get coupled proposals: the
/// drafter draws each with the uniform the request's sampler will use for
/// that row.
#[derive(Debug, Clone, Copy, Default)]
struct RowMode {
    greedy: bool,
    coupled: bool,
    gpu_linear: bool,
    cp: Coupled,
}

/// One row's selection inputs of a decode step (`Resolve` for a step
/// without proposals).
struct RowResult<'a> {
    argmax: i32,
    /// The device's linear draw and the RNG state after it.
    linear: Option<(i32, u64)>,
    /// The row's logits on the host.
    host: Option<&'a [f32]>,
    /// The row's index in the step's logits (a greedy row the masks refuse
    /// reads its logits).
    row: usize,
}

pub struct Inkling2Runner {
    engine: Arc<Mutex<Engine>>,
    tok: Tokenizer,
    device_probe: DeviceProbe,
    max_context: u32,
    identity: Vec<u8>,
    durable: bool,
    batch_capable: bool,
    weight_bytes: usize,
    session_bytes: usize,
    demand_mapped_bytes: usize,
    ubatch: u32,
    ring_window: u32,
    vocab_text: usize,
    t_header: Token,
    t_text: Token,
    t_thinking: Token,
    t_end_message: Token,
    t_invoke: Token,
    /// Proposals per request and cycle (0: no drafter).
    max_draft: usize,
    /// The drafter is DFlash2's.
    dflash2: bool,
    /// Context rows the drafter reads (copies from beyond them: `CopyFar`).
    draft_window: usize,
    policy: Mutex<Policy>,
    /// Threads beside the caller for the requests' host selections (up to
    /// eight rows a step): `min(7, cores - 1)`.
    selection_threads: usize,
    /// The encoder of `--mmproj` and the image cache.
    vision: Option<Vision>,
}

impl Inkling2Runner {
    /// Loads the model (`CreateInkling2TextRunner`).
    pub fn load(options: &RunnerOptions) -> Result<Self> {
        let path = &options.model_path;
        let file = MappedFile::open(path).map_err(|e| {
            Error::runtime(format!("inkling2: cannot open {}", open_error(path, &e)))
        })?;
        let (tok, native) = {
            let gguf = Gguf::parse(file.bytes()).map_err(|e| {
                Error::runtime(format!("inkling2: cannot open {}: {e}", path.display()))
            })?;
            let tok = Tokenizer::from_gguf(&gguf)
                .map_err(|e| Error::runtime(format!("inkling2: tokenizer: {e}")))?;
            (tok, native_context(&gguf))
        };
        let max_context = if options.max_context != 0 { options.max_context } else { native };
        let drafting = options.drafting != Drafting::None;
        if drafting && options.draft_model_path.as_os_str().is_empty() {
            return Err(Error::invalid(if options.drafting == Drafting::Dflash2 {
                "inkling2: DFlash2 needs --dflash-model"
            } else {
                "inkling2: DSpark needs --dspark-model"
            }));
        }
        let mut engine = Engine::create(file.clone(), max_context).map_err(engine_error)?;
        if drafting {
            engine.attach_drafter(&options.draft_model_path).map_err(engine_error)?;
        }
        if max_context > engine.config().n_ctx_train {
            eprintln!(
                "inkling2: warning: context {max_context} exceeds the model's training context {}",
                engine.config().n_ctx_train
            );
        }
        // A disk cache needs an identity that survives the process: the hash
        // of the whole artifact.
        let fingerprint = if options.persistence {
            Some(gguf_identity::identity_hex(std::slice::from_ref(path)).map_err(|e| {
                Error::runtime(format!("inkling2: disk cache fingerprinting failed: {e}"))
            })?)
        } else {
            None
        };
        // A drafter's context rows are part of the checkpoints.
        let draft_fingerprint = match (&fingerprint, drafting) {
            (Some(_), true) => Some(
                gguf_identity::identity_hex(std::slice::from_ref(&options.draft_model_path))
                    .map_err(|e| {
                        Error::runtime(format!("inkling2: drafter fingerprinting failed: {e}"))
                    })?,
            ),
            _ => None,
        };
        let id = NEXT_RUNNER.fetch_add(1, Ordering::Relaxed);
        let identity = {
            let gguf = Gguf::parse(file.bytes()).map_err(|e| {
                Error::runtime(format!("inkling2: cannot open {}: {e}", path.display()))
            })?;
            let data = TokenizerData::from_gguf(&gguf)
                .map_err(|e| Error::runtime(format!("inkling2: tokenizer metadata: {e}")))?;
            continuation::compatibility_identity(
                &data,
                engine.config(),
                engine.ring_rows(),
                engine.ubatch(),
                fingerprint.as_deref(),
                &format!("{}:{}:{id}", path.display(), std::process::id()),
                engine.drafter().map(|d| {
                    (if d.dflash2() { "dflash2" } else { "dspark" }, draft_fingerprint.as_deref())
                }),
            )
        };
        let vision = if options.vision_model_path.as_os_str().is_empty() {
            None
        } else {
            Some(Vision::load(&options.vision_model_path).map_err(|why| {
                Error::runtime(format!(
                    "inkling2: mmproj {}: {why}",
                    options.vision_model_path.display()
                ))
            })?)
        };
        let id_of = |spelling: &str| tok.find_special(spelling.as_bytes()).unwrap_or(u32::MAX);
        let dflash2 = engine.drafter().is_some_and(drafter::Drafter::dflash2);
        // --draft-tokens (the provider's default: the drafter's whole block)
        let max_draft = if engine.has_drafter() {
            (options.max_draft_tokens as usize).min(drafter::MAX_DRAFT)
        } else {
            0
        };
        Ok(Self {
            max_draft,
            dflash2,
            draft_window: engine.drafter().map_or(0, drafter::Drafter::window_rows),
            policy: Mutex::new(Policy::new(dflash2)),
            selection_threads: std::thread::available_parallelism()
                .map_or(1, usize::from)
                .saturating_sub(1)
                .min(7),
            t_header: id_of(dialect::HEADER),
            t_text: id_of(dialect::CONTENT_TEXT),
            t_thinking: id_of(dialect::THINKING),
            t_end_message: id_of(dialect::END_MESSAGE),
            t_invoke: id_of(dialect::INVOKE_JSON),
            device_probe: DeviceProbe::new()
                .map_err(|e| Error::runtime(format!("inkling2: device probe: {e}")))?,
            max_context,
            durable: fingerprint.is_some(),
            identity,
            batch_capable: engine.batch_capable(),
            weight_bytes: engine.weight_bytes(),
            session_bytes: engine.session_bytes(),
            demand_mapped_bytes: engine.demand_mapped_bytes(),
            ubatch: engine.ubatch(),
            ring_window: engine.ring_rows() - engine.ubatch(),
            vocab_text: engine.config().n_vocab_text as usize,
            tok,
            engine: Arc::new(Mutex::new(engine)),
            vision,
        })
    }

    /// The engine the runner shares with its cache adapter.
    pub fn engine(&self) -> &Arc<Mutex<Engine>> {
        &self.engine
    }

    fn lock(&self) -> MutexGuard<'_, Engine> {
        continuation::lock(&self.engine)
    }

    /// The width policy (`dsp_mutex_`). Taken inside the engine's lock
    /// (`Engine::propose` asks it), never the other way round.
    fn policy(&self) -> MutexGuard<'_, Policy> {
        slot(&self.policy)
    }

    /// Runs `f(0 .. n)`, of which `sampled` make a host sampler pass over
    /// the vocabulary, on the selection threads ([`for_each_lane`]).
    fn for_each_lane(&self, n: usize, sampled: usize, f: impl Fn(usize) + Sync) {
        for_each_lane(self.selection_threads, n, sampled, f);
    }

    fn is_stop(&self, token: Token) -> bool {
        self.tok.is_stop(token)
    }

    /// The HIP cache backing of the adapter; with `transfers`, its native
    /// streams and leases (`MakeResources`).
    fn cache_resources(
        &self,
        ledger: &gufo_cache::ResourceLedger,
        transfers: Option<gufo_cache::resources::ComponentTransferPlan>,
    ) -> Result<text::ComponentCacheResources<Inkling2State>> {
        let adapter = Inkling2Adapter::new(
            self.engine.clone(),
            self.identity.clone(),
            self.durable,
            self.ubatch as usize,
        )
        .map_err(Error::invalid)?;
        let adapter: Arc<dyn gufo_cache::Adapter<Slot = Inkling2State>> = Arc::new(adapter);
        let mut hooks = text::component_cache_hooks();
        if let Some(plan) = transfers {
            hooks.transfer_streams = plan.native_streams;
            hooks.transfer_leases = plan.leases;
        }
        Ok(gufo_hip::cache_backing::component_cache_resources(adapter, ledger, hooks)?)
    }

    // ---- block framing ----
    //
    // The model writes a turn as blocks:
    // <|message_model|><|content_thinking|>R<|end_message|> then either
    // <|message_model|><|content_text|>A<|end_message|> or a tool block
    // <|message_model|>NAME<|content_invoke_tool_json|>{"name":"NAME","args":{...}}<|end_message|>.
    // The framing the host does not need is not streamed: the text reads
    // "<|message_model|><|content_thinking|>R<|end_message|>" (the reasoning
    // markup), then A for a text block, or
    // "<|content_invoke_tool_json|>{...}<|end_message|>" for a call. The
    // decision uses only committed state, so previewing a token twice is
    // harmless; `decode` stays literal.
    //
    // A grammar sees each token's own bytes, so it never allows
    // <|content_text|>: under a response format the model writes its answer
    // right after the header. An ordinary token after a header is therefore
    // a function name only when it continues a declared one, or, with
    // `header_names`, any text at all; otherwise it opens a text block. A
    // held header ends as llama.cpp, vLLM and SGLang read it: the invoke
    // token makes it a call's header, which is dropped (the JSON names the
    // call), and so does a block opener; <|end_message|>, another header or
    // the end of generation (`held_text`) shows it was the block's text.

    fn is_framing(&self, token: Token) -> bool {
        token == self.t_header
            || token == self.t_text
            || token == self.t_thinking
            || token == self.t_invoke
            || token == self.t_end_message
    }

    /// Whether `token`, after the tokens written since the header, still
    /// belongs to the header (`ContinuesName`).
    fn continues_name(&self, turn: &Turn, token: Token) -> bool {
        let prefix = &turn.call_prefix;
        turn.call_names.iter().any(|name| {
            name.len() > prefix.len() && name.starts_with(prefix) && name[prefix.len()] == token
        }) || (turn.header_names && !self.is_framing(token))
    }

    /// The header tokens held back since the last header, as text
    /// (`HeldName`).
    fn held_name(&self, turn: &Turn) -> Vec<u8> {
        turn.call_prefix.iter().flat_map(|&t| self.tok.token_bytes(t).iter().copied()).collect()
    }

    /// The text `token` streams (`Piece`).
    fn piece(&self, turn: &Turn, token: Token) -> Vec<u8> {
        let bytes = |t: Token| self.tok.token_bytes(t).to_vec();
        if token == self.t_header {
            return if turn.block == Block::Tool { self.held_name(turn) } else { Vec::new() };
        }
        match turn.block {
            Block::AfterHeader | Block::Tool => {
                // A block opener drops held header text.
                if token == self.t_text {
                    return Vec::new();
                }
                if token == self.t_thinking {
                    let mut out = dialect::HEADER.as_bytes().to_vec();
                    out.extend_from_slice(self.tok.token_bytes(token));
                    return out;
                }
                // The invoke token after a header: the call starts here.
                if token == self.t_invoke {
                    return bytes(token);
                }
                if self.continues_name(turn, token) {
                    return Vec::new();
                }
                if turn.block == Block::AfterHeader {
                    return if token == self.t_end_message { Vec::new() } else { bytes(token) };
                }
                // Not a name after all: the held words are text.
                let mut out = self.held_name(turn);
                if token != self.t_end_message {
                    out.extend_from_slice(self.tok.token_bytes(token));
                }
                out
            }
            Block::Text if token == self.t_end_message => Vec::new(),
            _ => bytes(token),
        }
    }

    /// The block `token` leads to (`NextBlock`).
    fn next_block(&self, turn: &Turn, token: Token) -> Block {
        if token == self.t_header {
            return Block::AfterHeader;
        }
        match turn.block {
            Block::AfterHeader | Block::Tool => {
                if token == self.t_text {
                    Block::Text
                } else if token == self.t_thinking {
                    Block::Thinking
                } else if token == self.t_invoke {
                    Block::ToolBody
                } else if token == self.t_end_message {
                    Block::Idle
                } else if self.continues_name(turn, token) {
                    Block::Tool
                } else {
                    Block::Text
                }
            }
            // The invoke token ends the block's words as a call's header.
            Block::Text if token == self.t_invoke && !turn.call_names.is_empty() => Block::ToolBody,
            block => {
                if token == self.t_end_message {
                    Block::Idle
                } else {
                    block
                }
            }
        }
    }

    /// The block a prompt leaves at `pos` (`BlockAt`): it may end inside
    /// the assistant's block.
    fn block_at(&self, prompt: &[Token], pos: usize) -> Block {
        if pos >= 2 && prompt[pos - 2] == self.t_header && prompt[pos - 1] == self.t_text {
            Block::Text
        } else if pos >= 1 && prompt[pos - 1] == self.t_header {
            Block::AfterHeader
        } else {
            Block::Idle
        }
    }

    /// Whether the runner-level masks (`budget_closed`, `call_required`,
    /// `call_done`) allow `token` (`RunnerAllowsToken`).
    fn runner_allows_token(&self, turn: &Turn, token: Token) -> bool {
        if turn.call_done {
            return self.is_stop(token);
        }
        let header = matches!(turn.block, Block::AfterHeader | Block::Tool);
        if turn.budget_closed && header && token == self.t_thinking {
            return false;
        }
        if turn.call_required && header {
            let prefix = &turn.call_prefix;
            let v = self.vocab_text as Token;
            let mut any_allowed = false;
            let mut check = |t: Token| {
                if t < v {
                    any_allowed = true;
                    return t == token;
                }
                false
            };
            if prefix.is_empty() && check(self.t_invoke) {
                return true;
            }
            if prefix.is_empty()
                && turn.block == Block::AfterHeader
                && !turn.budget_closed
                && !turn.thought_closed
                && check(self.t_thinking)
            {
                return true;
            }
            for name in &turn.call_names {
                if name.len() < prefix.len() || !name.starts_with(prefix) {
                    continue;
                }
                let next =
                    if name.len() == prefix.len() { self.t_invoke } else { name[prefix.len()] };
                if check(next) {
                    return true;
                }
            }
            return !any_allowed;
        }
        true
    }

    /// The runner-level masks applied to `raw` (`ApplyRunnerMasks`); `None`
    /// when none applies.
    fn runner_masks(&self, turn: &Turn, raw: &[f32]) -> Option<Vec<f32>> {
        if turn.call_done
            && let Some(eos) = self.tok.eos_id()
            && (eos as usize) < raw.len()
        {
            let mut masked = vec![f32::NEG_INFINITY; raw.len()];
            masked[eos as usize] = raw[eos as usize];
            return Some(masked);
        }
        let header = matches!(turn.block, Block::AfterHeader | Block::Tool);
        let mut masked: Option<Vec<f32>> = None;
        if turn.budget_closed && header {
            let mut m = raw.to_vec();
            if let Some(t) = m.get_mut(self.t_thinking as usize) {
                *t = f32::NEG_INFINITY;
            }
            masked = Some(m);
        }
        if turn.call_required && header {
            let prefix = &turn.call_prefix;
            let mut allowed = Vec::new();
            if prefix.is_empty() && (self.t_invoke as usize) < raw.len() {
                allowed.push(self.t_invoke); // a call without the first name
            }
            if prefix.is_empty()
                && turn.block == Block::AfterHeader
                && !turn.budget_closed
                && !turn.thought_closed
                && (self.t_thinking as usize) < raw.len()
            {
                allowed.push(self.t_thinking); // a thought before the call
            }
            for name in &turn.call_names {
                if name.len() < prefix.len() || !name.starts_with(prefix) {
                    continue;
                }
                allowed.push(if name.len() == prefix.len() {
                    self.t_invoke
                } else {
                    name[prefix.len()]
                });
            }
            if !allowed.is_empty() {
                let mut m = vec![f32::NEG_INFINITY; raw.len()];
                for t in allowed {
                    if let Some(slot) = m.get_mut(t as usize) {
                        *slot = raw[t as usize];
                    }
                }
                masked = Some(m);
            }
        }
        masked
    }

    /// A stop or an ordinary selection of `token`.
    fn selection(&self, turn: &Turn, token: Token, stop: bool) -> TextDecodeSelection {
        TextDecodeSelection {
            stop,
            token,
            piece: if stop { Vec::new() } else { self.piece(turn, token) },
            logprobs: None,
        }
    }

    /// The choice from the logits `raw` of the token before `position`, for
    /// the block state the committed tokens left (`Select`).
    fn select(
        &self,
        turn: &mut Turn,
        sampler: &mut SamplerState,
        raw: &[f32],
        position: usize,
    ) -> Result<TextDecodeSelection> {
        if position >= self.max_context as usize {
            return Ok(TextDecodeSelection { stop: true, ..TextDecodeSelection::default() });
        }
        if sampler.forced_token().is_some() && turn.block == Block::Thinking {
            turn.budget_closed = true;
        }
        let masked = self.runner_masks(turn, raw);
        let token = sampler.sample(masked.as_deref().unwrap_or(raw))?;
        let stop = turn.stop_at_eos && self.is_stop(token);
        let mut selection = self.selection(turn, token, stop);
        // The model's own distribution.
        selection.logprobs = collect_logprobs(raw, token, sampler.config().logprobs)?;
        Ok(selection)
    }

    /// Commits `token` to the block state (`CommitToken`).
    fn commit_token(&self, turn: &mut Turn, token: Token) {
        if turn.history_ok {
            turn.history.push(token as i32);
        }
        if turn.block == Block::Thinking && token == self.t_end_message {
            turn.thought_closed = true;
        }
        // `next_block` reads `call_prefix` as `piece` did: the name tokens
        // before `token`.
        let next = self.next_block(turn, token);
        if next == Block::ToolBody {
            turn.call_required = false; // the required call is written (#1528)
        }
        if turn.single_call && turn.block == Block::ToolBody && token == self.t_end_message {
            turn.call_done = true;
        }
        if token == self.t_header {
            turn.call_prefix.clear();
        } else if matches!(turn.block, Block::AfterHeader | Block::Tool) && token != self.t_invoke {
            turn.call_prefix.push(token);
        }
        turn.block = next;
    }

    /// The pending selection, or one from the session's logits, committed
    /// unless it stops (`TakeAnchor`).
    fn take_anchor(
        &self,
        engine: &mut Engine,
        state: &mut Inkling2State,
        working: &mut SamplerState,
    ) -> Result<TextDecodeSelection> {
        let anchor = match state.turn.pending.take() {
            Some(pending) => pending,
            None => {
                let position = state.session.position();
                let logits = engine.logits(&mut state.session).map_err(engine_error)?;
                if logits.is_empty() && position < self.max_context as usize {
                    return Err(Error::runtime("Inkling 2 Mini token selection has no logits"));
                }
                self.select(&mut state.turn, working, logits, position)?
            }
        };
        if !anchor.stop {
            working.accept(anchor.token)?;
            self.commit_token(&mut state.turn, anchor.token);
        }
        Ok(anchor)
    }

    /// How a request's rows are selected (`ModeOf`).
    fn mode_of(&self, turn: &Turn, working: &SamplerState) -> RowMode {
        let cfg = working.config();
        let greedy = cfg.temperature == 0.0 && !cfg.penalties_enabled() && cfg.logprobs.is_none();
        let coupled = !greedy
            && cfg.temperature > 0.0
            && cfg.constraint.is_none()
            && working.forced_token().is_none()
            && cfg.top_k == 0
            && cfg.top_p == 1.0
            && !(cfg.min_p > 0.0 && cfg.min_keep > 1);
        let gpu_linear = coupled
            && cfg.temperature >= 0.1
            && cfg.reasoning_budget.is_none()
            && !cfg.penalties_enabled()
            && cfg.min_p == 0.0
            && cfg.logprobs.is_none()
            && !turn.budget_closed
            && !turn.call_required
            && !turn.call_done;
        let mut cp = Coupled::default();
        if coupled {
            cp.temperature = cfg.temperature;
            cp.min_p = cfg.min_p;
            // The draws the rows' selections will make.
            let mut peek = working.clone();
            for u in &mut cp.u {
                *u = peek.uniform() as f32;
            }
        }
        RowMode { greedy, coupled, gpu_linear, cp }
    }

    /// Copy drafts (prompt lookup; `ProposeCopy`): when the request's last
    /// tokens repeat an earlier stretch of its context (the prompt lookup's
    /// rules: 12 matching generated tokens, 24 for sampled requests, 5
    /// where the last accepted copy left off), up to `limit` of the tokens
    /// that followed that stretch are proposed in place of the drafter's.
    /// Called after the anchor was committed. Returns the number of
    /// proposals; `start` is the index of their source and `conf` their
    /// calibration bins.
    #[allow(clippy::too_many_arguments)]
    fn propose_copy(
        &self,
        turn: &Turn,
        spec: &mut Spec,
        pos: usize,
        sampled: bool,
        limit: usize,
        drafts: &mut [i32],
        conf: &mut [f32],
        start: &mut usize,
    ) -> usize {
        // Sampled requests only: the drafter's coupled draw misses about a
        // fifth of the tokens of a copied stretch, the copied token almost
        // none. Greedy requests gain nothing (the drafter copies as well)
        // and lose where a match's continuation differs.
        if !sampled || limit == 0 || !turn.history_ok || turn.history.len() != pos + 1 {
            return 0;
        }
        if !spec.lookup.step(pos) {
            return 0; // a request's first cycle copies nothing
        }
        spec.lookup.extend(&turn.history, sampled);
        if !spec.copy_backoff.copy() {
            return 0;
        }
        let minimum = if sampled { lookup::SAMPLED_MIN_MATCH } else { lookup::MIN_MATCH };
        let m = spec.lookup.find(&turn.history, &[], minimum, false);
        if m.length == 0 {
            return 0;
        }
        let have = limit.min(spec.lookup.indexed_tokens() - m.start);
        let mut n = 0;
        while n < have {
            let t = turn.history[m.start + n];
            if self.is_stop(t as Token) {
                break; // a stop is never kept as a draft
            }
            drafts[n] = t;
            // an established match, or the shorter one that resumes a copy
            conf[n] = if m.length >= minimum { 0.95 } else { 0.85 };
            n += 1;
        }
        *start = m.start;
        n
    }

    /// Copied proposals from a source farther back than the DFlash2
    /// drafter's window, once [`FAR_MIN_MATCH`] generated tokens match it
    /// (greedy requests, before drafting; `CopyFar`). The drafter can't
    /// propose such a stretch (it reads only its window). Called after the
    /// anchor was committed and the lookup's `step` / `extend` ran.
    fn copy_far(
        &self,
        turn: &Turn,
        spec: &mut Spec,
        limit: usize,
        drafts: &mut [i32],
        start: &mut usize,
    ) -> usize {
        if limit == 0 || !spec.copy_backoff.copy() {
            return 0;
        }
        let next = turn.history.len();
        let window = self.draft_window;
        let m = spec.lookup.find_accepted(
            &turn.history,
            &[],
            FAR_MIN_MATCH,
            |source| next - source >= window,
            false,
        );
        if m.length == 0 {
            return 0;
        }
        let have = limit.min(spec.lookup.indexed_tokens() - m.start);
        let mut n = 0;
        while n < have {
            let t = turn.history[m.start + n];
            if self.is_stop(t as Token) {
                break;
            }
            drafts[n] = t;
            n += 1;
        }
        *start = m.start;
        n
    }

    /// A greedy request's copied proposals in a batched step
    /// (`ProposeCopyGreedy`; the lone step interleaves copies with the
    /// drafter's proposals instead): an established match ([`Self::copy_after`])
    /// or, with a DFlash2 drafter, a source beyond its window
    /// ([`Self::copy_far`]).
    #[allow(clippy::too_many_arguments)]
    fn propose_copy_greedy(
        &self,
        turn: &Turn,
        spec: &mut Spec,
        pos: usize,
        limit: usize,
        drafts: &mut [i32],
        conf: &mut [f32],
        start: &mut usize,
    ) -> usize {
        if limit == 0 || !turn.history_ok || turn.history.len() != pos + 1 || !spec.lookup.step(pos)
        {
            return 0;
        }
        spec.lookup.extend(&turn.history, false);
        let backing_off = spec.copy_backoff.skip > 0; // one skip per step
        let mut n = self.copy_after(turn, spec, &[], limit, drafts, start);
        if n == 0 && self.dflash2 && !backing_off {
            n = self.copy_far(turn, spec, limit, drafts, start);
        }
        conf[..n].fill(0.95); // the bin of an established copy
        n
    }

    /// Copied proposals that continue the request's context plus `tail`
    /// (the cycle's drafts after the committed anchor), up to `limit`,
    /// written to `drafts`: the prompt lookup's match rules (greedy
    /// requests; `CopyAfter`). Returns their count; `start` is the index of
    /// their source. Called after the anchor was committed and the lookup's
    /// `step` / `extend` ran.
    fn copy_after(
        &self,
        turn: &Turn,
        spec: &mut Spec,
        tail: &[i32],
        limit: usize,
        drafts: &mut [i32],
        start: &mut usize,
    ) -> usize {
        if limit == 0 || !spec.copy_backoff.copy() {
            return 0;
        }
        let m = spec.lookup.find(&turn.history, tail, lookup::MIN_MATCH, false);
        if m.length == 0 {
            return 0;
        }
        // A source that ends where the context does repeats it with period
        // context - m.start: past the history, the copy continues from the
        // tail and its own proposals. A sampled request's copies stay within
        // its indexed prompt.
        let history = turn.history.len();
        let indexed = spec.lookup.indexed_tokens();
        let have = if indexed < history { limit.min(indexed - m.start) } else { limit };
        let mut n = 0;
        while n < have {
            let i = m.start + n;
            let t = if i < history {
                turn.history[i]
            } else if i < history + tail.len() {
                tail[i - history]
            } else {
                drafts[i - history - tail.len()]
            };
            if self.is_stop(t as Token) {
                break;
            }
            drafts[n] = t;
            n += 1;
        }
        *start = m.start;
        n
    }

    /// The device draw of a linear-sampled row: its inputs and the RNG
    /// state after the row's uniform.
    fn linear_sample(working: &SamplerState) -> (LinearSample, u64) {
        let mut ahead = working.clone();
        let cfg = ahead.config();
        let (temperature, min_p) = (cfg.temperature, cfg.min_p);
        let u = ahead.uniform();
        (LinearSample { temperature, min_p, u }, ahead.rng_state())
    }

    /// The selection of the row after a step's anchor at `at`, exactly as
    /// `select` would make it (`Resolve`'s row and the batched step's).
    fn resolve_row(
        &self,
        engine: Option<&Engine>,
        turn: &mut Turn,
        working: &mut SamplerState,
        mode: RowMode,
        row: &RowResult<'_>,
        at: usize,
    ) -> Result<TextDecodeSelection> {
        if let Some((token, rng)) = row.linear
            && at < self.max_context as usize
        {
            let token = token as Token;
            let stop = turn.stop_at_eos && self.is_stop(token);
            working.set_rng_state(rng);
            return Ok(self.selection(turn, token, stop));
        }
        if let Some(host) = row.host {
            return self.select(turn, working, host, at);
        }
        if !mode.greedy {
            return Err(Error::logic("Inkling 2 Mini decode row has no logits"));
        }
        if let Some(forced) = working.forced_token() {
            if turn.block == Block::Thinking {
                turn.budget_closed = true;
            }
            let stop =
                at >= self.max_context as usize || (turn.stop_at_eos && self.is_stop(forced));
            return Ok(self.selection(turn, forced, stop));
        }
        if at >= self.max_context as usize {
            return Ok(TextDecodeSelection { stop: true, ..TextDecodeSelection::default() });
        }
        let argmax = row.argmax as Token;
        if working.can_select_argmax(argmax, false)? && self.runner_allows_token(turn, argmax) {
            let stop = turn.stop_at_eos && self.is_stop(argmax);
            return Ok(self.selection(turn, argmax, stop));
        }
        // The argmax is refused: the row's logits decide.
        let Some(engine) = engine else {
            return Err(Error::logic("Inkling 2 Mini greedy row read needs the engine"));
        };
        let logits = engine.read_row(row.row).map_err(engine_error)?;
        self.select(turn, working, &logits, at)
    }

    /// Selects a session's verified rows (`Resolve`): the anchor's row and
    /// `width` draft rows from position `pos`; `out` its rows' logits when
    /// they are on the host (`[width + 1][vocab]`, else empty), `amax` its
    /// rows' device argmax when greedy, `gpu` the rows' device draws and the
    /// RNG states before each. Each row's token is selected exactly as
    /// `select_next` would select it after the tokens before it (same masks,
    /// the request's sampler on `working`), and a proposal is kept while it
    /// equals that selection; the first selection that differs, or follows
    /// the last kept row, becomes the next anchor (`pending`). Returns the
    /// rows kept (at least 1).
    #[allow(clippy::too_many_arguments)]
    fn resolve(
        &self,
        engine: Option<&Engine>,
        turn: &mut Turn,
        working: &mut SamplerState,
        step: &mut TextDecodeStep,
        budget: &mut usize,
        pos: usize,
        width: usize,
        drafts: &[i32],
        out: &[f32],
        amax: &[i32],
        greedy: bool,
        row0: usize,
        gpu: Option<(&[i32], &[u64])>,
    ) -> Result<usize> {
        let v = self.vocab_text;
        let max_context = self.max_context as usize;
        let row_of = |j: usize| out.get(j * v..(j + 1) * v).unwrap_or(&[]);
        let mut keep = 1;
        // Sampling with temperature only (no min-p, T >= 0.1) draws exactly
        // one uniform per token: every capped weight is positive, so there
        // are always several entries. The rows' draws are then known in
        // advance and the host sampler runs on all rows at once; tokens,
        // draws and the published RNG state are those of the rows one after
        // another.
        let parallel = {
            let cfg = working.config();
            !greedy
                && gpu.is_none()
                && width > 0
                && cfg.temperature >= 0.1
                && cfg.constraint.is_none()
                && working.forced_token().is_none()
                && cfg.reasoning_budget.is_none()
                && !cfg.penalties_enabled()
                && cfg.top_k == 0
                && cfg.top_p == 1.0
                && cfg.min_p == 0.0
                && !turn.budget_closed
                && !turn.call_required
                && !turn.call_done
                && pos + width + 1 < max_context
        };
        let mut draws = [0u64; MAX_VERIFY_ROWS + 1];
        let mut sampled = [0 as Token; MAX_VERIFY_ROWS];
        if parallel {
            let mut ahead = working.clone();
            for draw in &mut draws[..=width] {
                *draw = ahead.rng_state();
                ahead.uniform();
            }
            draws[width + 1] = ahead.rng_state();
            // (rows of a request that is itself one of `for_each_lane`'s
            // lanes run there, one after another)
            let rows: Vec<Mutex<Option<Result<Token>>>> =
                (0..=width).map(|_| Mutex::new(None)).collect();
            let base = &*working;
            self.for_each_lane(width + 1, width + 1, |j| {
                let mut s = base.clone();
                s.set_rng_state(draws[j]);
                *slot(&rows[j]) = Some(s.sample(row_of(j)));
            });
            for (j, row) in rows.into_iter().enumerate() {
                let token = row.into_inner().unwrap_or_else(PoisonError::into_inner);
                sampled[j] = token.unwrap_or_else(|| Err(Error::logic("unsampled row")))?;
            }
        }
        let mut used = 0; // rows whose selection drew (parallel / gpu)
        for j in 0..=width {
            let at = pos + j + 1;
            let sel = if let Some((tokens, _)) = gpu
                && at < max_context
            {
                let token = tokens[j] as Token;
                let stop = turn.stop_at_eos && self.is_stop(token);
                used = j + 1;
                self.selection(turn, token, stop)
            } else if parallel {
                let token = sampled[j];
                let stop = turn.stop_at_eos && self.is_stop(token);
                used = j + 1;
                let mut sel = self.selection(turn, token, stop);
                sel.logprobs = collect_logprobs(row_of(j), token, working.config().logprobs)?;
                sel
            } else if greedy {
                let row = RowResult { argmax: amax[j], linear: None, host: None, row: row0 + j };
                let mode = RowMode { greedy: true, ..RowMode::default() };
                self.resolve_row(engine, turn, working, mode, &row, at)?
            } else {
                self.select(turn, working, row_of(j), at)?
            };
            if sel.stop {
                step.stop = true;
                step.terminal_logprobs = sel.logprobs;
                break;
            }
            if j < width && *budget > 0 && sel.token == drafts[j] as Token {
                working.accept(sel.token)?;
                self.commit_token(turn, sel.token);
                step.selections.push(sel);
                *budget -= 1;
                keep += 1;
                continue;
            }
            turn.pending = Some(sel);
            break;
        }
        if let Some((_, rng)) = gpu {
            working.set_rng_state(rng[used]);
        } else if parallel {
            working.set_rng_state(draws[used]);
        }
        Ok(keep)
    }

    /// One prefill step (`Prefill`; with boundaries `PrefillThrough`):
    /// at most one ubatch. A step with boundaries stops after its pass at
    /// each, in order ([`TextPrefillProgress::Boundary`]).
    fn start_prefill(
        &self,
        state: &mut Inkling2State,
        pass: TextPrefillPass<'_>,
    ) -> Result<TextPrefillProgress> {
        check_running(state)?;
        let TextPrefillPass { prompt, offset, max_input_tokens, boundaries, .. } = pass;
        if offset != state.session.position() {
            return Err(Error::logic(
                "Inkling 2 Mini prefill offset does not match the session position",
            ));
        }
        if offset >= prompt.len() {
            return Err(Error::logic("Inkling 2 Mini prefill has no input"));
        }
        let consumed = (prompt.len() - offset).min(max_input_tokens.max(1)).min(MAX_STEP_TOKENS);
        if boundaries.len() > MAX_PASS_CHECKPOINTS {
            return Err(Error::logic("invalid Inkling 2 Mini in-pass checkpoint request"));
        }
        for (i, &b) in boundaries.iter().enumerate() {
            if (i > 0 && b <= boundaries[i - 1])
                || !can_capture_in_pass(offset, consumed, b, self.ubatch, self.ring_window)
            {
                return Err(Error::logic("invalid Inkling 2 Mini in-pass checkpoint boundary"));
            }
        }
        let ids = prompt[offset..offset + consumed]
            .iter()
            .map(|&t| engine_token(t))
            .collect::<Result<Vec<_>>>()?;
        guard_writes(state, offset, offset + consumed)?;
        let done = offset + consumed;
        let ends = done == prompt.len();
        state.paused = Some(PausedStep {
            offset,
            consumed,
            blocks: boundaries.iter().map(|&b| self.block_at(prompt, b)).collect(),
            reached: Vec::new(),
            decode_ready: ends,
            end_block: if ends { self.block_at(prompt, done) } else { Block::Idle },
            history: (ends && self.max_draft > 0)
                .then(|| prompt.iter().map(|&t| t as i32).collect()),
        });
        // Layered prefill: the host asks for `layer_groups` groups of
        // visits with a decode round between (`PrefillYield`).
        let groups = pass.layer_groups.max(1);
        let progress = self.run_pass(state, Some((&ids, groups, boundaries)));
        self.pass_progress(state, progress)
    }

    /// Begins the step's pass (`start`: its tokens, layer groups and
    /// boundaries) or resumes it, to its next pause or its end. A cancelled
    /// request stops the pass at the next visit instead of finishing it; the
    /// host then invalidates the state.
    fn run_pass(
        &self,
        state: &mut Inkling2State,
        start: Option<(&[i32], usize, &[usize])>,
    ) -> Result<ForwardProgress> {
        let Inkling2State { session, turn, paused, cancelled, .. } = state;
        let Some(step) = paused.as_mut() else {
            return Err(Error::logic("Inkling 2 Mini state has no prefill step"));
        };
        let cancelled = cancelled.clone();
        let check = || cancelled.as_ref().is_some_and(|c| c());
        let prompt_images = turn.prompt.clone();
        let mut engine = self.lock();
        // Image rows inside this chunk replace the placeholders' embeddings
        // (encoded on first use, under the engine's lock: no capture runs
        // meanwhile).
        let rows = match (&self.vision, &prompt_images) {
            (Some(vision), Some(prompt)) => {
                vision.input_rows(&prompt.images, step.offset, step.consumed)?
            }
            _ => Vec::new(),
        };
        let PausedStep { blocks, reached, .. } = step;
        let mut consume = |index: usize, cp: &PrefillCheckpoint<'_>| {
            reached.push(Reached {
                index,
                position: cp.position,
                valid_end: cp.valid_end,
                slot: cp.slot,
                logits: cp.logits.to_vec(),
                block: blocks.get(index).copied().unwrap_or(Block::Idle),
            });
            Ok(())
        };
        let call = PassCall {
            sink: None,
            cancelled: Some(&check),
            rows: &rows,
            on_checkpoint: Some(&mut consume),
        };
        match start {
            Some((ids, groups, boundaries)) => engine
                .begin_forward(session, ids, groups, boundaries, !boundaries.is_empty(), call)
                .map_err(engine_error),
            None => engine.resume_forward(session, call).map_err(engine_error),
        }
    }

    /// Where the step stands after its pass's `progress`: paused, ended
    /// (without boundaries), or at its first boundary. A failed pass ends
    /// the step (the engine released the pass; the host invalidates the
    /// state).
    fn pass_progress(
        &self,
        state: &mut Inkling2State,
        progress: Result<ForwardProgress>,
    ) -> Result<TextPrefillProgress> {
        let storage = match progress {
            Ok(ForwardProgress::Paused) => return Ok(TextPrefillProgress::Paused),
            Ok(ForwardProgress::Done(storage)) => storage,
            Err(error) => {
                state.paused = None;
                // (a step that failed before its pass ran keeps it paused)
                if state.session.paused() {
                    self.lock().release_pass(&mut state.session);
                }
                return Err(error);
            }
        };
        let Some(step) = state.paused.take() else {
            return Err(Error::logic("Inkling 2 Mini state lost its prefill step"));
        };
        let PausedStep { consumed, blocks, reached, decode_ready, end_block, history, .. } = step;
        state.turn.block = end_block;
        if let Some(history) = history {
            state.turn.history = history;
            state.turn.history_ok = true;
        }
        let step = TextPrefillStep { consumed_tokens: consumed, decode_ready };
        // Every boundary is interior (`can_capture_in_pass`): its histories
        // are in the step's storage.
        let stored = storage.as_ref().map_or(0, |b| b.len());
        let complete = reached.len() == blocks.len()
            && reached.iter().all(|r| r.slot.is_some_and(|s| (s + 1) * CP_CONV_FLOATS <= stored));
        if reached.is_empty() || !complete {
            if let Some(storage) = storage {
                self.lock().return_checkpoint_storage(storage);
            }
            if !complete {
                return Err(Error::logic("Inkling 2 Mini in-pass checkpoint lost its state"));
            }
            return Ok(TextPrefillProgress::Done(step));
        }
        let first = reached[0].index;
        state.pass = Some(InPassStep { reached, storage, consumed, decode_ready });
        state.component.set_boundary(Some(0));
        Ok(TextPrefillProgress::Boundary(first))
    }

    /// A lone request's cycle (`DecodeStep`): the anchor (the pending
    /// token, or a selection from the session's logits) is emitted, the
    /// drafter proposes up to seven tokens after it (or the request's
    /// context is copied), and one verification step evaluates the anchor
    /// and the first W proposals (W from [`choose_dspark_width`]);
    /// [`Self::resolve`] keeps the proposals the request's own selections
    /// confirm. So every emitted token and draw is the one plain decoding
    /// gives. Without proposals the step is a plain one-token decode.
    fn step_one(
        &self,
        state: &mut Inkling2State,
        max_tokens: usize,
        sampler: &mut SamplerState,
    ) -> Result<TextDecodeStep> {
        let mut step = TextDecodeStep::default();
        let mut working = sampler.clone();
        let anchor = self.take_anchor(&mut self.lock(), state, &mut working)?;
        if anchor.stop {
            step.stop = true;
            step.terminal_logprobs = anchor.logprobs;
            sampler.copy_draw_state_from(&working);
            return Ok(step);
        }
        let a = engine_token(anchor.token)?;
        step.selections.push(anchor);
        let mut budget = max_tokens - 1;

        let t0 = Instant::now();
        let mut drafts = [0i32; MAX_VERIFY_ROWS];
        let mut conf = [0f32; MAX_VERIFY_ROWS];
        let mut n = 0;
        let mode = self.mode_of(&state.turn, &working);
        let greedy = mode.greedy;
        let sampled = working.config().temperature > 0.0;
        let pos = state.session.position();
        let rows_room = self.lock().verify_rows(&state.session) - 1;
        // Copies of earlier context (prompt lookup). While a copy keeps being
        // accepted, the next cycle copies first, up to `copy_rows` rows in
        // one wide verification (this request decodes alone). Otherwise
        // sampled requests copy first within the drafter's width, and greedy
        // ones append a copy to the drafter's proposals when the context they
        // extend continues an earlier stretch.
        let mut copy_start = 0;
        let mut copy_width = 0; // copied proposals verified
        let mut draft_width = 0; // the drafter's proposals before them
        let mut copy_only = false;
        let mut copy_conf = false; // conf holds the copied proposals' bins
        let mut lookup_ready = false;
        let Inkling2State { session, turn, spec, .. } = state;
        if budget > 0
            && self.max_draft > 0
            && turn.history_ok
            && turn.history.len() == pos + 1
            && spec.lookup.step(pos)
        {
            spec.lookup.extend(&turn.history, sampled);
            lookup_ready = true;
        }
        if lookup_ready && spec.copy_run {
            let limit = (spec.copy_rows() - 1).min(budget).min(rows_room);
            let c = self.copy_after(turn, spec, &[], limit, &mut drafts, &mut copy_start);
            if c > 0 {
                copy_width = c;
                copy_only = true;
            }
        }
        if copy_width == 0 && lookup_ready && greedy && self.dflash2 {
            let limit = (NARROW_ROWS - 1).min(budget).min(rows_room);
            let c = self.copy_far(turn, spec, limit, &mut drafts, &mut copy_start);
            if c > 0 {
                copy_width = c;
                copy_only = true;
            }
        }
        if copy_width == 0 && lookup_ready && sampled {
            let limit = self.max_draft.min(budget).min(rows_room);
            let c = self.propose_copy(
                turn,
                spec,
                pos,
                sampled,
                limit,
                &mut drafts,
                &mut conf,
                &mut copy_start,
            );
            if c > 0 {
                let policy = self.policy();
                copy_width = choose_dspark_width(
                    &conf[..c],
                    &policy.cal_copy_sampled,
                    &policy.costs,
                    Some(0.0),
                );
                copy_only = copy_width > 0;
                copy_conf = copy_only;
            }
        }
        let copied = copy_width > 0;
        let cal = if copy_only && sampled {
            CalKind::CopiedSampled
        } else if mode.coupled {
            CalKind::Coupled
        } else {
            CalKind::Drafted
        };
        if !copied && budget > 0 {
            let mut engine = self.lock();
            if engine.draft_ready(session) && spec.backoff.draft() {
                n = self.max_draft.min(budget).min(rows_room);
                if n > 0 {
                    // stop once the width policy would not verify another
                    let mut more = |i: usize, p: &[f32]| {
                        let policy = self.policy();
                        choose_dspark_width(&p[..i], policy.cal(cal), &policy.costs, None) == i
                    };
                    n = engine
                        .propose(
                            session,
                            a,
                            n,
                            &mut drafts,
                            Some(&mut conf),
                            Some(&mut more),
                            mode.coupled.then_some(&mode.cp),
                        )
                        .map_err(engine_error)?;
                }
            }
        }
        let t1 = Instant::now();
        let mut width = {
            let mut policy = self.policy();
            if n > 0 && !copied {
                policy.costs.observe_draft(n, ms(t1 - t0));
            }
            if copied {
                copy_width
            } else if n > 0 {
                choose_dspark_width(&conf[..n], policy.cal(cal), &policy.costs, None)
            } else {
                0
            }
        };
        if !copied && lookup_ready && greedy {
            // the drafter's proposals, then the copy their context continues
            let cap = (spec.copy_rows() - 1).min(budget).min(rows_room);
            if cap > width {
                // (the anchor is already in the history)
                let tail = drafts[..width].to_vec();
                let c = self.copy_after(
                    turn,
                    spec,
                    &tail,
                    cap - width,
                    &mut drafts[width..],
                    &mut copy_start,
                );
                if c > 0 {
                    draft_width = width;
                    copy_width = c;
                    width += c;
                }
            }
        }
        let mut rows = Vec::with_capacity(width + 1);
        rows.push(a);
        rows.extend_from_slice(&drafts[..width]);
        let mut amax = [0i32; MAX_VERIFY_ROWS];
        let mut gpu_samp = [0i32; MAX_VERIFY_ROWS];
        let mut gpu_draws = [0u64; MAX_VERIFY_ROWS + 1];
        let use_gpu_linear = mode.gpu_linear && pos + width + 1 < self.max_context as usize;
        let mut ls = [LinearSample::default(); MAX_VERIFY_ROWS];
        if use_gpu_linear {
            let mut ahead = working.clone();
            let (temperature, min_p) = (ahead.config().temperature, ahead.config().min_p);
            for j in 0..=width {
                gpu_draws[j] = ahead.rng_state();
                ls[j] = LinearSample { temperature, min_p, u: ahead.uniform() };
            }
            gpu_draws[width + 1] = ahead.rng_state();
        }
        let host = !greedy && !use_gpu_linear;
        // The rows the step writes are guarded without the engine.
        guard_writes(state, pos, pos + width + 1)?;
        let Inkling2State { session, turn, spec, .. } = state;
        let mut engine = self.lock();
        let r = rows.len();
        let stepped = if width == 0 {
            // Nothing to verify: a plain decode step (logits left on the
            // device when greedy or GPU-sampled; else the row's logits
            // through the pinned buffer, the session keeping its copy on the
            // device).
            if greedy {
                engine.step(session, a).map(|t| amax[0] = t)
            } else {
                engine.decode_batch_rows(
                    &mut [&mut *session],
                    &[a],
                    &[host],
                    &mut amax[..1],
                    use_gpu_linear.then_some((&ls[..1], &mut gpu_samp[..1])),
                )
            }
        } else {
            engine.verify(
                session,
                &rows,
                host,
                greedy.then_some(&mut amax[..r]),
                use_gpu_linear.then_some((&ls[..r], &mut gpu_samp[..r])),
            )
        };
        stepped.map_err(engine_error)?;
        let t2 = Instant::now();
        let keep = {
            let out = if host { engine.step_rows(r).map_err(engine_error)? } else { &[] };
            self.resolve(
                Some(&engine),
                turn,
                &mut working,
                &mut step,
                &mut budget,
                pos,
                width,
                &drafts,
                out,
                &amax,
                greedy,
                0,
                use_gpu_linear.then_some((&gpu_samp[..], &gpu_draws[..])),
            )?
        };
        if width > 0 {
            // lazy: the kept frontier's logits stay on the device
            engine.commit_verify(session, keep, &[]).map_err(engine_error)?;
        }
        drop(engine);
        sampler.copy_draw_state_from(&working);
        let t3 = Instant::now();
        let kept = keep - 1; // proposals kept
        let drafted = if copied { 0 } else { width - copy_width };
        {
            let mut policy = self.policy();
            if r <= policy.costs.max_rows() {
                policy.costs.observe_verify(r, ms(t2 - t1));
            }
            let binned = if copy_only { if copy_conf { width } else { 0 } } else { drafted };
            let calibration = policy.cal_mut(cal);
            for (j, &p) in conf.iter().enumerate().take(binned.min(kept + 1)) {
                calibration.observe(p, j < kept);
            }
            let cycle = ms(t3 - t0);
            // what a plain step costs requests of this kind (host sampling
            // included)
            let plain =
                if greedy { &mut policy.plain_greedy_ms } else { &mut policy.plain_sampled_ms };
            if n == 0 && !copied {
                *plain += 0.1 * (cycle - *plain);
            } else if !copied && copy_width == 0 {
                spec.backoff.observe(keep, cycle, *plain, DsparkBackoff::LONE_MIN_GAIN);
            }
        }
        if width > 0 {
            step.draft_rounds = 1;
            step.draft_tokens = width;
            step.draft_accepted_tokens = keep - 1;
        }
        if copy_width > 0 {
            let copy_kept = kept.saturating_sub(draft_width);
            step.lookup_tokens = copy_width;
            step.lookup_accepted_tokens = copy_kept;
            spec.lookup.observe(copy_start, copy_width, copy_kept);
            spec.copy_backoff.observe(copy_width, copy_kept);
            let whole = kept == width;
            spec.copy_run = whole && !step.stop;
            if !whole {
                spec.copy_rows = NARROW_ROWS;
                spec.copy_streak = 0;
            } else if copy_only && width + 1 >= spec.copy_rows() {
                spec.copy_streak += 1;
                if spec.copy_streak >= 2 {
                    spec.copy_rows = (2 * spec.copy_rows()).min(MAX_VERIFY_ROWS);
                    spec.copy_streak = 0;
                }
            }
        } else {
            spec.copy_run = false;
        }
        Ok(step)
    }

    /// A batched one-token decode of the lanes' anchors (`DecodeBatch`
    /// without proposals); each request's next token is selected from its
    /// new logits and kept as its next anchor. Greedy and GPU-linear rows
    /// avoid copying logits; only host-sampled rows come to the host.
    #[allow(clippy::too_many_arguments)]
    fn plain_batch(
        &self,
        decodes: &mut [TextRunnerDecode<'_, Inkling2State, SamplerState>],
        working: &mut [SamplerState],
        steps: &mut [Result<TextDecodeStep>],
        lanes: &[Lane],
        b: usize,
        neural: bool,
        draft_ms: f64,
        t1: Instant,
    ) {
        let nl = lanes.len();
        if nl == 0 {
            return;
        }
        let max_context = self.max_context as usize;
        let mut modes = Vec::with_capacity(nl);
        let mut host = Vec::with_capacity(nl);
        let mut linear = Vec::with_capacity(nl);
        for l in lanes {
            let mode = self.mode_of(&decodes[l.i].state.turn, &working[l.i]);
            let pos = decodes[l.i].state.session.position();
            let sample = (mode.gpu_linear && pos + 1 < max_context)
                .then(|| Self::linear_sample(&working[l.i]));
            host.push(!mode.greedy && sample.is_none());
            modes.push(mode);
            linear.push(sample);
        }
        let any_linear = linear.iter().any(Option::is_some);
        let samples: Vec<LinearSample> =
            linear.iter().map(|s| s.map(|(sample, _)| sample).unwrap_or_default()).collect();
        let mut argmax = vec![0i32; nl];
        let mut drawn = vec![0i32; nl];
        let mut engine = self.lock();
        let decoded = {
            let at: Vec<usize> = lanes.iter().map(|l| l.i).collect();
            let mut sessions = sessions_at(decodes, &at);
            let ids: Vec<i32> = lanes.iter().map(|l| l.anchor).collect();
            engine.decode_batch_rows(
                &mut sessions,
                &ids,
                &host,
                &mut argmax,
                any_linear.then_some((&samples[..], &mut drawn[..])),
            )
        };
        if let Err(e) = decoded {
            let e = engine_error(e);
            for l in lanes {
                steps[l.i] = Err(e.clone());
            }
            return;
        }
        {
            let v = self.vocab_text;
            let rows = if host.iter().any(|&h| h) {
                engine.step_rows(nl).map_err(engine_error)
            } else {
                Ok(&[][..])
            };
            let positions: Vec<usize> =
                lanes.iter().map(|l| decodes[l.i].state.session.position()).collect();
            let slots = lane_slots(decodes, working, steps);
            // Each request's selection (the requests' states are disjoint):
            // the host-sampled ones on the selection threads, the device's
            // choices here, where a refused argmax can read its row.
            let select = |k: usize, engine: Option<&Engine>| {
                let l = &lanes[k];
                let mut slot = slot(&slots[l.i]);
                let LaneSlot { turn, working, step } = &mut *slot;
                let selected = rows.clone().and_then(|rows| {
                    let row = RowResult {
                        argmax: argmax[k],
                        linear: linear[k].map(|(_, rng)| (drawn[k], rng)),
                        host: host[k].then(|| &rows[k * v..(k + 1) * v]),
                        row: k,
                    };
                    self.resolve_row(engine, turn, working, modes[k], &row, positions[k])
                });
                match selected {
                    // Even a stop waits as the next anchor.
                    Ok(next) => turn.pending = Some(next),
                    Err(e) => **step = Err(e),
                }
            };
            let sampled: Vec<usize> = (0..nl).filter(|&k| host[k]).collect();
            self.for_each_lane(sampled.len(), sampled.len(), |j| select(sampled[j], None));
            for k in (0..nl).filter(|&k| !host[k]) {
                select(k, Some(&engine));
            }
        }
        drop(engine);
        let ms = ms(t1.elapsed());
        let mut policy = self.policy();
        if nl >= 2 {
            policy.costs_batch.observe_verify(nl, ms);
        }
        // what a plain step of nl requests costs (verification steps of nl
        // rows from fewer requests are cheaper and share costs_batch)
        let plain = &mut policy.plain_batch_ms[nl];
        *plain = if *plain > 0.0 { *plain + 0.1 * (ms - *plain) } else { ms };
        let per_request = *plain / nl as f64;
        if neural {
            // drafting that bought nothing
            policy.batch_backoff[b].observe(nl, ms + draft_ms, per_request, 1.0);
        }
    }

    /// One verification step of the lanes' anchors and kept proposals
    /// (`DecodeBatch` with proposals): the selections of each request, then
    /// one commit of every lane that resolved.
    #[allow(clippy::too_many_arguments)]
    fn verify_lanes(
        &self,
        decodes: &mut [TextRunnerDecode<'_, Inkling2State, SamplerState>],
        working: &mut [SamplerState],
        steps: &mut [Result<TextDecodeStep>],
        lanes: &mut [Lane],
        b: usize,
        t0: Instant,
        t1: Instant,
    ) {
        let nl = lanes.len();
        let max_context = self.max_context as usize;
        let mut counts = Vec::with_capacity(nl);
        let mut rows = Vec::new();
        let mut first = vec![0usize; nl];
        let mut keeps = vec![0usize; nl];
        let mut use_gpu_lin = vec![false; nl];
        let mut lane_draws = vec![[0u64; MAX_VERIFY_ROWS + 1]; nl];
        let mut ls = [LinearSample::default(); MAX_VERIFY_ROWS];
        let (mut any_greedy, mut any_host, mut any_gpu_lin) = (false, false, false);
        for (k, l) in lanes.iter_mut().enumerate() {
            first[k] = rows.len();
            counts.push(1 + l.width);
            rows.push(l.anchor);
            rows.extend_from_slice(&l.drafts[..l.width]);
            l.pos = decodes[l.i].state.session.position();
            use_gpu_lin[k] = l.mode.gpu_linear && l.pos + l.width + 1 < max_context;
            if use_gpu_lin[k] {
                let mut ahead = working[l.i].clone();
                let (temperature, min_p) = (ahead.config().temperature, ahead.config().min_p);
                for j in 0..=l.width {
                    lane_draws[k][j] = ahead.rng_state();
                    ls[first[k] + j] = LinearSample { temperature, min_p, u: ahead.uniform() };
                }
                lane_draws[k][l.width + 1] = ahead.rng_state();
                any_gpu_lin = true;
            } else if l.mode.greedy {
                any_greedy = true;
            } else {
                any_host = true;
            }
        }
        let total = rows.len();
        let at: Vec<usize> = lanes.iter().map(|l| l.i).collect();
        let mut amax = [0i32; MAX_VERIFY_ROWS];
        let mut gpu_samp = [0i32; MAX_VERIFY_ROWS];
        let mut engine = self.lock();
        let verified = engine.verify_batch(
            &mut sessions_at(decodes, &at),
            &counts,
            &rows,
            any_host,
            any_greedy.then_some(&mut amax[..total]),
            any_gpu_lin.then_some((&ls[..total], &mut gpu_samp[..total])),
        );
        if let Err(e) = verified {
            let e = engine_error(e);
            for l in lanes.iter() {
                steps[l.i] = Err(e.clone());
            }
            return;
        }
        let v = self.vocab_text;
        // the selections of each request, then the commits in order
        {
            let out =
                if any_host { engine.step_rows(total).map_err(engine_error) } else { Ok(&[][..]) };
            let slots = lane_slots(decodes, working, steps);
            let kept: Vec<AtomicUsize> = (0..nl).map(|_| AtomicUsize::new(0)).collect();
            let lanes = &*lanes;
            // Each request's selections (disjoint states): the host-sampled
            // ones on the selection threads, the device's choices here, where
            // a refused argmax can read its row.
            let resolve = |k: usize, engine: Option<&Engine>| {
                let l = &lanes[k];
                let mut slot = slot(&slots[l.i]);
                let LaneSlot { turn, working, step } = &mut *slot;
                let resolved = out.clone().and_then(|out| {
                    let Ok(step) = &mut **step else {
                        return Ok(0);
                    };
                    let rows_of = if l.mode.greedy || use_gpu_lin[k] {
                        &[][..]
                    } else {
                        &out[first[k] * v..(first[k] + 1 + l.width) * v]
                    };
                    // (the budget left is not read afterwards)
                    let mut budget = l.budget;
                    self.resolve(
                        engine,
                        turn,
                        working,
                        step,
                        &mut budget,
                        l.pos,
                        l.width,
                        &l.drafts,
                        rows_of,
                        &amax[first[k]..],
                        l.mode.greedy,
                        first[k],
                        use_gpu_lin[k].then_some((&gpu_samp[first[k]..], &lane_draws[k][..])),
                    )
                });
                match resolved {
                    Ok(keep) => kept[k].store(keep, Ordering::Relaxed),
                    Err(e) => **step = Err(e),
                }
            };
            let host = |k: &usize| !lanes[*k].mode.greedy && !use_gpu_lin[*k];
            let sampled: Vec<usize> = (0..nl).filter(host).collect();
            let host_rows = sampled.iter().map(|&k| 1 + lanes[k].width).sum();
            self.for_each_lane(sampled.len(), host_rows, |j| resolve(sampled[j], None));
            for k in (0..nl).filter(|k| !host(k)) {
                resolve(k, Some(&engine));
            }
            for (keep, kept) in keeps.iter_mut().zip(kept) {
                *keep = kept.into_inner();
            }
        }
        // One commit for every lane that resolved (failed lanes keep 0);
        // the kept frontiers' logits stay on the device (the selections
        // already set `pending`).
        let committing: Vec<usize> = (0..nl).filter(|&k| keeps[k] > 0).collect();
        let committed = if committing.is_empty() {
            Ok(())
        } else {
            let at: Vec<usize> = committing.iter().map(|&k| lanes[k].i).collect();
            let ck: Vec<usize> = committing.iter().map(|&k| keeps[k]).collect();
            let cl: Vec<&[f32]> = vec![&[]; committing.len()];
            engine.commit_verify_batch(&mut sessions_at(decodes, &at), &ck, &cl)
        };
        drop(engine);
        let mut emitted = 0;
        match committed {
            Err(e) => {
                let e = engine_error(e);
                for &k in &committing {
                    steps[lanes[k].i] = Err(e.clone());
                }
            }
            Ok(()) => {
                for &k in &committing {
                    let l = &lanes[k];
                    let keep = keeps[k];
                    emitted += keep;
                    let Ok(step) = &mut steps[l.i] else {
                        continue;
                    };
                    if l.width > 0 {
                        step.draft_rounds = 1;
                        step.draft_tokens = l.width;
                        step.draft_accepted_tokens = keep - 1;
                    }
                    if l.copied && l.width > 0 {
                        step.lookup_tokens = l.width;
                        step.lookup_accepted_tokens = keep - 1;
                        let spec = &mut decodes[l.i].state.spec;
                        spec.lookup.observe(l.copy_start, l.width, keep - 1);
                        spec.copy_backoff.observe(l.width, keep - 1);
                    }
                    let mut policy = self.policy();
                    let cal = policy.cal_mut(l.cal());
                    for (j, &p) in l.conf.iter().enumerate().take(l.width.min(keep)) {
                        cal.observe(p, j + 1 < keep);
                    }
                }
            }
        }
        let ms = ms(t1.elapsed());
        let mut policy = self.policy();
        policy.costs_batch.observe_verify(total, ms);
        let plain = policy.plain_batch_ms[nl];
        let per_request =
            (if plain > 0.0 { plain } else { policy.costs_batch.verify(nl) }) / nl as f64;
        policy.batch_backoff[b].observe(emitted, self::ms(t0.elapsed()), per_request, 1.0);
    }
}

/// Milliseconds of a duration.
fn ms(d: std::time::Duration) -> f64 {
    d.as_secs_f64() * 1000.0
}

/// One request of a batched step (`DecodeBatch`'s `Lane`).
struct Lane {
    /// Index into the step's decodes.
    i: usize,
    anchor: i32,
    budget: usize,
    pos: usize,
    mode: RowMode,
    /// Proposals, and those the step verifies.
    n: usize,
    width: usize,
    /// (copies may take every row of the step, not only a draft block)
    drafts: [i32; MAX_BATCH_VERIFY_ROWS],
    conf: [f32; MAX_BATCH_VERIFY_ROWS],
    /// The proposals were copied (prompt lookup).
    copied: bool,
    sampled: bool,
    copy_start: usize,
}

impl Lane {
    fn new(i: usize, anchor: i32, budget: usize) -> Self {
        Self {
            i,
            anchor,
            budget,
            pos: 0,
            mode: RowMode::default(),
            n: 0,
            width: 0,
            drafts: [0; MAX_BATCH_VERIFY_ROWS],
            conf: [0.0; MAX_BATCH_VERIFY_ROWS],
            copied: false,
            sampled: false,
            copy_start: 0,
        }
    }

    /// The calibration the lane's outcomes teach (`cal_of`).
    fn cal(&self) -> CalKind {
        match (self.copied, self.sampled, self.mode.coupled) {
            (true, true, _) => CalKind::CopiedSampled,
            (true, false, _) => CalKind::Copied,
            (false, _, true) => CalKind::Coupled,
            (false, _, false) => CalKind::Drafted,
        }
    }
}

/// One request's selection inputs on a selection thread: its block state,
/// sampler and step.
struct LaneSlot<'a> {
    turn: &'a mut Turn,
    working: &'a mut SamplerState,
    step: &'a mut Result<TextDecodeStep>,
}

/// Every decode's [`LaneSlot`], by decode index.
fn lane_slots<'a>(
    decodes: &'a mut [TextRunnerDecode<'_, Inkling2State, SamplerState>],
    working: &'a mut [SamplerState],
    steps: &'a mut [Result<TextDecodeStep>],
) -> Vec<Mutex<LaneSlot<'a>>> {
    decodes
        .iter_mut()
        .zip(working)
        .zip(steps)
        .map(|((d, working), step)| Mutex::new(LaneSlot { turn: &mut d.state.turn, working, step }))
        .collect()
}

/// The sessions of decodes `at` (ascending indices).
fn sessions_at<'a>(
    decodes: &'a mut [TextRunnerDecode<'_, Inkling2State, SamplerState>],
    at: &[usize],
) -> Vec<&'a mut Session> {
    let mut want = at.iter().peekable();
    let mut sessions = Vec::with_capacity(at.len());
    for (i, d) in decodes.iter_mut().enumerate() {
        if want.next_if(|&&w| w == i).is_some() {
            sessions.push(&mut d.state.session);
        }
    }
    sessions
}

impl TextModelRunner for Inkling2Runner {
    type State = Inkling2State;
    type Sampler = SamplerState;
    type PromptContext = Inkling2PromptContext;

    fn descriptor(&self) -> TextRunnerDescriptor {
        TextRunnerDescriptor {
            model_id: MODEL_ID.into(),
            state_abi: STATE_ABI.into(),
            max_context: self.max_context,
            capabilities: TextRunnerCapabilities {
                incremental_prefill: true,
                final_token_advance_required: false,
                // The streamed pieces are the text (`piece`).
                incremental_text_is_exact: true,
                // A lone decoding request steps with the next token selected
                // from the step's logits on the device; concurrent ones
                // keep batched one-token steps.
                multi_token_decode: self.batch_capable,
                batched_multi_token_decode: self.batch_capable,
                batched_multi_token_decode_max_width: MAX_DECODE_BATCH,
                prefix_reuse: true,
                in_pass_checkpoint: true,
                max_in_pass_checkpoints: MAX_PASS_CHECKPOINTS,
                ..TextRunnerCapabilities::default()
            },
        }
    }

    /// One session = its device K/V (8 global slots x context rows + 40
    /// rings) and convolution histories; activations and expert staging are
    /// the engine's. The host lets sessions that do not all fit at full
    /// context share the demand-mapped part.
    fn resource_claim(&self) -> TextRunnerResourceClaim {
        // The encoder's weights (about 0.65 GB as binary16) and current
        // workspace (`device_bytes`).
        let vision = self
            .vision
            .as_ref()
            .map_or(0, |v| v.encoder().weight_bytes() + v.encoder().workspace_bytes());
        TextRunnerResourceClaim {
            resident_weights_bytes: Some(self.weight_bytes + vision),
            state_capacity_bytes: gufo_hip::device_memory().ok().map(|(free, _)| free),
            per_request_state_bytes: Some(self.session_bytes),
            // Activations and expert staging are the engine's; with
            // `--mmproj` the encoder's workspace for a 4096-token image and
            // the image cache's rows come on top.
            temporary_scratch_bytes: Some(self.vision.as_ref().map_or(0, |v| v.scratch_bytes())),
            retained_snapshot_capacity_bytes: Some(text::host_snapshot_budget_bytes()),
            retained_snapshot_ceiling_bytes: Some(text::host_snapshot_ceiling_bytes()),
            requires_device_runtime_lock: true,
            demand_mapped_state_bytes: Some(self.demand_mapped_bytes),
        }
    }

    /// Batched decode: one weight pass for up to eight sessions.
    fn supported_plans(&self) -> Vec<TextExecutionPlan> {
        let mut plans = vec![TextExecutionPlan::SERIAL];
        if self.batch_capable {
            plans.extend((2..=MAX_DECODE_BATCH).map(TextExecutionPlan::batched));
        }
        plans
    }

    fn tokenize(&self, text: &str) -> Result<Vec<Token>> {
        Ok(self.tok.encode(text.as_bytes(), true))
    }

    fn reasoning_budget_tags(&self) -> ReasoningTags {
        ga::budget_tags()
    }

    /// The streamed text carries the open framing and one <|end_message|>
    /// closing the block (`ReasoningDelimiters`).
    fn reasoning_markup(&self) -> ReasoningMarkup {
        ReasoningMarkup {
            start: ga::REASONING_DELIMITERS.0,
            end: ga::REASONING_DELIMITERS.1,
            model_opens: true,
        }
    }

    /// A turn is a list of blocks: the model can think again after an
    /// answer block, and the later thought joins the reasoning.
    fn reasoning_repeats(&self) -> bool {
        true
    }

    /// No effort level turns thinking off (level 0 is the minimum, per the
    /// model card): the model may still open a thought.
    fn reasoning_room_when_off(&self) -> bool {
        true
    }

    fn render_and_tokenize(&self, request: &ChatRequest) -> Result<Option<Vec<Token>>> {
        let rendered = ga::render_and_tokenize(&self.tok, request, None).map_err(Error::invalid)?;
        Ok(Some(rendered.ids))
    }

    /// The chat template's text for /apply-template, control tokens spelled
    /// out.
    fn render_prompt(&self, request: &ChatRequest) -> Result<Option<String>> {
        ga::render_prompt(request).map(Some).map_err(Error::invalid)
    }

    /// The prompt and what the request tells the runner: whether a call is
    /// required or a single one allowed, the declared names' tokens, the
    /// images at their placeholders. The cache snapshots the prompt before
    /// the assistant framing.
    fn prepare_prompt(
        &self,
        request: &ChatRequest,
    ) -> Result<Option<TextPreparedPrompt<Inkling2PromptContext>>> {
        // Images: decode them all first (the row count of each sets how
        // many placeholders the template writes), in the order the template
        // renders them.
        let mut images = match &self.vision {
            Some(vision) => vision.decode_images(request)?,
            None => {
                refuse_images(request)?;
                Vec::new()
            }
        };
        let rendered = ga::render_and_tokenize(&self.tok, request, Some(&image_counts(&images)))
            .map_err(Error::invalid)?;
        let tokens = rendered.ids;
        let framing = ga::generation_framing_tokens(request);
        let prefix =
            if framing != 0 && tokens.len() > framing { tokens.len() - framing } else { 0 };
        let tools = !request.tools.is_empty() && request.tool_choice != ToolChoice::None;
        let mut context = Inkling2PromptContext {
            tokens: if self.max_draft > 0 {
                tokens.iter().map(|&t| t as i32).collect()
            } else {
                Vec::new()
            },
            call_required: ga::call_required(request),
            // The grammar's rule: parallel calls only without a response
            // format.
            single_call: tools
                && (!request.parallel_tool_calls || request.response_format.is_some()),
            ..Inkling2PromptContext::default()
        };
        if tools {
            for tool in &request.tools {
                let mut ids = Vec::new();
                self.tok.encode_ordinary(tool.name.as_bytes(), &mut ids);
                context.call_names.push(ids);
            }
            context.header_names = request.response_format.is_none();
        }
        if let Some(vision) = self.vision.as_ref().filter(|_| !images.is_empty()) {
            place_images(&mut images, &rendered.image_positions)?;
            // The tokens (placeholders) are a separate key, so a prefix
            // reuses state only when its images are the same pixels at the
            // same positions.
            let identity = cache_identity(vision.identity(), &images);
            context.cache_identity = identity.complete;
            context.cache_prefixes = identity.prefixes;
            context.images = images;
        }
        Ok(Some(TextPreparedPrompt {
            tokens,
            context: Some(Arc::new(context)),
            cache_prefix_tokens: prefix,
        }))
    }

    fn count_prompt_tokens(&self, request: &ChatRequest) -> Result<Option<usize>> {
        Ok(self.prepare_prompt(request)?.map(|prompt| prompt.tokens.len()))
    }

    fn set_prompt_context(
        &self,
        state: &mut Inkling2State,
        context: Option<&Arc<Inkling2PromptContext>>,
    ) -> Result<()> {
        let turn = &mut state.turn;
        let c = context.map(|c| &**c);
        turn.budget_closed = false;
        turn.thought_closed = false;
        turn.call_required = c.is_some_and(|c| c.call_required);
        turn.single_call = c.is_some_and(|c| c.single_call);
        turn.call_done = false;
        turn.call_names = c.map(|c| c.call_names.clone()).unwrap_or_default();
        turn.header_names = c.is_some_and(|c| c.header_names);
        turn.call_prefix.clear();
        turn.pending = None;
        turn.prompt = context.filter(|c| !c.images.is_empty()).cloned();
        turn.history_ok = c.is_some_and(|c| !c.tokens.is_empty());
        turn.history.clear();
        if let Some(c) = c.filter(|_| turn.history_ok) {
            turn.history.extend_from_slice(&c.tokens);
        }
        let spec = &mut state.spec;
        spec.backoff = DsparkBackoff::default();
        spec.copy_backoff = CopyBackoff::default();
        spec.copy_run = false;
        spec.copy_rows = 0;
        spec.copy_streak = 0;
        spec.lookup.clear();
        spec.lookup.begin_request();
        Ok(())
    }

    /// The prompt ends with the assistant header and the model chooses the
    /// block: a thought, an answer or a call. No effort level turns thinking
    /// off, so reasoning "off" only lowers the effort.
    fn initial_output_state(&self, _request: &ChatRequest) -> InitialOutputState {
        InitialOutputState::Auto
    }

    fn tool_format(&self) -> ToolFormat {
        ToolFormat::Inkling2
    }

    /// Grammars see the tokens' own bytes: the prompt already wrote the
    /// thought's header, so the model opens it with <|content_thinking|>
    /// alone, and closes it with the answer block's framing, which the
    /// streamed text drops (`ReasoningGrammarMarkers`).
    fn reasoning_grammar_markers(&self, _request: &ChatRequest) -> Option<ReasoningMarkup> {
        Some(ReasoningMarkup {
            start: ga::REASONING_GRAMMAR_MARKERS.0,
            end: ga::REASONING_GRAMMAR_MARKERS.1,
            model_opens: true,
        })
    }

    /// Chat requests may carry images with `--mmproj` (`supports_vision`).
    fn supports_images(&self) -> bool {
        self.vision.is_some()
    }

    /// The encoder's workspace grows to the largest image seen (up to about
    /// 1 GiB) and is needed only while one is encoded.
    fn idle(&self) {
        if let Some(vision) = &self.vision {
            vision.idle();
        }
    }

    fn poll_device(&self) -> text::DeviceStatus {
        device_status(self.device_probe.poll())
    }

    fn build_constraint_vocabulary(&self) -> Result<ConstraintVocabulary> {
        let size = u32::try_from(self.tok.vocab_size())
            .map_err(|_| Error::invalid("vocabulary exceeds the token ID range"))?;
        ConstraintVocabulary::new(size, |id| {
            Ok(Piece { text: self.tok.token_bytes(id).to_vec(), stop: self.tok.is_stop(id) })
        })
    }

    fn decode(&self, tokens: &[Token]) -> Result<Vec<u8>> {
        Ok(self.tok.decode(tokens))
    }

    fn create_sampler(&self, config: &SamplingConfig, prompt: &[Token]) -> Result<SamplerState> {
        SamplerState::new(config.clone(), prompt)
    }

    fn preview_first_token(
        &self,
        state: &mut Inkling2State,
        sampler: &mut SamplerState,
    ) -> Result<Option<TextDecodeSelection>> {
        self.select_next(state, sampler).map(Some)
    }

    fn prefill(
        &self,
        state: &mut Inkling2State,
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
            _ => Err(Error::logic("Inkling 2 Mini prefill stopped without boundaries")),
        }
    }

    fn prefill_checkpoint_bytes(
        &self,
        state: &Inkling2State,
        prompt: &[Token],
        offset: usize,
        max_input_tokens: usize,
        boundary: usize,
    ) -> Result<Option<usize>> {
        if offset != state.session.position() || offset >= prompt.len() {
            return Ok(None);
        }
        let consumed = (prompt.len() - offset).min(max_input_tokens.max(1)).min(MAX_STEP_TOKENS);
        if !can_capture_in_pass(offset, consumed, boundary, self.ubatch, self.ring_window) {
            return Ok(None);
        }
        Ok(Some(self.lock().prefill_checkpoint_scratch_bytes()))
    }

    /// Passes of 2,048 tokens beside other requests, split by visits into
    /// up to 16 layer groups so other sessions keep decoding; every decoding
    /// session may step between two groups (`TextSchedulingProfile`).
    fn scheduling_profile(&self) -> TextSchedulingProfile {
        TextSchedulingProfile {
            pass_tokens: SHARED_PASS_TOKENS,
            max_layer_groups: MAX_LAYER_GROUPS,
            max_yield_decode_width: MAX_DECODE_BATCH,
        }
    }

    fn begin_prefill(
        &self,
        state: &mut Inkling2State,
        pass: TextPrefillPass<'_>,
    ) -> Result<TextPrefillProgress> {
        self.start_prefill(state, pass)
    }

    /// The next layer groups of a paused pass; after the cache captured a
    /// reached checkpoint, the next one, or the end of the step.
    fn resume_prefill(&self, state: &mut Inkling2State) -> Result<TextPrefillProgress> {
        if state.paused.is_some() {
            if !state.session.paused() {
                state.paused = None;
                return Err(Error::logic("Inkling 2 Mini state lost its paused pass"));
            }
            let progress = self.run_pass(state, None);
            return self.pass_progress(state, progress);
        }
        let Some(at) = state.component.boundary() else {
            return Err(Error::logic("Inkling 2 Mini state has no prefill step at a checkpoint"));
        };
        // Every transfer reading the checkpoint settles first; a capture
        // that returned with one pending fails the step.
        let pending = state.component.pending();
        state.component.set_boundary(None);
        let next = state.pass.as_ref().and_then(|pass| pass.reached.get(at + 1)).map(|r| r.index);
        if pending || next.is_none() {
            let Some(pass) = state.pass.take() else {
                return Err(Error::logic("Inkling 2 Mini state lost its prefill step"));
            };
            if let Some(storage) = pass.storage {
                self.lock().return_checkpoint_storage(storage);
            }
            if pending {
                return Err(Error::logic("in-pass capture returned with pending transfers"));
            }
            return Ok(TextPrefillProgress::Done(TextPrefillStep {
                consumed_tokens: pass.consumed,
                decode_ready: pass.decode_ready,
            }));
        }
        state.component.set_boundary(Some(at + 1));
        Ok(TextPrefillProgress::Boundary(next.unwrap_or_default()))
    }

    fn select_next(
        &self,
        state: &mut Inkling2State,
        sampler: &mut SamplerState,
    ) -> Result<TextDecodeSelection> {
        check_running(state)?;
        if let Some(pending) = state.turn.pending.take() {
            return Ok(pending); // a step selected it already
        }
        let position = state.session.position();
        let engine = self.lock();
        let logits = engine.logits(&mut state.session).map_err(engine_error)?;
        if logits.is_empty() && position < self.max_context as usize {
            return Err(Error::runtime("Inkling 2 Mini token selection has no logits"));
        }
        self.select(&mut state.turn, sampler, logits, position)
    }

    fn advance(&self, state: &mut Inkling2State, token: Token) -> Result<()> {
        check_running(state)?;
        let id = engine_token(token)?;
        let pos = state.session.position();
        guard_writes(state, pos, pos + 1)?;
        self.lock().decode(&mut state.session, id).map_err(engine_error)?;
        self.commit_token(&mut state.turn, token);
        Ok(())
    }

    /// The header text `piece` holds back after the committed tokens and
    /// `unadvanced`, a selected token not committed yet (`HeldText`).
    fn held_text(&self, state: &Inkling2State, unadvanced: Option<Token>) -> Result<Vec<u8>> {
        let turn = &state.turn;
        let Some(token) = unadvanced else {
            return Ok(if turn.block == Block::Tool { self.held_name(turn) } else { Vec::new() });
        };
        // Otherwise the token's own piece settled the header.
        if !matches!(turn.block, Block::AfterHeader | Block::Tool)
            || token == self.t_header
            || self.next_block(turn, token) != Block::Tool
        {
            return Ok(Vec::new());
        }
        let mut out = self.held_name(turn);
        out.extend_from_slice(self.tok.token_bytes(token));
        Ok(out)
    }

    /// A lone request's step (`DecodeStep` without a drafter).
    fn decode_step(
        &self,
        state: &mut Inkling2State,
        max_tokens: usize,
        sampler: &mut SamplerState,
    ) -> Result<TextDecodeStep> {
        if !self.batch_capable {
            return text::default_decode_step(self, state, max_tokens, sampler);
        }
        check_running(state)?;
        if max_tokens == 0 {
            return Ok(TextDecodeStep::default());
        }
        self.step_one(state, max_tokens, sampler)
    }

    /// Several requests (`DecodeBatch`): their anchors (the pending token,
    /// or a selection from the session's logits) are emitted, each drafts
    /// after its anchor, and one verification step evaluates every anchor
    /// and the proposals the joint width policy keeps
    /// ([`choose_dspark_batch_widths`]: rows go to the drafts most likely
    /// to survive while they pay for their share of the step);
    /// [`Self::resolve`] then keeps, per request, the proposals its own
    /// selections confirm. Without proposals the step is a batched
    /// one-token decode, and each request's next token is selected from its
    /// new logits and kept as its next anchor. Every row has the arithmetic
    /// of the request's lone one-token decode, so each request's tokens and
    /// draws are those of plain decoding.
    fn decode_batch(
        &self,
        decodes: &mut [TextRunnerDecode<'_, Inkling2State, SamplerState>],
    ) -> Result<Vec<Result<TextDecodeStep>>> {
        let n = decodes.len();
        if !(2..=MAX_DECODE_BATCH).contains(&n) || !self.batch_capable {
            return Ok(text::default_decode_batch(self, decodes));
        }
        let t0 = Instant::now();
        let mut working: Vec<SamplerState> = decodes.iter().map(|d| d.sampler.clone()).collect();
        let mut steps: Vec<Result<TextDecodeStep>> = (0..n)
            .map(|_| {
                Ok(TextDecodeStep {
                    execution_plan: TextExecutionPlan::batched(n),
                    ..TextDecodeStep::default()
                })
            })
            .collect();
        let mut lanes: Vec<Lane> = Vec::new();
        {
            let mut engine = self.lock();
            for (i, d) in decodes.iter_mut().enumerate() {
                let anchor = check_running(d.state)
                    .and_then(|()| self.take_anchor(&mut engine, d.state, &mut working[i]))
                    .and_then(|anchor| Ok((engine_token(anchor.token)?, anchor)));
                match (anchor, &mut steps[i]) {
                    (Ok((token, anchor)), Ok(step)) => {
                        if anchor.stop || d.max_tokens == 0 {
                            step.stop = anchor.stop;
                            step.terminal_logprobs = anchor.logprobs;
                            continue;
                        }
                        step.selections.push(anchor);
                        lanes.push(Lane::new(i, token, d.max_tokens - 1));
                    }
                    (Err(e), step) => *step = Err(e),
                    (Ok(_), Err(_)) => {}
                }
            }
        }
        let b = lanes.len();
        // Drafting: each lane proposes after its anchor, stopping once a
        // further row would cost more of the step than the tokens it is
        // expected to add.
        let (mut drafted, mut neural, mut draft_ms) = (false, false, 0.0);
        if b >= 2 && self.draft_window > 0 {
            let (draft, max_rows) = {
                let mut policy = self.policy();
                (policy.batch_backoff[b].draft(), policy.costs_batch.max_rows())
            };
            let mut engine = self.lock();
            let mut requesting = Vec::new();
            for (k, l) in lanes.iter_mut().enumerate() {
                let d = &mut decodes[l.i];
                l.mode = self.mode_of(&d.state.turn, &working[l.i]);
                l.sampled = working[l.i].config().temperature > 0.0;
                if l.budget == 0 {
                    continue;
                }
                let room = max_rows as isize - b as isize;
                // the joint width policy spreads `room` rows over the lanes:
                // a lane rarely takes more than twice its share, and every
                // drafted row costs the DFlash2 drafter's head a row (up to
                // 32 in all keep the 2-bit head)
                let bi = b as isize;
                let share = if self.dflash2 { 2.max((2 * room / bi).min(32 / bi)) } else { room };
                let verify_room = engine.verify_rows(&d.state.session) - 1;
                let limit = self
                    .max_draft
                    .min(l.budget)
                    .min(verify_room)
                    .min(room.min(share).max(0) as usize);
                if limit == 0 {
                    continue;
                }
                // copied proposals first (they cost nothing; greedy copies may
                // take every row left, the drafter's head reads none of them)
                let Inkling2State { session, turn, spec, .. } = &mut *d.state;
                let pos = session.position();
                l.n = if l.sampled {
                    self.propose_copy(
                        turn,
                        spec,
                        pos,
                        true,
                        limit,
                        &mut l.drafts,
                        &mut l.conf,
                        &mut l.copy_start,
                    )
                } else {
                    let limit = l.budget.min(verify_room).min(room.max(0) as usize);
                    self.propose_copy_greedy(
                        turn,
                        spec,
                        pos,
                        limit,
                        &mut l.drafts,
                        &mut l.conf,
                        &mut l.copy_start,
                    )
                };
                if l.n > 0 {
                    l.copied = true;
                    drafted = true;
                    continue;
                }
                if !draft || !engine.draft_ready(session) {
                    continue;
                }
                l.n = limit;
                requesting.push(k);
            }
            if !requesting.is_empty() {
                let ts = Instant::now();
                // keep drafting while the first i drafts' survival pays for
                // the extra rows' share of a plain step
                let mut more: Vec<_> = requesting
                    .iter()
                    .map(|&k| {
                        let cal =
                            if lanes[k].mode.coupled { CalKind::Coupled } else { CalKind::Drafted };
                        move |i: usize, p: &[f32]| {
                            let policy = self.policy();
                            let costs = &policy.costs_batch;
                            let sv: f64 =
                                p[..i].iter().map(|&p| policy.cal(cal).estimate(p)).product();
                            let per_token = costs.verify(b) / b as f64;
                            let max = costs.max_rows();
                            let extra =
                                costs.verify((b + i).min(max)) - costs.verify((b + i - 1).min(max));
                            sv * per_token > extra
                        }
                    })
                    .collect();
                let (proposed, done) = {
                    let at: Vec<usize> = requesting.iter().map(|&k| lanes[k].i).collect();
                    let sessions = sessions_at(decodes, &at);
                    let mut reqs: Vec<ProposeRequest<'_>> = Vec::with_capacity(requesting.len());
                    let mut want = requesting.iter().peekable();
                    let mut chosen = lanes
                        .iter_mut()
                        .enumerate()
                        .filter_map(|(k, l)| (want.next_if(|&&w| w == k).is_some()).then_some(l));
                    for ((session, more), l) in sessions.into_iter().zip(&mut more).zip(&mut chosen)
                    {
                        reqs.push(ProposeRequest {
                            session,
                            anchor: l.anchor,
                            n: l.n,
                            out: &mut l.drafts[..],
                            confidence: Some(&mut l.conf[..]),
                            more: Some(more as drafter::More<'_>),
                            coupled: l.mode.coupled.then_some(&l.mode.cp),
                            done: 0,
                        });
                    }
                    let proposed = engine.propose_batch(&mut reqs);
                    (proposed, reqs.iter().map(|r| r.done).collect::<Vec<_>>())
                };
                match proposed {
                    Ok(()) => {
                        for (&k, &done) in requesting.iter().zip(&done) {
                            lanes[k].n = done;
                            drafted |= done > 0;
                            neural |= done > 0;
                        }
                    }
                    // decode without drafts
                    Err(_) => requesting.iter().for_each(|&k| lanes[k].n = 0),
                }
                draft_ms = ms(ts.elapsed());
            }
        }
        if drafted && !lanes.is_empty() {
            let w = {
                let policy = self.policy();
                let p: Vec<&[f32]> = lanes.iter().map(|l| &l.conf[..l.n]).collect();
                let c: Vec<&DsparkCalibration> =
                    lanes.iter().map(|l| policy.cal(l.cal())).collect();
                let mut w = [0usize; MAX_DECODE_BATCH];
                choose_dspark_batch_widths(&p, &c, &policy.costs_batch, draft_ms, &mut w);
                w
            };
            for (l, &w) in lanes.iter_mut().zip(&w) {
                l.width = w;
            }
        }
        // The rows each lane's step writes are guarded without the engine.
        lanes.retain(|l| {
            let pos = decodes[l.i].state.session.position();
            match guard_writes(decodes[l.i].state, pos, pos + 1 + l.width) {
                Ok(()) => true,
                Err(e) => {
                    steps[l.i] = Err(e);
                    false
                }
            }
        });
        let extra: usize = lanes.iter().map(|l| l.width).sum();
        let t1 = Instant::now();
        if extra == 0 {
            self.plain_batch(decodes, &mut working, &mut steps, &lanes, b, neural, draft_ms, t1);
        } else {
            self.verify_lanes(decodes, &mut working, &mut steps, &mut lanes, b, t0, t1);
        }
        for (d, working) in decodes.iter_mut().zip(&working) {
            d.sampler.copy_draw_state_from(working);
        }
        Ok(steps)
    }

    /// One token for each of several sessions in one weight pass
    /// (`AdvanceBatch`).
    fn advance_batch(
        &self,
        advances: &mut [TextRunnerAdvance<'_, Inkling2State>],
    ) -> Result<Vec<Result<()>>> {
        if !(2..=MAX_DECODE_BATCH).contains(&advances.len()) {
            return Ok(text::default_advance_batch(self, advances));
        }
        let ids = advances.iter().map(|a| engine_token(a.token)).collect::<Result<Vec<_>>>()?;
        for a in advances.iter() {
            check_running(a.state)?;
            let pos = a.state.session.position();
            guard_writes(a.state, pos, pos + 1)?;
        }
        let decoded = {
            let mut sessions: Vec<&mut Session> =
                advances.iter_mut().map(|a| &mut a.state.session).collect();
            self.lock().decode_batch(&mut sessions, &ids)
        };
        // A failed step leaves the sessions unchanged or half-advanced:
        // every lane reports it.
        if let Err(e) = decoded {
            let e = engine_error(e);
            return Ok(advances.iter().map(|_| Err(e.clone())).collect());
        }
        for a in advances.iter_mut() {
            self.commit_token(&mut a.state.turn, a.token);
        }
        Ok(advances.iter().map(|_| Ok(())).collect())
    }

    fn checkpoint_position(&self, state: &Inkling2State) -> Result<usize> {
        Ok(state.session.position())
    }

    /// `CreateComponentCacheResources`: the HIP backing of the adapter with
    /// the default hooks.
    fn create_cache_resources(
        &self,
        ledger: &gufo_cache::ResourceLedger,
        ram_bytes: usize,
    ) -> Result<text::ComponentCacheResources<Inkling2State>> {
        let _ = ram_bytes;
        self.cache_resources(ledger, None)
    }

    /// `CreateComponentCacheResourcesForSessions`: the transfer streams and
    /// leases of `sessions` slots.
    fn create_cache_resources_for_sessions(
        &self,
        ledger: &gufo_cache::ResourceLedger,
        ram_bytes: usize,
        sessions: usize,
    ) -> Result<text::ComponentCacheResources<Inkling2State>> {
        let _ = ram_bytes;
        let plan = gufo_cache::resources::plan_component_transfers(sessions)?;
        self.cache_resources(ledger, Some(plan))
    }

    /// The adapter's validation set the frontier; the runner only checks it
    /// agrees with the cache (`ReconcileComponentState`).
    fn reconcile_state(&self, state: &mut Inkling2State, position: usize) -> Result<()> {
        if state.session.position() != position {
            return Err(Error::logic(
                "Inkling 2 Mini restored position does not match the cache frontier",
            ));
        }
        Ok(())
    }

    fn has_decode_frontier(&self, state: &Inkling2State) -> bool {
        state.session.has_logits()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every index runs once, on the caller and the selection threads; a
    /// call from inside a lane runs its indices on that lane's thread.
    #[test]
    fn lanes_run_every_index_once() {
        for (threads, n, sampled) in [(7, 8, 8), (7, 8, 3), (0, 5, 5), (3, 1, 9), (2, 30, 30)] {
            let runs: Vec<AtomicUsize> = (0..n).map(|_| AtomicUsize::new(0)).collect();
            let threaded = sampled > SERIAL_ROWS && threads > 0 && n >= 2;
            for_each_lane(threads, n, sampled, |k| {
                let thread = std::thread::current().id();
                let nested: Vec<AtomicUsize> = (0..4).map(|_| AtomicUsize::new(0)).collect();
                for_each_lane(threads, 4, 4, |j| {
                    assert!(
                        !threaded || std::thread::current().id() == thread,
                        "a nested call runs alone"
                    );
                    nested[j].fetch_add(1, Ordering::Relaxed);
                });
                assert!(nested.iter().all(|c| c.load(Ordering::Relaxed) == 1));
                runs[k].fetch_add(1, Ordering::Relaxed);
            });
            assert!(runs.iter().all(|c| c.load(Ordering::Relaxed) == 1), "{threads} {n} {sampled}");
        }
    }
}
