//! Dense Qwen as an LLM engine of the host's runner (`gufo-engine-runner`):
//! a port of `QwenTextRunner` and `QwenTextRunnerState`
//! (`src/cli/serve/inference_backend.cpp`), autoregressive or with DFlash2
//! speculation, with the 27B's vision sidecar.
//!
//! The engine selects every token itself (`decode_in_rounds`): the runner's
//! selection samples on the device (`SampleLastLogits`) or takes the argmax
//! frontier its forward computed, which the host's sampler would not
//! reproduce draw for draw. Without a drafter the host steps one token at a
//! time, as the C++ runner's descriptor has it: the engine's preview selects
//! (`SelectNext`) and its decode runs the token (`Advance`, or `AdvanceBatch`
//! in one batched forward for concurrent requests). A DFlash2 round
//! publishes the frontier once and verifies a block (`DecodeSpeculative`),
//! the correction staying the pending frontier; concurrent requests share
//! one verification. A prompt step runs as one pass
//! split into layer groups, or with in-pass checkpoints as consecutive
//! passes ending at each boundary (`PrefillThrough`), where the state reads
//! as the frontier the pass left. The request's cancellation rolls a step
//! back to its start.
//!
//! The inventory is the C++ adapter's ([`crate::continuation`]); the host
//! derives the cache adapter from it, lending the K/V rows from their device
//! addresses. Target sessions live on the model's stream, draft sessions and the
//! shared draft scratch on a draft stream, so a proposal overlaps the
//! target's replay; one operation runs at a time under the model lock.

use std::sync::{Arc, Mutex, MutexGuard, PoisonError, TryLockError};

use gufo_core::qwen_tokenizer::StopTokens;
use gufo_core::sampling::{SamplerState, SamplingConfig, TokenLogprobs, collect_logprobs};
use gufo_core::text::lora::{TextAdapterKind, TextLoraRegistration, TextLoraSelection};
use gufo_core::text::{
    self, CancellationCheck, Error, Result, TextPrefillProgress, TextPrefillStep, Token,
};
use gufo_ext_llm::{
    Concurrency, DecodeLane, Engine, EngineInfo, EngineLora, EngineResources, EngineState,
    FrontierRow, InPassCheckpoints, Inventory, NO_HEAD, PassInput, PassProgress, Piece, PieceMut,
    PromptFormat, Round, RoundLane, Speculation, Tokenizer,
};
use gufo_hip::{DeviceProbe, DeviceProbeStatus, DeviceSlice, DeviceSliceMut, Stream};
use gufo_mem::StateAccount;
use gufo_qwen::prompt_format::{QwenImages, QwenPrompt, QwenPromptFormat, QwenTokens};
use gufo_qwen::vision::Encoder;

use crate::config::ModelConfig;
use crate::continuation::{
    self, FRONTIER_METADATA_BYTES, Frontier, FrontierRef, METADATA_BYTES, Metadata, parts,
};
use crate::dflash::draft::{DraftContext, MAX_PENDING_ROWS};
use crate::engine::{
    MAX_WIDE_VERIFY_ROWS, Model, NONFINITE_LOGITS, NONFINITE_ROW, PromptError, PromptPass,
    PromptProgress, Session, yield_layers,
};
use crate::prefill_groups::{PREFILL_UNIT_TOKENS, PrefillPassTime, prefill_yield_layers};
use crate::runner::{DFlash, Exec, spec_parts};
use crate::verifier::{SpecExec, StepRequest, StepResult, Verifier};

/// Beside decoders, prompts keep the 4,096-row pass and split it into layer
/// groups: one pass of the 27B takes about 6.5 s, a decode step about 82 ms.
const MAX_PREFILL_LAYER_GROUPS: usize = 16;
/// Cache boundaries one prefill step captures in place
/// (`kMaxInPassCheckpoints`): within a 4,096-row pass, its grid checkpoints
/// and both prompt targets.
const MAX_IN_PASS_CHECKPOINTS: usize = 4;
/// Tokens a frontier keeps pending for resumption (`kQwenMaxResumeTokens`).
const MAX_RESUME_TOKENS: usize = 9;
// A step that keeps more rows than an ordinary verification (a wide copy)
// leaves the draft caught up and cannot rewind (`FinishSpeculativeDecode`).
const _: () = assert!(MAX_RESUME_TOKENS == MAX_PENDING_ROWS + 1);
/// `ForwardToken`'s check at the end of the context.
const TOKEN_BEYOND_CONTEXT: &str = "token position exceeds the GPU context length";
/// `ForwardVerificationBatch`'s check at the end of the context.
const VERIFICATION_BEYOND_CONTEXT: &str = "Qwen verification exceeds a session context";

fn engine(message: String) -> Error {
    Error::runtime(message)
}

/// What the engine and every state share: the model and the draft under the
/// model lock, and the shapes the passes check against.
pub(crate) struct Core {
    pub(crate) exec: Mutex<Exec>,
    pub(crate) dflash: Option<DFlash>,
    pub(crate) config: ModelConfig,
    pub(crate) stops: StopTokens,
    pub(crate) max_context: u32,
    pub(crate) max_prompt_batch: usize,
    /// Every state's device bytes at full context (`ResourceClaim`).
    pub(crate) state_bytes: usize,
    /// The part of `state_bytes` in demand-mapped K/V regions; zero without
    /// demand mapping.
    pub(crate) demand_mapped_bytes: usize,
    /// The 27B's vision encoder, which the sessions' passes run.
    pub(crate) vision: Option<Arc<Encoder>>,
}

/// A prefill step that captures prompt checkpoints in place
/// (`PrefillThrough`, #1224): it runs the passes that separate steps ending
/// at each boundary would run, so every capture and output keeps their
/// arithmetic, and the host's layer groups span the passes. Between two
/// passes the state is the frontier at a boundary, which the cache captures
/// ([`PassProgress::Boundary`]); it then takes no call but `resume_pass`,
/// a restore and a reset.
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
    fn new(state: &QwenSequence) -> Result<Self> {
        let mut pending = [0; MAX_RESUME_TOKENS];
        pending
            .get_mut(..state.resume_tokens.len())
            .ok_or_else(|| Error::logic("Qwen state has too many pending tokens"))?
            .copy_from_slice(&state.resume_tokens);
        Ok(Self { pending, pending_len: state.resume_tokens.len(), position: state.position })
    }
}

/// What finishes a prefill step once its pass ends.
enum PassEnd {
    /// Autoregressive: the frontier after `consumed` tokens from `offset`.
    Autoregressive { offset: usize, consumed: usize, decode_ready: bool },
    /// DFlash's first pass: the draft primes on the pass's tokens
    /// (`Prime`).
    Prime { decode_ready: bool },
    /// DFlash behind a retained prefix (`ExtendPrompt`).
    Extend { position: u32, decode_ready: bool },
}

/// The host-side components a restore loads before its validation
/// (`State::{frontier_bytes, draft_metadata, draft_features}`).
struct RestoreBuffers {
    frontier: Vec<u8>,
    draft_metadata: Vec<u8>,
    draft_features: Vec<u8>,
}

/// What a round emitted: its tokens, a stop token last, their log
/// probabilities and the draft counts (`TextDecodeStep`).
#[derive(Default)]
struct Emitted {
    round: Round,
    logprobs: Vec<Option<TokenLogprobs>>,
    stop: bool,
}

impl Emitted {
    /// Tokens published before a stop token.
    fn published(&self) -> usize {
        self.round.tokens.len() - usize::from(self.stop)
    }

    fn push(&mut self, token: u32, logprobs: Option<TokenLogprobs>) {
        self.round.tokens.push(token);
        self.logprobs.push(logprobs);
    }

    /// The round, with log probabilities when every token has them.
    fn finish(mut self) -> Round {
        if !self.logprobs.is_empty() && self.logprobs.iter().all(Option::is_some) {
            self.round.logprobs = self.logprobs.into_iter().flatten().collect();
        }
        self.round
    }
}

/// A request's sequence state and its frontier (`QwenTextRunnerState`).
pub struct QwenSequence {
    core: Arc<Core>,
    session: Session,
    position: usize,
    frontier: Option<u32>,
    frontier_logits: Vec<f32>,
    frontier_published: bool,
    resume_tokens: Vec<u32>,
    /// `Invalidate` resets the device state before the next use.
    reset_pending: bool,
    verifier: Option<Verifier>,
    /// The speculative sequence; its last token anchors a proposal.
    sequence: Vec<u32>,
    /// The frontier before an unfinished verification, for cancellation
    /// (`PrepareCancellation`).
    rollback_position: Option<usize>,
    rollback_tokens: Vec<u32>,
    rollback_logits: Vec<f32>,
    /// False for an `ignore_eos` request: stop tokens are published and
    /// generation continues. Verification still ends its accepted run at
    /// every stop token, which clips the draft window there. Set from each
    /// round's lane.
    stop_at_eos: bool,
    /// A prefill step waiting between two layer groups; the state takes no
    /// other work until it ends.
    paused: Option<PausedPrefill>,
    /// A prefill step of several passes that captures checkpoints in place.
    in_pass: Option<InPassStep>,
    /// The session's logits buffer holds the last executed row's logits
    /// (`logits_valid`), which a component capture keeps.
    logits_valid: bool,
    /// The frontier's row read for the host ([`EngineState::frontier`]).
    frontier_row: Vec<f32>,
    /// A component restore in progress.
    restore: Option<RestoreBuffers>,
    /// The request's cancellation check, which the session polls; an
    /// in-pass step's later passes run without it.
    cancel: Option<CancellationCheck>,
}

impl QwenSequence {
    /// The device sequence, for driving the model directly (tests).
    pub fn session(&self) -> &Session {
        &self.session
    }

    /// The logits buffer holds the frontier's logits.
    fn logits_valid(&self) -> bool {
        self.logits_valid && self.frontier.is_some()
    }

    /// The frontier a capture writes, borrowed (no copy of the logits).
    fn frontier_ref(&self) -> FrontierRef<'_> {
        FrontierRef {
            token: self.frontier,
            published: self.frontier_published,
            pending: &self.resume_tokens,
            logits: &self.frontier_logits,
        }
    }

    /// Host state before a component restore's loads: no frontier, no paused
    /// pass (`BeginRestore`).
    fn begin_component_restore(&mut self) {
        self.paused = None;
        self.end_in_pass();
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
    fn finish_component_restore(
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

    /// Host state of an invalidated sequence (`Invalidate`): the device
    /// state resets before its next use.
    fn forget(&mut self) {
        self.paused = None;
        self.end_in_pass();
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

    /// An in-pass step ended: its later passes ran without the request's
    /// cancellation check, which the session polls again.
    fn end_in_pass(&mut self) {
        self.in_pass = None;
        self.session.set_cancellation_check(self.cancel.clone());
    }

    /// The valid bytes of a draft ring (`injected` rows of its history), the
    /// rest of the component zeros, as the C++ adapter writes them.
    fn ring_valid_bytes(&self, total: usize) -> Option<usize> {
        let session = self.verifier.as_ref()?.draft().session();
        let capacity = session.history_capacity().max(1) as usize;
        Some(total / capacity * (session.injected().min(session.history_capacity()) as usize))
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
        self.verifier.as_mut().ok_or_else(|| Error::logic("Qwen state has no speculative verifier"))
    }

    /// `VerificationRequest`: the step of this state, which may be rolled
    /// back to the current frontier until it completes.
    fn verification_request<'a>(
        &'a mut self,
        remaining: usize,
        sampler: &'a mut SamplerState,
        stops: StopTokens,
    ) -> Result<StepRequest<'a>> {
        let frontier =
            self.frontier.ok_or_else(|| Error::logic("Qwen speculative state has no frontier"))?;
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

    /// Index of an attention layer among the attention layers.
    fn attention_index(&self, layer: u32) -> usize {
        (layer / self.core.config.full_attention_interval) as usize
    }

    fn draft_ring(&self, value: bool, layer: u32) -> Option<DeviceSlice<'_, u8>> {
        self.verifier.as_ref()?.draft().session().ring(value, layer as usize)?.cast::<u8>()
    }
}

impl EngineState for QwenSequence {
    fn position(&self) -> u32 {
        u32::try_from(self.position).unwrap_or(u32::MAX)
    }

    /// The retained frontier logits, or the last row's, read once.
    fn frontier(&mut self) -> Result<FrontierRow<'_>> {
        if self.frontier_logits.is_empty() {
            if !self.logits_valid() {
                return Err(Error::logic("Qwen state has no frontier logits"));
            }
            let core = Arc::clone(&self.core);
            self.frontier_row = core.exec().model.logits(&self.session).map_err(engine)?;
            return Ok(FrontierRow { logits: &self.frontier_row, head: &NO_HEAD });
        }
        Ok(FrontierRow { logits: &self.frontier_logits, head: &NO_HEAD })
    }

    /// A DFlash2 round leaves the correction it published unevaluated.
    fn has_pending_token(&self) -> bool {
        self.verifier.is_some() && self.frontier_published
    }

    /// Also while a draft proposal is active, which only a failed round
    /// leaves: the C++ adapter's `Stable` refuses a capture then too.
    // Missing contract item: a state that refuses capture for a reason other
    // than a paused pass.
    fn has_paused_pass(&self) -> bool {
        self.paused.is_some()
            || self.verifier.as_ref().is_some_and(|verifier| verifier.draft().proposal_active())
    }

    /// The rows stay as they are until the reset: a transfer may still read
    /// them.
    fn invalidate(&mut self) {
        self.forget();
    }

    fn needs_reset(&self) -> bool {
        self.reset_pending
    }

    /// A valid empty state (`Invalidate` of the C++ adapter): the session
    /// and the draft start over.
    fn reset(&mut self) -> Result<()> {
        let core = Arc::clone(&self.core);
        core.exec().model.reset(&mut self.session).map_err(engine)?;
        self.forget();
        self.reset_pending = false;
        if let Some(verifier) = self.verifier.as_mut() {
            verifier.draft_mut().reset();
        }
        self.restore = None;
        Ok(())
    }

    /// The logits while they are valid (restores load them), the K/V planes
    /// of the attention layers, the recurrent layers' states and the draft's
    /// rings. The frontier, the draft's metadata and its features are host
    /// components.
    fn device(&self, part: u32, layer: u32) -> Option<DeviceSlice<'_, u8>> {
        let vocab = self.core.config.vocab_size as usize;
        match part {
            parts::LOGITS if self.restore.is_some() || self.logits_valid() => {
                self.session.logits_bytes(vocab).ok()
            }
            parts::KEY | parts::VALUE => {
                self.session.kv_plane(part == parts::VALUE, self.attention_index(layer)).ok()
            }
            parts::CONVOLUTION | parts::RECURRENT => self
                .session
                .recurrent_layer(
                    part == parts::RECURRENT,
                    self.core.config.ssm_layer_index(layer) as usize,
                )
                .ok(),
            _ => None,
        }
    }

    fn device_mut(&mut self, part: u32, layer: u32) -> Option<DeviceSliceMut<'_, u8>> {
        let vocab = self.core.config.vocab_size as usize;
        match part {
            parts::LOGITS => self.session.logits_bytes_mut(vocab).ok(),
            parts::KEY | parts::VALUE => {
                let index = self.attention_index(layer);
                self.session.kv_plane_mut(part == parts::VALUE, index).ok()
            }
            parts::CONVOLUTION | parts::RECURRENT => {
                let index = self.core.config.ssm_layer_index(layer) as usize;
                self.session.recurrent_layer_mut(part == parts::RECURRENT, index).ok()
            }
            _ => None,
        }
    }

    /// A draft ring's valid rows (`injected` of its history); the C++
    /// adapter writes canonical zeros past them.
    fn pieces(&self, part: u32, layer: u32) -> Vec<Piece<'_>> {
        if !matches!(part, parts::DRAFT_KEY | parts::DRAFT_VALUE) {
            return Vec::new();
        }
        let Some(ring) = self.draft_ring(part == parts::DRAFT_VALUE, layer) else {
            return Vec::new();
        };
        let valid = self.ring_valid_bytes(ring.len()).unwrap_or(0).min(ring.len());
        if valid == 0 {
            return Vec::new();
        }
        vec![Piece { offset: 0, bytes: ring.range(0..valid) }]
    }

    /// A restore loads the whole ring, the zeros past its valid rows
    /// included, as the C++ adapter's load does.
    fn pieces_mut(&mut self, part: u32, layer: u32) -> Vec<PieceMut<'_>> {
        if !matches!(part, parts::DRAFT_KEY | parts::DRAFT_VALUE) {
            return Vec::new();
        }
        let ring = self.verifier.as_mut().and_then(|verifier| {
            verifier
                .draft_mut()
                .session_mut()
                .ring_mut(part == parts::DRAFT_VALUE, layer as usize)?
                .cast::<u8>()
        });
        ring.map(|bytes| vec![PieceMut { offset: 0, bytes }]).unwrap_or_default()
    }

    /// The host components, encoded straight into `out` as C++ writes them;
    /// logits that are not valid read as zeros.
    fn read_host(&self, part: u32, _layer: u32, offset: usize, out: &mut [u8]) -> bool {
        let vocab = self.core.config.vocab_size as usize;
        let end = offset.checked_add(out.len());
        match part {
            parts::LOGITS => {
                if end.is_none_or(|end| end > vocab * 4) {
                    return false;
                }
                out.fill(0);
                true
            }
            parts::FRONTIER => {
                let frontier = self.frontier_ref();
                if !frontier.logits.is_empty() && frontier.logits.len() != vocab {
                    return false;
                }
                continuation::write_frontier(
                    frontier,
                    FRONTIER_METADATA_BYTES + vocab * 4,
                    offset,
                    out,
                )
                .is_ok()
            }
            parts::DRAFT_METADATA => {
                let Some(verifier) = self.verifier.as_ref() else {
                    return false;
                };
                let bytes =
                    continuation::encode_draft_metadata(&verifier.draft().component_state());
                copy_piece(&bytes, offset, out)
            }
            parts::DRAFT_FEATURES => {
                let (Some(verifier), Some(total)) = (self.verifier.as_ref(), self.features_bytes())
                else {
                    return false;
                };
                let pending = verifier.draft().pending_features();
                if pending.len() * 4 > total || end.is_none_or(|end| end > total) {
                    return false;
                }
                for (i, byte) in out.iter_mut().enumerate() {
                    let at = offset + i;
                    *byte = pending.get(at / 4).map_or(0, |value| value.to_le_bytes()[at % 4]);
                }
                true
            }
            _ => false,
        }
    }

    /// The host components a restore loads, checked by
    /// [`finish_restore`](Self::finish_restore).
    fn write_host(&mut self, part: u32, _layer: u32, offset: usize, bytes: &[u8]) -> bool {
        let Some(restore) = self.restore.as_mut() else {
            return false;
        };
        let buffer = match part {
            parts::FRONTIER => &mut restore.frontier,
            parts::DRAFT_METADATA => &mut restore.draft_metadata,
            parts::DRAFT_FEATURES => &mut restore.draft_features,
            _ => return false,
        };
        match offset.checked_add(bytes.len()).and_then(|end| buffer.get_mut(offset..end)) {
            Some(piece) => {
                piece.copy_from_slice(bytes);
                true
            }
            None => false,
        }
    }

    /// `Metadata`: the position, whether the logits are valid, the
    /// session's next token and the identity of the images the prefix
    /// consumed.
    fn metadata(&self) -> Result<Vec<u8>> {
        let mut metadata = Metadata {
            version: 1,
            position: self.position(),
            logits_valid: u32::from(self.logits_valid()),
            ..Metadata::default()
        };
        if let Some(next) = self.session.next_token() {
            metadata.has_next = 1;
            metadata.next = next;
        }
        if let Some(prompt) = self.session.vision_prompt() {
            let identity = prompt.identity_for_prefix(self.position);
            if !identity.is_empty() {
                if identity.len() != 32 {
                    return Err(Error::logic("invalid Qwen image identity"));
                }
                metadata.image_bytes = 32;
                metadata.image.copy_from_slice(identity);
            }
        }
        Ok(metadata.encode().to_vec())
    }

    /// The session is emptied and its first `position` K/V rows backed,
    /// once the streams finished its work (`BeginRestore`): the draft's
    /// rings load in the model stream's order.
    fn begin_restore(&mut self, position: u32, _counters: &[u32]) -> Result<()> {
        let core = Arc::clone(&self.core);
        let prepared = {
            let exec = core.exec();
            let draft = match &exec.draft {
                Some(draft) => draft.stream.synchronize().map_err(|e| e.to_string()),
                None => Ok(()),
            };
            draft.and_then(|()| exec.model.begin_component_restore(&mut self.session, position))
        };
        self.begin_component_restore();
        if let Err(error) = prepared {
            // The session may be half emptied: it resets before more work.
            self.restore = None;
            self.reset_pending = true;
            return Err(engine(error));
        }
        let features = self.features_bytes().unwrap_or(0);
        let vocab = core.config.vocab_size as usize;
        self.restore = Some(RestoreBuffers {
            frontier: vec![0; FRONTIER_METADATA_BYTES + vocab * 4],
            draft_metadata: vec![0; METADATA_BYTES],
            draft_features: vec![0; features],
        });
        Ok(())
    }

    /// `Validate`: the metadata, the frontier and the draft's state name the
    /// restored position, the images match the request's prompt, and the
    /// draft and the session take the restored state.
    fn finish_restore(&mut self, position: u32, metadata: &[u8]) -> bool {
        let Some(restore) = self.restore.take() else {
            return false;
        };
        if metadata.len() != METADATA_BYTES {
            return false;
        }
        let core = Arc::clone(&self.core);
        let metadata = Metadata::decode(metadata);
        let vocab = core.config.vocab_size;
        if metadata.version != 1
            || metadata.position != position
            || metadata.logits_valid > 1
            || metadata.has_next > 1
            || (metadata.has_next != 0 && metadata.next >= vocab)
            || (metadata.image_bytes != 0 && metadata.image_bytes != 32)
        {
            return false;
        }
        let Some(frontier) = continuation::decode_frontier(&restore.frontier, vocab) else {
            return false;
        };
        let mut draft = None;
        if core.dflash.is_some() {
            let (version, primed, draft_state) =
                continuation::decode_draft_metadata(&restore.draft_metadata);
            let width =
                self.verifier.as_ref().map_or(0, |verifier| verifier.draft().feature_width());
            if (version != 1 && version != 2)
                || primed > 1
                || draft_state.injected > metadata.position
                || draft_state.pending_rows > 8
                || draft_state.pending_rows != metadata.position - draft_state.injected
                || (!draft_state.primed && metadata.position != 0)
                || !draft_state.lookup.valid(metadata.position as usize)
            {
                return false;
            }
            let Some(bytes) =
                restore.draft_features.get(..draft_state.pending_rows as usize * width * 4)
            else {
                return false;
            };
            let pending: Vec<f32> =
                bytes.as_chunks::<4>().0.iter().map(|&b| f32::from_le_bytes(b)).collect();
            draft = Some((draft_state, pending));
        }
        // The image layout of the restored prefix: the attached prompt's,
        // whose identity must match a checkpoint that consumed images.
        let prompt = self.session.vision_prompt().cloned();
        let layout = match &prompt {
            Some(prompt) => {
                let identity = prompt.identity_for_prefix(metadata.position as usize);
                if metadata.image_bytes != 0 {
                    if identity.len() != 32 || identity != metadata.image {
                        return false;
                    }
                    Some(prompt.rope.clone())
                } else if identity.is_empty() {
                    // A text checkpoint before the request's first image:
                    // the suffix's embeddings and positions stay.
                    Some(prompt.rope.clone())
                } else {
                    None
                }
            }
            None if metadata.image_bytes != 0 => return false,
            None => None,
        };
        let finished = (|| -> std::result::Result<(), String> {
            let exec = core.exec();
            if let Some((draft_state, pending)) = draft {
                self.verifier
                    .as_mut()
                    .ok_or("Qwen state has no draft")?
                    .draft_mut()
                    .restore_component(draft_state, pending)?;
                // The target captures the draft's feature rows again, as a
                // verifier restore sets up (`RestoreSnapshot`).
                if let Some(dflash) = &core.dflash {
                    let taps = dflash.model.config.target_layer_ids.clone();
                    self.session.set_hidden_capture(&core.config, true, &taps)?;
                }
                if let Some(draft) = &exec.draft {
                    draft.stream.synchronize().map_err(|e| format!("Qwen draft restore: {e}"))?;
                }
            }
            exec.model.finish_component_restore(
                &mut self.session,
                (metadata.has_next != 0).then_some(metadata.next),
                layout.as_ref(),
            )
        })();
        if finished.is_err() {
            return false;
        }
        self.finish_component_restore(
            metadata.position as usize,
            metadata.logits_valid != 0,
            frontier,
        );
        true
    }

    /// `ReconcileComponentState`: a restored state without a frontier token
    /// gets a placeholder, which a partial prefill replaces from the suffix.
    fn rebind(&mut self) {
        if self.frontier.is_none() {
            self.set_frontier(0);
        }
    }

    /// `PreparePrefixReuse`: the draft's controller and copies start over
    /// and the speculative history is the reused prefix; a sampled frontier
    /// is selected from its distribution again, as the new request may
    /// sample otherwise or omit the published pending token.
    fn begin_request(&mut self, prefix: &[Token]) {
        if let Some(verifier) = self.verifier.as_mut() {
            verifier.begin_request();
            self.sequence.clear();
            self.sequence.extend_from_slice(prefix);
            if !self.resume_tokens.is_empty() && !self.frontier_logits.is_empty() {
                // A greedy draw from a vocabulary row cannot fail.
                if let Ok(token) = SamplerState::new(SamplingConfig::default(), &[])
                    .and_then(|mut greedy| greedy.sample(&self.frontier_logits))
                {
                    self.frontier = Some(token);
                }
            }
        }
        self.frontier_published = false;
        self.rollback_position = None;
    }

    /// `HasDecodeFrontier`: a frontier token with its logits.
    fn has_frontier(&self) -> bool {
        self.frontier.is_some() && (self.logits_valid() || !self.frontier_logits.is_empty())
    }

    /// `PrepareCancellation`: returns to the frontier before an unfinished
    /// verification; its tokens become pending again.
    fn prepare_cancellation(&mut self) -> Result<()> {
        let Some(rollback) = self.rollback_position else {
            return Ok(());
        };
        if self.rollback_tokens.is_empty()
            || self.rollback_tokens.len() > MAX_RESUME_TOKENS
            || self.rollback_logits.is_empty()
        {
            return Err(Error::logic("Qwen cancelled verification has no exact frontier"));
        }
        // Verification already saved the target state; its features are
        // still pending in the draft.
        let core = Arc::clone(&self.core);
        let exec = core.exec();
        let position = u32::try_from(rollback)
            .map_err(|_| Error::length("token position exceeds the GPU context length"))?;
        self.verifier()?.draft_mut().discard_pending(position).map_err(engine)?;
        exec.model.restore_state(&mut self.session).map_err(engine)?;
        self.position = rollback;
        self.logits_valid = false;
        self.sequence.resize(rollback, 0);
        self.frontier_logits = std::mem::take(&mut self.rollback_logits);
        let mut greedy = SamplerState::new(SamplingConfig::default(), &[])?;
        self.frontier = Some(greedy.sample(&self.frontier_logits)?);
        self.frontier_published = false;
        self.resume_tokens = std::mem::take(&mut self.rollback_tokens);
        self.rollback_position = None;
        Ok(())
    }

    fn allocated_bytes(&self) -> Option<usize> {
        Some(self.core.state_bytes)
    }

    fn state_account(&self) -> Option<Arc<StateAccount>> {
        self.session.state_account()
    }

    fn set_cancellation_check(&mut self, check: Option<CancellationCheck>) {
        self.cancel = check.clone();
        if self.in_pass.as_ref().is_none_or(|step| step.pass == 0) {
            self.session.set_cancellation_check(check);
        }
    }
}

impl QwenSequence {
    /// Bytes of the draft's features component, with a draft.
    fn features_bytes(&self) -> Option<usize> {
        let d = &self.core.dflash.as_ref()?.model.config;
        Some(8 * d.target_layer_ids.len() * d.hidden_size as usize * 4)
    }
}

/// Copies bytes `offset..offset + out.len()` of `bytes` into `out`.
fn copy_piece(bytes: &[u8], offset: usize, out: &mut [u8]) -> bool {
    match offset.checked_add(out.len()).and_then(|end| bytes.get(offset..end)) {
        Some(piece) => {
            out.copy_from_slice(piece);
            true
        }
        None => false,
    }
}

/// The step of a prefill pass as the contract's progress; a pass the
/// request's cancellation rolled back stands at the step's start again.
fn pass_progress(progress: Result<TextPrefillProgress>) -> Result<PassProgress> {
    Ok(match progress? {
        TextPrefillProgress::Paused => PassProgress::Paused,
        TextPrefillProgress::Boundary(index) => PassProgress::Boundary(index),
        TextPrefillProgress::Done(_) => PassProgress::Done,
        TextPrefillProgress::Interrupted => PassProgress::Interrupted,
    })
}

impl Core {
    pub(crate) fn exec(&self) -> MutexGuard<'_, Exec> {
        self.exec.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The target, draft and draft scratch of a speculative step.
    fn spec<'a>(&'a self, exec: &'a mut Exec) -> Result<SpecExec<'a>> {
        spec_parts(self.dflash.as_ref(), exec)
    }

    /// Two to eight sessions per batched step (`MaximumDecodeBatchWidth`);
    /// speculation reserves eight token rows per session.
    pub(crate) fn maximum_decode_batch_width(&self) -> usize {
        let rows_per_session = if self.dflash.is_some() { 8 } else { 1 };
        (self.max_context as usize / rows_per_session).clamp(1, 8)
    }

    /// A fresh state on the model: a session with the rollback pair, and the
    /// draft of a DFlash runner (`ContinuationAdapter::CreateSlot`).
    fn new_sequence(self: &Arc<Self>) -> Result<QwenSequence> {
        let mut exec = self.exec();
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
        let verifier = match &self.dflash {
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
                let copy_rows = dflash.copy_rows();
                let max_draft_tokens = if copy_rows > dflash.max_draft_tokens + 1 {
                    copy_rows - 1
                } else {
                    dflash.max_draft_tokens
                };
                Some(
                    Verifier::new(&ctx, dflash.config(), dflash.min_draft_tokens, max_draft_tokens)
                        .map_err(|e| {
                            Error::runtime(format!("Failed to create DFlash session: {e}"))
                        })?,
                )
            }
            None => None,
        };
        drop(exec);
        Ok(QwenSequence {
            core: Arc::clone(self),
            session,
            position: 0,
            frontier: None,
            frontier_logits: Vec::new(),
            frontier_published: false,
            resume_tokens: Vec::with_capacity(MAX_RESUME_TOKENS),
            reset_pending: false,
            verifier,
            sequence: Vec::new(),
            rollback_position: None,
            rollback_tokens: Vec::with_capacity(MAX_RESUME_TOKENS),
            rollback_logits: Vec::new(),
            stop_at_eos: true,
            paused: None,
            in_pass: None,
            logits_valid: false,
            frontier_row: Vec::new(),
            restore: None,
            cancel: None,
        })
    }

    fn reset_if_pending(&self, model: &Model, state: &mut QwenSequence) -> Result<()> {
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
        state: &mut QwenSequence,
        sampler: &mut SamplerState,
    ) -> Result<u32> {
        let frontier =
            state.frontier.ok_or_else(|| Error::logic("Qwen state has no next-token frontier"))?;
        // Without a verifier the frontier is the unmodified argmax, which a
        // greedy request may take when the grammar admits it.
        if sampler.config().can_use_unmodified_argmax()
            || (state.verifier.is_none() && sampler.can_select_argmax(frontier, false)?)
        {
            return Ok(frontier);
        }
        let cached =
            (!state.frontier_logits.is_empty()).then_some(state.frontier_logits.as_slice());
        model.sample(&mut state.session, cached, sampler).map_err(engine)
    }

    /// The log probabilities of `token` in the frontier logits
    /// (`CopyFrontierLogits`: the retained row, else the target's last) when
    /// the request asks for them.
    fn frontier_logprobs(
        model: &Model,
        state: &QwenSequence,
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

    /// `Prefill` of the host's step over `prompt[offset..offset + count]`,
    /// as one pass split into `groups` layer groups. The AR, DFlash prime
    /// (`PrimeSpeculative`: a fresh target and draft) and DFlash extension
    /// steps all run their target prompt as a [`PromptPass`]. The step pins
    /// the recurrent state after its resets (C++ pins before them and pins
    /// again in `AfterReset`), so the request's cancellation may stop it
    /// between layers: it then rolls back to its entry
    /// ([`TextPrefillProgress::Interrupted`]). A pending token the previous
    /// request published runs alone, unpinned: decode arithmetic that no
    /// cancellation stops (`ResumeGeneratedToken`), a step of its own
    /// ([`QwenEngine::step_end`]).
    fn start_prefill(
        &self,
        state: &mut QwenSequence,
        prompt: &[Token],
        offset: usize,
        count: usize,
        groups: usize,
    ) -> Result<TextPrefillProgress> {
        state.check_running()?;
        if offset != state.position {
            return Err(Error::logic("Qwen prefill offset does not match retained state"));
        }
        if offset >= prompt.len() {
            return Err(Error::logic("Qwen prefill has no remaining input"));
        }
        if count == 0 {
            return Err(Error::logic("Qwen prefill requires a nonzero token budget"));
        }
        let end = offset + count;
        let decode_ready = end == prompt.len();
        // Before the resume path, which clears a mismatched pending token.
        let entry = PrefillEntry::new(state)?;
        if offset != 0
            && self.resume_generated_token(state, prompt[offset], offset + 1 == prompt.len())?
        {
            if count != 1 {
                return Err(Error::logic("Qwen step replaying a published token takes it alone"));
            }
            return Ok(TextPrefillProgress::Done(TextPrefillStep {
                consumed_tokens: 1,
                decode_ready,
            }));
        }
        let layers = yield_layers(self.config.num_layers, groups);
        self.start_pass(state, &prompt[offset..end], offset, decode_ready, layers, entry)
    }

    /// `PrefillPass`: one prompt pass over `tokens` from `offset`, stopping
    /// before the given `layers`, after the step's entry was taken. With
    /// `decode_ready` it completes the next-token frontier at its end, logits
    /// included, as a pass ending the model prompt does.
    fn start_pass(
        &self,
        state: &mut QwenSequence,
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
        let mut exec = self.exec();
        let begun = if state.verifier.is_some() {
            if offset != 0 && (state.frontier.is_none() || state.sequence.len() != state.position) {
                return Err(Error::logic(
                    "Qwen speculative sequence does not match retained position",
                ));
            }
            let mut spec = self.spec(&mut exec)?;
            let QwenSequence { verifier, session, .. } = &mut *state;
            let verifier = verifier
                .as_mut()
                .ok_or_else(|| Error::logic("Qwen state has no speculative verifier"))?;
            let end = if offset == 0 {
                verifier.begin_prime(&mut spec, session, consumed).map_err(engine)?;
                PassEnd::Prime { decode_ready }
            } else {
                verifier.begin_extend(&mut spec, session, consumed, start).map_err(engine)?;
                PassEnd::Extend { position: start, decode_ready }
            };
            spec.model.pin_prefill(session, start).map_err(engine)?;
            spec.model
                .begin_prompt_yielding(session, tokens, start, decode_ready, layers)
                .map(|pass| (pass, end))
        } else {
            self.reset_if_pending(&exec.model, state)?;
            exec.model.pin_prefill(&mut state.session, start).map_err(engine)?;
            let end = PassEnd::Autoregressive { offset, consumed, decode_ready };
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

    /// `PrefillThrough`: starts a step that ends a pass at each of
    /// `boundaries` and stops there for the cache's capture. Its layer
    /// groups take about equal time over all passes: a short pass costs more
    /// per row than a long one, which shares its weight reads and may take
    /// the FP16 route, and DFlash2 then injects the pass's rows into its
    /// draft, about 0.12 ms per row, before the next pass can yield. A step
    /// that would replay a published token takes no boundary
    /// ([`QwenEngine::step_end`]).
    fn begin_in_pass(
        &self,
        state: &mut QwenSequence,
        prompt: &[Token],
        offset: usize,
        end: usize,
        boundaries: &[u32],
        layer_groups: usize,
    ) -> Result<TextPrefillProgress> {
        state.check_running()?;
        if offset != state.position
            || boundaries.len() > MAX_IN_PASS_CHECKPOINTS
            || boundaries.first().is_none_or(|&first| first as usize <= offset)
            || boundaries.last().is_none_or(|&last| last as usize >= end)
            || boundaries.windows(2).any(|pair| pair[0] >= pair[1])
        {
            return Err(Error::logic("invalid Qwen in-pass checkpoint request"));
        }
        if offset != 0 && state.resume_tokens.first() == Some(&prompt[offset]) {
            return Err(Error::logic("invalid Qwen in-pass checkpoint request"));
        }
        let start = offset;
        let mut ends: Vec<usize> = boundaries.iter().map(|&b| b as usize).collect();
        ends.push(end);
        let speculative = state.verifier.is_some();
        let times: Vec<PrefillPassTime> = {
            let exec = self.exec();
            let mut first = start;
            ends.iter()
                .map(|&end| {
                    let rows = end - first;
                    first = end;
                    if rows == 0 {
                        return PrefillPassTime::default();
                    }
                    PrefillPassTime {
                        layers: exec.model.prefill_pass_cost(rows),
                        end: if speculative { 0.12 * rows as f64 } else { 0.0 },
                    }
                })
                .collect()
        };
        let yields = prefill_yield_layers(&times, self.config.num_layers, layer_groups);
        state.in_pass = Some(InPassStep {
            tokens: prompt[start..end].to_vec(),
            offset: start,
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
    /// keeps them. The passes after a boundary run without the request's
    /// cancellation check: the C++ step kept the passes before a cancelled
    /// one, which the host's steps cannot report.
    // Missing contract item: a prefill step that ends early, at the start of
    // a cancelled pass after a boundary (`TextPrefillStep` with fewer
    // consumed tokens than the step's).
    fn start_in_pass(&self, state: &mut QwenSequence) -> Result<TextPrefillProgress> {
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
                state.end_in_pass();
                return Err(error);
            }
        };
        if pass == 0 && offset != 0 {
            state.resume_tokens.clear();
        }
        if pass > 0 {
            state.session.set_cancellation_check(None);
        }
        let progress = self.start_pass(state, &tokens, start, decode_ready, layers, entry);
        self.in_pass_progress(state, progress)
    }

    /// Where the state's in-pass step stands after its current pass's
    /// `progress`; other steps pass it through. A pass short of the step's
    /// end exposes its boundary, the last one ends the step. A cancelled
    /// first pass rolls the step back; the later ones are not cancelled
    /// ([`Self::start_in_pass`]).
    fn in_pass_progress(
        &self,
        state: &mut QwenSequence,
        progress: Result<TextPrefillProgress>,
    ) -> Result<TextPrefillProgress> {
        if state.in_pass.is_none() {
            return progress;
        }
        let progress = match progress {
            Ok(TextPrefillProgress::Paused) => return Ok(TextPrefillProgress::Paused),
            Ok(progress) => progress,
            Err(error) => {
                state.end_in_pass();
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
                state.end_in_pass();
                Ok(TextPrefillProgress::Done(TextPrefillStep { consumed_tokens, decode_ready }))
            }
            TextPrefillProgress::Interrupted if pass > 0 => {
                state.end_in_pass();
                Err(Error::logic("Qwen in-pass step was cancelled after a boundary"))
            }
            TextPrefillProgress::Interrupted => {
                state.end_in_pass();
                Ok(TextPrefillProgress::Interrupted)
            }
            TextPrefillProgress::Paused | TextPrefillProgress::Boundary(_) => {
                state.end_in_pass();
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
        state: &mut QwenSequence,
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
    /// state of position 0.
    fn rollback_prefill(
        exec: &mut Exec,
        state: &mut QwenSequence,
        entry: &PrefillEntry,
    ) -> Result<TextPrefillProgress> {
        let position = exec.model.rollback_prefill(&mut state.session).map_err(engine)?;
        if position as usize != entry.position || state.position != entry.position {
            return Err(Error::logic("Qwen prefill rollback does not match its entry"));
        }
        state.resume_tokens.clear();
        state.resume_tokens.extend_from_slice(&entry.pending[..entry.pending_len]);
        Ok(TextPrefillProgress::Interrupted)
    }

    /// The host side of a prefill step whose pass over `tokens` ended with
    /// `frontier`: the draft's catch-up and the new frontier.
    fn finish_pass(
        &self,
        exec: &mut Exec,
        state: &mut QwenSequence,
        tokens: &[u32],
        end: PassEnd,
        frontier: Option<u32>,
    ) -> Result<TextPrefillStep> {
        Ok(match end {
            PassEnd::Autoregressive { offset, consumed, decode_ready } => {
                state.position = offset + consumed;
                state.logits_valid = decode_ready;
                if decode_ready {
                    state.set_frontier(
                        frontier.ok_or_else(|| Error::runtime("prefill returned no token"))?,
                    );
                }
                TextPrefillStep { consumed_tokens: consumed, decode_ready }
            }
            PassEnd::Prime { decode_ready } => {
                let mut spec = self.spec(exec)?;
                state.verifier()?.finish_prime(&mut spec, tokens.len()).map_err(engine)?;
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
                TextPrefillStep { consumed_tokens: tokens.len(), decode_ready }
            }
            PassEnd::Extend { position, decode_ready } => {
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
                TextPrefillStep { consumed_tokens: tokens.len(), decode_ready }
            }
        })
    }

    /// Continues a paused pass, or after the cache captured an in-pass
    /// boundary, starts the next pass. Every transfer reading the boundary
    /// has settled by then (the serving pool drains the captures before the
    /// step goes on), because the next pass overwrites the recurrent state
    /// in place.
    fn resume_prefill(&self, state: &mut QwenSequence) -> Result<TextPrefillProgress> {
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
        self.start_in_pass(state)
    }

    /// `AppendSpeculativeSelection`: publishes `token` with its log
    /// probabilities unless it stops.
    fn append_selection(
        &self,
        state: &mut QwenSequence,
        token: u32,
        sampler: &mut SamplerState,
        emitted: &mut Emitted,
        logprobs: Option<TokenLogprobs>,
    ) -> Result<bool> {
        if state.stop_at_eos && self.stops.contains(token) {
            emitted.push(token, logprobs);
            emitted.stop = true;
            return Ok(false);
        }
        emitted.push(token, logprobs);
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
        state: &mut QwenSequence,
        max_tokens: usize,
        sampler: &mut SamplerState,
        emitted: &mut Emitted,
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
            if !self.append_selection(state, frontier, sampler, emitted, logprobs)? {
                return Ok(false);
            }
            state.frontier_published = true;
        }
        Ok(emitted.published() < max_tokens)
    }

    /// `FinishSpeculativeDecode`: publishes the verified tokens up to a stop
    /// token and keeps the correction as the next frontier.
    fn finish_speculative_decode(
        &self,
        state: &mut QwenSequence,
        verification: StepResult,
        sampler: &mut SamplerState,
        emitted: &mut Emitted,
    ) -> Result<()> {
        let round = &mut emitted.round;
        round.verified = u32::from(verification.draft_count > 0);
        round.drafted = verification.draft_count as u32;
        round.accepted = verification.accepted_count as u32;
        round.lookup = verification.lookup_tokens as u32;
        round.lookup_accepted = verification.lookup_accepted_tokens as u32;
        let mut logprobs = verification.logprobs.into_iter();
        for &token in &verification.emitted {
            // Each prediction consumes one input, including a terminal
            // prediction; the stop token stays the unpublished frontier.
            state.position += 1;
            if !self.append_selection(state, token, sampler, emitted, logprobs.next())? {
                break;
            }
            state.rollback_tokens.push(token);
        }
        state.frontier = Some(verification.next_token);
        state.frontier_logits = verification.next_token_logits;
        state.frontier_published = !emitted.stop;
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
        state: &mut QwenSequence,
        max_tokens: usize,
        sampler: &mut SamplerState,
    ) -> Result<Round> {
        state.check_running()?;
        let mut emitted = Emitted::default();
        let mut working = sampler.clone();
        state.logits_valid = false;
        let mut exec = self.exec();
        if self.prepare_speculative_decode(
            &mut exec.model,
            state,
            max_tokens,
            &mut working,
            &mut emitted,
        )? {
            // At the end of the context the step has no draft and its decode
            // fails as C++ `ForwardToken` does; below it, drafts fit.
            if state.position >= self.max_context as usize {
                return Err(Error::length(TOKEN_BEYOND_CONTEXT));
            }
            let remaining = max_tokens - emitted.published();
            let verification = {
                let mut spec = self.spec(&mut exec)?;
                let mut request =
                    state.verification_request(remaining, &mut working, self.stops)?;
                Verifier::verify_step(&mut spec, &mut request).map_err(engine)?
            };
            self.finish_speculative_decode(state, verification, &mut working, &mut emitted)?;
        }
        sampler.set_rng_state(working.rng_state());
        Ok(emitted.finish())
    }

    /// `ResumeGeneratedToken`: a token the previous request published but
    /// did not feed runs with decode arithmetic before the new suffix.
    fn resume_generated_token(
        &self,
        state: &mut QwenSequence,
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
        let mut exec = self.exec();
        let position = u32::try_from(state.position)
            .map_err(|_| Error::length("token position exceeds the GPU context length"))?;
        let frontier = if state.verifier.is_some() {
            let mut spec = self.spec(&mut exec)?;
            let QwenSequence { verifier, session, .. } = &mut *state;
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

    /// `SelectNext`: the frontier's token under the request's sampler, kept
    /// apart from the argmax frontier as the pending token, so a sampled
    /// cancellation and a prompt snapshot restore do not replace it.
    fn select_next(&self, state: &mut QwenSequence, sampler: &mut SamplerState) -> Result<Emitted> {
        state.check_running()?;
        let (token, logprobs) = {
            let model = &mut self.exec().model;
            let token = Self::select_frontier(model, state, sampler)?;
            (token, Self::frontier_logprobs(model, state, token, sampler)?)
        };
        let mut emitted = Emitted::default();
        emitted.push(token, logprobs);
        if state.stop_at_eos && self.stops.contains(token) {
            emitted.stop = true;
            return Ok(emitted);
        }
        state.set_pending_token(Some(token));
        Ok(emitted)
    }

    /// `Advance` of an autoregressive state: the token runs with decode
    /// arithmetic and its argmax becomes the frontier.
    fn advance(&self, state: &mut QwenSequence, token: u32) -> Result<()> {
        state.check_running()?;
        if state.verifier.is_some() {
            return Err(Error::logic("Qwen DFlash decoding requires a multi-token decode step"));
        }
        if state.frontier.is_none() {
            return Err(Error::logic("Qwen decode state has no retained frontier"));
        }
        if state.position >= self.max_context as usize {
            return Err(Error::length(TOKEN_BEYOND_CONTEXT));
        }
        let position =
            u32::try_from(state.position).map_err(|_| Error::length(TOKEN_BEYOND_CONTEXT))?;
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

    /// `AdvanceBatch` of two to eight autoregressive states: their tokens in
    /// one forward, which fails whole, while an adapted row whose logits are
    /// not finite fails and invalidates only its state (`ReportNonfiniteLora`
    /// of its item).
    fn advance_batch(&self, advances: &mut [(&mut QwenSequence, u32)]) -> Result<Vec<Result<()>>> {
        for (state, _) in advances.iter() {
            state.check_running()?;
        }
        if self.dflash.is_some() {
            return Err(Error::logic("Qwen DFlash sessions do not support batch advance"));
        }
        if advances.len() < 2 || advances.len() > 8 {
            return Err(Error::invalid("Qwen batched decode requires two to eight sessions"));
        }
        let mut items = Vec::with_capacity(advances.len());
        for (state, token) in advances.iter_mut() {
            if state.frontier.is_none() {
                return Err(Error::logic("Qwen batched state has no retained frontier"));
            }
            if state.position >= self.max_context as usize {
                return Err(Error::length("token position exceeds a batched Qwen session context"));
            }
            let position = u32::try_from(state.position).map_err(|_| {
                Error::length("token position exceeds a batched Qwen session context")
            })?;
            items.push((&mut state.session, *token, position));
        }
        let frontiers = self.exec().model.forward_token_batch(&mut items).map_err(engine)?;
        drop(items);
        if frontiers.len() != advances.len() {
            return Err(Error::runtime("Qwen batched decode returned an invalid frontier count"));
        }
        Ok(advances
            .iter_mut()
            .zip(frontiers)
            .map(|((state, _), frontier)| {
                if frontier == NONFINITE_ROW {
                    state.invalidate();
                    return Err(Error::runtime(NONFINITE_LOGITS));
                }
                state.position += 1;
                state.logits_valid = true;
                state.set_frontier(frontier);
                Ok(())
            })
            .collect())
    }

    /// An autoregressive round (`DecodeStep`: `SelectNext`, then `Advance`):
    /// the selected token runs unless it stops.
    fn plain_round(&self, state: &mut QwenSequence, sampler: &mut SamplerState) -> Result<Round> {
        let emitted = self.select_next(state, sampler)?;
        if !emitted.stop {
            self.advance(state, emitted.round.tokens[0])?;
        }
        Ok(emitted.finish())
    }

    /// Autoregressive rounds of several states: each selects, then the
    /// tokens that do not stop run in one forward, as the scheduler's
    /// selections and `AdvanceBatch` did.
    fn plain_rounds(&self, lanes: &mut [RoundLane<'_, QwenSequence>]) -> Vec<Result<Round>> {
        let mut rounds: Vec<Option<Result<Round>>> = (0..lanes.len()).map(|_| None).collect();
        let mut selected: Vec<Option<Emitted>> = (0..lanes.len()).map(|_| None).collect();
        for (i, lane) in lanes.iter_mut().enumerate() {
            match self.select_next(lane.state, lane.sampler) {
                Ok(emitted) if emitted.stop => rounds[i] = Some(Ok(emitted.finish())),
                Ok(emitted) => selected[i] = Some(emitted),
                Err(error) => rounds[i] = Some(Err(error)),
            }
        }
        let advancing: Vec<usize> = (0..lanes.len()).filter(|&i| selected[i].is_some()).collect();
        let results: Result<Vec<Result<()>>> = match advancing.as_slice() {
            [] => Ok(Vec::new()),
            &[i] => {
                let token = selected[i].as_ref().map_or(0, |e| e.round.tokens[0]);
                Ok(vec![self.advance(lanes[i].state, token)])
            }
            _ => {
                let mut advances: Vec<(&mut QwenSequence, u32)> = lanes
                    .iter_mut()
                    .zip(&selected)
                    .filter_map(|(lane, emitted)| {
                        emitted.as_ref().map(|e| (&mut *lane.state, e.round.tokens[0]))
                    })
                    .collect();
                self.advance_batch(&mut advances)
            }
        };
        for (k, i) in advancing.into_iter().enumerate() {
            let emitted = selected[i].take();
            let result = match &results {
                Ok(lanes) => lanes.get(k).cloned().unwrap_or_else(|| {
                    Err(Error::runtime("Qwen batched decode returned an invalid frontier count"))
                }),
                Err(error) => Err(error.clone()),
            };
            rounds[i] = Some(result.and_then(|()| {
                emitted.map(Emitted::finish).ok_or_else(|| Error::logic("Qwen lost a selection"))
            }));
        }
        rounds
            .into_iter()
            .map(|round| round.unwrap_or_else(|| Err(Error::logic("Qwen lost a round"))))
            .collect()
    }

    /// Verification steps of two to eight speculative states in shared
    /// passes (`DecodeBatch`); a failure fails every lane, as the batch's
    /// outer error did, except nonfinite adapted logits, which fail and
    /// invalidate only their own lane (`ReportNonfiniteLora` of its item).
    fn speculative_rounds(&self, lanes: &mut [RoundLane<'_, QwenSequence>]) -> Vec<Result<Round>> {
        match self.speculative_batch(lanes) {
            Ok(rounds) => rounds,
            Err(error) => lanes.iter().map(|_| Err(error.clone())).collect(),
        }
    }

    fn speculative_batch(
        &self,
        lanes: &mut [RoundLane<'_, QwenSequence>],
    ) -> Result<Vec<Result<Round>>> {
        for lane in lanes.iter() {
            lane.state.check_running()?;
        }
        let mut emitted: Vec<Emitted> = lanes.iter().map(|_| Emitted::default()).collect();
        let mut samplers: Vec<SamplerState> =
            lanes.iter().map(|lane| lane.sampler.clone()).collect();
        let mut ready = vec![false; lanes.len()];
        for lane in lanes.iter_mut() {
            lane.state.logits_valid = false;
        }
        let mut exec = self.exec();
        for (index, lane) in lanes.iter_mut().enumerate() {
            ready[index] = self.prepare_speculative_decode(
                &mut exec.model,
                lane.state,
                lane.budget as usize,
                &mut samplers[index],
                &mut emitted[index],
            )?;
        }
        // A single step verifies like `decode_step`; several fail in the
        // batched verification at the end of a context.
        let verifying = ready.iter().filter(|&&r| r).count();
        if lanes
            .iter()
            .zip(&ready)
            .any(|(lane, &r)| r && lane.state.position >= self.max_context as usize)
        {
            return Err(Error::length(if verifying == 1 {
                TOKEN_BEYOND_CONTEXT
            } else {
                VERIFICATION_BEYOND_CONTEXT
            }));
        }
        let verified = {
            let mut requests = Vec::with_capacity(lanes.len());
            for (((lane, sampler), emitted), &ready) in
                lanes.iter_mut().zip(samplers.iter_mut()).zip(&emitted).zip(&ready)
            {
                if ready {
                    requests.push(lane.state.verification_request(
                        lane.budget as usize - emitted.published(),
                        sampler,
                        self.stops,
                    )?);
                }
            }
            let mut spec = self.spec(&mut exec)?;
            Verifier::verify_batch(&mut spec, &mut requests).map_err(engine)?
        };
        let mut verified = verified.into_iter();
        let mut failures: Vec<Option<Error>> = lanes.iter().map(|_| None).collect();
        for (index, lane) in lanes.iter_mut().enumerate() {
            if !ready[index] {
                continue;
            }
            let verification = verified.next().ok_or_else(|| {
                Error::runtime("target returned an incomplete verification batch")
            })?;
            match verification {
                Ok(verification) => self.finish_speculative_decode(
                    lane.state,
                    verification,
                    &mut samplers[index],
                    &mut emitted[index],
                )?,
                Err(failure) => {
                    lane.state.invalidate();
                    failures[index] = Some(engine(failure));
                }
            }
        }
        for ((lane, sampler), failure) in lanes.iter_mut().zip(&samplers).zip(&failures) {
            if failure.is_some() {
                continue;
            }
            lane.sampler.set_rng_state(sampler.rng_state());
        }
        Ok(emitted
            .into_iter()
            .zip(failures)
            .map(|(emitted, failure)| match failure {
                Some(failure) => Err(failure),
                None => Ok(emitted.finish()),
            })
            .collect())
    }
}

/// The engine: the target with its DFlash2 draft, the vision sidecar, the
/// tokenizer and the prompt format.
pub struct QwenEngine {
    core: Arc<Core>,
    images: Option<QwenImages>,
    tokenizer: QwenTokens,
    prompt: QwenPromptFormat,
    info: EngineInfo,
    inventory: Inventory,
    /// The component cache's identity before the inventory's layout: the
    /// artifacts' compatibility identity with a disk cache, else this
    /// process's.
    component_identity: Vec<u8>,
    /// Tells a lost GPU context from an ordinary failure.
    device_probe: DeviceProbe,
}

impl QwenEngine {
    /// The engine over a loaded model and draft. `state_abi` is the
    /// descriptor's (`QwenStateAbi` with its component suffix) and
    /// `max_draft_tokens` the configured `--draft-tokens` the identity
    /// records.
    pub(crate) fn new(
        core: Core,
        tokenizer: gufo_core::qwen_tokenizer::QwenTokenizer,
        state_abi: String,
        component_identity: Vec<u8>,
        max_draft_tokens: u32,
    ) -> Result<Self> {
        let inventory = continuation::inventory(
            &core.config,
            core.max_context,
            core.dflash.as_ref(),
            max_draft_tokens,
        )
        .map_err(Error::invalid)?;
        let info = EngineInfo {
            model_id: core.config.model_name.clone(),
            state_abi,
            max_context: core.max_context,
            logit_width: core.config.vocab_size as usize,
            // Each session owns its caches and recurrent state, and a stopped
            // pass parks the scratch rows it carries, so the decode steps
            // between groups, batched ones included, share no buffer with it
            // (`TextSchedulingProfile` of the C++ runner).
            step_tokens: core.max_prompt_batch,
            pass_tokens: core.max_prompt_batch,
            // The cache plans its checkpoints at the ends of the passes.
            chunk_rows: core.max_prompt_batch,
            tail_rows: 0,
            max_layer_groups: MAX_PREFILL_LAYER_GROUPS,
            max_batch: core.maximum_decode_batch_width(),
            incremental_text_is_exact: true,
            lookahead_rows: 0,
            in_pass_checkpoints: InPassCheckpoints::Views { max: MAX_IN_PASS_CHECKPOINTS },
            whole_images: false,
            // A speculative round leaves its correction pending; without a
            // drafter every selection is advanced, the final one included
            // (`final_token_advance_required = !speculative_enabled`).
            pending_tokens: core.dflash.is_some(),
            decode_in_rounds: true,
            // A cancelled step keeps every completed one and rolls back to
            // its start (`PrefillScope::Rollback`).
            retains_cancelled_prefill: true,
            prefill_rollback: true,
            prefill_alignment: 0,
            max_yield_decode_width: 0,
            preview_first_token: true,
            // Snapshot buffers are device allocations, but on a unified-memory
            // APU they come from the same RAM as host allocations, and HIP's
            // free figure does not see host pressure: they are capped by both.
            snapshots_in_device_heap: true,
            // Gufo's fixed 2 GiB: with the host's 512 MiB the 27B's first
            // requests after load grow the backing inside their queue time
            // (serving against Gufo 0.36.0: time to first token +1.1 to
            // +1.7 %, four concurrent requests +1.2 to +2.0 % per token; with
            // 2 GiB -0.4 to +0.9 % and +0.5 to +1.8 %), for 1.5 GiB more RAM
            // held when idle.
            ram_cache_warm_bytes: Some(2 << 30),
            // Gufo's 1 GiB: four concurrent requests capture more than
            // 512 MiB between prefills, so with the host's 512 MiB their
            // captures grow the backing on their own threads (serving
            // against Gufo 0.36.0, paired rounds: four concurrent requests
            // +1.1 % per token).
            ram_cache_short_grow_ahead_bytes: Some(1 << 30),
            transfers_per_session: false,
            calls_end_settled: false,
        };
        // One tokenizer for the token table and the prompt format.
        let tokenizer = Arc::new(tokenizer);
        // Gufo's own Qwen runner moves a prompt's images with a realigned
        // answer (`QwenImageContext::Realigned`, Gufo #1610).
        let prompt = QwenPromptFormat::new(
            Arc::clone(&tokenizer),
            gufo_qwen::chat_template::Dialect::Qwen38,
            core.vision.clone(),
            core.max_context,
        )
        .realigning_images();
        Ok(Self {
            device_probe: DeviceProbe::new().map_err(|e| engine(format!("device probe: {e}")))?,
            images: core.vision.is_some().then_some(QwenImages),
            tokenizer: QwenTokens::new(tokenizer),
            prompt,
            info,
            inventory,
            component_identity,
            core: Arc::new(core),
        })
    }

    /// The vision encoder, when the model serves images.
    pub fn vision_encoder(&self) -> Option<&Encoder> {
        self.core.vision.as_deref()
    }

    /// The target model's configuration.
    pub fn config(&self) -> &ModelConfig {
        &self.core.config
    }

    /// Whether the engine decodes with the DFlash2 draft.
    pub fn drafts(&self) -> bool {
        self.core.dflash.is_some()
    }
}

impl Engine for QwenEngine {
    type State = QwenSequence;
    type Images = QwenImages;

    // `IsValid`: `guarding || (!restoring && !failed && !reset_failure_)`
    // (qwen/continuation_adapter.cpp).
    const GUARD_READS_AFTER_FAILURE: bool = true;

    fn info(&self) -> &EngineInfo {
        &self.info
    }

    /// The weights are not claimed (`ResourceClaim` leaves them out); a
    /// state is the declared K/V, both recurrent buffers, the logits, the
    /// tapped rows and the draft's rings, with the draft table and a wide
    /// copy's replay ring as scratch.
    fn resources(&self) -> EngineResources {
        let config = &self.core.config;
        EngineResources {
            resident_bytes: 0,
            state_bytes: self.core.state_bytes,
            scratch_bytes: Some(self.core.dflash.as_ref().map_or(0, |d| d.scratch_bytes(config))),
            demand_mapped_bytes: Some(self.core.demand_mapped_bytes),
            deferred_scratch_bytes: 0,
        }
    }

    fn tokenizer(&self) -> &dyn Tokenizer {
        &self.tokenizer
    }

    fn prompt_format(&self) -> &dyn PromptFormat<QwenPrompt> {
        &self.prompt
    }

    fn inventory(&self) -> &Inventory {
        &self.inventory
    }

    fn cache_identity(&self) -> Vec<u8> {
        self.component_identity.clone()
    }

    fn new_state(&self) -> Result<QwenSequence> {
        self.core.new_sequence()
    }

    /// `SetPromptContext`: a pending reset runs, then the request's image
    /// prompt and the encoder go to the session.
    fn set_prompt(&self, state: &mut QwenSequence, prompt: Option<&Arc<QwenPrompt>>) -> Result<()> {
        let core = &self.core;
        let exec = core.exec();
        core.reset_if_pending(&exec.model, state)?;
        exec.model
            .configure_vision(
                &mut state.session,
                prompt.map(|p| Arc::clone(&p.0.prompt)),
                core.vision.clone(),
            )
            .map_err(Error::invalid)
    }

    /// One prefill step: a pass split into layer groups, or with in-pass
    /// boundaries consecutive passes ending at each.
    fn begin_pass(
        &self,
        state: &mut QwenSequence,
        input: PassInput<'_, std::convert::Infallible>,
        layer_groups: usize,
    ) -> Result<PassProgress> {
        let offset = state.position;
        let end = offset + input.tokens.len();
        if input.prompt.get(offset..end) != Some(input.tokens) {
            return Err(Error::logic("Qwen pass tokens are not the prompt's"));
        }
        let progress = if input.boundaries.is_empty() {
            self.core.start_prefill(state, input.prompt, offset, input.tokens.len(), layer_groups)
        } else {
            self.core.begin_in_pass(
                state,
                input.prompt,
                offset,
                end,
                input.boundaries,
                layer_groups,
            )
        };
        pass_progress(progress)
    }

    fn resume_pass(&self, state: &mut QwenSequence) -> Result<PassProgress> {
        pass_progress(self.core.resume_prefill(state))
    }

    /// A token the previous request published but did not feed is a step
    /// of its own (`ResumeGeneratedToken`); other steps take the budget up
    /// to the model's prompt batch.
    fn step_end(
        &self,
        state: &QwenSequence,
        prompt: &[Token],
        offset: usize,
        budget: usize,
    ) -> usize {
        let rest = prompt.len().saturating_sub(offset);
        if budget != 0
            && offset != 0
            && rest != 0
            && state.resume_tokens.first() == Some(&prompt[offset])
        {
            return offset + 1;
        }
        offset + budget.min(self.core.max_prompt_batch).min(rest)
    }

    /// A boundary joins the step only when at most one prefill unit follows
    /// it, which would otherwise run as a step of its own, unsplit beside
    /// decoders; a boundary with more after it still ends the step, where
    /// the scheduler admits prompts that arrived meanwhile. Nor does a step
    /// of one unit or less take one: the scheduler runs it unsplit, so
    /// joining the passes would only make decoders wait for both, and a step
    /// replaying a published token is one token long. The step ends a pass
    /// at the boundary and the capture reads the live state there, so it
    /// needs no checkpoint memory of its own (`PrefillCheckpointBytes`).
    fn boundary_bytes(
        &self,
        state: &QwenSequence,
        offset: u32,
        end: u32,
        boundary: u32,
    ) -> Option<usize> {
        let (offset, end, boundary) = (offset as usize, end as usize, boundary as usize);
        (offset == state.position
            && boundary > offset
            && boundary < end
            && end - boundary <= PREFILL_UNIT_TOKENS
            && end - offset > PREFILL_UNIT_TOKENS)
            .then_some(0)
    }

    /// The tokens of single-token steps, which the engine's preview
    /// selected (`Advance`, `AdvanceBatch`); a drafting round runs its own.
    fn decode(&self, lanes: &mut [DecodeLane<'_, QwenSequence>]) -> Vec<Result<()>> {
        if let [lane] = lanes {
            return vec![self.core.advance(lane.state, lane.token)];
        }
        let mut advances: Vec<(&mut QwenSequence, u32)> =
            lanes.iter_mut().map(|lane| (&mut *lane.state, lane.token)).collect();
        // `AdvanceBatch` runs the lanes in one forward, which fails whole;
        // an adapted lane with nonfinite logits fails alone.
        match self.core.advance_batch(&mut advances) {
            Ok(results) => results,
            Err(error) => advances.iter().map(|_| Err(error.clone())).collect(),
        }
    }

    fn speculation(&self) -> Option<&dyn Speculation<QwenSequence>> {
        Some(self)
    }

    fn images(&self) -> Option<&QwenImages> {
        self.images.as_ref()
    }

    fn with_stream<T>(&self, f: impl FnOnce(&Stream) -> T) -> T {
        f(self.core.exec().model.stream())
    }

    /// The model's stream and the DFlash2 draft's, whose ring writes the
    /// host fences per state as the C++ adapter's capture fences.
    fn with_streams<T>(&self, f: impl FnOnce(&Stream, &[&Stream]) -> T) -> T {
        let exec = self.core.exec();
        match &exec.draft {
            Some(draft) => f(exec.model.stream(), &[&draft.stream]),
            None => f(exec.model.stream(), &[]),
        }
    }

    fn try_with_stream<T>(&self, f: impl FnOnce(&Stream) -> T) -> Option<T> {
        match self.core.exec.try_lock() {
            Ok(exec) => Some(f(exec.model.stream())),
            Err(TryLockError::Poisoned(poisoned)) => {
                Some(f(PoisonError::into_inner(poisoned).model.stream()))
            }
            Err(TryLockError::WouldBlock) => None,
        }
    }

    fn poll_device(&self) -> text::DeviceStatus {
        match self.device_probe.poll() {
            DeviceProbeStatus::Usable => text::DeviceStatus::Usable,
            DeviceProbeStatus::Pending => text::DeviceStatus::Pending,
            DeviceProbeStatus::Lost => text::DeviceStatus::Lost,
        }
    }

    fn text_lora(&self) -> Option<&dyn EngineLora<QwenSequence>> {
        Some(self)
    }
}

/// LoRA adapters and control vectors on the target (`TextLoraCapability`
/// of `QwenTextRunner`, Gufo #1536, #1978); the DFlash2 draft stays stock
/// and the adapted target verifies its blocks. Registrations upload under
/// the model's lock, so each upload's memory check sees the factors
/// uploaded before it.
impl EngineLora<QwenSequence> for QwenEngine {
    fn register(&self, path: &str) -> Result<TextLoraRegistration> {
        let mut exec = self.core.exec();
        let model = &mut exec.model;
        // The rank scratch of small-row updates exists once a LoRA does.
        model.ensure_lora_scratch().map_err(engine)?;
        crate::lora::register_lora(&model.weights().lora, model.lora_model(), model.stream(), path)
    }

    fn register_steering(&self, path: &str, kind: TextAdapterKind) -> Result<TextLoraRegistration> {
        let exec = self.core.exec();
        let model = &exec.model;
        crate::lora::register_steering(
            &model.weights().lora,
            model.lora_model(),
            model.stream(),
            model.config(),
            path,
            kind,
        )
    }

    fn install(
        &self,
        state: &mut QwenSequence,
        selection: Option<Arc<TextLoraSelection>>,
    ) -> Result<bool> {
        let core = Arc::clone(&state.core);
        let exec = core.exec();
        exec.model.install_lora(&mut state.session, selection).map_err(engine)
    }

    fn reset_refusal(&self) -> String {
        "Qwen cannot reset changed selection".into()
    }

    /// The factors took device memory: the copy width fits the sessions
    /// again.
    fn finalize_registration(&self, sessions: usize) -> Result<()> {
        let core = &self.core;
        if let Some(dflash) = core.dflash.as_ref() {
            dflash.fit_copy_rows(
                &core.config,
                sessions,
                core.state_bytes,
                core.demand_mapped_bytes,
            );
        }
        Ok(())
    }
}

/// A round: with DFlash2, every decode, the frontier published once and a
/// verified block whose correction stays pending; without, one selected
/// token run with decode arithmetic, though the host's single-token steps
/// select through the preview and run the token through `decode` instead.
/// Concurrent requests share one forward or one verification.
impl Speculation<QwenSequence> for QwenEngine {
    /// One token autoregressively. A DFlash2 round emits its verified block,
    /// whose drafts the request's budget bounds, so the host passes the
    /// budget unclipped, as the scheduler's remaining tokens reached
    /// `DecodeSpeculative`.
    fn max_tokens(&self) -> u32 {
        if self.core.dflash.is_some() { u32::MAX } else { 1 }
    }

    /// A verification writes at most a wide copy's rows past the frontier.
    fn round_rows(&self) -> usize {
        if self.core.dflash.is_some() { MAX_WIDE_VERIFY_ROWS } else { 1 }
    }

    fn concurrency(&self) -> Concurrency {
        Concurrency::Shared
    }

    fn rounds(&self, lanes: &mut [RoundLane<'_, QwenSequence>]) -> Vec<Result<Round>> {
        for lane in lanes.iter_mut() {
            lane.state.stop_at_eos = lane.stop_at_eos;
        }
        let core = &self.core;
        if let [lane] = lanes {
            let round = if core.dflash.is_some() {
                core.decode_speculative(lane.state, lane.budget as usize, lane.sampler)
            } else if lane.budget == 0 {
                Err(Error::invalid("text runner decode step budget must be at least one token"))
            } else {
                core.plain_round(lane.state, lane.sampler)
            };
            return vec![round];
        }
        if core.dflash.is_some() {
            core.speculative_rounds(lanes)
        } else {
            core.plain_rounds(lanes)
        }
    }

    /// `SelectNext`: the frontier's token, kept pending as the runner kept
    /// it. As a first-token preview the round selects it again with the
    /// request's sampler; in a single-token step `decode` runs it.
    fn preview(&self, lane: &mut RoundLane<'_, QwenSequence>) -> Result<Option<Round>> {
        lane.state.stop_at_eos = lane.stop_at_eos;
        self.core.select_next(lane.state, lane.sampler).map(|emitted| Some(emitted.finish()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rounds_keep_log_probabilities_only_when_every_token_has_them() {
        let mut emitted = Emitted::default();
        emitted.push(5, Some(TokenLogprobs::default()));
        emitted.push(7, Some(TokenLogprobs::default()));
        emitted.stop = true;
        assert_eq!(emitted.published(), 1);
        let round = emitted.finish();
        assert_eq!(round.tokens, [5, 7]);
        assert_eq!(round.logprobs.len(), 2);
        let mut partial = Emitted::default();
        partial.push(5, None);
        partial.push(7, Some(TokenLogprobs::default()));
        assert!(partial.finish().logprobs.is_empty());
    }

    #[test]
    fn host_pieces_copy_within_their_component() {
        let bytes = [1u8, 2, 3, 4, 5];
        let mut out = [0u8; 3];
        assert!(copy_piece(&bytes, 2, &mut out));
        assert_eq!(out, [3, 4, 5]);
        assert!(!copy_piece(&bytes, 3, &mut out));
    }
}
