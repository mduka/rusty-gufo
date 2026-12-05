//! Qwen3.6 35B-A3B as an LLM engine of the host's runner
//! (`gufo-engine-runner`): a port of the extension's `QwenTextRunner` and
//! `QwenTextRunnerState` (`q35/model/runner.cpp`), autoregressive or with
//! DFlash2 or MTP speculation, with its vision sidecar.
//!
//! Every decode is a round of the engine's own (`decode_in_rounds`): the
//! runner's selection samples on the device (`SampleLastLogits`) or takes
//! the argmax frontier its forward computed, which the host's sampler would
//! not reproduce draw for draw. An autoregressive round selects one token
//! and runs it, as `SelectNext` and `Advance` did; a speculative round
//! publishes the frontier once and verifies a block (`DecodeSpeculative`),
//! the correction staying the pending frontier. Concurrent requests share
//! one batched forward or one verification, whose draft the routed-expert
//! target caps by the requests verifying ([`concurrent_draft_cap`]). A
//! prompt step runs as one unsplit pass, which the request's cancellation
//! rolls back to the step's start.
//!
//! The inventory is the extension adapter's ([`crate::continuation`]); the
//! host derives the cache adapter from it, lending the target's K/V rows
//! from their device addresses and copying the MTP head's rows through the
//! host. Target sessions live on the model's stream, DFlash2 sessions and the
//! shared draft scratch on a draft stream, so a proposal overlaps the
//! target's replay; the MTP head runs on the target's stream. One operation
//! runs at a time under the model lock.

use std::sync::{Arc, Mutex, MutexGuard, PoisonError, TryLockError};

use gufo_core::qwen_tokenizer::{QwenTokenizer, StopTokens};
use gufo_core::sampling::{SamplerState, SamplingConfig, TokenLogprobs, collect_logprobs};
use gufo_core::text::{self, CancellationCheck, Error, Result, Token};
use gufo_ext_llm::{
    Concurrency, DecodeLane, Engine, EngineInfo, EngineResources, EngineState, FrontierRow,
    InPassCheckpoints, Inventory, NO_HEAD, PassInput, PassProgress, Piece, PieceMut, PromptFormat,
    Round, RoundLane, Speculation, Tokenizer,
};
use gufo_hip::{DeviceProbe, DeviceProbeStatus, DeviceSlice, DeviceSliceMut, Stream};
use gufo_qwen::chat_template::Dialect;
use gufo_qwen::prompt_format::{QwenImages, QwenPrompt, QwenPromptFormat, QwenTokens};
use gufo_qwen::vision::Encoder;

use crate::config::ModelConfig;
use crate::continuation::{
    self, FRONTIER_METADATA_BYTES, Frontier, METADATA_BYTES, Metadata, MtpMetadata, parts,
};
use crate::engine::{MAX_WIDE_VERIFY_ROWS, Model, PromptError, Session};
use crate::runner::{Exec, ServeDraft, concurrent_draft_cap, spec_parts};
use crate::verifier::{SpecTarget, StepRequest, StepResult, Verifier};

/// Tokens a frontier keeps pending for resumption (`kQwenMaxResumeTokens`).
const MAX_RESUME_TOKENS: usize = 9;
/// `ForwardToken`'s check at the end of the context.
const TOKEN_BEYOND_CONTEXT: &str = "token position exceeds the GPU context length";
/// `ForwardVerificationBatch`'s check at the end of the context.
const VERIFICATION_BEYOND_CONTEXT: &str = "Qwen verification exceeds a session context";
/// Beside decoders, prompts keep the 512-token passes Gufo gave runners
/// without a profile, unsplit: the extension's runner declares no profile
/// and no prefill yield.
const STEP_TOKENS: usize = 512;

fn engine(message: String) -> Error {
    Error::runtime(message)
}

/// What the engine and every state share: the model and the draft under the
/// model lock, and the shapes the passes check against.
pub(crate) struct Core<D: ServeDraft> {
    pub(crate) exec: Mutex<Exec<D>>,
    /// The draft's model and configuration, read without the lock.
    pub(crate) draft: Option<D::Shared>,
    pub(crate) config: ModelConfig,
    pub(crate) stops: StopTokens,
    pub(crate) max_context: u32,
    pub(crate) max_prompt_batch: usize,
    /// The configured sessions (`session_count_`), for the draft cap of a
    /// seeded sampled request.
    pub(crate) sessions: usize,
    /// Every state's device bytes at full context (`ResourceClaim`).
    pub(crate) state_bytes: usize,
    /// The 35B-A3B's vision encoder, which the sessions' passes run.
    pub(crate) vision: Option<Arc<Encoder>>,
}

/// Where a prefill step started (the extension runner's `PrefillScope` with
/// the adapter's `prefill_position`): what a step the request's
/// cancellation cuts short returns to. The session keeps the recurrent
/// state pinned ([`Model::pin_prefill`]); position, logits flag, frontier,
/// frontier logits and sequence change only once the target's forward has
/// ended, so of the host state only the pending tokens need a copy, which a
/// mismatched first token clears before the forward. A fixed array, as the
/// extension's: no allocation per step.
struct PrefillEntry {
    pending: [u32; MAX_RESUME_TOKENS],
    pending_len: usize,
    position: usize,
}

impl PrefillEntry {
    fn new<D: ServeDraft>(state: &QwenSequence<D>) -> Result<Self> {
        let mut pending = [0; MAX_RESUME_TOKENS];
        pending
            .get_mut(..state.resume_tokens.len())
            .ok_or_else(|| Error::logic("Qwen state has too many pending tokens"))?
            .copy_from_slice(&state.resume_tokens);
        Ok(Self { pending, pending_len: state.resume_tokens.len(), position: state.position })
    }
}

/// How a prefill step ended.
enum Prefilled {
    Done,
    /// The request's cancellation cut the step short; the state is back at
    /// its entry.
    RolledBack,
}

/// The host-side components a restore loads before its validation
/// (`State::{frontier_bytes, draft_metadata, draft_features, mtp_metadata,
/// mtp_hidden}`).
struct RestoreBuffers {
    frontier: Vec<u8>,
    draft_metadata: Vec<u8>,
    draft_features: Vec<u8>,
    mtp_metadata: Vec<u8>,
    mtp_hidden: Vec<u8>,
    /// The MTP cache rows the checkpoint holds (its counter 1), which its
    /// MTP metadata must name.
    mtp_rows: u32,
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
pub struct QwenSequence<D: ServeDraft> {
    core: Arc<Core<D>>,
    session: Session,
    position: usize,
    frontier: Option<u32>,
    frontier_logits: Vec<f32>,
    frontier_published: bool,
    resume_tokens: Vec<u32>,
    /// `Invalidate` resets the device state before the next use.
    reset_pending: bool,
    verifier: Option<Verifier<D>>,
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
    /// The session's logits buffer holds the last executed row's logits
    /// (`logits_valid`), which a component capture keeps.
    logits_valid: bool,
    /// The frontier's row read for the host ([`EngineState::frontier`]).
    frontier_row: Vec<f32>,
    /// A component restore in progress.
    restore: Option<RestoreBuffers>,
}

impl<D: ServeDraft> QwenSequence<D> {
    /// The device sequence, for driving the model directly (tests).
    pub fn session(&self) -> &Session {
        &self.session
    }

    /// The logits buffer holds the frontier's logits.
    fn logits_valid(&self) -> bool {
        self.logits_valid && self.frontier.is_some()
    }

    fn frontier_view(&self) -> Frontier {
        Frontier {
            token: self.frontier,
            published: self.frontier_published,
            pending: self.resume_tokens.clone(),
            logits: self.frontier_logits.clone(),
        }
    }

    /// Host state before a component restore's loads: no frontier
    /// (`BeginRestore`).
    fn begin_component_restore(&mut self) {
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

    /// `PrefillScope::Rollback`: a step the request's cancellation cut
    /// short returns to its entry. The device state was pinned there
    /// ([`Model::rollback_prefill`]); the host state changes only after the
    /// target's forward, so only the pending tokens come back. The draft
    /// needs nothing: its catch-up runs after the forward, and a prime's
    /// reset left the empty state of position 0.
    fn roll_back_prefill(&mut self, model: &mut Model, entry: &PrefillEntry) -> Result<Prefilled> {
        let position = model.rollback_prefill(&mut self.session).map_err(engine)?;
        if position as usize != entry.position || self.position != entry.position {
            return Err(Error::logic("Qwen prefill rollback does not match its entry"));
        }
        self.resume_tokens.clear();
        self.resume_tokens.extend_from_slice(&entry.pending[..entry.pending_len]);
        Ok(Prefilled::RolledBack)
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

    fn verifier(&mut self) -> Result<&mut Verifier<D>> {
        self.verifier.as_mut().ok_or_else(|| Error::logic("Qwen state has no speculative verifier"))
    }

    /// `VerificationRequest`: the step of this state, which may be rolled
    /// back to the current frontier until it completes.
    fn verification_request<'a>(
        &'a mut self,
        remaining: usize,
        sampler: &'a mut SamplerState,
        stops: StopTokens,
    ) -> Result<StepRequest<'a, D>> {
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

    /// No proposal of the state's draft is waiting for feedback.
    fn proposing(&self) -> bool {
        self.verifier.as_ref().is_some_and(|verifier| {
            D::dflash(verifier).is_some_and(|draft| draft.proposal_active())
                || D::mtp(verifier).is_some_and(|mtp| mtp.proposal_active())
        })
    }

    /// A DFlash2 ring's valid bytes (`injected` rows of its history), the
    /// rest of the component zeros, as the extension's adapter writes them.
    fn ring(&self, value: bool, layer: u32) -> Option<(DeviceSlice<'_, u8>, usize)> {
        let session = D::dflash(self.verifier.as_ref()?)?.session();
        let ring = session.ring(value, layer as usize)?.cast::<u8>()?;
        let capacity = session.history_capacity().max(1) as usize;
        let valid =
            ring.len() / capacity * (session.injected().min(session.history_capacity()) as usize);
        Some((ring, valid))
    }

    /// Bytes of the DFlash2 draft's pending features component.
    fn features_bytes(&self) -> Option<usize> {
        let dflash = self.core.draft.as_ref().and_then(D::dflash_shared)?;
        let d = &dflash.model.config;
        Some(8 * d.target_layer_ids.len() * d.hidden_size as usize * 4)
    }

    /// The MTP head's cache geometry: heads, head width and rows per plane.
    fn mtp_planes(&self) -> Option<(usize, usize, usize)> {
        let mtp = self.core.draft.as_ref().and_then(D::mtp_shared)?;
        let m = mtp.model.config();
        Some((m.num_key_value_heads as usize, m.head_dim as usize, self.core.max_context as usize))
    }

    /// Rows `first..` of the MTP head's K (or V) cache, token-major as the
    /// component holds them (`[row][kv head][channel]`, FP32): each head's
    /// rows below the head's cursor copied out of its head-major plane on
    /// the target's stream, the rows past it zeros (the head rewrites them
    /// before it reads them).
    // Missing contract item: append rows in another device layout than
    // token-major rows. The head's planes are head-major, so their rows go
    // through the host here, where the extension's capture copies each head
    // with one strided device copy (Gufo's per-head 2D copies).
    fn read_mtp_rows(&self, value: bool, offset: usize, out: &mut [u8]) -> bool {
        let Some((heads, head_dim, max_context)) = self.mtp_planes() else {
            return false;
        };
        let Some(mtp) = self.verifier.as_ref().and_then(|verifier| D::mtp(verifier)) else {
            return false;
        };
        let row = heads * head_dim * 4;
        if !offset.is_multiple_of(row) || !out.len().is_multiple_of(row) {
            return false;
        }
        let first = offset / row;
        let end = first + out.len() / row;
        if end > max_context {
            return false;
        }
        out.fill(0);
        let valid = end.min(mtp.cursor() as usize);
        if first >= valid {
            return true;
        }
        let rows = valid - first;
        let plane = mtp.head().kv_plane(value);
        let exec = self.core.exec();
        let stream = exec.model.stream();
        let mut host = vec![0f32; rows * head_dim];
        for head in 0..heads {
            let base = (head * max_context + first) * head_dim;
            if base + rows * head_dim > plane.len()
                || stream.download(plane.range(base..base + rows * head_dim), &mut host).is_err()
            {
                return false;
            }
            for (r, values) in host.chunks_exact(head_dim).enumerate() {
                let at = r * row + head * head_dim * 4;
                for (i, value) in values.iter().enumerate() {
                    out[at + 4 * i..at + 4 * i + 4].copy_from_slice(&value.to_le_bytes());
                }
            }
        }
        true
    }

    /// Writes token-major rows `offset..` of the MTP head's K (or V) cache
    /// into its head-major plane on the target's stream, as the extension
    /// adapter's per-head copies scatter them.
    fn write_mtp_rows(&mut self, value: bool, offset: usize, bytes: &[u8]) -> bool {
        let Some((heads, head_dim, max_context)) = self.mtp_planes() else {
            return false;
        };
        let row = heads * head_dim * 4;
        if !offset.is_multiple_of(row) || !bytes.len().is_multiple_of(row) {
            return false;
        }
        let first = offset / row;
        let rows = bytes.len() / row;
        if first + rows > max_context {
            return false;
        }
        if rows == 0 {
            return true;
        }
        let core = Arc::clone(&self.core);
        let exec = core.exec();
        let stream = exec.model.stream();
        let Some(mtp) = self.verifier.as_mut().and_then(|verifier| D::mtp_mut(verifier)) else {
            return false;
        };
        let mut plane = mtp.head_mut().kv_plane_mut(value);
        let mut host = vec![0f32; rows * head_dim];
        for head in 0..heads {
            for (r, values) in host.chunks_exact_mut(head_dim).enumerate() {
                let at = r * row + head * head_dim * 4;
                for (i, value) in values.iter_mut().enumerate() {
                    let mut word = [0; 4];
                    word.copy_from_slice(&bytes[at + 4 * i..at + 4 * i + 4]);
                    *value = f32::from_le_bytes(word);
                }
            }
            let base = (head * max_context + first) * head_dim;
            if base + rows * head_dim > plane.len()
                || stream
                    .upload(&host, plane.reborrow().range(base..base + rows * head_dim))
                    .is_err()
            {
                return false;
            }
        }
        true
    }
}

impl<D: ServeDraft> EngineState for QwenSequence<D> {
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

    /// A speculative round leaves the correction it published unevaluated.
    fn has_pending_token(&self) -> bool {
        self.verifier.is_some() && self.frontier_published
    }

    /// While a draft proposal is active, which only a failed round leaves:
    /// the extension adapter's `Stable` refuses a capture then.
    // Missing contract item: a state that refuses capture for a reason other
    // than a paused pass.
    fn has_paused_pass(&self) -> bool {
        self.proposing()
    }

    /// The rows stay as they are until the reset: a transfer may still read
    /// them.
    fn invalidate(&mut self) {
        self.forget();
    }

    fn needs_reset(&self) -> bool {
        self.reset_pending
    }

    /// A valid empty state (`Invalidate` of the extension's adapter).
    fn reset(&mut self) -> Result<()> {
        let core = Arc::clone(&self.core);
        core.exec().model.reset(&mut self.session).map_err(engine)?;
        self.forget();
        self.reset_pending = false;
        self.restore = None;
        Ok(())
    }

    /// The logits while they are valid (restores load them), the K/V planes
    /// of the attention layers, the recurrent layers' states, the DFlash2
    /// draft's rings and a primed MTP head's target row. The frontier, the
    /// drafts' metadata, the DFlash2 features and the MTP cache rows are host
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
            // A reset draft's row reads as zeros (`Reset` clears it in C++);
            // a restore loads it on the host.
            parts::MTP_HIDDEN if self.restore.is_none() => {
                let mtp = D::mtp(self.verifier.as_ref()?)?;
                if !mtp.is_primed() {
                    return None;
                }
                mtp.target_row().cast::<u8>()
            }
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

    /// The MTP cache rows count the head's cursor, one row behind the
    /// target (zero before the head is primed).
    fn rows(&self, counter: u32) -> u32 {
        if counter == 0 {
            return self.position();
        }
        let mtp = self.verifier.as_ref().and_then(|verifier| D::mtp(verifier));
        mtp.map_or(0, |mtp| mtp.cursor())
    }

    /// A pass through `position` takes the head's cursor to the row before.
    fn rows_at(&self, counter: u32, position: u32) -> u32 {
        if counter == 0 { position } else { position.saturating_sub(1) }
    }

    /// A DFlash2 ring's valid rows (`injected` of its history); the
    /// extension's adapter writes canonical zeros past them.
    fn pieces(&self, part: u32, layer: u32) -> Vec<Piece<'_>> {
        if !matches!(part, parts::DRAFT_KEY | parts::DRAFT_VALUE) {
            return Vec::new();
        }
        match self.ring(part == parts::DRAFT_VALUE, layer) {
            Some((ring, valid)) if valid != 0 => {
                let valid = valid.min(ring.len());
                vec![Piece { offset: 0, bytes: ring.range(0..valid) }]
            }
            _ => Vec::new(),
        }
    }

    /// A restore loads the whole ring, the zeros past its valid rows
    /// included, as the extension's load does.
    fn pieces_mut(&mut self, part: u32, layer: u32) -> Vec<PieceMut<'_>> {
        if !matches!(part, parts::DRAFT_KEY | parts::DRAFT_VALUE) {
            return Vec::new();
        }
        let ring = self.verifier.as_mut().and_then(|verifier| {
            D::dflash_mut(verifier)?
                .session_mut()
                .ring_mut(part == parts::DRAFT_VALUE, layer as usize)?
                .cast::<u8>()
        });
        ring.map(|bytes| vec![PieceMut { offset: 0, bytes }]).unwrap_or_default()
    }

    /// The draft's writes finish on its own stream before the host settles
    /// the model's (`BeginCapture` without the state's fences).
    // Missing contract item: the state's capture fences (events recorded
    // after each call on the shared streams), with which the extension's
    // capture waited for this state's work alone.
    fn prepare_capture(&mut self) -> Result<()> {
        let core = Arc::clone(&self.core);
        let exec = core.exec();
        if let Some(stream) = exec.draft.as_ref().and_then(D::draft_stream) {
            stream.synchronize().map_err(|e| engine(e.to_string()))?;
        }
        Ok(())
    }

    /// The host components, encoded as the extension writes them; logits
    /// that are not valid and an unprimed MTP row read as zeros.
    fn read_host(&self, part: u32, _layer: u32, offset: usize, out: &mut [u8]) -> bool {
        let vocab = self.core.config.vocab_size as usize;
        let end = offset.checked_add(out.len());
        let verifier = self.verifier.as_ref();
        match part {
            parts::LOGITS => {
                if end.is_none_or(|end| end > vocab * 4) {
                    return false;
                }
                out.fill(0);
                true
            }
            parts::FRONTIER => {
                let frontier = self.frontier_view();
                if !frontier.logits.is_empty() && frontier.logits.len() != vocab {
                    return false;
                }
                continuation::encode_frontier(&frontier, FRONTIER_METADATA_BYTES + vocab * 4)
                    .is_ok_and(|bytes| copy_piece(&bytes, offset, out))
            }
            parts::DRAFT_METADATA => {
                let Some(draft) = verifier.and_then(|verifier| D::dflash(verifier)) else {
                    return false;
                };
                let bytes = continuation::encode_draft_metadata(&draft.component_state());
                copy_piece(&bytes, offset, out)
            }
            parts::DRAFT_FEATURES => {
                let (Some(draft), Some(total)) =
                    (verifier.and_then(|verifier| D::dflash(verifier)), self.features_bytes())
                else {
                    return false;
                };
                let pending = draft.pending_features();
                if pending.len() * 4 > total || end.is_none_or(|end| end > total) {
                    return false;
                }
                for (i, byte) in out.iter_mut().enumerate() {
                    let at = offset + i;
                    *byte = pending.get(at / 4).map_or(0, |value| value.to_le_bytes()[at % 4]);
                }
                true
            }
            parts::MTP_METADATA => {
                let Some(mtp) = verifier.and_then(|verifier| D::mtp(verifier)) else {
                    return false;
                };
                let bytes = MtpMetadata {
                    version: 1,
                    primed: u32::from(mtp.is_primed()),
                    rows: mtp.cursor(),
                }
                .encode();
                copy_piece(&bytes, offset, out)
            }
            parts::MTP_HIDDEN => {
                let Some(mtp) = verifier.and_then(|verifier| D::mtp(verifier)) else {
                    return false;
                };
                let total = mtp.target_row().len() * 4;
                if mtp.is_primed() || end.is_none_or(|end| end > total) {
                    return false;
                }
                out.fill(0);
                true
            }
            parts::MTP_KEY | parts::MTP_VALUE => {
                self.read_mtp_rows(part == parts::MTP_VALUE, offset, out)
            }
            _ => false,
        }
    }

    /// The host components a restore loads, checked by
    /// [`finish_restore`](Self::finish_restore); the MTP cache rows go to the
    /// head's planes at once.
    fn write_host(&mut self, part: u32, _layer: u32, offset: usize, bytes: &[u8]) -> bool {
        if self.restore.is_none() {
            return false;
        }
        if matches!(part, parts::MTP_KEY | parts::MTP_VALUE) {
            return self.write_mtp_rows(part == parts::MTP_VALUE, offset, bytes);
        }
        let Some(restore) = self.restore.as_mut() else {
            return false;
        };
        let buffer = match part {
            parts::FRONTIER => &mut restore.frontier,
            parts::DRAFT_METADATA => &mut restore.draft_metadata,
            parts::DRAFT_FEATURES => &mut restore.draft_features,
            parts::MTP_METADATA => &mut restore.mtp_metadata,
            parts::MTP_HIDDEN => &mut restore.mtp_hidden,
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

    /// The session is emptied once the streams finished its work
    /// (`BeginRestore`): the draft's rings load in the model stream's order.
    /// The MTP rows trail the target: a checkpoint holding more of them than
    /// its position is refused first.
    fn begin_restore(&mut self, position: u32, counters: &[u32]) -> Result<()> {
        let mtp_rows = counters.get(1).copied().unwrap_or(0);
        if mtp_rows > position {
            return Err(Error::invalid("inconsistent Qwen frontiers"));
        }
        let core = Arc::clone(&self.core);
        let prepared = {
            let exec = core.exec();
            let draft = match exec.draft.as_ref().and_then(D::draft_stream) {
                Some(stream) => stream.synchronize().map_err(|e| e.to_string()),
                None => Ok(()),
            };
            draft.and_then(|()| exec.model.begin_component_restore(&mut self.session))
        };
        self.begin_component_restore();
        if let Err(error) = prepared {
            // The session may be half emptied: it resets before more work.
            self.restore = None;
            self.reset_pending = true;
            return Err(engine(error));
        }
        let features = self.features_bytes().unwrap_or(0);
        let hidden = core
            .draft
            .as_ref()
            .and_then(D::mtp_shared)
            .map_or(0, |mtp| mtp.model.config().hidden_size as usize * 4);
        let vocab = core.config.vocab_size as usize;
        self.restore = Some(RestoreBuffers {
            frontier: vec![0; FRONTIER_METADATA_BYTES + vocab * 4],
            draft_metadata: vec![0; METADATA_BYTES],
            draft_features: vec![0; features],
            mtp_metadata: vec![0; METADATA_BYTES],
            mtp_hidden: vec![0; hidden],
            mtp_rows,
        });
        Ok(())
    }

    /// `Validate`: the metadata, the frontier and the drafts' state name the
    /// restored position, the images match the request's prompt, and the
    /// drafts and the session take the restored state.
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
        let shared = core.draft.as_ref();
        let mut draft = None;
        if shared.and_then(D::dflash_shared).is_some() {
            let (version, primed, draft_state) =
                continuation::decode_draft_metadata(&restore.draft_metadata);
            let width = self
                .verifier
                .as_ref()
                .and_then(|verifier| D::dflash(verifier))
                .map_or(0, |draft| draft.feature_width());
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
        let mut mtp = None;
        if shared.and_then(D::mtp_shared).is_some() {
            let mtp_metadata = MtpMetadata::decode(&restore.mtp_metadata);
            if mtp_metadata.rows != restore.mtp_rows
                || mtp_metadata.version != 1
                || mtp_metadata.primed > 1
                || mtp_metadata.rows > metadata.position
                || (mtp_metadata.primed == 0 && mtp_metadata.rows != 0)
            {
                return false;
            }
            mtp = Some(mtp_metadata);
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
            let mut exec = core.exec();
            if let Some((draft_state, pending)) = draft {
                D::dflash_mut(self.verifier.as_mut().ok_or("Qwen state has no draft")?)
                    .ok_or("Qwen state has no DFlash2 draft")?
                    .restore_component(draft_state, pending)?;
                if let Some(stream) = exec.draft.as_ref().and_then(D::draft_stream) {
                    stream.synchronize().map_err(|e| format!("Qwen draft restore: {e}"))?;
                }
            }
            if let Some(mtp_metadata) = mtp {
                let stream = exec.model.stream();
                let draft = D::mtp_mut(self.verifier.as_mut().ok_or("Qwen state has no draft")?)
                    .ok_or("Qwen state has no MTP draft")?;
                let hidden: Vec<f32> = restore
                    .mtp_hidden
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|&b| f32::from_le_bytes(b))
                    .collect();
                if hidden.len() != draft.target_row().len() {
                    return Err("Qwen MTP hidden row has an invalid width".into());
                }
                stream
                    .upload(&hidden, draft.target_row_mut())
                    .map_err(|e| format!("Qwen MTP restore: {e}"))?;
                draft.restore_component(mtp_metadata.rows, mtp_metadata.primed != 0)?;
            }
            exec.model.finish_component_restore(
                &mut self.session,
                (metadata.has_next != 0).then_some(metadata.next),
                layout.as_ref(),
            )?;
            // The target captures the draft's rows again, as a verifier
            // restore sets up (`RestoreSnapshot`), and a draft that keeps
            // the image positions follows the restored ones.
            if let (Some(shared), Some(verifier)) = (shared, self.verifier.as_mut()) {
                let Exec { model, draft } = &mut *exec;
                let locked = draft.as_mut().ok_or("Qwen runner has no draft")?;
                let mut spec = D::exec(model, shared, locked);
                D::capture(&mut spec, &mut self.session)?;
                drop(spec);
                D::follow_session(verifier, exec.model.stream(), &self.session)?;
            }
            Ok(())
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
        D::discard_pending(self.verifier()?, position).map_err(engine)?;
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

    fn set_cancellation_check(&mut self, check: Option<CancellationCheck>) {
        self.session.set_cancellation_check(check);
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

impl<D: ServeDraft> Core<D> {
    pub(crate) fn exec(&self) -> MutexGuard<'_, Exec<D>> {
        self.exec.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The target and the draft's resources of a speculative step.
    fn spec<'a>(&'a self, exec: &'a mut Exec<D>) -> Result<D::Exec<'a>> {
        spec_parts(self.draft.as_ref(), exec)
    }

    /// Two to eight sessions per batched step (`MaximumDecodeBatchWidth`);
    /// speculation reserves eight token rows per session.
    pub(crate) fn maximum_decode_batch_width(&self) -> usize {
        let rows_per_session = if self.draft.is_some() { 8 } else { 1 };
        (self.max_context as usize / rows_per_session).clamp(1, 8)
    }

    /// The draft ceiling of `sampler`'s request while `active` requests
    /// verify (`DraftCap`). Greedy and unseeded sampled requests follow the
    /// requests decoding now; a seeded sampled request takes the ceiling of
    /// the configured sessions, since its drafts consume its RNG and it must
    /// draft the same at any load to replay the same text.
    fn draft_cap(&self, sampler: &SamplerState, active: usize) -> u32 {
        let config = sampler.config();
        let seeded = config.uses_random_sampling() && config.seed >= 0;
        concurrent_draft_cap(
            if seeded { self.sessions } else { active },
            self.config.is_moe(),
            D::MTP,
        )
    }

    /// A fresh state on the model: a session with the rollback pair, and the
    /// verifier of a speculative runner (`ContinuationAdapter::CreateSlot`).
    fn new_sequence(self: &Arc<Self>) -> Result<QwenSequence<D>> {
        let mut exec = self.exec();
        let mut session = exec
            .model
            .new_session()
            .map_err(|e| Error::runtime(format!("Failed to create GPU session: {e}")))?;
        // The rollback pair exists before readiness, as in the extension
        // (`ContinuationAdapter::CreateSlot`): pinning a prefill step and a
        // request's first verification then allocate nothing.
        exec.model
            .prepare_rollback(&mut session)
            .map_err(|e| Error::runtime(format!("Failed to create GPU session: {e}")))?;
        let verifier = match (&self.draft, &mut *exec) {
            (Some(shared), Exec { model, draft: Some(locked) }) => {
                Some(D::verifier(model, shared, locked).map_err(Error::runtime)?)
            }
            _ => None,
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
            logits_valid: false,
            frontier_row: Vec::new(),
            restore: None,
        })
    }

    fn reset_if_pending(&self, model: &Model, state: &mut QwenSequence<D>) -> Result<()> {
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
        state: &mut QwenSequence<D>,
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
        state: &QwenSequence<D>,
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

    /// `PrimeSpeculative`: a fresh target and draft over `prompt`, the
    /// target's forward pinned after the reset ([`Self::prefill_step`]).
    fn prime_speculative(
        &self,
        state: &mut QwenSequence<D>,
        prompt: &[u32],
        decode_ready: bool,
        entry: &PrefillEntry,
    ) -> Result<Prefilled> {
        let mut exec = self.exec();
        let mut spec = self.spec(&mut exec)?;
        let QwenSequence { verifier, session, .. } = &mut *state;
        let verifier = verifier
            .as_mut()
            .ok_or_else(|| Error::logic("Qwen state has no speculative verifier"))?;
        verifier.begin_prime(&mut spec, session, prompt.len()).map_err(engine)?;
        spec.target().pin_prefill(session, 0).map_err(engine)?;
        let frontier = match spec.target().run_prompt(session, prompt, 0, decode_ready) {
            Ok(frontier) => frontier.unwrap_or(0),
            Err(PromptError::Cancelled) => {
                return state.roll_back_prefill(spec.target(), entry);
            }
            Err(PromptError::Failed(error)) => {
                spec.target().unpin_prefill(session);
                return Err(engine(error));
            }
        };
        // The pin ends after the draft's catch-up, as C++'s `FinishPrefill`
        // when the step returns.
        let primed = verifier.finish_prime(&mut spec, session, prompt, frontier);
        spec.target().unpin_prefill(session);
        primed.map_err(engine)?;
        state.reset_pending = false;
        state.frontier = Some(frontier);
        state.logits_valid = decode_ready;
        state.frontier_logits.clear();
        if decode_ready {
            state.frontier_logits = spec.target_ref().logits(&state.session).map_err(engine)?;
        }
        state.sequence.clear();
        state.sequence.extend_from_slice(prompt);
        state.position = prompt.len();
        state.frontier_published = false;
        state.resume_tokens.clear();
        state.rollback_position = None;
        Ok(Prefilled::Done)
    }

    /// `ExtendSpeculative`: `suffix` after the retained prefix, the target's
    /// forward pinned ([`Self::prefill_step`]).
    fn extend_speculative(
        &self,
        state: &mut QwenSequence<D>,
        suffix: &[u32],
        decode_ready: bool,
        entry: &PrefillEntry,
    ) -> Result<Prefilled> {
        if state.verifier.is_none() || state.frontier.is_none() {
            return Err(Error::logic("Qwen speculative prefix is not initialized"));
        }
        if state.sequence.len() != state.position {
            return Err(Error::logic("Qwen speculative sequence does not match retained position"));
        }
        let position = u32::try_from(state.position)
            .map_err(|_| Error::length("prompt exceeds the GPU context length"))?;
        let mut exec = self.exec();
        let mut spec = self.spec(&mut exec)?;
        let QwenSequence { verifier, session, .. } = &mut *state;
        let verifier = verifier
            .as_mut()
            .ok_or_else(|| Error::logic("Qwen state has no speculative verifier"))?;
        verifier.begin_extend(&mut spec, session, suffix.len(), position).map_err(engine)?;
        spec.target().pin_prefill(session, position).map_err(engine)?;
        let frontier = match spec.target().run_prompt(session, suffix, position, decode_ready) {
            Ok(frontier) => frontier.unwrap_or(0),
            Err(PromptError::Cancelled) => {
                return state.roll_back_prefill(spec.target(), entry);
            }
            Err(PromptError::Failed(error)) => {
                spec.target().unpin_prefill(session);
                return Err(engine(error));
            }
        };
        let appended = verifier.finish_extend(&mut spec, session, suffix, frontier, position);
        spec.target().unpin_prefill(session);
        appended.map_err(engine)?;
        state.frontier = Some(frontier);
        state.logits_valid = decode_ready;
        state.sequence.extend_from_slice(suffix);
        state.position += suffix.len();
        state.frontier_logits.clear();
        if decode_ready {
            state.frontier_logits = spec.target_ref().logits(&state.session).map_err(engine)?;
        }
        state.frontier_published = false;
        Ok(Prefilled::Done)
    }

    /// `ResumeGeneratedToken`: a token the previous request published but
    /// did not feed runs with decode arithmetic before the new suffix.
    fn resume_generated_token(
        &self,
        state: &mut QwenSequence<D>,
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

    /// `Prefill`: the step `prompt[offset..end]`. The target's forward runs
    /// pinned after the step's resets (the extension pins before them and
    /// pins again in `AfterReset`), so the request's cancellation may stop
    /// it between layers: it then rolls back to its entry. A pending token
    /// the previous request published runs alone, unpinned: decode
    /// arithmetic that no cancellation stops (`ResumeGeneratedToken`), a
    /// step of its own ([`QwenEngine::step_end`]).
    fn prefill_step(
        &self,
        state: &mut QwenSequence<D>,
        prompt: &[Token],
        offset: usize,
        end: usize,
    ) -> Result<Prefilled> {
        if offset != state.position {
            return Err(Error::logic("Qwen prefill offset does not match retained state"));
        }
        if offset >= prompt.len() || end > prompt.len() || end <= offset {
            return Err(Error::logic("Qwen prefill has no remaining input"));
        }
        // Before the resume path, which clears a mismatched pending token.
        let entry = PrefillEntry::new(state)?;
        if offset != 0
            && self.resume_generated_token(state, prompt[offset], offset + 1 == prompt.len())?
        {
            if end != offset + 1 {
                return Err(Error::logic("Qwen step replaying a published token takes it alone"));
            }
            return Ok(Prefilled::Done);
        }
        let start = offset;
        let decode_ready = end == prompt.len();
        let tokens = &prompt[start..end];
        if state.verifier.is_some() {
            if start == 0 {
                return self.prime_speculative(state, tokens, decode_ready, &entry);
            }
            return self.extend_speculative(state, tokens, decode_ready, &entry);
        }
        let mut exec = self.exec();
        self.reset_if_pending(&exec.model, state)?;
        let first = u32::try_from(start)
            .map_err(|_| Error::length("prompt exceeds the GPU context length"))?;
        exec.model.pin_prefill(&mut state.session, first).map_err(engine)?;
        let frontier = match exec.model.run_prompt(&mut state.session, tokens, first, decode_ready)
        {
            Ok(frontier) => frontier,
            Err(PromptError::Cancelled) => {
                return state.roll_back_prefill(&mut exec.model, &entry);
            }
            Err(PromptError::Failed(error)) => {
                exec.model.unpin_prefill(&mut state.session);
                return Err(engine(error));
            }
        };
        exec.model.unpin_prefill(&mut state.session);
        state.position = end;
        state.logits_valid = decode_ready;
        if decode_ready {
            state
                .set_frontier(frontier.ok_or_else(|| Error::runtime("prefill returned no token"))?);
        }
        Ok(Prefilled::Done)
    }

    /// `AppendSpeculativeSelection`: publishes `token` with its log
    /// probabilities unless it stops.
    fn append_selection(
        &self,
        state: &mut QwenSequence<D>,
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
        state: &mut QwenSequence<D>,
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
        state: &mut QwenSequence<D>,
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
        // has injected them already: its state is final, like a target-only
        // step's.
        if verification.draft_count == 0 || verification.emitted.len() >= MAX_RESUME_TOKENS {
            state.rollback_position = None;
        }
        Ok(())
    }

    /// `DecodeSpeculative`: one verification step of a single state.
    fn decode_speculative(
        &self,
        state: &mut QwenSequence<D>,
        max_tokens: usize,
        sampler: &mut SamplerState,
    ) -> Result<Round> {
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
            state.verifier()?.set_step_draft_cap(self.draft_cap(sampler, 1));
            let verification = {
                let mut spec = self.spec(&mut exec)?;
                let mut request =
                    state.verification_request(remaining, &mut working, self.stops)?;
                Verifier::<D>::verify_step(&mut spec, &mut request).map_err(engine)?
            };
            self.finish_speculative_decode(state, verification, &mut working, &mut emitted)?;
        }
        sampler.set_rng_state(working.rng_state());
        Ok(emitted.finish())
    }

    /// `SelectNext`: the frontier's token under the request's sampler, kept
    /// apart from the argmax frontier as the pending token, so a sampled
    /// cancellation and a prompt snapshot restore do not replace it.
    fn select_next(
        &self,
        state: &mut QwenSequence<D>,
        sampler: &mut SamplerState,
    ) -> Result<Emitted> {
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
    fn advance(&self, state: &mut QwenSequence<D>, token: u32) -> Result<()> {
        if state.verifier.is_some() {
            return Err(Error::logic(
                "Qwen speculative decoding requires a multi-token decode step",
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
    /// one forward.
    fn advance_batch(&self, advances: &mut [(&mut QwenSequence<D>, u32)]) -> Result<()> {
        if self.draft.is_some() {
            return Err(Error::logic("Qwen speculative sessions do not support batch advance"));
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
        for ((state, _), frontier) in advances.iter_mut().zip(frontiers) {
            state.position += 1;
            state.logits_valid = true;
            state.set_frontier(frontier);
        }
        Ok(())
    }

    /// An autoregressive round (`DecodeStep`: `SelectNext`, then `Advance`):
    /// the selected token runs unless it stops.
    fn plain_round(
        &self,
        state: &mut QwenSequence<D>,
        sampler: &mut SamplerState,
    ) -> Result<Round> {
        let emitted = self.select_next(state, sampler)?;
        if !emitted.stop {
            self.advance(state, emitted.round.tokens[0])?;
        }
        Ok(emitted.finish())
    }

    /// Autoregressive rounds of several states: each selects, then the
    /// tokens that do not stop run in one forward, as the scheduler's
    /// selections and `AdvanceBatch` did.
    fn plain_rounds(&self, lanes: &mut [RoundLane<'_, QwenSequence<D>>]) -> Vec<Result<Round>> {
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
        let result = match advancing.as_slice() {
            [] => Ok(()),
            &[i] => {
                let token = selected[i].as_ref().map_or(0, |e| e.round.tokens[0]);
                self.advance(lanes[i].state, token)
            }
            _ => {
                let mut advances: Vec<(&mut QwenSequence<D>, u32)> = lanes
                    .iter_mut()
                    .zip(&selected)
                    .filter_map(|(lane, emitted)| {
                        emitted.as_ref().map(|e| (&mut *lane.state, e.round.tokens[0]))
                    })
                    .collect();
                self.advance_batch(&mut advances)
            }
        };
        for i in advancing {
            let emitted = selected[i].take();
            rounds[i] = Some(match &result {
                Ok(()) => emitted
                    .map(Emitted::finish)
                    .ok_or_else(|| Error::logic("Qwen lost a selection")),
                Err(error) => Err(error.clone()),
            });
        }
        rounds
            .into_iter()
            .map(|round| round.unwrap_or_else(|| Err(Error::logic("Qwen lost a round"))))
            .collect()
    }

    /// Verification steps of two to eight speculative states in shared
    /// passes (`DecodeBatch`); a failure fails every lane, as the batch's
    /// outer error did.
    fn speculative_rounds(
        &self,
        lanes: &mut [RoundLane<'_, QwenSequence<D>>],
    ) -> Vec<Result<Round>> {
        match self.speculative_batch(lanes) {
            Ok(rounds) => rounds.into_iter().map(Ok).collect(),
            Err(error) => lanes.iter().map(|_| Err(error.clone())).collect(),
        }
    }

    fn speculative_batch(
        &self,
        lanes: &mut [RoundLane<'_, QwenSequence<D>>],
    ) -> Result<Vec<Round>> {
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
                    let cap = self.draft_cap(sampler, verifying);
                    lane.state.verifier()?.set_step_draft_cap(cap);
                    requests.push(lane.state.verification_request(
                        lane.budget as usize - emitted.published(),
                        sampler,
                        self.stops,
                    )?);
                }
            }
            let mut spec = self.spec(&mut exec)?;
            Verifier::<D>::verify_batch(&mut spec, &mut requests).map_err(engine)?
        };
        let mut verified = verified.into_iter();
        for (index, lane) in lanes.iter_mut().enumerate() {
            if !ready[index] {
                continue;
            }
            let verification = verified.next().ok_or_else(|| {
                Error::runtime("target returned an incomplete verification batch")
            })?;
            self.finish_speculative_decode(
                lane.state,
                verification,
                &mut samplers[index],
                &mut emitted[index],
            )?;
        }
        for (lane, sampler) in lanes.iter_mut().zip(&samplers) {
            lane.sampler.set_rng_state(sampler.rng_state());
        }
        Ok(emitted.into_iter().map(Emitted::finish).collect())
    }
}

/// The engine: the target with its draft (DFlash2 or MTP), the vision
/// sidecar, the tokenizer and the prompt format.
pub struct QwenEngine<D: ServeDraft> {
    core: Arc<Core<D>>,
    images: Option<QwenImages>,
    tokenizer: QwenTokens,
    prompt: QwenPromptFormat,
    info: EngineInfo,
    inventory: Inventory,
    /// The component cache's identity before the inventory's layout: the
    /// artifacts' compatibility identity with a disk cache, else this
    /// process's.
    component_identity: Vec<u8>,
    /// The wider replay ring of a DFlash2 wide copy, per state
    /// (`ResourceClaim`).
    scratch_bytes: usize,
    /// Tells a lost GPU context from an ordinary failure.
    device_probe: DeviceProbe,
}

impl<D: ServeDraft> QwenEngine<D> {
    /// The engine over a loaded model and draft. `state_abi` is the
    /// descriptor's (`QwenStateAbi` with its component suffix) and `dialect`
    /// the chat template the prompts follow.
    pub(crate) fn new(
        core: Core<D>,
        tokenizer: QwenTokenizer,
        dialect: Dialect,
        state_abi: String,
        component_identity: Vec<u8>,
        scratch_bytes: usize,
    ) -> Result<Self> {
        let shared = core.draft.as_ref();
        let inventory = continuation::inventory(
            &core.config,
            core.max_context,
            shared.and_then(D::dflash_shared),
            shared.and_then(D::mtp_shared),
        )
        .map_err(Error::invalid)?;
        let info = EngineInfo {
            model_id: core.config.model_name.clone(),
            state_abi,
            max_context: core.max_context,
            logit_width: core.config.vocab_size as usize,
            step_tokens: STEP_TOKENS,
            // A step takes at most the model's prompt batch, as the
            // extension's `Prefill` clamps it.
            pass_tokens: core.max_prompt_batch,
            // The cache plans its checkpoints at the ends of the passes.
            chunk_rows: core.max_prompt_batch,
            tail_rows: 0,
            max_layer_groups: 1,
            max_batch: core.maximum_decode_batch_width(),
            incremental_text_is_exact: true,
            lookahead_rows: 0,
            in_pass_checkpoints: InPassCheckpoints::None,
            whole_images: false,
            pending_tokens: core.draft.is_some(),
            decode_in_rounds: true,
            // A cancelled step keeps every completed one and rolls back to
            // its start (`PrefillScope::Rollback`).
            retains_cancelled_prefill: true,
            prefill_rollback: true,
            prefill_alignment: 0,
            // One decoder per yield step (the scheduling profile's default).
            max_yield_decode_width: 1,
            preview_first_token: true,
            // Snapshot buffers are device allocations, but on a unified-memory
            // APU they come from the same RAM as host allocations, and HIP's
            // free figure does not see host pressure: they are capped by both.
            snapshots_in_device_heap: true,
            ram_cache_reserve_bytes: None,
            ram_cache_short_grow_ahead_bytes: None,
            transfers_per_session: false,
        };
        let prompt = QwenPromptFormat::new(
            tokenizer.clone(),
            dialect,
            core.vision.clone(),
            core.max_context,
        );
        Ok(Self {
            device_probe: DeviceProbe::new().map_err(|e| engine(format!("device probe: {e}")))?,
            images: core.vision.is_some().then_some(QwenImages),
            tokenizer: QwenTokens::new(tokenizer),
            prompt,
            info,
            inventory,
            component_identity,
            scratch_bytes,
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

    /// Whether the engine decodes with a draft.
    pub fn drafts(&self) -> bool {
        self.core.draft.is_some()
    }
}

impl<D: ServeDraft> Engine for QwenEngine<D> {
    type State = QwenSequence<D>;
    type Images = QwenImages;

    fn info(&self) -> &EngineInfo {
        &self.info
    }

    /// The weights are not claimed (`ResourceClaim` leaves them out); a
    /// state is the K/V, both recurrent buffers, the logits, the tapped rows
    /// and the draft's state, with a wide copy's replay ring as scratch.
    fn resources(&self) -> EngineResources {
        EngineResources {
            resident_bytes: 0,
            state_bytes: self.core.state_bytes,
            scratch_bytes: Some(self.scratch_bytes),
            demand_mapped_bytes: None,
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

    fn new_state(&self) -> Result<QwenSequence<D>> {
        self.core.new_sequence()
    }

    /// `SetPromptContext`: a pending reset runs, then the request's image
    /// prompt and the encoder go to the session.
    fn set_prompt(
        &self,
        state: &mut QwenSequence<D>,
        prompt: Option<&Arc<QwenPrompt>>,
    ) -> Result<()> {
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

    /// One prefill step, one unsplit pass, which the request's
    /// cancellation may roll back to the step's start.
    fn begin_pass(
        &self,
        state: &mut QwenSequence<D>,
        input: PassInput<'_, std::convert::Infallible>,
        _layer_groups: usize,
    ) -> Result<PassProgress> {
        let offset = state.position;
        let end = offset + input.tokens.len();
        if input.prompt.get(offset..end) != Some(input.tokens) {
            return Err(Error::logic("Qwen pass tokens are not the prompt's"));
        }
        match self.core.prefill_step(state, input.prompt, offset, end)? {
            Prefilled::Done => Ok(PassProgress::Done),
            Prefilled::RolledBack => Ok(PassProgress::Interrupted),
        }
    }

    fn resume_pass(&self, _state: &mut QwenSequence<D>) -> Result<PassProgress> {
        Err(Error::logic("Qwen state has no paused prefill pass"))
    }

    /// A token the previous request published but did not feed is a step
    /// of its own (`ResumeGeneratedToken`); other steps take the budget up
    /// to the model's prompt batch.
    fn step_end(
        &self,
        state: &QwenSequence<D>,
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

    /// Tokens the host selected: the rounds select every token of a
    /// request, so only direct drivers advance this way (`Advance`,
    /// `AdvanceBatch`).
    fn decode(&self, lanes: &mut [DecodeLane<'_, QwenSequence<D>>]) -> Vec<Result<()>> {
        if let [lane] = lanes {
            return vec![self.core.advance(lane.state, lane.token)];
        }
        let mut advances: Vec<(&mut QwenSequence<D>, u32)> =
            lanes.iter_mut().map(|lane| (&mut *lane.state, lane.token)).collect();
        // `AdvanceBatch` runs the lanes in one forward, which fails whole.
        match self.core.advance_batch(&mut advances) {
            Ok(()) => advances.iter().map(|_| Ok(())).collect(),
            Err(error) => advances.iter().map(|_| Err(error.clone())).collect(),
        }
    }

    fn speculation(&self) -> Option<&dyn Speculation<QwenSequence<D>>> {
        Some(self)
    }

    fn images(&self) -> Option<&QwenImages> {
        self.images.as_ref()
    }

    fn with_stream<T>(&self, f: impl FnOnce(&Stream) -> T) -> T {
        f(self.core.exec().model.stream())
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
}

/// Every decode is a round: autoregressive, one selected token run with
/// decode arithmetic; with a draft, the frontier published once and a
/// verified block whose correction stays pending. Concurrent requests share
/// one forward or one verification.
impl<D: ServeDraft> Speculation<QwenSequence<D>> for QwenEngine<D> {
    /// One token autoregressively. A speculative round emits its verified
    /// block, whose drafts the request's budget bounds, so the host passes
    /// the budget unclipped, as the scheduler's remaining tokens reached
    /// `DecodeSpeculative`.
    fn max_tokens(&self) -> u32 {
        if self.core.draft.is_some() { u32::MAX } else { 1 }
    }

    /// A verification writes at most a wide copy's rows past the frontier.
    fn round_rows(&self) -> usize {
        if self.core.draft.is_some() { MAX_WIDE_VERIFY_ROWS } else { 1 }
    }

    fn concurrency(&self) -> Concurrency {
        Concurrency::Shared
    }

    fn rounds(&self, lanes: &mut [RoundLane<'_, QwenSequence<D>>]) -> Vec<Result<Round>> {
        for lane in lanes.iter_mut() {
            lane.state.stop_at_eos = lane.stop_at_eos;
        }
        let core = &self.core;
        if let [lane] = lanes {
            let round = if core.draft.is_some() {
                core.decode_speculative(lane.state, lane.budget as usize, lane.sampler)
            } else if lane.budget == 0 {
                Err(Error::invalid("text runner decode step budget must be at least one token"))
            } else {
                core.plain_round(lane.state, lane.sampler)
            };
            return vec![round];
        }
        if core.draft.is_some() { core.speculative_rounds(lanes) } else { core.plain_rounds(lanes) }
    }

    /// `SelectNext` as a preview: the frontier's token, kept pending as the
    /// runner kept it; the round selects it again with the request's
    /// sampler.
    fn preview(&self, lane: &mut RoundLane<'_, QwenSequence<D>>) -> Result<Option<Round>> {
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
        emitted.push(6, None);
        assert!(emitted.finish().logprobs.is_empty());
        let mut emitted = Emitted::default();
        emitted.push(5, Some(TokenLogprobs::default()));
        emitted.stop = true;
        assert_eq!(emitted.published(), 0);
        assert_eq!(emitted.finish().logprobs.len(), 1);
    }

    #[test]
    fn host_pieces_copy_within_their_component() {
        let bytes = [1u8, 2, 3, 4];
        let mut out = [0u8; 2];
        assert!(copy_piece(&bytes, 2, &mut out));
        assert_eq!(out, [3, 4]);
        assert!(!copy_piece(&bytes, 3, &mut out));
    }
}
