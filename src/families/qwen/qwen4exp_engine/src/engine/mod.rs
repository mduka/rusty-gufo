//! One resident model and any number of sessions, a port of `Model` and
//! `Session` (`engine.cpp`): prompt sync with prefix reuse, MTP or DFlash2
//! proposals (greedy drafts verified on the device, sampled proposals with
//! block verification and residual correction, the length policy), and
//! host snapshots of payload version 21.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use gufo_core::numbered_lines::strip_numbered_lines;
use gufo_core::qwen_tokenizer::QwenTokenizer;
use gufo_core::sampling::{self, SamplerState, SamplingDistribution, TokenId};
use gufo_core::text::BatchFallbackLog;
use gufo_formats::GgmlType;
use gufo_hip::{CodeObjectLoad, MappedFile, Stream};
use gufo_lora::device::{DeviceLoraModel, DeviceLoraPlan};
use gufo_qwen::vision::{Encoder, Prompt};
use gufo_qwen4exp_kernels::Qwen4expOps;

use crate::batch::{BATCH_SESSIONS, BatchItem, DeferredRow, MtpBatchItem, MtpHeadItem};
use crate::borrowed::Handle;
use crate::checkpoint::{CheckpointStorage, MAX_PASS_CHECKPOINTS, PrefillCheckpoint};
use crate::config::Config;
use crate::device::DeviceModel;
use crate::dflash2::{self, Dflash2};
use crate::dflash2_policy::{ChainRatio, Costs};
use crate::executor::{Executor, ForwardMode, LayeredPass, Options, SessionMode, WIDE_ROWS};
use crate::lookup::{self, LookupState, PromptLookup};
use crate::lora::{LoraBase, SelectionFeedback};
use crate::model_traits::ModelTraits;
use crate::mtp::{self, ArgmaxCandidate, MTP_CANDIDATES, MtpCandidates, MtpOutput};
use crate::ngram::NgramTable;
use crate::policy::{
    self, BatchController, BatchRow, DraftDecision, LengthController, LengthState,
    MAX_DRAFT_TOKENS, Proposal,
};
use crate::rope_scaling::{RopeScaling, validate_rope_scaling};
use crate::runner::{CopyRowFit, select_copy_rows};
use crate::snapshot::SnapshotInfo;
use crate::state;
use crate::weights::{GgufFiles, ModelTensors, MtpTensors};
use gufo_qwen::draft_vocab::{
    DRAFT_EXTENSION_GROUPS, DRAFT_VOCAB_EXTRA_ROWS, DraftExtension, DraftVocab,
    draft_subset_allowed,
};

mod batch;
mod components;
pub(crate) use components::Frontier;
mod decode;
mod draft2;
use draft2::D2Estimates;
mod lora;
mod session;
pub use session::{InPassCheckpoint, InPassConsumer, PausedSync, ReachedBoundary, SyncProgress};
mod snapshots;

/// gfx1151, served repository prompts: 4096-token chunks prefill 24K to 102K
/// tokens 6 to 11% faster than 2048. Prefill logits do
/// not depend on the chunk size: queries before the indexer budget always
/// take the dense attention tiles.
const PREFILL_CHUNK_TOKENS: u32 = 4096;
/// A prompt pass the scheduler leaves unbounded (no session decoding beside
/// it, none free to admit an arrival) takes up to this many rows when the
/// host has the memory: Gufo measured served prompts of 28K to 85K tokens
/// prefilling 2 to 7% faster than in 4096-row passes (#952). Those passes
/// run on a second set of the row buffers (about 5 GiB), mapped only while
/// they run and freed at the next decode step or at idle, so loading costs
/// no more memory than before. Passes beside decoders stay narrow: a
/// decoder would wait for every layer group of a wider pass. With the tail
/// rows, the widest pass plus the indexer's top-k rows fills a 16,384-row
/// ring.
const WIDE_PREFILL_CHUNK_TOKENS: u32 = 14208;
/// Rows an autoregressive session verifies at once: the anchor and the
/// grammar's forced tokens after it ([`Model::append_forced_span`], Gufo
/// #1855). Eight rows keep the decode-sized graph shapes and the seven
/// rollback rows.
const GRAMMAR_VERIFY_ROWS: u32 = 8;
/// A prompt ending this close past a chunk finishes in that chunk: a
/// separate tail pass costs about as much as this many more chunk rows
///.
const PREFILL_TAIL_TOKENS: u32 = 128;

/// Compatibility version of session snapshots; bump on payload or inference
/// arithmetic changes (`kSnapshotPayloadVersion`).
pub const SNAPSHOT_PAYLOAD_VERSION: u32 = 21;
const SESSION_MAGIC: [u8; 8] = *b"QFNSESS1";
/// The magic of a snapshot taken under an adapter selection, whose identity
/// follows the header (`kLoraSnapshotMagic`).
const LORA_SESSION_MAGIC: [u8; 8] = *b"QFNLORA1";
/// `sizeof(SessionSnapshotHeader)`.
const SESSION_HEADER_BYTES: usize = 128;

#[derive(Debug, Clone)]
pub struct ModelOptions {
    pub max_context: u32,
    /// The MTP sidecar (`mtp-...-shared-*.gguf`); without it (and without a
    /// DFlash2 drafter) decoding is autoregressive.
    pub mtp_model_path: Option<PathBuf>,
    /// The DFlash2 drafter (incoai's Q4_K_M GGUF, [`crate::dflash2`]); the
    /// alternative to `mtp_model_path`.
    pub dflash_model_path: Option<PathBuf>,
    /// Most proposals per cycle; acceptance history picks the length.
    pub max_draft_tokens: u32,
    /// Serving capacity the calibrated cost model assumes, fixed so seeded
    /// requests replay independently of scheduling.
    pub decode_concurrency: u32,
    /// The vision sidecar, which must exist; without one the canonical
    /// `mmproj-BF16.gguf` next to the model (or one directory up) serves
    /// images when present.
    pub vision_model_path: Option<PathBuf>,
    /// YaRN, which the caller derives from the requested context
    /// (`rope_scaling_for_context`): each session scales with the context it
    /// holds, up to this factor. `None` keeps the artifact's own, which is
    /// always off: no GGUF key sets it.
    pub rope_scaling: Option<RopeScaling>,
    /// The model this engine runs (required): its geometry, names and the
    /// shared defaults it overrides ([`crate::model_traits`]).
    pub traits: Option<&'static dyn ModelTraits>,
    /// The model's per-launch operator table (required; its kernel crate's
    /// `OPS`).
    pub ops: Option<&'static Qwen4expOps>,
}

impl Default for ModelOptions {
    fn default() -> Self {
        Self {
            max_context: 4096,
            mtp_model_path: None,
            dflash_model_path: None,
            max_draft_tokens: MAX_DRAFT_TOKENS,
            decode_concurrency: 1,
            vision_model_path: None,
            rope_scaling: None,
            traits: None,
            ops: None,
        }
    }
}

/// The widest narrow pass of a model with `max_context` positions
/// (`PrefillThroughCapacity`).
fn prefill_through_capacity(max_context: u32) -> u32 {
    (PREFILL_CHUNK_TOKENS + PREFILL_TAIL_TOKENS).min(max_context)
}

/// How a model cuts prompt steps into passes (Gufo's `Model::StepCapacity`,
/// `StepThrough`, `PlannedThrough`, `PlannedChunk`, `PassThrough`,
/// `PassChunk`): narrow passes, or wide ones while the executor holds the
/// wide scratch. A clone plans without the model.
#[derive(Clone, Debug)]
pub struct PrefillSteps {
    /// The narrow chunk and through capacities.
    chunk: usize,
    through: usize,
    /// The widest pass.
    max_batch: usize,
    wide: Option<Arc<crate::executor::WidePasses>>,
}

impl PrefillSteps {
    /// The chunk that goes with a through capacity: the widest pass less
    /// its tail rows, or the narrow chunk.
    fn chunk_of(&self, through: usize) -> usize {
        if through > self.through { through - PREFILL_TAIL_TOKENS as usize } else { self.chunk }
    }

    /// The widest single pass the next prompt step over `remaining` tokens
    /// may take under a scheduler budget of `budget` (`StepThrough`): a wide
    /// pass when the budget allows more than a narrow one (no session
    /// decodes beside it) and the executor can map a wide set for the
    /// remaining tokens now, which this asks it to; otherwise the narrow
    /// through capacity.
    pub fn step_through(&self, remaining: usize, budget: usize) -> usize {
        let narrow = self.through;
        match &self.wide {
            Some(wide) if budget > narrow && remaining > narrow && wide.acquire(remaining) => {
                wide.pass_rows() as usize
            }
            _ => narrow,
        }
    }

    /// Rows that step may take (`StepCapacity`): everything when the rest
    /// fits its through capacity, else its chunk.
    pub fn step_capacity(&self, remaining: usize, budget: usize) -> usize {
        let through = self.step_through(remaining, budget);
        if remaining <= through { through } else { self.chunk_of(through) }
    }

    /// The pass widths the cache plans prompt captures around: the widest
    /// passes, which a prompt alone takes when the host has the memory
    /// (`PlannedThrough`, `PlannedChunk`).
    pub fn planned_through(&self) -> usize {
        self.max_batch
    }

    pub fn planned_chunk(&self) -> usize {
        self.chunk_of(self.planned_through())
    }

    /// The widest single pass at the current pass width (`PassThrough`).
    pub fn pass_through(&self) -> usize {
        self.wide.as_ref().map_or(self.through, |wide| wide.pass_rows() as usize)
    }

    /// The chunk a pass that does not finish its prompt takes at the current
    /// pass width (`PassChunk`).
    pub fn pass_chunk(&self) -> usize {
        self.chunk_of(self.pass_through())
    }

    /// Frees the wide pass scratch unless a pass holds it
    /// ([`crate::executor::WidePasses::release`]), without the model.
    pub fn release_wide_passes(&self) {
        if let Some(wide) = &self.wide {
            wide.release();
        }
    }
}

pub struct Model {
    options: ModelOptions,
    /// The model this engine runs ([`ModelOptions::traits`]).
    traits: &'static dyn ModelTraits,
    /// Leading output rows the draft heads score
    /// ([`ModelTraits::draft_vocab_prefix`]).
    draft_prefix: u32,
    snapshots: Snapshotter,
    name: String,
    tokenizer: QwenTokenizer,
    executor: Executor,
    batch_policy: BatchController,
    /// The sites request adapters may target (`RegisterLora`'s walk), the
    /// registrations' model identity, and the batched draft policy under
    /// each recent adapter selection (`adapted_batch_policy_`, Gufo #1538).
    lora: LoraBase,
    lora_model: DeviceLoraModel,
    adapted_batch_policy: SelectionFeedback<BatchController>,
    vision: Option<Arc<Encoder>>,
    /// The special tokens above the draft prefix, ascending, when MTP drafts
    /// may use the small head ([`gufo_qwen::draft_vocab`]).
    draft_specials: Option<Vec<i32>>,
    /// MTP: the draft table's on-demand extension groups by token ID.
    draft_extension: DraftExtensionBits,
    /// The DFlash2 drafter, and those special tokens when it drafts from the
    /// draft vocabulary (its sessions' tables start with them).
    dflash: Option<Dflash2>,
    d2_specials: Option<Vec<i32>>,
    /// See [`Model::expanded_q8_0_tensors`].
    expanded_q8_0: usize,
    /// See [`Model::dflash2_load_line`].
    dflash2_load: Option<String>,
    /// See [`Model::batch_fallback_log`].
    batch_fallbacks: Arc<BatchFallbackLog>,
    /// Per token: bit 0 a line break in its text, bit 1 only spaces and
    /// tabs ([`token_shapes`]).
    token_shapes: Vec<u8>,
    /// The tokenizer's `</think>` (`ThinkEndToken`), which closes the
    /// reasoning a sampled request's prompt lookup may copy from.
    think_end: Option<i32>,
}

/// The draft table's on-demand extension groups
/// ([`ModelTraits::draft_extension`], Gufo #1872) by token ID: the bit of
/// the group holding it and the bits of the groups it triggers
/// (`draft_extension_group_`, `draft_extension_widens_`); empty without
/// groups.
#[derive(Debug, Default)]
struct DraftExtensionBits {
    group: Vec<u16>,
    widens: Vec<u16>,
}

impl DraftExtensionBits {
    fn at(bits: &[u16], id: i32) -> u32 {
        usize::try_from(id).ok().and_then(|id| bits.get(id)).map_or(0, |&b| u32::from(b))
    }

    /// The bit vectors of `groups` over `vocab` token IDs, and the groups'
    /// IDs in device order; refused unless the groups are disjoint and at
    /// most [`DRAFT_EXTENSION_GROUPS`].
    fn new(
        groups: Vec<crate::model_traits::DraftExtensionGroup>,
        vocab: usize,
    ) -> Result<(Self, Vec<Vec<i32>>), String> {
        if groups.len() > DRAFT_EXTENSION_GROUPS as usize {
            return Err("too many draft extension groups".into());
        }
        let mut bits = Self { group: vec![0; vocab], widens: vec![0; vocab] };
        let mut ids = Vec::with_capacity(groups.len());
        for (g, group) in groups.into_iter().enumerate() {
            let bit = 1u16 << g;
            for id in group.triggers {
                if let Some(widens) =
                    usize::try_from(id).ok().and_then(|id| bits.widens.get_mut(id))
                {
                    *widens |= bit;
                }
            }
            for &id in &group.ids {
                match usize::try_from(id).ok().and_then(|id| bits.group.get_mut(id)) {
                    Some(slot) if *slot == 0 => *slot = bit,
                    _ => return Err("draft extension groups must be disjoint".into()),
                }
            }
            ids.push(group.ids);
        }
        Ok((bits, ids))
    }
}

impl DraftExtension for DraftExtensionBits {
    fn group(&self, id: i32) -> u32 {
        Self::at(&self.group, id)
    }

    fn widens(&self, id: i32) -> u32 {
        Self::at(&self.widens, id)
    }
}

/// Each token's shape (`TokenShape`): bit 0 when its text contains a line
/// break, bit 1 when it is only spaces and tabs (an empty text too).
fn token_shapes(tokenizer: &QwenTokenizer, vocab: u32) -> Vec<u8> {
    (0..vocab)
        .map(|t| {
            let text = tokenizer.decode(&[t]);
            let blank = text.iter().all(|&b| b == b' ' || b == b'\t');
            u8::from(text.contains(&b'\n')) | (u8::from(blank) << 1)
        })
        .collect()
}

/// Draft cycles and their acceptance (`SpeculativeStats`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SpeculativeStats {
    pub cycles: u64,
    pub drafted: u64,
    pub accepted: u64,
    /// Cycles whose draft scored the small head.
    pub small_head_cycles: u64,
    /// Of drafted and accepted: proposals copied by prompt lookup.
    pub lookup: u64,
    pub lookup_accepted: u64,
}

/// Tokens of one decode step and whether it stopped.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct DecodeResult {
    pub tokens: Vec<i32>,
    pub stop: bool,
    /// The raw target log probabilities of each committed token, for a
    /// request that asks for them.
    pub logprobs: Vec<sampling::TokenLogprobs>,
    /// Those of the stop token that ended the step.
    pub terminal_logprobs: Option<sampling::TokenLogprobs>,
    /// The stop token that ended the step, where the step drew it: always
    /// for an anchor or a verified row selected on the device or from
    /// candidates, for a row verified on the host only with log
    /// probabilities.
    pub stop_token: Option<i32>,
}

/// One conversation's context: its tokens, the last token's logits and the
/// executor session with the device state (`Session`).
pub struct Session {
    native: state::Session,
    tokens: Vec<i32>,
    logits: Vec<f32>,
    draft_token: i32,
    /// The head's probability of `draft_token`.
    draft_confidence: f32,
    verify_logits: Vec<f32>,
    /// First position whose trunk hidden row is kept.
    hidden_base: u32,
    draft_length: LengthController,
    stats: SpeculativeStats,
    /// The attached request's image prompt; it may append images after the
    /// computed context.
    image_prompt: Option<Arc<Prompt>>,
    /// The device argmax of `logits` from greedy verification, with the
    /// mutation epoch and token count it holds for.
    anchor_hint: Option<(u32, u64, usize)>,
    valid: bool,
    /// This request's draft vocabulary; the device table follows it.
    draft_vocab: DraftVocab,
    /// The token history was replaced: the table restarts from it.
    draft_vocab_stale: bool,
    /// The committed tokens indexed for prompt lookup.
    lookup: PromptLookup,
    /// The prompt's numbered lines without their numbers, a second source
    /// of greedy copies.
    line_view: LineView,
    /// Where the current request closed its reasoning, for a sampled
    /// request's lookup.
    think_close: ThinkClose,
    /// DFlash2: the request's recent share of accepted copied tokens
    /// (decayed per copy). Below one half, a new copy source must match as
    /// long as a sampled one before it replaces the drafter's proposal.
    copy_trust: f32,
    /// How wide this request's copies verify.
    copy_width: policy::CopyWidth,
    /// DFlash2 sessions (speculative mode with a DFlash2 drafter): the
    /// drafter's context rings, the model's costs, and the estimates its
    /// own widths use (greedy across requests; sampled per request, so a
    /// seeded request replays the same widths).
    d2: Option<dflash2::State>,
    d2_costs: Costs,
    d2_greedy: D2Estimates,
    d2_sampled: D2Estimates,
    /// The greedy estimates under each recent adapter selection, so a
    /// request's widths never depend on another selection's history, stock
    /// included (`d2_adapted_`, Gufo #1538); `d2_greedy` is the stock
    /// target's.
    d2_adapted: SelectionFeedback<D2Estimates>,
    /// The same when the last draft is the drafter's own choice (ending a
    /// string, picking a value): observed over estimated survivals, recent
    /// cycles weighing most, since such guesses succeed or fail by context.
    d2_free: ChainRatio,
    d2_free_sampled: ChainRatio,
}

/// The first `</think>` the current request committed (Gufo #1814), found
/// lazily from the session's tokens so snapshots carry none of it
/// (`think_close_pos_` with `SampledLookupSourceEnd`). Reset wherever the
/// lookup's request or history changes.
#[derive(Debug, Default, Clone, Copy)]
struct ThinkClose {
    /// The request start the scan below belongs to.
    request_start: Option<usize>,
    /// The next token index to scan.
    scanned: usize,
    /// The index of the `</think>` found.
    at: Option<usize>,
}

impl ThinkClose {
    /// The end of what a sampled request's lookup indexes: the prompt
    /// (before `request_start`), and once the request closed its
    /// reasoning, everything before that `</think>`, so the closed
    /// reasoning is a copy source while the live answer is not. Without a
    /// request start, the whole history.
    fn source_end(
        &mut self,
        tokens: &[i32],
        request_start: Option<usize>,
        think_end: Option<i32>,
    ) -> usize {
        let Some(request_start) = request_start.filter(|&start| start <= tokens.len()) else {
            return tokens.len();
        };
        let Some(think_end) = think_end else {
            return request_start;
        };
        if self.request_start != Some(request_start) || self.scanned > tokens.len() {
            *self = Self { request_start: Some(request_start), scanned: request_start, at: None };
        }
        if self.at.is_none() {
            while self.scanned < tokens.len() {
                if tokens[self.scanned] == think_end {
                    self.at = Some(self.scanned);
                    break;
                }
                self.scanned += 1;
            }
        }
        match self.at {
            Some(at) if at > request_start => at,
            _ => request_start,
        }
    }
}

/// The prompt's numbered lines (tool output such as `cat -n`) as an answer
/// copying them writes them: without their line numbers, retokenized
/// ([`strip_numbered_lines`], Gufo #2140). Greedy copies also look here; a
/// negative token separates blocks. Rebuilt from the session's tokens when
/// needed, so snapshots carry none of it (`view_lookup_`, `view_tokens_`).
#[derive(Debug, Default)]
struct LineView {
    lookup: PromptLookup,
    tokens: Vec<i32>,
    /// The session tokens scanned and the last of them: a history holding
    /// another token there was rewritten, and the view starts over.
    scanned: usize,
    last: i32,
}

impl LineView {
    /// `ClearLineView`.
    fn clear(&mut self) {
        self.lookup.clear();
        self.tokens.clear();
        self.scanned = 0;
        self.last = -1;
    }

    /// Adds the numbered blocks of the prompt part of `tokens` (before
    /// `request_start`, all of them without one) not scanned yet, through
    /// the tokenizer's `decode` and its encoding without special tokens
    /// (`ExtendLineView`).
    fn extend(
        &mut self,
        tokens: &[i32],
        request_start: Option<usize>,
        decode: impl Fn(&[TokenId]) -> Vec<u8>,
        encode: impl Fn(&[u8]) -> Vec<TokenId>,
    ) {
        let end = request_start.map_or(tokens.len(), |start| start.min(tokens.len()));
        if self.scanned > tokens.len()
            || (self.scanned != 0 && tokens[self.scanned - 1] != self.last)
        {
            self.clear();
        }
        if end <= self.scanned {
            return;
        }
        let range: Vec<TokenId> = tokens[self.scanned..end].iter().map(|&t| t as TokenId).collect();
        let blocks = strip_numbered_lines(&decode(&range));
        for block in &blocks {
            self.tokens.extend(encode(block).into_iter().map(|t| t as i32));
            self.tokens.push(-1);
        }
        self.scanned = end;
        self.last = tokens[end - 1];
        if !blocks.is_empty() {
            self.lookup.extend(&self.tokens, false);
        }
    }

    /// The view's match for a greedy context (`FindIn`). Before any neural
    /// draft (`chain` holds the anchor alone) a view copy only resumes one:
    /// a diff copying numbered lines marks each line, and a fresh view match
    /// there displaced better MTP drafts.
    fn find(
        &self,
        committed: &[i32],
        chain: &[i32],
        minimum: usize,
        require_resume: bool,
    ) -> lookup::Match {
        if self.tokens.is_empty() {
            return lookup::Match::default();
        }
        self.lookup.find_in(
            &self.tokens,
            committed,
            chain,
            minimum,
            |_| true,
            require_resume || chain.len() == 1,
        )
    }

    /// Appends the view's tokens from `start` to `chain`
    /// (`AppendViewLookup`): a copy ends with its block (at the separator),
    /// after `room` tokens, or with a token `stop` admits. The number
    /// appended, or `None` with fewer than `minimum` or no tokens available.
    fn copy(
        &self,
        start: usize,
        room: usize,
        minimum: usize,
        stop: impl Fn(i32) -> bool,
        chain: &mut Vec<i32>,
    ) -> Option<usize> {
        let source = self.tokens.get(start..).unwrap_or_default();
        let available = source.iter().take(room).take_while(|&&t| t >= 0).count();
        if available < minimum || available == 0 {
            return None;
        }
        let mut count = 0;
        while count < available {
            let token = source[count];
            count += 1;
            chain.push(token);
            if stop(token) {
                break;
            }
        }
        Some(count)
    }
}

/// Captures idle sessions without the model lock, on a transfer stream of
/// its own; other sessions may run meanwhile.
pub struct Snapshotter {
    saver: crate::snapshot::Saver,
    vocab: u32,
    concurrency: u32,
}

/// A session's context (`SessionSnapshot`): the session header, tokens,
/// logits and length policy on the host, and the executor's state either
/// borrowed (frozen on the device, append-only rows left in the session) or
/// as host bytes. Its payload is what [`Model::restore_snapshot`] and the
/// disk take.
pub struct SessionSnapshot {
    head: Vec<u8>,
    executor: Part,
}

enum Part {
    Host(Vec<u8>),
    Borrowed(Handle),
}

/// One session's decode step in a batch (`DecodeRequest`).
pub struct DecodeRequest<'a> {
    pub session: &'a mut Session,
    pub max_tokens: usize,
    pub sampler: &'a mut SamplerState,
    pub stop_at_eos: bool,
}

/// One session's appended token in a batch (`AdvanceRequest`).
pub struct AdvanceRequest<'a> {
    pub session: &'a mut Session,
    pub token: i32,
}

/// A batch request's progress (`BatchOutcome`).
#[derive(Default)]
struct Outcome {
    completed: bool,
    error: String,
    result: DecodeResult,
}

/// The work of one draft-verify cycle between preparation and verification
/// (`PendingDecode`).
struct PendingDecode {
    chain: Vec<i32>,
    proposals: Vec<Proposal>,
    base: u32,
    speculative: bool,
    sampled: bool,
    gpu_greedy: bool,
    gpu_verification: bool,
    width: usize,
    /// The chain stops after a proposal below its gate
    /// ([`PendingDecode::gate_stops`]).
    gated: bool,
    /// The greedy gate: [`policy::ALONE_GATE_PROBABILITY`] for a request
    /// decoding alone.
    gate: f32,
    /// Greedy and decoding alone (the gate is
    /// [`policy::ALONE_GATE_PROBABILITY`]).
    alone: bool,
    /// The head's probability of `draft`.
    draft_confidence: f32,
    draft_sampler: Option<SamplerState>,
    draft_rng: u64,
    candidates: MtpCandidates,
    draft: i32,
    /// This cycle drafts through the small head.
    draft_subset: bool,
    /// The length policy prices this sampled small-head cycle with its own
    /// cost curve.
    sampled_subset_cost: bool,
    /// The occupancy the length policy prices this cycle at; 0 keeps the
    /// configured concurrency.
    policy_concurrency: u32,
    /// A greedy cycle of a jointly planned batch: its observation may end
    /// the session's AR backoff.
    planned_greedy: bool,
    /// Trailing chain tokens copied by prompt lookup (after the MTP drafts),
    /// the committed index they were copied from (with `lookup_view` the
    /// index in the line view's tokens), and the copy budget, identical in
    /// isolated and batched execution and zero on a request's first
    /// speculative step.
    lookup: u32,
    lookup_start: usize,
    lookup_view: bool,
    lookup_cap: usize,
    /// The cycle may verify a chain of copies wider than the draft chains
    /// ([`Executor::forward_wide`]), and such a chain sets the session's
    /// copy width.
    wide: bool,
    /// Trailing chain tokens drafted from deterministic grammar prefixes,
    /// and their row budget, identical in isolated and batched execution
    /// (Gufo #1780).
    grammar_draft: u32,
    grammar_cap: usize,
    /// DFlash2 proposes this cycle's drafts ([`Model::d2_append`]); their
    /// positions' top-candidate probabilities feed the acceptance
    /// calibration.
    d2: bool,
    /// DFlash2 proposed drafts this cycle, verified or not: a cycle that
    /// verifies none still moves the long-run rate (Gufo #1836).
    d2_proposed: bool,
    /// An MTP session's backoff step that verifies grammar forced tokens:
    /// its kept tokens count as autoregressive tokens toward the length
    /// controller's retry (Gufo #1855).
    backoff: bool,
    d2_drafts: usize,
    d2_top: [f32; dflash2::MAX_DRAFT],
    /// The calibrated estimate that every DFlash2 draft survives, when
    /// grammar tokens follow them, and whether the last draft was the
    /// drafter's own choice rather than a grammar literal.
    d2_chain: f32,
    d2_free_last: bool,
    /// The session's first row in a batched pass (`DecodeBatchImpl`).
    batch_offset: u32,
}

impl Default for PendingDecode {
    fn default() -> Self {
        Self {
            chain: Vec::new(),
            proposals: Vec::new(),
            base: 0,
            speculative: false,
            sampled: false,
            gpu_greedy: false,
            gpu_verification: false,
            width: 0,
            gated: false,
            gate: policy::GATE_PROBABILITY,
            alone: false,
            draft_confidence: 1.0,
            draft_sampler: None,
            draft_rng: 0,
            candidates: MtpCandidates::default(),
            draft: 0,
            draft_subset: false,
            sampled_subset_cost: false,
            policy_concurrency: 0,
            planned_greedy: false,
            lookup: 0,
            lookup_start: 0,
            lookup_view: false,
            lookup_cap: 0,
            wide: false,
            grammar_draft: 0,
            grammar_cap: 0,
            d2: false,
            d2_proposed: false,
            backoff: false,
            d2_drafts: 0,
            d2_top: [0.0; dflash2::MAX_DRAFT],
            d2_chain: 1.0,
            d2_free_last: false,
            batch_offset: 0,
        }
    }
}

/// The longest visible context of the fused WMMA attention kernel for this
/// geometry, 0 for another one (`WmmaCausalAttentionContextLimit`): a compact
/// list entry keeps the block index below its membership bits.
fn wmma_context_limit(c: &Config) -> u32 {
    const MEMBER_SHIFT: u32 = 28;
    const RATIO: u32 = 4;
    // Flash-Next packs 24 query heads, Qwen4-35B-A3B 16, over two KV heads.
    if matches!(c.num_heads, 24 | 16)
        && (c.num_kv_heads, c.head_dim, c.compress_ratio) == (2, 256, RATIO)
    {
        (1 << MEMBER_SHIFT) * RATIO
    } else {
        0
    }
}

/// Whether a DFlash2 drafter can read `device`'s token embedding and
/// output head (`Model::Load`): Q8_0 rows of the model's hidden size.
pub fn dflash2_target(device: &DeviceModel) -> Result<(), String> {
    let (embd, head) = (&device.token_embd, &device.output);
    let hidden = device.config.hidden_size;
    if embd.format() != GgmlType::Q8_0
        || head.format() != GgmlType::Q8_0
        || embd.cols != hidden
        || head.cols != hidden
    {
        return Err("DFlash2 needs the Q8_0 token embedding and output head".into());
    }
    Ok(())
}

/// Whether `a` and `b` name one file (`std::filesystem::equivalent`).
fn same_file(a: &Path, b: &Path) -> bool {
    a == b
        || std::fs::canonicalize(a)
            .ok()
            .zip(std::fs::canonicalize(b).ok())
            .is_some_and(|(a, b)| a == b)
}

fn open_all(paths: &[PathBuf]) -> Result<Vec<Arc<MappedFile>>, String> {
    paths.iter().map(|p| MappedFile::open(p).map_err(|e| format!("{}: {e}", p.display()))).collect()
}

impl Model {
    pub fn load(path: &Path, options: ModelOptions) -> Result<Self, String> {
        let (Some(traits), Some(ops)) = (options.traits, options.ops) else {
            return Err("qwen4exp model traits and operators are required".into());
        };
        if options.decode_concurrency == 0 || options.decode_concurrency > 8 {
            return Err("decode concurrency must be between one and eight".into());
        }
        if options.max_draft_tokens == 0 {
            return Err("draft token limit must be positive".into());
        }
        if options.mtp_model_path.is_some() && options.dflash_model_path.is_some() {
            return Err("MTP and DFlash2 drafters are exclusive".into());
        }
        if (options.mtp_model_path.is_some() || options.dflash_model_path.is_some())
            && options.max_draft_tokens > MAX_DRAFT_TOKENS
        {
            return Err(format!(
                "{} MTP supports at most seven draft tokens",
                traits.display_name()
            ));
        }
        // The kernels' code objects load while the GGUF headers are read,
        // before the upload, not at their first launches in the first
        // request.
        let code_objects = CodeObjectLoad::start(move || {
            gufo_qwen4exp_kernels::load_code_objects()?;
            (ops.load_code_objects)()
        });
        let files = GgufFiles::open(path)?;
        let headers = files.parse()?;
        let mut tensors = ModelTensors::bind(&headers)?;
        traits.accepts_config(&tensors.config)?;
        traits.accepts_weights(&tensors, None)?;
        if let Some(scaling) = options.rope_scaling {
            validate_rope_scaling(&scaling, tensors.config.context_length)?;
            tensors.config.rope_scaling = scaling;
        }
        let c = &tensors.config;
        if options.max_context == 0 || options.max_context > c.max_context_length() {
            return Err(format!("context exceeds the model's {} tokens", c.max_context_length()));
        }
        // Sessions' K/V take pages as their rows are written, where the
        // device supports it (Gufo's demand-mapped state).
        gufo_hip::vmm::enable_demand_mapping();
        let sidecar = options.vision_model_path.clone().unwrap_or_default();
        let vision =
            Encoder::open(path, &sidecar, c.hidden_size).map_err(|e| e.message().to_string())?;
        let tokenizer = QwenTokenizer::from_gguf(&headers[0])?;
        // The token-shape table decodes the vocabulary once: at load, not
        // inside the first request's prompt lookup (Gufo #1655).
        let token_shapes = token_shapes(&tokenizer, c.vocab_size);
        let think_end = tokenizer.special("</think>").and_then(|t| i32::try_from(t).ok());
        let name = headers[0].string("general.name").map_or_else(
            || traits.display_name().into(),
            |s| String::from_utf8_lossy(s).into_owned(),
        );
        let ngram = match (&tensors.ple_table, c.ple_layer) {
            (Some(t), Some(_)) => {
                let shard = std::fs::File::open(&files.paths[t.shard])
                    .map_err(|e| format!("{}: {e}", files.paths[t.shard].display()))?;
                Some(Arc::new(NgramTable::open(
                    &shard,
                    t.offset as u64,
                    t.rows,
                    c.ple_head_dim,
                    t.ty,
                )?))
            }
            _ => None,
        };
        // An MTP block inside the model file binds from the trunk's headers
        // and uploads from its mappings: no second mapping (Gufo #1717).
        let mtp = match &options.mtp_model_path {
            Some(p) if same_file(p, path) => {
                let mtp = MtpTensors::bind(&headers, c)?;
                traits.accepts_weights(&tensors, Some(&mtp))?;
                Some((None, mtp))
            }
            Some(p) => {
                let mtp_files = GgufFiles::open(p)?;
                let mtp = MtpTensors::bind(&mtp_files.parse()?, c)?;
                traits.accepts_weights(&tensors, Some(&mtp))?;
                Some((Some(mtp_files), mtp))
            }
            None => None,
        };
        let expanded_q8_0 = tensors.layers.iter().map(|l| l.expanded_q8_0_tensors()).sum();
        let mapped = open_all(&files.paths)?;
        let stream = Stream::new().map_err(|e| format!("hipStreamCreate: {e}"))?;
        let device = match &mtp {
            Some((mtp_files, mtp)) => {
                let mtp_mapped = match mtp_files {
                    Some(mtp_files) => open_all(&mtp_files.paths)?,
                    None => mapped.clone(),
                };
                DeviceModel::upload(&stream, &tensors, &mapped, Some((mtp, &mtp_mapped)))?
            }
            None => DeviceModel::upload(&stream, &tensors, &mapped, None)?,
        };
        let mut device = device;
        let mut draft_specials = None;
        let mut draft_extension = DraftExtensionBits::default();
        let mut d2_specials = None;
        let dflash_path = options.dflash_model_path.clone();
        let draft_prefix = traits.draft_vocab_prefix();
        if (mtp.is_some() || dflash_path.is_some()) && device.output.rows > draft_prefix {
            let mut specials: Vec<i32> = tokenizer
                .special_ids()
                .filter(|&id| id >= draft_prefix && id < device.output.rows)
                .map(|id| id as i32)
                .collect();
            specials.sort_unstable();
            specials.dedup();
            // A vocabulary with more special tokens than table rows drafts
            // over the full head.
            if specials.len() < DRAFT_VOCAB_EXTRA_ROWS as usize && mtp.is_none() {
                // DFlash2 (`Dflash2::open`'s prefix): the drafter keeps the
                // tables.
                d2_specials = Some(specials);
            } else if specials.len() < DRAFT_VOCAB_EXTRA_ROWS as usize {
                // MTP: a request's table also takes each draft vocabulary
                // extension group once the request commits one of the
                // group's triggers (Gufo #1872).
                let rows = device.output.rows;
                let groups = traits.draft_extension(&tokenizer, draft_prefix, rows).groups;
                let (bits, groups) = DraftExtensionBits::new(groups, rows as usize)?;
                device.set_draft_vocab(&stream, draft_prefix, specials.clone(), groups)?;
                draft_specials = Some(specials);
                draft_extension = bits;
            }
        }
        drop(stream);
        // The drafter's capture layers and feature configure the executor,
        // which the drafter's scratch then follows onto its stream.
        let spec = match &dflash_path {
            Some(path) => {
                dflash2_target(&device)?;
                let target = dflash2::Target {
                    width: c.hidden_size,
                    layers: c.num_layers,
                    vocab: c.vocab_size,
                };
                Some(dflash2::Spec::read(path, target)?)
            }
            None => None,
        };
        let max_batch = (WIDE_PREFILL_CHUNK_TOKENS + PREFILL_TAIL_TOKENS).min(options.max_context);
        let max_logit_rows = if mtp.is_some() || dflash_path.is_some() {
            max_batch.min(options.max_draft_tokens + 1)
        } else {
            1
        };
        let max_speculative = max_logit_rows;
        // Without a drafter, sessions still verify grammar forced tokens.
        // Their snapshots, cache identity and hidden rows keep
        // `max_speculative` 1.
        let (max_logit_rows, max_verify) = if max_logit_rows == 1 {
            let rows = max_batch.min(GRAMMAR_VERIFY_ROWS);
            (rows, rows)
        } else {
            (max_logit_rows, 0)
        };
        let lora = LoraBase::new(
            traits.display_name(),
            traits.text_lora_sites(),
            &headers[0],
            &tensors,
            &device,
        );
        let device = Arc::new(device);
        let executor = Executor::new(
            Arc::clone(&device),
            ngram,
            Options {
                ops,
                max_batch,
                narrow_batch: prefill_through_capacity(options.max_context),
                max_logit_rows,
                max_speculative,
                max_verify,
                max_context: options.max_context,
                dflash2_layers: spec.map_or([0; 5], |s| s.target_layers),
                dflash2_mixed: spec.is_some_and(|s| s.feature == dflash2::Feature::MixedRead),
                bf16_prefill_residual: traits.bf16_prefill_residual(),
            },
        )?;
        // The drafter's scratch belongs to the executor's stream, where its
        // passes run.
        let dflash = match &dflash_path {
            Some(path) => {
                let prefix = if d2_specials.is_some() { draft_prefix } else { 0 };
                Some(Dflash2::open(executor.stream(), path, device, prefix)?)
            }
            None => None,
        };
        let snapshots = Snapshotter {
            saver: executor.saver()?,
            vocab: executor.config().vocab_size,
            concurrency: options.decode_concurrency,
        };
        code_objects.wait().map_err(|e| format!("Flash-Next kernel code objects: {e}"))?;
        Ok(Self {
            options,
            traits,
            draft_prefix,
            snapshots,
            name,
            tokenizer,
            executor,
            batch_policy: BatchController::new(traits.mtp_costs()),
            lora,
            lora_model: DeviceLoraModel::new(),
            adapted_batch_policy: SelectionFeedback::new(BatchController::new(traits.mtp_costs())),
            vision,
            draft_specials,
            draft_extension,
            dflash,
            d2_specials,
            expanded_q8_0,
            dflash2_load: spec.map(|s| s.info()),
            batch_fallbacks: Arc::default(),
            token_shapes,
            think_end,
        })
    }

    /// Batches that fell back to one session at a time after failing
    /// ([`Model::decode_batch`], [`Model::evaluate_batch`]), readable without
    /// the model's lock.
    pub fn batch_fallback_log(&self) -> Arc<BatchFallbackLog> {
        Arc::clone(&self.batch_fallbacks)
    }

    /// Keeps the n-gram table resident when its storage is slow and the host
    /// holds it with `host_needed` bytes to spare
    /// ([`crate::ngram::choose_ngram_placement`]) (`PlaceNgramTable`, Gufo
    /// #1901). Returns the load line `event=ngram_table` and whether it is
    /// a warning (slow storage without room, or a failed load). Once after
    /// load, before any session exists.
    pub fn place_ngram_table(&mut self, host_needed: u64) -> Option<(bool, String)> {
        use std::fmt::Write as _;
        let ngram = self.executor().core.ngram.clone().filter(|t| !t.resident())?;
        let storage = ngram.describe_storage();
        let table_bytes = ngram.encoded_bytes();
        let available = gufo_mem::host_available_bytes();
        let placement = crate::ngram::choose_ngram_placement(
            &storage,
            table_bytes,
            available,
            host_needed,
            crate::ngram::SLOW_NGRAM_STORAGE_LATENCY,
        );
        let mut line = format!(
            "event=ngram_table device={} medium={}",
            storage.storage.device,
            storage.storage.medium.name()
        );
        if let Some(probe) = storage.probe {
            let _ = write!(
                line,
                " probe_median_us={} probe_reads={}",
                probe.median.as_micros(),
                probe.reads
            );
        }
        let _ = write!(
            line,
            " table_bytes={table_bytes} host_available_bytes={available} \
             host_needed_bytes={host_needed} reason={}",
            placement.reason
        );
        if !placement.resident {
            // On slow storage without room, say what keeps the table on disk.
            return Some((placement.reason == "no_room", format!("{line} resident=false")));
        }
        let start = std::time::Instant::now();
        Some(match ngram.load_resident() {
            Ok(()) => {
                (false, format!("{line} resident=true load_ms={}", start.elapsed().as_millis()))
            }
            Err(error) => (true, format!("{line} resident=false error=\"{error}\"")),
        })
    }

    /// The DFlash2 drafter's metadata and the defaults that apply to it, as
    /// the load line `gufo.dflash2` reports them (Gufo #2110).
    pub fn dflash2_load_line(&self) -> Option<&str> {
        self.dflash2_load.as_deref()
    }

    /// Trunk tensors the official GGUF keeps in F32 but this artifact stores
    /// as Q8_0 ([`crate::weights::LayerRefs::expanded_q8_0_tensors`]). The
    /// official MTP sidecar ships its inject as Q8_0, so the draft block is
    /// not counted.
    pub fn expanded_q8_0_tensors(&self) -> usize {
        self.expanded_q8_0
    }

    /// The vision encoder, when a sidecar was found.
    pub fn vision_encoder(&self) -> Option<&Arc<Encoder>> {
        self.vision.as_ref()
    }

    /// Installs a request's image prompt (`None` for text) on the session
    /// (`Session::ConfigureVision`): other images than the session consumed
    /// reset its context; images after the computed context may be new.
    pub fn configure_vision(
        &mut self,
        s: &mut Session,
        prompt: Option<Arc<Prompt>>,
    ) -> Result<(), String> {
        let count = s.tokens.len();
        let identity = prompt.as_ref().map_or(&[][..], |p| p.identity_for_prefix(count));
        if count != 0 && identity != s.image_identity(count) {
            self.reset(s);
        }
        let was_valid = s.valid;
        s.valid = false;
        self.executor.configure_vision(&mut s.native, prompt.clone(), self.vision.clone())?;
        s.image_prompt = prompt;
        s.valid = was_valid;
        Ok(())
    }

    pub fn tokenize(&self, text: &str) -> Vec<i32> {
        self.tokenizer.encode(text).into_iter().map(|t| t as i32).collect()
    }

    pub fn decode(&self, tokens: &[i32]) -> Vec<u8> {
        let ids: Vec<TokenId> = tokens.iter().map(|&t| t as TokenId).collect();
        self.tokenizer.decode(&ids)
    }

    pub fn tokenizer(&self) -> &QwenTokenizer {
        &self.tokenizer
    }

    /// Whether the token's text contains a line break
    /// (`IsLineBreakToken`).
    pub fn is_line_break_token(&self, token: i32) -> bool {
        self.token_shape(token) & 1 != 0
    }

    /// Whether the token's text is only spaces and tabs (`IsBlankToken`).
    pub fn is_blank_token(&self, token: i32) -> bool {
        self.token_shape(token) & 2 != 0
    }

    fn token_shape(&self, token: i32) -> u8 {
        usize::try_from(token).ok().and_then(|t| self.token_shapes.get(t)).copied().unwrap_or(0)
    }

    /// `Model::IsStopToken`: the tokenizer's EOS or `<|endoftext|>`.
    pub fn is_stop_token(&self, token: i32) -> bool {
        let stops = self.tokenizer.stop_tokens();
        u32::try_from(token).is_ok_and(|token| stops.contains(token))
    }

    pub fn vocab_size(&self) -> u32 {
        self.executor.config().vocab_size
    }

    /// The chunk of a narrow prefill pass that does not finish its prompt
    /// (`PrefillCapacity`).
    pub fn prefill_capacity(&self) -> u32 {
        PREFILL_CHUNK_TOKENS.min(self.options.max_context)
    }

    /// The widest narrow prefill pass: a remainder up to this long finishes
    /// in one narrow pass (`PrefillThroughCapacity`).
    pub fn prefill_through_capacity(&self) -> u32 {
        prefill_through_capacity(self.options.max_context)
    }

    /// How prompt steps are cut into passes: shareable, so the runner plans
    /// its steps without the model lock.
    pub fn prefill_steps(&self) -> PrefillSteps {
        PrefillSteps {
            chunk: self.prefill_capacity() as usize,
            through: self.prefill_through_capacity() as usize,
            max_batch: self.executor.max_batch() as usize,
            wide: self.executor.wide_passes(),
        }
    }

    /// Rows the next prompt step over `remaining` tokens may take under a
    /// scheduler budget of `budget` ([`PrefillSteps::step_capacity`]).
    pub fn step_capacity(&self, remaining: usize, budget: usize) -> usize {
        self.prefill_steps().step_capacity(remaining, budget)
    }

    /// The through capacity of that step ([`PrefillSteps::step_through`]).
    pub fn step_through(&self, remaining: usize, budget: usize) -> usize {
        self.prefill_steps().step_through(remaining, budget)
    }

    /// The pass widths the cache plans prompt captures around
    /// ([`PrefillSteps::planned_through`]).
    pub fn planned_through(&self) -> usize {
        self.prefill_steps().planned_through()
    }

    pub fn planned_chunk(&self) -> usize {
        self.prefill_steps().planned_chunk()
    }

    /// The widest single pass at the current pass width (`PassThrough`).
    pub fn pass_through(&self) -> usize {
        self.prefill_steps().pass_through()
    }

    /// The chunk a pass that does not finish its prompt takes at the current
    /// pass width (`PassChunk`).
    pub fn pass_chunk(&self) -> usize {
        self.prefill_steps().pass_chunk()
    }

    /// Frees the wide pass scratch (`ReleaseWidePasses`); decode steps and
    /// the idle scheduler call it.
    pub fn release_wide_passes(&mut self) {
        self.executor.release_wide_passes();
    }

    pub fn max_context(&self) -> u32 {
        self.options.max_context
    }

    pub fn has_mtp(&self) -> bool {
        self.executor.has_mtp()
    }

    /// A DFlash2 drafter is attached (`HasDflash2`).
    pub fn has_dflash2(&self) -> bool {
        self.dflash.is_some()
    }

    /// A DFlash2 session's cached window bytes (`WindowBytes`), zero
    /// without a drafter.
    pub fn dflash2_window_bytes(&self) -> usize {
        self.dflash.as_ref().map_or(0, Dflash2::window_bytes)
    }

    pub fn decode_concurrency(&self) -> u32 {
        self.options.decode_concurrency
    }

    /// The model this engine runs ([`ModelOptions::traits`]).
    pub fn traits(&self) -> &'static dyn ModelTraits {
        self.traits
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn config(&self) -> &Config {
        self.executor.config()
    }

    pub fn executor(&mut self) -> &mut Executor {
        &mut self.executor
    }

    pub fn resident_bytes(&self) -> usize {
        self.executor.resident_bytes()
    }

    /// The demand-mapped part of a session's state, in the pages its regions
    /// charge (`DemandMappedBytes`); 0 without demand mapping.
    pub fn demand_mapped_bytes(&self, mode: SessionMode, context: u32) -> usize {
        self.executor.demand_mapped_bytes(mode, context)
    }

    /// Most rows a wide copy verification covers now
    /// ([`Executor::max_copy_rows`]).
    pub fn max_copy_rows(&self) -> u32 {
        self.executor.max_copy_rows()
    }

    /// Narrows wide copy verification until `sessions` sessions of `context`
    /// rows fit beside its rollback rows, before any session is created
    /// (`FitCopyRows`): each eight rows past the first take rollback rows of
    /// their own, which must not cost a session the ordinary width leaves
    /// room for.
    pub fn fit_copy_rows(&mut self, sessions: usize, mode: SessionMode, context: u32) {
        let Ok((free, _)) = gufo_hip::device_memory() else {
            return;
        };
        if mode != SessionMode::Speculative || !self.executor.speculative() {
            return;
        }
        let rows = select_copy_rows(WIDE_ROWS, |rows| {
            self.executor.limit_copy_rows(rows);
            match free.checked_sub(self.deferred_scratch_bytes()) {
                None | Some(0) => CopyRowFit::REFUSED,
                Some(capacity) => CopyRowFit::new(
                    sessions.max(1),
                    self.session_bytes(mode, context),
                    self.demand_mapped_bytes(mode, context),
                    capacity,
                ),
            }
        });
        self.executor.limit_copy_rows(rows);
    }

    /// Worst-case private device state, the configured rollback cap
    /// included: rollback rows for the longest verification, drafts in a
    /// speculative session, grammar forced tokens in an autoregressive one
    /// (Gufo #1855).
    pub fn session_bytes(&self, mode: SessionMode, context: u32) -> usize {
        let depth = self.executor.options().max_verify - 1;
        let drafter = match &self.dflash {
            Some(dflash) if mode == SessionMode::Speculative => dflash.state_bytes(),
            _ => 0,
        };
        self.executor.session_bytes(mode, context, depth) + drafter
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Steps without wide passes (no demand mapping, or a context at most
    /// one narrow pass wide), and the plans a wide executor makes for them.
    #[test]
    fn steps_cut_prompts_as_gufo_does() {
        let narrow = PrefillSteps { chunk: 4096, through: 4224, max_batch: 4224, wide: None };
        // A remainder within the through capacity finishes in one pass.
        assert_eq!(narrow.step_capacity(4224, 100_000), 4224);
        assert_eq!(narrow.step_capacity(4225, 100_000), 4096);
        assert_eq!(narrow.step_through(100_000, 100_000), 4224);
        assert_eq!(narrow.pass_through(), 4224);
        assert_eq!(narrow.pass_chunk(), 4096);
        assert_eq!(narrow.planned_through(), 4224);
        assert_eq!(narrow.planned_chunk(), 4096);
        // An executor with wide passes plans around the widest ones; until it
        // holds their scratch, passes stay narrow.
        let wide = PrefillSteps {
            max_batch: (WIDE_PREFILL_CHUNK_TOKENS + PREFILL_TAIL_TOKENS) as usize,
            ..narrow.clone()
        };
        assert_eq!(wide.planned_through(), 14_336);
        assert_eq!(wide.planned_chunk(), 14_208);
        assert_eq!(wide.pass_through(), 4224);
        assert_eq!(wide.pass_chunk(), 4096);
        assert_eq!(prefill_through_capacity(6145), 4224);
        assert_eq!(prefill_through_capacity(2048), 2048);
    }

    /// A sampled request's lookup source (`SampledLookupSourceEnd`, Gufo
    /// #1814): the prompt until the request closes its reasoning, then
    /// everything before that `</think>`; the whole history without a
    /// request start; the prompt without a `</think>` token; a new request
    /// scans afresh.
    #[test]
    fn closed_reasoning_ends_the_sampled_lookup_source() {
        const END: i32 = 9;
        let mut close = ThinkClose::default();
        let mut tokens = vec![1, 2, 3, 4];
        assert_eq!(close.source_end(&tokens, None, Some(END)), 4);
        assert_eq!(close.source_end(&tokens, Some(5), Some(END)), 4);
        assert_eq!(close.source_end(&tokens, Some(2), None), 2);
        assert_eq!(close.source_end(&tokens, Some(2), Some(END)), 2);
        tokens.extend([5, 6]);
        assert_eq!(close.source_end(&tokens, Some(2), Some(END)), 2);
        tokens.extend([END, 7, END, 8]);
        assert_eq!(close.source_end(&tokens, Some(2), Some(END)), 6);
        tokens.push(10);
        assert_eq!(close.source_end(&tokens, Some(2), Some(END)), 6);
        // `</think>` right at the request start closes nothing new.
        assert_eq!(close.source_end(&tokens, Some(6), Some(END)), 6);
        // A later request scans from its own start.
        assert_eq!(close.source_end(&tokens, Some(7), Some(END)), 8);
        // A history cut below the scan restarts it.
        tokens.truncate(3);
        tokens.extend([5, 6, END]);
        assert_eq!(close.source_end(&tokens, Some(7), Some(END)), 6);
        assert_eq!(close.source_end(&tokens, Some(1), Some(END)), 5);
    }

    fn byte_tokens(text: &str) -> Vec<i32> {
        text.bytes().map(i32::from).collect()
    }

    /// A tokenizer of one token per byte.
    fn extend_bytes(view: &mut LineView, tokens: &[i32], request_start: Option<usize>) {
        view.extend(
            tokens,
            request_start,
            |range| range.iter().map(|&t| t as u8).collect(),
            |text| text.iter().map(|&b| TokenId::from(b)).collect(),
        );
    }

    const FILE: &str = "fn main() {\n    let total = compute(1, 2);\n    println!(\"{total}\");\n}";

    fn numbered(text: &str) -> String {
        text.lines().enumerate().map(|(i, line)| format!("{:6}\t{line}\n", i + 1)).collect()
    }

    /// Gufo #2140: an answer rewriting numbered tool output copies it from
    /// the view without the line numbers, further than the prompt's own
    /// lines match, and each copy ends with its block; with the anchor alone
    /// a view copy only resumes one.
    #[test]
    fn numbered_prompt_lines_are_copied_without_their_numbers() {
        let mut tokens = byte_tokens(&format!("Tool result:\n{}Rewrite it.\n", numbered(FILE)));
        let request_start = tokens.len();
        let mut view = LineView::default();
        view.lookup.begin_request();
        assert!(!view.lookup.step(request_start), "a request's first step copied");
        extend_bytes(&mut view, &tokens, Some(request_start));
        let mut expected = byte_tokens(FILE);
        expected.push(-1);
        assert_eq!(view.tokens, expected);
        let mut plain = PromptLookup::default();
        plain.begin_request();
        let _ = plain.step(request_start);

        tokens.extend(byte_tokens("fn main() {\n    let tot"));
        plain.extend(&tokens, false);
        extend_bytes(&mut view, &tokens, Some(request_start));
        assert_eq!(view.tokens, expected, "the answer joined the view");
        let chain = byte_tokens("al");
        let own = plain.find(&tokens, &chain, lookup::MIN_MATCH, false);
        let viewed = view.find(&tokens, &chain, lookup::MIN_MATCH, false);
        assert_eq!((own.length, viewed.length, viewed.start), (13, 25, 25));
        let mut copied = chain.clone();
        assert_eq!(view.copy(viewed.start, 16, 1, |_| false, &mut copied), Some(16));
        assert_eq!(copied[2..], byte_tokens(" = compute(1, 2)"));
        let mut copied = chain.clone();
        let rest = " = compute(1, 2);\n    println!(\"{total}\");\n}";
        assert_eq!(view.copy(viewed.start, 100, 1, |_| false, &mut copied), Some(rest.len()));
        assert_eq!(copied[2..], byte_tokens(rest), "the copy crossed its block's end");
        let mut copied = Vec::new();
        assert_eq!(
            view.copy(viewed.start, 100, 1, |t| t == i32::from(b'('), &mut copied),
            Some(11)
        );
        assert_eq!(view.copy(view.tokens.len() - 3, 100, 3, |_| false, &mut copied), None);

        // The anchor alone needs a copy to resume.
        let anchor = byte_tokens("a");
        assert_eq!(view.find(&tokens, &anchor, lookup::MIN_MATCH, false).length, 0);
        view.lookup.observe(viewed.start - 2, 4, 2);
        let resumed = view.find(&tokens, &anchor, lookup::MIN_MATCH, false);
        assert_eq!((resumed.length, resumed.start), (24, 24));
    }

    /// The view follows the prompt part of the history: a later prompt
    /// adds its numbered blocks after the earlier ones, and a rewritten or
    /// shortened history rebuilds the view (no snapshot state).
    #[test]
    fn the_line_view_follows_the_history() {
        let mut tokens = byte_tokens(&numbered("a\nb\nc"));
        let mut view = LineView::default();
        extend_bytes(&mut view, &tokens, None);
        let first = [byte_tokens("a\nb\nc"), vec![-1]].concat();
        assert_eq!(view.tokens, first);
        let request_start = tokens.len();
        tokens.extend(byte_tokens("answer\n"));
        tokens.extend(byte_tokens("1: x\n2: y\n3: z\n"));
        extend_bytes(&mut view, &tokens, Some(request_start));
        assert_eq!(view.tokens, first, "the answer was scanned");
        extend_bytes(&mut view, &tokens, None);
        let both = [first.clone(), byte_tokens("x\ny\nz"), vec![-1]].concat();
        assert_eq!(view.tokens, both);
        assert_eq!(view.scanned, tokens.len());
        // The same length with another last scanned token starts over.
        let last = tokens.len() - 1;
        tokens[last] = i32::from(b' ');
        extend_bytes(&mut view, &tokens, None);
        let rewritten = [first, byte_tokens("x\ny\nz "), vec![-1]].concat();
        assert_eq!(view.tokens, rewritten, "the view kept the old history");
        tokens.truncate(4);
        extend_bytes(&mut view, &tokens, None);
        assert!(view.tokens.is_empty() && view.scanned == 4);
        let anchor_and_draft = byte_tokens("ab");
        assert_eq!(view.find(&tokens, &anchor_and_draft, 1, false).length, 0);
    }
}
