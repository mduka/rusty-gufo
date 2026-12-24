//! A `qwen4exp` model as an LLM engine of the host's runner
//! (`gufo-engine-runner`), which serves it: prompt sync in the model's own
//! passes with layer groups and in-pass checkpoints read as views, MTP or
//! DFlash2 cycles (drafts, prompt lookup, batched verification) as the
//! rounds of every decode, the vision encoder inside the passes, and the
//! inventory of the continuation layout ([`Layout`]).
//!
//! The inventory names C++'s components in C++'s order with their
//! descriptors, layout version and the adapter's part of the identity, so a
//! checkpoint is one of Gufo's `ContinuationAdapter`: pooled indexer rows
//! count blocks of the compression ratio and the draft block's rows lag the
//! trunk (rows of counters of their own), the raw indexer ring and the draft
//! residual are assembled from device pieces with zeros past what is valid,
//! and a capture first applies the recurrent state a chained decode pass
//! left. Missing in the contract, and what the engine does instead:
//!
//! - Keys converted to the native rotation on capture under dynamic YaRN
//!   (Gufo's `CopyNativeKeys`): the state offers no device rows of keys a
//!   YaRN factor rotates; it converts them on the model's stream and reads
//!   them on the host, synchronously ([`EngineState::read_host`]), the
//!   bytes Gufo's adapter copies. A step that changes the factor
//!   rewrites every key row, below the frontier too, which the host's guard
//!   does not cover: with dynamic YaRN the state lends no rows.
//! - Views of executor-owned storage: an in-pass checkpoint's convolution,
//!   recurrent and PLE state and its kept trunk rows lie in the executor's
//!   checkpoint storage, behind the model's lock; the state reads them on
//!   the host, synchronously ([`EngineState::read_host`]), the same bytes.
//!   The kept trunk rows of the live session take that path too, since the
//!   component reads as zeros past them.
//! - Shared restores (a checkpoint's pages mapped into the session, Gufo
//!   #1308): restores copy every row.
//! - A read-ahead hint apart from lookahead: a step reads the n-gram rows
//!   of the tokens the host's lookahead names ([`EngineInfo::lookahead_rows`]).
//! - Scratch apart from the states: the first batched decode's deferred
//!   scratch, which Gufo leaves out of the state capacity, is not claimed.

use std::convert::Infallible;
use std::ops::Range;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, TryLockError};

use gufo_cache::{ComponentKind, CostEstimate};
use gufo_core::json_constraint::ToolFormat;
use gufo_core::qwen_tokenizer::QwenTokenizer;
use gufo_core::sampling::{SamplerState, TokenLogprobs, collect_logprobs};
use gufo_core::text::lora::{TextAdapterKind, TextLoraRegistration, TextLoraSelection};
use gufo_core::text::{
    self, BatchFallbackLog, BatchFallbacks, CancellationCheck, ChatRequest,
    ContinuationInputPrefix, Error, InitialOutputState, PromptContext, ReasoningTags, Result,
    TextPreparedPrompt, TextRunnerNgramRows, Token,
};
use gufo_engine_runner::EngineRunner;
use gufo_ext_llm::{
    Concurrency, DecodeLane, Encode, Engine, EngineInfo, EngineLora, EngineResources, EngineState,
    FrontierRow, ImageInput, ImagePrompt, ImageSpan, InPassCheckpoints, Inventory, NO_HEAD,
    PassInput, PassProgress, Piece, PieceMut, PromptFormat, Round, RoundLane, Speculation,
    Tokenizer,
};
use gufo_hip::{
    DeviceBuffer, DeviceProbe, DeviceProbeStatus, DeviceSlice, DeviceSliceMut, F16, Stream,
};
use gufo_mem::StateAccount;
use gufo_qwen::chat_template::{
    Dialect, render_and_tokenize, render_request_for, request_options_for, request_tools,
};
use gufo_qwen::vision::{
    Encoder, ImageCache, ImageContext, count_request_tokens_with, prepare_request_with,
};

use crate::checkpoint::{MAX_PASS_CHECKPOINTS, PrefillCheckpoint};
use crate::continuation::{Layout, Part, decode_metadata, encode_metadata};
use crate::dflash2::{self, WindowHeader};
use crate::engine::{
    AdvanceRequest, DecodeRequest, DecodeResult, Model, PausedSync, PrefillSteps, ReachedBoundary,
    SNAPSHOT_PAYLOAD_VERSION, Session, Snapshotter, SpeculativeStats, SyncProgress,
};
use crate::executor::SessionMode;
use crate::model_traits::ModelTraits;
use crate::runner::{Loaded, MAX_BATCH_WIDTH, MAX_PREFILL_LAYER_GROUPS, RunnerOptions, load_model};
use crate::state::{self, AttentionState};
use gufo_qwen4exp_kernels::Qwen4expOps;

/// The parts the inventory names a session's components by; the layer is
/// the model's layer index, zero for the others.
mod parts {
    pub const TOKENS: u32 = 1;
    pub const LOGITS: u32 = 2;
    pub const CONVOLUTION: u32 = 3;
    pub const RECURRENT: u32 = 4;
    pub const PLE_HISTORY: u32 = 5;
    pub const KEY: u32 = 6;
    pub const VALUE: u32 = 7;
    pub const POOLED_KEYS: u32 = 8;
    pub const RAW_KEYS: u32 = 9;
    pub const DRAFT_KEY: u32 = 10;
    pub const DRAFT_VALUE: u32 = 11;
    pub const DRAFT_POOLED_KEYS: u32 = 12;
    pub const DRAFT_RAW_KEYS: u32 = 13;
    pub const DRAFT_RESIDUAL: u32 = 14;
    pub const KEPT_HIDDEN: u32 = 15;
    pub const DRAFT_WINDOW: u32 = 16;
}

/// The counts a state's rows follow besides its position
/// ([`Inventory::counted_append_rows`]).
mod counters {
    /// The trunk's pooled indexer blocks.
    pub const BLOCKS: u32 = 1;
    /// The draft block's rows, which lag the trunk's.
    pub const DRAFT: u32 = 2;
    /// The draft block's pooled indexer blocks.
    pub const DRAFT_BLOCKS: u32 = 3;
}

/// The layout version of every component (`ContinuationLayout`).
const LAYOUT_VERSION: u32 = 1;

fn part_id(part: Part) -> u32 {
    match part {
        Part::Tokens => parts::TOKENS,
        Part::Logits => parts::LOGITS,
        // The engine encodes the metadata; its part is never asked for.
        Part::Metadata => 0,
        Part::Convolution => parts::CONVOLUTION,
        Part::Recurrent => parts::RECURRENT,
        Part::PleHistory => parts::PLE_HISTORY,
        Part::Key => parts::KEY,
        Part::Value => parts::VALUE,
        Part::PooledKeys => parts::POOLED_KEYS,
        Part::RawKeys => parts::RAW_KEYS,
        Part::DraftKey => parts::DRAFT_KEY,
        Part::DraftValue => parts::DRAFT_VALUE,
        Part::DraftPooledKeys => parts::DRAFT_POOLED_KEYS,
        Part::DraftRawKeys => parts::DRAFT_RAW_KEYS,
        Part::DraftResidual => parts::DRAFT_RESIDUAL,
        Part::KeptHidden => parts::KEPT_HIDDEN,
        Part::DraftWindow => parts::DRAFT_WINDOW,
    }
}

/// Keys a dynamic YaRN factor rotates.
fn rotated_keys(part: u32) -> bool {
    matches!(part, parts::KEY | parts::POOLED_KEYS | parts::DRAFT_KEY | parts::DRAFT_POOLED_KEYS)
}

/// What Gufo's continuation adapter appends to the model's identity
/// (`ContinuationAdapter`'s constructor): private components attest the target
/// checkpoint boundary, then the payload version, the context, the drafter
/// (0: none, 1: MTP, 2: DFlash2, whose components are the autoregressive
/// ones and its window), the verification rows, the narrow prefill chunk
/// and the cost model's concurrency.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct LayoutIdentity {
    context: u32,
    drafter: u32,
    max_speculative: u32,
    prefill_capacity: u32,
    decode_concurrency: u32,
}

/// The inventory of `layout`, component for component: append rows for the
/// token history and every K, V and pooled-key component, the pooled keys
/// and the draft block's rows counted on their own; the metadata the state
/// encodes; the raw indexer rings and the draft residual assembled from
/// pieces; private blocks for the rest.
fn inventory(layout: &Layout, identity: LayoutIdentity) -> Inventory {
    let mut inventory = Inventory::new(layout.context(), LAYOUT_VERSION);
    for c in layout.components() {
        let d = &c.descriptor;
        let (part, layer) = (part_id(c.part), c.layer);
        let (row, chunk) = (d.row_bytes, d.rows_per_chunk);
        match c.part {
            Part::Metadata => inventory.engine_metadata(d.state_bytes),
            Part::RawKeys | Part::DraftRawKeys | Part::DraftResidual => {
                inventory.private_pieces(part, layer, d.state_bytes)
            }
            Part::PooledKeys => {
                inventory.counted_append_rows(part, layer, row, chunk, counters::BLOCKS)
            }
            Part::DraftKey | Part::DraftValue => {
                inventory.counted_append_rows(part, layer, row, chunk, counters::DRAFT)
            }
            Part::DraftPooledKeys => {
                inventory.counted_append_rows(part, layer, row, chunk, counters::DRAFT_BLOCKS)
            }
            _ if d.kind == ComponentKind::PrivateState => {
                inventory.private(part, layer, d.state_bytes)
            }
            _ => inventory.append_rows(part, layer, row, chunk),
        };
    }
    inventory
        .identify(2)
        .identify(SNAPSHOT_PAYLOAD_VERSION)
        .identify(identity.context)
        .identify(identity.drafter)
        .identify(identity.max_speculative)
        .identify(identity.prefill_capacity)
        .identify(identity.decode_concurrency);
    inventory
}

/// The restore costs (`Cost`): a fixed least-squares fit of the retained
/// gfx1151 depth sweep (Gufo's BENCHMARKS.md of this model); the restore
/// rates are shared measured hardware controls; DFlash2 sessions take the
/// autoregressive fit. Diagnostic only (`event=cost_estimate`).
fn cost(mtp: bool) -> CostEstimate {
    let (d, e) =
        if mtp { (0.000591766466, 0.000067029640) } else { (0.000573457239, 0.000058015348) };
    CostEstimate { d, e, ram_bytes_per_second: 96e9, disk_bytes_per_second: 3.3e9 }
}

/// Prompt tokens one prefill step takes from `offset` (`StepTokens`): at
/// most `budget`, `remaining` and `capacity`. A step the capacity ends
/// before the prompt stops on a selection block (`alignment`), as the pool
/// ends budget-limited ones, so the next step continues the prompt exactly
/// from an unaligned reused frontier too.
fn step_tokens(
    offset: usize,
    budget: usize,
    remaining: usize,
    capacity: usize,
    alignment: usize,
) -> usize {
    let mut count = budget.min(remaining).min(capacity);
    let over = (offset + count) % alignment.max(1);
    if count < remaining && count > over {
        count -= over;
    }
    count
}

fn runtime(message: String) -> Error {
    Error::runtime(message)
}

fn lock(model: &Mutex<Model>) -> MutexGuard<'_, Model> {
    model.lock().unwrap_or_else(PoisonError::into_inner)
}

fn engine_token(name: &str, token: Token) -> Result<i32> {
    i32::try_from(token)
        .map_err(|_| Error::invalid(format!("{name} token ID exceeds engine range")))
}

fn engine_tokens(name: &str, tokens: &[Token]) -> Result<Vec<i32>> {
    tokens.iter().map(|&t| engine_token(name, t)).collect()
}

/// Bytes `[offset, offset + out.len())` of `values` as little-endian F32:
/// whole values in one pass, as Gufo's `memcpy` of the host piece, a
/// partial value at either end byte by byte.
fn f32_bytes(values: &[f32], offset: usize, out: &mut [u8]) {
    let mut at = offset;
    let mut out = out;
    let within = at % 4;
    if within != 0 && !out.is_empty() {
        let take = (4 - within).min(out.len());
        out[..take].copy_from_slice(&values[at / 4].to_le_bytes()[within..within + take]);
        at += take;
        out = &mut out[take..];
    }
    let (words, tail) = out.as_chunks_mut::<4>();
    let first = at / 4;
    let last = first + words.len();
    for (word, value) in words.iter_mut().zip(&values[first..last]) {
        *word = value.to_le_bytes();
    }
    if !tail.is_empty() {
        tail.copy_from_slice(&values[last].to_le_bytes()[..tail.len()]);
    }
}

/// A frontier's counts (the floors of `BeforeWrite`): trunk rows and pooled
/// blocks, draft rows and draft blocks.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct Counts {
    target: u32,
    blocks: u32,
    draft: u32,
    draft_blocks: u32,
}

impl Counts {
    /// The count of `counter`; counter zero is the position.
    fn of(&self, counter: u32) -> u32 {
        match counter {
            counters::BLOCKS => self.blocks,
            counters::DRAFT => self.draft,
            counters::DRAFT_BLOCKS => self.draft_blocks,
            _ => self.target,
        }
    }
}

/// What a state's counts and pieces follow from the model.
#[derive(Debug, Clone, Copy)]
struct Geometry {
    /// Tokens per pooled indexer block.
    ratio: u32,
    /// Bytes of one raw indexer row.
    raw_row: usize,
    /// Bytes of one kept trunk row, and of the rows a checkpoint holds: an
    /// MTP session's buffer has room for a wide copy verification's.
    hidden_row: usize,
    kept_hidden: usize,
    /// Bytes of one K row and of one pooled-key row.
    key_row: usize,
    pooled_row: usize,
    vocab: usize,
}

impl Geometry {
    /// The counts of a frontier at `position` that a pass from `live` (the
    /// session before it, with the draft block when `mtp`) leaves
    /// (`PrefillCheckpointPositions`): every pass pools the blocks it
    /// completes (Gufo #2151), and the draft block stands one row behind.
    fn counts_at(&self, live: Counts, mtp: bool, position: u32) -> Counts {
        let pooled = |at: u32, current: u32| at.checked_div(self.ratio).unwrap_or(current);
        let (draft, draft_blocks) = if mtp {
            let draft = position.saturating_sub(1);
            (draft, pooled(draft, live.draft_blocks))
        } else {
            (0, 0)
        };
        Counts { target: position, blocks: pooled(position, live.blocks), draft, draft_blocks }
    }
}

/// The raw indexer rows a frontier of `position` rows and `blocks` pooled
/// blocks keeps, in a ring of `capacity` rows (a power of two) of `row`
/// bytes each: the rows past the last complete block, as (component offset,
/// ring byte range) in component order; the part that wrapped to the
/// ring's start comes last. `None` when the ring cannot hold them.
fn ring_pieces(
    position: u32,
    blocks: u32,
    ratio: u32,
    capacity: u32,
    row: usize,
) -> Option<Vec<(usize, Range<usize>)>> {
    let (position, capacity) = (position as usize, capacity as usize);
    let begin = blocks as usize * ratio as usize;
    if capacity == 0 || position < begin || position - begin > capacity {
        return None;
    }
    let rows = position - begin;
    let physical = begin & (capacity - 1);
    let tail = rows.min(capacity - physical);
    let mut pieces = Vec::with_capacity(2);
    if tail != 0 {
        pieces.push((0, physical * row..(physical + tail) * row));
    }
    if rows > tail {
        pieces.push((tail * row, 0..(rows - tail) * row));
    }
    Some(pieces)
}

/// `ranges` of `buffer` (component offset, disjoint byte range) as the
/// pieces a restore writes, in component order; none when a range leaves
/// the buffer or overlaps another.
fn pieces_of<'a>(
    mut buffer: DeviceSliceMut<'a, u8>,
    ranges: &[(usize, Range<usize>)],
) -> Vec<PieceMut<'a>> {
    let mut order: Vec<usize> = (0..ranges.len()).collect();
    order.sort_by_key(|&i| ranges[i].1.start);
    let mut pieces: Vec<Option<PieceMut<'a>>> = (0..ranges.len()).map(|_| None).collect();
    let mut base = 0;
    for i in order {
        let (offset, range) = &ranges[i];
        if range.start < base || range.end - base > buffer.len() {
            return Vec::new();
        }
        let (_, rest) = buffer.split_at(range.start - base);
        let (piece, rest) = rest.split_at(range.len());
        buffer = rest;
        base = range.end;
        pieces[i] = Some(PieceMut { offset: *offset, bytes: piece });
    }
    pieces.into_iter().flatten().collect()
}

/// The attention caches a row part of `layer` belongs to: the trunk
/// layer's, or the draft block's.
fn attention(native: &state::Session, part: u32, layer: u32) -> Option<&AttentionState> {
    match part {
        parts::KEY | parts::VALUE | parts::POOLED_KEYS | parts::RAW_KEYS => {
            native.attention.get(layer as usize)?.as_ref()
        }
        parts::DRAFT_KEY
        | parts::DRAFT_VALUE
        | parts::DRAFT_POOLED_KEYS
        | parts::DRAFT_RAW_KEYS => native.mtp.as_ref().map(|m| &m.attention),
        _ => None,
    }
}

fn attention_mut(
    native: &mut state::Session,
    part: u32,
    layer: u32,
) -> Option<&mut AttentionState> {
    match part {
        parts::KEY | parts::VALUE | parts::POOLED_KEYS | parts::RAW_KEYS => {
            native.attention.get_mut(layer as usize)?.as_mut()
        }
        parts::DRAFT_KEY
        | parts::DRAFT_VALUE
        | parts::DRAFT_POOLED_KEYS
        | parts::DRAFT_RAW_KEYS => native.mtp.as_mut().map(|m| &mut m.attention),
        _ => None,
    }
}

/// A row part's buffer and the counter its rows follow.
fn row_buffer(
    attention: &AttentionState,
    part: u32,
) -> Option<(&DeviceBuffer<gufo_hip::F16>, u32)> {
    Some(match part {
        parts::KEY => (&attention.k_cache, 0),
        parts::VALUE => (&attention.v_cache, 0),
        parts::POOLED_KEYS => (&attention.block_k, counters::BLOCKS),
        parts::DRAFT_KEY => (&attention.k_cache, counters::DRAFT),
        parts::DRAFT_VALUE => (&attention.v_cache, counters::DRAFT),
        parts::DRAFT_POOLED_KEYS => (&attention.block_k, counters::DRAFT_BLOCKS),
        _ => return None,
    })
}

fn row_buffer_mut(
    attention: &mut AttentionState,
    part: u32,
) -> Option<(&mut DeviceBuffer<gufo_hip::F16>, u32)> {
    Some(match part {
        parts::KEY => (&mut attention.k_cache, 0),
        parts::VALUE => (&mut attention.v_cache, 0),
        parts::POOLED_KEYS => (&mut attention.block_k, counters::BLOCKS),
        parts::DRAFT_KEY => (&mut attention.k_cache, counters::DRAFT),
        parts::DRAFT_VALUE => (&mut attention.v_cache, counters::DRAFT),
        parts::DRAFT_POOLED_KEYS => (&mut attention.block_k, counters::DRAFT_BLOCKS),
        _ => return None,
    })
}

/// A restore in progress (`State::restoring`): the counts it loads and the
/// frontier logits, installed once it validates.
struct Restore {
    counts: Counts,
    logits: Vec<u8>,
}

/// One request's session (`Qwen4TextRunnerState`): the engine
/// session, the prefill step paused between layer groups or at the
/// boundaries a pass reached, and what an invalidation deferred.
pub struct Qwen4expSession {
    /// The model's display name, for messages.
    name: &'static str,
    session: Session,
    model: Arc<Mutex<Model>>,
    layout: Arc<Layout>,
    geometry: Geometry,
    /// A prefill step stopped between two layer groups or after a pass that
    /// reached boundaries.
    paused: Option<PausedSync>,
    /// The reached boundary the state reads as, an index into the paused
    /// step's reached boundaries.
    boundary: Option<usize>,
    /// `Invalidate` resets the session before its next use.
    reset_pending: bool,
    /// The pending reset keeps the speculative scratch and graphs: the
    /// session was healthy when invalidated.
    reuse_scratch: bool,
    restore: Option<Restore>,
    /// The DFlash2 window header the current capture writes
    /// ([`EngineState::prepare_capture`]).
    window: Option<WindowHeader>,
}

impl Qwen4expSession {
    /// The engine session (logits and statistics for checks).
    pub fn session(&self) -> &Session {
        &self.session
    }

    /// The engine session, for checks that drive it on the model directly
    /// ([`Qwen4expEngine::model`]); its slot guards every row first
    /// (`EngineSlot::engine_mut`).
    pub fn session_mut(&mut self) -> &mut Session {
        &mut self.session
    }

    /// The boundary a paused step reached that the state reads as.
    fn reached(&self) -> Option<&ReachedBoundary> {
        self.paused.as_ref()?.reached().get(self.boundary?)
    }

    /// The in-pass checkpoint the state reads as; `None` for the live
    /// session, also at a boundary the pass ended on.
    fn checkpoint(&self) -> Option<&PrefillCheckpoint> {
        self.reached()?.checkpoint()
    }

    /// The live session's counts.
    fn live_counts(&self) -> Counts {
        if self.reset_pending {
            return Counts::default();
        }
        let native = self.session.native();
        let (draft, draft_blocks) = native.mtp.as_ref().map_or((0, 0), |m| (m.position, m.blocks));
        Counts { target: native.position, blocks: native.blocks, draft, draft_blocks }
    }

    /// The counts the state reads as: those of the boundary's checkpoint,
    /// else the live session's.
    fn counts(&self) -> Counts {
        match self.checkpoint() {
            Some(c) => {
                let (draft, draft_blocks) = c.frontier.mtp.unwrap_or((0, 0));
                Counts {
                    target: c.frontier.position,
                    blocks: c.frontier.blocks,
                    draft,
                    draft_blocks,
                }
            }
            None => Counts { target: self.position(), ..self.live_counts() },
        }
    }

    /// The pieces of a component assembled from them, as (component offset,
    /// byte range) of the session buffer that holds them, for a frontier of
    /// `counts` (`PrivateRegion`): the raw indexer rows past the last
    /// complete block, and the draft residual while `residual` holds.
    fn piece_ranges(
        &self,
        part: u32,
        counts: Counts,
        residual: bool,
    ) -> Vec<(usize, Range<usize>)> {
        let native = self.session.native();
        let g = &self.geometry;
        let ring = |position, blocks| {
            ring_pieces(position, blocks, g.ratio, native.index_capacity, g.raw_row)
                .unwrap_or_default()
        };
        match part {
            parts::RAW_KEYS => ring(counts.target, counts.blocks),
            parts::DRAFT_RAW_KEYS => ring(counts.draft, counts.draft_blocks),
            parts::DRAFT_RESIDUAL if residual => {
                let bytes = native.mtp.as_ref().map_or(0, |m| m.h.len() * 4);
                if bytes == 0 { Vec::new() } else { vec![(0, 0..bytes)] }
            }
            _ => Vec::new(),
        }
    }

    /// The device pieces of a private component the state reads through
    /// the engine ([`Engine::with_engine_pieces`]): at an in-pass
    /// checkpoint the convolution and recurrent states and the PLE history
    /// in the executor's checkpoint storage, and the kept trunk rows (from
    /// that storage, or the session's buffer outside one) up to the rows
    /// the frontier keeps, past which they read as zeros. `f` runs under
    /// the model's lock while it lends the executor's storage.
    fn with_held_pieces<T>(
        &self,
        part: u32,
        layer: u32,
        f: impl FnOnce(&[Piece<'_>]) -> T,
    ) -> Option<T> {
        if part == parts::DRAFT_WINDOW {
            return self.with_window_pieces(f);
        }
        if !matches!(
            part,
            parts::CONVOLUTION | parts::RECURRENT | parts::PLE_HISTORY | parts::KEPT_HIDDEN
        ) {
            return None;
        }
        let checkpoint = self.checkpoint();
        // Only the executor's storage needs the lock: the session's buffer
        // is the state's own.
        let model;
        let storage = match checkpoint {
            Some(c) => {
                model = lock(&self.model);
                Some(model.checkpoint_storage(c.slot).ok()?)
            }
            None => None,
        };
        let (source, valid) = match (part, storage) {
            (parts::CONVOLUTION, Some(s)) => (s.linear(layer as usize).map(|(h, _)| h), None),
            (parts::RECURRENT, Some(s)) => (s.linear(layer as usize).map(|(_, state)| state), None),
            (parts::PLE_HISTORY, Some(s)) => (s.ple(), None),
            (parts::KEPT_HIDDEN, storage) => {
                let rows =
                    checkpoint.map_or_else(|| self.session.kept_rows(), |c| c.frontier.hidden_rows);
                let source = match storage {
                    Some(s) => Some(s.hidden()),
                    None => self.session.native().mtp.as_ref().map(|m| m.target_hidden.as_slice()),
                };
                (source, Some(rows as usize * self.geometry.hidden_row))
            }
            _ => return None,
        };
        let bytes = source?.cast::<u8>()?;
        let valid = valid.unwrap_or(bytes.len());
        if valid > bytes.len() || (part == parts::KEPT_HIDDEN && valid > self.geometry.kept_hidden)
        {
            return None;
        }
        let pieces = if valid == 0 {
            Vec::new()
        } else {
            vec![Piece { offset: 0, bytes: bytes.range(0..valid) }]
        };
        Some(f(&pieces))
    }

    /// The DFlash2 window a capture reads (`PrivateRegion`'s
    /// `kDraftWindow`): the header [`EngineState::prepare_capture`] wrote in
    /// front of the restore buffer, then the window's rows, from the
    /// executor's checkpoint storage at an in-pass checkpoint (under the
    /// model's lock) or from the live context ring; zeros past them.
    fn with_window_pieces<T>(&self, f: impl FnOnce(&[Piece<'_>]) -> T) -> Option<T> {
        let st = self.session.d2_state()?;
        let header = self.window?;
        let mut pieces = vec![Piece {
            offset: 0,
            bytes: st.restore_bytes().range(0..dflash2::WINDOW_HEADER_BYTES),
        }];
        let rows = header.rows as usize * st.window_row_bytes();
        let model;
        match self.checkpoint() {
            Some(c) if rows != 0 => {
                model = lock(&self.model);
                let window = model.checkpoint_storage(c.slot).ok()?.window()?.cast::<u8>()?;
                if rows > window.len() {
                    return None;
                }
                pieces.push(Piece {
                    offset: dflash2::WINDOW_HEADER_BYTES,
                    bytes: window.range(0..rows),
                });
            }
            None if rows != 0 => {
                let ring = st.context_bytes()?;
                let (_, ranges) = st.live_window();
                let mut offset = dflash2::WINDOW_HEADER_BYTES;
                for range in ranges.into_iter().filter(|r| !r.is_empty()) {
                    let len = range.len();
                    pieces.push(Piece { offset, bytes: ring.range(range) });
                    offset += len;
                }
            }
            _ => {}
        }
        Some(f(&pieces))
    }

    /// Key rows `offset / row..` of a component the session holds in a
    /// dynamic YaRN rotation, as the native rotation a checkpoint holds
    /// (`CopyNativeKeys`): converted on the model's stream, which is settled
    /// before the copy (missing: the conversion on capture).
    fn read_native_keys(&self, part: u32, layer: u32, offset: usize, out: &mut [u8]) -> bool {
        let native = self.session.native();
        let Some((rows, _)) = attention(native, part, layer).and_then(|a| row_buffer(a, part))
        else {
            return false;
        };
        let pooled = matches!(part, parts::POOLED_KEYS | parts::DRAFT_POOLED_KEYS);
        let row = if pooled { self.geometry.pooled_row } else { self.geometry.key_row };
        if native.yarn_factor == 1.0
            || row == 0
            || !offset.is_multiple_of(row)
            || !out.len().is_multiple_of(row)
        {
            return false;
        }
        if out.is_empty() {
            return true;
        }
        let (first, count) = ((offset / row) as u32, (out.len() / row) as u32);
        let model = lock(&self.model);
        let Ok(mut staging) = model.stream().alloc::<F16>(out.len() / 2) else {
            return false;
        };
        if model
            .copy_native_keys(native, rows.as_slice(), first, count, pooled, staging.as_mut_slice())
            .is_err()
        {
            return false;
        }
        let Some(bytes) = staging.as_slice().cast::<u8>() else {
            return false;
        };
        model.stream().download_bytes(bytes, out).is_ok()
    }
}

impl EngineState for Qwen4expSession {
    /// The boundary the state reads as, else the session's frontier; an
    /// invalidated state is empty.
    fn position(&self) -> u32 {
        if self.reset_pending {
            return 0;
        }
        self.reached().map_or_else(|| self.session.position(), |r| r.boundary as u32)
    }

    fn rows(&self, counter: u32) -> u32 {
        self.counts().of(counter)
    }

    /// Where an in-pass checkpoint at `position` stands, from the live
    /// session (`MakePrefillCheckpoint`); a write through `position` reaches
    /// no further.
    fn rows_at(&self, counter: u32, position: u32) -> u32 {
        let mtp = self.session.native().mtp.is_some();
        self.geometry.counts_at(self.live_counts(), mtp, position).of(counter)
    }

    fn frontier(&mut self) -> Result<FrontierRow<'_>> {
        let logits = self.session.logits();
        if logits.is_empty() {
            return Err(runtime(format!("{} token selection has no logits", self.name)));
        }
        Ok(FrontierRow { logits, head: &NO_HEAD })
    }

    fn has_paused_pass(&self) -> bool {
        self.paused.is_some() && self.boundary.is_none()
    }

    /// A healthy session is reassigned without rebuilding its MTP graphs
    /// (`ContinuationAdapter::Invalidate`); the reset waits for its next
    /// use.
    fn invalidate(&mut self) {
        self.boundary = None;
        self.paused = None;
        self.session.set_cancellation_check(None);
        if !self.reset_pending {
            self.reuse_scratch = self.session.is_valid();
        }
        self.reset_pending = true;
    }

    /// While a sync runs the session is not valid; at a reached boundary the
    /// state reads as a valid one.
    fn needs_reset(&self) -> bool {
        self.reset_pending || (self.boundary.is_none() && !self.session.is_valid())
    }

    /// Empties the session now (`ResetImpl`): a healthy one keeps its
    /// speculative scratch and graphs.
    fn reset(&mut self) -> Result<()> {
        self.boundary = None;
        self.paused = None;
        self.restore = None;
        self.session.set_cancellation_check(None);
        let reuse = if self.reset_pending { self.reuse_scratch } else { self.session.is_valid() };
        self.reset_pending = false;
        self.reuse_scratch = false;
        lock(&self.model).reset_component(&mut self.session, reuse).map_err(runtime)
    }

    /// The trunk's and the draft block's K/V and pooled-key rows from row 0,
    /// and the live convolution, recurrent and PLE state; while a restore
    /// loads, also the kept trunk rows. Recurrent state a chained decode
    /// pass has not applied is not offered; keys in a dynamic YaRN rotation,
    /// a view's state and the kept trunk rows are read through
    /// [`read_host`](Self::read_host) (see the module notes).
    fn device(&self, part: u32, layer: u32) -> Option<DeviceSlice<'_, u8>> {
        let native = self.session.native();
        let view = self.checkpoint().is_some();
        let restoring = self.restore.is_some();
        match part {
            parts::CONVOLUTION | parts::RECURRENT => {
                if view || (!restoring && native.gdn_deferred()) {
                    return None;
                }
                let linear = native.linear.get(layer as usize)?.as_ref()?;
                let buffer =
                    if part == parts::CONVOLUTION { &linear.conv_state } else { &linear.state };
                buffer.as_slice().cast::<u8>()
            }
            parts::PLE_HISTORY if !view => native.ple_history.as_ref()?.as_slice().cast::<u8>(),
            parts::KEPT_HIDDEN if restoring => {
                let rows = native.mtp.as_ref()?.target_hidden.as_slice().cast::<u8>()?;
                Some(rows.range(0..self.geometry.kept_hidden))
            }
            // A capture assembles the window from pieces
            // (`with_window_pieces`).
            parts::DRAFT_WINDOW => {
                restoring.then(|| self.session.d2_state().map(|st| st.restore_bytes()))?
            }
            _ => {
                // Cached keys hold the session's rotation; a checkpoint
                // holds the native one, which a restore loads and a capture
                // reads converted (`read_host`).
                if rotated_keys(part) && native.yarn_factor != 1.0 && !restoring {
                    return None;
                }
                let (buffer, _) = row_buffer(attention(native, part, layer)?, part)?;
                buffer.as_slice().cast::<u8>()
            }
        }
    }

    /// What a restore writes; K/V and pooled-key rows are backed up to the
    /// restore's counts first, as its loads write them without a pass
    /// (`EnsureKv`; each load backs its rows, Gufo #1308).
    fn device_mut(&mut self, part: u32, layer: u32) -> Option<DeviceSliceMut<'_, u8>> {
        if part == parts::DRAFT_WINDOW {
            // The cached window, validated with the frontier
            // (`Model::d2_finish_restore`).
            return self.session.d2_state_mut().map(|st| st.restore_bytes_mut());
        }
        let counts = self.restore.as_ref().map(|r| r.counts);
        let kept_hidden = self.geometry.kept_hidden;
        let native = self.session.native_mut();
        match part {
            parts::CONVOLUTION | parts::RECURRENT => {
                let linear = native.linear.get_mut(layer as usize)?.as_mut()?;
                let buffer = if part == parts::CONVOLUTION {
                    &mut linear.conv_state
                } else {
                    &mut linear.state
                };
                buffer.as_mut_slice().cast::<u8>()
            }
            parts::PLE_HISTORY => native.ple_history.as_mut()?.as_mut_slice().cast::<u8>(),
            parts::KEPT_HIDDEN => {
                let rows = native.mtp.as_mut()?.target_hidden.as_mut_slice().cast::<u8>()?;
                Some(rows.range(0..kept_hidden))
            }
            _ => {
                let (buffer, counter) = row_buffer_mut(attention_mut(native, part, layer)?, part)?;
                if let (Some(counts), Some(region)) = (counts, buffer.state_region()) {
                    region.ensure(counts.of(counter) as usize).ok()?;
                }
                buffer.as_mut_slice().cast::<u8>()
            }
        }
    }

    /// The raw indexer rows past the last complete block of the frontier or
    /// the boundary (the live ring holds a boundary's rows too), and the
    /// draft residual of a live frontier that holds one.
    fn pieces(&self, part: u32, layer: u32) -> Vec<Piece<'_>> {
        let native = self.session.native();
        let residual =
            self.checkpoint().is_none() && native.mtp.as_ref().is_some_and(|m| m.residual_valid);
        let ranges = self.piece_ranges(part, self.counts(), residual);
        let buffer = match part {
            parts::DRAFT_RESIDUAL => native.mtp.as_ref().map(|m| m.h.as_slice()),
            _ => attention(native, part, layer).map(|a| a.index_k.as_slice()),
        };
        let Some(bytes) = buffer.and_then(|b| b.cast::<u8>()) else {
            return Vec::new();
        };
        if ranges.iter().any(|(_, range)| range.end > bytes.len()) {
            return Vec::new();
        }
        ranges
            .into_iter()
            .map(|(offset, range)| Piece { offset, bytes: bytes.range(range) })
            .collect()
    }

    /// The raw rows of the restore's counts and the whole draft residual.
    fn pieces_mut(&mut self, part: u32, layer: u32) -> Vec<PieceMut<'_>> {
        let Some(counts) = self.restore.as_ref().map(|r| r.counts) else {
            return Vec::new();
        };
        let ranges = self.piece_ranges(part, counts, true);
        let native = self.session.native_mut();
        let buffer = match part {
            parts::DRAFT_RESIDUAL => native.mtp.as_mut().map(|m| m.h.as_mut_slice()),
            _ => attention_mut(native, part, layer).map(|a| a.index_k.as_mut_slice()),
        };
        match buffer.and_then(|b| b.cast::<u8>()) {
            Some(bytes) => pieces_of(bytes, &ranges),
            None => Vec::new(),
        }
    }

    /// The token history and the logits, of the frontier or of the
    /// boundary's checkpoint (logits of another size read as zeros); keys in
    /// a dynamic YaRN rotation, converted.
    fn read_host(&self, part: u32, layer: u32, offset: usize, out: &mut [u8]) -> bool {
        match part {
            parts::TOKENS => {
                let first = offset / 4;
                let Some(tokens) = self.session.history().get(first..first + out.len() / 4) else {
                    return false;
                };
                for (word, token) in out.as_chunks_mut::<4>().0.iter_mut().zip(tokens) {
                    *word = token.to_le_bytes();
                }
                offset.is_multiple_of(4) && out.len().is_multiple_of(4)
            }
            parts::LOGITS => {
                let vocab = self.geometry.vocab;
                if offset + out.len() > vocab * 4 {
                    return false;
                }
                let logits = self
                    .checkpoint()
                    .map_or_else(|| self.session.frontier_logits(), |c| &c.logits[..]);
                if logits.len() == vocab {
                    f32_bytes(logits, offset, out);
                } else {
                    out.fill(0);
                }
                true
            }
            part if rotated_keys(part) => self.read_native_keys(part, layer, offset, out),
            _ => false,
        }
    }

    /// The token history in place; the logits wait for the validation.
    fn write_host(&mut self, part: u32, _layer: u32, offset: usize, bytes: &[u8]) -> bool {
        match part {
            parts::TOKENS => {
                let first = offset / 4;
                let tokens = self.session.tokens_mut();
                let Some(tokens) = tokens.get_mut(first..first + bytes.len() / 4) else {
                    return false;
                };
                for (token, word) in tokens.iter_mut().zip(bytes.as_chunks::<4>().0) {
                    *token = i32::from_le_bytes(*word);
                }
                offset.is_multiple_of(4) && bytes.len().is_multiple_of(4)
            }
            parts::LOGITS => {
                let Some(restore) = self.restore.as_mut() else {
                    return false;
                };
                match restore.logits.get_mut(offset..offset + bytes.len()) {
                    Some(piece) => {
                        piece.copy_from_slice(bytes);
                        true
                    }
                    None => false,
                }
            }
            _ => false,
        }
    }

    /// Refuses a frontier with a verification in flight and counts the
    /// layout cannot hold; then the recurrent state a chained decode pass
    /// left gets its rows (Gufo's `CaptureState` calls `MaterializeGdn`).
    /// A state with neither chained rows nor a DFlash2 window is captured
    /// as the last pass left it, without waiting for the model: decoding
    /// peers take it again between their steps, which could hold a prompt's
    /// capture, and its first decode step, for seconds (Gufo's capture runs
    /// beside their passes without the model's lock).
    fn prepare_capture(&mut self) -> Result<bool> {
        if self.session.native().spec_tokens != 0 {
            return Err(Error::logic("cannot capture a speculative Flash-Next frontier"));
        }
        let c = self.counts();
        self.layout.positions(c.target, c.draft, c.blocks, c.draft_blocks).map_err(Error::logic)?;
        if !self.session.capture_needs_model() {
            self.window = None;
            return Ok(false);
        }
        let queued = self.session.native().gdn_deferred();
        let (position, checkpoint) = (self.position(), self.checkpoint().map(|c| c.dflash_rows));
        let model = lock(&self.model);
        model.materialize_gdn(&mut self.session).map_err(runtime)?;
        // The DFlash2 window's header; its live rows are complete when this
        // returns (Gufo #1607: no capture waits on the execution stream
        // while a peer records a decode graph).
        self.window =
            model.d2_prepare_capture(&mut self.session, position, checkpoint).map_err(runtime)?;
        Ok(queued)
    }

    /// The recurrent state a chained decode pass left gets its rows at the
    /// commit (Gufo's `Commit` reads the positions through `CaptureState`,
    /// which calls `MaterializeGdnBeside`), so the frontier capture beside
    /// the next admission finds none left; a speculative frontier is left
    /// to that capture, which refuses it.
    fn materialize_frontier(&mut self) -> Result<bool> {
        let native = self.session.native();
        if native.spec_tokens != 0 || !native.gdn_deferred() {
            return Ok(false);
        }
        lock(&self.model).materialize_gdn(&mut self.session).map_err(runtime)?;
        Ok(true)
    }

    /// The 160-byte metadata (`Metadata`): the frontier of the live session
    /// or of the boundary's checkpoint, which keeps no draft residual, the
    /// n-gram window, the length policy, the prompt-lookup state and the
    /// image identity.
    fn metadata(&self) -> Result<Vec<u8>> {
        let native = self.session.native();
        let checkpoint = self.checkpoint();
        let hidden_rows =
            checkpoint.map_or_else(|| self.session.kept_rows(), |c| c.frontier.hidden_rows);
        let mut frontier = self.session.frontier(native, hidden_rows);
        if let Some(c) = checkpoint {
            let (draft, draft_blocks) = c.frontier.mtp.unwrap_or((0, 0));
            frontier.target = c.frontier.position;
            frontier.draft = draft;
            frontier.blocks = c.frontier.blocks;
            frontier.draft_blocks = draft_blocks;
            frontier.hidden_base = frontier.target - hidden_rows;
            frontier.residual_valid = false;
            frontier.ngram = c.ngram;
        }
        let image = self.session.image_identity_of(frontier.target as usize);
        Ok(encode_metadata(&frontier, image).map_err(Error::invalid)?.to_vec())
    }

    /// Refuses counts the layout cannot hold, then drains the session's
    /// work, has borrowing session snapshots copy their rows out and sizes
    /// the token history and logits the loads rewrite (`BeginRestore`); the
    /// page pool's thread backs the K/V rows ahead of the loads.
    fn begin_restore(&mut self, position: u32, counters: &[u32]) -> Result<()> {
        let count = |counter: u32| counters.get(counter as usize).copied().unwrap_or(0);
        let counts = Counts {
            target: position,
            blocks: count(counters::BLOCKS),
            draft: count(counters::DRAFT),
            draft_blocks: count(counters::DRAFT_BLOCKS),
        };
        self.layout
            .positions(counts.target, counts.draft, counts.blocks, counts.draft_blocks)
            .map_err(Error::invalid)?;
        self.boundary = None;
        self.paused = None;
        self.restore = None;
        self.window = None;
        let mut model = lock(&self.model);
        // A reset an invalidation deferred comes first.
        if std::mem::take(&mut self.reset_pending) {
            if std::mem::take(&mut self.reuse_scratch) {
                model.reset_reusing_scratch(&mut self.session);
            } else {
                model.reset(&mut self.session);
            }
        }
        model.begin_component_restore(&mut self.session, position).map_err(runtime)?;
        drop(model);
        self.session.native().map_kv_ahead(counts.target, counts.draft);
        self.restore = Some(Restore { counts, logits: vec![0; self.geometry.vocab * 4] });
        Ok(())
    }

    /// Applies the loaded frontier (`Validate`): the metadata names the
    /// restore's counts, every row attention reads is backed, and the
    /// attached request takes its policy, lookup state, kept rows and image
    /// identity; then the logits.
    fn finish_restore(&mut self, position: u32, metadata: &[u8]) -> bool {
        let Some(restore) = self.restore.take() else {
            return false;
        };
        let Some((frontier, image)) = decode_metadata(metadata) else {
            return false;
        };
        let loaded = Counts {
            target: frontier.target,
            blocks: frontier.blocks,
            draft: frontier.draft,
            draft_blocks: frontier.draft_blocks,
        };
        if frontier.target != position
            || loaded != restore.counts
            || self.session.native().ensure_kv(frontier.target, frontier.draft).is_err()
        {
            return false;
        }
        let applied =
            lock(&self.model).finish_component_restore(&mut self.session, &frontier, &image);
        if !matches!(applied, Ok(true)) {
            return false;
        }
        let logits = self.session.logits_mut();
        for (value, chunk) in logits.iter_mut().zip(restore.logits.as_chunks::<4>().0) {
            *value = f32::from_le_bytes(*chunk);
        }
        true
    }

    /// A request reusing a prefix starts its own acceptance history and
    /// lookup (`PreparePrefixReuse`).
    fn begin_request(&mut self, _prefix: &[Token]) {
        self.session.reset_draft_policy();
    }

    /// Every frontier the cache keeps selects: in-pass checkpoints carry
    /// their boundary's logits.
    fn has_frontier(&self) -> bool {
        true
    }

    fn ngram_rows(&self) -> TextRunnerNgramRows {
        let totals = self.session.ngram_row_totals();
        TextRunnerNgramRows {
            rows: totals.rows,
            dedup_rows: totals.dedup_rows,
            cache_hits: totals.cache_hits,
            disk_reads: totals.disk_reads,
        }
    }

    fn allocated_bytes(&self) -> Option<usize> {
        Some(self.session.allocated_bytes())
    }

    /// The account every K/V region of the session charges (Gufo #715).
    fn state_account(&self) -> Option<Arc<StateAccount>> {
        self.session.state_account()
    }

    fn set_cancellation_check(&mut self, check: Option<CancellationCheck>) {
        self.session.set_cancellation_check(check);
    }
}

/// A request's image prompt as the engine's prompt context: gufo-qwen's
/// [`ImageContext`], whose images the passes encode, so the host sees no
/// image spans.
#[derive(Debug)]
pub struct Qwen4expPrompt(pub Arc<ImageContext>);

impl PromptContext for Qwen4expPrompt {
    fn cache_identity(&self) -> &[u8] {
        self.0.cache_identity()
    }

    fn cache_prefixes(&self) -> &[ContinuationInputPrefix] {
        self.0.cache_prefixes()
    }

    fn cache_identity_for(&self, token_count: usize) -> &[u8] {
        self.0.cache_identity_for(token_count)
    }

    fn prefill_stop(&self, position: usize, up: bool) -> usize {
        self.0.prefill_stop(position, up)
    }

    fn tokenization_independent(&self) -> bool {
        self.0.tokenization_independent()
    }

    /// The images move with a realigned answer (`QwenImageContext::Realigned`,
    /// Gufo #1610).
    fn realigned(
        &self,
        tokens: &[Token],
        common: usize,
        seam: usize,
        aligned_seam: usize,
    ) -> Option<Self> {
        let moved = self.0.realigned(tokens, common, seam, aligned_seam)?;
        Some(Self(Arc::new(moved)))
    }
}

impl ImagePrompt for Qwen4expPrompt {
    fn images(&self) -> &[ImageSpan] {
        &[]
    }
}

/// The image input of a model with a vision sidecar: the prompt context
/// carries the images, which the passes encode.
pub struct Qwen4expImages {
    /// The model's display name, for messages.
    name: &'static str,
}

impl ImageInput for Qwen4expImages {
    type Prompt = Qwen4expPrompt;
    type Job = Infallible;
    type Embedding = Infallible;

    fn begin_encode(
        &self,
        _prompt: &Qwen4expPrompt,
        _image: usize,
        _yields: bool,
    ) -> Result<Encode<Infallible, Infallible>> {
        Err(Error::logic(format!("{} encodes images inside its passes", self.name)))
    }

    fn resume_encode(&self, job: Infallible) -> Result<Encode<Infallible, Infallible>> {
        match job {}
    }
}

/// The tokenizer and the chat template of the model's dialect
/// ([`ModelTraits::chat_dialect`]): every token's bytes as the runner's pieces spell them
/// (`DecodeTokenCopy`), the prompts with their images and the reasoning
/// tags.
pub struct Qwen4expText {
    tokenizer: QwenTokenizer,
    pieces: Vec<u8>,
    /// Where each token's piece ends in `pieces`.
    ends: Vec<u32>,
    /// Hashes the sidecar for image prompts on HTTP threads.
    vision: Option<Arc<Encoder>>,
    /// Decoded and resized images of earlier requests.
    image_cache: ImageCache,
    max_context: u32,
    dialect: Dialect,
}

impl Qwen4expText {
    fn new(
        tokenizer: QwenTokenizer,
        vision: Option<Arc<Encoder>>,
        max_context: u32,
        dialect: Dialect,
    ) -> Self {
        let vocab = tokenizer.vocab_size();
        let mut pieces = Vec::new();
        let mut ends = Vec::with_capacity(vocab);
        for token in 0..vocab {
            pieces.extend_from_slice(&tokenizer.decode(&[token as Token]));
            ends.push(pieces.len() as u32);
        }
        Self {
            tokenizer,
            pieces,
            ends,
            vision,
            image_cache: ImageCache::default(),
            max_context,
            dialect,
        }
    }
}

impl Tokenizer for Qwen4expText {
    fn vocab_size(&self) -> usize {
        self.ends.len()
    }

    fn token_bytes(&self, token: Token) -> &[u8] {
        let i = token as usize;
        let start = if i == 0 { 0 } else { self.ends[i - 1] as usize };
        &self.pieces[start..self.ends[i] as usize]
    }

    fn is_stop(&self, token: Token) -> bool {
        self.tokenizer.stop_tokens().contains(token)
    }

    fn encode(&self, text: &str) -> Vec<Token> {
        self.tokenizer.encode(text)
    }
}

impl PromptFormat<Qwen4expPrompt> for Qwen4expText {
    fn render_and_tokenize(&self, request: &ChatRequest) -> Result<Option<Vec<Token>>> {
        Ok(render_and_tokenize(
            &self.tokenizer,
            &request.messages,
            request_tools(request),
            &request_options_for(self.dialect, request, self.max_context),
        )
        .ok())
    }

    fn render_prompt(&self, request: &ChatRequest) -> Result<Option<String>> {
        render_request_for(self.dialect, request, self.max_context)
            .map(Some)
            .map_err(Error::invalid)
    }

    fn prepare_prompt(
        &self,
        request: &ChatRequest,
    ) -> Result<Option<TextPreparedPrompt<Qwen4expPrompt>>> {
        let (prepared, context) = prepare_request_with(
            &self.tokenizer,
            request,
            &request_options_for(self.dialect, request, self.max_context),
            self.vision.as_deref(),
            self.max_context,
            &self.image_cache,
        )?;
        Ok(Some(TextPreparedPrompt {
            tokens: prepared.tokens,
            context: context.map(|context| Arc::new(Qwen4expPrompt(context))),
            cache_prefix_tokens: prepared.cache_prefix_tokens,
            shared_prefix_tokens: prepared.shared_prefix_tokens,
        }))
    }

    fn count_prompt_tokens(&self, request: &ChatRequest) -> Result<Option<usize>> {
        count_request_tokens_with(
            &self.tokenizer,
            request,
            &request_options_for(self.dialect, request, self.max_context),
            self.vision.as_deref(),
        )
    }

    /// llama.cpp's Qwen3-Coder format forces `\n</think>` and also ends
    /// reasoning at a tool call. Qwen4 think blocks are tight.
    fn reasoning_budget_tags(&self) -> ReasoningTags {
        let forced_end = if self.dialect == Dialect::Qwen4 { "</think>" } else { "\n</think>" };
        ReasoningTags { start: "<think>", forced_end, ends: &["</think>", "<tool_call>"] }
    }

    fn initial_output_state(&self, request: &ChatRequest) -> InitialOutputState {
        if request_options_for(self.dialect, request, self.max_context).enable_thinking {
            InitialOutputState::Reasoning
        } else {
            InitialOutputState::Content
        }
    }

    fn tool_format(&self) -> ToolFormat {
        ToolFormat::Qwen
    }
}

/// The engine: the model behind its lock, how prompt steps are cut, the
/// text side and the inventory.
pub struct Qwen4expEngine {
    /// The model's display name, for messages.
    name: &'static str,
    model: Arc<Mutex<Model>>,
    /// The model's batch fallbacks, read without the model lock.
    batch_fallbacks: Arc<BatchFallbackLog>,
    /// Plans the steps and the n-gram read-ahead and releases the wide pass
    /// scratch at idle, without the model lock.
    steps: PrefillSteps,
    /// Sizes in-pass checkpoints without the model lock.
    snapshots: Snapshotter,
    /// Positions a prompt continues exactly from: one selection block.
    alignment: usize,
    text: Qwen4expText,
    images: Option<Qwen4expImages>,
    info: EngineInfo,
    inventory: Inventory,
    layout: Arc<Layout>,
    geometry: Geometry,
    resources: Mutex<EngineResources>,
    /// The component cache's model identity before the inventory's part.
    identity: Vec<u8>,
    mode: SessionMode,
    /// A stop token for a step that stopped at a verification row without
    /// naming it: the host reads only that it stops.
    stop_token: i32,
    /// Most rows one verification writes past the frontier, a wide copy
    /// verification's at any fitted width.
    max_verify: u32,
    expanded_q8_0: usize,
    /// See [`Self::dflash2_load_line`].
    dflash2_load: Option<String>,
    /// See [`Self::ngram_table_line`].
    ngram_table: Option<(bool, String)>,
    device_probe: DeviceProbe,
    /// Request adapters can target the model ([`Model::supports_text_lora`]).
    text_lora: bool,
}

/// What the loaded `model` holds and its sessions of `context` rows take.
fn model_resources(model: &Model, mode: SessionMode, context: u32) -> EngineResources {
    EngineResources {
        resident_bytes: model.resident_bytes(),
        state_bytes: model.session_bytes(mode, context),
        scratch_bytes: Some(0),
        demand_mapped_bytes: Some(model.demand_mapped_bytes(mode, context)),
        // The first batched decode's scratch and the rollback rows of wide
        // copy verification come off the state capacity, as Gufo's.
        deferred_scratch_bytes: model.deferred_scratch_bytes(),
    }
}

impl Qwen4expEngine {
    /// Loads the model of `traits` and `ops` from `options`
    /// (`CreateQwen4expTextRunner`).
    pub fn load(
        traits: &'static dyn ModelTraits,
        ops: &'static Qwen4expOps,
        options: &RunnerOptions,
    ) -> Result<Self> {
        let Loaded { model, use_mtp, component_identity } = load_model(traits, ops, options)?;
        let mut engine = Self::with_model(model, use_mtp, options.max_context, component_identity)?;
        // The n-gram table may take host memory only beyond the free floor
        // and what every session claims at full context, so residency never
        // costs a session or a request (Gufo #1901).
        let sessions = options.sessions.max(1) as u64;
        let resources = engine.resources();
        let claimed = (resources.state_bytes as u64).saturating_mul(sessions);
        let fixed = gufo_mem::host_free_floor_bytes()
            .saturating_add(resources.deferred_scratch_bytes as u64);
        engine.ngram_table = lock(&engine.model).place_ngram_table(claimed.saturating_add(fixed));
        engine.fit_copy_rows(options.sessions);
        Ok(engine)
    }

    /// Fits wide copy verification to `sessions` sessions in the device
    /// memory free now ([`Model::fit_copy_rows`]) and takes the resources
    /// that follow from it.
    fn fit_copy_rows(&self, sessions: usize) {
        let mut model = lock(&self.model);
        let context = self.info.max_context;
        model.fit_copy_rows(sessions, self.mode, context);
        *self.resources.lock().unwrap_or_else(PoisonError::into_inner) =
            model_resources(&model, self.mode, context);
    }

    /// The engine of a loaded `model` with states of `context` rows, drafting
    /// with its MTP block when `use_mtp` and with its DFlash2 drafter when it
    /// has one; `identity` is the component cache's model identity. For
    /// checks that load the model with options of their own (a YaRN scaling,
    /// a vision sidecar).
    pub fn with_model(
        model: Model,
        use_mtp: bool,
        context: u32,
        component_identity: Vec<u8>,
    ) -> Result<Self> {
        if context > model.max_context() || (use_mtp && !model.has_mtp()) {
            return Err(Error::invalid("invalid Flash-Next adapter configuration"));
        }
        let traits = model.traits();
        let name = traits.display_name();
        // MTP or DFlash2 sessions (speculative decoding).
        let speculative = use_mtp || model.has_dflash2();
        let mode = if speculative { SessionMode::Speculative } else { SessionMode::Autoregressive };
        let max_speculative = model.max_speculative();
        let window = if speculative { model.dflash2_window_bytes() } else { 0 };
        let layout = Layout::new(model.config(), use_mtp, context, max_speculative, window)
            .map_err(Error::invalid)?;
        let mut inventory = inventory(
            &layout,
            LayoutIdentity {
                context,
                drafter: if !speculative {
                    0
                } else if use_mtp {
                    1
                } else {
                    2
                },
                max_speculative,
                prefill_capacity: model.prefill_capacity(),
                decode_concurrency: model.decode_concurrency(),
            },
        );
        inventory.cost(cost(use_mtp));
        // Checkpoints borrow the rows (`BorrowRowsView`), unless a step may
        // re-rotate them (see the module notes).
        if !model.dynamic_yarn() {
            inventory.lend_append_rows();
        }
        let config = model.config();
        let geometry = Geometry {
            ratio: config.compress_ratio,
            raw_row: config.indexer_head_dim as usize * 4,
            hidden_row: config.hc_dim() as usize * 4,
            kept_hidden: max_speculative as usize * config.hc_dim() as usize * 4,
            key_row: config.attention_kv_dim() as usize * 2,
            pooled_row: config.indexer_head_dim as usize * 2,
            vocab: model.vocab_size() as usize,
        };
        let alignment = config.compress_ratio.max(1) as usize;
        let steps = model.prefill_steps();
        let (through, chunk) = (steps.planned_through(), steps.planned_chunk());
        let info = EngineInfo {
            model_id: model.name().to_string(),
            state_abi: traits.state_abi().into(),
            max_context: context,
            logit_width: geometry.vocab,
            step_tokens: model.prefill_capacity() as usize,
            // A step ends where the engine's step capacity does
            // ([`Engine::step_end`]); the engine cuts it into passes of its
            // own (`Model::sync`).
            pass_tokens: usize::MAX,
            // The cache plans captures around the widest passes
            // (`PlannedChunk`, `PlannedThrough`).
            chunk_rows: chunk,
            tail_rows: through.saturating_sub(chunk),
            max_layer_groups: MAX_PREFILL_LAYER_GROUPS,
            max_batch: MAX_BATCH_WIDTH,
            incremental_text_is_exact: true,
            // Read ahead only: a step's last pass reads the n-gram rows of
            // the step that follows it, which the host's lookahead names at
            // the step's frontier; no row past the step is evaluated
            // (missing: a read-ahead hint apart from lookahead).
            lookahead_rows: through,
            in_pass_checkpoints: InPassCheckpoints::Views { max: MAX_PASS_CHECKPOINTS },
            whole_images: false,
            // Every emitted token is evaluated; no request needs a final
            // advance.
            pending_tokens: true,
            // With MTP every decode, of one token or more, is a cycle of the
            // model's batch: a one-token budget beside drafting requests
            // joins their verification as the runner's batches did.
            decode_in_rounds: speculative,
            // Every prefill pass end restores exactly.
            retains_cancelled_prefill: true,
            prefill_rollback: false,
            // Sparse prefill tiles group four queries from each pass start:
            // one selection block (compress ratio, Gufo #877).
            prefill_alignment: alignment,
            max_yield_decode_width: MAX_BATCH_WIDTH,
            preview_first_token: true,
            // Checkpoints live in host memory, not in the device state pool.
            snapshots_in_device_heap: false,
            ram_cache_warm_bytes: None,
            ram_cache_short_grow_ahead_bytes: None,
            transfers_per_session: true,
            calls_end_settled: false,
        };
        let resources = Mutex::new(model_resources(&model, mode, context));
        let tokenizer = model.tokenizer().clone();
        let stops = tokenizer.stop_tokens();
        let stop_token = (0..tokenizer.vocab_size() as u32)
            .find(|&t| stops.contains(t))
            .ok_or_else(|| Error::invalid(format!("{name} vocabulary has no stop token")))?;
        let vision = model.vision_encoder().cloned();
        let dialect = traits.chat_dialect();
        Ok(Self {
            name,
            device_probe: DeviceProbe::new().map_err(|e| runtime(format!("device probe: {e}")))?,
            snapshots: model.snapshotter().map_err(runtime)?,
            alignment,
            text: Qwen4expText::new(tokenizer, vision.clone(), context, dialect),
            images: vision.map(|_| Qwen4expImages { name }),
            info,
            inventory,
            layout: Arc::new(layout),
            geometry,
            resources,
            identity: component_identity,
            mode,
            stop_token: stop_token as i32,
            max_verify: model.max_verify().max(model.max_copy_rows()),
            expanded_q8_0: model.expanded_q8_0_tensors(),
            dflash2_load: model.dflash2_load_line().map(str::to_owned),
            ngram_table: None,
            steps,
            text_lora: model.supports_text_lora(),
            batch_fallbacks: model.batch_fallback_log(),
            model: Arc::new(Mutex::new(model)),
        })
    }

    /// The model, for checks that drive a session on the engine directly.
    pub fn model(&self) -> &Arc<Mutex<Model>> {
        &self.model
    }

    /// The vision encoder, when the model serves images.
    pub fn vision_encoder(&self) -> Option<&Encoder> {
        self.text.vision.as_deref()
    }

    /// Trunk tensors stored as Q8_0 that the official GGUF keeps in F32
    /// ([`Model::expanded_q8_0_tensors`]).
    pub fn expanded_q8_0_tensors(&self) -> usize {
        self.expanded_q8_0
    }

    /// The DFlash2 drafter's load line ([`Model::dflash2_load_line`]).
    pub fn dflash2_load_line(&self) -> Option<&str> {
        self.dflash2_load.as_deref()
    }

    /// Where the n-gram table serves its rows from and why, and whether that
    /// is a warning ([`Model::place_ngram_table`]); `None` for a model
    /// without one or an engine made with [`Self::with_model`].
    pub fn ngram_table_line(&self) -> Option<(bool, &str)> {
        self.ngram_table.as_ref().map(|(warn, line)| (*warn, line.as_str()))
    }

    fn lock(&self) -> MutexGuard<'_, Model> {
        lock(&self.model)
    }

    /// Resets an invalidated state before it runs again; refuses a state
    /// whose prefill step waits.
    fn ready(model: &mut Model, state: &mut Qwen4expSession) -> Result<()> {
        if state.paused.is_some() {
            return Err(Error::logic(format!("{} state has a paused prefill pass", state.name)));
        }
        if std::mem::take(&mut state.reset_pending) {
            if std::mem::take(&mut state.reuse_scratch) {
                model.reset_reusing_scratch(&mut state.session);
            } else {
                model.reset(&mut state.session);
            }
        }
        Ok(())
    }

    /// Keeps a stopped step in `state`, or ends it. A pass that reached
    /// boundaries exposes the first of them.
    fn progress(
        state: &mut Qwen4expSession,
        progress: std::result::Result<SyncProgress, String>,
    ) -> Result<PassProgress> {
        match progress {
            Ok(SyncProgress::Paused(sync)) => {
                let reached = sync.reached().first().map(|reached| reached.index);
                state.paused = Some(sync);
                Ok(match reached {
                    Some(index) => {
                        state.boundary = Some(0);
                        PassProgress::Boundary(index)
                    }
                    None => PassProgress::Paused,
                })
            }
            Ok(SyncProgress::Done(_)) => Ok(PassProgress::Done),
            Err(e) => Err(runtime(format!("{} prefill failed: {e}", state.name))),
        }
    }

    /// A token from the frontier with `sampler` (`SelectNext`), without
    /// appending it, with its log probabilities when the sampler asks for
    /// them.
    fn select(
        &self,
        state: &Qwen4expSession,
        sampler: &mut SamplerState,
    ) -> Result<(Token, Option<TokenLogprobs>)> {
        let logits = state.session.logits();
        if logits.is_empty() {
            return Err(runtime(format!("{} token selection has no logits", self.name)));
        }
        let token = sampler.sample(logits)?;
        let logprobs = collect_logprobs(logits, token, sampler.config().logprobs)?;
        Ok((token, logprobs))
    }

    /// The tokens and counts of an engine step as a round: a stop token
    /// ends it with its log probabilities.
    fn round(
        &self,
        decoded: DecodeResult,
        before: &SpeculativeStats,
        after: &SpeculativeStats,
    ) -> Round {
        let mut tokens: Vec<Token> = decoded.tokens.iter().map(|&t| t as Token).collect();
        let mut logprobs = decoded.logprobs;
        if decoded.stop {
            if logprobs.len() == tokens.len()
                && let Some(terminal) = decoded.terminal_logprobs
            {
                logprobs.push(terminal);
            }
            tokens.push(decoded.stop_token.unwrap_or(self.stop_token) as Token);
        }
        Round {
            tokens,
            logprobs,
            pieces: Vec::new(),
            verified: (after.cycles - before.cycles) as u32,
            drafted: (after.drafted - before.drafted) as u32,
            accepted: (after.accepted - before.accepted) as u32,
            lookup: (after.lookup - before.lookup) as u32,
            lookup_accepted: (after.lookup_accepted - before.lookup_accepted) as u32,
        }
    }

    /// One request's round (`DecodeStep`): a one-token budget selects from
    /// the frontier and appends the token, as the runner's single-token
    /// steps; a wider one runs a cycle of the whole remaining budget, whose
    /// policy recognizes a short tail: drafts and their verification, or
    /// without a drafter the grammar's forced tokens (Gufo #1855).
    fn round_alone(&self, lane: &mut RoundLane<'_, Qwen4expSession>) -> Result<Round> {
        let state = &mut *lane.state;
        if lane.budget <= 1 {
            let (token, logprobs) = self.select(state, lane.sampler)?;
            let round = Round {
                tokens: vec![token],
                logprobs: logprobs.into_iter().collect(),
                ..Round::default()
            };
            if lane.stop_at_eos && self.text.is_stop(token) {
                return Ok(round);
            }
            let mut model = self.lock();
            Self::ready(&mut model, state)?;
            model
                .evaluate(&mut state.session, engine_token(self.name, token)?)
                .map_err(|e| runtime(format!("{} decode failed: {e}", self.name)))?;
            return Ok(round);
        }
        let before = state.session.statistics();
        let decoded = {
            let mut model = self.lock();
            Self::ready(&mut model, state)?;
            // One request stepping alone; batches price at their cohort.
            model
                .decode_step(
                    &mut state.session,
                    lane.budget as usize,
                    lane.sampler,
                    lane.stop_at_eos,
                    1,
                )
                .map_err(|e| {
                    let what = if self.drafts() { "MTP decode" } else { "decode" };
                    runtime(format!("{} {what} failed: {e}", self.name))
                })?
        };
        Ok(self.round(decoded, &before, &state.session.statistics()))
    }

    /// The model drafts with its MTP block.
    fn drafts(&self) -> bool {
        self.mode == SessionMode::Speculative
    }
}

impl Engine for Qwen4expEngine {
    type State = Qwen4expSession;
    type Images = Qwen4expImages;

    // `IsValid`: `!restoring && !failed && (guarding || session->IsValid())`
    // (qwen4_35b_a3b/continuation_adapter.cpp).
    const GUARD_READS_AFTER_FAILURE: bool = true;

    fn info(&self) -> &EngineInfo {
        &self.info
    }

    fn resources(&self) -> EngineResources {
        *self.resources.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn tokenizer(&self) -> &dyn Tokenizer {
        &self.text
    }

    fn prompt_format(&self) -> &dyn PromptFormat<Qwen4expPrompt> {
        &self.text
    }

    fn inventory(&self) -> &Inventory {
        &self.inventory
    }

    fn cache_identity(&self) -> Vec<u8> {
        self.identity.clone()
    }

    fn new_state(&self) -> Result<Qwen4expSession> {
        let session =
            self.lock().create_session(self.mode, self.info.max_context).map_err(runtime)?;
        Ok(Qwen4expSession {
            name: self.name,
            session,
            model: Arc::clone(&self.model),
            layout: Arc::clone(&self.layout),
            geometry: self.geometry,
            paused: None,
            boundary: None,
            reset_pending: false,
            reuse_scratch: false,
            restore: None,
            window: None,
        })
    }

    /// Installs the request's image prompt (`ConfigureVision`): other images
    /// than the session consumed reset its context; an image prompt that
    /// does not fit the session refuses the request.
    fn set_prompt(
        &self,
        state: &mut Qwen4expSession,
        prompt: Option<&Arc<Qwen4expPrompt>>,
    ) -> Result<()> {
        let mut model = self.lock();
        Self::ready(&mut model, state)?;
        let prompt = prompt.map(|p| Arc::clone(&p.0.prompt));
        model.configure_vision(&mut state.session, prompt).map_err(Error::invalid)
    }

    /// Syncs the session to the prompt through the pass's tokens
    /// (`Prefill`, with boundaries `PrefillThrough`), in passes of the
    /// model's width split into `layer_groups` groups; the n-gram rows of
    /// the following step are read on the way. A pass that reached
    /// boundaries stops and reads as each in turn. The session's tokens are
    /// the prompt's up to the pass: the host guarded only the rows from
    /// there, so a sync never rewinds them.
    fn begin_pass(
        &self,
        state: &mut Qwen4expSession,
        input: PassInput<'_, Infallible>,
        layer_groups: usize,
    ) -> Result<PassProgress> {
        if state.paused.is_some() {
            return Err(Error::logic(format!("{} state has a paused prefill pass", self.name)));
        }
        let offset = state.position() as usize;
        let end = offset + input.tokens.len();
        if input.prompt.get(offset..end) != Some(input.tokens) {
            return Err(Error::logic(format!("{} pass tokens are not the prompt's", self.name)));
        }
        // The next step most likely takes this step's budget: its rows are
        // read during this one and used only if it does. A step ending at a
        // cache frontier continues into the host's lookahead.
        let rest = if end == input.prompt.len() { input.lookahead } else { &input.prompt[end..] };
        let budget = input.tokens.len();
        let take = budget.min(rest.len()).min(self.steps.step_capacity(rest.len(), budget));
        let following = engine_tokens(self.name, &rest[..take])?;
        let prefix = engine_tokens(self.name, &input.prompt[..end])?;
        let boundaries: Vec<usize> = input.boundaries.iter().map(|&b| b as usize).collect();
        let groups = layer_groups.max(1);
        let progress = {
            let mut model = self.lock();
            Self::ready(&mut model, state)?;
            if state.session.history() != &prefix[..offset] {
                return Err(Error::logic(format!(
                    "{} pass does not continue the session's tokens",
                    self.name
                )));
            }
            if boundaries.is_empty() {
                model.begin_sync(&mut state.session, &prefix, &following, &[], groups)
            } else {
                model.begin_sync_paused(
                    &mut state.session,
                    &prefix,
                    &following,
                    &boundaries,
                    groups,
                )
            }
        };
        Self::progress(state, progress)
    }

    /// After the host captured a reached boundary: the next one the pass
    /// reached, or the rest of the step.
    fn resume_pass(&self, state: &mut Qwen4expSession) -> Result<PassProgress> {
        if let Some(at) = state.boundary {
            let next = state.paused.as_ref().and_then(|p| p.reached().get(at + 1)).map(|r| r.index);
            if let Some(index) = next {
                state.boundary = Some(at + 1);
                return Ok(PassProgress::Boundary(index));
            }
            state.boundary = None;
        }
        let paused = state.paused.take().ok_or_else(|| {
            Error::logic(format!("{} state has no paused prefill pass", self.name))
        })?;
        let progress = self.lock().resume_sync(&mut state.session, paused);
        Self::progress(state, progress)
    }

    /// A step takes a wide pass when the budget allows one and the host can
    /// spare its scratch, else the narrow chunk (`StepCapacity`); one the
    /// capacity ends before the prompt stops on a selection block.
    fn step_end(
        &self,
        _state: &Qwen4expSession,
        prompt: &[Token],
        offset: usize,
        budget: usize,
    ) -> usize {
        let remaining = prompt.len().saturating_sub(offset);
        let capacity = self.steps.step_capacity(remaining, budget);
        offset + step_tokens(offset, budget, remaining, capacity, self.alignment)
    }

    /// A checkpoint anywhere past the pass's first two rows, of a text
    /// prompt (`PrefillCheckpointBytes`).
    fn boundary_bytes(
        &self,
        state: &Qwen4expSession,
        offset: u32,
        end: u32,
        boundary: u32,
    ) -> Option<usize> {
        if boundary <= offset + 1 || boundary >= end {
            return None;
        }
        match self.snapshots.checkpoint_bytes(&state.session, boundary) {
            0 => None,
            bytes => usize::try_from(bytes).ok(),
        }
    }

    /// Tokens the host selected (`Evaluate`, `EvaluateBatch`); without MTP
    /// every decode.
    fn decode(&self, lanes: &mut [DecodeLane<'_, Qwen4expSession>]) -> Vec<Result<()>> {
        let name = self.name;
        let failed = |e: String| runtime(format!("{name} decode failed: {e}"));
        let mut model = self.lock();
        if let [lane] = lanes {
            let result = engine_token(name, lane.token).and_then(|token| {
                Self::ready(&mut model, lane.state)?;
                model.evaluate(&mut lane.state.session, token).map_err(failed)
            });
            return vec![result];
        }
        let mut results = Vec::with_capacity(lanes.len());
        let mut batched = Vec::with_capacity(lanes.len());
        let mut requests = Vec::with_capacity(lanes.len());
        for (i, lane) in lanes.iter_mut().enumerate() {
            let token = engine_token(name, lane.token)
                .and_then(|token| Self::ready(&mut model, lane.state).map(|()| token));
            match token {
                Ok(token) => {
                    batched.push(i);
                    requests.push(AdvanceRequest { session: &mut lane.state.session, token });
                    results.push(Ok(()));
                }
                Err(error) => results.push(Err(error)),
            }
        }
        for (i, result) in batched.into_iter().zip(model.evaluate_batch(&mut requests)) {
            if let Err(e) = result {
                results[i] = Err(failed(e));
            }
        }
        results
    }

    fn speculation(&self) -> Option<&dyn Speculation<Qwen4expSession>> {
        self.drafts().then_some(self as &dyn Speculation<Qwen4expSession>)
    }

    /// Without a drafter, a greedy constrained request's round verifies the
    /// grammar's forced tokens after its anchor in one pass
    /// (`Model::append_forced_span`, Gufo #1855).
    fn constrained_speculation(&self) -> Option<&dyn Speculation<Qwen4expSession>> {
        (!self.drafts()).then_some(self as &dyn Speculation<Qwen4expSession>)
    }

    fn images(&self) -> Option<&Qwen4expImages> {
        self.images.as_ref()
    }

    fn with_stream<T>(&self, f: impl FnOnce(&Stream) -> T) -> T {
        f(self.lock().stream())
    }

    fn try_with_stream<T>(&self, f: impl FnOnce(&Stream) -> T) -> Option<T> {
        match self.model.try_lock() {
            Ok(model) => Some(f(model.stream())),
            Err(TryLockError::Poisoned(poisoned)) => {
                Some(f(PoisonError::into_inner(poisoned).stream()))
            }
            Err(TryLockError::WouldBlock) => None,
        }
    }

    /// An in-pass checkpoint's state in the executor's checkpoint storage,
    /// and the kept trunk rows up to the frontier's.
    fn with_engine_pieces<T>(
        &self,
        state: &Qwen4expSession,
        part: u32,
        layer: u32,
        f: impl FnOnce(&[Piece<'_>]) -> T,
    ) -> Option<T> {
        state.with_held_pieces(part, layer, f)
    }

    /// A prefill that ended without a decode keeps the wide pass scratch;
    /// idle, it goes back to the host, without the model lock.
    fn idle(&self) {
        self.steps.release_wide_passes();
    }

    fn poll_device(&self) -> text::DeviceStatus {
        match self.device_probe.poll() {
            DeviceProbeStatus::Usable => text::DeviceStatus::Usable,
            DeviceProbeStatus::Pending => text::DeviceStatus::Pending,
            DeviceProbeStatus::Lost => text::DeviceStatus::Lost,
        }
    }

    fn batch_fallbacks(&self) -> BatchFallbacks {
        self.batch_fallbacks.snapshot()
    }

    fn text_lora(&self) -> Option<&dyn EngineLora<Qwen4expSession>> {
        self.text_lora.then_some(self as &dyn EngineLora<Qwen4expSession>)
    }
}

/// LoRA adapters and control vectors on the target trunk
/// (`TextLoraCapability` of `Qwen4expTextRunner`, Gufo #1538, #1978): the
/// MTP block and the DFlash2 drafter keep their weights and the adapted
/// target verifies their drafts. Registrations upload under the model's
/// lock, so each upload's memory check sees the factors uploaded before
/// it.
impl EngineLora<Qwen4expSession> for Qwen4expEngine {
    fn register(&self, path: &str) -> Result<TextLoraRegistration> {
        self.lock().register_lora(path)
    }

    fn register_steering(&self, path: &str, kind: TextAdapterKind) -> Result<TextLoraRegistration> {
        self.lock().register_steering(path, kind)
    }

    fn install(
        &self,
        state: &mut Qwen4expSession,
        selection: Option<Arc<TextLoraSelection>>,
    ) -> Result<bool> {
        self.lock().install_lora(&mut state.session, selection).map_err(runtime)
    }

    fn reset_refusal(&self) -> String {
        format!("{} cannot reset a changed adapter selection", self.name)
    }

    /// The factors took device memory: the copy width fits the sessions
    /// again.
    fn finalize_registration(&self, sessions: usize) -> Result<()> {
        self.fit_copy_rows(sessions);
        Ok(())
    }
}

/// MTP cycles: each samples its anchor, drafts with the MTP block and
/// prompt lookup, verifies the chain in one forward and emits the kept
/// prefix; every emitted token is evaluated. Requests decoding together
/// share one cycle (`DecodeBatch`).
impl Speculation<Qwen4expSession> for Qwen4expEngine {
    /// A cycle takes the request's whole remaining budget, which its length
    /// policy reads; the model bounds the verified block.
    fn max_tokens(&self) -> u32 {
        u32::MAX
    }

    fn round_rows(&self) -> usize {
        self.max_verify as usize
    }

    fn concurrency(&self) -> Concurrency {
        Concurrency::Shared
    }

    fn rounds(&self, lanes: &mut [RoundLane<'_, Qwen4expSession>]) -> Vec<Result<Round>> {
        if let [lane] = lanes {
            return vec![self.round_alone(lane)];
        }
        let before: Vec<SpeculativeStats> =
            lanes.iter().map(|lane| lane.state.session.statistics()).collect();
        let width = lanes.len();
        let results = {
            let mut model = self.lock();
            if let Err(error) =
                lanes.iter_mut().try_for_each(|lane| Self::ready(&mut model, lane.state))
            {
                return (0..width).map(|_| Err(error.clone())).collect();
            }
            let mut requests: Vec<DecodeRequest<'_>> = lanes
                .iter_mut()
                .map(|lane| DecodeRequest {
                    session: &mut lane.state.session,
                    max_tokens: lane.budget as usize,
                    sampler: &mut *lane.sampler,
                    stop_at_eos: lane.stop_at_eos,
                })
                .collect();
            model.decode_batch(&mut requests)
        };
        results
            .into_iter()
            .zip(lanes.iter())
            .zip(&before)
            .map(|((result, lane), before)| {
                let decoded =
                    result.map_err(|e| runtime(format!("{} MTP failed: {e}", self.name)))?;
                Ok(self.round(decoded, before, &lane.state.session.statistics()))
            })
            .collect()
    }

    /// The token the next round anchors on, selected from the frontier with
    /// the lane's sampler copy (`SelectNext` as a preview).
    fn preview(&self, lane: &mut RoundLane<'_, Qwen4expSession>) -> Result<Option<Round>> {
        let (token, logprobs) = self.select(lane.state, lane.sampler)?;
        Ok(Some(Round {
            tokens: vec![token],
            logprobs: logprobs.into_iter().collect(),
            ..Round::default()
        }))
    }
}

/// The host's runner over the engine of `traits` and `ops` from `options`
/// (`CreateQwen4expTextRunner`).
pub fn new(
    traits: &'static dyn ModelTraits,
    ops: &'static Qwen4expOps,
    options: &RunnerOptions,
) -> Result<EngineRunner<Qwen4expEngine>> {
    Ok(EngineRunner::new(Qwen4expEngine::load(traits, ops, options)?))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::tests_support::flash_next;
    use gufo_ext_llm::Storage;

    /// The inventory is the continuation layout: the same descriptors in the
    /// same order, the metadata encoded by the engine, rows and private
    /// blocks named by part and layer, pooled and draft rows counted on
    /// their own, the raw rings and the residual in pieces, and the
    /// adapter's identity words.
    #[test]
    fn the_inventory_is_the_continuation_layout() {
        let config = flash_next();
        // Autoregressive, MTP and DFlash2 sessions: the drafter's window is
        // a private block of its own, last.
        for drafter in [0u32, 1, 2] {
            let mtp = drafter == 1;
            let window = if drafter == 2 { crate::dflash2::window_bytes(2560) } else { 0 };
            let layout = Layout::new(&config, mtp, 100_000, 8, window).unwrap();
            assert_eq!(
                layout.components().last().map(|c| c.part == Part::DraftWindow),
                Some(drafter == 2)
            );
            let identity = LayoutIdentity {
                context: 100_000,
                drafter,
                max_speculative: 8,
                prefill_capacity: 4096,
                decode_concurrency: 2,
            };
            let inventory = inventory(&layout, identity);
            assert_eq!(inventory.context(), 100_000);
            assert!(inventory.check().is_ok());
            assert_eq!(inventory.counters(), if mtp { 4 } else { 2 });
            assert_eq!(inventory.components().len(), layout.components().len());
            assert_eq!(inventory.components()[0].counter, 0);
            for (c, component) in layout.components().iter().zip(inventory.components()) {
                assert_eq!(component.descriptor, c.descriptor);
                let counter = match c.part {
                    Part::PooledKeys => counters::BLOCKS,
                    Part::DraftKey | Part::DraftValue => counters::DRAFT,
                    Part::DraftPooledKeys => counters::DRAFT_BLOCKS,
                    _ => 0,
                };
                assert_eq!(component.counter, counter, "{:?}", c.part);
                let pieces =
                    matches!(c.part, Part::RawKeys | Part::DraftRawKeys | Part::DraftResidual);
                match component.storage {
                    Storage::Metadata => assert_eq!(c.part, Part::Metadata),
                    Storage::Pieces { part, layer } => {
                        assert!(pieces, "{:?}", c.part);
                        assert_eq!((part, layer), (part_id(c.part), c.layer));
                    }
                    Storage::State { part, layer } => {
                        assert!(!pieces, "{:?}", c.part);
                        assert_eq!((part, layer), (part_id(c.part), c.layer));
                        assert_ne!(part, 0);
                    }
                    Storage::Position { .. } => panic!("the engine encodes its metadata"),
                    Storage::Planes { .. } => panic!("no component is striped across planes"),
                }
            }
            let words: Vec<u32> = inventory
                .identity()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|w| u32::from_le_bytes(*w))
                .collect();
            assert_eq!(words, [2, SNAPSHOT_PAYLOAD_VERSION, 100_000, drafter, 8, 4096, 2]);
        }
    }

    #[test]
    fn logits_read_as_little_endian_bytes_from_any_offset() {
        let values = [1.0f32, -2.5, 3.25];
        let all: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        for offset in 0..12 {
            for len in 0..=12 - offset {
                let mut out = vec![0xAA; len];
                f32_bytes(&values, offset, &mut out);
                assert_eq!(out, all[offset..offset + len]);
            }
        }
    }

    /// The raw rows past the last complete block, in component order: the
    /// ring's end first, then what wrapped to its start
    /// (`PrivateRegion`).
    #[test]
    fn raw_rows_read_from_the_ring_in_component_order() {
        let row = 8;
        // Within the ring.
        assert_eq!(ring_pieces(10, 1, 4, 16, row), Some(vec![(0, 32..80)]));
        // Wrapping: rows 28..36 sit at ring slots 12..16, then 0..4.
        assert_eq!(ring_pieces(36, 7, 4, 16, row), Some(vec![(0, 96..128), (32, 0..32)]));
        // A frontier on a block keeps no raw row.
        assert_eq!(ring_pieces(32, 8, 4, 16, row), Some(Vec::new()));
        // More rows than the ring holds, blocks past the position.
        assert_eq!(ring_pieces(40, 2, 4, 16, row), None);
        assert_eq!(ring_pieces(3, 1, 4, 16, row), None);
    }

    /// An in-pass checkpoint has every block it completes pooled, before
    /// the indexer's top-k too (Gufo #2151), and its draft block stands one
    /// row behind (`PrefillCheckpointPositions`).
    #[test]
    fn checkpoint_counts_follow_the_pass() {
        let g = Geometry {
            ratio: 4,
            raw_row: 0,
            hidden_row: 0,
            kept_hidden: 0,
            key_row: 0,
            pooled_row: 0,
            vocab: 0,
        };
        let live = Counts { target: 100, blocks: 25, draft: 99, draft_blocks: 24 };
        assert_eq!(
            g.counts_at(live, true, 1000),
            Counts { target: 1000, blocks: 250, draft: 999, draft_blocks: 249 }
        );
        assert_eq!(
            g.counts_at(live, true, 1027),
            Counts { target: 1027, blocks: 256, draft: 1026, draft_blocks: 256 }
        );
        assert_eq!(
            g.counts_at(live, true, 2050),
            Counts { target: 2050, blocks: 512, draft: 2049, draft_blocks: 512 }
        );
        assert_eq!(
            g.counts_at(live, false, 2049),
            Counts { target: 2049, blocks: 512, draft: 0, draft_blocks: 0 }
        );
        assert_eq!(g.counts_at(live, true, 0).draft, 0);
        // Without compression the live counts stand.
        let flat = Geometry { ratio: 0, ..g };
        assert_eq!(flat.counts_at(live, false, 1000).blocks, 25);
    }

    /// A step that ends before the prompt stops on a selection block; one
    /// that the prompt ends does not.
    #[test]
    fn steps_before_the_prompt_end_end_on_the_selection_block() {
        // Capacity-limited from an unaligned frontier: back to the block.
        assert_eq!(step_tokens(5, 100_000, 10_000, 4096, 4), 4095);
        // The prompt ends inside the capacity.
        assert_eq!(step_tokens(5, 100_000, 3000, 4096, 4), 3000);
        // Budget-limited too, which the pool rounds already.
        assert_eq!(step_tokens(5, 1000, 10_000, 4096, 4), 999);
        assert_eq!(step_tokens(4, 1000, 10_000, 4096, 1), 1000);
        // A step shorter than the overhang keeps it.
        assert_eq!(step_tokens(0, 3, 10, 3, 4), 3);
    }
}
