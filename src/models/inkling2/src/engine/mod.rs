//! The Inkling 2 Mini engine (`engine.{hpp,cpp}`): the weights on the
//! device, sessions, prefill in passes of up to 6,144 tokens (layer groups,
//! cancellation points, in-pass checkpoints, a logits sink), and decode and
//! verification steps of up to 64 rows as one captured graph per shape,
//! whose per-step inputs (tokens, positions, the sessions' slot entries) sit
//! at fixed device addresses.
//!
//! Every launch keeps the C++ arguments and order. Where this port differs:
//!
//! - A prefill split into layer groups returns between them instead of
//!   calling back (`PrefillYield::yield`; [`Engine::begin_forward`],
//!   [`Engine::resume_forward`]): the session holds the paused pass, which
//!   owns what it carries from one group to the next that another session's
//!   work could reach (the spilled activations and drafter features, its
//!   checkpoints' storage). The C++ yield's spill, synchronization, unspill,
//!   dense work items and message mixes run at the same points, in the same
//!   order. Its spill area is the engine's while no other paused pass holds
//!   it, else the pass's own, as a pass inside another's pause makes its own
//!   checkpoint storage (`cp_busy`).
//! - The prefill's side stream (`ps`) is a [`gufo_hip::Fork`] of the main
//!   stream: its start and end events are the C++ `ev_fork`/`ev_join` and
//!   `ev_bank`/`ev_msg[b]`, waited for at the same points in both streams.
//!   The fork records its end event when it ends, so the C++ record right
//!   after the side's launches is issued later on the host, at the same
//!   place in the side stream (`ev_join` after the main stream's q and gate
//!   launches, `ev_msg` where the next visit waits). A yield ends the open
//!   message fork after both streams drained (a record and a wait without
//!   work); the resume mixes the messages again, as in the C++.
//! - Graphs come from [`gufo_hip::GraphCache`]: a new shape runs eagerly
//!   once, the second step captures, later ones replay (the C++ captures at
//!   the first step). The losing layout of the prefetch calibration keeps its
//!   graph.
//! - The dense GEMMs' work items come from `gemm_dense_items` on the device
//!   per ubatch shape (and for the rows the last visit keeps), not from a
//!   host upload.
//! - Router configurations other than 128 experts with 8 per token are
//!   refused at load (RouterTopK is not ported).
//! - The drafter (DFlash2, [`Engine::attach_drafter`]) works on
//!   the same stream: its injections after decode steps and commits and its
//!   proposals run there in the C++ order, where the C++ queues them on the
//!   decode stream. The decode graphs' feature copies are 2D copy nodes
//!   ([`gufo_hip::Stream::graph_copy_2d`], the C++ `hipMemcpy2DAsync`).
//! - The ubatch's drafter rows (`draft_from`, `draft_ranges`) are locals of
//!   the pass, so a yield neither saves nor restores them; the features'
//!   yield spill is F16 like the features (the C++ sizes it in floats).
//! - An interior checkpoint's drafter context and Markov vector (unused
//!   since the DSpark drafter's removal, kept as the C++ keeps it) stay with
//!   its convolution histories in the storage [`Engine::forward_through`]
//!   hands over ([`CheckpointStorage`]).
//! - A drafter attaches before the first session and only once: the call
//!   refuses otherwise (the C++ documents the order and does not check it).
//! - Vision input rows ([`InputRows`]) replace embeddings as in the C++.
//! - Text adapters ([`Engine::register_lora`],
//!   [`Engine::register_steering`], [`Engine::install_lora`]): an adapted
//!   step runs eagerly with its plan's updates, a steering-only plan with
//!   one term per site runs the captured stock step with its terms fused
//!   (graphs apart from stock); a step's rows whose logits are not finite
//!   fail with [`Error::Nonfinite`] (`lora`).

mod decode;
mod lora;
mod model;
mod prefill;
mod scratch;

use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use gufo_core::gguf::Gguf;
use gufo_hip::vmm::{SessionState, StateRegion};
use gufo_hip::{
    CodeObjectLoad, DeviceBuffer, DeviceSlice, Event, F16, GgmlType, GraphCache, HipError,
    LaunchError, MappedFile, SlotBatch, SlotCaches, SlotTable, Stream,
};
use gufo_inkling2_kernels as k;
use gufo_lora::device::{DeviceLoraModel, DeviceLoraPlan};
use gufo_mem::{StateAccount, StateBytes};

use crate::config::Inkling2Config;
use crate::device_weights::DeviceWeights;
use crate::drafter::{self, Drafter};
use crate::state_layout::{
    DraftShape, SessionBuffers, SessionStateLayout, UBATCH, VISITS, WINDOW_ROWS,
    can_capture_in_pass, declare_session_state, next_pass, slot_phys,
};
use crate::weights::Inkling2Weights;

use model::Model;
pub(crate) use scratch::CP_CONV_FLOATS;
use scratch::{Decode, Prefill};

pub(crate) const EMBD: usize = k::sizes::EMBD;
pub(crate) const Q: usize = k::sizes::Q;
pub(crate) const KV: usize = k::sizes::KV;
pub(crate) const REL: usize = k::sizes::REL;
pub(crate) const CONV_CHANNELS: usize = k::sizes::CONV_CHANNELS;
pub(crate) const CONV_OFF_K: usize = 0;
pub(crate) const CONV_OFF_V: usize = 1024;
pub(crate) const CONV_OFF_ATTN: usize = 2048;
pub(crate) const CONV_OFF_FFN: usize = 2048 + 2304;
/// Rows of a prefill logits chunk (`kLogitChunk`).
pub(crate) const LOGIT_CHUNK: usize = 64;
/// Rows of a decode or verification step (`kMaxB`).
pub(crate) const MAX_B: usize = 64;
/// Rows a weight GEMV or attention launch takes; wider steps run as
/// consecutive launches of at most this many rows (`kChunk`).
pub(crate) const CHUNK: usize = 8;
/// Steps of at least this many rows run the dense Q8 GEMVs through int8
/// WMMA (`kMmaRows`).
pub(crate) const MMA_ROWS: usize = CHUNK + 1;
/// The LM head and the three-input projections take the WMMA path from a
/// full chunk (`kMmaHeadRows`).
pub(crate) const MMA_HEAD_ROWS: usize = CHUNK;
/// Verification steps from this many rows group the expert pairs
/// (`kGroupedVerifyRows`, `kGroupedBatchVerifyRows`).
pub(crate) const GROUPED_VERIFY_ROWS: usize = 4;
pub(crate) const GROUPED_BATCH_VERIFY_ROWS: usize = 6;
/// Long ubatches take the messages' inverse RMS from their mix
/// (`kMsgInvTokens`).
pub(crate) const MSG_INV_TOKENS: usize = 1024;
/// A visit of a longer ubatch also checks for cancellation between its
/// attention and expert halves (`kMidVisitCancelTokens`).
pub(crate) const MID_VISIT_CANCEL_TOKENS: usize = 2048;
/// Ubatches at least this long use 128-token GEMM tiles (`kWideTileTokens`).
pub(crate) const WIDE_TILE_TOKENS: usize = 256;
/// ... and from this length 256-token tiles, dense and routed experts
/// (`kTile256Tokens`).
pub(crate) const TILE256_TOKENS: usize = 512;
/// Token strides (floats) of the decode buffers (`kSIn`, `kSCtl`, `kSProj`).
pub(crate) const S_IN: usize = 3 * EMBD;
pub(crate) const S_CTL: usize = 4 * EMBD;
pub(crate) const S_PROJ: usize = k::sizes::PROJ;
/// Splits of the decode attention's workspaces (`kMaxSplit`).
pub(crate) const MAX_SPLIT: usize = 256;
/// Blocks of the decode weight prefetch (`kPrefetchBlocks`).
pub(crate) const PREFETCH_BLOCKS: u32 = 8;

/// Checkpoints a prefill pass captures inside itself
/// (`Engine::kMaxPassCheckpoints`).
pub const MAX_PASS_CHECKPOINTS: usize = 8;
/// Sessions of a decode batch (`kMaxDecodeBatch`).
pub const MAX_DECODE_BATCH: usize = 8;
/// Rows of one session's verification (`kMaxVerifyRows`) and of a
/// verification of several sessions (`kMaxBatchVerifyRows`).
pub const MAX_VERIFY_ROWS: usize = 64;
pub const MAX_BATCH_VERIFY_ROWS: usize = 32;
/// Rows backed past the last written one (`Session::kKvMarginRows`).
pub const KV_MARGIN_ROWS: usize = crate::state_layout::KV_MARGIN_ROWS;
/// Floats of one token's drafter features, `[4][2304]` (`kFeatureFloats`).
pub(crate) const FEATURE_FLOATS: usize = drafter::FEATURE_FLOATS;

/// The drafter feature a visit slot's input is (`FeatureIndex`): the inputs
/// of slots 5, 29 and 47 (visits 5, 23 and 41); feature 3 is the final
/// normed output.
pub(crate) fn feature_index(slot: usize) -> Option<usize> {
    match slot {
        5 => Some(0),
        29 => Some(1),
        47 => Some(2),
        _ => None,
    }
}

/// Why an engine call failed. A cancelled prefill (`PrefillCancelled`)
/// leaves the session's state partly written: the caller resets or restores
/// it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    Cancelled,
    /// An adapted step's logits hold a value that is not finite
    /// (`ReportNonfiniteLora`): a decode lane did not advance, a
    /// verification lane keeps no rows, a prefill pass wrote its rows.
    Nonfinite,
    /// An argument the engine refuses (`std::invalid_argument`).
    Invalid(String),
    Failed(String),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Cancelled => f.write_str("generation cancelled"),
            Self::Nonfinite => f.write_str("adapted target produced nonfinite logits"),
            Self::Invalid(why) | Self::Failed(why) => f.write_str(why),
        }
    }
}

impl std::error::Error for Error {}

impl From<LaunchError> for Error {
    fn from(e: LaunchError) -> Self {
        Self::Failed(format!("inkling2: {e}"))
    }
}

impl From<HipError> for Error {
    fn from(e: HipError) -> Self {
        Self::Failed(format!("inkling2: {e}"))
    }
}

pub type Result<T> = std::result::Result<T, Error>;

fn fail<T>(why: &str) -> Result<T> {
    Err(Error::Failed(format!("inkling2: {why}")))
}

fn invalid<T>(why: &str) -> Result<T> {
    Err(Error::Invalid(format!("inkling2: {why}")))
}

/// Each failed lane of a step (`ReportNonfiniteLora`): into its outcome
/// slot, or, without slots, the first as the call's error, after every
/// finite lane went on.
fn report_lanes(
    failed: impl Iterator<Item = bool>,
    failures: Option<&mut [Option<Error>]>,
) -> Result<()> {
    match failures {
        Some(slots) => {
            for (slot, failed) in slots.iter_mut().zip(failed) {
                if failed {
                    *slot = Some(Error::Nonfinite);
                }
            }
            Ok(())
        }
        None => {
            let mut failed = failed;
            if failed.any(|f| f) { Err(Error::Nonfinite) } else { Ok(()) }
        }
    }
}

/// The cache layer's view of a session's writes (`SessionHooks`).
pub trait SessionHooks: Send {
    /// Rows `[first, end)` of the session's K/V are about to be written
    /// (`BeforeWrite`).
    fn before_write(&mut self, first: usize, end: usize) -> std::result::Result<(), String>;
}

/// Receives the logits of prefill rows `[first, first + count)`, row after
/// row (`LogitsSink`).
pub type LogitsSink<'a> = &'a mut dyn FnMut(usize, usize, &[f32]);
/// Receives in-pass checkpoint `index` (`PrefillCheckpointConsumer`).
pub type CheckpointConsumer<'a> = &'a mut dyn FnMut(usize, &PrefillCheckpoint<'_>) -> Result<()>;
/// Receives a prefill's first row after each visit (`Tap`).
pub type Tap = Box<dyn FnMut(usize, &str, &[f32]) + Send>;

/// What one call of a prefill pass takes besides the pass itself
/// ([`Engine::begin_forward`], [`Engine::resume_forward`]); every field may
/// differ from call to call.
#[derive(Default)]
pub struct PassCall<'a> {
    /// Receives every row's logits as each ubatch ends (`LogitsSink`).
    pub sink: Option<LogitsSink<'a>>,
    /// Polled at the cancellation points between visits
    /// (`PrefillYield::cancelled`): true stops the pass with
    /// [`Error::Cancelled`].
    pub cancelled: Option<&'a dyn Fn() -> bool>,
    /// Rows that replace embeddings of the pass's tokens: the same in every
    /// call of a pass.
    pub rows: &'a [InputRows<'a>],
    /// Receives the in-pass checkpoints as each ubatch ends
    /// (`PrefillCheckpointConsumer`).
    pub on_checkpoint: Option<CheckpointConsumer<'a>>,
}

impl PassCall<'_> {
    /// The same inputs for another call.
    pub fn reborrow(&mut self) -> PassCall<'_> {
        PassCall {
            sink: match &mut self.sink {
                Some(sink) => Some(&mut **sink),
                None => None,
            },
            cancelled: self.cancelled,
            rows: self.rows,
            on_checkpoint: match &mut self.on_checkpoint {
                Some(consumer) => Some(&mut **consumer),
                None => None,
            },
        }
    }
}

/// Where a prefill pass stands after [`Engine::begin_forward`] or
/// [`Engine::resume_forward`].
pub enum ForwardProgress {
    /// Between two layer groups, with the device idle: the session holds
    /// the rest of the pass and takes no call but
    /// [`Engine::resume_forward`], [`Engine::release_pass`] and
    /// [`Engine::reset`]; other sessions may use the engine meanwhile.
    Paused,
    /// The pass ended; with `keep_checkpoints`, its interior checkpoints'
    /// storage, as [`Engine::forward_through`] returns it.
    Done(Option<CheckpointStorage>),
}

/// Rows that replace the normed embeddings of batch positions
/// `[first, first + count)` (`InputRows`; image rows), `[count][2304]`.
pub struct InputRows<'a> {
    pub first: usize,
    pub count: usize,
    pub rows: DeviceSlice<'a, f32>,
}

/// One in-pass checkpoint (`PrefillCheckpoint`): the session's state after
/// `position` tokens. `conv` is the `[48][6656][3]` convolution histories
/// of an interior checkpoint (none at the pass's end, where the session's
/// own are current), `logits` its logits (empty at the end: the session's).
/// With a drafter, `draft_f` is an interior checkpoint's (unused) Markov
/// vector `[2304]` (none at the end: the session's) and the drafter context
/// holds rows `[draft_first, draft_valid)`, the last of them `draft_f_pos`.
pub struct PrefillCheckpoint<'a> {
    pub position: usize,
    pub valid_end: usize,
    /// The checkpoint's place in the pass's checkpoint storage (interior
    /// checkpoints; [`Engine::forward_through`] hands the storage over):
    /// its convolution histories' and Markov vector's.
    pub slot: Option<usize>,
    pub conv: Option<DeviceSlice<'a, f32>>,
    pub logits: &'a [f32],
    pub draft_f: Option<DeviceSlice<'a, f32>>,
    pub draft_first: usize,
    pub draft_valid: usize,
    /// None: nothing injected (`static_cast<size_t>(-1)`; no drafter).
    pub draft_f_pos: Option<usize>,
}

/// A drafter context (`Drafter::State`'s bounds): rows `[first, valid)` are
/// injected, the last of them `f_pos`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DraftContext {
    pub first: usize,
    pub valid: usize,
    pub f_pos: Option<usize>,
}

/// The interior checkpoints' state a pass of [`Engine::forward_through`]
/// kept, by [`PrefillCheckpoint::slot`]: the convolution histories
/// `[slot][48][6656][3]` and, with a drafter, the Markov vectors
/// `[slot][2304]` and the drafter contexts (`cp_conv`, `cp_draft_f` and the
/// checkpoints' `draft_*`). Give it back with
/// [`Engine::return_checkpoint_storage`].
pub struct CheckpointStorage {
    pub conv: DeviceBuffer<f32>,
    pub draft_f: Option<DeviceBuffer<f32>>,
    pub draft: Vec<Option<DraftContext>>,
}

impl CheckpointStorage {
    /// Floats of the convolution histories (`conv`).
    pub fn len(&self) -> usize {
        self.conv.len()
    }

    pub fn is_empty(&self) -> bool {
        self.conv.is_empty()
    }

    /// The convolution histories of checkpoint slot `slot`.
    pub fn conv(&self, slot: usize) -> Option<DeviceSlice<'_, f32>> {
        let end = (slot + 1) * CP_CONV_FLOATS;
        (end <= self.conv.len()).then(|| self.conv.slice(slot * CP_CONV_FLOATS..end))
    }

    /// The Markov vector of checkpoint slot `slot` (with a drafter).
    pub fn draft_f(&self, slot: usize) -> Option<DeviceSlice<'_, f32>> {
        let f = self.draft_f.as_ref()?;
        let end = (slot + 1) * EMBD;
        (end <= f.len()).then(|| f.slice(slot * EMBD..end))
    }

    /// The drafter context of checkpoint slot `slot` (with a drafter).
    pub fn draft(&self, slot: usize) -> Option<DraftContext> {
        self.draft.get(slot).copied().flatten()
    }
}

/// One session's proposal of a batch (`Engine::ProposeRequest`): up to `n`
/// drafts after `anchor` at the session's position into `out`, and
/// optionally each one's draft probability; `done` receives how many were
/// drafted.
pub struct ProposeRequest<'a> {
    pub session: &'a mut Session,
    pub anchor: i32,
    pub n: usize,
    pub out: &'a mut [i32],
    pub confidence: Option<&'a mut [f32]>,
    pub more: Option<drafter::More<'a>>,
    pub coupled: Option<&'a drafter::Coupled>,
    pub done: usize,
}

/// A row sampled on the device: linear sampling with temperature and
/// min-p from the uniform `u` (`LinearSample`).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct LinearSample {
    pub temperature: f32,
    pub min_p: f32,
    pub u: f64,
}

/// One session of the engine (`Session`): per visit slot a K and a V row
/// stream and a convolution history (in its slot table), the last token's
/// logits, the position, an uncommitted verification and, with a drafter,
/// its context (`draft_`).
pub struct Session {
    engine: u64,
    table: SlotTable<F16, f32>,
    logits: DeviceBuffer<f32>,
    host_logits: Vec<f32>,
    logits_stale: bool,
    pos: usize,
    verify_rows: usize,
    verify_row0: usize,
    bytes: usize,
    account: Option<Arc<StateAccount>>,
    /// The global slots' K/V regions.
    regions: Vec<Arc<StateRegion>>,
    hooks: Option<Box<dyn SessionHooks>>,
    /// The drafter's context rows and Markov vector, with a drafter.
    draft: Option<drafter::State>,
    /// A prefill pass stopped between two layer groups.
    paused: Option<Box<prefill::PausedPass>>,
    /// The installed adapter selection's updates (`lora_`).
    lora: Option<DeviceLoraPlan>,
}

impl Session {
    pub fn position(&self) -> usize {
        self.pos
    }

    /// A prefill pass of the session waits between two layer groups
    /// ([`ForwardProgress::Paused`]).
    pub fn paused(&self) -> bool {
        self.paused.is_some()
    }

    pub fn has_logits(&self) -> bool {
        self.logits_stale || !self.host_logits.is_empty()
    }

    pub fn allocated_bytes(&self) -> usize {
        self.bytes
    }

    pub fn account(&self) -> Option<&Arc<StateAccount>> {
        self.account.as_ref()
    }

    pub fn set_hooks(&mut self, hooks: Option<Box<dyn SessionHooks>>) {
        self.hooks = hooks;
    }

    /// Backs rows `[0, end)` of the global K/V and a margin
    /// (`EnsureRows`).
    pub fn ensure_rows(&self, end: usize) -> Result<()> {
        for region in &self.regions {
            region
                .ensure(end + KV_MARGIN_ROWS)
                .map_err(|e| Error::Failed(format!("inkling2: cannot back K/V rows: {e}")))?;
        }
        Ok(())
    }

    /// Before rows `[first, end)` are written: backs them, and pages a
    /// checkpoint shares become the session's own where the write lands in
    /// them (appends keep the rows before `first`), with one settle for every
    /// region (`BackRows`).
    pub fn back_rows(&self, first: usize, end: usize) -> Result<()> {
        self.ensure_rows(end)?;
        let Some(front) = self.regions.first() else {
            return Ok(());
        };
        for region in &self.regions {
            region
                .prepare_write(first, end, first)
                .map_err(|e| Error::Failed(format!("inkling2: cannot prepare K/V rows: {e}")))?;
        }
        front
            .settle_remaps()
            .map_err(|e| Error::Failed(format!("inkling2: cannot settle K/V pages: {e}")))
    }

    /// Before a restore of `rows` rows: releases what others share, settles,
    /// and backs the rows (`PrepareRestore`).
    pub fn prepare_restore(&self, rows: usize) -> Result<()> {
        for region in &self.regions {
            let _ = region.restore(&[], rows);
        }
        if let Some(front) = self.regions.first() {
            front
                .settle_remaps()
                .map_err(|e| Error::Failed(format!("inkling2: cannot settle K/V pages: {e}")))?;
        }
        self.ensure_rows(rows)
    }

    /// The session's slot table: per visit slot its K and V row streams
    /// and its convolution history.
    pub(crate) fn table(&self) -> &SlotTable<F16, f32> {
        &self.table
    }

    pub(crate) fn table_mut(&mut self) -> &mut SlotTable<F16, f32> {
        &mut self.table
    }

    /// Where the last token's logits are (`HasLogits`, `LogitsOut`).
    pub(crate) fn frontier_logits(&self) -> FrontierLogits<'_> {
        if self.logits_stale {
            FrontierLogits::Device(self.logits.as_slice())
        } else if self.host_logits.is_empty() {
            FrontierLogits::None
        } else {
            FrontierLogits::Host(&self.host_logits)
        }
    }

    /// The frontier after a restore: the position and, when given, the
    /// logits (`SetFrontier`). The drafter context of a shorter prefix stays
    /// valid; a restore of rows, histories or the Markov vector dropped it
    /// already ([`Session::drop_draft_context`]).
    pub(crate) fn set_frontier(&mut self, position: usize, logits: Option<Vec<f32>>) {
        self.pos = position;
        if let Some(d) = &mut self.draft {
            d.valid = d.valid.min(position);
            if d.first > d.valid {
                d.first = 0;
                d.valid = 0;
            }
        }
        self.host_logits = logits.unwrap_or_default();
        self.logits_stale = false;
        self.verify_rows = 0;
        self.verify_row0 = 0;
    }

    /// The drafter's context rows and Markov vector (with a drafter).
    pub(crate) fn draft(&self) -> Option<&drafter::State> {
        self.draft.as_ref()
    }

    pub(crate) fn draft_mut(&mut self) -> Option<&mut drafter::State> {
        self.draft.as_mut()
    }

    /// The drafter context's bounds (`SessionStateAccess::DraftOut`).
    pub fn draft_context(&self) -> Option<DraftContext> {
        self.draft.as_ref().map(|d| DraftContext { first: d.first, valid: d.valid, f_pos: d.f_pos })
    }

    /// A restore writes the session's rows, histories or Markov vector: the
    /// drafter context is dropped until the restore validates (`RowsIn`,
    /// `ConvVisitIn`, `DraftFIn`).
    pub(crate) fn drop_draft_context(&mut self) {
        if let Some(d) = &mut self.draft {
            d.first = 0;
            d.valid = 0;
        }
    }

    /// After [`Session::set_frontier`]: the restored drafter context, when
    /// it reaches the frontier (rows a window still holds up to the last
    /// token); anything else restarts at the frontier
    /// (`SessionStateAccess::DraftIn`). `f_pos` is the checkpoint's 64-bit
    /// field (`u64::MAX`: none).
    pub(crate) fn draft_in(&mut self, first: u64, valid: u64, f_pos: u64) {
        let pos = self.pos;
        let Some(d) = &mut self.draft else {
            return;
        };
        d.first = 0;
        d.valid = 0;
        d.f_pos = None;
        if valid != pos as u64 || first > valid || pos == 0 || f_pos != (pos - 1) as u64 {
            return;
        }
        d.first = first as usize;
        d.valid = valid as usize;
        d.f_pos = Some(f_pos as usize);
    }

    /// A verification wrote rows past the frontier that no commit has kept
    /// yet.
    pub fn verifying(&self) -> bool {
        self.verify_rows != 0
    }

    fn before_write(&mut self, first: usize, end: usize) -> Result<()> {
        if let Some(hooks) = &mut self.hooks {
            hooks.before_write(first, end).map_err(Error::Failed)?;
        }
        self.back_rows(first, end)
    }
}

/// Where a session's last-token logits are ([`Session::frontier_logits`]).
pub(crate) enum FrontierLogits<'a> {
    None,
    Host(&'a [f32]),
    /// A step left them on the device.
    Device(DeviceSlice<'a, f32>),
}

/// A decode or verification graph's shape (`graphs`, `vgraphs` keys).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct GraphKey {
    pub ctx: u32,
    pub rows: u32,
    pub verify: bool,
    /// A verification of several sessions.
    pub several: bool,
    pub prefetch: bool,
}

static NEXT_ENGINE: AtomicU64 = AtomicU64::new(1);

/// The engine (`Engine`).
pub struct Engine {
    id: u64,
    stream: Stream,
    /// The decode weight prefetch's side stream (`dps`) and its fork events.
    side: Stream,
    pf_start: Event,
    pf_done: Event,
    /// The last two cancellation points' ends (`ev_visit`).
    visit_events: [Event; 2],
    /// The prefill's side stream (`ps`) and its fork, join and message
    /// events.
    prefill_side: prefill::SideStream,
    model: Model,
    prefill: Prefill,
    decode: Decode,
    /// `[64][n_vocab_text]` logits of a prefill chunk or a step's rows
    /// (`logits_d`).
    logits: DeviceBuffer<f32>,
    slots: SlotBatch,
    graphs: GraphCache<GraphKey>,
    /// The graphs of steps with a steering-only plan fused in, and the
    /// steering they bake (`kSteerGraphBit`, `steer_graph_identity_`).
    steered_graphs: GraphCache<GraphKey>,
    steer_identity: u64,
    decode_prefetch: bool,
    layout: SessionStateLayout,
    max_context: u32,
    ubatch: u32,
    ring_window: u32,
    weight_bytes: usize,
    tap: Option<Tap>,
    /// The attached drafter (`dsp`).
    drafter: Option<Drafter>,
    /// A session was made since the load (the drafter attaches before).
    sessions_made: bool,
    /// The model's identity for adapter registrations, the scratch of
    /// adapted steps (made with the first registration) and the GGUF's
    /// architecture, which an adapter names.
    lora_model: DeviceLoraModel,
    lora: Option<lora::LoraScratch>,
    architecture: String,
    _file: Arc<MappedFile>,
}

impl Engine {
    /// Loads the model of `file` for sessions of up to `max_context`
    /// positions (`Create`): binds and uploads the weights, makes the
    /// engine's device copies and scratch, and measures whether the decode
    /// weight prefetch pays (`CalibrateDecodePrefetch`).
    pub fn create(file: Arc<MappedFile>, max_context: u32) -> Result<Self> {
        // The kernels' code objects load while the header is parsed.
        let code_objects = CodeObjectLoad::start(k::load_code_objects);
        if max_context == 0 {
            return fail("context must be positive");
        }
        let props = gufo_hip::device_properties(0)?;
        if props.warp_size != 32 {
            return fail("wave32 device required");
        }
        let (weights, dw, stream, architecture) = {
            let gguf =
                Gguf::parse(file.bytes()).map_err(|e| Error::Failed(format!("inkling2: {e}")))?;
            let architecture =
                String::from_utf8_lossy(gguf.string("general.architecture").unwrap_or_default())
                    .into_owned();
            let weights = Inkling2Weights::bind(&gguf, file.bytes())
                .map_err(|e| Error::Failed(format!("inkling2: {e}")))?;
            // Sessions' global K/V take pages as their rows are written.
            gufo_hip::vmm::enable_demand_mapping();
            let stream = Stream::new()?;
            let dw =
                DeviceWeights::upload(&stream, &file, &gguf, &weights).map_err(Error::Failed)?;
            (weights, dw, stream, architecture)
        };
        let weight_bytes = dw.bytes();
        let model = Model::load(&stream, &weights, dw)?;
        // Init read the small tensors it converts through the mapping;
        // nothing reads it again.
        file.release_pages();
        let c = &model.config;
        let vocab = c.n_vocab_text;
        let embd_rows = model.token_embd.rows();
        let ubatch = UBATCH;
        let ring_window = WINDOW_ROWS as u32;
        let prefill = Prefill::new(&stream, ubatch as usize, embd_rows, model.generic_moe())?;
        let decode = Decode::new(&stream, c.core_len() as usize, vocab, embd_rows)?;
        let logits = scratch::alloc(&stream, LOGIT_CHUNK * vocab as usize)?;
        let slots = SlotBatch::new(&stream, MAX_B, VISITS)?;
        let layout =
            declare_session_state(c, max_context, ring_window + ubatch, &DraftShape::none())
                .map_err(Error::Failed)?;
        code_objects
            .wait()
            .map_err(|e| Error::Failed(format!("inkling2: kernel code objects: {e}")))?;
        let mut engine = Self {
            id: NEXT_ENGINE.fetch_add(1, Ordering::Relaxed),
            side: Stream::new()?,
            pf_start: Event::new()?,
            pf_done: Event::new()?,
            visit_events: [Event::new()?, Event::new()?],
            prefill_side: prefill::SideStream::new()?,
            stream,
            model,
            prefill,
            decode,
            logits,
            slots,
            graphs: GraphCache::new(),
            steered_graphs: GraphCache::new(),
            steer_identity: 0,
            decode_prefetch: false,
            layout,
            max_context,
            ubatch,
            ring_window,
            weight_bytes,
            tap: None,
            drafter: None,
            sessions_made: false,
            lora_model: DeviceLoraModel::new(),
            lora: None,
            architecture,
            _file: file,
        };
        engine.calibrate_decode_prefetch()?;
        // The calibration's scratch session is gone: a drafter may attach.
        engine.sessions_made = false;
        Ok(engine)
    }

    /// Replayed one-session decode steps of a scratch session, as in
    /// serving: alternates the layouts with and without the weight prefetch
    /// and keeps the faster (the first round captures and is not timed; a
    /// tie keeps the plain layout). The layouts' logits are identical.
    fn calibrate_decode_prefetch(&mut self) -> Result<()> {
        let mut session = self.new_session()?;
        let mut best = [f64::INFINITY; 2];
        let mut token = 0i32;
        // Two warm-up rounds: the first step of a shape runs eagerly, the
        // second captures (the C++ captures at the first).
        for round in 0..5 {
            for (layout, best) in best.iter_mut().enumerate() {
                self.decode_prefetch = layout == 1;
                let start = Instant::now();
                let argmax = self.step(&mut session, token)?;
                let elapsed = start.elapsed().as_secs_f64();
                token = argmax;
                if round > 1 {
                    *best = best.min(elapsed);
                }
            }
        }
        self.decode_prefetch = best[1] < best[0];
        eprintln!(
            "inkling2: decode weight prefetch {} (step {:.2} ms with it, {:.2} ms without)",
            if self.decode_prefetch { "on" } else { "off" },
            best[1] * 1e3,
            best[0] * 1e3
        );
        Ok(())
    }

    pub fn config(&self) -> &Inkling2Config {
        &self.model.config
    }

    pub fn weight_bytes(&self) -> usize {
        self.weight_bytes
    }

    /// Device bytes one session claims: where state is demand-mapped, the
    /// whole pages its regions reserve (fixed buffers at their size), else
    /// the sizes of its allocations.
    pub fn session_bytes(&self) -> usize {
        let count =
            if gufo_hip::vmm::demand_mapped() { StateBytes::Pages } else { StateBytes::Size };
        self.layout.session_bytes(count)
    }

    /// The pages of [`Engine::session_bytes`] in demand-mapped regions.
    pub fn demand_mapped_bytes(&self) -> usize {
        if gufo_hip::vmm::demand_mapped() {
            self.layout.context_bytes(StateBytes::Pages)
        } else {
            0
        }
    }

    /// Most tokens of one prefill pass (`kUbatch`).
    pub fn ubatch(&self) -> u32 {
        self.ubatch
    }

    /// Tokens of the next prefill pass when `remaining` tokens are left
    /// (`NextPass`).
    pub fn next_pass(&self, remaining: usize) -> usize {
        next_pass(remaining, self.ubatch)
    }

    pub fn max_context(&self) -> u32 {
        self.max_context
    }

    /// Rows of a sliding-window ring: the window and one ubatch.
    pub fn ring_rows(&self) -> u32 {
        self.ring_window + self.ubatch
    }

    /// Per-visit taps of a prefill's first token after each visit (the
    /// oracle comparison, `SetTap`).
    pub fn set_tap(&mut self, tap: Option<Tap>) {
        self.tap = tap;
    }

    /// A session at position 0 (`NewSession`).
    pub fn new_session(&mut self) -> Result<Session> {
        let mut state = SessionState::create(&self.stream, &self.layout.declaration, true)
            .map_err(|e| Error::Failed(format!("inkling2: session state: {e}")))?;
        let bytes = state.allocated_bytes();
        let account = state.account().cloned();
        let buffers = SessionBuffers::take(&mut state, &self.layout).map_err(Error::Failed)?;
        let ring = self.ring_rows();
        let mut regions = Vec::new();
        let mut slots = Vec::with_capacity(VISITS);
        let SessionBuffers { k, v, conv, table, logits, draft_k, draft_v, draft_f } = buffers;
        for (i, (k, v)) in k.into_iter().zip(v).enumerate() {
            let global = self.model.config.global_layer[slot_phys(i)];
            if global {
                for b in [&k, &v] {
                    if let Some(region) = b.state_region() {
                        regions.push(Arc::clone(region));
                    }
                }
            }
            let rows = if global { self.max_context } else { ring };
            slots.push(SlotCaches { k, v, rows });
        }
        let table = SlotTable::with_histories(&self.stream, table, slots, conv)?;
        let draft = match (&self.drafter, draft_f) {
            (None, _) => None,
            (Some(_), Some(f))
                if draft_k.len() == drafter::LAYERS && draft_v.len() == drafter::LAYERS =>
            {
                Some(drafter::State {
                    k: draft_k,
                    v: draft_v,
                    cap: vec![ring as usize; drafter::LAYERS],
                    window: vec![true; drafter::LAYERS],
                    f,
                    first: 0,
                    valid: 0,
                    f_pos: None,
                })
            }
            (Some(_), _) => return fail("session state without the drafter's buffers"),
        };
        self.sessions_made = true;
        let mut s = Session {
            engine: self.id,
            table,
            logits,
            host_logits: Vec::new(),
            logits_stale: false,
            pos: 0,
            verify_rows: 0,
            verify_row0: 0,
            bytes,
            account,
            regions,
            hooks: None,
            draft,
            paused: None,
            lora: None,
        };
        self.reset(&mut s)?;
        Ok(s)
    }

    /// Back to position 0: zero convolution histories, no logits (`Reset`).
    /// A paused prefill pass of the session is released.
    pub fn reset(&mut self, s: &mut Session) -> Result<()> {
        if s.engine != self.id {
            return fail("a session of another engine");
        }
        self.release_pass(s);
        if let Some(histories) = s.table.shared_histories_mut() {
            self.stream.fill_bytes(histories, 0)?;
        }
        self.stream.synchronize()?;
        s.pos = 0;
        s.host_logits.clear();
        s.logits_stale = false;
        s.verify_rows = 0;
        s.verify_row0 = 0;
        if let Some(d) = &mut s.draft {
            d.clear();
        }
        Ok(())
    }

    /// The session is this engine's and takes work: no prefill pass of it
    /// is paused.
    fn own(&self, s: &Session) -> Result<()> {
        if s.engine != self.id {
            return fail("a session of another engine");
        }
        if s.paused.is_some() {
            return fail("the session's prefill pass is paused");
        }
        Ok(())
    }

    /// The last token's logits (`Session::logits`): copied from the device
    /// when a step left them there.
    pub fn logits<'s>(&self, s: &'s mut Session) -> Result<&'s [f32]> {
        if s.logits_stale {
            // The step that left them synchronized the stream.
            s.host_logits.resize(self.model.config.n_vocab_text as usize, 0.0);
            self.stream.download(s.logits.as_slice(), &mut s.host_logits)?;
            s.logits_stale = false;
        }
        Ok(&s.host_logits)
    }

    /// Whether a checkpoint at `boundary` can be captured inside the
    /// prefill pass of `consumed` tokens from `offset` (`CanCaptureInPass`).
    pub fn can_capture_in_pass(&self, offset: usize, consumed: usize, boundary: usize) -> bool {
        can_capture_in_pass(offset, consumed, boundary, self.ubatch, self.ring_window)
    }

    /// Device bytes of one interior checkpoint's state
    /// (`PrefillCheckpointScratchBytes`): its convolution histories and,
    /// with a drafter, its Markov vector.
    pub fn prefill_checkpoint_scratch_bytes(&self) -> usize {
        CP_CONV_FLOATS * size_of::<f32>()
            + if self.drafter.is_some() { EMBD * size_of::<f32>() } else { 0 }
    }

    /// Makes the yield spill area now (`ReserveYieldSpill`).
    pub fn reserve_yield_spill(&mut self) -> Result<()> {
        self.prefill.ensure_spill(&self.stream)
    }

    /// Waits for the engine's queued work (`Synchronize`).
    pub fn synchronize(&self) -> Result<()> {
        Ok(self.stream.synchronize()?)
    }

    /// All visits run through the batched fast kernels (`batch_capable`).
    pub fn batch_capable(&self) -> bool {
        self.model.batch_capable()
    }

    /// A looped core layer before the last one takes the generic expert
    /// kernels, so its visits in later passes mix the next layer's messages
    /// beside them (`uses_generic_loop_messages`).
    pub fn uses_generic_loop_messages(&self) -> bool {
        self.model.generic_loop_messages()
    }

    fn check_token(&self, token: i32) -> Result<()> {
        if token < 0 || token as u32 >= self.model.config.n_vocab_text {
            return fail("token id out of range");
        }
        Ok(())
    }

    /// Prefills `tokens` at the session's position in one unsplit pass
    /// (`Forward`). `sink` receives every row's logits in chunks;
    /// `checkpoints` (ascending positions the pass can capture, at most
    /// [`MAX_PASS_CHECKPOINTS`]) go to `on_checkpoint` as each ubatch ends;
    /// `cancelled` is polled between visits.
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &mut self,
        s: &mut Session,
        tokens: &[i32],
        sink: Option<LogitsSink<'_>>,
        cancelled: Option<&dyn Fn() -> bool>,
        rows: &[InputRows<'_>],
        checkpoints: &[usize],
        on_checkpoint: Option<CheckpointConsumer<'_>>,
    ) -> Result<()> {
        // (the callbacks' lifetimes shorten to the call's)
        let mut call = PassCall {
            sink: match sink {
                Some(sink) => Some(sink),
                None => None,
            },
            cancelled,
            rows,
            on_checkpoint: match on_checkpoint {
                Some(consumer) => Some(consumer),
                None => None,
            },
        };
        self.run_through(s, tokens, checkpoints, false, &mut call).map(|_| ())
    }

    /// [`Engine::forward`] of at most one ubatch whose interior checkpoints
    /// are read after it returns: their convolution histories (and with a
    /// drafter their Markov vectors and drafter contexts) stay in the
    /// returned storage by [`PrefillCheckpoint::slot`] (the Rust runner
    /// exposes each boundary after the pass, where the C++ consumer reads it
    /// inside the pass; the session's rows are the same either way). Give
    /// the storage back with [`Engine::return_checkpoint_storage`].
    pub fn forward_through(
        &mut self,
        s: &mut Session,
        tokens: &[i32],
        cancelled: Option<&dyn Fn() -> bool>,
        rows: &[InputRows<'_>],
        checkpoints: &[usize],
        on_checkpoint: CheckpointConsumer<'_>,
    ) -> Result<Option<CheckpointStorage>> {
        let mut call = PassCall { sink: None, cancelled, rows, on_checkpoint: Some(on_checkpoint) };
        self.run_through(s, tokens, checkpoints, true, &mut call)
    }

    /// A pass of one layer group, run to its end.
    fn run_through(
        &mut self,
        s: &mut Session,
        tokens: &[i32],
        checkpoints: &[usize],
        keep: bool,
        call: &mut PassCall<'_>,
    ) -> Result<Option<CheckpointStorage>> {
        let mut progress = self.begin_forward(s, tokens, 1, checkpoints, keep, call.reborrow())?;
        loop {
            match progress {
                ForwardProgress::Done(kept) => return Ok(kept),
                ForwardProgress::Paused => progress = self.resume_forward(s, call.reborrow())?,
            }
        }
    }

    /// Starts a prefill of `tokens` at the session's position split into
    /// about `groups` layer groups of visits (`Forward` with a
    /// `PrefillYield` of `groups`; one runs it unsplit): it returns
    /// [`ForwardProgress::Paused`] between two groups, as the C++ pass calls
    /// its yield, with the device idle, and [`Engine::resume_forward`] runs
    /// the next. Other sessions may decode, verify or prefill meanwhile,
    /// paused passes of their own included. Every visit keeps the arithmetic
    /// of an unsplit pass. With `keep_checkpoints` (one ubatch at most),
    /// the interior checkpoints' storage stays with the caller
    /// ([`Engine::forward_through`]) and a call without a consumer
    /// publishes none. A failed or cancelled pass leaves the session's
    /// state partly written: the caller resets or restores it.
    pub fn begin_forward(
        &mut self,
        s: &mut Session,
        tokens: &[i32],
        groups: usize,
        checkpoints: &[usize],
        keep_checkpoints: bool,
        call: PassCall<'_>,
    ) -> Result<ForwardProgress> {
        self.own(s)?;
        if keep_checkpoints && tokens.len() > self.ubatch as usize {
            return fail("in-pass checkpoints read after the pass need one ubatch");
        }
        prefill::begin(self, s, tokens, groups, checkpoints, keep_checkpoints, call)
    }

    /// Runs the next layer groups of the session's paused pass
    /// ([`Engine::begin_forward`]), up to the next pause or its end.
    pub fn resume_forward(
        &mut self,
        s: &mut Session,
        call: PassCall<'_>,
    ) -> Result<ForwardProgress> {
        if s.engine != self.id {
            return fail("a session of another engine");
        }
        prefill::resume(self, s, call)
    }

    /// Drops the session's paused pass, if any, and gives its storage back
    /// to the engine. The pass wrote part of the session's state: reset or
    /// restore the session before it takes work. True when a pass was
    /// paused.
    pub fn release_pass(&mut self, s: &mut Session) -> bool {
        if s.engine != self.id {
            return false;
        }
        match s.paused.take() {
            Some(pass) => {
                prefill::release(self, *pass);
                true
            }
            None => false,
        }
    }

    /// Takes back the checkpoint storage of [`Engine::forward_through`]
    /// when it is the engine's own (a pass inside another's allocates its
    /// own, which goes).
    pub fn return_checkpoint_storage(&mut self, storage: CheckpointStorage) {
        let CheckpointStorage { conv, draft_f, .. } = storage;
        if self.prefill.cp_conv.is_none() && conv.len() >= MAX_PASS_CHECKPOINTS * CP_CONV_FLOATS {
            self.prefill.cp_conv = Some(conv);
        }
        if let Some(f) = draft_f
            && self.drafter.is_some()
            && self.prefill.cp_draft_f.is_none()
            && f.len() >= MAX_PASS_CHECKPOINTS * EMBD
        {
            self.prefill.cp_draft_f = Some(f);
        }
    }

    /// The stream every session's state belongs to: sessions' memory is
    /// written on it, and the cache lends rows it settled.
    pub fn stream(&self) -> &Stream {
        &self.stream
    }

    /// One token (`Decode`): the session's logits on the host afterwards.
    /// Adapted logits that are not finite leave the position where it was
    /// ([`Error::Nonfinite`]).
    pub fn decode(&mut self, s: &mut Session, token: i32) -> Result<()> {
        self.begin_step(s, token)?;
        let mut sessions = [&mut *s];
        decode::decode_n(self, &mut sessions, &[token], decode::Output::Host, None, None, None)?;
        Ok(())
    }

    /// One token with the logits left on the device and the argmax returned
    /// (`Step`).
    pub fn step(&mut self, s: &mut Session, token: i32) -> Result<i32> {
        self.begin_step(s, token)?;
        let mut sessions = [&mut *s];
        let mut argmax = [0i32];
        decode::decode_n(
            self,
            &mut sessions,
            &[token],
            decode::Output::Device { host: &[false] },
            Some(&mut argmax),
            None,
            None,
        )?;
        Ok(argmax[0])
    }

    fn begin_step(&self, s: &mut Session, token: i32) -> Result<()> {
        self.own(s)?;
        if s.pos + 1 > self.max_context as usize {
            return fail("context exhausted");
        }
        self.check_token(token)?;
        s.before_write(s.pos, s.pos + 1)
    }

    /// The batch's outcome slots, when given, are one per session.
    fn check_failures(sessions: usize, failures: Option<&[Option<Error>]>) -> Result<()> {
        if failures.is_some_and(|f| f.len() != sessions) {
            return invalid("bad row outcome count");
        }
        Ok(())
    }

    fn check_batch(&self, sessions: &[&mut Session], tokens: &[i32]) -> Result<()> {
        if sessions.len() != tokens.len() || sessions.len() > MAX_DECODE_BATCH {
            return fail("bad decode batch");
        }
        for (i, s) in sessions.iter().enumerate() {
            if !s.same_selection(sessions[0]) {
                return invalid("mixed selections in decode batch");
            }
            self.own(s)?;
            if sessions[..i].iter().any(|o| std::ptr::eq(&**o, &**s)) {
                return fail("duplicate session in decode batch");
            }
            if s.pos + 1 > self.max_context as usize {
                return fail("context exhausted");
            }
            self.check_token(tokens[i])?;
        }
        Ok(())
    }

    /// One token for each of up to eight sessions of one selection, the
    /// logits of each on the host (`DecodeBatch`): one step for all of them
    /// when the model is batch capable. A lane whose adapted logits are not
    /// finite does not advance: with `failures` (one slot per session) it
    /// is reported in its slot, else every finite lane advances before the
    /// first failure returns.
    pub fn decode_batch(
        &mut self,
        sessions: &mut [&mut Session],
        tokens: &[i32],
        failures: Option<&mut [Option<Error>]>,
    ) -> Result<()> {
        Self::check_failures(sessions.len(), failures.as_deref())?;
        self.check_batch(sessions, tokens)?;
        for s in sessions.iter_mut() {
            let pos = s.pos;
            s.before_write(pos, pos + 1)?;
        }
        if sessions.len() >= 2 && self.batch_capable() {
            let output = decode::Output::Host;
            return decode::decode_n(self, sessions, tokens, output, None, None, failures);
        }
        let mut first = None;
        let mut failures = failures;
        for (i, (s, &token)) in sessions.iter_mut().zip(tokens).enumerate() {
            let mut one = [&mut **s];
            let slot = failures.as_deref_mut().map(|f| &mut f[i..=i]);
            let lane =
                decode::decode_n(self, &mut one, &[token], decode::Output::Host, None, None, slot);
            match lane {
                Err(Error::Nonfinite) => first = first.or(Some(Error::Nonfinite)),
                other => other?,
            }
        }
        first.map_or(Ok(()), Err)
    }

    /// One step of up to eight sessions with the logits left on the device
    /// (`DecodeBatchRows`): rows of sessions with `host[i]` are copied to
    /// the host ([`Engine::step_rows`]), the argmax of every row is
    /// returned, and with `linear` each row is also sampled on the device.
    pub fn decode_batch_rows(
        &mut self,
        sessions: &mut [&mut Session],
        tokens: &[i32],
        host: &[bool],
        argmax: &mut [i32],
        linear: Option<(&[LinearSample], &mut [i32])>,
        failures: Option<&mut [Option<Error>]>,
    ) -> Result<()> {
        Self::check_failures(sessions.len(), failures.as_deref())?;
        if !self.batch_capable()
            || sessions.is_empty()
            || host.len() != sessions.len()
            || argmax.len() != sessions.len()
            || linear
                .as_ref()
                .is_some_and(|(l, out)| l.len() != sessions.len() || out.len() != l.len())
        {
            return fail("bad decode batch");
        }
        self.check_batch(sessions, tokens)?;
        for s in sessions.iter_mut() {
            let pos = s.pos;
            s.before_write(pos, pos + 1)?;
        }
        decode::decode_n(
            self,
            sessions,
            tokens,
            decode::Output::Device { host },
            Some(argmax),
            linear,
            failures,
        )
    }

    /// The host copies of the last step's rows (`DecodeBatchRows`' `rows`,
    /// a verification's `logits`), `[rows][n_vocab_text]`.
    pub fn step_rows(&self, rows: usize) -> Result<&[f32]> {
        let v = self.model.config.n_vocab_text as usize;
        let host = self.decode.rows_host.host()?;
        host.get(..rows * v).ok_or_else(|| Error::Failed("inkling2: bad row read".into()))
    }

    /// Rows a verification of the session may take: within its attention
    /// bucket and the context, at most [`MAX_VERIFY_ROWS`] (`VerifyRows`).
    pub fn verify_rows(&self, s: &Session) -> usize {
        if !self.batch_capable() {
            return 1;
        }
        let mut n = 1;
        while n < MAX_VERIFY_ROWS
            && s.pos + n < self.max_context as usize
            && decode::bucket_ctx(s.pos + n) == decode::bucket_ctx(s.pos)
        {
            n += 1;
        }
        n
    }

    /// A verification of `tokens` at the session's next positions
    /// (`Verify`); see [`Engine::verify_batch`].
    pub fn verify(
        &mut self,
        s: &mut Session,
        tokens: &[i32],
        host_logits: bool,
        argmax: Option<&mut [i32]>,
        linear: Option<(&[LinearSample], &mut [i32])>,
    ) -> Result<()> {
        let n = tokens.len();
        self.verify_batch(&mut [s], &[n], tokens, host_logits, argmax, linear, None)
    }

    /// One verification step (`VerifyBatch`): `counts[g]` tokens of session
    /// `g` at its next positions, every row with the arithmetic of a
    /// one-token decode; no session advances until
    /// [`Engine::commit_verify_batch`]. With `host_logits` the rows' logits
    /// are on the host afterwards ([`Engine::step_rows`]). The sessions
    /// share one selection; a lane whose adapted logits are not finite keeps
    /// no rows to commit, reported as by [`Engine::decode_batch`].
    #[allow(clippy::too_many_arguments)]
    pub fn verify_batch(
        &mut self,
        sessions: &mut [&mut Session],
        counts: &[usize],
        tokens: &[i32],
        host_logits: bool,
        argmax: Option<&mut [i32]>,
        linear: Option<(&[LinearSample], &mut [i32])>,
        failures: Option<&mut [Option<Error>]>,
    ) -> Result<()> {
        Self::check_failures(sessions.len(), failures.as_deref())?;
        if sessions.is_empty() || sessions.len() != counts.len() {
            return fail("bad verification batch");
        }
        let mut total = 0;
        for (g, s) in sessions.iter().enumerate() {
            if !s.same_selection(sessions[0]) {
                return invalid("mixed selections in verification batch");
            }
            self.own(s)?;
            if sessions[..g].iter().any(|o| std::ptr::eq(&**o, &**s)) {
                return fail("duplicate session in verification batch");
            }
            if counts[g] == 0 || counts[g] > self.verify_rows(s) {
                return fail("bad verification width");
            }
            total += counts[g];
        }
        let limit = if sessions.len() == 1 { MAX_VERIFY_ROWS } else { MAX_BATCH_VERIFY_ROWS };
        if total != tokens.len()
            || total > limit
            || argmax.as_ref().is_some_and(|a| a.len() != total)
            || linear.as_ref().is_some_and(|(l, out)| l.len() != total || out.len() != total)
        {
            return fail("bad verification width");
        }
        for &t in tokens {
            self.check_token(t)?;
        }
        let mut row0 = 0;
        for (s, &count) in sessions.iter_mut().zip(counts) {
            let pos = s.pos;
            s.before_write(pos, pos + count)?;
            s.verify_rows = count;
            s.verify_row0 = row0;
            row0 += count;
        }
        decode::verify_n(self, sessions, counts, tokens, host_logits, argmax, linear, failures)
    }

    /// Copies rows `[first, first + count)` of the last verification's
    /// logits to the host (`ReadVerifyRows`); read them with
    /// [`Engine::step_rows`].
    pub fn read_verify_rows(&mut self, first: usize, count: usize) -> Result<()> {
        let v = self.model.config.n_vocab_text as usize;
        if count == 0 || first + count > MAX_VERIFY_ROWS {
            return fail("bad verify row read");
        }
        let src = self.logits.slice(first * v..(first + count) * v);
        let host = self.decode.rows_host.host_mut()?;
        self.stream.download(src, &mut host[first * v..(first + count) * v])?;
        Ok(())
    }

    /// Keeps the first `keep` rows of the session's verification
    /// (`CommitVerify`); see [`Engine::commit_verify_batch`].
    pub fn commit_verify(&mut self, s: &mut Session, keep: usize, logits: &[f32]) -> Result<()> {
        self.commit_verify_batch(&mut [s], &[keep], &[logits])
    }

    /// Keeps the first `keeps[g]` rows of session `g`'s verification: their
    /// convolution inputs become the histories, the position advances, and
    /// the kept frontier's logits come from `logits[g]` (the host rows of
    /// the verification) or, when empty, stay on the device
    /// (`CommitVerifyBatch`).
    pub fn commit_verify_batch(
        &mut self,
        sessions: &mut [&mut Session],
        keeps: &[usize],
        logits: &[&[f32]],
    ) -> Result<()> {
        let v = self.model.config.n_vocab_text as usize;
        if sessions.len() != keeps.len()
            || sessions.len() != logits.len()
            || sessions.len() > MAX_VERIFY_ROWS
        {
            return fail("bad verification commit");
        }
        for (g, s) in sessions.iter().enumerate() {
            self.own(s)?;
            let keep = keeps[g];
            if keep == 0
                || keep > s.verify_rows
                || (!logits[g].is_empty() && logits[g].len() < keep * v)
                || sessions[..g].iter().any(|o| std::ptr::eq(&**o, &**s))
            {
                return fail("bad verification commit");
            }
        }
        for ((s, &keep), lg) in sessions.iter_mut().zip(keeps).zip(logits) {
            if lg.is_empty() {
                let row = s.verify_row0 + keep - 1;
                self.stream
                    .copy(self.logits.slice(row * v..(row + 1) * v), s.logits.as_mut_slice())?;
                s.logits_stale = true;
            } else {
                s.logits_stale = false;
                s.host_logits.clear();
                s.host_logits.extend_from_slice(&lg[(keep - 1) * v..keep * v]);
            }
        }
        decode::commit_verify(self, sessions, keeps)?;
        for s in sessions.iter_mut() {
            s.verify_rows = 0;
            s.verify_row0 = 0;
        }
        Ok(())
    }

    /// Row `row` of the last decode or verification step's logits, copied
    /// from the device now (`ReadVerifyRows(row, 1, &span)`), leaving the
    /// host rows of [`Engine::step_rows`] as they are.
    pub fn read_row(&self, row: usize) -> Result<Vec<f32>> {
        let v = self.model.config.n_vocab_text as usize;
        if row + 1 > MAX_VERIFY_ROWS {
            return fail("bad verify row read");
        }
        let mut out = vec![0f32; v];
        self.stream.download(self.logits.slice(row * v..(row + 1) * v), &mut out)?;
        Ok(out)
    }

    /// Loads the DFlash2 drafter at `path` (`AttachDrafter`):
    /// before the first session, which then also holds the drafter's
    /// context that every forward, decode step and commit extends. It needs
    /// the Q8_0 token embedding and LM head (it reads both). The decode
    /// graphs gain the feature copies (captured again), and the window rings
    /// hold the drafter's windows too.
    pub fn attach_drafter(&mut self, path: &Path) -> Result<()> {
        if self.sessions_made {
            return fail("a drafter attaches before the first session");
        }
        if self.drafter.is_some() {
            return fail("a drafter is attached already");
        }
        if self.model.token_embd.ty != GgmlType::Q8_0 || !self.model.head_fast {
            return fail("DFlash2 needs the Q8_0 token embedding and LM head");
        }
        let target = draft_target(&self.model)?;
        let mut d = Drafter::open(&self.stream, path, &target)?;
        let u = self.ubatch as usize;
        // F16 features and the dense injection's scratch
        if self.prefill.feat16.is_none() {
            self.prefill.feat16 = Some(scratch::alloc(&self.stream, u * FEATURE_FLOATS)?);
        }
        d.ensure_prefill_scratch(&self.stream, u)?;
        if self.prefill.cp_draft_f.is_none() {
            self.prefill.cp_draft_f =
                Some(scratch::alloc(&self.stream, MAX_PASS_CHECKPOINTS * EMBD)?);
        }
        // the decode graphs gain the feature copies: capture them again
        self.graphs.clear();
        self.weight_bytes += d.weight_bytes();
        // window rings hold the drafter's windows too
        self.ring_window = (WINDOW_ROWS as u32).max(drafter::WINDOW as u32);
        self.layout = declare_session_state(
            &self.model.config,
            self.max_context,
            self.ring_rows(),
            &DraftShape::of(Some(&d)),
        )
        .map_err(Error::Failed)?;
        self.drafter = Some(d);
        Ok(())
    }

    pub fn has_drafter(&self) -> bool {
        self.drafter.is_some()
    }

    /// The attached drafter.
    pub fn drafter(&self) -> Option<&Drafter> {
        self.drafter.as_ref()
    }

    /// Whether [`Engine::propose`] can run at the session's position: its
    /// drafter context reaches it (`DraftReady`).
    pub fn draft_ready(&self, s: &Session) -> bool {
        match (&self.drafter, &s.draft) {
            (Some(d), Some(st)) => s.paused.is_none() && d.ready(st, s.pos),
            _ => false,
        }
    }

    /// Up to `n` drafts after `anchor` (the token at the session's
    /// position) into `out`, and optionally each one's draft probability
    /// (`Propose`); returns how many were drafted. `more` may stop the block
    /// early; `coupled` draws them from the drafter's distribution with the
    /// target sampler's uniforms instead of greedily.
    #[allow(clippy::too_many_arguments)]
    pub fn propose(
        &mut self,
        s: &mut Session,
        anchor: i32,
        n: usize,
        out: &mut [i32],
        confidence: Option<&mut [f32]>,
        more: Option<drafter::More<'_>>,
        coupled: Option<&drafter::Coupled>,
    ) -> Result<usize> {
        self.own(s)?;
        if !self.draft_ready(s) {
            return fail("no draft context at this position");
        }
        self.check_token(anchor)?;
        let pos = s.pos;
        let Self { stream, model, drafter, .. } = self;
        let (Some(d), Some(st)) = (drafter.as_mut(), s.draft.as_mut()) else {
            return fail("no draft context at this position");
        };
        let target = draft_target(model)?;
        d.propose(stream, &target, st, anchor, pos, n, out, confidence, more, coupled)
    }

    /// Proposals of up to [`drafter::MAX_SESSIONS`] distinct sessions in one
    /// drafter pass (`ProposeBatch`): each one's drafts are those
    /// [`Engine::propose`] gives it, and `done` receives their count.
    pub fn propose_batch(&mut self, requests: &mut [ProposeRequest<'_>]) -> Result<()> {
        if requests.len() > drafter::MAX_SESSIONS {
            return fail("proposal batch too large");
        }
        for (g, q) in requests.iter().enumerate() {
            self.own(q.session)?;
            if !self.draft_ready(q.session) {
                return fail("no draft context at this position");
            }
            self.check_token(q.anchor)?;
            if requests[..g].iter().any(|h| std::ptr::eq(&*h.session, &*q.session)) {
                return fail("duplicate session in proposals");
            }
        }
        let Self { stream, model, drafter, .. } = self;
        let Some(d) = drafter.as_mut() else {
            return fail("no draft context at this position");
        };
        let target = draft_target(model)?;
        let mut batch = Vec::with_capacity(requests.len());
        for q in requests.iter_mut() {
            let pos = q.session.pos;
            let Some(st) = q.session.draft.as_mut() else {
                return fail("no draft context at this position");
            };
            batch.push(drafter::Request {
                st,
                anchor: q.anchor,
                pos,
                n: q.n,
                out: &mut *q.out,
                confidence: q.confidence.as_deref_mut(),
                more: match &mut q.more {
                    Some(m) => Some(&mut **m),
                    None => None,
                },
                coupled: q.coupled,
                done: 0,
            });
        }
        d.propose_batch(stream, &target, &mut batch)?;
        let done: Vec<usize> = batch.iter().map(|r| r.done).collect();
        drop(batch);
        for (q, done) in requests.iter_mut().zip(done) {
            q.done = done;
        }
        Ok(())
    }

    /// The graphs captured so far.
    pub fn graph_count(&self) -> usize {
        self.graphs.len() + self.steered_graphs.len()
    }

    /// Drops every captured decode and verification graph; later steps
    /// capture them again (`DropGraphs`), as on a fresh engine.
    pub fn drop_graphs(&mut self) {
        self.graphs.clear();
        self.steered_graphs.clear();
    }
}

/// The target tensors the drafter reads (`Drafter::Target`).
pub(crate) fn draft_target(m: &Model) -> Result<drafter::Target<'_>> {
    let c = &m.config;
    Ok(drafter::Target {
        token_embd: m.token_embd.q(),
        token_embd_norm: m.token_embd_norm.f()?,
        output: m.output.q(),
        vocab: c.n_vocab_text,
        eps: c.rms_eps,
        softcap: c.logit_softcap,
    })
}

/// The views a launch takes of `buffer` from element `from` on (a C++
/// pointer `p + from`).
pub(crate) fn from<T: gufo_hip::DeviceCopy>(
    buffer: &DeviceBuffer<T>,
    from: usize,
) -> DeviceSlice<'_, T> {
    buffer.slice(from..buffer.len())
}

/// `from` of a view.
pub(crate) fn tail<T: gufo_hip::DeviceCopy>(
    slice: DeviceSlice<'_, T>,
    from: usize,
) -> DeviceSlice<'_, T> {
    slice.range(from..slice.len())
}

pub(crate) fn from_mut<T: gufo_hip::DeviceCopy>(
    buffer: &mut DeviceBuffer<T>,
    from: usize,
) -> gufo_hip::DeviceSliceMut<'_, T> {
    let len = buffer.len();
    buffer.slice_mut(from..len)
}

/// A launch that must not decline its geometry.
pub(crate) fn launched(
    result: std::result::Result<gufo_hip::Launch, LaunchError>,
    what: &'static str,
) -> std::result::Result<(), LaunchError> {
    match result? {
        gufo_hip::Launch::Launched => Ok(()),
        gufo_hip::Launch::Unsupported => Err(LaunchError::InvalidArgument {
            param: what,
            reason: "geometry the kernel declines",
        }),
    }
}
