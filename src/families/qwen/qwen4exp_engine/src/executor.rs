//! The trunk on the GPU for one session at a time, a port of `Executor`
//! (`kernels/rocm/executor.cpp`): scratch sized once for the narrow passes,
//! and where state is demand-mapped a second set of the row buffers for
//! passes up to `max_batch` rows, whose pages are mapped only while such
//! passes run (#952); prefill, decode and verification forwards with every
//! route of the C++ executor, decode graphs per batch shape that read
//! positions from device memory, and rollback of a speculative batch.

use std::cell::RefCell;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use gufo_hip::blas::BlasLt;
use gufo_hip::scratch_arena::{ScratchArena, TransientHold};
use gufo_hip::{DeviceTensor, Event, LaunchError, Stream};
use gufo_mem::StateBytes;
use gufo_qwen::vision::{Encoder, Prompt};
use gufo_qwen4exp_kernels::{self as k, Qwen4expOps};

use crate::borrowed::{Pool, SPARE_BLOCKS};
use crate::checkpoint::{CheckpointStorage, MAX_PASS_CHECKPOINTS, PrefillCheckpoint};
use crate::config::Config;
use crate::device::{Block, DeviceModel, Layer};
use crate::forward::{
    AttentionControl, Checkpoint, DecodePrefetch, GdnPending, MixInput, Pass, PrefetchWeights,
    Widths, at, at_mut, inject_weights, prefetch_range,
};
use crate::mtp::{HiddenSource, MtpOutput};
use crate::ngram::{NgramCounters, NgramGatherOwner, NgramHistory, NgramTable, hash_ngram_rows};
use crate::rope_scaling::{RopeScaling, YarnRope, make_yarn_rope};
use crate::routes::{Ctx, Error, Route, launch_error};
use crate::state::{
    GDN_TABLE_STRIDE, Host, LinearState, Q8tKey, ROLLBACK_ROWS, RollbackRow, RowMemory, RowScratch,
    Scratch, Session, Stage, VEC_BATCH, WideSegment, gdn_ring_floats, gdn_rollback_row_floats,
    head_row_capacity,
};
use gufo_qwen::draft_vocab::DRAFT_VOCAB_EXTRA_ROWS;

static NEXT_EXECUTOR: AtomicU64 = AtomicU64::new(1);

/// Address space reserved per row of the widest pass for its row set
/// (`kArenaRowBytesBound`): about 0.4 MiB per row, plus 2 MiB alignment per
/// buffer.
const ARENA_ROW_BYTES_BOUND: usize = 1 << 20;
/// Memory a wide pass needs beyond its row set (`kWidePassSpare`): its own
/// K/V, indexer and checkpoint pages.
const WIDE_PASS_SPARE: usize = 1 << 30;
/// Rows between the widths of the wide row sets (`kWideSetStep`). Creating
/// pages costs the driver about 11 ms per GiB, and a step of rows about
/// 0.28 GiB: a pass maps at most a step more than its rows need.
const WIDE_SET_STEP: u32 = 1024;

// Decode weight prefetch (`Pass::prefetch`), ROCm 10.1, Flash-Next UD-Q4
// (Gufo #1433): 12 MiB of each attention output projection (16.5 MiB) during
// the recurrence or attention, with the FFN mixer's down projection
// (3.5 MiB), and the next attention mixer's down projection after the MoE
// (tg128 30.5 -> 31.2 tok/s). 24 or 60 blocks, the input projections, and
// the mixers' up projections with the router measured no better; 16 blocks
// since Gufo #1453 (12 lost 3.3% at depth 0).
pub(crate) const PREFETCH_OUTPUT_BYTES: usize = 12 << 20;
pub(crate) const PREFETCH_MIXER_BYTES: usize = 4 << 20;
pub(crate) const PREFETCH_BLOCKS: u32 = 16;
/// The next decode step's first weights read while the host waits for the
/// pass and samples ([`Executor::prefetch_step`], Gufo #2035): the first
/// attention mixer's down and up projections and the first block's input
/// projection (`kStepPrefetchMixerBytes`, `kStepPrefetchInputBytes`,
/// `kStepPrefetchBlocks`).
const STEP_PREFETCH_MIXER_BYTES: usize = 8 << 20;
const STEP_PREFETCH_INPUT_BYTES: usize = 16 << 20;
const STEP_PREFETCH_BLOCKS: u32 = 80;
/// Head of the next projection that a fused decode mixer's idle blocks load
/// into the cache once its down tiles are done (Gufo #1459,
/// `kMixNextBytes`): 512 KiB and 2 MiB measured the same, 3 MiB slower.
pub(crate) const MIX_NEXT_BYTES: usize = 1 << 20;
/// Draft head rows whose sketch logit lies within this margin of the largest
/// get their exact logit (Gufo #1459, `kDraftSketchMargin`). Over 3,500 real
/// greedy drafts the exact argmax lay at most 5.9 below the largest sketch
/// logit; a row outside the margin only changes a draft, never verified
/// text.
pub(crate) const DRAFT_SKETCH_MARGIN: f32 = 10.0;

/// The wide passes' row sets in the scratch arena, one per width, and when
/// their pages may be mapped (`AcquireWidePasses`, `ReleaseWidePasses`,
/// `pass_rows`). The executor and the runner share it: the runner plans its
/// steps and releases the pages at idle without the model lock. A pass that
/// runs on a wide set holds its pages ([`ScratchArena::hold`]), so a release
/// never takes them from under it.
#[derive(Debug)]
pub struct WidePasses {
    arena: Arc<ScratchArena>,
    /// The sets' widths, ascending to `max_batch` (set i in arena set i;
    /// `wide_set_rows_`).
    rows: Vec<u32>,
    narrow: u32,
}

/// A wide pass's hold of the pages of the set it runs on.
pub(crate) struct WideHold {
    _hold: TransientHold,
    set: usize,
}

impl WidePasses {
    /// The widths of the wide row sets for passes of `narrow` to
    /// `max_batch` rows: whole steps above the narrow width, then
    /// `max_batch`.
    fn widths(narrow: u32, max_batch: u32) -> Vec<u32> {
        let first = (narrow / WIDE_SET_STEP + 1) * WIDE_SET_STEP;
        let mut rows: Vec<u32> = (first..max_batch).step_by(WIDE_SET_STEP as usize).collect();
        rows.push(max_batch);
        rows
    }

    /// Whether a wide set's pages are mapped, so passes up to its rows may
    /// run.
    pub fn mapped(&self) -> bool {
        self.arena.transient_mapped()
    }

    /// Rows one pass may take now: the mapped wide set's, otherwise the
    /// narrow width (`pass_rows`).
    pub fn pass_rows(&self) -> u32 {
        self.arena.mapped_set().and_then(|set| self.rows.get(set).copied()).unwrap_or(self.narrow)
    }

    /// Bytes the widest set maps beyond the narrow rows (`WidePassBytes`).
    pub fn bytes(&self) -> usize {
        self.arena.transient_bytes()
    }

    /// Maps the narrowest wide set of at least `min(rows, max_batch)` rows
    /// when the host can spare it (`AcquireWidePasses`); a mapped set that
    /// is narrower gives way to it between passes, while a pass holds it it
    /// stays. The set and room for what the pass maps itself (its K/V and
    /// checkpoint pages) must fit the device heap after the state promised
    /// to sessions, and leave the host its free floor. Mapping may reclaim
    /// clean page cache (Gufo measured 55-91 ms for the 4.6 GiB set with no
    /// compaction stalls, while only prefills run); the RAM cache's pages
    /// stay. It never evicts the RAM cache or waits. True when wide passes
    /// may run, as wide as [`pass_rows`](Self::pass_rows) then reports.
    pub fn acquire(&self, rows: usize) -> bool {
        let Some(&widest) = self.rows.last() else {
            return false;
        };
        let rows = rows.min(widest as usize);
        let set = self.rows.partition_point(|&width| (width as usize) < rows);
        if let Some(mapped) = self.arena.mapped_set()
            && (mapped >= set || !self.arena.release_transient())
        {
            return true;
        }
        let bytes = self.arena.set_transient_bytes(set) + WIDE_PASS_SPARE;
        // Count the last wide set's pages as free only once they are.
        self.arena.finish_release();
        let Ok((free, _)) = gufo_hip::device_memory() else {
            return false;
        };
        if free < bytes
            || gufo_mem::host_available_bytes()
                < gufo_mem::host_free_floor_bytes().saturating_add(bytes as u64)
        {
            return false;
        }
        self.arena.map_transient_set(set).is_ok()
    }

    /// Returns the wide set's pages to the driver (`ReleaseWidePasses`):
    /// waits for the device's work in flight; nothing while a pass holds
    /// them or none are mapped. Nothing reads the wide set once the pass
    /// that used it returned (Gufo measured 10-15 ms for the unmap; the
    /// driver frees the pages on a thread of the arena's own).
    pub fn release(&self) {
        let _ = self.arena.release_transient();
    }

    /// Holds the mapped set's pages: it stays the mapped one while the hold
    /// lives.
    fn hold(&self) -> Option<WideHold> {
        let hold = self.arena.hold()?;
        let set = self.arena.mapped_set()?;
        Some(WideHold { _hold: hold, set })
    }
}

/// The row sets the scratch does not use now: the wide ones, and the narrow
/// one in place of the wide set a wide pass runs on (`narrow_s_`,
/// `wide_sets_`).
pub(crate) struct WideRows {
    pub passes: Arc<WidePasses>,
    /// Set i of [`WidePasses`], carved for its width.
    pub idle: Vec<RowScratch>,
    /// The wide set in the scratch.
    pub active: Option<usize>,
}

#[derive(Debug, Clone, Copy)]
pub struct Options {
    /// The model's per-launch operator table.
    pub ops: &'static Qwen4expOps,
    /// Widest pass. Rows past `narrow_batch` take memory only while
    /// [`Executor::acquire_wide_passes`] holds them (#952); without demand
    /// mapping the executor allocates `narrow_batch` rows and never runs
    /// wider passes.
    pub max_batch: u32,
    /// Rows every pass may take, backed for the executor's life. Zero (or a
    /// value of at least `max_batch`) means `max_batch`.
    pub narrow_batch: u32,
    /// Rows of logits a forward may return.
    pub max_logit_rows: u32,
    /// Longest speculative batch; bounds the recurrent snapshot storage.
    pub max_speculative: u32,
    /// Longest verification pass, at least `max_speculative` and at most
    /// `max_logit_rows`; zero means `max_speculative` (`max_verify`, Gufo
    /// #1855). An autoregressive session verifies grammar forced tokens in
    /// passes of up to this many rows; its snapshots keep no hidden rows
    /// for them.
    pub max_verify: u32,
    /// The longest session; 0 selects the native context, longer ones need
    /// YaRN (`Config::max_context_length`).
    pub max_context: u32,
    /// A DFlash2 drafter is attached ([`crate::dflash2`]): speculative
    /// sessions verify its proposals, and every pass captures its target
    /// features ([`DflashFeatures`]) at these layers (the drafter's
    /// [`crate::dflash2::Spec::target_layers`]); all zero: none.
    pub dflash2_layers: [u32; 5],
    /// The features are the layers' mixed reads instead of the four-stream
    /// mean of their residual (`dflash2_mixed`, the drafter's
    /// [`crate::dflash2::Feature::MixedRead`]).
    pub dflash2_mixed: bool,
    /// Wide prefill passes keep the residual as BF16 between their combines
    /// (`ModelTraits::bf16_prefill_residual`, Gufo #1754).
    pub bf16_prefill_residual: bool,
}

/// Rows of a prompt pass's drafter window: a prompt pass keeps the feature
/// rows ending at its end and at each in-pass checkpoint
/// (`kDflashPrefillRows`).
pub const DFLASH_PREFILL_ROWS: u32 = 2048;
/// Feature rows of every other pass (`kWideRows`): decode, verification and
/// batched passes.
pub const DFLASH_SMALL_ROWS: u32 = 64;

/// Most rows one wide copy verification covers (`kWideRows`).
pub const WIDE_ROWS: u32 = 64;
/// Rows of one segment of a wide copy verification, an ordinary
/// verification's most: its recurrent state, attention and PLE convolution
/// run segment by segment.
pub(crate) const SEGMENT_ROWS: u32 = ROLLBACK_ROWS + 1;
const _: () = assert!(
    WIDE_ROWS <= DFLASH_SMALL_ROWS
        && WIDE_ROWS <= crate::batch::MAX_BATCH_ROWS
        && WIDE_ROWS.is_multiple_of(SEGMENT_ROWS)
);

/// Pass rows `[first, first + rows)` at feature buffer rows from `row`
/// (`DflashRange`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DflashRange {
    pub first: u32,
    pub rows: u32,
    pub row: u32,
}

/// Target feature rows of the last pass (DFlash2, `DflashFeatures`): F16
/// `[rows][5 x hidden]`, each capture layer's feature (the four-stream mean
/// of its residual or its mixed read), in the prompt passes' buffer or the
/// other passes' one.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DflashFeatures {
    /// In the prompt passes' buffer.
    pub prompt: bool,
    ranges: [DflashRange; MAX_PASS_CHECKPOINTS + 1],
    count: usize,
}

impl DflashFeatures {
    pub fn ranges(&self) -> &[DflashRange] {
        &self.ranges[..self.count]
    }

    /// The captured range holding pass row `r`.
    pub fn range_of(&self, r: u32) -> Option<DflashRange> {
        self.ranges().iter().rev().find(|x| r >= x.first && r < x.first + x.rows).copied()
    }
}

/// The DFlash2 feature buffers (`dflash_small_`, `dflash_wide_`,
/// `dflash_last_`): decode, verification and batched passes (at most
/// [`DFLASH_SMALL_ROWS`] rows), and prompt passes (their last
/// [`DFLASH_PREFILL_ROWS`] rows and those before each checkpoint), separate
/// so a decode step between a prompt pass's layer groups keeps the prompt's
/// rows.
pub(crate) struct DflashCapture {
    layers: [u32; 5],
    hidden: u32,
    /// The features are the layers' mixed reads (`dflash2_mixed`).
    mixed: bool,
    small: gufo_hip::DeviceBuffer<gufo_hip::F16>,
    wide: gufo_hip::DeviceBuffer<gufo_hip::F16>,
    /// The last prompt pass's features (empty after
    /// [`Executor::clear_dflash_features`] until one captures them).
    prompt: DflashFeatures,
}

impl DflashCapture {
    fn new(stream: &Stream, layers: [u32; 5], hidden: u32, mixed: bool) -> Result<Self, String> {
        let row = Self::values(hidden);
        let alloc = |rows: usize| {
            stream
                .alloc_persistent::<gufo_hip::F16>(rows * row)
                .map_err(|e| format!("DFlash2 features: {e}"))
        };
        Ok(Self {
            layers,
            hidden,
            mixed,
            small: alloc(DFLASH_SMALL_ROWS as usize)?,
            wide: alloc((MAX_PASS_CHECKPOINTS + 1) * DFLASH_PREFILL_ROWS as usize)?,
            prompt: DflashFeatures::default(),
        })
    }

    /// Feature values per row: five target features of `hidden`
    /// (`DflashFeatureValues`).
    fn values(hidden: u32) -> usize {
        gufo_qwen4exp_kernels::dflash2::FEATURES * hidden as usize
    }

    /// Whether an `n`-row pass captures layer `il`'s features.
    pub fn captures(&self, il: u32, n: u32) -> bool {
        n != 0 && self.layers.contains(&il)
    }

    /// Whether layer `il` is a capture layer whose feature is its mixed
    /// read: its mixer keeps the F32 rows (`DflashLayer` with
    /// `dflash2_mixed`).
    pub fn reads_mixed(&self, il: u32) -> bool {
        self.mixed && self.layers.contains(&il)
    }

    /// Whether the features read the residual (`EnsureRes32` before
    /// `HcMean`) rather than the mixed read.
    pub fn reads_residual(&self) -> bool {
        !self.mixed
    }

    /// Captures layer `il`'s features of an `n`-row pass when `il` is a
    /// DFlash2 layer (`CaptureDflash`, after its attention mixer): the
    /// four-stream mean of its residual `res`, or its mixed read `mixed`;
    /// a prompt pass its windows ending at its end and at each checkpoint
    /// (`checkpoints`: the rows before each), others all rows. Other passes
    /// replay captured graphs without the host: their rows always start the
    /// small buffer.
    #[allow(clippy::too_many_arguments)]
    pub fn capture(
        &mut self,
        stream: &Stream,
        res: gufo_hip::DeviceSlice<'_, f32>,
        mixed: gufo_hip::DeviceSlice<'_, f32>,
        il: u32,
        n: u32,
        prompt: bool,
        checkpoints: &[u32],
    ) -> crate::routes::Result<()> {
        let Some(slot) = self.layers.iter().position(|&l| l == il) else {
            return Ok(());
        };
        if n == 0 {
            return Ok(());
        }
        let mut f = DflashFeatures { prompt, ..DflashFeatures::default() };
        if !prompt {
            f.ranges[0] = DflashRange { first: 0, rows: n.min(DFLASH_SMALL_ROWS), row: 0 };
            f.count = 1;
        } else {
            // windows ending at each checkpoint and at the pass end, merged
            let mut w = [(0u32, 0u32); MAX_PASS_CHECKPOINTS + 1];
            let mut nw = 0;
            for &tokens in checkpoints {
                if nw < MAX_PASS_CHECKPOINTS && tokens <= n {
                    w[nw] = (tokens.saturating_sub(DFLASH_PREFILL_ROWS), tokens);
                    nw += 1;
                }
            }
            w[nw] = (n.saturating_sub(DFLASH_PREFILL_ROWS), n);
            nw += 1;
            w[..nw].sort_unstable();
            let mut row = 0;
            for &(lo, hi) in &w[..nw] {
                if f.count != 0 {
                    let last = &mut f.ranges[f.count - 1];
                    if lo < last.first + last.rows {
                        let end = (last.first + last.rows).max(hi);
                        row += end - (last.first + last.rows);
                        last.rows = end - last.first;
                        continue;
                    }
                }
                f.ranges[f.count] = DflashRange { first: lo, rows: hi - lo, row };
                f.count += 1;
                row += hi - lo;
            }
        }
        let feat = Self::values(self.hidden);
        let out = if prompt { &mut self.wide } else { &mut self.small };
        for r in f.ranges() {
            let at = r.row as usize * feat;
            let rows = out.slice_mut(at..at + r.rows as usize * feat);
            if self.mixed {
                crate::routes::launched(
                    k::d2_mixed_feature(
                        stream,
                        self.hidden,
                        mixed,
                        r.first,
                        r.rows,
                        rows,
                        feat as u32,
                        slot as u32,
                    ),
                    "d2_mixed_feature",
                )?;
            } else {
                crate::routes::launched(
                    k::d2_hc_mean(
                        stream,
                        self.hidden,
                        res,
                        r.first,
                        r.rows,
                        rows,
                        feat as u32,
                        slot as u32,
                    ),
                    "d2_hc_mean",
                )?;
            }
        }
        if prompt {
            self.prompt = f;
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ForwardMode {
    Decode,
    /// Permits a rollback afterwards (at most `max_speculative` rows).
    Verify,
    /// Prompt arithmetic at every chunk width.
    Prefill,
}

/// The bit of a graph key that says whether the session has an mRoPE
/// table (decode and MTP graphs share the cache; bits 0 to 35, 37, 38, 40
/// to 46 and 48 to 50 carry their other launch-shaping inputs).
pub(crate) const ROPE_KEY_BIT: u32 = 36;
/// Graph key bit of a chained forward pass (Gufo's bit 36), and the first of
/// the three bits that hold its rollback row count, which its launches
/// pass.
const CHAIN_KEY_BIT: u32 = 37;
const CHAIN_ROWS_KEY_SHIFT: u32 = 48;
/// Graph key bit of a target pass whose steering-only plan folds into the
/// combines (Gufo's bit 37, #2070): its graphs bake the plan's terms
/// (`Session::steer_graph_identity`).
const STEER_KEY_BIT: u32 = 38;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SessionMode {
    Autoregressive,
    Speculative,
}

pub struct Executor {
    pub(crate) id: u64,
    pub(crate) stream: Stream,
    /// The stream of the next decode step's weight reads and the event it
    /// waits on (`step_stream_`, `step_fork_`). Nothing waits for its work;
    /// it drops, waiting for its reads, before the weights do.
    step: (Stream, Event),
    /// Device storage of borrowed snapshots.
    pub(crate) pool: Arc<Pool>,
    /// Snapshot copies of idle sessions, beside the forwards of others.
    pub(crate) saver: crate::snapshot::Saver,
    pub(crate) core: Core,
}

impl Drop for Executor {
    fn drop(&mut self) {
        // The streams go with the executor (`~Executor`).
        let _ = k::mmq_release_stream(&self.stream);
        let _ = k::mmq_release_stream(&self.core.side.stream);
    }
}

/// The second stream of the overlapped prefill passes, with its fork and
/// join events (`side_stream_`, `side_start_`, `side_done_`).
pub(crate) struct Side {
    pub stream: Stream,
    pub start: Event,
    pub done: Event,
}

/// Everything but the stream, so a graph body can use it while the graph
/// cache holds the stream.
pub(crate) struct Core {
    pub model: Arc<DeviceModel>,
    /// Runs the Z rows of the fused SSM projection and the shared expert of
    /// wide batches beside the main stream.
    pub side: Side,
    /// The read-only stream of the decode weight prefetch (`prefetch_stream_`,
    /// `prefetch_fork_`, `prefetch_done_`). A body that prefetches takes it
    /// while it runs and forks it ([`Core::with_prefetch`]).
    pub prefetch_side: Option<Side>,
    pub ngram: Option<Arc<NgramTable>>,
    pub options: Options,
    pub blaslt: BlasLt,
    pub s: Scratch,
    pub stage: Stage,
    pub host: Host,
    pub route: Route,
    pub widths: Widths,
    pub mask_words: u32,
    /// The session capacity sparse-mask rows are sized for: the native
    /// context or a longer YaRN one.
    pub context_capacity: u32,
    /// The YaRN constants every rope launch receives (disabled: the
    /// original instruction sequence); with dynamic YaRN those of the
    /// session that runs (`use_yarn`).
    pub yarn: YarnRope,
    /// Dynamic YaRN (a configured scaling): a session runs unscaled while it
    /// fits the native context and takes the smallest whole factor covering
    /// its positions past it, up to the configured one; its cached keys are
    /// re-rotated when the factor changes.
    pub dynamic_yarn: bool,
    /// The configured scaling, the dynamic ceiling.
    pub yarn_max: RopeScaling,
    /// The wide mixer route (F16 norm for the epilogue, tiled Q8 norm for
    /// the W8A8 down projection) fits the model's geometry.
    pub wide_mixer: bool,
    /// Decode passes chain their recurrent state ([`crate::state::chains_gdn`]).
    pub chains_gdn: bool,
    /// Decode passes (1 to 8 rows) run the shared expert on the side
    /// stream. Their graphs then fork and join once per MoE layer, and what
    /// those cross-stream dependencies cost depends on the runtime: the
    /// executor measures both layouts when it is created
    /// (`calibrate_decode_overlap`). Wide and prefill passes always overlap
    /// (`decode_overlap_`).
    pub decode_overlap: bool,
    /// Decode passes read weights ahead into the last-level cache on
    /// `prefetch_side` (`decode_prefetch_`). Set with `decode_overlap` when
    /// the executor is created: both depend on cheap cross-stream
    /// dependencies inside decode graphs.
    pub decode_prefetch: bool,
    pub ple_pending: bool,
    /// The n-gram rows of the next prefill chunk.
    pub prefetch: PlePrefetch,
    /// The current forward reads its n-gram rows itself rather than from a
    /// previous pass's prefetch.
    pub ple_cold: bool,
    /// The parked-row buffer of the last layered pass that resumed.
    pub park_spare: Option<gufo_hip::DeviceBuffer<u8>>,
    /// Logit rows of the last batched forward, allocated on first use.
    pub batch_logits: Option<gufo_hip::DeviceBuffer<f32>>,
    /// The batched GatedDeltaNet's request descriptors and fused-launch
    /// counters ([`crate::batch::GdnBatchBuffers`]), allocated on first use.
    pub batch_gdn: Option<crate::batch::GdnBatchBuffers>,
    /// A decode batch's attention tables and its rows' split partials and
    /// selection lists (`attn_batch_*`, Gufo #2018), allocated on first use.
    pub attn_batch: Option<crate::batch::AttentionBatchBuffers>,
    /// Layers whose attention ran batched (`attention_batches_`).
    pub attention_batches: u64,
    /// Logit rows whose downloads wait for one synchronisation after a
    /// decode batch's lanes (`deferred_rows_`, Gufo #2018).
    pub deferred: crate::batch::DeferredRows,
    pub batch_rows: u32,
    /// Wide copy verification ([`Executor::forward_wide`]).
    pub copies: WideCopies,
    /// The batch row verification reads instead of the forward's own rows
    /// (`SelectBatchLogits`).
    pub selected: Option<u32>,
    /// Greedy verification's penalty histories, grown on first use.
    pub penalty_rows: Option<PenaltyRows>,
    /// Compact sampled verification's selections, allocated on first use.
    pub verification: Option<VerificationScratch>,
    /// Where a prefill pass leaves its checkpoints, one slot each: slot 0 is
    /// reserved on first use and kept, the others exist only while a pass
    /// with several checkpoints runs (`checkpoint_storage_`).
    pub checkpoints: [Option<CheckpointStorage>; MAX_PASS_CHECKPOINTS],
    /// The other row set where wide passes run, `None` without demand
    /// mapping (`max_batch` is then the narrow width).
    pub wide: Option<WideRows>,
    /// The DFlash2 feature rows (`Options::dflash2_layers`), `None` without
    /// a drafter.
    pub dflash: Option<DflashCapture>,
    /// The adapter plan of the target pass in progress and what its sites
    /// need (`pass_lora_`, Gufo #1538); without a plan every site is stock.
    pub lora: crate::lora::PassAdapters,
}

/// The executor's part of wide copy verification.
#[derive(Default)]
pub(crate) struct WideCopies {
    /// The width [`Executor::limit_copy_rows`] set (`copy_rows_cap_`).
    pub cap: u32,
    /// Rows of the last batched forward when it was a wide verification,
    /// else 0 (`wide_rows_`).
    pub rows: u32,
    /// Wide verifications so far.
    pub passes: u64,
    /// What their later segments keep for the rollback, allocated as passes
    /// grow wider (`wide_segments_`).
    pub segments: Vec<WideSegment>,
}

/// The n-gram rows of the next prefill chunk, read while this chunk's layers
/// run. A chunk's rows are a pure function of its
/// tokens and the n-gram history before them, so only a batch with exactly
/// those tokens and that history claims them, whichever session it belongs
/// to.
#[derive(Default)]
pub(crate) struct PlePrefetch {
    /// The read of `tokens` is in flight in the table.
    pub pending: bool,
    /// Its rows are complete in `rows`.
    pub ready: bool,
    /// The current forward collects them at its PLE layer.
    pub claimed: bool,
    pub before: NgramHistory,
    pub after: NgramHistory,
    pub tokens: Vec<i32>,
    pub rows: Vec<f32>,
    /// The successor the current prefill forward names, hashed from the
    /// history after it; its read starts at the PLE layer, once the
    /// forward's own rows are in.
    pub next: Option<NextChunk>,
    /// The current pass stops between layer groups: its PLE layer leaves the
    /// successor's read to its first stop (`prefetch_deferred_`).
    pub defer_start: bool,
    pub start_deferred: bool,
}

pub(crate) struct NextChunk {
    pub before: NgramHistory,
    pub after: NgramHistory,
    pub tokens: Vec<i32>,
    pub rows: Vec<u32>,
    /// The session whose gathers count the read.
    pub counters: Arc<NgramCounters>,
}

impl PlePrefetch {
    /// Waits for a read in flight before the table takes another; its rows
    /// stay claimable (`FinishPrefetch`).
    pub fn finish(&mut self, ngram: &NgramTable) {
        if std::mem::take(&mut self.pending) {
            self.ready = ngram.wait_read_swap(&mut self.rows);
        }
    }

    /// Starts reading the named successor's rows, best effort: a read that
    /// cannot start is skipped (`PrefetchPle`).
    pub fn start(&mut self, ngram: &NgramTable) {
        let Some(next) = self.next.take() else {
            return;
        };
        let owner = NgramGatherOwner { rows: next.rows.len(), counters: next.counters };
        if !self.pending && ngram.start_read(&next.rows, std::slice::from_ref(&owner)) {
            self.pending = true;
            self.ready = false;
            self.before = next.before;
            self.after = next.after;
            self.tokens = next.tokens;
        }
    }
}

/// The device copy of each verification row's sorted penalty history:
/// shared scratch, never part of a session or its snapshot.
pub(crate) struct PenaltyRows {
    /// (token, generated count, repeated) triples.
    pub triples: gufo_hip::DeviceBuffer<u32>,
    pub capacity: usize,
}

/// The ID workspaces and candidate rows of compact sampled verification
/// (`verification_ids_`, `verification_candidates_`): shared scratch, never
/// part of a session or its snapshot.
pub(crate) struct VerificationScratch {
    pub ids: gufo_hip::DeviceBuffer<u32>,
    pub scratch_ids: gufo_hip::DeviceBuffer<u32>,
    /// 8-byte (id, logit) candidates for `candidate_capacity` entries.
    pub candidates: gufo_hip::DeviceBuffer<u8>,
    pub candidate_capacity: usize,
    /// Each row's allowed-token bitmask under a grammar, `ceil(vocab / 32)`
    /// words per row, and their page-locked host rows
    /// (`verification_allowed_masks_`, `verification_allowed_masks_host_`).
    pub allowed_masks: gufo_hip::DeviceBuffer<u32>,
    pub allowed_masks_host: gufo_hip::PinnedBuffer<u32>,
}

/// What one forward body runs.
#[derive(Clone, Copy)]
pub(crate) struct Body {
    n: u32,
    n_logits: u32,
    speculative: bool,
    sparse: bool,
    start_pos: u32,
    pool_grid: u32,
    first_layer: u32,
    end_layer: u32,
    /// The n-gram rows are on the device before the body runs.
    embeddings_ready: bool,
    /// The prefill checkpoints the body captures.
    checkpoints: PassRows,
    /// The pass chains its recurrent state (Gufo #1459): its fused Gated
    /// DeltaNet launches read the session's chain words, ring and rollback
    /// table.
    chain: bool,
}

/// The in-pass checkpoints of a body, in their storage slots: the rows
/// before each boundary (ascending) and the trunk rows each keeps for the
/// draft block.
#[derive(Clone, Copy, Default)]
pub(crate) struct PassRows {
    pub tokens: [u32; MAX_PASS_CHECKPOINTS],
    pub hidden: [u32; MAX_PASS_CHECKPOINTS],
    pub count: usize,
}

impl PassRows {
    fn new(checkpoints: &[PrefillCheckpoint]) -> Self {
        let mut rows = Self::default();
        for (i, checkpoint) in checkpoints.iter().enumerate() {
            rows.tokens[i] = checkpoint.tokens;
            rows.hidden[i] = checkpoint.frontier.hidden_rows;
        }
        rows.count = checkpoints.len();
        rows
    }

    pub fn tokens(&self) -> &[u32] {
        &self.tokens[..self.count]
    }

    pub fn is_empty(&self) -> bool {
        self.count == 0
    }
}

/// The row windows `[first, end)` of the last layer's FFN a prefill pass
/// without the draft block runs when it skips rows before `skipped`: one
/// ending at each checkpoint frontier (from a 128-row tile start at least 96
/// rows before it) and the tail, merged where they meet.
fn finish_windows(n: u32, skipped: u32, checkpoints: &PassRows) -> Vec<(u32, u32)> {
    if skipped == 0 {
        return vec![(0, n)];
    }
    let mut windows = Vec::new();
    for &end in checkpoints.tokens() {
        if end > skipped {
            break;
        }
        windows.push((if end > 96 { (end - 96) / 128 * 128 } else { 0 }, end));
    }
    windows.push((skipped, n));
    let mut merged: Vec<(u32, u32)> = Vec::with_capacity(windows.len());
    for window in windows {
        match merged.last_mut() {
            Some(last) if window.0 <= last.1 => last.1 = last.1.max(window.1),
            _ => merged.push(window),
        }
    }
    merged
}

/// What [`Executor::plan_forward`] prepared: the body to run and what the
/// end of the forward needs.
struct ForwardPlan {
    body: Body,
    prefill: bool,
    graph: bool,
    key: u64,
    /// Complete selection blocks after the forward.
    complete: u32,
    /// A chained pass's words ([`k::GdnChain::begin`]).
    chain: Option<[u32; 4]>,
}

/// Rows of the shared scratch every decode route stays below: single and
/// batched decode and verification, MTP chains included
/// (`kHookParkedRows`). A stopped prefill pass parks these rows of the
/// buffers it carries into its next layer.
pub(crate) const PARKED_ROWS: usize = 64;

/// A prefill pass split into layer groups ([`Executor::begin_layered`]).
/// Between two groups it owns the scratch rows other sessions' decode steps
/// may overwrite, and the producer state of its next layer.
pub struct LayeredPass {
    plan: ForwardPlan,
    tokens: Vec<i32>,
    /// Layers after which the pass stops (ascending).
    stops: Vec<u32>,
    /// The PLE layer, when the pass reads its n-gram rows itself: the pass
    /// stops after it too.
    ple_stop: Option<u32>,
    next_layer: u32,
    normed: bool,
    parked: Option<Parked>,
    /// A wide pass's hold of its wide row set's pages. The set is in the
    /// scratch while the pass runs layers; while it waits between groups the
    /// narrow set is, so other sessions' decode steps (and their graphs) run
    /// on it and leave the pass's rows alone.
    wide: Option<WideHold>,
}

impl LayeredPass {
    /// Whether the pass waits between two layer groups.
    pub fn stopped(&self) -> bool {
        self.parked.is_some()
    }
}

/// What a stopped pass set aside (`RunLayerHook`).
struct Parked {
    rows: gufo_hip::DeviceBuffer<u8>,
    xn_half: bool,
    deferred: bool,
    dispatch: Dispatch,
    selected: Option<u32>,
    prefetch_next: Option<NextChunk>,
    start_deferred: bool,
}

/// A buffer of the shared scratch a stopped pass parks rows of.
#[derive(Clone, Copy)]
enum ScratchRows {
    Res,
    Inject,
    XnHalf,
    XnQ8t,
    Xn,
    BlockOut,
    DeferW,
}

/// The first `bytes` of one scratch buffer.
struct ParkedSpan {
    rows: ScratchRows,
    bytes: usize,
}

impl ParkedSpan {
    fn view<'a>(&self, s: &'a Scratch) -> Result<gufo_hip::DeviceSlice<'a, u8>, Error> {
        let view = match self.rows {
            ScratchRows::Res => s.res.as_slice().cast::<u8>(),
            ScratchRows::Inject => s.inject.as_slice().cast::<u8>(),
            ScratchRows::XnHalf => s.xn_half.as_slice().cast::<u8>(),
            ScratchRows::XnQ8t => Some(s.xn_q8t.as_slice()),
            ScratchRows::Xn => s.xn.as_slice().cast::<u8>(),
            ScratchRows::BlockOut => s.block_out.as_slice().cast::<u8>(),
            ScratchRows::DeferW => s.hc_defer_w.as_slice().cast::<u8>(),
        };
        Ok(view.ok_or("misaligned scratch rows")?.range(0..self.bytes))
    }

    fn view_mut<'a>(&self, s: &'a mut Scratch) -> Result<gufo_hip::DeviceSliceMut<'a, u8>, Error> {
        let view = match self.rows {
            ScratchRows::Res => s.res.as_mut_slice().cast::<u8>(),
            ScratchRows::Inject => s.inject.as_mut_slice().cast::<u8>(),
            ScratchRows::XnHalf => s.xn_half.as_mut_slice().cast::<u8>(),
            ScratchRows::XnQ8t => Some(s.xn_q8t.as_mut_slice()),
            ScratchRows::Xn => s.xn.as_mut_slice().cast::<u8>(),
            ScratchRows::BlockOut => s.block_out.as_mut_slice().cast::<u8>(),
            ScratchRows::DeferW => s.hc_defer_w.as_mut_slice().cast::<u8>(),
        };
        Ok(view.ok_or("misaligned scratch rows")?.range(0..self.bytes))
    }
}

/// The rows a stopped pass parks: the residual streams, the inject partials,
/// the next mixer's norm (F16 and tiled Q8 on the wide route, else F32) and
/// a deferred residual update.
fn parked_spans(core: &Core, xn_half: bool, deferred: bool) -> Vec<ParkedSpan> {
    let w = core.widths;
    let rows = PARKED_ROWS.min(core.options.max_batch as usize);
    let f32s = |count: usize| count * size_of::<f32>();
    let mut spans = vec![
        ParkedSpan { rows: ScratchRows::Res, bytes: f32s(rows * w.hc) },
        ParkedSpan { rows: ScratchRows::Inject, bytes: f32s(rows * w.inject) },
    ];
    if xn_half {
        spans.push(ParkedSpan {
            rows: ScratchRows::XnHalf,
            bytes: rows * w.hc * size_of::<gufo_hip::F16>(),
        });
        spans.push(ParkedSpan { rows: ScratchRows::XnQ8t, bytes: k::q8_tiled_bytes(rows, w.hc) });
    } else {
        spans.push(ParkedSpan { rows: ScratchRows::Xn, bytes: f32s(rows * w.hc) });
    }
    if deferred {
        spans.push(ParkedSpan { rows: ScratchRows::BlockOut, bytes: f32s(rows * w.hidden) });
        spans.push(ParkedSpan {
            rows: ScratchRows::DeferW,
            bytes: f32s(rows * core.model.config.hc_count as usize),
        });
    }
    spans
}

/// Bytes of the largest set of [`parked_spans`].
fn parked_capacity(core: &Core) -> usize {
    [(false, true), (true, true)]
        .iter()
        .map(|&(xn_half, deferred)| {
            parked_spans(core, xn_half, deferred).iter().map(|span| span.bytes).sum::<usize>()
        })
        .max()
        .unwrap_or(0)
}

/// Layers after which a prefill pass split into `groups` groups of about
/// equal depth stops (`LayerHookBoundaries`): never before the PLE layer has
/// read its n-gram rows, whose table read uses buffers a decode reuses.
fn layer_stops(c: &Config, groups: usize) -> Vec<u32> {
    let first = c.ple_layer.unwrap_or(0);
    let layers = c.num_layers as usize;
    let mut after: Vec<u32> = Vec::new();
    for k in 1..groups {
        let Some(layer) = (k * layers / groups).checked_sub(1) else {
            continue;
        };
        let layer = layer as u32;
        if layer >= first && layer + 1 < c.num_layers && after.last() != Some(&layer) {
            after.push(layer);
        }
    }
    after
}

impl Executor {
    /// Sizes the scratch for `options.narrow_batch` rows and, where state is
    /// demand-mapped, the wide row sets up to `options.max_batch` rows in a
    /// scratch arena (`Executor::Create`); without one every pass is narrow
    /// and `max_batch` becomes the narrow width.
    pub fn new(
        model: Arc<DeviceModel>,
        ngram: Option<Arc<NgramTable>>,
        options: Options,
    ) -> Result<Self, String> {
        let mut max_batch = options.max_batch.max(1);
        let narrow = match options.narrow_batch {
            0 => max_batch,
            narrow => narrow.min(max_batch),
        };
        // Wide passes run on their own scratch, mapped only while they run
        // (#952), at the narrowest of several widths that fits. Without
        // demand mapping, every pass is narrow.
        let mut wide_rows = Vec::new();
        let arena = if narrow < max_batch {
            wide_rows = WidePasses::widths(narrow, max_batch);
            let rows: usize = wide_rows.iter().map(|&width| width as usize).sum();
            let arena = gufo_hip::scratch_arena::reserve(rows * ARENA_ROW_BYTES_BOUND);
            if arena.is_none() {
                max_batch = narrow;
                wide_rows.clear();
            }
            arena
        } else {
            None
        };
        let max_logit_rows = options.max_logit_rows.clamp(1, max_batch);
        let options = Options {
            ops: options.ops,
            max_batch,
            narrow_batch: narrow,
            max_logit_rows,
            max_speculative: options.max_speculative.clamp(1, max_logit_rows),
            max_verify: if options.max_verify == 0 {
                options.max_speculative
            } else {
                options.max_verify
            }
            .clamp(options.max_speculative.clamp(1, max_logit_rows), max_logit_rows),
            max_context: options.max_context,
            dflash2_layers: options.dflash2_layers,
            dflash2_mixed: options.dflash2_mixed,
            bf16_prefill_residual: options.bf16_prefill_residual,
        };
        let dflash2 = options.dflash2_layers[0] != 0;
        let c = &model.config;
        if options.max_context > c.max_context_length() {
            return Err("executor context exceeds the model context".into());
        }
        let context_capacity = c.context_length.max(options.max_context);
        // With YaRN configured, every session starts unscaled
        // (`set_yarn_factor` re-rotates its keys as it grows).
        let dynamic_yarn = c.rope_scaling.enabled();
        let yarn_max = c.rope_scaling;
        let yarn = if dynamic_yarn {
            YarnRope::default()
        } else {
            make_yarn_rope(&c.rope_scaling, c.rotary_dim, c.rope_theta)
        };
        let stream = Stream::new().map_err(|e| format!("hipStreamCreate: {e}"))?;
        // The first token would otherwise load these functions on the decode
        // path; preparation launches no work.
        let prepared = k::prepare_decode_kernels(&stream)
            .map_err(|e| format!("decode kernel preparation: {e}"))?;
        if prepared != gufo_hip::Launch::Launched {
            return Err("quantized GEMM tier initialization failed".into());
        }
        if (model.mtp.is_some() || dflash2)
            && gufo_qwen_kernels::prepare_batched_argmax(&stream)
                .map_err(|e| format!("MTP argmax preparation: {e}"))?
                != gufo_hip::Launch::Launched
        {
            return Err("MTP argmax preparation failed".into());
        }
        let blaslt = BlasLt::new(&stream, 0).map_err(|e| format!("hipblasLtCreate failed: {e}"))?;
        let (s, stage, host, mask_words) = Scratch::new(
            &stream,
            &model,
            max_batch,
            narrow,
            max_logit_rows,
            context_capacity,
            options.ops.hc_mix_q8_fused_state_words,
            options.bf16_prefill_residual,
        )
        .map_err(|e| format!("executor scratch: {e}"))?;
        // Wide passes run on further sets of the row buffers, one per
        // width, whose pages are mapped only while such passes run; every
        // other buffer is shared.
        let wide = match arena {
            Some(arena) => {
                let mut idle = Vec::with_capacity(wide_rows.len());
                for &width in &wide_rows {
                    let _ = arena.start_set();
                    let rows = RowScratch::carve(
                        RowMemory::Arena(&stream, &arena),
                        &model,
                        width,
                        mask_words,
                        options.bf16_prefill_residual,
                    )
                    .map_err(|e| format!("wide pass scratch: {e}"))?;
                    idle.push(rows);
                }
                let passes = WidePasses { arena, rows: wide_rows, narrow };
                Some(WideRows { idle, passes: Arc::new(passes), active: None })
            }
            None => None,
        };
        stream.synchronize().map_err(|e| format!("executor scratch: {e}"))?;
        let c = &model.config;
        let wide_mixer = c.hc_count == 4
            && c.hidden_size.is_multiple_of(32)
            && model
                .layers
                .first()
                .is_some_and(|l| l.hc_ffn.down.format() == gufo_formats::GgmlType::Q8_0);
        let widths = Widths::new(c, mask_words, narrow);
        let id = NEXT_EXECUTOR.fetch_add(1, Ordering::Relaxed);
        // Admission reserved the lazy scratch: snapshots must not take it.
        let speculative = model.mtp.is_some() || dflash2;
        let copy_rows = if speculative { copy_rows(options, WIDE_ROWS) } else { 0 };
        let pool =
            Pool::new(lazy_scratch_bytes(&model.config, options, model.mtp.is_some(), copy_rows))?;
        let dflash = if dflash2 {
            let (layers, mixed) = (options.dflash2_layers, options.dflash2_mixed);
            Some(DflashCapture::new(&stream, layers, c.hidden_size, mixed)?)
        } else {
            None
        };
        let saver = crate::snapshot::Saver::new(
            id,
            model.config.clone(),
            options.max_speculative,
            Arc::clone(&pool),
        )?;
        let chains_gdn = crate::state::chains_gdn(&model.config);
        let step = (
            Stream::new().map_err(|e| format!("step prefetch stream: {e}"))?,
            Event::new().map_err(|e| format!("step prefetch fork event: {e}"))?,
        );
        let mut executor = Self {
            id,
            stream,
            step,
            pool,
            saver,
            core: Core {
                side: Side {
                    stream: Stream::new().map_err(|e| format!("side stream: {e}"))?,
                    start: Event::new().map_err(|e| format!("side stream fork event: {e}"))?,
                    done: Event::new().map_err(|e| format!("side stream join event: {e}"))?,
                },
                prefetch_side: Some(Side {
                    stream: Stream::new().map_err(|e| format!("prefetch stream: {e}"))?,
                    start: Event::new().map_err(|e| format!("prefetch fork event: {e}"))?,
                    done: Event::new().map_err(|e| format!("prefetch join event: {e}"))?,
                }),
                model,
                ngram,
                options,
                blaslt,
                s,
                stage,
                host,
                route: Route::default(),
                widths,
                mask_words,
                context_capacity,
                yarn,
                dynamic_yarn,
                yarn_max,
                wide_mixer,
                chains_gdn,
                decode_overlap: false,
                decode_prefetch: false,
                ple_pending: false,
                prefetch: PlePrefetch::default(),
                ple_cold: false,
                park_spare: None,
                batch_logits: None,
                batch_gdn: None,
                attn_batch: None,
                attention_batches: 0,
                deferred: crate::batch::DeferredRows::default(),
                batch_rows: 0,
                copies: WideCopies { cap: WIDE_ROWS, ..WideCopies::default() },
                selected: None,
                penalty_rows: None,
                verification: None,
                checkpoints: Default::default(),
                wide,
                dflash,
                lora: crate::lora::PassAdapters::default(),
            },
        };
        executor.calibrate_decode_overlap()?;
        // The weight prefetch adds cross-stream dependencies of the same kind
        // as the shared-expert overlap; where those cost more than the
        // overlap saves (Gufo issue #1107), the prefetch would too.
        executor.core.decode_prefetch = executor.core.decode_overlap;
        Ok(executor)
    }

    /// Times every layer's one-row MoE with and without the shared-expert
    /// overlap and keeps the faster layout in `decode_overlap`
    /// (`CalibrateDecodeOverlap`, about 120 ms). Touches only scratch and
    /// restores the dispatch state: no session or model state.
    fn calibrate_decode_overlap(&mut self) -> Result<(), String> {
        let core = &mut self.core;
        core.decode_overlap = false;
        // rocprofiler-sdk (rocprofv3) deadlocks on a decode graph whose
        // shared expert runs on the side stream: its queue interception
        // threads wait on the cross-queue dependency before writing the
        // packet that satisfies it. Profiled runs keep the serial layout,
        // whose outputs are the same (Gufo #1712).
        if module_loaded("librocprofiler-sdk.so.1") {
            return Ok(());
        }
        // Only Q8_0 shared experts overlap (see `Pass::moe`).
        let q8_shared = |l: &Layer| {
            [&l.moe.shexp_gate, &l.moe.shexp_up, &l.moe.shexp_down]
                .iter()
                .all(|w| w.format() == gufo_formats::GgmlType::Q8_0)
        };
        if !core.model.layers.iter().any(q8_shared) {
            return Ok(());
        }
        let error = |e: &dyn std::fmt::Display| format!("overlap calibration: {e}");
        // One decode row through every layer: the weights stream from memory
        // as they do in decode instead of being reread from cache.
        let hidden = core.model.config.hidden_size as usize;
        let row: Vec<f32> = (0..hidden).map(|i| 0.1 * (i as f32 * 0.13).sin()).collect();
        self.stream.upload(&row, core.s.mixed.slice_mut(0..hidden)).map_err(|e| error(&e))?;
        // Eager passes, not graph replays: the fork and join cost shows in
        // eager passes too, so they rank the layouts the same way. Alternate
        // the layouts and keep each one's fastest pass; the first round is
        // not timed.
        let dispatch = core.dispatch();
        let model = Arc::clone(&core.model);
        let mut best = [f64::INFINITY; 2];
        for round in 0..4 {
            for (layout, best) in best.iter_mut().enumerate() {
                core.decode_overlap = layout == 1;
                let start = std::time::Instant::now();
                for layer in &model.layers {
                    // In decode the mixer rewrites each layer's MoE input,
                    // which invalidates the converted-input caches: every
                    // layer converts its input instead of reusing the
                    // previous layer's copy of the same `mixed`.
                    core.route.xn_q8 = None;
                    core.route.mixed_q8 = None;
                    core.route.pending_combine = None;
                    core.stage.q8t_src = None;
                    core.stage.half_src = None;
                    core.pass(&self.stream, 0).moe(&layer.moe, 1, false).map_err(|e| error(&e))?;
                }
                self.stream.synchronize().map_err(|e| error(&e))?;
                if round > 0 {
                    *best = best.min(start.elapsed().as_secs_f64());
                }
            }
        }
        core.set_dispatch(dispatch);
        // A tie keeps the serial layout. The layouts' outputs are identical,
        // so either choice changes only speed.
        core.decode_overlap = best[1] < best[0];
        Ok(())
    }

    pub fn config(&self) -> &Config {
        &self.core.model.config
    }

    pub fn options(&self) -> Options {
        self.core.options
    }

    /// The widest pass: `max_batch` rows where wide passes may run, else
    /// the narrow width.
    pub fn max_batch(&self) -> u32 {
        self.core.options.max_batch
    }

    /// Rows every pass may take, backed for the executor's life.
    pub fn narrow_batch(&self) -> u32 {
        self.core.options.narrow_batch
    }

    /// Rows one pass may take now: the mapped wide set's, otherwise the
    /// narrow width (`pass_rows`).
    pub fn pass_rows(&self) -> u32 {
        self.core
            .wide
            .as_ref()
            .map_or(self.core.options.narrow_batch, |wide| wide.passes.pass_rows())
    }

    /// Bytes the wide set maps beyond the narrow rows; zero when wide
    /// passes are unavailable (`WidePassBytes`).
    pub fn wide_pass_bytes(&self) -> usize {
        self.core.wide.as_ref().map_or(0, |wide| wide.passes.bytes())
    }

    /// Layers of decode batches whose attention ran as one launch per kernel
    /// over every session's rows (`attention_batches_`, Gufo #2018).
    pub fn attention_batches(&self) -> u64 {
        self.core.attention_batches
    }

    /// The wide passes' state, shared with whoever plans steps or releases
    /// at idle without this executor; `None` where every pass is narrow.
    pub fn wide_passes(&self) -> Option<Arc<WidePasses>> {
        self.core.wide.as_ref().map(|wide| Arc::clone(&wide.passes))
    }

    /// Maps the narrowest wide set of at least `min(rows, max_batch)` rows
    /// when the host can spare it ([`WidePasses::acquire`]); true when wide
    /// passes may run.
    pub fn acquire_wide_passes(&self, rows: usize) -> bool {
        self.core.wide.as_ref().is_some_and(|wide| wide.passes.acquire(rows))
    }

    /// Returns the wide set's pages to the driver (`ReleaseWidePasses`).
    /// Waits for in-flight GPU work; called between passes, and a no-op
    /// while a pass holds them. The scratch is on the narrow set afterwards
    /// whatever a pass left.
    pub fn release_wide_passes(&mut self) {
        self.core.use_narrow();
        if let Some(wide) = &self.core.wide {
            wide.passes.release();
        }
    }

    /// For a pass of `n` rows wider than the narrow set: holds the mapped
    /// wide set's pages and puts the set into the scratch (`WidePassScope`);
    /// refused when none is mapped or it is narrower. A narrow pass runs on
    /// the narrow set.
    fn begin_wide(&mut self, n: usize) -> Result<Option<WideHold>, String> {
        if n <= self.core.options.narrow_batch as usize {
            self.core.use_narrow();
            return Ok(None);
        }
        let hold = self
            .core
            .wide
            .as_ref()
            .and_then(|wide| {
                let hold = wide.passes.hold()?;
                let rows = *wide.passes.rows.get(hold.set)?;
                (n <= rows as usize).then_some(hold)
            })
            .ok_or("token batch is empty or exceeds the batch limit")?;
        self.core.use_wide(hold.set);
        Ok(Some(hold))
    }

    pub fn stream(&self) -> &Stream {
        &self.stream
    }

    /// Allocates the adapter scratch shared by every session's passes once,
    /// at the first registration: the rank vectors of small-row updates and
    /// a nonfinite flag per logit row of any adapted pass.
    pub fn ensure_lora_scratch(&mut self) -> Result<(), String> {
        let rows = self.core.options.max_logit_rows.max(crate::batch::MAX_BATCH_ROWS);
        self.core.lora.ensure_scratch(&self.stream, rows)
    }

    /// Allocates the routed IDs a row window past row 0 copies for its
    /// half-route routed down update once, for the widest row set: the
    /// first LoRA registration on a model with routed expert down sites.
    pub fn ensure_lora_window_ids(&mut self) -> Result<(), String> {
        let core = &mut self.core;
        let widest = core.wide.as_ref().and_then(|wide| wide.passes.rows.last().copied());
        let rows = widest.unwrap_or(0).max(core.widths.scratch_rows as u32) as usize;
        let spec = core.s.ids.spec();
        core.lora.ensure_window_ids(&self.stream, rows * core.widths.used, spec)
    }

    /// The first row of the head mixer's output in the scratch, which the
    /// last pass projected through its output head (`HeadInput`): GPU
    /// checks hold the target head's adapter update to its factors with it.
    pub fn head_input(&self) -> Result<Vec<f32>, String> {
        let mut x = vec![0.0; self.config().hidden_size as usize];
        self.stream
            .download(self.core.s.mixed.slice(0..x.len()), &mut x)
            .map_err(|e| format!("head input: {e}"))?;
        Ok(x)
    }

    pub fn has_mtp(&self) -> bool {
        self.core.model.mtp.is_some()
    }

    /// A DFlash2 drafter is attached (`dflash2()`).
    pub fn dflash2(&self) -> bool {
        self.core.dflash.is_some()
    }

    /// Whether speculative sessions are possible (MTP or DFlash2).
    pub fn speculative(&self) -> bool {
        self.has_mtp() || self.dflash2()
    }

    /// Most rows a single session may verify at once when it copies every
    /// proposal after the anchor from its history
    /// ([`forward_wide`](Self::forward_wide)); 0 without a drafter
    /// (`max_copy_rows`).
    pub fn max_copy_rows(&self) -> u32 {
        if self.speculative() { copy_rows(self.core.options, self.core.copies.cap) } else { 0 }
    }

    /// Caps [`max_copy_rows`](Self::max_copy_rows) before any session is
    /// created, so that the wide rollback rows fit beside the configured
    /// sessions (`LimitCopyRows`). Sessions keep the trunk rows of the width
    /// they were created with, and verify no wider.
    pub fn limit_copy_rows(&mut self, rows: u32) {
        self.core.copies.cap = rows;
        self.pool.reserve_scratch(self.deferred_scratch_bytes());
    }

    /// Wide copy verifications this executor ran.
    pub fn copy_passes(&self) -> u64 {
        self.core.copies.passes
    }

    /// Trunk rows a session keeps for the draft block
    /// (`mtp_target_hidden`): a wide copy verification leaves all of its
    /// rows for the catch-up that follows it.
    pub(crate) fn kept_rows(&self) -> u32 {
        self.core.options.max_speculative.max(self.max_copy_rows())
    }

    /// The last prompt pass's (`prompt`; empty after
    /// [`clear_dflash_features`](Self::clear_dflash_features) until one
    /// captures them) or other pass's features (`LastDflashFeatures`):
    /// the other passes' rows `[0, n)` (n <= [`DFLASH_SMALL_ROWS`]) are
    /// always at the start of their buffer.
    pub fn last_dflash_features(&self, prompt: bool) -> Option<DflashFeatures> {
        let capture = self.core.dflash.as_ref()?;
        if prompt {
            return (capture.prompt.count != 0).then_some(capture.prompt);
        }
        let mut f = DflashFeatures::default();
        f.ranges[0] = DflashRange { first: 0, rows: DFLASH_SMALL_ROWS, row: 0 };
        f.count = 1;
        Some(f)
    }

    /// Forgets the last prompt pass's features (`ClearDflashFeatures(true)`);
    /// the other passes' features are always the small buffer's rows, which
    /// nothing clears.
    pub fn clear_dflash_features(&mut self) {
        if let Some(capture) = self.core.dflash.as_mut() {
            capture.prompt = DflashFeatures::default();
        }
    }

    /// The stream, checkpoint slot `slot`'s DFlash2 window and the last
    /// prompt pass's features with their buffer (`D2CheckpointWindow`'s
    /// operands).
    #[allow(clippy::type_complexity)]
    pub(crate) fn dflash_window_parts(
        &mut self,
        slot: usize,
    ) -> Result<
        (
            &Stream,
            Option<gufo_hip::DeviceSliceMut<'_, gufo_hip::F16>>,
            Option<(DflashFeatures, gufo_hip::DeviceSlice<'_, gufo_hip::F16>)>,
        ),
        String,
    > {
        let storage = self
            .core
            .checkpoints
            .get_mut(slot)
            .and_then(Option::as_mut)
            .ok_or("checkpoint storage is missing")?;
        let features = self
            .core
            .dflash
            .as_ref()
            .filter(|c| c.prompt.count != 0)
            .map(|c| (c.prompt, c.wide.as_slice()));
        Ok((&self.stream, storage.window_mut(), features))
    }

    /// The feature buffer of `features` (F16 `[rows][5 x hidden]`).
    pub fn dflash_feature_rows(
        &self,
        features: &DflashFeatures,
    ) -> Option<gufo_hip::DeviceSlice<'_, gufo_hip::F16>> {
        let capture = self.core.dflash.as_ref()?;
        Some(if features.prompt { capture.wide.as_slice() } else { capture.small.as_slice() })
    }

    /// Whether decode passes run the shared expert on the side stream, as
    /// the load-time calibration chose.
    pub fn decode_overlap(&self) -> bool {
        self.core.decode_overlap
    }

    /// Sets the decode layout, so checks cover both; their outputs are
    /// identical.
    pub fn set_decode_overlap(&mut self, overlap: bool) {
        self.core.decode_overlap = overlap;
    }

    /// Whether decode passes read weights ahead into the last-level cache,
    /// as the load-time calibration chose with the overlap.
    pub fn decode_prefetch(&self) -> bool {
        self.core.decode_prefetch
    }

    /// Turns the decode weight prefetch on or off, so checks cover both;
    /// the outputs are identical.
    pub fn set_decode_prefetch(&mut self, prefetch: bool) {
        self.core.decode_prefetch = prefetch;
    }

    /// Reads the first layer's leading weights on a stream of their own
    /// after the queued work, while the host waits for it and launches the
    /// next target pass (`PrefetchStep`, Gufo #2035), with `decode_prefetch`.
    /// Nothing waits for these reads; one that cannot be queued is left out.
    pub fn prefetch_step(&self) {
        let Some(layer) = self.core.model.layers.first().filter(|_| self.core.decode_prefetch)
        else {
            return;
        };
        let input = match &layer.block {
            Block::Linear(l) => l.ssm_in.as_ref(),
            Block::Attention(a) => a.qkv.as_ref(),
        };
        let mut ranges = [
            Some((&layer.hc_attn.down, STEP_PREFETCH_MIXER_BYTES)),
            Some((&layer.hc_attn.up, STEP_PREFETCH_MIXER_BYTES)),
            input.map(|w| (w, STEP_PREFETCH_INPUT_BYTES)),
        ]
        .into_iter()
        .flatten()
        .filter_map(|(w, bytes)| prefetch_range(w, bytes));
        let Some(a) = ranges.next() else {
            return;
        };
        let (b, c) = (ranges.next(), ranges.next());
        let (stream, fork) = &self.step;
        if self.stream.record(fork).is_err() || stream.wait_event(fork).is_err() {
            return;
        }
        let len = |r: &Option<gufo_hip::DeviceSlice<'_, u8>>| r.as_ref().map_or(0, |r| r.len());
        let (b_bytes, c_bytes) = (len(&b), len(&c));
        let _ =
            k::prefetch_ranges(stream, a, a.len(), b, b_bytes, c, c_bytes, STEP_PREFETCH_BLOCKS);
    }

    /// Device bytes of the weights.
    pub fn resident_bytes(&self) -> usize {
        self.core.model.resident_bytes
    }

    /// Device scratch the first batched decode still allocates
    /// (`DeferredScratchBytes`).
    pub fn deferred_scratch_bytes(&self) -> usize {
        let c = self.config();
        let logits = if self.core.batch_logits.is_some() {
            0
        } else {
            batch_logit_bytes(c, self.core.options)
        };
        // Slot 0 holds a pass's first checkpoint; a pass with more takes the
        // others only while it runs (`release_pass_checkpoints`).
        let checkpoint = if self.core.checkpoints[0].is_some() {
            0
        } else {
            CheckpointStorage::bytes(
                c,
                self.core.options.max_speculative,
                self.has_mtp(),
                self.dflash2(),
            )
        };
        // Rollback rows of a wide copy verification's later segments.
        let segments =
            wide_segments(self.max_copy_rows()).saturating_sub(self.core.copies.segments.len());
        // Committed spare blocks for captures, whether or not they exist yet.
        logits
            + checkpoint
            + segments * WideSegment::bytes(c)
            + SPARE_BLOCKS * CheckpointStorage::mutable_bytes(c)
    }

    pub fn create_session(&self, mode: SessionMode, max_context: u32) -> Result<Session, String> {
        // A speculative session keeps the draft block's state only with MTP
        // (DFlash2 keeps its own, `dflash2::State`).
        let speculative = mode == SessionMode::Speculative && self.has_mtp();
        if mode == SessionMode::Speculative && !self.speculative() {
            return Err("speculative session requires a loaded MTP or DFlash2 drafter".into());
        }
        if max_context == 0 || max_context > self.core.context_capacity {
            return Err("session context exceeds the model context".into());
        }
        let draft = self.core.model.draft.as_ref().filter(|_| speculative);
        let mut session = Session::new(
            &self.stream,
            self.id,
            self.config(),
            max_context,
            self.core.options.max_batch,
            self.kept_rows(),
            speculative,
            draft.map(draft_table_shape),
        )
        .map_err(|e| format!("session allocation: {e}"))?;
        // The table starts with the special tokens; every other slot is
        // empty.
        if let Some(draft) = draft {
            self.write_draft_rows(&mut session, 0, &draft.specials, true)?;
            self.stream.synchronize().map_err(|e| format!("draft table init: {e}"))?;
        }
        Ok(session)
    }

    /// Copies output rows `ids` into the session's draft table from slot
    /// `first` on and, with `clear`, empties every later slot and drops its
    /// extension (`AppendDraftRows`, `ClearDraftRows`). Enqueued on the
    /// stream, never during graph capture.
    pub fn write_draft_rows(
        &self,
        session: &mut Session,
        first: u32,
        ids: &[i32],
        clear: bool,
    ) -> Result<(), String> {
        let head =
            self.core.model.draft.as_ref().ok_or("the model drafts over its full vocabulary")?;
        let table = session
            .mtp
            .as_mut()
            .and_then(|m| m.draft.as_mut())
            .filter(|_| session.owner == self.id)
            .ok_or("session without a draft table")?;
        let (first, slots) = (first as usize, DRAFT_VOCAB_EXTRA_ROWS as usize);
        if first > slots || ids.len() > slots - first {
            return Err("invalid draft table update".into());
        }
        if ids.is_empty() && !clear {
            return Ok(());
        }
        let row = head.row_bytes;
        let output = self.core.model.output.view().bytes();
        let vocab = self.config().vocab_size;
        let host = table.host.host_mut().map_err(|e| e.to_string())?;
        for (slot, &id) in (first..).zip(ids) {
            if id < 0 || id as u32 >= vocab {
                return Err("draft table token out of range".into());
            }
            let id = id as usize;
            self.stream
                .copy(
                    output.range(id * row..(id + 1) * row),
                    table.rows.slice_mut(slot * row..(slot + 1) * row),
                )
                .map_err(|e| format!("draft table row: {e}"))?;
            host[slot] = id as u32;
        }
        if clear {
            // Stale rows stay; padding masks the slot.
            host[first + ids.len()..].fill(u32::MAX);
            table.table_rows = head.table_rows();
            table.extension = 0;
        }
        self.stream
            .upload_indices_async(&mut table.host, slots, &mut table.ids)
            .map_err(|e| format!("draft table ids: {e}"))
    }

    /// The extension groups the session's draft table holds, one bit each
    /// (`DraftTableExtension`).
    pub fn draft_table_extension(&self, session: &Session) -> u32 {
        session.mtp.as_ref().and_then(|m| m.draft.as_ref()).map_or(0, |table| table.extension)
    }

    /// Sets the session's draft table extension to the shared extension
    /// groups whose bits are in `groups` (`ExtendDraftTable`, Gufo #1872); a
    /// no-op when it holds them already. The table slots in `covered` hold
    /// tokens of those groups; they are emptied, so no token is proposed
    /// from two rows (a sampled proposal's candidates must be distinct).
    /// Enqueued on the stream, never during graph capture.
    pub fn extend_draft_table(
        &self,
        session: &mut Session,
        groups: u32,
        covered: &[u32],
    ) -> Result<(), String> {
        let head =
            self.core.model.draft.as_ref().ok_or("the model drafts over its full vocabulary")?;
        let table = session
            .mtp
            .as_mut()
            .and_then(|m| m.draft.as_mut())
            .filter(|_| session.owner == self.id)
            .ok_or("invalid draft table extension")?;
        if groups == table.extension {
            return Ok(());
        }
        let slots = head.table_rows() as usize;
        if !covered.is_empty() {
            let host = table.host.host_mut().map_err(|e| e.to_string())?;
            for &slot in covered {
                // Padding masks the slot (`MaskDraftLogits`).
                *host.get_mut(slot as usize).ok_or("invalid draft table slot")? = u32::MAX;
            }
            self.stream
                .upload_indices_async(&mut table.host, slots, &mut table.ids)
                .map_err(|e| format!("draft table ids: {e}"))?;
        }
        // The rows stay shared (`draft_table_logits`); the IDs remap the
        // argmax.
        let mut rows = head.table_rows();
        if let Some(extension) = &head.extension {
            extension.for_each_run(groups, |first, count| {
                self.stream
                    .copy_indices(
                        extension.ids.slice(first as usize..(first + count) as usize),
                        &mut table.ids,
                        rows as usize,
                    )
                    .map_err(|e| format!("draft table extension ids: {e}"))?;
                rows += count;
                Ok::<(), String>(())
            })?;
        }
        table.table_rows = rows;
        table.extension = groups;
        Ok(())
    }

    /// The state a session of `mode` at `max_context` declares
    /// (`DeclareSessionState`).
    fn declare_session_state(
        &self,
        mode: SessionMode,
        max_context: u32,
    ) -> Result<crate::state::SessionStateLayout, String> {
        // The draft block's state belongs to MTP sessions only (Gufo's
        // DFlash2 sessions declare it unused).
        let speculative = mode == SessionMode::Speculative && self.has_mtp();
        crate::state::declare_session_state(
            self.config(),
            max_context,
            self.core.options.max_batch,
            self.kept_rows(),
            speculative,
            self.core.model.draft.as_ref().filter(|_| speculative).map(draft_table_shape),
        )
    }

    /// Private device bytes of a session with `rollback_depth` rows
    /// (`SessionBytes`): its declared state, Gufo's control block and the
    /// rollback rows. A context no session can have counts as unbounded.
    pub fn session_bytes(&self, mode: SessionMode, max_context: u32, rollback_depth: u32) -> usize {
        // Demand-mapped regions charge whole pages (Gufo #1668).
        let count =
            if gufo_hip::vmm::demand_mapped() { StateBytes::Pages } else { StateBytes::Size };
        self.declare_session_state(mode, max_context).map_or(usize::MAX, |layout| {
            layout.declaration.bytes(count)
                + crate::state::CONTROL_BYTES
                + self.rollback_bytes(rollback_depth)
        })
    }

    /// Bytes of `depth` rollback rows of a session (`RollbackBytes`).
    pub fn rollback_bytes(&self, depth: u32) -> usize {
        if depth == 0 {
            return 0;
        }
        let c = self.config();
        let attention = (c.num_layers / c.full_attention_interval) as usize;
        let linear = c.num_layers as usize - attention;
        let conv = (c.ssm_conv_kernel as usize - 1) * c.ssm_conv_channels() as usize;
        let state = c.ssm_num_v_heads as usize * (c.ssm_head_dim as usize).pow(2);
        let ple = if c.ple_layer.is_some() {
            c.ple_conv_history() as usize * c.hc_dim() as usize
        } else {
            0
        };
        let rollback_state = state + (depth as usize - 1) * gdn_rollback_row_floats(1, c);
        ((linear * conv + ple) * depth as usize + linear * rollback_state) * 4
    }

    /// The part of [`Executor::session_bytes`] a session maps only as it
    /// writes it, its K/V regions (`DemandMappedBytes`); zero without
    /// demand mapping.
    pub fn demand_mapped_bytes(&self, mode: SessionMode, max_context: u32) -> usize {
        if !gufo_hip::vmm::demand_mapped() {
            return 0;
        }
        self.declare_session_state(mode, max_context)
            .map_or(0, |layout| layout.declaration.context_bytes(StateBytes::Pages))
    }

    /// Installs a request's image prompt and encoder on the session
    /// (`Session::ConfigureVision`).
    pub fn configure_vision(
        &self,
        session: &mut Session,
        prompt: Option<Arc<Prompt>>,
        encoder: Option<Arc<Encoder>>,
    ) -> Result<(), String> {
        if let Some(prompt) = &prompt {
            prompt.rope.validate(session.max_context).map_err(|e| e.message().to_string())?;
        }
        session.vision.configure(prompt, encoder, &self.stream).map_err(|e| e.message().to_string())
    }

    /// Appends `tokens` (at most `pass_rows`) to the session and returns the
    /// logits of the last `n_logits` tokens in `logits` (`n_logits * vocab`
    /// floats) when given; the rows stay on the device for verification
    /// otherwise (`Forward`).
    pub fn forward(
        &mut self,
        session: &mut Session,
        tokens: &[i32],
        n_logits: u32,
        logits: Option<&mut [f32]>,
        mode: ForwardMode,
    ) -> Result<(), String> {
        self.forward_checkpoint(session, tokens, n_logits, logits, mode, &mut [], &[])
    }

    /// Commits checkpoint slot 0 on first use (`ReservePrefillCheckpoint`).
    /// False without device headroom for it: the caller then captures at a
    /// pass boundary instead. The lazy-scratch reserve counts the slot, so it
    /// may take its own share of the reserve.
    pub(crate) fn reserve_checkpoint(&mut self) -> Result<bool, String> {
        if self.core.checkpoints[0].is_some() {
            return Ok(true);
        }
        let c = self.config();
        let bytes = CheckpointStorage::bytes(
            c,
            self.core.options.max_speculative,
            self.has_mtp(),
            self.dflash2(),
        );
        if !self.pool.fits_reserved(bytes, bytes) {
            return Ok(false);
        }
        let storage = CheckpointStorage::new(
            &self.stream,
            c,
            self.core.options.max_speculative,
            (self.has_mtp(), self.dflash2()),
            true,
        )
        .map_err(|e| format!("checkpoint storage: {e}"))?;
        self.core.checkpoints[0] = Some(storage);
        Ok(true)
    }

    /// Makes checkpoint slot `slot` exist for the pass about to run. Slot 0
    /// must be reserved; the others are allocated when a pass first needs
    /// them, and without device headroom (false) the pass ends at the
    /// previous checkpoint instead.
    pub(crate) fn checkpoint_slot(&mut self, slot: usize) -> Result<bool, String> {
        if slot >= MAX_PASS_CHECKPOINTS {
            return Err("prefill checkpoint slot out of range".into());
        }
        if self.core.checkpoints[slot].is_some() {
            return Ok(true);
        }
        if slot == 0 {
            return Err("prefill checkpoint arena is not reserved".into());
        }
        let c = self.config();
        let bytes = CheckpointStorage::bytes(
            c,
            self.core.options.max_speculative,
            self.has_mtp(),
            self.dflash2(),
        );
        if !self.pool.fits(bytes) {
            return Ok(false);
        }
        // A failed allocation also ends the pass at the previous checkpoint.
        let Ok(storage) = CheckpointStorage::new(
            &self.stream,
            c,
            self.core.options.max_speculative,
            (self.has_mtp(), self.dflash2()),
            false,
        ) else {
            return Ok(false);
        };
        self.core.checkpoints[slot] = Some(storage);
        Ok(true)
    }

    /// Whether sessions scale YaRN with their context (`DynamicYarn`).
    pub fn dynamic_yarn(&self) -> bool {
        self.core.dynamic_yarn
    }

    /// The factor a session ending at `end_position` takes (`YarnLevelFor`):
    /// 1 within the native context, else the smallest whole factor covering
    /// it, at most the configured one.
    pub fn yarn_level_for(&self, end_position: usize) -> f32 {
        if !self.core.dynamic_yarn {
            return 1.0;
        }
        let max = &self.core.yarn_max;
        crate::rope_scaling::dynamic_yarn_level(
            end_position,
            max.original_context as usize,
            max.factor,
        )
    }

    /// Rows, at most `cap`, from `yarn_level_for(end)` on that keep its
    /// level ([`crate::rope_scaling::dynamic_yarn_level_rows`]); `cap`
    /// without dynamic YaRN (`YarnLevelRows`).
    pub fn yarn_level_rows(&self, end: usize, cap: usize) -> usize {
        if !self.core.dynamic_yarn {
            return cap;
        }
        let max = &self.core.yarn_max;
        crate::rope_scaling::dynamic_yarn_level_rows(
            end,
            cap,
            max.original_context as usize,
            max.factor,
        )
    }

    /// The factor a session's cached keys are rotated with (`YarnFactor`).
    pub fn yarn_factor(&self, session: &Session) -> f32 {
        session.yarn_factor
    }

    /// The rope constants of `factor` (1: native).
    fn yarn_rope_for(&self, factor: f32) -> YarnRope {
        if factor == 1.0 {
            return YarnRope::default();
        }
        let c = self.config();
        let scaling = RopeScaling { factor, ..self.core.yarn_max };
        make_yarn_rope(&scaling, c.rotary_dim, c.rope_theta)
    }

    /// Moves the session to `factor` (`SetYarnFactor`): re-rotates its cached
    /// attention keys and pooled indexer keys, trunk and draft block, from
    /// the factor they were written with, and drops its graphs, which carry
    /// the old constants. Retained snapshots copy out the rows first. A
    /// prefill checkpoint over these rows is consumed before the next
    /// forward, which this precedes.
    pub fn set_yarn_factor(&mut self, session: &mut Session, factor: f32) -> Result<(), String> {
        if !self.core.dynamic_yarn || factor == session.yarn_factor {
            return Ok(());
        }
        let to = self.yarn_rope_for(factor);
        let from = session.yarn_rope;
        session.preserve(0, 0)?;
        // Every key row is rewritten in place from its own contents: pages
        // a checkpoint shares are copied first (Gufo #1308's
        // `BeforeRewrite`).
        session.unshare_kv(
            false,
            0,
            session.position,
            session.position,
            0,
            session.blocks,
            session.blocks,
        )?;
        if let Some((position, blocks)) = session.mtp.as_ref().map(|m| (m.position, m.blocks)) {
            session.unshare_kv(true, 0, position, position, 0, blocks, blocks)?;
        }
        let c = self.config().clone();
        let error = |e: LaunchError| format!("dynamic YaRN re-rotation failed: {e}");
        let (position, blocks) = (session.position, session.blocks);
        let rope = session.vision.rope();
        for cache in session.attention.iter_mut().flatten() {
            if position != 0 {
                rerotate(
                    &self.stream,
                    cache.k_cache.slice_mut(0..position as usize * c.attention_kv_dim() as usize),
                    0,
                    position,
                    c.num_kv_heads,
                    c.head_dim,
                    &c,
                    1,
                    rope,
                    from,
                    to,
                )
                .map_err(error)?;
            }
            if blocks != 0 && c.compress_ratio != 0 {
                rerotate(
                    &self.stream,
                    cache.block_k.slice_mut(0..blocks as usize * c.indexer_head_dim as usize),
                    0,
                    blocks,
                    1,
                    c.indexer_head_dim,
                    &c,
                    c.compress_ratio,
                    rope,
                    from,
                    to,
                )
                .map_err(error)?;
            }
        }
        if let Some(mtp) = &mut session.mtp {
            if mtp.position != 0 {
                rerotate(
                    &self.stream,
                    mtp.attention
                        .k_cache
                        .slice_mut(0..mtp.position as usize * c.attention_kv_dim() as usize),
                    0,
                    mtp.position,
                    c.num_kv_heads,
                    c.head_dim,
                    &c,
                    1,
                    rope,
                    from,
                    to,
                )
                .map_err(error)?;
            }
            if mtp.blocks != 0 && c.compress_ratio != 0 {
                rerotate(
                    &self.stream,
                    mtp.attention
                        .block_k
                        .slice_mut(0..mtp.blocks as usize * c.indexer_head_dim as usize),
                    0,
                    mtp.blocks,
                    1,
                    c.indexer_head_dim,
                    &c,
                    c.compress_ratio,
                    rope,
                    from,
                    to,
                )
                .map_err(error)?;
            }
        }
        self.stream.synchronize().map_err(|e| format!("dynamic YaRN re-rotation failed: {e}"))?;
        // Captured graphs carry the old constants by value.
        session.graphs = gufo_hip::GraphCache::new();
        session.yarn_factor = factor;
        session.yarn_rope = to;
        self.core.use_yarn(session);
        Ok(())
    }

    /// Whether a snapshot's keys rotated with `factor` fit this model: the
    /// native rotation, or with dynamic YaRN a factor up to the configured
    /// one.
    pub fn check_yarn_factor(&self, factor: f32) -> Result<(), String> {
        let valid = if self.core.dynamic_yarn {
            factor.is_finite() && factor >= 1.0 && factor <= self.core.yarn_max.factor
        } else {
            factor == 1.0
        };
        if valid {
            Ok(())
        } else {
            Err("session snapshot YaRN factor does not fit this model".into())
        }
    }

    /// After a restore: the session's keys are rotated with `factor`
    /// (`AdoptYarnFactor`, checked by [`check_yarn_factor`](Self::check_yarn_factor)).
    pub fn adopt_yarn_factor(&mut self, session: &mut Session, factor: f32) {
        if !self.core.dynamic_yarn {
            return;
        }
        if factor != session.yarn_factor {
            session.graphs = gufo_hip::GraphCache::new();
        }
        session.yarn_factor = factor;
        session.yarn_rope = self.yarn_rope_for(factor);
        self.core.use_yarn(session);
    }

    /// Writes `count` key rows of the session from `first` as the native
    /// rotation would have written them (`CopyNativeKeys`), for a session
    /// whose factor is not 1: `rows` holds the cache from row 0 (`pooled`:
    /// the indexer block layout), `destination` only the requested rows.
    #[allow(clippy::too_many_arguments)]
    pub fn copy_native_keys(
        &self,
        session: &Session,
        rows: gufo_hip::DeviceSlice<'_, gufo_hip::F16>,
        first: u32,
        count: u32,
        pooled: bool,
        destination: gufo_hip::DeviceSliceMut<'_, gufo_hip::F16>,
        stream: &Stream,
    ) -> Result<(), String> {
        let c = self.config();
        let (heads, dim) =
            if pooled { (1, c.indexer_head_dim) } else { (c.num_kv_heads, c.head_dim) };
        let width = (heads * dim) as usize;
        let range = first as usize * width..(first + count) as usize * width;
        if range.end > rows.len() {
            return Err("native key rows are outside the cache".into());
        }
        let from = session.yarn_rope;
        let to = YarnRope::default();
        k::rerotate_keys(
            stream,
            rows.range(range),
            destination,
            first,
            count,
            heads,
            dim,
            c.rotary_dim,
            if pooled { c.compress_ratio } else { 1 },
            c.rope_theta,
            session.vision.rope(),
            from.enabled,
            from.low,
            from.high,
            from.inv_factor,
            from.mscale,
            to.enabled,
            to.low,
            to.high,
            to.inv_factor,
            to.mscale,
        )
        .map_err(|e| format!("native key copy failed: {e}"))
    }

    /// Returns the checkpoint slots above 0 (`ReleasePassCheckpointStorage`).
    pub(crate) fn release_pass_checkpoints(&mut self) {
        for slot in &mut self.core.checkpoints[1..] {
            *slot = None;
        }
    }

    /// The storage of checkpoint slot `slot`, after the pass that wrote it.
    pub(crate) fn checkpoint_storage(&self, slot: usize) -> Result<&CheckpointStorage, String> {
        self.core
            .checkpoints
            .get(slot)
            .and_then(Option::as_ref)
            .ok_or_else(|| "checkpoint storage is missing".into())
    }

    /// [`forward`](Self::forward) of a prefill chunk that also captures
    /// `checkpoints` (from [`PrefillCheckpoint::new`] on this session and
    /// chunk, ascending, at most [`MAX_PASS_CHECKPOINTS`], each in the slot
    /// of its index) on its way: their logits arrive with the chunk's, their
    /// mutable state stays in the executor until the next forward
    /// (`Forward` with `PrefillCheckpoint`s). A prefill may name the `next`
    /// chunk of the same prompt: once its own n-gram rows are in, it reads
    /// the next chunk's, so that read overlaps its layers; the rows are used
    /// only by a batch of exactly those tokens.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_checkpoint(
        &mut self,
        session: &mut Session,
        tokens: &[i32],
        n_logits: u32,
        logits: Option<&mut [f32]>,
        mode: ForwardMode,
        checkpoints: &mut [PrefillCheckpoint],
        next: &[i32],
    ) -> Result<(), String> {
        // A wide pass runs on the wide row set, whose pages stay mapped
        // until the pass (and the draft block's catch-up) is done.
        let wide = self.begin_wide(tokens.len())?;
        let result =
            self.forward_on_set(session, tokens, n_logits, logits, mode, checkpoints, next);
        if result.is_err() {
            self.settle_failed_pass();
        }
        if wide.is_some() {
            self.core.use_narrow();
        }
        result
    }

    /// Leaves the executor as a pass leaves it after the pass failed (Gufo
    /// #1596's `PinnedInputGuard`): the pass's n-gram read is waited for and
    /// its queued work drained, so neither runs on into the next request,
    /// and its deferred residual, MoE and Q8 state go, so the next pass does
    /// not consume them. The pass reported its error; what draining finds
    /// adds nothing to it.
    fn settle_failed_pass(&mut self) {
        if self.core.ple_pending {
            let _ = self.core.pass(&self.stream, 0).wait_ple();
        }
        let _ = self.stream.synchronize();
        self.core.reset_route();
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_on_set(
        &mut self,
        session: &mut Session,
        tokens: &[i32],
        n_logits: u32,
        logits: Option<&mut [f32]>,
        mode: ForwardMode,
        checkpoints: &mut [PrefillCheckpoint],
        next: &[i32],
    ) -> Result<(), String> {
        let plan = self.plan_forward(
            session,
            tokens,
            n_logits,
            logits.as_deref().map(<[f32]>::len),
            mode,
            checkpoints,
            next,
        )?;
        // The trunk layers and the target's output head apply the session's
        // adapter plan (`PassLora`, Gufo #1538, #2213); it stays lent through
        // the draft block's catch-up, which takes none of it.
        self.core.lora.lend(session.lora.take(), true);
        let result = self.forward_planned(session, &plan, tokens, logits, checkpoints);
        session.lora = self.core.lora.take();
        result
    }

    /// [`Executor::forward_on_set`] once planned, with the session's adapter
    /// plan lent to the core.
    fn forward_planned(
        &mut self,
        session: &mut Session,
        plan: &ForwardPlan,
        tokens: &[i32],
        logits: Option<&mut [f32]>,
        checkpoints: &mut [PrefillCheckpoint],
    ) -> Result<(), String> {
        let c = self.config().clone();
        let graph = plan.graph;
        let key = plan.key;
        let n = plan.body.n;
        // Tokens and control values go up before the work that reads them.
        self.core.route.prefill = plan.prefill;
        let result = self
            .core
            .upload_inputs(&self.stream, session, tokens, plan.body.start_pos, plan.chain)
            .and_then(|()| {
                // PLE first reads the disk rows at its layer: the layers before
                // it are queued (or replayed) before the wait.
                let first_layer = match c.ple_layer {
                    Some(layer) if graph && layer > 0 => layer,
                    _ => 0,
                };
                let body = Body {
                    n_logits: 0,
                    first_layer: 0,
                    end_layer: first_layer,
                    embeddings_ready: false,
                    ..plan.body
                };
                if first_layer > 0 {
                    self.run(session, key | (1 << 35), graph, |core, stream, session| {
                        core.body(stream, session, body)
                    })?;
                }
                // The wait comes right before the suffix's launch; a replay
                // validates after it, while the suffix runs.
                let embeddings_ready = graph && c.ple_layer.is_some();
                let body = Body { first_layer, embeddings_ready, ..plan.body };
                self.run_with(
                    session,
                    key,
                    graph,
                    |core, stream, session| core.body(stream, session, body),
                    |core, stream| {
                        if embeddings_ready {
                            let mut pass = core.pass(stream, 0);
                            pass.wait_ple()?;
                            pass.upload_ple(n)?;
                        }
                        Ok(())
                    },
                )
            });
        self.core.route.prefill = false;
        // Only this forward's PLE layer may start the named successor's read.
        self.core.prefetch.next = None;
        result.map_err(|e| e.to_string())?;
        // The next decode step starts with the first layer (`step_prefetch_`).
        if graph && !plan.body.speculative && n == 1 {
            self.prefetch_step();
        }
        self.finish_forward(session, plan, tokens, logits, checkpoints)
    }

    /// Checks a forward's arguments and prepares the session and the n-gram
    /// rows for it; what the body and the end of the forward then need.
    #[allow(clippy::too_many_arguments)]
    fn plan_forward(
        &mut self,
        session: &mut Session,
        tokens: &[i32],
        n_logits: u32,
        logits_len: Option<usize>,
        mode: ForwardMode,
        checkpoints: &[PrefillCheckpoint],
        next: &[i32],
    ) -> Result<ForwardPlan, String> {
        let speculative = mode == ForwardMode::Verify;
        self.core.selected = None;
        let c = self.config().clone();
        let n = tokens.len() as u32;
        if n == 0 || n > self.pass_rows() || (speculative && n > self.core.options.max_verify) {
            return Err("token batch is empty or exceeds the batch limit".into());
        }
        if n_logits > n || n_logits > self.core.options.max_logit_rows {
            return Err("requested logit rows exceed the batch or limit".into());
        }
        if session.owner != self.id || session.position + n > session.max_context {
            return Err("session context is full".into());
        }
        let mtp_end = match &session.mtp {
            Some(mtp) if session.mtp_enabled => mtp.position + n,
            _ => 0,
        };
        session.ensure_kv(session.position + n, mtp_end)?;
        if tokens.iter().any(|&t| t < 0 || t as u32 >= c.vocab_size) {
            return Err("token out of range".into());
        }
        if logits_len.is_some_and(|len| len < (n_logits * c.vocab_size) as usize) {
            return Err("logit buffer is too short".into());
        }
        if session.check_cancelled() {
            return Err("generation cancelled".into());
        }
        if checkpoints.len() > MAX_PASS_CHECKPOINTS
            || checkpoints.iter().enumerate().any(|(i, checkpoint)| {
                mode != ForwardMode::Prefill
                    || checkpoint.slot != i
                    || checkpoint.tokens > n
                    || (i != 0 && checkpoint.tokens <= checkpoints[i - 1].tokens)
                    || checkpoint.frontier.position != session.position + checkpoint.tokens
            })
        {
            return Err("prefill checkpoint does not match this pass".into());
        }
        if self.core.checkpoints[..checkpoints.len()].iter().any(Option::is_none) {
            return Err("prefill checkpoint arena is not reserved".into());
        }
        session.prepare_vision(n)?;
        let start_pos = session.position;
        let prefill = mode == ForwardMode::Prefill;
        if session.mtp_enabled
            && prefill
            && session.mtp.as_ref().is_some_and(|m| m.position != start_pos)
        {
            return Err("MTP must consume the preceding frontier before prefill".into());
        }
        if speculative {
            session.ensure_rollback(&self.stream, &c, n - 1, self.core.options.max_verify)?;
        }
        // Snapshots borrowing rows this pass writes copy them out first.
        let mtp_position = session.mtp.as_ref().map_or(0, |m| m.position);
        session.preserve(start_pos, mtp_position)?;
        // Pages of the rows this pass writes that a checkpoint or another
        // session shares become the session's own (Gufo #1308's
        // `BeforeWrite`; after the snapshots' copies, which read the shared
        // pages, as in the batch and predictor paths).
        let end = start_pos + n;
        session.unshare_kv(
            false,
            start_pos,
            end,
            start_pos,
            session.blocks,
            end / c.compress_ratio,
            session.blocks,
        )?;
        session.mutation_epoch += 1;
        session.spec_base = start_pos;
        session.spec_tokens = if speculative { n } else { 0 };
        if c.ple_layer.is_some() {
            if self.core.ngram.is_none() {
                return Err("n-gram table is not open".into());
            }
            self.core.ple_fetch(&self.stream, session, tokens, speculative)?;
            if prefill && !next.is_empty() && next.len() <= self.core.options.max_batch as usize {
                let mut after = session.ngram;
                let mut rows = vec![0; next.len() * c.ple_heads as usize];
                hash_ngram_rows(&c, &mut after, next, &mut rows);
                self.core.prefetch.next = Some(NextChunk {
                    before: session.ngram,
                    after,
                    tokens: next.to_vec(),
                    rows,
                    counters: Arc::clone(&session.ngram_counters),
                });
            }
        }
        // A decode pass leaves its recurrent state as update rows for the
        // next one and stores it only when the chain is full (Gufo #1459);
        // every other pass reads the state as it is, so it applies the chain
        // first (`MaterializeGdn`).
        let chain = !prefill && checkpoints.is_empty() && n <= VEC_BATCH && self.core.chains_gdn;
        let chain = if chain {
            session.ensure_gdn_ring(&self.stream, &c)?;
            Some(session.chain.begin(n))
        } else {
            session.materialize_gdn(&self.stream, &c)?;
            None
        };
        // Sparse selection only matters once a query sees more than the
        // token budget; every layer shares one ratio.
        let sparse = start_pos + n > c.indexer_top_k;
        let complete = (start_pos + n) / c.compress_ratio;
        // Every pass pools the blocks it completes, before the budget too,
        // so the raw ring never holds more than one incomplete block between
        // passes (Gufo #2151).
        let pool_grid = complete.saturating_sub(session.blocks);
        // Decode-sized batches replay as graphs, whose grid covers the
        // blocks n rows can complete; a wider pool takes the eager grid.
        let graph_pool_grid = n / c.compress_ratio + 1;
        // A target under a request adapter plan runs eagerly (Gufo #1538),
        // unless the plan only steers and its terms fold into the combines:
        // those graphs carry their own key bit and bake the plan's terms
        // (Gufo #2070).
        let fused_steer = session
            .lora
            .as_ref()
            .is_some_and(|plan| crate::lora::fuses_steering(plan) && plan.steering_only());
        let graph = (session.lora.is_none() || fused_steer)
            && !prefill
            && n <= VEC_BATCH
            && pool_grid <= graph_pool_grid;
        if fused_steer
            && let Some(identity) = session
                .lora
                .as_ref()
                .map(gufo_lora::device::DeviceLoraPlan::steering_graph_identity)
            && session.steer_graph_identity != identity
        {
            session.graphs.retain(|key| key & (1 << STEER_KEY_BIT) == 0);
            session.steer_graph_identity = identity;
        }
        let download = logits_len.is_some();
        // A session's first image creates its mRoPE table, which the
        // attention launches then read: graphs from before it do not apply.
        // A chained pass's launches take the session's rollback rows.
        let chain_rows = if chain.is_some() { session.rollback.len() as u64 } else { 0 };
        let key = u64::from(n)
            | (u64::from(n_logits) << 16)
            | (u64::from(speculative) << 32)
            | (u64::from(sparse) << 33)
            | (u64::from(download) << 34)
            | (u64::from(session.vision.rope().is_some()) << ROPE_KEY_BIT)
            | (u64::from(chain.is_some()) << CHAIN_KEY_BIT)
            | (u64::from(fused_steer) << STEER_KEY_BIT)
            | (chain_rows << CHAIN_ROWS_KEY_SHIFT);
        Ok(ForwardPlan {
            body: Body {
                n,
                n_logits,
                speculative,
                sparse,
                start_pos,
                pool_grid: if graph { graph_pool_grid } else { pool_grid },
                first_layer: 0,
                end_layer: c.num_layers,
                embeddings_ready: false,
                checkpoints: PassRows::new(checkpoints),
                chain: chain.is_some(),
            },
            prefill,
            graph,
            key,
            complete,
            chain,
        })
    }

    /// The end of a forward whose body ran: logits, the session's position
    /// and the draft block's catch-up after a prefill.
    fn finish_forward(
        &mut self,
        session: &mut Session,
        plan: &ForwardPlan,
        tokens: &[i32],
        logits: Option<&mut [f32]>,
        checkpoints: &mut [PrefillCheckpoint],
    ) -> Result<(), String> {
        let c = self.config().clone();
        let (n, n_logits) = (plan.body.n, plan.body.n_logits);
        // The pass ran: a chained one's rows follow the chain (a flush
        // stored it first).
        match plan.chain {
            Some(words) => session.chain.end(words, n, plan.body.speculative),
            None => session.chain.stored(),
        }
        // An adapted pass fails whole when any of its logit rows is not
        // finite (`ReadLoraStatus`), a checkpoint's included.
        let adapted = self.core.lora.plan.is_some();
        if adapted && n_logits > 0 {
            let vocab = c.vocab_size;
            let Core { s, lora, .. } = &mut self.core;
            let rows = s.logits.slice(0..(n_logits * vocab) as usize);
            if lora.nonfinite_rows(&self.stream, rows, n_logits, vocab)?.contains(&true) {
                return Err(crate::lora::NONFINITE_LOGITS.into());
            }
        }
        for checkpoint in checkpoints {
            let storage = self
                .core
                .checkpoints
                .get(checkpoint.slot)
                .and_then(Option::as_ref)
                .ok_or("checkpoint storage is missing")?;
            self.stream
                .download(storage.logits(), &mut checkpoint.logits)
                .map_err(|e| format!("checkpoint logits: {e}"))?;
            if adapted && checkpoint.logits.iter().any(|v| !v.is_finite()) {
                return Err(crate::lora::NONFINITE_LOGITS.into());
            }
        }
        if let Some(logits) = logits {
            if logits.len() < (n_logits * c.vocab_size) as usize {
                return Err("logit buffer is too short".into());
            }
            let count = (n_logits * c.vocab_size) as usize;
            let Core { s, host, .. } = &mut self.core;
            download_logits(&self.stream, s.logits.slice(0..count), host, logits)
                .map_err(|e| format!("logits download: {e}"))?;
        } else {
            self.stream.synchronize().map_err(|e| format!("forward: {e}"))?;
        }
        session.position += n;
        session.blocks = plan.complete;
        if session.mtp_enabled && plan.prefill && n > 1 {
            // Every successor but the last is known: the draft block catches
            // up while the trunk residual is still in scratch. Prefill needs
            // only the draft K/V; the next draft starts from a known row.
            self.mtp_forward_from(
                session,
                &tokens[1..],
                0,
                MtpOutput { kv_only: true, ..MtpOutput::default() },
                HiddenSource::Trunk,
            )?;
        }
        Ok(())
    }

    /// Starts a prefill pass that stops between `groups` layer groups of
    /// about equal depth (`SetPrefillYield`, `LayerHookBoundaries`): its
    /// layers then run with [`run_layered`](Self::run_layered), and
    /// [`finish_layered`](Self::finish_layered) ends it like
    /// [`forward_checkpoint`](Self::forward_checkpoint) with the same
    /// arguments. Every layer keeps the arithmetic of the unsplit pass.
    #[allow(clippy::too_many_arguments)]
    pub fn begin_layered(
        &mut self,
        session: &mut Session,
        tokens: &[i32],
        n_logits: u32,
        checkpoints: &[PrefillCheckpoint],
        next: &[i32],
        groups: usize,
    ) -> Result<LayeredPass, String> {
        // A wide pass keeps the wide set until its first stop.
        let wide = self.begin_wide(tokens.len())?;
        let plan = match self.plan_forward(
            session,
            tokens,
            n_logits,
            None,
            ForwardMode::Prefill,
            checkpoints,
            next,
        ) {
            Ok(plan) => plan,
            Err(e) => {
                self.settle_failed_pass();
                if wide.is_some() {
                    self.core.use_narrow();
                }
                return Err(e);
            }
        };
        let stops = layer_stops(self.config(), groups);
        // A pass whose n-gram rows were not prefetched (a prompt's first)
        // waits for the table read at the PLE layer: it stops right after it
        // as well.
        let ple_stop =
            (groups > 1 && self.core.ple_cold).then_some(self.config().ple_layer).flatten();
        let pass = LayeredPass {
            plan,
            tokens: tokens.to_vec(),
            stops,
            ple_stop,
            next_layer: 0,
            normed: false,
            parked: None,
            wide,
        };
        self.core.route.prefill = true;
        let started = self
            .core
            .upload_inputs(&self.stream, session, tokens, pass.plan.body.start_pos, pass.plan.chain)
            .and_then(|()| self.core.body_start(&self.stream, session, pass.plan.body));
        self.core.route.prefill = false;
        if let Err(e) = started {
            self.core.prefetch.next = None;
            self.settle_failed_pass();
            if pass.wide.is_some() {
                self.core.use_narrow();
            }
            return Err(e.to_string());
        }
        Ok(pass)
    }

    /// Runs the layers of `pass` up to its next stop (`Ok(false)`: it waits
    /// there with its rows parked, and other sessions may run meanwhile) or
    /// to its end (`Ok(true)`: [`finish_layered`](Self::finish_layered)
    /// follows).
    pub fn run_layered(
        &mut self,
        session: &mut Session,
        pass: &mut LayeredPass,
    ) -> Result<bool, String> {
        // A wide pass runs its layers on the wide set; its rows there are as
        // the last group left them.
        if let Some(wide) = &pass.wide {
            self.core.use_wide(wide.set);
        }
        // Each group applies the session's adapter plan (`PassLora`).
        self.core.lora.lend(session.lora.take(), true);
        let result = self.run_layers(session, pass);
        session.lora = self.core.lora.take();
        if !matches!(result, Ok(false)) {
            self.core.route.prefill = false;
            self.core.prefetch.next = None;
            self.core.prefetch.defer_start = false;
            self.core.prefetch.start_deferred = false;
        }
        if result.is_err() {
            self.settle_failed_pass();
        }
        // Stopped or failed, the pass leaves the scratch on the narrow set;
        // at its end the set stays for finish_layered.
        if pass.wide.is_some() && !matches!(result, Ok(true)) {
            self.core.use_narrow();
        }
        result.map_err(|e| e.to_string())
    }

    fn run_layers(&mut self, session: &mut Session, pass: &mut LayeredPass) -> Result<bool, Error> {
        let num_layers = self.config().num_layers;
        if pass.next_layer >= num_layers {
            return Err("the layered pass has ended".into());
        }
        if let Some(parked) = pass.parked.take() {
            self.unpark(parked)?;
        }
        // Sessions that ran between the groups used their own constants.
        self.core.use_yarn(session);
        self.core.route.prefill = true;
        // A decode between layer groups first finishes the table read in
        // flight, so a pass that stops starts the successor's read after its
        // first stop.
        self.core.prefetch.defer_start = !pass.stops.is_empty() || pass.ple_stop.is_some();
        let stop = pass
            .stops
            .iter()
            .copied()
            .chain(pass.ple_stop)
            .filter(|&layer| layer >= pass.next_layer && layer + 1 < num_layers)
            .min();
        let end = stop.map_or(num_layers, |layer| layer + 1);
        let body = pass.plan.body;
        let mut storage = self.core.take_checkpoints(body.checkpoints.count)?;
        let result = self
            .core
            .body_layers(
                &self.stream,
                session,
                body,
                pass.next_layer..end,
                &mut pass.normed,
                &mut storage,
                None,
            )
            .and_then(|()| {
                if end == num_layers {
                    self.core.body_finish(&self.stream, session, body, &mut storage)
                } else {
                    Ok(())
                }
            });
        self.core.put_checkpoints(storage);
        result?;
        pass.next_layer = end;
        if end == num_layers {
            return Ok(true);
        }
        pass.parked = Some(self.park()?);
        Ok(false)
    }

    /// Ends `pass` once [`run_layered`](Self::run_layered) ran its last
    /// layer: as [`forward_checkpoint`](Self::forward_checkpoint) ends.
    pub fn finish_layered(
        &mut self,
        session: &mut Session,
        pass: LayeredPass,
        logits: Option<&mut [f32]>,
        checkpoints: &mut [PrefillCheckpoint],
    ) -> Result<(), String> {
        let result = if pass.next_layer < self.config().num_layers {
            Err("the layered pass has not run its last layer".into())
        } else {
            self.core.lora.lend(session.lora.take(), true);
            let result =
                self.finish_forward(session, &pass.plan, &pass.tokens, logits, checkpoints);
            session.lora = self.core.lora.take();
            result
        };
        if result.is_err() {
            self.settle_failed_pass();
        }
        if pass.wide.is_some() {
            self.core.use_narrow();
        }
        result
    }

    /// Stops a pass between two layer groups (`RunLayerHook`): finishes its
    /// queued layers, copies the rows of the shared scratch it carries into
    /// the next layer that other sessions' decode steps may overwrite, and
    /// leaves the executor as a pass leaves it.
    fn park(&mut self) -> Result<Parked, Error> {
        // The host may read pinned buffers this pass still copies from (the
        // PLE rows), and the decodes rewrite them: finish the queued layers.
        self.stream.synchronize()?;
        let core = &mut self.core;
        let route = core.route;
        let spans = parked_spans(core, route.xn_half, route.res_deferred);
        let bytes: usize = spans.iter().map(|span| span.bytes).sum();
        let mut rows = match core.park_spare.take() {
            Some(rows) if rows.len() >= bytes => rows,
            _ => self.stream.alloc_persistent::<u8>(parked_capacity(core))?,
        };
        let mut at = 0;
        for span in &spans {
            self.stream.copy(span.view(&core.s)?, rows.slice_mut(at..at + span.bytes))?;
            at += span.bytes;
        }
        let parked = Parked {
            rows,
            xn_half: route.xn_half,
            deferred: route.res_deferred,
            dispatch: core.dispatch(),
            selected: core.selected,
            prefetch_next: core.prefetch.next.take(),
            start_deferred: std::mem::take(&mut core.prefetch.start_deferred),
        };
        // A pass ends with no deferred work: hand the decodes that state.
        core.reset_route();
        core.route.prefill = false;
        core.prefetch.defer_start = false;
        core.selected = None;
        Ok(parked)
    }

    /// Resumes a pass [`park`](Self::park) stopped: its rows and dispatch
    /// state back, then the successor's read it deferred.
    fn unpark(&mut self, parked: Parked) -> Result<(), Error> {
        let core = &mut self.core;
        let spans = parked_spans(core, parked.xn_half, parked.deferred);
        let mut at = 0;
        for span in &spans {
            let source = parked.rows.slice(at..at + span.bytes);
            self.stream.copy(source, span.view_mut(&mut core.s)?)?;
            at += span.bytes;
        }
        core.set_dispatch(parked.dispatch);
        // The decodes rewrote the staging buffers.
        core.stage.q8_src = [None; 2];
        core.stage.q8t_src = None;
        core.stage.half_src = None;
        core.selected = parked.selected;
        core.prefetch.next = parked.prefetch_next;
        core.park_spare = Some(parked.rows);
        if parked.start_deferred
            && let Some(ngram) = core.ngram.clone()
        {
            core.prefetch.start(&ngram);
        }
        Ok(())
    }

    /// Runs `body` eagerly, or as the session's graph for `key` (`Run`).
    pub(crate) fn run(
        &mut self,
        session: &mut Session,
        key: u64,
        graph: bool,
        body: impl FnMut(&mut Core, &Stream, &mut Session) -> Result<(), Error>,
    ) -> Result<(), Error> {
        self.run_graph(session, key, graph, false, body, |_, _| Ok(()))
    }

    /// [`run`](Self::run) of a forward's target pass, with `before_launch`
    /// ahead of the body's work. A capture enqueues the pass first and
    /// records its launches while the device executes it, as `Run` does for
    /// a warmed target shape ([`gufo_hip::GraphCache::run_overlapped`]).
    pub(crate) fn run_with(
        &mut self,
        session: &mut Session,
        key: u64,
        graph: bool,
        body: impl FnMut(&mut Core, &Stream, &mut Session) -> Result<(), Error>,
        before_launch: impl FnOnce(&mut Core, &Stream) -> Result<(), Error>,
    ) -> Result<(), Error> {
        self.run_graph(session, key, graph, true, body, before_launch)
    }

    fn run_graph(
        &mut self,
        session: &mut Session,
        key: u64,
        graph: bool,
        overlapped: bool,
        mut body: impl FnMut(&mut Core, &Stream, &mut Session) -> Result<(), Error>,
        before_launch: impl FnOnce(&mut Core, &Stream) -> Result<(), Error>,
    ) -> Result<(), Error> {
        if !graph {
            before_launch(&mut self.core, &self.stream)?;
            return body(&mut self.core, &self.stream, session);
        }
        let message = RefCell::new(None);
        let to_launch = |e: Error| match e {
            Error::Launch(error, _) => error,
            Error::Other(text) => {
                *message.borrow_mut() = Some(text);
                LaunchError::InvalidArgument { param: "forward", reason: "the forward failed" }
            }
        };
        let mut graphs = std::mem::take(&mut session.graphs);
        let stream = &self.stream;
        let mut context = (&mut self.core, &mut *session);
        let body = |(core, session): &mut (&mut Core, &mut Session), stream: &Stream| {
            body(core, stream, session).map_err(to_launch)
        };
        let before_launch = |(core, _): &mut (&mut Core, &mut Session)| {
            before_launch(core, stream).map_err(to_launch)
        };
        let result = if overlapped {
            // The producer readiness and the alternating scratch the pass
            // leaves are what the recorded launches start from (`Run`'s
            // dispatch tuple).
            graphs.run_overlapped(
                stream,
                key,
                &mut context,
                body,
                before_launch,
                |(core, _)| core.dispatch(),
                |(core, _), dispatch| core.set_dispatch(dispatch),
            )
        } else {
            graphs.run_with(stream, key, &mut context, body, before_launch)
        };
        session.graphs = graphs;
        result.map(|_| ()).map_err(|e| match message.into_inner() {
            Some(text) => Error::Other(text),
            None => Error::Launch(e, "graph"),
        })
    }

    /// Keeps the first `keep` (1..=n) tokens of the last speculative batch
    /// and copies the kept frontier's logits into `logits` when given
    /// (`Rollback`).
    pub fn rollback(
        &mut self,
        session: &mut Session,
        keep: u32,
        logits: Option<&mut [f32]>,
    ) -> Result<(), String> {
        self.rollback_state(session, keep)?;
        self.rollback_logits(keep, logits)
    }

    /// [`Executor::rollback`] between [`Executor::begin_deferred_rows`] and
    /// [`Executor::flush_deferred_rows`]: the frontier row comes down with
    /// the flush, and without `logits` nothing waits (`Rollback` while
    /// deferring, Gufo #2018). Outside that window, or with every deferred
    /// row taken, as [`Executor::rollback`], returning `None`.
    pub fn rollback_deferred(
        &mut self,
        session: &mut Session,
        keep: u32,
        logits: Option<&mut [f32]>,
    ) -> Result<Option<crate::batch::DeferredRow>, String> {
        self.rollback_state(session, keep)?;
        if !self.core.deferred.active() {
            return self.rollback_logits(keep, logits).map(|()| None);
        }
        let Some(logits) = logits else {
            return Ok(None);
        };
        let vocab = self.config().vocab_size as usize;
        let at = (keep - 1) as usize * vocab;
        let Core { s, selected, batch_logits, deferred, .. } = &mut self.core;
        let rows =
            verification_logits(*selected, batch_logits, &s.logits, vocab as u32, at + vocab);
        match deferred.stage(&self.stream, rows.range(at..at + vocab))? {
            Some(row) => Ok(Some(row)),
            None => self.rollback_logits(keep, Some(logits)).map(|()| None),
        }
    }

    /// [`Executor::rollback`]'s state: the session keeps `keep` tokens.
    fn rollback_state(&mut self, session: &mut Session, keep: u32) -> Result<(), String> {
        let c = self.config().clone();
        let n = session.spec_tokens;
        if n == 0 || keep == 0 || keep > n {
            return Err("rollback outside the pending speculative batch".into());
        }
        // A chained verification drops its rejected rows from the chain and
        // leaves the kept history to the next pass (Gufo #1459); one that
        // stored its state restores it from the rollback rows below.
        let chained = session.chain.rollback(n, keep)?;
        session.spec_tokens = 0;
        if keep < n {
            // The rows past the kept prefix are written again later: pages
            // of them a checkpoint shares become the session's own (Gufo
            // #1308's `BeforeWrite`).
            let end = session.spec_base + keep;
            let first_block = session.blocks.min(end / c.compress_ratio);
            session.unshare_kv(
                false,
                end,
                session.position,
                end,
                first_block,
                session.blocks,
                first_block,
            )?;
            // A wide verification ran consecutive segments: the rollback
            // ends in the one that holds the last kept row, and keeping that
            // one whole restores the state the next one started from.
            let segment = ((keep - 1) / SEGMENT_ROWS) as usize;
            let first = segment as u32 * SEGMENT_ROWS;
            let local = keep - first;
            let whole = local == SEGMENT_ROWS.min(n - first);
            let copies = &self.core.copies;
            let wide = &copies.segments;
            if (whole || segment != 0)
                && (chained || session.copy_pass != copies.passes || wide.len() < wide_segments(n))
            {
                return Err("rollback outside the wide verification".into());
            }
            let Session { linear, rollback, ple_history, .. } = session;
            if whole {
                let start = &wide[segment].start;
                for (il, layer) in linear.iter_mut().enumerate() {
                    if let Some(layer) = layer {
                        start.restore_linear(&self.stream, il, layer)?;
                    }
                }
                if let Some(history) = ple_history {
                    start.restore_ple(&self.stream, history)?;
                }
            } else {
                let rows = match segment.checked_sub(1) {
                    Some(later) => &wide[later].rows[..],
                    None => &rollback[..],
                };
                if !chained {
                    restore_recurrent(&self.stream, linear, rows, local, &c)?;
                }
                if let Some(history) = ple_history {
                    let row = rows.get(local as usize - 1).ok_or("missing rollback rows")?;
                    row.restore_ple(&self.stream, history)?;
                }
            }
            if session.ple_history.is_some() {
                session.ngram = session.ngram_snapshots[keep as usize - 1];
            }
            session.position = session.spec_base + keep;
            // Pooled block keys past the kept prefix are stale; they are
            // rebuilt from the raw keys when needed.
            session.blocks = session.blocks.min(session.position / c.compress_ratio);
        }
        Ok(())
    }

    /// [`Executor::rollback`]'s frontier row into `logits`, or without it a
    /// wait for the rollback's copies.
    fn rollback_logits(&mut self, keep: u32, logits: Option<&mut [f32]>) -> Result<(), String> {
        let vocab = self.config().vocab_size as usize;
        match logits {
            Some(logits) => {
                let at = (keep - 1) as usize * vocab;
                let Core { s, host, selected, batch_logits, .. } = &mut self.core;
                let rows = verification_logits(
                    *selected,
                    batch_logits,
                    &s.logits,
                    vocab as u32,
                    at + vocab,
                );
                download_logits(&self.stream, rows.range(at..at + vocab), host, logits)
                    .map_err(|e| format!("frontier download: {e}"))
            }
            None => self.stream.synchronize().map_err(|e| format!("rollback: {e}")),
        }
    }

    /// Applies the session's chained recurrent state on the executor's
    /// stream ([`Session::materialize_gdn`], `MaterializeGdn`).
    pub(crate) fn materialize_gdn(&self, session: &mut Session) -> Result<(), String> {
        if session.owner != self.id {
            return Err("session belongs to another executor".into());
        }
        session.materialize_gdn(&self.stream, self.config())
    }

    /// Allocates rollback rows for batches of up to `depth + 1` tokens.
    pub fn ensure_rollback(&self, session: &mut Session, depth: u32) -> Result<(), String> {
        let limit = self.core.options.max_verify.min(ROLLBACK_ROWS + 1);
        session.ensure_rollback(&self.stream, self.config(), depth, limit)
    }
}

/// Restores every linear layer to its state and convolution history after
/// the first `keep` rows of the segment whose rollback rows are `rollback`:
/// in one launch when that takes them (Gufo #1433), otherwise layer by
/// layer, with each layer's arithmetic either way.
fn restore_recurrent(
    stream: &Stream,
    linear: &mut [Option<LinearState>],
    rollback: &[RollbackRow],
    keep: u32,
    c: &Config,
) -> Result<(), String> {
    let conv_len = (c.ssm_conv_kernel as usize - 1) * c.ssm_conv_channels() as usize;
    let state_len = c.ssm_num_v_heads as usize * (c.ssm_head_dim as usize).pow(2);
    let rest_len = gdn_rollback_row_floats(1, c);
    let lens = (conv_len, state_len, rest_len);
    if restore_linear_layers(stream, linear, rollback, keep, c, lens).map_err(|e| e.to_string())? {
        return Ok(());
    }
    let slot = (keep - 1) as usize;
    for (il, layer) in linear.iter_mut().enumerate() {
        let Some(layer) = layer else { continue };
        let (first, rest) = rollback.split_first().ok_or("missing rollback rows")?;
        let (_, state_first) = first.layers[il].ok_or("rollback row of a linear layer")?;
        let rest: Vec<_> = rest[..slot]
            .iter()
            .map(|row| {
                let (_, state_at) = row.layers[il].expect("rollback row of a linear layer");
                row.buffer.slice(state_at..state_at + rest_len)
            })
            .collect();
        crate::routes::launched(
            k::restore_gdn_state(
                stream,
                layer.state.as_mut_slice(),
                first.buffer.slice(state_first..state_first + state_len),
                &rest,
                rest.len() as u32,
                keep,
                c.ssm_num_k_heads,
                c.ssm_num_v_heads,
            ),
            "state rollback failed",
        )
        .map_err(|e| e.to_string())?;
        let row = &rollback[slot];
        let (conv_at, _) = row.layers[il].ok_or("rollback row of a linear layer")?;
        stream
            .copy(row.buffer.slice(conv_at..conv_at + conv_len), layer.conv_state.as_mut_slice())
            .map_err(|e| format!("conv rollback: {e}"))?;
    }
    Ok(())
}

/// [`restore_recurrent`] in one launch (`RestoreGdnLayers`). False, with
/// nothing queued, when that launch does not take the layers (too many,
/// misaligned rows). `lens`: the history, full state and update row floats
/// of a layer.
fn restore_linear_layers(
    stream: &Stream,
    linear: &mut [Option<LinearState>],
    rollback: &[RollbackRow],
    keep: u32,
    c: &Config,
    (conv_len, state_len, rest_len): (usize, usize, usize),
) -> Result<bool, Error> {
    let Ok(conv_elems) = u32::try_from(conv_len) else {
        return Ok(false);
    };
    let slot = (keep - 1) as usize;
    let (mut states, mut convs, mut sources) = (Vec::new(), Vec::new(), Vec::new());
    let mut rows: [Vec<Option<gufo_hip::DeviceSlice<'_, f32>>>; ROLLBACK_ROWS as usize] =
        Default::default();
    for (il, layer) in linear.iter_mut().enumerate() {
        let Some(layer) = layer else { continue };
        for (r, list) in rows.iter_mut().enumerate() {
            let row = rollback.get(r).filter(|_| r < keep as usize);
            list.push(match row {
                Some(row) => {
                    let (_, state_at) = row.layers[il].ok_or("rollback row of a linear layer")?;
                    let len = if r == 0 { state_len } else { rest_len };
                    Some(row.buffer.slice(state_at..state_at + len))
                }
                None => None,
            });
        }
        let row = rollback.get(slot).ok_or("missing rollback rows")?;
        let (conv_at, _) = row.layers[il].ok_or("rollback row of a linear layer")?;
        sources.push(row.buffer.slice(conv_at..conv_at + conv_len));
        states.push(layer.state.as_mut_slice());
        convs.push(layer.conv_state.as_mut_slice());
    }
    let Some(first) = rows[0].iter().copied().collect::<Option<Vec<_>>>() else {
        return Err("missing rollback rows".into());
    };
    let [_, r1, r2, r3, r4, r5, r6] = &rows;
    let layers = states.len() as u32;
    let launched = k::restore_gdn_layers(
        stream,
        &mut states,
        &mut convs,
        &sources,
        &first,
        r1,
        r2,
        r3,
        r4,
        r5,
        r6,
        layers,
        keep,
        c.ssm_num_k_heads,
        c.ssm_num_v_heads,
        conv_elems,
    )
    .map_err(launch_error("state rollback"))?;
    Ok(launched == gufo_hip::Launch::Launched)
}

/// The state a pass leaves for the next launches: producer readiness and
/// which rows the staging buffers hold.
#[derive(Clone, Copy)]
pub(crate) struct Dispatch {
    route: Route,
    q8_slot: usize,
    q8_src: [Option<(usize, u32, u32)>; 2],
    q8t_src: Option<Q8tKey>,
    half_src: Option<(usize, u32, usize, bool)>,
}

impl Core {
    pub(crate) fn dispatch(&self) -> Dispatch {
        Dispatch {
            route: self.route,
            q8_slot: self.stage.q8_slot,
            q8_src: self.stage.q8_src,
            q8t_src: self.stage.q8t_src,
            half_src: self.stage.half_src,
        }
    }

    /// Dynamic YaRN: points the rope launches at the session's constants
    /// before its forward, so sessions at different factors never share
    /// them (`UseYarn`).
    pub(crate) fn use_yarn(&mut self, session: &Session) {
        if self.dynamic_yarn {
            self.yarn = session.yarn_rope;
        }
    }

    pub(crate) fn set_dispatch(&mut self, dispatch: Dispatch) {
        self.route = dispatch.route;
        self.stage.q8_slot = dispatch.q8_slot;
        self.stage.q8_src = dispatch.q8_src;
        self.stage.q8t_src = dispatch.q8t_src;
        self.stage.half_src = dispatch.half_src;
    }

    /// Hashes the batch's n-gram rows and starts reading them from disk, so
    /// the read overlaps the layers before the PLE layer (`PleFetch`).
    fn ple_fetch(
        &mut self,
        stream: &Stream,
        session: &mut Session,
        tokens: &[i32],
        speculative: bool,
    ) -> Result<(), String> {
        if self.ple_pending {
            self.pass(stream, 0).wait_ple().map_err(|e| e.to_string())?;
        }
        let ngram = Arc::clone(self.ngram.as_ref().ok_or("n-gram table is not open")?);
        let prefetch = &mut self.prefetch;
        // Rows a previous pass prefetched are ready by the PLE layer; any
        // others are read now, and that layer waits for them.
        self.ple_cold = true;
        if !speculative
            && (prefetch.pending || prefetch.ready)
            && session.ngram == prefetch.before
            && tokens == prefetch.tokens
        {
            // These are this batch's rows: the PLE layer collects them.
            session.ngram = prefetch.after;
            prefetch.claimed = true;
            self.ple_pending = true;
            self.ple_cold = false;
            return Ok(());
        }
        prefetch.finish(&ngram);
        let c = self.model.config.clone();
        let heads = c.ple_heads as usize;
        let rows = &mut self.host.ple_rows[..tokens.len() * heads];
        // Only proper prefixes need snapshots; the full batch keeps its
        // live state.
        if speculative {
            for (i, token) in tokens.iter().enumerate() {
                hash_ngram_rows(
                    &c,
                    &mut session.ngram,
                    std::slice::from_ref(token),
                    &mut rows[i * heads..(i + 1) * heads],
                );
                if i + 1 < tokens.len() {
                    session.ngram_snapshots[i] = session.ngram;
                }
            }
        } else {
            hash_ngram_rows(&c, &mut session.ngram, tokens, rows);
        }
        let owner =
            NgramGatherOwner { rows: rows.len(), counters: Arc::clone(&session.ngram_counters) };
        self.ple_pending = ngram.start_read(rows, std::slice::from_ref(&owner));
        if !self.ple_pending {
            return Err("n-gram table read could not start".into());
        }
        Ok(())
    }

    /// Uploads the tokens and the device control values of a forward, with
    /// a chained pass's chain words.
    fn upload_inputs(
        &mut self,
        stream: &Stream,
        session: &mut Session,
        tokens: &[i32],
        start_pos: u32,
        chain: Option<[u32; 4]>,
    ) -> Result<(), Error> {
        let n = tokens.len();
        let host = self.host.tokens.host_mut()?;
        for (slot, &t) in host.iter_mut().zip(tokens) {
            *slot = t as u32;
        }
        stream.upload_indices_async(&mut self.host.tokens, n, &mut self.s.tokens)?;
        session.control.set_position(stream, n as u32, start_pos)?;
        session.control.set_blocks(stream, session.blocks)?;
        if let Some(words) = chain {
            session.control.set_gdn_chain(stream, words)?;
        }
        Ok(())
    }

    /// Forgets which rows the staging buffers hold and what the previous
    /// projections left for the next, so every body (and its graph replay)
    /// starts from the same state.
    pub(crate) fn reset_route(&mut self) {
        self.use_scratch();
        self.stage.q8_slot = 0;
        self.stage.q8_src = [None; 2];
        self.route.xn_q8 = None;
        self.route.mixed_q8 = None;
        self.route.shexp_half_ready = false;
        self.route.inject_parts = 1;
        self.route.defer_residual = false;
        self.route.res_deferred = false;
        self.route.inject_fused = None;
        // A cancelled pass may have left one.
        self.route.pending_combine = None;
        self.route.steer = None;
        self.route.batch_mixer_rows = false;
    }

    /// Forgets which rows the staging buffers hold when another scratch
    /// view takes over; the inject layout of the last mixer stays
    /// (`UseScratch`).
    pub(crate) fn use_scratch(&mut self) {
        self.stage.q8t_src = None;
        self.stage.half_src = None;
        self.route.xn_half = false;
        self.route.moe_pending = false;
        self.route.moe_vec_pending = false;
    }

    /// Puts wide row set `set` into the scratch
    /// (`UseScratch(wide_sets_[set])`), another wide set there going back
    /// first; its pages must be held mapped while it is there.
    pub(crate) fn use_wide(&mut self, set: usize) {
        if self.wide.as_ref().is_some_and(|wide| wide.active.is_some_and(|active| active != set)) {
            self.use_narrow();
        }
        if let Some(wide) = self.wide.as_mut()
            && wide.active.is_none()
            && let Some(rows) = wide.idle.get_mut(set)
        {
            rows.swap(&mut self.s, &mut self.stage, &mut self.widths.scratch_rows);
            wide.active = Some(set);
            self.use_scratch();
        }
    }

    /// Puts the narrow row set back (`UseScratch(narrow_s_)`).
    pub(crate) fn use_narrow(&mut self) {
        if let Some(wide) = self.wide.as_mut()
            && let Some(set) = wide.active.take()
            && let Some(rows) = wide.idle.get_mut(set)
        {
            rows.swap(&mut self.s, &mut self.stage, &mut self.widths.scratch_rows);
            self.use_scratch();
        }
    }

    pub(crate) fn pass<'a>(&'a mut self, stream: &'a Stream, row: usize) -> Pass<'a> {
        Pass {
            ctx: Ctx {
                stream,
                side: &self.side,
                model: &self.model,
                ops: self.options.ops,
                blaslt: &mut self.blaslt,
                stage: &mut self.stage,
                route: &mut self.route,
                max_batch: self.options.max_batch,
                scratch_rows: self.widths.scratch_rows as u32,
                yarn: self.yarn,
                decode_overlap: self.decode_overlap,
                decode_prefetch: self.decode_prefetch,
                lora: &mut self.lora,
            },
            s: &mut self.s,
            host: &mut self.host,
            ngram: self.ngram.as_deref(),
            ple_pending: &mut self.ple_pending,
            prefetch: &mut self.prefetch,
            w: self.widths,
            row,
            inject_at: None,
            qg_at: None,
            mask_words: self.mask_words,
            wide_mixer: self.wide_mixer,
            checkpoints: Vec::new(),
            weights_ahead: None,
            mix_next: None,
            dflash: self.dflash.as_mut(),
            lora_layer: None,
        }
    }

    /// Moves the storage of a body's `count` checkpoint slots out of the
    /// executor while the body runs.
    fn take_checkpoints(&mut self, count: usize) -> Result<Vec<CheckpointStorage>, Error> {
        let mut taken = Vec::with_capacity(count);
        for slot in 0..count {
            match self.checkpoints[slot].take() {
                Some(storage) => taken.push(storage),
                None => {
                    self.put_checkpoints(taken);
                    return Err("checkpoint storage is missing".into());
                }
            }
        }
        Ok(taken)
    }

    /// Returns what [`take_checkpoints`](Self::take_checkpoints) took.
    fn put_checkpoints(&mut self, taken: Vec<CheckpointStorage>) {
        for (slot, storage) in taken.into_iter().enumerate() {
            self.checkpoints[slot] = Some(storage);
        }
    }

    /// One trunk batch (`ForwardBody`), control and token uploads excluded.
    pub(crate) fn body(
        &mut self,
        stream: &Stream,
        session: &mut Session,
        b: Body,
    ) -> Result<(), Error> {
        let mut storage = self.take_checkpoints(b.checkpoints.count)?;
        let result = self.body_with(stream, session, b, &mut storage);
        self.put_checkpoints(storage);
        result
    }

    fn body_with(
        &mut self,
        stream: &Stream,
        session: &mut Session,
        b: Body,
        storage: &mut [CheckpointStorage],
    ) -> Result<(), Error> {
        self.with_prefetch(stream, |core, ahead| {
            core.body_start(stream, session, b)?;
            let mut normed = false;
            core.body_layers(
                stream,
                session,
                b,
                b.first_layer..b.end_layer,
                &mut normed,
                storage,
                ahead,
            )?;
            if b.end_layer < core.model.config.num_layers {
                return Ok(());
            }
            core.body_finish(stream, session, b, storage)
        })
    }

    /// Runs `body` with the decode weight prefetch of `stream`
    /// ([`DecodePrefetch`]): every body ends with its prefetches joined, as
    /// `Run` joins them. The prefetch stream leaves the core meanwhile; a
    /// body nested in another reads nothing ahead.
    pub(crate) fn with_prefetch<T>(
        &mut self,
        stream: &Stream,
        body: impl FnOnce(&mut Self, Option<&dyn PrefetchWeights>) -> T,
    ) -> T {
        let side = self.prefetch_side.take();
        let ahead = side.as_ref().map(|side| DecodePrefetch::new(stream, side));
        let result = body(self, ahead.as_ref().map(|ahead| ahead as &dyn PrefetchWeights));
        drop(ahead);
        self.prefetch_side = side;
        result
    }

    /// The start of a body: the route restarts, and the first layer's body
    /// embeds its tokens.
    pub(crate) fn body_start(
        &mut self,
        stream: &Stream,
        session: &mut Session,
        b: Body,
    ) -> Result<(), Error> {
        self.use_yarn(session);
        let c = self.model.config.clone();
        let model = Arc::clone(&self.model);
        // Buffer choices restart with every body, so a replay validates
        // against its capture.
        self.reset_route();
        let n = b.n;
        if b.first_layer == 0 {
            let token_embd = &model.token_embd;
            k::embed_tokens(
                stream,
                token_embd.view(),
                self.s.tokens.slice(0..n as usize),
                at_mut(&mut self.s.res, 0),
                n,
                c.hidden_size,
                c.hc_count,
                token_embd.rows,
            )
            .map_err(launch_error("token embedding"))?;
            session
                .vision
                .inject(
                    stream,
                    at_mut(&mut self.s.res, 0),
                    b.start_pos,
                    n,
                    c.hidden_size,
                    c.hc_count,
                )
                .map_err(launch_error("image injection"))?;
        }
        Ok(())
    }

    /// Layers `layers` of a body. `normed`: the last combine normed the
    /// residual for the next layer's mixer. `ahead` takes the decode weight
    /// prefetches.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn body_layers(
        &mut self,
        stream: &Stream,
        session: &mut Session,
        b: Body,
        layers: std::ops::Range<u32>,
        normed: &mut bool,
        storage: &mut [CheckpointStorage],
        ahead: Option<&dyn PrefetchWeights>,
    ) -> Result<(), Error> {
        let n = b.n;
        // A prefill pass may keep its residual as BF16 between the combines
        // of a layer group (Gufo #1754), also a tail of a few rows (#1863);
        // it leaves the group as F32, and a failed group drops it with the
        // pass.
        let res16 = self.options.bf16_prefill_residual
            && self.s.res16.is_some()
            && self.route.prefill
            && self.wide_mixer;
        let result =
            self.body_layer_group(stream, session, b, layers, normed, storage, ahead, res16);
        self.route.res16_ok = false;
        if result.is_err() {
            self.route.res16_live = false;
            return result;
        }
        self.pass(stream, 0).ensure_res32(n)
    }

    /// The layers of [`body_layers`](Self::body_layers); `res16`: the
    /// group's combines may keep the residual as BF16.
    #[allow(clippy::too_many_arguments)]
    fn body_layer_group(
        &mut self,
        stream: &Stream,
        session: &mut Session,
        b: Body,
        layers: std::ops::Range<u32>,
        normed: &mut bool,
        storage: &mut [CheckpointStorage],
        ahead: Option<&dyn PrefetchWeights>,
        res16: bool,
    ) -> Result<(), Error> {
        let c = self.model.config.clone();
        let model = Arc::clone(&self.model);
        let n = b.n;
        let max_context = session.max_context;
        let index_capacity = session.index_capacity;
        // Without MTP the last layer serves only the head rows: its attention outputs the final query tile (every K/V
        // and indexer row is still written), and its FFN runs on the trailing
        // rows, at least 96 and aligned to 128 to keep the wide arithmetic.
        let prune_last = self.route.prefill && session.mtp.is_none();
        let hc_dim = c.hc_dim() as usize;
        for il in layers {
            let last = il + 1 == c.num_layers;
            if session.check_cancelled_in(stream) {
                return Err("generation cancelled".into());
            }
            let layer: &Layer = &model.layers[il as usize];
            let Session {
                linear,
                attention,
                ple_history,
                rollback,
                control,
                vision,
                gdn_ring,
                gdn_tables,
                ..
            } = session;
            let mut pass = self.pass(stream, 0);
            // The trunk layer's sites take the pass's adapter plan.
            pass.lora_layer = Some(il);
            // The last layer's row windows, the head and PLE read F32 rows.
            if last || c.is_ple_layer(il) {
                pass.ensure_res32(n)?;
            }
            pass.ctx.route.res16_ok = res16 && !last;
            pass.weights_ahead = ahead;
            pass.checkpoints = storage
                .iter_mut()
                .zip(b.checkpoints.tokens())
                .map(|(storage, &tokens)| Checkpoint { tokens, storage })
                .collect();
            if c.is_ple_layer(il) {
                let p = layer.ple.as_ref().ok_or("PLE layer without its weights")?;
                let history = ple_history.as_mut().ok_or("PLE layer without its history")?;
                pass.ple(p, history, rollback, n, b.speculative, b.embeddings_ready, false)?;
            }
            // Both stacked SSM projections of a wide linear layer read the
            // same F16 rows: the mixer then writes no F32 or Q8 copy. A layer
            // whose mixed read is a drafter feature keeps its F32 copy.
            let feature = pass.dflash.as_deref().is_some_and(|d| d.reads_mixed(il));
            let half_only = match &layer.block {
                Block::Linear(l) => {
                    pass.ctx.wide_projections(n)
                        && n <= pass.ctx.max_batch
                        && !feature
                        && l.ssm_in.as_ref().is_some_and(|ssm_in| {
                            pass.ctx.dense_f16_route(ssm_in, n)
                                && l.alpha_beta.format() == gufo_formats::GgmlType::F16
                                && l.alpha_beta.cols == ssm_in.cols
                        })
                        // Adapted input projections read the F32 rows.
                        && !pass.has_mixer_input_lora(true)
                }
                Block::Attention(_) => false,
            };
            // Idle blocks of a fused decode mixer load the head of the
            // projection after it (Gufo #1459, `mix_next_`).
            pass.mix_next = match &layer.block {
                Block::Linear(l) => l.ssm_in.as_ref(),
                Block::Attention(a) => a.qkv.as_ref(),
            };
            let mixed = pass.hc_mix(&layer.hc_attn, 0, *normed, true, n, half_only, false);
            pass.mix_next = None;
            mixed?;
            // The mixer settled the residual (a decode pass's last combine
            // runs in it): the drafter's features of this layer's input.
            let prompt = pass.ctx.route.prefill;
            pass.capture_dflash(il, n, prompt, b.checkpoints.tokens())?;
            match &layer.block {
                Block::Linear(l) => {
                    // A chained pass's launch reads the chain words, this
                    // layer's ring and its rollback table.
                    let pending = if b.chain {
                        let ordinal = linear[..il as usize].iter().flatten().count();
                        let ring_len = gdn_ring_floats(&c);
                        let ring = gdn_ring
                            .as_mut()
                            .ok_or("chained pass without its ring")?
                            .slice_mut(ordinal * ring_len..(ordinal + 1) * ring_len);
                        let at = ordinal * GDN_TABLE_STRIDE;
                        let table = gdn_tables
                            .as_mut()
                            .ok_or("chained pass without its rollback tables")?
                            .slice_mut(at..at + k::GDN_PENDING_TABLE_BYTES);
                        Some(GdnPending {
                            keep: control.gdn_keep(),
                            chain: control.gdn_chain(),
                            ring,
                            table,
                        })
                    } else {
                        None
                    };
                    let state = linear[il as usize].as_mut().ok_or("linear layer without state")?;
                    pass.linear(
                        l,
                        state,
                        rollback,
                        il as usize,
                        n,
                        b.speculative,
                        false,
                        true,
                        Some(&layer.hc_ffn.down),
                        pending,
                    )?;
                }
                Block::Attention(a) => {
                    let cache =
                        attention[il as usize].as_mut().ok_or("attention layer without caches")?;
                    let position = control.position(n).ok_or("position not uploaded")?;
                    let attention_control = AttentionControl {
                        position: position.view(),
                        first_block: control.blocks().view(),
                        start_pos: b.start_pos,
                        pool_grid: b.pool_grid,
                        max_context,
                        index_capacity,
                        sparse: b.sparse,
                        rope: vision.rope(),
                    };
                    let last_only =
                        prune_last && last && b.n_logits == 1 && b.checkpoints.is_empty();
                    pass.attention(
                        a,
                        cache,
                        &attention_control,
                        n,
                        last_only,
                        false,
                        true,
                        Some(&layer.hc_ffn.down),
                    )?;
                }
            }
            // Without the draft block, only requested head rows and each
            // checkpoint's frontier row consume the final layer's residual.
            let needed = 96.max(b.n_logits);
            let skipped =
                if prune_last && last && n > needed { (n - needed) / 128 * 128 } else { 0 };
            // The head mixer norms its rows itself: the last combine needs no
            // norm.
            let next_norm: Option<&DeviceTensor<f32>> = if last || c.is_ple_layer(il + 1) {
                None
            } else {
                Some(&model.layers[il as usize + 1].hc_attn.norm)
            };
            let next_mixer = next_norm.is_some().then(|| &model.layers[il as usize + 1].hc_attn);
            let next_inject = next_mixer.and_then(inject_weights);
            // Each row window's FFN combine reads the mixer write: give every
            // one the write's steering term (Gufo #2070).
            let mixer_steer = pass.ctx.route.steer;
            for (first, end) in finish_windows(n, skipped, &b.checkpoints) {
                pass.ctx.route.steer = mixer_steer;
                if skipped != 0 {
                    // Each window keeps the mixer's inject stride.
                    let inject_parts = pass.ctx.route.inject_parts as usize;
                    pass.row = first as usize;
                    pass.inject_at =
                        (first != 0).then(|| first as usize * c.hc_count as usize * inject_parts);
                    pass.ctx.stage.q8t_src = None;
                    pass.ctx.stage.half_src = None;
                }
                let rows = end - first;
                // When the FFN combine fuses the MoE epilogue, this combine
                // may leave its residual update to it; a pass that keeps its
                // outputs leaves none (`MoeDefersEpilogue`).
                let moe = &layer.moe;
                pass.ctx.route.defer_residual =
                    !pass.keeps_outputs() && pass.wmma_experts(moe, rows);
                // The wide FFN then reads the mix only through its F16 rows
                // (router, routed experts) and tiled Q8 rows (shared expert).
                // Shared gate and up updates read the F32 rows.
                let no_f32 = pass.ctx.route.prefill
                    && pass.ctx.route.defer_residual
                    && rows <= pass.ctx.max_batch
                    && moe.router.format() == gufo_formats::GgmlType::F16
                    && moe.shexp_gate.format() == gufo_formats::GgmlType::Q8_0
                    && moe.shexp_up.format() == gufo_formats::GgmlType::Q8_0
                    && !pass.shared_inputs().any();
                // Each combine also norms the residual for the mixer after it,
                // unless PLE rewrites the residual first.
                pass.combine(
                    Some(&layer.hc_ffn.norm),
                    Some(&layer.hc_ffn),
                    rows,
                    inject_weights(&layer.hc_ffn),
                    true,
                )?;
                pass.mix_next = Some(&layer.moe.router);
                let mixed = pass.hc_mix(
                    &layer.hc_ffn,
                    first as usize * hc_dim,
                    true,
                    true,
                    rows,
                    false,
                    no_f32,
                );
                pass.mix_next = None;
                mixed?;
                // A decode pass's MoE epilogue runs in the next layer's fused
                // mixer when the combine below joins it (Gufo #1459).
                pass.ctx.route.moe_defer_ok = !pass.ctx.route.prefill
                    && next_mixer.is_some()
                    && il + 1 < b.end_layer
                    && pass.fused_mixer(&model.layers[il as usize + 1].hc_attn, rows);
                let moe = pass.moe(&layer.moe, rows, false);
                pass.ctx.route.moe_defer_ok = false;
                if moe.is_err() {
                    pass.ctx.route.moe_vec_pending = false;
                }
                moe?;
                // The next layer's attention mixer follows the MoE epilogue.
                if il + 1 < b.end_layer {
                    let next = &model.layers[il as usize + 1].hc_attn.down;
                    pass.prefetch(rows, Some((next, PREFETCH_MIXER_BYTES)), None)?;
                }
                // The next layer's mixer follows in this pass (without a PLE
                // step: next_norm is None before a PLE layer).
                pass.combine(next_norm, next_mixer, rows, next_inject, il + 1 < b.end_layer)?;
            }
            *normed = next_norm.is_some();
        }
        Ok(())
    }

    /// The end of a body that ran the last layer: each checkpoint's rows and
    /// logits, the draft block's trunk rows and the logits.
    pub(crate) fn body_finish(
        &mut self,
        stream: &Stream,
        session: &mut Session,
        b: Body,
        storage: &mut [CheckpointStorage],
    ) -> Result<(), Error> {
        let c = self.model.config.clone();
        let model = Arc::clone(&self.model);
        let n = b.n;
        let hc_dim = c.hc_dim() as usize;
        // The checkpoints' last rows and the requested tail share one head
        // pass: the head is bound by its weights, and each row's logits do
        // not depend on the batch (the mixer's narrow rows, the 1-8 row
        // head GEMVs). Tail rows go first, so the logits download reads the
        // same rows (Gufo #1829).
        let head_rows = storage.len() + b.n_logits as usize;
        let batched_heads = !storage.is_empty()
            && b.n_logits > 0
            && head_rows <= VEC_BATCH as usize
            && head_rows <= head_row_capacity(self.options.max_logit_rows) as usize
            && head_rows <= n as usize;
        for (i, storage) in storage.iter_mut().enumerate() {
            // The checkpoint's kept trunk rows and the boundary token's
            // logits, as a pass ending there leaves them.
            let tokens = b.checkpoints.tokens[i] as usize;
            let rows = b.checkpoints.hidden[i] as usize;
            if rows != 0 {
                let from = (tokens - rows) * hc_dim;
                stream.graph_copy(
                    self.s.res.slice(from..tokens * hc_dim),
                    storage.hidden_mut().range(0..rows * hc_dim),
                )?;
            }
            if batched_heads {
                continue;
            }
            let prefill = std::mem::replace(&mut self.route.prefill, false);
            let mut pass = self.pass(stream, 0);
            let result = pass
                .hc_mix(&model.hc_head, (tokens - 1) * hc_dim, false, false, 1, false, false)
                .and_then(|()| {
                    pass.ctx.target_head(at(&pass.s.mixed, 0), storage.logits_mut(), 1, false)
                });
            self.route.prefill = prefill;
            result?;
        }
        // Prefill catches up from shared scratch at once; only the short tail
        // needed across calls (past the last checkpoint) belongs to the
        // session.
        let tail = match b.checkpoints.tokens().last() {
            Some(&last) if last < n => n - last,
            _ => n,
        };
        let kept = tail.min(self.options.max_speculative);
        if let Some(mtp) = &mut session.mtp {
            let from = (n - kept) as usize * hc_dim;
            stream.graph_copy(
                self.s.res.slice(from..from + kept as usize * hc_dim),
                mtp.target_hidden.slice_mut(0..kept as usize * hc_dim),
            )?;
        }
        if b.n_logits > 0 {
            // The head mixer norms its tail rows itself: the last combine's
            // norm covers the whole batch (and is tiled on the wide route).
            let prefill = std::mem::replace(&mut self.route.prefill, false);
            let skip = (n - b.n_logits) as usize;
            let tail = b.n_logits as usize * hc_dim;
            let mut pass = self.pass(stream, 0);
            let result = (|| {
                let (input, rows) = if batched_heads {
                    // The pass's projection scratch is free once its last
                    // layer ran.
                    let qkvz = pass.s.qkvz;
                    stream.graph_copy(
                        pass.s.res.slice(skip * hc_dim..n as usize * hc_dim),
                        pass.s.phase.slice_mut(qkvz.part(0..tail)),
                    )?;
                    for (i, &tokens) in b.checkpoints.tokens().iter().enumerate() {
                        let to = tail + i * hc_dim;
                        stream.graph_copy(
                            pass.s
                                .res
                                .slice((tokens as usize - 1) * hc_dim..tokens as usize * hc_dim),
                            pass.s.phase.slice_mut(qkvz.part(to..to + hc_dim)),
                        )?;
                    }
                    (MixInput::Phase(qkvz.part(0..head_rows * hc_dim)), head_rows as u32)
                } else {
                    (MixInput::Res(skip * hc_dim), b.n_logits)
                };
                pass.hc_mix_from(&model.hc_head, input, false, false, rows, false, false)?;
                pass.ctx.target_head(
                    at(&pass.s.mixed, 0),
                    at_mut(&mut pass.s.logits, 0),
                    rows,
                    false,
                )
            })();
            self.route.prefill = prefill;
            result?;
            if batched_heads {
                let vocab = c.vocab_size as usize;
                for (i, storage) in storage.iter_mut().enumerate() {
                    let from = (b.n_logits as usize + i) * vocab;
                    stream.graph_copy(
                        self.s.logits.slice(from..from + vocab),
                        storage.logits_mut(),
                    )?;
                }
            }
        }
        Ok(())
    }
}

/// Re-rotates `n_rows` cached key rows of `heads` heads of `head_dim` from
/// `from` to `to` in place; row r is at rope position (first_row + r) *
/// pos_stride (`RerotateKeys`).
#[allow(clippy::too_many_arguments)]
fn rerotate(
    stream: &Stream,
    keys: gufo_hip::DeviceSliceMut<'_, gufo_hip::F16>,
    first_row: u32,
    n_rows: u32,
    heads: u32,
    head_dim: u32,
    c: &Config,
    pos_stride: u32,
    rope: Option<&gufo_hip::RowTable<i32, 3>>,
    from: YarnRope,
    to: YarnRope,
) -> Result<(), LaunchError> {
    k::rerotate_keys_in_place(
        stream,
        keys,
        first_row,
        n_rows,
        heads,
        head_dim,
        c.rotary_dim,
        pos_stride,
        c.rope_theta,
        rope,
        from.enabled,
        from.low,
        from.high,
        from.inv_factor,
        from.mscale,
        to.enabled,
        to.low,
        to.high,
        to.inv_factor,
        to.mscale,
    )
}

/// The logit rows verification reads: a selected batch row, or the
/// forward's own rows (`VerificationLogits`); `len` floats.
pub(crate) fn verification_logits<'a>(
    selected: Option<u32>,
    batch: &'a Option<gufo_hip::DeviceBuffer<f32>>,
    logits: &'a gufo_hip::DeviceBuffer<f32>,
    vocab: u32,
    len: usize,
) -> gufo_hip::DeviceSlice<'a, f32> {
    match (selected, batch) {
        (Some(row), Some(rows)) => {
            let at = row as usize * vocab as usize;
            rows.slice(at..(at + len).min(rows.len()))
        }
        _ => logits.slice(0..len.min(logits.len())),
    }
}

/// Copies logit rows to `out` through the pinned staging and waits for them
/// (the stream's queued work comes first), as the C++ executor's
/// `hipMemcpyAsync` of `logits_host_` does.
pub(crate) fn download_logits(
    stream: &Stream,
    rows: gufo_hip::DeviceSlice<'_, f32>,
    host: &mut Host,
    out: &mut [f32],
) -> Result<(), gufo_hip::HipError> {
    let count = rows.len();
    stream.download_async_front(rows, &mut host.logits)?;
    out[..count].copy_from_slice(&host.logits.host()?[..count]);
    Ok(())
}

/// Device bytes of the batched decode's logit rows: batched passes verify
/// at most `max_speculative` rows per session; an autoregressive session's
/// grammar rows (`max_verify`) run alone.
fn batch_logit_bytes(c: &Config, options: Options) -> usize {
    8 * options.max_speculative.min(8) as usize * c.vocab_size as usize * 4
}

/// The width of a speculative executor's wide copy verifications
/// (`max_copy_rows`) at the cap `cap`. Gufo's does not see that the logit
/// rows ([`batch_logit_bytes`]) are fewer than [`WIDE_ROWS`] with a
/// `max_speculative` below eight.
fn copy_rows(options: Options, cap: u32) -> u32 {
    WIDE_ROWS.min(options.narrow_batch).min(cap).min(8 * options.max_speculative.min(8))
}

/// Segments after the first of a wide copy verification of `rows` rows.
fn wide_segments(rows: u32) -> usize {
    (rows.div_ceil(SEGMENT_ROWS) as usize).saturating_sub(1)
}

/// Device scratch a fresh executor may still allocate: what
/// [`Executor::deferred_scratch_bytes`] reports before any of it exists.
fn lazy_scratch_bytes(c: &Config, options: Options, has_mtp: bool, copy_rows: u32) -> usize {
    batch_logit_bytes(c, options)
        + wide_segments(copy_rows) * WideSegment::bytes(c)
        + CheckpointStorage::bytes(
            c,
            options.max_speculative,
            has_mtp,
            options.dflash2_layers[0] != 0,
        )
        + SPARE_BLOCKS * CheckpointStorage::mutable_bytes(c)
}

/// Whether the process maps a library of this file name (`ModuleLoaded`:
/// one a profiler preloaded, for example). Loads nothing.
/// The shape of a session's draft table under `head`.
fn draft_table_shape(head: &crate::device::DraftHead) -> crate::state::DraftTableShape {
    crate::state::DraftTableShape { row_bytes: head.row_bytes, capacity: head.table_capacity() }
}

fn module_loaded(file_name: &str) -> bool {
    std::fs::read_to_string("/proc/self/maps").is_ok_and(|maps| {
        maps.lines().any(|line| {
            line.split_whitespace()
                .nth(5)
                .and_then(|path| path.rsplit('/').next())
                .is_some_and(|name| name == file_name)
        })
    })
}
/// Gufo #1596's `--invalid-router-only` (`wide_verification_test.cpp`'s
/// `InvalidRouterChecks` and `CheckPartialRoutes`), on the artifact instead
/// of Gufo's synthetic model: a prefill whose first router holds a NaN is
/// refused with the diagnosis before the expert GEMMs and returns with no
/// n-gram read pending, and the next prefill's logits equal the controls'
/// bit for bit; a routed batch whose last token alone has non-finite router
/// logits is refused as well. For each model's trunk (`GUFO_FLASH_NEXT_MODEL`,
/// `GUFO_QWEN4_MODEL`):
/// cargo test --profile gpu-test -p gufo-qwen4exp --features gpu --lib invalid_routing::flash_next
/// cargo test --profile gpu-test -p gufo-qwen4exp --features gpu --lib invalid_routing::qwen4
#[cfg(all(test, feature = "gpu"))]
#[allow(clippy::unwrap_used)]
mod invalid_routing {
    use std::sync::Arc;

    use gufo_hip::MappedFile;

    use super::{Executor, ForwardMode, Options, SessionMode};
    use crate::device::DeviceModel;
    use crate::ngram::NgramTable;
    use crate::test_models::TestModel;
    use crate::weights::{GgufFiles, ModelTensors};

    mod flash_next {
        #[test]
        fn invalid_expert_routing_is_rejected_before_the_expert_gemms() {
            super::invalid_expert_routing_is_rejected(&crate::test_models::FLASH_NEXT);
        }
    }

    mod qwen4 {
        #[test]
        fn invalid_expert_routing_is_rejected_before_the_expert_gemms() {
            super::invalid_expert_routing_is_rejected(&crate::test_models::QWEN4);
        }
    }

    /// The focused C++ check's executor of `model`: passes of 128 rows,
    /// eight logit and speculative rows.
    fn executor(model: &'static TestModel) -> Executor {
        let files = GgufFiles::open(&model.trunk_path()).unwrap();
        let tensors = ModelTensors::bind(&files.parse().unwrap()).unwrap();
        let mapped: Vec<Arc<MappedFile>> =
            files.paths.iter().map(|p| MappedFile::open(p).unwrap()).collect();
        let stream = gufo_hip::Stream::new().unwrap();
        let device = DeviceModel::upload(&stream, &tensors, &mapped, None).unwrap();
        let table = tensors.ple_table.as_ref().unwrap();
        let shard = std::fs::File::open(&files.paths[table.shard]).unwrap();
        let ngram = NgramTable::open(
            &shard,
            table.offset as u64,
            table.rows,
            tensors.config.ple_head_dim,
            table.ty,
        )
        .unwrap();
        let options = Options {
            ops: model.ops,
            max_batch: 128,
            narrow_batch: 0,
            max_logit_rows: 8,
            max_speculative: 8,
            max_verify: 0,
            max_context: 0,
            dflash2_layers: [0; 5],
            dflash2_mixed: false,
            bf16_prefill_residual: false,
        };
        Executor::new(Arc::new(device), Some(Arc::new(ngram)), options).unwrap()
    }

    /// A fresh session's prefill of 128 tokens into `logits`; it returns
    /// with no n-gram read pending, whether it succeeded or not.
    fn prefill(executor: &mut Executor, logits: &mut [f32]) -> Result<(), String> {
        let prompt = [7; 128];
        let mut session = executor.create_session(SessionMode::Autoregressive, 256)?;
        let result = executor.forward(&mut session, &prompt, 1, Some(logits), ForwardMode::Prefill);
        assert!(!executor.core.ple_pending, "prefill returned with an n-gram read pending");
        result
    }

    fn require_exact(expected: &[f32], actual: &[f32], what: &str) {
        let differ =
            expected.iter().zip(actual).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        assert_eq!(differ, 0, "{what}");
    }

    fn invalid_expert_routing_is_rejected(model: &'static TestModel) {
        let _serial = crate::MODEL_TESTS.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut executor = executor(model);
        let vocab = executor.config().vocab_size as usize;
        let mut expected = vec![0f32; vocab];
        let mut actual = vec![0f32; vocab];
        prefill(&mut executor, &mut expected).unwrap();
        prefill(&mut executor, &mut actual).unwrap();
        require_exact(&expected, &actual, "finite router controls differ");

        // A single non-finite expert logit poisons the token's softmax.
        let poisoned =
            executor.core.model.layers[0].moe.router.with_nan_first(&executor.stream).unwrap();
        let model = Arc::get_mut(&mut executor.core.model).expect("the executor shares the model");
        let original = std::mem::replace(&mut model.layers[0].moe.router, poisoned);
        let failed = prefill(&mut executor, &mut actual);
        Arc::get_mut(&mut executor.core.model).unwrap().layers[0].moe.router = original;
        match failed {
            Err(error) if error.contains("non-finite router logits") => {}
            other => panic!("non-finite router was not diagnosed before expert GEMM: {other:?}"),
        }

        prefill(&mut executor, &mut actual).unwrap();
        require_exact(&expected, &actual, "routing failure changed subsequent logits");
        check_partial_routes(&mut executor);
    }

    /// `CheckPartialRoutes`: the first layer's MoE over 128 rows of 1/16
    /// whose last value is a NaN, so the last token alone has non-finite
    /// router logits, is refused.
    fn check_partial_routes(executor: &mut Executor) {
        const ROWS: u32 = 128;
        let core = &mut executor.core;
        let count = ROWS as usize * core.model.config.hidden_size as usize;
        let mut input = vec![0.0625f32; count];
        input[count - 1] = f32::NAN;
        executor.stream.upload_blocking(&input, core.s.mixed.slice_mut(0..count)).unwrap();
        core.reset_route();
        let model = Arc::clone(&core.model);
        let routed = core.pass(&executor.stream, 0).moe(&model.layers[0].moe, ROWS, false);
        executor.stream.synchronize().unwrap();
        match routed.map_err(|e| e.to_string()) {
            Err(error) if error.contains("non-finite router logits") => {}
            other => panic!("partial expert routing was not rejected: {other:?}"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The wide sets' widths (`wide_set_rows_`): whole steps above the
    /// narrow width, then the widest pass.
    #[test]
    fn wide_sets_step_from_the_narrow_width_to_the_widest() {
        let widths = WidePasses::widths(4224, 14_336);
        assert_eq!(widths, (5..=14).map(|step| step * WIDE_SET_STEP).collect::<Vec<_>>());
        assert_eq!(WidePasses::widths(1000, 1500), [1024, 1500]);
        assert_eq!(WidePasses::widths(2048, 2500), [2500]);
        assert_eq!(WidePasses::widths(1024, 2048), [2048]);
    }
}
