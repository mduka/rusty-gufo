//! Device buffers of the executor and of each session: the scratch, with
//! the row buffers of the narrow passes and of the wide ones
//! (`Executor::Create`, `CarveRowScratch`), the per-session recurrent state,
//! caches, rollback rows and the device control values
//! (`Executor::CreateSession`, `EnsureRollback`).

use std::collections::HashMap;
use std::ops::Range;
use std::sync::{Arc, OnceLock};

use gufo_hip::scratch_arena::{self, ScratchArena};
use gufo_hip::vmm::SessionState;
use gufo_hip::{
    Bf16, DeviceBuffer, DeviceCopy, DeviceIndices, DeviceSliceMut, F16, GraphCache, HipError,
    IndexSpec, PinnedBuffer, Stream,
};
use gufo_mem::{RegionShape, StateBufferId, StateDeclaration};
use gufo_qwen::vision::VisionInput;
use gufo_qwen4exp_kernels as k;

use crate::borrowed::{Keep, Registry};
use crate::config::Config;
use crate::device::{DeviceModel, TAIL};
use crate::ngram::{NgramCounters, NgramHistory};
use gufo_qwen::draft_vocab::DRAFT_VOCAB_EXTRA_ROWS;

/// Rows the vector kernels take at most; wider batches take the tiled GEMMs.
pub(crate) const VEC_BATCH: u32 = 8;
/// Rows of a decode batch's fused HC mixer (`kFusedMixerRows`, Gufo #2035).
pub(crate) const FUSED_MIXER_ROWS: u32 = 12;
/// Verification rows the penalized argmax selects at once.
pub(crate) const PENALTY_ROWS: usize = 7;
/// Key-tile splits per row of a narrow attention batch.
pub(crate) const ATTN_SPLITS: u32 = 8;
/// The most queries per block-selection launch; the score scratch (at most
/// 5 Mi floats beyond VEC_BATCH full rows) bounds it at long contexts.
pub(crate) const SELECT_CHUNK: u32 = 512;
/// Prompt rows per deep selection launch (`kSelectDeepRows`, Gufo #2250):
/// its sweep reads every key once per launch, its scratch holds
/// `SELECT_DEEP_CANDIDATES` blocks per row.
pub(crate) const SELECT_DEEP_ROWS: u32 = 1024;
/// Most rollback rows a session keeps (`RollbackRows`).
pub(crate) const ROLLBACK_ROWS: u32 = 7;
/// Rows of one draft head projection: a batch drafts at most eight
/// sessions.
pub(crate) const DRAFT_HEAD_ROWS: u32 = 8;

/// Device logit rows of the scratch: the speculative rows, or a prefill
/// pass's tail row plus its in-pass checkpoints' (whose heads run with the
/// tail's, Gufo #1829), whichever is more (`HeadRowCapacity`).
pub(crate) fn head_row_capacity(max_logit_rows: u32) -> u32 {
    max_logit_rows.max(1 + k::MAX_PASS_CHECKPOINTS as u32)
}
/// K/V rows backed past a frontier (`kKvTileRows`): tile-rounded attention
/// reads and the next steps' writes; the margin of the session's account.
pub(crate) const KV_TILE_ROWS: usize = 2048;
/// K/V rows past a frontier the page pool's thread maps ahead
/// (`kKvAheadRows`), off the scheduler thread: a prefill pass and more, so
/// a writer normally finds its pages mapped.
const KV_AHEAD_ROWS: usize = 8192;
/// Bytes of Gufo's session control block, which its declared state holds:
/// five position and block words, the pending-rollback word and the four
/// chain words (Gufo #1459). Rusty keeps the control values in their own
/// index buffers ([`Control`]), counted as Gufo counts its block.
pub(crate) const CONTROL_BYTES: usize = 40;

/// The buffers of one attention layer, or of the MTP block, in a session's
/// declared state.
#[derive(Clone, Copy)]
struct AttentionIds {
    k: StateBufferId,
    v: StateBufferId,
    index_k: StateBufferId,
    block_k: StateBufferId,
}

#[derive(Clone, Copy)]
enum LayerIds {
    Linear { conv: StateBufferId, state: StateBufferId },
    Attention(AttentionIds),
}

/// The MTP block's buffers: its attention caches, the kept trunk rows, the
/// draft residual and the draft table.
#[derive(Clone, Copy)]
struct MtpIds {
    attention: AttentionIds,
    target_hidden: StateBufferId,
    h: StateBufferId,
    draft: Option<(StateBufferId, StateBufferId)>,
}

/// One session's state as the core allocates it (`SessionStateLayout`),
/// and the buffer each of the session's caches takes.
pub(crate) struct SessionStateLayout {
    pub(crate) declaration: StateDeclaration,
    layers: Vec<LayerIds>,
    ple_history: Option<StateBufferId>,
    mtp: Option<MtpIds>,
}

/// The state a session allocates and its size counts
/// (`Executor::DeclareSessionState`): per linear layer its convolution
/// history and recurrent state; per attention layer its K and V, rows of
/// the context that take pages as positions are written, charged to the
/// session's account; the raw indexer ring; the pooled block keys, one row
/// per compressed block, backed whole; the PLE history; and for an MTP
/// session the `kept_rows` kept trunk rows ([`Executor::kept_rows`]), the MTP
/// block's caches, its residual and the draft table. Gufo also declares its
/// 40-byte control block ([`CONTROL_BYTES`]).
///
/// [`Executor::kept_rows`]: crate::executor::Executor::kept_rows
pub(crate) fn declare_session_state(
    c: &Config,
    max_context: u32,
    max_batch: u32,
    kept_rows: u32,
    mtp_enabled: bool,
    draft: Option<DraftTableShape>,
) -> Result<SessionStateLayout, String> {
    let error = |e: gufo_mem::ShapeError| format!("session state: {e}");
    let mut state = StateDeclaration::new(KV_TILE_ROWS);
    let kv_row = c.attention_kv_dim() as usize * 2;
    let indexer_dim = c.indexer_head_dim as usize;
    let index_bytes = indexer_capacity(c, max_batch, max_context) as usize * indexer_dim * 4;
    // Every pass pools the blocks it completes (Gufo #2151), so only an
    // incomplete block precedes the current batch in the raw ring
    // (index_k); completed block keys stay in block_k, one row per
    // compressed block. The ring keeps Gufo's size (`IndexerCapacity`).
    let pooled = RegionShape::new(indexer_dim * 2, (max_context / c.compress_ratio + 1) as usize);
    let attention = |state: &mut StateDeclaration| -> Result<AttentionIds, String> {
        Ok(AttentionIds {
            k: state.context(RegionShape::new(kv_row, max_context as usize), 1).map_err(error)?,
            v: state.context(RegionShape::new(kv_row, max_context as usize), 1).map_err(error)?,
            index_k: state.fixed(index_bytes),
            block_k: state.whole(pooled).map_err(error)?,
        })
    };
    let channels = c.ssm_conv_channels() as usize;
    let mut layers = Vec::with_capacity(c.num_layers as usize);
    for il in 0..c.num_layers {
        layers.push(if c.is_linear_layer(il) {
            LayerIds::Linear {
                conv: state.fixed((c.ssm_conv_kernel as usize - 1) * channels * 4),
                state: state
                    .fixed(c.ssm_num_v_heads as usize * (c.ssm_head_dim as usize).pow(2) * 4),
            }
        } else {
            LayerIds::Attention(attention(&mut state)?)
        });
    }
    let ple_history =
        c.ple_layer.map(|_| state.fixed(c.ple_conv_history() as usize * c.hc_dim() as usize * 4));
    let mtp = if mtp_enabled {
        let hc = c.hc_dim() as usize * 4;
        let target_hidden = state.fixed(kept_rows as usize * hc);
        let attention = attention(&mut state)?;
        let h = state.fixed(hc);
        let draft = draft.map(|shape| {
            let rows = DRAFT_VOCAB_EXTRA_ROWS as usize;
            (state.fixed(rows * shape.row_bytes + TAIL), state.fixed(shape.capacity as usize * 4))
        });
        Some(MtpIds { attention, target_hidden, h, draft })
    } else {
        None
    };
    Ok(SessionStateLayout { declaration: state, layers, ple_history, mtp })
}

/// Elements of `buffer` a copy may reach: all of them, or for rows of a
/// state region those backed so far (a copy past them would fault the
/// device).
pub(crate) fn backed_len<T: DeviceCopy>(buffer: &DeviceBuffer<T>) -> usize {
    buffer.state_region().map_or(buffer.len(), |region| {
        (region.backed_rows() * region.shape().row_bytes / size_of::<T>()).min(buffer.len())
    })
}

/// A zeroed buffer of the scratch or of a session, exactly sized like the
/// C++ `Alloc`. Both live as long as the executor or a server slot. The
/// stream-ordered pool would return their blocks at every synchronisation
/// and map them again for the next session, and the kernels run at lower
/// clocks on its memory (pp512 2.2% slower).
pub(crate) fn alloc<T: DeviceCopy>(
    stream: &Stream,
    len: usize,
) -> Result<DeviceBuffer<T>, HipError> {
    let mut buffer = stream.alloc_persistent::<T>(len.max(1))?;
    stream.fill_bytes(buffer.as_mut_slice(), 0)?;
    Ok(buffer)
}

/// Zeroed indices with `spec`, placed like [`alloc`].
fn zeroed_indices(stream: &Stream, len: usize, spec: IndexSpec) -> Result<DeviceIndices, HipError> {
    stream.zeroed_indices_with(stream.alloc_persistent(len.max(1))?, spec)
}

/// Upper bound on launched routed tiles: every 16-padded bucket adds at most
/// one partial tile beyond its rows.
pub(crate) fn routed_tile_capacity(slots: usize, c: &Config) -> usize {
    (slots + c.num_experts as usize * 15) / 16 + c.num_experts as usize + 1
}

/// Selected blocks per row a narrow batch's attention compacts: the
/// selection budget.
pub(crate) fn attention_list_capacity(c: &Config) -> u32 {
    c.indexer_top_k.checked_div(c.compress_ratio).unwrap_or(0)
}

/// Raw indexer rows a session keeps in its power-of-two ring
/// (`IndexerCapacity`): Gufo sizes it for the `indexer_top_k`-row backlog
/// of snapshots written before every pass pooled (Gufo #2151), and a pass
/// of `batch` rows.
pub(crate) fn indexer_capacity(c: &Config, batch: u32, context: u32) -> u32 {
    (u64::from(context).min(u64::from(c.indexer_top_k) + u64::from(batch)))
        .next_power_of_two()
        .min(u64::from(u32::MAX)) as u32
}

/// Floats of rollback row `row` of one linear layer's recurrent state: the
/// state after the first token, then keys, decays, betas and errors
/// (`GdnRollbackRowFloats`).
pub(crate) fn gdn_rollback_row_floats(row: u32, c: &Config) -> usize {
    let (k, v, d) =
        (c.ssm_num_k_heads as usize, c.ssm_num_v_heads as usize, c.ssm_head_dim as usize);
    if row == 0 { v * d * d } else { k * d + v * (d + 2) }
}

/// Floats of one linear layer's ring of chained update rows (Gufo #1459's
/// `Session::LinearState::ring`): [`k::GDN_CHAIN_SLOTS`] rows shaped as the
/// later rollback rows.
pub(crate) fn gdn_ring_floats(c: &Config) -> usize {
    k::GDN_CHAIN_SLOTS as usize * gdn_rollback_row_floats(1, c)
}

/// Stride of a linear layer's rollback table in [`Session::gdn_tables`]:
/// its [`k::GDN_PENDING_TABLE_BYTES`] rounded to 256 bytes.
pub(crate) const GDN_TABLE_STRIDE: usize = k::GDN_PENDING_TABLE_BYTES.div_ceil(256) * 256;

/// Whether this geometry's decode passes chain their recurrent state (Gufo
/// #1459, `lazy_rollback_` with the GGUF stages): the shapes the fused Gated
/// DeltaNet launch takes, which alone writes and reads the chain, and few
/// enough linear layers for one `apply_gdn_chains`.
pub(crate) fn chains_gdn(c: &Config) -> bool {
    let linear = (0..c.num_layers).filter(|&il| c.is_linear_layer(il)).count();
    c.ssm_conv_kernel == 4
        && c.ssm_head_dim == 128
        && c.ssm_conv_channels().is_multiple_of(256)
        && c.ssm_num_v_heads <= 64
        && 2 * c.ssm_num_v_heads <= c.ssm_num_k_heads * 128
        && linear <= k::GDN_CHAIN_LAYERS as usize
}

/// Activation staging of the projections, owned by the executor: the F16
/// rows of the F16 and hipBLASLt routes, the Q8_1 rows of the decode GEMVs
/// (two slots, alternating), the tiled Q8 rows of the W8A8 route, and the
/// quantized tier's scratch. The `*_src` fields name what a staging buffer
/// holds, so a projection over the same rows skips its activation pass.
pub(crate) struct Stage {
    pub x_half: DeviceBuffer<F16>,
    pub x_q8: [DeviceBuffer<u8>; 2],
    pub q8_slot: usize,
    /// (device address, rows, cols) of the rows in each `x_q8` slot.
    pub q8_src: [Option<(usize, u32, u32)>; 2],
    pub x_q8t: DeviceBuffer<u8>,
    pub mmq: DeviceBuffer<u8>,
    /// Q8_1 rows of one WMMA output-head launch ([`k::Q6K_HEAD_ROWS`] rows
    /// of the widest Q8_0 K, `s_.head_q8`): the head's wide and prefill rows.
    pub head_q8: DeviceBuffer<u8>,
    /// The shared expert's down projection input in a batch's MoE while the
    /// routed gate/up reads the Q8_1 rows of `mixed` from `x_q8t`
    /// (`moe_side_q8_`, Gufo #2018): [`k::ROUTE_ROWS`] + 8 rows of the
    /// widest Q8_0 K.
    pub moe_side_q8: DeviceBuffer<u8>,
    /// The rows in `x_q8t` and their layout.
    pub q8t_src: Option<Q8tKey>,
    /// (device address, rows, cols, bf16) of the rows in `x_half`.
    pub half_src: Option<(usize, u32, usize, bool)>,
    /// Expert IDs (all zero) of the Q4_K draft head's rows.
    pub draft_head_ids: DeviceIndices,
}

/// The layout of the activation rows in `Stage::x_q8t`: the W8A8 GEMM's
/// tiles or the quantized tier's Q8_1 rows, which the batched decode routes
/// read. Both are bytes of the same rows, so a reuse must match the layout.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Q8tLayout {
    /// Tiled Q8 activations (`q8_tiled_bytes`).
    Tiled,
    /// Q8_1 rows padded to 512 values (`q8_1_bytes`).
    Q8_1,
}

/// What `Stage::x_q8t` holds: `rows` rows of `cols` values from the device
/// address `address`, in `layout`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct Q8tKey {
    pub address: usize,
    pub rows: u32,
    pub cols: usize,
    pub layout: Q8tLayout,
}

impl Q8tKey {
    pub fn tiled(address: usize, rows: u32, cols: usize) -> Self {
        Self { address, rows, cols, layout: Q8tLayout::Tiled }
    }

    pub fn q8_1(address: usize, rows: u32, cols: usize) -> Self {
        Self { address, rows, cols, layout: Q8tLayout::Q8_1 }
    }
}

/// A run of the phase scratch, in floats (one of the views `stage` hands
/// out in `Executor::Create`).
#[derive(Debug, Clone, Copy)]
pub(crate) struct Region {
    start: usize,
    end: usize,
}

impl Region {
    /// The region from `offset` floats in to its end.
    pub fn at(self, offset: usize) -> Range<usize> {
        let start = self.start + offset;
        assert!(start <= self.end, "scratch region offset out of range");
        start..self.end
    }

    /// `range` of the region, relative to its start.
    pub fn part(self, range: Range<usize>) -> Range<usize> {
        assert!(
            range.start <= range.end && self.start + range.end <= self.end,
            "scratch region range out of range"
        );
        self.start + range.start..self.start + range.end
    }
}

/// Consecutive regions from a restartable cursor.
struct Layout {
    cursor: usize,
    end: usize,
}

impl Layout {
    /// `len` floats from the cursor, 256-byte aligned like a separate
    /// allocation.
    fn take(&mut self, len: usize) -> Region {
        let start = self.cursor.next_multiple_of(64);
        let region = Region { start, end: start + len };
        self.cursor = region.end;
        self.end = self.end.max(self.cursor);
        region
    }

    fn restart(&mut self) {
        self.cursor = 0;
    }
}

/// Scratch of one forward (names follow reference.cpp); its row buffers
/// are those of the row set in use ([`RowScratch`]). Aliases of the C++
/// executor are the same buffer here: PLE key/norm = `hc_gate`, value =
/// `block_out`, query/conv = `xn`, gated = `qkvz`; MTP h = `xn`, embedding
/// = `mixed`, projected embedding = `qkvz`, residual = `res`.
///
/// Linear attention, full attention and the routed experts run one after
/// another, and their intermediates die before the next stage, including
/// batched rows, MTP catch-up and the deferred MoE epilogue the next combine
/// consumes: they are regions of one `phase` buffer at stable addresses (for
/// graph replay) instead of reserving all three. The
/// mixer gates die before attention and the experts start; PLE also keys
/// with them, so `hc_gate` lies behind its gated output in `qkvz`.
pub(crate) struct Scratch {
    pub tokens: DeviceIndices,
    /// The linear, attention and expert stages' regions.
    pub phase: DeviceBuffer<f32>,
    pub res: DeviceBuffer<f32>,
    /// The residual as BF16 between a wide prefill pass's combines, for a
    /// model that keeps it so (`ModelTraits::bf16_prefill_residual`).
    pub res16: Option<DeviceBuffer<Bf16>>,
    pub xn: DeviceBuffer<f32>,
    pub xn_half: DeviceBuffer<F16>,
    pub xn_q8t: DeviceBuffer<u8>,
    pub lo: DeviceBuffer<f32>,
    pub hc_gate: Region,
    pub mixed: DeviceBuffer<f32>,
    pub inject: DeviceBuffer<f32>,
    pub block_out: DeviceBuffer<f32>,
    /// [t][streams] stream weights of a deferred combine.
    pub hc_defer_w: DeviceBuffer<f32>,
    /// The fused decode mixer's counters and intermediates, zeroed once:
    /// every launch leaves its counters zero again (`hc_fused_state_`).
    pub hc_fused_state: DeviceBuffer<u32>,
    /// The counters of the fused decode launches of Gated DeltaNet, the
    /// router and the sparse indexer (Gufo #1459), zeroed once alike
    /// (`gdn_fused_state_`, `router_fused_state_`, `indexer_fused_state_`).
    pub gdn_fused_state: DeviceBuffer<u32>,
    pub router_fused_state: DeviceBuffer<u32>,
    pub indexer_fused_state: DeviceBuffer<u32>,
    /// The one-token gated expert launch's group counters, zeroed once
    /// alike (`moe_down_q8_state_`, `mmq_moe_gated_down_vec`, Gufo #1712).
    pub moe_down_q8_state: DeviceBuffer<u32>,
    /// The counters of the sketched draft head's launches
    /// (`DraftSketch::counters`, `Q4K_SKETCH_COUNTERS` words since Gufo
    /// #2088), zeroed once alike; this executor's own.
    pub draft_sketch_counters: DeviceBuffer<u32>,
    /// `router_batch`'s counters, zeroed once alike, and its routings for
    /// the batched routed experts (`router_batch_state_`, `route_groups_`,
    /// `route_order_`, Gufo #2018): [`k::ROUTE_ROWS`] rows at most.
    pub router_batch_state: DeviceBuffer<u32>,
    pub route_groups: DeviceBuffer<i32>,
    pub route_order: DeviceBuffer<i32>,
    /// The fused decode mixer's Q8_1 rows of `lo`, which nothing reads
    /// back: the separate route's up projection reads them from an `x_q8`
    /// slot.
    pub lo_q8: DeviceBuffer<u8>,
    /// [t][qkv | z] of the stacked projection; the separate projections use
    /// qkv at 0 and z at `T * channels`.
    pub qkvz: Region,
    pub alpha_beta: Region,
    pub conv_scratch: Region,
    pub qn: Region,
    pub kn: Region,
    pub gdn_raw: Region,
    pub gdn_out: Region,
    pub qg: Region,
    pub q: Region,
    pub attn_gate: Region,
    pub k: Region,
    pub v: Region,
    pub iq: Region,
    pub ik: Region,
    /// u32 mask words.
    pub mask: Region,
    pub scores: DeviceBuffer<f32>,
    /// The deep selection's scratch for `SELECT_DEEP_ROWS` prompt rows
    /// (`select_deep_scratch_words`); `None` when the context stays
    /// shallower than `SELECT_DEEP_MIN_BLOCKS` blocks (Gufo #2250).
    pub select_deep: Option<DeviceBuffer<u32>>,
    pub ctx: Region,
    pub attn_partials: DeviceBuffer<f32>,
    /// A narrow batch's selected blocks per row, compacted once for every
    /// head and split: [row][selection budget], and their counts.
    pub attn_lists: DeviceBuffer<u32>,
    pub attn_counts: DeviceBuffer<u32>,
    pub ple_emb: DeviceBuffer<f32>,
    pub ple_history_scratch: DeviceBuffer<f32>,
    pub router: DeviceBuffer<f32>,
    pub ids: DeviceIndices,
    pub expert_counts: DeviceIndices,
    pub routed_bounds: DeviceIndices,
    pub routed_cursors: DeviceBuffer<i32>,
    pub rows_token: DeviceIndices,
    pub rows_slot: DeviceIndices,
    pub routed_tiles: DeviceIndices,
    pub weights: DeviceBuffer<f32>,
    pub gate_e: Region,
    pub up_e: Region,
    pub down_e: Region,
    pub shexp_gate: DeviceBuffer<f32>,
    pub shexp_up: DeviceBuffer<f32>,
    pub shexp_out: DeviceBuffer<f32>,
    pub shexp_half: DeviceBuffer<F16>,
    pub logits: DeviceBuffer<f32>,
    /// The draft head's selections: argmax candidates (8 bytes each), the
    /// greedy token followed by its confidence's float bits (one host
    /// transfer), and the top-64 IDs with their scores behind them.
    pub mtp_argmax: DeviceBuffer<u8>,
    pub mtp_token: DeviceBuffer<i32>,
    pub mtp_ids: DeviceBuffer<u32>,
    pub mtp_scratch_ids: DeviceBuffer<u32>,
}

/// Pinned host staging the forward reads and writes.
pub(crate) struct Host {
    pub tokens: PinnedBuffer<u32>,
    pub ple: Option<PinnedBuffer<f32>>,
    pub ple_rows: Vec<u32>,
    pub counts: PinnedBuffer<u32>,
    /// Token rows the last expert-count download covers (`counts_tokens_`).
    pub counts_tokens: u32,
    pub tiles: PinnedBuffer<u32>,
    /// Logit rows on their way to the caller (`max_logit_rows` of them).
    pub logits: PinnedBuffer<f32>,
    /// Per batch session: the draft head's greedy token with its
    /// confidence's bits, and its candidates (IDs, then the scores' bits).
    pub draft_tokens: Vec<PinnedBuffer<i32>>,
    pub draft_candidates: Vec<PinnedBuffer<u32>>,
}

/// How the buffers of a row set are allocated (`CarveRowScratch`'s
/// `allocate`).
pub(crate) enum RowMemory<'a> {
    /// Device memory of the stream, zeroed, for the executor's life: the
    /// narrow set.
    Whole(&'a Stream),
    /// Carved pieces of the scratch arena, which have memory only while its
    /// transient pages are mapped: the wide set.
    Arena(&'a Stream, &'a Arc<ScratchArena>),
}

impl RowMemory<'_> {
    fn stream(&self) -> &Stream {
        match self {
            Self::Whole(stream) | Self::Arena(stream, _) => stream,
        }
    }

    fn alloc<T: DeviceCopy>(&self, len: usize) -> Result<DeviceBuffer<T>, HipError> {
        match self {
            Self::Whole(stream) => alloc(stream, len),
            Self::Arena(stream, arena) => scratch_arena::take(arena, stream, len.max(1)),
        }
    }
}

/// The buffers with a row per pass token, for `rows` rows
/// (`CarveRowScratch`), and the phase regions laid out for them. Where
/// state is demand-mapped the executor has two sets: the narrow one, whole,
/// that every pass of at most the narrow width runs on, and the wide one in
/// the scratch arena, which a wider pass swaps into the scratch while it
/// runs ([`RowScratch::swap`]). Every other buffer is shared.
///
/// Gufo also carves the index buffers into the arena. Here they are whole
/// and zeroed in both sets (about 2 MiB for the wide one): their values
/// satisfy their specs at all times, also over pages the arena mapped anew.
/// The expert counts and bucket bounds belong to a set as well, since
/// their bounds name its capacity.
pub(crate) struct RowScratch {
    pub rows: u32,
    pub tokens: DeviceIndices,
    pub phase: DeviceBuffer<f32>,
    pub res: DeviceBuffer<f32>,
    pub res16: Option<DeviceBuffer<Bf16>>,
    pub xn: DeviceBuffer<f32>,
    pub xn_half: DeviceBuffer<F16>,
    pub xn_q8t: DeviceBuffer<u8>,
    pub lo: DeviceBuffer<f32>,
    pub hc_gate: Region,
    pub mixed: DeviceBuffer<f32>,
    pub inject: DeviceBuffer<f32>,
    pub block_out: DeviceBuffer<f32>,
    pub hc_defer_w: DeviceBuffer<f32>,
    pub qkvz: Region,
    pub alpha_beta: Region,
    pub conv_scratch: Region,
    pub qn: Region,
    pub kn: Region,
    pub gdn_raw: Region,
    pub gdn_out: Region,
    pub qg: Region,
    pub q: Region,
    pub attn_gate: Region,
    pub k: Region,
    pub v: Region,
    pub iq: Region,
    pub ik: Region,
    pub mask: Region,
    pub ctx: Region,
    pub ple_emb: DeviceBuffer<f32>,
    pub router: DeviceBuffer<f32>,
    pub ids: DeviceIndices,
    pub expert_counts: DeviceIndices,
    pub routed_bounds: DeviceIndices,
    pub rows_token: DeviceIndices,
    pub rows_slot: DeviceIndices,
    pub routed_tiles: DeviceIndices,
    pub weights: DeviceBuffer<f32>,
    pub gate_e: Region,
    pub up_e: Region,
    pub down_e: Region,
    pub shexp_gate: DeviceBuffer<f32>,
    pub shexp_up: DeviceBuffer<f32>,
    pub shexp_out: DeviceBuffer<f32>,
    pub shexp_half: DeviceBuffer<F16>,
    /// The activation staging of the projections ([`Stage::x_half`],
    /// [`Stage::x_q8t`]) and the quantized tier's scratch
    /// ([`Stage::mmq`]), which Gufo's tier grows itself.
    pub x_half: DeviceBuffer<F16>,
    pub x_q8t: DeviceBuffer<u8>,
    pub mmq: DeviceBuffer<u8>,
}

impl RowScratch {
    /// The row buffers of `rows` rows from `memory`; `mask_words` sizes the
    /// sparse-mask rows, `bf16_residual` adds the BF16 residual rows.
    pub fn carve(
        memory: RowMemory<'_>,
        model: &DeviceModel,
        rows: u32,
        mask_words: u32,
        bf16_residual: bool,
    ) -> Result<Self, HipError> {
        let c = &model.config;
        let t = rows as usize;
        let hc_dim = c.hc_dim() as usize;
        let hidden = c.hidden_size as usize;
        let slots = t * c.num_experts_used as usize;
        let experts = c.num_experts as usize;
        let channels = c.ssm_conv_channels() as usize;
        let value_dim = c.ssm_value_dim() as usize;
        let key_dim = c.ssm_key_dim() as usize;
        let q_dim = c.attention_q_dim() as usize;
        let kv_dim = c.attention_kv_dim() as usize;
        let compact = k::routed_compact_rows(slots, experts);
        let tile_capacity = routed_tile_capacity(slots, c);
        let ple = c.ple_layer.is_some();
        let stream = memory.stream();
        let signed = |bound: u32| IndexSpec::below(bound);
        let indices = |len: usize, spec: IndexSpec| zeroed_indices(stream, len, spec);
        // MTP's projected embedding and the PLE gate reuse the stacked
        // projection's space.
        let projection = (channels + value_dim).max(hc_dim);
        let mut layout = Layout { cursor: 0, end: 0 };
        let qkvz = layout.take(t * projection);
        let alpha_beta = layout.take(t * 2 * c.ssm_num_v_heads as usize);
        let conv_scratch = layout.take((t + c.ssm_conv_kernel as usize) * channels);
        let qn = layout.take(t * key_dim);
        let kn = layout.take(t * key_dim);
        let gdn_raw = layout.take(t * value_dim);
        let gdn_out = layout.take(t * value_dim);
        layout.restart();
        layout.take(t * projection);
        let hc_gate = layout.take(t * hc_dim);
        layout.restart();
        let qg = layout.take(t * (2 * q_dim + 2 * kv_dim));
        let q = layout.take(t * q_dim);
        let attn_gate = layout.take(t * q_dim);
        let keys = layout.take(t * kv_dim);
        let values = layout.take(t * kv_dim);
        let iq = layout.take(t * (c.indexer_heads * c.indexer_head_dim) as usize);
        let ik = layout.take(t * c.indexer_head_dim as usize);
        let mask = layout.take(t * mask_words as usize);
        let ctx = layout.take(t * q_dim);
        layout.restart();
        let gate_e = layout.take(slots * c.expert_ff as usize);
        let up_e = layout.take(slots * c.expert_ff as usize);
        let down_e = layout.take(slots * hidden);
        let used = c.num_experts_used as usize;
        let mmq = k::moe_tiled_scratch(t, hidden, experts, used)
            .max(k::moe_tiled_scratch(slots, c.expert_ff as usize, experts, 1))
            .max(k::moe_vec_scratch(slots, hidden.max(c.expert_ff as usize)))
            .max(k::moe_vec_scratch(DRAFT_HEAD_ROWS as usize, hidden))
            .max(k::moe_gated_vec_scratch(t.min(64), hidden, used));
        Ok(Self {
            rows,
            tokens: indices(t, signed(c.vocab_size))?,
            phase: memory.alloc(layout.end)?,
            res: memory.alloc(t * hc_dim)?,
            res16: if bf16_residual { Some(memory.alloc(t * hc_dim)?) } else { None },
            xn: memory.alloc(t * hc_dim)?,
            xn_half: memory.alloc(t * hc_dim)?,
            xn_q8t: memory.alloc(k::q8_tiled_bytes(t, hc_dim))?,
            lo: memory.alloc(t * c.hc_low_rank as usize)?,
            hc_gate,
            mixed: memory.alloc(t * hidden)?,
            inject: memory
                .alloc(t * c.hc_count as usize * k::inject_parts(c.hidden_size) as usize)?,
            block_out: memory.alloc(t * hidden)?,
            hc_defer_w: memory.alloc(t * c.hc_count as usize)?,
            qkvz,
            alpha_beta,
            conv_scratch,
            qn,
            kn,
            gdn_raw,
            gdn_out,
            qg,
            q,
            attn_gate,
            k: keys,
            v: values,
            iq,
            ik,
            mask,
            ctx,
            ple_emb: memory.alloc(if ple { t * c.ple_embedding_dim() as usize } else { 1 })?,
            router: memory.alloc(t * (experts + 1))?,
            ids: indices(slots, signed(c.num_experts).padded())?,
            expert_counts: indices(experts, IndexSpec::below(slots as u32 + 1))?,
            routed_bounds: indices(experts + 1, signed(compact as u32 + 1))?,
            rows_token: indices(compact, IndexSpec::below(rows).padded())?,
            rows_slot: indices(compact, IndexSpec::below(slots as u32).padded())?,
            routed_tiles: indices(
                3 * tile_capacity,
                IndexSpec::below(c.num_experts).masked(0xFFFF).signed(),
            )?,
            weights: memory.alloc(slots)?,
            gate_e,
            up_e,
            down_e,
            shexp_gate: memory.alloc(t * c.shared_expert_ff as usize)?,
            shexp_up: memory.alloc(t * c.shared_expert_ff as usize)?,
            shexp_out: memory.alloc(t * hidden)?,
            shexp_half: memory.alloc(t * c.shared_expert_ff as usize)?,
            x_half: memory.alloc(t * model.max_half_cols)?,
            x_q8t: memory.alloc(k::q8_tiled_bytes(t, model.max_q8_cols))?,
            mmq: memory.alloc(mmq)?,
        })
    }

    /// Exchanges this set with the one the scratch and staging use, and the
    /// row widths with it (`UseScratch` of the other set). Every field is
    /// named, so a field added to the set and not exchanged fails the build.
    pub fn swap(&mut self, s: &mut Scratch, stage: &mut Stage, rows: &mut usize) {
        let Self {
            rows: set_rows,
            tokens,
            phase,
            res,
            res16,
            xn,
            xn_half,
            xn_q8t,
            lo,
            hc_gate,
            mixed,
            inject,
            block_out,
            hc_defer_w,
            qkvz,
            alpha_beta,
            conv_scratch,
            qn,
            kn,
            gdn_raw,
            gdn_out,
            qg,
            q,
            attn_gate,
            k,
            v,
            iq,
            ik,
            mask,
            ctx,
            ple_emb,
            router,
            ids,
            expert_counts,
            routed_bounds,
            rows_token,
            rows_slot,
            routed_tiles,
            weights,
            gate_e,
            up_e,
            down_e,
            shexp_gate,
            shexp_up,
            shexp_out,
            shexp_half,
            x_half,
            x_q8t,
            mmq,
        } = self;
        let mut current = *rows as u32;
        std::mem::swap(set_rows, &mut current);
        *rows = current as usize;
        std::mem::swap(tokens, &mut s.tokens);
        std::mem::swap(phase, &mut s.phase);
        std::mem::swap(res, &mut s.res);
        std::mem::swap(res16, &mut s.res16);
        std::mem::swap(xn, &mut s.xn);
        std::mem::swap(xn_half, &mut s.xn_half);
        std::mem::swap(xn_q8t, &mut s.xn_q8t);
        std::mem::swap(lo, &mut s.lo);
        std::mem::swap(hc_gate, &mut s.hc_gate);
        std::mem::swap(mixed, &mut s.mixed);
        std::mem::swap(inject, &mut s.inject);
        std::mem::swap(block_out, &mut s.block_out);
        std::mem::swap(hc_defer_w, &mut s.hc_defer_w);
        std::mem::swap(qkvz, &mut s.qkvz);
        std::mem::swap(alpha_beta, &mut s.alpha_beta);
        std::mem::swap(conv_scratch, &mut s.conv_scratch);
        std::mem::swap(qn, &mut s.qn);
        std::mem::swap(kn, &mut s.kn);
        std::mem::swap(gdn_raw, &mut s.gdn_raw);
        std::mem::swap(gdn_out, &mut s.gdn_out);
        std::mem::swap(qg, &mut s.qg);
        std::mem::swap(q, &mut s.q);
        std::mem::swap(attn_gate, &mut s.attn_gate);
        std::mem::swap(k, &mut s.k);
        std::mem::swap(v, &mut s.v);
        std::mem::swap(iq, &mut s.iq);
        std::mem::swap(ik, &mut s.ik);
        std::mem::swap(mask, &mut s.mask);
        std::mem::swap(ctx, &mut s.ctx);
        std::mem::swap(ple_emb, &mut s.ple_emb);
        std::mem::swap(router, &mut s.router);
        std::mem::swap(ids, &mut s.ids);
        std::mem::swap(expert_counts, &mut s.expert_counts);
        std::mem::swap(routed_bounds, &mut s.routed_bounds);
        std::mem::swap(rows_token, &mut s.rows_token);
        std::mem::swap(rows_slot, &mut s.rows_slot);
        std::mem::swap(routed_tiles, &mut s.routed_tiles);
        std::mem::swap(weights, &mut s.weights);
        std::mem::swap(gate_e, &mut s.gate_e);
        std::mem::swap(up_e, &mut s.up_e);
        std::mem::swap(down_e, &mut s.down_e);
        std::mem::swap(shexp_gate, &mut s.shexp_gate);
        std::mem::swap(shexp_up, &mut s.shexp_up);
        std::mem::swap(shexp_out, &mut s.shexp_out);
        std::mem::swap(shexp_half, &mut s.shexp_half);
        std::mem::swap(x_half, &mut stage.x_half);
        std::mem::swap(x_q8t, &mut stage.x_q8t);
        std::mem::swap(mmq, &mut stage.mmq);
    }
}

impl Scratch {
    /// The shared buffers and the narrow row set of `narrow` rows; the host
    /// staging, which both row sets share, holds `max_batch` rows, the
    /// widest pass. `context_capacity` sizes the sparse-mask rows: the
    /// native context or a longer YaRN one; `hc_fused_state_words` is the
    /// model's fused mixer state (`Qwen4expOps::hc_mix_q8_fused_state_words`);
    /// `bf16_residual` adds the BF16 residual rows of wide prefill passes.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        stream: &Stream,
        model: &DeviceModel,
        max_batch: u32,
        narrow: u32,
        max_logit_rows: u32,
        context_capacity: u32,
        hc_fused_state_words: usize,
        bf16_residual: bool,
    ) -> Result<(Self, Stage, Host, u32), HipError> {
        let c = &model.config;
        let t = max_batch as usize;
        let hc_dim = c.hc_dim() as usize;
        let slots = t * c.num_experts_used as usize;
        let experts = c.num_experts as usize;
        let tile_capacity = routed_tile_capacity(slots, c);
        let mask_words = c.sparse_mask_words(context_capacity);
        let ple = c.ple_layer.is_some();
        let f32s = |n: usize| alloc::<f32>(stream, n);
        // The candidate IDs, or the penalized argmax's partial candidates
        // (16 bytes, 64 per verification row).
        let workspace =
            (k::mtp_candidate_workspace(c.vocab_size) as usize).max(PENALTY_ROWS * 64 * 16 / 4);
        let RowScratch {
            rows: _,
            tokens,
            phase,
            res,
            res16,
            xn,
            xn_half,
            xn_q8t,
            lo,
            hc_gate,
            mixed,
            inject,
            block_out,
            hc_defer_w,
            qkvz,
            alpha_beta,
            conv_scratch,
            qn,
            kn,
            gdn_raw,
            gdn_out,
            qg,
            q,
            attn_gate,
            k: keys,
            v: values,
            iq,
            ik,
            mask,
            ctx,
            ple_emb,
            router,
            ids,
            expert_counts,
            routed_bounds,
            rows_token,
            rows_slot,
            routed_tiles,
            weights,
            gate_e,
            up_e,
            down_e,
            shexp_gate,
            shexp_up,
            shexp_out,
            shexp_half,
            x_half,
            x_q8t,
            mmq,
        } = RowScratch::carve(RowMemory::Whole(stream), model, narrow, mask_words, bf16_residual)?;
        let scratch = Self {
            tokens,
            phase,
            res,
            res16,
            xn,
            xn_half,
            xn_q8t,
            lo,
            hc_gate,
            mixed,
            inject,
            block_out,
            hc_defer_w,
            hc_fused_state: alloc::<u32>(stream, hc_fused_state_words)?,
            gdn_fused_state: alloc::<u32>(stream, k::GDN_FUSED_STATE_WORDS)?,
            router_fused_state: alloc::<u32>(stream, k::ROUTER_FUSED_STATE_WORDS)?,
            indexer_fused_state: alloc::<u32>(stream, k::INDEXER_FUSED_STATE_WORDS)?,
            moe_down_q8_state: alloc::<u32>(stream, k::MOE_DOWN_Q8_STATE_WORDS)?,
            draft_sketch_counters: alloc::<u32>(stream, k::Q4K_SKETCH_COUNTERS)?,
            router_batch_state: alloc::<u32>(stream, k::ROUTER_BATCH_STATE_WORDS)?,
            route_groups: alloc::<i32>(
                stream,
                k::route_groups_words(k::ROUTE_ROWS as usize * c.num_experts_used as usize),
            )?,
            route_order: alloc::<i32>(
                stream,
                k::route_order_words(k::ROUTE_ROWS as usize * c.num_experts_used as usize),
            )?,
            lo_q8: alloc::<u8>(
                stream,
                k::q8_1_bytes(FUSED_MIXER_ROWS as usize, c.hc_low_rank as usize),
            )?,
            qkvz,
            alpha_beta,
            conv_scratch,
            qn,
            kn,
            gdn_raw,
            gdn_out,
            qg,
            q,
            attn_gate,
            k: keys,
            v: values,
            iq,
            ik,
            mask,
            // Score traffic near the device cache size; captured
            // verification still needs all its rows at the maximum context.
            // The matrix-core scorer of wider passes keeps its key
            // magnitudes behind the rows' scores.
            scores: f32s({
                let stride = mask_words as usize * 32;
                (VEC_BATCH as usize * stride).max((5 << 20).min(SELECT_CHUNK as usize * stride))
                    + k::SELECT_SCORE_EXTRA_FLOATS
            })?,
            select_deep: if c.compress_ratio != 0
                && context_capacity / c.compress_ratio >= k::SELECT_DEEP_MIN_BLOCKS
            {
                Some(alloc::<u32>(stream, k::select_deep_scratch_words(SELECT_DEEP_ROWS as usize))?)
            } else {
                None
            },
            ctx,
            attn_partials: f32s(
                VEC_BATCH as usize
                    * c.num_heads as usize
                    * ATTN_SPLITS as usize
                    * (c.head_dim as usize + 2),
            )?,
            attn_lists: alloc::<u32>(
                stream,
                VEC_BATCH as usize * attention_list_capacity(c) as usize,
            )?,
            attn_counts: alloc::<u32>(stream, VEC_BATCH as usize)?,
            ple_emb,
            ple_history_scratch: f32s(if ple {
                c.ple_conv_history() as usize * hc_dim
            } else {
                1
            })?,
            router,
            ids,
            expert_counts,
            routed_bounds,
            routed_cursors: alloc::<i32>(stream, experts)?,
            rows_token,
            rows_slot,
            routed_tiles,
            weights,
            gate_e,
            up_e,
            down_e,
            shexp_gate,
            shexp_up,
            shexp_out,
            shexp_half,
            logits: f32s(head_row_capacity(max_logit_rows) as usize * c.vocab_size as usize)?,
            mtp_argmax: alloc::<u8>(stream, 64 * 8)?,
            mtp_token: alloc::<i32>(stream, 2)?,
            mtp_ids: alloc::<u32>(stream, workspace)?,
            mtp_scratch_ids: alloc::<u32>(stream, workspace)?,
        };
        // A decode batch's fused mixer of up to FUSED_MIXER_ROWS rows keeps
        // its norm's Q8_1 rows in a slot (rank 256 only, `FusedMixer`).
        let mixer_rows = if c.hc_low_rank <= 256 { FUSED_MIXER_ROWS } else { VEC_BATCH };
        let x_q8_bytes = k::q8_1_bytes(VEC_BATCH as usize, model.max_q8_cols)
            .max(k::q8_1_bytes(mixer_rows as usize, c.hc_dim() as usize));
        let stage = Stage {
            x_half,
            x_q8: [alloc::<u8>(stream, x_q8_bytes)?, alloc::<u8>(stream, x_q8_bytes)?],
            q8_slot: 0,
            q8_src: [None; 2],
            x_q8t,
            mmq,
            head_q8: alloc::<u8>(
                stream,
                k::q8_1_bytes(k::Q6K_HEAD_ROWS as usize, model.max_q8_cols),
            )?,
            moe_side_q8: alloc::<u8>(
                stream,
                k::q8_1_bytes((k::ROUTE_ROWS + VEC_BATCH) as usize, model.max_q8_cols),
            )?,
            q8t_src: None,
            half_src: None,
            draft_head_ids: zeroed_indices(
                stream,
                DRAFT_HEAD_ROWS as usize,
                IndexSpec::below(1).padded(),
            )?,
        };
        // Pinned host staging serves both row sets: `t` is the widest pass.
        let host = Host {
            tokens: PinnedBuffer::zeroed(t)?,
            ple: if ple {
                Some(PinnedBuffer::zeroed(t * c.ple_embedding_dim() as usize)?)
            } else {
                None
            },
            ple_rows: vec![0; if ple { t * c.ple_heads as usize } else { 0 }],
            counts: PinnedBuffer::zeroed(experts)?,
            counts_tokens: 0,
            tiles: PinnedBuffer::zeroed(3 * tile_capacity)?,
            logits: PinnedBuffer::zeroed(max_logit_rows as usize * c.vocab_size as usize)?,
            draft_tokens: Vec::new(),
            draft_candidates: Vec::new(),
        };
        let mut host = host;
        if model.mtp.is_some() {
            let count = (c.vocab_size as usize).min(crate::mtp::MTP_CANDIDATES);
            for _ in 0..crate::batch::BATCH_SESSIONS {
                host.draft_tokens.push(PinnedBuffer::zeroed(2)?);
                host.draft_candidates
                    .push(PinnedBuffer::zeroed(crate::mtp::MTP_CANDIDATES + count)?);
            }
        }
        Ok((scratch, stage, host, mask_words))
    }
}

/// One linear layer's recurrent state.
pub(crate) struct LinearState {
    /// [kernel - 1][channels]
    pub conv_state: DeviceBuffer<f32>,
    /// [v_heads][d][d]
    pub state: DeviceBuffer<f32>,
}

/// One attention layer's caches.
pub(crate) struct AttentionState {
    /// [max_context][kv_heads * d] each.
    pub k_cache: DeviceBuffer<F16>,
    pub v_cache: DeviceBuffer<F16>,
    /// [index_capacity][indexer_dim] raw ring.
    pub index_k: DeviceBuffer<f32>,
    /// [max_context / ratio + 1][indexer_dim]
    pub block_k: DeviceBuffer<F16>,
}

/// The draft block's context.
pub(crate) struct MtpState {
    pub attention: AttentionState,
    pub blocks: u32,
    /// [hc_dim] wide residual handed to the next draft.
    pub h: DeviceBuffer<f32>,
    /// The last `max_speculative` trunk rows.
    pub target_hidden: DeviceBuffer<f32>,
    pub position: u32,
    /// Whether `h` is the residual of the draft at `position`: a K/V-only
    /// catch-up or a rewind leaves none, so the next draft needs a known
    /// trunk row.
    pub residual_valid: bool,
    /// The request's draft table, when the model drafts over a vocabulary
    /// subset.
    pub draft: Option<DraftTable>,
}

/// The shape of a session's MTP draft table: bytes of one output row, and
/// the token IDs of the table with every extension group
/// ([`crate::device::DraftHead::table_capacity`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct DraftTableShape {
    pub row_bytes: usize,
    pub capacity: u32,
}

/// A session's MTP draft table: [`DRAFT_VOCAB_EXTRA_ROWS`] output rows of
/// its own and the token IDs of those and of the shared extension rows
/// ([`crate::device::DraftExtensionRows`], Gufo #1872), padding for an empty
/// slot. Drafts score `table_rows`: the own rows, plus the rows of the
/// extension groups it holds. Not part of snapshots: it rebuilds from the
/// committed tokens.
pub(crate) struct DraftTable {
    /// The rows, then the GEMV tail.
    pub rows: DeviceBuffer<u8>,
    pub ids: DeviceIndices,
    /// The IDs of the own rows as uploaded; a change uploads them whole.
    pub host: PinnedBuffer<u32>,
    pub table_rows: u32,
    /// The extension groups the table holds, one bit each.
    pub extension: u32,
}

/// `N` device control values and the pinned host words they are uploaded
/// from, so uploads of different values never wait for each other.
struct Slot<const N: usize = 1> {
    indices: DeviceIndices,
    host: PinnedBuffer<u32>,
    /// The values the last enqueued upload writes: only these uploads write
    /// the device words, in stream order, so equal values need none.
    uploaded: Option<[u32; N]>,
}

impl<const N: usize> Slot<N> {
    fn new(stream: &Stream, spec: IndexSpec) -> Result<Self, HipError> {
        Ok(Self {
            indices: zeroed_indices(stream, N, spec)?,
            host: PinnedBuffer::zeroed(N)?,
            uploaded: None,
        })
    }

    /// Checks `values` against the slot's spec and enqueues their upload.
    fn set(&mut self, stream: &Stream, values: [u32; N]) -> Result<(), String> {
        if self.uploaded == Some(values) {
            return Ok(());
        }
        self.uploaded = None;
        let upload = |slot: &mut Self| -> Result<(), HipError> {
            slot.host.host_mut()?[..N].copy_from_slice(&values);
            stream.upload_indices_async(&mut slot.host, N, &mut slot.indices)
        };
        upload(self).map_err(|e| format!("control upload: {e}"))?;
        self.uploaded = Some(values);
        Ok(())
    }
}

/// Positions and block counts the kernels read from device memory, so a
/// captured graph replays at any position. A position read by a launch of
/// `n` rows must lie below `max_context - n + 1`: each row count gets its
/// own buffer with that bound.
pub(crate) struct Control {
    max_context: u32,
    positions: HashMap<u32, Slot>,
    mtp_positions: HashMap<u32, Slot>,
    blocks: Slot,
    mtp_blocks: Slot,
    /// Kept trunk row the draft reads (-1: its own carried residual), by
    /// (rows, rows of the hidden source).
    hidden_rows: HashMap<(u32, u32), Slot>,
    /// The pending-rollback word of the fused Gated DeltaNet launches
    /// (`gdn_keep`): always 0. Gufo leaves the rollback within a wide
    /// verification's first segment to the next pass, which reads this word;
    /// this engine restores it at once, as every other segment's.
    gdn_keep: DeviceIndices,
    /// The chain words of a chained decode pass (`gdn_chain`,
    /// [`k::GdnChain::begin`]).
    gdn_chain: Slot<4>,
}

impl Control {
    fn new(stream: &Stream, c: &Config, max_context: u32) -> Result<Self, HipError> {
        let blocks = IndexSpec::below(max_context / c.compress_ratio + 1);
        Ok(Self {
            max_context,
            positions: HashMap::new(),
            mtp_positions: HashMap::new(),
            blocks: Slot::new(stream, blocks)?,
            mtp_blocks: Slot::new(stream, blocks)?,
            hidden_rows: HashMap::new(),
            gdn_keep: zeroed_indices(stream, 1, IndexSpec::below(1))?,
            gdn_chain: Slot::new(stream, IndexSpec::below(k::GDN_CHAIN_SLOTS + 1))?,
        })
    }

    fn slot<'m, K: std::hash::Hash + Eq + Copy>(
        stream: &Stream,
        map: &'m mut HashMap<K, Slot>,
        key: K,
        spec: IndexSpec,
    ) -> Result<&'m mut Slot, String> {
        if let std::collections::hash_map::Entry::Vacant(e) = map.entry(key) {
            let slot = Slot::new(stream, spec).map_err(|e| format!("control allocation: {e}"))?;
            e.insert(slot);
        }
        Ok(map.get_mut(&key).expect("inserted above"))
    }

    /// Uploads the first trunk position of an `n`-row launch.
    pub fn set_position(&mut self, stream: &Stream, n: u32, value: u32) -> Result<(), String> {
        let spec = IndexSpec::below(position_bound(self.max_context, n)?);
        Self::slot(stream, &mut self.positions, n, spec)?.set(stream, [value])
    }

    pub fn set_mtp_position(&mut self, stream: &Stream, n: u32, value: u32) -> Result<(), String> {
        let spec = IndexSpec::below(position_bound(self.max_context, n)?);
        Self::slot(stream, &mut self.mtp_positions, n, spec)?.set(stream, [value])
    }

    pub fn set_blocks(&mut self, stream: &Stream, value: u32) -> Result<(), String> {
        self.blocks.set(stream, [value])
    }

    pub fn set_mtp_blocks(&mut self, stream: &Stream, value: u32) -> Result<(), String> {
        self.mtp_blocks.set(stream, [value])
    }

    /// Uploads the chain words of a chained decode pass.
    pub fn set_gdn_chain(&mut self, stream: &Stream, words: [u32; 4]) -> Result<(), String> {
        self.gdn_chain.set(stream, words)
    }

    pub fn gdn_keep(&self) -> &DeviceIndices {
        &self.gdn_keep
    }

    pub fn gdn_chain(&self) -> &DeviceIndices {
        &self.gdn_chain.indices
    }

    /// Uploads the kept trunk row of an `n`-row draft launch over a source
    /// of `source_rows` rows; -1 names the carried residual.
    pub fn set_hidden_row(
        &mut self,
        stream: &Stream,
        n: u32,
        source_rows: u32,
        value: i32,
    ) -> Result<(), String> {
        let bound = source_rows
            .checked_sub(n)
            .map(|b| b + 1)
            .ok_or("draft rows exceed the hidden source")?;
        let spec = IndexSpec::below(bound).padded();
        Self::slot(stream, &mut self.hidden_rows, (n, source_rows), spec)?
            .set(stream, [value as u32])
    }

    pub fn position(&self, n: u32) -> Option<&DeviceIndices> {
        self.positions.get(&n).map(|s| &s.indices)
    }

    pub fn mtp_position(&self, n: u32) -> Option<&DeviceIndices> {
        self.mtp_positions.get(&n).map(|s| &s.indices)
    }

    pub fn blocks(&self) -> &DeviceIndices {
        &self.blocks.indices
    }

    pub fn mtp_blocks(&self) -> &DeviceIndices {
        &self.mtp_blocks.indices
    }

    pub fn hidden_row(&self, n: u32, source_rows: u32) -> Option<&DeviceIndices> {
        self.hidden_rows.get(&(n, source_rows)).map(|s| &s.indices)
    }
}

/// Position and pooled blocks of one later segment of a wide copy
/// verification (`wide_controls_`), as [`Control`] holds the session's own.
/// Their bounds follow the context of the session that verifies.
pub(crate) struct SegmentControl {
    max_context: u32,
    positions: HashMap<u32, Slot>,
    blocks: Slot,
}

impl SegmentControl {
    fn new(stream: &Stream, c: &Config, max_context: u32) -> Result<Self, HipError> {
        let blocks = Slot::new(stream, IndexSpec::below(max_context / c.compress_ratio + 1))?;
        Ok(Self { max_context, positions: HashMap::new(), blocks })
    }

    /// Uploads the segment's first position and the blocks pooled before
    /// it, for a session of `max_context` rows.
    pub fn set(
        &mut self,
        stream: &Stream,
        c: &Config,
        max_context: u32,
        n: u32,
        (position, blocks): (u32, u32),
    ) -> Result<(), String> {
        if self.max_context != max_context {
            *self = Self::new(stream, c, max_context)
                .map_err(|e| format!("wide verification controls: {e}"))?;
        }
        let spec = IndexSpec::below(position_bound(max_context, n)?);
        Control::slot(stream, &mut self.positions, n, spec)?.set(stream, [position])?;
        self.blocks.set(stream, [blocks])
    }

    pub fn position(&self, n: u32) -> Option<&DeviceIndices> {
        self.positions.get(&n).map(|s| &s.indices)
    }

    pub fn blocks(&self) -> &DeviceIndices {
        &self.blocks.indices
    }
}

/// The bound of the first position of an `n`-row launch.
fn position_bound(max_context: u32, n: u32) -> Result<u32, String> {
    max_context
        .checked_sub(n)
        .map(|b| b + 1)
        .ok_or_else(|| "batch exceeds the session context".into())
}

/// One rollback row: every linear layer's conv history and recurrent-state
/// part for one proper prefix, then the PLE history.
pub(crate) struct RollbackRow {
    pub buffer: DeviceBuffer<f32>,
    /// (conv offset, state offset) per linear layer, by layer index.
    pub layers: Vec<Option<(usize, usize)>>,
    pub ple: Option<usize>,
}

impl RollbackRow {
    /// Row `row` of a verification's rollback rows: row 0 holds every
    /// layer's full state, later ones their update rows
    /// ([`gdn_rollback_row_floats`]).
    pub fn new(stream: &Stream, c: &Config, row: u32) -> Result<Self, String> {
        let conv = (c.ssm_conv_kernel as usize - 1) * c.ssm_conv_channels() as usize;
        let state = gdn_rollback_row_floats(row, c);
        let mut layers = Vec::with_capacity(c.num_layers as usize);
        let mut next = 0usize;
        for il in 0..c.num_layers {
            if c.is_linear_layer(il) {
                layers.push(Some((next, next + conv)));
                next += conv + state;
            } else {
                layers.push(None);
            }
        }
        let ple = c.ple_layer.map(|_| next);
        // Exactly sized, as C++'s `AllocateDevice`: every verification
        // writes these rows, and kernels run slower on pool memory.
        let buffer = stream
            .alloc_persistent::<f32>(Self::floats(c, row).max(1))
            .map_err(|e| format!("rollback allocation: {e}"))?;
        Ok(Self { buffer, layers, ple })
    }

    /// Floats of row `row`.
    pub fn floats(c: &Config, row: u32) -> usize {
        let conv = (c.ssm_conv_kernel as usize - 1) * c.ssm_conv_channels() as usize;
        let linear = (0..c.num_layers).filter(|&il| c.is_linear_layer(il)).count();
        let ple = c.ple_layer.map_or(0, |_| c.ple_conv_history() as usize * c.hc_dim() as usize);
        linear * (conv + gdn_rollback_row_floats(row, c)) + ple
    }

    /// Copies layer `il`'s history and state into this row, which holds
    /// full states.
    pub fn keep_linear(
        &mut self,
        stream: &Stream,
        il: usize,
        layer: &LinearState,
    ) -> Result<(), String> {
        let (conv_at, state_at) = self.layers[il].ok_or("rollback row of a linear layer")?;
        let (conv, state) = (&layer.conv_state, &layer.state);
        let copy = |from: &DeviceBuffer<f32>, to: DeviceSliceMut<'_, f32>| {
            stream.copy(from.as_slice(), to).map_err(|e| format!("segment state: {e}"))
        };
        copy(conv, self.buffer.slice_mut(conv_at..conv_at + conv.len()))?;
        copy(state, self.buffer.slice_mut(state_at..state_at + state.len()))
    }

    /// Copies layer `il`'s history and state back from this row, which
    /// holds full states.
    pub fn restore_linear(
        &self,
        stream: &Stream,
        il: usize,
        layer: &mut LinearState,
    ) -> Result<(), String> {
        let (conv_at, state_at) = self.layers[il].ok_or("rollback row of a linear layer")?;
        let copy = |at: usize, to: &mut DeviceBuffer<f32>| {
            let from = self.buffer.slice(at..at + to.len());
            stream.copy(from, to.as_mut_slice()).map_err(|e| format!("state rollback: {e}"))
        };
        copy(conv_at, &mut layer.conv_state)?;
        copy(state_at, &mut layer.state)
    }

    /// Copies the PLE history into this row.
    pub fn keep_ple(&mut self, stream: &Stream, history: &DeviceBuffer<f32>) -> Result<(), String> {
        let at = self.ple.ok_or("rollback row without PLE history")?;
        let row = self.buffer.slice_mut(at..at + history.len());
        stream.copy(history.as_slice(), row).map_err(|e| format!("segment PLE history: {e}"))
    }

    /// Copies the PLE history back from this row.
    pub fn restore_ple(
        &self,
        stream: &Stream,
        history: &mut DeviceBuffer<f32>,
    ) -> Result<(), String> {
        let at = self.ple.ok_or("rollback row without PLE history")?;
        let row = self.buffer.slice(at..at + history.len());
        stream.copy(row, history.as_mut_slice()).map_err(|e| format!("PLE rollback: {e}"))
    }
}

/// What a wide copy verification ([`Executor::forward_wide`]) keeps for the
/// rollback of one segment after its first (`WideSegment`): the recurrent
/// state and histories the segment starts from, for a rollback that keeps
/// every row before it, and the rollback rows of its own proper prefixes.
/// The executor owns them, since only one session verifies wide at a time.
///
/// [`Executor::forward_wide`]: crate::executor::Executor::forward_wide
pub(crate) struct WideSegment {
    /// Shaped as rollback row 0: every layer's history and full state.
    pub start: RollbackRow,
    pub rows: Vec<RollbackRow>,
    pub control: SegmentControl,
}

impl WideSegment {
    pub fn new(stream: &Stream, c: &Config, max_context: u32) -> Result<Self, String> {
        Ok(Self {
            start: RollbackRow::new(stream, c, 0)?,
            rows: (0..ROLLBACK_ROWS)
                .map(|row| RollbackRow::new(stream, c, row))
                .collect::<Result<_, _>>()?,
            control: SegmentControl::new(stream, c, max_context)
                .map_err(|e| format!("wide verification controls: {e}"))?,
        })
    }

    /// Device bytes of one segment's rows (`WideSegmentFloats`).
    pub fn bytes(c: &Config) -> usize {
        let rows: usize = (0..ROLLBACK_ROWS).map(|row| RollbackRow::floats(c, row)).sum();
        (RollbackRow::floats(c, 0) + rows) * 4
    }
}

/// Per-sequence device state: recurrent state, KV and indexer caches, PLE
/// history, the host n-gram window, and for a speculative batch the
/// rollback rows of every recurrent buffer.
pub struct Session {
    pub(crate) owner: u64,
    pub(crate) mtp_enabled: bool,
    pub(crate) max_context: u32,
    pub(crate) index_capacity: u32,
    pub(crate) position: u32,
    pub(crate) linear: Vec<Option<LinearState>>,
    pub(crate) attention: Vec<Option<AttentionState>>,
    pub(crate) ple_history: Option<DeviceBuffer<f32>>,
    pub(crate) ngram: NgramHistory,
    pub(crate) ngram_snapshots: Vec<NgramHistory>,
    /// The n-gram rows this session gathered since creation, prefetches
    /// included (`ngram_counters_`).
    pub(crate) ngram_counters: Arc<NgramCounters>,
    pub(crate) spec_base: u32,
    pub(crate) spec_tokens: u32,
    /// The executor's wide copy verification this session ran last
    /// ([`Executor::copy_passes`]): the rollback rows of its later segments
    /// are the executor's, and hold its last one only.
    ///
    /// [`Executor::copy_passes`]: crate::executor::Executor::copy_passes
    pub(crate) copy_pass: u64,
    pub(crate) mtp: Option<MtpState>,
    pub(crate) control: Control,
    /// Host shadow of the pooled indexer blocks.
    pub(crate) blocks: u32,
    pub(crate) graphs: GraphCache<u64>,
    /// `DeviceLoraPlan::steering_graph_identity` of the steered target
    /// graphs in `graphs` (`steer_graph_identity_`, Gufo #2070): their
    /// launches bake its terms.
    pub(crate) steer_graph_identity: u64,
    pub(crate) rollback: Vec<RollbackRow>,
    /// The chained recurrent state (Gufo #1459): what the state and history
    /// in memory lack, which every reader but a chained decode pass applies
    /// first ([`Session::materialize_gdn`]).
    pub(crate) chain: k::GdnChain,
    /// Every linear layer's ring of chained update rows, [`gdn_ring_floats`]
    /// each in layer order; allocated by the first chained pass.
    pub(crate) gdn_ring: Option<DeviceBuffer<f32>>,
    /// Every linear layer's rollback table of the fused launch
    /// ([`GDN_TABLE_STRIDE`] bytes each, host-visible), which its launcher
    /// writes from the host; allocated with the ring.
    pub(crate) gdn_tables: Option<DeviceBuffer<u8>>,
    pub(crate) mutation_epoch: u64,
    pub(crate) cancelled: bool,
    cancel: Option<Cancel>,
    pub(crate) allocated_bytes: usize,
    /// Image positions and embeddings of the current request.
    pub(crate) vision: VisionInput,
    pub(crate) compress_ratio: u32,
    /// The snapshots that borrow this session's rows, from the first on.
    pub(crate) snapshots: OnceLock<Arc<Registry>>,
    /// Dynamic YaRN: the factor the session's cached keys are rotated with
    /// (1: native), and the rope constants its launches use for it.
    pub(crate) yarn_factor: f32,
    pub(crate) yarn_rope: crate::rope_scaling::YarnRope,
    /// The request adapter plan of this session's target passes (`lora_`,
    /// Gufo #1538); `None` runs stock. A pass borrows it while it runs.
    pub(crate) lora: Option<gufo_lora::device::DeviceLoraPlan>,
}

/// Whether a session's request was cancelled; asked at forward, layer and
/// snapshot-copy boundaries.
pub type Cancel = Arc<dyn Fn() -> bool + Send + Sync>;

impl Session {
    /// The session's declared state ([`declare_session_state`]), allocated
    /// on `stream` and cleared before it returns: K and V take pages as
    /// positions are written ([`Session::ensure_kv`]).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        stream: &Stream,
        owner: u64,
        c: &Config,
        max_context: u32,
        max_batch: u32,
        kept_rows: u32,
        mtp_enabled: bool,
        draft: Option<DraftTableShape>,
    ) -> Result<Self, String> {
        let index_capacity = indexer_capacity(c, max_batch, max_context);
        let layout =
            declare_session_state(c, max_context, max_batch, kept_rows, mtp_enabled, draft)?;
        let mut state =
            SessionState::create(stream, &layout.declaration, true).map_err(|e| e.to_string())?;
        let bytes = state.allocated_bytes() + CONTROL_BYTES;
        fn take<T: DeviceCopy>(
            state: &mut SessionState,
            id: StateBufferId,
        ) -> Result<DeviceBuffer<T>, String> {
            state.take(id).map_err(|e| e.to_string())
        }
        let attention_state =
            |state: &mut SessionState, ids: AttentionIds| -> Result<AttentionState, String> {
                Ok(AttentionState {
                    k_cache: take(state, ids.k)?,
                    v_cache: take(state, ids.v)?,
                    index_k: take(state, ids.index_k)?,
                    block_k: take(state, ids.block_k)?,
                })
            };
        let mut linear = Vec::with_capacity(c.num_layers as usize);
        let mut attention = Vec::with_capacity(c.num_layers as usize);
        for ids in &layout.layers {
            match *ids {
                LayerIds::Linear { conv, state: recurrent } => {
                    linear.push(Some(LinearState {
                        conv_state: take(&mut state, conv)?,
                        state: take(&mut state, recurrent)?,
                    }));
                    attention.push(None);
                }
                LayerIds::Attention(ids) => {
                    linear.push(None);
                    attention.push(Some(attention_state(&mut state, ids)?));
                }
            }
        }
        let ple_history = layout.ple_history.map(|id| take(&mut state, id)).transpose()?;
        let mtp = match layout.mtp {
            Some(ids) => {
                let draft = match ids.draft {
                    Some((rows, table_ids)) => Some(DraftTable {
                        rows: take(&mut state, rows)?,
                        ids: stream
                            .zeroed_indices_with(
                                take(&mut state, table_ids)?,
                                IndexSpec::below(c.vocab_size).padded().signed(),
                            )
                            .map_err(|e| e.to_string())?,
                        host: PinnedBuffer::zeroed(DRAFT_VOCAB_EXTRA_ROWS as usize)
                            .map_err(|e| e.to_string())?,
                        table_rows: DRAFT_VOCAB_EXTRA_ROWS,
                        extension: 0,
                    }),
                    None => None,
                };
                Some(MtpState {
                    attention: attention_state(&mut state, ids.attention)?,
                    blocks: 0,
                    h: take(&mut state, ids.h)?,
                    target_hidden: take(&mut state, ids.target_hidden)?,
                    position: 0,
                    residual_valid: false,
                    draft,
                })
            }
            None => None,
        };
        // Every buffer was cleared and synchronized as the state was
        // created; the draft table's IDs were zeroed on this stream.
        stream.synchronize().map_err(|e| e.to_string())?;
        Ok(Self {
            owner,
            mtp_enabled,
            max_context,
            index_capacity,
            position: 0,
            linear,
            attention,
            ple_history,
            ngram: NgramHistory::default(),
            ngram_snapshots: Vec::new(),
            ngram_counters: Arc::default(),
            spec_base: 0,
            spec_tokens: 0,
            copy_pass: 0,
            mtp,
            control: Control::new(stream, c, max_context).map_err(|e| e.to_string())?,
            blocks: 0,
            graphs: GraphCache::new(),
            steer_graph_identity: 0,
            rollback: Vec::new(),
            chain: k::GdnChain::default(),
            gdn_ring: None,
            gdn_tables: None,
            mutation_epoch: 0,
            cancelled: false,
            cancel: None,
            allocated_bytes: bytes,
            vision: VisionInput::default(),
            compress_ratio: c.compress_ratio,
            snapshots: OnceLock::new(),
            yarn_factor: 1.0,
            yarn_rope: crate::rope_scaling::YarnRope::default(),
            lora: None,
        })
    }

    /// Copies out every borrowed row that a write keeping only `position`
    /// trunk and `mtp_position` draft rows would overwrite
    /// (`PreserveSnapshots`).
    pub(crate) fn preserve(&self, position: u32, mtp_position: u32) -> Result<(), String> {
        let Some(registry) = self.snapshots.get() else {
            return Ok(());
        };
        let ratio = self.compress_ratio.max(1);
        registry.preserve(Keep {
            position,
            mtp_position,
            blocks: self.blocks.min(position / ratio),
            mtp_blocks: self.mtp.as_ref().map_or(0, |m| m.blocks.min(mtp_position / ratio)),
        })
    }

    /// Backs the K/V rows of trunk positions below `trunk_end` and MTP
    /// positions below `mtp_end`, plus a tile of rows past each, before they
    /// are written or read, and asks the page pool's thread to map further
    /// ahead (`EnsureKv`). Every K/V writer calls it first, cache restores
    /// included. Lock-free once the rows are backed; an error when no memory
    /// is left.
    pub(crate) fn ensure_kv(&self, trunk_end: u32, mtp_end: u32) -> Result<(), String> {
        let ensure = |cache: &AttentionState, end: u32| -> Result<(), String> {
            for buffer in [&cache.k_cache, &cache.v_cache] {
                if let Some(region) = buffer.state_region() {
                    region
                        .ensure(end as usize + KV_TILE_ROWS)
                        .map_err(|e| format!("K/V rows: {e}"))?;
                    region.map_ahead(end as usize + KV_AHEAD_ROWS);
                }
            }
            // Pooled keys stay backed whole.
            if let Some(region) = cache.block_k.state_region() {
                region.ensure(region.shape().rows).map_err(|e| format!("pooled key rows: {e}"))?;
            }
            Ok(())
        };
        for cache in self.attention.iter().flatten() {
            ensure(cache, trunk_end)?;
        }
        if let Some(mtp) = &self.mtp {
            ensure(&mtp.attention, mtp_end)?;
        }
        Ok(())
    }

    /// Asks the page pool to back the rows [`Session::ensure_kv`] would,
    /// without waiting (`MapKvAhead`, Gufo #1308).
    pub(crate) fn map_kv_ahead(&self, trunk_end: u32, mtp_end: u32) {
        let ahead = |cache: &AttentionState, end: u32| {
            for buffer in [&cache.k_cache, &cache.v_cache] {
                if let Some(region) = buffer.state_region() {
                    region.map_ahead(end as usize + KV_AHEAD_ROWS);
                }
            }
        };
        for cache in self.attention.iter().flatten() {
            ahead(cache, trunk_end);
        }
        if let Some(mtp) = &self.mtp {
            ahead(&mtp.attention, mtp_end);
        }
    }

    /// Before rows `[first, end)` of the trunk's K/V (the predictor's with
    /// `draft`) and blocks `[first_block, end_block)` of its pooled keys are
    /// written: pages of them that a checkpoint or another session shares
    /// become the session's own, copied where they hold rows below `kept`
    /// (blocks below `kept_block`) and cleared otherwise (`UnshareKv`, Gufo
    /// #1308; [`gufo_mem::Region::prepare_write`]). Then the replaced pages
    /// reach the device and get their copies: one settle for every buffer,
    /// two atomic reads when nothing waits for one, before the write
    /// launches. One atomic read per buffer when nothing in it can be
    /// shared.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn unshare_kv(
        &self,
        draft: bool,
        first: u32,
        end: u32,
        kept: u32,
        first_block: u32,
        end_block: u32,
        kept_block: u32,
    ) -> Result<(), String> {
        let error = |e: gufo_mem::RegionError| format!("Flash-Next state page copy failed: {e}");
        let caches: Vec<&AttentionState> = if draft {
            self.mtp.iter().map(|mtp| &mtp.attention).collect()
        } else {
            self.attention.iter().flatten().collect()
        };
        let mut settle = None;
        for cache in caches {
            for buffer in [&cache.k_cache, &cache.v_cache] {
                if let Some(region) = buffer.state_region() {
                    region
                        .prepare_write(first as usize, end as usize, kept as usize)
                        .map_err(error)?;
                    settle.get_or_insert_with(|| region.clone());
                }
            }
            if let Some(region) = cache.block_k.state_region() {
                region
                    .prepare_write(first_block as usize, end_block as usize, kept_block as usize)
                    .map_err(error)?;
                settle.get_or_insert_with(|| region.clone());
            }
        }
        // Replaced pages reach the device, and get their copies, only now:
        // one barrier for every buffer of the device.
        match settle {
            Some(region) => region.settle_remaps().map_err(error),
            None => Ok(()),
        }
    }

    pub fn position(&self) -> u32 {
        self.position
    }

    pub fn max_context(&self) -> u32 {
        self.max_context
    }

    pub fn mtp_enabled(&self) -> bool {
        self.mtp_enabled
    }

    pub fn mutation_epoch(&self) -> u64 {
        self.mutation_epoch
    }

    /// The trunk rows an MTP session keeps for the draft block, `None`
    /// without one: the session's own count, whatever width the executor
    /// verifies now.
    pub(crate) fn kept_rows(&self, c: &Config) -> Option<u32> {
        let rows = |mtp: &MtpState| (mtp.target_hidden.len() / c.hc_dim() as usize) as u32;
        self.mtp.as_ref().filter(|_| self.mtp_enabled).map(rows)
    }

    /// Replaces the cancellation check and clears an earlier cancellation
    /// (`SetCancellationCheck`).
    pub fn set_cancellation_check(&mut self, check: Option<Cancel>) {
        self.cancelled = false;
        self.cancel = check;
    }

    /// Encodes the images among the next `n` tokens before a forward
    /// injects them (`VisionInput::prepare`), outside any graph capture.
    pub(crate) fn prepare_vision(&mut self, n: u32) -> Result<(), String> {
        let cancel = self.cancel.clone();
        let check = cancel.as_deref().map(|c| c as &dyn Fn() -> bool);
        self.vision.prepare(self.position, n, check).map_err(|e| e.message().to_string())
    }

    /// Asks the check once more unless cancelled already
    /// (`CheckCancellation`); a cancelled session stays cancelled.
    pub fn check_cancelled(&mut self) -> bool {
        if !self.cancelled
            && let Some(check) = &self.cancel
        {
            self.cancelled = check();
        }
        self.cancelled
    }

    /// [`check_cancelled`](Self::check_cancelled) inside a forward body run
    /// on `stream`. A graph replay's validation runs the body record-only
    /// after the launch, when the step already ran: Gufo's replay runs no
    /// body, so only the forward's check before the launch applies, and a
    /// cancellation seen during validation is left to the next step.
    pub(crate) fn check_cancelled_in(&mut self, stream: &Stream) -> bool {
        !stream.is_validating() && self.check_cancelled()
    }

    /// Whether a check reported cancellation (`Cancelled`).
    pub fn cancelled(&self) -> bool {
        self.cancelled
    }

    /// Whether the request is cancelled, asking the check without recording
    /// it (for read-only callers such as a snapshot capture).
    pub fn cancellation_requested(&self) -> bool {
        self.cancelled || self.cancel.as_ref().is_some_and(|check| check())
    }

    /// Asks the check without recording the answer, for readers of an idle
    /// session.
    pub(crate) fn peek_cancelled(&self) -> bool {
        self.cancelled || self.cancel.as_ref().is_some_and(|check| check())
    }

    /// Device bytes of the state, rollback rows included.
    pub fn allocated_bytes(&self) -> usize {
        self.allocated_bytes + self.rollback.iter().map(|r| r.buffer.len() * 4).sum::<usize>()
    }

    /// Drops every token; the next forward starts at position 0. Borrowed
    /// rows stay until that forward would overwrite them. With
    /// `reuse_scratch` a speculative session (MTP or DFlash2) keeps its
    /// rollback rows: the next verification overwrites them, and their stable
    /// addresses keep its graphs, which would otherwise be allocated and
    /// recorded again (two verifier graphs and their rollback rows per
    /// request; `Reset`).
    pub fn reset(&mut self, stream: &Stream, reuse_scratch: bool) -> Result<(), HipError> {
        // The state is cleared below.
        self.chain.discard();
        if !reuse_scratch {
            self.trim_rollback(0);
        }
        self.position = 0;
        self.spec_tokens = 0;
        self.ngram.reset();
        if let Some(mtp) = &mut self.mtp {
            mtp.position = 0;
            mtp.residual_valid = false;
            mtp.blocks = 0;
        }
        for l in self.linear.iter_mut().flatten() {
            stream.fill_bytes(l.conv_state.as_mut_slice(), 0)?;
            stream.fill_bytes(l.state.as_mut_slice(), 0)?;
        }
        self.blocks = 0;
        if let Some(history) = &mut self.ple_history {
            stream.fill_bytes(history.as_mut_slice(), 0)?;
        }
        Ok(())
    }

    /// Releases rollback rows from `depth` on; graphs that captured one are
    /// captured again (the graph cache sees the freed buffers). Every caller
    /// clears or overwrites the recurrent state: its chain goes.
    pub(crate) fn trim_rollback(&mut self, depth: u32) {
        self.chain.discard();
        self.rollback.truncate(depth as usize);
        self.ngram_snapshots.truncate(depth as usize);
    }

    /// Allocates rollback rows up to `depth` (`EnsureRollback`).
    pub(crate) fn ensure_rollback(
        &mut self,
        stream: &Stream,
        c: &Config,
        depth: u32,
        max_verify: u32,
    ) -> Result<(), String> {
        if depth as usize <= self.rollback.len() {
            return Ok(());
        }
        if depth >= max_verify || depth > ROLLBACK_ROWS || self.spec_tokens != 0 {
            return Err("invalid rollback allocation depth".into());
        }
        self.ngram_snapshots.resize(depth as usize, NgramHistory::default());
        for row in self.rollback.len() as u32..depth {
            self.rollback.push(RollbackRow::new(stream, c, row)?);
        }
        Ok(())
    }

    /// Whether the recurrent state or history in memory lacks chained work:
    /// a reader that cannot apply it ([`materialize_gdn`](Self::materialize_gdn))
    /// refuses the session.
    pub(crate) fn gdn_deferred(&self) -> bool {
        self.chain.deferred()
    }

    /// Allocates the ring and rollback tables of the chained passes once
    /// (`AllocateGdnRing`, `UploadRollbackTable`). Like Gufo's, they are
    /// not part of the declared state: every session that decodes has them.
    pub(crate) fn ensure_gdn_ring(&mut self, stream: &Stream, c: &Config) -> Result<(), String> {
        if self.gdn_ring.is_some() && self.gdn_tables.is_some() {
            return Ok(());
        }
        let layers = self.linear.iter().flatten().count();
        let ring = alloc::<f32>(stream, layers * gdn_ring_floats(c))
            .map_err(|e| format!("recurrent chain allocation: {e}"))?;
        let tables = stream
            .alloc_managed::<u8>(layers * GDN_TABLE_STRIDE)
            .map_err(|e| format!("rollback table allocation: {e}"))?;
        self.gdn_ring = Some(ring);
        self.gdn_tables = Some(tables);
        Ok(())
    }

    /// Copies the history a chained verification's rollback left into
    /// memory and keeps the chain's update rows (a batched decode pass
    /// that chains on, Gufo #1550: the C++ launch reads that history from
    /// its rollback row, `GdnBatchItem::conv_history`). The session must
    /// be idle.
    pub(crate) fn materialize_gdn_history(
        &mut self,
        stream: &Stream,
        c: &Config,
    ) -> Result<(), String> {
        let conv = self.chain.take_conv()?;
        if conv == 0 {
            return Ok(());
        }
        let row = self
            .rollback
            .get(conv as usize - 1)
            .ok_or("chained history without its rollback row")?;
        let conv_len = (c.ssm_conv_kernel as usize - 1) * c.ssm_conv_channels() as usize;
        for (il, l) in self.linear.iter_mut().enumerate() {
            let Some(l) = l else { continue };
            let (conv_at, _) = row.layers[il].ok_or("rollback row of a linear layer")?;
            stream
                .copy(row.buffer.slice(conv_at..conv_at + conv_len), l.conv_state.as_mut_slice())
                .map_err(|e| format!("conv rollback: {e}"))?;
        }
        Ok(())
    }

    /// Applies the chained work to the recurrent state and history in
    /// memory and synchronizes `stream` (`MaterializeGdn`): the chain's
    /// update rows (`apply_gdn_chains`), then the history a chained
    /// verification's rollback left. Every reader of them but a chained
    /// decode pass calls it first: prefill, wide and checkpointed passes,
    /// batches, snapshots and cache captures. Refused while a chained
    /// verification waits for its rollback. The session must be idle.
    pub(crate) fn materialize_gdn(&mut self, stream: &Stream, c: &Config) -> Result<(), String> {
        let Some(apply) = self.chain.take()? else {
            return Ok(());
        };
        if apply.rows != 0 {
            let ring = self.gdn_ring.as_ref().ok_or("chained recurrent state without its ring")?;
            let ring_len = gdn_ring_floats(c);
            let mut states = Vec::new();
            let mut rings = Vec::new();
            for (i, l) in self.linear.iter_mut().flatten().enumerate() {
                states.push(l.state.as_mut_slice());
                rings.push(ring.slice(i * ring_len..(i + 1) * ring_len));
            }
            let layers = states.len() as u32;
            crate::routes::launched(
                k::apply_gdn_chains(
                    stream,
                    &mut states,
                    &rings,
                    layers,
                    apply.start,
                    apply.rows,
                    c.ssm_num_k_heads,
                    c.ssm_num_v_heads,
                ),
                "recurrent chain",
            )
            .map_err(|e| e.to_string())?;
        }
        if apply.conv != 0 {
            let row = self
                .rollback
                .get(apply.conv as usize - 1)
                .ok_or("chained history without its rollback row")?;
            let conv_len = (c.ssm_conv_kernel as usize - 1) * c.ssm_conv_channels() as usize;
            for (il, l) in self.linear.iter_mut().enumerate() {
                let Some(l) = l else { continue };
                let (conv_at, _) = row.layers[il].ok_or("rollback row of a linear layer")?;
                stream
                    .copy(
                        row.buffer.slice(conv_at..conv_at + conv_len),
                        l.conv_state.as_mut_slice(),
                    )
                    .map_err(|e| format!("conv rollback: {e}"))?;
            }
        }
        stream.synchronize().map_err(|e| format!("recurrent chain: {e}"))
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        // Snapshots may outlive the session: copy out the rows they borrow,
        // so its buffers are freed. A failure is recorded in the registry,
        // whose snapshots then refuse their rows.
        if let Some(registry) = self.snapshots.get() {
            let _ = registry.preserve(Keep::default());
        }
    }
}

#[cfg(test)]
mod tests {
    use gufo_mem::{StateBytes, StateKind};

    use super::*;
    use crate::config::tests_support::flash_next;

    /// The model's decode passes chain their recurrent state (the fused
    /// launch takes its geometry, one `apply_gdn_chains` its linear layers),
    /// and each rollback table is pointer-aligned in its stride.
    #[test]
    fn flash_next_decode_chains_its_recurrent_state() {
        let c = flash_next();
        assert!(chains_gdn(&c));
        const {
            assert!(
                GDN_TABLE_STRIDE >= k::GDN_PENDING_TABLE_BYTES
                    && GDN_TABLE_STRIDE.is_multiple_of(8)
            )
        };
        assert_eq!(gdn_ring_floats(&c), 24 * (16 * 128 + 48 * 130));
        let mut other = c.clone();
        other.ssm_conv_kernel = 3;
        assert!(!chains_gdn(&other), "a geometry the fused launch declines chained");
    }

    /// The declared state holds exactly the bytes the sessions allocated and
    /// the hand-written size counted before (Gufo #1333 keeps them
    /// byte-identical), Gufo's control block apart; only the K/V is context
    /// state, and the pooled keys are backed whole.
    #[test]
    fn declared_state_counts_what_sessions_allocate() {
        let c = flash_next();
        let attention = (c.num_layers / c.full_attention_interval) as usize;
        let linear = c.num_layers as usize - attention;
        let conv = (c.ssm_conv_kernel as usize - 1) * c.ssm_conv_channels() as usize;
        let state = c.ssm_num_v_heads as usize * (c.ssm_head_dim as usize).pow(2);
        let ple = c.ple_conv_history() as usize * c.hc_dim() as usize;
        let hc = c.hc_dim() as usize;
        for context in [1u32, 1000, 4096, 65_537, 262_144] {
            let batch = 4224.min(context);
            let table = DraftTableShape { row_bytes: 5120, capacity: 3000 };
            for (mtp, draft) in [(false, None), (true, None), (true, Some(table))] {
                let speculative = if mtp { 8 } else { 1 };
                let layout =
                    declare_session_state(&c, context, batch, speculative, mtp, draft).unwrap();
                let d = &layout.declaration;
                let kv = 2 * context as usize * c.attention_kv_dim() as usize * 2;
                let index = indexer_capacity(&c, batch, context) as usize
                    * c.indexer_head_dim as usize
                    * 4
                    + (context / c.compress_ratio + 1) as usize * c.indexer_head_dim as usize * 2;
                let draft_bytes = draft.map_or(0, |shape: DraftTableShape| {
                    DRAFT_VOCAB_EXTRA_ROWS as usize * shape.row_bytes
                        + TAIL
                        + shape.capacity as usize * 4
                });
                let extra = if mtp {
                    kv + index + (speculative as usize + 1) * hc * 4 + draft_bytes
                } else {
                    0
                };
                let expected =
                    (linear * conv + ple + linear * state) * 4 + attention * (kv + index) + extra;
                assert_eq!(d.bytes(StateBytes::Size), expected, "context {context}");
                let kv_buffers = attention + usize::from(mtp);
                assert_eq!(d.context_bytes(StateBytes::Size), kv_buffers * kv);
                let count = |kind| d.buffers().iter().filter(|b| b.kind == kind).count();
                assert_eq!(count(StateKind::Context), 2 * kv_buffers);
                assert_eq!(count(StateKind::Whole), kv_buffers);
                assert_eq!(d.margin_tokens(), KV_TILE_ROWS);
            }
        }
    }
}
