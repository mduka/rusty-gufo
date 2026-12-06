//! incoai's DFlash2 drafter of Qwen3.8 Flash-Next (`dflash2.{hpp,cpp}`,
//! `--speculative dflash2 --dflash-model PATH`), the Q4_K_M GGUF of
//! incoai/Qwen3.8-Flash-Next-DFlash2-GGUF.
//!
//! Context: each committed token's five target features (the four-stream
//! mean of the residual entering target layers 6, 16, 26, 36 and 46: the
//! completed outputs of layers 5..45; the executor's DFlash2 features)
//! become `c = rms_norm(fc . f)`, and every drafter layer keeps
//! `K = rope(k_norm(W_k c))` and `V = W_v c` in a ring of the last
//! [`WINDOW`] positions. A block `[anchor, mask x 7]` at positions
//! `pos..pos + 7` runs five layers (non-causal attention over the context
//! window and the block, each sublayer wrapped in a two-tap grouped dynamic
//! convolution over the block rows), and the candidate selector walks the
//! target head's top 16 of each row with the predecessor/successor
//! codebooks' transition scores. The kernels are the Inkling 2 Mini
//! drafter's at Flash-Next's widths (`kernels/rocm/dflash2.hip`).
//!
//! The kernels, their arguments and order and the host arithmetic are
//! `dflash2.cpp`'s. Differences:
//! - The ids `Top16OfList` writes reach the codebook gathers and `Select`
//!   through `d2_bound_ids` (an id outside the vocabulary becomes 0): a row
//!   with fewer than 16 non-NaN rescored values gets 0x7fffffff, which the
//!   C++ `DequantRows256` reads as a row. Finite activations never produce
//!   one.
//! - A session's draft vocabulary table lives on the host
//!   ([`State::set_table`]); a proposal uploads the tables of its sessions
//!   into one device buffer instead of keeping one per session.
//! - A session's state is one allocation per ring and region instead of
//!   one `hipMalloc`, its cached window's header sits in front of the
//!   restored rows (the continuation component's own layout), and no event
//!   marks the stored rows: captures read them under the model's lock after
//!   synchronizing its stream (Gufo #1607's `AwaitStored`).

use std::path::Path;
use std::sync::Arc;

use gufo_core::gguf::{Gguf, Value};
use gufo_hip::{
    DeviceBuffer, DeviceCopy, DeviceIndices, DeviceSlice, DeviceSliceMut, DeviceTensor, F16,
    GgmlType, IndexSpec, Launch, LaunchError, MappedFile, Pending, PinnedBuffer, Placement,
    QuantSlice, Stream, StreamFence, WeightLoader,
};
use gufo_qwen38_flash_next_kernels::{self as k, dflash2 as d2};

use crate::device::DeviceModel;

/// Drafter layers, proposals per block, block rows, sessions per proposal
/// batch and candidates per proposal (`Dflash2::kLayers`, `kMaxDraft`,
/// `kBlock`, `kMaxSessions`, `kTopK`).
pub const LAYERS: usize = d2::LAYERS;
pub const MAX_DRAFT: usize = 7;
pub const BLOCK: usize = d2::BLOCK;
pub const MAX_SESSIONS: usize = 8;
pub const TOP_K: usize = d2::TOP_K;
/// Context positions a block row attends to (the trained window).
pub const WINDOW: usize = 2048;
/// Ring rows per layer: the window plus the widest commit.
pub const RING_ROWS: usize = WINDOW + 64;
/// Features per committed row (F16).
pub const FEATURE_VALUES: usize = d2::FEAT;
/// Rows of a session's draft vocabulary table.
pub const TABLE_ROWS: usize = d2::TABLE_ROWS;
/// The target layers whose inputs are the features (`TargetLayers`).
pub const TARGET_LAYERS: [u32; 5] = [6, 16, 26, 36, 46];
/// A cached context window (a continuation component): its header, then
/// [`WINDOW`] rows of encoded context (F16 `[WINDOW][2560]`), the first
/// `rows` of them valid, ending at position `end` (`WindowHeader`).
pub const WINDOW_MAGIC: u32 = 0x3257_4644; // "DFW2"
pub const WINDOW_HEADER_BYTES: usize = 64;
pub const WINDOW_ROW_BYTES: usize = d2::EMBD * 2;
pub const WINDOW_BYTES: usize = WINDOW_HEADER_BYTES + WINDOW * WINDOW_ROW_BYTES;

const E: usize = d2::EMBD;
const E32: u32 = E as u32;
const KV: usize = d2::KV;
const KV32: u32 = KV as u32;
const S: usize = MAX_SESSIONS;
/// Block rows of a full batch.
const R: usize = S * BLOCK;
/// Rows per context GEMV pass (`kInjectRows`). The GEMVs pick kernels by
/// row count (Q4_K rounds differently above 16 rows, Q2_K above 8), and a
/// position's row comes from a prompt pass, a decode commit (1..8 rows) or
/// a restored window: at most 8 rows per pass round every row as a commit
/// does, so the context, and a seeded request's drafts, do not depend on
/// how its rows arrived.
const INJECT_ROWS: usize = 8;
/// One session's attention split workspace (`kAttnWs`).
const ATTN_WS: usize = d2::attn_ws_floats(d2::ATTN_SPLITS);
/// Positions the kernels take (below 2^30).
const POS_BOUND: u32 = 1 << 30;
/// 2^24, the unit of the selector's masses.
const MASS_UNITS: f32 = (1u32 << 24) as f32;

const _: () = assert!(d2::FEAT == FEATURE_VALUES && WINDOW_BYTES == 64 + 2048 * 5120);

fn fail<T>(why: impl std::fmt::Display) -> Result<T, String> {
    Err(format!("flash-next dflash2: {why}"))
}

fn run(result: Result<Launch, LaunchError>, what: &'static str) -> Result<(), String> {
    crate::routes::launched(result, what).map_err(|e| format!("flash-next dflash2: {e}"))
}

fn u32_of(v: usize, what: &str) -> Result<u32, String> {
    u32::try_from(v).or_else(|_| fail(format!("{what} out of range")))
}

fn alloc<T: DeviceCopy>(stream: &Stream, len: usize) -> Result<DeviceBuffer<T>, String> {
    stream.alloc_persistent::<T>(len.max(1)).map_err(|e| {
        format!(
            "flash-next dflash2: cannot allocate {} bytes of device memory: {e}",
            len * size_of::<T>()
        )
    })
}

/// Signed (`int32`) indices below `bound`, zeroed.
fn indices(stream: &Stream, len: usize, bound: u32) -> Result<DeviceIndices, String> {
    let buffer = alloc::<u32>(stream, len)?;
    stream
        .zeroed_indices_with(buffer, IndexSpec::below(bound).signed())
        .map_err(|e| format!("flash-next dflash2: indices: {e}"))
}

fn pinned(len: usize) -> Result<PinnedBuffer<u32>, String> {
    PinnedBuffer::zeroed(len).map_err(|e| format!("flash-next dflash2: pinned: {e}"))
}

/// Disjoint views of the first `count` blocks of `n` values of `s`.
fn blocks<T>(mut s: DeviceSliceMut<'_, T>, n: usize, count: usize) -> Vec<DeviceSliceMut<'_, T>> {
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let (head, rest) = s.split_at(n);
        out.push(head);
        s = rest;
    }
    out
}

/// A cached window's header (`WindowHeader`): `rows` valid rows ending at
/// position `end`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct WindowHeader {
    pub rows: u32,
    pub end: u64,
}

impl WindowHeader {
    /// The 64 bytes of the C++ struct: magic, rows, end, reserved zeros.
    pub fn encode(&self) -> [u8; WINDOW_HEADER_BYTES] {
        let mut out = [0u8; WINDOW_HEADER_BYTES];
        out[0..4].copy_from_slice(&WINDOW_MAGIC.to_le_bytes());
        out[4..8].copy_from_slice(&self.rows.to_le_bytes());
        out[8..16].copy_from_slice(&self.end.to_le_bytes());
        out
    }

    /// The header of `bytes`; `None` without the magic (no window).
    pub fn decode(bytes: &[u8]) -> Option<Self> {
        let word = |at: usize| bytes.get(at..at + 4)?.try_into().ok().map(u32::from_le_bytes);
        if word(0)? != WINDOW_MAGIC {
            return None;
        }
        let end = u64::from_le_bytes(bytes.get(8..16)?.try_into().ok()?);
        Some(Self { rows: word(4)?, end })
    }
}

/// One session's context (`Dflash2::State`): the K/V rings of the five
/// layers (F16 `[RING_ROWS][1024]`, position p at row p % RING_ROWS), the
/// encoded context rows they came from (F16 `[RING_ROWS][2560]`, the same
/// rows; a cached window), and the committed positions they hold:
/// `[first, valid)`, of which the last [`WINDOW`] count. `restore` receives
/// a cached window (its header, then its rows); `pending` of its rows,
/// ending at position `pending_end`, replace the context before the next
/// use ([`Dflash2::rebuild`]). `table`: the first `table_count` head rows of
/// the session's draft vocabulary table. `stored` completes after the
/// context rows queued last ([`State::await_stored`]).
pub struct State {
    k: Vec<DeviceBuffer<F16>>,
    v: Vec<DeviceBuffer<F16>>,
    ctx: DeviceBuffer<F16>,
    restore: DeviceBuffer<u8>,
    pub first: usize,
    pub valid: usize,
    pub pending: usize,
    pub pending_end: usize,
    table: Vec<u32>,
    table_count: usize,
    stored: StreamFence,
}

impl State {
    /// Device bytes of one session's state (`StateBytes`).
    pub const fn bytes() -> usize {
        LAYERS * 2 * RING_ROWS * KV * 2 + (RING_ROWS + WINDOW) * WINDOW_ROW_BYTES + TABLE_ROWS * 4
    }

    /// Whether a proposal at `pos` has its context (`Ready`).
    pub fn ready(&self, pos: usize) -> bool {
        pos > 0 && self.valid == pos
    }

    /// The positions before `pos` stay; later rows are forgotten
    /// (`Truncate`).
    pub fn truncate(&mut self, pos: usize) {
        if pos >= self.valid {
            return;
        }
        self.valid = pos;
        self.first = self.first.min(pos);
    }

    /// No context, starting again at `pos`.
    pub fn restart(&mut self, pos: usize) {
        self.first = pos;
        self.valid = pos;
        self.pending = 0;
    }

    /// The table's rows from `at` become `ids` (`at + ids.len()` at most
    /// [`TABLE_ROWS`]); the table then ends there (`SetTable`).
    pub fn set_table(&mut self, at: usize, ids: &[i32]) -> Result<(), String> {
        if at + ids.len() > TABLE_ROWS || ids.iter().any(|&id| id < 0) {
            return fail("table overflow");
        }
        for (slot, &id) in self.table[at..].iter_mut().zip(ids) {
            *slot = id as u32;
        }
        self.table_count = at + ids.len();
        Ok(())
    }

    pub fn table_count(&self) -> usize {
        self.table_count
    }

    /// Waits on the host until the context rows queued so far are written
    /// (`AwaitStored`, Gufo #1607). Readers beside the passes (cache
    /// captures) wait for these rows alone instead of the stream they were
    /// queued on, which another session's pass may be using.
    pub fn await_stored(&self) -> Result<(), String> {
        if self.stored.stream().is_none() {
            return Ok(());
        }
        self.stored.synchronize().map(|_| ()).map_err(|e| format!("DFlash2 context wait: {e}"))
    }

    /// The window of the live context (`LiveWindow`): its header and the
    /// (up to two) byte ranges of its rows in the ring, oldest first.
    pub fn live_window(&self) -> (WindowHeader, [std::ops::Range<usize>; 2]) {
        let lo = self.first.max(self.valid.saturating_sub(WINDOW));
        let rows = self.valid.saturating_sub(lo);
        let r0 = lo % RING_ROWS;
        let head = rows.min(RING_ROWS - r0);
        let header = WindowHeader { rows: rows as u32, end: self.valid as u64 };
        let ranges = [
            r0 * WINDOW_ROW_BYTES..(r0 + head) * WINDOW_ROW_BYTES,
            0..(rows - head) * WINDOW_ROW_BYTES,
        ];
        (header, ranges)
    }

    /// The ring of encoded context rows as bytes.
    pub fn context_bytes(&self) -> Option<DeviceSlice<'_, u8>> {
        self.ctx.as_slice().cast::<u8>()
    }

    /// The restore buffer: a cached window's header and rows.
    pub fn restore_bytes(&self) -> DeviceSlice<'_, u8> {
        self.restore.as_slice()
    }

    pub fn restore_bytes_mut(&mut self) -> DeviceSliceMut<'_, u8> {
        self.restore.as_mut_slice()
    }
}

/// A proposal request (`Dflash2::Request`): up to `n` (at most
/// [`MAX_DRAFT`]) drafts after `anchor`, the token at position `pos` (the
/// state's `valid`). Greedy: the selector's argmax path; `sampled`: each
/// draft is drawn from the selector's distribution over the 16 candidates
/// (temperature, top-p, min-p) with the uniforms `u`, and the exact
/// proposal (candidate ids and 2^24-unit masses, summing to 2^24) comes
/// back for rejection sampling. `subset`: the candidates come from the
/// draft vocabulary (the target's prefix and the session's table) instead
/// of the whole head; a batch scores the whole head unless every request
/// may take the subset. `top` is each position's largest candidate
/// probability, fixed before its draw: a sampled width may depend on it but
/// not on `confidence` (the drawn token's), or the verified tokens stop
/// following the target.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Request {
    pub anchor: i32,
    pub pos: usize,
    pub n: usize,
    pub sampled: bool,
    pub subset: bool,
    /// A grammar constrains the request: `ids` and `mass` are read back for
    /// greedy drafts too.
    pub constrained: bool,
    pub temperature: f32,
    pub top_p: f32,
    pub min_p: f32,
    pub u: [f32; MAX_DRAFT],
    /// Independent uniforms for a draft the grammar refuses
    /// ([`crate::dflash2_policy::fit_block`]).
    pub redraw: [f32; MAX_DRAFT],
    pub tokens: [i32; MAX_DRAFT],
    pub confidence: [f32; MAX_DRAFT],
    pub top: [f32; MAX_DRAFT],
    pub ids: [[i32; TOP_K]; MAX_DRAFT],
    pub mass: [[u32; TOP_K]; MAX_DRAFT],
}

impl Default for Request {
    fn default() -> Self {
        Self {
            anchor: 0,
            pos: 0,
            n: 0,
            sampled: false,
            subset: false,
            constrained: false,
            temperature: 1.0,
            top_p: 1.0,
            min_p: 0.0,
            u: [0.0; MAX_DRAFT],
            redraw: [0.0; MAX_DRAFT],
            tokens: [0; MAX_DRAFT],
            confidence: [0.0; MAX_DRAFT],
            top: [0.0; MAX_DRAFT],
            ids: [[0; TOP_K]; MAX_DRAFT],
            mass: [[0; TOP_K]; MAX_DRAFT],
        }
    }
}

/// A K-quant weight matrix of the Q4_K_M recipe (Q4_K or Q6_K; `Mat`).
struct Mat {
    w: DeviceTensor<u8>,
    ty: GgmlType,
}

impl Mat {
    fn q(&self) -> QuantSlice<'_> {
        QuantSlice::new(self.w.view(), self.ty)
    }
}

/// `Dflash2::Impl::Layer`.
struct Layer {
    attn_norm: DeviceTensor<f32>,
    ffn_norm: DeviceTensor<f32>,
    q_norm: DeviceTensor<f32>,
    k_norm: DeviceTensor<f32>,
    aconv_base: DeviceTensor<f32>,
    fconv_base: DeviceTensor<f32>,
    wq: Mat,
    wk: Mat,
    wv: Mat,
    wo: Mat,
    wg: Mat,
    wu: Mat,
    wd: Mat,
    aconv: Mat,
    fconv: Mat,
}

struct Weights {
    layers: Vec<Layer>,
    fc: Mat,
    sel_hidden: Mat,
    /// The selector's predecessor and successor codebooks.
    pcb: Mat,
    scb: Mat,
    enc_norm: DeviceTensor<f32>,
    out_norm: DeviceTensor<f32>,
}

/// The GEMVs' int8 input (`qa`, `qs`, the block sums `xs`, Q2_K's
/// 16-value sums `xs16`): 64 rows of up to [`FEATURE_VALUES`] inputs.
struct Quant {
    qa: DeviceBuffer<u8>,
    qs: DeviceBuffer<f32>,
    xs: DeviceBuffer<f32>,
    xs16: DeviceBuffer<f32>,
}

/// A producer's int8 copy for the next K-quant GEMV (`d2::KqOut`).
type Kq<'a> = (
    Option<DeviceSliceMut<'a, u8>>,
    Option<DeviceSliceMut<'a, f32>>,
    Option<DeviceSliceMut<'a, f32>>,
);

impl Quant {
    /// `Kq()` when `on`, else none.
    fn kq(&mut self, on: bool) -> Kq<'_> {
        if on {
            (
                Some(self.qa.as_mut_slice()),
                Some(self.qs.as_mut_slice()),
                Some(self.xs.as_mut_slice()),
            )
        } else {
            (None, None, None)
        }
    }
}

/// The block scratch: [`MAX_SESSIONS`] blocks of [`BLOCK`] rows.
struct Block {
    x: DeviceBuffer<f32>,
    h: DeviceBuffer<f32>,
    y: DeviceBuffer<f32>,
    h16: DeviceBuffer<F16>,
    /// The head's rows, compacted.
    hc16: DeviceBuffer<F16>,
    a16: DeviceBuffer<F16>,
    q: DeviceBuffer<f32>,
    o16: DeviceBuffer<F16>,
    succ_f: DeviceBuffer<f32>,
    pred_f: DeviceBuffer<f32>,
    panc_f: DeviceBuffer<f32>,
    k: DeviceBuffer<f32>,
    v: DeviceBuffer<f32>,
    g: DeviceBuffer<f32>,
    u: DeviceBuffer<f32>,
    coef: DeviceBuffer<f32>,
    hid: DeviceBuffer<f32>,
    logits: DeviceBuffer<f32>,
    /// The draft-only Q2_K copy of the target head (`head2`).
    head2: DeviceBuffer<u8>,
    cand_v: DeviceBuffer<f32>,
    cand_x: DeviceBuffer<f32>,
    cand_i: DeviceIndices,
    tab_x: DeviceBuffer<f32>,
    /// The sessions' tables of a subset proposal, [`TABLE_ROWS`] each.
    tables: DeviceIndices,
    wsa: DeviceBuffer<f32>,
    tk_ws: DeviceBuffer<f32>,
    tk_vals: DeviceBuffer<f32>,
    /// `Top16OfList`'s ids, before [`k::d2_bound_ids`].
    tk_list: DeviceBuffer<i32>,
    tk_ids: DeviceIndices,
    mask: DeviceBuffer<f32>,
    d_anchor: DeviceIndices,
    d_pos: DeviceIndices,
    d_tok: DeviceBuffer<i32>,
    d_conf: DeviceBuffer<f32>,
    d_mass: DeviceBuffer<u32>,
}

/// The context scratch: [`INJECT_ROWS`] rows.
struct Inject {
    c16: DeviceBuffer<F16>,
    c: DeviceBuffer<f32>,
    kraw: DeviceBuffer<f32>,
    vraw: DeviceBuffer<f32>,
}

/// incoai's DFlash2 drafter (`Dflash2`).
pub struct Dflash2 {
    /// The target tensors the drafter shares: the Q8_0 token embedding and
    /// output head.
    target: Arc<DeviceModel>,
    vocab: u32,
    /// The draft vocabulary's leading head rows (0: none): a subset request
    /// scores them and its session's table.
    prefix: u32,
    head_rows: usize,
    theta: f32,
    eps: f32,
    softcap: f32,
    weight_bytes: usize,
    w: Weights,
    quant: Quant,
    blk: Block,
    inj: Inject,
    /// Pinned staging (`h_in`, `h_out`): the anchors and positions, the
    /// tables, and the drafts, confidences, candidate ids and masses.
    h_anchor: PinnedBuffer<u32>,
    h_pos: PinnedBuffer<u32>,
    h_tables: PinnedBuffer<u32>,
    h_out: PinnedBuffer<u32>,
}

/// `L.F32` and `L.W` of one upload, taken back in the order queued.
struct Queue<'s> {
    up: WeightLoader<'s>,
    total: usize,
    f32s: Vec<Pending<f32>>,
    mats: Vec<(Pending<u8>, GgmlType)>,
}

impl Queue<'_> {
    fn f32(
        &mut self,
        gguf: &Gguf<'_>,
        file: &Arc<MappedFile>,
        name: &str,
        elements: u64,
    ) -> Result<(), String> {
        let Some(t) = gguf.tensor(name) else {
            return Err(format!("unexpected tensor {name}"));
        };
        if t.ty != GgmlType::F32 || t.elements() != elements {
            return Err(format!("unexpected tensor {name}"));
        }
        let len = usize::try_from(elements).map_err(|_| "tensor too large".to_string())?;
        self.f32s.push(self.up.add::<f32>(file, t.offset, len).map_err(|e| e.to_string())?);
        self.total += t.bytes;
        Ok(())
    }

    /// The Q4_K_M recipe: Q4_K or Q6_K.
    fn mat(
        &mut self,
        gguf: &Gguf<'_>,
        file: &Arc<MappedFile>,
        name: &str,
        rows: u64,
        cols: u64,
    ) -> Result<(), String> {
        let Some(t) = gguf.tensor(name) else {
            return Err(format!("missing tensor {name}"));
        };
        if !matches!(t.ty, GgmlType::Q4K | GgmlType::Q6K) || t.elements() != rows * cols {
            return Err(format!("unexpected tensor {name} (the Q4_K_M recipe: Q4_K or Q6_K)"));
        }
        self.mats
            .push((self.up.add::<u8>(file, t.offset, t.bytes).map_err(|e| e.to_string())?, t.ty));
        self.total += t.bytes;
        Ok(())
    }
}

/// `y[i] = W[i] x` for matrices of one input (F16 rows of `k` values;
/// `Gemv`): one launch per K-quant type (Q4_K, then Q6_K), the input
/// quantized once; `ready`: its producer already wrote the int8 copy.
#[allow(clippy::too_many_arguments)]
fn gemv(
    stream: &Stream,
    quant: &mut Quant,
    w: &[&Mat],
    m: &[u32],
    k: u32,
    x16: DeviceSlice<'_, F16>,
    y: &mut [DeviceSliceMut<'_, f32>],
    rows: u32,
    ready: bool,
) -> Result<(), String> {
    let mut quantized = ready;
    for ty in [GgmlType::Q4K, GgmlType::Q6K] {
        let pick: Vec<usize> = (0..w.len()).filter(|&i| w[i].ty == ty).collect();
        if pick.is_empty() {
            continue;
        }
        let ws: Vec<DeviceSlice<'_, u8>> = pick.iter().map(|&i| w[i].w.view()).collect();
        let mm: Vec<u32> = pick.iter().map(|&i| m[i]).collect();
        let mut yy: Vec<DeviceSliceMut<'_, f32>> = y
            .iter_mut()
            .enumerate()
            .filter(|(i, _)| pick.contains(i))
            .map(|(_, s)| s.reborrow())
            .collect();
        let n = pick.len() as u32;
        if quantized {
            run(
                k::d2_gemv_k_quantized(
                    stream,
                    ty.id(),
                    n,
                    &ws,
                    &mm,
                    k,
                    &mut yy,
                    rows,
                    quant.qa.as_slice(),
                    quant.qs.as_slice(),
                    quant.xs.as_slice(),
                    None,
                ),
                "d2_gemv_k_quantized",
            )?;
        } else {
            run(
                k::d2_gemv_k(
                    stream,
                    ty.id(),
                    n,
                    &ws,
                    &mm,
                    k,
                    x16,
                    &mut yy,
                    rows,
                    quant.qa.as_mut_slice(),
                    quant.qs.as_mut_slice(),
                    quant.xs.as_mut_slice(),
                    None,
                ),
                "d2_gemv_k",
            )?;
        }
        quantized = true;
    }
    Ok(())
}

/// The K/V rows of at most [`INJECT_ROWS`] encoded context rows `c16`
/// (F16 `[m][2560]`) at positions `[pos0, pos0 + m)` into a state's rings
/// `kc`, `vc`, and the rows themselves into its context ring `ctx`
/// (`StoreContext`, one pass); `quantized`: their int8 copy is in the GEMV
/// scratch.
#[allow(clippy::too_many_arguments)]
fn store_context(
    stream: &Stream,
    w: &Weights,
    quant: &mut Quant,
    (kraw, vraw): (&mut DeviceBuffer<f32>, &mut DeviceBuffer<f32>),
    (theta, eps): (f32, f32),
    (kc, vc, ctx): (&mut [DeviceBuffer<F16>], &mut [DeviceBuffer<F16>], &mut DeviceBuffer<F16>),
    c16: DeviceSlice<'_, F16>,
    pos0: usize,
    quantized: bool,
) -> Result<(), String> {
    let m = c16.len() / E;
    if m == 0 || m > INJECT_ROWS || kc.len() < LAYERS || vc.len() < LAYERS {
        return fail("context rows");
    }
    let kv = INJECT_ROWS * KV;
    let ring = u32_of(RING_ROWS, "ring rows")?;
    let p = u32_of(pos0, "position")?;
    // every layer's K and V of the same rows, quantized once
    {
        let wkv: Vec<&Mat> = w.layers.iter().flat_map(|y| [&y.wk, &y.wv]).collect();
        let ks = blocks(kraw.as_mut_slice(), kv, LAYERS);
        let vs = blocks(vraw.as_mut_slice(), kv, LAYERS);
        let mut y: Vec<DeviceSliceMut<'_, f32>> =
            ks.into_iter().zip(vs).flat_map(|(k, v)| [k, v]).collect();
        gemv(stream, quant, &wkv, &[KV32; 2 * LAYERS], E32, c16, &mut y, m as u32, quantized)?;
    }
    let knorm: Vec<DeviceSlice<'_, f32>> = w.layers.iter().map(|y| y.k_norm.view()).collect();
    let kk: Vec<DeviceSlice<'_, f32>> =
        (0..LAYERS).map(|l| kraw.slice(l * kv..(l + 1) * kv)).collect();
    let vv: Vec<DeviceSlice<'_, f32>> =
        (0..LAYERS).map(|l| vraw.slice(l * kv..(l + 1) * kv)).collect();
    let mut kcs: Vec<DeviceSliceMut<'_, F16>> = kc.iter_mut().map(|b| b.as_mut_slice()).collect();
    let mut vcs: Vec<DeviceSliceMut<'_, F16>> = vc.iter_mut().map(|b| b.as_mut_slice()).collect();
    run(
        k::d2_kv_store5(
            stream,
            LAYERS as u32,
            &kk,
            &vv,
            &knorm,
            &mut kcs,
            &mut vcs,
            &[ring; LAYERS],
            KV32,
            p,
            m as u32,
            theta,
            eps,
        ),
        "d2_kv_store5",
    )?;
    run(k::d2_store_ring(stream, c16, ctx.as_mut_slice(), ring, p, m as u32), "d2_store_ring")
}

impl Dflash2 {
    /// Opens and uploads the drafter at `path` (`Open`). `target` holds the
    /// Q8_0 token embedding and output head of 2560 columns; `prefix` is
    /// the draft vocabulary's head rows (0: none).
    pub fn open(
        stream: &Stream,
        path: &Path,
        target: Arc<DeviceModel>,
        prefix: u32,
    ) -> Result<Self, String> {
        Self::load(stream, path, target, prefix)
            .map_err(|e| format!("DFlash2 draft {}: {e}", path.display()))
    }

    fn load(
        stream: &Stream,
        path: &Path,
        target: Arc<DeviceModel>,
        prefix: u32,
    ) -> Result<Self, String> {
        let file = Arc::new(MappedFile::open(path).map_err(|e| e.to_string())?);
        let r = Gguf::parse(file.bytes()).map_err(|e| e.to_string())?;
        if r.string("general.architecture") != Some(&b"dflash"[..]) {
            return Err("not a DFlash GGUF".into());
        }
        if r.tensor("selector_hidden.weight").is_none() {
            return Err("not a DFlash2 GGUF (no candidate selector)".into());
        }
        let hyper = [
            ("dflash.block_count", 5),
            ("dflash.embedding_length", E32),
            ("dflash.feed_forward_length", d2::FF as u32),
            ("dflash.attention.head_count", 32),
            ("dflash.attention.head_count_kv", 8),
            ("dflash.block_size", 8),
            ("dflash.conv_kernel_size", 2),
            ("dflash.conv_group_size", 16),
            ("dflash.selector_rank", 256),
            ("dflash.selector_top_k", 16),
            ("dflash.attention.sliding_window", WINDOW as u32),
        ];
        if hyper.iter().any(|&(key, want)| r.u32(key) != Some(want)) {
            return Err("unsupported DFlash2 hyperparameters".into());
        }
        // llama.cpp's convention: the target layers whose inputs are the
        // features (incoai's completed layers 5..45, plus one)
        let ids: Vec<i64> = match r.metadata("dflash.target_layers") {
            Some(Value::UIntArray(v)) => v.iter().map(|&x| x as i64).collect(),
            Some(Value::IntArray(v)) => v.clone(),
            _ => Vec::new(),
        };
        if ids != TARGET_LAYERS.map(i64::from) {
            return Err("unsupported DFlash2 target layers".into());
        }
        let theta = r.f32("dflash.rope.freq_base").unwrap_or(1e4);
        let eps = r.f32("dflash.attention.layer_norm_rms_epsilon").unwrap_or(1e-6);
        let softcap = r.f32("dflash.final_logit_softcapping").unwrap_or(0.0);
        let vocab = target.config.vocab_size;
        let Some(mask_id) = r.u32("tokenizer.ggml.mask_token_id").filter(|&m| m < vocab) else {
            return Err("DFlash2 mask token outside the vocabulary".into());
        };
        if !vocab.is_multiple_of(16) {
            return Err("target vocabulary not a multiple of 16".into());
        }
        let (embd, head) = (&target.token_embd, &target.output);
        if embd.format() != GgmlType::Q8_0
            || head.format() != GgmlType::Q8_0
            || embd.cols != E32
            || head.cols != E32
            || head.rows < vocab
            || embd.rows < vocab
        {
            return Err("DFlash2 needs the Q8_0 token embedding and output head".into());
        }
        let head_rows = vocab as usize;
        let v = u64::from(vocab);
        if r.tensor("selector_predecessor.weight").is_none_or(|t| t.elements() != v * 256) {
            return Err("unexpected DFlash2 selector codebooks".into());
        }
        let mut q = Queue {
            up: WeightLoader::new(stream, Placement::DirectCopy),
            total: 0,
            f32s: Vec::new(),
            mats: Vec::new(),
        };
        let e = E as u64;
        q.mat(&r, &file, "fc.weight", e, d2::FEAT as u64)?;
        q.f32(&r, &file, "enc.output_norm.weight", e)?;
        q.f32(&r, &file, "output_norm.weight", e)?;
        q.mat(&r, &file, "selector_hidden.weight", 256, e)?;
        q.mat(&r, &file, "selector_predecessor.weight", v, 256)?;
        q.mat(&r, &file, "selector_successor.weight", v, 256)?;
        for l in 0..LAYERS {
            let b = format!("blk.{l}.");
            q.f32(&r, &file, &format!("{b}attn_norm.weight"), e)?;
            q.f32(&r, &file, &format!("{b}ffn_norm.weight"), e)?;
            q.f32(&r, &file, &format!("{b}attn_q_norm.weight"), 128)?;
            q.f32(&r, &file, &format!("{b}attn_k_norm.weight"), 128)?;
            q.mat(&r, &file, &format!("{b}attn_q.weight"), d2::Q as u64, e)?;
            q.mat(&r, &file, &format!("{b}attn_k.weight"), KV as u64, e)?;
            q.mat(&r, &file, &format!("{b}attn_v.weight"), KV as u64, e)?;
            q.mat(&r, &file, &format!("{b}attn_output.weight"), e, d2::Q as u64)?;
            q.mat(&r, &file, &format!("{b}ffn_gate.weight"), d2::FF as u64, e)?;
            q.mat(&r, &file, &format!("{b}ffn_up.weight"), d2::FF as u64, e)?;
            q.mat(&r, &file, &format!("{b}ffn_down.weight"), e, d2::FF as u64)?;
            q.f32(&r, &file, &format!("{b}attn_conv_base"), 4 * e)?;
            q.f32(&r, &file, &format!("{b}ffn_conv_base"), 4 * e)?;
            q.mat(&r, &file, &format!("{b}attn_conv_proj.weight"), d2::CONV_COEF as u64, e)?;
            q.mat(&r, &file, &format!("{b}ffn_conv_proj.weight"), d2::CONV_COEF as u64, e)?;
        }
        let Queue { up, total, f32s, mats } = q;
        // complete on return, also after a failed copy
        let loaded = up.finish().map_err(|e| format!("weight upload: {e}"))?;
        let mut f32s = f32s.into_iter().map(|p| loaded.get(p));
        let mut mats = mats.into_iter().map(|(p, ty)| Mat { w: loaded.get(p), ty });
        let missing = || "weight upload".to_string();
        let mut f = || f32s.next().ok_or_else(missing);
        let mut m = || mats.next().ok_or_else(missing);
        // taken back in the order queued
        let fc = m()?;
        let enc_norm = f()?;
        let out_norm = f()?;
        let sel_hidden = m()?;
        let pcb = m()?;
        let scb = m()?;
        let mut layers = Vec::with_capacity(LAYERS);
        for _ in 0..LAYERS {
            let attn_norm = f()?;
            let ffn_norm = f()?;
            let q_norm = f()?;
            let k_norm = f()?;
            let wq = m()?;
            let wk = m()?;
            let wv = m()?;
            let wo = m()?;
            let wg = m()?;
            let wu = m()?;
            let wd = m()?;
            let aconv_base = f()?;
            let fconv_base = f()?;
            let aconv = m()?;
            let fconv = m()?;
            layers.push(Layer {
                attn_norm,
                ffn_norm,
                q_norm,
                k_norm,
                aconv_base,
                fconv_base,
                wq,
                wk,
                wv,
                wo,
                wg,
                wu,
                wd,
                aconv,
                fconv,
            });
        }
        let w = Weights { layers, fc, sel_hidden, pcb, scb, enc_norm, out_norm };
        let quant = Quant {
            qa: alloc(stream, d2::quant_bytes(d2::GEMV_ROWS, d2::GEMV_K))?,
            qs: alloc(stream, d2::quant_scales(d2::GEMV_ROWS, d2::GEMV_K))?,
            xs: alloc(stream, d2::quant_scales(d2::GEMV_ROWS, d2::GEMV_K))?,
            xs16: alloc(stream, d2::quant_sums16(d2::GEMV_ROWS, d2::GEMV_K))?,
        };
        let mut blk = Block {
            x: alloc(stream, R * E)?,
            h: alloc(stream, R * E)?,
            y: alloc(stream, R * E)?,
            h16: alloc(stream, R * E)?,
            hc16: alloc(stream, R * E)?,
            a16: alloc(stream, R * d2::FF)?,
            q: alloc(stream, R * d2::Q)?,
            o16: alloc(stream, R * d2::Q)?,
            succ_f: alloc(stream, R * TOP_K * d2::RANK)?,
            pred_f: alloc(stream, R * TOP_K * d2::RANK)?,
            panc_f: alloc(stream, S * d2::RANK)?,
            k: alloc(stream, R * KV)?,
            v: alloc(stream, R * KV)?,
            g: alloc(stream, R * d2::FF)?,
            u: alloc(stream, R * d2::FF)?,
            coef: alloc(stream, R * d2::CONV_COEF)?,
            hid: alloc(stream, R * d2::RANK)?,
            logits: alloc(stream, R * head_rows)?,
            head2: alloc(stream, d2::q2k_bytes(head_rows, E))?,
            cand_v: alloc(stream, R * d2::SHORTLIST)?,
            cand_x: alloc(stream, R * d2::SHORTLIST)?,
            cand_i: indices(stream, R * d2::SHORTLIST, vocab)?,
            tab_x: alloc(stream, R * TABLE_ROWS)?,
            tables: indices(stream, S * TABLE_ROWS, vocab)?,
            wsa: alloc(stream, S * ATTN_WS)?,
            tk_ws: alloc(stream, d2::top_k_workspace(R, head_rows))?,
            tk_vals: alloc(stream, R * TOP_K)?,
            tk_list: alloc(stream, R * TOP_K)?,
            tk_ids: indices(stream, R * TOP_K, vocab)?,
            mask: alloc(stream, E)?,
            d_anchor: indices(stream, S, vocab)?,
            d_pos: indices(stream, S, POS_BOUND)?,
            d_tok: alloc(stream, R)?,
            d_conf: alloc(stream, R)?,
            d_mass: alloc(stream, R * TOP_K)?,
        };
        run(
            k::d2_q8_to_q2k(
                stream,
                head.view(),
                u32_of(head_rows, "head rows")?,
                E32,
                blk.head2.as_mut_slice(),
            ),
            "d2_q8_to_q2k",
        )?;
        let inj = Inject {
            c16: alloc(stream, INJECT_ROWS * E)?,
            c: alloc(stream, INJECT_ROWS * E)?,
            kraw: alloc(stream, LAYERS * INJECT_ROWS * KV)?,
            vraw: alloc(stream, LAYERS * INJECT_ROWS * KV)?,
        };
        // The mask row: the target's embedding of the mask token.
        stream.upload_indices(&[mask_id], &mut blk.d_anchor).map_err(|e| format!("mask: {e}"))?;
        k::d2_embed_row(
            stream,
            embd.view(),
            blk.d_anchor.slice(0..1),
            blk.mask.as_mut_slice(),
            vocab as usize,
        )
        .map_err(|e| format!("mask: {e}"))?;
        stream.synchronize().map_err(|e| format!("mask: {e}"))?;
        file.release_pages();
        let weight_bytes = total;
        Ok(Self {
            vocab,
            prefix,
            head_rows,
            theta,
            eps,
            softcap,
            weight_bytes,
            w,
            quant,
            blk,
            inj,
            h_anchor: pinned(S)?,
            h_pos: pinned(S)?,
            h_tables: pinned(S * TABLE_ROWS)?,
            h_out: pinned(R * (2 + 2 * TOP_K))?,
            target,
        })
    }

    pub fn weight_bytes(&self) -> usize {
        self.weight_bytes
    }

    /// Whether subset requests may score the draft vocabulary
    /// (`HasSubset`).
    pub fn has_subset(&self) -> bool {
        self.prefix > 0
    }

    /// A session's state (`NewState`), empty.
    pub fn new_state(&self, stream: &Stream) -> Result<State, String> {
        let ring = RING_ROWS * KV;
        let mut k = Vec::with_capacity(LAYERS);
        let mut v = Vec::with_capacity(LAYERS);
        for _ in 0..LAYERS {
            k.push(alloc::<F16>(stream, ring)?);
            v.push(alloc::<F16>(stream, ring)?);
        }
        Ok(State {
            k,
            v,
            ctx: alloc(stream, RING_ROWS * E)?,
            restore: alloc(stream, WINDOW_BYTES)?,
            first: 0,
            valid: 0,
            pending: 0,
            pending_end: 0,
            table: vec![0; TABLE_ROWS],
            table_count: 0,
            stored: StreamFence::new().map_err(|e| format!("DFlash2 session event: {e}"))?,
        })
    }

    /// Writes the context rows of committed positions `[pos0, pos0 + n)`
    /// from their features (F16 `[n][FEATURE_VALUES]`; `Inject`).
    pub fn inject(
        &mut self,
        stream: &Stream,
        st: &mut State,
        feats: DeviceSlice<'_, F16>,
        pos0: usize,
        n: usize,
    ) -> Result<(), String> {
        if n == 0 {
            return Ok(());
        }
        if feats.len() < n * FEATURE_VALUES {
            return fail("features shorter than their rows");
        }
        // a gap (or a rewrite reaching back past the ring's slack): the
        // context before pos0 is missing
        if pos0 > st.valid || pos0 < st.first || st.valid - pos0 > RING_ROWS - WINDOW {
            st.first = pos0;
        }
        let Self { w, quant, inj, theta, eps, .. } = self;
        let Inject { c16, c, kraw, vraw } = inj;
        let State { k: kc, v: vc, ctx, .. } = st;
        let mut done = 0;
        while done < n {
            let m = (n - done).min(INJECT_ROWS);
            gemv(
                stream,
                quant,
                &[&w.fc],
                &[E32],
                d2::FEAT as u32,
                feats.range(done * FEATURE_VALUES..(done + m) * FEATURE_VALUES),
                &mut [c.as_mut_slice()],
                m as u32,
                false,
            )?;
            // the encoded rows, and their int8 copy for the K/V projections
            {
                let (qa, qs, xs) = quant.kq(true);
                run(
                    k::d2_rms_norm(
                        stream,
                        c.slice(0..m * E),
                        w.enc_norm.view(),
                        None,
                        Some(c16.slice_mut(0..m * E)),
                        m as u32,
                        *eps,
                        qa,
                        qs,
                        xs,
                    ),
                    "d2_rms_norm",
                )?;
            }
            store_context(
                stream,
                w,
                quant,
                (kraw, vraw),
                (*theta, *eps),
                (kc, vc, ctx),
                c16.slice(0..m * E),
                pos0 + done,
                true,
            )?;
            done += m;
        }
        // Context rows are queued between passes, never inside a graph
        // capture.
        st.stored.record(stream).map_err(|e| format!("DFlash2 context stored: {e}"))?;
        st.valid = pos0 + n;
        Ok(())
    }

    /// The encoded context rows of `n` feature rows (F16 `[n][2560]` to
    /// `out`): a window cached at an in-pass checkpoint (`Encode`).
    pub fn encode(
        &mut self,
        stream: &Stream,
        feats: DeviceSlice<'_, F16>,
        n: usize,
        mut out: DeviceSliceMut<'_, F16>,
    ) -> Result<(), String> {
        if feats.len() < n * FEATURE_VALUES || out.len() < n * E {
            return fail("window rows shorter than their features");
        }
        let Self { w, quant, inj, eps, .. } = self;
        let mut done = 0;
        while done < n {
            let m = (n - done).min(INJECT_ROWS);
            gemv(
                stream,
                quant,
                &[&w.fc],
                &[E32],
                d2::FEAT as u32,
                feats.range(done * FEATURE_VALUES..(done + m) * FEATURE_VALUES),
                &mut [inj.c.as_mut_slice()],
                m as u32,
                false,
            )?;
            run(
                k::d2_rms_norm(
                    stream,
                    inj.c.slice(0..m * E),
                    w.enc_norm.view(),
                    None,
                    Some(out.reborrow().range(done * E..(done + m) * E)),
                    m as u32,
                    *eps,
                    None,
                    None,
                    None,
                ),
                "d2_rms_norm",
            )?;
            done += m;
        }
        Ok(())
    }

    /// Replaces the context with a restored window (the state's `pending`
    /// rows of its restore buffer); a no-op without one (`Rebuild`).
    pub fn rebuild(&mut self, stream: &Stream, st: &mut State) -> Result<(), String> {
        if st.pending == 0 {
            return Ok(());
        }
        let n = st.pending.min(WINDOW);
        let pos0 = st.pending_end - n;
        st.pending = 0;
        let Self { w, quant, inj, theta, eps, .. } = self;
        let State { k: kc, v: vc, ctx, restore, stored, .. } = st;
        let Some(rows) = restore
            .slice(WINDOW_HEADER_BYTES..WINDOW_HEADER_BYTES + n * WINDOW_ROW_BYTES)
            .cast::<F16>()
        else {
            return fail("restored window rows");
        };
        // in passes of INJECT_ROWS rows, each quantized on its own
        let mut done = 0;
        while done < n {
            let m = (n - done).min(INJECT_ROWS);
            store_context(
                stream,
                w,
                quant,
                (&mut inj.kraw, &mut inj.vraw),
                (*theta, *eps),
                (kc, vc, ctx),
                rows.range(done * E..(done + m) * E),
                pos0 + done,
                false,
            )?;
            done += m;
        }
        stored.record(stream).map_err(|e| format!("DFlash2 context stored: {e}"))?;
        st.first = pos0;
        st.valid = st.pending_end;
        Ok(())
    }

    /// One block per request (1..=[`MAX_SESSIONS`]), `states[g]` the context
    /// of `req[g]`, then waits for the stream (`Propose`).
    pub fn propose(
        &mut self,
        stream: &Stream,
        req: &mut [Request],
        states: &[&State],
    ) -> Result<(), String> {
        let ns = req.len();
        if !(1..=S).contains(&ns) || states.len() != ns {
            return fail("bad proposal batch");
        }
        let Self {
            w,
            theta,
            eps,
            softcap,
            vocab,
            prefix,
            head_rows,
            quant,
            blk,
            h_anchor,
            h_pos,
            h_tables,
            h_out,
            target,
            ..
        } = self;
        let (theta, eps, softcap, vocab, prefix, head_rows) =
            (*theta, *eps, *softcap, *vocab, *prefix, *head_rows);
        let mut nmax = 0;
        {
            let anchors = h_anchor.host_mut().map_err(|e| e.to_string())?;
            let positions = h_pos.host_mut().map_err(|e| e.to_string())?;
            for (g, r) in req.iter_mut().enumerate() {
                r.n = r.n.min(MAX_DRAFT);
                nmax = nmax.max(r.n);
                // the kernels' int32 values (refused below when out of range)
                anchors[g] = r.anchor as u32;
                positions[g] = u32::try_from(r.pos).unwrap_or(u32::MAX);
            }
        }
        if nmax == 0 {
            return Ok(());
        }
        stream.upload_indices_async(h_anchor, ns, &mut blk.d_anchor).map_err(|e| e.to_string())?;
        stream.upload_indices_async(h_pos, ns, &mut blk.d_pos).map_err(|e| e.to_string())?;
        let row = |g: usize| g * BLOCK;
        let rows = (BLOCK * ns) as u32;
        let ring = u32_of(RING_ROWS, "ring rows")?;
        // Every matrix is a K-quant: each producer writes the int8 copy its
        // consumer reads, no F16 copies.
        {
            let (qa, qs, xs) = quant.kq(true);
            run(
                k::d2_embed(
                    stream,
                    target.token_embd.view(),
                    blk.d_anchor.slice(0..ns),
                    blk.mask.as_slice(),
                    w.layers[0].attn_norm.view(),
                    blk.x.as_mut_slice(),
                    blk.h.as_mut_slice(),
                    None,
                    ns as u32,
                    eps,
                    qa,
                    qs,
                    xs,
                    vocab as usize,
                ),
                "d2_embed",
            )?;
        }
        for l in 0..LAYERS {
            let ly = &w.layers[l];
            // attention, wrapped in the attention convolution
            gemv(
                stream,
                quant,
                &[&ly.aconv],
                &[d2::CONV_COEF as u32],
                E32,
                blk.h16.as_slice(),
                &mut [blk.coef.as_mut_slice()],
                rows,
                true,
            )?;
            {
                let (qa, qs, xs) = quant.kq(true);
                run(
                    k::d2_dyn_conv(
                        stream,
                        blk.h.as_slice(),
                        blk.coef.as_slice(),
                        ly.aconv_base.view(),
                        0,
                        None,
                        None,
                        rows,
                        qa,
                        qs,
                        xs,
                    ),
                    "d2_dyn_conv",
                )?;
            }
            gemv(
                stream,
                quant,
                &[&ly.wq, &ly.wk, &ly.wv],
                &[d2::Q as u32, KV32, KV32],
                E32,
                blk.a16.as_slice(),
                &mut [blk.q.as_mut_slice(), blk.k.as_mut_slice(), blk.v.as_mut_slice()],
                rows,
                true,
            )?;
            run(
                k::d2_qk_norm_rope(
                    stream,
                    blk.q.slice_mut(0..ns * BLOCK * d2::Q),
                    blk.k.slice_mut(0..ns * BLOCK * KV),
                    ly.q_norm.view(),
                    ly.k_norm.view(),
                    blk.d_pos.slice(0..ns),
                    theta,
                    eps,
                    ns as u32,
                ),
                "d2_qk_norm_rope",
            )?;
            {
                let kc: Vec<DeviceSlice<'_, F16>> =
                    states.iter().map(|st| st.k[l].as_slice()).collect();
                let vc: Vec<DeviceSlice<'_, F16>> =
                    states.iter().map(|st| st.v[l].as_slice()).collect();
                // block row 0 sees keys within WINDOW - 1 positions
                let window = WINDOW - 1;
                let mut first = Vec::with_capacity(ns);
                let mut nsplits = Vec::with_capacity(ns);
                for (rq, st) in req.iter().zip(states) {
                    first.push(u32_of(st.first, "context start")?);
                    let lo = st.first.max(rq.pos.saturating_sub(window));
                    nsplits.push(d2::attn_splits(rq.pos.saturating_sub(lo) + BLOCK) as u32);
                }
                let mut ws: Vec<DeviceSliceMut<'_, f32>> =
                    blocks(blk.wsa.as_mut_slice(), ATTN_WS, ns)
                        .into_iter()
                        .zip(&nsplits)
                        .map(|(s, &splits)| s.range(0..d2::attn_ws_floats(splits as usize)))
                        .collect();
                // the wo input's int8 copy (session g's rows 8g ..)
                let (qa, qs, xs) = quant.kq(true);
                run(
                    k::d2_attn(
                        stream,
                        ns as u32,
                        blk.q.slice(0..ns * BLOCK * d2::Q),
                        blk.k.slice(0..ns * BLOCK * KV),
                        blk.v.slice(0..ns * BLOCK * KV),
                        &kc,
                        &vc,
                        &vec![ring; ns],
                        blk.d_pos.slice(0..ns),
                        window as u32,
                        &first,
                        &mut ws,
                        &nsplits,
                        None,
                        qa,
                        qs,
                        xs,
                    ),
                    "d2_attn",
                )?;
            }
            gemv(
                stream,
                quant,
                &[&ly.wo],
                &[E32],
                d2::Q as u32,
                blk.o16.as_slice(),
                &mut [blk.y.as_mut_slice()],
                rows,
                true,
            )?;
            {
                let (qa, qs, xs) = quant.kq(true);
                run(
                    k::d2_conv_add_norm(
                        stream,
                        blk.y.as_slice(),
                        blk.coef.as_slice(),
                        ly.aconv_base.view(),
                        blk.x.as_mut_slice(),
                        ly.ffn_norm.view(),
                        blk.h.as_mut_slice(),
                        None,
                        rows,
                        eps,
                        qa,
                        qs,
                        xs,
                    ),
                    "d2_conv_add_norm",
                )?;
            }
            // MLP, wrapped in the MLP convolution
            gemv(
                stream,
                quant,
                &[&ly.fconv],
                &[d2::CONV_COEF as u32],
                E32,
                blk.h16.as_slice(),
                &mut [blk.coef.as_mut_slice()],
                rows,
                true,
            )?;
            {
                let (qa, qs, xs) = quant.kq(true);
                run(
                    k::d2_dyn_conv(
                        stream,
                        blk.h.as_slice(),
                        blk.coef.as_slice(),
                        ly.fconv_base.view(),
                        0,
                        None,
                        None,
                        rows,
                        qa,
                        qs,
                        xs,
                    ),
                    "d2_dyn_conv",
                )?;
            }
            gemv(
                stream,
                quant,
                &[&ly.wg, &ly.wu],
                &[d2::FF as u32, d2::FF as u32],
                E32,
                blk.a16.as_slice(),
                &mut [blk.g.as_mut_slice(), blk.u.as_mut_slice()],
                rows,
                true,
            )?;
            {
                let (qa, qs, xs) = quant.kq(true);
                run(
                    k::d2_swiglu(
                        stream,
                        blk.g.slice(0..rows as usize * d2::FF),
                        blk.u.slice(0..rows as usize * d2::FF),
                        None,
                        rows * d2::FF as u32,
                        qa,
                        qs,
                        xs,
                    ),
                    "d2_swiglu",
                )?;
            }
            gemv(
                stream,
                quant,
                &[&ly.wd],
                &[E32],
                d2::FF as u32,
                blk.a16.as_slice(),
                &mut [blk.y.as_mut_slice()],
                rows,
                true,
            )?;
            // the last norm writes F16 rows for the head (compacted below)
            let next = w.layers.get(l + 1);
            let norm = next.map_or(w.out_norm.view(), |n| n.attn_norm.view());
            let (qa, qs, xs) = quant.kq(next.is_some());
            run(
                k::d2_conv_add_norm(
                    stream,
                    blk.y.as_slice(),
                    blk.coef.as_slice(),
                    ly.fconv_base.view(),
                    blk.x.as_mut_slice(),
                    norm,
                    blk.h.as_mut_slice(),
                    next.is_none().then(|| blk.h16.as_mut_slice()),
                    rows,
                    eps,
                    qa,
                    qs,
                    xs,
                ),
                "d2_conv_add_norm",
            )?;
        }
        // The head and the selector read only the rows proposals come from:
        // proposal j of session g comes from block row j + 1 (compacted).
        let mut off = [0usize; S];
        let mut hrows = 0;
        for (g, rq) in req.iter().enumerate() {
            off[g] = hrows;
            hrows += rq.n;
        }
        if ns > 1 {
            for (g, rq) in req.iter().enumerate().filter(|(_, rq)| rq.n > 0) {
                let src = (row(g) + 1) * E;
                stream
                    .copy(
                        blk.h16.slice(src..src + rq.n * E),
                        blk.hc16.slice_mut(off[g] * E..(off[g] + rq.n) * E),
                    )
                    .map_err(|e| format!("head rows: {e}"))?;
            }
        }
        // one session: rows 1..n of its block
        let hh =
            if ns > 1 { blk.hc16.slice(0..hrows * E) } else { blk.h16.slice(E..(1 + hrows) * E) };
        let hrows32 = hrows as u32;
        let nids = hrows * TOP_K;
        // a shortlist from the draft-only Q2_K head, its exact Q8_0 logits,
        // the best 16. The draft vocabulary shortlists the head's leading
        // rows and adds its table's rows, exactly scored.
        let subset = prefix > 0 && req.iter().all(|rq| rq.n == 0 || rq.subset);
        let (m, n) = if subset { (prefix, prefix) } else { (head_rows as u32, vocab) };
        run(
            k::d2_gemv_k(
                stream,
                GgmlType::Q2K.id(),
                1,
                &[blk.head2.as_slice()],
                &[m],
                E32,
                hh,
                &mut [blk.logits.as_mut_slice()],
                hrows32,
                quant.qa.as_mut_slice(),
                quant.qs.as_mut_slice(),
                quant.xs.as_mut_slice(),
                Some(quant.xs16.as_mut_slice()),
            ),
            "d2_gemv_k",
        )?;
        run(
            k::d2_top_k(
                stream,
                blk.logits.as_slice(),
                m,
                n,
                hrows32,
                blk.tk_ws.as_mut_slice(),
                blk.cand_v.as_mut_slice(),
                blk.cand_i.view_mut(),
                d2::SHORTLIST as u32,
            ),
            "d2_top_k",
        )?;
        run(
            k::d2_rescore(
                stream,
                target.output.view(),
                hh,
                blk.cand_i.slice(0..hrows * d2::SHORTLIST),
                hrows32,
                blk.cand_x.as_mut_slice(),
                head_rows,
            ),
            "d2_rescore",
        )?;
        let Some(cand_i) = blk.cand_i.view().values().cast::<i32>() else {
            return fail("candidate ids");
        };
        if subset {
            // the tables of the sessions that draft, one after another
            let mut count = Vec::new();
            let mut row0 = Vec::new();
            let mut nrows = Vec::new();
            {
                let host = h_tables.host_mut().map_err(|e| e.to_string())?;
                for (g, (rq, st)) in
                    req.iter().zip(states).enumerate().filter(|(_, (rq, _))| rq.n > 0)
                {
                    let t = count.len();
                    host[t * TABLE_ROWS..t * TABLE_ROWS + st.table_count]
                        .copy_from_slice(&st.table[..st.table_count]);
                    count.push(st.table_count as u32);
                    row0.push(off[g] as u32);
                    nrows.push(rq.n as u32);
                }
            }
            let tables = count.len();
            stream
                .upload_indices_async(h_tables, tables * TABLE_ROWS, &mut blk.tables)
                .map_err(|e| e.to_string())?;
            run(
                k::d2_rescore_table(
                    stream,
                    target.output.view(),
                    hh,
                    tables as u32,
                    blk.tables.slice(0..tables * TABLE_ROWS),
                    &count,
                    &row0,
                    &nrows,
                    hrows32,
                    blk.tab_x.as_mut_slice(),
                    head_rows,
                ),
                "d2_rescore_table",
            )?;
            run(
                k::d2_top16_of_list_table(
                    stream,
                    blk.cand_x.as_slice(),
                    cand_i,
                    blk.tab_x.as_slice(),
                    tables as u32,
                    blk.tables.slice(0..tables * TABLE_ROWS),
                    &count,
                    &row0,
                    &nrows,
                    hrows32,
                    blk.tk_vals.as_mut_slice(),
                    blk.tk_list.as_mut_slice(),
                    head_rows,
                ),
                "d2_top16_of_list_table",
            )?;
        } else {
            run(
                k::d2_top16_of_list(
                    stream,
                    blk.cand_x.as_slice(),
                    cand_i,
                    hrows32,
                    blk.tk_vals.as_mut_slice(),
                    blk.tk_list.as_mut_slice(),
                ),
                "d2_top16_of_list",
            )?;
        }
        run(
            k::d2_bound_ids(
                stream,
                blk.tk_list.slice(0..nids),
                nids as u32,
                blk.tk_ids.slice_mut(0..nids),
                vocab,
            ),
            "d2_bound_ids",
        )?;
        // the selector's GEMV reads the Q2_K head's int8 copy of the rows
        gemv(
            stream,
            quant,
            &[&w.sel_hidden],
            &[d2::RANK as u32],
            E32,
            hh,
            &mut [blk.hid.as_mut_slice()],
            hrows32,
            true,
        )?;
        run(
            k::d2_dequant_rows256(
                stream,
                w.scb.q(),
                blk.tk_ids.slice(0..nids),
                nids as u32,
                blk.succ_f.as_mut_slice(),
                vocab as usize,
            ),
            "d2_dequant_rows256",
        )?;
        run(
            k::d2_dequant_rows256(
                stream,
                w.pcb.q(),
                blk.tk_ids.slice(0..nids),
                nids as u32,
                blk.pred_f.as_mut_slice(),
                vocab as usize,
            ),
            "d2_dequant_rows256",
        )?;
        run(
            k::d2_dequant_rows256(
                stream,
                w.pcb.q(),
                blk.d_anchor.slice(0..ns),
                ns as u32,
                blk.panc_f.as_mut_slice(),
                vocab as usize,
            ),
            "d2_dequant_rows256",
        )?;
        {
            let Some(ids) = blk.tk_ids.view().values().cast::<i32>() else {
                return fail("candidate ids");
            };
            let cand = TOP_K * d2::RANK;
            let mut sb_vals = Vec::with_capacity(ns);
            let mut sb_ids = Vec::with_capacity(ns);
            let mut sb_hid = Vec::with_capacity(ns);
            let mut sb_sf = Vec::with_capacity(ns);
            let mut sb_pf = Vec::with_capacity(ns);
            let mut sb_pa = Vec::with_capacity(ns);
            let mut sb_n = Vec::with_capacity(ns);
            let mut sb_temperature = Vec::with_capacity(ns);
            let mut sb_top_p = Vec::with_capacity(ns);
            let mut sb_min_p = Vec::with_capacity(ns);
            let mut sb_u: [Vec<u32>; MAX_DRAFT] = Default::default();
            let mut spans = Vec::with_capacity(ns);
            for (g, rq) in req.iter().enumerate() {
                let n = rq.n;
                if n == 0 {
                    continue;
                }
                let o = off[g];
                spans.push((o, n));
                sb_vals.push(blk.tk_vals.slice(o * TOP_K..(o + n) * TOP_K));
                sb_ids.push(ids.range(o * TOP_K..(o + n) * TOP_K));
                sb_hid.push(blk.hid.slice(o * d2::RANK..(o + n) * d2::RANK));
                sb_sf.push(blk.succ_f.slice(o * cand..(o + n) * cand));
                sb_pf.push(blk.pred_f.slice(o * cand..(o + n) * cand));
                sb_pa.push(blk.panc_f.slice(g * d2::RANK..(g + 1) * d2::RANK));
                sb_n.push(n as u32);
                let temperature = if rq.sampled { rq.temperature.max(1e-3) } else { 0.0 };
                sb_temperature.push(temperature.to_bits());
                sb_top_p.push(rq.top_p.to_bits());
                sb_min_p.push(rq.min_p.to_bits());
                for (j, u) in rq.u.iter().enumerate() {
                    sb_u[j].push(u.to_bits());
                }
            }
            let mut sb_tokens = Vec::with_capacity(spans.len());
            let mut sb_conf = Vec::with_capacity(spans.len());
            let mut sb_mass = Vec::with_capacity(spans.len());
            {
                let (mut tok, mut conf, mut mass) = (
                    blk.d_tok.as_mut_slice(),
                    blk.d_conf.as_mut_slice(),
                    blk.d_mass.as_mut_slice(),
                );
                let mut at = 0;
                for &(o, n) in &spans {
                    let (_, t) = tok.split_at(o - at);
                    let (t, rest) = t.split_at(n);
                    tok = rest;
                    let (_, c) = conf.split_at(o - at);
                    let (c, rest) = c.split_at(n);
                    conf = rest;
                    let (_, ms) = mass.split_at((o - at) * TOP_K);
                    let (ms, rest) = ms.split_at(n * TOP_K);
                    mass = rest;
                    at = o + n;
                    sb_tokens.push(t);
                    sb_conf.push(c);
                    sb_mass.push(ms);
                }
            }
            run(
                k::d2_select(
                    stream,
                    softcap,
                    sb_n.len() as u32,
                    &sb_vals,
                    &sb_ids,
                    &sb_hid,
                    &sb_sf,
                    &sb_pf,
                    &sb_pa,
                    &mut sb_tokens,
                    &mut sb_conf,
                    &mut sb_mass,
                    &sb_n,
                    &sb_temperature,
                    &sb_top_p,
                    &sb_min_p,
                    &sb_u[0],
                    &sb_u[1],
                    &sb_u[2],
                    &sb_u[3],
                    &sb_u[4],
                    &sb_u[5],
                    &sb_u[6],
                ),
                "d2_select",
            )?;
        }
        // one transfer: tokens, confidences, candidate ids, masses (hrows
        // rows)
        let any_candidates = req.iter().any(|rq| (rq.sampled || rq.constrained) && rq.n > 0);
        {
            let (Some(tok), Some(conf), Some(ids)) = (
                blk.d_tok.slice(0..hrows).cast::<u32>(),
                blk.d_conf.slice(0..hrows).cast::<u32>(),
                blk.tk_ids.view().values().range(0..nids).cast::<u32>(),
            ) else {
                return fail("draft rows");
            };
            let mut dl = stream.begin_download(h_out).map_err(|e| e.to_string())?;
            dl.copy_2d(tok, hrows, 0, hrows, hrows, 1).map_err(|e| e.to_string())?;
            dl.copy_2d(conf, hrows, hrows, hrows, hrows, 1).map_err(|e| e.to_string())?;
            if any_candidates {
                dl.copy_2d(ids, nids, 2 * hrows, nids, nids, 1).map_err(|e| e.to_string())?;
                dl.copy_2d(blk.d_mass.slice(0..nids), nids, 2 * hrows + nids, nids, nids, 1)
                    .map_err(|e| e.to_string())?;
            }
            dl.finish().map_err(|e| e.to_string())?;
        }
        stream.synchronize().map_err(|e| format!("propose sync: {e}"))?;
        let host = h_out.host().map_err(|e| e.to_string())?;
        for (g, rq) in req.iter_mut().enumerate() {
            let o = off[g];
            for j in 0..rq.n {
                rq.tokens[j] = host[o + j] as i32;
                rq.confidence[j] = f32::from_bits(host[hrows + o + j]);
                // greedy draws the top candidate
                rq.top[j] = rq.confidence[j];
                if rq.sampled || rq.constrained {
                    let at = 2 * hrows + (o + j) * TOP_K;
                    for c in 0..TOP_K {
                        rq.ids[j][c] = host[at + c] as i32;
                        rq.mass[j][c] = host[2 * hrows + nids + (o + j) * TOP_K + c];
                    }
                }
                if rq.sampled {
                    let top = rq.mass[j].iter().copied().max().unwrap_or(0);
                    rq.top[j] = top as f32 / MASS_UNITS;
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn window_header_is_the_cpp_struct() {
        let header = WindowHeader { rows: 2047, end: 0x1_2345_6789 };
        let bytes = header.encode();
        assert_eq!(&bytes[0..4], b"DFW2");
        assert_eq!(bytes.len(), 64);
        assert!(bytes[16..].iter().all(|&b| b == 0));
        assert_eq!(WindowHeader::decode(&bytes), Some(header));
        assert_eq!(WindowHeader::decode(&[0; 64]), None);
        assert_eq!(WINDOW_BYTES, 64 + WINDOW * 5120);
        // `StateBytes`: five layers' K and V rings, the context ring and
        // the restore rows, the table.
        assert_eq!(State::bytes(), 5 * 2 * 2112 * 1024 * 2 + (2112 + 2048) * 5120 + 1024 * 4);
    }
}
