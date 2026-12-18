//! The DFlash2 drafters of the qwen4exp models (`dflash2.{hpp,cpp}`,
//! `--speculative dflash2 --dflash-model PATH`): incoai's of Qwen3.8
//! Flash-Next, the Q4_K_M GGUF of incoai/Qwen3.8-Flash-Next-DFlash2-GGUF,
//! and RadixArk's of Qwen4-35B-A3B, the Q4_K_M GGUF of
//! gufo-org/Qwen4-35B-A3B-DFlash2-GGUF.
//!
//! Context: each committed token's five target features (at the GGUF's
//! `dflash.target_layers`; the executor's DFlash2 features: the four-stream
//! mean of the residual entering each target layer, or with
//! `dflash.target_feature` "hc_mixed" the layer's mixed read) become
//! `c = rms_norm(fc . f)`, and every drafter layer keeps
//! `K = rope(k_norm(W_k c))` and `V = W_v c` in a ring of the last
//! [`WINDOW`] positions. A block `[anchor, mask x 7]` at positions
//! `pos..pos + 7` runs five layers (attention over the context window and
//! the block, non-causal or, with `dflash.attention.causal`, block-causal;
//! each sublayer wrapped in a two-tap grouped dynamic convolution over the
//! block rows), and the candidate selector walks the target head's top 16
//! of each row with the predecessor/successor codebooks' transition scores.
//! The kernels are the Inkling 2 Mini drafter's at each drafter's widths
//! (`rocm/dflash2.hip`, [`d2::Shape`]).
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
//!   one `hipMalloc`, and its cached window's header sits in front of the
//!   restored rows (the continuation component's own layout); captures
//!   wait for the stored rows on their fence (Gufo #1607's `AwaitStored`).
//! - A single session's proposal graphs (Gufo #1787) belong to its state,
//!   at most [`MAX_PROPOSE_GRAPHS`] per session, and follow
//!   [`GraphCache`]'s rules: a new key runs eagerly first, the second run
//!   captures, and every replay is validated. Gufo captures at the first
//!   run and keeps at most 32 graphs over all sessions.

use std::cell::RefCell;
use std::path::Path;
use std::sync::Arc;

use gufo_core::gguf::{Gguf, Value};
use gufo_hip::{
    DeviceBuffer, DeviceCopy, DeviceIndices, DeviceSlice, DeviceSliceMut, DeviceTensor, F16,
    GgmlType, GraphCache, IndexSpec, Launch, LaunchError, MappedFile, Pending, PinnedBuffer,
    Placement, QuantSlice, Stream, StreamFence, WeightLoader,
};
use gufo_qwen4exp_kernels::{self as k, dflash2 as d2};

use crate::device::DeviceModel;
use crate::routes::Error as PassError;

pub use d2::Shape;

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
/// Rows of a session's draft vocabulary table.
pub const TABLE_ROWS: usize = d2::TABLE_ROWS;
/// A cached context window (a continuation component): its header, then
/// [`WINDOW`] rows of encoded context (F16 `[WINDOW][width]`), the first
/// `rows` of them valid, ending at position `end` (`WindowHeader`).
pub const WINDOW_MAGIC: u32 = 0x3257_4644; // "DFW2"
pub const WINDOW_HEADER_BYTES: usize = 64;
/// Single-session proposal graphs a session keeps; a new shape beyond them
/// drops them all (`propose_graphs`' cap).
pub const MAX_PROPOSE_GRAPHS: usize = 32;

/// A cached window's bytes at `width` (`WindowBytes`).
pub const fn window_bytes(width: usize) -> usize {
    WINDOW_HEADER_BYTES + WINDOW * width * 2
}

/// Device bytes of one session's state of a drafter of `sh`
/// (`StateBytes`): five layers' K and V rings, the context ring and the
/// restore rows, the table.
pub const fn state_bytes(sh: &Shape) -> usize {
    LAYERS * 2 * RING_ROWS * sh.kv() * 2 + (RING_ROWS + WINDOW) * sh.embd * 2 + TABLE_ROWS * 4
}

const S: usize = MAX_SESSIONS;
/// Block rows of a full batch.
const R: usize = S * BLOCK;
/// Rows per context GEMV pass (`kInjectRows`). The GEMVs pick kernels by
/// row count (Q4_K rounds differently above 16 rows, Q2_K above 8), and a
/// position's row comes from a prompt pass, a decode commit (1..8 rows) or
/// a restored window: the context launches are row-invariant (the GEMVs'
/// `row_invariant`), so every row rounds as a commit does and the context,
/// and a seeded request's drafts, do not depend on how its rows arrived.
/// 512 rows per pass (groups of 64 along the GEMV grid, each row as in a
/// 64-row pass) take a 2,112-row window in five passes instead of 33: one
/// launch each instead of a chain of 128-block ones.
const INJECT_ROWS: usize = d2::MAX_GEMV_ROWS;
/// Positions the kernels take (below 2^30).
const POS_BOUND: u32 = 1 << 30;
/// 2^24, the unit of the selector's masses.
const MASS_UNITS: f32 = (1u32 << 24) as f32;

const _: () = assert!(window_bytes(2560) == 64 + 2048 * 5120);

fn fail<T>(why: impl std::fmt::Display) -> Result<T, String> {
    Err(format!("dflash2: {why}"))
}

/// A pass's failure as the drafter reports it.
fn message(e: PassError) -> String {
    format!("dflash2: {e}")
}

fn launched(result: Result<Launch, LaunchError>, what: &'static str) -> Result<(), PassError> {
    crate::routes::launched(result, what)
}

fn run(result: Result<Launch, LaunchError>, what: &'static str) -> Result<(), String> {
    launched(result, what).map_err(message)
}

fn u32_of(v: usize, what: &str) -> Result<u32, String> {
    u32::try_from(v).or_else(|_| fail(format!("{what} out of range")))
}

fn alloc<T: DeviceCopy>(stream: &Stream, len: usize) -> Result<DeviceBuffer<T>, String> {
    stream.alloc_persistent::<T>(len.max(1)).map_err(|e| {
        format!("dflash2: cannot allocate {} bytes of device memory: {e}", len * size_of::<T>())
    })
}

/// Signed (`int32`) indices below `bound`, zeroed.
fn indices(stream: &Stream, len: usize, bound: u32) -> Result<DeviceIndices, String> {
    let buffer = alloc::<u32>(stream, len)?;
    stream
        .zeroed_indices_with(buffer, IndexSpec::below(bound).signed())
        .map_err(|e| format!("dflash2: indices: {e}"))
}

fn pinned(len: usize) -> Result<PinnedBuffer<u32>, String> {
    PinnedBuffer::zeroed(len).map_err(|e| format!("dflash2: pinned: {e}"))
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

/// The widths every shape-dependent launch takes first.
fn dims(sh: &Shape) -> (u32, u32, u32, u32) {
    (sh.embd as u32, sh.heads as u32, sh.kv_heads as u32, sh.ff as u32)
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

/// The shape of a single session's proposal pass, its graph's key
/// (`ProposeKey`; the session is the state that keeps the graph): the
/// drafts, the context's first position, the attention's splits and the
/// draft vocabulary table's rows when the pass scores it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct ProposeKey {
    n: usize,
    first: usize,
    nsplits: u32,
    subset: bool,
    table_count: usize,
}

/// One session's context (`Dflash2::State`): the K/V rings of the five
/// layers (F16 `[RING_ROWS][kv]`, position p at row p % RING_ROWS), the
/// encoded context rows they came from (F16 `[RING_ROWS][width]`, the same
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
    width: usize,
    pub first: usize,
    pub valid: usize,
    pub pending: usize,
    pub pending_end: usize,
    table: Vec<u32>,
    table_count: usize,
    stored: StreamFence,
    /// The session's single-session proposal graphs (Gufo #1787).
    graphs: GraphCache<ProposeKey>,
}

impl State {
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

    /// The drafter's width: an encoded context row's values.
    pub fn width(&self) -> usize {
        self.width
    }

    /// Bytes of one encoded context row (`WindowRowBytes`).
    pub fn window_row_bytes(&self) -> usize {
        self.width * 2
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
        let row = self.window_row_bytes();
        let lo = self.first.max(self.valid.saturating_sub(WINDOW));
        let rows = self.valid.saturating_sub(lo);
        let r0 = lo % RING_ROWS;
        let head = rows.min(RING_ROWS - r0);
        let header = WindowHeader { rows: rows as u32, end: self.valid as u64 };
        let ranges = [r0 * row..(r0 + head) * row, 0..(rows - head) * row];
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

/// What a target feature is (`Dflash2::Feature`): at each target layer,
/// the mean of the four hyper-connection streams of the residual entering
/// it (incoai's drafter), or the layer's mixed read, the hyper-connection
/// mix its attention consumes (RadixArk's; the GGUF's
/// `dflash.target_feature` "hc_mixed").
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Feature {
    StreamMean,
    MixedRead,
}

/// The target a drafter attaches to (`Dflash2::Target`'s sizes): its hidden
/// size (the drafter's width), trunk layers (the target layers lie below)
/// and vocabulary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Target {
    pub width: u32,
    pub layers: u32,
    pub vocab: u32,
}

/// A drafter's hyperparameters as `Open` reads and checks them: its widths,
/// the target layers and feature its context reads, and its attention.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Spec {
    pub shape: Shape,
    /// The target layers the features are taken at (`TargetLayers`): the
    /// GGUF's `dflash.target_layers`, llama.cpp's convention (the layers
    /// whose inputs follow the checkpoint's target layers).
    pub target_layers: [u32; 5],
    pub feature: Feature,
    pub theta: f32,
    pub eps: f32,
    pub softcap: f32,
    /// `dflash.attention.causal`: block-causal attention.
    pub causal: bool,
    pub mask: u32,
    /// The metadata keys the GGUF omits, whose defaults apply (Gufo #2110):
    /// `dflash.target_feature`, `dflash.attention.causal` and
    /// `dflash.rope.freq_base`.
    pub defaulted: [bool; 3],
}

/// The metadata keys [`Spec::defaulted`] reports, in its order.
const DEFAULTED_KEYS: [&str; 3] =
    ["dflash.target_feature", "dflash.attention.causal", "dflash.rope.freq_base"];

/// `value` as a C++ stream writes a float by default (`%g`: six significant
/// digits, trailing zeros dropped, an exponent of at least two digits below
/// 1e-4 and from 1e6).
fn stream_float(value: f32) -> String {
    let value = f64::from(value);
    if value == 0.0 || !value.is_finite() {
        return if value.is_nan() { "nan".into() } else { format!("{value}") };
    }
    let scientific = format!("{value:.5e}");
    let (mantissa, exponent) = scientific.split_once('e').unwrap_or((&scientific, "0"));
    let exponent: i32 = exponent.parse().unwrap_or(0);
    let trim = |s: &str| {
        if s.contains('.') {
            s.trim_end_matches('0').trim_end_matches('.').to_string()
        } else {
            s.to_string()
        }
    };
    if !(-4..6).contains(&exponent) {
        let sign = if exponent < 0 { '-' } else { '+' };
        return format!("{}e{sign}{:02}", trim(mantissa), exponent.abs());
    }
    trim(&format!("{value:.*}", (5 - exponent) as usize))
}

impl Spec {
    /// The drafter of the GGUF at `path`, checked against `target`
    /// (`Open`'s checks, before any upload): the executor's capture layers
    /// and feature come from it.
    pub fn read(path: &Path, target: Target) -> Result<Self, String> {
        let file =
            MappedFile::open(path).map_err(|e| format!("DFlash2 draft {}: {e}", path.display()))?;
        let r = Gguf::parse(file.bytes())
            .map_err(|e| format!("DFlash2 draft {}: {e}", path.display()))?;
        Self::of(&r, target).map_err(|e| format!("DFlash2 draft {}: {e}", path.display()))
    }

    fn of(r: &Gguf<'_>, target: Target) -> Result<Self, String> {
        if r.string("general.architecture") != Some(&b"dflash"[..]) {
            return Err("not a DFlash GGUF".into());
        }
        if r.tensor("selector_hidden.weight").is_none() {
            return Err("not a DFlash2 GGUF (no candidate selector)".into());
        }
        let dim = |key: &str| r.u32(key).unwrap_or(0) as usize;
        let shape = Shape {
            embd: dim("dflash.embedding_length"),
            heads: dim("dflash.attention.head_count"),
            kv_heads: dim("dflash.attention.head_count_kv"),
            ff: dim("dflash.feed_forward_length"),
        };
        // llama.cpp's convention: the target layers whose inputs follow
        // the checkpoint's target layers (incoai's completed layers 5..45,
        // RadixArk's 19..35, plus one)
        let ids: Vec<i64> = match r.metadata("dflash.target_layers") {
            Some(Value::UIntArray(v)) => v.iter().map(|&x| x as i64).collect(),
            Some(Value::IntArray(v)) => v.clone(),
            _ => Vec::new(),
        };
        let named = r.string(DEFAULTED_KEYS[0]).unwrap_or_default();
        let mut feature = match named {
            b"hc_mixed" => Feature::MixedRead,
            b"" | b"stream_mean" => Feature::StreamMean,
            other => {
                return Err(format!(
                    "unsupported DFlash2 target feature {}",
                    String::from_utf8_lossy(other)
                ));
            }
        };
        let (causal, theta) = (r.bool(DEFAULTED_KEYS[1]), r.f32(DEFAULTED_KEYS[2]));
        let defaulted = [named.is_empty(), causal.is_none(), theta.is_none()];
        let (causal, theta) = (causal.unwrap_or(false), theta.unwrap_or(1e4));
        let eps = r.f32("dflash.attention.layer_norm_rms_epsilon").unwrap_or(1e-6);
        let softcap = r.f32("dflash.final_logit_softcapping").unwrap_or(0.0);
        let hyper = [
            ("dflash.block_count", LAYERS),
            ("dflash.block_size", BLOCK),
            ("dflash.conv_kernel_size", 2),
            ("dflash.conv_group_size", 16),
            ("dflash.selector_rank", d2::RANK),
            ("dflash.selector_top_k", TOP_K),
            ("dflash.attention.sliding_window", WINDOW),
        ];
        if hyper.iter().any(|&(key, want)| dim(key) != want) || !shape.known() {
            return Err("unsupported DFlash2 hyperparameters".into());
        }
        // Without the key, a drafter reads its checkpoint's feature:
        // RadixArk's Qwen4-35B-A3B drafter, the only one of its shape, reads
        // the mixed read (Unsloth's GGUF of it omits the key); Flash-Next's,
        // the stream mean (Gufo #2110).
        if named.is_empty() && shape == d2::QWEN4_SHAPE {
            feature = Feature::MixedRead;
        }
        if shape.embd != target.width as usize {
            return Err(format!(
                "DFlash2 width {} is not the target's hidden size {}",
                shape.embd, target.width
            ));
        }
        let mut target_layers = [0u32; 5];
        let ok = ids.len() == target_layers.len()
            && ids.iter().enumerate().all(|(i, &id)| {
                id >= 1 && id < i64::from(target.layers) && (i == 0 || id > ids[i - 1])
            });
        if !ok {
            return Err("unsupported DFlash2 target layers".into());
        }
        for (slot, &id) in target_layers.iter_mut().zip(&ids) {
            *slot = id as u32;
        }
        let Some(mask) = r.u32("tokenizer.ggml.mask_token_id").filter(|&m| m < target.vocab) else {
            return Err("DFlash2 mask token outside the vocabulary".into());
        };
        if !target.vocab.is_multiple_of(16) {
            return Err("target vocabulary not a multiple of 16".into());
        }
        Ok(Self { shape, target_layers, feature, theta, eps, softcap, causal, mask, defaulted })
    }

    /// The metadata keys whose defaults apply, comma-separated, or "none"
    /// (`Dflash2Metadata::Defaulted`).
    pub fn defaulted_keys(&self) -> String {
        let keys: Vec<&str> = DEFAULTED_KEYS
            .iter()
            .zip(self.defaulted)
            .filter(|(_, d)| *d)
            .map(|(k, _)| *k)
            .collect();
        if keys.is_empty() { "none".into() } else { keys.join(",") }
    }

    /// The load line the drafter reports (`Dflash2Metadata::Info`, logged
    /// as `gufo.dflash2`, Gufo #2110).
    pub fn info(&self) -> String {
        let layers: Vec<String> = self.target_layers.iter().map(u32::to_string).collect();
        format!(
            "event=dflash2_load target_feature={} causal={} rope_theta={} target_layers={} \
             width={} block={BLOCK} mask_id={} defaulted={}",
            match self.feature {
                Feature::MixedRead => "hc_mixed",
                Feature::StreamMean => "stream_mean",
            },
            self.causal,
            stream_float(self.theta),
            layers.join(","),
            self.shape.embd,
            self.mask,
            self.defaulted_keys()
        )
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
/// 16-value sums `xs16`): [`INJECT_ROWS`] rows of up to `feat()` inputs.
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

/// A qwen4exp DFlash2 drafter (`Dflash2`).
pub struct Dflash2 {
    /// The target tensors the drafter shares: the Q8_0 token embedding and
    /// output head.
    target: Arc<DeviceModel>,
    /// The drafter's widths (a [`d2::SHAPES`] entry).
    sh: Shape,
    target_layers: [u32; 5],
    feature: Feature,
    causal: bool,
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
/// quantized once; `ready`: its producer already wrote the int8 copy;
/// `row_invariant`: every row rounds as in a launch of its own block.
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
    row_invariant: bool,
) -> Result<(), PassError> {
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
            launched(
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
                    row_invariant,
                ),
                "d2_gemv_k_quantized",
            )?;
        } else {
            launched(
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
                    row_invariant,
                ),
                "d2_gemv_k",
            )?;
        }
        quantized = true;
    }
    Ok(())
}

/// The K/V rows of at most [`INJECT_ROWS`] encoded context rows `c16`
/// (F16 `[m][width]`) at positions `[pos0, pos0 + m)` into a state's rings
/// `kc`, `vc`, and the rows themselves into its context ring `ctx`
/// (`StoreContext`, one pass, row-invariant); `quantized`: their int8 copy
/// is in the GEMV scratch.
#[allow(clippy::too_many_arguments)]
fn store_context(
    stream: &Stream,
    sh: &Shape,
    w: &Weights,
    quant: &mut Quant,
    (kraw, vraw): (&mut DeviceBuffer<f32>, &mut DeviceBuffer<f32>),
    (theta, eps): (f32, f32),
    (kc, vc, ctx): (&mut [DeviceBuffer<F16>], &mut [DeviceBuffer<F16>], &mut DeviceBuffer<F16>),
    c16: DeviceSlice<'_, F16>,
    pos0: usize,
    quantized: bool,
) -> Result<(), String> {
    let (e, heads, kv_heads, ff) = dims(sh);
    let m = c16.len() / sh.embd;
    if m == 0 || m > INJECT_ROWS || kc.len() < LAYERS || vc.len() < LAYERS {
        return fail("context rows");
    }
    let kvw = sh.kv() as u32;
    let kv = INJECT_ROWS * sh.kv();
    let ring = u32_of(RING_ROWS, "ring rows")?;
    let p = u32_of(pos0, "position")?;
    // every layer's K and V of the same rows, quantized once
    {
        let wkv: Vec<&Mat> = w.layers.iter().flat_map(|y| [&y.wk, &y.wv]).collect();
        let ks = blocks(kraw.as_mut_slice(), kv, LAYERS);
        let vs = blocks(vraw.as_mut_slice(), kv, LAYERS);
        let mut y: Vec<DeviceSliceMut<'_, f32>> =
            ks.into_iter().zip(vs).flat_map(|(k, v)| [k, v]).collect();
        gemv(stream, quant, &wkv, &[kvw; 2 * LAYERS], e, c16, &mut y, m as u32, quantized, true)
            .map_err(message)?;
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
            e,
            heads,
            kv_heads,
            ff,
            LAYERS as u32,
            &kk,
            &vv,
            &knorm,
            &mut kcs,
            &mut vcs,
            &[ring; LAYERS],
            kvw,
            p,
            m as u32,
            theta,
            eps,
        ),
        "d2_kv_store5",
    )?;
    run(
        k::d2_store_ring(
            stream,
            e,
            heads,
            kv_heads,
            ff,
            c16,
            ctx.as_mut_slice(),
            ring,
            p,
            m as u32,
        ),
        "d2_store_ring",
    )
}

impl Dflash2 {
    /// Opens and uploads the drafter at `path` (`Open`). `target` holds the
    /// Q8_0 token embedding and output head of its hidden size; `prefix` is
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
        let config = &target.config;
        let spec = Spec::of(
            &r,
            Target {
                width: config.hidden_size,
                layers: config.num_layers,
                vocab: config.vocab_size,
            },
        )?;
        let sh = spec.shape;
        let (e32, heads, kv_heads, ff) = dims(&sh);
        let vocab = config.vocab_size;
        let (embd, head) = (&target.token_embd, &target.output);
        if embd.format() != GgmlType::Q8_0
            || head.format() != GgmlType::Q8_0
            || embd.cols != e32
            || head.cols != e32
            || head.rows < vocab
            || embd.rows < vocab
        {
            return Err("DFlash2 needs the Q8_0 token embedding and output head".into());
        }
        let head_rows = vocab as usize;
        let v = u64::from(vocab);
        let rank = d2::RANK as u64;
        if r.tensor("selector_predecessor.weight").is_none_or(|t| t.elements() != v * rank) {
            return Err("unexpected DFlash2 selector codebooks".into());
        }
        let mut q = Queue {
            up: WeightLoader::new(stream, Placement::DirectCopy),
            total: 0,
            f32s: Vec::new(),
            mats: Vec::new(),
        };
        let e = sh.embd as u64;
        let (qw, kvw, ffw) = (sh.q() as u64, sh.kv() as u64, sh.ff as u64);
        let coef = sh.conv_coef() as u64;
        q.mat(&r, &file, "fc.weight", e, sh.feat() as u64)?;
        q.f32(&r, &file, "enc.output_norm.weight", e)?;
        q.f32(&r, &file, "output_norm.weight", e)?;
        q.mat(&r, &file, "selector_hidden.weight", rank, e)?;
        q.mat(&r, &file, "selector_predecessor.weight", v, rank)?;
        q.mat(&r, &file, "selector_successor.weight", v, rank)?;
        for l in 0..LAYERS {
            let b = format!("blk.{l}.");
            q.f32(&r, &file, &format!("{b}attn_norm.weight"), e)?;
            q.f32(&r, &file, &format!("{b}ffn_norm.weight"), e)?;
            q.f32(&r, &file, &format!("{b}attn_q_norm.weight"), d2::HEAD as u64)?;
            q.f32(&r, &file, &format!("{b}attn_k_norm.weight"), d2::HEAD as u64)?;
            q.mat(&r, &file, &format!("{b}attn_q.weight"), qw, e)?;
            q.mat(&r, &file, &format!("{b}attn_k.weight"), kvw, e)?;
            q.mat(&r, &file, &format!("{b}attn_v.weight"), kvw, e)?;
            q.mat(&r, &file, &format!("{b}attn_output.weight"), e, qw)?;
            q.mat(&r, &file, &format!("{b}ffn_gate.weight"), ffw, e)?;
            q.mat(&r, &file, &format!("{b}ffn_up.weight"), ffw, e)?;
            q.mat(&r, &file, &format!("{b}ffn_down.weight"), e, ffw)?;
            q.f32(&r, &file, &format!("{b}attn_conv_base"), 4 * e)?;
            q.f32(&r, &file, &format!("{b}ffn_conv_base"), 4 * e)?;
            q.mat(&r, &file, &format!("{b}attn_conv_proj.weight"), coef, e)?;
            q.mat(&r, &file, &format!("{b}ffn_conv_proj.weight"), coef, e)?;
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
        let (embd_w, feat) = (sh.embd, sh.feat());
        // GEMV activation scratch: INJECT_ROWS rows of up to feat() inputs
        let quant = Quant {
            qa: alloc(stream, d2::quant_bytes(INJECT_ROWS, feat))?,
            qs: alloc(stream, d2::quant_scales(INJECT_ROWS, feat))?,
            xs: alloc(stream, d2::quant_scales(INJECT_ROWS, feat))?,
            xs16: alloc(stream, d2::quant_sums16(INJECT_ROWS, feat))?,
        };
        let mut blk = Block {
            x: alloc(stream, R * embd_w)?,
            h: alloc(stream, R * embd_w)?,
            y: alloc(stream, R * embd_w)?,
            h16: alloc(stream, R * embd_w)?,
            hc16: alloc(stream, R * embd_w)?,
            a16: alloc(stream, R * sh.ff)?,
            q: alloc(stream, R * sh.q())?,
            o16: alloc(stream, R * sh.q())?,
            succ_f: alloc(stream, R * TOP_K * d2::RANK)?,
            pred_f: alloc(stream, R * TOP_K * d2::RANK)?,
            panc_f: alloc(stream, S * d2::RANK)?,
            k: alloc(stream, R * sh.kv())?,
            v: alloc(stream, R * sh.kv())?,
            g: alloc(stream, R * sh.ff)?,
            u: alloc(stream, R * sh.ff)?,
            coef: alloc(stream, R * sh.conv_coef())?,
            hid: alloc(stream, R * d2::RANK)?,
            logits: alloc(stream, R * head_rows)?,
            head2: alloc(stream, d2::q2k_bytes(head_rows, embd_w))?,
            cand_v: alloc(stream, R * d2::SHORTLIST)?,
            cand_x: alloc(stream, R * d2::SHORTLIST)?,
            cand_i: indices(stream, R * d2::SHORTLIST, vocab)?,
            tab_x: alloc(stream, R * TABLE_ROWS)?,
            tables: indices(stream, S * TABLE_ROWS, vocab)?,
            wsa: alloc(stream, S * sh.attn_ws_floats(d2::ATTN_SPLITS))?,
            tk_ws: alloc(stream, d2::top_k_workspace(R, head_rows))?,
            tk_vals: alloc(stream, R * TOP_K)?,
            tk_list: alloc(stream, R * TOP_K)?,
            tk_ids: indices(stream, R * TOP_K, vocab)?,
            mask: alloc(stream, embd_w)?,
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
                e32,
                blk.head2.as_mut_slice(),
            ),
            "d2_q8_to_q2k",
        )?;
        let inj = Inject {
            c16: alloc(stream, INJECT_ROWS * embd_w)?,
            c: alloc(stream, INJECT_ROWS * embd_w)?,
            kraw: alloc(stream, LAYERS * INJECT_ROWS * sh.kv())?,
            vraw: alloc(stream, LAYERS * INJECT_ROWS * sh.kv())?,
        };
        // The mask row: the target's embedding of the mask token.
        stream.upload_indices(&[spec.mask], &mut blk.d_anchor).map_err(|e| format!("mask: {e}"))?;
        run(
            k::d2_embed_row(
                stream,
                e32,
                heads,
                kv_heads,
                ff,
                embd.view(),
                blk.d_anchor.slice(0..1),
                blk.mask.as_mut_slice(),
                vocab as usize,
            ),
            "mask",
        )?;
        stream.synchronize().map_err(|e| format!("mask: {e}"))?;
        file.release_pages();
        let weight_bytes = total;
        Ok(Self {
            sh,
            target_layers: spec.target_layers,
            feature: spec.feature,
            causal: spec.causal,
            vocab,
            prefix,
            head_rows,
            theta: spec.theta,
            eps: spec.eps,
            softcap: spec.softcap,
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

    /// The drafter's widths.
    pub fn shape(&self) -> Shape {
        self.sh
    }

    /// The target layers the features are taken at (`TargetLayers`).
    pub fn target_layers(&self) -> [u32; 5] {
        self.target_layers
    }

    pub fn feature(&self) -> Feature {
        self.feature
    }

    /// The drafter's width (the target's hidden size, `Width`).
    pub fn width(&self) -> usize {
        self.sh.embd
    }

    /// Features per committed row (F16, `FeatureValues`).
    pub fn feature_values(&self) -> usize {
        self.sh.feat()
    }

    /// A cached window's row and total bytes (`WindowRowBytes`,
    /// `WindowBytes`).
    pub fn window_row_bytes(&self) -> usize {
        self.sh.embd * 2
    }

    pub fn window_bytes(&self) -> usize {
        window_bytes(self.sh.embd)
    }

    /// Device bytes of one session's state (`StateBytes`).
    pub fn state_bytes(&self) -> usize {
        state_bytes(&self.sh)
    }

    /// Whether subset requests may score the draft vocabulary
    /// (`HasSubset`).
    pub fn has_subset(&self) -> bool {
        self.prefix > 0
    }

    /// A session's state (`NewState`), empty.
    pub fn new_state(&self, stream: &Stream) -> Result<State, String> {
        let ring = RING_ROWS * self.sh.kv();
        let mut k = Vec::with_capacity(LAYERS);
        let mut v = Vec::with_capacity(LAYERS);
        for _ in 0..LAYERS {
            k.push(alloc::<F16>(stream, ring)?);
            v.push(alloc::<F16>(stream, ring)?);
        }
        Ok(State {
            k,
            v,
            ctx: alloc(stream, RING_ROWS * self.sh.embd)?,
            restore: alloc(stream, self.window_bytes())?,
            width: self.sh.embd,
            first: 0,
            valid: 0,
            pending: 0,
            pending_end: 0,
            table: vec![0; TABLE_ROWS],
            table_count: 0,
            stored: StreamFence::new().map_err(|e| format!("DFlash2 session event: {e}"))?,
            graphs: GraphCache::new(),
        })
    }

    /// Writes the context rows of committed positions `[pos0, pos0 + n)`
    /// from their features (F16 `[n][feature_values()]`; `Inject`).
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
        let (sh, feat) = (self.sh, self.sh.feat());
        let (e, heads, kv_heads, ff) = dims(&sh);
        let rows = sh.embd;
        if st.width != rows {
            return fail("a state of another drafter");
        }
        if feats.len() < n * feat {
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
        // The ring keeps the last RING_ROWS positions: earlier rows of a
        // longer injection would be overwritten before this call returns,
        // so a long prompt pass encodes only its tail and leaves the same
        // ring.
        let mut done = n.saturating_sub(RING_ROWS);
        while done < n {
            let m = (n - done).min(INJECT_ROWS);
            gemv(
                stream,
                quant,
                &[&w.fc],
                &[e],
                feat as u32,
                feats.range(done * feat..(done + m) * feat),
                &mut [c.as_mut_slice()],
                m as u32,
                false,
                true,
            )
            .map_err(message)?;
            // the encoded rows, and their int8 copy for the K/V projections
            {
                let (qa, qs, xs) = quant.kq(true);
                run(
                    k::d2_rms_norm(
                        stream,
                        e,
                        heads,
                        kv_heads,
                        ff,
                        c.slice(0..m * rows),
                        w.enc_norm.view(),
                        None,
                        Some(c16.slice_mut(0..m * rows)),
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
                &sh,
                w,
                quant,
                (kraw, vraw),
                (*theta, *eps),
                (kc, vc, ctx),
                c16.slice(0..m * rows),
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

    /// The encoded context rows of `n` feature rows (F16 `[n][width]` to
    /// `out`): a window cached at an in-pass checkpoint (`Encode`).
    pub fn encode(
        &mut self,
        stream: &Stream,
        feats: DeviceSlice<'_, F16>,
        n: usize,
        mut out: DeviceSliceMut<'_, F16>,
    ) -> Result<(), String> {
        let (sh, feat) = (self.sh, self.sh.feat());
        let (e, heads, kv_heads, ff) = dims(&sh);
        let rows = sh.embd;
        if feats.len() < n * feat || out.len() < n * rows {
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
                &[e],
                feat as u32,
                feats.range(done * feat..(done + m) * feat),
                &mut [inj.c.as_mut_slice()],
                m as u32,
                false,
                true,
            )
            .map_err(message)?;
            run(
                k::d2_rms_norm(
                    stream,
                    e,
                    heads,
                    kv_heads,
                    ff,
                    inj.c.slice(0..m * rows),
                    w.enc_norm.view(),
                    None,
                    Some(out.reborrow().range(done * rows..(done + m) * rows)),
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
        let sh = self.sh;
        let (rows, row_bytes) = (sh.embd, self.window_row_bytes());
        let Self { w, quant, inj, theta, eps, .. } = self;
        let State { k: kc, v: vc, ctx, restore, stored, .. } = st;
        let Some(restored) =
            restore.slice(WINDOW_HEADER_BYTES..WINDOW_HEADER_BYTES + n * row_bytes).cast::<F16>()
        else {
            return fail("restored window rows");
        };
        // in passes of INJECT_ROWS rows, each quantized on its own
        let mut done = 0;
        while done < n {
            let m = (n - done).min(INJECT_ROWS);
            store_context(
                stream,
                &sh,
                w,
                quant,
                (&mut inj.kraw, &mut inj.vraw),
                (*theta, *eps),
                (kc, vc, ctx),
                restored.range(done * rows..(done + m) * rows),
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
    /// of `req[g]`, then waits for the stream (`Propose`). With a sampled
    /// request in the batch every request gets the drafts it gets alone,
    /// bit for bit, given the `subset` rule (a sampled request shares a
    /// batch only with requests of its own `subset`, Gufo #1775). A single
    /// session's pass up to the selector replays its state's graph of the
    /// pass's shape (Gufo #1787).
    pub fn propose(
        &mut self,
        stream: &Stream,
        req: &mut [Request],
        states: &mut [&mut State],
        queued: Option<&dyn Fn()>,
    ) -> Result<(), String> {
        let ns = req.len();
        if !(1..=S).contains(&ns) || states.len() != ns {
            return fail("bad proposal batch");
        }
        let sh = self.sh;
        let Self {
            w,
            theta,
            eps,
            softcap,
            causal,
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
        let fixed = Fixed {
            sh,
            w,
            target,
            theta: *theta,
            eps: *eps,
            causal: *causal,
            vocab: *vocab,
            prefix: *prefix,
            head_rows: *head_rows,
        };
        let softcap = *softcap;
        let mut nmax = 0;
        // A sampled session's drafts decide its text: with one in the batch
        // every row rounds as when its session drafts alone.
        let mut invariant = false;
        {
            let anchors = h_anchor.host_mut().map_err(|e| e.to_string())?;
            let positions = h_pos.host_mut().map_err(|e| e.to_string())?;
            for (g, r) in req.iter_mut().enumerate() {
                r.n = r.n.min(MAX_DRAFT);
                nmax = nmax.max(r.n);
                invariant = invariant || (ns > 1 && r.sampled);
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
        // The head and the selector read only the rows proposals come from:
        // proposal j of session g comes from block row j + 1 (compacted).
        let mut off = [0usize; S];
        let mut hrows = 0;
        for (g, rq) in req.iter().enumerate() {
            off[g] = hrows;
            hrows += rq.n;
        }
        let subset = *prefix > 0 && req.iter().all(|rq| rq.n == 0 || rq.subset);
        // block row 0 sees keys within WINDOW - 1 positions
        let mut first = Vec::with_capacity(ns);
        let mut nsplits = Vec::with_capacity(ns);
        for (rq, st) in req.iter().zip(states.iter()) {
            first.push(u32_of(st.first, "context start")?);
            let lo = st.first.max(rq.pos.saturating_sub(WINDOW - 1));
            nsplits.push(d2::attn_splits(rq.pos.saturating_sub(lo) + BLOCK) as u32);
        }
        // the tables of the sessions that draft, one after another
        let mut tables = Tables::default();
        if subset {
            {
                let host = h_tables.host_mut().map_err(|e| e.to_string())?;
                for (g, (rq, st)) in
                    req.iter().zip(states.iter()).enumerate().filter(|(_, (rq, _))| rq.n > 0)
                {
                    let t = tables.count.len();
                    host[t * TABLE_ROWS..t * TABLE_ROWS + st.table_count]
                        .copy_from_slice(&st.table[..st.table_count]);
                    tables.count.push(st.table_count as u32);
                    tables.row0.push(off[g] as u32);
                    tables.rows.push(rq.n as u32);
                }
            }
            stream
                .upload_indices_async(h_tables, tables.count.len() * TABLE_ROWS, &mut blk.tables)
                .map_err(|e| e.to_string())?;
        }
        let plan = Plan {
            ns,
            n: req.iter().map(|rq| rq.n).collect(),
            off,
            hrows,
            first,
            nsplits,
            subset,
            tables,
            invariant,
        };
        if ns == 1 {
            let State { k, v, graphs, table_count, first, .. } = &mut *states[0];
            let key = ProposeKey {
                n: req[0].n,
                first: *first,
                nsplits: plan.nsplits[0],
                subset,
                table_count: if subset { *table_count } else { 0 },
            };
            if !graphs.contains(&key) && graphs.len() >= MAX_PROPOSE_GRAPHS {
                graphs.clear();
            }
            let rings = [(&k[..], &v[..])];
            let failure = RefCell::new(None);
            let to_launch = |e: PassError| match e {
                PassError::Launch(error, _) => error,
                PassError::Other(text) => {
                    *failure.borrow_mut() = Some(text);
                    LaunchError::InvalidArgument { param: "dflash2", reason: "the proposal failed" }
                }
            };
            graphs
                .run(stream, key, |s| {
                    pass_body(s, &fixed, &plan, &rings, quant, blk).map_err(to_launch)
                })
                .map_err(|e| match failure.into_inner() {
                    Some(text) => format!("dflash2: {text}"),
                    None => format!("dflash2: propose graph: {e}"),
                })?;
        } else {
            let rings: Vec<_> = states.iter().map(|st| (&st.k[..], &st.v[..])).collect();
            pass_body(stream, &fixed, &plan, &rings, quant, blk).map_err(message)?;
        }
        select(stream, softcap, req, &plan, blk, h_out, queued)
    }
}

/// What every proposal pass reads besides its plan: the drafter's widths,
/// weights and settings and the target's head.
struct Fixed<'a> {
    sh: Shape,
    w: &'a Weights,
    target: &'a DeviceModel,
    theta: f32,
    eps: f32,
    causal: bool,
    vocab: u32,
    prefix: u32,
    head_rows: usize,
}

/// The tables of a subset pass's drafting sessions (`TableBatch`): their
/// row counts, first head rows and drafts.
#[derive(Default)]
struct Tables {
    count: Vec<u32>,
    row0: Vec<u32>,
    rows: Vec<u32>,
}

/// One proposal pass's sessions: their drafts and head rows, context
/// starts and attention splits, whether the draft vocabulary is scored, and
/// whether every row rounds as in its session's own pass.
struct Plan {
    ns: usize,
    n: Vec<usize>,
    off: [usize; S],
    hrows: usize,
    first: Vec<u32>,
    nsplits: Vec<u32>,
    subset: bool,
    tables: Tables,
    invariant: bool,
}

/// The rings of one session's layers: K, then V.
type Rings<'a> = (&'a [DeviceBuffer<F16>], &'a [DeviceBuffer<F16>]);

/// A proposal pass from the embedding through the codebook gathers
/// (`run_body`, what a single session's graph holds): the five layers over
/// the sessions' blocks, the head's shortlist and its exact scores, the top
/// 16 of each draft row and the selector's inputs.
fn pass_body(
    stream: &Stream,
    d: &Fixed<'_>,
    plan: &Plan,
    rings: &[Rings<'_>],
    quant: &mut Quant,
    blk: &mut Block,
) -> Result<(), PassError> {
    let sh = d.sh;
    let (e, heads, kv_heads, ff) = dims(&sh);
    let (embd_w, qw, kvw) = (sh.embd, sh.q(), sh.kv());
    let ns = plan.ns;
    let row = |g: usize| g * BLOCK;
    let rows = (BLOCK * ns) as u32;
    let ring = RING_ROWS as u32;
    let invariant = plan.invariant;
    // Every matrix is a K-quant: each producer writes the int8 copy its
    // consumer reads, no F16 copies.
    {
        let (qa, qs, xs) = quant.kq(true);
        launched(
            k::d2_embed(
                stream,
                e,
                heads,
                kv_heads,
                ff,
                d.target.token_embd.view(),
                blk.d_anchor.slice(0..ns),
                blk.mask.as_slice(),
                d.w.layers[0].attn_norm.view(),
                blk.x.as_mut_slice(),
                blk.h.as_mut_slice(),
                None,
                ns as u32,
                d.eps,
                qa,
                qs,
                xs,
                d.vocab as usize,
            ),
            "d2_embed",
        )?;
    }
    for l in 0..LAYERS {
        let ly = &d.w.layers[l];
        // attention, wrapped in the attention convolution
        gemv(
            stream,
            quant,
            &[&ly.aconv],
            &[sh.conv_coef() as u32],
            e,
            blk.h16.as_slice(),
            &mut [blk.coef.as_mut_slice()],
            rows,
            true,
            invariant,
        )?;
        {
            let (qa, qs, xs) = quant.kq(true);
            launched(
                k::d2_dyn_conv(
                    stream,
                    e,
                    heads,
                    kv_heads,
                    ff,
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
            &[qw as u32, kvw as u32, kvw as u32],
            e,
            blk.a16.as_slice(),
            &mut [blk.q.as_mut_slice(), blk.k.as_mut_slice(), blk.v.as_mut_slice()],
            rows,
            true,
            invariant,
        )?;
        launched(
            k::d2_qk_norm_rope(
                stream,
                e,
                heads,
                kv_heads,
                ff,
                blk.q.slice_mut(0..ns * BLOCK * qw),
                blk.k.slice_mut(0..ns * BLOCK * kvw),
                ly.q_norm.view(),
                ly.k_norm.view(),
                blk.d_pos.slice(0..ns),
                d.theta,
                d.eps,
                ns as u32,
            ),
            "d2_qk_norm_rope",
        )?;
        {
            let kc: Vec<DeviceSlice<'_, F16>> = rings.iter().map(|r| r.0[l].as_slice()).collect();
            let vc: Vec<DeviceSlice<'_, F16>> = rings.iter().map(|r| r.1[l].as_slice()).collect();
            let ws_len = sh.attn_ws_floats(d2::ATTN_SPLITS);
            let mut ws: Vec<DeviceSliceMut<'_, f32>> = blocks(blk.wsa.as_mut_slice(), ws_len, ns)
                .into_iter()
                .zip(&plan.nsplits)
                .map(|(s, &splits)| s.range(0..sh.attn_ws_floats(splits as usize)))
                .collect();
            // the wo input's int8 copy (session g's rows 8g ..)
            let (qa, qs, xs) = quant.kq(true);
            launched(
                k::d2_attn(
                    stream,
                    e,
                    heads,
                    kv_heads,
                    ff,
                    ns as u32,
                    blk.q.slice(0..ns * BLOCK * qw),
                    blk.k.slice(0..ns * BLOCK * kvw),
                    blk.v.slice(0..ns * BLOCK * kvw),
                    &kc,
                    &vc,
                    &vec![ring; ns],
                    blk.d_pos.slice(0..ns),
                    (WINDOW - 1) as u32,
                    &plan.first,
                    &mut ws,
                    &plan.nsplits,
                    None,
                    qa,
                    qs,
                    xs,
                    d.causal,
                ),
                "d2_attn",
            )?;
        }
        gemv(
            stream,
            quant,
            &[&ly.wo],
            &[e],
            qw as u32,
            blk.o16.as_slice(),
            &mut [blk.y.as_mut_slice()],
            rows,
            true,
            invariant,
        )?;
        {
            let (qa, qs, xs) = quant.kq(true);
            launched(
                k::d2_conv_add_norm(
                    stream,
                    e,
                    heads,
                    kv_heads,
                    ff,
                    blk.y.as_slice(),
                    blk.coef.as_slice(),
                    ly.aconv_base.view(),
                    blk.x.as_mut_slice(),
                    ly.ffn_norm.view(),
                    blk.h.as_mut_slice(),
                    None,
                    rows,
                    d.eps,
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
            &[sh.conv_coef() as u32],
            e,
            blk.h16.as_slice(),
            &mut [blk.coef.as_mut_slice()],
            rows,
            true,
            invariant,
        )?;
        {
            let (qa, qs, xs) = quant.kq(true);
            launched(
                k::d2_dyn_conv(
                    stream,
                    e,
                    heads,
                    kv_heads,
                    ff,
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
            &[ff, ff],
            e,
            blk.a16.as_slice(),
            &mut [blk.g.as_mut_slice(), blk.u.as_mut_slice()],
            rows,
            true,
            invariant,
        )?;
        {
            let (qa, qs, xs) = quant.kq(true);
            launched(
                k::d2_swiglu(
                    stream,
                    e,
                    heads,
                    kv_heads,
                    ff,
                    blk.g.slice(0..rows as usize * sh.ff),
                    blk.u.slice(0..rows as usize * sh.ff),
                    None,
                    rows * ff,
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
            &[e],
            ff,
            blk.a16.as_slice(),
            &mut [blk.y.as_mut_slice()],
            rows,
            true,
            invariant,
        )?;
        // the last norm writes F16 rows for the head (compacted below)
        let next = d.w.layers.get(l + 1);
        let norm = next.map_or(d.w.out_norm.view(), |n| n.attn_norm.view());
        let (qa, qs, xs) = quant.kq(next.is_some());
        launched(
            k::d2_conv_add_norm(
                stream,
                e,
                heads,
                kv_heads,
                ff,
                blk.y.as_slice(),
                blk.coef.as_slice(),
                ly.fconv_base.view(),
                blk.x.as_mut_slice(),
                norm,
                blk.h.as_mut_slice(),
                next.is_none().then(|| blk.h16.as_mut_slice()),
                rows,
                d.eps,
                qa,
                qs,
                xs,
            ),
            "d2_conv_add_norm",
        )?;
    }
    let hrows = plan.hrows;
    if ns > 1 {
        for g in (0..ns).filter(|&g| plan.n[g] > 0) {
            let (src, at, n) = ((row(g) + 1) * embd_w, plan.off[g] * embd_w, plan.n[g] * embd_w);
            stream
                .copy(blk.h16.slice(src..src + n), blk.hc16.slice_mut(at..at + n))
                .map_err(|e| PassError::Other(format!("head rows: {e}")))?;
        }
    }
    // one session: rows 1..n of its block
    let hh = if ns > 1 {
        blk.hc16.slice(0..hrows * embd_w)
    } else {
        blk.h16.slice(embd_w..(1 + hrows) * embd_w)
    };
    let hrows32 = hrows as u32;
    let nids = hrows * TOP_K;
    // a shortlist from the draft-only Q2_K head, its exact Q8_0 logits, the
    // best 16. The draft vocabulary shortlists the head's leading rows and
    // adds its table's rows, exactly scored.
    let (m, n) = if plan.subset { (d.prefix, d.prefix) } else { (d.head_rows as u32, d.vocab) };
    launched(
        k::d2_gemv_k(
            stream,
            GgmlType::Q2K.id(),
            1,
            &[blk.head2.as_slice()],
            &[m],
            e,
            hh,
            &mut [blk.logits.as_mut_slice()],
            hrows32,
            quant.qa.as_mut_slice(),
            quant.qs.as_mut_slice(),
            quant.xs.as_mut_slice(),
            Some(quant.xs16.as_mut_slice()),
            invariant,
        ),
        "d2_gemv_k",
    )?;
    launched(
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
    launched(
        k::d2_rescore(
            stream,
            e,
            heads,
            kv_heads,
            ff,
            d.target.output.view(),
            hh,
            blk.cand_i.slice(0..hrows * d2::SHORTLIST),
            hrows32,
            blk.cand_x.as_mut_slice(),
            d.head_rows,
        ),
        "d2_rescore",
    )?;
    let Some(cand_i) = blk.cand_i.view().values().cast::<i32>() else {
        return Err(PassError::Other("candidate ids".into()));
    };
    if plan.subset {
        let t = &plan.tables;
        let count = t.count.len();
        launched(
            k::d2_rescore_table(
                stream,
                e,
                heads,
                kv_heads,
                ff,
                d.target.output.view(),
                hh,
                count as u32,
                blk.tables.slice(0..count * TABLE_ROWS),
                &t.count,
                &t.row0,
                &t.rows,
                hrows32,
                blk.tab_x.as_mut_slice(),
                d.head_rows,
            ),
            "d2_rescore_table",
        )?;
        launched(
            k::d2_top16_of_list_table(
                stream,
                blk.cand_x.as_slice(),
                cand_i,
                blk.tab_x.as_slice(),
                count as u32,
                blk.tables.slice(0..count * TABLE_ROWS),
                &t.count,
                &t.row0,
                &t.rows,
                hrows32,
                blk.tk_vals.as_mut_slice(),
                blk.tk_list.as_mut_slice(),
                d.head_rows,
            ),
            "d2_top16_of_list_table",
        )?;
    } else {
        launched(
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
    launched(
        k::d2_bound_ids(
            stream,
            blk.tk_list.slice(0..nids),
            nids as u32,
            blk.tk_ids.slice_mut(0..nids),
            d.vocab,
        ),
        "d2_bound_ids",
    )?;
    // the selector's GEMV reads the Q2_K head's int8 copy of the rows
    gemv(
        stream,
        quant,
        &[&d.w.sel_hidden],
        &[d2::RANK as u32],
        e,
        hh,
        &mut [blk.hid.as_mut_slice()],
        hrows32,
        true,
        invariant,
    )?;
    for (codebook, out) in [(&d.w.scb, &mut blk.succ_f), (&d.w.pcb, &mut blk.pred_f)] {
        launched(
            k::d2_dequant_rows256(
                stream,
                codebook.q(),
                blk.tk_ids.slice(0..nids),
                nids as u32,
                out.as_mut_slice(),
                d.vocab as usize,
            ),
            "d2_dequant_rows256",
        )?;
    }
    launched(
        k::d2_dequant_rows256(
            stream,
            d.w.pcb.q(),
            blk.d_anchor.slice(0..ns),
            ns as u32,
            blk.panc_f.as_mut_slice(),
            d.vocab as usize,
        ),
        "d2_dequant_rows256",
    )
}

/// The candidate selector over a pass's draft rows, then one transfer of
/// the drafts, confidences, candidate ids and masses, and the requests'
/// results once the stream has finished.
fn select(
    stream: &Stream,
    softcap: f32,
    req: &mut [Request],
    plan: &Plan,
    blk: &mut Block,
    h_out: &mut PinnedBuffer<u32>,
    queued: Option<&dyn Fn()>,
) -> Result<(), String> {
    let (hrows, off) = (plan.hrows, &plan.off);
    let nids = hrows * TOP_K;
    {
        let Some(ids) = blk.tk_ids.view().values().cast::<i32>() else {
            return fail("candidate ids");
        };
        let ns = req.len();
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
            let (mut tok, mut conf, mut mass) =
                (blk.d_tok.as_mut_slice(), blk.d_conf.as_mut_slice(), blk.d_mass.as_mut_slice());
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
    // one transfer: tokens, confidences, candidate ids, masses (hrows rows)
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
    if let Some(queued) = queued {
        queued();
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

#[cfg(test)]
mod tests {
    use super::*;

    /// `tests/families/qwen/qwen4exp/dflash2_metadata_test.cpp`'s fixture.
    struct Fixture {
        flash_next: bool,
        feature: Option<&'static str>,
        causal: Option<bool>,
        theta: Option<f32>,
        layers: Vec<i32>,
        block: u32,
        mask: Option<i32>,
    }

    impl Default for Fixture {
        fn default() -> Self {
            Self {
                flash_next: false,
                feature: Some("hc_mixed"),
                causal: Some(true),
                theta: Some(500_000.0),
                layers: vec![20, 24, 28, 32, 36],
                block: 8,
                mask: Some(123),
            }
        }
    }

    fn resolve(f: &Fixture, width: u32) -> Result<Spec, String> {
        let mut kv = Vec::new();
        let mut count = 0u64;
        let text = |b: &mut Vec<u8>, s: &str| {
            b.extend_from_slice(&(s.len() as u64).to_le_bytes());
            b.extend_from_slice(s.as_bytes());
        };
        let mut entry = |kv: &mut Vec<u8>, key: &str, ty: u32, value: &[u8]| {
            text(kv, key);
            kv.extend_from_slice(&ty.to_le_bytes());
            kv.extend_from_slice(value);
            count += 1;
        };
        let mut string = Vec::new();
        text(&mut string, "dflash");
        entry(&mut kv, "general.architecture", 8, &string);
        let fnx = f.flash_next;
        for (key, value) in [
            ("dflash.embedding_length", if fnx { 2560 } else { 2048 }),
            ("dflash.attention.head_count", if fnx { 32 } else { 16 }),
            ("dflash.attention.head_count_kv", if fnx { 8 } else { 2 }),
            ("dflash.feed_forward_length", if fnx { 7680 } else { 6144 }),
            ("dflash.block_count", 5),
            ("dflash.block_size", f.block),
            ("dflash.conv_kernel_size", 2),
            ("dflash.conv_group_size", 16),
            ("dflash.selector_rank", 256),
            ("dflash.selector_top_k", 16),
            ("dflash.attention.sliding_window", 2048),
        ] {
            entry(&mut kv, key, 4, &value.to_le_bytes());
        }
        // uint32 for Flash-Next, int32 for Qwen4, as the C++ fixture.
        let (ty, layers): (u32, Vec<i32>) =
            if fnx { (4, vec![6, 16, 26, 36, 46]) } else { (5, f.layers.clone()) };
        let mut array = ty.to_le_bytes().to_vec();
        array.extend_from_slice(&(layers.len() as u64).to_le_bytes());
        layers.iter().for_each(|l| array.extend_from_slice(&l.to_le_bytes()));
        entry(&mut kv, "dflash.target_layers", 9, &array);
        if let Some(feature) = f.feature {
            let mut string = Vec::new();
            text(&mut string, feature);
            entry(&mut kv, "dflash.target_feature", 8, &string);
        }
        if let Some(causal) = f.causal {
            entry(&mut kv, "dflash.attention.causal", 7, &[u8::from(causal)]);
        }
        if let Some(theta) = f.theta {
            entry(&mut kv, "dflash.rope.freq_base", 6, &theta.to_le_bytes());
        }
        if let Some(mask) = f.mask {
            entry(&mut kv, "tokenizer.ggml.mask_token_id", 5, &mask.to_le_bytes());
        }
        let mut b = b"GGUF".to_vec();
        b.extend_from_slice(&3u32.to_le_bytes());
        b.extend_from_slice(&1u64.to_le_bytes());
        b.extend_from_slice(&count.to_le_bytes());
        b.extend_from_slice(&kv);
        text(&mut b, "selector_hidden.weight");
        b.extend_from_slice(&1u32.to_le_bytes());
        b.extend_from_slice(&1u64.to_le_bytes());
        b.extend_from_slice(&0u32.to_le_bytes());
        b.extend_from_slice(&0u64.to_le_bytes());
        b.resize(b.len().next_multiple_of(32) + 32, 0);
        let r = Gguf::parse(&b).unwrap();
        Spec::of(&r, Target { width, layers: 48, vocab: 256 })
    }

    #[test]
    fn drafter_metadata_resolves_with_its_defaults_and_reports_them() {
        let mixed = resolve(&Fixture::default(), 2048).unwrap();
        assert_eq!(
            mixed.info(),
            "event=dflash2_load target_feature=hc_mixed causal=true rope_theta=500000 \
             target_layers=20,24,28,32,36 width=2048 block=8 mask_id=123 defaulted=none"
        );
        let flash = Fixture {
            flash_next: true,
            feature: Some("stream_mean"),
            causal: Some(false),
            theta: Some(10_000.0),
            ..Fixture::default()
        };
        let mean = resolve(&flash, 2560).unwrap();
        assert!(mean.feature == Feature::StreamMean && !mean.causal);
        assert_eq!(mean.target_layers[4], 46);
        // Unsloth's GGUF of the Qwen4 drafter omits the feature: it still
        // reads the mixed read.
        let mut missing =
            Fixture { feature: None, causal: None, theta: None, ..Fixture::default() };
        assert_eq!(
            resolve(&missing, 2048).unwrap().info(),
            "event=dflash2_load target_feature=hc_mixed causal=false rope_theta=10000 \
             target_layers=20,24,28,32,36 width=2048 block=8 mask_id=123 \
             defaulted=dflash.target_feature,dflash.attention.causal,dflash.rope.freq_base"
        );
        let explicit = Fixture { feature: Some("stream_mean"), ..Fixture::default() };
        assert_eq!(resolve(&explicit, 2048).unwrap().feature, Feature::StreamMean);
        missing.flash_next = true;
        let legacy = resolve(&missing, 2560).unwrap();
        assert!(legacy.feature == Feature::StreamMean && !legacy.causal && legacy.theta == 1e4);
        let causal = Fixture { causal: None, ..Fixture::default() };
        assert_eq!(resolve(&causal, 2048).unwrap().defaulted_keys(), "dflash.attention.causal");

        let reject = |f: Fixture, width: u32, expected: &str| {
            assert_eq!(resolve(&f, width).err().as_deref(), Some(expected));
        };
        reject(
            Fixture { feature: Some("bad"), ..Fixture::default() },
            2048,
            "unsupported DFlash2 target feature bad",
        );
        reject(
            Fixture { block: 4, ..Fixture::default() },
            2048,
            "unsupported DFlash2 hyperparameters",
        );
        reject(Fixture::default(), 2560, "DFlash2 width 2048 is not the target's hidden size 2560");
        for layers in [
            vec![],
            vec![1, 2, 3, 4],
            vec![0, 2, 3, 4, 5],
            vec![1, 2, 2, 4, 5],
            vec![1, 3, 2, 4, 5],
            vec![1, 2, 3, 4, 48],
        ] {
            reject(
                Fixture { layers, ..Fixture::default() },
                2048,
                "unsupported DFlash2 target layers",
            );
        }
        for mask in [None, Some(-1), Some(256)] {
            reject(
                Fixture { mask, ..Fixture::default() },
                2048,
                "DFlash2 mask token outside the vocabulary",
            );
        }
    }

    #[test]
    fn floats_print_as_a_cpp_stream_does() {
        for (value, text) in [
            (500_000.0, "500000"),
            (10_000.0, "10000"),
            (1e7, "1e+07"),
            (1e6, "1e+06"),
            (5e6, "5e+06"),
            (1_234_567.0, "1.23457e+06"),
            (0.5, "0.5"),
            (1e-5, "1e-05"),
            (0.0, "0"),
        ] {
            assert_eq!(stream_float(value), text);
        }
    }

    #[test]
    fn window_header_is_the_cpp_struct() {
        let header = WindowHeader { rows: 2047, end: 0x1_2345_6789 };
        let bytes = header.encode();
        assert_eq!(&bytes[0..4], b"DFW2");
        assert_eq!(bytes.len(), 64);
        assert!(bytes[16..].iter().all(|&b| b == 0));
        assert_eq!(WindowHeader::decode(&bytes), Some(header));
        assert_eq!(WindowHeader::decode(&[0; 64]), None);
        // `WindowBytes(width)`: Flash-Next's and Qwen4's.
        assert_eq!(window_bytes(2560), 64 + WINDOW * 5120);
        assert_eq!(window_bytes(2048), 64 + WINDOW * 4096);
        assert_eq!(
            state_bytes(&d2::FLASH_NEXT_SHAPE),
            5 * 2 * 2112 * 1024 * 2 + (2112 + 2048) * 5120 + 1024 * 4
        );
        assert_eq!(
            state_bytes(&d2::QWEN4_SHAPE),
            5 * 2 * 2112 * 256 * 2 + (2112 + 2048) * 4096 + 1024 * 4
        );
    }
}
