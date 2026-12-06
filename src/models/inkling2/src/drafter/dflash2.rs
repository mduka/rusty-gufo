//! incoai's DFlash2 drafter (`dflash2.{hpp,cpp}`, `Drafter::D2`): five
//! sliding-window layers over the four target features, fused by one
//! projection, and the candidate selector.
//!
//! Context: each committed token's four features `[f5; f23; f41; f48]` (the
//! target rows the engine captures) become `c = rms_norm(fc . f)`, and every
//! layer keeps `K = rope(k_norm(W_k c))`, `V = W_v c` in a ring of the last
//! 2048 positions. A block `[anchor, mask x 7]` at positions `pos..pos + 7`
//! runs five layers (non-causal attention over the context window and the
//! block, each sublayer wrapped in a two-tap grouped dynamic convolution over
//! the block rows), and the candidate selector walks the target head's top
//! 16 of each row with the predecessor/successor codebooks' transition
//! scores.
//!
//! The kernels, their arguments and order, the stream synchronisation and
//! the host arithmetic are `dflash2.cpp`'s. Differences:
//! - The weights share the loader's arenas (256-byte aligned) instead of an
//!   allocation each, and the prefill injection's scratch is the drafter's
//!   own (the C++ engine lends it, `SetPrefillScratch`), its two work-item
//!   lists in buffers of their own.
//! - The ids `Top16OfList` writes reach the codebook gathers and `Select`
//!   through `d2_bound_ids` (an id outside the vocabulary becomes 0): a row
//!   with fewer than 16 non-NaN rescored values gets 0x7fffffff, which the
//!   C++ `EmbedRows` reads as a row. Finite activations never produce one.
//! - Anchors, positions and launch geometries are checked against the
//!   kernels' contracts; the C++ launches whatever it gets.
//! - The anchors and positions travel in two pinned buffers instead of one,
//!   and the drafts and confidences come back through one pinned download
//!   (a 2D copy of one row per range) instead of `hipMemcpyAsync` calls.

use std::sync::Arc;

use gufo_core::gguf::{Gguf, Value};
use gufo_hip::{
    DeviceBuffer, DeviceCopy, DeviceIndices, DeviceSlice, DeviceSliceMut, DeviceTensor, F16,
    GgmlType, IndexSpec, MappedFile, Pending, PinnedBuffer, Placement, QuantSlice, Stream,
    WeightLoader,
};
use gufo_inkling2_kernels::{self as k, dflash2 as d2};

use super::{FEATURE_FLOATS, MAX_DRAFT, MAX_SESSIONS, Request, Rows, State, Target, WINDOW};
use crate::engine::{Error, Result, launched};

/// Hidden width, attention widths, the FFN width, the block.
const E: usize = d2::EMBD;
const Q: usize = d2::Q;
const KV: usize = d2::KV;
const FF: usize = d2::FF;
const B: usize = d2::BLOCK;
const LAYERS: usize = d2::LAYERS;
/// Sessions of a batch and the block rows of all of them (`S`, `R`).
const S: usize = MAX_SESSIONS;
const R: usize = S * B;
/// Rows of one injection GEMV (`D2::kInjectRows`).
const INJECT_ROWS: usize = 64;
/// Rows of one prefill injection chunk (`D2::kPrefillChunk`): their GEMM
/// operands and outputs stay in the 32 MB last-level cache.
const PREFILL_CHUNK: usize = 1024;
/// Head rows of the Q2_K shortlist path (`D2::kShortlistRows`).
const SHORTLIST_ROWS: usize = 32;
/// Q8_0 matrices of one `Gemv8NQ`.
const GEMV8_MATS: usize = 3;
/// Positions the kernels take (below 2^30).
const POS_BOUND: u32 = 1 << 30;

const E32: u32 = E as u32;
const KV32: u32 = KV as u32;
const RANK32: u32 = d2::RANK as u32;

fn fail<T>(why: impl std::fmt::Display) -> Result<T> {
    Err(Error::Failed(format!("inkling2 dflash2: {why}")))
}

fn u32_of(v: usize, what: &str) -> Result<u32> {
    u32::try_from(v).or_else(|_| fail(format!("{what} out of range")))
}

fn alloc<T: DeviceCopy>(stream: &Stream, len: usize) -> Result<DeviceBuffer<T>> {
    stream.alloc_persistent::<T>(len.max(1)).map_err(|e| {
        Error::Failed(format!(
            "inkling2 dflash2: cannot allocate scratch ({} bytes of device memory): {e}",
            len * size_of::<T>()
        ))
    })
}

/// Signed (`int32`) indices below `bound`, zeroed.
fn indices(stream: &Stream, len: usize, bound: u32) -> Result<DeviceIndices> {
    let buffer = alloc::<u32>(stream, len)?;
    Ok(stream.zeroed_indices_with(buffer, IndexSpec::below(bound).signed())?)
}

fn pinned(len: usize) -> Result<PinnedBuffer<u32>> {
    PinnedBuffer::zeroed(len).map_err(|e| Error::Failed(format!("inkling2 dflash2: pinned: {e}")))
}

/// A weight matrix (`D2::Mat`): Q8_0 (`q8::Gemv8`'s int8 WMMA GEMV)
/// or a K-quant of the Q4_K_M recipe (Q4_K, Q6_K: `d2::GemvK`). Activations
/// are F16, quantized to int8 per 32 values by the GEMVs.
struct Mat {
    w: DeviceTensor<u8>,
    ty: GgmlType,
}

impl Mat {
    fn q(&self) -> QuantSlice<'_> {
        QuantSlice::new(self.w.view(), self.ty)
    }
}

/// Whether the matrices all take K-quant activations (their producer can
/// write the int8 copy; `AllK`).
fn all_k(w: &[&Mat]) -> bool {
    w.iter().all(|m| m.ty != GgmlType::Q8_0)
}

/// `D2::Layer`.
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

/// The GEMVs' quantized inputs: the K-quant GEMVs' int8 copy (`qa`, `qs`,
/// the block sums `xs`, Q2_K's 16-value sums `xs16`) and the Q8_0 GEMVs'
/// (`qa8`, `qs8`), each for 64 rows of up to 9216 inputs.
struct Quant {
    qa: DeviceBuffer<u8>,
    qs: DeviceBuffer<f32>,
    xs: DeviceBuffer<f32>,
    xs16: DeviceBuffer<f32>,
    qa8: DeviceBuffer<u8>,
    qs8: DeviceBuffer<f32>,
}

/// A producer's int8 copy for the next K-quant GEMV (`d2::KqOut`).
type Kq<'a> = (
    Option<DeviceSliceMut<'a, u8>>,
    Option<DeviceSliceMut<'a, f32>>,
    Option<DeviceSliceMut<'a, f32>>,
);

impl Quant {
    /// `Kq(D, on)`.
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

/// The F16 copy a producer writes unless its consumers read its int8 copy
/// (`f16`).
fn f16(kq: bool, b: &mut DeviceBuffer<F16>) -> Option<DeviceSliceMut<'_, F16>> {
    (!kq).then(|| b.as_mut_slice())
}

/// The block scratch: [`S`] blocks of [`B`] rows.
struct Block {
    x: DeviceBuffer<f32>,
    h: DeviceBuffer<f32>,
    y: DeviceBuffer<f32>,
    h16: DeviceBuffer<F16>,
    /// The head's rows, compacted: `[S * 7][2304]`.
    hc16: DeviceBuffer<F16>,
    a16: DeviceBuffer<F16>,
    q: DeviceBuffer<f32>,
    o16: DeviceBuffer<F16>,
    /// The selector's codebook rows of every block row's candidates and of
    /// the anchors, F32.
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
    /// The draft-only Q2_K copy of the head's rows (`head2`).
    head2: DeviceBuffer<u8>,
    cand_v: DeviceBuffer<f32>,
    cand_x: DeviceBuffer<f32>,
    cand_i: DeviceIndices,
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
}

/// The decode steps' injection scratch: [`INJECT_ROWS`] rows.
struct Inject {
    f16: DeviceBuffer<F16>,
    c16: DeviceBuffer<F16>,
    c: DeviceBuffer<f32>,
    kraw: DeviceBuffer<f32>,
    vraw: DeviceBuffer<f32>,
}

/// The prefill injection's scratch (`SetPrefillScratch`): up to `rows` rows
/// of the encoded context (F32, F16), one layer's K and V, and the dense
/// GEMMs' work items of 128-row and (for a Q8_0 fc) 64-row tiles.
struct Prefill {
    rows: usize,
    c: DeviceBuffer<f32>,
    c16: DeviceBuffer<F16>,
    k: DeviceBuffer<f32>,
    v: DeviceBuffer<f32>,
    items: DeviceIndices,
    fc_items: DeviceIndices,
}

/// One session's rows of an injection pass (`Piece`): `n` rows of
/// `rows[row]` from its row `from`, at position `pos0`.
struct Piece {
    row: usize,
    from: usize,
    pos0: usize,
    n: usize,
}

pub(super) struct Dflash2 {
    w: Weights,
    theta: f32,
    eps: f32,
    softcap: f32,
    /// The target's text rows (`target.vocab`), the head rows the drafter
    /// scores (rounded up to 16) and the codebooks' rows.
    vocab: u32,
    head_rows: usize,
    codebook_rows: usize,
    weight_bytes: usize,
    quant: Quant,
    blk: Block,
    inj: Inject,
    pf: Option<Prefill>,
    /// Pinned staging (`h_in`, `h_out`): the anchors and positions, and the
    /// drafts and confidences (`[S][2][B]`, as bits).
    h_anchor: PinnedBuffer<u32>,
    h_pos: PinnedBuffer<u32>,
    h_out: PinnedBuffer<u32>,
}

/// `Loader`: the weights queued for one upload, in the order they are
/// taken back.
struct Queue<'s> {
    up: WeightLoader<'s>,
    total: usize,
    f32s: Vec<Pending<f32>>,
    mats: Vec<(Pending<u8>, GgmlType)>,
}

fn bad<T>(why: impl std::fmt::Display) -> Result<T> {
    Err(Error::Failed(why.to_string()))
}

impl Queue<'_> {
    /// `L.F32`.
    fn f32(
        &mut self,
        gguf: &Gguf<'_>,
        file: &Arc<MappedFile>,
        name: &str,
        elements: u64,
    ) -> Result<()> {
        let Some(t) = gguf.tensor(name) else {
            return bad(format!("missing tensor {name}"));
        };
        if t.ty != GgmlType::F32 || t.elements() != elements {
            return bad(format!("unexpected tensor {name}"));
        }
        let len = usize::try_from(elements).or_else(|_| bad("tensor too large"))?;
        self.f32s.push(self.up.add::<f32>(file, t.offset, len)?);
        self.total += t.bytes;
        Ok(())
    }

    /// `L.W`: Q8_0 (convert_dflash2.py) or the Q4_K_M recipe's Q4_K / Q6_K
    /// (llama-quantize of the BF16 GGUF).
    fn w(
        &mut self,
        gguf: &Gguf<'_>,
        file: &Arc<MappedFile>,
        name: &str,
        rows: u64,
        cols: u64,
    ) -> Result<()> {
        let Some(t) = gguf.tensor(name) else {
            return bad(format!("missing tensor {name}"));
        };
        if !matches!(t.ty, GgmlType::Q8_0 | GgmlType::Q4K | GgmlType::Q6K)
            || t.elements() != rows * cols
        {
            return bad(format!("unexpected tensor {name} (Q8_0, Q4_K or Q6_K)"));
        }
        self.mats.push((self.up.add::<u8>(file, t.offset, t.bytes)?, t.ty));
        self.total += t.bytes;
        Ok(())
    }
}

/// The launches of `Gemv` over matrices of the types `types`, in order: the
/// Q8_0 matrices three a launch, then the Q4_K and the Q6_K matrices up to
/// [`d2::MAX_GEMV_MATS`] a launch, each launch's matrices in their order.
fn gemv_launches(types: &[GgmlType]) -> Vec<(GgmlType, Vec<usize>)> {
    let mut out = Vec::new();
    for ty in [GgmlType::Q8_0, GgmlType::Q4K, GgmlType::Q6K] {
        // Q8_0: three matrices per launch; K-quants: all of them
        let cap = if ty == GgmlType::Q8_0 { GEMV8_MATS } else { d2::MAX_GEMV_MATS };
        let mut i0 = 0;
        while i0 < types.len() {
            let mut pick = Vec::with_capacity(cap);
            while i0 < types.len() && pick.len() < cap {
                if types[i0] == ty {
                    pick.push(i0);
                }
                i0 += 1;
            }
            if pick.is_empty() {
                break;
            }
            out.push((ty, pick));
        }
    }
    out
}

/// `y[i] = W[i] x` for the matrices `w` (up to 12) of one input `x16` (rows
/// of `k` F16 values, `Gemv`): int8 WMMA launches per weight type (Q8_0: up
/// to three matrices each; Q4_K, Q6_K: all), the input quantized once per
/// format family. `ready`: the producer of x already wrote its K-quant int8
/// copy (Kq).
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
) -> Result<()> {
    let (mut kquant, mut q8) = (ready, false);
    let types: Vec<GgmlType> = w.iter().map(|m| m.ty).collect();
    for (ty, pick) in gemv_launches(&types) {
        let n = pick.len() as u32;
        let ws: Vec<DeviceSlice<'_, u8>> = pick.iter().map(|&i| w[i].w.view()).collect();
        let mm: Vec<u32> = pick.iter().map(|&i| m[i]).collect();
        let mut yy: Vec<DeviceSliceMut<'_, f32>> = y
            .iter_mut()
            .enumerate()
            .filter(|(i, _)| pick.contains(i))
            .map(|(_, s)| s.reborrow())
            .collect();
        if ty == GgmlType::Q8_0 {
            if !q8 {
                launched(
                    k::q8_quant_q8(
                        stream,
                        x16,
                        rows,
                        k,
                        quant.qa8.as_mut_slice(),
                        quant.qs8.as_mut_slice(),
                    ),
                    "q8_quant_q8",
                )?;
            }
            q8 = true;
            launched(
                k::q8_gemv8nq(
                    stream,
                    n,
                    &ws,
                    &mm,
                    k,
                    &mut yy,
                    rows,
                    quant.qa8.as_slice(),
                    quant.qs8.as_slice(),
                ),
                "q8_gemv8nq",
            )?;
        } else if kquant {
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
                    Some(quant.xs16.as_slice()),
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
                    Some(quant.xs16.as_mut_slice()),
                ),
                "d2_gemv_k",
            )?;
            kquant = true;
        }
    }
    Ok(())
}

/// A session's drafter context holds the five layers.
fn check_state(st: &State) -> Result<()> {
    if st.k.len() < LAYERS || st.v.len() < LAYERS || st.cap.len() < LAYERS {
        return fail("a session's drafter context lacks layers");
    }
    Ok(())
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

impl Dflash2 {
    /// `OpenDflash2`.
    pub(super) fn open(
        stream: &Stream,
        file: &Arc<MappedFile>,
        gguf: &Gguf<'_>,
        target: &Target<'_>,
    ) -> Result<Self> {
        Self::load(stream, file, gguf, target)
            .map_err(|e| Error::Failed(format!("inkling2: DFlash2 draft: {e}")))
    }

    fn load(
        stream: &Stream,
        file: &Arc<MappedFile>,
        r: &Gguf<'_>,
        target: &Target<'_>,
    ) -> Result<Self> {
        if r.string("general.architecture") != Some(&b"dflash"[..]) {
            return bad("not a DFlash2 GGUF");
        }
        if r.tensor("selector_hidden.weight").is_none() && r.u32("dflash.block_count") == Some(3) {
            return bad("a DSpark drafter; Inkling 2 Mini drafts with DFlash2 \
                 (Inkling-2-Mini-DFlash2-Q4_K_M.gguf) only");
        }
        let hyper = [
            ("dflash.block_count", 5),
            ("dflash.embedding_length", 2304),
            ("dflash.feed_forward_length", 6912),
            ("dflash.attention.head_count", 32),
            ("dflash.attention.head_count_kv", 8),
            ("dflash.block_size", 8),
            ("dflash.conv_kernel_size", 2),
            ("dflash.conv_group_size", 16),
            ("dflash.selector_rank", 256),
            ("dflash.selector_top_k", 16),
            ("dflash.attention.sliding_window", 2048),
        ];
        if hyper.iter().any(|&(key, want)| r.u32(key) != Some(want)) {
            return bad("unsupported DFlash2 hyperparameters");
        }
        if r.string("dflash.selector_softcap_mode").unwrap_or(b"after_correction")
            != b"after_correction"
        {
            return bad("unsupported DFlash2 selector softcap mode");
        }
        // the inputs of visits 5, 23 and 41 and the final norm (the features
        // the engine captures)
        let ids: Vec<i64> = match r.metadata("dflash.target_layers") {
            Some(Value::UIntArray(v)) => v.iter().map(|&x| x as i64).collect(),
            Some(Value::IntArray(v)) => v.clone(),
            _ => Vec::new(),
        };
        if ids != [5, 23, 41, 48] {
            return bad("unsupported DFlash2 target layers");
        }
        let theta = r.f32("dflash.rope.freq_base").unwrap_or(1e4);
        let eps = r.f32("dflash.attention.layer_norm_rms_epsilon").unwrap_or(1e-6);
        let softcap = r.f32("dflash.final_logit_softcapping").unwrap_or(30.0);
        let mask_id = r.u32("tokenizer.ggml.mask_token_id").unwrap_or(200_056);
        let vocab = target.vocab;
        if mask_id >= vocab {
            return bad("DFlash2 mask token outside the vocabulary");
        }
        let head_rows = (vocab as usize).div_ceil(16) * 16;
        let head_rows32 = u32_of(head_rows, "head rows")?;
        let codebook = r.tensor("selector_predecessor.weight");
        let Some(codebook) = codebook
            .filter(|t| t.elements().is_multiple_of(256) && t.elements() / 256 >= head_rows as u64)
        else {
            return bad("unexpected DFlash2 selector codebooks");
        };
        let v_rows = codebook.elements() / 256;
        let codebook_rows = usize::try_from(v_rows).or_else(|_| bad("codebooks too large"))?;

        let mut q = Queue {
            up: WeightLoader::new(stream, Placement::DirectCopy),
            total: 0,
            f32s: Vec::new(),
            mats: Vec::new(),
        };
        let e = E as u64;
        q.w(r, file, "fc.weight", 2304, 9216)?;
        q.f32(r, file, "enc.output_norm.weight", e)?;
        q.f32(r, file, "output_norm.weight", e)?;
        q.w(r, file, "selector_hidden.weight", 256, 2304)?;
        q.w(r, file, "selector_predecessor.weight", v_rows, 256)?;
        q.w(r, file, "selector_successor.weight", v_rows, 256)?;
        for l in 0..LAYERS {
            let b = format!("blk.{l}.");
            q.f32(r, file, &format!("{b}attn_norm.weight"), e)?;
            q.f32(r, file, &format!("{b}ffn_norm.weight"), e)?;
            q.f32(r, file, &format!("{b}attn_q_norm.weight"), 128)?;
            q.f32(r, file, &format!("{b}attn_k_norm.weight"), 128)?;
            q.w(r, file, &format!("{b}attn_q.weight"), 4096, 2304)?;
            q.w(r, file, &format!("{b}attn_k.weight"), 1024, 2304)?;
            q.w(r, file, &format!("{b}attn_v.weight"), 1024, 2304)?;
            q.w(r, file, &format!("{b}attn_output.weight"), 2304, 4096)?;
            q.w(r, file, &format!("{b}ffn_gate.weight"), 6912, 2304)?;
            q.w(r, file, &format!("{b}ffn_up.weight"), 6912, 2304)?;
            q.w(r, file, &format!("{b}ffn_down.weight"), 2304, 6912)?;
            q.f32(r, file, &format!("{b}attn_conv_base"), 4 * e)?;
            q.f32(r, file, &format!("{b}ffn_conv_base"), 4 * e)?;
            q.w(r, file, &format!("{b}attn_conv_proj.weight"), d2::CONV_COEF as u64, 2304)?;
            q.w(r, file, &format!("{b}ffn_conv_proj.weight"), d2::CONV_COEF as u64, 2304)?;
        }
        let Queue { up, total, f32s, mats } = q;
        // complete on return, also after a failed copy
        let loaded = up.finish()?;
        let mut f32s = f32s.into_iter().map(|p| loaded.get(p));
        let mut mats = mats.into_iter().map(|(p, ty)| Mat { w: loaded.get(p), ty });
        let missing = || Error::Failed("weight upload".into());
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
        let weight_bytes = total;

        let quant = Quant {
            // GEMV quantization scratch for 64 rows of up to 9216 inputs
            qa: alloc(stream, d2::quant_bytes(d2::GEMV_ROWS, d2::GEMV_K))?,
            qs: alloc(stream, d2::quant_scales(d2::GEMV_ROWS, d2::GEMV_K))?,
            xs: alloc(stream, d2::quant_scales(d2::GEMV_ROWS, d2::GEMV_K))?,
            xs16: alloc(stream, d2::quant_sums16(d2::GEMV_ROWS, d2::GEMV_K))?,
            qa8: alloc(stream, d2::quant_bytes(d2::GEMV_ROWS, d2::GEMV_K))?,
            qs8: alloc(stream, d2::quant_scales(d2::GEMV_ROWS, d2::GEMV_K))?,
        };
        let mut blk = Block {
            x: alloc(stream, R * E)?,
            h: alloc(stream, R * E)?,
            y: alloc(stream, R * E)?,
            h16: alloc(stream, R * E)?,
            hc16: alloc(stream, R * E)?,
            a16: alloc(stream, R * FF)?,
            q: alloc(stream, R * Q)?,
            o16: alloc(stream, R * Q)?,
            succ_f: alloc(stream, R * d2::TOP_K * d2::RANK)?,
            pred_f: alloc(stream, R * d2::TOP_K * d2::RANK)?,
            panc_f: alloc(stream, S * d2::RANK)?,
            k: alloc(stream, R * KV)?,
            v: alloc(stream, R * KV)?,
            g: alloc(stream, R * FF)?,
            u: alloc(stream, R * FF)?,
            coef: alloc(stream, R * d2::CONV_COEF)?,
            hid: alloc(stream, R * d2::RANK)?,
            logits: alloc(stream, R * head_rows)?,
            head2: alloc(stream, d2::q2k_bytes(head_rows, E))?,
            cand_v: alloc(stream, R * d2::SHORTLIST)?,
            cand_x: alloc(stream, R * d2::SHORTLIST)?,
            cand_i: indices(stream, R * d2::SHORTLIST, vocab)?,
            wsa: alloc(stream, d2::attn_ws_floats(d2::ATTN_SPLITS))?,
            tk_ws: alloc(stream, d2::top_k_workspace(R, head_rows))?,
            tk_vals: alloc(stream, R * d2::TOP_K)?,
            tk_list: alloc(stream, R * d2::TOP_K)?,
            tk_ids: indices(stream, R * d2::TOP_K, vocab)?,
            mask: alloc(stream, E)?,
            d_anchor: indices(stream, S, vocab)?,
            d_pos: indices(stream, S, POS_BOUND)?,
            d_tok: alloc(stream, S * B)?,
            d_conf: alloc(stream, S * B)?,
        };
        launched(
            k::d2_q8_to_q2k(stream, target.output, head_rows32, E32, blk.head2.as_mut_slice()),
            "d2_q8_to_q2k",
        )?;
        let inj = Inject {
            f16: alloc(stream, INJECT_ROWS * FEATURE_FLOATS)?,
            c16: alloc(stream, INJECT_ROWS * E)?,
            c: alloc(stream, INJECT_ROWS * E)?,
            kraw: alloc(stream, LAYERS * INJECT_ROWS * KV)?,
            vraw: alloc(stream, LAYERS * INJECT_ROWS * KV)?,
        };
        let h_anchor = pinned(S)?;
        let h_pos = pinned(S)?;
        let h_out = pinned(2 * S * B)?;
        // The mask row: the target's normed embedding of the mask token.
        stream.upload_indices(&[mask_id], &mut blk.d_anchor)?;
        k::q8_embed(
            stream,
            target.token_embd,
            target.token_embd_norm,
            blk.d_anchor.slice(0..1),
            blk.y.slice(0..E),
            w.layers[0].attn_norm.view(),
            blk.x.as_mut_slice(),
            blk.h.as_mut_slice(),
            blk.h16.as_mut_slice(),
            eps,
            vocab as usize,
        )?;
        stream.copy(blk.x.slice(0..E), blk.mask.as_mut_slice())?;
        stream.synchronize()?;
        file.release_pages();
        Ok(Self {
            w,
            theta,
            eps,
            softcap,
            vocab,
            head_rows,
            codebook_rows,
            weight_bytes,
            quant,
            blk,
            inj,
            pf: None,
            h_anchor,
            h_pos,
            h_out,
        })
    }

    pub(super) fn weight_bytes(&self) -> usize {
        self.weight_bytes
    }

    /// The drafter reads the target it was opened with.
    fn check_target(&self, target: &Target<'_>) -> Result<()> {
        if target.vocab != self.vocab {
            return fail("the target's vocabulary differs from the drafter's");
        }
        Ok(())
    }

    /// `D2Inject`: the rows of every session behind one read of the context
    /// weights (a session's rows in chunks when they exceed one GEMV).
    pub(super) fn inject_rows(
        &mut self,
        stream: &Stream,
        target: &Target<'_>,
        rows: &mut [Rows<'_>],
    ) -> Result<()> {
        self.check_target(target)?;
        for r in rows.iter().filter(|r| r.n > 0) {
            check_state(r.st)?;
            if r.feats.len() < r.n * FEATURE_FLOATS {
                return fail("injection features shorter than their rows");
            }
        }
        // One pass: the pieces (session rows) of up to INJECT_ROWS rows in
        // all.
        let mut buf: Vec<Piece> = Vec::with_capacity(S);
        let mut mbuf = 0;
        for ri in 0..rows.len() {
            let (n, pos0) = (rows[ri].n, rows[ri].pos0);
            if n == 0 {
                continue;
            }
            let st = &mut *rows[ri].st;
            if pos0 > st.valid || pos0 < st.first {
                st.first = pos0; // a gap: the context before pos0 is missing
            }
            let mut done = 0;
            while done < n {
                if mbuf == INJECT_ROWS || buf.len() == S {
                    self.inject_pass(stream, rows, &buf, mbuf)?;
                    buf.clear();
                    mbuf = 0;
                }
                let m = (n - done).min(INJECT_ROWS - mbuf);
                buf.push(Piece { row: ri, from: done, pos0: pos0 + done, n: m });
                mbuf += m;
                done += m;
            }
            let st = &mut *rows[ri].st;
            st.valid = pos0 + n;
            // no Markov vector: keep its position with the context
            // (checkpoints and restores check it)
            st.f_pos = Some(st.valid - 1);
        }
        if !buf.is_empty() {
            self.inject_pass(stream, rows, &buf, mbuf)?;
        }
        Ok(())
    }

    /// One injection pass of `m` rows in all (`pass`).
    fn inject_pass(
        &mut self,
        stream: &Stream,
        rows: &mut [Rows<'_>],
        ps: &[Piece],
        m: usize,
    ) -> Result<()> {
        let Self { w, theta, eps, quant, inj, .. } = self;
        let (theta, eps) = (*theta, *eps);
        let kv = INJECT_ROWS * KV;
        let wkv: Vec<&Mat> = w.layers.iter().flat_map(|y| [&y.wk, &y.wv]).collect();
        // the features and the encoded rows straight into the K-quant GEMVs'
        // int8 inputs when every matrix takes them
        let kq_kv = all_k(&wkv);
        let kq_fc = all_k(&[&w.fc]);
        let m32 = m as u32;
        let mut off = 0;
        for p in ps {
            let f =
                rows[p.row].feats.range(p.from * FEATURE_FLOATS..(p.from + p.n) * FEATURE_FLOATS);
            if kq_fc {
                launched(
                    k::d2_quant_f32(
                        stream,
                        f,
                        p.n as u32,
                        d2::FEAT as u32,
                        quant.qa.as_mut_slice(),
                        quant.qs.as_mut_slice(),
                        quant.xs.as_mut_slice(),
                        off as u32,
                    ),
                    "d2_quant_f32",
                )?;
            } else {
                launched(
                    k::q8_to_half(
                        stream,
                        f,
                        p.n * FEATURE_FLOATS,
                        inj.f16.slice_mut(off * FEATURE_FLOATS..(off + p.n) * FEATURE_FLOATS),
                    ),
                    "q8_to_half",
                )?;
            }
            off += p.n;
        }
        gemv(
            stream,
            quant,
            &[&w.fc],
            &[E32],
            d2::FEAT as u32,
            inj.f16.as_slice(),
            &mut [inj.c.as_mut_slice()],
            m32,
            kq_fc,
        )?;
        {
            let (qa, qs, xs) = quant.kq(kq_kv);
            launched(
                k::d2_rms_norm(
                    stream,
                    inj.c.as_slice(),
                    w.enc_norm.view(),
                    None,
                    Some(inj.c16.as_mut_slice()),
                    m32,
                    eps,
                    qa,
                    qs,
                    xs,
                ),
                "d2_rms_norm",
            )?;
        }
        // every layer's K and V of the same encoded rows, quantized once
        {
            let ks = blocks(inj.kraw.as_mut_slice(), kv, LAYERS);
            let vs = blocks(inj.vraw.as_mut_slice(), kv, LAYERS);
            let mut y: Vec<DeviceSliceMut<'_, f32>> =
                ks.into_iter().zip(vs).flat_map(|(k, v)| [k, v]).collect();
            gemv(
                stream,
                quant,
                &wkv,
                &[KV32; 2 * LAYERS],
                E32,
                inj.c16.as_slice(),
                &mut y,
                m32,
                kq_kv,
            )?;
        }
        let knorm: Vec<DeviceSlice<'_, f32>> = w.layers.iter().map(|y| y.k_norm.view()).collect();
        off = 0;
        for p in ps {
            let st = &mut *rows[p.row].st;
            let kk: Vec<DeviceSlice<'_, f32>> =
                (0..LAYERS).map(|l| inj.kraw.slice(l * kv + off * KV..(l + 1) * kv)).collect();
            let vv: Vec<DeviceSlice<'_, f32>> =
                (0..LAYERS).map(|l| inj.vraw.slice(l * kv + off * KV..(l + 1) * kv)).collect();
            let cap = st.cap[..LAYERS]
                .iter()
                .map(|&c| u32_of(c, "context rows"))
                .collect::<Result<Vec<u32>>>()?;
            let mut kc: Vec<DeviceSliceMut<'_, F16>> =
                st.k[..LAYERS].iter_mut().map(|b| b.as_mut_slice()).collect();
            let mut vc: Vec<DeviceSliceMut<'_, F16>> =
                st.v[..LAYERS].iter_mut().map(|b| b.as_mut_slice()).collect();
            launched(
                k::d2_kv_store5(
                    stream,
                    LAYERS as u32,
                    &kk,
                    &vv,
                    &knorm,
                    &mut kc,
                    &mut vc,
                    &cap,
                    KV32,
                    u32_of(p.pos0, "position")?,
                    p.n as u32,
                    theta,
                    eps,
                ),
                "d2_kv_store5",
            )?;
            off += p.n;
        }
        Ok(())
    }

    /// `PrefillScratchFloats` + `SetPrefillScratch`: the scratch of the
    /// prefill injection for up to `rows` rows a call (at most
    /// [`PREFILL_CHUNK`] a chunk).
    pub(super) fn ensure_prefill_scratch(&mut self, stream: &Stream, rows: usize) -> Result<()> {
        let rows = rows.min(PREFILL_CHUNK);
        if self.pf.as_ref().is_some_and(|p| p.rows == rows) {
            return Ok(());
        }
        self.pf = None;
        if rows == 0 {
            return Ok(());
        }
        // two work-item lists of rows / 64 + 1 slots, every value at most
        // the rows
        let slots = rows / 64 + 1;
        let bound = u32_of(rows + 1, "prefill rows")?;
        self.pf = Some(Prefill {
            rows,
            c: alloc(stream, rows * E)?,
            c16: alloc(stream, rows * E)?,
            k: alloc(stream, rows * KV)?,
            v: alloc(stream, rows * KV)?,
            items: indices(stream, 1 + 3 * slots, bound)?,
            fc_items: indices(stream, 1 + 3 * slots, bound)?,
        });
        Ok(())
    }

    /// `InjectPrefill16`: the features as F16 (`[n][4][2304]`) through dense
    /// F16 GEMMs in chunks of the scratch's rows.
    pub(super) fn inject_prefill16(
        &mut self,
        stream: &Stream,
        target: &Target<'_>,
        st: &mut State,
        feats: DeviceSlice<'_, F16>,
        pos0: usize,
        n: usize,
    ) -> Result<()> {
        self.check_target(target)?;
        if n == 0 {
            return Ok(());
        }
        let Self { w, theta, eps, pf, .. } = self;
        let (theta, eps) = (*theta, *eps);
        let Some(pf) = pf.as_mut() else {
            return fail("no prefill injection scratch");
        };
        check_state(st)?;
        if feats.len() < n * FEATURE_FLOATS {
            return fail("prefill features shorter than their rows");
        }
        if pos0 > st.valid || pos0 < st.first {
            st.first = pos0; // a gap: the context before pos0 is missing
        }
        let fc_q8 = w.fc.ty == GgmlType::Q8_0;
        let item_bound = pf.rows + 1;
        let mut done = 0;
        while done < n {
            let m = (n - done).min(pf.rows);
            let m32 = m as u32;
            // 128-row items (64 for a Q8_0 fc: GemmDense's 128-row kernel
            // takes K 2304 and 3072)
            let len128 = 1 + 3 * m.div_ceil(128);
            let len64 = 1 + 3 * m.div_ceil(64);
            k::gemm_dense_items(stream, pf.items.slice_mut(0..len128), m32, 128)?;
            if fc_q8 {
                k::gemm_dense_items(stream, pf.fc_items.slice_mut(0..len64), m32, 64)?;
            }
            let (fc_items, fc_tile) = if fc_q8 {
                (pf.fc_items.slice(0..len64), 64)
            } else {
                (pf.items.slice(0..len128), 128)
            };
            launched(
                k::gemm_dense_k(
                    stream,
                    w.fc.q(),
                    E32,
                    d2::FEAT as u32,
                    feats.range(done * FEATURE_FLOATS..(done + m) * FEATURE_FLOATS),
                    pf.c.as_mut_slice(),
                    fc_items,
                    m32,
                    fc_tile,
                    item_bound,
                ),
                "gemm_dense_k",
            )?;
            launched(
                k::d2_rms_norm(
                    stream,
                    pf.c.as_slice(),
                    w.enc_norm.view(),
                    None,
                    Some(pf.c16.as_mut_slice()),
                    m32,
                    eps,
                    None,
                    None,
                    None,
                ),
                "d2_rms_norm",
            )?;
            let at = u32_of(pos0 + done, "position")?;
            for (l, ly) in w.layers.iter().enumerate() {
                for (wm, out) in [(&ly.wk, &mut pf.k), (&ly.wv, &mut pf.v)] {
                    launched(
                        k::gemm_dense_k(
                            stream,
                            wm.q(),
                            KV32,
                            E32,
                            pf.c16.as_slice(),
                            out.as_mut_slice(),
                            pf.items.slice(0..len128),
                            m32,
                            128,
                            item_bound,
                        ),
                        "gemm_dense_k",
                    )?;
                }
                launched(
                    k::d2_kv_store5(
                        stream,
                        1,
                        &[pf.k.as_slice()],
                        &[pf.v.as_slice()],
                        &[ly.k_norm.view()],
                        &mut [st.k[l].as_mut_slice()],
                        &mut [st.v[l].as_mut_slice()],
                        &[u32_of(st.cap[l], "context rows")?],
                        KV32,
                        at,
                        m32,
                        theta,
                        eps,
                    ),
                    "d2_kv_store5",
                )?;
            }
            done += pf.rows;
        }
        st.valid = pos0 + n;
        st.f_pos = Some(st.valid - 1);
        Ok(())
    }

    /// `D2ProposeBatch`.
    pub(super) fn propose_batch(
        &mut self,
        stream: &Stream,
        target: &Target<'_>,
        req: &mut [Request<'_>],
    ) -> Result<()> {
        let ns = req.len();
        if !(1..=S).contains(&ns) {
            return fail("bad proposal batch");
        }
        self.check_target(target)?;
        let Self {
            w,
            theta,
            eps,
            softcap,
            vocab,
            head_rows,
            codebook_rows,
            quant,
            blk,
            h_anchor,
            h_pos,
            h_out,
            ..
        } = self;
        let (theta, eps, softcap, vocab) = (*theta, *eps, *softcap, *vocab);
        let (head_rows, codebook_rows) = (*head_rows, *codebook_rows);
        let mut nmax = 0;
        {
            let anchors = h_anchor.host_mut()?;
            let positions = h_pos.host_mut()?;
            for (g, r) in req.iter_mut().enumerate() {
                r.n = r.n.min(MAX_DRAFT);
                r.done = 0;
                nmax = nmax.max(r.n);
                // the kernels' int32 values (refused below when negative)
                anchors[g] = r.anchor as u32;
                positions[g] = u32::try_from(r.pos).unwrap_or(u32::MAX);
            }
        }
        if nmax == 0 {
            return Ok(());
        }
        for r in req.iter() {
            check_state(r.st)?;
            if r.out.len() < r.n || r.confidence.as_ref().is_some_and(|c| c.len() < r.n) {
                return fail("proposal outputs shorter than their drafts");
            }
        }
        stream.upload_indices_async(h_anchor, ns, &mut blk.d_anchor)?;
        stream.upload_indices_async(h_pos, ns, &mut blk.d_pos)?;
        let row = |g: usize| g * B;
        let rows = (B * ns) as u32;
        let kq_ac0 = all_k(&[&w.layers[0].aconv]);
        {
            let (qa, qs, xs) = quant.kq(kq_ac0);
            launched(
                k::d2_embed(
                    stream,
                    target.token_embd,
                    target.token_embd_norm,
                    blk.d_anchor.slice(0..ns),
                    blk.mask.as_slice(),
                    w.layers[0].attn_norm.view(),
                    blk.x.as_mut_slice(),
                    blk.h.as_mut_slice(),
                    f16(kq_ac0, &mut blk.h16),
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
        // Each producer writes the int8 copy its K-quant consumers read (Kq).
        for l in 0..LAYERS {
            let ly = &w.layers[l];
            let kq_ac = all_k(&[&ly.aconv]);
            let kq_qkv = all_k(&[&ly.wq, &ly.wk, &ly.wv]);
            let kq_o = all_k(&[&ly.wo]);
            let kq_fc = all_k(&[&ly.fconv]);
            let kq_gu = all_k(&[&ly.wg, &ly.wu]);
            let kq_d = all_k(&[&ly.wd]);
            // attention, wrapped in the attention convolution (the previous
            // layer's norm wrote this one's int8 input)
            gemv(
                stream,
                quant,
                &[&ly.aconv],
                &[d2::CONV_COEF as u32],
                E32,
                blk.h16.as_slice(),
                &mut [blk.coef.as_mut_slice()],
                rows,
                kq_ac,
            )?;
            {
                let (qa, qs, xs) = quant.kq(kq_qkv);
                launched(
                    k::d2_dyn_conv(
                        stream,
                        blk.h.as_slice(),
                        blk.coef.as_slice(),
                        ly.aconv_base.view(),
                        0,
                        None,
                        f16(kq_qkv, &mut blk.a16),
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
                &[Q as u32, KV32, KV32],
                E32,
                blk.a16.as_slice(),
                &mut [blk.q.as_mut_slice(), blk.k.as_mut_slice(), blk.v.as_mut_slice()],
                rows,
                kq_qkv,
            )?;
            for (g, rq) in req.iter().enumerate() {
                let st = &*rq.st;
                let r0 = row(g);
                let (qr, kr) = (r0 * Q..(r0 + B) * Q, r0 * KV..(r0 + B) * KV);
                k::d2_qk_norm_rope(
                    stream,
                    blk.q.slice_mut(qr.clone()),
                    blk.k.slice_mut(kr.clone()),
                    ly.q_norm.view(),
                    ly.k_norm.view(),
                    blk.d_pos.slice(g..g + 1),
                    theta,
                    eps,
                )?;
                // block row 0 sees keys within 2047 positions (the
                // checkpoint's q - k < 2048); later rows reach as far
                let window = WINDOW - 1;
                let lo = st.first.max(rq.pos.saturating_sub(window));
                let nkeys = rq.pos.saturating_sub(lo) + B;
                // the wo input's int8 copy (session g's rows), else F16
                let (qa, qs, xs) = quant.kq(kq_o);
                launched(
                    k::d2_attn(
                        stream,
                        blk.q.slice(qr.clone()),
                        blk.k.slice(kr.clone()),
                        blk.v.slice(kr),
                        st.k[l].as_slice(),
                        st.v[l].as_slice(),
                        u32_of(st.cap[l], "context rows")?,
                        blk.d_pos.slice(g..g + 1),
                        window as u32,
                        u32_of(st.first, "context start")?,
                        blk.wsa.as_mut_slice(),
                        (!kq_o).then(|| blk.o16.slice_mut(qr)),
                        d2::attn_splits(nkeys) as u32,
                        qa,
                        qs,
                        xs,
                        r0 as u32,
                    ),
                    "d2_attn",
                )?;
            }
            gemv(
                stream,
                quant,
                &[&ly.wo],
                &[E32],
                Q as u32,
                blk.o16.as_slice(),
                &mut [blk.y.as_mut_slice()],
                rows,
                kq_o,
            )?;
            {
                let (qa, qs, xs) = quant.kq(kq_fc);
                launched(
                    k::d2_conv_add_norm(
                        stream,
                        blk.y.as_slice(),
                        blk.coef.as_slice(),
                        ly.aconv_base.view(),
                        blk.x.as_mut_slice(),
                        ly.ffn_norm.view(),
                        blk.h.as_mut_slice(),
                        f16(kq_fc, &mut blk.h16),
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
                kq_fc,
            )?;
            {
                let (qa, qs, xs) = quant.kq(kq_gu);
                launched(
                    k::d2_dyn_conv(
                        stream,
                        blk.h.as_slice(),
                        blk.coef.as_slice(),
                        ly.fconv_base.view(),
                        0,
                        None,
                        f16(kq_gu, &mut blk.a16),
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
                &[FF as u32, FF as u32],
                E32,
                blk.a16.as_slice(),
                &mut [blk.g.as_mut_slice(), blk.u.as_mut_slice()],
                rows,
                kq_gu,
            )?;
            {
                let (qa, qs, xs) = quant.kq(kq_d);
                launched(
                    k::d2_swiglu(
                        stream,
                        blk.g.as_slice(),
                        blk.u.as_slice(),
                        f16(kq_d, &mut blk.a16),
                        rows * FF as u32,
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
                FF as u32,
                blk.a16.as_slice(),
                &mut [blk.y.as_mut_slice()],
                rows,
                kq_d,
            )?;
            // the next layer's attention convolution reads the norm's int8
            // copy (the head compacts its rows and quantizes them itself)
            let next = w.layers.get(l + 1);
            let kq_next = next.is_some_and(|n| all_k(&[&n.aconv]));
            let norm = next.map_or(w.out_norm.view(), |n| n.attn_norm.view());
            let (qa, qs, xs) = quant.kq(kq_next);
            launched(
                k::d2_conv_add_norm(
                    stream,
                    blk.y.as_slice(),
                    blk.coef.as_slice(),
                    ly.fconv_base.view(),
                    blk.x.as_mut_slice(),
                    norm,
                    blk.h.as_mut_slice(),
                    f16(kq_next, &mut blk.h16),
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
        // proposal j of session g comes from block row j + 1, so session g
        // needs rows 1..n_g of its block (compacted, session after session;
        // one session's rows are already contiguous). Up to SHORTLIST_ROWS
        // rows: a shortlist from the Q2_K copy, its exact Q8_0 logits, the
        // best 16. More rows make the 2-bit GEMV compute bound (64 rows: 4.2
        // ms against 2.7 for the Q8_0 head), so they take the Q8_0 head's top
        // 16 directly.
        let mut off = [0usize; S];
        let mut hrows = 0;
        for (g, rq) in req.iter().enumerate() {
            off[g] = hrows;
            hrows += rq.n;
        }
        if ns > 1 {
            for (g, rq) in req.iter().enumerate().filter(|(_, rq)| rq.n > 0) {
                let src = (row(g) + 1) * E;
                stream.copy(
                    blk.h16.slice(src..src + rq.n * E),
                    blk.hc16.slice_mut(off[g] * E..(off[g] + rq.n) * E),
                )?;
            }
        }
        // one session: rows 1..n of its block
        let hh = if ns > 1 { blk.hc16.as_slice() } else { blk.h16.slice(E..R * E) };
        let hrows32 = hrows as u32;
        let head_rows32 = head_rows as u32;
        let nids = hrows * d2::TOP_K;
        let shortlist = hrows <= SHORTLIST_ROWS;
        if shortlist {
            launched(
                k::d2_gemv_k(
                    stream,
                    GgmlType::Q2K.id(),
                    1,
                    &[blk.head2.as_slice()],
                    &[head_rows32],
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
            launched(
                k::d2_top_k(
                    stream,
                    blk.logits.as_slice(),
                    head_rows32,
                    vocab,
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
                    target.output,
                    hh,
                    blk.cand_i.view(),
                    hrows32,
                    blk.cand_x.as_mut_slice(),
                    head_rows,
                ),
                "d2_rescore",
            )?;
            let Some(cand_i) = blk.cand_i.view().values().cast::<i32>() else {
                return fail("candidate ids");
            };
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
            launched(
                k::d2_bound_ids(
                    stream,
                    blk.tk_list.slice(0..nids),
                    nids as u32,
                    blk.tk_ids.slice_mut(0..nids),
                    vocab,
                ),
                "d2_bound_ids",
            )?;
        } else {
            launched(
                k::q8_gemv8(
                    stream,
                    target.output,
                    head_rows32,
                    E32,
                    hh,
                    blk.logits.as_mut_slice(),
                    hrows32,
                    quant.qa.as_mut_slice(),
                    quant.qs.as_mut_slice(),
                ),
                "q8_gemv8",
            )?;
            launched(
                k::d2_top_k(
                    stream,
                    blk.logits.as_slice(),
                    head_rows32,
                    vocab,
                    hrows32,
                    blk.tk_ws.as_mut_slice(),
                    blk.tk_vals.as_mut_slice(),
                    blk.tk_ids.view_mut(),
                    d2::TOP_K as u32,
                ),
                "d2_top_k",
            )?;
        }
        // the selector's K-quant GEMV reads the Q2_K head's int8 copy of the
        // rows (the Q8_0 head path quantizes them in its own format)
        gemv(
            stream,
            quant,
            &[&w.sel_hidden],
            &[RANK32],
            E32,
            hh,
            &mut [blk.hid.as_mut_slice()],
            hrows32,
            shortlist && all_k(&[&w.sel_hidden]),
        )?;
        // the codebook rows the walk reads, dequantized: every candidate's
        // successor and predecessor rows and the anchors' predecessor rows
        let rank = d2::RANK as i32;
        k::embed_rows(
            stream,
            w.scb.q(),
            rank,
            blk.tk_ids.slice(0..nids),
            nids as i32,
            blk.succ_f.as_mut_slice(),
            rank,
            codebook_rows,
        )?;
        k::embed_rows(
            stream,
            w.pcb.q(),
            rank,
            blk.tk_ids.slice(0..nids),
            nids as i32,
            blk.pred_f.as_mut_slice(),
            rank,
            codebook_rows,
        )?;
        k::embed_rows(
            stream,
            w.pcb.q(),
            rank,
            blk.d_anchor.slice(0..ns),
            ns as i32,
            blk.panc_f.as_mut_slice(),
            rank,
            codebook_rows,
        )?;
        {
            let Some(ids) = blk.tk_ids.view().values().cast::<i32>() else {
                return fail("candidate ids");
            };
            let cand = d2::TOP_K * d2::RANK;
            let mut tokens = blocks(blk.d_tok.as_mut_slice(), B, ns).into_iter();
            let mut confs = blocks(blk.d_conf.as_mut_slice(), B, ns).into_iter();
            let mut sb_vals = Vec::with_capacity(ns);
            let mut sb_ids = Vec::with_capacity(ns);
            let mut sb_hid = Vec::with_capacity(ns);
            let mut sb_sf = Vec::with_capacity(ns);
            let mut sb_pf = Vec::with_capacity(ns);
            let mut sb_pa = Vec::with_capacity(ns);
            let mut sb_tokens = Vec::with_capacity(ns);
            let mut sb_conf = Vec::with_capacity(ns);
            let mut sb_n = Vec::with_capacity(ns);
            let mut sb_temperature = Vec::with_capacity(ns);
            let mut sb_min_p = Vec::with_capacity(ns);
            let mut sb_u: [Vec<u32>; MAX_DRAFT] = Default::default();
            for (g, rq) in req.iter().enumerate() {
                let (t, c) = (tokens.next(), confs.next());
                let n = rq.n;
                if n == 0 {
                    continue;
                }
                let (Some(t), Some(c)) = (t, c) else {
                    return fail("proposal rows");
                };
                let o = off[g];
                sb_vals.push(blk.tk_vals.slice(o * d2::TOP_K..(o + n) * d2::TOP_K));
                sb_ids.push(ids.range(o * d2::TOP_K..(o + n) * d2::TOP_K));
                sb_hid.push(blk.hid.slice(o * d2::RANK..(o + n) * d2::RANK));
                sb_sf.push(blk.succ_f.slice(o * cand..(o + n) * cand));
                sb_pf.push(blk.pred_f.slice(o * cand..(o + n) * cand));
                sb_pa.push(blk.panc_f.slice(g * d2::RANK..(g + 1) * d2::RANK));
                sb_tokens.push(t.range(0..n));
                sb_conf.push(c.range(0..n));
                sb_n.push(n as u32);
                // greedy: temperature 0
                let (temperature, min_p, u) = rq
                    .coupled
                    .map_or((0.0, 0.0, [0.0; MAX_DRAFT]), |c| (c.temperature, c.min_p, c.u));
                sb_temperature.push(f32::to_bits(temperature));
                sb_min_p.push(f32::to_bits(min_p));
                for (j, uj) in u.iter().enumerate() {
                    sb_u[j].push(uj.to_bits());
                }
            }
            launched(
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
                    &sb_n,
                    &sb_temperature,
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
        {
            let mut dl = stream.begin_download(h_out)?;
            for (g, rq) in req.iter().enumerate() {
                let (r0, n) = (row(g), rq.n);
                let (Some(tok), Some(conf)) = (
                    blk.d_tok.slice(r0..r0 + n).cast::<u32>(),
                    blk.d_conf.slice(r0..r0 + n).cast::<u32>(),
                ) else {
                    return fail("draft rows");
                };
                dl.copy_2d(tok, n, 2 * r0, n, n, 1)?;
                dl.copy_2d(conf, n, 2 * r0 + B, n, n, 1)?;
            }
            dl.finish()?;
        }
        stream.synchronize()?;
        let host = h_out.host()?;
        for (g, rq) in req.iter_mut().enumerate() {
            let (base, n) = (2 * row(g), rq.n);
            let tok: Vec<i32> = host[base..base + n].iter().map(|&v| v as i32).collect();
            let conf: Vec<f32> =
                host[base + B..base + B + n].iter().map(|&v| f32::from_bits(v)).collect();
            let mut done = n;
            if let Some(more) = rq.more.as_mut() {
                for i in 1..n {
                    if !more(i, &conf) {
                        done = i;
                        break;
                    }
                }
            }
            rq.out[..done].copy_from_slice(&tok[..done]);
            if let Some(c) = rq.confidence.as_deref_mut() {
                c[..done].copy_from_slice(&conf[..done]);
            }
            rq.done = done;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gemvs_launch_q8_0_by_three_then_each_k_quant_together() {
        use GgmlType::{Q4K, Q6K, Q8_0};
        let types = [Q8_0, Q4K, Q8_0, Q8_0, Q8_0, Q6K, Q4K];
        assert_eq!(
            gemv_launches(&types),
            [(Q8_0, vec![0, 2, 3]), (Q8_0, vec![4]), (Q4K, vec![1, 6]), (Q6K, vec![5])]
        );
        // D2Inject's ten K/V projections: one K-quant launch, or four Q8_0
        assert_eq!(gemv_launches(&[Q4K; 10]), [(Q4K, (0..10).collect())]);
        let q8: Vec<usize> = gemv_launches(&[Q8_0; 10]).iter().map(|(_, p)| p.len()).collect();
        assert_eq!(q8, [3, 3, 3, 1]);
        assert!(gemv_launches(&[]).is_empty());
    }
}
