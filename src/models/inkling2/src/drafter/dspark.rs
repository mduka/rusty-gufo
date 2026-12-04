//! The DSpark drafter (`dspark.cpp`'s `Drafter::Impl`): Unsloth's
//! dspark-Inkling-2-Mini GGUF, three context layers and the Markov head.
//!
//! Every launch, its arguments and order, the stream synchronisations and
//! the host computations are `dspark.cpp`'s, so the drafts are the C++
//! drafter's. What differs is how buffers reach the device:
//! - the dense GEMMs' work items come from `gemm_dense_items` on the device
//!   (the launch contract takes no other) instead of three copies from a
//!   host array; the values are the C++ items (`fast::DenseItemsOf`'s
//!   layout), preset for 1 to 8 rows as `small_items` are;
//! - the anchor, position and Markov-token uploads come from three pinned
//!   buffers instead of one (a pinned buffer here waits for its last copy
//!   before the next starts), and the drafts and probabilities come back
//!   into two (tokens and probabilities) instead of one float buffer, as
//!   one-row 2D copies that stay in flight together (`begin_download`);
//! - the weights share the loader's arenas (as the engine's do), and the
//!   load-time kernels and copies run on the engine's stream, each followed
//!   by the synchronisation the C++ `hipMemcpy` on the null stream implies;
//! - an anchor at or past the text vocabulary is refused by the index
//!   upload (it would index past `markov_w1`), as is a vocabulary smaller
//!   than the proposal head (`ProposeBatch` reads `kHeadRows` rows).

use std::sync::Arc;

use gufo_core::gguf::{Gguf, Tensor, Value};
use gufo_hip::{
    Bf16, DeviceBuffer, DeviceCopy, DeviceIndices, DeviceSlice, DeviceSliceMut, DeviceTensor, F16,
    GgmlType, IndexSpec, LoadedWeights, MappedFile, Pending, PinnedBuffer, Placement, QuantSlice,
    QuantTensor, Stream, WeightLoader,
};
use gufo_inkling2_kernels as kn;
use gufo_inkling2_kernels::dspark as dsp;

use super::{
    Drafter, FEATURE_FLOATS, InjectCapture, MAX_DRAFT, MAX_ROWS, MAX_SESSIONS, Request, Rows,
    State, Target, WINDOW,
};
use crate::engine::{Error, Result, launched};

const E: usize = dsp::EMBD;
const Q: usize = dsp::Q;
const KV: usize = dsp::KV;
const FF: usize = dsp::FF;
const RANK: usize = dsp::RANK;
/// Block rows of one session: the anchor, then the masks (`dsp::kBlock`).
const B: usize = dsp::BLOCK;
const LAYERS: usize = dsp::LAYERS;
/// Sessions of one proposal batch: a slice of every buffer per session.
const S: usize = MAX_SESSIONS;
/// Proposal-head rows: the text tokens with the largest `markov_w1` norms
/// (`Impl::kHeadRows`).
const HEAD_ROWS: usize = 65536;
/// Logits within this of the sketch's largest get their dense value
/// (`Impl::kSketchMargin`).
const SKETCH_MARGIN: f32 = 10.0;
/// Rows of one injection chunk (`Impl::kMaxInject`).
const MAX_INJECT: usize = 2048;
/// Entries of a session's drafts and probabilities (`d_tokens`, `d_conf`).
const SLOTS: usize = 8;
/// Floats of a session's selection workspace (`ws`, `3 * 128 + 1`).
const WS: usize = dsp::COUPLED_WS;
/// Floats of a session's Markov joint scratch, the latent from `3 * RANK`.
const JOINT: usize = dsp::MARKOV_JOINT;
/// Positions the kernels take.
const MAX_POSITION: u32 = 1 << 30;

fn fail<T>(why: impl std::fmt::Display) -> Result<T> {
    Err(Error::Failed(format!("inkling2: DSpark drafter: {why}")))
}

fn to_u32(v: usize, what: &str) -> Result<u32> {
    u32::try_from(v).or_else(|_| fail(format!("{what} {v} out of range")))
}

fn alloc<T: DeviceCopy>(stream: &Stream, len: usize) -> Result<DeviceBuffer<T>> {
    stream.alloc_persistent::<T>(len.max(1)).map_err(|e| {
        Error::Failed(format!(
            "inkling2: DSpark drafter: cannot allocate {} bytes of device memory: {e}",
            len * size_of::<T>()
        ))
    })
}

/// Signed (`int32`) device indices below `bound`, zeroed.
fn indices(stream: &Stream, len: usize, bound: u32) -> Result<DeviceIndices> {
    let buffer = alloc::<u32>(stream, len)?;
    Ok(stream.zeroed_indices_with(buffer, IndexSpec::below(bound).signed())?)
}

fn pinned<T: DeviceCopy>(len: usize) -> Result<PinnedBuffer<T>> {
    PinnedBuffer::zeroed(len).or_else(|e| fail(format!("cannot allocate pinned memory: {e}")))
}

/// Little-endian `f32` values of `bytes`.
fn f32s(bytes: &[u8]) -> Vec<f32> {
    bytes.as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)).collect()
}

/// The tensor `name` of type `ty` with `elements` values (`Impl::Need`).
fn need<'g, 'a>(
    gguf: &'g Gguf<'a>,
    name: &str,
    ty: GgmlType,
    elements: u64,
) -> Result<&'g Tensor<'a>> {
    let Some(t) = gguf.tensor(name) else {
        return fail(format!("missing tensor {name}"));
    };
    if t.ty != ty || t.elements() != elements {
        return fail(format!("unexpected tensor {name}"));
    }
    Ok(t)
}

/// The bytes of a tensor in the mapped file.
fn file_bytes<'f>(file: &'f MappedFile, t: &Tensor<'_>) -> Result<&'f [u8]> {
    match file.bytes().get(t.offset..t.offset + t.bytes) {
        Some(bytes) => Ok(bytes),
        None => fail(format!("tensor {} lies outside the file", t.name)),
    }
}

/// The weight upload (`Impl::Upload`): every tensor read from the file
/// without faulting the mapping, counted into `total`.
struct Upload<'f, 's> {
    loader: WeightLoader<'s>,
    file: &'f Arc<MappedFile>,
    total: usize,
}

impl Upload<'_, '_> {
    fn queue<T: DeviceCopy>(
        &mut self,
        gguf: &Gguf<'_>,
        name: &str,
        ty: GgmlType,
        elements: u64,
    ) -> Result<Pending<T>> {
        let t = need(gguf, name, ty, elements)?;
        let pending = self
            .loader
            .add::<T>(self.file, t.offset, t.bytes / size_of::<T>())
            .or_else(|e| fail(format!("weight upload of {name}: {e}")))?;
        self.total += t.bytes;
        Ok(pending)
    }

    fn f32(&mut self, gguf: &Gguf<'_>, name: &str, elements: u64) -> Result<Pending<f32>> {
        self.queue(gguf, name, GgmlType::F32, elements)
    }

    fn q8(&mut self, gguf: &Gguf<'_>, name: &str, elements: u64) -> Result<Pending<u8>> {
        self.queue(gguf, name, GgmlType::Q8_0, elements)
    }

    fn bf16(&mut self, gguf: &Gguf<'_>, name: &str, elements: u64) -> Result<Pending<Bf16>> {
        self.queue(gguf, name, GgmlType::Bf16, elements)
    }
}

/// One drafter layer's tensors (`Impl::Layer`): queued, then on the device.
struct LayerOf<N, W> {
    attn_norm: N,
    ffn_norm: N,
    q_norm: N,
    k_norm: N,
    k_ctx_norm: N,
    ctx_norm: N,
    wq: W,
    wk: W,
    wv: W,
    wo: W,
    wg: W,
    wu: W,
    wd: W,
    wk_ctx: W,
    wv_ctx: W,
}

type Layer = LayerOf<DeviceTensor<f32>, QuantTensor>;

impl LayerOf<Pending<f32>, Pending<u8>> {
    fn queue(up: &mut Upload<'_, '_>, gguf: &Gguf<'_>, l: usize) -> Result<Self> {
        let b = format!("blk.{l}.");
        let e = E as u64;
        let n = |s: &str| format!("{b}{s}");
        Ok(Self {
            attn_norm: up.f32(gguf, &n("attn_norm.weight"), e)?,
            ffn_norm: up.f32(gguf, &n("ffn_norm.weight"), e)?,
            q_norm: up.f32(gguf, &n("attn_q_norm.weight"), 128)?,
            k_norm: up.f32(gguf, &n("attn_k_norm.weight"), 128)?,
            k_ctx_norm: up.f32(gguf, &n("attn_k_ctx_norm.weight"), 128)?,
            ctx_norm: up.f32(gguf, &n("ctx_norm.weight"), e)?,
            wq: up.q8(gguf, &n("attn_q.weight"), 2304 * 3072)?,
            wk: up.q8(gguf, &n("attn_k.weight"), 2304 * 1024)?,
            wv: up.q8(gguf, &n("attn_v.weight"), 2304 * 1024)?,
            wo: up.q8(gguf, &n("attn_output.weight"), 3072 * 2304)?,
            wg: up.q8(gguf, &n("ffn_gate.weight"), 2304 * 9216)?,
            wu: up.q8(gguf, &n("ffn_up.weight"), 2304 * 9216)?,
            wd: up.q8(gguf, &n("ffn_down.weight"), 9216 * 2304)?,
            wk_ctx: up.q8(gguf, &n("attn_k_ctx.weight"), 2304 * 1024)?,
            wv_ctx: up.q8(gguf, &n("attn_v_ctx.weight"), 2304 * 1024)?,
        })
    }

    fn get(self, w: &LoadedWeights) -> Layer {
        let q8 = |p| QuantTensor::new(w.get(p), GgmlType::Q8_0);
        LayerOf {
            attn_norm: w.get(self.attn_norm),
            ffn_norm: w.get(self.ffn_norm),
            q_norm: w.get(self.q_norm),
            k_norm: w.get(self.k_norm),
            k_ctx_norm: w.get(self.k_ctx_norm),
            ctx_norm: w.get(self.ctx_norm),
            wq: q8(self.wq),
            wk: q8(self.wk),
            wv: q8(self.wv),
            wo: q8(self.wo),
            wg: q8(self.wg),
            wu: q8(self.wu),
            wd: q8(self.wd),
            wk_ctx: q8(self.wk_ctx),
            wv_ctx: q8(self.wv_ctx),
        }
    }
}

/// `dsp::Gemv8NQ` of the Q8_0 matrices `w` (rows `m`, `k` columns) over the
/// `nrows` inputs in `qa`/`qs`.
#[allow(clippy::too_many_arguments)]
fn gemv8nq(
    stream: &Stream,
    w: &[&QuantTensor],
    m: &[usize],
    k: usize,
    y: &mut [DeviceSliceMut<'_, f32>],
    nrows: usize,
    qa: DeviceSlice<'_, u8>,
    qs: DeviceSlice<'_, f32>,
) -> Result<()> {
    let wv: Vec<DeviceSlice<'_, u8>> = w.iter().map(|t| t.bytes().view()).collect();
    let mm: Vec<u32> = m.iter().map(|&m| m as u32).collect();
    launched(
        kn::dsp_gemv8nq(stream, w.len() as u32, &wv, &mm, k as u32, y, nrows as u32, qa, qs),
        "dsp_gemv8nq",
    )?;
    Ok(())
}

/// Disjoint views `[g * stride, g * stride + len)` of `whole` for the
/// ascending sessions `members` (`len <= stride`).
fn session_views<'a, T>(
    whole: DeviceSliceMut<'a, T>,
    stride: usize,
    len: usize,
    members: &[usize],
) -> Vec<DeviceSliceMut<'a, T>> {
    let mut views = Vec::with_capacity(members.len());
    let (mut rest, mut at) = (whole, 0);
    for &g in members {
        let (_, tail) = rest.split_at(g * stride - at);
        let (view, tail) = tail.split_at(len);
        views.push(view);
        rest = tail;
        at = g * stride + len;
    }
    views
}

/// The drafter's three context layers in the session state, its Markov
/// vector included.
fn check_state(st: &State) -> Result<()> {
    if st.k.len() < LAYERS || st.v.len() < LAYERS || st.cap.len() < LAYERS || st.f.len() < E {
        return fail("session state without the drafter's context");
    }
    Ok(())
}

pub(super) struct Dspark {
    /// The GGUF (`Impl::reader`), its pages released after the load.
    _file: Arc<MappedFile>,
    theta: f32,
    eps: f32,
    /// Text rows of the target's head: `markov_w1`'s rows and the bound of
    /// every token index.
    vocab: u32,
    layer: Vec<Layer>,
    /// The checkpoint's one mask row (`mask_embd`, every slot the same).
    mask: DeviceBuffer<f32>,
    out_norm: DeviceTensor<f32>,
    markov_norm: DeviceTensor<f32>,
    bj: DeviceTensor<f32>,
    /// BF16 `[768][5120]`.
    wj: DeviceTensor<Bf16>,
    /// BF16 `[vocab][256]`.
    w1: DeviceTensor<Bf16>,
    /// The converter's softmax of each fuse row: layers 0-2, then the head.
    alpha: [[f32; 4]; 4],
    // Block scratch: session g's rows are [8g, 8g + 8).
    x: DeviceBuffer<f32>,
    h: DeviceBuffer<f32>,
    h16: DeviceBuffer<F16>,
    q: DeviceBuffer<f32>,
    k: DeviceBuffer<f32>,
    v: DeviceBuffer<f32>,
    o16: DeviceBuffer<F16>,
    y: DeviceBuffer<f32>,
    g: DeviceBuffer<f32>,
    u: DeviceBuffer<f32>,
    a16: DeviceBuffer<F16>,
    /// The GEMVs' int8 activation tiles and scales.
    qa: DeviceBuffer<u8>,
    qs: DeviceBuffer<f32>,
    /// `[S][HEAD_ROWS]`
    logits: DeviceBuffer<f32>,
    /// `[S][256]`
    state: DeviceBuffer<f32>,
    /// `[S][1024]`
    joint: DeviceBuffer<f32>,
    /// `[S][385]`
    ws: DeviceBuffer<f32>,
    /// `[S][8]`
    d_conf: DeviceBuffer<f32>,
    /// Low-rank Markov correction of the proposal head: pt = (W_U W_o)^T
    /// `[256][HEAD_ROWS]` int8 with one scale per row (ps), cb = W_U b_o,
    /// base = W_U h_i `[S][8][HEAD_ROWS]`.
    pt: DeviceBuffer<u8>,
    ps: DeviceBuffer<f32>,
    cb: DeviceBuffer<f32>,
    base: DeviceBuffer<f32>,
    /// The proposal head: the target LM head's rows of the head tokens
    /// (`head_ids`, ascending) as a Q8_0 copy, and its two-bit sketch.
    head: DeviceBuffer<u8>,
    head_ids: DeviceIndices,
    sketch: DeviceBuffer<u8>,
    /// `[S][HEAD_ROWS]` Markov sums of the sketched route.
    lra: DeviceBuffer<f32>,
    /// `[S][128]` block maxima.
    wsm: DeviceBuffer<f32>,
    /// The block attention's split workspace (shared by the sessions).
    wsa: DeviceBuffer<f32>,
    /// Injection: `[MAX_INJECT][4][2304]`, its F16 layers `[3][rows][2304]`
    /// and K | V `[rows][2048]`.
    mix: DeviceBuffer<f32>,
    mix16: DeviceBuffer<F16>,
    ikv: DeviceBuffer<f32>,
    d_anchor: DeviceIndices,
    d_pos: DeviceIndices,
    d_prev: DeviceIndices,
    /// `[S][8]`
    d_tokens: DeviceBuffer<i32>,
    /// Pinned staging: anchors, positions and Markov tokens in, drafts and
    /// probabilities `[S][8]` out.
    h_anchor: PinnedBuffer<u32>,
    h_pos: PinnedBuffer<u32>,
    h_prev: PinnedBuffer<u32>,
    h_tok: PinnedBuffer<i32>,
    h_conf: PinnedBuffer<f32>,
    /// The work items of 1 to 8 injected rows (`small_items`) and of a
    /// larger chunk (`it_n`, `it_e`, `it_s`, `it_c`).
    small_items: Vec<DeviceIndices>,
    items: DeviceIndices,
    weight_bytes: usize,
}

impl Dspark {
    /// `Drafter::Open`'s DSpark branch: llama.cpp's layout (#32218), the
    /// proposal head and its tables, the scratch.
    #[allow(clippy::too_many_lines)]
    pub(super) fn open(
        stream: &Stream,
        file: &Arc<MappedFile>,
        gguf: &Gguf<'_>,
        target: &Target<'_>,
    ) -> Result<Self> {
        // llama.cpp's layout (#32218): per-layer ctx_mix (already
        // softmaxed), ctx_norm, markov_w1 over the tokenizer rows, and
        // markov_w2 plus bias, the Markov output folded through the BF16
        // unembedding.
        let u32_is = |key: &str, want: u32| gguf.u32(key) == Some(want);
        if !(u32_is("dflash.block_count", 3)
            && u32_is("dflash.embedding_length", 2304)
            && u32_is("dflash.feed_forward_length", 9216)
            && u32_is("dflash.attention.head_count", 24)
            && u32_is("dflash.attention.head_count_kv", 8)
            && u32_is("dflash.block_size", 8)
            // llama.cpp's n_swa: the block's 1024 previous positions plus 1
            && u32_is("dflash.attention.sliding_window", 1025))
        {
            return fail("unsupported DSpark hyperparameters");
        }
        let ids: Vec<i64> = match gguf.metadata("dflash.target_layers") {
            Some(Value::UIntArray(v)) => v.iter().map(|&x| x as i64).collect(),
            Some(Value::IntArray(v)) => v.clone(),
            _ => Vec::new(),
        };
        if ids != [5, 23, 41, 48] {
            return fail("unsupported DSpark target layers");
        }
        let theta = gguf.f32("dflash.rope.freq_base").unwrap_or(1e6);
        let eps = gguf.f32("dflash.attention.layer_norm_rms_epsilon").unwrap_or(1e-6);
        let vocab = target.vocab;
        let v = vocab as usize;
        if v < HEAD_ROWS {
            return fail(format!("a text vocabulary of {v} rows, fewer than the proposal head"));
        }

        let mut up =
            Upload { loader: WeightLoader::new(stream, Placement::DirectCopy), file, total: 0 };
        let mut layers = Vec::with_capacity(LAYERS);
        for l in 0..LAYERS {
            layers.push(LayerOf::queue(&mut up, gguf, l)?);
        }
        // one mask row per draft slot, all copies of the checkpoint's one row
        let mask = {
            let slots = B - 1;
            let t = need(gguf, "mask_embd.weight", GgmlType::F32, (E * slots) as u64)?;
            let bytes = file_bytes(file, t)?;
            let row = &bytes[..E * 4];
            if (1..slots).any(|i| &bytes[i * E * 4..(i + 1) * E * 4] != row) {
                return fail("per-slot DSpark mask embeddings");
            }
            let mut mask = alloc::<f32>(stream, E)?;
            stream.upload(&f32s(row), mask.as_mut_slice())?;
            up.total += E * 4;
            mask
        };
        let out_norm = up.f32(gguf, "output_norm.weight", E as u64)?;
        let markov_norm = up.f32(gguf, "markov_ctx_norm.weight", E as u64)?;
        let bj = up.f32(gguf, "joint_proj.bias", 768)?;
        let wj = up.bf16(gguf, "joint_proj.weight", 768 * 5120)?;
        // markov_w1: one row per tokenizer token
        let w1 = up.bf16(gguf, "markov_w1.weight", 256 * u64::from(vocab))?;
        // The kernels below read these weights.
        let Upload { loader, total, .. } = up;
        let loaded = loader.finish().or_else(|e| fail(format!("weight upload: {e}")))?;
        let layer: Vec<Layer> = layers.into_iter().map(|l| l.get(&loaded)).collect();
        let out_norm = loaded.get(out_norm);
        let markov_norm = loaded.get(markov_norm);
        let bj = loaded.get(bj);
        let wj = loaded.get(wj);
        let w1 = loaded.get(w1);
        // the converter's softmax of each fuse row: layers 0-2, then the head
        let mut alpha = [[0f32; 4]; 4];
        for (j, a) in alpha.iter_mut().enumerate() {
            let name = if j < 3 {
                format!("blk.{j}.ctx_mix.weight")
            } else {
                "markov_ctx_mix.weight".to_string()
            };
            let t = need(gguf, &name, GgmlType::F32, 4)?;
            a.copy_from_slice(&f32s(file_bytes(file, t)?));
        }
        // (the C++ counts the weights here, without the head and its tables)
        let weight_bytes = total;

        let x = alloc::<f32>(stream, S * B * E)?;
        let h = alloc::<f32>(stream, S * B * E)?;
        let h16 = alloc::<F16>(stream, S * B * E)?;
        let q = alloc::<f32>(stream, S * B * Q)?;
        let k = alloc::<f32>(stream, S * B * KV)?;
        let vv = alloc::<f32>(stream, S * B * KV)?;
        let o16 = alloc::<F16>(stream, S * B * Q)?;
        let y = alloc::<f32>(stream, S * B * E)?;
        let g = alloc::<f32>(stream, S * B * FF)?;
        let u = alloc::<f32>(stream, S * B * FF)?;
        let a16 = alloc::<F16>(stream, S * B * FF)?;
        let qa = alloc::<u8>(stream, S * B * FF)?;
        let qs = alloc::<f32>(stream, S * B * (FF / 32))?;
        let logits = alloc::<f32>(stream, S * HEAD_ROWS)?;
        let state = alloc::<f32>(stream, S * RANK)?;
        let joint = alloc::<f32>(stream, S * JOINT)?;
        let ws = alloc::<f32>(stream, S * WS)?;
        let d_conf = alloc::<f32>(stream, S * SLOTS)?;

        // the HEAD_ROWS text tokens with the largest markov_w1 rows
        // (computed on the device from the uploaded w1, so the host mapping
        // is not scanned)
        let mut norms = vec![0f32; v];
        {
            let mut d_norms = alloc::<f32>(stream, v)?;
            launched(
                kn::dsp_row_norm_sq_bf16(stream, w1.view(), vocab, d_norms.as_mut_slice()),
                "dsp_row_norm_sq_bf16",
            )?;
            stream.download(d_norms.as_slice(), &mut norms)?;
        }
        let keep = HEAD_ROWS.min(v);
        let mut order: Vec<(f32, u32)> =
            norms.iter().enumerate().map(|(t, &n)| (n, t as u32)).collect();
        // std::partial_sort's set: the largest norms, ties by the smaller id
        if keep < order.len() {
            order.select_nth_unstable_by(keep - 1, |a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        }
        let mut ids: Vec<u32> = order[..keep].iter().map(|&(_, t)| t).collect();
        ids.sort_unstable();
        drop(order);
        let r = ids.len();
        let mut head_ids = indices(stream, r, vocab)?;
        stream.upload_indices(&ids, &mut head_ids)?;
        let mut head = alloc::<u8>(stream, r * dsp::Q8_ROW_BYTES)?;
        launched(
            kn::dsp_gather_q8_rows(
                stream,
                target.output,
                head_ids.view(),
                r as u32,
                head.as_mut_slice(),
                v,
            ),
            "dsp_gather_q8_rows",
        )?;
        let mut sketch = alloc::<u8>(stream, dsp::sketch2_bytes(r))?;
        // (synchronizes the stream)
        launched(
            kn::dsp_build_sketch2(
                stream,
                QuantSlice::new(head.as_slice(), GgmlType::Q8_0),
                r as u32,
                sketch.as_mut_slice(),
            ),
            "dsp_build_sketch2",
        )?;
        let lra = alloc::<f32>(stream, S * HEAD_ROWS)?;
        let wsm = alloc::<f32>(stream, S * dsp::BLOCK_MAXIMA)?;

        // (W_U W_o)^T and W_U b_o as [256][R] int8 + [R] bias: gather the
        // selected BF16 rows in row-major order and transpose+quantize on
        // the device.
        let w2t = need(gguf, "markov_w2.weight", GgmlType::Bf16, 256 * u64::from(vocab))?;
        let b2t = need(gguf, "markov_w2.bias", GgmlType::F32, u64::from(vocab))?;
        let w2h = file_bytes(file, w2t)?;
        let b2h = file_bytes(file, b2t)?;
        let mut w2_sel = Vec::with_capacity(r * 256);
        let mut cb_sel = Vec::with_capacity(r);
        for &t in &ids {
            let t = t as usize;
            let row = &w2h[t * 512..(t + 1) * 512];
            w2_sel.extend(row.as_chunks::<2>().0.iter().map(|&c| Bf16(u16::from_le_bytes(c))));
            cb_sel.extend(f32s(&b2h[t * 4..(t + 1) * 4]));
        }
        let mut dw2 = alloc::<Bf16>(stream, w2_sel.len())?;
        stream.upload(&w2_sel, dw2.as_mut_slice())?;
        let mut pt = alloc::<u8>(stream, 256 * r)?;
        let mut ps = alloc::<f32>(stream, r)?;
        let mut cb = alloc::<f32>(stream, r)?;
        let base = alloc::<f32>(stream, S * B * r)?;
        launched(
            kn::dsp_quant_pt_bf16(
                stream,
                dw2.as_slice(),
                r as u32,
                pt.as_mut_slice(),
                ps.as_mut_slice(),
            ),
            "dsp_quant_pt_bf16",
        )?;
        stream.upload(&cb_sel, cb.as_mut_slice())?;
        stream.synchronize()?;
        drop(dw2);

        let wsa = alloc::<f32>(stream, dsp::attn_ws_floats(dsp::ATTN_SPLITS))?;
        let mix = alloc::<f32>(stream, MAX_INJECT * 4 * E)?;
        let mix16 = alloc::<F16>(stream, MAX_INJECT * 3 * E)?;
        let ikv = alloc::<f32>(stream, MAX_INJECT * 2 * KV)?;
        let d_anchor = indices(stream, S, vocab)?;
        let d_pos = indices(stream, S, MAX_POSITION)?;
        let d_prev = indices(stream, S, vocab)?;
        let d_tokens = alloc::<i32>(stream, S * SLOTS)?;
        // work items of n = 1 .. 8 rows (one item each) for injections, and
        // of a larger chunk
        let item_bound = (MAX_INJECT + 1) as u32;
        let items = indices(stream, kn::sizes::dense_item_words(MAX_INJECT, 64), item_bound)?;
        let mut small_items = Vec::with_capacity(8);
        for rows in 1..=8usize {
            let mut it = indices(stream, kn::sizes::dense_item_words(rows, 64), item_bound)?;
            kn::gemm_dense_items(stream, it.view_mut(), rows as u32, 64)?;
            small_items.push(it);
        }
        stream.synchronize()?;
        // The host reads (mask row, alpha, markov tables) are done: drop the
        // mapping's pages from the process.
        file.release_pages();
        Ok(Self {
            _file: Arc::clone(file),
            theta,
            eps,
            vocab,
            layer,
            mask,
            out_norm,
            markov_norm,
            bj,
            wj,
            w1,
            alpha,
            x,
            h,
            h16,
            q,
            k,
            v: vv,
            o16,
            y,
            g,
            u,
            a16,
            qa,
            qs,
            logits,
            state,
            joint,
            ws,
            d_conf,
            pt,
            ps,
            cb,
            base,
            head,
            head_ids,
            sketch,
            lra,
            wsm,
            wsa,
            mix,
            mix16,
            ikv,
            d_anchor,
            d_pos,
            d_prev,
            d_tokens,
            h_anchor: pinned(S)?,
            h_pos: pinned(S)?,
            h_prev: pinned(S)?,
            h_tok: pinned(S * SLOTS)?,
            h_conf: pinned(S * SLOTS)?,
            small_items,
            items,
            weight_bytes,
        })
    }

    pub(super) fn weight_bytes(&self) -> usize {
        self.weight_bytes
    }

    /// `dsp::Mix` of `n` feature rows into `out` and the F16 layers of
    /// `out16` (`ld16` rows apart).
    #[allow(clippy::too_many_arguments)]
    fn mix_rows(
        stream: &Stream,
        alpha: &[[f32; 4]; 4],
        w: [DeviceSlice<'_, f32>; 4],
        feat: DeviceSlice<'_, f32>,
        out: DeviceSliceMut<'_, f32>,
        out16: DeviceSliceMut<'_, F16>,
        n: usize,
        eps: f32,
        ld16: usize,
    ) -> Result<()> {
        let a = alpha;
        let [w0, w1, w2, w3] = w;
        launched(
            kn::dsp_mix(
                stream,
                feat,
                a[0][0],
                a[0][1],
                a[0][2],
                a[0][3],
                a[1][0],
                a[1][1],
                a[1][2],
                a[1][3],
                a[2][0],
                a[2][1],
                a[2][2],
                a[2][3],
                a[3][0],
                a[3][1],
                a[3][2],
                a[3][3],
                w0,
                w1,
                w2,
                w3,
                out,
                out16,
                n as u32,
                eps,
                ld16 as u32,
            ),
            "dsp_mix",
        )?;
        Ok(())
    }

    /// Injects the features `[n][4][2304]` of positions `[pos0, pos0 + n)`
    /// (`Inject`); after a gap (`pos0 > valid`) the context restarts at
    /// `pos0`. `captures` copy their rows' Markov vectors into
    /// `capture_storage`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn inject(
        &mut self,
        stream: &Stream,
        target: &Target<'_>,
        st: &mut State,
        feats: DeviceSlice<'_, f32>,
        pos0: usize,
        n: usize,
        captures: &[InjectCapture],
        mut capture_storage: Option<DeviceSliceMut<'_, f32>>,
    ) -> Result<()> {
        let _ = target;
        if n == 0 {
            return Ok(());
        }
        check_state(st)?;
        if feats.len() < n * FEATURE_FLOATS {
            return fail("fewer features than injected rows");
        }
        if pos0 > st.valid || pos0 < st.first {
            st.first = pos0; // a gap: the context before pos0 is missing
        }
        let mut done = 0;
        while done < n {
            let m = (n - done).min(MAX_INJECT);
            let f = feats.range(done * FEATURE_FLOATS..(done + m) * FEATURE_FLOATS);
            let p0 = pos0 + done;
            // work items of m rows: preset for the few rows of a decode
            // step, written for a prefill chunk
            let (items, tile) = if m <= 8 {
                (&self.small_items[m - 1], 64u32)
            } else {
                let tile = if m >= 256 { 128u32 } else { 64 };
                let words = kn::sizes::dense_item_words(m, tile as usize);
                kn::gemm_dense_items(stream, self.items.slice_mut(0..words), m as u32, tile)?;
                (&self.items, tile)
            };
            let words = kn::sizes::dense_item_words(m, tile as usize);
            let norms = [
                self.layer[0].ctx_norm.view(),
                self.layer[1].ctx_norm.view(),
                self.layer[2].ctx_norm.view(),
                self.markov_norm.view(),
            ];
            Self::mix_rows(
                stream,
                &self.alpha,
                norms,
                f,
                self.mix.slice_mut(0..m * 4 * E),
                self.mix16.slice_mut(0..3 * m * E),
                m,
                self.eps,
                m,
            )?;
            for cap in captures {
                if cap.row >= done
                    && cap.row < done + m
                    && let Some(store) = capture_storage.as_mut()
                {
                    let dst = cap.slot * E..(cap.slot + 1) * E;
                    if dst.end > store.len() {
                        return fail("a Markov capture past its storage");
                    }
                    let row = ((cap.row - done) * 4 + 3) * E;
                    stream.copy(self.mix.slice(row..row + E), store.reborrow().range(dst))?;
                }
            }
            for l in 0..LAYERS {
                let lw = &self.layer[l];
                let a = self.mix16.slice(l * m * E..(l + 1) * m * E);
                for (w, out) in [(&lw.wk_ctx, 0..m * KV), (&lw.wv_ctx, m * KV..2 * m * KV)] {
                    launched(
                        kn::gemm_dense(
                            stream,
                            w.view(),
                            KV as u32,
                            E as u32,
                            a,
                            self.ikv.slice_mut(out),
                            items.slice(0..words),
                            m as u32,
                            tile,
                            items.bound() as usize,
                        ),
                        "gemm_dense",
                    )?;
                }
                launched(
                    kn::dsp_kv_store(
                        stream,
                        self.ikv.slice(0..m * KV),
                        self.ikv.slice(m * KV..2 * m * KV),
                        KV as u32,
                        KV as u32,
                        lw.k_ctx_norm.view(),
                        st.k[l].as_mut_slice(),
                        st.v[l].as_mut_slice(),
                        to_u32(st.cap[l], "context rows")?,
                        to_u32(p0, "position")?,
                        m as u32,
                        self.theta,
                        self.eps,
                    ),
                    "dsp_kv_store",
                )?;
            }
            // the Markov context of the last row
            let row = ((m - 1) * 4 + 3) * E;
            stream.copy(self.mix.slice(row..row + E), st.f.slice_mut(0..E))?;
            st.f_pos = Some(p0 + m - 1);
            done += m;
        }
        st.valid = pos0 + n;
        Ok(())
    }

    /// [`Self::inject`] for several sessions' rows ([`MAX_ROWS`] in all) at
    /// once (`InjectRows`): every context weight is read once for all of
    /// them.
    pub(super) fn inject_rows(
        &mut self,
        stream: &Stream,
        target: &Target<'_>,
        rows: &mut [Rows<'_>],
    ) -> Result<()> {
        let m: usize = rows.iter().map(|r| r.n).sum();
        if m == 0 {
            return Ok(());
        }
        if m > MAX_ROWS {
            for r in rows.iter_mut() {
                self.inject(stream, target, r.st, r.feats, r.pos0, r.n, &[], None)?;
            }
            return Ok(());
        }
        for r in rows.iter() {
            if r.n > 0 {
                check_state(&*r.st)?;
                if r.feats.len() < r.n * FEATURE_FLOATS {
                    return fail("fewer features than injected rows");
                }
            }
        }
        // mix of each request's rows into rows [off, off + n) of the step;
        // F16 layers `m` rows apart, the GEMV operand
        let mut off = 0;
        for r in rows.iter() {
            if r.n == 0 {
                continue;
            }
            let norms = [
                self.layer[0].ctx_norm.view(),
                self.layer[1].ctx_norm.view(),
                self.layer[2].ctx_norm.view(),
                self.markov_norm.view(),
            ];
            let len16 = self.mix16.len();
            Self::mix_rows(
                stream,
                &self.alpha,
                norms,
                r.feats.range(0..r.n * FEATURE_FLOATS),
                self.mix.slice_mut(off * 4 * E..(off + r.n) * 4 * E),
                self.mix16.slice_mut(off * E..len16),
                r.n,
                self.eps,
                m,
            )?;
            off += r.n;
        }
        for l in 0..LAYERS {
            let lw = &self.layer[l];
            {
                let (kraw, vraw) = self.ikv.slice_mut(0..2 * m * KV).split_at(m * KV);
                launched(
                    kn::dsp_gemv8n(
                        stream,
                        2,
                        &[lw.wk_ctx.bytes().view(), lw.wv_ctx.bytes().view()],
                        &[KV as u32, KV as u32],
                        E as u32,
                        self.mix16.slice(l * m * E..(l + 1) * m * E),
                        &mut [kraw, vraw],
                        m as u32,
                        self.qa.as_mut_slice(),
                        self.qs.as_mut_slice(),
                    ),
                    "dsp_gemv8n",
                )?;
            }
            off = 0;
            for r in rows.iter_mut() {
                if r.n == 0 {
                    continue;
                }
                let st = &mut *r.st;
                launched(
                    kn::dsp_kv_store(
                        stream,
                        self.ikv.slice(off * KV..(off + r.n) * KV),
                        self.ikv.slice((m + off) * KV..(m + off + r.n) * KV),
                        KV as u32,
                        KV as u32,
                        lw.k_ctx_norm.view(),
                        st.k[l].as_mut_slice(),
                        st.v[l].as_mut_slice(),
                        to_u32(st.cap[l], "context rows")?,
                        to_u32(r.pos0, "position")?,
                        r.n as u32,
                        self.theta,
                        self.eps,
                    ),
                    "dsp_kv_store",
                )?;
                off += r.n;
            }
        }
        off = 0;
        for r in rows.iter_mut() {
            if r.n == 0 {
                continue;
            }
            let st = &mut *r.st;
            if r.pos0 > st.valid || r.pos0 < st.first {
                st.first = r.pos0; // a gap: the context before pos0 is missing
            }
            // the Markov context of the request's last row
            let row = ((off + r.n - 1) * 4 + 3) * E;
            stream.copy(self.mix.slice(row..row + E), st.f.slice_mut(0..E))?;
            st.f_pos = Some(r.pos0 + r.n - 1);
            st.valid = r.pos0 + r.n;
            off += r.n;
        }
        Ok(())
    }

    /// Proposals of several sessions at once (`ProposeBatch`): the block
    /// rows of session g are rows [8g, 8g + 8) of every buffer; the weight
    /// GEMVs read each weight row once for all sessions, everything else
    /// runs per session.
    #[allow(clippy::too_many_lines)]
    pub(super) fn propose_batch(
        &mut self,
        stream: &Stream,
        target: &Target<'_>,
        req: &mut [Request<'_>],
    ) -> Result<()> {
        let sn = req.len();
        if !(1..=S).contains(&sn) {
            return fail("bad proposal batch");
        }
        let r = HEAD_ROWS;
        let vocab = self.vocab as usize;
        let mut nmax = 0;
        for rq in req.iter_mut() {
            rq.n = rq.n.min(MAX_DRAFT);
            rq.done = 0;
            nmax = nmax.max(rq.n);
            if rq.out.len() < rq.n || rq.confidence.as_ref().is_some_and(|c| c.len() < rq.n) {
                return fail("proposal buffers shorter than the proposals");
            }
            check_state(&*rq.st)?;
        }
        {
            let anchor = self.h_anchor.host_mut()?;
            for (a, rq) in anchor.iter_mut().zip(req.iter()) {
                *a = rq.anchor as u32;
            }
            let prev = self.h_prev.host_mut()?;
            for (p, rq) in prev.iter_mut().zip(req.iter()) {
                *p = rq.anchor as u32;
            }
            let pos = self.h_pos.host_mut()?;
            for (p, rq) in pos.iter_mut().zip(req.iter()) {
                *p = to_u32(rq.pos, "position")?;
            }
        }
        if nmax == 0 {
            return Ok(());
        }
        stream.upload_indices_async(&mut self.h_anchor, sn, &mut self.d_anchor)?;
        stream.upload_indices_async(&mut self.h_pos, sn, &mut self.d_pos)?;
        stream.upload_indices_async(&mut self.h_prev, sn, &mut self.d_prev)?;
        for g in 0..sn {
            let rows = g * B * E..(g + 1) * B * E;
            launched(
                kn::dsp_embed(
                    stream,
                    target.token_embd,
                    target.token_embd_norm,
                    self.d_anchor.slice(g..g + 1),
                    self.mask.as_slice(),
                    self.layer[0].attn_norm.view(),
                    self.x.slice_mut(rows.clone()),
                    self.h.slice_mut(rows.clone()),
                    self.h16.slice_mut(rows),
                    self.eps,
                    Some(self.qa.as_mut_slice()),
                    Some(self.qs.as_mut_slice()),
                    (g * B) as u32,
                    vocab,
                ),
                "dsp_embed",
            )?;
        }
        let nrows = B * sn;
        for l in 0..LAYERS {
            let lw = &self.layer[l];
            // every Q8 input below is quantized by the kernel that produces it
            gemv8nq(
                stream,
                &[&lw.wq, &lw.wk, &lw.wv],
                &[Q, KV, KV],
                E,
                &mut [
                    self.q.slice_mut(0..nrows * Q),
                    self.k.slice_mut(0..nrows * KV),
                    self.v.slice_mut(0..nrows * KV),
                ],
                nrows,
                self.qa.as_slice(),
                self.qs.as_slice(),
            )?;
            for (g, rq) in req.iter().enumerate() {
                let st = &*rq.st;
                let (qr, kr) = (g * B * Q..(g + 1) * B * Q, g * B * KV..(g + 1) * B * KV);
                kn::dsp_qk_norm_rope(
                    stream,
                    self.q.slice_mut(qr.clone()),
                    self.k.slice_mut(kr.clone()),
                    lw.q_norm.view(),
                    lw.k_norm.view(),
                    self.d_pos.slice(g..g + 1),
                    self.theta,
                    self.eps,
                )?;
                let window = if Drafter::dspark_window_layer(l) { WINDOW } else { 0 };
                let first = st.first;
                let lo = first.max(if window > 0 { rq.pos.saturating_sub(window) } else { 0 });
                let nkeys = rq.pos.saturating_sub(lo) + B;
                launched(
                    kn::dsp_attn(
                        stream,
                        self.q.slice(qr.clone()),
                        self.k.slice(kr.clone()),
                        self.v.slice(kr),
                        st.k[l].as_slice(),
                        st.v[l].as_slice(),
                        to_u32(st.cap[l], "context rows")?,
                        self.d_pos.slice(g..g + 1),
                        window as u32,
                        to_u32(first, "first context position")?,
                        self.wsa.as_mut_slice(),
                        self.o16.slice_mut(qr),
                        dsp::attn_splits(nkeys) as u32,
                        Some(self.qa.as_mut_slice()),
                        Some(self.qs.as_mut_slice()),
                        (g * B) as u32,
                    ),
                    "dsp_attn",
                )?;
            }
            gemv8nq(
                stream,
                &[&lw.wo],
                &[E],
                Q,
                &mut [self.y.slice_mut(0..nrows * E)],
                nrows,
                self.qa.as_slice(),
                self.qs.as_slice(),
            )?;
            launched(
                kn::dsp_add_norm(
                    stream,
                    self.x.slice_mut(0..nrows * E),
                    self.y.slice(0..nrows * E),
                    lw.ffn_norm.view(),
                    self.h.slice_mut(0..nrows * E),
                    Some(self.h16.slice_mut(0..nrows * E)),
                    nrows as u32,
                    self.eps,
                    Some(self.qa.as_mut_slice()),
                    Some(self.qs.as_mut_slice()),
                    0,
                ),
                "dsp_add_norm",
            )?;
            gemv8nq(
                stream,
                &[&lw.wg, &lw.wu],
                &[FF, FF],
                E,
                &mut [self.g.slice_mut(0..nrows * FF), self.u.slice_mut(0..nrows * FF)],
                nrows,
                self.qa.as_slice(),
                self.qs.as_slice(),
            )?;
            launched(
                kn::dsp_swiglu(
                    stream,
                    self.g.slice(0..nrows * FF),
                    self.u.slice(0..nrows * FF),
                    self.a16.slice_mut(0..nrows * FF),
                    (nrows * FF) as u32,
                    Some(self.qa.as_mut_slice()),
                    Some(self.qs.as_mut_slice()),
                    0,
                ),
                "dsp_swiglu",
            )?;
            gemv8nq(
                stream,
                &[&lw.wd],
                &[E],
                FF,
                &mut [self.y.slice_mut(0..nrows * E)],
                nrows,
                self.qa.as_slice(),
                self.qs.as_slice(),
            )?;
            let next = if l + 1 < LAYERS {
                self.layer[l + 1].attn_norm.view()
            } else {
                self.out_norm.view()
            };
            launched(
                kn::dsp_add_norm(
                    stream,
                    self.x.slice_mut(0..nrows * E),
                    self.y.slice(0..nrows * E),
                    next,
                    self.h.slice_mut(0..nrows * E),
                    Some(self.h16.slice_mut(0..nrows * E)),
                    nrows as u32,
                    self.eps,
                    Some(self.qa.as_mut_slice()),
                    Some(self.qs.as_mut_slice()),
                    0,
                ),
                "dsp_add_norm",
            )?;
        }
        // W_U h_i of every block row, one pass over the proposal head (its
        // sketch for greedy proposals; sampled ones need every dense logit)
        let sketch = req.iter().all(|rq| rq.coupled.is_none());
        if sketch {
            launched(
                kn::dsp_sketch_gemv_q(
                    stream,
                    self.sketch.as_slice(),
                    r as u32,
                    self.base.slice_mut(0..nrows * r),
                    nrows as u32,
                    self.qa.as_slice(),
                    self.qs.as_slice(),
                ),
                "dsp_sketch_gemv_q",
            )?;
        } else {
            launched(
                kn::dsp_gemv8nq(
                    stream,
                    1,
                    &[self.head.as_slice()],
                    &[r as u32],
                    E as u32,
                    &mut [self.base.slice_mut(0..nrows * r)],
                    nrows as u32,
                    self.qa.as_slice(),
                    self.qs.as_slice(),
                ),
                "dsp_gemv8nq",
            )?;
        }
        stream.fill_bytes(self.state.slice_mut(0..sn * RANK), 0)?;
        let mut live = [false; S];
        for (l, rq) in live.iter_mut().zip(req.iter()) {
            *l = rq.n > 0;
        }
        let head = QuantSlice::new(self.head.as_slice(), GgmlType::Q8_0);
        for i in 1..=nmax {
            let mut any_more = false;
            let mut members = Vec::with_capacity(sn);
            for (g, rq) in req.iter().enumerate() {
                if !live[g] {
                    continue;
                }
                launched(
                    kn::dsp_markov_step(
                        stream,
                        self.w1.view(),
                        self.wj.view(),
                        self.bj.view(),
                        self.h.slice(g * B * E..(g + 1) * B * E),
                        rq.st.f.slice(0..E),
                        self.state.slice_mut(g * RANK..(g + 1) * RANK),
                        self.joint.slice_mut(g * JOINT..(g + 1) * JOINT),
                        self.d_prev.slice(g..g + 1),
                        i as u32,
                        vocab,
                    ),
                    "dsp_markov_step",
                )?;
                members.push(g);
            }
            if !members.is_empty() {
                let base: Vec<DeviceSlice<'_, f32>> = members
                    .iter()
                    .map(|&g| self.base.slice((g * B + i) * r..(g * B + i + 1) * r))
                    .collect();
                let lat: Vec<DeviceSlice<'_, f32>> = members
                    .iter()
                    .map(|&g| self.joint.slice(g * JOINT + 3 * RANK..g * JOINT + 4 * RANK))
                    .collect();
                let mut out = session_views(self.logits.as_mut_slice(), r, r, &members);
                let mut acc: Vec<Option<DeviceSliceMut<'_, f32>>> = if sketch {
                    session_views(self.lra.as_mut_slice(), r, r, &members)
                        .into_iter()
                        .map(Some)
                        .collect()
                } else {
                    members.iter().map(|_| None).collect()
                };
                launched(
                    kn::dsp_lr_logits8_batch(
                        stream,
                        self.pt.as_slice(),
                        self.ps.as_slice(),
                        self.cb.as_slice(),
                        &base,
                        &lat,
                        &mut out,
                        &mut acc,
                        members.len() as u32,
                        r as u32,
                    ),
                    "dsp_lr_logits8_batch",
                )?;
            }
            for (g, rq) in req.iter_mut().enumerate() {
                if !live[g] {
                    continue;
                }
                let logits = g * r..(g + 1) * r;
                let ws = g * WS..(g + 1) * WS;
                let slots = g * SLOTS..(g + 1) * SLOTS;
                let row = (i - 1) as u32;
                if let Some(c) = rq.coupled {
                    launched(
                        kn::dsp_coupled_sample(
                            stream,
                            self.logits.slice(logits),
                            r as u32,
                            self.head_ids.view(),
                            target.softcap,
                            c.temperature,
                            c.min_p,
                            c.u[i - 1],
                            self.ws.slice_mut(ws),
                            self.d_tokens.slice_mut(slots.clone()),
                            row,
                            self.d_prev.slice_mut(g..g + 1),
                            self.d_conf.slice_mut(slots),
                            vocab,
                        ),
                        "dsp_coupled_sample",
                    )?;
                } else if sketch {
                    launched(
                        kn::dsp_rescore_argmax(
                            stream,
                            self.logits.slice_mut(logits.clone()),
                            r as u32,
                            head,
                            (g * B + i) as u32,
                            self.qa.as_slice(),
                            self.qs.as_slice(),
                            self.lra.slice(logits),
                            self.ps.as_slice(),
                            self.cb.as_slice(),
                            SKETCH_MARGIN,
                            self.wsm.slice_mut(g * dsp::BLOCK_MAXIMA..(g + 1) * dsp::BLOCK_MAXIMA),
                            self.head_ids.view(),
                            self.ws.slice_mut(ws),
                            self.d_tokens.slice_mut(slots.clone()),
                            row,
                            self.d_prev.slice_mut(g..g + 1),
                            self.d_conf.slice_mut(slots),
                            vocab,
                        ),
                        "dsp_rescore_argmax",
                    )?;
                } else {
                    launched(
                        kn::dsp_argmax(
                            stream,
                            self.logits.slice(logits),
                            r as u32,
                            self.head_ids.view(),
                            self.ws.slice_mut(ws),
                            self.d_tokens.slice_mut(slots.clone()),
                            row,
                            self.d_prev.slice_mut(g..g + 1),
                            self.d_conf.slice_mut(slots),
                            vocab,
                        ),
                        "dsp_argmax",
                    )?;
                }
                rq.done = i;
                if i >= rq.n {
                    live[g] = false;
                } else if rq.more.is_some() {
                    any_more = true;
                }
            }
            if any_more {
                // read this step's probabilities to decide on the next
                {
                    let mut download = stream.begin_download(&mut self.h_conf)?;
                    for (g, rq) in req.iter().enumerate() {
                        if live[g] && rq.more.is_some() {
                            let from = g * SLOTS;
                            download.copy_2d(
                                self.d_conf.slice(from..from + i),
                                i,
                                from,
                                i,
                                i,
                                1,
                            )?;
                        }
                    }
                    download.finish()?;
                }
                stream.synchronize()?;
                let conf = self.h_conf.host()?;
                for (g, rq) in req.iter_mut().enumerate() {
                    if live[g]
                        && let Some(more) = rq.more.as_mut()
                        && !more(i, &conf[g * SLOTS..g * SLOTS + i])
                    {
                        live[g] = false;
                    }
                }
            }
            if !live[..sn].iter().any(|&l| l) {
                break;
            }
        }
        {
            let mut tokens = stream.begin_download(&mut self.h_tok)?;
            let mut conf = stream.begin_download(&mut self.h_conf)?;
            for (g, rq) in req.iter().enumerate() {
                let (from, d) = (g * SLOTS, rq.done);
                tokens.copy_2d(self.d_tokens.slice(from..from + d), d, from, d, d, 1)?;
                conf.copy_2d(self.d_conf.slice(from..from + d), d, from, d, d, 1)?;
            }
            tokens.finish()?;
            conf.finish()?;
        }
        stream.synchronize()?;
        let tokens = self.h_tok.host()?;
        let conf = self.h_conf.host()?;
        for (g, rq) in req.iter_mut().enumerate() {
            let (from, d) = (g * SLOTS, rq.done);
            rq.out[..d].copy_from_slice(&tokens[from..from + d]);
            if let Some(c) = rq.confidence.as_deref_mut() {
                c[..d].copy_from_slice(&conf[from..from + d]);
            }
        }
        Ok(())
    }
}
