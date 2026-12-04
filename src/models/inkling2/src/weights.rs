//! The tensor inventory of Inkling 2 Mini (`weights.{hpp,cpp}`,
//! `tensor_ref.hpp`): every tensor of the GGUF is found under its name and
//! checked for its shape and storage type, and a file holding any other
//! tensor is refused. Payloads stay in the mapping; only the small tensors a
//! file stores as BF16 are widened to F32 copies on the host. Binding is also
//! the probe, so a file the probe accepts is a file the loader accepts.
//!
//! The host side of the loading plan lives here too: which tensors decode
//! reads as BF16 copies of their F32 values, and the exactness rule that
//! decides it. The device upload is `device_weights`.

use std::collections::{BTreeMap, HashSet};
use std::sync::Arc;

use gufo_core::gguf::Gguf;
use gufo_formats::GgmlType;

use crate::config::Inkling2Config;

/// Values of one NVFP4 block (ggml-common.h `block_nvfp4`): four sub-blocks
/// of 16 E2M1 values, each with its own E4M3 scale (`kNvfp4BlockElements`).
pub const NVFP4_BLOCK_ELEMENTS: u64 = 64;
/// Four scale bytes and 32 bytes of nibbles (`kNvfp4BlockBytes`).
pub const NVFP4_BLOCK_BYTES: u64 = 4 + NVFP4_BLOCK_ELEMENTS / 2;
const _: () = assert!(NVFP4_BLOCK_BYTES == 36);

/// Bytes of an NVFP4 tensor of `elements` values, or 0 when they do not fill
/// whole blocks (`Nvfp4Bytes`).
pub const fn nvfp4_bytes(elements: u64) -> u64 {
    if elements.is_multiple_of(NVFP4_BLOCK_ELEMENTS) {
        elements / NVFP4_BLOCK_ELEMENTS * NVFP4_BLOCK_BYTES
    } else {
        0
    }
}

/// The storage types Inkling 2 Mini artifacts use; anything else is refused
/// (`IsSupportedType`).
pub const fn is_supported_type(ty: GgmlType) -> bool {
    matches!(
        ty,
        GgmlType::F32
            | GgmlType::F16
            | GgmlType::Bf16
            | GgmlType::Q8_0
            | GgmlType::Q4K
            | GgmlType::Q5K
            | GgmlType::Q6K
            | GgmlType::Q5_0
            | GgmlType::Iq4Nl
            | GgmlType::Iq4Xs
            | GgmlType::Nvfp4
    )
}

/// Where a bound tensor's bytes are.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Source {
    /// The mapped GGUF; [`TensorRef::offset`] counts from the file's start.
    File,
    /// [`Inkling2Weights::widened`]`[i]`, the F32 copy of a BF16 tensor.
    Widened(usize),
}

/// A tensor of the mapped GGUF or of a widened copy (`TensorRef`). `ne` is
/// ggml order: `ne[0]` is the contiguous (input) dimension.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TensorRef {
    /// `None` for a tensor the layer kind does not have (the C++ null
    /// `data`).
    pub source: Option<Source>,
    /// Byte offset in its source.
    pub offset: usize,
    /// Exact bytes the tensor occupies.
    pub size_bytes: usize,
    pub ty: GgmlType,
    pub ne: [u64; 3],
    pub n_dims: u32,
}

impl Default for TensorRef {
    fn default() -> Self {
        Self { source: None, offset: 0, size_bytes: 0, ty: GgmlType::F32, ne: [1, 1, 1], n_dims: 0 }
    }
}

impl TensorRef {
    /// Whether the tensor is bound (`operator bool`).
    pub fn is_bound(&self) -> bool {
        self.source.is_some()
    }

    /// `Elements`.
    pub fn elements(&self) -> u64 {
        self.ne.iter().product()
    }

    /// Row `row` of a 2-D F32 tensor as a 1-D tensor of its own (`Row`).
    fn row(&self, row: u64) -> Self {
        let bytes = self.ne[0] * 4;
        Self {
            offset: self.offset + (row * bytes) as usize,
            size_bytes: bytes as usize,
            ne: [self.ne[0], 1, 1],
            n_dims: 1,
            ..*self
        }
    }
}

/// The loop controller of one core layer for one stream (q, k, v or ffn):
/// `h = down . [rms(x); rms(msg)]`, then gain and forget gates of rank
/// `gate_rank`; all F32 (`LoopController`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LoopController {
    /// ne (2 * n_embd, gate_rank)
    pub down: TensorRef,
    /// ne (gate_rank, n_embd)
    pub gain: TensorRef,
    /// ne (gate_rank, n_embd)
    pub forget: TensorRef,
}

/// Index of a stream in [`LayerWeights::loop_ctl`] and
/// [`LayerWeights::msg_query`] (`Stream`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoopStream {
    Q = 0,
    K = 1,
    V = 2,
    Ffn = 3,
}

/// `kStreams`.
pub const STREAMS: usize = 4;
const STREAM_NAMES: [&str; STREAMS] = ["q", "k", "v", "ffn"];
const LOOP_PARTS: [&str; 3] = ["down", "gain", "forget"];

impl LoopController {
    fn part(&self, part: usize) -> &TensorRef {
        [&self.down, &self.gain, &self.forget][part]
    }

    fn part_mut(&mut self, part: usize) -> &mut TensorRef {
        match part {
            0 => &mut self.down,
            1 => &mut self.gain,
            _ => &mut self.forget,
        }
    }
}

/// Every tensor of one physical layer (`LayerWeights`). Tensors a layer
/// kind does not have stay unbound: `attn_norm` only on sliding-window
/// layers, the `*_inp_norm`, `attn_*_conv_proj` and a 3-row `attn_res_query`
/// only on global layers, `loop_ctl` and `msg_query` only on core layers, and
/// `attn_res_query` not on layer 0.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LayerWeights {
    pub is_global: bool,
    pub is_core: bool,

    // Attention. ne in ggml order; heads: 24 query, 8 key/value, dim 128.
    /// (n_embd), sliding-window layers
    pub attn_norm: TensorRef,
    /// (n_embd), global layers
    pub attn_q_inp_norm: TensorRef,
    pub attn_k_inp_norm: TensorRef,
    pub attn_v_inp_norm: TensorRef,
    /// (n_embd, 3072)
    pub attn_q: TensorRef,
    /// (n_embd, 1024)
    pub attn_k: TensorRef,
    /// (n_embd, 1024)
    pub attn_v: TensorRef,
    /// (n_embd, 3072) output gate
    pub attn_gate: TensorRef,
    /// (3072, n_embd)
    pub attn_output: TensorRef,
    /// (n_embd, 384) relative states, 16 x 24 heads
    pub attn_rel: TensorRef,
    /// (n_embd, 24)
    pub attn_sink_proj: TensorRef,
    /// (128, 24)
    pub attn_q_clip: TensorRef,
    /// (16, 24)
    pub attn_rel_clip: TensorRef,
    /// (16, 1024)
    pub attn_rel_bias: TensorRef,
    /// (4, 1024) static taps
    pub attn_k_conv: TensorRef,
    /// (4, 1024)
    pub attn_v_conv: TensorRef,
    /// (n_embd, 32) input-dependent taps, global layers
    pub attn_k_conv_proj: TensorRef,
    pub attn_v_conv_proj: TensorRef,
    /// (4, n_embd) convolution of the attention output
    pub attn_post_conv: TensorRef,
    /// (4, n_embd) convolution of the FFN output
    pub ffn_post_conv: TensorRef,
    /// (n_embd), or (n_embd, 3) on global layers
    pub attn_res_query: TensorRef,

    /// Block-attention-residual query of the FFN input, (n_embd).
    pub ffn_res_query: TensorRef,

    // MoE: 128 experts, no shared expert.
    /// (n_embd)
    pub ffn_norm: TensorRef,
    /// (n_embd, 128) router, F32
    pub ffn_gate_inp: TensorRef,
    /// (128) selection bias, F32
    pub exp_probs_b: TensorRef,
    /// (n_embd, 2 * n_ff, 128), rows gate/up interleaved
    pub ffn_gate_up_exps: TensorRef,
    /// (n_ff, n_embd, 128)
    pub ffn_down_exps: TensorRef,
    /// Per-expert F32 scale (128), applied after the expert product: on the
    /// NVFP4 tensors of the Unsloth files, absent otherwise.
    pub ffn_gate_up_scale: TensorRef,
    pub ffn_down_scale: TensorRef,

    // Loop (core layers 6..17).
    /// Per [`LoopStream`] (C++ `loop`).
    pub loop_ctl: [LoopController; STREAMS],
    /// Message query per stream, each (n_embd) F32: rows of
    /// `blk.N.loop_msg_query`.
    pub msg_query: [TensorRef; STREAMS],
}

/// All weights of a model, bound to a mapped GGUF (`Inkling2Weights`). File
/// tensors are offsets into the mapping the header was parsed from.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Inkling2Weights {
    pub config: Inkling2Config,
    /// (n_embd, n_vocab)
    pub token_embd: TensorRef,
    /// (n_embd)
    pub token_embd_norm: TensorRef,
    /// (n_embd, n_vocab)
    pub output: TensorRef,
    /// (n_embd)
    pub output_norm: TensorRef,
    /// (n_embd)
    pub output_res_query: TensorRef,
    /// One per physical layer.
    pub layers: Vec<LayerWeights>,
    /// Little-endian F32 copies of the small tensors a file stores as BF16
    /// (the loop controllers of the Unsloth Q8_K_XL files). Their
    /// [`TensorRef`]s have [`Source::Widened`]; the engine uploads them next
    /// to the file's own tensors.
    pub widened: Vec<Arc<[u8]>>,
}

/// What a tensor may be stored as (`Kind`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    /// Small tensors: F32 (or BF16, widened) in every artifact.
    F32,
    /// Any supported type except NVFP4.
    Matrix,
    /// Any supported type, NVFP4 included.
    Expert,
}

/// Which physical layers carry a tensor (`Where`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Where {
    All,
    Swa,
    Global,
    NotFirst,
}

/// One per-layer tensor (`Field`).
struct Field {
    /// After `blk.N.`.
    suffix: &'static str,
    get: fn(&LayerWeights) -> &TensorRef,
    get_mut: fn(&mut LayerWeights) -> &mut TensorRef,
    kind: Kind,
    place: Where,
    shape: fn(&Inkling2Config, bool) -> Vec<u64>,
}

macro_rules! field {
    ($suffix:literal, $member:ident, $kind:ident, $place:ident, |$c:ident, $global:tt| $shape:expr) => {
        Field {
            suffix: $suffix,
            get: |layer| &layer.$member,
            get_mut: |layer| &mut layer.$member,
            kind: Kind::$kind,
            place: Where::$place,
            shape: |$c, $global| $shape,
        }
    };
}

fn n(value: u32) -> u64 {
    u64::from(value)
}

// ggml order: ne[0] is the contiguous input dimension.
static FIELDS: [Field; 27] = [
    field!("attn_norm.weight", attn_norm, F32, Swa, |c, _| vec![n(c.n_embd)]),
    field!("attn_q_inp_norm.weight", attn_q_inp_norm, F32, Global, |c, _| vec![n(c.n_embd)]),
    field!("attn_k_inp_norm.weight", attn_k_inp_norm, F32, Global, |c, _| vec![n(c.n_embd)]),
    field!("attn_v_inp_norm.weight", attn_v_inp_norm, F32, Global, |c, _| vec![n(c.n_embd)]),
    field!("attn_q.weight", attn_q, Matrix, All, |c, _| vec![
        n(c.n_embd),
        n(c.n_head * c.head_dim)
    ]),
    field!("attn_k.weight", attn_k, Matrix, All, |c, _| vec![
        n(c.n_embd),
        n(c.n_head_kv * c.head_dim)
    ]),
    field!("attn_v.weight", attn_v, Matrix, All, |c, _| vec![
        n(c.n_embd),
        n(c.n_head_kv * c.head_dim)
    ]),
    field!("attn_gate.weight", attn_gate, Matrix, All, |c, _| vec![
        n(c.n_embd),
        n(c.n_head * c.head_dim)
    ]),
    field!("attn_output.weight", attn_output, Matrix, All, |c, _| vec![
        n(c.n_head * c.head_dim),
        n(c.n_embd)
    ]),
    field!("attn_rel.weight", attn_rel, Matrix, All, |c, _| vec![
        n(c.n_embd),
        n(c.rel_dim * c.n_head)
    ]),
    field!("attn_sink_proj.weight", attn_sink_proj, Matrix, All, |c, _| vec![
        n(c.n_embd),
        n(c.n_head)
    ]),
    field!("attn_q_clip.weight", attn_q_clip, F32, All, |c, _| vec![n(c.head_dim), n(c.n_head)]),
    field!("attn_rel_clip.weight", attn_rel_clip, F32, All, |c, _| vec![n(c.rel_dim), n(c.n_head)]),
    field!("attn_rel_bias.weight", attn_rel_bias, F32, All, |c, _| vec![
        n(c.rel_dim),
        n(c.rel_extent)
    ]),
    field!("attn_k_conv.weight", attn_k_conv, F32, All, |c, _| vec![
        n(c.conv_kernel),
        n(c.n_head_kv * c.head_dim)
    ]),
    field!("attn_v_conv.weight", attn_v_conv, F32, All, |c, _| vec![
        n(c.conv_kernel),
        n(c.n_head_kv * c.head_dim)
    ]),
    field!("attn_k_conv_proj.weight", attn_k_conv_proj, Matrix, Global, |c, _| vec![
        n(c.n_embd),
        n(c.conv_kernel * c.n_head_kv)
    ]),
    field!("attn_v_conv_proj.weight", attn_v_conv_proj, Matrix, Global, |c, _| vec![
        n(c.n_embd),
        n(c.conv_kernel * c.n_head_kv)
    ]),
    field!("attn_post_conv.weight", attn_post_conv, F32, All, |c, _| vec![
        n(c.conv_kernel),
        n(c.n_embd)
    ]),
    field!("ffn_post_conv.weight", ffn_post_conv, F32, All, |c, _| vec![
        n(c.conv_kernel),
        n(c.n_embd)
    ]),
    // Layer 0 reads the normalised embedding directly; global layers keep one
    // query per q/k/v input.
    field!("attn_res_query.weight", attn_res_query, F32, NotFirst, |c, global| if global {
        vec![n(c.n_embd), 3]
    } else {
        vec![n(c.n_embd)]
    }),
    field!("ffn_res_query.weight", ffn_res_query, F32, All, |c, _| vec![n(c.n_embd)]),
    field!("ffn_norm.weight", ffn_norm, F32, All, |c, _| vec![n(c.n_embd)]),
    field!("ffn_gate_inp.weight", ffn_gate_inp, F32, All, |c, _| vec![n(c.n_embd), n(c.n_expert)]),
    field!("exp_probs_b.bias", exp_probs_b, F32, All, |c, _| vec![n(c.n_expert)]),
    field!("ffn_gate_up_exps.weight", ffn_gate_up_exps, Expert, All, |c, _| vec![
        n(c.n_embd),
        2 * n(c.n_ff_expert),
        n(c.n_expert)
    ]),
    field!("ffn_down_exps.weight", ffn_down_exps, Expert, All, |c, _| vec![
        n(c.n_ff_expert),
        n(c.n_embd),
        n(c.n_expert)
    ]),
];

// The per-expert scales beside the expert tensors (`kScaleFields`).
static SCALE_FIELDS: [Field; 2] = [
    field!("ffn_gate_up_exps.scale", ffn_gate_up_scale, F32, All, |c, _| vec![n(c.n_expert)]),
    field!("ffn_down_exps.scale", ffn_down_scale, F32, All, |c, _| vec![n(c.n_expert)]),
];

/// `ShapeText`: "[2304, 8]".
fn shape_text(ne: &[u64]) -> String {
    let parts: Vec<String> = ne.iter().map(u64::to_string).collect();
    format!("[{}]", parts.join(", "))
}

fn blk(il: usize, suffix: &str) -> String {
    format!("blk.{il}.{suffix}")
}

/// Finds and checks tensors, collecting the first failure (`Binder`).
struct Binder<'g, 'a> {
    gguf: &'g Gguf<'a>,
    file: &'g [u8],
    claimed: HashSet<&'a str>,
    widened: Vec<Arc<[u8]>>,
    why: Option<String>,
}

impl<'g, 'a> Binder<'g, 'a> {
    fn new(gguf: &'g Gguf<'a>, file: &'g [u8]) -> Self {
        Self { gguf, file, claimed: HashSet::new(), widened: Vec::new(), why: None }
    }

    /// Keeps the first failure; always false.
    fn fail(&mut self, message: String) -> bool {
        if self.why.is_none() {
            self.why = Some(message);
        }
        false
    }

    /// Finds `name`, checks its type and shape and fills `out` (`Take`). A
    /// missing tensor is an error unless `optional`.
    fn take(
        &mut self,
        out: &mut TensorRef,
        name: &str,
        kind: Kind,
        ne: &[u64],
        optional: bool,
    ) -> bool {
        let (gguf, file) = (self.gguf, self.file);
        let Some(info) = gguf.tensor(name) else {
            return optional || self.fail(format!("missing tensor {name}"));
        };
        let ty = info.ty;
        let refused = match kind {
            Kind::F32 => ty != GgmlType::F32 && ty != GgmlType::Bf16,
            Kind::Matrix | Kind::Expert => {
                !is_supported_type(ty) || (kind == Kind::Matrix && ty == GgmlType::Nvfp4)
            }
        };
        if refused {
            let expected = match kind {
                Kind::F32 => "expected F32",
                Kind::Expert => "not an allowed expert type",
                Kind::Matrix => "not an allowed weight type",
            };
            return self.fail(format!("{name} is {}, {expected}", ty.name()));
        }
        if info.dims.as_slice() != ne {
            return self.fail(format!(
                "{name} has shape {}, expected {}",
                shape_text(&info.dims),
                shape_text(ne)
            ));
        }
        let mut t = TensorRef {
            source: Some(Source::File),
            offset: info.offset,
            size_bytes: info.bytes,
            ty,
            ne: [1, 1, 1],
            n_dims: ne.len() as u32,
        };
        t.ne[..ne.len()].copy_from_slice(ne);
        // Every storage type is sized by the GGUF reader (NVFP4 included),
        // so the C++ sizing of unsized NVFP4 tensors has nothing to do here.
        if kind == Kind::F32 && ty == GgmlType::Bf16 {
            // Small tensors are used as F32 everywhere: widen a BF16 copy once.
            let count = info.elements() as usize;
            let Some(src) = file.get(info.offset..).and_then(|b| b.get(..count * 2)) else {
                return self.fail(format!("{name} is smaller than its shape"));
            };
            t.ty = GgmlType::F32;
            t.source = Some(Source::Widened(self.widened.len()));
            t.offset = 0;
            t.size_bytes = count * 4;
            self.widened.push(widen_bf16(src).into());
        }
        *out = t;
        self.claimed.insert(info.name);
        true
    }

    /// Reports the first tensor of the file that nothing claimed
    /// (`CheckAllClaimed`).
    fn check_all_claimed(&mut self) -> bool {
        let gguf = self.gguf;
        match gguf.tensors().iter().find(|t| !self.claimed.contains(t.name)) {
            Some(tensor) => self.fail(format!("unexpected tensor {}", tensor.name)),
            None => true,
        }
    }

    /// `BindLayer`.
    fn layer(&mut self, c: &Inkling2Config, il: usize, layer: &mut LayerWeights) -> bool {
        let global = c.global_layer[il];
        layer.is_global = global;
        layer.is_core = c.is_core(il as u32);
        let wanted = |place: Where| match place {
            Where::All => true,
            Where::Swa => !global,
            Where::Global => global,
            Where::NotFirst => il != 0,
        };
        for f in &FIELDS {
            if wanted(f.place) {
                let shape = (f.shape)(c, global);
                if !self.take((f.get_mut)(layer), &blk(il, f.suffix), f.kind, &shape, false) {
                    return false;
                }
            }
        }
        let nvfp4 =
            [layer.ffn_gate_up_exps.ty, layer.ffn_down_exps.ty].map(|t| t == GgmlType::Nvfp4);
        for (f, needed) in SCALE_FIELDS.iter().zip(nvfp4) {
            let shape = (f.shape)(c, false);
            if !self.take((f.get_mut)(layer), &blk(il, f.suffix), f.kind, &shape, !needed) {
                return false;
            }
        }
        true
    }

    /// The loop controllers and message queries of every core layer
    /// (`BindLoop`).
    fn bind_loop(&mut self, c: &Inkling2Config, layers: &mut [LayerWeights]) -> bool {
        let shapes = [
            [2 * n(c.n_embd), n(c.gate_rank)],
            [n(c.gate_rank), n(c.n_embd)],
            [n(c.gate_rank), n(c.n_embd)],
        ];
        let core = c.core_start as usize..c.core_end as usize;
        for (il, layer) in layers.iter_mut().enumerate().take(core.end).skip(core.start) {
            for (s, stream) in STREAM_NAMES.iter().enumerate() {
                for (part, part_name) in LOOP_PARTS.iter().enumerate() {
                    let name = blk(il, &format!("loop_{stream}_ctrl_{part_name}.weight"));
                    let out = layer.loop_ctl[s].part_mut(part);
                    if !self.take(out, &name, Kind::F32, &shapes[part], false) {
                        return false;
                    }
                }
            }
            let mut packed = TensorRef::default();
            if !self.take(
                &mut packed,
                &blk(il, "loop_msg_query.weight"),
                Kind::F32,
                &[n(c.n_embd), STREAMS as u64],
                false,
            ) {
                return false;
            }
            for (s, query) in layer.msg_query.iter_mut().enumerate() {
                *query = packed.row(s as u64);
            }
        }
        true
    }
}

/// F32 values of BF16 values: each 16-bit pattern becomes the high half of
/// a little-endian F32 (`Take`'s widening).
pub fn widen_bf16(bf16: &[u8]) -> Vec<u8> {
    bf16.as_chunks::<2>().0.iter().flat_map(|&[low, high]| [0, 0, low, high]).collect()
}

/// Whether every little-endian F32 value of `f32_bytes` is a BF16 value, its
/// low 16 bits zero (the device check `k_check_bf16_exact`).
pub fn is_bf16_exact(f32_bytes: &[u8]) -> bool {
    f32_bytes.as_chunks::<4>().0.iter().all(|v| v[0] == 0 && v[1] == 0)
}

/// The BF16 copy of F32 values: their high halves, which equal them when
/// [`is_bf16_exact`] holds (`k_f32_to_bf16`).
pub fn bf16_bits(f32_bytes: &[u8]) -> Vec<u16> {
    f32_bytes.as_chunks::<4>().0.iter().map(|v| u16::from_le_bytes([v[2], v[3]])).collect()
}

/// `%g` with six significant digits: how `std::ostream` prints a double.
fn format_g6(x: f64) -> String {
    if x == 0.0 || !x.is_finite() {
        return if x == 0.0 { "0".into() } else { x.to_string() };
    }
    let scientific = format!("{x:.5e}");
    let (mantissa, exponent) = scientific.split_once('e').unwrap_or((&scientific, "0"));
    let exponent: i32 = exponent.parse().unwrap_or(0);
    let trim = |s: &str| -> String {
        if s.contains('.') {
            s.trim_end_matches('0').trim_end_matches('.').to_string()
        } else {
            s.into()
        }
    };
    if !(-4..6).contains(&exponent) {
        let sign = if exponent < 0 { '-' } else { '+' };
        format!("{}e{sign}{:02}", trim(mantissa), exponent.abs())
    } else {
        let decimals = (5 - exponent) as usize;
        trim(&format!("{x:.decimals$}"))
    }
}

impl Inkling2Weights {
    /// Parses the metadata, then finds and checks every tensor: name, shape
    /// and type (the supported set; F32 where the format needs it; NVFP4 only
    /// on experts, with its per-expert scale). Any other tensor of the file
    /// is an error (`Bind`). `file` is the mapped file `gguf` was parsed
    /// from; only BF16 small tensors are read from it.
    pub fn bind(gguf: &Gguf<'_>, file: &[u8]) -> Result<Self, String> {
        let config = Inkling2Config::from_gguf(gguf)?;
        let mut w = Self { config, ..Self::default() };
        w.layers = vec![LayerWeights::default(); w.config.n_phys as usize];
        let mut b = Binder::new(gguf, file);
        let c = &w.config;
        let embd = n(c.n_embd);
        let ok =
            b.take(
                &mut w.token_embd,
                "token_embd.weight",
                Kind::Matrix,
                &[embd, n(c.n_vocab)],
                false,
            ) && b.take(
                &mut w.token_embd_norm,
                "token_embd_norm.weight",
                Kind::F32,
                &[embd],
                false,
            ) && b.take(&mut w.output, "output.weight", Kind::Matrix, &[embd, n(c.n_vocab)], false)
                && b.take(&mut w.output_norm, "output_norm.weight", Kind::F32, &[embd], false)
                && b.take(
                    &mut w.output_res_query,
                    "output_res_query.weight",
                    Kind::F32,
                    &[embd],
                    false,
                )
                && w.layers.iter_mut().enumerate().all(|(il, layer)| b.layer(c, il, layer))
                && b.bind_loop(c, &mut w.layers)
                && b.check_all_claimed();
        if !ok {
            return Err(b.why.unwrap_or_default());
        }
        w.widened = b.widened;
        Ok(w)
    }

    /// The bytes of a bound tensor: in `file` (the mapping it was bound
    /// from) or in its widened copy.
    pub fn bytes<'s>(&'s self, file: &'s [u8], t: &TensorRef) -> Option<&'s [u8]> {
        let source: &[u8] = match t.source? {
            Source::File => file,
            Source::Widened(i) => self.widened.get(i)?,
        };
        source.get(t.offset..)?.get(..t.size_bytes)
    }

    /// Calls `f(name, tensor)` for every bound tensor under a
    /// layout-independent name: the GGUF name, `blk.N.msg_query.<q|k|v|ffn>`
    /// and `blk.N.loop.<stream>.<down|gain|forget>` (`ForEachTensor`).
    pub fn for_each_tensor(&self, mut f: impl FnMut(&str, &TensorRef)) {
        let globals = [
            ("token_embd.weight", &self.token_embd),
            ("token_embd_norm.weight", &self.token_embd_norm),
            ("output.weight", &self.output),
            ("output_norm.weight", &self.output_norm),
            ("output_res_query.weight", &self.output_res_query),
        ];
        for (name, tensor) in globals {
            f(name, tensor);
        }
        for (il, layer) in self.layers.iter().enumerate() {
            for field in FIELDS.iter().chain(&SCALE_FIELDS) {
                let tensor = (field.get)(layer);
                if tensor.is_bound() {
                    f(&blk(il, field.suffix), tensor);
                }
            }
            if !layer.is_core {
                continue;
            }
            for (s, stream) in STREAM_NAMES.iter().enumerate() {
                f(&blk(il, &format!("msg_query.{stream}")), &layer.msg_query[s]);
                for (part, part_name) in LOOP_PARTS.iter().enumerate() {
                    f(
                        &blk(il, &format!("loop.{stream}.{part_name}")),
                        layer.loop_ctl[s].part(part),
                    );
                }
            }
        }
    }

    /// A multi-line summary: layout, tensors and bytes per type, expert
    /// types per layer run (`Summarize`).
    pub fn summarize(&self) -> String {
        let mut by_type: BTreeMap<&'static str, (usize, u64)> = BTreeMap::new();
        let mut tensors = 0usize;
        self.for_each_tensor(|_, t| {
            let total = by_type.entry(t.ty.name()).or_default();
            total.0 += 1;
            total.1 += t.size_bytes as u64;
            tensors += 1;
        });
        let mut out = format!("layout inkling2_loop (24 blocks), {tensors} tensors\n");
        for (ty, (count, bytes)) in &by_type {
            out += &format!(
                "  {ty}: {count} tensors, {} MiB\n",
                format_g6(*bytes as f64 / (1024.0 * 1024.0))
            );
        }
        // Expert types per layer, as runs: "L0-19 NVFP4/NVFP4, L20-23 Q8_0/Q8_0".
        out += "  experts (gate_up/down):";
        let label = |l: &LayerWeights| {
            format!("{}/{}", l.ffn_gate_up_exps.ty.name(), l.ffn_down_exps.ty.name())
        };
        let mut il = 0;
        while il < self.layers.len() {
            let run = label(&self.layers[il]);
            let mut end = il;
            while end + 1 < self.layers.len() && label(&self.layers[end + 1]) == run {
                end += 1;
            }
            out += &format!("{} L{il}-{end} {run}", if il != 0 { "," } else { "" });
            il = end + 1;
        }
        out.push('\n');
        out
    }

    /// The F32 tensors decode reads as BF16 copies when every value is
    /// BF16-exact (`InitDecode`): the router of every layer, then the loop
    /// controllers' down, gain and forget matrices of every stream, layer by
    /// layer. Checkpoints store them in BF16 and the GGUF widens them to F32.
    pub fn bf16_copy_tensors(&self) -> Vec<&TensorRef> {
        let mut out = Vec::new();
        for layer in &self.layers {
            out.push(&layer.ffn_gate_inp);
            for controller in &layer.loop_ctl {
                out.extend([&controller.down, &controller.gain, &controller.forget]);
            }
        }
        out.retain(|t| t.is_bound() && t.size_bytes != 0);
        out
    }

    /// Whether decode reads [`Inkling2Weights::bf16_copy_tensors`] as BF16
    /// copies: all of them are F32 and every value is BF16-exact, else all
    /// stay F32. The C++ checks this on the device after the upload, so the
    /// mapping is not faulted back in; this is the same rule on the host
    /// bytes.
    pub fn bf16_copies_exact(&self, file: &[u8]) -> bool {
        self.bf16_copy_tensors()
            .into_iter()
            .all(|t| t.ty == GgmlType::F32 && self.bytes(file, t).is_some_and(is_bf16_exact))
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    #[test]
    fn nvfp4_geometry_matches_the_reader() {
        assert_eq!(GgmlType::Nvfp4.block(), (64, 36));
        let experts = 2304u64 * 2304 * 128;
        assert_eq!(nvfp4_bytes(experts), GgmlType::Nvfp4.encoded_bytes(experts).unwrap());
        assert_eq!(nvfp4_bytes(experts), 382_205_952);
        assert_eq!(nvfp4_bytes(100), 0);
    }

    #[test]
    fn bf16_rules() {
        let values = [1.5f32, -2.0, 0.0, f32::from_bits(0x3f80_0001)];
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        assert!(is_bf16_exact(&bytes[..12]));
        assert!(!is_bf16_exact(&bytes));
        assert_eq!(bf16_bits(&bytes), [0x3fc0, 0xc000, 0x0000, 0x3f80]);
        let bf16: Vec<u8> = [0x3fc0u16, 0xc000].iter().flat_map(|v| v.to_le_bytes()).collect();
        assert_eq!(widen_bf16(&bf16), &bytes[..8]);
    }

    #[test]
    fn summary_numbers_print_as_ostream() {
        assert_eq!(format_g6(0.0), "0");
        assert_eq!(format_g6(1234.5678), "1234.57");
        assert_eq!(format_g6(364.5), "364.5");
        assert_eq!(format_g6(0.00878906), "0.00878906");
        assert_eq!(format_g6(0.0000123), "1.23e-05");
        assert_eq!(format_g6(1234567.0), "1.23457e+06");
        assert_eq!(format_g6(100000.0), "100000");
        assert_eq!(format_g6(999999.5), "1e+06");
    }

    /// A GGUF image of `tensors` (name, dims, type, payload), no metadata.
    fn image(tensors: &[(&str, &[u64], GgmlType, Vec<u8>)]) -> Vec<u8> {
        let mut b = b"GGUF".to_vec();
        b.extend_from_slice(&3u32.to_le_bytes());
        b.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        b.extend_from_slice(&0u64.to_le_bytes());
        let mut offset = 0u64;
        for (name, dims, ty, data) in tensors {
            b.extend_from_slice(&(name.len() as u64).to_le_bytes());
            b.extend_from_slice(name.as_bytes());
            b.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for d in *dims {
                b.extend_from_slice(&d.to_le_bytes());
            }
            b.extend_from_slice(&ty.id().to_le_bytes());
            b.extend_from_slice(&offset.to_le_bytes());
            offset += (data.len() as u64).div_ceil(32) * 32;
        }
        b.resize(b.len().next_multiple_of(32), 0);
        for (_, _, _, data) in tensors {
            let start = b.len();
            b.extend_from_slice(data);
            b.resize(start + data.len().next_multiple_of(32), 0);
        }
        b
    }

    #[test]
    fn take_checks_type_and_shape_and_widens_bf16() {
        let bf16: Vec<u8> =
            [0x3fc0u16, 0xc000, 0x0001].iter().flat_map(|v| v.to_le_bytes()).collect();
        let bytes = image(&[
            ("small", &[3], GgmlType::Bf16, bf16),
            ("f32", &[2, 2], GgmlType::F32, vec![0; 16]),
            ("nv", &[64], GgmlType::Nvfp4, vec![0; 36]),
            ("q4", &[32], GgmlType::Q4_0, vec![0; 18]),
        ]);
        let gguf = Gguf::parse(&bytes).unwrap();
        let mut b = Binder::new(&gguf, &bytes);
        let mut t = TensorRef::default();
        assert!(b.take(&mut t, "small", Kind::F32, &[3], false));
        assert_eq!(
            (t.source, t.ty, t.size_bytes, t.ne, t.n_dims),
            (Some(Source::Widened(0)), GgmlType::F32, 12, [3, 1, 1], 1)
        );
        assert_eq!(&*b.widened[0], &[0, 0, 0xc0, 0x3f, 0, 0, 0, 0xc0, 0, 0, 1, 0]);
        assert!(b.take(&mut t, "f32", Kind::F32, &[2, 2], false));
        assert_eq!((t.source, t.n_dims, t.ne), (Some(Source::File), 2, [2, 2, 1]));
        // Everything is claimed but the two tensors below.
        assert!(!b.check_all_claimed());
        assert_eq!(b.why.take().unwrap(), "unexpected tensor nv");
        // A missing optional tensor leaves `out` as it is.
        let mut missing = TensorRef::default();
        assert!(b.take(&mut missing, "absent", Kind::F32, &[1], true));
        assert!(!missing.is_bound());
        assert!(!b.take(&mut missing, "absent", Kind::F32, &[1], false));
        assert_eq!(b.why.take().unwrap(), "missing tensor absent");
        assert!(!b.take(&mut t, "f32", Kind::F32, &[4], false));
        assert_eq!(b.why.take().unwrap(), "f32 has shape [2, 2], expected [4]");
        assert!(!b.take(&mut t, "nv", Kind::Matrix, &[64], false));
        assert_eq!(b.why.take().unwrap(), "nv is NVFP4, not an allowed weight type");
        assert!(!b.take(&mut t, "nv", Kind::F32, &[64], false));
        assert_eq!(b.why.take().unwrap(), "nv is NVFP4, expected F32");
        assert!(b.take(&mut t, "nv", Kind::Expert, &[64], false));
        assert_eq!(t.size_bytes, 36);
        assert!(!b.take(&mut t, "q4", Kind::Expert, &[32], false));
        assert_eq!(b.why.take().unwrap(), "q4 is Q4_0, not an allowed expert type");
        // The first failure stays.
        assert!(!b.fail("first".into()) && !b.fail("second".into()));
        assert_eq!(b.why.as_deref(), Some("first"));
    }

    #[test]
    fn message_query_rows_split_the_packed_tensor() {
        let packed = TensorRef {
            source: Some(Source::File),
            offset: 1024,
            size_bytes: 2304 * 4 * 4,
            ty: GgmlType::F32,
            ne: [2304, 4, 1],
            n_dims: 2,
        };
        let row = packed.row(3);
        assert_eq!(
            (row.offset, row.size_bytes, row.ne, row.n_dims),
            (1024 + 3 * 2304 * 4, 2304 * 4, [2304, 1, 1], 1)
        );
    }
}
