//! The Qwen3-Reranker engine (`engine.{hpp,cpp}`): weights, device buffers
//! and the packed forward pass. It takes token ids and returns f32 margins.
//!
//! Numerical contract (Gufo's FORWARD.md): f32 residual, norms, RoPE,
//! softmax and head; BF16 GEMM inputs with exact BF16 weights; K/V and P in
//! f16. Every kernel's result for a token depends only on its own sequence,
//! never on the batch it is packed with, so a pair's score has the same bits
//! however the pairs are packed, split, ordered or share their prefix.

use std::path::Path;

use gufo_hip::{
    Bf16, DeviceBuffer, DeviceCopy, DeviceIndices, DeviceSlice, DeviceSliceMut, ErrorKind, F16,
    HipError, IndexSpec, LaunchError, MappedFile, Stream,
};
use gufo_qwen3_reranker_kernels as k;

use crate::config::{ModelConfig, NO_TOKEN, YES_TOKEN};
use crate::plan::{AttnPlan, SeqSpec, build_attn_plan};

/// Row pitches (elements) of the BF16 GEMM operands: k + 64, which keeps
/// consecutive rows off a 2 KB stride. Weights are repacked with the pitch
/// at load; activations are produced with it (`kLdH`, `kLdQ`, `kLdI`).
const LD_H: usize = 1024 + 64;
const LD_Q: usize = 2048 + 64;
const LD_I: usize = 3072 + 64;
/// Row pitch of the f32 residual stream (`k::kLdR`).
const LD_R: usize = 1024 + 32;
const HIDDEN: usize = 1024;
const Q_WIDTH: usize = 2048;
const KV_WIDTH: usize = 1024;
const INTER: usize = 3072;
/// Halves per 16-slot key tile of K or V over the 8 kv heads, and per
/// 16-query tile of Q over the 16 heads (the attention fragment layouts).
const KV_TILE: usize = 8 * 8 * 256;
const Q_TILE: usize = 16 * 8 * 256;

/// `EngineOptions`. The runner uses the defaults; the tests change them to
/// check that every setting returns the same bits.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EngineOptions {
    /// Tokens per forward; a longer sequence runs alone.
    pub max_batch_tokens: usize,
    /// Attention key slots per forward (2 KiB of K and 2 KiB of V each).
    /// Every pair holds its own copy of the keys it reads: a shared prefix
    /// runs once but is copied into each pair's slots. The default holds a
    /// full token batch of ordinary pairs; a sequence over it runs alone.
    pub max_kv_slots: usize,
    /// Exact: the last layer's Q, attention, O and FFN run only for each
    /// pair's last row.
    pub last_layer_trim: bool,
    /// Keep the f32 final hidden row of every pair.
    pub dump_hidden: bool,
    /// Canonical tiling: every pair's query tiles are split at the pair's
    /// own boundary (the token after this marker), in every path, so a
    /// prefix row runs the identical tile and WMMA sequence whether the
    /// prefix is shared or recomputed per pair. Token ids of "<Document"
    /// and ">:"; the boundary is the index just past their first occurrence.
    pub boundary_marker: Vec<u32>,
}

impl Default for EngineOptions {
    fn default() -> Self {
        Self {
            max_batch_tokens: 49152,
            max_kv_slots: 98304,
            last_layer_trim: true,
            dump_hidden: false,
            boundary_marker: vec![75692, 26818],
        }
    }
}

/// The index just past the first occurrence of `marker` in `ids`, 0 when
/// absent or `marker` is empty (`BoundaryOf`).
pub fn boundary_of(marker: &[u32], ids: &[u32]) -> usize {
    if marker.is_empty() || ids.len() < marker.len() {
        return 0;
    }
    ids.windows(marker.len()).position(|w| w == marker).map_or(0, |i| i + marker.len())
}

/// `PairScore`.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct PairScore {
    /// `l_yes - l_no`, f32.
    pub margin: f32,
    pub l_yes: f32,
    pub l_no: f32,
}

/// Why a call failed (`Status` other than `kOk`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Failure {
    Cancelled,
    Invalid,
    Failed,
    /// A HIP error that leaves the device or its context unusable.
    DeviceLost,
}

/// A failed call: what kind, and why.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EngineError {
    pub failure: Failure,
    pub message: String,
}

impl EngineError {
    fn new(failure: Failure, message: impl Into<String>) -> Self {
        Self { failure, message: message.into() }
    }

    fn invalid(message: impl Into<String>) -> Self {
        Self::new(Failure::Invalid, message)
    }

    fn failed(message: impl Into<String>) -> Self {
        Self::new(Failure::Failed, message)
    }

    fn cancelled() -> Self {
        Self::new(Failure::Cancelled, "")
    }
}

/// `IsDeviceLoss`: HIP errors that leave the device or its context unusable
/// (sticky faults, device gone); every other HIP error is an ordinary
/// failure. A stream that an earlier such error poisoned stays lost.
fn is_device_loss(error: &HipError) -> bool {
    match error.kind {
        ErrorKind::Poisoned => true,
        ErrorKind::Runtime => matches!(
            error.code,
            100 /* no device */
            | 4 /* deinitialized */
            | 214 /* ECC not correctable */
            | 700 /* illegal address */
            | 719 /* launch failure */
            | 702 /* launch timeout */
            | 710 /* assert */
            | 709 /* context is destroyed */
        ),
        _ => false,
    }
}

impl From<HipError> for EngineError {
    fn from(error: HipError) -> Self {
        let failure = if is_device_loss(&error) { Failure::DeviceLost } else { Failure::Failed };
        Self::new(failure, error.to_string())
    }
}

impl From<LaunchError> for EngineError {
    fn from(error: LaunchError) -> Self {
        match error {
            LaunchError::Hip(error) => error.into(),
            other => Self::failed(other.to_string()),
        }
    }
}

type Result<T> = std::result::Result<T, EngineError>;

/// One decoder layer's weights; linear weights at their padded pitch.
struct LayerWeights {
    in_norm: DeviceBuffer<Bf16>,
    post_norm: DeviceBuffer<Bf16>,
    q_norm: DeviceBuffer<Bf16>,
    k_norm: DeviceBuffer<Bf16>,
    /// q, k and v stacked row-wise: [4096][LD_H].
    wqkv: DeviceBuffer<Bf16>,
    /// [1024][LD_Q].
    wo: DeviceBuffer<Bf16>,
    /// gate and up stacked row-wise: [6144][LD_H].
    wgu: DeviceBuffer<Bf16>,
    /// [1024][LD_I].
    wdown: DeviceBuffer<Bf16>,
}

/// A device buffer that only grows (`DevBuf::Alloc`).
struct Grow<T: DeviceCopy> {
    buffer: Option<DeviceBuffer<T>>,
}

impl<T: DeviceCopy> Grow<T> {
    const fn new() -> Self {
        Self { buffer: None }
    }

    fn ensure(&mut self, stream: &Stream, len: usize, bytes: &mut usize) -> Result<()> {
        let have = self.buffer.as_ref().map_or(0, DeviceBuffer::len);
        if len > have {
            self.buffer = None;
            self.buffer = Some(stream.alloc_persistent::<T>(len)?);
            *bytes += (len - have) * size_of::<T>();
        }
        Ok(())
    }

    /// The first `len` elements; [`Engine::capacity`] sized the buffer.
    fn view(&self, len: usize) -> Result<DeviceSlice<'_, T>> {
        match &self.buffer {
            Some(buffer) if buffer.len() >= len => Ok(buffer.slice(0..len)),
            _ => Err(EngineError::failed("activation buffer not sized")),
        }
    }

    fn view_mut(&mut self, len: usize) -> Result<DeviceSliceMut<'_, T>> {
        match &mut self.buffer {
            Some(buffer) if buffer.len() >= len => Ok(buffer.slice_mut(0..len)),
            _ => Err(EngineError::failed("activation buffer not sized")),
        }
    }
}

/// The activations of one forward (`Engine::Impl`'s activation buffers).
struct Activations {
    counters: Grow<i32>,
    pos: Grow<i32>,
    tile_pos: Grow<i32>,
    resid: Grow<f32>,
    wide: Grow<f32>,
    obuf: Grow<f32>,
    tiles: Grow<u32>,
    tiles2: Grow<u32>,
    kf: Grow<F16>,
    vf: Grow<F16>,
    qf: Grow<F16>,
    xn: Grow<Bf16>,
    xq: Grow<Bf16>,
    ctx: Grow<Bf16>,
    hbuf: Grow<Bf16>,
    l_yes: Grow<f32>,
    l_no: Grow<f32>,
    margin: Grow<f32>,
    hidden: Grow<f32>,
}

/// The index tables of one forward, each with the exact bound of its
/// micro-batch.
struct Tables {
    ids: DeviceIndices,
    last: DeviceIndices,
    zeros: DeviceIndices,
    row_slot_off: DeviceIndices,
    row_slots: DeviceIndices,
    q_row_slot: DeviceIndices,
    row_slot_off2: DeviceIndices,
    row_slots2: DeviceIndices,
    q_row_slot2: DeviceIndices,
}

/// `Engine`.
pub struct Engine {
    config: ModelConfig,
    options: EngineOptions,
    stream: Stream,
    layers: Vec<LayerWeights>,
    /// [vocab][1024]; also the tied head, whose "yes" and "no" rows the
    /// score reads.
    embed: DeviceBuffer<Bf16>,
    final_norm: DeviceBuffer<Bf16>,
    inv_freq: DeviceBuffer<f32>,
    act: Activations,
    hidden_rows: Vec<f32>,
    device_bytes: usize,
}

/// Upload of a host array into a new exact allocation.
fn upload_new<T: DeviceCopy>(stream: &Stream, host: &[T]) -> Result<DeviceBuffer<T>> {
    let mut buffer = stream.alloc_persistent::<T>(host.len())?;
    stream.upload(host, buffer.as_mut_slice())?;
    Ok(buffer)
}

/// `len` indices with `spec`, holding `values` (non-negative `i32`, or -1 as
/// padding).
fn indices(stream: &Stream, values: &[i32], spec: IndexSpec) -> Result<DeviceIndices> {
    let mut buffer = stream.alloc_indices_with(values.len().max(1), spec)?;
    let host: Vec<u32> = values.iter().map(|&v| v as u32).collect();
    stream.upload_indices(&host, &mut buffer)?;
    Ok(buffer)
}

/// A positive `u32` index bound.
fn bound(value: usize) -> Result<u32> {
    u32::try_from(value.max(1)).map_err(|_| EngineError::failed("index bound exceeds u32"))
}

fn int(value: usize) -> Result<i32> {
    i32::try_from(value).map_err(|_| EngineError::failed("extent exceeds i32"))
}

/// The safetensors file's tensors, checked as BF16.
struct Checkpoint {
    file: std::sync::Arc<MappedFile>,
    tensors: std::collections::HashMap<String, (usize, usize, Vec<u64>)>,
}

impl Checkpoint {
    fn open(path: &Path) -> Result<Self> {
        let file = MappedFile::open(path)
            .map_err(|_| EngineError::failed(format!("cannot open {}", path.display())))?;
        // The core reader checks the header (types, shapes, extents, tiling).
        let (header, payload) = gufo_safetensors::parse_file(file.bytes())
            .map_err(|e| EngineError::failed(format!("{}: {}", path.display(), e.message)))?;
        let mut tensors = std::collections::HashMap::new();
        for (name, entry) in header.tensors() {
            if entry.dtype != gufo_safetensors::Dtype::BF16 {
                return Err(EngineError::failed(format!("tensor {name} is not BF16")));
            }
            let begin = (payload + entry.begin) as usize;
            let end = (payload + entry.end) as usize;
            tensors.insert(name.to_string(), (begin, end, entry.shape().to_vec()));
        }
        Ok(Self { file, tensors })
    }

    /// The BF16 elements of `name`, which must have `shape`.
    fn read(&self, name: &str, shape: &[u64]) -> Result<Vec<Bf16>> {
        let (begin, end, have) = self
            .tensors
            .get(name)
            .ok_or_else(|| EngineError::failed(format!("missing tensor {name}")))?;
        if have != shape {
            return Err(EngineError::failed(format!("unexpected shape for {name}")));
        }
        let bytes = self
            .file
            .bytes()
            .get(*begin..*end)
            .ok_or_else(|| EngineError::failed(format!("short read for {name}")))?;
        Ok(bytes.as_chunks::<2>().0.iter().map(|b| Bf16(u16::from_le_bytes(*b))).collect())
    }
}

/// `rows x cols` elements at row pitch `ld` into `out` from row `row0` on;
/// the padding stays zero (`UploadRows` into a zeroed buffer).
fn put_rows(out: &mut [Bf16], row0: usize, ld: usize, src: &[Bf16], cols: usize) {
    for (r, row) in src.chunks_exact(cols).enumerate() {
        let at = (row0 + r) * ld;
        out[at..at + cols].copy_from_slice(row);
    }
}

impl Engine {
    /// `Engine::Create`: reads config.json, checks the shape and loads the
    /// weights.
    pub fn create(model_dir: &Path, options: EngineOptions) -> Result<Self> {
        let config = ModelConfig::read(model_dir).map_err(EngineError::failed)?;
        config.supported().map_err(EngineError::failed)?;
        let load = gufo_hip::CodeObjectLoad::start(k::load_code_objects);
        let stream = Stream::new()?;
        let ckpt = Checkpoint::open(&model_dir.join("model.safetensors"))?;
        let h = config.hidden as u64;
        let i = config.inter as u64;
        let qw = (config.heads * config.head_dim) as u64;
        let kw = (config.kv_heads * config.head_dim) as u64;
        let put = |name: &str, shape: &[u64]| -> Result<DeviceBuffer<Bf16>> {
            upload_new(&stream, &ckpt.read(name, shape)?)
        };
        let embed = put("model.embed_tokens.weight", &[config.vocab as u64, h])?;
        let final_norm = put("model.norm.weight", &[h])?;
        let head_dim = config.head_dim as u64;
        let mut layers = Vec::with_capacity(config.layers as usize);
        for l in 0..config.layers {
            let p = format!("model.layers.{l}.");
            let in_norm = put(&format!("{p}input_layernorm.weight"), &[h])?;
            let post_norm = put(&format!("{p}post_attention_layernorm.weight"), &[h])?;
            let q_norm = put(&format!("{p}self_attn.q_norm.weight"), &[head_dim])?;
            let k_norm = put(&format!("{p}self_attn.k_norm.weight"), &[head_dim])?;
            // Linear weights are repacked with row pitch k + 64 (same bytes
            // per row, padding zero and never read); the fused projections
            // are exact byte copies of the three (two) matrices, stacked
            // row-wise.
            let pitched = |parts: &[(String, u64, u64)], ld: usize| -> Result<_> {
                let rows: u64 = parts.iter().map(|(_, rows, _)| rows).sum();
                let mut host = vec![Bf16(0); rows as usize * ld];
                let mut row0 = 0;
                for (name, rows, cols) in parts {
                    let src = ckpt.read(name, &[*rows, *cols])?;
                    put_rows(&mut host, row0, ld, &src, *cols as usize);
                    row0 += *rows as usize;
                }
                upload_new(&stream, &host)
            };
            let wo = pitched(&[(format!("{p}self_attn.o_proj.weight"), h, qw)], LD_Q)?;
            let wdown = pitched(&[(format!("{p}mlp.down_proj.weight"), h, i)], LD_I)?;
            let wqkv = pitched(
                &[
                    (format!("{p}self_attn.q_proj.weight"), qw, h),
                    (format!("{p}self_attn.k_proj.weight"), kw, h),
                    (format!("{p}self_attn.v_proj.weight"), kw, h),
                ],
                LD_H,
            )?;
            let wgu = pitched(
                &[
                    (format!("{p}mlp.gate_proj.weight"), i, h),
                    (format!("{p}mlp.up_proj.weight"), i, h),
                ],
                LD_H,
            )?;
            layers.push(LayerWeights { in_norm, post_norm, q_norm, k_norm, wqkv, wo, wgu, wdown });
        }
        let half = (config.head_dim / 2) as usize;
        let inv: Vec<f32> = (0..half)
            .map(|i| config.rope_theta.powf(-(2.0 * i as f64) / f64::from(config.head_dim)) as f32)
            .collect();
        let inv_freq = upload_new(&stream, &inv)?;
        let device_bytes = 2
            * (embed.len()
                + final_norm.len()
                + layers
                    .iter()
                    .map(|w| {
                        w.in_norm.len()
                            + w.post_norm.len()
                            + w.q_norm.len()
                            + w.k_norm.len()
                            + w.wqkv.len()
                            + w.wo.len()
                            + w.wgu.len()
                            + w.wdown.len()
                    })
                    .sum::<usize>());
        stream.synchronize()?;
        load.wait()?;
        Ok(Self {
            config,
            options,
            stream,
            layers,
            embed,
            final_norm,
            inv_freq,
            act: Activations {
                counters: Grow::new(),
                pos: Grow::new(),
                tile_pos: Grow::new(),
                resid: Grow::new(),
                wide: Grow::new(),
                obuf: Grow::new(),
                tiles: Grow::new(),
                tiles2: Grow::new(),
                kf: Grow::new(),
                vf: Grow::new(),
                qf: Grow::new(),
                xn: Grow::new(),
                xq: Grow::new(),
                ctx: Grow::new(),
                hbuf: Grow::new(),
                l_yes: Grow::new(),
                l_no: Grow::new(),
                margin: Grow::new(),
                hidden: Grow::new(),
            },
            hidden_rows: Vec::new(),
            device_bytes,
        })
    }

    pub fn config(&self) -> &ModelConfig {
        &self.config
    }

    pub fn options(&self) -> &EngineOptions {
        &self.options
    }

    /// Bytes of the weights and the activation buffers on the device.
    pub fn device_bytes(&self) -> usize {
        self.device_bytes
    }

    /// f32 final normed hidden rows of the last [`Engine::score`] call
    /// ([`EngineOptions::dump_hidden`]).
    pub fn hidden_rows(&self) -> &[f32] {
        &self.hidden_rows
    }

    /// The pair's canonical boundary: the index just past the first boundary
    /// marker in `ids`, 0 when absent. A shared prefix must have exactly
    /// this length for every pair.
    pub fn boundary(&self, ids: &[u32]) -> usize {
        boundary_of(&self.options.boundary_marker, ids)
    }

    /// Scores each full token sequence (prompt prefix, body and suffix; the
    /// score is read at the last token). The result for a sequence depends
    /// only on its own tokens. `cancelled` is polled between layers.
    ///
    /// `shared_prefix > 0` declares that the first `shared_prefix` tokens of
    /// every sequence are identical (checked; [`Failure::Invalid`]
    /// otherwise). The prefix then runs once per micro-batch and its K/V are
    /// read by every pair; the result is bit-identical to scoring each pair
    /// in full.
    pub fn score(
        &mut self,
        seqs: &[Vec<u32>],
        cancelled: Option<&dyn Fn() -> bool>,
        shared_prefix: usize,
    ) -> Result<Vec<PairScore>> {
        let mut out = vec![PairScore::default(); seqs.len()];
        self.hidden_rows.clear();
        if self.options.dump_hidden {
            self.hidden_rows.resize(seqs.len() * HIDDEN, 0.0);
        }
        for (i, seq) in seqs.iter().enumerate() {
            if seq.is_empty() {
                return Err(EngineError::invalid(format!("empty sequence at index {i}")));
            }
            if seq.iter().any(|&id| id >= self.config.vocab as u32) {
                return Err(EngineError::invalid(format!("token id out of range in sequence {i}")));
            }
        }
        if shared_prefix > 0 {
            for (q, seq) in seqs.iter().enumerate() {
                if seq.len() <= shared_prefix || seqs[0][..shared_prefix] != seq[..shared_prefix] {
                    return Err(EngineError::invalid(format!(
                        "sequence {q} does not start with the declared shared prefix"
                    )));
                }
                if self.boundary(seq) != shared_prefix {
                    return Err(EngineError::invalid(format!(
                        "sequence {q}: the shared prefix is not this pair's canonical boundary"
                    )));
                }
            }
        }
        // Key slots a sequence of the attention plan owns: 32-aligned,
        // holding its prefix keys and its own.
        let aligned = |n: usize| n.div_ceil(32) * 32;
        // A pair's slots: with a shared prefix, one sequence over the prefix
        // and its own rows; without, its canonical boundary splits it in
        // two, and the second half also holds the keys before the boundary.
        let marker = self.options.boundary_marker.clone();
        let (max_tokens, max_slots) = (self.options.max_batch_tokens, self.options.max_kv_slots);
        let pair_slots = |s: &[u32]| {
            if shared_prefix > 0 {
                return aligned(s.len());
            }
            let b = boundary_of(&marker, s);
            if b > 0 && b < s.len() { aligned(b) + aligned(s.len()) } else { aligned(s.len()) }
        };
        let mut i = 0;
        while i < seqs.len() {
            let mut batch: Vec<&[u32]> = Vec::new();
            let mut j = i;
            let mut tokens = shared_prefix;
            let mut slots = aligned(shared_prefix);
            while j < seqs.len()
                && (batch.is_empty()
                    || (tokens + seqs[j].len() - shared_prefix <= max_tokens
                        && slots + pair_slots(&seqs[j]) <= max_slots))
            {
                batch.push(&seqs[j]);
                tokens += seqs[j].len() - shared_prefix;
                slots += pair_slots(&seqs[j]);
                j += 1;
            }
            let dump = self.options.dump_hidden;
            let scores = self.forward(&batch, cancelled, shared_prefix, dump)?;
            for (p, (score, hidden)) in scores.into_iter().enumerate() {
                out[i + p] = score;
                if let Some(hidden) = hidden {
                    self.hidden_rows[(i + p) * HIDDEN..(i + p + 1) * HIDDEN]
                        .copy_from_slice(&hidden);
                }
            }
            i = j;
        }
        Ok(out)
    }

    /// Grows the activation buffers for `t` tokens and `p` pairs
    /// (`Capacity`).
    fn capacity(&mut self, t: usize, p: usize, full: &AttnPlan, trim: &AttnPlan) -> Result<()> {
        let s = &self.stream;
        let b = &mut self.device_bytes;
        let a = &mut self.act;
        let nkt = full.nkt.max(trim.nkt) as usize;
        let ntiles = full.ntiles.max(trim.ntiles) as usize;
        a.counters.ensure(s, t / 256 + 2, b)?;
        a.pos.ensure(s, t, b)?;
        a.tile_pos.ensure(s, p, b)?;
        a.resid.ensure(s, t * LD_R, b)?;
        a.wide.ensure(s, t * Q_WIDTH, b)?;
        a.obuf.ensure(s, t * HIDDEN, b)?;
        a.tiles.ensure(s, full.tiles.len().max(1), b)?;
        a.tiles2.ensure(s, trim.tiles.len().max(1), b)?;
        a.kf.ensure(s, nkt * KV_TILE, b)?;
        a.vf.ensure(s, nkt * KV_TILE, b)?;
        a.qf.ensure(s, ntiles * Q_TILE, b)?;
        a.xn.ensure(s, t * LD_H, b)?;
        a.xq.ensure(s, p * LD_H, b)?;
        a.ctx.ensure(s, t * LD_Q, b)?;
        a.hbuf.ensure(s, t * LD_I, b)?;
        a.l_yes.ensure(s, p, b)?;
        a.l_no.ensure(s, p, b)?;
        a.margin.ensure(s, p, b)?;
        a.hidden.ensure(s, p * HIDDEN, b)?;
        Ok(())
    }

    /// One micro-batch (`Forward`): the scores, and with `dump` each pair's
    /// f32 final hidden row.
    #[allow(clippy::too_many_lines)]
    fn forward(
        &mut self,
        batch: &[&[u32]],
        cancelled: Option<&dyn Fn() -> bool>,
        shared: usize,
        dump: bool,
    ) -> Result<Vec<(PairScore, Option<Vec<f32>>)>> {
        let pairs = batch.len();
        // Packed layout: [shared prefix rows (once)] [pair 0 rest] [pair 1
        // rest] ...
        let t = shared + batch.iter().map(|s| s.len() - shared).sum::<usize>();
        let mut ids = vec![0i32; t];
        let mut pos = vec![0i32; t];
        let mut last = vec![0i32; pairs];
        let mut pair_off = vec![0usize; pairs];
        let mut pair_n = vec![0usize; pairs];
        let mut off = 0;
        if shared > 0 {
            for i in 0..shared {
                ids[i] = batch[0][i] as i32;
                pos[i] = i as i32;
            }
            off = shared;
        }
        for (p, s) in batch.iter().enumerate() {
            let n = s.len() - shared;
            for i in 0..n {
                ids[off + i] = s[shared + i] as i32;
                pos[off + i] = (shared + i) as i32;
            }
            pair_off[p] = off;
            pair_n[p] = n;
            last[p] = (off + n - 1) as i32;
            off += n;
        }
        // Attention plans. Full plan: every packed row is a query; a shared
        // prefix is its own sequence and its K/V rows also feed the head of
        // each pair's slot range. Trim plan (last layer only): one query per
        // pair (the last token), keys = prefix rows + the pair's own rows.
        // Canonical tiling: a pair with boundary B is two sequences,
        // positions [0, B) and [B, n), so the tile table of a prefix row is
        // the same with or without sharing.
        let mut bnd = vec![0usize; pairs];
        if shared == 0 {
            for (p, s) in batch.iter().enumerate() {
                let b = self.boundary(s);
                if b > 0 && b < s.len() {
                    bnd[p] = b;
                }
            }
        }
        let c = |v: usize| v as i32;
        let mut specs = Vec::with_capacity(2 * pairs + 1);
        if shared > 0 {
            specs.push(SeqSpec { q_row0: 0, q_count: c(shared), ..SeqSpec::default() });
        }
        for p in 0..pairs {
            let b = bnd[p];
            if b > 0 {
                specs.push(SeqSpec {
                    q_row0: c(pair_off[p]),
                    q_count: c(b),
                    first_pos: 0,
                    pre_len: 0,
                    own_row: c(pair_off[p]),
                    pre_row0: 0,
                });
                specs.push(SeqSpec {
                    q_row0: c(pair_off[p] + b),
                    q_count: c(pair_n[p] - b),
                    first_pos: c(b),
                    pre_len: c(b),
                    own_row: c(pair_off[p] + b),
                    pre_row0: c(pair_off[p]),
                });
            } else {
                specs.push(SeqSpec {
                    q_row0: c(pair_off[p]),
                    q_count: c(pair_n[p]),
                    first_pos: c(shared),
                    pre_len: c(shared),
                    own_row: c(pair_off[p]),
                    pre_row0: 0,
                });
            }
        }
        let full = build_attn_plan(&specs, t).map_err(EngineError::failed)?;
        let trim_layer = self.options.last_layer_trim;
        let mut tile_pos = vec![0i32; pairs];
        let trim = if trim_layer {
            let mut ts = Vec::with_capacity(pairs);
            for p in 0..pairs {
                if bnd[p] > 0 {
                    ts.push(SeqSpec {
                        q_row0: c(p),
                        q_count: 1,
                        first_pos: c(pair_n[p] - 1),
                        pre_len: c(bnd[p]),
                        own_row: c(pair_off[p] + bnd[p]),
                        pre_row0: c(pair_off[p]),
                    });
                } else {
                    ts.push(SeqSpec {
                        q_row0: c(p),
                        q_count: 1,
                        first_pos: c(shared + pair_n[p] - 1),
                        pre_len: c(shared),
                        own_row: c(pair_off[p]),
                        pre_row0: 0,
                    });
                }
                tile_pos[p] = c(shared + pair_n[p] - 1);
            }
            build_attn_plan(&ts, t).map_err(EngineError::failed)?
        } else {
            AttnPlan::default()
        };
        full.check(t).map_err(EngineError::failed)?;
        trim.check(pairs).map_err(EngineError::failed)?;
        self.capacity(t, pairs, &full, &trim)?;

        let s = &self.stream;
        let signed = |b: usize| -> Result<IndexSpec> { Ok(IndexSpec::below(bound(b)?).signed()) };
        let tables = Tables {
            ids: indices(s, &ids, signed(self.config.vocab as usize)?)?,
            last: indices(s, &last, signed(t)?)?,
            zeros: indices(s, &vec![0; pairs + 1], signed(1)?)?,
            row_slot_off: indices(s, &full.row_slot_off, signed(full.slot_count() + 1)?)?,
            row_slots: indices(s, &full.row_slots, signed(full.nkt as usize * 16)?)?,
            q_row_slot: indices(s, &full.q_row_slot, signed(full.ntiles as usize * 16)?.padded())?,
            row_slot_off2: indices(s, &trim.row_slot_off, signed(trim.slot_count() + 1)?)?,
            row_slots2: indices(s, &trim.row_slots, signed(trim.nkt as usize * 16)?)?,
            q_row_slot2: indices(s, &trim.q_row_slot, signed(trim.ntiles as usize * 16)?.padded())?,
        };
        let a = &mut self.act;
        s.upload(&full.tiles, a.tiles.view_mut(full.tiles.len())?)?;
        s.upload(&trim.tiles, a.tiles2.view_mut(trim.tiles.len())?)?;
        s.fill_bytes(a.counters.view_mut(t / 256 + 2)?, 0)?;
        s.upload(&pos, a.pos.view_mut(t)?)?;
        s.upload(&tile_pos, a.tile_pos.view_mut(pairs)?)?;
        // Fragment buffers are zeroed once per batch: pad slots are never
        // written and V pad slots must be zero.
        let kv_len = full.nkt as usize * KV_TILE;
        s.fill_bytes(a.kf.view_mut(kv_len)?, 0)?;
        s.fill_bytes(a.vf.view_mut(kv_len)?, 0)?;
        s.fill_bytes(a.qf.view_mut(full.ntiles as usize * Q_TILE)?, 0)?;

        let eps = self.config.eps;
        let vocab = self.config.vocab as usize;
        let (ti, pi) = (int(t)?, int(pairs)?);
        let (ld_h, ld_q, ld_i, ld_r) = (LD_H as i32, LD_Q as i32, LD_I as i32, LD_R as i32);
        k::embed_gather(
            s,
            a.resid.view_mut(t * LD_R)?,
            self.embed.as_slice(),
            tables.ids.slice(0..t),
            ti,
            vocab,
        )?;
        // The previous layer's down GEMM already wrote this layer's input
        // norm.
        let mut in_norm_done = false;
        // A pending residual add: only the trimmed last layer's (per pair).
        let mut delta = false;
        let layer_count = self.layers.len();
        for l in 0..layer_count {
            if let Some(cancelled) = cancelled {
                s.synchronize()?;
                if cancelled() {
                    return Err(EngineError::cancelled());
                }
            }
            let w = &self.layers[l];
            let is_trim = trim_layer && l == layer_count - 1;
            if !in_norm_done {
                k::add_norm(
                    s,
                    a.resid.view_mut(t * LD_R)?,
                    w.in_norm.as_slice(),
                    a.xn.view_mut(t * LD_H)?,
                    ld_h,
                    ti,
                    eps,
                )?;
            }
            in_norm_done = false;
            if !is_trim {
                let kv_len = full.nkt as usize * KV_TILE;
                let q_len = full.ntiles as usize * Q_TILE;
                k::gemm_qkv_prep(
                    s,
                    w.wqkv.as_slice(),
                    a.xn.view(t * LD_H)?,
                    ti,
                    ld_h,
                    ld_h,
                    a.pos.view(t)?,
                    w.q_norm.as_slice(),
                    w.k_norm.as_slice(),
                    self.inv_freq.as_slice(),
                    eps,
                    tables.row_slot_off.slice(0..t + 1),
                    tables.row_slots.slice(0..full.slot_count()),
                    a.kf.view_mut(kv_len)?,
                    a.vf.view_mut(kv_len)?,
                    full.nkt,
                    a.qf.view_mut(q_len)?,
                    tables.q_row_slot.slice(0..t),
                    full.slot_count(),
                    full.ntiles,
                )?;
                k::attention_packed(
                    s,
                    a.qf.view(q_len)?,
                    a.kf.view(kv_len)?,
                    a.vf.view(kv_len)?,
                    a.ctx.view_mut(t * LD_Q)?,
                    a.tiles.view(full.tiles.len())?,
                    full.ntiles,
                    full.nkt,
                    ld_q,
                    t,
                )?;
                // resid += O projection, then the post-attention norm of the
                // finished rows into xn.
                k::gemm_resid_norm(
                    s,
                    w.wo.as_slice(),
                    a.ctx.view(t * LD_Q)?,
                    a.resid.view_mut(t * LD_R)?,
                    ti,
                    HIDDEN as i32,
                    Q_WIDTH as i32,
                    ld_q,
                    ld_q,
                    ld_r,
                    a.counters.view_mut(t.div_ceil(256))?,
                    w.post_norm.as_slice(),
                    a.xn.view_mut(t * LD_H)?,
                    ld_h,
                    eps,
                )?;
                // silu(gate) * up, BF16.
                k::gemm_gate_up_silu(
                    s,
                    w.wgu.as_slice(),
                    a.xn.view(t * LD_H)?,
                    a.hbuf.view_mut(t * LD_I)?,
                    ti,
                    INTER as i32,
                    HIDDEN as i32,
                    ld_h,
                    ld_h,
                    ld_i,
                )?;
                if l + 1 < layer_count {
                    // resid += down projection, then the next layer's input
                    // norm into xn.
                    k::gemm_resid_norm(
                        s,
                        w.wdown.as_slice(),
                        a.hbuf.view(t * LD_I)?,
                        a.resid.view_mut(t * LD_R)?,
                        ti,
                        HIDDEN as i32,
                        INTER as i32,
                        ld_i,
                        ld_i,
                        ld_r,
                        a.counters.view_mut(t.div_ceil(256))?,
                        self.layers[l + 1].in_norm.as_slice(),
                        a.xn.view_mut(t * LD_H)?,
                        ld_h,
                        eps,
                    )?;
                    in_norm_done = true;
                } else {
                    // resid += down projection.
                    k::gemm_resid(
                        s,
                        w.wdown.as_slice(),
                        a.hbuf.view(t * LD_I)?,
                        a.resid.view_mut(t * LD_R)?,
                        ti,
                        HIDDEN as i32,
                        INTER as i32,
                        ld_i,
                        ld_i,
                        ld_r,
                    )?;
                }
            } else {
                // Last layer: K and V for every token, everything else for
                // each pair's last row only.
                k::gemm(
                    s,
                    w.wqkv.slice(Q_WIDTH * LD_H..(Q_WIDTH + 2 * KV_WIDTH) * LD_H),
                    a.xn.view(t * LD_H)?,
                    a.wide.view_mut(t * Q_WIDTH)?,
                    ti,
                    (2 * KV_WIDTH) as i32,
                    HIDDEN as i32,
                    ld_h,
                    ld_h,
                    Q_WIDTH as i32,
                )?;
                let kv_len = trim.nkt as usize * KV_TILE;
                let q_len = trim.ntiles as usize * Q_TILE;
                s.fill_bytes(a.kf.view_mut(kv_len)?, 0)?;
                s.fill_bytes(a.vf.view_mut(kv_len)?, 0)?;
                s.fill_bytes(a.qf.view_mut(q_len)?, 0)?;
                k::kv_prep_frag(
                    s,
                    a.wide.view(t * Q_WIDTH)?,
                    Q_WIDTH as i32,
                    a.pos.view(t)?,
                    w.k_norm.as_slice(),
                    self.inv_freq.as_slice(),
                    tables.row_slot_off2.slice(0..t + 1),
                    tables.row_slots2.slice(0..trim.slot_count()),
                    a.kf.view_mut(kv_len)?,
                    a.vf.view_mut(kv_len)?,
                    trim.nkt,
                    ti,
                    eps,
                    trim.slot_count(),
                )?;
                k::gather_rows_bf16(
                    s,
                    a.xn.view(t * LD_H)?,
                    tables.last.slice(0..pairs),
                    a.xq.view_mut(pairs * LD_H)?,
                    ld_h,
                    ld_h,
                    pi,
                    t,
                )?;
                // Q of the last rows through the same fused epilogue as the
                // other layers (the rows own no K/V slots here), so the Q
                // bits are those of an untrimmed layer.
                k::gemm_qkv_prep(
                    s,
                    w.wqkv.as_slice(),
                    a.xq.view(pairs * LD_H)?,
                    pi,
                    ld_h,
                    ld_h,
                    a.tile_pos.view(pairs)?,
                    w.q_norm.as_slice(),
                    w.k_norm.as_slice(),
                    self.inv_freq.as_slice(),
                    eps,
                    tables.zeros.slice(0..pairs + 1),
                    tables.row_slots2.slice(0..trim.slot_count()),
                    a.kf.view_mut(kv_len)?,
                    a.vf.view_mut(kv_len)?,
                    trim.nkt,
                    a.qf.view_mut(q_len)?,
                    tables.q_row_slot2.slice(0..pairs),
                    trim.slot_count(),
                    trim.ntiles,
                )?;
                k::attention_packed(
                    s,
                    a.qf.view(q_len)?,
                    a.kf.view(kv_len)?,
                    a.vf.view(kv_len)?,
                    a.ctx.view_mut(pairs * LD_Q)?,
                    a.tiles2.view(trim.tiles.len())?,
                    trim.ntiles,
                    trim.nkt,
                    ld_q,
                    pairs,
                )?;
                k::gemm(
                    s,
                    w.wo.as_slice(),
                    a.ctx.view(pairs * LD_Q)?,
                    a.obuf.view_mut(pairs * HIDDEN)?,
                    pi,
                    HIDDEN as i32,
                    Q_WIDTH as i32,
                    ld_q,
                    ld_q,
                    HIDDEN as i32,
                )?;
                k::add_norm_rows(
                    s,
                    a.resid.view_mut(t * LD_R)?,
                    tables.last.slice(0..pairs),
                    a.obuf.view(pairs * HIDDEN)?,
                    w.post_norm.as_slice(),
                    a.xn.view_mut(pairs * LD_H)?,
                    ld_h,
                    pi,
                    eps,
                    t,
                )?;
                k::gemm_gate_up_silu(
                    s,
                    w.wgu.as_slice(),
                    a.xn.view(pairs * LD_H)?,
                    a.hbuf.view_mut(pairs * LD_I)?,
                    pi,
                    INTER as i32,
                    HIDDEN as i32,
                    ld_h,
                    ld_h,
                    ld_i,
                )?;
                k::gemm(
                    s,
                    w.wdown.as_slice(),
                    a.hbuf.view(pairs * LD_I)?,
                    a.obuf.view_mut(pairs * HIDDEN)?,
                    pi,
                    HIDDEN as i32,
                    INTER as i32,
                    ld_i,
                    ld_i,
                    HIDDEN as i32,
                )?;
                // Indexed by pair.
                delta = true;
            }
        }
        // Only the trimmed last layer leaves a pending per-pair residual
        // delta for the head; every other layer has already added its
        // projections to resid.
        let yes = YES_TOKEN as usize * HIDDEN;
        let no = NO_TOKEN as usize * HIDDEN;
        let delta = if delta { Some(a.obuf.view(pairs * HIDDEN)?) } else { None };
        let hidden_out = if dump { Some(a.hidden.view_mut(pairs * HIDDEN)?) } else { None };
        k::head(
            s,
            a.resid.view_mut(t * LD_R)?,
            tables.last.slice(0..pairs),
            delta,
            self.final_norm.as_slice(),
            self.embed.slice(yes..yes + HIDDEN),
            self.embed.slice(no..no + HIDDEN),
            a.l_yes.view_mut(pairs)?,
            a.l_no.view_mut(pairs)?,
            a.margin.view_mut(pairs)?,
            hidden_out,
            pi,
            eps,
            t,
        )?;
        let mut ly = vec![0f32; pairs];
        let mut ln = vec![0f32; pairs];
        let mut mg = vec![0f32; pairs];
        s.download(a.l_yes.view(pairs)?, &mut ly)?;
        s.download(a.l_no.view(pairs)?, &mut ln)?;
        s.download(a.margin.view(pairs)?, &mut mg)?;
        let mut hidden = Vec::new();
        if dump {
            hidden = vec![0f32; pairs * HIDDEN];
            s.download(a.hidden.view(pairs * HIDDEN)?, &mut hidden)?;
        }
        s.synchronize()?;
        drop(tables);
        Ok((0..pairs)
            .map(|p| {
                let score = PairScore { margin: mg[p], l_yes: ly[p], l_no: ln[p] };
                let row = dump.then(|| hidden[p * HIDDEN..(p + 1) * HIDDEN].to_vec());
                (score, row)
            })
            .collect())
    }
}
