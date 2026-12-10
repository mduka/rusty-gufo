//! The Qwen3-VL vision tower of keyframe conditioning (`model.visual.*` of
//! the text encoder's shards: depth 27, hidden 1152, deepstack taps 8, 16
//! and 24): patch embedding, position interpolation, the blocks and the
//! merger, over BF16 and F32 rocBLAS GEMMs (standard and strided batched).
//!
//! Upstream: Gufo v0.40.0's `src/models/minimax_h3/vision_tower.hip` from
//! line 341 on (host code) and `vision_tower.hpp`; the file's first 340
//! lines (its 10 kernels) are the kernel crate's, launched through
//! `kernels/adapters_vision.hip`.
//!
//! Owner: WP2 (prompt and vision); S1 adds the shared types and signatures.
//!
//! Every step is Gufo's, in its order: one non-blocking stream and one
//! rocBLAS handle (atomics not allowed) per call, the weights read tensor by
//! tensor from their shards and copied into exact device allocations, the
//! BF16 patches and the F32 rotary table prepared on the host, then the
//! patch embedding, the 27 blocks with tiled attention (at most 1,024 query
//! rows per tile), the deepstack mergers after blocks 8, 16 and 24 and the
//! final merger. Each weight copy waits for its stream (Gufo copies from
//! pageable memory, which HIP stages before the call returns); the device
//! work and its order are unchanged.

use std::fs::File;
use std::os::unix::fs::FileExt;

use gufo_hip::blas::{GemmProblem, Op, RocBlas, RocblasAlgo, RocblasStatus, Strides};
use gufo_hip::{Bf16, DeviceBuffer, DeviceCopy, DeviceSlice, DeviceSliceMut, LaunchError, Stream};
use gufo_minimax_h3_kernels as k;

use crate::runtime::{CancelCheck, DType, Error, ModelInventory, Result};

/// One keyframe prepared for the vision tower (`KeyframeVision`).
/// `pixel_values` holds `grid_h · grid_w` rows of 3 · 2 (temporal patch) ·
/// 16 · 16 = 1536 f32 in the `Qwen2VLImageProcessorFast` patch layout:
/// element `((c · 2 + t) · 16 + y) · 16 + x`, the single frame duplicated
/// across both temporal taps, normalized as `(u8 / 255 - 0.5) / 0.5`. Rows
/// are merge-block-major: each group of four rows is the 2x2 block the patch
/// mergers consume.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct KeyframeVision {
    pub pixel_values: Vec<f32>,
    /// Patches along the column axis (image height / 16).
    pub grid_h: i32,
    /// Patches along the row axis (image width / 16).
    pub grid_w: i32,
}

/// What [`encode_vision`] returns for one keyframe, as BF16 bits.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct VisionEmbedding {
    /// `grid_h / 2 · grid_w / 2` rows of 5120 (`model.visual.merger`).
    pub merged: Vec<u16>,
    /// The three `model.visual.deepstack_merger_list` taps (after blocks 8,
    /// 16 and 24), tap-major: `3 · rows · 5120`; empty unless requested.
    pub deepstack: Vec<u16>,
}

// `vt::k*` of Gufo's file.
const HIDDEN: u32 = 1152;
const HEADS: u32 = 16;
const HEAD_DIM: u32 = 72;
const HALF: u32 = 36;
const QKV: u32 = 3456;
const INTERMEDIATE: u32 = 4304;
const MERGE_IN: u32 = 4608;
const OUT: u32 = 5120;
const PATCH_DIM: u32 = 1536;
const DEPTH: u32 = 27;
/// Rows of the learned position table (`num_position_embeddings`).
const POSITIONS: usize = 2304;
/// The most query rows one attention tile scores.
const TILE: u32 = 1024;

/// `EncodeVision`: one keyframe through the tower; `deepstack` selects the
/// taps too (Gufo's non-null `deepstack`).
pub fn encode_vision(
    inventory: &ModelInventory,
    vision: &KeyframeVision,
    deepstack: bool,
    cancel: CancelCheck<'_>,
) -> Result<VisionEmbedding> {
    let mut output = VisionEmbedding::default();
    encode_one_vision(inventory, vision, cancel, &mut output, deepstack)?;
    Ok(output)
}

fn fail(message: impl Into<String>) -> Error {
    Error::runtime(message)
}

/// `Checked(phase)`: a kernel launch Gufo checks under this phase name.
fn checked(phase: &str, result: std::result::Result<(), LaunchError>) -> Result<()> {
    result.map_err(|error| fail(format!("MiniMax H3 vision tower {phase} launch: {error}")))
}

/// A rocBLAS call: its status as Gufo reports it (`what failed: <status>`),
/// or the argument gufo-hip refused before calling.
fn blas(
    what: &str,
    result: std::result::Result<std::result::Result<(), RocblasStatus>, LaunchError>,
) -> Result<()> {
    match result {
        Ok(Ok(())) => Ok(()),
        Ok(Err(status)) => {
            Err(fail(format!("MiniMax H3 vision tower {what} failed: {}", status.code)))
        }
        Err(error) => Err(fail(format!("MiniMax H3 vision tower {what} failed: {error}"))),
    }
}

/// `Buffer::Allocate`: an exact device allocation (`hipMalloc`).
fn allocate<T: DeviceCopy>(stream: &Stream, len: usize) -> Result<DeviceBuffer<T>> {
    stream
        .alloc_persistent(len)
        .map_err(|error| fail(format!("allocate MiniMax H3 vision tower buffer: {error}")))
}

/// `HostFloatToBf16`: round to nearest even; a NaN is truncated with bit 6
/// set, which the shift drops (Gufo's arithmetic, so a NaN whose payload
/// sits in the low 16 bits becomes an infinity, as in the C++ build).
fn host_float_to_bf16(value: f32) -> u16 {
    let bits = value.to_bits();
    if value.is_nan() {
        return ((bits | 0x0040) >> 16) as u16;
    }
    let rounding = 0x7FFF + ((bits >> 16) & 1);
    (bits.wrapping_add(rounding) >> 16) as u16
}

/// `LoadRaw`: a BF16 tensor's payload read from its shard.
fn load_raw(inventory: &ModelInventory, name: &str) -> Result<Vec<u8>> {
    let descriptor = inventory
        .find_tensor(name)
        .ok_or_else(|| fail(format!("MiniMax H3 vision tower tensor is missing: {name}")))?;
    if descriptor.dtype != DType::BFloat16 {
        return Err(fail(format!("MiniMax H3 vision tower tensor dtype differs: {name}")));
    }
    let bytes = usize::try_from(descriptor.payload_bytes)
        .ok()
        .filter(|bytes| bytes % 2 == 0)
        .ok_or_else(|| fail(format!("MiniMax H3 vision tower tensor payload invalid: {name}")))?;
    let path = inventory.model_root().join(&descriptor.shard);
    let file = File::open(&path).map_err(|error| {
        fail(format!("cannot open MiniMax H3 vision tower shard {}: {error}", path.display()))
    })?;
    let mut out = vec![0u8; bytes];
    let mut read = 0usize;
    while read < bytes {
        match file.read_at(&mut out[read..], descriptor.file_offset + read as u64) {
            Ok(0) => {
                return Err(fail(format!(
                    "short read loading MiniMax H3 vision tower tensor {name}"
                )));
            }
            Ok(count) => read += count,
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {}
            Err(_) => {
                return Err(fail(format!(
                    "short read loading MiniMax H3 vision tower tensor {name}"
                )));
            }
        }
    }
    Ok(out)
}

/// One BF16 weight on the device: read, allocated and copied (Gufo's `load`
/// with a shape check when `elements` is given, `LoadMerger`'s without).
fn load(
    inventory: &ModelInventory,
    stream: &Stream,
    name: &str,
    elements: Option<usize>,
) -> Result<DeviceBuffer<Bf16>> {
    let raw = load_raw(inventory, name)?;
    if elements.is_some_and(|elements| raw.len() / 2 != elements) {
        return Err(fail(format!("MiniMax H3 vision tower tensor shape differs: {name}")));
    }
    let mut slot = allocate::<Bf16>(stream, raw.len() / 2)?;
    stream
        .upload_bytes(&raw, slot.as_mut_slice())
        .map_err(|_| fail("MiniMax H3 vision tower weight upload failed"))?;
    Ok(slot)
}

/// A block's weights (`VisionTowerWeights::Block`).
struct Block {
    norm1_w: DeviceBuffer<Bf16>,
    norm1_b: DeviceBuffer<Bf16>,
    qkv_w: DeviceBuffer<Bf16>,
    qkv_b: DeviceBuffer<Bf16>,
    proj_w: DeviceBuffer<Bf16>,
    proj_b: DeviceBuffer<Bf16>,
    norm2_w: DeviceBuffer<Bf16>,
    norm2_b: DeviceBuffer<Bf16>,
    fc1_w: DeviceBuffer<Bf16>,
    fc1_b: DeviceBuffer<Bf16>,
    fc2_w: DeviceBuffer<Bf16>,
    fc2_b: DeviceBuffer<Bf16>,
}

impl Block {
    fn load(inventory: &ModelInventory, stream: &Stream, block: u32) -> Result<Self> {
        let base = format!("model.visual.blocks.{block}");
        let hidden = HIDDEN as usize;
        let qkv = QKV as usize;
        let intermediate = INTERMEDIATE as usize;
        let get = |suffix: &str, elements: usize| {
            load(inventory, stream, &format!("{base}{suffix}"), Some(elements))
        };
        Ok(Self {
            norm1_w: get(".norm1.weight", hidden)?,
            norm1_b: get(".norm1.bias", hidden)?,
            qkv_w: get(".attn.qkv.weight", qkv * hidden)?,
            qkv_b: get(".attn.qkv.bias", qkv)?,
            proj_w: get(".attn.proj.weight", hidden * hidden)?,
            proj_b: get(".attn.proj.bias", hidden)?,
            norm2_w: get(".norm2.weight", hidden)?,
            norm2_b: get(".norm2.bias", hidden)?,
            fc1_w: get(".mlp.linear_fc1.weight", intermediate * hidden)?,
            fc1_b: get(".mlp.linear_fc1.bias", intermediate)?,
            fc2_w: get(".mlp.linear_fc2.weight", hidden * intermediate)?,
            fc2_b: get(".mlp.linear_fc2.bias", hidden)?,
        })
    }
}

/// A patch merger's weights (`VisionTowerWeights::Merger`, `LoadMerger`).
struct Merger {
    norm_w: DeviceBuffer<Bf16>,
    norm_b: DeviceBuffer<Bf16>,
    fc1_w: DeviceBuffer<Bf16>,
    fc1_b: DeviceBuffer<Bf16>,
    fc2_w: DeviceBuffer<Bf16>,
    fc2_b: DeviceBuffer<Bf16>,
}

impl Merger {
    fn load(inventory: &ModelInventory, stream: &Stream, base: &str) -> Result<Self> {
        let prefix = format!("model.visual.{base}");
        let get = |suffix: &str| load(inventory, stream, &format!("{prefix}{suffix}"), None);
        Ok(Self {
            norm_w: get(".norm.weight")?,
            norm_b: get(".norm.bias")?,
            fc1_w: get(".linear_fc1.weight")?,
            fc1_b: get(".linear_fc1.bias")?,
            fc2_w: get(".linear_fc2.weight")?,
            fc2_b: get(".linear_fc2.bias")?,
        })
    }
}

/// The tower's weights (`VisionTowerWeights`), loaded per call.
struct Weights {
    patch_weight: DeviceBuffer<Bf16>,
    patch_bias: DeviceBuffer<Bf16>,
    pos_table: DeviceBuffer<Bf16>,
    blocks: Vec<Block>,
    merger: Merger,
    deepstack: [Merger; 3],
}

impl Weights {
    fn load(inventory: &ModelInventory, stream: &Stream) -> Result<Self> {
        let hidden = HIDDEN as usize;
        let patch_weight = load(
            inventory,
            stream,
            "model.visual.patch_embed.proj.weight",
            Some(hidden * PATCH_DIM as usize),
        )?;
        let patch_bias =
            load(inventory, stream, "model.visual.patch_embed.proj.bias", Some(hidden))?;
        let pos_table =
            load(inventory, stream, "model.visual.pos_embed.weight", Some(POSITIONS * hidden))?;
        let blocks =
            (0..DEPTH).map(|block| Block::load(inventory, stream, block)).collect::<Result<_>>()?;
        let merger = Merger::load(inventory, stream, "merger")?;
        let deepstack = [
            Merger::load(inventory, stream, "deepstack_merger_list.0")?,
            Merger::load(inventory, stream, "deepstack_merger_list.1")?,
            Merger::load(inventory, stream, "deepstack_merger_list.2")?,
        ];
        Ok(Self { patch_weight, patch_bias, pos_table, blocks, merger, deepstack })
    }
}

/// Gufo's `Roc` and its `linear` lambda: the handle and the F32 GEMM
/// result the bias epilogue reads.
struct Gemm<'s> {
    stream: &'s Stream,
    roc: RocBlas,
    /// Scratch for GEMM F32 results (largest row count: the intermediate).
    out: DeviceBuffer<f32>,
}

impl Gemm<'_> {
    /// `linear`: `destination = bf16(input · weightᵀ + bias)` over `count`
    /// rows (`Roc::Linear`, then `BiasKernel`).
    #[allow(clippy::too_many_arguments)]
    fn linear(
        &mut self,
        weight: &DeviceBuffer<Bf16>,
        bias: &DeviceBuffer<Bf16>,
        input: DeviceSlice<'_, Bf16>,
        in_cols: u32,
        out_cols: u32,
        count: u32,
        destination: DeviceSliceMut<'_, Bf16>,
    ) -> Result<()> {
        // out_f32[batch][rows] = W[rows][cols] x in[batch][cols].
        let problem = GemmProblem {
            trans_a: Op::T,
            trans_b: Op::N,
            m: out_cols as usize,
            n: count as usize,
            k: in_cols as usize,
        };
        blas(
            "linear",
            self.roc.gemm_ex(
                self.stream,
                problem,
                weight.as_slice(),
                in_cols as usize,
                input,
                in_cols as usize,
                None,
                self.out.as_mut_slice(),
                out_cols as usize,
                RocblasAlgo::Standard,
            ),
        )?;
        checked(
            "linear",
            k::vision_bias(
                self.stream,
                self.out.as_slice(),
                bias.as_slice(),
                destination,
                count,
                out_cols,
            ),
        )
    }

    /// `Roc::Scores`: `S[h] = Q[h] K[h]ᵀ`, BF16 in, F32 out, per head.
    #[allow(clippy::too_many_arguments)]
    fn scores(
        &self,
        key_major: DeviceSlice<'_, Bf16>,
        key_stride: usize,
        query_major: DeviceSlice<'_, Bf16>,
        query_stride: usize,
        scores: DeviceSliceMut<'_, f32>,
        scores_stride: usize,
        query_rows: u32,
        key_rows: u32,
    ) -> Result<()> {
        let problem = GemmProblem {
            trans_a: Op::T,
            trans_b: Op::N,
            m: key_rows as usize,
            n: query_rows as usize,
            k: HEAD_DIM as usize,
        };
        let batch =
            Strides { count: HEADS as usize, a: key_stride, b: query_stride, c: scores_stride };
        blas(
            "score GEMM",
            self.roc.gemm_strided_batched_ex(
                self.stream,
                problem,
                1.0,
                key_major,
                HEAD_DIM as usize,
                query_major,
                HEAD_DIM as usize,
                scores,
                key_rows as usize,
                batch,
            ),
        )
    }

    /// `Roc::Values`: `O[h] = P[h] V[h]`, F32 in and out; the
    /// probabilities in a `[heads][tile][key_rows]` buffer, the output a
    /// contiguous `[heads][query_rows][dim]` tile.
    fn values(
        &self,
        v_head_major: DeviceSlice<'_, f32>,
        probabilities: DeviceSlice<'_, f32>,
        output_head_major: DeviceSliceMut<'_, f32>,
        query_rows: u32,
        key_rows: u32,
        p_batch_stride: usize,
    ) -> Result<()> {
        // Row-major O[m=q][n=d] = P[m][k] V[k][n] as column-major:
        // O_cm(d,q) = V_cm(d,k) P_cm(k,q) with V head-major contiguous.
        let dim = HEAD_DIM as usize;
        let problem = GemmProblem {
            trans_a: Op::N,
            trans_b: Op::N,
            m: dim,
            n: query_rows as usize,
            k: key_rows as usize,
        };
        let batch = Strides {
            count: HEADS as usize,
            a: key_rows as usize * dim,
            b: p_batch_stride,
            c: query_rows as usize * dim,
        };
        blas(
            "value GEMM",
            self.roc.gemm_strided_batched_ex(
                self.stream,
                problem,
                1.0,
                v_head_major,
                dim,
                probabilities,
                key_rows as usize,
                output_head_major,
                dim,
                batch,
            ),
        )
    }
}

/// The rotary table: per row, 36 (cos, sin) pairs of the patch's row (pairs
/// 0 to 17) or column (pairs 18 to 35) position, in f32 as Gufo computes
/// it (`std::pow`, `std::cos` and `std::sin` of floats are glibc's `powf`,
/// `cosf` and `sinf`, which Rust's `f32` methods call too).
fn rotary_frequencies(rows: u32, grid_w: u32) -> Vec<f32> {
    // `std::pow` depends on the pair only: computed once per pair, the same
    // values as per cell.
    let divisors: [f32; 18] = std::array::from_fn(|pair| 10000.0f32.powf(pair as f32 / 18.0));
    let half = HALF as usize;
    let mut frequencies = vec![0.0f32; rows as usize * half * 2];
    for token in 0..rows {
        let py = (token / 4 / (grid_w / 2)) * 2 + (token / 2) % 2;
        let px = ((token / 4) % (grid_w / 2)) * 2 + token % 2;
        for pair in 0..half {
            let position = if pair < 18 { py } else { px };
            let angle = position as f32 / divisors[pair % 18];
            let at = (token as usize * half + pair) * 2;
            frequencies[at] = angle.cos();
            frequencies[at + 1] = angle.sin();
        }
    }
    frequencies
}

/// `EncodeOneVision`.
fn encode_one_vision(
    inventory: &ModelInventory,
    vision: &KeyframeVision,
    cancel: CancelCheck<'_>,
    output: &mut VisionEmbedding,
    deepstack: bool,
) -> Result<()> {
    if vision.grid_h < 2 || vision.grid_w < 2 || vision.grid_h % 2 != 0 || vision.grid_w % 2 != 0 {
        return Err(fail("MiniMax H3 vision grid must be even and at least 2"));
    }
    let (grid_h, grid_w) = (vision.grid_h as u32, vision.grid_w as u32);
    let rows = grid_h
        .checked_mul(grid_w)
        .filter(|rows| {
            (*rows as usize).checked_mul(PATCH_DIM as usize) == Some(vision.pixel_values.len())
        })
        .ok_or_else(|| fail("MiniMax H3 vision pixel payload differs from the grid"))?;
    let merged = rows as usize / 4;
    let merged_rows = merged as u32;
    let rows_usize = rows as usize;
    let hidden = HIDDEN as usize;
    let qkv_width = QKV as usize;
    let head_dim = HEAD_DIM as usize;

    let stream =
        Stream::new().map_err(|_| fail("MiniMax H3 vision tower stream creation failed"))?;
    let roc =
        RocBlas::new(&stream).map_err(|_| fail("MiniMax H3 vision tower rocBLAS init failed"))?;

    // --- weights
    let weights = Weights::load(inventory, &stream)?;

    // --- host-prepared inputs
    let patches: Vec<Bf16> =
        vision.pixel_values.iter().map(|&value| Bf16(host_float_to_bf16(value))).collect();
    let frequencies = rotary_frequencies(rows, grid_w);

    // --- device buffers: role-sized, no cross-role swaps: x is the running
    // residual, y is LayerNorm output, qkv the attention projection, mlp the
    // 4304-wide intermediate, merge_out the 5120-wide merged tokens.
    let tile = rows.min(TILE);
    let mut pixel_device = allocate::<Bf16>(&stream, patches.len())?;
    let mut x = allocate::<Bf16>(&stream, rows_usize * hidden)?;
    let mut y = allocate::<Bf16>(&stream, rows_usize * hidden)?;
    let mut qkv = allocate::<Bf16>(&stream, rows_usize * qkv_width)?;
    let mut mlp = allocate::<Bf16>(&stream, rows_usize * INTERMEDIATE as usize)?;
    let mut merge_out = allocate::<Bf16>(&stream, merged * OUT as usize)?;
    let mut attn_out = allocate::<Bf16>(&stream, rows_usize * hidden)?;
    let mut head_q = allocate::<Bf16>(&stream, rows_usize * qkv_width)?;
    let mut head_k = allocate::<Bf16>(&stream, rows_usize * qkv_width)?;
    let mut head_v = allocate::<Bf16>(&stream, rows_usize * qkv_width)?;
    let mut v_float = allocate::<f32>(&stream, rows_usize * qkv_width)?;
    let score_len = HEADS as usize * tile as usize * rows_usize;
    let mut scores = allocate::<f32>(&stream, score_len)?;
    let mut probabilities = allocate::<f32>(&stream, score_len)?;
    let mut out_head = allocate::<f32>(&stream, rows_usize * qkv_width)?;
    let mut rope = allocate::<f32>(&stream, frequencies.len())?;
    stream
        .upload(&patches, pixel_device.as_mut_slice())
        .and_then(|()| stream.upload(&frequencies, rope.as_mut_slice()))
        .map_err(|_| fail("MiniMax H3 vision tower input upload failed"))?;

    let gemm_out = allocate::<f32>(&stream, rows_usize * INTERMEDIATE as usize)?;
    let mut gemm = Gemm { stream: &stream, roc, out: gemm_out };

    let attention_scale = 1.0f32 / (HEAD_DIM as f32).sqrt();

    // patch_embed Linear + pos_embed.
    gemm.linear(
        &weights.patch_weight,
        &weights.patch_bias,
        pixel_device.as_slice(),
        PATCH_DIM,
        HIDDEN,
        rows,
        x.as_mut_slice(),
    )?;
    checked(
        "position",
        k::vision_position(
            &stream,
            x.as_slice(),
            weights.pos_table.as_slice(),
            y.as_mut_slice(),
            grid_h,
            grid_w,
        ),
    )?;
    std::mem::swap(&mut x, &mut y);

    let hidden_elements = rows_usize * hidden;
    for (block, b) in (0..DEPTH).zip(&weights.blocks) {
        if cancel.is_cancelled() {
            return Err(fail("MiniMax H3 vision tower cancelled"));
        }
        // norm1 -> qkv -> rope -> attention -> proj -> residual
        checked(
            "norm1",
            k::vision_layer_norm(
                &stream,
                x.as_slice(),
                y.as_mut_slice(),
                b.norm1_w.as_slice(),
                b.norm1_b.as_slice(),
                rows,
                HIDDEN,
            ),
        )?;
        gemm.linear(&b.qkv_w, &b.qkv_b, y.as_slice(), HIDDEN, QKV, rows, qkv.as_mut_slice())?;
        checked(
            "rotary",
            k::vision_rotary(&stream, qkv.as_mut_slice(), rows, QKV, 0, rope.as_slice()),
        )?;
        checked(
            "rotary",
            k::vision_rotary(&stream, qkv.as_mut_slice(), rows, QKV, HIDDEN, rope.as_slice()),
        )?;
        // Full head-major transposes of the three qkv regions.
        for (offset, head) in [(0, &mut head_q), (hidden, &mut head_k), (hidden * 2, &mut head_v)] {
            checked(
                "head layout",
                k::vision_head_layout(
                    &stream,
                    qkv.slice(offset..rows_usize * qkv_width),
                    head.as_mut_slice(),
                    rows,
                    QKV,
                ),
            )?;
        }
        checked(
            "v convert",
            k::vision_bf16_to_float(
                &stream,
                head_v.as_slice(),
                v_float.as_mut_slice(),
                rows_usize * qkv_width,
            ),
        )?;
        let mut start = 0u32;
        while start < rows {
            let count = (rows - start).min(tile);
            gemm.scores(
                head_k.as_slice(),
                rows_usize * head_dim,
                head_q.slice(start as usize * head_dim..rows_usize * qkv_width),
                rows_usize * head_dim,
                scores.as_mut_slice(),
                tile as usize * rows_usize,
                count,
                rows,
            )?;
            checked(
                "softmax",
                k::vision_softmax(
                    &stream,
                    scores.as_slice(),
                    probabilities.as_mut_slice(),
                    rows,
                    count,
                    tile,
                    attention_scale,
                ),
            )?;
            gemm.values(
                v_float.as_slice(),
                probabilities.as_slice(),
                out_head.as_mut_slice(),
                count,
                rows,
                tile as usize * rows_usize,
            )?;
            checked(
                "attention tile",
                k::vision_tile_out(
                    &stream,
                    out_head.as_slice(),
                    attn_out.as_mut_slice(),
                    rows,
                    start,
                    count,
                ),
            )?;
            start += tile;
        }
        gemm.linear(
            &b.proj_w,
            &b.proj_b,
            attn_out.as_slice(),
            HIDDEN,
            HIDDEN,
            rows,
            qkv.as_mut_slice(),
        )?;
        checked(
            "residual 1",
            k::vision_add_in_place(&stream, qkv.as_slice(), x.as_mut_slice(), hidden_elements),
        )?;
        // norm2 -> fc1 -> gelu tanh -> fc2 -> residual
        checked(
            "norm2",
            k::vision_layer_norm(
                &stream,
                x.as_slice(),
                y.as_mut_slice(),
                b.norm2_w.as_slice(),
                b.norm2_b.as_slice(),
                rows,
                HIDDEN,
            ),
        )?;
        gemm.linear(
            &b.fc1_w,
            &b.fc1_b,
            y.as_slice(),
            HIDDEN,
            INTERMEDIATE,
            rows,
            mlp.as_mut_slice(),
        )?;
        checked(
            "gelu",
            k::vision_gelu(&stream, mlp.as_mut_slice(), rows_usize * INTERMEDIATE as usize, true),
        )?;
        gemm.linear(
            &b.fc2_w,
            &b.fc2_b,
            mlp.as_slice(),
            INTERMEDIATE,
            HIDDEN,
            rows,
            y.as_mut_slice(),
        )?;
        checked(
            "residual 2",
            k::vision_add_in_place(&stream, y.as_slice(), x.as_mut_slice(), hidden_elements),
        )?;
        if block == 8 || block == 16 || block == 24 {
            // Deepstack merger (postshuffle): LayerNorm over 4x1152 rows.
            let m = &weights.deepstack[(block / 8 - 1) as usize];
            checked(
                "deepstack norm",
                k::vision_layer_norm(
                    &stream,
                    x.as_slice(),
                    y.as_mut_slice(),
                    m.norm_w.as_slice(),
                    m.norm_b.as_slice(),
                    merged_rows,
                    MERGE_IN,
                ),
            )?;
            gemm.linear(
                &m.fc1_w,
                &m.fc1_b,
                y.as_slice(),
                MERGE_IN,
                MERGE_IN,
                merged_rows,
                qkv.as_mut_slice(),
            )?;
            checked(
                "deepstack gelu",
                k::vision_gelu(&stream, qkv.as_mut_slice(), merged * MERGE_IN as usize, false),
            )?;
            gemm.linear(
                &m.fc2_w,
                &m.fc2_b,
                qkv.as_slice(),
                MERGE_IN,
                OUT,
                merged_rows,
                merge_out.as_mut_slice(),
            )?;
            if deepstack {
                let mut host = vec![Bf16::default(); merged * OUT as usize];
                stream
                    .download(merge_out.as_slice(), &mut host)
                    .map_err(|_| fail("MiniMax H3 deepstack readback failed"))?;
                output.deepstack.extend(host.iter().map(|value| value.0));
            }
        }
    }

    // Final merger: LayerNorm over 1152, then reshape to merged rows.
    let m = &weights.merger;
    checked(
        "merger norm",
        k::vision_layer_norm(
            &stream,
            x.as_slice(),
            y.as_mut_slice(),
            m.norm_w.as_slice(),
            m.norm_b.as_slice(),
            rows,
            HIDDEN,
        ),
    )?;
    gemm.linear(
        &m.fc1_w,
        &m.fc1_b,
        y.as_slice(),
        MERGE_IN,
        MERGE_IN,
        merged_rows,
        qkv.as_mut_slice(),
    )?;
    checked(
        "merger gelu",
        k::vision_gelu(&stream, qkv.as_mut_slice(), merged * MERGE_IN as usize, false),
    )?;
    gemm.linear(
        &m.fc2_w,
        &m.fc2_b,
        qkv.as_slice(),
        MERGE_IN,
        OUT,
        merged_rows,
        merge_out.as_mut_slice(),
    )?;
    let mut host = vec![Bf16::default(); merged * OUT as usize];
    stream
        .download(merge_out.as_slice(), &mut host)
        .map_err(|_| fail("MiniMax H3 vision tower readback failed"))?;
    output.merged = host.iter().map(|value| value.0).collect();
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn host_bf16_rounds_to_nearest_even_and_truncates_nan_as_gufo() {
        assert_eq!(host_float_to_bf16(1.0), 0x3F80);
        assert_eq!(host_float_to_bf16(-2.5), 0xC020);
        // Halfway cases round to even.
        assert_eq!(host_float_to_bf16(f32::from_bits(0x3F80_8000)), 0x3F80);
        assert_eq!(host_float_to_bf16(f32::from_bits(0x3F81_8000)), 0x3F82);
        assert_eq!(host_float_to_bf16(f32::from_bits(0x3F80_8001)), 0x3F81);
        // A NaN is truncated, not rounded: Gufo's `| 0x0040` falls below
        // the shift, so a payload in the low half reads as infinity.
        assert_eq!(host_float_to_bf16(f32::from_bits(0x7F80_0001)), 0x7F80);
        assert_eq!(host_float_to_bf16(f32::from_bits(0x7FC0_0000)), 0x7FC0);
        assert_eq!(host_float_to_bf16(f32::from_bits(0x7FFF_FFFF)), 0x7FFF);
        assert_eq!(host_float_to_bf16(f32::INFINITY), 0x7F80);
        // The processor's values: (u8 / 255 - 0.5) / 0.5.
        assert_eq!(host_float_to_bf16(-1.0), 0xBF80);
        assert_eq!(host_float_to_bf16(0.0), 0x0000);
    }

    #[test]
    fn rotary_rows_follow_the_merge_block_order() {
        // A 2 x 4 grid: rows are the 2x2 blocks (0,0) (0,1) (1,0) (1,1),
        // then (0,2) (0,3) (1,2) (1,3).
        let frequencies = rotary_frequencies(8, 4);
        assert_eq!(frequencies.len(), 8 * 72);
        let positions = [(0, 0), (0, 1), (1, 0), (1, 1), (0, 2), (0, 3), (1, 2), (1, 3)];
        for (token, (py, px)) in positions.into_iter().enumerate() {
            let row = &frequencies[token * 72..(token + 1) * 72];
            // Pair 0 rotates by the row position, pair 18 by the column.
            assert_eq!(row[0], (py as f32).cos());
            assert_eq!(row[1], (py as f32).sin());
            assert_eq!(row[36], (px as f32).cos());
            assert_eq!(row[37], (px as f32).sin());
            let divisor = 10000.0f32.powf(17.0 / 18.0);
            assert_eq!(row[70], (px as f32 / divisor).cos());
            assert_eq!(row[71], (px as f32 / divisor).sin());
        }
    }

    #[test]
    fn grids_and_payloads_are_checked_before_the_device() {
        let inventory = ModelInventory::default();
        for (grid_h, grid_w) in [(0, 2), (2, 0), (1, 2), (2, 3), (3, 4)] {
            let vision = KeyframeVision { pixel_values: Vec::new(), grid_h, grid_w };
            let error = encode_vision(&inventory, &vision, false, CancelCheck::NONE)
                .expect_err("an odd or small grid");
            assert_eq!(error.message(), "MiniMax H3 vision grid must be even and at least 2");
        }
        let vision = KeyframeVision { pixel_values: vec![0.0; 4 * 1536 - 1], grid_h: 2, grid_w: 2 };
        let error = encode_vision(&inventory, &vision, true, CancelCheck::NONE)
            .expect_err("a short payload");
        assert_eq!(error.message(), "MiniMax H3 vision pixel payload differs from the grid");
    }
}
