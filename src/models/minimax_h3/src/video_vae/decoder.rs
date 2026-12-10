//! The VisualVAE decoder's device path (`VideoVaeDecoder::Impl` of Gufo
//! v0.40.0's `video_vae.hip`): the weights read from their shards through a
//! 16 MiB staging buffer, the tile workspace, the F32 GEMMs with Gufo's
//! pinned rocBLAS solutions (and the library default when the database lacks
//! them), the interleaved-head attention GEMMs, one tile of one temporal
//! chunk through the 36 transformer blocks, and the chunks a frame selection
//! needs blended into output frames.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::ops::Range;
use std::time::Instant;

use gufo_hip::blas::{GemmProblem, Op, RocBlas, RocblasAlgo, Strides};
use gufo_hip::{DeviceBuffer, DeviceSlice, DeviceSliceMut, Stream};
use gufo_minimax_h3_kernels as k;

use super::{
    CHUNK_FRAMES, CHUNK_LATENTS, CHUNK_STRIDE, LATENT_CHANNELS, SPATIAL_RATIO, VideoFrames,
    VideoVaeFrameRecipe, VideoVaeOptions, VideoVaePlan, VideoVaeProgress, VideoVaeTelemetry,
    VideoVaeTileAxis, resolve_video_vae_frame_recipe, resolve_video_vae_plan,
    stitch_video_vae_tiles,
};
use crate::residency::ProcessFaults;
use crate::runtime::{
    CancelCheck, DType, Error, ModelInventory, Result, TensorDescriptor, hip_error,
};
use crate::sampling::GenerationGeometry;

const WEIGHT_STAGING_BYTES: usize = 16 << 20;
const HIDDEN: u32 = 2048;
const BLOCKS: usize = 36;
const HEADS: u32 = 32;
const HEAD_DIMENSION: u32 = 64;
const ATTENTION_WIDTH: u32 = HEADS * HEAD_DIMENSION;
const FEED_FORWARD: u32 = 8192;
const REGISTERS: u32 = 4;
const ROPE_HALF: u32 = 24;
const OUTPUT_PATCH: u32 = 3 * 4 * 16 * 16;
const NORM_EPSILON: f32 = 1.0e-5;
const GFX1151_ROCBLAS_F32_COMPACT_SOLUTION: i32 = -386;
const GFX1151_ROCBLAS_F32_WIDE_SOLUTION: i32 = -387;
const LATENTS: usize = LATENT_CHANNELS as usize;

fn milliseconds(begin: Instant) -> f64 {
    begin.elapsed().as_secs_f64() * 1000.0
}

/// `CheckLaunch`: a launch Gufo checks under `operation`.
fn launched(operation: &str, result: std::result::Result<(), gufo_hip::LaunchError>) -> Result<()> {
    result.map_err(|error| hip_error(operation, error))
}

/// `ValidateTarget`: an integrated gfx1151. Gufo asks for the current
/// device, which its processes never change from 0.
fn validate_target() -> Result<()> {
    let properties = gufo_hip::device_properties(0)
        .map_err(|error| hip_error("hipGetDeviceProperties", error))?;
    if !properties.arch_name.starts_with("gfx1151") || !properties.integrated {
        return Err(Error::runtime(format!(
            "MiniMax H3 VisualVAE supports only integrated gfx1151 Gufo Halo; detected {}",
            properties.arch_name
        )));
    }
    Ok(())
}

/// `RequireTensor`: an F32 tensor of exactly `shape`.
fn require_tensor<'a>(
    inventory: &'a ModelInventory,
    name: &str,
    shape: &[u64],
) -> Result<&'a TensorDescriptor> {
    let descriptor = inventory
        .find_tensor(name)
        .ok_or_else(|| Error::runtime(format!("MiniMax H3 VisualVAE tensor is missing: {name}")))?;
    if descriptor.dtype != DType::Float32 || descriptor.shape != shape {
        return Err(Error::runtime(format!(
            "MiniMax H3 VisualVAE tensor contract differs: {name}"
        )));
    }
    Ok(descriptor)
}

/// `ReadLatentNormalization`: `latents_mean` and `latents_std` of
/// `FL2VA/video_vae/config.json` (at most 1 MiB).
fn read_latent_normalization(
    inventory: &ModelInventory,
) -> Result<([f32; LATENTS], [f32; LATENTS])> {
    let failed =
        |reason: &str| Error::runtime(format!("MiniMax H3 VisualVAE config failed: {reason}"));
    let path = inventory.model_root().join("FL2VA/video_vae/config.json");
    let text =
        std::fs::read(&path).map_err(|error| failed(&format!("{}: {error}", path.display())))?;
    let limits = gufo_json::Limits { bytes: 1 << 20, values: usize::MAX };
    let config =
        gufo_json::parse_value(&text, limits).map_err(|error| failed(&format!("{error:?}")))?;
    let shape_differs = || failed("latent normalization shape differs");
    let mean_value = config.get("latents_mean").and_then(gufo_json::Value::as_array);
    let std_value = config.get("latents_std").and_then(gufo_json::Value::as_array);
    let (Some(mean_value), Some(std_value)) = (mean_value, std_value) else {
        return Err(shape_differs());
    };
    if mean_value.len() != LATENTS || std_value.len() != LATENTS {
        return Err(shape_differs());
    }
    let mut mean = [0.0f32; LATENTS];
    let mut deviation = [0.0f32; LATENTS];
    for index in 0..LATENTS {
        let number = |value: &gufo_json::Value| {
            gufo_json::access::number(value).ok_or_else(|| failed("value is not a number"))
        };
        mean[index] = number(&mean_value[index])? as f32;
        deviation[index] = number(&std_value[index])? as f32;
        if !mean[index].is_finite() || !deviation[index].is_finite() || deviation[index] <= 0.0 {
            return Err(failed("latent normalization contains invalid values"));
        }
    }
    Ok((mean, deviation))
}

/// `F32Gemm`: `output = input · weightᵀ` for row-major `weight` `[rows]
/// [columns]` and `input` `[batch][columns]`, with Gufo's pinned gfx1151
/// solution (the wide one for the MLP's two shapes) until rocBLAS refuses
/// one, then the library's default solution for the handle's lifetime.
struct F32Gemm {
    blas: RocBlas,
    pinned_unavailable: bool,
}

impl F32Gemm {
    #[allow(clippy::too_many_arguments)]
    fn run(
        &mut self,
        stream: &Stream,
        weight: DeviceSlice<'_, f32>,
        input: DeviceSlice<'_, f32>,
        mut output: DeviceSliceMut<'_, f32>,
        batch: usize,
        rows: usize,
        columns: usize,
    ) -> Result<()> {
        let limit = i32::MAX as usize;
        if batch == 0
            || rows == 0
            || columns == 0
            || batch > limit
            || rows > limit
            || columns > limit
        {
            return Err(Error::runtime("invalid MiniMax H3 VisualVAE F32 GEMM"));
        }
        let wide = (rows == FEED_FORWARD as usize * 2 && columns == HIDDEN as usize)
            || (rows == HIDDEN as usize && columns == FEED_FORWARD as usize);
        let pinned = if wide {
            GFX1151_ROCBLAS_F32_WIDE_SOLUTION
        } else {
            GFX1151_ROCBLAS_F32_COMPACT_SOLUTION
        };
        let problem = GemmProblem { trans_a: Op::T, trans_b: Op::N, m: rows, n: batch, k: columns };
        let gemm = |solution: i32, output: DeviceSliceMut<'_, f32>| {
            self.blas
                .gemm_ex(
                    stream,
                    problem,
                    weight,
                    columns,
                    input,
                    columns,
                    None,
                    output,
                    rows,
                    RocblasAlgo::Solution(solution),
                )
                .map_err(|error| {
                    Error::runtime(format!("invalid MiniMax H3 VisualVAE F32 GEMM: {error}"))
                })
        };
        let first = if self.pinned_unavailable { 0 } else { pinned };
        let mut status = gemm(first, output.reborrow())?;
        if status.is_err() && !self.pinned_unavailable {
            // The pinned indices come from one rocBLAS database (ROCm 10.1);
            // a library without them takes its default solution instead.
            self.pinned_unavailable = true;
            status = gemm(0, output)?;
        }
        status.map_err(|status| {
            Error::runtime(format!("MiniMax H3 VisualVAE F32 GEMM failed: {}", status.code))
        })
    }
}

/// `AttentionGemm`: the 32 heads of the scores and value products as
/// strided batches over the interleaved `[token][head][64]` rows.
struct AttentionGemm {
    blas: RocBlas,
}

impl AttentionGemm {
    fn check(sequence: usize) -> Result<()> {
        if sequence == 0 || sequence > i32::MAX as usize {
            return Err(Error::runtime("invalid MiniMax H3 VisualVAE attention GEMM"));
        }
        Ok(())
    }

    fn failed(phase: &str, error: impl std::fmt::Display) -> Error {
        Error::runtime(format!("MiniMax H3 VisualVAE attention {phase} GEMM failed: {error}"))
    }

    /// `scores[h] = scale · key[h] · query[h]ᵀ` per head (column-major
    /// `[query][key]`).
    fn scores(
        &self,
        stream: &Stream,
        query: DeviceSlice<'_, f32>,
        key: DeviceSlice<'_, f32>,
        scores: DeviceSliceMut<'_, f32>,
        sequence: usize,
        scale: f32,
    ) -> Result<()> {
        Self::check(sequence)?;
        let token_stride = (HEADS * HEAD_DIMENSION) as usize;
        let head_stride = HEAD_DIMENSION as usize;
        let problem = GemmProblem {
            trans_a: Op::T,
            trans_b: Op::N,
            m: sequence,
            n: sequence,
            k: HEAD_DIMENSION as usize,
        };
        let strides = Strides {
            count: HEADS as usize,
            a: head_stride,
            b: head_stride,
            c: sequence * sequence,
        };
        self.blas
            .gemm_strided_batched_ex(
                stream,
                problem,
                scale,
                key,
                token_stride,
                query,
                token_stride,
                scores,
                sequence,
                strides,
            )
            .map_err(|error| Self::failed("score", error))?
            .map_err(|status| Self::failed("score", status.code))
    }

    /// `output[h] = value[h] · probabilities[h]` per head, written back
    /// interleaved.
    fn values(
        &self,
        stream: &Stream,
        value: DeviceSlice<'_, f32>,
        probabilities: DeviceSlice<'_, f32>,
        output: DeviceSliceMut<'_, f32>,
        sequence: usize,
    ) -> Result<()> {
        Self::check(sequence)?;
        let token_stride = (HEADS * HEAD_DIMENSION) as usize;
        let head_stride = HEAD_DIMENSION as usize;
        let problem = GemmProblem {
            trans_a: Op::N,
            trans_b: Op::N,
            m: HEAD_DIMENSION as usize,
            n: sequence,
            k: sequence,
        };
        let strides = Strides {
            count: HEADS as usize,
            a: head_stride,
            b: sequence * sequence,
            c: head_stride,
        };
        self.blas
            .gemm_strided_batched_ex(
                stream,
                problem,
                1.0,
                value,
                token_stride,
                probabilities,
                sequence,
                output,
                token_stride,
                strides,
            )
            .map_err(|error| Self::failed("value", error))?
            .map_err(|status| Self::failed("value", status.code))
    }
}

/// `BlockWeights`.
struct BlockWeights {
    norm1: DeviceBuffer<f32>,
    qkv_weight: DeviceBuffer<f32>,
    qkv_bias: DeviceBuffer<f32>,
    output_weight: DeviceBuffer<f32>,
    output_bias: DeviceBuffer<f32>,
    scale1: DeviceBuffer<f32>,
    norm2: DeviceBuffer<f32>,
    fc1_weight: DeviceBuffer<f32>,
    fc1_bias: DeviceBuffer<f32>,
    fc2_weight: DeviceBuffer<f32>,
    fc2_bias: DeviceBuffer<f32>,
    scale2: DeviceBuffer<f32>,
}

/// The decoder's weights.
struct Weights {
    post_weight: DeviceBuffer<f32>,
    post_bias: DeviceBuffer<f32>,
    embed_weight: DeviceBuffer<f32>,
    embed_bias: DeviceBuffer<f32>,
    registers: DeviceBuffer<f32>,
    blocks: Vec<BlockWeights>,
    final_norm_weight: DeviceBuffer<f32>,
    final_norm_bias: DeviceBuffer<f32>,
    output_weight: DeviceBuffer<f32>,
    output_bias: DeviceBuffer<f32>,
}

/// The runtime buffers of `AllocateRuntime`.
struct Workspace {
    latent_mean: DeviceBuffer<f32>,
    latent_std: DeviceBuffer<f32>,
    normalized_latent: DeviceBuffer<f32>,
    latent_rows: DeviceBuffer<f32>,
    post: DeviceBuffer<f32>,
    patch_hidden: DeviceBuffer<f32>,
    hidden: DeviceBuffer<f32>,
    norm: DeviceBuffer<f32>,
    qkv: DeviceBuffer<f32>,
    query: DeviceBuffer<f32>,
    key: DeviceBuffer<f32>,
    value: DeviceBuffer<f32>,
    attention_scores: DeviceBuffer<f32>,
    attention_heads: DeviceBuffer<f32>,
    branch: DeviceBuffer<f32>,
    fc1: DeviceBuffer<f32>,
    activated: DeviceBuffer<f32>,
    rope_cos: DeviceBuffer<f32>,
    rope_sin: DeviceBuffer<f32>,
    projected: DeviceBuffer<f32>,
    local_frames_device: DeviceBuffer<i32>,
    tile_rgb: DeviceBuffer<f32>,
}

/// `ChunkPixels`: the stitched frames of one chunk, in `local_frames` order.
#[derive(Default)]
struct ChunkPixels {
    local_frames: Vec<i32>,
    rgb: Vec<f32>,
}

fn bytes<T: gufo_hip::DeviceCopy>(buffer: &DeviceBuffer<T>) -> u64 {
    (buffer.len() * size_of::<T>()) as u64
}

/// Reads a tensor's payload into a new device buffer through `staging`
/// (`LoadTensor`), checking cancellation before every chunk.
fn load_tensor(
    inventory: &ModelInventory,
    descriptor: &TensorDescriptor,
    stream: &Stream,
    staging: &mut [u8],
    cancel: CancelCheck<'_>,
) -> Result<DeviceBuffer<f32>> {
    let payload = usize::try_from(descriptor.payload_bytes)
        .map_err(|_| Error::runtime("hipMalloc MiniMax H3 VisualVAE: tensor too large"))?;
    let mut output = stream
        .alloc_persistent::<f32>(payload / size_of::<f32>())
        .map_err(|error| hip_error("hipMalloc MiniMax H3 VisualVAE", error))?;
    let path = inventory.model_root().join(&descriptor.shard);
    let mut file = File::open(&path).map_err(|error| {
        Error::runtime(format!(
            "cannot open MiniMax H3 VisualVAE shard {}: {error}",
            path.display()
        ))
    })?;
    let short_read = || {
        Error::runtime(format!(
            "short read loading MiniMax H3 VisualVAE tensor {}",
            descriptor.name
        ))
    };
    let mut copied = 0usize;
    while copied < payload {
        if cancel.is_cancelled() {
            return Err(Error::runtime("MiniMax H3 VisualVAE weight load cancelled"));
        }
        let chunk = staging.len().min(payload - copied);
        file.seek(SeekFrom::Start(descriptor.file_offset + copied as u64))
            .map_err(|_| short_read())?;
        let mut read_bytes = 0usize;
        while read_bytes < chunk {
            let result = file.read(&mut staging[read_bytes..chunk]).map_err(|_| short_read())?;
            if result == 0 {
                return Err(short_read());
            }
            read_bytes += result;
        }
        let elements = copied / size_of::<f32>()..(copied + chunk) / size_of::<f32>();
        stream
            .upload_bytes(&staging[..chunk], output.slice_mut(elements))
            .map_err(|error| hip_error("copy MiniMax H3 VisualVAE tensor", error))?;
        copied += chunk;
    }
    Ok(output)
}

/// `VideoVaeDecoder::Impl`.
pub(super) struct Decoder {
    geometry: GenerationGeometry,
    output_frame_count: i32,
    chunks: i32,
    tile_size: i32,
    y_axis: VideoVaeTileAxis,
    x_axis: VideoVaeTileAxis,
    tile_latent_height: u32,
    tile_latent_width: u32,
    patches: u32,
    sequence: u32,
    // Dropped before the stream they use.
    gemm: F32Gemm,
    attention_gemm: AttentionGemm,
    weights: Weights,
    workspace: Workspace,
    stream: Stream,
    base_telemetry: VideoVaeTelemetry,
}

/// Loads the weights (`LoadWeights`), recording their bytes and the load
/// time in `telemetry`.
struct Loader<'a> {
    inventory: &'a ModelInventory,
    stream: &'a Stream,
    staging: Vec<u8>,
    cancel: CancelCheck<'a>,
    telemetry: &'a mut VideoVaeTelemetry,
}

impl Loader<'_> {
    /// `LoadNamed`.
    fn load(&mut self, name: &str, shape: &[u64]) -> Result<DeviceBuffer<f32>> {
        let descriptor = require_tensor(self.inventory, name, shape)?;
        let buffer =
            load_tensor(self.inventory, descriptor, self.stream, &mut self.staging, self.cancel)?;
        self.telemetry.weight_bytes += descriptor.payload_bytes;
        self.telemetry.cumulative_allocation_bytes += descriptor.payload_bytes;
        Ok(buffer)
    }

    /// `LoadWeights`.
    fn load_weights(&mut self) -> Result<Weights> {
        let begin = Instant::now();
        let latents = LATENT_CHANNELS as u64;
        let hidden = u64::from(HIDDEN);
        let post_weight = self.load("post_quant_conv.weight", &[latents, latents, 1, 1, 1])?;
        let post_bias = self.load("post_quant_conv.bias", &[latents])?;
        let embed_weight = self.load("decoder.x_embedder.weight", &[hidden, latents])?;
        let embed_bias = self.load("decoder.x_embedder.bias", &[hidden])?;
        let registers = self.load("decoder.register_tokens", &[1, u64::from(REGISTERS), hidden])?;
        let attention = u64::from(ATTENTION_WIDTH);
        let feed_forward = u64::from(FEED_FORWARD);
        let mut blocks = Vec::with_capacity(BLOCKS);
        for block in 0..BLOCKS {
            if self.cancel.is_cancelled() {
                return Err(Error::runtime("MiniMax H3 VisualVAE load cancelled"));
            }
            let prefix = format!("decoder.transformer_blocks.{block}.");
            blocks.push(BlockWeights {
                norm1: self.load(&format!("{prefix}norm1.weight"), &[hidden])?,
                qkv_weight: self
                    .load(&format!("{prefix}attn.to_qkv.weight"), &[attention * 3, hidden])?,
                qkv_bias: self.load(&format!("{prefix}attn.to_qkv.bias"), &[attention * 3])?,
                output_weight: self
                    .load(&format!("{prefix}attn.to_out.weight"), &[hidden, attention])?,
                output_bias: self.load(&format!("{prefix}attn.to_out.bias"), &[hidden])?,
                scale1: self.load(&format!("{prefix}scale1"), &[hidden])?,
                norm2: self.load(&format!("{prefix}norm2.weight"), &[hidden])?,
                fc1_weight: self
                    .load(&format!("{prefix}ff.w1.weight"), &[feed_forward * 2, hidden])?,
                fc1_bias: self.load(&format!("{prefix}ff.w1.bias"), &[feed_forward * 2])?,
                fc2_weight: self.load(&format!("{prefix}ff.w2.weight"), &[hidden, feed_forward])?,
                fc2_bias: self.load(&format!("{prefix}ff.w2.bias"), &[hidden])?,
                scale2: self.load(&format!("{prefix}scale2"), &[hidden])?,
            });
        }
        let output_patch = u64::from(OUTPUT_PATCH);
        let weights = Weights {
            post_weight,
            post_bias,
            embed_weight,
            embed_bias,
            registers,
            blocks,
            final_norm_weight: self.load("decoder.norm_out.weight", &[hidden])?,
            final_norm_bias: self.load("decoder.norm_out.bias", &[hidden])?,
            output_weight: self.load("decoder.proj_out.weight", &[output_patch, hidden])?,
            output_bias: self.load("decoder.proj_out.bias", &[output_patch])?,
        };
        self.telemetry.load_ms = milliseconds(begin);
        Ok(weights)
    }
}

/// `AllocateRuntime`: the tile workspace, the latent normalization and the
/// tile's RoPE tables, with the persistent, scratch and peak bytes.
fn allocate_runtime(
    stream: &Stream,
    geometry: &GenerationGeometry,
    plan: &VideoVaePlan,
    mean: &[f32; LATENTS],
    deviation: &[f32; LATENTS],
    telemetry: &mut VideoVaeTelemetry,
) -> Result<Workspace> {
    let latent_elements = LATENTS
        * geometry.temporal.video_latent_frames as usize
        * geometry.latent_height as usize
        * geometry.latent_width as usize;
    let patches = plan.patches as usize;
    let sequence = plan.sequence as usize;
    let hidden = HIDDEN as usize;
    let attention = ATTENTION_WIDTH as usize;
    let alloc = |len: usize| {
        stream
            .alloc_persistent::<f32>(len)
            .map_err(|error| hip_error("hipMalloc MiniMax H3 VisualVAE", error))
    };
    let mut workspace = Workspace {
        latent_mean: alloc(mean.len())?,
        latent_std: alloc(deviation.len())?,
        normalized_latent: alloc(latent_elements)?,
        latent_rows: alloc(patches * LATENTS)?,
        post: alloc(patches * LATENTS)?,
        patch_hidden: alloc(patches * hidden)?,
        hidden: alloc(sequence * hidden)?,
        norm: alloc(sequence * hidden)?,
        qkv: alloc(sequence * attention * 3)?,
        query: alloc(sequence * attention)?,
        key: alloc(sequence * attention)?,
        value: alloc(sequence * attention)?,
        attention_scores: alloc(HEADS as usize * sequence * sequence)?,
        attention_heads: alloc(sequence * attention)?,
        branch: alloc(sequence * hidden)?,
        fc1: alloc(sequence * FEED_FORWARD as usize * 2)?,
        activated: alloc(sequence * FEED_FORWARD as usize)?,
        rope_cos: alloc(sequence * ROPE_HALF as usize)?,
        rope_sin: alloc(sequence * ROPE_HALF as usize)?,
        projected: alloc(sequence * OUTPUT_PATCH as usize)?,
        local_frames_device: stream
            .alloc_persistent::<i32>(CHUNK_FRAMES as usize)
            .map_err(|error| hip_error("hipMalloc MiniMax H3 VisualVAE", error))?,
        tile_rgb: alloc(
            CHUNK_FRAMES as usize * plan.y_axis.length as usize * plan.x_axis.length as usize * 3,
        )?,
    };
    stream
        .upload(mean, workspace.latent_mean.as_mut_slice())
        .map_err(|error| hip_error("copy H3 VisualVAE latent mean", error))?;
    stream
        .upload(deviation, workspace.latent_std.as_mut_slice())
        .map_err(|error| hip_error("copy H3 VisualVAE latent deviation", error))?;
    launched(
        "generate H3 VisualVAE RoPE",
        k::video_vae_rope(
            stream,
            workspace.rope_cos.as_mut_slice(),
            workspace.rope_sin.as_mut_slice(),
            plan.patches,
            plan.sequence,
            CHUNK_LATENTS as u32,
            plan.tile_latent_height,
            plan.tile_latent_width,
        ),
    )?;
    stream.synchronize().map_err(|error| hip_error("synchronize H3 VisualVAE setup", error))?;
    let w = &workspace;
    let runtime = [
        bytes(&w.latent_mean),
        bytes(&w.latent_std),
        bytes(&w.normalized_latent),
        bytes(&w.latent_rows),
        bytes(&w.post),
        bytes(&w.patch_hidden),
        bytes(&w.hidden),
        bytes(&w.norm),
        bytes(&w.qkv),
        bytes(&w.query),
        bytes(&w.key),
        bytes(&w.value),
        bytes(&w.attention_scores),
        bytes(&w.attention_heads),
        bytes(&w.branch),
        bytes(&w.fc1),
        bytes(&w.activated),
        bytes(&w.rope_cos),
        bytes(&w.rope_sin),
        bytes(&w.projected),
    ];
    let runtime_bytes: u64 =
        runtime.iter().sum::<u64>() + bytes(&w.local_frames_device) + bytes(&w.tile_rgb);
    let resident = bytes(&w.latent_mean) + bytes(&w.latent_std) + bytes(&w.normalized_latent);
    telemetry.persistent_bytes = telemetry.weight_bytes + resident;
    telemetry.scratch_bytes = runtime_bytes - resident;
    telemetry.peak_live_bytes = telemetry.persistent_bytes + telemetry.scratch_bytes;
    telemetry.cumulative_allocation_bytes += runtime_bytes;
    telemetry.scratch_address = w.qkv.as_slice().address();
    Ok(workspace)
}

impl Decoder {
    /// `VideoVaeDecoder::Create`.
    pub(super) fn create(
        inventory: &ModelInventory,
        options: &VideoVaeOptions,
        cancel: CancelCheck<'_>,
        telemetry: &mut VideoVaeTelemetry,
    ) -> Result<Self> {
        let faults_before = ProcessFaults::now();
        if cancel.is_cancelled() {
            return Err(Error::runtime("MiniMax H3 VisualVAE creation cancelled"));
        }
        let plan = resolve_video_vae_plan(&options.geometry)?;
        validate_target()?;
        let resources = |error| hip_error("create MiniMax H3 VisualVAE resources", error);
        let stream = Stream::new().map_err(resources)?;
        let gemm =
            F32Gemm { blas: RocBlas::new(&stream).map_err(resources)?, pinned_unavailable: false };
        let attention_gemm = AttentionGemm { blas: RocBlas::new(&stream).map_err(resources)? };
        let mut base_telemetry = VideoVaeTelemetry::default();
        let (mean, deviation) = read_latent_normalization(inventory)?;
        let weights = Loader {
            inventory,
            stream: &stream,
            staging: vec![0u8; WEIGHT_STAGING_BYTES],
            cancel,
            telemetry: &mut base_telemetry,
        }
        .load_weights()?;
        let workspace = allocate_runtime(
            &stream,
            &options.geometry,
            &plan,
            &mean,
            &deviation,
            &mut base_telemetry,
        )?;
        let faults_after = ProcessFaults::now();
        base_telemetry.minor_page_faults =
            faults_after.minor_page_faults.wrapping_sub(faults_before.minor_page_faults);
        base_telemetry.major_page_faults =
            faults_after.major_page_faults.wrapping_sub(faults_before.major_page_faults);
        base_telemetry.swap_bytes = faults_after.swap_bytes;
        *telemetry = base_telemetry.clone();
        Ok(Self {
            geometry: options.geometry,
            output_frame_count: plan.output_frames,
            chunks: plan.chunks,
            tile_size: plan.tile_pixels,
            y_axis: plan.y_axis,
            x_axis: plan.x_axis,
            tile_latent_height: plan.tile_latent_height,
            tile_latent_width: plan.tile_latent_width,
            patches: plan.patches,
            sequence: plan.sequence,
            gemm,
            attention_gemm,
            weights,
            workspace,
            stream,
            base_telemetry,
        })
    }

    pub(super) fn geometry(&self) -> &GenerationGeometry {
        &self.geometry
    }

    pub(super) fn output_frames(&self) -> i32 {
        self.output_frame_count
    }

    pub(super) fn tile_pixels(&self) -> i32 {
        self.tile_size
    }

    /// `Linear`: [`Self::matmul`] and the bias.
    #[allow(clippy::too_many_arguments)]
    fn linear(
        stream: &Stream,
        gemm: &mut F32Gemm,
        input: DeviceSlice<'_, f32>,
        weight: &DeviceBuffer<f32>,
        bias: &DeviceBuffer<f32>,
        mut output: DeviceSliceMut<'_, f32>,
        rows: usize,
        input_width: usize,
        output_width: usize,
    ) -> Result<()> {
        Self::matmul(
            stream,
            gemm,
            input,
            weight,
            output.reborrow(),
            rows,
            input_width,
            output_width,
        )?;
        launched(
            "H3 VisualVAE linear bias",
            k::video_vae_add_bias(
                stream,
                output,
                bias.as_slice(),
                rows as u32,
                output_width as u32,
            ),
        )
    }

    /// `Matmul`: `output[rows][output_width] = input · weightᵀ`.
    #[allow(clippy::too_many_arguments)]
    fn matmul(
        stream: &Stream,
        gemm: &mut F32Gemm,
        input: DeviceSlice<'_, f32>,
        weight: &DeviceBuffer<f32>,
        output: DeviceSliceMut<'_, f32>,
        rows: usize,
        input_width: usize,
        output_width: usize,
    ) -> Result<()> {
        gemm.run(stream, weight.as_slice(), input, output, rows, output_width, input_width)
    }

    /// `RunTile`: one spatial tile of one chunk, its `local_frames` in
    /// `[frame][y][x][3]` order.
    fn run_tile(
        &mut self,
        chunk: i32,
        tile_y: usize,
        tile_x: usize,
        local_frames: &[i32],
        cancel: CancelCheck<'_>,
    ) -> Result<Vec<f32>> {
        if cancel.is_cancelled() {
            return Err(Error::runtime("MiniMax H3 VisualVAE cancelled before tile"));
        }
        let begin = Instant::now();
        let stream = &self.stream;
        let gemm = &mut self.gemm;
        let attention_gemm = &self.attention_gemm;
        let weights = &self.weights;
        let s = &mut self.workspace;
        let patches = self.patches as usize;
        let sequence = self.sequence as usize;
        let sequence_u32 = self.sequence;
        let hidden = HIDDEN as usize;
        let latents = LATENTS;
        let geometry = &self.geometry;
        launched(
            "prepare H3 VisualVAE tile",
            k::video_vae_prepare_tile(
                stream,
                s.normalized_latent.as_slice(),
                s.latent_mean.as_slice(),
                s.latent_std.as_slice(),
                s.latent_rows.as_mut_slice(),
                geometry.temporal.video_latent_frames as u32,
                geometry.latent_height as u32,
                geometry.latent_width as u32,
                (chunk * CHUNK_STRIDE) as u32,
                (self.y_axis.starts[tile_y] / SPATIAL_RATIO) as u32,
                (self.x_axis.starts[tile_x] / SPATIAL_RATIO) as u32,
                CHUNK_LATENTS as u32,
                self.tile_latent_height,
                self.tile_latent_width,
                LATENT_CHANNELS as u32,
            ),
        )?;
        Self::linear(
            stream,
            gemm,
            s.latent_rows.as_slice(),
            &weights.post_weight,
            &weights.post_bias,
            s.post.as_mut_slice(),
            patches,
            latents,
            latents,
        )?;
        Self::linear(
            stream,
            gemm,
            s.post.as_slice(),
            &weights.embed_weight,
            &weights.embed_bias,
            s.patch_hidden.as_mut_slice(),
            patches,
            latents,
            hidden,
        )?;
        stream
            .copy(s.patch_hidden.as_slice(), s.hidden.slice_mut(0..patches * hidden))
            .map_err(|error| hip_error("pack H3 VisualVAE patch tokens", error))?;
        let registers: Range<usize> = patches * hidden..(patches + REGISTERS as usize) * hidden;
        stream
            .copy(weights.registers.as_slice(), s.hidden.slice_mut(registers))
            .map_err(|error| hip_error("pack H3 VisualVAE register tokens", error))?;
        let suffix =
            (patches + REGISTERS as usize) * hidden..(patches + REGISTERS as usize + 1) * hidden;
        stream
            .fill_bytes(s.hidden.slice_mut(suffix), 0)
            .map_err(|error| hip_error("pack H3 VisualVAE suffix token", error))?;
        let scale = 1.0f32 / (HEAD_DIMENSION as f32).sqrt();
        for (block, weight) in weights.blocks.iter().enumerate() {
            if cancel.is_cancelled() {
                return Err(Error::runtime(format!(
                    "MiniMax H3 VisualVAE cancelled before block {block}"
                )));
            }
            // Gufo checks these launches with the softmax.
            let softmax = "H3 VisualVAE attention softmax";
            launched(
                softmax,
                k::video_vae_rms_norm(
                    stream,
                    s.hidden.as_slice(),
                    weight.norm1.as_slice(),
                    s.norm.as_mut_slice(),
                    sequence_u32,
                    HIDDEN,
                    NORM_EPSILON,
                ),
            )?;
            Self::matmul(
                stream,
                gemm,
                s.norm.as_slice(),
                &weight.qkv_weight,
                s.qkv.as_mut_slice(),
                sequence,
                hidden,
                ATTENTION_WIDTH as usize * 3,
            )?;
            launched(
                softmax,
                k::video_vae_qkv_rope(
                    stream,
                    s.qkv.as_slice(),
                    weight.qkv_bias.as_slice(),
                    s.rope_cos.as_slice(),
                    s.rope_sin.as_slice(),
                    s.query.as_mut_slice(),
                    s.key.as_mut_slice(),
                    s.value.as_mut_slice(),
                    sequence_u32,
                    HEADS,
                    HEAD_DIMENSION,
                    ROPE_HALF,
                    NORM_EPSILON,
                ),
            )?;
            attention_gemm.scores(
                stream,
                s.query.as_slice(),
                s.key.as_slice(),
                s.attention_scores.as_mut_slice(),
                sequence,
                scale,
            )?;
            launched(
                softmax,
                k::video_vae_softmax_scores_in_place(
                    stream,
                    s.attention_scores.as_mut_slice(),
                    sequence_u32,
                    HEADS,
                ),
            )?;
            attention_gemm.values(
                stream,
                s.value.as_slice(),
                s.attention_scores.as_slice(),
                s.attention_heads.as_mut_slice(),
                sequence,
            )?;
            Self::matmul(
                stream,
                gemm,
                s.attention_heads.as_slice(),
                &weight.output_weight,
                s.branch.as_mut_slice(),
                sequence,
                ATTENTION_WIDTH as usize,
                hidden,
            )?;
            let residual = "H3 VisualVAE attention residual/norm";
            launched(
                residual,
                k::video_vae_scale_add(
                    stream,
                    s.hidden.as_mut_slice(),
                    s.branch.as_slice(),
                    weight.output_bias.as_slice(),
                    weight.scale1.as_slice(),
                    sequence_u32,
                    HIDDEN,
                ),
            )?;
            launched(
                residual,
                k::video_vae_rms_norm(
                    stream,
                    s.hidden.as_slice(),
                    weight.norm2.as_slice(),
                    s.norm.as_mut_slice(),
                    sequence_u32,
                    HIDDEN,
                    NORM_EPSILON,
                ),
            )?;
            Self::matmul(
                stream,
                gemm,
                s.norm.as_slice(),
                &weight.fc1_weight,
                s.fc1.as_mut_slice(),
                sequence,
                hidden,
                FEED_FORWARD as usize * 2,
            )?;
            launched(
                "H3 VisualVAE SwiGLU",
                k::video_vae_swiglu(
                    stream,
                    s.fc1.as_slice(),
                    weight.fc1_bias.as_slice(),
                    s.activated.as_mut_slice(),
                    sequence_u32,
                    FEED_FORWARD,
                ),
            )?;
            Self::matmul(
                stream,
                gemm,
                s.activated.as_slice(),
                &weight.fc2_weight,
                s.branch.as_mut_slice(),
                sequence,
                FEED_FORWARD as usize,
                hidden,
            )?;
            launched(
                "H3 VisualVAE MLP residual",
                k::video_vae_scale_add(
                    stream,
                    s.hidden.as_mut_slice(),
                    s.branch.as_slice(),
                    weight.fc2_bias.as_slice(),
                    weight.scale2.as_slice(),
                    sequence_u32,
                    HIDDEN,
                ),
            )?;
            stream
                .synchronize()
                .map_err(|error| hip_error("synchronize H3 VisualVAE block", error))?;
            self.base_telemetry.dispatches += 9;
        }
        launched(
            "H3 VisualVAE output norm",
            k::video_vae_layer_norm(
                stream,
                s.hidden.as_slice(),
                weights.final_norm_weight.as_slice(),
                weights.final_norm_bias.as_slice(),
                s.norm.as_mut_slice(),
                sequence_u32,
                HIDDEN,
                NORM_EPSILON,
            ),
        )?;
        Self::linear(
            stream,
            gemm,
            s.norm.as_slice(),
            &weights.output_weight,
            &weights.output_bias,
            s.projected.as_mut_slice(),
            sequence,
            hidden,
            OUTPUT_PATCH as usize,
        )?;
        stream
            .upload(local_frames, s.local_frames_device.slice_mut(0..local_frames.len()))
            .map_err(|error| hip_error("copy H3 VisualVAE selected frames", error))?;
        launched(
            "unpack H3 VisualVAE RGB",
            k::video_vae_unpack_rgb(
                stream,
                s.projected.as_slice(),
                s.local_frames_device.slice(0..local_frames.len()),
                s.tile_rgb.as_mut_slice(),
                local_frames.len() as u32,
                self.tile_latent_height,
                self.tile_latent_width,
                CHUNK_FRAMES as u32,
                CHUNK_LATENTS as usize,
            ),
        )?;
        let tile_elements =
            local_frames.len() * self.y_axis.length as usize * self.x_axis.length as usize * 3;
        let mut output = vec![0.0f32; tile_elements];
        stream
            .download(s.tile_rgb.slice(0..tile_elements), &mut output)
            .map_err(|error| hip_error("read H3 VisualVAE RGB tile", error))?;
        self.base_telemetry.dispatches += 10;
        self.base_telemetry.tile_ms.push(milliseconds(begin));
        Ok(output)
    }

    /// `RunChunk`: every spatial tile of `chunk`, then their stitch.
    fn run_chunk(
        &mut self,
        chunk: i32,
        local_frames: &[i32],
        cancel: CancelCheck<'_>,
        progress: VideoVaeProgress<'_>,
        completed_tiles: &mut i32,
        total_tiles: i32,
    ) -> Result<ChunkPixels> {
        if local_frames.is_empty()
            || local_frames.iter().any(|&frame| !(0..CHUNK_FRAMES).contains(&frame))
        {
            return Err(Error::invalid("invalid MiniMax H3 VisualVAE local frame selection"));
        }
        let y_count = self.y_axis.starts.len();
        let x_count = self.x_axis.starts.len();
        let mut tiles = Vec::with_capacity(y_count * x_count);
        for tile_y in 0..y_count {
            for tile_x in 0..x_count {
                tiles.push(self.run_tile(chunk, tile_y, tile_x, local_frames, cancel)?);
                *completed_tiles += 1;
                progress(*completed_tiles, total_tiles);
            }
        }
        let rgb = stitch_video_vae_tiles(&self.y_axis, &self.x_axis, local_frames.len(), &tiles)?;
        Ok(ChunkPixels { local_frames: local_frames.to_vec(), rgb })
    }

    /// `VideoVaeDecoder::DecodeSelected` (and `Decode` with every frame).
    pub(super) fn decode_selected(
        &mut self,
        normalized_latent: &[f32],
        frame_indices: &[i32],
        cancel: CancelCheck<'_>,
        progress: VideoVaeProgress<'_>,
        telemetry: &mut VideoVaeTelemetry,
    ) -> Result<VideoFrames> {
        let faults_before = ProcessFaults::now();
        if cancel.is_cancelled() {
            return Err(Error::runtime("MiniMax H3 VisualVAE cancelled before decode"));
        }
        let (Some(&first), Some(&last)) = (frame_indices.first(), frame_indices.last()) else {
            return Err(Error::invalid("invalid MiniMax H3 VisualVAE decode arguments"));
        };
        if normalized_latent.len() != self.workspace.normalized_latent.len()
            || first < 0
            || last >= self.output_frame_count
            || frame_indices.windows(2).any(|pair| pair[0] >= pair[1])
        {
            return Err(Error::invalid("invalid MiniMax H3 VisualVAE decode arguments"));
        }
        self.stream
            .upload(normalized_latent, self.workspace.normalized_latent.as_mut_slice())
            .map_err(|error| hip_error("copy H3 VisualVAE normalized latent", error))?;
        let begin = Instant::now();
        let frame_plan = VideoVaePlan {
            chunks: self.chunks,
            output_frames: self.output_frame_count,
            ..VideoVaePlan::default()
        };
        let mut recipes: Vec<VideoVaeFrameRecipe> = Vec::with_capacity(frame_indices.len());
        let mut requested: BTreeMap<i32, [bool; CHUNK_FRAMES as usize]> = BTreeMap::new();
        for &frame in frame_indices {
            let recipe = resolve_video_vae_frame_recipe(&frame_plan, frame)?;
            for source in &recipe.sources[..recipe.source_count as usize] {
                requested.entry(source.chunk).or_insert([false; CHUNK_FRAMES as usize])
                    [source.local_frame as usize] = true;
            }
            recipes.push(recipe);
        }
        let spatial_tiles = (self.y_axis.starts.len() * self.x_axis.starts.len()) as i32;
        let total_tiles = requested.len() as i32 * spatial_tiles;
        let mut completed_tiles = 0;
        let mut decoded: BTreeMap<i32, ChunkPixels> = BTreeMap::new();
        for (&chunk, mask) in &requested {
            let local_frames: Vec<i32> =
                (0..CHUNK_FRAMES).filter(|&frame| mask[frame as usize]).collect();
            let pixels = self.run_chunk(
                chunk,
                &local_frames,
                cancel,
                &mut *progress,
                &mut completed_tiles,
                total_tiles,
            )?;
            decoded.insert(chunk, pixels);
        }
        let frame_elements = self.geometry.height as usize * self.geometry.width as usize * 3;
        let mut rgb = vec![0.0f32; frame_indices.len() * frame_elements];
        for (recipe, destination) in recipes.iter().zip(rgb.chunks_exact_mut(frame_elements)) {
            for (source_index, source) in
                recipe.sources[..recipe.source_count as usize].iter().enumerate()
            {
                let missing = || Error::runtime("MiniMax H3 VisualVAE selected frame is missing");
                let chunk = decoded.get(&source.chunk).ok_or_else(missing)?;
                let local_index = chunk
                    .local_frames
                    .iter()
                    .position(|&frame| frame == source.local_frame)
                    .ok_or_else(missing)?;
                let pixels =
                    &chunk.rgb[local_index * frame_elements..(local_index + 1) * frame_elements];
                if source_index == 0 && source.weight == 1.0 {
                    destination.copy_from_slice(pixels);
                } else {
                    for (value, &pixel) in destination.iter_mut().zip(pixels) {
                        *value += pixel * source.weight;
                    }
                }
            }
        }
        if let Some(index) = rgb.iter().position(|value| !value.is_finite()) {
            self.base_telemetry.first_non_finite = format!("video_rgb[{index}]");
            return Err(Error::runtime("MiniMax H3 VisualVAE produced non-finite RGB"));
        }
        self.base_telemetry.decode_ms = milliseconds(begin);
        let faults_after = ProcessFaults::now();
        self.base_telemetry.minor_page_faults = self.base_telemetry.minor_page_faults.wrapping_add(
            faults_after.minor_page_faults.wrapping_sub(faults_before.minor_page_faults),
        );
        self.base_telemetry.major_page_faults = self.base_telemetry.major_page_faults.wrapping_add(
            faults_after.major_page_faults.wrapping_sub(faults_before.major_page_faults),
        );
        self.base_telemetry.swap_bytes =
            self.base_telemetry.swap_bytes.max(faults_after.swap_bytes);
        *telemetry = self.base_telemetry.clone();
        Ok(VideoFrames {
            height: self.geometry.height,
            width: self.geometry.width,
            frame_indices: frame_indices.to_vec(),
            rgb,
        })
    }
}
