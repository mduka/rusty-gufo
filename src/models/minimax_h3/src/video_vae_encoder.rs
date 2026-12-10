//! The VisualVAE encoder of keyframes (`EncodeKeyframeLatent`): the
//! released encoder geometry, its tile plan and stitching, F32 rocBLAS GEMMs
//! and the stage trace.
//!
//! Upstream: Gufo v0.40.0's `src/models/minimax_h3/video_vae_encoder.cpp`,
//! `video_vae_encoder.hpp` and `video_vae_encoder.hip` from line 135 on (host
//! code); its kernels (`video_vae_encoder_ops.hip.hpp` and the first 134
//! lines of `video_vae_encoder.hip`, through
//! `kernels/adapters_vae_encoder.hip`) are the kernel crate's.
//!
//! Owner: WP5 (VAEs and conditioning); S1 adds the shared types and
//! signatures.

use std::fs::File;
use std::os::unix::fs::FileExt;
use std::time::Instant;

use gufo_hip::blas::{GemmProblem, Op, RocBlas, RocblasAlgo};
use gufo_hip::{DeviceBuffer, DeviceSlice, DeviceSliceMut, HipError, LaunchError, Stream};
use gufo_minimax_h3_kernels as kernels;

use crate::runtime::{CancelCheck, DType, Error, ModelInventory, Result};
use crate::video_vae::{VideoVaeProgress, VideoVaeTelemetry};

// The released encoder, as `FL2VA/video_vae/source/config.json` states it
// (ch 128, ch_mult [1,2,2,4,4,8], space_down [2,2,2,2,1,1], time_down
// [1,2,2,1,1,1], double_z).
pub const INPUT_CHANNELS: i32 = 3;
pub const LEVELS: usize = 6;
pub const RESIDUAL_BLOCKS: i32 = 2;
pub const LEVEL_CHANNELS: [i32; LEVELS] = [128, 256, 256, 512, 512, 1024];
pub const SPATIAL_DOWNSAMPLE: [i32; LEVELS] = [2, 2, 2, 2, 1, 1];
/// `conv_out` emits 2 · z channels (double_z): 0..23 the posterior mean,
/// 24..47 the log variance; `quant_conv` is 48 → 48, 1x1.
pub const MOMENT_CHANNELS: i32 = 48;
pub const SPATIAL_RATIO: i32 = 16;
/// GroupNorm with 32 groups, epsilon 1e-6, statistics per plane.
pub const GROUP_NORM_GROUPS: i32 = 32;
pub const GROUP_NORM_EPSILON: f32 = 1.0e-6;
/// The tiled encode (`vae_tile_size`, `vae_tile_overlap_min`): part of the
/// numerical contract.
pub const TILE_PIXELS: i32 = 256;
pub const TILE_OVERLAP_MINIMUM: i32 = 64;
/// 16 (spatial ratio) · 2 (latent patch).
pub const CANVAS_MULTIPLE: i32 = 32;

/// `VideoVaeEncoderTileAxis`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct VideoVaeEncoderTileAxis {
    /// The canvas extent along the axis, in pixels.
    pub extent: i32,
    /// The tile length in pixels.
    pub length: i32,
    /// Pixel offsets, ascending, the first 0.
    pub starts: Vec<i32>,
    /// Pixels shared with the previous tile; one fewer than tiles.
    pub overlaps: Vec<i32>,
}

/// `VideoVaeEncoderTilePlan`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct VideoVaeEncoderTilePlan {
    pub height: i32,
    pub width: i32,
    /// Rows.
    pub vertical: VideoVaeEncoderTileAxis,
    /// Columns.
    pub horizontal: VideoVaeEncoderTileAxis,
    pub tile_pixels: i32,
    pub tile_latent_height: i32,
    pub tile_latent_width: i32,
    pub latent_height: i32,
    pub latent_width: i32,
    pub tiles: i32,
}

/// `ResolveVideoVaeEncoderTileAxis` (`klvae.py`'s `split_tiles`).
pub fn resolve_tile_axis(extent: i32) -> Result<VideoVaeEncoderTileAxis> {
    if extent < SPATIAL_RATIO || extent % SPATIAL_RATIO != 0 {
        return Err(Error::invalid(
            "MiniMax H3 VisualVAE encoder tile extent must be a multiple of 16",
        ));
    }
    if extent <= TILE_PIXELS {
        // klvae.py:split_tiles keeps the short axis intact: one tile of
        // `extent`.
        return Ok(VideoVaeEncoderTileAxis {
            extent,
            length: extent,
            starts: vec![0],
            overlaps: Vec::new(),
        });
    }
    let mut count = (extent + TILE_PIXELS - 1) / TILE_PIXELS;
    while TILE_PIXELS * count - TILE_OVERLAP_MINIMUM * (count - 1) < extent {
        count += 1;
    }
    let mut starts = vec![0; count as usize];
    let mut overlaps = vec![TILE_OVERLAP_MINIMUM; (count - 1) as usize];
    let remaining = TILE_PIXELS * count - TILE_OVERLAP_MINIMUM * (count - 1) - extent;
    for unit in 0..remaining / SPATIAL_RATIO {
        overlaps[(unit % (count - 1)) as usize] += SPATIAL_RATIO;
    }
    for index in 1..count as usize {
        starts[index] = starts[index - 1] + TILE_PIXELS - overlaps[index - 1];
    }
    Ok(VideoVaeEncoderTileAxis { extent, length: TILE_PIXELS, starts, overlaps })
}

/// `ResolveVideoVaeEncoderTilePlan`.
pub fn resolve_tile_plan(height: i32, width: i32) -> Result<VideoVaeEncoderTilePlan> {
    if height < CANVAS_MULTIPLE
        || width < CANVAS_MULTIPLE
        || height % CANVAS_MULTIPLE != 0
        || width % CANVAS_MULTIPLE != 0
    {
        return Err(Error::invalid(
            "MiniMax H3 VisualVAE encoder keyframe must be a multiple of 32 pixels on both axes",
        ));
    }
    let vertical = resolve_tile_axis(height)?;
    let horizontal = resolve_tile_axis(width)?;
    let tiles = vertical.starts.len() * horizontal.starts.len();
    let tiles = i32::try_from(tiles)
        .map_err(|_| Error::invalid("MiniMax H3 VisualVAE encoder tile grid is too large"))?;
    // Every boundary is latent aligned, so the tiles cover the canvas exactly.
    let covered_vertical = vertical.starts[vertical.starts.len() - 1] + vertical.length;
    let covered_horizontal = horizontal.starts[horizontal.starts.len() - 1] + horizontal.length;
    if covered_vertical != height || covered_horizontal != width {
        return Err(Error::invalid(
            "MiniMax H3 VisualVAE encoder tiling does not cover the keyframe",
        ));
    }
    Ok(VideoVaeEncoderTilePlan {
        height,
        width,
        tile_pixels: vertical.length,
        tile_latent_height: vertical.length / SPATIAL_RATIO,
        tile_latent_width: horizontal.length / SPATIAL_RATIO,
        latent_height: height / SPATIAL_RATIO,
        latent_width: width / SPATIAL_RATIO,
        tiles,
        vertical,
        horizontal,
    })
}

/// `StitchVideoVaeEncoderTiles`: the f32 linear cross-fade of the tiles'
/// 48-channel moments (rows before columns, then each tile but the last
/// trimmed by its overlap). `tile_moments` is row-major over the plan.
pub fn stitch_tiles(plan: &VideoVaeEncoderTilePlan, tile_moments: &[Vec<f32>]) -> Result<Vec<f32>> {
    let rows = plan.vertical.starts.len();
    let columns = plan.horizontal.starts.len();
    if rows < 1
        || columns < 1
        || plan.tiles < 0
        || plan.tiles as usize != rows * columns
        || tile_moments.len() != plan.tiles as usize
        || plan.tile_latent_height < 1
        || plan.tile_latent_width < 1
    {
        return Err(Error::invalid("invalid MiniMax H3 VisualVAE encoder stitch request"));
    }
    let tile_height = plan.tile_latent_height as usize;
    let tile_width = plan.tile_latent_width as usize;
    let tile_elements = MOMENT_CHANNELS as usize * tile_height * tile_width;
    if tile_moments.iter().any(|tile| tile.len() != tile_elements) {
        return Err(Error::invalid("MiniMax H3 VisualVAE encoder tile payload differs"));
    }
    let latent_height = plan.latent_height as usize;
    let latent_width = plan.latent_width as usize;
    let ratio = SPATIAL_RATIO as usize;
    let mut moments = vec![0.0f32; MOMENT_CHANNELS as usize * latent_height * latent_width];
    // klvae.py:tiled_encode reads the untrimmed neighbours: rows blend first,
    // then columns, then each tile keeps everything except its own trailing
    // overlap. Weights are the linear ramp 1 - pos/n and pos/n in float32.
    for row in 0..rows {
        let overlap_up =
            if row == 0 { 0 } else { plan.vertical.overlaps[row - 1] as usize / ratio };
        let keep_height = tile_height
            - if row + 1 < rows { plan.vertical.overlaps[row] as usize / ratio } else { 0 };
        for column in 0..columns {
            let overlap_left =
                if column == 0 { 0 } else { plan.horizontal.overlaps[column - 1] as usize / ratio };
            let keep_width = tile_width
                - if column + 1 < columns {
                    plan.horizontal.overlaps[column] as usize / ratio
                } else {
                    0
                };
            let current = &tile_moments[row * columns + column];
            let above = (row > 0).then(|| &tile_moments[(row - 1) * columns + column]);
            let left = (column > 0).then(|| &tile_moments[row * columns + column - 1]);
            let origin_y = plan.vertical.starts[row] as usize / ratio;
            let origin_x = plan.horizontal.starts[column] as usize / ratio;
            for channel in 0..MOMENT_CHANNELS as usize {
                let plane = channel * tile_height * tile_width;
                for y in 0..keep_height {
                    for x in 0..keep_width {
                        let local = plane + y * tile_width + x;
                        let mut value = current[local];
                        if let Some(above) = above
                            && y < overlap_up
                        {
                            let source = plane + (tile_height - overlap_up + y) * tile_width + x;
                            let weight = y as f32 / overlap_up as f32;
                            value = above[source] * (1.0 - weight) + value * weight;
                        }
                        if let Some(left) = left
                            && x < overlap_left
                        {
                            let source = plane + y * tile_width + (tile_width - overlap_left + x);
                            let weight = x as f32 / overlap_left as f32;
                            value = left[source] * (1.0 - weight) + value * weight;
                        }
                        let destination = channel * latent_height * latent_width
                            + (origin_y + y) * latent_width
                            + (origin_x + x);
                        moments[destination] = value;
                    }
                }
            }
        }
    }
    Ok(moments)
}

/// One encoder activation of the first tile, planar CHW
/// (`VideoVaeEncoderStage`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct VideoVaeEncoderStage {
    /// `conv_in`, `down.0` to `down.5`, `norm_out`, `pre_quant`, `moments`.
    pub name: String,
    pub channels: i32,
    pub height: i32,
    pub width: i32,
    pub values: Vec<f32>,
}

/// `VideoVaeEncoderTrace`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct VideoVaeEncoderTrace {
    pub tile_height: i32,
    pub tile_width: i32,
    pub stages: Vec<VideoVaeEncoderStage>,
}

impl VideoVaeEncoderTrace {
    /// `Find`.
    pub fn find(&self, name: &str) -> Option<&VideoVaeEncoderStage> {
        self.stages.iter().find(|stage| stage.name == name)
    }
}

/// Positions one im2col block and its GEMM cover (`kIm2ColChunk`).
const IM2COL_CHUNK: usize = 4096;

fn launch_error(phase: &str, error: LaunchError) -> Error {
    Error::runtime(format!("MiniMax H3 VisualVAE encoder {phase} launch: {error}"))
}

fn sync_error(phase: &str, error: HipError) -> Error {
    Error::runtime(format!("MiniMax H3 VisualVAE encoder {phase} synchronize: {error}"))
}

fn allocate(stream: &Stream, elements: usize) -> Result<DeviceBuffer<f32>> {
    stream.alloc_persistent::<f32>(elements).map_err(|error| {
        Error::runtime(format!("allocate MiniMax H3 VisualVAE encoder buffer: {error}"))
    })
}

fn cancelled() -> Error {
    Error::runtime("MiniMax H3 VisualVAE encoder cancelled")
}

/// `LoadTensorHost`: an F32 tensor read from its shard.
fn load_tensor_host(inventory: &ModelInventory, name: &str) -> Result<Vec<f32>> {
    let descriptor = inventory.find_tensor(name).ok_or_else(|| {
        Error::runtime(format!("MiniMax H3 VisualVAE encoder tensor is missing: {name}"))
    })?;
    if descriptor.dtype != DType::Float32 {
        return Err(Error::runtime(format!(
            "MiniMax H3 VisualVAE encoder tensor dtype differs: {name}"
        )));
    }
    let bytes = usize::try_from(descriptor.payload_bytes).map_err(|_| {
        Error::runtime(format!("MiniMax H3 VisualVAE encoder tensor too large: {name}"))
    })?;
    let mut raw = vec![0u8; bytes / size_of::<f32>() * size_of::<f32>()];
    let path = inventory.model_root().join(&descriptor.shard);
    let file = File::open(&path).map_err(|error| {
        Error::runtime(format!(
            "cannot open MiniMax H3 VisualVAE encoder shard {}: {error}",
            path.display()
        ))
    })?;
    let mut read = 0;
    while read < raw.len() {
        match file.read_at(&mut raw[read..], descriptor.file_offset + read as u64) {
            Ok(0) | Err(_) => {
                return Err(Error::runtime(format!(
                    "short read loading MiniMax H3 VisualVAE encoder tensor {name}"
                )));
            }
            Ok(count) => read += count,
        }
    }
    Ok(raw.as_chunks::<4>().0.iter().map(|bytes| f32::from_le_bytes(*bytes)).collect())
}

/// `FlattenConvWeight`: `[cout][cin][3][3][3]` row-major to `[cout][cin·9]`,
/// taking temporal tap 2.
fn flatten_conv_weight(source: &[f32], out_channels: usize, in_channels: usize) -> Vec<f32> {
    let mut destination = vec![0.0f32; out_channels * in_channels * 9];
    for oc in 0..out_channels {
        for ic in 0..in_channels {
            let origin = (oc * in_channels + ic) * 27 + 18;
            let row = (oc * in_channels + ic) * 9;
            destination[row..row + 9].copy_from_slice(&source[origin..origin + 9]);
        }
    }
    destination
}

/// `TransposeToPlanar`: position-major to planar.
fn transpose_to_planar(source: &[f32], channels: usize, height: usize, width: usize) -> Vec<f32> {
    let mut destination = vec![0.0f32; source.len()];
    for y in 0..height {
        for x in 0..width {
            let position = y * width + x;
            for c in 0..channels {
                destination[(c * height + y) * width + x] = source[position * channels + c];
            }
        }
    }
    destination
}

/// One flattened convolution (`FlatConv`): row-major weight
/// `[out][columns]` with columns = in·9 for 3x3 (temporal tap 2 preselected)
/// or in for 1x1, plus bias.
struct FlatConv {
    weight: DeviceBuffer<f32>,
    bias: DeviceBuffer<f32>,
    out_channels: u32,
    columns: u32,
}

/// A GroupNorm's affine parameters.
struct Norm {
    weight: DeviceBuffer<f32>,
    bias: DeviceBuffer<f32>,
}

/// `LevelWeights`.
struct LevelWeights {
    /// b0c0 b0c1 b1c0 b1c1.
    convs: Vec<FlatConv>,
    norms: Vec<Norm>,
    /// The 1x1 shortcut of blocks 0 and 1, when their channels change.
    shortcut: [Option<FlatConv>; 2],
    downsample: Option<FlatConv>,
    block_in: [u32; 2],
    block_out: [u32; 2],
}

/// The loader of `Impl::Load`: uploads synchronize, as Gufo's
/// `UploadBuffer` does, and every allocation counts toward `weight_bytes`.
struct Loader<'a> {
    inventory: &'a ModelInventory,
    stream: &'a Stream,
    weight_bytes: u64,
}

impl Loader<'_> {
    fn upload(&mut self, host: &[f32]) -> Result<DeviceBuffer<f32>> {
        let mut buffer = allocate(self.stream, host.len())?;
        if !host.is_empty() {
            self.stream.upload(host, buffer.as_mut_slice()).map_err(|error| {
                Error::runtime(format!("upload MiniMax H3 VisualVAE encoder weight: {error}"))
            })?;
        }
        self.weight_bytes += size_of_val(host) as u64;
        Ok(buffer)
    }

    /// `LoadConv3x3`.
    fn conv3x3(&mut self, base: &str, out_channels: usize, in_channels: usize) -> Result<FlatConv> {
        let source = load_tensor_host(self.inventory, &format!("{base}.weight"))?;
        let bias = load_tensor_host(self.inventory, &format!("{base}.bias"))?;
        if source.len() != out_channels * in_channels * 27 {
            return Err(Error::runtime(format!(
                "MiniMax H3 VisualVAE encoder conv contract: {base}"
            )));
        }
        let flat = flatten_conv_weight(&source, out_channels, in_channels);
        Ok(FlatConv {
            weight: self.upload(&flat)?,
            bias: self.upload(&bias)?,
            out_channels: out_channels as u32,
            columns: in_channels as u32 * 9,
        })
    }

    /// `LoadConv1x1`.
    fn conv1x1(&mut self, base: &str, out_channels: usize, in_channels: usize) -> Result<FlatConv> {
        let source = load_tensor_host(self.inventory, &format!("{base}.weight"))?;
        let bias = load_tensor_host(self.inventory, &format!("{base}.bias"))?;
        if source.len() != out_channels * in_channels {
            return Err(Error::runtime(format!(
                "MiniMax H3 VisualVAE encoder 1x1 contract: {base}"
            )));
        }
        Ok(FlatConv {
            weight: self.upload(&source)?,
            bias: self.upload(&bias)?,
            out_channels: out_channels as u32,
            columns: in_channels as u32,
        })
    }

    /// `LoadNorm`.
    fn norm(&mut self, base: &str, channels: usize) -> Result<Norm> {
        let weight = load_tensor_host(self.inventory, &format!("{base}.weight"))?;
        let bias = load_tensor_host(self.inventory, &format!("{base}.bias"))?;
        if weight.len() != channels || bias.len() != channels {
            return Err(Error::runtime(format!(
                "MiniMax H3 VisualVAE encoder norm contract differs: {base}"
            )));
        }
        Ok(Norm { weight: self.upload(&weight)?, bias: self.upload(&bias)? })
    }
}

/// The working buffers of `Impl`: activations ping-pong between `ping[0]`
/// and `ping[1]` (Gufo's `buffer_a`/`buffer_b` with swapped pointers),
/// `residual` is `buffer_s`.
struct Workspace {
    ping: [DeviceBuffer<f32>; 2],
    residual: DeviceBuffer<f32>,
    columns: DeviceBuffer<f32>,
    input_tile: DeviceBuffer<f32>,
    gn: GroupNormScratch,
}

impl Workspace {
    fn bytes(&self) -> u64 {
        [
            &self.ping[0],
            &self.ping[1],
            &self.residual,
            &self.columns,
            &self.input_tile,
            &self.gn.sums,
            &self.gn.squares,
            &self.gn.means,
            &self.gn.inverses,
        ]
        .iter()
        .map(|buffer| (buffer.len() * size_of::<f32>()) as u64)
        .sum()
    }
}

/// The current activation (`a`, `ping[current]`) and the other buffer
/// (`b`).
fn split(
    ping: &mut [DeviceBuffer<f32>; 2],
    current: usize,
) -> (&mut DeviceBuffer<f32>, &mut DeviceBuffer<f32>) {
    let [first, second] = ping;
    if current == 0 { (first, second) } else { (second, first) }
}

/// The loaded single-frame VisualVAE encoder (`VideoVaeEncoder`), up to the
/// 48-channel `quant_conv` moments; the posterior and normalization are
/// [`crate::conditioning`]'s.
pub struct VideoVaeEncoder {
    // Field order is drop order: buffers before the handle and the stream.
    workspace: Workspace,
    /// 128 x 27.
    conv_in: FlatConv,
    levels: Vec<LevelWeights>,
    norm_out: Norm,
    /// 48 x 9216.
    conv_out: FlatConv,
    /// 48 x 48.
    quant: FlatConv,
    weight_bytes: u64,
    blas: RocBlas,
    stream: Stream,
}

impl VideoVaeEncoder {
    /// `Create`.
    pub fn create(
        inventory: &ModelInventory,
        cancel: CancelCheck<'_>,
        telemetry: &mut VideoVaeTelemetry,
    ) -> Result<Self> {
        let begin = Instant::now();
        if cancel.is_cancelled() {
            return Err(Error::runtime("MiniMax H3 VisualVAE encoder creation cancelled"));
        }
        let stream = Stream::new()
            .map_err(|_| Error::runtime("MiniMax H3 VisualVAE encoder stream creation failed"))?;
        // `rocblas_create_handle` with atomics not allowed; the stream is set
        // before each GEMM.
        let blas = RocBlas::new(&stream)
            .map_err(|_| Error::runtime("MiniMax H3 VisualVAE encoder rocBLAS init failed"))?;
        let mut loader = Loader { inventory, stream: &stream, weight_bytes: 0 };
        let conv_in = loader.conv3x3("encoder.conv_in", 128, 3)?;
        let mut levels = Vec::with_capacity(LEVELS);
        for level in 0..LEVELS {
            let out = LEVEL_CHANNELS[level] as u32;
            let block_in = if level == 0 {
                LEVEL_CHANNELS[0] as u32
            } else {
                LEVEL_CHANNELS[level - 1] as u32
            };
            let block_in = [block_in, out];
            let block_out = [out, out];
            let base = format!("encoder.down.{level}");
            let mut convs = Vec::with_capacity(4);
            let mut norms = Vec::with_capacity(4);
            let mut shortcut = [None, None];
            for block in 0..RESIDUAL_BLOCKS as usize {
                let cin = block_in[block] as usize;
                let cout = block_out[block] as usize;
                let block_base = format!("{base}.block.{block}");
                norms.push(loader.norm(&format!("{block_base}.norm1"), cin)?);
                convs.push(loader.conv3x3(&format!("{block_base}.conv1"), cout, cin)?);
                norms.push(loader.norm(&format!("{block_base}.norm2"), cout)?);
                convs.push(loader.conv3x3(&format!("{block_base}.conv2"), cout, cout)?);
                if cin != cout {
                    shortcut[block] =
                        Some(loader.conv1x1(&format!("{block_base}.nin_shortcut"), cout, cin)?);
                }
            }
            let downsample = if SPATIAL_DOWNSAMPLE[level] > 1 {
                Some(loader.conv3x3(
                    &format!("{base}.downsample.conv"),
                    out as usize,
                    out as usize,
                )?)
            } else {
                None
            };
            levels.push(LevelWeights { convs, norms, shortcut, downsample, block_in, block_out });
        }
        let norm_out = loader.norm("encoder.norm_out", 1024)?;
        let conv_out = loader.conv3x3("encoder.conv_out", MOMENT_CHANNELS as usize, 1024)?;
        let quant =
            loader.conv1x1("quant_conv", MOMENT_CHANNELS as usize, MOMENT_CHANNELS as usize)?;
        let weight_bytes = loader.weight_bytes;

        let max_positions = TILE_PIXELS as usize * TILE_PIXELS as usize;
        let max_activation = max_positions * 128;
        let max_columns = IM2COL_CHUNK * 1024 * 9;
        let gn_chunks = max_positions.div_ceil(32);
        let groups = GROUP_NORM_GROUPS as usize;
        let workspace = Workspace {
            ping: [allocate(&stream, max_activation)?, allocate(&stream, max_activation)?],
            residual: allocate(&stream, max_activation)?,
            columns: allocate(&stream, max_columns)?,
            input_tile: allocate(&stream, max_positions * 3)?,
            gn: GroupNormScratch {
                sums: allocate(&stream, gn_chunks * groups)?,
                squares: allocate(&stream, gn_chunks * groups)?,
                means: allocate(&stream, groups)?,
                inverses: allocate(&stream, groups)?,
            },
        };
        telemetry.load_ms = begin.elapsed().as_secs_f64() * 1000.0;
        telemetry.weight_bytes = weight_bytes;
        telemetry.persistent_bytes = workspace.bytes();
        Ok(Self {
            workspace,
            conv_in,
            levels,
            norm_out,
            conv_out,
            quant,
            weight_bytes,
            blas,
            stream,
        })
    }

    /// `EncodeKeyframeMoments`: `rgb_imagenet` is planar `(3, height,
    /// width)` f32, already mapped from `u8 / 255` to ImageNet's range; the
    /// result is `(48, height / 16, width / 16)`. `trace` captures the first
    /// tile's stages.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_keyframe_moments(
        &mut self,
        rgb_imagenet: &[f32],
        height: i32,
        width: i32,
        cancel: CancelCheck<'_>,
        trace: Option<&mut VideoVaeEncoderTrace>,
        progress: VideoVaeProgress<'_>,
        telemetry: &mut VideoVaeTelemetry,
    ) -> Result<Vec<f32>> {
        let plane = height.max(0) as usize * width.max(0) as usize;
        if rgb_imagenet.len() < 3 * plane {
            return Err(Error::invalid("invalid MiniMax H3 VisualVAE encoder request"));
        }
        let plan = resolve_tile_plan(height, width)?;
        let mut trace = trace;
        if let Some(trace) = trace.as_deref_mut() {
            trace.stages.clear();
        }
        let (height, width) = (height as usize, width as usize);
        let rows = plan.vertical.starts.len();
        let columns = plan.horizontal.starts.len();
        let mut tile_moments = vec![Vec::new(); plan.tiles as usize];
        let mut completed = 0;
        for row in 0..rows {
            for column in 0..columns {
                let tile_begin = Instant::now();
                if cancel.is_cancelled() {
                    return Err(cancelled());
                }
                let top = plan.vertical.starts[row] as usize;
                let left = plan.horizontal.starts[column] as usize;
                let tile_height =
                    if row + 1 < rows { plan.vertical.length as usize } else { height - top };
                let tile_width = if column + 1 < columns {
                    plan.horizontal.length as usize
                } else {
                    width - left
                };
                // Gather the planar canvas tile into position-major and
                // upload.
                let mut gathered = vec![0.0f32; tile_height * tile_width * 3];
                for y in 0..tile_height {
                    for x in 0..tile_width {
                        let source = (top + y) * width + (left + x);
                        let destination = (y * tile_width + x) * 3;
                        gathered[destination] = rgb_imagenet[source];
                        gathered[destination + 1] = rgb_imagenet[plane + source];
                        gathered[destination + 2] = rgb_imagenet[2 * plane + source];
                    }
                }
                self.stream
                    .upload(&gathered, self.workspace.input_tile.slice_mut(0..gathered.len()))
                    .map_err(|error| sync_error("tile upload", error))?;
                let tile_trace = if completed == 0 { trace.as_deref_mut() } else { None };
                tile_moments[row * columns + column] =
                    self.encode_tile(tile_height as u32, tile_width as u32, cancel, tile_trace)?;
                completed += 1;
                telemetry.tile_ms.push(tile_begin.elapsed().as_secs_f64() * 1000.0);
                progress(completed, plan.tiles);
            }
        }
        let moments = stitch_tiles(&plan, &tile_moments)?;
        if moments.iter().any(|value| !value.is_finite()) {
            if telemetry.first_non_finite.is_empty() {
                telemetry.first_non_finite = "moments".to_owned();
            }
            return Err(Error::runtime("MiniMax H3 VisualVAE encoder produced non-finite moments"));
        }
        Ok(moments)
    }

    pub fn weight_bytes(&self) -> u64 {
        self.weight_bytes
    }

    /// `EncodeTile`: the full encoder on the uploaded position-major tile in
    /// `input_tile`; planar `(48, lh, lw)` moments.
    fn encode_tile(
        &mut self,
        height: u32,
        width: u32,
        cancel: CancelCheck<'_>,
        mut trace: Option<&mut VideoVaeEncoderTrace>,
    ) -> Result<Vec<f32>> {
        let device = Device { stream: &self.stream, blas: &self.blas };
        let workspace = &mut self.workspace;
        let (mut height, mut width) = (height, width);
        // `a` is `ping[current]`, `b` the other one.
        let mut current = 0;

        // conv_in (3 -> 128).
        {
            let (_, b) = split(&mut workspace.ping, current);
            device.conv3x3(
                workspace.input_tile.as_slice(),
                height,
                width,
                3,
                &self.conv_in,
                1,
                1,
                b.as_mut_slice(),
                &mut workspace.columns,
            )?;
        }
        current ^= 1;
        if let Some(trace) = trace.as_deref_mut() {
            device.capture(trace, "conv_in", &workspace.ping[current], 128, height, width)?;
        }
        let mut channels = 128u32;
        for (level, w) in self.levels.iter().enumerate() {
            for block in 0..RESIDUAL_BLOCKS as usize {
                if cancel.is_cancelled() {
                    return Err(cancelled());
                }
                let cin = w.block_in[block];
                let cout = w.block_out[block];
                let positions = height * width;
                let elements = positions as usize * cin as usize;
                device
                    .stream
                    .copy(
                        workspace.ping[current].slice(0..elements),
                        workspace.residual.slice_mut(0..elements),
                    )
                    .map_err(|error| {
                        Error::runtime(format!(
                            "MiniMax H3 VisualVAE encoder copy residual: {error}"
                        ))
                    })?;
                device.group_norm_silu(
                    &mut workspace.ping[current],
                    &w.norms[block * 2],
                    positions,
                    cin,
                    &mut workspace.gn,
                )?;
                {
                    let (a, b) = split(&mut workspace.ping, current);
                    device.conv3x3(
                        a.as_slice(),
                        height,
                        width,
                        cin,
                        &w.convs[block * 2],
                        1,
                        1,
                        b.as_mut_slice(),
                        &mut workspace.columns,
                    )?;
                }
                current ^= 1;
                device.group_norm_silu(
                    &mut workspace.ping[current],
                    &w.norms[block * 2 + 1],
                    positions,
                    cout,
                    &mut workspace.gn,
                )?;
                {
                    let (a, b) = split(&mut workspace.ping, current);
                    device.conv3x3(
                        a.as_slice(),
                        height,
                        width,
                        cout,
                        &w.convs[block * 2 + 1],
                        1,
                        1,
                        b.as_mut_slice(),
                        &mut workspace.columns,
                    )?;
                }
                current ^= 1;
                let (a, b) = split(&mut workspace.ping, current);
                if let Some(shortcut) = &w.shortcut[block] {
                    device.conv1x1(
                        workspace.residual.as_slice(),
                        positions as usize,
                        shortcut,
                        b.as_mut_slice(),
                    )?;
                    let added = positions as usize * cout as usize;
                    kernels::vae_encoder_add_in_place(
                        device.stream,
                        a.slice_mut(0..added),
                        b.slice(0..added),
                        added,
                    )
                } else {
                    kernels::vae_encoder_add_in_place(
                        device.stream,
                        a.slice_mut(0..elements),
                        workspace.residual.slice(0..elements),
                        elements,
                    )
                }
                .map_err(|error| launch_error("residual add", error))?;
                channels = cout;
            }
            if let Some(downsample) = &w.downsample {
                let (a, b) = split(&mut workspace.ping, current);
                device.conv3x3(
                    a.as_slice(),
                    height,
                    width,
                    channels,
                    downsample,
                    2,
                    0,
                    b.as_mut_slice(),
                    &mut workspace.columns,
                )?;
                current ^= 1;
                height /= 2;
                width /= 2;
            }
            if let Some(trace) = trace.as_deref_mut() {
                device.capture(
                    trace,
                    &format!("down.{level}"),
                    &workspace.ping[current],
                    channels,
                    height,
                    width,
                )?;
            }
        }
        device.group_norm_silu(
            &mut workspace.ping[current],
            &self.norm_out,
            height * width,
            1024,
            &mut workspace.gn,
        )?;
        if let Some(trace) = trace.as_deref_mut() {
            device.capture(trace, "norm_out", &workspace.ping[current], 1024, height, width)?;
        }
        {
            let (a, b) = split(&mut workspace.ping, current);
            device.conv3x3(
                a.as_slice(),
                height,
                width,
                1024,
                &self.conv_out,
                1,
                1,
                b.as_mut_slice(),
                &mut workspace.columns,
            )?;
        }
        current ^= 1;
        if let Some(trace) = trace.as_deref_mut() {
            device.capture(trace, "pre_quant", &workspace.ping[current], 48, height, width)?;
        }
        {
            let (a, b) = split(&mut workspace.ping, current);
            device.conv1x1(
                a.as_slice(),
                (height * width) as usize,
                &self.quant,
                b.as_mut_slice(),
            )?;
        }
        current ^= 1;
        if let Some(trace) = trace {
            device.capture(trace, "moments", &workspace.ping[current], 48, height, width)?;
        }
        device.read_planar(&workspace.ping[current], 48, height as usize, width as usize)
    }
}

/// The GroupNorm statistics buffers of `Impl`.
struct GroupNormScratch {
    sums: DeviceBuffer<f32>,
    squares: DeviceBuffer<f32>,
    means: DeviceBuffer<f32>,
    inverses: DeviceBuffer<f32>,
}

/// The stream and the rocBLAS handle of `Impl`'s steps.
struct Device<'a> {
    stream: &'a Stream,
    blas: &'a RocBlas,
}

impl Device<'_> {
    /// `Gemm`: `output[batch][out] = input[batch][columns] · weightᵀ + bias`
    /// (rocBLAS column-major: `C(out × batch) = Aᵀ · B` with the standard
    /// algorithm), then the bias.
    fn gemm(
        &self,
        conv: &FlatConv,
        input: DeviceSlice<'_, f32>,
        mut output: DeviceSliceMut<'_, f32>,
        batch: usize,
    ) -> Result<()> {
        if batch == 0 {
            return Ok(());
        }
        let problem = GemmProblem {
            trans_a: Op::T,
            trans_b: Op::N,
            m: conv.out_channels as usize,
            n: batch,
            k: conv.columns as usize,
        };
        self.blas
            .gemm_ex(
                self.stream,
                problem,
                conv.weight.as_slice(),
                conv.columns as usize,
                input,
                conv.columns as usize,
                None,
                output.reborrow(),
                conv.out_channels as usize,
                RocblasAlgo::Standard,
            )
            .map_err(|error| {
                Error::runtime(format!("MiniMax H3 VisualVAE encoder F32 GEMM failed: {error}"))
            })?
            .map_err(|status| {
                Error::runtime(format!(
                    "MiniMax H3 VisualVAE encoder F32 GEMM failed: {}",
                    status.code
                ))
            })?;
        kernels::vae_encoder_add_bias(
            self.stream,
            output,
            conv.bias.as_slice(),
            batch as u32,
            conv.out_channels,
        )
        .map_err(|error| launch_error("gemm bias", error))
    }

    /// `GroupNormSilu`, in place.
    fn group_norm_silu(
        &self,
        plane: &mut DeviceBuffer<f32>,
        norm: &Norm,
        positions: u32,
        channels: u32,
        scratch: &mut GroupNormScratch,
    ) -> Result<()> {
        kernels::vae_encoder_group_norm_silu_in_place(
            self.stream,
            norm.weight.as_slice(),
            norm.bias.as_slice(),
            scratch.sums.as_mut_slice(),
            scratch.squares.as_mut_slice(),
            scratch.means.as_mut_slice(),
            scratch.inverses.as_mut_slice(),
            plane.slice_mut(0..positions as usize * channels as usize),
            positions,
            channels,
            GROUP_NORM_GROUPS as u32,
            GROUP_NORM_EPSILON,
        )
        .map_err(|error| launch_error("group norm", error))
    }

    /// `Conv3x3` (stride 1 or 2) with reflect handling. pad=1 is symmetric
    /// reflect on all sides; pad=0 models the downsample's pre-padded right
    /// and bottom only (im2col reflect mirrors exactly that for out-of-range
    /// taps).
    #[allow(clippy::too_many_arguments)]
    fn conv3x3(
        &self,
        input: DeviceSlice<'_, f32>,
        in_height: u32,
        in_width: u32,
        channels: u32,
        conv: &FlatConv,
        stride: u32,
        pad: i32,
        mut output: DeviceSliceMut<'_, f32>,
        columns: &mut DeviceBuffer<f32>,
    ) -> Result<()> {
        // pad=0 with stride 2 models Downsample3D: the plane is pre-padded
        // (0,1,0,1) reflect, so torch's output is (in + 1 - 3) / 2 + 1 =
        // in / 2 for the even canvases this encoder accepts; im2col's reflect
        // index reproduces the pre-padding for out-of-range taps exactly.
        let (out_height, out_width) = if pad == 0 && stride == 2 {
            (in_height / 2, in_width / 2)
        } else {
            let pad = pad as u32;
            ((in_height + 2 * pad - 3) / stride + 1, (in_width + 2 * pad - 3) / stride + 1)
        };
        let positions = out_height as usize * out_width as usize;
        let out_channels = conv.out_channels as usize;
        let input_elements = in_height as usize * in_width as usize * channels as usize;
        for base in (0..positions).step_by(IM2COL_CHUNK) {
            let count = (positions - base).min(IM2COL_CHUNK);
            kernels::vae_encoder_im2col_reflect(
                self.stream,
                input.range(0..input_elements),
                columns.slice_mut(0..count * channels as usize * 9),
                in_height,
                in_width,
                out_height,
                out_width,
                channels,
                stride,
                pad,
                pad,
                base as u32,
                count as u32,
            )
            .map_err(|error| launch_error("im2col", error))?;
            self.gemm(
                conv,
                columns.slice(0..count * conv.columns as usize),
                output.reborrow().range(base * out_channels..(base + count) * out_channels),
                count,
            )?;
        }
        Ok(())
    }

    /// `Conv1x1`.
    fn conv1x1(
        &self,
        input: DeviceSlice<'_, f32>,
        positions: usize,
        conv: &FlatConv,
        mut output: DeviceSliceMut<'_, f32>,
    ) -> Result<()> {
        let columns = conv.columns as usize;
        let out_channels = conv.out_channels as usize;
        for base in (0..positions).step_by(IM2COL_CHUNK) {
            let count = (positions - base).min(IM2COL_CHUNK);
            self.gemm(
                conv,
                input.range(base * columns..(base + count) * columns),
                output.reborrow().range(base * out_channels..(base + count) * out_channels),
                count,
            )?;
        }
        Ok(())
    }

    /// `ReadPlanar`.
    fn read_planar(
        &self,
        device_position_major: &DeviceBuffer<f32>,
        channels: usize,
        height: usize,
        width: usize,
    ) -> Result<Vec<f32>> {
        let mut host = vec![0.0f32; height * width * channels];
        self.stream
            .download(device_position_major.slice(0..host.len()), &mut host)
            .map_err(|_| Error::runtime("MiniMax H3 VisualVAE encoder readback failed"))?;
        Ok(transpose_to_planar(&host, channels, height, width))
    }

    /// `Capture`.
    fn capture(
        &self,
        trace: &mut VideoVaeEncoderTrace,
        name: &str,
        device_position_major: &DeviceBuffer<f32>,
        channels: u32,
        height: u32,
        width: u32,
    ) -> Result<()> {
        let values = self.read_planar(
            device_position_major,
            channels as usize,
            height as usize,
            width as usize,
        )?;
        trace.tile_height = height as i32;
        trace.tile_width = width as i32;
        trace.stages.push(VideoVaeEncoderStage {
            name: name.to_owned(),
            channels: channels as i32,
            height: height as i32,
            width: width as i32,
            values,
        });
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_trace_finds_its_stages_by_name() {
        let stage =
            |name: &str| VideoVaeEncoderStage { name: name.to_owned(), ..Default::default() };
        let trace = VideoVaeEncoderTrace {
            stages: vec![stage("conv_in"), stage("down.0"), stage("moments")],
            ..Default::default()
        };
        assert_eq!(trace.find("down.0").map(|stage| stage.name.as_str()), Some("down.0"));
        assert!(trace.find("down.1").is_none());
    }
}
