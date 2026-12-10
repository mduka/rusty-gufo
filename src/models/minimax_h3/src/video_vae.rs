//! The VisualVAE decoder: its plan, frame recipes and stitching, and
//! `decode` and `decode_selected` to F32 frames, over F32 rocBLAS GEMMs with
//! pinned solutions (and their fallback) and strided batched GEMMs.
//!
//! Upstream: Gufo v0.40.0's `src/models/minimax_h3/video_vae.cpp`,
//! `video_vae.hpp` and `video_vae.hip` (host code only); its kernels
//! (`video_vae_ops.hip.hpp`) are the kernel crate's.
//!
//! Owner: WP5 (VAEs and conditioning); S1 adds the shared types and
//! signatures.

mod decoder;

use crate::runtime::{CancelCheck, Error, ModelInventory, Result};
use crate::sampling::GenerationGeometry;

pub const LATENT_CHANNELS: i32 = 24;
pub const SPATIAL_RATIO: i32 = 16;
pub const CHUNK_LATENTS: i32 = 7;
pub const CHUNK_FRAMES: i32 = 22;
pub const CHUNK_STRIDE: i32 = 5;
pub const FRAME_STRIDE: i32 = 17;

/// `VideoVaeOptions`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VideoVaeOptions {
    pub geometry: GenerationGeometry,
}

/// Decoded frames (`VideoFrames`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct VideoFrames {
    pub height: i32,
    pub width: i32,
    /// The output frame index of each decoded frame.
    pub frame_indices: Vec<i32>,
    /// Frame-major, row-major, interleaved RGB f32 in [0, 1].
    pub rgb: Vec<f32>,
}

/// `VideoVaeTelemetry`, also the VisualVAE encoder's.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct VideoVaeTelemetry {
    pub load_ms: f64,
    pub tile_ms: Vec<f64>,
    pub decode_ms: f64,
    pub weight_bytes: u64,
    pub persistent_bytes: u64,
    pub scratch_bytes: u64,
    pub peak_live_bytes: u64,
    pub cumulative_allocation_bytes: u64,
    pub minor_page_faults: u64,
    pub major_page_faults: u64,
    pub swap_bytes: u64,
    pub dispatches: u64,
    pub scratch_address: usize,
    pub first_non_finite: String,
}

/// Receives the completed and total tiles (`VideoVaeProgress`).
pub type VideoVaeProgress<'a> = &'a mut dyn FnMut(i32, i32);

/// `VideoVaeTileAxis`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct VideoVaeTileAxis {
    pub length: i32,
    pub starts: Vec<i32>,
    pub overlaps: Vec<i32>,
}

/// `VideoVaePlan`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct VideoVaePlan {
    pub output_frames: i32,
    pub chunks: i32,
    pub tile_pixels: i32,
    pub y_axis: VideoVaeTileAxis,
    pub x_axis: VideoVaeTileAxis,
    pub tile_latent_height: u32,
    pub tile_latent_width: u32,
    pub patches: u32,
    pub sequence: u32,
}

/// `VideoVaeFrameSource`: a chunk's local frame and its blend weight.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VideoVaeFrameSource {
    pub chunk: i32,
    pub local_frame: i32,
    pub weight: f32,
}

impl Default for VideoVaeFrameSource {
    fn default() -> Self {
        Self { chunk: 0, local_frame: 0, weight: 1.0 }
    }
}

/// `VideoVaeFrameRecipe`: an output frame from one or two chunk frames.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct VideoVaeFrameRecipe {
    pub sources: [VideoVaeFrameSource; 2],
    pub source_count: i32,
}

const MINIMUM_TILE_PIXELS: i32 = 256;
const TILE_OVERLAP_MINIMUM: i32 = 64;
const SUFFIX_ROWS: u32 = 5;

/// `TileCountForExtent`.
fn tile_count_for_extent(extent: i32, tile_pixels: i32) -> i32 {
    if extent <= tile_pixels {
        return 1;
    }
    let mut count = (extent + tile_pixels - 1) / tile_pixels;
    while tile_pixels * count - TILE_OVERLAP_MINIMUM * (count - 1) < extent {
        count += 1;
    }
    count
}

/// `BuildTileAxis`.
fn build_tile_axis(extent: i32, tile_pixels: i32) -> Result<VideoVaeTileAxis> {
    if extent < 1 || extent % SPATIAL_RATIO != 0 {
        return Err(Error::invalid("MiniMax H3 VisualVAE extent must be a multiple of 16"));
    }
    if extent <= tile_pixels {
        return Ok(VideoVaeTileAxis { length: extent, starts: vec![0], overlaps: Vec::new() });
    }
    let count = tile_count_for_extent(extent, tile_pixels);
    let mut starts = vec![0; count as usize];
    let mut overlaps = vec![TILE_OVERLAP_MINIMUM; (count - 1) as usize];
    let remaining = tile_pixels * count - TILE_OVERLAP_MINIMUM * (count - 1) - extent;
    for unit in 0..remaining / SPATIAL_RATIO {
        overlaps[(unit % (count - 1)) as usize] += SPATIAL_RATIO;
    }
    for index in 1..count as usize {
        starts[index] = starts[index - 1] + tile_pixels - overlaps[index - 1];
    }
    Ok(VideoVaeTileAxis { length: tile_pixels, starts, overlaps })
}

/// `ResolveVideoVaePlan`.
pub fn resolve_video_vae_plan(geometry: &GenerationGeometry) -> Result<VideoVaePlan> {
    let latent_time = geometry.temporal.video_latent_frames;
    if latent_time < CHUNK_LATENTS {
        return Err(Error::invalid(
            "MiniMax H3 VisualVAE decoding requires at least 22 aligned frames",
        ));
    }
    if geometry.width < 1
        || geometry.height < 1
        || geometry.latent_width < 1
        || geometry.latent_height < 1
        || geometry.width != geometry.latent_width * SPATIAL_RATIO
        || geometry.height != geometry.latent_height * SPATIAL_RATIO
        || (latent_time - 2) % CHUNK_STRIDE != 0
    {
        return Err(Error::invalid("invalid MiniMax H3 VisualVAE geometry"));
    }
    let chunks = (latent_time - 2) / CHUNK_STRIDE;
    let output_frames = chunks * FRAME_STRIDE + 5;
    if output_frames != geometry.temporal.frames {
        return Err(Error::invalid("MiniMax H3 VisualVAE temporal geometry differs from output"));
    }
    // The released Diffusers VisualVAE enables spatial tiling by default with
    // a fixed 256-pixel tile. Tile geometry changes the decoder's attention
    // context and therefore its pixels, so it is part of the quality contract
    // rather than an allocator heuristic.
    let tile_pixels = MINIMUM_TILE_PIXELS;
    let y_axis = build_tile_axis(geometry.height, tile_pixels)?;
    let x_axis = build_tile_axis(geometry.width, tile_pixels)?;
    let tile_latent_height = (y_axis.length / SPATIAL_RATIO) as u32;
    let tile_latent_width = (x_axis.length / SPATIAL_RATIO) as u32;
    let patches =
        CHUNK_LATENTS as u64 * u64::from(tile_latent_height) * u64::from(tile_latent_width);
    if patches > u64::from(u32::MAX - SUFFIX_ROWS) {
        return Err(Error::invalid("MiniMax H3 VisualVAE tile sequence is too large"));
    }
    let patches = patches as u32;
    Ok(VideoVaePlan {
        output_frames,
        chunks,
        tile_pixels,
        y_axis,
        x_axis,
        tile_latent_height,
        tile_latent_width,
        patches,
        sequence: patches + SUFFIX_ROWS,
    })
}

/// `ResolveVideoVaeFrameRecipe`.
pub fn resolve_video_vae_frame_recipe(
    plan: &VideoVaePlan,
    frame: i32,
) -> Result<VideoVaeFrameRecipe> {
    if plan.chunks < 1
        || plan.output_frames != plan.chunks * FRAME_STRIDE + 5
        || frame < 0
        || frame >= plan.output_frames
    {
        return Err(Error::invalid("invalid MiniMax H3 VisualVAE output frame"));
    }
    let mut recipe = VideoVaeFrameRecipe::default();
    if frame < plan.chunks * FRAME_STRIDE {
        let chunk = frame / FRAME_STRIDE;
        let local = frame % FRAME_STRIDE;
        if chunk > 0 && local < 5 {
            let alpha = local as f32 / 5.0;
            recipe.sources[0] = VideoVaeFrameSource {
                chunk: chunk - 1,
                local_frame: FRAME_STRIDE + local,
                weight: 1.0 - alpha,
            };
            recipe.source_count = 1;
            if alpha > 0.0 {
                recipe.sources[1] =
                    VideoVaeFrameSource { chunk, local_frame: local, weight: alpha };
                recipe.source_count = 2;
            }
        } else {
            recipe.sources[0] = VideoVaeFrameSource { chunk, local_frame: local, weight: 1.0 };
            recipe.source_count = 1;
        }
    } else {
        recipe.sources[0] = VideoVaeFrameSource {
            chunk: plan.chunks - 1,
            local_frame: FRAME_STRIDE + frame - plan.chunks * FRAME_STRIDE,
            weight: 1.0,
        };
        recipe.source_count = 1;
    }
    Ok(recipe)
}

fn valid_stitch_axis(axis: &VideoVaeTileAxis) -> bool {
    if axis.length < 1
        || axis.starts.first() != Some(&0)
        || axis.overlaps.len() + 1 != axis.starts.len()
    {
        return false;
    }
    axis.overlaps.iter().enumerate().all(|(index, &overlap)| {
        overlap >= 1
            && overlap < axis.length
            && axis.starts[index + 1] == axis.starts[index] + axis.length - overlap
    })
}

/// `StitchVideoVaeTiles`: `frame_count` frames from the tiles, row-major
/// over the axes.
pub fn stitch_video_vae_tiles(
    y_axis: &VideoVaeTileAxis,
    x_axis: &VideoVaeTileAxis,
    frame_count: usize,
    tiles: &[Vec<f32>],
) -> Result<Vec<f32>> {
    if frame_count == 0
        || !valid_stitch_axis(y_axis)
        || !valid_stitch_axis(x_axis)
        || tiles.len() != y_axis.starts.len() * x_axis.starts.len()
    {
        return Err(Error::invalid("invalid MiniMax H3 VisualVAE tile stitch request"));
    }
    let tile_height = y_axis.length as usize;
    let tile_width = x_axis.length as usize;
    let full_height = (y_axis.starts[y_axis.starts.len() - 1] + y_axis.length) as usize;
    let full_width = (x_axis.starts[x_axis.starts.len() - 1] + x_axis.length) as usize;
    let mut output = vec![0.0f32; frame_count * full_height * full_width * 3];
    let expected_tile = frame_count * tile_height * tile_width * 3;
    let y_count = y_axis.starts.len();
    let x_count = x_axis.starts.len();
    for tile_y in 0..y_count {
        for tile_x in 0..x_count {
            let index = tile_y * x_count + tile_x;
            if tiles[index].len() != expected_tile {
                return Err(Error::invalid("MiniMax H3 VisualVAE tile payload differs"));
            }
            let current = &tiles[index];
            let above = (tile_y > 0).then(|| &tiles[index - x_count]);
            let left = (tile_x > 0).then(|| &tiles[index - 1]);
            let overlap_y = if tile_y == 0 { 0 } else { y_axis.overlaps[tile_y - 1] as usize };
            let overlap_x = if tile_x == 0 { 0 } else { x_axis.overlaps[tile_x - 1] as usize };
            let keep_height = tile_height
                - if tile_y + 1 < y_count { y_axis.overlaps[tile_y] as usize } else { 0 };
            let keep_width = tile_width
                - if tile_x + 1 < x_count { x_axis.overlaps[tile_x] as usize } else { 0 };
            let origin_y = y_axis.starts[tile_y] as usize;
            let origin_x = x_axis.starts[tile_x] as usize;
            for frame in 0..frame_count {
                for y in 0..keep_height {
                    for x in 0..keep_width {
                        for channel in 0..3 {
                            let local = ((frame * tile_height + y) * tile_width + x) * 3 + channel;
                            let mut result = current[local];
                            if let Some(above) = above
                                && y < overlap_y
                            {
                                let top = ((frame * tile_height + (tile_height - overlap_y + y))
                                    * tile_width
                                    + x)
                                    * 3
                                    + channel;
                                let alpha = y as f32 / overlap_y as f32;
                                result = above[top] * (1.0 - alpha) + result * alpha;
                            }
                            if let Some(left) = left
                                && x < overlap_x
                            {
                                let prior = ((frame * tile_height + y) * tile_width
                                    + (tile_width - overlap_x + x))
                                    * 3
                                    + channel;
                                let alpha = x as f32 / overlap_x as f32;
                                result = left[prior] * (1.0 - alpha) + result * alpha;
                            }
                            let destination =
                                ((frame * full_height + origin_y + y) * full_width + origin_x + x)
                                    * 3
                                    + channel;
                            output[destination] = result;
                        }
                    }
                }
            }
        }
    }
    Ok(output)
}

/// The loaded VisualVAE decoder (`VideoVaeDecoder`): its weights, tile
/// workspace, stream and GEMM handles.
pub struct VideoVaeDecoder {
    inner: decoder::Decoder,
}

impl VideoVaeDecoder {
    /// `Create`: checks the geometry's plan and the device, reads the
    /// latent normalization and loads every weight and the tile workspace.
    pub fn create(
        inventory: &ModelInventory,
        options: &VideoVaeOptions,
        cancel: CancelCheck<'_>,
        telemetry: &mut VideoVaeTelemetry,
    ) -> Result<Self> {
        Ok(Self { inner: decoder::Decoder::create(inventory, options, cancel, telemetry)? })
    }

    /// `Decode`: every output frame of the normalized latent.
    pub fn decode(
        &mut self,
        normalized_latent: &[f32],
        cancel: CancelCheck<'_>,
        progress: VideoVaeProgress<'_>,
        telemetry: &mut VideoVaeTelemetry,
    ) -> Result<VideoFrames> {
        let frames: Vec<i32> = (0..self.inner.output_frames()).collect();
        self.inner.decode_selected(normalized_latent, &frames, cancel, progress, telemetry)
    }

    /// `DecodeSelected`: the given output frames (strictly increasing). The
    /// model still sees each complete temporal chunk it needs; unused chunks
    /// and the reconstruction of other frames are skipped.
    pub fn decode_selected(
        &mut self,
        normalized_latent: &[f32],
        frame_indices: &[i32],
        cancel: CancelCheck<'_>,
        progress: VideoVaeProgress<'_>,
        telemetry: &mut VideoVaeTelemetry,
    ) -> Result<VideoFrames> {
        self.inner.decode_selected(normalized_latent, frame_indices, cancel, progress, telemetry)
    }

    pub fn geometry(&self) -> &GenerationGeometry {
        self.inner.geometry()
    }

    pub fn output_frames(&self) -> i32 {
        self.inner.output_frames()
    }

    pub fn tile_pixels(&self) -> i32 {
        self.inner.tile_pixels()
    }
}
