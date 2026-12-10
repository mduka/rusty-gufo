//! Host-side sampling: generation geometry and the released canvas rule,
//! temporal shapes, sigma schedules, time rows, packed layouts and their
//! SHA-256, row maps, patchify, `NormalRng` and the initial noise, Euler and
//! reuse plans and keyframe anchors.
//!
//! Upstream: Gufo v0.40.0's `src/models/minimax_h3/sampling.cpp` and
//! `sampling.hpp` (from antirez/h3.c `h3_host.c` and `h3_dit.c` at
//! `8974cc05`, MIT). The device Euler update (`sampling.hip`,
//! `HipEulerUpdate`) is the kernel crate's, launched by the denoiser (WP4).
//!
//! Owner: WP1 (host foundation); S1 adds the shared types and signatures.
//!
//! The arithmetic is Gufo's operation for operation: `f32` where C++ uses
//! `float`, `f64` where it uses `double`, in the same order. Rust never
//! contracts a multiply and an add, which Gufo's sigma shift prevents with
//! volatile temporaries; the `linspace` FMAs are explicit on both sides.
//! `log`, `sin`, `cos` and `pow` are the C library's, as in C++. Allocation
//! failures that C++ reports as errors are reported the same way where the
//! size comes from the caller (`try_reserve`); elsewhere Rust aborts, as the
//! sizes are bounded by the geometry checks.

use sha2::{Digest, Sha256};

use crate::runtime::{Error, Result};

pub const CANVAS_MULTIPLE: i32 = 32;
/// The released canvas rule (diffusers `modular_pipelines/minimax_h3`
/// `resolve_canvas_size`): a 768-pixel short edge within a 768 · 1344 area
/// budget, over aspect ratios 1:4 to 4:1.
pub const CANVAS_SHORT_EDGE: i32 = 768;
pub const CANVAS_PIXEL_BUDGET: i64 = 768 * 1344;
pub const MINIMUM_ASPECT_RATIO: f64 = 1.0 / 4.0;
pub const MAXIMUM_ASPECT_RATIO: f64 = 4.0;
/// The largest canvas the rule produces: both axes round to the multiple
/// after the budget applies, so a canvas may exceed the budget; the extreme
/// is 1856x576 (+3.6 %).
pub const MAXIMUM_PIXELS: i64 = 1856 * 576;
pub const FRAMES_PER_SECOND: i32 = 24;
pub const AUDIO_LATENT_FRAMES_PER_SECOND: i32 = 40;
pub const VAE_SPATIAL_RATIO: i32 = 16;
pub const MAXIMUM_FRAMES: i32 = 345;
pub const MAXIMUM_EVALUATIONS: i32 = 1000;
/// The per-row timestep floor of keyframe anchors over the whole trajectory
/// (the reference's `keyframe_noise_aug` level).
pub const KEYFRAME_CONDITION_TIMESTEP: f32 = 0.999;

/// Frames per latent token, cycling over the latent frames (`kFramesPerToken`).
const FRAMES_PER_TOKEN: [i32; 5] = [1, 4, 4, 4, 4];
const FRAME_RESCALE: f64 = 5.0 / 3.0;
const VIDEO_SIGMA_SHIFT: f32 = 12.0;
const AUDIO_SIGMA_SHIFT: f32 = 3.0;
/// Modulation table rows per time row: video, text and audio (`kDitModalities`).
const DIT_MODALITIES: u32 = 3;

fn invalid(message: &str) -> Error {
    Error::invalid(message)
}

/// `ShiftSigma`: diffusers evaluates these as distinct eager float32 tensor
/// operations, each rounded (Gufo keeps them apart with volatile
/// temporaries; Rust does not contract).
fn shift_sigma(base: f32, shift: f32) -> f32 {
    let numerator = shift * base;
    let shifted_offset = (shift - 1.0) * base;
    let denominator = 1.0 + shifted_offset;
    numerator / denominator
}

/// `VideoShape`: the element count of a `[channels, time, height, width]`
/// latent with even spatial axes.
fn video_shape(channels: i32, time: i32, height: i32, width: i32) -> Option<usize> {
    if channels < 1 || time < 1 || height < 2 || width < 2 || height % 2 != 0 || width % 2 != 0 {
        return None;
    }
    (channels as usize)
        .checked_mul(time as usize)?
        .checked_mul(height as usize)?
        .checked_mul(width as usize)
}

/// `FrameGrid`: the rotary height and width of one latent frame's rows.
fn frame_grid(latent_height: i32, latent_width: i32) -> Vec<Position3D> {
    let rows = (latent_height / 2) as usize;
    let columns = (latent_width / 2) as usize;
    let mut grid = Vec::with_capacity(rows * columns);
    let area = (f64::from(latent_height) * f64::from(latent_width)).sqrt();
    let ratio_height = f64::from(latent_height) / area;
    let ratio_width = f64::from(latent_width) / area;
    let step_height = ratio_height / rows as f64;
    let step_width = ratio_width / columns as f64;
    let base_height = (1.0 - ratio_height) / 2.0;
    let base_width = (1.0 - ratio_width) / 2.0;
    for row in 0..rows {
        let height = (row as f64 * step_height + base_height) * 32.0;
        for column in 0..columns {
            let width = (column as f64 * step_width + base_width) * 32.0;
            grid.push(Position3D { temporal: 0.0, height, width });
        }
    }
    grid
}

fn sha256_hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes).iter().map(|byte| format!("{byte:02x}")).collect()
}

/// `AlignFrameCount`: the frame count on the VAE's frame grid.
pub fn align_frame_count(requested_frames: i32) -> i32 {
    let mut value = requested_frames.max(5);
    let mut remainder = (value - 5) % 17;
    if remainder < 0 {
        remainder += 17;
    }
    if remainder != 0 {
        value += 17 - remainder;
    }
    value
}

/// `VideoLatentFrameCount`.
pub fn video_latent_frame_count(frame_count: i32) -> i32 {
    if frame_count <= 5 {
        return 2;
    }
    ((frame_count - 5) / 17) * 5 + 2
}

/// The audio latent frames of `frames` video frames: `llround(frames · 40 /
/// 24)` in double.
fn audio_latent_frame_count(frames: i32) -> i32 {
    (f64::from(frames) * f64::from(AUDIO_LATENT_FRAMES_PER_SECOND) / f64::from(FRAMES_PER_SECOND))
        .round() as i32
}

/// Python's `round()` on a double: nearest, ties to even (`RoundHalfEven`).
fn round_half_even(value: f64) -> f64 {
    let floored = value.floor();
    let fraction = value - floored;
    if fraction > 0.5 {
        return floored + 1.0;
    }
    if fraction < 0.5 {
        return floored;
    }
    if floored % 2.0 == 0.0 { floored } else { floored + 1.0 }
}

/// `ResolveGenerationGeometry`.
pub fn resolve_generation_geometry(
    width: i32,
    height: i32,
    requested_frames: i32,
) -> Result<GenerationGeometry> {
    if width < CANVAS_MULTIPLE
        || height < CANVAS_MULTIPLE
        || width % CANVAS_MULTIPLE != 0
        || height % CANVAS_MULTIPLE != 0
    {
        return Err(invalid("MiniMax H3 width and height must be multiples of 32 and at least 32"));
    }
    if i64::from(width) * i64::from(height) > MAXIMUM_PIXELS {
        return Err(invalid(
            "MiniMax H3 canvas exceeds the largest canvas of the released 768*1344 rule \
             (1856x576 pixels)",
        ));
    }
    if !(5..=MAXIMUM_FRAMES).contains(&requested_frames) {
        return Err(invalid(
            "MiniMax H3 requested frame count must be in the released 5..345 range",
        ));
    }
    let frames = align_frame_count(requested_frames);
    if frames > MAXIMUM_FRAMES {
        return Err(invalid(
            "MiniMax H3 aligned frame count exceeds the released 15-second limit (345 aligned \
             frames)",
        ));
    }
    Ok(GenerationGeometry {
        width,
        height,
        latent_width: width / VAE_SPATIAL_RATIO,
        latent_height: height / VAE_SPATIAL_RATIO,
        temporal: TemporalShape {
            frames,
            video_latent_frames: video_latent_frame_count(frames),
            audio_latent_frames: audio_latent_frame_count(frames),
        },
    })
}

/// `CanvasSize`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CanvasSize {
    pub width: i32,
    pub height: i32,
}

/// `ResolveCanvasSize`: the released canvas rule for a display aspect
/// ratio. The short edge starts at `short_edge`, the area is capped at
/// `max_pixels`, then both axes round to the nearest [`CANVAS_MULTIPLE`]
/// (Python's round half to even). Only the ratio of `aspect_width` to
/// `aspect_height` matters; ratios outside 1:4..4:1 are refused.
pub fn resolve_canvas_size(
    aspect_width: f64,
    aspect_height: f64,
    short_edge: i32,
    max_pixels: i64,
) -> Result<CanvasSize> {
    // modular_pipeline.py resolve_canvas_size, step for step. A NaN fails
    // the finiteness check.
    if aspect_width <= 0.0
        || aspect_height <= 0.0
        || !aspect_width.is_finite()
        || !aspect_height.is_finite()
        || short_edge < CANVAS_MULTIPLE
        || max_pixels <= 0
    {
        return Err(invalid("MiniMax H3 canvas aspect ratio must be positive"));
    }
    let ratio = aspect_width / aspect_height;
    if !(MINIMUM_ASPECT_RATIO..=MAXIMUM_ASPECT_RATIO).contains(&ratio) {
        return Err(invalid(
            "MiniMax H3 supports aspect ratios from 1:4 to 4:1; the keyframe is outside that range",
        ));
    }
    let (mut width, mut height) = if ratio >= 1.0 {
        (f64::from(short_edge) * ratio, f64::from(short_edge))
    } else {
        (f64::from(short_edge), f64::from(short_edge) / ratio)
    };
    let area = width * height;
    if area > max_pixels as f64 {
        // `** 0.5` is C pow() in CPython and in Gufo; an opaque exponent keeps
        // LLVM from rewriting the call into a square root.
        let scale = (max_pixels as f64 / area).powf(std::hint::black_box(0.5));
        width *= scale;
        height *= scale;
    }
    let multiple = f64::from(CANVAS_MULTIPLE);
    Ok(CanvasSize {
        width: CANVAS_MULTIPLE.max((round_half_even(width / multiple) as i32) * CANVAS_MULTIPLE),
        height: CANVAS_MULTIPLE.max((round_half_even(height / multiple) as i32) * CANVAS_MULTIPLE),
    })
}

/// `TemporalShape`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TemporalShape {
    pub frames: i32,
    pub video_latent_frames: i32,
    pub audio_latent_frames: i32,
}

/// `GenerationGeometry`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GenerationGeometry {
    pub width: i32,
    pub height: i32,
    pub latent_width: i32,
    pub latent_height: i32,
    pub temporal: TemporalShape,
}

/// `SigmaSchedule`: one sigma per evaluation boundary.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SigmaSchedule {
    pub video: Vec<f32>,
    pub audio: Vec<f32>,
}

impl SigmaSchedule {
    pub fn evaluations(&self) -> i32 {
        if self.video.is_empty() { 0 } else { self.video.len() as i32 - 1 }
    }
}

/// `BuildServingSchedule`.
pub fn build_serving_schedule(evaluations: i32) -> Result<SigmaSchedule> {
    if !(2..=MAXIMUM_EVALUATIONS).contains(&evaluations) {
        return Err(invalid("MiniMax H3 evaluation count must be in the range [2, 1000]"));
    }
    let count = evaluations as usize + 1;
    let mut schedule =
        SigmaSchedule { video: Vec::with_capacity(count), audio: Vec::with_capacity(count) };
    // torch.linspace(1, 0, evaluations + 1, dtype=float32), with its halfway
    // split and fused multiply-adds: the second half counts from the exact
    // endpoint.
    let points = evaluations + 1;
    let halfway = points / 2;
    let step = -1.0f32 / evaluations as f32;
    for index in 0..=evaluations {
        let base = if index < halfway {
            step.mul_add(index as f32, 1.0)
        } else {
            (-step).mul_add((evaluations - index) as f32, 0.0)
        };
        schedule.video.push(shift_sigma(base, VIDEO_SIGMA_SHIFT));
        schedule.audio.push(shift_sigma(base, AUDIO_SIGMA_SHIFT));
    }
    *schedule.video.last_mut().expect("the schedule has evaluations + 1 points") = 0.0;
    *schedule.audio.last_mut().expect("the schedule has evaluations + 1 points") = 0.0;
    Ok(schedule)
}

/// `TimeRowSchedule`: the modulation table row of every step.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TimeRowSchedule {
    pub video_rows: Vec<u32>,
    pub audio_rows: Vec<u32>,
    /// Empty without keyframe anchors; otherwise one row per step holding
    /// `max(video timestep, KEYFRAME_CONDITION_TIMESTEP)`.
    pub condition_rows: Vec<u32>,
    pub time_rows: u32,
}

/// `BuildTimeRowSchedule`.
pub fn build_time_row_schedule(schedule: &SigmaSchedule) -> Result<TimeRowSchedule> {
    let evaluations = schedule.evaluations();
    if evaluations < 2
        || schedule.audio.len() != schedule.video.len()
        || evaluations > MAXIMUM_EVALUATIONS
    {
        return Err(invalid("invalid MiniMax H3 sigma schedule"));
    }
    if schedule.video[schedule.video.len() - 1] != 0.0
        || schedule.audio[schedule.audio.len() - 1] != 0.0
    {
        return Err(invalid("MiniMax H3 sigma schedule must terminate at zero"));
    }
    let steps = evaluations as usize;
    let (video, audio) = (&schedule.video, &schedule.audio);
    for index in 0..steps {
        if !video[index].is_finite()
            || !audio[index].is_finite()
            || video[index] <= video[index + 1]
            || audio[index] <= audio[index + 1]
            || video[index] > 1.0
            || audio[index] > 1.0
            || video[index + 1] < 0.0
            || audio[index + 1] < 0.0
        {
            return Err(invalid("MiniMax H3 sigma schedule is not finite and decreasing"));
        }
    }
    let mut rows = TimeRowSchedule {
        video_rows: vec![0; steps],
        audio_rows: vec![0; steps],
        condition_rows: Vec::new(),
        time_rows: 0,
    };
    let mut count = 0u32;
    for step in 0..steps {
        let video_timestep = 1.0 - video[step];
        let audio_timestep = 1.0 - audio[step];
        if video_timestep == audio_timestep {
            rows.video_rows[step] = count;
            rows.audio_rows[step] = count;
            count += 1;
        } else if video_timestep < audio_timestep {
            rows.video_rows[step] = count;
            rows.audio_rows[step] = count + 1;
            count += 2;
        } else {
            rows.audio_rows[step] = count;
            rows.video_rows[step] = count + 1;
            count += 2;
        }
    }
    rows.time_rows = count;
    Ok(rows)
}

/// `BuildConditionedTimeRowSchedule`: with the anchors' condition rows.
pub fn build_conditioned_time_row_schedule(schedule: &SigmaSchedule) -> Result<TimeRowSchedule> {
    let mut rows = build_time_row_schedule(schedule)?;
    let steps = schedule.evaluations() as usize;
    rows.condition_rows = vec![0; steps];
    let mut shared = 0u32;
    let mut shared_value = 0.0f32;
    let mut have_shared = false;
    for index in 0..steps {
        // The reference: conditioned rows carry max(video timestep, 0.999)
        // every step, deduplicated per forward by exact float equality
        // (torch.unique), like the video == audio branch above.
        let video = 1.0 - schedule.video[index];
        let audio = 1.0 - schedule.audio[index];
        let condition =
            if video > KEYFRAME_CONDITION_TIMESTEP { video } else { KEYFRAME_CONDITION_TIMESTEP };
        rows.condition_rows[index] = if condition == video {
            rows.video_rows[index]
        } else if condition == audio {
            rows.audio_rows[index]
        } else if have_shared && condition == shared_value {
            shared
        } else {
            shared = rows.time_rows;
            rows.time_rows += 1;
            shared_value = condition;
            have_shared = true;
            shared
        };
    }
    Ok(rows)
}

/// `Position3D`: a row's rotary position.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Position3D {
    pub temporal: f64,
    pub height: f64,
    pub width: f64,
}

/// `SegmentKind`; the discriminant is the byte the layout hash writes.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum SegmentKind {
    #[default]
    Text = 0,
    AudioTarget = 1,
    VideoTarget = 2,
    VideoCondition = 3,
}

impl SegmentKind {
    /// `ToString(SegmentKind)`, as the layout hash spells it.
    pub fn name(self) -> &'static str {
        match self {
            Self::Text => "text",
            Self::AudioTarget => "audio",
            Self::VideoTarget => "video",
            Self::VideoCondition => "video-condition",
        }
    }
}

/// `LayoutSegment`: rows `begin..end` of one kind.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LayoutSegment {
    pub begin: usize,
    pub end: usize,
    pub kind: SegmentKind,
}

/// `PackedLayout`: the denoiser's packed sequence.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PackedLayout {
    pub positions: Vec<Position3D>,
    pub segments: Vec<LayoutSegment>,
    pub text_rows: usize,
    pub audio_target_rows: usize,
    pub video_target_rows: usize,
    pub video_condition_rows: usize,
    pub video_latent_frames: i32,
    pub latent_height: i32,
    pub latent_width: i32,
    pub audio_latent_frames: i32,
}

impl PackedLayout {
    pub fn rows(&self) -> usize {
        self.positions.len()
    }
}

/// Whether `geometry` is one [`resolve_generation_geometry`] returns.
fn valid_layout_geometry(geometry: &GenerationGeometry) -> bool {
    let temporal = &geometry.temporal;
    geometry.width >= CANVAS_MULTIPLE
        && geometry.height >= CANVAS_MULTIPLE
        && geometry.width % CANVAS_MULTIPLE == 0
        && geometry.height % CANVAS_MULTIPLE == 0
        && i64::from(geometry.width) * i64::from(geometry.height) <= MAXIMUM_PIXELS
        && geometry.latent_width == geometry.width / VAE_SPATIAL_RATIO
        && geometry.latent_height == geometry.height / VAE_SPATIAL_RATIO
        && temporal.video_latent_frames >= 1
        && temporal.audio_latent_frames >= 0
        && temporal.frames >= 5
        && temporal.frames <= MAXIMUM_FRAMES
        && (temporal.frames - 5) % 17 == 0
        && temporal.video_latent_frames == video_latent_frame_count(temporal.frames)
        && temporal.audio_latent_frames == audio_latent_frame_count(temporal.frames)
        && geometry.latent_height >= 2
        && geometry.latent_width >= 2
        && geometry.latent_height % 2 == 0
        && geometry.latent_width % 2 == 0
}

/// `BuildLayout`: `[text | video condition | audio | video target]`.
fn build_layout(
    text_rows: usize,
    geometry: &GenerationGeometry,
    anchor_temporal: &[f64],
) -> Result<PackedLayout> {
    if text_rows == 0 || text_rows > u32::MAX as usize || !valid_layout_geometry(geometry) {
        return Err(invalid("invalid MiniMax H3 text-only layout geometry"));
    }
    let frame_rows = ((geometry.latent_height / 2) as usize)
        .checked_mul((geometry.latent_width / 2) as usize)
        .ok_or_else(|| invalid("MiniMax H3 frame row count overflows"))?;
    let condition_rows = anchor_temporal
        .len()
        .checked_mul(frame_rows)
        .ok_or_else(|| invalid("MiniMax H3 condition row count overflows"))?;
    let overflow = || invalid("MiniMax H3 packed row count overflows");
    let video_rows = frame_rows
        .checked_mul(geometry.temporal.video_latent_frames as usize)
        .ok_or_else(overflow)?;
    let audio_rows =
        2usize.checked_mul(geometry.temporal.audio_latent_frames as usize).ok_or_else(overflow)?;
    let total = text_rows
        .checked_add(condition_rows)
        .and_then(|rows| rows.checked_add(audio_rows))
        .and_then(|rows| rows.checked_add(video_rows))
        .filter(|&rows| rows <= u32::MAX as usize)
        .ok_or_else(overflow)?;

    let mut positions = Vec::new();
    positions
        .try_reserve_exact(total)
        .map_err(|_| invalid("MiniMax H3 packed layout cannot be represented or allocated"))?;
    let mut layout = PackedLayout {
        positions,
        segments: Vec::with_capacity(4),
        text_rows,
        audio_target_rows: audio_rows,
        video_target_rows: video_rows,
        video_condition_rows: condition_rows,
        video_latent_frames: geometry.temporal.video_latent_frames,
        latent_height: geometry.latent_height,
        latent_width: geometry.latent_width,
        audio_latent_frames: geometry.temporal.audio_latent_frames,
    };
    for row in 0..text_rows {
        layout.positions.push(Position3D { temporal: row as f64, height: 0.0, width: 0.0 });
    }
    layout.segments.push(LayoutSegment { begin: 0, end: text_rows, kind: SegmentKind::Text });

    let frame = frame_grid(geometry.latent_height, geometry.latent_width);
    if !anchor_temporal.is_empty() {
        for &anchor_time in anchor_temporal {
            for position in &frame {
                layout.positions.push(Position3D { temporal: anchor_time, ..*position });
            }
        }
        layout.segments.push(LayoutSegment {
            begin: text_rows,
            end: text_rows + condition_rows,
            kind: SegmentKind::VideoCondition,
        });
    }
    let low_width = frame[0].width;
    let high_width = frame[(geometry.latent_width / 2) as usize - 1].width;
    let cursor = text_rows as f64;
    for index in 0..geometry.temporal.audio_latent_frames {
        layout.positions.push(Position3D {
            temporal: cursor + f64::from(index),
            height: 0.0,
            width: low_width,
        });
    }
    for index in 0..geometry.temporal.audio_latent_frames {
        layout.positions.push(Position3D {
            temporal: cursor + f64::from(index),
            height: 0.0,
            width: high_width,
        });
    }
    layout.segments.push(LayoutSegment {
        begin: text_rows + condition_rows,
        end: text_rows + condition_rows + audio_rows,
        kind: SegmentKind::AudioTarget,
    });

    let mut time = cursor;
    for index in 0..geometry.temporal.video_latent_frames as usize {
        for position in &frame {
            layout.positions.push(Position3D { temporal: time, ..*position });
        }
        time += FRAME_RESCALE * f64::from(FRAMES_PER_TOKEN[index % FRAMES_PER_TOKEN.len()]);
    }
    layout.segments.push(LayoutSegment {
        begin: text_rows + condition_rows + audio_rows,
        end: layout.positions.len(),
        kind: SegmentKind::VideoTarget,
    });
    Ok(layout)
}

/// `BuildTextOnlyLayout`: `[text | audio | video]`.
pub fn build_text_only_layout(
    text_rows: usize,
    geometry: &GenerationGeometry,
) -> Result<PackedLayout> {
    build_layout(text_rows, geometry, &[])
}

/// `BuildKeyframeLayout`: keyframe anchors as extra leading video rows,
/// `[text | video condition | audio | video target]`. `anchor_temporal`
/// holds each anchor's f64 rotary time (packed order: first, then last);
/// every anchor takes one full target-canvas frame grid.
pub fn build_keyframe_layout(
    text_rows: usize,
    geometry: &GenerationGeometry,
    anchor_temporal: &[f64],
) -> Result<PackedLayout> {
    if anchor_temporal.is_empty() {
        return Err(invalid("MiniMax H3 keyframe layout requires an anchor"));
    }
    build_layout(text_rows, geometry, anchor_temporal)
}

/// numpy 2.5.x's `np.float64` summation (`loops_utils.h.src`,
/// `DOUBLE_pairwise_sum`): fewer than 8 elements accumulate sequentially from
/// -0.0; up to the 128-element block eight accumulators with the exact fold
/// tree and a sequential tail; longer inputs recurse on a split rounded down
/// to a multiple of 8. The FL2VA last-anchor rotary time is defined by this
/// order; a plain loop differs in the last ulp.
fn numpy_pairwise_sum(values: &[f64]) -> f64 {
    let n = values.len();
    if n < 8 {
        let mut res = -0.0;
        for &value in values {
            res += value;
        }
        return res;
    }
    if n <= 128 {
        let mut r = [0.0f64; 8];
        r.copy_from_slice(&values[..8]);
        let mut i = 8;
        while i + 8 <= n {
            for lane in 0..8 {
                r[lane] += values[i + lane];
            }
            i += 8;
        }
        let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        while i < n {
            res += values[i];
            i += 1;
        }
        return res;
    }
    let mut n2 = n / 2;
    n2 -= n2 % 8;
    numpy_pairwise_sum(&values[..n2]) + numpy_pairwise_sum(&values[n2..])
}

/// `KeyframeAnchorTimes`: the rotary times of the anchors given, in packed
/// order (first, then last); the last anchor's reproduces the reference's
/// numpy pairwise sum.
pub fn keyframe_anchor_times(
    text_rows: usize,
    video_latent_frames: i32,
    have_first: bool,
    have_last: bool,
) -> Result<Vec<f64>> {
    if !have_first && !have_last {
        return Ok(Vec::new());
    }
    if video_latent_frames < 2 || text_rows == 0 {
        return Err(invalid("invalid MiniMax H3 keyframe anchor geometry"));
    }
    let text_time = text_rows as f64;
    let mut anchors = Vec::with_capacity(2);
    if have_first {
        // The first anchor shares the generated frame zero's rotary time.
        anchors.push(text_time);
    }
    if have_last {
        // spans = ones(L) * (5/3); spans[o::5] *= (1,4,4,4,4)[o]; the anchor
        // sits one rescale unit before the pairwise sum of all spans.
        let mut spans = vec![FRAME_RESCALE; video_latent_frames as usize];
        for (offset, &factor) in FRAMES_PER_TOKEN.iter().enumerate() {
            for span in spans.iter_mut().skip(offset).step_by(FRAMES_PER_TOKEN.len()) {
                *span *= f64::from(factor);
            }
        }
        anchors.push((text_time + numpy_pairwise_sum(&spans)) - FRAME_RESCALE);
    }
    Ok(anchors)
}

/// `BuildModulationRowMap`: each packed row's modulation table row at
/// `step`; `text_tags` (empty: all text) marks keyframe vision rows.
pub fn build_modulation_row_map(
    time_rows: &TimeRowSchedule,
    step: i32,
    layout: &PackedLayout,
    text_tags: &[u8],
) -> Result<Vec<u32>> {
    if step < 0
        || step as usize >= time_rows.video_rows.len()
        || time_rows.video_rows.len() != time_rows.audio_rows.len()
        || layout.positions.is_empty()
        || (layout.segments.len() != 3 && layout.segments.len() != 4)
        || (!text_tags.is_empty() && text_tags.len() != layout.text_rows)
    {
        return Err(invalid("invalid MiniMax H3 modulation row-map arguments"));
    }
    let step = step as usize;
    let mut rows = vec![0u32; layout.rows()];
    let mut text_index = 0usize;
    for segment in &layout.segments {
        if segment.begin > segment.end || segment.end > rows.len() {
            return Err(invalid("MiniMax H3 layout has invalid segment bounds"));
        }
        let (time_row, modality) = match segment.kind {
            SegmentKind::Text => {
                let time_row = time_rows.video_rows[step];
                for row in &mut rows[segment.begin..segment.end] {
                    let tag = if text_tags.is_empty() {
                        1
                    } else {
                        // Gufo reads past the tags of a text segment longer
                        // than `text_rows`; that layout is refused here.
                        *text_tags.get(text_index).ok_or_else(|| {
                            invalid("MiniMax H3 text segment length changed unexpectedly")
                        })? as u32
                    };
                    if tag >= DIT_MODALITIES {
                        return Err(invalid("MiniMax H3 text tag is outside [0, 2]"));
                    }
                    *row = time_row * DIT_MODALITIES + tag;
                    text_index += 1;
                }
                continue;
            }
            SegmentKind::AudioTarget => (time_rows.audio_rows[step], 2),
            SegmentKind::VideoTarget => (time_rows.video_rows[step], 0),
            SegmentKind::VideoCondition => {
                if time_rows.condition_rows.len() != time_rows.video_rows.len() {
                    return Err(invalid("MiniMax H3 conditioned layout lacks a row schedule"));
                }
                (time_rows.condition_rows[step], 0)
            }
        };
        rows[segment.begin..segment.end].fill(time_row * DIT_MODALITIES + modality);
    }
    if text_index != layout.text_rows {
        return Err(invalid("MiniMax H3 text segment length changed unexpectedly"));
    }
    Ok(rows)
}

/// `PackedLayoutSha256`, lowercase hex.
pub fn packed_layout_sha256(layout: &PackedLayout) -> String {
    let mut bytes =
        Vec::with_capacity(128 + layout.segments.len() * 24 + layout.positions.len() * 24);
    let mut append = |value: u64| bytes.extend_from_slice(&value.to_le_bytes());
    append(layout.text_rows as u64);
    append(layout.audio_target_rows as u64);
    append(layout.video_target_rows as u64);
    // Gufo widens the int fields through uint64_t, which sign-extends.
    append(i64::from(layout.video_latent_frames) as u64);
    append(i64::from(layout.latent_height) as u64);
    append(i64::from(layout.latent_width) as u64);
    append(i64::from(layout.audio_latent_frames) as u64);
    append(layout.segments.len() as u64);
    for segment in &layout.segments {
        append(segment.begin as u64);
        append(segment.end as u64);
        append(u64::from(segment.kind as u8));
    }
    append(layout.positions.len() as u64);
    for position in &layout.positions {
        append(position.temporal.to_bits());
        append(position.height.to_bits());
        append(position.width.to_bits());
    }
    let mut message = b"gufo.minimax-h3-layout.v1".to_vec();
    message.extend_from_slice(&bytes);
    sha256_hex(&message)
}

/// `ModulationRowMapSha256`, lowercase hex.
pub fn modulation_row_map_sha256(rows: &[u32]) -> String {
    let mut bytes = Vec::with_capacity(32 + rows.len() * 4);
    bytes.extend_from_slice(b"gufo.minimax-h3-row-map.v1");
    bytes.extend_from_slice(&(rows.len() as u64).to_le_bytes());
    for row in rows {
        bytes.extend_from_slice(&row.to_le_bytes());
    }
    sha256_hex(&bytes)
}

/// The latent index of patch element `(channel, t, h + dh, w + dw)`.
fn video_index(channel: i32, t: i32, h: i32, w: i32, time: i32, height: i32, width: i32) -> usize {
    ((channel as usize * time as usize + t as usize) * height as usize + h as usize)
        * width as usize
        + w as usize
}

/// `PatchifyVideo`: a `[channels, time, height, width]` latent into packed
/// rows.
pub fn patchify_video(
    latent: &[f32],
    channels: i32,
    time: i32,
    height: i32,
    width: i32,
    rows: &mut [f32],
) -> Result<()> {
    match video_shape(channels, time, height, width) {
        Some(elements) if latent.len() == elements && rows.len() == elements => {}
        _ => return Err(invalid("invalid MiniMax H3 video patchify geometry")),
    }
    let mut output = 0;
    for t in 0..time {
        for h in (0..height).step_by(2) {
            for w in (0..width).step_by(2) {
                for channel in 0..channels {
                    for delta_h in 0..2 {
                        for delta_w in 0..2 {
                            rows[output] = latent[video_index(
                                channel,
                                t,
                                h + delta_h,
                                w + delta_w,
                                time,
                                height,
                                width,
                            )];
                            output += 1;
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

/// `UnpatchifyVideo`.
pub fn unpatchify_video(
    rows: &[f32],
    channels: i32,
    time: i32,
    height: i32,
    width: i32,
    latent: &mut [f32],
) -> Result<()> {
    match video_shape(channels, time, height, width) {
        Some(elements) if latent.len() == elements && rows.len() == elements => {}
        _ => return Err(invalid("invalid MiniMax H3 video unpatchify geometry")),
    }
    let mut input = 0;
    for t in 0..time {
        for h in (0..height).step_by(2) {
            for w in (0..width).step_by(2) {
                for channel in 0..channels {
                    for delta_h in 0..2 {
                        for delta_w in 0..2 {
                            latent[video_index(
                                channel,
                                t,
                                h + delta_h,
                                w + delta_w,
                                time,
                                height,
                                width,
                            )] = rows[input];
                            input += 1;
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

/// The element count of a `[channels, 2, time]` audio latent.
fn audio_shape(channels: i32, time: i32) -> Option<usize> {
    if channels < 1 || time < 1 {
        return None;
    }
    2usize.checked_mul(time as usize)?.checked_mul(channels as usize)
}

/// `PackAudio`: a `[channels, 2, time]` latent into packed rows (the two
/// streams one after the other, each `[time, channels]`).
pub fn pack_audio(latent: &[f32], channels: i32, time: i32, rows: &mut [f32]) -> Result<()> {
    match audio_shape(channels, time) {
        Some(elements) if latent.len() == elements && rows.len() == elements => {}
        _ => return Err(invalid("invalid MiniMax H3 audio pack geometry")),
    }
    let (channels, time) = (channels as usize, time as usize);
    let mut output = 0;
    for stream in 0..2 {
        for t in 0..time {
            for channel in 0..channels {
                rows[output] = latent[(channel * 2 + stream) * time + t];
                output += 1;
            }
        }
    }
    Ok(())
}

/// `UnpackAudio`.
pub fn unpack_audio(rows: &[f32], channels: i32, time: i32, latent: &mut [f32]) -> Result<()> {
    match audio_shape(channels, time) {
        Some(elements) if latent.len() == elements && rows.len() == elements => {}
        _ => return Err(invalid("invalid MiniMax H3 audio unpack geometry")),
    }
    let (channels, time) = (channels as usize, time as usize);
    let mut input = 0;
    for stream in 0..2 {
        for t in 0..time {
            for channel in 0..channels {
                latent[(channel * 2 + stream) * time + t] = rows[input];
                input += 1;
            }
        }
    }
    Ok(())
}

/// The request's noise stream (`NormalRng`): PCG32 with Box–Muller normals
/// in f64, as Gufo computes them.
#[derive(Debug, Clone, PartialEq)]
pub struct NormalRng {
    state: u64,
    increment: u64,
    spare: f32,
    has_spare: bool,
}

impl NormalRng {
    pub fn new(seed: u64) -> Self {
        let mut rng = Self { state: 0, increment: (seed << 1) | 1, spare: 0.0, has_spare: false };
        let _ = rng.next_u32();
        rng.state = rng.state.wrapping_add(seed ^ 0x9e37_79b9_7f4a_7c15);
        let _ = rng.next_u32();
        rng
    }

    pub fn next_u32(&mut self) -> u32 {
        let old_state = self.state;
        self.state = old_state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(self.increment);
        let shifted = (((old_state >> 18) ^ old_state) >> 27) as u32;
        let rotation = (old_state >> 59) as u32;
        shifted.rotate_right(rotation)
    }

    pub fn next_normal(&mut self) -> f32 {
        if self.has_spare {
            self.has_spare = false;
            return self.spare;
        }
        let uniform1 = (f64::from(self.next_u32()) + 1.0) / 4_294_967_297.0;
        let uniform2 = (f64::from(self.next_u32()) + 0.5) / 4_294_967_296.0;
        let radius = (-2.0 * uniform1.ln()).sqrt();
        let angle = 2.0 * std::f64::consts::PI * uniform2;
        self.spare = (radius * angle.sin()) as f32;
        self.has_spare = true;
        (radius * angle.cos()) as f32
    }

    pub fn fill(&mut self, output: &mut [f32]) {
        for value in output {
            *value = self.next_normal();
        }
    }
}

/// `InitialNoise`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct InitialNoise {
    pub video: Vec<f32>,
    pub audio: Vec<f32>,
    /// Keyframe augmentation noise: one tensor per anchor (the normalized
    /// latent's shape, `24 · latent_height · latent_width` elements), drawn
    /// from the request's stream before the video and audio noise, in packed
    /// order.
    pub conditions: Vec<Vec<f32>>,
}

/// `BuildInitialNoise`: `condition_elements` (empty for text-only requests)
/// sizes the anchors' augmentation noise.
pub fn build_initial_noise(
    seed: u64,
    condition_elements: &[usize],
    video_elements: usize,
    audio_channels: i32,
    audio_time: i32,
) -> Result<InitialNoise> {
    let audio_elements = match audio_shape(audio_channels, audio_time) {
        Some(elements) if video_elements != 0 && !condition_elements.contains(&0) => elements,
        _ => return Err(invalid("MiniMax H3 noise tensors must be non-empty")),
    };
    let allocate = |elements: usize| -> Result<Vec<f32>> {
        let mut values = Vec::new();
        values
            .try_reserve_exact(elements)
            .map_err(|_| Error::runtime("out of memory allocating MiniMax H3 initial noise"))?;
        values.resize(elements, 0.0);
        Ok(values)
    };
    let mut noise = InitialNoise {
        video: allocate(video_elements)?,
        audio: allocate(audio_elements)?,
        conditions: Vec::with_capacity(condition_elements.len()),
    };
    let mut audio_rows = allocate(audio_elements)?;
    for &elements in condition_elements {
        noise.conditions.push(allocate(elements)?);
    }
    // The request stream's order (reference before_denoise.py): one
    // augmentation tensor per keyframe in packed order, then video, then
    // audio; any other order shifts every later tensor.
    let mut rng = NormalRng::new(seed);
    for condition in &mut noise.conditions {
        rng.fill(condition);
    }
    rng.fill(&mut noise.video);
    rng.fill(&mut audio_rows);
    unpack_audio(&audio_rows, audio_channels, audio_time, &mut noise.audio)?;
    Ok(noise)
}

/// `EulerStepPlan`: one step of the Euler loop with velocity reuse.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EulerStepPlan {
    /// The step runs the model; otherwise it extrapolates.
    pub evaluate: bool,
    pub last_evaluated: i32,
    pub previous_evaluated: i32,
    pub video_sigma_from_timestep: f32,
    pub audio_sigma_from_timestep: f32,
    pub video_ratio: f32,
    pub audio_ratio: f32,
    pub video_extrapolation: f32,
    pub audio_extrapolation: f32,
}

impl Default for EulerStepPlan {
    fn default() -> Self {
        Self {
            evaluate: false,
            last_evaluated: -1,
            previous_evaluated: -1,
            video_sigma_from_timestep: 0.0,
            audio_sigma_from_timestep: 0.0,
            video_ratio: 0.0,
            audio_ratio: 0.0,
            video_extrapolation: 0.0,
            audio_extrapolation: 0.0,
        }
    }
}

/// `VelocityExtrapolationRatio`.
pub fn velocity_extrapolation_ratio(
    current_sigma: f32,
    last_sigma: f32,
    previous_sigma: f32,
    have_previous: bool,
) -> f32 {
    if !have_previous {
        return 0.0;
    }
    let denominator = last_sigma - previous_sigma;
    let ratio = if denominator != 0.0 { (current_sigma - last_sigma) / denominator } else { 0.0 };
    // std::clamp: a NaN passes through, as with f32::clamp.
    ratio.clamp(-2.0, 2.0)
}

/// `BuildReuseSelection`: 1 for the steps that evaluate.
pub fn build_reuse_selection(steps: i32, reuse_interval: i32) -> Result<Vec<u8>> {
    if !(1..=MAXIMUM_EVALUATIONS).contains(&steps) || !(1..=32).contains(&reuse_interval) {
        return Err(invalid("invalid MiniMax H3 denoiser reuse selection"));
    }
    Ok((0..steps)
        .map(|step| {
            u8::from(
                reuse_interval == 1 || step == 0 || step == steps - 1 || step % reuse_interval == 0,
            )
        })
        .collect())
}

/// `BuildEulerPlan`.
pub fn build_euler_plan(
    schedule: &SigmaSchedule,
    reuse_interval: i32,
) -> Result<Vec<EulerStepPlan>> {
    let steps = schedule.evaluations();
    if steps < 2 || schedule.audio.len() != schedule.video.len() {
        return Err(invalid("invalid MiniMax H3 schedule for Euler planning"));
    }
    let selected = build_reuse_selection(steps, reuse_interval)?;
    let (video, audio) = (&schedule.video, &schedule.audio);
    let mut plan = vec![EulerStepPlan::default(); steps as usize];
    let mut last_evaluated = -1i32;
    let mut previous_evaluated = -1i32;
    for (index, item) in plan.iter_mut().enumerate() {
        item.evaluate = selected[index] != 0;
        if item.evaluate {
            previous_evaluated = last_evaluated;
            last_evaluated = index as i32;
        }
        if last_evaluated < 0 {
            return Err(invalid("MiniMax H3 Euler plan does not evaluate step zero"));
        }
        item.last_evaluated = last_evaluated;
        item.previous_evaluated = previous_evaluated;
        let video_timestep = 1.0 - video[index];
        let audio_timestep = 1.0 - audio[index];
        item.video_sigma_from_timestep = 1.0 - video_timestep;
        item.audio_sigma_from_timestep = 1.0 - audio_timestep;
        item.video_ratio = video[index + 1] / video[index];
        item.audio_ratio = audio[index + 1] / audio[index];
        let usable = |value: f32| value.is_finite() && value > 0.0;
        let ratio = |value: f32| value.is_finite() && (0.0..1.0).contains(&value);
        if !usable(item.video_sigma_from_timestep)
            || !usable(item.audio_sigma_from_timestep)
            || !ratio(item.video_ratio)
            || !ratio(item.audio_ratio)
        {
            return Err(invalid("invalid MiniMax H3 Diffusers Euler coefficients"));
        }
        if !item.evaluate {
            let have_previous = previous_evaluated >= 0;
            let previous = |sigmas: &[f32]| {
                if have_previous { sigmas[previous_evaluated as usize] } else { 0.0 }
            };
            item.video_extrapolation = velocity_extrapolation_ratio(
                video[index],
                video[last_evaluated as usize],
                previous(video),
                have_previous,
            );
            item.audio_extrapolation = velocity_extrapolation_ratio(
                audio[index],
                audio[last_evaluated as usize],
                previous(audio),
                have_previous,
            );
        }
    }
    Ok(plan)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_half_even_is_pythons() {
        assert_eq!(
            [0.5, 1.5, 2.5, -0.5, -1.5, 2.4999, 2.5001].map(round_half_even),
            [0.0, 2.0, 2.0, -0.0, -2.0, 2.0, 3.0]
        );
    }

    #[test]
    fn numpy_pairwise_sum_folds_like_numpy() {
        // Fewer than 8: sequential from -0.0 (an empty sum keeps the sign).
        assert!(numpy_pairwise_sum(&[]).is_sign_negative());
        let values: Vec<f64> = (0..300).map(|index| f64::from(index) * 0.1).collect();
        // Up to 128: eight lanes folded as a tree, then the tail in order.
        let r = &values[..8];
        let tree = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        let expected = values[8..13].iter().fold(tree, |sum, value| sum + value);
        assert_eq!(numpy_pairwise_sum(&values[..13]).to_bits(), expected.to_bits());
        // Past 128 elements the split is rounded down to a multiple of 8.
        let split = 300 / 2 - (300 / 2) % 8;
        assert_eq!(
            numpy_pairwise_sum(&values).to_bits(),
            (numpy_pairwise_sum(&values[..split]) + numpy_pairwise_sum(&values[split..])).to_bits()
        );
    }
}
