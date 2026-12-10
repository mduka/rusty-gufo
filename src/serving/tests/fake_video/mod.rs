//! A video model for the service and API tests: Gufo v0.40.0's MiniMax H3
//! provider entries (`ResolveGenerationPreset`, `ResolveDurationFrames`,
//! `ValidateGenerationParameters` with the geometry and VisualVAE checks it
//! calls, `GenerationParametersJson`), which Gufo's serving tests take from
//! the registered provider, and a generation the test supplies. The real
//! model (`gufo_minimax_h3::MinimaxH3`) needs HIP and so stays out of these
//! tests, as hosted CI runs them.

#![allow(dead_code)]

use std::sync::Arc;

use gufo_core::text::{Error, Result};
use gufo_ext_video::{
    CancellationCheck, VideoError, VideoInfo, VideoModel, VideoParameters, VideoProgress,
    VideoRequest, VideoTelemetry,
};

pub const H3_GENERATION_SCHEMA: &str = "gufo.minimax-h3-text-generation.v1";
pub const H3_FRAMES_PER_SECOND: i32 = 24;
pub const H3_MAXIMUM_FRAMES: i32 = 345;
pub const H3_MAXIMUM_EVALUATIONS: i32 = 1000;
const H3_CANVAS_MULTIPLE: i32 = 32;
const H3_MAXIMUM_PIXELS: i64 = 1856 * 576;
const H3_VAE_SPATIAL_RATIO: i32 = 16;
const H3_VIDEO_VAE_CHUNK_LATENTS: i32 = 7;
const H3_VIDEO_VAE_CHUNK_STRIDE: i32 = 5;
const H3_VIDEO_VAE_FRAME_STRIDE: i32 = 17;
const MODEL_REVISION: &str = "42ed227ee7df40d41602854ae760620d6eb651fe";
const REFERENCE_REVISION: &str = "8974cc055ea9c02fcd14cc27dfda3e1027c05153";

/// A generation: the request, the host's check and progress.
pub type Generate = Box<
    dyn Fn(
            &VideoRequest,
            CancellationCheck<'_>,
            VideoProgress<'_>,
        ) -> std::result::Result<VideoTelemetry, VideoError>
        + Send
        + Sync,
>;

/// The MiniMax H3 provider with a supplied generation.
pub struct FakeVideoModel {
    info: VideoInfo,
    generate: Generate,
}

impl FakeVideoModel {
    pub fn new(generate: Generate) -> Arc<Self> {
        Arc::new(Self {
            info: VideoInfo { model_id: "minimax-h3".into(), aliases: Vec::new() },
            generate,
        })
    }

    /// A model whose generation always fails (the API tests' services are
    /// never asked to generate, or must not).
    pub fn failing() -> Arc<Self> {
        Self::new(Box::new(|_, _, _| Err(VideoError::Failed(Error::runtime("no generation")))))
    }
}

impl VideoModel for FakeVideoModel {
    fn info(&self) -> &VideoInfo {
        &self.info
    }

    fn resolve_preset(&self, name: &str) -> Result<VideoParameters> {
        resolve_generation_preset(name)
    }

    fn resolve_duration_frames(&self, seconds: &str) -> Result<i32> {
        resolve_duration_frames(seconds)
    }

    fn validate_parameters(&self, parameters: &VideoParameters) -> Result<()> {
        validate_generation_parameters(parameters)
    }

    fn parameters_json(
        &self,
        parameters: &VideoParameters,
        seed: u64,
        prompt_sha256: &str,
    ) -> String {
        generation_parameters_json(parameters, seed, prompt_sha256)
    }

    fn telemetry_json(&self, telemetry: &VideoTelemetry) -> String {
        if telemetry.extra_json.is_empty() {
            format!("{{\"prompt_tokens\": {}}}\n", telemetry.prompt_tokens)
        } else {
            telemetry.extra_json.clone()
        }
    }

    fn generate(
        &self,
        request: &VideoRequest,
        is_cancelled: CancellationCheck<'_>,
        progress: VideoProgress<'_>,
    ) -> std::result::Result<VideoTelemetry, VideoError> {
        (self.generate)(request, is_cancelled, progress)
    }
}

/// `AlignFrameCount`: at least 5 and congruent to 5 modulo 17.
pub fn align_frame_count(requested_frames: i32) -> i32 {
    let mut value = requested_frames.max(5);
    let remainder = (value - 5).rem_euclid(17);
    if remainder != 0 {
        value += 17 - remainder;
    }
    value
}

fn video_latent_frame_count(frame_count: i32) -> i32 {
    if frame_count <= 5 { 2 } else { ((frame_count - 5) / 17) * 5 + 2 }
}

/// Spellings Rust parses but `std::from_chars` of a finite value does not.
fn is_special(text: &str) -> bool {
    let lower = text.to_ascii_lowercase();
    lower.contains("inf") || lower.contains("nan")
}

/// `ResolveDurationFrames`: `1` selects the 22-frame diagnostic extension;
/// 5..15 seconds at 24 fps snap upward to the VAE frame grid and must fit in
/// 345 frames.
pub fn resolve_duration_frames(seconds: &str) -> Result<i32> {
    // `std::from_chars` accepts neither a sign prefix nor whitespace.
    let parsed = if seconds.starts_with('+') || seconds.trim() != seconds {
        None
    } else {
        seconds.parse::<f64>().ok()
    };
    if let Some(duration) = parsed.filter(|d| d.is_finite() && !is_special(seconds)) {
        if duration == 1.0 {
            return Ok(22);
        }
        if (5.0..=15.0).contains(&duration) {
            let frames =
                align_frame_count((duration * f64::from(H3_FRAMES_PER_SECOND)).ceil() as i32);
            if frames <= H3_MAXIMUM_FRAMES {
                return Ok(frames);
            }
        }
    }
    Err(Error::invalid(
        "MiniMax H3 seconds must be 1 (diagnostic) or 5..15 with 24-fps VAE alignment fitting \
         within 345 frames (14.375 seconds)",
    ))
}

/// `ResolveGenerationPreset`.
pub fn resolve_generation_preset(name: &str) -> Result<VideoParameters> {
    let square =
        |preset: &str, internal: i32, output: i32, evaluations, active_blocks, reuse_interval| {
            VideoParameters {
                preset: preset.into(),
                internal_width: internal,
                internal_height: internal,
                output_width: output,
                output_height: output,
                frames: 22,
                evaluations,
                active_blocks,
                reuse_interval,
                ..VideoParameters::default()
            }
        };
    Ok(match name {
        "exact" | "exact-512" => square("exact-512", 512, 512, 49, 50, 1),
        "exact-1344x768" | "fullres" => VideoParameters {
            preset: "exact-1344x768".into(),
            internal_width: 1344,
            internal_height: 768,
            output_width: 1344,
            output_height: 768,
            frames: 124,
            evaluations: 49,
            active_blocks: 50,
            reuse_interval: 1,
            ..VideoParameters::default()
        },
        "fast" | "fast-384" => square("fast-384", 384, 512, 19, 45, 2),
        "aggressive" | "aggressive-320" => square("aggressive-320", 320, 512, 19, 40, 3),
        "dev" | "development-256" => VideoParameters {
            decode_audio: false,
            mux: false,
            selected_frames: vec![0, 11, 21],
            ..square("development-256", 256, 256, 4, 50, 1)
        },
        _ => {
            return Err(Error::invalid(
                "unknown MiniMax H3 preset; expected exact, exact-1344x768, fast, aggressive, or \
                 dev",
            ));
        }
    })
}

struct Geometry {
    width: i32,
    height: i32,
    latent_width: i32,
    latent_height: i32,
    frames: i32,
    video_latent_frames: i32,
}

/// `ResolveGenerationGeometry`, without the audio latent count.
fn resolve_generation_geometry(width: i32, height: i32, requested_frames: i32) -> Result<Geometry> {
    if width < H3_CANVAS_MULTIPLE
        || height < H3_CANVAS_MULTIPLE
        || width % H3_CANVAS_MULTIPLE != 0
        || height % H3_CANVAS_MULTIPLE != 0
    {
        return Err(Error::invalid(
            "MiniMax H3 width and height must be multiples of 32 and at least 32",
        ));
    }
    if i64::from(width) * i64::from(height) > H3_MAXIMUM_PIXELS {
        return Err(Error::invalid(
            "MiniMax H3 canvas exceeds the largest canvas of the released 768*1344 rule \
             (1856x576 pixels)",
        ));
    }
    if !(5..=H3_MAXIMUM_FRAMES).contains(&requested_frames) {
        return Err(Error::invalid(
            "MiniMax H3 requested frame count must be in the released 5..345 range",
        ));
    }
    let frames = align_frame_count(requested_frames);
    if frames > H3_MAXIMUM_FRAMES {
        return Err(Error::invalid(
            "MiniMax H3 aligned frame count exceeds the released 15-second limit (345 aligned \
             frames)",
        ));
    }
    Ok(Geometry {
        width,
        height,
        latent_width: width / H3_VAE_SPATIAL_RATIO,
        latent_height: height / H3_VAE_SPATIAL_RATIO,
        frames,
        video_latent_frames: video_latent_frame_count(frames),
    })
}

/// The checks of `ResolveVideoVaePlan` that can reject a geometry.
fn check_video_vae_plan(geometry: &Geometry) -> Result<()> {
    let latent_time = geometry.video_latent_frames;
    if latent_time < H3_VIDEO_VAE_CHUNK_LATENTS {
        return Err(Error::invalid(
            "MiniMax H3 VisualVAE decoding requires at least 22 aligned frames",
        ));
    }
    if geometry.width < 1
        || geometry.height < 1
        || geometry.latent_width < 1
        || geometry.latent_height < 1
        || geometry.width != geometry.latent_width * H3_VAE_SPATIAL_RATIO
        || geometry.height != geometry.latent_height * H3_VAE_SPATIAL_RATIO
        || (latent_time - 2) % H3_VIDEO_VAE_CHUNK_STRIDE != 0
    {
        return Err(Error::invalid("invalid MiniMax H3 VisualVAE geometry"));
    }
    let chunks = (latent_time - 2) / H3_VIDEO_VAE_CHUNK_STRIDE;
    if chunks * H3_VIDEO_VAE_FRAME_STRIDE + 5 != geometry.frames {
        return Err(Error::invalid("MiniMax H3 VisualVAE temporal geometry differs from output"));
    }
    for extent in [geometry.height, geometry.width] {
        if extent < 1 || extent % H3_VAE_SPATIAL_RATIO != 0 {
            return Err(Error::invalid("MiniMax H3 VisualVAE extent must be a multiple of 16"));
        }
    }
    Ok(())
}

/// `ValidateGenerationParameters`.
pub fn validate_generation_parameters(parameters: &VideoParameters) -> Result<()> {
    if parameters.preset.is_empty()
        || parameters.output_width < 2
        || parameters.output_height < 2
        || parameters.output_width & 1 != 0
        || parameters.output_height & 1 != 0
        || parameters.evaluations < 2
        || parameters.evaluations > H3_MAXIMUM_EVALUATIONS
        || !(3..=50).contains(&parameters.active_blocks)
        || !(1..=32).contains(&parameters.reuse_interval)
    {
        return Err(Error::invalid("invalid MiniMax H3 generation parameters"));
    }
    let geometry = resolve_generation_geometry(
        parameters.internal_width,
        parameters.internal_height,
        parameters.frames,
    )?;
    if geometry.frames != parameters.frames {
        return Err(Error::invalid("MiniMax H3 generation requires a legal frame count"));
    }
    check_video_vae_plan(&geometry)?;
    let mut previous = -1;
    for &frame in &parameters.selected_frames {
        if frame <= previous || frame < 0 || frame >= parameters.frames {
            return Err(Error::invalid(
                "MiniMax H3 selected frames must be increasing and in range",
            ));
        }
        previous = frame;
    }
    if parameters.mux && (!parameters.decode_audio || !parameters.selected_frames.is_empty()) {
        return Err(Error::invalid("MiniMax H3 MP4 output requires audio and every video frame"));
    }
    Ok(())
}

/// `EscapeJson` of the H3 writers.
fn escape_json(value: &str) -> String {
    let mut output = String::with_capacity(value.len());
    for c in value.chars() {
        match c {
            '"' => output.push_str("\\\""),
            '\\' => output.push_str("\\\\"),
            '\u{8}' => output.push_str("\\b"),
            '\u{c}' => output.push_str("\\f"),
            '\n' => output.push_str("\\n"),
            '\r' => output.push_str("\\r"),
            '\t' => output.push_str("\\t"),
            c if (c as u32) < 0x20 => output.push_str(&format!("\\u{:04x}", c as u32)),
            c => output.push(c),
        }
    }
    output
}

/// `GenerationParametersJson`.
pub fn generation_parameters_json(
    parameters: &VideoParameters,
    seed: u64,
    prompt_sha256: &str,
) -> String {
    let selected: Vec<String> = parameters.selected_frames.iter().map(|f| f.to_string()).collect();
    format!(
        "{{\n  \"schema\": \"{H3_GENERATION_SCHEMA}\",\n  \"backend\": \"rocm-hip-gfx1151\",\n  \
         \"precision\": \"bf16-f32\",\n  \"model_repository\": \"MiniMaxAI/MiniMax-H3\",\n  \
         \"model_revision\": \"{MODEL_REVISION}\",\n  \"reference_repository\": \"antirez/h3.c\",\n  \
         \"reference_revision\": \"{REFERENCE_REVISION}\",\n  \"preset\": \"{}\",\n  \
         \"prompt_sha256\": \"{}\",\n  \"seed\": {seed},\n  \"internal_width\": {},\n  \
         \"internal_height\": {},\n  \"output_width\": {},\n  \"output_height\": {},\n  \
         \"fps\": {H3_FRAMES_PER_SECOND},\n  \"frames\": {},\n  \"evaluations\": {},\n  \
         \"active_blocks\": {},\n  \"reuse_interval\": {},\n  \"attention_kernel\": \"{}\",\n  \
         \"token_reduction\": false,\n  \"decode_audio\": {},\n  \"mux\": {},\n  \
         \"selected_frames\": [{}]\n}}\n",
        escape_json(&parameters.preset),
        escape_json(prompt_sha256),
        parameters.internal_width,
        parameters.internal_height,
        parameters.output_width,
        parameters.output_height,
        parameters.frames,
        parameters.evaluations,
        parameters.active_blocks,
        parameters.reuse_interval,
        if parameters.row_parallel_attention { "row_parallel" } else { "scalar" },
        parameters.decode_audio,
        parameters.mux,
        selected.join(", "),
    )
}
