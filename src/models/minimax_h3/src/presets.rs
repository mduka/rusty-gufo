//! Presets (`exact`, `exact-1344x768`, `fast`, `aggressive`, `dev`) and
//! their overrides, durations snapped to the VAE frame grid at 24 fps, the
//! keyframe canvas (`ResolveKeyframeParameters`: aspect ratios 1:4 to 4:1,
//! at least 65,536 pixels), parameter validation and the parameters and
//! telemetry JSON. These replace the v0.28-era helpers of
//! `src/serving/src/video_model.rs`.
//!
//! Upstream: Gufo v0.40.0's `src/models/minimax_h3/generation.cpp` and
//! `generation.hpp` (presets, durations, keyframe canvas, validation,
//! reports).

use std::fmt::Write as _;

use crate::generation::GenerationTelemetry;
use crate::image_processor::VISION_MINIMUM_PIXELS;
use crate::runtime::{Error, Result};
use crate::sampling::{
    CANVAS_MULTIPLE, FRAMES_PER_SECOND, MAXIMUM_EVALUATIONS, MAXIMUM_FRAMES, align_frame_count,
    resolve_canvas_size, resolve_generation_geometry,
};
use crate::video_vae::resolve_video_vae_plan;

/// The parameters report's schema (`kH3GenerationSchema`).
pub const GENERATION_SCHEMA: &str = "gufo.minimax-h3-text-generation.v1";

/// The pinned checkpoint (`kModelRevision`).
pub(crate) const MODEL_REVISION: &str = "42ed227ee7df40d41602854ae760620d6eb651fe";
/// The pinned implementation reference, antirez/h3.c (`kReferenceRevision`).
pub(crate) const REFERENCE_REVISION: &str = "8974cc055ea9c02fcd14cc27dfda3e1027c05153";

/// `GenerationParameters`: the contract's parameters, field for field (Gufo
/// copies one struct into the other).
pub type GenerationParameters = gufo_ext_video::VideoParameters;

/// A preset's values; the flags keep their defaults unless given.
#[allow(clippy::too_many_arguments)]
fn preset(
    name: &str,
    internal: (i32, i32),
    output: (i32, i32),
    frames: i32,
    evaluations: i32,
    active_blocks: i32,
    reuse_interval: i32,
) -> GenerationParameters {
    GenerationParameters {
        preset: name.to_owned(),
        internal_width: internal.0,
        internal_height: internal.1,
        output_width: output.0,
        output_height: output.1,
        frames,
        evaluations,
        active_blocks,
        reuse_interval,
        ..GenerationParameters::default()
    }
}

/// `ResolveGenerationPreset`.
pub fn resolve_generation_preset(name: &str) -> Result<GenerationParameters> {
    Ok(match name {
        "exact" | "exact-512" => preset("exact-512", (512, 512), (512, 512), 22, 49, 50, 1),
        "exact-1344x768" | "fullres" => {
            preset("exact-1344x768", (1344, 768), (1344, 768), 124, 49, 50, 1)
        }
        "fast" | "fast-384" => preset("fast-384", (384, 384), (512, 512), 22, 19, 45, 2),
        "aggressive" | "aggressive-320" => {
            preset("aggressive-320", (320, 320), (512, 512), 22, 19, 40, 3)
        }
        "dev" | "development-256" => GenerationParameters {
            decode_audio: false,
            mux: false,
            selected_frames: vec![0, 11, 21],
            ..preset("development-256", (256, 256), (256, 256), 22, 4, 50, 1)
        },
        _ => {
            return Err(Error::invalid(
                "unknown MiniMax H3 preset; expected exact, exact-1344x768, fast, aggressive, \
                 or dev",
            ));
        }
    })
}

/// `std::from_chars` for a double: no leading `+` or whitespace, the whole
/// text consumed.
fn parse_double(text: &str) -> Option<f64> {
    if text.starts_with('+') {
        return None;
    }
    text.parse().ok()
}

/// `ResolveDurationFrames`: an HTTP duration at 24 fps, snapped upward to
/// the VAE frame grid; the aligned result must fit in 5 to 15 seconds, and
/// `"1"` selects the 22-frame diagnostic extension.
pub fn resolve_duration_frames(seconds: &str) -> Result<i32> {
    if let Some(duration) = parse_double(seconds).filter(|duration| duration.is_finite()) {
        if duration == 1.0 {
            return Ok(22);
        }
        if (5.0..=15.0).contains(&duration) {
            let frames = align_frame_count((duration * f64::from(FRAMES_PER_SECOND)).ceil() as i32);
            if frames <= MAXIMUM_FRAMES {
                return Ok(frames);
            }
        }
    }
    Err(Error::invalid(
        "MiniMax H3 seconds must be 1 (diagnostic) or 5..15 with 24-fps VAE alignment fitting \
         within 345 frames (14.375 seconds)",
    ))
}

/// `ResolveKeyframeParameters`: the canvas of a keyframe-conditioned
/// request by the released rule. The geometry anchor (packed index 0) sets
/// the aspect ratio, the preset's internal canvas the short edge and pixel
/// budget; a preset that upscales its output keeps that scale per axis
/// (rounded to even). Everything else is copied from `parameters`.
pub fn resolve_keyframe_parameters(
    parameters: &GenerationParameters,
    keyframe_width: i32,
    keyframe_height: i32,
) -> Result<GenerationParameters> {
    if parameters.internal_width < CANVAS_MULTIPLE
        || parameters.internal_height < CANVAS_MULTIPLE
        || parameters.output_width < 2
        || parameters.output_height < 2
        || keyframe_width <= 0
        || keyframe_height <= 0
    {
        return Err(Error::invalid("invalid MiniMax H3 keyframe canvas request"));
    }
    let short_edge = parameters.internal_width.min(parameters.internal_height);
    let budget = i64::from(parameters.internal_width) * i64::from(parameters.internal_height);
    let canvas = resolve_canvas_size(
        f64::from(keyframe_width),
        f64::from(keyframe_height),
        short_edge,
        budget,
    )?;
    // The released processor would upscale such a keyframe before the vision
    // tower; only the small `dev` budget and custom canvases reach this.
    if i64::from(canvas.width) * i64::from(canvas.height) < VISION_MINIMUM_PIXELS {
        return Err(Error::invalid(format!(
            "MiniMax H3 keyframe canvas {}x{} is below the 65536-pixel vision minimum; use a \
             larger preset or size, or a keyframe closer to square",
            canvas.width, canvas.height
        )));
    }
    let scale_axis = |value: i32, preset_output: i32, preset_internal: i32| {
        if preset_output == preset_internal {
            return value;
        }
        let scaled =
            f64::from(value) * f64::from(preset_output) / (2.0 * f64::from(preset_internal));
        // `std::lround`: half away from zero, as `f64::round`.
        (scaled.round() as i32).max(1) * 2
    };
    Ok(GenerationParameters {
        internal_width: canvas.width,
        internal_height: canvas.height,
        output_width: scale_axis(canvas.width, parameters.output_width, parameters.internal_width),
        output_height: scale_axis(
            canvas.height,
            parameters.output_height,
            parameters.internal_height,
        ),
        ..parameters.clone()
    })
}

/// `ValidateGenerationParameters`.
pub fn validate_generation_parameters(parameters: &GenerationParameters) -> Result<()> {
    if parameters.preset.is_empty()
        || parameters.output_width < 2
        || parameters.output_height < 2
        || (parameters.output_width & 1) != 0
        || (parameters.output_height & 1) != 0
        || parameters.evaluations < 2
        || parameters.evaluations > MAXIMUM_EVALUATIONS
        || !(3..=50).contains(&parameters.active_blocks)
        || !(1..=32).contains(&parameters.reuse_interval)
    {
        return Err(Error::invalid("invalid MiniMax H3 generation parameters"));
    }
    let geometry = resolve_generation_geometry(
        parameters.internal_width,
        parameters.internal_height,
        parameters.frames,
    )
    .map_err(|error| Error::invalid(error.message()))?;
    if geometry.temporal.frames != parameters.frames {
        return Err(Error::invalid("MiniMax H3 generation requires a legal frame count"));
    }
    resolve_video_vae_plan(&geometry).map_err(|error| {
        Error::invalid(if error.message().is_empty() {
            "MiniMax H3 generation requires decodable VisualVAE geometry"
        } else {
            error.message()
        })
    })?;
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

/// `EscapeJson`: quotes, backslashes and control characters escaped,
/// everything else byte for byte.
pub(crate) fn escape_json(value: &str) -> String {
    let mut output = String::with_capacity(value.len());
    for character in value.chars() {
        match character {
            '"' => output.push_str("\\\""),
            '\\' => output.push_str("\\\\"),
            '\u{8}' => output.push_str("\\b"),
            '\u{c}' => output.push_str("\\f"),
            '\n' => output.push_str("\\n"),
            '\r' => output.push_str("\\r"),
            '\t' => output.push_str("\\t"),
            control if u32::from(control) < 0x20 => {
                let _ = write!(output, "\\u{:04x}", u32::from(control));
            }
            other => output.push(other),
        }
    }
    output
}

/// The report's name for the attention kernel.
pub(crate) fn attention_kernel(row_parallel: bool) -> &'static str {
    if row_parallel { "row_parallel" } else { "scalar" }
}

/// `", "`-separated values.
fn join<T>(values: impl IntoIterator<Item = T>, format: impl Fn(T) -> String) -> String {
    values.into_iter().map(format).collect::<Vec<_>>().join(", ")
}

/// `GenerationParametersJson`.
pub fn generation_parameters_json(
    parameters: &GenerationParameters,
    seed: u64,
    prompt_sha256: &str,
) -> String {
    format!(
        "{{\n  \"schema\": \"{GENERATION_SCHEMA}\",\n  \"backend\": \"rocm-hip-gfx1151\",\n  \
         \"precision\": \"bf16-f32\",\n  \"model_repository\": \"MiniMaxAI/MiniMax-H3\",\n  \
         \"model_revision\": \"{MODEL_REVISION}\",\n  \"reference_repository\": \
         \"antirez/h3.c\",\n  \"reference_revision\": \"{REFERENCE_REVISION}\",\n  \"preset\": \
         \"{}\",\n  \"prompt_sha256\": \"{}\",\n  \"seed\": {seed},\n  \"internal_width\": {},\n  \
         \"internal_height\": {},\n  \"output_width\": {},\n  \"output_height\": {},\n  \"fps\": \
         {FRAMES_PER_SECOND},\n  \"frames\": {},\n  \"evaluations\": {},\n  \"active_blocks\": \
         {},\n  \"reuse_interval\": {},\n  \"attention_kernel\": \"{}\",\n  \"token_reduction\": \
         false,\n  \"decode_audio\": {},\n  \"mux\": {},\n  \"selected_frames\": [{}]\n}}\n",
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
        attention_kernel(parameters.row_parallel_attention),
        parameters.decode_audio,
        parameters.mux,
        join(&parameters.selected_frames, |frame| frame.to_string()),
    )
}

/// `GenerationTelemetryJson`: durations with three decimals
/// (`std::fixed`, `std::setprecision(3)`).
pub fn generation_telemetry_json(telemetry: &GenerationTelemetry) -> String {
    let prompt = &telemetry.prompt_encoder;
    let mut prompt_weight_bytes = 0_u64;
    let mut prompt_load_ms = 0.0;
    let mut prompt_prefetch_wait_ms = 0.0;
    let mut prompt_submit_ms = 0.0;
    let mut prompt_gpu_ms = 0.0;
    for layer in &prompt.layers {
        prompt_weight_bytes += layer.weight_bytes;
        prompt_load_ms += layer.load_ms;
        prompt_prefetch_wait_ms += layer.prefetch_wait_ms;
        prompt_submit_ms += layer.submit_ms;
        prompt_gpu_ms += layer.gpu_ms;
    }
    let milliseconds = |value: &f64| format!("{value:.3}");
    let layers = join(&prompt.layers, |layer| {
        format!(
            "{{\"layer\": {}, \"weight_bytes\": {}, \"load_ms\": {:.3}, \"prefetch_wait_ms\": \
             {:.3}, \"submit_ms\": {:.3}, \"gpu_ms\": {:.3}, \"dispatches\": {}}}",
            layer.layer,
            layer.weight_bytes,
            layer.load_ms,
            layer.prefetch_wait_ms,
            layer.submit_ms,
            layer.gpu_ms,
            layer.dispatches
        )
    });
    let denoiser = &telemetry.denoiser;
    let video_vae = &telemetry.video_vae;
    let audio_vae = &telemetry.audio_vae;
    let media = &telemetry.media;
    let inventory = &telemetry.inventory;
    let mut output = String::new();
    let _ = write!(
        output,
        "{{\n  \"schema\": \"gufo.minimax-h3-generation-telemetry.v1\",\n  \"prompt_tokens\": \
         {},\n  \"internal_width\": {},\n  \"internal_height\": {},\n  \"output_width\": {},\n  \
         \"output_height\": {},\n  \"inventory_ms\": {:.3},\n  \"inventory_json_bytes\": {},\n  \
         \"inventory_header_bytes\": {},\n  \"inventory_payload_bytes\": {},\n  \"tokenizer_ms\": \
         {:.3},\n  \"prompt_ms\": {:.3},\n  \"prompt_weight_bytes\": {prompt_weight_bytes},\n  \
         \"prompt_load_ms\": {prompt_load_ms:.3},\n  \"prompt_prefetch_wait_ms\": \
         {prompt_prefetch_wait_ms:.3},\n  \"prompt_submit_ms\": {prompt_submit_ms:.3},\n  \
         \"prompt_gpu_ms\": {prompt_gpu_ms:.3},\n  \"prompt_peak_device_bytes\": {},\n  \
         \"prompt_peak_registered_host_bytes\": {},\n  \
         \"prompt_live_registered_host_bytes_after\": {},\n  \"prompt_layers\": [{layers}],\n",
        telemetry.prompt_tokens,
        telemetry.internal_width,
        telemetry.internal_height,
        telemetry.output_width,
        telemetry.output_height,
        telemetry.inventory_ms,
        inventory.json_bytes_read,
        inventory.safetensors_header_bytes_read,
        inventory.payload_bytes_read,
        telemetry.tokenizer_ms,
        telemetry.prompt_ms,
        prompt.peak_device_bytes,
        prompt.peak_registered_host_bytes,
        prompt.live_registered_host_bytes_after,
    );
    let _ = write!(
        output,
        "  \"denoiser_ms\": {:.3},\n  \"denoiser_setup_ms\": {:.3},\n  \
         \"denoiser_text_refiner_ms\": {:.3},\n  \"denoiser_adaln_precompute_ms\": {:.3},\n  \
         \"denoiser_core_load_ms\": {:.3},\n  \"denoiser_sampler_ms\": {:.3},\n  \
         \"denoiser_evaluations\": {},\n  \"denoiser_forward_ms\": [{}],\n  \
         \"denoiser_core_weight_bytes\": {},\n  \"denoiser_persistent_bytes\": {},\n  \
         \"denoiser_scratch_bytes\": {},\n  \"denoiser_cumulative_allocation_bytes\": {},\n  \
         \"denoiser_core_gemm_plan_validations\": {},\n",
        telemetry.denoiser_ms,
        denoiser.setup_ms,
        denoiser.text_refiner_ms,
        denoiser.adaln_precompute_ms,
        denoiser.core_load_ms,
        denoiser.sampler_ms,
        denoiser.forward_ms.len(),
        join(&denoiser.forward_ms, milliseconds),
        denoiser.core_weight_bytes,
        denoiser.persistent_bytes,
        denoiser.scratch_bytes,
        denoiser.cumulative_allocation_bytes,
        denoiser.core_gemm_plan_validations,
    );
    let _ = write!(
        output,
        "  \"video_vae_ms\": {:.3},\n  \"video_vae_load_ms\": {:.3},\n  \"video_vae_decode_ms\": \
         {:.3},\n  \"video_vae_tile_ms\": [{}],\n  \"first_preview_ms\": {:.3},\n  \
         \"audio_vae_ms\": {:.3},\n  \"audio_vae_load_ms\": {:.3},\n  \"audio_vae_decode_ms\": \
         {:.3},\n  \"audio_vae_stage_ms\": [{}],\n  \"media_ms\": {:.3},\n  \
         \"media_maximum_audio_staging_bytes\": {},\n  \"media_child_status\": {},\n  \
         \"media_cancelled\": {},\n  \"total_ms\": {:.3},\n",
        telemetry.video_vae_ms,
        video_vae.load_ms,
        video_vae.decode_ms,
        join(&video_vae.tile_ms, milliseconds),
        telemetry.first_preview_ms,
        telemetry.audio_vae_ms,
        audio_vae.load_ms,
        audio_vae.decode_ms,
        join(&audio_vae.stage_ms, milliseconds),
        telemetry.media_ms,
        media.maximum_audio_staging_bytes,
        media.child_status,
        media.cancelled,
        telemetry.total_ms,
    );
    let _ = write!(
        output,
        "  \"peak_denoiser_bytes\": {},\n  \"peak_video_vae_bytes\": {},\n  \
         \"peak_audio_vae_bytes\": {},\n  \"prompt_dispatches\": {},\n  \"denoiser_dispatches\": \
         {},\n  \"denoiser_attention_kernel\": \"{}\",\n  \"video_vae_dispatches\": {},\n  \
         \"audio_vae_dispatches\": {},\n  \"media_video_bytes\": {},\n  \"media_audio_bytes\": \
         {},\n  \"minor_page_faults\": {},\n  \"major_page_faults\": {},\n  \"swap_bytes\": {}\n}}\n",
        denoiser.peak_live_bytes,
        video_vae.peak_live_bytes,
        audio_vae.peak_live_bytes,
        prompt.total_dispatches,
        denoiser.dispatches,
        attention_kernel(denoiser.row_parallel_attention),
        video_vae.dispatches,
        audio_vae.dispatches,
        media.video_bytes,
        media.audio_bytes,
        denoiser.minor_page_faults + video_vae.minor_page_faults + audio_vae.minor_page_faults,
        denoiser.major_page_faults + video_vae.major_page_faults + audio_vae.major_page_faults,
        denoiser.swap_bytes.max(video_vae.swap_bytes).max(audio_vae.swap_bytes),
    );
    output
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn json_escapes_as_gufo() {
        assert_eq!(escape_json("a\"b\\c\n\u{1}é"), "a\\\"b\\\\c\\n\\u0001é");
    }

    #[test]
    fn durations_parse_as_from_chars() {
        assert_eq!(parse_double("14.375"), Some(14.375));
        assert_eq!(parse_double("+5"), None);
        assert_eq!(parse_double(" 5"), None);
        assert_eq!(parse_double("5x"), None);
        assert!(resolve_duration_frames("+5").is_err());
        assert_eq!(resolve_duration_frames("1").unwrap(), 22);
        assert_eq!(resolve_duration_frames("1.0").unwrap(), 22);
    }

    #[test]
    fn presets_are_gufos() {
        let dev = resolve_generation_preset("development-256").unwrap();
        assert_eq!(dev.preset, "development-256");
        assert_eq!((dev.internal_width, dev.output_height, dev.evaluations), (256, 256, 4));
        assert!(!dev.mux && !dev.decode_audio && dev.row_parallel_attention);
        let fullres = resolve_generation_preset("fullres").unwrap();
        assert_eq!(fullres.preset, "exact-1344x768");
        assert!(fullres.mux && fullres.decode_audio && fullres.selected_frames.is_empty());
        let error = resolve_generation_preset("turbo").unwrap_err();
        assert_eq!(error.kind(), crate::runtime::ErrorKind::InvalidArgument);
    }
}
