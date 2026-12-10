//! The pipeline (`generate_text_video`): inventory, prompt and keyframe
//! encoding, denoising, the VisualVAE and AudioVAE decodes and the MP4, with
//! cancellation, progress, phase timings and peaks.
//!
//! Upstream: Gufo v0.40.0's `src/models/minimax_h3/generation.cpp` and
//! `generation.hpp` (the pipeline; presets and diagnostics are
//! [`crate::presets`] and [`crate::diagnostics`]).
//!
//! The phases run in Gufo's order and each component is dropped where Gufo
//! resets it, so at most one weight phase is resident at a time (the
//! denoiser before the VisualVAE loads, the VisualVAE before the AudioVAE).
//! Unlike Gufo, which hands back its telemetry only on success, the
//! caller's telemetry is filled as the phases complete, so a failed or
//! cancelled generation reports what ran.

use std::path::PathBuf;
use std::time::Instant;

use crate::audio_vae::{AudioVaeDecoder, AudioVaeTelemetry};
use crate::conditioning::{self, PreparedKeyframe};
use crate::denoiser::{
    AUDIO_LATENT_CHANNELS, DenoiserConditioning, DenoiserOptions, DenoiserSession,
    DenoiserTelemetry, VIDEO_LATENT_CHANNELS, VIDEO_PATCH_WIDTH,
};
use crate::diagnostics::{self, LatentManifestContext, quantize_rgb, sha256_hex};
use crate::image_processor;
use crate::media::{self, MediaMuxTelemetry, MediaVideoOptions};
use crate::presets::{
    GenerationParameters, resolve_keyframe_parameters, validate_generation_parameters,
};
use crate::prompt_encoder::{self, PromptEncoderOptions, PromptEncoderTelemetry};
use crate::runtime::{
    CancelCheck, Error, InspectionOptions, InspectionTelemetry, ModelInventory, Result,
};
use crate::sampling::{
    FRAMES_PER_SECOND, build_initial_noise, keyframe_anchor_times, patchify_video,
    resolve_generation_geometry,
};
use crate::tokenizer::{Tokenizer, TokenizerOptions};
use crate::video_vae::{self, VideoFrames, VideoVaeDecoder, VideoVaeOptions, VideoVaeTelemetry};

/// One generation (`GenerationRequest`). Gufo's empty paths are `None`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct GenerationRequest {
    pub model_root: PathBuf,
    /// `None` selects the embedded [`crate::SOURCE_MANIFEST`].
    pub source_manifest: Option<PathBuf>,
    pub output_path: Option<PathBuf>,
    pub frames_directory: Option<PathBuf>,
    pub latents_directory: Option<PathBuf>,
    pub prompt: String,
    pub seed: u64,
    pub parameters: GenerationParameters,
    /// FL2VA keyframe anchors; `None` keeps the text-only path. The
    /// packed-index-0 keyframe (the first, or a lone last) sets the canvas
    /// aspect ([`crate::presets::resolve_keyframe_parameters`]) with the
    /// preset as size budget and is stretched onto it; a follower is
    /// cover-cropped.
    pub first_frame_path: Option<PathBuf>,
    pub last_frame_path: Option<PathBuf>,
}

/// `GenerationTelemetry`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct GenerationTelemetry {
    pub inventory_ms: f64,
    pub tokenizer_ms: f64,
    pub prompt_ms: f64,
    pub denoiser_ms: f64,
    pub video_vae_ms: f64,
    pub first_preview_ms: f64,
    pub audio_vae_ms: f64,
    pub media_ms: f64,
    pub total_ms: f64,
    pub prompt_tokens: usize,
    /// The canvas generated: the preset's, or the one a geometry-anchor
    /// keyframe resolved.
    pub internal_width: i32,
    pub internal_height: i32,
    pub output_width: i32,
    pub output_height: i32,
    pub inventory: InspectionTelemetry,
    pub prompt_encoder: PromptEncoderTelemetry,
    pub denoiser: DenoiserTelemetry,
    pub video_vae: VideoVaeTelemetry,
    pub audio_vae: AudioVaeTelemetry,
    pub media: MediaMuxTelemetry,
}

/// Receives a phase's name and its completed and total steps
/// (`GenerationProgress`).
pub type GenerationProgress<'a> = &'a mut dyn FnMut(&str, i32, i32);

/// Milliseconds since `begin`.
fn since(begin: Instant) -> f64 {
    begin.elapsed().as_secs_f64() * 1000.0
}

/// `ToRgb24`: the frames quantized as the PPM dumps are.
fn to_rgb24(frames: &VideoFrames) -> Vec<u8> {
    frames.rgb.iter().map(|&value| quantize_rgb(value)).collect()
}

/// Little-endian bytes of BF16 bits, as Gufo hashes the embedding's memory.
fn u16_bytes(values: &[u16]) -> Vec<u8> {
    values.iter().flat_map(|value| value.to_le_bytes()).collect()
}

/// The request's checks before any model work (Gufo's first condition):
/// a model root, a prompt, valid parameters, an output for the parameters
/// and no cancellation yet.
fn check_request(request: &GenerationRequest, cancel: CancelCheck<'_>) -> Result<()> {
    let invalid = || Error::invalid("invalid MiniMax H3 text generation request");
    if request.model_root.as_os_str().is_empty() || request.prompt.is_empty() {
        return Err(invalid());
    }
    validate_generation_parameters(&request.parameters)?;
    let parameters = &request.parameters;
    if (parameters.mux && request.output_path.is_none())
        || (!parameters.mux && request.frames_directory.is_none())
        || cancel.is_cancelled()
    {
        return Err(invalid());
    }
    Ok(())
}

/// `GenerateTextVideo`: runs the request and writes the outputs it names.
/// `telemetry` holds what ran, also when the generation fails.
pub fn generate_text_video(
    request: &GenerationRequest,
    cancel: CancelCheck<'_>,
    progress: GenerationProgress<'_>,
    telemetry: &mut GenerationTelemetry,
) -> Result<()> {
    *telemetry = GenerationTelemetry::default();
    check_request(request, cancel)?;
    let conditioned = request.first_frame_path.is_some() || request.last_frame_path.is_some();
    // The geometry anchor (packed index 0: the first keyframe, or a lone
    // last one) selects the canvas before any model work, as the released
    // resize step does; the text-only path keeps the preset canvas.
    let mut parameters = request.parameters.clone();
    let first_image = request.first_frame_path.as_deref().map(conditioning::decode_keyframe);
    let first_image = first_image.transpose()?;
    let last_image = request.last_frame_path.as_deref().map(conditioning::decode_keyframe);
    let last_image = last_image.transpose()?;
    if let Some(anchor) = first_image.as_ref().or(last_image.as_ref()) {
        let width = i32::try_from(anchor.width).unwrap_or(i32::MAX);
        let height = i32::try_from(anchor.height).unwrap_or(i32::MAX);
        parameters = resolve_keyframe_parameters(&request.parameters, width, height)?;
        validate_generation_parameters(&parameters)?;
    }
    telemetry.internal_width = parameters.internal_width;
    telemetry.internal_height = parameters.internal_height;
    telemetry.output_width = parameters.output_width;
    telemetry.output_height = parameters.output_height;
    let total_begin = Instant::now();

    progress("inventory", 0, 1);
    let begin = Instant::now();
    let inventory = ModelInventory::inspect(
        &request.model_root,
        request.source_manifest.as_deref(),
        &InspectionOptions::default(),
    );
    telemetry.inventory_ms = since(begin);
    let inventory = inventory?;
    telemetry.inventory = *inventory.telemetry();
    progress("inventory", 1, 1);

    let begin = Instant::now();
    let tokenizer = Tokenizer::load(
        &request.model_root.join("FL2VA/tokenizer/tokenizer.json"),
        &TokenizerOptions::default(),
    )?;
    let tokens = tokenizer.encode_prompt(&request.prompt)?;
    if tokens.is_empty() {
        return Err(Error::invalid("MiniMax H3 prompt encodes to no tokens"));
    }
    telemetry.tokenizer_ms = since(begin);
    telemetry.prompt_tokens = tokens.len();

    progress("prompt", 0, 1);
    // Reference workflow order (modular_blocks_minimax_h3.py): resize onto
    // the canvas by the index rule, present keyframes to the prompt encoder,
    // then VisualVAE-encode. Anchor latents depend only on pixels (fixed
    // posterior seed), so their order against the prompt stream is
    // numerically neutral.
    let mut keyframes: Vec<PreparedKeyframe> = Vec::new();
    let (canvas_width, canvas_height) = (parameters.internal_width, parameters.internal_height);
    if let Some(image) = &first_image {
        keyframes.push(conditioning::prepare_keyframe(image, canvas_width, canvas_height, false)?);
    }
    if let Some(image) = &last_image {
        // A lone last keyframe is packed index 0: the released geometry
        // anchor stretches it (before_encoder.py), while a follower beside a
        // first keyframe takes the aspect-cover crop.
        let follower = !keyframes.is_empty();
        keyframes.push(conditioning::prepare_keyframe(
            image,
            canvas_width,
            canvas_height,
            follower,
        )?);
    }
    drop((first_image, last_image));
    let begin = Instant::now();
    let embedding = if keyframes.is_empty() {
        prompt_encoder::encode_prompt_layer50(
            &inventory,
            &tokens,
            &PromptEncoderOptions::default(),
            cancel,
            &mut telemetry.prompt_encoder,
        )?
    } else {
        let visions = keyframes
            .iter()
            .map(|keyframe| {
                image_processor::build_keyframe_vision(
                    &keyframe.rgb,
                    keyframe.width,
                    keyframe.height,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        prompt_encoder::encode_prompt_multimodal(
            &inventory,
            &tokenizer,
            &request.prompt,
            &visions,
            cancel,
            &mut telemetry.prompt_encoder,
        )?
    };
    telemetry.prompt_ms = since(begin);
    progress("prompt", 1, 1);

    let geometry = resolve_generation_geometry(
        parameters.internal_width,
        parameters.internal_height,
        parameters.frames,
    )?;
    let latent_height = geometry.latent_height as usize;
    let latent_width = geometry.latent_width as usize;
    let video_elements = VIDEO_LATENT_CHANNELS
        * geometry.temporal.video_latent_frames as usize
        * latent_height
        * latent_width;
    let audio_channels = AUDIO_LATENT_CHANNELS as i32;
    let mut condition_rows: Vec<f32> = Vec::new();
    let mut anchor_temporal: Vec<f64> = Vec::new();
    let mut noise = if !conditioned {
        build_initial_noise(
            request.seed,
            &[],
            video_elements,
            audio_channels,
            geometry.temporal.audio_latent_frames,
        )?
    } else {
        let latent_elements = video_vae::LATENT_CHANNELS as usize * latent_height * latent_width;
        let mut encoder_telemetry = VideoVaeTelemetry::default();
        for keyframe in &mut keyframes {
            conditioning::encode_keyframe_latent(
                &inventory,
                keyframe,
                cancel,
                &mut encoder_telemetry,
            )?;
        }
        // Request-stream consumption order (before_denoise.py): one
        // augmentation tensor per keyframe in packed order, then video, then
        // audio.
        let noise = build_initial_noise(
            request.seed,
            &vec![latent_elements; keyframes.len()],
            video_elements,
            audio_channels,
            geometry.temporal.audio_latent_frames,
        )?;
        let rows_per_keyframe = (latent_height / 2) * (latent_width / 2);
        for (keyframe, augmentation) in keyframes.iter().zip(&noise.conditions) {
            let mixed = conditioning::mix_keyframe_noise(keyframe, augmentation)?;
            let offset = condition_rows.len();
            condition_rows.resize(offset + rows_per_keyframe * VIDEO_PATCH_WIDTH, 0.0);
            patchify_video(
                &mixed,
                VIDEO_LATENT_CHANNELS as i32,
                1,
                geometry.latent_height,
                geometry.latent_width,
                &mut condition_rows[offset..],
            )?;
        }
        anchor_temporal = keyframe_anchor_times(
            embedding.tokens,
            geometry.temporal.video_latent_frames,
            request.first_frame_path.is_some(),
            request.last_frame_path.is_some(),
        )?;
        noise
    };
    drop(keyframes);

    let all_text;
    let tags = if embedding.tags.is_empty() {
        all_text = vec![1_u8; embedding.tokens];
        &all_text
    } else {
        &embedding.tags
    };
    // Each component is released at the end of its block, where Gufo resets
    // it, before the next one loads.
    {
        let mut denoiser = DenoiserSession::create(
            &inventory,
            &DenoiserOptions {
                geometry,
                evaluations: parameters.evaluations,
                text_rows: embedding.tokens,
                active_blocks: parameters.active_blocks,
                reuse_interval: parameters.reuse_interval,
                row_parallel_attention: parameters.row_parallel_attention,
                condition_video_rows: condition_rows.len() / VIDEO_PATCH_WIDTH,
            },
            &DenoiserConditioning {
                layer50: &embedding.values,
                tags,
                condition_rows: &condition_rows,
                anchor_temporal: &anchor_temporal,
            },
            cancel,
            &mut telemetry.denoiser,
        )?;
        let begin = Instant::now();
        denoiser.denoise(
            &mut noise.video,
            &mut noise.audio,
            cancel,
            &mut |completed, total| progress("denoiser", completed, total),
            &mut telemetry.denoiser,
        )?;
        telemetry.denoiser_ms = since(begin);
    }
    drop((condition_rows, anchor_temporal));

    if let Some(directory) = &request.latents_directory {
        progress("latents", 0, 1);
        let prompt_sha256 = sha256_hex(request.prompt.as_bytes());
        let conditioning_sha256 = sha256_hex(&u16_bytes(&embedding.values));
        let context = LatentManifestContext {
            parameters: &parameters,
            seed: request.seed,
            prompt_sha256: &prompt_sha256,
            conditioning_sha256: &conditioning_sha256,
        };
        diagnostics::write_latents(
            directory,
            &geometry,
            &noise.video,
            &noise.audio,
            Some(&context),
            cancel,
        )?;
        progress("latents", 1, 1);
    }

    let frames = {
        let begin = Instant::now();
        let mut video_decoder = VideoVaeDecoder::create(
            &inventory,
            &VideoVaeOptions { geometry },
            cancel,
            &mut telemetry.video_vae,
        )?;
        let mut video_progress = |completed, total| progress("video_vae", completed, total);
        let frames = if parameters.selected_frames.is_empty() {
            video_decoder.decode(
                &noise.video,
                cancel,
                &mut video_progress,
                &mut telemetry.video_vae,
            )?
        } else {
            video_decoder.decode_selected(
                &noise.video,
                &parameters.selected_frames,
                cancel,
                &mut video_progress,
                &mut telemetry.video_vae,
            )?
        };
        telemetry.video_vae_ms = since(begin);
        telemetry.first_preview_ms = since(total_begin);
        frames
    };

    if let Some(directory) = &request.frames_directory {
        diagnostics::write_diagnostic_frames(directory, &frames, cancel)?;
    }

    if parameters.decode_audio {
        let waveform = {
            let begin = Instant::now();
            let mut audio_decoder = AudioVaeDecoder::create(
                &inventory,
                geometry.temporal.audio_latent_frames,
                cancel,
                &mut telemetry.audio_vae,
            )?;
            let waveform = audio_decoder.decode(
                &noise.audio,
                cancel,
                &mut |completed, total| progress("audio_vae", completed, total),
                &mut telemetry.audio_vae,
            )?;
            telemetry.audio_vae_ms = since(begin);
            waveform
        };
        if parameters.mux {
            // Validation and the request check guarantee an output path.
            let Some(output) = &request.output_path else {
                return Err(Error::invalid("invalid MiniMax H3 text generation request"));
            };
            let begin = Instant::now();
            let rgb24 = to_rgb24(&frames);
            media::write_synchronized_mp4(
                output,
                &rgb24,
                i32::try_from(frames.frame_indices.len()).unwrap_or(i32::MAX),
                &MediaVideoOptions {
                    input_width: frames.width,
                    input_height: frames.height,
                    output_width: parameters.output_width,
                    output_height: parameters.output_height,
                    fps: FRAMES_PER_SECOND,
                },
                &waveform.pcm,
                waveform.samples,
                waveform.channels,
                waveform.sample_rate,
                cancel,
                &mut telemetry.media,
            )?;
            telemetry.media_ms = since(begin);
        }
    }
    telemetry.total_ms = since(total_begin);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::presets::resolve_generation_preset;

    fn request() -> GenerationRequest {
        GenerationRequest {
            model_root: PathBuf::from("/models/h3"),
            frames_directory: Some(PathBuf::from("frames")),
            prompt: "A fox".to_owned(),
            parameters: resolve_generation_preset("dev").unwrap(),
            ..GenerationRequest::default()
        }
    }

    #[test]
    fn requests_need_a_root_a_prompt_and_an_output() {
        let invalid = |request: &GenerationRequest| {
            let mut telemetry = GenerationTelemetry::default();
            let mut progress = |_: &str, _: i32, _: i32| panic!("no phase may start");
            let error =
                generate_text_video(request, CancelCheck::NONE, &mut progress, &mut telemetry)
                    .unwrap_err();
            assert_eq!(telemetry, GenerationTelemetry::default());
            error.message().to_owned()
        };
        // The checks before parameter validation; the rest need the
        // geometry (tests/generation.rs).
        let message = "invalid MiniMax H3 text generation request";
        assert_eq!(
            invalid(&GenerationRequest { model_root: PathBuf::new(), ..request() }),
            message
        );
        assert_eq!(invalid(&GenerationRequest { prompt: String::new(), ..request() }), message);
    }

    #[test]
    fn frames_quantize_for_the_muxer() {
        let frames = VideoFrames {
            width: 1,
            height: 1,
            frame_indices: vec![0],
            rgb: vec![0.5 / 255.0, 1.5 / 255.0, 1.0],
        };
        assert_eq!(to_rgb24(&frames), [0, 2, 255]);
        assert_eq!(u16_bytes(&[0x3f80, 0x0102]), [0x80, 0x3f, 0x02, 0x01]);
    }
}
