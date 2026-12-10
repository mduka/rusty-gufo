//! The pipeline's host contracts (Gufo v0.40.0's
//! `tests/models/minimax_h3_generation_test.cpp`): durations on the 24 fps
//! VAE grid, the frozen presets, the parameters and telemetry reports, the
//! keyframe canvas, the request checks before any model work, and the
//! atomic frame and latent dumps. Gufo's gate-ranked block selection
//! (`TestGateRankedBlocks`) belongs to the denoiser's tests. No device.
//! cargo test -p gufo-minimax-h3 --test generation

#![allow(clippy::unwrap_used)]

use std::path::{Path, PathBuf};

use gufo_minimax_h3::CancelCheck;
use gufo_minimax_h3::denoiser::{AUDIO_LATENT_CHANNELS, AUDIO_TRACKS, VIDEO_LATENT_CHANNELS};
use gufo_minimax_h3::diagnostics::{write_diagnostic_frames, write_diagnostic_latents};
use gufo_minimax_h3::generation::{GenerationRequest, GenerationTelemetry, generate_text_video};
use gufo_minimax_h3::presets::{
    generation_parameters_json, generation_telemetry_json, resolve_duration_frames,
    resolve_generation_preset, resolve_keyframe_parameters, validate_generation_parameters,
};
use gufo_minimax_h3::prompt_encoder::PromptEncoderLayerTelemetry;
use gufo_minimax_h3::sampling::resolve_generation_geometry;
use gufo_minimax_h3::video_vae::VideoFrames;

const PROMPT_SHA256: &str = "df0ff96bcdb3a350f115cc39daaf0d7523814258890aa90c06fa784e3ad06169";

/// Whether `text` parses as a JSON object.
fn is_json_object(text: &str) -> bool {
    matches!(
        gufo_json::parse_value(text.as_bytes(), gufo_json::Limits::NONE),
        Ok(gufo_json::Value::Object(_))
    )
}

fn has_partial(target: &Path) -> bool {
    let parent = target.parent().filter(|parent| !parent.as_os_str().is_empty());
    let prefix = format!("{}.gufo-partial-", target.file_name().unwrap().to_string_lossy());
    std::fs::read_dir(parent.unwrap_or(Path::new(".")))
        .unwrap()
        .any(|entry| entry.unwrap().file_name().to_string_lossy().starts_with(&prefix))
}

fn synthetic_frames() -> VideoFrames {
    let mut rgb: Vec<f32> = (0..3 * 2 * 2 * 3).map(|index| (index % 13) as f32 / 12.0).collect();
    rgb[0] = 0.5 / 255.0;
    rgb[1] = 1.5 / 255.0;
    rgb[2] = 2.5 / 255.0;
    VideoFrames { width: 2, height: 2, frame_indices: vec![0, 11, 21], rgb }
}

#[test]
fn durations_use_the_official_24_fps_vae_grid() {
    // Expected frame counts from the pinned Diffusers align_num_frames rule.
    for (seconds, frames) in [
        ("1", 22),
        ("5", 124),
        ("6", 158),
        ("7", 175),
        ("8", 192),
        ("9", 226),
        ("10", 243),
        ("11", 277),
        ("12", 294),
        ("13", 328),
        ("14", 345),
        ("14.375", 345),
    ] {
        assert_eq!(resolve_duration_frames(seconds).unwrap(), frames, "{seconds}");
        let mut parameters = resolve_generation_preset("exact-1344x768").unwrap();
        parameters.frames = frames;
        validate_generation_parameters(&parameters).unwrap();
    }
    for seconds in ["", "0", "2", "4.99", "14.376", "15", "16", "nan", "inf", "5x"] {
        assert!(resolve_duration_frames(seconds).is_err(), "{seconds:?} is accepted");
    }
}

#[test]
fn presets_and_reports() {
    let exact = resolve_generation_preset("exact").unwrap();
    let fullres = resolve_generation_preset("exact-1344x768").unwrap();
    let fast = resolve_generation_preset("fast").unwrap();
    let aggressive = resolve_generation_preset("aggressive").unwrap();
    let dev = resolve_generation_preset("dev").unwrap();
    assert_eq!((exact.evaluations, exact.active_blocks, exact.reuse_interval), (49, 50, 1));
    assert_eq!(
        (
            fullres.internal_width,
            fullres.internal_height,
            fullres.frames,
            fullres.evaluations,
            fullres.active_blocks,
            fullres.reuse_interval
        ),
        (1344, 768, 124, 49, 50, 1)
    );
    assert_eq!(
        (fast.internal_width, fast.evaluations, fast.active_blocks, fast.reuse_interval),
        (384, 19, 45, 2)
    );
    assert_eq!(
        (
            aggressive.internal_width,
            aggressive.evaluations,
            aggressive.active_blocks,
            aggressive.reuse_interval
        ),
        (320, 19, 40, 3)
    );
    assert!(!dev.mux && !dev.decode_audio && dev.selected_frames == [0, 11, 21]);
    validate_generation_parameters(&dev).expect("the development preset is decodable");
    let mut too_short = dev.clone();
    too_short.frames = 5;
    too_short.selected_frames = vec![4];
    let error = validate_generation_parameters(&too_short).unwrap_err();
    assert!(error.message().contains("at least 22 aligned frames"), "{}", error.message());

    let report = generation_parameters_json(&fast, 42, PROMPT_SHA256);
    assert!(report.contains("gufo.minimax-h3-text-generation.v1"));
    assert!(report.contains("\"token_reduction\": false"));
    assert!(report.contains("\"attention_kernel\": \"row_parallel\""));
    assert!(report.contains("42ed227ee7df40d41602854ae760620d6eb651fe"));
    assert!(report.contains("8974cc055ea9c02fcd14cc27dfda3e1027c05153"));
    assert!(!report.contains("/var/"));
    assert!(is_json_object(&report), "{report}");

    let mut telemetry = GenerationTelemetry { prompt_tokens: 6, ..GenerationTelemetry::default() };
    telemetry.inventory.json_bytes_read = 10;
    telemetry.inventory.safetensors_header_bytes_read = 20;
    telemetry.prompt_encoder.layers.push(PromptEncoderLayerTelemetry {
        layer: 0,
        weight_bytes: 30,
        load_ms: 1.0,
        prefetch_wait_ms: 2.0,
        submit_ms: 3.0,
        gpu_ms: 4.0,
        dispatches: 17,
    });
    telemetry.denoiser.adaln_precompute_ms = 5.0;
    telemetry.denoiser.core_gemm_plan_validations = 4;
    telemetry.denoiser.setup_ms = 1234.5;
    telemetry.video_vae.tile_ms = vec![6.0];
    telemetry.audio_vae.stage_ms = vec![7.0];
    telemetry.first_preview_ms = 8.0;
    telemetry.denoiser.forward_ms = vec![12.5, 13.25];
    telemetry.denoiser.dispatches = 123;
    let json = generation_telemetry_json(&telemetry);
    assert!(is_json_object(&json), "{json}");
    for expected in [
        "\"denoiser_evaluations\": 2",
        "\"prompt_weight_bytes\": 30",
        "\"prompt_layers\": [{\"layer\": 0",
        "\"denoiser_adaln_precompute_ms\": 5.000",
        "\"denoiser_core_gemm_plan_validations\": 4",
        "\"denoiser_setup_ms\": 1234.500",
        "\"denoiser_attention_kernel\": \"row_parallel\"",
        "\"first_preview_ms\": 8.000",
    ] {
        assert!(json.contains(expected), "{expected} missing from {json}");
    }
}

/// The parameters and telemetry reports byte for byte as Gufo's streams
/// print them.
#[test]
fn reports_are_gufos_bytes() {
    let dev = resolve_generation_preset("dev").unwrap();
    assert_eq!(
        generation_parameters_json(&dev, 42, PROMPT_SHA256),
        "{\n  \"schema\": \"gufo.minimax-h3-text-generation.v1\",\n  \"backend\": \
         \"rocm-hip-gfx1151\",\n  \"precision\": \"bf16-f32\",\n  \"model_repository\": \
         \"MiniMaxAI/MiniMax-H3\",\n  \"model_revision\": \
         \"42ed227ee7df40d41602854ae760620d6eb651fe\",\n  \"reference_repository\": \
         \"antirez/h3.c\",\n  \"reference_revision\": \
         \"8974cc055ea9c02fcd14cc27dfda3e1027c05153\",\n  \"preset\": \"development-256\",\n  \
         \"prompt_sha256\": \
         \"df0ff96bcdb3a350f115cc39daaf0d7523814258890aa90c06fa784e3ad06169\",\n  \"seed\": \
         42,\n  \"internal_width\": 256,\n  \"internal_height\": 256,\n  \"output_width\": 256,\n  \
         \"output_height\": 256,\n  \"fps\": 24,\n  \"frames\": 22,\n  \"evaluations\": 4,\n  \
         \"active_blocks\": 50,\n  \"reuse_interval\": 1,\n  \"attention_kernel\": \
         \"row_parallel\",\n  \"token_reduction\": false,\n  \"decode_audio\": false,\n  \"mux\": \
         false,\n  \"selected_frames\": [0, 11, 21]\n}\n"
    );
    let mut telemetry = GenerationTelemetry::default();
    telemetry.denoiser.forward_ms = vec![12.5, 13.25];
    telemetry.video_vae.minor_page_faults = 2;
    telemetry.audio_vae.minor_page_faults = 3;
    telemetry.video_vae.swap_bytes = 9;
    let json = generation_telemetry_json(&telemetry);
    assert!(json.starts_with(
        "{\n  \"schema\": \"gufo.minimax-h3-generation-telemetry.v1\",\n  \"prompt_tokens\": 0,\n"
    ));
    assert!(json.contains("\n  \"prompt_layers\": [],\n  \"denoiser_ms\": 0.000,\n"));
    assert!(json.contains("\"denoiser_forward_ms\": [12.500, 13.250],\n"));
    assert!(json.contains("\"media_child_status\": -1,\n  \"media_cancelled\": false,\n"));
    assert!(json.ends_with(
        "\"minor_page_faults\": 5,\n  \"major_page_faults\": 0,\n  \"swap_bytes\": 9\n}\n"
    ));
}

#[test]
fn keyframe_canvas() {
    // A 1664x928 keyframe (aspect 1.79) takes its own aspect at each preset's
    // budget; the full-resolution preset matches the released rule (1376x768).
    for (preset, internal_width, internal_height, output_width, output_height) in [
        ("exact", 672, 384, 672, 384),
        ("exact-1344x768", 1376, 768, 1376, 768),
        ("fast", 512, 288, 682, 384),
        ("aggressive", 416, 224, 666, 358),
        ("dev", 352, 192, 352, 192),
    ] {
        let parameters = resolve_generation_preset(preset).unwrap();
        let resolved = resolve_keyframe_parameters(&parameters, 1664, 928).unwrap();
        assert_eq!(
            (resolved.internal_width, resolved.internal_height),
            (internal_width, internal_height),
            "keyframe aspect sets the internal canvas for {preset}"
        );
        assert_eq!(
            (resolved.output_width, resolved.output_height),
            (output_width, output_height),
            "keyframe canvas keeps the output scale for {preset}"
        );
        assert_eq!(
            (
                &resolved.preset,
                resolved.frames,
                resolved.evaluations,
                resolved.active_blocks,
                resolved.reuse_interval,
                resolved.mux,
                &resolved.selected_frames
            ),
            (
                &parameters.preset,
                parameters.frames,
                parameters.evaluations,
                parameters.active_blocks,
                parameters.reuse_interval,
                parameters.mux,
                &parameters.selected_frames
            ),
            "keyframe canvas changes only the geometry"
        );
        validate_generation_parameters(&resolved).unwrap();
    }
    let exact = resolve_generation_preset("exact").unwrap();
    let square = resolve_keyframe_parameters(&exact, 900, 900).unwrap();
    assert_eq!(
        (square.internal_width, square.internal_height, square.output_width, square.output_height),
        (512, 512, 512, 512)
    );
    let portrait = resolve_keyframe_parameters(&exact, 928, 1664).unwrap();
    assert_eq!((portrait.internal_width, portrait.internal_height), (384, 672));
    assert!(
        resolve_keyframe_parameters(&exact, 5000, 1000).is_err(),
        "keyframes beyond the released 4:1 aspect range are rejected"
    );
    // dev's 256x256 budget resolves a 3.7:1 keyframe to 480x128, which the
    // released processor would upscale before the vision tower.
    let dev = resolve_generation_preset("dev").unwrap();
    let error = resolve_keyframe_parameters(&dev, 1850, 500).unwrap_err();
    assert!(error.message().contains("below the 65536-pixel vision minimum"));
    assert!(resolve_keyframe_parameters(&dev, 0, 500).is_err());
}

/// Gufo's first check: a request without its output, or cancelled before it
/// starts, fails before any phase and leaves the telemetry empty.
#[test]
fn requests_fail_before_any_model_work() {
    let request = GenerationRequest {
        model_root: PathBuf::from("/models/h3"),
        frames_directory: Some(PathBuf::from("frames")),
        prompt: "A fox".to_owned(),
        parameters: resolve_generation_preset("dev").unwrap(),
        ..GenerationRequest::default()
    };
    let run = |request: &GenerationRequest, cancelled: bool| {
        let check = move || cancelled;
        let mut telemetry = GenerationTelemetry::default();
        let mut progress = |phase: &str, _: i32, _: i32| panic!("phase {phase} started");
        let error =
            generate_text_video(request, CancelCheck::new(&check), &mut progress, &mut telemetry)
                .unwrap_err();
        assert_eq!(telemetry, GenerationTelemetry::default());
        error.message().to_owned()
    };
    let invalid = "invalid MiniMax H3 text generation request";
    assert_eq!(run(&request, true), invalid);
    assert_eq!(
        run(&GenerationRequest { frames_directory: None, ..request.clone() }, false),
        invalid
    );
    let mut exact = request.clone();
    exact.parameters = resolve_generation_preset("exact").unwrap();
    assert_eq!(run(&exact, false), invalid);
    let mut malformed = request;
    malformed.parameters.reuse_interval = 0;
    assert_eq!(run(&malformed, false), "invalid MiniMax H3 generation parameters");
}

#[test]
fn atomic_frames() {
    let root = tempfile::tempdir().unwrap();
    let target = root.path().join("frames");
    let frames = synthetic_frames();
    let cancelled = || true;
    assert!(write_diagnostic_frames(&target, &frames, CancelCheck::new(&cancelled)).is_err());
    assert!(!target.exists() && !has_partial(&target), "cancelled publication left output");

    write_diagnostic_frames(&target, &frames, CancelCheck::NONE).unwrap();
    assert!(target.is_dir() && !has_partial(&target));
    for frame in &frames.frame_indices {
        let ppm = std::fs::read(target.join(format!("frame-{frame:04}.ppm"))).unwrap();
        assert_eq!(&ppm[..2], b"P6");
        assert_eq!(ppm.len(), "P6\n2 2\n255\n".len() + 12);
        if *frame == 0 {
            let payload = ppm.windows(5).position(|window| window == b"\n255\n").unwrap() + 5;
            assert_eq!(&ppm[payload..payload + 3], [0, 2, 2], "ties round to even");
        }
    }
    let error = write_diagnostic_frames(&target, &frames, CancelCheck::NONE).unwrap_err();
    assert_eq!(
        error.message(),
        "MiniMax H3 frame directory already exists; refusing to replace it"
    );
    assert!(target.is_dir() && !has_partial(&target), "existing output is preserved");
}

#[test]
fn atomic_latents() {
    let root = tempfile::tempdir().unwrap();
    let target = root.path().join("latents");
    let geometry = resolve_generation_geometry(32, 32, 22).unwrap();
    let video = vec![
        0.25_f32;
        VIDEO_LATENT_CHANNELS
            * geometry.temporal.video_latent_frames as usize
            * geometry.latent_height as usize
            * geometry.latent_width as usize
    ];
    let audio =
        vec![
            -0.5_f32;
            AUDIO_LATENT_CHANNELS * AUDIO_TRACKS * geometry.temporal.audio_latent_frames as usize
        ];
    let cancelled = || true;
    assert!(
        write_diagnostic_latents(&target, &geometry, &video, &audio, CancelCheck::new(&cancelled))
            .is_err()
    );
    assert!(!target.exists() && !has_partial(&target));
    write_diagnostic_latents(&target, &geometry, &video, &audio, CancelCheck::NONE).unwrap();
    assert_eq!(
        std::fs::metadata(target.join("video_final.f32")).unwrap().len(),
        (video.len() * 4) as u64
    );
    assert_eq!(
        std::fs::metadata(target.join("audio_final.f32")).unwrap().len(),
        (audio.len() * 4) as u64
    );
    let manifest = std::fs::read_to_string(target.join("manifest.json")).unwrap();
    assert!(is_json_object(&manifest), "{manifest}");
    assert!(manifest.contains("gufo.minimax-h3-final-latents.v1"));
    assert!(
        write_diagnostic_latents(&target, &geometry, &video, &audio, CancelCheck::NONE).is_err(),
        "an existing latent directory is replaced"
    );
    assert!(
        write_diagnostic_latents(
            &root.path().join("short"),
            &geometry,
            &video[1..],
            &audio,
            CancelCheck::NONE
        )
        .is_err()
    );
}
