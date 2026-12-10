//! WP6's host functions against the C++ host dump, byte for byte: the stage
//! `host/` that `tests/reference/cpp_host_dump.cpp` writes into
//! `GUFO_MINIMAX_H3_FIXTURES` (default `target/minimax-h3`) from Gufo
//! v0.40.0. Compared here: the preset aliases, parameters, selected frames,
//! validity and parameters reports; `keyframe_parameters/`; `misc/duration`;
//! `misc/parameters_json_scalar`; `misc/telemetry_json*`; and
//! `misc/diagnostic` (the PPM frames and the latents' manifest). No device
//! and no weights; the dump is a local fixture like the weights, hence the
//! `models` feature.
//! cargo test -p gufo-minimax-h3 --features models --test host_dump_pipeline

#![cfg(feature = "models")]
#![allow(clippy::unwrap_used)]

use std::path::PathBuf;

use gufo_json::{Limits, Value, parse_value};
use gufo_minimax_h3::CancelCheck;
use gufo_minimax_h3::denoiser::{AUDIO_LATENT_CHANNELS, AUDIO_TRACKS, VIDEO_LATENT_CHANNELS};
use gufo_minimax_h3::diagnostics::{write_diagnostic_frames, write_diagnostic_latents};
use gufo_minimax_h3::generation::GenerationTelemetry;
use gufo_minimax_h3::presets::{
    generation_parameters_json, generation_telemetry_json, resolve_duration_frames,
    resolve_generation_preset, resolve_keyframe_parameters, validate_generation_parameters,
};
use gufo_minimax_h3::prompt_encoder::PromptEncoderLayerTelemetry;
use gufo_minimax_h3::sampling::resolve_generation_geometry;
use gufo_minimax_h3::video_vae::VideoFrames;
use sha2::{Digest as _, Sha256};

/// `kPresets` of the dump, by the names it resolves them with.
const PRESETS: [&str; 5] = ["exact", "exact-1344x768", "fast", "aggressive", "dev"];
/// The dump's prompt (`kDevPrompt`).
const DEV_PROMPT: &str = "A red fox walking through snow";

fn fixtures() -> PathBuf {
    std::env::var_os("GUFO_MINIMAX_H3_FIXTURES").map_or_else(
        || PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../target/minimax-h3"),
        PathBuf::from,
    )
}

fn hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes).iter().map(|byte| format!("{byte:02x}")).collect()
}

/// The host stage: its index and raw tensors.
struct Dump {
    dir: PathBuf,
    index: Value,
}

impl Dump {
    fn open() -> Self {
        let dir = fixtures().join("host");
        let path = dir.join("index.json");
        let text = std::fs::read(&path).unwrap_or_else(|error| {
            panic!(
                "{}: {error}; set GUFO_MINIMAX_H3_FIXTURES to the MiniMax H3 reference dumps \
                 (tests/reference/cpp_host_dump)",
                path.display()
            )
        });
        let index = parse_value(&text, Limits::NONE).unwrap();
        assert_eq!(index.get("stage").and_then(Value::as_str), Some("host"));
        Self { dir, index }
    }

    fn value(&self, name: &str) -> &Value {
        self.index
            .get("values")
            .and_then(|values| values.get(name))
            .unwrap_or_else(|| panic!("dump value {name} is missing"))
    }

    fn string(&self, name: &str) -> &str {
        self.value(name).as_str().unwrap_or_else(|| panic!("dump value {name} is no string"))
    }

    /// The bytes of tensor `name` after checking its dtype, size and SHA-256.
    fn bytes(&self, name: &str, dtype: &str) -> Vec<u8> {
        let entry = self
            .index
            .get("tensors")
            .and_then(|tensors| tensors.get(name))
            .unwrap_or_else(|| panic!("dump tensor {name} is missing"));
        assert_eq!(entry.get("dtype").and_then(Value::as_str), Some(dtype), "{name}");
        let file = entry.get("file").and_then(Value::as_str).unwrap();
        let bytes = std::fs::read(self.dir.join(file)).unwrap();
        assert_eq!(Some(hex(&bytes).as_str()), entry.get("sha256").and_then(Value::as_str));
        bytes
    }

    fn text(&self, name: &str) -> String {
        String::from_utf8(self.bytes(name, "u8")).unwrap()
    }

    fn i32s(&self, name: &str) -> Vec<i32> {
        let bytes = self.bytes(name, "i32");
        bytes.as_chunks::<4>().0.iter().map(|word| i32::from_le_bytes(*word)).collect()
    }
}

/// A resolution as the dump records it: the value, or `error: <message>`.
fn outcome<T>(result: gufo_minimax_h3::Result<T>, show: impl FnOnce(T) -> String) -> String {
    match result {
        Ok(value) => show(value),
        Err(error) => format!("error: {}", error.message()),
    }
}

#[test]
fn preset_aliases_and_parameters() {
    let dump = Dump::open();
    let names = PRESETS.iter().chain(&[
        "exact-512",
        "fullres",
        "fast-384",
        "aggressive-320",
        "development-256",
        "nope",
        "",
    ]);
    for name in names {
        let resolved = outcome(resolve_generation_preset(name), |parameters| parameters.preset);
        assert_eq!(resolved, dump.string(&format!("preset/alias/{name}")), "alias {name:?}");
    }
    for name in PRESETS {
        let parameters = resolve_generation_preset(name).unwrap();
        let prefix = format!("preset/{}/", parameters.preset);
        let values = [
            parameters.internal_width,
            parameters.internal_height,
            parameters.output_width,
            parameters.output_height,
            parameters.frames,
            parameters.evaluations,
            parameters.active_blocks,
            parameters.reuse_interval,
            i32::from(parameters.row_parallel_attention),
            i32::from(parameters.decode_audio),
            i32::from(parameters.mux),
        ];
        assert_eq!(values.as_slice(), dump.i32s(&format!("{prefix}parameters")), "{name}");
        assert_eq!(parameters.selected_frames, dump.i32s(&format!("{prefix}selected_frames")));
        assert_eq!(
            generation_parameters_json(&parameters, 42, &hex(DEV_PROMPT.as_bytes())),
            dump.text(&format!("{prefix}parameters_json")),
            "{name} parameters report"
        );
    }
}

#[test]
fn presets_are_valid_as_in_the_cpp_dump() {
    let dump = Dump::open();
    for name in PRESETS {
        let parameters = resolve_generation_preset(name).unwrap();
        let valid = dump.value(&format!("preset/{}/valid", parameters.preset)).as_bool();
        assert_eq!(Some(validate_generation_parameters(&parameters).is_ok()), valid, "{name}");
    }
}

#[test]
fn keyframe_parameters_match_the_cpp_dump() {
    let dump = Dump::open();
    let sizes = [
        (512, 512),
        (1664, 928),
        (928, 1664),
        (1024, 256),
        (256, 1024),
        (1000, 999),
        (300, 1300),
        (1920, 1080),
        (1, 1),
        (4000, 1001),
    ];
    let mut validity = Vec::new();
    for name in PRESETS {
        let preset = resolve_generation_preset(name).unwrap();
        for (width, height) in sizes {
            let key = format!("keyframe_parameters/{}/{width}x{height}", preset.preset);
            let expected = dump.value(&key);
            match resolve_keyframe_parameters(&preset, width, height) {
                Err(error) => {
                    assert_eq!(
                        Some(format!("error: {}", error.message()).as_str()),
                        expected.as_str(),
                        "{key}"
                    );
                }
                Ok(resolved) => {
                    let expected =
                        expected.as_array().unwrap_or_else(|| panic!("{key}: {expected:?}"));
                    let numbers: Vec<i32> = expected[..4]
                        .iter()
                        .map(|value| value.as_number().unwrap().value() as i32)
                        .collect();
                    assert_eq!(
                        numbers,
                        [
                            resolved.internal_width,
                            resolved.internal_height,
                            resolved.output_width,
                            resolved.output_height
                        ],
                        "{key}"
                    );
                    validity.push((key, resolved, expected[4].as_bool()));
                }
            }
        }
    }
    // The canvases first, then whether each is a legal generation.
    for (key, resolved, expected) in validity {
        let valid = validate_generation_parameters(&resolved).is_ok();
        assert_eq!(expected, Some(valid), "{key} validity");
    }
}

#[test]
fn durations_match_the_cpp_dump() {
    let dump = Dump::open();
    for seconds in [
        "1", "5", "5.0", "6", "10", "14.375", "14.4", "15", "4.99", "0", "-5", "abc", "", "nan",
        "1e1", " 5", "5 ",
    ] {
        let frames = outcome(resolve_duration_frames(seconds), |frames| frames.to_string());
        assert_eq!(frames, dump.string(&format!("misc/duration/{seconds}")), "{seconds:?}");
    }
}

#[test]
fn reports_match_the_cpp_dump() {
    let dump = Dump::open();
    for name in PRESETS {
        let mut parameters = resolve_generation_preset(name).unwrap();
        parameters.row_parallel_attention = false;
        assert_eq!(
            generation_parameters_json(&parameters, 1 << 63, "quote\"back\\slash"),
            dump.text(&format!("misc/parameters_json_scalar/{}", parameters.preset)),
            "{name}"
        );
    }
    assert_eq!(
        generation_telemetry_json(&GenerationTelemetry::default()),
        dump.text("misc/telemetry_json_default")
    );

    let mut telemetry = GenerationTelemetry {
        inventory_ms: 1.5,
        tokenizer_ms: 2.25,
        prompt_ms: 3000.125,
        denoiser_ms: 45000.5,
        video_vae_ms: 7000.75,
        first_preview_ms: 56000.0,
        audio_vae_ms: 800.5,
        media_ms: 120.25,
        total_ms: 60000.0,
        prompt_tokens: 6,
        internal_width: 256,
        internal_height: 256,
        output_width: 256,
        output_height: 256,
        ..GenerationTelemetry::default()
    };
    let inventory = &mut telemetry.inventory;
    inventory.json_bytes_read = 11;
    inventory.safetensors_header_bytes_read = 12;
    inventory.payload_bytes_read = 13;
    inventory.mapped_bytes = 14;
    inventory.device_bytes = 15;
    let layer = |layer, weight_bytes, load_ms, prefetch_wait_ms, submit_ms, gpu_ms| {
        PromptEncoderLayerTelemetry {
            layer,
            weight_bytes,
            load_ms,
            prefetch_wait_ms,
            submit_ms,
            gpu_ms,
            dispatches: 17,
        }
    };
    let prompt = &mut telemetry.prompt_encoder;
    prompt.layers = vec![layer(0, 1000, 1.0, 0.5, 0.25, 2.0), layer(1, 1001, 1.5, 0.0, 0.125, 2.5)];
    prompt.embedding_weight_bytes = 21;
    prompt.activation_bytes = 22;
    prompt.peak_device_bytes = 23;
    prompt.peak_registered_host_bytes = 24;
    prompt.live_registered_host_bytes_after = 25;
    prompt.total_dispatches = 34;
    let denoiser = &mut telemetry.denoiser;
    denoiser.setup_ms = 1.0;
    denoiser.text_refiner_ms = 2.0;
    denoiser.adaln_precompute_ms = 3.0;
    denoiser.core_load_ms = 4.0;
    denoiser.forward_ms = vec![5.0, 6.5, 7.25];
    denoiser.sampler_ms = 8.0;
    denoiser.core_weight_bytes = 31;
    denoiser.persistent_bytes = 32;
    denoiser.scratch_bytes = 33;
    denoiser.peak_live_bytes = 34;
    denoiser.cumulative_allocation_bytes = 35;
    denoiser.core_gemm_plan_validations = 4;
    denoiser.minor_page_faults = 36;
    denoiser.major_page_faults = 37;
    denoiser.swap_bytes = 0;
    denoiser.dispatches = 38;
    denoiser.scratch_address = 0x1000;
    denoiser.row_parallel_attention = true;
    let video = &mut telemetry.video_vae;
    video.load_ms = 1.0;
    video.tile_ms = vec![2.0, 3.0];
    video.decode_ms = 5.0;
    video.weight_bytes = 41;
    video.persistent_bytes = 42;
    video.scratch_bytes = 43;
    video.peak_live_bytes = 44;
    video.cumulative_allocation_bytes = 45;
    video.minor_page_faults = 46;
    video.major_page_faults = 47;
    video.swap_bytes = 48;
    video.dispatches = 49;
    video.scratch_address = 0x2000;
    video.first_non_finite = "tile 1 \"x\"".to_owned();
    let audio = &mut telemetry.audio_vae;
    audio.load_ms = 1.0;
    audio.stage_ms = vec![0.5, 0.25];
    audio.decode_ms = 2.0;
    audio.weight_bytes = 51;
    audio.persistent_bytes = 52;
    audio.scratch_bytes = 53;
    audio.peak_live_bytes = 54;
    audio.cumulative_allocation_bytes = 55;
    audio.minor_page_faults = 56;
    audio.major_page_faults = 57;
    audio.swap_bytes = 58;
    audio.dispatches = 59;
    audio.scratch_address = 0x3000;
    let ours = generation_telemetry_json(&telemetry);
    let theirs = dump.text("misc/telemetry_json");
    if ours != theirs {
        let line = ours.lines().zip(theirs.lines()).position(|(a, b)| a != b);
        panic!(
            "telemetry differs at line {line:?}: {:?} vs C++ {:?}",
            line.and_then(|line| ours.lines().nth(line)),
            line.and_then(|line| theirs.lines().nth(line))
        );
    }
}

#[test]
fn diagnostics_match_the_cpp_dump() {
    let dump = Dump::open();
    // Covers clamping, NaN, exact halves and round-half-to-even.
    let values = [
        -0.5,
        0.0,
        0.5 / 255.0,
        1.5 / 255.0,
        0.25,
        0.5,
        1.0,
        1.25,
        f32::NAN,
        127.5 / 255.0,
        2.5 / 255.0,
    ];
    let frames = VideoFrames {
        width: 5,
        height: 3,
        frame_indices: vec![0, 11, 21],
        rgb: (0..3 * 5 * 3 * 3).map(|index| values[index % values.len()]).collect(),
    };
    let rgb = dump.bytes("misc/diagnostic/rgb", "f32");
    let ours: Vec<u8> = frames.rgb.iter().flat_map(|value| value.to_le_bytes()).collect();
    assert_eq!(ours, rgb, "the dump's frame values");
    let directory = tempfile::tempdir().unwrap();
    let frames_directory = directory.path().join("diagnostic_frames");
    write_diagnostic_frames(&frames_directory, &frames, CancelCheck::NONE).unwrap();
    let mut names: Vec<String> = std::fs::read_dir(&frames_directory)
        .unwrap()
        .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    names.sort();
    assert_eq!(names, ["frame-0000.ppm", "frame-0011.ppm", "frame-0021.ppm"]);
    for name in names {
        assert_eq!(
            std::fs::read(frames_directory.join(&name)).unwrap(),
            dump.bytes(&format!("misc/diagnostic/frames/{name}"), "u8"),
            "{name}"
        );
    }

    let geometry = resolve_generation_geometry(32, 32, 5).unwrap();
    let video_elements = VIDEO_LATENT_CHANNELS
        * geometry.temporal.video_latent_frames as usize
        * geometry.latent_height as usize
        * geometry.latent_width as usize;
    let video: Vec<f32> = (0..video_elements).map(|index| index as f32 * 0.5).collect();
    let audio: Vec<f32> =
        (0..AUDIO_LATENT_CHANNELS * AUDIO_TRACKS * geometry.temporal.audio_latent_frames as usize)
            .map(|index| -(index as f32) * 0.25)
            .collect();
    let latents_directory = directory.path().join("diagnostic_latents");
    write_diagnostic_latents(&latents_directory, &geometry, &video, &audio, CancelCheck::NONE)
        .unwrap();
    assert_eq!(
        std::fs::read_to_string(latents_directory.join("manifest.json")).unwrap(),
        dump.text("misc/diagnostic/latents_manifest")
    );
}
