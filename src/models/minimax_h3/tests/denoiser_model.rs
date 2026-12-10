//! The denoiser against the C++ build, bit for bit: each test replays a
//! `cpp_denoiser_dump` stage (`tests/reference/cpp_denoiser_dump.cpp`) from
//! its own inputs (layer 50, tags, parameters, geometry, initial noise and
//! keyframe anchors) and compares the refined text, block 0's modulation,
//! the layout's SHA-256 and row counts, `Forward(0)`'s velocities and the
//! final latents of `Denoise`. The stages are under
//! `$GUFO_MINIMAX_H3_FIXTURES/denoiser/` (default `target/minimax-h3`), the
//! checkpoint at `GUFO_H3_MODEL_ROOT`. Each test loads the whole DiT core
//! (~40 GiB), hence `#[ignore]`:
//!
//! cargo test --profile gpu-test -p gufo-minimax-h3 --features gpu,models \
//!   --test denoiser_model -- --ignored --test-threads 1
#![cfg(all(feature = "gpu", feature = "models"))]

use std::path::{Path, PathBuf};
use std::sync::Mutex;

use gufo_json::{Limits, Value, parse_value};
use gufo_minimax_h3::CancelCheck;
use gufo_minimax_h3::denoiser::{
    DenoiserConditioning, DenoiserOptions, DenoiserSession, DenoiserTelemetry,
    TEXT_CONDITION_WIDTH, VIDEO_PATCH_WIDTH,
};
use gufo_minimax_h3::runtime::{InspectionOptions, ModelInventory};
use gufo_minimax_h3::sampling::{GenerationGeometry, TemporalShape, packed_layout_sha256};

static SERIAL: Mutex<()> = Mutex::new(());

/// One recorded stage: its directory and `index.json`.
struct Stage {
    root: PathBuf,
    index: Value,
}

impl Stage {
    fn open(name: &str) -> Self {
        let root = std::env::var_os("GUFO_MINIMAX_H3_FIXTURES")
            .map_or_else(
                || Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../target/minimax-h3"),
                PathBuf::from,
            )
            .join("denoiser")
            .join(name);
        let path = root.join("index.json");
        let bytes = std::fs::read(&path).unwrap_or_else(|error| {
            panic!("{}: {error} (record it with cpp_denoiser_dump)", path.display())
        });
        let index = parse_value(&bytes, Limits::NONE).expect("index.json");
        Self { root, index }
    }

    fn bytes(&self, name: &str) -> Vec<u8> {
        let file = self
            .index
            .get("tensors")
            .and_then(|tensors| tensors.get(name))
            .and_then(|tensor| tensor.get("file"))
            .and_then(Value::as_str)
            .unwrap_or_else(|| panic!("{}: no tensor {name}", self.root.display()));
        std::fs::read(self.root.join(file)).unwrap_or_else(|error| panic!("{file}: {error}"))
    }

    fn u16s(&self, name: &str) -> Vec<u16> {
        self.bytes(name).as_chunks::<2>().0.iter().map(|b| u16::from_le_bytes(*b)).collect()
    }

    fn f32s(&self, name: &str) -> Vec<f32> {
        self.bytes(name).as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect()
    }

    fn i32s(&self, name: &str) -> Vec<i32> {
        self.bytes(name).as_chunks::<4>().0.iter().map(|b| i32::from_le_bytes(*b)).collect()
    }

    fn f64s(&self, name: &str) -> Vec<f64> {
        self.bytes(name).as_chunks::<8>().0.iter().map(|b| f64::from_le_bytes(*b)).collect()
    }

    fn value(&self, name: &str) -> &Value {
        self.index
            .get("values")
            .and_then(|values| values.get(name))
            .unwrap_or_else(|| panic!("{}: no value {name}", self.root.display()))
    }

    fn size(&self, name: &str) -> usize {
        self.value(name).as_number().expect(name).value() as usize
    }
}

/// Bit equality, reporting the first differing index, the count and the
/// largest absolute difference.
fn assert_bits_f32(name: &str, actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len(), "{name}: length");
    let differing: Vec<usize> =
        (0..actual.len()).filter(|&i| actual[i].to_bits() != expected[i].to_bits()).collect();
    if let Some(&first) = differing.first() {
        let largest =
            differing.iter().map(|&i| (actual[i] - expected[i]).abs()).fold(0.0f32, f32::max);
        panic!(
            "{name}: {} of {} values differ, first at {first} ({} vs {}), max |diff| {largest:e}",
            differing.len(),
            actual.len(),
            actual[first],
            expected[first]
        );
    }
}

fn bf16_value(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

fn assert_bits_bf16(name: &str, actual: &[u16], expected: &[u16]) {
    assert_eq!(actual.len(), expected.len(), "{name}: length");
    let differing: Vec<usize> = (0..actual.len()).filter(|&i| actual[i] != expected[i]).collect();
    if let Some(&first) = differing.first() {
        let largest = differing
            .iter()
            .map(|&i| (bf16_value(actual[i]) - bf16_value(expected[i])).abs())
            .fold(0.0f32, f32::max);
        panic!(
            "{name}: {} of {} values differ, first at {first} ({:#06x} vs {:#06x}), max |diff| {largest:e}",
            differing.len(),
            actual.len(),
            actual[first],
            expected[first]
        );
    }
}

fn inventory() -> ModelInventory {
    let root = std::env::var_os("GUFO_H3_MODEL_ROOT")
        .expect("GUFO_H3_MODEL_ROOT names the MiniMax-H3 checkpoint (FL2VA/...)");
    ModelInventory::inspect(Path::new(&root), None, &InspectionOptions::default())
        .expect("inspect the model root")
}

/// Replays stage `name`: creation, `Forward(0)` and, when recorded, the
/// whole `Denoise`.
fn replay(name: &str) {
    let _serial = SERIAL.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let stage = Stage::open(name);
    let layer50 = stage.u16s("layer50");
    let tags = stage.bytes("tags");
    let parameters = stage.i32s("parameters");
    let geometry = stage.i32s("geometry");
    let condition_rows = stage.f32s("condition_rows");
    let anchor_temporal = stage.f64s("anchor_temporal");
    assert_eq!((parameters.len(), geometry.len()), (9, 7), "parameters and geometry");
    let geometry = GenerationGeometry {
        width: geometry[0],
        height: geometry[1],
        latent_width: geometry[2],
        latent_height: geometry[3],
        temporal: TemporalShape {
            frames: geometry[4],
            video_latent_frames: geometry[5],
            audio_latent_frames: geometry[6],
        },
    };
    let options = DenoiserOptions {
        geometry,
        evaluations: parameters[5],
        text_rows: layer50.len() / TEXT_CONDITION_WIDTH,
        active_blocks: parameters[6],
        reuse_interval: parameters[7],
        row_parallel_attention: parameters[8] != 0,
        condition_video_rows: condition_rows.len() / VIDEO_PATCH_WIDTH,
    };
    let conditioning = DenoiserConditioning {
        layer50: &layer50,
        tags: &tags,
        condition_rows: &condition_rows,
        anchor_temporal: &anchor_temporal,
    };
    let inventory = inventory();
    let mut telemetry = DenoiserTelemetry::default();
    let mut session = DenoiserSession::create(
        &inventory,
        &options,
        &conditioning,
        CancelCheck::NONE,
        &mut telemetry,
    )
    .expect("DenoiserSession::create");

    let layout = session.layout();
    assert_eq!(
        packed_layout_sha256(layout),
        stage.value("layout_sha256").as_str().expect("layout_sha256")
    );
    assert_eq!(layout.rows(), stage.size("layout_rows"));
    assert_eq!(layout.text_rows, stage.size("text_rows"));
    assert_eq!(layout.audio_target_rows, stage.size("audio_target_rows"));
    assert_eq!(layout.video_target_rows, stage.size("video_target_rows"));
    assert_eq!(layout.video_condition_rows, stage.size("video_condition_rows"));
    assert_bits_f32("sigma_video", &session.schedule().video, &stage.f32s("sigma_video"));
    assert_bits_f32("sigma_audio", &session.schedule().audio, &stage.f32s("sigma_audio"));
    assert_bits_bf16("refined_text", session.refined_text(), &stage.u16s("refined_text"));
    assert_bits_bf16(
        "block0_modulation",
        session.block0_modulation(),
        &stage.u16s("block0_modulation"),
    );

    let mut video = stage.f32s("video_initial");
    let mut audio = stage.f32s("audio_initial");
    let mut forward = DenoiserTelemetry::default();
    let velocity =
        session.forward(0, &video, &audio, CancelCheck::NONE, &mut forward).expect("Forward(0)");
    assert!(forward.first_non_finite.is_empty(), "{}", forward.first_non_finite);
    assert_bits_f32("video_velocity_step0", &velocity.video, &stage.f32s("video_velocity_step0"));
    assert_bits_f32("audio_velocity_step0", &velocity.audio, &stage.f32s("audio_velocity_step0"));

    let recorded_denoise =
        stage.index.get("tensors").is_some_and(|tensors| tensors.get("video_final").is_some());
    if !recorded_denoise {
        return;
    }
    let mut steps = Vec::new();
    let mut denoise = DenoiserTelemetry::default();
    session
        .denoise(
            &mut video,
            &mut audio,
            CancelCheck::NONE,
            &mut |completed, total| steps.push((completed, total)),
            &mut denoise,
        )
        .expect("Denoise");
    let evaluations = options.evaluations;
    assert_eq!(steps, (1..=evaluations).map(|step| (step, evaluations)).collect::<Vec<_>>());
    assert!(denoise.first_non_finite.is_empty(), "{}", denoise.first_non_finite);
    // Forward(0) and the loop's evaluations, as the C++ session counts them.
    assert_eq!(denoise.forward_ms.len(), stage.f64s("denoise/forward_ms").len(), "evaluations");
    assert_bits_f32("video_final", &video, &stage.f32s("video_final"));
    assert_bits_f32("audio_final", &audio, &stage.f32s("audio_final"));
}

#[test]
#[ignore = "loads the 40 GiB DiT core; needs the denoiser/dev stage"]
fn dev_preset_matches_the_cpp_build() {
    replay("dev");
}

#[test]
#[ignore = "loads the 40 GiB DiT core; needs the denoiser/exact-3 stage"]
fn exact_512_with_three_evaluations_matches_the_cpp_build() {
    replay("exact-3");
}

#[test]
#[ignore = "loads the 40 GiB DiT core; needs the denoiser/fast stage"]
fn fast_preset_with_thinned_blocks_and_reuse_matches_the_cpp_build() {
    replay("fast");
}

#[test]
#[ignore = "loads the 40 GiB DiT core; needs the denoiser/dev-keyframe stage"]
fn keyframe_conditioned_dev_matches_the_cpp_build() {
    replay("dev-keyframe");
}
