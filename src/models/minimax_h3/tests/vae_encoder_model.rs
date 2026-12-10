//! The VisualVAE encoder and keyframe latents against the C++ build: every
//! `keyframe/<name>` stage of `cpp_keyframe_dump` (`tests/reference`) holds,
//! per keyframe (`first`, `last`), the canvas RGB, the encoder's ImageNet
//! input, its moments, the first tile's trace (`conv_in`, `down.0` to
//! `down.5`, `norm_out`, `pre_quant`, `moments`) and `EncodeKeyframeLatent`'s
//! normalized anchor; each must match bit for bit. Loads the encoder
//! (~1.5 GiB with its buffers) from `GUFO_H3_MODEL_ROOT`. Without it or
//! without a stage that ran the encoder the tests fail: a missing model or
//! fixture is not a pass.
//!
//! `cargo test --profile gpu-test -p gufo-minimax-h3 --features gpu,models
//! --test vae_encoder_model`

#![cfg(all(feature = "gpu", feature = "models"))]

mod dumps;

use std::sync::Mutex;

use dumps::{Stage, assert_bits_equal, inventory, stages};
use gufo_minimax_h3::CancelCheck;
use gufo_minimax_h3::conditioning::{PreparedKeyframe, encode_keyframe_latent};
use gufo_minimax_h3::video_vae::VideoVaeTelemetry;
use gufo_minimax_h3::video_vae_encoder::{VideoVaeEncoder, VideoVaeEncoderTrace};

static SERIAL: Mutex<()> = Mutex::new(());

/// The trace stages `EncodeKeyframeMoments` captures, in order.
const TRACE: [&str; 10] = [
    "conv_in",
    "down.0",
    "down.1",
    "down.2",
    "down.3",
    "down.4",
    "down.5",
    "norm_out",
    "pre_quant",
    "moments",
];

/// The dumped `keyframe/<name>` stages that ran the encoder.
fn keyframe_stages() -> Vec<(String, Stage)> {
    stages("keyframe", "that ran the VisualVAE encoder (value encoder/weight_bytes)", |stage| {
        stage.value("encoder/weight_bytes").is_some()
    })
}

/// The keyframes a stage encoded and its canvas (width, height).
fn keyframes(stage: &Stage) -> (Vec<&'static str>, i32, i32) {
    let canvas = stage.i32("canvas");
    let present = stage.u8("keyframes");
    let which = ["first", "last"]
        .into_iter()
        .zip(present)
        .filter_map(|(which, present)| (present != 0).then_some(which))
        .collect();
    (which, canvas[0], canvas[1])
}

#[test]
fn encoder_moments_and_trace_match_the_cpp_build() {
    let _serial = SERIAL.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let stages = keyframe_stages();
    let inventory = inventory();
    let mut telemetry = VideoVaeTelemetry::default();
    let mut encoder = VideoVaeEncoder::create(&inventory, CancelCheck::NONE, &mut telemetry)
        .expect("VideoVaeEncoder::create");
    for (name, stage) in &stages {
        let (which, width, height) = keyframes(stage);
        for keyframe in which {
            let prefix = format!("{name}/{keyframe}/");
            let pixels = stage.f32(&format!("{keyframe}/encoder_pixels"));
            let mut trace = VideoVaeEncoderTrace::default();
            let mut progress = Vec::new();
            let moments = encoder
                .encode_keyframe_moments(
                    &pixels,
                    height,
                    width,
                    CancelCheck::NONE,
                    Some(&mut trace),
                    &mut |completed, total| progress.push((completed, total)),
                    &mut telemetry,
                )
                .expect("EncodeKeyframeMoments");
            assert_bits_equal(
                &format!("{prefix}encoder_moments"),
                &moments,
                &stage.f32(&format!("{keyframe}/encoder_moments")),
            );
            assert_eq!(
                trace.stages.iter().map(|stage| stage.name.as_str()).collect::<Vec<_>>(),
                TRACE,
                "{prefix}"
            );
            for traced in &trace.stages {
                let key = format!("{keyframe}/encoder/{}", traced.name);
                assert_eq!(
                    stage.shape(&key),
                    [traced.channels as usize, traced.height as usize, traced.width as usize],
                    "{prefix}{}",
                    traced.name
                );
                assert_bits_equal(&format!("{name}/{key}"), &traced.values, &stage.f32(&key));
            }
            let moments_stage = trace.find("moments").expect("moments traced");
            assert_eq!(
                (trace.tile_height, trace.tile_width),
                (moments_stage.height, moments_stage.width)
            );
            let tiles = progress.last().map_or(0, |&(_, total)| total);
            assert_eq!(
                progress,
                (1..=tiles).map(|completed| (completed, tiles)).collect::<Vec<_>>()
            );
        }
        assert_eq!(
            encoder.weight_bytes() as i64,
            stage.int("encoder/weight_bytes"),
            "{name}: weight bytes"
        );
    }
}

#[test]
fn keyframe_latents_match_the_cpp_build() {
    let _serial = SERIAL.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let stages = keyframe_stages();
    let inventory = inventory();
    for (name, stage) in &stages {
        let (which, width, height) = keyframes(stage);
        for keyframe in which {
            let mut prepared = PreparedKeyframe {
                rgb: stage.u8(&format!("{keyframe}/rgb")),
                width,
                height,
                latent: Vec::new(),
            };
            let mut telemetry = VideoVaeTelemetry::default();
            encode_keyframe_latent(&inventory, &mut prepared, CancelCheck::NONE, &mut telemetry)
                .expect("EncodeKeyframeLatent");
            assert_bits_equal(
                &format!("{name}/{keyframe}/latent"),
                &prepared.latent,
                &stage.f32(&format!("{keyframe}/latent")),
            );
        }
    }
}
