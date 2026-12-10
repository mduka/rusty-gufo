//! The VisualVAE decoder against the C++ build: every `vae/<name>` stage of
//! `tests/reference/cpp_vae_dump` under `$GUFO_MINIMAX_H3_FIXTURES` (default
//! the workspace's `target/minimax-h3`) is decoded again from the final
//! latents it read (`video_final.f32` in its `LATENTS_DIR` argument or in
//! `denoiser/<name>`, checked against the stage's SHA-256), with the stage's
//! geometry: `Decode` against `video_full` and `DecodeSelected` against
//! `video_selected`, F32 frames bit for bit. Loads the ~9.7 GiB VisualVAE from `GUFO_H3_MODEL_ROOT`, so it is
//! ignored by default:
//!
//! ```sh
//! cargo test --profile gpu-test -p gufo-minimax-h3 --features gpu,models \
//!     --test video_vae_model -- --ignored
//! ```
//!
//! A missing checkpoint or missing stages fail the test: a missing model is
//! not a pass.

#![cfg(all(feature = "gpu", feature = "models"))]
#![allow(clippy::unwrap_used, clippy::expect_used)]

mod dumps;

use std::sync::Mutex;

use dumps::{bits_mismatch, inventory, root, stages};
use gufo_minimax_h3::CancelCheck;
use gufo_minimax_h3::video_vae::{
    VideoFrames, VideoVaeDecoder, VideoVaeOptions, VideoVaeTelemetry,
};

/// One VisualVAE at a time.
static SERIAL: Mutex<()> = Mutex::new(());

/// Bit equality of `actual` with the stage's frames and their indices.
fn compare(case: &str, actual: &VideoFrames, expected: &[f32], indices: &[i32]) -> Option<String> {
    if actual.frame_indices != indices {
        return Some(format!("{case}: frame indices {:?}, C++ {indices:?}", actual.frame_indices));
    }
    bits_mismatch(case, &actual.rgb, expected)
}

#[test]
#[ignore = "loads the ~9.7 GiB VisualVAE; needs cpp_vae_dump stages"]
fn decodes_the_cpp_vae_dump_stages_bit_for_bit() {
    let _serial = SERIAL.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let stages = stages("vae", "with video_full or video_selected", |stage| {
        stage.has("video_full") || stage.has("video_selected")
    });
    let inventory = inventory();
    let mut failures = Vec::new();
    for (name, stage) in &stages {
        let has_full = stage.has("video_full");
        let has_selected = stage.has("video_selected");
        let geometry = stage.geometry("geometry");
        let latent = stage.hashed_input(
            "video_final.f32",
            "latents/video_sha256",
            4,
            &[root().join("denoiser").join(name)],
        );
        let mut telemetry = VideoVaeTelemetry::default();
        let mut decoder = VideoVaeDecoder::create(
            &inventory,
            &VideoVaeOptions { geometry },
            CancelCheck::NONE,
            &mut telemetry,
        )
        .unwrap_or_else(|error| panic!("{name}: create: {error}"));
        if has_full {
            let indices = stage.i32("video_full_indices");
            let mut telemetry = VideoVaeTelemetry::default();
            let frames = decoder
                .decode(&latent, CancelCheck::NONE, &mut |_, _| {}, &mut telemetry)
                .unwrap_or_else(|error| panic!("{name}: decode: {error}"));
            failures.extend(compare(
                &format!("{name} Decode"),
                &frames,
                &stage.f32("video_full"),
                &indices,
            ));
        }
        if has_selected {
            let indices = stage.i32("video_selected_indices");
            let mut telemetry = VideoVaeTelemetry::default();
            let frames = decoder
                .decode_selected(
                    &latent,
                    &indices,
                    CancelCheck::NONE,
                    &mut |_, _| {},
                    &mut telemetry,
                )
                .unwrap_or_else(|error| panic!("{name}: decode_selected: {error}"));
            failures.extend(compare(
                &format!("{name} DecodeSelected"),
                &frames,
                &stage.f32("video_selected"),
                &indices,
            ));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
