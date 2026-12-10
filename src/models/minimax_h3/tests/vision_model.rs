//! The Qwen3-VL vision tower against the C++ build: `encode_vision` of the
//! keyframes a `cpp_keyframe_dump` stage holds (`keyframe/<NAME>`, see
//! `tests/reference/cpp_keyframe_dump.cpp`) gives its merged output and its
//! three deepstack taps bit for bit. Gufo's
//! `tests/models/minimax_h3_vision_tower_hip_test.hip` compares the same
//! tensors with tolerances against a transformers oracle and checks the
//! patch builder against the shipped processor; here both are compared with
//! the C++ build exactly.
//!
//! Needs the checkpoint (`GUFO_H3_MODEL_ROOT`) and the stage
//! (`$GUFO_MINIMAX_H3_FIXTURES/keyframe/<NAME>`, NAME from
//! `GUFO_MINIMAX_H3_KEYFRAME_STAGE`, default `dev-first-last`); fails
//! without them: a missing model or fixture is not a pass. About 2-3 GiB of
//! device memory per test.
//!
//! cargo test --profile gpu-test -p gufo-minimax-h3 --features gpu,models --test vision_model

#![cfg(all(feature = "gpu", feature = "models"))]
#![allow(clippy::unwrap_used)]

mod dumps;

use std::sync::Mutex;

use gufo_minimax_h3::CancelCheck;
use gufo_minimax_h3::image_processor::build_keyframe_vision;
use gufo_minimax_h3::vision_tower::{KeyframeVision, encode_vision};

/// One model test at a time in this binary.
static SERIAL: Mutex<()> = Mutex::new(());

/// The keyframes a stage may hold.
const KEYFRAMES: [&str; 2] = ["first", "last"];

fn keyframe_stage() -> dumps::Stage {
    let name = std::env::var("GUFO_MINIMAX_H3_KEYFRAME_STAGE")
        .ok()
        .filter(|name| !name.is_empty())
        .unwrap_or_else(|| "dev-first-last".to_owned());
    dumps::stage(&format!("keyframe/{name}"))
}

/// The keyframe's patch grid: the stage's `<which>/vision_grid` value
/// (`[grid_h, grid_w]`), else the internal canvas over 16.
fn grid(stage: &dumps::Stage, which: &str) -> (i32, i32) {
    if let Some(grid) = stage.value(&format!("{which}/vision_grid")).and_then(|v| v.as_array()) {
        let dimension = |index: usize| grid[index].as_number().unwrap().value() as i32;
        return (dimension(0), dimension(1));
    }
    let canvas = stage.i32("canvas");
    (canvas[1] / 16, canvas[0] / 16)
}

/// The stage's tower input of one keyframe, if the stage holds it.
fn vision(stage: &dumps::Stage, which: &str) -> Option<KeyframeVision> {
    let name = format!("{which}/vision_pixels");
    if !stage.has(&name) {
        return None;
    }
    let (grid_h, grid_w) = grid(stage, which);
    Some(KeyframeVision { pixel_values: stage.f32(&name), grid_h, grid_w })
}

#[test]
fn the_patch_builder_matches_the_cpp_build() {
    let _serial = SERIAL.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let stage = keyframe_stage();
    let canvas = stage.i32("canvas");
    let (width, height) = (canvas[0], canvas[1]);
    let mut compared = 0;
    for which in KEYFRAMES {
        let Some(expected) = vision(&stage, which) else { continue };
        compared += 1;
        let rgb = stage.u8(&format!("{which}/rgb"));
        let built = build_keyframe_vision(&rgb, width, height).unwrap();
        assert_eq!((built.grid_h, built.grid_w), (expected.grid_h, expected.grid_w), "{which}");
        dumps::assert_bits_equal(
            &format!("{which}/vision_pixels"),
            &built.pixel_values,
            &expected.pixel_values,
        );
    }
    assert!(compared > 0, "{}: no keyframe holds vision_pixels", stage.directory().display());
}

#[test]
fn the_tower_matches_the_cpp_build() {
    let _serial = SERIAL.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let stage = keyframe_stage();
    let inventory = dumps::inventory();
    let mut compared = 0;
    for which in KEYFRAMES {
        let Some(vision) = vision(&stage, which) else { continue };
        compared += 1;
        let embedding = encode_vision(&inventory, &vision, true, CancelCheck::NONE)
            .unwrap_or_else(|error| panic!("{which}: {}", error.message()));
        let merged_rows = (vision.grid_h / 2 * (vision.grid_w / 2)) as usize;
        assert_eq!(embedding.merged.len(), merged_rows * 5120, "{which}");
        assert_eq!(embedding.deepstack.len(), 3 * embedding.merged.len(), "{which}");
        dumps::assert_bits_equal(
            &format!("{which}/vision_output"),
            &embedding.merged,
            &stage.u16(&format!("{which}/vision_output")),
        );
        dumps::assert_bits_equal(
            &format!("{which}/vision_deepstack"),
            &embedding.deepstack,
            &stage.u16(&format!("{which}/vision_deepstack")),
        );
    }
    assert!(compared > 0, "{}: no keyframe holds vision_pixels", stage.directory().display());
}

#[test]
fn without_taps_the_merged_output_is_the_same() {
    let _serial = SERIAL.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let stage = keyframe_stage();
    let inventory = dumps::inventory();
    let (which, vision) = KEYFRAMES
        .into_iter()
        .find_map(|which| Some((which, vision(&stage, which)?)))
        .unwrap_or_else(|| {
            panic!("{}: no keyframe holds vision_pixels", stage.directory().display())
        });
    let embedding = encode_vision(&inventory, &vision, false, CancelCheck::NONE)
        .unwrap_or_else(|error| panic!("{which}: {}", error.message()));
    assert!(embedding.deepstack.is_empty());
    dumps::assert_bits_equal(
        &format!("{which}/vision_output"),
        &embedding.merged,
        &stage.u16(&format!("{which}/vision_output")),
    );
}

#[test]
fn a_cancelled_request_stops_before_the_first_block() {
    let _serial = SERIAL.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let inventory = dumps::inventory();
    // The smallest grid the tower takes: one 2x2 merge block.
    let vision = KeyframeVision { pixel_values: vec![0.25; 4 * 1536], grid_h: 2, grid_w: 2 };
    let cancelled = || true;
    let error = encode_vision(&inventory, &vision, true, CancelCheck::new(&cancelled))
        .expect_err("cancelled");
    assert_eq!(error.message(), "MiniMax H3 vision tower cancelled");
}
