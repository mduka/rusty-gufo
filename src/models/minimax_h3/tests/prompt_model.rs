//! The Qwen3-VL prompt encoder against the C++ build: `encode_prompt_layer50`
//! of a `cpp_prompt_dump` stage's token IDs (`prompt/<NAME>-L<LAYERS>`, see
//! `tests/reference/cpp_prompt_dump.cpp`) gives its hidden states bit for
//! bit and the stage's layer count, dispatches and byte counts; with and
//! without the prefetch thread. `encode_prompt_multimodal` of a
//! `cpp_keyframe_dump` stage (`keyframe/<NAME>`) gives its multimodal
//! layer 50 and tags. Gufo's `minimax_h3_prompt_encoder_hip_test.hip --real`
//! compares with tolerances against a transformers golden; here the C++
//! build is matched exactly.
//!
//! Needs the checkpoint (`GUFO_H3_MODEL_ROOT`) and the stages; fails
//! without them: a missing model or fixture is not a pass. Prompts:
//! `GUFO_MINIMAX_H3_PROMPT_STAGES` (comma-separated names, default
//! `p6,p60,p1k`); layers of the day test: `GUFO_MINIMAX_H3_PROMPT_LAYERS`
//! (default 4: ~4 GB read, a few GiB of memory). The 50-layer and multimodal tests load the whole encoder
//! (~50 GB read each) and are ignored by default.
//!
//! cargo test --profile gpu-test -p gufo-minimax-h3 --features gpu,models --test prompt_model
//! cargo test --profile gpu-test -p gufo-minimax-h3 --features gpu,models --test prompt_model -- --ignored

#![cfg(all(feature = "gpu", feature = "models"))]
#![allow(clippy::unwrap_used)]

mod dumps;

use std::sync::Mutex;

use gufo_minimax_h3::CancelCheck;
use gufo_minimax_h3::prompt_encoder::{
    PromptEncoderOptions, PromptEncoderTelemetry, encode_prompt_layer50, encode_prompt_multimodal,
    live_registered_host_bytes,
};
use gufo_minimax_h3::tokenizer::{Tokenizer, TokenizerOptions};
use gufo_minimax_h3::vision_tower::KeyframeVision;

/// One model test at a time in this binary.
static SERIAL: Mutex<()> = Mutex::new(());

/// Gufo's dispatch count per decoder layer.
const LAYER_DISPATCHES: u64 = 17;

fn prompt_names() -> Vec<String> {
    std::env::var("GUFO_MINIMAX_H3_PROMPT_STAGES")
        .ok()
        .filter(|names| !names.is_empty())
        .unwrap_or_else(|| "p6,p60,p1k".to_owned())
        .split(',')
        .map(str::to_owned)
        .collect()
}

fn day_layers() -> usize {
    std::env::var("GUFO_MINIMAX_H3_PROMPT_LAYERS")
        .ok()
        .and_then(|layers| layers.parse().ok())
        .unwrap_or(4)
}

fn number(stage: &dumps::Stage, key: &str) -> Option<u64> {
    stage.value(key).and_then(|value| value.as_number()).map(|number| number.value() as u64)
}

/// The stage's telemetry values that do not depend on time.
fn check_telemetry(
    what: &str,
    stage: &dumps::Stage,
    prefix: &str,
    telemetry: &PromptEncoderTelemetry,
) {
    for (key, value) in [
        ("total_dispatches", telemetry.total_dispatches),
        ("embedding_weight_bytes", telemetry.embedding_weight_bytes),
        ("activation_bytes", telemetry.activation_bytes),
        ("peak_device_bytes", telemetry.peak_device_bytes),
        ("peak_registered_host_bytes", telemetry.peak_registered_host_bytes),
        ("live_registered_host_bytes_after", telemetry.live_registered_host_bytes_after),
    ] {
        if let Some(expected) = number(stage, &format!("{prefix}{key}")) {
            assert_eq!(value, expected, "{what}: {key}");
        }
    }
}

/// Runs every prompt stage with `layers` layers against the C++ dump of the
/// same schedule: without the prefetch thread, the C++ build's own run
/// without it (`cpp_prompt_dump --no-prefetch`, stage
/// `prompt/<NAME>-no-prefetch-L<LAYERS>`), whose peaks hold one layer.
fn compare_text_only(layers: usize, prefetch_layers: bool) {
    let inventory = dumps::inventory();
    for name in prompt_names() {
        let stage = dumps::stage(&if prefetch_layers {
            format!("prompt/{name}-L{layers}")
        } else {
            format!("prompt/{name}-no-prefetch-L{layers}")
        });
        let ids = stage.u32("ids");
        let options =
            PromptEncoderOptions { layer_count: layers, prefetch_layers, ..Default::default() };
        let mut telemetry = PromptEncoderTelemetry::default();
        let embedding =
            encode_prompt_layer50(&inventory, &ids, &options, CancelCheck::NONE, &mut telemetry)
                .unwrap_or_else(|error| panic!("{name}: {}", error.message()));
        assert_eq!((embedding.tokens, embedding.width), (ids.len(), 5120), "{name}");
        assert!(embedding.tags.is_empty(), "{name}: the text-only path leaves the tags empty");
        dumps::assert_bits_equal(
            &format!("{name} layer50"),
            &embedding.values,
            &stage.u16("layer50"),
        );
        assert_eq!(telemetry.layers.len(), layers, "{name}");
        assert_eq!(telemetry.total_dispatches, layers as u64 * LAYER_DISPATCHES, "{name}");
        for (index, layer) in telemetry.layers.iter().enumerate() {
            assert_eq!(layer.layer, index, "{name}");
            assert!(layer.weight_bytes > 0 && layer.load_ms > 0.0 && layer.gpu_ms > 0.0, "{name}");
            assert_eq!(layer.dispatches, LAYER_DISPATCHES, "{name}");
        }
        check_telemetry(&name, &stage, "", &telemetry);
        assert_eq!(telemetry.live_registered_host_bytes_after, 0, "{name}");
        assert_eq!(live_registered_host_bytes(), 0, "{name}");
    }
}

#[test]
fn the_first_layers_match_the_cpp_build() {
    let _serial = SERIAL.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    compare_text_only(day_layers(), true);
}

#[test]
fn loading_without_the_prefetch_thread_gives_the_same_bits() {
    let _serial = SERIAL.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    compare_text_only(day_layers(), false);
}

#[test]
fn vision_options_are_refused_on_the_text_path() {
    let _serial = SERIAL.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let inventory = dumps::inventory();
    let options = PromptEncoderOptions { vision_inputs: true, ..Default::default() };
    let mut telemetry = PromptEncoderTelemetry::default();
    let error = encode_prompt_layer50(
        &inventory,
        &[32, 2518, 38835, 11435, 1526, 11794],
        &options,
        CancelCheck::NONE,
        &mut telemetry,
    )
    .unwrap_err();
    assert!(error.message().contains("text-only"), "{}", error.message());
}

#[test]
#[ignore = "loads the whole prompt encoder (~50 GB read per prompt)"]
fn all_fifty_layers_match_the_cpp_build() {
    let _serial = SERIAL.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    compare_text_only(50, true);
}

/// The stage's tower input of one keyframe (as `tests/vision_model.rs`).
fn vision(stage: &dumps::Stage, which: &str) -> Option<KeyframeVision> {
    let name = format!("{which}/vision_pixels");
    if !stage.has(&name) {
        return None;
    }
    let (grid_h, grid_w) =
        match stage.value(&format!("{which}/vision_grid")).and_then(|value| value.as_array()) {
            Some(grid) => {
                let dimension = |index: usize| grid[index].as_number().unwrap().value() as i32;
                (dimension(0), dimension(1))
            }
            None => {
                let canvas = stage.i32("canvas");
                (canvas[1] / 16, canvas[0] / 16)
            }
        };
    Some(KeyframeVision { pixel_values: stage.f32(&name), grid_h, grid_w })
}

#[test]
#[ignore = "loads the vision tower and the whole prompt encoder (~50 GB read)"]
fn the_multimodal_prompt_matches_the_cpp_build() {
    let _serial = SERIAL.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let root = dumps::model_root();
    let name = std::env::var("GUFO_MINIMAX_H3_KEYFRAME_STAGE")
        .ok()
        .filter(|name| !name.is_empty())
        .unwrap_or_else(|| "dev-first-last".to_owned());
    let stage = dumps::stage(&format!("keyframe/{name}"));
    assert!(
        stage.has("layer50"),
        "keyframe/{name} was dumped with --no-multimodal (no layer50): record it again with \
         tests/reference/cpp_keyframe_dump without --no-multimodal, or name a multimodal stage \
         with GUFO_MINIMAX_H3_KEYFRAME_STAGE"
    );
    let inventory = dumps::inventory();
    let tokenizer =
        Tokenizer::load(&root.join("FL2VA/tokenizer/tokenizer.json"), &TokenizerOptions::default())
            .unwrap_or_else(|error| panic!("tokenizer: {}", error.message()));
    let prompt = String::from_utf8(stage.u8("prompt")).unwrap();
    let keyframes: Vec<KeyframeVision> =
        ["first", "last"].iter().filter_map(|which| vision(&stage, which)).collect();
    let mut telemetry = PromptEncoderTelemetry::default();
    let embedding = encode_prompt_multimodal(
        &inventory,
        &tokenizer,
        &prompt,
        &keyframes,
        CancelCheck::NONE,
        &mut telemetry,
    )
    .unwrap_or_else(|error| panic!("{name}: {}", error.message()));
    assert_eq!(embedding.width, 5120);
    assert_eq!(embedding.tokens, stage.u32("presentation/ids").len());
    dumps::assert_bits_equal("multimodal layer50", &embedding.values, &stage.u16("layer50"));
    dumps::assert_bits_equal("multimodal tags", &embedding.tags, &stage.u8("tags"));
    assert_eq!(telemetry.layers.len(), 50);
    check_telemetry(&name, &stage, "prompt/", &telemetry);
    assert_eq!(live_registered_host_bytes(), 0);
}
