//! The keyframe image processor against the C++ build's host dump
//! (`cpp_host_dump`, stage `host/`, `image/<case>/`): `PrepareKeyframe`'s
//! stretched and cover-cropped canvases and `BuildKeyframeVision`'s rows,
//! byte for byte and bit for bit, for the repository's 512 PNG (as the C++
//! build decoded it) and the synthetic images, plus the refused canvases;
//! and the canvases and vision rows of a `cpp_keyframe_dump` run
//! (`keyframe/<NAME>`, a device run, hence with `--features gpu,models`).
//! Without the stage the tests fail: a missing fixture is not a pass.
//!
//! `cargo test -p gufo-minimax-h3 --features models --test image_processor`

#![cfg(feature = "models")]
#![allow(clippy::unwrap_used)]

mod dumps;

use gufo_core::image::Image;
use gufo_minimax_h3::image_processor::{KeyframeFit, build_keyframe_vision, prepare_keyframe};

/// `DumpImages`' canvases.
const CANVASES: [(i32, i32); 8] = [
    (512, 512),
    (256, 256),
    (384, 384),
    (672, 384),
    (384, 672),
    (1376, 768),
    (768, 1376),
    (1344, 768),
];

fn check_image(case: &str) {
    let stage = dumps::stage("host");
    let prefix = format!("image/{case}/");
    let shape = stage.shape(&format!("{prefix}decoded"));
    let image = Image::new(shape[1] as u32, shape[0] as u32, stage.u8(&format!("{prefix}decoded")))
        .unwrap();
    for (width, height) in CANVASES {
        for cover in [false, true] {
            let key =
                format!("{prefix}{width}x{height}_{}", if cover { "cover" } else { "stretch" });
            let fit = if cover { KeyframeFit::CoverCrop } else { KeyframeFit::Stretch };
            let prepared = prepare_keyframe(&image, width, height, fit);
            if let Some(error) = stage.string(&format!("{key}_error")) {
                assert_eq!(prepared.unwrap_err().message(), error, "{key}");
                continue;
            }
            let rgb = prepared.unwrap_or_else(|error| panic!("{key}: {error}"));
            dumps::assert_bits_equal(&key, &rgb, &stage.u8(&key));
            let vision_key = format!("{key}_vision");
            if stage.has(&vision_key) {
                let vision = build_keyframe_vision(&rgb, width, height).unwrap();
                let grid = stage.value(&format!("{vision_key}_grid")).unwrap().as_array().unwrap();
                assert_eq!(
                    [vision.grid_h, vision.grid_w],
                    [0, 1].map(|axis| grid[axis].as_number().unwrap().value() as i32),
                    "{vision_key}"
                );
                dumps::assert_bits_equal(
                    &vision_key,
                    &vision.pixel_values,
                    &stage.f32(&vision_key),
                );
            }
        }
    }
}

#[test]
fn the_repository_keyframe_matches_the_cpp_build() {
    check_image("repo-512");
}

#[test]
fn the_synthetic_1664x928_keyframe_matches_the_cpp_build() {
    check_image("synthetic-1664x928");
}

#[test]
fn the_synthetic_928x1664_keyframe_matches_the_cpp_build() {
    check_image("synthetic-928x1664");
}

#[test]
fn the_synthetic_300x200_keyframe_matches_the_cpp_build() {
    check_image("synthetic-300x200");
}

#[test]
fn the_synthetic_1000x999_keyframe_matches_the_cpp_build() {
    check_image("synthetic-1000x999");
}

#[test]
fn the_synthetic_33x47_keyframe_matches_the_cpp_build() {
    check_image("synthetic-33x47");
}

#[test]
fn the_synthetic_2048x512_keyframe_matches_the_cpp_build() {
    check_image("synthetic-2048x512");
}

#[test]
fn a_canvas_below_the_vision_minimum_is_refused_as_in_cpp() {
    let stage = dumps::stage("host");
    let expected = stage.string("image/vision_96x96").unwrap();
    let error = build_keyframe_vision(&vec![7; 3 * 96 * 96], 96, 96).unwrap_err();
    assert_eq!(format!("error: {}", error.message()), expected);
}

/// The keyframe stage of `cpp_keyframe_dump` (`keyframe/<NAME>`, NAME from
/// `GUFO_MINIMAX_H3_KEYFRAME_STAGE`, default `dev-first-last`).
#[cfg(feature = "gpu")]
fn keyframe_stage() -> dumps::Stage {
    let name = std::env::var("GUFO_MINIMAX_H3_KEYFRAME_STAGE")
        .ok()
        .filter(|name| !name.is_empty())
        .unwrap_or_else(|| "dev-first-last".to_owned());
    dumps::stage(&format!("keyframe/{name}"))
}

/// The keyframe run's stage is recorded on the device with the other
/// `cpp_keyframe_dump` tests' (`vision_model`, `vae_encoder_model`).
#[cfg(feature = "gpu")]
#[test]
fn the_keyframe_runs_canvases_and_vision_rows_match_the_cpp_build() {
    let stage = keyframe_stage();
    let canvas = stage.i32("canvas");
    let (width, height) = (canvas[0], canvas[1]);
    // In packed order: the first keyframe stretched as the geometry anchor,
    // a follower cover-cropped (a lone last keyframe is the anchor).
    let present = stage.u8("keyframes");
    let packed: Vec<_> =
        ["first", "last"].into_iter().zip(present).filter(|&(_, have)| have != 0).collect();
    assert!(!packed.is_empty(), "{}: no keyframe", stage.directory().display());
    for (index, (which, _)) in packed.into_iter().enumerate() {
        let shape = stage.shape(&format!("{which}/decoded"));
        let image =
            Image::new(shape[1] as u32, shape[0] as u32, stage.u8(&format!("{which}/decoded")))
                .unwrap();
        let fit = if index > 0 { KeyframeFit::CoverCrop } else { KeyframeFit::Stretch };
        let rgb = prepare_keyframe(&image, width, height, fit).unwrap();
        dumps::assert_bits_equal(&format!("{which}/rgb"), &rgb, &stage.u8(&format!("{which}/rgb")));
        let vision = build_keyframe_vision(&rgb, width, height).unwrap();
        let key = format!("{which}/vision_pixels");
        dumps::assert_bits_equal(&key, &vision.pixel_values, &stage.f32(&key));
    }
}
