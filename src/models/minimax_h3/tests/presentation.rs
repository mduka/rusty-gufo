//! The FL2VA keyframe presentation: the invariants of Gufo v0.40.0's
//! `tests/models/minimax_h3_presentation_test.cpp` (ordering, modality tags,
//! `<|image_pad|>` expansion, the interleaved-mRoPE cursor advance) and the
//! C++ build's presentations of the host dump (`cpp_host_dump`,
//! `presentation/<case>/`), equal; and the presentation of a
//! `cpp_keyframe_dump` run (`keyframe/<NAME>`, a device run, hence with
//! `--features gpu,models`). The tokenizer comes from the checkpoint
//! (`GUFO_H3_MODEL_ROOT`); without it, or without the stage, the tests fail:
//! a missing model or fixture is not a pass.
//!
//! `cargo test -p gufo-minimax-h3 --features models --test presentation`

#![cfg(feature = "models")]
#![allow(clippy::unwrap_used)]

mod dumps;

use gufo_minimax_h3::presentation::{KeyframePresentation, build_keyframe_presentation};
use gufo_minimax_h3::tokenizer::{Tokenizer, TokenizerOptions};

const VISION_START: u32 = 151_652;
const VISION_END: u32 = 151_653;
const IMAGE_PAD: u32 = 151_655;

/// `cpp_host_dump`'s `kDevPrompt`.
const DEV_PROMPT: &str = "A red fox walking through snow";

fn tokenizer() -> Tokenizer {
    let path = dumps::model_root().join("FL2VA/tokenizer/tokenizer.json");
    Tokenizer::load(&path, &TokenizerOptions::default())
        .unwrap_or_else(|error| panic!("tokenizer load {}: {error}", path.display()))
}

#[test]
fn the_presentation_keeps_gufos_invariants() {
    let tokenizer = tokenizer();
    let presentation =
        build_keyframe_presentation(&tokenizer, "a red fox", &[(32, 32), (32, 32)]).unwrap();
    let rows = presentation.ids.len();
    assert!(presentation.tags.len() == rows && presentation.rope_positions.len() == rows * 3);
    // Vision rows: 2 markers and grid_h / 2 · grid_w / 2 = 256 pads per keyframe.
    let pads_per_block = 16 * 16;
    let count = |id: u32| {
        presentation
            .ids
            .iter()
            .zip(&presentation.tags)
            .filter(|&(&row, _)| row == id)
            .inspect(|&(_, &tag)| assert_eq!(tag, 0, "vision rows are video-tagged"))
            .count()
    };
    let (pads, starts, ends) = (count(IMAGE_PAD), count(VISION_START), count(VISION_END));
    assert_eq!((starts, ends, pads), (2, 2, 2 * pads_per_block));
    assert_eq!(presentation.image_rows.len(), pads);
    for &row in &presentation.image_rows {
        assert_eq!(presentation.ids[row as usize], IMAGE_PAD);
    }
    let rope = |row: usize, axis: usize| presentation.rope_positions[row * 3 + axis];
    let first_block = presentation.image_rows[0] as usize;
    assert_eq!(rope(first_block, 1), rope(first_block, 2), "block origin has h == w");
    assert!(
        rope(first_block + 1, 2) == rope(first_block, 2) + 1
            && rope(first_block + 1, 1) == rope(first_block, 1),
        "x advances before y inside the row"
    );
    assert_eq!(rope(first_block + 16, 1), rope(first_block, 1) + 1, "y advances per merged row");
    for row in first_block..first_block + pads_per_block {
        assert_eq!(rope(row, 0), rope(first_block, 0), "temporal axis is constant");
    }
    for row in 0..rows {
        if presentation.tags[row] != 0 {
            assert!(rope(row, 0) == rope(row, 1) && rope(row, 1) == rope(row, 2));
        }
    }
    // Block 2 starts after the 16-row cursor advance, the closing marker,
    // the second label and the opening marker: at least 17 rows later.
    let second_block = presentation.image_rows[pads_per_block] as usize;
    assert!(rope(second_block, 0) - rope(first_block, 0) >= 17);

    let single = build_keyframe_presentation(&tokenizer, "one", &[(16, 18)]).unwrap();
    assert_eq!(single.image_rows.len(), 8 * 9);
    assert_eq!(
        build_keyframe_presentation(&tokenizer, "x", &[(15, 16)]).unwrap_err().message(),
        "MiniMax H3 keyframe vision grid must be even"
    );
    assert_eq!(
        build_keyframe_presentation(&tokenizer, "x", &[]).unwrap_err().message(),
        "MiniMax H3 keyframe presentation requires keyframes"
    );
}

#[test]
fn presentations_match_the_cpp_build() {
    let stage = dumps::stage("host");
    let tokenizer = tokenizer();
    let cases: [(&str, &[(i32, i32)]); 5] = [
        ("one-16x16", &[(16, 16)]),
        ("one-32x32", &[(32, 32)]),
        ("two-32x32", &[(32, 32), (32, 32)]),
        ("two-24x42", &[(24, 42), (24, 42)]),
        ("one-48x86", &[(48, 86)]),
    ];
    for (name, grids) in cases {
        for (prompt_name, prompt) in [("dev", DEV_PROMPT), ("empty", "")] {
            let prefix = format!("presentation/{name}-{prompt_name}/");
            let built = build_keyframe_presentation(&tokenizer, prompt, grids);
            if let Some(error) = stage.string(&format!("{prefix}error")) {
                assert_eq!(built.unwrap_err().message(), error, "{prefix}");
                continue;
            }
            let expected = KeyframePresentation {
                ids: stage.u32(&format!("{prefix}ids")),
                tags: stage.u8(&format!("{prefix}tags")),
                image_rows: stage.u32(&format!("{prefix}image_rows")),
                rope_positions: stage.i32(&format!("{prefix}rope_positions")),
            };
            assert_eq!(built.unwrap(), expected, "{prefix}");
        }
    }
}

/// The presentation of the keyframe run `cpp_keyframe_dump` wrote
/// (`keyframe/<NAME>`, NAME from `GUFO_MINIMAX_H3_KEYFRAME_STAGE`, default
/// `dev-first-last`): its prompt and the keyframes' vision grids. The stage
/// is recorded on the device with the other `cpp_keyframe_dump` tests'.
#[cfg(feature = "gpu")]
#[test]
fn the_keyframe_runs_presentation_matches_the_cpp_build() {
    let name = std::env::var("GUFO_MINIMAX_H3_KEYFRAME_STAGE")
        .ok()
        .filter(|name| !name.is_empty())
        .unwrap_or_else(|| "dev-first-last".to_owned());
    let stage = dumps::stage(&format!("keyframe/{name}"));
    let tokenizer = tokenizer();
    let prompt = String::from_utf8(stage.u8("prompt")).unwrap();
    let grids: Vec<(i32, i32)> = ["first", "last"]
        .into_iter()
        .zip(stage.u8("keyframes"))
        .filter(|&(_, have)| have != 0)
        .map(|(which, _)| {
            let grid = stage.value(&format!("{which}/vision_grid")).unwrap().as_array().unwrap();
            let axis = |index: usize| grid[index].as_number().unwrap().value() as i32;
            (axis(0), axis(1))
        })
        .collect();
    let expected = KeyframePresentation {
        ids: stage.u32("presentation/ids"),
        tags: stage.u8("presentation/tags"),
        image_rows: stage.u32("presentation/image_rows"),
        rope_positions: stage.i32("presentation/rope_positions"),
    };
    assert_eq!(build_keyframe_presentation(&tokenizer, &prompt, &grids).unwrap(), expected);
}
