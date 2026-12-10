//! Host checks of the VAE plans and keyframe mixing: Gufo v0.40.0's
//! `tests/models/minimax_h3_video_vae_test.cpp` (tile and chunk plans,
//! frame recipes, stitching), and the C++ host dump's (`cpp_host_dump`,
//! stage `host`) decoder plans of every preset, encoder tile axes, plans and
//! stitching, decoder stitching over the 1344x768 grid, keyframe noise
//! mixing and the condition rows patchified from it, compared bit for bit.
//! The comparisons with the host dump need `--features models` and the
//! stage (`$GUFO_MINIMAX_H3_FIXTURES/host`); without it they fail: a missing
//! fixture is not a pass.

#[cfg(feature = "models")]
mod dumps;

use gufo_minimax_h3::conditioning::{PreparedKeyframe, mix_keyframe_noise};
use gufo_minimax_h3::sampling::{GenerationGeometry, resolve_generation_geometry};
use gufo_minimax_h3::video_vae::{
    CHUNK_LATENTS, VideoVaeFrameSource, VideoVaePlan, VideoVaeTileAxis,
    resolve_video_vae_frame_recipe, resolve_video_vae_plan, stitch_video_vae_tiles,
};
use gufo_minimax_h3::video_vae_encoder::{
    MOMENT_CHANNELS, resolve_tile_axis, resolve_tile_plan, stitch_tiles,
};

/// `ResolveGenerationGeometry`, as Gufo's test calls it.
fn geometry(width: i32, height: i32, frames: i32) -> GenerationGeometry {
    resolve_generation_geometry(width, height, frames).expect("geometry")
}

fn check_axis(axis: &VideoVaeTileAxis, extent: i32) {
    assert!(axis.length > 0);
    assert_eq!(axis.starts.first(), Some(&0));
    assert_eq!(axis.starts.last().expect("tiles") + axis.length, extent);
    assert_eq!(axis.overlaps.len() + 1, axis.starts.len());
    for (index, &overlap) in axis.overlaps.iter().enumerate() {
        assert!(overlap >= 64);
        assert_eq!(overlap % 16, 0);
        assert_eq!(axis.starts[index + 1], axis.starts[index] + axis.length - overlap);
    }
}

fn check_plan(
    width: i32,
    height: i32,
    frames: i32,
    x_tiles: usize,
    y_tiles: usize,
    output_frames: i32,
) -> VideoVaePlan {
    let plan = resolve_video_vae_plan(&geometry(width, height, frames)).expect("plan");
    assert_eq!(plan.tile_pixels, 256);
    assert_eq!(plan.x_axis.starts.len(), x_tiles);
    assert_eq!(plan.y_axis.starts.len(), y_tiles);
    assert_eq!(plan.output_frames, output_frames);
    assert_eq!(
        plan.patches,
        CHUNK_LATENTS as u32 * plan.tile_latent_height * plan.tile_latent_width
    );
    assert_eq!(plan.sequence, plan.patches + 5);
    check_axis(&plan.x_axis, width);
    check_axis(&plan.y_axis, height);
    plan
}

fn check_source(source: &VideoVaeFrameSource, chunk: i32, local_frame: i32, weight: f32) {
    assert_eq!((source.chunk, source.local_frame), (chunk, local_frame));
    assert_eq!(source.weight, weight);
}

fn pixel(rgb: &[f32], width: usize, height: usize, frame: usize, y: usize, x: usize) -> f32 {
    rgb[((frame * height + y) * width + x) * 3]
}

#[test]
fn decoder_plans_tile_every_canvas() {
    check_plan(256, 256, 22, 1, 1, 22);
    check_plan(288, 256, 22, 2, 1, 22);
    check_plan(512, 512, 22, 3, 3, 22);
    check_plan(1344, 768, 22, 7, 4, 22);
    check_plan(256, 256, 39, 1, 1, 39);

    let mut short = geometry(256, 256, 22);
    short.temporal.video_latent_frames = 8;
    assert!(resolve_video_vae_plan(&short).is_err());
}

#[test]
fn frame_recipes_blend_the_chunk_overlap() {
    let plan = check_plan(256, 256, 39, 1, 1, 39);
    let recipe = |frame| resolve_video_vae_frame_recipe(&plan, frame).unwrap();
    let first = recipe(0);
    assert_eq!(first.source_count, 1);
    check_source(&first.sources[0], 0, 0, 1.0);
    let before_overlap = recipe(16);
    assert_eq!(before_overlap.source_count, 1);
    check_source(&before_overlap.sources[0], 0, 16, 1.0);
    let overlap_start = recipe(17);
    assert_eq!(overlap_start.source_count, 1);
    check_source(&overlap_start.sources[0], 0, 17, 1.0);
    let overlap_middle = recipe(19);
    assert_eq!(overlap_middle.source_count, 2);
    check_source(&overlap_middle.sources[0], 0, 19, 0.6);
    check_source(&overlap_middle.sources[1], 1, 2, 0.4);
    let after_overlap = recipe(22);
    assert_eq!(after_overlap.source_count, 1);
    check_source(&after_overlap.sources[0], 1, 5, 1.0);
    let last = recipe(38);
    assert_eq!(last.source_count, 1);
    check_source(&last.sources[0], 1, 21, 1.0);
    assert!(resolve_video_vae_frame_recipe(&plan, -1).is_err());
    assert!(resolve_video_vae_frame_recipe(&plan, 39).is_err());
}

#[test]
fn stitching_blends_rows_then_columns() {
    let plan = check_plan(512, 512, 22, 3, 3, 22);
    let tile_elements = plan.y_axis.length as usize * plan.x_axis.length as usize * 3;
    let mut tiles: Vec<Vec<f32>> = (1..=9)
        .map(|value| {
            let mut tile = vec![value as f32; 2 * tile_elements];
            tile[tile_elements..].fill((value + 10) as f32);
            tile
        })
        .collect();
    let rgb = stitch_video_vae_tiles(&plan.y_axis, &plan.x_axis, 2, &tiles).unwrap();
    assert_eq!(rgb.len(), 2 * 512 * 512 * 3);
    assert_eq!(pixel(&rgb, 512, 512, 0, 100, 100), 1.0);
    assert_eq!(pixel(&rgb, 512, 512, 0, 100, 192), 1.5);
    assert_eq!(pixel(&rgb, 512, 512, 0, 100, 320), 2.5);
    assert_eq!(pixel(&rgb, 512, 512, 0, 192, 100), 2.5);
    assert_eq!(pixel(&rgb, 512, 512, 0, 192, 192), 3.75);
    assert_eq!(pixel(&rgb, 512, 512, 0, 256, 256), 8.0);
    assert_eq!(pixel(&rgb, 512, 512, 0, 320, 100), 5.5);
    assert_eq!(pixel(&rgb, 512, 512, 0, 511, 511), 9.0);
    assert_eq!(pixel(&rgb, 512, 512, 1, 100, 192), 11.5);
    assert_eq!(pixel(&rgb, 512, 512, 1, 192, 192), 13.75);
    assert_eq!(pixel(&rgb, 512, 512, 1, 511, 511), 19.0);
    tiles.last_mut().unwrap().pop();
    assert!(stitch_video_vae_tiles(&plan.y_axis, &plan.x_axis, 2, &tiles).is_err());
}

#[test]
fn encoder_tile_plans_cover_the_keyframe() {
    let axis = resolve_tile_axis(256).unwrap();
    assert_eq!((axis.length, axis.starts.clone(), axis.overlaps.clone()), (256, vec![0], vec![]));
    let axis = resolve_tile_axis(1344).unwrap();
    assert_eq!(axis.length, 256);
    assert_eq!(axis.starts.last().unwrap() + axis.length, 1344);
    assert!(axis.overlaps.iter().all(|&overlap| overlap >= 64 && overlap % 16 == 0));
    assert!(resolve_tile_axis(8).is_err());
    assert!(resolve_tile_axis(40).is_err());

    let plan = resolve_tile_plan(768, 1344).unwrap();
    assert_eq!((plan.latent_height, plan.latent_width), (48, 84));
    assert_eq!(plan.tiles, plan.vertical.starts.len() as i32 * plan.horizontal.starts.len() as i32);
    assert!(resolve_tile_plan(768, 1360).is_err());
    assert!(resolve_tile_plan(16, 32).is_err());

    let tile =
        |value: f32| vec![value; MOMENT_CHANNELS as usize * plan.tile_latent_height as usize * 16];
    let single = resolve_tile_plan(256, 256).unwrap();
    assert_eq!(stitch_tiles(&single, &[tile(2.5)]).unwrap(), tile(2.5));
    assert!(stitch_tiles(&single, &[tile(2.5), tile(1.0)]).is_err());
    assert!(stitch_tiles(&single, &[vec![0.0; 3]]).is_err());
}

#[test]
fn keyframe_noise_mixing_rounds_each_product() {
    let keyframe = PreparedKeyframe { latent: vec![1.25, -0.5, 3.0e-8], ..Default::default() };
    let noise = [0.75f32, 2.0, -1.0];
    let mixed = mix_keyframe_noise(&keyframe, &noise).unwrap();
    let noisy = 1.0f32 - 0.999;
    for ((&latent, &noise), &mixed) in keyframe.latent.iter().zip(&noise).zip(&mixed) {
        let clean = 0.999f32 * latent;
        let augmentation = noisy * noise;
        assert_eq!(mixed.to_bits(), (clean + augmentation).to_bits());
    }
    assert!(mix_keyframe_noise(&keyframe, &noise[..2]).is_err());
}

/// The comparisons with the C++ host dump (`cpp_host_dump`, stage `host`).
#[cfg(feature = "models")]
mod host_dump {
    use gufo_minimax_h3::denoiser::{VIDEO_LATENT_CHANNELS, VIDEO_PATCH_WIDTH};
    use gufo_minimax_h3::sampling::patchify_video;
    use gufo_minimax_h3::video_vae_encoder::VideoVaeEncoderTilePlan;

    use super::*;
    use crate::dumps::{self, Stage, assert_bits_equal};

    /// The plan fields `DumpVaePlan` records under `preset/<name>/vae/`.
    fn compare_preset_plan(stage: &Stage, prefix: &str) {
        let geometry = stage.geometry(&format!("{prefix}geometry"));
        let vae = format!("{prefix}vae/");
        if stage.value(&format!("{vae}error")).is_some() {
            assert!(resolve_video_vae_plan(&geometry).is_err(), "{prefix}");
            return;
        }
        let plan = resolve_video_vae_plan(&geometry).expect("plan");
        let int = |name: &str| stage.int(&format!("{vae}{name}"));
        assert_eq!(i64::from(plan.output_frames), int("output_frames"), "{prefix}");
        assert_eq!(i64::from(plan.chunks), int("chunks"), "{prefix}");
        assert_eq!(i64::from(plan.tile_pixels), int("tile_pixels"), "{prefix}");
        assert_eq!(i64::from(plan.tile_latent_height), int("tile_latent_height"), "{prefix}");
        assert_eq!(i64::from(plan.tile_latent_width), int("tile_latent_width"), "{prefix}");
        assert_eq!(i64::from(plan.patches), int("patches"), "{prefix}");
        assert_eq!(i64::from(plan.sequence), int("sequence"), "{prefix}");
        for (name, axis) in [("y", &plan.y_axis), ("x", &plan.x_axis)] {
            assert_eq!(i64::from(axis.length), int(&format!("{name}_length")), "{prefix}{name}");
            assert_eq!(axis.starts, stage.i32(&format!("{vae}{name}_starts")), "{prefix}{name}");
            assert_eq!(
                axis.overlaps,
                stage.i32(&format!("{vae}{name}_overlaps")),
                "{prefix}{name}"
            );
        }
        let sources = stage.i32(&format!("{vae}frame_sources"));
        let weights = stage.f32(&format!("{vae}frame_weights"));
        for frame in 0..plan.output_frames {
            let recipe = resolve_video_vae_frame_recipe(&plan, frame).expect("recipe");
            let row = frame as usize;
            let mut actual = vec![recipe.source_count];
            let mut actual_weights = Vec::new();
            for source in &recipe.sources {
                actual.extend([source.chunk, source.local_frame]);
                actual_weights.push(source.weight);
            }
            assert_eq!(actual, sources[row * 5..row * 5 + 5], "{prefix} frame {frame}");
            assert_bits_equal(
                &format!("{prefix} frame {frame} weights"),
                &actual_weights,
                &weights[row * 2..row * 2 + 2],
            );
        }
    }

    #[test]
    fn decoder_plans_match_the_cpp_host_dump() {
        let stage = dumps::stage("host");
        let prefixes: Vec<String> = stage
            .names("preset/")
            .into_iter()
            .filter_map(|name| name.strip_suffix("geometry").map(str::to_owned))
            .collect();
        assert!(!prefixes.is_empty());
        for prefix in &prefixes {
            compare_preset_plan(&stage, prefix);
        }
    }

    /// `cpp_host_dump`'s synthetic tile values.
    fn synthetic_encoder_tiles(plan: &VideoVaeEncoderTilePlan) -> Vec<Vec<f32>> {
        let elements = MOMENT_CHANNELS as usize
            * plan.tile_latent_height as usize
            * plan.tile_latent_width as usize;
        (0..plan.tiles as usize)
            .map(|tile| {
                (0..elements)
                    .map(|index| (index as f32 * 0.007 + tile as f32 * 0.5).sin())
                    .collect()
            })
            .collect()
    }

    #[test]
    fn encoder_plans_match_the_cpp_host_dump() {
        let stage = dumps::stage("host");
        let summary = stage.i32("misc/encoder_axis/summary");
        assert_eq!(summary.len(), 64 * 4);
        for row in summary.chunks(4) {
            let axis = resolve_tile_axis(row[0]).unwrap();
            assert_eq!(
                [axis.extent, axis.length, axis.starts.len() as i32],
                row[1..4],
                "{}",
                row[0]
            );
            let prefix = format!("misc/encoder_axis/{}/", row[0]);
            assert_eq!(axis.starts, stage.i32(&format!("{prefix}starts")), "{}", row[0]);
            assert_eq!(axis.overlaps, stage.i32(&format!("{prefix}overlaps")), "{}", row[0]);
        }
        for (height, width) in
            [(256, 256), (512, 512), (384, 672), (768, 1376), (1376, 768), (768, 1344)]
        {
            let prefix = format!("misc/encoder_plan/{height}x{width}/");
            let plan = resolve_tile_plan(height, width).unwrap();
            assert_eq!(
                vec![
                    plan.height,
                    plan.width,
                    plan.tile_pixels,
                    plan.tile_latent_height,
                    plan.tile_latent_width,
                    plan.latent_height,
                    plan.latent_width,
                    plan.tiles,
                    plan.vertical.length,
                    plan.horizontal.length,
                ],
                stage.i32(&format!("{prefix}plan")),
                "{prefix}"
            );
            let stitched = stitch_tiles(&plan, &synthetic_encoder_tiles(&plan)).unwrap();
            assert_bits_equal(&prefix, &stitched, &stage.f32(&format!("{prefix}stitched")));
        }
    }

    /// `FL2VA/video_vae/config.json`'s normalization as the C++ host dump read
    /// it; needs the checkpoint (`GUFO_H3_MODEL_ROOT`).
    #[test]
    fn keyframe_normalization_matches_the_cpp_host_dump() {
        use gufo_minimax_h3::conditioning::read_keyframe_normalization;

        let stage = dumps::stage("host");
        let (mean, deviation) = read_keyframe_normalization(&dumps::inventory()).unwrap();
        assert_bits_equal("misc/latent_mean", &mean, &stage.f32("misc/latent_mean"));
        assert_bits_equal("misc/latent_std", &deviation, &stage.f32("misc/latent_std"));
    }

    #[test]
    fn decoder_stitching_matches_the_cpp_host_dump() {
        let stage = dumps::stage("host");
        let plan = resolve_video_vae_plan(&geometry(1344, 768, 22)).unwrap();
        let frames = 3;
        let tile_elements = frames * 3 * plan.y_axis.length as usize * plan.x_axis.length as usize;
        let tiles: Vec<Vec<f32>> = (0..plan.y_axis.starts.len() * plan.x_axis.starts.len())
            .map(|tile| {
                (0..tile_elements)
                    .map(|index| (index as f32 * 0.0003 + tile as f32).cos())
                    .collect()
            })
            .collect();
        let stitched = stitch_video_vae_tiles(&plan.y_axis, &plan.x_axis, frames, &tiles).unwrap();
        assert_bits_equal(
            "misc/vae_stitch/output",
            &stitched,
            &stage.f32("misc/vae_stitch/output"),
        );
    }

    #[test]
    fn keyframe_mixing_matches_the_cpp_host_dump() {
        let stage = dumps::stage("host");
        let mixes: Vec<String> = stage
            .names("keyframe/")
            .into_iter()
            .filter_map(|name| name.strip_suffix("/mixed").map(str::to_owned))
            .collect();
        assert!(!mixes.is_empty());
        for mix in &mixes {
            let (case, index) = mix.rsplit_once("/mix_").unwrap();
            let keyframe = PreparedKeyframe {
                latent: stage.f32(&format!("{mix}/latent")),
                ..Default::default()
            };
            let noise = stage.f32(&format!("{case}/noise_42/condition_{index}"));
            let mixed = mix_keyframe_noise(&keyframe, &noise).unwrap();
            assert_bits_equal(mix, &mixed, &stage.f32(&format!("{mix}/mixed")));
        }
    }

    /// The latent grid (height, width) of `cpp_host_dump`'s keyframe cases: the
    /// internal canvas `ResolveKeyframeParameters` gives each preset and anchor
    /// (WP6's), divided by 16.
    const KEYFRAME_CASE_GRIDS: [(&str, i32, i32); 5] = [
        ("dev-first-512", 16, 16),
        ("dev-first-512-last", 16, 16),
        ("exact-first-1664x928-last", 24, 42),
        ("exact-last-928x1664", 42, 24),
        ("exact-1344x768-first-1664x928-last", 48, 86),
    ];

    #[test]
    fn keyframe_condition_rows_match_the_cpp_host_dump() {
        let stage = dumps::stage("host");
        for (case, latent_height, latent_width) in KEYFRAME_CASE_GRIDS {
            let prefix = format!("keyframe/{case}/");
            let latent_elements =
                VIDEO_LATENT_CHANNELS * latent_height as usize * latent_width as usize;
            let rows_per_keyframe = (latent_height / 2) as usize * (latent_width / 2) as usize;
            let mut rows = Vec::new();
            let mut index = 0;
            while stage.has(&format!("{prefix}mix_{index}/mixed")) {
                let mixed = stage.f32(&format!("{prefix}mix_{index}/mixed"));
                assert_eq!(mixed.len(), latent_elements, "{case}: latent grid");
                let offset = rows.len();
                rows.resize(offset + rows_per_keyframe * VIDEO_PATCH_WIDTH, 0.0);
                patchify_video(
                    &mixed,
                    VIDEO_LATENT_CHANNELS as i32,
                    1,
                    latent_height,
                    latent_width,
                    &mut rows[offset..],
                )
                .unwrap();
                index += 1;
            }
            assert!(index > 0, "{case}: no keyframes");
            assert_bits_equal(case, &rows, &stage.f32(&format!("{prefix}condition_rows")));
        }
    }
}
