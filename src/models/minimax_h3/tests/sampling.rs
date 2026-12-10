//! Gufo v0.40.0's `tests/models/minimax_h3_sampling_test.cpp`: generation
//! geometry, the released canvas rule, sigma schedules and time rows, packed
//! layouts and modulation row maps with their SHA-256 goldens, patchify and
//! audio packing, `NormalRng` and the initial noise, reuse selections, Euler
//! plans and keyframe anchors. Host-only.
//!
//! Not carried: the check that `HipEulerUpdate` refuses without
//! `ENGINE_ENABLE_HIP` (the device Euler update is the kernel crate's,
//! launched by the denoiser: WP4).

use gufo_minimax_h3::sampling::{
    CANVAS_PIXEL_BUDGET, GenerationGeometry, NormalRng, SegmentKind, SigmaSchedule,
    build_conditioned_time_row_schedule, build_euler_plan, build_initial_noise,
    build_keyframe_layout, build_modulation_row_map, build_reuse_selection, build_serving_schedule,
    build_text_only_layout, build_time_row_schedule, keyframe_anchor_times,
    modulation_row_map_sha256, pack_audio, packed_layout_sha256, patchify_video,
    resolve_canvas_size, resolve_generation_geometry, unpack_audio, unpatchify_video,
};
use sha2::{Digest, Sha256};

fn hex(digest: &[u8]) -> String {
    digest.iter().map(|byte| format!("{byte:02x}")).collect()
}

/// `Sha256Hex` over the little-endian bits of every value of `parts`.
fn f32_sha256(parts: &[&[f32]]) -> String {
    let mut hasher = Sha256::new();
    for part in parts {
        for value in *part {
            hasher.update(value.to_bits().to_le_bytes());
        }
    }
    hex(&hasher.finalize())
}

/// `ScheduleSha256`.
fn schedule_sha256(schedule: &SigmaSchedule) -> String {
    f32_sha256(&[&schedule.video, &schedule.audio])
}

fn geometry(width: i32, height: i32, frames: i32) -> GenerationGeometry {
    resolve_generation_geometry(width, height, frames)
        .unwrap_or_else(|error| panic!("unexpected geometry failure: {}", error.message()))
}

/// `TestGeometry`.
#[test]
fn geometry_aligns_frames_and_rejects_invalid_canvases() {
    for (requested, frames, video, audio) in
        [(22, 22, 7, 37), (39, 39, 12, 65), (56, 56, 17, 93), (345, 345, 102, 575)]
    {
        let geometry = geometry(256, 256, requested);
        assert_eq!(geometry.temporal.frames, frames);
        assert_eq!(geometry.temporal.video_latent_frames, video);
        assert_eq!(geometry.temporal.audio_latent_frames, audio);
        assert_eq!(geometry.latent_width, 16);
        assert_eq!(geometry.latent_height, 16);
    }
    assert_eq!(geometry(256, 256, 6).temporal.frames, 22);

    assert!(resolve_generation_geometry(255, 256, 22).is_err());
    assert!(resolve_generation_geometry(1344, 800, 22).is_err());
    assert!(resolve_generation_geometry(256, 256, 4).is_err());
    assert!(resolve_generation_geometry(256, 256, 346).is_err());
    assert!(resolve_generation_geometry(256, 256, i32::MAX).is_err());
}

/// `TestCanvasRule`: the expected canvases come from the released rule
/// itself (diffusers `modular_pipelines/minimax_h3/modular_pipeline.py`
/// `resolve_canvas_size` with `canvas_multiple` 32).
#[test]
fn canvas_rule_matches_the_released_pipeline() {
    const BUDGET: i64 = 768 * 1344;
    assert_eq!(CANVAS_PIXEL_BUDGET, BUDGET);
    let cases: [(f64, f64, i32, i64, i32, i32); 16] = [
        (1664.0, 928.0, 768, BUDGET, 1376, 768),
        (1664.0, 928.0, 512, 512 * 512, 672, 384),
        (1664.0, 928.0, 384, 384 * 384, 512, 288),
        (1664.0, 928.0, 320, 320 * 320, 416, 224),
        (1664.0, 928.0, 256, 256 * 256, 352, 192),
        (16.0, 9.0, 768, BUDGET, 1344, 768),
        (9.0, 16.0, 768, BUDGET, 768, 1344),
        (1.0, 1.0, 768, BUDGET, 768, 768),
        (4.0, 3.0, 768, BUDGET, 1024, 768),
        (1.0, 4.0, 768, BUDGET, 512, 2016),
        (4.0, 1.0, 768, BUDGET, 2016, 512),
        (1856.0, 576.0, 768, BUDGET, 1824, 576),
        (928.0, 1664.0, 512, 512 * 512, 384, 672),
        (1.0, 1.0, 512, 512 * 512, 512, 512),
        (21.0, 9.0, 768, BUDGET, 1536, 672),
        (3.0, 2.0, 512, 512 * 512, 640, 416),
    ];
    for (aspect_width, aspect_height, short_edge, max_pixels, width, height) in cases {
        let canvas = resolve_canvas_size(aspect_width, aspect_height, short_edge, max_pixels)
            .unwrap_or_else(|error| {
                panic!("{aspect_width}:{aspect_height}@{short_edge}: {}", error.message())
            });
        assert_eq!(
            (canvas.width, canvas.height),
            (width, height),
            "{aspect_width}:{aspect_height}@{short_edge}"
        );
    }
    assert!(resolve_canvas_size(1.0, 5.0, 768, BUDGET).is_err());
    assert!(resolve_canvas_size(5.0, 1.0, 768, BUDGET).is_err());
    assert!(resolve_canvas_size(0.0, 1.0, 768, BUDGET).is_err());

    // Rounding after the budget lets a resolved canvas exceed 768*1344; the
    // largest the rule produces (1856x576) must stay a legal geometry.
    assert!(resolve_generation_geometry(1376, 768, 22).is_ok());
    assert!(resolve_generation_geometry(1856, 576, 22).is_ok());
    assert!(resolve_generation_geometry(576, 1856, 22).is_ok());
    assert!(resolve_generation_geometry(1888, 576, 22).is_err());
}

/// `TestSchedules`.
#[test]
fn serving_schedules_match_their_goldens() {
    for (evaluations, sha256) in [
        (4, "dee27052a1aa4aa508a7b81bbe39e6bb4b880dd2d61dd3953380c5d0da3eb686"),
        (7, "51488c2e9779388e9b62aa3e0981bd5d654c38ac1ce5358be5e317fb63213ffc"),
        (19, "0f71f36f5f3066f0c1aece22ffb9dd2150cc85c3b52d3f15e6a0cec2bd593e9b"),
        (49, "ddb451d3edad496ef895ce468774632a570434e23be3d7b05a3b326c9090099c"),
    ] {
        let schedule = build_serving_schedule(evaluations).unwrap();
        assert_eq!(schedule_sha256(&schedule), sha256, "schedule {evaluations} SHA-256");
        assert_eq!(schedule.video[0], 1.0);
        assert_eq!(schedule.audio[0], 1.0);
        assert_eq!(*schedule.video.last().unwrap(), 0.0);
        assert_eq!(*schedule.audio.last().unwrap(), 0.0);
        for step in 0..evaluations as usize {
            assert!(schedule.video[step] > schedule.video[step + 1]);
            assert!(schedule.audio[step] > schedule.audio[step + 1]);
        }
        let rows = build_time_row_schedule(&schedule).unwrap();
        assert_eq!(rows.time_rows, (2 * evaluations - 1) as u32);
        assert_eq!(rows.video_rows[0], 0);
        assert_eq!(rows.audio_rows[0], 0);
    }
    assert!(build_serving_schedule(1).is_err());
    assert!(build_serving_schedule(1001).is_err());
}

/// `TestLayouts`.
#[test]
fn text_only_layouts_and_row_maps_match_their_goldens() {
    let cases: [(i32, usize, Option<&str>, Option<&str>); 4] = [
        (
            256,
            528,
            Some("080663c29e42fd3859e0a81f2b9e26bf504c6bac9cce5c74d380dd382c0cced5"),
            Some("9e017a1625d24cc7fdc5f43ccd92f820788ec20d6a0b17ac99b133a04926c6ff"),
        ),
        (320, 780, None, None),
        (384, 1088, None, None),
        (
            512,
            1872,
            Some("c78f49c365e1bbab95388f2f9f9e7a7e3281a46f820534e4c821492d027365cb"),
            Some("155afa2335594655653cbff6722cdc6853cac7185576cfd43d5bb8ceee3288f4"),
        ),
    ];
    for (pixels, rows, layout_sha256, row_map_sha256) in cases {
        let geometry = geometry(pixels, pixels, 22);
        let layout = build_text_only_layout(6, &geometry).unwrap();
        assert_eq!(layout.rows(), rows);
        assert_eq!(layout.segments.len(), 3);
        assert_eq!(layout.text_rows, 6);
        assert_eq!(layout.audio_target_rows, 74);
        assert_eq!((layout.segments[0].begin, layout.segments[0].end), (0, 6));
        assert_eq!((layout.segments[1].begin, layout.segments[1].end), (6, 80));
        assert_eq!((layout.segments[2].begin, layout.segments[2].end), (80, rows));

        let video_begin = layout.segments[2].begin;
        let frame_columns = (geometry.latent_width / 2) as usize;
        let sqrt_area =
            (f64::from(geometry.latent_height) * f64::from(geometry.latent_width)).sqrt();
        let expected_step = 64.0 / sqrt_area;
        let height_ratio = f64::from(geometry.latent_height) / sqrt_area;
        let width_ratio = f64::from(geometry.latent_width) / sqrt_area;
        let positions = &layout.positions;
        assert!((positions[video_begin].height - (1.0 - height_ratio) * 16.0).abs() < 1.0e-12);
        assert!((positions[video_begin].width - (1.0 - width_ratio) * 16.0).abs() < 1.0e-12);
        assert!(
            (positions[video_begin + 1].width - positions[video_begin].width - expected_step).abs()
                < 1.0e-12
        );
        assert!(
            (positions[video_begin + frame_columns].height
                - positions[video_begin].height
                - expected_step)
                .abs()
                < 1.0e-12
        );
        if pixels == 256 {
            assert_eq!(positions[video_begin + 1].width, 4.0);
            assert_eq!(positions[video_begin + frame_columns].height, 4.0);
        } else if pixels == 512 {
            assert_eq!(positions[video_begin + 1].width, 2.0);
            assert_eq!(positions[video_begin + frame_columns].height, 2.0);
        }

        if let Some(expected) = layout_sha256 {
            assert_eq!(packed_layout_sha256(&layout), expected, "layout {pixels} SHA-256");
        }

        let schedule = build_serving_schedule(20).unwrap();
        let time_rows = build_time_row_schedule(&schedule).unwrap();
        let row_map = build_modulation_row_map(&time_rows, 7, &layout, &[]).unwrap();
        if let Some(expected) = row_map_sha256 {
            assert_eq!(modulation_row_map_sha256(&row_map), expected, "row map {pixels} SHA-256");
        }
        assert_eq!(row_map[0], time_rows.video_rows[7] * 3 + 1);
        assert_eq!(row_map[6], time_rows.audio_rows[7] * 3 + 2);
        assert_eq!(row_map[80], time_rows.video_rows[7] * 3);
        assert!(build_modulation_row_map(&time_rows, -1, &layout, &[]).is_err());
        assert!(build_modulation_row_map(&time_rows, 20, &layout, &[]).is_err());
    }

    let tiny = build_text_only_layout(12, &geometry(32, 32, 5)).unwrap();
    let mut temporal_sum = 0.0;
    let mut temporal_weighted = 0.0;
    for (index, position) in tiny.positions.iter().enumerate() {
        temporal_sum += position.temporal;
        temporal_weighted += (index + 1) as f64 * position.temporal;
    }
    assert!((temporal_sum - 339.6666666666667).abs() < 1.0e-10);
    assert!((temporal_weighted - 6498.0).abs() < 1.0e-10);

    let rectangular = build_text_only_layout(6, &geometry(1344, 768, 22)).unwrap();
    let begin = rectangular.segments[2].begin;
    let columns = (rectangular.latent_width / 2) as usize;
    let sqrt_area =
        (f64::from(rectangular.latent_height) * f64::from(rectangular.latent_width)).sqrt();
    let step = 64.0 / sqrt_area;
    let positions = &rectangular.positions;
    assert!((positions[begin + 1].width - positions[begin].width - step).abs() < 1.0e-12);
    assert!((positions[begin + columns].height - positions[begin].height - step).abs() < 1.0e-12);
    assert!(positions[begin].height > 0.0);
    assert!(positions[begin].width < 0.0);

    let mut invalid = geometry(256, 256, 22);
    invalid.latent_width = 15;
    assert!(build_text_only_layout(6, &invalid).is_err());
    assert!(build_text_only_layout(0, &geometry(256, 256, 22)).is_err());
    let mut invalid = geometry(256, 256, 22);
    invalid.latent_width = i32::MAX - 1;
    assert!(build_text_only_layout(6, &invalid).is_err());
}

/// `TestKeyframeConditioning`.
#[test]
fn keyframe_anchors_layouts_rows_and_noise() {
    // Anchor rotary times: goldens captured from numpy float64 evaluation of
    // the reference expression (float(T) + float(spans.sum()) - 5/3) with the
    // released spans construction and numpy pairwise summation order.
    let only_first = keyframe_anchor_times(13, 7, true, false).unwrap();
    assert_eq!(only_first, [13.0]);
    let only_last = keyframe_anchor_times(13, 7, false, true).unwrap();
    assert_eq!(only_last.len(), 1);
    // 0x1.8000000000001p+5
    assert_eq!(only_last[0].to_bits(), 0x4048_0000_0000_0001);
    let pair = keyframe_anchor_times(1300, 47, true, true).unwrap();
    assert_eq!(pair.len(), 2);
    assert_eq!(pair[0], 1300.0);
    // 0x1.866aaaaaaaaaap+10
    assert_eq!(pair[1].to_bits(), 0x4098_66aa_aaaa_aaaa);
    let long_window = keyframe_anchor_times(13, 102, false, true).unwrap();
    // 0x1.252aaaaaaaaa9p+9
    assert_eq!(long_window[0].to_bits(), 0x4082_52aa_aaaa_aaa9);
    assert!(keyframe_anchor_times(13, 1, true, true).is_err());
    assert!(keyframe_anchor_times(0, 47, false, true).is_err());
    assert!(keyframe_anchor_times(13, 47, false, false).unwrap().is_empty());

    // Conditioned packed sequence: [text | condition | audio | video-target]
    // with anchors occupying full target-canvas frame grids at their times.
    {
        let geometry = geometry(512, 512, 22);
        let anchors =
            keyframe_anchor_times(6, geometry.temporal.video_latent_frames, true, true).unwrap();
        let layout = build_keyframe_layout(6, &geometry, &anchors).unwrap();
        let frame_rows = 256; // (32/2) * (32/2)
        assert_eq!(layout.video_condition_rows, 2 * frame_rows);
        assert_eq!(layout.audio_target_rows, 74);
        assert_eq!(layout.rows(), 6 + 512 + 74 + 7 * frame_rows);
        assert_eq!(layout.segments.len(), 4);
        assert_eq!(layout.segments[0].kind, SegmentKind::Text);
        assert_eq!(layout.segments[1].kind, SegmentKind::VideoCondition);
        assert_eq!(layout.segments[1].begin, 6);
        assert_eq!(layout.segments[1].end, 6 + 2 * frame_rows);
        assert_eq!(layout.segments[2].kind, SegmentKind::AudioTarget);
        assert_eq!(layout.segments[3].kind, SegmentKind::VideoTarget);
        let positions = &layout.positions;
        assert_eq!(positions[6].temporal, 6.0);
        assert_eq!(positions[6 + frame_rows].temporal, anchors[1]);
        let target_begin = 6 + 2 * frame_rows + 74;
        assert_eq!(positions[6].height, positions[target_begin].height);
        assert_eq!(positions[6].width, positions[target_begin].width);
        // Audio and video rotary clocks are unchanged by conditioning: they
        // stay pinned to text_rows, not to the sequence offsets.
        assert_eq!(positions[target_begin].temporal, 6.0);
        assert!(
            (positions[6 + frame_rows].temporal
                - (positions[target_begin + 6 * frame_rows].temporal + 5.0))
                .abs()
                < 1.0e-12
        );
        assert!(build_keyframe_layout(6, &geometry, &[]).is_err());
    }

    // Time-row table: one extra shared 0.999 row; text-only schedule plus one.
    {
        let schedule = build_serving_schedule(49).unwrap();
        let plain = build_time_row_schedule(&schedule).unwrap();
        let conditioned = build_conditioned_time_row_schedule(&schedule).unwrap();
        assert_eq!(conditioned.time_rows, plain.time_rows + 1);
        assert_eq!(conditioned.video_rows, plain.video_rows);
        assert_eq!(conditioned.audio_rows, plain.audio_rows);
        assert_eq!(conditioned.condition_rows.len(), 49);
        for &id in &conditioned.condition_rows {
            assert_eq!(id, conditioned.condition_rows[0]);
            assert_ne!(id, conditioned.video_rows[0]);
        }
    }

    // Row map: conditioned rows carry modality 0 (video) at the 0.999 row.
    {
        let geometry = geometry(256, 256, 22);
        let anchors = keyframe_anchor_times(4, 7, true, false).unwrap();
        let layout = build_keyframe_layout(4, &geometry, &anchors).unwrap();
        let schedule = build_serving_schedule(4).unwrap();
        let rows = build_conditioned_time_row_schedule(&schedule).unwrap();
        let map = build_modulation_row_map(&rows, 1, &layout, &[]).unwrap();
        let condition_id = rows.condition_rows[1];
        assert_eq!(map[4], condition_id * 3); // first anchor row
        assert_eq!(map[4 + 1], condition_id * 3);
        assert_eq!(map[layout.segments[2].begin], rows.audio_rows[1] * 3 + 2);
        assert_eq!(map[layout.segments[3].begin], rows.video_rows[1] * 3);
        // A conditioned layout with the unconditioned schedule must be refused.
        let plain_rows = build_time_row_schedule(&schedule).unwrap();
        assert!(build_modulation_row_map(&plain_rows, 1, &layout, &[]).is_err());
    }

    // Request-stream lineage: augmentation noise for each keyframe is drawn
    // first (packed order), then video, then audio.
    {
        const SEED: u64 = 4242;
        const CONDITION_ELEMENTS: usize = 97;
        const VIDEO_ELEMENTS: usize = 24;
        let mut reference = NormalRng::new(SEED);
        let expected_condition: Vec<f32> =
            (0..CONDITION_ELEMENTS).map(|_| reference.next_normal()).collect();
        let expected_video: Vec<f32> =
            (0..VIDEO_ELEMENTS).map(|_| reference.next_normal()).collect();
        let noise =
            build_initial_noise(SEED, &[CONDITION_ELEMENTS], VIDEO_ELEMENTS, 32, 3).unwrap();
        assert_eq!(noise.conditions.len(), 1);
        assert_eq!(noise.conditions[0], expected_condition);
        assert_eq!(noise.video, expected_video);
        assert_eq!(noise.audio.len(), 32 * 2 * 3);
        assert!(build_initial_noise(SEED, &[0], VIDEO_ELEMENTS, 32, 3).is_err());
    }
}

/// `TestPacking`.
#[test]
fn patchify_and_audio_packing_round_trip() {
    const CHANNELS: i32 = 3;
    const TIME: i32 = 2;
    const HEIGHT: i32 = 4;
    const WIDTH: i32 = 6;
    const ELEMENTS: usize = (CHANNELS * TIME * HEIGHT * WIDTH) as usize;
    let latent: Vec<f32> = (0..ELEMENTS).map(|index| index as f32).collect();
    let mut rows = vec![0.0; ELEMENTS];
    let mut round_trip = vec![0.0; ELEMENTS];
    patchify_video(&latent, CHANNELS, TIME, HEIGHT, WIDTH, &mut rows).unwrap();
    let first: [f32; 12] = [0.0, 1.0, 6.0, 7.0, 48.0, 49.0, 54.0, 55.0, 96.0, 97.0, 102.0, 103.0];
    assert_eq!(
        rows[..first.len()].iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        first.map(f32::to_bits)
    );
    unpatchify_video(&rows, CHANNELS, TIME, HEIGHT, WIDTH, &mut round_trip).unwrap();
    assert_eq!(bits(&latent), bits(&round_trip));
    assert!(
        patchify_video(&latent, CHANNELS, TIME, HEIGHT, WIDTH, &mut rows[..ELEMENTS - 1]).is_err()
    );
    assert!(patchify_video(&[], i32::MAX, i32::MAX, 4, 4, &mut []).is_err());

    const AUDIO_CHANNELS: i32 = 4;
    const AUDIO_TIME: i32 = 3;
    const AUDIO_ELEMENTS: usize = (AUDIO_CHANNELS * 2 * AUDIO_TIME) as usize;
    let audio: Vec<f32> = (0..AUDIO_ELEMENTS).map(|index| index as f32).collect();
    let mut packed = vec![0.0; AUDIO_ELEMENTS];
    let mut unpacked = vec![0.0; AUDIO_ELEMENTS];
    pack_audio(&audio, AUDIO_CHANNELS, AUDIO_TIME, &mut packed).unwrap();
    let expected: [f32; 24] = [
        0.0, 6.0, 12.0, 18.0, 1.0, 7.0, 13.0, 19.0, 2.0, 8.0, 14.0, 20.0, 3.0, 9.0, 15.0, 21.0,
        4.0, 10.0, 16.0, 22.0, 5.0, 11.0, 17.0, 23.0,
    ];
    assert_eq!(bits(&packed), bits(&expected));
    unpack_audio(&packed, AUDIO_CHANNELS, AUDIO_TIME, &mut unpacked).unwrap();
    assert_eq!(bits(&audio), bits(&unpacked));
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|value| value.to_bits()).collect()
}

/// `TestNoise`.
#[test]
fn normal_rng_and_initial_noise_match_their_goldens() {
    let expected_u32: [u32; 8] = [
        0x8daf_78a1,
        0x7862_5b1a,
        0x843d_af20,
        0x3314_b8dd,
        0xf33e_7a58,
        0x7a10_c688,
        0x77a0_a5e8,
        0xdba4_433b,
    ];
    let mut rng = NormalRng::new(42);
    for expected in expected_u32 {
        assert_eq!(rng.next_u32(), expected);
    }

    let geometry = geometry(256, 256, 22);
    let video_elements = 24
        * geometry.temporal.video_latent_frames as usize
        * geometry.latent_height as usize
        * geometry.latent_width as usize;
    const AUDIO_CHANNELS: i32 = 32;
    let audio_time = geometry.temporal.audio_latent_frames;
    let audio_elements = (AUDIO_CHANNELS * 2 * audio_time) as usize;
    let first = build_initial_noise(42, &[], video_elements, AUDIO_CHANNELS, audio_time).unwrap();
    let second = build_initial_noise(42, &[], video_elements, AUDIO_CHANNELS, audio_time).unwrap();
    assert_eq!(bits(&first.video), bits(&second.video));
    assert_eq!(bits(&first.audio), bits(&second.audio));
    let mut packed_audio = vec![0.0; audio_elements];
    pack_audio(&first.audio, AUDIO_CHANNELS, audio_time, &mut packed_audio).unwrap();
    assert_ne!(bits(&first.video[..audio_elements]), bits(&packed_audio));
    let mut sequential = NormalRng::new(42);
    let mut expected_video = vec![0.0; video_elements];
    let mut expected_audio_rows = vec![0.0; audio_elements];
    sequential.fill(&mut expected_video);
    sequential.fill(&mut expected_audio_rows);
    assert_eq!(bits(&first.video), bits(&expected_video));
    assert_eq!(bits(&packed_audio), bits(&expected_audio_rows));
    assert_eq!(
        f32_sha256(&[&first.video, &first.audio]),
        "6318dbfea74c61415d470c12c019cda9df6a8491f86b075e403d1c2fc2403b4d",
        "noise 256x256x22 seed42 SHA-256"
    );
    assert!(build_initial_noise(42, &[], 0, AUDIO_CHANNELS, audio_time).is_err());
    assert!(build_initial_noise(42, &[], video_elements, 0, audio_time).is_err());
}

/// `TestReuseAndEulerPlan`.
#[test]
fn reuse_selection_and_euler_plans() {
    let aggressive = build_reuse_selection(20, 3).unwrap();
    let selected = [0, 3, 6, 9, 12, 15, 18, 19];
    assert_eq!(aggressive.len(), 20);
    for (step, &flag) in aggressive.iter().enumerate() {
        assert_eq!(flag, u8::from(selected.contains(&step)), "step {step}");
    }
    assert!(build_reuse_selection(20, 0).is_err());
    assert!(build_reuse_selection(20, 33).is_err());

    let schedule = build_serving_schedule(20).unwrap();
    let mut malformed = schedule.clone();
    malformed.video[2] = malformed.video[1];
    assert!(build_time_row_schedule(&malformed).is_err());
    let plan = build_euler_plan(&schedule, 3).unwrap();
    assert_eq!(plan.len(), 20);
    assert!(plan[0].evaluate);
    assert!(!plan[1].evaluate);
    assert!(plan[3].evaluate);
    assert!(plan[19].evaluate);
    assert_eq!((plan[1].last_evaluated, plan[1].previous_evaluated), (0, -1));
    assert_eq!((plan[4].last_evaluated, plan[4].previous_evaluated), (3, 0));
    for (index, step) in plan.iter().enumerate() {
        let video_timestep = 1.0f32 - schedule.video[index];
        let video_sigma_from_timestep = 1.0f32 - video_timestep;
        let video_ratio = schedule.video[index + 1] / schedule.video[index];
        let audio_timestep = 1.0f32 - schedule.audio[index];
        let audio_sigma_from_timestep = 1.0f32 - audio_timestep;
        let audio_ratio = schedule.audio[index + 1] / schedule.audio[index];
        assert_eq!(step.video_sigma_from_timestep.to_bits(), video_sigma_from_timestep.to_bits());
        assert_eq!(step.audio_sigma_from_timestep.to_bits(), audio_sigma_from_timestep.to_bits());
        assert_eq!(step.video_ratio.to_bits(), video_ratio.to_bits());
        assert_eq!(step.audio_ratio.to_bits(), audio_ratio.to_bits());
        assert!(step.video_sigma_from_timestep > 0.0);
        assert!(step.audio_sigma_from_timestep > 0.0);
        assert!(step.video_ratio >= 0.0 && step.video_ratio < 1.0);
        assert!(step.audio_ratio >= 0.0 && step.audio_ratio < 1.0);
        assert!((-2.0..=2.0).contains(&step.video_extrapolation));
        assert!((-2.0..=2.0).contains(&step.audio_extrapolation));
    }
    for evaluations in [4, 19, 49] {
        let preset_schedule = build_serving_schedule(evaluations).unwrap();
        let preset_plan = build_euler_plan(&preset_schedule, 1).unwrap();
        for (index, item) in preset_plan.iter().enumerate() {
            let video_timestep = 1.0f32 - preset_schedule.video[index];
            let audio_timestep = 1.0f32 - preset_schedule.audio[index];
            assert_eq!(
                item.video_sigma_from_timestep.to_bits(),
                (1.0f32 - video_timestep).to_bits()
            );
            assert_eq!(
                item.audio_sigma_from_timestep.to_bits(),
                (1.0f32 - audio_timestep).to_bits()
            );
            assert_eq!(
                item.video_ratio.to_bits(),
                (preset_schedule.video[index + 1] / preset_schedule.video[index]).to_bits()
            );
            assert_eq!(
                item.audio_ratio.to_bits(),
                (preset_schedule.audio[index + 1] / preset_schedule.audio[index]).to_bits()
            );
        }
    }
}
