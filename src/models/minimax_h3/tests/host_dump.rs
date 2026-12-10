//! WP1's host functions against the C++ host dump, bit for bit: the stage
//! `host/` that `tests/reference/cpp_host_dump.cpp` writes into
//! `GUFO_MINIMAX_H3_FIXTURES` (default `target/minimax-h3`) from Gufo
//! v0.40.0. The tokenizer reads the checkpoint's `FL2VA/tokenizer/
//! tokenizer.json` under `GUFO_H3_MODEL_ROOT`.
//!
//! Compared here: the tokenizer corpus (ids, decoded text, errors, added
//! tokens, vocabulary size); every preset's geometry, sigma schedules, plain
//! and conditioned time rows, Euler steps and factors, reuse selections,
//! text-only layouts for 6, 60 and 1,000 text rows (positions, segments,
//! SHA-256), every step's modulation row map and its SHA-256, and the initial
//! noise for seeds 0, 42 and 2^63; the keyframe cases' anchor times, keyframe
//! layouts, conditioned row maps with the presentation's tags and the
//! conditioned noise; `NormalRng`; and from `misc/` the frame alignment,
//! canvases, geometries, patchify and audio packing, the Euler sweep and the
//! extrapolation ratios; the checkpoint's inventory (tensor and shard counts,
//! read from the indexes and safetensors headers only).
//!
//! Left to their work packages: `presentation/` and the keyframe cases'
//! `presentation/` ids, image rows and rope positions (WP2, only the tags
//! and the id count are read here as inputs), `image/` (WP2),
//! `keyframe_parameters/`, the preset parameters, aliases, selected frames,
//! `valid` and `parameters_json` (WP6, the parameters are read as inputs),
//! `preset/<name>/vae/` and `misc/vae_stitch` (WP5), the keyframe cases'
//! `mix_*` and `condition_rows` (WP5), `misc/encoder_*` (WP5),
//! `misc/gate`, `misc/latent_mean`, `misc/latent_std` (WP4/WP5),
//! `misc/duration`, `misc/parameters_json_scalar`, `misc/telemetry_json*`
//! and `misc/diagnostic` (WP6).

#![cfg(feature = "models")]

use std::fmt::Debug;
use std::path::PathBuf;

use gufo_json::{Limits, Value, parse_value};
use gufo_minimax_h3::runtime::{InspectionOptions, ModelInventory, Phase};
use gufo_minimax_h3::sampling::{
    CANVAS_PIXEL_BUDGET, CANVAS_SHORT_EDGE, GenerationGeometry, NormalRng, PackedLayout,
    SegmentKind, TimeRowSchedule, align_frame_count, build_conditioned_time_row_schedule,
    build_euler_plan, build_initial_noise, build_keyframe_layout, build_modulation_row_map,
    build_reuse_selection, build_serving_schedule, build_text_only_layout, build_time_row_schedule,
    keyframe_anchor_times, modulation_row_map_sha256, pack_audio, packed_layout_sha256,
    patchify_video, resolve_canvas_size, resolve_generation_geometry, unpack_audio,
    unpatchify_video, velocity_extrapolation_ratio, video_latent_frame_count,
};
use gufo_minimax_h3::tokenizer::{Tokenizer, TokenizerOptions};
use sha2::{Digest, Sha256};

/// `kH3VideoLatentChannels` (`denoiser.hpp`).
const VIDEO_LATENT_CHANNELS: usize = 24;
/// `kH3AudioLatentChannels` (`denoiser.hpp`).
const AUDIO_LATENT_CHANNELS: i32 = 32;
/// `kH3VideoVaeLatentChannels` (`video_vae.hpp`).
const VIDEO_VAE_LATENT_CHANNELS: usize = 24;
/// `kH3VideoPatchWidth` (`denoiser.hpp`).
const VIDEO_PATCH_WIDTH: usize = 96;
/// `kSeeds` of the dump.
const SEEDS: [u64; 3] = [0, 42, 1 << 63];
/// The canonical names of `kPresets`.
const PRESETS: [&str; 5] =
    ["exact-512", "exact-1344x768", "fast-384", "aggressive-320", "development-256"];

fn fixtures() -> PathBuf {
    std::env::var_os("GUFO_MINIMAX_H3_FIXTURES").map_or_else(
        || PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../target/minimax-h3"),
        PathBuf::from,
    )
}

fn model_root() -> PathBuf {
    std::env::var_os("GUFO_H3_MODEL_ROOT").map(PathBuf::from).unwrap_or_else(|| {
        panic!("set GUFO_H3_MODEL_ROOT to the MiniMax-H3 snapshot (FL2VA/tokenizer/tokenizer.json)")
    })
}

/// The host stage of the dump: its index and raw tensors.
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
        let index = parse_value(&text, Limits::NONE)
            .unwrap_or_else(|error| panic!("{}: {error:?}", path.display()));
        assert_eq!(
            index.get("schema").and_then(Value::as_str),
            Some("gufo.minimax-h3-reference-dump.v1")
        );
        assert_eq!(index.get("stage").and_then(Value::as_str), Some("host"));
        Self { dir, index }
    }

    fn value(&self, name: &str) -> Option<&Value> {
        self.index.get("values").and_then(|values| values.get(name))
    }

    fn require_value(&self, name: &str) -> &Value {
        self.value(name).unwrap_or_else(|| panic!("dump value {name} is missing"))
    }

    fn string(&self, name: &str) -> &str {
        self.require_value(name)
            .as_str()
            .unwrap_or_else(|| panic!("dump value {name} is no string"))
    }

    fn number(&self, name: &str) -> u64 {
        let value = self
            .require_value(name)
            .as_number()
            .unwrap_or_else(|| panic!("dump value {name} is no number"))
            .value();
        assert!(value >= 0.0 && value.fract() == 0.0, "dump value {name} = {value}");
        value as u64
    }

    fn values_with_prefix<'a>(
        &'a self,
        prefix: &'a str,
    ) -> impl Iterator<Item = (&'a str, &'a Value)> {
        self.index
            .get("values")
            .and_then(Value::as_object)
            .expect("index.json has values")
            .members()
            .iter()
            .filter_map(move |(key, value)| key.strip_prefix(prefix).map(|rest| (rest, value)))
    }

    fn has_tensor(&self, name: &str) -> bool {
        self.index.get("tensors").and_then(|tensors| tensors.get(name)).is_some()
    }

    /// The raw bytes of tensor `name` after checking its dtype, size and
    /// SHA-256; its shape.
    fn tensor(&self, name: &str, dtype: &str) -> (Vec<u8>, Vec<u64>) {
        let entry = self
            .index
            .get("tensors")
            .and_then(|tensors| tensors.get(name))
            .unwrap_or_else(|| panic!("dump tensor {name} is missing"));
        assert_eq!(entry.get("dtype").and_then(Value::as_str), Some(dtype), "{name} dtype");
        let file = entry.get("file").and_then(Value::as_str).expect("tensor file");
        let bytes = std::fs::read(self.dir.join(file))
            .unwrap_or_else(|error| panic!("{name}: {file}: {error}"));
        let expected_bytes = entry.get("bytes").and_then(Value::as_number).map(|n| n.value());
        assert_eq!(Some(bytes.len() as f64), expected_bytes, "{name} byte count");
        let sha256 = hex(&Sha256::digest(&bytes));
        assert_eq!(
            Some(sha256.as_str()),
            entry.get("sha256").and_then(Value::as_str),
            "{name} SHA-256"
        );
        let shape = entry
            .get("shape")
            .and_then(Value::as_array)
            .expect("tensor shape")
            .iter()
            .map(|dimension| dimension.as_number().expect("dimension").value() as u64)
            .collect();
        (bytes, shape)
    }

    fn u8s(&self, name: &str) -> Vec<u8> {
        self.tensor(name, "u8").0
    }

    fn u32s(&self, name: &str) -> Vec<u32> {
        words(&self.tensor(name, "u32").0, u32::from_le_bytes)
    }

    fn i32s(&self, name: &str) -> Vec<i32> {
        words(&self.tensor(name, "i32").0, i32::from_le_bytes)
    }

    fn u64s(&self, name: &str) -> Vec<u64> {
        words(&self.tensor(name, "u64").0, u64::from_le_bytes)
    }

    fn f32s(&self, name: &str) -> Vec<f32> {
        words(&self.tensor(name, "f32").0, f32::from_le_bytes)
    }

    fn f64s(&self, name: &str) -> Vec<f64> {
        words(&self.tensor(name, "f64").0, f64::from_le_bytes)
    }
}

fn words<const N: usize, T>(bytes: &[u8], decode: fn([u8; N]) -> T) -> Vec<T> {
    let (chunks, rest) = bytes.as_chunks::<N>();
    assert!(rest.is_empty(), "{} bytes are no whole number of {N}-byte words", bytes.len());
    chunks.iter().map(|&chunk| decode(chunk)).collect()
}

fn hex(digest: &[u8]) -> String {
    digest.iter().map(|byte| format!("{byte:02x}")).collect()
}

/// Equal element for element; otherwise the first index and the count.
fn assert_same<T: PartialEq + Debug>(name: &str, got: &[T], want: &[T]) {
    assert_eq!(got.len(), want.len(), "{name}: length");
    let mismatches: Vec<usize> = (0..got.len()).filter(|&i| got[i] != want[i]).collect();
    if let Some(&first) = mismatches.first() {
        panic!(
            "{name}: {} of {} elements differ; first at {first}: got {:?}, C++ {:?}",
            mismatches.len(),
            got.len(),
            got[first],
            want[first]
        );
    }
}

/// Bit-equal f32; otherwise the first index, the count and the largest
/// absolute difference.
fn assert_f32_bits(name: &str, got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len(), "{name}: length");
    let mut count = 0;
    let mut first = None;
    let mut max_diff = 0.0f64;
    for (index, (&a, &b)) in got.iter().zip(want).enumerate() {
        if a.to_bits() != b.to_bits() {
            count += 1;
            first.get_or_insert(index);
            max_diff = max_diff.max((f64::from(a) - f64::from(b)).abs());
        }
    }
    if let Some(first) = first {
        panic!(
            "{name}: {count} of {} f32 differ; first at {first}: got {:e} ({:#010x}), C++ {:e} \
             ({:#010x}); max abs diff {max_diff:e}",
            got.len(),
            got[first],
            got[first].to_bits(),
            want[first],
            want[first].to_bits()
        );
    }
}

fn assert_f64_bits(name: &str, got: &[f64], want: &[f64]) {
    assert_eq!(got.len(), want.len(), "{name}: length");
    let mut count = 0;
    let mut first = None;
    let mut max_diff = 0.0f64;
    for (index, (&a, &b)) in got.iter().zip(want).enumerate() {
        if a.to_bits() != b.to_bits() {
            count += 1;
            first.get_or_insert(index);
            max_diff = max_diff.max((a - b).abs());
        }
    }
    if let Some(first) = first {
        panic!(
            "{name}: {count} of {} f64 differ; first at {first}: got {:e} ({:#018x}), C++ {:e} \
             ({:#018x}); max abs diff {max_diff:e}",
            got.len(),
            got[first],
            got[first].to_bits(),
            want[first],
            want[first].to_bits()
        );
    }
}

fn segment_kind(kind: SegmentKind) -> u64 {
    // `SegmentKind`'s `std::uint8_t` values.
    match kind {
        SegmentKind::Text => 0,
        SegmentKind::AudioTarget => 1,
        SegmentKind::VideoTarget => 2,
        SegmentKind::VideoCondition => 3,
    }
}

fn geometry_values(geometry: &GenerationGeometry) -> [i32; 7] {
    [
        geometry.width,
        geometry.height,
        geometry.latent_width,
        geometry.latent_height,
        geometry.temporal.frames,
        geometry.temporal.video_latent_frames,
        geometry.temporal.audio_latent_frames,
    ]
}

fn video_elements(geometry: &GenerationGeometry) -> usize {
    VIDEO_LATENT_CHANNELS
        * geometry.temporal.video_latent_frames as usize
        * geometry.latent_height as usize
        * geometry.latent_width as usize
}

/// `DumpSchedule`: the schedule, both time-row tables, the Euler plan and
/// the reuse selection under `prefix`.
fn check_schedule(dump: &Dump, prefix: &str, evaluations: i32, reuse: i32) {
    let schedule = build_serving_schedule(evaluations).expect("schedule");
    assert_f32_bits(
        &format!("{prefix}sigma_video"),
        &schedule.video,
        &dump.f32s(&format!("{prefix}sigma_video")),
    );
    assert_f32_bits(
        &format!("{prefix}sigma_audio"),
        &schedule.audio,
        &dump.f32s(&format!("{prefix}sigma_audio")),
    );
    for conditioned in [false, true] {
        let rows = if conditioned {
            build_conditioned_time_row_schedule(&schedule)
        } else {
            build_time_row_schedule(&schedule)
        }
        .expect("time rows");
        let p = format!("{prefix}{}time_", if conditioned { "conditioned_" } else { "" });
        for (name, ours) in [
            ("video_rows", &rows.video_rows),
            ("audio_rows", &rows.audio_rows),
            ("condition_rows", &rows.condition_rows),
        ] {
            let key = format!("{p}{name}");
            assert_same(&key, ours, &dump.u32s(&key));
        }
        assert_eq!(u64::from(rows.time_rows), dump.number(&format!("{p}rows")), "{p}rows");
    }
    let plan = build_euler_plan(&schedule, reuse).expect("Euler plan");
    let mut steps = Vec::new();
    let mut factors = Vec::new();
    for step in &plan {
        steps.extend([i32::from(step.evaluate), step.last_evaluated, step.previous_evaluated]);
        factors.extend([
            step.video_sigma_from_timestep,
            step.audio_sigma_from_timestep,
            step.video_ratio,
            step.audio_ratio,
            step.video_extrapolation,
            step.audio_extrapolation,
        ]);
    }
    assert_same(
        &format!("{prefix}euler_steps"),
        &steps,
        &dump.i32s(&format!("{prefix}euler_steps")),
    );
    assert_f32_bits(
        &format!("{prefix}euler_factors"),
        &factors,
        &dump.f32s(&format!("{prefix}euler_factors")),
    );
    let selection = build_reuse_selection(evaluations, reuse).expect("reuse selection");
    assert_same(
        &format!("{prefix}reuse_selection"),
        &selection,
        &dump.u8s(&format!("{prefix}reuse_selection")),
    );
}

/// `DumpLayout`.
fn check_layout(dump: &Dump, prefix: &str, layout: &PackedLayout) {
    let positions: Vec<f64> = layout
        .positions
        .iter()
        .flat_map(|position| [position.temporal, position.height, position.width])
        .collect();
    assert_f64_bits(
        &format!("{prefix}positions"),
        &positions,
        &dump.f64s(&format!("{prefix}positions")),
    );
    let segments: Vec<u64> = layout
        .segments
        .iter()
        .flat_map(|segment| [segment.begin as u64, segment.end as u64, segment_kind(segment.kind)])
        .collect();
    assert_same(&format!("{prefix}segments"), &segments, &dump.u64s(&format!("{prefix}segments")));
    for (name, ours) in [
        ("text_rows", layout.text_rows),
        ("audio_target_rows", layout.audio_target_rows),
        ("video_target_rows", layout.video_target_rows),
        ("video_condition_rows", layout.video_condition_rows),
    ] {
        assert_eq!(ours as u64, dump.number(&format!("{prefix}{name}")), "{prefix}{name}");
    }
    assert_eq!(
        packed_layout_sha256(layout),
        dump.string(&format!("{prefix}sha256")),
        "{prefix}sha256"
    );
}

/// `DumpRowMaps`.
fn check_row_maps(
    dump: &Dump,
    prefix: &str,
    rows: &TimeRowSchedule,
    steps: i32,
    layout: &PackedLayout,
    tags: &[u8],
) {
    let mut maps = Vec::new();
    let mut hashes = Vec::new();
    for step in 0..steps {
        let map = build_modulation_row_map(rows, step, layout, tags).expect("row map");
        hashes.push(modulation_row_map_sha256(&map));
        maps.extend(map);
    }
    assert_same(&format!("{prefix}row_maps"), &maps, &dump.u32s(&format!("{prefix}row_maps")));
    let expected: Vec<&str> = dump
        .require_value(&format!("{prefix}row_map_sha256"))
        .as_array()
        .expect("row-map hashes")
        .iter()
        .map(|hash| hash.as_str().expect("hash"))
        .collect();
    let hashes: Vec<&str> = hashes.iter().map(String::as_str).collect();
    assert_same(&format!("{prefix}row_map_sha256"), &hashes, &expected);
}

/// `DumpNoise`.
fn check_noise(
    dump: &Dump,
    prefix: &str,
    seed: u64,
    conditions: &[usize],
    geometry: &GenerationGeometry,
) {
    let noise = build_initial_noise(
        seed,
        conditions,
        video_elements(geometry),
        AUDIO_LATENT_CHANNELS,
        geometry.temporal.audio_latent_frames,
    )
    .expect("initial noise");
    assert_f32_bits(&format!("{prefix}video"), &noise.video, &dump.f32s(&format!("{prefix}video")));
    assert_f32_bits(&format!("{prefix}audio"), &noise.audio, &dump.f32s(&format!("{prefix}audio")));
    assert_eq!(noise.conditions.len(), conditions.len());
    for (index, condition) in noise.conditions.iter().enumerate() {
        let key = format!("{prefix}condition_{index}");
        assert_f32_bits(&key, condition, &dump.f32s(&key));
    }
    assert!(!dump.has_tensor(&format!("{prefix}condition_{}", conditions.len())));
}

/// `DumpTokenizer`: the corpus, the added tokens and the vocabulary size.
#[test]
fn tokenizer_matches_the_cpp_dump() {
    let dump = Dump::open();
    let path = model_root().join("FL2VA/tokenizer/tokenizer.json");
    let tokenizer = Tokenizer::load(&path, &TokenizerOptions::default())
        .unwrap_or_else(|error| panic!("{}: {}", path.display(), error.message()));
    let count = dump.number("tokenizer/count");
    let mut failures = Vec::new();
    for index in 0..count {
        let prefix = format!("tokenizer/{index}/");
        let prompt = String::from_utf8(dump.u8s(&format!("{prefix}prompt"))).expect("UTF-8 corpus");
        let error = dump.string(&format!("{prefix}error"));
        match tokenizer.encode_prompt(&prompt) {
            Err(ours) if ours.message() != error => {
                failures.push(format!("{index}: error {:?}, C++ {error:?}", ours.message()));
            }
            Err(_) => {}
            Ok(_) if !error.is_empty() => failures.push(format!("{index}: encoded, C++ {error:?}")),
            Ok(ids) => {
                let expected = dump.u32s(&format!("{prefix}ids"));
                if ids != expected {
                    let first = ids.iter().zip(&expected).position(|(a, b)| a != b);
                    failures.push(format!(
                        "{index} ({} bytes): {} ids, C++ {}; first difference at {first:?}: ours \
                         {:?}, C++ {:?}",
                        prompt.len(),
                        ids.len(),
                        expected.len(),
                        first.map(|i| &ids[i.saturating_sub(2)..(i + 3).min(ids.len())]),
                        first.map(|i| &expected[i.saturating_sub(2)..(i + 3).min(expected.len())]),
                    ));
                    continue;
                }
                let decoded_key = format!("{prefix}decoded");
                match tokenizer.decode(&ids) {
                    Ok(text) if dump.has_tensor(&decoded_key) => {
                        if text.as_bytes() != dump.u8s(&decoded_key).as_slice() {
                            failures.push(format!("{index}: decoded text differs"));
                        }
                    }
                    Ok(_) => failures.push(format!("{index}: decoded, C++ failed")),
                    Err(ours) => {
                        let expected =
                            dump.value(&format!("{prefix}decode_error")).and_then(Value::as_str);
                        if expected != Some(ours.message()) {
                            failures.push(format!(
                                "{index}: decode error {:?}, C++ {expected:?}",
                                ours.message()
                            ));
                        }
                    }
                }
            }
        }
    }
    for (spelling, value) in dump.values_with_prefix("tokenizer/added/") {
        let expected = value.as_number().map(|number| number.value() as u32);
        let ours = tokenizer.added_token_id(spelling);
        if ours != expected {
            failures.push(format!("added token {spelling}: {ours:?}, C++ {expected:?}"));
        }
    }
    if tokenizer.vocabulary_size() as u64 != dump.number("tokenizer/vocabulary_size") {
        failures.push(format!("vocabulary size {}", tokenizer.vocabulary_size()));
    }
    assert!(failures.is_empty(), "tokenizer differs from C++:\n{}", failures.join("\n"));
}

/// `DumpPresets`: everything WP1 computes for every preset.
#[test]
fn presets_match_the_cpp_dump() {
    let dump = Dump::open();
    for name in PRESETS {
        let prefix = format!("preset/{name}/");
        let parameters = dump.i32s(&format!("{prefix}parameters"));
        let (width, height, frames, evaluations, reuse) =
            (parameters[0], parameters[1], parameters[4], parameters[5], parameters[7]);
        let geometry = resolve_generation_geometry(width, height, frames)
            .unwrap_or_else(|error| panic!("{name}: {}", error.message()));
        assert_same(
            &format!("{prefix}geometry"),
            &geometry_values(&geometry),
            &dump.i32s(&format!("{prefix}geometry")),
        );
        check_schedule(&dump, &prefix, evaluations, reuse);
        let schedule = build_serving_schedule(evaluations).expect("schedule");
        let time_rows = build_time_row_schedule(&schedule).expect("time rows");
        for text_rows in [6, 60, 1000] {
            let layout_prefix = format!("{prefix}layout_{text_rows}/");
            let layout = build_text_only_layout(text_rows, &geometry).expect("layout");
            check_layout(&dump, &layout_prefix, &layout);
            check_row_maps(&dump, &layout_prefix, &time_rows, evaluations, &layout, &[]);
        }
        for seed in SEEDS {
            check_noise(&dump, &format!("{prefix}noise_{seed}/"), seed, &[], &geometry);
        }
    }
}

/// `DumpKeyframeCases`: anchors, keyframe layouts, conditioned row maps and
/// conditioned noise.
#[test]
fn keyframe_cases_match_the_cpp_dump() {
    let dump = Dump::open();
    // `DumpKeyframeCases`'s table, with the presets' canonical names.
    let cases = [
        ("dev-first-512", "development-256", 512, 512, true, false),
        ("dev-first-512-last", "development-256", 512, 512, true, true),
        ("exact-first-1664x928-last", "exact-512", 1664, 928, true, true),
        ("exact-last-928x1664", "exact-512", 928, 1664, false, true),
        ("exact-1344x768-first-1664x928-last", "exact-1344x768", 1664, 928, true, true),
    ];
    for (case, preset, anchor_width, anchor_height, first, last) in cases {
        let prefix = format!("keyframe/{case}/");
        let parameters = dump.i32s(&format!("preset/{preset}/parameters"));
        let (frames, evaluations) = (parameters[4], parameters[5]);
        // `ResolveKeyframeParameters` (WP6) as the dump gives it.
        let resolved = dump
            .require_value(&format!("keyframe_parameters/{preset}/{anchor_width}x{anchor_height}"))
            .as_array()
            .expect("keyframe parameters");
        let internal = |index: usize| resolved[index].as_number().expect("size").value() as i32;
        let geometry = resolve_generation_geometry(internal(0), internal(1), frames)
            .unwrap_or_else(|error| panic!("{case}: {}", error.message()));
        let count = usize::from(first) + usize::from(last);
        let tags = dump.u8s(&format!("{prefix}presentation/tags"));
        let text_rows = tags.len();
        let anchors =
            keyframe_anchor_times(text_rows, geometry.temporal.video_latent_frames, first, last)
                .unwrap_or_else(|error| panic!("{case}: {}", error.message()));
        assert_eq!(anchors.len(), count);
        assert_f64_bits(
            &format!("{prefix}anchor_temporal"),
            &anchors,
            &dump.f64s(&format!("{prefix}anchor_temporal")),
        );
        let layout = build_keyframe_layout(text_rows, &geometry, &anchors)
            .unwrap_or_else(|error| panic!("{case}: {}", error.message()));
        check_layout(&dump, &format!("{prefix}layout/"), &layout);
        let schedule = build_serving_schedule(evaluations).expect("schedule");
        let time_rows = build_conditioned_time_row_schedule(&schedule).expect("time rows");
        check_row_maps(&dump, &format!("{prefix}layout/"), &time_rows, evaluations, &layout, &tags);
        let latent_elements = VIDEO_VAE_LATENT_CHANNELS
            * geometry.latent_height as usize
            * geometry.latent_width as usize;
        check_noise(
            &dump,
            &format!("{prefix}noise_42/"),
            42,
            &vec![latent_elements; count],
            &geometry,
        );
    }
}

/// `DumpRng`.
/// The inventory of the checkpoint under `GUFO_H3_MODEL_ROOT` against the
/// embedded source manifest: only the indexes and the shards' headers are
/// read, as the dump's `ModelInventory::Inspect` did.
#[test]
fn inventory_matches_the_cpp_dump() {
    let dump = Dump::open();
    let inventory = ModelInventory::inspect(&model_root(), None, &InspectionOptions::default())
        .unwrap_or_else(|error| panic!("{}", error.message()));
    assert_eq!(inventory.tensors().len() as u64, dump.number("misc/inventory/tensors"));
    assert_eq!(inventory.shards().len() as u64, dump.number("misc/inventory/shards"));
    let telemetry = inventory.telemetry();
    assert_eq!(
        (telemetry.payload_bytes_read, telemetry.mapped_bytes, telemetry.device_bytes),
        (0, 0, 0)
    );
    assert!(telemetry.safetensors_header_bytes_read > 0 && telemetry.json_bytes_read > 0);
    // Every phase has tensors; the AdaLN and time projections leave the core.
    for phase in [
        Phase::PromptEncoder,
        Phase::AdaLnPrecompute,
        Phase::DitCore,
        Phase::VisualVae,
        Phase::AudioVae,
    ] {
        assert!(!inventory.tensors_for_phase(phase).is_empty(), "{}", phase.name());
    }
    for tensor in inventory.tensors() {
        assert_eq!(inventory.find_tensor(&tensor.name), Some(tensor));
        let elements: u64 = tensor.shape.iter().product();
        assert_eq!(elements * tensor.dtype.size() as u64, tensor.payload_bytes, "{}", tensor.name);
    }
}

#[test]
fn normal_rng_matches_the_cpp_dump() {
    let dump = Dump::open();
    for seed in SEEDS {
        let prefix = format!("rng/{seed}/");
        let mut bits = NormalRng::new(seed);
        let words: Vec<u32> = (0..1024).map(|_| bits.next_u32()).collect();
        assert_same(&format!("{prefix}next_u32"), &words, &dump.u32s(&format!("{prefix}next_u32")));
        let mut normals = NormalRng::new(seed);
        let values: Vec<f32> = (0..1025).map(|_| normals.next_normal()).collect();
        assert_f32_bits(
            &format!("{prefix}next_normal"),
            &values,
            &dump.f32s(&format!("{prefix}next_normal")),
        );
        let mut filled = NormalRng::new(seed);
        let mut fill = vec![0.0; 4097];
        filled.fill(&mut fill);
        assert_f32_bits(&format!("{prefix}fill"), &fill, &dump.f32s(&format!("{prefix}fill")));
    }
}

fn outcome<T>(
    result: Result<T, gufo_minimax_h3::Error>,
    format: impl FnOnce(T) -> String,
) -> String {
    match result {
        Ok(value) => format(value),
        Err(error) => format!("error: {}", error.message()),
    }
}

/// `DumpMisc`: WP1's part.
#[test]
fn misc_matches_the_cpp_dump() {
    let dump = Dump::open();

    let aligned: Vec<i32> = (-1..=400)
        .flat_map(|frames| [frames, align_frame_count(frames), video_latent_frame_count(frames)])
        .collect();
    assert_same("misc/frame_alignment", &aligned, &dump.i32s("misc/frame_alignment"));

    let mut canvases = 0;
    for (key, value) in dump.values_with_prefix("misc/canvas/") {
        let (aspect, edge) = key.split_once('@').expect("canvas key");
        let (width, height) = aspect.split_once(':').expect("canvas aspect");
        let (width, height): (f64, f64) = (width.parse().unwrap(), height.parse().unwrap());
        let short_edge: i32 = edge.parse().unwrap();
        let budget = if short_edge == CANVAS_SHORT_EDGE {
            CANVAS_PIXEL_BUDGET
        } else {
            i64::from(short_edge) * i64::from(short_edge)
        };
        let ours = outcome(resolve_canvas_size(width, height, short_edge, budget), |canvas| {
            format!("{}x{}", canvas.width, canvas.height)
        });
        assert_eq!(Some(ours.as_str()), value.as_str(), "misc/canvas/{key}");
        canvases += 1;
    }
    assert_eq!(canvases, 45);

    let mut geometries = 0;
    for (key, value) in dump.values_with_prefix("misc/geometry/") {
        let sizes: Vec<i32> = key.split('x').map(|size| size.parse().unwrap()).collect();
        let ours = outcome(resolve_generation_geometry(sizes[0], sizes[1], sizes[2]), |g| {
            format!(
                "{},{},{},{},{}",
                g.latent_width,
                g.latent_height,
                g.temporal.frames,
                g.temporal.video_latent_frames,
                g.temporal.audio_latent_frames
            )
        });
        assert_eq!(Some(ours.as_str()), value.as_str(), "misc/geometry/{key}");
        geometries += 1;
    }
    assert_eq!(geometries, 6);

    // Patchify and audio packing of the dumped inputs on the dev geometry.
    let geometry = resolve_generation_geometry(256, 256, 22).expect("dev geometry");
    let latent = dump.f32s("misc/patchify/latent");
    assert_eq!(latent.len(), video_elements(&geometry));
    let (channels, time) = (VIDEO_LATENT_CHANNELS as i32, geometry.temporal.video_latent_frames);
    let mut rows = vec![0.0; latent.len()];
    patchify_video(
        &latent,
        channels,
        time,
        geometry.latent_height,
        geometry.latent_width,
        &mut rows,
    )
    .expect("patchify");
    let (expected_rows, shape) = dump.tensor("misc/patchify/rows", "f32");
    assert_eq!(shape, [(latent.len() / VIDEO_PATCH_WIDTH) as u64, VIDEO_PATCH_WIDTH as u64]);
    assert_f32_bits("misc/patchify/rows", &rows, &words(&expected_rows, f32::from_le_bytes));
    let mut back = vec![0.0; latent.len()];
    unpatchify_video(
        &rows,
        channels,
        time,
        geometry.latent_height,
        geometry.latent_width,
        &mut back,
    )
    .expect("unpatchify");
    assert_f32_bits("misc/patchify/round trip", &back, &latent);
    assert_eq!(dump.require_value("misc/patchify/round_trip").as_bool(), Some(true));

    let audio = dump.f32s("misc/pack_audio/latent");
    let audio_time = geometry.temporal.audio_latent_frames;
    assert_eq!(audio.len(), (AUDIO_LATENT_CHANNELS * 2 * audio_time) as usize);
    let mut audio_rows = vec![0.0; audio.len()];
    pack_audio(&audio, AUDIO_LATENT_CHANNELS, audio_time, &mut audio_rows).expect("pack audio");
    assert_f32_bits("misc/pack_audio/rows", &audio_rows, &dump.f32s("misc/pack_audio/rows"));
    let mut audio_back = vec![0.0; audio.len()];
    unpack_audio(&audio_rows, AUDIO_LATENT_CHANNELS, audio_time, &mut audio_back)
        .expect("unpack audio");
    assert_f32_bits("misc/pack_audio/round trip", &audio_back, &audio);
    assert_eq!(dump.require_value("misc/pack_audio/round_trip").as_bool(), Some(true));

    // The Euler sweep: errors, step counts and the small plans in full.
    for evaluations in [2, 3, 4, 19, 49, 1000, 1, 1001] {
        for reuse in [1, 2, 3, 32, 33] {
            let key = format!("misc/euler/{evaluations}-{reuse}");
            let schedule = match build_serving_schedule(evaluations) {
                Ok(schedule) => schedule,
                Err(error) => {
                    assert_eq!(dump.string(&key), format!("error: {}", error.message()), "{key}");
                    continue;
                }
            };
            let plan = match build_euler_plan(&schedule, reuse) {
                Ok(plan) => plan,
                Err(error) => {
                    assert_eq!(dump.string(&key), format!("error: {}", error.message()), "{key}");
                    continue;
                }
            };
            if evaluations <= 49 && reuse <= 3 {
                assert!(dump.value(&key).is_none(), "{key} is a directory in the dump");
                check_schedule(&dump, &format!("{key}/"), evaluations, reuse);
            } else {
                assert_eq!(dump.string(&key), format!("{} steps", plan.len()), "{key}");
            }
        }
    }

    let (ratios, shape) = dump.tensor("misc/extrapolation_ratio", "f32");
    assert_eq!(shape, [5, 5]);
    let ratios = words(&ratios, f32::from_le_bytes);
    let (rows, rest) = ratios.as_chunks::<5>();
    assert!(rest.is_empty());
    let ours: Vec<f32> = rows
        .iter()
        .flat_map(|row| {
            let ratio = velocity_extrapolation_ratio(row[0], row[1], row[2], row[3] != 0.0);
            [row[0], row[1], row[2], row[3], ratio]
        })
        .collect();
    assert_f32_bits("misc/extrapolation_ratio", &ours, &ratios);
}
