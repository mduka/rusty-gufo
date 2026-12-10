//! End-to-end generations against the C++ CLI runs of Gufo v0.40.0 (the
//! night runbook's N1.1 and N1.7, `gufo video ... --seed 42 "A red fox
//! walking through snow"` with the pinned manifest): the model of `gufo
//! video` generates the same request and its outputs must equal the C++
//! ones. PPM frames, the final latents (`video_final.f32`,
//! `audio_final.f32`, `manifest.json`) and the parameters report are
//! compared byte for byte; the telemetry report by its keys and its
//! deterministic values; an MP4 by the stream facts `ffprobe` reports (the
//! encoder's bytes are not part of the contract).
//!
//! Fixtures under `$GUFO_MINIMAX_H3_FIXTURES` (default
//! `target/minimax-h3`): `cli/<case>/{frames/frame-NNNN.ppm,
//! latents/{video_final.f32,audio_final.f32,manifest.json}, parameters.json,
//! report.json[, video.mp4]}` for the cases `dev`, `dev-keyframe` and
//! `exact`, and `host/keyframe-1664x928.png` (`cpp_host_dump`). The weights
//! come from `$GUFO_H3_MODEL_ROOT`; the keyframe case also reads Gufo's
//! `tests/fixtures/minimax_h3/video-vae-encoder-keyframe-512.png` from
//! `$GUFO_H3_KEYFRAME_512`. Each generation loads the 37 GiB DiT core, so
//! every test is ignored and runs on demand, one at a time:
//!
//! cargo test --profile gpu-test -p gufo-minimax-h3 --features gpu,models --test e2e_model -- --ignored --test-threads 1

#![cfg(all(feature = "gpu", feature = "models"))]
#![allow(clippy::unwrap_used)]

use std::path::{Path, PathBuf};
use std::sync::Mutex;

use gufo_ext_video::{VideoModel as _, VideoRequest};
use gufo_minimax_h3::MinimaxH3;
use gufo_minimax_h3::presets::resolve_generation_preset;
use sha2::{Digest as _, Sha256};

/// One generation at a time: each holds tens of GiB.
static SERIAL: Mutex<()> = Mutex::new(());

const PROMPT: &str = "A red fox walking through snow";
const SEED: u64 = 42;

/// Telemetry values that do not depend on timing or the machine's state.
const DETERMINISTIC_TELEMETRY: [&str; 21] = [
    "schema",
    "prompt_tokens",
    "internal_width",
    "internal_height",
    "output_width",
    "output_height",
    "inventory_json_bytes",
    "inventory_header_bytes",
    "inventory_payload_bytes",
    "prompt_weight_bytes",
    "denoiser_evaluations",
    "denoiser_core_weight_bytes",
    "denoiser_core_gemm_plan_validations",
    "prompt_dispatches",
    "denoiser_dispatches",
    "denoiser_attention_kernel",
    "video_vae_dispatches",
    "audio_vae_dispatches",
    "media_video_bytes",
    "media_audio_bytes",
    "media_child_status",
];

fn env_path(name: &str) -> PathBuf {
    std::env::var_os(name)
        .map(PathBuf::from)
        .unwrap_or_else(|| panic!("{name} is not set: the test needs it (see the module doc)"))
}

fn model_root() -> PathBuf {
    let root = env_path("GUFO_H3_MODEL_ROOT");
    assert!(
        root.join("FL2VA/model_index.json").is_file(),
        "{} is not the MiniMaxAI/MiniMax-H3 checkpoint (FL2VA/model_index.json missing)",
        root.display()
    );
    root
}

fn fixtures() -> PathBuf {
    std::env::var_os("GUFO_MINIMAX_H3_FIXTURES")
        .map(PathBuf::from)
        .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../target/minimax-h3"))
}

/// The C++ CLI run of `case`, which must exist.
fn reference(case: &str) -> PathBuf {
    let directory = fixtures().join("cli").join(case);
    assert!(
        directory.join("parameters.json").is_file(),
        "{} misses the C++ CLI run (night runbook N1.1/N1.7)",
        directory.display()
    );
    directory
}

fn sha256_hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes).iter().map(|byte| format!("{byte:02x}")).collect()
}

/// The file names in `directory`, sorted.
fn names(directory: &Path) -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir(directory)
        .unwrap_or_else(|error| panic!("{}: {error}", directory.display()))
        .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    names.sort();
    names
}

/// Every file of `theirs` byte-equal in `ours`, and no other.
fn assert_same_files(ours: &Path, theirs: &Path) {
    assert_eq!(names(ours), names(theirs), "{} and {}", ours.display(), theirs.display());
    for name in names(theirs) {
        let (mine, reference) = (ours.join(&name), theirs.join(&name));
        let (mine, reference) = (std::fs::read(&mine).unwrap(), std::fs::read(&reference).unwrap());
        if mine != reference {
            let first = mine.iter().zip(&reference).position(|(a, b)| a != b);
            panic!(
                "{name} differs from the C++ run: {} vs {} bytes, first difference at {first:?}, \
                 sha256 {} vs {}",
                mine.len(),
                reference.len(),
                sha256_hex(&mine),
                sha256_hex(&reference)
            );
        }
    }
}

/// The top-level `"key": value` lines of a report Gufo's way (one member
/// per line).
fn members(report: &str) -> Vec<(String, String)> {
    report
        .lines()
        .filter_map(|line| line.strip_prefix("  \""))
        .filter_map(|line| line.split_once("\": "))
        .map(|(key, value)| (key.to_owned(), value.trim_end_matches(',').to_owned()))
        .collect()
}

fn assert_same_telemetry(ours: &str, theirs: &str) {
    let (ours, theirs) = (members(ours), members(theirs));
    let keys = |members: &[(String, String)]| -> Vec<String> {
        members.iter().map(|(key, _)| key.clone()).collect()
    };
    assert_eq!(keys(&ours), keys(&theirs), "the telemetry reports' keys differ");
    let mut differences = Vec::new();
    for ((key, mine), (_, reference)) in ours.iter().zip(&theirs) {
        if DETERMINISTIC_TELEMETRY.contains(&key.as_str()) && mine != reference {
            differences.push(format!("{key}: {mine} vs C++ {reference}"));
        }
    }
    assert!(differences.is_empty(), "telemetry differs:\n{}", differences.join("\n"));
}

/// The stream facts of an MP4 as `ffprobe` lists them.
fn stream_facts(path: &Path) -> String {
    let output = std::process::Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-show_entries",
            "stream=codec_name,profile,width,height,pix_fmt,r_frame_rate,avg_frame_rate,\
             sample_rate,channels,start_time,duration,nb_frames",
            "-of",
            "compact",
        ])
        .arg(path)
        .output()
        .unwrap();
    assert!(output.status.success(), "ffprobe {}: {:?}", path.display(), output);
    String::from_utf8(output.stdout).unwrap()
}

/// Generates `request` with the model of `gufo video` into `output`, as
/// the CLI does, and compares everything the C++ run wrote.
fn generate_and_compare(case: &str, preset: &str, edit: impl FnOnce(&mut VideoRequest)) {
    let _serial = SERIAL.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let theirs = reference(case);
    let output = tempfile::tempdir().unwrap();
    let ours = output.path();
    let mut request = VideoRequest {
        prompt: PROMPT.to_owned(),
        seed: SEED,
        parameters: resolve_generation_preset(preset).unwrap(),
        latents_directory: Some(ours.join("latents")),
        ..VideoRequest::default()
    };
    if theirs.join("frames").is_dir() {
        request.frames_directory = Some(ours.join("frames"));
    }
    if request.parameters.mux {
        request.output_path = Some(ours.join("video.mp4"));
    }
    edit(&mut request);
    let model = MinimaxH3::new(model_root());
    let parameters = model.parameters_json(
        &request.parameters,
        request.seed,
        &sha256_hex(request.prompt.as_bytes()),
    );
    assert_eq!(
        parameters,
        std::fs::read_to_string(theirs.join("parameters.json")).unwrap(),
        "the parameters report differs"
    );
    let mut phases = Vec::new();
    let telemetry = model
        .generate(&request, &|| false, &mut |phase, completed, total| {
            phases.push(format!("{phase} {completed}/{total}"));
        })
        .unwrap_or_else(|error| panic!("{case}: {error}"));
    assert!(phases.first().is_some_and(|phase| phase == "inventory 0/1"), "{phases:?}");
    if request.frames_directory.is_some() {
        assert_same_files(&ours.join("frames"), &theirs.join("frames"));
    }
    assert_same_files(&ours.join("latents"), &theirs.join("latents"));
    assert_same_telemetry(
        &model.telemetry_json(&telemetry),
        &std::fs::read_to_string(theirs.join("report.json")).unwrap(),
    );
    if request.output_path.is_some() {
        assert_eq!(
            stream_facts(&ours.join("video.mp4")),
            stream_facts(&theirs.join("video.mp4")),
            "the MP4 stream facts differ"
        );
    }
}

/// N1.1: `--preset dev`, three PPM frames at 256² and the final latents.
#[test]
#[ignore = "loads the 37 GiB DiT core; needs GUFO_H3_MODEL_ROOT and the C++ CLI fixtures"]
fn dev_equals_the_cpp_cli() {
    generate_and_compare("dev", "dev", |_| {});
}

/// N1.7: `--preset dev` with `--first-frame` (Gufo's 512² keyframe) and
/// `--last-frame` (the synthetic 1664x928 keyframe of `cpp_host_dump`).
#[test]
#[ignore = "loads the 37 GiB DiT core; needs GUFO_H3_MODEL_ROOT, GUFO_H3_KEYFRAME_512 and the C++ CLI fixtures"]
fn keyframe_dev_equals_the_cpp_cli() {
    let first = env_path("GUFO_H3_KEYFRAME_512");
    let last = fixtures().join("host/keyframe-1664x928.png");
    assert!(first.is_file() && last.is_file(), "{} or {} missing", first.display(), last.display());
    generate_and_compare("dev-keyframe", "dev", |request| {
        request.first_frame_path = Some(first);
        request.last_frame_path = Some(last);
    });
}

/// N1.7: `--preset exact` (512², 22 frames, 49 evaluations) with the MP4,
/// the PPM frames and the final latents.
#[test]
#[ignore = "loads the 37 GiB DiT core for 49 evaluations; needs GUFO_H3_MODEL_ROOT and the C++ CLI fixtures"]
fn exact_512_mp4_equals_the_cpp_cli() {
    generate_and_compare("exact", "exact", |_| {});
}
