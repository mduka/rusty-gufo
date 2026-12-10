//! The MP4 delivery against the `ffmpeg` and `ffprobe` programs (Gufo
//! v0.40.0's `tests/models/minimax_h3_media_test.cpp`): bounded concurrent
//! RGB24 and PCM streaming, the delivery contract, cancellation before and
//! during the mux, and failing programs that leave earlier output alone.
//! Without `ffmpeg` on `PATH` (or `GUFO_FFMPEG`) the tests report a skip,
//! as Gufo's exits 77.
//! cargo test -p gufo-minimax-h3 --test media

#![allow(clippy::unwrap_used)]

use std::f64::consts::TAU;
use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

use gufo_ffmpeg::mux::Programs;
use gufo_minimax_h3::CancelCheck;
use gufo_minimax_h3::media::{
    MediaMuxTelemetry, MediaVideoOptions, probe_media_file, write_synchronized_mp4_with,
};

/// The muxes run one at a time, as Gufo's single test program does.
static SERIAL: Mutex<()> = Mutex::new(());

const FRAMES: i32 = 22;
const WIDTH: i32 = 32;
const HEIGHT: i32 = 32;
const OUTPUT_WIDTH: i32 = 64;
const OUTPUT_HEIGHT: i32 = 48;
const SAMPLES: i32 = 29_600;
const SENTINEL: &str = "existing-user-media";

fn make_frames(frames: i32, width: i32, height: i32) -> Vec<u8> {
    let mut rgb = vec![0_u8; frames as usize * width as usize * height as usize * 3];
    for frame in 0..frames {
        for y in 0..height {
            for x in 0..width {
                let pixel = (((frame * height + y) * width + x) * 3) as usize;
                rgb[pixel] = ((x * 255) / (width - 1)) as u8;
                rgb[pixel + 1] = ((y * 255) / (height - 1)) as u8;
                rgb[pixel + 2] = ((frame * 255) / (frames - 1)) as u8;
            }
        }
    }
    rgb
}

fn make_pcm(samples: i32) -> Vec<f32> {
    let samples = samples as usize;
    let mut pcm = vec![0_f32; samples * 2];
    for sample in 0..samples {
        let time = sample as f64 / 32_000.0;
        pcm[sample] = 0.08 * (TAU * 220.0 * time).sin() as f32;
        pcm[samples + sample] = 0.08 * (TAU * 330.0 * time).sin() as f32;
    }
    pcm
}

fn write_sentinel(path: &Path) {
    std::fs::write(path, SENTINEL).unwrap();
}

fn has_sentinel(path: &Path) -> bool {
    std::fs::read_to_string(path).is_ok_and(|text| text == SENTINEL)
}

fn has_partial_for(path: &Path) -> bool {
    let prefix = format!("{}.gufo-partial-", path.file_name().unwrap().to_string_lossy());
    std::fs::read_dir(path.parent().unwrap())
        .unwrap()
        .any(|entry| entry.unwrap().file_name().to_string_lossy().starts_with(&prefix))
}

/// The environment's programs, or `None` (a skip) when `ffmpeg` cannot run.
fn programs() -> Option<Programs> {
    let programs = Programs::from_env();
    let runs = std::process::Command::new(&programs.ffmpeg)
        .arg("-version")
        .stdout(std::process::Stdio::null())
        .status()
        .is_ok_and(|status| status.success());
    if !runs {
        eprintln!("SKIP: cannot start {}", programs.ffmpeg.to_string_lossy());
        return None;
    }
    Some(programs)
}

#[allow(clippy::too_many_arguments)]
fn mux(
    programs: &Programs,
    path: &Path,
    frames: &[u8],
    frame_count: i32,
    video: MediaVideoOptions,
    pcm: &[f32],
    samples: i32,
    cancel: CancelCheck<'_>,
    telemetry: &mut MediaMuxTelemetry,
) -> gufo_minimax_h3::Result<()> {
    write_synchronized_mp4_with(
        programs,
        path,
        frames,
        frame_count,
        &video,
        pcm,
        samples,
        2,
        32_000,
        cancel,
        telemetry,
    )
}

#[test]
fn bounded_concurrent_mux_produces_synchronized_h264_aac() {
    let _serial = SERIAL.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let Some(programs) = programs() else { return };
    let directory = tempfile::tempdir().unwrap();
    let output = directory.path().join("gufo-h3-media-test.mp4");
    let frames = make_frames(FRAMES, WIDTH, HEIGHT);
    let pcm = make_pcm(SAMPLES);
    write_sentinel(&output);
    let mut telemetry = MediaMuxTelemetry::default();
    let video = MediaVideoOptions {
        input_width: WIDTH,
        input_height: HEIGHT,
        output_width: OUTPUT_WIDTH,
        output_height: OUTPUT_HEIGHT,
        fps: 24,
    };
    mux(
        &programs,
        &output,
        &frames,
        FRAMES,
        video,
        &pcm,
        SAMPLES,
        CancelCheck::NONE,
        &mut telemetry,
    )
    .unwrap();
    assert_eq!(telemetry.video_bytes, frames.len() as u64);
    assert_eq!(telemetry.audio_bytes, (pcm.len() * 4) as u64);
    assert!(telemetry.maximum_audio_staging_bytes <= 4096 * 2 * 4);
    assert_eq!(telemetry.child_status, 0);
    assert!(!telemetry.cancelled);
    let probe = probe_media_file(&output).unwrap();
    assert!(!has_partial_for(&output), "a successful publish kept its partial file");
    assert_eq!((probe.video_codec.as_str(), probe.audio_codec.as_str()), ("h264", "aac"));
    assert_eq!((probe.width, probe.height), (OUTPUT_WIDTH, OUTPUT_HEIGHT));
    assert!((probe.video_frame_rate - 24.0).abs() <= 1.0e-6);
    assert_eq!((probe.audio_channels, probe.audio_sample_rate), (2, 32_000));
    assert!((probe.video_start_seconds - probe.audio_start_seconds).abs() <= 1.0 / 32_000.0);
    assert!((probe.video_duration_seconds - f64::from(FRAMES) / 24.0).abs() <= 1.0 / 24.0);
    assert!(
        (probe.audio_duration_seconds - f64::from(SAMPLES) / 32_000.0).abs() <= 2048.0 / 32_000.0
    );
    assert!((probe.video_duration_seconds - probe.audio_duration_seconds).abs() <= 0.075);
}

#[test]
fn cancellation_before_and_during_the_mux_is_clean() {
    let _serial = SERIAL.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let Some(programs) = programs() else { return };
    let directory = tempfile::tempdir().unwrap();
    let cancelled_output = directory.path().join("gufo-h3-media-cancelled-test.mp4");
    let frames = make_frames(FRAMES, WIDTH, HEIGHT);
    let pcm = make_pcm(SAMPLES);
    let mut telemetry = MediaMuxTelemetry::default();
    let always = || true;
    let video = MediaVideoOptions::unscaled(WIDTH, HEIGHT, 24);
    let result = mux(
        &programs,
        &cancelled_output,
        &frames,
        FRAMES,
        video,
        &pcm,
        SAMPLES,
        CancelCheck::new(&always),
        &mut telemetry,
    );
    assert!(result.is_err() && telemetry.cancelled, "pre-spawn cancellation was not clean");
    assert!(!cancelled_output.exists() && !has_partial_for(&cancelled_output));

    let long_frames = make_frames(60, 512, 512);
    let long_pcm = make_pcm(80_000);
    write_sentinel(&cancelled_output);
    let cancel = AtomicBool::new(false);
    let check = || cancel.load(Ordering::Relaxed);
    let result = std::thread::scope(|scope| {
        let handle = scope.spawn(|| {
            mux(
                &programs,
                &cancelled_output,
                &long_frames,
                60,
                MediaVideoOptions::unscaled(512, 512, 24),
                &long_pcm,
                80_000,
                CancelCheck::new(&check),
                &mut telemetry,
            )
        });
        std::thread::sleep(std::time::Duration::from_millis(5));
        cancel.store(true, Ordering::Relaxed);
        handle.join().unwrap()
    });
    let error = result.unwrap_err();
    assert_eq!(error.message(), "MiniMax H3 media mux cancelled");
    assert!(telemetry.cancelled);
    assert!(has_sentinel(&cancelled_output), "active cancellation replaced the prior output");
    assert!(!has_partial_for(&cancelled_output));
}

#[test]
fn failing_programs_preserve_the_prior_output() {
    let _serial = SERIAL.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let Some(programs) = programs() else { return };
    let directory = tempfile::tempdir().unwrap();
    let frames = make_frames(FRAMES, WIDTH, HEIGHT);
    let pcm = make_pcm(SAMPLES);
    let mut telemetry = MediaMuxTelemetry::default();
    let video = MediaVideoOptions::unscaled(WIDTH, HEIGHT, 24);
    let failing = OsString::from("/bin/false");

    let error_output = directory.path().join("gufo-h3-media-error-test.mp4");
    write_sentinel(&error_output);
    let broken_ffmpeg = Programs { ffmpeg: failing.clone(), ..programs.clone() };
    let result = mux(
        &broken_ffmpeg,
        &error_output,
        &frames,
        FRAMES,
        video,
        &pcm,
        SAMPLES,
        CancelCheck::NONE,
        &mut telemetry,
    );
    assert!(result.is_err(), "a failing FFmpeg published media");
    assert!(has_sentinel(&error_output) && !has_partial_for(&error_output));

    let probe_error_output = directory.path().join("gufo-h3-media-probe-error-test.mp4");
    write_sentinel(&probe_error_output);
    let broken_ffprobe = Programs { ffprobe: failing, ..programs.clone() };
    let result = mux(
        &broken_ffprobe,
        &probe_error_output,
        &frames,
        FRAMES,
        video,
        &pcm,
        SAMPLES,
        CancelCheck::NONE,
        &mut telemetry,
    );
    assert_eq!(result.unwrap_err().message(), "/bin/false exited with status 1");
    assert!(has_sentinel(&probe_error_output) && !has_partial_for(&probe_error_output));

    let missing = Programs { ffmpeg: OsString::from("/nonexistent/ffmpeg"), ..programs };
    let missing_output: PathBuf = directory.path().join("missing.mp4");
    let error = mux(
        &missing,
        &missing_output,
        &frames,
        FRAMES,
        video,
        &pcm,
        SAMPLES,
        CancelCheck::NONE,
        &mut telemetry,
    )
    .unwrap_err();
    assert_eq!(error.message(), "cannot start FFmpeg: No such file or directory");
    assert!(!missing_output.exists() && !has_partial_for(&missing_output));
}

#[test]
fn invalid_arguments_are_refused_before_a_spawn() {
    let mut telemetry = MediaMuxTelemetry::default();
    let programs = Programs { ffmpeg: "/nonexistent".into(), ffprobe: "/nonexistent".into() };
    let error = mux(
        &programs,
        Path::new("out.mp4"),
        &[],
        0,
        MediaVideoOptions::unscaled(WIDTH, HEIGHT, 24),
        &[],
        SAMPLES,
        CancelCheck::NONE,
        &mut telemetry,
    )
    .unwrap_err();
    assert_eq!(error.message(), "invalid MiniMax H3 media multiplexing arguments");
    assert_eq!(telemetry, MediaMuxTelemetry::default());
}
