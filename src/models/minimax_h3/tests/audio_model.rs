//! The AudioVAE of the real checkpoint against the C++ build: every
//! `vae/<NAME>` stage of `cpp_vae_dump` (`tests/reference/cpp_vae_dump.cpp`,
//! run with `--audio`) under `$GUFO_MINIMAX_H3_FIXTURES` is decoded from its
//! input latents (`audio_final.f32` of the stage's LATENTS_DIR argument or of
//! `denoiser/<NAME>`, checked against the stage's `latents/audio_sha256`)
//! and must reproduce its `audio_pcm` bit for bit. Also Gufo's
//! `minimax_h3_audio_vae_hip_test --real` cancellation and telemetry checks:
//! a cancelled creation and a cancelled resident decode fail, and a decode
//! counts at least 300 dispatches over a live scratch buffer. The AudioVAE
//! needs about 1 GiB. Without `GUFO_H3_MODEL_ROOT` or a stage with
//! `audio_pcm` the tests fail: a missing model or fixture is not a pass.
//!
//! `cargo test --profile gpu-test -p gufo-minimax-h3 --features gpu,models
//! --test audio_model`

#![cfg(all(feature = "gpu", feature = "models"))]
#![allow(clippy::unwrap_used)]

mod dumps;

use std::sync::{Mutex, PoisonError};

use dumps::{assert_bits_equal, inventory, root, stages};
use gufo_minimax_h3::CancelCheck;
use gufo_minimax_h3::audio_vae::{
    AudioVaeDecoder, AudioVaeTelemetry, SAMPLE_RATE, STEREO_CHANNELS,
};

static SERIAL: Mutex<()> = Mutex::new(());

#[test]
fn audio_vae_matches_the_cpp_build() {
    let _serial = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
    let stages =
        stages("vae", "with audio_pcm (cpp_vae_dump --audio)", |stage| stage.has("audio_pcm"));
    let inventory = inventory();
    for (name, stage) in &stages {
        let latent_frames = stage.geometry("geometry").temporal.audio_latent_frames;
        let latent = stage.hashed_input(
            "audio_final.f32",
            "latents/audio_sha256",
            4,
            &[root().join("denoiser").join(name)],
        );
        let expected = stage.f32("audio_pcm");

        let mut telemetry = AudioVaeTelemetry::default();
        let mut decoder =
            AudioVaeDecoder::create(&inventory, latent_frames, CancelCheck::NONE, &mut telemetry)
                .unwrap();
        assert_eq!(decoder.latent_frames(), latent_frames);
        let mut stages_seen = Vec::new();
        let waveform = decoder
            .decode(
                &latent,
                CancelCheck::NONE,
                &mut |completed, total| stages_seen.push((completed, total)),
                &mut telemetry,
            )
            .unwrap();
        assert_eq!(stages_seen, (1..=7).map(|stage| (stage, 7)).collect::<Vec<_>>());
        assert_eq!(waveform.channels, STEREO_CHANNELS, "vae/{name}: channels");
        assert_eq!(waveform.sample_rate, SAMPLE_RATE, "vae/{name}: sample rate");
        assert_eq!(waveform.samples, decoder.samples(), "vae/{name}: samples");
        assert_bits_equal(&format!("vae/{name} audio_pcm"), &waveform.pcm, &expected);
        assert!(telemetry.dispatches >= 300, "vae/{name}: {} dispatches", telemetry.dispatches);
        assert_ne!(telemetry.scratch_address, 0, "vae/{name}: scratch address");
        assert!(telemetry.first_non_finite.is_empty(), "vae/{name}: non-finite PCM");
        eprintln!(
            "vae/{name}: {} samples bit-equal, decode {:.1} ms, peak {:.3} GiB",
            waveform.samples,
            telemetry.decode_ms,
            telemetry.peak_live_bytes as f64 / f64::from(1u32 << 30)
        );
    }
}

/// Gufo's cancellation checks: a cancelled creation and a cancelled
/// resident decode fail with a cancellation error and no waveform.
#[test]
fn audio_vae_honours_cancellation() {
    let _serial = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
    let inventory = inventory();
    let cancelled = || true;
    let mut telemetry = AudioVaeTelemetry::default();
    let refused =
        AudioVaeDecoder::create(&inventory, 4, CancelCheck::new(&cancelled), &mut telemetry);
    let Err(error) = refused else {
        panic!("creation cancellation was not honored");
    };
    assert!(error.message().contains("cancel"), "{}", error.message());

    let mut decoder =
        AudioVaeDecoder::create(&inventory, 4, CancelCheck::NONE, &mut telemetry).unwrap();
    let latent = vec![0.0f32; 32 * 2 * 4];
    let Err(error) =
        decoder.decode(&latent, CancelCheck::new(&cancelled), &mut |_, _| {}, &mut telemetry)
    else {
        panic!("resident decode cancellation was not honored");
    };
    assert!(error.message().contains("cancel"), "{}", error.message());
}
