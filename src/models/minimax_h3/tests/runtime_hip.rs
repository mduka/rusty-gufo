//! HIP residency of the pinned checkpoint's AudioVAE phase: inspection of
//! `GUFO_H3_MODEL_ROOT` (against `GUFO_H3_SOURCE_MANIFEST` when set, else the
//! embedded manifest) reads no payload, then the phase loads in both residency
//! modes on the device and reports its load time and memory. A port of Gufo
//! v0.40.0's `tests/models/minimax_h3_runtime_hip_test.cpp`; needs a gfx1151
//! and the checkpoint (`--features gpu,models`).

#![cfg(all(feature = "gpu", feature = "models"))]

use std::path::PathBuf;
use std::time::Instant;

use gufo_minimax_h3::CancelCheck;
use gufo_minimax_h3::residency::{HipResidency, PhaseSession};
use gufo_minimax_h3::runtime::{
    InspectionOptions, LoadOptions, ModelInventory, Phase, ResidencyMode,
};

#[test]
fn audio_vae_residency() {
    let root = std::env::var_os("GUFO_H3_MODEL_ROOT")
        .filter(|root| !root.is_empty())
        .map(PathBuf::from)
        .expect("GUFO_H3_MODEL_ROOT must name the MiniMax-H3 snapshot");
    let manifest = std::env::var_os("GUFO_H3_SOURCE_MANIFEST").map(PathBuf::from);

    let inspection_start = Instant::now();
    let inventory =
        ModelInventory::inspect(&root, manifest.as_deref(), &InspectionOptions::default())
            .unwrap_or_else(|error| panic!("{}", error.message()));
    let inspection_seconds = inspection_start.elapsed().as_secs_f64();
    let telemetry = inventory.telemetry();
    assert!(
        telemetry.payload_bytes_read == 0
            && telemetry.mapped_bytes == 0
            && telemetry.device_bytes == 0,
        "metadata inspection touched weight payload residency"
    );
    let backend = HipResidency::new().unwrap_or_else(|error| panic!("{}", error.message()));

    let load = |mode: ResidencyMode| {
        let start = Instant::now();
        let session = PhaseSession::load(
            &inventory,
            Phase::AudioVae,
            &LoadOptions {
                mode,
                persistent_bytes: 16 << 20,
                scratch_bytes: 16 << 20,
                prefault: true,
            },
            &backend,
            CancelCheck::NONE,
            None,
        )
        .unwrap_or_else(|error| panic!("{}", error.message()));
        let elapsed = start.elapsed().as_secs_f64();
        let telemetry = session.telemetry();
        println!(
            "{}: {elapsed} s, file-backed {}, registered {}, device {}, peak {}",
            mode.name(),
            telemetry.file_backed_bytes,
            telemetry.registered_host_bytes,
            telemetry.device_weight_bytes,
            telemetry.peak_live_bytes
        );
        elapsed
    };

    let mapped = load(ResidencyMode::MappedReadOnly);
    let copied = load(ResidencyMode::DeviceCopy);
    println!(
        "inspection: {inspection_seconds} s; audio-VAE mapped/device-copy load ratio: {}",
        mapped / copied
    );
}
