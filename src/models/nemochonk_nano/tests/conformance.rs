//! The model under the host's runner passes the conformance checks of
//! `gufo-engine-runner`: checkpoints round-trip through the inventory
//! adapter, prefills split into layer groups equal unsplit ones, and
//! sessions decoding together emit what each emits alone; with the MTP
//! head, its rows, one behind the position, are part of the checkpoints. A
//! missing model fails.
//!
//! GUFO_NEMOCHONK_NANO_MODEL=... GUFO_NEMOCHONK_NANO_MTP_MODEL=... \
//!   cargo test --profile gpu-test -p gufo-nemochonk-nano \
//!   --features gpu,models --test conformance -- --nocapture

#![cfg(all(feature = "gpu", feature = "models"))]

use std::path::PathBuf;
use std::sync::{Mutex, PoisonError};

use gufo_engine_runner::testing::{Conformance, conformance};
use gufo_nemochonk_nano::runner::{RunnerOptions, load};

/// One model on the device at a time: each check loads its own engine, and
/// two do not fit in 128 GB.
static SERIAL: Mutex<()> = Mutex::new(());

const CHECKS: Conformance<'static> = Conformance {
    // Partial and whole chunks, and passes on the narrow and the wide
    // scratch (above 4,096 rows).
    round_trips: &[3, 1031, 5000],
    layer_groups: &[(2048, 8), (4700, 4)],
    batch: Some(4),
    decode_tokens: 24,
};

fn path(variable: &str) -> PathBuf {
    std::env::var_os(variable).unwrap_or_else(|| panic!("{variable} names the model")).into()
}

fn check(mtp_model_path: Option<PathBuf>) {
    let options = RunnerOptions {
        model_path: path("GUFO_NEMOCHONK_NANO_MODEL"),
        max_context: 16_384,
        mtp_model_path,
        max_draft_tokens: 7,
        ..RunnerOptions::default()
    };
    conformance(&load(&options).expect("loads"), b"conformance", &CHECKS);
}

#[test]
fn conformance_checks() {
    let _serial = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
    check(None);
}

#[test]
fn conformance_checks_with_mtp() {
    let _serial = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
    check(Some(path("GUFO_NEMOCHONK_NANO_MTP_MODEL")));
}
