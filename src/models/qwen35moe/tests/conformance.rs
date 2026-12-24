//! The engine under the host's runner passes the conformance checks of
//! `gufo-engine-runner`: checkpoints round-trip through the inventory
//! adapter (the attention layers' KV rows, the recurrent layers'
//! convolution and DeltaNet states, the logits and the frontier record on
//! the host, the metadata), and states decoding together in rounds emit
//! what each emits alone. The 35B-A3B runs its passes unsplit, so it has no
//! layer groups to check. The checks run again with the DFlash2 drafter
//! attached (`GUFO_QWEN35MOE_DFLASH_MODEL`: its metadata, rings and pending
//! features join the inventory) and with the target's embedded MTP head (its
//! metadata, target row and cache rows, one row behind the target). The
//! target's KV rows are lent, also restored from a live state's rows; the
//! MTP head's rows go through the host and are copied.
//! A missing model fails.
//!
//! GUFO_QWEN35MOE_MODEL=... GUFO_QWEN35MOE_DFLASH_MODEL=... cargo test \
//!   --profile gpu-test -p gufo-qwen35moe --features gpu,models \
//!   --test conformance -- --nocapture --test-threads 1

#![cfg(all(feature = "gpu", feature = "models"))]
#![allow(clippy::unwrap_used)]

use std::path::PathBuf;
use std::sync::{Mutex, PoisonError};

use gufo_engine_runner::testing::{Conformance, conformance};
use gufo_qwen35moe::dflash::draft::Draft;
use gufo_qwen35moe::dflash::policy::DraftPolicy;
use gufo_qwen35moe::mtp::MtpBackend;
use gufo_qwen35moe::runner::{DFlashOptions, MtpOptions, RunnerOptions, ServeDraft};

/// One model on the device at a time: each check loads its own engine.
static SERIAL: Mutex<()> = Mutex::new(());

const CONTEXT: u32 = 8192;

const CHECKS: Conformance<'static> = Conformance {
    // Partial and whole 256-row chunks, and a prefill of several passes,
    // which also wraps the DFlash2 draft's rings.
    round_trips: &[3, 1031, 4700],
    layer_groups: &[],
    batch: Some(4),
    decode_tokens: 24,
};

fn path(variable: &str) -> PathBuf {
    std::env::var_os(variable)
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| panic!("{variable} names the model"))
}

fn check<D: ServeDraft>(dflash: Option<DFlashOptions>, mtp: Option<MtpOptions>) {
    let _serial = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
    let runner = gufo_qwen35moe::runner::load::<D>(&RunnerOptions {
        model_path: path("GUFO_QWEN35MOE_MODEL"),
        max_context: CONTEXT,
        persistence: false,
        dflash,
        mtp,
        sessions: 4,
        vision_model_path: None,
    })
    .unwrap();
    conformance(&runner, b"conformance", &CHECKS);
}

#[test]
fn conformance_checks() {
    check::<Draft>(None, None);
    println!("conformance checks passed");
}

#[test]
fn conformance_checks_with_dflash2() {
    check::<Draft>(
        Some(DFlashOptions {
            model_path: path("GUFO_QWEN35MOE_DFLASH_MODEL"),
            max_draft_tokens: 7,
            min_draft_tokens: 1,
            policy: DraftPolicy::Adaptive,
        }),
        None,
    );
    println!("conformance checks with DFlash2 passed");
}

#[test]
fn conformance_checks_with_mtp() {
    // The MTP block is embedded in the target's GGUF.
    check::<MtpBackend>(
        None,
        Some(MtpOptions {
            model_path: path("GUFO_QWEN35MOE_MODEL"),
            max_draft_tokens: 3,
            min_draft_tokens: 1,
        }),
    );
    println!("conformance checks with MTP passed");
}
