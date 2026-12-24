//! The engine under the host's runner passes the conformance checks of
//! `gufo-engine-runner`: checkpoints round-trip through the inventory
//! adapter (the attention layers' KV rows, the recurrent layers'
//! convolution and DeltaNet states, the logits and the frontier record on
//! the host, the metadata), prefills split into layer groups equal unsplit
//! ones, and states decoding together in rounds emit what each emits alone.
//! The checks run again with the DFlash2 drafter attached
//! (`GUFO_QWEN27B_DFLASH`): its metadata, rings and pending features join
//! the inventory. A greedy request under a JSON schema emits the same tokens
//! in wide steps, DFlash2's drafts and the grammar's forced tokens verified
//! in one pass, as in one-token steps (Gufo #1780). A missing model fails.
//!
//! GUFO_QWEN27B_MODEL=... GUFO_QWEN27B_DFLASH=... cargo test --profile \
//!   gpu-test -p gufo-qwen35 --features gpu,models --test conformance -- \
//!   --nocapture --test-threads 1

#![cfg(all(feature = "gpu", feature = "models"))]
#![allow(clippy::unwrap_used)]

use std::path::PathBuf;
use std::sync::{Arc, Mutex, PoisonError};

use gufo_engine_runner::InventoryAdapter;
use gufo_engine_runner::testing::{Conformance, check_constrained_steps, conformance};
use gufo_qwen35::dflash::policy::DraftPolicy;
use gufo_qwen35::runner::{DFlashOptions, RunnerOptions};

/// One model on the device at a time: each check loads its own engine.
static SERIAL: Mutex<()> = Mutex::new(());

const CONTEXT: u32 = 8192;

const CHECKS: Conformance<'static> = Conformance {
    // Partial and whole 256-row chunks, and a prefill of two 4,096-row
    // passes, which also wraps the DFlash2 draft's rings.
    round_trips: &[3, 1031, 4700],
    layer_groups: &[(4700, 4)],
    batch: Some(4),
    decode_tokens: 24,
};

fn path(variable: &str) -> PathBuf {
    std::env::var_os(variable)
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| panic!("{variable} names the model"))
}

fn check(dflash: Option<DFlashOptions>) {
    let _serial = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
    let runner = gufo_qwen35::runner::load(&RunnerOptions {
        model_path: path("GUFO_QWEN27B_MODEL"),
        max_context: CONTEXT,
        persistence: false,
        dflash,
        sessions: 4,
        vision_model_path: None,
    })
    .unwrap();
    conformance(&runner, b"conformance", &CHECKS);
    let adapter =
        InventoryAdapter::new(Arc::clone(runner.engine()), b"conformance".to_vec()).unwrap();
    check_constrained_steps(&runner, &adapter, 32, 96);
}

#[test]
fn conformance_checks() {
    check(None);
    println!("conformance checks passed");
}

#[test]
fn conformance_checks_with_dflash2() {
    check(Some(DFlashOptions {
        model_path: path("GUFO_QWEN27B_DFLASH"),
        max_draft_tokens: 7,
        min_draft_tokens: 1,
        policy: DraftPolicy::Adaptive,
    }));
    println!("conformance checks with DFlash2 passed");
}
