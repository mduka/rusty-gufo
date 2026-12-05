//! The engine under the host's runner passes the conformance checks of
//! `gufo-engine-runner`: checkpoints round-trip through the inventory
//! adapter (window rows in their ring, also after the ring wrapped; the
//! convolution histories, the logits and the metadata), prefills split into
//! layer groups equal unsplit ones, and states decoding together in rounds
//! emit what each emits alone. The checks run again with the DSpark drafter
//! (`GUFO_INKLING2_DSPARK_MODEL`) and the DFlash2 drafter
//! (`GUFO_INKLING2_DFLASH_MODEL`) attached: their Markov vector and context
//! layers join the inventory. A missing model fails.
//!
//! GUFO_INKLING2_MODEL=... cargo test --profile gpu-test -p gufo-inkling2 \
//!   --features gpu,models --test conformance -- --nocapture --test-threads 1

#![cfg(all(feature = "gpu", feature = "models"))]
#![allow(clippy::unwrap_used)]

use std::path::PathBuf;

use gufo_engine_runner::EngineRunner;
use gufo_engine_runner::testing::{Conformance, conformance};
use gufo_inkling2::runner::{Drafting, Inkling2Engine, Inkling2Runner, RunnerOptions};

const CONTEXT: u32 = 16_384;

const CHECKS: Conformance<'static> = Conformance {
    // Partial and whole chunks, a prefill of two steps, and one whose window
    // rings wrapped (rings of 5,120 rows; 6,144 with DFlash2).
    round_trips: &[3, 1031, 4700, 9000],
    layer_groups: &[(4700, 4)],
    batch: Some(4),
    decode_tokens: 24,
};

fn path(variable: &str) -> Option<PathBuf> {
    std::env::var_os(variable).filter(|v| !v.is_empty()).map(PathBuf::from)
}

fn check(drafting: Drafting, draft: Option<PathBuf>) {
    let options = RunnerOptions {
        model_path: path("GUFO_INKLING2_MODEL").expect("GUFO_INKLING2_MODEL names the model"),
        max_context: CONTEXT,
        drafting,
        draft_model_path: draft.unwrap_or_default(),
        max_draft_tokens: 7,
        ..RunnerOptions::default()
    };
    let runner = Inkling2Runner::load(&options).unwrap();
    let runner = EngineRunner::new(Inkling2Engine::new(runner).unwrap());
    conformance(&runner, b"conformance", &CHECKS);
}

#[test]
fn conformance_checks() {
    check(Drafting::None, None);
    println!("conformance checks passed");
}

#[test]
fn conformance_checks_with_dspark() {
    let draft =
        path("GUFO_INKLING2_DSPARK_MODEL").expect("GUFO_INKLING2_DSPARK_MODEL names DSpark");
    check(Drafting::Dspark, Some(draft));
    println!("conformance checks with DSpark passed");
}

#[test]
fn conformance_checks_with_dflash2() {
    let draft =
        path("GUFO_INKLING2_DFLASH_MODEL").expect("GUFO_INKLING2_DFLASH_MODEL names DFlash2");
    check(Drafting::Dflash2, Some(draft));
    println!("conformance checks with DFlash2 passed");
}
