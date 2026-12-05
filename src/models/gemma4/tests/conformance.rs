//! The engine under the host's runner passes the conformance checks of
//! `gufo-engine-runner`: checkpoints round-trip through the inventory
//! adapter (window rows in their ring, tokens and logits on the host, the
//! image records), and states decoding together emit what each emits alone.
//! Gemma 4 runs a pass unsplit, so it has no layer groups to check.
//!
//! GUFO_GEMMA4_MODEL=... cargo test --profile gpu-test -p gufo-gemma4 \
//!   --features gpu,models --test conformance -- --nocapture

#![cfg(all(feature = "gpu", feature = "models"))]
#![allow(clippy::unwrap_used)]

use std::path::PathBuf;

use gufo_engine_runner::testing::{Conformance, conformance};
use gufo_gemma4::engine::{Model, ModelOptions};

const CONTEXT: u32 = 8192;

const CHECKS: Conformance<'static> = Conformance {
    // Partial and whole chunks of both row kinds, a window that left the
    // ring's first lap, and prefills of several chunks.
    round_trips: &[3, 1031, 4700],
    layer_groups: &[],
    batch: Some(4),
    decode_tokens: 24,
};

#[test]
fn conformance_checks() {
    let path = std::env::var_os("GUFO_GEMMA4_MODEL")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .expect("GUFO_GEMMA4_MODEL names the model");
    let model =
        Model::load(&path, ModelOptions { max_context: CONTEXT, ..ModelOptions::default() })
            .unwrap();
    let runner = gufo_gemma4::runner::new(model, CONTEXT, None, 280, None).unwrap();
    conformance(&runner, b"conformance", &CHECKS);
    println!("conformance checks passed");
}
