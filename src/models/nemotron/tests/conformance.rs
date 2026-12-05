//! The engine under the host's runner passes the conformance checks of
//! `gufo-engine-runner`: checkpoints round-trip through the inventory
//! adapter, split prefills equal unsplit ones, and states decoding together
//! emit what each emits alone. Without the drafter, then with it (its rings
//! are inventoried too).
//!
//! GUFO_NEMOTRON_BOLT_GGUF=... cargo test --profile gpu-test -p gufo-nemotron \
//!   --features gpu,models --test conformance -- --nocapture

#![cfg(all(feature = "gpu", feature = "models"))]
#![allow(clippy::unwrap_used)]

mod common;

use std::path::PathBuf;
use std::sync::Arc;

use gufo_engine_runner::testing::{Conformance, conformance};
use gufo_nemotron::engine::{Model, ModelOptions};

const CONTEXT: u32 = 8192;

const CHECKS: Conformance<'static> = Conformance {
    round_trips: &[3, 1031, 2500],
    layer_groups: &[(2500, 4)],
    batch: Some(4),
    decode_tokens: 24,
};

/// `GUFO_NEMOTRON_BOLT_DRAFTER`, else `<trunk stem>-LiLiCorr.gguf` beside
/// the trunk.
fn drafter_path(trunk: &std::path::Path) -> Option<PathBuf> {
    if let Some(path) = std::env::var_os("GUFO_NEMOTRON_BOLT_DRAFTER").filter(|p| !p.is_empty()) {
        return Some(path.into());
    }
    let stem = trunk.file_stem()?.to_string_lossy().into_owned();
    let path = trunk.with_file_name(format!("{stem}-LiLiCorr.gguf"));
    path.is_file().then_some(path)
}

#[test]
fn conformance_checks() {
    let trunk = common::trunk_path();
    let mut model = Arc::new(Model::load(&trunk, ModelOptions { max_context: CONTEXT }).unwrap());
    {
        let runner = gufo_nemotron::runner::new(Arc::clone(&model), CONTEXT, 0, None).unwrap();
        conformance(&runner, b"conformance", &CHECKS);
    }
    match drafter_path(&trunk) {
        Some(path) => {
            Arc::get_mut(&mut model)
                .expect("no runner holds the model")
                .load_drafter(&path)
                .unwrap();
            // Drafting runners decode alone; the batch check stays with the
            // trunk.
            let runner = gufo_nemotron::runner::new(Arc::clone(&model), CONTEXT, 7, None).unwrap();
            conformance(&runner, b"conformance", &Conformance { batch: None, ..CHECKS });
            println!("drafter rings: checked");
        }
        None => println!("drafter rings: absent"),
    }
    println!("conformance checks passed");
}
