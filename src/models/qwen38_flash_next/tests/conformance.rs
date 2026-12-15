//! The engine under the host's runner and the conformance checks of
//! `gufo-engine-runner`, autoregressive and with the MTP block
//! (`GUFO_FLASH_NEXT_MTP_MODEL`); a missing model fails.
//!
//! States decoding together emit what each emits alone, in single-token
//! steps (MTP cycles of one token beside each other). The whole checks
//! capture and restore the continuation layout through the inventory
//! adapter: pooled and draft rows of their own counts, the raw indexer
//! rings and the draft residual in pieces, and checkpoints restored from
//! rows another state lends.
//!
//! A greedy request under a JSON schema emits the same tokens in wide steps
//! as in one-token steps: autoregressive (the grammar's forced tokens), with
//! MTP and with the DFlash2 drafter (`GUFO_FLASH_NEXT_DFLASH_MODEL`, else the
//! pinned one in the Hugging Face cache; Gufo #1780, #1855).
//!
//! GUFO_FLASH_NEXT_MODEL=... GUFO_FLASH_NEXT_MTP_MODEL=... cargo test \
//!   --profile gpu-test -p gufo-qwen38-flash-next --features gpu,models \
//!   --test conformance -- --nocapture --test-threads 1

#![cfg(all(feature = "gpu", feature = "models"))]
#![allow(clippy::unwrap_used)]

mod common;

use std::path::PathBuf;
use std::sync::{Arc, Mutex, PoisonError};

use gufo_engine_runner::testing::{Conformance, check_batch, check_constrained_steps, conformance};
use gufo_engine_runner::{EngineRunner, InventoryAdapter};
use gufo_qwen38_flash_next::llm_engine::{self, Qwen4expEngine};
use gufo_qwen38_flash_next::runner::{MtpOptions, RunnerOptions};

/// One model on the device at a time: each check loads its own engine.
static SERIAL: Mutex<()> = Mutex::new(());

const CONTEXT: u32 = 16_384;

const CHECKS: Conformance<'static> = Conformance {
    // Partial and whole chunks, a frontier past the indexer's top-k whose
    // pooled blocks and draft rows lag it, and a prompt longer than a
    // narrow pass.
    round_trips: &[3, 1031, 2051, 4700],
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

fn runner(mtp: bool) -> EngineRunner<Qwen4expEngine> {
    runner_with(mtp, false)
}

fn runner_with(mtp: bool, dflash: bool) -> EngineRunner<Qwen4expEngine> {
    llm_engine::new(&RunnerOptions {
        model_path: path("GUFO_FLASH_NEXT_MODEL"),
        max_context: CONTEXT,
        persistence: false,
        mtp: mtp.then(|| MtpOptions {
            model_path: Some(path("GUFO_FLASH_NEXT_MTP_MODEL")),
            max_draft_tokens: 7,
        }),
        sessions: 4,
        dflash_model_path: dflash.then(common::dflash_path),
        vision_model_path: None,
        enable_yarn: false,
    })
    .unwrap()
}

fn batch(mtp: bool) {
    let runner = runner(mtp);
    let adapter =
        InventoryAdapter::new(Arc::clone(runner.engine()), b"conformance".to_vec()).unwrap();
    check_batch(&runner, &adapter, 4, CHECKS.decode_tokens);
}

#[test]
fn batch_decodes_like_alone() {
    let _serial = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
    batch(false);
    println!("batch checks passed");
}

#[test]
fn batch_decodes_like_alone_with_mtp() {
    let _serial = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
    batch(true);
    println!("batch checks with MTP passed");
}

#[test]
fn conformance_checks() {
    let _serial = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
    conformance(&runner(false), b"conformance", &CHECKS);
    println!("conformance checks passed");
}

#[test]
fn conformance_checks_with_mtp() {
    let _serial = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
    conformance(&runner(true), b"conformance", &CHECKS);
    println!("conformance checks with MTP passed");
}

fn constrained(mtp: bool, dflash: bool) {
    let runner = runner_with(mtp, dflash);
    let adapter =
        InventoryAdapter::new(Arc::clone(runner.engine()), b"conformance".to_vec()).unwrap();
    check_constrained_steps(&runner, &adapter, 32, 96);
}

#[test]
fn constrained_steps_decode_like_one_token_steps() {
    let _serial = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
    constrained(false, false);
}

#[test]
fn constrained_steps_decode_like_one_token_steps_with_mtp() {
    let _serial = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
    constrained(true, false);
}

#[test]
fn constrained_steps_decode_like_one_token_steps_with_dflash2() {
    let _serial = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
    constrained(false, true);
}
