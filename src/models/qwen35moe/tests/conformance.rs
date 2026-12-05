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
//! MTP head's rows go through the host, so with MTP that check is left out.
//! A missing model fails.
//!
//! GUFO_QWEN35MOE_MODEL=... GUFO_QWEN35MOE_DFLASH_MODEL=... cargo test \
//!   --profile gpu-test -p gufo-qwen35moe --features gpu,models \
//!   --test conformance -- --nocapture --test-threads 1

#![cfg(all(feature = "gpu", feature = "models"))]
#![allow(clippy::unwrap_used)]

use std::path::PathBuf;
use std::sync::Arc;

use gufo_engine_runner::InventoryAdapter;
use gufo_engine_runner::testing::{
    Conformance, check_batch, check_refusals, check_round_trip, conformance,
};
use gufo_hip::cache_backing::TransferPool;
use gufo_qwen35moe::dflash::draft::Draft;
use gufo_qwen35moe::dflash::policy::DraftPolicy;
use gufo_qwen35moe::mtp::MtpBackend;
use gufo_qwen35moe::runner::{DFlashOptions, MtpOptions, RunnerOptions, ServeDraft};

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
    let lends_every_append = mtp.is_none();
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
    if lends_every_append {
        conformance(&runner, b"conformance", &CHECKS);
        return;
    }
    // The harness's lending check borrows every append component, and the
    // MTP head's rows are head-major on the device, copied through the host:
    // every other check of `conformance`.
    let adapter =
        InventoryAdapter::new(Arc::clone(runner.engine()), b"conformance".to_vec()).unwrap();
    let streams = TransferPool::new(2).unwrap();
    check_refusals(&runner, &adapter, &streams);
    for &tokens in CHECKS.round_trips {
        check_round_trip(&runner, &adapter, &streams, tokens, CHECKS.decode_tokens);
    }
    if let Some(width) = CHECKS.batch {
        check_batch(&runner, &adapter, width, CHECKS.decode_tokens);
    }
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
