//! The engine under the host's runner passes the conformance checks of
//! `gufo-engine-runner`, autoregressive and with DSpark: checkpoints
//! round-trip through the inventory adapter (the tokens, logits and
//! metadata on the host, the layer states and DSpark windows as device
//! pieces of their tensors, the compressed rows counted per ratio), refused
//! restores latch, and prompt passes split into layer groups equal unsplit
//! ones. Batched decoding runs the dense projections as one matrix product
//! over the batch's rows, which need not equal decoding alone bit for bit,
//! so the batch check is skipped.
//!
//! The port of the C++ adapter test (`continuation_adapter_test.cpp`)
//! besides: a restore reproduces the whole session's snapshot payload, also
//! after decoding on from it, and compressed row counts other than the
//! frontier's are refused. Needs the model, the support model and a
//! gfx1151:
//!
//! GUFO_DEEPSEEK_V4_FLASH_MODEL=... GUFO_DEEPSEEK_V4_FLASH_DSPARK_MODEL=... \
//!   cargo test --profile gpu-test -p gufo-deepseek-v4-flash --features gpu,models \
//!   --test conformance -- --nocapture --test-threads 1

#![cfg(all(feature = "gpu", feature = "models"))]
#![allow(clippy::unwrap_used)]

use std::path::PathBuf;
use std::sync::{Arc, Mutex, PoisonError};

use gufo_cache::Adapter;
use gufo_core::text::TextModelRunner;
use gufo_deepseek_v4_flash::runner::{
    DeepSeekAdapter, DeepSeekRunner, DeepSeekState, RunnerOptions,
};
use gufo_engine_runner::testing::{
    Conformance, Guard, capture, conformance, continue_greedy, load, prompt, sync,
};
use gufo_ext_llm::Engine as _;
use gufo_hip::cache_backing::TransferPool;

/// One model on the device at a time.
static SERIAL: Mutex<()> = Mutex::new(());

const CONTEXT: u32 = 8192;

const CHECKS: Conformance<'static> = Conformance {
    // Below one compressor window, a partial sliding window, a wrapped
    // ring, whole sparse rows with a partial frontier, and a prompt of two
    // passes.
    round_trips: &[3, 100, 131, 1031, 2500, 4500],
    // One pass, and two of which the second extends the first.
    layer_groups: &[(1031, 4), (4500, 16)],
    batch: None,
    decode_tokens: 24,
};

/// The artifact `variable` names; the test fails without it.
fn artifact(variable: &str) -> PathBuf {
    std::env::var_os(variable)
        .filter(|value| !value.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| panic!("{variable} names a DeepSeek V4 Flash artifact"))
}

fn runner(dspark: bool) -> DeepSeekRunner {
    gufo_deepseek_v4_flash::runner::load(&RunnerOptions {
        model_path: artifact("GUFO_DEEPSEEK_V4_FLASH_MODEL"),
        max_context: CONTEXT,
        persistence: false,
        dspark_model_path: dspark.then(|| artifact("GUFO_DEEPSEEK_V4_FLASH_DSPARK_MODEL")),
        max_draft_tokens: 7,
        sessions: 1,
    })
    .unwrap()
}

/// The session's whole state as a snapshot payload.
fn snapshot(runner: &DeepSeekRunner, slot: &DeepSeekState) -> Vec<u8> {
    let engine = runner.engine().lock();
    slot.engine().session().save_snapshot(&engine).unwrap()
}

/// `CheckRoundTrip` of the C++ adapter test: a checkpoint loaded over a
/// longer unrelated frontier reproduces the source's snapshot payload and
/// decodes on to the same payload.
fn snapshot_round_trip(
    runner: &DeepSeekRunner,
    adapter: &DeepSeekAdapter,
    streams: &TransferPool,
    tokens: usize,
) {
    let guard = Arc::new(Guard::default());
    let mut source = adapter.create_slot(guard.clone()).unwrap();
    let mut target = adapter.create_slot(guard).unwrap();
    sync(runner, &mut source, &prompt(runner, tokens, 0x9e37_79b9));
    sync(runner, &mut target, &prompt(runner, tokens + 200, 0x2545_f491));
    let checkpoint = capture(adapter, &mut source, streams);
    let expected = snapshot(runner, &source);
    load(adapter, &mut target, &checkpoint, streams, false);
    assert!(adapter.validate(&mut target, &checkpoint.positions).unwrap());
    runner.reconcile_state(&mut target, tokens).unwrap();
    assert!(snapshot(runner, &target) == expected, "{tokens}: restored state differs");
    assert_eq!(
        continue_greedy(runner, &mut target, 24),
        continue_greedy(runner, &mut source, 24),
        "{tokens}: restored decode diverged"
    );
    assert!(
        snapshot(runner, &target) == snapshot(runner, &source),
        "{tokens}: state diverged after decoding"
    );
    println!("snapshot round trip at {tokens} tokens: identical payloads");
}

/// C++'s `Positions` check: compressed row counts on which every component
/// of a ratio agrees, but which the frontier does not give, are refused
/// before the slot changes.
fn refuses_other_compressed_rows(
    runner: &DeepSeekRunner,
    adapter: &DeepSeekAdapter,
    streams: &TransferPool,
) {
    let guard = Arc::new(Guard::default());
    let mut slot = adapter.create_slot(guard).unwrap();
    sync(runner, &mut slot, &prompt(runner, 1031, 0x9e37_79b9));
    let checkpoint = capture(adapter, &mut slot, streams);
    let inventory = runner.engine().inventory();
    for counter in 1..inventory.counters() as u32 {
        let mut positions = checkpoint.positions.clone();
        for (position, component) in positions.iter_mut().zip(inventory.components()) {
            if component.counter == counter {
                position.valid_rows -= 1;
            }
        }
        assert!(adapter.begin_restore(&mut slot, &positions).is_err(), "counter {counter}");
        assert_eq!(
            adapter.positions(&slot),
            checkpoint.positions,
            "refused restore changed the slot"
        );
    }
    println!("compressed row counts other than the frontier's are refused");
}

fn check_mode(dspark: bool) {
    let runner = runner(dspark);
    conformance(&runner, b"conformance", &CHECKS);
    let adapter =
        DeepSeekAdapter::new(Arc::clone(runner.engine()), b"conformance".to_vec()).unwrap();
    let streams = TransferPool::new(2).unwrap();
    for tokens in [3, 100, 131, 1031, 2500] {
        snapshot_round_trip(&runner, &adapter, &streams, tokens);
    }
    refuses_other_compressed_rows(&runner, &adapter, &streams);
    println!("{} conformance checks passed", if dspark { "DSpark" } else { "autoregressive" });
}

#[test]
fn autoregressive_conformance() {
    let _serial = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
    check_mode(false);
}

#[test]
fn dspark_conformance() {
    let _serial = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
    check_mode(true);
}
