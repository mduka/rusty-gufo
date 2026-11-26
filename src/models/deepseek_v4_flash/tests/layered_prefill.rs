//! Prompt passes split by layer groups while other sessions decode (#1080,
//! `tests/models/deepseek_v4_flash/layered_prefill_test.cpp`):
//! cargo test --profile gpu-test -p gufo-deepseek-v4-flash --features gpu,models \
//!   --test layered_prefill -- --nocapture
//!
//! A split pass leaves the logits and the snapshot of an unsplit one bit for
//! bit, whatever other sessions decode between its groups (through the
//! engine's small decode workspace, while the pass's workspace is parked),
//! and a pass dropped while stopped returns its workspace. Through the
//! serving pool every token and log probability of the prompt and of the
//! decoders stays as it is alone (`check_layered_prefill`), autoregressive
//! and with DSpark. Each mode loads the model on its own: two copies do not
//! fit beside each other. Needs the model, the support model and a gfx1151.

#![cfg(feature = "gpu")]
#![allow(clippy::unwrap_used)]

mod common;

use std::sync::{Arc, Mutex, PoisonError};

use gufo_core::text::{TextModelRunner, Token};
use gufo_deepseek_v4_flash::engine::Engine;
use gufo_deepseek_v4_flash::runner::{DeepSeekRunner, RunnerOptions};
use gufo_deepseek_v4_flash::session::{Session, SyncProgress};
use gufo_serve::layered_prefill::{LayeredPrefillCase, check_layered_prefill};

/// One target model on the device at a time.
static SERIAL: Mutex<()> = Mutex::new(());

const CONTEXT: u32 = 16384;

/// Varied text, so DSpark drafts are rejected as well as accepted.
fn ledger(entries: usize) -> String {
    let mut text = String::from("Inventory ledger.\n");
    for i in 0..entries {
        text += &format!(
            "Entry {i} holds {} units of part {}.\n",
            i * 7919 % 1009,
            i * 31 % 97
        );
    }
    text + "Which part does entry 42 hold? Answer briefly."
}

fn runner(dspark: bool) -> Arc<DeepSeekRunner> {
    Arc::new(
        DeepSeekRunner::load(&RunnerOptions {
            model_path: common::model_path(),
            max_context: CONTEXT,
            persistence: false,
            dspark_model_path: dspark.then(common::dspark_path),
            max_draft_tokens: 7,
            sessions: 1,
        })
        .unwrap(),
    )
}

fn tokens(runner: &DeepSeekRunner, text: &str) -> Vec<Token> {
    runner.tokenize(text).unwrap()
}

fn check(name: &str, runner: &Arc<DeepSeekRunner>, test: &LayeredPrefillCase) -> bool {
    let failures = check_layered_prefill(runner, test);
    for failure in &failures {
        eprintln!("{name}: {failure}");
    }
    println!(
        "{name},{}",
        if failures.is_empty() { "PASS" } else { "FAIL" }
    );
    failures.is_empty()
}

/// The checks of the C++ test for one loaded mode: three decoders batched
/// in every round (batched AR decode, batched DSpark verification), then
/// one decoder with 16 and 3 groups, without and with the cache's planned
/// prompt checkpoints.
fn conformance(mode: &str, runner: &Arc<DeepSeekRunner>) {
    let mut test = LayeredPrefillCase {
        // Three passes: two full 4,096-row ones and a tail.
        prompt: tokens(runner, &ledger(800)),
        decoder_prompt: tokens(
            runner,
            "Write a C function that reverses a singly linked list in place, then explain its \
             complexity.",
        ),
        // Enough tokens to decode in every yield of every pass.
        decoder_output_tokens: 64,
        prompt_output_tokens: 8,
        ..LayeredPrefillCase::default()
    };
    assert!(
        test.prompt.len() > 2 * 4096,
        "the layered prompt has {} tokens, fewer than two passes",
        test.prompt.len()
    );
    let mut passed = true;
    let batched = LayeredPrefillCase {
        layer_groups: 16,
        more_decoder_prompts: vec![
            tokens(
                runner,
                "List the planets of the solar system with one fact each.",
            ),
            tokens(
                runner,
                "Translate 'the quick brown fox jumps over the lazy dog' into French, German \
                 and Italian.",
            ),
        ],
        ..test.clone()
    };
    passed &= check(&format!("{mode},batched_3"), runner, &batched);
    for cache_prompt in [false, true] {
        for groups in [16, 3] {
            test.layer_groups = groups;
            test.cache_prompt = cache_prompt;
            let cached = if cache_prompt { "_cached" } else { "" };
            passed &= check(&format!("{mode},{groups}_groups{cached}"), runner, &test);
        }
    }
    assert!(passed, "{mode}: layered prefill changed an output");
}

#[test]
fn autoregressive_layered_passes_keep_every_output() {
    let _serial = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
    conformance("AR", &runner(false));
}

#[test]
fn dspark_layered_passes_keep_every_output() {
    let _serial = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
    conformance("DSpark", &runner(true));
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

/// The pass itself: stopped between its 16 layer groups in both chunks of a
/// 5,000-token prompt, with other sessions running a decode step, a batched
/// step of three and a DSpark cycle (verification) between groups, it
/// leaves the logits and the snapshot of the unsplit pass bit for bit. A
/// pass invalidated while stopped gives its workspace back for the next
/// prompt.
#[test]
fn split_pass_equals_the_unsplit_pass() {
    let _serial = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
    let dspark = common::dspark_path();
    let mut engine = Engine::open(&common::model_path(), Some(dspark.as_path())).unwrap();
    let context = 8192;
    let prompt: Vec<i32> = (0..5000i32)
        .map(|i| 1000 + (i * 7919 + 13) % 100_000)
        .collect();
    let mut plain = engine.create_session(context, false).unwrap();
    plain.sync(&mut engine, &prompt).unwrap();
    let expected = bits(plain.logits().unwrap());
    let expected_snapshot = plain.save_snapshot(&engine).unwrap();

    // Sessions are created before any pass stops.
    let mut others: Vec<Session> = (0..3)
        .map(|_| engine.create_session(context, false).unwrap())
        .collect();
    let mut speculative = engine.create_session(context, true).unwrap();
    let mut split = engine.create_session(context, false).unwrap();
    let mut abandoned = engine.create_session(context, false).unwrap();
    let warm: Vec<i32> = (0..80i32).map(|i| 2000 + i * 37).collect();
    for other in &mut others {
        other.sync(&mut engine, &warm).unwrap();
    }
    speculative.sync(&mut engine, &warm).unwrap();

    let mut progress = split.begin_sync(&mut engine, &prompt, 16).unwrap();
    let mut stops = 0u32;
    while progress == SyncProgress::Paused {
        assert!(split.paused());
        match stops % 3 {
            0 => {
                let token = others[0].argmax();
                others[0].eval(&mut engine, token).unwrap();
            }
            1 => {
                let tokens: Vec<i32> = others.iter().map(Session::argmax).collect();
                let mut items: Vec<(&mut Session, i32)> = others.iter_mut().zip(tokens).collect();
                Session::eval_batch(&mut engine, &mut items).unwrap();
            }
            _ => {
                let emitted = speculative
                    .dspark_step(&mut engine, 8, 7, None, false)
                    .unwrap();
                assert!(!emitted.is_empty(), "a DSpark cycle between groups emits");
            }
        }
        stops += 1;
        progress = split.resume_sync(&mut engine).unwrap();
    }
    // 15 stops in each of the two chunks.
    assert_eq!(stops, 30);
    assert!(
        bits(split.logits().unwrap()) == expected,
        "the split pass changed the logits"
    );
    assert!(
        split.save_snapshot(&engine).unwrap() == expected_snapshot,
        "the split pass changed the session state"
    );

    assert_eq!(
        abandoned.begin_sync(&mut engine, &prompt, 3).unwrap(),
        SyncProgress::Paused
    );
    abandoned.invalidate();
    let mut again = plain;
    again.invalidate();
    again.sync(&mut engine, &prompt).unwrap();
    assert!(
        bits(again.logits().unwrap()) == expected,
        "the workspace of a dropped pass returned changed"
    );
}
