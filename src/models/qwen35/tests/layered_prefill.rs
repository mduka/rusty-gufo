//! Prompt passes split by layer groups while other sessions decode (#1079,
//! `tests/models/qwen27b/layered_prefill_test.cpp`):
//! cargo test --profile gpu-test -p gufo-qwen35 --features gpu --test layered_prefill
//!
//! A split pass gives the logits of an unsplit one bit for bit, whatever the
//! other sessions run between its groups, and through the serving pool every
//! token and log probability of the prompt and of the decoders stays as it
//! is alone (`gufo_serve::layered_prefill::check_layered_prefill`). A
//! request cancelled between two layer groups of its second pass keeps its
//! first pass, and the same prompt resent continues there with the output
//! of an uncancelled run (`check_prefill_cancellation`). Needs the
//! Qwen3.8 27B UD-Q4_K_XL (`GUFO_QWEN27B_MODEL`, else the pinned file in the
//! Hugging Face cache) and runs DFlash2 too with its draft
//! (`GUFO_QWEN27B_DFLASH`, else the pinned file); the dense Qwen3.5 0.8B
//! check needs its pinned Q8_0.

#![cfg(feature = "gpu")]
#![allow(clippy::unwrap_used)]

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, PoisonError};

use gufo_core::text::{TextModelRunner, Token};
use gufo_qwen35::Model;
use gufo_qwen35::dflash::policy::DraftPolicy;
use gufo_qwen35::engine::{MAX_WIDE_VERIFY_ROWS, PromptProgress};
use gufo_qwen35::runner::{DFlashOptions, QwenRunner, RunnerOptions};
use gufo_serve::layered_prefill::{
    LayeredPrefillCase, PrefillCancellationCase, check_layered_prefill, check_prefill_cancellation,
};

/// One target model on the device at a time.
static SERIAL: Mutex<()> = Mutex::new(());

const CONTEXT: u32 = 16384;

fn hub(relative: &str) -> PathBuf {
    PathBuf::from(std::env::var_os("HOME").unwrap())
        .join(".cache/huggingface/hub")
        .join(relative)
}

fn target() -> PathBuf {
    std::env::var_os("GUFO_QWEN27B_MODEL")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            hub("models--unsloth--Qwen3.8-27B-GGUF/snapshots/\
                 ce331efc48d5722b4b8041f72793e530eae18d9b/Qwen3.8-27B-UD-Q4_K_XL.gguf")
        })
}

fn draft() -> PathBuf {
    std::env::var_os("GUFO_QWEN27B_DFLASH")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            hub("models--z-lab--Qwen3.8-27B-DFlash2-GGUF/snapshots/\
                 2d9571f8ce46e151f61c6499c99dee6079e1d610/Qwen3.8-27B-DFlash2-Q4_K_M.gguf")
        })
}

fn dense() -> PathBuf {
    hub("models--unsloth--Qwen3.5-0.8B-GGUF/snapshots/\
         6ab461498e2023f6e3c1baea90a8f0fe38ab64d0/Qwen3.5-0.8B-Q8_0.gguf")
}

/// Varied text, so DFlash2 drafts are rejected as well as accepted.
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

fn runner(model: &Path, draft: Option<&Path>) -> Arc<QwenRunner> {
    Arc::new(
        QwenRunner::load(&RunnerOptions {
            model_path: model.into(),
            max_context: CONTEXT,
            persistence: false,
            dflash: draft.map(|path| DFlashOptions {
                model_path: path.into(),
                max_draft_tokens: 7,
                min_draft_tokens: 1,
                policy: DraftPolicy::Adaptive,
            }),
            sessions: 4,
            vision_model_path: None,
        })
        .unwrap(),
    )
}

fn tokens(runner: &QwenRunner, text: &str) -> Vec<Token> {
    runner.tokenize(text).unwrap()
}

fn check(name: &str, runner: &Arc<QwenRunner>, test: &LayeredPrefillCase) -> bool {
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
/// in every round, then one decoder with 16 and 3 groups, without and with
/// the cache's planned prompt checkpoints.
fn conformance(mode: &str, runner: &Arc<QwenRunner>) {
    let mut test = LayeredPrefillCase {
        // Three passes: two full 4,096-row ones and a tail.
        prompt: tokens(runner, &ledger(600)),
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
        "the layered prompt is shorter than two passes"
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
    conformance("AR", &runner(&target(), None));
}

#[test]
fn dflash2_layered_passes_keep_every_output() {
    let _serial = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
    conformance("DFlash2", &runner(&target(), Some(&draft())));
}

/// The dense Qwen3.5 share the runner and its profile.
#[test]
fn dense_qwen35_layered_passes_keep_every_output() {
    let _serial = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
    let runner = runner(&dense(), None);
    let profile = runner.scheduling_profile().unwrap();
    assert_eq!((profile.pass_tokens, profile.max_layer_groups), (4096, 16));
    let test = LayeredPrefillCase {
        prompt: tokens(&runner, &ledger(600)),
        decoder_prompt: tokens(&runner, "Name three prime numbers and explain why."),
        decoder_output_tokens: 32,
        layer_groups: 5,
        cache_prompt: true,
        ..LayeredPrefillCase::default()
    };
    assert!(check("dense,5_groups_cached", &runner, &test));
}

/// A cancelled request keeps its completed pass through the serving pool
/// (Gufo v0.34.0's `partial_prefill_retention` with `prefill_rollback`).
fn cancellation(mode: &str, runner: &Arc<QwenRunner>) {
    let test = PrefillCancellationCase {
        prompt: tokens(runner, &ledger(600)),
        layer_groups: 4,
        ..PrefillCancellationCase::default()
    };
    let failures = check_prefill_cancellation(runner, &test);
    for failure in &failures {
        eprintln!("{mode}: {failure}");
    }
    println!(
        "{mode},prefill_cancellation,{}",
        if failures.is_empty() { "PASS" } else { "FAIL" }
    );
    assert!(failures.is_empty(), "{mode}: cancelled prefill");
}

#[test]
fn autoregressive_cancelled_prefill_keeps_completed_passes() {
    let _serial = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
    cancellation("AR", &runner(&target(), None));
}

#[test]
fn dflash2_cancelled_prefill_keeps_completed_passes() {
    let _serial = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
    cancellation("DFlash2", &runner(&target(), Some(&draft())));
}

#[test]
fn dense_qwen35_cancelled_prefill_keeps_completed_passes() {
    let _serial = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
    cancellation("dense", &runner(&dense(), None));
}

/// The pass itself: stopped before its yield layers in both chunks of a
/// 5,000-token prompt, with other sessions running a decode step, a batched
/// step of eight and a 64-row verification (the widest scratch writes)
/// between groups, it leaves the logits of the unsplit pass bit for bit.
#[test]
fn split_pass_logits_equal_the_unsplit_pass() {
    let _serial = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
    let mut model = Model::load(&target(), 8192).unwrap();
    let prompt: Vec<u32> = (0..5000u32)
        .map(|i| 1000 + (i * 7919 + 13) % 50_000)
        .collect();
    let mut plain = model.new_session().unwrap();
    let expected_token = model.forward_prompt(&mut plain, &prompt, 0, true).unwrap();
    let expected = model.logits(&plain).unwrap();

    let mut others: Vec<_> = (0..8).map(|_| model.new_session().unwrap()).collect();
    let warm: Vec<u32> = (0..80u32).map(|i| 2000 + i * 37).collect();
    for other in &mut others {
        model.forward_prompt(other, &warm, 0, true).unwrap();
    }
    let mut split = model.new_session().unwrap();
    let mut pass = model
        .begin_prompt(&mut split, &prompt, 0, true, 16)
        .unwrap();
    let mut stops = 0u32;
    let token = loop {
        match model.run_prompt(&mut split, &mut pass).unwrap() {
            PromptProgress::Done(token) => break token,
            PromptProgress::Stopped => {
                assert!(pass.stopped());
                let position = 80 + stops;
                match stops % 3 {
                    0 => {
                        model
                            .forward_token(&mut others[0], 3000 + stops, position, true)
                            .unwrap();
                    }
                    1 => {
                        let mut items: Vec<_> = others
                            .iter_mut()
                            .map(|session| (session, 3000 + stops, position))
                            .collect();
                        model.forward_token_batch(&mut items).unwrap();
                    }
                    _ => {
                        let rows: Vec<u32> =
                            (0..MAX_WIDE_VERIFY_ROWS as u32).map(|i| 4000 + i).collect();
                        model
                            .verify(&mut others[7], &rows, 200 + stops * 64)
                            .unwrap();
                    }
                }
                stops += 1;
            }
        }
    };
    // 15 stops in each of the two chunks.
    assert_eq!(stops, 30);
    assert_eq!(token, expected_token);
    let logits = model.logits(&split).unwrap();
    assert!(
        logits
            .iter()
            .zip(&expected)
            .all(|(a, b)| a.to_bits() == b.to_bits()),
        "the split pass changed the logits"
    );
}
