//! Prompt passes split by layer groups while other sessions decode (#1042,
//! `tests/models/qwen38_flash_next/layered_prefill_test.cpp`):
//! cargo test --profile gpu-test -p gufo-qwen38-flash-next --features gpu --test layered_prefill
//!
//! A split pass gives the logits of an unsplit one bit for bit, whatever the
//! other sessions decode between its groups (MTP chains alone and batches of
//! eight, the widest rows of the shared scratch), and through the serving
//! pool every token and top log probability of the prompt and of the
//! decoders stays as it is alone, AR and MTP
//! (`gufo_serve::layered_prefill::check_layered_prefill`).

#![cfg(feature = "gpu")]
#![allow(clippy::unwrap_used)]

mod common;

use std::sync::{Arc, Mutex, PoisonError};

use common::{mtp_path, trunk_path};
use gufo_core::sampling::{SamplerState, SamplingConfig};
use gufo_core::text::{TextModelRunner, Token};
use gufo_qwen38_flash_next::engine::{DecodeRequest, Model, ModelOptions, SyncProgress};
use gufo_qwen38_flash_next::executor::SessionMode;
use gufo_qwen38_flash_next::runner::{FlashNextRunner, MtpOptions, RunnerOptions};
use gufo_serve::layered_prefill::{LayeredPrefillCase, check_layered_prefill};

/// One model on the device at a time.
static SERIAL: Mutex<()> = Mutex::new(());

const CONTEXT: u32 = 16384;

/// Varied text, so MTP drafts are rejected as well as accepted.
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

fn runner(mtp: bool) -> Arc<FlashNextRunner> {
    if !trunk_path().exists() || (mtp && !mtp_path().exists()) {
        panic!("the Flash-Next artifacts are missing");
    }
    Arc::new(
        FlashNextRunner::load(&RunnerOptions {
            model_path: trunk_path(),
            max_context: CONTEXT,
            persistence: false,
            mtp: mtp.then(|| MtpOptions {
                model_path: mtp_path(),
                max_draft_tokens: 7,
            }),
            sessions: 4,
            vision_model_path: None,
            enable_yarn: false,
        })
        .unwrap(),
    )
}

fn tokens(runner: &FlashNextRunner, text: &str) -> Vec<Token> {
    runner.tokenize(text).unwrap()
}

fn check(name: &str, runner: &Arc<FlashNextRunner>, test: &LayeredPrefillCase) -> bool {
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

/// The checks of the C++ test for one loaded mode: three decoders batched in
/// every round, then one decoder with 8 and 3 groups, without and with the
/// cache's planned prompt checkpoints.
fn conformance(mode: &str, runner: &Arc<FlashNextRunner>) {
    let profile = runner.scheduling_profile().unwrap();
    assert_eq!(
        (
            profile.pass_tokens,
            profile.max_layer_groups,
            profile.max_yield_decode_width
        ),
        (4096, 8, 8)
    );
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
        test.prompt.len() > 2 * profile.pass_tokens,
        "the layered prompt is shorter than two passes"
    );
    let mut passed = true;
    // Batched AR and batched MTP chains between the groups.
    let batched = LayeredPrefillCase {
        layer_groups: 8,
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
    // With the cache, passes also capture prompt checkpoints in place.
    for cache_prompt in [false, true] {
        for groups in [8, 3] {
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
fn mtp_layered_passes_keep_every_output() {
    let _serial = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
    conformance("MTP", &runner(true));
}

fn greedy() -> SamplerState {
    SamplerState::new(SamplingConfig::default(), &[]).unwrap()
}

/// The pass itself: stopped between the layer groups of both passes of a
/// 5,000-token prompt, with nothing, an MTP decode step, or a batched step
/// of three or of eight (64 rows) of other sessions between groups, it
/// leaves the logits of the unsplit pass bit for bit. The decodes also wait
/// for the n-gram rows the first pass reads for the second, which the second
/// then takes from beside the table.
#[test]
fn split_pass_logits_equal_the_unsplit_pass() {
    let _serial = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
    if !trunk_path().exists() || !mtp_path().exists() {
        panic!("the Flash-Next artifacts are missing");
    }
    let context = common::CONTEXT;
    let mut model = Model::load(
        &trunk_path(),
        ModelOptions {
            max_context: context,
            mtp_model_path: Some(mtp_path()),
            decode_concurrency: 8,
            ..ModelOptions::default()
        },
    )
    .unwrap();
    let prompt: Vec<i32> = (0..5000).map(|i| 1000 + (i * 7919 + 13) % 50_000).collect();
    let mut plain = model
        .create_session(SessionMode::Speculative, context)
        .unwrap();
    model.sync(&mut plain, &prompt).unwrap();
    let expected = plain.logits().to_vec();
    drop(plain);

    let mut others: Vec<_> = (0..8)
        .map(|_| {
            model
                .create_session(SessionMode::Speculative, context)
                .unwrap()
        })
        .collect();
    for (i, other) in others.iter_mut().enumerate() {
        let warm: Vec<i32> = (0..80).map(|j| 2000 + (i as i32 * 80 + j) * 37).collect();
        model.sync(other, &warm).unwrap();
    }
    let mut samplers: Vec<SamplerState> = (0..8).map(|_| greedy()).collect();
    let mut failures = Vec::new();
    for decoders in [0usize, 1, 3, 8] {
        let mut split = model
            .create_session(SessionMode::Speculative, context)
            .unwrap();
        let mut progress = model.begin_sync(&mut split, &prompt, &[], &[], 8).unwrap();
        let mut stops = 0u32;
        while let SyncProgress::Paused(paused) = progress {
            assert!(paused.pass().is_some_and(|pass| pass.stopped()));
            if decoders == 1 {
                model
                    .decode_step(&mut others[0], 8, &mut samplers[0], false)
                    .unwrap();
            } else if decoders > 1 {
                let mut requests: Vec<DecodeRequest<'_>> = others[..decoders]
                    .iter_mut()
                    .zip(samplers.iter_mut())
                    .map(|(session, sampler)| DecodeRequest {
                        session,
                        max_tokens: 8,
                        sampler,
                        stop_at_eos: false,
                    })
                    .collect();
                for result in model.decode_batch(&mut requests) {
                    result.unwrap();
                }
            }
            stops += 1;
            progress = model.resume_sync(&mut split, paused).unwrap();
        }
        let differ = split
            .logits()
            .iter()
            .zip(&expected)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        println!("split pass decoders={decoders} stops={stops} differing_logits={differ}");
        // Both passes stop.
        if stops < 2 {
            failures.push(format!("{decoders} decoders: the passes did not stop"));
        }
        if split.logits().len() != expected.len() || differ != 0 {
            failures.push(format!(
                "{decoders} decoders: {differ} logits differ from the unsplit pass"
            ));
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}
