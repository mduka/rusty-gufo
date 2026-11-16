//! Speculative verification on the target side, without a draft model:
//! cargo test --release -p gufo-qwen35 --features gpu --test verify
//!
//! A scripted draft proposes the known greedy continuation of the decode
//! fixture with deliberate mistakes. Verification, rollback and replay of the
//! recurrent state must be lossless: the emitted tokens equal the
//! autoregressive ones, and a decode step afterwards gives the autoregressive
//! logits bit for bit. A wide verification of one session (a prompt-lookup
//! copy of up to 64 rows) must equal consecutive ordinary ones.

#![cfg(feature = "gpu")]
#![allow(clippy::unwrap_used)]

use std::path::PathBuf;

use gufo_qwen35::engine::{MAX_WIDE_VERIFY_ROWS, SSM_REPLAY_CAPACITY};
use gufo_qwen35::{Engine, Snapshot};
use serde_json::Value;

fn model() -> PathBuf {
    std::env::var_os("GUFO_QWEN27B_MODEL")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(std::env::var_os("HOME").unwrap()).join(
                ".cache/huggingface/hub/models--unsloth--Qwen3.8-27B-GGUF/snapshots/\
                 ce331efc48d5722b4b8041f72793e530eae18d9b/Qwen3.8-27B-UD-Q4_K_XL.gguf",
            )
        })
}

fn fnv1a64(values: &[f32]) -> String {
    let hash = values
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .fold(0xcbf2_9ce4_8422_2325u64, |h, b| {
            (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
        });
    format!("{hash:016x}")
}

fn u32s(value: &Value) -> Vec<u32> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|v| u32::try_from(v.as_u64().unwrap()).unwrap())
        .collect()
}

#[test]
fn rolled_back_verification_is_lossless() {
    let fixture: Value =
        serde_json::from_str(include_str!("fixtures/qwen3.8-27b-decode.json")).unwrap();
    let prompt = u32s(&fixture["prompt"]);
    let ids = u32s(&fixture["decode"]["ids"]);
    let digests = fixture["decode"]["logits_fnv1a64"].as_array().unwrap();
    let mut engine = Engine::load(&model(), 4096).unwrap();
    engine
        .set_hidden_capture(true, &[5, 19, 33, 47, 61])
        .unwrap();

    // The prompt token by token, as in the fixture, then speculative steps.
    engine.reset().unwrap();
    let mut current = 0;
    for (pos, &token) in (0u32..).zip(&prompt) {
        if let Some(next) = engine
            .forward_token(token, pos, pos as usize + 1 == prompt.len())
            .unwrap()
        {
            current = next;
        }
    }
    assert_eq!(current, ids[0]);
    let (mut pos, mut emitted) = (prompt.len() as u32, 1usize);
    let target = 120;
    for step in 0.. {
        if emitted >= target {
            break;
        }
        // Up to seven drafts: the true continuation, with one wrong token at
        // a varying place in two of three steps.
        let count = (1 + step % 7).min(target - emitted);
        let mut proposal: Vec<u32> = ids[emitted..emitted + count].to_vec();
        if step % 3 != 2 {
            let wrong = step % count;
            proposal[wrong] = proposal[wrong].wrapping_add(1) % 248_000;
        }
        let mut inputs = vec![current];
        inputs.extend(&proposal);
        engine.save_state(pos).unwrap();
        let predictions = engine.verify(&inputs, pos).unwrap();
        assert_eq!(engine.verification_hidden().len(), inputs.len() * 5 * 5120);
        let accepted = predictions
            .iter()
            .zip(&proposal)
            .take_while(|(p, d)| p == d)
            .count();
        let correction = predictions[accepted];
        engine.finish_verification().unwrap();
        if accepted + 1 < inputs.len() {
            engine.restore_state().unwrap();
            engine.commit_verified(&inputs[..=accepted], pos).unwrap();
        }
        let mut out = proposal[..accepted].to_vec();
        out.push(correction);
        assert_eq!(out, ids[emitted..emitted + out.len()], "step {step}");
        pos += out.len() as u32;
        emitted += out.len();
        current = correction;
    }
    // The state equals the autoregressive one: the next step's logits too.
    let step = emitted - 1;
    let next = engine.forward_token(current, pos, true).unwrap();
    assert_eq!(next, Some(ids[step + 1]));
    assert_eq!(
        fnv1a64(&engine.logits().unwrap()),
        digests[step + 1].as_str().unwrap()
    );
    assert_eq!(engine.last_hidden().unwrap().len(), 5 * 5120);
    assert_eq!(engine.graph_mismatches(), 0);
}

/// Rows of an ordinary verification (`kSegment`).
const SEGMENT: usize = 8;

/// Pseudo-random token IDs (`Tokens` of `wide_verification_test.cpp`).
fn tokens(count: usize, mut seed: u64) -> Vec<u32> {
    (0..count)
        .map(|_| {
            seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            1000 + ((seed >> 33) % 100_000) as u32
        })
        .collect()
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

/// Each verified row's prediction, logits and target features.
#[derive(Default)]
struct Rows {
    predictions: Vec<u32>,
    logits: Vec<f32>,
    hidden: Vec<f32>,
}

/// Verifies chain rows `begin..end` as one pass; `keep < end - begin` cuts
/// it back as a rejected draft does.
fn verify_rows(
    engine: &mut Engine,
    chain: &[u32],
    position: u32,
    (begin, end): (usize, usize),
    keep: usize,
    rows: Option<&mut Rows>,
) {
    let start = position + begin as u32;
    engine.save_state(start).unwrap();
    let predictions = engine.verify(&chain[begin..end], start).unwrap();
    if let Some(rows) = rows {
        let (model, session) = engine.parts_mut();
        for row in 0..predictions.len() {
            rows.logits
                .extend(model.verification_logits(session, row).unwrap());
        }
        rows.hidden.extend_from_slice(engine.verification_hidden());
        rows.predictions.extend(predictions);
    }
    if keep < end - begin {
        engine.restore_state().unwrap();
        engine
            .commit_verified(&chain[begin..begin + keep], start)
            .unwrap();
    }
    engine.finish_verification().unwrap();
}

/// Consecutive ordinary verifications of the chain, each accepted whole up to
/// the one that holds the last kept row.
fn reference(engine: &mut Engine, chain: &[u32], position: u32, kept: usize) -> Rows {
    let mut rows = Rows::default();
    for begin in (0..kept).step_by(SEGMENT) {
        let end = (begin + SEGMENT).min(chain.len());
        verify_rows(
            engine,
            chain,
            position,
            (begin, end),
            end.min(kept) - begin,
            Some(&mut rows),
        );
    }
    rows
}

/// The logits bits of three decode steps from `position`.
fn decode(engine: &mut Engine, position: u32) -> Vec<Vec<u32>> {
    tokens(3, u64::from(position))
        .into_iter()
        .zip(position..)
        .map(|(token, pos)| {
            engine.forward_token(token, pos, true).unwrap();
            bits(&engine.logits().unwrap())
        })
        .collect()
}

fn check_chain(engine: &mut Engine, prompt_state: &Snapshot, position: u32, width: usize) {
    let chain = tokens(width, 7919 * width as u64 + u64::from(position));
    let vocab = engine.config().vocab_size as usize;
    let label = format!("prompt {position} width {width}");

    engine.restore_snapshot(prompt_state).unwrap();
    let expected = reference(engine, &chain, position, width);
    let expected_decode = decode(engine, position + width as u32);

    engine.restore_snapshot(prompt_state).unwrap();
    let mut wide = Rows::default();
    verify_rows(engine, &chain, position, (0, width), width, Some(&mut wide));
    let capacity = engine.parts_mut().1.replay_capacity();
    assert!(
        capacity > SSM_REPLAY_CAPACITY && capacity >= width.next_power_of_two(),
        "{label}: the replay ring holds the chain ({capacity} slots)"
    );
    let feature_width = wide.hidden.len() / width;
    for row in 0..width {
        assert_eq!(
            wide.predictions[row], expected.predictions[row],
            "{label}: prediction differs at row {row}"
        );
        assert!(
            bits(&wide.logits[row * vocab..(row + 1) * vocab])
                == bits(&expected.logits[row * vocab..(row + 1) * vocab]),
            "{label}: logits differ at row {row}"
        );
        let features = row * feature_width..(row + 1) * feature_width;
        assert!(
            bits(&wide.hidden[features.clone()]) == bits(&expected.hidden[features]),
            "{label}: target features differ at row {row}"
        );
    }
    assert!(
        decode(engine, position + width as u32) == expected_decode,
        "{label}: decode after the whole chain differs"
    );

    for kept in [1, 7, 8, 9, 16, 17, 40, 56, 57, width - 1] {
        if kept == 0 || kept >= width {
            continue;
        }
        engine.restore_snapshot(prompt_state).unwrap();
        reference(engine, &chain, position, kept);
        let expected = decode(engine, position + kept as u32);
        engine.restore_snapshot(prompt_state).unwrap();
        verify_rows(engine, &chain, position, (0, width), kept, None);
        assert!(
            decode(engine, position + kept as u32) == expected,
            "{label}: decode after keeping {kept} rows differs"
        );
    }
}

/// `wide_verification_test.cpp`: a wide single-session verification gives
/// every row the predictions, logits and DFlash2 target features of
/// consecutive verifications of at most eight rows, and a rollback to any
/// kept prefix continues exactly as those verifications cut back at the same
/// token. The 100-token prompt's chains cross the split-K attention
/// threshold (128); after 2,000 tokens every segment uses split-K attention.
#[test]
fn wide_verification_equals_consecutive_ordinary_ones() {
    let mut engine = Engine::load(&model(), 4096).unwrap();
    // Taps like DFlash2's, so verification also captures target features.
    engine
        .set_hidden_capture(true, &[1, 16, 31, 46, 61])
        .unwrap();
    for prompt_size in [100u32, 2000] {
        let prompt = tokens(prompt_size as usize, u64::from(prompt_size));
        engine.reset().unwrap();
        engine.forward_prompt(&prompt, 0, true).unwrap();
        let prompt_state = engine.save_snapshot(prompt_size).unwrap();
        for width in [MAX_WIDE_VERIFY_ROWS, 20, 9] {
            check_chain(&mut engine, &prompt_state, prompt_size, width);
        }
    }
    assert_eq!(engine.graph_mismatches(), 0);
}
