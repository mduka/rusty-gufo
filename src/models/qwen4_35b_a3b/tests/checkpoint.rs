//! The in-pass prefill checkpoint (Flash-Next's `CheckPrefillCheckpoint` of
//! `snapshot_test.cpp`) on Qwen4-35B-A3B: a pass that captures a boundary on
//! its way reports the capture's time, its checkpoint has the size its
//! admission claim named and restores byte for byte after a reset, and its
//! borrowed and its serialized form resume the prompt and a sampled
//! continuation alike. Without device headroom for the checkpoint storage
//! the pass ends at the boundary instead: the session then runs the passes
//! of one split there and matches it exactly (logits, sampled continuation,
//! the boundary's bytes, the resumed prompt). Autoregressive and MTP
//! sessions, cold and warm, a boundary in the first or the second pass, one
//! at the end of the prompt, tails of 11 and 12 rows behind it (a boundary
//! the four-token alignment moved back):
//! cargo test --profile gpu-test -p gufo-qwen4-35b-a3b --features gpu --test checkpoint
//!
//! Unlike Flash-Next's check, an in-pass checkpoint is not compared with
//! passes split at its boundary: Qwen4's prefill depends on where passes
//! split and on the in-pass checkpoint points, in Gufo's C++ executor as
//! here (`docs/development/models/qwen4-35b-a3b/CHECKS.md`).
//!
//! The overflow and short cases of the C++ check, and several checkpoints
//! deep inside long passes (`CheckDeepPrefillCheckpoints`, 32K context), run
//! with `--ignored`.

#![cfg(feature = "gpu")]
#![allow(clippy::unwrap_used)]

mod common;

use std::sync::{Mutex, MutexGuard, PoisonError};

use common::{mtp_path, trunk_path};
use gufo_core::sampling::{SamplerState, SamplingConfig};
use gufo_qwen4_35b_a3b::engine::{Model, ModelOptions, Session, SpeculativeStats};
use gufo_qwen4_35b_a3b::executor::SessionMode;

const CONTEXT: u32 = 8192;
const DEEP_CONTEXT: u32 = 32768;

/// One model at a time: the tests load the whole artifact, and one caps the
/// reported device memory for the process.
static SERIAL: Mutex<()> = Mutex::new(());

fn serial() -> MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(PoisonError::into_inner)
}

fn load(context: u32) -> Model {
    Model::load(
        &trunk_path(),
        ModelOptions {
            max_context: context,
            mtp_model_path: Some(mtp_path()),
            max_draft_tokens: 7,
            ..gufo_qwen4_35b_a3b::model_options()
        },
    )
    .unwrap()
}

/// Restores the reported device memory when dropped.
struct Unlimit;

impl Drop for Unlimit {
    fn drop(&mut self) {
        gufo_hip::cap_reported_device_free(usize::MAX);
    }
}

/// The 4095-token prompt of the snapshot check.
fn prompt(model: &Model) -> Vec<i32> {
    let pattern = model.tokenize(
        "The quick brown fox jumps over the lazy dog. \
         Strix Halo executes this deterministic benchmark sequence. ",
    );
    (0..4095).map(|i| pattern[i % pattern.len()]).collect()
}

fn decode(model: &mut Model, session: &mut Session, count: usize) -> (Vec<i32>, SpeculativeStats) {
    let config = SamplingConfig {
        temperature: 0.8,
        top_k: 20,
        top_p: 0.95,
        seed: 73,
        ..SamplingConfig::default()
    };
    let history: Vec<u32> = session.tokens().iter().map(|&t| t as u32).collect();
    let mut sampler = SamplerState::new(config, &history).unwrap();
    let before = session.statistics();
    let mut tokens = Vec::new();
    while tokens.len() < count {
        let step = model
            .decode_step(session, 8.min(count - tokens.len()), &mut sampler, false, 1)
            .unwrap();
        assert!(!step.tokens.is_empty(), "empty decode step");
        tokens.extend_from_slice(&step.tokens);
    }
    let after = session.statistics();
    (
        tokens,
        SpeculativeStats {
            cycles: after.cycles - before.cycles,
            drafted: after.drafted - before.drafted,
            accepted: after.accepted - before.accepted,
            small_head_cycles: after.small_head_cycles - before.small_head_cycles,
            lookup: after.lookup - before.lookup,
            lookup_accepted: after.lookup_accepted - before.lookup_accepted,
        },
    )
}

fn bits(logits: &[f32]) -> Vec<u32> {
    logits.iter().map(|v| v.to_bits()).collect()
}

/// `CheckPrefillCheckpoint` as it holds for Qwen4-35B-A3B: `warm` tokens
/// synced first, the boundary `suffix` tokens before the end. Without
/// device headroom the checkpoint is a host payload.
fn check(model: &mut Model, prompt: &[i32], mode: SessionMode, warm: usize, suffix: usize) {
    check_with(model, prompt, mode, warm, suffix, true);
}

fn check_with(
    model: &mut Model,
    prompt: &[i32],
    mode: SessionMode,
    warm: usize,
    suffix: usize,
    borrowed: bool,
) {
    let what = format!("mode {mode:?} tokens {} warm {warm} suffix {suffix}", prompt.len());
    let mut source = model.create_session(mode, CONTEXT).unwrap();
    // Without headroom the pass ends at the boundary (#937), so sessions
    // split there run the source's passes: `whole` goes on to the end,
    // `split` keeps the boundary for the restored one.
    let mut references = (!borrowed).then(|| {
        (model.create_session(mode, CONTEXT).unwrap(), model.create_session(mode, CONTEXT).unwrap())
    });
    if warm != 0 {
        model.sync(&mut source, &prompt[..warm]).unwrap();
        if let Some((whole, split)) = references.as_mut() {
            model.sync(whole, &prompt[..warm]).unwrap();
            model.sync(split, &prompt[..warm]).unwrap();
        }
    }
    let boundary = prompt.len() - suffix;
    let claim = model.prefill_checkpoint_bytes(&source, boundary as u32);
    let (captured, capture_ms) = model.sync_through(&mut source, prompt, boundary).unwrap();
    assert!(
        captured.is_borrowed() == borrowed,
        "{what}: the checkpoint was borrowed: {}",
        captured.is_borrowed()
    );
    let checkpoint = captured.to_bytes().unwrap();
    assert!(
        capture_ms.is_finite() && capture_ms > 0.0,
        "{what}: in-pass checkpoint capture time was not reported"
    );
    assert_eq!(
        checkpoint.len() as u64,
        claim,
        "{what}: in-pass checkpoint differs from its admission claim"
    );
    if let Some((whole, split)) = references.as_mut() {
        model.sync(whole, &prompt[..boundary]).unwrap();
        model.sync(whole, prompt).unwrap();
        assert!(
            bits(source.logits()) == bits(whole.logits()),
            "{what}: the checkpoint changed split-pass logits"
        );
        let continued = decode(model, &mut source, 8);
        let expected = decode(model, whole, 8);
        assert!(
            continued.0 == expected.0
                && continued.1.drafted == expected.1.drafted
                && continued.1.accepted == expected.1.accepted,
            "{what}: the sampled continuation differs from the split passes'"
        );
        assert!(
            bits(source.logits()) == bits(whole.logits()),
            "{what}: the sampled continuation changed logits"
        );
        model.sync(split, &prompt[..boundary]).unwrap();
        assert!(
            checkpoint == model.save_snapshot(split).unwrap(),
            "{what}: the boundary differs from a pass ending there"
        );
    }
    model.reset(&mut source);
    model.restore(&mut source, &captured).unwrap();
    assert!(
        model.save_snapshot(&mut source).unwrap() == checkpoint,
        "{what}: in-pass checkpoint did not survive source reset"
    );
    let mut raw = model.create_session(mode, CONTEXT).unwrap();
    model.restore_snapshot(&mut raw, &checkpoint).unwrap();
    model.sync(&mut raw, prompt).unwrap();
    model.sync(&mut source, prompt).unwrap();
    let resumed = model.save_snapshot(&mut source).unwrap();
    assert!(
        model.save_snapshot(&mut raw).unwrap() == resumed,
        "{what}: borrowed and serialized boundaries resumed differently"
    );
    if let Some((_, split)) = references.as_mut() {
        model.sync(split, prompt).unwrap();
        assert!(
            model.save_snapshot(split).unwrap() == resumed,
            "{what}: restored boundary did not resume as the split passes"
        );
    }
    let continued = decode(model, &mut source, 8);
    let expected = decode(model, &mut raw, 8);
    assert!(
        continued.0 == expected.0
            && continued.1.drafted == expected.1.drafted
            && continued.1.accepted == expected.1.accepted
            && bits(source.logits()) == bits(raw.logits()),
        "{what}: borrowed and serialized boundaries continued differently"
    );
    println!("in-pass checkpoint {what}: restore exact, capture {capture_ms:.1} ms");
}

#[test]
fn in_pass_checkpoints_restore_exactly() {
    let _serial = serial();
    let mut model = load(CONTEXT);
    let prompt = prompt(&model);
    {
        // Before any capture commits the checkpoint storage: without device
        // headroom for it, the checkpoint comes from a pass split at its
        // boundary instead of failing the request (#937), and the session
        // matches one split there.
        let _unlimit = Unlimit;
        gufo_hip::cap_reported_device_free(0);
        for mode in [SessionMode::Autoregressive, SessionMode::Speculative] {
            check_with(&mut model, &prompt, mode, 0, 7, false);
        }
    }
    let mut warm = prompt.clone();
    warm.extend_from_slice(&prompt[..33]);
    let mut overflow = prompt.clone();
    overflow.extend_from_slice(&prompt[..2051]);
    for mode in [SessionMode::Autoregressive, SessionMode::Speculative] {
        // The boundary in one pass across the indexer budget, cold and warm.
        check(&mut model, &prompt, mode, 0, 7);
        check(&mut model, &warm, mode, prompt.len(), 7);
        // An eight-row suffix behind a boundary that four-token alignment
        // moved back by three (sparse at 2,048, and after a warm prefix so
        // the pass starts off the alignment), and a tail beyond it.
        check(&mut model, &prompt[..2059], mode, 0, 11);
        check(&mut model, &warm[..4111], mode, prompt.len(), 11);
        check(&mut model, &prompt[..2060], mode, 0, 12);
    }
    // The boundary in the second of two passes, one pass of 2,055 tokens,
    // and a boundary at the prompt's end.
    check(&mut model, &overflow, SessionMode::Autoregressive, 0, 7);
    check(&mut model, &warm[..2055], SessionMode::Speculative, 0, 7);
    check(&mut model, &prompt, SessionMode::Autoregressive, 0, 0);
}

#[test]
#[ignore = "QUALITY check on the Qwen4-35B-A3B artifact"]
fn in_pass_checkpoint_covers_every_shape() {
    let _serial = serial();
    let mut model = load(CONTEXT);
    let prompt = prompt(&model);
    let mut overflow = prompt.clone();
    overflow.extend_from_slice(&prompt[..2051]);
    let mut warm = prompt.clone();
    warm.extend_from_slice(&prompt[..33]);
    for mode in [SessionMode::Autoregressive, SessionMode::Speculative] {
        check(&mut model, &prompt, mode, 0, 7);
        check(&mut model, &warm, mode, prompt.len(), 7);
        check(&mut model, &overflow, mode, prompt.len(), 7);
        check(&mut model, &prompt[..2040], mode, 0, 7);
        check(&mut model, &prompt, mode, 0, 0);
        check(&mut model, &warm[..2055], mode, 0, 7);
    }
}

/// `CheckDeepPrefillCheckpoints` as it holds for Qwen4-35B-A3B: checkpoints
/// captured inside long prefill passes are all returned, each restores byte
/// for byte, and its borrowed and its serialized form resume the prompt
/// alike. Flash-Next's check also compares them with a prompt split at the
/// boundaries and the same pass ends; Qwen4's differ from those deep in the
/// prompt, in Gufo's C++ executor as here.
fn check_deep(
    model: &mut Model,
    prompt: &[i32],
    mode: SessionMode,
    warm: usize,
    boundaries: &[usize],
) {
    let what =
        format!("mode {mode:?} tokens {} warm {warm} boundaries {boundaries:?}", prompt.len());
    let mut source = model.create_session(mode, DEEP_CONTEXT).unwrap();
    if warm != 0 {
        model.sync(&mut source, &prompt[..warm]).unwrap();
    }
    let (checkpoints, _) = model.sync_through_all(&mut source, prompt, boundaries).unwrap();
    assert_eq!(
        checkpoints.len(),
        boundaries.len(),
        "{what}: deep checkpoints were not all returned"
    );
    // 14,336 where the host could map the wide pass scratch, else 4,224.
    println!("{what}: pass width {}", model.pass_through());
    for (checkpoint, &boundary) in checkpoints.iter().zip(boundaries) {
        let bytes = checkpoint.to_bytes().unwrap();
        let mut restored = model.create_session(mode, DEEP_CONTEXT).unwrap();
        let mut raw = model.create_session(mode, DEEP_CONTEXT).unwrap();
        model.restore(&mut restored, checkpoint).unwrap();
        assert!(
            model.save_snapshot(&mut restored).unwrap() == bytes,
            "{what}: deep checkpoint at {boundary} did not restore byte for byte"
        );
        model.restore_snapshot(&mut raw, &bytes).unwrap();
        model.sync(&mut restored, prompt).unwrap();
        model.sync(&mut raw, prompt).unwrap();
        assert!(
            model.save_snapshot(&mut restored).unwrap() == model.save_snapshot(&mut raw).unwrap(),
            "{what}: deep checkpoint at {boundary} resumed differently from its payload"
        );
    }
    println!("deep checkpoints {what}: exact");
}

#[test]
#[ignore = "deep in-pass checkpoints at 32K context (several minutes)"]
fn deep_prefill_checkpoints_restore_exactly() {
    let _serial = serial();
    let mut model = load(DEEP_CONTEXT);
    let pattern = model.tokenize(
        "The quick brown fox jumps over the lazy dog. \
         Strix Halo executes this deterministic benchmark sequence. ",
    );
    // A varied long prompt: the pattern with a running index, so the sparse
    // selection differs from row to row.
    let mut prompt = Vec::new();
    for i in 0.. {
        if prompt.len() >= 16000 {
            break;
        }
        prompt.extend(model.tokenize(&format!(" step {}: ", i * 7919)));
        prompt.extend_from_slice(&pattern);
    }
    prompt.truncate(16000);
    for mode in [SessionMode::Autoregressive, SessionMode::Speculative] {
        // 4,096-row passes: the sparse budget's first row and a point off the
        // four-token alignment in the first pass, two in the second, and a
        // deep one off the alignment.
        check_deep(&mut model, &prompt, mode, 0, &[2048, 3074, 6146, 7168, 12290]);
        // A pass starting off the alignment after a warm prefix.
        check_deep(&mut model, &prompt[..10000], mode, 4095, &[6144, 8190]);
        // Points five rows into the pass (a split there runs a narrow head
        // pass) and four rows apart, closer than the draft depth.
        check_deep(&mut model, &prompt[..10000], mode, 4095, &[4100, 4104, 6144]);
        // More boundaries than one pass captures: the pass ends at the
        // fourth and the next one takes the fifth.
        check_deep(&mut model, &prompt[..8000], mode, 0, &[512, 1024, 2048, 3072, 3584]);
    }
}
