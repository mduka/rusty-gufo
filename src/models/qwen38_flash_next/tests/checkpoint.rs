//! The in-pass prefill checkpoint (`CheckPrefillCheckpoint` of `snapshot_test.cpp`): a pass that captures a
//! boundary on its way leaves the same logits and sampled continuation as
//! two passes split there, its checkpoint has the size its admission claim
//! named and the bytes of a session synced to exactly the boundary, and a
//! restored checkpoint resumes exactly. Autoregressive and MTP sessions,
//! cold and warm, a boundary in the first or the second pass, one at the end
//! of the prompt, tails of 11 and 12 rows behind it (a boundary the four-token
//! alignment moved back), and without device headroom for the checkpoint
//! storage, where the pass ends at the boundary instead:
//! cargo test --profile gpu-test -p gufo-qwen38-flash-next --features gpu --test checkpoint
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
use gufo_qwen38_flash_next::checkpoint::MAX_PASS_CHECKPOINTS;
use gufo_qwen38_flash_next::engine::{Model, ModelOptions, Session, SpeculativeStats};
use gufo_qwen38_flash_next::executor::SessionMode;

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
            ..ModelOptions::default()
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

/// `CheckPrefillCheckpoint`: `warm` tokens synced first, the boundary
/// `suffix` tokens before the end. Without device headroom the checkpoint is
/// a host payload.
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
    let what = format!(
        "mode {mode:?} tokens {} warm {warm} suffix {suffix}",
        prompt.len()
    );
    let mut source = model.create_session(mode, CONTEXT).unwrap();
    let mut whole = model.create_session(mode, CONTEXT).unwrap();
    let mut split = model.create_session(mode, CONTEXT).unwrap();
    if warm != 0 {
        for session in [&mut source, &mut whole, &mut split] {
            model.sync(session, &prompt[..warm]).unwrap();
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
    model.sync(&mut whole, &prompt[..boundary]).unwrap();
    model.sync(&mut whole, prompt).unwrap();
    assert!(
        bits(source.logits()) == bits(whole.logits()),
        "{what}: in-pass checkpoint changed split-pass logits"
    );
    let continued = decode(model, &mut source, 8);
    let expected = decode(model, &mut whole, 8);
    assert!(
        continued.0 == expected.0
            && continued.1.drafted == expected.1.drafted
            && continued.1.accepted == expected.1.accepted,
        "{what}: in-pass sampled continuation differs"
    );
    assert!(
        bits(source.logits()) == bits(whole.logits()),
        "{what}: in-pass sampled continuation changed logits"
    );
    model.sync(&mut split, &prompt[..boundary]).unwrap();
    let ending = model.save_snapshot(&split).unwrap();
    assert!(
        checkpoint == ending,
        "{what}: in-pass boundary differs from a pass ending there"
    );
    model.reset(&mut source);
    model.restore(&mut source, &captured).unwrap();
    assert!(
        model.save_snapshot(&source).unwrap() == checkpoint,
        "{what}: in-pass checkpoint did not survive source reset"
    );
    let mut raw = model.create_session(mode, CONTEXT).unwrap();
    model.restore_snapshot(&mut raw, &checkpoint).unwrap();
    model.sync(&mut raw, prompt).unwrap();
    model.sync(&mut source, prompt).unwrap();
    let resumed = model.save_snapshot(&source).unwrap();
    assert!(
        model.save_snapshot(&raw).unwrap() == resumed,
        "{what}: borrowed and serialized boundaries resumed differently"
    );
    model.sync(&mut split, prompt).unwrap();
    assert!(
        model.save_snapshot(&split).unwrap() == resumed,
        "{what}: restored boundary did not resume exactly"
    );
    println!("in-pass checkpoint {what}: restore exact, capture {capture_ms:.1} ms");
}

#[test]
fn in_pass_checkpoint_equals_a_pass_ending_there() {
    let _serial = serial();
    let mut model = load(CONTEXT);
    let prompt = prompt(&model);
    {
        // Before any capture commits the checkpoint storage: without device
        // headroom for it, the checkpoint comes from a pass split at its
        // boundary instead of failing the request (#937).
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
#[ignore = "QUALITY check on the Flash-Next artifact"]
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

/// Where a reference session splits a prompt so that each checkpoint it is
/// compared with ends a pass, and every other pass is the one the checked
/// session runs (`SplitPlan`): the ascending union of `boundaries` and the
/// pass ends the feed plans from `start` to `end`. A prefill pass takes up
/// to the pass chunk (all rows when at most the pass width remain), less
/// what puts the next pass off a selection block, and ends early at the
/// [`MAX_PASS_CHECKPOINTS`]-th boundary it covers, or with `in_pass` false
/// (no device room for the checkpoint storage) at the first.
fn split_plan(
    model: &Model,
    start: usize,
    end: usize,
    boundaries: &[usize],
    in_pass: bool,
) -> Vec<usize> {
    // The current pass width: wide while the executor holds the wide
    // scratch.
    let capacity = model.pass_chunk();
    let whole = model.pass_through();
    let ratio = model.config().compress_ratio.max(1) as usize;
    let per_pass = if in_pass { MAX_PASS_CHECKPOINTS } else { 1 };
    let mut splits = Vec::new();
    let mut next = 0;
    let mut pos = start;
    while pos < end {
        let remaining = end - pos;
        let mut n = if remaining <= whole {
            remaining
        } else {
            capacity.min(remaining)
        };
        let over = (pos + n) % ratio;
        if pos + n < end && over != 0 && n > over {
            n -= over;
        }
        let mut last = next;
        while last < boundaries.len() && boundaries[last] <= pos + n {
            last += 1;
        }
        if last - next > per_pass || (!in_pass && last > next) {
            last = last.min(next + per_pass);
            n = boundaries[last - 1] - pos;
        }
        splits.extend_from_slice(&boundaries[next..last]);
        pos += n;
        splits.push(pos);
        next = last;
    }
    splits.sort_unstable();
    splits.dedup();
    splits
}

/// `CheckDeepPrefillCheckpoints`: checkpoints captured inside long prefill
/// passes. Every boundary's payload, the live logits, a sampled
/// continuation and each checkpoint's resumed prompt equal a prompt split at
/// the boundaries and at the same pass ends ([`split_plan`]).
fn check_deep(
    model: &mut Model,
    prompt: &[i32],
    mode: SessionMode,
    warm: usize,
    boundaries: &[usize],
) {
    let what = format!(
        "mode {mode:?} tokens {} warm {warm} boundaries {boundaries:?}",
        prompt.len()
    );
    let mut source = model.create_session(mode, DEEP_CONTEXT).unwrap();
    let mut split = model.create_session(mode, DEEP_CONTEXT).unwrap();
    if warm != 0 {
        model.sync(&mut source, &prompt[..warm]).unwrap();
        model.sync(&mut split, &prompt[..warm]).unwrap();
    }
    let (checkpoints, _) = model
        .sync_through_all(&mut source, prompt, boundaries)
        .unwrap();
    assert_eq!(
        checkpoints.len(),
        boundaries.len(),
        "{what}: deep checkpoints were not all returned"
    );
    let splits = split_plan(model, warm, prompt.len(), boundaries, true);
    // 14,336 where the host could map the wide pass scratch, else 4,224.
    println!("{what}: pass width {}", model.pass_through());
    let mut at = 0;
    for (checkpoint, &boundary) in checkpoints.iter().zip(boundaries) {
        while at < splits.len() && splits[at] <= boundary {
            model.sync(&mut split, &prompt[..splits[at]]).unwrap();
            at += 1;
        }
        assert!(
            checkpoint.to_bytes().unwrap() == model.save_snapshot(&split).unwrap(),
            "{what}: deep checkpoint at {boundary} differs from a pass ending there"
        );
    }
    for &end in &splits[at..] {
        model.sync(&mut split, &prompt[..end]).unwrap();
    }
    assert!(
        bits(source.logits()) == bits(split.logits()),
        "{what}: deep checkpoints changed split-pass logits"
    );
    assert!(
        model.save_snapshot(&source).unwrap() == model.save_snapshot(&split).unwrap(),
        "{what}: deep checkpoints changed the live frontier"
    );
    // A resumed checkpoint continues like the prompt split at it and at the
    // splits before it (a split at an unaligned boundary groups later
    // sparse queries from it, in a pass and across passes alike).
    for (checkpoint, &boundary) in checkpoints.iter().zip(boundaries) {
        let mut restored = model.create_session(mode, DEEP_CONTEXT).unwrap();
        let mut reference = model.create_session(mode, DEEP_CONTEXT).unwrap();
        model.restore(&mut restored, checkpoint).unwrap();
        if warm != 0 {
            model.sync(&mut reference, &prompt[..warm]).unwrap();
        }
        for &end in splits.iter().filter(|&&end| end <= boundary) {
            model.sync(&mut reference, &prompt[..end]).unwrap();
        }
        model.sync(&mut reference, prompt).unwrap();
        model.sync(&mut restored, prompt).unwrap();
        assert!(
            model.save_snapshot(&restored).unwrap() == model.save_snapshot(&reference).unwrap(),
            "{what}: deep checkpoint at {boundary} did not resume exactly"
        );
    }
    let expected = decode(model, &mut split, 16);
    let continued = decode(model, &mut source, 16);
    assert!(
        continued.0 == expected.0
            && continued.1.drafted == expected.1.drafted
            && continued.1.accepted == expected.1.accepted,
        "{what}: deep checkpoint sampled continuation differs"
    );
    println!("deep checkpoints {what}: exact");
}

#[test]
#[ignore = "deep in-pass checkpoints at 32K context (several minutes)"]
fn deep_prefill_checkpoints_equal_split_passes() {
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
        check_deep(
            &mut model,
            &prompt,
            mode,
            0,
            &[2048, 3074, 6146, 7168, 12290],
        );
        // A pass starting off the alignment after a warm prefix.
        check_deep(&mut model, &prompt[..10000], mode, 4095, &[6144, 8190]);
        // Points five rows into the pass (a split there runs a narrow head
        // pass) and four rows apart, closer than the draft depth.
        check_deep(
            &mut model,
            &prompt[..10000],
            mode,
            4095,
            &[4100, 4104, 6144],
        );
        // More boundaries than one pass captures: the pass ends at the
        // fourth and the next one takes the fifth.
        check_deep(
            &mut model,
            &prompt[..8000],
            mode,
            0,
            &[512, 1024, 2048, 3072, 3584],
        );
    }
}
