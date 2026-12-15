//! The session engine against recorded sessions: prompt sync, MTP decode
//! steps (greedy with device verification, and sampled with rejection) and
//! snapshots, one session and batches of several, in the layout of
//! `tests/reference/cpp_session_dump.cpp`: the tokens and
//! tokens per step, the last logits bit for bit, the draft statistics and
//! the snapshot bytes after the prompt and after decoding; DFlash2 sessions
//! (`cpp_session_dump` with `dflash2=DRAFTER`) the same way:
//! cargo test -p gufo-qwen38-flash-next --features gpu --test session
//!
//! `GUFO_FLASH_NEXT_FIXTURES` names the directory with `prompt*.bin` and the
//! tool's output directories.

#![cfg(feature = "gpu")]
#![allow(clippy::unwrap_used)]

mod common;

use std::path::{Path, PathBuf};
use std::sync::{Mutex, PoisonError};

use common::{dflash_path, mtp_path, trunk_path};
use gufo_core::sampling::{SamplerState, SamplingConfig};
use gufo_qwen38_flash_next::engine::{
    DecodeRequest, Model, ModelOptions, SNAPSHOT_PAYLOAD_VERSION, Session,
};
use gufo_qwen38_flash_next::executor::SessionMode;
use gufo_qwen38_flash_next::lookup::{LookupState, NO_STATE};

fn fixtures() -> PathBuf {
    std::env::var_os("GUFO_FLASH_NEXT_FIXTURES").map_or_else(
        || PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../target/flash-next"),
        PathBuf::from,
    )
}

fn read(path: &Path) -> Vec<u8> {
    std::fs::read(path).unwrap_or_else(|e| {
        panic!("{}: {e}; run tests/reference/cpp_session_dump.cpp", path.display())
    })
}

fn words(path: &Path) -> Vec<u32> {
    read(path).as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b)).collect()
}

/// A C++ fixture snapshot, which this engine writes byte for byte: the
/// fixtures of Gufo v0.40.0 have this payload version.
fn cpp_snapshot(path: &Path) -> Vec<u8> {
    let bytes = read(path);
    assert_eq!(
        u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]),
        SNAPSHOT_PAYLOAD_VERSION,
        "{}: fixture payload version (record the fixtures with Gufo v0.40.0)",
        path.display()
    );
    bytes
}

/// Names the first differing byte of two snapshots.
fn same_bytes(what: &str, rust: &[u8], cpp: &[u8]) {
    if rust == cpp {
        return;
    }
    let first = rust.iter().zip(cpp).position(|(a, b)| a != b);
    let count = rust.iter().zip(cpp).filter(|(a, b)| a != b).count();
    panic!("{what}: {} vs {} bytes, {count} differ, first at {first:?}", rust.len(), cpp.len());
}

pub fn load(concurrency: u32) -> Model {
    Model::load(
        &trunk_path(),
        ModelOptions {
            max_context: 4096,
            mtp_model_path: Some(mtp_path()),
            decode_concurrency: concurrency,
            ..gufo_qwen38_flash_next::model_options()
        },
    )
    .unwrap()
}

/// The model with its DFlash2 drafter instead of the MTP file.
fn load_dflash2(concurrency: u32) -> Model {
    Model::load(
        &trunk_path(),
        ModelOptions {
            max_context: 4096,
            dflash_model_path: Some(dflash_path()),
            decode_concurrency: concurrency,
            ..gufo_qwen38_flash_next::model_options()
        },
    )
    .unwrap()
}

pub fn sampler(temperature: f32, seed: i64) -> SamplerState {
    let config = if temperature > 0.0 {
        SamplingConfig { temperature, top_k: 40, seed, ..SamplingConfig::default() }
    } else {
        SamplingConfig::default()
    };
    SamplerState::new(config, &[]).unwrap()
}

/// What a session produced, compared with fixture session `i` of `dir`.
pub struct Outcome<'a> {
    pub tokens: Vec<u32>,
    pub steps: Vec<u32>,
    pub session: &'a mut Session,
}

pub fn compare(model: &Model, dir: &Path, i: usize, out: Outcome<'_>) {
    let name = |what: &str| dir.join(format!("{what}_{i}.bin"));
    let label = format!("{} session {i}", dir.display());
    assert_eq!(out.tokens, words(&name("tokens")), "{label}: tokens");
    assert_eq!(out.steps, words(&name("steps")), "{label}: tokens per step");
    let logits: Vec<u32> = out.session.logits().iter().map(|v| v.to_bits()).collect();
    assert!(logits == words(&name("logits")), "{label}: last logits differ");
    let stats = out.session.statistics();
    let expected: Vec<u64> =
        read(&name("stats")).as_chunks::<8>().0.iter().map(|b| u64::from_le_bytes(*b)).collect();
    assert_eq!(
        vec![stats.cycles, stats.drafted, stats.accepted],
        expected,
        "{label}: cycles, drafted, accepted"
    );
    // After decoding the prompt-lookup state holds the request boundary,
    // which a later step bounds matches by, and where the source of the
    // last copy continues when at least half of it was accepted (`Observe`;
    // none before a copy or after a mostly rejected one). Both lie within
    // the history; their values are the C++ snapshot's, compared below.
    let history = out.session.tokens().len();
    let rust = model.save_snapshot(out.session).unwrap();
    let cpp = cpp_snapshot(&name("snapshot"));
    let lookup = LookupState::read(&rust[120..128]);
    assert!(
        lookup.request_start != NO_STATE && lookup.valid(history),
        "{label}: prompt-lookup state after decoding"
    );
    same_bytes(&format!("{label}: snapshot"), &rust, &cpp);
}

/// Decodes `session` on until it has emitted at least `n` tokens.
fn decode_at_least(
    model: &mut Model,
    session: &mut Session,
    sampler: &mut SamplerState,
    n: usize,
) -> Vec<u32> {
    let mut tokens = Vec::new();
    while tokens.len() < n {
        let result = model.decode_step(session, 8, sampler, false, 1).unwrap();
        assert!(!result.tokens.is_empty(), "a decode step emitted no token");
        tokens.extend(result.tokens.iter().map(|&t| t as u32));
    }
    tokens
}

fn run_single(
    model: &mut Model,
    name: &str,
    prompt: &str,
    steps: usize,
    temperature: f32,
    seed: i64,
    dflash2: bool,
) {
    let dir = fixtures().join(name);
    let prompt: Vec<i32> = words(&fixtures().join(prompt)).into_iter().map(|t| t as i32).collect();
    let mut session = model.create_session(SessionMode::Speculative, 4096).unwrap();
    model.sync(&mut session, &prompt).unwrap();
    let rust = model.save_snapshot(&mut session).unwrap();
    same_bytes(
        &format!("{name}: snapshot after the prompt"),
        &rust,
        &cpp_snapshot(&dir.join("sync_0.bin")),
    );
    let mut sampler = sampler(temperature, seed);
    let (mut tokens, mut counts) = (Vec::new(), Vec::new());
    for _ in 0..steps {
        let result = model.decode_step(&mut session, 8, &mut sampler, false, 1).unwrap();
        counts.push(result.tokens.len() as u32);
        tokens.extend(result.tokens.iter().map(|&t| t as u32));
    }
    compare(model, &dir, 0, Outcome { tokens, steps: counts, session: &mut session });
    // The final snapshot restores into a fresh session, which decodes on as
    // the original does.
    let snapshot = model.save_snapshot(&mut session).unwrap();
    let mut restored = model.create_session(SessionMode::Speculative, 4096).unwrap();
    model.restore_snapshot(&mut restored, &snapshot).unwrap();
    same_bytes(
        &format!("{name}: restored snapshot"),
        &model.save_snapshot(&mut restored).unwrap(),
        &snapshot,
    );
    if !dflash2 {
        // MTP: step for step.
        let mut a = sampler.clone();
        let first = model.decode_step(&mut session, 8, &mut a, false, 1).unwrap();
        let second = model.decode_step(&mut restored, 8, &mut sampler, false, 1).unwrap();
        assert_eq!(first, second, "{name}: decode after restore");
        return;
    }
    // A DFlash2 session's width policy (its acceptance calibrations and
    // long-run rates, d2_cal_, d2_cal_sampled_, d2_rate_ and
    // d2_rate_sampled_ in Gufo v0.41.0's engine.hpp, observed after every
    // cycle) belongs to the session, not to its snapshot: the restored
    // session starts from the priors and may verify other widths than the
    // original, in Gufo too. Greedy tokens do not depend on the widths, so
    // both sessions continue with the same tokens, in steps that may split
    // them differently. Sampled widths also decide the rejection draws and
    // with them the tokens, so a sampled restore is checked by the restored
    // snapshot's bytes above only.
    if temperature > 0.0 {
        return;
    }
    let original = decode_at_least(model, &mut session, &mut sampler.clone(), 16);
    let continued = decode_at_least(model, &mut restored, &mut sampler, 16);
    let n = original.len().min(continued.len());
    assert_eq!(original[..n], continued[..n], "{name}: greedy tokens after restore");
}

/// `k` sessions on the first `len - 7 i` prompt tokens decoded together for
/// `steps` rounds, as the tool does. Sampled batches follow each session's
/// own length policy and replay exactly; greedy batches choose their width
/// from measured cycle times, which changes the rounds but not the tokens.
fn run_batch(model: &mut Model, name: &str, k: usize, steps: usize, temperature: f32, seed: i64) {
    let dir = fixtures().join(name);
    let prompt: Vec<i32> =
        words(&fixtures().join("prompt50.bin")).into_iter().map(|t| t as i32).collect();
    let mut sessions = Vec::new();
    let mut samplers = Vec::new();
    for i in 0..k {
        let mut session = model.create_session(SessionMode::Speculative, 4096).unwrap();
        model.sync(&mut session, &prompt[..prompt.len() - 7 * i]).unwrap();
        let rust = model.save_snapshot(&mut session).unwrap();
        same_bytes(
            &format!("{name} session {i}: snapshot after the prompt"),
            &rust,
            &cpp_snapshot(&dir.join(format!("sync_{i}.bin"))),
        );
        sessions.push(session);
        samplers.push(sampler(temperature, seed + i as i64));
    }
    let mut tokens = vec![Vec::new(); k];
    let mut counts = vec![Vec::new(); k];
    for _ in 0..steps {
        let mut requests: Vec<DecodeRequest<'_>> = sessions
            .iter_mut()
            .zip(samplers.iter_mut())
            .map(|(session, sampler)| DecodeRequest {
                session,
                max_tokens: 8,
                sampler,
                stop_at_eos: false,
            })
            .collect();
        let results = model.decode_batch(&mut requests);
        for (i, result) in results.into_iter().enumerate() {
            let result = result.unwrap();
            counts[i].push(result.tokens.len() as u32);
            tokens[i].extend(result.tokens.iter().map(|&t| t as u32));
        }
    }
    for i in 0..k {
        if temperature > 0.0 {
            compare(
                model,
                &dir,
                i,
                Outcome {
                    tokens: tokens[i].clone(),
                    steps: counts[i].clone(),
                    session: &mut sessions[i],
                },
            );
        } else {
            let path = dir.join(format!("tokens_{i}.bin"));
            let expected = words(&path);
            let n = expected.len().min(tokens[i].len());
            assert_eq!(tokens[i][..n], expected[..n], "{name} session {i}: tokens");
        }
    }
}

/// One model on the device at a time.
static SERIAL: Mutex<()> = Mutex::new(());

#[test]
fn sessions_match_the_cpp_engine() {
    let _serial = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
    if !trunk_path().exists() || !mtp_path().exists() {
        panic!("the Flash-Next artifacts are missing");
    }
    {
        let mut model = load(1);
        // Sparse attention in the trunk and the draft block, greedy drafts
        // verified on the device.
        run_single(&mut model, "cpp-session-greedy2600", "prompt2600.bin", 24, 0.0, 0, false);
        run_single(&mut model, "cpp-session-sampled50", "prompt50.bin", 24, 0.8, 42, false);
    }
    // The policy's cost model takes the configured concurrency: one model
    // per batch size, one at a time.
    {
        let mut model = load(4);
        run_batch(&mut model, "cpp-batch-sampled50", 4, 16, 0.8, 7);
    }
    let mut model = load(3);
    run_batch(&mut model, "cpp-batch-greedy50", 3, 16, 0.0, 0);
    check_logprobs(&mut model);
}

/// Observed log probabilities change neither the selected tokens, the RNG
/// nor the speculative acceptance, cover every accepted token, and match a
/// teacher-forced autoregressive session's raw target logits
/// (`CheckLogprobs`).
fn check_logprobs(model: &mut Model) {
    let prompt = model.tokenize("Continue this list: red blue green red blue green red blue green");
    let history: Vec<u32> = prompt.iter().map(|&t| t as u32).collect();
    for mtp in [false, true] {
        for temperature in [0.0f32, 0.7] {
            let mode = if mtp { SessionMode::Speculative } else { SessionMode::Autoregressive };
            let mut observed = model.create_session(mode, 256).unwrap();
            let mut plain = model.create_session(mode, 256).unwrap();
            let mut reference = model.create_session(SessionMode::Autoregressive, 256).unwrap();
            model.sync(&mut observed, &prompt).unwrap();
            model.sync(&mut plain, &prompt).unwrap();
            model.sync(&mut reference, &prompt).unwrap();
            let mut config =
                SamplingConfig { temperature, top_k: 20, seed: 73, ..SamplingConfig::default() };
            let mut a = SamplerState::new(config.clone(), &history).unwrap();
            config.logprobs = Some(5);
            let mut b = SamplerState::new(config, &history).unwrap();
            let mut generated = 0;
            while generated < 32 {
                let budget = (if mtp { 8 } else { 1 }).min(32 - generated);
                let expected = model.decode_step(&mut plain, budget, &mut a, false, 1).unwrap();
                let actual = model.decode_step(&mut observed, budget, &mut b, false, 1).unwrap();
                assert!(
                    expected.tokens == actual.tokens && a.rng_state() == b.rng_state(),
                    "logprobs changed selected tokens or RNG"
                );
                assert_eq!(
                    actual.logprobs.len(),
                    actual.tokens.len(),
                    "missing accepted-token probabilities"
                );
                for (i, &token) in actual.tokens.iter().enumerate() {
                    let logits = reference.logits();
                    let maximum =
                        logits.iter().fold(f64::NEG_INFINITY, |m, &v| m.max(f64::from(v)));
                    let sum: f64 = logits.iter().map(|&v| (f64::from(v) - maximum).exp()).sum();
                    let check = |entry: &gufo_core::sampling::TokenLogprob| {
                        let expected =
                            (f64::from(logits[entry.token as usize]) - maximum) - sum.ln();
                        assert!(
                            (entry.logprob - expected).abs() < 1e-5,
                            "reported probability disagrees with teacher-forced target logits"
                        );
                    };
                    let values = &actual.logprobs[i];
                    assert_eq!(
                        values.selected.token, token as u32,
                        "probability token order differs"
                    );
                    check(&values.selected);
                    values.top.iter().for_each(check);
                    model.evaluate(&mut reference, token).unwrap();
                }
                generated += actual.tokens.len();
            }
            let (x, y) = (observed.statistics(), plain.statistics());
            assert!(
                x.drafted == y.drafted && x.accepted == y.accepted,
                "observation changed speculative acceptance"
            );
            if mtp {
                assert!(x.drafted > 0, "logprob fixture must execute drafts");
            }
        }
    }
}

/// DFlash2 sessions against the C++ engine's, as the MTP ones: a session
/// greedy over the 2,600-token prompt (a context longer than the drafter's
/// window) and one sampled, then sampled sessions sharing one drafter pass
/// (Gufo #1775) and greedy ones decoding together. A restored session
/// starts its width policy afresh, so only the greedy one is decoded on.
#[test]
fn dflash2_sessions_match_the_cpp_engine() {
    let _serial = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
    if !trunk_path().exists() || !dflash_path().exists() {
        panic!("the Flash-Next artifacts or its DFlash2 drafter are missing");
    }
    {
        let mut model = load_dflash2(1);
        run_single(&mut model, "cpp-dflash2-greedy2600", "prompt2600.bin", 24, 0.0, 0, true);
        run_single(&mut model, "cpp-dflash2-sampled50", "prompt50.bin", 24, 0.8, 42, true);
    }
    {
        let mut model = load_dflash2(4);
        run_batch(&mut model, "cpp-dflash2-batch-sampled50", 4, 16, 0.8, 7);
    }
    let mut model = load_dflash2(3);
    run_batch(&mut model, "cpp-dflash2-batch-greedy50", 3, 16, 0.0, 0);
}
