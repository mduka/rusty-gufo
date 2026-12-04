//! The Rust prefill and greedy generation against the C++ engine, per
//! checkpoint: cargo test --profile gpu-test -p gufo-qwen35 --features gpu
//! --test prefill
//!
//! Needs each checkpoint's GGUF at its pinned revision in the Hugging Face
//! cache (the Qwen3.8 27B UD-Q4_K_XL also from `GUFO_QWEN27B_MODEL`) and
//! fails without it. The Qwen3.5 2B, 4B and 9B are ignored: the 0.8B (8/2
//! heads, tied LM head, Q8_0, BF16 and IQ4_XS) and the 27B (24/4 heads, the
//! K-quants) cover their formats, and `gufo-qwen-kernels`' attention test
//! checks the 16/4 heads' kernel against FP64; `-- --ignored` runs them, with
//! the 16/4 heads end to end. The fixtures come from `tests/reference/cpp_decode_dump.cpp
//! prefill|generate` (`tests/reference/record_prefill.py` writes one) on
//! synthetic chat prompts of 19 to 5089 tokens: the Q8_1
//! WMMA prefill (FP16 from 1024 rows on the 27B), two chunks (4096 + 993
//! rows) with the second one attending to the first, and per checkpoint the
//! head shapes (24/4, 16/4 and 8/2 heads of 256) and projection formats it
//! carries (Q8_0, the K-quants and IQ formats, BF16, tied LM heads).
//!
//! The Qwen3.8 27B matches bit for bit: every logit of every step. The dense
//! Qwen3.5 checkpoints run their prefill attention on WMMA (FP16 queries and
//! probabilities) where C++ runs its baseline attention, so their logits
//! differ in the last bits; they match the C++ tokens: every step's argmax and
//! every generated token, apart from the near ties in [`KNOWN_DIVERGENCES`].
//! The fixtures hold logit digests, not values, so no closeness of the logits
//! is checked. With `--nocapture` the test prints, per case, the smallest
//! margin between the two best logits over its steps.

#![cfg(feature = "gpu")]
#![allow(clippy::unwrap_used)]

use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use gufo_hip::F16;
use gufo_qwen35::engine::PromptError;
use gufo_qwen35::{Engine, Model, Session};
use serde_json::Value;

/// One model on the device at a time.
static SERIAL: Mutex<()> = Mutex::new(());

/// What of the C++ fixture a checkpoint reproduces.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Agreement {
    /// Every logit bit: the Qwen3.8 27B runs the kernels of C++.
    Bits,
    /// The greedy tokens: the dense Qwen3.5 prefill attention runs on WMMA.
    Tokens,
}

/// A checkpoint and its fixture: Hugging Face repository, revision, file.
struct Checkpoint {
    fixture: &'static str,
    repository: &'static str,
    revision: &'static str,
    file: &'static str,
    agreement: Agreement,
}

const QWEN38_27B_Q4_K_XL: Checkpoint = Checkpoint {
    fixture: include_str!("fixtures/qwen3.8-27b-prefill.json"),
    repository: "unsloth/Qwen3.8-27B-GGUF",
    revision: "ce331efc48d5722b4b8041f72793e530eae18d9b",
    file: "Qwen3.8-27B-UD-Q4_K_XL.gguf",
    agreement: Agreement::Bits,
};

fn model(checkpoint: &Checkpoint) -> PathBuf {
    if checkpoint.file == QWEN38_27B_Q4_K_XL.file
        && let Some(path) = std::env::var_os("GUFO_QWEN27B_MODEL")
    {
        return PathBuf::from(path);
    }
    PathBuf::from(std::env::var_os("HOME").unwrap())
        .join(".cache/huggingface/hub")
        .join(format!(
            "models--{}",
            checkpoint.repository.replace('/', "--")
        ))
        .join("snapshots")
        .join(checkpoint.revision)
        .join(checkpoint.file)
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

/// The fixture's chat prompt around `body` synthetic tokens.
fn prompt(fixture: &Value, body: usize) -> Vec<u32> {
    let body = (0..body as u32).map(|i| 1000 + (i * 7919 + 13) % 50_000);
    u32s(&fixture["head"])
        .into_iter()
        .chain(body)
        .chain(u32s(&fixture["tail"]))
        .collect()
}

/// Steps where a Qwen3.5 checkpoint's greedy token differs from C++'s: near
/// ties of the two best logits, which the rounding of the WMMA prefill
/// attention tips. (file, prompt length, step, Rust token, C++ token); the
/// C++ token must be the runner-up within [`NEAR_TIE`], and the test goes on
/// with it, so every later step must match again.
const KNOWN_DIVERGENCES: [(&str, usize, usize, u32, u32); 1] = [
    // "I" instead of "It", 0.085 above it.
    ("Qwen3.5-2B-Q4_K_M.gguf", 353, 0, 40, 2064),
];

/// The largest logit gap a known divergence may have.
const NEAR_TIE: f32 = 0.1;

/// The two best logits: (best token, margin to the second).
fn top_two(logits: &[f32]) -> (u32, f32) {
    let (mut best, mut first, mut second) = (0usize, f32::NEG_INFINITY, f32::NEG_INFINITY);
    for (i, &v) in logits.iter().enumerate() {
        if v > first {
            (second, first, best) = (first, v, i);
        } else if v > second {
            second = v;
        }
    }
    (best as u32, first - second)
}

fn prefill_and_generation_match(checkpoint: &Checkpoint) {
    let _serial = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let fixture: Value = serde_json::from_str(checkpoint.fixture).unwrap();
    let max_context = u32::try_from(fixture["max_context"].as_u64().unwrap()).unwrap();
    let mut engine = Engine::load(&model(checkpoint), max_context).unwrap();
    let bits = checkpoint.agreement == Agreement::Bits;
    // Token disagreements of a token-level checkpoint, reported together.
    let mut diverged = Vec::new();
    for case in fixture["prefill"].as_array().unwrap() {
        let prompt = prompt(&fixture, case["body"].as_u64().unwrap() as usize);
        let len = prompt.len();
        assert_eq!(len as u64, case["prompt_len"].as_u64().unwrap());
        let ids = u32s(&case["ids"]);
        let digests = case["logits_fnv1a64"].as_array().unwrap();
        engine.reset().unwrap();
        let mut next = engine.forward_prompt(&prompt, 0, true).unwrap();
        let mut smallest_margin = f32::INFINITY;
        for (step, pos) in (0..ids.len()).zip(len as u32..) {
            let token = next.unwrap();
            let logits = engine.logits().unwrap();
            if bits {
                assert_eq!(token, ids[step], "prompt of {len}: token of step {step}");
                assert_eq!(
                    fnv1a64(&logits),
                    digests[step].as_str().unwrap(),
                    "prompt of {len}: logits of step {step}"
                );
            } else {
                let (best, margin) = top_two(&logits);
                assert_eq!(
                    best, token,
                    "prompt of {len}: the greedy token is the argmax"
                );
                smallest_margin = smallest_margin.min(margin);
                if token != ids[step] {
                    let cpp = ids[step];
                    let behind = logits[token as usize] - logits[cpp as usize];
                    let known =
                        KNOWN_DIVERGENCES.contains(&(checkpoint.file, len, step, token, cpp));
                    eprintln!(
                        "{}: prompt of {len}, step {step}: {token} instead of C++'s {cpp}, \
                         {behind} above it (top-2 margin {margin}){}",
                        checkpoint.file,
                        if known { ", known near tie" } else { "" }
                    );
                    if !known || behind != margin || behind > NEAR_TIE {
                        diverged.push(format!(
                            "prompt of {len}, step {step}: {token} instead of C++'s {cpp}, \
                             {behind} above it (top-2 margin {margin})"
                        ));
                    }
                    // Go on with C++'s token: the later steps must match.
                    next = engine.forward_token(cpp, pos, true).unwrap();
                    continue;
                }
            }
            next = engine.forward_token(token, pos, true).unwrap();
        }
        if !bits {
            eprintln!(
                "{}: prompt of {len}: {} steps, smallest top-2 margin {smallest_margin}",
                checkpoint.file,
                ids.len()
            );
        }
    }
    for case in fixture["generate"].as_array().unwrap() {
        let prompt = prompt(&fixture, case["body"].as_u64().unwrap() as usize);
        let max_new = case["max_new_tokens"].as_u64().unwrap() as usize;
        let mut streamed = Vec::new();
        let generated = engine
            .generate(&prompt, max_new, |token| {
                streamed.push(token);
                true
            })
            .unwrap();
        let expected = u32s(&case["ids"]);
        if bits {
            assert_eq!(generated, expected, "generation after {}", prompt.len());
        } else if generated != expected {
            let step = generated
                .iter()
                .zip(&expected)
                .position(|(a, b)| a != b)
                .unwrap_or(generated.len().min(expected.len()));
            diverged.push(format!(
                "generation after {}: differs from step {step}: {generated:?} against \
                 C++'s {expected:?}",
                prompt.len()
            ));
        } else {
            eprintln!(
                "{}: generation after {}: {} tokens as C++",
                checkpoint.file,
                prompt.len(),
                generated.len()
            );
        }
        assert_eq!(streamed, generated);
    }
    assert!(
        diverged.is_empty(),
        "{}: tokens differ from C++:\n{}",
        checkpoint.file,
        diverged.join("\n")
    );
    assert_eq!(engine.graph_mismatches(), 0);
}

macro_rules! checkpoints {
    ($($(#[$attribute:meta])* $test:ident: $fixture:literal, $repository:literal,
       $revision:literal, $file:literal, $agreement:ident;)*) => {
        $(
            #[test]
            $(#[$attribute])*
            fn $test() {
                prefill_and_generation_match(&Checkpoint {
                    fixture: include_str!(concat!("fixtures/", $fixture)),
                    repository: $repository,
                    revision: $revision,
                    file: $file,
                    agreement: Agreement::$agreement,
                });
            }
        )*
    };
}

#[test]
fn qwen38_27b_q4_k_xl() {
    prefill_and_generation_match(&QWEN38_27B_Q4_K_XL);
}

checkpoints! {
    qwen38_27b_q8_k_xl: "qwen3.8-27b-q8_k_xl-prefill.json", "unsloth/Qwen3.8-27B-GGUF",
        "4ca720788d1e01f1bff70c033e0d0028fd02e502", "Qwen3.8-27B-UD-Q8_K_XL.gguf", Bits;
    qwen35_0_8b_q8_0: "qwen3.5-0.8b-q8_0-prefill.json", "unsloth/Qwen3.5-0.8B-GGUF",
        "6ab461498e2023f6e3c1baea90a8f0fe38ab64d0", "Qwen3.5-0.8B-Q8_0.gguf", Tokens;
    qwen35_0_8b_bf16: "qwen3.5-0.8b-bf16-prefill.json", "unsloth/Qwen3.5-0.8B-GGUF",
        "6ab461498e2023f6e3c1baea90a8f0fe38ab64d0", "Qwen3.5-0.8B-BF16.gguf", Tokens;
    qwen35_0_8b_iq4_xs: "qwen3.5-0.8b-iq4_xs-prefill.json", "unsloth/Qwen3.5-0.8B-GGUF",
        "6ab461498e2023f6e3c1baea90a8f0fe38ab64d0", "Qwen3.5-0.8B-IQ4_XS.gguf", Tokens;
    #[ignore = "optional Qwen3.5 checkpoint, run with --ignored"]
    qwen35_2b_q4_k_m: "qwen3.5-2b-q4_k_m-prefill.json", "unsloth/Qwen3.5-2B-GGUF",
        "f6d5376be1edb4d416d56da11e5397a961aca8ae", "Qwen3.5-2B-Q4_K_M.gguf", Tokens;
    #[ignore = "optional Qwen3.5 checkpoint, run with --ignored"]
    qwen35_4b_q4_k_m: "qwen3.5-4b-q4_k_m-prefill.json", "unsloth/Qwen3.5-4B-GGUF",
        "e87f176479d0855a907a41277aca2f8ee7a09523", "Qwen3.5-4B-Q4_K_M.gguf", Tokens;
    #[ignore = "optional Qwen3.5 checkpoint, run with --ignored"]
    qwen35_9b_q4_k_m: "qwen3.5-9b-q4_k_m-prefill.json", "unsloth/Qwen3.5-9B-GGUF",
        "3885219b6810b007914f3a7950a8d1b469d598a5", "Qwen3.5-9B-Q4_K_M.gguf", Tokens;
}

/// A cancellation check that never fires leaves the prefill launches alone
/// (logits bit for bit); one that fires inside the layer stack stops the
/// prefill there, and the reset session prefills exactly again.
#[test]
fn prefill_cancellation_stops_between_layers() {
    let _serial = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let fixture: Value = serde_json::from_str(QWEN38_27B_Q4_K_XL.fixture).unwrap();
    let max_context = u32::try_from(fixture["max_context"].as_u64().unwrap()).unwrap();
    let mut model = Model::load(&model(&QWEN38_27B_Q4_K_XL), max_context).unwrap();
    // One chunk of the Q8_1 WMMA prefill.
    let prompt = prompt(&fixture, 2000);
    let mut plain = model.new_session().unwrap();
    let expected = model.forward_prompt(&mut plain, &prompt, 0, true).unwrap();
    let expected_logits = fnv1a64(&model.logits(&plain).unwrap());

    let mut checked = model.new_session().unwrap();
    let asks = Arc::new(AtomicUsize::new(0));
    let counter = asks.clone();
    checked.set_cancellation_check(Some(Arc::new(move || {
        counter.fetch_add(1, Ordering::SeqCst);
        false
    })));
    assert_eq!(
        model
            .forward_prompt(&mut checked, &prompt, 0, true)
            .unwrap(),
        expected
    );
    assert_eq!(fnv1a64(&model.logits(&checked).unwrap()), expected_logits);
    let layers = model.config().num_layers as usize;
    assert!(
        asks.load(Ordering::SeqCst) >= layers,
        "every layer asks the check"
    );

    let asks = Arc::new(AtomicUsize::new(0));
    let counter = asks.clone();
    checked.set_cancellation_check(Some(Arc::new(move || {
        counter.fetch_add(1, Ordering::SeqCst) >= layers / 3
    })));
    model.reset(&mut checked).unwrap();
    assert_eq!(
        model.forward_prompt(&mut checked, &prompt, 0, true),
        Err("Qwen prefill cancelled".to_string())
    );
    assert!(
        asks.load(Ordering::SeqCst) < layers,
        "the prefill stopped inside the layer stack"
    );
    checked.set_cancellation_check(None);
    model.reset(&mut checked).unwrap();
    assert_eq!(
        model
            .forward_prompt(&mut checked, &prompt, 0, true)
            .unwrap(),
        expected
    );
    assert_eq!(fnv1a64(&model.logits(&checked).unwrap()), expected_logits);
}

/// Every byte of a session's first `valid` positions: K and V rows, conv
/// windows and DeltaNet states.
fn state_bytes(model: &Model, st: &Session, valid: u32) -> (Vec<u16>, Vec<u32>, Vec<u32>) {
    let snapshot = model.save_snapshot(st, valid).unwrap();
    let s = model.stream();
    let mut kv = vec![F16(0); snapshot.kv().len()];
    s.download(snapshot.kv().view(), &mut kv).unwrap();
    let mut conv = vec![0f32; snapshot.conv().len()];
    s.download(snapshot.conv().view(), &mut conv).unwrap();
    let mut deltanet = vec![0f32; snapshot.deltanet().len()];
    s.download(snapshot.deltanet().view(), &mut deltanet)
        .unwrap();
    (
        kv.iter().map(|v| v.0).collect(),
        conv.iter().map(|v| v.to_bits()).collect(),
        deltanet.iter().map(|v| v.to_bits()).collect(),
    )
}

fn logit_bits(model: &Model, st: &Session) -> Vec<u32> {
    model
        .logits(st)
        .unwrap()
        .iter()
        .map(|v| v.to_bits())
        .collect()
}

/// A prefill step pinned at its start (`ContinuationAdapter::BeginPrefill`)
/// reads the pinned recurrent buffer and writes the other one. Against the
/// same step in place it gives the same token, logits and state bytes,
/// from position 0 and behind 37 rows, for 129 rows (the C++ adapter test's
/// step) and for 2,000 (on the 27B the FP16 half prefill, which every
/// serving step's first chunk runs and the C++ test does not reach); a
/// decode step after it matches too. A cancellation at the step's entry or
/// inside its layer stack ends it with [`PromptError::Cancelled`], and the
/// rollback returns the state before it byte for byte
/// (`CheckPrefillCancellation`).
fn pinned_prefill_matches_in_place(path: &std::path::Path) {
    let mut model = Model::load(path, 4096).unwrap();
    let tokens: Vec<u32> = (0..2048u32)
        .map(|i| 1000 + (i * 7919 + 13) % 50_000)
        .collect();
    let mut pinned = model.new_session().unwrap();
    let mut plain = model.new_session().unwrap();
    for prefix in [0usize, 37] {
        for rows in [129usize, 2000] {
            let case = format!("prefix {prefix}, {rows} rows");
            for st in [&mut pinned, &mut plain] {
                model.reset(st).unwrap();
                if prefix > 0 {
                    model
                        .forward_prompt(st, &tokens[..prefix], 0, true)
                        .unwrap();
                }
            }
            let start = prefix as u32;
            let chunk = &tokens[prefix..prefix + rows];
            let before = state_bytes(&model, &pinned, start);
            for stop in [1usize, 4, 12] {
                let polls = Arc::new(AtomicUsize::new(0));
                let counter = polls.clone();
                pinned.set_cancellation_check(Some(Arc::new(move || {
                    counter.fetch_add(1, Ordering::SeqCst) + 1 >= stop
                })));
                model.pin_prefill(&mut pinned, start).unwrap();
                let outcome = model
                    .begin_prompt(&mut pinned, chunk, start, true, 1)
                    .and_then(|mut pass| model.run_prompt(&mut pinned, &mut pass));
                assert_eq!(
                    outcome.err(),
                    Some(PromptError::Cancelled),
                    "{case}: stop {stop}"
                );
                assert!(polls.load(Ordering::SeqCst) >= stop);
                assert_eq!(model.rollback_prefill(&mut pinned).unwrap(), start);
                pinned.set_cancellation_check(None);
                assert!(
                    state_bytes(&model, &pinned, start) == before,
                    "{case}: the rollback after {stop} polls changed the state"
                );
            }
            model.pin_prefill(&mut pinned, start).unwrap();
            let token = model
                .forward_prompt(&mut pinned, chunk, start, true)
                .unwrap();
            model.unpin_prefill(&mut pinned);
            let expected = model
                .forward_prompt(&mut plain, chunk, start, true)
                .unwrap();
            assert_eq!(token, expected, "{case}: token");
            assert!(
                logit_bits(&model, &pinned) == logit_bits(&model, &plain),
                "{case}: the pinned step changed the logits"
            );
            let end = (prefix + rows) as u32;
            assert!(
                state_bytes(&model, &pinned, end) == state_bytes(&model, &plain, end),
                "{case}: the pinned step changed the state"
            );
            let next = tokens[prefix + rows];
            let decoded = model.forward_token(&mut pinned, next, end, true).unwrap();
            let expected = model.forward_token(&mut plain, next, end, true).unwrap();
            assert_eq!(decoded, expected, "{case}: decoded token");
            assert!(
                logit_bits(&model, &pinned) == logit_bits(&model, &plain),
                "{case}: the decode after the pinned step changed the logits"
            );
            println!("{case},PASS");
        }
    }
    assert_eq!(
        model.rollback_prefill(&mut pinned).err().as_deref(),
        Some("Qwen prefill has no rollback frontier")
    );
    assert_eq!(pinned.graph_mismatches() + plain.graph_mismatches(), 0);
}

#[test]
fn pinned_prefill_matches_in_place_and_rolls_back() {
    let _serial = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    pinned_prefill_matches_in_place(&model(&QWEN38_27B_Q4_K_XL));
}

#[test]
fn dense_pinned_prefill_matches_in_place_and_rolls_back() {
    let _serial = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    pinned_prefill_matches_in_place(&PathBuf::from(std::env::var_os("HOME").unwrap()).join(
        ".cache/huggingface/hub/models--unsloth--Qwen3.5-0.8B-GGUF/snapshots/\
             6ab461498e2023f6e3c1baea90a8f0fe38ab64d0/Qwen3.5-0.8B-Q8_0.gguf",
    ));
}

/// The final prefill layer computes its attention outputs and FFN only for
/// the 256-row FP16 tile holding the last token unless that layer is
/// captured; every cache row is still written. Capturing the last layer
/// needs all its rows, so it runs the complete computation as an independent
/// control: the full-vocabulary logits and the continued cache state match
/// it bit for bit, with no capture and with the DFlash2 taps, for a chunk at
/// depth 0 and a ragged tail behind 8K cached tokens (upstream
/// `target_test.cpp`).
#[test]
fn final_output_tile_matches_full_layer_capture() {
    let _serial = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let cases = [(0usize, 2048usize), (8192, 1025)];
    let total = 8192 + 1025 + 1;
    let tokens: Vec<u32> = (0..total as u32)
        .map(|i| 1000 + (i * 7919 + 13) % 50_000)
        .collect();
    let mut engine = Engine::load(&model(&QWEN38_27B_Q4_K_XL), total as u32 + 64).unwrap();
    let hidden = engine.config().hidden_size as usize;
    let last_layer = engine.config().num_layers - 1;
    let bits = |logits: Vec<f32>| logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    for (depth, length) in cases {
        let end = depth + length;
        for taps in [&[][..], &[1, 16, 31, 46, 61][..]] {
            let capture = |engine: &mut Engine| {
                engine.set_hidden_capture(!taps.is_empty(), taps).unwrap();
            };
            engine.reset().unwrap();
            capture(&mut engine);
            let prefix = if depth > 0 {
                engine.forward_prompt(&tokens[..depth], 0, false).unwrap();
                Some(engine.save_snapshot(depth as u32).unwrap())
            } else {
                None
            };
            let restore_prefix = |engine: &mut Engine| match &prefix {
                Some(prefix) => engine.restore_snapshot(prefix).unwrap(),
                None => engine.reset().unwrap(),
            };
            let chunk = &tokens[depth..end];
            let next = engine.forward_prompt(chunk, depth as u32, true).unwrap();
            let expected = bits(engine.logits().unwrap());
            let cropped = engine.save_snapshot(end as u32).unwrap();

            restore_prefix(&mut engine);
            engine.set_hidden_capture(true, &[last_layer]).unwrap();
            let full_next = engine.forward_prompt(chunk, depth as u32, true).unwrap();
            assert_eq!(full_next, next, "depth {depth}: prefill token");
            assert!(
                bits(engine.logits().unwrap()) == expected,
                "depth {depth}, taps {taps:?}: the final output tile changed the logits"
            );
            assert_eq!(
                engine.prompt_hidden().unwrap().len(),
                length * hidden,
                "a last-layer capture keeps every prompt row"
            );
            capture(&mut engine);
            engine.forward_token(tokens[end], end as u32, true).unwrap();
            let full_continuation = bits(engine.logits().unwrap());
            engine.restore_snapshot(&cropped).unwrap();
            engine.forward_token(tokens[end], end as u32, true).unwrap();
            assert!(
                bits(engine.logits().unwrap()) == full_continuation,
                "depth {depth}, taps {taps:?}: the final output tile changed the cache state"
            );
        }
    }
    assert_eq!(engine.graph_mismatches(), 0);
}
