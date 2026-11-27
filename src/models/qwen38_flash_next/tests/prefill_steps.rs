//! Capacity-limited prefill steps of the serving runner end on the selection
//! block (`CheckUnalignedContinuationPasses` of
//! `tests/models/qwen38_flash_next/session_test.cpp`, Gufo #1015/#1016): a
//! continuation of a decoded frontier off the block, longer than one prefill
//! pass, ends every step but the last on a multiple of the compress ratio,
//! and syncs ending there continue the prompt exactly as one sync from that
//! frontier does. The C++ check shares one model between the runner and the
//! engine sessions; here the runner and the engine load one after another:
//! cargo test --profile gpu-test -p gufo-qwen38-flash-next --features gpu --test prefill_steps

#![cfg(feature = "gpu")]
#![allow(clippy::unwrap_used)]

mod common;

use common::{CONTEXT, state, trunk_path};
use gufo_core::sampling::{SamplerState, SamplingConfig};
use gufo_core::text::TextModelRunner;
use gufo_qwen38_flash_next::engine::{Model, ModelOptions};
use gufo_qwen38_flash_next::executor::SessionMode;
use gufo_qwen38_flash_next::runner::{FlashNextRunner, RunnerOptions};

/// One continuation: the head, the decoded frontier and the step ends.
struct Case {
    head: Vec<i32>,
    prompt: Vec<i32>,
    frontier: usize,
    ends: Vec<usize>,
}

#[test]
fn unaligned_continuation_steps_end_on_the_selection_block() {
    let runner = FlashNextRunner::load(&RunnerOptions {
        model_path: trunk_path(),
        max_context: CONTEXT,
        persistence: false,
        mtp: None,
        sessions: 1,
        vision_model_path: None,
        enable_yarn: false,
    })
    .unwrap();
    let ratio = runner.descriptor().capabilities.prefill_alignment;
    assert!(ratio > 1, "Flash-Next declares its selection block");
    let pattern: Vec<i32> = runner
        .tokenize(
            "Virtual memory maps pages to physical storage. \
             A train travels sixty kilometers per hour. ",
        )
        .unwrap()
        .into_iter()
        .map(|t| t as i32)
        .collect();
    assert!(pattern.len() > 5, "short continuation fixture");
    let mut cases = Vec::new();
    let mut unaligned = 0;
    for generate in 1..=3 {
        let mut prompt = pattern[..5].to_vec();
        prompt[0] += generate;
        let head = prompt.clone();
        let mut state = state(&runner);
        let tokens: Vec<u32> = head.iter().map(|&t| t as u32).collect();
        let mut position = 0;
        while position < tokens.len() {
            position += runner
                .prefill(&mut state, &tokens, position, tokens.len())
                .unwrap()
                .consumed_tokens;
        }
        let mut sampler = SamplerState::new(SamplingConfig::default(), &[]).unwrap();
        for _ in 0..generate {
            let selection = runner.select_next(&mut state, &mut sampler).unwrap();
            prompt.push(selection.token as i32);
            runner.advance(&mut state, selection.token).unwrap();
        }
        let frontier = prompt.len();
        for i in 0.. {
            if prompt.len() >= 5000 {
                break;
            }
            prompt.push(pattern[i % pattern.len()]);
        }
        unaligned += usize::from(!frontier.is_multiple_of(ratio));
        let tokens: Vec<u32> = prompt.iter().map(|&t| t as u32).collect();
        let mut position = frontier;
        let mut ends = Vec::new();
        // Steps of at most one narrow chunk, as beside a decoder: under an
        // unbounded budget the runner takes a wide pass (Gufo #1265), which
        // holds the whole continuation where the host can spare its scratch.
        let budget = runner.scheduling_profile().pass_tokens;
        while position < tokens.len() {
            position += runner
                .prefill(&mut state, &tokens, position, budget)
                .unwrap()
                .consumed_tokens;
            assert!(
                position == tokens.len() || position.is_multiple_of(ratio),
                "capacity-limited prefill step ended off the selection block: {position}"
            );
            ends.push(position);
        }
        assert!(ends.len() > 1, "continuation fit one prefill pass");
        cases.push(Case {
            head,
            prompt,
            frontier,
            ends,
        });
    }
    assert!(unaligned > 0, "fixture never reused an unaligned frontier");
    drop(runner);

    let mut model = Model::load(
        &trunk_path(),
        ModelOptions {
            max_context: CONTEXT,
            ..ModelOptions::default()
        },
    )
    .unwrap();
    for case in &cases {
        let mut bulk = model
            .create_session(SessionMode::Autoregressive, CONTEXT)
            .unwrap();
        let mut split = model
            .create_session(SessionMode::Autoregressive, CONTEXT)
            .unwrap();
        for session in [&mut bulk, &mut split] {
            model.sync(session, &case.head).unwrap();
            for &token in &case.prompt[case.head.len()..case.frontier] {
                model.evaluate(session, token).unwrap();
            }
        }
        model.sync(&mut bulk, &case.prompt).unwrap();
        for &end in &case.ends {
            model.sync(&mut split, &case.prompt[..end]).unwrap();
        }
        let bits = |logits: &[f32]| logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        assert!(
            bits(bulk.logits()) == bits(split.logits()),
            "aligned continuation steps changed logits: frontier={}",
            case.frontier
        );
    }
    println!("unaligned continuation: aligned steps exact, frontiers={unaligned}");
}
