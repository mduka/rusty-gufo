//! Capacity-limited prefill steps of the serving runner end on the selection
//! block (`CheckUnalignedContinuationPasses` of
//! `tests/models/qwen38_flash_next/session_test.cpp`, Gufo #1015/#1016): a
//! continuation of a decoded frontier off the block, longer than one prefill
//! pass, ends every step but the last on a multiple of the compress ratio:
//! cargo test --profile gpu-test -p gufo-qwen4-35b-a3b --features gpu --test prefill_steps
//!
//! Flash-Next's check also syncs a session to those step ends and expects
//! the logits of one sync from the frontier. Qwen4's prefill depends on
//! where passes split, in Gufo's C++ executor as here
//! (`docs/development/models/qwen4-35b-a3b/CHECKS.md`), so that part is left
//! out.

#![cfg(feature = "gpu")]
#![allow(clippy::unwrap_used)]

mod common;

use common::{CONTEXT, state, trunk_path};
use gufo_core::sampling::{SamplerState, SamplingConfig};
use gufo_core::text::TextModelRunner;
use gufo_qwen4_35b_a3b::llm_engine;
use gufo_qwen4_35b_a3b::runner::RunnerOptions;

#[test]
fn unaligned_continuation_steps_end_on_the_selection_block() {
    let runner = llm_engine::new(&RunnerOptions {
        model_path: trunk_path(),
        max_context: CONTEXT,
        persistence: false,
        mtp: None,
        sessions: 1,
        dflash_model_path: None,
        vision_model_path: None,
        enable_yarn: false,
    })
    .unwrap();
    let ratio = runner.descriptor().capabilities.prefill_alignment;
    assert!(ratio > 1, "Qwen4-35B-A3B declares its selection block");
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
    let mut unaligned = 0;
    for generate in 1..=3 {
        let mut prompt = pattern[..5].to_vec();
        prompt[0] += generate;
        let mut state = state(&runner);
        let tokens: Vec<u32> = prompt.iter().map(|&t| t as u32).collect();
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
        let mut steps = 0;
        // Steps of at most one narrow chunk, as beside a decoder: under an
        // unbounded budget the runner takes a wide pass (Gufo #1265), which
        // holds the whole continuation where the host can spare its scratch.
        let budget = runner.scheduling_profile().pass_tokens;
        while position < tokens.len() {
            position +=
                runner.prefill(&mut state, &tokens, position, budget).unwrap().consumed_tokens;
            assert!(
                position == tokens.len() || position.is_multiple_of(ratio),
                "capacity-limited prefill step ended off the selection block: {position}"
            );
            steps += 1;
        }
        assert!(steps > 1, "continuation fit one prefill pass");
    }
    assert!(unaligned > 0, "fixture never reused an unaligned frontier");
    println!("unaligned continuation: steps end on the selection block, frontiers={unaligned}");
}
