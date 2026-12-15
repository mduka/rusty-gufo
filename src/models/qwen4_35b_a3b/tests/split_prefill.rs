//! Prefill split invariance on the model's weights (Gufo #1863,
//! `tests/models/qwen4_35b_a3b/split_prefill_test.cpp`): a prompt synced in
//! two passes, split at every row, leaves the final logits of one
//! whole-prompt pass, bit for bit. The server splits a prompt so whenever it
//! resumes from a checkpoint, so a tail of a few rows keeps the arithmetic of
//! a wide pass (the BF16 residual and the paired expert tiles), or a greedy
//! reply would depend on what the cache holds:
//! cargo test --profile gpu-test -p gufo-qwen4-35b-a3b --features gpu --test split_prefill

#![cfg(feature = "gpu")]
#![allow(clippy::unwrap_used)]

mod common;

use common::trunk_path;
use gufo_qwen4_35b_a3b::engine::{Model, ModelOptions};
use gufo_qwen4_35b_a3b::executor::SessionMode;

const CONTEXT: u32 = 1024;

fn bits(logits: &[f32]) -> Vec<u32> {
    logits.iter().map(|v| v.to_bits()).collect()
}

#[test]
fn a_prompt_split_at_any_row_keeps_the_whole_pass_logits() {
    let mut model = Model::load(
        &trunk_path(),
        ModelOptions { max_context: CONTEXT, ..gufo_qwen4_35b_a3b::model_options() },
    )
    .unwrap();
    let mode = SessionMode::Autoregressive;
    let mut failures = Vec::new();
    // Both are longer than two vector batches, so splits leave short pieces
    // on either side as well as two wide ones.
    for text in [
        "Describe a lighthouse at night in two short sentences.",
        "You are reviewing a short story about a lighthouse keeper who finds a message in \
         a bottle. Summarize the plot in three sentences.",
    ] {
        let prompt = model.tokenize(text);
        let mut whole = model.create_session(mode, CONTEXT).unwrap();
        model.sync(&mut whole, &prompt).unwrap();
        let expected = bits(whole.logits());
        drop(whole);
        let mut differing = 0;
        for split in 1..prompt.len() {
            let mut session = model.create_session(mode, CONTEXT).unwrap();
            model.sync(&mut session, &prompt[..split]).unwrap();
            model.sync(&mut session, &prompt).unwrap();
            if bits(session.logits()) != expected {
                failures.push(format!(
                    "{}-token prompt split {split}+{} changed the final logits",
                    prompt.len(),
                    prompt.len() - split
                ));
                differing += 1;
            }
        }
        eprintln!(
            "{}-token prompt: {}/{} splits bit-identical",
            prompt.len(),
            prompt.len() - 1 - differing,
            prompt.len() - 1
        );
    }
    assert!(failures.is_empty(), "{failures:#?}");
}
