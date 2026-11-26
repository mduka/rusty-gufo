//! Compact sampled MTP verification under a grammar on the model's own
//! verification rows (`SampledMtpCandidates`, `FinishDecode`): the tentative
//! sampler walks the drafts with the grammar, each row whose state has a
//! cached bitmask keeps only allowed tokens among its 64 candidates, a draft
//! the grammar forbids ends the masks, and every row the candidates decide
//! verifies a proposal as its full row does (token, acceptance and draws);
//! the others draw nothing:
//! cargo test --profile gpu-test -p gufo-qwen38-flash-next --features gpu --test grammar_verification

#![cfg(feature = "gpu")]
#![allow(clippy::unwrap_used)]

mod common;

use std::path::PathBuf;
use std::sync::Arc;

use common::{mtp_path, trunk_path};
use gufo_core::json_constraint::{ConstraintVocabulary, JsonConstraint, Piece, TokenConstraint};
use gufo_core::sampling::{LogitCandidate, SamplerState, SamplingConfig, TokenId};
use gufo_qwen38_flash_next::engine::{Model, ModelOptions};
use gufo_qwen38_flash_next::executor::{ForwardMode, SessionMode};
use gufo_qwen38_flash_next::mtp::{MTP_CANDIDATES, MtpCandidates, can_compact_mtp_verification};
use gufo_qwen38_flash_next::policy::{
    Proposal, sample_proposal, try_verify_proposal_candidates, verify_proposal,
};

/// Verification rows per chain (the drafts after the anchor).
const ROWS: usize = 5;

fn prompt() -> Vec<i32> {
    let path = std::env::var_os("GUFO_FLASH_NEXT_FIXTURES")
        .map_or_else(
            || PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../target/flash-next"),
            PathBuf::from,
        )
        .join("prompt50.bin");
    std::fs::read(path)
        .unwrap()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| u32::from_le_bytes(*b) as i32)
        .collect()
}

/// A vocabulary of the model's size whose pieces are JSON fragments (the
/// last ends generation): the grammar admits few of the model's best
/// tokens, so only the masks let the candidates decide a row.
fn vocabulary(vocab: u32) -> Arc<ConstraintVocabulary> {
    let fragments = [
        "{", "}", "\"x\"", ":", "1", "true", ",", " ", "\"", "a", "{\"x\":", "null", "[", "]",
        "prose",
    ];
    Arc::new(
        ConstraintVocabulary::new(vocab, |i| {
            Ok(Piece {
                text: if i + 1 == vocab {
                    Vec::new()
                } else {
                    fragments[(i as usize * 7 + 3) % fragments.len()]
                        .as_bytes()
                        .to_vec()
                },
                stop: i + 1 == vocab,
            })
        })
        .unwrap(),
    )
}

/// Draft proposals over `ids` with the row's logits, as the draft head's
/// candidates would carry them.
fn proposal(full: &[f32], ids: &[u32], draft: &SamplerState, rng: &mut u64) -> Proposal {
    let mut candidates = MtpCandidates {
        size: ids.len().min(MTP_CANDIDATES),
        ..MtpCandidates::default()
    };
    for (i, &id) in ids.iter().take(candidates.size).enumerate() {
        candidates.ids[i] = id;
        candidates.logits[i] = full[id as usize];
    }
    sample_proposal(&candidates, draft, rng).unwrap()
}

/// The `count` best tokens of `full` that `keep` admits, best first.
fn best(full: &[f32], count: usize, keep: impl Fn(u32) -> bool) -> Vec<u32> {
    let mut ids: Vec<u32> = (0..full.len() as u32)
        .filter(|&t| full[t as usize].is_finite() && keep(t))
        .collect();
    ids.sort_by(|&a, &b| {
        full[b as usize]
            .partial_cmp(&full[a as usize])
            .unwrap()
            .then(a.cmp(&b))
    });
    ids.truncate(count);
    ids
}

#[test]
fn grammar_rows_verify_like_their_full_rows() {
    let mut model = Model::load(
        &trunk_path(),
        ModelOptions {
            max_context: 4096,
            mtp_model_path: Some(mtp_path()),
            ..ModelOptions::default()
        },
    )
    .unwrap();
    let ex = model.executor();
    let vocab = ex.config().vocab_size;
    let v = vocab as usize;
    let words = vocabulary(vocab);
    let prompt = prompt();
    let history: Vec<u32> = prompt.iter().map(|&t| t as u32).collect();
    let mut session = ex.create_session(SessionMode::Speculative, 4096).unwrap();
    let mut last = vec![0f32; v];
    ex.forward(
        &mut session,
        &prompt,
        1,
        Some(&mut last),
        ForwardMode::Prefill,
    )
    .unwrap();
    let mut anchor = best(&last, 1, |_| true)[0] as i32;
    let (mut masked_proven, mut unmasked_undecided) = (0, 0);
    // Case 0 caches every row's mask, case 1 only the first and third
    // rows', case 2 forbids the third draft.
    for case in 0..3u32 {
        let config = SamplingConfig {
            temperature: 0.8,
            top_k: 40,
            top_p: 0.95,
            seed: 29,
            repeat_penalty: 1.1,
            repeat_last_n: 64,
            presence_penalty: 0.5,
            // A fresh binding: no state has a cached mask yet.
            constraint: Some(Arc::new(TokenConstraint::new(
                JsonConstraint::object().unwrap(),
                words.clone(),
            ))),
            ..SamplingConfig::default()
        };
        let sampler = SamplerState::new(config, &history).unwrap();
        assert!(
            can_compact_mtp_verification(&sampler),
            "a grammar keeps compact verification"
        );
        // Row r's state follows the drafts before it, as the tentative
        // sampler walks them; the grammar ends at the first one it forbids.
        let (mut states, mut drafts) = (Vec::new(), Vec::new());
        let mut state = Some(sampler.clone());
        for row in 0..ROWS {
            states.push(state.clone());
            let Some(s) = state.as_mut() else {
                drafts.push(drafts.last().copied().unwrap_or(anchor));
                continue;
            };
            if case != 1 || row % 2 == 0 {
                s.needs_constraint_mask().unwrap();
            }
            let start = 1 + 7919 * (row as u32 + 3 * case) % (vocab - 2);
            let allowed = |t: u32| t + 1 < vocab && s.allows_token(t).unwrap();
            let draft = if case == 2 && row == 2 {
                (start..vocab - 1).chain(0..start).find(|&t| !allowed(t))
            } else {
                (start..vocab - 1).chain(0..start).find(|&t| allowed(t))
            }
            .unwrap();
            drafts.push(draft as i32);
            if s.allows_token(draft).unwrap() {
                s.accept(draft).unwrap();
            } else {
                state = None;
            }
        }
        let chain: Vec<i32> = std::iter::once(anchor)
            .chain(drafts.iter().copied())
            .collect();
        ex.forward(
            &mut session,
            &chain,
            chain.len() as u32,
            None,
            ForwardMode::Verify,
        )
        .unwrap();
        let candidates = ex.sampled_mtp_candidates(ROWS, &sampler, &drafts).unwrap();
        let mut full = vec![0f32; ROWS * v];
        ex.read_verification_rows(0, &mut full).unwrap();
        for (row, state) in states.iter().enumerate() {
            let Some(state) = state else { continue };
            let row_logits = &full[row * v..(row + 1) * v];
            let row_candidates: &[LogitCandidate] = &candidates[row];
            let masked = state
                .cached_constraint_bitmask()
                .is_some_and(|bits| bits.restricts);
            if masked {
                for c in &row_candidates[..MTP_CANDIDATES] {
                    assert!(
                        c.token == TokenId::MAX || state.allows_token(c.token).unwrap(),
                        "case {case} row {row}: a masked row kept forbidden token {}",
                        c.token
                    );
                }
            }
            let draft = state.without_constraint();
            let mut rng = 0x5eed ^ u64::from(case * 16 + row as u32);
            let proposals = [
                proposal(
                    row_logits,
                    &best(row_logits, MTP_CANDIDATES, |_| true),
                    &draft,
                    &mut rng,
                ),
                proposal(
                    row_logits,
                    &best(row_logits, MTP_CANDIDATES, |t| {
                        state.allows_token(t).unwrap()
                    }),
                    &draft,
                    &mut rng,
                ),
            ];
            for (i, proposal) in proposals.iter().enumerate() {
                let (mut left, mut right) = (state.clone(), state.clone());
                let seed = 1000 + i as u64;
                left.set_rng_state(seed);
                right.set_rng_state(seed);
                let compact = try_verify_proposal_candidates(
                    row_candidates,
                    MTP_CANDIDATES,
                    v,
                    proposal,
                    &mut right,
                )
                .unwrap();
                match compact {
                    Some(y) => {
                        let x = verify_proposal(row_logits, proposal, &mut left).unwrap();
                        assert!(
                            x == y && left.rng_state() == right.rng_state(),
                            "case {case} row {row}: compact verification differs from the full row"
                        );
                        masked_proven += usize::from(masked);
                    }
                    None => {
                        assert_eq!(right.rng_state(), seed, "case {case} row {row}: drew");
                        unmasked_undecided += usize::from(!masked);
                    }
                }
            }
        }
        // The anchor stays; the next chain follows it.
        ex.rollback(&mut session, 1, None).unwrap();
        anchor = drafts[0];
    }
    println!(
        "{masked_proven} masked verifications decided compactly, \
         {unmasked_undecided} unmasked ones fell back to their rows"
    );
    assert!(masked_proven > 0, "no masked row decided its verification");
}
