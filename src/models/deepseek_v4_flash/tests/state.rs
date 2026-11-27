//! Compressed rows in demand-mapped state (Gufo #1264,
//! `tests/models/deepseek_v4_flash/state_trim_test.cpp`): a session's
//! compressed rows and indexer score scratch are regions charged to its
//! account, which covers the demand-mapped bytes a runner claims; a reclaim
//! releases them through the account's trim and the session, reused from
//! scratch, backs them again and computes exactly what it computed before;
//! they compute exactly what managed allocations compute, uncharged too, and
//! with the indexer scores of a prompt chunk taken in slices.
//! cargo test --profile gpu-test -p gufo-deepseek-v4-flash --features gpu --test state
//!
//! Needs the model (`GUFO_DEEPSEEK_V4_FLASH_MODEL`) and a gfx1151 with
//! virtual memory management; maps state pages: run it only with the user at
//! the machine.

#![cfg(feature = "gpu")]
#![allow(clippy::unwrap_used)]

mod common;

use gufo_deepseek_v4_flash::engine::Engine;

const CONTEXT: u32 = 16384;
const DECODE_TOKENS: usize = 16;

/// A long prompt (about 10K tokens): its later chunks run the sparse
/// indexer over more than 512 compressed rows.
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

/// The logits after the prompt and greedy tokens of `DECODE_TOKENS` steps.
struct Run {
    logits: Vec<f32>,
    tokens: Vec<i32>,
}

impl PartialEq for Run {
    fn eq(&self, other: &Self) -> bool {
        self.tokens == other.tokens
            && self.logits.len() == other.logits.len()
            && self
                .logits
                .iter()
                .zip(&other.logits)
                .all(|(a, b)| a.to_bits() == b.to_bits())
    }
}

fn generate(
    engine: &mut Engine,
    session: &mut gufo_deepseek_v4_flash::session::Session,
    prompt: &[i32],
) -> Run {
    session.sync(engine, prompt).unwrap();
    let logits = session.logits().unwrap().to_vec();
    let mut tokens = Vec::new();
    for _ in 0..DECODE_TOKENS {
        let token = session.argmax();
        tokens.push(token);
        session.eval(engine, token).unwrap();
    }
    Run { logits, tokens }
}

#[test]
fn compressed_rows_in_state_regions_compute_as_whole_allocations() {
    let mut engine = Engine::open(&common::model_path(), None).unwrap();
    assert!(
        engine.state_regions(),
        "this device maps no state on demand: nothing to check"
    );
    let mut prompt = Vec::new();
    engine
        .vocab
        .encode_chat(b"", ledger(700).as_bytes(), &mut prompt);
    eprintln!("prompt_tokens={}", prompt.len());
    assert!(prompt.len() + DECODE_TOKENS < CONTEXT as usize);

    let mut session = engine.create_session(CONTEXT, false).unwrap();
    let account = session.state_account().unwrap().clone();
    assert_eq!(
        account.full_bytes() as u64,
        engine.demand_mapped_bytes(CONTEXT),
        "the account covers what a runner claims"
    );
    // The first rows of every region are backed at creation.
    let created = account.mapped_bytes();
    assert!(created > 0 && created < account.full_bytes());
    let regions = generate(&mut engine, &mut session, &prompt);
    let mapped = account.mapped_bytes();
    assert!(mapped > created && mapped <= account.full_bytes());
    eprintln!("mapped_bytes={mapped} full_bytes={}", account.full_bytes());

    // What a reclaim does to an idle frontier: release every row, then the
    // slot is reused from scratch, backing its rows again behind the remap
    // barrier.
    session.invalidate();
    let released = account.trim_to(0);
    assert!(
        released > 0 && account.mapped_bytes() < mapped,
        "rows released"
    );
    eprintln!("released_bytes={released}");
    let again = generate(&mut engine, &mut session, &prompt);
    assert!(again == regions, "a reused session computes the same");
    assert!(account.mapped_bytes() >= mapped / 2, "rows backed again");
    drop(session);

    // Scores of later prompt chunks in slices of a 2 MiB budget (a few
    // hundred tokens each) instead of one matrix.
    engine.set_indexer_score_budget(2 << 20);
    let mut sliced = engine.create_session(CONTEXT, false).unwrap();
    let run = generate(&mut engine, &mut sliced, &prompt);
    assert!(run == regions, "sliced indexer scores select the same rows");
    drop(sliced);
    engine.set_indexer_score_budget(gufo_deepseek_v4_flash::graph::INDEXER_SCORE_BUDGET_BYTES);

    // Unclaimed (`event=state_unclaimed`): regions charged to no account
    // and a whole score scratch.
    engine.disable_state_regions();
    let mut unclaimed = engine.create_session(CONTEXT, false).unwrap();
    assert!(unclaimed.state_account().is_none());
    let run = generate(&mut engine, &mut unclaimed, &prompt);
    assert!(run == regions, "unclaimed regions compute the same");
    drop(unclaimed);

    // Managed allocations, the policy of large contexts without regions.
    engine.backend.force_managed_kv_cache();
    let mut managed = engine.create_session(CONTEXT, false).unwrap();
    assert!(managed.graph.managed_kv_cache);
    let run = generate(&mut engine, &mut managed, &prompt);
    assert!(run == regions, "regions compute as managed allocations");
}
