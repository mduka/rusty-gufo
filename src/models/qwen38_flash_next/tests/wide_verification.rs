//! Wide copy verification (`wide_verification_test.cpp`'s `WideChecks`, on
//! the real model): every row of a chain verified in one pass has the bits
//! of consecutive verifications of at most eight rows, a rollback to any
//! kept prefix leaves the state those passes cut back at the same token
//! leave, and the device selections over a wide chain equal the full rows.
//! A session copying a passage of its prompt verifies it wide, with the
//! tokens it decodes without, beside the MTP block and beside a DFlash2
//! drafter:
//! cargo test --profile gpu-test -p gufo-qwen38-flash-next --features gpu --test wide_verification

#![cfg(feature = "gpu")]
#![allow(clippy::unwrap_used)]

mod common;

use std::fmt::Write as _;
use std::sync::Mutex;

use common::{dflash_path, mtp_path, trunk_path};
use gufo_core::sampling::{SamplerState, SamplingConfig, TokenId};
use gufo_core::text::{ChatMessage, ChatRole};
use gufo_qwen::chat_template::{ChatTemplateOptions, render_and_tokenize};
use gufo_qwen38_flash_next::engine::{Model, ModelOptions};
use gufo_qwen38_flash_next::executor::{Executor, ForwardMode, SessionMode};
use gufo_qwen38_flash_next::mtp::ArgmaxCandidate;
use gufo_qwen38_flash_next::state::Session;

/// Rows of the consecutive passes the wide one must equal.
const NARROW: usize = 8;

/// Sessions of one executor, their state saved without the draft block's
/// rows.
struct Checks<'a> {
    ex: &'a mut Executor,
    vocab: usize,
}

impl Checks<'_> {
    fn save(&mut self, s: &mut Session) -> Vec<u8> {
        let mut payload = vec![0u8; self.ex.snapshot_bytes(s, 0) as usize];
        self.ex.save_snapshot(s, 0, &mut payload).unwrap();
        payload
    }

    fn verify(&mut self, s: &mut Session, chain: &[i32]) -> Vec<f32> {
        let mut rows = vec![0f32; chain.len() * self.vocab];
        self.ex
            .forward(s, chain, chain.len() as u32, Some(&mut rows), ForwardMode::Verify)
            .unwrap();
        rows
    }

    fn verify_wide(&mut self, s: &mut Session, chain: &[i32]) -> Vec<f32> {
        let mut rows = vec![0f32; chain.len() * self.vocab];
        let before = self.ex.copy_passes();
        self.ex.forward_wide(s, chain).unwrap();
        assert_eq!(self.ex.copy_passes(), before + 1);
        self.ex.select_batch_logits(0, chain.len() as u32, Some(&mut rows)).unwrap();
        rows
    }

    /// Three greedy decode steps from `token`.
    fn continue_from(&mut self, s: &mut Session, mut token: i32) -> Vec<f32> {
        let mut out = Vec::new();
        for _ in 0..3 {
            let mut logits = vec![0f32; self.vocab];
            self.ex.forward(s, &[token], 1, Some(&mut logits), ForwardMode::Decode).unwrap();
            token = argmax(&logits);
            out.extend(logits);
        }
        out
    }
}

/// The first of the greatest logits.
fn argmax(row: &[f32]) -> i32 {
    let mut best = 0;
    for (i, value) in row.iter().enumerate() {
        if *value > row[best] {
            best = i;
        }
    }
    best as i32
}

fn differing(a: &[f32], b: &[f32]) -> usize {
    a.iter().zip(b).filter(|(x, y)| x.to_bits() != y.to_bits()).count()
}

/// One model load at a time.
static SERIAL: Mutex<()> = Mutex::new(());

#[test]
fn a_wide_copy_verification_equals_consecutive_ones() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let mut model = Model::load(
        &trunk_path(),
        ModelOptions {
            max_context: 4096,
            mtp_model_path: Some(mtp_path()),
            max_draft_tokens: 7,
            ..gufo_qwen38_flash_next::model_options()
        },
    )
    .unwrap();
    wide_rows_and_rollbacks(model.executor());
    wide_selections(model.executor());
    copies_decode_alike(&mut model);
}

#[test]
fn copies_beside_a_dflash2_drafter_decode_alike() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let mut model = Model::load(
        &trunk_path(),
        ModelOptions {
            max_context: 4096,
            dflash_model_path: Some(dflash_path()),
            max_draft_tokens: 7,
            ..gufo_qwen38_flash_next::model_options()
        },
    )
    .unwrap();
    copies_decode_alike(&mut model);
}

/// A chain's rows, and the prefixes of it to keep.
type Chain = (usize, &'static [usize]);

/// Chains cross segment boundaries, end inside a segment and, from the
/// second prompt, cross the sparse attention's token budget; the third
/// starts past it.
fn wide_rows_and_rollbacks(ex: &mut Executor) {
    assert_eq!(ex.max_copy_rows(), 64);
    let vocab = ex.config().vocab_size as usize;
    let mut narrow = ex.create_session(SessionMode::Speculative, 4096).unwrap();
    let mut t = Checks { ex, vocab };
    // The longest chain keeps every kind of prefix: one row, inside a
    // segment, a whole one, one row past it, all but one and all.
    let cases: [(usize, &[Chain]); 3] = [
        (300, &[(64, &[64, 40]), (20, &[20, 17, 3]), (9, &[9, 8, 1])]),
        (2030, &[(64, &[64, 1, 7, 8, 9, 16, 17, 40, 56, 57, 63]), (20, &[20, 19])]),
        (2060, &[(61, &[61, 57, 20])]),
    ];
    for (length, chains) in cases {
        let prompt: Vec<i32> =
            (0..length as u32).map(|t| (t.wrapping_mul(2_246_822_519) % 100_000) as i32).collect();
        let mut wide = t.ex.create_session(SessionMode::Speculative, 4096).unwrap();
        // One pass: the draft block would have to consume the frontier of a
        // first one.
        let mut last = vec![0f32; vocab];
        t.ex.forward(&mut wide, &prompt, 1, Some(&mut last), ForwardMode::Prefill).unwrap();
        let start = t.save(&mut wide);
        for &(n, keeps) in chains {
            let chain: Vec<i32> =
                (0..n).map(|t| ((t * 40_503 + length) % 100_000) as i32).collect();
            for &keep in keeps {
                let label = format!("prompt {length}, {n} rows, {keep} kept");
                t.ex.restore_snapshot(&mut wide, &start, Some(7)).unwrap();
                let wide_rows = t.verify_wide(&mut wide, &chain);
                t.ex.rollback(&mut wide, keep as u32, None).unwrap();
                // Consecutive passes, the one holding the last kept token
                // cut back to it.
                t.ex.restore_snapshot(&mut narrow, &start, Some(7)).unwrap();
                let mut rows = Vec::new();
                for (i, pass) in chain.chunks(NARROW).enumerate() {
                    let first = i * NARROW;
                    if first >= keep {
                        break;
                    }
                    rows.extend(t.verify(&mut narrow, pass));
                    let kept = pass.len().min(keep - first) as u32;
                    t.ex.rollback(&mut narrow, kept, None).unwrap();
                }
                assert_eq!(differing(&rows, &wide_rows), 0, "{label}: logits differ");
                assert_eq!(wide.position(), narrow.position(), "{label}: position");
                assert!(t.save(&mut wide) == t.save(&mut narrow), "{label}: state differs");
                let next = argmax(&wide_rows[(keep - 1) * vocab..keep * vocab]);
                let (a, b) = (t.continue_from(&mut wide, next), t.continue_from(&mut narrow, next));
                assert_eq!(differing(&a, &b), 0, "{label}: continuation differs");
            }
            println!("wide prompt={length} rows={n} rows_state_continuation_exact=1");
        }
    }
}

/// Greedy rows, plain and penalized, and the sampled rows' candidates of a
/// wide chain against the host's selection from its full rows.
fn wide_selections(ex: &mut Executor) {
    let vocab = ex.config().vocab_size as usize;
    let mut s = ex.create_session(SessionMode::Speculative, 1024).unwrap();
    let mut t = Checks { ex, vocab };
    let prompt: Vec<i32> = (0..300).map(|t| (t * 71) % 5_000).collect();
    let mut last = vec![0f32; vocab];
    t.ex.forward(&mut s, &prompt, 1, Some(&mut last), ForwardMode::Prefill).unwrap();
    let chain: Vec<i32> = (0..61).map(|t| (t * 71) % 5_000).collect();
    let rows = t.verify_wide(&mut s, &chain);
    let history: Vec<TokenId> = prompt.iter().map(|&t| t as TokenId).collect();
    let penalized = SamplingConfig {
        repeat_penalty: 1.3,
        repeat_last_n: 128,
        presence_penalty: 0.5,
        ..SamplingConfig::default()
    };
    for config in [SamplingConfig { repeat_penalty: 1.0, ..SamplingConfig::default() }, penalized] {
        let mut sampler = SamplerState::new(config.clone(), &history).unwrap();
        let mut selected = vec![ArgmaxCandidate::default(); chain.len()];
        t.ex.greedy_mtp_predictions(&mut selected, &sampler, &chain[1..]).unwrap();
        for (r, selected) in selected.iter().enumerate() {
            let row = &rows[r * vocab..(r + 1) * vocab];
            let expected = sampler.clone().sample(row).unwrap();
            assert_eq!(selected.index as TokenId, expected, "greedy row {r}: {config:?}");
            if let Some(&token) = chain.get(r + 1) {
                sampler.accept(token as TokenId).unwrap();
            }
        }
    }
    let sampled = SamplingConfig {
        temperature: 0.8,
        top_k: 20,
        top_p: 0.95,
        repeat_penalty: 1.1,
        repeat_last_n: 64,
        presence_penalty: 0.3,
        ..SamplingConfig::default()
    };
    let mut sampler = SamplerState::new(sampled, &history).unwrap();
    let candidates = t.ex.sampled_mtp_candidates(chain.len() - 1, &sampler, &chain[1..]).unwrap();
    assert_eq!(candidates.len(), chain.len() - 1);
    for (r, candidates) in candidates.iter().enumerate() {
        let full = sampler.distribution(&rows[r * vocab..(r + 1) * vocab]).unwrap();
        let compact = sampler.distribution_from_candidates(candidates).unwrap();
        assert!(
            full.entries().len() == compact.entries().len()
                && full
                    .entries()
                    .iter()
                    .zip(compact.entries())
                    .all(|(a, b)| { a.token == b.token && a.value.to_bits() == b.value.to_bits() }),
            "sampled row {r}: distribution differs"
        );
        sampler.accept(chain[r + 1] as TokenId).unwrap();
    }
    t.ex.rollback(&mut s, 1, None).unwrap();
    println!("wide selections_exact=1");
}

/// A request that repeats a passage of its prompt and then writes on: the
/// greedy tokens, also under penalties, are the same with the copies
/// verified wide and at the draft chains' width; sampled copies run wide
/// too.
fn copies_decode_alike(model: &mut Model) {
    const PLACES: [&str; 6] = ["harbour", "library", "orchard", "workshop", "station", "museum"];
    let mut passage = String::new();
    for i in 0..36usize {
        let place = PLACES[i * 5 % PLACES.len()];
        let next = PLACES[(i * 7 + 1) % PLACES.len()];
        writeln!(
            passage,
            "On day {} the {place} opened at {}:{:02} and sent {} crates to the {next}.",
            i + 1,
            6 + i % 5,
            (i * 13) % 60,
            17 + i * 29 % 83
        )
        .unwrap();
    }
    let text = format!(
        "Repeat the following text exactly, without an introduction or a code fence. Then \
         write two sentences of your own about the places in it.\n\n{passage}"
    );
    let options = ChatTemplateOptions { enable_thinking: false, ..ChatTemplateOptions::default() };
    let prompt: Vec<i32> = render_and_tokenize(
        model.tokenizer(),
        &[ChatMessage::new(ChatRole::User, text)],
        &[],
        &options,
    )
    .unwrap()
    .into_iter()
    .map(|t| t as i32)
    .collect();
    let history: Vec<TokenId> = prompt.iter().map(|&t| t as TokenId).collect();
    let greedy = SamplingConfig { repeat_penalty: 1.0, ..SamplingConfig::default() };
    let penalized = SamplingConfig { presence_penalty: 0.1, repeat_last_n: 64, ..greedy.clone() };
    let sampled = SamplingConfig { temperature: 0.2, top_k: 20, seed: -1, ..greedy.clone() };
    let mut session = model.create_session(SessionMode::Speculative, 4096).unwrap();
    model.sync(&mut session, &prompt).unwrap();
    let start = model.save_snapshot(&mut session).unwrap();
    for (label, config) in [("greedy", greedy), ("penalized", penalized), ("sampled", sampled)] {
        let mut streams = Vec::new();
        for rows in [64, 1] {
            model.executor().limit_copy_rows(rows);
            session.reset_draft_policy();
            model.restore_snapshot(&mut session, &start).unwrap();
            let mut sampler = SamplerState::new(config.clone(), &history).unwrap();
            sampler.set_rng_state(41);
            let passes = model.executor().copy_passes();
            let before = session.statistics();
            let (mut tokens, mut cycles, mut widest) = (Vec::new(), 0, 0);
            while tokens.len() < 1800 {
                let step = model
                    .decode_step(&mut session, 1800 - tokens.len(), &mut sampler, true, 1)
                    .unwrap();
                widest = widest.max(step.tokens.len());
                tokens.extend(step.tokens.iter().map(|&t| t as TokenId));
                cycles += 1;
                if step.stop {
                    break;
                }
            }
            let passes = model.executor().copy_passes() - passes;
            let stats = session.statistics();
            println!(
                "{label} copies limit={rows} tokens={} cycles={cycles} wide_passes={passes} \
                 widest={widest} drafted={} accepted={} copied={} copies_kept={}",
                tokens.len(),
                stats.drafted - before.drafted,
                stats.accepted - before.accepted,
                stats.lookup - before.lookup,
                stats.lookup_accepted - before.lookup_accepted,
            );
            assert_eq!(passes != 0, rows == 64, "{label}: wide passes at a limit of {rows}");
            assert_eq!(widest > 8, rows == 64, "{label}: widest step at a limit of {rows}");
            let text = String::from_utf8(model.tokenizer().decode(&tokens)).unwrap();
            assert!(text.contains(passage.trim_end()), "{label}: the copy differs:\n{text}");
            streams.push(tokens);
        }
        // A sampled request draws once per verified row and once per cycle.
        if label != "sampled" {
            assert!(streams[0] == streams[1], "{label}: wide copies changed the tokens");
        }
    }
    model.executor().limit_copy_rows(64);
}
