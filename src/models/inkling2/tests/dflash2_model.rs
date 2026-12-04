//! The DFlash2 drafter (incoai's Inkling-2-Mini-DFlash2) on the released
//! files, beside `spec_model.rs` (which runs its checks with whichever
//! drafter `GUFO_INKLING2_DSPARK_MODEL` names):
//!
//! - `greedy_speculative_decoding_equals_plain_decoding`: a real chat
//!   prompt (the prefill injects the drafter context through the dense F16
//!   GEMMs, the verification steps through the int8 GEMVs) decoded with
//!   DFlash2's proposals gives plain decoding's tokens and keeps at least
//!   [`MIN_ACCEPTANCE`] of the proposals.
//! - `mixed_batches_equal_lone_proposals`: a batch of greedy and coupled
//!   requests (at most 32 head rows, so the Q2_K shortlist path like a lone
//!   proposal) gives each request its lone proposal's drafts and
//!   probabilities bit for bit; a batch of more head rows (the Q8_0 head's
//!   top 16) drafts every block in full with valid tokens and
//!   probabilities.
//! - `more_stops_the_block_with_the_probabilities_so_far`: `More` sees
//!   after proposal i the first i probabilities of the full block, and
//!   stopping it leaves the full block's first drafts.
//!
//! `cargo test --profile gpu-test -p gufo-inkling2 --features gpu,models
//! --test dflash2_model`, with `GUFO_INKLING2_MODEL` naming the GGUF and
//! `GUFO_INKLING2_DFLASH_MODEL` the DFlash2 draft GGUF. A missing model or
//! device fails: none of them is a pass.

#![cfg(all(feature = "gpu", feature = "models"))]
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard, OnceLock};

use gufo_hip::MappedFile;
use gufo_inkling2::drafter::{self, Coupled, Kind, MAX_DRAFT};
use gufo_inkling2::engine::{Engine, ProposeRequest, Session};
use gufo_inkling2::text::chat_template::{Message, Prefix, RenderOptions, render_and_tokenize};
use gufo_inkling2::text::tokenizer::Tokenizer;

/// Context of the test sessions.
const CONTEXT: u32 = 8192;
/// Filler prompt tokens.
const PROMPT: usize = 600;
/// Greedy tokens of the speculative decoding check.
const TOKENS: usize = 48;
/// Share of the proposals speculative decoding must keep (as
/// `spec_model.rs`).
const MIN_ACCEPTANCE: f64 = 0.2;

fn env_path(name: &str, what: &str) -> PathBuf {
    std::env::var_os(name)
        .filter(|p| !p.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| panic!("{name} must name {what}"))
}

fn model_path() -> PathBuf {
    env_path("GUFO_INKLING2_MODEL", "the Inkling 2 Mini GGUF")
}

/// The engine with the DFlash2 drafter, loaded once per test binary.
fn engine() -> MutexGuard<'static, Engine> {
    static ENGINE: OnceLock<Mutex<Engine>> = OnceLock::new();
    ENGINE
        .get_or_init(|| {
            let path = model_path();
            let draft = env_path(
                "GUFO_INKLING2_DFLASH_MODEL",
                "the DFlash2 draft GGUF: the drafter checks run on it",
            );
            let file = MappedFile::open(&path)
                .unwrap_or_else(|e| panic!("{}: cannot open: {e}", path.display()));
            let mut engine = Engine::create(file, CONTEXT)
                .unwrap_or_else(|e| panic!("{}: engine: {e}", path.display()));
            engine
                .attach_drafter(&draft)
                .unwrap_or_else(|e| panic!("{}: drafter: {e}", draft.display()));
            assert_eq!(
                engine.drafter().map(|d| d.kind()),
                Some(Kind::Dflash2),
                "{} is not a DFlash2 drafter: these checks are DFlash2's",
                draft.display()
            );
            Mutex::new(engine)
        })
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// The spec test's filler prompt.
fn filler_prompt() -> Vec<i32> {
    (0..PROMPT as i32).map(|i| 1000 + (i * 7919) % 50000).collect()
}

/// A real chat prompt: filler tokens would give the drafter nothing to
/// predict.
fn chat_prompt() -> Vec<i32> {
    let tok = Tokenizer::from_gguf_path(&model_path()).expect("tokenizer");
    let options = RenderOptions { generation_prefix: Prefix::Header, ..RenderOptions::default() };
    let messages = [Message::text(
        "user",
        "Write a C function that reverses a singly linked list in place. Explain each step \
         in a comment.",
    )];
    let pt = render_and_tokenize(&tok, &messages, &[], &options).expect("chat prompt");
    pt.ids.into_iter().map(|t| t as i32).collect()
}

/// The first index of the largest value (`std::max_element`).
fn argmax(row: &[f32]) -> i32 {
    let mut best = 0;
    for (i, &v) in row.iter().enumerate() {
        if v > row[best] {
            best = i;
        }
    }
    best as i32
}

/// Bit-for-bit equality of two float rows.
fn same(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

fn prefill(e: &mut Engine, tokens: &[i32]) -> Session {
    let mut s = e.new_session().expect("session");
    e.forward(&mut s, tokens, None, None, &[], &[], None).expect("prefill");
    s
}

/// Sessions on the filler prompt and `300 * g` more tokens each, with their
/// anchors (the prefill's argmax).
fn sessions(e: &mut Engine, count: usize) -> (Vec<Session>, Vec<i32>) {
    let ids = filler_prompt();
    let mut ss = Vec::with_capacity(count);
    let mut anchors = Vec::with_capacity(count);
    for g in 0..count {
        let mut q = ids.clone();
        q.extend((0..300 * g).map(|i| ids[(i * 13 + g) % ids.len()]));
        let mut s = prefill(e, &q);
        anchors.push(argmax(e.logits(&mut s).expect("logits")));
        ss.push(s);
    }
    (ss, anchors)
}

/// Session g's coupling: odd sessions sample.
fn coupling(g: usize) -> Option<Coupled> {
    (g % 2 == 1).then(|| {
        let mut u = [0.0; MAX_DRAFT];
        for (j, u) in u.iter_mut().enumerate() {
            *u = ((g * 7 + j * 5) % 11) as f32 / 11.0 + 0.03;
        }
        Coupled { temperature: 0.6 + 0.1 * g as f32, min_p: 0.05, u }
    })
}

#[test]
fn greedy_speculative_decoding_equals_plain_decoding() {
    let mut e = engine();
    let v = e.config().n_vocab_text as usize;
    let chat = chat_prompt();
    let want = {
        let mut s = prefill(&mut e, &chat);
        let mut tokens = vec![argmax(e.logits(&mut s).expect("logits"))];
        while tokens.len() < TOKENS + 8 {
            e.decode(&mut s, *tokens.last().unwrap()).expect("decode");
            tokens.push(argmax(e.logits(&mut s).expect("logits")));
        }
        tokens
    };
    let mut sp = prefill(&mut e, &chat);
    let mut got = vec![argmax(e.logits(&mut sp).expect("logits"))];
    let (mut drafted, mut accepted) = (0usize, 0usize);
    while got.len() < TOKENS {
        let mut d = [0i32; MAX_DRAFT];
        let mut n = 0;
        if e.draft_ready(&sp) {
            n = MAX_DRAFT.min(e.verify_rows(&sp) - 1);
            if n > 0 {
                let anchor = *got.last().unwrap();
                n = e.propose(&mut sp, anchor, n, &mut d, None, None, None).expect("propose");
            }
        }
        let mut rows = vec![*got.last().unwrap()];
        rows.extend_from_slice(&d[..n]);
        e.verify(&mut sp, &rows, true, None, None).expect("verify");
        let out = e.step_rows(n + 1).expect("rows").to_vec();
        let mut j = 0;
        while j < n && argmax(&out[j * v..(j + 1) * v]) == d[j] {
            j += 1;
        }
        got.extend_from_slice(&d[..j]);
        got.push(argmax(&out[j * v..(j + 1) * v]));
        e.commit_verify(&mut sp, j + 1, &out).expect("commit");
        drafted += n;
        accepted += j;
    }
    let n = got.len().min(want.len());
    let equal = got.iter().zip(&want).take(n).take_while(|(a, b)| a == b).count();
    let rate = if drafted > 0 { accepted as f64 / drafted as f64 } else { 0.0 };
    eprintln!(
        "dflash2: {n} tokens, {equal} equal to plain decoding, {accepted} of {drafted} \
         proposals accepted ({:.1}%, at least {:.1}% required)",
        100.0 * rate,
        100.0 * MIN_ACCEPTANCE
    );
    assert_eq!(equal, n, "speculative decoding differs from plain decoding");
    assert!(rate >= MIN_ACCEPTANCE, "too few proposals accepted");
}

#[test]
fn mixed_batches_equal_lone_proposals() {
    let mut e = engine();
    let vocab = e.config().n_vocab_text as i32;
    // four blocks of 7: 28 head rows, the shortlist path of a lone proposal
    const SHORT: usize = 4;
    let (mut ss, anchors) = sessions(&mut e, SHORT);
    let couple: Vec<Option<Coupled>> = (0..SHORT).map(coupling).collect();
    let mut solo = [[0i32; MAX_DRAFT]; SHORT];
    let mut csolo = [[0f32; MAX_DRAFT]; SHORT];
    let mut nsolo = [0usize; SHORT];
    for g in 0..SHORT {
        nsolo[g] = e
            .propose(
                &mut ss[g],
                anchors[g],
                MAX_DRAFT,
                &mut solo[g],
                Some(&mut csolo[g]),
                None,
                couple[g].as_ref(),
            )
            .expect("propose");
    }
    let mut both = [[0i32; MAX_DRAFT]; SHORT];
    let mut cboth = [[0f32; MAX_DRAFT]; SHORT];
    let mut requests: Vec<ProposeRequest<'_>> = ss
        .iter_mut()
        .zip(&anchors)
        .zip(both.iter_mut().zip(cboth.iter_mut()))
        .zip(&couple)
        .map(|(((session, &anchor), (out, confidence)), coupled)| ProposeRequest {
            session,
            anchor,
            n: MAX_DRAFT,
            out,
            confidence: Some(confidence),
            more: None,
            coupled: coupled.as_ref(),
            done: 0,
        })
        .collect();
    e.propose_batch(&mut requests).expect("propose batch");
    let done: Vec<usize> = requests.iter().map(|r| r.done).collect();
    drop(requests);
    let bad = (0..SHORT)
        .filter(|&g| done[g] != nsolo[g] || solo[g] != both[g] || !same(&csolo[g], &cboth[g]))
        .count();
    eprintln!("dflash2 propose batch: {SHORT} sessions, {bad} differ from lone proposals");
    assert_eq!(bad, 0, "batched proposals differ from lone proposals");

    // eight blocks of 7: 56 head rows, the Q8_0 head's top 16
    const WIDE: usize = drafter::MAX_SESSIONS;
    let (mut ss, anchors) = sessions(&mut e, WIDE);
    let couple: Vec<Option<Coupled>> = (0..WIDE).map(coupling).collect();
    let mut out = [[0i32; MAX_DRAFT]; WIDE];
    let mut conf = [[0f32; MAX_DRAFT]; WIDE];
    let mut requests: Vec<ProposeRequest<'_>> = ss
        .iter_mut()
        .zip(&anchors)
        .zip(out.iter_mut().zip(conf.iter_mut()))
        .zip(&couple)
        .map(|(((session, &anchor), (out, confidence)), coupled)| ProposeRequest {
            session,
            anchor,
            n: MAX_DRAFT,
            out,
            confidence: Some(confidence),
            more: None,
            coupled: coupled.as_ref(),
            done: 0,
        })
        .collect();
    e.propose_batch(&mut requests).expect("propose batch");
    let done: Vec<usize> = requests.iter().map(|r| r.done).collect();
    drop(requests);
    for g in 0..WIDE {
        assert_eq!(done[g], MAX_DRAFT, "session {g} drafted {} of {MAX_DRAFT}", done[g]);
        assert!(
            out[g].iter().all(|&t| (0..vocab).contains(&t)),
            "session {g}: drafts outside the vocabulary: {:?}",
            out[g]
        );
        assert!(
            conf[g].iter().all(|&p| p > 0.0 && p <= 1.0),
            "session {g}: probabilities outside (0, 1]: {:?}",
            conf[g]
        );
    }
}

#[test]
fn more_stops_the_block_with_the_probabilities_so_far() {
    let mut e = engine();
    let chat = chat_prompt();
    let mut s = prefill(&mut e, &chat);
    let anchor = argmax(e.logits(&mut s).expect("logits"));
    let mut full = [0i32; MAX_DRAFT];
    let mut cfull = [0f32; MAX_DRAFT];
    let n = e
        .propose(&mut s, anchor, MAX_DRAFT, &mut full, Some(&mut cfull), None, None)
        .expect("propose");
    assert_eq!(n, MAX_DRAFT, "a block without More drafts in full");
    const STOP: usize = 3;
    let mut seen: Vec<Vec<f32>> = Vec::new();
    let mut keep = |i: usize, p: &[f32]| {
        seen.push(p[..i].to_vec());
        i < STOP
    };
    let more: drafter::More<'_> = &mut keep;
    let mut cut = [0i32; MAX_DRAFT];
    let mut ccut = [0f32; MAX_DRAFT];
    let n = e
        .propose(&mut s, anchor, MAX_DRAFT, &mut cut, Some(&mut ccut), Some(more), None)
        .expect("propose");
    assert_eq!(n, STOP, "More stopped the block after proposal {STOP}");
    assert_eq!(cut[..STOP], full[..STOP], "the stopped block's drafts");
    assert!(same(&ccut[..STOP], &cfull[..STOP]), "the stopped block's probabilities");
    assert_eq!(seen.len(), STOP, "More runs after each proposal until it stops");
    for (i, p) in seen.iter().enumerate() {
        assert!(same(p, &cfull[..=i]), "More after proposal {} saw {p:?}", i + 1);
    }
}
