//! The DSpark drafter's proposal routes on the released files, beside
//! `spec_model.rs` (which checks greedy batches against lone proposals and
//! the acceptance of greedy speculative decoding):
//!
//! - `coupled_proposals_of_several_sessions_equal_lone_proposals`: a batch
//!   with coupled requests takes the dense proposal head for every session.
//!   Its coupled sessions' drafts and probabilities must equal their lone
//!   (dense) proposals bit for bit, and its greedy session's drafts must
//!   equal that session's lone proposals through the head's sketch
//!   (`RescoreArgmax` rebuilds every logit near the maximum exactly, so the
//!   argmax is the dense one; the probabilities may differ in their last
//!   bits, since rows far from the maximum keep their sketched logits).
//! - `more_stops_the_block_with_the_probabilities_so_far`: a `More` callback
//!   sees after proposal i the first i probabilities of the full block, and
//!   stopping it leaves the full block's first drafts.
//!
//! `cargo test --profile gpu-test -p gufo-inkling2 --features gpu,models
//! --test dspark_model`, with `GUFO_INKLING2_MODEL` naming the GGUF and
//! `GUFO_INKLING2_DSPARK_MODEL` the DSpark draft GGUF. A missing model or
//! device fails: none of them is a pass.

#![cfg(all(feature = "gpu", feature = "models"))]
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard, OnceLock};

use gufo_hip::MappedFile;
use gufo_inkling2::drafter::{Coupled, Kind};
use gufo_inkling2::engine::{Engine, ProposeRequest, Session};

/// Context of the test sessions.
const CONTEXT: u32 = 8192;
/// Prompt tokens.
const PROMPT: usize = 600;
/// Proposals of one block (`Drafter::kMaxDraft`).
const BLOCK: usize = 7;

fn env_path(name: &str, what: &str) -> PathBuf {
    std::env::var_os(name)
        .filter(|p| !p.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| panic!("{name} must name {what}"))
}

/// The engine with the DSpark drafter, loaded once per test binary.
fn engine() -> MutexGuard<'static, Engine> {
    static ENGINE: OnceLock<Mutex<Engine>> = OnceLock::new();
    ENGINE
        .get_or_init(|| {
            let path = env_path("GUFO_INKLING2_MODEL", "the Inkling 2 Mini GGUF");
            let draft = env_path(
                "GUFO_INKLING2_DSPARK_MODEL",
                "the DSpark draft GGUF: the drafter checks run on it",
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
                Some(Kind::Dspark),
                "{} is not a DSpark drafter: these checks are DSpark's",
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

/// Byte-for-byte equality.
fn same(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

/// A session after `tokens` and the greedy token after them (the anchor).
fn prefill(e: &mut Engine, tokens: &[i32]) -> (Session, i32) {
    let mut s = e.new_session().expect("session");
    e.forward(&mut s, tokens, None, None, &[], &[], None).expect("prefill");
    let anchor = argmax(e.logits(&mut s).expect("logits"));
    assert!(e.draft_ready(&s), "no drafter context after the prefill");
    (s, anchor)
}

#[test]
fn coupled_proposals_of_several_sessions_equal_lone_proposals() {
    let mut e = engine();
    let ids = filler_prompt();
    let (mut ss, mut anchors) = (Vec::new(), Vec::new());
    for g in 0..3 {
        let mut q = ids.clone();
        q.extend((0..200 * g).map(|i| ids[(i * 3) % ids.len()]));
        let (s, anchor) = prefill(&mut e, &q);
        ss.push(s);
        anchors.push(anchor);
    }
    let coupled = [
        Some(Coupled {
            temperature: 0.8,
            min_p: 0.05,
            u: [0.11, 0.62, 0.35, 0.87, 0.5, 0.23, 0.74],
        }),
        Some(Coupled {
            temperature: 1.0,
            min_p: 0.0,
            u: [0.93, 0.07, 0.48, 0.66, 0.2, 0.81, 0.39],
        }),
        None,
    ];
    let mut solo = [[0i32; 8]; 3];
    let mut csolo = [[0f32; 8]; 3];
    let mut nsolo = [0usize; 3];
    for g in 0..3 {
        nsolo[g] = e
            .propose(
                &mut ss[g],
                anchors[g],
                BLOCK,
                &mut solo[g],
                Some(&mut csolo[g]),
                None,
                coupled[g].as_ref(),
            )
            .expect("propose");
        assert_eq!(nsolo[g], BLOCK, "a block without `more` drafts every proposal");
    }
    let mut both = [[0i32; 8]; 3];
    let mut cboth = [[0f32; 8]; 3];
    let mut requests: Vec<ProposeRequest<'_>> = ss
        .iter_mut()
        .zip(&anchors)
        .zip(both.iter_mut().zip(cboth.iter_mut()))
        .zip(&coupled)
        .map(|(((session, &anchor), (out, confidence)), c)| ProposeRequest {
            session,
            anchor,
            n: BLOCK,
            out,
            confidence: Some(confidence),
            more: None,
            coupled: c.as_ref(),
            done: 0,
        })
        .collect();
    e.propose_batch(&mut requests).expect("propose batch");
    let done: Vec<usize> = requests.iter().map(|r| r.done).collect();
    drop(requests);
    for g in 0..3 {
        eprintln!(
            "session {g} ({}): lone {:?}, batched {:?}",
            if coupled[g].is_some() { "coupled" } else { "greedy" },
            &solo[g][..nsolo[g]],
            &both[g][..done[g]]
        );
    }
    for g in 0..2 {
        assert_eq!(done[g], nsolo[g], "coupled session {g}: proposal count");
        assert_eq!(solo[g], both[g], "coupled session {g}: drafts");
        assert!(same(&csolo[g], &cboth[g]), "coupled session {g}: probabilities");
    }
    assert_eq!(done[2], nsolo[2], "greedy session: proposal count");
    assert_eq!(
        solo[2], both[2],
        "greedy session: the sketch's drafts differ from the dense head's"
    );
}

#[test]
fn more_stops_the_block_with_the_probabilities_so_far() {
    const STOP: usize = 3;
    let mut e = engine();
    let (mut s, anchor) = prefill(&mut e, &filler_prompt());
    let mut full = [0i32; 8];
    let mut cfull = [0f32; 8];
    let n =
        e.propose(&mut s, anchor, BLOCK, &mut full, Some(&mut cfull), None, None).expect("propose");
    assert_eq!(n, BLOCK, "a block without `more` drafts every proposal");
    let mut seen: Vec<(usize, Vec<f32>)> = Vec::new();
    let mut more = |i: usize, p: &[f32]| {
        seen.push((i, p.to_vec()));
        i < STOP
    };
    let mut part = [0i32; 8];
    let mut cpart = [0f32; 8];
    let done = e
        .propose(&mut s, anchor, BLOCK, &mut part, Some(&mut cpart), Some(&mut more), None)
        .expect("propose with more");
    assert_eq!(done, STOP, "`more` returned false after proposal {STOP}");
    assert_eq!(part[..STOP], full[..STOP], "the stopped block's drafts");
    assert!(same(&cpart[..STOP], &cfull[..STOP]), "the stopped block's probabilities");
    assert_eq!(seen.len(), STOP, "`more` runs after every proposal until it stops the block");
    for (k, (i, p)) in seen.iter().enumerate() {
        assert_eq!(*i, k + 1, "`more` sees the proposals in order");
        assert!(same(p, &cfull[..*i]), "`more` after proposal {i}: the probabilities so far");
    }
}
