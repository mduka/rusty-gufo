//! The engine on the released files against the C++ engine: the same calls
//! as `tests/reference/engine_dump.cpp` makes must give the lines it wrote,
//! the tokens, the drafts and the hashes of logits and session states.
//!
//! `cargo test --profile gpu-test -p gufo-nemochonk-nano --features
//! gpu,models --test engine_model`, with `GUFO_NEMOCHONK_NANO_MODEL`,
//! `GUFO_NEMOCHONK_NANO_MTP_MODEL` and `GUFO_NEMOCHONK_NANO_FIXTURES`, whose
//! `engine` directory holds `ids.txt`, `short.txt` and `long.txt`. A missing
//! model, device or fixture fails: none of them is a pass.

#![cfg(all(feature = "gpu", feature = "models"))]
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard, OnceLock};

use gufo_hip::{DeviceBuffer, DeviceSlice};
use gufo_nemochonk_nano::Error;
use gufo_nemochonk_nano::engine::{
    Checkpoints, DRAFT_DEPTH, DRAFT_GATE, Engine, InputRows, PassCall, Prefill, Progress, Session,
    Tree,
};
use gufo_nemochonk_nano::gguf_files::GgufFiles;

const VOCAB: usize = 262_144;
const EMBD: usize = 3072;
const CONTEXT: usize = 80_000;

fn path(name: &str) -> PathBuf {
    let value = std::env::var_os(name).filter(|value| !value.is_empty());
    value.unwrap_or_else(|| panic!("{name} must be set for this test")).into()
}

fn fixture(name: &str) -> String {
    let path = path("GUFO_NEMOCHONK_NANO_FIXTURES").join("engine").join(name);
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

/// The engine, loaded once.
fn engine() -> MutexGuard<'static, Engine> {
    static ENGINE: OnceLock<Mutex<Engine>> = OnceLock::new();
    ENGINE
        .get_or_init(|| {
            let trunk = GgufFiles::open(&path("GUFO_NEMOCHONK_NANO_MODEL")).unwrap();
            let mtp = GgufFiles::open(&path("GUFO_NEMOCHONK_NANO_MTP_MODEL")).unwrap();
            Mutex::new(Engine::load(&trunk, Some(&mtp), Some(CONTEXT)).unwrap())
        })
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn ids() -> Vec<i32> {
    fixture("ids.txt").lines().map(|line| line.parse().unwrap()).collect()
}

/// Writes what `engine_dump.cpp`'s `Dump` does.
struct Dump<'e> {
    e: &'e mut Engine,
    out: String,
}

fn hash(bytes: &[u8]) -> u64 {
    let (words, rest) = bytes.as_chunks::<4>();
    assert!(rest.is_empty());
    words.iter().fold(1_469_598_103_934_665_603, |hash, word| {
        (hash ^ u64::from(u32::from_le_bytes(*word))).wrapping_mul(1_099_511_628_211)
    })
}

impl Dump<'_> {
    fn line(&mut self, what: &str, i: usize, value: impl std::fmt::Display) {
        self.out += &format!("{what} {i} {value}\n");
    }

    fn hash(&mut self, what: &str, i: usize, values: DeviceSlice<'_, f32>) {
        self.e.synchronize().unwrap();
        let mut host = vec![0u8; values.len() * 4];
        self.e.stream().download(values.cast::<u8>().unwrap(), &mut host).unwrap();
        self.line(what, i, format_args!("{:016x}", hash(&host)));
    }

    fn step_rows(&mut self, what: &str, rows: usize) {
        let mut host = vec![0u8; rows * VOCAB * 4];
        let logits = self.e.step_logits().range(0..rows * VOCAB).cast::<u8>().unwrap();
        self.e.stream().download(logits, &mut host).unwrap();
        for (row, values) in host.as_chunks::<{ VOCAB * 4 }>().0.iter().enumerate() {
            self.line(what, row, format_args!("{:016x}", hash(values)));
        }
    }

    fn best(&mut self, rows: usize) -> Vec<i32> {
        self.e.step_maxima(rows).unwrap().into_iter().map(|(token, _)| token).collect()
    }

    fn state(&mut self, s: &Session) {
        self.out += &format!("position {} {}\n", s.position(), s.mtp_rows());
        let state = self.e.read_state(s).unwrap();
        let blocks = self.e.config().blocks.len();
        for (i, parts) in state.iter().enumerate() {
            let name = match i {
                i if i < blocks => format!("block{i}"),
                i if i == blocks => "mtp".into(),
                _ => "h_last".into(),
            };
            for (part, bytes) in parts.iter().enumerate() {
                self.line(&name, part, format_args!("{:016x}", hash(bytes)));
            }
        }
    }

    fn scenario(&mut self, name: &str) {
        self.out += &format!("== {name}\n");
    }

    fn session(&mut self, prompt: &[i32]) -> Session {
        let mut s = self.e.new_session().unwrap();
        self.e.prefill(&mut s, prompt, true).unwrap();
        s
    }

    fn greedy(&mut self, s: &mut Session, steps: usize) {
        for i in 0..steps {
            let token = self.e.argmax(s).unwrap().0;
            self.line("token", i, token);
            self.e.decode(&mut [&mut *s], &[token]).unwrap();
            self.hash("logits", i, s.logits());
        }
    }

    fn every_row(&mut self, ids: &[i32]) {
        self.scenario("every row");
        let mut s = self.e.new_session().unwrap();
        let rows = self.e.prefill_rows(&mut s, ids).unwrap();
        for row in 0..ids.len() {
            self.hash("logits", row, rows.slice(row * VOCAB..(row + 1) * VOCAB));
        }
        self.state(&s);
    }

    fn ar(&mut self, prompt: &[i32], steps: usize) {
        self.scenario("greedy");
        let mut s = self.session(prompt);
        self.hash("prompt", 0, s.logits());
        self.state(&s);
        self.greedy(&mut s, steps);
        self.state(&s);
    }

    fn spec(&mut self, prompt: &[i32], steps: usize) {
        self.scenario("drafts");
        let mut s = self.session(prompt);
        let mut token = self.e.argmax(&s).unwrap().0;
        for i in 0..steps {
            let mut rows = vec![token];
            for d in 0..DRAFT_DEPTH + i % 3 {
                let pick = self.e.draft_greedy(&mut s, rows[d], d).unwrap();
                rows.push(pick.token);
                self.line("draft", d, format_args!("{} {:08x}", pick.token, pick.prob.to_bits()));
                if pick.prob < DRAFT_GATE / (1 + i % 2) as f32 {
                    break;
                }
            }
            let screen = [None, Some(0.0), Some(-6.5)][i % 3];
            self.e.verify(&mut [&mut s], &[&rows], screen, Tree::Chain).unwrap();
            self.step_rows("verified", rows.len());
            let best = self.best(rows.len());
            let agree = |&(best, draft): &(&i32, &i32)| best == draft;
            let keep = 1 + best.iter().zip(&rows[1..]).take_while(agree).count();
            self.line("keep", i, keep);
            self.e.set_frontier_logits(&mut s, keep - 1).unwrap();
            self.e.accept(&mut s, keep).unwrap();
            token = best[keep - 1];
            self.e.full_logits(&mut s).unwrap();
            self.hash("frontier", i, s.logits());
        }
        self.state(&s);
    }

    fn tree(&mut self, prompt: &[i32], steps: usize) {
        self.scenario("tree");
        let mut s = self.session(prompt);
        let mut token = self.e.argmax(&s).unwrap().0;
        for i in 0..steps {
            let (ids0, logits0) = self.e.draft_top(&mut s, token, 0, 8).unwrap();
            let (ids1, logits1) = self.e.draft_top(&mut s, ids0[0], 1, 8).unwrap();
            for j in 0..8 {
                let (a, b) = (logits0[j].to_bits(), logits1[j].to_bits());
                self.line("top", j, format_args!("{} {a:08x} {} {b:08x}", ids0[j], ids1[j]));
            }
            let (tree, last) = match i % 3 {
                0 => (Tree::Chain, ids1[1]),
                1 => (Tree::SecondFirstDraft, ids0[1]),
                _ => (Tree::SecondSecondDraft, ids1[1]),
            };
            let rows = [token, ids0[0], ids1[0], last];
            self.e.verify(&mut [&mut s], &[&rows], None, tree).unwrap();
            self.step_rows("verified", 4);
            let best = self.best(4);
            let accept = if i % 4 == 0 { i % 3 } else { 3 };
            self.e.accept_tree(&mut s, accept).unwrap();
            token = best[accept];
        }
        self.state(&s);
    }

    fn batch(&mut self, ids: &[i32], steps: usize) {
        self.scenario("batch");
        let mut sessions = [100, 2046, 2500].map(|n| self.session(&ids[n..2 * n]));
        for _ in 0..steps {
            let next: Vec<i32> = sessions.iter().map(|s| self.e.argmax(s).unwrap().0).collect();
            self.e.decode(&mut sessions.each_mut(), &next).unwrap();
            for (l, s) in sessions.iter().enumerate() {
                self.line("token", l, next[l]);
                self.hash("logits", l, s.logits());
            }
        }
        let parts = [&ids[7..8], &ids[20..23], &ids[40..44]];
        self.e.verify(&mut sessions.each_mut(), &parts, None, Tree::Chain).unwrap();
        self.step_rows("verified", 8);
        let refused = self.e.decode(&mut sessions.each_mut(), &[1, 1, 1]);
        assert!(matches!(refused, Err(Error::Invalid(_))));
        for (l, keep) in [(2, 2), (0, 1), (1, 3)] {
            self.e.accept(&mut sessions[l], keep).unwrap();
        }
        self.e.verify(&mut sessions.each_mut(), &parts, Some(0.0), Tree::Chain).unwrap();
        self.step_rows("screened", 8);
        for (l, keep) in [(1, 1), (2, 4), (0, 1)] {
            self.e.accept(&mut sessions[l], keep).unwrap();
        }
        for s in &sessions {
            self.state(s);
        }
    }

    /// A pass that captures states, with another session's steps in its
    /// pauses, which must not change it.
    fn capture(&mut self, prompt: &[i32]) {
        self.scenario("captures");
        let mut other = self.session(&prompt[..64]);
        let mut s = self.e.new_session().unwrap();
        let checkpoints = &[1, 1000, 2049, 4999];
        assert_eq!(self.e.pass_rows(prompt.len()), prompt.len(), "no memory for a wide pass");
        let plan = Prefill { tokens: prompt, logits: true, groups: 4, checkpoints };
        let mut progress = self.e.begin_prefill(&mut s, plan, PassCall::default()).unwrap();
        let mut pauses = 0;
        let captured: Checkpoints = loop {
            match progress {
                Progress::Done(captured) => break captured.unwrap(),
                Progress::Paused => {
                    pauses += 1;
                    assert!(s.paused());
                    self.e.decode(&mut [&mut other], &[7]).unwrap();
                    let refused = self.e.decode(&mut [&mut s], &[7]);
                    assert!(matches!(refused, Err(Error::Invalid(_))));
                    progress = self.e.resume_prefill(&mut s, PassCall::default()).unwrap();
                }
            }
        };
        assert_eq!(pauses, 3);
        for i in 0..checkpoints.len() {
            self.hash("captured logits", i, captured.logits(i));
            self.hash("captured hidden", i, captured.hidden(i));
            self.hash("captured state", i, captured.state(i));
            self.hash("captured conv", i, captured.conv(i));
        }
        self.e.return_checkpoints(captured);
        self.hash("prompt", 0, s.logits());
        self.state(&s);
    }

    fn input(&mut self, prompt: &[i32]) {
        self.scenario("input rows");
        const FIRST: usize = 10;
        const COUNT: usize = 50;
        let values: Vec<f32> =
            (0..COUNT * EMBD).map(|i| ((i * 7919 % 2003) as f32 - 1001.0) / 65_536.0).collect();
        let mut rows: DeviceBuffer<f32> = self.e.stream().alloc(values.len()).unwrap();
        self.e.stream().upload(&values, rows.as_mut_slice()).unwrap();
        let input = [InputRows { first: FIRST, count: COUNT, rows: rows.as_slice() }];
        let call = PassCall { cancelled: None, rows: &input };
        let mut s = self.e.new_session().unwrap();
        for (tokens, logits) in [(&prompt[..40], false), (&prompt[40..], true)] {
            let plan = Prefill { tokens, logits, groups: 1, checkpoints: &[] };
            self.e.begin_prefill(&mut s, plan, call).unwrap();
        }
        self.hash("prompt", 0, s.logits());
        self.state(&s);
    }

    fn long(&mut self, ids: &[i32]) {
        self.scenario("long");
        let mut s = self.session(&ids[..70_000]);
        self.hash("prompt", 0, s.logits());
        self.e.prefill(&mut s, &ids[70_000..70_700], true).unwrap();
        self.hash("prompt", 1, s.logits());
        self.greedy(&mut s, 6);
        self.e.verify(&mut [&mut s], &[&ids[70_700..70_708]], None, Tree::Chain).unwrap();
        self.step_rows("verified", 8);
        self.e.accept(&mut s, 5).unwrap();
        let pick = self.e.draft_greedy(&mut s, ids[70_705], 0).unwrap();
        self.line("draft", 0, pick.token);
        self.state(&s);
    }

    /// Compares the lines written since the last call with the C++ engine's
    /// of the same scenario.
    fn compare(&mut self, reference: &str) {
        let lines = std::mem::take(&mut self.out);
        let name = lines.lines().next().unwrap();
        let start = reference.lines().position(|line| line == name).expect("scenario");
        let expected = reference.lines().skip(start);
        let mut differing = Vec::new();
        for (i, (ours, theirs)) in lines.lines().zip(expected).enumerate() {
            if ours != theirs {
                differing.push(format!("line {i}: {ours:?}, C++ {theirs:?}"));
            }
        }
        assert!(
            differing.is_empty(),
            "{name}: {} of {} lines differ:\n{}",
            differing.len(),
            lines.lines().count(),
            differing[..differing.len().min(12)].join("\n")
        );
    }
}

fn check(reference: &str, run: impl FnOnce(&mut Dump<'_>, &[i32])) {
    let mut e = engine();
    let mut dump = Dump { e: &mut e, out: String::new() };
    run(&mut dump, &ids());
    dump.compare(&fixture(reference));
}

#[test]
fn every_row_of_a_pass_matches_cpp() {
    check("short.txt", |dump, ids| dump.every_row(&ids[..200]));
}

#[test]
fn greedy_steps_match_cpp() {
    check("short.txt", |dump, ids| dump.ar(&ids[..3000], 32));
}

#[test]
fn drafts_and_verifications_match_cpp() {
    check("short.txt", |dump, ids| dump.spec(&ids[500..2530], 18));
}

#[test]
fn branched_verifications_match_cpp() {
    check("short.txt", |dump, ids| dump.tree(&ids[900..2100], 12));
}

#[test]
fn batches_match_cpp() {
    check("short.txt", |dump, ids| dump.batch(ids, 6));
}

#[test]
fn captures_inside_a_wide_pass_match_cpp() {
    check("short.txt", |dump, ids| dump.capture(&ids[..5000]));
}

#[test]
fn input_rows_match_cpp() {
    check("short.txt", |dump, ids| dump.input(&ids[..300]));
}

#[test]
fn a_long_context_matches_cpp() {
    check("long.txt", |dump, ids| dump.long(ids));
}

/// A cancelled pass stops, and after a reset the session computes what a
/// new one does.
#[test]
fn a_cancelled_pass_leaves_a_session_to_reset() {
    let mut e = engine();
    let ids = ids();
    let mut s = e.new_session().unwrap();
    let polls = std::cell::Cell::new(0);
    let cancelled = || polls.replace(polls.get() + 1) == 4;
    let plan = Prefill { tokens: &ids[..256], logits: true, groups: 1, checkpoints: &[] };
    let call = PassCall { cancelled: Some(&cancelled), rows: &[] };
    assert_eq!(e.begin_prefill(&mut s, plan, call).err(), Some(Error::Cancelled));
    assert_eq!(polls.get(), 5);
    e.reset(&mut s).unwrap();
    let mut fresh = e.new_session().unwrap();
    for s in [&mut s, &mut fresh] {
        e.prefill(s, &ids[..256], true).unwrap();
    }
    assert_eq!(e.read_state(&s).unwrap(), e.read_state(&fresh).unwrap());
    let logits = |s: &Session| {
        let mut host = vec![0f32; VOCAB];
        e.stream().download(s.logits(), &mut host).unwrap();
        host
    };
    assert_eq!(logits(&s), logits(&fresh));
}
