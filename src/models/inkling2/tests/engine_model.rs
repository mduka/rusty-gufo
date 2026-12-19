//! The engine on the released GGUF against the C++ build, and the
//! invariants the C++ engine promises:
//!
//! - `greedy_tokens_match_the_cpp_build`: a prompt prefilled, then greedy
//!   steps; the tokens must equal those the C++ engine produced for the same
//!   prompt (fixture `GUFO_INKLING2_GREEDY`, see [`Greedy`]).
//! - `oracle_dumps_match_the_cpp_build`: the teacher-forced dumps of Gufo's
//!   `tests/oracle/oracle.cpp` (`I2OR` v1: per position the log-sum-exp of
//!   the soft-capped logits, the top-64 ids and logits and the logits at the
//!   reference's ids) of a prefill and of one-token decodes (`--single`),
//!   from the directory `GUFO_INKLING2_ORACLE` (see [`oracle_dir`]); with
//!   the C++ `--tap` file, the first row after each visit too.
//! - Without a C++ fixture: a batched decode step gives each session the
//!   tokens of its own steps, a verification's rows the logits of decode
//!   steps, and a cancelled prefill stops (also one paused between layer
//!   groups, which a reset releases too).
//!
//! `cargo test --profile gpu-test -p gufo-inkling2 --features gpu,models
//! --test engine_model`, with `GUFO_INKLING2_MODEL` naming the GGUF. A
//! missing model, device or fixture fails: none of them is a pass.

#![cfg(all(feature = "gpu", feature = "models"))]
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard, OnceLock};
use std::time::Instant;

use gufo_hip::MappedFile;
use gufo_inkling2::engine::{Engine, Error, ForwardProgress, PassCall, Session};
use gufo_inkling2::text::tokenizer::Tokenizer;

/// Context of the test sessions.
const CONTEXT: u32 = 8192;
/// Greedy tokens of the batch and verification checks.
const STEPS: usize = 16;
const TEXT: &str = "The lighthouse keeper counted the ships that passed each night, \
     writing their names in a ledger that nobody else ever read. One winter";

fn model_path() -> PathBuf {
    std::env::var_os("GUFO_INKLING2_MODEL").filter(|p| !p.is_empty()).map(PathBuf::from).expect(
        "GUFO_INKLING2_MODEL must name the Inkling 2 Mini GGUF: the gpu,models features run \
         the engine on it",
    )
}

/// The engine, loaded once per test binary.
fn engine() -> MutexGuard<'static, Engine> {
    static ENGINE: OnceLock<Mutex<Engine>> = OnceLock::new();
    ENGINE
        .get_or_init(|| {
            let path = model_path();
            let start = Instant::now();
            let file = MappedFile::open(&path)
                .unwrap_or_else(|e| panic!("{}: cannot open: {e}", path.display()));
            let engine = Engine::create(file, CONTEXT)
                .unwrap_or_else(|e| panic!("{}: engine: {e}", path.display()));
            eprintln!(
                "loaded {:.1} GiB in {:.1} s",
                engine.weight_bytes() as f64 / f64::from(1u32 << 30),
                start.elapsed().as_secs_f64()
            );
            Mutex::new(engine)
        })
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn prompt() -> Vec<i32> {
    let tok = Tokenizer::from_gguf_path(&model_path()).expect("tokenizer");
    tok.encode(TEXT.as_bytes(), false).into_iter().map(|t| t as i32).collect()
}

/// The first index of the largest value (the C++ fixtures' and
/// `RowsArgmax`'s tie rule).
fn argmax(row: &[f32]) -> i32 {
    let mut best = 0;
    for (i, &v) in row.iter().enumerate() {
        if v > row[best] {
            best = i;
        }
    }
    best as i32
}

fn prefill(e: &mut Engine, tokens: &[i32]) -> Session {
    let mut s = e.new_session().expect("session");
    e.forward(&mut s, tokens, None, None, &[], &[], None).expect("prefill");
    s
}

/// `n` greedy tokens after the prompt: the first from the prefill's host
/// logits, then [`Engine::step`]'s device argmax.
fn greedy(e: &mut Engine, s: &mut Session, n: usize) -> Vec<i32> {
    let mut out = vec![argmax(e.logits(s).expect("logits"))];
    while out.len() < n {
        let next = e.step(s, *out.last().unwrap()).expect("step");
        out.push(next);
    }
    out
}

/// A greedy fixture recorded from the C++ engine, a text file of two lines:
/// `prompt <ids...>` and `greedy <ids...>` (the first greedy token is the
/// argmax of the prefill's logits, each later one the argmax after a
/// one-token step of the previous one). `#` lines are comments.
struct Greedy {
    prompt: Vec<i32>,
    greedy: Vec<i32>,
}

fn read_greedy(path: &Path) -> Greedy {
    let text = std::fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("{}: cannot read the greedy fixture: {e}", path.display()));
    let mut prompt = None;
    let mut greedy = None;
    for line in text.lines().filter(|l| !l.trim_start().starts_with('#')) {
        let mut words = line.split_whitespace();
        let key = words.next();
        let ids: Vec<i32> = words.map(|w| w.parse().expect("token id")).collect();
        match key {
            Some("prompt") => prompt = Some(ids),
            Some("greedy") => greedy = Some(ids),
            _ => {}
        }
    }
    Greedy {
        prompt: prompt.expect("fixture prompt line"),
        greedy: greedy.expect("fixture greedy line"),
    }
}

#[test]
fn greedy_tokens_match_the_cpp_build() {
    let path = std::env::var_os("GUFO_INKLING2_GREEDY")
        .map(PathBuf::from)
        .expect("GUFO_INKLING2_GREEDY must name the greedy fixture recorded from the C++ engine");
    let fixture = read_greedy(&path);
    let mut e = engine();
    let mut s = prefill(&mut e, &fixture.prompt);
    let ours = greedy(&mut e, &mut s, fixture.greedy.len());
    let first = ours.iter().zip(&fixture.greedy).position(|(a, b)| a != b);
    assert!(
        first.is_none(),
        "greedy tokens differ from step {first:?}:\n ours {ours:?}\n C++ {:?}",
        fixture.greedy
    );
}

#[test]
fn batched_steps_give_each_session_its_own_tokens() {
    let mut e = engine();
    if !e.batch_capable() {
        eprintln!("the model is not batch capable: decode_batch runs the sessions one by one");
    }
    let base = prompt();
    let prompts = [base.clone(), base[..base.len() - 5].to_vec(), base[3..].to_vec()];
    let mut alone = Vec::new();
    for p in &prompts {
        let mut s = prefill(&mut e, p);
        alone.push(greedy(&mut e, &mut s, STEPS));
    }
    let mut sessions: Vec<Session> = prompts.iter().map(|p| prefill(&mut e, p)).collect();
    let mut tokens: Vec<i32> =
        sessions.iter_mut().map(|s| argmax(e.logits(s).expect("logits"))).collect();
    let mut together = vec![vec![]; prompts.len()];
    for step in 0..STEPS {
        for (row, &t) in together.iter_mut().zip(&tokens) {
            row.push(t);
        }
        if step + 1 == STEPS {
            break;
        }
        let mut refs: Vec<&mut Session> = sessions.iter_mut().collect();
        let mut next = vec![0i32; refs.len()];
        let host = vec![false; refs.len()];
        e.decode_batch_rows(&mut refs, &tokens, &host, &mut next, None, None).expect("batch step");
        tokens = next;
    }
    assert_eq!(together, alone, "batched decode differs from single-session decode");
}

#[test]
fn verification_rows_match_decode_steps() {
    let mut e = engine();
    let base = prompt();
    let mut s = prefill(&mut e, &base);
    let reference = greedy(&mut e, &mut s, STEPS);
    // Verify the greedy continuation in one step: row j's argmax is the
    // token decode produced after it.
    let mut v = prefill(&mut e, &base);
    let width = STEPS - 1;
    assert!(e.verify_rows(&v) >= width);
    let mut rows = vec![0i32; width];
    e.verify(&mut v, &reference[..width], true, Some(&mut rows), None).expect("verify");
    assert_eq!(rows, reference[1..=width], "verification argmax differs from decode");
    let vocab = e.config().n_vocab_text as usize;
    let logits = e.step_rows(width).expect("rows").to_vec();
    // Keep half; the next decode continues as the greedy run did.
    let keep = width / 2;
    e.commit_verify(&mut v, keep, &logits[..keep * vocab]).expect("commit");
    assert_eq!(v.position(), base.len() + keep);
    let after = greedy(&mut e, &mut v, 2);
    assert_eq!(after[0], reference[keep], "the kept frontier's logits");
    assert_eq!(after[1], reference[keep + 1], "the step after a commit");
}

#[test]
fn a_cancelled_prefill_stops() {
    let mut e = engine();
    let tokens = prompt();
    let mut s = e.new_session().expect("session");
    let checks = std::cell::Cell::new(0);
    let cancelled = || {
        checks.set(checks.get() + 1);
        checks.get() > 3
    };
    let r = e.forward(&mut s, &tokens, None, Some(&cancelled), &[], &[], None);
    assert_eq!(r.err(), Some(Error::Cancelled));
    e.reset(&mut s).expect("reset");
    e.forward(&mut s, &tokens, None, None, &[], &[], None).expect("prefill after a cancel");

    // A pass paused between layer groups: the session takes no other work;
    // a cancellation at its resume stops it, and so does a reset.
    for cancel in [true, false] {
        e.reset(&mut s).expect("reset");
        let progress =
            e.begin_forward(&mut s, &tokens, 4, &[], false, PassCall::default()).expect("begin");
        assert!(matches!(progress, ForwardProgress::Paused), "a 4-group pass did not pause");
        assert!(s.paused());
        assert!(e.decode(&mut s, tokens[0]).is_err(), "a paused session decoded");
        if cancel {
            let stop = || true;
            let call = PassCall { cancelled: Some(&stop), ..PassCall::default() };
            assert_eq!(e.resume_forward(&mut s, call).err(), Some(Error::Cancelled));
            assert!(!s.paused(), "a cancelled pass stays paused");
        } else {
            assert!(e.release_pass(&mut s), "no paused pass to release");
        }
        e.reset(&mut s).expect("reset");
        e.forward(&mut s, &tokens, None, None, &[], &[], None).expect("prefill after a stop");
    }
}

/// The oracle directory: `ids.bin` (the C++ oracle's `--ids-out`),
/// `prefill.bin` (its dump of one forward), and optionally `single.bin`
/// (`--single`: one-token decodes) and `tap.bin` (`--tap`).
fn oracle_dir() -> PathBuf {
    std::env::var_os("GUFO_INKLING2_ORACLE").map(PathBuf::from).expect(
        "GUFO_INKLING2_ORACLE must name a directory with the C++ oracle's ids.bin and \
         prefill.bin",
    )
}

const TOP: usize = 64;

/// One position of an `I2OR` dump.
#[derive(Debug, Clone, PartialEq)]
struct Record {
    lse: f32,
    ids: Vec<i32>,
    logits: Vec<f32>,
    at_ref: Vec<f32>,
}

fn read_dump(path: &Path) -> Vec<Record> {
    let raw = std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    assert!(raw.len() >= 16 && &raw[..4] == b"I2OR", "{}: not an I2OR dump", path.display());
    let word = |at: usize| u32::from_le_bytes(raw[at..at + 4].try_into().unwrap());
    let (n, top) = (word(8) as usize, word(12) as usize);
    assert_eq!(top, TOP);
    let rec = 4 + top * 12;
    assert!(raw.len() >= 16 + n * rec, "{}: truncated", path.display());
    let f = |at: usize| f32::from_le_bytes(raw[at..at + 4].try_into().unwrap());
    (0..n)
        .map(|p| {
            let b = 16 + p * rec;
            Record {
                lse: f(b),
                ids: (0..top).map(|i| word(b + 4 + 4 * i) as i32).collect(),
                logits: (0..top).map(|i| f(b + 4 + 4 * top + 4 * i)).collect(),
                at_ref: (0..top).map(|i| f(b + 4 + 8 * top + 4 * i)).collect(),
            }
        })
        .collect()
}

/// The oracle's record of one row (`sink` of oracle.cpp), with the
/// reference's ids.
fn record(row: &[f32], reference: &Record) -> Record {
    let mx = row.iter().fold(-1e30f64, |m, &v| m.max(f64::from(v)));
    let sum: f64 = row.iter().map(|&v| (f64::from(v) - mx).exp()).sum();
    let lse = (mx + sum.ln()) as f32;
    let mut order: Vec<usize> = (0..row.len()).collect();
    order.sort_by(|&x, &y| row[y].total_cmp(&row[x]).then(x.cmp(&y)));
    order.truncate(TOP);
    Record {
        lse,
        ids: order.iter().map(|&i| i as i32).collect(),
        logits: order.iter().map(|&i| row[i]).collect(),
        at_ref: reference.ids.iter().map(|&i| row[i as usize]).collect(),
    }
}

fn compare(what: &str, ours: &[Record], cpp: &[Record]) {
    assert_eq!(ours.len(), cpp.len(), "{what}: positions");
    let mut max_diff = 0f32;
    let mut order_diffs = 0;
    for (p, (a, b)) in ours.iter().zip(cpp).enumerate() {
        assert_eq!(a.ids[0], b.ids[0], "{what}: the top token differs at position {p}");
        if a.ids != b.ids {
            order_diffs += 1;
        }
        for (x, y) in a.at_ref.iter().zip(&b.logits) {
            max_diff = max_diff.max((x - y).abs());
        }
    }
    eprintln!(
        "{what}: {} positions, top-64 orders differ at {order_diffs}, max |logit diff| {max_diff}",
        ours.len()
    );
    // The same launches give the same bits.
    assert_eq!(max_diff, 0.0, "{what}: logits differ from the C++ build");
    assert_eq!(order_diffs, 0, "{what}: top-64 orders differ from the C++ build");
}

#[test]
fn oracle_dumps_match_the_cpp_build() {
    let dir = oracle_dir();
    let raw = std::fs::read(dir.join("ids.bin")).expect("ids.bin");
    let ids: Vec<i32> = raw.as_chunks::<4>().0.iter().map(|w| i32::from_le_bytes(*w)).collect();
    let cpp = read_dump(&dir.join("prefill.bin"));
    assert!(cpp.len() >= ids.len(), "the dump has fewer positions than ids.bin");
    let mut e = engine();
    assert!(ids.len() + 16 <= CONTEXT as usize, "ids.bin is longer than the test context");

    // The first row after each visit (oracle.cpp's --tap).
    let taps = std::sync::Arc::new(Mutex::new(Vec::<Vec<f32>>::new()));
    let sink_taps = std::sync::Arc::clone(&taps);
    e.set_tap(Some(Box::new(move |_, _, row: &[f32]| {
        let mut t = sink_taps.lock().unwrap();
        if t.len() < 48 {
            t.push(row.to_vec());
        }
    })));
    let mut s = e.new_session().expect("session");
    let vocab = e.config().n_vocab_text as usize;
    let mut ours = Vec::new();
    let mut sink = |first: usize, count: usize, data: &[f32]| {
        for r in 0..count {
            ours.push(record(&data[r * vocab..(r + 1) * vocab], &cpp[first + r]));
        }
    };
    e.forward(&mut s, &ids, Some(&mut sink), None, &[], &[], None).expect("forward");
    e.set_tap(None);
    compare("prefill", &ours, &cpp[..ids.len()]);

    let tap_path = dir.join("tap.bin");
    if tap_path.exists() {
        let raw = std::fs::read(&tap_path).unwrap();
        let cpp_taps: Vec<f32> =
            raw.as_chunks::<4>().0.iter().map(|w| f32::from_le_bytes(*w)).collect();
        let ours: Vec<f32> = taps.lock().unwrap().concat();
        assert_eq!(ours.len(), cpp_taps.len(), "tap rows");
        let first = ours.iter().zip(&cpp_taps).position(|(a, b)| a.to_bits() != b.to_bits());
        assert!(first.is_none(), "visit taps differ from visit {:?}", first.map(|i| i / 2304));
    }

    let single = dir.join("single.bin");
    if single.exists() {
        let cpp = read_dump(&single);
        let mut s = e.new_session().expect("session");
        let mut ours = Vec::new();
        for (i, &t) in ids.iter().enumerate() {
            e.decode(&mut s, t).expect("decode");
            ours.push(record(e.logits(&mut s).expect("logits"), &cpp[i]));
        }
        compare("single", &ours, &cpp[..ids.len()]);
    }
}
