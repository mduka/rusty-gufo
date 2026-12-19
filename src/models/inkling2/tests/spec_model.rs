//! Speculative verification and the drafter against one-token decoding
//! (Gufo v0.39.0's `src/models/inkling2/tests/spec/spec_test.cpp`, parts 1
//! to 4):
//!
//! 1. `verification_rows_equal_one_token_decoding`: a reference session
//!    decodes [`TOKENS`] greedy tokens one at a time. Another replays them
//!    through [`Engine::verify`] in steps of 2 to 64 rows whose proposals are
//!    the reference tokens with one corrupted per step, and keeps the rows up
//!    to it ([`Engine::commit_verify`]). Every kept row's logits, and those
//!    of a one-token decode after the last commit, must equal the
//!    reference's byte for byte.
//! 2. `drafted_speculative_decoding_equals_plain_decoding`: greedy
//!    speculative decoding of a real chat prompt with the drafter's
//!    proposals must produce plain decoding's tokens and keep at least
//!    [`MIN_ACCEPTANCE`] of the proposals; and
//!    `proposals_of_several_sessions_equal_lone_proposals`: one drafter pass
//!    for several sessions ([`Engine::propose_batch`]) gives each the drafts
//!    and probabilities of its lone [`Engine::propose`].
//! 3. `batched_decode_and_verification_equal_lone_decoding`: several
//!    sessions at different positions (different attention buckets) in one
//!    step: [`Engine::decode_batch`], and [`Engine::verify_batch`] with mixed
//!    widths and corruptions; every kept row must equal that session's lone
//!    one-token decode byte for byte.
//! 4. `decoding_in_the_pauses_of_a_layered_prefill`: with the captured
//!    graphs dropped (so the batch graphs are captured between the groups,
//!    as on the C++ test's fresh engine), sessions decode in the pauses of
//!    another session's prefill split into 12 layer groups, in
//!    [`Engine::decode_batch`] batches of 2 to [`MAX_DECODE_BATCH`] - 1 and
//!    in batched verification. The prefill's logits must equal an unsplit
//!    prefill's, and every decoded row the session's lone decode, byte for
//!    byte.
//! 5. `generic_expert_prefill_equals_regenerated_loop_messages` (Gufo
//!    v0.42.0's `--generic-loop`, #1534; ignored): on a copy of
//!    Inkling-2-Mini-UD-Q4_K_XL whose blocks 10 and 20 exchanged the GGUF
//!    names of their `ffn_down_exps.weight` (block 10's
//!    `ffn_down_exps.scale` renamed to block 20's), core layer 10 takes the
//!    generic expert kernels. A prefill paused after every visit mixes the
//!    next layer's messages again at each resume; an unpaused one mixes
//!    them beside the generic experts, and its logits must be the same
//!    bytes. `GUFO_INKLING2_GENERIC_LOOP_MODEL` names the copy; run it
//!    alone with `--ignored`, as it loads its own engine.
//!
//! `cargo test --profile gpu-test -p gufo-inkling2 --features gpu,models
//! --test spec_model`, with `GUFO_INKLING2_MODEL` naming the GGUF and
//! `GUFO_INKLING2_DFLASH_MODEL` the DFlash2 draft GGUF, which attaches at
//! the load, before any session, as the C++ test's `--draft` (parts 1 and 3
//! then run with the drafter's context too). A missing model
//! or device fails: none of them is a pass.

#![cfg(all(feature = "gpu", feature = "models"))]
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard, OnceLock};
use std::time::Instant;

use gufo_hip::MappedFile;
use gufo_inkling2::engine::{
    Engine, ForwardProgress, MAX_BATCH_VERIFY_ROWS, MAX_DECODE_BATCH, PassCall, ProposeRequest,
    Session,
};
use gufo_inkling2::text::chat_template::{Message, Prefix, RenderOptions, render_and_tokenize};
use gufo_inkling2::text::tokenizer::Tokenizer;

/// Context of the test sessions (the C++ test's `Engine::Create(.., 8192)`).
const CONTEXT: u32 = 8192;
/// Prompt tokens (`--prompt`).
const PROMPT: usize = 600;
/// Greedy tokens checked (`--tokens`).
const TOKENS: usize = 48;
/// Share of the proposals speculative decoding must keep
/// (`--min-acceptance`; 63.5% on the C++ test's prompt with UD-Q4_K_XL).
const MIN_ACCEPTANCE: f64 = 0.2;

fn model_path() -> PathBuf {
    std::env::var_os("GUFO_INKLING2_MODEL").filter(|p| !p.is_empty()).map(PathBuf::from).expect(
        "GUFO_INKLING2_MODEL must name the Inkling 2 Mini GGUF: the gpu,models features run \
         the engine on it",
    )
}

fn draft_path() -> Option<PathBuf> {
    std::env::var_os("GUFO_INKLING2_DFLASH_MODEL").filter(|p| !p.is_empty()).map(PathBuf::from)
}

/// The drafter's GGUF, which the drafter tests need.
fn require_draft() -> PathBuf {
    draft_path().expect(
        "GUFO_INKLING2_DFLASH_MODEL must name the DFlash2 draft GGUF: the drafter checks run \
         on it",
    )
}

/// The engine, loaded once per test binary, with the drafter attached
/// before any session when `GUFO_INKLING2_DFLASH_MODEL` names one.
fn engine() -> MutexGuard<'static, Engine> {
    static ENGINE: OnceLock<Mutex<Engine>> = OnceLock::new();
    ENGINE
        .get_or_init(|| {
            let path = model_path();
            let start = Instant::now();
            let file = MappedFile::open(&path)
                .unwrap_or_else(|e| panic!("{}: cannot open: {e}", path.display()));
            let mut engine = Engine::create(file, CONTEXT)
                .unwrap_or_else(|e| panic!("{}: engine: {e}", path.display()));
            if let Some(draft) = draft_path() {
                engine
                    .attach_drafter(&draft)
                    .unwrap_or_else(|e| panic!("{}: drafter: {e}", draft.display()));
            }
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

/// The C++ test's filler prompt (without `--ids`).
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

/// Byte-for-byte equality of two logits rows (`memcmp`).
fn same(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

/// The C++ test's linear congruential generator step.
fn lcg(rng: &mut u32) -> u32 {
    *rng = rng.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
    *rng
}

fn prefill(e: &mut Engine, tokens: &[i32]) -> Session {
    let mut s = e.new_session().expect("session");
    e.forward(&mut s, tokens, None, None, &[], &[], None).expect("prefill");
    s
}

fn logits(e: &Engine, s: &mut Session) -> Vec<f32> {
    e.logits(s).expect("logits").to_vec()
}

/// `n` greedy tokens decoded one at a time after `prompt`, and the logits
/// of each decode step: `tokens[0]` is the prefill's argmax, `logits[i]`
/// those after decoding `tokens[i]`.
fn reference(e: &mut Engine, prompt: &[i32], n: usize) -> (Vec<i32>, Vec<Vec<f32>>) {
    let mut s = prefill(e, prompt);
    let mut tokens = vec![argmax(e.logits(&mut s).expect("logits"))];
    let mut rows = Vec::with_capacity(n);
    for _ in 0..n {
        e.decode(&mut s, *tokens.last().unwrap()).expect("decode");
        let row = logits(e, &mut s);
        tokens.push(argmax(&row));
        rows.push(row);
    }
    (tokens, rows)
}

#[test]
fn verification_rows_equal_one_token_decoding() {
    let mut e = engine();
    let p = filler_prompt();
    let v = e.config().n_vocab_text as usize;
    let (want, lg) = reference(&mut e, &p, TOKENS + 64);
    let mut failures = Vec::new();
    // 2 to 8 rows (a draft cycle), and the wide copy steps (int8 WMMA
    // projections, grouped experts, chunked attention)
    for r in [2usize, 3, 4, 5, 6, 7, 8, 9, 16, 33, 64] {
        let mut sp = prefill(&mut e, &p);
        let mut rng = 12_345u32 + r as u32;
        let (mut rows, mut bad) = (0, 0);
        let mut i = 0;
        while i < TOKENS {
            let n = r.min(e.verify_rows(&sp));
            let mut t = want[i..i + n].to_vec();
            lcg(&mut rng);
            let wrong = if n > 1 { 1 + (rng >> 8) as usize % n } else { n };
            if wrong < n {
                t[wrong] = (t[wrong] + 1) % v as i32;
            }
            e.verify(&mut sp, &t, true, None, None).expect("verify");
            let out = e.step_rows(n).expect("rows").to_vec();
            for j in 0..wrong {
                rows += 1;
                bad += usize::from(!same(&out[j * v..(j + 1) * v], &lg[i + j]));
            }
            e.commit_verify(&mut sp, wrong, &out).expect("commit");
            i += wrong;
        }
        e.decode(&mut sp, want[i]).expect("decode");
        rows += 1;
        bad += usize::from(!same(&logits(&e, &mut sp), &lg[i]));
        eprintln!("verify R={r}: {rows} rows, {bad} mismatched");
        if bad != 0 {
            failures.push(r);
        }
    }
    assert!(failures.is_empty(), "verification widths {failures:?} differ from one-token decoding");
}

#[test]
fn batched_decode_and_verification_equal_lone_decoding() {
    let mut e = engine();
    let ids = filler_prompt();
    let v = e.config().n_vocab_text as usize;
    // Session 0 is the filler prompt; the others are longer filler prompts.
    const S: usize = 4;
    let lens = [PROMPT, PROMPT + 1700, PROMPT + 3900, PROMPT + 900];
    let mut pr = Vec::with_capacity(S);
    let mut wt = Vec::with_capacity(S);
    let mut rl = Vec::with_capacity(S);
    for (g, &len) in lens.iter().enumerate() {
        let mut p = ids.clone();
        p.extend((PROMPT..len).map(|i| 2000 + ((i * 104_729 + g * 31) % 60_000) as i32));
        let (tokens, rows) = reference(&mut e, &p, TOKENS + 8);
        pr.push(p);
        wt.push(tokens);
        rl.push(rows);
    }

    // plain batched decode
    {
        let mut ss: Vec<Session> = pr.iter().map(|p| prefill(&mut e, p)).collect();
        let (mut rows, mut bad) = (0, 0);
        for i in 0..12 {
            let t: Vec<i32> = wt.iter().map(|w| w[i]).collect();
            let mut sp: Vec<&mut Session> = ss.iter_mut().collect();
            e.decode_batch(&mut sp, &t, None).expect("decode batch");
            for (g, s) in ss.iter_mut().enumerate() {
                rows += 1;
                bad += usize::from(!same(&logits(&e, s), &rl[g][i]));
            }
        }
        eprintln!("decode batch: {rows} rows, {bad} mismatched");
        assert_eq!(bad, 0, "batched decode differs from lone decoding");
    }

    // batched verification, widths and corruptions per session
    let mut ss: Vec<Session> = pr.iter().map(|p| prefill(&mut e, p)).collect();
    let mut rng = 777u32;
    let mut at = [0usize; S];
    let (mut rows, mut bad, mut steps) = (0, 0, 0);
    while at.iter().copied().min().unwrap_or(TOKENS) < TOKENS {
        let mut who = Vec::new();
        let mut cnt = Vec::new();
        let mut wrong = Vec::new();
        let mut t = Vec::new();
        let mut total = 0;
        for g in 0..S {
            lcg(&mut rng);
            if at[g] >= TOKENS || rng >> 28 == 0 {
                continue; // sometimes a session sits a step out
            }
            let room = MAX_BATCH_VERIFY_ROWS - total;
            if room == 0 {
                break;
            }
            lcg(&mut rng);
            let n = (1 + (rng >> 8) as usize % 4).min(room).min(e.verify_rows(&ss[g]));
            lcg(&mut rng);
            let w = if n > 1 { 1 + (rng >> 8) as usize % n } else { n };
            for j in 0..n {
                let token = wt[g][at[g] + j];
                t.push(if j == w { (token + 1) % v as i32 } else { token });
            }
            who.push(g);
            cnt.push(n);
            wrong.push(w);
            total += n;
        }
        if who.is_empty() {
            continue;
        }
        let mut sp: Vec<&mut Session> =
            ss.iter_mut().enumerate().filter(|(g, _)| who.contains(g)).map(|(_, s)| s).collect();
        e.verify_batch(&mut sp, &cnt, &t, true, None, None, None).expect("verify batch");
        let out = e.step_rows(total).expect("rows").to_vec();
        steps += 1;
        let mut r0 = 0;
        for (k, &g) in who.iter().enumerate() {
            for j in 0..wrong[k] {
                rows += 1;
                bad += usize::from(!same(&out[(r0 + j) * v..(r0 + j + 1) * v], &rl[g][at[g] + j]));
            }
            r0 += cnt[k];
        }
        // the device copy for the first session, host rows for the others
        let mut r0 = 0;
        for (k, s) in sp.iter_mut().enumerate() {
            let mine = &out[r0 * v..(r0 + cnt[k]) * v];
            e.commit_verify(s, wrong[k], if k == 0 { &[] } else { mine }).expect("commit");
            at[who[k]] += wrong[k];
            r0 += cnt[k];
        }
    }
    for (g, s) in ss.iter_mut().enumerate() {
        e.decode(s, wt[g][at[g]]).expect("decode");
        rows += 1;
        bad += usize::from(!same(&logits(&e, s), &rl[g][at[g]]));
    }
    eprintln!("verify batch: {steps} steps, {rows} rows, {bad} mismatched");
    assert_eq!(bad, 0, "batched verification differs from lone decoding");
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

#[test]
fn drafted_speculative_decoding_equals_plain_decoding() {
    require_draft();
    let mut e = engine();
    assert!(e.has_drafter(), "the drafter did not attach");
    let v = e.config().n_vocab_text as usize;
    let chat = chat_prompt();
    let (want, _) = reference(&mut e, &chat, TOKENS + 7);
    let mut sp = prefill(&mut e, &chat);
    let mut got = vec![argmax(e.logits(&mut sp).expect("logits"))];
    let (mut drafted, mut accepted) = (0usize, 0usize);
    while got.len() < TOKENS {
        let mut d = [0i32; 8];
        let mut n = 0;
        if e.draft_ready(&sp) {
            n = 7.min(e.verify_rows(&sp) - 1);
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
    let n = got.len().min(TOKENS + 8);
    let equal = got.iter().zip(&want).take(n).take_while(|(a, b)| a == b).count();
    let rate = if drafted > 0 { accepted as f64 / drafted as f64 } else { 0.0 };
    eprintln!(
        "draft: {n} tokens, {equal} equal to plain decoding, {accepted} of {drafted} proposals \
         accepted ({:.1}%, at least {:.1}% required)",
        100.0 * rate,
        100.0 * MIN_ACCEPTANCE
    );
    assert_eq!(equal, n, "speculative decoding differs from plain decoding");
    assert!(rate >= MIN_ACCEPTANCE, "too few proposals accepted");
}

#[test]
fn proposals_of_several_sessions_equal_lone_proposals() {
    require_draft();
    let mut e = engine();
    assert!(e.has_drafter(), "the drafter did not attach");
    let ids = filler_prompt();
    let mut ss = Vec::new();
    let mut anchors = Vec::new();
    for g in 0..3 {
        let mut q = ids.clone();
        q.extend((0..300 * g).map(|i| ids[i % ids.len()]));
        let mut s = prefill(&mut e, &q);
        anchors.push(argmax(e.logits(&mut s).expect("logits")));
        ss.push(s);
    }
    let mut solo = [[0i32; 8]; 3];
    let mut csolo = [[0f32; 8]; 3];
    let mut nsolo = [0usize; 3];
    for g in 0..3 {
        nsolo[g] = e
            .propose(&mut ss[g], anchors[g], 7, &mut solo[g], Some(&mut csolo[g]), None, None)
            .expect("propose");
    }
    let mut both = [[0i32; 8]; 3];
    let mut cboth = [[0f32; 8]; 3];
    let mut requests: Vec<ProposeRequest<'_>> = ss
        .iter_mut()
        .zip(&anchors)
        .zip(both.iter_mut().zip(cboth.iter_mut()))
        .map(|((session, &anchor), (out, confidence))| ProposeRequest {
            session,
            anchor,
            n: 7,
            out,
            confidence: Some(confidence),
            more: None,
            coupled: None,
            done: 0,
        })
        .collect();
    e.propose_batch(&mut requests).expect("propose batch");
    let done: Vec<usize> = requests.iter().map(|r| r.done).collect();
    drop(requests);
    let bad = (0..3)
        .filter(|&g| done[g] != nsolo[g] || solo[g] != both[g] || !same(&csolo[g], &cboth[g]))
        .count();
    eprintln!("propose batch: 3 sessions, {bad} differ from lone proposals");
    assert_eq!(bad, 0, "batched proposals differ from lone proposals");
}

#[test]
fn decoding_in_the_pauses_of_a_layered_prefill() {
    let mut e = engine();
    // The C++ test runs this part first, on the fresh engine: the batch
    // graphs are captured between the groups.
    e.drop_graphs();
    let ids = filler_prompt();
    let v = e.config().n_vocab_text as usize;
    const D: usize = MAX_DECODE_BATCH - 1;
    let mut dp = Vec::with_capacity(D);
    let mut ds = Vec::with_capacity(D);
    for g in 0..D {
        let mut p = ids.clone();
        p.extend((0..150 * g).map(|i| 3000 + ((i * 7907 + g * 13) % 40_000) as i32));
        ds.push(prefill(&mut e, &p));
        dp.push(p);
    }
    // the tokens each session decoded, and their logits
    let mut dt: Vec<Vec<i32>> = ds.iter_mut().map(|s| vec![argmax(&logits(&e, s))]).collect();
    let mut dl: Vec<Vec<Vec<f32>>> = vec![Vec::new(); D];
    let mut long_prompt = ids.clone();
    long_prompt.extend((ids.len()..5000).map(|i| 1500 + ((i * 6151) % 55_000) as i32));
    let mut round = 0usize;
    let mut verify_rows = 0usize;
    let mut rng = 4242u32;
    let mut pre = e.new_session().expect("session");
    let mut progress = e
        .begin_forward(&mut pre, &long_prompt, 12, &[], false, PassCall::default())
        .expect("layered prefill");
    while let ForwardProgress::Paused = progress {
        // widths 2 .. D, then a batched verification of up to 8 rows
        let w = 2 + round % (D - 1);
        {
            let t: Vec<i32> = dt[..w].iter().map(|t| *t.last().unwrap()).collect();
            let mut sp: Vec<&mut Session> = ds[..w].iter_mut().collect();
            e.decode_batch(&mut sp, &t, None).expect("decode batch");
        }
        for g in 0..w {
            let row = logits(&e, &mut ds[g]);
            dt[g].push(argmax(&row));
            dl[g].push(row);
        }
        if round % 3 == 2 {
            // two rows per session for four sessions, the second a guess
            // that may be wrong; keep the rows up to the first wrong guess
            let mut vt = Vec::with_capacity(8);
            for t in dt.iter().take(4) {
                lcg(&mut rng);
                vt.push(*t.last().unwrap());
                vt.push(1000 + ((rng >> 8) % 50_000) as i32);
            }
            {
                let mut vp: Vec<&mut Session> = ds[..4].iter_mut().collect();
                e.verify_batch(&mut vp, &[2; 4], &vt, true, None, None, None)
                    .expect("verify batch");
            }
            let vout = e.step_rows(8).expect("rows").to_vec();
            for (g, s) in ds[..4].iter_mut().enumerate() {
                let r0 = &vout[2 * g * v..(2 * g + 1) * v];
                let r1 = &vout[(2 * g + 1) * v..(2 * g + 2) * v];
                let second = argmax(r0) == vt[2 * g + 1];
                dl[g].push(r0.to_vec());
                dt[g].push(argmax(r0));
                if second {
                    dl[g].push(r1.to_vec());
                    dt[g].push(argmax(r1));
                }
                let keep = if second { 2 } else { 1 };
                verify_rows += keep;
                e.commit_verify(s, keep, &vout[2 * g * v..(2 * g + 2) * v]).expect("commit");
            }
        }
        round += 1;
        progress = e.resume_forward(&mut pre, PassCall::default()).expect("resumed prefill");
    }
    let yielded = logits(&e, &mut pre);
    let mut plain = prefill(&mut e, &long_prompt);
    let mut bad = usize::from(!same(&yielded, &logits(&e, &mut plain)));
    let mut rows = 0;
    for g in 0..D {
        let mut lone = prefill(&mut e, &dp[g]);
        for (i, want) in dl[g].iter().enumerate() {
            e.decode(&mut lone, dt[g][i]).expect("decode");
            rows += 1;
            bad += usize::from(!same(&logits(&e, &mut lone), want));
        }
    }
    eprintln!(
        "decode in prefill pauses: {round} pauses, {rows} decoded rows ({verify_rows} \
         verified), {bad} mismatched (prefill logits included)"
    );
    assert!(round > 0, "the layered prefill never paused");
    assert_eq!(bad, 0, "decoding in a layered prefill's pauses differs from decoding alone");
}

#[test]
#[ignore = "needs GUFO_INKLING2_GENERIC_LOOP_MODEL, a copy of the GGUF with a generic core expert \
            layer; loads its own engine"]
fn generic_expert_prefill_equals_regenerated_loop_messages() {
    let path = std::env::var_os("GUFO_INKLING2_GENERIC_LOOP_MODEL")
        .filter(|p| !p.is_empty())
        .map(PathBuf::from)
        .expect(
            "GUFO_INKLING2_GENERIC_LOOP_MODEL must name a copy of Inkling-2-Mini-UD-Q4_K_XL whose \
             blocks 10 and 20 exchanged their ffn_down_exps.weight names",
        );
    let file =
        MappedFile::open(&path).unwrap_or_else(|e| panic!("{}: cannot open: {e}", path.display()));
    let mut e =
        Engine::create(file, CONTEXT).unwrap_or_else(|e| panic!("{}: engine: {e}", path.display()));
    assert!(
        e.uses_generic_loop_messages(),
        "generic-loop requires a stock model with a generic expert before the final looped core \
         block"
    );
    let ids = filler_prompt();
    let mut plain = prefill(&mut e, &ids);
    // Pausing after each visit makes the resume mix the following layer's
    // messages again; an uninterrupted generic expert visit must mix them
    // as well.
    let mut reference = e.new_session().expect("session");
    let mut progress = e
        .begin_forward(&mut reference, &ids, 48, &[], false, PassCall::default())
        .expect("prefill paused after every visit");
    while let ForwardProgress::Paused = progress {
        progress = e.resume_forward(&mut reference, PassCall::default()).expect("resumed prefill");
    }
    let equal = same(&logits(&e, &mut plain), &logits(&e, &mut reference));
    eprintln!(
        "generic prefill vs regenerated loop messages: {}",
        if equal { "PASS" } else { "FAIL" }
    );
    assert!(equal, "a generic expert visit did not mix the next layer's loop messages");
}
