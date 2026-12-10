//! Accuracy against the f32 reference and the bit-exact guarantees (Gufo's
//! `tests/engine_test.cpp` with `--full`, as its CTest runs it; Gufo's
//! QUALITY.md, "Tolerances"):
//!
//! ```sh
//! GUFO_QWEN3_RERANKER_MODEL=<dir> cargo test --profile gpu-test \
//!     -p gufo-qwen3-reranker --features gpu,models --test engine
//! ```
//!
//! Each test loads the 1.2 GB checkpoint once per engine setting; the tests
//! of this file run one at a time (one large load at a time).

#![cfg(all(feature = "gpu", feature = "models"))]
#![allow(clippy::unwrap_used)]

mod common;

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use common::GoldenPair;
use gufo_qwen3_reranker::engine::{Engine, EngineOptions, Failure, PairScore};

/// Tolerances derived from a BF16 emulation of this engine.
const HARD_ABS: f64 = 0.15;
const MEAN_ABS: f64 = 0.030;
const P99_ABS: f64 = 0.10;
const LONG_ABS: f64 = 0.10;
const GAP: f64 = 0.15;
const TAU40: f64 = 0.98;
const LONG_TOKENS: usize = 1000;

/// One engine load at a time.
static LOADS: Mutex<()> = Mutex::new(());

fn engine(options: EngineOptions) -> Engine {
    Engine::create(&common::model_root(), options).unwrap()
}

fn bits(scores: &[PairScore]) -> Vec<u32> {
    scores.iter().map(|s| s.margin.to_bits()).collect()
}

fn run(engine: &mut Engine, seqs: &[Vec<u32>]) -> Vec<u32> {
    bits(&engine.score(seqs, None, 0).unwrap())
}

struct Set {
    name: &'static str,
    pairs: Vec<GoldenPair>,
    res: Vec<PairScore>,
}

impl Set {
    fn seqs(&self) -> Vec<Vec<u32>> {
        self.pairs.iter().map(|p| p.ids.clone()).collect()
    }
}

/// The accuracy and rank rules of QUALITY.md, "Tolerances".
fn evaluate(s: &Set) -> Vec<String> {
    let mut failures = Vec::new();
    let mut check = |ok: bool, what: String| {
        println!("{}  {what}", if ok { "PASS" } else { "FAIL" });
        if !ok {
            failures.push(what);
        }
    };
    let n = s.pairs.len();
    let d: Vec<f64> =
        (0..n).map(|i| (f64::from(s.res[i].margin) - s.pairs[i].margin).abs()).collect();
    let worst = (0..n).fold(0, |w, i| if d[i] > d[w] { i } else { w });
    let long: Vec<f64> =
        (0..n).filter(|&i| s.pairs[i].ids.len() >= LONG_TOKENS).map(|i| d[i]).collect();
    let mut sorted = d.clone();
    sorted.sort_by(f64::total_cmp);
    let p99 = sorted[(n - 1).min((0.99 * n as f64).ceil() as usize - 1)];
    let mean = d.iter().sum::<f64>() / n as f64;
    println!(
        "[{}] {n} pairs: |dmargin| mean {mean:.4} p99 {p99:.4} max {:.4} ({}, {} tok)",
        s.name,
        d[worst],
        s.pairs[worst].id,
        s.pairs[worst].ids.len()
    );
    check(d[worst] <= HARD_ABS, format!("{}: every pair within 0.15 of the fp32 margin", s.name));
    check(mean <= MEAN_ABS, format!("{}: mean |dmargin| <= 0.030", s.name));
    check(p99 <= P99_ABS, format!("{}: p99 |dmargin| <= 0.10", s.name));
    if !long.is_empty() {
        check(
            long.iter().all(|&x| x <= LONG_ABS),
            format!("{}: long pairs (>= 1,000 tokens) within 0.10", s.name),
        );
    }
    let mut by_q: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
    for (i, p) in s.pairs.iter().enumerate() {
        by_q.entry(&p.set).or_default().push(i);
    }
    let (mut gap_viol, mut top1_bad, mut topk_bad, mut tau_bad) = (0, 0, 0, 0);
    let r = |i: usize| s.pairs[i].margin;
    let e = |i: usize| f64::from(s.res[i].margin);
    for v in by_q.values() {
        let (mut c, mut dsc) = (0i64, 0i64);
        for a in 0..v.len() {
            for b in a + 1..v.len() {
                let (rd, ed) = (r(v[a]) - r(v[b]), e(v[a]) - e(v[b]));
                if rd.abs() > GAP && rd * ed <= 0.0 {
                    gap_viol += 1;
                }
                if rd * ed > 0.0 {
                    c += 1;
                } else if rd * ed < 0.0 {
                    dsc += 1;
                }
            }
        }
        let mut rord = v.clone();
        let mut eord = v.clone();
        rord.sort_by(|&a, &b| r(b).total_cmp(&r(a)));
        eord.sort_by(|&a, &b| e(b).total_cmp(&e(a)));
        if v.len() >= 2 {
            let tie = r(rord[0]) - r(rord[1]) < GAP;
            if !(eord[0] == rord[0] || (tie && eord[0] == rord[1])) {
                top1_bad += 1;
            }
        }
        for k in [5usize, 10] {
            if v.len() <= k {
                continue;
            }
            let rs: BTreeSet<usize> = rord[..k].iter().copied().collect();
            let es: BTreeSet<usize> = eord[..k].iter().copied().collect();
            let (kth, k1) = (r(rord[k - 1]), r(rord[k]));
            let far = |i: usize| (r(i) - kth).abs() > GAP && (r(i) - k1).abs() > GAP;
            topk_bad += rs.difference(&es).filter(|&&i| far(i)).count();
            topk_bad += es.difference(&rs).filter(|&&i| far(i)).count();
        }
        let tau = (c - dsc) as f64 / (c + dsc).max(1) as f64;
        if v.len() >= 40 && tau < TAU40 {
            tau_bad += 1;
        }
    }
    check(
        gap_viol == 0,
        format!("{}: pairs more than 0.15 apart in fp32 keep their order", s.name),
    );
    check(top1_bad == 0, format!("{}: top-1 matches (except fp32 ties within 0.15)", s.name));
    check(topk_bad == 0, format!("{}: top-5 and top-10 sets match", s.name));
    check(tau_bad == 0, format!("{}: Kendall tau >= 0.98 on every 40-doc query", s.name));
    failures
}

/// Prefix reuse == full prefill, per query set: the shared prefix is the
/// pair's canonical boundary. The query sets checked and the shortest
/// prefix, or `None` when a set does not share its boundary.
fn prefix_reuse(engine: &mut Engine, s: &Set) -> Option<(usize, usize)> {
    let mut by_q: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
    for (i, p) in s.pairs.iter().enumerate() {
        by_q.entry(&p.set).or_default().push(i);
    }
    let (mut checked, mut min_p) = (0, usize::MAX);
    for v in by_q.values().filter(|v| v.len() >= 2) {
        let g: Vec<Vec<u32>> = v.iter().map(|&i| s.pairs[i].ids.clone()).collect();
        let lcp = engine.boundary(&g[0]);
        let same = lcp > 0
            && g.iter()
                .all(|q| q.len() > lcp && engine.boundary(q) == lcp && q[..lcp] == g[0][..lcp]);
        if !same {
            return None;
        }
        let r = engine.score(&g, None, lcp).ok()?;
        if bits(&r) != v.iter().map(|&i| s.res[i].margin.to_bits()).collect::<Vec<_>>() {
            return None;
        }
        checked += 1;
        min_p = min_p.min(lcp);
    }
    Some((checked, min_p))
}

fn scored_sets(engine: &mut Engine) -> Vec<Set> {
    ["g120", "g40", "long"]
        .into_iter()
        .map(|name| {
            let pairs = common::golden_set(name);
            let seqs: Vec<Vec<u32>> = pairs.iter().map(|p| p.ids.clone()).collect();
            let res = engine.score(&seqs, None, 0).unwrap();
            Set { name, pairs, res }
        })
        .collect()
}

#[test]
fn margins_match_the_f32_reference_and_every_packing_returns_the_same_bits() {
    let _load = LOADS.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut failures = Vec::new();
    let mut eng = engine(EngineOptions::default());
    let sets = scored_sets(&mut eng);
    for s in &sets {
        failures.extend(evaluate(s));
        let reuse = prefix_reuse(&mut eng, s);
        let ok = reuse.is_some_and(|(checked, _)| checked > 0);
        println!("{}  {}: prefix reuse == full prefill ({reuse:?})", pass(ok), s.name);
        if !ok {
            failures.push(format!("{}: prefix reuse == full prefill", s.name));
        }
    }

    // Bit-exact guarantees on up to 16 shorter pairs of the first set.
    let g = &sets[0];
    let sub: Vec<Vec<u32>> = g.seqs().into_iter().filter(|s| s.len() <= 1300).take(16).collect();
    let base = run(&mut eng, &sub);
    let mut check = |ok: bool, what: String| {
        println!("{}  {what}", pass(ok));
        if !ok {
            failures.push(what);
        }
    };
    let alone = (0..sub.len()).all(|i| run(&mut eng, &sub[i..=i])[0] == base[i]);
    check(alone, format!("packed == alone ({} pairs)", sub.len()));
    for seed in [0u64, 1, 2] {
        let mut order: Vec<usize> = (0..sub.len()).collect();
        if seed == 0 {
            order.reverse();
        } else {
            // A fixed Fisher-Yates shuffle (an LCG; any permutation serves).
            let mut state = seed;
            for i in (1..order.len()).rev() {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                order.swap(i, (state >> 33) as usize % (i + 1));
            }
        }
        let shuffled: Vec<Vec<u32>> = order.iter().map(|&o| sub[o].clone()).collect();
        let got = run(&mut eng, &shuffled);
        let same = order.iter().enumerate().all(|(k, &o)| got[k] == base[o]);
        check(same, format!("document order {seed} (0: reversed, else shuffled)"));
    }
    let mut split_ok = true;
    for cut in [1usize, 5, 8, 15] {
        if cut >= sub.len() {
            continue;
        }
        let (a, b) = sub.split_at(cut);
        split_ok &= run(&mut eng, a) == base[..cut] && run(&mut eng, b) == base[cut..];
    }
    check(split_ok, "request split in two at 1, 5, 8, 15 (cross-request composition)".into());

    // Cancellation, and the request after it.
    let polls = AtomicUsize::new(0);
    let cancel = || polls.fetch_add(1, Ordering::Relaxed) + 1 > 5;
    let cancelled = eng.score(&sub, Some(&cancel), 0);
    check(
        cancelled.is_err_and(|e| e.failure == Failure::Cancelled),
        "cancelled request reports Cancelled".into(),
    );
    check(run(&mut eng, &sub) == base, "request after a cancelled one is unchanged".into());

    // Packing and determinism at full length: the three "-cut" pairs are the
    // same document cut to the same 8,192 tokens.
    let long = sets.iter().find(|s| s.name == "long").unwrap();
    let cut: Vec<u32> = long
        .pairs
        .iter()
        .zip(&long.res)
        .filter(|(p, _)| p.id.contains("-cut"))
        .map(|(_, r)| r.margin.to_bits())
        .collect();
    check(
        cut.len() >= 2 && cut.iter().all(|&b| b == cut[0]),
        "packing/determinism: the same 8,192 tokens at different pack positions".into(),
    );
    drop(eng);

    // Every engine setting returns the same bits.
    for (what, options) in [
        (
            "microbatch budget 1300 tokens",
            EngineOptions { max_batch_tokens: 1300, ..Default::default() },
        ),
        (
            "microbatch budget 4000 tokens",
            EngineOptions { max_batch_tokens: 4000, ..Default::default() },
        ),
        (
            "last-layer trim == untrimmed",
            EngineOptions { last_layer_trim: false, ..Default::default() },
        ),
    ] {
        let mut e2 = engine(options);
        check(run(&mut e2, &sub) == base, what.into());
    }
    // A key-slot budget far below the token budget splits the forwards by
    // slots: with and without a shared prefix, every score keeps its bits.
    let mut e2 = engine(EngineOptions { max_kv_slots: 2048, ..Default::default() });
    let ok = run(&mut e2, &sub) == base
        && prefix_reuse(&mut e2, sets.iter().find(|s| s.name == "g40").unwrap())
            .is_some_and(|(checked, _)| checked > 0);
    check(ok, "key-slot budget 2048 (full prefill and shared prefix)".into());
    drop(e2);
    assert!(failures.is_empty(), "{failures:#?}");
}

#[test]
fn hidden_rows_and_invalid_input() {
    let _load = LOADS.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut eng = engine(EngineOptions { dump_hidden: true, ..Default::default() });
    let pairs = common::golden_set("g120");
    let seqs: Vec<Vec<u32>> = pairs.iter().take(3).map(|p| p.ids.clone()).collect();
    let scores = eng.score(&seqs, None, 0).unwrap();
    assert_eq!(eng.hidden_rows().len(), 3 * 1024);
    assert!(eng.hidden_rows().iter().all(|h| h.is_finite()));
    for s in &scores {
        assert_eq!(s.margin.to_bits(), (s.l_yes - s.l_no).to_bits());
    }
    let empty = eng.score(&[Vec::new()], None, 0);
    assert!(empty.is_err_and(|e| e.failure == Failure::Invalid));
    let out_of_range = eng.score(&[vec![151669]], None, 0);
    assert!(out_of_range.is_err_and(|e| e.failure == Failure::Invalid));
    let not_shared = eng.score(&seqs, None, 3);
    assert!(not_shared.is_err_and(|e| e.failure == Failure::Invalid));
}

fn pass(ok: bool) -> &'static str {
    if ok { "PASS" } else { "FAIL" }
}
