//! Adaptive DFlash2 verification width (`dflash2_policy.hpp`, host only).
//!
//! A cycle proposes up to seven tokens in one drafter pass (a fixed cost,
//! about a tenth of a decode step), then verifies the anchor plus the first
//! W of them in one target pass whose cost grows with W. The width maximises
//! the expected emitted tokens per cost: the drafter's probability of its
//! top candidate at each position, mapped through an acceptance calibration
//! that keeps learning from the outcomes, gives the chance that a prefix
//! survives. The costs are a fixed table, never request timings, so a
//! seeded sampled request replays the same widths (the length controller's
//! rule). None of this changes a greedy token: verification is exact. A
//! sampled width must also leave the distribution exact: whether a draft is
//! verified may depend only on what was known before it was drawn (the
//! earlier drafts and its position's distribution). Choosing by the drawn
//! token's own probability, or looking past a draft at later positions
//! (whose distributions follow from it), favours the drafter's likely tokens
//! (exact enumeration: up to 5% total variation on a three-token toy), so
//! sampled widths stop at the first width that does not pay.

use crate::dflash2::{MAX_SESSIONS, Request, TOP_K};

/// Bins of the calibration.
pub const BINS: usize = 14;

/// P(accepted | the drafter's probability), as running counts that start
/// from a measured prior (`Dflash2Calibration`). Tenths below 0.9, then bins
/// by how close to 1.
#[derive(Debug, Clone)]
pub struct Calibration {
    seen: [f64; BINS],
    hit: [f64; BINS],
}

const PRIOR_WEIGHT: f64 = 16.0;
const WINDOW: f64 = 1024.0;

impl Calibration {
    /// Priors measured on this drafter with every draft verified (8 chat
    /// prompts x 400 tokens and 4 three-turn conversations, greedy; the
    /// same prompts at the default sampling, seeds 100..400 and block
    /// verification, 3,363 cycles, smoothed to rise with the bin). Sampled
    /// positions are binned by their top candidate's probability; at the
    /// default top-p most of them are a single candidate (the last bin, 96%
    /// kept).
    pub fn new(sampled: bool) -> Self {
        Self::with_prior(&if sampled {
            [0.26, 0.26, 0.38, 0.43, 0.47, 0.49, 0.55, 0.60, 0.64, 0.68, 0.69, 0.70, 0.80, 0.96]
        } else {
            [0.10, 0.34, 0.19, 0.30, 0.39, 0.50, 0.54, 0.62, 0.71, 0.85, 0.89, 0.93, 0.96, 0.99]
        })
    }

    pub fn with_prior(prior: &[f64; BINS]) -> Self {
        let mut c = Self { seen: [PRIOR_WEIGHT; BINS], hit: [0.0; BINS] };
        for (hit, p) in c.hit.iter_mut().zip(prior) {
            *hit = PRIOR_WEIGHT * p;
        }
        c
    }

    pub fn estimate(&self, p: f32) -> f64 {
        let b = bin(p);
        self.hit[b] / self.seen[b]
    }

    pub fn observe(&mut self, p: f32, accepted: bool) {
        let b = bin(p);
        self.seen[b] += 1.0;
        self.hit[b] += if accepted { 1.0 } else { 0.0 };
        if self.seen[b] > WINDOW {
            // forget slowly
            self.seen[b] *= 0.5;
            self.hit[b] *= 0.5;
        }
    }
}

impl Default for Calibration {
    fn default() -> Self {
        Self::new(false)
    }
}

fn bin(p: f32) -> usize {
    // NaN: the lowest bin
    let p = if p.is_nan() { 0.0 } else { p };
    if p < 0.9 {
        return (p * 10.0).clamp(0.0, 8.0) as usize;
    }
    9 + [0.95f32, 0.98, 0.99, 0.998].iter().filter(|&&e| p >= e).count()
}

/// Most rows of a verification pass the costs cover (`kMaxRows`).
pub const MAX_ROWS: usize = 64;

/// A verification pass over `rows` rows of `sessions` sessions in
/// milliseconds (`Dflash2Costs::Verify`; gfx1151, Q4 target, measured with
/// HTTP decode at short context, 2026-12-01). A session's one-row step is an
/// ordinary decode; each further row adds the experts it routes to (fewer
/// new ones as the union fills). Context costs little (GDN layers and sparse
/// attention): at 30K tokens one session's pass takes about 1 ms more at any
/// width, four sessions' a few ms. Fixed, never request timings: a seeded
/// sampled request replays the same widths.
pub fn verify_ms(rows: usize, context: u32, sessions: usize) -> f64 {
    // one session: measured per width (1..8 rows)
    const ONE: [f64; 9] = [0.0, 31.6, 37.0, 41.7, 45.9, 50.0, 53.5, 58.3, 63.0];
    // sessions x one row, then the per-row slope of a batch
    const BASE: [f64; 9] = [0.0, 31.6, 46.8, 53.4, 65.0, 76.7, 85.6, 94.5, 95.5];
    let sessions = sessions.clamp(1, 8);
    let rows = rows.max(sessions);
    let mut ms = if sessions == 1 && rows <= 8 {
        ONE[rows]
    } else {
        let slope = match sessions {
            ..=3 => 4.8,
            4 => 4.5,
            _ => 4.15,
        };
        BASE[sessions] + slope * (rows - sessions) as f64
    };
    let k = f64::from(context.min(262_144)) / 4096.0;
    ms += k * (0.1 * sessions as f64 + 0.02 * (rows - sessions) as f64);
    ms
}

/// The drafter's pass over the blocks of `sessions` sessions in
/// milliseconds (`Dflash2Costs::Draft`).
pub fn draft_ms(sessions: usize) -> f64 {
    2.2 + 0.6 * (sessions.max(1) - 1) as f64
}

/// The number of drafts (0 ..= n) to verify after drafting `p.len()`, given
/// each position's top-candidate probability (`ChooseDflash2Width`): argmax
/// over W of E[emitted] / cost, with E = 1 + the survival of each prefix and
/// cost = the drafting already spent + verify(W + 1). Without `lookahead`
/// (sampled drafts) the first W whose successor does not raise the rate ends
/// the search, so draft W + 1 is kept or dropped by p[0..W] alone.
pub fn choose_width(
    p: &[f32],
    cal: &Calibration,
    context: u32,
    draft_ms: f64,
    lookahead: bool,
) -> usize {
    let (mut survive, mut expect) = (1.0, 1.0);
    let mut best = 0;
    let mut best_rate = 1.0 / (draft_ms + verify_ms(1, context, 1));
    for (w, &pw) in p.iter().enumerate().map(|(i, p)| (i + 1, p)) {
        survive *= cal.estimate(pw);
        expect += survive;
        let rate = expect / (draft_ms + verify_ms(w + 1, context, 1));
        if rate > best_rate {
            best_rate = rate;
            best = w;
        } else if !lookahead {
            break;
        }
    }
    best
}

/// One session of a batched cycle: its drafts' top-candidate probabilities
/// and its calibration.
pub struct BatchSession<'a> {
    pub p: &'a [f32],
    pub cal: &'a Calibration,
}

/// Widths of a batched cycle (several sessions in one verification pass,
/// `ChooseDflash2BatchWidths`): rows go one at a time to the session whose
/// next draft is the most likely to survive, and the row count that
/// maximises E[emitted] / (draft + verify(rows)) is kept. `fixed_rows` rows
/// of `fixed_sessions` other sessions share the pass (each counted as one
/// emitted token). Without `lookahead` (a sampled session takes part) the
/// first row that does not raise the rate ends the search, as in
/// [`choose_width`].
pub fn choose_batch_widths(
    sessions: &[BatchSession<'_>],
    context: u32,
    draft_ms: f64,
    lookahead: bool,
    fixed_rows: usize,
    fixed_sessions: usize,
) -> Vec<usize> {
    let n = sessions.len().min(MAX_SESSIONS);
    let all = n + fixed_sessions;
    let mut survive = [1.0f64; MAX_SESSIONS];
    let mut at = [0usize; MAX_SESSIONS];
    let mut order = [0usize; MAX_ROWS + 1];
    let mut w = vec![0; sessions.len()];
    let mut rows = n + fixed_rows;
    let mut expect = (n + fixed_rows) as f64;
    let mut best_rate = expect / (draft_ms + verify_ms(rows, context, all));
    let mut best_rows = rows;
    while rows < MAX_ROWS {
        let mut pick = None;
        let mut gain = 0.0;
        for (i, s) in sessions[..n].iter().enumerate() {
            if at[i] >= s.p.len() {
                continue;
            }
            let g = survive[i] * s.cal.estimate(s.p[at[i]]);
            if pick.is_none() || g > gain {
                pick = Some(i);
                gain = g;
            }
        }
        let Some(pick) = pick else {
            break;
        };
        survive[pick] *= sessions[pick].cal.estimate(sessions[pick].p[at[pick]]);
        at[pick] += 1;
        order[rows] = pick;
        rows += 1;
        expect += gain;
        let rate = expect / (draft_ms + verify_ms(rows, context, all));
        if rate > best_rate {
            best_rate = rate;
            best_rows = rows;
        } else if !lookahead {
            break;
        }
    }
    for &pick in &order[n + fixed_rows..best_rows.max(n + fixed_rows)] {
        w[pick] += 1;
    }
    w
}

/// A grammar's view for [`fit_block`]: whether it admits a token in its
/// current state, and accepting one.
pub trait BlockGrammar {
    fn allows(&mut self, token: i32) -> bool;
    fn accept(&mut self, token: i32);
}

/// Fits a DFlash2 block to a grammar (tool calls, JSON;
/// `FitDflash2Block`): the target only emits tokens the grammar admits, so
/// a refused draft is a certain rejection. `grammar` is in its state after
/// the anchor. Each position's proposal becomes the drafter's candidates the
/// grammar admits, renormalized; the block ends before a position that
/// admits none.
///
/// Greedy: a refused draft becomes the most likely admitted candidate, and
/// each draft's confidence is its share of the admitted mass (what the width
/// policy prices). The later drafts keep their picks; the target verifies
/// every one.
/// Sampled: a draft the grammar admits stays (its proposal is the admitted
/// mass, renormalized). A refused draft is redrawn from that proposal with
/// an independent uniform, and the block ends after it: the drafter chose
/// the later positions after the refused candidate. The draft then follows
/// the renormalized proposal exactly, and the block ends with probability
/// equal to the refused mass, whichever draft is drawn: widths stay a
/// stopping rule. A draft's top probability, which the width uses, is the
/// renormalized proposal's, known before the draw.
pub fn fit_block<G: BlockGrammar>(rq: &mut Request, grammar: &mut G) {
    const UNITS: u32 = 1 << 24;
    let mut j = 0;
    while j < rq.n {
        let ids = rq.ids[j];
        let mass = rq.mass[j];
        let mut admitted = [false; TOP_K];
        let mut kept: u64 = 0;
        let mut refused = false;
        let drawn = ids.iter().position(|&id| id == rq.tokens[j]);
        // Most likely candidates first. Greedy only prices its drafts: once
        // its draft is admitted and the checked candidates hold 63/64 of the
        // mass, the rest count as admitted, unchecked and never drafted (a
        // lazy grammar that admits everything costs one check). A refused
        // draft checks them all: its replacement must be one the grammar
        // admits.
        let mut order: [usize; TOP_K] = std::array::from_fn(|c| c);
        order.sort_by(|&a, &b| mass[b].cmp(&mass[a]));
        let mut checked: u64 = 0;
        let mut drawn_checked = false;
        for &c in &order {
            if mass[c] == 0 {
                break;
            }
            if !rq.sampled && drawn_checked && checked >= u64::from(UNITS - UNITS / 64) {
                admitted[c] = true;
            } else {
                admitted[c] = grammar.allows(ids[c]);
                checked += u64::from(mass[c]);
                drawn_checked = drawn_checked || (Some(c) == drawn && admitted[c]);
            }
            if admitted[c] {
                kept += u64::from(mass[c]);
            } else {
                refused = true;
            }
        }
        let drawn_admitted = match drawn {
            Some(d) => admitted[d] || (mass[d] == 0 && grammar.allows(rq.tokens[j])),
            None => grammar.allows(rq.tokens[j]),
        };
        if !refused && drawn_admitted {
            grammar.accept(rq.tokens[j]);
            j += 1;
            continue;
        }
        if kept == 0 {
            rq.n = j;
            return;
        }
        // the admitted mass as a proposal: the kernel's rule (floored
        // shares, the remainder to the best candidate)
        let mut share = [0u32; TOP_K];
        let mut total = 0u32;
        let mut best: Option<usize> = None;
        for c in 0..TOP_K {
            if !admitted[c] {
                continue;
            }
            share[c] = (u64::from(mass[c]) * u64::from(UNITS) / kept) as u32;
            total += share[c];
            if best.is_none_or(|b| mass[c] > mass[b]) {
                best = Some(c);
            }
        }
        let Some(best) = best else {
            rq.n = j;
            return;
        };
        share[best] += UNITS - total;
        let top = share.iter().copied().max().unwrap_or(0) as f32 / UNITS as f32;
        if !rq.sampled {
            let pick = match drawn {
                Some(d) if drawn_admitted => d,
                _ => best,
            };
            if !drawn_admitted {
                rq.tokens[j] = ids[pick];
            }
            let conf = share[pick] as f32 / UNITS as f32;
            rq.confidence[j] = conf;
            rq.top[j] = conf;
            grammar.accept(rq.tokens[j]);
            j += 1;
            continue;
        }
        rq.mass[j] = share;
        rq.top[j] = top;
        if let Some(d) = drawn.filter(|_| drawn_admitted) {
            rq.confidence[j] = share[d] as f32 / UNITS as f32;
            grammar.accept(rq.tokens[j]);
            j += 1;
            continue;
        }
        let draw = ((rq.redraw[j] * UNITS as f32) as u32).min(UNITS - 1);
        let mut run = 0u32;
        let mut pick = best;
        for (c, &s) in share.iter().enumerate() {
            run += s;
            if draw < run {
                pick = c;
                break;
            }
        }
        rq.tokens[j] = ids[pick];
        rq.confidence[j] = share[pick] as f32 / UNITS as f32;
        rq.n = j + 1;
        return;
    }
}

#[cfg(test)]
mod tests {
    //! `tests/models/qwen38_flash_next/dflash2_policy_test.cpp`: calibration,
    //! cost tables, single and batched width choices and grammar fits.
    use super::*;
    use crate::dflash2::MAX_DRAFT;

    const UNITS: u32 = 1 << 24;

    /// A grammar that admits, at each step (tokens accepted after the
    /// anchor), the listed tokens (an empty list admits every token).
    #[derive(Default)]
    struct StepGrammar {
        admits: Vec<Vec<i32>>,
        step: usize,
        checks: usize,
        /// A grammar refuses to accept a token it does not admit.
        violated: bool,
    }

    impl StepGrammar {
        fn new(admits: &[&[i32]]) -> Self {
            Self { admits: admits.iter().map(|a| a.to_vec()).collect(), ..Self::default() }
        }

        fn admits(&self, token: i32) -> bool {
            self.admits.get(self.step).is_none_or(|a| a.is_empty() || a.contains(&token))
        }
    }

    impl BlockGrammar for StepGrammar {
        fn allows(&mut self, token: i32) -> bool {
            self.checks += 1;
            self.admits(token)
        }

        fn accept(&mut self, token: i32) {
            self.violated |= !self.admits(token);
            self.step += 1;
        }
    }

    /// A block of `n` drafts: candidate c of position j is token 100 j + c,
    /// with mass falling with c (summing to 2^24), the sampled draft drawn
    /// by `u`.
    fn block(n: usize, sampled: bool, u: f32) -> Request {
        let mut rq = Request { n, sampled, constrained: true, ..Request::default() };
        for j in 0..n {
            let mut total = 0;
            for c in 0..TOP_K {
                rq.ids[j][c] = (100 * j + c) as i32;
                rq.mass[j][c] = if c < 4 { UNITS / (2 << c) } else { 0 };
                total += rq.mass[j][c];
            }
            rq.mass[j][0] += UNITS - total;
            rq.u[j] = u;
            rq.redraw[j] = u;
            // the kernel's draw: the candidate whose mass interval holds u
            let draw = ((u * UNITS as f32) as u32).min(UNITS - 1);
            let mut run = 0;
            let mut pick = 0;
            for c in 0..TOP_K {
                run += rq.mass[j][c];
                if draw < run {
                    pick = c;
                    break;
                }
            }
            let pick = if sampled { pick } else { 0 };
            rq.tokens[j] = rq.ids[j][pick];
            rq.top[j] = rq.mass[j][0] as f32 / UNITS as f32;
            rq.confidence[j] = rq.mass[j][pick] as f32 / UNITS as f32;
        }
        rq
    }

    /// A deterministic stream of uniforms (xorshift64*).
    struct Uniforms(u64);

    impl Uniforms {
        fn next(&mut self) -> f32 {
            self.0 ^= self.0 >> 12;
            self.0 ^= self.0 << 25;
            self.0 ^= self.0 >> 27;
            (self.0.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 40) as f32 / (1u64 << 24) as f32
        }
    }

    #[test]
    fn costs_grow_with_rows_sessions_and_context() {
        for s in 1..=8 {
            for r in s..MAX_ROWS {
                assert!(verify_ms(r + 1, 0, s) > verify_ms(r, 0, s));
                assert!(verify_ms(r, 32768, s) > verify_ms(r, 0, s));
            }
        }
        assert!(verify_ms(1, 0, 1) < verify_ms(2, 0, 2));
        assert!(draft_ms(8) > draft_ms(1));
    }

    #[test]
    fn calibration_starts_at_its_prior_and_follows_observations() {
        let mut cal = Calibration::default();
        assert!(cal.estimate(0.995) > 0.9);
        for i in 0..2000 {
            cal.observe(0.995, i % 2 == 0);
        }
        assert!((cal.estimate(0.995) - 0.5).abs() < 0.05);
        assert!((cal.estimate(f32::NAN) - cal.estimate(0.0)).abs() < 1e-12);
    }

    #[test]
    fn widths_follow_the_drafts_confidence() {
        let fresh = Calibration::default();
        let sure = [0.999f32; 7];
        let none = [0.05f32; 7];
        let mixed = [0.999f32, 0.999, 0.05, 0.999, 0.999, 0.999, 0.999];
        assert_eq!(choose_width(&sure, &fresh, 0, 3.0, true), 7);
        assert_eq!(choose_width(&none, &fresh, 0, 3.0, true), 0);
        let w = choose_width(&mixed, &fresh, 0, 3.0, true);
        assert!((2..7).contains(&w));
        assert_eq!(choose_width(&sure[..3], &fresh, 0, 3.0, true), 3);
        // batched: rows go to the confident session first; nothing for
        // hopeless ones; the total stays within the table
        let sessions = [
            BatchSession { p: &sure, cal: &fresh },
            BatchSession { p: &none, cal: &fresh },
            BatchSession { p: &mixed, cal: &fresh },
        ];
        let widths = choose_batch_widths(&sessions, 0, draft_ms(3), true, 0, 0);
        assert!(widths[0] >= widths[2]);
        assert_eq!(widths[1], 0);
        assert!(widths[0] > 0);
        let fixed = choose_batch_widths(&sessions, 0, draft_ms(3), true, 20, 5);
        assert!(fixed[0] <= widths[0]);
    }

    /// Sampled widths are stopping rules: draft W + 1 is dropped by
    /// p[0..W] alone, so the probabilities after it never change the width
    /// (else the kept drafts would depend on later draws and bias the
    /// sampled tokens).
    #[test]
    fn sampled_widths_are_stopping_rules() {
        let mut rng = Uniforms(7);
        let sampled = Calibration::new(true);
        // often a single candidate, as at the default top-p
        let mut draw = || {
            let first = rng.next();
            if first < 0.4 { 1.0 } else { rng.next() }
        };
        for _ in 0..20_000 {
            let a: [f32; 7] = std::array::from_fn(|_| draw());
            let mut b = a;
            let wa = choose_width(&a, &sampled, 0, 2.2, false);
            for x in b.iter_mut().skip(wa + 1) {
                *x = draw();
            }
            assert_eq!(choose_width(&b, &sampled, 0, 2.2, false), wa);
            // batched: the same for every session's rows after its last
            // kept one
            let a2: [f32; 7] = std::array::from_fn(|_| draw());
            let w1 = choose_batch_widths(
                &[BatchSession { p: &a, cal: &sampled }, BatchSession { p: &a2, cal: &sampled }],
                0,
                draft_ms(2),
                false,
                0,
                0,
            );
            let b: [f32; 7] = std::array::from_fn(|i| if i <= w1[0] { a[i] } else { draw() });
            let b2: [f32; 7] = std::array::from_fn(|i| if i <= w1[1] { a2[i] } else { draw() });
            let w2 = choose_batch_widths(
                &[BatchSession { p: &b, cal: &sampled }, BatchSession { p: &b2, cal: &sampled }],
                0,
                draft_ms(2),
                false,
                0,
                0,
            );
            assert_eq!(w2, w1);
        }
    }

    /// Greedy: an admitted block is unchanged; a refused draft becomes the
    /// most likely admitted candidate, its confidence its share of the
    /// admitted mass; later drafts stay; the block ends where no candidate
    /// is admitted.
    #[test]
    fn greedy_blocks_fit_the_grammar() {
        let mut rq = block(4, false, 0.5);
        let mut open = StepGrammar::default();
        fit_block(&mut rq, &mut open);
        assert!(!open.violated);
        assert!(rq.n == 4 && rq.tokens[0] == 0 && rq.tokens[3] == 300);
        let mut g = StepGrammar::new(&[&[], &[102, 103], &[], &[999]]);
        let mut rq = block(4, false, 0.5);
        fit_block(&mut rq, &mut g);
        assert!(!g.violated);
        assert_eq!(rq.n, 3);
        assert_eq!(&rq.tokens[..3], &[0, 102, 200]);
        // 2/16 of the mass out of the admitted 3/16
        assert!((rq.top[1] - 2.0 / 3.0).abs() < 1e-6);
        // an admitted top candidate gains the refused candidates' mass
        let mut keep = StepGrammar::new(&[&[0, 1]]);
        let mut rq = block(1, false, 0.5);
        fit_block(&mut rq, &mut keep);
        assert!(!keep.violated);
        assert!(rq.n == 1 && rq.tokens[0] == 0);
        assert!((rq.top[0] - 9.0 / 13.0).abs() < 1e-6);
    }

    /// Under a grammar that admits everything a confident greedy draft
    /// costs one check (the rest of the mass counts as admitted); sampled
    /// requests check every candidate with mass.
    #[test]
    fn confident_greedy_drafts_cost_one_check() {
        for sampled in [false, true] {
            let mut rq = block(MAX_DRAFT, sampled, 0.5);
            for j in 0..MAX_DRAFT {
                rq.mass[j] = [0; TOP_K];
                rq.mass[j][0] = UNITS - 3 * 1000;
                rq.mass[j][1] = 1000;
                rq.mass[j][2] = 1000;
                rq.mass[j][3] = 1000;
                rq.tokens[j] = rq.ids[j][0];
            }
            let mut open = StepGrammar::default();
            fit_block(&mut rq, &mut open);
            assert!(!open.violated);
            assert_eq!(rq.n, 7);
            assert_eq!(open.checks, if sampled { 7 * 4 } else { 7 });
            // a refused confident draft: every candidate is checked, and the
            // replacement is one the grammar admits
            for j in 0..MAX_DRAFT {
                rq.tokens[j] = rq.ids[j][0];
            }
            rq.n = 7;
            let mut tail = StepGrammar::new(&[&[], &[103]]);
            fit_block(&mut rq, &mut tail);
            assert!(!tail.violated);
            assert!(rq.n >= 2 && rq.tokens[1] == 103);
        }
    }

    /// Sampled: an admitted draft stays and the block goes on; a refused one
    /// is redrawn from the admitted mass and ends the block. Over both
    /// draws the draft follows the renormalized proposal, and the block ends
    /// with the refused mass's probability whichever draft is drawn.
    #[test]
    fn sampled_blocks_fit_the_grammar_exactly() {
        let mut rq = block(4, true, 0.5);
        let mut open = StepGrammar::default();
        fit_block(&mut rq, &mut open);
        assert!(!open.violated);
        assert_eq!(rq.n, 4);
        // position 1 admits 101..103: 7/16 of its mass; 4 : 2 : 1
        // renormalized
        let admits: [&[i32]; 2] = [&[], &[101, 102, 103]];
        for u in [0.0, 0.3, 0.6, 0.999] {
            let mut rq = block(4, true, u);
            let mut g = StepGrammar::new(&admits);
            fit_block(&mut rq, &mut g);
            assert!(!g.violated);
            let mut total = 0u64;
            for c in 0..TOP_K {
                total += u64::from(rq.mass[1][c]);
                if !(101..=103).contains(&rq.ids[1][c]) {
                    assert_eq!(rq.mass[1][c], 0);
                }
            }
            assert_eq!(total, u64::from(UNITS));
            assert!((101..=103).contains(&rq.tokens[1]));
            assert!((rq.top[1] - 4.0 / 7.0).abs() < 1e-6);
        }
        const GRID: usize = 512;
        let (mut drawn, mut ended) = ([0.0f64; 3], [0.0f64; 3]);
        for a in 0..GRID {
            for b in 0..GRID {
                let mut rq = block(4, true, (a as f32 + 0.5) / GRID as f32);
                rq.redraw[1] = (b as f32 + 0.5) / GRID as f32;
                let mut g = StepGrammar::new(&admits);
                fit_block(&mut rq, &mut g);
                assert!(!g.violated);
                let x = (rq.tokens[1] - 101) as usize;
                drawn[x] += 1.0;
                ended[x] += f64::from(u8::from(rq.n == 2));
                assert!(rq.n == 2 || rq.n == 4);
            }
        }
        let all = (GRID * GRID) as f64;
        let want = [4.0 / 7.0, 2.0 / 7.0, 1.0 / 7.0];
        for x in 0..3 {
            assert!((drawn[x] / all - want[x]).abs() < 2e-3);
            // the refused mass (positions 0 and 4..15 of block row 1): 9/16
            assert!((ended[x] / drawn[x] - 9.0 / 16.0).abs() < 2e-3);
        }
        // no admitted mass: the block ends before it
        let mut rq = block(4, true, 0.5);
        let mut none = StepGrammar::new(&[&[], &[], &[999]]);
        fit_block(&mut rq, &mut none);
        assert!(!none.violated);
        assert_eq!(rq.n, 2);
    }
}
