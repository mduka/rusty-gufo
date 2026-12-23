//! Adaptive DFlash2 verification width (`dflash2_policy.hpp`, host only).
//!
//! A cycle proposes up to seven tokens in one drafter pass (a fixed cost,
//! about a tenth of a decode step), then verifies the anchor plus the first
//! W of them in one target pass whose cost grows with W. The width maximises
//! the expected emitted tokens per cost ([`choose_width`]), or the session's
//! long-run rate ([`choose_width_at_rate`]; the model's choice,
//! [`Dflash2PolicyTable::long_run_rate`]): the drafter's probability of its
//! top candidate at each position, mapped through an acceptance calibration
//! that keeps learning from the outcomes, gives the chance that a prefix
//! survives. The costs are the model's fixed table
//! ([`crate::model_traits::ModelTraits::dflash2_policy`]), never request
//! timings, so a seeded sampled request replays the same widths (the length
//! controller's rule). None of this changes a greedy token: verification is
//! exact. A sampled width must also leave the distribution exact: whether a
//! draft is verified may depend only on what was known before it was drawn
//! (the earlier drafts and its position's distribution). Choosing by the
//! drawn token's own probability, or looking past a draft at later positions
//! (whose distributions follow from it), favours the drafter's likely tokens
//! (exact enumeration: up to 5% total variation on a three-token toy), so
//! sampled widths stop at the first width that does not pay.

use crate::dflash2::{MAX_SESSIONS, Request, TOP_K};
use crate::model_traits::Dflash2PolicyTable;

/// Bins of the calibration.
pub const BINS: usize = 14;

/// incoai's drafter of Qwen3.8 Flash-Next, gfx1151, Q4 target
/// (`kDflash2Policy` of its `traits.cpp`). Costs measured with HTTP decode
/// at short context (2026-12-01): a verification pass over `rows` rows of
/// `sessions` sessions, and the drafter's pass over the sessions' blocks. A
/// session's one-row step is an ordinary decode; each further row adds the
/// experts it routes to (fewer new ones as the union fills). Priors
/// measured with every draft verified (8 chat prompts x 400 tokens and 4
/// three-turn conversations, greedy, smoothed to rise with the bin). The
/// sampled prior is measured at the default sampling (2026-12-09, Gufo
/// #1833): 12 other prompts, 512 tokens thinking on and 384 off, every
/// draft verified (8,563 observed drafts, the kept ones and the first
/// rejected), pooled where a later bin fell below an earlier one. Sampled
/// positions are binned by their top candidate's probability; at the default
/// top-p most of them are a single candidate (the last bin, 88% kept; the
/// former prior's 0.96 verified too far).
pub const FLASH_NEXT_DFLASH2_POLICY: Dflash2PolicyTable = Dflash2PolicyTable {
    one: [0.0, 31.6, 37.0, 41.7, 45.9, 50.0, 53.5, 58.3, 63.0],
    base: [0.0, 31.6, 46.8, 53.4, 65.0, 76.7, 85.6, 94.5, 95.5],
    slope: [4.8, 4.5, 4.15],
    draft: 2.2,
    draft_per_session: 0.6,
    greedy_prior: [
        0.10, 0.34, 0.19, 0.30, 0.39, 0.50, 0.54, 0.62, 0.71, 0.85, 0.89, 0.93, 0.96, 0.99,
    ],
    sampled_prior: [
        0.33, 0.33, 0.36, 0.41, 0.42, 0.47, 0.51, 0.55, 0.57, 0.69, 0.69, 0.69, 0.78, 0.88,
    ],
    long_run_rate: false,
};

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
    /// The model's measured priors ([`Dflash2PolicyTable`]): greedy or
    /// sampled. Sampled positions are binned by their top candidate's
    /// probability.
    pub fn new(table: &Dflash2PolicyTable, sampled: bool) -> Self {
        Self::with_prior(if sampled { &table.sampled_prior } else { &table.greedy_prior })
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

fn bin(p: f32) -> usize {
    // NaN: the lowest bin
    let p = if p.is_nan() { 0.0 } else { p };
    if p < 0.9 {
        return (p * 10.0).clamp(0.0, 8.0) as usize;
    }
    9 + [0.95f32, 0.98, 0.99, 0.998].iter().filter(|&&e| p >= e).count()
}

/// An uninformed prior for a calibration of chain survival
/// (`Dflash2ChainPrior`): each bin starts at its own estimate.
pub const CHAIN_PRIOR: [f64; BINS] =
    [0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.925, 0.965, 0.985, 0.994, 0.999];

/// Observed over estimated survival of recent chains, decaying quickly
/// (`Dflash2ChainRatio`): a correction for survival estimates whose
/// accuracy depends on context.
#[derive(Debug, Clone, Copy)]
pub struct ChainRatio {
    observed: f64,
    estimated: f64,
}

impl Default for ChainRatio {
    fn default() -> Self {
        Self { observed: 1.0, estimated: 1.0 }
    }
}

impl ChainRatio {
    const DECAY: f64 = 0.8;

    pub fn ratio(&self) -> f64 {
        (self.observed / self.estimated).min(1.5)
    }

    pub fn observe(&mut self, estimate: f64, survived: bool) {
        self.observed = Self::DECAY * self.observed + if survived { 1.0 } else { 0.0 };
        self.estimated = Self::DECAY * self.estimated + estimate;
    }
}

/// Most rows of a verification pass the costs cover (`kMaxRows`).
pub const MAX_ROWS: usize = 64;

/// Cycle costs in milliseconds (`Dflash2Costs`): the model's table, a
/// verification pass over `rows` rows of `sessions` sessions and the
/// drafter's pass over the sessions' blocks. Context costs little (GDN
/// layers and sparse attention): at 30K tokens one session's pass takes
/// about 1 ms more at any width, four sessions' a few ms (Flash-Next's
/// term, every model's).
#[derive(Debug, Clone, Copy)]
pub struct Costs {
    table: &'static Dflash2PolicyTable,
}

impl Costs {
    pub fn new(table: &'static Dflash2PolicyTable) -> Self {
        Self { table }
    }

    /// A verification pass (`Verify`).
    pub fn verify(&self, rows: usize, context: u32, sessions: usize) -> f64 {
        let t = self.table;
        let sessions = sessions.clamp(1, 8);
        let rows = rows.max(sessions);
        let mut ms = if sessions == 1 && rows <= 8 {
            // one session: measured per width
            t.one[rows]
        } else {
            // sessions x one row, then the per-row slope of a batch
            let slope = t.slope[match sessions {
                ..=3 => 0,
                4 => 1,
                _ => 2,
            }];
            t.base[sessions] + slope * (rows - sessions) as f64
        };
        let k = f64::from(context.min(262_144)) / 4096.0;
        ms += k * (0.1 * sessions as f64 + 0.02 * (rows - sessions) as f64);
        ms
    }

    /// The drafter's pass over the blocks of `sessions` sessions (`Draft`).
    pub fn draft(&self, sessions: usize) -> f64 {
        self.table.draft + self.table.draft_per_session * (sessions.max(1) - 1) as f64
    }

    /// Whether a session's width maximises its long-run rate.
    pub fn long_run_rate(&self) -> bool {
        self.table.long_run_rate
    }

    /// The table's acceptance priors (greedy or sampled), freshly
    /// calibrated.
    pub fn calibration(&self, sampled: bool) -> Calibration {
        Calibration::new(self.table, sampled)
    }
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
    costs: &Costs,
    context: u32,
    draft_ms: f64,
    lookahead: bool,
) -> usize {
    let (mut survive, mut expect) = (1.0, 1.0);
    let mut best = 0;
    let mut best_rate = 1.0 / (draft_ms + costs.verify(1, context, 1));
    for (w, &pw) in p.iter().enumerate().map(|(i, p)| (i + 1, p)) {
        survive *= cal.estimate(pw);
        expect += survive;
        let rate = expect / (draft_ms + costs.verify(w + 1, context, 1));
        if rate > best_rate {
            best_rate = rate;
            best = w;
        } else if !lookahead {
            break;
        }
    }
    best
}

/// A running estimate of a session's long-run rate (emitted tokens per
/// modeled millisecond, `Dflash2Rate`): an exponential average over its past
/// cycles of their emitted tokens over the cost table's price of the cycle.
/// Never request timings: a seeded sampled request replays the same widths.
#[derive(Debug, Clone, Copy)]
pub struct Rate {
    costs: Costs,
    rate: f64,
}

impl Rate {
    const ALPHA: f64 = 0.05;

    pub fn new(costs: Costs) -> Self {
        Self { costs, rate: 2.0 / (costs.draft(1) + costs.verify(2, 0, 1)) }
    }

    pub fn rate(&self) -> f64 {
        self.rate
    }

    /// A cycle that verified `verified` drafts and emitted `emitted`
    /// tokens at `context`.
    pub fn observe(&mut self, emitted: u32, verified: u32, context: u32) {
        let ms = self.costs.draft(1) + self.costs.verify(1 + verified as usize, context, 1);
        self.rate += Self::ALPHA * (f64::from(emitted) / ms - self.rate);
    }
}

/// The number of drafts (0 ..= n) to verify that maximises E[emitted] -
/// rate x cost, `rate` the session's long-run rate ([`Rate`];
/// `ChooseDflash2WidthAtRate`): draft w pays when the chance that it
/// survives exceeds rate x its row's price. This maximises the long-run rate
/// (Dinkelbach's rule); [`choose_width`]'s per-cycle ratio verifies too much
/// in weak cycles and too little in strong ones. Without `lookahead`
/// (sampled drafts) the first draft that does not pay ends the search.
pub fn choose_width_at_rate(
    p: &[f32],
    cal: &Calibration,
    costs: &Costs,
    context: u32,
    rate: f64,
    lookahead: bool,
) -> usize {
    let (mut survive, mut gain, mut best_gain) = (1.0, 0.0, 0.0);
    let mut best = 0;
    for (w, &pw) in p.iter().enumerate().map(|(i, p)| (i + 1, p)) {
        survive *= cal.estimate(pw);
        gain += survive - rate * (costs.verify(w + 1, context, 1) - costs.verify(w, context, 1));
        if gain > best_gain {
            best_gain = gain;
            best = w;
        } else if !lookahead {
            break;
        }
    }
    best
}

/// A session's width when it verifies alone (or as a sampled session of a
/// batch; `ChooseDflash2SessionWidth`): the model's rule
/// ([`Costs::long_run_rate`]).
pub fn choose_session_width(
    p: &[f32],
    cal: &Calibration,
    costs: &Costs,
    rate: &Rate,
    context: u32,
    lookahead: bool,
) -> usize {
    if costs.long_run_rate() {
        choose_width_at_rate(p, cal, costs, context, rate.rate(), lookahead)
    } else {
        choose_width(p, cal, costs, context, costs.draft(1), lookahead)
    }
}

/// One session of a batched cycle: its drafts' top-candidate probabilities
/// and its calibration. `copies` (at least one) sessions share its history
/// and drafts (identical requests arriving together, Gufo #2229): each of its
/// drafts takes that many rows, so the copies keep one width and stay in
/// lockstep.
pub struct BatchSession<'a> {
    pub p: &'a [f32],
    pub cal: &'a Calibration,
    pub copies: usize,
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
    costs: &Costs,
    context: u32,
    draft_ms: f64,
    lookahead: bool,
    fixed_rows: usize,
    fixed_sessions: usize,
) -> Vec<usize> {
    let n = sessions.len().min(MAX_SESSIONS);
    debug_assert!(sessions.iter().all(|s| s.copies >= 1), "a session counts itself");
    let all = fixed_sessions + sessions[..n].iter().map(|s| s.copies).sum::<usize>();
    let mut survive = [1.0f64; MAX_SESSIONS];
    let mut at = [0usize; MAX_SESSIONS];
    let mut order = [0usize; MAX_ROWS + 1];
    let mut w = vec![0; sessions.len()];
    let mut rows = all - fixed_sessions + fixed_rows;
    let mut expect = rows as f64;
    let mut best_rate = expect / (draft_ms + costs.verify(rows, context, all));
    let (mut steps, mut best_steps) = (0, 0);
    loop {
        let mut pick = None;
        let mut gain = 0.0;
        for (i, s) in sessions[..n].iter().enumerate() {
            if at[i] >= s.p.len() || rows + s.copies > MAX_ROWS {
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
        order[steps] = pick;
        steps += 1;
        rows += sessions[pick].copies;
        expect += gain * sessions[pick].copies as f64;
        let rate = expect / (draft_ms + costs.verify(rows, context, all));
        if rate > best_rate {
            best_rate = rate;
            best_steps = steps;
        } else if !lookahead {
            break;
        }
    }
    for &pick in &order[..best_steps] {
        w[pick] += 1;
    }
    w
}

/// Classes of duplicates among some items (`GroupDflash2Copies`), in order
/// of first appearance: `slot[i]` is item i's class, `leader[k]` the first
/// member of class k and `copies[k]` its size.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Copies {
    pub slot: Vec<usize>,
    pub leader: Vec<usize>,
    pub copies: Vec<usize>,
}

/// Groups `items` into [`Copies`] by `same(leader, item)`.
pub fn group_copies(items: usize, mut same: impl FnMut(usize, usize) -> bool) -> Copies {
    let mut groups = Copies::default();
    for i in 0..items {
        let class = groups.leader.iter().position(|&leader| same(leader, i));
        match class {
            Some(k) => {
                groups.slot.push(k);
                groups.copies[k] += 1;
            }
            None => {
                groups.slot.push(groups.leader.len());
                groups.leader.push(i);
                groups.copies.push(1);
            }
        }
    }
    groups
}

/// Whether two proposals drafted the same block after the same anchor
/// (`SameDflash2Drafts`).
pub fn same_drafts(x: &Request, y: &Request) -> bool {
    x.anchor == y.anchor
        && x.n == y.n
        && x.tokens[..x.n] == y.tokens[..x.n]
        && x.top[..x.n] == y.top[..x.n]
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
    //! `tests/families/qwen/qwen4exp/dflash2_policy_test.cpp`: calibration,
    //! cost tables, the long-run rate, single and batched width choices and
    //! grammar fits.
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

    /// A model's table (`ModelTraits::dflash2_policy`): Flash-Next's.
    const TABLE: &Dflash2PolicyTable = &FLASH_NEXT_DFLASH2_POLICY;

    #[test]
    fn costs_grow_with_rows_sessions_and_context() {
        let costs = Costs::new(TABLE);
        for s in 1..=8 {
            for r in s..MAX_ROWS {
                assert!(costs.verify(r + 1, 0, s) > costs.verify(r, 0, s));
                assert!(costs.verify(r, 32768, s) > costs.verify(r, 0, s));
            }
        }
        assert!(costs.verify(1, 0, 1) < costs.verify(2, 0, 2));
        assert!(costs.draft(8) > costs.draft(1));
        assert_eq!(costs.verify(3, 0, 1), TABLE.one[3]);
        assert!((costs.verify(10, 0, 2) - (46.8 + 4.8 * 8.0)).abs() < 1e-9);
    }

    #[test]
    fn calibration_starts_at_its_prior_and_follows_observations() {
        let mut cal = Calibration::new(TABLE, false);
        assert!(cal.estimate(0.995) > 0.9);
        for i in 0..2000 {
            cal.observe(0.995, i % 2 == 0);
        }
        assert!((cal.estimate(0.995) - 0.5).abs() < 0.05);
        assert!((cal.estimate(f32::NAN) - cal.estimate(0.0)).abs() < 1e-12);
    }

    /// Chain survival (Gufo #1780): the prior trusts each estimate until
    /// outcomes disagree. Guessed value ends: a few failures switch grammar
    /// rows off, and successes restore them.
    #[test]
    fn chain_prior_and_ratio_follow_outcomes() {
        let mut chain = Calibration::with_prior(&CHAIN_PRIOR);
        assert!((chain.estimate(0.55) - 0.55).abs() < 1e-9);
        assert!(chain.estimate(0.999) > chain.estimate(0.95));
        for _ in 0..64 {
            chain.observe(0.55, false);
        }
        assert!(chain.estimate(0.55) < 0.15);

        let mut ratio = ChainRatio::default();
        assert!((ratio.ratio() - 1.0).abs() < 1e-12);
        for _ in 0..6 {
            ratio.observe(0.6, false);
        }
        assert!(ratio.ratio() < 0.25);
        for _ in 0..12 {
            ratio.observe(0.6, true);
        }
        assert!(ratio.ratio() > 1.2 && ratio.ratio() <= 1.5);
    }

    #[test]
    fn widths_follow_the_drafts_confidence() {
        let costs = Costs::new(TABLE);
        let fresh = Calibration::new(TABLE, false);
        let sure = [0.999f32; 7];
        let none = [0.05f32; 7];
        let mixed = [0.999f32, 0.999, 0.05, 0.999, 0.999, 0.999, 0.999];
        assert_eq!(choose_width(&sure, &fresh, &costs, 0, 3.0, true), 7);
        assert_eq!(choose_width(&none, &fresh, &costs, 0, 3.0, true), 0);
        let w = choose_width(&mixed, &fresh, &costs, 0, 3.0, true);
        assert!((2..7).contains(&w));
        assert_eq!(choose_width(&sure[..3], &fresh, &costs, 0, 3.0, true), 3);
        // batched: rows go to the confident session first; nothing for
        // hopeless ones; the total stays within the table
        let sessions = [
            BatchSession { p: &sure, cal: &fresh, copies: 1 },
            BatchSession { p: &none, cal: &fresh, copies: 1 },
            BatchSession { p: &mixed, cal: &fresh, copies: 1 },
        ];
        let widths = choose_batch_widths(&sessions, &costs, 0, costs.draft(3), true, 0, 0);
        assert!(widths[0] >= widths[2]);
        assert_eq!(widths[1], 0);
        assert!(widths[0] > 0);
        let fixed = choose_batch_widths(&sessions, &costs, 0, costs.draft(3), true, 20, 5);
        assert!(fixed[0] <= widths[0]);
        // Copies (Gufo #2229): a planned session with k copies pays k rows
        // per draft, and the pass stays within the table.
        for k in [2, 4, 8] {
            let many = choose_batch_widths(
                &[BatchSession { p: &sure, cal: &fresh, copies: k }],
                &costs,
                0,
                costs.draft(k),
                true,
                0,
                0,
            );
            assert!(many[0] > 0);
            assert!(k * (1 + many[0]) <= MAX_ROWS);
        }
        // Two copies of the confident session beside a mixed one: the
        // copies' rows count twice toward the table, never past it.
        let w = choose_batch_widths(
            &[
                BatchSession { p: &sure, cal: &fresh, copies: 7 },
                BatchSession { p: &mixed, cal: &fresh, copies: 1 },
            ],
            &costs,
            0,
            costs.draft(8),
            true,
            0,
            0,
        );
        assert!(7 * (1 + w[0]) + 1 + w[1] <= MAX_ROWS);
    }

    /// Duplicates group in order of first appearance (`GroupDflash2Copies`),
    /// and two proposals are copies only with the same anchor, length,
    /// drafts and confidences.
    #[test]
    fn copies_group_in_order_of_first_appearance() {
        let key = [7, 3, 7, 7, 5, 3];
        let groups = group_copies(key.len(), |a, b| key[a] == key[b]);
        assert_eq!(groups.leader, [0, 1, 4]);
        assert_eq!(groups.copies, [3, 2, 1]);
        assert_eq!(groups.slot, [0, 1, 0, 0, 2, 1]);
        assert_eq!(group_copies(0, |_, _| true), Copies::default());

        let mut x = Request { anchor: 5, n: 2, ..Request::default() };
        x.tokens[..3].copy_from_slice(&[1, 2, 3]);
        x.top[..3].copy_from_slice(&[0.9, 0.8, 0.7]);
        let mut y = x;
        y.tokens[2] = 9;
        y.top[2] = 0.1;
        assert!(same_drafts(&x, &y), "only the first n drafts count");
        for change in [
            |r: &mut Request| r.anchor = 6,
            |r: &mut Request| r.n = 3,
            |r: &mut Request| r.tokens[1] = 4,
            |r: &mut Request| r.top[0] = 0.5,
        ] {
            let mut z = x;
            change(&mut z);
            assert!(!same_drafts(&x, &z));
        }
    }

    /// The long-run-rate rule (one session's widths): the same choices at
    /// the initial rate; a faster long-run rate verifies no more drafts; the
    /// rate follows the cycles' emitted tokens per modeled millisecond; a
    /// session's width takes the model's rule.
    #[test]
    fn widths_at_the_long_run_rate() {
        let costs = Costs::new(TABLE);
        let fresh = Calibration::new(TABLE, false);
        let sure = [0.999f32; 7];
        let none = [0.05f32; 7];
        let mixed = [0.999f32, 0.999, 0.05, 0.999, 0.999, 0.999, 0.999];
        let fall = [0.95f32, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4];
        let mut rate = Rate::new(costs);
        let r0 = rate.rate();
        assert!(r0 > 0.0);
        let at_rate = |q: &[f32], r: f64| choose_width_at_rate(q, &fresh, &costs, 0, r, true);
        assert_eq!(at_rate(&sure, r0), 7);
        assert_eq!(at_rate(&none, r0), 0);
        let wr = at_rate(&mixed, r0);
        assert!((2..7).contains(&wr));
        assert_eq!(at_rate(&sure[..3], r0), 3);
        for k in 0..20 {
            let slow = 0.01 * f64::from(k);
            assert!(at_rate(&fall, slow + 0.01) <= at_rate(&fall, slow));
        }
        assert_eq!(at_rate(&fall, 0.0), 7);
        assert_eq!(at_rate(&fall, 10.0), 0);
        for _ in 0..400 {
            rate.observe(4, 3, 0);
        }
        let want = 4.0 / (costs.draft(1) + costs.verify(4, 0, 1));
        assert!((rate.rate() - want).abs() < 1e-3 * want);
        // Observing w = 0 cycles (one token emitted, no draft verified) pulls
        // the long-run rate down toward the AR cycle rate instead of keeping
        // the survivorship-biased w >= 1 rate (Gufo #1836).
        let r_ar = 1.0 / (costs.draft(1) + costs.verify(1, 0, 1));
        let mut ar_rate = Rate::new(costs);
        for _ in 0..400 {
            ar_rate.observe(1, 0, 0);
        }
        assert!((ar_rate.rate() - r_ar).abs() < 1e-3 * r_ar);
        let mut mixed_rate = Rate::new(costs);
        for _ in 0..400 {
            mixed_rate.observe(4, 3, 0);
            mixed_rate.observe(1, 0, 0);
        }
        let want_mixed = (r_ar + 0.95 * want) / 1.95;
        assert!((mixed_rate.rate() - want_mixed).abs() < 1e-3 * want_mixed);
        assert!(mixed_rate.rate() < want);
        static BY_RATE: Dflash2PolicyTable =
            Dflash2PolicyTable { long_run_rate: true, ..FLASH_NEXT_DFLASH2_POLICY };
        let rate_costs = Costs::new(&BY_RATE);
        let fixed_rate = Rate::new(rate_costs);
        for q in [&sure, &none, &mixed, &fall] {
            assert_eq!(
                choose_session_width(q, &fresh, &costs, &fixed_rate, 0, true),
                choose_width(q, &fresh, &costs, 0, costs.draft(1), true)
            );
            assert_eq!(
                choose_session_width(q, &fresh, &rate_costs, &fixed_rate, 0, true),
                choose_width_at_rate(q, &fresh, &rate_costs, 0, fixed_rate.rate(), true)
            );
        }
    }

    /// Sampled widths are stopping rules: draft W + 1 is dropped by
    /// p[0..W] alone, so the probabilities after it never change the width
    /// (else the kept drafts would depend on later draws and bias the
    /// sampled tokens).
    #[test]
    fn sampled_widths_are_stopping_rules() {
        let costs = Costs::new(TABLE);
        let r0 = Rate::new(costs).rate();
        let mut rng = Uniforms(7);
        let sampled = Calibration::new(TABLE, true);
        // often a single candidate, as at the default top-p
        let mut draw = || {
            let first = rng.next();
            if first < 0.4 { 1.0 } else { rng.next() }
        };
        for _ in 0..20_000 {
            let a: [f32; 7] = std::array::from_fn(|_| draw());
            let mut b = a;
            let wa = choose_width(&a, &sampled, &costs, 0, 2.2, false);
            for x in b.iter_mut().skip(wa + 1) {
                *x = draw();
            }
            assert_eq!(choose_width(&b, &sampled, &costs, 0, 2.2, false), wa);
            // and at a long-run rate
            let ar: [f32; 7] = std::array::from_fn(|_| draw());
            let mut br = ar;
            let war = choose_width_at_rate(&ar, &sampled, &costs, 0, r0, false);
            for x in br.iter_mut().skip(war + 1) {
                *x = draw();
            }
            assert_eq!(choose_width_at_rate(&br, &sampled, &costs, 0, r0, false), war);
            // batched: the same for every session's rows after its last
            // kept one
            let a2: [f32; 7] = std::array::from_fn(|_| draw());
            let w1 = choose_batch_widths(
                &[
                    BatchSession { p: &a, cal: &sampled, copies: 1 },
                    BatchSession { p: &a2, cal: &sampled, copies: 1 },
                ],
                &costs,
                0,
                costs.draft(2),
                false,
                0,
                0,
            );
            let b: [f32; 7] = std::array::from_fn(|i| if i <= w1[0] { a[i] } else { draw() });
            let b2: [f32; 7] = std::array::from_fn(|i| if i <= w1[1] { a2[i] } else { draw() });
            let w2 = choose_batch_widths(
                &[
                    BatchSession { p: &b, cal: &sampled, copies: 1 },
                    BatchSession { p: &b2, cal: &sampled, copies: 1 },
                ],
                &costs,
                0,
                costs.draft(2),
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
