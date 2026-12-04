//! Adaptive DSpark verification width for Inkling 2 Mini (host only;
//! `dspark_policy.hpp`).
//!
//! A cycle drafts up to seven tokens (the drafter's block; cheap: about a
//! tenth of a decode step for the block and a twentieth per chained token,
//! stopping once a longer width cannot pay), then verifies the anchor plus the
//! first W of them in one `Engine::Verify` step, whose cost grows with W.
//! The width maximises the expected emitted tokens per cost: the drafter's own
//! probability for each proposal, mapped through an acceptance calibration
//! that keeps learning from the outcomes, gives the chance that a prefix
//! survives. Requests whose drafts stop paying back fall back to plain
//! decoding for a while and probe again. None of this changes any token:
//! Verify is exact.
//!
//! The arithmetic is the C++'s operation for operation (`f64` where it uses
//! `double`, `f32` where it uses `float`, `std::min` and `std::max` by their
//! comparisons), so the widths match.

/// The calibration's bins (`DsparkCalibration::kBins`).
const BINS: usize = 14;
/// The most rows a verification step's policy considers
/// (`DsparkCosts::kMaxRows`).
const MAX_ROWS: usize = 32;

/// `std::min` for doubles: `b < a ? b : a`.
fn min_f64(a: f64, b: f64) -> f64 {
    if b < a { b } else { a }
}

/// `std::max` for doubles: `a < b ? b : a`.
fn max_f64(a: f64, b: f64) -> f64 {
    if a < b { b } else { a }
}

/// P(accepted | the drafter's probability), as running counts that start from
/// a measured prior (16 chat prompts, greedy and sampled). The drafter is
/// over-confident and most of its proposals sit above 0.9, where acceptance
/// still spans 0.6 to 0.95: tenths below 0.9, then bins by how close to 1.
#[derive(Debug, Clone, PartialEq)]
pub struct DsparkCalibration {
    seen: [f64; BINS],
    hit: [f64; BINS],
}

impl Default for DsparkCalibration {
    /// The DSpark drafter's prior.
    fn default() -> Self {
        Self::from_prior([
            0.03, 0.08, 0.1, 0.15, 0.25, 0.3, 0.36, 0.48, 0.5, 0.65, 0.66, 0.82, 0.84, 0.95,
        ])
    }
}

impl DsparkCalibration {
    /// `kBins`.
    pub const BINS: usize = BINS;
    const PRIOR_WEIGHT: f64 = 16.0;
    const WINDOW: f64 = 1024.0;

    /// The DFlash2 drafter's prior (every draft verified, 8 chat prompts x
    /// 400 tokens, its Q4_K_M and mixed drafters): far better calibrated than
    /// DSpark's, and its coupled (sampled) draws are kept far more often at low
    /// probability. DSpark's prior made the greedy policy stop exploring bins
    /// it underrates (0.4-0.5: prior 0.25, measured 0.44) (`Dflash2`).
    pub fn dflash2(coupled: bool) -> Self {
        if coupled {
            Self::from_prior([
                0.18, 0.34, 0.43, 0.47, 0.53, 0.54, 0.57, 0.66, 0.70, 0.75, 0.78, 0.87, 0.91, 0.98,
            ])
        } else {
            Self::from_prior([
                0.10, 0.25, 0.22, 0.28, 0.44, 0.50, 0.52, 0.64, 0.74, 0.82, 0.89, 0.93, 0.98, 0.99,
            ])
        }
    }

    /// Running counts that start from `prior`, each worth 16 outcomes (the
    /// C++ constructor from a prior).
    pub fn from_prior(prior: [f64; BINS]) -> Self {
        Self { seen: [Self::PRIOR_WEIGHT; BINS], hit: prior.map(|x| Self::PRIOR_WEIGHT * x) }
    }

    /// P(accepted) of a proposal the drafter gave probability `p`
    /// (`Estimate`).
    #[must_use]
    pub fn estimate(&self, p: f32) -> f64 {
        let b = Self::bin(p);
        self.hit[b] / self.seen[b]
    }

    /// Counts a verified proposal of probability `p` (`Observe`).
    pub fn observe(&mut self, p: f32, accepted: bool) {
        let b = Self::bin(p);
        self.seen[b] += 1.0;
        self.hit[b] += if accepted { 1.0 } else { 0.0 };
        if self.seen[b] > Self::WINDOW {
            // forget slowly
            self.seen[b] *= 0.5;
            self.hit[b] *= 0.5;
        }
    }

    fn bin(p: f32) -> usize {
        if p < 0.9 {
            return (p * 10.0).clamp(0.0, 8.0) as usize;
        }
        const EDGE: [f32; 4] = [0.95, 0.98, 0.99, 0.998];
        let mut b = 9;
        for e in EDGE {
            b += usize::from(p >= e);
        }
        b
    }
}

/// Strix Halo, short context (inkling2_bench --spec / --dspark; beyond 16
/// rows: the last measured step per row)
const START: [f64; MAX_ROWS + 1] = [
    0.0, 20.2, 26.2, 31.0, 35.5, 40.5, 45.3, 50.0, 54.9, 58.0, 60.5, 63.0, 65.5, 67.5, 69.5, 71.5,
    73.5, 75.5, 77.5, 79.5, 81.5, 83.5, 85.5, 87.5, 89.5, 91.5, 93.5, 95.5, 97.5, 99.5, 101.5,
    103.5, 105.5,
];

/// [`DsparkCosts::batched`]'s starting table (beyond 16 rows: fewer new
/// experts per row as the union fills up)
const BATCHED_START: [f64; MAX_ROWS + 1] = [
    0.0, 21.9, 29.3, 35.5, 42.8, 47.8, 53.0, 58.0, 63.0, 67.5, 72.0, 76.5, 81.0, 85.5, 90.0, 94.5,
    99.0, 102.0, 105.0, 108.0, 111.0, 114.0, 117.0, 120.0, 123.0, 125.2, 127.4, 129.6, 131.8,
    134.0, 136.2, 138.4, 140.6,
];

/// `Ema`: one sample moves `v` by 5% of the difference.
fn ema(v: &mut f64, x: f64) {
    *v += 0.05 * (x - *v);
}

/// Cycle costs in milliseconds, as running averages of the measured times.
#[derive(Debug, Clone, PartialEq)]
pub struct DsparkCosts {
    start: [f64; MAX_ROWS + 1],
    verify: [f64; MAX_ROWS + 1],
    age: [usize; MAX_ROWS + 1],
    seen: [bool; MAX_ROWS + 1],
    max_rows: usize,
    follow_shape: bool,
    draft_base: f64,
    draft_step: f64,
}

impl Default for DsparkCosts {
    /// The starting costs of one session's steps.
    fn default() -> Self {
        Self {
            start: START,
            verify: START,
            age: [0; MAX_ROWS + 1],
            seen: [false; MAX_ROWS + 1],
            max_rows: MAX_ROWS,
            follow_shape: true,
            draft_base: 2.8,
            draft_step: 0.25,
        }
    }
}

impl DsparkCosts {
    /// `kMaxRows`.
    pub const MAX_ROWS: usize = MAX_ROWS;
    const STALE: usize = 256;

    /// The cost of a verification step of `rows` rows (`Verify`).
    #[must_use]
    pub fn verify(&self, rows: usize) -> f64 {
        self.verify[rows]
    }

    /// The most rows a step's policy considers (`MaxRows`).
    #[must_use]
    pub fn max_rows(&self) -> usize {
        self.max_rows
    }

    /// The DSpark drafter's costs: up to 16 rows, unmeasured widths only relax
    /// towards the starting table (the policy DSpark was tuned with; 32 rows
    /// and the table's shape through the latest measurement made 8 DSpark
    /// users 3.6% slower) (`Dspark`).
    #[must_use]
    pub fn dspark(&self) -> Self {
        let mut c = self.clone();
        c.max_rows = 16;
        c.follow_shape = false;
        c
    }

    /// Starting costs of steps whose rows belong to several sessions (their
    /// rows route to more distinct experts than one session's) (`Batched`).
    pub fn batched() -> Self {
        let mut c = Self::default();
        c.start = BATCHED_START;
        c.verify = c.start;
        c
    }

    /// What drafting `tokens` tokens costs (`Draft`).
    #[must_use]
    pub fn draft(&self, tokens: usize) -> f64 {
        self.draft_base + self.draft_step * tokens as f64
    }

    /// One sample moves an estimate by at most 5%: a step that something else
    /// stalled (a cache spill, a long prefill beside it) can't by itself make
    /// a width look unaffordable. A width the policy doesn't choose is never
    /// timed again, so a pessimistic estimate would stay for the server's life:
    /// estimates not refreshed for 256 steps (`kStale`) relax towards the
    /// starting table scaled by the one-row cost (which follows the context
    /// depth), until the width is chosen and measured again (or towards the
    /// table's shape through the width just measured, when that is lower).
    /// Widths never measured follow that shape directly (`ObserveVerify`).
    pub fn observe_verify(&mut self, rows: usize, ms: f64) {
        if rows > self.max_rows {
            return;
        }
        let x = min_f64(ms, 2.0 * self.verify[rows]);
        ema(&mut self.verify[rows], x);
        self.age[rows] = 0;
        if !self.follow_shape {
            let scale = self.verify[1] / self.start[1];
            for r in 2..=self.max_rows {
                if r == rows {
                    continue;
                }
                self.age[r] += 1;
                if self.age[r] < Self::STALE {
                    continue;
                }
                if self.verify[r] > self.start[r] * scale {
                    ema(&mut self.verify[r], self.start[r] * scale);
                }
            }
            return;
        }
        // the starting table's shape through this measurement (its steps scaled
        // by the one-row cost)
        self.seen[rows] = true;
        let scale = self.verify[1] / self.start[1];
        for r in 2..=MAX_ROWS {
            if r == rows {
                continue;
            }
            let target = min_f64(
                self.start[r] * scale,
                self.verify[rows] + (self.start[r] - self.start[rows]) * scale,
            );
            if !self.seen[r] {
                // never measured: the table's shape, as of now
                self.verify[r] = target;
                continue;
            }
            self.age[r] += 1;
            if self.age[r] >= Self::STALE && self.verify[r] > target {
                ema(&mut self.verify[r], target);
            }
        }
    }

    /// Learns from drafting `tokens` tokens in `ms` milliseconds
    /// (`ObserveDraft`).
    pub fn observe_draft(&mut self, tokens: usize, ms: f64) {
        // the per-token part from the known base, the base from the rest
        if tokens > 0 {
            let x = max_f64(0.0, (ms - self.draft_base) / tokens as f64);
            ema(&mut self.draft_step, x);
        }
        let x = max_f64(0.0, ms - self.draft_step * tokens as f64);
        ema(&mut self.draft_base, x);
    }
}

/// The number of drafts (0 .. n) to verify after drafting n = `p.len()`,
/// given each draft's probability: argmax over W of E\[emitted\] / cost,
/// with E = 1 + the survival of each prefix and cost = the drafting already
/// spent + Verify(W+1). `draft_ms` is what the proposals cost (`None`: the
/// drafter's measured cost of n tokens, the C++ default of -1; copied
/// proposals cost nothing) (`ChooseDsparkWidth`).
#[must_use]
pub fn choose_dspark_width(
    p: &[f32],
    cal: &DsparkCalibration,
    cost: &DsparkCosts,
    draft_ms: Option<f64>,
) -> usize {
    let draft_ms = draft_ms.unwrap_or_else(|| cost.draft(p.len()));
    let mut survive = 1.0;
    let mut expect = 1.0;
    let mut best = 0;
    let mut best_rate = 1.0 / (draft_ms + cost.verify(1));
    // w + 1 <= MaxRows(), and p[w - 1] for w <= n
    for (w, &pw) in (1..cost.max_rows()).zip(p) {
        survive *= cal.estimate(pw);
        expect += survive;
        let rate = expect / (draft_ms + cost.verify(w + 1));
        if rate > best_rate {
            best_rate = rate;
            best = w;
        }
    }
    best
}

/// Widths of a batched cycle (several sessions in one verification step):
/// session i drafted n\[i\] = `p[i].len()` tokens whose calibrated survivals
/// are given by `cal[i]` from the drafter's probabilities p\[i\]\[..\]. Rows
/// are added one at a time to the session whose next draft is the most likely
/// to survive (each session's survival only falls along its drafts, so for
/// every row count that is the best allocation), and the count that maximises
/// E\[emitted\] / (drafting already spent + Verify(rows)) is kept. w\[i\]
/// receives each session's width (its rows minus the anchor); `cal` and `w`
/// have an entry per session (`ChooseDsparkBatchWidths`).
pub fn choose_dspark_batch_widths(
    p: &[&[f32]],
    cal: &[&DsparkCalibration],
    cost: &DsparkCosts,
    draft_ms: f64,
    w: &mut [usize],
) {
    let sessions = p.len();
    assert_eq!(cal.len(), sessions, "one calibration per session");
    let mut survive = [0.0f64; MAX_ROWS];
    let mut at = [0usize; MAX_ROWS];
    survive[..sessions].fill(1.0);
    w[..sessions].fill(0);
    let mut rows = sessions;
    let mut expect = sessions as f64;
    let mut best_rate = expect / (draft_ms + cost.verify(rows));
    let mut best_rows = rows;
    let mut order = [0usize; MAX_ROWS]; // the session each added row took
    while rows < cost.max_rows() {
        let mut pick = None;
        let mut gain = 0.0;
        for (i, (pi, ci)) in p.iter().zip(cal).enumerate() {
            let Some(&next) = pi.get(at[i]) else {
                continue; // at[i] >= n[i]
            };
            let g = survive[i] * ci.estimate(next);
            if pick.is_none() || g > gain {
                pick = Some(i);
                gain = g;
            }
        }
        let Some(pick) = pick else {
            break;
        };
        survive[pick] *= cal[pick].estimate(p[pick][at[pick]]);
        at[pick] += 1;
        order[rows] = pick;
        rows += 1;
        expect += gain;
        let rate = expect / (draft_ms + cost.verify(rows));
        if rate > best_rate {
            best_rate = rate;
            best_rows = rows;
        }
    }
    for &session in &order[sessions..best_rows] {
        w[session] += 1;
    }
}

/// Copy drafts (prompt lookup): per-request back-off. A copy that kept fewer
/// than half of its tokens skips the next copy opportunities (4, doubling to
/// 64; the drafter proposes meanwhile); a copy that kept at least half
/// clears it.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CopyBackoff {
    pub skip: usize,
    pub penalty: usize,
}

impl CopyBackoff {
    /// Whether this copy opportunity may copy; a skipped one counts down
    /// (`Copy`).
    #[must_use]
    pub fn copy(&mut self) -> bool {
        if self.skip > 0 {
            self.skip -= 1;
            return false;
        }
        true
    }

    /// A copy of `proposed` tokens kept `accepted` of them (`Observe`).
    pub fn observe(&mut self, proposed: usize, accepted: usize) {
        if 2 * accepted < proposed {
            self.penalty = (if self.penalty != 0 { 2 * self.penalty } else { 4 }).clamp(4, 64);
            self.skip = self.penalty;
        } else {
            self.penalty = 0;
        }
    }
}

/// Per-request back-off: every eight drafted cycles, when they emitted fewer
/// tokens per millisecond than plain decoding steps of the request's kind
/// would (times `min_gain`), skip drafting for a while (8 steps, doubling to
/// 64), then probe again. A lone request tolerates 3%: its eight-cycle rate is
/// noisy and drafting gains much more on average. Batched steps tolerate
/// nothing: with few rows left to draft in, the gain is small either way.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct DsparkBackoff {
    /// plain steps left before the next drafted cycle
    pub skip: usize,
    /// the last back-off length
    pub penalty: usize,
    pub tokens: f64,
    pub ms: f64,
    pub cycles: usize,
}

impl DsparkBackoff {
    /// The `min_gain` of a lone request (the C++ default argument).
    pub const LONE_MIN_GAIN: f64 = 0.97;

    /// Whether this cycle may draft; a skipped one counts down (`Draft`).
    #[must_use]
    pub fn draft(&mut self) -> bool {
        if self.skip > 0 {
            self.skip -= 1;
            return false;
        }
        true
    }

    /// A drafted cycle emitted `emitted` tokens in `cycle_ms`, where a plain
    /// step costs `plain_ms` (`Observe`).
    pub fn observe(&mut self, emitted: usize, cycle_ms: f64, plain_ms: f64, min_gain: f64) {
        self.tokens += emitted as f64;
        self.ms += cycle_ms;
        self.cycles += 1;
        if self.cycles < 8 {
            return;
        }
        let gain = self.tokens * plain_ms / max_f64(self.ms, 1e-3);
        self.tokens = 0.0;
        self.ms = 0.0;
        self.cycles = 0;
        if gain < min_gain {
            self.penalty = (if self.penalty != 0 { 2 * self.penalty } else { 8 }).clamp(8, 64);
            self.skip = self.penalty;
        } else {
            self.penalty = 0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bins_follow_the_edges() {
        let prior =
            [0.03, 0.08, 0.1, 0.15, 0.25, 0.3, 0.36, 0.48, 0.5, 0.65, 0.66, 0.82, 0.84, 0.95];
        let cal = DsparkCalibration::default();
        // a weight of 16 scales exactly: the estimate is the prior itself
        for (p, bin) in [
            (-1.0f32, 0),
            (0.0, 0),
            (0.15, 1),
            (0.5, 5),
            (0.899, 8),
            (0.9, 9),
            (0.949, 9),
            (0.95, 10),
            (0.98, 11),
            (0.99, 12),
            (0.998, 13),
            (1.0, 13),
            (f32::NAN, 9),
        ] {
            assert_eq!(cal.estimate(p), prior[bin], "p {p}");
        }
        assert_eq!(DsparkCalibration::dflash2(true).estimate(0.0), 0.18);
        assert_eq!(DsparkCalibration::dflash2(false).estimate(0.0), 0.10);
    }

    #[test]
    fn calibration_learns_and_forgets() {
        let mut cal = DsparkCalibration::default();
        cal.observe(0.0, true);
        assert_eq!(cal.estimate(0.0), (16.0 * 0.03 + 1.0) / 17.0);
        // 1024 outcomes stay; the next halves the counts
        let mut cal = DsparkCalibration::default();
        for _ in 0..1008 {
            cal.observe(0.05, false);
        }
        assert_eq!(cal.estimate(0.0), 16.0 * 0.03 / 1024.0);
        cal.observe(0.05, false);
        assert_eq!(cal.estimate(0.0), 16.0 * 0.03 * 0.5 / 512.5);
        assert_eq!(cal.estimate(0.95), 0.66, "other bins untouched");
    }

    #[test]
    fn costs() {
        let costs = DsparkCosts::default();
        assert_eq!((costs.max_rows(), costs.verify(1), costs.verify(32)), (32, 20.2, 105.5));
        assert_eq!(costs.draft(4), 2.8 + 0.25 * 4.0);
        let dspark = costs.dspark();
        assert_eq!((dspark.max_rows(), dspark.verify(2)), (16, 26.2));
        let batched = DsparkCosts::batched();
        assert_eq!((batched.max_rows(), batched.verify(1), batched.verify(32)), (32, 21.9, 140.6));

        // rows beyond the policy's are not measured
        let mut d = dspark.clone();
        d.observe_verify(17, 1.0);
        assert_eq!(d, dspark);

        // one sample moves by 5% of at most twice the estimate; widths never
        // measured follow the table's shape through it when that is lower
        let mut c = costs.clone();
        c.observe_verify(2, 1e9);
        assert_eq!(c.verify(2), 26.2 + 0.05 * (2.0 * 26.2 - 26.2));
        assert_eq!(c.verify(3), 31.0);
        let mut c = costs.clone();
        c.observe_verify(2, 0.0);
        let v2 = 26.2 + 0.05 * (0.0 - 26.2);
        assert_eq!((c.verify(2), c.verify(3)), (v2, v2 + (31.0 - 26.2) * 1.0));
        // DSpark's costs leave unmeasured widths at the table until stale
        let mut d = dspark.clone();
        d.observe_verify(2, 0.0);
        assert_eq!(d.verify(3), 31.0);

        // the per-token part first, then the base from the new step
        let mut c = costs.clone();
        c.observe_draft(2, 0.0);
        let step = 0.25 + 0.05 * (0.0 - 0.25);
        let base = 2.8 + 0.05 * (0.0 - 2.8);
        assert_eq!(c.draft(2), base + step * 2.0);
    }

    #[test]
    fn widths_without_drafts() {
        let cal = DsparkCalibration::default();
        let costs = DsparkCosts::default();
        assert_eq!(choose_dspark_width(&[], &cal, &costs, None), 0);
        let mut w = [7; 2];
        choose_dspark_batch_widths(&[&[], &[]], &[&cal, &cal], &costs, 0.0, &mut w);
        assert_eq!(w, [0, 0]);
    }

    #[test]
    fn backoffs_double_and_clear() {
        let mut copy = CopyBackoff::default();
        for penalty in [4, 8, 16, 32, 64, 64] {
            copy.observe(4, 1);
            assert_eq!((copy.skip, copy.penalty), (penalty, penalty));
        }
        for _ in 0..64 {
            assert!(!copy.copy());
        }
        assert!(copy.copy());
        copy.observe(4, 2);
        assert_eq!((copy.skip, copy.penalty), (0, 0));

        let mut backoff = DsparkBackoff::default();
        for penalty in [8, 16, 32, 64, 64] {
            // one token per 2 ms against 1 ms plain steps
            for _ in 0..7 {
                backoff.observe(1, 2.0, 1.0, DsparkBackoff::LONE_MIN_GAIN);
            }
            assert_eq!(backoff.cycles, 7);
            backoff.observe(1, 2.0, 1.0, DsparkBackoff::LONE_MIN_GAIN);
            assert_eq!((backoff.skip, backoff.penalty), (penalty, penalty));
            assert_eq!((backoff.tokens, backoff.ms, backoff.cycles), (0.0, 0.0, 0));
        }
        for _ in 0..64 {
            assert!(!backoff.draft());
        }
        assert!(backoff.draft());
        // as fast as plain steps: enough even for a batched step's 1.0
        for _ in 0..8 {
            backoff.observe(1, 1.0, 1.0, 1.0);
        }
        assert_eq!((backoff.skip, backoff.penalty), (0, 0));
    }
}
