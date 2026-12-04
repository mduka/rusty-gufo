//! The DSpark width policy (host only; `tests/spec/policy_test.cpp` of
//! `src/models/inkling2`): a verification step that something else stalled
//! must not stop drafting for the rest of the server's life.
//!
//! The policy drafts a token only while verifying it (a 2-row step) beats a
//! plain step, and only a 2-row step re-measures Verify(2). Before the fix one
//! slow 2-row sample (400 ms and more) lifted that estimate past what one draft
//! can pay at any acceptance, and it never came back (PR #1340 report).

use gufo_inkling2::dspark_policy::{
    DsparkCalibration, DsparkCosts, choose_dspark_batch_widths, choose_dspark_width,
};

fn drafts_one(cal: &DsparkCalibration, costs: &DsparkCosts, p: f32) -> bool {
    choose_dspark_width(&[p], cal, costs, None) == 1
}

/// Cycles at a confident draft (0.95) with the true costs (2-row 26.2 ms,
/// plain 20.2 ms scaled by `depth`) after one slow 2-row sample; returns how
/// many drafted.
fn two_row_steps(slow_ms: f64, depth: f64, cycles: usize) -> usize {
    let cal = DsparkCalibration::default();
    let mut costs = DsparkCosts::default();
    costs.observe_verify(2, slow_ms);
    let mut drafted = 0;
    for _ in 0..cycles {
        if drafts_one(&cal, &costs, 0.95) {
            costs.observe_verify(2, 26.2 * depth);
            drafted += 1;
        } else {
            costs.observe_verify(1, 20.2 * depth);
        }
    }
    drafted
}

#[test]
fn one_slow_sample() {
    for slow in [300.0, 400.0, 650.0, 5000.0] {
        // one sample moves the estimate by at most 5%: still drafting at once
        let mut costs = DsparkCosts::default();
        costs.observe_verify(2, slow);
        let now = drafts_one(&DsparkCalibration::default(), &costs, 0.95);
        let steps = two_row_steps(slow, 1.0, 10000);
        assert!(
            now && steps >= 9000,
            "{slow:6.0} ms: Verify(2) {:.1}, drafts next {now}, 2-row steps {steps}",
            costs.verify(2)
        );
    }
}

/// A sustained slow phase (e.g. a neighbour's prefill) raises the estimate
/// past paying; once it ends, the stale estimate relaxes and drafting resumes.
#[test]
fn sustained_slow_phase() {
    let cal = DsparkCalibration::default();
    let mut costs = DsparkCosts::default();
    for _ in 0..200 {
        costs.observe_verify(2, 400.0);
    }
    let stuck = !drafts_one(&cal, &costs, 0.95);
    let mut drafted = 0;
    for _ in 0..2000 {
        if drafts_one(&cal, &costs, 0.95) {
            costs.observe_verify(2, 26.2);
            drafted += 1;
        } else {
            costs.observe_verify(1, 20.2);
        }
    }
    assert!(
        stuck && drafted >= 1000 && costs.verify(2) <= 30.0,
        "sustained: stopped drafting {stuck}, 2-row steps after {drafted}, Verify(2) {:.1}",
        costs.verify(2)
    );
}

/// A 2-row step that really costs too much keeps losing: relaxation retries
/// it only now and then.
#[test]
fn expensive_two_row_step() {
    let cal = DsparkCalibration::default();
    let mut costs = DsparkCosts::default();
    let mut drafted = 0;
    for _ in 0..20000 {
        if drafts_one(&cal, &costs, 0.95) {
            costs.observe_verify(2, 60.0);
            drafted += 1;
        } else {
            costs.observe_verify(1, 20.2);
        }
    }
    assert!(drafted <= 2000, "expensive: 2-row steps {drafted} of 20000");
}

/// Batched verification up to `DsparkCosts::MAX_ROWS` rows: an 8-session
/// batch with high draft confidence allocates drafts beyond 8 total rows.
#[test]
fn batch_beyond_eight_rows() {
    const B: usize = 8;
    let cal = DsparkCalibration::default();
    let costs = DsparkCosts::batched();
    let p_hi = [[0.95f32; 2]; B];
    let pp = p_hi.each_ref().map(|p| p.as_slice());
    let cp = [&cal; B];
    let mut w = [0; B];
    choose_dspark_batch_widths(&pp, &cp, &costs, 3.0, &mut w);
    let total_drafts: usize = w.iter().sum();
    assert!(
        total_drafts != 0 && B + total_drafts <= DsparkCosts::MAX_ROWS,
        "batch B=8 high-conf: {total_drafts} drafts (total rows {})",
        B + total_drafts
    );
}
