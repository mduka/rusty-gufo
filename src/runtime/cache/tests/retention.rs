//! Port of `tests/cache/retention_test.cpp`.

mod index_fixture;

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use gufo_cache::testing::{FakeAdapter, FakeSlot, FakeStream, opaque_payload};
use gufo_cache::{
    Adapter, CaptureCandidate, CapturePlanRequest, Checkpoint, CheckpointChunk, CheckpointId,
    CheckpointPurpose, CheckpointRequest, ComponentDescriptor, ComponentId, ComponentPosition,
    Error, ExecutionHistory, HostMemory, InputIdentity, LeasedSlot, MutationGuard, OpaqueMemory,
    Payload, PayloadRequest, PersistencePin, PrefixIndex, PrefixQuery, ResourceCategory,
    ResourceCharge, ResourceLedger, ResourceLimits, RetentionAction, RetentionPolicy,
    RetentionPurpose, RetentionReason, RetentionRequest, Rows, SlotId, StopSource, StopToken,
    Token, grid_limit, plan_captures,
};
use index_fixture::{INDEX_COMPONENTS, INDEX_LIMITS, Log, try_index_checkpoint};

use RetentionPurpose::{BranchPoint, Continuation, History, Retry};

fn request(tokens: &[Token], purpose: RetentionPurpose) -> RetentionRequest<'_> {
    RetentionRequest::new(tokens, vec![1], Vec::new()).with_purpose(purpose)
}

struct Fixture {
    policy: RetentionPolicy,
    log: Arc<Log>,
    ledger: ResourceLedger,
}

impl Fixture {
    fn new(limit: usize) -> Self {
        let ledger = ResourceLedger::new(INDEX_LIMITS);
        let log = Arc::new(Log::default());
        let index = PrefixIndex::new(&ledger).expect("index");
        let mut policy =
            RetentionPolicy::new(&ledger, index, Some(log.clone()), limit).expect("policy");
        policy.index_mut().register(vec![1], &INDEX_COMPONENTS, None).expect("register");
        Self { policy, log, ledger }
    }

    fn add(&mut self, tokens: &[Token]) -> CheckpointId {
        self.add_with(tokens, Continuation, 0, CheckpointId::default(), true, &[])
    }

    fn add_as(&mut self, tokens: &[Token], purpose: RetentionPurpose) -> CheckpointId {
        self.add_with(tokens, purpose, 0, CheckpointId::default(), true, &[])
    }

    fn add_with(
        &mut self,
        tokens: &[Token],
        purpose: RetentionPurpose,
        stable: Rows,
        source: CheckpointId,
        preserve: bool,
        input: &[u8],
    ) -> CheckpointId {
        let mut r = RetentionRequest::new(tokens, vec![1], input.to_vec()).with_purpose(purpose);
        r.stable = stable;
        r.source = source;
        r.preserve_source = preserve;
        let ledger = self.ledger.clone();
        assert!(self.policy.admit(&r, &mut || try_index_checkpoint(
            &ledger,
            tokens,
            &[1],
            input,
            &INDEX_COMPONENTS,
            None
        )));
        self.log.last().checkpoint
    }

    fn admit(&mut self, tokens: &[Token], purpose: RetentionPurpose) -> bool {
        let ledger = self.ledger.clone();
        self.policy.admit(&request(tokens, purpose), &mut || {
            try_index_checkpoint(&ledger, tokens, &[1], &[], &INDEX_COMPONENTS, None)
        })
    }

    fn cached(&self, tokens: &[Token]) -> Rows {
        self.cached_input(tokens, &[])
    }

    fn cached_input(&self, tokens: &[Token], input: &[u8]) -> Rows {
        self.policy
            .index()
            .cached_prefix_tokens(&PrefixQuery::new(vec![1], tokens, input.to_vec()))
            .expect("cached")
    }

    fn rank(&self, id: CheckpointId) -> u32 {
        self.policy.rank(id).expect("rank")
    }
}

struct Empty;

impl MutationGuard<FakeSlot> for Empty {
    fn before_overwrite(
        &self,
        _: &FakeSlot,
        _: ComponentId,
        _: Rows,
        _: Rows,
    ) -> gufo_cache::Result<()> {
        Ok(())
    }

    fn before_release(&self, _: &FakeSlot, _: ComponentId, _: Rows, _: Rows) {}
}

fn plan(
    prompt: Rows,
    reused: Rows,
    stable: Rows,
    common: Rows,
    learn: bool,
    retained: &[Rows],
    limit: usize,
) -> CapturePlanRequest<'_> {
    CapturePlanRequest {
        prompt,
        reused,
        stable,
        common,
        grid: true,
        learn,
        already_retained: retained,
        grid_limit: limit,
        branch_points: &[],
    }
}

#[test]
fn planning() {
    let adapter = FakeAdapter::new(4);
    let slot = adapter.create_slot(Arc::new(Empty)).expect("slot");
    let captures = |r: CapturePlanRequest<'_>| plan_captures(&adapter, &slot, &r).expect("plan");
    let result = captures(plan(10000, 0, 1500, 0, true, &[], 4));
    let expected = [1500, 2048, 4096, 6144, 8192, 10000];
    assert_eq!(result.iter().map(|c| c.boundary).collect::<Vec<_>>(), expected);
    for c in &result {
        assert_eq!(c.splits_pass, c.boundary == 1500);
    }
    let result = captures(plan(2176, 0, 0, 0, true, &[], 4));
    assert!(result.len() == 1 && result[0].boundary == 2176);
    let result = captures(plan(2177, 0, 0, 0, true, &[], 4));
    assert!(result.len() == 2 && result[0].boundary == 2048);
    // Less than 512 improvement: no learned point or grid.
    assert_eq!(captures(plan(5000, 4000, 4500, 4511, true, &[], 4)).len(), 3);
    let result = captures(plan(6000, 4000, 4500, 4512, true, &[], 4));
    assert!(result.len() == 3 && result[1].boundary == 4500 && result[1].required);
    let result = captures(plan(6000, 4000, 4500, 4600, true, &[], 4));
    assert!(result.len() == 4 && result[2].purpose == CheckpointPurpose::Learned);
    // A branch point may lie close to the prompt's end, unlike a learned one.
    let branched = |prompt, reused, stable, branch: &[Rows]| {
        captures(CapturePlanRequest {
            branch_points: branch,
            ..plan(prompt, reused, stable, 0, false, &[], 4)
        })
    };
    let result = branched(6000, 4000, 4500, &[5980]);
    assert!(
        result.len() == 4
            && result[2].boundary == 5980
            && !result[2].required
            && result[2].purpose == CheckpointPurpose::Learned
    );
    // Less than 512 improvement over the reused prefix.
    assert_eq!(branched(6000, 4000, 4500, &[4400]).len(), 3);
    // Coalesces with the grid point 4 tokens before it.
    let result = branched(10000, 0, 1500, &[4100]);
    assert!(
        result.len() == 6
            && result[2].boundary == 4096
            && result[2].purpose == CheckpointPurpose::Learned
    );
    assert!(
        plan_captures(
            &adapter,
            &slot,
            &CapturePlanRequest { branch_points: &[6001], ..plan(6000, 0, 0, 0, false, &[], 4) }
        )
        .is_err()
    );
    adapter.set_prefill_pass_rows(2000).expect("pass");
    let result = captures(plan(10000, 0, 1501, 0, true, &[], 4));
    assert!(result[0].boundary == 1501 && result[0].required && result[0].splits_pass);
    assert!(result[1].boundary == 2048 && result[1].splits_pass);
    assert!(result[2].boundary == 4000 && !result[2].splits_pass);
    assert!(captures(CapturePlanRequest::default()).is_empty());
    let retained = [2048];
    let result = captures(plan(4096, 0, 0, 0, false, &retained, 4));
    assert!(result.len() == 1 && result[0].boundary == 4096);
    // Wide passes alone still take grid points inside them.
    adapter.set_prefill_pass_rows(16384).expect("pass");
    let result = captures(plan(10000, 0, 1500, 0, false, &[], 4));
    assert!(result.len() == 6 && result[1].boundary == 2048 && result[1].splits_pass);
    // The adapter places optional captures inside a pass.
    adapter.set_capture_margin(140);
    let result = captures(plan(8330, 0, 0, 0, false, &[], 4));
    assert!(
        result.len() == 5
            && result[0].boundary == 2048
            && result[2].boundary == 6144
            && result[3].boundary == 8190
            && result[3].purpose == CheckpointPurpose::Grid
            && result[3].splits_pass
            && result[4].boundary == 8330
    );
    adapter.set_capture_margin(0);
    // A small budget keeps only the shallowest grid; a retained one still
    // counts.
    adapter.set_prefill_pass_rows(2048).expect("pass");
    let result = captures(plan(10000, 0, 1500, 0, false, &[], 1));
    assert!(
        result.len() == 3
            && result[1].boundary == 2048
            && result[1].purpose == CheckpointPurpose::Grid
    );
    let result = captures(plan(10000, 0, 1500, 0, false, &retained, 1));
    assert!(result.len() == 2 && result[1].boundary == 10000);
    assert_eq!(captures(plan(10000, 0, 1500, 0, false, &[], 0)).len(), 2);
    // Grid points on pass ends, or halfway through a pass of 8192 rows or
    // more: each snaps to the stop before it, once, and one with none past
    // the reused prefix is dropped. Required and branch points still split
    // passes.
    adapter.set_grid_on_pass_ends(true);
    adapter.set_prefill_pass_rows(16384).expect("pass");
    let boundaries =
        |result: &[CaptureCandidate]| -> Vec<Rows> { result.iter().map(|c| c.boundary).collect() };
    let result = captures(plan(17287, 0, 0, 0, false, &[], 4));
    assert_eq!(boundaries(&result), vec![8192, 16384, 17287]);
    assert!(result[0].purpose == CheckpointPurpose::Grid && result[0].splits_pass);
    assert!(result[1].purpose == CheckpointPurpose::Grid && !result[1].splits_pass);
    // After a reused prefix, the half is that of the pass that follows it.
    let result = captures(plan(17287, 8192, 0, 0, false, &[], 4));
    assert_eq!(boundaries(&result), vec![8192, 12288, 17287]);
    assert!(result[1].splits_pass);
    adapter.set_prefill_pass_rows(12000).expect("pass");
    let result = captures(plan(17287, 0, 0, 0, false, &[], 4));
    assert_eq!(boundaries(&result), vec![4096, 12000, 17287]);
    adapter.set_prefill_pass_rows(4096).expect("pass");
    let result = captures(plan(17287, 0, 0, 0, false, &[], 4));
    assert!(result.len() == 5 && result[0].boundary == 4096 && result[3].boundary == 16384);
    adapter.set_prefill_pass_rows(6000).expect("pass");
    let result = captures(plan(17287, 0, 0, 0, false, &[], 4));
    assert_eq!(boundaries(&result), vec![6000, 12000, 17287]);
    let result = captures(plan(9000, 0, 0, 0, false, &[], 4));
    assert_eq!(boundaries(&result), vec![6000, 9000]);
    adapter.set_prefill_pass_rows(16384).expect("pass");
    let result = branched(17287, 0, 1500, &[4100]);
    assert_eq!(boundaries(&result), vec![1500, 4100, 8192, 16384, 17287]);
    assert!(result[0].required);
    adapter.set_grid_on_pass_ends(false);
    adapter.set_prefill_pass_rows(2048).expect("pass");
    // Flash-Next keeps about 133 MB of private state per checkpoint.
    assert_eq!(grid_limit(2 << 30, 133_100_000), 1);
    assert_eq!(grid_limit(8 << 30, 133_100_000), 4);
    assert_eq!(grid_limit(1 << 30, 133_100_000), 0);
    assert_eq!(grid_limit(1 << 30, 0), 4);
}

#[test]
fn branches() {
    for branched in [false, true] {
        let mut f = Fixture::new(4);
        f.add(&[9, 9, 9]);
        let root = f.add(&[1, 2, 3]);
        f.add(&[1, 2, 3, 4, 4]);
        if branched {
            f.add(&[1, 2, 3, 5, 5]);
        } else {
            f.add(&[7, 7]);
        }
        assert_eq!(f.rank(root), if branched { 3 } else { 2 });
        f.add(&[8, 8, 8, 8]);
        assert_eq!(f.cached(&[1, 2, 3, 6]), if branched { 3 } else { 0 });
        assert_eq!(f.cached(&[9, 9, 9, 1]), if branched { 0 } else { 3 });
    }
    {
        let mut f = Fixture::new(8);
        f.add(&[9, 9, 9]);
        f.add(&[7, 7, 7]);
        let learned = f.add_as(&[1, 2, 3], BranchPoint);
        f.add(&[1, 2, 3, 4, 4]);
        let incoming = [1, 2, 3, 5, 5];
        let mut r = request(&incoming, Continuation);
        r.source = learned;
        r.preserve_source = false;
        let ledger = f.ledger.clone();
        let mut attempt = 0;
        assert!(f.policy.admit(&r, &mut || {
            attempt += 1;
            if attempt == 1 {
                return Err(Error::Exhausted);
            }
            try_index_checkpoint(&ledger, &incoming, &[1], &[], &INDEX_COMPONENTS, None)
        }));
        assert!(f.cached(&[1, 2, 3, 6]) == 3 && f.cached(&[9, 9, 9, 1]) == 0);
    }
    {
        let mut f = Fixture::new(4);
        f.add(&[9, 9, 9]);
        let shallow = f.add_as(&[1, 2, 3], BranchPoint);
        let deep = f.add_as(&[1, 2, 3, 4, 5], BranchPoint);
        f.add(&[1, 2, 3, 4, 5, 6]);
        assert!(f.rank(shallow) == 2 && f.rank(deep) == 3);
        f.add(&[8, 8, 8]);
        assert!(f.cached(&[1, 2, 3, 7]) == 0 && f.cached(&[1, 2, 3, 4, 5, 7]) == 5);
    }
    {
        let mut f = Fixture::new(2);
        f.add_as(&[1, 2, 3], BranchPoint);
        // An exact replacement keeps learned status.
        f.add(&[1, 2, 3]);
        let id = f.log.last().checkpoint;
        f.add(&[1, 2, 3, 4]);
        assert_eq!(f.rank(id), 3);
    }
}

#[test]
fn ranks_and_sources() {
    let mut f = Fixture::new(4);
    let root = f.add(&[1, 2]);
    let retry = f.add_with(&[1, 2, 3], Retry, 2, CheckpointId::default(), true, &[]);
    let history = f.add_as(&[1, 2, 3, 4], History);
    let tail = f.add(&[1, 2, 3, 4, 5]);
    assert!(f.rank(retry) == 0 && f.rank(history) == 1 && f.rank(root) == 2 && f.rank(tail) == 3);
    f.add(&[7, 7]);
    assert_eq!(f.log.previous().checkpoint, retry);
    f.add(&[8, 8]);
    assert_eq!(f.log.previous().checkpoint, history);
    for preserve in [true, false] {
        let mut g = Fixture::new(2);
        let other = g.add(&[9, 9]);
        let source = g.add(&[1, 2]);
        g.add_with(&[1, 2, 3], Continuation, 0, source, preserve, &[]);
        assert!(g.cached(&[9, 9, 1]) == 2 && g.log.previous().checkpoint == source);
        g.policy.touch(other).expect("touch");
        g.add(&[7, 7]);
        // Touch advances LRU.
        assert_eq!(g.cached(&[9, 9, 1]), 2);
    }
    {
        let mut g = Fixture::new(3);
        let root_id = g.add(&[1, 2]);
        g.add(&[9, 9]);
        let old_tail = g.add(&[1, 2, 3, 4]);
        g.add_with(&[1, 2, 5], Continuation, 0, root_id, true, &[]);
        assert_eq!(g.log.previous().checkpoint, old_tail);
        assert_eq!(g.log.previous().reason, RetentionReason::EditedTail);
    }
    {
        let mut g = Fixture::new(1);
        g.add(&[1, 2]);
        let t = [9];
        let mut called = false;
        let ledger = g.ledger.clone();
        assert!(!g.policy.admit(&request(&t, History), &mut || {
            called = true;
            try_index_checkpoint(&ledger, &t, &[1], &[], &INDEX_COMPONENTS, None)
        }));
        assert!(!called && g.policy.size() == 1);
    }
    {
        let mut g = Fixture::new(2);
        let a = g.add_with(&[1, 2], Continuation, 0, CheckpointId::default(), true, &[1]);
        g.add_with(&[1, 2, 3], Continuation, 0, CheckpointId::default(), true, &[2]);
        // Image identities never cover each other.
        assert_eq!(g.rank(a), 3);
    }
}

#[test]
fn reused_exact_retry_outlives_an_unrelated_cold_retry() {
    let mut f = Fixture::new(128);
    f.add(&[1, 2, 3]);
    let retry = f.add_with(&[1, 2, 3, 4], Retry, 3, CheckpointId::default(), true, &[]);
    assert_eq!(f.rank(retry), 0);
    f.policy.touch(retry).expect("touch");
    assert_eq!(f.rank(retry), 3);
    let other = [9, 10, 11];
    assert!(!f.policy.reclaim(&request(&other, Retry)));
    assert_eq!(f.cached(&[1, 2, 3, 4]), 4);
}

#[test]
fn reused_exact_retry_yields_to_its_own_continuation() {
    // Reuse protection does not pin a retry against the history it
    // started: a continuation extending the exact prompt still replaces it
    // first.
    let mut f = Fixture::new(128);
    f.add(&[1, 2, 3]);
    let retry = f.add_with(&[1, 2, 3, 4], Retry, 3, CheckpointId::default(), true, &[]);
    f.policy.touch(retry).expect("touch");
    assert_eq!(f.rank(retry), 3);
    let longer = [1, 2, 3, 4, 5];
    assert!(f.policy.reclaim(&request(&longer, Continuation)));
    assert_eq!(f.log.last().action, RetentionAction::Removed);
    assert_eq!(f.log.last().checkpoint, retry);
    assert_eq!(f.cached(&[1, 2, 3, 4]), 3);
}

/// A resumed turn admits its stable boundary and a full-prompt retry copy,
/// both marked reused. Only a restore protects the retry: otherwise the
/// next pressure evicts the boundary the conversation's next turn resumes
/// from and keeps the copy only an unchanged retry can use
/// (`WarmTurnRetryCopyYieldsToItsStableBoundary`, Gufo #1938).
#[test]
fn warm_turn_retry_copy_yields_to_its_stable_boundary() {
    let mut f = Fixture::new(3);
    let stable = [1, 2, 3, 4];
    let prompt = [1, 2, 3, 4, 5, 6];
    for (tokens, purpose) in [(&stable[..], Continuation), (&prompt[..], Retry)] {
        let mut r = request(tokens, purpose);
        r.stable = 4;
        r.reused = true;
        r.reused_tokens = 3;
        let ledger = f.ledger.clone();
        assert!(f.policy.admit(&r, &mut || try_index_checkpoint(
            &ledger,
            tokens,
            &[1],
            &[],
            &INDEX_COMPONENTS,
            None
        )));
    }
    let retry = f.log.last().checkpoint;
    assert_eq!(f.rank(retry), 0);
    f.add(&[9, 9]);
    f.add(&[8, 8]);
    assert_eq!(f.log.previous().checkpoint, retry);
    assert_eq!(f.cached(&[1, 2, 3, 4, 7]), 4);
    // Restoring the copy still protects it, as for an unrelated cold retry.
    let mut g = Fixture::new(128);
    g.add(&stable);
    let mut r = request(&prompt, Retry);
    r.stable = 4;
    r.reused = true;
    let ledger = g.ledger.clone();
    assert!(g.policy.admit(&r, &mut || try_index_checkpoint(
        &ledger,
        &prompt,
        &[1],
        &[],
        &INDEX_COMPONENTS,
        None
    )));
    let restored = g.log.last().checkpoint;
    assert_eq!(g.rank(restored), 0);
    g.policy.touch(restored).expect("touch");
    assert_eq!(g.rank(restored), 3);
}

/// A later capture of the same prompt keeps the protection a restore gave
/// it: exact replacement carries the restore over. A retry restored from
/// disk has no RAM record to touch; its new RAM copy at the restored
/// frontier is protected like one restored from RAM
/// (`RestoredRetryKeepsItsProtection`, Gufo #1938).
#[test]
fn restored_retry_keeps_its_protection() {
    let prompt = [1, 2, 3, 4];
    let admit = |f: &mut Fixture, reused_tokens: Rows| {
        let mut r = request(&prompt, Retry);
        r.stable = 3;
        r.reused = true;
        r.reused_tokens = reused_tokens;
        let ledger = f.ledger.clone();
        assert!(f.policy.admit(&r, &mut || try_index_checkpoint(
            &ledger,
            &prompt,
            &[1],
            &[],
            &INDEX_COMPONENTS,
            None
        )));
        f.log.last().checkpoint
    };
    let mut f = Fixture::new(128);
    f.add(&[1, 2, 3]);
    let retry = f.add_with(&prompt, Retry, 3, CheckpointId::default(), true, &[]);
    f.policy.touch(retry).expect("touch");
    let copy = admit(&mut f, 3);
    assert_ne!(copy, retry);
    assert_eq!(f.rank(copy), 3);
    let mut g = Fixture::new(128);
    g.add(&[1, 2, 3]);
    let copy = admit(&mut g, prompt.len() as Rows);
    assert_eq!(g.rank(copy), 3);
}

#[test]
fn shared_grid_before_the_actual_divergence_is_a_fork() {
    let mut f = Fixture::new(128);
    let root = vec![7; 8];
    let grid = f.add_as(&root, History);
    let mut left = root.clone();
    left.extend([8; 8]);
    let mut right = left.clone();
    left.push(9);
    right.push(10);
    let a = f.add(&left);
    let b = f.add(&right);
    assert_eq!(f.rank(grid), 3);
    // A normal retry cannot remove the only common fallback for compaction.
    let mut retry = request(&left, Retry);
    retry.reused = true;
    retry.reused_tokens = root.len() as Rows;
    retry.source = grid;
    assert!(!f.policy.reclaim(&retry));
    f.policy.remove(a).expect("remove");
    assert_eq!(f.rank(grid), 1);
    f.policy.remove(b).expect("remove");
}

#[test]
fn long_prefix_relations_after_replacement() {
    let mut f = Fixture::new(4);
    let prefix = vec![7; 131072];
    let mut left = prefix.clone();
    let mut right = prefix.clone();
    left.push(8);
    right.push(9);
    let root = f.add(&prefix);
    let a = f.add(&left);
    let b = f.add(&right);
    // Both continuations need their fork.
    assert_eq!(f.rank(root), 3);
    f.policy.remove(a).expect("remove");
    assert_eq!(f.rank(root), 2);
    // Reuse the removed record's slot with a shorter, unrelated
    // conversation.
    let unrelated = f.add(&[1, 2]);
    assert_eq!(f.rank(root), 2);
    f.policy.remove(b).expect("remove");
    assert_eq!(f.rank(root), 3);
    f.add_with(&right, Continuation, 0, CheckpointId::default(), true, &[42]);
    // Another input cannot cover the prefix.
    assert_eq!(f.rank(root), 3);
    f.policy.remove(unrelated).expect("remove");
    f.add(&right);
    assert_eq!(f.rank(root), 2);
    // Replace the same boundary.
    f.add_as(&right, BranchPoint);
    assert_eq!(f.rank(root), 2);
    f.add(&[10, 11]);
    f.add(&[12, 13]);
    // A covered root still loses at record pressure.
    assert_eq!(f.cached(&prefix), 0);
    assert_eq!(f.cached(&right), right.len() as Rows);
    assert_eq!(f.cached_input(&right, &[42]), right.len() as Rows);
}

#[test]
fn short_peers_do_not_cover_history() {
    for purpose in [Continuation, BranchPoint] {
        let mut f = Fixture::new(3);
        let root = f.add_as(&[1, 2], purpose);
        let short_tail = f.add(&[1, 2, 7]);
        let history = f.add_as(&[1, 2, 3, 4], History);
        // A shared system prefix cannot restore the deeper history's rows.
        assert_eq!(f.rank(history), 3);
        f.add_with(&[1, 2, 8], Continuation, 0, root, true, &[]);
        assert_eq!(f.log.previous().checkpoint, short_tail);
        assert_eq!(f.cached(&[1, 2, 3, 4, 5]), 4);
        assert_eq!(f.cached(&[1, 2, 8, 9]), 3);
        assert_eq!(f.cached(&[1, 2, 7, 9]), 2);
    }
    {
        let mut f = Fixture::new(3);
        let history = f.add_as(&[1, 2, 3, 4], History);
        f.add(&[1, 2, 3, 4, 5]);
        // A deeper peer really covers it.
        assert_eq!(f.rank(history), 1);
    }
    {
        let mut f = Fixture::new(3);
        let history = f.add_with(&[1, 2, 3, 4], History, 0, CheckpointId::default(), true, &[1]);
        f.add_with(&[1, 2, 3, 4, 5], Continuation, 0, CheckpointId::default(), true, &[2]);
        // Different inputs cannot cover it.
        assert_eq!(f.rank(history), 3);
    }
}

#[test]
fn history_byte_pressure_can_replace_old_families() {
    let mut f = Fixture::new(4);
    let old = f.add(&[9, 9]);
    f.add(&[8, 8]);
    let history = [1, 2];
    let mut attempts = 0;
    let ledger = f.ledger.clone();
    assert!(f.policy.admit(&request(&history, History), &mut || {
        attempts += 1;
        if attempts == 1 {
            return Err(Error::Exhausted);
        }
        try_index_checkpoint(&ledger, &history, &[1], &[], &INDEX_COMPONENTS, None)
    }));
    assert!(attempts == 2 && f.cached(&[1, 2, 3]) == 2);
    assert!(f.cached(&[9, 9, 1]) == 0 && f.cached(&[8, 8, 1]) == 2);
    assert_eq!(f.log.previous().checkpoint, old);
    assert_eq!(f.log.previous().reason, RetentionReason::ByteCapacity);
}

#[test]
fn current_turn_keeps_its_edit_boundaries() {
    let mut f = Fixture::new(4);
    let old = f.add(&[9, 9]);
    let early = f.add_as(&[1, 2], History);
    let later = f.add_as(&[1, 2, 3, 4], History);
    let source = f.add(&[1, 2, 3, 4, 5]);
    let protected_ids = [early, later];
    let incoming = [1, 2, 3, 4, 5, 6];
    let mut r = request(&incoming, Continuation);
    r.source = source;
    r.protected_checkpoints = &protected_ids;
    assert!(f.policy.reclaim(&r));
    assert_eq!(f.log.last().checkpoint, old);
    assert!(f.cached(&[1, 2, 7]) == 2 && f.cached(&[1, 2, 3, 4, 7]) == 4);
    // Protection lasts for the current turn only; the deeper history goes
    // first, as the shallow boundary may serve other prompts.
    r.protected_checkpoints = &[];
    assert!(f.policy.reclaim(&r));
    assert_eq!(f.log.last().checkpoint, later);
    assert!(f.cached(&[1, 2, 7]) == 2 && f.cached(&[1, 2, 3, 4, 7]) == 2);
}

/// Eight tokens of rows cost as much as one private state: shorter
/// checkpoints are cheap to recompute relative to the budget they hold.
const PRESSURE_COMPONENTS: [ComponentDescriptor; 2] =
    [ComponentDescriptor::append(1, 1, 64, 4), ComponentDescriptor::private(2, 1, 4096)];

struct PressureFixture {
    policy: RetentionPolicy,
    log: Arc<Log>,
    ledger: ResourceLedger,
}

impl PressureFixture {
    fn new(ram: usize) -> Self {
        let ledger = ResourceLedger::new(ResourceLimits::new(ram, ram, 0, ram));
        let log = Arc::new(Log::default());
        let index = PrefixIndex::new(&ledger).expect("index");
        let mut policy =
            RetentionPolicy::new(&ledger, index, Some(log.clone()), RetentionPolicy::RECORD_LIMIT)
                .expect("policy");
        policy.index_mut().register(vec![1], &PRESSURE_COMPONENTS, None).expect("register");
        Self { policy, log, ledger }
    }

    /// Each conversation executes separately, so no two share chunks.
    /// Admission reclaims through the byte-pressure order when full.
    fn add(&mut self, tokens: &[Token], purpose: RetentionPurpose, reused: bool) -> CheckpointId {
        self.add_turn(tokens, purpose, reused, 0)
    }

    fn add_turn(
        &mut self,
        tokens: &[Token],
        purpose: RetentionPurpose,
        reused: bool,
        turn: u64,
    ) -> CheckpointId {
        self.add_reused(tokens, purpose, reused, turn, 0)
    }

    fn add_reused(
        &mut self,
        tokens: &[Token],
        purpose: RetentionPurpose,
        reused: bool,
        turn: u64,
        reused_tokens: Rows,
    ) -> CheckpointId {
        let mut r = request(tokens, purpose);
        r.reused = reused;
        r.reused_tokens = reused_tokens;
        r.turn = turn;
        let ledger = self.ledger.clone();
        assert!(self.policy.admit(&r, &mut || try_index_checkpoint(
            &ledger,
            tokens,
            &[1],
            &[],
            &PRESSURE_COMPONENTS,
            None
        )));
        self.log.last().checkpoint
    }

    fn add_plain(&mut self, tokens: &[Token]) -> CheckpointId {
        self.add(tokens, Continuation, false)
    }

    fn reclaim(&mut self) -> CheckpointId {
        self.reclaim_keeping(&[])
    }

    fn reclaim_keeping(&mut self, keep: &[CheckpointId]) -> CheckpointId {
        let incoming = [99; 9];
        let mut r = request(&incoming, Continuation);
        r.protected_checkpoints = keep;
        assert!(self.policy.reclaim(&r));
        self.log.last().checkpoint
    }

    /// Admits and retires more than one RAM-budget turnover of deep
    /// conversations: earlier reuse ages out, nothing retained is evicted
    /// (`Turnover`).
    fn turnover(&mut self, mut first: Token) {
        let mut admitted = 0;
        while admitted <= self.ledger.limits().ram_bytes {
            let id = self.add_plain(&conversation(first, 16));
            self.policy.remove(id).expect("remove");
            first += 1;
            admitted += 4096 + 16 * 64;
        }
    }

    fn cached(&self, tokens: &[Token]) -> Rows {
        self.policy
            .index()
            .cached_prefix_tokens(&PrefixQuery::new(vec![1], tokens, Vec::new()))
            .expect("cached")
    }
}

fn conversation(first: Token, size: usize) -> Vec<Token> {
    (0..size).map(|i| first + (i as Token) * 1000).collect()
}

#[test]
fn cheap_checkpoints_give_way_first() {
    // An idle deep conversation outlives newer short requests once a
    // sixteenth of the budget was admitted after them: here under one
    // checkpoint. Retry copies still go before any cheap checkpoint.
    let mut f = PressureFixture::new(16 * 4096);
    let idle = f.add_plain(&conversation(1, 16));
    let first = f.add_plain(&conversation(2, 7));
    let second = f.add_plain(&conversation(3, 7));
    let mut retry_tokens = conversation(3, 7);
    retry_tokens.push(5);
    let mut retry = request(&retry_tokens, Retry);
    retry.stable = 7;
    let ledger = f.ledger.clone();
    assert!(f.policy.admit(&retry, &mut || try_index_checkpoint(
        &ledger,
        &retry_tokens,
        &[1],
        &[],
        &PRESSURE_COMPONENTS,
        None
    )));
    let copy = f.log.last().checkpoint;
    assert_eq!(f.reclaim(), copy);
    assert_eq!(f.reclaim(), first);
    assert_eq!(f.reclaim(), second);
    assert_eq!(f.reclaim(), idle);
}

/// A new short conversation keeps its recency until a sixteenth of the
/// budget is admitted after it. The next unrelated request then evicts a
/// stale deep conversation instead, and the short one's follow-up still
/// reuses its checkpoint.
#[test]
fn new_short_conversation_keeps_recency() {
    let mut f = PressureFixture::new(1 << 30);
    let idle = f.add_plain(&conversation(1, 16));
    let other = f.add_plain(&conversation(2, 16));
    let fresh = f.add_plain(&conversation(3, 7));
    assert_eq!(f.reclaim(), idle);
    assert_eq!(f.cached(&conversation(3, 7)), 7);
    assert_eq!(f.reclaim(), other);
    assert_eq!(f.reclaim(), fresh);
}

/// The grace protects a new short conversation against other short ones and
/// against deep conversations no request reused, never against a deep one a
/// request reused once its reuse aged out: that conversation's next turn
/// would prefill its whole history again
/// (`NewShortConversationYieldsToAReusedDeepOne`, Gufo #1938).
#[test]
fn new_short_conversation_yields_to_a_reused_deep_one() {
    // A sixteenth of this budget is under one short checkpoint, and the
    // short conversations below admit more than the budget after the resumed
    // one.
    let mut f = PressureFixture::new(16 * 4096);
    let resumed = f.add(&conversation(1, 16), Continuation, true);
    let idle = f.add_plain(&conversation(2, 16));
    let mut newest = CheckpointId::default();
    for first in 10..26 {
        newest = f.add_plain(&conversation(first, 7));
    }
    let mut victim = f.reclaim();
    while victim != idle {
        assert!(victim != resumed && victim != newest);
        victim = f.reclaim();
    }
    assert_eq!(f.cached(&conversation(10, 7)), 0);
    assert_eq!(f.cached(&conversation(25, 7)), 7);
    assert_eq!(f.reclaim(), newest);
    assert_eq!(f.reclaim(), resumed);
}

/// The lift keeps each conversation's own recency as a tiebreak: two reused
/// conversations both kept above a protected short checkpoint still leave
/// least recently used first, not deepest first
/// (`LiftedConversationsKeepTheirOrder`).
#[test]
fn lifted_conversations_keep_their_order() {
    let mut f = PressureFixture::new(16 * 4096);
    let older = f.add(&conversation(1, 16), Continuation, true);
    let deeper = f.add(&conversation(2, 24), Continuation, true);
    f.turnover(100);
    let shorter = f.add_plain(&conversation(3, 7));
    assert_eq!(f.reclaim_keeping(&[shorter]), older);
    assert_eq!(f.reclaim_keeping(&[shorter]), deeper);
}

/// Only a short checkpoint within its grace window, which no request
/// reused, lifts a reused conversation; an unreused deep one newer than it
/// then leaves first. A cheap reused conversation is not lifted itself
/// (`OnlyAGracedUnreusedShortPeerLifts`).
#[test]
fn only_a_graced_unreused_short_peer_lifts() {
    #[derive(Clone, Copy, PartialEq)]
    enum Peer {
        Graced,
        Aged,
        Restored,
    }
    for peer in [Peer::Graced, Peer::Aged, Peer::Restored] {
        let mut f = PressureFixture::new(16 * 4096);
        let resumed = f.add(&conversation(1, 16), Continuation, true);
        f.turnover(100);
        let idle = f.add_plain(&conversation(2, 16));
        let shorter = f.add_plain(&conversation(3, 7));
        if peer == Peer::Aged {
            let id = f.add_plain(&conversation(4, 16));
            f.policy.remove(id).expect("remove");
        }
        if peer == Peer::Restored {
            f.policy.touch(shorter).expect("touch");
        }
        let graced = peer == Peer::Graced;
        assert_eq!(f.reclaim_keeping(&[shorter]), if graced { idle } else { resumed });
        assert_eq!(f.reclaim_keeping(&[shorter]), if graced { resumed } else { idle });
    }
    let mut f = PressureFixture::new(16 * 4096);
    let resumed = f.add(&conversation(1, 7), Continuation, true);
    let idle = f.add_plain(&conversation(2, 16));
    let shorter = f.add_plain(&conversation(3, 7));
    assert_eq!(f.reclaim_keeping(&[shorter]), resumed);
    assert_eq!(f.reclaim_keeping(&[shorter]), idle);
}

/// Only a turn that continued from the cache lifts a conversation. A
/// restore alone, such as of a shared system prompt by another
/// conversation, keeps the restored checkpoint's own recency; exact
/// replacement keeps the flag of the turn that continued from cache
/// (`RestoreAloneDoesNotLift`).
#[test]
fn restore_alone_does_not_lift() {
    let mut f = PressureFixture::new(16 * 4096);
    let restored = f.add_plain(&conversation(1, 16));
    f.policy.touch(restored).expect("touch");
    f.turnover(100);
    let idle = f.add_plain(&conversation(2, 16));
    let shorter = f.add_plain(&conversation(3, 7));
    assert_eq!(f.reclaim_keeping(&[shorter]), restored);
    assert_eq!(f.reclaim_keeping(&[shorter]), idle);
    let mut g = PressureFixture::new(16 * 4096);
    g.add(&conversation(1, 16), Continuation, true);
    let replaced = g.add_plain(&conversation(1, 16));
    g.turnover(100);
    let other = g.add_plain(&conversation(2, 16));
    let newest = g.add_plain(&conversation(3, 7));
    assert_eq!(g.reclaim_keeping(&[newest]), other);
    assert_eq!(g.reclaim_keeping(&[newest]), replaced);
}

/// Reuse counts for the conversation's whole chain: a reused turn that
/// extends an earlier checkpoint lifts that checkpoint too
/// (`ReusedTurnLiftsItsCoveredHistory`).
#[test]
fn reused_turn_lifts_its_covered_history() {
    let mut f = PressureFixture::new(16 * 4096);
    let stem = f.add_plain(&conversation(1, 16));
    let turn = f.add_reused(&conversation(1, 24), Continuation, true, 0, 16);
    f.turnover(100);
    let idle = f.add_plain(&conversation(2, 16));
    let shorter = f.add_plain(&conversation(3, 7));
    assert_eq!(f.reclaim_keeping(&[shorter, turn]), idle);
    assert_eq!(f.reclaim_keeping(&[shorter, turn]), stem);
}

/// Committed opaque payloads, as the C++ tests' `make_shared<int>(0)` owners.
fn opaque(
    ledger: &ResourceLedger,
) -> impl FnMut(&PayloadRequest) -> gufo_cache::Result<Payload> + '_ {
    move |r| opaque_payload(ledger, r)
}

fn capture_with(
    history: &mut ExecutionHistory,
    ledger: &ResourceLedger,
    tokens: &[Token],
    positions: Vec<ComponentPosition>,
    rank: u32,
) -> gufo_cache::Result<Arc<Checkpoint>> {
    let request = CheckpointRequest {
        tokens,
        input: InputIdentity::plain(tokens.len() as Rows, Vec::new()),
        positions,
        purpose: CheckpointPurpose::Prompt,
        rank,
    };
    history.capture(&request, &mut opaque(ledger), None)
}

fn positions(ids: &[u32], rows: Rows) -> Vec<ComponentPosition> {
    ids.iter().map(|&id| ComponentPosition::new(id, rows)).collect()
}

/// A window is a fixed cost per checkpoint, like private state:
/// conversations whose window outweighs eight times their rows give way
/// first. Rows of 64 bytes and a 32-row window of 1,024-byte rows: cheap
/// below 64 tokens.
#[test]
fn short_window_checkpoints_are_cheap() {
    const WINDOWED: [ComponentDescriptor; 3] = [
        ComponentDescriptor::append(1, 1, 64, 4),
        ComponentDescriptor::window(2, 1, 1024, 4, 32),
        ComponentDescriptor::private(3, 1, 4),
    ];
    // A sixteenth of this budget is under one short checkpoint, so each one
    // ages out of its grace window when the next is admitted.
    const RAM: usize = 16 * 16384;
    let ledger = ResourceLedger::new(ResourceLimits::new(RAM, RAM, 0, RAM));
    {
        let log = Arc::new(Log::default());
        let mut index = PrefixIndex::new(&ledger).expect("index");
        index.register(vec![1], &WINDOWED, None).expect("register");
        let mut policy =
            RetentionPolicy::new(&ledger, index, Some(log.clone()), RetentionPolicy::RECORD_LIMIT)
                .expect("policy");
        let mut add = |tokens: &[Token]| {
            let n = tokens.len() as Rows;
            let mut history = ExecutionHistory::cold(&ledger, &WINDOWED, vec![1]).expect("history");
            assert!(policy.admit(&request(tokens, Continuation), &mut || capture_with(
                &mut history,
                &ledger,
                tokens,
                positions(&[1, 2, 3], n),
                1
            )));
            log.last().checkpoint
        };
        let idle = add(&conversation(1, 80));
        let first = add(&conversation(2, 16));
        let second = add(&conversation(3, 16));
        let newest = add(&conversation(4, 16));
        let mut reclaim = || {
            let incoming = [99; 9];
            assert!(policy.reclaim(&request(&incoming, Continuation)));
            log.last().checkpoint
        };
        assert_eq!(reclaim(), first);
        assert_eq!(reclaim(), second);
        assert_eq!(reclaim(), idle);
        assert_eq!(reclaim(), newest);
    }
    assert_eq!(ledger.snapshot().total_bytes, 0);
}

#[test]
fn reused_cheap_checkpoint_keeps_recency() {
    // A short checkpoint restored one request ago is not cheap any more.
    // The other short conversation is older than its grace window.
    let mut f = PressureFixture::new(16 * 4096);
    let idle = f.add_plain(&conversation(1, 16));
    let other = f.add_plain(&conversation(3, 7));
    let restored = f.add_plain(&conversation(2, 7));
    f.policy.touch(restored).expect("touch");
    assert_eq!(f.reclaim(), other);
    assert_eq!(f.reclaim(), idle);
    assert_eq!(f.reclaim(), restored);
}

#[test]
fn persisting_checkpoint_is_not_a_victim() {
    // While a disk job writes a checkpoint, removing it frees none of its
    // storage and only drops a restorable boundary from the index.
    let mut f = PressureFixture::new(1 << 30);
    let older = f.add_plain(&conversation(1, 16));
    let tokens = conversation(2, 16);
    let mut charges: Vec<ResourceCharge> = Vec::new();
    let ledger = f.ledger.clone();
    assert!(f.policy.admit(&request(&tokens, Continuation), &mut || {
        let mut history = ExecutionHistory::cold(&ledger, &PRESSURE_COMPONENTS, vec![1])?;
        let request = CheckpointRequest {
            tokens: &tokens,
            input: InputIdentity::plain(tokens.len() as Rows, Vec::new()),
            positions: positions(&[1, 2], tokens.len() as Rows),
            purpose: CheckpointPurpose::Prompt,
            rank: 1,
        };
        history.capture(
            &request,
            &mut |payload| {
                let pool =
                    ledger.reserve(ResourceCategory::BackingFree, payload.bytes)?.convert()?;
                let charge = pool.reserve_backing(payload.category)?.convert()?;
                charges.push(charge.clone());
                Payload::committed(charge, OpaqueMemory::region(payload.bytes))
            },
            None,
        )
    }));
    let written = f.log.last().checkpoint;
    let mut pins: Vec<PersistencePin> =
        charges.iter().map(|charge| charge.pin_persistence().expect("pin")).collect();
    // The written checkpoint is newer, so it would otherwise go second.
    f.policy.touch(older).expect("touch");
    assert_eq!(f.reclaim(), older);
    let incoming = [99; 9];
    assert!(!f.policy.reclaim(&request(&incoming, Continuation)));
    pins.clear();
    assert_eq!(f.reclaim(), written);
}

#[test]
fn retry_copy_replaces_its_nearby_source() {
    // An unchanged retry restored from its stable boundary may replace that
    // boundary with the full-prompt copy, never another conversation's
    // checkpoint, and not when the gap exceeds the framing.
    let mut f = PressureFixture::new(1 << 30);
    let other = f.add_plain(&conversation(1, 16));
    let stable = conversation(2, 7);
    let source = f.add_plain(&stable);
    let mut retry = stable.clone();
    retry.push(5);
    let mut r = request(&retry, Retry);
    r.stable = 7;
    r.source = source;
    // Disk-only staging protects its source explicitly; the nearby-source
    // shortcut honors that protection.
    let protected_ids = [source];
    r.protected_checkpoints = &protected_ids;
    assert!(!f.policy.reclaim(&r));
    assert_eq!(f.cached(&stable), stable.len() as Rows);
    assert_eq!(f.cached(&conversation(1, 16)), 16);
    r.protected_checkpoints = &[];
    assert!(f.policy.reclaim(&r));
    assert_eq!(f.log.last().checkpoint, source);
    assert!(!f.policy.reclaim(&r));
    let mut far = conversation(1, 16);
    far.resize(16 + 65, 3);
    let mut distant = request(&far, Retry);
    distant.stable = 16;
    distant.source = other;
    assert!(!f.policy.reclaim(&distant));
}

#[test]
fn resumed_retry_reclaims_covered_history() {
    let mut f = PressureFixture::new(1 << 30);
    let old = conversation(1, 16);
    let ancestor = f.add_plain(&old[..8]);
    f.add_plain(&old);
    let unrelated = conversation(2, 16);
    f.add_plain(&unrelated);
    let fork = conversation(3, 8);
    f.add_plain(&fork);
    let mut left = fork.clone();
    let mut right = fork.clone();
    left.push(10);
    right.push(20);
    f.add_plain(&left);
    f.add_plain(&right);
    let current = conversation(4, 7);
    let source = f.add_plain(&current[..4]);
    let stable = f.add_plain(&current);
    let protected_ids = [source, stable];
    let mut prompt = current.clone();
    prompt.push(5);
    let mut r = request(&prompt, Retry);
    r.stable = 7;
    r.protected_checkpoints = &protected_ids;
    // An optional cold retry cannot evict another conversation's history.
    assert!(!f.policy.reclaim(&r));
    let mut longer = prompt.clone();
    longer.resize(prompt.len() + 65, 77);
    let mut distant = request(&longer, Retry);
    distant.stable = 7;
    distant.reused = true;
    distant.reused_tokens = 4;
    distant.protected_checkpoints = &protected_ids;
    assert!(
        !f.policy.reclaim(&distant),
        "large resumed prompt displaced covered history for a retry"
    );
    r.reused = true;
    r.reused_tokens = current.len() as Rows;
    assert!(f.policy.reclaim(&r), "resumed retry starved behind covered history");
    assert_eq!(f.log.last().checkpoint, ancestor);
    assert_eq!(f.cached(&old), old.len() as Rows);
    assert_eq!(f.cached(&unrelated), unrelated.len() as Rows);
    assert_eq!(f.cached(&fork), fork.len() as Rows);
    assert_eq!(f.cached(&current[..4]), 4);
    assert_eq!(f.cached(&current), current.len() as Rows);
    // Last copies, branching prefixes and the current turn's edit
    // boundaries remain protected.
    assert!(!f.policy.reclaim(&r));
}

/// An unchanged retry resumed from its stable boundary would save only the
/// framing with a full-prompt copy. It must not evict the conversation's own
/// grid below that boundary: an edit of the last turn resumes there. Its
/// source may still advance.
#[test]
fn short_retry_keeps_its_own_edit_history() {
    for source_protected in [true, false] {
        let mut f = PressureFixture::new(1 << 30);
        let other = conversation(1, 16);
        f.add_plain(&other);
        let current = conversation(2, 16);
        let _grid = f.add(&current[..8], History, false);
        let stable = f.add_plain(&current);
        let mut prompt = current.clone();
        prompt.push(5);
        let mut r = request(&prompt, Retry);
        r.stable = 16;
        r.reused = true;
        r.reused_tokens = current.len() as Rows;
        r.source = stable;
        let protected_ids = [stable];
        if source_protected {
            r.protected_checkpoints = &protected_ids;
        }
        assert_eq!(f.policy.reclaim(&r), !source_protected);
        if !source_protected {
            assert_eq!(f.log.last().checkpoint, stable);
        }
        let mut edited = current.clone();
        *edited.last_mut().expect("tokens") = 999;
        assert_eq!(f.cached(&edited), 8);
        assert_eq!(f.cached(&other), other.len() as Rows);
    }
}

#[test]
fn long_resumed_retry_reclaims_only_own_ancestors() {
    for named_source in [false, true] {
        let mut f = PressureFixture::new(1 << 30);
        let unrelated = conversation(1, 16);
        f.add_plain(&unrelated[..8]);
        f.add_plain(&unrelated);
        let current = conversation(2, 16);
        let ancestor = f.add_plain(&current[..8]);
        let source = f.add_plain(&current);
        let mut prompt = current.clone();
        prompt.resize(216, 77);
        let stable = f.add_plain(&prompt[..prompt.len() - 5]);
        let protected_ids = [source, stable];
        let mut r = request(&prompt, Retry);
        r.stable = 211;
        r.reused = true;
        r.reused_tokens = current.len() as Rows;
        r.source = if named_source { source } else { CheckpointId::default() };
        r.protected_checkpoints = &protected_ids;
        assert!(f.policy.reclaim(&r), "long resumed retry starved behind its own covered ancestor");
        assert_eq!(f.log.last().checkpoint, ancestor);
        assert_eq!(f.cached(&current), current.len() as Rows);
        assert_eq!(f.cached(&unrelated), unrelated.len() as Rows);
        // The older, unrelated ancestor stays ineligible for this turn.
        assert!(!f.policy.reclaim(&r));
    }
}

#[test]
fn shared_short_prefix_is_not_cheap() {
    // A new conversation sharing a short system/tools prefix must not evict
    // that prefix to admit itself.
    let mut f = PressureFixture::new(1 << 30);
    let idle = f.add_plain(&conversation(1, 16));
    let prefix = conversation(2, 7);
    f.add_plain(&prefix);
    let mut incoming = prefix.clone();
    incoming.extend([4, 4, 4]);
    assert!(f.policy.reclaim(&request(&incoming, Continuation)));
    assert_eq!(f.log.last().checkpoint, idle);
    assert_eq!(f.cached(&incoming), 7);
}

#[test]
fn unreused_conversation_keeps_its_stem() {
    // Compaction keeps a stale conversation's system prompt: its leaf goes
    // before its shallow history boundary. Once a conversation is reused,
    // its covered records go before any leaf.
    let mut f = PressureFixture::new(1 << 30);
    let old_conversation = conversation(1, 16);
    let old_stem = f.add(&old_conversation[..8], History, false);
    let old_leaf = f.add_plain(&old_conversation);
    let live = conversation(2, 16);
    let live_stem = f.add(&live[..8], History, false);
    let live_old = f.add_plain(&live[..12]);
    let live_leaf = f.add(&live, Continuation, true);
    assert_eq!(f.reclaim(), old_leaf);
    let mut compacted = old_conversation.clone();
    compacted.truncate(9);
    compacted[8] = 7;
    assert_eq!(f.cached(&compacted), 8);
    assert_eq!(f.reclaim(), old_stem);
    // The reused conversation drops its prior turn, then its stem, before
    // its own continuation.
    assert_eq!(f.reclaim(), live_old);
    assert_eq!(f.reclaim(), live_stem);
    assert_eq!(f.reclaim(), live_leaf);
}

#[test]
fn forked_parent_outlives_its_children() {
    // Concurrent subagents share the parent turn but diverge a few tokens
    // later, so the parent is no exact branch point; it must still outlive
    // the children for its own next turn.
    let mut f = PressureFixture::new(1 << 30);
    let mut parent = conversation(1, 12);
    let prior = f.add(&parent[..8], Continuation, true);
    let fork = f.add(&parent, Continuation, true);
    let mut children = [CheckpointId::default(); 2];
    for (child, id) in children.iter_mut().enumerate() {
        let mut tokens = parent.clone();
        tokens.extend([500, 501, 600 + child as Token, 502]);
        *id = f.add(&tokens, Continuation, true);
    }
    assert_eq!(f.reclaim(), prior);
    assert_eq!(f.reclaim(), children[0]);
    assert_eq!(f.reclaim(), children[1]);
    parent.push(7);
    assert_eq!(f.cached(&parent), 12);
    assert_eq!(f.reclaim(), fork);
}

#[test]
fn reused_retry_protection_expires_after_one_turnover() {
    // A restored exact retry stays protected for one RAM-budget turnover of
    // newly admitted bytes, then becomes a disposable retry copy again.
    const RAM: usize = 64 * 1024;
    let mut f = PressureFixture::new(RAM);
    f.add_plain(&[1, 2, 3]);
    let exact = [1, 2, 3, 4];
    let mut r = request(&exact, Retry);
    r.stable = 3;
    let ledger = f.ledger.clone();
    assert!(f.policy.admit(&r, &mut || try_index_checkpoint(
        &ledger,
        &exact,
        &[1],
        &[],
        &PRESSURE_COMPONENTS,
        None
    )));
    let retry = f.log.last().checkpoint;
    assert_eq!(f.policy.rank(retry).expect("rank"), 0);
    f.policy.touch(retry).expect("touch");
    let mut next = 100;
    let mut admitted = 0;
    const REQUEST: usize = 4096 + 16 * 64;
    // Retiring each newer conversation keeps the ledger below its limit, so
    // only the byte clock, not pressure eviction, ages the protection.
    while admitted + REQUEST < RAM {
        assert_eq!(f.policy.rank(retry).expect("rank"), 3);
        let id = f.add_plain(&conversation(next, 16));
        f.policy.remove(id).expect("remove");
        next += 1;
        admitted += REQUEST;
    }
    while admitted < 2 * RAM {
        let id = f.add_plain(&conversation(next, 16));
        f.policy.remove(id).expect("remove");
        next += 1;
        admitted += REQUEST;
    }
    assert_eq!(f.policy.rank(retry).expect("rank"), 0);
    assert_eq!(f.cached(&exact), 4);
}

#[test]
fn recent_covered_turns_survive_older_history() {
    let mut f = PressureFixture::new(1 << 30);
    let whole = conversation(1, 32);
    let add = |f: &mut PressureFixture, n: usize, turn: u64| {
        f.add_turn(&whole[..n], Continuation, true, turn)
    };
    let old = add(&mut f, 8, 1);
    // Three captures within one turn do not expire the preceding edit
    // fallback.
    let previous = add(&mut f, 12, 2);
    add(&mut f, 16, 3);
    add(&mut f, 20, 3);
    add(&mut f, 24, 3);
    assert_ne!(f.reclaim(), previous);
    // Another completed turn supersedes turn 1, before the two recent turns.
    add(&mut f, 28, 4);
    assert_eq!(f.reclaim(), old);
    let mut edit = whole.clone();
    edit[13] += 1;
    assert_eq!(f.cached(&edit), 12);
}

#[test]
fn pressure_demotion_respects_disk_opt_out() {
    let mut f = PressureFixture::new(1 << 30);
    let tokens = conversation(1, 16);
    let mut r = request(&tokens, Continuation);
    r.persistable = false;
    let ledger = f.ledger.clone();
    assert!(f.policy.admit(&r, &mut || try_index_checkpoint(
        &ledger,
        &tokens,
        &[1],
        &[],
        &PRESSURE_COMPONENTS,
        None
    )));
    let opted_out = f.log.last().checkpoint;
    let allowed = f.add_plain(&conversation(2, 16));
    let demoted: Arc<std::sync::Mutex<Option<Arc<Checkpoint>>>> = Arc::default();
    let sink = demoted.clone();
    f.policy.set_demotion(Some(Box::new(move |checkpoint, _| {
        *sink.lock().expect("demotion") = Some(checkpoint);
    })));
    assert_eq!(f.reclaim(), opted_out);
    assert!(demoted.lock().expect("demotion").is_none());
    assert_eq!(f.reclaim(), allowed);
    assert_eq!(
        demoted.lock().expect("demotion").as_ref().map(|checkpoint| checkpoint.id()),
        Some(allowed)
    );
    assert_eq!(f.cached(&conversation(2, 16)), 0);
    f.policy.set_demotion(None);
    demoted.lock().expect("demotion").take();
}

#[test]
fn cost_intervals() {
    let cost = gufo_cache::CostEstimate {
        d: 0.001,
        e: 0.002,
        ram_bytes_per_second: 96e9,
        disk_bytes_per_second: 3.3e9,
    };
    let first = cost.prefill_seconds(0, 50_000).expect("first");
    let second = cost.prefill_seconds(50_000, 100_000).expect("second");
    assert!((first - 75.0).abs() < 1e-12);
    assert!((second - 125.0).abs() < 1e-12);
    assert_eq!(cost.prefill_seconds(0, 100_000).expect("whole"), first + second);
    assert_eq!(cost.prefill_seconds(100_000, 100_000).expect("empty"), 0.0);
    assert_eq!(cost.restore_seconds(3_300_000_000, true).expect("disk"), 1.0);
    assert_eq!(cost.restore_seconds(96_000_000_000, false).expect("ram"), 1.0);
    assert!(matches!(cost.prefill_seconds(9, 8), Err(Error::InvalidArgument(_))));
}

#[test]
fn reuse_protection_lasts_one_turnover() {
    // A reused conversation outlives newer one-use requests for one turnover
    // of the RAM budget, then ages out like any other.
    const RAM: usize = 64 * 1024;
    let mut f = PressureFixture::new(RAM);
    let conversation_tokens = conversation(1, 16);
    f.add_plain(&conversation_tokens);
    f.policy.touch(f.log.last().checkpoint).expect("touch");
    let mut next = 100;
    let mut admitted = 0;
    // Unique admitted bytes per one-use request: private state plus rows.
    const REQUEST: usize = 4096 + 16 * 64;
    while admitted + REQUEST < RAM {
        f.add_plain(&conversation(next, 16));
        next += 1;
        admitted += REQUEST;
    }
    // The budget filled; LRU order alone would have removed the
    // conversation before any of these newer requests.
    assert!(f.log.events().iter().any(|e| e.action == RetentionAction::Removed));
    assert_eq!(f.cached(&conversation_tokens), 16);
    while admitted < 2 * RAM {
        f.add_plain(&conversation(next, 16));
        next += 1;
        admitted += REQUEST;
        assert!(f.ledger.snapshot().total_bytes <= RAM);
    }
    assert_eq!(f.cached(&conversation_tokens), 0);
    assert!(
        f.log
            .events()
            .iter()
            .any(|e| e.action == RetentionAction::Removed
                && e.reason == RetentionReason::ByteCapacity)
    );
}

#[test]
fn record_source_replacement() {
    for preserve in [true, false] {
        let mut f = Fixture::new(1);
        let source = f.add(&[1, 2]);
        f.add_with(&[1, 2, 3], Continuation, 0, source, preserve, &[]);
        assert_eq!(f.cached(&[1, 2, 3, 4]), 3);
        assert_eq!(f.log.previous().checkpoint, source);
    }
    // The byte-pressure flag stays effective while capture is incomplete.
    let mut f = Fixture::new(4);
    let other = f.add(&[9, 9]);
    let source = f.add(&[1, 2]);
    let incoming = [1, 2, 3];
    let mut r = request(&incoming, Continuation);
    r.source = source;
    let ledger = f.ledger.clone();
    let mut attempt = 0;
    assert!(f.policy.admit(&r, &mut || {
        attempt += 1;
        if attempt == 1 {
            return Err(Error::Exhausted);
        }
        try_index_checkpoint(&ledger, &incoming, &[1], &[], &INDEX_COMPONENTS, None)
    }));
    assert_eq!(f.log.previous().checkpoint, other);
    assert_eq!(f.rank(source), 2);
}

#[test]
fn full_optional_exact_replacement() {
    for purpose in [Retry, History] {
        let mut f = Fixture::new(4);
        let root = [1, 2];
        let id = f.add(&root);
        f.add(&[1, 2, 3]);
        f.add(&[1, 2, 4]);
        f.add(&[9, 9]);
        for _ in 0..4 {
            f.policy.touch(id).expect("touch");
        }
        assert_eq!(f.rank(id), 3);
        // The stale unrelated conversation permits optional admission, but
        // an exact replacement must preserve this freshly used fork.
        let mut r = request(&root, purpose);
        r.source = id;
        let ledger = f.ledger.clone();
        assert!(f.policy.admit(&r, &mut || try_index_checkpoint(
            &ledger,
            &root,
            &[1],
            &[],
            &INDEX_COMPONENTS,
            None
        )));
        let replacement = f.log.last().checkpoint;
        assert_eq!(f.log.last().purpose, BranchPoint);
        assert_eq!(f.rank(replacement), 3);
        assert!(f.policy.size() == 4 && f.cached(&[9, 9, 1]) == 2);
        f.add(&[8, 8]);
        assert_eq!(f.cached(&[1, 2, 5]), 2);
    }
    for purpose in [Retry, History] {
        for limit in [1, 2] {
            let mut f = Fixture::new(limit);
            let root = [1, 2];
            let id = f.add(&root);
            if limit == 2 {
                f.add(&[9, 9]);
            }
            let mut called = false;
            let mut r = request(&root, purpose);
            r.source = id;
            let ledger = f.ledger.clone();
            assert!(!f.policy.admit(&r, &mut || {
                called = true;
                try_index_checkpoint(&ledger, &root, &[1], &[], &INDEX_COMPONENTS, None)
            }));
            assert!(!called && f.policy.size() == limit && f.cached(&[1, 2, 5]) == 2);
            assert_eq!(f.log.last().reason, RetentionReason::RecordCapacity);
        }
    }
    {
        let mut f = Fixture::new(3);
        let root = [1, 2];
        let id = f.add(&root);
        f.add(&[1, 2, 3]);
        f.add(&[1, 2, 4]);
        // Mirrors acquisition's use before its optional reservation.
        f.policy.touch(id).expect("touch");
        assert_eq!(f.rank(id), 3);
        let mut r = request(&root, History);
        r.source = id;
        let ledger = f.ledger.clone();
        assert!(!f.policy.admit(&r, &mut || try_index_checkpoint(
            &ledger,
            &root,
            &[1],
            &[],
            &INDEX_COMPONENTS,
            None
        )));
        assert_eq!(f.rank(id), 3);
        f.add(&[9, 9]);
        assert_eq!(f.cached(&[1, 2, 5]), 2);
    }
    {
        let mut f = Fixture::new(1);
        let root = [1, 2];
        let id = f.add_as(&root, BranchPoint);
        let mut r = request(&root, Retry);
        r.source = id;
        let ledger = f.ledger.clone();
        assert!(!f.policy.admit(&r, &mut || try_index_checkpoint(
            &ledger,
            &root,
            &[1],
            &[],
            &INDEX_COMPONENTS,
            None
        )));
        assert!(f.log.last().purpose == Retry && f.log.last().rank == 0);
    }
    {
        // The original guard permits an optional exact replacement if
        // another eligible record exists; an exact learned point stays
        // learned.
        let mut f = Fixture::new(3);
        let id = f.add_as(&[1, 2], BranchPoint);
        f.add_as(&[7], History);
        f.add(&[7, 8]);
        let root = [1, 2];
        let mut r = request(&root, History);
        r.source = id;
        let ledger = f.ledger.clone();
        assert!(f.policy.admit(&r, &mut || try_index_checkpoint(
            &ledger,
            &root,
            &[1],
            &[],
            &INDEX_COMPONENTS,
            None
        )));
        assert_eq!(f.rank(f.log.last().checkpoint), 3);
        assert_eq!(f.policy.size(), 3);
    }
}

#[test]
fn failure_and_replay() {
    let ledger = ResourceLedger::new(INDEX_LIMITS);
    {
        let log = Arc::new(Log::default());
        {
            let mut index = PrefixIndex::new(&ledger).expect("index");
            index.register(vec![1], &INDEX_COMPONENTS, None).expect("register");
            let mut policy =
                RetentionPolicy::new(&ledger, index, Some(log.clone()), 2).expect("policy");
            let t = [1, 2, 3];
            let stop = StopSource::new();
            stop.request_stop();
            let mut called = false;
            let mut r = request(&t, Continuation);
            r.stop = stop.token();
            assert!(!policy.admit(&r, &mut || {
                called = true;
                try_index_checkpoint(&ledger, &t, &[1], &[], &INDEX_COMPONENTS, None)
            }));
            assert!(!called);
            let plain = request(&t, Continuation);
            assert!(!policy.admit(&plain, &mut || Err(Error::Runtime("transfer".into()))));
            assert_eq!(policy.size(), 0);
            assert!(policy.admit(&plain, &mut || try_index_checkpoint(
                &ledger,
                &t,
                &[1],
                &[],
                &INDEX_COMPONENTS,
                None
            )));
            let id = log.last().checkpoint;
            let mut pin = Some(
                policy.index().lookup(&PrefixQuery::new(vec![1], &t, Vec::new())).expect("lookup"),
            );
            let before = ledger.snapshot().total_bytes;
            assert!(policy.retained_payload_bytes() > 0);
            policy.remove(id).expect("remove");
            assert_eq!(policy.retained_payload_bytes(), 0);
            assert_eq!(log.last().retained_payload_bytes, 0);
            let selected = pin
                .as_ref()
                .and_then(|lookup| lookup.selected.as_ref())
                .and_then(|selected| selected.checkpoint.clone())
                .expect("pinned checkpoint");
            assert!(selected.is_valid());
            assert_eq!(log.last().unique_bytes_freed, before - ledger.snapshot().total_bytes);
            assert!(log.last().unique_bytes_freed < selected.metadata_bytes());
            drop(selected);
            pin = None;
            drop(pin);
            assert!(policy.admit(&plain, &mut || try_index_checkpoint(
                &ledger,
                &t,
                &[1],
                &[],
                &INDEX_COMPONENTS,
                None
            )));
            policy.touch(log.last().checkpoint).expect("touch");
        }
        let mut retained: BTreeMap<u64, u64> = BTreeMap::new();
        let mut sequence = 0;
        for e in log.events() {
            sequence += 1;
            assert_eq!(e.sequence, sequence);
            match e.action {
                RetentionAction::Admitted => {
                    assert!(retained.insert(e.checkpoint.0, e.last_used).is_none());
                }
                RetentionAction::Touched => {
                    assert!(retained.contains_key(&e.checkpoint.0));
                    retained.insert(e.checkpoint.0, e.last_used);
                }
                RetentionAction::Removed => {
                    assert!(retained.remove(&e.checkpoint.0).is_some());
                }
                RetentionAction::Refused => {}
            }
            assert_eq!(retained.len(), e.retained_records);
        }
        assert!(retained.is_empty());
    }
    assert_eq!(ledger.snapshot().total_bytes, 0);
}

#[test]
fn impossible_and_allocation_failure() {
    let mut f = Fixture::new(1);
    let id = f.add(&[1, 2]);
    let incoming = [9];
    let mut r = request(&incoming, Continuation);
    r.new_payload_bytes = INDEX_LIMITS.total_bytes + 1;
    let mut called = false;
    let ledger = f.ledger.clone();
    assert!(!f.policy.admit(&r, &mut || {
        called = true;
        try_index_checkpoint(&ledger, &incoming, &[1], &[], &INDEX_COMPONENTS, None)
    }));
    assert!(!called && f.policy.size() == 1 && f.cached(&[1, 2, 3]) == 2);
    r.new_payload_bytes = 32;
    assert!(!f.policy.admit(&r, &mut || Err(Error::Alloc)));
    assert!(f.policy.size() == 1 && f.rank(id) == 3);
    assert_eq!(f.log.last().reason, RetentionReason::CaptureFailure);
}

#[test]
fn capacity_and_sharing() {
    // Exact runtime payloads through the fake adapter: shared full chunks
    // stay identical, state and tails are fresh copies.
    let ledger = ResourceLedger::new(INDEX_LIMITS);
    {
        let adapter = Arc::new(FakeAdapter::new(4));
        let mut stream = FakeStream::delayed();
        let slot = LeasedSlot::new(
            &ledger,
            adapter.clone(),
            Box::new(FakeStream::delayed()),
            SlotId(1),
            None,
        )
        .expect("slot");
        let mut lease = slot.acquire(None, &StopToken::none()).expect("lease");
        let log = Arc::new(Log::default());
        let mut index = PrefixIndex::new(&ledger).expect("index");
        index
            .register(adapter.compatibility_identity(), adapter.components(), None)
            .expect("register");
        let mut policy =
            RetentionPolicy::new(&ledger, index, Some(log.clone()), RetentionPolicy::RECORD_LIMIT)
                .expect("policy");
        let mut history =
            ExecutionHistory::cold(&ledger, adapter.components(), adapter.compatibility_identity())
                .expect("history");
        let mut tokens: Vec<Token> = Vec::new();
        let mut copies = 0;
        for _ in 0..2 {
            let more = [1, 2, 3, 4];
            adapter.append(lease.execution().expect("execution"), &more, &more).expect("append");
            tokens.extend(more);
            let r = RetentionRequest::new(&tokens, adapter.compatibility_identity(), Vec::new());
            let slot_positions = adapter.positions(lease.slot().expect("slot"));
            assert!(policy.admit(&r, &mut || {
                let request = CheckpointRequest {
                    tokens: &tokens,
                    input: InputIdentity::plain(tokens.len() as Rows, Vec::new()),
                    positions: slot_positions.clone(),
                    purpose: CheckpointPurpose::Prompt,
                    rank: 3,
                };
                history.capture(
                    &request,
                    &mut |r| {
                        let pool =
                            ledger.reserve(ResourceCategory::BackingFree, r.bytes)?.convert()?;
                        let mut reservation = pool.reserve_backing(r.category)?;
                        let bytes = HostMemory::region(r.bytes);
                        let execution = lease.slot()?;
                        let mut copy = if r.category == ResourceCategory::PrivateState {
                            adapter.capture_private(execution, r.component, &bytes, &mut stream)?
                        } else {
                            adapter.copy_rows_out(
                                execution,
                                r.component,
                                r.first,
                                r.end,
                                &bytes,
                                &mut stream,
                            )?
                        };
                        assert!(copy.succeeded_after_wait());
                        copies += 1;
                        Payload::committed(reservation.convert()?, bytes)
                    },
                    None,
                )
            }));
        }
        // Target and draft chunks and recurrent state each turn.
        assert_eq!(copies, 6);
        let hits = policy
            .index()
            .lookup(&PrefixQuery::new(adapter.compatibility_identity(), &tokens, Vec::new()))
            .expect("lookup");
        assert_eq!(hits.candidates.len(), 2);
        let chunk = |i: usize| {
            hits.candidates[i].checkpoint.as_ref().expect("checkpoint").components()[0].chunks[0]
                .id()
        };
        assert_eq!(chunk(0), chunk(1));
        drop(hits);
        drop(policy);
        drop(lease);
    }
    assert_eq!(ledger.snapshot().total_bytes, 0);
    // A simulated byte-admission failure chooses the same rank/LRU victim
    // and retries only at the same boundary.
    let mut f = Fixture::new(4);
    let first = f.add(&[1, 2]);
    f.add(&[9, 9]);
    let t = [7, 7];
    let mut attempts = 0;
    let ledger = f.ledger.clone();
    assert!(f.policy.admit(&request(&t, Continuation), &mut || {
        attempts += 1;
        if attempts == 1 {
            return Err(Error::Exhausted);
        }
        try_index_checkpoint(&ledger, &t, &[1], &[], &INDEX_COMPONENTS, None)
    }));
    assert!(attempts == 2 && f.log.previous().checkpoint == first);
    assert_eq!(f.log.previous().reason, RetentionReason::ByteCapacity);
}

#[test]
fn invalid_inventories_preserve_replacement() {
    for fault in 0..5 {
        let mut f = Fixture::new(1);
        let tokens = [1, 2, 3, 4];
        let original = f.add(&tokens);
        let mut components = INDEX_COMPONENTS.to_vec();
        match fault {
            0 => components.truncate(1),
            1 => components[0].layout_version += 1,
            2 => components[0].row_bytes += 1,
            3 => components[0].rows_per_chunk += 1,
            _ => {}
        }
        let before = f.ledger.snapshot().total_bytes;
        let ledger = f.ledger.clone();
        assert!(!f.policy.admit(&request(&tokens, Continuation), &mut || {
            try_index_checkpoint(
                &ledger,
                &tokens,
                &[1],
                &[],
                &components,
                (fault == 4).then_some(3),
            )
        }));
        assert!(f.policy.size() == 1 && f.cached(&tokens) == tokens.len() as Rows);
        assert_eq!(f.rank(original), 3);
        assert_eq!(f.ledger.snapshot().total_bytes, before);
        assert!(
            f.log.last().action == RetentionAction::Refused
                && f.log.last().reason == RetentionReason::Invalid
        );
        assert_eq!(f.log.last().ledger_bytes, before);
    }
}

#[test]
fn shared_chunk_accounting() {
    for chunks in [0usize, 1, 7, 64, 2048] {
        const CAPACITY: usize = 64 << 20;
        let ledger = ResourceLedger::new(ResourceLimits::new(CAPACITY, CAPACITY, 0, CAPACITY));
        const COMPONENTS: [ComponentDescriptor; 3] = [
            ComponentDescriptor::append(1, 1, 8, 4),
            ComponentDescriptor::append(2, 1, 16, 8),
            ComponentDescriptor::private(3, 1, 32),
        ];
        let mut index = PrefixIndex::new(&ledger).expect("index");
        index.register(vec![1], &COMPONENTS, None).expect("register");
        let log = Arc::new(Log::default());
        let mut policy =
            RetentionPolicy::new(&ledger, index, Some(log.clone()), RetentionPolicy::RECORD_LIMIT)
                .expect("policy");
        let capture = |history: &mut ExecutionHistory, tokens: &[Token]| {
            capture_with(history, &ledger, tokens, positions(&[1, 2, 3], tokens.len() as Rows), 3)
                .expect("capture")
        };
        let mut retained: Vec<Arc<Checkpoint>> = Vec::new();
        let check = |policy: &RetentionPolicy, retained: &[Arc<Checkpoint>]| {
            // Independent oracle: count each actual chunk identity once.
            let mut seen = BTreeSet::new();
            let mut expected = 0;
            for checkpoint in retained {
                for c in checkpoint.components() {
                    expected += c.private_state.as_ref().map_or(0, Payload::bytes);
                    expected += c.tail.as_ref().map_or(0, Payload::bytes);
                    for chunk in &c.chunks {
                        if seen.insert(chunk.id().0) {
                            expected += chunk.storage().bytes();
                        }
                    }
                }
            }
            assert_eq!(policy.retained_payload_bytes(), expected);
            assert_eq!(log.last().retained_payload_bytes, expected);
        };
        let admit = |policy: &mut RetentionPolicy,
                     retained: &mut Vec<Arc<Checkpoint>>,
                     checkpoint: Arc<Checkpoint>| {
            let tokens = checkpoint.tokens().to_vec();
            assert!(policy.admit(&request(&tokens, Continuation), &mut || Ok(checkpoint.clone())));
            retained.push(checkpoint);
            check(policy, retained);
        };
        let mut history = ExecutionHistory::cold(&ledger, &COMPONENTS, vec![1]).expect("history");
        let mut tokens = vec![1; chunks * 4 + 1];
        let root = capture(&mut history, &tokens);
        tokens.resize(tokens.len() + chunks * 4 + 3, 2);
        let branch = capture(&mut history, &tokens);
        // Deepest first; shorter shared prefixes arrive later.
        admit(&mut policy, &mut retained, branch.clone());
        admit(&mut policy, &mut retained, root.clone());
        let mut sibling = ExecutionHistory::restored(&ledger, &root).expect("restored");
        tokens = root.tokens().to_vec();
        tokens.resize(tokens.len() + chunks * 8 + 5, 3);
        admit(&mut policy, &mut retained, capture(&mut sibling, &tokens));
        let mut child = ExecutionHistory::restored(&ledger, &branch).expect("restored");
        tokens = branch.tokens().to_vec();
        tokens.resize(tokens.len() + chunks * 4 + 7, 4);
        admit(&mut policy, &mut retained, capture(&mut child, &tokens));
        let mut unrelated = ExecutionHistory::cold(&ledger, &COMPONENTS, vec![1]).expect("history");
        tokens = vec![9; chunks * 4 + 11];
        admit(&mut policy, &mut retained, capture(&mut unrelated, &tokens));
        drop((root, branch));
        // Removing records changes which owner accounts for shared bytes.
        // External handles keep storage alive but no longer count.
        for remove in [1, 0, 1, 0, 0] {
            let id = retained[remove].id();
            retained.remove(remove);
            policy.remove(id).expect("remove");
            check(&policy, &retained);
            if let Some(last) = retained.last() {
                policy.touch(last.id()).expect("touch");
                check(&policy, &retained);
            }
        }
        assert_eq!(policy.size(), 0);
        if chunks == 7 {
            // Repeated incremental additions and removals across many shared
            // checkpoints, with external owners kept alive.
            let mut growing =
                ExecutionHistory::cold(&ledger, &COMPONENTS, vec![1]).expect("history");
            let mut saved = Vec::new();
            tokens.clear();
            for n in 0..40 {
                tokens.resize((n + 1) * 4 + 1, 71);
                saved.push(capture(&mut growing, &tokens));
                admit(&mut policy, &mut retained, saved.last().expect("saved").clone());
            }
            for n in 0..saved.len() {
                let checkpoint = &saved[n * 17 % saved.len()];
                let found =
                    retained.iter().position(|c| Arc::ptr_eq(c, checkpoint)).expect("retained");
                retained.remove(found);
                policy.remove(checkpoint.id()).expect("remove");
                check(&policy, &retained);
            }
            for checkpoint in saved.iter().rev() {
                admit(&mut policy, &mut retained, checkpoint.clone());
            }
            while let Some(last) = retained.pop() {
                policy.remove(last.id()).expect("remove");
                check(&policy, &retained);
            }
            assert_eq!(policy.size(), 0);
        }
        if chunks == 0 {
            // A reader may keep only a late chunk after the source checkpoint
            // disappears. Two restored histories then recreate earlier chunks
            // independently while still sharing that late chunk.
            let mut source =
                ExecutionHistory::cold(&ledger, &COMPONENTS, vec![1]).expect("history");
            tokens = vec![41; 8];
            let original = capture(&mut source, &tokens);
            let mut left = ExecutionHistory::restored(&ledger, &original).expect("restored");
            let mut right = ExecutionHistory::restored(&ledger, &original).expect("restored");
            let late = original.components()[0]
                .chunks
                .last()
                .expect("chunk")
                .pin_reader()
                .expect("reader");
            drop(original);
            tokens.push(42);
            admit(&mut policy, &mut retained, capture(&mut left, &tokens));
            *tokens.last_mut().expect("token") = 43;
            admit(&mut policy, &mut retained, capture(&mut right, &tokens));
            let id = |i: usize, n: usize| retained[i].components()[0].chunks[n].id();
            assert_ne!(id(0, 0), id(1, 0));
            assert_eq!(id(0, 1), id(1, 1));
            drop(late);
        }
    }
}

#[test]
fn real_capacity_and_unique_admission() {
    let ledger = ResourceLedger::new(ResourceLimits::new(32768, 32768, 0, 0));
    {
        const COMPONENTS: [ComponentDescriptor; 2] =
            [ComponentDescriptor::append(1, 1, 1024, 4), ComponentDescriptor::private(2, 1, 32)];
        let mut index = PrefixIndex::new(&ledger).expect("index");
        index.register(vec![1], &COMPONENTS, None).expect("register");
        let log = Arc::new(Log::default());
        let mut policy =
            RetentionPolicy::new(&ledger, index, Some(log.clone()), RetentionPolicy::RECORD_LIMIT)
                .expect("policy");
        let mut history = ExecutionHistory::cold(&ledger, &COMPONENTS, vec![1]).expect("history");
        let mut tokens: Vec<Token> = Vec::new();
        for end in (4..=12).step_by(4) {
            tokens.resize(end, 1);
            let at = positions(&[1, 2], end as Rows);
            let bytes = history.new_payload_bytes(&at).expect("estimate");
            assert_eq!(bytes, 4096 + 32);
            let mut r = request(&tokens, Continuation);
            r.new_payload_bytes = bytes;
            assert!(policy.admit(&r, &mut || capture_with(
                &mut history,
                &ledger,
                &tokens,
                at.clone(),
                3
            )));
            assert_eq!(policy.retained_payload_bytes(), end * 1024 + end / 4 * 32);
            assert_eq!(log.last().retained_payload_bytes, policy.retained_payload_bytes());
        }
        assert_eq!(policy.size(), 3);
        assert_eq!(policy.retained_payload_bytes(), 12 * 1024 + 3 * 32);
        let latest = log.last().checkpoint;
        policy.touch(latest).expect("touch");
        assert_eq!(log.last().retained_payload_bytes, 12 * 1024 + 3 * 32);
        assert!(ledger.snapshot().total_bytes <= 32768);
        // An independent large branch needs real reclamation, with no
        // simulated pressure error.
        tokens = vec![9; 16];
        let mut cold = ExecutionHistory::cold(&ledger, &COMPONENTS, vec![1]).expect("history");
        let at = positions(&[1, 2], 16);
        let mut r = request(&tokens, Continuation);
        r.new_payload_bytes = cold.new_payload_bytes(&at).expect("estimate");
        assert!(policy.admit(&r, &mut || capture_with(&mut cold, &ledger, &tokens, at.clone(), 3)));
        assert!(
            log.events().iter().any(|e| e.action == RetentionAction::Removed
                && e.reason == RetentionReason::ByteCapacity)
        );
        assert!(ledger.snapshot().total_bytes <= 32768);
    }
    assert_eq!(ledger.snapshot().total_bytes, 0);
    let mut f = Fixture::new(RetentionPolicy::RECORD_LIMIT);
    for token in 1..=129 {
        f.add(&[token]);
    }
    assert!(f.policy.size() == 128 && f.cached(&[1]) == 0 && f.cached(&[129]) == 1);
}

/// Window chunks shared at different vector positions count once.
fn distinct_payload_bytes(checkpoints: &[&Checkpoint]) -> usize {
    let mut seen: Vec<&CheckpointChunk> = Vec::new();
    let mut total = 0;
    for checkpoint in checkpoints {
        for c in checkpoint.components() {
            for chunk in &c.chunks {
                if !seen.iter().any(|other| chunk.same_chunk(other)) {
                    seen.push(chunk);
                    total += chunk.storage().bytes();
                }
            }
            total += c.tail.as_ref().map_or(0, Payload::bytes);
            total += c.private_state.as_ref().map_or(0, Payload::bytes);
        }
    }
    total
}

#[test]
fn window_peers_align_by_row() {
    const WINDOWED: [ComponentDescriptor; 3] = [
        ComponentDescriptor::append(1, 1, 4, 4),
        ComponentDescriptor::window(2, 1, 8, 4, 6),
        ComponentDescriptor::private(3, 1, 32),
    ];
    let ledger = ResourceLedger::new(INDEX_LIMITS);
    {
        let mut index = PrefixIndex::new(&ledger).expect("index");
        index.register(vec![2], &WINDOWED, None).expect("register");
        let log = Arc::new(Log::default());
        let mut policy =
            RetentionPolicy::new(&ledger, index, Some(log.clone()), RetentionPolicy::RECORD_LIMIT)
                .expect("policy");
        let mut history = ExecutionHistory::cold(&ledger, &WINDOWED, vec![2]).expect("history");
        let tokens = [1; 14];
        let mut capture = |n: usize| {
            capture_with(&mut history, &ledger, &tokens[..n], positions(&[1, 2, 3], n as Rows), 1)
                .expect("capture")
        };
        // Window chunks [4, 8) and [8, 12), then only [8, 12): one shared
        // chunk at index 1 of the first checkpoint and 0 of the second.
        let early = capture(13);
        let r = RetentionRequest::new(&tokens[..13], vec![2], Vec::new()).with_purpose(History);
        assert!(policy.admit(&r, &mut || Ok(early.clone())));
        assert_eq!(policy.retained_payload_bytes(), distinct_payload_bytes(&[&early]));
        let late = capture(14);
        let r = RetentionRequest::new(&tokens[..14], vec![2], Vec::new()).with_purpose(History);
        assert!(policy.admit(&r, &mut || Ok(late.clone())));
        assert_eq!(policy.size(), 2);
        assert!(early.components()[1].chunks[1].same_chunk(&late.components()[1].chunks[0]));
        assert_eq!(policy.retained_payload_bytes(), distinct_payload_bytes(&[&early, &late]));
        policy.remove(early.id()).expect("remove");
        assert_eq!(policy.retained_payload_bytes(), distinct_payload_bytes(&[&late]));
        policy.remove(late.id()).expect("remove");
        assert_eq!(policy.retained_payload_bytes(), 0);
    }
    assert_eq!(ledger.snapshot().total_bytes, 0);
}

#[test]
fn record_turnover_admits_optional_copies() {
    // Small checkpoints fill every record before byte pressure. A
    // conversation unused for one record-table turnover then gives way to an
    // optional copy; a retained descendant's use keeps its ancestors (#1104).
    for purpose in [Retry, History] {
        let mut f = Fixture::new(4);
        f.add(&[1, 2]);
        let child = f.add(&[1, 2, 3]);
        f.add(&[7, 7]);
        let last = f.add(&[8, 8]);
        assert!(!f.admit(&[9, 9, 9], purpose));
        assert_eq!(f.log.last().reason, RetentionReason::RecordCapacity);
        for _ in 0..2 {
            f.policy.touch(child).expect("touch");
            f.policy.touch(last).expect("touch");
        }
        assert!(f.admit(&[9, 9, 9], purpose));
        assert!(f.cached(&[7, 7, 1]) == 0 && f.cached(&[1, 2, 5]) == 2);
        assert!(f.cached(&[1, 2, 3, 4]) == 3 && f.cached(&[8, 8, 1]) == 2);
        let removed = f.log.previous();
        assert!(
            removed.action == RetentionAction::Removed
                && removed.reason == RetentionReason::RecordCapacity
        );
        // Every remaining conversation was used within the last turnover.
        assert!(!f.admit(&[6, 6, 6], History));
        assert_eq!(f.policy.size(), 4);
    }
}

/// A disk-only capture takes ahead of other conversations only the RAM
/// records its tokens extend that have a disk copy (`tiered` covers those).
/// Without one, a record keeps the plain pressure order: a shared tools
/// root that no other branch extends yet outlives another conversation's
/// stale leaf, since the next conversation needs it and evicting it would
/// demote it (Gufo #1479).
#[test]
fn disk_capture_keeps_prefixes_without_disk_copy() {
    let capture: Vec<Token> = vec![1, 2, 3, 4, 5, 6, 7, 8];
    // Each run's removals, as positions in the order the records were added.
    let mut orders: [Vec<usize>; 2] = [Vec::new(), Vec::new()];
    for supersedes in [false, true] {
        // The fixture has no disk, so no record has a disk copy.
        let mut f = Fixture::new(8);
        let other = f.add(&[9, 9, 9, 9]);
        let root = f.add_as(&[1, 2], History);
        let deeper = f.add(&[1, 2, 3, 4]);
        let source = f.add(&[1, 2, 3, 4, 5, 6]);
        let mut r = RetentionRequest::new(&capture, vec![1], Vec::new());
        r.source = source;
        r.preserve_source = true;
        r.new_payload_bytes = 1;
        let protect = [source];
        r.protected_checkpoints = &protect;
        r.supersedes_prefixes = supersedes;
        let added = [other, root, deeper];
        let order = &mut orders[usize::from(supersedes)];
        while f.policy.reclaim(&r) {
            let event = f.log.last();
            assert_eq!(event.action, RetentionAction::Removed);
            let at = added.iter().position(|&id| id == event.checkpoint).expect("an added record");
            order.push(at);
        }
        assert!(order.len() == 3 && order[0] == 0, "{order:?}");
    }
    assert_eq!(orders[0], orders[1]);
}
