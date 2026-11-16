//! The runner pool over the component cache: the component-path cases of
//! Gufo v0.34.0 `tests/cli/text_model_runner_test.cpp`, with the fake runner
//! of `component_fixture` (gufo-cache's fake adapter in host memory).

mod component_fixture;

use std::sync::Arc;

use component_fixture::{FakeRunner, Hooks};
use gufo_core::text::{TextExecutionPlanKind, TextRunnerResourceClaim};
use gufo_serve::component_text_cache::component_cache_json;
use gufo_serve::pool::TextRunnerPool;

fn pool(runner: &Arc<FakeRunner>, sessions: usize) -> TextRunnerPool<FakeRunner> {
    TextRunnerPool::new(runner.clone(), sessions, None).expect("pool")
}

#[test]
fn bounded_prefill_decode_and_prefix_reuse() {
    let runner = Arc::new(FakeRunner::default());
    let pool = pool(&runner, 1);
    assert!(pool.uses_component_cache(), "the runner opted in");
    assert_eq!(pool.capacity(), 1, "pool exposes its bounded capacity");
    let generated;
    {
        let mut request = pool.acquire(vec![1, 2, 3, 4]).expect("acquire");
        assert!(request.is_active(), "cold request acquires a slot");
        assert!(!request.cache_hit(), "first request is a miss");
        assert_eq!(request.cached_prompt_tokens(), 0);
        let first = request.prefill(2).expect("prefill");
        assert!(
            first.consumed_tokens == 2 && !first.decode_ready,
            "first prefill obeys its input budget"
        );
        let second = request.prefill(8).expect("prefill");
        assert!(
            second.consumed_tokens == 2 && second.decode_ready,
            "second prefill reaches the decode frontier"
        );
        let token_0 = request.select_next().expect("select");
        request.advance().expect("advance");
        let token_1 = request.select_next().expect("select");
        request.advance().expect("advance");
        assert!(!token_0.stop && !token_1.stop);
        generated = vec![token_0.token, token_1.token];
        let commit = request.commit().expect("commit");
        let report = commit.component_cache.expect("component report");
        assert_eq!(report.prefilled, 4, "the request prefilled its prompt");
    }
    {
        let mut prompt = vec![1, 2, 3, 4];
        prompt.extend_from_slice(&generated);
        prompt.extend_from_slice(&[7, 8]);
        let mut extension = pool.acquire(prompt).expect("acquire");
        assert!(extension.cache_hit(), "exact extension reuses the slot");
        assert_eq!(
            extension.cached_prompt_tokens(),
            6,
            "the cache boundary includes the advanced decode tokens"
        );
        let suffix = extension.prefill(16).expect("prefill");
        assert!(
            suffix.consumed_tokens == 2 && suffix.decode_ready,
            "only the uncached suffix is prefilled"
        );
        extension.invalidate();
    }
    assert_eq!(
        runner.pass_ends(),
        vec![2, 4, 8],
        "the runner receives the bounded prefill work units"
    );
}

#[test]
fn abandoned_request_rolls_back_state() {
    let runner = Arc::new(FakeRunner::default());
    let pool = pool(&runner, 1);
    let before = {
        let mut request = pool.acquire(vec![4, 5, 6]).expect("acquire");
        request.prefill(3).expect("prefill");
        runner.adapter().invalidations()
    };
    assert!(
        runner.adapter().invalidations() > before,
        "an abandoned request invalidates partially executed state"
    );
    let mut retry = pool.acquire(vec![4, 5, 6, 7]).expect("acquire");
    assert!(!retry.cache_hit(), "rolled-back state is not reusable");
    retry.invalidate();
}

#[test]
fn batched_advance_preserves_independent_requests() {
    let runner = Arc::new(FakeRunner::default());
    let pool = pool(&runner, 2);
    let mut first = pool.acquire(vec![1]).expect("acquire");
    let mut second = pool.acquire(vec![2]).expect("acquire");
    assert!(first.prefill(1).expect("prefill").decode_ready);
    assert!(second.prefill(1).expect("prefill").decode_ready);
    let a = first.select_next().expect("select");
    let b = second.select_next().expect("select");
    let plan = pool.select_decode_plan(2).expect("plan");
    assert!(
        plan.kind == TextExecutionPlanKind::Batched && plan.physical_width == 2,
        "two ready requests select W=2"
    );
    let results = pool
        .advance_batch(&mut [&mut first, &mut second], &plan)
        .expect("advance batch");
    assert!(results.iter().all(Result::is_ok), "both requests advance");
    // Each state advanced by its own token, as serial execution does.
    let reference = pool_reference(&[1], a.token);
    assert_eq!(first.select_next().expect("select").token, reference);
    assert_eq!(
        second.select_next().expect("select").token,
        pool_reference(&[2], b.token)
    );
    first.invalidate();
    second.invalidate();
}

/// The token a fresh serial request selects after `prompt` and `token`.
fn pool_reference(prompt: &[u32], token: u32) -> u32 {
    let runner = Arc::new(FakeRunner::default());
    let pool = pool(&runner, 1);
    let mut request = pool.acquire(prompt.to_vec()).expect("acquire");
    assert!(request.prefill(prompt.len()).expect("prefill").decode_ready);
    assert_eq!(request.select_next().expect("select").token, token);
    request.advance().expect("advance");
    let next = request.select_next().expect("select").token;
    request.invalidate();
    next
}

struct SmallCapacity;

impl Hooks for SmallCapacity {
    fn resource_claim(
        &self,
        _runner: &FakeRunner,
        base: TextRunnerResourceClaim,
    ) -> TextRunnerResourceClaim {
        TextRunnerResourceClaim {
            state_capacity_bytes: Some(159),
            per_request_state_bytes: Some(64),
            temporary_scratch_bytes: Some(16),
            ..base
        }
    }
}

#[test]
fn resource_claims_are_validated_before_allocation() {
    let runner = Arc::new(FakeRunner::with_hooks(SmallCapacity));
    let Err(error) = TextRunnerPool::new(runner.clone(), 2, None) else {
        panic!("an aggregate request-state claim must fit capacity");
    };
    let message = error.message();
    assert!(
        message.contains("2 sessions at 4096-token context")
            && message.contains("need 80 bytes")
            && message.contains("only 159 bytes")
            && message.contains("at most 1 session fits"),
        "the refusal reports the claim and the sessions that fit: {message}"
    );
    assert!(
        !runner.has_adapter(),
        "an invalid resource claim is refused before any slot allocates"
    );
}

/// The admission and commit reports reach `usage.gufo.component_cache`
/// with Gufo's schema.
#[test]
fn commit_reports_the_component_cache() {
    let runner = Arc::new(FakeRunner::default());
    let pool = pool(&runner, 1);
    let mut request = pool.acquire(vec![1, 2, 3, 4, 5]).expect("acquire");
    let admission = request.component_cache_metrics().expect("admission report");
    assert_eq!(admission.prefilled, 0);
    assert!(request.prefill(64).expect("prefill").decode_ready);
    request.select_next().expect("select");
    request.advance().expect("advance");
    let commit = request.commit().expect("commit");
    let report = commit.component_cache.expect("commit report");
    assert_eq!(report.prefilled, 5);
    assert!(report.captures >= 1, "the prompt snapshot was captured");
    let json = component_cache_json(&report);
    assert_eq!(json.member_str("schema", ""), "component-cache-v1");
    for key in [
        "reuse",
        "selection_reason",
        "deepest_live_tokens",
        "deepest_ram_tokens",
        "deepest_disk_tokens",
        "selected_tokens",
        "restored_bytes",
        "prefilled_tokens",
        "captures",
        "captured_capacity_bytes",
        "borrowed_capacity_bytes",
        "copied_payload_bytes",
        "captured_checkpoint_ids",
        "global_spill",
        "global_ledger_bytes",
        "global_ram_bytes",
        "global_peak_ledger_bytes",
        "global_peak_ram_bytes",
        "global_persistence_pinned_bytes",
        "global_peak_persistence_pinned_bytes",
        "global_categories",
    ] {
        assert!(json.contains(key), "component_cache.{key}");
    }
    let categories = json.find("global_categories").expect("categories");
    assert_eq!(categories.members().len(), 7);
    assert!(
        !json.contains("global_persistence"),
        "no disk cache, no persistence queue"
    );
}
