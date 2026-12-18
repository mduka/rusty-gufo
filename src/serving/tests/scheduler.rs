//! Port of `tests/cli/text_generation_scheduler_test.cpp`.

mod common;
mod fake_cache;
mod scheduler_fixture;

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use gufo_core::json_constraint::{ConstraintVocabulary, JsonConstraint, Piece, TokenConstraint};
use gufo_core::sampling::SamplingConfig;
use gufo_core::text::{
    ContinuationInputPrefix, ErrorKind, GenerationErrorCode, PromptTooLong, TextSchedulingProfile,
    Token,
};
use gufo_serve::backend::{
    FinishReason, GenerationResult, PromptProgress, StreamCallbacks, TokenPiece,
};
use gufo_serve::gpu_share::GpuShare;
use gufo_serve::logging::{self, LogLevel};
use gufo_serve::pool::TextRunnerPool;
use gufo_serve::scheduler::{
    RequestMetadata, SchedulerRequest, TextGenerationScheduler, TextRequestPhase,
    TextSchedulerPolicy,
};

use common::Semaphore;
use scheduler_fixture::*;

#[test]
fn idle_prefill_uses_bulk_work_unit() {
    let control = FakeControl::new(Config::default());
    let scheduler = chunked(&control, 1, 2);
    let result = wait(&mut submit(&scheduler, &[7, 70, 71, 72, 73], 2));
    let events = control.events();
    assert!(
        events[0].kind == EventKind::Prefill && events[0].label == 7 && events[0].count == 5,
        "decode-idle prefill consumes the complete prompt"
    );
    assert!(
        result.prefill_chunks == 1 && result.prefill_tokens == 5,
        "decode-idle prefill metrics report one bulk work unit"
    );
    assert_eq!(
        result.active_decode_prefill_chunks, 0,
        "decode-idle prefill is not counted as active-decode work"
    );
    assert!(
        result.requested_logical_concurrency == 1
            && result.physical_execution_width == 1
            && result.execution_plan == "serial-c1",
        "C=1 telemetry reports immediate serial dispatch"
    );
}

#[test]
fn runner_can_skip_unused_final_advance() {
    let control =
        FakeControl::new(Config { final_token_advance_required: false, ..Config::default() });
    let scheduler = scheduler(&control, 1);
    let result = wait(&mut submit(&scheduler, &[7], 2));
    assert_eq!(
        result.tokens,
        expected_tokens(7, 2),
        "skipped final advance preserves emitted tokens"
    );
    let advances =
        control.events().iter().filter(|e| e.kind == EventKind::Advance && e.label == 7).count();
    assert_eq!(advances, 1, "runner skips the unused frontier computation after the final token");
}

/// A retained frontier covers a capped reply in both decode modes, so the
/// next turn continues the same executed history and prefills only its own
/// tokens (`TestRetainedCappedReplyExecutesFinalToken`).
#[test]
fn retained_capped_reply_executes_final_token() {
    for multi in [false, true] {
        let control = FakeControl::new(Config {
            final_token_advance_required: false,
            multi_token_decode: multi,
            snapshots: true,
            ..Config::default()
        });
        let scheduler = scheduler(&control, 1);
        let capped = wait(&mut submit(&scheduler, &[7, 70], 2));
        assert!(
            capped.tokens == expected_tokens(7, 2) && capped.finish_reason == FinishReason::Length,
            "a capped request emits its complete token budget"
        );
        let advances = control
            .events()
            .iter()
            .filter(|e| e.kind == EventKind::Advance && e.label == 7)
            .count();
        assert_eq!(
            advances, 2,
            "a retained capped request executes each emitted token once (multi={multi})"
        );
        let next = wait(&mut submit(&scheduler, &[7, 70, 700, 701, 71], 1));
        assert!(
            next.cache_hit && next.cached_prompt_tokens == 4 && next.prefill_tokens == 1,
            "the next turn reuses the complete capped reply (multi={multi}): hit={} cached={} \
             prefill={}",
            next.cache_hit,
            next.cached_prompt_tokens,
            next.prefill_tokens
        );
    }
}

#[test]
fn runner_can_reuse_exact_incremental_text() {
    let control = FakeControl::new(Config { incremental_text_is_exact: true, ..Config::default() });
    let scheduler = scheduler(&control, 1);
    let result = wait(&mut submit(&scheduler, &[7], 2));
    assert_eq!(result.text, b"700701", "exact incremental pieces form the final response text");
    assert_eq!(
        control.decode_calls.load(Ordering::Relaxed),
        0,
        "exact incremental text avoids duplicate final decoding"
    );
}

#[test]
fn multi_token_decode_publishes_draft_metrics_and_disables_prefix_reuse() {
    let control = FakeControl::new(Config {
        incremental_prefill: false,
        multi_token_decode: true,
        prefix_reuse: false,
        ..Config::default()
    });
    let scheduler = scheduler(&control, 1);
    let first = wait(&mut submit(&scheduler, &[7], 5));
    assert_eq!(
        first.tokens,
        expected_tokens(7, 5),
        "multi-token decode preserves the generated trajectory"
    );
    assert!(
        first.draft_rounds == 2 && first.draft_tokens == 7 && first.draft_accepted_tokens == 5,
        "multi-token decode reports accumulated draft statistics"
    );
    assert!(!first.cache_hit, "multi-token state starts without continuation reuse");
    control.wait_for_invalidations(1);
    let second = wait(&mut submit(&scheduler, &[7, 70], 2));
    assert!(!second.cache_hit, "runner-disabled prefix reuse cannot retain speculative state");
}

/// A greedy request constrained to `{}`: the fake decodes 100, 101, ...
/// after prompt `[1]`, which the vocabulary spells `{` and `}`.
fn constrained_config(pieces: &[(u32, &str)]) -> SamplingConfig {
    let schema = gufo_core::json::parse_str(
        r#"{"type":"object","properties":{},"additionalProperties":false}"#,
    )
    .expect("schema");
    let grammar = JsonConstraint::compile(&schema, false).expect("grammar");
    let vocabulary = ConstraintVocabulary::new(256, |token| {
        let text = pieces
            .iter()
            .find(|&&(id, _)| id == token)
            .map_or_else(|| vec![token as u8], |&(_, piece)| piece.as_bytes().to_vec());
        Ok(Piece { text, stop: false })
    })
    .expect("vocabulary");
    SamplingConfig {
        constraint: Some(Arc::new(TokenConstraint::new(grammar, Arc::new(vocabulary)))),
        ..SamplingConfig::default()
    }
}

fn submit_sampled(
    scheduler: &Scheduler,
    prompt: &[Token],
    max_tokens: usize,
    sampling: &SamplingConfig,
) -> SchedulerRequest {
    scheduler
        .submit(prompt.to_vec(), max_tokens, sampling, None, false, RequestMetadata::default())
        .expect("submit")
}

/// A runner without multi-token decode takes multi-token steps only for
/// greedy constrained requests decoding alone; others keep one-token steps
/// (Gufo #1855).
#[test]
fn constrained_multi_token_decode_routes_greedy_constrained_requests() {
    let control =
        FakeControl::new(Config { constrained_multi_token_decode: true, ..Config::default() });
    let scheduler = scheduler(&control, 1);
    let constrained = constrained_config(&[(100, "{"), (101, "}")]);

    let greedy = wait(&mut submit_sampled(&scheduler, &[1], 2, &constrained));
    assert_eq!(
        greedy.tokens,
        expected_tokens(1, 2),
        "constrained multi-token steps keep the trajectory"
    );
    assert_eq!(greedy.draft_rounds, 1, "a greedy constrained request decodes through decode_step");

    let plain = wait(&mut submit(&scheduler, &[1], 2));
    assert!(
        plain.tokens == expected_tokens(1, 2) && plain.draft_rounds == 0,
        "an unconstrained request keeps one-token steps"
    );

    let sampled = SamplingConfig { temperature: 0.7, seed: 3, ..constrained };
    let drawn = wait(&mut submit_sampled(&scheduler, &[1], 2, &sampled));
    assert!(
        drawn.tokens == expected_tokens(1, 2) && drawn.draft_rounds == 0,
        "a sampled constrained request keeps one-token steps"
    );
}

/// Two constrained requests whose multi-token steps publish their previews
/// and then wait at their complete-prompt captures, which the test holds.
fn previewed_pair(
    config: Config,
    sampling: &SamplingConfig,
) -> (GenerationResult, GenerationResult) {
    let entered = Arc::new(Semaphore::default());
    let release = Arc::new(Semaphore::default());
    let held = Arc::new(AtomicUsize::new(0));
    let previews = config.previews.clone();
    let callback = {
        let (entered, release) = (entered.clone(), release.clone());
        Arc::new(move || {
            if previews.load(Ordering::SeqCst) != 0 && held.fetch_add(1, Ordering::SeqCst) < 2 {
                entered.release();
                release.acquire();
            }
        })
    };
    let control = FakeControl::new(Config {
        max_context: 4096,
        constrained_multi_token_decode: true,
        preview_first_token: true,
        supports_batched_advance: true,
        snapshot_callback: Some(callback),
        ..config
    });
    let scheduler = chunked(&control, 2, 2);
    let mut a = submit_sampled(&scheduler, &[1, 10], 2, sampling);
    let mut b = submit_sampled(&scheduler, &[2, 20], 2, sampling);
    assert!(
        entered.try_acquire_for(TEST_TIMEOUT) && entered.try_acquire_for(TEST_TIMEOUT),
        "both captures start after their previews"
    );
    release.release_n(2);
    (wait(&mut a), wait(&mut b))
}

/// Constrained requests' multi-token steps publish their previewed first
/// tokens, then wait for their prompt snapshots; the plain batched step that
/// resumes them together advances those tokens without publishing them
/// again (Gufo #1855).
#[test]
fn previewed_tokens_join_plain_batch() {
    let constrained = constrained_config(&[(100, "{"), (101, "}"), (200, "{"), (201, "}")]);
    let (a, b) = previewed_pair(Config::default(), &constrained);
    assert!(
        a.tokens == expected_tokens(1, 2) && b.tokens == expected_tokens(2, 2),
        "each previewed token is published once"
    );
}

/// As above, with a previewed stop: the preview already published its
/// terminal logprobs, so the plain batch completes the request without
/// publishing them again (Gufo #1855).
#[test]
fn previewed_stops_join_plain_batch() {
    let constrained = SamplingConfig { logprobs: Some(2), ..constrained_config(&[]) };
    let (a, b) = previewed_pair(Config { stop_after: Some(0), ..Config::default() }, &constrained);
    assert!(
        a.tokens.is_empty()
            && b.tokens.is_empty()
            && a.finish_reason == FinishReason::Stop
            && b.finish_reason == FinishReason::Stop,
        "previewed stops end their requests"
    );
    assert!(
        a.logprobs.len() == 1 && b.logprobs.len() == 1,
        "each previewed stop publishes its terminal logprobs once"
    );
}

/// A runner without prefix reuse captures nothing, so neither the snapshot
/// target at the stable prefix nor a planned checkpoint splits its prompt.
#[test]
fn runner_without_prefix_reuse_prefills_in_one_pass() {
    let control =
        FakeControl::new(Config { prefix_reuse: false, max_context: 4096, ..Config::default() });
    let scheduler = scheduler(&control, 1);
    let mut prompt = vec![5; 3000];
    prompt[1..].fill(50);
    let mut request = scheduler
        .submit(
            prompt,
            2,
            &SamplingConfig::default(),
            None,
            false,
            RequestMetadata { cache_prefix_tokens: 2048, ..RequestMetadata::default() },
        )
        .expect("submit");
    let result = wait(&mut request);
    assert_eq!(result.tokens, expected_tokens(5, 2));
    assert!(
        result.prefill_chunks == 1 && result.max_prefill_chunk_tokens == 3000,
        "the prompt prefills in one pass: {} chunks, at most {} tokens",
        result.prefill_chunks,
        result.max_prefill_chunk_tokens
    );
}

#[test]
fn multi_token_runner_can_switch_to_batched_execution() {
    let control = FakeControl::with_gate(
        Config {
            multi_token_decode: true,
            prefix_reuse: false,
            supports_batched_advance: true,
            ..Config::default()
        },
        |g| g.block_prefill_label = Some(1),
    );
    let scheduler = scheduler(&control, 2);
    let mut request_a = submit(&scheduler, &[1, 10], 4);
    control.wait_for_prefill(1);
    let mut request_b = submit(&scheduler, &[2, 20], 4);
    control.release_prefill();
    let result_a = wait(&mut request_a);
    let result_b = wait(&mut request_b);
    assert!(
        result_a.tokens == expected_tokens(1, 4) && result_b.tokens == expected_tokens(2, 4),
        "batched speculative-capable requests preserve both trajectories"
    );
    assert!(
        result_a.execution_plan == "batched-w2" && result_b.execution_plan == "batched-w2",
        "speculative-capable requests can use the physical W2 plan"
    );
    assert!(
        result_a.draft_rounds == 0
            && result_b.draft_rounds == 0
            && result_a.draft_tokens == 0
            && result_b.draft_tokens == 0,
        "target batching bypasses per-request draft steps"
    );
    assert!(
        control.batch_preparations.load(Ordering::Relaxed) >= 2,
        "both resident states are prepared before target batching"
    );
}

#[test]
fn batch_failure_isolation() {
    for speculative in [false, true] {
        let control = FakeControl::with_gate(
            Config {
                multi_token_decode: speculative,
                batched_multi_token_decode: speculative,
                supports_batched_advance: true,
                ..Config::default()
            },
            |g| {
                g.block_prefill_label = Some(1);
                g.throw_advance_label = Some(1);
            },
        );
        let scheduler = scheduler(&control, 2);
        let mut failed = submit(&scheduler, &[1], 12);
        control.wait_for_prefill(1);
        let mut healthy = submit(&scheduler, &[2], 12);
        control.release_prefill();
        assert!(failed.wait(None).is_err(), "failed batch member reports its error");
        assert_eq!(
            wait(&mut healthy).tokens,
            expected_tokens(2, 12),
            "a failing batch member must not fail or corrupt a healthy peer"
        );
    }
}

#[test]
fn model_owned_batch_metrics() {
    for actual_width in [1, 2] {
        let control = FakeControl::with_gate(
            Config {
                multi_token_decode: true,
                batched_multi_token_decode: true,
                supports_batched_advance: true,
                actual_batch_width: actual_width,
                ..Config::default()
            },
            |g| g.block_prefill_label = Some(1),
        );
        let scheduler = scheduler(&control, 2);
        let mut first = submit(&scheduler, &[1], 12);
        control.wait_for_prefill(1);
        let mut second = submit(&scheduler, &[2], 12);
        control.release_prefill();
        for result in [wait(&mut first), wait(&mut second)] {
            let expected = if actual_width == 1 { "serial-fallback" } else { "batched-w2" };
            assert!(
                result.physical_execution_width == actual_width
                    && result.execution_plan == expected,
                "scheduler reports the runner's actual subgroup or serial execution"
            );
            assert_eq!(
                result.draft_rounds, 4,
                "each batched request reports its own verification rounds"
            );
        }
    }
}

#[test]
fn multi_resident_prefill_uses_bounded_work_units() {
    for capacity in [1, 2] {
        let control = FakeControl::new(Config { prefill_capacity: 3, ..Config::default() });
        let scheduler = chunked(&control, capacity, 2);
        let result = wait(&mut submit(&scheduler, &[7, 70, 71, 72, 73, 74, 75], 2));
        let chunks: Vec<usize> = control
            .events()
            .iter()
            .filter(|e| e.kind == EventKind::Prefill && e.label == 7)
            .map(|e| e.count)
            .collect();
        // Alone, the runner's own geometry; while a spare session could
        // admit an arrival, the profile's pass (two tokens here), which it
        // waits for.
        let expected = if capacity == 1 { vec![3, 3, 1] } else { vec![2, 2, 2, 1] };
        assert_eq!(
            chunks, expected,
            "idle prefill keeps model geometry unless a spare slot could admit"
        );
        assert!(
            result.prefill_chunks == expected.len() && result.active_decode_prefill_chunks == 0,
            "model-sized work units still yield for admission and cancellation"
        );
    }
}

#[test]
fn arrival_does_not_wait_for_another_long_chunk() {
    for speculative in [false, true] {
        let control = FakeControl::with_gate(
            Config {
                multi_token_decode: speculative,
                batched_multi_token_decode: speculative,
                supports_batched_advance: speculative,
                prefill_capacity: 4,
                ..Config::default()
            },
            |g| g.block_prefill_label = Some(1),
        );
        let scheduler = chunked(&control, 2, 2);
        let mut long = submit(&scheduler, &[1, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20], 4);
        control.wait_for_prefill(1);
        let mut short = submit(&scheduler, &[2], 1);
        control.release_prefill();
        assert_eq!(
            wait(&mut short).tokens,
            expected_tokens(2, 1),
            "the arrival produces its independent first token"
        );
        assert_eq!(
            wait(&mut long).tokens,
            expected_tokens(1, 4),
            "the interrupted prefill keeps its trajectory"
        );
        let events = control.events();
        let second_long = event_index(&events, EventKind::Prefill, 1, 1);
        assert!(
            event_index(&events, EventKind::Prefill, 2, 0) < second_long,
            "a newcomer prefills before another chunk of the previous request"
        );
        assert!(
            event_index(&events, EventKind::Advance, 2, 0) < second_long,
            "a ready short request does not wait to batch with a distant peer"
        );
    }
}

/// Gufo #1861 (`TestEqualLongPrefillsGoInArrivalOrder`).
#[test]
fn equal_long_prefills_go_in_arrival_order() {
    let control =
        FakeControl::with_gate(Config { prefill_capacity: 4, ..Config::default() }, |g| {
            g.block_prefill_label = Some(1)
        });
    let scheduler = chunked(&control, 2, 2);
    let mut first = submit(&scheduler, &[1, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20], 2);
    control.wait_for_prefill(1);
    let mut second = submit(&scheduler, &[2, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30], 2);
    control.release_prefill();
    assert!(
        wait(&mut first).tokens == expected_tokens(1, 2)
            && wait(&mut second).tokens == expected_tokens(2, 2),
        "ordered prefills preserve both outputs"
    );
    let events = control.events();
    let last_first = events
        .iter()
        .rposition(|e| e.kind == EventKind::Prefill && e.label == 1)
        .expect("the first prompt prefills");
    assert!(
        last_first < event_index(&events, EventKind::Prefill, 2, 0),
        "the older prompt, now the shorter, finishes before the newcomer"
    );
    assert_eq!(
        events[event_index(&events, EventKind::Prefill, 1, 1)].count,
        4,
        "a waiting long prefill keeps wide chunks before a decoder is ready"
    );
}

/// A long prompt ages past a stream of shorter arrivals (Gufo #1861,
/// `TestLongPrefillAgesPastShorterArrivals`).
#[test]
fn long_prefill_ages_past_shorter_arrivals() {
    let control =
        FakeControl::with_gate(Config { prefill_capacity: 8, ..Config::default() }, |g| {
            g.block_prefill_label = Some(1)
        });
    let scheduler = make_scheduler(
        &control,
        2,
        2,
        TextSchedulerPolicy {
            max_pending_requests_per_client: 16,
            ..TextSchedulerPolicy::default()
        },
    );
    let mut long = submit(&scheduler, &labeled_prompt(1, 10), 1);
    control.wait_for_prefill(1);
    // Shorter prompts keep arriving: each takes the free session as the one
    // before it ends, and each is shorter than the long prompt's remaining 8.
    let mut shorter: Vec<_> =
        (2..=7).map(|label| submit(&scheduler, &labeled_prompt(label, 5), 1)).collect();
    control.release_prefill();
    assert_eq!(wait(&mut long).tokens.len(), 1, "the long prompt completes");
    for request in &mut shorter {
        assert_eq!(wait(request).tokens.len(), 1, "every shorter prompt completes");
    }
    let events = control.events();
    // Four of them prefill 20 tokens, twice its remaining 8: it goes next.
    let resumed = event_index(&events, EventKind::Prefill, 1, 1);
    assert!(
        event_index(&events, EventKind::Prefill, 5, 0) < resumed
            && resumed < event_index(&events, EventKind::Prefill, 6, 0),
        "a long prompt ages past a stream of shorter ones"
    );
}

#[test]
fn short_arrival_behind_waiting_prefill() {
    let control =
        FakeControl::with_gate(Config { prefill_capacity: 4, ..Config::default() }, |g| {
            g.block_prefill_label = Some(1)
        });
    let scheduler = chunked(&control, 3, 2);
    let mut first = submit(&scheduler, &[1, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20], 2);
    control.wait_for_prefill(1);
    let mut second = submit(&scheduler, &[2, 20, 21, 22, 23, 24, 25, 26], 2);
    let mut short = submit(&scheduler, &[3], 1);
    control.release_prefill();
    assert!(
        wait(&mut first).tokens == expected_tokens(1, 2)
            && wait(&mut second).tokens == expected_tokens(2, 2)
            && wait(&mut short).tokens == expected_tokens(3, 1),
        "three independent requests preserve their outputs"
    );
    let events = control.events();
    let second_start = event_index(&events, EventKind::Prefill, 2, 0);
    assert!(
        event_index(&events, EventKind::Prefill, 3, 0) < second_start
            && event_index(&events, EventKind::Advance, 3, 0)
                < event_index(&events, EventKind::Prefill, 1, 1),
        "the short newcomer prefills first and gets its first token"
    );
    assert!(
        second_start < event_index(&events, EventKind::Prefill, 1, 1),
        "the shorter remaining prompt goes before the older, longer one"
    );
}

fn decode_active_prefill_is_bounded(multi_token: bool, batched: bool) {
    let control = FakeControl::with_gate(
        Config {
            multi_token_decode: multi_token,
            batched_multi_token_decode: batched,
            supports_batched_advance: multi_token,
            ..Config::default()
        },
        |g| g.block_advance_label = Some(1),
    );
    let scheduler = chunked(&control, 2, 2);
    let output_tokens = if multi_token { 30 } else { 10 };
    let mut request_a = submit(&scheduler, &[1], output_tokens);
    control.wait_for_advance(1);
    let mut request_b = submit(&scheduler, &[2, 20, 21, 22, 23, 24, 25], 2);
    control.release_advance();
    let result_a = wait(&mut request_a);
    let result_b = wait(&mut request_b);
    assert_eq!(
        result_a.tokens,
        expected_tokens(1, output_tokens),
        "active decoder preserves its isolated trajectory"
    );
    assert_eq!(
        result_b.tokens,
        expected_tokens(2, 2),
        "chunked prefill preserves the new request trajectory"
    );
    let events = control.events();
    let mut previous_b_prefill: Option<usize> = None;
    let mut b_prefill_chunks = 0;
    for (index, event) in events.iter().enumerate() {
        if event.kind != EventKind::Prefill || event.label != 2 {
            continue;
        }
        assert!(event.count <= 2, "active-decode prefill respects its token budget");
        if let Some(previous) = previous_b_prefill {
            let a_advanced = events[previous + 1..index]
                .iter()
                .any(|e| e.kind == EventKind::Advance && e.label == 1);
            assert!(a_advanced, "an active decoder advances between prefill chunks");
        }
        previous_b_prefill = Some(index);
        b_prefill_chunks += 1;
    }
    assert_eq!(b_prefill_chunks, 4, "long active-decode prompt is split into bounded chunks");
    assert!(
        result_b.prefill_chunks == 4
            && result_b.prefill_tokens == 7
            && result_b.active_decode_prefill_chunks == 4
            && result_b.max_prefill_chunk_tokens == 2
            && result_b.max_consecutive_active_prefill_chunks == 1,
        "chunk metrics capture the selected active-decode policy"
    );
}

fn prefill_yields_to_every_due_decoder(multi_token: bool, batched: bool) {
    let control = FakeControl::with_gate(
        Config {
            multi_token_decode: multi_token,
            batched_multi_token_decode: batched,
            supports_batched_advance: multi_token,
            ..Config::default()
        },
        |g| g.block_advance_label = Some(2),
    );
    let scheduler = chunked(&control, 3, 2);
    let output_tokens = if multi_token { 30 } else { 10 };
    let mut request_a = submit(&scheduler, &[1], output_tokens);
    let mut request_b = submit(&scheduler, &[2], output_tokens);
    control.wait_for_advance(2);
    let mut request_c = submit(&scheduler, &[3, 30, 31, 32, 33, 34, 35], 2);
    control.release_advance();
    let result_a = wait(&mut request_a);
    let result_b = wait(&mut request_b);
    let result_c = wait(&mut request_c);
    assert!(
        result_a.tokens == expected_tokens(1, output_tokens)
            && result_b.tokens == expected_tokens(2, output_tokens)
            && result_c.tokens == expected_tokens(3, 2),
        "all mixed prefill/decode trajectories remain isolated"
    );
    let events = control.events();
    let mut previous_c_prefill: Option<usize> = None;
    for (index, event) in events.iter().enumerate() {
        if event.kind != EventKind::Prefill || event.label != 3 {
            continue;
        }
        if let Some(previous) = previous_c_prefill {
            let between = &events[previous + 1..index];
            let advanced =
                |label| between.iter().any(|e| e.kind == EventKind::Advance && e.label == label);
            assert!(
                advanced(1) && advanced(2),
                "every due decoder advances before another prefill chunk"
            );
        }
        previous_c_prefill = Some(index);
    }
    assert_eq!(
        result_c.max_consecutive_active_prefill_chunks, 1,
        "scheduler never runs consecutive chunks while decode is due"
    );
}

#[test]
fn decode_active_prefill_bounds_and_yields() {
    for (multi_token, batched) in [(false, false), (true, false), (true, true)] {
        decode_active_prefill_is_bounded(multi_token, batched);
        prefill_yields_to_every_due_decoder(multi_token, batched);
    }
}

#[test]
fn non_incremental_runner_falls_back_safely() {
    let control =
        FakeControl::with_gate(Config { incremental_prefill: false, ..Config::default() }, |g| {
            g.block_advance_label = Some(1)
        });
    let scheduler = chunked(&control, 2, 2);
    let mut request_a = submit(&scheduler, &[1], 8);
    control.wait_for_advance(1);
    let mut request_b = submit(&scheduler, &[2, 20, 21, 22, 23], 2);
    control.release_advance();
    assert_eq!(
        wait(&mut request_a).tokens,
        expected_tokens(1, 8),
        "fallback preserves the active decoder trajectory"
    );
    let result_b = wait(&mut request_b);
    assert_eq!(
        result_b.tokens,
        expected_tokens(2, 2),
        "fallback preserves the admitted request trajectory"
    );
    assert!(
        !result_b.incremental_prefill_supported
            && result_b.prefill_chunks == 1
            && result_b.max_prefill_chunk_tokens == 5
            && result_b.prefill_fallback_reason == "incremental_prefill_unavailable",
        "non-incremental runners report their full-prefill fallback"
    );
}

#[test]
fn pending_limits_reject_before_state_admission() {
    let control = FakeControl::with_gate(Config::default(), |g| g.block_advance_label = Some(1));
    let scheduler = make_scheduler(
        &control,
        1,
        0,
        TextSchedulerPolicy {
            max_pending_requests: 1,
            max_pending_requests_per_client: 1,
            ..TextSchedulerPolicy::default()
        },
    );
    let mut active = submit_for(&scheduler, &[1], 4, "active-client").expect("submit");
    control.wait_for_advance(1);
    let mut queued = submit_for(&scheduler, &[2], 1, "queued-client").expect("submit");
    let rejected =
        submit_for(&scheduler, &[3], 1, "third-client").err().and_then(|e| generation_code(&e));
    assert_eq!(
        rejected,
        Some(GenerationErrorCode::QueueFull),
        "full pending queue rejects before admission"
    );
    assert_eq!(
        control.states_created.load(Ordering::Relaxed),
        1,
        "rejected request cannot allocate another runner state"
    );
    control.release_advance();
    assert!(
        wait(&mut active).tokens == expected_tokens(1, 4)
            && wait(&mut queued).tokens == expected_tokens(2, 1),
        "accepted work survives a queue rejection"
    );
}

#[test]
fn zero_pending_limits_admit_only_free_sessions() {
    let control = FakeControl::with_gate(Config::default(), |g| g.block_advance_label = Some(1));
    let scheduler = make_scheduler(
        &control,
        2,
        0,
        TextSchedulerPolicy {
            max_pending_requests: 0,
            max_pending_requests_per_client: 0,
            ..TextSchedulerPolicy::default()
        },
    );
    let mut active = submit_for(&scheduler, &[1], 4, "client").expect("submit");
    control.wait_for_advance(1);
    // The second session is free, so the client's next request runs there
    // even though neither limit allows anything to wait.
    let mut second = submit_for(&scheduler, &[2], 1, "client").expect("submit");
    let rejected =
        submit_for(&scheduler, &[3], 1, "third-client").err().and_then(|e| generation_code(&e));
    assert_eq!(
        rejected,
        Some(GenerationErrorCode::QueueFull),
        "a zero pending limit rejects once every session is taken"
    );
    control.release_advance();
    assert!(
        wait(&mut active).tokens == expected_tokens(1, 4)
            && wait(&mut second).tokens == expected_tokens(2, 1),
        "a zero pending limit still admits work for free sessions"
    );
    let mut freed = submit_for(&scheduler, &[4], 1, "third-client").expect("submit");
    assert_eq!(
        wait(&mut freed).tokens,
        expected_tokens(4, 1),
        "freed sessions admit new work again"
    );
}

/// A pending limit near `usize::MAX` admits work for a free session
/// instead of overflowing (`TestMaximumPendingLimitsAdmitWithAFreeSession`).
#[test]
fn maximum_pending_limits_admit_with_a_free_session() {
    for limit in [usize::MAX - 2, usize::MAX - 1, usize::MAX] {
        let control = FakeControl::new(Config::default());
        let scheduler = make_scheduler(
            &control,
            2,
            0,
            TextSchedulerPolicy {
                max_pending_requests: limit,
                max_pending_requests_per_client: limit,
                ..TextSchedulerPolicy::default()
            },
        );
        let mut result = submit_for(&scheduler, &[1], 1, "client").expect("submit");
        assert_eq!(
            wait(&mut result).tokens,
            expected_tokens(1, 1),
            "maximum pending limits admit work while a session is free"
        );
    }
}

#[test]
fn pending_clients_are_round_robin_and_individually_bounded() {
    let control = FakeControl::with_gate(Config::default(), |g| g.block_advance_label = Some(1));
    let scheduler = make_scheduler(
        &control,
        1,
        0,
        TextSchedulerPolicy {
            max_pending_requests: 4,
            max_pending_requests_per_client: 2,
            ..TextSchedulerPolicy::default()
        },
    );
    let mut active = submit_for(&scheduler, &[1], 3, "active-client").expect("submit");
    control.wait_for_advance(1);
    let mut a_first = submit_for(&scheduler, &[2], 1, "client-a").expect("submit");
    let mut a_second = submit_for(&scheduler, &[3], 1, "client-a").expect("submit");
    let mut b = submit_for(&scheduler, &[4], 1, "client-b").expect("submit");
    let rejected =
        submit_for(&scheduler, &[5], 1, "client-a").err().and_then(|e| generation_code(&e));
    assert_eq!(
        rejected,
        Some(GenerationErrorCode::ClientQueueFull),
        "one client cannot monopolize the pending queue"
    );
    control.release_advance();
    for request in [&mut active, &mut a_first, &mut a_second, &mut b] {
        wait(request);
    }
    let events = control.events();
    let a_first = event_index(&events, EventKind::Prefill, 2, 0);
    let a_second = event_index(&events, EventKind::Prefill, 3, 0);
    let b_first = event_index(&events, EventKind::Prefill, 4, 0);
    assert!(
        a_first < b_first && b_first < a_second,
        "pending clients rotate before one client receives another admission"
    );
}

/// A request timeout past the clock's range saturates instead of
/// overflowing the deadline (`text_generation_scheduler_test.cpp` `main`,
/// Gufo #1889).
#[test]
fn unrepresentable_request_timeout_saturates() {
    let control = FakeControl::new(Config::default());
    let scheduler = make_scheduler(
        &control,
        1,
        0,
        TextSchedulerPolicy { request_timeout: Duration::MAX, ..TextSchedulerPolicy::default() },
    );
    let mut request = submit(&scheduler, &[1], 1);
    assert_eq!(wait(&mut request).tokens, expected_tokens(1, 1));
}

#[test]
fn expired_queued_request_never_consumes_state() {
    let control = FakeControl::with_gate(Config::default(), |g| g.block_advance_label = Some(1));
    let scheduler = scheduler(&control, 1);
    let mut active = submit(&scheduler, &[1], 3);
    control.wait_for_advance(1);
    let mut expired = scheduler
        .submit(
            vec![2],
            1,
            &SamplingConfig::default(),
            None,
            false,
            RequestMetadata {
                client_id: "expired-client".into(),
                deadline: Some(Instant::now() - Duration::from_millis(1)),
                ..RequestMetadata::default()
            },
        )
        .expect("submit");
    control.release_advance();
    let failure = expired.wait(None).expect_err("deadline");
    assert_eq!(
        generation_code(&failure),
        Some(GenerationErrorCode::DeadlineExceeded),
        "expired queued work reports a stable deadline"
    );
    assert_eq!(
        wait(&mut active).tokens,
        expected_tokens(1, 3),
        "expired queued work does not disturb active generation"
    );
    assert_eq!(
        control.states_created.load(Ordering::Relaxed),
        1,
        "expired queued work never creates or acquires another state"
    );
}

#[test]
fn slow_consumer_output_is_bounded_and_reclaimed() {
    let control = FakeControl::with_gate(Config::default(), |g| g.block_advance_label = Some(5));
    let scheduler = make_scheduler(
        &control,
        1,
        0,
        TextSchedulerPolicy {
            max_buffered_output_bytes_per_request: 4,
            max_buffered_output_bytes_total: 4,
            ..TextSchedulerPolicy::default()
        },
    );
    let mut request = submit_streaming(&scheduler, &[5], 5);
    let callback_state = Arc::new((Mutex::new((false, false)), Condvar::new()));
    let backpressure_reported = std::thread::scope(|scope| {
        let consumer = {
            let callback_state = callback_state.clone();
            let control = control.clone();
            scope.spawn(move || {
                let mut callback = |_: &TokenPiece<'_>| {
                    let (lock, condition) = &*callback_state;
                    let mut state = lock.lock().expect("callback");
                    state.0 = true;
                    control.release_advance();
                    condition.notify_all();
                    let _state = condition.wait_while(state, |s| !s.1).expect("callback");
                    true
                };
                request.wait(Some(&mut callback)).err().and_then(|e| generation_code(&e))
                    == Some(GenerationErrorCode::OutputBackpressure)
            })
        };
        {
            let (lock, condition) = &*callback_state;
            let state = lock.lock().expect("callback");
            let (_state, timeout) =
                condition.wait_timeout_while(state, TEST_TIMEOUT, |s| !s.0).expect("callback");
            assert!(!timeout.timed_out(), "slow consumer receives its first output piece");
        }
        control.wait_for_invalidations(1);
        {
            let (lock, condition) = &*callback_state;
            lock.lock().expect("callback").1 = true;
            condition.notify_all();
        }
        consumer.join().expect("consumer")
    });
    assert!(backpressure_reported, "bounded output queue fails a persistently slow consumer");
    assert_eq!(
        scheduler.buffered_output_bytes(),
        0,
        "failed slow-consumer output is fully reclaimed"
    );
    assert!(
        scheduler.max_buffered_output_bytes() <= 4,
        "server-wide buffered output never exceeds its declared limit"
    );
    assert_eq!(
        wait(&mut submit(&scheduler, &[6], 2)).tokens,
        expected_tokens(6, 2),
        "state is reusable after output backpressure cancellation"
    );
}

#[test]
fn generated_output_limit_applies_without_streaming() {
    let control = FakeControl::new(Config::default());
    let scheduler = make_scheduler(
        &control,
        1,
        0,
        TextSchedulerPolicy { max_output_bytes_per_request: 4, ..TextSchedulerPolicy::default() },
    );
    let failure = submit(&scheduler, &[7], 3).wait(None).expect_err("limit");
    assert_eq!(
        generation_code(&failure),
        Some(GenerationErrorCode::OutputLimit),
        "non-streaming generation obeys its output byte limit"
    );
}

#[test]
fn mid_generation_admission_and_isolated_trajectories() {
    let control = FakeControl::with_gate(Config::default(), |g| g.block_advance_label = Some(1));
    let scheduler = scheduler(&control, 2);
    let mut request_a = submit_streaming(&scheduler, &[1, 10], 4);
    control.wait_for_advance(1);
    let mut request_b = submit_streaming(&scheduler, &[2, 20], 2);
    control.release_advance();
    let mut pieces_a = Vec::new();
    let result_a = request_a
        .wait(Some(&mut |piece: &TokenPiece<'_>| {
            pieces_a.push(piece.to_vec());
            true
        }))
        .expect("wait");
    let mut pieces_b = Vec::new();
    let result_b = request_b
        .wait(Some(&mut |piece: &TokenPiece<'_>| {
            pieces_b.push(piece.to_vec());
            true
        }))
        .expect("wait");
    assert_eq!(
        result_a.tokens,
        expected_tokens(1, 4),
        "request A follows its isolated greedy trajectory"
    );
    assert_eq!(
        result_b.tokens,
        expected_tokens(2, 2),
        "request B follows its isolated greedy trajectory"
    );
    assert!(
        pieces_a.len() == 4 && pieces_b.len() == 2,
        "each client receives only its own token pieces"
    );
    let events = control.events();
    assert!(
        event_index(&events, EventKind::Prefill, 2, 0)
            < event_index(&events, EventKind::Advance, 1, 3),
        "request B begins prefill before request A completes"
    );
}

#[test]
fn mid_generation_request_joins_next_decode_batch() {
    let control = FakeControl::with_gate(
        Config { supports_batched_advance: true, ..Config::default() },
        |g| g.block_advance_label = Some(1),
    );
    let scheduler = scheduler(&control, 2);
    let mut request_a = submit(&scheduler, &[1], 8);
    control.wait_for_advance(1);
    let mut request_b = submit(&scheduler, &[2], 4);
    control.release_advance();
    let result_a = wait(&mut request_a);
    let result_b = wait(&mut request_b);
    assert!(
        result_a.tokens == expected_tokens(1, 8) && result_b.tokens == expected_tokens(2, 4),
        "dynamic batching preserves both isolated trajectories"
    );
    let joined =
        control.advance_batches().iter().any(|labels| labels == &[1, 2] || labels == &[2, 1]);
    assert!(joined, "request B joins request A at a decode boundary after prefill");
    assert!(
        result_a.physical_execution_width == 2
            && result_b.physical_execution_width == 2
            && result_a.execution_plan == "batched-w2"
            && result_b.execution_plan == "batched-w2",
        "joined requests report the real W=2 execution plan"
    );
}

#[test]
fn fifo_replacement_admission_with_one_slot() {
    let control = FakeControl::with_gate(Config::default(), |g| g.block_advance_label = Some(1));
    let scheduler = scheduler(&control, 1);
    let mut request_a = submit(&scheduler, &[1, 10], 2);
    control.wait_for_advance(1);
    let mut request_b = submit(&scheduler, &[2, 20], 1);
    let mut request_c = submit(&scheduler, &[3, 30], 1);
    control.release_advance();
    let results = [wait(&mut request_a), wait(&mut request_b), wait(&mut request_c)];
    assert!(results.iter().all(|r| !r.cancelled), "all FIFO requests complete");
    let order: Vec<Token> =
        control.events().iter().filter(|e| e.kind == EventKind::Prefill).map(|e| e.label).collect();
    assert_eq!(order, vec![1, 2, 3], "replacement admission preserves FIFO order");
}

#[test]
fn queued_and_prefill_cancellation() {
    {
        let control =
            FakeControl::with_gate(Config::default(), |g| g.block_advance_label = Some(1));
        let scheduler = scheduler(&control, 1);
        let mut active = submit(&scheduler, &[1, 10], 2);
        control.wait_for_advance(1);
        let mut queued = submit(&scheduler, &[2, 20], 1);
        queued.cancel();
        control.release_advance();
        assert!(!wait(&mut active).cancelled, "active request completes normally");
        assert!(wait(&mut queued).cancelled, "queued request cancellation is reported");
        let events = control.events();
        assert_eq!(
            event_index(&events, EventKind::Prefill, 2, 0),
            events.len(),
            "cancelled queued request never acquires a model state"
        );
    }
    {
        let control = FakeControl::with_gate(Config::default(), |g| {
            g.block_advance_label = Some(1);
            g.block_prefill_label = Some(4);
        });
        let scheduler = chunked(&control, 2, 2);
        let mut active = submit(&scheduler, &[1], 4);
        control.wait_for_advance(1);
        let mut request = submit(&scheduler, &[4, 40, 41, 42], 2);
        control.release_advance();
        control.wait_for_prefill(4);
        request.cancel();
        control.release_prefill();
        let result = wait(&mut request);
        assert!(
            !wait(&mut active).cancelled,
            "active decoder survives another request cancellation"
        );
        assert!(result.cancelled, "active-decode prefill cancellation is reported");
        let events = control.events();
        assert_eq!(
            event_index(&events, EventKind::Advance, 4, 0),
            events.len(),
            "cancelled prefill never advances decode"
        );
    }
}

#[test]
fn decode_cancellation_and_state_reclamation() {
    let control = FakeControl::with_gate(Config::default(), |g| g.block_advance_label = Some(5));
    let scheduler = scheduler(&control, 1);
    let mut cancelled = submit_streaming(&scheduler, &[5, 50], 5);
    let mut delivered = 0;
    let result = cancelled
        .wait(Some(&mut |_: &TokenPiece<'_>| {
            delivered += 1;
            control.release_advance();
            false
        }))
        .expect("wait");
    assert!(result.cancelled, "callback cancellation reaches the scheduler");
    assert_eq!(delivered, 1, "no token is published after callback cancellation");
    assert_eq!(
        wait(&mut submit(&scheduler, &[6, 60], 2)).tokens,
        expected_tokens(6, 2),
        "cancelled state slot is immediately reusable"
    );
    assert!(
        control.invalidations.load(Ordering::Relaxed) >= 1,
        "decode cancellation invalidates partial model state"
    );
}

#[test]
fn four_resident_requests_make_progress() {
    let control = FakeControl::new(Config::default());
    let scheduler = scheduler(&control, 4);
    let mut requests: Vec<SchedulerRequest> =
        (1..=4).map(|label| submit(&scheduler, &[label, label + 10], 3)).collect();
    for (index, request) in requests.iter_mut().enumerate() {
        let result = wait(request);
        assert_eq!(
            result.tokens,
            expected_tokens(index as Token + 1, 3),
            "C=4 serial fallback preserves isolated output"
        );
        assert!(
            result.requested_logical_concurrency == 4
                && result.physical_execution_width == 1
                && result.execution_plan == "serial-fallback",
            "C=4 telemetry exposes the physical serial fallback"
        );
    }
}

fn submit_with_stops(
    scheduler: &Scheduler,
    prompt: &[Token],
    max_tokens: usize,
    stops: &[&str],
) -> SchedulerRequest {
    submit_with_stops_sampling(
        scheduler,
        prompt,
        max_tokens,
        stops,
        &SamplingConfig::with_temperature(0.0),
    )
}

fn submit_with_stops_sampling(
    scheduler: &Scheduler,
    prompt: &[Token],
    max_tokens: usize,
    stops: &[&str],
    sampling: &SamplingConfig,
) -> SchedulerRequest {
    scheduler
        .submit(
            prompt.to_vec(),
            max_tokens,
            sampling,
            None,
            true,
            RequestMetadata {
                stop_sequences: stops.iter().map(|s| (*s).to_owned()).collect(),
                ..RequestMetadata::default()
            },
        )
        .expect("submit")
}

/// The result and the pieces streamed to the waiter.
fn wait_streamed(request: &mut SchedulerRequest) -> (GenerationResult, Vec<u8>) {
    let mut streamed = Vec::new();
    let result = request
        .wait(Some(&mut |piece: &TokenPiece<'_>| {
            streamed.extend_from_slice(piece);
            true
        }))
        .expect("wait");
    (result, streamed)
}

#[test]
fn stop_sequences_preserve_executed_state() {
    for multi in [false, true] {
        for preview in [false, true] {
            for first in [false, true] {
                let control = FakeControl::new(Config {
                    incremental_text_is_exact: true,
                    multi_token_decode: multi,
                    preview_first_token: preview,
                    snapshot_callback: Some(Arc::new(|| {})),
                    output_pieces: if first {
                        vec!["<STOP>tail", "later", "last"]
                    } else {
                        vec!["ab<ST", "OP>tail", "later"]
                    },
                    ..Config::default()
                });
                let scheduler = scheduler(&control, 1);
                let sampling =
                    SamplingConfig { logprobs: Some(2), ..SamplingConfig::with_temperature(0.0) };
                let mut streamed = Vec::new();
                let mut logprob_tokens = 0;
                let result =
                    submit_with_stops_sampling(&scheduler, &[1, 10], 8, &["<STOP>"], &sampling)
                        .wait(Some(&mut |piece: &TokenPiece<'_>| {
                            streamed.extend_from_slice(piece);
                            logprob_tokens += usize::from(piece.logprobs.is_some());
                            true
                        }))
                        .expect("wait");
                assert!(
                    result.finish_reason == FinishReason::StopSequence && !result.cancelled,
                    "stop sequence is a successful completion"
                );
                assert!(
                    logprob_tokens == result.tokens.len()
                        && result.logprobs.len() == result.tokens.len(),
                    "stop filtering retains selected metadata and discards the speculative tail"
                );
                let text: &[u8] = if first { b"" } else { b"ab" };
                assert!(
                    result.stop_sequence == "<STOP>" && result.text == text && streamed == text,
                    "neither the stop marker nor speculative tail leaks"
                );
                assert!(
                    result.tokens.len() == if first { 1 } else { 2 }
                        && result.completion_tokens == result.tokens.len(),
                    "usage includes the token that completed the stop"
                );
                // Repeating the prompt must not resume from an incorrectly
                // labelled frontier, also after a preview or speculative tail.
                let replay = wait(&mut submit_with_stops_sampling(
                    &scheduler,
                    &[1, 10],
                    8,
                    &["<STOP>"],
                    &sampling,
                ));
                assert!(
                    replay.tokens == result.tokens && replay.text == result.text,
                    "a stopped request leaves a safe reusable prompt cache"
                );
            }
        }
    }
}

#[test]
fn stop_prefix_flush_and_batch_isolation() {
    for multi in [false, true] {
        let control = FakeControl::with_gate(
            Config {
                incremental_text_is_exact: true,
                multi_token_decode: multi,
                batched_multi_token_decode: multi,
                supports_batched_advance: true,
                output_pieces: vec!["hello", "<ST", "OP>tail", "ST"],
                ..Config::default()
            },
            |g| g.block_prefill_label = Some(1),
        );
        let scheduler = scheduler(&control, 2);
        let mut first = submit_with_stops(&scheduler, &[1], 8, &["<STOP>"]);
        control.wait_for_prefill(1);
        let mut peer = submit(&scheduler, &[2], 4);
        control.release_prefill();
        let stopped = wait(&mut first);
        let full = wait(&mut peer);
        assert!(
            stopped.text == b"hello" && stopped.finish_reason == FinishReason::StopSequence,
            "batched request stops on its own marker"
        );
        assert!(
            full.text == b"hello<STOP>tailST" && full.finish_reason == FinishReason::Length,
            "peer without stop sequences keeps every accepted token"
        );
        for limit in [4, 8] {
            let (result, streamed) =
                wait_streamed(&mut submit_with_stops(&scheduler, &[4], limit, &["STXYZ"]));
            assert!(
                result.text == b"hello<STOP>tailST"
                    && streamed == result.text
                    && result.stop_sequence.is_empty()
                    && result.finish_reason
                        == if limit == 4 { FinishReason::Length } else { FinishReason::Stop },
                "unmatched stop prefix is flushed on both EOS and length"
            );
        }
    }
}

#[test]
fn cancellation_with_buffered_stop_prefix() {
    for multi in [false, true] {
        let control = FakeControl::with_gate(
            Config {
                incremental_text_is_exact: true,
                multi_token_decode: multi,
                output_pieces: vec!["safe<ST", "OP>tail", "end"],
                ..Config::default()
            },
            |g| g.block_advance_label = Some(1),
        );
        let scheduler = scheduler(&control, 1);
        let mut request = submit_with_stops(&scheduler, &[1], 8, &["<STOP>"]);
        control.wait_for_advance(1);
        request.cancel();
        control.release_advance();
        let (result, streamed) = wait_streamed(&mut request);
        assert!(
            result.cancelled
                && result.finish_reason == FinishReason::Cancelled
                && !streamed.windows(3).any(|w| w == b"<ST"),
            "cancellation does not flush a buffered stop prefix"
        );
        let replacement = wait(&mut submit(&scheduler, &[2], 3));
        assert!(
            !replacement.cancelled && replacement.text == b"safe<STOP>tailend",
            "cancellation with a partial stop releases the runner"
        );
    }
}

#[test]
fn limits_follow_the_remaining_context() {
    for speculative in [false, true] {
        for preview in [false, true] {
            let config = Config {
                max_context: 256,
                multi_token_decode: speculative,
                preview_first_token: preview,
                ..Config::default()
            };
            let control = FakeControl::new(config.clone());
            let scheduler = scheduler(&control, 2);
            for (limit, expected) in [(0, 254), (1000, 254), (2, 2)] {
                let mut first = submit(&scheduler, &[1, 10], limit);
                let mut second = submit(&scheduler, &[2, 20, 30], limit);
                let (a, b) = (wait(&mut first), wait(&mut second));
                assert_eq!(
                    a.tokens.len(),
                    expected,
                    "default/explicit limit respects remaining context"
                );
                assert_eq!(
                    b.tokens.len(),
                    if limit == 0 || limit > 253 { 253 } else { limit },
                    "concurrent requests have independent context budgets"
                );
                assert_eq!(
                    a.finish_reason,
                    FinishReason::Length,
                    "exhausted context is reported as length"
                );
            }
            let control = FakeControl::new(Config { stop_after: Some(150), ..config });
            let stopping = self::scheduler(&control, 2);
            let stopped = wait(&mut submit(&stopping, &[3], 0));
            assert!(
                stopped.tokens.len() == 150 && stopped.finish_reason == FinishReason::Stop,
                "the unlimited default passes 128 tokens and still respects EOS"
            );
            for size in [256, 257] {
                let rejected = stopping.submit_simple(vec![1; size], 0, 0.0);
                let Err(error) = rejected else {
                    panic!("a full context is rejected before generation");
                };
                assert_eq!(error.kind(), ErrorKind::Length);
                assert_eq!(
                    error.too_long(),
                    Some(PromptTooLong { tokens: size, maximum: 255 }),
                    "the rejection reports the prompt and accepted sizes"
                );
            }
        }
    }
}

#[test]
fn progress_logging_is_opt_in_and_bounded() {
    let run = |enabled: bool| {
        let control = FakeControl::new(Config { prefill_capacity: 2, ..Config::default() });
        let (tokens, log) = gufo_serve::logging::capture_all(|| {
            let scheduler = make_scheduler(
                &control,
                1,
                0,
                TextSchedulerPolicy { log_progress: enabled, ..TextSchedulerPolicy::default() },
            );
            wait(&mut submit(&scheduler, &[7, 70, 71, 72, 73], 55)).tokens.len()
        });
        assert_eq!(tokens, 55, "progress logging preserves generated tokens");
        log
    };
    assert!(!run(false).contains("[progress]"), "progress logging is disabled by default");
    let log = run(true);
    assert!(
        log.contains("phase=prefill tokens=2/5") && log.contains("phase=prefill tokens=5/5"),
        "progress logging reports model-owned prefill chunks:\n{log}"
    );
    assert!(
        log.contains("phase=decode tokens=50/55") && log.contains("phase=decode tokens=55/55"),
        "progress logging reports decode intervals and the final remainder:\n{log}"
    );
}

#[test]
fn ignore_eos_is_request_scoped() {
    let control = FakeControl::new(Config { eos_after: Some(0), ..Config::default() });
    let scheduler = scheduler(&control, 1);
    let run = |prompt: Token, stop_at_eos: bool| {
        let mut request = scheduler
            .submit(
                vec![prompt],
                4,
                &SamplingConfig::default(),
                None,
                false,
                RequestMetadata { stop_at_eos, ..RequestMetadata::default() },
            )
            .expect("submit");
        wait(&mut request)
    };
    let normal = run(1, true);
    assert!(
        normal.tokens.is_empty() && normal.finish_reason == FinishReason::Stop,
        "a normal request stops at EOS"
    );
    let ignored = run(2, false);
    assert!(
        ignored.tokens.len() == 4 && ignored.finish_reason == FinishReason::Length,
        "an ignore-EOS request reaches its exact token limit"
    );
    let restored = run(3, true);
    assert!(
        restored.tokens.is_empty() && restored.finish_reason == FinishReason::Stop,
        "a reused runner restores EOS stopping for the next request"
    );
}

#[test]
fn empty_token_is_published() {
    let control = FakeControl::new(Config { output_pieces: vec![""], ..Config::default() });
    let scheduler = scheduler(&control, 1);
    let mut events = 0;
    let result = submit_streaming(&scheduler, &[1], 1)
        .wait(Some(&mut |piece: &TokenPiece<'_>| {
            assert!(piece.is_empty(), "an empty token has no text bytes");
            events += 1;
            true
        }))
        .expect("wait");
    assert!(
        result.tokens.len() == 1 && events == 1,
        "one empty decoded token still has one streaming event"
    );
    assert!(
        result.max_buffered_output_bytes >= 1,
        "an empty streamed piece still charges the output budget"
    );
}

/// Every selected token, preview and stop token included, carries its log
/// probabilities exactly once, streamed and buffered alike; requests without
/// them retain none, and the records count toward the buffered output
/// bound but not toward the text byte limit (`TestTokenLogprobs`).
#[test]
fn token_logprobs() {
    let logprobs = SamplingConfig { logprobs: Some(2), ..SamplingConfig::default() };
    let submit_logprobs = |scheduler: &Scheduler, prompt: &[Token], max_tokens, stream| {
        scheduler
            .submit(
                prompt.to_vec(),
                max_tokens,
                &logprobs,
                None,
                stream,
                RequestMetadata::default(),
            )
            .expect("submit")
    };
    for multi in [false, true] {
        for preview in [false, true] {
            let control = FakeControl::new(Config {
                multi_token_decode: multi,
                preview_first_token: preview,
                stop_after: Some(3),
                ..Config::default()
            });
            let scheduler = scheduler(&control, 2);
            let mut request = submit_logprobs(&scheduler, &[1, 10, 11], 8, true);
            let mut peer = submit(&scheduler, &[2, 20, 21], 2);
            let mut observed = Vec::new();
            let result = request
                .wait(Some(&mut |piece: &TokenPiece<'_>| {
                    let values = piece.logprobs.expect("every selected token carries metadata");
                    observed.push(values.entries[0].id);
                    true
                }))
                .expect("wait");
            assert!(
                result.tokens == expected_tokens(1, 3) && observed == expected_tokens(1, 4),
                "preview and speculative blocks publish each token and EOS exactly once"
            );
            assert_eq!(result.logprobs.len(), observed.len(), "stream and buffered records agree");
            assert!(
                wait(&mut peer).logprobs.is_empty(),
                "concurrent disabled requests retain no metadata"
            );
            let resumed = wait(&mut submit_logprobs(&scheduler, &[1, 10, 11], 2, false));
            assert_eq!(resumed.logprobs.len(), 2, "a reused session owns fresh logprob state");
            let mut delivered = 0;
            let cancelled = submit_logprobs(&scheduler, &[3, 30, 31], 8, true)
                .wait(Some(&mut |piece: &TokenPiece<'_>| {
                    assert!(
                        piece.logprobs.is_some(),
                        "cancelled stream retains delivered metadata"
                    );
                    delivered += 1;
                    false
                }))
                .expect("wait");
            assert!(
                cancelled.cancelled && delivered == 1,
                "cancellation stops metadata delivery with text"
            );
            let after_cancel = wait(&mut submit_logprobs(&scheduler, &[4, 40, 41], 2, false));
            assert!(
                after_cancel.logprobs.len() == 2
                    && after_cancel.logprobs[0].entries[0].id == expected_tokens(4, 1)[0],
                "reclaimed sessions do not leak cancelled metadata"
            );
        }
    }
    for stream in [false, true] {
        let control = FakeControl::new(Config::default());
        let policy = if stream {
            TextSchedulerPolicy {
                max_buffered_output_bytes_per_request: 32,
                max_buffered_output_bytes_total: 32,
                ..TextSchedulerPolicy::default()
            }
        } else {
            TextSchedulerPolicy {
                max_output_bytes_per_request: 32,
                ..TextSchedulerPolicy::default()
            }
        };
        let scheduler = make_scheduler(&control, 1, 0, policy);
        let sampling = SamplingConfig { logprobs: Some(0), ..SamplingConfig::default() };
        let outcome = scheduler
            .submit(vec![1, 10], 2, &sampling, None, stream, RequestMetadata::default())
            .expect("submit")
            .wait(None);
        if stream {
            assert_eq!(
                outcome.err().and_then(|e| generation_code(&e)),
                Some(GenerationErrorCode::OutputBackpressure),
                "metadata counts toward backpressure limits"
            );
        } else {
            assert_eq!(
                outcome.expect("wait").logprobs.len(),
                2,
                "metadata does not count toward the text byte limit"
            );
        }
    }
}

#[test]
fn runner_failure_invalidates_and_does_not_poison_replacement() {
    let control = FakeControl::with_gate(Config::default(), |g| g.throw_advance_label = Some(9));
    let scheduler = scheduler(&control, 1);
    let failure = submit(&scheduler, &[9, 90], 2).wait(None).expect_err("runner failure");
    assert_eq!(
        failure.message(),
        "injected scheduler runner failure",
        "runner failure reaches the submitting client"
    );
    assert!(
        !scheduler.session_states()[0].processing,
        "a failed request releases its visible session"
    );
    control.gate().throw_advance_label = None;
    assert_eq!(
        wait(&mut submit(&scheduler, &[8, 80], 2)).tokens,
        expected_tokens(8, 2),
        "replacement request succeeds after runner failure"
    );
}

#[test]
fn first_token_precedes_snapshot_and_preserves_budget() {
    for multi in [false, true] {
        let captured = Arc::new(Semaphore::default());
        let release = Arc::new(Semaphore::default());
        let captures = Arc::new(AtomicUsize::new(0));
        let callback = {
            let (captured, release, captures) =
                (captured.clone(), release.clone(), captures.clone());
            Arc::new(move || {
                if captures.fetch_add(1, Ordering::SeqCst) == 0 {
                    captured.release();
                    release.acquire();
                }
            }) as Arc<dyn Fn() + Send + Sync>
        };
        let control = FakeControl::new(Config {
            multi_token_decode: multi,
            preview_first_token: true,
            snapshot_callback: Some(callback),
            ..Config::default()
        });
        let scheduler = scheduler(&control, 1);
        let mut request = submit_streaming(&scheduler, &[1, 10], 7);
        let first_token = Arc::new(Semaphore::default());
        let tokens = std::thread::scope(|scope| {
            let waiter = {
                let first_token = first_token.clone();
                scope.spawn(move || {
                    request
                        .wait(Some(&mut |_: &TokenPiece<'_>| {
                            first_token.release();
                            true
                        }))
                        .expect("wait")
                        .tokens
                })
            };
            assert!(captured.try_acquire_for(TEST_TIMEOUT), "snapshot capture reached");
            let published = first_token.try_acquire_for(Duration::from_secs(1));
            release.release();
            assert!(published, "first token is delivered while snapshot capture blocks");
            waiter.join().expect("waiter")
        });
        assert_eq!(
            tokens,
            expected_tokens(1, 7),
            "preview is emitted once and counts toward the original budget"
        );
    }
    for limit in [1, 7] {
        let control = FakeControl::new(Config {
            multi_token_decode: true,
            preview_first_token: true,
            batched_multi_token_decode: true,
            supports_batched_advance: true,
            ..Config::default()
        });
        let scheduler = scheduler(&control, 4);
        let mut requests: Vec<SchedulerRequest> =
            (1..=4).map(|label| submit(&scheduler, &[label, 10], limit)).collect();
        for (index, request) in requests.iter_mut().enumerate() {
            assert_eq!(
                wait(request).tokens,
                expected_tokens(index as Token + 1, limit),
                "batched previews retain independent token limits"
            );
        }
    }
}

#[test]
fn snapshot_does_not_block_other_requests() {
    for multi in [false, true] {
        let entered = Arc::new(Semaphore::default());
        let release = Arc::new(Semaphore::default());
        let captures = Arc::new(AtomicUsize::new(0));
        let callback = {
            let (entered, release, captures) = (entered.clone(), release.clone(), captures.clone());
            Arc::new(move || {
                if captures.fetch_add(1, Ordering::SeqCst) == 0 {
                    entered.release();
                    release.acquire();
                }
            }) as Arc<dyn Fn() + Send + Sync>
        };
        let control = FakeControl::new(Config {
            multi_token_decode: multi,
            preview_first_token: true,
            supports_batched_advance: true,
            batched_multi_token_decode: multi,
            snapshot_callback: Some(callback),
            ..Config::default()
        });
        let scheduler = chunked(&control, 2, 2);
        let mut first = submit(&scheduler, &[1, 10], 7);
        let started = entered.try_acquire_for(TEST_TIMEOUT);
        let mut second = submit(&scheduler, &[2, 20, 21, 22, 23, 24, 25], 7);
        let (sender, receiver) = mpsc::channel();
        let second_result = std::thread::scope(|scope| {
            scope.spawn(move || {
                let _ = sender.send(second.wait(None));
            });
            let independent = receiver.recv_timeout(TEST_TIMEOUT);
            release.release();
            assert!(started && independent.is_ok(), "one capture must not block other requests");
            independent.ok().and_then(|r| r.ok()).expect("second result")
        });
        assert_eq!(second_result.tokens, expected_tokens(2, 7), "other request stays independent");
        assert!(
            second_result.max_prefill_chunk_tokens == 2 && second_result.prefill_chunks == 4,
            "prefill stays bounded while an already-published request captures"
        );
        let first_result = wait(&mut first);
        assert_eq!(first_result.tokens, expected_tokens(1, 7), "captured request resumes exactly");
        let advance_ms = control.first_request_advance_ns.load(Ordering::Relaxed) as f64 / 1e6;
        assert!(
            advance_ms > 0.0 && first_result.decode_ms >= advance_ms,
            "async snapshot time must not be subtracted from timed model work"
        );
        let cached = wait(&mut submit(&scheduler, &[1, 10], 7));
        assert!(
            cached.cache_hit && cached.tokens == expected_tokens(1, 7),
            "asynchronous capture retains the immutable prompt frontier"
        );
    }
}

/// A speculative runner that batches only plain advances defers a published
/// token while its snapshot captures. When that request later decodes alone,
/// the multi-token step must advance the deferred token first instead of
/// failing with a pending token.
#[test]
fn deferred_advance_resumes_multi_token_decode() {
    let entered = Arc::new(Semaphore::default());
    let release = Arc::new(Semaphore::default());
    let captures = Arc::new(AtomicUsize::new(0));
    // Both prompts capture concurrently, so gate the first request's capture
    // by its label: gating the peer's would keep the peer from finishing.
    let callback = {
        let (entered, release, captures) = (entered.clone(), release.clone(), captures.clone());
        Arc::new(move |label: Token| {
            if label == 1 && captures.fetch_add(1, Ordering::SeqCst) == 0 {
                entered.release();
                assert!(release.try_acquire_for(TEST_TIMEOUT), "snapshot gate timed out");
            }
        }) as Arc<dyn Fn(Token) + Send + Sync>
    };
    let control = FakeControl::with_gate(
        Config {
            max_context: 4096,
            multi_token_decode: true,
            batched_multi_token_decode: false,
            supports_batched_advance: true,
            labeled_snapshot_callback: Some(callback),
            ..Config::default()
        },
        |g| g.block_prefill_label = Some(1),
    );
    let scheduler = chunked(&control, 2, 2);
    let mut first = submit(&scheduler, &[1, 10], 7);
    control.wait_for_prefill(1);
    let mut second = submit(&scheduler, &[2, 20], 2);
    control.release_prefill();
    let started = entered.try_acquire_for(TEST_TIMEOUT);
    // The peer finishes while the first request still captures, so the
    // first returns to decoding alone with its published token not yet
    // advanced.
    let (sender, receiver) = mpsc::channel();
    let second_result = std::thread::scope(|scope| {
        scope.spawn(move || {
            let _ = sender.send(second.wait(None));
        });
        let peer = receiver.recv_timeout(TEST_TIMEOUT);
        release.release();
        assert!(started && peer.is_ok(), "the peer finishes during the first capture");
        peer.expect("peer").expect("second result")
    });
    assert_eq!(second_result.tokens, expected_tokens(2, 2), "peer finishes during the capture");
    let first_result = wait(&mut first);
    assert_eq!(
        first_result.tokens,
        expected_tokens(1, 7),
        "deferred advance resumes multi-token decode exactly"
    );
}

/// A request leaving its capture decodes before another bounded chunk of a
/// peer's prefill.
/// A restore's copies run beside a running decoder instead of stopping it,
/// but only where they run on a copy engine: without one they would wait
/// behind decode work, so the restore stops the decoder as before. A
/// restore shorter than a decode round also stops it: beside, it would wait
/// for the round (`TestRestoreCopiesRunBesideDecoders`).
fn check_restore_beside_decoders(engine: bool, longer_than_round: bool) {
    let beside = engine && longer_than_round;
    let armed = Arc::new(AtomicBool::new(false));
    let restoring = Arc::new(AtomicBool::new(false));
    let decoded = Arc::new(AtomicBool::new(false));
    let observed: Arc<std::sync::OnceLock<std::sync::Weak<FakeControl>>> = Arc::default();
    let advances = |control: &FakeControl| {
        control
            .events()
            .iter()
            .filter(|event| event.kind == EventKind::Advance && event.label == 2)
            .count()
    };
    let callback = {
        let (armed, restoring, decoded, observed) =
            (armed.clone(), restoring.clone(), decoded.clone(), observed.clone());
        Arc::new(move || {
            if !armed.load(Ordering::SeqCst) || restoring.swap(true, Ordering::SeqCst) {
                return;
            }
            let Some(control) = observed.get().and_then(std::sync::Weak::upgrade) else {
                return;
            };
            let before = advances(&control);
            // Inline, no decoder may step: wait long enough to see one.
            let deadline =
                Instant::now() + if beside { TEST_TIMEOUT } else { Duration::from_millis(100) };
            while Instant::now() < deadline && advances(&control) < before + 3 {
                std::thread::sleep(Duration::from_millis(1));
            }
            decoded.store(advances(&control) != before, Ordering::SeqCst);
        }) as Arc<dyn Fn() + Send + Sync>
    };
    let control = FakeControl::new(Config {
        max_context: 4096,
        snapshots: true,
        restore_beside_decode: engine,
        restore_callback: Some(callback),
        ..Config::default()
    });
    let _ = observed.set(Arc::downgrade(&control));
    // The fake checkpoint is small: copy it beside decoders all the same,
    // unless its estimate counts against their rounds (500 us each here).
    let scheduler = make_scheduler(
        &control,
        2,
        2,
        TextSchedulerPolicy {
            restore_beside_decoders_after: Duration::ZERO,
            restore_beside_rounds: if longer_than_round { 0.0 } else { 1.0 },
            ..TextSchedulerPolicy::default()
        },
    );
    let history = vec![1; 2200];
    assert!(!wait(&mut submit(&scheduler, &history, 2)).cancelled);
    control.advance_delay_us.store(500, Ordering::SeqCst);
    let mut decoder = submit(&scheduler, &[2, 20], 2000);
    let deadline = Instant::now() + TEST_TIMEOUT;
    while advances(&control) == 0 {
        assert!(Instant::now() < deadline, "the decoder never advanced");
        std::thread::sleep(Duration::from_millis(1));
    }
    // Diverges after the history's 2,048-token checkpoint: no live
    // frontier continues it, so admission restores that checkpoint from
    // RAM.
    let mut branch = history[..2100].to_vec();
    branch.push(9);
    armed.store(true, Ordering::SeqCst);
    let restored = wait(&mut submit(&scheduler, &branch, 2));
    control.advance_delay_us.store(0, Ordering::SeqCst);
    assert!(
        restoring.load(Ordering::SeqCst) && restored.cache_hit && restored.cache_restore_bytes > 0,
        "the branch restores a RAM checkpoint"
    );
    assert_eq!(
        decoded.load(Ordering::SeqCst),
        beside,
        "{}",
        if beside {
            "the decoder advances while the restore copies"
        } else if engine {
            "a restore shorter than a decode round stops the decoder"
        } else {
            "without an engine the restore stops the decoder"
        }
    );
    assert!(!wait(&mut decoder).cancelled, "the decoder completes");
}

#[test]
fn restore_copies_run_beside_decoders() {
    check_restore_beside_decoders(true, true);
    check_restore_beside_decoders(false, true);
    check_restore_beside_decoders(true, false);
}

#[test]
fn captured_decoder_resumes_before_more_prefill() {
    let entered = Arc::new(Semaphore::default());
    let release = Arc::new(Semaphore::default());
    let finished = Arc::new(Semaphore::default());
    let captures = Arc::new(AtomicUsize::new(0));
    let callback = {
        let (entered, release, finished, captures) =
            (entered.clone(), release.clone(), finished.clone(), captures.clone());
        Arc::new(move || {
            if captures.fetch_add(1, Ordering::SeqCst) == 0 {
                entered.release();
                release.acquire();
                finished.release();
            }
        }) as Arc<dyn Fn() + Send + Sync>
    };
    let control = FakeControl::with_gate(
        Config {
            max_context: 4096,
            preview_first_token: true,
            snapshot_callback: Some(callback),
            ..Config::default()
        },
        |gate| gate.block_prefill_label = Some(2),
    );
    let scheduler = chunked(&control, 2, 2);
    let mut first = submit(&scheduler, &[1, 10], 3);
    assert!(entered.try_acquire_for(TEST_TIMEOUT), "first capture starts");
    let mut second = submit(&scheduler, &[2, 20, 21, 22, 23, 24, 25, 26, 27], 1);
    // Finish the capture while the peer's bounded chunk is still running.
    control.wait_for_prefill(2);
    release.release();
    assert!(finished.try_acquire_for(TEST_TIMEOUT), "first capture finishes");
    std::thread::sleep(Duration::from_millis(50));
    control.release_prefill();
    assert_eq!(wait(&mut first).tokens, expected_tokens(1, 3), "captured request resumes exactly");
    assert_eq!(wait(&mut second).tokens, expected_tokens(2, 1), "peer prefill completes");
    let events = control.events();
    assert!(
        event_index(&events, EventKind::Advance, 1, 0)
            < event_index(&events, EventKind::Prefill, 2, 1),
        "a request leaving capture decodes before another peer chunk: {events:?}"
    );
}

/// Releases its semaphore when dropped: stored in a thread-local, it
/// signals that the thread has exited.
struct ExitSignal(Arc<Semaphore>);

impl Drop for ExitSignal {
    fn drop(&mut self) {
        self.0.release();
    }
}

thread_local! {
    static ON_EXIT: std::cell::RefCell<Option<ExitSignal>> =
        const { std::cell::RefCell::new(None) };
}

#[test]
fn captured_prefill_resumes_before_repeated_peer_prefill() {
    let started = Instant::now();
    for older_waiter in [false, true] {
        let entered = Arc::new(Semaphore::default());
        let release = Arc::new(Semaphore::default());
        let exited = Arc::new(Semaphore::default());
        let older_entered = Arc::new(Semaphore::default());
        let release_older = Arc::new(Semaphore::default());
        let captures = Arc::new(AtomicUsize::new(0));
        let callback = {
            let (entered, release, exited, captures) =
                (entered.clone(), release.clone(), exited.clone(), captures.clone());
            Arc::new(move || {
                if captures.fetch_add(1, Ordering::SeqCst) == 0 {
                    entered.release();
                    release.acquire();
                    // The capture thread signals once it has exited, when
                    // the scheduler sees its capture finished.
                    ON_EXIT.with(|slot| *slot.borrow_mut() = Some(ExitSignal(exited.clone())));
                }
            }) as Arc<dyn Fn() + Send + Sync>
        };
        let before_prefill = older_waiter.then(|| {
            let (older_entered, release_older) = (older_entered.clone(), release_older.clone());
            let older_calls = AtomicUsize::new(0);
            Arc::new(move |label: Token| {
                if label == 3 && older_calls.fetch_add(1, Ordering::SeqCst) == 0 {
                    older_entered.release();
                    release_older.acquire();
                }
            }) as Arc<dyn Fn(Token) + Send + Sync>
        });
        let control = FakeControl::with_gate(
            Config {
                max_context: 4096,
                preview_first_token: true,
                snapshot_callback: Some(callback),
                before_prefill,
                scheduling: Some(TextSchedulingProfile {
                    pass_tokens: 4096,
                    ..TextSchedulingProfile::default()
                }),
                ..Config::default()
            },
            |gate| gate.block_prefill_label = Some(2),
        );
        // Keep the production prompt unit and a model pass wider than it,
        // which a lone prompt keeps while a session is free. The peer is
        // longer than that unit, so it has another turn after the held
        // prefill.
        let scheduler = scheduler(&control, if older_waiter { 3 } else { 2 });
        let mut first = submit(&scheduler, &[1; 2200], 3);
        assert!(entered.try_acquire_for(TEST_TIMEOUT), "partial prompt capture starts");
        let mut older = older_waiter.then(|| {
            let request = submit(&scheduler, &[3; 3000], 1);
            assert!(
                older_entered.try_acquire_for(TEST_TIMEOUT),
                "older prefill is resident before the peer is admitted"
            );
            request
        });
        let mut second = submit(&scheduler, &[2; 3000], 1);
        if older_waiter {
            release_older.release();
        }
        control.wait_for_prefill(2);
        release.release();
        // The scheduler stays inside the peer's held call while the capture
        // thread finishes.
        let ready = exited.try_acquire_for(TEST_TIMEOUT);
        control.release_prefill();
        assert!(ready, "partial prompt capture is ready before the peer returns");
        let first_result = wait(&mut first);
        let second_result = wait(&mut second);
        assert!(
            first_result.tokens == expected_tokens(1, 3) && first_result.prefill_tokens == 2200,
            "captured prefill preserves output and exact prompt work"
        );
        assert!(
            second_result.tokens == expected_tokens(2, 1) && second_result.prefill_tokens == 3000,
            "peer prefill preserves output and exact prompt work"
        );
        if let Some(older) = older.as_mut() {
            let result = wait(older);
            assert!(
                result.tokens == expected_tokens(3, 1) && result.prefill_tokens == 3000,
                "older waiting prefill preserves output and exact prompt work"
            );
        }
        let events = control.events();
        let first_resume = event_index(&events, EventKind::Prefill, 1, 1);
        let peer_repeat = event_index(&events, EventKind::Prefill, 2, 1);
        assert!(
            first_resume != events.len() && peer_repeat != events.len(),
            "both requests have a partial prefill continuation: {events:?}"
        );
        assert!(
            first_resume < peer_repeat,
            "ready partial prefill resumes before its peer repeats: {events:?}"
        );
        if older_waiter {
            assert!(
                event_index(&events, EventKind::Prefill, 3, 1) < first_resume,
                "resumed capture preserves an older queued prefill's turn: {events:?}"
            );
        }
    }
    println!("Captured prefill resume cases: {:.1} ms", started.elapsed().as_secs_f64() * 1e3);
}

#[test]
fn captures_at_capacity_allow_queued_progress() {
    for multi in [false, true] {
        for capacity in [1usize, 2, 4] {
            let entered = Arc::new(Semaphore::default());
            let release = Arc::new(Semaphore::default());
            let captures = Arc::new(AtomicUsize::new(0));
            let callback = {
                let (entered, release, captures) =
                    (entered.clone(), release.clone(), captures.clone());
                Arc::new(move || {
                    if captures.fetch_add(1, Ordering::SeqCst) < capacity {
                        entered.release();
                        release.acquire();
                    }
                }) as Arc<dyn Fn() + Send + Sync>
            };
            let control = FakeControl::new(Config {
                multi_token_decode: multi,
                preview_first_token: true,
                supports_batched_advance: true,
                batched_multi_token_decode: multi,
                snapshot_callback: Some(callback),
                ..Config::default()
            });
            let scheduler = scheduler(&control, capacity);
            let mut requests = Vec::new();
            for i in 0..capacity {
                // Captures during prefill as well as after first-token
                // publication, including the single-slot admission deadlock.
                requests.push(
                    scheduler
                        .submit(
                            vec![i as Token + 1, 10],
                            7,
                            &SamplingConfig::default(),
                            None,
                            false,
                            RequestMetadata {
                                cache_prefix_tokens: usize::from(multi),
                                ..RequestMetadata::default()
                            },
                        )
                        .expect("submit"),
                );
                assert!(
                    entered.try_acquire_for(TEST_TIMEOUT),
                    "every resident reaches snapshot capture"
                );
            }
            for i in capacity..capacity * 2 {
                requests.push(submit(&scheduler, &[i as Token + 1, 10], 7));
            }
            release.release_n(capacity);
            let (sender, receiver) = mpsc::channel();
            std::thread::scope(|scope| {
                scope.spawn(move || {
                    let tokens: Vec<Vec<Token>> =
                        requests.iter_mut().map(|r| wait(r).tokens).collect();
                    let _ = sender.send(tokens);
                });
                let tokens = receiver
                    .recv_timeout(TEST_TIMEOUT)
                    .expect("all slots capturing must not deadlock queued admission");
                for (i, tokens) in tokens.iter().enumerate() {
                    assert_eq!(
                        tokens,
                        &expected_tokens(i as Token + 1, 7),
                        "capture and queued requests retain independent output"
                    );
                }
            });
        }
    }
}

#[test]
fn shutdown_cancels_runner_acquisition() {
    let control = FakeControl::new(Config::default());
    let pool = Arc::new(
        TextRunnerPool::new(Arc::new(FakeRunner::new(control.clone())), 1, None).expect("pool"),
    );
    let lease = pool.acquire(vec![1, 10]).expect("acquire");
    let scheduler = TextGenerationScheduler::new(pool.clone(), TextSchedulerPolicy::default())
        .expect("scheduler");
    let acquiring = Arc::new(Semaphore::default());
    let notified = Arc::new(AtomicBool::new(false));
    let check = {
        let (acquiring, notified) = (acquiring.clone(), notified.clone());
        Arc::new(move || {
            if !notified.swap(true, Ordering::SeqCst) {
                acquiring.release();
            }
            false
        })
    };
    let _request = scheduler
        .submit(
            vec![2, 10],
            7,
            &SamplingConfig::default(),
            Some(check),
            false,
            RequestMetadata::default(),
        )
        .expect("submit");
    assert!(
        acquiring.try_acquire_for(TEST_TIMEOUT),
        "request reaches admission with external runner lease"
    );
    let (sender, receiver) = mpsc::channel();
    let stopper = std::thread::spawn(move || {
        drop(scheduler);
        let _ = sender.send(());
    });
    let completed = receiver.recv_timeout(TEST_TIMEOUT).is_ok();
    drop(lease);
    assert!(completed, "shutdown cancels acquisition of a leased runner");
    stopper.join().expect("stopper");
}

/// Concurrent arrivals sharing a long prefix with a request still prefilling
/// wait for its checkpoint instead of prefilling the same tokens.
#[test]
fn concurrent_shared_prefixes_prefill_once() {
    let control = shared_prefix_control(true);
    let scheduler = scheduler(&control, 4);
    let leader_prompt = shared_prompt(1200, 7000, 100);
    let mut leader = submit(&scheduler, &leader_prompt, 2);
    control.wait_for_prefill(1);
    // While the leader prefills: an identical prompt, one diverging after the
    // shared system prompt, and one sharing too little to wait for.
    let mut identical = submit(&scheduler, &leader_prompt, 2);
    let mut diverging = submit(&scheduler, &shared_prompt(1200, 8000, 100), 2);
    let mut unrelated = submit(&scheduler, &shared_prompt(100, 9000, 900), 2);
    control.release_prefill();
    let a = wait(&mut leader);
    let b = wait(&mut identical);
    let d = wait(&mut diverging);
    let e = wait(&mut unrelated);
    for result in [&a, &b, &d, &e] {
        assert_eq!(result.tokens, expected_tokens(1, 2), "every output is preserved");
    }
    assert!(
        a.prefill_tokens == 1300 && a.shared_prefix_wait_ms == 0.0,
        "the leader prefills its prompt without waiting"
    );
    assert!(
        b.cached_prompt_tokens == 1299 && b.prefill_tokens == 1 && b.shared_prefix_wait_ms > 0.0,
        "an identical arrival restores the leader's last prefill position: {} {} {}",
        b.cached_prompt_tokens,
        b.prefill_tokens,
        b.shared_prefix_wait_ms
    );
    assert!(
        d.cached_prompt_tokens == 1200 && d.prefill_tokens == 100 && d.shared_prefix_wait_ms > 0.0,
        "a diverging arrival restores the shared prefix and prefills its tail: {} {} {}",
        d.cached_prompt_tokens,
        d.prefill_tokens,
        d.shared_prefix_wait_ms
    );
    assert!(
        e.cached_prompt_tokens == 0 && e.prefill_tokens == 1000 && e.shared_prefix_wait_ms == 0.0,
        "a short shared prefix is prefilled without waiting"
    );
}

/// A read-only resident shares no checkpoint. A request whose prompt it
/// shares longest still parks behind the capturing peer that shares a
/// shorter prefix, instead of picking the read-only one and prefilling
/// alone (Gufo #1773, `TestSharedPrefixWaitSkipsReadOnlyLeader`).
#[test]
fn shared_prefix_wait_skips_read_only_leader() {
    let control = shared_prefix_control(true);
    let scheduler = scheduler(&control, 4);
    let prompt = shared_prompt(1200, 8000, 100);
    let read_only = RequestMetadata { cache_capture: false, ..RequestMetadata::default() };
    let mut reader = scheduler
        .submit(prompt.clone(), 2, &SamplingConfig::default(), None, false, read_only)
        .expect("submit");
    control.wait_for_prefill(1);
    let mut peer = submit(&scheduler, &shared_prompt(1200, 7000, 100), 2);
    let mut follower = submit(&scheduler, &prompt, 2);
    control.release_prefill();
    let r = wait(&mut reader);
    let p = wait(&mut peer);
    let f = wait(&mut follower);
    for result in [&r, &p, &f] {
        assert_eq!(result.tokens, expected_tokens(1, 2), "read-only peers preserve every output");
    }
    assert!(
        p.shared_prefix_wait_ms == 0.0 && p.prefill_tokens == 1300,
        "nobody parks behind a read-only request: {} {}",
        p.shared_prefix_wait_ms,
        p.prefill_tokens
    );
    assert!(
        f.cached_prompt_tokens == 1200 && f.shared_prefix_wait_ms > 0.0,
        "a peer parks behind the capturing request, not the read-only one: {} {}",
        f.cached_prompt_tokens,
        f.shared_prefix_wait_ms
    );
}

/// A scheduled read-only request captures no checkpoint and keeps no
/// frontier, so the same prompt sent next reuses nothing (Gufo #1773,
/// `TestReadOnlyRequestRetainsNothing`).
#[test]
fn read_only_request_retains_nothing() {
    let captures = Arc::new(AtomicUsize::new(0));
    let counted = captures.clone();
    let control = FakeControl::new(Config {
        max_context: 4096,
        prefill_capacity: 256,
        snapshot_callback: Some(Arc::new(move || {
            counted.fetch_add(1, Ordering::SeqCst);
        })),
        ..Config::default()
    });
    let scheduler = scheduler(&control, 1);
    let prompt = shared_prompt(1200, 7000, 100);
    let read_only = RequestMetadata { cache_capture: false, ..RequestMetadata::default() };
    let first = wait(
        &mut scheduler
            .submit(prompt.clone(), 2, &SamplingConfig::default(), None, false, read_only)
            .expect("submit"),
    );
    assert_eq!(captures.load(Ordering::SeqCst), 0, "a read-only request captures nothing");
    let second = wait(&mut submit(&scheduler, &prompt, 2));
    assert!(
        first.tokens == expected_tokens(1, 2) && second.tokens == expected_tokens(1, 2),
        "read-only output matches"
    );
    assert_eq!(
        second.cached_prompt_tokens, 0,
        "a read-only request leaves no checkpoint or frontier to reuse"
    );
    assert_eq!(
        first.prefill_tokens,
        prompt.len(),
        "a read-only request prefills its whole prompt cold"
    );
}

/// A follower admitted after its leader's cancellation prefills alone
///.
#[test]
fn leader_cancelled_before_follower_is_admitted() {
    let control = shared_prefix_control(true);
    let scheduler = scheduler(&control, 2);
    let prompt = shared_prompt(1200, 7000, 100);
    let mut leader = submit(&scheduler, &prompt, 2);
    control.wait_for_prefill(1);
    let mut follower = submit(&scheduler, &prompt, 2);
    leader.cancel();
    control.release_prefill();
    let a = wait(&mut leader);
    let b = wait(&mut follower);
    assert!(a.cancelled, "the leader is cancelled");
    assert!(
        !b.cancelled
            && b.tokens == expected_tokens(1, 2)
            && b.cached_prompt_tokens + b.prefill_tokens == prompt.len(),
        "a follower admitted after its leader's cancellation prefills alone"
    );
}

/// Sessions follow admitted requests from admission to their end, with live
/// prompt and generation progress.
#[test]
fn session_states_follow_admitted_requests() {
    let control = FakeControl::with_gate(Config::default(), |gate| {
        gate.block_advance_label = Some(1);
        gate.block_prefill_label = Some(2);
    });
    let scheduler = scheduler(&control, 2);
    let all_idle = |scheduler: &Scheduler| {
        let states = scheduler.session_states();
        states.len() == 2
            && states.iter().all(|state| {
                !state.processing
                    && state.request_id == 0
                    && state.prompt_tokens == 0
                    && state.generated_tokens == 0
            })
    };
    assert!(all_idle(&scheduler), "every session starts idle");

    let mut first = submit(&scheduler, &[1, 10], 8);
    control.wait_for_advance(1);
    let states = scheduler.session_states();
    assert!(
        states[0].processing
            && states[0].request_id == first.id()
            && states[0].prompt_tokens == 2
            && states[0].cached_prompt_tokens == 0
            && states[0].processed_prompt_tokens == 2
            && states[0].generated_tokens == 1
            && states[0].remaining_tokens == 7
            && !states[1].processing,
        "a decoding request reports its session progress: {states:?}"
    );
    let mut second = submit(&scheduler, &[2, 20, 21], 1);
    assert!(!scheduler.session_states()[1].processing, "a queued request does not hold a session");
    control.release_advance();
    control.wait_for_prefill(2);
    let states = scheduler.session_states();
    assert!(
        states[0].processing
            && states[0].request_id == first.id()
            && states[1].processing
            && states[1].request_id == second.id()
            && states[1].prompt_tokens == 3
            && states[1].processed_prompt_tokens == 0
            && states[1].generated_tokens == 0
            && states[1].remaining_tokens == 1,
        "concurrent requests hold distinct sessions: {states:?}"
    );
    control.release_prefill();
    assert!(
        wait(&mut first).tokens.len() == 8 && wait(&mut second).tokens.len() == 1,
        "both requests complete"
    );
    assert!(all_idle(&scheduler), "completed requests release their sessions");

    let cache_control =
        FakeControl::new(Config { snapshot_callback: Some(Arc::new(|| {})), ..Config::default() });
    let cache_scheduler = scheduler_fixture::scheduler(&cache_control, 2);
    wait(&mut submit(&cache_scheduler, &[1, 10], 1));
    cache_control.gate().block_prefill_label = Some(1);
    let mut continuation = submit(&cache_scheduler, &[1, 10, 100, 11], 2);
    cache_control.wait_for_prefill(1);
    let resumed = cache_scheduler.session_states()[0].clone();
    assert!(
        resumed.processing
            && resumed.request_id == continuation.id()
            && resumed.prompt_tokens == 4
            && resumed.cached_prompt_tokens == 3
            && resumed.processed_prompt_tokens == 0,
        "a continuation reports its cached prompt tokens: {resumed:?}"
    );
    continuation.cancel();
    cache_control.release_prefill();
    assert!(wait(&mut continuation).cancelled, "continuation is cancelled");
    assert!(
        !cache_scheduler.session_states()[0].processing,
        "cancelled requests release their sessions"
    );

    let speculative = FakeControl::new(Config { multi_token_decode: true, ..Config::default() });
    assert!(
        scheduler_fixture::scheduler(&speculative, 1).session_states()[0].speculative,
        "multi-token decoding is reported as speculative"
    );
}

fn submit_with_progress(
    scheduler: &Scheduler,
    prompt: &[Token],
    max_tokens: usize,
    stream: bool,
    return_progress: bool,
) -> SchedulerRequest {
    scheduler
        .submit(
            prompt.to_vec(),
            max_tokens,
            &SamplingConfig::default(),
            None,
            stream,
            RequestMetadata { return_progress, ..RequestMetadata::default() },
        )
        .expect("submit")
}

/// Streamed `return_progress` requests report prompt progress before their
/// first token.
#[test]
fn prompt_progress_precedes_streamed_tokens() {
    let control =
        FakeControl::new(Config { prefill_capacity: 2, snapshots: true, ..Config::default() });
    let scheduler = scheduler(&control, 1);
    let run = |prompt: &[Token], stream: bool, report_progress: bool| {
        let mut progress: Vec<PromptProgress> = Vec::new();
        let tokens = std::cell::Cell::new(0);
        let mut request = submit_with_progress(&scheduler, prompt, 2, stream, report_progress);
        request
            .wait_streaming(StreamCallbacks {
                on_token: Some(&mut |_: &TokenPiece<'_>| {
                    tokens.set(tokens.get() + 1);
                    true
                }),
                on_progress: Some(&mut |value: &PromptProgress| {
                    assert_eq!(tokens.get(), 0, "prompt progress precedes generated tokens");
                    assert!(
                        progress.last().is_none_or(|last| value.processed >= last.processed),
                        "prompt progress never moves backwards"
                    );
                    progress.push(*value);
                    true
                }),
                on_start: None,
            })
            .expect("wait");
        progress
    };

    let cold = run(&[7, 70, 71, 72, 73], true, true);
    assert!(
        cold.last().is_some_and(|last| last.total == 5 && last.cache == 0 && last.processed == 5),
        "cold prompt progress ends with the complete prompt: {cold:?}"
    );
    let cached = run(&[7, 70, 71, 72, 73, 700, 701, 80], true, true);
    assert!(
        cached.last().is_some_and(|last| last.total == 8 && last.cache == 7 && last.processed == 8),
        "cached prompt progress counts reused tokens as processed: {cached:?}"
    );
    assert!(
        run(&[9, 90, 91], false, true).is_empty(),
        "buffered requests do not publish prompt progress"
    );
    assert!(
        run(&[9, 90, 91], true, false).is_empty(),
        "streaming alone does not enable progress publication"
    );
}

#[test]
fn prompt_progress_cancellation() {
    let control =
        FakeControl::with_gate(Config { prefill_capacity: 2, ..Config::default() }, |gate| {
            gate.block_prefill_label = Some(1)
        });
    let scheduler = scheduler(&control, 2);
    let mut request = submit_with_progress(&scheduler, &[1, 10, 11, 12], 8, true, true);
    control.wait_for_prefill(1);
    let received = Arc::new(Semaphore::default());
    let consumer = {
        let received = received.clone();
        std::thread::spawn(move || {
            let result = request
                .wait_streaming(StreamCallbacks {
                    on_progress: Some(&mut |_: &PromptProgress| {
                        received.release();
                        false
                    }),
                    ..StreamCallbacks::default()
                })
                .expect("wait");
            assert!(result.cancelled, "progress callback can cancel before the first token");
        })
    };
    assert!(received.try_acquire_for(TEST_TIMEOUT), "initial progress is live");
    control.release_prefill();
    consumer.join().expect("consumer");
    let peer = wait(&mut submit(&scheduler, &[2, 20], 2));
    assert!(
        !peer.cancelled && peer.completion_tokens == 2,
        "progress cancellation leaves peer state usable"
    );
}

/// Admission decisions are logged only at debug.
#[test]
fn admission_logging_is_debug_tier_only() {
    let run = |level: LogLevel| {
        let control =
            FakeControl::with_gate(Config::default(), |g| g.block_advance_label = Some(1));
        let scheduler = make_scheduler(
            &control,
            1,
            0,
            TextSchedulerPolicy {
                max_pending_requests: 1,
                max_pending_requests_per_client: 1,
                ..TextSchedulerPolicy::default()
            },
        );
        // Submissions log on the submitting thread.
        let ((mut active, mut queued, rejected), log) = logging::capture_at(level, || {
            let active = submit_for(&scheduler, &[1], 4, "active-client").expect("submit");
            control.wait_for_advance(1);
            let queued = submit_for(&scheduler, &[2], 1, "queued-client").expect("submit");
            let rejected = submit_for(&scheduler, &[3], 1, "third-client")
                .err()
                .and_then(|e| generation_code(&e));
            (active, queued, rejected)
        });
        control.release_advance();
        wait(&mut active);
        wait(&mut queued);
        assert_eq!(
            rejected,
            Some(GenerationErrorCode::QueueFull),
            "admission logging still rejects a full pending queue"
        );
        log
    };
    assert!(!run(LogLevel::Info).contains("event=admission"));
    let log = run(LogLevel::Debug);
    assert!(log.contains("[DEBUG] [scheduler] event=admitted"), "{log}");
    assert!(log.contains(" client_id=queued-client queued=1"), "{log}");
    assert!(
        log.contains(
            "event=admission_refused reason=queue_full queued=1 limit=1 client_id=third-client"
        ),
        "{log}"
    );
}

fn is_device_lost(error: &gufo_core::text::Error) -> bool {
    error.generation_code() == Some(GenerationErrorCode::DeviceLost)
        && error.message() == gufo_core::text::DEVICE_LOST_MESSAGE
}

/// A failure on a lost device makes the loss permanent: queued and
/// cancelled work fail without touching the device, no state is reset, and
/// later submissions are refused.
#[test]
fn device_loss_is_sticky_and_reported() {
    let control = FakeControl::with_gate(Config::default(), |g| {
        g.throw_advance_label = Some(9);
        g.block_advance_label = Some(9);
    });
    control.device_lost.store(true, Ordering::Relaxed);
    let scheduler = scheduler(&control, 2);
    let mut failing = submit(&scheduler, &[9, 90], 2);
    control.wait_for_advance(9);
    let invalidations_before_loss = control.invalidations.load(Ordering::SeqCst);
    let mut queued = submit(&scheduler, &[8, 80], 2);
    let mut cancelled = submit(&scheduler, &[7, 70], 2);
    cancelled.cancel();
    control.release_advance();
    let failure = failing.wait(None).expect_err("device lost");
    assert!(is_device_lost(&failure), "a failure on a lost device reports device_lost");
    assert!(
        scheduler.device_lost() && control.device_probes.load(Ordering::SeqCst) == 1,
        "the failing work unit probes the device once"
    );
    for (request, message) in [
        (&mut queued, "queued work fails without touching the lost device"),
        (&mut cancelled, "shutdown never resets a cancelled lost-device request"),
    ] {
        let failure = request.wait(None).expect_err("device lost");
        assert!(is_device_lost(&failure), "{message}");
    }
    assert_eq!(
        control.invalidations.load(Ordering::SeqCst),
        invalidations_before_loss,
        "lost-device failure skips state invalidation"
    );
    assert!(
        control.events().iter().all(|event| event.label == 9),
        "no peer performs model work after loss"
    );
    control.gate().throw_advance_label = None;
    control.device_lost.store(false, Ordering::Relaxed);
    let refused = scheduler.submit_simple(vec![8, 80], 2, 0.0).err().expect("refused");
    assert!(is_device_lost(&refused), "submissions after device loss fail before admission");
    assert_eq!(
        control.device_probes.load(Ordering::SeqCst),
        1,
        "device loss is never probed again"
    );
}

fn is_scheduler_failed(error: &gufo_core::text::Error) -> bool {
    error.generation_code() == Some(GenerationErrorCode::SchedulerFailed)
        && error.message() == gufo_core::text::SCHEDULER_FAILED_MESSAGE
}

/// A panic on the scheduler thread fails the request it ran, the resident
/// and queued ones with it, and every later submission, instead of leaving
/// their waiters blocked for good.
#[test]
fn scheduler_panic_fails_every_request() {
    let control = FakeControl::with_gate(Config::default(), |g| {
        g.block_advance_label = Some(9);
        g.panic_advance_label = Some(9);
    });
    // One session: the second request stays queued behind the first.
    let scheduler = scheduler(&control, 1);
    let mut failing = submit(&scheduler, &[9, 90], 2);
    control.wait_for_advance(9);
    let mut queued = submit(&scheduler, &[8, 80], 2);
    assert_eq!(scheduler.fatal_failure(), None);
    control.release_advance();
    for (request, message) in
        [(&mut failing, "the panicking request fails"), (&mut queued, "queued work fails with it")]
    {
        let failure = request.wait(None).expect_err("scheduler failed");
        assert!(is_scheduler_failed(&failure), "{message}: {failure:?}");
    }
    assert_eq!(scheduler.fatal_failure(), Some(GenerationErrorCode::SchedulerFailed));
    control.gate().panic_advance_label = None;
    let refused = scheduler.submit_simple(vec![7, 70], 2, 0.0).err().expect("refused");
    assert!(is_scheduler_failed(&refused), "submissions after the panic fail before admission");
    assert!(
        control.events().iter().all(|event| event.label == 9),
        "no other request ran model work"
    );
}

/// A failed lane is classified before a successful peer commits on the same
/// context.
#[test]
fn batch_device_loss_fails_successful_peers() {
    for speculative in [false, true] {
        let control = FakeControl::with_gate(
            Config {
                multi_token_decode: speculative,
                batched_multi_token_decode: speculative,
                supports_batched_advance: true,
                ..Config::default()
            },
            |g| {
                g.block_prefill_label = Some(1);
                g.throw_advance_label = Some(2);
            },
        );
        control.device_lost.store(true, Ordering::Relaxed);
        let scheduler = scheduler(&control, 2);
        // AR gives the first decoder one advance before admitting the peer;
        // multi-token batching assembles the initial cohort first.
        let max_tokens = if speculative { 1 } else { 2 };
        let mut first = submit(&scheduler, &[1], max_tokens);
        control.wait_for_prefill(1);
        let mut second = submit(&scheduler, &[2], max_tokens);
        control.release_prefill();
        for request in [&mut first, &mut second] {
            let failure = request.wait(None).expect_err("device lost");
            assert!(
                is_device_lost(&failure),
                "device loss fails the entire batch before committing peers ({speculative})"
            );
        }
        assert!(
            control.device_probes.load(Ordering::SeqCst) == 1 && scheduler.device_lost(),
            "batch loss probes once and remains sticky"
        );
    }
}

/// Only an unclassified failure probes the device; a usable one keeps the
/// failure recoverable.
#[test]
fn failures_probe_the_device_only_when_unclassified() {
    let control = FakeControl::new(Config::default());
    control.device_lost.store(true, Ordering::Relaxed);
    let scheduler = make_scheduler(
        &control,
        1,
        0,
        TextSchedulerPolicy { max_output_bytes_per_request: 4, ..TextSchedulerPolicy::default() },
    );
    let limited = submit(&scheduler, &[7], 3).wait(None).expect_err("limit");
    assert_eq!(limited.generation_code(), Some(GenerationErrorCode::OutputLimit));
    assert!(
        control.device_probes.load(Ordering::SeqCst) == 0 && !scheduler.device_lost(),
        "a scheduler-classified failure never probes the device"
    );

    let control = FakeControl::with_gate(Config::default(), |g| g.throw_advance_label = Some(9));
    let scheduler = scheduler_fixture::scheduler(&control, 1);
    let failure = submit(&scheduler, &[9, 90], 2).wait(None).expect_err("failure");
    assert_eq!(failure.message(), "injected scheduler runner failure");
    assert!(
        control.device_probes.load(Ordering::SeqCst) == 1 && !scheduler.device_lost(),
        "a failure on a usable device is probed once and stays recoverable"
    );
    control.gate().throw_advance_label = None;
    wait(&mut submit(&scheduler, &[8, 80], 2));
    assert_eq!(control.device_probes.load(Ordering::SeqCst), 1, "successful work never probes");
}

/// An idle scheduler polls the device without waiting, never during
/// inference, and a confirmed loss is permanent.
/// Waits until `predicate` holds for the fake control, notified under its
/// gate.
fn wait_for_control(control: &FakeControl, predicate: impl Fn() -> bool, message: &str) {
    let gate = control.gate();
    let (_gate, timeout) =
        control.condition.wait_timeout_while(gate, TEST_TIMEOUT, |_| !predicate()).expect("gate");
    assert!(!timeout.timed_out(), "{message}");
}

/// An idle scheduler tells the runner on going idle and keeps telling it
/// while idle, so it can return memory only running work holds (the RAM
/// cache under host pressure); running work does not, and device probes
/// keep their own interval (`TestIdleNotifiesRunnerWhileIdle`).
#[test]
fn idle_notifies_runner_while_idle() {
    let control = FakeControl::new(Config::default());
    let scheduler = make_scheduler(
        &control,
        1,
        0,
        TextSchedulerPolicy {
            device_probe_interval: Duration::from_millis(5),
            ..TextSchedulerPolicy::default()
        },
    );
    let calls = || control.idle_calls.load(Ordering::Relaxed);
    wait_for_control(
        &control,
        || calls() >= 3,
        "a scheduler that starts idle keeps telling the runner",
    );
    control.gate().block_prefill_label = Some(1);
    let mut request = submit(&scheduler, &[1, 10, 11], 2);
    control.wait_for_prefill(1);
    let during = calls();
    std::thread::sleep(Duration::from_millis(40));
    assert_eq!(calls(), during, "running work is not idle");
    control.release_prefill();
    assert_eq!(wait(&mut request).tokens, expected_tokens(1, 2), "the request completes normally");
    wait_for_control(
        &control,
        || calls() >= during + 2,
        "the scheduler tells the runner again once the work is done",
    );
    drop(scheduler);

    // A long probe interval does not slow the idle calls, which keep their
    // own interval, nor do they probe the device.
    let slow = FakeControl::new(Config::default());
    let _quiet = make_scheduler(
        &slow,
        1,
        0,
        TextSchedulerPolicy {
            device_probe_interval: Duration::from_secs(3600),
            idle_interval: Duration::from_millis(5),
            ..TextSchedulerPolicy::default()
        },
    );
    wait_for_control(
        &slow,
        || slow.idle_calls.load(Ordering::Relaxed) >= 3,
        "idle calls repeat at their own interval",
    );
    assert_eq!(slow.device_probes.load(Ordering::Relaxed), 0, "idle calls do not probe the device");
}

/// A host short of its reserve (Gufo #932) refuses new work with a
/// retryable `insufficient_memory` until the shortfall is small again
/// (`TestHostShortfallRefusesAdmission`).
#[test]
fn host_shortfall_refuses_admission() {
    use gufo_core::text::HostMemorySample;
    const GIB: u64 = 1 << 30;
    let control = FakeControl::new(Config::default());
    let pool = Arc::new(
        TextRunnerPool::new(Arc::new(FakeRunner::new(control.clone())), 1, None).expect("pool"),
    );
    let available = Arc::new(std::sync::atomic::AtomicU64::new(64 * GIB));
    let live = |available: &Arc<std::sync::atomic::AtomicU64>| {
        let available = available.clone();
        Arc::new(move || HostMemorySample {
            available: available.load(Ordering::SeqCst),
            ..HostMemorySample::default()
        })
    };
    pool.set_host_sampler(live(&available));
    let scheduler =
        TextGenerationScheduler::new(pool.clone(), TextSchedulerPolicy::default()).expect("start");
    assert_eq!(
        wait(&mut submit(&scheduler, &[1, 10], 2)).tokens,
        expected_tokens(1, 2),
        "a host with room admits work"
    );
    // 3 GiB available: 1 GiB short of the 4 GiB reserve, within the margin.
    available.store(3 * GIB, Ordering::SeqCst);
    assert_eq!(
        wait(&mut submit(&scheduler, &[2, 20], 2)).tokens,
        expected_tokens(2, 2),
        "a shortfall within the admission margin still admits"
    );
    // 1 GiB available: 3 GiB short.
    available.store(GIB, Ordering::SeqCst);
    let refused = scheduler.submit_simple(vec![3, 30], 2, 0.0).err().expect("refused");
    let code = refused.generation_code().expect("generation error");
    assert!(
        code == GenerationErrorCode::InsufficientMemory
            && code.http_status() == 503
            && code.retryable()
            && refused.required_bytes() == Some(3 * GIB),
        "a host deep below its reserve refuses with 503: {refused:?}"
    );
    // State promised to sessions is not memory in use: it never refuses.
    pool.set_host_sampler(Arc::new(|| HostMemorySample {
        available: 20 * GIB,
        outstanding: 30 * GIB,
        ..HostMemorySample::default()
    }));
    assert_eq!(
        wait(&mut submit(&scheduler, &[5, 50], 2)).tokens,
        expected_tokens(5, 2),
        "promised state alone does not refuse admission"
    );
    pool.set_host_sampler(live(&available));
    available.store(64 * GIB, Ordering::SeqCst);
    assert_eq!(
        wait(&mut submit(&scheduler, &[4, 40], 2)).tokens,
        expected_tokens(4, 2),
        "admission resumes once memory is back"
    );
}

#[test]
fn idle_device_probe() {
    let control = FakeControl::new(Config::default());
    control.device_pending.store(true, Ordering::Relaxed);
    let scheduler = make_scheduler(
        &control,
        1,
        0,
        TextSchedulerPolicy {
            device_probe_interval: Duration::from_millis(10),
            ..TextSchedulerPolicy::default()
        },
    );
    {
        let gate = control.gate();
        let (_gate, timeout) = control
            .condition
            .wait_timeout_while(gate, TEST_TIMEOUT, |_| {
                control.device_probes.load(Ordering::Relaxed) < 2
            })
            .expect("gate");
        assert!(!timeout.timed_out(), "an idle scheduler polls without generation or HTTP traffic");
    }
    assert!(!scheduler.device_lost(), "a pending probe is inconclusive");
    control.gate().block_prefill_label = Some(1);
    let mut request = submit(&scheduler, &[1], 2);
    control.wait_for_prefill(1);
    let probes = control.device_probes.load(Ordering::Relaxed);
    std::thread::sleep(Duration::from_millis(40));
    assert_eq!(
        control.device_probes.load(Ordering::Relaxed),
        probes,
        "an idle probe never polls during active inference"
    );
    control.release_prefill();
    assert_eq!(
        wait(&mut request).tokens,
        expected_tokens(1, 2),
        "arriving inference succeeds with an outstanding probe"
    );
    control.device_lost.store(true, Ordering::Relaxed);
    let deadline = Instant::now() + TEST_TIMEOUT;
    while !scheduler.device_lost() && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(1));
    }
    assert!(scheduler.device_lost(), "idle probe loss is fatal and sticky");
}

/// A stream reports its start at admission, before its prefill completes,
/// or after a bounded wait in the queue; buffered and cancelled requests
/// never start.
#[test]
fn stream_start_precedes_prefill() {
    let policy = |delay: Duration| TextSchedulerPolicy {
        stream_start_delay: delay,
        ..TextSchedulerPolicy::default()
    };
    let submit_stream = |scheduler: &Scheduler, prompt: &[Token], stream: bool| {
        scheduler
            .submit(
                prompt.to_vec(),
                2,
                &SamplingConfig::default(),
                None,
                stream,
                RequestMetadata::default(),
            )
            .expect("submit")
    };
    let hour = Duration::from_secs(3600);
    {
        // Admission starts a stream while its prompt is processed.
        let control =
            FakeControl::with_gate(Config::default(), |g| g.block_prefill_label = Some(1));
        let scheduler = make_scheduler(&control, 1, 0, policy(hour));
        let mut request = submit_stream(&scheduler, &[1, 10, 11], true);
        let started = Arc::new(Semaphore::default());
        let consumer = {
            let started = started.clone();
            std::thread::spawn(move || {
                let (starts, tokens) = (std::cell::Cell::new(0), std::cell::Cell::new(0));
                let result = request
                    .wait_streaming(StreamCallbacks {
                        on_token: Some(&mut |_: &TokenPiece<'_>| {
                            tokens.set(tokens.get() + 1);
                            true
                        }),
                        on_start: Some(&mut || {
                            assert_eq!(tokens.get(), 0, "stream start precedes tokens");
                            starts.set(starts.get() + 1);
                            started.release();
                            true
                        }),
                        ..StreamCallbacks::default()
                    })
                    .expect("wait");
                (result.cancelled, tokens.get(), starts.get())
            })
        };
        control.wait_for_prefill(1);
        assert!(
            started.try_acquire_for(TEST_TIMEOUT),
            "admission starts a stream before prefill completes"
        );
        control.release_prefill();
        let (cancelled, tokens, starts) = consumer.join().expect("consumer");
        assert!(!cancelled && tokens > 0 && starts == 1, "an admitted stream starts exactly once");
    }
    {
        // A stream waiting behind another request starts after the bound.
        let control =
            FakeControl::with_gate(Config::default(), |g| g.block_advance_label = Some(1));
        let scheduler = make_scheduler(&control, 1, 0, policy(Duration::from_millis(20)));
        let mut active = submit_stream(&scheduler, &[1, 10], true);
        control.wait_for_advance(1);
        let mut queued = submit_stream(&scheduler, &[2, 20], true);
        let started = Arc::new(Semaphore::default());
        let consumer = {
            let started = started.clone();
            std::thread::spawn(move || {
                let starts = std::cell::Cell::new(0);
                // The only session is busy, so the start precedes admission.
                let result = queued.wait_streaming(StreamCallbacks {
                    on_start: Some(&mut || {
                        starts.set(starts.get() + 1);
                        started.release();
                        true
                    }),
                    ..StreamCallbacks::default()
                });
                (result.expect("wait").cancelled, starts.get())
            })
        };
        assert!(started.try_acquire_for(TEST_TIMEOUT), "a queued stream starts after its bound");
        control.release_advance();
        let (cancelled, starts) = consumer.join().expect("consumer");
        assert!(
            !wait(&mut active).cancelled && !cancelled && starts == 1,
            "admission after a queued start does not start again"
        );
    }
    {
        // Buffered requests and failures before admission never start.
        let control =
            FakeControl::with_gate(Config::default(), |g| g.block_advance_label = Some(1));
        let scheduler = make_scheduler(&control, 1, 0, policy(hour));
        let mut active = submit_stream(&scheduler, &[1, 10], false);
        control.wait_for_advance(1);
        let mut queued = submit_stream(&scheduler, &[2, 20], true);
        queued.cancel();
        control.release_advance();
        let started = std::cell::Cell::new(false);
        let mut start = || {
            started.set(true);
            true
        };
        let cancelled = queued
            .wait_streaming(StreamCallbacks {
                on_start: Some(&mut start),
                ..StreamCallbacks::default()
            })
            .expect("wait")
            .cancelled;
        assert!(cancelled && !started.get(), "a request cancelled while queued never starts");
        let mut start = || {
            started.set(true);
            true
        };
        let buffered = active
            .wait_streaming(StreamCallbacks {
                on_start: Some(&mut start),
                ..StreamCallbacks::default()
            })
            .expect("wait");
        assert!(!buffered.cancelled && !started.get(), "buffered requests never start");
    }
}

/// A completed stream whose output nobody reads returns its charge when its
/// last owner drops it, as after failed HTTP headers.
#[test]
fn abandoned_completed_streams_release_their_output() {
    for drop_early in [false, true] {
        let control =
            FakeControl::with_gate(Config::default(), |g| g.block_prefill_label = Some(2));
        let scheduler = make_scheduler(
            &control,
            1,
            0,
            TextSchedulerPolicy {
                max_buffered_output_bytes_per_request: 3,
                max_buffered_output_bytes_total: 3,
                ..TextSchedulerPolicy::default()
            },
        );
        let mut barrier;
        {
            let abandoned = submit_streaming(&scheduler, &[1], 1);
            barrier = submit(&scheduler, &[2], 1);
            // The single runner admits the barrier only after the stream
            // completed; its token stays unread.
            control.wait_for_prefill(2);
            assert!(
                abandoned.phase() == TextRequestPhase::Terminal
                    && scheduler.buffered_output_bytes() == 3,
                "a completed stream keeps its unread output until it is dropped"
            );
            if drop_early {
                drop(abandoned);
            }
        }
        control.release_prefill();
        assert_eq!(
            wait(&mut barrier).tokens,
            expected_tokens(2, 1),
            "dropping completed output leaves the active request usable"
        );
        let mut output = Vec::new();
        let mut callback = |piece: &TokenPiece<'_>| {
            output.extend_from_slice(piece);
            true
        };
        let replacement = submit_streaming(&scheduler, &[3], 1)
            .wait(Some(&mut callback))
            .expect("the replacement stream reuses the abandoned capacity");
        assert!(
            replacement.tokens == expected_tokens(3, 1)
                && !output.is_empty()
                && !replacement.cancelled
        );
        assert_eq!(
            scheduler.buffered_output_bytes(),
            0,
            "abandoned and consumed output leave no reserved capacity"
        );
    }
}

/// Completed output stays readable after its scheduler is gone, and both
/// unread and consumed requests release their last owner cleanly.
#[test]
fn completed_streams_outlive_their_scheduler() {
    for consume in [false, true] {
        let mut request;
        {
            let control = FakeControl::new(Config::default());
            let scheduler = scheduler(&control, 1);
            request = submit_streaming(&scheduler, &[1], 1);
            // Completion of later work proves the unread stream is done.
            wait(&mut submit(&scheduler, &[2], 1));
            assert_eq!(request.phase(), TextRequestPhase::Terminal);
        }
        if consume {
            let mut output = Vec::new();
            let mut callback = |piece: &TokenPiece<'_>| {
                output.extend_from_slice(piece);
                true
            };
            let result = request.wait(Some(&mut callback)).expect("result");
            assert!(
                result.tokens == expected_tokens(1, 1) && !output.is_empty() && !result.cancelled
            );
        }
    }
}

// Layer-split prompt passes (#1039).

fn profile(pass_tokens: usize, max_layer_groups: usize, width: usize) -> TextSchedulingProfile {
    TextSchedulingProfile { pass_tokens, max_layer_groups, max_yield_decode_width: width }
}

/// The decoder advances inside each of `prompt`'s yields.
fn advances_per_yield(events: &[Event], prompt: Token) -> Vec<Vec<Token>> {
    let mut rounds = Vec::new();
    for (index, event) in events.iter().enumerate() {
        if event.kind != EventKind::Yield || event.label != prompt {
            continue;
        }
        rounds.push(
            events[index + 1..]
                .iter()
                .take_while(|e| e.kind != EventKind::Resume)
                .filter(|e| e.kind == EventKind::Advance)
                .map(|e| e.label)
                .collect::<Vec<_>>(),
        );
    }
    rounds
}

/// Every runner declares a scheduling profile; an empty or incomplete one is
/// refused at start-up.
#[test]
fn runner_without_profile_is_rejected() {
    let refused = |scheduling: TextSchedulingProfile| {
        let control =
            FakeControl::new(Config { scheduling: Some(scheduling), ..Config::default() });
        try_make_scheduler(&control, 2, 0, TextSchedulerPolicy::default())
            .err()
            .filter(|e| e.kind() == ErrorKind::InvalidArgument)
            .map(|e| e.message().to_owned())
    };
    let message = refused(TextSchedulingProfile::default());
    assert!(
        message.is_some_and(|m| m.contains("scheduling profile")),
        "a runner without a scheduling profile is rejected"
    );
    for incomplete in [profile(4, 0, 1), profile(4, 1, 0)] {
        assert!(
            refused(incomplete).is_some(),
            "an incomplete scheduling profile is rejected: {incomplete:?}"
        );
    }
}

#[test]
fn layered_prefill_decodes_between_groups() {
    let control = FakeControl::with_gate(
        Config { scheduling: Some(profile(4, 3, 1)), ..Config::default() },
        |g| g.block_advance_label = Some(1),
    );
    let scheduler = chunked(&control, 2, 1);
    let mut request_a = submit(&scheduler, &[1], 30);
    control.wait_for_advance(1);
    let mut request_b = submit(&scheduler, &[2, 20, 21, 22, 23, 24, 25], 2);
    control.release_advance();
    let result_a = wait(&mut request_a);
    let result_b = wait(&mut request_b);
    assert!(
        result_a.tokens == expected_tokens(1, 30) && result_b.tokens == expected_tokens(2, 2),
        "layered prefill preserves both trajectories"
    );
    let events = control.events();
    let passes: Vec<_> =
        events.iter().filter(|e| e.kind == EventKind::Prefill && e.label == 2).collect();
    assert!(passes.iter().all(|e| e.count <= 4), "a profiled pass keeps the profile's width");
    assert_eq!(passes.len(), 2, "a profiled prompt takes full-width passes");
    // Uncalibrated, each pass is split into the most groups: two yields,
    // each advancing the decoder once.
    let rounds = advances_per_yield(&events, 2);
    assert_eq!(rounds.len(), 4, "each pass yields between its layer groups");
    for round in &rounds {
        assert_eq!(round, &[1], "each yield runs one decode round for the other request");
    }
    assert!(
        result_b.max_prefill_layer_groups == 3
            && result_b.prefill_yield_rounds == 4
            && result_b.active_decode_prefill_chunks == 2
            && result_b.max_prefill_chunk_tokens == 4,
        "layered prefill metrics describe the split passes"
    );
    assert!(
        result_a.max_prefill_layer_groups == 1 && result_a.prefill_yield_rounds == 0,
        "a lone prompt runs unsplit"
    );
}

#[test]
fn one_pass_prompt_prefills_before_longer_peer() {
    let control = FakeControl::with_gate(
        Config { scheduling: Some(profile(4, 3, 1)), ..Config::default() },
        |g| g.block_advance_label = Some(1),
    );
    let scheduler = chunked(&control, 3, 2);
    let mut decoder = submit(&scheduler, &[1], 30);
    control.wait_for_advance(1);
    // Both arrive while the decoder runs: the long prompt first, then one
    // that a single pass finishes.
    let mut long_prompt = submit(&scheduler, &[2, 20, 21, 22, 23, 24, 25, 26, 27], 2);
    let mut short_prompt = submit(&scheduler, &[3, 30, 31], 2);
    control.release_advance();
    assert!(
        wait(&mut decoder).tokens == expected_tokens(1, 30)
            && wait(&mut long_prompt).tokens == expected_tokens(2, 2)
            && wait(&mut short_prompt).tokens == expected_tokens(3, 2),
        "reordered prompts keep their trajectories"
    );
    let order: Vec<Token> = control
        .events()
        .iter()
        .filter(|e| e.kind == EventKind::Prefill && e.label != 1)
        .map(|e| e.label)
        .collect();
    assert_eq!(
        order.first(),
        Some(&3),
        "beside a decoder, a prompt one pass finishes goes before a longer peer"
    );
}

#[test]
fn layered_prefill_time_excludes_yield_rounds() {
    let control = FakeControl::with_gate(
        Config {
            scheduling: Some(profile(4, 3, 1)),
            yield_advance_delay: Duration::from_millis(25),
            ..Config::default()
        },
        |g| g.block_advance_label = Some(1),
    );
    let scheduler = chunked(&control, 2, 1);
    let mut request_a = submit(&scheduler, &[1], 30);
    control.wait_for_advance(1);
    let mut request_b = submit(&scheduler, &[2, 20, 21, 22, 23, 24, 25], 2);
    control.release_advance();
    wait(&mut request_a);
    let result_b = wait(&mut request_b);
    // Four rounds of at least 25 ms ran inside the prompt's passes; the fake
    // passes themselves take microseconds.
    assert!(
        result_b.prefill_yield_rounds == 4 && result_b.prefill_ms < 50.0,
        "a prompt's prefill time excludes the decode rounds between groups: {} rounds, {} ms",
        result_b.prefill_yield_rounds,
        result_b.prefill_ms
    );
}

#[test]
fn layered_prefill_alone_runs_unsplit() {
    // With one session nobody can join: one pass. With a spare session,
    // passes of the profile's width, so an arrival waits for one. Neither
    // yields.
    for capacity in [1, 2] {
        let control =
            FakeControl::new(Config { scheduling: Some(profile(4, 3, 1)), ..Config::default() });
        let scheduler = chunked(&control, capacity, 2);
        let result = wait(&mut submit(&scheduler, &[2, 20, 21, 22, 23, 24, 25], 2));
        assert!(
            result.tokens == expected_tokens(2, 2)
                && result.prefill_chunks == capacity
                && result.max_prefill_layer_groups == 1,
            "a lone prompt keeps unsplit passes (capacity {capacity}): {} chunks",
            result.prefill_chunks
        );
        assert!(
            control.events().iter().all(|e| e.kind != EventKind::Yield),
            "a lone prompt never yields"
        );
    }
}

#[test]
fn decoder_finishes_inside_yield() {
    let control = FakeControl::with_gate(
        Config { scheduling: Some(profile(8, 4, 1)), ..Config::default() },
        |g| g.block_advance_label = Some(1),
    );
    let scheduler = chunked(&control, 2, 2);
    let mut request_a = submit(&scheduler, &[1], 2);
    control.wait_for_advance(1);
    let mut request_b = submit(&scheduler, &[2, 20, 21, 22, 23, 24, 25], 2);
    control.release_advance();
    let result_a = wait(&mut request_a);
    let result_b = wait(&mut request_b);
    assert!(
        result_a.tokens == expected_tokens(1, 2) && result_b.tokens == expected_tokens(2, 2),
        "a decoder may complete inside a yield"
    );
    // A needs one more token after its gated first one, so the first yield
    // finishes it and the later yields find no decoder.
    let rounds = advances_per_yield(&control.events(), 2);
    assert!(
        rounds.len() == 3 && rounds[0] == [1] && rounds[1].is_empty() && rounds[2].is_empty(),
        "yields after the last decoder finished decode nothing: {rounds:?}"
    );
    assert_eq!(result_b.prefill_yield_rounds, 1, "only rounds that decoded are counted");
}

#[test]
fn layered_prefill_batches_decoders_per_round() {
    for width in [1, 2] {
        let control = FakeControl::with_gate(
            Config {
                scheduling: Some(profile(8, 3, width)),
                supports_batched_advance: true,
                ..Config::default()
            },
            |g| g.block_advance_label = Some(1),
        );
        let scheduler = chunked(&control, 4, 2);
        let mut request_a = submit(&scheduler, &[1], 30);
        control.wait_for_advance(1);
        let mut request_b = submit(&scheduler, &[2], 30);
        let mut request_d = submit(&scheduler, &[4], 30);
        let mut request_c = submit(&scheduler, &[3, 30, 31, 32, 33, 34, 35], 2);
        control.release_advance();
        assert!(
            wait(&mut request_a).tokens == expected_tokens(1, 30)
                && wait(&mut request_b).tokens == expected_tokens(2, 30)
                && wait(&mut request_d).tokens == expected_tokens(4, 30)
                && wait(&mut request_c).tokens == expected_tokens(3, 2),
            "batched yield rounds preserve every trajectory"
        );
        let rounds = advances_per_yield(&control.events(), 3);
        assert_eq!(rounds.len(), 2, "the prompt's pass yields twice");
        // Three decoders, at most `width` per step: every round still steps
        // each of them once, as between ordinary prefill chunks.
        for mut round in rounds {
            round.sort_unstable();
            assert_eq!(round, [1, 2, 4], "a yield round decodes every decoder once");
        }
    }
}

/// A runner that cannot resume a prompt mid-way prefills it whole beside a
/// decoder, unsplit, whatever its profile allows.
#[test]
fn whole_prompt_runner_ignores_layer_groups() {
    let control = FakeControl::with_gate(
        Config {
            incremental_prefill: false,
            scheduling: Some(profile(4, 3, 1)),
            ..Config::default()
        },
        |g| g.block_advance_label = Some(1),
    );
    let scheduler = chunked(&control, 2, 1);
    let mut request_a = submit(&scheduler, &[1], 30);
    control.wait_for_advance(1);
    let mut request_b = submit(&scheduler, &[2, 20, 21, 22, 23, 24, 25], 2);
    control.release_advance();
    let result_a = wait(&mut request_a);
    let result_b = wait(&mut request_b);
    assert!(
        result_a.tokens == expected_tokens(1, 30) && result_b.tokens == expected_tokens(2, 2),
        "whole-prompt prefill preserves both trajectories"
    );
    assert!(
        advances_per_yield(&control.events(), 2).is_empty()
            && result_b.prefill_chunks == 1
            && result_b.max_prefill_chunk_tokens == 7
            && result_b.max_prefill_layer_groups == 1,
        "a whole-prompt runner prefills in one unsplit pass"
    );
}

#[test]
fn prompt_cancelled_inside_yield() {
    let control = FakeControl::with_gate(
        Config { scheduling: Some(profile(4, 3, 1)), ..Config::default() },
        |g| {
            g.block_advance_label = Some(1);
            g.block_yield_label = Some(2);
        },
    );
    let scheduler = chunked(&control, 2, 2);
    let mut decoder = submit(&scheduler, &[1], 30);
    control.wait_for_advance(1);
    let mut prompt = submit(&scheduler, &[2, 20, 21, 22, 23, 24, 25], 2);
    control.release_advance();
    // The scheduler thread holds before the first yield's round.
    control.wait_for_yield();
    prompt.cancel();
    control.release_yield();
    let result = wait(&mut prompt);
    assert!(result.cancelled, "a prompt cancelled between its layer groups ends");
    assert_eq!(
        wait(&mut decoder).tokens,
        expected_tokens(1, 30),
        "the decoder keeps its trajectory after the cancellation"
    );
    let events = control.events();
    assert!(
        event_index(&events, EventKind::Prefill, 2, 1) == events.len()
            && event_index(&events, EventKind::Advance, 2, 0) == events.len(),
        "the cancelled prompt takes no further pass and never decodes"
    );
}

#[test]
fn finished_capture_rejoins_yields() {
    let entered = Arc::new(Semaphore::default());
    let release = Arc::new(Semaphore::default());
    let finished = Arc::new(Semaphore::default());
    let captures = Arc::new(AtomicUsize::new(0));
    // The second capture (B's prompt) is held until the test releases it.
    let callback = {
        let (entered, release, finished, captures) =
            (entered.clone(), release.clone(), finished.clone(), captures.clone());
        Arc::new(move || {
            if captures.fetch_add(1, Ordering::SeqCst) == 1 {
                entered.release();
                release.acquire();
                finished.release();
            }
        }) as Arc<dyn Fn() + Send + Sync>
    };
    let control = FakeControl::with_gate(
        Config {
            max_context: 4096,
            preview_first_token: true,
            scheduling: Some(profile(8, 3, 1)),
            snapshot_callback: Some(callback),
            ..Config::default()
        },
        |g| {
            g.block_advance_label = Some(1);
            g.block_prefill_label = Some(3);
        },
    );
    let scheduler = chunked(&control, 3, 2);
    let mut a = submit(&scheduler, &[1, 10], 30);
    control.wait_for_advance(1);
    let mut b = submit(&scheduler, &[2, 20], 30);
    let mut c = submit(&scheduler, &[3, 30, 31, 32, 33, 34, 35], 2);
    control.release_advance();
    // B is capturing; C's pass starts and holds before its first yield.
    assert!(entered.try_acquire_for(TEST_TIMEOUT), "B's capture starts");
    control.wait_for_prefill(3);
    release.release();
    assert!(finished.try_acquire_for(TEST_TIMEOUT), "B's capture finishes");
    std::thread::sleep(Duration::from_millis(50));
    control.release_prefill();
    assert!(
        wait(&mut a).tokens == expected_tokens(1, 30)
            && wait(&mut b).tokens == expected_tokens(2, 30)
            && wait(&mut c).tokens == expected_tokens(3, 2),
        "a capture finishing mid-pass keeps every trajectory"
    );
    // B left capture before the first yield, so every round steps A and B.
    let rounds = advances_per_yield(&control.events(), 3);
    assert_eq!(rounds.len(), 2, "C's pass yields twice");
    for mut round in rounds {
        round.sort_unstable();
        assert_eq!(round, [1, 2], "a decoder whose capture finished mid-pass rejoins the yields");
    }
}

/// Under a GPU grant, a runner whose profile splits passes keeps its pass
/// and pauses between layer groups instead of taking bounded chunks: the
/// same passes as without the grant, so the same outputs. A single-group
/// profile, which has no pause point inside a pass, still gets chunks of
/// one prompt unit.
#[test]
fn gpu_share_pauses_between_layer_groups() {
    for profiled in [true, false] {
        let control = FakeControl::new(Config {
            scheduling: profiled.then(|| profile(8, 3, 1)),
            ..Config::default()
        });
        let share = Arc::new(GpuShare::default());
        share.grant(0.5, Duration::from_secs(60));
        let scheduler = make_scheduler(
            &control,
            2,
            2,
            TextSchedulerPolicy {
                gpu_share: Some(share.clone()),
                ..TextSchedulerPolicy::default()
            },
        );
        let result = wait(&mut submit(&scheduler, &[2, 20, 21, 22, 23, 24, 25], 2));
        assert_eq!(result.tokens, expected_tokens(2, 2));
        let events = control.events();
        let passes: Vec<usize> =
            events.iter().filter(|e| e.kind == EventKind::Prefill).map(|e| e.count).collect();
        let yields = events.iter().filter(|e| e.kind == EventKind::Yield).count();
        if profiled {
            // Uncalibrated: ceil(3 * 7 / 8) = 3 groups for the whole prompt
            // in one pass.
            assert!(
                passes == [7] && yields == 2,
                "a profiled prompt keeps its pass under a grant: {passes:?}, {yields} yields"
            );
            assert!(
                result.prefill_yield_rounds == 0 && result.max_prefill_layer_groups == 1,
                "pauses for the share are no decode rounds"
            );
        } else {
            assert!(
                passes == [2, 2, 2, 1] && yields == 0,
                "an unsplit profile's prompt takes bounded chunks under a grant: {passes:?}"
            );
        }
        assert!(share.yielded() > Duration::ZERO, "the server paused for the grant");
    }
}

/// A client cancels a stream, then replays its answer as text in the next
/// prompt (Gufo #1154, #1213). The replay must continue the cancelled
/// frontier even when it arrives while that stream is still decoding:
/// otherwise the same request samples from a different tokenization once the
/// frontier is free (`TestRetryDuringCancelledStreamAlignsToItsFrontier`).
#[test]
fn retry_during_cancelled_stream_aligns_to_its_frontier() {
    for capacity in [1, 2] {
        let control = FakeControl::with_gate(
            Config { snapshots: true, incremental_text_is_exact: true, ..Config::default() },
            |g| g.block_advance_label = Some(1),
        );
        let scheduler = scheduler(&control, capacity);
        let disconnected = Arc::new(AtomicBool::new(false));
        let check = disconnected.clone();
        let mut stream = scheduler
            .submit(
                vec![1, 10],
                8,
                &SamplingConfig::default(),
                Some(Arc::new(move || check.load(Ordering::SeqCst))),
                true,
                RequestMetadata::default(),
            )
            .expect("submit");
        // The stream is decoding its first token, 100, when its client
        // disconnects and sends the retry.
        control.wait_for_advance(1);
        disconnected.store(true, Ordering::SeqCst);
        // Pieces "10" and "0" replay the text of the sampled token 100.
        let mut retry = submit(&scheduler, &[1, 10, 10, 0, 7], 1);
        control.release_advance();
        let cancelled = wait(&mut stream);
        let resumed = wait(&mut retry);
        assert!(
            cancelled.cancelled && cancelled.tokens == expected_tokens(1, 1),
            "the stream is cancelled after its first token"
        );
        assert!(
            resumed.prompt_tokens == 4 && resumed.cached_prompt_tokens == 3,
            "a retry submitted during the cancelled stream continues its frontier at capacity \
             {capacity} (prompt {}, cached {})",
            resumed.prompt_tokens,
            resumed.cached_prompt_tokens
        );
    }
}

/// One test at a time shares session state: the promise cap is the
/// process's.
fn shared_state_serial() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn labeled_prompt(label: Token, tokens: usize) -> Vec<Token> {
    let mut prompt = vec![7; tokens];
    prompt[0] = label;
    prompt
}

/// Shared session state (Gufo #715): four sessions share what two hold at
/// full context. Requests past it wait in arrival order, and run as earlier
/// ones end and their state is reclaimed (`TestSharedStateWaitsInOrder`).
#[test]
fn shared_state_waits_in_order() {
    let _serial = shared_state_serial();
    const PAGE: usize = gufo_mem::PAGE_BYTES;
    let control = FakeControl::with_gate(
        Config {
            // 16 pages at full context.
            max_context: 16384,
            shared_full_sessions: Some(2),
            ..Config::default()
        },
        |g| g.block_prefill_label = Some(1),
    );
    let scheduler = scheduler(&control, 4);
    let shared = scheduler.shared_state_snapshot().expect("shared state");
    assert!(
        shared.shared_bytes == 32 * PAGE && shared.max_prompt_tokens == 16383,
        "four sessions share two full contexts of state"
    );

    // Hold the scheduler in a small prefill while the others queue.
    let mut hold = submit(&scheduler, &[1, 2], 1);
    control.wait_for_prefill(1);
    // 13 pages each: two fit beside the held request, the third waits, and
    // a small request behind it waits too: none passes the oldest waiter.
    let mut a = submit(&scheduler, &labeled_prompt(10, 13000), 1);
    let mut b = submit(&scheduler, &labeled_prompt(11, 13000), 1);
    let mut c = submit(&scheduler, &labeled_prompt(12, 13000), 1);
    let mut d = submit(&scheduler, &labeled_prompt(13, 100), 1);
    control.release_prefill();
    for request in [&mut hold, &mut a, &mut b, &mut c, &mut d] {
        let result = wait(request);
        assert!(
            !result.cancelled && result.tokens.len() == 1,
            "every request runs once state frees"
        );
    }
    let events = control.events();
    let prefill = |label| event_index(&events, EventKind::Prefill, label, 0);
    let advance = |label| event_index(&events, EventKind::Advance, label, 0);
    assert!(
        prefill(12) > advance(10).min(advance(11)),
        "the third long prompt waits until an earlier one ends"
    );
    // Admitted together, the short one then prefills first.
    assert!(
        prefill(13) > advance(10).min(advance(11)),
        "a short prompt does not pass the waiting long one"
    );
    let after = scheduler.shared_state_snapshot().expect("shared state");
    assert!(after.waits >= 2 && after.preemptions == 0, "waits are counted");
    drop(scheduler);
    control.accounts.lock().expect("accounts").clear();
    let ledger = gufo_mem::StateLedger::process();
    assert!(
        ledger.charged_bytes() == 0 && ledger.promise_cap() == 0,
        "sessions return their charges and the cap ends with the pool"
    );
}

/// A conversation whose live frontier already holds over half of the shared
/// state admits its next turn without waiting for state, as concurrent
/// continuations do after a held request, and an uncached request on the
/// same prefix reclaims the unused frontier (Gufo #1673, #1716,
/// `TestSharedStateContinuesOverHalfCapFrontier`).
#[test]
fn shared_state_continues_over_half_cap_frontier() {
    let _serial = shared_state_serial();
    const PAGE: usize = gufo_mem::PAGE_BYTES;
    let control = FakeControl::new(Config {
        // 16 pages at full context.
        max_context: 16384,
        shared_full_sessions: Some(1),
        snapshots: true,
        ..Config::default()
    });
    let scheduler = scheduler(&control, 3);
    let shared = scheduler.shared_state_snapshot().expect("shared state");
    assert_eq!(shared.shared_bytes, 16 * PAGE, "three sessions share one 16-page full context");

    let prompt1 = labeled_prompt(40, 10000);
    let r1 = wait(&mut submit(&scheduler, &prompt1, 1));
    assert!(
        !r1.cancelled && r1.tokens.len() == 1,
        "turn 1 completes at 10,001 tokens (over half of the 16-page cap)"
    );
    let mut prompt2 = prompt1.clone();
    prompt2.push(r1.tokens[0]);
    prompt2.extend(500..700);
    let r2 = wait(&mut submit(&scheduler, &prompt2, 1));
    assert!(
        !r2.cancelled && r2.tokens.len() == 1 && r2.cached_prompt_tokens == prompt1.len() + 1,
        "turn 2 continues turn 1's live frontier without deadlocking"
    );
    let mid = scheduler.shared_state_snapshot().expect("shared state");
    assert_eq!(mid.waits, 0, "continuing an over-half-cap idle frontier needs no state wait");

    // Two concurrent continuations behind a held request: the first takes
    // the frontier once the holder finishes, and the second waits, then
    // runs.
    control.gate().block_prefill_label = Some(41);
    let mut hold = submit(&scheduler, &labeled_prompt(41, 6000), 1);
    control.wait_for_prefill(41);
    let mut prompt3 = prompt2.clone();
    prompt3.push(r2.tokens[0]);
    prompt3.extend(800..1000);
    let mut w1 = submit(&scheduler, &prompt3, 1);
    let mut w2 = submit(&scheduler, &prompt3, 1);
    control.release_prefill();
    let (rh, rw1, rw2) = (wait(&mut hold), wait(&mut w1), wait(&mut w2));
    assert!(
        !rh.cancelled
            && !rw1.cancelled
            && !rw2.cancelled
            && rw1.tokens.len() == 1
            && rw2.tokens.len() == 1,
        "queued over-half-cap continuations drain without deadlock"
    );

    // Without cache_prompt on the same long prompt, the reclaim drops the
    // unused live frontier instead of protecting it forever.
    let uncached = RequestMetadata { cache_prompt: false, ..RequestMetadata::default() };
    let r3 = wait(
        &mut scheduler
            .submit(prompt3, 1, &SamplingConfig::with_temperature(0.0), None, false, uncached)
            .expect("submit"),
    );
    assert!(
        !r3.cancelled && r3.tokens.len() == 1 && r3.cached_prompt_tokens == 0,
        "cache_prompt false reclaims an over-half-cap frontier"
    );

    drop(scheduler);
    control.accounts.lock().expect("accounts").clear();
    let ledger = gufo_mem::StateLedger::process();
    assert!(
        ledger.charged_bytes() == 0 && ledger.promise_cap() == 0,
        "the ledger returns to zero after the over-half-cap continuations"
    );
}

/// `std::mt19937`, so the property test draws Gufo's sequence.
struct Mt19937 {
    state: [u32; 624],
    index: usize,
}

impl Mt19937 {
    fn new(seed: u32) -> Self {
        let mut state = [0u32; 624];
        state[0] = seed;
        for i in 1..624 {
            let previous = state[i - 1];
            state[i] =
                1_812_433_253u32.wrapping_mul(previous ^ (previous >> 30)).wrapping_add(i as u32);
        }
        Self { state, index: 624 }
    }

    fn next(&mut self) -> u32 {
        if self.index == 624 {
            for i in 0..624 {
                let y = (self.state[i] & 0x8000_0000) | (self.state[(i + 1) % 624] & 0x7fff_ffff);
                let mut value = self.state[(i + 397) % 624] ^ (y >> 1);
                if y & 1 != 0 {
                    value ^= 0x9908_b0df;
                }
                self.state[i] = value;
            }
            self.index = 0;
        }
        let mut y = self.state[self.index];
        self.index += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c_5680;
        y ^= (y << 15) & 0xefc6_0000;
        y ^ (y >> 18)
    }

    /// A draw below `bound` (`rng() % bound`).
    fn below(&mut self, bound: usize) -> usize {
        self.next() as usize % bound
    }
}

/// A 1,000-step randomized property check across four sessions sharing 1.5
/// full contexts (16 pages beside 8 fixed each, 16,384-token sessions): it
/// mixes over-half-cap multi-turn continuations, branches, cold prompts,
/// uncached requests and cancellations, and the charged state never exceeds
/// the cap nor deadlocks (Gufo #1673, #1716,
/// `TestSharedStateRandomizedProperty`).
#[test]
fn shared_state_randomized_property() {
    let _serial = shared_state_serial();
    // The generator is std::mt19937: its 10,000th draw from the default
    // seed is the standard's check value.
    let mut check = Mt19937::new(5489);
    assert_eq!((0..10_000).map(|_| check.next()).last(), Some(4_123_659_995));
    const PAGE: usize = gufo_mem::PAGE_BYTES;
    let control = FakeControl::new(Config {
        max_context: 16384,
        shared_fixed_bytes: 8 * PAGE,
        // 2 * (16 + 8) - 4 * 8 = 16 pages.
        shared_full_sessions: Some(2),
        snapshots: true,
        ..Config::default()
    });
    let scheduler = scheduler(&control, 4);
    let ledger = gufo_mem::StateLedger::process();
    let cap = ledger.promise_cap();
    assert!(
        scheduler.shared_state_snapshot().is_some() && cap == 16 * PAGE,
        "the property test's cap is 16 pages"
    );

    let mut rng = Mt19937::new(1673);
    let mut histories: Vec<Vec<Token>> = Vec::new();
    let mut inflight: std::collections::VecDeque<(SchedulerRequest, Vec<Token>)> =
        std::collections::VecDeque::new();
    let drain = |keep_max: usize,
                 inflight: &mut std::collections::VecDeque<(SchedulerRequest, Vec<Token>)>,
                 histories: &mut Vec<Vec<Token>>,
                 rng: &mut Mt19937| {
        while inflight.len() > keep_max {
            assert!(ledger.charged_bytes() <= cap, "charged bytes stay within the cap");
            let (mut handle, prompt) = inflight.pop_front().expect("in flight");
            let result = handle.wait(None).expect("wait");
            assert!(ledger.charged_bytes() <= cap, "charged bytes stay within the cap");
            if !result.cancelled && !result.tokens.is_empty() {
                let mut next = prompt;
                next.extend_from_slice(&result.tokens);
                if next.len() + 512 < 15500 {
                    if histories.len() < 6 {
                        histories.push(next);
                    } else {
                        let at = rng.below(histories.len());
                        histories[at] = next;
                    }
                }
            }
        }
    };

    for step in 0..1000usize {
        assert!(ledger.charged_bytes() <= cap, "charged bytes stay within the cap");
        let mode = rng.below(10);
        let mut metadata = RequestMetadata::default();
        let mut prompt;
        if !histories.is_empty() && mode < 6 {
            // Continue or branch a conversation, often over half the cap.
            prompt = histories[rng.below(histories.len())].clone();
            if mode == 5 && prompt.len() > 2048 {
                prompt.truncate(prompt.len() - 500);
            }
            let extra = 64 + rng.below(400);
            for i in 0..extra {
                if prompt.len() >= 15800 {
                    break;
                }
                prompt.push((2000 + step * 3 + i) as Token);
            }
            metadata.cache_prompt = mode != 4;
        } else {
            // A cold prompt, half of them over half the cap (9 to 12 pages).
            let length = if mode >= 8 { 9200 + rng.below(3000) } else { 512 + rng.below(4000) };
            prompt = labeled_prompt((100 + step % 500) as Token, length);
            metadata.cache_prompt = mode != 7;
        }
        let max_tokens = 1 + rng.below(4);
        let handle = scheduler
            .submit(
                prompt.clone(),
                max_tokens,
                &SamplingConfig::with_temperature(0.0),
                None,
                false,
                metadata,
            )
            .expect("submit");
        if rng.below(7) == 0 {
            handle.cancel();
        }
        inflight.push_back((handle, prompt));
        if rng.below(5) == 0 && !inflight.is_empty() {
            let at = rng.below(inflight.len());
            inflight[at].0.cancel();
        }
        let keep = 3 + rng.below(4);
        drain(keep, &mut inflight, &mut histories, &mut rng);
    }
    drain(0, &mut inflight, &mut histories, &mut rng);

    drop(scheduler);
    control.accounts.lock().expect("accounts").clear();
    assert!(
        ledger.charged_bytes() == 0 && ledger.promise_cap() == 0,
        "the 1,000-step property test leaves no charged bytes"
    );
}

/// Two nine-page claims fit in 28 pages, but only one can grow to 16. A
/// one-page arrival fits the spare memory while the other decoder is
/// paused; it still waits for a free session
/// (`TestPausedDecoderRetainsSession`, Gufo #1974).
#[test]
fn paused_decoder_retains_session() {
    let _serial = shared_state_serial();
    let control = FakeControl::with_gate(
        Config { max_context: 28 * 1024, shared_full_sessions: Some(1), ..Config::default() },
        |g| g.block_prefill_label = Some(40),
    );
    let scheduler = scheduler(&control, 2);
    let mut first = submit(&scheduler, &labeled_prompt(40, 1000), 15000);
    control.wait_for_prefill(40);
    let mut second = submit(&scheduler, &labeled_prompt(41, 1000), 15000);
    let mut small = submit(&scheduler, &labeled_prompt(42, 8), 8);
    control.release_prefill();

    assert_eq!(wait(&mut small).tokens.len(), 8, "the queued request runs once a session is free");
    for request in [&mut first, &mut second] {
        assert_eq!(wait(request).tokens.len(), 15000, "both decoders finish despite pressure");
    }
    let after = scheduler.shared_state_snapshot().expect("shared state");
    assert!(
        after.pauses > 0 && after.preemptions == 0,
        "the paused decoder resumes without preemption"
    );
}

/// Two requests that each decode to the end of the context need more than
/// the shared state: one pauses until the other cannot grow either, then
/// the most recently admitted is stopped with memory_pressure and the older
/// one finishes (`TestSharedStatePausesThenPreempts`).
#[test]
fn shared_state_pauses_then_preempts() {
    let _serial = shared_state_serial();
    let preemptions = || -> u64 {
        gufo_serve::metrics::sample("gufo_request_preemptions_total")
            .expect("sample")
            .parse()
            .expect("count")
    };
    let before = preemptions();
    const PAGE: usize = gufo_mem::PAGE_BYTES;
    let control = FakeControl::with_gate(
        Config {
            // 32 pages at full context.
            max_context: 32768,
            shared_fixed_bytes: 8 * PAGE,
            shared_full_sessions: Some(2),
            ..Config::default()
        },
        |g| g.block_prefill_label = Some(1),
    );
    let scheduler = scheduler(&control, 4);
    let shared = scheduler.shared_state_snapshot().expect("shared state");
    // Two sessions of 40 pages, less four sessions' fixed 8.
    assert_eq!(
        shared.shared_bytes,
        48 * PAGE,
        "fixed state of every session comes out of the shared state"
    );
    let mut hold = submit(&scheduler, &[1, 2], 1);
    control.wait_for_prefill(1);
    let mut older = submit(&scheduler, &labeled_prompt(20, 1000), 0);
    let mut younger = submit(&scheduler, &labeled_prompt(21, 1000), 0);
    control.release_prefill();
    let _ = wait(&mut hold);
    let first = wait(&mut older);
    assert!(
        !first.cancelled && first.tokens.len() == 32768 - 1000,
        "the older request decodes to the end of the context"
    );
    let preempted = younger.wait(None).err().and_then(|error| error.generation_code());
    assert!(
        preempted.is_some_and(|code| code == GenerationErrorCode::MemoryPressure
            && code.http_status() == 503
            && code.retryable()),
        "the younger request stops retryably with memory_pressure"
    );
    let after = scheduler.shared_state_snapshot().expect("shared state");
    assert!(
        after.pauses >= 2 && after.preemptions == 1,
        "both requests paused before one was stopped"
    );
    assert_eq!(
        preemptions() - before,
        1,
        "only the stopped request increments the process preemption counter"
    );
    drop(scheduler);
    assert_eq!(
        preemptions() - before,
        1,
        "stopping the scheduler preserves the process preemption counter"
    );
    control.accounts.lock().expect("accounts").clear();
    assert_eq!(gufo_mem::StateLedger::process().charged_bytes(), 0);
}

/// Two sessions with fixed state share one full context's demand-mapped
/// state when the capacity holds both fixed reservations and one full
/// context, and are refused below that without leaving a cap behind (Gufo
/// #2057, #2114, `TestSharedStateTwoSessionsWithFixedState`).
#[test]
fn shared_state_two_sessions_with_fixed_state() {
    let _serial = shared_state_serial();
    const PAGE: usize = gufo_mem::PAGE_BYTES;
    let config = |capacity_pages: usize| Config {
        // 16 pages demand-mapped, 18 per session.
        max_context: 16384,
        shared_fixed_bytes: 2 * PAGE,
        shared_full_sessions: Some(1),
        shared_capacity_bytes: Some(capacity_pages * PAGE),
        ..Config::default()
    };
    {
        // 19 pages leave 15 after 2 * 2 fixed: a page short of a full
        // context.
        let control = FakeControl::new(config(19));
        let runner = Arc::new(FakeRunner::new(control.clone()));
        assert!(
            TextRunnerPool::new(runner, 2, None).is_err(),
            "two sessions short of their fixed state and one full context are refused"
        );
        let ledger = gufo_mem::StateLedger::process();
        assert!(
            ledger.promise_cap() == 0 && ledger.charged_bytes() == 0,
            "a refused load leaves the process state ledger untouched"
        );
    }
    // 30 pages sit between 18 + 2 = 20 and 2 * 18 = 36: the sessions share
    // one 16-page context rather than all 26 free pages.
    let control = FakeControl::with_gate(config(30), |g| g.block_prefill_label = Some(1));
    let scheduler = scheduler(&control, 2);
    let shared = scheduler.shared_state_snapshot().expect("shared state");
    assert!(
        shared.shared_bytes == 16 * PAGE && shared.max_prompt_tokens == 16383,
        "two sessions with fixed state share one full context"
    );
    let mut hold = submit(&scheduler, &[1, 2], 1);
    control.wait_for_prefill(1);
    // Two 10-page prompts do not fit the 16-page shared state at once.
    let mut first = submit(&scheduler, &labeled_prompt(50, 10000), 1);
    let mut second = submit(&scheduler, &labeled_prompt(51, 10000), 1);
    control.release_prefill();
    for request in [&mut hold, &mut first, &mut second] {
        let result = wait(request);
        assert!(!result.cancelled && result.tokens.len() == 1, "every request completes");
    }
    let events = control.events();
    assert!(
        event_index(&events, EventKind::Prefill, 51, 0)
            > event_index(&events, EventKind::Advance, 50, 0),
        "the second over-half-cap prompt waits until the first finishes"
    );
    let after = scheduler.shared_state_snapshot().expect("shared state");
    assert!(after.waits >= 1 && after.preemptions == 0, "contention waits without preemption");
    drop(scheduler);
    control.accounts.lock().expect("accounts").clear();
    let ledger = gufo_mem::StateLedger::process();
    assert!(
        ledger.charged_bytes() == 0 && ledger.promise_cap() == 0,
        "the test leaves the process state ledger clean"
    );
}

/// Text a runner holds back until a later token shows what it is (Inkling's
/// call headers) ends the reply when generation stops first: on a stop
/// token or the token limit, counting a final token that was never
/// advanced, and through the stop-sequence filter (Gufo #1451,
/// `TestHeldTextEndsTheReply`).
#[test]
fn held_text_ends_the_reply() {
    for multi in [false, true] {
        for final_advance in [true, false] {
            let make = |held: &'static str| {
                FakeControl::new(Config {
                    incremental_text_is_exact: true,
                    multi_token_decode: multi,
                    final_token_advance_required: final_advance,
                    output_pieces: vec!["a", "", ""],
                    held_text: held,
                    ..Config::default()
                })
            };
            let run = |control: &Arc<FakeControl>, limit: usize, stops: &[&str]| {
                let scheduler = scheduler(control, 1);
                let (result, streamed) =
                    wait_streamed(&mut submit_with_stops(&scheduler, &[1], limit, stops));
                assert_eq!(streamed, result.text, "held text streams as it ends");
                result
            };
            let case = format!("multi {multi} final advance {final_advance}");

            let stopped = run(&make("HELD"), 8, &[]);
            assert!(
                stopped.finish_reason == FinishReason::Stop
                    && stopped.text == b"aHELD"
                    && stopped.tokens.len() == 3
                    && stopped.piece_ends.last() == Some(&stopped.text.len()),
                "a stop token publishes the held text after the last piece: {case}"
            );

            let capped = run(&make("HELD"), 2, &[]);
            let unadvanced = !multi && !final_advance;
            assert!(
                capped.finish_reason == FinishReason::Length
                    && capped.text == if unadvanced { &b"aHELD*"[..] } else { b"aHELD" },
                "the token limit publishes the held text, counting a final token that was not \
                 advanced: {case}: {:?}",
                String::from_utf8_lossy(&capped.text)
            );

            let matched = run(&make("HELD"), 8, &["EL"]);
            assert!(
                matched.finish_reason == FinishReason::StopSequence
                    && matched.stop_sequence == "EL"
                    && matched.text == b"aH",
                "held text passes the stop-sequence filter: {case}"
            );

            let plain = run(&make(""), 8, &[]);
            assert!(
                plain.finish_reason == FinishReason::Stop && plain.text == b"a",
                "nothing held adds nothing: {case}"
            );
        }
    }
}

/// A batch lane whose completion fails reports its own error and leaves its
/// peer to finish (`TestBatchCompletionFailureIsolation`, failing through
/// the held text).
#[test]
fn batch_completion_failure_isolation() {
    let control = FakeControl::with_gate(
        Config {
            supports_batched_advance: true,
            throw_held_text_label: Some(1),
            ..Config::default()
        },
        |g| g.block_prefill_label = Some(1),
    );
    let scheduler = scheduler(&control, 2);
    let mut failed = submit(&scheduler, &[1], 2);
    control.wait_for_prefill(1);
    let mut healthy = submit(&scheduler, &[2], 4);
    control.release_prefill();
    let error = failed.wait(None).expect_err("the failed lane reports its error");
    assert_eq!(error.message(), "injected held text failure", "a batch reports its own error");
    let result = wait(&mut healthy);
    assert!(
        result.tokens == expected_tokens(2, 4) && result.execution_plan == "batched-w2",
        "a batch peer finishes after another lane's completion error: {:?} {}",
        result.tokens,
        result.execution_plan
    );
}

/// A runner may attach a prompt context to every request (Inkling 2 passes
/// its tool names). A context that declares itself independent of the
/// tokenization, and carries no cache inputs, keeps the replayed answer
/// aligned to its frontier (#1154), as does one that moves its image after
/// the replayed answer (Gufo #1539); any other context keeps the rendered
/// tokens (Gufo #1427, #1610, `TestPromptContextAllowsFrontierAlignment`).
#[test]
fn prompt_context_allows_frontier_alignment() {
    for kind in 0..4 {
        let control = FakeControl::new(Config {
            snapshots: true,
            incremental_text_is_exact: true,
            accepts_prompt_context: true,
            ..Config::default()
        });
        let scheduler = scheduler(&control, 1);
        let first = wait(&mut submit(&scheduler, &[1, 10], 1));
        assert_eq!(first.tokens, expected_tokens(1, 1), "the answer samples 100");
        let context = if kind == 3 {
            FakePromptContext {
                identity: vec![1],
                image: 4,
                prefixes: vec![ContinuationInputPrefix { token_count: 4, identity: Vec::new() }],
                ..FakePromptContext::default()
            }
        } else {
            FakePromptContext {
                independent: kind != 0,
                identity: if kind == 2 { vec![1] } else { Vec::new() },
                ..FakePromptContext::default()
            }
        };
        // Pieces "10" and "0" replay the text of the sampled token 100.
        let replay = wait(
            &mut scheduler
                .submit(
                    vec![1, 10, 10, 0, 7],
                    1,
                    &SamplingConfig::with_temperature(0.0),
                    None,
                    false,
                    RequestMetadata {
                        prompt_context: Some(Arc::new(context)),
                        ..RequestMetadata::default()
                    },
                )
                .expect("submit"),
        );
        let aligned = kind == 1 || kind == 3;
        assert!(
            replay.prompt_tokens == if aligned { 4 } else { 5 }
                && (!aligned || replay.cached_prompt_tokens == 3),
            "context kind {kind} {} the frontier (prompt {}, cached {})",
            if aligned { "continues" } else { "keeps" },
            replay.prompt_tokens,
            replay.cached_prompt_tokens
        );
    }
}
