//! The process-wide `/metrics` counters.
//! The binary is its own process and its tests run one at a time, so the
//! counters change only by the work of the running test.

mod common;
mod fake_cache;
mod http_fixture;
mod scheduler_fixture;

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use gufo_core::json;
use gufo_serve::backend::GenerationResult;
use gufo_serve::http::HttpServerOptions;
use gufo_serve::metrics::{self, MetricsSnapshot, record_server_metrics};
use gufo_serve::scheduler::{SchedulerRequest, TextRequestPhase};

use common::Semaphore;
use http_fixture::{RunningServer, expect_status};
use scheduler_fixture::*;

static SERIAL: Mutex<()> = Mutex::new(());

fn serial() -> MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(|e| e.into_inner())
}

fn expect_gauges_balanced(before: &MetricsSnapshot) {
    let after = metrics::snapshot();
    assert!(
        after.requests_processing == before.requests_processing
            && after.requests_deferred == before.requests_deferred,
        "success, failure, cancellation and shutdown paths balance the gauges: {after:?}"
    );
}

#[test]
fn fallback_backend_metrics() {
    let _serial = serial();
    let server = RunningServer::new(HttpServerOptions::default());
    for (path, body) in [
        ("/v1/chat/completions", r#"{"messages":[{"role":"user","content":"hi"}]}"#),
        ("/v1/completions", r#"{"prompt":"hi"}"#),
        ("/v1/responses", r#"{"input":"hi"}"#),
    ] {
        for stream in [false, true] {
            let before = metrics::snapshot();
            let mut request = json::parse_str(body).expect("body");
            request.set("model", "test");
            request.set("stream", stream);
            expect_status(&server.post(path, &request.dump().expect("dump")), 200);
            let response = server.send("GET /metrics HTTP/1.1\r\n\r\n", false);
            expect_status(&response, 200);
            // The backend reports 10 prompt tokens, of which 8 were cached,
            // and 4 of 8 draft tokens accepted.
            for (name, value) in [
                ("prompt_tokens_total", before.prompt_tokens + 2),
                ("tokens_predicted_total", before.generated_tokens + 1),
                ("prompt_tokens_cached_total", before.cached_prompt_tokens + 8),
                ("spec_decode_num_drafts_total", before.draft_rounds + 2),
                ("spec_decode_num_draft_tokens_total", before.draft_tokens + 8),
                ("spec_decode_num_accepted_tokens_total", before.draft_accepted_tokens + 4),
            ] {
                assert!(
                    response.contains(&format!("llamacpp:{name} {value}\n")),
                    "{path} stream={stream}: {name} {value}\n{response}"
                );
            }
            let after = metrics::snapshot();
            assert!(
                after.prompt_seconds - before.prompt_seconds > 0.0039
                    && after.generation_seconds - before.generation_seconds > 0.0019
                    && after.max_sequence_tokens >= 11,
                "request seconds and the longest sequence are recorded"
            );
        }
    }
    for (prefill, cached, cancelled, expected_prompt) in [
        (6, 4, false, 6),
        (0, 4, false, 6),
        (0, 10, false, 0),
        (0, 20, false, 0),
        (0, 0, true, 0),
        (3, 0, true, 3),
    ] {
        let before = metrics::snapshot();
        record_server_metrics(&GenerationResult {
            prompt_tokens: 10,
            cached_prompt_tokens: cached,
            prefill_tokens: prefill,
            completion_tokens: 2,
            cancelled,
            ..GenerationResult::default()
        });
        let after = metrics::snapshot();
        assert_eq!(
            after.prompt_tokens - before.prompt_tokens,
            expected_prompt,
            "prefill={prefill} cached={cached} cancelled={cancelled}"
        );
        assert_eq!(after.generated_tokens - before.generated_tokens, 2);
    }
}

#[test]
fn server_metrics_are_live() {
    let _serial = serial();
    let before = metrics::snapshot();
    {
        let control =
            FakeControl::with_gate(Config::default(), |gate| gate.block_advance_label = Some(1));
        let scheduler = scheduler(&control, 1);
        let mut active = submit(&scheduler, &[1, 10], 3);
        control.wait_for_advance(1);
        let live = metrics::snapshot();
        assert_eq!(
            live.prompt_tokens - before.prompt_tokens,
            2,
            "prompt tokens are counted when prefill executes"
        );
        assert_eq!(
            live.generated_tokens - before.generated_tokens,
            1,
            "generated tokens are counted before the request completes"
        );
        assert_eq!(
            live.requests_processing - before.requests_processing,
            1,
            "the running request is reported"
        );

        let mut queued = submit(&scheduler, &[2, 20], 1);
        assert_eq!(
            metrics::snapshot().requests_deferred - before.requests_deferred,
            1,
            "the waiting request is reported"
        );
        control.release_advance();
        let active_result = wait(&mut active);
        let queued_result = wait(&mut queued);
        assert!(active_result.tokens.len() == 3 && queued_result.tokens.len() == 1);
        assert!(
            active_result.token_metrics_recorded && queued_result.token_metrics_recorded,
            "scheduler results identify live token accounting"
        );
        record_server_metrics(&active_result);
        record_server_metrics(&queued_result);
        let after = metrics::snapshot();
        assert_eq!(
            after.prompt_tokens - before.prompt_tokens,
            4,
            "HTTP completion does not count the prompt again"
        );
        assert_eq!(
            after.generated_tokens - before.generated_tokens,
            4,
            "every generated token is counted once"
        );

        control.gate().throw_advance_label = Some(3);
        assert!(
            submit(&scheduler, &[3, 30], 2).wait(None).is_err(),
            "a runner failure fails the request"
        );
        expect_gauges_balanced(&before);
    }
    expect_gauges_balanced(&before);
}

#[test]
fn metrics_during_cache_admission() {
    let _serial = serial();
    for cancel in [false, true] {
        let before = metrics::snapshot();
        let entered = Arc::new(Semaphore::default());
        let release = Arc::new(Semaphore::default());
        let arm = Arc::new(AtomicBool::new(false));
        let callback = {
            let (entered, release, arm) = (entered.clone(), release.clone(), arm.clone());
            Arc::new(move || {
                if arm.swap(false, Ordering::AcqRel) {
                    entered.release();
                    release.acquire();
                }
            }) as Arc<dyn Fn() + Send + Sync>
        };
        let control =
            FakeControl::new(Config { snapshot_callback: Some(callback), ..Config::default() });
        // Capture does not hold admission: only the full slot keeps the peer
        // queued.
        let scheduler = scheduler(&control, 1);
        let first = wait(&mut submit(&scheduler, &[1, 10], 1));
        assert_eq!(first.tokens, expected_tokens(1, 1), "first request completes");
        assert_eq!(
            metrics::snapshot().requests_processing,
            before.requests_processing,
            "completed requests retire before wait returns"
        );

        arm.store(true, Ordering::Release);
        let mut next = submit(&scheduler, &[1, 10, 100, 11], 1);
        assert!(
            entered.try_acquire_for(TEST_TIMEOUT),
            "continuation admission captures its live checkpoint"
        );
        // The capture may be the first request's idle frontier task, entered
        // before the scheduler pops this request; admission then waits for it.
        let admitted_deadline = Instant::now() + TEST_TIMEOUT;
        while metrics::snapshot().requests_processing != before.requests_processing + 1
            && Instant::now() < admitted_deadline
        {
            std::thread::sleep(Duration::from_millis(1));
        }
        let preparing = metrics::snapshot();
        assert!(
            preparing.requests_processing == before.requests_processing + 1
                && preparing.requests_deferred == before.requests_deferred,
            "cache preparation remains visible as processing"
        );
        let mut queued = submit(&scheduler, &[2, 20], 1);
        assert_eq!(
            metrics::snapshot().requests_deferred,
            before.requests_deferred + 1,
            "requests waiting behind cache preparation remain deferred"
        );
        if cancel {
            next.cancel();
            queued.cancel();
        }
        release.release();
        let result = wait(&mut next);
        let queued_result = wait(&mut queued);
        assert!(
            result.cancelled == cancel && queued_result.cancelled == cancel,
            "admission and queued cancellation preserve request outcomes"
        );
        if !cancel {
            assert!(
                result.cache_hit && result.cached_prompt_tokens == 3,
                "continuation still reuses the live frontier"
            );
        }
        expect_gauges_balanced(&before);
    }
}

#[test]
fn request_totals_do_not_need_a_consumer() {
    let _serial = serial();
    let wait_terminal = |request: &SchedulerRequest| {
        let deadline = Instant::now() + Duration::from_secs(10);
        while request.phase() != TextRequestPhase::Terminal {
            assert!(Instant::now() < deadline, "request reaches terminal without a consumer");
            std::thread::sleep(Duration::from_millis(1));
        }
    };
    {
        let control = FakeControl::new(Config { snapshots: true, ..Config::default() });
        let scheduler = scheduler(&control, 1);
        record_server_metrics(&wait(&mut submit(&scheduler, &[1, 10], 1)));
        let cached_before = metrics::snapshot().cached_prompt_tokens;
        // Never waited on, like a stream whose first write fails.
        let abandoned = submit(&scheduler, &[1, 10, 100, 11], 1);
        wait_terminal(&abandoned);
        assert_eq!(
            metrics::snapshot().cached_prompt_tokens - cached_before,
            3,
            "a finished request counts before anyone reads it"
        );
        drop(abandoned);
        let consumed = wait(&mut submit(&scheduler, &[1, 10, 100, 11], 1));
        record_server_metrics(&consumed);
        assert_eq!(
            metrics::snapshot().cached_prompt_tokens - cached_before,
            3 + consumed.cached_prompt_tokens as u64,
            "reading the result does not count it again"
        );
    }
    {
        let control = FakeControl::new(Config {
            incremental_prefill: false,
            multi_token_decode: true,
            prefix_reuse: false,
            ..Config::default()
        });
        let scheduler = scheduler(&control, 1);
        let before = metrics::snapshot();
        let request = submit(&scheduler, &[7], 5);
        wait_terminal(&request);
        let after = metrics::snapshot();
        assert!(
            after.draft_rounds - before.draft_rounds == 2
                && after.draft_tokens - before.draft_tokens == 7
                && after.draft_accepted_tokens - before.draft_accepted_tokens == 5,
            "draft totals count once without a consumer: {after:?} {before:?}"
        );
    }
}

/// Parked followers keep their session, so newer arrivals stay queued and
/// admission never exceeds capacity.
#[test]
fn parked_followers_reserve_visible_sessions() {
    let _serial = serial();
    let before = metrics::snapshot();
    let entered = Arc::new(Semaphore::default());
    let release = Arc::new(Semaphore::default());
    let captures = Arc::new(AtomicUsize::new(0));
    let control = FakeControl::with_gate(
        Config {
            max_context: 4096,
            prefill_capacity: 256,
            snapshot_callback: Some({
                let (entered, release, captures) =
                    (entered.clone(), release.clone(), captures.clone());
                Arc::new(move || {
                    if captures.fetch_add(1, Ordering::AcqRel) == 0 {
                        entered.release();
                        assert!(
                            release.try_acquire_for(TEST_TIMEOUT),
                            "shared snapshot gate timed out"
                        );
                    }
                })
            }),
            ..Config::default()
        },
        |gate| gate.block_prefill_label = Some(1),
    );
    let scheduler = scheduler(&control, 2);
    let prompt = shared_prompt(1200, 7000, 100);
    let mut leader = submit(&scheduler, &prompt, 2);
    control.wait_for_prefill(1);
    let mut follower = submit(&scheduler, &prompt, 2);
    control.release_prefill();
    assert!(entered.try_acquire_for(TEST_TIMEOUT), "shared checkpoint capture starts");
    let mut third = submit(&scheduler, &[2, 20], 2);
    let mut exceeded_capacity = false;
    let deadline = Instant::now() + Duration::from_millis(100);
    while Instant::now() < deadline {
        exceeded_capacity |=
            metrics::snapshot().requests_processing - before.requests_processing > 2;
        std::thread::yield_now();
    }
    let states = scheduler.session_states();
    let reserved = states.len() == 2
        && states[0].processing
        && states[1].processing
        && states[0].request_id == leader.id()
        && states[1].request_id == follower.id();
    let queued = third.phase() == TextRequestPhase::Queued;
    release.release();
    wait(&mut leader);
    let reused = wait(&mut follower);
    let independent = wait(&mut third);
    assert!(
        !exceeded_capacity && reserved && queued,
        "parked followers reserve sessions and keep newer arrivals queued: {states:?}"
    );
    assert!(
        reused.cached_prompt_tokens > 0 && independent.tokens == expected_tokens(2, 2),
        "reserved followers resume and then release admission capacity"
    );
    drop(scheduler);
    expect_gauges_balanced(&before);
}

fn histogram(name: &str) -> (u64, f64) {
    let sample = |suffix: &str| metrics::sample(&format!("{name}{suffix}")).expect("sample");
    (sample("_count").parse().expect("count"), sample("_sum").parse().expect("sum"))
}

fn unsigned(name: &str) -> u64 {
    metrics::sample(name).expect("sample").parse().expect("count")
}

/// Gufo's `TestRequestLatencyMetrics`.
#[test]
fn request_latency_metrics() {
    let _serial = serial();
    let names = [
        "gufo_request_queue_seconds",
        "gufo_time_to_first_token_seconds",
        "gufo_e2e_request_latency_seconds",
        "gufo_time_per_output_token_seconds",
        "gufo_inter_token_latency_seconds",
        "gufo_request_prefill_time_seconds",
        "gufo_request_decode_time_seconds",
    ];
    let before = names.map(histogram);
    let control = FakeControl::with_gate(Config::default(), |gate| {
        gate.block_prefill_label = Some(1);
    });
    let scheduler = scheduler(&control, 1);
    let mut first = submit(&scheduler, &[1], 2);
    control.wait_for_prefill(1);
    let mut second = submit(&scheduler, &[2], 1);
    let held_from = Instant::now();
    std::thread::sleep(Duration::from_millis(10));
    let held_ms = held_from.elapsed().as_secs_f64() * 1e3;
    control.release_prefill();
    let first = wait(&mut first);
    let second = wait(&mut second);
    let after = names.map(histogram);
    let delta = |index: usize| (after[index].0 - before[index].0, after[index].1 - before[index].1);
    let close = |value: f64, expected: f64| (value - expected).abs() < 1e-6;
    let expected_queue = (first.queue_ms + second.queue_ms) / 1e3;
    let expected_first = (first.ttft_ms + second.ttft_ms) / 1e3;
    assert!(
        delta(0).0 == 2 && delta(1).0 == 2,
        "each request is observed once in each latency histogram"
    );
    assert!(
        close(delta(0).1, expected_queue) && close(delta(1).1, expected_first),
        "histogram sums match the per-request queue and first-token times"
    );
    assert!(
        second.queue_ms >= held_ms,
        "the request that waited for the only session queued at least as long as the prefill \
         was held"
    );
    assert!(
        delta(2).0 == 2 && delta(2).1 >= expected_first - 1e-6,
        "end-to-end latency includes time to first token for both requests"
    );
    let expected_interval = first.mean_inter_token_ms / 1e3;
    assert!(
        delta(3).0 == 1
            && delta(4).0 == 1
            && close(delta(3).1, expected_interval)
            && close(delta(4).1, expected_interval),
        "only the two-token request contributes an interval and TPOT"
    );
    assert!(
        delta(5).0 == 2
            && delta(6).0 == 2
            && close(delta(5).1, (first.prefill_ms + second.prefill_ms) / 1e3)
            && close(delta(6).1, (first.decode_ms + second.decode_ms) / 1e3),
        "prefill and decode histograms record measured phase times"
    );
}

/// Gufo's `TestRequestDistributionMetrics`.
#[test]
fn request_distribution_metrics() {
    let _serial = serial();
    let histograms = [
        "gufo_request_prompt_tokens",
        "gufo_request_generation_tokens",
        "gufo_request_params_n",
        "gufo_request_params_max_tokens",
    ];
    let counters = [
        "gufo_prompt_tokens_total",
        "gufo_prefix_cache_queries_total",
        "gufo_prefix_cache_hits_total",
        "gufo_request_success_total{finished_reason=\"length\"}",
        "gufo_request_success_total{finished_reason=\"stop\"}",
    ];
    let histograms_before = histograms.map(histogram);
    let counters_before = counters.map(unsigned);
    let control =
        FakeControl::new(Config { snapshots: true, stop_after: Some(3), ..Config::default() });
    let scheduler = scheduler(&control, 1);
    let cold = wait(&mut submit(&scheduler, &[7, 70], 2));
    let warm = wait(&mut submit(&scheduler, &[7, 70, 700, 701, 71], 999));
    let mut uncached = scheduler
        .submit(
            vec![8],
            0,
            &gufo_core::sampling::SamplingConfig::default(),
            None,
            false,
            gufo_serve::scheduler::RequestMetadata {
                cache_prompt: false,
                ..gufo_serve::scheduler::RequestMetadata::default()
            },
        )
        .expect("submit");
    let uncached = wait(&mut uncached);
    assert!(
        cold.cached_prompt_tokens == 0
            && warm.cached_prompt_tokens == 4
            && uncached.cached_prompt_tokens == 0,
        "the requests exercise a miss, a hit and disabled prefix reuse"
    );
    let histograms_after = histograms.map(histogram);
    let h = |index: usize| {
        (
            histograms_after[index].0 - histograms_before[index].0,
            histograms_after[index].1 - histograms_before[index].1,
        )
    };
    let c = |index: usize| unsigned(counters[index]) - counters_before[index];
    let generated =
        (cold.completion_tokens + warm.completion_tokens + uncached.completion_tokens) as f64;
    assert!(
        h(0) == (3, 8.0) && h(1) == (3, generated),
        "completed request lengths include cached prompt and actual output"
    );
    assert!(
        h(2) == (3, 3.0) && h(3) == (2, 1001.0),
        "max tokens preserves positive limits before engine caps"
    );
    assert!(
        c(0) == 8 && c(1) == 7 && c(2) == 4,
        "prefix metrics count cache-enabled admissions and actual reuse"
    );
    assert!(c(3) == 1 && c(4) == 2, "each successful request contributes its engine finish reason");
    assert_eq!(
        unsigned("gufo_request_preemptions_total"),
        0,
        "ordinary scheduling exposes an initial zero preemption counter"
    );
}

fn slot_sample(family: &str, slot: usize) -> f64 {
    metrics::sample(&format!("{family}{{slot=\"{slot}\"}}"))
        .expect("slot sample")
        .parse()
        .expect("number")
}

#[derive(Debug, Clone, Copy)]
struct SlotTotals {
    prompt_tokens: f64,
    prefill_seconds: f64,
    generated_tokens: f64,
    decode_seconds: f64,
}

fn slot_samples(slot: usize) -> SlotTotals {
    SlotTotals {
        prompt_tokens: slot_sample("gufo_slot_prompt_tokens_total", slot),
        prefill_seconds: slot_sample("gufo_slot_prefill_seconds_total", slot),
        generated_tokens: slot_sample("gufo_slot_generated_tokens_total", slot),
        decode_seconds: slot_sample("gufo_slot_decode_seconds_total", slot),
    }
}

fn nearly_equal(left: f64, right: f64) -> bool {
    (left - right).abs() <= 1e-9 * 1f64.max(left.abs()).max(right.abs())
}

/// Gufo's `TestModelOwnedBatchMetrics`: speculative batches count each
/// token once, in the aggregate and the per-session counters.
#[test]
fn model_owned_batch_metrics() {
    let _serial = serial();
    const ROWS: &str = "gufo_decode_submission_rows";
    let rows_before = histogram(ROWS).1;
    for actual_width in [1, 2] {
        let before = metrics::snapshot();
        metrics::metrics().slots(2);
        let slot_tokens = || {
            slot_sample("gufo_slot_generated_tokens_total", 0)
                + slot_sample("gufo_slot_generated_tokens_total", 1)
        };
        let slot_before = slot_tokens();
        let slot_drafts = || {
            slot_sample("gufo_slot_draft_tokens_total", 0)
                + slot_sample("gufo_slot_draft_tokens_total", 1)
        };
        let slot_drafts_before = slot_drafts();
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
            record_server_metrics(&result);
        }
        let after = metrics::snapshot();
        assert!(
            after.prompt_tokens - before.prompt_tokens == 2
                && after.generated_tokens - before.generated_tokens == 24
                && after.draft_rounds - before.draft_rounds == 8
                && slot_tokens() - slot_before == 24.0
                && slot_drafts() - slot_drafts_before
                    == (after.draft_tokens - before.draft_tokens) as f64,
            "speculative batches and HTTP completion count each token once"
        );
    }
    // Two requests, four multi-token steps each, for both runner widths.
    assert_eq!(
        histogram(ROWS).1 - rows_before,
        16.0,
        "multi-token decode counts one row per request per step"
    );
}

/// The decode submissions of Gufo's `TestQueuedAndPrefillCancellation`: a
/// cancelled queued request submits nothing.
#[test]
fn queued_cancellation_adds_no_decode_submission() {
    let _serial = serial();
    const ROWS: &str = "gufo_decode_submission_rows";
    let before = histogram(ROWS).0;
    let control = FakeControl::with_gate(Config::default(), |g| g.block_advance_label = Some(1));
    let scheduler = scheduler(&control, 1);
    let mut active = submit(&scheduler, &[1, 10], 2);
    control.wait_for_advance(1);
    let mut queued = submit(&scheduler, &[2, 20], 1);
    queued.cancel();
    control.release_advance();
    assert!(!wait(&mut active).cancelled, "active request completes normally");
    assert!(wait(&mut queued).cancelled, "queued request cancellation is reported");
    assert_eq!(histogram(ROWS).0 - before, 2, "queued cancellation adds no decode submission");
}

/// The decode submissions of Gufo's `TestFourResidentRequestsMakeProgress`.
#[test]
fn serial_fallback_counts_each_runner_call() {
    let _serial = serial();
    const ROWS: &str = "gufo_decode_submission_rows";
    let before = histogram(ROWS).0;
    let control = FakeControl::new(Config::default());
    let scheduler = scheduler(&control, 4);
    let mut requests: Vec<SchedulerRequest> =
        (1..=4).map(|label| submit(&scheduler, &[label, label + 10], 3)).collect();
    for request in &mut requests {
        assert_eq!(wait(request).execution_plan, "serial-fallback");
    }
    assert_eq!(histogram(ROWS).0 - before, 12, "serial fallback counts each scalar runner call");
}

/// The decode submissions of Gufo's
/// `TestRunnerFailureInvalidatesAndDoesNotPoisonReplacement`.
#[test]
fn a_failed_advance_counts_as_one_submission() {
    let _serial = serial();
    const ROWS: &str = "gufo_decode_submission_rows";
    let before = histogram(ROWS).0;
    let control = FakeControl::with_gate(Config::default(), |g| g.throw_advance_label = Some(9));
    let scheduler = scheduler(&control, 1);
    let failure = submit(&scheduler, &[9, 90], 2).wait(None).expect_err("runner failure");
    assert_eq!(failure.message(), "injected scheduler runner failure");
    assert_eq!(histogram(ROWS).0 - before, 1, "a failed advance still counts as one submission");
}

/// Gufo's `TestSessionMetrics`: each session counts its own request's
/// tokens and timed work, live and at the end, and the sessions sum to the
/// aggregate counters.
#[test]
fn session_metrics() {
    let _serial = serial();
    let control = FakeControl::with_gate(Config::default(), |g| g.block_advance_label = Some(1));
    let scheduler = scheduler(&control, 2);
    let (slot0, slot1) = (slot_samples(0), slot_samples(1));
    let before = metrics::snapshot();

    let mut first = submit(&scheduler, &[1, 10], 8);
    control.wait_for_advance(1);
    let mut second = submit(&scheduler, &[2, 20, 21], 4);
    let states = scheduler.session_states();
    let live = slot_samples(0);
    assert!(
        states[0].prefill_ms > 0.0
            && live.prompt_tokens - slot0.prompt_tokens == 2.0
            && live.generated_tokens - slot0.generated_tokens == 1.0
            && live.prefill_seconds > slot0.prefill_seconds,
        "a running session's counters and /slots times advance live"
    );
    control.release_advance();
    let first = wait(&mut first);
    let second = wait(&mut second);

    let (after0, after1) = (slot_samples(0), slot_samples(1));
    assert!(
        after0.prompt_tokens - slot0.prompt_tokens == 2.0
            && after0.generated_tokens - slot0.generated_tokens == 8.0
            && after1.prompt_tokens - slot1.prompt_tokens == 3.0
            && after1.generated_tokens - slot1.generated_tokens == 4.0,
        "each session counts its own request's tokens"
    );
    assert!(
        nearly_equal(after0.prefill_seconds - slot0.prefill_seconds, first.prefill_ms / 1e3)
            && nearly_equal(after0.decode_seconds - slot0.decode_seconds, first.decode_ms / 1e3)
            && nearly_equal(
                after1.prefill_seconds - slot1.prefill_seconds,
                second.prefill_ms / 1e3
            )
            && nearly_equal(after1.decode_seconds - slot1.decode_seconds, second.decode_ms / 1e3),
        "each session's seconds equal its request's timings"
    );
    let after = metrics::snapshot();
    assert!(
        after.prompt_tokens - before.prompt_tokens == 5
            && after.generated_tokens - before.generated_tokens == 12
            && nearly_equal(
                after.prompt_seconds - before.prompt_seconds,
                after0.prefill_seconds - slot0.prefill_seconds + after1.prefill_seconds
                    - slot1.prefill_seconds
            )
            && nearly_equal(
                after.generation_seconds - before.generation_seconds,
                after0.decode_seconds - slot0.decode_seconds + after1.decode_seconds
                    - slot1.decode_seconds
            ),
        "session counters sum to the aggregate counters"
    );
    let states = scheduler.session_states();
    assert!(
        states[0].decode_ms == 0.0 && states[1].prefill_ms == 0.0,
        "idle sessions report no request time"
    );
}

/// Gufo's `TestSessionSecondsLiveAndOnFailure`.
#[test]
fn session_seconds_live_and_on_failure() {
    let _serial = serial();
    {
        let control = FakeControl::with_gate(Config::default(), |g| {
            g.block_advance_label = Some(1);
            g.block_advance_at = 2;
        });
        let scheduler = scheduler(&control, 1);
        let before = slot_samples(0);
        let mut request = submit(&scheduler, &[1, 10], 6);
        control.wait_for_advance(1);
        let live = slot_samples(0);
        let state = scheduler.session_states()[0].clone();
        assert!(
            state.decode_ms > 0.0
                && nearly_equal(live.decode_seconds - before.decode_seconds, state.decode_ms / 1e3),
            "a running session's decode seconds advance after each step"
        );
        control.release_advance();
        wait(&mut request);
    }
    {
        let control =
            FakeControl::with_gate(Config::default(), |g| g.throw_advance_label = Some(2));
        let scheduler = scheduler(&control, 1);
        let before = slot_samples(0);
        let snapshot = metrics::snapshot();
        let failed = submit(&scheduler, &[2, 20], 4).wait(None).is_err();
        let after = slot_samples(0);
        let aggregate = metrics::snapshot();
        assert!(
            failed
                && after.decode_seconds > before.decode_seconds
                && after.generated_tokens - before.generated_tokens
                    == (aggregate.generated_tokens - snapshot.generated_tokens) as f64
                && aggregate.generation_seconds == snapshot.generation_seconds,
            "a failed request keeps its session seconds and tokens, while the aggregate seconds \
             omit it"
        );
    }
}

/// Gufo's `TestSessionDraftsLive` (Gufo #2148): draft counts advance per
/// decode step in `/slots`, in the session counters and in the aggregate
/// counters, and end equal to the result's.
#[test]
fn session_drafts_live() {
    let _serial = serial();
    // The fake drafts three tokens per step; block in the second step.
    let control = FakeControl::with_gate(
        Config {
            incremental_prefill: false,
            multi_token_decode: true,
            prefix_reuse: false,
            ..Config::default()
        },
        |g| {
            g.block_advance_label = Some(1);
            g.block_advance_at = 3;
        },
    );
    let scheduler = scheduler(&control, 1);
    let slot = || {
        (
            slot_sample("gufo_slot_draft_tokens_total", 0),
            slot_sample("gufo_slot_draft_accepted_tokens_total", 0),
        )
    };
    let slot_before = slot();
    let before = metrics::snapshot();

    let mut request = submit(&scheduler, &[1], 5);
    control.wait_for_advance(1);
    let live = scheduler.session_states()[0].clone();
    let slot_live = slot();
    let during = metrics::snapshot();
    assert!(
        live.processing
            && live.draft_rounds == 1
            && live.draft_tokens == 4
            && live.draft_accepted_tokens == 3,
        "/slots reports the running request's draft totals: {live:?}"
    );
    assert!(
        during.draft_rounds - before.draft_rounds == 1
            && during.draft_tokens - before.draft_tokens == 4
            && during.draft_accepted_tokens - before.draft_accepted_tokens == 3
            && slot_live.0 - slot_before.0 == 4.0
            && slot_live.1 - slot_before.1 == 3.0,
        "draft counters advance before the request ends"
    );
    control.release_advance();
    let result = wait(&mut request);

    let slot_after = slot();
    let after = metrics::snapshot();
    assert!(
        result.draft_rounds == 2
            && result.draft_tokens == 7
            && result.draft_accepted_tokens == 5
            && after.draft_rounds - before.draft_rounds == 2
            && after.draft_tokens - before.draft_tokens == 7
            && after.draft_accepted_tokens - before.draft_accepted_tokens == 5
            && slot_after.0 - slot_before.0 == 7.0
            && slot_after.1 - slot_before.1 == 5.0,
        "live draft counters end at the request's totals"
    );
    let idle = scheduler.session_states()[0].clone();
    assert!(
        !idle.processing
            && idle.draft_rounds == 0
            && idle.draft_tokens == 0
            && idle.draft_accepted_tokens == 0,
        "idle sessions report no draft counts"
    );
}
