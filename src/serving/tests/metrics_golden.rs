//! Port of Gufo 0.44.0's `tests/serving/metrics/metrics_golden_test.cpp`:
//! the text server's `/metrics` scraped after each recorded step equals
//! Gufo's golden (`tests/fixtures/metrics/text_server.golden`) byte for byte,
//! once rusty-gufo's own families ([`OWN_FAMILIES`]) are taken out; those are
//! checked to be present instead. Its own binary, so the process-wide
//! counters start at zero.

mod common;
mod http_fixture;

use gufo_serve::backend::{GenerationResult, PromptAdmissionBudget, SessionState, SharedState};
use gufo_serve::http::HttpServerOptions;
use gufo_serve::metrics::{metrics, record_server_metrics};

use http_fixture::{RunningServer, body_of, expect_status};

const GOLDEN: &str = include_str!("../../../tests/fixtures/metrics/text_server.golden");

/// The text registry's families Gufo does not have (docs/SERVER.md).
const OWN_FAMILIES: &[&str] = &["gufo_decode_batch_fallbacks_total"];

/// The scrape without [`OWN_FAMILIES`], after checking each is there.
fn without_own_families(body: &str) -> String {
    let sample = |line: &str, family: &str| {
        line.strip_prefix(family).is_some_and(|rest| rest.starts_with([' ', '{']))
    };
    for family in OWN_FAMILIES {
        assert!(body.contains(&format!("# TYPE {family} ")), "{family} missing:\n{body}");
    }
    body.lines()
        .filter(|line| {
            !OWN_FAMILIES.iter().any(|family| {
                let comment = line.strip_prefix("# HELP ").or_else(|| line.strip_prefix("# TYPE "));
                comment.is_some_and(|rest| sample(rest, family)) || sample(line, family)
            })
        })
        .map(|line| format!("{line}\n"))
        .collect()
}

fn seed_scheduler_counters(device_lost: u64, processing: i64, deferred: i64) {
    let metrics = metrics();
    metrics.device_lost.set(device_lost);
    metrics.requests_processing.set(processing);
    metrics.requests_deferred.set(deferred);
}

fn finished(
    prompt: usize,
    cached: usize,
    prefill: usize,
    prefill_ms: f64,
    completion: usize,
    decode_ms: f64,
) -> GenerationResult {
    GenerationResult {
        prompt_tokens: prompt,
        cached_prompt_tokens: cached,
        prefill_tokens: prefill,
        prefill_ms,
        completion_tokens: completion,
        decode_ms,
        ..GenerationResult::default()
    }
}

fn scrape(server: &RunningServer) -> String {
    let response = server.send("GET /metrics HTTP/1.1\r\n\r\n", false);
    expect_status(&response, 200);
    let head = &response[..response.find("\r\n\r\n").expect("head")];
    assert!(head.contains("Content-Type: text/plain; version=0.0.4\r\n"), "{head}");
    without_own_families(body_of(&response))
}

#[test]
fn text_server_metrics_match_the_golden() {
    let server = RunningServer::new(HttpServerOptions::default());
    let mut actual = String::new();
    let mut section = |name: &str| {
        actual += &format!("=== {name} ===\n{}", scrape(&server));
    };

    section("fresh process, nothing recorded");

    record_server_metrics(&finished(1000, 400, 600, 100.0, 50, 2000.0));
    section("one request, 0.1 s of prefill");

    let mut drafted = finished(20, 0, 20, 4.0, 8, 4.0);
    drafted.draft_rounds = 3;
    drafted.draft_tokens = 12;
    drafted.draft_accepted_tokens = 9;
    drafted.lookup_tokens = 5;
    drafted.lookup_accepted_tokens = 2;
    record_server_metrics(&drafted);
    section("speculative and lookup counters");

    record_server_metrics(&finished(1, 0, 1, 1e12, 1, 1e12));
    section("speeds of 1e-9 tokens per second");

    record_server_metrics(&finished(12345678, 0, 12345678, 1e7, 12345678, 1e7));
    section("speeds of 1234.5678 tokens per second");

    record_server_metrics(&finished(1, 0, 1, 1e4, 1, 1e4));
    section("speeds of 0.1 tokens per second");

    record_server_metrics(&finished(123456789012, 0, 123456789012, 1.0, 123456789012, 1.0));
    section("speeds of 1.23456789012e14 tokens per second");

    let n = 100000000000000;
    record_server_metrics(&finished(n, 0, n, 1.0, n, 1.0));
    section("speeds of 1e17 tokens per second");

    let n = 100000000000000000;
    record_server_metrics(&finished(n, 0, n, 1.0, n, 1.0));
    section("speeds of 1e20 tokens per second");

    record_server_metrics(&finished(0, 0, 0, 0.0, 0, 0.0));
    section("an empty request keeps the last speeds");

    seed_scheduler_counters(7, 3, 2);
    section("scheduler counters");
    seed_scheduler_counters(0, -3, 0);
    section("a negative request gauge");
    seed_scheduler_counters(0, 0, 0);

    let backend = &server.backend;
    {
        let mut sessions = backend.sessions.lock().expect("sessions");
        sessions.resize(2, SessionState::default());
        sessions[1].prompt_tokens = 10;
        sessions[1].generated_tokens = 3;
    }
    section("kv ratio 13 over two sessions of 65536");
    {
        let mut sessions = backend.sessions.lock().expect("sessions");
        sessions.resize(3, SessionState::default());
        sessions[0].prompt_tokens = 1;
        sessions[1] = SessionState::default();
        sessions[2] = SessionState::default();
    }
    section("kv ratio 1 over three sessions of 65536");
    *backend.sessions.lock().expect("sessions") =
        vec![SessionState { prompt_tokens: 65536, ..SessionState::default() }];
    section("kv ratio exactly 1");

    *backend.shared.lock().expect("shared") = Some(SharedState {
        max_prompt_tokens: 131072,
        shared_bytes: 8589934592,
        charged_bytes: 4294967296,
        reclaimable_bytes: 1048576,
        waits: 4,
        pauses: 2,
        preemptions: 1,
    });
    section("shared state only");
    *backend.prompt_budget.lock().expect("prompt budget") =
        Some(PromptAdmissionBudget { budget_bytes: 4096, used_bytes: 1024, available_bytes: 3072 });
    section("shared state and prompt budget");
    *backend.shared.lock().expect("shared") = None;
    section("prompt budget only");
    *backend.prompt_budget.lock().expect("prompt budget") = None;
    section("both absent again");

    let slots = metrics().slots(2);
    slots[1].prompt_tokens.add(12);
    slots[1].prefill_seconds.add(0.5);
    slots[1].generated_tokens.add(3);
    slots[1].decode_seconds.add(0.25);
    slots[1].draft_tokens.add(8);
    slots[1].draft_accepted_tokens.add(6);
    section("two session slots, the second used");
    assert_eq!(metrics().slots(1).len(), 1);

    if actual != GOLDEN {
        let line = actual.lines().zip(GOLDEN.lines()).position(|(a, b)| a != b);
        panic!("/metrics differs from the golden at line {line:?}:\n{actual}");
    }
}
