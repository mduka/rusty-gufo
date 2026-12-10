//! `/metrics` of a rerank server (`src/serving/embed/rerank_metrics.hpp`):
//! the service's own registry, recorded where requests reach the service, so
//! HTTP requests and direct callers count alike.

use std::time::Instant;

use gufo_ext_rerank::{RerankScores, RerankStatus};

use crate::metrics::{Counter, Histogram, IntGauge, Metrics};

/// `RerankMetrics`.
pub struct RerankMetrics {
    pub registry: Metrics,
    pub device_lost: Counter,
    ok: Counter,
    error: Counter,
    cancelled: Counter,
    invalid: Counter,
    lost: Counter,
    documents: Counter,
    input_tokens: Counter,
    request_seconds: Histogram,
    in_flight: IntGauge,
}

const REQUEST_SECONDS: [f64; 12] =
    [0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0];

impl RerankMetrics {
    pub fn new() -> Self {
        let registry = Metrics::default();
        let device_lost =
            registry.counter("gufo_device_lost_total", "Confirmed GPU context losses");
        let requests = registry.counter_family(
            "gufo_rerank_requests_total",
            "Rerank requests by outcome, where invalid means the runner rejected the request as \
             malformed or too long",
        );
        let status = |status: &str| requests.add(&[("status", status)]);
        let (ok, error, cancelled, invalid, lost) = (
            status("ok"),
            status("error"),
            status("cancelled"),
            status("invalid"),
            status("device_lost"),
        );
        let documents = registry.counter(
            "gufo_rerank_documents_total",
            "Documents received by the service, including those later rejected",
        );
        let input_tokens = registry.counter(
            "gufo_rerank_input_tokens_total",
            "Tokens evaluated by successful requests, after truncation",
        );
        let request_seconds = registry.histogram(
            "gufo_rerank_request_seconds",
            "Time from admission to the end of a rerank request",
            &REQUEST_SECONDS,
        );
        let in_flight = registry.int_gauge(
            "gufo_rerank_requests_in_flight",
            "Rerank requests admitted and not finished",
        );
        Self {
            registry,
            device_lost,
            ok,
            error,
            cancelled,
            invalid,
            lost,
            documents,
            input_tokens,
            request_seconds,
            in_flight,
        }
    }

    fn requests(&self, status: RerankStatus) -> &Counter {
        match status {
            RerankStatus::Ok => &self.ok,
            RerankStatus::Cancelled => &self.cancelled,
            RerankStatus::DeviceLost => &self.lost,
            RerankStatus::InputTooLong
            | RerankStatus::InvalidInput
            | RerankStatus::UnsupportedInput => &self.invalid,
            RerankStatus::Failed => &self.error,
        }
    }
}

impl Default for RerankMetrics {
    fn default() -> Self {
        Self::new()
    }
}

/// One request from admission to its end (`RerankRequestScope`): in flight
/// while it lives, then counted by its status, `Failed` unless
/// [`Self::finish`] said otherwise.
pub struct RerankRequestScope<'a> {
    metrics: &'a RerankMetrics,
    start: Instant,
    status: RerankStatus,
}

impl<'a> RerankRequestScope<'a> {
    pub fn new(metrics: &'a RerankMetrics) -> Self {
        metrics.in_flight.add(1);
        Self { metrics, start: Instant::now(), status: RerankStatus::Failed }
    }

    /// Counts the documents the service accepted.
    pub fn accepted(&self, documents: usize) {
        self.metrics.documents.add(documents as u64);
    }

    pub fn finish(&mut self, status: RerankStatus, scores: &RerankScores) {
        self.status = status;
        if status == RerankStatus::Ok {
            self.metrics
                .input_tokens
                .add(scores.token_counts.iter().map(|&count| count as u64).sum());
        }
    }
}

impl Drop for RerankRequestScope<'_> {
    fn drop(&mut self) {
        self.metrics.in_flight.add(-1);
        self.metrics.requests(self.status).add(1);
        self.metrics.request_seconds.observe(self.start.elapsed().as_secs_f64());
    }
}
