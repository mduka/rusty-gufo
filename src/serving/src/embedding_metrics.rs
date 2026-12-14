//! `/metrics` of an embedding server
//! (`src/serving/embed/embedding_metrics.hpp`): the service's own registry,
//! recorded where requests reach the service, so HTTP requests and direct
//! callers count alike.

use std::time::Instant;

use gufo_ext_embedding::{EmbeddingBatch, EmbeddingInput, EmbeddingPartType, EmbeddingStatus};

use crate::metrics::{Counter, Histogram, IntGauge, Metrics};

/// `EmbeddingMetrics`.
pub struct EmbeddingMetrics {
    pub registry: Metrics,
    pub device_lost: Counter,
    ok: Counter,
    error: Counter,
    cancelled: Counter,
    invalid: Counter,
    lost: Counter,
    text_inputs: Counter,
    image_inputs: Counter,
    audio_inputs: Counter,
    video_inputs: Counter,
    input_tokens: Counter,
    request_seconds: Histogram,
    queue_seconds: Histogram,
    in_flight: IntGauge,
}

const REQUEST_SECONDS: [f64; 12] =
    [0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0];
/// As `gufo_request_queue_seconds`: a request can wait behind long batches.
const QUEUE_SECONDS: [f64; 16] = [
    0.001, 0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0, 120.0, 300.0, 600.0, 1200.0,
];

impl EmbeddingMetrics {
    pub fn new() -> Self {
        let registry = Metrics::default();
        let device_lost =
            registry.counter("gufo_device_lost_total", "Confirmed GPU context losses");
        let requests = registry.counter_family(
            "gufo_embedding_requests_total",
            "Embedding requests by outcome, where invalid means the service rejected the \
             request as malformed or too long",
        );
        let status = |status: &str| requests.add(&[("status", status)]);
        let (ok, error, cancelled, invalid, lost) = (
            status("ok"),
            status("error"),
            status("cancelled"),
            status("invalid"),
            status("device_lost"),
        );
        let parts = registry.counter_family(
            "gufo_embedding_inputs_total",
            "Embedding input parts received, by modality, including parts the service later \
             rejects",
        );
        let modality = |modality: &str| parts.add(&[("modality", modality)]);
        let (text_inputs, image_inputs, audio_inputs, video_inputs) =
            (modality("text"), modality("image"), modality("audio"), modality("video"));
        let input_tokens = registry.counter(
            "gufo_embedding_input_tokens_total",
            "Tokens embedded by successful requests, after truncation",
        );
        let request_seconds = registry.histogram(
            "gufo_embedding_request_seconds",
            "Time from admission to the end of an embedding request",
            &REQUEST_SECONDS,
        );
        let queue_seconds = registry.histogram(
            "gufo_embedding_queue_seconds",
            "Seconds an embedding request spent blocked behind other requests inside the runner, \
             summed over every wait including those between its batches; observed only when the \
             runner reports it",
            &QUEUE_SECONDS,
        );
        let in_flight = registry.int_gauge(
            "gufo_embedding_requests_in_flight",
            "Embedding requests admitted and not finished",
        );
        Self {
            registry,
            device_lost,
            ok,
            error,
            cancelled,
            invalid,
            lost,
            text_inputs,
            image_inputs,
            audio_inputs,
            video_inputs,
            input_tokens,
            request_seconds,
            queue_seconds,
            in_flight,
        }
    }

    fn requests(&self, status: EmbeddingStatus) -> &Counter {
        match status {
            EmbeddingStatus::Ok => &self.ok,
            EmbeddingStatus::Cancelled => &self.cancelled,
            EmbeddingStatus::DeviceLost => &self.lost,
            EmbeddingStatus::InputTooLong
            | EmbeddingStatus::InvalidInput
            | EmbeddingStatus::InvalidAudioInput
            | EmbeddingStatus::InvalidVideoInput => &self.invalid,
            EmbeddingStatus::Failed => &self.error,
        }
    }

    fn inputs(&self, kind: EmbeddingPartType) -> &Counter {
        match kind {
            EmbeddingPartType::Text => &self.text_inputs,
            EmbeddingPartType::Image => &self.image_inputs,
            EmbeddingPartType::Audio => &self.audio_inputs,
            EmbeddingPartType::Video => &self.video_inputs,
        }
    }
}

impl Default for EmbeddingMetrics {
    fn default() -> Self {
        Self::new()
    }
}

/// One request from admission to its end (`EmbeddingRequestScope`): in
/// flight while it lives, then counted by its status, `Failed` unless
/// [`Self::finish`] said otherwise.
pub struct EmbeddingRequestScope<'a> {
    metrics: &'a EmbeddingMetrics,
    start: Instant,
    status: EmbeddingStatus,
}

impl<'a> EmbeddingRequestScope<'a> {
    pub fn new(metrics: &'a EmbeddingMetrics) -> Self {
        metrics.in_flight.add(1);
        Self { metrics, start: Instant::now(), status: EmbeddingStatus::Failed }
    }

    /// Counts the parts of the inputs the service accepted.
    pub fn accepted(&self, inputs: &[EmbeddingInput]) {
        for part in inputs.iter().flat_map(|input| &input.content) {
            self.metrics.inputs(part.kind).add(1);
        }
    }

    pub fn finish(&mut self, status: EmbeddingStatus, batch: &EmbeddingBatch) {
        self.status = status;
        if let Some(queue_ms) = batch.queue_ms.filter(|ms| *ms >= 0.0) {
            self.metrics.queue_seconds.observe(queue_ms / 1000.0);
        }
        if status == EmbeddingStatus::Ok {
            self.metrics
                .input_tokens
                .add(batch.token_counts.iter().map(|&count| count as u64).sum());
        }
    }
}

impl Drop for EmbeddingRequestScope<'_> {
    fn drop(&mut self) {
        self.metrics.in_flight.add(-1);
        self.metrics.requests(self.status).add(1);
        self.metrics.request_seconds.observe(self.start.elapsed().as_secs_f64());
    }
}
