//! Port of Gufo 0.39.0's `tests/serving/embed/embedding_metrics_test.cpp`:
//! an embedding server's `/metrics` counts every call that reaches the
//! service by outcome, its input parts, tokens and latency, and no
//! `llamacpp:` family.

mod fake_embedding;
mod metrics_scrape;

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use gufo_ext_embedding::{
    EmbeddingBatch, EmbeddingInput, EmbeddingPart, EmbeddingPartType, EmbeddingRequestOptions,
    EmbeddingStatus,
};
use gufo_serve::embedding_service::{EmbeddingService, EmbeddingServiceOptions};
use gufo_serve::http::server::HttpServices;

use metrics_scrape::{ServiceServer, expect, sample};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Shape {
    Good,
    EmptyVector,
    NonFinite,
    MissingVector,
}

/// What the fake runner does next.
struct Controls {
    status: Mutex<EmbeddingStatus>,
    shape: Mutex<Shape>,
    throws: AtomicBool,
    cancel_after_run: AtomicBool,
    late_cancel: AtomicBool,
    delay_ms: AtomicU64,
    /// The queue wait the runner reports, with every status.
    queue_ms: Mutex<Option<f64>>,
}

fn input(parts: &[(EmbeddingPartType, &str)]) -> EmbeddingInput {
    EmbeddingInput {
        content: parts
            .iter()
            .map(|&(kind, value)| EmbeddingPart { kind, value: value.into() })
            .collect(),
    }
}

fn text(value: &str) -> EmbeddingInput {
    input(&[(EmbeddingPartType::Text, value)])
}

struct EmbeddingServer {
    controls: Arc<Controls>,
    service: Arc<EmbeddingService>,
    server: ServiceServer,
}

impl EmbeddingServer {
    fn new() -> Self {
        let controls = Arc::new(Controls {
            status: Mutex::new(EmbeddingStatus::Ok),
            shape: Mutex::new(Shape::Good),
            throws: AtomicBool::new(false),
            cancel_after_run: AtomicBool::new(false),
            late_cancel: AtomicBool::new(false),
            delay_ms: AtomicU64::new(0),
            queue_ms: Mutex::new(None),
        });
        let runner_controls = controls.clone();
        let runner = move |inputs: &[EmbeddingInput],
                           _: &EmbeddingRequestOptions,
                           batch: &mut EmbeddingBatch,
                           error: &mut String| {
            let c = &runner_controls;
            std::thread::sleep(Duration::from_millis(c.delay_ms.load(Ordering::SeqCst)));
            // Reported with every status, as the runners do.
            batch.queue_ms = *c.queue_ms.lock().expect("queue_ms");
            assert!(!c.throws.load(Ordering::SeqCst), "injected throw");
            let status = *c.status.lock().expect("status");
            if status != EmbeddingStatus::Ok {
                *error = "injected".into();
                return status;
            }
            let wanted = *c.shape.lock().expect("shape");
            for index in 0..inputs.len() {
                if wanted == Shape::MissingVector && index != 0 {
                    break;
                }
                batch.embeddings.push(match wanted {
                    Shape::EmptyVector => Vec::new(),
                    Shape::NonFinite => vec![f32::NAN],
                    _ => vec![1.0],
                });
                batch.token_counts.push(10 + index);
            }
            c.late_cancel.store(c.cancel_after_run.load(Ordering::SeqCst), Ordering::SeqCst);
            EmbeddingStatus::Ok
        };
        let service = Arc::new(EmbeddingService::new(
            fake_embedding::model(runner),
            EmbeddingServiceOptions {
                model_id: "embedding-test".into(),
                ..EmbeddingServiceOptions::default()
            },
        ));
        let server = ServiceServer::new(HttpServices {
            embeddings: Some(service.clone()),
            ..HttpServices::default()
        });
        Self { controls, service, server }
    }

    fn embed_cancelled(&self, inputs: &[EmbeddingInput], cancelled: bool) -> EmbeddingStatus {
        let controls = self.controls.clone();
        let mut batch = EmbeddingBatch::default();
        let mut error = String::new();
        self.service.embed_inputs(
            inputs,
            Some(Arc::new(move || cancelled || controls.late_cancel.load(Ordering::SeqCst))),
            &mut batch,
            &mut error,
            &EmbeddingRequestOptions::default(),
            0,
        )
    }

    fn embed(&self, inputs: &[EmbeddingInput]) -> EmbeddingStatus {
        self.embed_cancelled(inputs, false)
    }

    fn scrape(&self) -> String {
        self.server.scrape("/metrics")
    }

    fn set_status(&self, status: EmbeddingStatus) {
        *self.controls.status.lock().expect("status") = status;
    }

    fn set_shape(&self, shape: Shape) {
        *self.controls.shape.lock().expect("shape") = shape;
    }
}

fn bucket(body: &str, bound: &str) -> u64 {
    sample(body, &format!("gufo_embedding_request_seconds_bucket{{le=\"{bound}\"}}"))
        .parse()
        .expect("bucket")
}

#[test]
fn embedding_server_metrics() {
    let server = EmbeddingServer::new();
    let ok = "gufo_embedding_requests_total{status=\"ok\"}";
    let error = "gufo_embedding_requests_total{status=\"error\"}";
    let cancelled = "gufo_embedding_requests_total{status=\"cancelled\"}";
    let tokens = "gufo_embedding_input_tokens_total";

    let fresh = server.scrape();
    expect(&fresh, ok, "0");
    expect(&fresh, "gufo_embedding_requests_in_flight", "0");
    expect(&fresh, "gufo_embedding_request_seconds_count", "0");
    expect(&fresh, "gufo_embedding_queue_seconds_count", "0");
    expect(&fresh, "gufo_device_lost_total", "0");
    assert!(!fresh.contains("llamacpp:"));
    assert_eq!(server.server.scrape("/v1/metrics"), fresh);

    assert_eq!(server.embed(&[text("a"), text("b")]), EmbeddingStatus::Ok);
    let caption = input(&[(EmbeddingPartType::Text, "caption"), (EmbeddingPartType::Image, "x")]);
    assert_eq!(server.embed(&[caption]), EmbeddingStatus::Ok);
    let body = server.scrape();
    expect(&body, ok, "2");
    expect(&body, "gufo_embedding_inputs_total{modality=\"text\"}", "3");
    expect(&body, "gufo_embedding_inputs_total{modality=\"image\"}", "1");
    expect(&body, "gufo_embedding_inputs_total{modality=\"audio\"}", "0");
    expect(&body, "gufo_embedding_inputs_total{modality=\"video\"}", "0");
    expect(&body, tokens, "31");
    expect(&body, "gufo_embedding_request_seconds_count", "2");
    expect(&body, "gufo_embedding_requests_in_flight", "0");

    assert_eq!(server.embed_cancelled(&[text("a")], true), EmbeddingStatus::Cancelled);
    server.set_status(EmbeddingStatus::Failed);
    assert_eq!(server.embed(&[text("a")]), EmbeddingStatus::Failed);
    let body = server.scrape();
    expect(&body, cancelled, "1");
    expect(&body, error, "1");
    expect(&body, ok, "2");
    expect(&body, tokens, "31");
    expect(&body, "gufo_embedding_request_seconds_count", "4");

    for status in [
        EmbeddingStatus::InputTooLong,
        EmbeddingStatus::InvalidInput,
        EmbeddingStatus::InvalidAudioInput,
        EmbeddingStatus::InvalidVideoInput,
    ] {
        server.set_status(status);
        assert_eq!(server.embed(&[text("a")]), status);
    }
    server.set_status(EmbeddingStatus::Ok);
    let body = server.scrape();
    expect(&body, "gufo_embedding_requests_total{status=\"invalid\"}", "4");
    expect(&body, error, "1");
    expect(&body, tokens, "31");

    for shape in [Shape::EmptyVector, Shape::NonFinite, Shape::MissingVector] {
        server.set_shape(shape);
        assert_eq!(server.embed(&[text("a"), text("b")]), EmbeddingStatus::Failed);
    }
    server.set_shape(Shape::Good);
    let body = server.scrape();
    expect(&body, error, "4");
    expect(&body, ok, "2");
    expect(&body, tokens, "31");

    server.controls.cancel_after_run.store(true, Ordering::SeqCst);
    assert_eq!(server.embed(&[text("a")]), EmbeddingStatus::Cancelled);
    server.controls.cancel_after_run.store(false, Ordering::SeqCst);
    server.controls.late_cancel.store(false, Ordering::SeqCst);
    let body = server.scrape();
    expect(&body, cancelled, "2");
    expect(&body, ok, "2");
    expect(&body, tokens, "31");

    // A runner that panics, as Gufo's throws: the call still ends as an
    // error and leaves the in-flight gauge.
    server.controls.throws.store(true, Ordering::SeqCst);
    let threw = catch_unwind(AssertUnwindSafe(|| server.embed(&[text("a")]))).is_err();
    server.controls.throws.store(false, Ordering::SeqCst);
    assert!(threw);
    let body = server.scrape();
    expect(&body, error, "5");
    expect(&body, "gufo_embedding_requests_in_flight", "0");
    // A runner that reports no wait adds no observations.
    expect(&body, "gufo_embedding_queue_seconds_count", "0");

    // A reported wait is observed whatever the status.
    *server.controls.queue_ms.lock().expect("queue_ms") = Some(300.0);
    assert_eq!(server.embed(&[text("a")]), EmbeddingStatus::Ok);
    server.set_status(EmbeddingStatus::Failed);
    assert_eq!(server.embed(&[text("a")]), EmbeddingStatus::Failed);
    server.set_status(EmbeddingStatus::Ok);
    *server.controls.queue_ms.lock().expect("queue_ms") = None;
    let body = server.scrape();
    expect(&body, "gufo_embedding_queue_seconds_count", "2");
    expect(&body, "gufo_embedding_queue_seconds_bucket{le=\"0.25\"}", "0");
    expect(&body, "gufo_embedding_queue_seconds_bucket{le=\"0.5\"}", "2");

    let fast_before = bucket(&body, "0.01");
    let all_before = bucket(&body, "+Inf");
    server.controls.delay_ms.store(20, Ordering::SeqCst);
    assert_eq!(server.embed(&[text("a")]), EmbeddingStatus::Ok);
    server.controls.delay_ms.store(0, Ordering::SeqCst);
    let body = server.scrape();
    assert_eq!(bucket(&body, "0.01"), fast_before);
    assert_eq!(bucket(&body, "30"), bucket(&body, "+Inf"));
    assert_eq!(bucket(&body, "+Inf"), all_before + 1);

    server.set_status(EmbeddingStatus::DeviceLost);
    assert_eq!(server.embed(&[text("a")]), EmbeddingStatus::DeviceLost);
    assert_eq!(server.embed(&[text("a")]), EmbeddingStatus::DeviceLost);
    let body = server.scrape();
    expect(&body, "gufo_embedding_requests_total{status=\"device_lost\"}", "2");
    expect(&body, "gufo_device_lost_total", "1");
    expect(&body, "gufo_embedding_requests_in_flight", "0");
    assert!(!body.contains("llamacpp:"));
}
