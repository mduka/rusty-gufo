//! Port of Gufo 0.39.0's `tests/serving/audio/asr_metrics_test.cpp`: an ASR
//! server's `/metrics` counts every transcription that reaches the service by
//! outcome, its audio, latency and real-time factor, and the live sessions
//! it opens. Voice conversations are not served here, so their gauges stay
//! zero; a live session borrows its service, so the orphaned-session case
//! cannot arise.

mod common;
mod metrics_scrape;

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use gufo_serve::asr_model::{
    LiveTranscription, TextDelta, TranscriptionError, TranscriptionRequest, TranscriptionResult,
};
use gufo_serve::asr_service::{AsrService, AsrServiceOptions};
use gufo_serve::http::server::HttpServices;

use common::Semaphore;
use metrics_scrape::{ServiceServer, expect, sample};

const OK: u8 = 0;
const ERROR: u8 = 1;
const BLOCK: u8 = 2;
const THROW: u8 = 3;
const INVALID: u8 = 4;

struct FakeLive(String);

impl LiveTranscription for FakeLive {
    fn push(&mut self, _: &[f32], _: TextDelta<'_>) -> Result<bool, String> {
        Ok(true)
    }

    fn finish(&mut self, _: TextDelta<'_>) -> Result<bool, String> {
        Ok(true)
    }

    fn text(&self) -> &str {
        &self.0
    }
}

/// What the fake runner does next.
#[derive(Default)]
struct Controls {
    mode: AtomicU8,
    delay_ms: AtomicU64,
    processing_ms: AtomicU64,
    entered: AtomicUsize,
    release: Semaphore,
    refuse_sessions: AtomicBool,
}

struct AsrServer {
    controls: Arc<Controls>,
    service: Arc<AsrService>,
    server: ServiceServer,
}

impl AsrServer {
    fn new() -> Self {
        let controls = Arc::new(Controls::default());
        let c = controls.clone();
        let runner = move |_: &TranscriptionRequest,
                           _: Option<&mut dyn FnMut(&str) -> bool>,
                           is_cancelled: &dyn Fn() -> bool| {
            if c.mode.load(Ordering::SeqCst) == BLOCK {
                c.entered.fetch_add(1, Ordering::SeqCst);
                c.release.acquire();
            }
            std::thread::sleep(Duration::from_millis(c.delay_ms.load(Ordering::SeqCst)));
            let mode = c.mode.load(Ordering::SeqCst);
            assert!(mode != THROW, "injected throw");
            if mode == INVALID {
                return Err(TranscriptionError {
                    message: "undecodable".into(),
                    invalid_audio: true,
                });
            }
            if mode == ERROR || is_cancelled() {
                return Err("injected".into());
            }
            let mut result = TranscriptionResult {
                audio_samples: 32000,
                sample_rate: 16000,
                ..TranscriptionResult::default()
            };
            result.timings.total_ms = c.processing_ms.load(Ordering::SeqCst) as f64;
            Ok(result)
        };
        let live_controls = controls.clone();
        let live = move |_: u32| -> Result<Box<dyn LiveTranscription>, String> {
            if live_controls.refuse_sessions.load(Ordering::SeqCst) {
                return Err("refused".into());
            }
            Ok(Box::new(FakeLive(String::new())))
        };
        let service = Arc::new(AsrService::new(AsrServiceOptions {
            validate_model: false,
            model_id: "asr-test".into(),
            runner: Some(Box::new(runner)),
            live: Some(Box::new(live)),
            ..AsrServiceOptions::default()
        }));
        let server = ServiceServer::new(HttpServices {
            asr: Some(service.clone()),
            ..HttpServices::default()
        });
        Self { controls, service, server }
    }

    fn transcribe_cancelled(&self, cancelled: bool) -> bool {
        self.service.transcribe(&TranscriptionRequest::default(), None, &move || cancelled).is_ok()
    }

    fn transcribe(&self) -> bool {
        self.transcribe_cancelled(false)
    }

    fn scrape(&self) -> String {
        self.server.scrape("/metrics")
    }

    fn set_mode(&self, mode: u8) {
        self.controls.mode.store(mode, Ordering::SeqCst);
    }

    /// The service admits a second request while the first holds the
    /// transcription gate, so the gauge reaches `count` with one runner call
    /// inside.
    fn wait_until_in_flight(&self, count: &str) {
        let deadline = Instant::now() + Duration::from_secs(5);
        while self.controls.entered.load(Ordering::SeqCst) < 1
            || sample(&self.scrape(), "gufo_asr_requests_in_flight") != count
        {
            assert!(Instant::now() < deadline);
            std::thread::sleep(Duration::from_millis(1));
        }
    }
}

fn bucket(body: &str, family: &str, bound: &str) -> u64 {
    sample(body, &format!("{family}_bucket{{le=\"{bound}\"}}")).parse().expect("bucket")
}

#[test]
fn asr_server_metrics() {
    let server = AsrServer::new();
    let ok = "gufo_asr_requests_total{status=\"ok\"}";
    let error = "gufo_asr_requests_total{status=\"error\"}";
    let batch = "gufo_asr_audio_seconds_total{kind=\"batch\"}";
    let live_seconds = "gufo_asr_audio_seconds_total{kind=\"live\"}";

    let fresh = server.scrape();
    expect(&fresh, ok, "0");
    expect(&fresh, "gufo_asr_requests_in_flight", "0");
    expect(&fresh, "gufo_asr_request_seconds_count", "0");
    expect(&fresh, "gufo_asr_live_sessions", "0");
    expect(&fresh, "gufo_asr_voice_sessions", "0");
    assert!(!fresh.contains("llamacpp:"));
    assert!(!fresh.contains("gufo_embedding_"));
    assert!(!fresh.contains("gufo_device_lost_total"));
    assert_eq!(server.server.scrape("/v1/metrics"), fresh);

    assert!(server.transcribe());
    assert!(server.transcribe());
    let body = server.scrape();
    expect(&body, ok, "2");
    expect(&body, batch, "4");
    expect(&body, "gufo_asr_request_seconds_count", "2");
    expect(&body, "gufo_asr_real_time_factor_count", "2");

    assert!(!server.transcribe_cancelled(true));
    server.set_mode(ERROR);
    assert!(!server.transcribe());
    let body = server.scrape();
    expect(&body, "gufo_asr_requests_total{status=\"cancelled\"}", "1");
    expect(&body, error, "1");
    expect(&body, ok, "2");
    expect(&body, batch, "4");
    expect(&body, "gufo_asr_request_seconds_count", "4");
    expect(&body, "gufo_asr_real_time_factor_count", "2");

    server.set_mode(INVALID);
    assert!(!server.transcribe());
    // A runner that panics, as Gufo's throws, ends as an error.
    server.set_mode(THROW);
    assert!(catch_unwind(AssertUnwindSafe(|| server.transcribe())).is_err());
    let body = server.scrape();
    expect(&body, "gufo_asr_requests_total{status=\"invalid\"}", "1");
    expect(&body, error, "2");
    expect(&body, "gufo_asr_requests_in_flight", "0");
    expect(&body, "gufo_asr_request_seconds_count", "6");
    expect(&body, "gufo_asr_real_time_factor_count", "2");

    server.set_mode(BLOCK);
    std::thread::scope(|scope| {
        let first = scope.spawn(|| assert!(server.transcribe()));
        let second = scope.spawn(|| assert!(server.transcribe()));
        server.wait_until_in_flight("2");
        server.set_mode(OK);
        server.controls.release.release_n(2);
        first.join().expect("first");
        second.join().expect("second");
    });
    let body = server.scrape();
    expect(&body, "gufo_asr_requests_in_flight", "0");
    expect(&body, ok, "4");

    let seconds = "gufo_asr_request_seconds";
    let factor = "gufo_asr_real_time_factor";
    let seconds_before = bucket(&body, seconds, "0.1");
    let factor_before = bucket(&body, factor, "0.2");
    let factor_half = bucket(&body, factor, "0.5");
    let seconds_all = bucket(&body, seconds, "+Inf");
    server.controls.delay_ms.store(120, Ordering::SeqCst);
    server.controls.processing_ms.store(500, Ordering::SeqCst);
    assert!(server.transcribe());
    server.controls.delay_ms.store(0, Ordering::SeqCst);
    let body = server.scrape();
    assert_eq!(bucket(&body, seconds, "0.1"), seconds_before);
    assert_eq!(bucket(&body, seconds, "+Inf"), seconds_all + 1);
    assert_eq!(bucket(&body, factor, "0.2"), factor_before);
    assert_eq!(bucket(&body, factor, "0.5"), factor_half + 1);

    let mut live = server.service.create_live_transcription(16000).expect("live");
    let samples = vec![0.0; 8000];
    assert_eq!(live.push(&samples, &mut |_| true), Ok(true));
    assert_eq!(live.push(&samples, &mut |_| true), Ok(true));
    let body = server.scrape();
    expect(&body, "gufo_asr_live_sessions", "1");
    expect(&body, "gufo_asr_voice_sessions", "0");
    expect(&body, "gufo_asr_sessions_total{kind=\"live\"}", "1");
    expect(&body, "gufo_asr_sessions_total{kind=\"voice\"}", "0");
    expect(&body, live_seconds, "1");

    drop(live);
    let body = server.scrape();
    expect(&body, "gufo_asr_live_sessions", "0");
    expect(&body, live_seconds, "1");

    server.controls.refuse_sessions.store(true, Ordering::SeqCst);
    assert!(server.service.create_live_transcription(16000).is_err());
    let body = server.scrape();
    expect(&body, "gufo_asr_sessions_total{kind=\"live\"}", "1");
    expect(&body, "gufo_asr_live_sessions", "0");
    assert!(!body.contains("llamacpp:"));
    assert!(!body.contains("gufo_embedding_"));
}
