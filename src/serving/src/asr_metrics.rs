//! `/metrics` of an ASR server (`src/serving/audio/asr_metrics.hpp`): the
//! service's own registry, recorded where transcriptions and realtime
//! sessions reach the service, so the HTTP and WebSocket paths count alike.

use std::sync::Arc;
use std::time::Instant;

use gufo_ext_asr::{
    LiveTranscription, TextDelta, TranscriptionResult, TranscriptionSegment, TranscriptionWord,
};

use crate::metrics::{Counter, FloatCounter, Histogram, IntGauge, Metrics};

/// The gauge and counter of one kind of realtime session.
pub struct Sessions {
    open: IntGauge,
    opened: Counter,
}

/// `AsrMetrics`.
pub struct AsrMetrics {
    pub registry: Metrics,
    ok: Counter,
    error: Counter,
    cancelled: Counter,
    invalid: Counter,
    batch_audio_seconds: FloatCounter,
    live_audio_seconds: FloatCounter,
    request_seconds: Histogram,
    queue_seconds: Histogram,
    real_time_factor: Histogram,
    in_flight: IntGauge,
    pub live_sessions: Sessions,
    /// Voice conversations, which this server does not hold: registered as
    /// in Gufo, always zero.
    pub voice_sessions: Sessions,
}

const REQUEST_SECONDS: [f64; 12] =
    [0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 20.0, 30.0, 60.0, 120.0];
/// As `gufo_request_queue_seconds`: a request can wait behind long uploads.
const QUEUE_SECONDS: [f64; 16] = [
    0.001, 0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0, 120.0, 300.0, 600.0, 1200.0,
];
const REAL_TIME_FACTOR: [f64; 8] = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0];

impl AsrMetrics {
    pub fn new() -> Self {
        let registry = Metrics::default();
        let requests =
            registry.counter_family("gufo_asr_requests_total", "Transcription requests by outcome");
        let status = |status: &str| requests.add(&[("status", status)]);
        let (ok, error, cancelled, invalid) =
            (status("ok"), status("error"), status("cancelled"), status("invalid"));
        let audio = registry.float_counter_family(
            "gufo_asr_audio_seconds_total",
            "Seconds of audio transcribed, by request kind",
        );
        let batch_audio_seconds = audio.add(&[("kind", "batch")]);
        let live_audio_seconds = audio.add(&[("kind", "live")]);
        let request_seconds = registry.histogram(
            "gufo_asr_request_seconds",
            "Wall seconds from admission to the end of a transcription request, including time \
             queued behind other requests",
            &REQUEST_SECONDS,
        );
        let queue_seconds = registry.histogram(
            "gufo_asr_queue_seconds",
            "Seconds a transcription request spent blocked behind other requests inside the \
             runner, summed over every wait including those between its chunks; observed only \
             when the runner reports it",
            &QUEUE_SECONDS,
        );
        let real_time_factor = registry.histogram(
            "gufo_asr_real_time_factor",
            "Processing seconds per second of audio in successful requests, from the runner's \
             own timing less its queue wait, or wall time when it reports none",
            &REAL_TIME_FACTOR,
        );
        let in_flight = registry.int_gauge(
            "gufo_asr_requests_in_flight",
            "Transcription requests admitted and not finished",
        );
        let live_open =
            registry.int_gauge("gufo_asr_live_sessions", "Open live transcription sessions");
        let voice_open =
            registry.int_gauge("gufo_asr_voice_sessions", "Open voice conversation sessions");
        let opened =
            registry.counter_family("gufo_asr_sessions_total", "Realtime sessions opened, by kind");
        let live_sessions = Sessions { open: live_open, opened: opened.add(&[("kind", "live")]) };
        let voice_sessions =
            Sessions { open: voice_open, opened: opened.add(&[("kind", "voice")]) };
        Self {
            registry,
            ok,
            error,
            cancelled,
            invalid,
            batch_audio_seconds,
            live_audio_seconds,
            request_seconds,
            queue_seconds,
            real_time_factor,
            in_flight,
            live_sessions,
            voice_sessions,
        }
    }
}

impl Default for AsrMetrics {
    fn default() -> Self {
        Self::new()
    }
}

/// One transcription from admission to its end (`AsrRequestScope`): in
/// flight while it lives, then counted by its outcome, an error unless told
/// otherwise; a success adds its audio and real-time factor.
pub struct AsrRequestScope<'a> {
    metrics: &'a AsrMetrics,
    outcome: &'a Counter,
    start: Instant,
    audio_seconds: f64,
    processing_seconds: Option<f64>,
    queue_seconds: Option<f64>,
}

impl<'a> AsrRequestScope<'a> {
    pub fn new(metrics: &'a AsrMetrics) -> Self {
        metrics.in_flight.add(1);
        Self {
            metrics,
            outcome: &metrics.error,
            start: Instant::now(),
            audio_seconds: 0.0,
            processing_seconds: None,
            queue_seconds: None,
        }
    }

    /// Records the runner's reported queue wait, whatever the outcome.
    pub fn reported(&mut self, queue_ms: Option<f64>) {
        if let Some(queue_ms) = queue_ms.filter(|ms| *ms >= 0.0) {
            self.queue_seconds = Some(queue_ms / 1000.0);
        }
    }

    pub fn succeeded(&mut self, result: &TranscriptionResult) {
        self.outcome = &self.metrics.ok;
        // The runner's total includes its queue wait, which is not
        // processing.
        if result.timings.total_ms > 0.0 {
            let queue_ms = result.timings.queue_ms.unwrap_or(0.0).max(0.0);
            self.processing_seconds = Some((result.timings.total_ms - queue_ms).max(0.0) / 1000.0);
        }
        if result.sample_rate != 0 {
            self.audio_seconds = result.audio_samples as f64 / f64::from(result.sample_rate);
        }
    }

    pub fn cancelled(&mut self) {
        self.outcome = &self.metrics.cancelled;
    }

    /// A failure the caller's audio or request fields caused
    /// (`InvalidInput`, Gufo #2147).
    pub fn invalid_input(&mut self) {
        self.outcome = &self.metrics.invalid;
    }
}

impl Drop for AsrRequestScope<'_> {
    fn drop(&mut self) {
        let seconds = self.start.elapsed().as_secs_f64();
        self.metrics.in_flight.add(-1);
        self.outcome.add(1);
        self.metrics.request_seconds.observe(seconds);
        if let Some(queue_seconds) = self.queue_seconds {
            self.metrics.queue_seconds.observe(queue_seconds);
        }
        if self.audio_seconds > 0.0 {
            self.metrics.batch_audio_seconds.add(self.audio_seconds);
            self.metrics
                .real_time_factor
                .observe(self.processing_seconds.unwrap_or(seconds) / self.audio_seconds);
        }
    }
}

/// An open realtime session (`AsrSessionScope`): counted when opened, in the
/// open gauge until dropped, even after its service.
pub struct AsrSessionScope {
    metrics: Arc<AsrMetrics>,
    voice: bool,
}

impl AsrSessionScope {
    fn sessions(&self) -> &Sessions {
        if self.voice { &self.metrics.voice_sessions } else { &self.metrics.live_sessions }
    }

    pub fn live(metrics: Arc<AsrMetrics>) -> Self {
        let scope = Self { metrics, voice: false };
        scope.sessions().opened.add(1);
        scope.sessions().open.add(1);
        scope
    }
}

impl Drop for AsrSessionScope {
    fn drop(&mut self) {
        self.sessions().open.add(-1);
    }
}

/// A live transcription that counts its session and the audio it
/// transcribes (`MeteredLiveTranscription`).
pub struct MeteredLiveTranscription<'a> {
    scope: AsrSessionScope,
    rate: u32,
    inner: Box<dyn LiveTranscription + 'a>,
}

impl<'a> MeteredLiveTranscription<'a> {
    pub fn new(
        inner: Box<dyn LiveTranscription + 'a>,
        metrics: Arc<AsrMetrics>,
        rate: u32,
    ) -> Self {
        Self { scope: AsrSessionScope::live(metrics), rate, inner }
    }
}

impl LiveTranscription for MeteredLiveTranscription<'_> {
    fn push(&mut self, samples: &[f32], on_text: TextDelta<'_>) -> Result<bool, String> {
        let pushed = self.inner.push(samples, on_text);
        if pushed == Ok(true) && self.rate != 0 {
            self.scope.metrics.live_audio_seconds.add(samples.len() as f64 / f64::from(self.rate));
        }
        pushed
    }

    fn finish(&mut self, on_text: TextDelta<'_>) -> Result<bool, String> {
        self.inner.finish(on_text)
    }

    fn text(&self) -> &str {
        self.inner.text()
    }

    fn timed(&self) -> (Vec<TranscriptionWord>, Vec<TranscriptionSegment>) {
        self.inner.timed()
    }
}
