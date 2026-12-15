//! End-to-end transcription, a port of `hip/transcription_runtime.cpp`
//! (Gufo v0.42.0, #1812): audio decoding, chunking by the context budget,
//! log-mel features, and one GPU worker that encodes each piece, prefills it
//! alone into a free decode slot and decodes up to eight pieces together,
//! from different requests, from one long recording or from live streams
//! ([`crate::live`]).
//!
//! Callers wait on their wave's condition variable, which the worker
//! notifies after every token, prefill and step; a caller checks its
//! cancellation on each of these wakes, where Gufo polls it every 5 ms.

use std::collections::VecDeque;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::thread::JoinHandle;
use std::time::Instant;

use gufo_core::cancellable_gate::CancellableGate;
use gufo_hip::{Placement, Stream};

use crate::audio::{self, LogMelFeatures, SAMPLE_RATE};
use crate::config::ModelConfig;
use crate::decoder::{DecoderTrace, MAX_BATCH_SLOTS, TextDecoder, is_stop_token};
use crate::encoder::{AudioEncoder, EncoderTrace};
use crate::prompt::{build_prompt, parse_transcription};
use crate::safetensors::Checkpoint;
use crate::tokenizer::Tokenizer;
use crate::weights::{SHARDS, Weights};
use gufo_core::utf8::{Utf8Decoder, lossy};

/// Waveform bytes that concurrent requests may hold while they wait for and
/// use decode slots (`kMaxQueuedAudioBytes`). Each request's log-mel
/// features stay below its waveform (128 floats per 160 samples), so the cap
/// also bounds their mel buffers. A request reserves once, before its first
/// wave, so a request that already streams text never fails because peers
/// arrived.
const MAX_QUEUED_AUDIO_BYTES: usize = 256 << 20;

/// Requests that prepare audio at the same time (the frontend gate of the
/// GPU runtime).
const FRONTEND_REQUESTS: usize = 4;

/// Live streams open at a time (`kMaxLiveSessions`); their pieces are
/// bounded by this instead of the queued audio.
pub const MAX_LIVE_SESSIONS: usize = 16;

const CANCELLED: &str = "Qwen3-ASR transcription cancelled";
pub(crate) const LIVE_CANCELLED: &str = "Qwen3-ASR live transcription cancelled";

/// The audio of a request: a recorded file (WAV, FLAC, MP3, Ogg, WebM or
/// M4A), or mono samples at 16 kHz.
pub enum Audio<'a> {
    Wav(&'a [u8]),
    Pcm16k(&'a [f32]),
}

pub struct Request<'a> {
    pub audio: Audio<'a>,
    /// Optional transcription context (names, terms), part of the system turn.
    pub context: &'a str,
    /// Language name or ISO code; `None`, empty or `auto` detects it.
    pub language: Option<&'a str>,
    /// Generated-token limit per audio chunk.
    pub max_new_tokens: usize,
}

#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub struct Timings {
    pub decode_audio_ms: f64,
    pub feature_extraction_ms: f64,
    pub audio_encoder_ms: f64,
    /// Per wave of pieces, from the first piece's prefill to the last
    /// piece's end.
    pub text_decoder_ms: f64,
    /// Wall time of the call, including `queue_ms`.
    pub total_ms: f64,
    /// Time blocked behind other requests at the frontend admissions and
    /// before each wave's first piece started on the device.
    pub queue_ms: f64,
}

#[derive(Debug, Default, Clone, PartialEq)]
pub struct Transcription {
    /// Detected (or forced) languages, comma-separated when chunks differ.
    pub language: String,
    pub text: String,
    /// Raw decoded answers of all chunks, including language metadata.
    pub decoded: Vec<u8>,
    pub generated_ids: Vec<u32>,
    pub sample_rate: u32,
    pub audio_samples: usize,
    pub mel_frames: usize,
    pub audio_tokens: usize,
    pub prompt_tokens: usize,
    pub chunks: usize,
    pub timings: Timings,
}

/// A failed transcription: a human-readable message, and whether the
/// request's audio could not be decoded (`TranscriptionResult::invalid_audio`):
/// then the caller's input, not the model, is at fault.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct TranscribeError {
    pub message: String,
    pub invalid_audio: bool,
    /// The time [`Transcriber::transcribe`] waited behind other requests
    /// before it failed, as [`Timings::queue_ms`].
    pub queue_ms: Option<f64>,
}

impl From<String> for TranscribeError {
    fn from(message: String) -> Self {
        Self { message, invalid_audio: false, queue_ms: None }
    }
}

impl From<&str> for TranscribeError {
    fn from(message: &str) -> Self {
        message.to_string().into()
    }
}

impl From<TranscribeError> for String {
    fn from(error: TranscribeError) -> Self {
        error.message
    }
}

impl std::fmt::Display for TranscribeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for TranscribeError {}

/// Device weights, encoder and decoder state on one stream.
struct Device {
    weights: Weights,
    encoder: AudioEncoder,
    decoder: TextDecoder,
    // Declared last: dropped after every buffer of the stream.
    stream: Stream,
}

/// The progress of one piece (`ChunkJob`'s guarded fields).
#[derive(Default)]
struct JobState {
    generated: Vec<u32>,
    audio_tokens: usize,
    encoder_ms: f64,
    started_at: Option<Instant>,
    decode_started_at: Option<Instant>,
    finished_at: Option<Instant>,
    /// `Some` once finished: the piece's outcome.
    outcome: Option<Result<(), String>>,
}

/// The pieces a caller submitted together, which share the caller's wait
/// (`WaveSync`).
struct Wave {
    state: Mutex<Vec<JobState>>,
    progress: Condvar,
}

impl Wave {
    fn new(jobs: usize) -> Arc<Self> {
        let state = (0..jobs).map(|_| JobState::default()).collect();
        Arc::new(Self { state: Mutex::new(state), progress: Condvar::new() })
    }

    fn lock(&self) -> MutexGuard<'_, Vec<JobState>> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Wakes the caller, which re-checks its progress and cancellation.
    fn nudge(&self) {
        self.progress.notify_all();
    }
}

/// One piece of a recording on its way through the worker (`ChunkJob`).
struct ChunkJob {
    features: LogMelFeatures,
    prompt: Vec<u32>,
    expected_audio_tokens: usize,
    max_new_tokens: usize,
    /// A live pass's previous hypothesis, verified in the prefill.
    drafts: Vec<u32>,
    cancel: AtomicBool,
    wave: Arc<Wave>,
    /// This piece's entry in the wave's state.
    index: usize,
}

impl ChunkJob {
    fn cancelled(&self) -> bool {
        self.cancel.load(Ordering::Acquire)
    }

    /// Records the outcome and wakes the caller (`FinishJob`).
    fn finish(&self, outcome: Result<(), String>) {
        {
            let mut state = self.wave.lock();
            let entry = &mut state[self.index];
            entry.outcome = Some(outcome);
            entry.finished_at = Some(Instant::now());
        }
        self.wave.nudge();
    }
}

/// A piece in a decode slot and the token it continues from (`ActiveSlot`).
struct Active {
    job: Arc<ChunkJob>,
    last_token: u32,
}

/// The worker's queue (`pending_jobs`, `stopping`).
#[derive(Default)]
struct Queue {
    pending: VecDeque<Arc<ChunkJob>>,
    stopping: bool,
    /// Set when the last live stream closed: an idle worker frees what it
    /// kept for live passes.
    release: bool,
}

/// What the callers and the worker share.
struct Shared {
    config: ModelConfig,
    tokenizer: Tokenizer,
    capacity: usize,
    frontend_gate: CancellableGate,
    device: Mutex<Device>,
    queue: Mutex<Queue>,
    work: Condvar,
    queued_audio_bytes: AtomicUsize,
    live_sessions: AtomicUsize,
    peak_decode_batch: AtomicUsize,
    /// The shards stay mapped like the C++ runtime's, their resident pages
    /// released once the weights are on the device.
    _checkpoint: Checkpoint,
}

/// Loaded model: tokenizer, the device and its worker. Requests may come
/// from several threads: up to four prepare audio at a time, and their
/// pieces take decode slots in arrival order, so a long recording batches
/// its own pieces and shares the device with shorter requests.
pub struct Transcriber {
    shared: Arc<Shared>,
    worker: Option<JoinHandle<()>>,
}

fn milliseconds(since: Instant) -> f64 {
    since.elapsed().as_secs_f64() * 1e3
}

fn between(begin: Instant, end: Instant) -> f64 {
    end.saturating_duration_since(begin).as_secs_f64() * 1e3
}

const ISO_NAMES: [(&str, &str); 30] = [
    ("zh", "Chinese"),
    ("en", "English"),
    ("yue", "Cantonese"),
    ("ar", "Arabic"),
    ("de", "German"),
    ("fr", "French"),
    ("es", "Spanish"),
    ("pt", "Portuguese"),
    ("id", "Indonesian"),
    ("it", "Italian"),
    ("ko", "Korean"),
    ("ru", "Russian"),
    ("th", "Thai"),
    ("vi", "Vietnamese"),
    ("ja", "Japanese"),
    ("tr", "Turkish"),
    ("hi", "Hindi"),
    ("ms", "Malay"),
    ("nl", "Dutch"),
    ("sv", "Swedish"),
    ("da", "Danish"),
    ("fi", "Finnish"),
    ("pl", "Polish"),
    ("cs", "Czech"),
    ("fil", "Filipino"),
    ("fa", "Persian"),
    ("el", "Greek"),
    ("ro", "Romanian"),
    ("hu", "Hungarian"),
    ("mk", "Macedonian"),
];

/// The model's name for a requested language; `None` detects it.
pub fn normalize_language(
    requested: Option<&str>,
    supported: &[String],
) -> Result<Option<String>, String> {
    let Some(requested) = requested.filter(|r| !r.is_empty()) else {
        return Ok(None);
    };
    let lower = requested.to_ascii_lowercase();
    if lower == "auto" {
        return Ok(None);
    }
    if let Some((_, name)) = ISO_NAMES.iter().find(|(code, _)| *code == lower) {
        return Ok(Some((*name).to_string()));
    }
    supported
        .iter()
        .find(|language| language.to_ascii_lowercase() == lower)
        .map(|language| Some(language.clone()))
        .ok_or_else(|| format!("Qwen3-ASR language is unsupported: {requested}"))
}

/// A reservation against [`MAX_QUEUED_AUDIO_BYTES`] (`AudioMemoryLease`).
struct AudioLease<'a> {
    shared: &'a Shared,
    bytes: usize,
}

impl Drop for AudioLease<'_> {
    fn drop(&mut self) {
        self.shared.queued_audio_bytes.fetch_sub(self.bytes, Ordering::AcqRel);
    }
}

/// An open live stream, one of [`MAX_LIVE_SESSIONS`] (`LiveSessionLease`).
pub(crate) struct LiveLease<'a> {
    shared: &'a Shared,
}

impl Drop for LiveLease<'_> {
    fn drop(&mut self) {
        self.shared.release_live_session();
    }
}

/// Cancels a wave's pieces unless it completed, whatever ends the caller's
/// wait (`WaveGuard`).
struct WaveGuard<'a> {
    shared: &'a Shared,
    jobs: &'a [Arc<ChunkJob>],
    completed: bool,
}

impl Drop for WaveGuard<'_> {
    fn drop(&mut self) {
        if !self.completed {
            self.shared.cancel_wave(self.jobs);
        }
    }
}

impl Shared {
    fn device(&self) -> MutexGuard<'_, Device> {
        self.device.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn queue(&self) -> MutexGuard<'_, Queue> {
        self.queue.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// `ReserveAudioMemory`: a lone caller is always admitted, so a valid
    /// large recording never fails on its own.
    fn reserve_audio(&self, bytes: usize) -> Result<Option<AudioLease<'_>>, String> {
        if bytes == 0 {
            return Ok(None);
        }
        let mut current = self.queued_audio_bytes.load(Ordering::Acquire);
        loop {
            if current != 0
                && (bytes > MAX_QUEUED_AUDIO_BYTES || current > MAX_QUEUED_AUDIO_BYTES - bytes)
            {
                return Err("Qwen3-ASR queued audio memory limit exceeded".into());
            }
            match self.queued_audio_bytes.compare_exchange_weak(
                current,
                current + bytes,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return Ok(Some(AudioLease { shared: self, bytes })),
                Err(actual) => current = actual,
            }
        }
    }

    /// `TryAcquireLiveSession`.
    fn try_acquire_live_session(&self) -> bool {
        let mut current = self.live_sessions.load(Ordering::Acquire);
        while current < MAX_LIVE_SESSIONS {
            match self.live_sessions.compare_exchange_weak(
                current,
                current + 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return true,
                Err(actual) => current = actual,
            }
        }
        false
    }

    /// `ReleaseLiveSession`: once the last stream closed, an idle worker
    /// frees the batched logits it kept for live passes.
    fn release_live_session(&self) {
        if self.live_sessions.fetch_sub(1, Ordering::AcqRel) == 1 {
            self.queue().release = true;
            self.work.notify_one();
        }
    }

    fn record_decode_batch(&self, batch: usize) {
        self.peak_decode_batch.fetch_max(batch, Ordering::Relaxed);
    }

    fn enqueue(&self, jobs: &[Arc<ChunkJob>]) {
        self.queue().pending.extend(jobs.iter().cloned());
        self.work.notify_one();
    }

    /// `CancelWave`: stops the pieces; those still queued finish now.
    fn cancel_wave(&self, jobs: &[Arc<ChunkJob>]) {
        for job in jobs {
            job.cancel.store(true, Ordering::Release);
        }
        let dequeued: Vec<Arc<ChunkJob>> = {
            let mut queue = self.queue();
            let mut dequeued = Vec::new();
            queue.pending.retain(|pending| {
                let ours = jobs.iter().any(|job| Arc::ptr_eq(job, pending));
                if ours {
                    dequeued.push(pending.clone());
                }
                !ours
            });
            dequeued
        };
        for job in dequeued {
            job.finish(Err(CANCELLED.into()));
        }
        self.work.notify_one();
    }

    /// `WorkerLoop`: runs the batch loop; a failure or panic that escapes it
    /// fails the pieces it holds, frees the extra slots and starts over.
    fn worker(&self) {
        let mut active: Vec<Option<Active>> = (0..MAX_BATCH_SLOTS).map(|_| None).collect();
        loop {
            let failure = match catch_unwind(AssertUnwindSafe(|| self.run_batches(&mut active))) {
                Ok(Ok(())) => return,
                Ok(Err(message)) => message,
                Err(_) => "Qwen3-ASR batch worker failed".to_string(),
            };
            for entry in &mut active {
                if let Some(entry) = entry.take() {
                    entry.job.finish(Err(failure.clone()));
                }
            }
            // A failed device keeps the slots for the next idle release; the
            // worker stays to fail the requests that follow.
            let _ = catch_unwind(AssertUnwindSafe(|| {
                self.device().decoder.release_extra_slots(true);
            }));
        }
    }

    /// Wakes every caller with a piece in a slot or in the queue, so it
    /// checks its cancellation.
    fn nudge_waiters(&self, active: &[Option<Active>]) {
        for entry in active.iter().flatten() {
            entry.job.wave.nudge();
        }
        for job in &self.queue().pending {
            job.wave.nudge();
        }
    }

    /// `RunWorkerBatches`.
    fn run_batches(&self, active: &mut [Option<Active>]) -> Result<(), String> {
        loop {
            let busy = active.iter().any(Option::is_some);
            {
                let mut queue = self.queue();
                if !busy && queue.pending.is_empty() && !queue.stopping {
                    queue.release = false;
                    drop(queue);
                    let live = self.live_sessions.load(Ordering::Acquire);
                    self.device().decoder.release_extra_slots(live == 0);
                    queue = self.queue();
                }
                while !(queue.stopping || !queue.pending.is_empty() || busy || queue.release) {
                    queue = self.work.wait(queue).unwrap_or_else(PoisonError::into_inner);
                }
                if queue.stopping && queue.pending.is_empty() && !busy {
                    return Ok(());
                }
                if queue.release && !busy && queue.pending.is_empty() {
                    continue;
                }
            }

            let mut device = self.device();
            // Admit pending pieces into free slots; check again after each
            // round of prefills, so peers that arrived meanwhile join the
            // same decode batch.
            while active.iter().any(Option::is_none) && self.admit(&mut device, active) {}
            if active.iter().all(Option::is_none) {
                continue;
            }

            let Device { weights, decoder, stream, .. } = &mut *device;
            let mut slots = Vec::with_capacity(MAX_BATCH_SLOTS);
            let mut inputs = Vec::with_capacity(MAX_BATCH_SLOTS);
            for (slot, entry) in active.iter_mut().enumerate() {
                let Some(current) = entry else { continue };
                if current.job.cancelled() {
                    current.job.finish(Err(CANCELLED.into()));
                    *entry = None;
                    continue;
                }
                if let Err(error) = decoder.reserve_decode_slot(stream, slot) {
                    current.job.finish(Err(error));
                    *entry = None;
                    continue;
                }
                slots.push(slot);
                inputs.push(current.last_token);
            }
            if slots.is_empty() {
                continue;
            }
            self.record_decode_batch(slots.len());
            match decoder.decode_step(stream, &weights.decoder, &slots, &inputs) {
                Err(error) => {
                    for &slot in &slots {
                        if let Some(entry) = active[slot].take() {
                            entry.job.finish(Err(error.clone()));
                        }
                    }
                }
                Ok(next) => {
                    let vocab = decoder.vocab_size();
                    for (&slot, &token) in slots.iter().zip(&next) {
                        let Some(entry) = active[slot].as_mut() else { continue };
                        if token >= vocab {
                            entry
                                .job
                                .finish(Err("Qwen3-ASR decoder produced non-finite logits".into()));
                            active[slot] = None;
                            continue;
                        }
                        let done = {
                            let mut state = entry.job.wave.lock();
                            let progress = &mut state[entry.job.index];
                            progress.generated.push(token);
                            let done = is_stop_token(token)
                                || progress.generated.len() >= entry.job.max_new_tokens;
                            if done {
                                progress.outcome = Some(Ok(()));
                                progress.finished_at = Some(Instant::now());
                            }
                            done
                        };
                        if done {
                            entry.job.wave.nudge();
                            active[slot] = None;
                        } else {
                            entry.last_token = token;
                        }
                    }
                }
            }
            drop(device);
            self.nudge_waiters(active);
        }
    }

    /// `admit_pending`: moves queued pieces into free slots and prefills each
    /// alone; false when none was admitted.
    fn admit(&self, device: &mut Device, active: &mut [Option<Active>]) -> bool {
        let mut admitted = Vec::new();
        {
            let mut queue = self.queue();
            while let Some(slot) = active.iter().position(Option::is_none) {
                let Some(job) = queue.pending.pop_front() else { break };
                if job.cancelled() {
                    job.finish(Err(CANCELLED.into()));
                    continue;
                }
                active[slot] = Some(Active { job: job.clone(), last_token: 0 });
                admitted.push((slot, job));
            }
        }
        // Each admitted piece prefills its own slot: a prefill over several
        // prompts changes the GEMM shapes and with them the rounding, so a
        // piece's text would depend on its batch peers.
        for (slot, job) in &admitted {
            match self.prefill(device, *slot, job) {
                Ok(Some(last_token)) => {
                    if let Some(entry) = active[*slot].as_mut() {
                        entry.last_token = last_token;
                    }
                }
                Ok(None) => active[*slot] = None,
                Err(error) => {
                    job.finish(Err(error));
                    active[*slot] = None;
                }
            }
            job.wave.nudge();
        }
        !admitted.is_empty()
    }

    /// `run_direct`: encodes a piece and prefills `slot`; the token to
    /// decode from, or `None` when the piece is already done.
    fn prefill(
        &self,
        device: &mut Device,
        slot: usize,
        job: &ChunkJob,
    ) -> Result<Option<u32>, String> {
        if job.cancelled() {
            return Err(CANCELLED.into());
        }
        let check = || if job.cancelled() { Err(CANCELLED.to_string()) } else { Ok(()) };
        job.wave.lock()[job.index].started_at = Some(Instant::now());
        let Device { weights, encoder, decoder, stream } = device;
        let begin = Instant::now();
        let (audio, tokens) = encoder.encode(
            stream,
            &weights.encoder,
            &job.features.values,
            job.features.frames,
            &check,
            None,
        )?;
        let encoder_ms = milliseconds(begin);
        if tokens != job.expected_audio_tokens {
            return Err("Qwen3-ASR audio frontend token count is inconsistent".into());
        }
        check()?;
        let decode_begin = Instant::now();
        let mut initial = Vec::new();
        if job.drafts.is_empty() {
            let first = decoder
                .prefill_slot(stream, &weights.decoder, slot, &job.prompt, audio, tokens, &check)?
                .ok_or("Qwen3-ASR decoder produced non-finite prefill logits")?;
            initial.push(first);
        } else {
            // The drafts greedy decoding of this audio repeats are taken
            // as generated; decoding continues after them.
            let verified = decoder.prefill_and_verify(
                stream,
                &weights.decoder,
                slot,
                &job.prompt,
                audio,
                tokens,
                &job.drafts,
                &check,
            )?;
            let take = verified.accepted.min(job.max_new_tokens);
            initial.extend_from_slice(&job.drafts[..take]);
            if initial.len() < job.max_new_tokens {
                initial.push(verified.next_token);
            }
        }
        let last = *initial.last().ok_or("Qwen3-ASR live pass has no output budget")?;
        let done = is_stop_token(last) || initial.len() >= job.max_new_tokens;
        let mut state = job.wave.lock();
        let progress = &mut state[job.index];
        progress.audio_tokens = tokens;
        progress.encoder_ms = encoder_ms;
        progress.decode_started_at = Some(decode_begin);
        progress.generated.extend_from_slice(&initial);
        if done {
            progress.outcome = Some(Ok(()));
            progress.finished_at = Some(Instant::now());
            return Ok(None);
        }
        Ok(Some(last))
    }
}

impl Transcriber {
    /// Loads the checkpoint in `model_root` for prompts plus generated tokens
    /// of up to `capacity` tokens per chunk.
    pub fn load(model_root: &Path, capacity: usize) -> Result<Self, String> {
        Self::load_with(model_root, capacity, Placement::DirectCopy)
    }

    pub fn load_with(
        model_root: &Path,
        capacity: usize,
        placement: Placement,
    ) -> Result<Self, String> {
        if capacity < 32 {
            return Err("Qwen3-ASR context capacity must be at least 32 tokens".into());
        }
        // Any unreadable or other checkpoint gets the C++ message.
        let config = ModelConfig::load(model_root)
            .ok()
            .filter(ModelConfig::is_supported)
            .ok_or("Qwen3-ASR runtime requires the supported 1.7B checkpoint")?;
        let shared = std::thread::scope(|scope| {
            let tokenizer = scope.spawn(|| Tokenizer::load(model_root));
            let stream = Stream::new().map_err(|e| format!("Qwen3-ASR stream: {e}"))?;
            let checkpoint = Checkpoint::open(model_root, &SHARDS)?;
            let weights = Weights::load(&stream, &checkpoint, &config, placement)?;
            // Complete the derived weight work before dropping the host pages;
            // a mapping the device reads (`Placement::Map`) keeps them.
            stream
                .synchronize()
                .map_err(|e| format!("hipStreamSynchronize Qwen3-ASR weights: {e}"))?;
            for file in checkpoint.files() {
                file.release_pages();
            }
            let encoder = AudioEncoder::new(&stream)?;
            let decoder = TextDecoder::new(&stream, &config.text, &weights.decoder, capacity)?;
            let tokenizer = tokenizer
                .join()
                .map_err(|_| "Qwen3-ASR tokenizer thread panicked".to_string())??;
            let frontend_gate =
                CancellableGate::new(FRONTEND_REQUESTS).map_err(|e| e.message().to_string())?;
            Ok::<_, String>(Shared {
                config,
                tokenizer,
                capacity,
                frontend_gate,
                device: Mutex::new(Device { weights, encoder, decoder, stream }),
                queue: Mutex::default(),
                work: Condvar::new(),
                queued_audio_bytes: AtomicUsize::new(0),
                live_sessions: AtomicUsize::new(0),
                peak_decode_batch: AtomicUsize::new(0),
                _checkpoint: checkpoint,
            })
        })?;
        let shared = Arc::new(shared);
        let worker = {
            let shared = shared.clone();
            std::thread::Builder::new()
                .name("qwen3-asr-gpu".into())
                .spawn(move || shared.worker())
                .map_err(|e| format!("Qwen3-ASR worker thread: {e}"))?
        };
        Ok(Self { shared, worker: Some(worker) })
    }

    pub fn config(&self) -> &ModelConfig {
        &self.shared.config
    }

    pub fn tokenizer(&self) -> &Tokenizer {
        &self.shared.tokenizer
    }

    /// The largest number of pieces one decode step has advanced together
    /// (`PeakDecodeBatchSize`).
    pub fn peak_decode_batch(&self) -> usize {
        self.shared.peak_decode_batch.load(Ordering::Relaxed)
    }

    /// Transcribes `request`. `cancelled` is polled between phases, while
    /// queued and whenever the worker reports progress; `on_text` receives
    /// the cumulative transcript while tokens are generated and stops the
    /// request by returning `false`. The time spent waiting for the frontend
    /// and the device is reported on every outcome: [`Timings::queue_ms`],
    /// or [`TranscribeError::queue_ms`].
    pub fn transcribe(
        &self,
        request: &Request<'_>,
        cancelled: &dyn Fn() -> bool,
        on_text: Option<&mut dyn FnMut(&str) -> bool>,
    ) -> Result<Transcription, TranscribeError> {
        let mut queue_ms = 0.0;
        match self.transcribe_queued(request, cancelled, on_text, &mut queue_ms) {
            Ok(mut result) => {
                result.timings.queue_ms = queue_ms;
                Ok(result)
            }
            Err(mut error) => {
                error.queue_ms = Some(queue_ms);
                Err(error)
            }
        }
    }

    /// [`Self::transcribe`], adding the time blocked behind other requests
    /// to `queue_ms` as it goes.
    fn transcribe_queued(
        &self,
        request: &Request<'_>,
        cancelled: &dyn Fn() -> bool,
        mut on_text: Option<&mut dyn FnMut(&str) -> bool>,
        queue_ms: &mut f64,
    ) -> Result<Transcription, TranscribeError> {
        let shared = &*self.shared;
        let total = Instant::now();
        let check = || if cancelled() { Err(CANCELLED.to_string()) } else { Ok(()) };
        if request.max_new_tokens == 0 {
            return Err("Qwen3-ASR max_new_tokens must be positive".into());
        }
        let language = normalize_language(request.language, &shared.config.supported_languages)?;
        check()?;

        let mut result = Transcription::default();
        let decoded_waveform;
        let waveform: &[f32] = {
            let admission_begin = Instant::now();
            let admission = shared.frontend_gate.acquire(cancelled);
            *queue_ms += milliseconds(admission_begin);
            let _admission = admission?;
            let begin = Instant::now();
            let waveform: &[f32] = match request.audio {
                Audio::Wav(bytes) => {
                    let decoded = audio::decode_recording(bytes).map_err(|message| {
                        TranscribeError { message, invalid_audio: true, queue_ms: None }
                    })?;
                    decoded_waveform = audio::resample_mono_16k(&decoded)?;
                    &decoded_waveform
                }
                Audio::Pcm16k(samples) => samples,
            };
            if !waveform.iter().all(|s| s.is_finite()) {
                return Err("Qwen3-ASR PCM must be finite".into());
            }
            result.timings.decode_audio_ms = milliseconds(begin);
            waveform
        };
        result.audio_samples = waveform.len();
        let _waveform_lease = shared.reserve_audio(std::mem::size_of_val(waveform))?;
        check()?;

        let capacity = shared.capacity;
        let make_prompt = |tokens: usize| {
            build_prompt(&shared.tokenizer, request.context, language.as_deref(), tokens)
        };
        let overhead = make_prompt(1)?.len() - 1;
        if overhead >= capacity || request.max_new_tokens >= capacity - overhead {
            return Err("Qwen3-ASR context and output exceed capacity".into());
        }
        let budget = capacity - overhead - request.max_new_tokens;
        let chunks = audio::split_audio(waveform, audio::audio_samples_for_token_budget(budget))?;
        result.chunks = chunks.len();

        let mut previous_language = Vec::new();
        let mut text = Vec::new();
        let mut published = String::new();
        let mut languages: Vec<u8> = Vec::new();
        let tokenizer = &shared.tokenizer;
        let streaming = on_text.is_some();
        let mut emit_partial = |text: &[u8], ids: &[u32]| -> bool {
            let Some(callback) = on_text.as_deref_mut() else {
                return true;
            };
            let raw = tokenizer.decode(ids, true);
            // Automatic language metadata is not transcript text.
            if language.is_none() && find(&raw, b"<asr_text>").is_none() {
                return true;
            }
            let partial = parse_transcription(&raw, language.as_deref());
            let mut cumulative = text.to_vec();
            cumulative.extend_from_slice(&partial.text);
            let current = Utf8Decoder::default().push(&cumulative, false);
            if current == published {
                return true;
            }
            published = current;
            callback(&published)
        };

        // Pieces go to the worker in waves of up to eight, so a long
        // recording batches its own pieces while its text streams in order
        // and peers keep their place in the queue.
        for wave_chunks in chunks.chunks(MAX_BATCH_SLOTS) {
            check()?;
            let wave = Wave::new(wave_chunks.len());
            let mut jobs = Vec::with_capacity(wave_chunks.len());
            {
                let admission_begin = Instant::now();
                let admission = shared.frontend_gate.acquire(cancelled);
                *queue_ms += milliseconds(admission_begin);
                let _admission = admission?;
                for (index, chunk) in wave_chunks.iter().enumerate() {
                    check()?;
                    let mut chunk_waveform = &waveform[chunk.offset..chunk.offset + chunk.samples];
                    // Short tails of a split recording are padded like
                    // upstream does.
                    let padded;
                    if chunks.len() > 1 && chunk.samples < SAMPLE_RATE as usize / 2 {
                        let mut samples = chunk_waveform.to_vec();
                        samples.resize(SAMPLE_RATE as usize / 2, 0.0);
                        padded = samples;
                        chunk_waveform = &padded;
                    }
                    let begin = Instant::now();
                    let features = audio::log_mel_features(chunk_waveform)?;
                    result.timings.feature_extraction_ms += milliseconds(begin);
                    result.mel_frames += features.frames;
                    let expected = audio::audio_embedding_token_count(features.frames)?;
                    let prompt = make_prompt(expected)?;
                    if prompt.len() > capacity || request.max_new_tokens > capacity - prompt.len() {
                        return Err("Qwen3-ASR audio chunk exceeds context capacity".into());
                    }
                    result.prompt_tokens += prompt.len();
                    jobs.push(Arc::new(ChunkJob {
                        features,
                        prompt,
                        expected_audio_tokens: expected,
                        max_new_tokens: request.max_new_tokens,
                        drafts: Vec::new(),
                        cancel: AtomicBool::new(false),
                        wave: wave.clone(),
                        index,
                    }));
                }
            }

            let submitted = Instant::now();
            shared.enqueue(&jobs);
            // Any exit before the wave completes stops its pieces, so they
            // do not hold decode slots.
            let mut guard = WaveGuard { shared, jobs: &jobs, completed: false };
            let mut recorded_queue = false;
            let mut window: Option<(Instant, Instant)> = None;
            for job in &jobs {
                let mut seen = 0;
                loop {
                    let (snapshot, finished) = {
                        let mut state = wave.lock();
                        loop {
                            if !recorded_queue && let Some(started) = state[0].started_at {
                                recorded_queue = true;
                                *queue_ms += between(submitted, started);
                            }
                            let current = &state[job.index];
                            if current.outcome.is_some()
                                || (streaming && current.generated.len() > seen)
                            {
                                break;
                            }
                            if cancelled() {
                                if !recorded_queue {
                                    *queue_ms += milliseconds(submitted);
                                }
                                return Err(CANCELLED.into());
                            }
                            state =
                                wave.progress.wait(state).unwrap_or_else(PoisonError::into_inner);
                        }
                        let current = &mut state[job.index];
                        let finished = match &current.outcome {
                            None => None,
                            Some(Err(error)) => {
                                return Err(if error.is_empty() {
                                    "Qwen3-ASR transcription failed".to_string()
                                } else {
                                    error.clone()
                                }
                                .into());
                            }
                            Some(Ok(())) => Some((
                                current.audio_tokens,
                                current.encoder_ms,
                                current.decode_started_at,
                                current.finished_at,
                            )),
                        };
                        (current.generated.clone(), finished)
                    };
                    if streaming {
                        for length in seen + 1..=snapshot.len() {
                            if cancelled() || !emit_partial(&text, &snapshot[..length]) {
                                return Err(CANCELLED.into());
                            }
                        }
                        seen = seen.max(snapshot.len());
                    }
                    let Some((audio_tokens, encoder_ms, decode_begin, finished_at)) = finished
                    else {
                        continue;
                    };
                    result.audio_tokens += audio_tokens;
                    result.timings.audio_encoder_ms += encoder_ms;
                    if let (Some(begin), Some(end)) = (decode_begin, finished_at) {
                        window = Some(match window {
                            None => (begin, end),
                            Some((first, last)) => (first.min(begin), last.max(end)),
                        });
                    }
                    let raw = tokenizer.decode(&snapshot, true);
                    let parsed = parse_transcription(&raw, language.as_deref());
                    text.extend_from_slice(&parsed.text);
                    result.decoded.extend_from_slice(&raw);
                    result.generated_ids.extend_from_slice(&snapshot);
                    if !parsed.language.is_empty() && parsed.language != previous_language {
                        if !languages.is_empty() {
                            languages.push(b',');
                        }
                        languages.extend_from_slice(&parsed.language);
                        previous_language = parsed.language;
                    }
                    break;
                }
            }
            guard.completed = true;
            if let Some((begin, end)) = window {
                result.timings.text_decoder_ms += between(begin, end);
            }
        }
        result.language = lossy(&languages);
        result.text = lossy(&text);
        if let Some(callback) = on_text
            && result.text != published
            && !callback(&result.text)
        {
            return Err(CANCELLED.into());
        }
        result.sample_rate = SAMPLE_RATE;
        result.timings.total_ms = milliseconds(total);
        Ok(result)
    }

    /// The prompt plus generated tokens each piece holds at most.
    pub fn capacity(&self) -> usize {
        self.shared.capacity
    }

    /// Opens one of [`MAX_LIVE_SESSIONS`] live streams.
    pub(crate) fn acquire_live_session(&self) -> Result<LiveLease<'_>, String> {
        if self.shared.try_acquire_live_session() {
            Ok(LiveLease { shared: &self.shared })
        } else {
            Err("Qwen3-ASR live transcription session limit reached".into())
        }
    }

    /// `RunLiveChunkPass`: transcribes one live piece of 16 kHz audio on the
    /// worker, beside the pieces of other requests, and returns its tokens.
    /// A non-empty `drafts`, the previous pass's hypothesis, is verified in
    /// the prefill, and the tokens it agrees on are taken without decoding.
    pub(crate) fn run_live_pass(
        &self,
        pcm16k: &[f32],
        context: &str,
        language: Option<&str>,
        drafts: &[u32],
        max_new_tokens: usize,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<Vec<u32>, String> {
        let shared = &*self.shared;
        let check = || if cancelled() { Err(CANCELLED.to_string()) } else { Ok(()) };
        check()?;
        let (features, expected, prompt) = {
            let _admission = shared.frontend_gate.acquire(cancelled)?;
            check()?;
            let features = audio::log_mel_features(pcm16k)?;
            let expected = audio::audio_embedding_token_count(features.frames)?;
            let prompt = build_prompt(&shared.tokenizer, context, language, expected)?;
            (features, expected, prompt)
        };
        if prompt.len() >= shared.capacity {
            return Err("Qwen3-ASR live audio chunk exceeds context capacity".into());
        }
        let allowed_new = max_new_tokens.min(shared.capacity - prompt.len());
        check()?;

        let wave = Wave::new(1);
        let jobs = [Arc::new(ChunkJob {
            features,
            prompt,
            expected_audio_tokens: expected,
            max_new_tokens: allowed_new,
            drafts: drafts.to_vec(),
            cancel: AtomicBool::new(false),
            wave: wave.clone(),
            index: 0,
        })];
        shared.enqueue(&jobs);
        let mut guard = WaveGuard { shared, jobs: &jobs, completed: false };
        let outcome = {
            let mut state = wave.lock();
            loop {
                if let Some(outcome) = state[0].outcome.take() {
                    break outcome.map(|()| std::mem::take(&mut state[0].generated));
                }
                if cancelled() {
                    // The guard stops the piece once the state is unlocked.
                    return Err(LIVE_CANCELLED.into());
                }
                state = wave.progress.wait(state).unwrap_or_else(PoisonError::into_inner);
            }
        };
        guard.completed = true;
        outcome.map_err(|error| {
            if error.is_empty() { "Qwen3-ASR live transcription failed".into() } else { error }
        })
    }

    /// Encoder and prefill parity boundaries of one unsplit recording, for
    /// comparisons with the C++ engine's traces.
    pub fn trace(
        &self,
        features: &audio::LogMelFeatures,
        prompt: &[u32],
    ) -> Result<(EncoderTrace, DecoderTrace), String> {
        let mut encoder_trace = EncoderTrace::default();
        let mut decoder_trace = DecoderTrace::default();
        let never = || Ok(());
        let mut device = self.shared.device();
        let Device { weights, encoder, decoder, stream } = &mut *device;
        let (audio, tokens) = encoder.encode(
            stream,
            &weights.encoder,
            &features.values,
            features.frames,
            &never,
            Some(&mut encoder_trace),
        )?;
        decoder.prefill(
            stream,
            &weights.decoder,
            prompt,
            audio,
            tokens,
            &never,
            Some(&mut decoder_trace),
        )?;
        Ok((encoder_trace, decoder_trace))
    }
}

impl Drop for Transcriber {
    fn drop(&mut self) {
        self.shared.queue().stopping = true;
        self.shared.work.notify_all();
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

fn find(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).position(|w| w == needle)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn languages_resolve_by_code_or_name() {
        let supported = vec!["English".to_string(), "German".to_string()];
        assert_eq!(normalize_language(None, &supported), Ok(None));
        assert_eq!(normalize_language(Some("AUTO"), &supported), Ok(None));
        assert_eq!(normalize_language(Some(""), &supported), Ok(None));
        assert_eq!(normalize_language(Some("de"), &supported), Ok(Some("German".into())));
        assert_eq!(normalize_language(Some("english"), &supported), Ok(Some("English".into())));
        assert!(normalize_language(Some("klingon"), &supported).is_err());
    }
}
