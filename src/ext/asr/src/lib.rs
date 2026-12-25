//! The extension API's speech recognition contract (Gufo's
//! `src/ext/asr.hpp`): a loaded model declares what it serves ([`AsrInfo`]),
//! transcribes one request per call ([`AsrModel`]) and, when it can,
//! transcribes a stream while its audio arrives ([`LiveTranscriber`]). The
//! host keeps the rest: the public model ID and aliases, upload decoding,
//! admission, metrics and the HTTP and WebSocket APIs.
//!
//! A crate of its own, apart from `gufo-ext-llm`'s engine: it needs no HIP,
//! so the serving layer stays without it. Gufo's spoken conversations
//! (`VoiceConversation`) are not part of it yet.

#![forbid(unsafe_code)]

use std::any::Any;
use std::sync::Arc;

/// The rate of [`TranscriptionRequest::pcm16k`] and of the transcription
/// frontends.
pub const AUDIO_SAMPLE_RATE: u32 = 16_000;

/// `TranscriptionRequest`. Exactly one audio source is set: the bytes of an
/// audio file (from serve, a mono float32 WAV at the model's
/// [`AsrModel::input_sample_rate`] when that is not 16 kHz), or normalized
/// mono audio at 16 kHz. The C++ `on_text` callback is a separate argument of
/// [`AsrModel::transcribe`].
#[derive(Debug, Clone, PartialEq)]
pub struct TranscriptionRequest {
    /// An audio file as uploaded; the model decodes it.
    pub wav: Vec<u8>,
    pub context: String,
    pub language: Option<String>,
    pub max_new_tokens: usize,
    pub pcm16k: Vec<f32>,
}

impl Default for TranscriptionRequest {
    fn default() -> Self {
        Self {
            wav: Vec::new(),
            context: String::new(),
            language: None,
            max_new_tokens: 256,
            pcm16k: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct TranscriptionTimings {
    pub decode_audio_ms: f64,
    pub feature_extraction_ms: f64,
    pub audio_encoder_ms: f64,
    pub text_decoder_ms: f64,
    /// Time the diarization model took when the host ran one for speaker
    /// labels (only in rusty-gufo); part of `total_ms`.
    pub diarization_ms: f64,
    /// Wall time of the call, including `queue_ms`.
    pub total_ms: f64,
    /// Total time the request spent blocked behind other requests, summed
    /// over every wait in the model, including waits between its own chunks;
    /// `None` when the model does not report it. A failed or cancelled call
    /// reports it in [`TranscriptionError::queue_ms`].
    pub queue_ms: Option<f64>,
}

/// Origin of reported timestamps, not an accuracy guarantee
/// (`TranscriptionTimestampSource`, Gufo #1869).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TranscriptionTimestampSource {
    Native,
    ForcedAlignment,
    ChunkBounds,
}

impl TranscriptionTimestampSource {
    /// The name results report.
    pub fn name(self) -> &'static str {
        match self {
            Self::Native => "native",
            Self::ForcedAlignment => "forced_alignment",
            Self::ChunkBounds => "chunk_bounds",
        }
    }
}

/// Seconds from the beginning of the supplied audio
/// (`TranscriptionSegment`). Overlap is permitted.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct TranscriptionSegment {
    pub start: f64,
    pub end: f64,
    pub text: String,
    /// Anonymous label stable for this transcription; `None` when unknown.
    pub speaker: Option<String>,
}

/// One word's time (`TranscriptionWord`), as [`TranscriptionSegment`].
#[derive(Debug, Clone, Default, PartialEq)]
pub struct TranscriptionWord {
    pub start: f64,
    pub end: f64,
    pub text: String,
    pub speaker: Option<String>,
}

/// Provider evidence from executed work, not merely a requested backend
/// (`TranscriptionDeviceProof`).
#[derive(Debug, Clone, PartialEq)]
pub struct TranscriptionDeviceProof {
    pub backend: String,
    pub device_type: String,
    pub device_name: String,
    pub execution_verified: bool,
    pub cpu_fallback: bool,
}

impl Default for TranscriptionDeviceProof {
    fn default() -> Self {
        Self {
            backend: String::new(),
            device_type: String::new(),
            device_name: String::new(),
            execution_verified: false,
            cpu_fallback: true,
        }
    }
}

/// `TranscriptionInferenceProvenance`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct TranscriptionInferenceProvenance {
    pub source: String,
    pub audio_encoder: TranscriptionDeviceProof,
    pub text_decoder: TranscriptionDeviceProof,
}

#[derive(Debug, Clone, PartialEq)]
pub struct TranscriptionResult {
    pub language: String,
    pub text: String,
    pub decoded: String,
    pub generated_ids: Vec<u32>,
    pub sample_rate: u32,
    pub audio_samples: usize,
    pub mel_frames: usize,
    pub audio_tokens: usize,
    pub prompt_tokens: usize,
    pub chunks: usize,
    pub timings: TranscriptionTimings,
    /// Optional timed results (Gufo #1869); empty keeps text-only providers
    /// unchanged. Bounds must be finite, `0 <= start <= end <=
    /// audio_samples / sample_rate`. The host clamps a bound at most one
    /// second outside the audio; any other invalid row drops every time,
    /// never the text, and marks the result incomplete. Provider order and
    /// overlapping speakers are preserved. No chunk-local speaker
    /// renumbering or generated word timing is performed by the host.
    pub segments: Vec<TranscriptionSegment>,
    pub words: Vec<TranscriptionWord>,
    /// Required when the corresponding vector is non-empty.
    pub segment_timestamp_source: Option<TranscriptionTimestampSource>,
    pub word_timestamp_source: Option<TranscriptionTimestampSource>,
    /// The decoder or alignment did not finish the requested transcription.
    pub incomplete: bool,
    /// Provider-reported alignment status; `None` when no alignment was run.
    pub alignment_status: Option<String>,
    pub unaligned_words: usize,
    pub timestamp_failure_reason: Option<String>,
    /// `None` when the provider cannot verify actual component execution.
    pub inference_provenance: Option<TranscriptionInferenceProvenance>,
    /// Exact generated-token usage when the provider does not expose token
    /// IDs; `None`: `generated_ids.len()` is the available usage count.
    pub generated_token_count: Option<usize>,
    /// Reports a non-empty `decoded` as `raw_model_text` in JSON results.
    /// Off by default: decoder output can hold internal markup clients
    /// should not see.
    pub report_raw_model_text: bool,
}

impl Default for TranscriptionResult {
    fn default() -> Self {
        Self {
            language: String::new(),
            text: String::new(),
            decoded: String::new(),
            generated_ids: Vec::new(),
            sample_rate: AUDIO_SAMPLE_RATE,
            audio_samples: 0,
            mel_frames: 0,
            audio_tokens: 0,
            prompt_tokens: 0,
            chunks: 0,
            timings: TranscriptionTimings::default(),
            segments: Vec::new(),
            words: Vec::new(),
            segment_timestamp_source: None,
            word_timestamp_source: None,
            incomplete: false,
            alignment_status: None,
            unaligned_words: 0,
            timestamp_failure_reason: None,
            inference_provenance: None,
            generated_token_count: None,
            report_raw_model_text: false,
        }
    }
}

impl TranscriptionResult {
    /// The generated tokens to report: [`Self::generated_token_count`], else
    /// the number of [`Self::generated_ids`].
    pub fn generated_tokens(&self) -> usize {
        self.generated_token_count.unwrap_or(self.generated_ids.len())
    }
}

/// A failed transcription: a human-readable message, and whether the
/// caller's input, not the model, is at fault.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct TranscriptionError {
    pub message: String,
    /// The request's audio could not be decoded
    /// (`TranscriptionResult::invalid_audio`).
    pub invalid_audio: bool,
    /// The model rejects a request field such as the prompt or language
    /// (`TranscriptionResult::invalid_request`, Gufo #2147); audio decoding
    /// failures set [`Self::invalid_audio`].
    pub invalid_request: bool,
    /// The wait the model measured before it failed or was cancelled
    /// (`timings.queue_ms` of the C++ result), as
    /// [`TranscriptionTimings::queue_ms`].
    pub queue_ms: Option<f64>,
}

impl From<String> for TranscriptionError {
    fn from(message: String) -> Self {
        Self { message, invalid_audio: false, invalid_request: false, queue_ms: None }
    }
}

impl From<&str> for TranscriptionError {
    fn from(message: &str) -> Self {
        message.to_string().into()
    }
}

impl std::fmt::Display for TranscriptionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

/// Receives the cumulative transcript during generation; returning false
/// cancels.
pub type TextSink<'a> = &'a mut dyn FnMut(&str) -> bool;

/// Receives the text a live transcription added; returning false stops.
pub type TextDelta<'a> = &'a mut dyn FnMut(&str) -> bool;

/// Incremental transcription of one audio stream: text is decoded while the
/// audio is still arriving (`LiveTranscription`). Samples are mono floats at
/// the rate the stream was created with.
pub trait LiveTranscription {
    /// Appends samples; `on_text` receives the text they added. `Ok(false)`
    /// when `on_text` stopped; the error is a human-readable message.
    fn push(&mut self, samples: &[f32], on_text: TextDelta<'_>) -> Result<bool, String>;
    /// Flushes the audio and ends the transcript.
    fn finish(&mut self, on_text: TextDelta<'_>) -> Result<bool, String>;
    /// The transcript reported so far.
    fn text(&self) -> &str;
    /// The words and segments of [`Self::text`], as
    /// [`TranscriptionResult::words`] and [`TranscriptionResult::segments`],
    /// in seconds from the beginning of the stream. Until
    /// [`Self::finish`] the last word may still grow; the others stay as
    /// they are. Empty for a model that does not time words
    /// ([`AsrInfo::times_words`]). Only in rusty-gufo.
    fn timed(&self) -> (Vec<TranscriptionWord>, Vec<TranscriptionSegment>) {
        (Vec::new(), Vec::new())
    }
}

/// How long a live transcription waits for more audio before it decides on
/// its text: the longer, the more accurate. The levels are those of OpenAI's
/// `delay`; only in rusty-gufo.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum LiveDelay {
    Minimal,
    Low,
    Medium,
    High,
    XHigh,
}

impl LiveDelay {
    pub const ALL: [Self; 5] = [Self::Minimal, Self::Low, Self::Medium, Self::High, Self::XHigh];

    pub fn name(self) -> &'static str {
        match self {
            Self::Minimal => "minimal",
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::XHigh => "xhigh",
        }
    }

    /// The level of this [`Self::name`]; the error says which there are.
    pub fn from_name(name: &str) -> Result<Self, String> {
        let level = Self::ALL.into_iter().find(|level| level.name() == name);
        level.ok_or_else(|| "must be minimal, low, medium, high or xhigh".into())
    }
}

/// How a live transcription stream is opened (`LiveTranscriptionOptions`).
pub struct LiveTranscriptionOptions<'a> {
    /// Sample rate of the pushed audio, in Hz.
    pub rate: u32,
    /// As [`TranscriptionRequest::language`]; `None` lets the model detect
    /// it.
    pub language: Option<String>,
    /// As [`TranscriptionRequest::context`].
    pub context: String,
    /// Maximum generated tokens per live audio piece; zero uses the model's
    /// default budget.
    pub max_new_tokens: usize,
    /// `None` for the model's default, as for any model that has no
    /// [`AsrInfo::live_delays`].
    pub delay: Option<LiveDelay>,
    /// Optional cancellation predicate polled while a live pass waits or
    /// decodes.
    pub is_cancelled: Option<Box<dyn Fn() -> bool + 'a>>,
}

impl Default for LiveTranscriptionOptions<'_> {
    fn default() -> Self {
        Self {
            rate: AUDIO_SAMPLE_RATE,
            language: None,
            context: String::new(),
            max_new_tokens: 0,
            delay: None,
            is_cancelled: None,
        }
    }
}

impl std::fmt::Debug for LiveTranscriptionOptions<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LiveTranscriptionOptions")
            .field("rate", &self.rate)
            .field("language", &self.language)
            .field("context", &self.context)
            .field("max_new_tokens", &self.max_new_tokens)
            .field("delay", &self.delay)
            .field("is_cancelled", &self.is_cancelled.is_some())
            .finish()
    }
}

/// Creates the live transcriptions of a model that supports them
/// (`CreateLiveTranscription`). A model may ignore the options' language,
/// context, token budget and cancellation, as Gufo's default overload does;
/// the stream lives no longer than the options' cancellation predicate.
pub trait LiveTranscriber: Send + Sync {
    fn create<'a>(
        &'a self,
        options: LiveTranscriptionOptions<'a>,
    ) -> Result<Box<dyn LiveTranscription + 'a>, String>;
}

impl<F> LiveTranscriber for F
where
    F: Fn(LiveTranscriptionOptions<'_>) -> Result<Box<dyn LiveTranscription>, String> + Send + Sync,
{
    fn create<'a>(
        &'a self,
        options: LiveTranscriptionOptions<'a>,
    ) -> Result<Box<dyn LiveTranscription + 'a>, String> {
        self(options)
    }
}

/// What a loaded model serves.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AsrInfo {
    /// The public model ID when the operator names none (`ModelId`).
    pub model_id: String,
    /// Further names requests may give the model, such as its family's name;
    /// accepted, but not listed.
    pub aliases: Vec<String>,
    /// The model admits requests itself, so they run in it at once:
    /// Qwen3-ASR per audio chunk, Nemotron ASR per encoder pass in arrival
    /// order. Otherwise the host admits one request at a time.
    pub concurrent: bool,
    /// The model times the words of its transcriptions, offline
    /// ([`TranscriptionResult::words`]) and live
    /// ([`LiveTranscription::timed`]), which speaker labels from a
    /// [`Diarizer`] need (only in rusty-gufo).
    pub times_words: bool,
    /// Live transcriptions take a [`LiveDelay`] (only in rusty-gufo).
    pub live_delays: bool,
}

/// Who talks when in a recording, from a [`Diarizer`].
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SpeakerActivity {
    /// Seconds a frame covers.
    pub frame_seconds: f64,
    /// Speakers the model can tell apart.
    pub speakers: usize,
    /// `[frames][speakers]`: how likely the speaker talks in the frame.
    /// Speakers keep their number for the whole recording, and several may
    /// talk at once.
    pub probabilities: Vec<f32>,
}

/// The speakers a [`Diarizer`] heard in a recording ([`Diarizer::hear`]), in
/// a form of its own. It never changes: whatever starts from it uses a copy.
pub type HeardSpeakers = Arc<dyn Any + Send + Sync>;

/// A loaded speaker diarization model, which the host runs beside a speech
/// recognition model to label its words with speakers. Only in rusty-gufo:
/// Gufo leaves speaker labels to the speech recognition model.
pub trait Diarizer: Send + Sync {
    fn model_id(&self) -> &str;

    /// The speakers of mono audio at [`AUDIO_SAMPLE_RATE`]. Those already
    /// `known` keep their numbers. `is_cancelled` is polled during the work.
    fn diarize(
        &self,
        pcm16k: &[f32],
        known: Option<&HeardSpeakers>,
        is_cancelled: &dyn Fn() -> bool,
    ) -> Result<SpeakerActivity, String>;

    /// [`Self::diarize`] without known speakers, which also returns those it
    /// heard.
    fn hear(
        &self,
        pcm16k: &[f32],
        is_cancelled: &dyn Fn() -> bool,
    ) -> Result<(SpeakerActivity, HeardSpeakers), String>;

    /// The speakers of a stream of mono audio at `rate` Hz while it arrives;
    /// those already `known` keep their numbers.
    fn live(
        &self,
        rate: u32,
        known: Option<&HeardSpeakers>,
    ) -> Result<Box<dyn LiveDiarization + '_>, String>;
}

/// Who talks when in one audio stream ([`Diarizer::live`]).
pub trait LiveDiarization {
    /// Appends samples and returns the activity of the frames they decide,
    /// which follow those of the calls before. A frame is decided once the
    /// model has heard some audio after it.
    fn push(
        &mut self,
        samples: &[f32],
        is_cancelled: &dyn Fn() -> bool,
    ) -> Result<SpeakerActivity, String>;

    /// The activity of the frames not decided yet, as if the stream ended
    /// here. The stream itself goes on as before.
    fn rest(&self, is_cancelled: &dyn Fn() -> bool) -> Result<SpeakerActivity, String>;
}

/// A loaded model of speaker prints, which the host runs beside a
/// [`Diarizer`]: the print of a voice says whether it is one the host knows,
/// where the diarization model only finds the most similar one it has heard.
/// Only in rusty-gufo.
pub trait SpeakerPrints: Send + Sync {
    fn model_id(&self) -> &str;

    /// The least cosine of two prints of the same voice; those of different
    /// voices rarely reach it.
    fn same_voice(&self) -> f32;

    /// The print of the voice in mono audio at [`AUDIO_SAMPLE_RATE`], a
    /// vector of length 1. `is_cancelled` is polled during the work.
    fn print(&self, pcm16k: &[f32], is_cancelled: &dyn Fn() -> bool) -> Result<Vec<f32>, String>;
}

/// A loaded speech recognition model (`AsrRunner`). Requests may come from
/// several threads; [`AsrInfo::concurrent`] says whether the host lets them
/// in together.
pub trait AsrModel: Send + Sync {
    fn info(&self) -> &AsrInfo;

    /// Transcribes `request`. `on_text`, when given, receives the cumulative
    /// transcript while it grows; `is_cancelled` is polled during the work.
    fn transcribe(
        &self,
        request: &TranscriptionRequest,
        on_text: Option<TextSink<'_>>,
        is_cancelled: &dyn Fn() -> bool,
    ) -> Result<TranscriptionResult, TranscriptionError>;

    /// Live transcription, for a model that decodes while audio arrives.
    fn live(&self) -> Option<&dyn LiveTranscriber> {
        None
    }

    /// Generation budget, in [`TranscriptionRequest::max_new_tokens`] units,
    /// of a request that names none (`DefaultNewTokens`, Gufo #1869): an
    /// OpenAI client that sends no `max_tokens`, a realtime turn or `gufo
    /// transcribe` without `--max-tokens`. A model that splits audio into
    /// chunks (Qwen3-ASR) applies it to each chunk; one that decodes the
    /// whole input at once applies it to the request. Positive and at most
    /// [`AsrModel::maximum_new_tokens`].
    fn default_new_tokens(&self) -> usize {
        256
    }

    /// Largest `max_tokens` an HTTP request may ask for, in the same units;
    /// at least [`AsrModel::default_new_tokens`] (`MaximumNewTokens`). The
    /// command line takes any `--max-tokens` that fits its `--context`.
    fn maximum_new_tokens(&self) -> usize {
        512
    }

    /// Maximum input duration in whole seconds; positive
    /// (`MaximumAudioSeconds`).
    fn maximum_audio_seconds(&self) -> u64 {
        1800
    }

    /// Sample rate, 8000 to 192000 Hz, of the audio serve passes to
    /// [`AsrModel::transcribe`] (`InputSampleRate`, Gufo #1870): uploads to
    /// `POST /v1/audio/transcriptions` and committed realtime buffers are
    /// resampled once, straight to it. At 16000 the request carries
    /// [`TranscriptionRequest::pcm16k`]; any other rate arrives as mono IEEE
    /// float32 WAV in [`TranscriptionRequest::wav`], with no 16 kHz step in
    /// between. `gufo transcribe` passes the audio file in `wav` at its own
    /// rate; live streams declare theirs.
    fn input_sample_rate(&self) -> u32 {
        AUDIO_SAMPLE_RATE
    }

    /// Execution backend reported by the model, not a dispatch qualification
    /// (`BackendName`).
    fn backend_name(&self) -> String {
        "native-hip".into()
    }
}
