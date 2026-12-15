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

/// The rate of [`TranscriptionRequest::pcm16k`] and of the transcription
/// frontends.
pub const AUDIO_SAMPLE_RATE: u32 = 16_000;

/// `TranscriptionRequest`. Exactly one audio source is set: the bytes of an
/// audio file, or normalized mono audio at 16 kHz. The C++ `on_text`
/// callback is a separate argument of [`AsrModel::transcribe`].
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
    /// Wall time of the call, including `queue_ms`.
    pub total_ms: f64,
    /// Total time the request spent blocked behind other requests, summed
    /// over every wait in the model, including waits between its own chunks;
    /// `None` when the model does not report it. A failed or cancelled call
    /// reports it in [`TranscriptionError::queue_ms`].
    pub queue_ms: Option<f64>,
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
        }
    }
}

/// A failed transcription: a human-readable message, and
/// `TranscriptionResult::invalid_audio`: the request's audio could not be
/// decoded, so the caller's input, not the model, is at fault.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct TranscriptionError {
    pub message: String,
    pub invalid_audio: bool,
    /// The wait the model measured before it failed or was cancelled
    /// (`timings.queue_ms` of the C++ result), as
    /// [`TranscriptionTimings::queue_ms`].
    pub queue_ms: Option<f64>,
}

impl From<String> for TranscriptionError {
    fn from(message: String) -> Self {
        Self { message, invalid_audio: false, queue_ms: None }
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
}
