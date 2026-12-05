//! `/v1/audio/speech` and `/v1/audio/voices` over Qwen3-TTS
//! (`src/cli/serve/audio_tts_api.cpp`): request validation, buffered WAV,
//! streamed PCM and OpenAI-style SSE audio events.

use std::cell::OnceCell;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use gufo_core::json::Value;
use gufo_core::text::Result;
use gufo_ext_tts::{AudioBuffer, ConditioningMode, SamplingOptions, SynthesisRequest};
use gufo_speech_request::{
    Conditioning, Failure, GufoSpeechOptions, GufoSpeechStrings, Host, Outcome, Voices,
};

use crate::audio_stream::{encode_audio_base64, encode_pcm16};
use crate::http::{BodyWriter, HttpRequest, HttpResponse, StreamLog};
use crate::tts_service::{INVALID_SYNTHESIS_RESULT_ERROR, TtsService, TtsVoicePreset};
use crate::wav;

pub const AUDIO_TTS_API_SCHEMA: &str = "gufo.audio-tts-api.v1";

const SPEECH_PATH: &str = "/v1/audio/speech";
const VOICES_PATH: &str = "/v1/audio/voices";
/// Milliseconds of `samples` at `sample_rate`, without overflow
/// (`AudioDurationMs`, Gufo #983).
fn audio_duration_ms(samples: usize, sample_rate: u32) -> u64 {
    if sample_rate == 0 {
        return 0;
    }
    let (count, rate) = (samples as u64, u64::from(sample_rate));
    count / rate * 1000 + count % rate * 1000 / rate
}

fn dump(value: &Value) -> String {
    value.dump().unwrap_or_default()
}

fn error(status: u16, reason: &str, message: &str, code: &str) -> HttpResponse {
    let root = Value::object().with(
        "error",
        Value::object()
            .with("message", message)
            .with("type", "invalid_request_error")
            .with("code", code),
    );
    HttpResponse::new(status, reason, dump(&root))
}

/// Mono PCM16 WAV; empty for a non-finite sample or an impossible size.
fn encode_wav(samples: &[f32], sample_rate: u32) -> Vec<u8> {
    const BLOCK_ALIGN: u32 = 2;
    if sample_rate == 0 || samples.len() > (u32::MAX / BLOCK_ALIGN) as usize {
        return Vec::new();
    }
    let data_bytes = samples.len() as u32 * BLOCK_ALIGN;
    let mut output = Vec::with_capacity(44 + data_bytes as usize);
    output.extend_from_slice(b"RIFF");
    output.extend_from_slice(&(36u32.wrapping_add(data_bytes)).to_le_bytes());
    output.extend_from_slice(b"WAVEfmt ");
    output.extend_from_slice(&16u32.to_le_bytes());
    output.extend_from_slice(&1u16.to_le_bytes());
    output.extend_from_slice(&1u16.to_le_bytes());
    output.extend_from_slice(&sample_rate.to_le_bytes());
    output.extend_from_slice(&sample_rate.wrapping_mul(BLOCK_ALIGN).to_le_bytes());
    output.extend_from_slice(&(BLOCK_ALIGN as u16).to_le_bytes());
    output.extend_from_slice(&16u16.to_le_bytes());
    output.extend_from_slice(b"data");
    output.extend_from_slice(&data_bytes.to_le_bytes());
    for &sample in samples {
        if !sample.is_finite() {
            return Vec::new();
        }
        let pcm = (sample.clamp(-1.0, 1.0) * 32767.0) as i16;
        output.extend_from_slice(&pcm.to_le_bytes());
    }
    output
}

fn voices(service: &TtsService) -> HttpResponse {
    let mut data = Value::array();
    let mut names = Value::array();
    for voice in service.voices() {
        data.push(
            Value::object()
                .with("id", voice.as_str())
                .with("object", "voice")
                .with("model", service.model_id()),
        );
        names.push(voice);
    }
    // `data` is the OpenAI-style envelope the rest of this API uses; `voices`
    // repeats the names as a flat array for clients (llama-swap, for one)
    // that accept only a bare array or a `voices` key. Keep both.
    let root = Value::object()
        .with("object", "list")
        .with("schema", AUDIO_TTS_API_SCHEMA)
        .with("data", data)
        .with("voices", names);
    HttpResponse::new(200, "OK", dump(&root))
}

/// A validated speech request.
pub(crate) struct PreparedSpeech {
    pub synthesis: SynthesisRequest,
    /// Streamed PCM (with or without SSE framing) instead of a WAV body.
    pub pcm: bool,
    pub sse: bool,
}

/// The mode as the decoder numbers it (`GufoSpeechMode`).
fn mode(mode: ConditioningMode) -> u8 {
    match mode {
        ConditioningMode::Unsupported => gufo_speech_request::UNSUPPORTED,
        ConditioningMode::Optional => 1,
        ConditioningMode::Required => gufo_speech_request::REQUIRED,
    }
}

/// The accepted strings, owned.
#[derive(Default)]
struct Strings {
    text: String,
    speaker: String,
    language: String,
    instruct: String,
    reference_text: String,
}

/// What the Rust decoder (gufo-speech-request) asks and reports. `'h`
/// lends the reference audio's error back to the decoder.
struct Decoder<'s, 'h> {
    service: &'s TtsService,
    preset: Option<&'s TtsVoicePreset>,
    reference_audio: AudioBuffer,
    audio_error: &'h OnceCell<String>,
    strings: Strings,
}

/// The decoder passes the body's strings and the service's voices, all
/// UTF-8.
fn text<'h>(bytes: &[u8]) -> Outcome<'h, String> {
    String::from_utf8(bytes.to_vec()).map_err(|_| Failure::Internal)
}

impl<'h> Host<'h> for Decoder<'_, 'h> {
    fn serves_model(&mut self, name: &str) -> Outcome<'h, bool> {
        Ok(self.service.serves_model(name))
    }

    fn preset(&mut self, voice: &[u8]) -> Outcome<'h, bool> {
        self.preset = self.service.voice_preset(&text(voice)?);
        Ok(self.preset.is_some())
    }

    fn reference_audio(&mut self, base64: &str) -> Outcome<'h, std::result::Result<(), &'h [u8]>> {
        match wav::decode_base64_wav(base64) {
            Ok(audio) => {
                self.reference_audio = audio;
                Ok(Ok(()))
            }
            // The decoder asks once per request.
            Err(message) => {
                self.audio_error.set(message).map_err(|_| Failure::Internal)?;
                let message = self.audio_error.get().ok_or(Failure::Internal)?;
                Ok(Err(message.as_bytes()))
            }
        }
    }

    fn accept(&mut self, strings: &GufoSpeechStrings<'_>) -> Outcome<'h, ()> {
        self.strings = Strings {
            text: text(strings.text)?,
            speaker: text(strings.speaker)?,
            language: text(strings.language)?,
            instruct: text(strings.instruct)?,
            reference_text: text(strings.reference_text)?,
        };
        Ok(())
    }
}

/// Validates a speech request into a synthesis request, or the error
/// response.
pub(crate) fn prepare_speech(
    request: &HttpRequest,
    service: &TtsService,
) -> std::result::Result<PreparedSpeech, Box<HttpResponse>> {
    // The Rust decoder checks the body and reports its strings; the
    // conditioning and the request defaults go in, the decoded values come
    // out.
    let capabilities = service.conditioning();
    let voices = service.voices();
    let voice_texts: Vec<&[u8]> = voices.iter().map(|voice| voice.as_bytes()).collect();
    let conditioning = Conditioning {
        voices: Voices::new(&voice_texts),
        default_voice: capabilities.default_voice.as_bytes(),
        unconditioned: capabilities.unconditioned,
        require_voice: capabilities.require_voice,
        reference_presets: capabilities.reference_presets,
        reference_audio: mode(capabilities.reference_audio),
        instructions: mode(capabilities.instructions),
    };
    // The request defaults go in; the flags are out only.
    let defaults = SynthesisRequest::default();
    let sampling = defaults.sampling;
    let decoded = GufoSpeechOptions {
        seed: sampling.seed,
        max_new_tokens: defaults.max_new_tokens,
        top_k: sampling.top_k,
        predictor_top_k: sampling.predictor_top_k,
        temperature: sampling.temperature,
        top_p: sampling.top_p,
        predictor_temperature: sampling.predictor_temperature,
        predictor_top_p: sampling.predictor_top_p,
        repetition_penalty: sampling.repetition_penalty,
        ..GufoSpeechOptions::default()
    };
    let audio_error = OnceCell::new();
    let mut decoder = Decoder {
        service,
        preset: None,
        reference_audio: AudioBuffer::default(),
        audio_error: &audio_error,
        strings: Strings::default(),
    };
    let decoded =
        match gufo_speech_request::decode(&request.body, &conditioning, decoded, &mut decoder) {
            Ok(decoded) => decoded,
            Err(Failure::Rejected(rejection)) => {
                let reason = match rejection.status {
                    400 => "Bad Request",
                    413 => "Payload Too Large",
                    _ => return Err(Box::new(decoder_failure())),
                };
                let message = String::from_utf8_lossy(&rejection.message);
                return Err(Box::new(error(
                    rejection.status as u16,
                    reason,
                    &message,
                    rejection.code,
                )));
            }
            Err(Failure::Stopped | Failure::Internal) => return Err(Box::new(decoder_failure())),
        };
    // A registered voice may declare the language it speaks, which spares
    // callers from repeating it: naming an Italian voice without a language
    // would otherwise synthesize it as English. An explicit request language
    // still wins, so one voice can be driven in another language on purpose.
    let preset = decoder.preset;
    let strings = decoder.strings;
    let mut language = strings.language;
    if language.is_empty() {
        language = match preset {
            Some(preset) if !preset.language.is_empty() => preset.language.clone(),
            _ => "english".into(),
        };
    }
    // A preset carries its reference; otherwise it is the body's.
    let (reference_audio, reference_text, speaker_embedding_only) = match preset {
        Some(preset) => (
            preset.reference_audio.clone(),
            preset.reference_text.clone(),
            preset.speaker_embedding_only,
        ),
        None => {
            (decoder.reference_audio, strings.reference_text, decoded.speaker_embedding_only != 0)
        }
    };
    Ok(PreparedSpeech {
        synthesis: SynthesisRequest {
            text: strings.text,
            speaker: strings.speaker,
            language,
            instruct: strings.instruct,
            reference_audio,
            reference_text,
            speaker_embedding_only,
            max_new_tokens: decoded.max_new_tokens,
            sampling: SamplingOptions {
                sample: decoded.sample != 0,
                seed: decoded.seed,
                top_k: decoded.top_k,
                temperature: decoded.temperature,
                top_p: decoded.top_p,
                predictor_sample: decoded.predictor_sample != 0,
                predictor_top_k: decoded.predictor_top_k,
                predictor_temperature: decoded.predictor_temperature,
                predictor_top_p: decoded.predictor_top_p,
                repetition_penalty: decoded.repetition_penalty,
            },
        },
        pcm: decoded.pcm != 0,
        sse: decoded.sse != 0,
    })
}

/// A decoder bug, which C++ throws as an exception: the server's answer to
/// one.
fn decoder_failure() -> HttpResponse {
    let root = Value::object().with(
        "error",
        Value::object()
            .with("message", "speech decoder failed")
            .with("type", "internal_error")
            .with("code", "server_exception"),
    );
    HttpResponse::new(500, "Internal Server Error", dump(&root))
}

/// Synthesizes into `write` as raw PCM16 or SSE audio events and returns
/// what the request log reports (`error_code` set on failure).
pub(crate) fn stream_speech(
    service: &TtsService,
    synthesis: &SynthesisRequest,
    sse: bool,
    cancelled: &dyn Fn() -> bool,
    write: &mut BodyWriter<'_>,
) -> StreamLog {
    let started = Instant::now();
    let disconnected = std::cell::Cell::new(false);
    let invalid_audio = std::cell::Cell::new(false);
    let samples = std::cell::Cell::new(0usize);
    let check = || disconnected.get() || cancelled();
    let outcome = {
        let mut on_audio = |chunk: &[f32]| {
            if cancelled() {
                return false;
            }
            let mut bytes = encode_pcm16(chunk);
            if !chunk.is_empty() && bytes.is_empty() {
                invalid_audio.set(true);
                return false;
            }
            if sse {
                let event = Value::object()
                    .with("type", "speech.audio.delta")
                    .with("audio", encode_audio_base64(&bytes))
                    .with("response_format", "pcm");
                bytes =
                    format!("event: speech.audio.delta\ndata: {}\n\n", dump(&event)).into_bytes();
            }
            disconnected.set(!write(&bytes));
            samples.set(samples.get() + chunk.len());
            !disconnected.get()
        };
        service.synthesize(synthesis, Some(&mut on_audio), &check)
    };
    let mut log = StreamLog::default();
    match outcome {
        Err(mut message) => {
            let invalid_result = message == INVALID_SYNTHESIS_RESULT_ERROR;
            log.error_code = if invalid_audio.get() || invalid_result {
                "invalid_audio"
            } else if check() {
                "cancelled"
            } else {
                "generation_failed"
            }
            .into();
            if invalid_audio.get() {
                message = "Qwen3-TTS produced invalid audio".into();
            }
            if sse && !check() {
                let event = Value::object().with("type", "error").with("message", message);
                log.error_event_sent =
                    write(format!("event: error\ndata: {}\n\n", dump(&event)).as_bytes());
            }
        }
        Ok(_) if sse => {
            write(b"event: speech.audio.done\ndata: {\"type\":\"speech.audio.done\"}\n\n");
        }
        Ok(_) => {}
    }
    log.details = format!(
        "model={} stream={} audio_ms={} synthesis_ms={}",
        service.model_id(),
        if sse { "sse" } else { "pcm" },
        audio_duration_ms(samples.get(), service.sample_rate()),
        started.elapsed().as_millis()
    );
    log
}

/// Synthesizes a whole WAV response.
pub(crate) fn buffered_speech(
    service: &TtsService,
    synthesis: &SynthesisRequest,
    cancelled: &dyn Fn() -> bool,
) -> HttpResponse {
    let started = Instant::now();
    let result = match service.synthesize(synthesis, None, cancelled) {
        Ok(result) => result,
        Err(message) => {
            if cancelled() {
                return error(
                    499,
                    "Client Closed Request",
                    "audio generation cancelled",
                    "cancelled",
                );
            }
            let code = if message == INVALID_SYNTHESIS_RESULT_ERROR {
                "invalid_audio"
            } else {
                "generation_failed"
            };
            return error(500, "Internal Server Error", &message, code);
        }
    };
    let wav = encode_wav(&result.samples, result.sample_rate);
    if wav.is_empty() {
        return error(
            500,
            "Internal Server Error",
            "Qwen3-TTS produced invalid audio",
            "invalid_audio",
        );
    }
    let codec_steps = result.codes.len() / result.code_groups.max(1) as usize;
    let audio_ms = audio_duration_ms(result.samples.len(), result.sample_rate);
    let mut response = HttpResponse::new(200, "OK", wav)
        .with_header("Content-Type", "audio/wav")
        .with_header("X-Gufo-Schema", AUDIO_TTS_API_SCHEMA)
        .with_header("X-Gufo-TTS-Backend", service.backend_name())
        .with_header("X-Gufo-Codec-Steps", codec_steps.to_string());
    response.log_details = format!(
        "model={} codec_steps={codec_steps} audio_ms={audio_ms} synthesis_ms={}",
        service.model_id(),
        started.elapsed().as_millis()
    );
    response
}

fn speech(request: &HttpRequest, service: &Arc<TtsService>) -> HttpResponse {
    let prepared = match prepare_speech(request, service) {
        Ok(prepared) => prepared,
        Err(response) => return *response,
    };
    let cancelled = request.is_cancelled.clone();
    if !prepared.pcm {
        return buffered_speech(service, &prepared.synthesis, &|| {
            cancelled.as_ref().is_some_and(|c| c())
        });
    }
    let sse = prepared.sse;
    let log = Arc::new(Mutex::new(StreamLog::default()));
    let mut response = HttpResponse::new(200, "OK", Vec::new())
        .with_header("Content-Type", if sse { "text/event-stream" } else { "audio/pcm" })
        .with_header("Cache-Control", "no-cache")
        .with_header("X-Gufo-TTS-Backend", service.backend_name());
    response.stream_log = Some(log.clone());
    let service = service.clone();
    let synthesis = prepared.synthesis;
    response.streaming_body = Some(Box::new(move |write: &mut BodyWriter<'_>| {
        let check = || cancelled.as_ref().is_some_and(|c| c());
        let outcome = stream_speech(&service, &synthesis, sse, &check, write);
        *log.lock().unwrap_or_else(|e| e.into_inner()) = outcome;
        Ok(())
    }));
    response
}

/// Validates a speech request without synthesizing (`ValidateAudioTtsRequest`):
/// status 200 with an empty body when valid.
pub fn validate_audio_tts_request(request: &HttpRequest, service: &TtsService) -> HttpResponse {
    match prepare_speech(request, service) {
        Ok(_) => HttpResponse::default(),
        Err(response) => *response,
    }
}

pub fn is_audio_tts_api_path(path: &str) -> bool {
    path == SPEECH_PATH || path == VOICES_PATH
}

pub fn handle_audio_tts_api_request(
    request: &HttpRequest,
    service: &Arc<TtsService>,
) -> Result<HttpResponse> {
    if request.path == VOICES_PATH && request.method == "GET" {
        return Ok(voices(service));
    }
    if request.path == SPEECH_PATH && request.method == "POST" {
        return Ok(speech(request, service));
    }
    Ok(error(
        405,
        "Method Not Allowed",
        "HTTP method is not supported for this audio endpoint",
        "method_not_allowed",
    ))
}
