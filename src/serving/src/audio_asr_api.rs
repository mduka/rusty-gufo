//! `/v1/audio/transcriptions` (`src/serving/api/audio_asr_api.cpp`):
//! multipart validation, the upload decoded to mono at every model's input
//! rate, JSON, text, verbose JSON (with the timestamp granularities a request
//! selects) and speaker-attributed JSON responses (Gufo #2124), and streamed
//! SSE transcript deltas.

use std::cell::{Cell, RefCell};
use std::collections::hash_map::Entry;
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use gufo_core::json::Value;
use gufo_core::text::{Error, Result};

use gufo_ext_asr::{TranscriptionError, TranscriptionRequest, TranscriptionTimings};

use crate::asr_service::AsrService;
use crate::audio_asr_result::{TranscriptionFields, append_transcription_timestamps};
use crate::http::{BodyWriter, HttpRequest, HttpResponse, StreamLog};
use crate::known_speakers::KnownSpeakers;
use crate::known_speakers_api::{VoiceFields, known_speakers};
use crate::multipart::{self, Failure, Limits};
use crate::transcription_audio::{decode_transcription_audio, resample_for_transcription};

pub const AUDIO_ASR_API_SCHEMA: &str = "gufo.audio-asr-api.v1";

const TRANSCRIPTIONS_PATH: &str = "/v1/audio/transcriptions";
const MAXIMUM_TEXT_FIELD_BYTES: usize = 16 << 10;
const MAXIMUM_FIELDS: usize = 12;

/// A form field's content (`MultipartPart`).
pub(crate) struct Part {
    pub body: Vec<u8>,
}

fn dump(value: &Value) -> String {
    value.dump().unwrap_or_default()
}

pub(crate) fn error(status: u16, reason: &str, message: &str, code: &str) -> HttpResponse {
    let root = Value::object().with(
        "error",
        Value::object()
            .with("message", message)
            .with("type", "invalid_request_error")
            .with("code", code),
    );
    HttpResponse::new(status, reason, dump(&root))
}

/// The 400 code of a failure the caller's input caused, if it was
/// (`InvalidInputCode`, Gufo #2147).
fn invalid_input_code(failure: &TranscriptionError) -> Option<&'static str> {
    if failure.invalid_audio {
        Some("invalid_audio_input")
    } else if failure.invalid_request {
        Some("invalid_transcription_request")
    } else {
        None
    }
}

/// `std::from_chars` into `size_t`: digits only, nonzero, at most `maximum`.
fn parse_positive_size(value: &[u8], maximum: usize) -> Option<usize> {
    if value.is_empty() || !value.iter().all(u8::is_ascii_digit) {
        return None;
    }
    let parsed: usize = std::str::from_utf8(value).ok()?.parse().ok()?;
    (parsed != 0 && parsed <= maximum).then_some(parsed)
}

/// `std::from_chars` into `double` over the whole field (no leading `+` or
/// whitespace).
fn parse_double(value: &[u8]) -> Option<f64> {
    let text = std::str::from_utf8(value).ok()?;
    if text.is_empty()
        || text.starts_with('+')
        || text.starts_with(|c: char| c.is_ascii_whitespace())
    {
        return None;
    }
    text.parse().ok()
}

/// C++ `ostream << double` (`%g`, six significant digits).
pub(crate) fn format_general(value: f64) -> String {
    if value == 0.0 {
        return if value.is_sign_negative() { "-0" } else { "0" }.into();
    }
    if !value.is_finite() {
        return if value.is_nan() {
            "nan".into()
        } else if value < 0.0 {
            "-inf".into()
        } else {
            "inf".into()
        };
    }
    let scientific = format!("{value:.5e}");
    let (mantissa, exponent) = scientific.split_once('e').unwrap_or((&scientific, "0"));
    let exponent: i32 = exponent.parse().unwrap_or(0);
    let trim = |digits: &str| -> String {
        if digits.contains('.') {
            digits.trim_end_matches('0').trim_end_matches('.').to_owned()
        } else {
            digits.to_owned()
        }
    };
    if !(-4..6).contains(&exponent) {
        let sign = if exponent < 0 { '-' } else { '+' };
        format!("{}e{sign}{:02}", trim(mantissa), exponent.unsigned_abs())
    } else {
        trim(&format!("{value:.*}", (5 - exponent) as usize))
    }
}

fn server_timing(timings: &TranscriptionTimings) -> String {
    let mut phases = format!(
        "decode_audio;dur={}, features;dur={}, audio_encoder;dur={}, text_decoder;dur={}",
        format_general(timings.decode_audio_ms),
        format_general(timings.feature_extraction_ms),
        format_general(timings.audio_encoder_ms),
        format_general(timings.text_decoder_ms)
    );
    if timings.diarization_ms > 0.0 {
        phases += &format!(", diarization;dur={}", format_general(timings.diarization_ms));
    }
    phases
}

/// `Diarize`: turns a `verbose_json` body into `diarized_json`. Uses only
/// validated, clamped times. Some models report speaker activity separately
/// from the words; then each labelled word is one exact interval, as joining
/// neighbouring words could invent speech across a gap.
fn diarize(body: &mut Value) {
    let mut rows = body.find("segments").map_or(&[][..], Value::items);
    let mut key = "text";
    if let Some(words) = body.find("words")
        && rows.iter().all(|row| row.member_str("text", "").is_empty())
    {
        rows = words.items();
        key = "word";
    }
    let mut segments = Value::array();
    let mut speakers = HashSet::new();
    // Forced alignment can omit words entirely. Every remaining word may have
    // a speaker even though only part of the transcript was attributed.
    let mut missing = key == "word" && body.contains("unaligned_words");
    for row in rows {
        let text = row.member_str(key, "");
        if text.is_empty() {
            continue;
        }
        if !row.contains("speaker") {
            missing = true;
            continue;
        }
        let speaker = row.member_str("speaker", "");
        speakers.insert(speaker.clone());
        segments.push(
            Value::object()
                .with("type", "transcript.text.segment")
                .with("id", format!("seg_{}", segments.len()))
                .with("speaker", speaker)
                .with("text", text)
                .with("start", row.member_double("start", 0.0))
                .with("end", row.member_double("end", 0.0)),
        );
    }
    let usage = Value::object()
        .with("type", "duration")
        .with("seconds", body.member_double("duration", 0.0).round());
    let mut output = Value::object();
    for field in [
        "task",
        "type",
        "text",
        "duration",
        "incomplete",
        "timestamp_failure_reason",
        "alignment_status",
        "unaligned_words",
    ] {
        if let Some(value) = body.find(field) {
            output.set(field, value.clone());
        }
    }
    output.set("speaker_count", speakers.len());
    if segments.is_empty() && (!body.member_str("text", "").is_empty() || missing) {
        output.set("diarization_status", "unavailable");
    } else if missing {
        output.set("diarization_status", "partial");
    } else if !segments.is_empty() {
        output.set("diarization_status", "complete");
    }
    output.set("segments", segments);
    output.set("usage", usage);
    *body = output;
}

fn text(part: Option<&Part>) -> String {
    part.map(|p| String::from_utf8_lossy(&p.body).into_owned()).unwrap_or_default()
}

/// A form's fields by name, and the recordings of known speakers in it.
pub(crate) struct Form {
    pub parts: HashMap<String, Part>,
    pub voices: VoiceFields,
}

/// Reads a multipart form. `take` gets each field first and returns whether
/// it kept it; the others cannot repeat.
pub(crate) fn read_form(
    request: &HttpRequest,
    take: &mut dyn FnMut(&str, &[u8]) -> bool,
) -> Result<std::result::Result<Form, Box<HttpResponse>>> {
    let mut parts: HashMap<String, Part> = HashMap::new();
    let mut voices = VoiceFields::default();
    let mut fields = 0;
    let mut duplicate: Option<String> = None;
    let form = multipart::parse(
        &request.header("content-type"),
        &request.body,
        Limits { max_fields: MAXIMUM_FIELDS + VoiceFields::MAXIMUM, unique_names: false },
        &mut |field| {
            // rusty-gufo: recordings of known speakers have a limit of their
            // own.
            if voices.take(&field.name, field.content) {
                return true;
            }
            fields += 1;
            if fields > MAXIMUM_FIELDS {
                return false;
            }
            if take(&field.name, field.content) {
                return true;
            }
            // Only an array can repeat. Stop before copying a second file.
            match parts.entry(field.name) {
                Entry::Occupied(entry) => {
                    duplicate = Some(entry.key().clone());
                    false
                }
                Entry::Vacant(entry) => {
                    entry.insert(Part { body: field.content.to_vec() });
                    true
                }
            }
        },
    );
    let message = match (form, duplicate) {
        (Ok(()), _) => return Ok(Ok(Form { parts, voices })),
        (Err(Failure::NotFormData | Failure::Boundary), _) => {
            return Ok(Err(Box::new(error(
                400,
                "Bad Request",
                "Content-Type must be multipart/form-data with a boundary",
                "invalid_content_type",
            ))));
        }
        (Err(Failure::NoMemory), _) => {
            return Err(Error::runtime("Rust multipart parser failed internally"));
        }
        // The field handler stops at a repeated name and at one field too
        // many.
        (Err(Failure::Stopped), Some(name)) => format!("multipart field is duplicated: {name}"),
        (Err(Failure::TooManyFields | Failure::Stopped), _) => {
            "multipart request contains too many fields".into()
        }
        (Err(Failure::Malformed(message)), _) => message.to_owned(),
        // The parser leaves repeated names to the handler.
        (Err(Failure::Duplicate(_)), _) => String::new(),
    };
    Ok(Err(Box::new(error(400, "Bad Request", &message, "invalid_multipart"))))
}

fn transcribe(request: &HttpRequest, service: &Arc<AsrService>) -> Result<HttpResponse> {
    let mut requested = TranscriptionFields { segments: false, words: false };
    let mut invalid_granularity = false;
    let form = read_form(request, &mut |name, content| {
        if name != "timestamp_granularities[]" {
            return false;
        }
        match content {
            b"segment" => requested.segments = true,
            b"word" => requested.words = true,
            _ => invalid_granularity = true,
        }
        true
    })?;
    let Form { parts, voices } = match form {
        Ok(form) => form,
        Err(refusal) => return Ok(*refusal),
    };
    // As in vLLM and the other OpenAI-compatible servers, unknown fields are
    // ignored.
    let Some(file) = parts.get("file").filter(|f| !f.body.is_empty()) else {
        return Ok(error(
            400,
            "Bad Request",
            "a non-empty audio 'file' is required",
            "missing_file",
        ));
    };
    if let Some(model) = parts.get("model")
        && !std::str::from_utf8(&model.body).is_ok_and(|model| service.serves_model(model))
    {
        return Ok(error(400, "Bad Request", "unsupported transcription model", "invalid_model"));
    }
    let language = parts.get("language");
    let prompt = parts.get("prompt");
    if language.is_some_and(|l| l.body.len() > MAXIMUM_TEXT_FIELD_BYTES)
        || prompt.is_some_and(|p| p.body.len() > MAXIMUM_TEXT_FIELD_BYTES)
    {
        return Ok(error(
            400,
            "Bad Request",
            "transcription text fields exceed 16384 bytes",
            "field_too_large",
        ));
    }
    let format = parts
        .get("response_format")
        .map_or_else(|| "json".to_owned(), |f| String::from_utf8_lossy(&f.body).into_owned());
    let diarized = format == "diarized_json";
    if format != "json" && format != "text" && format != "verbose_json" && !diarized {
        return Ok(error(
            400,
            "Bad Request",
            "response_format must be json, text, verbose_json, or diarized_json",
            "invalid_response_format",
        ));
    }
    if let Some(temperature) = parts.get("temperature")
        && !parse_double(&temperature.body).is_some_and(|v| v.is_finite() && v == 0.0)
    {
        return Ok(error(
            400,
            "Bad Request",
            "transcription supports temperature 0 only",
            "invalid_temperature",
        ));
    }
    if invalid_granularity {
        return Ok(error(
            400,
            "Bad Request",
            "timestamp_granularities[] must be segment or word",
            "invalid_timestamp_granularity",
        ));
    }
    if !requested.segments && !requested.words {
        requested = TranscriptionFields::default();
    } else if format != "verbose_json" {
        return Ok(error(
            400,
            "Bad Request",
            "timestamp_granularities[] requires verbose_json",
            "unsupported_option",
        ));
    }
    // `include[]` only requests logprobs, which this server cannot return.
    if parts.contains_key("include[]") {
        return Ok(error(
            400,
            "Bad Request",
            "transcription logprobs are not supported",
            "unsupported_option",
        ));
    }
    // rusty-gufo: names of known speakers for the segments.
    let set = parts.get("known_speakers");
    if !diarized && (set.is_some() || !voices.is_empty()) {
        return Ok(error(
            400,
            "Bad Request",
            "known speakers require diarized_json",
            "unsupported_option",
        ));
    }
    let mut stream = false;
    if let Some(value) = parts.get("stream") {
        if value.body != b"true" && value.body != b"false" {
            return Ok(error(
                400,
                "Bad Request",
                "'stream' must be true or false",
                "invalid_parameter_type",
            ));
        }
        stream = value.body == b"true";
    }
    if stream && format != "json" && !diarized {
        return Ok(error(
            400,
            "Bad Request",
            "streaming transcription requires json or diarized_json",
            "invalid_response_format",
        ));
    }
    // The model's budget and limit (Gufo #1869).
    let mut maximum_tokens = service.default_new_tokens();
    if let Some(value) = parts.get("max_tokens") {
        match parse_positive_size(&value.body, service.maximum_new_tokens()) {
            Some(parsed) => maximum_tokens = parsed,
            None => {
                return Ok(error(
                    400,
                    "Bad Request",
                    &format!("max_tokens must be between 1 and {}", service.maximum_new_tokens()),
                    "invalid_max_tokens",
                ));
            }
        }
    }
    // Every model gets mono audio at its declared rate, whatever the client
    // uploaded: Open WebUI sends MP3, browsers record WebM (Gufo #1418). The
    // upload is resampled once, straight to that rate; 16 kHz goes in
    // `pcm16k`, any other rate in a mono float32 WAV (Gufo #1870).
    let cancelled = || request.is_cancelled.as_ref().is_some_and(|c| c());
    let decode_begin = Instant::now();
    let audio = match decode_transcription_audio(
        &file.body,
        &mut || cancelled(),
        service.maximum_audio_seconds(),
    ) {
        // Out-of-range float samples can resample past the float range.
        Ok(audio) => match resample_for_transcription(&audio, service.input_sample_rate()) {
            Ok(audio) => audio,
            Err(message) => {
                return Ok(error(400, "Bad Request", &message, "invalid_audio_input"));
            }
        },
        Err(message) => {
            if cancelled() {
                return Ok(error(
                    499,
                    "Client Closed Request",
                    "transcription cancelled",
                    "cancelled",
                ));
            }
            return Ok(error(400, "Bad Request", &message, "invalid_audio_input"));
        }
    };
    let decode_ms = decode_begin.elapsed().as_secs_f64() * 1000.0;
    let known = match known_speakers(service, set.map(|set| &set.body[..]), &voices, &cancelled) {
        Ok(known) => known,
        Err(refusal) => return Ok(*refusal),
    };
    let input = TranscriptionRequest {
        wav: audio.wav,
        context: text(prompt),
        language: language
            .filter(|l| !l.body.is_empty())
            .map(|l| String::from_utf8_lossy(&l.body).into_owned()),
        max_new_tokens: maximum_tokens,
        pcm16k: audio.pcm16k,
    };
    if stream {
        return Ok(streaming_transcription(request, service, input, diarized, known));
    }
    let transcribed = if diarized {
        service.transcribe_speakers(&input, known.as_deref(), None, &cancelled)
    } else {
        service.transcribe(&input, None, &cancelled)
    };
    let mut result = match transcribed {
        Ok(result) => result,
        Err(failure) => {
            if cancelled() {
                return Ok(error(
                    499,
                    "Client Closed Request",
                    "transcription cancelled",
                    "cancelled",
                ));
            }
            if let Some(code) = invalid_input_code(&failure) {
                return Ok(error(400, "Bad Request", &failure.message, code));
            }
            return Ok(error(
                500,
                "Internal Server Error",
                &failure.message,
                "transcription_failed",
            ));
        }
    };
    result.timings.decode_audio_ms += decode_ms;
    let mut response = if format == "text" {
        HttpResponse::new(200, "OK", result.text.clone())
            .with_header("Content-Type", "text/plain; charset=utf-8")
    } else {
        let mut body = Value::object().with("text", result.text.as_str());
        if format == "verbose_json" || diarized {
            body.set("task", "transcribe");
            body.set("language", result.language.to_ascii_lowercase());
            if let Err(message) = append_transcription_timestamps(&result, &mut body, requested) {
                return Ok(error(
                    500,
                    "Internal Server Error",
                    &message,
                    "invalid_transcription_result",
                ));
            }
        }
        if diarized {
            diarize(&mut body);
        }
        HttpResponse::new(200, "OK", body.dump()?)
    };
    response = response
        .with_header("X-Gufo-Schema", AUDIO_ASR_API_SCHEMA)
        .with_header("X-Gufo-ASR-Backend", service.backend_name())
        .with_header("Server-Timing", server_timing(&result.timings));
    response.log_details = format!(
        "model={} chunks={} audio_tokens={} generated_tokens={} audio_ms={} feature_ms={:.6} \
         encoder_ms={:.6} decoder_ms={:.6}",
        service.model_id(),
        result.chunks,
        result.audio_tokens,
        result.generated_tokens(),
        1000 * result.audio_samples as u64 / u64::from(result.sample_rate.max(1)),
        result.timings.feature_extraction_ms,
        result.timings.audio_encoder_ms,
        result.timings.text_decoder_ms
    );
    if result.timings.diarization_ms > 0.0 {
        response.log_details += &format!(" diarization_ms={:.6}", result.timings.diarization_ms);
    }
    Ok(response)
}

fn streaming_transcription(
    request: &HttpRequest,
    service: &Arc<AsrService>,
    input: TranscriptionRequest,
    diarized: bool,
    known: Option<Arc<KnownSpeakers>>,
) -> HttpResponse {
    let log = Arc::new(Mutex::new(StreamLog::default()));
    let mut response = HttpResponse::new(200, "OK", Vec::new())
        .with_header("Content-Type", "text/event-stream")
        .with_header("Cache-Control", "no-cache")
        .with_header("X-Accel-Buffering", "no")
        .with_header("X-Gufo-Schema", AUDIO_ASR_API_SCHEMA)
        .with_header("X-Gufo-ASR-Backend", service.backend_name());
    response.stream_log = Some(log.clone());
    let service = service.clone();
    let cancelled = request.is_cancelled.clone();
    response.streaming_body = Some(Box::new(move |write: &mut BodyWriter<'_>| {
        let connected = Cell::new(true);
        let write = RefCell::new(write);
        let send = |event: Value| {
            if !connected.get() {
                return false;
            }
            let frame =
                format!("event: {}\ndata: {}\n\n", event.member_str("type", ""), dump(&event));
            let sent = (write.borrow_mut())(frame.as_bytes());
            connected.set(sent);
            sent
        };
        // Committed SSE deltas cannot be retracted: a transcript that changes
        // its committed prefix fails the stream (C++ throws).
        let prefix_changed = Cell::new(false);
        let mut published = String::new();
        let mut progress = |text: &str| {
            if !text.starts_with(published.as_str()) {
                prefix_changed.set(true);
                return false;
            }
            if text.len() == published.len() {
                return connected.get();
            }
            let event = Value::object()
                .with("type", "transcript.text.delta")
                .with("delta", &text[published.len()..]);
            published = text.to_owned();
            send(event)
        };
        let stop = || !connected.get() || cancelled.as_ref().is_some_and(|c| c());
        let outcome = if diarized {
            service.transcribe_speakers(&input, known.as_deref(), Some(&mut progress), &stop)
        } else {
            service.transcribe(&input, Some(&mut progress), &stop)
        };
        if prefix_changed.get() {
            return Err(Error::runtime("ASR transcript changed its committed prefix"));
        }
        let result = match outcome {
            Ok(result) => result,
            Err(failure) => {
                if stop() {
                    log.lock().unwrap_or_else(|e| e.into_inner()).error_code = "cancelled".into();
                    return Ok(());
                }
                let code = invalid_input_code(&failure).unwrap_or("transcription_failed");
                log.lock().unwrap_or_else(|e| e.into_inner()).error_code = code.into();
                let sent = send(
                    Value::object()
                        .with("type", "error")
                        .with("code", code)
                        .with("message", failure.message),
                );
                log.lock().unwrap_or_else(|e| e.into_inner()).error_event_sent = sent;
                return Ok(());
            }
        };
        let fail = |code: &str, message: &str| {
            log.lock().unwrap_or_else(|e| e.into_inner()).error_code = code.into();
            let sent = send(
                Value::object().with("type", "error").with("code", code).with("message", message),
            );
            log.lock().unwrap_or_else(|e| e.into_inner()).error_event_sent = sent;
        };
        let mut done =
            Value::object().with("type", "transcript.text.done").with("text", result.text.as_str());
        if let Err(message) =
            append_transcription_timestamps(&result, &mut done, TranscriptionFields::default())
        {
            fail("invalid_transcription_result", &message);
            return Ok(());
        }
        // A final text that revises the streamed prefix fails the stream with
        // an error event (Gufo #1869).
        let committed = progress(&result.text);
        if prefix_changed.get() {
            fail("transcription_failed", "ASR transcript changed its committed prefix");
            return Ok(());
        }
        if !committed {
            return Ok(());
        }
        // The validated segments follow the deltas, before the full result.
        if diarized {
            diarize(&mut done);
            for segment in done.find("segments").map_or(&[][..], Value::items) {
                if !send(segment.clone()) {
                    log.lock().unwrap_or_else(|e| e.into_inner()).error_code = "cancelled".into();
                    return Ok(());
                }
            }
        }
        send(done);
        log.lock().unwrap_or_else(|e| e.into_inner()).details = format!(
            "model={} chunks={} generated_tokens={}",
            service.model_id(),
            result.chunks,
            result.generated_tokens()
        );
        Ok(())
    }));
    response
}

pub fn is_audio_asr_api_path(path: &str) -> bool {
    path == TRANSCRIPTIONS_PATH
}

pub fn handle_audio_asr_api_request(
    request: &HttpRequest,
    service: &Arc<AsrService>,
) -> Result<HttpResponse> {
    if request.path == TRANSCRIPTIONS_PATH && request.method == "POST" {
        return transcribe(request, service);
    }
    Ok(error(
        405,
        "Method Not Allowed",
        "HTTP method is not supported for this transcription endpoint",
        "method_not_allowed",
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn general_format_matches_ostream() {
        for (value, expected) in [
            (0.0, "0"),
            (10.0, "10"),
            (20.5, "20.5"),
            (0.1, "0.1"),
            (123_456.0, "123456"),
            (1_234_567.0, "1.23457e+06"),
            (0.000_123_456, "0.000123456"),
            (0.000_012_345_6, "1.23456e-05"),
            (1.234_567, "1.23457"),
            (999_999.5, "1e+06"),
        ] {
            assert_eq!(format_general(value), expected, "{value}");
        }
    }

    #[test]
    fn numeric_fields_follow_from_chars() {
        assert_eq!(parse_positive_size(b"42", 512), Some(42));
        for invalid in [&b""[..], b"0", b"513", b"+1", b"-1", b" 1", b"1x"] {
            assert_eq!(parse_positive_size(invalid, 512), None);
        }
        assert_eq!(parse_double(b"0"), Some(0.0));
        assert_eq!(parse_double(b"-0.0"), Some(-0.0));
        assert_eq!(parse_double(b"+0"), None);
        assert_eq!(parse_double(b" 0"), None);
    }
}
