//! Streaming speech WebSockets (`src/cli/serve/tts_websocket.cpp`,
//! `asr_websocket.cpp`): the vLLM-Omni text-to-speech protocol on
//! `/v1/audio/speech/stream` and OpenAI realtime transcription on
//! `/v1/realtime`, live for models that transcribe while audio arrives and
//! with optional server turn detection (`server_vad`).

use std::sync::Arc;

use gufo_core::json::{self, Value};
use gufo_core::text::Result;

use crate::asr_model::{self, AudioBuffer, LiveTranscription, TranscriptionRequest};
use crate::asr_service::AsrService;
use crate::audio_stream::decode_audio_base64;
use crate::audio_tts_api::{
    buffered_speech, prepare_speech, stream_speech, validate_audio_tts_request,
};
use crate::http::websocket::{WebSocket, upgrade_websocket};
use crate::http::{HttpRequest, HttpResponse};
use crate::logging;
use crate::tts_model::{ConditioningMode, take_speech_segments};
use crate::tts_service::TtsService;
use crate::voice_activity::{
    MIN_SPEECH_MS, VoiceActivity, parse_turn_detection, turn_detection_json,
};

fn dump(value: &Value) -> String {
    value.dump().unwrap_or_default()
}

fn speech_request(body: &Value) -> HttpRequest {
    HttpRequest {
        method: "POST".into(),
        path: "/v1/audio/speech".into(),
        body: dump(body).into_bytes(),
        ..HttpRequest::default()
    }
}

/// What the message loop does next.
enum Flow {
    Continue,
    /// `session.close`: end the session normally.
    Break,
    /// The socket is gone.
    Return,
    /// Synthesis failed: close with 1011.
    Fail,
}

struct TtsSession<'a> {
    socket: &'a WebSocket,
    service: &'a TtsService,
    id: &'a str,
    config: Value,
    configured: bool,
    in_utterance: bool,
    streaming: bool,
    granularity: String,
    pending: String,
    input_bytes: usize,
    utterance: usize,
    sentence: usize,
}

impl TtsSession<'_> {
    fn error(&self, message: &str) -> bool {
        let event = Value::object()
            .with("type", "error")
            .with("message", message);
        self.socket.send_text(&dump(&event))
    }

    fn synthesize(&mut self, text: String) -> bool {
        if text.trim_start_matches([' ', '\r', '\n', '\t']).is_empty() {
            return true;
        }
        if self.sentence >= 64 {
            self.error("utterance exceeds 64 speech segments");
            return false;
        }
        let mut body = self.config.clone();
        body.set("input", text.as_str());
        let speech = speech_request(&body);
        let validation = validate_audio_tts_request(&speech, self.service);
        if validation.status != 200 {
            self.error(&String::from_utf8_lossy(&validation.body));
            return false;
        }
        let start = Value::object()
            .with("type", "audio.start")
            .with("utterance_index", self.utterance)
            .with("sentence_index", self.sentence)
            .with("sentence_text", text)
            .with("format", body.member_str("response_format", ""))
            .with("sample_rate", self.service.sample_rate());
        if !self.socket.send_text(&dump(&start)) {
            return false;
        }
        let prepared = match prepare_speech(&speech, self.service) {
            Ok(prepared) => prepared,
            Err(response) => {
                self.error(&String::from_utf8_lossy(&response.body));
                return false;
            }
        };
        let socket = self.socket;
        let cancelled = || socket.cancelled();
        if prepared.pcm {
            let streaming = self.streaming;
            let mut buffered = Vec::new();
            let mut writer = |bytes: &[u8]| {
                if streaming {
                    return socket.send_binary(bytes);
                }
                if socket.cancelled() {
                    return false;
                }
                buffered.extend_from_slice(bytes);
                true
            };
            let log = stream_speech(
                self.service,
                &prepared.synthesis,
                prepared.sse,
                &cancelled,
                &mut writer,
            );
            if !log.error_code.is_empty() {
                self.error(&log.error_code);
                return false;
            }
            if !streaming && !socket.send_binary(&buffered) {
                return false;
            }
        } else {
            let response = buffered_speech(self.service, &prepared.synthesis, &cancelled);
            if response.status != 200 {
                self.error(&String::from_utf8_lossy(&response.body));
                return false;
            }
            if !socket.send_binary(&response.body) {
                return false;
            }
        }
        let done = Value::object()
            .with("type", "audio.done")
            .with("utterance_index", self.utterance)
            .with("sentence_index", self.sentence);
        self.sentence += 1;
        socket.send_text(&dump(&done))
    }

    fn configure(&mut self, message: &Value) -> std::result::Result<(), String> {
        if self.in_utterance {
            return Err("finish the utterance before reconfiguring".into());
        }
        let mut next = Value::object();
        let mut split = "none".to_owned();
        let mut stream_audio = false;
        for (name, value) in message.members() {
            match name.as_str() {
                "type" => {}
                "split_granularity" => {
                    if !value.is_string() || !matches!(value.str(), "none" | "sentence" | "clause")
                    {
                        return Err("split_granularity must be none, sentence or clause".into());
                    }
                    split = value.str().to_owned();
                }
                "stream_audio" => {
                    if !value.is_bool() {
                        return Err("stream_audio must be boolean".into());
                    }
                    stream_audio = value.as_bool(false);
                }
                "word_timestamps" => {
                    if !value.is_bool() || value.as_bool(false) {
                        return Err("timestamps are not supported".into());
                    }
                }
                "input" | "stream_format" => return Err("use input.text and stream_audio".into()),
                "ref_audio" => next.set("reference_audio", value.clone()),
                "ref_text" => next.set("reference_text", value.clone()),
                "x_vector_only_mode" => {
                    if !value.is_bool() {
                        return Err("x_vector_only_mode must be boolean".into());
                    }
                    next.set(
                        "voice_clone_mode",
                        if value.as_bool(false) {
                            "speaker_embedding_only"
                        } else {
                            "icl"
                        },
                    );
                }
                "task_type" => {
                    let c = self.service.conditioning();
                    let matches = value.is_string()
                        && match value.str() {
                            "Base" => {
                                c.reference_audio != ConditioningMode::Unsupported
                                    || c.reference_presets
                            }
                            "VoiceDesign" => c.instructions == ConditioningMode::Required,
                            "CustomVoice" => {
                                c.unconditioned && c.instructions != ConditioningMode::Required
                            }
                            _ => false,
                        };
                    if !matches {
                        return Err("task_type does not match the loaded checkpoint".into());
                    }
                }
                _ => next.set(name, value.clone()),
            }
        }
        if next.find("model").is_none() {
            next.set("model", self.service.model_id());
        }
        if next.find("response_format").is_none() {
            next.set("response_format", "wav");
        }
        if stream_audio && next.member_str("response_format", "") != "pcm" {
            return Err("stream_audio requires response_format pcm".into());
        }
        next.set("input", "validate");
        let validation = validate_audio_tts_request(&speech_request(&next), self.service);
        if validation.status != 200 {
            return Err(String::from_utf8_lossy(&validation.body).into_owned());
        }
        self.config = next;
        self.granularity = split;
        self.streaming = stream_audio;
        self.configured = true;
        Ok(())
    }

    fn handle(&mut self, raw: &str) -> std::result::Result<Flow, String> {
        let message = json::parse_str(raw).map_err(|e| e.message().to_owned())?;
        if !message.is_object() {
            return Err("message must be an object".into());
        }
        let kind = message.member_str("type", "");
        if kind != "session.config" {
            for (name, _) in message.members() {
                if name != "type" && !(kind == "input.text" && name == "text") {
                    return Err(format!("unsupported speech stream field: {name}"));
                }
            }
        }
        match kind.as_str() {
            "session.close" => Ok(Flow::Break),
            "session.config" => {
                self.configure(&message)?;
                Ok(Flow::Continue)
            }
            "input.text" => {
                if !self.configured {
                    return Err("send session.config first".into());
                }
                let Some(text) = message.find("text").filter(|t| t.is_string()) else {
                    return Err("input.text requires text".into());
                };
                if text.str().len() > (16 << 10) - self.input_bytes {
                    return Err("utterance exceeds 16384 UTF-8 bytes".into());
                }
                self.input_bytes += text.str().len();
                self.in_utterance = true;
                self.pending.push_str(text.str());
                let granularity = self.granularity.clone();
                for part in take_speech_segments(&mut self.pending, &granularity, false) {
                    if !self.synthesize(part) {
                        return Ok(Flow::Fail);
                    }
                }
                Ok(Flow::Continue)
            }
            "input.done" => {
                if !self.configured {
                    return Err("send session.config first".into());
                }
                let granularity = self.granularity.clone();
                for part in take_speech_segments(&mut self.pending, &granularity, true) {
                    if !self.synthesize(part) {
                        return Ok(Flow::Fail);
                    }
                }
                let done = Value::object()
                    .with("type", "session.done")
                    .with("utterance_index", self.utterance)
                    .with("total_sentences", self.sentence);
                self.utterance += 1;
                if !self.socket.send_text(&dump(&done)) {
                    return Ok(Flow::Return);
                }
                logging::info(
                    "tts",
                    &format!(
                        "request={} event=utterance_complete segments={} input_bytes={}",
                        self.id, self.sentence, self.input_bytes
                    ),
                );
                self.sentence = 0;
                self.input_bytes = 0;
                self.in_utterance = false;
                Ok(Flow::Continue)
            }
            _ => Err("unsupported speech stream event".into()),
        }
    }
}

fn tts_session(socket: &WebSocket, service: &TtsService, id: &str) {
    let mut session = TtsSession {
        socket,
        service,
        id,
        config: Value::object(),
        configured: false,
        in_utterance: false,
        streaming: false,
        granularity: "none".into(),
        pending: String::new(),
        input_bytes: 0,
        utterance: 0,
        sentence: 0,
    };
    while let Some(raw) = socket.receive() {
        match session.handle(&raw) {
            Ok(Flow::Continue) => {}
            Ok(Flow::Break) => break,
            Ok(Flow::Return) => return,
            Ok(Flow::Fail) => {
                socket.close(1011);
                return;
            }
            Err(message) => {
                if !session.error(&message) {
                    return;
                }
            }
        }
    }
}

/// `/v1/audio/speech/stream`.
pub fn handle_tts_websocket(
    request: &HttpRequest,
    service: &Arc<TtsService>,
) -> Result<HttpResponse> {
    let service = service.clone();
    let id = request.request_id.clone();
    Ok(upgrade_websocket(
        request,
        Box::new(move |socket: &WebSocket| tts_session(socket, &service, &id)),
    ))
}

/// Rejects members of `object` outside `allowed`.
fn members(object: &Value, allowed: &[&str]) -> std::result::Result<(), String> {
    if !object.is_object() {
        return Err("configuration must be an object".into());
    }
    match object
        .members()
        .iter()
        .find(|(name, _)| !allowed.contains(&name.as_str()))
    {
        Some((name, _)) => Err(format!("unsupported transcription field: {name}")),
        None => Ok(()),
    }
}

const MAXIMUM_AUDIO_BYTES: usize = 120 * 24000 * 2;
/// The input rate of realtime sessions.
const REALTIME_RATE: u32 = 24000;
/// A commit needs at least 100 ms of audio.
const MINIMUM_COMMIT_BYTES: usize = 2400 * 2;

/// Mono floats of little-endian PCM16 bytes (`Pcm16`).
fn pcm16(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| f32::from(i16::from_le_bytes(*pair)) / 32768.0)
        .collect()
}

/// Live transcription models are English-only (`English`).
fn english(language: Option<&str>) -> bool {
    language.is_none_or(|language| {
        let lower = language.to_ascii_lowercase();
        lower == "en" || lower == "english"
    })
}

fn transcription_delta(item: &str, text: &str) -> Value {
    Value::object()
        .with("type", "conversation.item.input_audio_transcription.delta")
        .with("item_id", item)
        .with("content_index", 0)
        .with("delta", text)
}

struct AsrSession<'a> {
    socket: &'a WebSocket,
    service: &'a AsrService,
    id: &'a str,
    sequence: usize,
    item_sequence: usize,
    previous_item: String,
    audio_bytes: Vec<u8>,
    /// Live transcription decodes text while audio arrives; the deltas
    /// belong to the item the next commit creates. `live_bytes` counts its
    /// input.
    live: Option<Box<dyn LiveTranscription + 'a>>,
    live_bytes: usize,
    language: Option<String>,
    prompt: String,
    /// Server turn detection: speech commits itself after its trailing
    /// silence; audio before speech waits in `ring` for the prefix padding.
    vad: Option<VoiceActivity>,
    ring: Vec<u8>,
    config: Value,
}

impl<'a> AsrSession<'a> {
    fn send(&mut self, mut event: Value) -> bool {
        self.sequence += 1;
        event.set("event_id", format!("event_{}_{}", self.id, self.sequence));
        self.socket.send_text(&dump(&event))
    }

    fn session_event(&mut self, kind: &str) -> bool {
        let event = Value::object()
            .with("type", kind)
            .with("session", self.config.clone());
        self.send(event)
    }

    fn error(&mut self, message: &str, client_event: &str) -> bool {
        let mut detail = Value::object()
            .with("type", "invalid_request_error")
            .with("code", "invalid_audio_event")
            .with("message", message);
        if !client_event.is_empty() {
            detail.set("event_id", client_event);
        }
        let event = Value::object().with("type", "error").with("error", detail);
        self.send(event)
    }

    fn previous_item_value(&self) -> Value {
        if self.previous_item.is_empty() {
            Value::Null
        } else {
            Value::from(self.previous_item.as_str())
        }
    }

    /// The item the next commit creates.
    fn next_item(&self) -> String {
        format!("item_{}_{}", self.id, self.item_sequence + 1)
    }

    /// Drops the uncommitted utterance.
    fn drop_audio(&mut self) {
        self.audio_bytes.clear();
        self.live = None;
        self.live_bytes = 0;
    }

    fn update(&mut self, message: &Value) -> std::result::Result<bool, String> {
        members(message, &["type", "event_id", "session"])?;
        if !self.audio_bytes.is_empty() || self.live.is_some() {
            return Err("commit or clear audio before session.update".into());
        }
        let Some(session) = message.find("session") else {
            return Err("session.update requires session".into());
        };
        members(session, &["type", "audio", "include"])?;
        if session
            .find("type")
            .is_some_and(|k| !k.is_string() || k.str() != "transcription")
        {
            return Err("only transcription sessions are supported".into());
        }
        if session
            .find("include")
            .is_some_and(|i| !i.is_array() || !i.items().is_empty())
        {
            return Err("transcription logprobs are not supported".into());
        }
        let mut next = self.config.clone();
        let mut next_language = self.language.clone();
        let mut next_prompt = self.prompt.clone();
        let mut next_vad = None;
        let mut vad_changed = false;
        if let Some(audio) = session.find("audio") {
            members(audio, &["input"])?;
            if let Some(input) = audio.find("input") {
                members(
                    input,
                    &[
                        "format",
                        "transcription",
                        "turn_detection",
                        "noise_reduction",
                    ],
                )?;
                if let Some(format) = input.find("format") {
                    members(format, &["type", "rate"])?;
                    if format.member_str("type", "") != "audio/pcm"
                        || format
                            .find("rate")
                            .is_some_and(|r| !r.is_number() || r.as_double(0.0) != 24000.0)
                    {
                        return Err("realtime input requires mono PCM16 at 24000 Hz".into());
                    }
                }
                if input.find("noise_reduction").is_some_and(|o| !o.is_null()) {
                    return Err("noise_reduction must be null".into());
                }
                if let Some(detection) = input.find("turn_detection") {
                    next_vad = parse_turn_detection(detection)?;
                    vad_changed = true;
                    next.member_mut("audio")
                        .member_mut("input")
                        .set("turn_detection", turn_detection_json(next_vad.as_ref()));
                }
                if let Some(transcription) = input.find("transcription") {
                    members(transcription, &["model", "language", "prompt"])?;
                    for (name, value) in transcription.members() {
                        if !value.is_string() {
                            return Err(format!("{name} must be a string"));
                        }
                        if name == "model" && !self.service.serves_model(value.str()) {
                            return Err("unsupported transcription model".into());
                        }
                        if name == "language" {
                            next_language =
                                (!value.str().is_empty()).then(|| value.str().to_owned());
                        }
                        if name == "prompt" {
                            next_prompt = value.str().to_owned();
                        }
                        next.member_mut("audio")
                            .member_mut("input")
                            .member_mut("transcription")
                            .set(name, value.clone());
                    }
                }
            }
        }
        if next_prompt.len() > 16384 || next_language.as_ref().is_some_and(|l| l.len() > 64) {
            return Err("transcription configuration exceeds its text limit".into());
        }
        self.config = next;
        self.prompt = next_prompt;
        self.language = next_language;
        if vad_changed {
            self.ring.clear();
            self.vad = next_vad.map(|settings| VoiceActivity::new(settings, REALTIME_RATE));
        }
        Ok(self.session_event("session.updated"))
    }

    /// Takes appended audio: text arrives while it is pushed when the
    /// session transcribes live (a model with live transcription, no prompt,
    /// the language unset or English); otherwise the audio waits for the
    /// commit. `Ok(false)` once the socket is gone.
    fn push(&mut self, bytes: &[u8]) -> std::result::Result<bool, String> {
        if bytes.is_empty() {
            return Ok(true);
        }
        if self.live.is_none()
            && self.audio_bytes.is_empty()
            && self.service.supports_live()
            && self.prompt.is_empty()
            && english(self.language.as_deref())
        {
            let service = self.service;
            self.live = Some(service.create_live_transcription(REALTIME_RATE)?);
        }
        let Some(mut live) = self.live.take() else {
            self.audio_bytes.extend_from_slice(bytes);
            return Ok(true);
        };
        let item = self.next_item();
        self.live_bytes += bytes.len();
        let mut sent = true;
        let pushed = live.push(&pcm16(bytes), &mut |text: &str| {
            sent = self.send(transcription_delta(&item, text));
            sent
        });
        let failure = match pushed {
            Ok(true) => {
                self.live = Some(live);
                return Ok(true);
            }
            Ok(false) => String::new(),
            Err(failure) => failure,
        };
        self.live_bytes = 0;
        if !sent {
            return Ok(false);
        }
        Err(format!("live transcription failed: {failure}"))
    }

    /// `input_audio_buffer.append`; with server turn detection the audio
    /// before speech waits for the start, which emits
    /// `input_audio_buffer.speech_started`, and the end of a turn commits
    /// it, or drops it as noise.
    fn append(&mut self, message: &Value) -> std::result::Result<bool, String> {
        members(message, &["type", "event_id", "audio"])?;
        let limit = MAXIMUM_AUDIO_BYTES
            .saturating_sub(self.audio_bytes.len())
            .saturating_sub(self.live_bytes);
        let bytes = message
            .find("audio")
            .filter(|a| a.is_string())
            .and_then(|a| decode_audio_base64(a.str().as_bytes(), limit))
            .filter(|b| b.len() % 2 == 0)
            .ok_or("invalid PCM16 audio or 120-second input buffer exceeded")?;
        let Some(vad) = self.vad.as_mut() else {
            return self.push(&bytes);
        };
        let events = vad.push(&pcm16(&bytes));
        let mut cursor = 0;
        for event in events {
            // Events of one piece come in stream order.
            let at = bytes.len().min(event.offset * 2).max(cursor);
            let item = self.next_item();
            let ms = (event.sample * 1000 / u64::from(REALTIME_RATE)) as i64;
            if event.start {
                let started = Value::object()
                    .with("item_id", item)
                    .with("type", "input_audio_buffer.speech_started")
                    .with("audio_start_ms", ms);
                if !self.send(started) {
                    return Ok(false);
                }
                self.ring.extend_from_slice(&bytes[cursor..at]);
                let ring = std::mem::take(&mut self.ring);
                match self.push(&ring) {
                    Ok(true) => {}
                    Ok(false) => return Ok(false),
                    Err(error) => {
                        self.ring = ring;
                        return Err(error);
                    }
                }
            } else {
                if !self.push(&bytes[cursor..at])? {
                    return Ok(false);
                }
                let stopped = Value::object()
                    .with("item_id", item)
                    .with("type", "input_audio_buffer.speech_stopped")
                    .with("audio_end_ms", ms);
                if !self.send(stopped) {
                    return Ok(false);
                }
                if event.voiced_ms < MIN_SPEECH_MS {
                    // Too little speech is noise: drop the utterance.
                    self.drop_audio();
                    let cleared = Value::object().with("type", "input_audio_buffer.cleared");
                    if !self.send(cleared) {
                        return Ok(false);
                    }
                } else if self.audio_bytes.len() + self.live_bytes >= MINIMUM_COMMIT_BYTES
                    && !self.commit()?
                {
                    return Ok(false);
                }
            }
            cursor = at;
        }
        if self.vad.as_ref().is_some_and(VoiceActivity::speaking) {
            return self.push(&bytes[cursor..]);
        }
        // Prefix padding plus the 60 ms that confirm a start.
        self.ring.extend_from_slice(&bytes[cursor..]);
        let padding = self
            .vad
            .as_ref()
            .map_or(0, |vad| vad.settings().prefix_padding_ms);
        let keep = (padding + 60) as usize * REALTIME_RATE as usize / 1000 * 2;
        if self.ring.len() > keep {
            self.ring.drain(..self.ring.len() - keep);
        }
        Ok(true)
    }

    /// Closes the buffered utterance as the next item and transcribes it;
    /// `Ok(false)` once the socket is gone.
    fn commit(&mut self) -> std::result::Result<bool, String> {
        self.item_sequence += 1;
        let item = format!("item_{}_{}", self.id, self.item_sequence);
        let committed = Value::object()
            .with("type", "input_audio_buffer.committed")
            .with("item_id", item.as_str())
            .with("previous_item_id", self.previous_item_value());
        if !self.send(committed) {
            return Ok(false);
        }
        let mut created_item = json::parse_str(
            r#"{"type":"message","role":"user","status":"completed","content":[{"type":"input_audio","transcript":null}]}"#,
        )
        .map_err(|e| e.message().to_owned())?;
        created_item.set("id", item.as_str());
        let created = Value::object()
            .with("type", "conversation.item.created")
            .with("previous_item_id", self.previous_item_value())
            .with("item", created_item);
        if !self.send(created) {
            return Ok(false);
        }
        self.previous_item = item.clone();
        if let Some(live) = self.live.take() {
            return Ok(self.finish_live(live, &item));
        }
        let audio = AudioBuffer {
            sample_rate: REALTIME_RATE,
            channels: 1,
            samples: pcm16(&self.audio_bytes),
        };
        self.audio_bytes.clear();
        let pcm = asr_model::resample_mono_16k(&audio)?;
        let samples = pcm.len();
        let transcription = TranscriptionRequest {
            context: self.prompt.clone(),
            language: self.language.clone(),
            pcm16k: pcm,
            ..TranscriptionRequest::default()
        };
        let socket = self.socket;
        let service = self.service;
        let mut published = String::new();
        let outcome = {
            let mut on_text = |text: &str| {
                if !text.starts_with(published.as_str()) {
                    return false;
                }
                if text.len() == published.len() {
                    return !socket.cancelled();
                }
                let delta = transcription_delta(&item, &text[published.len()..]);
                published = text.to_owned();
                self.send(delta)
            };
            service.transcribe(&transcription, Some(&mut on_text), &|| socket.cancelled())
        };
        if socket.cancelled() {
            return Ok(false);
        }
        let ok = outcome.is_ok();
        let mut completed = Value::object()
            .with(
                "type",
                if ok {
                    "conversation.item.input_audio_transcription.completed"
                } else {
                    "conversation.item.input_audio_transcription.failed"
                },
            )
            .with("item_id", item.as_str())
            .with("content_index", 0);
        let chunks = match &outcome {
            Ok(result) => {
                completed.set("transcript", result.text.as_str());
                result.chunks
            }
            Err(failure) => {
                completed.set("error", transcription_failed(&failure.message));
                0
            }
        };
        if !self.send(completed) {
            return Ok(false);
        }
        logging::info(
            "asr",
            &format!(
                "request={} event=transcription_complete item={item} chunks={chunks} \
                 audio_samples={samples} outcome={}",
                self.id,
                if ok { "completed" } else { "failed" }
            ),
        );
        Ok(true)
    }

    /// Ends a live utterance as `item`: the last deltas, then its
    /// transcript; false once the socket is gone.
    fn finish_live(&mut self, mut live: Box<dyn LiveTranscription + 'a>, item: &str) -> bool {
        let samples = self.live_bytes / 2;
        self.live_bytes = 0;
        let mut sent = true;
        let finished = live.finish(&mut |text: &str| {
            sent = self.send(transcription_delta(item, text));
            sent
        });
        if !sent || self.socket.cancelled() {
            return false;
        }
        let ok = finished == Ok(true);
        let mut completed = Value::object()
            .with(
                "type",
                if ok {
                    "conversation.item.input_audio_transcription.completed"
                } else {
                    "conversation.item.input_audio_transcription.failed"
                },
            )
            .with("item_id", item)
            .with("content_index", 0);
        if ok {
            completed.set("transcript", live.text());
        } else {
            completed.set(
                "error",
                transcription_failed(&finished.err().unwrap_or_default()),
            );
        }
        if !self.send(completed) {
            return false;
        }
        logging::info(
            "asr",
            &format!(
                "request={} event=transcription_complete item={item} live=true \
                 audio_samples={samples} outcome={}",
                self.id,
                if ok { "completed" } else { "failed" }
            ),
        );
        true
    }

    /// Handles one client event; `Ok(false)` once the socket is gone.
    fn handle(&mut self, message: &Value) -> std::result::Result<bool, String> {
        match message.member_str("type", "").as_str() {
            "session.update" => self.update(message),
            "input_audio_buffer.append" => self.append(message),
            "input_audio_buffer.clear" => {
                members(message, &["type", "event_id"])?;
                self.drop_audio();
                self.ring.clear();
                if let Some(vad) = self.vad.as_mut() {
                    *vad = VoiceActivity::new(*vad.settings(), REALTIME_RATE);
                }
                Ok(self.send(Value::object().with("type", "input_audio_buffer.cleared")))
            }
            "input_audio_buffer.commit" => {
                members(message, &["type", "event_id"])?;
                if self.audio_bytes.len() + self.live_bytes < MINIMUM_COMMIT_BYTES {
                    return Err("commit requires at least 100 ms of audio".into());
                }
                self.commit()
            }
            _ => Err("unsupported realtime transcription event".into()),
        }
    }
}

/// The error of a failed transcription event.
fn transcription_failed(message: &str) -> Value {
    Value::object()
        .with("type", "server_error")
        .with("code", "transcription_failed")
        .with("message", message)
}

fn asr_session(socket: &WebSocket, service: &AsrService, id: &str) {
    let config = json::parse_str(
        r#"{"type":"transcription","audio":{"input":{"format":{"type":"audio/pcm","rate":24000},"transcription":{},"turn_detection":null,"noise_reduction":null}}}"#,
    );
    let Ok(mut config) = config else {
        return;
    };
    config.set("id", format!("sess_{id}"));
    config
        .member_mut("audio")
        .member_mut("input")
        .member_mut("transcription")
        .set("model", service.model_id());
    let mut session = AsrSession {
        socket,
        service,
        id,
        sequence: 0,
        item_sequence: 0,
        previous_item: String::new(),
        audio_bytes: Vec::new(),
        live: None,
        live_bytes: 0,
        language: None,
        prompt: String::new(),
        vad: None,
        ring: Vec::new(),
        config,
    };
    if !session.session_event("session.created") {
        return;
    }
    while let Some(raw) = socket.receive() {
        let mut client_event = String::new();
        let outcome = json::parse_str(&raw)
            .map_err(|e| e.message().to_owned())
            .and_then(|message| {
                if !message.is_object() {
                    return Err("event must be an object".into());
                }
                client_event = message.member_str("event_id", "");
                session.handle(&message)
            });
        match outcome {
            Ok(true) => {}
            Ok(false) => return,
            Err(message) => {
                if !session.error(&message, &client_event) {
                    return;
                }
            }
        }
    }
}

/// `/v1/realtime?intent=transcription`.
pub fn handle_asr_websocket(
    request: &HttpRequest,
    service: &Arc<AsrService>,
) -> Result<HttpResponse> {
    let model = request.query_param("model");
    let intent = request.query_param("intent");
    if (!model.is_empty() && !service.serves_model(&model))
        || (!intent.is_empty() && intent != "transcription")
    {
        return Ok(HttpResponse::new(
            400,
            "Bad Request",
            r#"{"error":{"message":"unsupported realtime model or intent","code":"invalid_model"}}"#,
        ));
    }
    let service = service.clone();
    let id = request.request_id.clone();
    Ok(upgrade_websocket(
        request,
        Box::new(move |socket: &WebSocket| asr_session(socket, &service, &id)),
    ))
}
