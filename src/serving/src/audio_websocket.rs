//! Streaming speech WebSockets (`src/serving/audio/tts_websocket.cpp`,
//! `asr_websocket.cpp`): the vLLM-Omni text-to-speech protocol on
//! `/v1/audio/speech/stream`, whose session gufo-speech-stream runs over this
//! socket and the speech service, and OpenAI realtime transcription on
//! `/v1/realtime`, live for models that transcribe while audio arrives and
//! with optional server turn detection (`server_vad`).

use std::any::Any;
use std::cell::{Cell, RefCell};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;

use gufo_core::text::Result;
use gufo_ext_asr::{
    LiveDelay, LiveTranscription, LiveTranscriptionOptions, TranscriptionRequest,
    TranscriptionSegment,
};
use gufo_ext_tts::ConditioningMode;
use gufo_realtime_voice::{
    GufoRealtimeVadEvent, Known, NO_DELAY, NO_SPEAKERS, RunFailure, Segment, Transcription,
    TranscriptionHost,
};
use gufo_speech_stream::{Call, FAILED, KEEP_READING, Service, Session};

use crate::asr_service::AsrService;
use crate::audio_stream::decode_pcm16;
use crate::audio_tts_api::{
    buffered_speech, prepare_speech, stream_speech, validate_audio_tts_request,
};
use crate::http::websocket::{WebSocket, upgrade_websocket};
use crate::http::{HttpRequest, HttpResponse};
use crate::known_speakers::KnownSpeakers;
use crate::known_speakers_api::{UNKNOWN_SET, find};
use crate::logging;
use crate::speakers::LiveSpeakers;
use crate::transcription_audio::{self, AudioBuffer};
use crate::tts_service::TtsService;
use crate::voice_activity::{MIN_SPEECH_MS, VadSettings, VoiceActivity};

/// A `/v1/audio/speech` request with `body`; cancellation comes from the
/// socket.
fn speech_request(body: &str) -> HttpRequest {
    HttpRequest {
        method: "POST".into(),
        path: "/v1/audio/speech".into(),
        body: body.as_bytes().to_vec(),
        ..HttpRequest::default()
    }
}

/// A speech service call: a panic is THREW with its message, as Gufo's host
/// reports a C++ exception (`Run`), and the session goes on.
fn speech_call(call: impl FnOnce() -> Call) -> Call {
    catch_unwind(AssertUnwindSafe(call))
        .unwrap_or_else(|payload| Call::Threw(panic_text(&*payload)))
}

/// The socket and the speech service behind one speech stream session
/// (gufo-speech-stream), which owns all protocol state.
struct SpeechHost<'a> {
    socket: &'a WebSocket<'a>,
    service: &'a TtsService,
    id: &'a str,
}

impl gufo_speech_stream::Host for SpeechHost<'_> {
    fn send_text(&self, text: &str) -> bool {
        self.socket.send_text(text)
    }

    fn send_binary(&self, data: &[u8]) -> bool {
        self.socket.send_binary(data)
    }

    fn cancelled(&self) -> bool {
        self.socket.cancelled()
    }

    fn log_info(&self, line: &str) {
        logging::info("tts", &format!("request={} {line}", self.id));
    }

    fn validate(&self, body: &str) -> Call {
        speech_call(|| {
            let validation = validate_audio_tts_request(&speech_request(body), self.service);
            if validation.status == 200 {
                Call::Ok
            } else {
                Call::Failed(String::from_utf8_lossy(&validation.body).into_owned())
            }
        })
    }

    fn synthesize(
        &self,
        body: &str,
        chunked: &Cell<bool>,
        on_audio: &mut dyn FnMut(&[u8]) -> bool,
    ) -> Call {
        speech_call(|| self.speak(body, chunked, on_audio))
    }
}

impl SpeechHost<'_> {
    /// `HandleAudioTtsApiRequest`: PCM streams in chunks, other formats
    /// arrive whole.
    fn speak(
        &self,
        body: &str,
        chunked: &Cell<bool>,
        on_audio: &mut dyn FnMut(&[u8]) -> bool,
    ) -> Call {
        let failed = |response: &HttpResponse| {
            Call::Failed(String::from_utf8_lossy(&response.body).into_owned())
        };
        let prepared = match prepare_speech(&speech_request(body), self.service) {
            Ok(prepared) => prepared,
            Err(response) => return failed(&response),
        };
        let socket = self.socket;
        let cancelled = || socket.cancelled();
        if !prepared.pcm {
            let response = buffered_speech(self.service, &prepared.synthesis, &cancelled);
            if response.status != 200 {
                return failed(&response);
            }
            let _ = on_audio(&response.body);
            return Call::Ok;
        }
        chunked.set(true);
        let log =
            stream_speech(self.service, &prepared.synthesis, prepared.sse, &cancelled, on_audio);
        if log.error_code.is_empty() { Call::Ok } else { Call::Failed(log.error_code) }
    }
}

fn tts_session(socket: &WebSocket, service: &TtsService, id: &str) {
    let host = SpeechHost { socket, service, id };
    let conditioning = service.conditioning();
    let mut session = Session::new(Service {
        model_id: service.model_id().to_owned(),
        sample_rate: service.sample_rate(),
        task_base: conditioning.reference_audio != ConditioningMode::Unsupported
            || conditioning.reference_presets,
        task_voice_design: conditioning.instructions == ConditioningMode::Required,
        task_custom_voice: conditioning.unconditioned
            && conditioning.instructions != ConditioningMode::Required,
    });
    let mut close = KEEP_READING;
    while close == KEEP_READING
        && let Some(raw) = socket.receive()
    {
        // A panic closes the session as failed, as at Gufo's C boundary
        // (`gufo_ffi::guard`).
        close =
            std::panic::catch_unwind(AssertUnwindSafe(|| session.handle(&host, raw.as_bytes())))
                .unwrap_or(FAILED);
    }
    if close == FAILED {
        socket.close(FAILED);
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

/// The input rate of realtime sessions.
const REALTIME_RATE: u32 = 24000;

/// The socket and the ASR service behind one transcription session
/// (gufo-realtime-voice), which owns all protocol state and the live streams
/// and detectors it opens here.
struct AsrHost<'a> {
    socket: &'a WebSocket<'a>,
    service: &'a AsrService,
    id: &'a str,
    /// The session's delay of live transcriptions, if it chose one.
    delay: Cell<Option<LiveDelay>>,
    /// The speakers the session knows before anyone talks.
    known: RefCell<Option<Arc<KnownSpeakers>>>,
    /// Labels of the session's speakers when there is a diarization model,
    /// and whether the next item starts with only the known ones.
    speakers: RefCell<Option<LiveSpeakers<'a>>>,
    anew: Cell<bool>,
    segments: RefCell<Segments>,
}

/// The labelled segments of a session that wait to be sent, and how many
/// there were before.
#[derive(Default)]
struct Segments {
    ready: Vec<Segment>,
    sent: usize,
}

impl<'a> AsrHost<'a> {
    fn new(
        socket: &'a WebSocket<'a>,
        service: &'a AsrService,
        id: &'a str,
        known: Option<Arc<KnownSpeakers>>,
    ) -> Self {
        Self {
            socket,
            service,
            id,
            delay: Cell::new(None),
            known: RefCell::new(known),
            speakers: RefCell::default(),
            anew: Cell::new(true),
            segments: RefCell::default(),
        }
    }

    /// The audio from here on belongs to a new item.
    fn begin_item(&self) {
        let mut speakers = self.speakers.borrow_mut();
        if self.anew.take() {
            let known = self.known.borrow();
            *speakers = match self.service.live_speakers(REALTIME_RATE, known.as_deref()) {
                Some(Ok(speakers)) => Some(speakers),
                Some(Err(error)) => {
                    self.without_speakers(&error);
                    None
                }
                None => None,
            };
        }
        if let Some(speakers) = speakers.as_mut() {
            speakers.begin();
        }
    }

    fn without_speakers(&self, error: &str) {
        logging::error(
            "asr",
            &format!("request={} event=diarization_failed error=\"{error}\"", self.id),
        );
    }

    /// Labels the item's words with `work`, whose segments then wait for the
    /// session. A diarization model that fails leaves the session without
    /// speakers until they are cleared, not without its transcripts.
    fn label(
        &self,
        work: impl FnOnce(
            &mut LiveSpeakers<'a>,
        ) -> std::result::Result<Vec<TranscriptionSegment>, String>,
    ) {
        let mut speakers = self.speakers.borrow_mut();
        let Some(live) = speakers.as_mut() else {
            return;
        };
        match work(live) {
            Ok(rows) => {
                let mut segments = self.segments.borrow_mut();
                for row in rows {
                    let id = format!("seg_{}", segments.sent + segments.ready.len());
                    segments.ready.push(Segment {
                        id,
                        speaker: row.speaker.unwrap_or_default(),
                        text: row.text,
                        start: row.start,
                        end: row.end,
                    });
                }
            }
            Err(error) => {
                *speakers = None;
                if !self.socket.cancelled() {
                    self.without_speakers(&error);
                }
            }
        }
    }
}

/// The message of a panic payload; Gufo's host reports a `std::exception`'s
/// `what()`, and nothing for any other exception.
fn panic_text(payload: &(dyn Any + Send)) -> String {
    payload
        .downcast_ref::<&str>()
        .map(|text| (*text).to_owned())
        .or_else(|| payload.downcast_ref::<String>().cloned())
        .unwrap_or_default()
}

/// A runner call: a panic is THREW with its message, as Gufo's host
/// reports a C++ exception (`Run`), and the session goes on.
fn run<T>(
    call: impl FnOnce() -> std::result::Result<T, RunFailure>,
) -> std::result::Result<T, RunFailure> {
    catch_unwind(AssertUnwindSafe(call))
        .unwrap_or_else(|payload| Err(RunFailure::Threw(panic_text(&*payload))))
}

/// A live stream's outcome as Gufo's host reports it: text stopped by the
/// session is a failure without a message.
fn live_outcome<T>(
    result: std::result::Result<bool, String>,
    done: impl FnOnce() -> T,
) -> std::result::Result<T, RunFailure> {
    match result {
        Ok(true) => Ok(done()),
        Ok(false) => Err(RunFailure::Failed(String::new())),
        Err(failure) => Err(RunFailure::Failed(failure)),
    }
}

impl<'a> TranscriptionHost for AsrHost<'a> {
    type Live = Box<dyn LiveTranscription + 'a>;
    type Vad = VoiceActivity;

    fn send_text(&self, text: &str) -> bool {
        self.socket.send_text(text)
    }

    fn cancelled(&self) -> bool {
        self.socket.cancelled()
    }

    fn serves_model(&self, name: &str) -> bool {
        self.service.serves_model(name)
    }

    fn log_info(&self, line: &str) {
        logging::info("asr", &format!("request={} {line}", self.id));
    }

    fn transcribe(
        &self,
        pcm16: &[u8],
        language: &str,
        prompt: &str,
        on_text: &mut dyn FnMut(&[u8]) -> bool,
    ) -> (std::result::Result<String, RunFailure>, usize, usize) {
        let audio =
            AudioBuffer { sample_rate: REALTIME_RATE, channels: 1, samples: decode_pcm16(pcm16) };
        // What Gufo's `ResampleForTranscription` throws; the model takes the
        // buffer at its own rate (Gufo #1870).
        let input = match transcription_audio::resample_for_transcription(
            &audio,
            self.service.input_sample_rate(),
        ) {
            Ok(input) => input,
            Err(message) => return (Err(RunFailure::Threw(message)), 0, 0),
        };
        let samples = input.samples;
        let request = TranscriptionRequest {
            wav: input.wav,
            context: prompt.to_owned(),
            language: (!language.is_empty()).then(|| language.to_owned()),
            max_new_tokens: self.service.default_new_tokens(),
            pcm16k: input.pcm16k,
        };
        let socket = self.socket;
        let mut text = |text: &str| on_text(text.as_bytes());
        let mut chunks = 0;
        let transcript = run(|| {
            match self.service.transcribe(&request, Some(&mut text), &|| socket.cancelled()) {
                Ok(result) => {
                    chunks = result.chunks;
                    self.begin_item();
                    self.label(|speakers| {
                        let cancelled = || socket.cancelled();
                        speakers.push(&audio.samples, &cancelled)?;
                        let timed = (&result.words[..], &result.segments[..]);
                        speakers.segments(&result.text, timed, true, &cancelled)
                    });
                    Ok(result.text)
                }
                Err(failure) => Err(RunFailure::Failed(failure.message)),
            }
        });
        (transcript, chunks, samples)
    }

    fn live_open(&self, language: &str) -> std::result::Result<Self::Live, String> {
        let socket = self.socket;
        let options = LiveTranscriptionOptions {
            rate: REALTIME_RATE,
            language: (!language.is_empty()).then(|| language.to_owned()),
            delay: self.delay.get(),
            is_cancelled: Some(Box::new(move || socket.cancelled())),
            ..LiveTranscriptionOptions::default()
        };
        self.begin_item();
        match run(|| self.service.create_live_transcription(options).map_err(RunFailure::Failed)) {
            Ok(live) => Ok(live),
            Err(RunFailure::Failed(message) | RunFailure::Threw(message)) => Err(message),
        }
    }

    fn live_push(
        &self,
        live: &mut Self::Live,
        samples: &[f32],
        on_text: &mut dyn FnMut(&[u8]) -> bool,
    ) -> std::result::Result<(), RunFailure> {
        let cancelled = || self.socket.cancelled();
        run(|| {
            let pushed = live.push(samples, &mut |text: &str| on_text(text.as_bytes()));
            live_outcome(pushed, || {
                self.label(|speakers| {
                    speakers.push(samples, &cancelled)?;
                    let (words, segments) = live.timed();
                    speakers.segments(live.text(), (&words, &segments), false, &cancelled)
                });
            })
        })
    }

    fn live_finish(
        &self,
        live: &mut Self::Live,
        on_text: &mut dyn FnMut(&[u8]) -> bool,
    ) -> std::result::Result<String, RunFailure> {
        run(|| {
            let finished = live.finish(&mut |text: &str| on_text(text.as_bytes()));
            live_outcome(finished, || {
                self.label(|speakers| {
                    let (words, segments) = live.timed();
                    let cancelled = || self.socket.cancelled();
                    speakers.segments(live.text(), (&words, &segments), true, &cancelled)
                });
                live.text().to_owned()
            })
        })
    }

    fn vad_open(
        &self,
        threshold: f64,
        silence_duration_ms: i32,
    ) -> std::result::Result<Self::Vad, String> {
        let settings = VadSettings { threshold, silence_duration_ms, ..VadSettings::default() };
        Ok(VoiceActivity::new(settings, REALTIME_RATE))
    }

    fn vad_push(
        &self,
        vad: &mut Self::Vad,
        samples: &[f32],
        events: &mut Vec<GufoRealtimeVadEvent>,
    ) -> bool {
        events.extend(vad.push(samples).into_iter().map(|event| GufoRealtimeVadEvent {
            start: event.start,
            noise: !event.start && event.voiced_ms < MIN_SPEECH_MS,
            sample: event.sample,
            offset: event.offset,
        }));
        vad.speaking()
    }

    fn segments(&self) -> Vec<Segment> {
        let mut segments = self.segments.borrow_mut();
        segments.sent += segments.ready.len();
        std::mem::take(&mut segments.ready)
    }

    fn set_delay(&self, delay: &str) -> std::result::Result<(), String> {
        if !self.service.takes_live_delay() {
            return Err(NO_DELAY.into());
        }
        let level = LiveDelay::from_name(delay).map_err(|names| format!("delay {names}"))?;
        self.delay.set(Some(level));
        Ok(())
    }

    fn clear_speakers(&self, known: Known<'_>) -> std::result::Result<Option<String>, String> {
        if self.service.speaker_models().is_none() {
            return Err(NO_SPEAKERS.into());
        }
        match known {
            Known::Same => {}
            Known::Nobody => *self.known.borrow_mut() = None,
            Known::Set(id) => {
                let set = self.service.known_speakers().find(id);
                *self.known.borrow_mut() = Some(set.ok_or(UNKNOWN_SET)?);
            }
        }
        self.anew.set(true);
        Ok(self.known.borrow().as_ref().map(|known| known.id.clone()))
    }
}

fn asr_session(
    socket: &WebSocket,
    service: &AsrService,
    id: &str,
    known: Option<Arc<KnownSpeakers>>,
) {
    let host = AsrHost::new(socket, service, id, known);
    let mut session =
        Transcription::new(id.to_owned(), service.model_id(), service.supports_live(), host);
    // A panic closes the session as failed, as at Gufo's C boundary
    // (`gufo_ffi::guard`).
    let mut open = std::panic::catch_unwind(AssertUnwindSafe(|| session.start()));
    while matches!(open, Ok(true))
        && let Some(raw) = socket.receive()
    {
        open = std::panic::catch_unwind(AssertUnwindSafe(|| session.handle(raw.as_bytes())));
    }
    if open.is_err() {
        socket.close(FAILED);
    }
}

/// `/v1/realtime?intent=transcription`; `known_speakers` names the set whose
/// speakers the session knows (only in rusty-gufo).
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
    let set = request.query_param("known_speakers");
    let known = match (!set.is_empty()).then(|| find(service, set.as_bytes())).transpose() {
        Ok(known) => known,
        Err(refusal) => return Ok(*refusal),
    };
    let service = service.clone();
    let id = request.request_id.clone();
    Ok(upgrade_websocket(
        request,
        Box::new(move |socket: &WebSocket| asr_session(socket, &service, &id, known)),
    ))
}
