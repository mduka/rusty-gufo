//! Port of `tests/serving/audio/audio_websocket_test.cpp`: both speech
//! WebSockets end to end through a running server, server turn detection,
//! live transcription against a fake stream, and the speech stream session's
//! segments compared with a frozen copy of the segmenter it replaced.

mod common;
mod fake_asr;
mod fake_tts;
mod http_fixture;

use std::io::{Read, Write};
use std::net::TcpStream;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use gufo_core::json::{self, Value};
use gufo_ext_asr::{
    AsrInfo, AsrModel, LiveDelay, LiveTranscription, LiveTranscriptionOptions, TextDelta, TextSink,
    TranscriptionError, TranscriptionRequest, TranscriptionResult, TranscriptionSegment,
    TranscriptionWord,
};
use gufo_ext_tts::SynthesisResult;
use gufo_serve::asr_service::{AsrService, AsrServiceOptions};
use gufo_serve::audio_stream::{decode_pcm16, encode_audio_base64, encode_pcm16};
use gufo_serve::http::HttpServerOptions;
use gufo_serve::http::server::{HttpServer, HttpServices};
use gufo_serve::http::websocket::{WebSocket, upgrade_websocket};
use gufo_serve::speakers::SpeakerModels;
use gufo_serve::tts_service::{TtsService, TtsServiceOptions};
use gufo_serve::voice_activity::{MIN_SPEECH_MS, VadSettings, VoiceActivity};
use http_fixture::RunningServer;

const KEY: &str = "dGhlIHNhbXBsZSBub25jZQ==";

struct Client {
    stream: TcpStream,
    headers: String,
}

impl Client {
    fn new(port: u16, path: &str, first: &[u8], key: &str, authorization: &str) -> Self {
        let stream = TcpStream::connect(("127.0.0.1", port)).expect("connect");
        stream.set_read_timeout(Some(Duration::from_secs(3))).expect("timeout");
        let mut client = Self { stream, headers: String::new() };
        let mut request = format!(
            "GET {path} HTTP/1.1\r\nHost: localhost\r\nUpgrade: other,\twebsocket\r\n\
             Connection: keep-alive,\tUpgrade\r\nSec-WebSocket-Version: 13\r\n\
             Sec-WebSocket-Key: {key}\r\nAuthorization: {authorization}\r\n\r\n"
        )
        .into_bytes();
        request.extend_from_slice(first);
        client.send(&request);
        while !client.headers.ends_with("\r\n\r\n") {
            let mut byte = [0u8; 1];
            client.read(&mut byte);
            client.headers.push(char::from(byte[0]));
        }
        client
    }

    fn connect(port: u16, path: &str) -> Self {
        Self::new(port, path, b"", KEY, "Bearer test")
    }

    fn send(&mut self, bytes: &[u8]) {
        self.stream.write_all(bytes).expect("send");
    }

    fn frame(payload: &[u8], opcode: u8, last: bool, masked: bool) -> Vec<u8> {
        let mut frame = vec![if last { 128 } else { 0 } | opcode];
        let mask = if masked { 128 } else { 0 };
        if payload.len() < 126 {
            frame.push(mask | payload.len() as u8);
        } else {
            assert!(payload.len() <= 65535);
            frame.push(mask | 126);
            frame.extend_from_slice(&(payload.len() as u16).to_be_bytes());
        }
        if masked {
            frame.extend_from_slice(b"abcd");
        }
        for (i, &byte) in payload.iter().enumerate() {
            frame.push(if masked { byte ^ b"abcd"[i % 4] } else { byte });
        }
        frame
    }

    fn text(&mut self, text: &str) {
        let frame = Self::frame(text.as_bytes(), 1, true, true);
        self.send(&frame);
    }

    fn read(&mut self, bytes: &mut [u8]) {
        self.stream.read_exact(bytes).expect("read");
    }

    fn receive(&mut self) -> (u8, Vec<u8>) {
        let mut head = [0u8; 2];
        self.read(&mut head);
        assert!(head[0] & 128 != 0 && head[1] & 128 == 0);
        let mut size = usize::from(head[1] & 127);
        if size >= 126 {
            let count = if size == 126 { 2 } else { 8 };
            size = 0;
            for _ in 0..count {
                let mut byte = [0u8; 1];
                self.read(&mut byte);
                size = size * 256 + usize::from(byte[0]);
            }
        }
        assert!(size < 4 << 20);
        let mut payload = vec![0u8; size];
        self.read(&mut payload);
        (head[0] & 15, payload)
    }

    /// The next event.
    fn next(&mut self) -> Value {
        let (opcode, payload) = self.receive();
        assert_eq!(opcode, 1);
        json::parse(&payload).expect("event")
    }

    fn event(&mut self, kind: &str) -> Value {
        let (opcode, payload) = self.receive();
        assert_eq!(opcode, 1);
        let event = json::parse(&payload).expect("event");
        assert_eq!(event.member_str("type", ""), kind, "{}", String::from_utf8_lossy(&payload));
        event
    }
}

#[derive(Default)]
struct AsrCalls {
    pcm_samples: Vec<usize>,
    languages: Vec<Option<String>>,
}

#[test]
fn speech_websockets() {
    let tts_calls = Arc::new(AtomicUsize::new(0));
    let entered = Arc::new(AtomicBool::new(false));
    let cancelled = Arc::new(AtomicBool::new(false));
    let asr_calls = Arc::new(Mutex::new(AsrCalls::default()));
    let tts = {
        let (tts_calls, entered, cancelled) =
            (tts_calls.clone(), entered.clone(), cancelled.clone());
        let model = fake_tts::model(
            fake_tts::custom_voice(&["vivian"]),
            move |request, on_audio, check| {
                tts_calls.fetch_add(1, Ordering::SeqCst);
                if request.text == "wait" {
                    entered.store(true, Ordering::SeqCst);
                    let deadline = Instant::now() + Duration::from_secs(2);
                    while !check() && Instant::now() < deadline {
                        std::thread::yield_now();
                    }
                    cancelled.store(check(), Ordering::SeqCst);
                    return Err(String::new());
                }
                let result = SynthesisResult {
                    sample_rate: 24000,
                    code_groups: 16,
                    samples: vec![-0.5, 0.0, 0.5],
                    ..SynthesisResult::default()
                };
                if let Some(sink) = on_audio
                    && !(sink(&result.samples) && sink(&result.samples))
                {
                    return Err(String::new());
                }
                Ok(result)
            },
        );
        Arc::new(TtsService::new(model, TtsServiceOptions::default()).expect("service"))
    };
    let asr = {
        let asr_calls = asr_calls.clone();
        Arc::new(
            AsrService::new(
                fake_asr::model(move |request, on_text, _| {
                    {
                        let mut calls = asr_calls.lock().expect("calls");
                        calls.pcm_samples.push(request.pcm16k.len());
                        calls.languages.push(request.language.clone());
                    }
                    let result = TranscriptionResult {
                        text: "Hello world.".into(),
                        chunks: 1,
                        ..TranscriptionResult::default()
                    };
                    if let Some(sink) = on_text
                        && !(sink("Hello") && sink(&result.text))
                    {
                        return Err(String::new().into());
                    }
                    Ok(result)
                }),
                AsrServiceOptions::default(),
            )
            .expect("ASR service"),
        )
    };
    let server = HttpServer::new(
        "127.0.0.1",
        0,
        None,
        HttpServices { tts: Some(tts), asr: Some(asr), ..HttpServices::default() },
        HttpServerOptions { api_key: "test".into(), ..HttpServerOptions::default() },
    )
    .expect("server");
    server.start().expect("start");
    let port = server.port();
    std::thread::scope(|scope| {
        scope.spawn(|| server.run(false));
        {
            let denied = Client::new(port, "/v1/realtime", b"", KEY, "");
            assert!(denied.headers.starts_with("HTTP/1.1 401"), "{}", denied.headers);
            let invalid = Client::new(port, "/v1/realtime", b"", "bad", "Bearer test");
            assert!(invalid.headers.starts_with("HTTP/1.1 400"), "{}", invalid.headers);
        }
        {
            let first = Client::frame(
                br#"{"type":"session.update","session":{"type":"transcription","audio":{"input":{"transcription":{"model":"qwen3-asr","language":"en"},"turn_detection":null}}}}"#,
                1,
                true,
                true,
            );
            let mut client =
                Client::new(port, "/v1/realtime?intent=transcription", &first, KEY, "Bearer test");
            assert!(client.headers.starts_with("HTTP/1.1 101"), "{}", client.headers);
            assert!(client.headers.contains("s3pPLMBiTxaQ9kYGzzhZRbK+xOo="));
            assert!(!client.headers.contains("Connection: close"));
            client.event("session.created");
            client.event("session.updated");
            let mut previous = String::new();
            for _ in 0..2 {
                let encoded = encode_audio_base64(&[0u8; 4800]);
                client.text(&format!(
                    r#"{{"type":"input_audio_buffer.append","audio":"{encoded}"}}"#
                ));
                client.text(r#"{"type":"input_audio_buffer.commit"}"#);
                let committed = client.event("input_audio_buffer.committed");
                assert_eq!(committed.member_str("previous_item_id", ""), previous);
                previous = committed.member_str("item_id", "");
                client.event("conversation.item.created");
                assert_eq!(
                    client
                        .event("conversation.item.input_audio_transcription.delta")
                        .member_str("delta", ""),
                    "Hello"
                );
                assert_eq!(
                    client
                        .event("conversation.item.input_audio_transcription.delta")
                        .member_str("delta", ""),
                    " world."
                );
                assert_eq!(
                    client
                        .event("conversation.item.input_audio_transcription.completed")
                        .member_str("transcript", ""),
                    "Hello world."
                );
            }
            client.text(
                r#"{"type":"session.update","session":{"audio":{"input":{"turn_detection":{"type":"semantic_vad"}}}}}"#,
            );
            client.event("error");
            client.text(r#"{"type":"input_audio_buffer.commit"}"#);
            client.event("error");
            let calls = asr_calls.lock().expect("calls");
            assert_eq!(calls.pcm_samples, [1600, 1600]);
            assert!(calls.languages.iter().all(|l| l.as_deref() == Some("en")));
        }
        {
            let mut client = Client::connect(port, "/v1/audio/speech/stream");
            client.text(
                r#"{"type":"session.config","voice":"vivian","response_format":"pcm","stream_audio":true,"split_granularity":"sentence"}"#,
            );
            let message = r#"{"type":"input.text","text":"Hello é. "}"#.as_bytes();
            let split = message.windows(2).position(|w| w == "é".as_bytes()).expect("é") + 1;
            client.send(&Client::frame(&message[..split], 1, false, true));
            client.send(&Client::frame(b"ping", 9, true, true));
            assert_eq!(client.receive(), (10, b"ping".to_vec()));
            client.send(&Client::frame(&message[split..], 0, true, true));
            assert_eq!(client.event("audio.start").member_str("sentence_text", ""), "Hello é.");
            let expected = encode_pcm16(&[-0.5, 0.0, 0.5]);
            assert_eq!(client.receive(), (2, expected.clone()));
            assert_eq!(client.receive(), (2, expected));
            client.event("audio.done");
            client.text(r#"{"type":"input.done"}"#);
            client.event("session.done");
            client.text(
                r#"{"type":"session.config","voice":"vivian","response_format":"pcm","stream_audio":true}"#,
            );
            client.text(r#"{"type":"input.text","text":"Next utterance"}"#);
            client.text(r#"{"type":"input.done"}"#);
            client.event("audio.start");
            client.receive();
            client.receive();
            client.event("audio.done");
            client.event("session.done");
            assert_eq!(tts_calls.load(Ordering::SeqCst), 2);
            client.send(&Client::frame(b"unmasked", 1, true, false));
            let (opcode, close) = client.receive();
            assert!(opcode == 8 && close == [0x03, 0xEA]);
        }
        {
            let mut client = Client::connect(port, "/v1/audio/speech/stream");
            client.text(
                r#"{"type":"session.config","voice":"vivian","response_format":"pcm","stream_audio":true}"#,
            );
            client.text(r#"{"type":"input.text","text":"wait"}"#);
            client.text(r#"{"type":"input.done"}"#);
            client.event("audio.start");
            let deadline = Instant::now() + Duration::from_secs(2);
            while !entered.load(Ordering::SeqCst) && Instant::now() < deadline {
                std::thread::yield_now();
            }
            assert!(entered.load(Ordering::SeqCst));
            client.send(&Client::frame(&[0x03, 0xE8], 8, true, true));
            assert_eq!(client.receive().0, 8);
            while !cancelled.load(Ordering::SeqCst) && Instant::now() < deadline {
                std::thread::yield_now();
            }
            assert!(cancelled.load(Ordering::SeqCst));
        }
        // Closure before or while the consumer waits for its first message:
        // every connection must release its worker and admission slot.
        for _ in 0..32 {
            let mut client = Client::connect(port, "/v1/audio/speech/stream");
            client.send(&Client::frame(&[0x03, 0xE8], 8, true, true));
            let reply = client.receive();
            assert!(reply.0 == 8 && reply.1 == [0x03, 0xE8]);
        }
        server.stop();
    });
}

/// A client that only listens to streamed output stays connected while the
/// server sends binary frames.
#[test]
fn listening_client_is_not_idle() {
    let server = RunningServer::new(HttpServerOptions::default());
    server.server.add(
        "GET",
        "/ws-stream",
        Arc::new(|request, _| {
            Ok(upgrade_websocket(
                request,
                Box::new(|socket: &WebSocket| {
                    for i in 0..10 {
                        assert!(socket.send_binary(b"audio"));
                        assert!(!socket.cancelled());
                        if i + 1 < 10 {
                            std::thread::sleep(Duration::from_millis(20));
                        }
                    }
                    socket.close(1000);
                }),
            ))
        }),
    );
    let mut client = Client::connect(server.server.port(), "/ws-stream");
    assert!(client.headers.contains("101 "), "{}", client.headers);
    for _ in 0..10 {
        let (opcode, payload) = client.receive();
        assert!(opcode == 2 && payload == b"audio");
    }
}

/// An upgraded session keeps its connection slot until it ends, so open
/// WebSockets count toward the connection limit like any request in
/// progress.
#[test]
fn websocket_holds_connection_slot() {
    let server = RunningServer::new(HttpServerOptions {
        max_connections: 1,
        ..HttpServerOptions::default()
    });
    server.server.add(
        "GET",
        "/ws-echo",
        Arc::new(|request, _| {
            Ok(upgrade_websocket(
                request,
                Box::new(|socket: &WebSocket| {
                    while let Some(text) = socket.receive() {
                        if text == "bye" {
                            break;
                        }
                        assert!(socket.send_text(&text));
                    }
                }),
            ))
        }),
    );
    let missing = || server.send("GET /missing HTTP/1.1\r\n\r\n", false);
    {
        let mut client = Client::connect(server.server.port(), "/ws-echo");
        assert!(client.headers.starts_with("HTTP/1.1 101"), "{}", client.headers);
        client.text("ping");
        let (opcode, payload) = client.receive();
        assert!(opcode == 1 && payload == b"ping");
        assert!(missing().starts_with("HTTP/1.1 503"));
        client.text("bye");
        assert_eq!(client.receive().0, 8);
    }
    // The slot frees once the session has closed.
    let admitted = (0..200).any(|_| {
        let admitted = missing().starts_with("HTTP/1.1 404");
        if !admitted {
            std::thread::sleep(Duration::from_millis(5));
        }
        admitted
    });
    assert!(admitted);
}

/// 24 kHz PCM16 of silence (quiet noise) or a speech-loud tone.
fn pcm(seconds: f64, loud: bool) -> Vec<u8> {
    let mut state = 7u32;
    let samples: Vec<f32> = (0..(seconds * 24000.0) as usize)
        .map(|i| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let noise = ((state >> 8) as f32 / (1u32 << 24) as f32 - 0.5) * 0.002;
            noise + if loud { 0.3 * (0.11 * i as f32).sin() } else { 0.0 }
        })
        .collect();
    encode_pcm16(&samples)
}

fn samples(pcm: &[u8]) -> Vec<f32> {
    pcm.as_chunks::<2>()
        .0
        .iter()
        .map(|pair| f32::from(i16::from_le_bytes(*pair)) / 32768.0)
        .collect()
}

#[test]
fn voice_activity_detects() {
    let mut vad = VoiceActivity::new(
        VadSettings { threshold: 0.5, silence_duration_ms: 300, ..VadSettings::default() },
        24000,
    );
    assert!(vad.push(&samples(&pcm(1.0, false))).is_empty());
    let start = vad.push(&samples(&pcm(0.5, true)));
    assert!(start.len() == 1 && start[0].start, "{start:?}");
    // The first voiced frame, within one frame of the tone's onset.
    assert!((24000..=24000 + 480).contains(&start[0].sample), "{start:?}");
    assert!(vad.speaking());
    let stop = vad.push(&samples(&pcm(0.5, false)));
    assert!(stop.len() == 1 && !stop[0].start, "{stop:?}");
    assert!((36000 + 7200..=36000 + 7680).contains(&stop[0].sample), "{stop:?}");
    assert!(!vad.speaking());
    // A 60 ms click starts nothing; 140 ms of speech is too little for a turn.
    assert!(vad.push(&samples(&[pcm(0.06, true), pcm(0.5, false)].concat())).is_empty());
    let burst = vad.push(&samples(&[pcm(0.14, true), pcm(0.5, false)].concat()));
    assert!(burst.len() == 2 && burst[1].voiced_ms < MIN_SPEECH_MS, "{burst:?}");
    // Steady loud noise is the floor, not speech.
    let mut steady = VoiceActivity::new(VadSettings::default(), 24000);
    let mut started = false;
    for _ in 0..20 {
        for event in steady.push(&samples(&pcm(0.25, true))) {
            started |= event.start && event.sample > 24000 * 4;
        }
    }
    assert!(!started);
}

/// Text of every pushed piece of nonzero audio; the transcript of a stream
/// is its pieces' text.
#[derive(Default)]
struct FakeLive {
    text: String,
}

impl LiveTranscription for FakeLive {
    fn push(&mut self, samples: &[f32], on_text: TextDelta<'_>) -> Result<bool, String> {
        assert!(!samples.is_empty());
        self.text.push('a');
        Ok(on_text("a"))
    }

    fn finish(&mut self, on_text: TextDelta<'_>) -> Result<bool, String> {
        self.text.push('.');
        Ok(on_text("."))
    }

    fn text(&self) -> &str {
        &self.text
    }
}

/// Live transcription and server turn detection against a fake stream
/// (`RealtimeStreams`, without spoken conversations).
#[test]
fn realtime_live_transcription() {
    let asr = Arc::new(AsrService::new(
        fake_asr::with_live(
            |_, _, _| Err("no upload path".into()),
            |options: LiveTranscriptionOptions<'_>| -> Result<Box<dyn LiveTranscription>, String> {
                assert_eq!(options.rate, 24000);
                Ok(Box::new(FakeLive::default()))
            },
        ),
        AsrServiceOptions { model_id: "live".into(), ..AsrServiceOptions::default() },
    ).expect("ASR service"));
    assert!(asr.supports_live());
    let server = HttpServer::new(
        "127.0.0.1",
        0,
        None,
        HttpServices { asr: Some(asr), ..HttpServices::default() },
        HttpServerOptions { api_key: "test".into(), ..HttpServerOptions::default() },
    )
    .expect("server");
    server.start().expect("start");
    let port = server.port();
    let append = |bytes: &[u8]| {
        format!(
            r#"{{"type":"input_audio_buffer.append","audio":"{}"}}"#,
            encode_audio_base64(bytes)
        )
    };
    std::thread::scope(|scope| {
        scope.spawn(|| server.run(false));
        {
            // Text arrives while audio is appended, for the item commit
            // creates.
            let mut client = Client::connect(port, "/v1/realtime?intent=transcription");
            client.event("session.created");
            client.text(&append(&[1u8; 4800]));
            let delta = client.event("conversation.item.input_audio_transcription.delta");
            assert_eq!(delta.member_str("delta", ""), "a");
            let item = delta.member_str("item_id", "");
            // A live utterance must end before the session changes.
            client.text(r#"{"type":"session.update","session":{"type":"transcription"}}"#);
            assert_eq!(
                client.event("error").find("error").expect("error").member_str("message", ""),
                "commit or clear audio before session.update"
            );
            client.text(r#"{"type":"input_audio_buffer.commit"}"#);
            assert_eq!(
                client.event("input_audio_buffer.committed").member_str("item_id", ""),
                item
            );
            client.event("conversation.item.created");
            assert_eq!(
                client
                    .event("conversation.item.input_audio_transcription.delta")
                    .member_str("delta", ""),
                "."
            );
            let done = client.event("conversation.item.input_audio_transcription.completed");
            assert_eq!(done.member_str("transcript", ""), "a.");
            assert_eq!(done.member_str("item_id", ""), item);
            // Cleared audio leaves no transcript behind.
            client.text(&append(&[1u8; 4800]));
            client.event("conversation.item.input_audio_transcription.delta");
            client.text(r#"{"type":"input_audio_buffer.clear"}"#);
            client.event("input_audio_buffer.cleared");
            client.text(&append(&[1u8; 4800]));
            client.event("conversation.item.input_audio_transcription.delta");
            client.text(r#"{"type":"input_audio_buffer.commit"}"#);
            client.event("input_audio_buffer.committed");
            client.event("conversation.item.created");
            client.event("conversation.item.input_audio_transcription.delta");
            assert_eq!(
                client
                    .event("conversation.item.input_audio_transcription.completed")
                    .member_str("transcript", ""),
                "a."
            );
            // Other languages are transcribed after the commit.
            client.text(
                r#"{"type":"session.update","session":{"audio":{"input":{"transcription":{"language":"de"}}}}}"#,
            );
            client.event("session.updated");
            client.text(&append(&[1u8; 4800]));
            client.text(r#"{"type":"input_audio_buffer.commit"}"#);
            client.event("input_audio_buffer.committed");
            client.event("conversation.item.created");
            let failed = client.event("conversation.item.input_audio_transcription.failed");
            assert_eq!(
                failed.find("error").expect("error").member_str("message", ""),
                "no upload path"
            );
        }
        {
            // Transcription with server turn detection commits by itself.
            let mut client = Client::connect(port, "/v1/realtime?intent=transcription");
            client.event("session.created");
            let update = |detection: &str| {
                format!(
                    "{}{detection}{}",
                    r#"{"type":"session.update","session":{"audio":{"input":{"turn_detection":"#,
                    "}}}}"
                )
            };
            let turn_detection = |updated: &Value| {
                updated
                    .find("session")
                    .and_then(|session| session.find("audio"))
                    .and_then(|audio| audio.find("input"))
                    .and_then(|input| input.find("turn_detection"))
                    .expect("turn_detection")
                    .dump()
                    .expect("dump")
            };
            for (detection, message) in [
                (
                    r#"{"type":"semantic_vad"}"#,
                    "turn_detection.type must be server_vad (semantic_vad is not supported)",
                ),
                (r#"{"threshold":0.5}"#, "turn_detection needs type server_vad"),
                (
                    r#"{"type":"server_vad","threshold":1.5}"#,
                    "turn_detection.threshold is in [0, 1]",
                ),
                (
                    r#"{"type":"server_vad","silence_duration_ms":2.5}"#,
                    "turn_detection.silence_duration_ms is an integer in [0, 10000]",
                ),
                (
                    r#"{"type":"server_vad","create_response":1}"#,
                    "turn_detection.create_response must be a boolean",
                ),
                (
                    r#"{"type":"server_vad","idle_timeout_ms":5}"#,
                    "unsupported turn_detection field: idle_timeout_ms",
                ),
            ] {
                client.text(&update(detection));
                let error = client.event("error");
                assert_eq!(
                    error.find("error").expect("error").member_str("message", ""),
                    message,
                    "{detection}"
                );
            }
            client.text(&update(
                r#"{"type":"server_vad","threshold":0.25,"prefix_padding_ms":100,"silence_duration_ms":200,"create_response":false,"idle_timeout_ms":null}"#,
            ));
            assert_eq!(
                turn_detection(&client.event("session.updated")),
                r#"{"type":"server_vad","threshold":0.25,"prefix_padding_ms":100,"silence_duration_ms":200,"create_response":false,"interrupt_response":true}"#
            );
            client.text(&update("null"));
            assert_eq!(turn_detection(&client.event("session.updated")), "null");
            client.text(
                r#"{"type":"session.update","session":{"type":"transcription","audio":{"input":{"turn_detection":{"type":"server_vad","silence_duration_ms":200}}}}}"#,
            );
            assert_eq!(
                turn_detection(&client.event("session.updated")),
                r#"{"type":"server_vad","threshold":0.5,"prefix_padding_ms":300,"silence_duration_ms":200,"create_response":true,"interrupt_response":true}"#
            );
            let audio = [pcm(0.3, false), pcm(0.6, true), pcm(0.4, false)].concat();
            for piece in audio.chunks(4800) {
                client.text(&append(piece));
            }
            let started = client.event("input_audio_buffer.speech_started");
            let start_ms = started.member_double("audio_start_ms", 0.0);
            assert!((280.0..=320.0).contains(&start_ms), "{start_ms}");
            let item = started.member_str("item_id", "");
            let mut event = client.next();
            while event.member_str("type", "")
                == "conversation.item.input_audio_transcription.delta"
            {
                event = client.next();
            }
            assert_eq!(event.member_str("type", ""), "input_audio_buffer.speech_stopped");
            assert_eq!(
                client.event("input_audio_buffer.committed").member_str("item_id", ""),
                item
            );
            client.event("conversation.item.created");
            let mut event = client.next();
            while event.member_str("type", "")
                == "conversation.item.input_audio_transcription.delta"
            {
                event = client.next();
            }
            assert_eq!(
                event.member_str("type", ""),
                "conversation.item.input_audio_transcription.completed"
            );
            // A short burst is noise: dropped, not committed.
            let burst = [pcm(0.14, true), pcm(0.4, false)].concat();
            for piece in burst.chunks(4800) {
                client.text(&append(piece));
            }
            client.event("input_audio_buffer.speech_started");
            let mut event = client.next();
            while event.member_str("type", "")
                == "conversation.item.input_audio_transcription.delta"
            {
                event = client.next();
            }
            assert_eq!(event.member_str("type", ""), "input_audio_buffer.speech_stopped");
            client.event("input_audio_buffer.cleared");
        }
        server.stop();
    });
}

/// A live transcription that recognizes a word, "w0", "w1" and so on, every
/// half second of audio; every second one ends a sentence.
#[derive(Default)]
struct WordsLive {
    samples: usize,
    text: String,
}

/// The words and sentences of `seconds` of audio.
fn words_of(seconds: f64) -> TranscriptionResult {
    let row = |first: usize, last: usize, text: String| TranscriptionSegment {
        start: first as f64 * 0.5,
        end: (last + 1) as f64 * 0.5,
        text,
        speaker: None,
    };
    let word = |index: usize| format!("w{index}{}", if index % 2 == 1 { "." } else { "" });
    let rows: Vec<_> =
        (0..(seconds * 2.0) as usize).map(|index| row(index, index, word(index))).collect();
    let sentence = |words: &[TranscriptionSegment]| {
        let texts: Vec<&str> = words.iter().map(|word| word.text.as_str()).collect();
        TranscriptionSegment {
            end: words[words.len() - 1].end,
            text: texts.join(" "),
            ..words[0].clone()
        }
    };
    let segments: Vec<_> = rows.chunks(2).map(sentence).collect();
    TranscriptionResult {
        text: segments.iter().map(|row| row.text.as_str()).collect::<Vec<_>>().join(" "),
        words: rows
            .into_iter()
            .map(|TranscriptionSegment { start, end, text, speaker }| TranscriptionWord {
                start,
                end,
                text,
                speaker,
            })
            .collect(),
        segments,
        ..TranscriptionResult::default()
    }
}

impl WordsLive {
    fn result(&self) -> TranscriptionResult {
        words_of(self.samples as f64 / 24000.0)
    }
}

impl LiveTranscription for WordsLive {
    fn push(&mut self, samples: &[f32], on_text: TextDelta<'_>) -> Result<bool, String> {
        self.samples += samples.len();
        let now = self.result().text;
        let added = now[self.text.len()..].to_owned();
        self.text = now;
        Ok(added.is_empty() || on_text(&added))
    }

    fn finish(&mut self, _: TextDelta<'_>) -> Result<bool, String> {
        Ok(true)
    }

    fn text(&self) -> &str {
        &self.text
    }

    fn timed(&self) -> (Vec<TranscriptionWord>, Vec<TranscriptionSegment>) {
        let TranscriptionResult { words, segments, .. } = self.result();
        (words, segments)
    }
}

/// Stops the server at the end of a test, also of a failed one.
struct Stop<'a>(&'a HttpServer);

impl Drop for Stop<'_> {
    fn drop(&mut self) {
        self.0.stop();
    }
}

/// A running server whose model recognizes words and whose diarization model
/// tells apart voices by amplitude; a much louder one breaks it.
fn speaker_server() -> HttpServer {
    let info = AsrInfo { times_words: true, ..fake_asr::qwen() };
    let model = fake_asr::declared_live(
        info,
        |request, _, _| Ok(words_of(request.pcm16k.len() as f64 / 16000.0)),
        |_: LiveTranscriptionOptions<'_>| -> Result<Box<dyn LiveTranscription>, String> {
            Ok(Box::new(WordsLive::default()))
        },
    );
    let diarizer = fake_asr::diarizer(|samples, rate| {
        if samples.iter().any(|sample| sample.abs() > 0.9) {
            return Err("the diarization model is gone".into());
        }
        Ok(fake_asr::by_arrival(samples, rate))
    });
    let service = AsrService::new(model, AsrServiceOptions::default())
        .and_then(|service| service.with_speaker_models(SpeakerModels { diarizer, prints: None }))
        .expect("service");
    let server = HttpServer::new(
        "127.0.0.1",
        0,
        None,
        HttpServices { asr: Some(Arc::new(service)), ..HttpServices::default() },
        HttpServerOptions { api_key: "test".into(), ..HttpServerOptions::default() },
    )
    .expect("server");
    server.start().expect("start");
    server
}

/// Sends half a second of each voice, then the commit.
fn say(client: &mut Client, voices: &[f32]) {
    for &voice in voices {
        let audio = encode_audio_base64(&encode_pcm16(&[voice; 12000]));
        client.text(&format!(r#"{{"type":"input_audio_buffer.append","audio":"{audio}"}}"#));
    }
    client.text(r#"{"type":"input_audio_buffer.commit"}"#);
}

/// Speaker, text, start, end and id of a segment.
type Row = (String, String, f64, f64, String);

/// The segments of an item, how many came before its commit, and its
/// transcript.
fn item(client: &mut Client) -> (Vec<Row>, usize, String) {
    const PREFIX: &str = "conversation.item.input_audio_transcription.";
    let (mut segments, mut before) = (Vec::new(), 0);
    loop {
        let event = client.next();
        let kind = event.member_str("type", "");
        match kind.strip_prefix(PREFIX) {
            Some("segment") => {
                assert_eq!(event.member_size("content_index", 9), 0);
                segments.push((
                    event.member_str("speaker", ""),
                    event.member_str("text", ""),
                    event.member_double("start", -1.0),
                    event.member_double("end", -1.0),
                    event.member_str("id", ""),
                ));
            }
            Some("completed") => return (segments, before, event.member_str("transcript", "")),
            Some("delta") => {}
            _ if kind == "input_audio_buffer.committed" => before = segments.len(),
            _ => assert_eq!(kind, "conversation.item.created", "{:?}", event.dump()),
        }
    }
}

/// A session with a diarization model names the speaker of each segment,
/// live and after the commit, with one label per speaker for the whole
/// session (only in rusty-gufo).
#[test]
fn realtime_transcription_names_speakers() {
    let server = speaker_server();
    let port = server.port();
    let row = |speaker: &str, text: &str, start, end, id: &str| {
        (speaker.to_owned(), text.to_owned(), start, end, id.to_owned())
    };
    std::thread::scope(|scope| {
        scope.spawn(|| server.run(false));
        let _stop = Stop(&server);
        let mut client = Client::connect(port, "/v1/realtime?intent=transcription");
        client.event("session.created");
        // The second speaker begins; the first follows inside a sentence.
        say(&mut client, &[-0.5, -0.5, -0.5, 0.5, 0.5, 0.5, 0.5, 0.5]);
        let (segments, live, transcript) = item(&mut client);
        assert_eq!(transcript, "w0 w1. w2 w3. w4 w5. w6 w7.");
        assert_eq!(
            segments,
            [
                row("A", "w0 w1.", 0.0, 1.0, "seg_0"),
                row("A", "w2", 1.0, 1.5, "seg_1"),
                row("B", "w3.", 1.5, 2.0, "seg_2"),
                row("B", "w4 w5.", 2.0, 3.0, "seg_3"),
                row("B", "w6 w7.", 3.0, 4.0, "seg_4"),
            ]
        );
        // The commit comes with the activity up to 3 s, whose last word the
        // next one could still give to another speaker.
        assert_eq!(live, 3, "segments that came while audio arrived");
        // Transcribed after the commit: the speakers keep their labels.
        client.text(
            r#"{"type":"session.update","session":{"audio":{"input":{"transcription":{"language":"de"}}}}}"#,
        );
        client.event("session.updated");
        say(&mut client, &[0.5, 0.5, -0.5]);
        let (segments, _, transcript) = item(&mut client);
        assert_eq!(transcript, "w0 w1. w2");
        assert_eq!(
            segments,
            [row("B", "w0 w1.", 0.0, 1.0, "seg_5"), row("A", "w2", 1.0, 1.5, "seg_6")]
        );
        // Without the diarization model the session goes on without speakers,
        // until they are cleared.
        for loud in [1.0, 0.5] {
            say(&mut client, &[loud, 0.5]);
            assert_eq!(item(&mut client), (Vec::new(), 0, "w0 w1.".into()));
        }
        client.text(r#"{"type":"speakers.clear"}"#);
        client.event("speakers.cleared");
        say(&mut client, &[0.5, 0.5]);
        assert_eq!(item(&mut client).0, [row("A", "w0 w1.", 0.0, 1.0, "seg_7")]);
    });
}

/// A live transcription takes the delay of its session, else the server's
/// (only in rusty-gufo).
#[test]
fn realtime_transcription_takes_a_delay() {
    let delays = Arc::new(Mutex::new(Vec::new()));
    let model = |info: AsrInfo| {
        let delays = delays.clone();
        fake_asr::declared_live(
            info,
            |_, _, _| Err("live only".into()),
            move |options: LiveTranscriptionOptions<'_>| -> Result<Box<dyn LiveTranscription>, String> {
                delays.lock().expect("delays").push(options.delay);
                Ok(Box::new(WordsLive::default()))
            },
        )
    };
    let service = |info| AsrService::new(model(info), AsrServiceOptions::default());
    let refused = service(fake_asr::qwen()).expect("service").with_live_delay(LiveDelay::High);
    assert_eq!(
        refused.err().expect("refused"),
        "qwen3-asr-1.7b has no delay of live transcriptions to choose"
    );
    let adjustable = || AsrInfo { live_delays: true, ..fake_asr::qwen() };
    let run = |service: AsrService, updates: &[&str]| {
        let server = HttpServer::new(
            "127.0.0.1",
            0,
            None,
            HttpServices { asr: Some(Arc::new(service)), ..HttpServices::default() },
            HttpServerOptions { api_key: "test".into(), ..HttpServerOptions::default() },
        )
        .expect("server");
        server.start().expect("start");
        std::thread::scope(|scope| {
            scope.spawn(|| server.run(false));
            let _stop = Stop(&server);
            let mut client = Client::connect(server.port(), "/v1/realtime?intent=transcription");
            client.event("session.created");
            let mut answers = Vec::new();
            for delay in updates {
                client.text(&format!(
                    r#"{{"type":"session.update","session":{{"audio":{{"input":{{"transcription":{{"delay":"{delay}"}}}}}}}}}}"#
                ));
                let answer = client.next();
                let error = answer.find("error").map(|error| error.member_str("message", ""));
                answers.push(error.unwrap_or_else(|| answer.member_str("type", "")));
                say(&mut client, &[0.5]);
                item(&mut client);
            }
            answers
        })
    };
    let taken = || std::mem::take(&mut *delays.lock().expect("delays"));
    let plain = service(adjustable()).expect("service");
    assert_eq!(
        run(plain, &["now", "minimal", "xhigh"]),
        ["delay must be minimal, low, medium, high or xhigh", "session.updated", "session.updated"]
    );
    assert_eq!(taken(), [None, Some(LiveDelay::Minimal), Some(LiveDelay::XHigh)]);
    let high = service(adjustable()).and_then(|service| service.with_live_delay(LiveDelay::High));
    run(high.expect("service"), &["now", "low"]);
    assert_eq!(taken(), [Some(LiveDelay::High), Some(LiveDelay::Low)]);
    let fixed = service(fake_asr::qwen()).expect("service");
    assert_eq!(run(fixed, &["high"]), ["delay is not supported by this model"]);
    assert_eq!(taken(), [None]);
}

/// Learns voices over HTTP; returns the ID of the set.
fn learn(port: u16, voices: &[(&str, f32)]) -> String {
    let mut body = String::new();
    for (name, voice) in voices {
        let samples = [*voice; 16000];
        let mut wav = Vec::from(*b"RIFF\x24\x7d\0\0WAVEfmt \x10\0\0\0\x01\0\x01\0");
        wav.extend([16_000u32, 32_000].map(u32::to_le_bytes).concat());
        wav.extend(b"\x02\0\x10\0data\0\x7d\0\0");
        wav.extend(encode_pcm16(&samples));
        let url = format!("data:audio/wav;base64,{}", encode_audio_base64(&wav));
        for (field, value) in [("names", *name), ("references", &url)] {
            body += &format!(
                "--v\r\nContent-Disposition: form-data; name=\"known_speaker_{field}[]\"\r\n\r\n{value}\r\n"
            );
        }
    }
    body += "--v--\r\n";
    let answer = http(
        port,
        &format!(
            "POST /v1/audio/known_speakers HTTP/1.1\r\nContent-Type: multipart/form-data; boundary=v\r\nContent-Length: {}",
            body.len()
        ),
        &body,
    );
    let body = answer.split_once("\r\n\r\n").expect("body").1;
    let set = json::parse(body.as_bytes()).expect("JSON");
    set.member_str("id", "")
}

/// The response to a request.
fn http(port: u16, head: &str, body: &str) -> String {
    let mut stream = TcpStream::connect(("127.0.0.1", port)).expect("connect");
    stream.set_read_timeout(Some(Duration::from_secs(3))).expect("timeout");
    let head = format!(
        "{head}\r\nHost: localhost\r\nAuthorization: Bearer test\r\nConnection: close\r\n\r\n"
    );
    stream.write_all((head + body).as_bytes()).expect("send");
    let mut answer = String::new();
    stream.read_to_string(&mut answer).expect("read");
    answer
}

/// A session knows the voices of its set, and goes back to them, or on to
/// those of another set, whenever the client clears the speakers (only in
/// rusty-gufo).
#[test]
fn realtime_transcription_knows_speakers() {
    let server = speaker_server();
    let port = server.port();
    std::thread::scope(|scope| {
        scope.spawn(|| server.run(false));
        let _stop = Stop(&server);
        let (anna, both) =
            (learn(port, &[("Anna", 0.5)]), learn(port, &[("Ben", -0.5), ("Anna", 0.5)]));
        let mut client = Client::connect(
            port,
            &format!("/v1/realtime?intent=transcription&known_speakers={anna}"),
        );
        client.event("session.created");
        let speakers = |client: &mut Client, voices: &[f32]| -> Vec<String> {
            say(client, voices);
            item(client).0.into_iter().map(|row| row.0).collect()
        };
        assert_eq!(speakers(&mut client, &[-0.5, -0.5, 0.5, 0.5]), ["A", "Anna"]);
        // The model has three places: the third stranger is taken for Anna.
        assert_eq!(speakers(&mut client, &[0.3, 0.3, 0.7, 0.7]), ["B", "Anna"]);
        let cleared = |client: &mut Client, event: &str, set: &str| {
            client.text(event);
            assert_eq!(client.event("speakers.cleared").member_str("known_speakers", ""), set);
        };
        cleared(&mut client, r#"{"type":"speakers.clear"}"#, &anna);
        assert_eq!(speakers(&mut client, &[0.7, 0.7, 0.5, 0.5]), ["A", "Anna"]);
        // An item keeps the speakers it began with, live as it is.
        let audio = encode_audio_base64(&encode_pcm16(&[0.7; 12000]));
        client.text(&format!(r#"{{"type":"input_audio_buffer.append","audio":"{audio}"}}"#));
        client.next();
        cleared(
            &mut client,
            &format!(r#"{{"type":"speakers.clear","known_speakers":"{both}"}}"#),
            &both,
        );
        assert_eq!(speakers(&mut client, &[0.7, 0.5, 0.5]), ["A", "Anna"]);
        assert_eq!(speakers(&mut client, &[0.5, 0.5, -0.5, -0.5]), ["Anna", "Ben"]);
        // A deleted set stays with the sessions that know it.
        let deleted = http(port, &format!("DELETE /v1/audio/known_speakers/{both} HTTP/1.1"), "");
        assert!(deleted.starts_with("HTTP/1.1 200"), "{deleted}");
        cleared(&mut client, r#"{"type":"speakers.clear"}"#, &both);
        assert_eq!(speakers(&mut client, &[-0.5, -0.5]), ["Ben"]);
        client.text(&format!(r#"{{"type":"speakers.clear","known_speakers":"{both}"}}"#));
        assert!(client.event("error").dump().expect("dump").contains("known speakers not found"));
        cleared(&mut client, r#"{"type":"speakers.clear","known_speakers":null}"#, "");
        assert_eq!(speakers(&mut client, &[-0.5, -0.5, 0.5, 0.5]), ["A", "B"]);
        // No session starts from an unknown set.
        let refused = http(
            port,
            &format!("GET /v1/realtime?intent=transcription&known_speakers={both} HTTP/1.1"),
            "",
        );
        assert!(refused.starts_with("HTTP/1.1 404"), "{refused}");
    });
}

/// A frozen copy of `take_speech_segments`, the segmenter the speech stream
/// session (`gufo-speech-stream`) replaced, as Gufo 0.39.0 freezes its C++
/// `TakeSpeechSegments`.
fn frozen_take_speech_segments(
    pending: &mut String,
    granularity: &str,
    flush: bool,
) -> Vec<String> {
    let mut result = Vec::new();
    if granularity != "none" {
        let bytes = pending.as_bytes();
        let clause = granularity == "clause";
        let mut start = 0;
        let mut i = 0;
        while i < bytes.len() {
            let c = bytes[i];
            let latin =
                matches!(c, b'.' | b'!' | b'?') || (clause && matches!(c, b',' | b';' | b':'));
            let mut end = 0;
            if c == b'\n' {
                end = i + 1;
            }
            if latin && i + 1 < bytes.len() && matches!(bytes[i + 1], b' ' | b'\n' | b'\t') {
                end = i + 1;
            }
            let tail = &bytes[i..];
            for mark in ["。", "！", "？", "।"] {
                if tail.starts_with(mark.as_bytes()) {
                    end = i + mark.len();
                }
            }
            if clause {
                for mark in ["，", "；", "：", "،"] {
                    if tail.starts_with(mark.as_bytes()) {
                        end = i + mark.len();
                    }
                }
            }
            if end != 0 {
                result.push(pending[start..end].to_owned());
                start = end;
                i = end;
                continue;
            }
            i += 1;
        }
        pending.drain(..start);
    }
    if flush && !pending.is_empty() {
        result.push(std::mem::take(pending));
    }
    result
}

/// `std::mt19937`, so seed 1507 draws the texts Gufo's
/// `SegmenterMatchesFrozenCopy` draws.
struct Mt19937 {
    state: [u32; 624],
    index: usize,
}

impl Mt19937 {
    fn new(seed: u32) -> Self {
        let mut state = [0u32; 624];
        state[0] = seed;
        for i in 1..624 {
            let previous = state[i - 1];
            state[i] =
                1_812_433_253u32.wrapping_mul(previous ^ (previous >> 30)).wrapping_add(i as u32);
        }
        Self { state, index: 624 }
    }

    fn next(&mut self) -> usize {
        if self.index == 624 {
            for i in 0..624 {
                let bits =
                    (self.state[i] & 0x8000_0000) | (self.state[(i + 1) % 624] & 0x7FFF_FFFF);
                let mut twisted = bits >> 1;
                if bits & 1 != 0 {
                    twisted ^= 0x9908_B0DF;
                }
                self.state[i] = self.state[(i + 397) % 624] ^ twisted;
            }
            self.index = 0;
        }
        let mut y = self.state[self.index];
        self.index += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9D2C_5680;
        y ^= (y << 15) & 0xEFC6_0000;
        y ^= y >> 18;
        y as usize
    }
}

type Starts = Vec<(i64, String)>;

/// Accepts every body and records each `audio.start`.
#[derive(Default)]
struct RecordingHost {
    starts: std::cell::RefCell<Starts>,
}

impl gufo_speech_stream::Host for RecordingHost {
    fn send_text(&self, text: &str) -> bool {
        let event = json::parse(text.as_bytes()).expect("event");
        if event.member_str("type", "") == "audio.start" {
            self.starts.borrow_mut().push((
                event.member_double("sentence_index", -1.0) as i64,
                event.member_str("sentence_text", ""),
            ));
        }
        true
    }

    fn send_binary(&self, _: &[u8]) -> bool {
        true
    }

    fn cancelled(&self) -> bool {
        false
    }

    fn log_info(&self, _: &str) {}

    fn validate(&self, _: &str) -> gufo_speech_stream::Call {
        gufo_speech_stream::Call::Ok
    }

    fn synthesize(
        &self,
        _: &str,
        _: &std::cell::Cell<bool>,
        _: &mut dyn FnMut(&[u8]) -> bool,
    ) -> gufo_speech_stream::Call {
        gufo_speech_stream::Call::Ok
    }
}

/// Gufo 0.39.0's `SegmenterMatchesFrozenCopy`: streams seeded random texts
/// through the speech stream session, with a service that accepts every
/// body, and compares each `audio.start` with the frozen segmenter. Splits
/// fall on character boundaries, as WebSocket text frames must be UTF-8.
#[test]
fn segmenter_matches_frozen_copy() {
    use gufo_speech_stream::{KEEP_READING, Service, Session};

    let mut check = Mt19937::new(5489);
    let tenth_thousand = (0..10_000).map(|_| check.next()).last();
    assert_eq!(tenth_thousand, Some(4_123_659_995), "std::mt19937 as the standard defines it");

    let alphabet = [
        "a", "B", "z", ".", "!", "?", ",", ";", ":", " ", "\t", "\n", "。", "！", "？", "।", "，",
        "；", "：", "،", "3", ".", "1", "4",
    ];
    let host = RecordingHost::default();
    let mut random = Mt19937::new(1507);
    let (mut texts, mut segments) = (0, 0);
    for granularity in ["none", "sentence", "clause"] {
        let mut session = Session::new(Service { sample_rate: 24000, ..Service::default() });
        let mut handle = |message: &str| {
            assert_eq!(
                session.handle(&host, message.as_bytes()),
                KEEP_READING,
                "speech stream closed on {message}"
            );
        };
        handle(
            &Value::object()
                .with("type", "session.config")
                .with("response_format", "pcm")
                .with("split_granularity", granularity)
                .dump()
                .expect("dump"),
        );
        for n in 0..100 {
            let mut parts = vec![String::new()];
            let (mut pending, mut text) = (String::new(), String::new());
            let mut expected = Starts::new();
            let mut take = |pending: &mut String, flush: bool| {
                for part in frozen_take_speech_segments(pending, granularity, flush) {
                    if part.bytes().any(|b| !matches!(b, b' ' | b'\r' | b'\n' | b'\t')) {
                        expected.push((expected.len() as i64, part));
                    }
                }
            };
            let each_character = n < 20;
            while text.len() < 200 - 4 {
                let mut unit = alphabet[random.next() % alphabet.len()];
                if random.next().is_multiple_of(16) {
                    unit = "3.14";
                }
                text.push_str(unit);
                if !parts.last().expect("part").is_empty()
                    && (each_character || random.next().is_multiple_of(24))
                {
                    parts.push(String::new());
                }
                parts.last_mut().expect("part").push_str(unit);
            }
            for part in &parts {
                pending.push_str(part);
                take(&mut pending, false);
            }
            take(&mut pending, true);
            if expected.len() > 64 {
                continue;
            }
            host.starts.borrow_mut().clear();
            for part in &parts {
                handle(
                    &Value::object()
                        .with("type", "input.text")
                        .with("text", part.as_str())
                        .dump()
                        .expect("dump"),
                );
            }
            handle(r#"{"type":"input.done"}"#);
            assert_eq!(
                *host.starts.borrow(),
                expected,
                "segments differ ({granularity}): {text:?}"
            );
            texts += 1;
            segments += expected.len();
        }
    }
    eprintln!("segmenter differential: {texts} texts, {segments} segments");
    assert!(texts > 200, "{texts}");
}

/// A model that takes its audio at 24 kHz (Gufo #1870's `NativeRateRunner`).
struct NativeRate {
    info: AsrInfo,
    expected: Vec<f32>,
    calls: Arc<AtomicUsize>,
}

impl AsrModel for NativeRate {
    fn info(&self) -> &AsrInfo {
        &self.info
    }

    fn transcribe(
        &self,
        request: &TranscriptionRequest,
        on_text: Option<TextSink<'_>>,
        _: &dyn Fn() -> bool,
    ) -> Result<TranscriptionResult, TranscriptionError> {
        assert!(request.pcm16k.is_empty());
        let audio = gufo_serve::wav::decode_wav(&request.wav).expect("float WAV");
        assert!(audio.sample_rate == 24000 && audio.channels == 1);
        assert_eq!(audio.samples, self.expected);
        self.calls.fetch_add(1, Ordering::SeqCst);
        if let Some(sink) = on_text
            && !sink("heard")
        {
            return Err("cancelled".into());
        }
        Ok(TranscriptionResult { text: "heard".into(), ..TranscriptionResult::default() })
    }

    fn input_sample_rate(&self) -> u32 {
        24000
    }
}

/// Committed realtime buffers reach a model at its declared rate: 24 kHz
/// audio goes to a 24 kHz model unchanged, with no 16 kHz step in between
/// (Gufo #1870's `RealtimeTurnsUseProviderRate`, without spoken
/// conversations).
#[test]
fn realtime_turns_use_the_model_rate() {
    // A 10 kHz tone, which 16 kHz audio cannot carry.
    let tone: Vec<f32> = (0..4800)
        .map(|i| 0.5 * (2.0 * std::f64::consts::PI * 10000.0 * f64::from(i) / 24000.0).sin() as f32)
        .collect();
    let pcm = encode_pcm16(&tone);
    let calls = Arc::new(AtomicUsize::new(0));
    let model =
        NativeRate { info: fake_asr::qwen(), expected: decode_pcm16(&pcm), calls: calls.clone() };
    let asr = Arc::new(
        AsrService::new(Box::new(model), AsrServiceOptions::default()).expect("ASR service"),
    );
    assert_eq!(asr.input_sample_rate(), 24000);
    let server = HttpServer::new(
        "127.0.0.1",
        0,
        None,
        HttpServices { asr: Some(asr), ..HttpServices::default() },
        HttpServerOptions { api_key: "test".into(), ..HttpServerOptions::default() },
    )
    .expect("server");
    server.start().expect("start");
    let port = server.port();
    let append = format!(
        r#"{{"type":"input_audio_buffer.append","audio":"{}"}}"#,
        encode_audio_base64(&pcm)
    );
    std::thread::scope(|scope| {
        scope.spawn(|| server.run(false));
        {
            let mut client = Client::connect(port, "/v1/realtime?intent=transcription");
            client.event("session.created");
            client.text(&append);
            client.text(r#"{"type":"input_audio_buffer.commit"}"#);
            client.event("input_audio_buffer.committed");
            client.event("conversation.item.created");
            client.event("conversation.item.input_audio_transcription.delta");
            let done = client.event("conversation.item.input_audio_transcription.completed");
            assert_eq!(done.member_str("transcript", ""), "heard");
        }
        server.stop();
    });
    assert_eq!(calls.load(Ordering::SeqCst), 1);
}
