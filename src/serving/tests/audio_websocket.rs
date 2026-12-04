//! Port of `tests/cli/audio_websocket_test.cpp`: both speech WebSockets end
//! to end through a running server, server turn detection, and live
//! transcription against a fake stream.

use std::io::{Read, Write};
use std::net::TcpStream;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use gufo_core::json::{self, Value};
use gufo_serve::asr_model::{LiveTranscription, TextDelta, TranscriptionResult};
use gufo_serve::asr_service::{AsrService, AsrServiceOptions};
use gufo_serve::audio_stream::{encode_audio_base64, encode_pcm16};
use gufo_serve::http::HttpServerOptions;
use gufo_serve::http::server::{HttpServer, HttpServices};
use gufo_serve::tts_model::SynthesisResult;
use gufo_serve::tts_service::{TtsService, TtsServiceOptions};
use gufo_serve::voice_activity::{
    MIN_SPEECH_MS, VadSettings, VoiceActivity, parse_turn_detection, turn_detection_json,
};

const KEY: &str = "dGhlIHNhbXBsZSBub25jZQ==";

struct Client {
    stream: TcpStream,
    headers: String,
}

impl Client {
    fn new(port: u16, path: &str, first: &[u8], key: &str, authorization: &str) -> Self {
        let stream = TcpStream::connect(("127.0.0.1", port)).expect("connect");
        stream
            .set_read_timeout(Some(Duration::from_secs(3)))
            .expect("timeout");
        let mut client = Self {
            stream,
            headers: String::new(),
        };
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
        assert_eq!(
            event.member_str("type", ""),
            kind,
            "{}",
            String::from_utf8_lossy(&payload)
        );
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
        Arc::new(TtsService::new(TtsServiceOptions {
            validate_model: false,
            voices: vec!["vivian".into()],
            runner: Some(Box::new(move |request, on_audio, check| {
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
            })),
            ..TtsServiceOptions::default()
        }))
    };
    let asr = {
        let asr_calls = asr_calls.clone();
        Arc::new(AsrService::new(AsrServiceOptions {
            validate_model: false,
            runner: Some(Box::new(move |request, on_text, _| {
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
            })),
            ..AsrServiceOptions::default()
        }))
    };
    let server = HttpServer::new(
        "127.0.0.1",
        0,
        None,
        HttpServices {
            tts: Some(tts),
            asr: Some(asr),
            ..HttpServices::default()
        },
        HttpServerOptions {
            api_key: "test".into(),
            ..HttpServerOptions::default()
        },
    )
    .expect("server");
    server.start().expect("start");
    let port = server.port();
    std::thread::scope(|scope| {
        scope.spawn(|| server.run(false));
        {
            let denied = Client::new(port, "/v1/realtime", b"", KEY, "");
            assert!(
                denied.headers.starts_with("HTTP/1.1 401"),
                "{}",
                denied.headers
            );
            let invalid = Client::new(port, "/v1/realtime", b"", "bad", "Bearer test");
            assert!(
                invalid.headers.starts_with("HTTP/1.1 400"),
                "{}",
                invalid.headers
            );
        }
        {
            let first = Client::frame(
                br#"{"type":"session.update","session":{"type":"transcription","audio":{"input":{"transcription":{"model":"qwen3-asr","language":"en"},"turn_detection":null}}}}"#,
                1,
                true,
                true,
            );
            let mut client = Client::new(
                port,
                "/v1/realtime?intent=transcription",
                &first,
                KEY,
                "Bearer test",
            );
            assert!(
                client.headers.starts_with("HTTP/1.1 101"),
                "{}",
                client.headers
            );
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
            let split = message
                .windows(2)
                .position(|w| w == "é".as_bytes())
                .expect("é")
                + 1;
            client.send(&Client::frame(&message[..split], 1, false, true));
            client.send(&Client::frame(b"ping", 9, true, true));
            assert_eq!(client.receive(), (10, b"ping".to_vec()));
            client.send(&Client::frame(&message[split..], 0, true, true));
            assert_eq!(
                client.event("audio.start").member_str("sentence_text", ""),
                "Hello é."
            );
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

/// The server's receive timeout is an idle limit. A client that only listens
/// to streamed output must stay connected; a silent session closes cleanly.
#[test]
fn listening_client_is_not_idle() {
    let listener = std::net::TcpListener::bind(("127.0.0.1", 0)).expect("bind");
    let mut client = TcpStream::connect(listener.local_addr().expect("address")).expect("connect");
    let (server, _) = listener.accept().expect("accept");
    server
        .set_read_timeout(Some(Duration::from_millis(300)))
        .expect("idle limit");
    client
        .set_read_timeout(Some(Duration::from_secs(3)))
        .expect("client timeout");
    let socket = gufo_serve::http::websocket::WebSocket::new(server, Vec::new()).expect("socket");
    // Unmasked final binary frames with a five-byte payload.
    let streaming_until = Instant::now() + Duration::from_millis(1200);
    while Instant::now() < streaming_until {
        assert!(socket.send_binary(b"audio"));
        let mut frame = [0u8; 7];
        client.read_exact(&mut frame).expect("frame");
        assert_eq!(&frame, b"\x82\x05audio");
        std::thread::sleep(Duration::from_millis(50));
    }
    assert!(!socket.cancelled());
    let mut close = [0u8; 4];
    client.read_exact(&mut close).expect("close frame");
    assert_eq!(&close, b"\x88\x02\x03\xe9");
    assert!(socket.cancelled());
}

/// 24 kHz PCM16 of silence (quiet noise) or a speech-loud tone.
fn pcm(seconds: f64, loud: bool) -> Vec<u8> {
    let mut state = 7u32;
    let samples: Vec<f32> = (0..(seconds * 24000.0) as usize)
        .map(|i| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let noise = ((state >> 8) as f32 / (1u32 << 24) as f32 - 0.5) * 0.002;
            noise
                + if loud {
                    0.3 * (0.11 * i as f32).sin()
                } else {
                    0.0
                }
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
        VadSettings {
            threshold: 0.5,
            silence_duration_ms: 300,
            ..VadSettings::default()
        },
        24000,
    );
    assert!(vad.push(&samples(&pcm(1.0, false))).is_empty());
    let start = vad.push(&samples(&pcm(0.5, true)));
    assert!(start.len() == 1 && start[0].start, "{start:?}");
    // The first voiced frame, within one frame of the tone's onset.
    assert!(
        (24000..=24000 + 480).contains(&start[0].sample),
        "{start:?}"
    );
    assert!(vad.speaking());
    let stop = vad.push(&samples(&pcm(0.5, false)));
    assert!(stop.len() == 1 && !stop[0].start, "{stop:?}");
    assert!(
        (36000 + 7200..=36000 + 7680).contains(&stop[0].sample),
        "{stop:?}"
    );
    assert!(!vad.speaking());
    // A 60 ms click starts nothing; 140 ms of speech is too little for a turn.
    assert!(
        vad.push(&samples(&[pcm(0.06, true), pcm(0.5, false)].concat()))
            .is_empty()
    );
    let burst = vad.push(&samples(&[pcm(0.14, true), pcm(0.5, false)].concat()));
    assert!(
        burst.len() == 2 && burst[1].voiced_ms < MIN_SPEECH_MS,
        "{burst:?}"
    );
    // Steady loud noise is the floor, not speech.
    let mut steady = VoiceActivity::new(VadSettings::default(), 24000);
    let mut started = false;
    for _ in 0..20 {
        for event in steady.push(&samples(&pcm(0.25, true))) {
            started |= event.start && event.sample > 24000 * 4;
        }
    }
    assert!(!started);

    let parse = |text: &str| parse_turn_detection(&json::parse(text.as_bytes()).expect("json"));
    assert_eq!(parse("null"), Ok(None));
    assert_eq!(
        parse(r#"{"type":"semantic_vad"}"#).expect_err("refused"),
        "turn_detection.type must be server_vad (semantic_vad is not supported)"
    );
    assert_eq!(
        parse(r#"{"threshold":0.5}"#).expect_err("refused"),
        "turn_detection needs type server_vad"
    );
    assert_eq!(
        parse(r#"{"type":"server_vad","threshold":1.5}"#).expect_err("refused"),
        "turn_detection.threshold is in [0, 1]"
    );
    assert_eq!(
        parse(r#"{"type":"server_vad","silence_duration_ms":2.5}"#).expect_err("refused"),
        "turn_detection.silence_duration_ms is an integer in [0, 10000]"
    );
    assert_eq!(
        parse(r#"{"type":"server_vad","create_response":1}"#).expect_err("refused"),
        "turn_detection.create_response must be a boolean"
    );
    assert_eq!(
        parse(r#"{"type":"server_vad","idle_timeout_ms":5}"#).expect_err("refused"),
        "unsupported turn_detection field: idle_timeout_ms"
    );
    let settings = parse(
        r#"{"type":"server_vad","threshold":0.25,"prefix_padding_ms":100,"silence_duration_ms":200,"create_response":false,"idle_timeout_ms":null}"#,
    )
    .expect("settings")
    .expect("server_vad");
    assert_eq!(
        turn_detection_json(Some(&settings)).dump().expect("dump"),
        r#"{"type":"server_vad","threshold":0.25,"prefix_padding_ms":100,"silence_duration_ms":200,"create_response":false,"interrupt_response":true}"#
    );
    assert!(turn_detection_json(None).is_null());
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
    let asr = Arc::new(AsrService::new(AsrServiceOptions {
        validate_model: false,
        model_id: "live".into(),
        runner: Some(Box::new(|_, _, _| Err("no upload path".into()))),
        live: Some(Box::new(
            |rate: u32| -> Result<Box<dyn LiveTranscription>, String> {
                assert_eq!(rate, 24000);
                Ok(Box::new(FakeLive::default()))
            },
        )),
        ..AsrServiceOptions::default()
    }));
    assert!(asr.supports_live());
    let server = HttpServer::new(
        "127.0.0.1",
        0,
        None,
        HttpServices {
            asr: Some(asr),
            ..HttpServices::default()
        },
        HttpServerOptions {
            api_key: "test".into(),
            ..HttpServerOptions::default()
        },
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
                client
                    .event("error")
                    .find("error")
                    .expect("error")
                    .member_str("message", ""),
                "commit or clear audio before session.update"
            );
            client.text(r#"{"type":"input_audio_buffer.commit"}"#);
            assert_eq!(
                client
                    .event("input_audio_buffer.committed")
                    .member_str("item_id", ""),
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
                failed
                    .find("error")
                    .expect("error")
                    .member_str("message", ""),
                "no upload path"
            );
        }
        {
            // Transcription with server turn detection commits by itself.
            let mut client = Client::connect(port, "/v1/realtime?intent=transcription");
            client.event("session.created");
            client.text(
                r#"{"type":"session.update","session":{"type":"transcription","audio":{"input":{"turn_detection":{"type":"server_vad","silence_duration_ms":200}}}}}"#,
            );
            let updated = client.event("session.updated");
            assert_eq!(
                updated
                    .find("session")
                    .and_then(|session| session.find("audio"))
                    .and_then(|audio| audio.find("input"))
                    .and_then(|input| input.find("turn_detection"))
                    .expect("turn_detection")
                    .dump()
                    .expect("dump"),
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
            assert_eq!(
                event.member_str("type", ""),
                "input_audio_buffer.speech_stopped"
            );
            assert_eq!(
                client
                    .event("input_audio_buffer.committed")
                    .member_str("item_id", ""),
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
            assert_eq!(
                event.member_str("type", ""),
                "input_audio_buffer.speech_stopped"
            );
            client.event("input_audio_buffer.cleared");
        }
        server.stop();
    });
}
