//! Gufo 0.39.0's golden ASR and TTS WebSocket sessions (`GoldenSequences`
//! of `tests/serving/audio/audio_websocket_test.cpp`, #1515). The protocols
//! run inside the server, so the oracle is what the server sends: every frame
//! in and out, the close, the `asr` and `tts` log lines and what the scripted
//! fakes were asked, which must equal
//! `tests/serving/audio/audio_websocket_golden.jsonl` as Gufo recorded it
//! before its protocols moved to Rust. A binary of its own, since it
//! intercepts every thread's log lines. `GUFO_AUDIO_WEBSOCKET_GOLDEN_WRITE=1`
//! rewrites the file; regenerate it only for an intended behavior change and
//! list each difference.

mod fake_asr;
mod fake_tts;

use std::collections::{BTreeMap, VecDeque};
use std::io::{ErrorKind, Read, Write};
use std::net::{Shutdown, TcpStream};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use gufo_core::json::{self, Value};
use gufo_ext_asr::{
    LiveTranscription, LiveTranscriptionOptions, TextDelta, TextSink, TranscriptionError,
    TranscriptionRequest, TranscriptionResult,
};
use gufo_ext_tts::{
    ConditioningCapabilities, ConditioningMode, SynthesisResult, TtsInfo, TtsModel,
};
use gufo_serve::asr_service::{AsrService, AsrServiceOptions};
use gufo_serve::audio_stream::{encode_audio_base64, encode_pcm16};
use gufo_serve::http::HttpServerOptions;
use gufo_serve::http::server::{HttpServer, HttpServices};
use gufo_serve::logging;
use gufo_serve::tts_service::{TtsService, TtsServiceOptions};

const GOLDEN: &str =
    concat!(env!("CARGO_MANIFEST_DIR"), "/../../tests/serving/audio/audio_websocket_golden.jsonl");

// A 2-sample mono 24 kHz PCM16 WAV, base64.
const REFERENCE_WAV: &str =
    "UklGRiwAAABXQVZFZm10IBAAAAABAAEAwF0AAIC7AAACABAAZGF0YQgAAAAAAOgDGPwAAA==";

/// What the scripted fakes do next ("ok" once a queue is empty) and what
/// they were asked, in order.
struct Script {
    outcomes: BTreeMap<String, VecDeque<String>>,
    calls: Vec<Value>,
}

static SCRIPT: Mutex<Script> = Mutex::new(Script { outcomes: BTreeMap::new(), calls: Vec::new() });

fn fakes() -> MutexGuard<'static, Script> {
    SCRIPT.lock().unwrap_or_else(PoisonError::into_inner)
}

fn next(fake: &str) -> String {
    fakes().outcomes.get_mut(fake).and_then(VecDeque::pop_front).unwrap_or_else(|| "ok".into())
}

fn call(call: Value) {
    fakes().calls.push(call);
}

fn queue(fake: &str, outcomes: &[&str]) {
    fakes().outcomes.entry(fake.into()).or_default().extend(outcomes.iter().map(|&o| o.into()));
}

/// Long frames keep their start, size and hash, so the file stays readable.
fn short(text: &str) -> String {
    if text.len() <= 512 {
        return text.into();
    }
    let mut hash: u64 = 14_695_981_039_346_656_037;
    for &byte in text.as_bytes() {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(1_099_511_628_211);
    }
    format!(
        "{}...<{} bytes, fnv1a64 {hash:016x}>",
        String::from_utf8_lossy(&text.as_bytes()[..96]),
        text.len()
    )
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

fn call_record(name: &str) -> Value {
    Value::object().with("call", name)
}

fn number(value: usize) -> Value {
    Value::from(value as f64)
}

/// A live stream that hears "a" per push and "." at the end, unless the
/// script makes the push or finish fail or panic.
#[derive(Default)]
struct ScriptedLive {
    text: String,
}

impl Drop for ScriptedLive {
    fn drop(&mut self) {
        call(call_record("live.free"));
    }
}

impl LiveTranscription for ScriptedLive {
    fn push(&mut self, samples: &[f32], on_text: TextDelta<'_>) -> Result<bool, String> {
        call(call_record("live.push").with("samples", number(samples.len())));
        match next("live.push").as_str() {
            "fail" => return Err("scripted push failure".into()),
            "throw" => panic!("scripted push throw"),
            _ => {}
        }
        self.text.push('a');
        Ok(on_text("a"))
    }

    fn finish(&mut self, on_text: TextDelta<'_>) -> Result<bool, String> {
        call(call_record("live.finish"));
        match next("live.finish").as_str() {
            "fail" => return Err("scripted finish failure".into()),
            "throw" => panic!("scripted finish throw"),
            _ => {}
        }
        self.text.push('.');
        Ok(on_text("."))
    }

    fn text(&self) -> &str {
        &self.text
    }
}

fn scripted_transcribe(
    request: &TranscriptionRequest,
    mut on_text: Option<TextSink<'_>>,
    _: &dyn Fn() -> bool,
) -> Result<TranscriptionResult, TranscriptionError> {
    call(
        call_record("asr.transcribe")
            .with("pcm16k_samples", number(request.pcm16k.len()))
            .with("language", request.language.as_deref().map_or(Value::Null, Value::from))
            .with("context", short(&request.context))
            .with("max_new_tokens", number(request.max_new_tokens))
            .with("streams_text", on_text.is_some()),
    );
    match next("asr").as_str() {
        "fail" => return Err(TranscriptionError::from("scripted failure")),
        "throw" => panic!("scripted throw"),
        _ => {}
    }
    // Cumulative text; the repeat is an unchanged step.
    for text in ["Hello", "Hello", "Hello world."] {
        if let Some(sink) = on_text.as_mut()
            && !sink(text)
        {
            return Err(String::new().into());
        }
    }
    Ok(TranscriptionResult { text: "Hello world.".into(), chunks: 1, ..Default::default() })
}

/// A CustomVoice stand-in that also clones and takes instructions.
fn scripted_synthesizer() -> Box<dyn TtsModel> {
    let info = TtsInfo {
        conditioning: ConditioningCapabilities {
            unconditioned: true,
            require_voice: false,
            default_voice: "vivian".into(),
            reference_audio: ConditioningMode::Optional,
            reference_presets: false,
            instructions: ConditioningMode::Optional,
        },
        voices: vec!["vivian".into(), "clone".into()],
        ..fake_tts::qwen(fake_tts::Variant::CustomVoice)
    };
    fake_tts::model(info, |request, on_audio, _| {
        call(
            call_record("tts.synthesize")
                .with("text", short(&request.text))
                .with("speaker", &request.speaker)
                .with("language", &request.language)
                .with("instruct", &request.instruct)
                .with("reference_samples", number(request.reference_audio.samples.len()))
                .with("reference_text", &request.reference_text)
                .with("speaker_embedding_only", request.speaker_embedding_only)
                .with("max_new_tokens", number(request.max_new_tokens))
                .with("seed", f64::from(request.sampling.seed))
                .with("streams_audio", on_audio.is_some()),
        );
        let outcome = next("tts");
        match outcome.as_str() {
            "fail" => return Err("scripted failure".into()),
            "throw" => panic!("scripted throw"),
            _ => {}
        }
        let result = SynthesisResult {
            sample_rate: 24000,
            code_groups: 16,
            samples: vec![-0.5, 0.0, 0.5],
            ..SynthesisResult::default()
        };
        let Some(sink) = on_audio else {
            return Ok(result);
        };
        if !sink(&result.samples) {
            return Err(String::new());
        }
        if outcome == "fail_after_audio" {
            return Err("scripted failure after audio".into());
        }
        if sink(&result.samples) { Ok(result) } else { Err(String::new()) }
    })
}

/// The `asr` and `tts` lines the server logged, from `request=` on; the
/// rest carries the level.
static LOGS: Mutex<Vec<String>> = Mutex::new(Vec::new());

fn logs() -> MutexGuard<'static, Vec<String>> {
    LOGS.lock().unwrap_or_else(PoisonError::into_inner)
}

fn frame(payload: &[u8], opcode: u8) -> Vec<u8> {
    let mut frame = vec![128 | opcode];
    let size = payload.len();
    if size < 126 {
        frame.push(128 | size as u8);
    } else if size <= 65535 {
        frame.push(128 | 126);
        frame.extend_from_slice(&(size as u16).to_be_bytes());
    } else {
        frame.push(128 | 127);
        frame.extend_from_slice(&(size as u64).to_be_bytes());
    }
    frame.extend_from_slice(b"abcd");
    frame.extend(payload.iter().enumerate().map(|(i, &byte)| byte ^ b"abcd"[i % 4]));
    frame
}

/// One recorded session: the frames it sent and received, in order, then
/// the server's close, its asr/tts log lines and the fakes' calls.
struct Recorder<'a> {
    lines: &'a mut Vec<String>,
    name: String,
    stream: Option<TcpStream>,
    records: Vec<Value>,
    last_opcode: u8,
    last_payload: Vec<u8>,
}

impl<'a> Recorder<'a> {
    fn new(lines: &'a mut Vec<String>, name: &str, port: u16, path: &str) -> Self {
        logs().clear();
        let mut stream = TcpStream::connect(("127.0.0.1", port)).expect("connect");
        stream.set_read_timeout(Some(Duration::from_secs(3))).expect("timeout");
        stream.set_write_timeout(Some(Duration::from_secs(3))).expect("timeout");
        stream
            .write_all(
                format!(
                    "GET {path} HTTP/1.1\r\nHost: localhost\r\nUpgrade: other,\twebsocket\r\n\
                     Connection: keep-alive,\tUpgrade\r\nSec-WebSocket-Version: 13\r\n\
                     Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\r\n"
                )
                .as_bytes(),
            )
            .expect("send");
        let mut headers = Vec::new();
        while !headers.ends_with(b"\r\n\r\n") {
            let mut byte = [0u8];
            stream.read_exact(&mut byte).expect("headers");
            headers.push(byte[0]);
        }
        // Back-to-back frames would otherwise wait for delayed ACKs.
        stream.set_nodelay(true).expect("nodelay");
        let recorder = Self {
            lines,
            name: name.into(),
            stream: Some(stream),
            records: Vec::new(),
            last_opcode: 0,
            last_payload: Vec::new(),
        };
        if !headers.starts_with(b"HTTP/1.1 101") {
            recorder.fail(&format!("no WebSocket upgrade: {}", String::from_utf8_lossy(&headers)));
        }
        recorder
    }

    fn stream(&mut self) -> &mut TcpStream {
        self.stream.as_mut().expect("open session")
    }

    fn send(&mut self, text: &str) {
        let record = self.record("in").with("text", short(text));
        self.records.push(record);
        let bytes = frame(text.as_bytes(), 1);
        self.stream().write_all(&bytes).expect("send");
    }

    /// Sends `text`, then reads the `count` frames it answers with.
    fn exchange(&mut self, text: &str, count: usize) {
        self.send(text);
        self.read(count);
    }

    fn read(&mut self, count: usize) {
        for i in 0..count {
            if self.receive() == 8 {
                self.fail(&format!("closed while reading frame {} of {count}", i + 1));
            }
        }
    }

    /// Reads until a text event of `kind`.
    fn until(&mut self, kind: &str) {
        loop {
            if self.receive() == 8 {
                self.fail(&format!("closed before {kind}"));
            }
            if self.last_opcode == 1
                && json::parse(&self.last_payload).is_ok_and(|e| e.member_str("type", "") == kind)
            {
                return;
            }
        }
    }

    /// 100 ms appends of 24 kHz PCM16.
    fn speak(&mut self, pcm: &[u8]) {
        for chunk in pcm.chunks(4800) {
            self.send(&format!(
                r#"{{"type":"input_audio_buffer.append","audio":"{}"}}"#,
                encode_audio_base64(chunk)
            ));
        }
    }

    /// The client closes with 1000 and records the server's reply.
    fn close(&mut self) {
        let record = self.record("in").with("close", 1000.0);
        self.records.push(record);
        let bytes = frame(&[0x03, 0xE8], 8);
        self.stream().write_all(&bytes).expect("close");
        self.server_close();
    }

    /// Records frames up to the server's close.
    fn server_close(&mut self) {
        while self.receive() != 8 {}
        // The handler has returned once the server shuts the connection
        // down, after its last log line.
        let mut stream = self.stream.take().expect("open session");
        let _ = stream.shutdown(Shutdown::Write);
        stream.set_read_timeout(Some(Duration::from_secs(5))).expect("timeout");
        let mut sink = [0u8; 256];
        loop {
            match stream.read(&mut sink) {
                Ok(0) => break,
                Ok(_) => {}
                Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) => {
                    self.fail("the server kept the connection open after its close")
                }
                Err(_) => break,
            }
        }
        drop(stream);
        let captured = std::mem::take(&mut *logs());
        for line in captured {
            let record = self.record("log").with("line", line);
            self.records.push(record);
        }
        let (calls, unused) = {
            let mut script = fakes();
            let calls = std::mem::take(&mut script.calls);
            let unused =
                script.outcomes.iter().find(|(_, q)| !q.is_empty()).map(|(f, _)| f.clone());
            (calls, unused)
        };
        if let Some(fake) = unused {
            self.fail(&format!("unused scripted outcome for {fake}"));
        }
        for call in calls {
            let mut record = self.record("fake");
            for (key, value) in call.members() {
                record.set(key, value.clone());
            }
            self.records.push(record);
        }
        let dumps: Vec<String> =
            self.records.iter().map(|record| record.dump().expect("record")).collect();
        let mut id = String::new();
        for text in &dumps {
            for marker in ["sess_r", "request=r"] {
                if let Some(at) = text.find(marker)
                    && id.is_empty()
                {
                    let digits = &text[at + marker.len()..];
                    let end = digits.find(|c: char| !c.is_ascii_digit()).unwrap_or(digits.len());
                    id = format!("r{}", &digits[..end]);
                }
            }
        }
        for text in dumps {
            self.lines.push(normalize(text, &id));
        }
        self.records.clear();
    }

    fn record(&self, direction: &str) -> Value {
        Value::object().with("case", self.name.as_str()).with("dir", direction)
    }

    fn receive(&mut self) -> u8 {
        let stream = self.stream.as_mut().expect("open session");
        stream.set_read_timeout(Some(Duration::from_secs(5))).expect("timeout");
        let mut head = [0u8; 2];
        if let Err(e) = stream.read_exact(&mut head) {
            self.fail(&format!("timed out waiting for a frame ({e})"));
        }
        assert!(head[0] & 128 != 0 && head[1] & 128 == 0);
        let mut size = usize::from(head[1] & 127);
        if size >= 126 {
            let mut extended = [0u8; 8];
            let count = if size == 126 { 2 } else { 8 };
            stream.read_exact(&mut extended[..count]).expect("frame size");
            size = extended[..count].iter().fold(0, |size, &byte| size * 256 + usize::from(byte));
        }
        assert!(size < 4 << 20);
        let mut payload = vec![0u8; size];
        stream.read_exact(&mut payload).expect("frame payload");
        let opcode = head[0] & 15;
        let record = match opcode {
            1 => self.record("out").with("text", short(&String::from_utf8_lossy(&payload))),
            2 => self.record("out").with("binary", hex(&payload)),
            8 => self.record("close").with(
                "code",
                if payload.len() >= 2 {
                    f64::from(u16::from_be_bytes([payload[0], payload[1]]))
                } else {
                    1005.0
                },
            ),
            _ => self.fail(&format!("unexpected opcode {opcode}")),
        };
        self.records.push(record);
        self.last_opcode = opcode;
        self.last_payload = payload;
        opcode
    }

    fn fail(&self, message: &str) -> ! {
        let records: Vec<String> = self
            .records
            .iter()
            .map(|record| format!("  {}", record.dump().unwrap_or_default()))
            .collect();
        panic!("golden case {}: {message}\n{}", self.name, records.join("\n"));
    }
}

/// The session's request ID varies with the order of connections.
fn normalize(mut text: String, id: &str) -> String {
    if id.is_empty() {
        return text;
    }
    for prefix in ["sess_", "event_", "item_", "request="] {
        let needle = format!("{prefix}{id}");
        let mut from = 0;
        while let Some(found) = text[from..].find(&needle) {
            let at = from + found;
            let end = at + needle.len();
            from = at + 1;
            if text.as_bytes().get(end).is_some_and(u8::is_ascii_digit) {
                continue;
            }
            text.replace_range(at + prefix.len()..end, "<id>");
        }
    }
    text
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

fn append(bytes: usize, value: u8) -> String {
    format!(
        r#"{{"type":"input_audio_buffer.append","audio":"{}"}}"#,
        encode_audio_base64(&vec![value; bytes])
    )
}

fn update(session: &str) -> String {
    format!(r#"{{"type":"session.update","session":{session}}}"#)
}

fn input(inner: &str) -> String {
    update(&format!(r#"{{"audio":{{"input":{inner}}}}}"#))
}

fn text(value: &str) -> String {
    Value::object().with("type", "input.text").with("text", value).dump().expect("text")
}

const COMMIT: &str = r#"{"type":"input_audio_buffer.commit"}"#;
const CLEAR: &str = r#"{"type":"input_audio_buffer.clear"}"#;
const DONE: &str = r#"{"type":"input.done"}"#;
/// A turn: committed, created, two deltas and completed.
const TURN: usize = 5;
/// audio.start, two binary chunks and audio.done.
const STREAMED: usize = 4;

#[test]
fn golden_sequences() {
    let started = Instant::now();
    let asr = Arc::new(
        AsrService::new(fake_asr::model(scripted_transcribe), AsrServiceOptions::default())
            .expect("ASR service"),
    );
    let live_asr = Arc::new(AsrService::new(
        fake_asr::with_live(
            scripted_transcribe,
            |options: LiveTranscriptionOptions<'_>| -> Result<Box<dyn LiveTranscription>, String> {
                call(call_record("live.open").with("rate", f64::from(options.rate)));
                match next("live.open").as_str() {
                    "fail" => Err("scripted open failure".into()),
                    "throw" => panic!("scripted open throw"),
                    _ => Ok(Box::new(ScriptedLive::default())),
                }
            },
        ),
        AsrServiceOptions::default(),
    ).expect("ASR service"));
    let tts = TtsService::new(scripted_synthesizer(), TtsServiceOptions::default());
    let tts = Arc::new(tts.expect("service"));
    let server = HttpServer::new(
        "127.0.0.1",
        0,
        None,
        HttpServices { tts: Some(tts), asr: Some(asr), ..HttpServices::default() },
        HttpServerOptions::default(),
    )
    .expect("server");
    let live_server = HttpServer::new(
        "127.0.0.1",
        0,
        None,
        HttpServices { asr: Some(live_asr), ..HttpServices::default() },
        HttpServerOptions::default(),
    )
    .expect("live server");
    server.start().expect("start");
    live_server.start().expect("start live");
    let (port, live_port) = (server.port(), live_server.port());
    let mut lines = Vec::new();
    logging::intercept_all(
        |line| {
            if line.contains("] [asr] ") || line.contains("] [tts] ") {
                let line = line.find("request=").map_or(line, |at| &line[at..]);
                logs().push(line.into());
            }
        },
        || {
            std::thread::scope(|scope| {
                scope.spawn(|| server.run(false));
                scope.spawn(|| live_server.run(false));
                // A failed case still stops the servers, so the scope ends.
                let cases = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    run_cases(&mut lines, port, live_port)
                }));
                server.stop();
                live_server.stop();
                if let Err(failure) = cases {
                    std::panic::resume_unwind(failure);
                }
            });
        },
    );
    compare(&lines);
    eprintln!("golden sequences: {} records in {} ms", lines.len(), started.elapsed().as_millis());
}

fn compare(lines: &[String]) {
    if std::env::var("GUFO_AUDIO_WEBSOCKET_GOLDEN_WRITE").is_ok_and(|write| write == "1") {
        let mut text = String::new();
        for line in lines {
            text.push_str(line);
            text.push('\n');
        }
        std::fs::write(GOLDEN, text).expect("write golden");
        eprintln!("wrote {} golden records to {GOLDEN}", lines.len());
        return;
    }
    let file = std::fs::read_to_string(GOLDEN).expect("missing golden file");
    let mut expected: Vec<&str> = file.split('\n').collect();
    // Only lines ended by a newline count, as Gufo reads them.
    expected.pop();
    for i in 0..expected.len().max(lines.len()) {
        let want = expected.get(i).copied();
        let got = lines.get(i).map(String::as_str);
        if want.is_some() && want == got {
            continue;
        }
        panic!(
            "{GOLDEN}:{} differs from the server\n  expected: {}\n  actual:   {}\n\
             Regenerate with GUFO_AUDIO_WEBSOCKET_GOLDEN_WRITE=1 only for an intended change, \
             and list each difference.",
            i + 1,
            want.unwrap_or("<end>"),
            got.unwrap_or("<end>")
        );
    }
}

/// Requests Gufo's earlier tests in its test binary took: its request IDs
/// count process-wide, and the one shortened frame that carries an ID
/// (`asr.update`'s `session.updated` of `sess_r55`) hashes it.
const GUFO_EARLIER_REQUESTS: usize = 52;

/// Spends `count` request IDs of the server at `port`.
fn spend_request_ids(port: u16, count: usize) {
    for _ in 0..count {
        let mut stream = TcpStream::connect(("127.0.0.1", port)).expect("connect");
        stream
            .write_all(b"GET /v1/models HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
            .expect("send");
        let mut response = Vec::new();
        stream.read_to_end(&mut response).expect("response");
        assert!(response.starts_with(b"HTTP/1.1 200"), "{}", String::from_utf8_lossy(&response));
    }
}

fn asr_session<'a>(lines: &'a mut Vec<String>, name: &str, port: u16) -> Recorder<'a> {
    let mut session = Recorder::new(lines, name, port, "/v1/realtime?intent=transcription");
    session.read(1); // session.created
    session
}

fn tts_session<'a>(lines: &'a mut Vec<String>, name: &str, port: u16) -> Recorder<'a> {
    Recorder::new(lines, name, port, "/v1/audio/speech/stream")
}

fn run_cases(lines: &mut Vec<String>, port: u16, live_port: u16) {
    spend_request_ids(port, GUFO_EARLIER_REQUESTS);
    {
        let mut s = asr_session(lines, "asr.buffered", port);
        s.send(&append(4800, 0));
        s.exchange(COMMIT, TURN);
        s.send(&append(4800, 0));
        s.exchange(COMMIT, TURN); // previous_item_id chains the items
        s.send(&append(4800, 0));
        s.exchange(CLEAR, 1);
        s.exchange(COMMIT, 1); // nothing buffered
        s.send(&append(4798, 0));
        s.exchange(COMMIT, 1); // under 100 ms
        s.exchange(CLEAR, 1);
        s.exchange(&append(4801, 0), 1); // odd byte count
        s.exchange(r#"{"type":"input_audio_buffer.append","audio":"@@@@"}"#, 1);
        s.exchange(r#"{"type":"input_audio_buffer.append","audio":5}"#, 1);
        s.exchange(r#"{"type":"input_audio_buffer.append"}"#, 1);
        s.exchange(r#"{"type":"input_audio_buffer.append","audio":""}"#, 0);
        // The 120-second budget: 2,880,000 bytes twice fill it.
        s.send(&append(2_880_000, 0));
        s.exchange(&append(2_880_002, 0), 1);
        s.exchange(CLEAR, 1);
        s.close();
    }
    {
        let mut s = asr_session(lines, "asr.runner", port);
        queue("asr", &["fail"]);
        s.send(&append(4800, 0));
        s.exchange(COMMIT, 3); // committed, created, failed
        queue("asr", &["throw"]);
        s.send(&append(4800, 0));
        s.exchange(COMMIT, 3); // committed, created, error
        s.send(&append(9600, 0));
        s.exchange(COMMIT, TURN); // the next item
        s.close();
    }
    {
        let mut s = asr_session(lines, "asr.update", port);
        s.exchange(
            &update(
                r#"{"type":"transcription","include":[],"audio":{"input":{"format":{"type":"audio/pcm","rate":24000},"transcription":{"model":"qwen3-asr","language":"en","prompt":"Names: Gufo."},"turn_detection":{"type":"server_vad","threshold":0.25,"prefix_padding_ms":200,"silence_duration_ms":400,"create_response":false,"interrupt_response":false,"idle_timeout_ms":null},"noise_reduction":null}}}"#,
            ),
            1,
        );
        for message in [
            r#"{"type":"session.update"}"#.to_string(),
            r#"{"type":"session.update","session":{},"extra":1}"#.to_string(),
            update("[]"),
            update(r#"{"tools":[]}"#),
            update(r#"{"type":"realtime"}"#),
            update(r#"{"type":5}"#),
            update(r#"{"include":["item.input_audio_transcription.logprobs"]}"#),
            update(r#"{"include":"none"}"#),
            update(r#"{"audio":[]}"#),
            update(r#"{"audio":{"output":{}}}"#),
            input(r#"{"speed":1}"#),
            input(r#"{"format":{"type":"audio/pcmu"}}"#),
            input(r#"{"format":{"rate":24000}}"#),
            input(r#"{"format":{"type":"audio/pcm","rate":16000}}"#),
            input(r#"{"format":{"type":"audio/pcm","rate":"24000"}}"#),
            input(r#"{"format":{"type":"audio/pcm","channels":1}}"#),
            input(r#"{"noise_reduction":{"type":"near_field"}}"#),
            input(r#"{"turn_detection":"server_vad"}"#),
            input(r#"{"turn_detection":{"type":"semantic_vad"}}"#),
            input(r#"{"turn_detection":{"threshold":0.5}}"#),
            input(r#"{"turn_detection":{"type":"server_vad","eagerness":"auto"}}"#),
            input(r#"{"turn_detection":{"type":"server_vad","threshold":2}}"#),
            input(r#"{"turn_detection":{"type":"server_vad","prefix_padding_ms":1.5}}"#),
            input(r#"{"turn_detection":{"type":"server_vad","silence_duration_ms":10001}}"#),
            input(r#"{"turn_detection":{"type":"server_vad","create_response":"yes"}}"#),
            input(r#"{"turn_detection":{"type":"server_vad","idle_timeout_ms":100}}"#),
            input(r#"{"transcription":[]}"#),
            input(r#"{"transcription":{"temperature":0}}"#),
            input(r#"{"transcription":{"language":5}}"#),
            input(r#"{"transcription":{"model":"whisper-1"}}"#),
            input(&format!(r#"{{"transcription":{{"prompt":"{}"}}}}"#, "p".repeat(16385))),
            input(&format!(r#"{{"transcription":{{"language":"{}"}}}}"#, "l".repeat(65))),
        ] {
            s.exchange(&message, 1);
        }
        // Limits that fit; an empty language clears it; null turns VAD off.
        s.exchange(
            &input(&format!(
                r#"{{"transcription":{{"prompt":"{}","language":"{}"}}}}"#,
                "p".repeat(16384),
                "l".repeat(64)
            )),
            1,
        );
        s.exchange(
            &input(r#"{"transcription":{"prompt":"","language":""},"turn_detection":null}"#),
            1,
        );
        s.exchange(&update("{}"), 1);
        s.send(&append(4800, 0));
        s.exchange(&update("{}"), 1); // audio is pending
        s.exchange(CLEAR, 1);
        s.exchange(
            r#"{"type":"session.update","event_id":"evt_update","session":{"type":"x"}}"#,
            1,
        );
        s.close();
    }
    {
        let mut s = asr_session(lines, "asr.frames", port);
        for message in [
            "{",
            r#"{"type":"input_audio_buffer.clear""#,
            "[]",
            r#""text""#,
            "{}",
            r#"{"type":5}"#,
            r#"{"type":"response.create"}"#,
            r#"{"type":"input_audio_buffer.clear","extra":true}"#,
            r#"{"type":"input_audio_buffer.clear","type":"input_audio_buffer.commit"}"#,
            r#"{"type":"input_audio_buffer.commit","event_id":"evt_7"}"#,
            r#"{"type":"input_audio_buffer.clear","event_id":5}"#,
            r#"{"type":"input_audio_buffer.clear","event_id":"evt_8"}"#,
            r#"{"type":"input_audio_buffer.commit","event_id":"evt_9","x":1}"#,
        ] {
            s.exchange(message, 1);
        }
        s.close();
    }
    {
        let mut s = asr_session(lines, "asr.live", live_port);
        s.exchange(&append(4800, 1), 1); // delta
        s.exchange(&append(4800, 1), 1);
        s.exchange(COMMIT, 4); // committed, created, delta, completed
        s.exchange(&append(4800, 1), 1);
        s.exchange(CLEAR, 1);
        s.exchange(COMMIT, 1); // the live audio is gone
        s.exchange(&append(4800, 1), 1);
        s.exchange(&update("{}"), 1); // live audio is pending
        s.exchange(CLEAR, 1);
        // A language other than English, or a prompt, keeps the audio
        // buffered.
        s.exchange(&input(r#"{"transcription":{"language":"fr"}}"#), 1);
        s.send(&append(4800, 1));
        s.exchange(COMMIT, TURN);
        s.exchange(&input(r#"{"transcription":{"language":"English","prompt":"Names."}}"#), 1);
        s.send(&append(4800, 1));
        s.exchange(COMMIT, TURN);
        s.exchange(&input(r#"{"transcription":{"language":"EN","prompt":""}}"#), 1);
        s.exchange(&append(4800, 1), 1);
        s.exchange(COMMIT, 4);
        s.close();
    }
    {
        let mut s = asr_session(lines, "asr.live_failures", live_port);
        queue("live.open", &["fail"]);
        s.exchange(&append(4800, 1), 1); // error
        queue("live.open", &["throw"]);
        s.exchange(&append(4800, 1), 1);
        queue("live.push", &["fail"]);
        s.exchange(&append(4800, 1), 1);
        // A push that panics keeps the stream and its bytes.
        queue("live.push", &["throw"]);
        s.exchange(&append(4800, 1), 1);
        s.exchange(COMMIT, 4); // committed, created, delta, completed
        s.exchange(&append(4800, 1), 1);
        queue("live.finish", &["fail"]);
        s.exchange(COMMIT, 3); // committed, created, failed
        s.exchange(&append(4800, 1), 1);
        queue("live.finish", &["throw"]);
        s.exchange(COMMIT, 3); // committed, created, error
        s.exchange(&append(4800, 1), 1);
        s.exchange(COMMIT, 4);
        s.close();
    }
    let vad = input(r#"{"turn_detection":{"type":"server_vad","silence_duration_ms":200}}"#);
    let utterance = [pcm(0.3, false), pcm(0.6, true), pcm(0.4, false)].concat();
    {
        let mut s = asr_session(lines, "asr.vad", port);
        s.exchange(&vad, 1);
        // Start, stop and the commit after its trailing silence.
        s.speak(&utterance);
        s.until("conversation.item.input_audio_transcription.completed");
        // A 140 ms burst is noise: cleared, not committed.
        s.speak(&[pcm(0.14, true), pcm(0.5, false)].concat());
        s.until("input_audio_buffer.cleared");
        // Clear while speaking drops the turn and restarts detection.
        s.speak(&[pcm(0.3, false), pcm(0.4, true)].concat());
        s.until("input_audio_buffer.speech_started");
        s.exchange(CLEAR, 1);
        s.speak(&pcm(0.5, false));
        // A commit while speaking takes the audio so far; the stop that
        // follows leaves under 100 ms behind.
        s.exchange(
            &input(r#"{"turn_detection":{"type":"server_vad","silence_duration_ms":0}}"#),
            1,
        );
        s.speak(&[pcm(0.3, false), pcm(0.6, true)].concat());
        s.until("input_audio_buffer.speech_started");
        s.exchange(COMMIT, TURN);
        s.speak(&pcm(0.4, false));
        s.until("input_audio_buffer.speech_stopped");
        // The audio after that stop stays buffered and blocks session.update.
        let reset = input(
            r#"{"turn_detection":{"type":"server_vad","silence_duration_ms":200,"prefix_padding_ms":0}}"#,
        );
        s.speak(&pcm(0.5, false));
        s.exchange(&reset, 1);
        s.exchange(CLEAR, 1);
        // Another session.update resets detection and its prefix padding.
        s.speak(&pcm(0.5, false));
        s.exchange(&reset, 1);
        s.speak(&utterance);
        s.until("conversation.item.input_audio_transcription.completed");
        s.exchange(&input(r#"{"turn_detection":null}"#), 1);
        s.close();
    }
    {
        let mut s = asr_session(lines, "asr.vad_live", live_port);
        s.exchange(&vad, 1);
        s.speak(&utterance);
        s.until("conversation.item.input_audio_transcription.completed");
        s.close();
    }
    let stream_config = r#"{"type":"session.config","response_format":"pcm","stream_audio":true,"split_granularity":"sentence"}"#;
    {
        let mut s = tts_session(lines, "tts.config", port);
        s.exchange(&text("Hi."), 1); // before session.config
        s.exchange(DONE, 1);
        for message in [
            r#"{"type":"session.config","split_granularity":"word"}"#,
            r#"{"type":"session.config","split_granularity":5}"#,
            r#"{"type":"session.config","stream_audio":"yes"}"#,
            r#"{"type":"session.config","word_timestamps":true}"#,
            r#"{"type":"session.config","word_timestamps":"no"}"#,
            r#"{"type":"session.config","input":"Hi."}"#,
            r#"{"type":"session.config","stream_format":"sse"}"#,
            r#"{"type":"session.config","x_vector_only_mode":"yes"}"#,
            r#"{"type":"session.config","task_type":5}"#,
            r#"{"type":"session.config","task_type":"VoiceDesign"}"#,
            r#"{"type":"session.config","stream_audio":true}"#,
            r#"{"type":"session.config","stream_audio":true,"response_format":"wav"}"#,
            r#"{"type":"session.config","response_format":"mp3"}"#,
            r#"{"type":"session.config","voice":"nobody"}"#,
            r#"{"type":"session.config","model":"other"}"#,
            r#"{"type":"session.config","speed":2}"#,
            r#"{"type":"session.config","ref_text":"Clone ref."}"#,
            r#"{"type":"session.config","x_vector_only_mode":false,"ref_audio":"UklG"}"#,
        ] {
            s.exchange(message, 1);
        }
        // Defaults: the service's model, WAV, one segment, buffered.
        s.exchange(r#"{"type":"session.config","word_timestamps":false}"#, 0);
        s.exchange(&text("Hello there. Bye."), 0);
        s.exchange(DONE, 4); // audio.start, WAV, audio.done, session.done
        // Fields pass through to the speech request, mapped where they
        // differ.
        s.exchange(
            &format!(
                r#"{{"type":"session.config","task_type":"Base","voice":"clone","ref_audio":"{REFERENCE_WAV}","ref_text":"Clone ref.","response_format":"pcm","language":"italian","seed":7,"max_new_tokens":99,"instructions":"Calm."}}"#
            ),
            0,
        );
        s.exchange(&text("Ciao."), 0);
        s.exchange(DONE, 4); // audio.start, PCM, audio.done, session.done
        s.exchange(
            &format!(
                r#"{{"type":"session.config","task_type":"CustomVoice","ref_audio":"{REFERENCE_WAV}","x_vector_only_mode":true,"response_format":"pcm","stream_audio":true,"split_granularity":"none","speed":1}}"#
            ),
            0,
        );
        s.exchange(&text("Embedding only."), 0);
        s.exchange(DONE, STREAMED + 1);
        // Reconfiguring waits for the utterance to finish.
        s.exchange(&text("Partial"), 0);
        s.exchange(stream_config, 1);
        s.exchange(DONE, STREAMED + 1);
        s.close();
    }
    {
        let mut s = tts_session(lines, "tts.text", port);
        s.exchange(stream_config, 0);
        s.exchange(&text("One. Two! Thr"), 2 * STREAMED);
        // The newline ends a whitespace-only segment, which is skipped.
        s.exchange(&text("ee? 3.14 is pi.\nFour"), 2 * STREAMED);
        s.exchange(DONE, STREAMED + 1);
        s.exchange(DONE, 1); // an empty utterance
        s.exchange(&text("  \n\t "), 0);
        s.exchange(&text("Hi.  \n . "), 2 * STREAMED);
        s.exchange(DONE, 1);
        s.exchange(
            r#"{"type":"session.config","response_format":"pcm","split_granularity":"clause"}"#,
            0,
        );
        // Buffered: audio.start, one PCM frame, audio.done.
        s.exchange(&text("First, second; third: fourth"), 9);
        s.exchange(&text("。中文，句子！"), 9);
        s.exchange(&text("देवनागरी। end"), 3);
        s.exchange(DONE, 4);
        s.exchange(r#"{"type":"session.config","response_format":"pcm","stream_audio":true}"#, 0);
        s.exchange(&text("No split. At all! "), 0);
        s.exchange(DONE, STREAMED + 1);
        for message in [
            r#"{"type":"input.text","text":5}"#,
            r#"{"type":"input.text"}"#,
            r#"{"type":"input.text","text":"x","extra":1}"#,
            r#"{"type":"input.done","text":"x"}"#,
            r#"{"type":"session.close","reason":"x"}"#,
            r#"{"type":"bogus"}"#,
            r#"{"type":5}"#,
            "[]",
            "{",
        ] {
            s.exchange(message, 1);
        }
        // The 16 KiB cap counts the whole utterance.
        s.exchange(&text(&"a".repeat(16000)), 0);
        s.exchange(&text(&"b".repeat(385)), 1);
        s.exchange(&text(&"c".repeat(384)), 0);
        s.exchange(&text("d"), 1);
        s.exchange(DONE, STREAMED + 1);
        s.exchange(&text("Again."), 0);
        s.exchange(DONE, STREAMED + 1);
        s.close();
    }
    {
        // 64 speech segments per utterance, then 1011.
        let mut s = tts_session(lines, "tts.segment_limit", port);
        s.exchange(
            r#"{"type":"session.config","response_format":"pcm","split_granularity":"sentence"}"#,
            0,
        );
        s.exchange(&text(&"A. ".repeat(65)), 64 * 3 + 1);
        s.server_close();
    }
    let sentence_pcm =
        r#"{"type":"session.config","response_format":"pcm","split_granularity":"sentence"}"#;
    for (name, config, outcome, count) in [
        // Stream error_code: audio.start, then error.
        ("tts.stream_failure", stream_config, "fail", 2),
        ("tts.stream_failure_after_audio", stream_config, "fail_after_audio", 3),
        ("tts.buffered_failure", sentence_pcm, "fail", 2),
        // A non-200 response.
        (
            "tts.wav_failure",
            r#"{"type":"session.config","split_granularity":"sentence"}"#,
            "fail",
            2,
        ),
    ] {
        let mut s = tts_session(lines, name, port);
        s.exchange(config, 0);
        queue("tts", &[outcome]);
        s.exchange(&text("Hello. "), count);
        s.server_close();
    }
    {
        // A runner that panics reports the error and keeps the session.
        let mut s = tts_session(lines, "tts.throw", port);
        s.exchange(stream_config, 0);
        queue("tts", &["throw"]);
        s.exchange(&text("Hello. "), 2); // audio.start, error
        s.exchange(&text("Next. "), STREAMED);
        s.exchange(DONE, 1);
        queue("tts", &["throw"]);
        s.exchange(r#"{"type":"session.config","response_format":"wav"}"#, 0);
        s.exchange(&text("Whole."), 0);
        s.exchange(DONE, 2); // audio.start, error; the utterance stays open
        s.exchange(DONE, 1);
        s.close();
    }
    {
        let mut s = tts_session(lines, "tts.session_close", port);
        s.exchange(stream_config, 0);
        s.exchange(&text("Open"), 0);
        s.send(r#"{"type":"session.close"}"#);
        s.server_close();
    }
}
