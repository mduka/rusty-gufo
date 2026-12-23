//! Port of Gufo #1869's, #1870's, #2123's, #2124's and #2147's
//! `tests/serving/api/audio_asr_result_test.cpp`: the timed,
//! speaker-attributed results of `verbose_json`, SSE and the command line's
//! report (`audio_asr_result`), the models' declared budgets, limits and
//! input rates, the refusal of an unrecognized model, request fields a model
//! rejects, timestamp granularities, `diarized_json` and the streamed result
//! events. Two cases
//! have no Rust form: a timestamp source outside the enumeration (Rust enums
//! hold only their values) and a malformed UTF-8 byte in the raw model text
//! (Rust strings are UTF-8).

mod fake_asr;

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use gufo_core::json::{self, Value};
use gufo_ext_asr::{
    AsrInfo, AsrModel, TextSink, TranscriptionDeviceProof, TranscriptionError,
    TranscriptionInferenceProvenance, TranscriptionRequest, TranscriptionResult,
    TranscriptionSegment, TranscriptionTimestampSource as Source, TranscriptionWord,
};
use gufo_serve::asr_service::{AsrService, AsrServiceOptions, unrecognized_model};
use gufo_serve::audio_asr_api::handle_audio_asr_api_request;
use gufo_serve::audio_asr_result::{TranscriptionFields, append_transcription_timestamps};
use gufo_serve::http::{HttpRequest, HttpResponse};

fn segment(start: f64, end: f64, text: &str, speaker: &str) -> TranscriptionSegment {
    TranscriptionSegment { start, end, text: text.into(), speaker: Some(speaker.into()) }
}

fn word(start: f64, end: f64, text: &str, speaker: &str) -> TranscriptionWord {
    TranscriptionWord { start, end, text: text.into(), speaker: Some(speaker.into()) }
}

fn timed_result() -> TranscriptionResult {
    TranscriptionResult {
        sample_rate: 16000,
        audio_samples: 32000,
        segments: vec![
            segment(0.0, 1.5, "Hello", "speaker-0"),
            segment(0.5, 2.0, "Yes", "speaker-1"),
        ],
        words: vec![word(0.1, 0.6, "Hello", "speaker-0"), word(0.5, 0.9, "Yes", "speaker-1")],
        segment_timestamp_source: Some(Source::Native),
        word_timestamp_source: Some(Source::ForcedAlignment),
        generated_token_count: Some(37),
        ..TranscriptionResult::default()
    }
}

fn append(result: &TranscriptionResult, body: &mut Value) {
    append_transcription_timestamps(result, body, TranscriptionFields::default())
        .expect("appended");
}

fn dump(value: &Value) -> String {
    value.dump().expect("dump")
}

#[test]
fn timed_results() {
    let result = timed_result();
    let mut body = Value::object().with("text", "Hello Yes");
    append(&result, &mut body);
    assert_eq!(body.member_double("duration", 0.0), 2.0);
    assert_eq!(body.member_size("generated_tokens", 0), 37);
    assert_eq!(body.member_str("text", ""), "Hello Yes");
    assert_eq!(body.member_str("segment_timestamp_source", ""), "native");
    assert_eq!(body.member_str("word_timestamp_source", ""), "forced_alignment");
    let segments = body.find("segments").expect("segments").items();
    assert_eq!(segments.len(), 2);
    // Segment IDs are positions, first in each row; words have none.
    assert_eq!(segments[0].members()[0].0, "id");
    assert_eq!(segments[0].member_size("id", 99), 0);
    assert_eq!(segments[1].member_size("id", 0), 1);
    assert_eq!(segments[0].member_double("end", 0.0), 1.5);
    assert_eq!(segments[1].member_double("start", 0.0), 0.5);
    assert_eq!(segments[1].member_str("speaker", ""), "speaker-1");
    let words = body.find("words").expect("words").items();
    assert_eq!(words[0].member_str("word", ""), "Hello");
    assert!(!words[0].contains("text"));
    assert!(!words[0].contains("id"));
    assert!(!dump(&body).is_empty());
}

#[test]
fn text_only_and_optional_speakers() {
    let legacy = TranscriptionResult::default();
    let mut body = Value::object();
    append(&legacy, &mut body);
    assert!(body.find("segments").expect("segments").is_empty());
    assert!(!body.contains("words"));
    assert!(!body.contains("segment_timestamp_source"));
    assert!(!body.contains("inference_provenance"));
    assert!(!body.contains("generated_tokens"));
    assert!(!body.contains("raw_model_text"));
    let mut timed = timed_result();
    timed.segments[0].speaker = None;
    timed.word_timestamp_source = Some(Source::ChunkBounds);
    append(&timed, &mut body);
    assert!(!body.find("segments").expect("segments").items()[0].contains("speaker"));
    assert_eq!(body.member_str("word_timestamp_source", ""), "chunk_bounds");
}

#[test]
fn raw_model_text() {
    let mut result = timed_result();
    result.segments.push(segment(1.0, 1.0, "point", "speaker-0"));
    result.words.push(word(1.0, 1.0, "point", "speaker-0"));
    let mut expected = Value::object().with("text", "Hello Yes");
    append(&result, &mut expected);
    assert!(!expected.contains("raw_model_text"));
    let raw = "<spk0>Héllo \"quoted\"\n<spk1>Yes<end>";
    result.decoded = raw.into();
    // Decoder output stays internal unless the model opts in, as Qwen3-ASR's
    // "language English<asr_text>" prefix does.
    let mut internal = Value::object().with("text", "Hello Yes");
    append(&result, &mut internal);
    assert_eq!(dump(&internal), dump(&expected));
    result.report_raw_model_text = true;
    let mut actual = Value::object().with("text", "Hello Yes");
    append(&result, &mut actual);
    assert_eq!(actual.member_str("raw_model_text", ""), raw);
    // Raw decoder text must not rewrite plain text, overlaps, point events,
    // speaker identities or any other structured result field.
    assert_eq!(actual.len(), expected.len() + 1);
    for (key, value) in expected.members() {
        let emitted = actual.find(key).expect("emitted");
        assert_eq!(dump(emitted), dump(value), "{key}");
    }
    let segments = actual.find("segments").expect("segments").items();
    assert_eq!(segments.len(), 3);
    assert_eq!(segments[2].member_double("start", 0.0), 1.0);
    assert_eq!(segments[2].member_double("end", 0.0), 1.0);
}

/// One bad row keeps the text and every other field but drops every time.
fn expect_times_dropped(result: &TranscriptionResult, reason: &str) {
    let mut body = Value::object().with("text", "kept");
    append(result, &mut body);
    assert_eq!(body.member_str("text", ""), "kept");
    assert_eq!(body.member_double("duration", 0.0), 2.0);
    assert_eq!(body.member_size("generated_tokens", 0), 37);
    let segments = body.find("segments").expect("segments");
    assert!(segments.is_array() && segments.is_empty());
    assert!(!body.contains("words"));
    assert!(!body.contains("segment_timestamp_source"));
    assert!(!body.contains("word_timestamp_source"));
    assert!(body.find("incomplete").expect("incomplete").as_bool(false));
    let failure = body.member_str("timestamp_failure_reason", "");
    assert!(failure.starts_with("timestamps dropped: "), "{failure}");
    assert!(failure.contains(reason), "{failure} lacks {reason}");
}

#[test]
fn invalid_provider_results() {
    let mut result = timed_result();
    result.segments[0].start = -1.5;
    expect_times_dropped(&result, "segment 0 starts at -1.5 s, before the audio");
    let mut result = timed_result();
    result.words[0].end = f64::INFINITY;
    expect_times_dropped(&result, "word 0 has a non-finite bound");
    let mut result = timed_result();
    result.segments[1].start = f64::NAN;
    expect_times_dropped(&result, "segment 1 has a non-finite bound");
    let mut result = timed_result();
    result.words[1].end = 3.25;
    expect_times_dropped(&result, "word 1 ends at 3.25 s, after the 2 s of audio");
    let mut result = timed_result();
    result.words[0].start = 1.0;
    expect_times_dropped(&result, "word 0 ends before it starts");
    let mut result = timed_result();
    result.segment_timestamp_source = None;
    expect_times_dropped(&result, "segments have no timestamp source");
    let mut result = timed_result();
    result.word_timestamp_source = None;
    expect_times_dropped(&result, "words have no timestamp source");
    let mut result = timed_result();
    result.words[0].speaker = Some(String::new());
    expect_times_dropped(&result, "word 0 has an empty speaker");
    // The model's own reason follows the host's.
    let mut result = timed_result();
    result.words[0].start = 1.0;
    result.timestamp_failure_reason = Some("aligner stopped early".into());
    expect_times_dropped(&result, "word 0 ends before it starts; aligner stopped early");
    // Only a result without a sample rate still fails, leaving the body as is.
    let mut result = timed_result();
    result.sample_rate = 0;
    let mut body = Value::object().with("text", "unchanged");
    let error = append_transcription_timestamps(&result, &mut body, TranscriptionFields::default())
        .expect_err("no sample rate");
    assert!(!error.is_empty());
    assert_eq!(dump(&body), "{\"text\":\"unchanged\"}");
}

#[test]
fn rounding_clamped() {
    // Up to a second outside the 2 s of audio is rounding: clamped, not
    // dropped.
    let mut result = timed_result();
    result.segments[1].end = 2.75;
    result.words[0].start = -0.25;
    result.words.push(word(2.5, 3.0, "tail", "speaker-1"));
    let mut body = Value::object();
    append(&result, &mut body);
    assert!(!body.contains("incomplete"));
    assert!(!body.contains("timestamp_failure_reason"));
    let segments = body.find("segments").expect("segments").items();
    assert_eq!(segments[1].member_double("end", 0.0), 2.0);
    let words = body.find("words").expect("words").items();
    assert_eq!(words[0].member_double("start", 1.0), 0.0);
    assert_eq!(words[2].member_double("start", 0.0), 2.0);
    assert_eq!(words[2].member_double("end", 0.0), 2.0);
}

#[test]
fn incomplete_alignment() {
    let mut result = timed_result();
    result.unaligned_words = 2;
    result.alignment_status = Some("partial".into());
    result.timestamp_failure_reason = Some("two words could not be aligned".into());
    let mut body = Value::object();
    append(&result, &mut body);
    assert!(body.find("incomplete").expect("incomplete").as_bool(false));
    assert_eq!(body.member_size("unaligned_words", 0), 2);
    assert_eq!(body.member_str("alignment_status", ""), "partial");
    assert_eq!(body.member_str("timestamp_failure_reason", ""), "two words could not be aligned");
    let mut empty = Value::object();
    append(&TranscriptionResult::default(), &mut empty);
    assert!(!empty.contains("incomplete"));
    let mut result = timed_result();
    result.incomplete = true;
    let mut body = Value::object();
    append(&result, &mut body);
    assert!(body.find("incomplete").expect("incomplete").as_bool(false));
}

/// A model with the declared budgets and limits of `limits`, which records
/// the budget of every request.
struct Declared {
    info: AsrInfo,
    default_tokens: usize,
    maximum_tokens: usize,
    maximum_seconds: u64,
    backend: &'static str,
    received: Arc<Mutex<usize>>,
}

impl Declared {
    fn new(default_tokens: usize, maximum_tokens: usize) -> Self {
        Self {
            info: fake_asr::qwen(),
            default_tokens,
            maximum_tokens,
            maximum_seconds: 1800,
            backend: "native-hip",
            received: Arc::default(),
        }
    }
}

impl AsrModel for Declared {
    fn info(&self) -> &AsrInfo {
        &self.info
    }

    fn transcribe(
        &self,
        request: &TranscriptionRequest,
        _: Option<TextSink<'_>>,
        _: &dyn Fn() -> bool,
    ) -> Result<TranscriptionResult, TranscriptionError> {
        *self.received.lock().expect("received") = request.max_new_tokens;
        Ok(TranscriptionResult { text: "budget".into(), ..TranscriptionResult::default() })
    }

    fn default_new_tokens(&self) -> usize {
        self.default_tokens
    }

    fn maximum_new_tokens(&self) -> usize {
        self.maximum_tokens
    }

    fn maximum_audio_seconds(&self) -> u64 {
        self.maximum_seconds
    }

    fn backend_name(&self) -> String {
        self.backend.into()
    }
}

#[test]
fn provider_capabilities() {
    let legacy = fake_asr::model(|_, _, _| Ok(TranscriptionResult::default()));
    assert_eq!(legacy.default_new_tokens(), 256);
    assert_eq!(legacy.maximum_new_tokens(), 512);
    assert_eq!(legacy.maximum_audio_seconds(), 1800);
    assert_eq!(legacy.backend_name(), "native-hip");
    let long_recording = Declared {
        maximum_seconds: 3600,
        backend: "nemo-sdk-vulkan",
        ..Declared::new(32768, 65536)
    };
    let provider: &dyn AsrModel = &long_recording;
    assert_eq!(provider.default_new_tokens(), 32768);
    assert_eq!(provider.maximum_new_tokens(), 65536);
    assert_eq!(provider.maximum_audio_seconds(), 3600);
    assert_eq!(provider.backend_name(), "nemo-sdk-vulkan");
}

#[test]
fn execution_provenance() {
    let mut result = timed_result();
    result.inference_provenance = Some(TranscriptionInferenceProvenance {
        source: "mock-scheduled-ops-v1".into(),
        audio_encoder: TranscriptionDeviceProof {
            backend: "vulkan".into(),
            device_type: "gpu".into(),
            device_name: "mock GPU".into(),
            execution_verified: true,
            cpu_fallback: false,
        },
        text_decoder: TranscriptionDeviceProof::default(),
    });
    let mut body = Value::object();
    append(&result, &mut body);
    let provenance = body.find("inference_provenance").expect("provenance");
    assert_eq!(provenance.member_str("source", ""), "mock-scheduled-ops-v1");
    let encoder = provenance.find("audio_encoder").expect("encoder");
    assert!(encoder.find("execution_verified").expect("verified").as_bool(false));
    assert!(!encoder.find("cpu_fallback").expect("fallback").as_bool(true));
    let decoder = provenance.find("text_decoder").expect("decoder");
    assert!(!decoder.find("execution_verified").expect("verified").as_bool(true));
    assert!(decoder.find("cpu_fallback").expect("fallback").as_bool(false));
}

/// Two seconds of 16 kHz mono PCM16 silence.
fn silent_wav() -> Vec<u8> {
    let mut wav = b"RIFF".to_vec();
    wav.extend((36u32 + 64000).to_le_bytes());
    wav.extend(b"WAVEfmt ");
    wav.extend(16u32.to_le_bytes());
    wav.extend(1u16.to_le_bytes());
    wav.extend(1u16.to_le_bytes());
    wav.extend(16000u32.to_le_bytes());
    wav.extend(32000u32.to_le_bytes());
    wav.extend(2u16.to_le_bytes());
    wav.extend(16u16.to_le_bytes());
    wav.extend(b"data");
    wav.extend(64000u32.to_le_bytes());
    wav.resize(wav.len() + 64000, 0);
    wav
}

fn post_transcription(service: &Arc<AsrService>, fields: &[(&str, &str)]) -> HttpResponse {
    let mut body = Vec::new();
    for (name, value) in fields {
        body.extend(
            format!(
                "--asr-result-test\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n\
                 {value}\r\n"
            )
            .as_bytes(),
        );
    }
    body.extend(
        b"--asr-result-test\r\nContent-Disposition: form-data; name=\"file\"; \
          filename=\"audio.wav\"\r\nContent-Type: audio/wav\r\n\r\n",
    );
    body.extend(silent_wav());
    body.extend(b"\r\n--asr-result-test--\r\n");
    handle_audio_asr_api_request(
        &HttpRequest {
            method: "POST".into(),
            path: "/v1/audio/transcriptions".into(),
            body,
            headers: vec![(
                "Content-Type".into(),
                "multipart/form-data; boundary=asr-result-test".into(),
            )],
            ..HttpRequest::default()
        },
        service,
    )
    .expect("handler")
}

#[test]
fn provider_token_budget() {
    let service = |default_tokens, maximum_tokens| {
        let model = Declared::new(default_tokens, maximum_tokens);
        let received = model.received.clone();
        AsrService::new(Box::new(model), AsrServiceOptions::default())
            .map(|service| (Arc::new(service), received))
    };
    let received = |budget: &Arc<Mutex<usize>>| *budget.lock().expect("received");
    // A directory no model claims is refused for the requested ID (Gufo
    // #2123), which serve checks before it loads a model.
    assert!(unrecognized_model("asr-budget-test").contains("asr-budget-test"));
    assert_eq!(unrecognized_model(""), "no ASR provider recognized the model for qwen3-asr-1.7b");
    // A request without max_tokens gets the model's default, not 256.
    let (long_recording, budget) = service(20000, 65536).expect("loads");
    assert_eq!(long_recording.default_new_tokens(), 20000);
    let hot = post_transcription(&long_recording, &[("temperature", "1")]);
    let hot_body = String::from_utf8_lossy(&hot.body);
    assert!(hot.status == 400 && hot_body.contains("invalid_temperature"), "{hot_body}");
    assert!(!hot_body.contains("Qwen3-ASR"), "{hot_body}");
    assert_eq!(received(&budget), 0);
    assert_eq!(post_transcription(&long_recording, &[]).status, 200);
    assert_eq!(received(&budget), 20000);
    assert_eq!(post_transcription(&long_recording, &[("max_tokens", "65536")]).status, 200);
    assert_eq!(received(&budget), 65536);
    let above = post_transcription(&long_recording, &[("max_tokens", "65537")]);
    assert_eq!(above.status, 400);
    assert!(String::from_utf8_lossy(&above.body).contains("between 1 and 65536"));
    // The defaults keep today's budget.
    let (legacy, budget) = service(256, 512).expect("loads");
    assert_eq!(post_transcription(&legacy, &[]).status, 200);
    assert_eq!(received(&budget), 256);
    assert_eq!(post_transcription(&legacy, &[("max_tokens", "513")]).status, 400);
    // A default the maximum does not cover, or no default, cannot load.
    let small = service(256, 128).err().expect("refused");
    assert!(small.contains("maximum of 128"), "{small}");
    assert!(service(0, 512).is_err());
    let (equal, budget) = service(128, 128).expect("loads");
    assert_eq!(post_transcription(&equal, &[]).status, 200);
    assert_eq!(received(&budget), 128);
    // A model whose longest audio is no time cannot load either.
    let model = Declared { maximum_seconds: 0, ..Declared::new(256, 512) };
    assert!(AsrService::new(Box::new(model), AsrServiceOptions::default()).is_err());
}

/// `TestProviderRequestError` (Gufo #2147): a request field the model
/// rejects is the caller's error, buffered and streamed; any other failure
/// stays the server's.
#[test]
fn provider_request_error() {
    let model = fake_asr::model(|request, _, _| {
        if request.context.is_empty() && request.language.is_none() {
            return Ok(TranscriptionResult { text: "ok".into(), ..TranscriptionResult::default() });
        }
        // The same diagnostic can describe a bad request or a broken model.
        Err(TranscriptionError {
            message: "unsupported token".into(),
            invalid_request: request.context == "reserved" || request.language.is_some(),
            ..TranscriptionError::default()
        })
    });
    let service = Arc::new(AsrService::new(model, AsrServiceOptions::default()).expect("service"));
    let rejected = post_transcription(&service, &[("prompt", "reserved")]);
    assert_eq!(rejected.status, 400);
    let body = json::parse(&rejected.body).expect("JSON");
    let error = body.find("error").expect("error");
    assert_eq!(error.member_str("type", ""), "invalid_request_error");
    assert_eq!(error.member_str("code", ""), "invalid_transcription_request");
    assert_eq!(error.member_str("message", ""), "unsupported token");

    let stream = post_transcription(&service, &[("language", "bad"), ("stream", "true")]);
    assert_eq!(stream.status, 200);
    let log = stream.stream_log.clone().expect("stream log");
    let mut events = String::new();
    (stream.streaming_body.expect("streaming body"))(&mut |bytes: &[u8]| {
        events.push_str(&String::from_utf8_lossy(bytes));
        true
    })
    .expect("stream");
    let log = log.lock().expect("log");
    assert!(log.error_event_sent);
    assert_eq!(log.error_code, "invalid_transcription_request");
    assert!(events.contains(r#""code":"invalid_transcription_request""#), "{events}");
    assert!(!events.contains("transcript.text.done"), "{events}");

    let failed = post_transcription(&service, &[("prompt", "ordinary")]);
    assert_eq!(failed.status, 500);
    let body = json::parse(&failed.body).expect("JSON");
    assert_eq!(body.find("error").expect("error").member_str("code", ""), "transcription_failed");
    assert_eq!(post_transcription(&service, &[]).status, 200);
}

/// A service whose model returns `result` as it is at each call, counting
/// the calls.
fn returning(
    result: &Arc<Mutex<TranscriptionResult>>,
    calls: &Arc<AtomicUsize>,
) -> Arc<AsrService> {
    let (result, calls) = (result.clone(), calls.clone());
    let model = fake_asr::model(move |_, _, _| {
        calls.fetch_add(1, Ordering::SeqCst);
        Ok(result.lock().expect("result").clone())
    });
    Arc::new(AsrService::new(model, AsrServiceOptions::default()).expect("service"))
}

fn post_json(service: &Arc<AsrService>, fields: &[(&str, &str)]) -> Value {
    let response = post_transcription(service, fields);
    assert_eq!(response.status, 200, "{}", String::from_utf8_lossy(&response.body));
    json::parse(&response.body).expect("JSON")
}

/// The error a request gets: status, code and message.
fn refusal(service: &Arc<AsrService>, fields: &[(&str, &str)]) -> (u16, String, String) {
    let response = post_transcription(service, fields);
    let body = json::parse(&response.body).expect("JSON");
    let error = body.find("error").expect("error");
    (response.status, error.member_str("code", ""), error.member_str("message", ""))
}

/// The SSE frames of a streamed request, each as written.
fn stream_frames(service: &Arc<AsrService>, fields: &[(&str, &str)]) -> Vec<String> {
    let response = post_transcription(service, fields);
    assert_eq!(response.status, 200);
    let mut frames = Vec::new();
    (response.streaming_body.expect("streaming body"))(&mut |bytes: &[u8]| {
        frames.push(String::from_utf8_lossy(bytes).into_owned());
        true
    })
    .expect("stream");
    frames
}

/// `TestTimestampGranularities` (Gufo #2124): `verbose_json` reports the
/// rows a request selects, after validating them all.
#[test]
fn timestamp_granularities() {
    let result =
        Arc::new(Mutex::new(TranscriptionResult { text: "Hello Yes".into(), ..timed_result() }));
    let calls = Arc::new(AtomicUsize::new(0));
    let service = returning(&result, &calls);
    let verbose = ("response_format", "verbose_json");
    let word = ("timestamp_granularities[]", "word");
    let segment = ("timestamp_granularities[]", "segment");
    let post = |fields: &[(&str, &str)]| post_json(&service, fields);
    let all = post(&[verbose]);
    assert!(all.contains("segments") && all.contains("words"));
    assert_eq!(dump(&post(&[word, verbose, segment])), dump(&all));
    let words = post(&[verbose, word, word]);
    assert_eq!(words.find("words").expect("words").items().len(), 2);
    assert!(words.contains("word_timestamp_source"));
    assert!(!words.contains("segments") && !words.contains("segment_timestamp_source"));
    let segments = post(&[segment, verbose]);
    assert_eq!(segments.find("segments").expect("segments").items().len(), 2);
    assert!(segments.contains("segment_timestamp_source"));
    assert!(!segments.contains("words") && !segments.contains("word_timestamp_source"));
    assert_eq!(
        refusal(&service, &[word]),
        (
            400,
            "unsupported_option".into(),
            "timestamp_granularities[] requires verbose_json".into()
        )
    );
    assert_eq!(
        refusal(&service, &[("response_format", "diarized_json"), segment]),
        (
            400,
            "unsupported_option".into(),
            "timestamp_granularities[] requires verbose_json".into()
        )
    );
    assert_eq!(
        refusal(&service, &[verbose, word, ("timestamp_granularities[]", "bad")]),
        (
            400,
            "invalid_timestamp_granularity".into(),
            "timestamp_granularities[] must be segment or word".into()
        )
    );
    for (name, value) in [verbose, ("file", "other"), ("unknown", "x")] {
        assert_eq!(
            refusal(&service, &[(name, value), (name, value)]),
            (400, "invalid_multipart".into(), format!("multipart field is duplicated: {name}"))
        );
    }
    assert_eq!(calls.load(Ordering::SeqCst), 4);
    result.lock().expect("result").words[0].end = 10.0;
    let invalid = post(&[verbose, segment]);
    assert!(
        invalid.contains("incomplete") && invalid.find("segments").expect("segments").is_empty()
    );
    *result.lock().expect("result") =
        TranscriptionResult { text: "untimed".into(), ..TranscriptionResult::default() };
    let untimed = post(&[verbose, word]);
    assert!(untimed.member_str("text", "") == "untimed" && !untimed.contains("words"));
}

/// `TestDiarizedJson` (Gufo #2124): speaker-labelled segments from the
/// validated rows, buffered and streamed.
#[test]
fn diarized_json() {
    let result =
        Arc::new(Mutex::new(TranscriptionResult { text: "Hello Yes".into(), ..timed_result() }));
    let service = returning(&result, &Arc::default());
    let format = ("response_format", "diarized_json");
    let post = || post_json(&service, &[format]);
    let edit =
        |change: &dyn Fn(&mut TranscriptionResult)| change(&mut result.lock().expect("result"));
    let body = post();
    assert_eq!(body.member_str("task", ""), "transcribe");
    assert_eq!(body.find("usage").expect("usage").member_size("seconds", 0), 2);
    assert!(!body.contains("words"));
    assert_eq!(body.member_size("speaker_count", 0), 2);
    assert_eq!(body.member_str("diarization_status", ""), "complete");
    let segments = body.find("segments").expect("segments").items();
    assert_eq!(segments.len(), 2);
    assert_ne!(segments[0].member_str("id", ""), segments[1].member_str("id", ""));
    assert_eq!(segments[0].member_str("type", ""), "transcript.text.segment");
    assert!(segments[0].member_double("end", 0.0) > segments[1].member_double("start", 0.0));
    assert_eq!(segments[1].member_str("speaker", ""), "speaker-1");
    let events = stream_frames(&service, &[format, ("stream", "true")]);
    assert_eq!(events.len(), 4);
    for (index, segment) in segments.iter().enumerate() {
        assert_eq!(
            events[index + 1],
            format!("event: transcript.text.segment\ndata: {}\n\n", dump(segment))
        );
    }
    assert!(events[3].starts_with("event: transcript.text.done"));
    let close = post_transcription(&service, &[format, ("stream", "true")]);
    let log = close.stream_log.clone().expect("stream log");
    let mut writes = 0;
    (close.streaming_body.expect("streaming body"))(&mut |_: &[u8]| {
        writes += 1;
        writes < 2
    })
    .expect("stream");
    assert!(writes == 2 && log.lock().expect("log").error_code == "cancelled");

    edit(&|result| result.segments[0].speaker = Some("speaker-1".into()));
    let single = post();
    assert_eq!(single.member_size("speaker_count", 0), 1);
    assert_eq!(single.member_str("diarization_status", ""), "complete");
    edit(&|result| result.segments[0].speaker = None);
    let partial = post();
    assert_eq!(partial.member_str("text", ""), "Hello Yes");
    assert_eq!(partial.member_str("diarization_status", ""), "partial");
    assert_eq!(partial.find("segments").expect("segments").len(), 1);
    edit(&|result| result.segments.iter_mut().for_each(|row| row.text.clear()));
    let words = post();
    let first = &words.find("segments").expect("segments").items()[0];
    assert_eq!(first.member_str("text", ""), "Hello");
    assert_eq!(first.member_double("start", 0.0), 0.1);
    edit(&|result| {
        result.unaligned_words = 1;
        result.alignment_status = Some("partial".into());
    });
    let unaligned = post();
    assert_eq!(unaligned.member_str("diarization_status", ""), "partial");
    assert_eq!(unaligned.member_size("unaligned_words", 0), 1);
    assert_eq!(unaligned.member_str("alignment_status", ""), "partial");
    assert_eq!(unaligned.member_size("speaker_count", 0), 2);
    assert_eq!(unaligned.member_str("text", ""), "Hello Yes");
    edit(&|result| result.words[0].end = 10.0);
    let invalid = post();
    assert!(invalid.contains("speaker_count") && invalid.member_size("speaker_count", 99) == 0);
    assert!(invalid.member_str("text", "") == "Hello Yes" && invalid.contains("incomplete"));
    assert!(invalid.find("segments").expect("segments").is_empty());
    assert_eq!(invalid.member_str("diarization_status", ""), "unavailable");
}

/// A model without times or speakers, as Qwen3-ASR and Nemotron ASR are:
/// granularities select no rows, and `diarized_json` attributes nothing, so
/// a transcript is `unavailable` and silence has no status, buffered and
/// streamed.
#[test]
fn untimed_models_report_no_rows() {
    let result = Arc::new(Mutex::new(TranscriptionResult {
        text: "untimed".into(),
        audio_samples: 32000,
        ..TranscriptionResult::default()
    }));
    let service = returning(&result, &Arc::default());
    let verbose = ("response_format", "verbose_json");
    let diarized = ("response_format", "diarized_json");
    let body = |fields: &[(&str, &str)]| dump(&post_json(&service, fields));
    let usage = r#""segments":[],"usage":{"type":"duration","seconds":2}}"#;
    assert_eq!(
        body(&[verbose]),
        r#"{"text":"untimed","task":"transcribe","language":"","duration":2,"segments":[]}"#
    );
    assert_eq!(
        body(&[verbose, ("timestamp_granularities[]", "word")]),
        r#"{"text":"untimed","task":"transcribe","language":"","duration":2}"#
    );
    assert_eq!(
        body(&[("timestamp_granularities[]", "segment"), verbose]),
        r#"{"text":"untimed","task":"transcribe","language":"","duration":2,"segments":[]}"#
    );
    assert_eq!(
        body(&[diarized]),
        format!(
            r#"{{"task":"transcribe","text":"untimed","duration":2,"speaker_count":0,"diarization_status":"unavailable",{usage}"#
        )
    );
    assert_eq!(
        stream_frames(&service, &[diarized, ("stream", "true")]),
        [
            "event: transcript.text.delta\ndata: {\"type\":\"transcript.text.delta\",\"delta\":\"untimed\"}\n\n".to_owned(),
            format!(
                "event: transcript.text.done\ndata: {{\"type\":\"transcript.text.done\",\"text\":\"untimed\",\"duration\":2,\"speaker_count\":0,\"diarization_status\":\"unavailable\",{usage}\n\n"
            ),
        ]
    );
    result.lock().expect("result").text.clear();
    assert_eq!(
        body(&[diarized]),
        format!(r#"{{"task":"transcribe","text":"","duration":2,"speaker_count":0,{usage}"#)
    );
    assert_eq!(
        stream_frames(&service, &[diarized, ("stream", "true")]),
        [format!(
            "event: transcript.text.done\ndata: {{\"type\":\"transcript.text.done\",\"text\":\"\",\"duration\":2,\"speaker_count\":0,{usage}\n\n"
        )]
    );
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum SseMode {
    Complete,
    Partial,
    InvalidBounds,
    ChangedPrefix,
    Disconnect,
}

fn sse_result(mode: SseMode) {
    let cancellation_observed = Arc::new(Mutex::new(false));
    let observed = cancellation_observed.clone();
    let model = fake_asr::model(move |request, on_text, stopped| {
        // A default-rate service keeps the 16 kHz PCM path.
        assert!(request.wav.is_empty() && request.pcm16k.len() == 32000);
        let sink = on_text.expect("streamed");
        if !sink("Hello") || !sink("Hello Yes") {
            *observed.lock().expect("observed") = stopped();
            return Err("transcription cancelled".into());
        }
        let mut result = timed_result();
        result.text = if mode == SseMode::ChangedPrefix { "Changed" } else { "Hello Yes" }.into();
        result.decoded = "<spk:0> Hello <spk:1> Yes".into();
        result.report_raw_model_text = true;
        result.words.push(word(1.0, 1.0, "point", "speaker-0"));
        result.alignment_status = Some("aligned".into());
        let proof = TranscriptionDeviceProof {
            backend: "vulkan".into(),
            device_type: "gpu".into(),
            device_name: "mock GPU".into(),
            execution_verified: true,
            cpu_fallback: false,
        };
        result.inference_provenance = Some(TranscriptionInferenceProvenance {
            source: "mock-executed-ops".into(),
            audio_encoder: proof.clone(),
            text_decoder: proof,
        });
        if mode == SseMode::Partial {
            result.incomplete = true;
            result.unaligned_words = 1;
            result.alignment_status = Some("partial".into());
        }
        if mode == SseMode::InvalidBounds {
            result.words[0].end = 4.0;
        }
        Ok(result)
    });
    let service = Arc::new(AsrService::new(model, AsrServiceOptions::default()).expect("service"));
    let response = post_transcription(&service, &[("stream", "true")]);
    assert_eq!(response.status, 200);
    assert!(
        response
            .headers
            .iter()
            .any(|(name, value)| name == "X-Gufo-ASR-Backend" && value == "native-hip"),
        "streams name the backend"
    );
    let log = response.stream_log.clone().expect("stream log");
    let mut events = Vec::new();
    (response.streaming_body.expect("streaming body"))(&mut |bytes: &[u8]| {
        if mode == SseMode::Disconnect {
            return false;
        }
        let frame = String::from_utf8_lossy(bytes).into_owned();
        let begin = frame.find("\ndata: ").expect("data");
        events.push(json::parse_str(&frame[begin + 7..frame.len() - 2]).expect("event"));
        true
    })
    .expect("stream");
    let log = log.lock().expect("log");
    if mode == SseMode::Disconnect {
        assert!(*cancellation_observed.lock().expect("observed") && events.is_empty());
        assert_eq!(log.error_code, "cancelled");
        return;
    }
    assert_eq!(events.len(), 3, "{mode:?}");
    assert_eq!(events[0].member_str("type", ""), "transcript.text.delta");
    assert_eq!(events[0].member_str("delta", ""), "Hello");
    let terminal = &events[2];
    if mode == SseMode::ChangedPrefix {
        assert_eq!(terminal.member_str("type", ""), "error");
        assert!(log.error_event_sent);
        assert_eq!(terminal.member_str("code", ""), "transcription_failed");
        return;
    }
    assert_eq!(terminal.member_str("type", ""), "transcript.text.done");
    assert_eq!(terminal.member_str("text", ""), "Hello Yes");
    assert!(log.error_code.is_empty());
    if mode == SseMode::InvalidBounds {
        // The decoded transcript survives a bad time; only the times are
        // dropped.
        assert!(terminal.find("segments").expect("segments").is_empty());
        assert!(!terminal.contains("words"));
        assert!(terminal.find("incomplete").expect("incomplete").as_bool(false));
        assert!(terminal.member_str("timestamp_failure_reason", "").contains("word 0 ends at 4 s"));
        assert_eq!(terminal.member_str("raw_model_text", ""), "<spk:0> Hello <spk:1> Yes");
        return;
    }
    assert_eq!(terminal.member_str("raw_model_text", ""), "<spk:0> Hello <spk:1> Yes");
    assert_eq!(terminal.member_double("duration", 0.0), 2.0);
    let segments = terminal.find("segments").expect("segments").items();
    assert!(segments[0].member_double("end", 0.0) > segments[1].member_double("start", 0.0));
    assert_eq!(segments[1].member_size("id", 0), 1);
    let words = terminal.find("words").expect("words").items();
    assert_eq!(words.len(), 3);
    let point = &words[2];
    assert_eq!(point.member_double("start", 0.0), point.member_double("end", 1.0));
    assert_eq!(
        terminal.find("inference_provenance").expect("provenance").member_str("source", ""),
        "mock-executed-ops"
    );
    assert!(terminal.find("streaming_capabilities").is_none());
    if mode == SseMode::Partial {
        assert!(terminal.find("incomplete").expect("incomplete").as_bool(false));
        assert_eq!(terminal.member_size("unaligned_words", 0), 1);
    }
}

#[test]
fn sse_results() {
    for mode in [
        SseMode::Complete,
        SseMode::Partial,
        SseMode::InvalidBounds,
        SseMode::ChangedPrefix,
        SseMode::Disconnect,
    ] {
        sse_result(mode);
    }
}

/// A model that takes its audio at `rate` (Gufo #1870's `NativeRateRunner`):
/// it receives a mono float32 WAV at that rate, with no 16 kHz step between.
struct NativeRate {
    info: AsrInfo,
    rate: u32,
    received: Arc<Mutex<bool>>,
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
        assert_eq!(audio.samples.len(), 24000);
        let power: f64 = audio.samples.iter().map(|&s| f64::from(s) * f64::from(s)).sum();
        // A 10 kHz tone survives 48 kHz -> 24 kHz (RMS 0.7 / sqrt(2) = 0.49).
        // A 16 kHz step in between would remove it.
        assert!((power / audio.samples.len() as f64).sqrt() > 0.3);
        *self.received.lock().expect("received") = true;
        if let Some(sink) = on_text {
            assert!(sink("heard"));
        }
        Ok(TranscriptionResult {
            text: "heard".into(),
            sample_rate: audio.sample_rate,
            audio_samples: audio.samples.len(),
            ..TranscriptionResult::default()
        })
    }

    fn input_sample_rate(&self) -> u32 {
        self.rate
    }
}

#[test]
fn native_input_rate() {
    let model = |rate| NativeRate { info: fake_asr::qwen(), rate, received: Arc::default() };
    for bad in [0, 7999, 192_001] {
        let refused = AsrService::new(Box::new(model(bad)), AsrServiceOptions::default())
            .err()
            .expect("refused");
        assert!(refused.contains("sample rate"), "{refused}");
    }
    let tone: Vec<f32> = (0..48000)
        .map(|i| 0.7 * (2.0 * std::f64::consts::PI * 10000.0 * f64::from(i) / 48000.0).sin() as f32)
        .collect();
    let wav = gufo_serve::transcription_audio::encode_mono_float_wav(&tone, 48000).expect("wav");
    for stream in [false, true] {
        let native = model(24000);
        let received = native.received.clone();
        let service = Arc::new(
            AsrService::new(Box::new(native), AsrServiceOptions::default()).expect("loads"),
        );
        assert_eq!(service.input_sample_rate(), 24000);
        let mut body = b"--native-rate-test\r\nContent-Disposition: form-data; name=\"file\"; \
                         filename=\"audio.wav\"\r\n\r\n"
            .to_vec();
        body.extend(&wav);
        if stream {
            body.extend(
                b"\r\n--native-rate-test\r\nContent-Disposition: form-data; \
                  name=\"stream\"\r\n\r\ntrue",
            );
        }
        body.extend(b"\r\n--native-rate-test--\r\n");
        let response = handle_audio_asr_api_request(
            &HttpRequest {
                method: "POST".into(),
                path: "/v1/audio/transcriptions".into(),
                body,
                headers: vec![(
                    "Content-Type".into(),
                    "multipart/form-data; boundary=native-rate-test".into(),
                )],
                ..HttpRequest::default()
            },
            &service,
        )
        .expect("handler");
        assert_eq!(response.status, 200);
        if stream {
            (response.streaming_body.expect("streaming body"))(&mut |_: &[u8]| true)
                .expect("stream");
        }
        assert!(*received.lock().expect("received"));
    }
}
