//! Speaker labels from a diarization model beside the speech recognition
//! model (only in rusty-gufo): which requests run it, what `diarized_json`
//! then answers, buffered and streamed, and which models it can label.

mod fake_asr;

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use gufo_core::json::{self, Value};
use gufo_ext_asr::{
    AsrInfo, AsrModel, SpeakerActivity, TranscriptionResult, TranscriptionSegment,
    TranscriptionTimestampSource, TranscriptionTimings, TranscriptionWord,
};
use gufo_serve::asr_service::{AsrService, AsrServiceOptions};
use gufo_serve::audio_asr_api::handle_audio_asr_api_request;
use gufo_serve::http::{HttpRequest, HttpResponse};
use gufo_serve::speakers::SpeakerModels;

const SECONDS: usize = 2;

/// "Kommst du? Ja." with a time for each word and each sentence.
fn timed() -> TranscriptionResult {
    let word =
        |start, end, text: &str| TranscriptionWord { start, end, text: text.into(), speaker: None };
    let segment = |start, end, text: &str| TranscriptionSegment {
        start,
        end,
        text: text.into(),
        speaker: None,
    };
    TranscriptionResult {
        text: "Kommst du? Ja.".into(),
        sample_rate: 16_000,
        audio_samples: 16_000 * SECONDS,
        segments: vec![segment(0.0, 1.0, "Kommst du?"), segment(1.0, 1.5, "Ja.")],
        words: vec![word(0.0, 0.5, "Kommst"), word(0.5, 1.0, "du?"), word(1.0, 1.5, "Ja.")],
        segment_timestamp_source: Some(TranscriptionTimestampSource::Native),
        word_timestamp_source: Some(TranscriptionTimestampSource::Native),
        timings: TranscriptionTimings { total_ms: 1.0, ..TranscriptionTimings::default() },
        ..TranscriptionResult::default()
    }
}

/// A model that times words and answers with `result`.
fn timing_model(result: TranscriptionResult) -> Box<dyn AsrModel> {
    let info = AsrInfo { times_words: true, ..fake_asr::qwen() };
    fake_asr::declared(info, move |_, on_text, _| {
        if let Some(on_text) = on_text {
            on_text(&result.text);
        }
        Ok(result.clone())
    })
}

/// Speaker 1 talks in the first second, speaker 0 in the next.
fn two_speakers() -> SpeakerActivity {
    SpeakerActivity {
        frame_seconds: 0.5,
        speakers: 2,
        probabilities: vec![0.1, 0.9, 0.1, 0.9, 0.9, 0.1, 0.1, 0.1],
    }
}

fn wav() -> Vec<u8> {
    let bytes = (16_000 * SECONDS * 2) as u32;
    let mut wav = Vec::from(*b"RIFF");
    wav.extend((36 + bytes).to_le_bytes());
    wav.extend(b"WAVEfmt ");
    wav.extend(16u32.to_le_bytes());
    wav.extend([1u16, 1].map(u16::to_le_bytes).concat());
    wav.extend([16_000u32, 32_000].map(u32::to_le_bytes).concat());
    wav.extend([2u16, 16].map(u16::to_le_bytes).concat());
    wav.extend(b"data");
    wav.extend(bytes.to_le_bytes());
    wav.resize(wav.len() + bytes as usize, 0);
    wav
}

fn post(service: &Arc<AsrService>, fields: &[(&str, &str)]) -> HttpResponse {
    let mut body = Vec::new();
    for (name, value) in fields {
        let disposition = format!("Content-Disposition: form-data; name=\"{name}\"");
        body.extend(format!("--speakers\r\n{disposition}\r\n\r\n{value}\r\n").as_bytes());
    }
    body.extend(
        b"--speakers\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\n\r\n",
    );
    body.extend(wav());
    body.extend(b"\r\n--speakers--\r\n");
    let content_type = "multipart/form-data; boundary=speakers";
    let request = HttpRequest {
        method: "POST".into(),
        path: "/v1/audio/transcriptions".into(),
        body,
        headers: vec![("Content-Type".into(), content_type.into())],
        ..HttpRequest::default()
    };
    handle_audio_asr_api_request(&request, service).expect("handler")
}

fn header<'a>(response: &'a HttpResponse, name: &str) -> &'a str {
    let found = response.headers.iter().find(|(key, _)| key.eq_ignore_ascii_case(name));
    found.map_or("", |(_, value)| value.as_str())
}

fn parsed(response: &HttpResponse) -> Value {
    json::parse(&response.body).expect("JSON")
}

/// The service with a diarization model that counts its calls and the
/// samples it hears.
fn service(
    result: TranscriptionResult,
    activity: Result<SpeakerActivity, String>,
) -> (Arc<AsrService>, Arc<AtomicUsize>, Arc<Mutex<Vec<usize>>>) {
    let (calls, heard) = (Arc::<AtomicUsize>::default(), Arc::<Mutex<Vec<usize>>>::default());
    let diarizer = {
        let (calls, heard) = (calls.clone(), heard.clone());
        fake_asr::diarizer(move |pcm, _| {
            calls.fetch_add(1, Ordering::SeqCst);
            heard.lock().expect("heard").push(pcm.len());
            activity.clone()
        })
    };
    let service = AsrService::new(timing_model(result), AsrServiceOptions::default())
        .and_then(|service| service.with_speaker_models(SpeakerModels { diarizer, prints: None }))
        .expect("service");
    (Arc::new(service), calls, heard)
}

const DIARIZED: (&str, &str) = ("response_format", "diarized_json");

#[test]
fn diarized_json_labels_the_segments() {
    let (service, calls, heard) = service(timed(), Ok(two_speakers()));
    let response = post(&service, &[DIARIZED]);
    assert_eq!(response.status, 200);
    assert!(header(&response, "Server-Timing").contains(", diarization;dur="));
    assert!(response.log_details.contains(" diarization_ms="));
    let body = parsed(&response);
    assert_eq!(body.member_str("text", ""), "Kommst du? Ja.");
    assert_eq!(body.member_size("speaker_count", 0), 2);
    assert_eq!(body.member_str("diarization_status", ""), "complete");
    let segments = body.find("segments").expect("segments").items();
    let rows: Vec<_> = segments
        .iter()
        .map(|row| {
            (
                row.member_str("speaker", ""),
                row.member_str("text", ""),
                row.member_double("start", -1.0),
                row.member_double("end", -1.0),
            )
        })
        .collect();
    assert_eq!(
        rows,
        [("A".into(), "Kommst du?".into(), 0.0, 1.0), ("B".into(), "Ja.".into(), 1.0, 1.5)]
    );
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    assert_eq!(*heard.lock().unwrap(), [16_000 * SECONDS]);

    // The streamed segments are the buffered ones, before the final event.
    let stream = post(&service, &[DIARIZED, ("stream", "true")]);
    let mut events = Vec::new();
    (stream.streaming_body.expect("streaming body"))(&mut |bytes: &[u8]| {
        events.push(String::from_utf8_lossy(bytes).into_owned());
        true
    })
    .expect("stream");
    let streamed: Vec<&String> = events
        .iter()
        .filter(|event| event.starts_with("event: transcript.text.segment\n"))
        .collect();
    assert_eq!(streamed.len(), segments.len());
    for (event, segment) in streamed.iter().zip(segments) {
        let data = segment.dump().expect("dump");
        assert_eq!(**event, format!("event: transcript.text.segment\ndata: {data}\n\n"));
    }
    assert!(events.last().unwrap().starts_with("event: transcript.text.done\n"));
    assert_eq!(calls.load(Ordering::SeqCst), 2);
}

#[test]
fn other_formats_do_not_run_the_diarization_model() {
    let (service, calls, _) = service(timed(), Ok(two_speakers()));
    for format in ["json", "text", "verbose_json"] {
        let response = post(&service, &[("response_format", format)]);
        assert_eq!(response.status, 200);
        assert!(!header(&response, "Server-Timing").contains("diarization"));
        assert!(!String::from_utf8_lossy(&response.body).contains("speaker"));
    }
    assert_eq!(calls.load(Ordering::SeqCst), 0);
}

#[test]
fn silence_and_failures() {
    // A transcript without words needs no speakers.
    let (silent, calls, _) = service(
        TranscriptionResult { sample_rate: 16_000, audio_samples: 32_000, ..Default::default() },
        Ok(two_speakers()),
    );
    let body = parsed(&post(&silent, &[DIARIZED]));
    assert_eq!(body.member_size("speaker_count", 9), 0);
    assert!(!body.contains("diarization_status"));
    assert_eq!(calls.load(Ordering::SeqCst), 0);

    // Words nobody seems to say keep the text without labels.
    let (nobody, ..) = service(timed(), Ok(SpeakerActivity::default()));
    let body = parsed(&post(&nobody, &[DIARIZED]));
    assert_eq!(body.member_str("text", ""), "Kommst du? Ja.");
    assert_eq!(body.member_str("diarization_status", ""), "unavailable");

    // A failing diarization model fails the request.
    let (failing, ..) = service(timed(), Err("the device is gone".into()));
    let response = post(&failing, &[DIARIZED]);
    assert_eq!(response.status, 500);
}

#[test]
fn a_model_without_word_times_takes_no_diarization_model() {
    let model = fake_asr::model(|_, _, _| Ok(TranscriptionResult::default()));
    let service = AsrService::new(model, AsrServiceOptions::default()).expect("service");
    let diarizer = fake_asr::diarizer(|_, _| Ok(two_speakers()));
    let refused = service.with_speaker_models(SpeakerModels { diarizer, prints: None });
    assert_eq!(
        refused.err().expect("refused"),
        "qwen3-asr-1.7b does not time words, which speaker labels need"
    );
}
