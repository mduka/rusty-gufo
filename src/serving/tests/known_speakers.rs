//! Known speakers (only in rusty-gufo): sets of voices learned from
//! recordings, who talks in an audio file, and transcripts with their names.

mod fake_asr;

use std::sync::Arc;

use gufo_core::json::{self, Value};
use gufo_ext_asr::{
    AsrInfo, SpeakerPrints, TranscriptionResult, TranscriptionSegment,
    TranscriptionTimestampSource, TranscriptionWord,
};
use gufo_serve::asr_service::{AsrService, AsrServiceOptions};
use gufo_serve::audio_asr_api::handle_audio_asr_api_request;
use gufo_serve::audio_stream::{encode_audio_base64, encode_pcm16};
use gufo_serve::http::{HttpRequest, HttpResponse};
use gufo_serve::known_speakers::MAXIMUM_SETS;
use gufo_serve::known_speakers_api::handle_known_speakers_api_request;
use gufo_serve::speakers::SpeakerModels;

const SETS: &str = "/v1/audio/known_speakers";
const DIARIZATIONS: &str = "/v1/audio/diarizations";
const EMBEDDINGS: &str = "/v1/audio/embeddings";

/// Half a second of each voice as a WAV file at 16 kHz.
fn wav(voices: &[f32]) -> Vec<u8> {
    let samples: Vec<f32> = voices.iter().flat_map(|&voice| [voice; 8000]).collect();
    let bytes = (samples.len() * 2) as u32;
    let mut wav = Vec::from(*b"RIFF");
    wav.extend((36 + bytes).to_le_bytes());
    wav.extend(b"WAVEfmt ");
    wav.extend(16u32.to_le_bytes());
    wav.extend([1u16, 1].map(u16::to_le_bytes).concat());
    wav.extend([16_000u32, 32_000].map(u32::to_le_bytes).concat());
    wav.extend([2u16, 16].map(u16::to_le_bytes).concat());
    wav.extend(b"data");
    wav.extend(bytes.to_le_bytes());
    wav.extend(encode_pcm16(&samples));
    wav
}

fn data_url(voices: &[f32]) -> Vec<u8> {
    format!("data:audio/wav;base64,{}", encode_audio_base64(&wav(voices))).into_bytes()
}

/// A model that recognizes a word every half second, and a diarization model
/// that tells apart voices by amplitude.
fn service() -> Arc<AsrService> {
    service_with(None)
}

fn service_with(prints: Option<Box<dyn SpeakerPrints>>) -> Arc<AsrService> {
    let info = AsrInfo { times_words: true, ..fake_asr::qwen() };
    let model = fake_asr::declared(info, |request, _, _| {
        let words: Vec<_> = (0..request.pcm16k.len() / 8000)
            .map(|index| TranscriptionWord {
                start: index as f64 * 0.5,
                end: index as f64 * 0.5 + 0.5,
                text: format!("w{index}"),
                speaker: None,
            })
            .collect();
        let texts: Vec<_> = words.iter().map(|word| word.text.as_str()).collect();
        Ok(TranscriptionResult {
            text: texts.join(" "),
            sample_rate: 16_000,
            audio_samples: request.pcm16k.len(),
            segments: vec![TranscriptionSegment::default()],
            segment_timestamp_source: Some(TranscriptionTimestampSource::Native),
            word_timestamp_source: Some(TranscriptionTimestampSource::Native),
            words,
            ..TranscriptionResult::default()
        })
    });
    let diarizer =
        fake_asr::diarizer(|samples, rate| match samples.iter().any(|sample| sample.abs() > 0.9) {
            true => Err("the diarization model is gone".into()),
            false => Ok(fake_asr::by_arrival(samples, rate)),
        });
    let service = AsrService::new(model, AsrServiceOptions::default())
        .and_then(|service| service.with_speaker_models(SpeakerModels { diarizer, prints }))
        .expect("service");
    Arc::new(service)
}

fn send(
    service: &Arc<AsrService>,
    method: &str,
    path: &str,
    fields: &[(&str, &[u8])],
) -> HttpResponse {
    let mut body = Vec::new();
    for (name, value) in fields {
        body.extend(b"--voices\r\nContent-Disposition: form-data; name=\"");
        body.extend(name.as_bytes());
        body.extend(b"\"\r\n\r\n");
        body.extend(*value);
        body.extend(b"\r\n");
    }
    body.extend(b"--voices--\r\n");
    let content_type = "multipart/form-data; boundary=voices";
    let request = HttpRequest {
        method: method.into(),
        path: path.into(),
        body: if fields.is_empty() { Vec::new() } else { body },
        headers: vec![("Content-Type".into(), content_type.into())],
        ..HttpRequest::default()
    };
    if path == "/v1/audio/transcriptions" {
        handle_audio_asr_api_request(&request, service).expect("handler")
    } else {
        handle_known_speakers_api_request(&request, service).expect("handler")
    }
}

fn parsed(response: &HttpResponse) -> Value {
    json::parse(&response.body).expect("JSON")
}

/// Status, code and message of a refusal.
fn refusal(response: &HttpResponse) -> (u16, String, String) {
    let body = parsed(response);
    let error = body.find("error").expect("error");
    (response.status, error.member_str("code", ""), error.member_str("message", ""))
}

/// The fields of recordings, each half a second of the voices.
fn recordings<'a>(voices: &'a [(&'a str, Vec<u8>)]) -> Vec<(&'a str, &'a [u8])> {
    voices
        .iter()
        .flat_map(|(name, file)| {
            [("known_speaker_names[]", name.as_bytes()), ("known_speaker_references[]", &file[..])]
        })
        .collect()
}

/// Learns a set and returns its JSON.
fn learn(service: &Arc<AsrService>, voices: &[(&str, Vec<u8>)]) -> Value {
    let response = send(service, "POST", SETS, &recordings(voices));
    assert_eq!(response.status, 200, "{}", String::from_utf8_lossy(&response.body));
    parsed(&response)
}

fn id(set: &Value) -> String {
    set.member_str("id", "")
}

#[test]
fn sets_are_learned_listed_and_deleted() {
    let service = service();
    // Anna's two recordings belong together, whatever comes between them.
    let set = learn(
        &service,
        &[("Anna", wav(&[0.5, 0.0])), ("Ben", data_url(&[-0.5])), ("Anna", wav(&[0.5, 0.5]))],
    );
    assert!(id(&set).starts_with("spk_"));
    assert_eq!(set.member_str("object", ""), "audio.known_speakers");
    assert!(set.member_double("created_at", 0.0) > 0.0);
    let voices: Vec<_> = set
        .find("speakers")
        .expect("speakers")
        .items()
        .iter()
        .map(|voice| (voice.member_str("name", ""), voice.member_double("speech_seconds", 0.0)))
        .collect();
    assert_eq!(voices, [("Anna".into(), 1.5), ("Ben".into(), 0.5)]);

    let other = learn(&service, &[("Cara", wav(&[0.3]))]);
    let list = parsed(&send(&service, "GET", SETS, &[]));
    assert_eq!(list.member_str("object", ""), "list");
    let ids: Vec<_> = list.find("data").expect("data").items().iter().map(id).collect();
    assert_eq!(ids, [id(&set), id(&other)]);
    let path = format!("{SETS}/{}", id(&set));
    assert_eq!(parsed(&send(&service, "GET", &path, &[])).dump(), set.dump());

    let deleted = parsed(&send(&service, "DELETE", &path, &[]));
    assert_eq!(id(&deleted), id(&set));
    assert_eq!(deleted.member_str("object", ""), "audio.known_speakers.deleted");
    assert_eq!(deleted.find("deleted"), Some(&Value::from(true)));
    for method in ["GET", "DELETE"] {
        let gone = refusal(&send(&service, method, &path, &[]));
        assert_eq!((gone.0, gone.1.as_str()), (404, "known_speakers_not_found"));
    }
    let list = parsed(&send(&service, "GET", SETS, &[]));
    assert_eq!(list.find("data").expect("data").items().len(), 1);
    for (method, path) in [("PUT", SETS), ("POST", path.as_str()), ("GET", DIARIZATIONS)] {
        assert_eq!(send(&service, method, path, &[]).status, 405);
    }
}

#[test]
fn recordings_that_name_nobody_are_refused() {
    let service = service();
    let refused = |fields: &[(&str, &[u8])], status: u16, code: &str, part: &str| {
        let (found, found_code, message) = refusal(&send(&service, "POST", SETS, fields));
        assert_eq!((found, found_code.as_str()), (status, code), "{message}");
        assert!(message.contains(part), "{message}");
    };
    let (name, reference) = ("known_speaker_names[]", "known_speaker_references[]");
    let invalid = "invalid_known_speakers";
    let voice = wav(&[0.5]);
    refused(&[("x", b"y")], 400, invalid, "are required");
    refused(&[(name, b"Anna")], 400, invalid, "the same length");
    refused(&[(name, b" "), (reference, &voice)], 400, invalid, "names[0] must be 1 to 256 bytes");
    refused(&[(name, &[b'a'; 257]), (reference, &voice)], 400, invalid, "names[0]");
    refused(&[(name, b"Anna"), (reference, b"data:audio/wav,x")], 400, invalid, "data URL");
    refused(&[(name, b"Anna"), (reference, b"no audio")], 400, invalid, "references[0]: ");
    let many = vec![("Anna", wav(&[0.5])); 33];
    refused(&recordings(&many), 400, invalid, "at most 32 recordings");
    // A model that hears nobody, or one speaker where there should be two.
    let indistinct = "indistinct_known_speakers";
    refused(&recordings(&[("Anna", wav(&[0.0]))]), 400, indistinct, "no speech of 'Anna'");
    let same = [("Anna", wav(&[0.5])), ("Ben", wav(&[0.5]))];
    refused(&recordings(&same), 400, indistinct, "'Anna' and 'Ben' sound like the same speaker");
    refused(&recordings(&[("Anna", wav(&[1.0]))]), 500, "diarization_failed", "model is gone");
    assert!(service.known_speakers().list().is_empty());

    for _ in 0..MAXIMUM_SETS {
        learn(&service, &[("Anna", wav(&[0.5]))]);
    }
    let full = "too_many_known_speakers";
    refused(&recordings(&[("Anna", wav(&[0.5]))]), 409, full, "at most 64 sets");
}

#[test]
fn a_diarization_says_who_talks() {
    let service = service();
    let set = learn(&service, &[("Anna", wav(&[0.5])), ("Ben", wav(&[-0.5]))]);
    let audio = wav(&[0.3, -0.5, 0.0]);
    let rows = |fields: &[(&str, &[u8])]| {
        let response = send(&service, "POST", DIARIZATIONS, fields);
        assert_eq!(response.status, 200, "{}", String::from_utf8_lossy(&response.body));
        let timing = response.headers.iter().find(|(name, _)| name == "Server-Timing");
        let timing = &timing.expect("Server-Timing").1;
        assert!(timing.starts_with("decode_audio;dur=") && timing.contains(", diarization;dur="));
        let body = parsed(&response);
        assert_eq!(body.member_str("object", ""), "audio.diarization");
        assert_eq!(body.member_double("duration", 0.0), 1.5);
        assert_eq!(body.member_double("frame_seconds", 0.0), 0.25);
        let known: Vec<_> = body
            .find("known_speakers")
            .expect("known_speakers")
            .items()
            .iter()
            .map(|voice| (voice.member_str("name", ""), voice.member_size("channel", 9)))
            .collect();
        (known, body.find("probabilities").expect("probabilities").dump().expect("dump"))
    };
    let [first, second, third, nobody] =
        ["[0.95,0.02,0.02]", "[0.02,0.95,0.02]", "[0.02,0.02,0.95]", "[0.02,0.02,0.02]"];
    let frames = |frames: [&str; 3]| format!("[{}]", frames.map(|f| [f, f].join(",")).join(","));
    // Without known speakers they come in the order they talk.
    assert_eq!(rows(&[("file", &audio)]), (Vec::new(), frames([first, second, nobody])));
    // Every request starts from the set as it was learned.
    let known = vec![("Anna".to_owned(), 0), ("Ben".to_owned(), 1)];
    for _ in 0..2 {
        assert_eq!(
            rows(&[("file", &audio), ("known_speakers", id(&set).as_bytes())]),
            (known.clone(), frames([third, second, nobody]))
        );
    }
    let ben = [("Ben", data_url(&[-0.5]))];
    let mut fields = recordings(&ben);
    fields.push(("file", &audio));
    assert_eq!(rows(&fields), (vec![("Ben".to_owned(), 0)], frames([second, first, nobody])));

    let refused = |fields: &[(&str, &[u8])]| {
        let (status, code, _) = refusal(&send(&service, "POST", DIARIZATIONS, fields));
        (status, code)
    };
    assert_eq!(refused(&[("x", b"y")]), (400, "missing_file".into()));
    assert_eq!(refused(&[("file", b"no audio")]), (400, "invalid_audio_input".into()));
    assert_eq!(refused(&[("file", &wav(&[1.0]))]), (500, "diarization_failed".into()));
    let unknown = [("file", &audio[..]), ("known_speakers", b"spk_0")];
    assert_eq!(refused(&unknown), (404, "known_speakers_not_found".into()));
    fields.push(("known_speakers", b"spk_0"));
    assert_eq!(refused(&fields), (400, "invalid_known_speakers".into()));
}

#[test]
fn transcripts_name_known_speakers() {
    let service = service();
    let set = learn(&service, &[("Anna", wav(&[0.5])), ("Ben", wav(&[-0.5]))]);
    let set = id(&set);
    let audio = wav(&[-0.5, 0.3, 0.5]);
    let transcriptions = "/v1/audio/transcriptions";
    let diarized: (&str, &[u8]) = ("response_format", b"diarized_json");
    let file = ("file", &audio[..]);
    let speakers = |fields: &[(&str, &[u8])]| -> Vec<String> {
        let response = send(&service, "POST", transcriptions, fields);
        assert_eq!(response.status, 200, "{}", String::from_utf8_lossy(&response.body));
        let body = parsed(&response);
        let segments = body.find("segments").expect("segments").items();
        segments.iter().map(|row| row.member_str("speaker", "")).collect()
    };
    assert_eq!(speakers(&[file, diarized]), ["A", "B", "C"]);
    let known = ("known_speakers", set.as_bytes());
    assert_eq!(speakers(&[file, diarized, known]), ["Ben", "A", "Anna"]);
    // OpenAI's fields bring the recordings with the request.
    let inline = [("Cara", data_url(&[0.3]))];
    let mut fields = recordings(&inline);
    fields.extend([file, diarized]);
    assert_eq!(speakers(&fields), ["A", "Cara", "B"]);
    assert_eq!(service.known_speakers().list().len(), 1);

    // The streamed segments have the names too.
    let stream =
        send(&service, "POST", transcriptions, &[file, diarized, known, ("stream", b"true")]);
    let mut events = String::new();
    (stream.streaming_body.expect("streaming body"))(&mut |bytes: &[u8]| {
        events += &String::from_utf8_lossy(bytes);
        true
    })
    .expect("stream");
    assert!(events.contains(r#""speaker":"Ben""#) && events.contains(r#""speaker":"Anna""#));

    let refused = |fields: &[(&str, &[u8])]| {
        let (status, code, _) = refusal(&send(&service, "POST", transcriptions, fields));
        (status, code)
    };
    assert_eq!(refused(&[file, known]), (400, "unsupported_option".into()));
    let unknown = ("known_speakers", &b"spk_0"[..]);
    assert_eq!(refused(&[file, diarized, unknown]), (404, "known_speakers_not_found".into()));
    // The recordings have a limit of their own beside the other fields.
    let more: Vec<String> = (0..11).map(|index| format!("x{index}")).collect();
    let others: Vec<(&str, &[u8])> = more.iter().map(|name| (name.as_str(), &b"y"[..])).collect();
    fields.extend(&others[..10]);
    assert_eq!(speakers(&fields).len(), 3);
    fields.push(others[10]);
    assert_eq!(refused(&fields), (400, "invalid_multipart".into()));
}

/// The diarization model takes the fourth voice for the first, whom prints
/// tell from Anna.
#[test]
fn prints_tell_strangers_from_known_speakers() {
    let voices = [("Anna", wav(&[0.5])), ("Ben", wav(&[-0.5]))];
    let audio = wav(&[-0.5, 0.3, 0.2]);
    for (prints, channels, speakers) in [
        (None, vec![("Anna", 0), ("Ben", 1)], ["Ben", "A", "Anna"]),
        (Some(Box::new(fake_asr::FakePrints) as _), vec![("Ben", 1)], ["Ben", "A", "B"]),
    ] {
        let service = service_with(prints);
        let set = id(&learn(&service, &voices));
        let fields = [("file", &audio[..]), ("known_speakers", set.as_bytes())];
        let diarization = parsed(&send(&service, "POST", DIARIZATIONS, &fields));
        let known = diarization.find("known_speakers").expect("known_speakers").items();
        let known: Vec<_> = known
            .iter()
            .map(|voice| (voice.member_str("name", ""), voice.member_size("channel", 9)))
            .collect();
        let channels: Vec<_> = channels.iter().map(|&(name, at)| (name.to_owned(), at)).collect();
        assert_eq!(known, channels);
        let fields = [&fields[..], &[("response_format", b"diarized_json")]].concat();
        let transcript = parsed(&send(&service, "POST", "/v1/audio/transcriptions", &fields));
        let segments = transcript.find("segments").expect("segments").items();
        let labels: Vec<_> = segments.iter().map(|row| row.member_str("speaker", "")).collect();
        assert_eq!(labels, speakers);
    }
    // Half a second is the least a print needs.
    let service = service_with(Some(Box::new(fake_asr::FakePrints)));
    let mut short = wav(&[0.5]);
    short.truncate(short.len() - 8000);
    short[40..44].copy_from_slice(&8000u32.to_le_bytes());
    let (status, code, message) =
        refusal(&send(&service, "POST", SETS, &recordings(&[("Anna", short)])));
    assert_eq!((status, code.as_str()), (400, "indistinct_known_speakers"));
    assert_eq!(message, "the recordings of 'Anna' are too short");
}

#[test]
fn prints_are_returned_as_embeddings() {
    let service = service_with(Some(Box::new(fake_asr::FakePrints)));
    let (anna, ben) = (wav(&[0.5]), wav(&[-0.5, -0.5]));
    let fields = [("file", &anna[..]), ("model", b"any"), ("file", &ben[..])];
    let response = send(&service, "POST", EMBEDDINGS, &fields);
    // The place of the voice's 1 is that of its amplitude in the fake.
    let print = |place: usize| {
        let values: Vec<_> = (0..=20).map(|at| if at == place { "1" } else { "0" }).collect();
        values.join(",")
    };
    let expected = format!(
        r#"{{"object":"list","data":[{{"object":"embedding","index":0,"embedding":[{}]}},{{"object":"embedding","index":1,"embedding":[{}]}}],"model":"fake-prints"}}"#,
        print(15),
        print(5)
    );
    assert_eq!((response.status, response.body), (200, expected.into_bytes()));

    let empty = wav(&[]);
    for (fields, code, message) in [
        (&[("model", &b"any"[..])][..], "missing_file", "a non-empty audio 'file' is required"),
        (&[("file", &anna), ("file", b"")], "missing_file", "a non-empty audio 'file' is required"),
        (&[("file", &anna), ("file", b"text")], "invalid_audio_input", "file at index 1: "),
        (&[("file", &empty)], "invalid_audio_input", "file at index 0: "),
    ] {
        let (status, found, said) = refusal(&send(&service, "POST", EMBEDDINGS, fields));
        assert_eq!((status, found.as_str()), (400, code));
        assert!(said.starts_with(message), "{said}");
    }
    assert_eq!(refusal(&send(&service, "GET", EMBEDDINGS, &[])).0, 405);
    let (status, code, _) =
        refusal(&send(&self::service(), "POST", EMBEDDINGS, &[("file", &anna)]));
    assert_eq!((status, code.as_str()), (503, "speaker_prints_unavailable"));
}

#[test]
fn a_server_without_a_diarization_model_knows_nobody() {
    let model = fake_asr::model(|_, _, _| Ok(TranscriptionResult::default()));
    let service = Arc::new(AsrService::new(model, AsrServiceOptions::default()).expect("service"));
    let voice = [("Anna", wav(&[0.5]))];
    for (method, path) in [("POST", SETS), ("GET", SETS), ("POST", DIARIZATIONS)] {
        let (status, code, _) = refusal(&send(&service, method, path, &recordings(&voice)));
        assert_eq!((status, code.as_str()), (503, "diarization_service_unavailable"));
    }
}
