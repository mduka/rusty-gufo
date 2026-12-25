//! Known speakers, diarization without a transcription and speaker prints
//! (only in rusty-gufo): `/v1/audio/known_speakers` learns voices from
//! recordings and keeps them under an ID, `/v1/audio/diarizations` says who
//! talks when in an audio file, and `/v1/audio/embeddings` gives the prints
//! of voices to clients that compare them themselves. Transcriptions,
//! realtime sessions and diarizations take the ID; the first and the last
//! also take the recordings themselves, in OpenAI's fields
//! `known_speaker_names[]` and `known_speaker_references[]`.

use std::fmt::Write;
use std::sync::Arc;
use std::time::Instant;

use gufo_core::json::Value;
use gufo_core::text::Result;
use gufo_ext_asr::{AUDIO_SAMPLE_RATE, SpeakerActivity, SpeakerPrints};

use crate::asr_service::AsrService;
use crate::audio_asr_api::{self, Form, format_general, read_form};
use crate::audio_stream::decode_audio_base64;
use crate::embeddings_api::append_floats;
use crate::http::{HttpRequest, HttpResponse};
use crate::known_speakers::{KnownSpeakers, KnownVoice, LearnError, MAXIMUM_SETS, Recording};
use crate::speakers::SpeakerModels;
use crate::transcription_audio::{decode_transcription_audio, resample_mono};
use crate::voices::{Heard, Voice};

const SETS_PATH: &str = "/v1/audio/known_speakers";
const DIARIZATIONS_PATH: &str = "/v1/audio/diarizations";
const EMBEDDINGS_PATH: &str = "/v1/audio/embeddings";
const MAXIMUM_RECORDINGS: usize = 32;
const MAXIMUM_NAME_BYTES: usize = 256;
/// The seconds of a speaker's latest speech in a file that say who they are.
const PRINTED: f64 = 30.0;
pub(crate) const UNKNOWN_SET: &str = "known speakers not found";

type Refusal = Box<HttpResponse>;
type Answer<T> = std::result::Result<T, Refusal>;

/// Recordings a form brings along: each reference, a file or a base64 data
/// URL, is a recording of the name at the same place. A name with several
/// recordings repeats.
#[derive(Default)]
pub(crate) struct VoiceFields {
    names: Vec<Vec<u8>>,
    references: Vec<Vec<u8>>,
}

impl VoiceFields {
    /// Fields a form can have for them.
    pub const MAXIMUM: usize = 2 * MAXIMUM_RECORDINGS;

    /// Keeps the field when it is one of these.
    pub fn take(&mut self, name: &str, content: &[u8]) -> bool {
        match name {
            "known_speaker_names[]" => self.names.push(content.to_vec()),
            "known_speaker_references[]" => self.references.push(content.to_vec()),
            _ => return false,
        }
        true
    }

    pub fn is_empty(&self) -> bool {
        self.names.is_empty() && self.references.is_empty()
    }

    /// The decoded recordings, together at most `maximum_seconds` long.
    fn recordings(
        &self,
        maximum_seconds: u64,
        is_cancelled: &dyn Fn() -> bool,
    ) -> Answer<Vec<Recording>> {
        let invalid = |message: &str| error(400, "Bad Request", message, "invalid_known_speakers");
        if self.names.len() != self.references.len() {
            return Err(invalid(
                "known_speaker_names[] and known_speaker_references[] must have the same length",
            ));
        }
        if self.names.len() > MAXIMUM_RECORDINGS {
            return Err(invalid(&format!("at most {MAXIMUM_RECORDINGS} recordings are allowed")));
        }
        let mut samples = 0;
        let mut recordings = Vec::with_capacity(self.names.len());
        for (index, (name, reference)) in self.names.iter().zip(&self.references).enumerate() {
            let name = std::str::from_utf8(name).unwrap_or_default().trim();
            if name.is_empty() || name.len() > MAXIMUM_NAME_BYTES {
                return Err(invalid(&format!(
                    "known_speaker_names[{index}] must be 1 to {MAXIMUM_NAME_BYTES} bytes of UTF-8"
                )));
            }
            let pcm16k = reference_file(reference)
                .ok_or_else(|| "is not a base64 data URL".to_owned())
                .and_then(|file| decode_16k(&file, maximum_seconds, is_cancelled));
            let pcm16k = match pcm16k {
                Ok(pcm16k) => pcm16k,
                Err(_) if is_cancelled() => return Err(cancelled()),
                Err(message) => {
                    let place = format!("known_speaker_references[{index}]");
                    return Err(invalid(&format!("{place}: {message}")));
                }
            };
            samples += pcm16k.len() as u64;
            if samples > maximum_seconds * u64::from(AUDIO_SAMPLE_RATE) {
                return Err(invalid(&format!(
                    "the recordings must be at most {maximum_seconds} seconds together"
                )));
            }
            recordings.push(Recording { name: name.to_owned(), pcm16k });
        }
        Ok(recordings)
    }
}

/// The file in a reference; `None` for a data URL that is not base64.
fn reference_file(reference: &[u8]) -> Option<Vec<u8>> {
    let Some(url) = reference.strip_prefix(b"data:") else {
        return Some(reference.to_vec());
    };
    let comma = url.iter().position(|&byte| byte == b',')?;
    url[..comma].ends_with(b";base64").then(|| decode_audio_base64(&url[comma + 1..], url.len()))?
}

/// Any audio file the transcription API reads, as mono at 16 kHz.
fn decode_16k(
    file: &[u8],
    maximum_seconds: u64,
    is_cancelled: &dyn Fn() -> bool,
) -> std::result::Result<Vec<f32>, String> {
    let audio = decode_transcription_audio(file, &mut || is_cancelled(), maximum_seconds)?;
    resample_mono(&audio, AUDIO_SAMPLE_RATE)
}

fn error(status: u16, reason: &str, message: &str, code: &str) -> Refusal {
    Box::new(audio_asr_api::error(status, reason, message, code))
}

fn cancelled() -> Refusal {
    error(499, "Client Closed Request", "diarization cancelled", "cancelled")
}

fn failed(message: &str) -> Refusal {
    error(500, "Internal Server Error", message, "diarization_failed")
}

fn speaker_models(service: &AsrService) -> Answer<&SpeakerModels> {
    service.speaker_models().ok_or_else(|| {
        error(
            503,
            "Service Unavailable",
            "the server has no diarization model (--diarization-model)",
            "diarization_service_unavailable",
        )
    })
}

/// The set of known speakers with this ID.
pub(crate) fn find(service: &AsrService, id: &[u8]) -> Answer<Arc<KnownSpeakers>> {
    speaker_models(service)?;
    let found = std::str::from_utf8(id).ok().and_then(|id| service.known_speakers().find(id));
    found.ok_or_else(not_found)
}

fn not_found() -> Refusal {
    error(404, "Not Found", UNKNOWN_SET, "known_speakers_not_found")
}

/// The speakers a request knows: those of the set `id`, or of the recordings
/// it brings along.
pub(crate) fn known_speakers(
    service: &AsrService,
    id: Option<&[u8]>,
    voices: &VoiceFields,
    is_cancelled: &dyn Fn() -> bool,
) -> Answer<Option<Arc<KnownSpeakers>>> {
    match id {
        Some(_) if !voices.is_empty() => Err(error(
            400,
            "Bad Request",
            "known_speakers and known_speaker_names[] exclude each other",
            "invalid_known_speakers",
        )),
        Some(id) => find(service, id).map(Some),
        None if voices.is_empty() => Ok(None),
        None => learn(service, voices, is_cancelled).map(|known| Some(Arc::new(known))),
    }
}

fn learn(
    service: &AsrService,
    voices: &VoiceFields,
    is_cancelled: &dyn Fn() -> bool,
) -> Answer<KnownSpeakers> {
    let models = speaker_models(service)?;
    let recordings = voices.recordings(service.maximum_audio_seconds(), is_cancelled)?;
    KnownSpeakers::learn(models, &recordings, is_cancelled).map_err(|failure| match failure {
        _ if is_cancelled() => cancelled(),
        LearnError::Recordings(message) => {
            error(400, "Bad Request", &message, "indistinct_known_speakers")
        }
        LearnError::Model(message) => failed(&message),
    })
}

/// `value` with `digits` after the point.
fn rounded(value: f64, digits: i32) -> f64 {
    let scale = 10f64.powi(digits);
    (value * scale).round() / scale
}

fn set_json(set: &KnownSpeakers) -> Value {
    let voice = |voice: &KnownVoice| {
        Value::object()
            .with("name", voice.name.as_str())
            .with("speech_seconds", rounded(voice.speech_seconds, 2))
    };
    Value::object()
        .with("id", set.id.as_str())
        .with("object", "audio.known_speakers")
        .with("created_at", set.created_at)
        .with("speakers", set.voices.iter().map(voice).collect::<Vec<_>>())
}

/// `POST /v1/audio/known_speakers`.
fn create(request: &HttpRequest, service: &AsrService) -> Result<Answer<HttpResponse>> {
    let form = match read_form(request, &mut |_, _| false)? {
        Ok(form) => form,
        Err(refusal) => return Ok(Err(refusal)),
    };
    let is_cancelled = || request.is_cancelled.as_ref().is_some_and(|c| c());
    if form.voices.is_empty() {
        return Ok(Err(error(
            400,
            "Bad Request",
            "known_speaker_names[] and known_speaker_references[] are required",
            "invalid_known_speakers",
        )));
    }
    let set = match learn(service, &form.voices, &is_cancelled) {
        Ok(set) => Arc::new(set),
        Err(refusal) => return Ok(Err(refusal)),
    };
    if !service.known_speakers().add(set.clone()) {
        return Ok(Err(error(
            409,
            "Conflict",
            &format!("the server keeps at most {MAXIMUM_SETS} sets of known speakers"),
            "too_many_known_speakers",
        )));
    }
    let mut response = HttpResponse::new(200, "OK", set_json(&set).dump()?);
    response.log_details = format!("known_speakers={} voices={}", set.id, set.voices.len());
    Ok(Ok(response))
}

/// `POST /v1/audio/diarizations`.
fn diarize(request: &HttpRequest, service: &AsrService) -> Result<Answer<HttpResponse>> {
    let form = read_form(request, &mut |_, _| false)?;
    Ok(form.and_then(|form| diarize_form(request, &form, service)))
}

fn diarize_form(
    request: &HttpRequest,
    Form { parts, voices }: &Form,
    service: &AsrService,
) -> Answer<HttpResponse> {
    let models = speaker_models(service)?;
    let is_cancelled = || request.is_cancelled.as_ref().is_some_and(|c| c());
    let Some(file) = parts.get("file").filter(|file| !file.body.is_empty()) else {
        let message = "a non-empty audio 'file' is required";
        return Err(error(400, "Bad Request", message, "missing_file"));
    };
    let set = parts.get("known_speakers").map(|set| &set.body[..]);
    let known = known_speakers(service, set, voices, &is_cancelled)?;
    let begin = Instant::now();
    let pcm16k = decode_16k(&file.body, service.maximum_audio_seconds(), &is_cancelled).map_err(
        |message| match is_cancelled() {
            true => cancelled(),
            false => error(400, "Bad Request", &message, "invalid_audio_input"),
        },
    )?;
    let decoded = Instant::now();
    let (activity, voices) = channels(models, known.as_deref(), &pcm16k, &is_cancelled)
        .map_err(|message| if is_cancelled() { cancelled() } else { failed(&message) })?;
    let diarization_ms = decoded.elapsed().as_secs_f64() * 1000.0;
    let decode_ms = (decoded - begin).as_secs_f64() * 1000.0;
    let audio_ms = 1000 * pcm16k.len() as u64 / u64::from(AUDIO_SAMPLE_RATE);
    let mut response = HttpResponse::new(200, "OK", activity_json(&activity, &voices, audio_ms));
    response = response.with_header(
        "Server-Timing",
        format!(
            "decode_audio;dur={}, diarization;dur={}",
            format_general(decode_ms),
            format_general(diarization_ms)
        ),
    );
    response.log_details = format!(
        "model={} audio_ms={audio_ms} diarization_ms={diarization_ms:.6}",
        models.diarizer.model_id()
    );
    Ok(response)
}

/// `POST /v1/audio/embeddings`: the print of each `file`, of all its audio as
/// it is.
fn embed(request: &HttpRequest, service: &AsrService) -> Result<Answer<HttpResponse>> {
    let Some(prints) = service.speaker_models().and_then(|models| models.prints.as_deref()) else {
        return Ok(Err(error(
            503,
            "Service Unavailable",
            "the server has no model of speaker prints (--speaker-model)",
            "speaker_prints_unavailable",
        )));
    };
    let mut files: Vec<Vec<u8>> = Vec::new();
    let form = read_form(request, &mut |name, content| {
        let file = name == "file";
        if file {
            files.push(content.to_vec());
        }
        file
    })?;
    Ok(form.and_then(|_| embed_files(request, &files, prints, service.maximum_audio_seconds())))
}

fn embed_files(
    request: &HttpRequest,
    files: &[Vec<u8>],
    prints: &dyn SpeakerPrints,
    maximum_seconds: u64,
) -> Answer<HttpResponse> {
    let is_cancelled = || request.is_cancelled.as_ref().is_some_and(|c| c());
    let refused = |status, reason, message: &str, code| match is_cancelled() {
        true => error(499, "Client Closed Request", "embedding request cancelled", "cancelled"),
        false => error(status, reason, message, code),
    };
    if files.is_empty() || files.iter().any(Vec::is_empty) {
        let message = "a non-empty audio 'file' is required";
        return Err(error(400, "Bad Request", message, "missing_file"));
    }
    let begin = Instant::now();
    let mut samples = 0;
    let mut voices = Vec::with_capacity(files.len());
    for (index, file) in files.iter().enumerate() {
        let pcm16k = decode_16k(file, maximum_seconds, &is_cancelled).map_err(|message| {
            let message = format!("file at index {index}: {message}");
            refused(400, "Bad Request", &message, "invalid_audio_input")
        })?;
        samples += pcm16k.len() as u64;
        if samples > maximum_seconds * u64::from(AUDIO_SAMPLE_RATE) {
            let message = format!("the files must be at most {maximum_seconds} seconds together");
            return Err(refused(400, "Bad Request", &message, "invalid_audio_input"));
        }
        voices.push(pcm16k);
    }
    let decoded = Instant::now();
    let mut body = String::from(r#"{"object":"list","data":["#);
    for (index, pcm16k) in voices.iter().enumerate() {
        let print = prints.print(pcm16k, &is_cancelled).map_err(|message| {
            refused(500, "Internal Server Error", &message, "embedding_failed")
        })?;
        let comma = if index == 0 { "" } else { "," };
        // Writing to a string does not fail.
        let _ = write!(body, r#"{comma}{{"object":"embedding","index":{index},"embedding":"#);
        append_floats(&mut body, &print);
        body.push('}');
    }
    let model = Value::from(prints.model_id()).dump().unwrap_or_default();
    let _ = write!(body, r#"],"model":{model}}}"#);
    let embedding_ms = decoded.elapsed().as_secs_f64() * 1000.0;
    let decode_ms = (decoded - begin).as_secs_f64() * 1000.0;
    let mut response = HttpResponse::new(200, "OK", body).with_header(
        "Server-Timing",
        format!(
            "decode_audio;dur={}, embedding;dur={}",
            format_general(decode_ms),
            format_general(embedding_ms)
        ),
    );
    response.log_details = format!(
        "model={} inputs={} audio_ms={} embedding_ms={embedding_ms:.6}",
        prints.model_id(),
        voices.len(),
        1000 * samples / u64::from(AUDIO_SAMPLE_RATE)
    );
    Ok(response)
}

/// Who talks in a file, and the names of the channels that are `known`
/// speakers: those they were learned with, or with a model of speaker prints
/// those with their voice.
fn channels(
    models: &SpeakerModels,
    known: Option<&KnownSpeakers>,
    pcm16k: &[f32],
    is_cancelled: &dyn Fn() -> bool,
) -> std::result::Result<(SpeakerActivity, Vec<(usize, String)>), String> {
    let heard = known.map(|known| &known.heard);
    let activity = models.diarizer.diarize(pcm16k, heard, is_cancelled)?;
    let learned = known.map_or(&[][..], |known| &known.voices);
    let voices = models.voices(known);
    let mut names = Vec::new();
    for channel in 0..activity.speakers {
        let audio =
            Heard { activity: &activity, samples: pcm16k, rate: AUDIO_SAMPLE_RATE, start: 0.0 };
        let voice = match &voices {
            Some(voices) => {
                voices.of(audio, channel, (0.0..f64::INFINITY, PRINTED), is_cancelled)?
            }
            None => Voice::Unclear,
        };
        let name = match voice {
            Voice::Known(name) => Some(name),
            Voice::Unclear => {
                learned.iter().find(|voice| voice.channel == channel).map(|voice| &voice.name[..])
            }
            Voice::Stranger => None,
        };
        names.extend(name.map(|name| (channel, name.to_owned())));
    }
    Ok((activity, names))
}

/// The activity's rows as JSON text: a value tree of a long recording would
/// take many times its size.
fn activity_json(activity: &SpeakerActivity, voices: &[(usize, String)], audio_ms: u64) -> String {
    let voice = |(channel, name): &(usize, String)| {
        Value::object().with("name", name.as_str()).with("channel", *channel)
    };
    let head = Value::object()
        .with("object", "audio.diarization")
        .with("duration", audio_ms as f64 / 1000.0)
        .with("frame_seconds", activity.frame_seconds)
        .with("known_speakers", voices.iter().map(voice).collect::<Vec<_>>());
    let mut text = head.dump().unwrap_or_default();
    text.truncate(text.len().saturating_sub(1));
    text += ",\"probabilities\":[";
    for (index, row) in activity.probabilities.chunks_exact(activity.speakers.max(1)).enumerate() {
        text += if index == 0 { "[" } else { ",[" };
        for (speaker, &p) in row.iter().enumerate() {
            let comma = if speaker == 0 { "" } else { "," };
            // Writing to a string does not fail.
            let _ = write!(text, "{comma}{}", rounded(f64::from(p), 4));
        }
        text.push(']');
    }
    text += "]}";
    text
}

pub fn is_known_speakers_api_path(path: &str) -> bool {
    path == DIARIZATIONS_PATH
        || path == EMBEDDINGS_PATH
        || path.strip_prefix(SETS_PATH).is_some_and(|rest| rest.is_empty() || rest.starts_with('/'))
}

pub fn handle_known_speakers_api_request(
    request: &HttpRequest,
    service: &Arc<AsrService>,
) -> Result<HttpResponse> {
    if request.path == EMBEDDINGS_PATH && request.method == "POST" {
        return Ok(embed(request, service)?.unwrap_or_else(|refusal| *refusal));
    }
    if let Err(refusal) = speaker_models(service) {
        return Ok(*refusal);
    }
    let sets = service.known_speakers();
    let id = request.path.strip_prefix(SETS_PATH).and_then(|rest| rest.strip_prefix('/'));
    let method = request.method.as_str();
    let answer = match (id, method) {
        (None, "POST") if request.path == DIARIZATIONS_PATH => diarize(request, service)?,
        (None, "POST") => create(request, service)?,
        (None, "GET") if request.path == SETS_PATH => {
            let data: Vec<Value> = sets.list().iter().map(|set| set_json(set)).collect();
            let list = Value::object().with("object", "list").with("data", data);
            Ok(HttpResponse::new(200, "OK", list.dump()?))
        }
        (Some(id), "GET") => match sets.find(id) {
            Some(set) => Ok(HttpResponse::new(200, "OK", set_json(&set).dump()?)),
            None => Err(not_found()),
        },
        (Some(id), "DELETE") => match sets.remove(id) {
            Some(set) => {
                let deleted = Value::object()
                    .with("id", set.id.as_str())
                    .with("object", "audio.known_speakers.deleted")
                    .with("deleted", true);
                Ok(HttpResponse::new(200, "OK", deleted.dump()?))
            }
            None => Err(not_found()),
        },
        _ => Err(error(405, "Method Not Allowed", "method is not allowed", "method_not_allowed")),
    };
    Ok(answer.unwrap_or_else(|refusal| *refusal))
}
